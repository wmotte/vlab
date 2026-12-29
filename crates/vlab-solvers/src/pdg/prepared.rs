use super::{
    C, LineParts, MAX_AUTO_SLABS, MAX_CYCLES, MAX_FIRST_SLABS, MAX_SLICE_READOUTS,
    MAX_SLICE_SAMPLES, MIN_SLABS, MOST_CUT_PULSES, PdgResult, PdgSettings, PulseTemplate, Shift,
    Step,
    derivative::{Pullback, RfVjp, Tape},
    diffusion_moments_1d, flush,
    layer::{LayerEnv, run_pdg_layer},
};
use crate::signal::{Program, moment};
use rayon::prelude::*;
use std::{
    collections::{HashMap, VecDeque},
    f64::consts::{SQRT_2, TAU},
    sync::{Arc, Mutex},
};
use vlab_hardware::girf::{b0_integral_cycles, eval_wave};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::{self, TwoPool};
use vlab_pulseq::seq::Sequence;

/// One free interval. Times are in seconds, moments in cycles/m, blocks zero-based.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Interval {
    pub block: usize,
    pub start_s: f64,
    pub duration_s: f64,
    pub moment: [f64; 3],
}

/// Readout spatial-encoding description: `(k_nominal_cycles_per_m, [(free_interval_idx, sign)])`.
pub type ReadoutEncoding = ([f64; 3], Vec<(usize, f64)>);

enum RawStep {
    Free {
        interval: Interval,
        ramp: Vec3,
        b0_c: f64,
        diff_i1: Vec3,
        diff_i2: f64,
    },
    /// The halves run up to and from the centre of the pulse.
    Pulse {
        map_idx: usize,
        halves: [Shift; 2],
        is_refocus: bool,
    },
    Read {
        k_nominal: Vec3,
        rx_rot: C,
    },
}

/// Pre-parsed PDG representation of a Pulseq sequence (program, pulse templates, gradient moments,
/// eddy-current B0 integrals, and diffusion moments). Reusing a `Prepared` across a `(B1, B0,
/// tissue)` grid avoids rebuilding `Program` and `PulseTemplate` waveforms on every cell.
pub struct Prepared {
    program: Program,
    voxel: Vec3,
    span: Vec3,
    slice_axis: Option<usize>,
    templates: Vec<PulseTemplate>,
    raw_steps: Vec<RawStep>,
    pulse_moment: f64,
    line_cache: Mutex<VecDeque<LineTrials>>,
}

struct LineTrials {
    b1: f64,
    width: f64,
    parts: Arc<[LineParts]>,
}

struct PulseCutPlan {
    cut_templates: Vec<PulseTemplate>,
    cuts: Vec<Vec<(usize, [Shift; 2])>>,
    line_error: f64,
    limit_train: bool,
    estimate: usize,
}

impl Prepared {
    /// Parse a Pulseq sequence once for repeated PDG evaluations across tissues and `(B1, B0)`.
    pub fn new(seq: &Sequence) -> Result<Self, Error> {
        seq.refuse_readout_during_pulse()?;
        let program = Program::new(seq)?;
        let voxel: Vec3 = seq
            .definition_numbers("VoxelSize")
            .and_then(|v| Vec3::try_from(v).ok())
            .filter(|v| v.iter().all(|x| x.is_finite() && *x > 0.0))
            .unwrap_or([1e-3, 1e-3, 1e-3]);
        // `Program` refuses a region that cuts off the slice, and widens one the file leaves out.
        let span = program.voxel_span();

        let mut rf_grad_axes = [false; 3];
        for blk in &seq.blocks {
            if let Some(rf_idx) = blk.rf {
                let ev = &seq.rf[rf_idx];
                let end = ev.delay + ev.rf.duration();
                for ax in 0..3 {
                    if let Some(g) = blk.gradients[ax] {
                        let w = &seq.gradients[g];
                        let peak_g = w
                            .iter()
                            .filter(|&&(t, _)| t >= ev.delay - 1e-9 && t <= end + 1e-9)
                            .map(|&(_, v)| v.abs())
                            .fold(0.0_f64, f64::max)
                            .max(eval_wave(w, ev.delay).abs())
                            .max(eval_wave(w, 0.5 * (ev.delay + end)).abs())
                            .max(eval_wave(w, end).abs());
                        if peak_g * GAMMA_HZ_PER_T * voxel[ax] * span[ax] > 1e-6 {
                            rf_grad_axes[ax] = true;
                        }
                    }
                }
            }
        }
        let active_rf_axes: Vec<usize> = (0..3).filter(|&a| rf_grad_axes[a]).collect();
        if active_rf_axes.len() > 1 {
            return Err(Kind::Refused.error(
                "PDG supports non-selective or 1D slice-selective RF pulses (at most one gradient axis during RF)",
            ));
        }
        let slice_axis = active_rf_axes.first().copied();

        let reference_phase = program.readouts.first().map_or(0.0, |r| {
            r.receiver_phase() - program.excitation_phase() - std::f64::consts::FRAC_PI_2
        });

        let mut templates: Vec<PulseTemplate> = Vec::new();
        let mut known: HashMap<(usize, Option<usize>), usize> = HashMap::new();
        let mut raw_steps: Vec<RawStep> = Vec::new();
        let mut readout_cursor = 0usize;
        let mut pulse_moment = 0.0_f64;
        let mut t_block = 0.0;
        for (bi, blk) in seq.blocks.iter().enumerate() {
            let b0_wave = seq.b0_offset(bi);
            let grad_moment = |a: f64, b: f64| -> Vec3 {
                [0, 1, 2]
                    .map(|ax| blk.gradients[ax].map_or(0.0, |g| moment(&seq.gradients[g], a, b)))
            };
            let mut at = 0.0;
            let push_free = |raw_steps: &mut Vec<RawStep>, a: f64, b: f64| {
                let dt = b - a;
                if dt > 1e-14 {
                    let m = grad_moment(a, b);
                    let b0_c = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, a, b));
                    let mut diff_i1 = [0.0; 3];
                    let mut ramp = [0.; 3];
                    let mut diff_i2 = 0.0;
                    for ax in 0..3 {
                        let (m1, m2, cross) = diffusion_moments_1d(
                            blk.gradients[ax].map(|g| &seq.gradients[g]),
                            a,
                            b,
                        );
                        ramp[ax] = cross;
                        diff_i1[ax] = m1;
                        diff_i2 += m2;
                    }
                    raw_steps.push(RawStep::Free {
                        interval: Interval {
                            block: bi,
                            start_s: t_block + a,
                            duration_s: dt,
                            moment: m,
                        },
                        ramp,
                        b0_c,
                        diff_i1,
                        diff_i2,
                    });
                }
            };
            let mut emit_readouts_until =
                |raw_steps: &mut Vec<RawStep>, at: &mut f64, upper: f64| {
                    while readout_cursor < program.readouts.len() {
                        let r = &program.readouts[readout_cursor];
                        let tl = r.time - t_block;
                        if tl < -1e-11 || tl > upper + 1e-11 {
                            break;
                        }
                        let tl = tl.clamp(*at, upper.max(*at));
                        push_free(raw_steps, *at, tl);
                        let (s, c) = (reference_phase - r.receiver_phase()).sin_cos();
                        raw_steps.push(RawStep::Read { k_nominal: r.k, rx_rot: [c, s] });
                        *at = tl;
                        readout_cursor += 1;
                    }
                };
            if let Some(rf_idx) = blk.rf {
                let ev = &seq.rf[rf_idx];
                // Emit any readouts occurring before this RF pulse in the same block.
                emit_readouts_until(&mut raw_steps, &mut at, ev.delay);
                let rf_end = ev.delay + ev.rf.duration();
                push_free(&mut raw_steps, at, ev.delay);
                // Equal pulses share one map, unless an eddy current makes them differ.
                let new = templates.len();
                let map_idx = if b0_wave.is_some() {
                    new
                } else {
                    let gradient = slice_axis.and_then(|ax| blk.gradients[ax]);
                    *known.entry((rf_idx, gradient)).or_insert(new)
                };
                if map_idx == new {
                    templates.push(PulseTemplate::build(seq, bi, rf_idx, slice_axis));
                }
                let centre = ev.delay + ev.center_time().clamp(0.0, ev.rf.duration());
                let half = |a: f64, b: f64| {
                    let mut shift = Shift { tau: b - a, dt: b - a, ..Shift::default() };
                    if let Some(ax) = slice_axis {
                        let w = blk.gradients[ax].map(|g| &seq.gradients[g]);
                        shift.k[ax] = grad_moment(a, b)[ax];
                        (shift.i1[ax], shift.i2, _) = diffusion_moments_1d(w, a, b);
                    }
                    shift
                };
                let halves = [half(ev.delay, centre), half(centre, rf_end)];
                if let Some(ax) = slice_axis {
                    pulse_moment = pulse_moment.max(halves[0].k[ax].abs() + halves[1].k[ax].abs());
                }
                raw_steps.push(RawStep::Pulse {
                    map_idx,
                    halves,
                    is_refocus: ev.use_ == vlab_pulseq::seq::RfUse::Refocusing,
                });
                at = rf_end;
            }
            emit_readouts_until(&mut raw_steps, &mut at, blk.duration);
            push_free(&mut raw_steps, at, blk.duration);
            t_block += blk.duration;
        }

        Ok(Self {
            program,
            voxel,
            span,
            slice_axis,
            templates,
            raw_steps,
            pulse_moment,
            line_cache: Mutex::default(),
        })
    }

    /// The underlying readout schedule extracted from the Pulseq file.
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Run a PDG simulation on this prepared sequence for the given tissue and settings.
    pub fn simulate(
        &self,
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
    ) -> Result<PdgResult, Error> {
        self.solve(pools, r2_prime_per_s, set, None)
    }

    /// Complex transverse signal and reverse derivative of sum Re(conj(weight) * signal)
    /// on the last cycle, at a fixed receiver reference. Supply [amplitude multiplier,
    /// phase increment in radians] per RF block, or an empty slice for [1, 0] throughout.
    /// All cycles use the same controls. The number of pulse pieces is fixed at the
    /// nominal waveform. Pruning is opt-in via `prune_vjp`, including at signal nulls.
    pub fn rf_vjp(
        &self,
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
        controls: &[C],
        weights: &[C],
    ) -> Result<RfVjp, Error> {
        self.differentiate(pools, r2_prime_per_s, set, controls, None, weights)
    }

    /// Intervals between RF, readout centres and block boundaries in one cycle.
    pub fn intervals(&self) -> impl Iterator<Item = Interval> + '_ {
        self.raw_steps.iter().filter_map(|s| match *s {
            RawStep::Free { interval, .. } => Some(interval),
            _ => None,
        })
    }

    pub fn pulse_count(&self) -> usize {
        self.raw_steps.iter().filter(|s| matches!(s, RawStep::Pulse { .. })).count()
    }

    /// For each readout, returns `(k_nominal_cycles_per_m, [(free_interval_idx, sign), ...])`
    /// describing how free-interval gradient-moment deltas shift the spatial encoding wave vector
    /// `k` of that readout (reset on non-refocusing pulses, sign-inverted on refocusing pulses).
    pub fn readout_encoding(&self) -> Vec<ReadoutEncoding> {
        let mut out = Vec::new();
        let mut active: Vec<(usize, f64)> = Vec::new();
        let mut free_idx = 0usize;
        for step in &self.raw_steps {
            match *step {
                RawStep::Free { .. } => {
                    active.push((free_idx, 1.0));
                    free_idx += 1;
                }
                RawStep::Pulse { is_refocus, .. } => {
                    if is_refocus {
                        for (_, sign) in &mut active {
                            *sign = -*sign;
                        }
                    } else {
                        active.clear();
                    }
                }
                RawStep::Read { k_nominal, .. } => {
                    out.push((k_nominal, active.clone()));
                }
            }
        }
        out
    }

    /// Joint VJP. Each free control is [extra seconds, extra cycles/m on x, y, z].
    /// The reference trajectory and the receiver frame are kept fixed. An empty
    /// free vector evaluates the derivatives at the original sequence.
    pub fn vjp(
        &self,
        pools: &TwoPool,
        r2: f64,
        set: &PdgSettings,
        controls: &[C],
        free: &[[f64; 4]],
        weights: &[C],
    ) -> Result<RfVjp, Error> {
        self.differentiate(pools, r2, set, controls, Some(free), weights)
    }

    fn differentiate(
        &self,
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
        controls: &[C],
        free: Option<&[[f64; 4]]>,
        weights: &[C],
    ) -> Result<RfVjp, Error> {
        let (signal, tape) =
            self.trace(pools, r2_prime_per_s, set, controls, free, Some(weights))?;
        Ok(RfVjp { signal, gradient: tape.gradient, free_gradient: tape.free })
    }

    /// Save a fixed-cycle non-selective graph for a loss defined on the entire
    /// complex signal. Pass Some(&[]) for interval derivatives at nominal controls.
    pub fn linearize(
        &self,
        pools: &TwoPool,
        r2: f64,
        set: &PdgSettings,
        controls: &[C],
        free: Option<&[[f64; 4]]>,
    ) -> Result<(PdgResult, Pullback), Error> {
        if self.slice_axis.is_some() || set.cycles.is_none() {
            return Err(Kind::Refused
                .error("deferred PDG gradients require non-selective RF and fixed cycles"));
        }
        let (signal, tape) = self.trace(pools, r2, set, controls, free, None)?;
        Ok((signal, Pullback::new(tape, *pools, *set, self.voxel, r2)))
    }

    /// Resolve a static Gaussian offset throughout each finite RF waveform.
    /// Use the same offset for every pulse and cycle of a spin. The Lorentzian
    /// part, if present, still uses the PDG dephasing time. Fixed cycles only.
    pub fn linearize_gaussian(
        &self,
        pools: &TwoPool,
        r2: f64,
        set: &PdgSettings,
        controls: &[C],
        free: Option<&[[f64; 4]]>,
    ) -> Result<(PdgResult, Pullback), Error> {
        let sigma = set.r2_prime_gauss_per_s;
        if sigma == 0. {
            return self.linearize(pools, r2, set, controls, free);
        }
        let cycles = set
            .cycles
            .ok_or_else(|| Kind::Usage.error("Gaussian integration requires fixed cycles"))?;
        if !sigma.is_finite() || sigma < 0. || set.record_all_cycles {
            return Err(Kind::Usage.error("invalid Gaussian width or cycle history requested"));
        }
        // Every coherence history has |tau| <= total sequence time T.
        // On the grid of normalised offsets, separate Fourier replicas by
        // at least sigma*T + 8, and keep the Gaussian out to eight SD.
        let duration: f64 = self
            .raw_steps
            .iter()
            .map(|s| match s {
                RawStep::Free { interval, .. } => interval.duration_s,
                RawStep::Pulse { map_idx, .. } => self.templates[*map_idx].rf.duration(),
                RawStep::Read { .. } => 0.,
            })
            .sum();
        let delta: f64 = free.unwrap_or_default().iter().map(|d| d[0]).sum();
        let extent = (duration + delta) * cycles as f64 * sigma;
        let half = (8. * (extent + 8.) / TAU).ceil();
        if !half.is_finite() || !(1. ..=256.).contains(&half) {
            return Err(Kind::Refused.error("Gaussian PDG requires too many frequency samples"));
        }
        let step = 8. / half;
        let mut settings = PdgSettings { r2_prime_gauss_per_s: 0., ..*set };
        let (mut signal, mut graph) = self.linearize(pools, r2, &settings, controls, free)?;
        let mut work = graph.work();
        let mut norm = 1.;
        for j in 1..=half as usize {
            let x = j as f64 * step;
            let w = (-0.5 * x * x).exp();
            for sign in [-1., 1.] {
                if work.saturating_add(graph.work()) > 1_000_000 {
                    return Err(Kind::Refused.error("Gaussian PDG exceeds reverse memory budget"));
                }
                settings.b0_hz = set.b0_hz + sign * x * sigma / TAU;
                let (s, g) = self.linearize(pools, r2, &settings, controls, free)?;
                work = work.saturating_add(g.work());
                if work > 1_000_000 {
                    return Err(Kind::Refused.error("Gaussian PDG exceeds reverse memory budget"));
                }
                norm += w;
                let ratio = w / norm;
                for (dst, &v) in signal
                    .transverse
                    .iter_mut()
                    .flatten()
                    .zip(s.transverse.iter().flatten())
                    .chain(signal.longitudinal.iter_mut().zip(&s.longitudinal))
                {
                    *dst += ratio * (v - *dst);
                }
                signal.peak_states = signal.peak_states.max(s.peak_states);
                signal.final_states = signal.final_states.max(s.final_states);
                signal.pruned_bound = signal.pruned_bound.max(s.pruned_bound);
                graph.offsets.push((w, g));
            }
        }
        Ok((signal, graph))
    }

    fn trace<'a>(
        &self,
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
        controls: &[C],
        free: Option<&'a [[f64; 4]]>,
        seed: Option<&'a [C]>,
    ) -> Result<(PdgResult, Tape<'a>), Error> {
        let weights = seed.unwrap_or_default();
        let nf = if free.is_some() { self.intervals().count() } else { 0 };
        let deltas = free.unwrap_or_default();
        if (!deltas.is_empty() && deltas.len() != nf)
            || deltas.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(Kind::Usage.error("expected finite [seconds,x,y,z] per free interval"));
        }
        let count = self.pulse_count();
        if (!controls.is_empty() && controls.len() != count)
            || (seed.is_some() && weights.len() != self.program.readouts.len())
            || controls.iter().chain(weights).flatten().any(|v| !v.is_finite())
        {
            return Err(Kind::Usage.error("expected finite pairs per RF block and per readout"));
        }
        let mut tape = Tape::new(weights, count, deltas, nf);
        if seed.is_none() {
            tape.deferred = Some(Box::default());
        }
        let mut signal = self.solve(pools, r2_prime_per_s, set, Some((controls, &mut tape)))?;
        if set.prune_vjp && set.prune_tol > 0. {
            signal.warnings.push(
                "derivatives hold the retained graph fixed; pruned_bound only covers the signal"
                    .into(),
            );
        }
        if !signal.within_tolerance || !tape.finite() {
            return Err(Kind::Unsettled.error("unresolved PDG signal or nonfinite derivative"));
        }
        Ok((signal, tape))
    }

    // Nominal pulse subdivision depends only on B1 and the effective
    // linewidth. Keep the train budget, controls and MT maps per evaluation.
    fn line_trials(&self, b1: f64, width: f64) -> Arc<[LineParts]> {
        const MAX_ENTRIES: usize = 8;
        let lookup = |cache: &VecDeque<LineTrials>| {
            cache.iter().find(|t| t.b1 == b1 && t.width == width).map(|t| Arc::clone(&t.parts))
        };
        if let Some(parts) = lookup(&self.line_cache.lock().unwrap_or_else(|e| e.into_inner())) {
            return parts;
        }
        // Concurrent misses may compute the same trials. Never serialize
        // simulations on the quadrature over the frequency distribution.
        let parts: Arc<[_]> = self.templates.iter().map(|t| t.line_parts(b1, width)).collect();
        let mut cache = self.line_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = lookup(&cache) {
            return existing;
        }
        if cache.len() == MAX_ENTRIES {
            cache.pop_front();
        }
        cache.push_back(LineTrials { b1, width, parts: Arc::clone(&parts) });
        parts
    }

    fn validate_solve_settings(
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
    ) -> Result<(), Error> {
        pools.validate()?;
        if !set.b1.is_finite()
            || set.b1 < 0.0
            || !set.b0_hz.is_finite()
            || !set.diffusion_m2_s.is_finite()
            || set.diffusion_m2_s < 0.0
            || !r2_prime_per_s.is_finite()
            || r2_prime_per_s < 0.0
            || !set.r2_prime_gauss_per_s.is_finite()
            || set.r2_prime_gauss_per_s < 0.0
            || !set.prune_tol.is_finite()
            || set.prune_tol < 0.0
            || !set.steady_tol.is_finite()
            || set.steady_tol < 0.0
            || set.max_states < 16
            || set.slice_samples.is_some_and(|n| n == 0 || n > MAX_SLICE_SAMPLES)
            || set.cycles.is_some_and(|c| c == 0 || c > MAX_CYCLES)
            || (set.cycles.is_none() && (set.max_cycles == 0 || set.max_cycles > MAX_CYCLES))
        {
            return Err(Kind::Usage.error("invalid PDG settings"));
        }
        Ok(())
    }

    fn plan_pulse_cuts(
        &self,
        pools: &TwoPool,
        set: &PdgSettings,
        eff_r2_prime: f64,
        has_vjp: bool,
    ) -> PulseCutPlan {
        let mut template_uses = vec![0usize; self.templates.len()];
        for raw in &self.raw_steps {
            if let RawStep::Pulse { map_idx, .. } = *raw {
                template_uses[map_idx] += 1;
            }
        }
        let memory_s = if pools.has_bound() { 8.0 * pools.t2_bound } else { 0.0 };
        let parts = self.line_trials(set.b1, eff_r2_prime);
        let pulses = template_uses.iter().sum::<usize>();
        let mut cut_occurrences = 0usize;
        let mut estimate = pulses;
        for (part, &uses) in parts.iter().zip(&template_uses) {
            let n = part.count;
            if n > 1 {
                cut_occurrences += uses;
                if cut_occurrences > MOST_CUT_PULSES {
                    break;
                }
                estimate = estimate.saturating_mul((2 * n - 1).saturating_pow(uses as u32));
            }
        }
        let limit_train = set.prune_tol > 0.
            && (!has_vjp || set.prune_vjp)
            && pulses > MOST_CUT_PULSES
            && cut_occurrences > 0
            && cut_occurrences <= MOST_CUT_PULSES
            && estimate > set.max_states;
        let whole = limit_train || cut_occurrences > MOST_CUT_PULSES;
        let line_error = parts
            .iter()
            .map(|p| if whole { p.whole_error } else { p.error })
            .fold(0.0_f64, f64::max);
        let mut cut_templates: Vec<PulseTemplate> = Vec::new();
        let cuts: Vec<Vec<(usize, [Shift; 2])>> = self
            .templates
            .iter()
            .zip(parts.iter())
            .map(|(t, part)| {
                let n = if whole { 1 } else { part.count };
                let pieces = if n > 1 { t.cut(n, self.slice_axis, memory_s) } else { Vec::new() };
                pieces
                    .into_iter()
                    .map(|(part, halves)| {
                        cut_templates.push(part);
                        (self.templates.len() + cut_templates.len() - 1, halves)
                    })
                    .collect()
            })
            .collect();
        PulseCutPlan { cut_templates, cuts, line_error, limit_train, estimate }
    }

    fn build_steps(
        &self,
        pools: &TwoPool,
        set: &PdgSettings,
        has_dephasing: bool,
        diff_scale: f64,
        cuts: &[Vec<(usize, [Shift; 2])>],
        vjp: &mut Option<(&[C], &mut Tape<'_>)>,
    ) -> Result<Vec<Step>, Error> {
        let mut steps = Vec::with_capacity(self.raw_steps.len());
        let mut pending = Shift::default();
        let mut occurrence = 0;
        let mut free_index = 0;
        for raw in &self.raw_steps {
            match *raw {
                RawStep::Free { interval, mut ramp, b0_c, mut diff_i1, mut diff_i2 } => {
                    let mut moment = interval.moment;
                    let mut dt = interval.duration_s;
                    if let Some((_, tape)) = vjp
                        && let Some(delta) = tape.deltas.get(free_index)
                    {
                        let scale = (dt + delta[0]) / dt;
                        if !scale.is_finite() || scale <= 0. {
                            return Err(Kind::Usage.error("adjusted interval must be positive"));
                        }
                        for a in 0..3 {
                            let dk = delta[a + 1];
                            moment[a] += dk;
                            diff_i2 += 2. * dk * ramp[a] + dt * dk * dk / 3.;
                            diff_i1[a] = scale * (diff_i1[a] + 0.5 * dt * dk);
                            ramp[a] = scale * (ramp[a] + dt * dk / 3.);
                        }
                        dt += delta[0];
                        diff_i2 *= scale;
                        if !dt.is_finite()
                            || !diff_i2.is_finite()
                            || moment.iter().any(|x| !x.is_finite())
                        {
                            return Err(Kind::Usage.error("free control overflow"));
                        }
                    }
                    let e2 = (-dt / pools.t2_water).exp();
                    let phase_ang = TAU * (set.b0_hz * dt + b0_c);
                    let rot_p_e2 = [phase_ang.cos() * e2, phase_ang.sin() * e2];

                    let z_zero =
                        pools.free(mt::State { water: [0.0; 3], bound: [0.0; 3] }, 0.0, dt);
                    let z_w1 =
                        pools.free(mt::State { water: [0.0, 0.0, 1.0], bound: [0.0; 3] }, 0.0, dt);
                    let z_b1 =
                        pools.free(mt::State { water: [0.0; 3], bound: [0.0, 0.0, 1.0] }, 0.0, dt);
                    let cw = z_zero.water[2];
                    let cb = z_zero.bound[2];
                    steps.push(Step::Free {
                        interval: Some(free_index),
                        ramp,
                        before: std::mem::take(&mut pending),
                        after: Shift::default(),
                        dt,
                        moment,
                        rot_p_e2,
                        cw,
                        cb,
                        a_ww: z_w1.water[2] - cw,
                        a_wb: z_b1.water[2] - cw,
                        a_bw: z_w1.bound[2] - cb,
                        a_bb: z_b1.bound[2] - cb,
                        diff_i1: if diff_scale > 0.0 { diff_i1 } else { [0.0; 3] },
                        diff_i2: if diff_scale > 0.0 { diff_i2 } else { 0.0 },
                    });
                    free_index += 1;
                }
                RawStep::Pulse { map_idx, halves, .. } => {
                    let mut play = |map_idx: usize, halves: [Shift; 2]| {
                        flush(&mut steps, &mut pending);
                        let [first_half, second_half] = halves.map(|mut half| {
                            if !has_dephasing {
                                half.tau = 0.0;
                            }
                            if diff_scale == 0.0 {
                                (half.dt, half.i1, half.i2) = (0.0, [0.0; 3], 0.0);
                            }
                            half
                        });
                        if let Some(Step::Free { after, .. }) = steps.last_mut() {
                            *after = first_half;
                        } else if !first_half.is_zero() {
                            steps.push(Step::instant(Shift::default(), first_half));
                        }
                        if let Some((_, tape)) = vjp {
                            tape.occurrences.push(occurrence);
                        }
                        steps.push(Step::Pulse { map_idx });
                        pending = second_half;
                    };
                    if cuts[map_idx].is_empty() {
                        play(map_idx, halves);
                    }
                    for &(part, halves) in &cuts[map_idx] {
                        play(part, halves);
                    }
                    occurrence += 1;
                }
                RawStep::Read { k_nominal, rx_rot } => {
                    flush(&mut steps, &mut pending);
                    steps.push(Step::Read {
                        k_demod: if set.demodulate { k_nominal } else { [0.0; 3] },
                        rx_rot,
                    });
                }
            }
        }
        flush(&mut steps, &mut pending);
        Ok(steps)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_slice_selective(
        &self,
        sl_ax: usize,
        steps: &[Step],
        templates: &[&PulseTemplate],
        specs: &[(&PulseTemplate, C)],
        pools: &TwoPool,
        r2_prime_per_s: f64,
        diff_scale: f64,
        set: &PdgSettings,
        line_error: f64,
        vjp: Option<(&[C], &mut Tape<'_>)>,
    ) -> Result<PdgResult, Error> {
        let n_readouts = self.program.readouts.len();
        let waves =
            slice_bandwidth(steps, sl_ax, self.pulse_moment) * self.voxel[sl_ax] * self.span[sl_ax];
        let resolving = waves.ceil().min(MAX_FIRST_SLABS as f64) as usize;
        let env = SlabEnv {
            steps,
            templates,
            pools,
            n_readouts,
            voxel: self.voxel,
            axis: sl_ax,
            span: self.span[sl_ax],
            r2_prime_per_s,
            diff_scale,
            set,
        };
        let finer = |n: usize| (n as f64 * SQRT_2).ceil() as usize;
        let most = MAX_SLICE_READOUTS / n_readouts.max(1) / 2;
        if let Some((_, tape)) = vjp {
            let mut result = env.differentiate(tape, specs, most, resolving)?;
            result.line_error = line_error;
            return Ok(result);
        }
        if let Some(ns) = set.slice_samples {
            if ns > most {
                return Err(Kind::Usage.error("too many slice samples for this number of readouts"));
            }
            let mut res = env.run(ns);
            let more = 2 * ns.max(resolving.min(most));
            let left = 1.0 - (ns as f64 / more as f64).powi(2);
            res.grade_slices(ns, largest_difference(&res, &env.run(more)) / left);
            res.line_error = line_error;
            return Ok(res);
        }
        if most == 0 {
            return Err(Kind::Usage.error("too many readouts for a slice-selective pulse"));
        }
        let mut ns = resolving.max(MIN_SLABS).min(most);
        let mut res = env.run(ns);
        let mut before: Option<PdgResult> = None;
        loop {
            ns = finer(ns);
            let next = env.run(ns);
            let error = before
                .iter()
                .chain(std::iter::once(&res))
                .map(|coarse| largest_difference(&next, coarse))
                .fold(0.0_f64, f64::max);
            before = Some(std::mem::replace(&mut res, next));
            res.grade_slices(ns, error);
            res.line_error = line_error;
            if res.slices_resolved || finer(ns) > MAX_AUTO_SLABS.min(2 * most) {
                return Ok(res);
            }
        }
    }

    fn solve(
        &self,
        pools: &TwoPool,
        r2_prime_per_s: f64,
        set: &PdgSettings,
        mut vjp: Option<(&[C], &mut Tape<'_>)>,
    ) -> Result<PdgResult, Error> {
        Self::validate_solve_settings(pools, r2_prime_per_s, set)?;
        let diff_scale = set.diffusion_m2_s * TAU * TAU;
        let has_dephasing = r2_prime_per_s > 0.0 || set.r2_prime_gauss_per_s > 0.0;
        let eff_r2_prime = r2_prime_per_s + set.r2_prime_gauss_per_s;

        let PulseCutPlan { cut_templates, cuts, line_error, limit_train, estimate } =
            self.plan_pulse_cuts(pools, set, eff_r2_prime, vjp.is_some());
        let mut steps = self.build_steps(pools, set, has_dephasing, diff_scale, &cuts, &mut vjp)?;
        let templates: Vec<&PulseTemplate> = self.templates.iter().chain(&cut_templates).collect();

        let bounded = vlab_primitives::bloch::stays_in_sphere(
            pools.r1_water,
            1.0 / pools.t2_water,
            pools.k_water_to_bound(),
        );
        let finalize = |result: PdgResult, span| {
            let mut result = result.finalize(set, span, bounded)?;
            if limit_train {
                result.warnings.push(format!(
                    "PDG kept RF pulses whole: estimated {} pathways with T2' subdivisions exceed max_states {}; check line_error",
                    estimate, set.max_states
                ));
            }
            Ok(result)
        };

        let mut specs = Vec::new();
        if let Some((controls, tape)) = &mut vjp {
            let mut known = HashMap::new();
            let indices = steps.iter_mut().filter_map(|s| match s {
                Step::Pulse { map_idx } => Some(map_idx),
                _ => None,
            });
            for (idx, &i) in indices.zip(&tape.occurrences) {
                let control = controls.get(i).copied().unwrap_or([1., 0.]);
                *idx = *known.entry((*idx, control.map(f64::to_bits))).or_insert_with(|| {
                    specs.push((templates[*idx], control));
                    specs.len() - 1
                });
            }
        }

        if let Some(sl_ax) = self.slice_axis {
            let res = self.solve_slice_selective(
                sl_ax,
                &steps,
                &templates,
                &specs,
                pools,
                r2_prime_per_s,
                diff_scale,
                set,
                line_error,
                vjp,
            )?;
            return finalize(res, self.span[sl_ax]);
        }

        let pulse_maps: Vec<mt::Map> = if let Some((_, tape)) = &mut vjp {
            specs
                .iter()
                .map(|(template, control)| {
                    let (m, d) = template.with_derivatives(pools, set, 0., *control);
                    tape.derivatives.push(d);
                    m
                })
                .collect()
        } else {
            templates
                .iter()
                .map(|t| t.pulse_map(pools, set.b1, set.b0_hz, 0., set.lineshape))
                .collect()
        };
        let env = LayerEnv {
            steps: &steps,
            pulse_maps: &pulse_maps,
            pools,
            n_readouts: self.program.readouts.len(),
            voxel: self.voxel,
            r2_prime_per_s,
            diff_scale,
            set,
        };
        let result = if let Some((_, tape)) = vjp {
            let outcome = super::layer::run::<3>(&env, None, tape)?;
            if let Some(saved) = &mut tape.deferred {
                saved.steps = steps;
                saved.maps = pulse_maps;
            }
            outcome
        } else {
            run_pdg_layer(&env, None)
        };
        finalize(PdgResult { line_error, ..result }, 1.)
    }
}

/// Runs a Phase Distribution Graph (PDG) simulation of a Pulseq sequence for a 1-pool or
/// 2-pool MT tissue (`TwoPool` + `r2_prime_per_s = max(1/T2* - 1/T2, 0)`).
pub fn simulate(
    seq: &Sequence,
    pools: &TwoPool,
    r2_prime_per_s: f64,
    set: &PdgSettings,
) -> Result<PdgResult, Error> {
    Prepared::new(seq)?.simulate(pools, r2_prime_per_s, set)
}

/// Largest wavenumber in cycles/m that a grid of sub-slabs has to resolve: the profile of a
/// pulse on top of the dephasing collected over two successive intervals between pulses.
fn slice_bandwidth(steps: &[Step], axis: usize, pulse_moment: f64) -> f64 {
    let mut largest = 0.0_f64;
    let (mut previous, mut k, mut peak) = (0.0_f64, 0.0_f64, 0.0_f64);
    // Two rounds, because the interval after the last pulse runs on into the next cycle.
    for step in steps.iter().chain(steps) {
        match step {
            Step::Free { before, after, moment, .. } => {
                k += before.k[axis] + moment[axis] + after.k[axis];
                peak = peak.max(k.abs());
                largest = largest.max(previous + peak);
            }
            Step::Pulse { .. } => {
                previous = peak;
                (k, peak) = (0.0, 0.0);
            }
            Step::Read { .. } => {}
        }
    }
    largest + pulse_moment
}

fn largest_difference(a: &PdgResult, b: &PdgResult) -> f64 {
    if a.transverse.iter().chain(&b.transverse).any(|p| !(p[0].is_finite() && p[1].is_finite())) {
        return f64::NAN;
    }
    a.transverse
        .iter()
        .zip(&b.transverse)
        .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
        .fold(0.0_f64, f64::max)
}

struct SlabEnv<'a> {
    steps: &'a [Step],
    templates: &'a [&'a PulseTemplate],
    pools: &'a TwoPool,
    n_readouts: usize,
    voxel: Vec3,
    axis: usize,
    span: f64,
    r2_prime_per_s: f64,
    diff_scale: f64,
    set: &'a PdgSettings,
}

impl SlabEnv<'_> {
    fn run(&self, ns: usize) -> PdgResult {
        let Self { steps, templates, pools, n_readouts, voxel, axis, span, .. } = *self;
        let set = self.set;
        let total_span = voxel[axis] * span;
        let dz = total_span / ns as f64;
        // Precompute non-selective pulse maps once instead of repeating them across all `ns` slabs.
        let shared_maps: Vec<Option<mt::Map>> = templates
            .iter()
            .map(|t| {
                t.slice_grad_hz_per_m
                    .is_none()
                    .then(|| t.pulse_map(pools, set.b1, set.b0_hz, 0.0, set.lineshape))
            })
            .collect();
        let layer_results: Vec<PdgResult> = (0..ns)
            .into_par_iter()
            .map(|s| {
                let z_s = ((s as f64 + 0.5) / ns as f64 - 0.5) * total_span;
                let pulse_maps: Vec<mt::Map> = templates
                    .iter()
                    .zip(&shared_maps)
                    .map(|(t, cached)| {
                        cached.unwrap_or_else(|| {
                            t.pulse_map(pools, set.b1, set.b0_hz, z_s, set.lineshape)
                        })
                    })
                    .collect();
                let env = LayerEnv {
                    steps,
                    pulse_maps: &pulse_maps,
                    pools,
                    n_readouts,
                    voxel,
                    r2_prime_per_s: self.r2_prime_per_s,
                    diff_scale: self.diff_scale,
                    set,
                };
                run_pdg_layer(&env, Some((axis, z_s, dz)))
            })
            .collect();

        self.assemble(&layer_results)
    }

    fn assemble(&self, layer_results: &[PdgResult]) -> PdgResult {
        let ns = layer_results.len();
        let Self { span, n_readouts, set, .. } = *self;
        let scale_trans = span / ns as f64;
        let inv_ns = 1.0 / ns as f64;
        let mut trans = vec![[0.0_f64; 2]; n_readouts];
        let mut long = vec![0.0_f64; n_readouts];
        let mut cycles_run = 0usize;
        let mut converged = true;
        let mut peak_states = 0usize;
        let mut final_states = 0usize;
        let mut pruned_bound = 0.0_f64;

        let mut cycle_transverse: Option<Vec<Vec<[f64; 2]>>> = if set.record_all_cycles {
            let max_c = layer_results
                .iter()
                .filter_map(|r| r.cycle_transverse.as_ref().map(Vec::len))
                .max()
                .unwrap_or(0);
            let mut acc = vec![vec![[0.0_f64; 2]; n_readouts]; max_c];
            for r in layer_results {
                if let Some(hist) = &r.cycle_transverse
                    && !hist.is_empty()
                {
                    for (ci, row_dst) in acc.iter_mut().enumerate() {
                        let row_src = &hist[ci.min(hist.len() - 1)];
                        for (dst, src) in row_dst.iter_mut().zip(row_src) {
                            dst[0] += src[0] * scale_trans;
                            dst[1] += src[1] * scale_trans;
                        }
                    }
                }
            }
            Some(acc)
        } else {
            None
        };

        for r in layer_results {
            for (dst, src) in trans.iter_mut().zip(&r.transverse) {
                dst[0] += src[0] * scale_trans;
                dst[1] += src[1] * scale_trans;
            }
            for (dst, &src) in long.iter_mut().zip(&r.longitudinal) {
                *dst += src * inv_ns;
            }
            cycles_run = cycles_run.max(r.cycles_run);
            converged &= r.converged;
            peak_states = peak_states.max(r.peak_states);
            final_states = final_states.max(r.final_states);
            pruned_bound += r.pruned_bound * scale_trans;
        }
        let _ = &mut cycle_transverse;

        PdgResult {
            transverse: trans,
            longitudinal: long,
            cycle_transverse,
            cycles_run,
            converged,
            peak_states,
            final_states,
            pruned_bound,
            slice_samples: ns,
            slice_error: 0.0,
            slices_resolved: true,
            line_error: 0.0,
            within_tolerance: converged && pruned_bound <= 1e-2,
            warnings: Vec::new(),
        }
    }
}

impl SlabEnv<'_> {
    // Bound the memory footprint to a single reverse tape, even for thousands
    // of sub-slabs. Only the signal and the summed gradient survive a grid.
    fn differentiate(
        &self,
        tape: &mut Tape<'_>,
        specs: &[(&PulseTemplate, C)],
        most: usize,
        resolving: usize,
    ) -> Result<PdgResult, Error> {
        let Self {
            steps,
            pools,
            n_readouts,
            voxel,
            axis,
            span,
            r2_prime_per_s,
            diff_scale,
            set,
            ..
        } = *self;
        if most == 0 || set.slice_samples.is_some_and(|n| n > most) {
            return Err(Kind::Usage.error("too many slice samples for this number of readouts"));
        }
        let shared: Vec<_> = specs
            .iter()
            .map(|(t, c)| {
                t.slice_grad_hz_per_m.is_none().then(|| t.with_derivatives(pools, set, 0., *c))
            })
            .collect();
        let mut maps = Vec::with_capacity(specs.len());
        let mut grid = |ns: usize| -> Result<RfVjp, Error> {
            let dz = voxel[axis] * span / ns as f64;
            let mut layers = Vec::with_capacity(ns);
            let mut gradient = vec![[0.; 2]; tape.gradient.len()];
            let mut free_gradient = vec![[0.; 4]; tape.free.len()];
            for s in 0..ns {
                let z = ((s as f64 + 0.5) / ns as f64 - 0.5) * voxel[axis] * span;
                maps.clear();
                tape.reset_layer();
                tape.derivatives.clear();
                for ((t, c), cached) in specs.iter().zip(&shared) {
                    let (m, d) = cached.unwrap_or_else(|| t.with_derivatives(pools, set, z, *c));
                    maps.push(m);
                    tape.derivatives.push(d);
                }
                let env = LayerEnv {
                    steps,
                    pulse_maps: &maps,
                    pools,
                    n_readouts,
                    voxel,
                    r2_prime_per_s,
                    diff_scale,
                    set,
                };
                let layer = super::layer::run::<3>(&env, Some((axis, z, dz)), tape)?;
                if !layer.converged || !tape.finite() {
                    return Err(
                        Kind::Unsettled.error("PDG derivatives did not converge in the slice")
                    );
                }
                layers.push(layer);
                for (sum, &v) in gradient
                    .iter_mut()
                    .flatten()
                    .zip(tape.gradient.iter().flatten())
                    .chain(free_gradient.iter_mut().flatten().zip(tape.free.iter().flatten()))
                {
                    *sum += v * span / ns as f64;
                }
            }
            Ok(RfVjp { signal: self.assemble(&layers), gradient, free_gradient })
        };
        let mut n = set.slice_samples.unwrap_or_else(|| resolving.max(MIN_SLABS).min(most));
        let mut coarse = grid(n)?;
        loop {
            let more = if set.slice_samples.is_some() {
                2 * n.max(resolving.min(most))
            } else {
                (n as f64 * SQRT_2).ceil() as usize
            };
            let fine = grid(more)?;
            let factor = if set.slice_samples.is_some() {
                1. - (n as f64 / more as f64).powi(2)
            } else {
                1.
            };
            let error = largest_difference(&coarse.signal, &fine.signal) / factor;
            let ok = coarse
                .gradient
                .iter()
                .flatten()
                .zip(fine.gradient.iter().flatten())
                .chain(
                    coarse.free_gradient.iter().flatten().zip(fine.free_gradient.iter().flatten()),
                )
                .all(|(a, b)| {
                    (a - b).abs() <= super::SLICE_TOL * factor * b.abs().max(super::SMALL_SIGNAL)
                });
            let (mut current, ns) =
                if set.slice_samples.is_some() { (coarse, n) } else { (fine, more) };
            current.signal.grade_slices(ns, error);
            if current.signal.slices_resolved && ok {
                tape.gradient = current.gradient;
                tape.free = current.free_gradient;
                return Ok(current.signal);
            }
            if set.slice_samples.is_some()
                || (more as f64 * SQRT_2).ceil() as usize > MAX_AUTO_SLABS.min(2 * most)
            {
                return Err(Kind::Unsettled
                    .error("slice signal or derivative unresolved, increase slice samples"));
            }
            coarse = current;
            n = more;
        }
    }
}

impl Prepared {
    /// Evaluate a batch of 1-pool PDG cells `(T1, T2, R2', B1, B0)` in parallel on Apple Silicon
    /// Metal GPU (`--features metal` on macOS). Returns `out[cell][readout]` (`[re, im]`).
    pub fn eval_batch_metal(
        &self,
        cells: &[PdgBatchCell],
        set: &PdgSettings,
    ) -> Result<Vec<Vec<[f64; 2]>>, Error> {
        use vlab_metal::{
            GpuPdgCellC, GpuPdgPulseC, GpuPdgStepC, PdgGpuParamsC, is_available, pdg_batch_gpu,
        };
        if !is_available() {
            return Err(Kind::Refused
                .error("build vlab with `--features metal` on macOS for Metal GPU PDG"));
        }
        if self.slice_axis.is_some() {
            return Err(Kind::Refused
                .error("Metal PDG batch handles non-selective sequences; use CPU Prepared::eval for 1D slice-selective RF"));
        }
        if self.templates.len() > 16 {
            return Err(Kind::Refused.error("Metal PDG batch supports at most 16 pulse templates"));
        }
        let n_readouts =
            self.raw_steps.iter().filter(|s| matches!(s, RawStep::Read { .. })).count();
        if n_readouts == 0 || n_readouts > 64 {
            return Err(Kind::Refused.error("Metal PDG batch supports 1..=64 readouts per cycle"));
        }
        if cells.is_empty() {
            return Ok(Vec::new());
        }

        // Pack pulse template RF waveforms
        let mut gpu_pulses = Vec::with_capacity(self.templates.len());
        let mut rf_b1: Vec<[f32; 2]> = Vec::new();
        for t in &self.templates {
            if t.b0_eddy_hz.iter().any(|&v| v.abs() > 1e-6) {
                return Err(Kind::Refused
                    .error("Metal PDG batch does not accelerate time-varying B0 eddy during RF"));
            }
            let offset = rf_b1.len() as u32;
            for &(bx, by) in &t.rf.b1 {
                rf_b1.push([bx as f32, by as f32]);
            }
            gpu_pulses.push(GpuPdgPulseC {
                offset,
                len: t.rf.b1.len() as u32,
                dt_s: t.rf.dt as f32,
                carrier_hz: t.carrier_hz as f32,
            });
        }

        // Pack sequence steps (merging pulse-half shifts into adjacent Free intervals)
        let mut gpu_steps: Vec<GpuPdgStepC> = Vec::new();
        let mut pending = Shift::default();
        let mut read_cursor = 0u32;
        let flush_gpu = |steps: &mut Vec<GpuPdgStepC>, pend: &mut Shift| {
            if !pend.is_zero() {
                let s = std::mem::take(pend);
                steps.push(GpuPdgStepC {
                    kind: 1,
                    u0: 0,
                    u1: 0,
                    u2: 0,
                    a: [0.0, 0.0, 0.0, 0.0],
                    b: [0.0, s.tau as f32, s.k[0] as f32, s.k[1] as f32],
                    c: [s.k[2] as f32, 0.0, 0.0, 0.0],
                });
            }
        };
        for raw in &self.raw_steps {
            match *raw {
                RawStep::Free { interval, b0_c, .. } => {
                    let bef = std::mem::take(&mut pending);
                    gpu_steps.push(GpuPdgStepC {
                        kind: 1,
                        u0: 0,
                        u1: 0,
                        u2: 0,
                        a: [
                            interval.moment[0] as f32,
                            interval.moment[1] as f32,
                            interval.moment[2] as f32,
                            interval.duration_s as f32,
                        ],
                        b: [b0_c as f32, bef.tau as f32, bef.k[0] as f32, bef.k[1] as f32],
                        c: [bef.k[2] as f32, 0.0, 0.0, 0.0],
                    });
                }
                RawStep::Pulse { map_idx, halves, .. } => {
                    flush_gpu(&mut gpu_steps, &mut pending);
                    let [first_half, second_half] = halves;
                    if let Some(last) = gpu_steps.last_mut()
                        && last.kind == 1
                    {
                        last.b[1] += first_half.tau as f32;
                        last.c[1] += first_half.k[0] as f32;
                        last.c[2] += first_half.k[1] as f32;
                        last.c[3] += first_half.k[2] as f32;
                    } else if !first_half.is_zero() {
                        gpu_steps.push(GpuPdgStepC {
                            kind: 1,
                            u0: 0,
                            u1: 0,
                            u2: 0,
                            a: [0.0; 4],
                            b: [0.0, first_half.tau as f32, 0.0, 0.0],
                            c: [
                                0.0,
                                first_half.k[0] as f32,
                                first_half.k[1] as f32,
                                first_half.k[2] as f32,
                            ],
                        });
                    }
                    gpu_steps.push(GpuPdgStepC {
                        kind: 0,
                        u0: map_idx as u32,
                        u1: 0,
                        u2: 0,
                        a: [0.0; 4],
                        b: [0.0; 4],
                        c: [0.0; 4],
                    });
                    pending = second_half;
                }
                RawStep::Read { k_nominal, rx_rot } => {
                    flush_gpu(&mut gpu_steps, &mut pending);
                    let kd = if set.demodulate { k_nominal } else { [0.0; 3] };
                    gpu_steps.push(GpuPdgStepC {
                        kind: 2,
                        u0: read_cursor,
                        u1: 0,
                        u2: 0,
                        a: [kd[0] as f32, kd[1] as f32, kd[2] as f32, 0.0],
                        b: [rx_rot[0] as f32, rx_rot[1] as f32, 0.0, 0.0],
                        c: [0.0; 4],
                    });
                    read_cursor += 1;
                }
            }
        }
        flush_gpu(&mut gpu_steps, &mut pending);

        let gpu_cells: Vec<GpuPdgCellC> = cells
            .iter()
            .map(|c| GpuPdgCellC {
                relax_b1: [
                    (1.0 / c.t1_s.max(1e-6)) as f32,
                    (1.0 / c.t2_s.max(1e-6)) as f32,
                    c.r2_prime_per_s.max(0.0) as f32,
                    (set.b1 * c.b1_rel) as f32,
                ],
                b0_pad: [(set.b0_hz + c.b0_hz) as f32, 0.0, 0.0, 0.0],
            })
            .collect();

        let params = PdgGpuParamsC {
            n_cells: gpu_cells.len() as u32,
            n_steps: gpu_steps.len() as u32,
            n_pulses: gpu_pulses.len() as u32,
            n_readouts: n_readouts as u32,
            max_cycles: set.max_cycles.min(MAX_CYCLES) as u32,
            fixed_cycles: set.cycles.unwrap_or(0) as u32,
            prune_tol: set.prune_tol.max(0.0) as f32,
            steady_tol: set.steady_tol.max(1e-7) as f32,
            gamma_rad_s_t: vlab_primitives::GAMMA as f32,
            diffusion_m2_s: set.diffusion_m2_s.max(0.0) as f32,
            r2_prime_gauss: set.r2_prime_gauss_per_s.max(0.0) as f32,
            _pad: 0.0,
            voxel_m: [self.voxel[0] as f32, self.voxel[1] as f32, self.voxel[2] as f32, 0.0],
        };
        let flat = pdg_batch_gpu(&params, &gpu_cells, &gpu_steps, &gpu_pulses, &rf_b1)?;
        Ok(flat.chunks_exact(n_readouts).map(|ch| ch.to_vec()).collect())
    }
}

/// One cell `(T1, T2, R2', B1_rel, B0_hz)` submitted to [`Prepared::eval_batch_metal`].
#[derive(Clone, Copy, Debug)]
pub struct PdgBatchCell {
    pub t1_s: f64,
    pub t2_s: f64,
    pub r2_prime_per_s: f64,
    pub b1_rel: f64,
    pub b0_hz: f64,
}
