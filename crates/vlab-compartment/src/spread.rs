//! Exact Cauchy frequency-spread integration for exchanging water compartments with unequal T2'.
//!
//! When water pools with different `R2' = 1/T2* - 1/T2` exchange, a spin's accumulated
//! dephasing depends on its entire residence-time history across pools, not merely on the pool it
//! occupies at readout. Assigning each pool `p` a static frequency offset `R2'_p * u / (2*pi)`
//! driven by a shared standard Cauchy variable `u ~ 1 / (pi * (1 + u^2))` reproduces the exact
//! coupled Bloch-McConnell-Torrey-MT dynamics (including finite-duration RF pulses, gradients,
//! diffusion, flow, bound pools and restricted walls).
//!
//! We evaluate the integral under the conformal change of variables `u = S * sinh(t)` on
//! `[-T_MAX, T_MAX]`, where the Cauchy density becomes
//! `w(t) = S * cosh(t) / (pi * (1 + (S * sinh(t))^2))`, decaying exponentially in `|t|`.
//! A nested trapezoidal rule halves the step `h` while reusing every prior evaluation,
//! assigns the tiny exact tail mass `atan(1 / (S * sinh(T_MAX))) / pi` to each endpoint so the
//! weights sum to 1 identically (preserving equilibrium `Mz` to machine precision), and executes
//! in fixed-size parallel chunks for deterministic bitwise reduction and `O(threads)` memory.

use super::*;

/// Horizontal stretch of `u = SCALE * sinh(t)`. `SCALE = 2` balances Nyquist spacing near `u = 0`
/// against rapid coverage of the far off-resonance tail.
const SCALE: f64 = 2.0;
/// Half-width in `t`. At `T_MAX = 8`, `u_max = 2 * sinh(8) ≈ 2981` and the residual tail per side is
/// `atan(1 / u_max) / pi ≈ 1.07e-4`. It gets the value at the end, so the error is that share of
/// what still changes beyond it: well below `TOL`.
const T_MAX: f64 = 8.0;
/// Absolute convergence tolerance (as a share of `model.m0`) between nested levels across all
/// readouts, compartments, longitudinal components and extra voxel places.
const TOL: f64 = 2e-4;
/// Initial half-step count `M` (`2*M + 1 = 25` nodes).
const INIT_HALF_STEPS: usize = 12;
/// Maximum half-step count (`2*M + 1 = 1537` nodes) before stopping with a warning.
const MAX_HALF_STEPS: usize = 768;
/// A frequency in the tail counts for less than one in the middle, so there the same error of the
/// average leaves more room. This is how much of it is used. Far beyond it (1000 times) the stored
/// magnetisation of a single frequency can exceed its equilibrium, which stops the run.
const MOST_EASE: f64 = 30.0;
/// Deterministic chunk size for parallel node evaluation (keeps in-flight memory `O(CHUNK)`).
const CHUNK: usize = 32;
/// Small initial row capacity for per-thread reusable EPG buffers (`r2_prime = 0` inside each node).
const WORKER_ROWS: usize = 256;

const UNCONVERGED: &str =
    "exchange between pools with unequal T2': frequency quadrature did not reach tolerance";

/// Returns true when the model has an active water-exchange link between pools with different `R2'`.
pub(super) fn has_unequal_exchanging_t2_prime(model: &VoxelModel) -> bool {
    model.water_exchange.iter().any(|ex| {
        ex.rate > 0.0
            && (model.water[ex.from].r2_prime() - model.water[ex.to].r2_prime()).abs() > 1e-6
    })
}

/// Builds `(base_model, rates_hz)` if the model needs exact unequal-T2' exchange integration.
/// `base_model` sets `t2star = t2` on every water pool so the shared `Timeline` does not split RF
/// pulses for `T2'` and each fixed-`u` run stays compact.
pub(super) fn base_for(model: &VoxelModel) -> Option<(VoxelModel, Vec<f64>)> {
    has_unequal_exchanging_t2_prime(model).then(|| base_from(model))
}

/// Largest error of `M / M0` that a strong pulse kept in one piece may make during its T2' decay
/// before the line is followed frequency by frequency.
pub(super) const MOST_WHOLE_ERROR: f64 = 5e-3;

pub(super) fn base_from(model: &VoxelModel) -> (VoxelModel, Vec<f64>) {
    let mut base_model = model.clone();
    let mut rates_hz = Vec::with_capacity(model.water.len());
    for wp in &mut base_model.water {
        rates_hz.push(wp.r2_prime() / (2.0 * PI));
        wp.t2star = wp.t2;
    }
    (base_model, rates_hz)
}

/// Precomputed data for Cauchy frequency-spread integration, shared across all `b0` queries.
pub(super) struct SpreadData {
    pub(super) base_model: VoxelModel,
    rates_hz: Vec<f64>,
    /// Minimum half-step count required before accepting convergence (Nyquist guard at `u = 0`).
    min_half_steps: usize,
}

impl SpreadData {
    pub(super) fn from_timeline(
        base_model: VoxelModel,
        rates_hz: Vec<f64>,
        tl: &Timeline,
        orig_model: &VoxelModel,
    ) -> Self {
        let (mut before, mut since, mut span) = (0.0_f64, 0.0_f64, 0.0_f64);
        for op in &tl.ops {
            match op {
                StepOp::Free(segs) | StepOp::GradOnly(segs) => {
                    since += segs.iter().map(|s| s.dt).sum::<f64>();
                }
                StepOp::Read(_) => span = span.max(before + since),
                StepOp::Pulse { .. } => {
                    if since >= 1e-3 {
                        before = since;
                        since = 0.0;
                    }
                }
            }
        }
        // Transverse magnetisation of pool `p` decays as `exp(-t / T2_p)`, so a long inversion
        // delay or TR cannot carry phase beyond a few `T2_p`. Bounding by `4 * T2_p` avoids
        // forcing hundreds of extra nodes on IR/FLAIR sequences while keeping the Nyquist guard
        // tight on every echo with live transverse signal.
        let phi_scale = orig_model
            .water
            .iter()
            .map(|wp| wp.r2_prime() * span.min(4.0 * wp.t2))
            .fold(0.0_f64, f64::max);
        // At `u = 0`, spacing is `du = SCALE * T_MAX / M`. Require `du <= pi / phi_scale` before
        // early termination so fast oscillations cannot falsely agree at coarse levels.
        let needed = (SCALE * T_MAX * phi_scale / PI).ceil().max(0.0) as usize;
        let min_half_steps = needed.clamp(24, 192);
        Self { base_model, rates_hz, min_half_steps }
    }

    pub(super) fn integrate(
        &self,
        single: &SinglePrepared<'_>,
        set: Settings,
    ) -> Result<Output, Error> {
        let n_read = single.program.readouts.len();
        let n_places = single.places.len();
        let n_water = self.base_model.water.len();
        let n_bound = self.base_model.bound.len();
        let first_limit = MAX_STATES;
        let second_limit = refined_limit(&self.base_model);
        let limits = (first_limit, second_limit);

        let u_max = SCALE * T_MAX.sinh();
        let tail_each = (1.0 / u_max).atan() / PI;

        // `integrate_using` counts the offset as `bloch` does.
        let pulses: Vec<RfPlan> = (single.timeline.rf.iter())
            .map(|part| RfPlan::new(&self.base_model, part, set.b1, -set.b0))
            .collect::<Result<_, _>>()?;

        let mut m = INIT_HALF_STEPS;
        let mut h = T_MAX / m as f64;

        let mut core = Accum::new(n_read, n_places, n_water, n_bound);
        let mut core_weight = 0.0_f64;
        let mut endpoints = Accum::new(n_read, n_places, n_water, n_bound);
        let mut meta = Meta::default();

        // Level 0: `2*m + 1` nodes `t_k = -T_MAX + k * h` for `k = 0..=2*m`.
        let level0: Vec<(f64, f64, bool)> = (0..=2 * m)
            .map(|k| {
                let t = -T_MAX + k as f64 * h;
                let end = k == 0 || k == 2 * m;
                let w = cauchy_weight(t) * h * if end { 0.5 } else { 1.0 };
                (SCALE * t.sinh(), w, end)
            })
            .collect();
        self.eval_batch(single, set, limits, &pulses, &level0, |out, w, end| {
            core.add_weighted(&out, w);
            core_weight += w;
            if end {
                endpoints.add_weighted(&out, tail_each);
            }
            meta.absorb(&out);
        })?;

        let core_target = 1.0 - 2.0 * tail_each;
        let mut prev = core.combined(core_target / core_weight, &endpoints);
        let tol = TOL * self.base_model.m0;
        let mut converged = false;

        while m < MAX_HALF_STEPS {
            // New odd midpoints: `-T_MAX + (k + 0.5) * h` for `k = 0..2*m`.
            let nodes: Vec<(f64, f64, bool)> = (0..2 * m)
                .map(|k| {
                    let t = -T_MAX + (k as f64 + 0.5) * h;
                    (SCALE * t.sinh(), cauchy_weight(t) * h, false)
                })
                .collect();
            let mut mid = Accum::new(n_read, n_places, n_water, n_bound);
            let mut mid_weight = 0.0_f64;
            self.eval_batch(single, set, limits, &pulses, &nodes, |out, w, _| {
                mid.add_weighted(&out, w);
                mid_weight += w;
                meta.absorb(&out);
            })?;
            core.blend_half(&mid);
            core_weight = 0.5 * (core_weight + mid_weight);
            let cur = core.combined(core_target / core_weight, &endpoints);
            let diff = cur.max_diff(&prev, self.base_model.m0);
            prev = cur;
            m *= 2;
            h *= 0.5;
            if m >= self.min_half_steps && diff.is_finite() && diff < tol {
                converged = true;
                break;
            }
        }

        if !converged {
            add_new(&mut meta.warnings, vec![UNCONVERGED]);
        }

        Ok(prev.into_output(meta, single.program))
    }

    fn eval_batch(
        &self,
        single: &SinglePrepared<'_>,
        set: Settings,
        limits: (usize, usize),
        pulses: &[RfPlan],
        nodes: &[(f64, f64, bool)],
        mut fold: impl FnMut(Output, f64, bool),
    ) -> Result<(), Error> {
        let base_freqs: Vec<f64> = self.base_model.water.iter().map(|w| w.freq_offset_hz).collect();
        let walls = Walls::with_axes(&self.base_model, single.gradient_axes);
        let (c, n, a) = (self.base_model.water.len(), self.base_model.z_len(), walls.len.max(1));

        // Only a pulse that selects a slice makes so many pathways that this saves time.
        let most_ease = if single.timeline.trains.is_empty() { 1.0 } else { MOST_EASE };
        for chunk in nodes.chunks(CHUNK) {
            let results: Vec<Result<(Output, f64, bool), Error>> = chunk
                .par_iter()
                .map_init(
                    || (self.base_model.clone(), Workspace::with_capacity(c, n, a, WORKER_ROWS)),
                    |(model, work), &(u, w, end)| {
                        for ((wp, &f0), &rate) in
                            model.water.iter_mut().zip(&base_freqs).zip(&self.rates_hz)
                        {
                            wp.freq_offset_hz = f0 + rate * u;
                        }
                        let ease = (cauchy_weight(0.0) / cauchy_density(u)).clamp(1.0, most_ease);
                        let node = Node { pulses, ease };
                        let out = single.with_limits_using(model, set, limits, node, work)?;
                        Ok((out, w, end))
                    },
                )
                .collect();
            for item in results {
                let (out, w, end) = item?;
                fold(out, w, end);
            }
        }
        Ok(())
    }
}

#[inline]
fn cauchy_weight(t: f64) -> f64 {
    cauchy_density(SCALE * t.sinh())
}

/// The same for `u = SCALE * sinh(t)`.
#[inline]
fn cauchy_density(u: f64) -> f64 {
    SCALE.hypot(u) / (PI * (1.0 + u * u))
}

#[derive(Default)]
struct Meta {
    wall_reach: f64,
    cycles_run: usize,
    unsettled: bool,
    missing_envelope: f64,
    warnings: Vec<&'static str>,
    notes: Vec<&'static str>,
}

impl Meta {
    fn absorb(&mut self, out: &Output) {
        self.wall_reach = self.wall_reach.max(out.wall_reach);
        self.cycles_run = self.cycles_run.max(out.cycles_run);
        self.unsettled |= !out.converged;
        self.missing_envelope = self.missing_envelope.max(out.missing_envelope);
        add_new(&mut self.warnings, out.warnings.clone());
        add_new(&mut self.notes, out.notes.clone());
    }
}

#[derive(Clone)]
struct Accum {
    total: Vec<(f64, f64)>,
    places: Vec<Vec<(f64, f64)>>,
    compartments: Vec<Vec<(f64, f64)>>,
    longitudinal: Vec<Vec<f64>>,
    bound_mz: Vec<Vec<f64>>,
}

impl Accum {
    fn new(n_read: usize, n_places: usize, n_water: usize, n_bound: usize) -> Self {
        Self {
            total: vec![(0.0, 0.0); n_read],
            places: vec![vec![(0.0, 0.0); n_read]; n_places],
            compartments: vec![vec![(0.0, 0.0); n_read]; n_water],
            longitudinal: vec![vec![0.0; n_read]; n_water],
            bound_mz: vec![vec![0.0; n_read]; n_bound],
        }
    }

    fn add_weighted(&mut self, out: &Output, w: f64) {
        for (dst, &(re, im)) in self.total.iter_mut().zip(&out.total) {
            dst.0 += w * re;
            dst.1 += w * im;
        }
        for (dst_p, src_p) in self.places.iter_mut().zip(&out.places) {
            for (dst, &(re, im)) in dst_p.iter_mut().zip(src_p) {
                dst.0 += w * re;
                dst.1 += w * im;
            }
        }
        for (dst_c, src_c) in self.compartments.iter_mut().zip(&out.compartments) {
            for (dst, &(re, im)) in dst_c.iter_mut().zip(src_c) {
                dst.0 += w * re;
                dst.1 += w * im;
            }
        }
        for (dst_z, src_z) in self.longitudinal.iter_mut().zip(&out.longitudinal) {
            for (dst, &v) in dst_z.iter_mut().zip(src_z) {
                *dst += w * v;
            }
        }
        for (dst_b, src_b) in self.bound_mz.iter_mut().zip(&out.bound_mz) {
            for (dst, &v) in dst_b.iter_mut().zip(src_b) {
                *dst += w * v;
            }
        }
    }

    fn blend_half(&mut self, mid: &Self) {
        for (a, b) in self.total.iter_mut().zip(&mid.total) {
            a.0 = 0.5 * (a.0 + b.0);
            a.1 = 0.5 * (a.1 + b.1);
        }
        for (ap, bp) in self.places.iter_mut().zip(&mid.places) {
            for (a, b) in ap.iter_mut().zip(bp) {
                a.0 = 0.5 * (a.0 + b.0);
                a.1 = 0.5 * (a.1 + b.1);
            }
        }
        for (ac, bc) in self.compartments.iter_mut().zip(&mid.compartments) {
            for (a, b) in ac.iter_mut().zip(bc) {
                a.0 = 0.5 * (a.0 + b.0);
                a.1 = 0.5 * (a.1 + b.1);
            }
        }
        for (az, bz) in self.longitudinal.iter_mut().zip(&mid.longitudinal) {
            for (a, b) in az.iter_mut().zip(bz) {
                *a = 0.5 * (*a + *b);
            }
        }
        for (ab, bb) in self.bound_mz.iter_mut().zip(&mid.bound_mz) {
            for (a, b) in ab.iter_mut().zip(bb) {
                *a = 0.5 * (*a + *b);
            }
        }
    }

    fn combined(&self, core_scale: f64, tail: &Self) -> Self {
        let mut out = self.clone();
        for (a, b) in out.total.iter_mut().zip(&tail.total) {
            a.0 = a.0 * core_scale + b.0;
            a.1 = a.1 * core_scale + b.1;
        }
        for (ap, bp) in out.places.iter_mut().zip(&tail.places) {
            for (a, b) in ap.iter_mut().zip(bp) {
                a.0 = a.0 * core_scale + b.0;
                a.1 = a.1 * core_scale + b.1;
            }
        }
        for (ac, bc) in out.compartments.iter_mut().zip(&tail.compartments) {
            for (a, b) in ac.iter_mut().zip(bc) {
                a.0 = a.0 * core_scale + b.0;
                a.1 = a.1 * core_scale + b.1;
            }
        }
        for (az, bz) in out.longitudinal.iter_mut().zip(&tail.longitudinal) {
            for (a, b) in az.iter_mut().zip(bz) {
                *a = *a * core_scale + *b;
            }
        }
        for (ab, bb) in out.bound_mz.iter_mut().zip(&tail.bound_mz) {
            for (a, b) in ab.iter_mut().zip(bb) {
                *a = *a * core_scale + *b;
            }
        }
        out
    }

    fn max_diff(&self, other: &Self, m0: f64) -> f64 {
        let mut max = 0.0_f64;
        let mut bump = |d: f64| {
            if !d.is_finite() {
                max = f64::NAN;
            } else if d > max {
                max = d;
            }
        };
        for (a, b) in self.total.iter().zip(&other.total) {
            bump((a.0 - b.0).hypot(a.1 - b.1));
        }
        for (ap, bp) in self.places.iter().zip(&other.places) {
            for (a, b) in ap.iter().zip(bp) {
                bump((a.0 - b.0).hypot(a.1 - b.1));
            }
        }
        for (ac, bc) in self.compartments.iter().zip(&other.compartments) {
            for (a, b) in ac.iter().zip(bc) {
                bump((a.0 - b.0).hypot(a.1 - b.1));
            }
        }
        for (az, bz) in self.longitudinal.iter().zip(&other.longitudinal) {
            for (a, b) in az.iter().zip(bz) {
                bump((a - b).abs() * m0);
            }
        }
        for (ab, bb) in self.bound_mz.iter().zip(&other.bound_mz) {
            for (a, b) in ab.iter().zip(bb) {
                bump((a - b).abs() * m0);
            }
        }
        max
    }

    fn into_output(self, meta: Meta, program: &Program) -> Output {
        Output {
            total: self.total,
            places: self.places,
            compartments: self.compartments,
            longitudinal: self.longitudinal,
            bound_mz: self.bound_mz,
            wall_reach: meta.wall_reach,
            warnings: meta.warnings,
            notes: meta.notes,
            converged: !meta.unsettled,
            missing_envelope: meta.missing_envelope,
            cycles_run: meta.cycles_run,
            images: program.images.clone(),
            readouts: program.readouts.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_pulseq::seq::parse;

    fn spin_echo_seq() -> Sequence {
        let text = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
VoxelSize 0.001 0.001 0.001

[BLOCKS]
1 20 1 0 0 0 0 0
2 1000 0 1 0 0 0 0
3 40 2 0 0 0 0 0
4 1000 0 1 0 0 0 0
5 10 0 0 0 0 1 0

[RF]
1 1250 1 2 3 100 0 0 0 0 0 e
2 1250 1 2 4 200 0 0 0 0 1.5707963267948966 r

[TRAP]
1 200000 100 800 100 0

[ADC]
1 1 10000 0 0 0 0 0 0

[SHAPES]
shape_id 1
num_samples 2
1
1

shape_id 2
num_samples 2
0
0

shape_id 3
num_samples 2
0
200

shape_id 4
num_samples 2
0
400
";
        parse(text, 7.0).expect("valid spin-echo seq")
    }

    fn unequal_model() -> VoxelModel {
        VoxelModel {
            name: "unequal".into(),
            m0: 0.8,
            water: vec![
                WaterPool {
                    name: "mw".into(),
                    fraction: 0.2,
                    t1: 0.8,
                    t2: 0.015,
                    t2star: 0.007,
                    freq_offset_hz: 15.0,
                    diffusion: WaterPool::iso_diffusion(0.3),
                    velocity: [0.002, 0.0, 0.0],
                    inflow_rate: 0.0,
                    restriction: None,
                },
                WaterPool {
                    name: "ie".into(),
                    fraction: 0.8,
                    t1: 1.8,
                    t2: 0.060,
                    t2star: 0.040,
                    freq_offset_hz: -5.0,
                    diffusion: WaterPool::iso_diffusion(0.9),
                    velocity: [0.0; 3],
                    inflow_rate: 0.0,
                    restriction: None,
                },
            ],
            bound: vec![BoundPool {
                name: "b".into(),
                pool_ratio: 0.25,
                r1: 2.0,
                t2: 7e-5,
                lineshape: Lineshape::Lorentz,
                freq_offset_hz: 0.0,
                ..BoundPool::default()
            }],
            water_exchange: vec![WaterExchange { from: 0, to: 1, rate: 30.0 }],
            bound_exchange: vec![
                BoundExchange { bound: 0, water: 0, rate_bound_to_water: 15.0 },
                BoundExchange { bound: 0, water: 1, rate_bound_to_water: 3.0 },
            ],
        }
    }

    #[test]
    fn cauchy_weights_sum_to_unity() {
        let u_max = SCALE * T_MAX.sinh();
        let tail = 2.0 * (1.0 / u_max).atan() / PI;
        for m in [128usize, 256, 512] {
            let h = T_MAX / m as f64;
            let mut sum = tail;
            for k in 0..=2 * m {
                let t = -T_MAX + k as f64 * h;
                let end = if k == 0 || k == 2 * m { 0.5 } else { 1.0 };
                sum += cauchy_weight(t) * h * end;
            }
            assert!((sum - 1.0).abs() < 1e-7, "m={m}: sum={sum:.16}");
        }
    }

    #[test]
    fn a_static_spread_decays_exponentially() {
        // Water that only turns after a pulse that reaches frequencies up to about `reach`: the
        // average of `cos(phi u) / (1 + (u / reach)^2)` has a closed form, `exp(-phi)` for a large
        // `reach`. Same levels and same test for convergence as `integrate`.
        let reach = 30.0_f64;
        let tail = (1.0 / (SCALE * T_MAX.sinh())).atan() / PI;
        let mean = |phi: f64, m: usize| {
            let h = T_MAX / m as f64;
            let (mut core, mut mass, mut ends) = (0.0, 0.0, 0.0);
            for k in 0..=2 * m {
                let t = -T_MAX + k as f64 * h;
                let end = k == 0 || k == 2 * m;
                let w = cauchy_weight(t) * h * if end { 0.5 } else { 1.0 };
                let u = SCALE * t.sinh();
                let value = (phi * u).cos() / (1.0 + (u / reach).powi(2));
                core += w * value;
                mass += w;
                ends += if end { tail * value } else { 0.0 };
            }
            core * (1.0 - 2.0 * tail) / mass + ends
        };
        for phi in [0.1, 0.5, 1.0, 3.0] {
            let needed = ((SCALE * T_MAX * phi / PI).ceil() as usize).clamp(24, 192);
            let mut m = INIT_HALF_STEPS;
            loop {
                m *= 2;
                assert!(m <= MAX_HALF_STEPS, "{phi}: no convergence");
                if m >= needed && (mean(phi, m) - mean(phi, m / 2)).abs() < TOL {
                    break;
                }
            }
            let share = reach * reach / (reach * reach - 1.0);
            let exact = share * ((-phi).exp() - (-reach * phi).exp() / reach);
            let miss = (mean(phi, m) - exact).abs();
            assert!(miss < TOL, "{phi} {m}: {miss:e}");
        }
    }

    #[test]
    fn zero_rf_preserves_equilibrium_mz_to_machine_precision() {
        let seq = spin_echo_seq();
        let model = unequal_model();
        let set = Settings { b1: 0.0, b0: 12.0, cycles: Some(1), demodulate: true };
        let out = simulate(&seq, &model, &set).unwrap();
        assert!(out.warnings.is_empty());
        assert!(out.notes.is_empty());
        assert!((out.longitudinal[0][0] - 0.2).abs() < 1e-12);
        assert!((out.longitudinal[1][0] - 0.8).abs() < 1e-12);
        assert!((out.bound_mz[0][0] - 0.25).abs() < 1e-12);
        assert!(out.total[0].0.hypot(out.total[0].1) < 1e-14);
    }

    #[test]
    fn unequal_t2_prime_matches_explicit_cauchy_average_with_gradients_and_flow() {
        let seq = spin_echo_seq();
        let model = unequal_model();
        let set = Settings { b1: 1.0, b0: 10.0, cycles: Some(1), demodulate: true };
        let got = simulate(&seq, &model, &set).unwrap();
        assert!(got.warnings.is_empty());
        assert!(got.notes.is_empty());
        // Independent fine quantile reference (2001 points) using t2star=t2 sub-runs.
        let n_ref = 2001usize;
        let rates: Vec<f64> = model.water.iter().map(|w| w.r2_prime() / (2.0 * PI)).collect();
        let mut base = model.clone();
        for wp in &mut base.water {
            wp.t2star = wp.t2;
        }
        let mut sum = (0.0, 0.0);
        for k in 0..n_ref {
            let u = (PI * ((k as f64 + 0.5) / n_ref as f64 - 0.5)).tan();
            let mut m = base.clone();
            for (wp, &r) in m.water.iter_mut().zip(&rates) {
                wp.freq_offset_hz += r * u;
            }
            let s = simulate(&seq, &m, &set).unwrap().total[0];
            sum.0 += s.0 / n_ref as f64;
            sum.1 += s.1 / n_ref as f64;
        }
        let err = (got.total[0].0 - sum.0).hypot(got.total[0].1 - sum.1);
        assert!(err < 1e-3, "got={:?}, ref={sum:?}, err={err:.3e}", got.total[0]);
    }

    /// The wider limits in the tail must not show in the average, for a slice and the voxels beside
    /// it, which is known to about 1e-4. The reference takes other frequencies, each with the limits
    /// of a run of its own. With the limits of the tail in the middle as well this fails.
    #[test]
    fn the_tail_may_be_coarse() {
        let text = include_str!("../../../tests/seq/refocused_slice.seq");
        let seq = parse(text, 7.0).unwrap();
        let half = 53;
        let places = [[0.0; 3], [0.0, 0.0, 0.0016]];
        let experiment = Experiment::at_places(&seq, places.to_vec()).unwrap();
        let model = unequal_model();
        let run = |model: &VoxelModel| {
            experiment.prepare(model, 0.9).unwrap().at(10.0, None, false).unwrap()
        };
        let got = run(&model);
        assert!(got.warnings.is_empty(), "{:?}", got.warnings);
        let (base, rates) = base_from(&model);
        let h = T_MAX / half as f64;
        let terms: Vec<([C64; 2], f64)> = (-half..=half)
            .into_par_iter()
            .map(|k| {
                let t = k as f64 * h;
                let mut one = base.clone();
                for (w, rate) in one.water.iter_mut().zip(&rates) {
                    w.freq_offset_hz += rate * SCALE * t.sinh();
                }
                let weight = cauchy_weight(t);
                let out = run(&one);
                let pair = [
                    C64::new(out.places[0][0].0, out.places[0][0].1).scale(weight),
                    C64::new(out.places[1][0].0, out.places[1][0].1).scale(weight),
                ];
                (pair, weight)
            })
            .collect();
        let mut sums = [C64::ZERO; 2];
        let mut mass = 0.0;
        for (pair, weight) in terms {
            mass += weight;
            sums[0] = sums[0].add(pair[0]);
            sums[1] = sums[1].add(pair[1]);
        }
        for (sum, there) in sums.iter().zip(&got.places) {
            let miss = sum.scale(1.0 / mass).sub(C64::new(there[0].0, there[0].1)).norm();
            assert!(miss < 1e-4, "{there:?} {miss:e}");
        }
    }

    #[test]
    fn equal_or_uncoupled_models_bypass_spread() {
        let mut model = unequal_model();
        assert!(has_unequal_exchanging_t2_prime(&model));
        model.water_exchange[0].rate = 0.0;
        assert!(!has_unequal_exchanging_t2_prime(&model));
        model.water_exchange[0].rate = 30.0;
        // Make r2_prime identical across both water pools.
        let r2p = model.water[0].r2_prime();
        model.water[1].t2star = 1.0 / (1.0 / model.water[1].t2 + r2p);
        assert!(!has_unequal_exchanging_t2_prime(&model));
    }
}
