//! The way back: from the derivative with respect to the signal of one spin to those with respect to
//! the controls and the maps.

use std::f64::consts::TAU;
use vlab_hardware::concomitant::MaxwellMoments;
use vlab_hardware::motion::{MotionModel, PhaseQuery};
use vlab_image::engine::{
    CompiledPulse, CompiledSeq, Event, tensor_b_contraction, trilinear_around,
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{dot3, sub3};
use vlab_pulseq::seq::Block;

use super::forward::{Marks, PulseMark, Scratch, WaitMark, turn_z};
use super::plan::{Core, Round, TIME_STEP_S, View, concomitant_slope, credit, scalar_at};
use crate::bloch::{PulseGrad, PulseScratch, PulseVjpConfig, State6, pulse_forward_and_vjp_with};
use crate::bloch::{z_turn_forward, z_turn_vjp};

/// Derivatives with respect to what a gradient makes of one wait, summed over spins and repetitions.
#[derive(Clone, Copy, Default)]
struct WaitBar {
    moment: Vec3,
    eddy: f64,
    /// In the order of the fields of `MaxwellMoments`.
    maxwell: [f64; 6],
    /// To the b-matrix of the transverse part and of what lies along B0.
    b: [[f64; 6]; 2],
}

/// Place of the steps of a pulse in `Grads::steps`.
pub(super) struct PulseSlot {
    from: usize,
    pulse_idx: usize,
    /// Tape and event of one of the pulses that share this place.
    event: (usize, usize),
}

/// Where the derivatives per event go.
pub(super) struct Layout {
    /// For every tape and event: the place of a pulse, or which end of a block this wait is.
    of_event: Vec<Vec<usize>>,
    slots: Vec<PulseSlot>,
    steps: usize,
}

impl Layout {
    pub(super) fn new(core: &Core<'_>) -> Self {
        let mut layout = Layout { of_event: Vec::new(), slots: Vec::new(), steps: 0 };
        let mut known = std::collections::HashMap::new();
        for (t, tape) in core.plan.tapes.iter().enumerate() {
            let mut of_event = vec![usize::MAX; tape.events.len()];
            for (i, end) in tape.block_ends.iter().enumerate() {
                of_event[end.event] = i;
            }
            for (i, event) in tape.events.iter().enumerate() {
                let Event::Pulse { pulse_idx, .. } = *event else { continue };
                // After the gradient model equal pulses can stem from different gradients.
                let key = (pulse_idx, core.girf.map(|_| (t, i)));
                of_event[i] = *known.entry(key).or_insert_with(|| {
                    layout.slots.push(PulseSlot { from: layout.steps, pulse_idx, event: (t, i) });
                    layout.steps += core.plan.pulses[pulse_idx].rf.b1.len();
                    layout.slots.len() - 1
                });
            }
            layout.of_event.push(of_event);
        }
        layout
    }
}

/// Sums over the spins of one thread.
pub(super) struct Grads {
    pub(super) kspace: Vec<[f64; 2]>,
    pub(super) rf: Vec<[f64; 2]>,
    pub(super) block_dt: Vec<f64>,
    pub(super) grad_scale: Vec<f64>,
    pub(super) rf_wave: Vec<Vec<[f64; 2]>>,
    pub(super) m0: Vec<f64>,
    pub(super) b0_hz: Vec<f64>,
    pub(super) b1_rel: Vec<f64>,
    waits: Vec<Vec<WaitBar>>,
    /// Per step of a pulse: derivatives with respect to the gradient in Hz/m and to the eddy field.
    steps: Vec<[f64; 4]>,
    /// Per block: derivative with respect to its start within the repetition that is on its way back.
    shift: Vec<f64>,
}

/// What a thread reuses for every spin.
#[derive(Default)]
pub(super) struct Buffers {
    pub(super) scratch: Scratch,
    pub(super) marks: Marks,
    pulse: PulseScratch,
}

impl Grads {
    pub(super) fn new(core: &Core<'_>, layout: &Layout) -> Self {
        let zeros = |wanted: bool, n: usize| if wanted { vec![0.0; n] } else { Vec::new() };
        let voxels = core.phantom.voxel_count();
        let maps = core.options.want_phantom_grad;
        let (blocks, tapes) = (core.seq.blocks.len(), &core.plan.tapes);
        Grads {
            kspace: vec![[0.0; 2]; core.n_samples * core.plan.coils],
            rf: vec![[0.0; 2]; core.seq.rf.len()],
            block_dt: zeros(core.want_block_dt, blocks),
            grad_scale: zeros(core.want_grad_scale, core.seq.gradients.len()),
            rf_wave: if core.options.want_rf_wave {
                core.seq.rf.iter().map(|ev| vec![[0.0; 2]; ev.rf.b1.len()]).collect()
            } else {
                Vec::new()
            },
            m0: zeros(maps, voxels),
            b0_hz: zeros(maps, voxels),
            b1_rel: zeros(maps, voxels),
            waits: if core.want_grad_scale {
                tapes.iter().map(|t| vec![WaitBar::default(); t.events.len()]).collect()
            } else {
                Vec::new()
            },
            steps: vec![[0.0; 4]; if core.want_grad_scale { layout.steps } else { 0 }],
            shift: zeros(core.want_block_dt && core.field_depends_on_time(), blocks),
        }
    }

    pub(super) fn merge(mut self, other: Self) -> Self {
        fn add(a: &mut [f64], b: &[f64]) {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
        fn add_all<const N: usize>(a: &mut [[f64; N]], b: &[[f64; N]]) {
            add(a.as_flattened_mut(), b.as_flattened());
        }
        add_all(&mut self.kspace, &other.kspace);
        add_all(&mut self.rf, &other.rf);
        add(&mut self.block_dt, &other.block_dt);
        add(&mut self.grad_scale, &other.grad_scale);
        for (a, b) in self.rf_wave.iter_mut().zip(&other.rf_wave) {
            add_all(a, b);
        }
        add(&mut self.m0, &other.m0);
        add(&mut self.b0_hz, &other.b0_hz);
        add(&mut self.b1_rel, &other.b1_rel);
        add_all(&mut self.steps, &other.steps);
        for (a, b) in self.waits.iter_mut().flatten().zip(other.waits.iter().flatten()) {
            add(&mut a.moment, &b.moment);
            a.eddy += b.eddy;
            add(&mut a.maxwell, &b.maxwell);
            add_all(&mut a.b, &b.b);
        }
        self
    }

    /// The derivatives with respect to the scale of every gradient, from those per event.
    pub(super) fn finish_grad_scale(
        &mut self,
        core: &Core<'_>,
        layout: &Layout,
    ) -> Result<(), Error> {
        use rayon::prelude::*;
        if !core.want_grad_scale {
            return Ok(());
        }
        let used = |g: usize| core.seq.blocks.iter().any(|b| b.gradients.contains(&Some(g)));
        let sums: Vec<f64> = (0..self.grad_scale.len())
            .into_par_iter()
            .map(|g| if used(g) { self.along_scale(core, layout, g) } else { Ok(0.0) })
            .collect::<Result<_, Error>>()?;
        self.grad_scale.iter_mut().zip(sums).for_each(|(a, b)| *a += b);
        Ok(())
    }

    fn along_scale(&self, core: &Core<'_>, layout: &Layout, g: usize) -> Result<f64, Error> {
        let [(up, up_pulses), (down, down_pulses)] = core.around_scale(g)?;
        let mut sum = 0.0;
        for ((bars, up), down) in self.waits.iter().zip(&up).zip(&down) {
            if up.events.len() != bars.len() || down.events.len() != bars.len() {
                return Err(changed_events(g));
            }
            for ((bar, a), b) in bars.iter().zip(&up.events).zip(&down.events) {
                sum += bar.along(core, a, b);
            }
        }
        for slot in &layout.slots {
            let n = core.plan.pulses[slot.pulse_idx].rf.b1.len();
            let bars = &self.steps[slot.from..slot.from + n];
            let steps = |tapes: &[CompiledSeq], pulses: &[CompiledPulse]| {
                let (tape, event) = slot.event;
                match tapes[tape].events[event] {
                    Event::Pulse { pulse_idx, .. } => fields_in_steps(&pulses[pulse_idx], n),
                    _ => None,
                }
                .ok_or_else(|| changed_events(g))
            };
            let (a, b) = (steps(&up, &up_pulses)?, steps(&down, &down_pulses)?);
            for (bar, (a, b)) in bars.iter().zip(a.iter().zip(&b)) {
                sum += bar.iter().zip(a.iter().zip(b)).map(|(w, (a, b))| w * (a - b)).sum::<f64>();
            }
        }
        Ok(0.5 * sum)
    }
}

fn changed_events(g: usize) -> Error {
    Kind::Refused.error(format!(
        "the scale of gradient {g} changes how the scan is cut into steps; its derivative is not \
         available"
    ))
}

/// Gradient and eddy field for each of `n` equal parts of a pulse.
fn fields_in_steps(pulse: &CompiledPulse, n: usize) -> Option<Vec<[f64; 4]>> {
    let have = pulse.rf.b1.len();
    let at = |j: usize| {
        let g = pulse.grad_hz_per_m.as_ref().map_or([0.0; 3], |g| g[j]);
        [g[0], g[1], g[2], pulse.b0_eddy_hz.as_ref().map_or(0.0, |e| e[j])]
    };
    if pulse.grad_hz_per_m.is_none() && pulse.b0_eddy_hz.is_none() {
        return Some(vec![[0.0; 4]; n]);
    }
    // Without any gradient the plan keeps the steps of the RF event; with one they are finer.
    let parts = have / n;
    (parts * n == have).then(|| {
        (0..n)
            .map(|j| {
                (0..parts).fold([0.0; 4], |sum, p| {
                    let f = at(j * parts + p);
                    std::array::from_fn(|k| sum[k] + f[k] / parts as f64)
                })
            })
            .collect()
    })
}

impl WaitBar {
    /// Twice the derivative along the change from `down` to `up`.
    fn along(&self, core: &Core<'_>, up: &Event, down: &Event) -> f64 {
        let (
            Event::Wait {
                moment: ma,
                b0_eddy_c: ea,
                maxwell: xa,
                b_matrix_inc: ia,
                b_matrix_stored_mz: za,
                b_matrix_ste_xy: sa,
                ..
            },
            Event::Wait {
                moment: mb,
                b0_eddy_c: eb,
                maxwell: xb,
                b_matrix_inc: ib,
                b_matrix_stored_mz: zb,
                b_matrix_ste_xy: sb,
                ..
            },
        ) = (up, down)
        else {
            return 0.0;
        };
        let along = |bar: &[f64; 6], a: &[f64; 6], b: &[f64; 6]| {
            tensor_b_contraction(*bar, std::array::from_fn(|i| a[i] - b[i]))
        };
        let (a, b) = (six(xa), six(xb));
        let maxwell: f64 = (0..6).map(|i| self.maxwell[i] * (a[i] - b[i])).sum();
        let xy = if core.settings.stimulated_echo { (sa, sb) } else { (ia, ib) };
        dot3(self.moment, sub3(*ma, *mb))
            + self.eddy * (ea - eb)
            + maxwell
            + along(&self.b[0], xy.0, xy.1)
            + along(&self.b[1], za, zb)
    }
}

fn six(m: &MaxwellMoments) -> [f64; 6] {
    [m.xx, m.yy, m.zz, m.xy, m.xz, m.yz]
}

/// Turn in cycles by a unit of each of the Maxwell moments.
fn maxwell_weights(core: &Core<'_>, pos: Vec3) -> [f64; 6] {
    let Some(c) = core.concomitant else { return [0.0; 6] };
    std::array::from_fn(|i| {
        let one = |k: usize| if i == k { 1.0 } else { 0.0 };
        let [xx, yy, zz, xy, xz, yz] = std::array::from_fn(one);
        c.phase_cycles(&MaxwellMoments { xx, yy, zz, xy, xz, yz }, pos) * core.plan.gamma_ratio
    })
}

/// The tensor `L D L^T`, whose product with the b-matrix of straight gradients is that of `D` with
/// the b-matrix at this place. `L` is the Jacobian of the curved gradients.
fn seen_by_straight(d: [f64; 6], l: [[f64; 3]; 3]) -> [f64; 6] {
    let d = [[d[0], d[3], d[4]], [d[3], d[1], d[5]], [d[4], d[5], d[2]]];
    let at = |i: usize, j: usize| {
        (0..3)
            .flat_map(|p| (0..3).map(move |q| (p, q)))
            .map(|(p, q)| l[i][p] * d[p][q] * l[j][q])
            .sum()
    };
    [at(0, 0), at(1, 1), at(2, 2), at(0, 1), at(0, 2), at(1, 2)]
}

/// Undo a turn of both pools about z: the adjoint before it and the derivative to its angle.
fn unturn_z(after: State6, by: (f64, f64), adj: State6, two: bool) -> (State6, f64) {
    let (w, gw) = z_turn_vjp([after[0], after[1], after[2]], by, [adj[0], adj[1], adj[2]]);
    if !two {
        return ([w[0], w[1], w[2], adj[3], adj[4], adj[5]], gw);
    }
    let (b, gb) = z_turn_vjp([after[3], after[4], after[5]], by, [adj[3], adj[4], adj[5]]);
    ([w[0], w[1], w[2], b[0], b[1], b[2]], gw + gb)
}

/// The derivatives with respect to the turn during a wait and to its duration.
struct WaitSlopes {
    turn: f64,
    duration: f64,
    /// To the exponents of the diffusion, transverse and along B0.
    diffusion: [f64; 2],
}

impl Core<'_> {
    /// Take the derivative `bar` with respect to the signal (`[sample * coils + coil]`) back through
    /// the scan of one spin.
    pub(super) fn backward(
        &self,
        v: &View<'_>,
        layout: &Layout,
        bar: &[[f64; 2]],
        buffers: &mut Buffers,
        out: &mut Grads,
    ) {
        let Buffers { scratch, marks, pulse: pulse_scratch } = buffers;
        let (mut w, mut p, mut n) = (marks.waits.len(), marks.pulses.len(), marks.samples.len());
        let mut adj: State6 = [0.0; 6];
        // Derivative with respect to the start of all repetitions after this one.
        let mut later = 0.0;
        for round in self.rounds.iter().rev() {
            let tape = &self.plan.tapes[round.which];
            let mut scan_shift = 0.0;
            out.shift.fill(0.0);
            for (i, event) in tape.events.iter().enumerate().rev() {
                match event {
                    Event::Sample { .. } if round.recorded => {
                        n -= 1;
                        scan_shift +=
                            self.sample_back(v, round, event, marks.samples[n], bar, &mut adj, out);
                    }
                    Event::Sample { .. } => {}
                    Event::Pulse { .. } => {
                        p -= 1;
                        let mark = &marks.pulses[p];
                        let place = (*round, i);
                        let grad =
                            self.pulse_back(v, place, mark, &mut adj, scratch, pulse_scratch);
                        scan_shift += self.credit_pulse(v, layout, place, mark, &grad, out);
                        adj = turn_z(adj, mark.tx.turn, self.plan.use_two_pool);
                    }
                    Event::Wait { .. } => {
                        w -= 1;
                        let mark = &marks.waits[w];
                        if mark.reset {
                            adj = [0.0; 6];
                            continue;
                        }
                        let slopes = self.wait_back(v, (round.which, i), mark, &mut adj);
                        scan_shift +=
                            self.credit_wait(v, layout, (*round, i), mark, &slopes, scratch, out);
                    }
                }
            }
            if !out.shift.is_empty() {
                // A longer block moves the later ones in its repetition and all later repetitions.
                let mut after = later;
                for end in tape.block_ends.iter().rev() {
                    out.block_dt[end.block_idx] += after;
                    after += out.shift[end.block_idx];
                }
                later += scan_shift;
            }
        }
    }

    /// Back through a sample. Returns the derivative with respect to its time in the scan, which
    /// matters for a spin that moves through the maps of the coils.
    #[allow(clippy::too_many_arguments)]
    fn sample_back(
        &self,
        v: &View<'_>,
        round: &Round,
        event: &Event,
        signal: [f64; 2],
        bar: &[[f64; 2]],
        adj: &mut State6,
        out: &mut Grads,
    ) -> f64 {
        let Event::Sample { sample_idx, block_idx, cos_rx, sin_rx } = *event else {
            unreachable!("called for samples only");
        };
        let row = sample_idx * self.plan.coils;
        let at = round.start_s + self.plan.tapes[round.which].times_s[sample_idx];
        let pull = |at: f64| {
            let mut sum = [0.0; 2];
            self.each_coil(v, at, |c, coil| {
                let b = bar[row + c];
                sum[0] += b[0] * coil[0] + b[1] * coil[1];
                sum[1] += -b[0] * coil[1] + b[1] * coil[0];
            });
            sum
        };
        let along = |b: [f64; 2]| signal[0] * b[0] + signal[1] * b[1];
        let [re, im] = pull(at);
        // Forward: `re = w (Mx cos + My sin)` and `im = w (Mx sin - My cos)`.
        adj[0] += v.spin.weight * (re * cos_rx + im * sin_rx);
        adj[1] += v.spin.weight * (re * sin_rx - im * cos_rx);
        // The spectral components have a map of their own.
        if self.options.want_phantom_grad && v.spin.is_primary {
            out.m0[v.spin.voxel_idx] += along([re, im]) / self.phantom.m0[v.spin.voxel_idx];
        }
        if out.shift.is_empty() || v.motion.is_none() || self.phantom.coil_maps.is_empty() {
            return 0.0;
        }
        let h = TIME_STEP_S;
        let slope = (along(pull(at + h)) - along(pull(at - h))) / (2.0 * h);
        out.shift[block_idx] += slope;
        slope
    }

    /// Back through a pulse, up to its turn into the frame of the transmit field.
    fn pulse_back(
        &self,
        v: &View<'_>,
        (round, i): (Round, usize),
        mark: &PulseMark,
        adj: &mut State6,
        scratch: &mut Scratch,
        pulse_scratch: &mut PulseScratch,
    ) -> PulseGrad {
        let Event::Pulse { pulse_idx, rf_idx, t_start, .. } =
            self.plan.tapes[round.which].events[i]
        else {
            unreachable!("called for pulses only");
        };
        let two = self.plan.use_two_pool;
        let pulse = &self.plan.pulses[pulse_idx];
        // The adjoint of a turn is the turn back.
        *adj = turn_z(*adj, (-mark.tx.turn.0, mark.tx.turn.1), two);
        *adj = turn_z(*adj, (-mark.carrier.0, mark.carrier.1), two);
        let times = [round.start_s + t_start, t_start];
        let rf = if pulse.ptx_channels.is_some() {
            let middle = times[0] + 0.5 * pulse.rf.duration();
            self.transmit(v, pulse, middle, &mut scratch.channels);
            &scratch.channels
        } else {
            &pulse.rf
        };
        let in_gradient = pulse.grad_hz_per_m.is_some() || pulse.b0_eddy_hz.is_some();
        let want_offset_vec = self.want_grad_scale && (in_gradient || self.girf.is_some())
            || self.want_block_dt && self.field_depends_on_time()
            || self.options.want_phantom_grad && v.motion.is_some();
        let config = PulseVjpConfig {
            lineshape: self.lineshape(),
            scale: self.controls.rf[rf_idx][0] * self.rf_factor(&mark.tx),
            absorbed: None,
            want_b1: self.options.want_rf_wave,
            want_offset_vec,
            want_r1_r2: false,
        };
        let offset = |j| self.offset_hz(v, pulse, j, times);
        let after = *adj;
        let (_, (), grad) = pulse_forward_and_vjp_with(
            &v.pools,
            mark.before,
            rf,
            config,
            offset,
            pulse_scratch,
            |_| ((), after),
        );
        *adj = grad.adj_state;
        grad
    }

    /// Book the derivatives of a pulse. Returns that with respect to its time in the scan.
    fn credit_pulse(
        &self,
        v: &View<'_>,
        layout: &Layout,
        (round, i): (Round, usize),
        mark: &PulseMark,
        grad: &PulseGrad,
        out: &mut Grads,
    ) -> f64 {
        let Event::Pulse { pulse_idx, rf_idx, block_idx, t_start, .. } =
            self.plan.tapes[round.which].events[i]
        else {
            unreachable!("called for pulses only");
        };
        let pulse = &self.plan.pulses[pulse_idx];
        let times = [round.start_s + t_start, t_start];
        let middle = times[0] + 0.5 * pulse.rf.duration();
        let [scale, phase] = self.controls.rf[rf_idx];
        out.rf[rf_idx][0] += grad.adj_scale * self.rf_factor(&mark.tx);
        out.rf[rf_idx][1] += grad.adj_phase;
        if self.options.want_rf_wave {
            self.credit_wave(pulse, rf_idx, phase, grad, &mut out.rf_wave[rf_idx]);
        }
        // To the relative B1 at the spin.
        let to_b1 = grad.adj_scale * scale * mark.tx.size * self.plan.gamma_ratio;
        if self.options.want_phantom_grad {
            match v.motion {
                None => {
                    credit(&v.corners, &mut out.b0_hz, -grad.adj_offset_sum);
                    credit(&v.corners, &mut out.b1_rel, to_b1);
                }
                Some(motion) => {
                    let around =
                        |t: f64| trilinear_around(self.phantom, motion.position(v.spin.pos, t));
                    for (j, bar) in grad.adj_offset_per_sample.iter().enumerate() {
                        let t = times[0] + (j as f64 + 0.5) * pulse.rf.dt;
                        credit(&around(t), &mut out.b0_hz, -bar);
                    }
                    credit(&around(middle), &mut out.b1_rel, to_b1);
                }
            }
        }
        if self.want_grad_scale {
            let from = layout.slots[layout.of_event[round.which][i]].from;
            for (j, &bar) in grad.adj_offset_per_sample.iter().enumerate() {
                let pos = v.place(times[0] + (j as f64 + 0.5) * pulse.rf.dt);
                let mut slope = match v.motion {
                    Some(_) => self.nonlinear.map_or(pos, |nl| nl.phi(pos)),
                    None => v.mapped,
                };
                if let (Some(c), Some(g)) = (self.concomitant, &pulse.grad_hz_per_m) {
                    let g_t = g[j].map(|x| x / GAMMA_HZ_PER_T);
                    let curved = concomitant_slope(c, g_t, pos);
                    slope = std::array::from_fn(|a| slope[a] + curved[a] / GAMMA_HZ_PER_T);
                }
                // The offset of the Bloch solver has the opposite sign.
                let bar = -bar * self.plan.gamma_ratio;
                let step = &mut out.steps[from + j];
                (0..3).for_each(|a| step[a] += bar * slope[a]);
                step[3] += bar;
            }
        }
        if out.shift.is_empty() {
            return 0.0;
        }
        let mut shift = [0.0; 2];
        for (j, &bar) in grad.adj_offset_per_sample.iter().enumerate() {
            let by = self.offset_shift(v, pulse, j, times);
            shift[0] += bar * by[0];
            shift[1] += bar * by[1];
        }
        if let (Some(motion), false) = (v.motion, self.phantom.b1_rel.is_empty()) {
            let h = TIME_STEP_S;
            let b1 = |t: f64| {
                let around = trilinear_around(self.phantom, motion.position(v.spin.pos, t));
                scalar_at(&around, &self.phantom.b1_rel)
            };
            shift[0] += to_b1 * (b1(middle + h) - b1(middle - h)) / (2.0 * h);
        }
        out.shift[block_idx] += shift[0] + shift[1];
        shift[0]
    }

    /// From the steps of the played pulse to the samples of the RF event, before its phase.
    fn credit_wave(
        &self,
        pulse: &CompiledPulse,
        rf_idx: usize,
        phase: f64,
        grad: &PulseGrad,
        wave: &mut [[f64; 2]],
    ) {
        let event = &self.seq.rf[rf_idx];
        let parts = (grad.adj_b1.len() / wave.len().max(1)).max(1);
        // Under a gradient a block pulse off resonance turns within its steps.
        let within =
            if event.is_carrier_block() && pulse.carrier_hz == 0.0 { event.freq } else { 0.0 };
        for (j, &(x, y)) in grad.adj_b1.iter().enumerate() {
            let (s, c) = (phase + TAU * within * (j as f64 + 0.5) * pulse.rf.dt).sin_cos();
            let dst = &mut wave[j / parts];
            dst[0] += x * c + y * s;
            dst[1] += -x * s + y * c;
        }
    }

    /// Back through a wait, in the opposite order of `Core::wait`.
    fn wait_back(
        &self,
        v: &View<'_>,
        (which, i): (usize, usize),
        mark: &WaitMark,
        adj: &mut State6,
    ) -> WaitSlopes {
        let out = [mark.relaxed[0] * mark.atten, mark.relaxed[1] * mark.atten];
        let transverse = -(adj[0] * out[0] + adj[1] * out[1]);
        adj[0] *= mark.atten;
        adj[1] *= mark.atten;
        let mut duration = 0.0;
        let relax = match self.plan.tapes[which].wait_dt_idx[i] {
            usize::MAX => None,
            dt_idx => Some(self.relaxation(which, dt_idx, v.spin)),
        };
        if let Some(relax) = relax {
            let (before, slope) = relax.vjp(mark.relaxed, *adj);
            *adj = before;
            duration += slope;
        }
        let two = self.plan.use_two_pool && relax.is_some();
        let mut turned = mark.turned;
        if two
            && let Some(relax) = relax
            && mark.bound_turn != (0.0, 1.0)
        {
            let bound = [turned[3], turned[4], turned[5]];
            let (b, slope) = z_turn_vjp(bound, mark.bound_turn, [adj[3], adj[4], adj[5]]);
            [adj[3], adj[4], adj[5]] = b;
            duration += TAU * relax.bound_freq_offset_hz * slope;
            let s = mark.stored;
            [turned[3], turned[4], turned[5]] = z_turn_forward([s[3], s[4], s[5]], mark.turn);
        }
        let (before, slope) = unturn_z(turned, mark.turn, *adj, two);
        *adj = before;
        let stored = -adj[2] * mark.stored[2];
        adj[2] *= mark.stored_atten;
        WaitSlopes { turn: TAU * slope, duration, diffusion: [transverse, stored] }
    }

    /// Book the derivatives of a wait. Returns that with respect to its time in the scan.
    #[allow(clippy::too_many_arguments)]
    fn credit_wait(
        &self,
        v: &View<'_>,
        layout: &Layout,
        (round, i): (Round, usize),
        mark: &WaitMark,
        slopes: &WaitSlopes,
        scratch: &mut Scratch,
        out: &mut Grads,
    ) -> f64 {
        let tape = &self.plan.tapes[round.which];
        let Event::Wait { dt, maxwell, block_idx, t_block, local_a, local_b, .. } = tape.events[i]
        else {
            unreachable!("called for waits only");
        };
        let times = [round.start_s + t_block + local_a, t_block + local_a];
        if self.options.want_phantom_grad {
            self.credit_b0(v, times[0], dt, slopes.turn, &mut out.b0_hz);
        }
        let tensor = || {
            let d = v.spin.diffusion_tensor_m2_s;
            let middle = v.place(times[0] + 0.5 * dt);
            self.nonlinear.map_or(d, |nl| seen_by_straight(d, nl.jacobian(middle)))
        };
        let query = |block: usize| PhaseQuery {
            seq: &self.played,
            block: &self.played.blocks[block],
            t_block: round.start_s + t_block,
            interval: (local_a, local_b),
            x0: v.spin.pos,
            nonlinear: self.nonlinear,
        };
        if self.want_grad_scale {
            let bar = &mut out.waits[round.which][i];
            bar.eddy += slopes.turn * self.plan.gamma_ratio;
            if self.concomitant.is_some() {
                let weights = maxwell_weights(self, v.place(times[0] + 0.5 * dt));
                (0..6).for_each(|k| bar.maxwell[k] += slopes.turn * weights[k]);
            }
            if v.spin.has_diffusion {
                let d = tensor();
                for (b, slope) in bar.b.iter_mut().zip(slopes.diffusion) {
                    (0..6).for_each(|k| b[k] += slope * d[k]);
                }
            }
            match (v.motion, block_idx) {
                (None, _) => (0..3).for_each(|a| bar.moment[a] += slopes.turn * v.mapped[a]),
                (Some(motion), Some(block)) if slopes.turn != 0.0 => {
                    let query = query(block);
                    self.credit_moving(motion, &query, block, mark, slopes.turn, scratch, out);
                }
                _ => {}
            }
        }
        if !self.want_block_dt {
            return 0.0;
        }
        if let Some(end) = tape.block_ends.get(layout.of_event[round.which][i]) {
            let mut slope =
                slopes.duration + slopes.turn * self.field_growth_hz(v, times, dt, &maxwell);
            if v.spin.has_diffusion {
                let (d, stimulated) = (tensor(), self.settings.stimulated_echo);
                let [xy, stored, echo] = end.b_rates;
                slope += slopes.diffusion[0]
                    * tensor_b_contraction(d, if stimulated { echo } else { xy });
                if stimulated {
                    slope += slopes.diffusion[1] * tensor_b_contraction(d, stored);
                }
            }
            out.block_dt[end.block_idx] += slope;
        }
        let (Some(block), false) = (block_idx, out.shift.is_empty()) else { return 0.0 };
        if slopes.turn == 0.0 {
            return 0.0;
        }
        let [mut scan, in_cycle] = self.field_cycles_shift(v, times, dt, &maxwell);
        if let Some(motion) = v.motion {
            let slope =
                motion.gradient_phase_time_deriv_with_scratch(&query(block), &mut scratch.phase);
            scan += slope * self.plan.gamma_ratio;
        }
        out.shift[block] += slopes.turn * (scan + in_cycle);
        slopes.turn * scan
    }

    /// The part of the gradient scales for a spin that moves: its phase is no product of a moment
    /// and a place.
    #[allow(clippy::too_many_arguments)]
    fn credit_moving(
        &self,
        motion: &MotionModel,
        query: &PhaseQuery<'_>,
        block: usize,
        mark: &WaitMark,
        turn: f64,
        scratch: &mut Scratch,
        out: &mut Grads,
    ) {
        let turn = turn * self.plan.gamma_ratio;
        if self.girf.is_some() {
            for (sum, bases) in out.grad_scale.iter_mut().zip(&self.moving_bases) {
                let [up, down] = [&bases[0], &bases[1]].map(|seq| {
                    let block = &seq.blocks[block];
                    if block.gradients.iter().all(Option::is_none) {
                        return 0.0;
                    }
                    let query = PhaseQuery { seq, block, ..*query };
                    motion.gradient_phase_cycles_with_scratch(&query, &mut scratch.phase)
                });
                *sum += turn * 0.5 * (up - down);
            }
            return;
        }
        let gradients = self.seq.blocks[block].gradients;
        for (a, g) in gradients.iter().enumerate() {
            let Some(g) = *g else { continue };
            let scale = self.controls.grad_scale[g];
            let cycles = if scale.abs() > 1e-15 {
                mark.axes[a] / (scale * self.plan.gamma_ratio)
            } else {
                let mut only = [None; 3];
                only[a] = Some(g);
                let block = Block { gradients: only, ..self.seq.blocks[block] };
                let query = PhaseQuery { seq: self.seq, block: &block, ..*query };
                motion.gradient_phase_cycles_with_scratch(&query, &mut scratch.phase)
            };
            out.grad_scale[g] += turn * cycles;
        }
    }
}
