//! One spin through all events of the sequence.

use super::{
    Tables, Worker,
    magnet::{Lapse, Magnet, wait_many, wait_one, wait_two},
    place::{Around, b1_at, receive_at, shim_at, shimmed},
    pulse::{
        PulseCtx, apply_map, apply_pulse_1pool, generalized_bloch_map,
        generalized_bloch_map_varying, leave_carrier_frame, pulse_map_1pool, pulse_map_2pool,
        scaled,
    },
    shared::SharedMotion,
};
use crate::{
    engine::{
        compile::{CompiledPulse, Event, tensor_b_contraction, turned_z},
        spins::Spin,
    },
    multicomp::{IhmtPulseSpec, MultiPoolPulseMap, MultiPoolState, MultiPoolVoxel},
};
use std::f64::consts::TAU;
use vlab_hardware::{
    concomitant::MaxwellMoments,
    motion::{MotionModel, PhaseQuery, PhaseScratch},
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::complex::cmul;
use vlab_primitives::linalg::dot3;
use vlab_primitives::mt::{self, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;

/// What one spin keeps throughout.
struct Fixed<'a> {
    spin: &'a Spin,
    tissue: &'a Tissue,
    pools: TwoPool,
    pos_mapped: Vec3,
    around: Around,
    /// Motion model active for this spin (`None` when the spin sits in stationary tissue outside
    /// localized vessels, enabling the exact zero-overhead static fast path).
    motion: Option<&'a MotionModel>,
    /// With motion only the part of B0 that travels along with the spin.
    base_b0_hz: f64,
    /// B0 of the nonlinear fields at rest; zero with motion.
    static_nl_b0: f64,
    /// Whether the maps for the nominal B1 and B0 hold.
    nominal: bool,
    /// Index and model of the compartments of this voxel.
    compartments: Option<(usize, &'a MultiPoolVoxel)>,
}

/// The repetition that is being played.
#[derive(Clone, Copy)]
struct Round<'a> {
    which: usize,
    start_s: f64,
    /// What the motion does to all spins alike, if it is affine.
    shared: Option<&'a SharedMotion>,
}

/// A wait between two events.
struct Wait {
    /// Index of the event in the tape.
    event: usize,
    dt: f64,
    moment: Vec3,
    b0_eddy_c: f64,
    maxwell: MaxwellMoments,
    b_matrix_inc: [f64; 6],
    b_matrix_stored_mz: [f64; 6],
    b_matrix_ste_xy: [f64; 6],
    block_idx: Option<usize>,
    t_block: f64,
    local_a: f64,
    local_b: f64,
}

impl<'a> Fixed<'a> {
    fn new(t: &Tables<'a>, spin: &'a Spin) -> Self {
        let ctx = t.ctx;
        let phantom = ctx.phantom;
        let tissue = &ctx.all_tissues[spin.tissue_idx];
        let around = Around::new(phantom, spin.pos);
        let motion = t.motion.filter(|m| !m.is_stationary_at(spin.pos));
        let static_chi_hz = ctx.static_dipole_hz.map_or(0.0, |d| around.scalar(d));
        let own = if motion.is_some() { spin.b0_intrinsic_hz } else { spin.b0_hz };
        let base_b0_hz = own + static_chi_hz;
        let model = phantom.compartment_idx.get(spin.voxel_idx).copied().flatten();
        let model = model.filter(|_| spin.is_primary);
        Self {
            spin,
            tissue,
            pools: if ctx.use_two_pool {
                tissue.pools
            } else {
                Tissue::water(1.0, tissue.t1, tissue.t2, tissue.t2).pools
            },
            pos_mapped: t.nonlinear.map_or(spin.pos, |nl| nl.phi(spin.pos)),
            around,
            motion,
            base_b0_hz,
            static_nl_b0: match (motion, t.nonlinear) {
                (None, Some(nl)) => nl.static_b0(spin.pos),
                _ => 0.0,
            },
            nominal: (spin.b1_rel - 1.0).abs() < 1e-12
                && base_b0_hz.abs() < 1e-12
                && ctx.rotating_dipole.is_none(),
            compartments: model.map(|i| (i, &phantom.compartment_models[i])),
        }
    }
}

/// Take one spin through all repetitions, and add its signal in the last one to the k-space of
/// this thread.
pub(super) fn follow(t: &Tables<'_>, spin: &Spin, worker: &mut Worker) {
    let ctx = t.ctx;
    let fixed = Fixed::new(t, spin);
    let mut magnet = Magnet::at_rest(fixed.compartments.map(|(_, m)| m), ctx.use_two_pool);
    let track_inflow = fixed.motion.is_some_and(MotionModel::has_inflow_reset);
    let mut last_wrap =
        fixed.motion.filter(|_| track_inflow).map_or(0, |mot| mot.inflow_wrap_count(spin.pos, 0.0));
    worker.own_1pool.fill(None);
    worker.own_2pool.fill(None);
    worker.own_many.fill(None);
    for round in 0..ctx.rounds {
        let (which, start_s) = ctx.round(round);
        let tape = &ctx.tapes[which];
        let now = Round { which, start_s, shared: t.shared.get(round) };
        let record = round + 1 == ctx.rounds;
        for (i, event) in tape.events.iter().enumerate() {
            match *event {
                Event::Wait {
                    dt,
                    moment,
                    b0_eddy_c,
                    maxwell,
                    b_matrix_inc,
                    b_matrix_stored_mz,
                    b_matrix_ste_xy,
                    block_idx,
                    t_block,
                    local_a,
                    local_b,
                } => {
                    if track_inflow && let Some(mot) = fixed.motion {
                        let wrap_b = mot.inflow_wrap_count(spin.pos, start_s + t_block + local_b);
                        if wrap_b != last_wrap {
                            last_wrap = wrap_b;
                            magnet = Magnet::at_rest(
                                fixed.compartments.map(|(_, m)| m),
                                ctx.use_two_pool,
                            );
                            continue;
                        }
                    }
                    let wait = Wait {
                        event: i,
                        dt,
                        moment,
                        b0_eddy_c,
                        maxwell,
                        b_matrix_inc,
                        b_matrix_stored_mz,
                        b_matrix_ste_xy,
                        block_idx,
                        t_block,
                        local_a,
                        local_b,
                    };
                    let lapse = precession(t, &fixed, &now, &wait, &mut worker.scratch);
                    relax(t, &fixed, &now, tape.wait_dt_idx[i], &lapse, &mut magnet);
                }
                Event::Pulse { pulse_idx, t_start, ahead, .. } => {
                    if let Some([c, s]) = ahead {
                        magnet.turn([c, -s]);
                    }
                    excite(t, &fixed, &now, pulse_idx, t_start, &mut magnet, worker);
                    if let Some(on) = ahead {
                        magnet.turn(on);
                    }
                }
                Event::Sample { sample_idx, cos_rx, sin_rx, .. } if record => {
                    receive(t, &fixed, &now, sample_idx, [cos_rx, sin_rx], &magnet, worker);
                }
                Event::Sample { .. } => {}
            }
        }
    }
}

/// Turn about z during a wait, in cycles, and what diffusion leaves.
#[inline(always)]
fn precession(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    now: &Round<'_>,
    wait: &Wait,
    scratch: &mut PhaseScratch,
) -> Lapse {
    let (ctx, spin) = (t.ctx, fixed.spin);
    let gradient = match (fixed.motion, wait.block_idx) {
        (Some(_), _) if let Some(shared) = now.shared => {
            shared.gradient_cycles(wait.event, spin.pos) * ctx.gamma_ratio
        }
        (Some(mot), Some(block_idx)) => {
            mot.gradient_phase_cycles_with_scratch(
                &PhaseQuery {
                    seq: ctx.seq,
                    block: &ctx.seq.blocks[block_idx],
                    t_block: now.start_s + wait.t_block,
                    interval: (wait.local_a, wait.local_b),
                    x0: spin.pos,
                    nonlinear: t.nonlinear,
                },
                scratch,
            ) * ctx.gamma_ratio
        }
        (Some(_), None) => 0.0,
        (None, _) => dot3(wait.moment, fixed.pos_mapped),
    };
    let from = now.start_s + wait.t_block + wait.local_a;
    let middle = 0.5 * (from + (from + wait.dt));
    let pos_mid = match (fixed.motion, now.shared) {
        (Some(_), Some(shared)) if t.places => shared.place(wait.event, spin.pos),
        (Some(mot), None) if t.places => mot.position(spin.pos, middle),
        _ => spin.pos,
    };
    let [scanner, dipole, nonlinear, drift] = field_cycles(t, fixed, wait, from, pos_mid);
    let maxwell =
        t.concomitant.map_or(0.0, |c| c.phase_cycles(&wait.maxwell, pos_mid) * ctx.gamma_ratio);
    let turns = fixed.base_b0_hz * wait.dt
        + scanner
        + dipole
        + gradient
        + wait.b0_eddy_c * ctx.gamma_ratio
        + nonlinear
        + drift
        + maxwell;
    let local = |b: [f64; 6]| match t.nonlinear {
        Some(nl) if b.iter().any(|&v| v != 0.0) => nl.effective_b_matrix(b, pos_mid),
        _ => b,
    };
    let left = |b: [f64; 6]| {
        if !spin.has_diffusion || !(b[0] > 0.0 || b[1] > 0.0 || b[2] > 0.0) {
            return 1.0;
        }
        (-tensor_b_contraction(spin.diffusion_tensor_m2_s, b).max(0.0)).exp()
    };
    let stimulated = ctx.settings.stimulated_echo;
    let b_xy = local(if stimulated { wait.b_matrix_ste_xy } else { wait.b_matrix_inc });
    let b_z = if stimulated { local(wait.b_matrix_stored_mz) } else { [0.0; 6] };
    Lapse { turns, xy: left(b_xy), z: left(b_z), b_xy, b_z }
}

/// Cycles from the fields that change along the way of the spin or in time: the B0 map of the
/// scanner, the dipole field of a turning head, the nonlinear fields and the drift of B0.
#[inline(always)]
fn field_cycles(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    wait: &Wait,
    from: f64,
    pos_mid: Vec3,
) -> [f64; 4] {
    let phantom = t.ctx.phantom;
    let rotating_dipole = t.ctx.rotating_dipole;
    let (x0, dt) = (fixed.spin.pos, wait.dt);
    let Some(mot) = fixed.motion else {
        let nonlinear = match t.nonlinear {
            None => 0.0,
            Some(nl) if nl.dynamic_b0.is_empty() => fixed.static_nl_b0 * dt,
            Some(nl) => nl.b0_integral_cycles(
                pos_mid,
                wait.t_block + wait.local_a,
                wait.t_block + wait.local_b,
            ),
        };
        let drift = t.b0_drift.map_or(0.0, |d| d.integral_cycles(pos_mid, from, from + dt));
        return [0.0, 0.0, nonlinear, drift];
    };
    if !t.moving_field {
        return [0.0; 4];
    }
    // Steps of at most 1 ms through a field that varies with the place or the angle.
    let n_sub = if dt > 1e-3 { ((dt / 1e-3).ceil() as usize).clamp(1, 2048) } else { 1 };
    let h = dt / n_sub as f64;
    let mut sum = [0.0; 4];
    for k in 0..n_sub {
        let start = from + k as f64 * h;
        // One step ends where the wait does, without the rounding of a sum.
        let (middle, local_end) = if n_sub == 1 {
            (0.5 * (from + (from + dt)), wait.t_block + wait.local_b)
        } else {
            (start + 0.5 * h, wait.t_block + wait.local_a + k as f64 * h + h)
        };
        let place = if n_sub == 1 { pos_mid } else { mot.position(x0, middle) };
        if !phantom.b0_hz.is_empty() {
            sum[0] += Around::new(phantom, place).scalar(&phantom.b0_hz) * h;
        }
        if let Some(basis) = rotating_dipole {
            sum[1] +=
                basis.eval_corners(&fixed.around.0, mot.field_dir_in_object_frame(middle)) * h;
        }
        if let Some(nl) = t.nonlinear {
            let local = wait.t_block + wait.local_a + k as f64 * h;
            sum[2] += nl.b0_integral_cycles(place, local, local_end);
        }
        if let Some(d) = t.b0_drift {
            sum[3] += d.integral_cycles(place, start, start + h);
        }
    }
    sum
}

/// Precession and relaxation during a wait.
#[inline(always)]
fn relax(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    now: &Round<'_>,
    dt_idx: usize,
    lapse: &Lapse,
    magnet: &mut Magnet,
) {
    // No index means that no time passes.
    let timed = dt_idx != usize::MAX;
    let at = |width: usize, i: usize| dt_idx * width + i;
    let tissue = fixed.spin.tissue_idx;
    match (magnet, fixed.compartments) {
        (Magnet::Many(state), Some((i, model))) => {
            let n = t.ctx.phantom.compartment_models.len();
            let propagator = timed.then(|| &t.steps_mc[now.which][at(n, i)]);
            wait_many(state, model, propagator, lapse);
        }
        (Magnet::Two(state), _) => {
            let step = timed.then(|| &t.steps_2p[now.which][at(t.n_tissues, tissue)]);
            *state = wait_two(*state, step, lapse);
        }
        (Magnet::One(m), _) => {
            let factors = timed.then(|| t.relax_1p[now.which][at(t.n_tissues, tissue)]);
            *m = wait_one(*m, factors, lapse);
        }
        (Magnet::Many(_), None) => unreachable!("a compartment state comes with its model"),
    }
}

/// The transmit field of all channels at one spin.
struct Transmit {
    /// Magnitude, and the cosine and sine of the phase, relative to the waveform.
    scale: f64,
    phase: [f64; 2],
    /// The waveform itself if the channels play different ones.
    combined: Option<Rf>,
}

/// Per-channel waveforms (compression per amplifier, dynamic pTx) add up into `buffer`; the static
/// weights of `RF_SHIMS` come out as one factor.
#[inline(always)]
fn transmit(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    p: &CompiledPulse,
    start_s: f64,
    buffer: &mut Vec<(f64, f64)>,
) -> Transmit {
    let (phantom, spin) = (t.ctx.phantom, fixed.spin);
    let place = || fixed.motion.map(|mot| mot.position(spin.pos, start_s + 0.5 * p.rf.duration()));
    if let Some(channels) = &p.ptx_channels {
        let mut b1 = std::mem::take(buffer);
        b1.clear();
        b1.resize(p.rf.b1.len(), (0.0, 0.0));
        let place = place();
        for (map, wave) in phantom.tx_maps.iter().zip(channels) {
            let [sr, si] = match place {
                Some(pos) => Around::new(phantom, pos).sum(|i| map[i]),
                None => map[spin.voxel_idx],
            };
            for (dst, &(bx, by)) in b1.iter_mut().zip(wave) {
                dst.0 += sr * bx - si * by;
                dst.1 += sr * by + si * bx;
            }
        }
        return Transmit { scale: 1.0, phase: [1.0, 0.0], combined: Some(Rf { dt: p.rf.dt, b1 }) };
    }
    let Some(weights) = &p.rf_shims else {
        return Transmit { scale: 1.0, phase: [1.0, 0.0], combined: None };
    };
    let [re, im] = match place() {
        Some(pos) => shim_at(phantom, weights, pos),
        None => shimmed(phantom, weights, spin.voxel_idx),
    };
    let scale = re.hypot(im);
    let phase = if scale > 0.0 { [re / scale, im / scale] } else { [1.0, 0.0] };
    Transmit { scale, phase, combined: None }
}

/// Steps per turn at the Larmor frequency, for a pulse in the laboratory frame.
const LAB_STEPS: usize = 24;

/// Turn the magnetisation after a pulse from the frame of its carrier into that of the scanner.
fn leave_carrier(magnet: &mut Magnet, p: &CompiledPulse, rf: &Rf) {
    if p.carrier_hz != 0.0 {
        let (s, c) = (TAU * p.carrier_hz * rf.duration()).sin_cos();
        magnet.turn([c, s]);
    }
}

/// Bake `Rz(+phi) * map * Rz(-phi)` into a 1-pool `[[f64; 4]; 3]` affine map so cached
/// per-spin maps include static transmit phase without recomputing `transmit()` on later TRs.
#[inline]
fn wrap_map_1pool_phase(map: &mut [[f64; 4]; 3], [c, s]: [f64; 2]) {
    if s == 0.0 && c == 1.0 {
        return;
    }
    for row in map.iter_mut() {
        let (a, b) = (row[0], row[1]);
        row[0] = a * c - b * s;
        row[1] = a * s + b * c;
    }
    let (r0, r1) = (map[0], map[1]);
    for col in 0..4 {
        map[0][col] = c * r0[col] - s * r1[col];
        map[1][col] = s * r0[col] + c * r1[col];
    }
}

/// Bake `Rz(+phi) * map * Rz(-phi)` into a 2-pool `mt::Map` (`[[f64; 7]; 6]`).
#[inline]
fn wrap_map_2pool_phase(map: &mut mt::Map, [c, s]: [f64; 2]) {
    if s == 0.0 && c == 1.0 {
        return;
    }
    for row in map.iter_mut() {
        for base in [0usize, 3] {
            let (a, b) = (row[base], row[base + 1]);
            row[base] = a * c - b * s;
            row[base + 1] = a * s + b * c;
        }
    }
    for base in [0usize, 3] {
        let (r0, r1) = (map[base], map[base + 1]);
        for col in 0..7 {
            map[base][col] = c * r0[col] - s * r1[col];
            map[base + 1][col] = s * r0[col] + c * r1[col];
        }
    }
}

/// The frame in which a pulse leaves the magnetisation.
#[derive(PartialEq, Eq)]
enum Frame {
    /// That of the scanner.
    Scanner,
    /// Still turning with the carrier of the pulse, and with the transmit phase.
    Carrier,
}

/// Play the pulse with a map that is already known; `false` if there is none.
#[inline(always)]
fn excite_with_known_map(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    pulse_idx: usize,
    magnet: &mut Magnet,
    worker: &Worker,
) -> bool {
    let p = &t.ctx.pulses[pulse_idx];
    // The maps for the nominal B1 and B0, one per tissue.
    if fixed.nominal && p.rf_shims.is_none() && p.ptx_channels.is_none() {
        if let Some((model, _)) = fixed.compartments {
            let at = pulse_idx * t.ctx.phantom.compartment_models.len() + model;
            if let Some(map) = t.nominal_many_maps.get(at).and_then(Option::as_ref) {
                if let Magnet::Many(state) = magnet {
                    map.apply(state);
                }
                return true;
            }
        } else if let Some(map) = &t.nominal_maps[pulse_idx * t.n_tissues + fixed.spin.tissue_idx] {
            match magnet {
                Magnet::Two(state) => *state = apply_map(map, *state),
                Magnet::One(m) => {
                    *m = apply_map(map, mt::State { water: *m, bound: [0.0, 0.0, 1.0] }).water;
                }
                Magnet::Many(_) => unreachable!("compartments have no nominal map"),
            }
            return true;
        }
    }
    // The own map of a stationary spin for a pulse that comes back, also with dynamic pTx and
    // static RF_SHIMS. It saves `transmit` altogether.
    if !t.keep_map[pulse_idx] || fixed.motion.is_some() {
        return false;
    }
    match magnet {
        Magnet::One(m) => {
            let Some(map) = &worker.own_1pool[pulse_idx] else { return false };
            *m = apply_1pool(map, *m);
        }
        Magnet::Two(state) => {
            let Some(map) = &worker.own_2pool[pulse_idx] else { return false };
            *state = apply_map(map, *state);
        }
        Magnet::Many(state) => {
            let Some(map) = &worker.own_many[pulse_idx] else { return false };
            map.apply(state);
        }
    }
    true
}

fn apply_1pool(map: &[[f64; 4]; 3], m: Vec3) -> Vec3 {
    map.map(|r| dot3([r[0], r[1], r[2]], m) + r[3])
}

/// Play one pulse.
fn excite(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    now: &Round<'_>,
    pulse_idx: usize,
    t_start: f64,
    magnet: &mut Magnet,
    worker: &mut Worker,
) {
    if excite_with_known_map(t, fixed, pulse_idx, magnet, worker) {
        return;
    }
    let (ctx, spin) = (t.ctx, fixed.spin);
    let p = &ctx.pulses[pulse_idx];
    let start_s = now.start_s + t_start;
    let tx = transmit(t, fixed, p, start_s, &mut worker.ptx_b1);
    let rf = tx.combined.as_ref().unwrap_or(&p.rf);
    let b1_rel = match fixed.motion {
        Some(mot) if !ctx.phantom.b1_rel.is_empty() => {
            b1_at(ctx.phantom, mot.position(spin.pos, start_s + 0.5 * rf.duration()))
        }
        _ => spin.b1_rel,
    };
    let pctx = PulseCtx {
        scale: tx.scale * b1_rel,
        gamma_ratio: ctx.gamma_ratio,
        base_b0_hz: fixed.base_b0_hz,
        pos_mapped: fixed.pos_mapped,
        pos_raw: spin.pos,
        static_nl_b0: fixed.static_nl_b0,
        t_pulse_global: start_s,
        t_pulse_cycle: t_start,
        concomitant: t.concomitant,
        nonlinear: t.nonlinear,
        motion: fixed.motion,
        b0_drift: t.b0_drift,
        phantom: ctx.phantom,
        rotating_dipole: ctx.rotating_dipole,
        rest_around: fixed.around,
    };
    // U(e^{i phi} B1) = Rz(+phi) U(B1) Rz(-phi) holds for any number of pools. A map that is kept
    // holds the turns itself.
    let [c, s] = tx.phase;
    let phase = (s != 0.0 || c != 1.0).then_some([c, s]);
    let keep = t.keep_map[pulse_idx] && fixed.motion.is_none();
    if !keep && phase.is_some() {
        magnet.turn([c, -s]);
    }
    let shot =
        Shot { t, fixed, pulse_idx, p, rf, own_wave: tx.combined.is_some(), pctx, phase, keep };
    let frame = match (&mut *magnet, fixed.compartments) {
        (Magnet::Many(state), Some((which, model))) => {
            shot.many_pools(state, which, model, &mut worker.own_many[pulse_idx])
        }
        (Magnet::Two(state), _)
            if ctx.settings.lineshape == mt::Lineshape::GeneralizedBloch
                && fixed.pools.has_bound() =>
        {
            shot.generalized_bloch(state, &mut worker.own_2pool[pulse_idx])
        }
        (Magnet::Two(state), _) => shot.two_pools(state, &mut worker.own_2pool[pulse_idx]),
        (Magnet::One(m), _) if ctx.settings.lab_frame => {
            shot.lab_frame(m, &mut worker.own_1pool[pulse_idx])
        }
        (Magnet::One(m), _) => shot.one_pool(m, &mut worker.own_1pool[pulse_idx]),
        (Magnet::Many(_), None) => unreachable!("a compartment state comes with its model"),
    };
    if frame == Frame::Carrier {
        leave_carrier(magnet, p, rf);
    }
    if let Some(turn) = phase
        && (!keep || frame == Frame::Carrier)
    {
        magnet.turn(turn);
    }
    if let Some(rf) = tx.combined {
        worker.ptx_b1 = rf.b1;
    }
}

/// One pulse as one spin meets it.
struct Shot<'a> {
    t: &'a Tables<'a>,
    fixed: &'a Fixed<'a>,
    pulse_idx: usize,
    p: &'a CompiledPulse,
    rf: &'a Rf,
    /// Whether the waveform is that of this spin alone, so that no table holds for it.
    own_wave: bool,
    pctx: PulseCtx<'a>,
    /// Cosine and sine of the transmit phase, unless that is zero.
    phase: Option<[f64; 2]>,
    /// Whether the map is kept for the next time.
    keep: bool,
}

impl Shot<'_> {
    fn scale(&self) -> f64 {
        self.pctx.scale * self.pctx.gamma_ratio
    }

    fn mean_offset(&self) -> f64 {
        self.pctx.mean_offset(self.p, self.rf.b1.len())
    }

    fn offset_varies(&self) -> bool {
        self.p.grad_hz_per_m.is_some() || self.p.b0_eddy_hz.is_some()
    }

    fn many_pools(
        &self,
        state: &mut MultiPoolState,
        which: usize,
        model: &MultiPoolVoxel,
        own: &mut Option<MultiPoolPulseMap>,
    ) -> Frame {
        let (p, rf, pctx) = (self.p, self.rf, &self.pctx);
        let table = if self.own_wave {
            None
        } else {
            let at = self.pulse_idx * self.t.ctx.phantom.compartment_models.len() + which;
            self.t.ihmt_specs.get(at).and_then(Option::as_ref)
        };
        let mut map = if let &[(bx, by)] = rf.b1.as_slice() {
            let scale = self.scale();
            model.rf_block_map((bx * scale, by * scale), pctx.offset(p, 0), rf.dt, None)
        } else if let Some(spec) = table {
            model.ihmt_pulse_map(spec, self.scale(), self.mean_offset())
        } else if let Some(bound) = model.bound_pool
            && bound.dipolar.is_some()
            && p.grad_hz_per_m.is_none()
        {
            let spec = IhmtPulseSpec::new(rf, bound.t2_bound);
            model.ihmt_pulse_map(&spec, self.scale(), self.mean_offset())
        } else {
            if let Some([c, s]) = self.phase
                && self.keep
            {
                for m in &mut state.m[..state.n_pools] {
                    *m = turned_z(*m, [c, -s]);
                }
            }
            let sub = ((rf.dt / 10e-6).ceil() as usize).max(1);
            let sub_dt = rf.dt / sub as f64;
            let half = model.rf_half_propagator(0.5 * sub_dt);
            for (j, &(bx, by)) in rf.b1.iter().enumerate() {
                let b1 = (bx * pctx.scale * pctx.gamma_ratio, by * pctx.scale * pctx.gamma_ratio);
                let offset = pctx.offset(p, j);
                for _ in 0..sub {
                    state.step_rf_sample_with(model, &half, b1, offset, sub_dt);
                }
            }
            return Frame::Carrier;
        };
        if p.carrier_hz != 0.0 {
            let (s, c) = (TAU * p.carrier_hz * rf.duration()).sin_cos();
            map.post_turn_z([c, s]);
        }
        if self.keep {
            if let Some(phase) = self.phase {
                map.wrap_phase_z(phase);
            }
            map.apply(state);
            *own = Some(map);
        } else {
            map.apply(state);
        }
        Frame::Scanner
    }

    fn generalized_bloch(&self, state: &mut mt::State, own: &mut Option<mt::Map>) -> Frame {
        let (p, rf, pools, scale) = (self.p, self.rf, &self.fixed.pools, self.scale());
        let offset = |j| self.pctx.offset(p, j);
        if self.keep {
            let mut map = if self.offset_varies() {
                generalized_bloch_map_varying(pools, rf, scale, offset)
            } else {
                generalized_bloch_map(pools, rf, scale, self.mean_offset())
            };
            leave_carrier_frame(&mut map, p, rf);
            self.keep_2pool(map, state, own);
            return Frame::Scanner;
        }
        let (water, bound_z, rf) = (state.water, state.bound[2], scaled(rf, scale));
        let (water, bound_z) = if self.offset_varies() {
            mt::gen_bloch::pulse_generalized_bloch_varying(pools, water, bound_z, &rf, offset)
        } else {
            let offset = self.mean_offset();
            mt::gen_bloch::pulse_generalized_bloch(pools, water, bound_z, &rf, offset)
        };
        *state = mt::State { water, bound: [0.0, 0.0, bound_z] };
        Frame::Carrier
    }

    fn two_pools(&self, state: &mut mt::State, own: &mut Option<mt::Map>) -> Frame {
        let table = if self.own_wave {
            None
        } else {
            let at = self.pulse_idx * self.t.n_tissues + self.fixed.spin.tissue_idx;
            self.t.sl_steps.get(at).and_then(Option::as_ref)
        };
        let map = pulse_map_2pool(&self.fixed.pools, table, self.p, self.rf, &self.pctx);
        if self.keep {
            self.keep_2pool(map, state, own);
        } else {
            *state = apply_map(&map, *state);
        }
        Frame::Scanner
    }

    fn keep_2pool(&self, mut map: mt::Map, state: &mut mt::State, own: &mut Option<mt::Map>) {
        if let Some(phase) = self.phase {
            wrap_map_2pool_phase(&mut map, phase);
        }
        *state = apply_map(&map, *state);
        *own = Some(map);
    }

    fn lab_frame(&self, m: &mut Vec3, own: &mut Option<[[f64; 4]; 3]>) -> Frame {
        let (p, rf, scale) = (self.p, self.rf, self.scale());
        // `offset` counts frequencies the other way round for `bloch`, so the main field turns
        // the other way too: otherwise the counter-rotating component shifts the resonance
        // down instead of up. The carrier is that of the pulse, not of the scanner.
        let field_t = -(self.t.ctx.settings.field_t + p.carrier_hz / GAMMA_HZ_PER_T);
        let (t1, t2) = (self.fixed.tissue.t1, self.fixed.tissue.t2);
        let offset = |j| self.pctx.offset(p, j);
        if self.keep {
            let mut map = if self.offset_varies() {
                bloch::map_lab_frame_3_varying(field_t, rf, scale, offset, t1, t2, LAB_STEPS)
            } else {
                let offset = self.mean_offset();
                bloch::map_lab_frame_3(field_t, rf, scale, offset, t1, t2, LAB_STEPS)
            };
            leave_carrier_frame(&mut map, p, rf);
            self.keep_1pool(map, m, own);
            return Frame::Scanner;
        }
        let f0_hz = GAMMA_HZ_PER_T * field_t;
        let rf = scaled(rf, scale);
        *m = if self.offset_varies() {
            bloch::simulate_lab_frame_varying(*m, field_t, f0_hz, &rf, offset, t1, t2, LAB_STEPS)
        } else {
            let b0_t = field_t + self.mean_offset() / GAMMA_HZ_PER_T;
            bloch::simulate_lab_frame(*m, b0_t, f0_hz, &rf, t1, t2, LAB_STEPS)
        };
        Frame::Carrier
    }

    fn one_pool(&self, m: &mut Vec3, own: &mut Option<[[f64; 4]; 3]>) -> Frame {
        let (t1, t2) = (self.fixed.tissue.t1, self.fixed.tissue.t2);
        if self.keep {
            let map = pulse_map_1pool(t1, t2, self.p, self.rf, &self.pctx);
            self.keep_1pool(map, m, own);
        } else {
            *m = apply_pulse_1pool(*m, t1, t2, self.p, self.rf, &self.pctx);
        }
        Frame::Scanner
    }

    fn keep_1pool(&self, mut map: [[f64; 4]; 3], m: &mut Vec3, own: &mut Option<[[f64; 4]; 3]>) {
        if let Some(phase) = self.phase {
            wrap_map_1pool_phase(&mut map, phase);
        }
        *m = apply_1pool(&map, *m);
        *own = Some(map);
    }
}

/// Add the signal at one ADC sample to every coil.
#[inline(always)]
fn receive(
    t: &Tables<'_>,
    fixed: &Fixed<'_>,
    now: &Round<'_>,
    sample_idx: usize,
    receiver: [f64; 2],
    magnet: &Magnet,
    worker: &mut Worker,
) {
    let (phantom, spin) = (t.ctx.phantom, fixed.spin);
    let water = magnet.water();
    worker.check(water);
    if let Magnet::Two(state) = magnet {
        worker.check(state.bound);
    }
    // Negative Fourier phase: signal is Mx - i My rotated by rx_phase.
    let sig = cmul([water[0], -water[1]], receiver);
    let signal = [sig[0] * spin.weight, sig[1] * spin.weight];
    let base = sample_idx * t.coils;
    let to = &mut worker.k[base..base + t.coils];
    if phantom.coil_maps.is_empty() {
        to[0][0] += signal[0];
        to[0][1] += signal[1];
    } else if let Some(mot) = fixed.motion {
        let place =
            mot.position(spin.pos, now.start_s + t.ctx.tapes[now.which].times_s[sample_idx]);
        receive_at(phantom, place, signal, to);
    } else {
        for (to, map) in to.iter_mut().zip(&phantom.coil_maps) {
            let p = cmul(signal, map[spin.voxel_idx]);
            to[0] += p[0];
            to[1] += p[1];
        }
    }
}

impl Worker {
    /// Remember the longest vector, and whether one was no number.
    #[inline]
    fn check(&mut self, m: Vec3) {
        let norm2 = dot3(m, m);
        if !norm2.is_finite() {
            self.nonfinite = true;
        } else if norm2 > self.max_norm2 {
            self.max_norm2 = norm2;
        }
    }
}
