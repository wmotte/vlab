//! The spins of an image on the CPU.
//!
//! [`Tables`] holds what all spins share, [`Fixed`] what one spin keeps throughout, and [`Magnet`]
//! what the events change.

use super::{
    compile::{CompiledPulse, CompiledSeq, Event},
    spins::Spin,
};
use crate::{
    ImagePhantom, ImageSettings,
    multicomp::{IhmtPulseSpec, MultiPoolPropagator, MultiPoolPulseMap},
};
use rayon::prelude::*;
use vlab_hardware::{
    concomitant::Concomitant,
    motion::{DynamicB0Drift, MotionModel, PhaseScratch},
    nonlinear::NonlinearFields,
};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::Sequence;

mod magnet;
mod place;
mod pulse;
mod shared;
mod spin;

pub(super) use place::Around;
use shared::SharedMotion;
use spin::follow;

const CHUNK: usize = 64;
/// Complex values in all partial k-spaces together (0.5 GB). Above it there is one per thread.
const MAX_PARTIAL: usize = 1 << 25;
/// The same when there is one per thread (2 GB).
const MAX_PARTIAL_THREADS: usize = 1 << 27;
/// Distinct pulses for which every thread keeps the map of the current spin.
const MAX_OWN_MAPS: usize = 4096;

pub(super) struct CpuSimCtx<'a> {
    pub(super) seq: &'a Sequence,
    /// One repetition that is played `rounds` times, or every repetition by itself.
    pub(super) tapes: &'a [CompiledSeq],
    pub(super) pulses: &'a [CompiledPulse],
    pub(super) spins: &'a [Spin],
    pub(super) all_tissues: &'a [Tissue],
    pub(super) phantom: &'a ImagePhantom,
    pub(super) settings: &'a ImageSettings,
    pub(super) use_two_pool: bool,
    pub(super) rounds: usize,
    pub(super) gamma_ratio: f64,
    pub(super) enforce_unit_sphere: bool,
    pub(super) static_dipole_hz: Option<&'a [f64]>,
    pub(super) rotating_dipole: Option<&'a crate::dipole::RotatingDipoleBasis>,
}

/// What all spins share: the choices that follow from the settings, and work done beforehand.
struct Tables<'a> {
    ctx: &'a CpuSimCtx<'a>,
    motion: Option<&'a MotionModel>,
    nonlinear: Option<&'a NonlinearFields>,
    concomitant: Option<Concomitant>,
    b0_drift: Option<&'a DynamicB0Drift>,
    /// Whether a moving spin meets a B0 that varies with the place, the angle or the time.
    moving_field: bool,
    /// Whether the place of a moving spin halfway a wait matters.
    places: bool,
    /// Per repetition, or empty when every spin integrates its own path.
    shared: Vec<SharedMotion>,
    coils: usize,
    n_tissues: usize,
    /// Per pulse and tissue: the steps of a bound pool without a Lorentzian line.
    sl_steps: Vec<Option<mt::PulseSteps>>,
    /// Per pulse and tissue: the map of a non-selective pulse at the nominal B1 and B0.
    nominal_maps: Vec<Option<mt::Map>>,
    /// Per pulse and compartment model: precomputed ihMT power spectrum for shaped pulses.
    ihmt_specs: Vec<Option<IhmtPulseSpec>>,
    /// Per pulse and compartment model: precomputed nominal affine map (non-gradient, single-ch).
    nominal_many_maps: Vec<Option<MultiPoolPulseMap>>,
    /// Pulses whose map a spin keeps, since it meets them more often.
    keep_map: Vec<bool>,
    /// Per repetition, for every distinct wait and tissue: `(e1, e2)` of one pool.
    relax_1p: Vec<Vec<(f64, f64)>>,
    steps_2p: Vec<Vec<mt::Step>>,
    /// The same for every compartment model.
    steps_mc: Vec<Vec<MultiPoolPropagator>>,
}

impl CpuSimCtx<'_> {
    /// The tape of a repetition, and when it starts.
    fn round(&self, round: usize) -> (usize, f64) {
        super::repetition(self.tapes, self.rounds, round)
    }
}

/// Buffers of one thread.
struct Worker {
    k: Vec<[f64; 2]>,
    scratch: PhaseScratch,
    ptx_b1: Vec<(f64, f64)>,
    own_1pool: Vec<Option<[[f64; 4]; 3]>>,
    own_2pool: Vec<Option<mt::Map>>,
    own_many: Vec<Option<MultiPoolPulseMap>>,
    max_norm2: f64,
    nonfinite: bool,
}

pub(super) fn run_image_cpu(ctx: &CpuSimCtx<'_>) -> Result<Vec<[f64; 2]>, Error> {
    let tables = Tables::new(ctx);
    let spins = ctx.spins;
    // At most 16 batches of spins, whatever the number of threads, so the sums are identical. Only
    // the batches that run at the same time have a k-space of their own.
    let n_batches = spins.len().div_ceil(CHUNK).clamp(1, 16);
    let batch_size = spins.len().div_ceil(n_batches);
    let buf_len = ctx.tapes[ctx.tapes.len() - 1].times_s.len() * tables.coils;
    let live = if n_batches.saturating_mul(buf_len) <= MAX_PARTIAL {
        n_batches
    } else {
        rayon::current_num_threads().min(n_batches).min(MAX_PARTIAL_THREADS / buf_len).max(1)
    };
    let mut workers: Vec<Worker> = (0..live).map(|_| Worker::new(ctx, buf_len)).collect();
    let mut flat = vec![[0.0_f64; 2]; buf_len];
    let mut max_norm2 = 0.0_f64;
    let mut nonfinite = false;
    for first in (0..n_batches).step_by(live) {
        let busy = live.min(n_batches - first);
        workers[..busy].par_iter_mut().enumerate().for_each(|(w, worker)| {
            let start = ((first + w) * batch_size).min(spins.len());
            let end = (start + batch_size).min(spins.len());
            worker.k.fill([0.0; 2]);
            worker.max_norm2 = 0.0;
            worker.nonfinite = false;
            for spin in &spins[start..end] {
                follow(&tables, spin, worker);
            }
        });
        for worker in &workers[..busy] {
            nonfinite |= worker.nonfinite;
            max_norm2 = max_norm2.max(worker.max_norm2);
            for (dst, src) in flat.iter_mut().zip(&worker.k) {
                dst[0] += src[0];
                dst[1] += src[1];
            }
        }
    }
    let norm_limit = (1.0 + 1e-4) * (1.0 + 1e-4);
    if nonfinite || (ctx.enforce_unit_sphere && max_norm2 > norm_limit) {
        return Err(Kind::Unsettled.error(format!(
            "Bloch magnetization violated physical unit-sphere bound (max |M| = {:.6})",
            max_norm2.sqrt()
        )));
    }
    Ok(flat)
}

impl Worker {
    fn new(ctx: &CpuSimCtx<'_>, buf_len: usize) -> Self {
        let n_pulses = ctx.pulses.len();
        let has_mc = !ctx.phantom.compartment_models.is_empty();
        Self {
            k: vec![[0.0; 2]; buf_len],
            scratch: PhaseScratch::default(),
            ptx_b1: Vec::new(),
            own_1pool: vec![None; if ctx.use_two_pool { 0 } else { n_pulses }],
            own_2pool: vec![None; if ctx.use_two_pool { n_pulses } else { 0 }],
            own_many: vec![None; if has_mc { n_pulses } else { 0 }],
            max_norm2: 0.0,
            nonfinite: false,
        }
    }
}

impl<'a> Tables<'a> {
    fn new(ctx: &'a CpuSimCtx<'a>) -> Self {
        let CpuSimCtx { tapes, all_tissues, phantom, settings, use_two_pool, .. } = *ctx;
        let motion = settings.motion.as_ref().filter(|m| !m.is_static());
        let nonlinear = settings.nonlinear.as_ref();
        let b0_drift = settings.b0_drift.as_ref();
        // In a field that stays the same, a pulse does the same to a spin every time it is played.
        let fixed_field = motion.is_none()
            && b0_drift.is_none()
            && nonlinear.is_none_or(|nl| nl.dynamic_b0.is_empty());
        let sl_steps = bound_pool_steps(ctx, fixed_field);
        let at_rest = motion.is_none() && nonlinear.is_none() && b0_drift.is_none();
        let nominal_maps = if at_rest && !settings.lab_frame {
            nominal_maps(ctx, &sl_steps)
        } else {
            vec![None; ctx.pulses.len() * all_tissues.len()]
        };
        let n_mc = phantom.compartment_models.len();
        let mut ihmt_specs = vec![None; ctx.pulses.len() * n_mc];
        let mut nominal_many_maps = vec![None; ctx.pulses.len() * n_mc];
        if n_mc > 0 {
            for (pi, pulse) in ctx.pulses.iter().enumerate() {
                let single_ch = pulse.rf_shims.is_none() && pulse.ptx_channels.is_none();
                for (mi, model) in phantom.compartment_models.iter().enumerate() {
                    let slot = pi * n_mc + mi;
                    if let Some(bp) = model.bound_pool
                        && bp.dipolar.is_some()
                        && pulse.grad_hz_per_m.is_none()
                        && pulse.rf.b1.len() > 1
                        && single_ch
                    {
                        let spec = IhmtPulseSpec::new(&pulse.rf, bp.t2_bound);
                        if at_rest && pulse.b0_eddy_hz.is_none() {
                            let mut map =
                                model.ihmt_pulse_map(&spec, ctx.gamma_ratio, pulse.carrier_hz);
                            if pulse.carrier_hz != 0.0 {
                                let (s, c) = (std::f64::consts::TAU
                                    * pulse.carrier_hz
                                    * pulse.rf.duration())
                                .sin_cos();
                                map.post_turn_z([c, s]);
                            }
                            nominal_many_maps[slot] = Some(map);
                        }
                        ihmt_specs[slot] = Some(spec);
                    } else if at_rest
                        && single_ch
                        && pulse.grad_hz_per_m.is_none()
                        && pulse.b0_eddy_hz.is_none()
                        && pulse.rf.b1.len() == 1
                    {
                        let (bx, by) = pulse.rf.b1[0];
                        let mut map = model.rf_block_map(
                            (bx * ctx.gamma_ratio, by * ctx.gamma_ratio),
                            pulse.carrier_hz,
                            pulse.rf.dt,
                            None,
                        );
                        if pulse.carrier_hz != 0.0 {
                            let (s, c) =
                                (std::f64::consts::TAU * pulse.carrier_hz * pulse.rf.duration())
                                    .sin_cos();
                            map.post_turn_z([c, s]);
                        }
                        nominal_many_maps[slot] = Some(map);
                    }
                }
            }
        }
        let per_tissue = |tape: &CompiledSeq| {
            let each = |&dt: &f64| {
                all_tissues.iter().map(move |t| ((-dt / t.t1).exp(), (-dt / t.t2).exp()))
            };
            tape.unique_dts.iter().flat_map(each).collect()
        };
        let two_pool_steps = |tape: &CompiledSeq| {
            let each = |&dt: &f64| all_tissues.iter().map(move |t| t.pools.stepper(dt));
            if use_two_pool { tape.unique_dts.iter().flat_map(each).collect() } else { Vec::new() }
        };
        let compartment_steps = |tape: &CompiledSeq| {
            let each =
                |&dt: &f64| phantom.compartment_models.iter().map(move |m| m.free_propagator(dt));
            tape.unique_dts.iter().flat_map(each).collect()
        };
        let moving_field = motion.is_some()
            && (!phantom.b0_hz.is_empty()
                || ctx.rotating_dipole.is_some()
                || nonlinear.is_some()
                || b0_drift.is_some());
        let places = moving_field || settings.concomitant.is_some();
        Self {
            ctx,
            moving_field,
            places,
            shared: SharedMotion::per_round(ctx, motion, places),
            motion,
            nonlinear,
            concomitant: settings.concomitant,
            b0_drift,
            coils: phantom.coil_maps.len().max(1),
            n_tissues: all_tissues.len(),
            sl_steps,
            nominal_maps,
            ihmt_specs,
            nominal_many_maps,
            keep_map: maps_worth_keeping(ctx, fixed_field),
            relax_1p: tapes.iter().map(per_tissue).collect(),
            steps_2p: tapes.iter().map(two_pool_steps).collect(),
            steps_mc: tapes.iter().map(compartment_steps).collect(),
        }
    }
}

fn bound_pool_steps(ctx: &CpuSimCtx<'_>, fixed_field: bool) -> Vec<Option<mt::PulseSteps>> {
    let lineshape = ctx.settings.lineshape;
    if !ctx.use_two_pool || lineshape == mt::Lineshape::Lorentz {
        return Vec::new();
    }
    let steps = |pulse: &CompiledPulse, t: &Tissue| {
        // Samples with the same label see the same field.
        let label = |j: usize| {
            // Motion and drift change the field under an even waveform too.
            if !fixed_field {
                return j as f64;
            }
            let g = pulse.grad_hz_per_m.as_ref().map_or(0.0, |v| {
                let [gx, gy, gz] = v[j];
                gx + 1.31 * gy + 1.73 * gz
            });
            let e = pulse.b0_eddy_hz.as_ref().map_or(0.0, |v| v[j]);
            pulse.carrier_hz + g + e
        };
        t.pools
            .has_bound()
            .then(|| mt::PulseSteps::new_with_lineshape(&t.pools, &pulse.rf, &label, lineshape))
    };
    ctx.pulses.iter().flat_map(|p| ctx.all_tissues.iter().map(move |t| steps(p, t))).collect()
}

/// The maps of the pulses without gradient for a spin at the nominal B1 and B0.
fn nominal_maps(ctx: &CpuSimCtx<'_>, sl_steps: &[Option<mt::PulseSteps>]) -> Vec<Option<mt::Map>> {
    let n_tissues = ctx.all_tissues.len();
    let mut out = vec![None; ctx.pulses.len() * n_tissues];
    for (pi, pulse) in ctx.pulses.iter().enumerate() {
        if pulse.grad_hz_per_m.is_some()
            || pulse.b0_eddy_hz.is_some()
            || pulse.rf_shims.is_some()
            || pulse.ptx_channels.is_some()
        {
            continue;
        }
        for (ti, t) in ctx.all_tissues.iter().enumerate() {
            let pools =
                if ctx.use_two_pool { t.pools } else { Tissue::water(1.0, t.t1, t.t2, t.t2).pools };
            let at = pi * n_tissues + ti;
            let mut m = match sl_steps.get(at).and_then(Option::as_ref) {
                Some(_) if ctx.settings.lineshape == mt::Lineshape::GeneralizedBloch => {
                    pulse::generalized_bloch_map(
                        &pools,
                        &pulse.rf,
                        ctx.gamma_ratio,
                        pulse.carrier_hz,
                    )
                }
                Some(steps) => {
                    steps.pulse_map6_super_lorentz(&pulse.rf, ctx.gamma_ratio, |_| pulse.carrier_hz)
                }
                None => pools.pulse_map(&pulse.rf, ctx.gamma_ratio, |_| pulse.carrier_hz),
            };
            pulse::leave_carrier_frame(&mut m, pulse, &pulse.rf);
            out[at] = Some(m);
        }
    }
    out
}

fn maps_worth_keeping(ctx: &CpuSimCtx<'_>, fixed_field: bool) -> Vec<bool> {
    let mut uses = vec![0usize; ctx.pulses.len()];
    let mut plays = vec![0usize; ctx.tapes.len()];
    (0..ctx.rounds).for_each(|round| plays[ctx.round(round).0] += 1);
    for (tape, plays) in ctx.tapes.iter().zip(plays) {
        for ev in &tape.events {
            if let Event::Pulse { pulse_idx, .. } = *ev {
                uses[pulse_idx] += plays;
            }
        }
    }
    // A one-pool map costs four passes through the pulse.
    let worth = if ctx.use_two_pool { 2 } else { 6 };
    let few = ctx.pulses.len() <= MAX_OWN_MAPS;
    uses.iter().map(|&u| fixed_field && few && u >= worth).collect()
}
