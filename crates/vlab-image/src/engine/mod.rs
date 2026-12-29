//! Compiled-tape spatially-resolved Bloch & two-pool MT image forward engine.
//!
//! Organised into focused submodules:
//! - [`compile`]: Pulseq sequence compilation into flat event tapes and b-matrix increments,
//! - [`spins`]: sub-voxel / whole-voxel quadrature spin-grid construction and T2* diagnostics,
//! - [`cpu`]: Rayon-parallel 1-pool/2-pool CPU Bloch engine with motion, dipole & diffusion,
//! - [`gpu`]: Apple Silicon Metal GPU dispatch for eligible 1-pool acquisitions,
//! - [`other_voxels`]: Monte Carlo and J-coupled voxels, added to the same k-space.

mod compile;
mod cpu;
mod gpu;
mod other_voxels;
mod spins;

pub(crate) use spins::t2star_warning;

pub use compile::{BlockEnd, CompiledPulse, CompiledSeq, Encoding, Event, tensor_b_contraction};
pub use spins::Spin;

use compile::{CompileOpts, PulseBook, Turn, compile_sequence};
use cpu::{Around, CpuSimCtx, run_image_cpu};
use gpu::{ExtGpuCtx, run_image_ext_gpu, run_image_gpu};
use other_voxels::OtherVoxels;
use spins::{build_spins, even_points, voxel_points, whole_voxel_obstacle};

/// Compiled forward plan shared between [`crate::simulate_image`] and reverse-mode autodiff
/// (`vlab_autodiff::image_bloch`), guaranteeing identical spins, event tapes, and field models.
pub struct CompiledImagePlan {
    pub tapes: Vec<CompiledSeq>,
    pub pulses: Vec<CompiledPulse>,
    pub spins: Vec<Spin>,
    pub all_tissues: Vec<Tissue>,
    pub use_two_pool: bool,
    pub rounds: usize,
    pub gamma_ratio: f64,
    pub coils: usize,
    pub static_dipole_hz: Option<Vec<f64>>,
    pub rotating_dipole: Option<crate::dipole::RotatingDipoleBasis>,
}

/// Trilinear interpolation corners `(voxel_idx, weight)` for an arbitrary 3D coordinate in metres.
#[inline]
pub fn trilinear_around(phantom: &ImagePhantom, place: Vec3) -> [(usize, f64); 8] {
    Around::new(phantom, place).0
}

/// Compile a Pulseq [`Sequence`] and [`ImagePhantom`] into the exact spin set, event tapes,
/// pulses, and susceptibility dipole fields used by [`crate::simulate_image`].
pub fn compile_image_plan(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
) -> Result<CompiledImagePlan, Error> {
    phantom.validate()?;
    let gamma_ratio = settings.nucleus.relative_to_h1()?;
    let rounds = settings.dummies.saturating_add(1);
    // Every phase has a pulse of its own, for the derivative with respect to that phase.
    let (tapes, pulses) =
        compile_repetitions(seq, settings, tracks_diffusion(phantom), true, true)?;
    let recorded = tapes.last().expect("at least one repetition");
    let points = spin_points(&tapes, &pulses, phantom, settings, is_gated(seq, settings))?;
    let (spins, all_tissues, _, _) = build_spins(phantom, &points, settings.seed)?;
    let n_samples = recorded.times_s.len();
    let coils = phantom.coil_maps.len().max(1);
    if n_samples.saturating_mul(coils) > MAX_KSPACE_COMPLEX {
        return Err(Kind::Refused.error("k-space samples * coils exceeds memory limit"));
    }
    let use_two_pool = all_tissues.iter().any(|t| two_pools(t, settings));
    let resolved_mre_motion = if let Some(mre) = &settings.mre {
        Some(crate::resolve_mre_motion(mre, phantom, settings.motion.as_ref())?)
    } else {
        None
    };
    let motion =
        resolved_mre_motion.as_ref().or(settings.motion.as_ref()).filter(|m| !m.is_static());
    let (static_dipole_hz, rotating_dipole) = susceptibility_field(phantom, settings, motion)?;
    Ok(CompiledImagePlan {
        tapes,
        pulses,
        spins,
        all_tissues,
        use_two_pool,
        rounds,
        gamma_ratio,
        coils,
        static_dipole_hz,
        rotating_dipole,
    })
}

fn tracks_diffusion(phantom: &ImagePhantom) -> bool {
    !phantom.diffusion_um2_ms.is_empty()
        || !phantom.diffusion_tensor_um2_ms.is_empty()
        || phantom.spectral_components.iter().any(|c| c.diffusion_um2_ms > 0.0)
        || (phantom.compartment_models.iter())
            .any(|m| m.pools.iter().any(|p| p.diffusion_tensor_um2_ms.is_some()))
}

fn two_pools(t: &Tissue, settings: &ImageSettings) -> bool {
    !settings.one_pool && t.pools.bound_fraction > 0.0
}

/// Whether the drift depends on the place in another way than linearly.
fn varies_by_slice(drift: &vlab_hardware::motion::DynamicB0Drift) -> bool {
    drift.slice_phase.is_some() || drift.also.iter().any(varies_by_slice)
}

/// Whether triggers make the repetitions differ: the next heartbeat need not come at the same point
/// of the cycle.
fn is_gated(seq: &Sequence, settings: &ImageSettings) -> bool {
    settings.trigger_period_s.is_some() && seq.triggers.iter().any(Option::is_some)
}

/// First repetition that plays tape `which` of `n_tapes`: one tape for all, one for each, or the
/// first, those in between and the last.
fn first_round(n_tapes: usize, rounds: usize, which: usize) -> usize {
    if which > 0 && which + 1 == n_tapes && n_tapes > 2 { rounds - 1 } else { which }
}

/// The tape that a repetition plays, and when the repetition starts.
pub fn repetition(tapes: &[CompiledSeq], rounds: usize, round: usize) -> (usize, f64) {
    let last = tapes.len() - 1;
    let which = if round + 1 == rounds { last } else { round.min(last.max(2) - 1).min(last) };
    let tape = &tapes[which];
    let since = round - first_round(tapes.len(), rounds, which);
    (which, tape.start_s + since as f64 * tape.cycle_s)
}

/// The tapes of all repetitions and their pulses. The last tape is the one that is recorded.
pub fn compile_repetitions(
    seq: &Sequence,
    settings: &ImageSettings,
    track_diffusion: bool,
    every_phase: bool,
    mark_block_ends: bool,
) -> Result<(Vec<CompiledSeq>, Vec<CompiledPulse>), Error> {
    let gamma_ratio = settings.nucleus.relative_to_h1()?;
    let rounds = settings.dummies.saturating_add(1);
    let mut book = PulseBook::new(
        every_phase,
        settings.rf_compression_ut,
        settings.rf_am_pm_deg,
        settings.dynamic_ptx_waves.clone(),
    );
    // The pulse itself moves, so the gradient outside the pulse counts from its new place too.
    let mut moved: Sequence;
    let seq = if settings.rf_grad_delay_s == 0.0 {
        seq
    } else {
        moved = seq.clone();
        vlab_hardware::apply_rf_grad_delay(&mut moved, settings.rf_grad_delay_s)?;
        &moved
    };
    let gated = is_gated(seq, settings);
    let has = |once: i32| rounds > 1 && seq.block_labels.iter().any(|l| l.once == once);
    let n_tapes = if gated {
        rounds
    } else if has(2) {
        rounds.min(3)
    } else if has(1) {
        2
    } else {
        1
    };
    let mut tapes: Vec<CompiledSeq> = Vec::new();
    let mut now = 0.0;
    for i in 0..n_tapes {
        let from = first_round(n_tapes, rounds, i);
        let opts = CompileOpts {
            use_concomitant: settings.concomitant.is_some(),
            gamma_ratio,
            trigger_period_s: settings.trigger_period_s,
            track_diffusion,
            label_filter: settings.label_filter,
            turn: Turn { first: from == 0, last: i + 1 == n_tapes },
            mark_block_ends,
        };
        let tape = compile_sequence(seq, opts, now, &mut book)?;
        if gated && tape.events.len().saturating_mul(rounds) > MAX_GATED_EVENTS {
            return Err(Kind::Refused.error("too many events in the dummies of a triggered scan"));
        }
        let until = if i + 1 < n_tapes { first_round(n_tapes, rounds, i + 1) } else { from + 1 };
        now += (until - from) as f64 * tape.cycle_s;
        tapes.push(tape);
    }
    Ok((tapes, book.pulses))
}

/// The places of the spins in a voxel.
fn spin_points(
    tapes: &[CompiledSeq],
    pulses: &[CompiledPulse],
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    gated: bool,
) -> Result<spins::VoxelPoints, Error> {
    if !settings.whole_voxels {
        let asked = settings.sub_voxels.iter().copied().fold(1, usize::saturating_mul);
        if asked > MAX_ACTIVE_SPINS {
            return Err(Kind::Refused
                .error(format!("active spins ({asked}) exceed limit {MAX_ACTIVE_SPINS}")));
        }
        return Ok(even_points(settings.sub_voxels));
    }
    let rounds = settings.dummies.saturating_add(1);
    if let Some(what) = whole_voxel_obstacle(settings, gated) {
        return Err(Kind::Refused
            .error(format!("the mean over whole voxels has no {what}; use --sub-voxels")));
    }
    let mut max_t2 = (phantom.tissue_idx.iter().zip(&phantom.m0))
        .filter(|(_, m)| **m > 0.0)
        .fold(0.0, |most: f64, (&i, _)| most.max(phantom.tissues[i].t2));
    for comp in &phantom.spectral_components {
        if comp.m0.iter().any(|&m| m > 0.0) {
            max_t2 = max_t2.max(comp.tissue.t2);
        }
    }
    let recorded = tapes.last().expect("at least one repetition");
    let gamma_ratio = settings.nucleus.relative_to_h1()?;
    voxel_points(recorded, pulses, phantom, max_t2, rounds, gamma_ratio)
}

/// Field of the susceptibilities, fixed to the head: one map while the head keeps its angle, or six
/// terms that give the field at any angle.
type SusceptibilityField = (Option<Vec<f64>>, Option<crate::dipole::RotatingDipoleBasis>);

fn susceptibility_field(
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    motion: Option<&MotionModel>,
) -> Result<SusceptibilityField, Error> {
    let ImagePhantom { chi_ppm, dims, fov_m, .. } = phantom;
    if chi_ppm.is_empty() {
        return Ok((None, None));
    }
    let (field_t, nucleus) = (settings.field_t, settings.nucleus);
    if motion.is_some_and(MotionModel::has_rotation) {
        let from_chi = crate::dipole::RotatingDipoleBasis::from_chi;
        Ok((None, Some(from_chi(chi_ppm, *dims, *fov_m, field_t, true, nucleus)?)))
    } else {
        let along_z = [0.0, 0.0, 1.0];
        let field_hz = crate::dipole::dipole_field_hz;
        Ok((Some(field_hz(chi_ppm, *dims, *fov_m, field_t, along_z, true, nucleus)?), None))
    }
}

use crate::{ImagePhantom, ImageSettings, MAX_ACTIVE_SPINS, MAX_KSPACE_COMPLEX};
use std::f64::consts::TAU;
use vlab_hardware::motion::MotionModel;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::Sequence;

/// Part of the energy by which repeats of a k-space position may differ from their mean.
const MAX_REPEAT_SPREAD: f64 = 0.01;
/// Events in all repetitions together, when triggers make them differ.
const MAX_GATED_EVENTS: usize = 1 << 24;

pub(super) struct SimOutput {
    pub(super) mc_cells: Vec<crate::McCell>,
    pub(super) coils: usize,
    pub(super) active_voxels: usize,
    pub(super) active_spins: usize,
    /// Points in every voxel along the three axes.
    pub(super) voxel_points: [usize; 3],
    pub(super) k_per_m: Vec<[f64; 3]>,
    pub(super) times_s: Vec<f64>,
    /// Time over which B0 has turned the signal of each sample: zero at the centre of the
    /// excitation, reversed by every refocusing pulse.
    pub(super) phase_times_s: Vec<f64>,
    /// How the spins of each tissue decay by T2'.
    pub(super) spreads: Vec<spins::Spread>,
    pub(super) kspace: Vec<Vec<[f64; 2]>>,
    /// Dwell time of each sample.
    pub(super) dwell_s: Vec<f64>,
    /// See `CompiledSeq::stored_k_range`.
    pub(super) stored_k_range: Vec3,
    /// The readouts lie around the centre of k-space for the stimulated echo and on one side of it
    /// for the signal that starts at the last pulse.
    pub(super) centre_only_stimulated: bool,
    pub(super) static_dipole_hz: Option<Vec<f64>>,
    pub(super) warnings: Vec<String>,
}

/// Warn when gradient moments or slice-select pulses allow large phase variation across one
/// sub-voxel cell `voxel_size / sub_voxels`, which causes Riemann quadrature or multi-TR aliasing
/// error on uniform sub-voxel point grids.
fn phase_variation_warnings(
    tapes: &[CompiledSeq],
    pulses: &[CompiledPulse],
    phantom: &ImagePhantom,
    all_tissues: &[Tissue],
    sub_voxels: [usize; 3],
    rounds: usize,
    gamma_ratio: f64,
) -> Vec<String> {
    let voxel = phantom.voxel_size_m();
    let cell = [
        voxel[0] / sub_voxels[0] as f64,
        voxel[1] / sub_voxels[1] as f64,
        voxel[2] / sub_voxels[2] as f64,
    ];
    let max_t2 = all_tissues.iter().map(|t| t.t2).fold(0.0_f64, f64::max);
    let recorded = tapes.last().expect("at least one repetition");
    let eff_rounds = if tapes.len() > 1 {
        tapes.len()
    } else if recorded.cycle_s > 0.0 && max_t2 > 0.0 {
        rounds.min(((4.0 * max_t2 / recorded.cycle_s).ceil() as usize).max(1))
    } else {
        rounds.min(16)
    };

    let mut coh_m = [0.0_f64; 3];
    let mut cur_gap = [0.0_f64; 3];
    let mut cur_dt = 0.0_f64;
    let mut seen_rf = false;
    let mut max_coh_cycles = [0.0_f64; 3];
    let mut max_rf_cycles = [0.0_f64; 3];
    let mut max_k_cycles = [0.0_f64; 3];

    for p in pulses {
        if let Some(grad) = &p.grad_hz_per_m {
            let mut m = [0.0_f64; 3];
            for g in grad {
                for a in 0..3 {
                    m[a] += g[a] * p.rf.dt * gamma_ratio;
                }
            }
            for a in 0..3 {
                max_rf_cycles[a] = max_rf_cycles[a].max(m[a].abs() * cell[a]);
            }
        }
    }
    for k in &recorded.k_per_m {
        for a in 0..3 {
            max_k_cycles[a] = max_k_cycles[a].max(k[a].abs() * cell[a]);
        }
    }

    for r in 0..eff_rounds {
        let tape = &tapes[r.min(tapes.len() - 1)];
        for ev in &tape.events {
            match *ev {
                Event::Wait { dt, moment, .. } => {
                    cur_dt += dt;
                    for a in 0..3 {
                        cur_gap[a] += moment[a];
                    }
                }
                Event::Pulse { pulse_idx, halves: [before, after], .. } => {
                    for a in 0..3 {
                        cur_gap[a] += before[a];
                    }
                    let decay = if max_t2 > 0.0 { (-cur_dt / max_t2).exp() } else { 0.0 };
                    if seen_rf {
                        // A coherence pathway from the previous interval only survives into
                        // spin or stimulated echoes if transverse magnetization is still alive
                        // when this RF pulse arrives (`exp(-cur_dt / max_t2) > 1e-3`).
                        if decay > 1e-3 {
                            for a in 0..3 {
                                coh_m[a] = coh_m[a] * decay + cur_gap[a].abs();
                                max_coh_cycles[a] = max_coh_cycles[a].max(coh_m[a] * cell[a]);
                            }
                        } else {
                            coh_m = [0.0; 3];
                        }
                    } else {
                        seen_rf = true;
                    }
                    cur_gap = after;
                    cur_dt = pulses[pulse_idx].rf.duration();
                }
                Event::Sample { .. } => {
                    if seen_rf {
                        let decay = if max_t2 > 0.0 { (-cur_dt / max_t2).exp() } else { 0.0 };
                        for a in 0..3 {
                            let eff = coh_m[a] * decay;
                            max_coh_cycles[a] = max_coh_cycles[a].max(eff * cell[a]);
                        }
                    }
                }
            }
        }
    }

    let axis_name = ['x', 'y', 'z'];
    let mut warnings = Vec::new();
    // Exactly a quarter of a cycle is still allowed, whatever the rounding.
    for cycles in max_coh_cycles.iter_mut().chain(&mut max_rf_cycles).chain(&mut max_k_cycles) {
        *cycles *= 1.0 - 1e-9;
    }
    for a in 0..3 {
        if max_coh_cycles[a] > 0.25 {
            let need = (4.0 * max_coh_cycles[a] * sub_voxels[a] as f64).ceil() as usize;
            warnings.push(format!(
                "intravoxel coherence phase along {} reaches {:.2} cycles/cell (> 0.25); uniform sub-voxel grid ({}) may alias across TRs (consider >= {} sub-voxels)",
                axis_name[a], max_coh_cycles[a], sub_voxels[a], need
            ));
        }
        if max_rf_cycles[a] > 0.25 {
            let need = (4.0 * max_rf_cycles[a] * sub_voxels[a] as f64).ceil() as usize;
            warnings.push(format!(
                "RF gradient phase along {} reaches {:.2} cycles/cell (> 0.25); slice profile across voxel cell may be under-resolved (consider >= {} sub-voxels)",
                axis_name[a], max_rf_cycles[a], need
            ));
        }
        let k_limit = if sub_voxels[a] > 1 { 0.25 } else { 0.501 };
        if max_k_cycles[a] > k_limit {
            let need = (4.0 * max_k_cycles[a] * sub_voxels[a] as f64).ceil() as usize;
            warnings.push(format!(
                "readout k-space phase along {} reaches {:.2} cycles/cell (> {:.2}); sub-voxel grid ({}) may under-resolve intravoxel dephasing (consider >= {} sub-voxels)",
                axis_name[a], max_k_cycles[a], k_limit, sub_voxels[a], need
            ));
        }
    }
    warnings
}

/// The laboratory frame knows no bound pool; refuse two-pool MT with `lab_frame`.
/// Time-varying gradients and B0 eddy currents during RF are supported directly via
/// per-sample varying-offset lab-frame and Generalized Bloch propagators.
fn refuse_uncovered_pulses(
    settings: &ImageSettings,
    _pulses: &[CompiledPulse],
    use_two_pool: bool,
) -> Result<(), Error> {
    if settings.lab_frame && use_two_pool {
        return Err(Kind::Refused
            .error("the laboratory frame has no pool of bound protons; choose one pool as well"));
    }
    Ok(())
}

/// Voxels that a simulator of its own handles, which plays the plain sequence in every repetition.
/// What that simulator does not know may not go missing in silence.
fn refuse_for_other_voxels(
    kind: &str,
    seq: &Sequence,
    settings: &ImageSettings,
    moves: bool,
) -> Result<(), Error> {
    let once = settings.dummies > 0 && seq.block_labels.iter().any(|l| l.once != 0);
    let missing = [
        (moves, "motion"),
        (settings.b0_drift.is_some(), "drift of B0"),
        (settings.nonlinear.is_some(), "nonlinear gradient fields"),
        (settings.concomitant.is_some(), "concomitant fields"),
        (settings.rf_grad_delay_s != 0.0, "delay between RF and gradients"),
        (settings.rf_compression_ut.is_some(), "compression by the RF amplifier"),
        (is_gated(seq, settings), "triggers"),
        (settings.lab_frame, "laboratory frame"),
        (once, "blocks for one repetition only (ONCE) next to dummies"),
    ];
    match missing.iter().find(|(asked, _)| *asked) {
        Some((_, what)) => Err(Kind::Refused.error(format!("{kind} voxels have no {what}"))),
        None => Ok(()),
    }
}

/// A single slice that moves along z has no neighbours to enter or leave it.
fn through_plane_warning(
    phantom: &ImagePhantom,
    motion: Option<&MotionModel>,
    total_t: f64,
) -> Option<String> {
    let mot = motion.filter(|_| phantom.dims[2] == 1)?;
    let sample_pts = [
        phantom.voxel_center_m(0, 0, 0),
        phantom.voxel_center_m(phantom.dims[0] - 1, phantom.dims[1] - 1, 0),
        [0.0; 3],
    ];
    let mut max_dz = 0.0_f64;
    for &p0 in &sample_pts {
        for k in 0..=8 {
            let t = total_t * k as f64 / 8.0;
            max_dz = max_dz.max((mot.position(p0, t)[2] - p0[2]).abs());
        }
    }
    (max_dz > 1e-6).then(|| {
        format!(
            "single-slice phantom (dims[2] == 1) with through-plane z-motion ({:.2} mm): \
             no neighbouring slices exist to enter or leave the slice; use a 3D phantom for \
             through-plane inflow/slice-shift realism",
            max_dz * 1e3
        )
    })
}

/// Optional Apple Silicon Metal GPU path (`--features metal`):
/// - Simple 1-pool static acquisitions use the compact `image_sim_1pool` fast path.
/// - Extended physics (2-pool MT, pTx RF_SHIMS, diffusion tensors, chi_ppm, affine motion,
///   concomitant fields, static nonlinear fields, B0 drift, triggered dummies, long RF steps)
///   dispatch to `image_sim_ext`.
/// - Compartment models take the CPU: their exchange needs exact matrix exponentials.
fn run_with_metal(
    ctx: &CpuSimCtx<'_>,
    motion: Option<&MotionModel>,
    track_diffusion: bool,
) -> Result<Vec<[f64; 2]>, Error> {
    let &CpuSimCtx {
        seq,
        tapes,
        pulses,
        spins,
        all_tissues,
        phantom,
        settings,
        use_two_pool,
        rounds,
        gamma_ratio,
        static_dipole_hz,
        rotating_dipole,
        ..
    } = ctx;
    let nonlinear = settings.nonlinear.as_ref();
    let concomitant = settings.concomitant;
    let b0_drift = settings.b0_drift.as_ref();
    let min_t1 = all_tissues.iter().map(|t| t.t1).fold(f64::INFINITY, f64::min);
    let min_t2 = all_tissues.iter().map(|t| t.t2).fold(f64::INFINITY, f64::min);
    let has_ptx_channels = pulses.iter().any(|p| p.ptx_channels.is_some());
    let has_dynamic_nl = nonlinear.is_some_and(|nl| !nl.dynamic_b0.is_empty());
    let has_non_affine_motion = motion.is_some_and(|m| !m.is_affine());
    let ext_obstacle = [
        (has_dynamic_nl, "dynamic nonlinear B0 waveforms"),
        (has_non_affine_motion, "non-affine wave-field motion"),
        (b0_drift.is_some_and(varies_by_slice), "drift of B0 with a phase for each slice"),
        (settings.lab_frame, "ultra-low-field lab-frame Bloch"),
        (
            settings.lineshape == vlab_primitives::mt::Lineshape::GeneralizedBloch,
            "Generalized Bloch Volterra MT",
        ),
        (motion.is_some() && nonlinear.is_some(), "combined motion and nonlinear gradient fields"),
    ];
    if let Some((_, what)) = ext_obstacle.iter().find(|(hit, _)| *hit) {
        return Err(
            Kind::Refused.error(format!("the Metal image solver has no {what}; omit --metal"))
        );
    }
    if !phantom.compartment_models.is_empty() {
        return run_image_cpu(ctx);
    }
    let needs_ext = use_two_pool
        || has_ptx_channels
        || (!phantom.tx_maps.is_empty() && seq.parallel_transmit)
        || track_diffusion
        || !phantom.chi_ppm.is_empty()
        || motion.is_some()
        || nonlinear.is_some()
        || concomitant.is_some()
        || b0_drift.is_some()
        || tapes.len() > 1
        || pulses
            .iter()
            .any(|p| p.rf.dt > 2e-4 || p.rf.dt > 0.01 * min_t1 || p.rf.dt > 0.01 * min_t2);
    if !needs_ext {
        let recorded = tapes.last().expect("at least one repetition");
        return run_image_gpu(recorded, pulses, spins, all_tissues, phantom, rounds, gamma_ratio);
    }
    run_image_ext_gpu(&ExtGpuCtx {
        seq,
        tapes,
        pulses,
        spins,
        all_tissues,
        phantom,
        settings,
        use_two_pool,
        rounds,
        gamma_ratio,
        static_dipole_hz,
        rotating_dipole,
        motion,
        nonlinear,
        concomitant,
        b0_drift,
    })
}

/// Conservation bound: `|y_c(k)| <= sum_spin weight * |S_c(voxel)|` (for `|M_xy| <= 1`), with
/// `extra` the weight of the voxels that have a simulator of their own.
fn check_signal_bound(
    flat: &[[f64; 2]],
    coils: usize,
    spins: &[Spin],
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    extra: f64,
) -> Result<(), Error> {
    let mut coil_bounds = vec![0.0_f64; coils];
    if phantom.coil_maps.is_empty() {
        coil_bounds[0] = spins.iter().map(|s| s.weight).sum::<f64>() + extra;
    } else {
        // What moves may come where the coil is at its most sensitive.
        let total: f64 = spins.iter().map(|s| s.weight).sum::<f64>() + extra;
        for (bound, cmap) in coil_bounds.iter_mut().zip(&phantom.coil_maps) {
            let size = |i: usize| cmap[i][0].hypot(cmap[i][1]);
            let max_c = (0..cmap.len()).map(size).fold(0.0, f64::max);
            *bound = if settings.motion.is_some() {
                total * max_c
            } else {
                spins.iter().map(|sp| sp.weight * size(sp.voxel_idx)).sum::<f64>() + extra * max_c
            };
        }
    }
    for row in flat.chunks_exact(coils) {
        for (c, &v) in row.iter().enumerate() {
            let amp = v[0].hypot(v[1]);
            if amp > coil_bounds[c] * (1.0 + 1e-3) + 1e-9 {
                return Err(Kind::Unsettled.error(format!(
                    "receiver signal ({amp:.4e}) exceeds physical magnetization bound ({:.4e}) on coil {c}",
                    coil_bounds[c]
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn run_simulation(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    noise: Option<&crate::noise::Factor>,
    mc: &vlab_microstructure::McSettings,
) -> Result<SimOutput, Error> {
    let gamma_ratio = settings.nucleus.relative_to_h1()?;
    let rounds = settings.dummies.saturating_add(1);
    // The GPU plays the samples as they are.
    let track_diffusion = tracks_diffusion(phantom);
    let (mut tapes, pulses) =
        compile_repetitions(seq, settings, track_diffusion, settings.use_metal, false)?;
    let recorded = tapes.last().expect("at least one repetition");
    let points = spin_points(&tapes, &pulses, phantom, settings, is_gated(seq, settings))?;
    let (spins, all_tissues, active_voxels, spreads) =
        build_spins(phantom, &points, settings.seed)?;
    let n_samples = recorded.times_s.len();
    let coils = phantom.coil_maps.len().max(1);
    if n_samples.saturating_mul(coils) > MAX_KSPACE_COMPLEX {
        return Err(Kind::Refused.error("k-space samples * coils exceeds memory limit"));
    }
    let use_two_pool = all_tissues.iter().any(|t| two_pools(t, settings));
    refuse_uncovered_pulses(settings, &pulses, use_two_pool)?;
    let bounded = all_tissues.iter().all(|t| {
        let stored = if use_two_pool { t.pools.k_water_to_bound() } else { 0.0 };
        bloch::stays_in_sphere(1.0 / t.t1, 1.0 / t.t2, stored)
    });
    let mut warnings = recorded.compile_warnings.clone();
    if !settings.whole_voxels {
        warnings.extend(phase_variation_warnings(
            &tapes,
            &pulses,
            phantom,
            &all_tissues,
            settings.sub_voxels,
            rounds,
            gamma_ratio,
        ));
    }
    if !bounded {
        warnings.push(
            "phantom contains tissue whose T2 is too long for its T1 and exchange with bound protons (2/T2 < 1/T1 + k); unit-sphere bound relaxed"
                .into(),
        );
    }

    let resolved_mre_motion = if let Some(mre) = &settings.mre {
        Some(crate::resolve_mre_motion(mre, phantom, settings.motion.as_ref())?)
    } else {
        None
    };
    let motion =
        resolved_mre_motion.as_ref().or(settings.motion.as_ref()).filter(|m| !m.is_static());
    warnings.extend(through_plane_warning(phantom, motion, recorded.cycle_s * rounds as f64));

    let (static_dipole_hz, rotating_dipole) = susceptibility_field(phantom, settings, motion)?;

    let ctx = CpuSimCtx {
        seq,
        tapes: &tapes,
        pulses: &pulses,
        spins: &spins,
        all_tissues: &all_tissues,
        phantom,
        settings,
        use_two_pool,
        rounds,
        gamma_ratio,
        enforce_unit_sphere: bounded,
        static_dipole_hz: static_dipole_hz.as_deref(),
        rotating_dipole: rotating_dipole.as_ref(),
    };
    let mut flat = if spins.is_empty() {
        vec![[0.0_f64; 2]; n_samples * coils]
    } else if settings.use_metal {
        run_with_metal(&ctx, motion, track_diffusion)?
    } else {
        run_image_cpu(&ctx)?
    };

    let mut extra = OtherVoxels::default();
    if phantom.has_mc_voxels() {
        refuse_for_other_voxels("Monte Carlo", seq, settings, motion.is_some())?;
        extra.add_monte_carlo(&ctx, mc, &mut flat, &mut warnings)?;
    }
    if !phantom.mrs_systems.is_empty() {
        refuse_for_other_voxels("J-coupled MRS", seq, settings, motion.is_some())?;
        extra.add_coupled_spins(&ctx, &mut flat)?;
    }
    if !flat.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("nonfinite receiver signal"));
    }
    if bounded {
        check_signal_bound(&flat, coils, &spins, phantom, settings, extra.weight)?;
    }

    if settings.recon != super::ReconMethod::None {
        let apart = super::recon::spread_of_repeats(&recorded.k_per_m, &flat, phantom);
        if apart > MAX_REPEAT_SPREAD {
            warnings.push(format!(
                "readouts at the same position of k-space differ by {:.0}% of their energy and are \
                 averaged into one image; several contrasts, echoes or slices need a file each",
                100.0 * apart
            ));
        }
    }

    add_noise(flat.chunks_exact_mut(coils).zip(&recorded.dwell_s), settings, noise);

    let kspace: Vec<Vec<[f64; 2]>> = flat.chunks_exact(coils).map(|row| row.to_vec()).collect();
    let CompiledSeq {
        mut k_per_m,
        times_s,
        dwell_s,
        mut phase_times_s,
        mut stimulated,
        stored_k_range,
        ..
    } = tapes.pop().expect("at least one repetition");
    if !settings.measured_trajectory
        && let Some(nominal) = seq.with_nominal_gradients()
    {
        let opts = CompileOpts {
            use_concomitant: false,
            gamma_ratio,
            trigger_period_s: settings.trigger_period_s,
            track_diffusion: false,
            label_filter: settings.label_filter,
            turn: Turn { first: rounds == 1, last: true },
            mark_block_ends: false,
        };
        let tape = compile_sequence(&nominal, opts, 0.0, &mut PulseBook::default())?;
        (k_per_m, stimulated) = (tape.k_per_m, tape.stimulated);
    }
    let echo: Option<Vec<Encoding>> = stimulated.into_iter().collect();
    let mut centre_only_stimulated = false;
    if settings.stimulated_echo {
        let echo = echo.ok_or_else(|| {
            Kind::Refused.error(
                "no stimulated echo in every readout: that takes three pulses without a readout \
                 between the first two or between the last two",
            )
        })?;
        k_per_m = echo.iter().map(|e| [e[0], e[1], e[2]]).collect();
        phase_times_s = echo.iter().map(|e| e[3]).collect();
    } else if let Some(echo) = echo {
        centre_only_stimulated = (0..3).any(|a| {
            let extent = 1.0 / phantom.fov_m[a];
            one_sided(k_per_m.iter().map(|k| k[a]), extent).is_some_and(|v| v > 0.9)
                && one_sided(echo.iter().map(|e| e[a]), extent).is_some_and(|v| v < 0.5)
        });
    }
    Ok(SimOutput {
        mc_cells: extra.mc_cells,
        coils,
        active_voxels,
        active_spins: spins.len().saturating_add(extra.spins),
        voxel_points: points.map(|p| p.len()),
        k_per_m,
        times_s,
        phase_times_s,
        spreads,
        kspace,
        dwell_s,
        stored_k_range,
        centre_only_stimulated,
        static_dipole_hz,
        warnings,
    })
}

/// Add complex Gaussian thermal noise and noise that grows with the signal (Triantafyllou et al.
/// 2005: `sigma = lambda * |S|`) to samples with their dwell times. The same seed gives the same
/// noise.
pub(super) fn add_noise<'a>(
    samples: impl Iterator<Item = (&'a mut [[f64; 2]], &'a f64)>,
    settings: &ImageSettings,
    noise: Option<&crate::noise::Factor>,
) {
    let has_thermal =
        settings.noise_sigma > 0.0 || settings.noise_density > 0.0 || settings.noise_cov.is_some();
    let has_physio = settings.physio_noise_lambda > 0.0;
    if has_thermal || has_physio {
        let mut s = settings.noise_seed.unwrap_or(settings.seed) ^ 0xD1B5_4A32_D192_ED03;
        let mut next_u = || -> f64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = z ^ (z >> 31);
            ((u >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
        };
        let mut draw = Vec::new();
        for (row, &dwell) in samples {
            draw.resize(row.len(), [0.0; 2]);
            if has_thermal {
                let sigma = if settings.noise_cov.is_some() {
                    std::f64::consts::FRAC_1_SQRT_2
                } else if settings.noise_density > 0.0 {
                    settings.noise_density / dwell.sqrt()
                } else {
                    settings.noise_sigma
                };
                for v in &mut draw {
                    let r = sigma * (-2.0 * next_u().ln()).sqrt();
                    let (si, co) = (TAU * next_u()).sin_cos();
                    *v = [r * co, r * si];
                }
                if let Some(factor) = noise {
                    factor.colour(&mut draw);
                }
                for (v, n) in row.iter_mut().zip(&draw) {
                    v[0] += n[0];
                    v[1] += n[1];
                }
            }
            if has_physio {
                let lam = settings.physio_noise_lambda;
                for v in row.iter_mut() {
                    let sig_mag = v[0].hypot(v[1]);
                    if sig_mag > 0.0 {
                        let sp = lam * sig_mag;
                        let r = sp * (-2.0 * next_u().ln()).sqrt();
                        let (si, co) = (TAU * next_u()).sin_cos();
                        v[0] += r * co;
                        v[1] += r * si;
                    }
                }
            }
        }
    }
}

/// How far the middle of the measured range lies from the centre of k-space, in units of half that
/// range: 0 is symmetric, 1 starts at the centre. `None` for an axis with less than `least`.
fn one_sided(k: impl Iterator<Item = f64>, least: f64) -> Option<f64> {
    let (low, high) = k.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
    (high - low > least).then(|| (low + high).abs() / (high - low))
}
