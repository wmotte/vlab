//! General multi-spin-1/2 quantum density-matrix MRS simulator (Liouville-von Neumann).
//!
//! Simulates coherent evolution under arbitrary strong and weak scalar J-couplings, chemical
//! shifts, hard pulses, frequency-selective shaped RF pulses (e.g. MEGA-PRESS editing), and
//! Pulseq `.seq` blocks for up to `MAX_SPINS = 7` coupled spins (Hilbert dimension `<= 128`).
//!
//! Performance design:
//! - Free-evolution Hamiltonian `H0` is diagonalised ONCE via cyclic Jacobi Hermitian `eigh`
//!   block-by-block in Zeeman `M_z` sectors.
//! - Arbitrary delays and full FID acquisition run in `H0`'s eigenbasis in `O(T * N_acq)`
//!   over active transitions only.
//! - Shaped RF pulses use merged Strang splitting `exp(-i pi H0 dt) * kron_k R_k(rf_j) * ...`
//!   via an `O(N * D^2)` Kronecker butterfly with zero matrix exponentials per RF sample.
//! - With `t2_s` every coherence between states of different `M_z` decays with `exp(-t / T2)`,
//!   from the first step up to the last sample. That commutes with `H0`, so delays stay exact.
//! - With `t1_s` in the spin system the populations recover during delays, not during pulses.
//!   With `tr_s` and `t1_s` in the settings the sequence starts from its steady state.

#![forbid(unsafe_code)]

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{C64, dot3};
use vlab_pulseq::seq::Sequence;

mod advanced;
pub mod fitting;
mod kspace;
pub mod liouville;
mod presets;
mod pulseq;
mod quadrupolar;
mod quantum;
mod spectrum;

pub use advanced::{
    MAX_LARGE_SPINS, MrsiPhantom, MrsiResult, TwoDimKind, TwoDimMrsResult, simulate_2d_mrs,
    simulate_large_system, simulate_mrsi,
};
pub use fitting::{BasisMetabolite, FitConfig, FitResult, FittedMetabolite, fit_spectrum};
pub use kspace::{MrsVoxelQuery, simulate_sequence_kspace};
pub use liouville::{
    CcrCoupling, ExchangeLink, LiouvilleConfig, LiouvilleResult, MAX_LIOUVILLE_SPINS, NoeCoupling,
    RedfieldModel, simulate_liouville, simulate_liouville_voxel,
};
pub use presets::{preset, preset_t2_s};
pub use quadrupolar::{
    GeneralQuadrupolarSystem, QuadrupolarReadout, QuadrupolarRedfield, QuadrupolarResult,
    QuadrupolarStep, QuadrupolarSystem, quadrupolar_steps_from_sequence, simulate_quadrupolar,
    simulate_quadrupolar_general, simulate_quadrupolar_voxel,
};

use quantum::{
    SectorEigen, apply_global_single_spin_unitary, jacobi_symmetric_eigh, single_spin_rot,
};
use spectrum::compute_spectrum;

pub const MAX_SPINS: usize = 7;
const MAX_ACQ_SAMPLES: usize = 65_536;
const MAX_RF_SAMPLES: usize = 32_768;
/// Largest rotation in one step of the splitting inside a held RF sample, in turns.
const MAX_RF_TURN: f64 = 0.016;
/// Largest spread between the spins of one system in the steady state for `tr_s`.
const MAX_STEADY_SPREAD: f64 = 0.01;
const MAX_RF_STEPS: f64 = 262_144.0;

/// Scalar J-coupling between two spins `i < j` in Hz.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JCoupling {
    pub i: usize,
    pub j: usize,
    pub hz: f64,
}

/// Multi-spin-1/2 metabolite or custom spin system definition.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpinSystem {
    pub name: String,
    /// Chemical shifts of each spin in ppm.
    pub shifts_ppm: Vec<f64>,
    /// Isotropic scalar couplings `J_ij` in Hz.
    #[serde(default)]
    pub couplings: Vec<JCoupling>,
    /// Relative concentration / stoichiometric multiplier (default 1.0).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Transverse relaxation time `T2` in seconds; `None` switches relaxation off.
    #[serde(default)]
    pub t2_s: Option<f64>,
    /// Optional longitudinal relaxation time `T1` in seconds for in-sequence thermal recovery
    /// during `Delay` steps (`None` switches in-sequence `T1` relaxation off).
    #[serde(default)]
    pub t1_s: Option<f64>,
}

fn default_one() -> f64 {
    1.0
}

/// One evolution step in an MRS sequence.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum MrsStep {
    /// Free evolution under `H0` for `duration_s` seconds.
    Delay { duration_s: f64 },
    /// Ideal instantaneous non-selective rotation of all spins. As everywhere in `vlab`, 90 degrees
    /// with phase 0 takes z to +y; the phases of all pulses together only set that of the signal.
    HardPulse { angle_deg: f64, phase_deg: f64 },
    /// Finite-duration shaped RF pulse (arbitrary frequency-selective waveform).
    ShapedPulse {
        /// Sample duration in seconds; the envelope is constant during a sample.
        dt_s: f64,
        /// Complex RF envelope `[(bx_hz, by_hz), ...]` in Hz (`gamma B1 / (2 pi)`).
        b1_hz: Vec<[f64; 2]>,
        /// Carrier frequency offset in ppm relative to `center_ppm` (0 = at `center_ppm`).
        #[serde(default)]
        offset_ppm: f64,
    },
    /// Ideal Gaussian frequency-selective editing pulse (convenience builder for MEGA-PRESS).
    GaussianPulse {
        duration_s: f64,
        angle_deg: f64,
        phase_deg: f64,
        /// Carrier position on the chemical-shift axis in ppm (absolute, unlike `ShapedPulse`).
        offset_ppm: f64,
        #[serde(default = "default_gauss_samples")]
        samples: usize,
    },
    /// Shaped RF pulse under a constant gradient. A resonance is selected where the gradient makes
    /// up for its distance to the carrier, so every resonance has a place of its own. Needs a
    /// [`Voxel`]. The gradient also turns the spins during the pulse; a `Gradient` step takes that
    /// back after an excitation, and equal crushers do after a refocusing pulse.
    SlicePulse {
        /// Sample duration in seconds; the envelope is constant during a sample.
        dt_s: f64,
        /// Complex RF envelope in Hz, as in `ShapedPulse`.
        b1_hz: Vec<[f64; 2]>,
        /// Carrier frequency offset in ppm relative to `center_ppm` (0 = at `center_ppm`).
        #[serde(default)]
        offset_ppm: f64,
        /// Gradient along x, y and z in Hz per metre (`gamma G / (2 pi)`).
        gradient_hz_per_m: [f64; 3],
    },
    /// Gradient pulse without RF and without duration, as its area in cycles per metre. Needs a
    /// [`Voxel`].
    Gradient { cycles_per_m: [f64; 3] },
    /// Spatially uniform B0/eddy-current phase shift (cycles about z) applied to all spins.
    PhaseShift { cycles: f64 },
    /// Ideal gradient pulses that leave one coherence order: +1 or -1 for single-quantum
    /// coherence, 0 for a spoiler. The FID reads order -1, and a 180-degree pulse turns the sign.
    CoherenceFilter { order: i32 },
}

fn default_gauss_samples() -> usize {
    64
}

/// Built-in MRS sequence specification.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum MrsSequence {
    /// Simple 90-degree pulse-acquire FID.
    PulseAcquire,
    /// Point-Resolved Spectroscopy (`90 - TE1/2 - 180 - TE/2 - 180 - TE2/2 - Acq`).
    Press { te1_s: f64, te2_s: f64 },
    /// Hahn spin echo (`90 - TE/2 - 180 - TE/2 - Acq`).
    SpinEcho { te_s: f64 },
    /// MEGA-PRESS J-difference editing with two Gaussian 180-deg editing pulses at `edit_ppm`.
    /// Crushers keep only what an editing pulse leaves transverse.
    MegaPress {
        te_s: f64,
        edit_ppm: f64,
        #[serde(default = "default_edit_dur")]
        edit_dur_s: f64,
        #[serde(default = "default_gauss_samples")]
        edit_samples: usize,
    },
    /// Arbitrary list of `MrsStep`s.
    Custom { steps: Vec<MrsStep> },
}

fn default_edit_dur() -> f64 {
    0.014
}

/// Acquisition and scanner settings for an MRS simulation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MrsSettings {
    /// Main magnetic field B0 in tesla (default 7.0 T).
    pub field_t: f64,
    /// Spectrometer centre frequency in ppm (default 4.7 ppm water).
    pub center_ppm: f64,
    /// Number of complex FID samples (default 1024).
    pub samples: usize,
    /// Spectral bandwidth in Hz (default 4000.0 Hz).
    pub bandwidth_hz: f64,
    /// Additional Lorentzian line-broadening (FWHM in Hz) applied to FID (default 0.0).
    pub line_broadening_hz: f64,
    /// Relative B1+ transmit scale applied to all RF pulses (default `1.0`; e.g. `0.7` at 7T
    /// temporal-lobe B1+ drop).
    #[serde(default = "default_one")]
    pub b1_scale: f64,
    /// Optional repetition time `TR` in seconds for finite-TR T1 steady-state weighting.
    #[serde(default)]
    pub tr_s: Option<f64>,
    /// Optional metabolite longitudinal relaxation time `T1` in seconds (paired with `tr_s`).
    #[serde(default)]
    pub t1_s: Option<f64>,
}

impl Default for MrsSettings {
    fn default() -> Self {
        Self {
            field_t: 7.0,
            center_ppm: 4.7,
            samples: 1024,
            bandwidth_hz: 4000.0,
            line_broadening_hz: 0.0,
            b1_scale: 1.0,
            tr_s: None,
            t1_s: None,
        }
    }
}

/// The block of places that a sequence with `SlicePulse` steps runs over, on a grid of cell centres.
/// Its signal is the mean over the block: a resonance selected in half of it counts for half.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Voxel {
    /// Size along x, y and z in metres. Take it wider than the selected region.
    pub size_m: [f64; 3],
    /// Number of cells along each axis; 1 for an axis without a gradient.
    pub points: [usize; 3],
    /// Middle of the block in metres (default the isocentre).
    #[serde(default)]
    pub centre_m: [f64; 3],
}

/// Most places in a [`Voxel`].
const MAX_PLACES: usize = 1 << 20;
/// Largest difference between the FIDs of every other place that goes without a warning.
const MAX_GRID_DIFFERENCE: f64 = 0.02;

impl Voxel {
    fn places(&self) -> Result<Vec<[f64; 3]>, Error> {
        let number = self.points.iter().try_fold(1usize, |n, &p| n.checked_mul(p));
        if !number.is_some_and(|n| (1..=MAX_PLACES).contains(&n)) {
            return Err(Kind::Usage.error(format!("an MRS voxel has 1 to {MAX_PLACES} places")));
        }
        if !self.size_m.iter().all(|v| v.is_finite() && *v > 0.0)
            || !self.centre_m.iter().all(|v| v.is_finite())
        {
            return Err(Kind::Usage.error("an MRS voxel needs positive sizes and a finite centre"));
        }
        let along = |axis: usize, i: usize| {
            let share = (i as f64 + 0.5) / self.points[axis] as f64 - 0.5;
            self.centre_m[axis] + share * self.size_m[axis]
        };
        let [nx, ny, nz] = self.points;
        let every =
            (0..nz).flat_map(|z| (0..ny).flat_map(move |y| (0..nx).map(move |x| [x, y, z])));
        Ok(every.map(|c| [0, 1, 2].map(|axis| along(axis, c[axis]))).collect())
    }

    /// Two halves of the grid, like the fields of a chessboard.
    fn colour(&self, place: usize) -> usize {
        let [nx, ny, _] = self.points;
        (place % nx + place / nx % ny + place / (nx * ny)) % 2
    }
}

/// Result of a quantum density-matrix MRS simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrsResult {
    pub metabolite: String,
    pub field_t: f64,
    pub center_ppm: f64,
    pub dwell_s: f64,
    /// Applied `T2` in seconds; absent when relaxation is off.
    pub t2_s: Option<f64>,
    /// Complex time-domain FID `[(re, im), ...]`; the first sample lies at the end of the steps.
    pub fid: Vec<[f64; 2]>,
    /// Complex frequency-domain spectrum (FFT-shifted, matching `freq_hz` & `ppm`).
    pub spectrum: Vec<[f64; 2]>,
    /// Frequency axis in Hz (ascending).
    pub freq_hz: Vec<f64>,
    /// Chemical-shift axis in ppm (`center_ppm + freq_hz / (gamma * B0 * 1e-6)`).
    pub ppm: Vec<f64>,
    /// Complex echo/initial FID point `fid[0]`.
    pub echo_signal: [f64; 2],
    /// Number of active coherent spectral lines (`|weight| > 1e-12`).
    pub active_transitions: usize,
    /// Per `SlicePulse` how far each spin is selected from the place of the carrier, in metres along
    /// the gradient.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selection_shift_m: Vec<Vec<f64>>,
    /// Largest difference between the FIDs of the two halves of the grid, as a part of the first
    /// sample. An upper estimate of the error of the grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_difference: Option<f64>,
    /// Runtime spectral aliasing or FID truncation warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl MrsResult {
    /// Compute the spectrum and `echo_signal` again after a change of the FID.
    pub fn refresh(&mut self) {
        (self.spectrum, self.freq_hz) = compute_spectrum(&self.fid, 1.0 / self.dwell_s);
        self.echo_signal = self.fid.first().copied().unwrap_or([0.0, 0.0]);
    }
}

/// The part of a Pulseq file up to its first ADC: the steps up to the first sample, and the readout.
#[derive(Clone, Debug)]
pub struct SequenceReadout {
    pub steps: Vec<MrsStep>,
    pub samples: usize,
    pub dwell_s: f64,
    /// ADC receiver frequency offset in Hz (the FID is multiplied by `exp(-i (rx_phase + 2 pi rx_freq t + pm))`).
    pub rx_freq_hz: f64,
    /// ADC receiver constant phase offset in radians.
    pub rx_phase_rad: f64,
    /// Optional per-sample Pulseq 1.5 ADC phase modulation in radians.
    pub rx_phase_mod: Option<Vec<f64>>,
}

impl SequenceReadout {
    /// Apply the Pulseq ADC receiver (`phase`, `freq`, and optional `phase_mod`) to a simulated FID
    /// in place: `exp(-i phase)` on `Mx + i My`.
    pub fn demodulate_fid(&self, fid: &mut [[f64; 2]]) {
        if self.rx_freq_hz == 0.0 && self.rx_phase_rad == 0.0 && self.rx_phase_mod.is_none() {
            return;
        }
        let phase_mod = self.rx_phase_mod.as_deref();
        pulseq::demodulate(fid, self.dwell_s, self.rx_freq_hz, self.rx_phase_rad, phase_mod);
    }

    /// Apply receiver demodulation to an [`MrsResult`] and refresh its spectrum and `echo_signal`.
    pub fn apply_to_result(&self, res: &mut MrsResult) {
        if self.rx_freq_hz == 0.0 && self.rx_phase_rad == 0.0 && self.rx_phase_mod.is_none() {
            return;
        }
        self.demodulate_fid(&mut res.fid);
        res.refresh();
    }

    /// Apply receiver demodulation to a [`LiouvilleResult`] and refresh its spectrum and `echo_signal`.
    pub fn apply_to_liouville(&self, res: &mut LiouvilleResult) {
        if self.rx_freq_hz == 0.0 && self.rx_phase_rad == 0.0 && self.rx_phase_mod.is_none() {
            return;
        }
        self.demodulate_fid(&mut res.fid);
        let (spec, freq_hz) = compute_spectrum(&res.fid, 1.0 / res.dwell_s);
        res.spectrum = spec;
        res.freq_hz = freq_hz;
        res.echo_signal = res.fid.first().copied().unwrap_or([0.0, 0.0]);
    }
}

/// Convert a Pulseq `.seq` file into MRS steps up to its first ADC, supporting hardware `b0_offsets`,
/// ADC frequency/phase/`phase_mod`, carrier-frame CW block pulses, non-1H nuclei, and pTx `RF_SHIMS`.
///
/// When `localized` is false, non-zero gradients are refused (use `localized = true` with a [`Voxel`]).
/// Optional `tx_b1_at_voxel` provides complex per-channel transmit sensitivities `[re, im]` at the
/// voxel for `RF_SHIMS` pTx files.
pub fn steps_from_sequence_with_tx(
    seq: &Sequence,
    localized: bool,
    tx_b1_at_voxel: Option<&[[f64; 2]]>,
) -> Result<SequenceReadout, Error> {
    let gamma_hz_t = seq.nucleus.gamma_hz_per_t()?;
    let gamma_ratio = seq.nucleus.relative_to_h1()?;
    if seq.parallel_transmit && seq.rf_shims.is_empty() {
        return Err(Kind::Refused.error(
            "dynamic per-channel pTx waveforms are not supported in mrs; use Pulseq 1.5.1 RF_SHIMS",
        ));
    }
    let mut steps = Vec::new();
    for (index, block) in seq.blocks.iter().enumerate() {
        let number = index + 1;
        if !localized
            && block
                .gradients
                .iter()
                .flatten()
                .any(|&g| seq.gradients[g].iter().any(|p| p.1 != 0.0))
        {
            return Err(Kind::Refused.error(format!(
                "block {number}: gradients are not supported in mrs, because the spins have no position"
            )));
        }
        let b0_wave = seq.b0_offset(index);
        let adc_pair = block.adc.map(|aid| (aid, &seq.adc[aid]));
        let end_t = match adc_pair {
            Some((_, a)) => a.delay + 0.5 * a.dwell,
            None => block.duration,
        };
        let mut from = 0.0_f64;
        if let Some(rf_idx) = block.rf {
            let ev = &seq.rf[rf_idx];
            if ev.delay > 0.0 {
                if localized {
                    let m_pre = vlab_pulseq::echo::moments(seq, block, 0.0, ev.delay)
                        .map(|v| v * gamma_ratio);
                    if m_pre != [0.0; 3] {
                        steps.push(MrsStep::Gradient { cycles_per_m: m_pre });
                    }
                }
                if let Some(w) = b0_wave {
                    let cyc =
                        vlab_hardware::girf::b0_integral_cycles(w, 0.0, ev.delay) * gamma_ratio;
                    if cyc.abs() > 1e-15 {
                        steps.push(MrsStep::PhaseShift { cycles: cyc });
                    }
                }
                steps.push(MrsStep::Delay { duration_s: ev.delay });
            }
            let rf_dur = ev.rf.duration();
            from = ev.delay + rf_dur;
            if adc_pair.is_some_and(|(_, a)| from > a.delay + 1e-9) {
                return Err(Kind::Refused
                    .error(format!("block {number}: the ADC opens before the end of the pulse")));
            }
            // Compute optional pTx RF_SHIMS complex multiplier `(tx_re, tx_im)`.
            let (tx_re, tx_im) = if let Some(Some(weights)) = seq.rf_shims.get(index) {
                if let Some(maps) = tx_b1_at_voxel
                    && maps.len() != weights.len()
                {
                    return Err(Kind::Usage.error(format!(
                        "block {number}: RF_SHIMS has {} channels, tx_b1_at_voxel has {}",
                        weights.len(),
                        maps.len()
                    )));
                }
                pulseq::shim_sum(weights, tx_b1_at_voxel.map(|m| m.iter().copied()))
            } else {
                (1.0, 0.0)
            };

            let (mut dt_s, b1_hz) = pulseq::rf_waveform(ev, gamma_hz_t);
            // Without places a gradient is refused above, so the pulse stays whole.
            let (split, parts) =
                pulseq::rf_parts(seq, block, ev, None, (dt_s, b1_hz.len()), gamma_ratio);
            let mut b1_hz = pulseq::split_samples(b1_hz, split);
            dt_s /= split as f64;
            for [bx, by] in &mut b1_hz {
                (*bx, *by) = (*bx * tx_re - *by * tx_im, *bx * tx_im + *by * tx_re);
            }

            // Fold hardware B0 eddy-current offsets active during RF via exact rotating-frame phase.
            let b0_rf_cycles = if let Some(w) = b0_wave {
                let mut acc_cyc = 0.0;
                for (k, slot) in b1_hz.iter_mut().enumerate() {
                    let t0 = ev.delay + k as f64 * dt_s;
                    let t1 = t0 + dt_s;
                    let half = vlab_hardware::girf::b0_integral_cycles(w, t0, 0.5 * (t0 + t1))
                        * gamma_ratio;
                    let (s, c) = (-TAU * (acc_cyc + half)).sin_cos();
                    let (bx, by) = (slot[0], slot[1]);
                    *slot = [bx * c - by * s, bx * s + by * c];
                    acc_cyc += vlab_hardware::girf::b0_integral_cycles(w, t0, t1) * gamma_ratio;
                }
                acc_cyc
            } else {
                0.0
            };

            for part in &parts {
                let b1_hz = b1_hz[part.samples.clone()].to_vec();
                steps.push(if part.gradient_hz_per_m != [0.0; 3] && localized {
                    MrsStep::SlicePulse {
                        dt_s,
                        b1_hz,
                        offset_ppm: 0.0,
                        gradient_hz_per_m: part.gradient_hz_per_m,
                    }
                } else {
                    MrsStep::ShapedPulse { dt_s, b1_hz, offset_ppm: 0.0 }
                });
            }
            if b0_rf_cycles.abs() > 1e-15 {
                steps.push(MrsStep::PhaseShift { cycles: b0_rf_cycles });
            }
        }
        if end_t > from {
            if localized {
                let m_post =
                    vlab_pulseq::echo::moments(seq, block, from, end_t).map(|v| v * gamma_ratio);
                if m_post != [0.0; 3] {
                    steps.push(MrsStep::Gradient { cycles_per_m: m_post });
                }
            }
            if let Some(w) = b0_wave {
                let cyc = vlab_hardware::girf::b0_integral_cycles(w, from, end_t) * gamma_ratio;
                if cyc.abs() > 1e-15 {
                    steps.push(MrsStep::PhaseShift { cycles: cyc });
                }
            }
            steps.push(MrsStep::Delay { duration_s: end_t - from });
        }
        if let Some((aid, a)) = adc_pair {
            return Ok(SequenceReadout {
                steps,
                samples: a.samples,
                dwell_s: a.dwell,
                rx_freq_hz: a.freq,
                rx_phase_rad: a.phase,
                rx_phase_mod: seq.adc_phase_mod(aid).map(|s| s.to_vec()),
            });
        }
    }
    Err(Kind::Refused.error("the sequence has no ADC, so mrs has nothing to read out"))
}

/// Convert a Pulseq `.seq` file into steps up to the first sample of its first ADC, which lies
/// half a dwell time after the ADC opens. Supports hardware `b0_offsets`, ADC frequency/phase/
/// `phase_mod`, carrier-frame CW blocks, `RF_SHIMS` pTx, and arbitrary nuclei. Non-zero gradients
/// are refused (use [`steps_from_sequence_localized`] with a [`Voxel`]).
pub fn steps_from_sequence(seq: &Sequence) -> Result<SequenceReadout, Error> {
    steps_from_sequence_with_tx(seq, false, None)
}

/// Converts a Pulseq `.seq` file — including 3D slice-selection and crusher/phase-encoding
/// gradients, hardware `b0_offsets`, ADC frequency/phase/`phase_mod`, carrier-frame CW blocks,
/// `RF_SHIMS` pTx, and arbitrary nuclei — into localized [`MrsStep`]s for 3D voxel MRS via
/// [`simulate_voxel`] or [`simulate_liouville_voxel`].
pub fn steps_from_sequence_localized(seq: &Sequence) -> Result<SequenceReadout, Error> {
    steps_from_sequence_with_tx(seq, true, None)
}

/// Simulate a multi-spin quantum density-matrix MRS experiment at one place, without gradients.
pub fn simulate(
    system: &SpinSystem,
    sequence: &MrsSequence,
    settings: MrsSettings,
) -> Result<MrsResult, Error> {
    run(system, sequence, settings, None)
}

/// The mean signal over a voxel, for a sequence with slice-selective pulses.
pub fn simulate_voxel(
    system: &SpinSystem,
    sequence: &MrsSequence,
    settings: MrsSettings,
    voxel: &Voxel,
) -> Result<MrsResult, Error> {
    run(system, sequence, settings, Some(voxel))
}

enum PrepStep {
    Delay { u_delay: Vec<Vec<C64>>, decay: f64, e1: f64 },
    CoherenceFilter { order: i32 },
    HardPulse { u1: [[C64; 2]; 2] },
    ShapedOrSlice { dt_s: f64, b1_hz: Vec<[f64; 2]>, offset_ppm: f64, grad: Option<[f64; 3]> },
    GaussianPulse { dt_s: f64, b1_hz: Vec<[f64; 2]>, substeps: usize, df_hz: f64 },
    Gradient { cycles_per_m: [f64; 3] },
    PhaseShift { cycles: f64 },
}

struct MrsRunCtx<'a> {
    system: &'a SpinSystem,
    settings: MrsSettings,
    freqs_hz: &'a [f64],
    hz_per_ppm: f64,
    r1: f64,
    r2: f64,
    sec: &'a SectorEigen<'a>,
}

fn prepare_mrs_steps(steps: &[MrsStep], ctx: &MrsRunCtx<'_>) -> Result<Vec<PrepStep>, Error> {
    let system = ctx.system;
    let settings = &ctx.settings;
    let freqs_hz = ctx.freqs_hz;
    let hz_per_ppm = ctx.hz_per_ppm;
    let sec = ctx.sec;
    let (r1, r2) = (ctx.r1, ctx.r2);
    let n = system.shifts_ppm.len();
    let mut prep_steps = Vec::with_capacity(steps.len());
    for step in steps {
        match step {
            MrsStep::Delay { duration_s } => {
                if !duration_s.is_finite() || *duration_s < 0.0 {
                    return Err(Kind::Usage.error("delay duration_s must be finite and >= 0"));
                }
                if *duration_s > 0.0 {
                    prep_steps.push(PrepStep::Delay {
                        u_delay: sec.build_propagator(*duration_s),
                        decay: (-r2 * duration_s).exp(),
                        e1: (-r1 * duration_s).exp(),
                    });
                }
            }
            MrsStep::CoherenceFilter { order } => {
                if order.unsigned_abs() as usize > n {
                    return Err(Kind::Usage
                        .error(format!("coherence order {order} does not exist for {n} spins")));
                }
                prep_steps.push(PrepStep::CoherenceFilter { order: *order });
            }
            MrsStep::HardPulse { angle_deg, phase_deg } => {
                if !angle_deg.is_finite() || !phase_deg.is_finite() {
                    return Err(Kind::Usage.error("hard pulse angles must be finite"));
                }
                prep_steps.push(PrepStep::HardPulse {
                    u1: single_spin_rot(
                        (angle_deg * settings.b1_scale).to_radians(),
                        phase_deg.to_radians(),
                    ),
                });
            }
            MrsStep::ShapedPulse { dt_s, b1_hz, offset_ppm } => {
                if !dt_s.is_finite()
                    || *dt_s <= 0.0
                    || !offset_ppm.is_finite()
                    || b1_hz.is_empty()
                    || b1_hz.len() > MAX_RF_SAMPLES
                    || !b1_hz.iter().all(|b| b[0].is_finite() && b[1].is_finite())
                {
                    return Err(Kind::Usage.error("invalid shaped RF pulse"));
                }
                let scaled: Vec<[f64; 2]> = b1_hz
                    .iter()
                    .map(|b| [b[0] * settings.b1_scale, b[1] * settings.b1_scale])
                    .collect();
                prep_steps.push(PrepStep::ShapedOrSlice {
                    dt_s: *dt_s,
                    b1_hz: scaled,
                    offset_ppm: *offset_ppm,
                    grad: None,
                });
            }
            MrsStep::SlicePulse { dt_s, b1_hz, offset_ppm, gradient_hz_per_m } => {
                if !dt_s.is_finite()
                    || *dt_s <= 0.0
                    || !offset_ppm.is_finite()
                    || b1_hz.is_empty()
                    || b1_hz.len() > MAX_RF_SAMPLES
                    || !b1_hz.iter().all(|b| b[0].is_finite() && b[1].is_finite())
                    || !gradient_hz_per_m.iter().all(|v| v.is_finite())
                {
                    return Err(Kind::Usage.error("invalid slice RF pulse"));
                }
                let scaled: Vec<[f64; 2]> = b1_hz
                    .iter()
                    .map(|b| [b[0] * settings.b1_scale, b[1] * settings.b1_scale])
                    .collect();
                prep_steps.push(PrepStep::ShapedOrSlice {
                    dt_s: *dt_s,
                    b1_hz: scaled,
                    offset_ppm: *offset_ppm,
                    grad: Some(*gradient_hz_per_m),
                });
            }
            MrsStep::Gradient { cycles_per_m } => {
                if !cycles_per_m.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error("an MRS gradient must be finite"));
                }
                prep_steps.push(PrepStep::Gradient { cycles_per_m: *cycles_per_m });
            }
            MrsStep::PhaseShift { cycles } => {
                if !cycles.is_finite() {
                    return Err(Kind::Usage.error("an MRS PhaseShift must be finite"));
                }
                if *cycles != 0.0 {
                    prep_steps.push(PrepStep::PhaseShift { cycles: *cycles });
                }
            }
            MrsStep::GaussianPulse { duration_s, angle_deg, phase_deg, offset_ppm, samples } => {
                if !duration_s.is_finite()
                    || *duration_s <= 0.0
                    || !angle_deg.is_finite()
                    || !phase_deg.is_finite()
                    || !offset_ppm.is_finite()
                    || *samples < 4
                    || *samples > MAX_RF_SAMPLES
                {
                    return Err(Kind::Usage.error("invalid Gaussian RF pulse parameters"));
                }
                let dt_s = duration_s / *samples as f64;
                let sigma = duration_s / 6.0;
                let mut env = vec![0.0_f64; *samples];
                let mut area = 0.0;
                for (k, slot) in env.iter_mut().enumerate() {
                    let t = (k as f64 + 0.5) * dt_s - 0.5 * duration_s;
                    let w = (-0.5 * (t / sigma).powi(2)).exp();
                    *slot = w;
                    area += w * dt_s;
                }
                let scale = (angle_deg * settings.b1_scale / 360.0) / area;
                let (sp, cp) = phase_deg.to_radians().sin_cos();
                let b1_hz: Vec<[f64; 2]> =
                    env.into_iter().map(|w| [w * scale * cp, w * scale * sp]).collect();
                let df_hz = (offset_ppm - settings.center_ppm) * hz_per_ppm;
                let fastest = freqs_hz
                    .iter()
                    .map(|f| f.abs().max((f - df_hz).abs()))
                    .chain(std::iter::once(df_hz.abs()))
                    .chain(b1_hz.iter().map(|b| b[0].hypot(b[1])))
                    .chain(system.couplings.iter().map(|c| c.hz.abs()))
                    .fold(0.0, f64::max);
                let substeps = (fastest * dt_s / MAX_RF_TURN).ceil().max(1.0);
                if substeps * b1_hz.len() as f64 > MAX_RF_STEPS {
                    return Err(Kind::Usage
                        .error("Gaussian RF pulse is too long for its bandwidth and amplitude"));
                }
                prep_steps.push(PrepStep::GaussianPulse {
                    dt_s,
                    b1_hz,
                    substeps: substeps as usize,
                    df_hz,
                });
            }
        }
    }
    Ok(prep_steps)
}

fn evolve_mrs_place(
    place: [f64; 3],
    prep_steps: &[PrepStep],
    ctx: &MrsRunCtx<'_>,
    start: &[C64],
    rho: &mut [C64],
    tmp: &mut [C64],
) -> Result<(), Error> {
    let sec = ctx.sec;
    let freqs_hz = ctx.freqs_hz;
    let hz_per_ppm = ctx.hz_per_ppm;
    let couplings = &ctx.system.couplings;
    let n = sec.n;
    let d = sec.d;
    for step in prep_steps {
        match step {
            PrepStep::Delay { u_delay, decay, e1 } => {
                sec.conjugate(rho, u_delay, tmp);
                sec.relax(rho, *decay);
                if *e1 < 1.0 {
                    for idx in 0..d {
                        let p = idx * d + idx;
                        let eq = start[p].re;
                        rho[p] = C64::new(eq + (rho[p].re - eq) * *e1, rho[p].im * *e1);
                    }
                }
            }
            PrepStep::CoherenceFilter { order } => sec.filter(rho, *order),
            PrepStep::HardPulse { u1 } => apply_global_single_spin_unitary(rho, n, *u1),
            PrepStep::ShapedOrSlice { dt_s, b1_hz, offset_ppm, grad } => {
                let here = grad.map_or(0.0, |g| dot3(g, place));
                if !here.is_finite() {
                    return Err(Kind::Usage.error("the gradient of a slice pulse must be finite"));
                }
                let df_hz = offset_ppm * hz_per_ppm - here;
                let fastest = freqs_hz
                    .iter()
                    .map(|f| f.abs().max((f - df_hz).abs()))
                    .chain(std::iter::once(df_hz.abs()))
                    .chain(b1_hz.iter().map(|b| b[0].hypot(b[1])))
                    .chain(couplings.iter().map(|c| c.hz.abs()))
                    .fold(0.0, f64::max);
                let substeps = (fastest * dt_s / MAX_RF_TURN).ceil().max(1.0);
                if substeps * b1_hz.len() as f64 > MAX_RF_STEPS {
                    return Err(Kind::Usage
                        .error("shaped RF pulse is too long for its bandwidth and amplitude"));
                }
                sec.propagate_shaped_pulse(rho, *dt_s, b1_hz, substeps as usize, df_hz, tmp);
                sec.turn(rho, here * dt_s * b1_hz.len() as f64);
            }
            PrepStep::Gradient { cycles_per_m } => {
                let cycles = dot3(*cycles_per_m, place);
                if !cycles.is_finite() {
                    return Err(Kind::Usage.error("an MRS gradient must be finite"));
                }
                sec.turn(rho, cycles);
            }
            PrepStep::PhaseShift { cycles } => sec.turn(rho, *cycles),
            PrepStep::GaussianPulse { dt_s, b1_hz, substeps, df_hz } => {
                sec.propagate_shaped_pulse(rho, *dt_s, b1_hz, *substeps, *df_hz, tmp);
            }
        }
    }
    Ok(())
}

/// Longitudinal magnetisation before the first pulse in the steady state of repetition time `tr_s`,
/// relative to equilibrium, for spins that relax with `t1_s` of the settings. Every pulse scales
/// `Mz` by what it does to that component alone at the frequency of the spin, and the transverse
/// magnetisation is taken as spoiled before the next repetition. One if either time is absent.
fn steady_state_factor(ctx: &MrsRunCtx<'_>, steps: &[MrsStep]) -> Result<f64, Error> {
    let (tr, t1) = match (ctx.settings.tr_s, ctx.settings.t1_s) {
        (Some(tr), Some(t1)) => (tr, t1),
        (None, None) | (None, Some(_)) => return Ok(1.0),
        (Some(_), None) => {
            return Err(Kind::Usage.error("MRS tr_s needs t1_s for the steady state"));
        }
    };
    let mut factors = Vec::with_capacity(ctx.freqs_hz.len());
    for &freq in ctx.freqs_hz {
        // Mz after the steps is `slope * Mz before them + offset`.
        let (mut slope, mut offset, mut played) = (1.0, 0.0, 0.0);
        let recover = |slope: &mut f64, offset: &mut f64, time: f64| {
            let e1 = (-time / t1).exp();
            *slope *= e1;
            *offset = 1.0 + (*offset - 1.0) * e1;
        };
        for step in steps {
            let time = match step {
                MrsStep::Delay { duration_s } => {
                    recover(&mut slope, &mut offset, *duration_s);
                    played += duration_s;
                    continue;
                }
                MrsStep::CoherenceFilter { .. } | MrsStep::PhaseShift { .. } => continue,
                MrsStep::HardPulse { .. } => 0.0,
                MrsStep::ShapedPulse { dt_s, b1_hz, .. } => dt_s * b1_hz.len() as f64,
                MrsStep::GaussianPulse { duration_s, .. } => *duration_s,
                MrsStep::SlicePulse { .. } | MrsStep::Gradient { .. } => {
                    return Err(Kind::Refused.error(
                        "the steady state for tr_s and t1_s is not defined with slice-selective \
                         pulses or gradients, which leave another Mz at every place",
                    ));
                }
            };
            let turned = longitudinal_after(ctx, step, freq)?;
            recover(&mut slope, &mut offset, 0.5 * time);
            slope *= turned;
            offset *= turned;
            recover(&mut slope, &mut offset, 0.5 * time);
            played += time;
        }
        if played > tr {
            return Err(Kind::Usage.error(format!(
                "tr_s is {tr} s, shorter than the {played:.4} s from the first pulse to the readout"
            )));
        }
        recover(&mut slope, &mut offset, tr - played);
        factors.push(offset / (1.0 - slope));
    }
    let (low, high) =
        factors.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &f| (l.min(f), h.max(f)));
    if !low.is_finite() || !high.is_finite() || high - low > MAX_STEADY_SPREAD {
        return Err(Kind::Refused.error(format!(
            "the pulses leave the spins in different steady states ({low:.3} to {high:.3} of \
             equilibrium), so one factor for tr_s and t1_s does not describe them"
        )));
    }
    Ok(factors.iter().sum::<f64>() / factors.len() as f64)
}

/// `Mz` of one spin at `freq_hz` after a pulse, from `Mz = 1` without transverse magnetisation.
fn longitudinal_after(ctx: &MrsRunCtx<'_>, step: &MrsStep, freq_hz: f64) -> Result<f64, Error> {
    if let MrsStep::HardPulse { angle_deg, .. } = step {
        return Ok((angle_deg * ctx.settings.b1_scale).to_radians().cos());
    }
    let system = SpinSystem {
        name: String::new(),
        shifts_ppm: vec![0.0],
        couplings: Vec::new(),
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    let (states, evals, vecs) = diagonalize_h0_sectors(1, &[freq_hz], &[])?;
    let sec = SectorEigen { n: 1, d: 2, states: &states, evals: &evals, vecs: &vecs, r2: 0.0 };
    let one = MrsRunCtx {
        system: &system,
        settings: ctx.settings,
        freqs_hz: &[freq_hz],
        hz_per_ppm: ctx.hz_per_ppm,
        r1: 0.0,
        r2: 0.0,
        sec: &sec,
    };
    let prepared = prepare_mrs_steps(std::slice::from_ref(step), &one)?;
    let start = [C64::new(0.5, 0.0), C64::ZERO, C64::ZERO, C64::new(-0.5, 0.0)];
    let (mut rho, mut tmp) = (start, [C64::ZERO; 4]);
    evolve_mrs_place([0.0; 3], &prepared, &one, &start, &mut rho, &mut tmp)?;
    Ok(rho[0].re - rho[3].re)
}

fn verify_density_invariants(
    rho: &[C64],
    d: usize,
    init_frob: f64,
    steps: &[MrsStep],
) -> Result<(), Error> {
    let mut herm_err = 0.0_f64;
    let mut trace_re = 0.0_f64;
    let mut trace_im = 0.0_f64;
    let mut frob2 = 0.0_f64;
    for i in 0..d {
        let diag = rho[i * d + i];
        trace_re += diag.re;
        trace_im += diag.im;
        for j in i..d {
            let a = rho[i * d + j];
            let b = rho[j * d + i];
            if !(a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite()) {
                return Err(Kind::Unsettled.error("MRS density matrix became non-finite"));
            }
            let diff = (a.re - b.re).hypot(a.im + b.im);
            herm_err = herm_err.max(diff);
            frob2 += if i == j { a.norm_sq() } else { a.norm_sq() + b.norm_sq() };
        }
    }
    let frob = frob2.sqrt();
    let trace_abs = trace_re.hypot(trace_im);
    let scale_tol = 1e-9 * init_frob.max(1.0);
    let one_sided =
        steps.iter().any(|s| matches!(s, MrsStep::CoherenceFilter { order } if *order != 0));
    if (herm_err > scale_tol && !one_sided)
        || trace_abs > scale_tol
        || frob > init_frob * (1.0 + 1e-8) + 1e-12
    {
        return Err(Kind::Unsettled.error(format!(
            "MRS density-matrix invariant violated (herm_err={herm_err:.2e}, |Tr|={trace_abs:.2e}, ||rho||_F={frob:.6} vs init {init_frob:.6})"
        )));
    }
    Ok(())
}

fn synthesize_mrs_result(
    ctx: &MrsRunCtx<'_>,
    steps: &[MrsStep],
    voxel: Option<&Voxel>,
    places: &[[f64; 3]],
    sector_evals: &[Vec<f64>],
    rho: &[C64],
    halves: &[Vec<C64>; 2],
) -> Result<MrsResult, Error> {
    let system = ctx.system;
    let settings = ctx.settings;
    let freqs_hz = ctx.freqs_hz;
    let hz_per_ppm = ctx.hz_per_ppm;
    let r2 = ctx.r2;
    let sec = ctx.sec;
    let n = sec.n;
    let d = sec.d;
    let mut flat_evals = Vec::with_capacity(d);
    let mut sector_offsets = Vec::with_capacity(n + 1);
    for ev in sector_evals {
        sector_offsets.push(flat_evals.len());
        flat_evals.extend_from_slice(ev);
    }

    let mut f_plus = vec![C64::ZERO; d * d];
    for state in 0..d {
        for i in 0..n {
            if (state >> i) & 1 == 1 {
                let raised = state ^ (1 << i);
                f_plus[raised * d + state] = C64::ONE;
            }
        }
    }
    let mut tmp = vec![C64::ZERO; d * d];
    let rho_eig = sec.to_eigenbasis(rho, &sector_offsets, &mut tmp);
    let f_eig = sec.to_eigenbasis(&f_plus, &sector_offsets, &mut tmp);

    let norm_fac = system.scale / ((d as f64) * 0.25);
    let mut transitions: Vec<(f64, C64)> = Vec::new();
    for a in 0..d {
        for b in 0..d {
            let amp = f_eig[b * d + a].mul(rho_eig[a * d + b]).scale(norm_fac);
            if amp.norm_sq() > 1e-26 {
                transitions.push((flat_evals[b] - flat_evals[a], amp));
            }
        }
    }

    let dwell_s = 1.0 / settings.bandwidth_hz;
    let r2_total = r2 + PI * settings.line_broadening_hz;
    if !(dwell_s.is_finite() && dwell_s > 0.0 && r2_total.is_finite() && r2_total >= 0.0) {
        return Err(Kind::Usage.error("MRS bandwidth_hz or T2 relaxation overflows f64"));
    }
    let mut fid = vec![[0.0_f64; 2]; settings.samples];
    for &(freq, amp) in &transitions {
        let phase_step = TAU * freq * dwell_s;
        if !phase_step.is_finite() {
            return Err(Kind::Usage.error("MRS transition frequency * dwell_s overflows f64"));
        }
        let step_fac = C64::from_angle(phase_step).scale((-r2_total * dwell_s).exp());
        let mut cur = amp;
        for slot in &mut fid {
            slot[0] += cur.re;
            slot[1] += cur.im;
            cur = cur.mul(step_fac);
        }
    }

    let (spectrum, freq_hz) = compute_spectrum(&fid, settings.bandwidth_hz);
    let ppm: Vec<f64> = freq_hz.iter().map(|&f| settings.center_ppm + f / hz_per_ppm).collect();
    let echo_signal = fid.first().copied().unwrap_or([0.0, 0.0]);

    let mut warnings = Vec::new();
    let counts = places.iter().enumerate().fold([0usize; 2], |mut counts, (i, _)| {
        counts[voxel.map_or(0, |v| v.colour(i))] += 1;
        counts
    });
    let grid_difference = (counts[0] > 0 && counts[1] > 0).then(|| {
        let mut first = [C64::ZERO; 2];
        for ((sum, half), count) in first.iter_mut().zip(halves).zip(counts) {
            for (r, f) in half.iter().enumerate().map(|(i, r)| (r, f_plus[i % d * d + i / d])) {
                *sum = sum.add(f.mul(*r).scale(norm_fac / count as f64));
            }
        }
        first[0].sub(first[1]).norm() / echo_signal[0].hypot(echo_signal[1]).max(1e-12)
    });
    if let Some(gap) = grid_difference.filter(|&gap| gap > MAX_GRID_DIFFERENCE) {
        warnings.push(format!(
            "the two halves of the voxel grid differ by {:.1}% of the first sample; use more points",
            100.0 * gap
        ));
    }
    let selection_shift_m = steps
        .iter()
        .filter_map(|step| match step {
            MrsStep::SlicePulse { offset_ppm, gradient_hz_per_m: g, .. } if *g != [0.0; 3] => {
                let strength = dot3(*g, *g).sqrt();
                let away = |f: &f64| (offset_ppm * hz_per_ppm - f) / strength;
                Some(freqs_hz.iter().map(away).collect())
            }
            _ => None,
        })
        .collect();
    let nyquist = 0.5 * settings.bandwidth_hz;
    let mut n_aliased = 0usize;
    let mut max_alias_hz = 0.0_f64;
    for &(freq, _) in &transitions {
        if freq.abs() > nyquist {
            n_aliased += 1;
            max_alias_hz = max_alias_hz.max(freq.abs());
        }
    }
    if n_aliased > 0 {
        warnings.push(format!(
            "spectral aliasing: {n_aliased} active transitions exceed Nyquist +/-{nyquist:.1} Hz (max |f| = {max_alias_hz:.1} Hz); increase bandwidth_hz or adjust center_ppm"
        ));
    }
    let fid0 = echo_signal[0].hypot(echo_signal[1]);
    let fid_last = fid.last().map_or(0.0, |v| v[0].hypot(v[1]));
    if settings.samples >= 8 && fid0 > 1e-12 && fid_last / fid0 > 0.05 {
        warnings.push(format!(
            "FID truncation: final sample is {:.1}% of initial amplitude (> 5%), causing sinc ringing; increase samples, narrow bandwidth_hz, or add line_broadening_hz",
            100.0 * fid_last / fid0
        ));
    }

    Ok(MrsResult {
        metabolite: system.name.clone(),
        field_t: settings.field_t,
        center_ppm: settings.center_ppm,
        dwell_s,
        t2_s: system.t2_s,
        fid,
        spectrum,
        freq_hz,
        ppm,
        echo_signal,
        active_transitions: transitions.len(),
        selection_shift_m,
        grid_difference,
        warnings,
    })
}

fn run(
    system: &SpinSystem,
    sequence: &MrsSequence,
    settings: MrsSettings,
    voxel: Option<&Voxel>,
) -> Result<MrsResult, Error> {
    validate_system(system)?;
    validate_settings(&settings)?;
    if let Some(t1) = system.t1_s
        && (!t1.is_finite() || t1 <= 0.0)
    {
        return Err(Kind::Usage.error("MRS spin system t1_s must be finite and > 0"));
    }
    let steps = expand_sequence(sequence)?;
    let graded =
        steps.iter().any(|s| matches!(s, MrsStep::SlicePulse { .. } | MrsStep::Gradient { .. }));
    if graded && voxel.is_none() {
        return Err(Kind::Usage.error("MRS steps with a gradient need a voxel with places"));
    }
    let places = voxel.map_or(Ok(vec![[0.0; 3]]), Voxel::places)?;

    let n = system.shifts_ppm.len();
    let d = 1usize << n;
    let hz_per_ppm = GAMMA_HZ_PER_T * settings.field_t * 1e-6;
    if !(hz_per_ppm.is_finite() && hz_per_ppm > 0.0) {
        return Err(Kind::Usage.error("MRS field_t produces non-finite frequency scaling"));
    }
    let freqs_hz: Vec<f64> =
        system.shifts_ppm.iter().map(|&ppm| (ppm - settings.center_ppm) * hz_per_ppm).collect();
    if !freqs_hz.iter().all(|f| f.is_finite()) {
        return Err(Kind::Usage.error("MRS chemical shifts overflow finite Hz range"));
    }

    let (sector_states, sector_evals, sector_vecs) =
        diagonalize_h0_sectors(n, &freqs_hz, &system.couplings)?;
    let mut start = vec![C64::ZERO; d * d];
    let mut init_frob2 = 0.0_f64;
    for state in 0..d {
        let mut val = 0.0;
        for i in 0..n {
            val += if (state >> i) & 1 == 0 { 0.5 } else { -0.5 };
        }
        start[state * d + state] = C64::new(val, 0.0);
        init_frob2 += val * val;
    }
    let init_frob = init_frob2.sqrt();

    let r2 = system.t2_s.map_or(0.0, f64::recip);
    let r1 = system.t1_s.map_or(0.0, f64::recip);
    let sec =
        SectorEigen { n, d, states: &sector_states, evals: &sector_evals, vecs: &sector_vecs, r2 };
    let ctx = MrsRunCtx { system, settings, freqs_hz: &freqs_hz, hz_per_ppm, r1, r2, sec: &sec };
    let prep_steps = prepare_mrs_steps(&steps, &ctx)?;
    // The sequence starts from the steady state and recovers towards equilibrium.
    let steady = steady_state_factor(&ctx, &steps)?;
    let first: Vec<C64> = start.iter().map(|v| v.scale(steady)).collect();

    let mut halves = [vec![C64::ZERO; d * d], vec![C64::ZERO; d * d]];
    let task = places.len().div_ceil(64);
    let sums: Vec<_> = places
        .par_chunks(task)
        .enumerate()
        .map(|(chunk, places)| -> Result<_, Error> {
            let mut sums = [vec![C64::ZERO; d * d], vec![C64::ZERO; d * d]];
            let mut tmp = vec![C64::ZERO; d * d];
            let mut rho = start.clone();
            for (i, &place) in places.iter().enumerate() {
                rho.copy_from_slice(&first);
                evolve_mrs_place(place, &prep_steps, &ctx, &start, &mut rho, &mut tmp)?;
                let half = voxel.map_or(0, |v| v.colour(chunk * task + i));
                for (sum, &v) in sums[half].iter_mut().zip(&rho) {
                    *sum = sum.add(v);
                }
            }
            Ok(sums)
        })
        .collect::<Result<_, _>>()?;
    for part in &sums {
        for (half, part) in halves.iter_mut().zip(part) {
            for (sum, &v) in half.iter_mut().zip(part) {
                *sum = sum.add(v);
            }
        }
    }
    let share = 1.0 / places.len() as f64;
    let rho: Vec<C64> =
        halves[0].iter().zip(&halves[1]).map(|(a, &b)| a.add(b).scale(share)).collect();

    verify_density_invariants(&rho, d, init_frob, &steps)?;
    synthesize_mrs_result(&ctx, &steps, voxel, &places, &sector_evals, &rho, &halves)
}

fn validate_system(sys: &SpinSystem) -> Result<(), Error> {
    let n = sys.shifts_ppm.len();
    if n == 0 || n > MAX_SPINS {
        return Err(Kind::Usage.error(format!("spin count must be in 1..={MAX_SPINS}")));
    }
    if !sys.shifts_ppm.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("shifts_ppm must be finite"));
    }
    if !sys.scale.is_finite() || sys.scale <= 0.0 {
        return Err(Kind::Usage.error("scale must be finite and positive"));
    }
    if sys.t2_s.is_some_and(|t2| !t2.is_finite() || t2 <= 0.0) {
        return Err(Kind::Usage.error("t2_s must be finite and positive"));
    }
    let mut seen_pairs = std::collections::BTreeSet::new();
    for c in &sys.couplings {
        if c.i >= n || c.j >= n || c.i == c.j || !c.hz.is_finite() {
            return Err(Kind::Usage.error("invalid J-coupling spin indices or non-finite Hz"));
        }
        let pair = if c.i < c.j { (c.i, c.j) } else { (c.j, c.i) };
        if !seen_pairs.insert(pair) {
            return Err(Kind::Usage
                .error(format!("duplicate J-coupling between spins {} and {}", pair.0, pair.1)));
        }
    }
    Ok(())
}

type SectorDecomp = (Vec<Vec<usize>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Assemble and diagonalise `H0` block-by-block in Zeeman `M_z` sectors (popcount `0..=n`),
/// self-checking eigensolver residual and orthogonality.
fn diagonalize_h0_sectors(
    n: usize,
    freqs_hz: &[f64],
    couplings: &[JCoupling],
) -> Result<SectorDecomp, Error> {
    let d = 1usize << n;
    let mut sector_states: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut state_pos = vec![(0usize, 0usize); d];
    for (state, slot) in state_pos.iter_mut().enumerate() {
        let sec = state.count_ones() as usize;
        let local = sector_states[sec].len();
        sector_states[sec].push(state);
        *slot = (sec, local);
    }
    let mut sector_evals: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    let mut sector_vecs: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    for states in &sector_states {
        let m = states.len();
        let mut h_blk = vec![0.0_f64; m * m];
        for (a, &state) in states.iter().enumerate() {
            let mut diag = 0.0;
            for (i, &nu) in freqs_hz.iter().enumerate() {
                let mi = if (state >> i) & 1 == 0 { 0.5 } else { -0.5 };
                diag += nu * mi;
            }
            for c in couplings {
                let bi = (state >> c.i) & 1;
                let bj = (state >> c.j) & 1;
                let mi = if bi == 0 { 0.5 } else { -0.5 };
                let mj = if bj == 0 { 0.5 } else { -0.5 };
                diag += c.hz * mi * mj;
                if bi != bj {
                    let flipped = state ^ (1 << c.i) ^ (1 << c.j);
                    let (fsec, flocal) = state_pos[flipped];
                    debug_assert_eq!(fsec, state.count_ones() as usize);
                    h_blk[a * m + flocal] += 0.5 * c.hz;
                }
            }
            h_blk[a * m + a] += diag;
        }
        let (ev, vm) = jacobi_symmetric_eigh(&h_blk, m);
        if m > 1 {
            let h_scale = h_blk.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
            let mut max_eig_err = 0.0_f64;
            let mut max_orth_err = 0.0_f64;
            for k in 0..m {
                let lam = ev[k];
                if !lam.is_finite() {
                    return Err(Kind::Unsettled.error("MRS Hamiltonian eigenvalue is non-finite"));
                }
                for i in 0..m {
                    let mut hv = 0.0_f64;
                    for j in 0..m {
                        hv += h_blk[i * m + j] * vm[j * m + k];
                    }
                    let err = (hv - lam * vm[i * m + k]).abs() / h_scale;
                    if !err.is_finite() {
                        return Err(Kind::Unsettled.error("MRS eigen-residual is non-finite"));
                    }
                    max_eig_err = max_eig_err.max(err);
                }
                for l in k..m {
                    let mut dot = 0.0_f64;
                    for i in 0..m {
                        dot += vm[i * m + k] * vm[i * m + l];
                    }
                    let target = if k == l { 1.0 } else { 0.0 };
                    max_orth_err = max_orth_err.max((dot - target).abs());
                }
            }
            if max_eig_err > 1e-9 || max_orth_err > 1e-9 {
                return Err(Kind::Unsettled.error(format!(
                    "MRS Jacobi eigensolver failed self-check (eig_err={max_eig_err:.2e}, orth_err={max_orth_err:.2e})"
                )));
            }
        }
        sector_evals.push(ev);
        sector_vecs.push(vm);
    }
    Ok((sector_states, sector_evals, sector_vecs))
}

fn validate_settings(s: &MrsSettings) -> Result<(), Error> {
    if !s.field_t.is_finite()
        || s.field_t <= 0.0
        || !s.center_ppm.is_finite()
        || !s.bandwidth_hz.is_finite()
        || s.bandwidth_hz <= 0.0
        || !s.line_broadening_hz.is_finite()
        || s.line_broadening_hz < 0.0
        || !s.b1_scale.is_finite()
        || s.b1_scale < 0.0
        || s.tr_s.is_some_and(|v| !v.is_finite() || v <= 0.0)
        || s.t1_s.is_some_and(|v| !v.is_finite() || v <= 0.0)
        || s.samples == 0
        || s.samples > MAX_ACQ_SAMPLES
    {
        return Err(Kind::Usage.error("invalid MRS settings"));
    }
    Ok(())
}

fn expand_sequence(seq: &MrsSequence) -> Result<Vec<MrsStep>, Error> {
    match seq {
        MrsSequence::PulseAcquire => {
            Ok(vec![MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 }])
        }
        MrsSequence::SpinEcho { te_s } => {
            if !te_s.is_finite() || *te_s < 0.0 {
                return Err(Kind::Usage.error("spin echo te_s must be finite and >= 0"));
            }
            Ok(vec![
                MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
                MrsStep::Delay { duration_s: 0.5 * te_s },
                MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
                MrsStep::Delay { duration_s: 0.5 * te_s },
            ])
        }
        MrsSequence::Press { te1_s, te2_s } => {
            if !te1_s.is_finite() || !te2_s.is_finite() || *te1_s < 0.0 || *te2_s < 0.0 {
                return Err(Kind::Usage.error("PRESS te1_s and te2_s must be finite and >= 0"));
            }
            Ok(vec![
                MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
                MrsStep::Delay { duration_s: 0.5 * te1_s },
                MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
                MrsStep::Delay { duration_s: 0.5 * (te1_s + te2_s) },
                MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
                MrsStep::Delay { duration_s: 0.5 * te2_s },
            ])
        }
        MrsSequence::MegaPress { te_s, edit_ppm, edit_dur_s, edit_samples } => {
            if !te_s.is_finite()
                || !edit_ppm.is_finite()
                || !edit_dur_s.is_finite()
                || *edit_dur_s <= 0.0
                || *te_s < 2.0 * edit_dur_s
            {
                return Err(Kind::Usage.error("MEGA-PRESS requires te_s >= 2 * edit_dur_s"));
            }
            let half_te = 0.5 * te_s;
            let q = 0.25 * te_s;
            let d_pre = (q - 0.5 * edit_dur_s).max(0.0);
            let d_mid = (half_te - edit_dur_s).max(0.0);
            // Order +1 up to the 180-degree pulse and -1 after it. That pulse is ideal, so -1 is all
            // it leaves, and the FID reads nothing else after the second editing pulse.
            Ok(vec![
                MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
                MrsStep::Delay { duration_s: d_pre },
                MrsStep::CoherenceFilter { order: 1 },
                MrsStep::GaussianPulse {
                    duration_s: *edit_dur_s,
                    angle_deg: 180.0,
                    phase_deg: 0.0,
                    offset_ppm: *edit_ppm,
                    samples: *edit_samples,
                },
                MrsStep::CoherenceFilter { order: 1 },
                MrsStep::Delay { duration_s: (half_te - d_pre - edit_dur_s).max(0.0) },
                MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
                MrsStep::Delay { duration_s: d_mid * 0.5 },
                MrsStep::GaussianPulse {
                    duration_s: *edit_dur_s,
                    angle_deg: 180.0,
                    phase_deg: 0.0,
                    offset_ppm: *edit_ppm,
                    samples: *edit_samples,
                },
                MrsStep::Delay { duration_s: (half_te - d_mid * 0.5 - edit_dur_s).max(0.0) },
            ])
        }
        MrsSequence::Custom { steps } => {
            if steps.len() > MAX_RF_SAMPLES {
                return Err(Kind::Usage
                    .error(format!("custom MRS sequence exceeds {MAX_RF_SAMPLES} steps")));
            }
            Ok(steps.clone())
        }
    }
}

#[cfg(test)]
mod pulseq_mrs_tests {
    use super::*;
    use std::collections::BTreeMap;
    use vlab_primitives::Nucleus;
    use vlab_primitives::pulse::Rf;
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse};

    #[test]
    fn pulseq_to_mrs_supports_b0_offset_cw_block_ptx_shim_p31_and_adc_phase_mod() {
        // 31P nucleus, 2-channel RF_SHIMS pTx, single-sample CW carrier-frame block pulse,
        // hardware b0_offset (+50 Hz for 5 ms = 0.25 cycles -> 90 deg rotation!), and ADC phase_mod!
        let gamma_p31 = Nucleus::P31.gamma_hz_per_t().unwrap();
        let dt_cw = 1e-3;
        // 2-channel shim weights [0.5, 0.5], tx_b1_at_voxel [(1,0), (1,0)] -> effective scale = 1.0
        // 90 deg nutation over 1 ms: b1 = 0.25 / (gamma_p31 * dt_cw)
        let b1_90 = 0.25 / (gamma_p31 * dt_cw);
        let seq = Sequence {
            version: (1, 5, 1),
            definitions: BTreeMap::new(),
            blocks: vec![
                Block { duration: dt_cw, rf: Some(0), gradients: [None; 3], adc: None },
                Block { duration: 5e-3, rf: None, gradients: [None; 3], adc: None },
                Block { duration: 64e-4, rf: None, gradients: [None; 3], adc: Some(0) },
            ],
            rf: vec![RfEvent {
                delay: 0.0,
                rf: Rf { dt: dt_cw, b1: vec![(0.0, -b1_90)] }, // 90 deg along -y -> +x
                center: Some(0.5 * dt_cw),
                freq: 0.0,
                use_: RfUse::Excitation,
            }],
            rf_numbers: vec![1],
            gradients: Vec::new(),
            adc: vec![Adc { samples: 64, dwell: 1e-4, delay: 0.0, freq: 0.0, phase: 0.0 }],
            adc_phase_mod: vec![Some(vec![std::f64::consts::FRAC_PI_2; 64])],
            signed: false,
            parallel_transmit: true,
            b0_offsets: vec![None, Some(vec![(0.0, 50.0), (5e-3, 50.0)]), None],
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: vec![Some(vec![[0.5, 0.0], [0.5, 0.0]]), None, None],
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: Nucleus::P31,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let ro = steps_from_sequence_with_tx(&seq, false, Some(&[[1.0, 0.0], [1.0, 0.0]])).unwrap();
        let expect_cyc = 0.25 * Nucleus::P31.relative_to_h1().unwrap();
        assert!(ro.steps.iter().any(
            |s| matches!(s, MrsStep::PhaseShift { cycles } if (*cycles - expect_cyc).abs() < 1e-10)
        ));

        let p31_singlet = SpinSystem {
            name: "pcr".into(),
            shifts_ppm: vec![0.0],
            couplings: vec![],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        };
        let settings = MrsSettings {
            field_t: 7.0,
            center_ppm: 0.0,
            samples: ro.samples,
            bandwidth_hz: 1.0 / ro.dwell_s,
            line_broadening_hz: 0.0,
            ..MrsSettings::default()
        };
        let mut res =
            simulate(&p31_singlet, &MrsSequence::Custom { steps: ro.steps.clone() }, settings)
                .unwrap();
        let before = res.echo_signal;
        assert!(before[0].hypot(before[1]) > 0.99, "full 90-deg pTx 31P excitation: {before:?}");
        ro.apply_to_result(&mut res);
        // A receiver at +pi/2 turns `Mx + i My` by -90 degrees.
        assert!((res.echo_signal[0] - before[1]).abs() < 1e-10);
        assert!((res.echo_signal[1] + before[0]).abs() < 1e-10);
    }
}

mod clinical;
pub use clinical::{
    MacromolecularPeak, add_macromolecular_baseline, apply_voigt_and_eddy_current,
    brain_mm_baseline_peaks, mega_press_difference, mega_press_two_refocus_sequence,
    mm30_coedited_system, semi_laser_adiabatic_sequence, semi_laser_sequence,
    t1_tr_steady_state_factor,
};
