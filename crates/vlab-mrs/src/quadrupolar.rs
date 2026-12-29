//! Quadrupolar spin `I = 3/2` density-matrix simulator (e.g. `23Na` sodium MRI/MRS).
//!
//! Simulates exact 4-level Hilbert-space evolution (`m = +3/2, +1/2, -1/2, -3/2`) under:
//! - Chemical shift / B0 offset `omega_0` (Hz),
//! - Residual first-order quadrupolar interaction `H_Q = (omega_Q / 6) * (3 I_z^2 - I(I+1))`,
//! - Arbitrary hard RF pulses `U(alpha, phi) = exp(-i alpha (cos phi I_x + sin phi I_y))`,
//! - Bi-exponential Redfield transverse relaxation (`T2_fast` for satellite transitions
//!   `+-3/2 <-> +-1/2`, `T2_slow` for central transition `+1/2 <-> -1/2`) and `T1` recovery,
//! - Coherence-order filtering (`order = +-1, +-3`) for Triple-Quantum Filtered (TQF) `23Na`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{C64, dot3};
use vlab_pulseq::seq::Sequence;

use crate::{Voxel, spectrum::compute_spectrum};

/// Spin `I = 3/2` quadrupolar nucleus parameters (defaults tuned for `23Na`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadrupolarSystem {
    /// Chemical shift / B0 offset in Hz.
    pub freq_hz: f64,
    /// Residual first-order quadrupolar splitting frequency `f_Q = omega_Q / (2 pi)` in Hz.
    /// Zero in isotropic fluid; non-zero in ordered tissue (cartilage, muscle, brain).
    pub quadrupolar_hz: f64,
    /// Fast transverse relaxation time `T2f` (s) governing the outer satellite transitions (`|m| = 3/2 <-> 1/2`).
    pub t2_fast_s: f64,
    /// Slow transverse relaxation time `T2s` (s) governing the central transition (`+1/2 <-> -1/2`).
    pub t2_slow_s: f64,
    /// Longitudinal relaxation time `T1` (s) (`None` = no longitudinal relaxation during sequence).
    #[serde(default)]
    pub t1_s: Option<f64>,
    /// Relative concentration multiplier (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f64,
}

fn default_one() -> f64 {
    1.0
}

impl QuadrupolarSystem {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.freq_hz.is_finite()
            || !self.quadrupolar_hz.is_finite()
            || !self.t2_fast_s.is_finite()
            || self.t2_fast_s <= 0.0
            || !self.t2_slow_s.is_finite()
            || self.t2_slow_s <= 0.0
            || !self.scale.is_finite()
            || self.scale < 0.0
        {
            return Err(Kind::Usage.error("invalid QuadrupolarSystem parameters"));
        }
        if let Some(t1) = self.t1_s
            && (!t1.is_finite() || t1 <= 0.0)
        {
            return Err(Kind::Usage.error("QuadrupolarSystem t1_s must be finite and > 0"));
        }
        Ok(())
    }
}

/// Evolution step for a quadrupolar spin sequence (e.g. TQF, shaped/slice-selective Pulseq RF,
/// and 3D crusher/localization gradients).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum QuadrupolarStep {
    HardPulse {
        angle_deg: f64,
        phase_deg: f64,
    },
    Delay {
        duration_s: f64,
    },
    /// Keep only density-matrix coherences of order `m_row - m_col == order` (e.g. `+3`, `-3`, `-1`).
    CoherenceFilter {
        order: i32,
    },
    /// Finite-duration shaped RF pulse `(Bx, By)` in Hz (`gamma * B1`) with carrier offset in Hz.
    ShapedPulse {
        dt_s: f64,
        b1_hz: Vec<[f64; 2]>,
        #[serde(default)]
        offset_hz: f64,
    },
    /// Finite-duration slice-selective RF pulse under a 3D gradient in Hz/m. Needs a [`Voxel`].
    SlicePulse {
        dt_s: f64,
        b1_hz: Vec<[f64; 2]>,
        #[serde(default)]
        offset_hz: f64,
        gradient_hz_per_m: [f64; 3],
    },
    /// Instantaneous gradient moment in cycles/m. Needs a [`Voxel`].
    Gradient {
        cycles_per_m: [f64; 3],
    },
    /// Spatially uniform B0/eddy-current phase shift in cycles.
    PhaseShift {
        cycles: f64,
    },
}

/// Pulseq readout converted to [`QuadrupolarStep`]s plus receiver demodulation settings.
#[derive(Clone, Debug)]
pub struct QuadrupolarReadout {
    pub steps: Vec<QuadrupolarStep>,
    pub samples: usize,
    pub bandwidth_hz: f64,
    pub rx_freq_hz: f64,
    pub rx_phase_rad: f64,
    pub rx_phase_mod: Option<Vec<f64>>,
}

impl QuadrupolarReadout {
    /// Apply ADC frequency, phase, and Pulseq 1.5 `phase_mod` demodulation to a [`QuadrupolarResult`].
    pub fn apply_to_result(&self, res: &mut QuadrupolarResult) {
        if self.rx_freq_hz == 0.0 && self.rx_phase_rad == 0.0 && self.rx_phase_mod.is_none() {
            return;
        }
        let phase_mod = self.rx_phase_mod.as_deref();
        crate::pulseq::demodulate(
            &mut res.fid,
            res.dwell_s,
            self.rx_freq_hz,
            self.rx_phase_rad,
            phase_mod,
        );
        let (spec, freq_hz) = compute_spectrum(&res.fid, 1.0 / res.dwell_s);
        res.spectrum = spec;
        res.freq_hz = freq_hz;
        res.echo_signal = res.fid.first().copied().unwrap_or([0.0, 0.0]);
    }
}

/// Convert any Pulseq `.seq` file into [`QuadrupolarStep`]s up to its first ADC (supporting
/// shaped/slice-selective RF, gradients, `b0_offsets`, `RF_SHIMS`, `adc_phase_mod`, and X-nuclei).
pub fn quadrupolar_steps_from_sequence(
    seq: &Sequence,
    localized: bool,
) -> Result<QuadrupolarReadout, Error> {
    let ro = crate::steps_from_sequence_with_tx(seq, localized, None)?;
    let mut qsteps = Vec::with_capacity(ro.steps.len());
    for st in ro.steps {
        match st {
            crate::MrsStep::Delay { duration_s } => {
                qsteps.push(QuadrupolarStep::Delay { duration_s })
            }
            crate::MrsStep::HardPulse { angle_deg, phase_deg } => {
                qsteps.push(QuadrupolarStep::HardPulse { angle_deg, phase_deg });
            }
            crate::MrsStep::CoherenceFilter { order } => {
                qsteps.push(QuadrupolarStep::CoherenceFilter { order });
            }
            crate::MrsStep::ShapedPulse { dt_s, b1_hz, .. } => {
                qsteps.push(QuadrupolarStep::ShapedPulse { dt_s, b1_hz, offset_hz: 0.0 });
            }
            crate::MrsStep::SlicePulse { dt_s, b1_hz, gradient_hz_per_m, .. } => {
                qsteps.push(QuadrupolarStep::SlicePulse {
                    dt_s,
                    b1_hz,
                    offset_hz: 0.0,
                    gradient_hz_per_m,
                });
            }
            crate::MrsStep::Gradient { cycles_per_m } => {
                qsteps.push(QuadrupolarStep::Gradient { cycles_per_m });
            }
            crate::MrsStep::PhaseShift { cycles } => {
                qsteps.push(QuadrupolarStep::PhaseShift { cycles });
            }
            crate::MrsStep::GaussianPulse { .. } => {
                return Err(Kind::Usage.error("unexpected GaussianPulse from Pulseq"));
            }
        }
    }
    Ok(QuadrupolarReadout {
        steps: qsteps,
        samples: ro.samples,
        bandwidth_hz: 1.0 / ro.dwell_s,
        rx_freq_hz: ro.rx_freq_hz,
        rx_phase_rad: ro.rx_phase_rad,
        rx_phase_mod: ro.rx_phase_mod,
    })
}

/// Output of a spin-3/2 quadrupolar MRS/TQF simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuadrupolarResult {
    pub dwell_s: f64,
    pub fid: Vec<[f64; 2]>,
    pub spectrum: Vec<[f64; 2]>,
    pub freq_hz: Vec<f64>,
    pub echo_signal: [f64; 2],
    /// Final 4x4 density matrix (real and imag parts, row-major).
    pub rho_final: Vec<[f64; 2]>,
}

const M_VALS: [f64; 4] = [1.5, 0.5, -0.5, -1.5];

/// Exact 4x4 matrix exponential `exp(-i * alpha * (cos(phi) Ix + sin(phi) Iy))` for spin 3/2
/// via Taylor scaling-and-squaring (guaranteed unitary to `< 1e-15`).
fn spin32_rf_unitary(angle_rad: f64, phase_rad: f64) -> [[C64; 4]; 4] {
    let s3 = 3.0_f64.sqrt();
    // I_+ has entries <3/2|I_+|1/2>=sqrt(3), <1/2|I_+|-1/2>=2, <-1/2|I_+|-3/2>=sqrt(3)
    // Ix = (I_+ + I_-)/2, Iy = (I_+ - I_-)/(2i)
    let (sp, cp) = phase_rad.sin_cos();
    let e_mp = C64::new(cp, -sp); // exp(-i phi)
    let e_pp = C64::new(cp, sp); // exp(+i phi)
    let mut g = [[C64::ZERO; 4]; 4];
    let elems = [(0, 1, 0.5 * s3), (1, 2, 1.0), (2, 3, 0.5 * s3)];
    // A = -i * angle * (cos phi Ix + sin phi Iy) = (-i * angle / 2) * (e^{-i phi} I_+ + e^{i phi} I_-)
    let fac = C64::new(0.0, -angle_rad);
    for (r, c, w) in elems {
        g[r][c] = fac.mul(e_mp).scale(w);
        g[c][r] = fac.mul(e_pp).scale(w);
    }
    // Scaling and squaring so ||A/2^s||_1 <= 0.25
    let norm = angle_rad.abs() * 2.0;
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    let inv = 1.0 / (1u64 << s) as f64;
    for row in &mut g {
        for x in row {
            *x = x.scale(inv);
        }
    }
    // 14-term Taylor series of exp(g)
    let mut res = identity4();
    let mut term = identity4();
    for k in 1..=14 {
        term = matmul4(&term, &g);
        let ik = 1.0 / k as f64;
        for r in 0..4 {
            for c in 0..4 {
                term[r][c] = term[r][c].scale(ik);
                res[r][c] = res[r][c].add(term[r][c]);
            }
        }
    }
    for _ in 0..s {
        res = matmul4(&res, &res);
    }
    res
}

fn identity4() -> [[C64; 4]; 4] {
    let mut m = [[C64::ZERO; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = C64::ONE;
    }
    m
}

fn matmul4(a: &[[C64; 4]; 4], b: &[[C64; 4]; 4]) -> [[C64; 4]; 4] {
    let mut out = [[C64::ZERO; 4]; 4];
    for r in 0..4 {
        for k in 0..4 {
            let ark = a[r][k];
            if ark.re == 0.0 && ark.im == 0.0 {
                continue;
            }
            for c in 0..4 {
                out[r][c] = out[r][c].add(ark.mul(b[k][c]));
            }
        }
    }
    out
}

fn conjugate4(rho: &[[C64; 4]; 4], u: &[[C64; 4]; 4]) -> [[C64; 4]; 4] {
    let mut ud = [[C64::ZERO; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            ud[r][c] = u[c][r].conj();
        }
    }
    matmul4(&matmul4(u, rho), &ud)
}

/// Transition transverse relaxation rate `R2_{ab}` for spin-3/2 coherences in Redfield theory:
/// - Central single-quantum (`|1/2><-1/2|`): `1 / T2_slow`
/// - Satellite single-quantum (`|+-3/2><+-1/2|`): `1 / T2_fast`
/// - Double-quantum (`|+-3/2><-+1/2|`): `0.5 * (1 / T2_fast + 1 / T2_slow)`
/// - Triple-quantum (`|+3/2><-3/2|`): `1 / T2_fast` (fast relaxation in slow-motion regime)
fn transition_r2(a: usize, b: usize, sys: &QuadrupolarSystem) -> f64 {
    if a == b {
        return 0.0;
    }
    let rf = 1.0 / sys.t2_fast_s;
    let rs = 1.0 / sys.t2_slow_s;
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    match (lo, hi) {
        (1, 2) => rs,
        (0, 1) | (2, 3) => rf,
        (0, 2) | (1, 3) => 0.5 * (rf + rs),
        (0, 3) => rf,
        _ => rs,
    }
}

/// Diagonal Hamiltonian energy (in Hz) of state `a in 0..4`:
/// `E(m) = freq_hz * m + (quadrupolar_hz / 6) * (3 m^2 - 15/4)`
/// so satellite transitions `+-3/2 <-> +-1/2` are split by `+-quadrupolar_hz / 2` from the central line.
fn state_energy_hz(a: usize, sys: &QuadrupolarSystem) -> f64 {
    let m = M_VALS[a];
    sys.freq_hz * m + (sys.quadrupolar_hz / 6.0) * (3.0 * m * m - 3.75)
}

/// Simulate a spin `I = 3/2` quadrupolar nucleus through `steps` and acquire a complex FID.
pub fn simulate_quadrupolar(
    sys: &QuadrupolarSystem,
    steps: &[QuadrupolarStep],
    samples: usize,
    bandwidth_hz: f64,
    b1_scale: f64,
) -> Result<QuadrupolarResult, Error> {
    sys.validate()?;
    if samples == 0 || samples > 65_536 || !bandwidth_hz.is_finite() || bandwidth_hz <= 0.0 {
        return Err(Kind::Usage.error("invalid quadrupolar acquisition samples or bandwidth"));
    }
    if !b1_scale.is_finite() || b1_scale <= 0.0 {
        return Err(Kind::Usage.error("b1_scale must be finite and > 0"));
    }

    // Equilibrium deviation density matrix rho_eq = I_z = diag(3/2, 1/2, -1/2, -3/2).
    // Normalization trace(I_z^2) = 5.0 so a 90-degree pulse gives |FID[0]| = scale.
    let mut rho = [[C64::ZERO; 4]; 4];
    for (i, &m) in M_VALS.iter().enumerate() {
        rho[i][i] = C64::new(m, 0.0);
    }

    let energies = [
        state_energy_hz(0, sys),
        state_energy_hz(1, sys),
        state_energy_hz(2, sys),
        state_energy_hz(3, sys),
    ];

    for step in steps {
        match step {
            QuadrupolarStep::HardPulse { angle_deg, phase_deg } => {
                if !angle_deg.is_finite() || !phase_deg.is_finite() {
                    return Err(Kind::Usage.error("quadrupolar pulse angles must be finite"));
                }
                let u =
                    spin32_rf_unitary((angle_deg * b1_scale).to_radians(), phase_deg.to_radians());
                rho = conjugate4(&rho, &u);
            }
            QuadrupolarStep::Delay { duration_s } => {
                if !duration_s.is_finite() || *duration_s < 0.0 {
                    return Err(Kind::Usage.error("quadrupolar delay must be finite and >= 0"));
                }
                if *duration_s == 0.0 {
                    continue;
                }
                let e1 = sys.t1_s.map_or(1.0, |t1| (-duration_s / t1).exp());
                for a in 0..4 {
                    // Longitudinal T1 recovery toward thermal equilibrium diag(M_VALS)
                    rho[a][a] =
                        C64::new(M_VALS[a] + (rho[a][a].re - M_VALS[a]) * e1, rho[a][a].im * e1);
                    for b in 0..4 {
                        if a == b {
                            continue;
                        }
                        let df = energies[a] - energies[b];
                        let phase = -TAU * df * duration_s;
                        let r2 = transition_r2(a, b, sys);
                        let fac = C64::from_angle(phase).scale((-r2 * duration_s).exp());
                        rho[a][b] = rho[a][b].mul(fac);
                    }
                }
            }
            QuadrupolarStep::CoherenceFilter { order } => {
                if order.abs() > 3 {
                    return Err(Kind::Usage.error("spin-3/2 coherence order must be in -3..=3"));
                }
                for a in 0..4 {
                    for b in 0..4 {
                        let coh = (M_VALS[a] - M_VALS[b]).round() as i32;
                        if coh != *order {
                            rho[a][b] = C64::ZERO;
                        }
                    }
                }
            }
            QuadrupolarStep::PhaseShift { cycles } => {
                if !cycles.is_finite() {
                    return Err(Kind::Usage.error("quadrupolar PhaseShift must be finite"));
                }
                for a in 0..4 {
                    for b in 0..4 {
                        if a != b {
                            let coh = M_VALS[a] - M_VALS[b];
                            rho[a][b] = rho[a][b].mul(C64::from_angle(-TAU * cycles * coh));
                        }
                    }
                }
            }
            QuadrupolarStep::ShapedPulse { .. } => {
                let gen_sys = GeneralQuadrupolarSystem {
                    spin_twice: 3,
                    freq_hz: sys.freq_hz,
                    quadrupolar_hz: sys.quadrupolar_hz,
                    redfield: None,
                    t2_fast_s: sys.t2_fast_s,
                    t2_slow_s: sys.t2_slow_s,
                    t1_s: sys.t1_s,
                    scale: sys.scale,
                };
                return simulate_quadrupolar_general(
                    &gen_sys,
                    steps,
                    samples,
                    bandwidth_hz,
                    b1_scale,
                );
            }
            QuadrupolarStep::SlicePulse { .. } | QuadrupolarStep::Gradient { .. } => {
                return Err(Kind::Usage.error(
                    "quadrupolar SlicePulse or Gradient requires simulate_quadrupolar_voxel",
                ));
            }
        }
    }

    // Acquire FID: s(t) = (scale / 5.0) * Tr(I_+ * rho(t)), where I_+ connects b = a + 1 -> a
    // (coherence order -1: rho[b][a] with I_+[a][b] = w_a).
    let s3 = 3.0_f64.sqrt();
    let obs_transitions = [(0usize, 1usize, s3), (1, 2, 2.0), (2, 3, s3)];
    let dwell_s = 1.0 / bandwidth_hz;
    let mut fid = vec![[0.0_f64; 2]; samples];
    let norm = sys.scale / 5.0;

    for (a, b, w) in obs_transitions {
        // I_+[a][b] * rho[b][a] evolves at frequency (E_a - E_b) (matching spin-1/2 sign convention)
        let amp = rho[b][a].scale(w * norm);
        if amp.norm_sq() < 1e-30 {
            continue;
        }
        let freq = energies[a] - energies[b];
        let r2 = transition_r2(a, b, sys);
        let step_fac = C64::from_angle(TAU * freq * dwell_s).scale((-r2 * dwell_s).exp());
        let mut cur = amp;
        for slot in &mut fid {
            slot[0] += cur.re;
            slot[1] += cur.im;
            cur = cur.mul(step_fac);
        }
    }

    let (spectrum, freq_hz) = compute_spectrum(&fid, bandwidth_hz);
    let echo_signal = fid.first().copied().unwrap_or([0.0, 0.0]);
    let mut rho_final = Vec::with_capacity(16);
    for row in &rho {
        for x in row {
            rho_final.push([x.re, x.im]);
        }
    }

    Ok(QuadrupolarResult { dwell_s, fid, spectrum, freq_hz, echo_signal, rho_final })
}

/// Rotational-correlation-time Redfield relaxation parameters for arbitrary quadrupolar spin
/// `I in {3/2, 5/2, 7/2}` (Hubbard 1970, J Chem Phys 53:985; Rooney & Springer 1991, NMR Biomed).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadrupolarRedfield {
    /// Root-mean-square fluctuating quadrupolar coupling `omega_Q,rms = 2 pi f_Q,rms` in rad/s.
    pub omega_q_rms_rad_s: f64,
    /// Rotational correlation time `tau_c` in seconds (fast motion: `omega_0 * tau_c << 1`,
    /// slow motion / bi- or multi-exponential regime: `omega_0 * tau_c >= 1`).
    pub tau_c_s: f64,
    /// Larmor angular frequency `omega_0 = 2 pi * gamma * B0` in rad/s.
    pub omega_0_rad_s: f64,
}

impl QuadrupolarRedfield {
    pub fn validate(&self) -> Result<(), Error> {
        if !(self.omega_q_rms_rad_s.is_finite()
            && self.omega_q_rms_rad_s >= 0.0
            && self.tau_c_s.is_finite()
            && self.tau_c_s > 0.0
            && self.omega_0_rad_s.is_finite()
            && self.omega_0_rad_s > 0.0)
        {
            return Err(Kind::Usage.error("invalid QuadrupolarRedfield parameters"));
        }
        Ok(())
    }

    /// Lorentzian spectral densities `(J0, J1, J2)` in rad^2/s:
    /// `J_k = (omega_Q,rms^2 / 20) * tau_c / (1 + (k * omega_0 * tau_c)^2)`.
    pub fn spectral_densities(&self) -> (f64, f64, f64) {
        let c = 0.05 * self.omega_q_rms_rad_s * self.omega_q_rms_rad_s;
        let x = self.omega_0_rad_s * self.tau_c_s;
        let j0 = c * self.tau_c_s;
        let j1 = c * self.tau_c_s / (1.0 + x * x);
        let j2 = c * self.tau_c_s / (1.0 + 4.0 * x * x);
        (j0, j1, j2)
    }
}

/// General quadrupolar nucleus specification supporting spin `I = 3/2` (`23Na`, `39K`),
/// `I = 5/2` (`17O`, `27Al`), and `I = 7/2` (`133Cs`, `59Co`) with optional `tau_c`-driven
/// Redfield multi-exponential relaxation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneralQuadrupolarSystem {
    /// Twice the nuclear spin quantum number: `3` (`I=3/2`), `5` (`I=5/2`), or `7` (`I=7/2`).
    pub spin_twice: u8,
    /// Chemical shift / B0 offset in Hz.
    pub freq_hz: f64,
    /// Residual first-order quadrupolar splitting frequency `f_Q = omega_Q / (2 pi)` in Hz.
    pub quadrupolar_hz: f64,
    /// Optional Redfield relaxation driven by `tau_c` and `omega_Q,rms`. When `None`, uses
    /// `t2_fast_s`, `t2_slow_s`, and `t1_s`.
    #[serde(default)]
    pub redfield: Option<QuadrupolarRedfield>,
    /// Fallback fast satellite `T2f` (s) when `redfield` is `None`.
    #[serde(default = "default_t2_fast")]
    pub t2_fast_s: f64,
    /// Fallback slow central `T2s` (s) when `redfield` is `None`.
    #[serde(default = "default_t2_slow")]
    pub t2_slow_s: f64,
    /// Fallback longitudinal `T1` (s) when `redfield` is `None`.
    #[serde(default)]
    pub t1_s: Option<f64>,
    #[serde(default = "default_one")]
    pub scale: f64,
}

fn default_t2_fast() -> f64 {
    0.005
}

fn default_t2_slow() -> f64 {
    0.040
}

impl GeneralQuadrupolarSystem {
    pub fn validate(&self) -> Result<(), Error> {
        if !matches!(self.spin_twice, 3 | 5 | 7) {
            return Err(Kind::Usage.error(format!(
                "GeneralQuadrupolarSystem spin_twice must be 3 (I=3/2), 5 (I=5/2), or 7 (I=7/2), got {}",
                self.spin_twice
            )));
        }
        if !self.freq_hz.is_finite()
            || !self.quadrupolar_hz.is_finite()
            || !self.scale.is_finite()
            || self.scale < 0.0
        {
            return Err(Kind::Usage.error("invalid GeneralQuadrupolarSystem parameters"));
        }
        if let Some(rf) = self.redfield {
            rf.validate()?;
        } else {
            if !self.t2_fast_s.is_finite()
                || self.t2_fast_s <= 0.0
                || !self.t2_slow_s.is_finite()
                || self.t2_slow_s <= 0.0
            {
                return Err(Kind::Usage.error("t2_fast_s and t2_slow_s must be finite and > 0"));
            }
            if let Some(t1) = self.t1_s
                && (!t1.is_finite() || t1 <= 0.0)
            {
                return Err(Kind::Usage.error("t1_s must be finite and > 0"));
            }
        }
        Ok(())
    }
}

/// Maximum Hilbert dimension for general quadrupolar spins (`I <= 7/2 => d <= 8`).
const MAX_QUAD_DIM: usize = 8;
const MAX_QUAD_MAT: usize = MAX_QUAD_DIM * MAX_QUAD_DIM;

#[inline]
fn matmul_stack(a: &[C64; MAX_QUAD_MAT], b: &[C64; MAX_QUAD_MAT], d: usize) -> [C64; MAX_QUAD_MAT] {
    let mut out = [C64::ZERO; MAX_QUAD_MAT];
    for r in 0..d {
        let rd = r * d;
        for k in 0..d {
            let ark = a[rd + k];
            if ark.re == 0.0 && ark.im == 0.0 {
                continue;
            }
            let kd = k * d;
            for c in 0..d {
                out[rd + c] = out[rd + c].add(ark.mul(b[kd + c]));
            }
        }
    }
    out
}

#[inline]
fn conjugate_stack(rho: &mut [C64; MAX_QUAD_MAT], u: &[C64; MAX_QUAD_MAT], d: usize) {
    // Pass 1: tmp = U * rho
    let mut tmp = [C64::ZERO; MAX_QUAD_MAT];
    for r in 0..d {
        let rd = r * d;
        for k in 0..d {
            let urk = u[rd + k];
            if urk.re == 0.0 && urk.im == 0.0 {
                continue;
            }
            let kd = k * d;
            for c in 0..d {
                tmp[rd + c] = tmp[rd + c].add(urk.mul(rho[kd + c]));
            }
        }
    }
    // Pass 2: rho = tmp * U^H
    for r in 0..d {
        let rd = r * d;
        for c in 0..d {
            let cd = c * d;
            let mut acc = C64::ZERO;
            for k in 0..d {
                acc = acc.add(tmp[rd + k].mul(u[cd + k].conj()));
            }
            rho[rd + c] = acc;
        }
    }
}

/// Exact `(2I+1) x (2I+1)` spin-`I` RF unitary `exp(-i alpha (cos phi I_x + sin phi I_y))`
/// via scaling-and-squaring Taylor expansion — 100% stack-allocated (zero heap allocations).
fn spin_i_rf_unitary_stack(spin_twice: u8, angle_rad: f64, phase_rad: f64) -> [C64; MAX_QUAD_MAT] {
    let d = spin_twice as usize + 1;
    let spin_i = 0.5 * spin_twice as f64;
    let (sp, cp) = phase_rad.sin_cos();
    let e_mp = C64::new(cp, -sp);
    let e_pp = C64::new(cp, sp);
    let fac = C64::new(0.0, -angle_rad);

    let mut g = [C64::ZERO; MAX_QUAD_MAT];
    let mut max_w = 0.0_f64;
    for a in 0..(d - 1) {
        let m_low = spin_i - (a as f64 + 1.0);
        let w = (spin_i * (spin_i + 1.0) - m_low * (m_low + 1.0)).sqrt() * 0.5;
        max_w = max_w.max(w);
        g[a * d + (a + 1)] = fac.mul(e_mp).scale(w);
        g[(a + 1) * d + a] = fac.mul(e_pp).scale(w);
    }
    let norm = angle_rad.abs() * 2.0 * max_w.max(1.0);
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    let inv = 1.0 / (1u64 << s) as f64;
    for x in &mut g[..d * d] {
        *x = x.scale(inv);
    }
    let mut res = [C64::ZERO; MAX_QUAD_MAT];
    let mut term = [C64::ZERO; MAX_QUAD_MAT];
    for i in 0..d {
        res[i * d + i] = C64::ONE;
        term[i * d + i] = C64::ONE;
    }
    for k in 1..=16 {
        term = matmul_stack(&term, &g, d);
        let ik = 1.0 / k as f64;
        let mut max_term = 0.0_f64;
        for i in 0..(d * d) {
            term[i] = term[i].scale(ik);
            res[i] = res[i].add(term[i]);
            max_term = max_term.max(term[i].norm_sq());
        }
        if max_term < 1e-32 {
            break;
        }
    }
    for _ in 0..s {
        res = matmul_stack(&res, &res, d);
    }
    res
}

/// Exact Redfield relaxation rate `R2_{ab}` for coherence `|m_a><m_b|` of spin `I in {3/2, 5/2, 7/2}`
/// under fluctuating isotropic quadrupolar interaction with spectral densities `(J0, J1, J2)`:
/// Derived directly from the rank-2 spherical tensor operators `T_{2,q}` (`q = 0, +-1, +-2`):
/// `R2_{ab} = J0 * (c0_a - c0_b)^2 + J1 * (s1_a + s1_b) + J2 * (s2_a + s2_b)`,
/// where `c0(m) = (3 m^2 - I(I+1)) / sqrt(6)`, and `s1(m), s2(m)` are the sum of squared `T_{2,+-1}`
/// and `T_{2,+-2}` transition matrix elements out of state `m`.
/// For `I = 3/2`: central transition (`+1/2 <-> -1/2`) has `c0(+1/2) == c0(-1/2)` so `J0` cancels
/// identically (`R2_slow = J1 + J2`), while satellites have `R2_fast = J0 + J1 + J2` — exact Hubbard/Rooney!
fn redfield_coherence_r2(spin_twice: u8, a: usize, b: usize, rf: QuadrupolarRedfield) -> f64 {
    if a == b {
        return 0.0;
    }
    let spin_i = 0.5 * spin_twice as f64;
    let ii1 = spin_i * (spin_i + 1.0);
    let m_of = |idx: usize| spin_i - idx as f64;
    let ma = m_of(a);
    let mb = m_of(b);
    let (j0, j1, j2) = rf.spectral_densities();

    // Normalized rank-2 quadrupolar tensor elements calibrated so I=3/2 gives exact
    // R2_central = 2*(J1 + J2), R2_sat = 2*(J0 + J1 + J2) (Hubbard 1970 / van der Maarel 2003).
    // Note: for I=3/2, `m^2` takes values 9/4 and 1/4, diff = 2 -> (m_a^2 - m_b^2)^2 / 4 = 1 for sat, 0 for central.
    let q0_scale = 0.25 * (ma * ma - mb * mb).powi(2);

    // |<m+-1| I_z I_+- + I_+- I_z |m>|^2 = (2m +- 1)^2 * (I(I+1) - m(m +- 1))
    let q1_out = |m: f64| -> f64 {
        let up =
            if m + 1.0 <= spin_i { (2.0 * m + 1.0).powi(2) * (ii1 - m * (m + 1.0)) } else { 0.0 };
        let dn =
            if m - 1.0 >= -spin_i { (2.0 * m - 1.0).powi(2) * (ii1 - m * (m - 1.0)) } else { 0.0 };
        (up + dn) / 12.0
    };
    // |<m+-2| I_+-^2 |m>|^2
    let q2_out = |m: f64| -> f64 {
        let up = if m + 2.0 <= spin_i {
            (ii1 - m * (m + 1.0)) * (ii1 - (m + 1.0) * (m + 2.0))
        } else {
            0.0
        };
        let dn = if m - 2.0 >= -spin_i {
            (ii1 - m * (m - 1.0)) * (ii1 - (m - 1.0) * (m - 2.0))
        } else {
            0.0
        };
        (up + dn) / 12.0
    };
    let factor = 2.0;
    factor
        * (j0 * q0_scale
            + j1 * 0.5 * (q1_out(ma) + q1_out(mb))
            + j2 * 0.5 * (q2_out(ma) + q2_out(mb)))
}

/// Precomputed Redfield longitudinal transition rate matrix `W` (stack-allocated for `d <= 8`).
struct RedfieldLongitudinal {
    w: [f64; MAX_QUAD_MAT],
    max_diag: f64,
    d: usize,
}

impl RedfieldLongitudinal {
    fn new(m_vals: &[f64], spin_twice: u8, rf: QuadrupolarRedfield) -> Self {
        let d = m_vals.len();
        let spin_i = 0.5 * spin_twice as f64;
        let ii1 = spin_i * (spin_i + 1.0);
        let (_, j1, j2) = rf.spectral_densities();
        let mut w = [0.0_f64; MAX_QUAD_MAT];
        for a in 0..d {
            let ma = m_vals[a];
            if a + 1 < d {
                let rate1 = j1 * (2.0 * ma - 1.0).powi(2) * (ii1 - ma * (ma - 1.0)) / 6.0;
                w[a * d + (a + 1)] = rate1;
                w[(a + 1) * d + a] = rate1;
            }
            if a + 2 < d {
                let rate2 = j2 * (ii1 - ma * (ma - 1.0)) * (ii1 - (ma - 1.0) * (ma - 2.0)) / 6.0;
                w[a * d + (a + 2)] = rate2;
                w[(a + 2) * d + a] = rate2;
            }
        }
        let mut max_diag = 0.0_f64;
        for a in 0..d {
            let sum: f64 = (0..d).filter(|&b| b != a).map(|b| w[b * d + a]).sum();
            w[a * d + a] = -sum;
            max_diag = max_diag.max(sum);
        }
        Self { w, max_diag, d }
    }

    /// Build the exact `d x d` propagator `P_mat = exp(W * dur)` once (stack-allocated).
    fn propagator(&self, duration_s: f64) -> [f64; MAX_QUAD_MAT] {
        let d = self.d;
        let mut out = [0.0_f64; MAX_QUAD_MAT];
        for i in 0..d {
            out[i * d + i] = 1.0;
        }
        if self.max_diag == 0.0 || duration_s <= 0.0 {
            return out;
        }
        let n_steps = ((self.max_diag * duration_s / 0.25).ceil() as usize).max(1);
        let h = duration_s / n_steps as f64;
        // Propagate each basis column via Taylor expansion (zero heap allocations).
        let mut col = [0.0_f64; MAX_QUAD_DIM];
        let mut term = [0.0_f64; MAX_QUAD_DIM];
        let mut next = [0.0_f64; MAX_QUAD_DIM];
        for c0 in 0..d {
            col[..d].fill(0.0);
            col[c0] = 1.0;
            for _ in 0..n_steps {
                term[..d].copy_from_slice(&col[..d]);
                for k in 1..=12 {
                    let hk = h / k as f64;
                    let mut mx = 0.0_f64;
                    for (r, slot) in next.iter_mut().enumerate().take(d) {
                        let mut acc = 0.0;
                        let rd = r * d;
                        for (c, &tc) in term.iter().enumerate().take(d) {
                            acc += self.w[rd + c] * tc;
                        }
                        let v = acc * hk;
                        *slot = v;
                        mx = mx.max(v.abs());
                    }
                    term[..d].copy_from_slice(&next[..d]);
                    for r in 0..d {
                        col[r] += next[r];
                    }
                    if mx < 1e-16 {
                        break;
                    }
                }
            }
            for r in 0..d {
                out[r * d + c0] = col[r];
            }
        }
        out
    }

    #[inline]
    fn apply_prop(
        &self,
        rho: &mut [C64; MAX_QUAD_MAT],
        prop: &[f64; MAX_QUAD_MAT],
        m_vals: &[f64],
    ) {
        let d = self.d;
        let mut delta = [0.0_f64; MAX_QUAD_DIM];
        for a in 0..d {
            delta[a] = rho[a * d + a].re - m_vals[a];
        }
        for r in 0..d {
            let mut acc = 0.0;
            let rd = r * d;
            for c in 0..d {
                acc += prop[rd + c] * delta[c];
            }
            rho[r * d + r] = C64::new(m_vals[r] + acc, 0.0);
        }
    }
}

/// Simulate a general quadrupolar nucleus (`I = 3/2, 5/2, 7/2`, e.g. `23Na`, `17O`, `39K`, `133Cs`)
/// with optional rotational-correlation-time (`tau_c`) Redfield multi-exponential relaxation,
/// finite-duration shaped RF pulses, and arbitrary multi-quantum coherence filtering (`|order| <= 2I`).
pub fn simulate_quadrupolar_general(
    sys: &GeneralQuadrupolarSystem,
    steps: &[QuadrupolarStep],
    samples: usize,
    bandwidth_hz: f64,
    b1_scale: f64,
) -> Result<QuadrupolarResult, Error> {
    simulate_quadrupolar_impl(sys, steps, samples, bandwidth_hz, b1_scale, None)
}

/// 3D spatially localized quadrupolar simulation over a [`Voxel`] grid (supporting `SlicePulse`,
/// `Gradient`, `ShapedPulse`, `PhaseShift`, `HardPulse`, `Delay`, and `CoherenceFilter`).
pub fn simulate_quadrupolar_voxel(
    sys: &GeneralQuadrupolarSystem,
    steps: &[QuadrupolarStep],
    samples: usize,
    bandwidth_hz: f64,
    b1_scale: f64,
    voxel: &Voxel,
) -> Result<QuadrupolarResult, Error> {
    simulate_quadrupolar_impl(sys, steps, samples, bandwidth_hz, b1_scale, Some(voxel))
}

fn simulate_quadrupolar_impl(
    sys: &GeneralQuadrupolarSystem,
    steps: &[QuadrupolarStep],
    samples: usize,
    bandwidth_hz: f64,
    b1_scale: f64,
    voxel: Option<&Voxel>,
) -> Result<QuadrupolarResult, Error> {
    sys.validate()?;
    if samples == 0 || samples > 65_536 || !bandwidth_hz.is_finite() || bandwidth_hz <= 0.0 {
        return Err(Kind::Usage.error("invalid quadrupolar acquisition samples or bandwidth"));
    }
    if !b1_scale.is_finite() || b1_scale <= 0.0 {
        return Err(Kind::Usage.error("b1_scale must be finite and > 0"));
    }
    let graded = steps.iter().any(|s| {
        matches!(s, QuadrupolarStep::SlicePulse { .. } | QuadrupolarStep::Gradient { .. })
    });
    if graded && voxel.is_none() {
        return Err(Kind::Usage
            .error("quadrupolar SlicePulse or Gradient requires simulate_quadrupolar_voxel"));
    }
    let places = voxel.map_or(Ok(vec![[0.0; 3]]), Voxel::places)?;

    let d = sys.spin_twice as usize + 1;
    let spin_i = 0.5 * sys.spin_twice as f64;
    let ii1 = spin_i * (spin_i + 1.0);
    let m_vals: Vec<f64> = (0..d).map(|k| spin_i - k as f64).collect();
    let energies: Vec<f64> = m_vals
        .iter()
        .map(|&m| sys.freq_hz * m + (sys.quadrupolar_hz / 6.0) * (3.0 * m * m - ii1))
        .collect();
    let trace_iz2: f64 = m_vals.iter().map(|&m| m * m).sum();

    let coh_r2 = |a: usize, b: usize| -> f64 {
        if a == b {
            return 0.0;
        }
        if let Some(rf) = sys.redfield {
            redfield_coherence_r2(sys.spin_twice, a, b, rf)
        } else {
            let central_lo = d / 2 - 1;
            let central_hi = d / 2;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if lo == central_lo && hi == central_hi {
                1.0 / sys.t2_slow_s
            } else {
                1.0 / sys.t2_fast_s
            }
        }
    };

    // Precompute R2 matrix and optional Redfield longitudinal rate matrix once across all voxel places.
    let mut r2_mat = [0.0_f64; MAX_QUAD_MAT];
    for a in 0..d {
        for b in 0..d {
            r2_mat[a * d + b] = coh_r2(a, b);
        }
    }
    let rf_long = sys.redfield.map(|rf| RedfieldLongitudinal::new(&m_vals, sys.spin_twice, rf));

    struct FreeOp {
        coh: [C64; MAX_QUAD_MAT],
        e1: f64,
        redfield_prop: Option<[f64; MAX_QUAD_MAT]>,
    }

    let build_free = |dur: f64| -> FreeOp {
        let mut coh = [C64::ONE; MAX_QUAD_MAT];
        for a in 0..d {
            for b in 0..d {
                if a != b {
                    let df = energies[a] - energies[b];
                    coh[a * d + b] =
                        C64::from_angle(-TAU * df * dur).scale((-r2_mat[a * d + b] * dur).exp());
                }
            }
        }
        let e1 = sys.t1_s.map_or(1.0, |t1| (-dur / t1).exp());
        let redfield_prop = rf_long.as_ref().map(|rl| rl.propagator(dur));
        FreeOp { coh, e1, redfield_prop }
    };

    let apply_free_op = |rho: &mut [C64; MAX_QUAD_MAT], op: &FreeOp| {
        if let (Some(rl), Some(prop)) = (&rf_long, &op.redfield_prop) {
            rl.apply_prop(rho, prop, &m_vals);
        } else if op.e1 != 1.0 {
            for a in 0..d {
                let cur = rho[a * d + a];
                rho[a * d + a] = C64::new(m_vals[a] + (cur.re - m_vals[a]) * op.e1, cur.im * op.e1);
            }
        }
        for a in 0..d {
            let ad = a * d;
            for b in 0..d {
                if a != b {
                    rho[ad + b] = rho[ad + b].mul(op.coh[ad + b]);
                }
            }
        }
    };

    let apply_free = |rho: &mut [C64; MAX_QUAD_MAT], dur: f64| {
        if dur <= 0.0 {
            return;
        }
        let op = build_free(dur);
        apply_free_op(rho, &op);
    };

    let apply_turn = |rho: &mut [C64; MAX_QUAD_MAT], cycles: f64| {
        if cycles == 0.0 {
            return;
        }
        for a in 0..d {
            let ad = a * d;
            for b in 0..d {
                if a != b {
                    let coh = m_vals[a] - m_vals[b];
                    rho[ad + b] = rho[ad + b].mul(C64::from_angle(-TAU * cycles * coh));
                }
            }
        }
    };

    // A held pulse at a place where the gradient adds `here_hz`, in the frame of the gradient. The
    // steps resolve every transition, also one far from the carrier: a spin that turns a whole
    // number of times per step would otherwise take the pulse as if it were on resonance.
    let widest = (sys.spin_twice as f64 - 1.0) * 0.5 * sys.quadrupolar_hz.abs();
    let play_pulse = |rho: &mut [C64; MAX_QUAD_MAT],
                      dt_s: f64,
                      b1_hz: &[[f64; 2]],
                      offset_hz: f64,
                      here_hz: f64|
     -> Result<(), Error> {
        let df_hz = offset_hz - here_hz;
        if !dt_s.is_finite()
            || dt_s <= 0.0
            || !df_hz.is_finite()
            || !b1_hz.iter().all(|b| b[0].is_finite() && b[1].is_finite())
        {
            return Err(Kind::Usage.error("invalid quadrupolar RF pulse"));
        }
        if b1_hz.is_empty() {
            return Ok(());
        }
        let max_b1 = b1_hz.iter().map(|b| b[0].hypot(b[1]) * b1_scale).fold(0.0_f64, f64::max);
        let fastest = max_b1
            .max(df_hz.abs())
            .max(widest)
            .max(sys.freq_hz.abs())
            .max((sys.freq_hz - df_hz).abs());
        let substeps = (fastest * dt_s / 0.02).ceil().max(1.0);
        if substeps * b1_hz.len() as f64 > crate::MAX_RF_STEPS {
            return Err(Kind::Usage
                .error("quadrupolar RF pulse is too long for its bandwidth and amplitude"));
        }
        let substeps = substeps as usize;
        let sub_dt = dt_s / substeps as f64;
        let total_subs = b1_hz.len() * substeps;
        let free_half = build_free(0.5 * sub_dt);
        let free_full = if total_subs > 1 { Some(build_free(sub_dt)) } else { None };
        // Merged Strang splitting: half -> RF[0] -> full -> RF[1] -> ... -> half
        apply_free_op(rho, &free_half);
        for (k_step, &[bx, by]) in b1_hz.iter().enumerate() {
            let b_amp = bx.hypot(by) * b1_scale;
            let base_ph = by.atan2(bx);
            for sub in 0..substeps {
                let idx = k_step * substeps + sub;
                if b_amp > 0.0 {
                    let t_mid = (idx as f64 + 0.5) * sub_dt;
                    let angle = TAU * b_amp * sub_dt;
                    let ph = base_ph + TAU * df_hz * t_mid;
                    let u = spin_i_rf_unitary_stack(sys.spin_twice, angle, ph);
                    conjugate_stack(rho, &u, d);
                }
                if idx + 1 < total_subs
                    && let Some(ff) = &free_full
                {
                    apply_free_op(rho, ff);
                }
            }
        }
        apply_free_op(rho, &free_half);
        apply_turn(rho, here_hz * dt_s * b1_hz.len() as f64);
        Ok(())
    };

    let run_place = |place: [f64; 3]| -> Result<[C64; MAX_QUAD_MAT], Error> {
        let mut rho = [C64::ZERO; MAX_QUAD_MAT];
        for i in 0..d {
            rho[i * d + i] = C64::new(m_vals[i], 0.0);
        }

        for step in steps {
            match step {
                QuadrupolarStep::HardPulse { angle_deg, phase_deg } => {
                    if !angle_deg.is_finite() || !phase_deg.is_finite() {
                        return Err(Kind::Usage.error("quadrupolar pulse angles must be finite"));
                    }
                    let u = spin_i_rf_unitary_stack(
                        sys.spin_twice,
                        (angle_deg * b1_scale).to_radians(),
                        phase_deg.to_radians(),
                    );
                    conjugate_stack(&mut rho, &u, d);
                }
                QuadrupolarStep::Delay { duration_s } => {
                    if !duration_s.is_finite() || *duration_s < 0.0 {
                        return Err(Kind::Usage.error("quadrupolar delay must be finite and >= 0"));
                    }
                    apply_free(&mut rho, *duration_s);
                }
                QuadrupolarStep::CoherenceFilter { order } => {
                    if order.abs() > sys.spin_twice as i32 {
                        return Err(Kind::Usage.error(format!(
                            "coherence order {order} exceeds |order| <= {}",
                            sys.spin_twice
                        )));
                    }
                    for a in 0..d {
                        for b in 0..d {
                            let coh = (m_vals[a] - m_vals[b]).round() as i32;
                            if coh != *order {
                                rho[a * d + b] = C64::ZERO;
                            }
                        }
                    }
                }
                QuadrupolarStep::PhaseShift { cycles } => {
                    if !cycles.is_finite() {
                        return Err(Kind::Usage.error("quadrupolar PhaseShift must be finite"));
                    }
                    apply_turn(&mut rho, *cycles);
                }
                QuadrupolarStep::Gradient { cycles_per_m } => {
                    if !cycles_per_m.iter().all(|v| v.is_finite()) {
                        return Err(Kind::Usage.error("quadrupolar Gradient must be finite"));
                    }
                    apply_turn(&mut rho, dot3(*cycles_per_m, place));
                }
                QuadrupolarStep::ShapedPulse { dt_s, b1_hz, offset_hz } => {
                    play_pulse(&mut rho, *dt_s, b1_hz, *offset_hz, 0.0)?;
                }
                QuadrupolarStep::SlicePulse { dt_s, b1_hz, offset_hz, gradient_hz_per_m } => {
                    let here = dot3(*gradient_hz_per_m, place);
                    play_pulse(&mut rho, *dt_s, b1_hz, *offset_hz, here)?;
                }
            }
        }
        Ok(rho)
    };

    let rho = if places.len() == 1 {
        run_place(places[0])?
    } else {
        let partials: Vec<[C64; MAX_QUAD_MAT]> =
            places.par_iter().map(|&p| run_place(p)).collect::<Result<Vec<_>, _>>()?;
        let mut avg = [C64::ZERO; MAX_QUAD_MAT];
        let inv = 1.0 / places.len() as f64;
        for r in &partials {
            for i in 0..(d * d) {
                avg[i] = avg[i].add(r[i].scale(inv));
            }
        }
        avg
    };

    let dwell_s = 1.0 / bandwidth_hz;
    let mut fid = vec![[0.0_f64; 2]; samples];
    let norm = sys.scale / trace_iz2;
    for a in 0..(d - 1) {
        let b = a + 1;
        let m_low = m_vals[b];
        let w = (ii1 - m_low * (m_low + 1.0)).sqrt();
        let amp = rho[b * d + a].scale(w * norm);
        if amp.norm_sq() < 1e-30 {
            continue;
        }
        let freq = energies[a] - energies[b];
        let r2 = coh_r2(a, b);
        let step_fac = C64::from_angle(TAU * freq * dwell_s).scale((-r2 * dwell_s).exp());
        let mut cur = amp;
        for slot in &mut fid {
            slot[0] += cur.re;
            slot[1] += cur.im;
            cur = cur.mul(step_fac);
        }
    }

    let (spectrum, freq_hz) = compute_spectrum(&fid, bandwidth_hz);
    let echo_signal = fid.first().copied().unwrap_or([0.0, 0.0]);
    let rho_final = rho[..d * d].iter().map(|c| [c.re, c.im]).collect();
    Ok(QuadrupolarResult { dwell_s, fid, spectrum, freq_hz, echo_signal, rho_final })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_spin_17o_and_133cs_with_tau_c_redfield_relaxation() {
        // 17O (I = 5/2, spin_twice = 5) in slow-motion regime (omega_0 * tau_c = 3.0)
        // exhibits distinct central vs inner/outer satellite relaxation rates and supports 5QF!
        let o17 = GeneralQuadrupolarSystem {
            spin_twice: 5,
            freq_hz: 0.0,
            quadrupolar_hz: 120.0,
            redfield: Some(QuadrupolarRedfield {
                omega_q_rms_rad_s: 5.0e4,
                tau_c_s: 1.0e-8,
                omega_0_rad_s: 3.0e8,
            }),
            t2_fast_s: 0.005,
            t2_slow_s: 0.040,
            t1_s: None,
            scale: 1.0,
        };
        let steps_90 = vec![QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 90.0 }];
        let res = simulate_quadrupolar_general(&o17, &steps_90, 256, 2000.0, 1.0).unwrap();
        assert!(
            (res.echo_signal[0] - 1.0).abs() < 1e-6,
            "90-deg 17O initial FID = {:?}",
            res.echo_signal
        );
        assert_eq!(res.rho_final.len(), 36); // 6x6 density matrix

        // 5-quantum coherence filter on 17O (I = 5/2): non-zero signal via quadrupolar evolution!
        let tqf_5 = vec![
            QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
            QuadrupolarStep::Delay { duration_s: 0.002 },
            QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 90.0 },
            QuadrupolarStep::CoherenceFilter { order: 5 },
            QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
        ];
        let res_5qf = simulate_quadrupolar_general(&o17, &tqf_5, 128, 2000.0, 1.0).unwrap();
        let peak_5qf = res_5qf.fid.iter().map(|s| s[0].hypot(s[1])).fold(0.0_f64, f64::max);
        assert!(peak_5qf > 1e-3, "5QF 17O peak FID should be non-zero, got {peak_5qf:.3e}");

        // 133Cs (I = 7/2, spin_twice = 7): 8x8 density matrix
        let cs133 = GeneralQuadrupolarSystem { spin_twice: 7, ..o17 };
        let res_cs = simulate_quadrupolar_general(&cs133, &steps_90, 64, 2000.0, 1.0).unwrap();
        assert!((res_cs.echo_signal[0] - 1.0).abs() < 1e-6);
        assert_eq!(res_cs.rho_final.len(), 64);
    }

    #[test]
    fn redfield_slow_motion_yields_biexponential_spin32_t2_ratio() {
        let rf = QuadrupolarRedfield {
            omega_q_rms_rad_s: 1.0e5,
            tau_c_s: 2.0e-8,
            omega_0_rad_s: 5.0e8, // omega_0 * tau_c = 10 -> J0 >> J1, J2
        };
        let r2_central = redfield_coherence_r2(3, 1, 2, rf);
        let r2_sat = redfield_coherence_r2(3, 0, 1, rf);
        assert!(
            r2_sat > 20.0 * r2_central,
            "in slow motion J0 >> J1,J2 so R2_sat ({r2_sat:.2}) >> R2_central ({r2_central:.2})"
        );
    }

    #[test]
    fn quadrupolar_pulseq_shaped_slice_voxel_and_adc_demod() {
        // Pulseq 1.5.0 slice-selective 90 deg pulse + gradient + ADC with phase_mod on 23Na (I=3/2) & 17O (I=5/2)
        let gamma_na = vlab_primitives::Nucleus::Na23.gamma_hz_per_t().unwrap();
        let mut seq = Sequence {
            version: (1, 5, 0),
            definitions: std::collections::BTreeMap::new(),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: vec![Some(vec![std::f64::consts::FRAC_PI_2; 64])],
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: vlab_primitives::Nucleus::Na23,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let dt = 25e-6;
        let b1 = 0.25 / (gamma_na * 4.0 * dt);
        seq.rf.push(vlab_pulseq::seq::RfEvent {
            delay: 0.0,
            rf: vlab_primitives::pulse::Rf { dt, b1: vec![(0.0, b1); 4] },
            center: Some(2.0 * dt),
            freq: 0.0,
            use_: vlab_pulseq::seq::RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.gradients.push(vec![(0.0, 0.005), (4.0 * dt, 0.005)]);
        seq.adc.push(vlab_pulseq::seq::Adc {
            samples: 64,
            dwell: 5e-4,
            delay: 0.0,
            freq: 0.0,
            phase: 0.0,
        });
        seq.blocks.push(vlab_pulseq::seq::Block {
            duration: 4.0 * dt,
            rf: Some(0),
            gradients: [None, None, Some(0)],
            adc: None,
        });
        seq.blocks.push(vlab_pulseq::seq::Block {
            duration: 64.0 * 5e-4,
            rf: None,
            gradients: [None; 3],
            adc: Some(0),
        });

        let ro = quadrupolar_steps_from_sequence(&seq, true).unwrap();
        let vox = Voxel { size_m: [0.01, 0.01, 0.01], points: [1, 1, 5], centre_m: [0.0; 3] };
        let na = GeneralQuadrupolarSystem {
            spin_twice: 3,
            freq_hz: 0.0,
            quadrupolar_hz: 40.0,
            redfield: None,
            t2_fast_s: 0.004,
            t2_slow_s: 0.035,
            t1_s: Some(0.04),
            scale: 1.0,
        };
        let mut res =
            simulate_quadrupolar_voxel(&na, &ro.steps, ro.samples, ro.bandwidth_hz, 1.0, &vox)
                .unwrap();
        let before = res.echo_signal;
        assert!(before[0].hypot(before[1]) > 0.7, "slice-selective 23Na echo={before:?}");
        ro.apply_to_result(&mut res);
        // A receiver at +pi/2 turns `Mx + i My` by -90 degrees.
        assert!((res.echo_signal[0] - before[1]).abs() < 1e-10);
        assert!((res.echo_signal[1] + before[0]).abs() < 1e-10);

        // Adversarial validation checks (invalid spin, SlicePulse without voxel, NaN b1, out-of-range order)
        let bad_spin = GeneralQuadrupolarSystem { spin_twice: 2, ..na };
        assert!(simulate_quadrupolar_general(&bad_spin, &[], 32, 1000.0, 1.0).is_err());
        assert!(simulate_quadrupolar_general(&na, &ro.steps, 32, 1000.0, 1.0).is_err());
        assert!(
            simulate_quadrupolar_general(
                &na,
                &[QuadrupolarStep::ShapedPulse {
                    dt_s: 1e-5,
                    b1_hz: vec![[f64::NAN, 0.0]],
                    offset_hz: 0.0,
                }],
                32,
                1000.0,
                1.0
            )
            .is_err()
        );
        assert!(
            simulate_quadrupolar_general(
                &na,
                &[QuadrupolarStep::CoherenceFilter { order: 4 }],
                32,
                1000.0,
                1.0
            )
            .is_err()
        );
    }
}
