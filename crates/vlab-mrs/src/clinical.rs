use crate::{MrsResult, MrsSequence, MrsSettings, MrsStep, SpinSystem, simulate};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};

/// Convenience helper: compute MEGA-PRESS ON, OFF, and `ON - OFF` difference spectra.
pub fn mega_press_difference(
    system: &SpinSystem,
    te_s: f64,
    on_ppm: f64,
    off_ppm: f64,
    edit_dur_s: f64,
    settings: MrsSettings,
) -> Result<(MrsResult, MrsResult, Vec<[f64; 2]>), Error> {
    let on = simulate(
        system,
        &MrsSequence::MegaPress { te_s, edit_ppm: on_ppm, edit_dur_s, edit_samples: 64 },
        settings,
    )?;
    let off = simulate(
        system,
        &MrsSequence::MegaPress { te_s, edit_ppm: off_ppm, edit_dur_s, edit_samples: 64 },
        settings,
    )?;
    let diff: Vec<[f64; 2]> =
        on.spectrum.iter().zip(&off.spectrum).map(|(&a, &b)| [a[0] - b[0], a[1] - b[1]]).collect();
    Ok((on, off, diff))
}

/// Ernst longitudinal steady-state saturation factor for finite-TR MRS (`flip_deg`, `tr_s`, `t1_s`):
/// `(1 - E1) / (1 - cos(alpha) * E1)` with `E1 = exp(-TR / T1)`.
pub fn t1_tr_steady_state_factor(tr_s: f64, t1_s: f64, flip_deg: f64) -> f64 {
    if !(tr_s.is_finite() && tr_s > 0.0 && t1_s.is_finite() && t1_s > 0.0 && flip_deg.is_finite()) {
        return 1.0;
    }
    let e1 = (-tr_s / t1_s).exp();
    let c = flip_deg.to_radians().cos();
    let denom = (1.0 - c * e1).max(1e-12);
    (1.0 - e1) / denom
}

/// Semi-LASER MRS sequence (`90 - 4x adiabatic 180` with `TE/4` spacing, Scheenen 2008):
/// reduces J-evolution and chemical-shift displacement error at 7 T compared to PRESS.
pub fn semi_laser_sequence(te_s: f64) -> Result<MrsSequence, Error> {
    if !te_s.is_finite() || te_s < 0.0 {
        return Err(Kind::Usage.error("semi_laser_sequence: te_s must be finite and >= 0"));
    }
    let q = 0.25 * te_s;
    Ok(MrsSequence::Custom {
        steps: vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::Delay { duration_s: 0.5 * q },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: q },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 90.0 },
            MrsStep::Delay { duration_s: q },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 90.0 },
            MrsStep::Delay { duration_s: q },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: 0.5 * q },
        ],
    })
}

/// One broad macromolecular (MM) resonance component for in-vivo brain MRS baseline synthesis
/// (Behar et al. 1994; Považan et al. 2018, 7 T human brain MM basis).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MacromolecularPeak {
    pub ppm: f64,
    pub amplitude: f64,
    /// Full-width at half-maximum in Hz (Gaussian broadening).
    pub fwhm_hz: f64,
}

/// Standard 9-peak human brain macromolecular baseline scaled to `field_t` (M0.9 - M3.9).
pub fn brain_mm_baseline_peaks(field_t: f64) -> Vec<MacromolecularPeak> {
    let scale_w = (field_t / 7.0).max(0.2);
    vec![
        MacromolecularPeak { ppm: 0.91, amplitude: 0.72, fwhm_hz: 45.0 * scale_w },
        MacromolecularPeak { ppm: 1.21, amplitude: 0.28, fwhm_hz: 38.0 * scale_w },
        MacromolecularPeak { ppm: 1.43, amplitude: 0.58, fwhm_hz: 52.0 * scale_w },
        MacromolecularPeak { ppm: 1.67, amplitude: 0.44, fwhm_hz: 48.0 * scale_w },
        MacromolecularPeak { ppm: 2.04, amplitude: 0.65, fwhm_hz: 60.0 * scale_w },
        MacromolecularPeak { ppm: 2.26, amplitude: 0.42, fwhm_hz: 50.0 * scale_w },
        MacromolecularPeak { ppm: 2.99, amplitude: 0.52, fwhm_hz: 58.0 * scale_w },
        MacromolecularPeak { ppm: 3.21, amplitude: 0.36, fwhm_hz: 46.0 * scale_w },
        MacromolecularPeak { ppm: 3.85, amplitude: 0.60, fwhm_hz: 65.0 * scale_w },
    ]
}

/// Add a Gaussian macromolecular baseline to a complex time-domain FID (same frequency sign
/// convention as `simulate_mrs`: positive `ppm - center_ppm` precesses at `+2 pi df t`).
pub fn add_macromolecular_baseline(
    fid: &mut [[f64; 2]],
    settings: &MrsSettings,
    peaks: &[MacromolecularPeak],
    scale: f64,
) {
    if scale == 0.0 || fid.is_empty() || settings.bandwidth_hz <= 0.0 {
        return;
    }
    let dt = 1.0 / settings.bandwidth_hz;
    let mhz = GAMMA_HZ_PER_T * settings.field_t * 1e-6;
    let inv_4ln2 = 1.0 / (4.0 * 2.0_f64.ln());
    for (k, slot) in fid.iter_mut().enumerate() {
        let t = k as f64 * dt;
        for pk in peaks {
            let df = (pk.ppm - settings.center_ppm) * mhz;
            let env = scale * pk.amplitude * (-(PI * pk.fwhm_hz * t).powi(2) * inv_4ln2).exp();
            let (s, c) = (TAU * df * t).sin_cos();
            slot[0] += env * c;
            slot[1] += env * s;
        }
    }
}

/// Apply Gaussian broadening (`gaussian_fwhm_hz` -> Voigt lineshape on top of Lorentzian T2) and
/// residual exponential B0 eddy-current phase distortion (`d_phi(t) = 2 pi * eddy_amp_hz * tau * (1 - e^{-t/tau})`)
/// to a complex MRS FID in place.
pub fn apply_voigt_and_eddy_current(
    fid: &mut [[f64; 2]],
    dwell_s: f64,
    gaussian_fwhm_hz: f64,
    eddy_amp_hz: f64,
    eddy_tau_s: f64,
) {
    if fid.is_empty() || dwell_s <= 0.0 {
        return;
    }
    let g_coeff = if gaussian_fwhm_hz > 0.0 {
        (PI * gaussian_fwhm_hz).powi(2) / (4.0 * 2.0_f64.ln())
    } else {
        0.0
    };
    for (k, slot) in fid.iter_mut().enumerate() {
        let t = k as f64 * dwell_s;
        let damp = if g_coeff > 0.0 { (-g_coeff * t * t).exp() } else { 1.0 };
        let phase = if eddy_amp_hz != 0.0 && eddy_tau_s > 0.0 {
            TAU * eddy_amp_hz * eddy_tau_s * (1.0 - (-t / eddy_tau_s).exp())
        } else {
            0.0
        };
        let (s, c) = phase.sin_cos();
        let (re, im) = (slot[0] * damp, slot[1] * damp);
        slot[0] = re * c - im * s;
        slot[1] = re * s + im * c;
    }
}

/// True clinical MEGA-PRESS sequence (`90 - 180_1 - Edit_1 - 180_2 - Edit_2`) with two
/// localization refocusing pulses and two Gaussian editing pulses spaced symmetrically by `TE/2`
/// (Mescher et al. 1998, NMR Biomed 11:266-272).
pub fn mega_press_two_refocus_sequence(
    te_s: f64,
    te1_s: f64,
    edit_ppm: f64,
    edit_dur_s: f64,
    edit_samples: usize,
) -> Result<MrsSequence, Error> {
    if !(te_s.is_finite()
        && te1_s.is_finite()
        && edit_dur_s.is_finite()
        && te1_s > 0.0
        && te_s > te1_s
        && edit_dur_s > 0.0)
    {
        return Err(Kind::Usage.error("mega_press_two_refocus_sequence: invalid timings"));
    }
    let te2_s = te_s - te1_s;
    let d1 = 0.5 * te1_s;
    let d2 = 0.25 * te_s - 0.5 * edit_dur_s;
    let d3 = 0.5 * te2_s - edit_dur_s;
    if d2 < 0.0 || d3 < 0.0 {
        return Err(Kind::Usage
            .error("mega_press_two_refocus_sequence: edit_dur_s too long for chosen TE/TE1"));
    }
    Ok(MrsSequence::Custom {
        steps: vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::Delay { duration_s: d1 },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: (0.5 * te1_s - 0.5 * edit_dur_s).max(0.0) },
            // Coherence pathway 0 -> -1 --(180_1)--> +1 --(Edit_1)--> +1 --(180_2)--> -1 --(Edit_2)--> -1 (FID).
            MrsStep::CoherenceFilter { order: 1 },
            MrsStep::GaussianPulse {
                duration_s: edit_dur_s,
                angle_deg: 180.0,
                phase_deg: 0.0,
                offset_ppm: edit_ppm,
                samples: edit_samples.max(16),
            },
            MrsStep::CoherenceFilter { order: 1 },
            MrsStep::Delay { duration_s: d2 },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: d3 },
            MrsStep::CoherenceFilter { order: -1 },
            MrsStep::GaussianPulse {
                duration_s: edit_dur_s,
                angle_deg: 180.0,
                phase_deg: 0.0,
                offset_ppm: edit_ppm,
                samples: edit_samples.max(16),
            },
            MrsStep::CoherenceFilter { order: -1 },
            MrsStep::Delay { duration_s: d2 },
        ],
    })
}

/// Semi-LASER MRS sequence using four finite-duration hyperbolic-secant (HS1 / AFP) adiabatic full
/// passage refocusing pulses (`90 - 4 x HS1`, Scheenen et al. 2008, MRM 59:1-6), capturing finite
/// adiabatic refocusing bandwidth, B1+ insensitivity, and J-evolution during AFP pulses.
pub fn semi_laser_adiabatic_sequence(
    te_s: f64,
    afp_dur_s: f64,
    bw_hz: f64,
    peak_b1_hz: f64,
    samples: usize,
) -> Result<MrsSequence, Error> {
    if !(te_s.is_finite()
        && afp_dur_s.is_finite()
        && bw_hz.is_finite()
        && peak_b1_hz.is_finite()
        && afp_dur_s > 0.0
        && bw_hz > 0.0
        && peak_b1_hz > 0.0
        && samples >= 16)
    {
        return Err(Kind::Usage.error("semi_laser_adiabatic_sequence: invalid parameters"));
    }
    let gap = 0.25 * te_s - afp_dur_s;
    if gap < 0.0 {
        return Err(Kind::Usage.error("semi_laser_adiabatic_sequence: te_s < 4 * afp_dur_s"));
    }
    // Standard HS1 waveform: A(tau) = B1_max * sech(beta * tau),
    // phi(tau) = mu * ln(sech(beta * tau)) where BW = mu * beta / (pi * T/2) => mu = pi * BW * T / (2 * beta).
    let beta = 5.3_f64;
    let mu = (PI * bw_hz * afp_dur_s) / (2.0 * beta);
    let dt_s = afp_dur_s / samples as f64;
    let make_afp = |phase_deg: f64| -> MrsStep {
        let p0 = phase_deg.to_radians();
        let b1_hz: Vec<[f64; 2]> = (0..samples)
            .map(|k| {
                let tau = 2.0 * ((k as f64 + 0.5) / samples as f64) - 1.0; // [-1, 1]
                let sech = 1.0 / (beta * tau).cosh();
                let amp = peak_b1_hz * sech;
                let ph = p0 + mu * sech.ln();
                let (s, c) = ph.sin_cos();
                [amp * c, amp * s]
            })
            .collect();
        MrsStep::ShapedPulse { dt_s, b1_hz, offset_ppm: 0.0 }
    };
    Ok(MrsSequence::Custom {
        steps: vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::Delay { duration_s: 0.5 * gap },
            make_afp(0.0),
            MrsStep::Delay { duration_s: gap },
            make_afp(90.0),
            MrsStep::Delay { duration_s: gap },
            make_afp(90.0),
            MrsStep::Delay { duration_s: gap },
            make_afp(0.0),
            MrsStep::Delay { duration_s: 0.5 * gap },
        ],
    })
}

/// Coupled macromolecule spin system (`MM09` at 1.72 ppm coupled to `MM30` at 3.00 ppm, J = 7.3 Hz,
/// T2 = 35 ms) that co-edits with GABA at 3.0 ppm under 1.9 ppm MEGA-PRESS editing ("GABA+";
/// Mullins et al. 2014, NeuroImage 86:43-52).
pub fn mm30_coedited_system() -> SpinSystem {
    SpinSystem {
        name: "MM30_coedited".into(),
        shifts_ppm: vec![1.72, 3.00],
        couplings: vec![crate::JCoupling { i: 0, j: 1, hz: 7.3 }],
        scale: 1.0,
        t2_s: Some(0.035),
        t1_s: None,
    }
}
