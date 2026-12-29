//! Gradient acoustic noise (SPL dBA, IEC 61672-1 A-weighting + Lorentz-force scaling) and
//! gradient coil Joule heating / thermal screening for Pulseq sequences.

use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::fft_1d;
use vlab_pulseq::seq::{Sequence, Waveform};

/// IEC 60601-2-33 hearing-protection screening threshold for continuous RMS acoustic noise (dBA).
pub const IEC_ACOUSTIC_RMS_DBA_LIMIT: f64 = 99.0;
/// IEC 60601-2-33 peak unweighted acoustic pressure screening ceiling (dB SPL).
pub const IEC_ACOUSTIC_PEAK_DB_LIMIT: f64 = 140.0;

/// Scanner acoustic and gradient coil thermal transfer parameters.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AcousticThermalModel {
    /// Main field strength `B0` in tesla (Lorentz force scales linearly with `B0`).
    pub field_t: f64,
    /// Reference field strength where `ref_spl_db_at_10mt_m` was measured (default 3.0 T).
    pub ref_field_t: f64,
    /// Calibrated unweighted SPL (dB re 20 uPa) at 1 kHz for a 10 mT/m RMS gradient at `ref_field_t`
    /// (typical clinical whole-body bore ~105 dB at 3T; Price et al. 2001 / Mansfield 1998).
    pub ref_spl_db_at_10mt_m: f64,
    /// Dominant mechanical bore resonance frequency in Hz (default 1100 Hz).
    pub resonance_hz: f64,
    /// Mechanical resonance quality factor `Q` (default 3.0).
    pub resonance_q: f64,
    /// Coil winding DC resistance per axis in ohms (default 0.35 Ohm).
    pub coil_resistance_ohm: f64,
    /// Gradient coil efficiency in (mT/m)/A (default 0.12 (mT/m)/A -> 40 mT/m @ 333 A).
    pub coil_efficiency_mt_m_per_a: f64,
    /// Thermal resistance from gradient coil to coolant in K/W (default 0.004 K/W -> 40 K @ 10 kW).
    pub thermal_resistance_k_per_w: f64,
    /// Thermal time constant of the gradient coil assembly in seconds (default 600 s).
    pub thermal_tau_s: f64,
    /// Screening temperature rise ceiling for gradient windings in K (default 40 K).
    pub max_temp_rise_k: f64,
}

impl Default for AcousticThermalModel {
    fn default() -> Self {
        Self {
            field_t: 7.0,
            ref_field_t: 3.0,
            ref_spl_db_at_10mt_m: 105.0,
            resonance_hz: 1100.0,
            resonance_q: 3.0,
            coil_resistance_ohm: 0.35,
            coil_efficiency_mt_m_per_a: 0.12,
            thermal_resistance_k_per_w: 0.004,
            thermal_tau_s: 600.0,
            max_temp_rise_k: 40.0,
        }
    }
}

/// Acoustic SPL and gradient coil thermal report for one repeating Pulseq cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcousticThermalReport {
    pub rms_spl_dba: f64,
    pub rms_spl_db_unweighted: f64,
    pub peak_spl_db_est: f64,
    pub dominant_freq_hz: f64,
    pub hearing_protection_required: bool,
    pub exceeds_iec_peak: bool,
    pub g_rms_mt_m: [f64; 3],
    pub duty_cycle: [f64; 3],
    pub joule_power_w: f64,
    pub steady_state_temp_rise_k: f64,
    pub temp_rise_after_6min_k: f64,
    pub exceeds_thermal_limit: bool,
}

/// IEC 61672-1 A-weighting magnitude gain (linear amplitude ratio, normalized to 1.0 at 1000 Hz).
pub fn a_weighting_gain(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    let f2 = freq_hz * freq_hz;
    let c1 = 20.598_997_f64.powi(2);
    let c2 = 107.652_65_f64.powi(2);
    let c3 = 737.862_23_f64.powi(2);
    let c4 = 12_194.217_f64.powi(2);
    let ra = |f_sq: f64| {
        (c4 * f_sq * f_sq) / ((f_sq + c1) * ((f_sq + c2) * (f_sq + c3)).sqrt() * (f_sq + c4))
    };
    ra(f2) / ra(1000.0 * 1000.0)
}

fn eval_wave_at(w: &Waveform, t: f64) -> f64 {
    if w.is_empty() {
        return 0.0;
    }
    if t <= w[0].0 {
        return if (t - w[0].0).abs() <= 1e-12 { w[0].1 } else { 0.0 };
    }
    let last = w[w.len() - 1];
    if t >= last.0 {
        return if (t - last.0).abs() <= 1e-12 { last.1 } else { 0.0 };
    }
    let idx = w.partition_point(|p| p.0 < t);
    let (t0, v0) = w[idx - 1];
    let (t1, v1) = w[idx];
    let dt = t1 - t0;
    if dt <= 0.0 { v1 } else { v0 + (v1 - v0) * ((t - t0) / dt) }
}

/// Longest sample spacing in seconds, for frequencies up to 10 kHz.
const SAMPLE_S: f64 = 50e-6;
/// Samples in one spectrum (6.55 s at `SAMPLE_S`).
const SEGMENT: usize = 131_072;

/// Gradient of one axis at the samples `first..first + out.len()` of spacing `dt`.
fn sample_axis(
    seq: &Sequence,
    starts: &[f64],
    axis: usize,
    dt: f64,
    first: usize,
    out: &mut [f64],
) {
    let end = first + out.len();
    // One block earlier, because a sample may lie on a block boundary.
    let from = starts.partition_point(|&t| t <= first as f64 * dt).saturating_sub(2);
    for (b, &t_block) in seq.blocks.iter().zip(starts).skip(from) {
        let i0 = (t_block / dt).floor() as usize;
        if i0 >= end {
            break;
        }
        let Some(g) = b.gradients[axis] else { continue };
        let i1 = (((t_block + b.duration) / dt).ceil() as usize).min(end);
        for i in i0.max(first)..i1 {
            let local_t = i as f64 * dt - t_block;
            if local_t >= 0.0 && local_t <= b.duration {
                out[i - first] = eval_wave_at(&seq.gradients[g], local_t);
            }
        }
    }
}

/// Evaluate gradient acoustic SPL (dBA) and coil Joule heating over one repeating Pulseq cycle.
pub fn screen_acoustic_thermal(
    seq: &Sequence,
    model: AcousticThermalModel,
) -> Result<AcousticThermalReport, Error> {
    if !(model.field_t > 0.0
        && model.ref_field_t > 0.0
        && model.coil_efficiency_mt_m_per_a > 0.0
        && model.coil_resistance_ohm >= 0.0
        && model.thermal_tau_s > 0.0
        && model.ref_spl_db_at_10mt_m > 0.0
        && model.resonance_hz > 0.0
        && model.resonance_q > 0.0
        && model.thermal_resistance_k_per_w >= 0.0
        && model.max_temp_rise_k > 0.0
        && [
            model.field_t,
            model.ref_field_t,
            model.coil_efficiency_mt_m_per_a,
            model.coil_resistance_ohm,
            model.thermal_tau_s,
            model.ref_spl_db_at_10mt_m,
            model.resonance_hz,
            model.resonance_q,
            model.thermal_resistance_k_per_w,
            model.max_temp_rise_k,
        ]
        .iter()
        .all(|v| v.is_finite()))
    {
        return Err(Kind::Usage.error("invalid AcousticThermalModel parameters"));
    }
    let cycle_s = seq.duration();
    if !(cycle_s > 0.0 && cycle_s.is_finite()) {
        return Err(Kind::Usage.error("sequence has zero duration"));
    }

    // Block starts, for sampling the cycle in pieces.
    let mut starts = Vec::with_capacity(seq.blocks.len());
    let mut t_block = 0.0_f64;
    for b in &seq.blocks {
        starts.push(t_block);
        t_block += b.duration;
    }

    // Uniform sampling at 50 us or finer (20 kHz sample rate -> 10 kHz Nyquist). A cycle that fits
    // in one segment is transformed whole, as the periodic signal it is. A longer cycle is split in
    // segments that overlap by half; sampling it more coarsely would fold gradient tones away.
    let steps = (cycle_s / SAMPLE_S).ceil();
    let whole = steps <= SEGMENT as f64;
    let segment = if whole { (steps as usize).max(64).next_power_of_two() } else { SEGMENT };
    let hop = segment / 2;
    let chunks = if whole { 2 } else { (steps / hop as f64).ceil() as usize };
    let n = chunks * hop;
    let dt = cycle_s / n as f64;
    let df = 1.0 / (segment as f64 * dt);
    // The squares of sine windows that overlap by half add up to one, so the segments together
    // hold exactly the power of the samples.
    let window: Vec<f64> = if whole {
        vec![1.0; segment]
    } else {
        (0..segment)
            .map(|i| (std::f64::consts::PI * (i as f64 + 0.5) / segment as f64).sin())
            .collect()
    };
    let segments = if whole { 1 } else { chunks };

    let mut buf = vec![[0.0_f64; 2]; segment];
    let mut per_bin_psd = vec![0.0_f64; hop + 1];
    let mut g_rms_t_m = [0.0_f64; 3];
    let mut duty_cycle = [0.0_f64; 3];
    let mut peak_g_t_m = 0.0_f64;

    for ax in 0..3 {
        if seq.blocks.iter().all(|b| b.gradients[ax].is_none()) {
            continue;
        }
        let mut s2 = 0.0_f64;
        let mut active = 0usize;
        let mut chunk = |c: usize| {
            let mut out = vec![0.0_f64; hop];
            sample_axis(seq, &starts, ax, dt, c * hop, &mut out);
            for &g in &out {
                s2 += g * g;
                peak_g_t_m = peak_g_t_m.max(g.abs());
                if g.abs() > 1e-6 {
                    active += 1;
                }
            }
            out
        };
        let first = chunk(0);
        let mut left = first.clone();
        // Two real segments share one complex transform; only their summed power counts.
        for seg in 0..segments {
            let right = if seg + 1 < chunks { chunk(seg + 1) } else { first.clone() };
            let part = seg % 2;
            for (i, (slot, &w)) in buf.iter_mut().zip(&window).enumerate() {
                slot[part] = w * if i < hop { left[i] } else { right[i - hop] };
                if part == 0 {
                    slot[1] = 0.0;
                }
            }
            left = right;
            if part == 0 && seg + 1 < segments {
                continue;
            }
            if buf.iter().all(|v| *v == [0.0; 2]) {
                continue;
            }
            fft_1d(&mut buf, false);
            let scale = 1.0 / (segment as f64 * n as f64);
            let power = |k: usize| buf[k][0] * buf[k][0] + buf[k][1] * buf[k][1];
            for (k, psd_slot) in per_bin_psd.iter_mut().enumerate().skip(1) {
                *psd_slot +=
                    scale * if k == hop { power(k) } else { power(k) + power(segment - k) };
            }
        }
        g_rms_t_m[ax] = (s2 / n as f64).sqrt();
        duty_cycle[ax] = active as f64 / n as f64;
    }

    // Apply mechanical resonance and IEC 61672-1 A-weighting ONCE per frequency bin.
    let f0 = model.resonance_hz.max(50.0);
    let q = model.resonance_q.max(0.5);
    let h2 = |freq: f64| -> f64 {
        let u = freq / f0;
        1.0 / ((1.0 - u * u).powi(2) + (u / q).powi(2))
    };
    let inv_h2_1000 = 1.0 / h2(1000.0);
    let mut total_p_unw = 0.0_f64;
    let mut total_p_a = 0.0_f64;
    let mut dom_power = 0.0_f64;
    let mut dominant_freq_hz = 0.0_f64;
    for (k, &psd) in per_bin_psd.iter().enumerate().skip(1) {
        if psd <= 0.0 {
            continue;
        }
        let f = k as f64 * df;
        if !(20.0..=10_000.0).contains(&f) {
            continue;
        }
        let mech = h2(f) * inv_h2_1000;
        let wa = a_weighting_gain(f);
        let p_unw = psd * mech;
        let p_a = p_unw * wa * wa;
        total_p_unw += p_unw;
        total_p_a += p_a;
        if p_a > dom_power {
            dom_power = p_a;
            dominant_freq_hz = f;
        }
    }

    // Calibrated SPL: Lorentz force scales linearly with B0 * G, so pressure^2 scales with (B0 * G)^2.
    let g_ref_t_m = 0.010; // 10 mT/m reference
    let field_db = 20.0 * (model.field_t / model.ref_field_t).log10();
    let rms_spl_db_unweighted = if total_p_unw > 1e-24 {
        (model.ref_spl_db_at_10mt_m
            + field_db
            + 10.0 * (total_p_unw / (g_ref_t_m * g_ref_t_m)).log10())
        .max(0.0)
    } else {
        0.0
    };
    let rms_spl_dba = if total_p_a > 1e-24 {
        (model.ref_spl_db_at_10mt_m
            + field_db
            + 10.0 * (total_p_a / (g_ref_t_m * g_ref_t_m)).log10())
        .max(0.0)
    } else {
        0.0
    };
    let crest_db = if peak_g_t_m > 1e-12 && total_p_unw > 1e-24 {
        let g_rms_tot = (g_rms_t_m[0].powi(2) + g_rms_t_m[1].powi(2) + g_rms_t_m[2].powi(2)).sqrt();
        (20.0 * (peak_g_t_m / g_rms_tot.max(1e-12)).log10()).clamp(0.0, 25.0)
    } else {
        0.0
    };
    let peak_spl_db_est =
        if rms_spl_db_unweighted > 0.0 { rms_spl_db_unweighted + crest_db } else { 0.0 };

    // Gradient coil Joule power and thermal RC rise.
    let g_rms_mt_m = [g_rms_t_m[0] * 1e3, g_rms_t_m[1] * 1e3, g_rms_t_m[2] * 1e3];
    let joule_power_w: f64 = g_rms_mt_m
        .iter()
        .map(|&g| {
            let amps = g / model.coil_efficiency_mt_m_per_a;
            amps * amps * model.coil_resistance_ohm
        })
        .sum();
    let steady_state_temp_rise_k = joule_power_w * model.thermal_resistance_k_per_w;
    let temp_rise_after_6min_k =
        steady_state_temp_rise_k * (1.0 - (-360.0 / model.thermal_tau_s).exp());

    Ok(AcousticThermalReport {
        rms_spl_dba,
        rms_spl_db_unweighted,
        peak_spl_db_est,
        dominant_freq_hz,
        hearing_protection_required: rms_spl_dba >= IEC_ACOUSTIC_RMS_DBA_LIMIT,
        exceeds_iec_peak: peak_spl_db_est >= IEC_ACOUSTIC_PEAK_DB_LIMIT,
        g_rms_mt_m,
        duty_cycle,
        joule_power_w,
        steady_state_temp_rise_k,
        temp_rise_after_6min_k,
        exceeds_thermal_limit: steady_state_temp_rise_k > model.max_temp_rise_k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_pulseq::seq::generate::{TemplateKind, TemplateParams, generate_template};

    #[test]
    fn acoustic_a_weighting_and_lorentz_b0_scaling_are_exact() {
        assert!((a_weighting_gain(1000.0) - 1.0).abs() < 1e-12);
        assert!(a_weighting_gain(50.0) < 0.05); // strongly attenuated at low frequency

        let seq_text = generate_template(&TemplateParams {
            kind: TemplateKind::Epi,
            matrix: 16,
            ..Default::default()
        })
        .unwrap();
        let parsed = vlab_pulseq::seq::parse(&seq_text, 7.0).unwrap();
        let r3 = screen_acoustic_thermal(
            &parsed,
            AcousticThermalModel { field_t: 3.0, ..Default::default() },
        )
        .unwrap();
        let r7 = screen_acoustic_thermal(
            &parsed,
            AcousticThermalModel { field_t: 7.0, ..Default::default() },
        )
        .unwrap();
        let want_db = 20.0 * (7.0_f64 / 3.0).log10();
        assert!(
            ((r7.rms_spl_dba - r3.rms_spl_dba) - want_db).abs() < 1e-9,
            "Lorentz scaling diff={:.4} vs {want_db:.4}",
            r7.rms_spl_dba - r3.rms_spl_dba
        );
        assert!(r7.joule_power_w > 0.0 && r7.steady_state_temp_rise_k > 0.0);
    }

    /// Trapezoids of 1 kHz: 0.2 ms up, 0.1 ms flat, 0.2 ms down, then the opposite sign.
    fn tone(cycle_s: f64) -> Sequence {
        let wave = |a: f64| vec![(0.0, 0.0), (2e-4, a), (3e-4, a), (5e-4, 0.0)];
        let blocks = (0..(cycle_s / 5e-4).round() as usize)
            .map(|i| vlab_pulseq::seq::Block {
                duration: 5e-4,
                rf: None,
                gradients: [Some(i % 2), None, None],
                adc: None,
            })
            .collect();
        Sequence { gradients: vec![wave(0.02), wave(-0.02)], blocks, ..Default::default() }
    }

    /// The sound of a steady tone does not depend on how long the file lasts. At 150 s the samples
    /// were 1.14 ms apart: the tone folded to 126 Hz and 90.26 dBA, without hearing protection.
    #[test]
    fn a_long_cycle_sounds_as_loud_as_a_short_one() {
        let run = |s: f64| screen_acoustic_thermal(&tone(s), Default::default()).unwrap();
        // The whole-cycle spectrum of 0.5 s, as before the split into segments.
        let short = run(0.5);
        assert!((short.rms_spl_dba - 115.0477).abs() < 1e-3, "{short:?}");
        assert!((short.g_rms_mt_m[0] - 13.662).abs() < 1e-3, "{short:?}");
        for seconds in [6.0, 10.0, 50.0, 150.0] {
            let r = run(seconds);
            assert!((r.rms_spl_dba - short.rms_spl_dba).abs() < 0.01, "{seconds} s: {r:?}");
            assert!((r.dominant_freq_hz - 1000.0).abs() < 0.2, "{seconds} s: {r:?}");
            assert!((r.g_rms_mt_m[0] - short.g_rms_mt_m[0]).abs() < 0.02, "{seconds} s: {r:?}");
            assert!(r.hearing_protection_required);
        }
    }

    #[test]
    fn a_model_without_a_usable_number_is_refused() {
        let base = AcousticThermalModel::default();
        for bad in [
            AcousticThermalModel { ref_spl_db_at_10mt_m: f64::NAN, ..base },
            AcousticThermalModel { thermal_resistance_k_per_w: -1.0, ..base },
            AcousticThermalModel { max_temp_rise_k: f64::NAN, ..base },
            AcousticThermalModel { field_t: f64::INFINITY, ..base },
        ] {
            assert!(screen_acoustic_thermal(&tone(0.5), bad).is_err(), "{bad:?}");
        }
    }
}
