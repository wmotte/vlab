//! Gradient Impulse Response Function (GIRF) and eddy-current distortion models.
//!
//! Maps nominal 3-axis Pulseq gradient waveforms to actual physical gradients
//! (linear self- and cross-axis terms, delays, low-pass bandwidth, multi-exponential
//! eddy currents, or a tabulated complex frequency-domain GIRF) plus spatially
//! uniform zeroth-order B0 eddy currents `b0(t)` in Hz.
//!
//! References:
//! - Vannesjo et al. (2010, ISMRM #618; 2013, MRM 69:583-593, doi:10.1002/mrm.24263)
//! - Bruijnen et al. (2020, MRM 84:115-127, doi:10.1002/mrm.28097)
//! - Scholten et al. (2023, MRM 89:1644-1659, doi:10.1002/mrm.29523)

mod amp;
mod parametric;
mod tabulated;
mod waveform;
pub use crate::seq::eval_waveform as eval_wave;
pub use amp::{GradAmpReport, GradAmpSpec, b0_integral_cycles, check_gradient_amplifier};
use parametric::apply_parametric;
use tabulated::apply_tabulated;
pub use waveform::combine_waveforms;
use waveform::{ParametricSpec, SequenceTimeline, TabulatedSpec, slice_global_waveform};

use crate::{
    error::{Error, Kind},
    seq::{Sequence, Waveform},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    f64::consts::TAU,
    hash::{Hash, Hasher},
};

/// Maximum number of raster points per cycle in GIRF application (guards memory).
pub(super) const MAX_RASTER_SAMPLES: usize = 1 << 22;

/// Complex transfer matrix `(H_linear[to][from], H_b0[from])` at one frequency.
pub type AnalyticResponse = ([[[f64; 2]; 3]; 3], [[f64; 2]; 3]);

/// Global timeline `(times, g_actual[3], b0_eddy_hz)`.
pub(super) type DistortedTimeline = (Vec<f64>, [Vec<f64>; 3], Vec<f64>);

/// Slow thermal gradient-coil and main-field drift during extended acquisitions (e.g. EPI trains).
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalDrift {
    /// Elapsed scan time at the start of the cycle, in seconds.
    #[serde(default)]
    pub start_time_s: f64,
    /// Static initial uniform B0 offset at `t = 0`, in Hz.
    #[serde(default)]
    pub b0_offset_hz: f64,
    /// Linear uniform B0 frequency drift rate, in Hz/s.
    #[serde(default)]
    pub b0_hz_per_s: f64,
    /// Per-axis fractional gradient gain drift rate in `1/s`:
    /// `g_act[a](t) *= 1 + grad_gain_per_s[a] * (start_time_s + t)`.
    #[serde(default)]
    pub grad_gain_per_s: [f64; 3],
    /// Per-axis linear gradient offset drift rate in `(T/m)/s`:
    /// `g_act[a](t) += grad_offset_t_per_m_per_s[a] * (start_time_s + t)`.
    #[serde(default)]
    pub grad_offset_t_per_m_per_s: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct GradientModel {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub source: String,
    /// Output raster time in seconds. Defaults to the sequence's GradientRasterTime (or 10 us).
    pub raster_s: Option<f64>,
    /// If true, evaluate the periodic steady state of repeating cycles; if false, start from rest.
    #[serde(default)]
    pub steady_state: bool,
    /// Optional slow thermal B0 and gradient drift superimposed after linear GIRF distortion.
    #[serde(default)]
    pub thermal_drift: Option<ThermalDrift>,
    #[serde(flatten)]
    pub kind: GradientModelKind,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum GradientModelKind {
    /// Causal time-domain model: per-axis scale, delay, first-order low-pass filter,
    /// multi-exponential linear self/cross eddy currents, and zeroth-order B0 eddy currents.
    Parametric {
        /// Multiplicative gain factor per axis [x, y, z] (default [1, 1, 1]).
        #[serde(default = "default_scale")]
        scale: [f64; 3],
        /// Pure gradient delay per axis [x, y, z] in seconds (positive delays the output).
        #[serde(default)]
        delay_s: [f64; 3],
        /// Optional first-order low-pass -3 dB cutoff frequency per axis in Hz.
        #[serde(default)]
        lowpass_hz: [Option<f64>; 3],
        /// Multi-exponential linear eddy-current terms:
        /// subtracts `amplitude * int_{-inf}^t g'_from(u) exp(-(t-u)/tau) du` from `to_axis`.
        #[serde(default)]
        eddy_linear: Vec<LinearEddy>,
        /// Multi-exponential zeroth-order B0 eddy currents:
        /// adds `hz_per_t_per_m * int_{-inf}^t g'_from(u) exp(-(t-u)/tau) du` to `b0(t)` (Hz).
        #[serde(default)]
        eddy_b0: Vec<B0Eddy>,
    },
    /// Tabulated complex frequency-domain GIRF H_linear[to][from](f) and optional
    /// H_b0[from](f) in Hz/(T/m), evaluated via zero-padded FFT convolution.
    Tabulated {
        /// Strictly increasing non-negative frequencies in Hz, starting at 0 Hz.
        frequencies_hz: Vec<f64>,
        /// 3 x 3 x N_f complex transfer functions `[re, im]` (dimensionless).
        linear: Vec<Vec<Vec<[f64; 2]>>>,
        /// Optional 3 x N_f complex B0 transfer functions `[re, im]` in Hz / (T/m).
        b0_hz_per_t_per_m: Option<Vec<Vec<[f64; 2]>>>,
    },
}

fn default_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearEddy {
    /// Source gradient axis (0 = x, 1 = y, 2 = z).
    pub from_axis: usize,
    /// Target gradient axis (0 = x, 1 = y, 2 = z).
    pub to_axis: usize,
    /// Fractional eddy-current amplitude (positive opposes the step per Lenz's law).
    pub amplitude: f64,
    /// Exponential decay time constant in seconds.
    pub tau_s: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct B0Eddy {
    /// Source gradient axis (0 = x, 1 = y, 2 = z).
    pub from_axis: usize,
    /// B0 shift per unit gradient step, in Hz / (T/m).
    pub hz_per_t_per_m: f64,
    /// Exponential decay time constant in seconds.
    pub tau_s: f64,
}

impl GradientModel {
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(dt) = self.raster_s
            && (!dt.is_finite() || dt <= 0.0)
        {
            return Err(Kind::Usage.error("GIRF raster_s must be positive and finite"));
        }
        if let Some(td) = self.thermal_drift
            && (!td.start_time_s.is_finite()
                || !td.b0_offset_hz.is_finite()
                || !td.b0_hz_per_s.is_finite()
                || !td.grad_gain_per_s.iter().all(|v| v.is_finite())
                || !td.grad_offset_t_per_m_per_s.iter().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error("GIRF thermal_drift parameters must be finite"));
        }
        match &self.kind {
            GradientModelKind::Parametric { scale, delay_s, lowpass_hz, eddy_linear, eddy_b0 } => {
                if !scale.iter().all(|v| v.is_finite()) || !delay_s.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error("GIRF scale and delay_s must be finite"));
                }
                for f in lowpass_hz.iter().flatten() {
                    if !f.is_finite() || *f <= 0.0 {
                        return Err(
                            Kind::Usage.error("GIRF lowpass_hz must be positive and finite")
                        );
                    }
                }
                for e in eddy_linear {
                    if e.from_axis > 2
                        || e.to_axis > 2
                        || !e.amplitude.is_finite()
                        || !e.tau_s.is_finite()
                        || e.tau_s <= 0.0
                    {
                        return Err(Kind::Usage
                            .error("invalid linear eddy term: axes must be 0..=2, tau_s > 0"));
                    }
                }
                for e in eddy_b0 {
                    if e.from_axis > 2
                        || !e.hz_per_t_per_m.is_finite()
                        || !e.tau_s.is_finite()
                        || e.tau_s <= 0.0
                    {
                        return Err(Kind::Usage
                            .error("invalid B0 eddy term: from_axis must be 0..=2, tau_s > 0"));
                    }
                }
            }
            GradientModelKind::Tabulated { frequencies_hz, linear, b0_hz_per_t_per_m } => {
                let nf = frequencies_hz.len();
                if nf < 2
                    || !frequencies_hz.iter().all(|f| f.is_finite())
                    || frequencies_hz[0].abs() > 1e-9
                    || frequencies_hz.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(Kind::Usage.error(
                        "tabulated GIRF frequencies_hz must be strictly increasing from 0 Hz",
                    ));
                }
                if linear.len() != 3
                    || linear.iter().any(|row| {
                        row.len() != 3
                            || row.iter().any(|h| {
                                h.len() != nf
                                    || !h.iter().all(|c| c[0].is_finite() && c[1].is_finite())
                            })
                    })
                {
                    return Err(Kind::Usage.error(
                        "tabulated GIRF linear must have shape 3 x 3 x len(frequencies_hz)",
                    ));
                }
                if let Some(b0) = b0_hz_per_t_per_m
                    && (b0.len() != 3
                        || b0.iter().any(|h| {
                            h.len() != nf || !h.iter().all(|c| c[0].is_finite() && c[1].is_finite())
                        }))
                {
                    return Err(Kind::Usage.error(
                        "tabulated GIRF b0_hz_per_t_per_m must have shape 3 x len(frequencies_hz)",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluates the exact analytic frequency response H_linear[to][from](f) and H_b0[from](f)
    /// for a parametric model at frequency `f_hz` (useful for verification and diagnostics).
    pub fn analytic_response(&self, f_hz: f64) -> Option<AnalyticResponse> {
        let GradientModelKind::Parametric { scale, delay_s, lowpass_hz, eddy_linear, eddy_b0 } =
            &self.kind
        else {
            return None;
        };
        let w = TAU * f_hz;
        let mut h = [[[0.0; 2]; 3]; 3];
        let mut h0 = [[0.0; 2]; 3];
        for a in 0..3 {
            let (s, c) = (-w * delay_s[a]).sin_cos();
            let mut val = [scale[a] * c, scale[a] * s];
            if let Some(fc) = lowpass_hz[a] {
                let tau = 1.0 / (TAU * fc);
                let wt = w * tau;
                let denom = 1.0 + wt * wt;
                // val / (1 + i w tau) = val * (1 - i w tau) / (1 + (w tau)^2)
                val = [(val[0] + val[1] * wt) / denom, (val[1] - val[0] * wt) / denom];
            }
            h[a][a] = val;
        }
        for e in eddy_linear {
            let wt = w * e.tau_s;
            let denom = 1.0 + wt * wt;
            // -alpha * (i w tau) / (1 + i w tau) = -alpha * ( (w tau)^2 + i w tau ) / denom
            h[e.to_axis][e.from_axis][0] -= e.amplitude * (wt * wt) / denom;
            h[e.to_axis][e.from_axis][1] -= e.amplitude * wt / denom;
        }
        for e in eddy_b0 {
            let wt = w * e.tau_s;
            let denom = 1.0 + wt * wt;
            h0[e.from_axis][0] += e.hz_per_t_per_m * (wt * wt) / denom;
            h0[e.from_axis][1] += e.hz_per_t_per_m * wt / denom;
        }
        Some((h, h0))
    }

    /// Applies the gradient distortion and zeroth-order B0 eddy currents to a Pulseq sequence.
    /// Existing `seq.b0_offsets` (if any) are preserved and summed with the new B0 eddy field.
    pub fn apply(&self, seq: &Sequence) -> Result<Sequence, Error> {
        self.validate()?;
        let cycle = seq.duration();
        if !cycle.is_finite() || cycle <= 0.0 {
            return Err(Kind::Refused.error("sequence duration must be positive and finite"));
        }
        let dt = self.raster_s.unwrap_or_else(|| {
            seq.definitions
                .get("GradientRasterTime")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(10e-6)
        });
        let n_steps = ((cycle / dt).round() as usize).max(1);
        if n_steps > MAX_RASTER_SAMPLES {
            return Err(Kind::Refused.error("sequence too long for GIRF rasterization"));
        }

        // Build global timeline knots containing block boundaries and uniform raster points.
        let mut block_starts = Vec::with_capacity(seq.blocks.len() + 1);
        let mut acc = 0.0;
        block_starts.push(0.0);
        for b in &seq.blocks {
            acc += b.duration;
            block_starts.push(acc);
        }

        let tl = SequenceTimeline {
            seq,
            block_starts: &block_starts,
            cycle,
            dt,
            steady_state: self.steady_state,
        };
        let (times, mut g_act, mut b0_eddy) = match &self.kind {
            GradientModelKind::Parametric { scale, delay_s, lowpass_hz, eddy_linear, eddy_b0 } => {
                apply_parametric(
                    &tl,
                    &ParametricSpec {
                        scale: *scale,
                        delay_s: *delay_s,
                        lowpass_hz: *lowpass_hz,
                        eddy_linear,
                        eddy_b0,
                    },
                )?
            }
            GradientModelKind::Tabulated { frequencies_hz, linear, b0_hz_per_t_per_m } => {
                apply_tabulated(
                    &tl,
                    &TabulatedSpec {
                        frequencies_hz,
                        linear,
                        b0_resp: b0_hz_per_t_per_m.as_deref(),
                    },
                )?
            }
        };

        if let Some(td) = self.thermal_drift {
            let has_b0_drift = td.b0_offset_hz != 0.0 || td.b0_hz_per_s != 0.0;
            if has_b0_drift && b0_eddy.is_empty() {
                b0_eddy = vec![0.0; times.len()];
            }
            for (i, &t) in times.iter().enumerate() {
                let elapsed = td.start_time_s + t;
                if has_b0_drift {
                    b0_eddy[i] += td.b0_offset_hz + td.b0_hz_per_s * elapsed;
                }
                for axis in 0..3 {
                    let gain = 1.0 + td.grad_gain_per_s[axis] * elapsed;
                    if gain <= 0.0 {
                        return Err(Kind::Refused.error(
                            "GIRF thermal_drift grad_gain_per_s drove gradient gain non-positive",
                        ));
                    }
                    g_act[axis][i] =
                        g_act[axis][i] * gain + td.grad_offset_t_per_m_per_s[axis] * elapsed;
                }
            }
        }

        // Slice the global distorted waveforms back into per-block waveforms, deduplicating
        // bit-identical distorted shapes across repeating blocks (e.g. MP-RAGE / EPI trains).
        let mut out = seq.clone();
        if out.nominal_gradients.is_none() {
            out.nominal_gradients =
                Some((seq.gradients.clone(), seq.blocks.iter().map(|b| b.gradients).collect()));
        }
        out.gradients.clear();
        let mut grad_dedup: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut intern_grad = |gradients: &mut Vec<Waveform>, wave: Waveform| -> usize {
            // Quantize to 1 ps / 1 pT/m so 1-ULP subtraction drift in `t - t0` across
            // repeating blocks still deduplicates identical waveforms cleanly.
            let quant = |x: f64| (x * 1e12).round() as i64;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            wave.len().hash(&mut h);
            for &(t, v) in &wave {
                quant(t).hash(&mut h);
                quant(v).hash(&mut h);
            }
            let key = h.finish();
            if let Some(bucket) = grad_dedup.get(&key) {
                for &idx in bucket {
                    let prev = &gradients[idx];
                    if prev.len() == wave.len()
                        && prev
                            .iter()
                            .zip(&wave)
                            .all(|(a, b)| (a.0 - b.0).abs() <= 1e-12 && (a.1 - b.1).abs() <= 1e-12)
                    {
                        return idx;
                    }
                }
            }
            let id = gradients.len();
            gradients.push(wave);
            grad_dedup.entry(key).or_default().push(id);
            id
        };
        let mut new_b0: Vec<Option<Waveform>> = Vec::with_capacity(seq.blocks.len());
        let has_b0 = b0_eddy.iter().any(|v| v.abs() > 1e-12);

        for (bi, block) in out.blocks.iter_mut().enumerate() {
            let t0 = block_starts[bi];
            let t1 = block_starts[bi + 1];
            for axis in 0..3 {
                let wave = slice_global_waveform(&times, &g_act[axis], t0, t1);
                if wave.iter().any(|p| p.1.abs() > 1e-12) {
                    let id = intern_grad(&mut out.gradients, wave);
                    block.gradients[axis] = Some(id);
                } else {
                    block.gradients[axis] = None;
                }
            }
            let existing = seq.b0_offset(bi);
            let eddy_wave = if has_b0 {
                let w = slice_global_waveform(&times, &b0_eddy, t0, t1);
                w.iter().any(|p| p.1.abs() > 1e-12).then_some(w)
            } else {
                None
            };
            new_b0.push(combine_waveforms(existing, eddy_wave.as_ref()));
        }
        out.b0_offsets = if new_b0.iter().any(Option::is_some) { new_b0 } else { Vec::new() };
        Ok(out)
    }
}

#[cfg(test)]
mod thermal_drift_tests {
    use super::*;

    #[test]
    fn thermal_drift_applies_exact_b0_and_gradient_drift_over_elapsed_time() {
        // 10 ms trapezoid on X: 0.1 ms rise, 9.8 ms flat at 20 mT/m, 0.1 ms fall.
        let g_hz_m = 0.02 * vlab_primitives::GAMMA_HZ_PER_T;
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n\
             [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\n\
             RadiofrequencyRasterTime 1e-06\nAdcRasterTime 1e-07\n\n\
             [BLOCKS]\n1 1000 0 1 0 0 0 0\n\n\
             [TRAP]\n1 {g_hz_m:.6} 100 9800 100 0\n"
        );
        let seq = crate::seq::parse(&text, 7.0).unwrap();
        let model = GradientModel {
            name: "thermal-drift-test".into(),
            source: "unit-test".into(),
            raster_s: Some(1e-3),
            steady_state: false,
            thermal_drift: Some(ThermalDrift {
                start_time_s: 10.0,
                b0_offset_hz: 5.0,
                b0_hz_per_s: 2.0,
                grad_gain_per_s: [0.005, 0.0, 0.0],
                grad_offset_t_per_m_per_s: [1e-5, 0.0, 0.0],
            }),
            kind: GradientModelKind::Parametric {
                scale: [1.0, 1.0, 1.0],
                delay_s: [0.0, 0.0, 0.0],
                lowpass_hz: [None, None, None],
                eddy_linear: Vec::new(),
                eddy_b0: Vec::new(),
            },
        };
        let out = model.apply(&seq).unwrap();
        let b0 = out.b0_offset(0).expect("b0 drift waveform present");
        // At t = 0 (elapsed = 10 s): B0 = 5 + 2*10 = 25 Hz; at t = 0.01 s: 25.02 Hz.
        assert!((eval_wave(b0, 0.0) - 25.0).abs() < 1e-9);
        assert!((eval_wave(b0, 0.010) - 25.02).abs() < 1e-9);
        let gx = &out.gradients[out.blocks[0].gradients[0].unwrap()];
        // At t = 0.005 s (flat top, elapsed = 10.005 s):
        // g = 0.02 * (1 + 0.005 * 10.005) + 1e-5 * 10.005 = 0.02110055 T/m.
        let expected = 0.02 * (1.0 + 0.005 * 10.005) + 1e-5 * 10.005;
        assert!((eval_wave(gx, 0.005) - expected).abs() < 1e-9);
        // Adversarial: non-positive gradient gain rejected.
        let mut bad = model;
        bad.thermal_drift.as_mut().unwrap().grad_gain_per_s[0] = -0.2;
        assert!(bad.apply(&seq).is_err());
    }
}
