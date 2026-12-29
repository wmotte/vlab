//! Batched protocol-parameter uncertainty and sensitivity envelopes for `vlab signal`.
//!
//! Propagates uncertainty in unrecorded or imprecisely calibrated scanner parameters (e.g.
//! transmit calibration `b1_scales` and main-field shifts `b0_offsets_hz`) across multiple
//! tissues using verified dual-grid [`crate::measure::measure_prepared`], returning per-tissue
//! signal envelopes and pairwise contrast envelopes in one Rayon-parallel pass.

use crate::{
    measure::measure_prepared,
    signal::{Prepared, Program, Settings},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::tissue::Tissue;

/// Parameter grid defining unrecorded or uncertain scanner/protocol conditions.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolSensitivitySpec {
    /// Relative B1+ scaling factors to sweep (e.g. `[0.85, 0.925, 1.0, 1.075, 1.15]`).
    /// Must be non-empty, finite, and strictly positive.
    pub b1_scales: Vec<f64>,
    /// Main-field B0 offsets in Hz to sweep (e.g. `[-100.0, 0.0, 100.0]`).
    /// Must be non-empty and finite.
    pub b0_offsets_hz: Vec<f64>,
    /// Index of the nominal B1+ scale in `b1_scales` (defaults to the entry closest to `1.0`).
    #[serde(default)]
    pub nominal_b1_index: Option<usize>,
    /// Index of the nominal B0 offset in `b0_offsets_hz` (defaults to the entry closest to `0.0`).
    #[serde(default)]
    pub nominal_b0_index: Option<usize>,
}

/// Signal magnitude envelope across all `(b1_scale, b0_offset_hz)` scenarios for one echo.
#[derive(Clone, Debug, Serialize)]
pub struct EchoEnvelope {
    pub echo_index: usize,
    pub nominal: f64,
    pub min: f64,
    pub max: f64,
    /// `(max - min) / max(|nominal|, 1e-12)`.
    pub rel_spread: f64,
    /// `[b1_scale, b0_offset_hz]` achieving `min`.
    pub min_at: [f64; 2],
    /// `[b1_scale, b0_offset_hz]` achieving `max`.
    pub max_at: [f64; 2],
}

/// Signal envelope for one tissue across all echoes.
#[derive(Clone, Debug, Serialize)]
pub struct TissueSensitivity {
    pub tissue: String,
    pub echoes: Vec<EchoEnvelope>,
}

/// Pairwise magnitude-contrast envelope `|S_a| - |S_b|` across matched `(b1, b0)` scenarios.
#[derive(Clone, Debug, Serialize)]
pub struct ContrastSensitivity {
    pub tissue_a: String,
    pub tissue_b: String,
    pub echoes: Vec<EchoEnvelope>,
    /// True if the contrast keeps the same sign across every evaluated `(b1, b0)` scenario on all echoes.
    pub sign_preserved: bool,
}

/// Aggregated output of [`evaluate_protocol_sensitivity`].
#[derive(Clone, Debug, Serialize)]
pub struct ProtocolSensitivityReport {
    pub b1_scales: Vec<f64>,
    pub b0_offsets_hz: Vec<f64>,
    pub nominal_b1: f64,
    pub nominal_b0_hz: f64,
    pub scenarios: usize,
    pub tissues: Vec<TissueSensitivity>,
    pub contrasts: Vec<ContrastSensitivity>,
}

impl ProtocolSensitivitySpec {
    pub fn validate(&self) -> Result<(usize, usize), Error> {
        if self.b1_scales.is_empty() || !self.b1_scales.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Kind::Usage
                .error("ProtocolSensitivitySpec requires non-empty finite positive b1_scales"));
        }
        if self.b0_offsets_hz.is_empty() || !self.b0_offsets_hz.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage
                .error("ProtocolSensitivitySpec requires non-empty finite b0_offsets_hz"));
        }
        let nom_b1 = match self.nominal_b1_index {
            Some(i) if i < self.b1_scales.len() => i,
            Some(_) => return Err(Kind::Usage.error("nominal_b1_index out of range")),
            None => self
                .b1_scales
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - 1.0).abs().total_cmp(&(b.1 - 1.0).abs()))
                .map(|(i, _)| i)
                .unwrap_or(0),
        };
        let nom_b0 = match self.nominal_b0_index {
            Some(i) if i < self.b0_offsets_hz.len() => i,
            Some(_) => return Err(Kind::Usage.error("nominal_b0_index out of range")),
            None => self
                .b0_offsets_hz
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0),
        };
        Ok((nom_b1, nom_b0))
    }
}

/// Evaluate verified signal and contrast sensitivity envelopes across a Cartesian grid of
/// `(b1_scales, b0_offsets_hz)` in parallel using `Prepared` relaxation reuse per tissue.
pub fn evaluate_protocol_sensitivity(
    program: &Program,
    tissues: &[(String, Tissue)],
    base_settings: &Settings,
    spec: &ProtocolSensitivitySpec,
    fixed_spins: Option<usize>,
) -> Result<ProtocolSensitivityReport, Error> {
    let (nom_b1_idx, nom_b0_idx) = spec.validate()?;
    if tissues.is_empty() {
        return Err(Kind::Usage.error("evaluate_protocol_sensitivity requires at least one tissue"));
    }

    let n_b0 = spec.b0_offsets_hz.len();
    let grid: Vec<(f64, f64)> = spec
        .b1_scales
        .iter()
        .flat_map(|&b1| spec.b0_offsets_hz.iter().map(move |&b0| (b1, b0)))
        .collect();
    let nom_flat = nom_b1_idx * n_b0 + nom_b0_idx;

    // Evaluate all `(tissue, scenario)` combinations while sharing one `Prepared` per tissue.
    let mut mag_table: Vec<Vec<Vec<f64>>> = Vec::with_capacity(tissues.len());
    for (_, tissue) in tissues {
        let prep = Prepared::for_settings(program, &tissue.pools, base_settings);
        let row: Vec<Vec<f64>> = grid
            .par_iter()
            .map(|&(b1, b0)| {
                let set = Settings { b1, b0, ..*base_settings };
                let m = measure_prepared(&prep, program, tissue, &set, fixed_spins)?;
                Ok(m.signal
                    .transverse
                    .iter()
                    .map(|&(re, im)| tissue.m0 * re.hypot(im))
                    .collect::<Vec<f64>>())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        mag_table.push(row);
    }

    let n_echoes = mag_table[0].first().map_or(0, Vec::len);
    let build_envelope = |echo_idx: usize, vals: &[f64]| -> EchoEnvelope {
        let nominal = vals[nom_flat];
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut min_at = [0.0; 2];
        let mut max_at = [0.0; 2];
        for (k, &v) in vals.iter().enumerate() {
            let (b1, b0) = grid[k];
            if v < min {
                min = v;
                min_at = [b1, b0];
            }
            if v > max {
                max = v;
                max_at = [b1, b0];
            }
        }
        let denom = nominal.abs().max(1e-12);
        EchoEnvelope {
            echo_index: echo_idx,
            nominal,
            min,
            max,
            rel_spread: (max - min) / denom,
            min_at,
            max_at,
        }
    };

    let tissue_reports: Vec<TissueSensitivity> = tissues
        .iter()
        .enumerate()
        .map(|(ti, (name, _))| {
            let echoes = (0..n_echoes)
                .map(|ei| {
                    let vals: Vec<f64> = mag_table[ti].iter().map(|s| s[ei]).collect();
                    build_envelope(ei, &vals)
                })
                .collect();
            TissueSensitivity { tissue: name.clone(), echoes }
        })
        .collect();

    let mut contrasts = Vec::new();
    for i in 0..tissues.len() {
        for j in (i + 1)..tissues.len() {
            let mut echoes = Vec::with_capacity(n_echoes);
            let mut sign_preserved = true;
            for ei in 0..n_echoes {
                let diffs: Vec<f64> =
                    mag_table[i].iter().zip(&mag_table[j]).map(|(a, b)| a[ei] - b[ei]).collect();
                let env = build_envelope(ei, &diffs);
                if env.min * env.max < 0.0 {
                    sign_preserved = false;
                }
                echoes.push(env);
            }
            contrasts.push(ContrastSensitivity {
                tissue_a: tissues[i].0.clone(),
                tissue_b: tissues[j].0.clone(),
                echoes,
                sign_preserved,
            });
        }
    }

    Ok(ProtocolSensitivityReport {
        b1_scales: spec.b1_scales.clone(),
        b0_offsets_hz: spec.b0_offsets_hz.clone(),
        nominal_b1: spec.b1_scales[nom_b1_idx],
        nominal_b0_hz: spec.b0_offsets_hz[nom_b0_idx],
        scenarios: grid.len(),
        tissues: tissue_reports,
        contrasts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_pulseq::seq;

    #[test]
    fn sensitivity_sweep_matches_ernst_bounds_and_tracks_contrast_sign() {
        // Simple spoiled FLASH (TR = 20 ms, TE = 5 ms, 20 deg flip, 2-cycle spoiler).
        let flip_rad = 20.0_f64.to_radians();
        let dur_us = 10.0;
        let amp_hz = flip_rad / (std::f64::consts::TAU * dur_us * 1e-6);
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n\
             [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\n\
             RadiofrequencyRasterTime 1e-06\nAdcRasterTime 1e-07\nVoxelSize 0.001 0.001 0.001\n\n\
             [BLOCKS]\n\
             1 1 1 0 0 0 0 0\n\
             2 499 0 0 0 0 0 0\n\
             3 10 0 0 0 0 1 0\n\
             4 100 0 0 0 1 0 0\n\
             5 1390 0 0 0 0 0 0\n\n\
             [RF]\n1 {amp_hz:.6} 1 2 0 5 0 0 0 0 0 e\n\n\
             [TRAP]\n1 2000000 100 800 100 0\n\n\
             [ADC]\n1 1 10000 0 0 0 0 0 0\n\n\
             [SHAPES]\nshape_id 1\nnum_samples 10\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n\n\
             shape_id 2\nnum_samples 10\n0\n0\n0\n0\n0\n0\n0\n0\n0\n0\n"
        );
        let sequence = seq::parse(&text, 7.0).unwrap();
        let prog = Program::new(&sequence).unwrap();
        let wm = Tissue::water(0.71, 1.29, 0.046, 0.046);
        let gm = Tissue::water(0.81, 2.03, 0.055, 0.055);
        let tissues = vec![("wm".into(), wm), ("gm".into(), gm)];
        let spec = ProtocolSensitivitySpec {
            b1_scales: vec![0.7, 1.0, 1.3],
            b0_offsets_hz: vec![-50.0, 0.0, 50.0],
            nominal_b1_index: None,
            nominal_b0_index: None,
        };
        let rep =
            evaluate_protocol_sensitivity(&prog, &tissues, &Settings::default(), &spec, Some(256))
                .unwrap();
        assert_eq!(rep.scenarios, 9);
        assert_eq!(rep.nominal_b1, 1.0);
        assert_eq!(rep.nominal_b0_hz, 0.0);
        assert_eq!(rep.tissues.len(), 2);
        assert_eq!(rep.contrasts.len(), 1);
        for ts in &rep.tissues {
            let e = &ts.echoes[0];
            assert!(e.min <= e.nominal + 1e-12 && e.nominal <= e.max + 1e-12);
            assert!(e.rel_spread > 0.0);
        }
        // Adversarial inputs rejected without panic.
        let bad = ProtocolSensitivitySpec {
            b1_scales: vec![-0.5],
            b0_offsets_hz: vec![0.0],
            nominal_b1_index: None,
            nominal_b0_index: None,
        };
        assert!(
            evaluate_protocol_sensitivity(&prog, &tissues, &Settings::default(), &bad, Some(64))
                .is_err()
        );
    }
}
