use super::{GradientModel, GradientModelKind};
use crate::{
    error::{Error, Kind},
    limits::JUMP_T_PER_M,
    seq::{Sequence, Waveform},
};
use serde::Deserialize;

/// Points this close to a block boundary lie on it.
const EDGE_S: f64 = 1e-9;

/// Gradient power amplifier electrical envelope specification (`V(t) = L dI/dt + R I(t)`).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradAmpSpec {
    /// Coil inductance per axis `[Lx, Ly, Lz]` in henries (e.g. `0.5e-3` H).
    pub inductance_h: [f64; 3],
    /// Coil + cable resistance per axis `[Rx, Ry, Rz]` in ohms (e.g. `0.15` Ohm).
    pub resistance_ohm: [f64; 3],
    /// Gradient efficiency per axis in `(T/m) / A` (e.g. `1.0e-4` T/m/A -> 80 mT/m at 800 A).
    pub sensitivity_t_m_per_a: [f64; 3],
    /// Maximum amplifier bus voltage per axis in volts (e.g. `2000.0` V).
    pub v_max_v: [f64; 3],
    /// Maximum amplifier peak current per axis in amperes (e.g. `900.0` A).
    pub i_max_a: [f64; 3],
}

/// Result of checking a Pulseq sequence against a [`GradAmpSpec`] electrical envelope.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradAmpReport {
    pub peak_voltage_v: [f64; 3],
    pub peak_current_a: [f64; 3],
    pub exceeded: bool,
    pub reasons: Vec<String>,
}

/// Screen a sequence against gradient power amplifier voltage (`|L dI/dt + R I| <= V_max`) and
/// current (`|I| <= I_max`) limits on all three axes.
///
/// An axis without a gradient, and the time before the first and after the last point of a
/// waveform, carry no current. A step between blocks, or from the end of the cycle to its start,
/// changes the current in no time and therefore needs an infinite voltage.
pub fn check_gradient_amplifier(
    seq: &Sequence,
    spec: &GradAmpSpec,
) -> Result<GradAmpReport, Error> {
    for a in 0..3 {
        if !(spec.inductance_h[a].is_finite()
            && spec.inductance_h[a] >= 0.0
            && spec.resistance_ohm[a].is_finite()
            && spec.resistance_ohm[a] >= 0.0
            && spec.sensitivity_t_m_per_a[a].is_finite()
            && spec.sensitivity_t_m_per_a[a] > 0.0
            && spec.v_max_v[a].is_finite()
            && spec.v_max_v[a] > 0.0
            && spec.i_max_a[a].is_finite()
            && spec.i_max_a[a] > 0.0)
        {
            return Err(Kind::Usage.error("GradAmpSpec values must be finite and positive"));
        }
    }
    let mut peak_v = [0.0_f64; 3];
    let mut peak_i = [0.0_f64; 3];
    for axis in 0..3 {
        // Amplitude on both sides of every block boundary; the cycle repeats.
        let ends = |blk: &crate::seq::Block| {
            let w = blk.gradients[axis].map_or(&[][..], |gid| &seq.gradients[gid][..]);
            let first = w.first().filter(|p| p.0 <= EDGE_S).map_or(0.0, |p| p.1);
            let last = w.last().filter(|p| p.0 >= blk.duration - EDGE_S).map_or(0.0, |p| p.1);
            let inner_first = w.first().map_or(0.0, |p| p.1) - first;
            let inner_last = w.last().map_or(0.0, |p| p.1) - last;
            (first, last, inner_first.abs().max(inner_last.abs()))
        };
        let mut before = seq.blocks.last().map_or(0.0, |b| ends(b).1);
        for blk in &seq.blocks {
            let (first, last, inside) = ends(blk);
            if (first - before).abs().max(inside) > JUMP_T_PER_M {
                peak_v[axis] = f64::INFINITY;
            }
            before = last;
        }
    }
    for blk in &seq.blocks {
        for axis in 0..3 {
            let Some(gid) = blk.gradients[axis] else { continue };
            let w = &seq.gradients[gid];
            let inv_eta = 1.0 / spec.sensitivity_t_m_per_a[axis];
            let l = spec.inductance_h[axis];
            let r = spec.resistance_ohm[axis];
            for &(_, g) in w {
                peak_i[axis] = peak_i[axis].max((g * inv_eta).abs());
            }
            for seg in w.windows(2) {
                let dt = seg[1].0 - seg[0].0;
                let i0 = seg[0].1 * inv_eta;
                let i1 = seg[1].1 * inv_eta;
                if dt > 1e-12 {
                    let di_dt = (i1 - i0) / dt;
                    let v0 = (l * di_dt + r * i0).abs();
                    let v1 = (l * di_dt + r * i1).abs();
                    peak_v[axis] = peak_v[axis].max(v0).max(v1);
                } else if (i1 - i0).abs() > 1e-9 {
                    peak_v[axis] = f64::INFINITY;
                }
            }
        }
    }
    let mut reasons = Vec::new();
    for (axis, name) in ["x", "y", "z"].into_iter().enumerate() {
        if peak_v[axis] > spec.v_max_v[axis] * (1.0 + 1e-6) {
            reasons.push(format!(
                "gradient amplifier voltage on {name} ({:.1} V) exceeds limit ({:.1} V)",
                peak_v[axis], spec.v_max_v[axis]
            ));
        }
        if peak_i[axis] > spec.i_max_a[axis] * (1.0 + 1e-6) {
            reasons.push(format!(
                "gradient amplifier current on {name} ({:.1} A) exceeds limit ({:.1} A)",
                peak_i[axis], spec.i_max_a[axis]
            ));
        }
    }
    Ok(GradAmpReport {
        peak_voltage_v: peak_v,
        peak_current_a: peak_i,
        exceeded: !reasons.is_empty(),
        reasons,
    })
}

impl GradientModel {
    /// Regularized frequency-domain GIRF pre-emphasis (`H_pre(f) = H*(f) / (|H(f)|^2 + reg_lambda)`
    /// per axis): returns a pre-distorted sequence whose output under `self.apply(...)` closely
    /// tracks the nominal target sequence.
    pub fn preemphasize(&self, seq: &Sequence, reg_lambda: f64) -> Result<Sequence, Error> {
        self.validate()?;
        if !reg_lambda.is_finite() || reg_lambda <= 0.0 {
            return Err(Kind::Usage.error("preemphasize reg_lambda must be finite and > 0"));
        }
        let dt = self.raster_s.unwrap_or_else(|| {
            seq.definitions
                .get("GradientRasterTime")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(10e-6)
        });
        let n_freq = 512usize;
        let f_nyq = 0.5 / dt;
        let freqs: Vec<f64> =
            (0..n_freq).map(|k| f_nyq * (k as f64) / ((n_freq - 1) as f64)).collect();
        let mut linear = vec![vec![vec![[0.0_f64; 2]; n_freq]; 3]; 3];
        for (fi, &f) in freqs.iter().enumerate() {
            let h_diag: [[f64; 2]; 3] = if let Some((h_mat, _)) = self.analytic_response(f) {
                [h_mat[0][0], h_mat[1][1], h_mat[2][2]]
            } else if let GradientModelKind::Tabulated { frequencies_hz, linear: tab, .. } =
                &self.kind
            {
                let idx = frequencies_hz.partition_point(|&x| x <= f).saturating_sub(1);
                let i0 = idx.min(frequencies_hz.len().saturating_sub(2));
                let i1 = i0 + 1;
                let u = ((f - frequencies_hz[i0]) / (frequencies_hz[i1] - frequencies_hz[i0]))
                    .clamp(0.0, 1.0);
                std::array::from_fn(|a| {
                    let p0 = tab[a][a][i0];
                    let p1 = tab[a][a][i1];
                    [p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1])]
                })
            } else {
                [[1.0, 0.0]; 3]
            };
            // Regularized Tikhonov inverse per frequency bin (handles self-axis & phase delay).
            for (a, &[hr, hi]) in h_diag.iter().enumerate() {
                let denom = hr * hr + hi * hi + reg_lambda;
                linear[a][a][fi] = [hr / denom, -hi / denom];
            }
        }
        let inv_model = GradientModel {
            name: format!("{}-preemphasis", self.name),
            source: self.source.clone(),
            raster_s: Some(dt),
            steady_state: self.steady_state,
            thermal_drift: None,
            kind: GradientModelKind::Tabulated {
                frequencies_hz: freqs,
                linear,
                b0_hz_per_t_per_m: None,
            },
        };
        inv_model.apply(seq)
    }
}

/// Integrates a piecewise-linear B0 waveform (in Hz) over `[a, b]` to obtain phase in cycles.
pub fn b0_integral_cycles(w: &Waveform, a: f64, b: f64) -> f64 {
    if w.len() < 2 || b <= a {
        return 0.0;
    }
    let mut sum = 0.0;
    let first = w.partition_point(|p| p.0 < a).saturating_sub(1);
    for p in w[first..].windows(2).take_while(|p| p[0].0 < b) {
        let ((t0, f0), (t1, f1)) = (p[0], p[1]);
        let (from, to) = (a.max(t0), b.min(t1));
        if to > from && t1 > t0 {
            let slope = (f1 - f0) / (t1 - t0);
            let fa = f0 + slope * (from - t0);
            let fb = f0 + slope * (to - t0);
            sum += 0.5 * (fa + fb) * (to - from);
        }
    }
    sum
}
