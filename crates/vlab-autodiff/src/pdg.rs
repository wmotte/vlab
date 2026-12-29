//! Bounded design of a shared train across tissue and field settings.
use crate::{Objective, ObjectiveEval, OptimConfig, OptimResult, optimize};
use serde::Deserialize;
use std::collections::HashSet;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::tissue::Tissue;
use vlab_solvers::pdg::{PdgSettings, Prepared};

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Control {
    Scale,
    PhaseRad,
    Seconds,
    Kx,
    Ky,
    Kz,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    pub control: Control,
    pub index: usize,
    pub lower: f64,
    pub upper: f64,
}
impl Variable {
    fn slot<'a>(&self, rf: &'a mut [[f64; 2]], free: &'a mut [[f64; 4]]) -> Option<&'a mut f64> {
        use Control::*;
        let i = self.index;
        match self.control {
            Scale => Some(&mut rf.get_mut(i)?[0]),
            PhaseRad => Some(&mut rf.get_mut(i)?[1]),
            Seconds => Some(&mut free.get_mut(i)?[0]),
            Kx => Some(&mut free.get_mut(i)?[1]),
            Ky => Some(&mut free.get_mut(i)?[2]),
            Kz => Some(&mut free.get_mut(i)?[3]),
        }
    }
}

pub struct Case {
    pub settings: PdgSettings,
    pub tissue: Tissue,
    pub coefficient: f64,
}

#[derive(Default, Clone)]
pub struct Controls {
    pub rf: Vec<[f64; 2]>,
    pub free: Vec<[f64; 4]>,
}

pub struct Problem<'a> {
    pub prepared: &'a Prepared,
    pub cases: &'a [Case],
    pub weights: &'a [[f64; 2]],
    pub variables: &'a [Variable],
    pub start: Controls,
}

impl Problem<'_> {
    // Normalise to the unit box so that seconds and cycles/m can be varied together.
    pub fn solve(&self, config: &OptimConfig) -> Result<(Controls, OptimResult), Error> {
        self.check()?;
        let mut controls = self.start.clone();
        let mut seen = HashSet::new();
        let durations: Vec<_> = self.prepared.intervals().map(|x| x.duration_s).collect();
        let mut initial = Vec::with_capacity(self.dim());
        for v in self.variables {
            let value = *v
                .slot(&mut controls.rf, &mut controls.free)
                .ok_or_else(|| Kind::Usage.error("PDG variable index out of range"))?;
            if !seen.insert((v.control, v.index))
                || !v.lower.is_finite()
                || !(v.upper - v.lower).is_finite()
                || v.upper <= v.lower
                || !(v.lower..=v.upper).contains(&value)
                || (v.control == Control::Seconds && v.lower <= -durations[v.index])
            {
                return Err(
                    Kind::Usage.error("duplicate PDG variable, invalid bounds or infeasible start")
                );
            }
            initial.push((value - v.lower) / (v.upper - v.lower));
        }
        let result = optimize(self, &initial, config)?;
        Ok((self.decode(&result.x)?, result))
    }

    fn decode(&self, x: &[f64]) -> Result<Controls, Error> {
        if x.len() != self.dim() {
            return Err(Kind::Usage.error("wrong PDG design dimension"));
        }
        let mut c = self.start.clone();
        for (v, &u) in self.variables.iter().zip(x) {
            *v.slot(&mut c.rf, &mut c.free)
                .ok_or_else(|| Kind::Usage.error("PDG control index out of range"))? =
                (1. - u) * v.lower + u * v.upper;
        }
        Ok(c)
    }
}

impl Objective for Problem<'_> {
    fn dim(&self) -> usize {
        self.variables.len()
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(0., 1.); self.dim()]
    }
    fn check(&self) -> Result<(), Error> {
        if self.cases.is_empty()
            || self.cases.iter().any(|c| {
                !c.coefficient.is_finite() || !c.tissue.m0.is_finite() || c.tissue.m0 <= 0.
            })
            || self.cases.iter().all(|c| c.coefficient == 0.)
            || self.weights.iter().flatten().all(|&x| x == 0.)
            || (!self.start.free.is_empty()
                && self.start.free.len() != self.prepared.intervals().count())
        {
            return Err(Kind::Usage.error("invalid PDG design cases, objective or free controls"));
        }
        Ok(())
    }
    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        let c = self.decode(x)?;
        let mut grad = vec![0.; self.dim()];
        let mut loss = 0.;
        // Each case uses one forward and reverse pass. Drop its tape before
        // evaluating the next tissue, irrespective of the grid size.
        for case in self.cases {
            let t = case.tissue;
            let r2 = (1. / t.t2star - 1. / t.t2).max(0.);
            let mut r = if c.free.is_empty() {
                self.prepared.rf_vjp(&t.pools, r2, &case.settings, &c.rf, self.weights)?
            } else {
                self.prepared.vjp(&t.pools, r2, &case.settings, &c.rf, &c.free, self.weights)?
            };
            let factor = -case.coefficient * t.m0;
            loss += factor
                * r.signal
                    .transverse
                    .iter()
                    .flatten()
                    .zip(self.weights.iter().flatten())
                    .map(|(s, w)| s * w)
                    .sum::<f64>();
            for (g, v) in grad.iter_mut().zip(self.variables) {
                let slope = *v
                    .slot(&mut r.gradient, &mut r.free_gradient)
                    .ok_or_else(|| Kind::Usage.error("PDG gradient index out of range"))?;
                *g += factor * (v.upper - v.lower) * slope;
            }
        }
        Ok(ObjectiveEval { loss, objective: loss, penalty: 0., grad })
    }
}

/// Hardware raster, gradient amplitude, and slew-rate limits for projecting continuous PDG
/// free-interval controls `[dt_s, dkx, dky, dkz]` onto scanner-executable Pulseq intervals.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareIntervalLimits {
    /// Pulseq `BlockDurationRaster` in seconds (default `10e-6 s`).
    pub block_raster_s: f64,
    /// Minimum allowed positive interval duration in seconds (default `10e-6 s`).
    pub min_duration_s: f64,
    /// Maximum gradient amplitude `gamma * G_max / (2 pi)` in Hz/m (default `40 mT/m`).
    pub max_grad_hz_per_m: f64,
    /// Maximum slew rate `gamma * S_max / (2 pi)` in Hz/(m s) (default `200 T/m/s`).
    pub max_slew_hz_per_m_s: f64,
    /// If `true`, extend interval duration minimally (snapped to `block_raster_s`) to fit the
    /// requested gradient moment instead of clamping the moment.
    #[serde(default)]
    pub extend_duration_for_moment: bool,
}

impl Default for HardwareIntervalLimits {
    fn default() -> Self {
        let gamma = vlab_primitives::GAMMA_HZ_PER_T;
        Self {
            block_raster_s: 10e-6,
            min_duration_s: 10e-6,
            max_grad_hz_per_m: 0.040 * gamma,
            max_slew_hz_per_m_s: 200.0 * gamma,
            extend_duration_for_moment: false,
        }
    }
}

/// Result of projecting continuous PDG interval deltas onto Pulseq raster and gradient/slew limits.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProjectedIntervals {
    /// Projected interval deltas `[dt_s, dkx, dky, dkz]` relative to nominal layout.
    pub deltas: Vec<[f64; 4]>,
    /// Number of intervals whose duration or gradient moments were adjusted.
    pub adjusted_count: usize,
    /// Peak gradient utilization ratio (`<= 1.0` after projection).
    pub max_grad_ratio: f64,
    /// Peak slew utilization ratio (`<= 1.0` after projection).
    pub max_slew_ratio: f64,
}

/// Exact maximum achievable gradient moment (cycles/m) of a zero-to-zero trapezoid/triangle
/// within total duration `t_s` under peak gradient `g_max` (Hz/m) and slew `s_max` (Hz/(m s)).
pub fn max_trapezoid_moment(t_s: f64, g_max: f64, s_max: f64) -> f64 {
    if t_s <= 0.0 || g_max <= 0.0 || s_max <= 0.0 {
        return 0.0;
    }
    let t_ramp_max = g_max / s_max;
    if t_s <= 2.0 * t_ramp_max { 0.25 * s_max * t_s * t_s } else { g_max * (t_s - t_ramp_max) }
}

/// Minimum duration `t_s` needed to play a zero-to-zero gradient moment `|m|` (cycles/m)
/// under peak gradient `g_max` (Hz/m) and slew `s_max` (Hz/(m s)).
pub fn min_trapezoid_duration(abs_moment: f64, g_max: f64, s_max: f64) -> f64 {
    if abs_moment <= 0.0 {
        return 0.0;
    }
    let m_tri = g_max * g_max / s_max;
    if abs_moment <= m_tri {
        (4.0 * abs_moment / s_max).sqrt()
    } else {
        abs_moment / g_max + g_max / s_max
    }
}

/// Project continuous PDG interval deltas `[dt_s, dkx, dky, dkz]` onto Pulseq block raster and
/// exact trapezoid gradient-amplitude / slew-rate feasibility limits.
pub fn project_pdg_intervals(
    layout: &[vlab_solvers::pdg::Interval],
    deltas: &[[f64; 4]],
    limits: &HardwareIntervalLimits,
) -> Result<ProjectedIntervals, Error> {
    if layout.len() != deltas.len() {
        return Err(Kind::Usage.error("project_pdg_intervals layout/deltas length mismatch"));
    }
    if !(limits.block_raster_s.is_finite()
        && limits.block_raster_s > 0.0
        && limits.min_duration_s.is_finite()
        && limits.min_duration_s > 0.0
        && limits.max_grad_hz_per_m.is_finite()
        && limits.max_grad_hz_per_m > 0.0
        && limits.max_slew_hz_per_m_s.is_finite()
        && limits.max_slew_hz_per_m_s > 0.0)
    {
        return Err(Kind::Usage.error("invalid HardwareIntervalLimits"));
    }
    let r = limits.block_raster_s;
    let g_max = limits.max_grad_hz_per_m;
    let s_max = limits.max_slew_hz_per_m_s;
    let mut out = Vec::with_capacity(deltas.len());
    let mut adjusted_count = 0usize;
    let mut max_grad_ratio = 0.0_f64;
    let mut max_slew_ratio = 0.0_f64;

    for (iv, &d) in layout.iter().zip(deltas) {
        if !d.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("non-finite PDG interval delta"));
        }
        let mut dur = ((iv.duration_s + d[0]).max(limits.min_duration_s) / r).round().max(1.0) * r;
        let mut moments = [iv.moment[0] + d[1], iv.moment[1] + d[2], iv.moment[2] + d[3]];
        if limits.extend_duration_for_moment {
            let need_t = moments
                .iter()
                .map(|m| min_trapezoid_duration(m.abs(), g_max, s_max))
                .fold(dur, f64::max);
            dur = (need_t / r).ceil().max(1.0) * r;
        }
        let m_cap = max_trapezoid_moment(dur, g_max, s_max);
        for m in &mut moments {
            if m.abs() > m_cap {
                *m = m_cap.copysign(*m);
            }
            let am = m.abs();
            if am > 0.0 {
                let disc = (dur * dur - 4.0 * am / s_max).max(0.0).sqrt();
                let g_req = 0.5 * s_max * (dur - disc);
                max_grad_ratio = max_grad_ratio.max(g_req / g_max);
                let s_req = (4.0 * am / (dur * dur)).min(s_max);
                max_slew_ratio = max_slew_ratio.max(s_req / s_max);
            }
        }
        let proj = [
            dur - iv.duration_s,
            moments[0] - iv.moment[0],
            moments[1] - iv.moment[1],
            moments[2] - iv.moment[2],
        ];
        if proj.iter().zip(d).any(|(a, b)| (a - b).abs() > 1e-12) {
            adjusted_count += 1;
        }
        out.push(proj);
    }

    Ok(ProjectedIntervals { deltas: out, adjusted_count, max_grad_ratio, max_slew_ratio })
}

/// Second-order Hessian-vector product `H * v` of the real scalar PDG objective
/// `L(rf, free) = Re(sum_r conj(weights[r]) * signal_r(rf, free))` along direction `(v_rf, v_free)`,
/// computed via central directional derivative of the exact reverse-mode PDG VJP (`O(eps^2)`).
#[derive(Clone, Debug)]
pub struct PdgHvp {
    pub value: f64,
    pub grad_rf: Vec<[f64; 2]>,
    pub grad_free: Vec<[f64; 4]>,
    pub hvp_rf: Vec<[f64; 2]>,
    pub hvp_free: Vec<[f64; 4]>,
}

#[allow(clippy::too_many_arguments)]
pub fn pdg_hvp(
    prepared: &Prepared,
    tissue: &Tissue,
    settings: &PdgSettings,
    rf: &[[f64; 2]],
    free: &[[f64; 4]],
    weights: &[[f64; 2]],
    v_rf: &[[f64; 2]],
    v_free: &[[f64; 4]],
    eps: f64,
) -> Result<PdgHvp, Error> {
    if rf.len() != v_rf.len() || free.len() != v_free.len() {
        return Err(Kind::Usage.error("pdg_hvp direction shape must match controls"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Kind::Usage.error("pdg_hvp eps must be finite and > 0"));
    }
    let r2 = (1.0 / tissue.t2star - 1.0 / tissue.t2).max(0.0);
    let base = prepared.vjp(&tissue.pools, r2, settings, rf, free, weights)?;
    let value: f64 =
        base.signal.transverse.iter().zip(weights).map(|(s, w)| s[0] * w[0] + s[1] * w[1]).sum();
    let v_norm =
        v_rf.iter().flatten().chain(v_free.iter().flatten()).map(|x| x * x).sum::<f64>().sqrt();
    if v_norm == 0.0 {
        return Ok(PdgHvp {
            value,
            grad_rf: base.gradient,
            grad_free: base.free_gradient,
            hvp_rf: vec![[0.0; 2]; rf.len()],
            hvp_free: vec![[0.0; 4]; free.len()],
        });
    }
    let step = eps / v_norm;
    let rf_p: Vec<[f64; 2]> =
        rf.iter().zip(v_rf).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
    let rf_m: Vec<[f64; 2]> =
        rf.iter().zip(v_rf).map(|(a, b)| [a[0] - step * b[0], a[1] - step * b[1]]).collect();
    let fr_p: Vec<[f64; 4]> =
        free.iter().zip(v_free).map(|(a, b)| std::array::from_fn(|k| a[k] + step * b[k])).collect();
    let fr_m: Vec<[f64; 4]> =
        free.iter().zip(v_free).map(|(a, b)| std::array::from_fn(|k| a[k] - step * b[k])).collect();
    let gp = prepared.vjp(&tissue.pools, r2, settings, &rf_p, &fr_p, weights)?;
    let gm = prepared.vjp(&tissue.pools, r2, settings, &rf_m, &fr_m, weights)?;
    let inv = 0.5 / step;
    let hvp_rf: Vec<[f64; 2]> = gp
        .gradient
        .iter()
        .zip(&gm.gradient)
        .map(|(a, b)| [(a[0] - b[0]) * inv, (a[1] - b[1]) * inv])
        .collect();
    let hvp_free: Vec<[f64; 4]> = gp
        .free_gradient
        .iter()
        .zip(&gm.free_gradient)
        .map(|(a, b)| std::array::from_fn(|k| (a[k] - b[k]) * inv))
        .collect();
    Ok(PdgHvp { value, grad_rf: base.gradient, grad_free: base.free_gradient, hvp_rf, hvp_free })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_solvers::pdg::Interval;

    #[test]
    fn project_pdg_intervals_enforces_pulseq_raster_and_slew_limits() {
        let limits = HardwareIntervalLimits::default();
        let layout =
            vec![Interval { block: 0, start_s: 0.0, duration_s: 1.0e-3, moment: [0.0, 0.0, 0.0] }];
        let deltas = vec![[3.7e-6, 10_000.0, -500.0, 0.0]];
        let clamped = project_pdg_intervals(&layout, &deltas, &limits).unwrap();
        assert_eq!(clamped.adjusted_count, 1);
        let dur_snapped = layout[0].duration_s + clamped.deltas[0][0];
        assert!(
            (dur_snapped / limits.block_raster_s - (dur_snapped / limits.block_raster_s).round())
                .abs()
                < 1e-9
        );
        assert!(clamped.max_grad_ratio <= 1.0 + 1e-9);
        assert!(clamped.max_slew_ratio <= 1.0 + 1e-9);
        assert!(clamped.deltas[0][1] < 2000.0);

        let ext_limits = HardwareIntervalLimits { extend_duration_for_moment: true, ..limits };
        let extended = project_pdg_intervals(&layout, &deltas, &ext_limits).unwrap();
        assert!((extended.deltas[0][1] - 10_000.0).abs() < 1e-9);
        assert!(layout[0].duration_s + extended.deltas[0][0] > 5.0e-3);
        assert!(extended.max_grad_ratio <= 1.0 + 1e-9);
    }

    #[test]
    fn pdg_hvp_matches_second_order_finite_differences() {
        use std::collections::BTreeMap;
        use vlab_primitives::GAMMA_HZ_PER_T;
        use vlab_primitives::pulse::Rf;
        use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse, Sequence};

        let mut seq = Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([
                ("FOV".into(), "0.2 0.2 0.01".into()),
                ("VoxelSize".into(), "0.002 0.002 0.005".into()),
                ("GradientRasterTime".into(), "1e-5".into()),
                ("RadiofrequencyRasterTime".into(), "1e-6".into()),
            ]),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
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
            nucleus: vlab_primitives::Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        };
        let dt = 20e-6;
        let b1 = (30.0 / 360.0) / (GAMMA_HZ_PER_T * dt);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt, b1: vec![(b1, 0.0)] },
            center: Some(0.5 * dt),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        seq.gradients.push(vec![(0.0, 0.01), (2e-3, 0.01)]);
        seq.adc.push(Adc { samples: 1, dwell: 1e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dt, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 2e-3, rf: None, gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
        seq.blocks.push(Block {
            duration: 2e-3,
            rf: None,
            gradients: [Some(0), None, None],
            adc: None,
        });

        let prepared = Prepared::new(&seq).unwrap();
        let tissue = Tissue::water(1.0, 1.0, 0.08, 0.05);
        let settings = PdgSettings { cycles: Some(5), ..PdgSettings::default() };
        let rf = vec![[1.2, 0.25]];
        let n_free = prepared.intervals().count();
        let free = vec![[0.0; 4]; n_free];
        let weights = vec![[1.0, -0.4]];
        let v_rf = vec![[0.8, -0.6]];
        let v_free = vec![[0.0; 4]; n_free];

        let out =
            pdg_hvp(&prepared, &tissue, &settings, &rf, &free, &weights, &v_rf, &v_free, 1e-4)
                .unwrap();
        // Verify second directional derivative v^T H v against central 2nd finite difference of L
        let h = 2e-4;
        let eval_l = |s: f64| -> f64 {
            let r = vec![[rf[0][0] + s * v_rf[0][0], rf[0][1] + s * v_rf[0][1]]];
            let r2 = (1.0 / tissue.t2star - 1.0 / tissue.t2).max(0.0);
            let res = prepared.vjp(&tissue.pools, r2, &settings, &r, &free, &weights).unwrap();
            res.signal.transverse[0][0] * weights[0][0]
                + res.signal.transverse[0][1] * weights[0][1]
        };
        let d2_fd = (eval_l(h) - 2.0 * out.value + eval_l(-h)) / (h * h);
        let d2_hvp = v_rf[0][0] * out.hvp_rf[0][0] + v_rf[0][1] * out.hvp_rf[0][1];
        assert!(
            (d2_hvp - d2_fd).abs() < 1e-4 * (1.0 + d2_fd.abs()),
            "HVP curvature mismatch: hvp={d2_hvp}, fd={d2_fd}"
        );
    }
}
