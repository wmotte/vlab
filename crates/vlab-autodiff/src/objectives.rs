//! Differentiable objectives and physical penalties (RF energy, SAR, smoothness, scan time)
//! for both GRAPE finite-duration RF pulse optimisation (`PulseProblem`) and MRzero-style
//! full sequence optimisation (`SequenceProblem`).

use super::{
    bloch::{Lineshape, PulseScratch, PulseVjpConfig, REST6, State6, pulse_forward_and_vjp_with},
    sequence::{
        BackwardOptions, DiffEvent, DiffSequence, ForwardCache, KEEP_ALL_CYCLES, ParamKind,
        ParamSpec, ReadoutAdjoints, SequenceEval, SimConfig, backward_from_cache, forward_cached,
    },
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;

/// Result of evaluating an `Objective` at parameter vector `x`.
#[derive(Clone, Debug)]
pub struct ObjectiveEval {
    /// Total scalar loss (`objective + penalty`).
    pub loss: f64,
    /// Pure physics/contrast objective term before penalties.
    pub objective: f64,
    /// Sum of physical penalty terms (energy, SAR, smoothness, duration).
    pub penalty: f64,
    /// Exact gradient `d(loss)/dx` in the same coordinates as `x`.
    pub grad: Vec<f64>,
}

/// Trait implemented by any differentiable optimisation problem in `vlab`.
pub trait Objective: Sync {
    /// Number of optimisation variables.
    fn dim(&self) -> usize;
    /// Component-wise box bounds `(lower, upper)`.
    fn bounds(&self) -> Vec<(f64, f64)>;
    /// Whether the settings make sense; `optimize` asks before it uses the bounds.
    fn check(&self) -> Result<(), Error> {
        Ok(())
    }
    /// Forward evaluation and exact reverse-mode gradient.
    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error>;
    /// Project `x` onto the feasible set (defaults to box clamping).
    fn project(&self, x: &mut [f64]) {
        for (xi, (lo, hi)) in x.iter_mut().zip(self.bounds()) {
            *xi = xi.clamp(lo, hi);
        }
    }
}

/// Physical regularisation and hardware/safety penalties, all analytically differentiated.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PenaltyConfig {
    /// Weight on RF energy `int |B1|^2 dt` in `(uT^2 s)^-1`.
    #[serde(default)]
    pub rf_energy_weight: f64,
    /// Weight on finite-difference RF waveform roughness `mean(|B1[k+1] - B1[k]|^2)` in `uT^-2`.
    #[serde(default)]
    pub smoothness_weight: f64,
    /// Weight on total cycle duration TR in `s^-1`.
    #[serde(default)]
    pub duration_weight: f64,
    /// Optional smooth quadratic hinge penalty when mean SAR exceeds `sar_limit_w_per_kg`.
    #[serde(default)]
    pub sar_limit_w_per_kg: Option<f64>,
    /// Coil SAR factor in W/kg/uT^2 (e.g. 2.5 for Nova 7T head coil).
    #[serde(default = "default_sar_factor")]
    pub sar_factor: f64,
    /// Weight on `max(0, SAR - sar_limit)^2`.
    #[serde(default)]
    pub sar_weight: f64,
    /// Assumed repetition time TR (s) for pulse-only SAR calculation (ignored for sequences,
    /// which use their own exact differentiable cycle duration).
    #[serde(default = "default_duty_tr")]
    pub duty_tr_s: f64,
}

fn default_sar_factor() -> f64 {
    2.5
}
fn default_duty_tr() -> f64 {
    1.0
}

impl Default for PenaltyConfig {
    fn default() -> Self {
        PenaltyConfig {
            rf_energy_weight: 0.0,
            smoothness_weight: 0.0,
            duration_weight: 0.0,
            sar_limit_w_per_kg: None,
            sar_factor: default_sar_factor(),
            sar_weight: 0.0,
            duty_tr_s: default_duty_tr(),
        }
    }
}

impl PenaltyConfig {
    /// Weights must be able to count, and a SAR limit comes with a weight.
    pub fn validate(&self) -> Result<(), Error> {
        let weights =
            [self.rf_energy_weight, self.smoothness_weight, self.duration_weight, self.sar_weight];
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(Kind::Usage.error("penalty weights must be finite and non-negative"));
        }
        if !self.sar_factor.is_finite() || self.sar_factor <= 0.0 {
            return Err(Kind::Usage.error("sar_factor must be positive and finite"));
        }
        if !self.duty_tr_s.is_finite() || self.duty_tr_s <= 0.0 {
            return Err(Kind::Usage.error("duty_tr_s must be positive and finite"));
        }
        if self.sar_limit_w_per_kg.is_some_and(|l| !l.is_finite() || l < 0.0) {
            return Err(Kind::Usage.error("sar_limit_w_per_kg must be finite and non-negative"));
        }
        if self.sar_limit_w_per_kg.is_some() != (self.sar_weight > 0.0) {
            return Err(Kind::Usage
                .error("sar_limit_w_per_kg and a positive sar_weight only work together"));
        }
        Ok(())
    }
}

// ============================================================================
// 1. Finite-Duration RF Pulse Optimisation (GRAPE with MT & B1+/B0 robustness)
// ============================================================================

/// Target specification for one `(B1+, B0, position)` point in a GRAPE pulse problem.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PulseObjective {
    /// Match full water vector `[Mx, My, Mz]` and optional bound-pool `Bz` (MT-sparing or MT-sat!).
    State {
        water: [f64; 3],
        #[serde(default)]
        bound_z: Option<f64>,
        #[serde(default)]
        bound_weight: f64,
    },
    /// Phase-insensitive longitudinal target: match `Mz` (e.g. `-1` for inversion) and optional `Bz`.
    Mz {
        water_z: f64,
        #[serde(default)]
        bound_z: Option<f64>,
        #[serde(default)]
        bound_weight: f64,
    },
    /// Phase-insensitive transverse excitation: match `|Mxy|` (and optionally `Mz = 0`).
    Transverse {
        target_mxy: f64,
        #[serde(default)]
        mz_weight: f64,
    },
}

impl PulseObjective {
    fn validate(&self) -> Result<(), Error> {
        let (values, weight, bound) = match *self {
            PulseObjective::State { water: [x, y, z], bound_z, bound_weight } => {
                ([x, y, z], bound_weight, Some(bound_z))
            }
            PulseObjective::Mz { water_z, bound_z, bound_weight } => {
                ([water_z, 0.0, 0.0], bound_weight, Some(bound_z))
            }
            PulseObjective::Transverse { target_mxy, mz_weight } => {
                ([target_mxy, 0.0, 0.0], mz_weight, None)
            }
        };
        if values.iter().any(|v| !v.is_finite()) || !weight.is_finite() || weight < 0.0 {
            return Err(
                Kind::Usage.error("a target must be finite, with a finite weight of at least 0")
            );
        }
        if let Some(bound_z) = bound
            && (bound_z.is_some() != (weight > 0.0) || bound_z.is_some_and(|b| !b.is_finite()))
        {
            return Err(Kind::Usage.error("bound_z and a positive bound_weight only work together"));
        }
        Ok(())
    }
}

/// One field/spatial evaluation point for GRAPE pulse optimisation.
#[derive(Clone, Copy, Debug)]
pub struct PulsePoint {
    pub b1_scale: f64,
    /// Main field off-resonance in Hz (Pulseq `+B0` sign).
    pub b0_hz: f64,
    /// Optional spatial offset along slice gradient, in metres.
    pub pos_m: f64,
    pub weight: f64,
    pub target: PulseObjective,
}

/// Differentiable finite-duration RF pulse design problem (GRAPE with 1-pool or 2-pool MT).
///
/// Decision vector `x` has length `2 * n_samples`: `[bx_0, by_0, ..., bx_{N-1}, by_{N-1}]` in **uT**.
#[derive(Clone, Debug)]
pub struct PulseProblem {
    pub tissue: Tissue,
    pub lineshape: Lineshape,
    /// Initial magnetisation state (typically `REST6 = [0, 0, 1, 0, 0, 1]`).
    pub initial: State6,
    /// Sample duration `dt` in seconds.
    pub dt_s: f64,
    /// Number of complex RF samples `N`.
    pub n_samples: usize,
    /// Optional fixed carrier frequency offset (Hz, Pulseq `+f`) for off-resonance MT pulses.
    pub freq_hz: f64,
    /// Optional constant slice-selection gradient in Hz/m (applied to `PulsePoint::pos_m`).
    pub grad_hz_per_m: f64,
    /// Peak B1+ amplitude cap per sample in **uT** (enforced via exact circular projection).
    pub b1_max_ut: f64,
    /// Weighted ensemble of `(B1+, B0, z)` target points.
    pub points: Vec<PulsePoint>,
    /// Physical regularisation (energy, smoothness, SAR).
    pub penalties: PenaltyConfig,
}

impl PulseProblem {
    /// Convert flat uT vector `x` into a `vlab::pulse::Rf` waveform (in tesla).
    pub fn rf_from_x(&self, x: &[f64]) -> Rf {
        let b1 = x.as_chunks::<2>().0.iter().map(|c| (c[0] * 1e-6, c[1] * 1e-6)).collect();
        Rf { dt: self.dt_s, b1 }
    }

    /// Convert a `vlab::pulse::Rf` waveform (in tesla) into flat uT vector `x`.
    pub fn x_from_rf(rf: &Rf) -> Vec<f64> {
        let mut x = Vec::with_capacity(rf.b1.len() * 2);
        for &(bx, by) in &rf.b1 {
            x.push(bx * 1e6);
            x.push(by * 1e6);
        }
        x
    }

    /// Validate problem configuration before evaluation or optimisation.
    pub fn validate(&self) -> Result<(), Error> {
        self.tissue.pools.validate()?;
        if !(self.tissue.t2.is_finite()
            && self.tissue.t2 > 0.0
            && self.tissue.t2star.is_finite()
            && self.tissue.t2star > 0.0
            && self.tissue.m0.is_finite()
            && self.tissue.m0 >= 0.0)
        {
            return Err(Kind::Usage.error("pulse problem tissue parameters must be valid"));
        }
        if !self.initial.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("pulse problem initial state must be finite"));
        }
        if self.n_samples == 0 || !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err(Kind::Usage.error("pulse requires n_samples > 0 and positive finite dt_s"));
        }
        if !self.b1_max_ut.is_finite() || self.b1_max_ut <= 0.0 {
            return Err(Kind::Usage.error("b1_max_ut must be positive and finite"));
        }
        if !self.freq_hz.is_finite() || !self.grad_hz_per_m.is_finite() {
            return Err(Kind::Usage.error("freq_hz and grad_hz_per_m must be finite"));
        }
        if self.points.is_empty() {
            return Err(Kind::Usage.error("pulse problem requires at least one target point"));
        }
        for (i, pt) in self.points.iter().enumerate() {
            if !pt.b1_scale.is_finite()
                || !pt.b0_hz.is_finite()
                || !pt.pos_m.is_finite()
                || !pt.weight.is_finite()
                || pt.weight < 0.0
            {
                return Err(Kind::Usage.error(format!("pulse point {i} has invalid values")));
            }
            pt.target.validate()?;
        }
        if self.penalties.duration_weight != 0.0 {
            return Err(Kind::Usage.error("duration_weight has no effect on a pulse"));
        }
        self.penalties.validate()
    }

    /// Evaluate the final state at every grid point for reporting.
    pub fn states_at(&self, x: &[f64]) -> Vec<State6> {
        let rf = self.rf_from_x(x);
        self.points
            .iter()
            .map(|pt| {
                let eff_off = -(pt.b0_hz + self.grad_hz_per_m * pt.pos_m) + self.freq_hz;
                super::bloch::pulse_forward(
                    &self.tissue.pools,
                    self.lineshape,
                    self.initial,
                    &rf,
                    pt.b1_scale,
                    |_| eff_off,
                    None,
                )
            })
            .collect()
    }
}

impl Objective for PulseProblem {
    fn dim(&self) -> usize {
        self.n_samples * 2
    }

    fn check(&self) -> Result<(), Error> {
        self.validate()
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(-self.b1_max_ut, self.b1_max_ut); self.dim()]
    }

    fn project(&self, x: &mut [f64]) {
        let cap = self.b1_max_ut;
        for c in x.as_chunks_mut::<2>().0 {
            let r = c[0].hypot(c[1]);
            if r > cap && r > 0.0 {
                let s = cap / r;
                c[0] *= s;
                c[1] *= s;
            }
        }
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        self.validate()?;
        if x.len() != self.dim() || x.iter().any(|v| !v.is_finite()) {
            return Err(Kind::Usage.error(format!(
                "pulse vector must have length {} with finite entries",
                self.dim()
            )));
        }
        let rf = self.rf_from_x(x);
        let n = self.n_samples;
        // Hoist the Super-Lorentzian RF power spectrum FFT once per evaluation, and compute
        // `spectrum.at(eff_off, true)` once per unique effective frequency offset (all B1+ points
        // at the same `(B0, z)` share the exact same absorption table).
        let absorbed_by_point: Vec<Option<super::absorption::Absorption>> =
            if self.lineshape == Lineshape::SuperLorentz && self.tissue.pools.has_bound() {
                let spec = super::absorption::Spectrum::new(&rf, self.tissue.pools.t2_bound);
                let mut cache: std::collections::HashMap<u64, super::absorption::Absorption> =
                    std::collections::HashMap::new();
                let b_shift = self.tissue.pools.bound_freq_offset_hz;
                self.points
                    .iter()
                    .map(|pt| {
                        let eff_off =
                            -(pt.b0_hz + self.grad_hz_per_m * pt.pos_m) + self.freq_hz - b_shift;
                        let key = (eff_off + 0.0).to_bits();
                        let abs =
                            cache.entry(key).or_insert_with(|| spec.at(eff_off, true)).clone();
                        Some(abs)
                    })
                    .collect()
            } else {
                vec![None; self.points.len()]
            };

        let eval_point = |scratch: &mut PulseScratch,
                          (pt, abs): (&PulsePoint, &Option<super::absorption::Absorption>)|
         -> (f64, Vec<(f64, f64)>) {
            let eff_off = -(pt.b0_hz + self.grad_hz_per_m * pt.pos_m) + self.freq_hz;
            let (_, loss_pt, pgrad) = pulse_forward_and_vjp_with(
                &self.tissue.pools,
                self.initial,
                &rf,
                PulseVjpConfig {
                    lineshape: self.lineshape,
                    scale: pt.b1_scale,
                    absorbed: abs.as_ref(),
                    want_b1: true,
                    want_offset_vec: false,
                    want_r1_r2: false,
                },
                |_| eff_off,
                scratch,
                |final_s| {
                    let (mut loss_pt, mut adj) = (0.0, [0.0; 6]);
                    match pt.target {
                        PulseObjective::State { water, bound_z, bound_weight } => {
                            for k in 0..3 {
                                let d = final_s[k] - water[k];
                                loss_pt += 0.5 * d * d;
                                adj[k] = pt.weight * d;
                            }
                            if let Some(bz_t) = bound_z
                                && bound_weight > 0.0
                            {
                                let d = final_s[5] - bz_t;
                                loss_pt += 0.5 * bound_weight * d * d;
                                adj[5] = pt.weight * bound_weight * d;
                            }
                        }
                        PulseObjective::Mz { water_z, bound_z, bound_weight } => {
                            let d = final_s[2] - water_z;
                            loss_pt += 0.5 * d * d;
                            adj[2] = pt.weight * d;
                            if let Some(bz_t) = bound_z
                                && bound_weight > 0.0
                            {
                                let db = final_s[5] - bz_t;
                                loss_pt += 0.5 * bound_weight * db * db;
                                adj[5] = pt.weight * bound_weight * db;
                            }
                        }
                        PulseObjective::Transverse { target_mxy, mz_weight } => {
                            const EPS: f64 = 1e-12;
                            let mxy =
                                (final_s[0] * final_s[0] + final_s[1] * final_s[1] + EPS).sqrt();
                            let d = mxy - target_mxy;
                            loss_pt += 0.5 * d * d;
                            adj[0] = pt.weight * d * final_s[0] / mxy;
                            adj[1] = pt.weight * d * final_s[1] / mxy;
                            if mz_weight > 0.0 {
                                loss_pt += 0.5 * mz_weight * final_s[2] * final_s[2];
                                adj[2] = pt.weight * mz_weight * final_s[2];
                            }
                        }
                    }
                    (pt.weight * loss_pt, adj)
                },
            );
            (loss_pt, pgrad.adj_b1)
        };

        let partials: Vec<_> = if self.points.len() >= 8 {
            self.points
                .par_iter()
                .zip(absorbed_by_point.par_iter())
                .map_init(PulseScratch::default, eval_point)
                .collect()
        } else {
            let mut scratch = PulseScratch::default();
            self.points
                .iter()
                .zip(absorbed_by_point.iter())
                .map(|pair| eval_point(&mut scratch, pair))
                .collect()
        };

        let mut objective = 0.0;
        let mut grad = vec![0.0; self.dim()];
        for (l, gb1) in partials {
            objective += l;
            for (i, &(gx, gy)) in gb1.iter().enumerate() {
                // Convert dL/d(B1 in T) -> dL/d(B1 in uT) by multiplying by 1e-6.
                grad[2 * i] += gx * 1e-6;
                grad[2 * i + 1] += gy * 1e-6;
            }
        }

        // Physical penalties (in uT coordinates).
        let mut penalty = 0.0;
        let p = &self.penalties;

        // 1. RF energy: E = sum_i (bx_i^2 + by_i^2) * dt_s  [uT^2 s]
        let energy_ut2_s: f64 = x.iter().map(|v| v * v).sum::<f64>() * self.dt_s;
        if p.rf_energy_weight > 0.0 {
            penalty += p.rf_energy_weight * energy_ut2_s;
            let coeff = 2.0 * p.rf_energy_weight * self.dt_s;
            for (g, &xi) in grad.iter_mut().zip(x) {
                *g += coeff * xi;
            }
        }

        // 2. SAR hinge penalty: SAR = sar_factor * energy_ut2_s / duty_tr_s
        if let Some(lim) = p.sar_limit_w_per_kg
            && p.sar_weight > 0.0
            && p.duty_tr_s > 0.0
        {
            let sar = p.sar_factor * energy_ut2_s / p.duty_tr_s;
            let excess = sar - lim;
            if excess > 0.0 {
                penalty += p.sar_weight * excess * excess;
                let dsar_de = p.sar_factor / p.duty_tr_s;
                let coeff = 2.0 * p.sar_weight * excess * dsar_de * 2.0 * self.dt_s;
                for (g, &xi) in grad.iter_mut().zip(x) {
                    *g += coeff * xi;
                }
            }
        }

        // 3. Smoothness: (w / N) * sum_{k=0}^{N-2} |B1[k+1] - B1[k]|^2
        if p.smoothness_weight > 0.0 && n > 1 {
            let scale = p.smoothness_weight / n as f64;
            for k in 0..(n - 1) {
                for a in 0..2 {
                    let i0 = 2 * k + a;
                    let i1 = 2 * (k + 1) + a;
                    let d = x[i1] - x[i0];
                    penalty += scale * d * d;
                    grad[i0] -= 2.0 * scale * d;
                    grad[i1] += 2.0 * scale * d;
                }
            }
        }

        Ok(ObjectiveEval { loss: objective + penalty, objective, penalty, grad })
    }
}

// ============================================================================
// 2. Full Sequence Optimisation (MRzero + MT + finite pulses + steady-state)
// ============================================================================

/// Objective function for full differentiable MRI sequence optimisation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SequenceObjective {
    /// Maximise contrast `|S_a - S_b|^2` at `readout` between two tissues, with optional
    /// quadratic suppression `sum_k w_k |S_{c_k}|^2` (e.g. FLAIR CSF nulling, DIR, EDGE).
    /// Set `softmin_beta > 0` to optimise smooth worst-case contrast across `(B1+, B0)` fields!
    Contrast {
        tissue_a: usize,
        tissue_b: usize,
        readout: usize,
        #[serde(default)]
        suppress: Vec<(usize, f64)>,
        #[serde(default)]
        softmin_beta: f64,
    },
    /// Maximise phase-insensitive magnitude contrast `(|S_a| - |S_b|)^2` at `readout` (matches
    /// magnitude-image diagnostic contrast without rewarding pure phase-opposite signals).
    MagnitudeContrast {
        tissue_a: usize,
        tissue_b: usize,
        readout: usize,
        #[serde(default)]
        suppress: Vec<(usize, f64)>,
        #[serde(default)]
        softmin_beta: f64,
    },
    /// Maximise scan-time-normalised contrast efficiency `|S_a - S_b|^2 / TR` (exact CNR^2 / TR
    /// with analytical quotient-rule `d/d(TR)` through every free-duration parameter).
    CnrPerSqrtTr {
        tissue_a: usize,
        tissue_b: usize,
        readout: usize,
        #[serde(default)]
        suppress: Vec<(usize, f64)>,
    },
    /// Maximise signal magnitude squared `|S|^2` of `tissue` at `readout` (e.g. Ernst angle / SNR).
    SignalMax { tissue: usize, readout: usize },
    /// Supervised signal matching: `0.5 * sum w |S_{t,r} - S^*|^2` (or magnitude-only).
    TargetSignals {
        /// Tuples of `(tissue_idx, readout_idx, target_re, target_im, weight)`.
        targets: Vec<(usize, usize, f64, f64, f64)>,
        #[serde(default)]
        magnitude_only: bool,
    },
}

/// One `(B1+, B0, weight)` field point for sequence optimisation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldPoint {
    pub b1: f64,
    pub b0_hz: f64,
    pub weight: f64,
}

/// Differentiable MRI sequence optimisation problem.
#[derive(Clone, Debug)]
pub struct SequenceProblem {
    pub base: DiffSequence,
    pub params: Vec<ParamSpec>,
    /// Internal coordinate scaling `x_opt[i] = theta[i] / scales[i]` for well-conditioned L-BFGS.
    pub scales: Vec<f64>,
    pub tissues: Vec<(String, Tissue)>,
    pub fields: Vec<FieldPoint>,
    pub sim: SimConfig,
    pub objective: SequenceObjective,
    pub penalties: PenaltyConfig,
}

impl SequenceProblem {
    pub fn new(
        base: DiffSequence,
        params: Vec<ParamSpec>,
        tissues: Vec<(String, Tissue)>,
        fields: Vec<FieldPoint>,
        sim: SimConfig,
        objective: SequenceObjective,
        penalties: PenaltyConfig,
    ) -> Self {
        let scales = params
            .iter()
            .map(|p| {
                let span = (p.upper - p.lower).abs();
                if span.is_finite() && span > 0.0 {
                    span
                } else {
                    match p.kind {
                        ParamKind::RfB1Sample { .. } => 1e-6,
                        ParamKind::FreeDuration { .. } => 1e-2,
                        ParamKind::FreeMoment { .. } => 1e3,
                        ParamKind::RfFreq { .. } => 1e2,
                        _ => 1.0,
                    }
                }
            })
            .collect();
        SequenceProblem { base, params, scales, tissues, fields, sim, objective, penalties }
    }

    /// Initial scaled optimisation vector `x0` from `base`.
    pub fn initial_x(&self) -> Result<Vec<f64>, Error> {
        let theta = self.base.get_params(&self.params)?;
        Ok(theta.iter().zip(&self.scales).map(|(&t, &s)| t / s).collect())
    }

    /// Unscale `x` back to physical parameters `theta`.
    pub fn theta_from_x(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(&self.scales).map(|(&xi, &s)| xi * s).collect()
    }

    /// Build the concrete `DiffSequence` at scaled vector `x`.
    pub fn sequence_at(&self, x: &[f64]) -> Result<DiffSequence, Error> {
        if x.len() != self.params.len() {
            return Err(Kind::Usage.error(format!(
                "parameter vector length {} does not match problem dimension {}",
                x.len(),
                self.params.len()
            )));
        }
        let theta = self.theta_from_x(x);
        self.base.with_params(&self.params, &theta)
    }

    fn want_b1(&self) -> Vec<bool> {
        let mut flags = vec![false; self.base.events.len()];
        for p in &self.params {
            if let ParamKind::RfB1Sample { event, .. } = p.kind
                && event < flags.len()
            {
                flags[event] = true;
            }
        }
        flags
    }

    fn want_rf_grad(&self) -> Vec<bool> {
        let mut flags = vec![false; self.base.events.len()];
        for p in &self.params {
            match p.kind {
                ParamKind::RfScale { event }
                | ParamKind::RfPhase { event }
                | ParamKind::RfFreq { event }
                | ParamKind::RfB1Sample { event, .. }
                    if event < flags.len() =>
                {
                    flags[event] = true;
                }
                _ => {}
            }
        }
        flags
    }

    /// What the spins of these settings leave out or follow poorly.
    pub fn warnings(&self) -> Vec<String> {
        /// Largest error in the T2* decay that goes unmentioned.
        const MOST_T2STAR_ERROR: f64 = 0.01;
        let mut out = Vec::new();
        if self.sim.spins == 1 && self.base.depends_on_place() {
            out.push(
                "one spin in the middle of the voxel feels no gradient: spoilers and slice profiles \
                 do not count; use more spins"
                    .to_string(),
            );
        } else if self.sim.spins > 1 {
            // Check whether any free spoiler gradient aliases on the uniform spin lattice
            // (Nyquist requires <= 0.25 cycles/spin-cell across the voxel).
            let mut max_cycles = 0.0_f64;
            for ev in &self.base.events {
                if let DiffEvent::Free(f) = ev {
                    for a in 0..3 {
                        max_cycles =
                            max_cycles.max(f.moment_cycles_per_m[a].abs() * self.base.voxel_m[a]);
                    }
                }
            }
            if max_cycles > 0.25 * self.sim.spins as f64 {
                out.push(format!(
                    "spoiler moment reaches {max_cycles:.1} cycles/voxel with only {} spins \
                     (Nyquist needs >= {}); spin aliasing may distort contrast",
                    self.sim.spins,
                    (4.0 * max_cycles).ceil() as usize
                ));
            }
        }
        let wait = self.base.longest_wait_s();
        for (name, tissue) in &self.tissues {
            let error = super::sequence::t2star_error(tissue, &self.sim, wait);
            if error <= MOST_T2STAR_ERROR {
                continue;
            }
            out.push(if self.sim.t2star_points <= 1 {
                format!("one frequency per voxel: {name} decays with T2 instead of T2*; use more t2star_points")
            } else {
                format!(
                    "the frequencies follow the T2* decay of {name} to within {:.0}% of the signal; \
                     use more t2star_points or spins",
                    100.0 * error
                )
            });
        }
        out
    }

    /// Validate sequence, parameters, tissues, field weights, and objective indices.
    pub fn validate(&self) -> Result<(), Error> {
        self.base.validate()?;
        self.base.validate_params(&self.params)?;
        self.sim.validate()?;
        self.penalties.validate()?;
        if self.scales.len() != self.params.len()
            || !self.scales.iter().all(|&s| s.is_finite() && s > 0.0)
        {
            return Err(Kind::Usage
                .error("sequence problem scales must match params length and be positive finite"));
        }
        for (i, (_, t)) in self.tissues.iter().enumerate() {
            t.pools.validate()?;
            if !(t.t2.is_finite()
                && t.t2 > 0.0
                && t.t2star.is_finite()
                && t.t2star > 0.0
                && t.m0.is_finite()
                && t.m0 >= 0.0)
            {
                return Err(Kind::Usage.error(format!("tissue {i} has invalid parameters")));
            }
        }
        // A steady state or a few cycles keep every state for the way back.
        const MOST_STATES: usize = 1 << 27;
        let states = [
            self.sim.spins.max(1),
            self.sim.t2star_points.max(1),
            self.base.events.len(),
            self.tissues.len(),
            self.fields.len(),
            self.sim.cycles.map_or(1, |n| n.min(KEEP_ALL_CYCLES)),
        ];
        let states = states.iter().fold(1usize, |n, &k| n.saturating_mul(k));
        if states > MOST_STATES {
            return Err(Kind::Refused.error(format!(
                "spins, frequencies, events, tissues and fields together ask for {states} states, \
                 at most {MOST_STATES}"
            )));
        }
        if self.tissues.is_empty() {
            return Err(Kind::Usage.error("sequence problem requires at least one tissue"));
        }
        if self.fields.is_empty() {
            return Err(Kind::Usage.error("sequence problem requires at least one field point"));
        }
        let mut w_sum = 0.0;
        for (i, fp) in self.fields.iter().enumerate() {
            if !fp.b1.is_finite()
                || !fp.b0_hz.is_finite()
                || !fp.weight.is_finite()
                || fp.weight < 0.0
            {
                return Err(Kind::Usage.error(format!("field point {i} has invalid values")));
            }
            w_sum += fp.weight;
        }
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(Kind::Usage.error("field point weights must sum to a positive number"));
        }
        let n_t = self.tissues.len();
        let n_ro = self.base.readout_count();
        match &self.objective {
            SequenceObjective::Contrast { tissue_a, tissue_b, readout, suppress, softmin_beta }
            | SequenceObjective::MagnitudeContrast {
                tissue_a,
                tissue_b,
                readout,
                suppress,
                softmin_beta,
            } => {
                if *tissue_a >= n_t || *tissue_b >= n_t {
                    return Err(Kind::Usage.error(format!(
                        "contrast tissue indices ({tissue_a}, {tissue_b}) out of range 0..{n_t}"
                    )));
                }
                if *readout >= n_ro {
                    return Err(Kind::Usage.error(format!(
                        "contrast readout index {readout} out of range 0..{n_ro}"
                    )));
                }
                if !softmin_beta.is_finite() || *softmin_beta < 0.0 {
                    return Err(Kind::Usage.error("softmin_beta must be finite and non-negative"));
                }
                for &(tc, w) in suppress {
                    if tc >= n_t || !w.is_finite() || w < 0.0 {
                        return Err(Kind::Usage.error(format!(
                            "invalid suppression entry ({tc}, {w}) for {n_t} tissues"
                        )));
                    }
                }
            }
            SequenceObjective::CnrPerSqrtTr { tissue_a, tissue_b, readout, suppress } => {
                if *tissue_a >= n_t || *tissue_b >= n_t || *readout >= n_ro {
                    return Err(Kind::Usage.error(format!(
                        "cnr_per_sqrt_tr ({tissue_a}, {tissue_b}, {readout}) out of range ({n_t} tissues, {n_ro} readouts)"
                    )));
                }
                for &(tc, w) in suppress {
                    if tc >= n_t || !w.is_finite() || w < 0.0 {
                        return Err(Kind::Usage.error(format!(
                            "invalid suppression entry ({tc}, {w}) for {n_t} tissues"
                        )));
                    }
                }
            }
            SequenceObjective::SignalMax { tissue, readout } => {
                if *tissue >= n_t || *readout >= n_ro {
                    return Err(Kind::Usage.error(format!(
                        "signal_max ({tissue}, {readout}) out of range ({n_t} tissues, {n_ro} readouts)"
                    )));
                }
            }
            SequenceObjective::TargetSignals { targets, .. } => {
                if targets.is_empty() {
                    return Err(Kind::Usage.error("target_signals requires at least one target"));
                }
                for &(t, r, tre, tim, w) in targets {
                    if t >= n_t
                        || r >= n_ro
                        || !tre.is_finite()
                        || !tim.is_finite()
                        || !w.is_finite()
                        || w < 0.0
                    {
                        return Err(Kind::Usage.error(format!(
                            "invalid target_signals entry ({t}, {r}) for {n_t} tissues, {n_ro} readouts"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// One forward pass for every `(field, tissue)` pair, kept for the backward pass.
    fn forward_all(&self, seq: &DiffSequence) -> Result<Vec<Vec<ForwardCache>>, Error> {
        let n_t = self.tissues.len();
        let want_b1 = self.want_b1();
        let one = |pair: usize| {
            let field = &self.fields[pair / n_t];
            let cfg = SimConfig { b1_scale: field.b1, b0_hz: field.b0_hz, ..self.sim };
            forward_cached(seq, &self.tissues[pair % n_t].1, &cfg, &want_b1)
        };
        let pairs = self.fields.len() * n_t;
        let flat: Vec<ForwardCache> = if pairs >= 4 {
            (0..pairs).into_par_iter().map(one).collect::<Result<_, _>>()?
        } else {
            (0..pairs).map(one).collect::<Result<_, _>>()?
        };
        let mut flat = flat.into_iter();
        Ok(self.fields.iter().map(|_| flat.by_ref().take(n_t).collect()).collect())
    }

    /// Add the contrast scores of all fields to the objective, as a weighted sum or as a smooth
    /// minimum, and return how much the score of each field counts in the derivative.
    fn weigh_fields(&self, scores: &[f64], softmin_beta: f64, objective: &mut f64) -> Vec<f64> {
        if softmin_beta <= 0.0 || self.fields.len() < 2 {
            for (fp, &c) in self.fields.iter().zip(scores) {
                *objective -= fp.weight * c;
            }
            return self.fields.iter().map(|fp| fp.weight).collect();
        }
        // A field without weight takes no part, also not as the worst.
        let c_min = (self.fields.iter().zip(scores))
            .filter(|(fp, _)| fp.weight > 0.0)
            .fold(f64::INFINITY, |low, (_, &c)| low.min(c));
        let exps: Vec<f64> = (self.fields.iter().zip(scores))
            .map(|(fp, &c)| match fp.weight {
                0.0 => 0.0,
                w => w * (-softmin_beta * (c - c_min)).exp(),
            })
            .collect();
        let z: f64 = exps.iter().sum();
        *objective -= c_min - z.ln() / softmin_beta;
        exps.iter().map(|&e| e / z).collect()
    }

    /// The objective and its derivative with respect to every signal.
    fn judge(&self, caches: &[Vec<ForwardCache>], n_ro: usize, tr_s: f64) -> Judged {
        let (n_f, n_t) = (self.fields.len(), self.tissues.len());
        let mut found = Judged {
            objective: 0.0,
            dobj_dtr: 0.0,
            seeds: vec![vec![vec![(0.0, 0.0); n_ro]; n_t]; n_f],
        };
        match &self.objective {
            SequenceObjective::Contrast { tissue_a, tissue_b, readout, suppress, softmin_beta }
            | SequenceObjective::MagnitudeContrast {
                tissue_a,
                tissue_b,
                readout,
                suppress,
                softmin_beta,
            } => {
                let magnitude =
                    matches!(self.objective, SequenceObjective::MagnitudeContrast { .. });
                let r = *readout;
                let differences: Vec<Difference> = (0..n_f)
                    .map(|fi| {
                        let a = signal(caches, fi, *tissue_a, r);
                        let b = signal(caches, fi, *tissue_b, r);
                        if magnitude {
                            Difference::magnitude(a, b)
                        } else {
                            Difference::complex(a, b)
                        }
                    })
                    .collect();
                let scores: Vec<f64> = differences.iter().map(|d| d.score).collect();
                let weights = self.weigh_fields(&scores, *softmin_beta, &mut found.objective);
                for (fi, (d, w)) in differences.iter().zip(weights).enumerate() {
                    found.push_apart(fi, (*tissue_a, *tissue_b), r, w, d);
                    found.suppress(caches, fi, r, self.fields[fi].weight, suppress);
                }
            }
            SequenceObjective::CnrPerSqrtTr { tissue_a, tissue_b, readout, suppress } => {
                let r = *readout;
                let inv_tr = 1.0 / tr_s.max(1e-12);
                let mut weighted_c = 0.0;
                for (fi, fp) in self.fields.iter().enumerate() {
                    let a = signal(caches, fi, *tissue_a, r);
                    let d = Difference::complex(a, signal(caches, fi, *tissue_b, r));
                    weighted_c += fp.weight * d.score;
                    found.push_apart(fi, (*tissue_a, *tissue_b), r, fp.weight * inv_tr, &d);
                    found.suppress(caches, fi, r, fp.weight, suppress);
                }
                found.objective -= weighted_c * inv_tr;
                // d(-weighted_c / TR) / d(TR) = +weighted_c / TR^2
                found.dobj_dtr += weighted_c * inv_tr * inv_tr;
            }
            SequenceObjective::SignalMax { tissue, readout } => {
                let (t, r) = (*tissue, *readout);
                for (fi, fp) in self.fields.iter().enumerate() {
                    let s = signal(caches, fi, t, r);
                    found.objective -= fp.weight * (s.0 * s.0 + s.1 * s.1);
                    found.seeds[fi][t][r].0 -= 2.0 * fp.weight * s.0;
                    found.seeds[fi][t][r].1 -= 2.0 * fp.weight * s.1;
                }
            }
            SequenceObjective::TargetSignals { targets, magnitude_only } => {
                for (fi, fp) in self.fields.iter().enumerate() {
                    for &(t, r, tre, tim, w) in targets {
                        let s = signal(caches, fi, t, r);
                        if *magnitude_only {
                            const EPS: f64 = 1e-12;
                            let mag = (s.0 * s.0 + s.1 * s.1 + EPS).sqrt();
                            let tmag = tre.hypot(tim);
                            let d = mag - tmag;
                            found.objective += 0.5 * fp.weight * w * d * d;
                            found.seeds[fi][t][r].0 += fp.weight * w * d * s.0 / mag;
                            found.seeds[fi][t][r].1 += fp.weight * w * d * s.1 / mag;
                        } else {
                            let dre = s.0 - tre;
                            let dim = s.1 - tim;
                            found.objective += 0.5 * fp.weight * w * (dre * dre + dim * dim);
                            found.seeds[fi][t][r].0 += fp.weight * w * dre;
                            found.seeds[fi][t][r].1 += fp.weight * w * dim;
                        }
                    }
                }
            }
        }
        found
    }

    /// Add the exact physical penalties (RF energy, SAR hinge, scan duration) to `grad`, together
    /// with the derivative of the objective to the scan duration. Returns their sum.
    fn add_penalties(&self, seq: &DiffSequence, dobj_dtr: f64, grad: &mut [f64]) -> f64 {
        let mut penalty = 0.0;
        let pen = &self.penalties;
        let energy_ut2_s = seq.rf_energy_t2_s() * 1e12;
        let tr = seq.duration_s();

        // Accumulate d(penalty)/d(energy_ut2_s) and d(loss)/d(tr).
        let mut dpen_de = 0.0;
        let mut dpen_dtr = dobj_dtr;

        if pen.rf_energy_weight > 0.0 {
            penalty += pen.rf_energy_weight * energy_ut2_s;
            dpen_de += pen.rf_energy_weight;
        }
        if pen.duration_weight > 0.0 {
            penalty += pen.duration_weight * tr;
            dpen_dtr += pen.duration_weight;
        }
        if let Some(lim) = pen.sar_limit_w_per_kg
            && pen.sar_weight > 0.0
            && tr > 0.0
        {
            let sar = pen.sar_factor * energy_ut2_s / tr;
            let excess = sar - lim;
            if excess > 0.0 {
                penalty += pen.sar_weight * excess * excess;
                let ds = 2.0 * pen.sar_weight * excess;
                dpen_de += ds * (pen.sar_factor / tr);
                dpen_dtr -= ds * (sar / tr);
            }
        }

        // Chain rule from `energy_ut2_s` and `tr` into `grad`.
        for (idx, spec) in self.params.iter().enumerate() {
            match spec.kind {
                ParamKind::RfScale { event } if dpen_de != 0.0 => {
                    if let DiffEvent::Rf(r) = &seq.events[event] {
                        let base_e_ut2_s = r.rf.energy() * 1e12;
                        grad[idx] += dpen_de * 2.0 * r.scale * base_e_ut2_s;
                    }
                }
                ParamKind::RfB1Sample { event, sample, axis } if dpen_de != 0.0 => {
                    if let DiffEvent::Rf(r) = &seq.events[event] {
                        let val = if axis == 0 { r.rf.b1[sample].0 } else { r.rf.b1[sample].1 };
                        grad[idx] += dpen_de * 2.0 * r.scale * r.scale * val * r.rf.dt * 1e12;
                    }
                }
                ParamKind::FreeDuration { .. } if dpen_dtr != 0.0 => {
                    grad[idx] += dpen_dtr;
                }
                _ => {}
            }
        }
        penalty
    }

    /// Add the penalty on jumps between consecutive `RfB1Sample` parameters of the same RF event.
    fn add_smoothness(&self, seq: &DiffSequence, penalty: &mut f64, grad: &mut [f64]) {
        if self.penalties.smoothness_weight <= 0.0 {
            return;
        }
        let want_b1 = self.want_b1();
        // Map `(event, sample, axis) -> param_idx` for fast lookup.
        let mut lookup = std::collections::HashMap::new();
        for (idx, spec) in self.params.iter().enumerate() {
            if let ParamKind::RfB1Sample { event, sample, axis } = spec.kind {
                lookup.insert((event, sample, axis), idx);
            }
        }
        for (ev_idx, ev) in seq.events.iter().enumerate() {
            if let DiffEvent::Rf(r) = ev {
                let n = r.rf.b1.len();
                if n > 1 && want_b1[ev_idx] {
                    let w = self.penalties.smoothness_weight / n as f64;
                    for k in 0..(n - 1) {
                        for axis in 0..2 {
                            let v0 = if axis == 0 { r.rf.b1[k].0 } else { r.rf.b1[k].1 } * 1e6;
                            let v1 =
                                if axis == 0 { r.rf.b1[k + 1].0 } else { r.rf.b1[k + 1].1 } * 1e6;
                            let d = v1 - v0;
                            *penalty += w * d * d;
                            if let Some(&i0) = lookup.get(&(ev_idx, k, axis)) {
                                grad[i0] -= 2.0 * w * d * 1e6;
                            }
                            if let Some(&i1) = lookup.get(&(ev_idx, k + 1, axis)) {
                                grad[i1] += 2.0 * w * d * 1e6;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Evaluate all `(field, tissue)` pairs and return physical signals + exact physical gradient
    /// `d(loss)/d(theta)`, reusing cached forward trajectories & affine maps in the backward pass.
    pub fn evaluate_physical(
        &self,
        theta: &[f64],
    ) -> Result<(ObjectiveEval, Vec<Vec<SequenceEval>>), Error> {
        self.validate()?;
        let seq = self.base.with_params(&self.params, theta)?;
        let n_ro = seq.readout_count();
        let want_rf = self.want_rf_grad();
        let caches = self.forward_all(&seq)?;
        let Judged { objective, dobj_dtr, seeds } = self.judge(&caches, n_ro, seq.duration_s());

        // Reverse-mode adjoint pass reusing cached forward state & affine maps.
        let pairs =
            (0..self.fields.len()).flat_map(|fi| (0..self.tissues.len()).map(move |ti| (fi, ti)));
        let active_pairs: Vec<(usize, usize)> = pairs
            .filter(|&(fi, ti)| seeds[fi][ti].iter().any(|&(re, im)| re != 0.0 || im != 0.0))
            .collect();
        let zero_mz = vec![0.0; n_ro];

        let back_pair = |&(fi, ti): &(usize, usize)| -> Result<Vec<f64>, Error> {
            let sgrad = backward_from_cache(
                &seq,
                &caches[fi][ti],
                ReadoutAdjoints { signals: &seeds[fi][ti], mz: &zero_mz, bz: &zero_mz },
                BackwardOptions { want_r1_r2: false, want_rf_grad: Some(&want_rf) },
            )?;
            Ok(seq.extract_grad(&self.params, &sgrad))
        };

        let grad_parts: Vec<Vec<f64>> = if active_pairs.len() >= 4 {
            active_pairs.par_iter().map(back_pair).collect::<Result<Vec<_>, _>>()?
        } else {
            active_pairs.iter().map(back_pair).collect::<Result<Vec<_>, _>>()?
        };

        let evals: Vec<Vec<SequenceEval>> =
            caches.into_iter().map(|row| row.into_iter().map(|c| c.eval).collect()).collect();

        let mut grad = vec![0.0; self.params.len()];
        for gp in grad_parts {
            for (a, b) in grad.iter_mut().zip(gp) {
                *a += b;
            }
        }
        let mut penalty = self.add_penalties(&seq, dobj_dtr, &mut grad);
        self.add_smoothness(&seq, &mut penalty, &mut grad);
        Ok((ObjectiveEval { loss: objective + penalty, objective, penalty, grad }, evals))
    }
}

/// The value of the objective and its derivatives to the scan duration and to every signal, as
/// `seeds[field][tissue][readout]`.
struct Judged {
    objective: f64,
    dobj_dtr: f64,
    seeds: Vec<Vec<Vec<(f64, f64)>>>,
}

fn signal(caches: &[Vec<ForwardCache>], field: usize, tissue: usize, readout: usize) -> (f64, f64) {
    caches[field][tissue].eval.signals[readout]
}

/// The squared difference between two signals. Its derivative to the first signal is
/// `2 * size * towards_a`, and to the second `-2 * size * towards_b`.
struct Difference {
    score: f64,
    size: f64,
    towards_a: (f64, f64),
    towards_b: (f64, f64),
}

impl Difference {
    fn complex(a: (f64, f64), b: (f64, f64)) -> Self {
        let d = (a.0 - b.0, a.1 - b.1);
        Self { score: d.0 * d.0 + d.1 * d.1, size: 1.0, towards_a: d, towards_b: d }
    }

    fn magnitude(a: (f64, f64), b: (f64, f64)) -> Self {
        const EPS: f64 = 1e-12;
        let ma = (a.0 * a.0 + a.1 * a.1 + EPS).sqrt();
        let mb = (b.0 * b.0 + b.1 * b.1 + EPS).sqrt();
        let size = ma - mb;
        Self {
            score: size * size,
            size,
            towards_a: (a.0 / ma, a.1 / ma),
            towards_b: (b.0 / mb, b.1 / mb),
        }
    }
}

impl Judged {
    /// The derivative of `-weight * score`.
    fn push_apart(
        &mut self,
        field: usize,
        (a, b): (usize, usize),
        readout: usize,
        weight: f64,
        d: &Difference,
    ) {
        let k = 2.0 * weight * d.size;
        let seed = &mut self.seeds[field][a][readout];
        seed.0 -= k * d.towards_a.0;
        seed.1 -= k * d.towards_a.1;
        let seed = &mut self.seeds[field][b][readout];
        seed.0 += k * d.towards_b.0;
        seed.1 += k * d.towards_b.1;
    }

    /// Add the energy of the signals that should vanish.
    fn suppress(
        &mut self,
        caches: &[Vec<ForwardCache>],
        field: usize,
        readout: usize,
        weight: f64,
        tissues: &[(usize, f64)],
    ) {
        for &(tissue, share) in tissues {
            let s = signal(caches, field, tissue, readout);
            self.objective += weight * share * (s.0 * s.0 + s.1 * s.1);
            let seed = &mut self.seeds[field][tissue][readout];
            seed.0 += 2.0 * weight * share * s.0;
            seed.1 += 2.0 * weight * share * s.1;
        }
    }
}

impl Objective for SequenceProblem {
    fn dim(&self) -> usize {
        self.params.len()
    }

    fn check(&self) -> Result<(), Error> {
        self.validate()
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        self.params.iter().zip(&self.scales).map(|(p, &s)| (p.lower / s, p.upper / s)).collect()
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        if x.len() != self.params.len() {
            return Err(Kind::Usage.error(format!(
                "parameter vector length {} does not match problem dimension {}",
                x.len(),
                self.params.len()
            )));
        }
        let theta = self.theta_from_x(x);
        let (mut eval, _) = self.evaluate_physical(&theta)?;
        // Chain rule: dL/dx_i = dL/dtheta_i * scales[i].
        for (g, &s) in eval.grad.iter_mut().zip(&self.scales) {
            *g *= s;
        }
        Ok(eval)
    }
}

/// Convenience helper for pulse problems starting from equilibrium `[0, 0, 1, 0, 0, 1]`.
pub fn rest_state() -> State6 {
    REST6
}
