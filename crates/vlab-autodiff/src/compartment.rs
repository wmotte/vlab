//! Exact reverse-mode automatic differentiation for coupled two-compartment Kärger / SMEX
//! diffusion-exchange models (NEXI powder-averaged sticks + extracellular space) under
//! arbitrary finite gradient waveforms `g[0..N]`.
//!
//! Enables direct gradient-based optimisation (`vlab::autodiff::optimize`) of diffusion-exchange
//! gradient waveforms for maximum exchange-time (`t_ex`) sensitivity / Fisher information under
//! amplitude, slew-rate, moment-balance, and PNS/GIRF constraints.

use super::{
    gradient::{GirfFilter, PnsConstraint, girf_forward_vjp, pns_penalty_and_grad},
    objectives::{Objective, ObjectiveEval},
};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use vlab_primitives::GAMMA;
use vlab_primitives::error::{Error, Kind};

pub use vlab_primitives::linalg::expm2x2_forward_vjp;
use vlab_primitives::linalg::{Expm2Cache, expm2x2_forward, expm2x2_vjp};

/// Parameters of a 2-compartment powder-averaged NEXI / SMEX diffusion-exchange tissue.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SmexTissue {
    /// Intra-neurite volume fraction `f in (0, 1)`.
    pub f_intra: f64,
    /// Parallel intra-neurite diffusivity `D_i` in m^2/s (e.g. `2.5e-9`).
    pub d_intra_m2_s: f64,
    /// Isotropic extracellular diffusivity `D_e` in m^2/s (e.g. `0.92e-9`).
    pub d_extra_m2_s: f64,
    /// Characteristic exchange time `t_ex = 1 / (r_ie + r_ei)` in seconds (e.g. `0.042`).
    pub t_ex_s: f64,
    /// Optional bulk transverse relaxation time `T2` in seconds (`None` = lossless).
    #[serde(default)]
    pub t2_s: Option<f64>,
}

impl SmexTissue {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.f_intra.is_finite() || !(0.0..1.0).contains(&self.f_intra) || self.f_intra <= 0.0 {
            return Err(Kind::Usage.error("SmexTissue f_intra must be in (0, 1)"));
        }
        if !self.d_intra_m2_s.is_finite()
            || self.d_intra_m2_s < 0.0
            || !self.d_extra_m2_s.is_finite()
            || self.d_extra_m2_s < 0.0
        {
            return Err(Kind::Usage.error("SmexTissue diffusivities must be finite and >= 0"));
        }
        if !self.t_ex_s.is_finite() || self.t_ex_s <= 0.0 {
            return Err(Kind::Usage.error("SmexTissue t_ex_s must be finite and > 0"));
        }
        if let Some(t2) = self.t2_s
            && (!t2.is_finite() || t2 <= 0.0)
        {
            return Err(Kind::Usage.error("SmexTissue t2_s must be finite and > 0"));
        }
        Ok(())
    }
}

/// Output of differentiable SMEX forward + reverse-mode adjoint evaluation.
#[derive(Clone, Debug)]
pub struct SmexGrad {
    /// Powder-averaged diffusion-exchange signal `S in [0, 1]`.
    pub signal: f64,
    /// Exact derivative `dS / dg[k]` w.r.t. each effective gradient step (T/m)^-1.
    pub grad_g: Vec<f64>,
    /// Exact sensitivity `dS / d(t_ex)` (s^-1).
    pub grad_t_ex: f64,
    /// Exact sensitivity `dS / d(f_intra)`.
    pub grad_f_intra: f64,
    /// Exact sensitivity `dS / d(d_intra)` ((m^2/s)^-1).
    pub grad_d_intra: f64,
    /// Exact sensitivity `dS / d(d_extra)` ((m^2/s)^-1).
    pub grad_d_extra: f64,
}

/// Number of directions, and the largest `b * D_intra` for which they keep the powder average
/// within 1e-10.
///
/// Water that spends part of the time in a stick loses `exp(-x cos^2)`, with `x` between zero and
/// `b * D_intra`. The signal per direction is a mean of such terms, whatever the exchange, and the
/// largest error of Gauss-Legendre on one of them bounds the error of the whole.
const DIRECTIONS: [(usize, f64); 9] = [
    (6, 1.0),
    (8, 3.7),
    (12, 16.0),
    (16, 43.0),
    (24, 176.0),
    (32, 514.0),
    (48, 2550.0),
    (64, 8220.0),
    (128, 30_000.0),
];

/// Directions and weights for the powder average up to attenuation `b * D_intra`.
fn directions(attenuation: f64) -> Result<&'static [(f64, f64)], Error> {
    static RULES: [OnceLock<Vec<(f64, f64)>>; DIRECTIONS.len()] =
        [const { OnceLock::new() }; DIRECTIONS.len()];
    let rule = DIRECTIONS.iter().position(|&(_, most)| attenuation <= most).ok_or_else(|| {
        Kind::Refused.error(format!(
            "b * D_intra is {attenuation:.1e}; the powder average is accurate up to 3e4"
        ))
    })?;
    Ok(RULES[rule].get_or_init(|| vlab_primitives::linalg::gauss_legendre(DIRECTIONS[rule].0)))
}

/// Compute the powder-averaged SMEX/NEXI signal `S` and exact reverse-mode derivatives
/// w.r.t. both the effective gradient waveform `g_eff` (T/m) and all tissue parameters.
///
/// If `powder_avg == false`, evaluates a single orientation along the gradient (`eps = 1.0`,
/// i.e. exact 2-pool Kärger model).
pub fn smex_forward_and_grad(
    tissue: SmexTissue,
    g_eff: &[f64],
    dt_s: f64,
    powder_avg: bool,
) -> Result<SmexGrad, Error> {
    tissue.validate()?;
    if g_eff.is_empty() || !dt_s.is_finite() || dt_s <= 0.0 || !g_eff.iter().all(|v| v.is_finite())
    {
        return Err(
            Kind::Usage.error("smex_forward_and_grad requires non-empty finite g_eff and dt_s > 0")
        );
    }
    let n = g_eff.len();
    let f = tissue.f_intra;
    let r_ie = (1.0 - f) / tissue.t_ex_s;
    let r_ei = f / tissue.t_ex_s;
    let r2 = tissue.t2_s.map_or(0.0, |t2| 1.0 / t2);

    // Precompute wavevector `q[0..=n]` and Simpson effective `q2[0..n]`.
    let mut q = vec![0.0_f64; n + 1];
    let mut q2 = vec![0.0_f64; n];
    for k in 0..n {
        q[k + 1] = q[k] + GAMMA * g_eff[k] * dt_s;
        q2[k] = (q[k] * q[k] + q[k] * q[k + 1] + q[k + 1] * q[k + 1]) / 3.0;
    }

    let orient = if powder_avg {
        directions(q2.iter().sum::<f64>() * dt_s * tissue.d_intra_m2_s)?
    } else {
        &[(1.0, 1.0)]
    };

    let mut total_sig = 0.0_f64;
    let mut bar_q2 = vec![0.0_f64; n];
    let mut bar_r_ie = 0.0_f64;
    let mut bar_r_ei = 0.0_f64;
    let mut bar_f_init = 0.0_f64;
    let mut bar_d_intra = 0.0_f64;
    let mut bar_d_extra = 0.0_f64;

    let mut states = vec![[0.0_f64; 2]; n + 1];
    let mut caches = vec![Expm2Cache::default(); n];

    for &(eps, w) in orient {
        let eps2 = eps * eps;
        let d1 = tissue.d_intra_m2_s * eps2;
        let d2 = tissue.d_extra_m2_s;
        states[0] = [f, 1.0 - f];

        // Forward pass: cache each step's matrix exponential and scalar derivatives once.
        for k in 0..n {
            let a = [
                -(q2[k] * d1 + r_ie + r2) * dt_s,
                r_ei * dt_s,
                r_ie * dt_s,
                -(q2[k] * d2 + r_ei + r2) * dt_s,
            ];
            let cache = expm2x2_forward(a);
            caches[k] = cache;
            let p = cache.p;
            let [s0, s1] = states[k];
            states[k + 1] = [p[0] * s0 + p[1] * s1, p[2] * s0 + p[3] * s1];
        }
        total_sig += w * (states[n][0] + states[n][1]);

        // Backward pass: reuse cached `P` and scalar derivatives (zero transcendental calls).
        let mut adj = [w, w];
        for k in (0..n).rev() {
            let [s0, s1] = states[k];
            let [b0, b1] = adj;
            let bar_p = [b0 * s0, b0 * s1, b1 * s0, b1 * s1];
            let cache = &caches[k];
            let bar_a = expm2x2_vjp(cache, bar_p);
            let p = cache.p;
            bar_q2[k] += -(bar_a[0] * d1 + bar_a[3] * d2) * dt_s;
            bar_d_intra += -bar_a[0] * q2[k] * eps2 * dt_s;
            bar_d_extra += -bar_a[3] * q2[k] * dt_s;
            bar_r_ie += (-bar_a[0] + bar_a[2]) * dt_s;
            bar_r_ei += (bar_a[1] - bar_a[3]) * dt_s;
            adj = [p[0] * b0 + p[2] * b1, p[1] * b0 + p[3] * b1];
        }
        bar_f_init += adj[0] - adj[1];
    }

    // Backprop from `q2[k] = (q[k]^2 + q[k]*q[k+1] + q[k+1]^2)/3` to `q` and then `g_eff`.
    let mut bar_q = vec![0.0_f64; n + 1];
    for k in 0..n {
        let b = bar_q2[k] / 3.0;
        bar_q[k] += b * (2.0 * q[k] + q[k + 1]);
        bar_q[k + 1] += b * (q[k] + 2.0 * q[k + 1]);
    }
    // Reverse prefix sum: `q[k+1] = q[k] + GAMMA * g_eff[k] * dt_s`
    let mut grad_g = vec![0.0_f64; n];
    let mut acc_q = 0.0_f64;
    for k in (0..n).rev() {
        acc_q += bar_q[k + 1];
        grad_g[k] = acc_q * GAMMA * dt_s;
    }

    let inv_tex = 1.0 / tissue.t_ex_s;
    let grad_t_ex = -(bar_r_ie * r_ie + bar_r_ei * r_ei) * inv_tex;
    let grad_f_intra = bar_f_init + (-bar_r_ie + bar_r_ei) * inv_tex;

    Ok(SmexGrad {
        signal: total_sig,
        grad_g,
        grad_t_ex,
        grad_f_intra,
        grad_d_intra: bar_d_intra,
        grad_d_extra: bar_d_extra,
    })
}

/// Differentiable optimization problem for designing a diffusion-exchange gradient waveform
/// `g[0..N]` maximizing contrast between two exchange times (`t_ex_a` vs `t_ex_b`) subject to
/// amplitude, slew-rate, zero-net-moment refocusing, optional PNS, and optional GIRF distortion.
pub struct SmexDiffProblem {
    pub tissue_a: SmexTissue,
    pub tissue_b: SmexTissue,
    pub n_steps: usize,
    pub dt_s: f64,
    pub powder_avg: bool,
    pub g_max_t_m: f64,
    pub slew_weight: f64,
    pub moment_weight: f64,
    pub pns: Option<PnsConstraint>,
    pub girf: Option<GirfFilter>,
}

impl Objective for SmexDiffProblem {
    fn dim(&self) -> usize {
        self.n_steps
    }

    fn check(&self) -> Result<(), Error> {
        let weights = [self.slew_weight, self.moment_weight];
        if self.n_steps == 0
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.0
            || !self.g_max_t_m.is_finite()
            || self.g_max_t_m <= 0.0
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(Kind::Usage.error("SmexDiffProblem: invalid steps, limits or weights"));
        }
        if let Some(gf) = &self.girf {
            gf.validate()?;
        }
        self.tissue_a.validate()?;
        self.tissue_b.validate()?;
        self.pns.as_ref().map_or(Ok(()), PnsConstraint::validate)
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(-self.g_max_t_m, self.g_max_t_m); self.n_steps]
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        self.check()?;
        if x.len() != self.n_steps || !x.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("SmexDiffProblem: x must be finite, one per step"));
        }
        // Apply optional differentiable GIRF eddy-current filter before physics evaluation.
        let g_eff = match &self.girf {
            Some(gf) => gf.forward(x, self.dt_s),
            None => x.to_vec(),
        };
        let eval_a = smex_forward_and_grad(self.tissue_a, &g_eff, self.dt_s, self.powder_avg)?;
        let eval_b = smex_forward_and_grad(self.tissue_b, &g_eff, self.dt_s, self.powder_avg)?;

        // Objective: maximize `(S_a - S_b)^2` -> minimize `-(S_a - S_b)^2`.
        let diff = eval_a.signal - eval_b.signal;
        let objective = -(diff * diff);
        let mut bar_g_eff = vec![0.0_f64; self.n_steps];
        for k in 0..self.n_steps {
            bar_g_eff[k] = -2.0 * diff * (eval_a.grad_g[k] - eval_b.grad_g[k]);
        }

        // Zero net gradient moment penalty on actual waveform: `w_m * (sum g_eff * dt)^2`.
        let mut penalty = 0.0_f64;
        if self.moment_weight > 0.0 {
            let m0: f64 = g_eff.iter().sum::<f64>() * self.dt_s;
            penalty += self.moment_weight * m0 * m0;
            let dm = 2.0 * self.moment_weight * m0 * self.dt_s;
            for v in &mut bar_g_eff {
                *v += dm;
            }
        }

        // Backprop through GIRF to nominal waveform `x`.
        let mut grad = match &self.girf {
            Some(gf) => girf_forward_vjp(gf, x, self.dt_s, &bar_g_eff),
            None => bar_g_eff,
        };

        // Slew-rate roughness penalty on nominal waveform `x`: `w_s * sum ((x[k] - x[k-1])/dt)^2 * dt`.
        if self.slew_weight > 0.0 {
            let inv_dt = 1.0 / self.dt_s;
            for k in 0..self.n_steps {
                let prev = if k == 0 { 0.0 } else { x[k - 1] };
                let s = (x[k] - prev) * inv_dt;
                penalty += self.slew_weight * s * s * self.dt_s;
                let ds = 2.0 * self.slew_weight * s;
                grad[k] += ds;
                if k > 0 {
                    grad[k - 1] -= ds;
                }
            }
            // Boundary return to zero at end
            let s_end = -x[self.n_steps - 1] * inv_dt;
            penalty += self.slew_weight * s_end * s_end * self.dt_s;
            grad[self.n_steps - 1] -= 2.0 * self.slew_weight * s_end;
        }

        // Optional differentiable PNS constraint penalty on nominal waveform `x`.
        if let Some(pns) = &self.pns {
            let (p_loss, p_grad) = pns_penalty_and_grad(pns, x, self.dt_s)?;
            penalty += p_loss;
            for (dst, src) in grad.iter_mut().zip(p_grad) {
                *dst += src;
            }
        }

        Ok(ObjectiveEval { loss: objective + penalty, objective, penalty, grad })
    }
}
