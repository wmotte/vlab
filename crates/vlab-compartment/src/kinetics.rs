//! Perfusion (DCE-MRI Tofts / Extended Tofts, DSC-MRI bolus deconvolution) and hyperpolarized
//! 13C non-equilibrium metabolic exchange kinetics.

use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};

/// Population-averaged arterial input function (Parker et al. 2006, MRM 56:993-1000).
/// Returns plasma contrast concentration `Cp(t)` in mM for `t_min >= 0`.
pub fn parker_aif_mm(t_min: f64) -> f64 {
    if !t_min.is_finite() || t_min < 0.0 {
        return 0.0;
    }
    const A1: f64 = 0.809;
    const A2: f64 = 0.330;
    const T1: f64 = 0.17046;
    const T2: f64 = 0.365;
    const SIG1: f64 = 0.0563;
    const SIG2: f64 = 0.132;
    const ALPHA: f64 = 1.050;
    const BETA: f64 = 0.1685;
    const S: f64 = 38.078;
    const TAU: f64 = 0.483;
    let inv_s2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let g1 = (A1 / (SIG1 * inv_s2pi.recip())) * (-0.5 * ((t_min - T1) / SIG1).powi(2)).exp();
    let g2 = (A2 / (SIG2 * inv_s2pi.recip())) * (-0.5 * ((t_min - T2) / SIG2).powi(2)).exp();
    let sigm = ALPHA * (-BETA * t_min).exp() / (1.0 + (-S * (t_min - TAU)).exp());
    (g1 + g2 + sigm).max(0.0)
}

/// Parameters for the Standard (`vp == 0`) or Extended (`vp > 0`) Tofts DCE-MRI model.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToftsParams {
    /// Volume transfer constant `K^trans` in min^-1 (`>= 0`).
    pub k_trans_per_min: f64,
    /// Extravascular extracellular space volume fraction `v_e` in `(0, 1]`.
    pub ve: f64,
    /// Blood plasma volume fraction `v_p` in `[0, 1]` (`0.0` for standard Tofts).
    #[serde(default)]
    pub vp: f64,
}

impl ToftsParams {
    pub fn validate(&self) -> Result<(), Error> {
        if !(self.k_trans_per_min.is_finite()
            && self.k_trans_per_min >= 0.0
            && self.ve.is_finite()
            && self.ve > 0.0
            && self.ve <= 1.0
            && self.vp.is_finite()
            && self.vp >= 0.0
            && self.vp <= 1.0)
        {
            return Err(Kind::Usage.error(
                "invalid Tofts parameters (require Ktrans >= 0, 0 < ve <= 1, 0 <= vp <= 1)",
            ));
        }
        Ok(())
    }
}

/// Exact O(N) piecewise-linear exponential convolution for the Extended Tofts model:
/// `Ct(t) = vp * Cp(t) + Ktrans * integral_0^t Cp(tau) * exp(-kep * (t - tau)) dtau` (mM).
pub fn simulate_extended_tofts(
    times_s: &[f64],
    cp_mm: &[f64],
    params: ToftsParams,
) -> Result<Vec<f64>, Error> {
    params.validate()?;
    if times_s.len() < 2 || times_s.len() != cp_mm.len() {
        return Err(Kind::Usage.error("DCE requires >= 2 time points with matching cp_mm"));
    }
    for w in times_s.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(Kind::Usage.error("DCE times_s must be finite and strictly increasing"));
        }
    }
    if !cp_mm.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("DCE cp_mm must be finite"));
    }
    let kep_s = (params.k_trans_per_min / params.ve) / 60.0;
    let ktrans_s = params.k_trans_per_min / 60.0;
    let mut conv = 0.0_f64;
    let mut ct = Vec::with_capacity(times_s.len());
    ct.push(params.vp * cp_mm[0]);
    for i in 1..times_s.len() {
        let dt = times_s[i] - times_s[i - 1];
        let c0 = cp_mm[i - 1];
        let c1 = cp_mm[i];
        let x = kep_s * dt;
        // Exact integral of linear Cp(u) = c0 + (c1-c0)*(u/dt) against exp(-kep*(dt-u)) over [0, dt].
        let step_int = if x < 1e-6 {
            dt * (0.5 * (c0 + c1) - x * (c0 / 3.0 + c1 / 6.0))
        } else {
            let e = (-x).exp();
            let phi1 = (1.0 - e) / x;
            let phi2 = (1.0 - phi1) / x;
            dt * (c0 * (phi1 - phi2) + c1 * phi2)
        };
        conv = conv * (-x).exp() + step_int;
        ct.push(params.vp * c1 + ktrans_s * conv);
    }
    Ok(ct)
}

/// Spoiled-GRE DCE-MRI signal curve `S(t)` from tissue concentration `ct_mm` (mM).
pub fn dce_spgr_signal(
    ct_mm: &[f64],
    t1_0_s: f64,
    r1_per_mm_s: f64,
    tr_s: f64,
    flip_deg: f64,
    s0: f64,
) -> Result<Vec<f64>, Error> {
    if !(t1_0_s > 0.0 && r1_per_mm_s >= 0.0 && tr_s > 0.0 && flip_deg > 0.0 && s0 >= 0.0)
        || ![t1_0_s, r1_per_mm_s, tr_s, flip_deg, s0].iter().chain(ct_mm).all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid DCE SPGR signal parameters"));
    }
    let (sa, ca) = flip_deg.to_radians().sin_cos();
    let r1_0 = 1.0 / t1_0_s;
    Ok(ct_mm
        .iter()
        .map(|&c| {
            let r1 = (r1_0 + r1_per_mm_s * c.max(0.0)).max(1e-9);
            let e1 = (-tr_s * r1).exp();
            s0 * sa * (1.0 - e1) / (1.0 - ca * e1)
        })
        .collect())
}

/// Zero-allocation SSE evaluation for Extended Tofts fitting.
#[inline]
fn tofts_sse(times_s: &[f64], cp_mm: &[f64], ct_mm: &[f64], params: ToftsParams) -> f64 {
    let kep_s = (params.k_trans_per_min / params.ve) / 60.0;
    let ktrans_s = params.k_trans_per_min / 60.0;
    let mut conv = 0.0_f64;
    let d0 = params.vp * cp_mm[0] - ct_mm[0];
    let mut sse = d0 * d0;
    for i in 1..times_s.len() {
        let dt = times_s[i] - times_s[i - 1];
        let c0 = cp_mm[i - 1];
        let c1 = cp_mm[i];
        let x = kep_s * dt;
        let (e, step_int) = if x < 1e-6 {
            ((-x).exp(), dt * (0.5 * (c0 + c1) - x * (c0 / 3.0 + c1 / 6.0)))
        } else {
            let e = (-x).exp();
            let phi1 = (1.0 - e) / x;
            let phi2 = (1.0 - phi1) / x;
            (e, dt * (c0 * (phi1 - phi2) + c1 * phi2))
        };
        conv = conv * e + step_int;
        let d = (params.vp * c1 + ktrans_s * conv) - ct_mm[i];
        sse += d * d;
    }
    sse
}

/// Fit Extended Tofts `(Ktrans, ve, vp)` to measured `ct_mm(t)` using coordinate/Nelder-Mead
/// refinement initialized from a coarse grid search.
pub fn fit_extended_tofts(
    times_s: &[f64],
    cp_mm: &[f64],
    ct_mm: &[f64],
    allow_vp: bool,
) -> Result<(ToftsParams, f64), Error> {
    if times_s.len() < 3 || times_s.len() != cp_mm.len() || times_s.len() != ct_mm.len() {
        return Err(Kind::Usage.error("DCE fit requires >= 3 matching samples"));
    }
    for w in times_s.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(Kind::Usage.error("DCE times_s must be finite and strictly increasing"));
        }
    }
    if !cp_mm.iter().all(|v| v.is_finite()) || !ct_mm.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("DCE cp_mm and ct_mm must be finite"));
    }
    let loss = |p: ToftsParams| -> f64 {
        if p.validate().is_err() {
            return f64::INFINITY;
        }
        tofts_sse(times_s, cp_mm, ct_mm, p)
    };
    let mut best = ToftsParams { k_trans_per_min: 0.1, ve: 0.25, vp: 0.0 };
    let mut best_l = f64::INFINITY;
    let vp_grid: &[f64] = if allow_vp { &[0.0, 0.02, 0.05, 0.10] } else { &[0.0] };
    for &kt in &[0.02, 0.05, 0.10, 0.20, 0.40, 0.80] {
        for &ve in &[0.05, 0.15, 0.30, 0.50, 0.80] {
            for &vp in vp_grid {
                let cand = ToftsParams { k_trans_per_min: kt, ve, vp };
                let l = loss(cand);
                if l < best_l {
                    best_l = l;
                    best = cand;
                }
            }
        }
    }
    // Pattern search refinement to high precision.
    let mut step = [0.05, 0.05, if allow_vp { 0.02 } else { 0.0 }];
    for _ in 0..40 {
        let mut improved = false;
        for axis in 0..3 {
            if step[axis] == 0.0 {
                continue;
            }
            for dir in [-1.0, 1.0] {
                let mut cand = best;
                match axis {
                    0 => cand.k_trans_per_min = (cand.k_trans_per_min + dir * step[0]).max(0.0),
                    1 => cand.ve = (cand.ve + dir * step[1]).clamp(1e-4, 1.0),
                    2 => cand.vp = (cand.vp + dir * step[2]).clamp(0.0, 1.0),
                    _ => {}
                }
                let l = loss(cand);
                if l < best_l {
                    best_l = l;
                    best = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            for s in &mut step {
                *s *= 0.5;
            }
            if step[0] < 1e-7 && step[1] < 1e-7 {
                break;
            }
        }
    }
    let rms = (best_l / times_s.len() as f64).sqrt();
    Ok((best, rms))
}

/// Gamma-variate DSC-MRI bolus curve `C(t) = A * ((t - t0)/beta)^alpha * exp(-(t - t0)/beta)`
/// normalized to unit integral times `area`.
pub fn gamma_variate_bolus(
    times_s: &[f64],
    t0_s: f64,
    alpha: f64,
    beta_s: f64,
    peak: f64,
) -> Vec<f64> {
    if alpha <= 0.0 || beta_s <= 0.0 {
        return vec![0.0; times_s.len()];
    }
    let norm = (alpha / std::f64::consts::E).powf(alpha);
    times_s
        .iter()
        .map(|&t| {
            let dt = t - t0_s;
            if dt <= 0.0 {
                0.0
            } else {
                let u = dt / beta_s;
                peak * (u.powf(alpha) * (-u).exp()) / norm
            }
        })
        .collect()
}

/// DSC-MRI T2*-weighted bolus signal `S(t) = S0 * exp(-TE * r2star * C(t))`.
pub fn simulate_dsc_signal(ct_mm: &[f64], te_s: f64, r2star_per_mm_s: f64, s0: f64) -> Vec<f64> {
    ct_mm.iter().map(|&c| s0 * (-te_s * r2star_per_mm_s * c.max(0.0)).exp()).collect()
}

/// Largest deviation of a DSC time step from the mean step, as a part of it.
const MAX_DSC_JITTER: f64 = 1e-3;

/// Quantitative perfusion summary extracted from a DSC-MRI bolus passage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DscPerfusionResult {
    pub delta_r2star: Vec<f64>,
    pub rcbv: f64,
    pub rcbf_per_s: f64,
    pub mtt_s: f64,
    pub ttp_s: f64,
}

/// Extract rCBV, rCBF (via Tikhonov-regularized Volterra deconvolution), MTT, and TTP from a
/// DSC-MRI signal curve and arterial input concentration `aif_mm(t)`. The deconvolution counts with
/// one step, so the times must rise evenly; a signal of zero has no concentration.
pub fn analyze_dsc_bolus(
    times_s: &[f64],
    aif_mm: &[f64],
    signal: &[f64],
    te_s: f64,
    r2star_per_mm_s: f64,
    reg_frac: f64,
) -> Result<DscPerfusionResult, Error> {
    let n = times_s.len();
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if n < 4 || aif_mm.len() != n || signal.len() != n {
        return Err(Kind::Usage.error("DSC requires >= 4 times with matching aif_mm and signal"));
    }
    if !positive(te_s) || !positive(r2star_per_mm_s) {
        return Err(Kind::Usage.error("DSC te_s and r2star_per_mm_s must be finite and > 0"));
    }
    if !(reg_frac.is_finite() && reg_frac >= 0.0) {
        return Err(Kind::Usage.error("DSC reg_frac must be finite and >= 0"));
    }
    if !signal.iter().all(|&v| positive(v)) {
        return Err(Kind::Usage.error("DSC signal must be finite and > 0 at every time"));
    }
    if !aif_mm.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("DSC aif_mm must be finite"));
    }
    let step = (times_s[n - 1] - times_s[0]) / (n - 1) as f64;
    if !positive(step)
        || !times_s.windows(2).all(|w| ((w[1] - w[0]) - step).abs() <= MAX_DSC_JITTER * step)
    {
        return Err(Kind::Usage.error(
            "DSC times_s must rise in equal steps; resample the signal and the aif_mm first",
        ));
    }
    if n > 4096 {
        return Err(
            Kind::Refused.error(format!("DSC time series length {n} exceeds dense cap 4096"))
        );
    }
    let s0 = signal[0];
    let delta_r2star: Vec<f64> = signal.iter().map(|&s| (-(s / s0).ln() / te_s).max(0.0)).collect();
    let ct: Vec<f64> = delta_r2star.iter().map(|&dr| dr / r2star_per_mm_s).collect();

    let trapz = |ys: &[f64]| -> f64 {
        let mut s = 0.0;
        for i in 1..n {
            s += 0.5 * (ys[i - 1] + ys[i]) * (times_s[i] - times_s[i - 1]);
        }
        s
    };
    let area_aif = trapz(aif_mm);
    if !positive(area_aif) {
        return Err(Kind::Usage.error("DSC aif_mm must have a positive area"));
    }
    let area_t = trapz(&ct);
    let rcbv = area_t / area_aif;

    // Assemble lower-triangular normal equations (A^T A + lam I) h = A^T ct directly from `aif_mm`
    // without allocating `A` (`n x n`), then factorize in-place with Cholesky (`1/3` peak memory).
    // Causal trapezoidal Volterra row k (k >= 1): a_{k,j} = w_{k,j} * dt * aif_mm[k - j] for j <= k.
    let aif_dt: Vec<f64> = aif_mm.iter().map(|&v| v * step).collect();
    let mut ata = vec![0.0_f64; n * n];
    let mut atb = vec![0.0_f64; n];
    for k in 1..n {
        let ck = ct[k];
        for i in 0..=k {
            let wi = if i == 0 || i == k { 0.5 } else { 1.0 };
            let aki = wi * aif_dt[k - i];
            atb[i] += aki * ck;
            let row_off = i * n;
            // Lower triangle `j <= i` only (needed for in-place Cholesky).
            for j in 0..=i {
                let wj = if j == 0 || j == k { 0.5 } else { 1.0 };
                ata[row_off + j] += aki * (wj * aif_dt[k - j]);
            }
        }
    }
    let mut diag_max = 0.0_f64;
    for i in 0..n {
        diag_max = diag_max.max(ata[i * n + i]);
    }
    let lam = (reg_frac.max(1e-6) * diag_max).max(1e-15);
    for i in 0..n {
        ata[i * n + i] += lam;
    }
    let h = solve_spd_in_place(&mut ata, &mut atb, n)
        .ok_or_else(|| Kind::Unsettled.error("singular DSC deconvolution system"))?;
    let rcbf_per_s = h.iter().copied().fold(0.0_f64, f64::max);
    let mtt_s = if rcbf_per_s > 1e-12 { rcbv / rcbf_per_s } else { 0.0 };
    let (ttp_idx, _) = ct.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap_or((0, &0.0));
    Ok(DscPerfusionResult { delta_r2star, rcbv, rcbf_per_s, mtt_s, ttp_s: times_s[ttp_idx] })
}

/// In-place Cholesky solver for an `n x n` SPD system `A x = b` (reads lower triangle of `a` and
/// overwrites it with `L`, overwriting `b` with `x`).
fn solve_spd_in_place(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for i in 0..n {
        let i_row = i * n;
        for j in 0..=i {
            let j_row = j * n;
            let mut sum = a[i_row + j];
            for k in 0..j {
                sum -= a[i_row + k] * a[j_row + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                a[i_row + j] = sum.sqrt();
            } else {
                a[i_row + j] = sum / a[j_row + j];
            }
        }
    }
    for i in 0..n {
        let i_row = i * n;
        let mut sum = b[i];
        for k in 0..i {
            sum -= a[i_row + k] * b[k];
        }
        b[i] = sum / a[i_row + i];
    }
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in (i + 1)..n {
            sum -= a[k * n + i] * b[k];
        }
        b[i] = sum / a[i * n + i];
    }
    Some(b.to_vec())
}

/// Hyperpolarized 13C multi-site non-equilibrium metabolic exchange parameters
/// (`Pyruvate <-> Lactate`, `Pyruvate -> Bicarbonate`) with per-TR RF flip consumption.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HyperpolC13Spec {
    /// Pyruvate T1 decay time in seconds (decays toward `Mz = 0`, not thermal equilibrium).
    pub t1_pyr_s: f64,
    /// Lactate T1 decay time in seconds.
    pub t1_lac_s: f64,
    /// Bicarbonate T1 decay time in seconds.
    #[serde(default = "default_t1_bic")]
    pub t1_bic_s: f64,
    /// Forward pyruvate -> lactate conversion rate `k_PL` (1/s).
    pub k_pl_per_s: f64,
    /// Backward lactate -> pyruvate rate `k_LP` (1/s, default 0).
    #[serde(default)]
    pub k_lp_per_s: f64,
    /// Forward pyruvate -> bicarbonate conversion rate `k_PB` (1/s, default 0).
    #[serde(default)]
    pub k_pb_per_s: f64,
    /// Repetition time between RF readouts in seconds.
    pub tr_s: f64,
    /// Number of TR steps to simulate.
    pub n_steps: usize,
    /// Per-TR flip angle (degrees) for pyruvate (length 1 for constant, or `n_steps` for VFA).
    pub flip_pyr_deg: Vec<f64>,
    /// Per-TR flip angle (degrees) for lactate (length 1 or `n_steps`).
    pub flip_lac_deg: Vec<f64>,
    /// Per-TR flip angle (degrees) for bicarbonate (length 1 or `n_steps`).
    #[serde(default)]
    pub flip_bic_deg: Vec<f64>,
    /// Initial hyperpolarized pyruvate longitudinal magnetization at `t = 0`.
    #[serde(default = "default_one")]
    pub m0_pyr: f64,
    /// Optional per-TR pyruvate arterial inflow rate `u_P[n]` (per second) injected during TR `n`.
    #[serde(default)]
    pub inflow_pyr_per_s: Vec<f64>,
}

fn default_t1_bic() -> f64 {
    25.0
}
fn default_one() -> f64 {
    1.0
}

/// Output time courses of a hyperpolarized 13C metabolic exchange simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HyperpolC13Result {
    pub times_s: Vec<f64>,
    pub mz_pyr: Vec<f64>,
    pub mz_lac: Vec<f64>,
    pub mz_bic: Vec<f64>,
    pub signal_pyr: Vec<f64>,
    pub signal_lac: Vec<f64>,
    pub signal_bic: Vec<f64>,
    /// Area-under-curve lactate-to-pyruvate ratio (`AUC_lac / AUC_pyr`).
    pub auc_lac_pyr_ratio: f64,
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Exact 3x3 matrix exponential via scaling-and-squaring + degree-10 Taylor series.
fn expm3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let norm = a.iter().map(|row| row.iter().map(|v| v.abs()).sum::<f64>()).fold(0.0_f64, f64::max);
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    let scale = 2.0_f64.powi(-(s as i32));
    let mut b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            b[i][j] = a[i][j] * scale;
        }
    }
    let mut res = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut term = res;
    for k in 1..=12 {
        term = mat3_mul(term, b);
        let inv_k = 1.0 / k as f64;
        for i in 0..3 {
            for j in 0..3 {
                term[i][j] *= inv_k;
                res[i][j] += term[i][j];
            }
        }
    }
    for _ in 0..s {
        res = mat3_mul(res, res);
    }
    res
}

/// Simulate hyperpolarized 13C non-equilibrium metabolic exchange (`Pyruvate <-> Lactate`,
/// `Pyruvate -> Bicarbonate`) with exact matrix exponential evolution and RF flip consumption.
pub fn simulate_hyperpol_c13(spec: &HyperpolC13Spec) -> Result<HyperpolC13Result, Error> {
    if spec.n_steps == 0
        || !(spec.t1_pyr_s > 0.0
            && spec.t1_lac_s > 0.0
            && spec.t1_bic_s > 0.0
            && spec.tr_s > 0.0
            && spec.k_pl_per_s >= 0.0
            && spec.k_lp_per_s >= 0.0
            && spec.k_pb_per_s >= 0.0
            && spec.m0_pyr >= 0.0)
        || ![
            spec.t1_pyr_s,
            spec.t1_lac_s,
            spec.t1_bic_s,
            spec.tr_s,
            spec.k_pl_per_s,
            spec.k_lp_per_s,
            spec.k_pb_per_s,
            spec.m0_pyr,
        ]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid hyperpolarized 13C kinetic parameters"));
    }
    if !spec.inflow_pyr_per_s.iter().all(|&u| u.is_finite() && u >= 0.0) {
        return Err(Kind::Usage.error("inflow_pyr_per_s must be finite and >= 0"));
    }
    let pick = |v: &[f64], i: usize, def: f64| -> Result<f64, Error> {
        let ang = if v.is_empty() {
            def
        } else if v.len() == 1 {
            v[0]
        } else if v.len() == spec.n_steps {
            v[i]
        } else {
            return Err(Kind::Usage.error("13C flip angle schedule must have length 1 or n_steps"));
        };
        if !ang.is_finite() || !(0.0..=180.0).contains(&ang) {
            return Err(Kind::Usage.error("13C flip angles must lie in [0, 180] deg"));
        }
        Ok(ang.to_radians())
    };
    if !spec.inflow_pyr_per_s.is_empty() && spec.inflow_pyr_per_s.len() != spec.n_steps {
        return Err(Kind::Usage.error("inflow_pyr_per_s must be empty or have length n_steps"));
    }

    let rp = 1.0 / spec.t1_pyr_s;
    let rl = 1.0 / spec.t1_lac_s;
    let rb = 1.0 / spec.t1_bic_s;
    let rate = [
        [-(rp + spec.k_pl_per_s + spec.k_pb_per_s), spec.k_lp_per_s, 0.0],
        [spec.k_pl_per_s, -(rl + spec.k_lp_per_s), 0.0],
        [spec.k_pb_per_s, 0.0, -rb],
    ];
    let mut a_dt = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_dt[i][j] = rate[i][j] * spec.tr_s;
        }
    }
    let e_dt = expm3(a_dt);
    // Exact midpoint/Simpson inflow integral matrix for constant inflow during TR:
    let mut a_half = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_half[i][j] = 0.5 * a_dt[i][j];
        }
    }
    let e_half = expm3(a_half);

    let mut m = [spec.m0_pyr, 0.0, 0.0];
    let mut times_s = Vec::with_capacity(spec.n_steps);
    let mut mz_pyr = Vec::with_capacity(spec.n_steps);
    let mut mz_lac = Vec::with_capacity(spec.n_steps);
    let mut mz_bic = Vec::with_capacity(spec.n_steps);
    let mut signal_pyr = Vec::with_capacity(spec.n_steps);
    let mut signal_lac = Vec::with_capacity(spec.n_steps);
    let mut signal_bic = Vec::with_capacity(spec.n_steps);

    for n in 0..spec.n_steps {
        let ap = pick(&spec.flip_pyr_deg, n, 10.0)?;
        let al = pick(&spec.flip_lac_deg, n, 20.0)?;
        let ab = pick(&spec.flip_bic_deg, n, 20.0)?;
        times_s.push(n as f64 * spec.tr_s);
        mz_pyr.push(m[0]);
        mz_lac.push(m[1]);
        mz_bic.push(m[2]);
        signal_pyr.push(m[0] * ap.sin());
        signal_lac.push(m[1] * al.sin());
        signal_bic.push(m[2] * ab.sin());

        // RF flip consumption.
        let post = [m[0] * ap.cos(), m[1] * al.cos(), m[2] * ab.cos()];
        let mut next = [0.0; 3];
        for i in 0..3 {
            next[i] = e_dt[i][0] * post[0] + e_dt[i][1] * post[1] + e_dt[i][2] * post[2];
        }
        if let Some(&u_p) = spec.inflow_pyr_per_s.get(n)
            && u_p > 0.0
        {
            // Simpson quadrature of integral_0^TR exp(A*(TR-s)) [u_p, 0, 0]^T ds.
            let w = spec.tr_s / 6.0;
            for i in 0..3 {
                let f0 = e_dt[i][0] * u_p;
                let fm = e_half[i][0] * u_p;
                let f1 = if i == 0 { u_p } else { 0.0 };
                next[i] += w * (f0 + 4.0 * fm + f1);
            }
        }
        m = next;
    }
    let auc_p: f64 = signal_pyr.iter().sum();
    let auc_l: f64 = signal_lac.iter().sum();
    let auc_lac_pyr_ratio = if auc_p.abs() > 1e-30 { auc_l / auc_p } else { 0.0 };
    Ok(HyperpolC13Result {
        times_s,
        mz_pyr,
        mz_lac,
        mz_bic,
        signal_pyr,
        signal_lac,
        signal_bic,
        auc_lac_pyr_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dce_extended_tofts_matches_closed_form_and_fits_accurately() {
        let times_s: Vec<f64> = (0..60).map(|i| i as f64 * 5.0).collect();
        let cp: Vec<f64> = times_s.iter().map(|&t| parker_aif_mm(t / 60.0)).collect();
        let true_p = ToftsParams { k_trans_per_min: 0.25, ve: 0.35, vp: 0.04 };
        let ct = simulate_extended_tofts(&times_s, &cp, true_p).unwrap();
        let sig = dce_spgr_signal(&ct, 1.2, 4.5, 0.005, 15.0, 100.0).unwrap();
        assert!(sig[10] > sig[0], "contrast enhancement must increase SPGR signal");
        let (fit_p, rms) = fit_extended_tofts(&times_s, &cp, &ct, true).unwrap();
        assert!(rms < 1e-4, "DCE fit rms={rms:.3e}");
        assert!((fit_p.k_trans_per_min - true_p.k_trans_per_min).abs() < 1e-3);
        assert!(fit_p.ve - true_p.ve < 1e-3 && (fit_p.ve - true_p.ve).abs() < 1e-3);
        assert!((fit_p.vp - true_p.vp).abs() < 1e-3);

        // Adversarial regression: non-increasing / NaN times_s must be refused cleanly, never returning Ok(inf).
        assert!(
            fit_extended_tofts(&[0.0, 5.0, 5.0], &[0.0, 1.0, 1.0], &[0.0, 0.2, 0.2], true).is_err()
        );
        assert!(
            fit_extended_tofts(&[0.0, f64::NAN, 10.0], &[0.0, 1.0, 1.0], &[0.0, 0.2, 0.2], false)
                .is_err()
        );
        assert!(simulate_extended_tofts(&[0.0, 5.0], &[0.0, f64::NAN], true_p).is_err());
        assert!(dce_spgr_signal(&[f64::NAN], 1.2, 4.5, 0.005, 15.0, 100.0).is_err());
        // Adversarial OOM guard on DSC dense matrix length.
        let big_t: Vec<f64> = (0..4097).map(|i| i as f64).collect();
        assert!(analyze_dsc_bolus(&big_t, &big_t, &vec![1.0; 4097], 0.03, 80.0, 1e-3).is_err());
    }

    #[test]
    fn dsc_bolus_recovers_rcbv_and_mtt() {
        let times_s: Vec<f64> = (0..60).map(|i| i as f64 * 1.0).collect();
        let aif = gamma_variate_bolus(&times_s, 10.0, 3.0, 1.5, 4.0);
        // True residue R(t) = exp(-t / MTT) with rCBV = 0.05, MTT = 5.0 s -> rCBF = 0.01 / s.
        let mtt_true = 5.0;
        let rcbf_true = 0.01;
        let dt = 1.0;
        let mut ct = vec![0.0_f64; times_s.len()];
        for i in 1..times_s.len() {
            for j in 0..=i {
                let w = if j == 0 || j == i { 0.5 } else { 1.0 };
                ct[i] +=
                    w * dt * rcbf_true * aif[j] * (-(times_s[i] - times_s[j]) / mtt_true).exp();
            }
        }
        let sig = simulate_dsc_signal(&ct, 0.030, 80.0, 1000.0);
        let res = analyze_dsc_bolus(&times_s, &aif, &sig, 0.030, 80.0, 1e-3).unwrap();
        // Without noise the regularisation is what is left: it flattens the peak of the residue.
        assert!((res.rcbv - 0.05).abs() < 0.001, "rCBV={:.5}", res.rcbv);
        assert!((res.rcbf_per_s - rcbf_true).abs() < 0.001, "rCBF={:.5}", res.rcbf_per_s);
        assert!((res.mtt_s - mtt_true).abs() < 0.6, "MTT={:.3}", res.mtt_s);
        // Hardly any of it leaves the true flow.
        let sharp = analyze_dsc_bolus(&times_s, &aif, &sig, 0.030, 80.0, 1e-6).unwrap();
        assert!((sharp.rcbf_per_s - rcbf_true).abs() < 0.0002, "rCBF={:.5}", sharp.rcbf_per_s);
        assert!((sharp.mtt_s - mtt_true).abs() < 0.1, "MTT={:.3}", sharp.mtt_s);

        let run = |times: &[f64], aif: &[f64], sig: &[f64]| {
            analyze_dsc_bolus(times, aif, sig, 0.030, 80.0, 1e-3)
        };
        // Uneven times once gave rCBF 0.0032 and MTT 15.5 s, falling times an MTT of -2e30 s.
        let mut uneven = times_s.clone();
        uneven[30..].iter_mut().for_each(|t| *t += 5.0);
        assert!(run(&uneven, &aif, &sig).is_err());
        let falling: Vec<f64> = times_s.iter().rev().copied().collect();
        assert!(run(&falling, &aif, &sig).is_err());
        assert!(run(&[7.0; 60], &aif, &sig).is_err());
        // One sample of zero once gave an rCBF of 42 per second.
        for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad = sig.clone();
            bad[20] = wrong;
            assert!(run(&times_s, &aif, &bad).is_err(), "signal {wrong}");
        }
        let mut bad = aif.clone();
        bad[3] = f64::NAN;
        assert!(run(&times_s, &bad, &sig).is_err());
        assert!(run(&times_s, &[0.0; 60], &sig).is_err());
        assert!(analyze_dsc_bolus(&times_s, &aif, &sig, f64::NAN, 80.0, 1e-3).is_err());
        assert!(analyze_dsc_bolus(&times_s, &aif, &sig, 0.030, 80.0, f64::NAN).is_err());
        // Rounding in the times, as in a file with milliseconds, is no reason to refuse.
        let rounded: Vec<f64> = times_s.iter().map(|t| t * 1.4999).collect();
        assert!(run(&rounded, &aif, &sig).is_ok());
    }

    #[test]
    fn hyperpol_c13_matches_exact_analytical_two_site_formula() {
        let t1p = 40.0;
        let t1l = 25.0;
        let kpl = 0.05;
        let spec = HyperpolC13Spec {
            t1_pyr_s: t1p,
            t1_lac_s: t1l,
            t1_bic_s: 20.0,
            k_pl_per_s: kpl,
            k_lp_per_s: 0.0,
            k_pb_per_s: 0.0,
            tr_s: 1.0,
            n_steps: 30,
            flip_pyr_deg: vec![0.0],
            flip_lac_deg: vec![0.0],
            flip_bic_deg: vec![0.0],
            m0_pyr: 1.0,
            inflow_pyr_per_s: Vec::new(),
        };
        let res = simulate_hyperpol_c13(&spec).unwrap();
        let rp_eff = 1.0 / t1p + kpl;
        let rl = 1.0 / t1l;
        for (i, &t) in res.times_s.iter().enumerate() {
            let exact_p = (-rp_eff * t).exp();
            let exact_l = kpl * ((-rp_eff * t).exp() - (-rl * t).exp()) / (rl - rp_eff);
            assert!((res.mz_pyr[i] - exact_p).abs() < 1e-12);
            assert!((res.mz_lac[i] - exact_l).abs() < 1e-12);
        }
        // Non-zero flip angles consume hyperpolarized magnetization faster than T1 alone.
        let mut consumed = spec;
        consumed.flip_pyr_deg = vec![20.0];
        consumed.flip_lac_deg = vec![30.0];
        let res2 = simulate_hyperpol_c13(&consumed).unwrap();
        assert!(res2.mz_pyr[10] < res.mz_pyr[10] * 0.6);
        assert!(res2.auc_lac_pyr_ratio > 0.0);
        // Inflow below zero or not a number was once left out without a word.
        for wrong in [-0.1, f64::NAN] {
            let mut bad = consumed.clone();
            bad.inflow_pyr_per_s = vec![wrong; 30];
            assert!(simulate_hyperpol_c13(&bad).is_err());
        }
    }
}
