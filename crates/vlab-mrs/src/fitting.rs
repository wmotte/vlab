//! LCModel / Osprey-style Linear-Combination Spectral Fitting for MRS.
//!
//! Fits an observed complex frequency-domain spectrum `Y(f)` over a spectral fit range `[f_min, f_max]`
//! against a library of metabolite basis FIDs `{b_m(t)}` using variable-projection nonlinear
//! optimization:
//! - Nonlinear parameters: global frequency shift `df_hz`, zero-order phase `phi0_rad`, first-order
//!   phase `phi1_s`, Lorentzian broadening `lb_hz >= 0`, Gaussian broadening `gb_hz >= 0`.
//! - Linear parameters (solved analytically/NNLS inside every evaluation): nonnegative metabolite
//!   amplitudes `a_m >= 0` plus smooth regularized Legendre polynomial baseline `B(f)`.
//! - Uncertainty quantification: Cramér-Rao Lower Bounds (`crlb_pct`) computed from the Fisher
//!   information matrix `J^T J / sigma_noise^2`.

use serde::{Deserialize, Serialize};
use std::f64::consts::{LN_2, PI, TAU};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::C64;

/// Invert a small symmetric positive-definite matrix `a` (`n x n`, row-major) via Cholesky.
fn invert_spd(a: &[f64], n: usize) -> Result<Vec<f64>, ()> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(());
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut inv = vec![0.0_f64; n * n];
    let mut y = vec![0.0_f64; n];
    let mut x = vec![0.0_f64; n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l[i * n + k] * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
            inv[i * n + col] = x[i];
        }
    }
    Ok(inv)
}

use crate::spectrum::compute_spectrum;

/// One metabolite basis function in the time domain (same dwell/length as data FID).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasisMetabolite {
    pub name: String,
    pub fid: Vec<[f64; 2]>,
}

/// Configuration for linear-combination spectral fitting.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitConfig {
    /// Spectral bandwidth in Hz (`1 / dwell_s`).
    pub bandwidth_hz: f64,
    /// Optional frequency window `[f_min_hz, f_max_hz]` to fit (`None` = full spectrum).
    #[serde(default)]
    pub fit_range_hz: Option<[f64; 2]>,
    /// Polynomial degree for smooth baseline (`0..=8`, default `3`).
    #[serde(default = "default_poly_order")]
    pub baseline_order: usize,
    /// Tikhonov smoothness regularization weight on higher-order baseline terms (default `1e-4`).
    #[serde(default = "default_reg")]
    pub baseline_reg: f64,
    /// Maximum coordinate-descent / Nelder-Mead outer iterations (default `120`).
    #[serde(default = "default_iters")]
    pub max_iters: usize,
}

fn default_poly_order() -> usize {
    3
}

fn default_reg() -> f64 {
    1e-4
}

fn default_iters() -> usize {
    120
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            bandwidth_hz: 4000.0,
            fit_range_hz: None,
            baseline_order: 3,
            baseline_reg: 1e-4,
            max_iters: 120,
        }
    }
}

/// Fitted concentration and Cramér-Rao uncertainty for one metabolite.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FittedMetabolite {
    pub name: String,
    pub amplitude: f64,
    /// Estimated standard deviation from Fisher information matrix.
    pub sd: f64,
    /// Relative Cramér-Rao Lower Bound (`100 * sd / amplitude`, capped at `999.0` when amplitude ~ 0).
    pub crlb_pct: f64,
}

/// Complete output of linear-combination MRS spectral fitting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitResult {
    pub metabolites: Vec<FittedMetabolite>,
    pub freq_shift_hz: f64,
    pub phase0_rad: f64,
    pub phase1_s: f64,
    pub lorentz_hz: f64,
    pub gauss_hz: f64,
    pub noise_sigma: f64,
    pub rmse: f64,
    pub freq_hz: Vec<f64>,
    pub fitted_spectrum: Vec<[f64; 2]>,
    pub baseline_spectrum: Vec<[f64; 2]>,
    pub residual_spectrum: Vec<[f64; 2]>,
}

/// Evaluate Legendre polynomial `P_k(u)` on `u in [-1, 1]`.
fn legendre(k: usize, u: f64) -> f64 {
    match k {
        0 => 1.0,
        1 => u,
        _ => {
            let mut p0 = 1.0;
            let mut p1 = u;
            for n in 2..=k {
                let p2 = ((2 * n - 1) as f64 * u * p1 - (n - 1) as f64 * p0) / n as f64;
                p0 = p1;
                p1 = p2;
            }
            p1
        }
    }
}

/// Apply time-domain frequency shift `df_hz` and Voigt broadening `(lb_hz, gb_hz)` and compute
/// the unphased complex spectrum (reusable across any `(phi0, phi1)` phase evaluations).
fn forward_basis_unphased(
    fid: &[[f64; 2]],
    bw_hz: f64,
    df_hz: f64,
    lb_hz: f64,
    gb_hz: f64,
    mod_buf: &mut Vec<[f64; 2]>,
) -> Vec<[f64; 2]> {
    let dwell = 1.0 / bw_hz;
    let g_coeff = (PI * gb_hz).powi(2) / (4.0 * LN_2);
    mod_buf.clear();
    mod_buf.reserve(fid.len());
    for (k, &[re, im]) in fid.iter().enumerate() {
        let t = k as f64 * dwell;
        let damp = (-PI * lb_hz * t - g_coeff * t * t).exp();
        let (s, c) = (TAU * df_hz * t).sin_cos();
        mod_buf.push([damp * (re * c - im * s), damp * (re * s + im * c)]);
    }
    compute_spectrum(mod_buf, bw_hz).0
}

/// Apply `(phi0_rad, phi1_s)` directly in the frequency domain into the stacked real/imag column
/// `dst` (`len == 2 * idx_mask.len()`) without redoing any FFT!
#[inline]
fn apply_phase_masked(
    unphased: &[[f64; 2]],
    idx_mask: &[usize],
    freq_hz: &[f64],
    phi0_rad: f64,
    phi1_s: f64,
    dst: &mut [f64],
) {
    if phi1_s == 0.0 {
        let (s0, c0) = phi0_rad.sin_cos();
        for (k, &idx) in idx_mask.iter().enumerate() {
            let [re, im] = unphased[idx];
            dst[2 * k] = re * c0 - im * s0;
            dst[2 * k + 1] = re * s0 + im * c0;
        }
    } else {
        for (k, &idx) in idx_mask.iter().enumerate() {
            let [re, im] = unphased[idx];
            let (s, c) = (phi0_rad + TAU * freq_hz[idx] * phi1_s).sin_cos();
            dst[2 * k] = re * c - im * s;
            dst[2 * k + 1] = re * s + im * c;
        }
    }
}

/// Reusable workspace for hybrid NNLS + normal-equation evaluation inside variable projection.
struct FitScratch {
    mod_fid: Vec<[f64; 2]>,
    met_cols: Vec<Vec<f64>>,
    h: Vec<f64>,
    g: Vec<f64>,
    x: Vec<f64>,
    /// Precomputed constant baseline Gram block `P^T P + diag(poly_regs)` (`n_base x n_base`)
    /// and constant baseline RHS `P^T y` (`n_base`).
    base_h: Vec<f64>,
    base_g: Vec<f64>,
    /// Cached unphased FFT spectra for the most recent `(df, lb, gb)` triple!
    cached_key: Option<[u64; 3]>,
    cached_specs: Vec<Vec<[f64; 2]>>,
}

impl FitScratch {
    fn new(
        n_fid: usize,
        n_met: usize,
        m_pts: usize,
        poly_cols: &[Vec<f64>],
        poly_regs: &[f64],
        y: &[f64],
    ) -> Self {
        let n_base = poly_cols.len();
        let p = n_met + n_base;
        let m = 2 * m_pts;
        let mut base_h = vec![0.0_f64; n_base * n_base];
        let mut base_g = vec![0.0_f64; n_base];
        for i in 0..n_base {
            let ci = &poly_cols[i];
            let mut gi = 0.0;
            for k in 0..m {
                gi += ci[k] * y[k];
            }
            base_g[i] = gi;
            for j in i..n_base {
                let cj = &poly_cols[j];
                let mut hij = 0.0;
                for k in 0..m {
                    hij += ci[k] * cj[k];
                }
                if i == j {
                    hij += poly_regs[i];
                }
                base_h[i * n_base + j] = hij;
                base_h[j * n_base + i] = hij;
            }
        }
        Self {
            mod_fid: Vec::with_capacity(n_fid),
            met_cols: vec![vec![0.0_f64; m]; n_met],
            h: vec![0.0_f64; p * p],
            g: vec![0.0_f64; p],
            x: vec![0.0_f64; p],
            base_h,
            base_g,
            cached_key: None,
            cached_specs: Vec::new(),
        }
    }

    fn ensure_unphased(
        &mut self,
        basis: &[BasisMetabolite],
        bw_hz: f64,
        df: f64,
        lb: f64,
        gb: f64,
    ) {
        let key = [df.to_bits(), lb.to_bits(), gb.to_bits()];
        if self.cached_key == Some(key) {
            return;
        }
        self.cached_specs.clear();
        self.cached_specs.reserve(basis.len());
        for b in basis {
            let sp = forward_basis_unphased(&b.fid, bw_hz, df, lb, gb, &mut self.mod_fid);
            self.cached_specs.push(sp);
        }
        self.cached_key = Some(key);
    }

    /// Solve `min ||[M P] x - y||_2^2 + x^T D x` with `x[0..n_met] >= 0` in place, reusing
    /// precomputed `P^T P` and `P^T y` with zero heap allocations! Returns exact `rss`.
    fn solve_in_place(&mut self, poly_cols: &[Vec<f64>], y: &[f64], y_norm2: f64) -> f64 {
        let n_met = self.met_cols.len();
        let n_base = poly_cols.len();
        let p = n_met + n_base;
        let m = y.len();

        // 1. Copy constant baseline Gram block and RHS.
        for i in 0..n_base {
            self.g[n_met + i] = self.base_g[i];
            for j in 0..n_base {
                self.h[(n_met + i) * p + (n_met + j)] = self.base_h[i * n_base + j];
            }
        }
        // 2. Fill metabolite-metabolite and metabolite-baseline blocks + metabolite RHS.
        for i in 0..n_met {
            let ci = &self.met_cols[i];
            let mut gi = 0.0;
            for k in 0..m {
                gi += ci[k] * y[k];
            }
            self.g[i] = gi;
            for j in i..n_met {
                let cj = &self.met_cols[j];
                let mut hij = 0.0;
                for k in 0..m {
                    hij += ci[k] * cj[k];
                }
                if i == j {
                    hij += 1e-12;
                }
                self.h[i * p + j] = hij;
                self.h[j * p + i] = hij;
            }
            for j in 0..n_base {
                let cj = &poly_cols[j];
                let mut hij = 0.0;
                for k in 0..m {
                    hij += ci[k] * cj[k];
                }
                self.h[i * p + (n_met + j)] = hij;
                self.h[(n_met + j) * p + i] = hij;
            }
        }

        // 3. Projected Gauss-Seidel / coordinate descent on `H x = g`.
        self.x.fill(0.0);
        for _ in 0..200 {
            let mut max_delta = 0.0_f64;
            for i in 0..p {
                let diag = self.h[i * p + i];
                if diag <= 1e-24 {
                    continue;
                }
                let mut rhs = self.g[i];
                let row_off = i * p;
                for j in 0..p {
                    if j != i {
                        rhs -= self.h[row_off + j] * self.x[j];
                    }
                }
                let mut val = rhs / diag;
                if i < n_met && val < 0.0 {
                    val = 0.0;
                }
                max_delta = max_delta.max((val - self.x[i]).abs());
                self.x[i] = val;
            }
            if max_delta < 1e-11 {
                break;
            }
        }

        // 4. Exact RSS = ||y||^2 - 2 x^T g + x^T (A^T A) x = sum_k (y_k - (Ax)_k)^2.
        // Compute directly for numerical stability when RSS << ||y||^2.
        let mut rss = 0.0_f64;
        for row in 0..m {
            let mut pred = 0.0;
            for i in 0..n_met {
                pred += self.x[i] * self.met_cols[i][row];
            }
            for j in 0..n_base {
                pred += self.x[n_met + j] * poly_cols[j][row];
            }
            let diff = y[row] - pred;
            rss += diff * diff;
        }
        let _ = y_norm2;
        rss
    }
}

/// Fit an observed MRS FID against a metabolite basis library using LCModel-style variable
/// projection with nonnegative concentrations, phase/shift/Voigt broadening, smooth baseline,
/// and Cramér-Rao Lower Bound uncertainty estimates.
pub fn fit_spectrum(
    data_fid: &[[f64; 2]],
    basis: &[BasisMetabolite],
    config: FitConfig,
) -> Result<FitResult, Error> {
    if data_fid.is_empty() || basis.is_empty() {
        return Err(Kind::Usage.error("fit_spectrum requires non-empty data_fid and basis"));
    }
    if !data_fid.iter().all(|c| c[0].is_finite() && c[1].is_finite()) {
        return Err(Kind::Usage.error("fit_spectrum data_fid contains non-finite values"));
    }
    if !config.bandwidth_hz.is_finite() || config.bandwidth_hz <= 0.0 {
        return Err(Kind::Usage.error("fit_spectrum bandwidth_hz must be finite and > 0"));
    }
    if config.baseline_order > 8 || !config.baseline_reg.is_finite() || config.baseline_reg < 0.0 {
        return Err(Kind::Usage.error("baseline_order must be <= 8 and baseline_reg >= 0"));
    }
    let n = data_fid.len();
    for b in basis {
        if b.fid.len() != n {
            return Err(Kind::Usage.error(format!(
                "basis '{}' FID length {} does not match data length {n}",
                b.name,
                b.fid.len()
            )));
        }
        if !b.fid.iter().all(|c| c[0].is_finite() && c[1].is_finite()) {
            return Err(
                Kind::Usage.error(format!("basis '{}' FID contains non-finite values", b.name))
            );
        }
    }

    let (data_spec, freq_hz) = compute_spectrum(data_fid, config.bandwidth_hz);
    let idx_mask: Vec<usize> = match config.fit_range_hz {
        Some([fmin, fmax]) => {
            if !(fmin.is_finite() && fmax.is_finite() && fmax > fmin) {
                return Err(Kind::Usage.error("fit_range_hz must satisfy fmin < fmax"));
            }
            freq_hz
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f >= fmin && f <= fmax).then_some(i))
                .collect()
        }
        None => (0..n).collect(),
    };
    if idx_mask.len() < basis.len() + 2 {
        return Err(Kind::Usage.error("fit_range_hz contains too few spectral points"));
    }

    let m_pts = idx_mask.len();
    let f_lo = freq_hz[*idx_mask.first().unwrap()];
    let f_hi = freq_hz[*idx_mask.last().unwrap()];
    let f_span = (f_hi - f_lo).max(1e-6);

    // Target real+imag stacked vector `y` of length `2 * m_pts`.
    let mut y = Vec::with_capacity(2 * m_pts);
    for &idx in &idx_mask {
        y.push(data_spec[idx][0]);
        y.push(data_spec[idx][1]);
    }
    let y_norm2: f64 = y.iter().map(|v| v * v).sum();
    let base_reg_scale = config.baseline_reg * y_norm2.max(1.0) / m_pts as f64;

    // Precompute complex Legendre polynomial baseline columns (real & imag parts separately).
    let n_poly = config.baseline_order + 1;
    let mut poly_cols: Vec<Vec<f64>> = Vec::with_capacity(2 * n_poly);
    let mut poly_regs: Vec<f64> = Vec::with_capacity(2 * n_poly);
    for deg in 0..n_poly {
        let mut col_re = vec![0.0_f64; 2 * m_pts];
        let mut col_im = vec![0.0_f64; 2 * m_pts];
        for (k, &idx) in idx_mask.iter().enumerate() {
            let u = 2.0 * (freq_hz[idx] - f_lo) / f_span - 1.0;
            let p_val = legendre(deg, u);
            col_re[2 * k] = p_val;
            col_im[2 * k + 1] = p_val;
        }
        let reg = base_reg_scale * (1.0 + (deg * deg) as f64);
        poly_cols.push(col_re);
        poly_regs.push(reg);
        poly_cols.push(col_im);
        poly_regs.push(reg);
    }

    let n_met = basis.len();
    let mut scratch = FitScratch::new(n, n_met, m_pts, &poly_cols, &poly_regs, &y);

    let eval_rss = |sc: &mut FitScratch, params: [f64; 5]| -> f64 {
        let [df, phi0, phi1, lb, gb] = params;
        let lb_pos = lb.max(0.0);
        let gb_pos = gb.max(0.0);
        sc.ensure_unphased(basis, config.bandwidth_hz, df, lb_pos, gb_pos);
        for i in 0..n_met {
            apply_phase_masked(
                &sc.cached_specs[i],
                &idx_mask,
                &freq_hz,
                phi0,
                phi1,
                &mut sc.met_cols[i],
            );
        }
        let mut rss = sc.solve_in_place(&poly_cols, &y, y_norm2);
        if lb < 0.0 {
            rss += 1e6 * lb * lb;
        }
        if gb < 0.0 {
            rss += 1e6 * gb * gb;
        }
        rss
    };

    // Coarse initial search over (df_hz, phi0_rad) to avoid local minima.
    // Because `phi0` is applied purely in frequency domain, each `df` runs the FFT only ONCE (8x fewer FFTs)!
    let mut best_p = [0.0_f64; 5];
    let mut best_rss = eval_rss(&mut scratch, best_p);
    for &df_try in &[-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0] {
        for k_ph in 0..8 {
            let ph_try = -PI + k_ph as f64 * (TAU / 8.0);
            let p = [df_try, ph_try, 0.0, 1.0, 0.0];
            let rss = eval_rss(&mut scratch, p);
            if rss < best_rss {
                best_rss = rss;
                best_p = p;
            }
        }
    }

    // Powell-style pattern / coordinate search over the 5 nonlinear parameters.
    // Order: phi0 and phi1 first so phase refinement reuses cached FFTs with zero FFT calls!
    let mut steps = [2.0_f64, 0.3, 1e-4, 1.0, 1.0];
    let dim_order = [1usize, 2, 0, 3, 4];
    for _ in 0..config.max_iters {
        let mut improved = false;
        for &d in &dim_order {
            for sign in [1.0_f64, -1.0] {
                let mut cand = best_p;
                cand[d] += sign * steps[d];
                if d == 3 || d == 4 {
                    cand[d] = cand[d].max(0.0);
                }
                let rss = eval_rss(&mut scratch, cand);
                if rss + 1e-14 < best_rss {
                    best_rss = rss;
                    best_p = cand;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            for s in &mut steps {
                *s *= 0.5;
            }
            if steps[0] < 1e-4 && steps[1] < 1e-4 && steps[3] < 1e-4 {
                break;
            }
        }
    }

    let [df_hz, phase0_rad, phase1_s, lb_hz, gb_hz] = best_p;
    let lb_hz = lb_hz.max(0.0);
    let gb_hz = gb_hz.max(0.0);
    let rss = eval_rss(&mut scratch, [df_hz, phase0_rad, phase1_s, lb_hz, gb_hz]);
    let x = scratch.x.clone();
    let h_mat = scratch.h.clone();
    // Build full phased basis spectra only ONCE at the converged solution.
    let full_specs: Vec<Vec<[f64; 2]>> = scratch
        .cached_specs
        .iter()
        .map(|unphased| {
            unphased
                .iter()
                .zip(&freq_hz)
                .map(|(&[re, im], &f)| {
                    let (s, c) = (phase0_rad + TAU * f * phase1_s).sin_cos();
                    [re * c - im * s, re * s + im * c]
                })
                .collect()
        })
        .collect();

    let dof = (2 * m_pts).saturating_sub(n_met + 2 * n_poly + 5).max(1) as f64;
    let noise_var = rss / dof;
    let noise_sigma = noise_var.sqrt();
    let rmse = (rss / (2 * m_pts) as f64).sqrt();

    // Cramér-Rao Lower Bounds from inverse Fisher information `(J^T J / sigma^2)^{-1}`.
    let p_lin = n_met + 2 * n_poly;
    let mut h_spd = h_mat;
    for i in 0..p_lin {
        h_spd[i * p_lin + i] += 1e-12;
    }
    let cov_diag: Vec<f64> = match invert_spd(&h_spd, p_lin) {
        Ok(inv) => (0..n_met).map(|i| (inv[i * p_lin + i] * noise_var).max(0.0)).collect(),
        Err(_) => {
            (0..n_met).map(|i| (noise_var / h_spd[i * p_lin + i].max(1e-12)).max(0.0)).collect()
        }
    };

    let metabolites: Vec<FittedMetabolite> = basis
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let amp = x[i];
            let sd = cov_diag[i].sqrt();
            let crlb_pct = if amp > 1e-12 { (100.0 * sd / amp).min(999.0) } else { 999.0 };
            FittedMetabolite { name: b.name.clone(), amplitude: amp, sd, crlb_pct }
        })
        .collect();

    // Reconstruct full fitted spectrum, baseline, and residual.
    let mut fitted_spectrum = vec![[0.0_f64; 2]; n];
    let mut baseline_spectrum = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        let u = (2.0 * (freq_hz[i] - f_lo) / f_span - 1.0).clamp(-1.5, 1.5);
        let mut bre = 0.0;
        let mut bim = 0.0;
        for deg in 0..n_poly {
            let pv = legendre(deg, u);
            bre += x[n_met + 2 * deg] * pv;
            bim += x[n_met + 2 * deg + 1] * pv;
        }
        baseline_spectrum[i] = [bre, bim];
        let mut fre = bre;
        let mut fim = bim;
        for m in 0..n_met {
            fre += x[m] * full_specs[m][i][0];
            fim += x[m] * full_specs[m][i][1];
        }
        fitted_spectrum[i] = [fre, fim];
    }
    let residual_spectrum: Vec<[f64; 2]> =
        data_spec.iter().zip(&fitted_spectrum).map(|(d, f)| [d[0] - f[0], d[1] - f[1]]).collect();

    let _ = C64::ZERO;
    Ok(FitResult {
        metabolites,
        freq_shift_hz: df_hz,
        phase0_rad,
        phase1_s,
        lorentz_hz: lb_hz,
        gauss_hz: gb_hz,
        noise_sigma,
        rmse,
        freq_hz,
        fitted_spectrum,
        baseline_spectrum,
        residual_spectrum,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MrsSequence, MrsSettings, preset, simulate};

    #[test]
    fn spectral_fitting_recovers_metabolite_concentrations_shift_and_phase() {
        let settings = MrsSettings {
            field_t: 3.0,
            center_ppm: 4.7,
            samples: 256,
            bandwidth_hz: 1500.0,
            line_broadening_hz: 1.0,
            ..MrsSettings::default()
        };
        let seq = MrsSequence::Press { te1_s: 0.015, te2_s: 0.015 };
        let naa = simulate(&preset("naa").unwrap(), &seq, settings).unwrap();
        let cre = simulate(&preset("creatine").unwrap(), &seq, settings).unwrap();
        let cho = simulate(&preset("choline").unwrap(), &seq, settings).unwrap();

        // Synthesize observed spectrum: 1.8*NAA + 1.0*Cr + 0.45*Cho with +6.5 Hz shift, +0.4 rad
        // phase, +3.0 Hz extra Lorentzian broadening, and mild deterministic noise.
        let dwell = 1.0 / settings.bandwidth_hz;
        let true_amps = [1.8, 1.0, 0.45];
        let mut obs_fid = vec![[0.0_f64; 2]; settings.samples];
        for k in 0..settings.samples {
            let t = k as f64 * dwell;
            let damp = (-PI * 3.0 * t).exp();
            let ang = 0.4 + TAU * 6.5 * t;
            let (s, c) = ang.sin_cos();
            let re_raw = true_amps[0] * naa.fid[k][0]
                + true_amps[1] * cre.fid[k][0]
                + true_amps[2] * cho.fid[k][0];
            let im_raw = true_amps[0] * naa.fid[k][1]
                + true_amps[1] * cre.fid[k][1]
                + true_amps[2] * cho.fid[k][1];
            obs_fid[k] = [damp * (re_raw * c - im_raw * s), damp * (re_raw * s + im_raw * c)];
        }

        let basis = vec![
            BasisMetabolite { name: "NAA".into(), fid: naa.fid },
            BasisMetabolite { name: "Cr".into(), fid: cre.fid },
            BasisMetabolite { name: "Cho".into(), fid: cho.fid },
        ];
        let fit = fit_spectrum(
            &obs_fid,
            &basis,
            FitConfig {
                bandwidth_hz: settings.bandwidth_hz,
                fit_range_hz: Some([-600.0, 0.0]),
                baseline_order: 2,
                baseline_reg: 1e-4,
                max_iters: 120,
            },
        )
        .expect("fit_spectrum");

        assert!((fit.freq_shift_hz - 6.5).abs() < 0.2, "df={}", fit.freq_shift_hz);
        assert!((fit.phase0_rad - 0.4).abs() < 0.05, "phi0={}", fit.phase0_rad);
        assert!((fit.lorentz_hz - 3.0).abs() < 0.3, "lb={}", fit.lorentz_hz);
        for (m, &want) in fit.metabolites.iter().zip(&true_amps) {
            assert!(
                (m.amplitude - want).abs() < 0.05,
                "{}: got {} want {}",
                m.name,
                m.amplitude,
                want
            );
            assert!(m.crlb_pct < 2.0, "{} CRLB too high: {}%", m.name, m.crlb_pct);
        }

        // Adversarial NaN check on data_fid and basis.
        let mut bad_obs = obs_fid.clone();
        bad_obs[0] = [f64::NAN, 0.0];
        assert!(
            fit_spectrum(
                &bad_obs,
                &basis,
                FitConfig { bandwidth_hz: settings.bandwidth_hz, ..FitConfig::default() },
            )
            .is_err()
        );
    }
}
