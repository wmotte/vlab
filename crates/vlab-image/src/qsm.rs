//! Multi-echo R2* & B0 field-map fitting, Susceptibility-Weighted Imaging (SWI) homodyne
//! filtering, and 3D Quantitative Susceptibility Mapping (QSM) dipole inversion (TKD & regularized CG).
//!
//! Uses the exact same 3D Lorentz-sphere dipole kernel `D(k) = 1/3 - (k . b0_hat)^2 / ||k||^2` and
//! `PulseqB0Hz` sign convention as [`crate::dipole::dipole_field_hz`].

use super::recon::fft_3d;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::Nucleus;
use vlab_primitives::error::{Error, Kind};

/// Result of multi-echo complex R2* and B0 field-map estimation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiEchoFit {
    pub s0: Vec<f64>,
    pub r2star_per_s: Vec<f64>,
    pub b0_hz: Vec<f64>,
    pub residual_rms: Vec<f64>,
}

/// Fit `S(TE) = S0 * exp(-R2* * TE) * exp(-i * 2*pi * B0 * TE + i * phi0)` per voxel from
/// `echoes[e][v] = [re, im]` at strictly increasing echo times `te_s` (`>= 2` echoes).
///
/// Sign convention matches `vlab` (`PulseqB0Hz`): `+25 Hz` gives `-i` phase at `TE = 10 ms`.
pub fn fit_multi_echo_r2star_b0(
    echoes: &[Vec<[f64; 2]>],
    te_s: &[f64],
) -> Result<MultiEchoFit, Error> {
    let ne = echoes.len();
    if ne < 2 || te_s.len() != ne {
        return Err(Kind::Usage.error("multi-echo fit requires >= 2 echoes with matching te_s"));
    }
    for w in te_s.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] < 0.0 || w[1] <= w[0] {
            return Err(
                Kind::Usage.error("te_s must be finite, non-negative, and strictly increasing")
            );
        }
    }
    let nv = echoes[0].len();
    if nv == 0 || echoes.iter().any(|e| e.len() != nv) {
        return Err(Kind::Usage.error("all echo images must be non-empty and equal length"));
    }

    let rows: Vec<(f64, f64, f64, f64)> = (0..nv)
        .into_par_iter()
        .map_init(
            || vec![0.0_f64; ne],
            |mags, v| {
                let mut peak = 0.0_f64;
                for (m, e) in mags.iter_mut().zip(echoes) {
                    let mag = e[v][0].hypot(e[v][1]);
                    *m = mag;
                    peak = peak.max(mag);
                }
                if peak <= 1e-15 {
                    return (0.0, 0.0, 0.0, 0.0);
                }
                // 1. Weighted log-linear R2* and S0 fit: ln|S_e| = ln(S0) - R2* * TE_e, weights = |S_e|^2.
                let (mut sw, mut st, mut sy, mut stt, mut sty) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for e in 0..ne {
                    let m = mags[e];
                    if m > 1e-12 * peak {
                        let w = m * m;
                        let t = te_s[e];
                        let y = m.ln();
                        sw += w;
                        st += w * t;
                        sy += w * y;
                        stt += w * t * t;
                        sty += w * t * y;
                    }
                }
                let det = sw * stt - st * st;
                let (s0, r2s) = if det.abs() > 1e-30 {
                    let slope = (sw * sty - st * sy) / det;
                    let intercept = (sy - slope * st) / sw;
                    (intercept.exp(), (-slope).max(0.0))
                } else {
                    (peak, 0.0)
                };

                // 2. Unwrapped inter-echo phase-difference weighted fit for B0 (Hz).
                // S(t_{e+1}) * conj(S(t_e)) has phase `-2*pi * B0 * (t_{e+1} - t_e)`.
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for e in 0..(ne - 1) {
                    let [r0, i0] = echoes[e][v];
                    let [r1, i1] = echoes[e + 1][v];
                    let cr = r1 * r0 + i1 * i0;
                    let ci = i1 * r0 - r1 * i0;
                    let mag_prod = cr.hypot(ci);
                    if mag_prod > 1e-24 * peak * peak {
                        let dte = te_s[e + 1] - te_s[e];
                        let dphi = ci.atan2(cr);
                        let w = mag_prod;
                        num += w * (-dphi / TAU) * dte;
                        den += w * dte * dte;
                    }
                }
                let b0_hz = if den > 1e-30 { num / den } else { 0.0 };

                // 3. Estimate initial phase phi0 at TE=0 and compute complex RMS residual.
                let (mut pr, mut pi) = (0.0_f64, 0.0_f64);
                for e in 0..ne {
                    let pred_mag = s0 * (-r2s * te_s[e]).exp();
                    let (sn, cs) = (TAU * b0_hz * te_s[e]).sin_cos();
                    let [er, ei] = echoes[e][v];
                    pr += pred_mag * (er * cs - ei * sn);
                    pi += pred_mag * (er * sn + ei * cs);
                }
                let phi0 = pi.atan2(pr);
                let mut err2 = 0.0_f64;
                for e in 0..ne {
                    let pred_mag = s0 * (-r2s * te_s[e]).exp();
                    let (sn, cs) = (phi0 - TAU * b0_hz * te_s[e]).sin_cos();
                    let dr = echoes[e][v][0] - pred_mag * cs;
                    let di = echoes[e][v][1] - pred_mag * sn;
                    err2 += dr * dr + di * di;
                }
                let rms = (err2 / ne as f64).sqrt();
                (s0, r2s, b0_hz, rms)
            },
        )
        .collect();

    let mut s0 = Vec::with_capacity(nv);
    let mut r2star_per_s = Vec::with_capacity(nv);
    let mut b0_hz = Vec::with_capacity(nv);
    let mut residual_rms = Vec::with_capacity(nv);
    for (a, b, c, d) in rows {
        s0.push(a);
        r2star_per_s.push(b);
        b0_hz.push(c);
        residual_rms.push(d);
    }
    Ok(MultiEchoFit { s0, r2star_per_s, b0_hz, residual_rms })
}

fn dipole_kernel_3d(
    dims: [usize; 3],
    fov_m: [f64; 3],
    b0_dir: [f64; 3],
) -> Result<Vec<f64>, Error> {
    if dims.contains(&0) || !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Kind::Usage.error("QSM dims must be >= 1 and fov_m positive"));
    }
    let bn = (b0_dir[0] * b0_dir[0] + b0_dir[1] * b0_dir[1] + b0_dir[2] * b0_dir[2]).sqrt();
    if !bn.is_finite() || bn <= 0.0 {
        return Err(Kind::Usage.error("QSM b0_dir must be finite and nonzero"));
    }
    let bh = [b0_dir[0] / bn, b0_dir[1] / bn, b0_dir[2] / bn];
    let [nx, ny, nz] = dims;
    let freq = |idx: usize, n: usize, fov: f64| -> f64 {
        let signed = if idx <= n / 2 { idx as isize } else { idx as isize - n as isize };
        signed as f64 / fov
    };
    let mut dk = vec![0.0_f64; nx * ny * nz];
    for iz in 0..nz {
        let kz = freq(iz, nz, fov_m[2]);
        for iy in 0..ny {
            let ky = freq(iy, ny, fov_m[1]);
            for ix in 0..nx {
                let kx = freq(ix, nx, fov_m[0]);
                let k2 = kx * kx + ky * ky + kz * kz;
                let idx = (iz * ny + iy) * nx + ix;
                if k2 > 0.0 {
                    let kb = kx * bh[0] + ky * bh[1] + kz * bh[2];
                    dk[idx] = 1.0 / 3.0 - (kb * kb) / k2;
                }
            }
        }
    }
    Ok(dk)
}

/// Fast 3D QSM inversion via Thresholded k-space Division (TKD; Shmueli 2009 / Wharton 2010).
///
/// Converts a local field map `b0_hz` (Hz) into magnetic susceptibility `chi_ppm` (ppm).
pub fn invert_qsm_tkd(
    b0_hz: &[f64],
    dims: [usize; 3],
    fov_m: [f64; 3],
    field_t: f64,
    b0_dir: [f64; 3],
    threshold: f64,
    nucleus: Nucleus,
) -> Result<Vec<f64>, Error> {
    let n = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if b0_hz.len() != n || !b0_hz.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("QSM TKD: b0_hz must be finite and match nx * ny * nz"));
    }
    if !field_t.is_finite()
        || field_t <= 0.0
        || !threshold.is_finite()
        || threshold <= 0.0
        || threshold > 0.5
    {
        return Err(Kind::Usage.error("QSM TKD: require field_t > 0 and 0 < threshold <= 0.5"));
    }
    let scale = nucleus.gamma_hz_per_t()? * field_t * 1e-6;
    let dk = dipole_kernel_3d(dims, fov_m, b0_dir)?;
    let mut buf: Vec<[f64; 2]> = b0_hz.iter().map(|&f| [f / scale, 0.0]).collect();
    fft_3d(&mut buf, dims, false);
    for (slot, &d) in buf.iter_mut().zip(&dk) {
        if d == 0.0 {
            *slot = [0.0, 0.0];
        } else {
            let eff = if d.abs() < threshold { threshold.copysign(d) } else { d };
            slot[0] /= eff;
            slot[1] /= eff;
        }
    }
    fft_3d(&mut buf, dims, true);
    Ok(buf.into_iter().map(|c| c[0]).collect())
}

/// Configuration for regularized 3D Conjugate-Gradient QSM inversion.
#[derive(Clone, Copy, Debug)]
pub struct QsmCgConfig {
    pub dims: [usize; 3],
    pub fov_m: [f64; 3],
    pub field_t: f64,
    pub b0_dir: [f64; 3],
    pub lambda: f64,
    pub max_iter: usize,
    pub nucleus: Nucleus,
}

/// Regularized 3D Conjugate-Gradient QSM inversion minimizing
/// `|| W (F^{-1} D F chi - b0_ppm) ||_2^2 + lambda * || grad(chi) ||_2^2`.
pub fn invert_qsm_cg(
    b0_hz: &[f64],
    weights: Option<&[f64]>,
    cfg: QsmCgConfig,
) -> Result<Vec<f64>, Error> {
    let QsmCgConfig { dims, fov_m, field_t, b0_dir, lambda, max_iter, nucleus } = cfg;
    let n = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if b0_hz.len() != n || !b0_hz.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("QSM CG: b0_hz must be finite and match nx * ny * nz"));
    }
    if let Some(w) = weights
        && (w.len() != n || !w.iter().all(|v| v.is_finite() && *v >= 0.0))
    {
        return Err(
            Kind::Usage.error("QSM CG: weights must be non-negative and match nx * ny * nz")
        );
    }
    if !field_t.is_finite() || field_t <= 0.0 || !lambda.is_finite() || lambda < 0.0 {
        return Err(Kind::Usage.error("QSM CG: require field_t > 0 and lambda >= 0"));
    }
    let scale = nucleus.gamma_hz_per_t()? * field_t * 1e-6;
    let inv_scale = 1.0 / scale;
    let dk = dipole_kernel_3d(dims, fov_m, b0_dir)?;
    let w2: Option<Vec<f64>> = weights.map(|w| w.iter().map(|&v| v * v).collect());
    let [nx, ny, nz] = dims;

    let apply_lap = |src: &[f64], dst: &mut [f64], lam: f64| {
        if lam <= 0.0 {
            return;
        }
        for iz in 0..nz {
            let z_off = iz * ny * nx;
            for iy in 0..ny {
                let y_off = z_off + iy * nx;
                for ix in 0..nx {
                    let i = y_off + ix;
                    let c = src[i];
                    let mut lap = 0.0;
                    if ix + 1 < nx {
                        lap += c - src[i + 1];
                    }
                    if ix > 0 {
                        lap += c - src[i - 1];
                    }
                    if iy + 1 < ny {
                        lap += c - src[i + nx];
                    }
                    if iy > 0 {
                        lap += c - src[i - nx];
                    }
                    if iz + 1 < nz {
                        lap += c - src[i + nx * ny];
                    }
                    if iz > 0 {
                        lap += c - src[i - nx * ny];
                    }
                    dst[i] += lam * lap;
                }
            }
        }
    };

    // Reuse a single complex FFT buffer and `ap` vector across all CG iterations (zero inner allocs).
    let mut scratch: Vec<[f64; 2]> = match &w2 {
        Some(w2v) => b0_hz.iter().zip(w2v).map(|(&f, &w)| [w * f * inv_scale, 0.0]).collect(),
        None => b0_hz.iter().map(|&f| [f * inv_scale, 0.0]).collect(),
    };
    fft_3d(&mut scratch, dims, false);
    for (slot, &d) in scratch.iter_mut().zip(&dk) {
        slot[0] *= d;
        slot[1] *= d;
    }
    fft_3d(&mut scratch, dims, true);

    let mut x = vec![0.0_f64; n];
    let mut r: Vec<f64> = scratch.iter().map(|c| c[0]).collect();
    let mut p = r.clone();
    let mut ap = vec![0.0_f64; n];
    let mut rs_old: f64 = r.iter().map(|v| v * v).sum();
    let rhs_norm = rs_old.sqrt().max(1e-30);

    for _ in 0..max_iter.max(1) {
        if rs_old.sqrt() / rhs_norm < 1e-7 {
            break;
        }
        for (slot, &pi) in scratch.iter_mut().zip(&p) {
            *slot = [pi, 0.0];
        }
        fft_3d(&mut scratch, dims, false);
        if let Some(w2v) = &w2 {
            for (slot, &d) in scratch.iter_mut().zip(&dk) {
                slot[0] *= d;
                slot[1] *= d;
            }
            fft_3d(&mut scratch, dims, true);
            for (slot, &w) in scratch.iter_mut().zip(w2v) {
                *slot = [slot[0] * w, 0.0];
            }
            fft_3d(&mut scratch, dims, false);
            for (slot, &d) in scratch.iter_mut().zip(&dk) {
                slot[0] *= d;
                slot[1] *= d;
            }
            fft_3d(&mut scratch, dims, true);
        } else {
            // Unweighted case: F^{-1} D F (F^{-1} D F p) == F^{-1} D^2 F p (half the FFTs!).
            for (slot, &d) in scratch.iter_mut().zip(&dk) {
                let d2 = d * d;
                slot[0] *= d2;
                slot[1] *= d2;
            }
            fft_3d(&mut scratch, dims, true);
        }
        for (dst, c) in ap.iter_mut().zip(&scratch) {
            *dst = c[0];
        }
        apply_lap(&p, &mut ap, lambda);
        let denom: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if denom <= 1e-30 {
            break;
        }
        let step = rs_old / denom;
        for ((xi, ri), (&pi, &api)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&ap)) {
            *xi += step * pi;
            *ri -= step * api;
        }
        let rs_new: f64 = r.iter().map(|v| v * v).sum();
        let beta = rs_new / rs_old.max(1e-30);
        for (pi, &ri) in p.iter_mut().zip(&r) {
            *pi = ri + beta * *pi;
        }
        rs_old = rs_new;
    }
    Ok(x)
}

/// Result of homodyne Susceptibility-Weighted Imaging (SWI) processing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwiResult {
    pub magnitude: Vec<f64>,
    pub filtered_phase_rad: Vec<f64>,
    pub phase_mask: Vec<f64>,
    pub swi: Vec<f64>,
}

/// Homodyne high-pass phase filtering and Susceptibility-Weighted Imaging (Haacke et al. 2004).
///
/// `sigma_k_frac` controls the Gaussian k-space low-pass filter width as a fraction of Nyquist
/// (typically `0.15..=0.35`); `mask_power` is the phase-mask exponent (typically `4`).
pub fn compute_swi(
    complex_img: &[[f64; 2]],
    dims: [usize; 3],
    sigma_k_frac: f64,
    mask_power: u32,
) -> Result<SwiResult, Error> {
    let n = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if complex_img.len() != n || n == 0 {
        return Err(Kind::Usage.error("SWI: complex_img length must match nx * ny * nz"));
    }
    if !sigma_k_frac.is_finite() || sigma_k_frac <= 0.0 {
        return Err(Kind::Usage.error("SWI: sigma_k_frac must be positive"));
    }
    let mut lp = complex_img.to_vec();
    fft_3d(&mut lp, dims, false);
    let [nx, ny, nz] = dims;
    let inv_2s2 = 1.0 / (2.0 * sigma_k_frac * sigma_k_frac);
    let knorm = |idx: usize, len: usize| -> f64 {
        if len <= 1 {
            return 0.0;
        }
        let s = if idx <= len / 2 { idx as isize } else { idx as isize - len as isize };
        s as f64 / (0.5 * len as f64)
    };
    let gx: Vec<f64> = (0..nx).map(|ix| (-knorm(ix, nx).powi(2) * inv_2s2).exp()).collect();
    let gy: Vec<f64> = (0..ny).map(|iy| (-knorm(iy, ny).powi(2) * inv_2s2).exp()).collect();
    let gz: Vec<f64> = (0..nz).map(|iz| (-knorm(iz, nz).powi(2) * inv_2s2).exp()).collect();
    for (iz, &fz) in gz.iter().enumerate() {
        for (iy, &fy) in gy.iter().enumerate() {
            let fyz = fy * fz;
            let base = (iz * ny + iy) * nx;
            for (ix, &fx) in gx.iter().enumerate() {
                let g = fx * fyz;
                lp[base + ix][0] *= g;
                lp[base + ix][1] *= g;
            }
        }
    }
    fft_3d(&mut lp, dims, true);

    let mut magnitude = Vec::with_capacity(n);
    let mut filtered_phase_rad = Vec::with_capacity(n);
    for (&[ir, ii], &[lr, li]) in complex_img.iter().zip(&lp) {
        magnitude.push(ir.hypot(ii));
        // High-pass phase: arg(I * conj(I_lp))
        let hr = ir * lr + ii * li;
        let hi = ii * lr - ir * li;
        filtered_phase_rad.push(hi.atan2(hr));
    }
    let phase_mask: Vec<f64> = filtered_phase_rad
        .iter()
        .map(|&phi| {
            if phi >= 0.0 { 1.0 } else { ((PI + phi) / PI).clamp(0.0, 1.0).powi(mask_power as i32) }
        })
        .collect();
    let swi: Vec<f64> = magnitude.iter().zip(&phase_mask).map(|(m, w)| m * w).collect();
    Ok(SwiResult { magnitude, filtered_phase_rad, phase_mask, swi })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dipole::dipole_field_hz;

    #[test]
    fn multi_echo_r2star_b0_qsm_and_swi_roundtrip() {
        // 1. Multi-echo R2* & B0 exact recovery (with PulseqB0Hz sign check: +25 Hz -> -2pi*25*t)
        let te_s: [f64; 4] = [0.004, 0.008, 0.012, 0.016];
        let s0_true: [f64; 2] = [1.2, 0.8];
        let r2s_true: [f64; 2] = [35.0, 18.0];
        let b0_true: [f64; 2] = [25.0, -40.0];
        let echoes: Vec<Vec<[f64; 2]>> = te_s
            .iter()
            .map(|&t| {
                (0..2)
                    .map(|v| {
                        let a = s0_true[v] * (-r2s_true[v] * t).exp();
                        let ph = 0.3 - TAU * b0_true[v] * t;
                        [a * ph.cos(), a * ph.sin()]
                    })
                    .collect()
            })
            .collect();
        let fit = fit_multi_echo_r2star_b0(&echoes, &te_s).unwrap();
        for v in 0..2 {
            assert!((fit.s0[v] - s0_true[v]).abs() < 1e-10);
            assert!((fit.r2star_per_s[v] - r2s_true[v]).abs() < 1e-10);
            assert!((fit.b0_hz[v] - b0_true[v]).abs() < 1e-10);
            assert!(fit.residual_rms[v] < 1e-12);
        }

        // 2. 3D QSM round-trip against forward dipole convolution on a paramagnetic sphere.
        let dims = [16, 16, 16];
        let fov = [0.032, 0.032, 0.032];
        let mut chi = vec![0.0_f64; 16 * 16 * 16];
        for iz in 0..16 {
            for iy in 0..16 {
                for ix in 0..16 {
                    let dx = ix as f64 - 7.5;
                    let dy = iy as f64 - 7.5;
                    let dz = iz as f64 - 7.5;
                    if dx * dx + dy * dy + dz * dz <= 3.0 * 3.0 {
                        chi[(iz * 16 + iy) * 16 + ix] = 0.5;
                    }
                }
            }
        }
        let b0 =
            dipole_field_hz(&chi, dims, fov, 7.0, [0.0, 0.0, 1.0], false, Nucleus::H1).unwrap();
        let tkd = invert_qsm_tkd(&b0, dims, fov, 7.0, [0.0, 0.0, 1.0], 0.15, Nucleus::H1).unwrap();
        let cg = invert_qsm_cg(
            &b0,
            None,
            QsmCgConfig {
                dims,
                fov_m: fov,
                field_t: 7.0,
                b0_dir: [0.0, 0.0, 1.0],
                lambda: 1e-3,
                max_iter: 40,
                nucleus: Nucleus::H1,
            },
        )
        .unwrap();
        let center = (8 * 16 + 8) * 16 + 8;
        assert!(tkd[center] > 0.35 && tkd[center] < 0.65, "TKD center={}", tkd[center]);
        assert!(cg[center] > 0.40 && cg[center] < 0.60, "CG center={}", cg[center]);
        let rmse_tkd = (chi.iter().zip(&tkd).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / chi.len() as f64)
            .sqrt();
        let rmse_cg = (chi.iter().zip(&cg).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / chi.len() as f64)
            .sqrt();
        assert!(
            rmse_tkd < 0.05 && rmse_cg < 0.05,
            "noiseless QSM RMSE tkd={rmse_tkd:.4} cg={rmse_cg:.4}"
        );
        // Under measurement noise, gradient-regularized CG suppresses magic-angle streaking vs TKD.
        let b0_noisy: Vec<f64> = b0
            .iter()
            .enumerate()
            .map(|(i, &v)| v + if i % 2 == 0 { 15.0 } else { -15.0 })
            .collect();
        let tkd_n =
            invert_qsm_tkd(&b0_noisy, dims, fov, 7.0, [0.0, 0.0, 1.0], 0.15, Nucleus::H1).unwrap();
        let cg_n = invert_qsm_cg(
            &b0_noisy,
            None,
            QsmCgConfig {
                dims,
                fov_m: fov,
                field_t: 7.0,
                b0_dir: [0.0, 0.0, 1.0],
                lambda: 2e-2,
                max_iter: 40,
                nucleus: Nucleus::H1,
            },
        )
        .unwrap();
        let rmse_tkd_n = (chi.iter().zip(&tkd_n).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / chi.len() as f64)
            .sqrt();
        let rmse_cg_n = (chi.iter().zip(&cg_n).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / chi.len() as f64)
            .sqrt();
        assert!(
            rmse_cg_n < rmse_tkd_n,
            "noisy regularized CG ({rmse_cg_n:.4}) should beat TKD ({rmse_tkd_n:.4})"
        );

        // 3. SWI homodyne darkens local negative phase spot relative to uniform background.
        let mut img = vec![[1.0_f64, 0.0]; 16 * 16];
        let spot = 8 * 16 + 8;
        img[spot] = [(-1.2_f64).cos(), (-1.2_f64).sin()];
        let swi = compute_swi(&img, [16, 16, 1], 0.25, 4).unwrap();
        assert!(swi.swi[spot] < 0.5 * swi.swi[0], "SWI should attenuate negative-phase spot");

        // 4. Adversarial checks.
        assert!(fit_multi_echo_r2star_b0(&echoes[..1], &te_s[..1]).is_err());
        assert!(invert_qsm_tkd(&b0, dims, fov, 7.0, [0.0, 0.0, 1.0], 0.0, Nucleus::H1).is_err());
    }
}
