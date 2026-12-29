//! Clinical multi-contrast & phase post-processing helpers for `vlab-image`:
//! - **MP2RAGE UNI** with O'Brien (2014) background noise suppression (`beta`),
//! - **PSIR** (Phase-Sensitive Inversion Recovery, Kellman 2002),
//! - **SWI** (Susceptibility-Weighted Imaging homodyne high-pass phase mask, Haacke 2004),
//! - **Multi-echo GRE** optimal T2*-weighted combination and R2* mapping.

use super::recon::centred_fft_3d;
use std::f64::consts::PI;
use vlab_primitives::complex::{cconj, cmul, cnorm2};
use vlab_primitives::error::{Error, Kind};

/// Robust MP2RAGE UNI image (Marques et al. 2010; O'Brien et al. 2014 regularization `beta >= 0`):
/// `UNI = (Re(conj(INV1) * INV2) - beta) / (|INV1|^2 + |INV2|^2 + 2 * beta) in [-0.5, +0.5]`.
///
/// With `beta == 0.0`, recovers the exact bias-field-free Marques ratio; `beta > 0.0` suppresses
/// salt-and-pepper background noise where both `INV1` and `INV2` are near zero.
pub fn mp2rage_uni(inv1: &[[f64; 2]], inv2: &[[f64; 2]], beta: f64) -> Result<Vec<f64>, Error> {
    if inv1.len() != inv2.len() || inv1.is_empty() {
        return Err(
            Kind::Usage.error("mp2rage_uni: inv1 and inv2 must be non-empty and equal length")
        );
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(Kind::Usage.error("mp2rage_uni: beta must be finite and >= 0"));
    }
    let mut out = Vec::with_capacity(inv1.len());
    for (&a, &b) in inv1.iter().zip(inv2) {
        let num = a[0] * b[0] + a[1] * b[1] - beta;
        let den = cnorm2(a) + cnorm2(b) + 2.0 * beta;
        let val = if den > 1e-30 { (num / den).clamp(-0.5, 0.5) } else { 0.0 };
        out.push(val);
    }
    Ok(out)
}

/// Phase-Sensitive Inversion Recovery (PSIR): restores the true signed longitudinal polarity of
/// `ir` using the reference phase of `ref_img` (typically a low-flip-angle proton-density readout
/// acquired in the same TR): `PSIR = Re(ir * conj(ref_img) / |ref_img|)`.
pub fn psir_reconstruct(ir: &[[f64; 2]], ref_img: &[[f64; 2]]) -> Result<Vec<f64>, Error> {
    if ir.len() != ref_img.len() || ir.is_empty() {
        return Err(Kind::Usage
            .error("psir_reconstruct: ir and ref_img must be non-empty and equal length"));
    }
    let mut out = Vec::with_capacity(ir.len());
    for (&i, &r) in ir.iter().zip(ref_img) {
        let r_mag = r[0].hypot(r[1]);
        let val = if r_mag > 1e-30 { (i[0] * r[0] + i[1] * r[1]) / r_mag } else { 0.0 };
        out.push(val);
    }
    Ok(out)
}

/// Susceptibility-Weighted Imaging (SWI, Haacke et al. 2004):
/// 1. Homodyne high-pass phase filtering via low-pass Hanning-windowed k-space division
///    (`hp_frac` in `(0, 1]` is the low-pass filter fractional width, e.g. `0.25`),
/// 2. Piecewise-linear phase mask `m(phi)` raised to `power` (typically `4`):
///    - When `negative_mask == true`: `m = 1` for `phi >= 0`, `m = (pi + phi) / pi` for `-pi < phi < 0`,
///    - When `negative_mask == false`: `m = 1` for `phi <= 0`, `m = (pi - phi) / pi` for `0 < phi < pi`.
///
/// Returns `(swi_magnitude, filtered_phase_rad)`.
pub fn swi_phase_mask(
    complex_img: &[[f64; 2]],
    dims: [usize; 3],
    hp_frac: f64,
    power: usize,
    negative_mask: bool,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if dims.contains(&0) || complex_img.len() != n {
        return Err(Kind::Usage.error("swi_phase_mask: complex_img length must match dims"));
    }
    if !hp_frac.is_finite() || hp_frac <= 0.0 || hp_frac > 1.0 {
        return Err(Kind::Usage.error("swi_phase_mask: hp_frac must be in (0, 1]"));
    }
    let mut lp = complex_img.to_vec();
    centred_fft_3d(&mut lp, dims, false);
    let [nx, ny, nz] = dims;
    let hann = |i: usize, len: usize| -> f64 {
        if len <= 1 {
            return 1.0;
        }
        let u = (i as f64 - (len / 2) as f64) / (0.5 * len as f64 * hp_frac);
        if u.abs() >= 1.0 { 0.0 } else { 0.5 * (1.0 + (PI * u).cos()) }
    };
    for iz in 0..nz {
        let wz = hann(iz, nz);
        for iy in 0..ny {
            let wyz = wz * hann(iy, ny);
            let row = &mut lp[(iz * ny + iy) * nx..(iz * ny + iy + 1) * nx];
            for (ix, v) in row.iter_mut().enumerate() {
                let w = wyz * hann(ix, nx);
                v[0] *= w;
                v[1] *= w;
            }
        }
    }
    centred_fft_3d(&mut lp, dims, true);

    let mut swi = Vec::with_capacity(n);
    let mut phase = Vec::with_capacity(n);
    let p_i32 = power.min(32) as i32;
    for (&orig, &low) in complex_img.iter().zip(&lp) {
        let mag = orig[0].hypot(orig[1]);
        let ratio = cmul(orig, cconj(low));
        let phi = ratio[1].atan2(ratio[0]);
        let mask_lin = if negative_mask {
            if phi >= 0.0 { 1.0 } else { ((PI + phi) / PI).clamp(0.0, 1.0) }
        } else if phi <= 0.0 {
            1.0
        } else {
            ((PI - phi) / PI).clamp(0.0, 1.0)
        };
        let mask = mask_lin.powi(p_i32);
        swi.push(mag * mask);
        phase.push(phi);
    }
    Ok((swi, phase))
}

/// Combine a multi-echo GRE series into a SNR-optimal combined magnitude image and a
/// weighted log-linear `R2*` map (in `s^-1`).
///
/// - When `t2star_opt_s` is `Some(t2s)`, uses matched weights `w_e = TE_e * exp(-TE_e / t2s)`
///   (Poser et al. 2006 / optimal contrast-to-noise weighting); otherwise uses root-sum-of-squares.
/// - `R2*` is fitted per voxel from `ln(|S_e|) = ln(S0) - R2* * TE_e` weighted by `|S_e|^2`
///   (when `echoes.len() >= 2`; zero otherwise).
pub fn combine_multi_echo(
    echoes: &[Vec<[f64; 2]>],
    echo_times_s: &[f64],
    t2star_opt_s: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if echoes.is_empty() || echoes.len() != echo_times_s.len() {
        return Err(Kind::Usage.error(
            "combine_multi_echo: echoes and echo_times_s must be non-empty and equal length",
        ));
    }
    let n = echoes[0].len();
    if n == 0 || echoes.iter().any(|e| e.len() != n) {
        return Err(
            Kind::Usage.error("combine_multi_echo: all echoes must have equal non-zero length")
        );
    }
    if !echo_times_s.iter().all(|t| t.is_finite() && *t >= 0.0) {
        return Err(Kind::Usage.error("combine_multi_echo: echo_times_s must be finite and >= 0"));
    }
    let weights: Option<Vec<f64>> = match t2star_opt_s {
        Some(t2s) if t2s.is_finite() && t2s > 0.0 => {
            let raw: Vec<f64> = echo_times_s.iter().map(|&te| te * (-te / t2s).exp()).collect();
            let sum: f64 = raw.iter().sum();
            let inv = if sum > 1e-30 { 1.0 / sum } else { 1.0 / raw.len() as f64 };
            Some(raw.into_iter().map(|v| v * inv).collect())
        }
        Some(_) => {
            return Err(
                Kind::Usage.error("combine_multi_echo: t2star_opt_s must be finite and > 0")
            );
        }
        None => None,
    };

    let mut combined = vec![0.0_f64; n];
    let mut r2star = vec![0.0_f64; n];
    let m = echoes.len();
    for i in 0..n {
        if let Some(w) = &weights {
            let mut acc = 0.0;
            for (e, &we) in w.iter().enumerate() {
                acc += we * echoes[e][i][0].hypot(echoes[e][i][1]);
            }
            combined[i] = acc;
        } else {
            let ss: f64 = echoes.iter().map(|e| cnorm2(e[i])).sum();
            combined[i] = ss.sqrt();
        }
        if m >= 2 {
            // Weighted linear regression of y = ln(|S_e|) on x = TE_e with weight w = |S_e|^2.
            let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for e in 0..m {
                let s = echoes[e][i][0].hypot(echoes[e][i][1]);
                if s > 1e-15 {
                    let w = s * s;
                    let x = echo_times_s[e];
                    let y = s.ln();
                    sw += w;
                    sx += w * x;
                    sy += w * y;
                    sxx += w * x * x;
                    sxy += w * x * y;
                }
            }
            let denom = sw * sxx - sx * sx;
            if denom > 1e-30 {
                let slope = (sw * sxy - sx * sy) / denom;
                r2star[i] = (-slope).max(0.0);
            }
        }
    }
    Ok((combined, r2star))
}
