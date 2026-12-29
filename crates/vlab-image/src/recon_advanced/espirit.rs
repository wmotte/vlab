//! ESPIRiT autocalibrating parallel-imaging coil sensitivity estimation (Uecker et al. 2014,
//! MRM 71:990-1001, doi:10.1002/mrm.24751).
//!
//! Estimates smooth, normalized multi-coil sensitivity maps `S_c(r)` and per-voxel eigenvalue
//! masks directly from a Cartesian autocalibration (ACS) k-space region:
//! 1. Forms the block-Hankel calibration matrix `A` from overlapping `ksize x ksize` patches
//!    across all `C` coils in the central ACS block.
//! 2. Computes the Gram matrix `A^H A` and extracts the signal subspace `V_||` via symmetric
//!    Hermitian Jacobi eigendecomposition (keeping singular values `>= sv_thresh * sigma_max`).
//! 3. Transforms each null/signal-space kernel to image space via 2D inverse FFT and solves the
//!    per-voxel `C x C` eigenvalue problem `G(r) s(r) = lambda(r) s(r)` via power iteration +
//!    Hermitian Jacobi.
//! 4. Phase-anchors sensitivity maps to coil 0 (real-positive) and normalizes `sum_c |S_c(r)|^2 = 1`
//!    where `lambda(r) >= eig_thresh`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::complex::{cadd, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::{FftPlan, fft_2d_with_plans};

/// Configuration for 2D ESPIRiT coil sensitivity estimation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EspiritConfig {
    /// Square k-space kernel width (e.g. `4` or `6`, must be `>= 2`).
    pub kernel_size: usize,
    /// Relative singular-value cutoff for signal subspace retention (default `0.02`).
    pub sv_thresh: f64,
    /// Image-space eigenvalue threshold below which voxels are masked out (default `0.85`).
    pub eig_thresh: f64,
}

impl Default for EspiritConfig {
    fn default() -> Self {
        Self { kernel_size: 4, sv_thresh: 0.02, eig_thresh: 0.85 }
    }
}

/// Output of ESPIRiT coil sensitivity estimation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EspiritResult {
    /// Estimated complex coil sensitivity maps `[coil][iy * nx + ix]` (`[re, im]`).
    pub coil_maps: Vec<Vec<[f64; 2]>>,
    /// Largest image-space eigenvalue `lambda_max(r) in [0, 1]` per pixel (`~1` inside object).
    pub eigenvalues: Vec<f64>,
    /// Number of retained signal-subspace calibration kernels.
    pub subspace_rank: usize,
}

#[inline]
fn cconj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

/// In-place Hermitian `n x n` Jacobi eigensolver using caller-provided scratch `a` and `v`.
/// On exit, diagonal `a[i*n + i][0]` holds eigenvalues and column `i` of `v` holds eigenvector `i`.
/// Returns the index `best_col` of the largest eigenvalue (zero heap allocations).
fn hermitian_eigh_inplace(
    a: &mut [[f64; 2]],
    v: &mut [[f64; 2]],
    n: usize,
    max_sweeps: usize,
) -> usize {
    v.fill([0.0, 0.0]);
    for i in 0..n {
        v[i * n + i] = [1.0, 0.0];
    }
    let scale = (0..n)
        .map(|i| a[i * n + i][0].abs())
        .fold(0.0_f64, f64::max)
        .max(a.iter().map(|z| z[0].hypot(z[1])).fold(0.0_f64, f64::max));
    if scale == 0.0 {
        return 0;
    }
    let skip_tol = 1e-14 * scale;
    let stop_tol = 1e-13 * scale;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let mag = apq[0].hypot(apq[1]);
                off_max = off_max.max(mag);
                if mag <= skip_tol {
                    continue;
                }
                let app = a[p * n + p][0];
                let aqq = a[q * n + q][0];
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let e_p = [apq[0] / mag, apq[1] / mag];
                let e_m = [e_p[0], -e_p[1]];
                let sp = [s * e_p[0], s * e_p[1]];
                let sm = [s * e_m[0], s * e_m[1]];

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_arp = csub([c * arp[0], c * arp[1]], cmul(sm, arq));
                    let new_arq = cadd(cmul(sp, arp), [c * arq[0], c * arq[1]]);
                    a[r * n + p] = new_arp;
                    a[p * n + r] = cconj(new_arp);
                    a[r * n + q] = new_arq;
                    a[q * n + r] = cconj(new_arq);
                }
                a[p * n + p] = [app - t * mag, 0.0];
                a[q * n + q] = [aqq + t * mag, 0.0];
                a[p * n + q] = [0.0, 0.0];
                a[q * n + p] = [0.0, 0.0];

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = csub([c * vrp[0], c * vrp[1]], cmul(sm, vrq));
                    v[r * n + q] = cadd(cmul(sp, vrp), [c * vrq[0], c * vrq[1]]);
                }
            }
        }
        if off_max <= stop_tol {
            break;
        }
    }
    let mut best = 0usize;
    let mut best_val = a[0][0];
    for i in 1..n {
        let val = a[i * n + i][0];
        if val > best_val {
            best_val = val;
            best = i;
        }
    }
    best
}

/// Hermitian `n x n` Jacobi eigensolver returning all eigenpairs sorted descending.
fn hermitian_eigh(mat: &[[f64; 2]], n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<Vec<[f64; 2]>>) {
    let mut a = mat.to_vec();
    let mut v = vec![[0.0_f64; 2]; n * n];
    hermitian_eigh_inplace(&mut a, &mut v, n, max_sweeps);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j][0].total_cmp(&a[i * n + i][0]));
    let evals = order.iter().map(|&i| a[i * n + i][0]).collect();
    let evecs = order.iter().map(|&col| (0..n).map(|row| v[row * n + col]).collect()).collect();
    (evals, evecs)
}

/// Estimate 2D multi-coil sensitivity maps via ESPIRiT from a full or ACS-cropped Cartesian
/// k-space block `acs[coil][iy * acs_nx + ix]` (centered at DC `(acs_nx/2, acs_ny/2)`),
/// interpolating the operator smoothly onto the target image grid `[nx, ny]`.
pub fn espirit_coil_maps(
    acs: &[Vec<[f64; 2]>],
    acs_dims: [usize; 2],
    target_dims: [usize; 2],
    cfg: EspiritConfig,
) -> Result<EspiritResult, Error> {
    let coils = acs.len();
    let [ax, ay] = acs_dims;
    let [nx, ny] = target_dims;
    let k = cfg.kernel_size;
    if coils == 0 || ax == 0 || ay == 0 || nx == 0 || ny == 0 {
        return Err(Kind::Usage.error("ESPIRiT requires non-empty ACS and target dimensions"));
    }
    if k < 2 || k > ax || k > ay {
        return Err(Kind::Usage.error(format!(
            "ESPIRiT kernel_size ({k}) must be in 2..=min(acs_nx={ax}, acs_ny={ay})"
        )));
    }
    if acs.iter().any(|c| c.len() != ax * ay) {
        return Err(Kind::Usage.error("each ACS coil array must match acs_nx * acs_ny"));
    }
    if !cfg.sv_thresh.is_finite()
        || cfg.sv_thresh <= 0.0
        || cfg.sv_thresh >= 1.0
        || !cfg.eig_thresh.is_finite()
        || !(0.0..=1.0).contains(&cfg.eig_thresh)
    {
        return Err(Kind::Usage.error("ESPIRiT thresholds must lie in (0, 1) / [0, 1]"));
    }

    let k2 = k * k;
    let cols = coils * k2;
    let n_rows = (ax - k + 1) * (ay - k + 1);
    if n_rows == 0 || cols > 512 {
        return Err(Kind::Refused.error(format!(
            "ESPIRiT calibration size {cols} exceeds cap 512 (reduce kernel_size or coils)"
        )));
    }

    // Normalize ACS amplitude so A^H A is scale-invariant across arbitrary scanner units
    // (e.g. Siemens raw ISMRMRD floats ~1e-6 vs synthetic phantoms ~1e+2).
    let acs_peak =
        acs.iter().flat_map(|c| c.iter()).map(|z| z[0].hypot(z[1])).fold(0.0_f64, f64::max);
    if !acs_peak.is_finite() || acs_peak == 0.0 {
        return Err(Kind::Refused.error("ESPIRiT ACS region contains zero energy"));
    }
    let inv_peak = 1.0 / acs_peak;

    // 1. Build calibration matrix A [n_rows x cols] and Gram matrix G = A^H A [cols x cols].
    let mut a_rows: Vec<[f64; 2]> = Vec::with_capacity(n_rows * cols);
    for y0 in 0..=(ay - k) {
        for x0 in 0..=(ax - k) {
            for cmap in acs {
                for dy in 0..k {
                    for dx in 0..k {
                        let v = cmap[(y0 + dy) * ax + (x0 + dx)];
                        a_rows.push([v[0] * inv_peak, v[1] * inv_peak]);
                    }
                }
            }
        }
    }
    let mut gram = vec![[0.0_f64; 2]; cols * cols];
    for r in 0..n_rows {
        let row = &a_rows[r * cols..(r + 1) * cols];
        for i in 0..cols {
            let ri_conj = cconj(row[i]);
            for j in i..cols {
                let prod = cmul(ri_conj, row[j]);
                gram[i * cols + j][0] += prod[0];
                gram[i * cols + j][1] += prod[1];
            }
        }
    }
    for i in 0..cols {
        for j in 0..i {
            gram[i * cols + j] = cconj(gram[j * cols + i]);
        }
    }

    // 2. Eigendecompose A^H A to extract signal subspace V_||.
    let (evals, evecs) = hermitian_eigh(&gram, cols, 60);
    let sigma_max = evals[0].max(0.0).sqrt();
    if sigma_max <= 1e-15 {
        return Err(Kind::Refused.error("ESPIRiT ACS region contains zero energy"));
    }
    let cutoff = (cfg.sv_thresh * sigma_max).powi(2);
    let rank = evals.iter().take_while(|&&ev| ev >= cutoff).count().max(1);

    // 3. Transform each signal-subspace kernel vector into image space on target_dims [nx, ny],
    //    reusing precomputed 1D FFT plans across all rank * coils kernels.
    let n_pix = nx * ny;
    let norm_scale = (n_pix as f64) / (k2 as f64).sqrt();
    let px_inv = FftPlan::new(nx, true);
    let py_inv = FftPlan::new(ny, true);
    let kh = k / 2;
    let sx = nx / 2;
    let sy = ny / 2;
    let kernels_img: Vec<Vec<Vec<[f64; 2]>>> = evecs[..rank]
        .par_iter()
        .map_init(
            || (vec![[0.0_f64; 2]; n_pix], Vec::new(), vec![[0.0_f64; 2]; ny]),
            |(buf, fft_scratch, fft_col), v| {
                let mut per_coil = Vec::with_capacity(coils);
                for c in 0..coils {
                    buf.fill([0.0, 0.0]);
                    for dy in 0..k {
                        for dx in 0..k {
                            let ix = (dx + nx - kh) % nx;
                            let iy = (dy + ny - kh) % ny;
                            let w = v[c * k2 + dy * k + dx];
                            // `v` spans the row space of `A` (`conj(s_c(r)) exp(+i k·r)`), so IFFT of
                            // `conj(v)` recovers `+s_c(+r)` without spatial 180°-flip or phase conjugation.
                            buf[iy * nx + ix] = [w[0] * norm_scale, -w[1] * norm_scale];
                        }
                    }
                    fft_2d_with_plans(buf, nx, ny, &px_inv, &py_inv, fft_scratch, fft_col);
                    let mut shifted = vec![[0.0_f64; 2]; n_pix];
                    for iy in 0..ny {
                        let dy = (iy + sy) % ny;
                        for ix in 0..nx {
                            let dx = (ix + sx) % nx;
                            shifted[dy * nx + dx] = buf[iy * nx + ix];
                        }
                    }
                    per_coil.push(shifted);
                }
                per_coil
            },
        )
        .collect();

    // 4. Parallel zero-allocation per-pixel C x C eigenvalue problem.
    let chunk = (n_pix / (rayon::current_num_threads() * 4).max(1)).clamp(64, 1024);
    let pix_out: Vec<(Vec<f64>, Vec<[f64; 2]>)> = (0..n_pix)
        .step_by(chunk)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map_init(
            || (vec![[0.0_f64; 2]; coils * coils], vec![[0.0_f64; 2]; coils * coils]),
            |(g_pix, v_pix), start| {
                let end = (start + chunk).min(n_pix);
                let len = end - start;
                let mut ev_chunk = vec![0.0_f64; len];
                let mut map_chunk = vec![[0.0_f64; 2]; len * coils];

                for (loc, pix) in (start..end).enumerate() {
                    g_pix.fill([0.0, 0.0]);
                    for kern in kernels_img.iter().take(rank) {
                        for a in 0..coils {
                            let wa = kern[a][pix];
                            for b in a..coils {
                                let wb_c = cconj(kern[b][pix]);
                                let prod = cmul(wa, wb_c);
                                g_pix[a * coils + b][0] += prod[0];
                                g_pix[a * coils + b][1] += prod[1];
                            }
                        }
                    }
                    for a in 0..coils {
                        for b in 0..a {
                            g_pix[a * coils + b] = cconj(g_pix[b * coils + a]);
                        }
                    }
                    let best = hermitian_eigh_inplace(g_pix, v_pix, coils, 30);
                    let lam = g_pix[best * coils + best][0].clamp(0.0, 1.0);
                    ev_chunk[loc] = lam;
                    if lam >= cfg.eig_thresh {
                        let norm =
                            (0..coils).map(|c| cnorm2(v_pix[c * coils + best])).sum::<f64>().sqrt();
                        if norm > 1e-12 {
                            let s0 = v_pix[best];
                            let ph0 = s0[1].atan2(s0[0]);
                            let anchor = [ph0.cos(), -ph0.sin()];
                            let inv_n = 1.0 / norm;
                            for c in 0..coils {
                                let sc = cmul(v_pix[c * coils + best], anchor);
                                map_chunk[loc * coils + c] = [sc[0] * inv_n, sc[1] * inv_n];
                            }
                        }
                    }
                }
                (ev_chunk, map_chunk)
            },
        )
        .collect();

    let mut coil_maps = vec![vec![[0.0_f64; 2]; n_pix]; coils];
    let mut eigenvalues = vec![0.0_f64; n_pix];
    let mut offset = 0usize;
    for (ev_c, map_c) in pix_out {
        let len = ev_c.len();
        eigenvalues[offset..offset + len].copy_from_slice(&ev_c);
        for loc in 0..len {
            for c in 0..coils {
                coil_maps[c][offset + loc] = map_c[loc * coils + c];
            }
        }
        offset += len;
    }

    Ok(EspiritResult { coil_maps, eigenvalues, subspace_rank: rank })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recon::centred_fft_3d;

    #[test]
    fn espirit_recovers_asymmetric_coil_orientation_and_is_scale_invariant() {
        // Regression test for two real-scanner bugs caught on Siemens Verio 3T PTB data:
        // 1) Missing `conj(v)` before IFFT flipped coil maps 180 deg (`conj(S(-r))`),
        // 2) Unscaled Jacobi tolerances (1e-14) aborted on Siemens raw k-space (~1e-6).
        let (nx, ny) = (16usize, 16usize);
        let coils = 2usize;
        // Strongly asymmetric coil sensitivities: coil 0 bright on +x/+y, coil 1 bright on -x/-y
        // with an asymmetric linear phase ramp so conjugation or 180-deg flip is unmistakable.
        let mut true_maps = vec![vec![[0.0_f64; 2]; nx * ny]; coils];
        let mut obj = vec![0.0_f64; nx * ny];
        for iy in 0..ny {
            let y = (iy as f64 - (ny / 2) as f64) / (ny as f64);
            for ix in 0..nx {
                let x = (ix as f64 - (nx / 2) as f64) / (nx as f64);
                let idx = iy * nx + ix;
                if x * x + y * y <= 0.14 {
                    obj[idx] = 1.0;
                }
                let m0 = (0.85 + 0.65 * x + 0.45 * y).max(0.15);
                let m1 = (0.85 - 0.65 * x - 0.45 * y).max(0.15);
                let norm = (m0 * m0 + m1 * m1).sqrt();
                let ph = 1.1 * x - 0.7 * y; // asymmetric relative phase between coil 1 and coil 0
                true_maps[0][idx] = [m0 / norm, 0.0];
                true_maps[1][idx] = [(m1 / norm) * ph.cos(), (m1 / norm) * ph.sin()];
            }
        }
        // Synthesize multi-coil k-space scaled down by 1e-6 (Siemens raw float magnitude).
        let scale = 1e-6;
        let mut kspace = vec![vec![[0.0_f64; 2]; nx * ny]; coils];
        for c in 0..coils {
            for i in 0..(nx * ny) {
                kspace[c][i] =
                    [true_maps[c][i][0] * obj[i] * scale, true_maps[c][i][1] * obj[i] * scale];
            }
            centred_fft_3d(&mut kspace[c], [nx, ny, 1], false);
        }
        let cfg = EspiritConfig { kernel_size: 4, sv_thresh: 0.02, eig_thresh: 0.8 };
        let res = espirit_coil_maps(&kspace, [nx, ny], [nx, ny], cfg).expect("espirit");
        // Check coil 0 magnitude and coil 1 complex value inside the object support.
        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        let mut inside = 0usize;
        for i in 0..(nx * ny) {
            if obj[i] > 0.5 && res.eigenvalues[i] >= 0.8 {
                inside += 1;
                for c in 0..coils {
                    let dr = res.coil_maps[c][i][0] - true_maps[c][i][0];
                    let di = res.coil_maps[c][i][1] - true_maps[c][i][1];
                    err2 += dr * dr + di * di;
                    ref2 += cnorm2(true_maps[c][i]);
                }
            }
        }
        assert!(inside >= 20, "expected >= 20 object pixels with eig >= 0.8, got {inside}");
        let rel_err = (err2 / ref2).sqrt();
        assert!(
            rel_err < 0.05,
            "ESPIRiT asymmetric coil map relative error {rel_err:.4} (would be >0.7 if flipped/conjugated or unscaled)"
        );
    }
}
