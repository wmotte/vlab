//! Compressed Sensing L1-Wavelet (Haar / Daubechies-4 FISTA, Lustig 2007) and Dynamic
//! Low-Rank + Sparse (L+S, Otazo et al. 2015, MRM 73:1125-1136) MRI image reconstruction.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::complex::{cadd, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::{FftPlan, fft_2d_with_plans};

/// Wavelet family for 2D L1-Wavelet compressed sensing reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WaveletKind {
    #[default]
    Haar,
    Daubechies4,
}

/// Forward 1D orthogonal wavelet step on `data[..n]` (`n` even) using circular boundary handling.
fn dwt1d_step(data: &mut [[f64; 2]], n: usize, kind: WaveletKind, scratch: &mut [[f64; 2]]) {
    let half = n / 2;
    match kind {
        WaveletKind::Haar => {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            for i in 0..half {
                let a = data[2 * i];
                let b = data[2 * i + 1];
                scratch[i] = [(a[0] + b[0]) * s, (a[1] + b[1]) * s];
                scratch[half + i] = [(a[0] - b[0]) * s, (a[1] - b[1]) * s];
            }
        }
        WaveletKind::Daubechies4 => {
            let s3 = 3.0_f64.sqrt();
            let d = 4.0 * 2.0_f64.sqrt();
            let h = [(1.0 + s3) / d, (3.0 + s3) / d, (3.0 - s3) / d, (1.0 - s3) / d];
            let g = [h[3], -h[2], h[1], -h[0]];
            for i in 0..half {
                let mut lo = [0.0; 2];
                let mut hi = [0.0; 2];
                for k in 0..4 {
                    let x = data[(2 * i + k) % n];
                    lo[0] += h[k] * x[0];
                    lo[1] += h[k] * x[1];
                    hi[0] += g[k] * x[0];
                    hi[1] += g[k] * x[1];
                }
                scratch[i] = lo;
                scratch[half + i] = hi;
            }
        }
    }
    data[..n].copy_from_slice(&scratch[..n]);
}

/// Inverse 1D orthogonal wavelet step on `data[..n]` (`n` even).
fn idwt1d_step(data: &mut [[f64; 2]], n: usize, kind: WaveletKind, scratch: &mut [[f64; 2]]) {
    let half = n / 2;
    scratch[..n].fill([0.0, 0.0]);
    match kind {
        WaveletKind::Haar => {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            for i in 0..half {
                let lo = data[i];
                let hi = data[half + i];
                scratch[2 * i] = [(lo[0] + hi[0]) * s, (lo[1] + hi[1]) * s];
                scratch[2 * i + 1] = [(lo[0] - hi[0]) * s, (lo[1] - hi[1]) * s];
            }
        }
        WaveletKind::Daubechies4 => {
            let s3 = 3.0_f64.sqrt();
            let d = 4.0 * 2.0_f64.sqrt();
            let h = [(1.0 + s3) / d, (3.0 + s3) / d, (3.0 - s3) / d, (1.0 - s3) / d];
            let g = [h[3], -h[2], h[1], -h[0]];
            for i in 0..half {
                let lo = data[i];
                let hi = data[half + i];
                for k in 0..4 {
                    let idx = (2 * i + k) % n;
                    scratch[idx][0] += h[k] * lo[0] + g[k] * hi[0];
                    scratch[idx][1] += h[k] * lo[1] + g[k] * hi[1];
                }
            }
        }
    }
    data[..n].copy_from_slice(&scratch[..n]);
}

/// Zero-allocation 2D separable orthogonal wavelet transform using caller-supplied scratch.
#[allow(clippy::too_many_arguments)]
fn dwt_2d_with_scratch(
    img: &mut [[f64; 2]],
    nx: usize,
    ny: usize,
    levels: usize,
    kind: WaveletKind,
    inverse: bool,
    line: &mut [[f64; 2]],
    scratch: &mut [[f64; 2]],
) {
    let mut sizes = [(0usize, 0usize); 16];
    let mut n_lev = 0usize;
    let (mut cx, mut cy) = (nx, ny);
    for _ in 0..levels.min(16) {
        if cx < 4 || cy < 4 || !cx.is_multiple_of(2) || !cy.is_multiple_of(2) {
            break;
        }
        sizes[n_lev] = (cx, cy);
        n_lev += 1;
        cx /= 2;
        cy /= 2;
    }
    if !inverse {
        for &(lx, ly) in &sizes[..n_lev] {
            for y in 0..ly {
                line[..lx].copy_from_slice(&img[y * nx..y * nx + lx]);
                dwt1d_step(line, lx, kind, scratch);
                img[y * nx..y * nx + lx].copy_from_slice(&line[..lx]);
            }
            for x in 0..lx {
                for y in 0..ly {
                    line[y] = img[y * nx + x];
                }
                dwt1d_step(line, ly, kind, scratch);
                for y in 0..ly {
                    img[y * nx + x] = line[y];
                }
            }
        }
    } else {
        for &(lx, ly) in sizes[..n_lev].iter().rev() {
            for x in 0..lx {
                for y in 0..ly {
                    line[y] = img[y * nx + x];
                }
                idwt1d_step(line, ly, kind, scratch);
                for y in 0..ly {
                    img[y * nx + x] = line[y];
                }
            }
            for y in 0..ly {
                line[..lx].copy_from_slice(&img[y * nx..y * nx + lx]);
                idwt1d_step(line, lx, kind, scratch);
                img[y * nx..y * nx + lx].copy_from_slice(&line[..lx]);
            }
        }
    }
}

/// Multi-level 2D separable orthogonal wavelet transform (forward or inverse) on `[nx, ny]`.
pub fn dwt_2d(
    img: &mut [[f64; 2]],
    nx: usize,
    ny: usize,
    levels: usize,
    kind: WaveletKind,
    inverse: bool,
) {
    let max_dim = nx.max(ny);
    let mut line = vec![[0.0; 2]; max_dim];
    let mut scratch = vec![[0.0; 2]; max_dim];
    dwt_2d_with_scratch(img, nx, ny, levels, kind, inverse, &mut line, &mut scratch);
}

#[inline]
fn soft_thresh_complex(z: [f64; 2], tau: f64) -> [f64; 2] {
    let mag = z[0].hypot(z[1]);
    if mag <= tau || mag == 0.0 {
        [0.0, 0.0]
    } else {
        let s = (mag - tau) / mag;
        [z[0] * s, z[1] * s]
    }
}

fn fftshift_2d(src: &[[f64; 2]], dst: &mut [[f64; 2]], nx: usize, ny: usize) {
    let sx = nx / 2;
    let sy = ny / 2;
    for y in 0..ny {
        let dy = (y + sy) % ny;
        for x in 0..nx {
            let dx = (x + sx) % nx;
            dst[dy * nx + dx] = src[y * nx + x];
        }
    }
}

/// 2D multi-coil L1-Wavelet FISTA Compressed Sensing reconstruction from undersampled Cartesian
/// k-space `kspace_grid[coil][iy * nx + ix]` with binary sampling mask `mask[iy * nx + ix]`.
///
/// Minimises `0.5 || M F S x - y ||_2^2 + lambda * || W x ||_1`.
#[allow(clippy::too_many_arguments)]
pub fn l1_wavelet_reconstruct(
    kspace_grid: &[Vec<[f64; 2]>],
    mask: &[bool],
    coil_maps: &[Vec<[f64; 2]>],
    dims: [usize; 2],
    lambda: f64,
    kind: WaveletKind,
    levels: usize,
    max_iter: usize,
) -> Result<Vec<[f64; 2]>, Error> {
    let [nx, ny] = dims;
    let n = nx * ny;
    let coils = kspace_grid.len();
    if coils == 0 || n == 0 || mask.len() != n {
        return Err(Kind::Usage.error("invalid dimensions or mask for l1_wavelet_reconstruct"));
    }
    if kspace_grid.iter().any(|k| k.len() != n) {
        return Err(Kind::Usage.error("kspace_grid must match nx * ny per coil"));
    }
    if !coil_maps.is_empty() && (coil_maps.len() != coils || coil_maps.iter().any(|c| c.len() != n))
    {
        return Err(Kind::Usage.error("coil_maps must be empty or match coils x nx*ny"));
    }
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(Kind::Usage.error("lambda must be finite and >= 0"));
    }

    // Precompute reusable 1D FFT plans and scratch buffers once outside FISTA loop (zero inner allocs).
    let scale = 1.0 / (n as f64).sqrt();
    let inv_scale = scale * (n as f64);
    let px_fwd = FftPlan::new(nx, false);
    let py_fwd = FftPlan::new(ny, false);
    let px_inv = FftPlan::new(nx, true);
    let py_inv = FftPlan::new(ny, true);
    let mut fft_scratch = Vec::new();
    let mut fft_col = vec![[0.0; 2]; ny];
    let max_dim = nx.max(ny);
    let mut dwt_line = vec![[0.0; 2]; max_dim];
    let mut dwt_scratch = vec![[0.0; 2]; max_dim];
    let mut tmp = vec![[0.0; 2]; n];
    let mut tmp2 = vec![[0.0; 2]; n];

    let (mut llx, mut lly) = (nx, ny);
    for _ in 0..levels {
        if llx < 4 || lly < 4 || !llx.is_multiple_of(2) || !lly.is_multiple_of(2) {
            break;
        }
        llx /= 2;
        lly /= 2;
    }

    // Estimate Lipschitz constant L = max_r sum_c |S_c(r)|^2.
    let lip = if coil_maps.is_empty() {
        1.0
    } else {
        (0..n)
            .map(|i| coil_maps.iter().map(|c| cnorm2(c[i])).sum::<f64>())
            .fold(0.0_f64, f64::max)
            .max(1e-12)
    };
    let step = 1.0 / lip;

    let mut x = vec![[0.0_f64; 2]; n];
    let mut y = vec![[0.0_f64; 2]; n];
    let mut grad = vec![[0.0_f64; 2]; n];
    let mut coil_img = vec![[0.0_f64; 2]; n];
    let mut x_next = vec![[0.0_f64; 2]; n];
    let mut t_fista = 1.0_f64;

    // Normalize kspace input to match orthonormal FFT scaling
    let y_norm: Vec<Vec<[f64; 2]>> = kspace_grid
        .iter()
        .map(|k| k.iter().map(|&v| [v[0] * scale, v[1] * scale]).collect())
        .collect();

    for _ in 0..max_iter.max(1) {
        grad.fill([0.0, 0.0]);
        for c in 0..coils {
            if coil_maps.is_empty() {
                coil_img.copy_from_slice(&y);
            } else {
                for i in 0..n {
                    coil_img[i] = cmul(y[i], coil_maps[c][i]);
                }
            }
            fftshift_2d(&coil_img, &mut tmp, nx, ny);
            fft_2d_with_plans(&mut tmp, nx, ny, &px_fwd, &py_fwd, &mut fft_scratch, &mut fft_col);
            fftshift_2d(&tmp, &mut tmp2, nx, ny);
            for i in 0..n {
                if mask[i] {
                    tmp2[i] = [
                        tmp2[i][0] * scale - y_norm[c][i][0],
                        tmp2[i][1] * scale - y_norm[c][i][1],
                    ];
                } else {
                    tmp2[i] = [0.0, 0.0];
                }
            }
            fftshift_2d(&tmp2, &mut tmp, nx, ny);
            fft_2d_with_plans(&mut tmp, nx, ny, &px_inv, &py_inv, &mut fft_scratch, &mut fft_col);
            fftshift_2d(&tmp, &mut coil_img, nx, ny);
            if coil_maps.is_empty() {
                for i in 0..n {
                    grad[i][0] += coil_img[i][0] * inv_scale;
                    grad[i][1] += coil_img[i][1] * inv_scale;
                }
            } else {
                for i in 0..n {
                    let sc = [coil_maps[c][i][0] * inv_scale, -coil_maps[c][i][1] * inv_scale];
                    grad[i] = cadd(grad[i], cmul(coil_img[i], sc));
                }
            }
        }
        for i in 0..n {
            x_next[i] = [y[i][0] - step * grad[i][0], y[i][1] - step * grad[i][1]];
        }
        if lambda > 0.0 {
            dwt_2d_with_scratch(
                &mut x_next,
                nx,
                ny,
                levels,
                kind,
                false,
                &mut dwt_line,
                &mut dwt_scratch,
            );
            let tau = step * lambda;
            for iy in 0..ny {
                for ix in 0..nx {
                    if ix < llx && iy < lly {
                        continue;
                    }
                    let idx = iy * nx + ix;
                    x_next[idx] = soft_thresh_complex(x_next[idx], tau);
                }
            }
            dwt_2d_with_scratch(
                &mut x_next,
                nx,
                ny,
                levels,
                kind,
                true,
                &mut dwt_line,
                &mut dwt_scratch,
            );
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_fista * t_fista).sqrt());
        let beta = (t_fista - 1.0) / t_next;
        for i in 0..n {
            y[i] = [
                x_next[i][0] + beta * (x_next[i][0] - x[i][0]),
                x_next[i][1] + beta * (x_next[i][1] - x[i][1]),
            ];
        }
        x.copy_from_slice(&x_next);
        t_fista = t_next;
    }

    Ok(x)
}

/// Output of Dynamic Low-Rank + Sparse (L+S) reconstruction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LowRankSparseResult {
    /// Total dynamic series `M = L + S`, indexed `[frame][iy * nx + ix]`.
    pub frames: Vec<Vec<[f64; 2]>>,
    /// Low-rank background component `L` `[frame][pixel]`.
    pub low_rank: Vec<Vec<[f64; 2]>>,
    /// Temporally sparse dynamic component `S` `[frame][pixel]`.
    pub sparse: Vec<Vec<[f64; 2]>>,
}

/// Singular Value Thresholding (SVT) on an `n_pix x n_frames` complex Casorati matrix
/// (assuming `n_frames <= n_pix`), using Hermitian Jacobi eigendecomposition of the small
/// `n_frames x n_frames` Gram matrix `X^H X`.
fn svt_casorati(frames: &mut [Vec<[f64; 2]>], tau: f64) {
    let nf = frames.len();
    if nf == 0 || tau <= 0.0 {
        return;
    }
    let n_pix = frames[0].len();
    // Gram matrix G = X^H X of size nf x nf
    let mut g = vec![[0.0_f64; 2]; nf * nf];
    for i in 0..nf {
        for j in i..nf {
            let mut sum = [0.0; 2];
            for p in 0..n_pix {
                let a = [frames[i][p][0], -frames[i][p][1]];
                let b = frames[j][p];
                sum[0] += a[0] * b[0] - a[1] * b[1];
                sum[1] += a[0] * b[1] + a[1] * b[0];
            }
            g[i * nf + j] = sum;
            g[j * nf + i] = [sum[0], -sum[1]];
        }
    }
    // Jacobi eigendecomposition of Hermitian nf x nf matrix G = V diag(sigma^2) V^H
    let mut v = vec![[0.0_f64; 2]; nf * nf];
    for i in 0..nf {
        v[i * nf + i] = [1.0, 0.0];
    }
    for _ in 0..40 {
        let mut off_max = 0.0_f64;
        for p in 0..nf {
            for q in (p + 1)..nf {
                let apq = g[p * nf + q];
                let mag = apq[0].hypot(apq[1]);
                off_max = off_max.max(mag);
                if mag <= 1e-14 {
                    continue;
                }
                let app = g[p * nf + p][0];
                let aqq = g[q * nf + q][0];
                let t_val = (aqq - app) / (2.0 * mag);
                let t = if t_val >= 0.0 {
                    1.0 / (t_val + (1.0 + t_val * t_val).sqrt())
                } else {
                    -1.0 / (-t_val + (1.0 + t_val * t_val).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let ep = [apq[0] / mag, apq[1] / mag];
                let em = [ep[0], -ep[1]];
                let sp = [s * ep[0], s * ep[1]];
                let sm = [s * em[0], s * em[1]];
                for r in 0..nf {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = g[r * nf + p];
                    let arq = g[r * nf + q];
                    let new_arp = csub([c * arp[0], c * arp[1]], cmul(sm, arq));
                    let new_arq = cadd(cmul(sp, arp), [c * arq[0], c * arq[1]]);
                    g[r * nf + p] = new_arp;
                    g[p * nf + r] = [new_arp[0], -new_arp[1]];
                    g[r * nf + q] = new_arq;
                    g[q * nf + r] = [new_arq[0], -new_arq[1]];
                }
                g[p * nf + p] = [app - t * mag, 0.0];
                g[q * nf + q] = [aqq + t * mag, 0.0];
                g[p * nf + q] = [0.0, 0.0];
                g[q * nf + p] = [0.0, 0.0];
                for r in 0..nf {
                    let vrp = v[r * nf + p];
                    let vrq = v[r * nf + q];
                    v[r * nf + p] = csub([c * vrp[0], c * vrp[1]], cmul(sm, vrq));
                    v[r * nf + q] = cadd(cmul(sp, vrp), [c * vrq[0], c * vrq[1]]);
                }
            }
        }
        if off_max <= 1e-13 {
            break;
        }
    }
    // Build shrinkage matrix W = V diag(max(sigma - tau, 0) / sigma) V^H so X_new = X * W
    let mut w = vec![[0.0_f64; 2]; nf * nf];
    for k in 0..nf {
        let sigma = g[k * nf + k][0].max(0.0).sqrt();
        if sigma <= tau || sigma <= 1e-15 {
            continue;
        }
        let shrink = (sigma - tau) / sigma;
        for i in 0..nf {
            let vik = v[i * nf + k];
            for j in 0..nf {
                let vjk_c = [v[j * nf + k][0], -v[j * nf + k][1]];
                let p = cmul(vik, vjk_c);
                w[i * nf + j][0] += shrink * p[0];
                w[i * nf + j][1] += shrink * p[1];
            }
        }
    }
    let mut row_tmp = vec![[0.0_f64; 2]; nf];
    for p in 0..n_pix {
        for j in 0..nf {
            let mut acc = [0.0; 2];
            for i in 0..nf {
                let prod = cmul(frames[i][p], w[i * nf + j]);
                acc[0] += prod[0];
                acc[1] += prod[1];
            }
            row_tmp[j] = acc;
        }
        for j in 0..nf {
            frames[j][p] = row_tmp[j];
        }
    }
}

/// Dynamic 2D+t Low-Rank + Sparse (`M = L + S`) reconstruction (Otazo et al. 2015) from
/// undersampled dynamic k-space `kspace_frames[frame][coil][pixel]` with per-frame sampling mask
/// `masks[frame][pixel]`.
///
/// Minimises `0.5 || E(L + S) - d ||_2^2 + lambda_l ||L||_* + lambda_s ||F_t S||_1`.
pub fn low_rank_sparse_reconstruct(
    kspace_frames: &[Vec<Vec<[f64; 2]>>],
    masks: &[Vec<bool>],
    coil_maps: &[Vec<[f64; 2]>],
    dims: [usize; 2],
    lambda_l: f64,
    lambda_s: f64,
    max_iter: usize,
) -> Result<LowRankSparseResult, Error> {
    let nf = kspace_frames.len();
    let [nx, ny] = dims;
    let n = nx * ny;
    if nf == 0 || n == 0 || masks.len() != nf {
        return Err(Kind::Usage.error("invalid frame count or masks for low_rank_sparse"));
    }
    let coils = kspace_frames[0].len();
    if coils == 0
        || kspace_frames.iter().any(|f| f.len() != coils || f.iter().any(|c| c.len() != n))
        || masks.iter().any(|m| m.len() != n)
    {
        return Err(Kind::Usage.error("inconsistent kspace_frames or masks dimensions"));
    }
    if !coil_maps.is_empty() && (coil_maps.len() != coils || coil_maps.iter().any(|c| c.len() != n))
    {
        return Err(Kind::Usage.error("coil_maps must be empty or match coils x nx*ny"));
    }
    let scale = 1.0 / (n as f64).sqrt();
    let inv_scale = scale * (n as f64);
    let px_fwd = FftPlan::new(nx, false);
    let py_fwd = FftPlan::new(ny, false);
    let px_inv = FftPlan::new(nx, true);
    let py_inv = FftPlan::new(ny, true);
    let pt_fwd = FftPlan::new(nf, false);
    let pt_inv = FftPlan::new(nf, true);

    let lip = if coil_maps.is_empty() {
        1.0
    } else {
        (0..n)
            .map(|i| coil_maps.iter().map(|c| cnorm2(c[i])).sum::<f64>())
            .fold(0.0_f64, f64::max)
            .max(1e-12)
    };
    let step = 0.5 / lip;

    // Parallel initialization M0 = E^H d, L0 = M0 (reusing FFT plans & per-thread scratch!)
    let mut l_mat: Vec<Vec<[f64; 2]>> = (0..nf)
        .into_par_iter()
        .map_init(
            || {
                (
                    vec![[0.0; 2]; n],
                    vec![[0.0; 2]; n],
                    vec![[0.0; 2]; n],
                    Vec::new(),
                    vec![[0.0; 2]; ny],
                )
            },
            |(tmp, tmp2, coil_img, fft_scratch, fft_col), f| {
                let mut acc = vec![[0.0_f64; 2]; n];
                for c in 0..coils {
                    for i in 0..n {
                        tmp2[i] = if masks[f][i] {
                            [kspace_frames[f][c][i][0] * scale, kspace_frames[f][c][i][1] * scale]
                        } else {
                            [0.0, 0.0]
                        };
                    }
                    fftshift_2d(tmp2, tmp, nx, ny);
                    fft_2d_with_plans(tmp, nx, ny, &px_inv, &py_inv, fft_scratch, fft_col);
                    fftshift_2d(tmp, coil_img, nx, ny);
                    for i in 0..n {
                        let add = if coil_maps.is_empty() {
                            [coil_img[i][0] * inv_scale, coil_img[i][1] * inv_scale]
                        } else {
                            cmul(
                                coil_img[i],
                                [coil_maps[c][i][0] * inv_scale, -coil_maps[c][i][1] * inv_scale],
                            )
                        };
                        acc[i] = cadd(acc[i], add);
                    }
                }
                acc
            },
        )
        .collect();
    let mut s_mat = vec![vec![[0.0_f64; 2]; n]; nf];
    let mut m_mat = l_mat.clone();
    let mut t_line = vec![[0.0; 2]; nf];
    let mut t_scratch = Vec::new();

    let nf_f64 = nf as f64;
    let tau_t = step * lambda_s * nf_f64.sqrt();
    for _ in 0..max_iter.max(1) {
        // 1. In-place Low-rank proximal step on M - S (zero full-series reallocation!)
        for f in 0..nf {
            for i in 0..n {
                l_mat[f][i] = csub(m_mat[f][i], s_mat[f][i]);
            }
        }
        svt_casorati(&mut l_mat, step * lambda_l);

        // 2. Temporal-FFT sparse proximal step on M - L reusing precomputed FftPlan
        for i in 0..n {
            for f in 0..nf {
                t_line[f] = csub(m_mat[f][i], l_mat[f][i]);
            }
            pt_fwd.run(&mut t_line, &mut t_scratch);
            for v in &mut t_line {
                *v = soft_thresh_complex(*v, tau_t);
            }
            pt_inv.run(&mut t_line, &mut t_scratch);
            for f in 0..nf {
                s_mat[f][i] = t_line[f];
            }
        }

        // 3. Parallel per-frame data-consistency gradient step reusing FFT plans & per-thread scratch
        m_mat.par_iter_mut().enumerate().for_each_init(
            || {
                (
                    vec![[0.0; 2]; n],
                    vec![[0.0; 2]; n],
                    vec![[0.0; 2]; n],
                    vec![[0.0; 2]; n],
                    Vec::new(),
                    vec![[0.0; 2]; ny],
                )
            },
            |(tmp, tmp2, coil_img, grad, fft_scratch, fft_col), (f, mf)| {
                grad.fill([0.0, 0.0]);

                for i in 0..n {
                    mf[i] = cadd(l_mat[f][i], s_mat[f][i]);
                }
                for c in 0..coils {
                    for i in 0..n {
                        coil_img[i] =
                            if coil_maps.is_empty() { mf[i] } else { cmul(mf[i], coil_maps[c][i]) };
                    }
                    fftshift_2d(coil_img, tmp, nx, ny);
                    fft_2d_with_plans(tmp, nx, ny, &px_fwd, &py_fwd, fft_scratch, fft_col);
                    fftshift_2d(tmp, tmp2, nx, ny);
                    for i in 0..n {
                        if masks[f][i] {
                            let d = [
                                kspace_frames[f][c][i][0] * scale,
                                kspace_frames[f][c][i][1] * scale,
                            ];
                            tmp2[i] = [tmp2[i][0] * scale - d[0], tmp2[i][1] * scale - d[1]];
                        } else {
                            tmp2[i] = [0.0, 0.0];
                        }
                    }
                    fftshift_2d(tmp2, tmp, nx, ny);
                    fft_2d_with_plans(tmp, nx, ny, &px_inv, &py_inv, fft_scratch, fft_col);
                    fftshift_2d(tmp, coil_img, nx, ny);
                    for i in 0..n {
                        let add = if coil_maps.is_empty() {
                            [coil_img[i][0] * inv_scale, coil_img[i][1] * inv_scale]
                        } else {
                            cmul(
                                coil_img[i],
                                [coil_maps[c][i][0] * inv_scale, -coil_maps[c][i][1] * inv_scale],
                            )
                        };
                        grad[i] = cadd(grad[i], add);
                    }
                }
                for i in 0..n {
                    mf[i][0] -= step * grad[i][0];
                    mf[i][1] -= step * grad[i][1];
                }
            },
        );
    }

    Ok(LowRankSparseResult { frames: m_mat, low_rank: l_mat, sparse: s_mat })
}
