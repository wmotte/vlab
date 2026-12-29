//! Simultaneous Multi-Slice (SMS / Multiband) MRI reconstruction:
//! - **Blipped-CAIPI SMS-SENSE** (Setsompop et al. 2012, MRM 67:1210-1224): exact regularized
//!   slice-unfolding with per-slice cyclic phase-encode FOV shifts and Pruessmann multi-slice
//!   g-factor maps.
//! - **Split Slice-GRAPPA** (Cauley et al. 2014, MRM 72:93-102): leakage-minimizing k-space
//!   slice-separation kernels calibrated from single-band reference slices.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_primitives::complex::{cadd, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

/// Result of Blipped-CAIPI SMS-SENSE slice unfolding.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmsSenseResult {
    /// Separated complex images `[slice][iy * nx + ix]`.
    pub slices: Vec<Vec<[f64; 2]>>,
    /// Per-slice g-factor maps `[slice][iy * nx + ix]` (`>= 1.0`).
    pub g_factors: Vec<Vec<f64>>,
}

/// Invert a small Hermitian positive-definite `m x m` matrix in-place via Gauss-Jordan
/// elimination using caller-provided `a` (overwritten) and `inv` buffers (zero allocations).
fn invert_hermitian_into(a: &mut [[f64; 2]], inv: &mut [[f64; 2]], m: usize) -> Result<(), Error> {
    inv.fill([0.0, 0.0]);
    for i in 0..m {
        inv[i * m + i] = [1.0, 0.0];
    }
    for col in 0..m {
        let mut piv = col;
        let mut best = cnorm2(a[col * m + col]);
        for r in (col + 1)..m {
            let v = cnorm2(a[r * m + col]);
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= 1e-30 {
            return Err(Kind::Unsettled.error("singular matrix in SMS unfolding"));
        }
        if piv != col {
            for k in 0..m {
                a.swap(col * m + k, piv * m + k);
                inv.swap(col * m + k, piv * m + k);
            }
        }
        let d = a[col * m + col];
        let d_n2 = cnorm2(d);
        let d_inv = [d[0] / d_n2, -d[1] / d_n2];
        for k in 0..m {
            a[col * m + k] = cmul(a[col * m + k], d_inv);
            inv[col * m + k] = cmul(inv[col * m + k], d_inv);
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let f = a[r * m + col];
            if f[0] == 0.0 && f[1] == 0.0 {
                continue;
            }
            for k in 0..m {
                let t1 = cmul(f, a[col * m + k]);
                let t2 = cmul(f, inv[col * m + k]);
                a[r * m + k] = csub(a[r * m + k], t1);
                inv[r * m + k] = csub(inv[r * m + k], t2);
            }
        }
    }
    Ok(())
}

/// Invert a small Hermitian positive-definite `m x m` matrix via Gauss-Jordan elimination.
fn invert_hermitian(mat: &[[f64; 2]], m: usize) -> Result<Vec<[f64; 2]>, Error> {
    let mut a = mat.to_vec();
    let mut inv = vec![[0.0_f64; 2]; m * m];
    invert_hermitian_into(&mut a, &mut inv, m)?;
    Ok(inv)
}

/// Blipped-CAIPI SMS-SENSE reconstruction separating `mb` simultaneously excited slices.
///
/// - `collapsed_coil_imgs[coil][iy * nx + ix]`: aliased multi-coil 2D image formed from the
///   collapsed multiband k-space (`sum_s S_{c,s}(x, y - shift_s) * x_s(x, y - shift_s)`).
/// - `slice_coil_maps[slice][coil][iy * nx + ix]`: complex sensitivity maps per slice.
/// - `caipi_shifts_y[slice]`: integer cyclic FOV shift in pixels along `y` applied by blipped-CAIPI
///   (e.g. `[0, ny/2]` for MB=2 CAIPI-2).
pub fn sms_sense_reconstruct(
    collapsed_coil_imgs: &[Vec<[f64; 2]>],
    slice_coil_maps: &[Vec<Vec<[f64; 2]>>],
    caipi_shifts_y: &[usize],
    dims: [usize; 2],
    reg_lambda: f64,
) -> Result<SmsSenseResult, Error> {
    let [nx, ny] = dims;
    let n = nx * ny;
    let mb = slice_coil_maps.len();
    let coils = collapsed_coil_imgs.len();
    if mb == 0 || coils == 0 || n == 0 || caipi_shifts_y.len() != mb {
        return Err(Kind::Usage.error("invalid SMS-SENSE dimensions"));
    }
    if coils < mb {
        return Err(Kind::Refused
            .error(format!("SMS-SENSE requires coils ({coils}) >= multiband factor ({mb})")));
    }
    if collapsed_coil_imgs.iter().any(|c| c.len() != n)
        || slice_coil_maps.iter().any(|s| s.len() != coils || s.iter().any(|c| c.len() != n))
    {
        return Err(Kind::Usage.error("SMS-SENSE input sizes do not match nx * ny"));
    }

    // Parallel zero-allocation per-row SMS-SENSE unfolding
    struct RowOut {
        iy: usize,
        slices: Vec<Vec<[f64; 2]>>,
        g: Vec<Vec<f64>>,
    }
    let row_results: Result<Vec<RowOut>, Error> = (0..ny)
        .into_par_iter()
        .map_init(
            || {
                (
                    vec![[0.0_f64; 2]; coils * mb],
                    vec![[0.0_f64; 2]; mb * mb],
                    vec![[0.0_f64; 2]; mb * mb],
                    vec![[0.0_f64; 2]; mb * mb],
                    vec![[0.0_f64; 2]; mb],
                    vec![0usize; mb],
                )
            },
            |(s_mat, h_mat, h_reg, h_inv, rhs, src_pix), iy| {
                let mut row_slices = vec![vec![[0.0_f64; 2]; nx]; mb];
                let mut row_g = vec![vec![1.0_f64; nx]; mb];

                for ix in 0..nx {
                    let p_alias = iy * nx + ix;
                    for s in 0..mb {
                        let sy = (iy + ny - (caipi_shifts_y[s] % ny)) % ny;
                        src_pix[s] = sy * nx + ix;
                    }
                    for c in 0..coils {
                        for s in 0..mb {
                            s_mat[c * mb + s] = slice_coil_maps[s][c][src_pix[s]];
                        }
                    }
                    h_mat.fill([0.0, 0.0]);
                    rhs.fill([0.0, 0.0]);
                    for c in 0..coils {
                        let yc = collapsed_coil_imgs[c][p_alias];
                        for i in 0..mb {
                            let sci = [s_mat[c * mb + i][0], -s_mat[c * mb + i][1]];
                            rhs[i] = cadd(rhs[i], cmul(sci, yc));
                            for j in 0..mb {
                                h_mat[i * mb + j] =
                                    cadd(h_mat[i * mb + j], cmul(sci, s_mat[c * mb + j]));
                            }
                        }
                    }
                    let trace: f64 = (0..mb).map(|i| h_mat[i * mb + i][0]).sum();
                    if trace <= 1e-24 {
                        continue;
                    }
                    h_reg.copy_from_slice(h_mat);
                    let lam = reg_lambda.max(0.0) * (trace / mb as f64).max(1e-12);
                    for i in 0..mb {
                        h_reg[i * mb + i][0] += lam;
                    }
                    invert_hermitian_into(h_reg, h_inv, mb)?;
                    for s in 0..mb {
                        let mut val = [0.0; 2];
                        for j in 0..mb {
                            val = cadd(val, cmul(h_inv[s * mb + j], rhs[j]));
                        }
                        row_slices[s][ix] = val;
                        let mut noise_var = 0.0_f64;
                        for a in 0..mb {
                            let mut tmp = [0.0; 2];
                            for b in 0..mb {
                                tmp = cadd(tmp, cmul(h_mat[a * mb + b], h_inv[b * mb + s]));
                            }
                            let prod = cmul(h_inv[s * mb + a], tmp);
                            noise_var += prod[0];
                        }
                        row_g[s][ix] = (h_mat[s * mb + s][0] * noise_var.max(0.0)).sqrt().max(1.0);
                    }
                }
                Ok(RowOut { iy, slices: row_slices, g: row_g })
            },
        )
        .collect();

    let mut slices = vec![vec![[0.0_f64; 2]; n]; mb];
    let mut g_factors = vec![vec![1.0_f64; n]; mb];
    for RowOut { iy, slices: row_s, g: row_g } in row_results? {
        for s in 0..mb {
            let sy = (iy + ny - (caipi_shifts_y[s] % ny)) % ny;
            slices[s][sy * nx..(sy + 1) * nx].copy_from_slice(&row_s[s]);
            g_factors[s][sy * nx..(sy + 1) * nx].copy_from_slice(&row_g[s]);
        }
    }

    Ok(SmsSenseResult { slices, g_factors })
}

/// Split Slice-GRAPPA (Cauley et al. 2014) k-space slice separation.
///
/// Calibrates leakage-minimizing `k x k` k-space kernels `w_s` for each slice `s` by solving
/// `(sum_j A_j^H A_j + lambda I) w_s = A_s^H b_s` on single-band calibration k-spaces
/// `calib_slices[slice][coil][iy * nx + ix]`, then applies `w_s` to the collapsed multiband
/// k-space `collapsed_kspace[coil][iy * nx + ix]` to recover per-slice multi-coil k-spaces.
pub fn slice_grappa_reconstruct(
    collapsed_kspace: &[Vec<[f64; 2]>],
    calib_slices: &[Vec<Vec<[f64; 2]>>],
    dims: [usize; 2],
    kernel_size: usize,
    reg_lambda: f64,
) -> Result<Vec<Vec<Vec<[f64; 2]>>>, Error> {
    let [nx, ny] = dims;
    let n = nx * ny;
    let mb = calib_slices.len();
    let coils = collapsed_kspace.len();
    if mb == 0 || coils == 0 || n == 0 || kernel_size == 0 || kernel_size.is_multiple_of(2) {
        return Err(Kind::Usage
            .error("slice_grappa_reconstruct requires odd kernel_size >= 1 and non-empty inputs"));
    }
    if kernel_size > nx || kernel_size > ny {
        return Err(Kind::Usage.error("kernel_size exceeds k-space dimensions"));
    }
    if collapsed_kspace.iter().any(|c| c.len() != n)
        || calib_slices.iter().any(|s| s.len() != coils || s.iter().any(|c| c.len() != n))
    {
        return Err(Kind::Usage.error("slice_grappa_reconstruct size mismatch"));
    }

    let kh = kernel_size / 2;
    let k2 = kernel_size * kernel_size;
    let feat = coils * k2;
    if feat > 512 {
        return Err(Kind::Refused.error("Slice-GRAPPA feature dimension coils*k^2 exceeds 512"));
    }

    // Build shared Split-Slice-GRAPPA normal matrix: M = sum_s A_s^H A_s + lambda I
    let mut gram = vec![[0.0_f64; 2]; feat * feat];
    let mut rhs_all = vec![vec![[0.0_f64; 2]; feat * coils]; mb];
    let mut patch = vec![[0.0_f64; 2]; feat];

    for (s, cal) in calib_slices.iter().enumerate() {
        for iy in kh..(ny - kh) {
            for ix in kh..(nx - kh) {
                let mut f = 0;
                for cmap in cal {
                    for dy in 0..kernel_size {
                        for dx in 0..kernel_size {
                            patch[f] = cmap[(iy + dy - kh) * nx + (ix + dx - kh)];
                            f += 1;
                        }
                    }
                }
                for i in 0..feat {
                    let pi_c = [patch[i][0], -patch[i][1]];
                    for j in i..feat {
                        let prod = cmul(pi_c, patch[j]);
                        gram[i * feat + j][0] += prod[0];
                        gram[i * feat + j][1] += prod[1];
                    }
                    for c_out in 0..coils {
                        let tgt = cal[c_out][iy * nx + ix];
                        let prod = cmul(pi_c, tgt);
                        rhs_all[s][i * coils + c_out][0] += prod[0];
                        rhs_all[s][i * coils + c_out][1] += prod[1];
                    }
                }
            }
        }
    }
    for i in 0..feat {
        for j in 0..i {
            gram[i * feat + j] = [gram[j * feat + i][0], -gram[j * feat + i][1]];
        }
    }
    let mean_diag = (0..feat).map(|i| gram[i * feat + i][0]).sum::<f64>() / feat as f64;
    let lam = reg_lambda.max(1e-6) * mean_diag.max(1e-12);
    for i in 0..feat {
        gram[i * feat + i][0] += lam;
    }
    let gram_inv = invert_hermitian(&gram, feat)?;

    // Solve weights W_s [feat x coils] and apply to collapsed_kspace
    let mut out = vec![vec![vec![[0.0_f64; 2]; n]; coils]; mb];
    let mut weights = vec![[0.0_f64; 2]; feat * coils];
    for s in 0..mb {
        weights.fill([0.0, 0.0]);
        for i in 0..feat {
            for c_out in 0..coils {
                let mut acc = [0.0; 2];
                for j in 0..feat {
                    acc = cadd(acc, cmul(gram_inv[i * feat + j], rhs_all[s][j * coils + c_out]));
                }
                weights[i * coils + c_out] = acc;
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                let mut f = 0;
                for cmap in collapsed_kspace {
                    for dy in 0..kernel_size {
                        let sy = (iy + dy + ny - kh) % ny;
                        for dx in 0..kernel_size {
                            let sx = (ix + dx + nx - kh) % nx;
                            patch[f] = cmap[sy * nx + sx];
                            f += 1;
                        }
                    }
                }
                for c_out in 0..coils {
                    let mut val = [0.0; 2];
                    for i in 0..feat {
                        val = cadd(val, cmul(patch[i], weights[i * coils + c_out]));
                    }
                    out[s][c_out][iy * nx + ix] = val;
                }
            }
        }
    }

    Ok(out)
}
