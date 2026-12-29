//! MRzero-style end-to-end differentiable 2D MRI k-space and image encoding.
//!
//! Differentiates through a multi-TR spoiled gradient-echo acquisition directly on an
//! `ImagePhantom`:
//! - Per-TR excitation flip angles `alpha[0..n_tr]` (rad) and RF phases `phi[0..n_tr]` (rad),
//! - Per-sample 2D k-space encoding coordinates `(kx[0..m], ky[0..m])` (1/m) per TR,
//! - Multi-coil receive sensitivity maps `S_c(r)` and spatial `B0(r)`, `B1+(r)`, `T1(r)`, `T2(r)`.
//!
//! Computes exact reverse-mode VJPs `dL/d(alpha, phi, kx, ky)` in `O(n_active * n_samples)` with
//! zero inner-loop heap allocations, plugging directly into `vlab::autodiff::optimize`.

use super::objectives::{Objective, ObjectiveEval};
use rayon::prelude::*;
use std::f64::consts::TAU;
use vlab_image::ImagePhantom;
use vlab_primitives::error::{Error, Kind};

/// Compact active-voxel representation hoisted once outside the optimization loop.
struct ActiveVoxel {
    x: f64,
    y: f64,
    m0: f64,
    b1: f64,
    b0_hz: f64,
    e1_tr: f64,
    e2_te: f64,
    voxel_idx: usize,
}

/// Output of differentiable 2D spoiled-GRE k-space simulation.
#[derive(Clone, Debug)]
pub struct DiffImageEval {
    /// Simulated complex k-space `[sample][coil]` (`[re, im]`).
    pub kspace: Vec<Vec<[f64; 2]>>,
    /// Exact gradients w.r.t. per-TR flip angles `alpha[0..n_tr]` (rad).
    pub grad_alpha: Vec<f64>,
    /// Exact gradients w.r.t. per-TR RF phases `phi[0..n_tr]` (rad).
    pub grad_phi: Vec<f64>,
    /// Exact gradients w.r.t. per-sample `kx[0..n_samples]` (m).
    pub grad_kx: Vec<f64>,
    /// Exact gradients w.r.t. per-sample `ky[0..n_samples]` (m).
    pub grad_ky: Vec<f64>,
}

/// Input arguments for 3D + per-sample-time differentiable spoiled-GRE k-space simulation
/// (supports 3D `kz` encoding and per-sample `T2*` decay + `B0` EPI/spiral phase distortion).
pub struct DiffImage3DArgs<'a> {
    pub phantom: &'a ImagePhantom,
    pub tr_s: f64,
    pub samples_per_tr: usize,
    pub alpha: &'a [f64],
    pub phi: &'a [f64],
    pub kx: &'a [f64],
    pub ky: &'a [f64],
    pub kz: &'a [f64],
    /// Per-sample echo/readout time `t_m >= 0` in seconds (drives `exp(-t_m / T2*)` and
    /// `-2 pi B0(r) t_m` off-resonance phase accrual during EPI/spiral readouts).
    pub sample_times_s: &'a [f64],
}

/// Output of 3D + per-sample-time differentiable MRI encoding (`grad_kz` included).
#[derive(Clone, Debug)]
pub struct DiffImage3DEval {
    pub kspace: Vec<Vec<[f64; 2]>>,
    pub grad_alpha: Vec<f64>,
    pub grad_phi: Vec<f64>,
    pub grad_kx: Vec<f64>,
    pub grad_ky: Vec<f64>,
    pub grad_kz: Vec<f64>,
}

/// End-to-end differentiable 3D spoiled-GRE k-space forward + exact reverse-mode VJP accelerated
/// on Apple Silicon Metal GPU (`--features metal` on macOS). Matches [`diff_image_3d_forward_vjp`]
/// up to single-precision (`f32`) rounding.
pub fn diff_image_3d_forward_vjp_gpu(
    args: &DiffImage3DArgs<'_>,
    bar_kspace: &[Vec<[f64; 2]>],
) -> Result<DiffImage3DEval, Error> {
    use vlab_metal::{AdImg3DParamsC, GpuAdVoxelC, autodiff_img3d_vjp_gpu};
    let DiffImage3DArgs { phantom, tr_s, samples_per_tr, alpha, phi, kx, ky, kz, sample_times_s } =
        *args;
    phantom.validate()?;
    let n_tr = alpha.len();
    let n_samples = n_tr.saturating_mul(samples_per_tr);
    if n_tr == 0
        || samples_per_tr == 0
        || phi.len() != n_tr
        || kx.len() != n_samples
        || ky.len() != n_samples
        || kz.len() != n_samples
        || sample_times_s.len() != n_samples
        || bar_kspace.len() != n_samples
        || !tr_s.is_finite()
        || tr_s <= 0.0
    {
        return Err(
            Kind::Usage.error("invalid dimensions or timings in diff_image_3d_forward_vjp_gpu")
        );
    }
    let coils = phantom.coil_maps.len().max(1);
    if bar_kspace.iter().any(|r| r.len() != coils) {
        return Err(Kind::Usage.error("bar_kspace coil count does not match phantom"));
    }
    let [nx, ny, nz] = phantom.dims;
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    let relax: Vec<(f32, f32)> = phantom
        .tissues
        .iter()
        .map(|t| ((-tr_s / t.t1).exp() as f32, (1.0 / t.t2star) as f32))
        .collect();
    let mut gpu_voxels = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v_idx = (iz * ny + iy) * nx + ix;
                let m0 = phantom.m0[v_idx];
                if m0 <= 0.0 {
                    continue;
                }
                let p = phantom.voxel_center_m(ix, iy, iz);
                let (e1_tr, inv_t2s) = relax[phantom.tissue_idx[v_idx]];
                gpu_voxels.push(GpuAdVoxelC {
                    pos_m0: [p[0] as f32, p[1] as f32, p[2] as f32, m0 as f32],
                    b0_b1_e1_it2s: [
                        if has_b0 { phantom.b0_hz[v_idx] as f32 } else { 0.0 },
                        if has_b1 { phantom.b1_rel[v_idx] as f32 } else { 1.0 },
                        e1_tr,
                        inv_t2s,
                    ],
                    meta: [v_idx as u32, 0, 0, 0],
                });
            }
        }
    }
    let coil_flat: Vec<[f32; 2]> = phantom
        .coil_maps
        .iter()
        .flat_map(|cm| cm.iter().map(|&v| [v[0] as f32, v[1] as f32]))
        .collect();
    let alpha_phi: Vec<[f32; 2]> =
        alpha.iter().zip(phi).map(|(&a, &p)| [a as f32, p as f32]).collect();
    let k_and_t: Vec<[f32; 4]> = (0..n_samples)
        .map(|s| [kx[s] as f32, ky[s] as f32, kz[s] as f32, sample_times_s[s] as f32])
        .collect();
    let bar_flat: Vec<[f32; 2]> =
        bar_kspace.iter().flat_map(|r| r.iter().map(|&v| [v[0] as f32, v[1] as f32])).collect();
    let params = AdImg3DParamsC {
        n_voxels: gpu_voxels.len() as u32,
        n_tr: n_tr as u32,
        samples_per_tr: samples_per_tr as u32,
        n_coils: coils as u32,
        n_phantom_voxels: if phantom.coil_maps.is_empty() {
            0
        } else {
            phantom.voxel_count() as u32
        },
        n_groups: gpu_voxels.len().div_ceil(128) as u32,
        _pad0: 0,
        _pad1: 0,
    };
    let (k_flat, grad_tr, grad_k) =
        autodiff_img3d_vjp_gpu(&params, &gpu_voxels, &coil_flat, &alpha_phi, &k_and_t, &bar_flat)?;
    let kspace: Vec<Vec<[f64; 2]>> = k_flat.chunks_exact(coils).map(|c| c.to_vec()).collect();
    let grad_alpha = grad_tr.iter().map(|g| g[0]).collect();
    let grad_phi = grad_tr.iter().map(|g| g[1]).collect();
    let grad_kx = grad_k.iter().map(|g| g[0]).collect();
    let grad_ky = grad_k.iter().map(|g| g[1]).collect();
    let grad_kz = grad_k.iter().map(|g| g[2]).collect();
    Ok(DiffImage3DEval { kspace, grad_alpha, grad_phi, grad_kx, grad_ky, grad_kz })
}

/// End-to-end differentiable 3D spoiled-GRE k-space forward + exact reverse-mode VJP with
/// per-sample `t_m` (`T2*` decay + `B0` distortion) and 3D `(kx, ky, kz)` coordinates.
pub fn diff_image_3d_forward_vjp(
    args: &DiffImage3DArgs<'_>,
    bar_kspace: &[Vec<[f64; 2]>],
) -> Result<DiffImage3DEval, Error> {
    let DiffImage3DArgs { phantom, tr_s, samples_per_tr, alpha, phi, kx, ky, kz, sample_times_s } =
        *args;
    phantom.validate()?;
    let n_tr = alpha.len();
    let n_samples = n_tr.saturating_mul(samples_per_tr);
    if n_tr == 0
        || samples_per_tr == 0
        || phi.len() != n_tr
        || kx.len() != n_samples
        || ky.len() != n_samples
        || kz.len() != n_samples
        || sample_times_s.len() != n_samples
        || bar_kspace.len() != n_samples
        || !tr_s.is_finite()
        || tr_s <= 0.0
        || !alpha.iter().all(|v| v.is_finite())
        || !phi.iter().all(|v| v.is_finite())
        || !kx.iter().all(|v| v.is_finite())
        || !ky.iter().all(|v| v.is_finite())
        || !kz.iter().all(|v| v.is_finite())
        || !sample_times_s.iter().all(|v| v.is_finite() && *v >= 0.0)
        || !bar_kspace.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid dimensions or timings in diff_image_3d_forward_vjp"));
    }
    let coils = phantom.coil_maps.len().max(1);
    if bar_kspace.iter().any(|r| r.len() != coils) {
        return Err(Kind::Usage.error("bar_kspace coil count does not match phantom"));
    }
    let [nx, ny, nz] = phantom.dims;
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    struct Voxel3D {
        p: [f64; 3],
        m0: f64,
        b1: f64,
        b0_hz: f64,
        e1_tr: f64,
        inv_t2star: f64,
        voxel_idx: usize,
    }
    let relax: Vec<(f64, f64)> =
        phantom.tissues.iter().map(|t| ((-tr_s / t.t1).exp(), 1.0 / t.t2star)).collect();
    let mut voxels = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v_idx = (iz * ny + iy) * nx + ix;
                let m0 = phantom.m0[v_idx];
                if m0 <= 0.0 {
                    continue;
                }
                let (e1_tr, inv_t2star) = relax[phantom.tissue_idx[v_idx]];
                voxels.push(Voxel3D {
                    p: phantom.voxel_center_m(ix, iy, iz),
                    m0,
                    b1: if has_b1 { phantom.b1_rel[v_idx] } else { 1.0 },
                    b0_hz: if has_b0 { phantom.b0_hz[v_idx] } else { 0.0 },
                    e1_tr,
                    inv_t2star,
                    voxel_idx: v_idx,
                });
            }
        }
    }
    let bar_flat: Vec<[f64; 2]> = bar_kspace.iter().flat_map(|r| r.iter().copied()).collect();
    struct Acc3D {
        k_flat: Vec<[f64; 2]>,
        grad_alpha: Vec<f64>,
        grad_phi: Vec<f64>,
        grad_kx: Vec<f64>,
        grad_ky: Vec<f64>,
        grad_kz: Vec<f64>,
        mz_hist: Vec<f64>,
        sin_a: Vec<f64>,
        cos_a: Vec<f64>,
        bar_mz_tr: Vec<f64>,
        voxel_coils: Vec<[f64; 2]>,
    }
    let make_acc = || Acc3D {
        k_flat: vec![[0.0_f64; 2]; n_samples * coils],
        grad_alpha: vec![0.0_f64; n_tr],
        grad_phi: vec![0.0_f64; n_tr],
        grad_kx: vec![0.0_f64; n_samples],
        grad_ky: vec![0.0_f64; n_samples],
        grad_kz: vec![0.0_f64; n_samples],
        mz_hist: vec![0.0_f64; n_tr + 1],
        sin_a: vec![0.0_f64; n_tr],
        cos_a: vec![0.0_f64; n_tr],
        bar_mz_tr: vec![0.0_f64; n_tr],
        voxel_coils: vec![[0.0_f64; 2]; phantom.coil_maps.len()],
    };
    let process = |mut acc: Acc3D, chunk: &[Voxel3D]| -> Acc3D {
        for v in chunk {
            for (dst, cmap) in acc.voxel_coils.iter_mut().zip(&phantom.coil_maps) {
                *dst = cmap[v.voxel_idx];
            }
            acc.mz_hist[0] = 1.0;
            for tr in 0..n_tr {
                let (s, c) = (v.b1 * alpha[tr]).sin_cos();
                acc.sin_a[tr] = s;
                acc.cos_a[tr] = c;
                acc.mz_hist[tr + 1] = acc.mz_hist[tr] * c * v.e1_tr + (1.0 - v.e1_tr);
            }
            for tr in 0..n_tr {
                let base_amp = v.m0 * acc.mz_hist[tr] * acc.sin_a[tr];
                let sample_start = tr * samples_per_tr;
                let mut bar_base_amp = 0.0_f64;
                let mut bar_phi_tr = 0.0_f64;
                for j in 0..samples_per_tr {
                    let s_idx = sample_start + j;
                    let tm = sample_times_s[s_idx];
                    let e2s = (-tm * v.inv_t2star).exp();
                    let amp = base_amp * e2s;
                    let ang = phi[tr]
                        - TAU
                            * (kx[s_idx] * v.p[0]
                                + ky[s_idx] * v.p[1]
                                + kz[s_idx] * v.p[2]
                                + v.b0_hz * tm);
                    let (si, co) = ang.sin_cos();
                    let m_re = amp * co;
                    let m_im = amp * si;
                    let row_off = s_idx * coils;
                    let (bar_m_re, bar_m_im) = if acc.voxel_coils.is_empty() {
                        acc.k_flat[row_off][0] += m_re;
                        acc.k_flat[row_off][1] += m_im;
                        (bar_flat[row_off][0], bar_flat[row_off][1])
                    } else {
                        let (mut re, mut im) = (0.0, 0.0);
                        for (c, &sc) in acc.voxel_coils.iter().enumerate() {
                            acc.k_flat[row_off + c][0] += m_re * sc[0] - m_im * sc[1];
                            acc.k_flat[row_off + c][1] += m_re * sc[1] + m_im * sc[0];
                            let bk = bar_flat[row_off + c];
                            re += bk[0] * sc[0] + bk[1] * sc[1];
                            im += -bk[0] * sc[1] + bk[1] * sc[0];
                        }
                        (re, im)
                    };
                    bar_base_amp += e2s * (bar_m_re * co + bar_m_im * si);
                    let bar_ang = amp * (-bar_m_re * si + bar_m_im * co);
                    bar_phi_tr += bar_ang;
                    acc.grad_kx[s_idx] += -TAU * v.p[0] * bar_ang;
                    acc.grad_ky[s_idx] += -TAU * v.p[1] * bar_ang;
                    acc.grad_kz[s_idx] += -TAU * v.p[2] * bar_ang;
                }
                acc.grad_phi[tr] += bar_phi_tr;
                acc.bar_mz_tr[tr] = bar_base_amp * v.m0 * acc.sin_a[tr];
                acc.grad_alpha[tr] += bar_base_amp * v.m0 * acc.mz_hist[tr] * acc.cos_a[tr] * v.b1;
            }
            let mut adj_mz = 0.0_f64;
            for tr in (0..n_tr).rev() {
                acc.grad_alpha[tr] += -adj_mz * acc.mz_hist[tr] * acc.sin_a[tr] * v.b1 * v.e1_tr;
                adj_mz = adj_mz * acc.cos_a[tr] * v.e1_tr + acc.bar_mz_tr[tr];
            }
        }
        acc
    };
    let merged = if voxels.len() >= 128 {
        voxels.par_chunks(64).fold(make_acc, process).reduce(make_acc, |mut a, b| {
            for (x, y) in a.k_flat.iter_mut().zip(&b.k_flat) {
                x[0] += y[0];
                x[1] += y[1];
            }
            for (x, y) in a.grad_alpha.iter_mut().zip(&b.grad_alpha) {
                *x += *y;
            }
            for (x, y) in a.grad_phi.iter_mut().zip(&b.grad_phi) {
                *x += *y;
            }
            for (x, y) in a.grad_kx.iter_mut().zip(&b.grad_kx) {
                *x += *y;
            }
            for (x, y) in a.grad_ky.iter_mut().zip(&b.grad_ky) {
                *x += *y;
            }
            for (x, y) in a.grad_kz.iter_mut().zip(&b.grad_kz) {
                *x += *y;
            }
            a
        })
    } else {
        process(make_acc(), &voxels)
    };
    let kspace = merged.k_flat.chunks_exact(coils).map(<[[f64; 2]]>::to_vec).collect();
    Ok(DiffImage3DEval {
        kspace,
        grad_alpha: merged.grad_alpha,
        grad_phi: merged.grad_phi,
        grad_kx: merged.grad_kx,
        grad_ky: merged.grad_ky,
        grad_kz: merged.grad_kz,
    })
}

/// Input arguments for `diff_image_forward_vjp`.
pub struct DiffImageArgs<'a> {
    pub phantom: &'a ImagePhantom,
    pub tr_s: f64,
    pub te_s: f64,
    pub samples_per_tr: usize,
    pub alpha: &'a [f64],
    pub phi: &'a [f64],
    pub kx: &'a [f64],
    pub ky: &'a [f64],
}

fn collect_active_voxels(phantom: &ImagePhantom, tr_s: f64, te_s: f64) -> Vec<ActiveVoxel> {
    let [nx, ny, nz] = phantom.dims;
    let has_b0 = !phantom.b0_hz.is_empty();
    let has_b1 = !phantom.b1_rel.is_empty();
    let relax: Vec<(f64, f64)> =
        phantom.tissues.iter().map(|t| ((-tr_s / t.t1).exp(), (-te_s / t.t2).exp())).collect();
    let mut voxels = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v_idx = (iz * ny + iy) * nx + ix;
                let m0 = phantom.m0[v_idx];
                if m0 <= 0.0 {
                    continue;
                }
                let p = phantom.voxel_center_m(ix, iy, iz);
                let (e1_tr, e2_te) = relax[phantom.tissue_idx[v_idx]];
                voxels.push(ActiveVoxel {
                    x: p[0],
                    y: p[1],
                    m0,
                    b1: if has_b1 { phantom.b1_rel[v_idx] } else { 1.0 },
                    b0_hz: if has_b0 { phantom.b0_hz[v_idx] } else { 0.0 },
                    e1_tr,
                    e2_te,
                    voxel_idx: v_idx,
                });
            }
        }
    }
    voxels
}

/// End-to-end differentiable 2D spoiled-GRE k-space forward + exact reverse-mode VJP:
/// given upstream adjoint `bar_kspace[sample][coil] = dL / d(kspace)` (real/imag Wirtinger),
/// returns `(kspace, grad_alpha, grad_phi, grad_kx, grad_ky)`.
pub fn diff_image_forward_vjp(
    args: &DiffImageArgs<'_>,
    bar_kspace: &[Vec<[f64; 2]>],
) -> Result<DiffImageEval, Error> {
    let DiffImageArgs { phantom, tr_s, te_s, samples_per_tr, alpha, phi, kx, ky } = *args;
    phantom.validate()?;
    let n_tr = alpha.len();
    let n_samples = n_tr.saturating_mul(samples_per_tr);
    if n_tr == 0
        || samples_per_tr == 0
        || phi.len() != n_tr
        || kx.len() != n_samples
        || ky.len() != n_samples
        || bar_kspace.len() != n_samples
        || !tr_s.is_finite()
        || tr_s <= 0.0
        || !te_s.is_finite()
        || te_s < 0.0
        || !alpha.iter().all(|v| v.is_finite())
        || !phi.iter().all(|v| v.is_finite())
        || !kx.iter().all(|v| v.is_finite())
        || !ky.iter().all(|v| v.is_finite())
        || !bar_kspace.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid dimensions or timings in diff_image_forward_vjp"));
    }
    let coils = phantom.coil_maps.len().max(1);
    if bar_kspace.iter().any(|r| r.len() != coils) {
        return Err(Kind::Usage.error("bar_kspace coil count does not match phantom"));
    }
    let voxels = collect_active_voxels(phantom, tr_s, te_s);
    eval_with_voxels(args, &voxels, Some(bar_kspace), true)
}

fn eval_with_voxels(
    args: &DiffImageArgs<'_>,
    voxels: &[ActiveVoxel],
    bar_kspace: Option<&[Vec<[f64; 2]>]>,
    want_kspace: bool,
) -> Result<DiffImageEval, Error> {
    let DiffImageArgs { phantom, te_s, samples_per_tr, alpha, phi, kx, ky, .. } = *args;
    let n_tr = alpha.len();
    let n_samples = n_tr * samples_per_tr;
    let coils = phantom.coil_maps.len().max(1);
    let want_grad = bar_kspace.is_some();

    // Pre-flatten `bar_kspace` to a single contiguous slice `[n_samples * coils]` for L1 locality.
    let bar_flat: Vec<[f64; 2]> = if let Some(bk_all) = bar_kspace {
        let mut flat = Vec::with_capacity(n_samples * coils);
        for row in bk_all {
            flat.extend_from_slice(row);
        }
        flat
    } else {
        Vec::new()
    };

    // Per-thread accumulator for parallel voxel sweeps (zero inner-loop heap allocations).
    struct Acc {
        k_flat: Vec<[f64; 2]>,
        grad_alpha: Vec<f64>,
        grad_phi: Vec<f64>,
        grad_kx: Vec<f64>,
        grad_ky: Vec<f64>,
        mz_hist: Vec<f64>,
        sin_a: Vec<f64>,
        cos_a: Vec<f64>,
        bar_mz_tr: Vec<f64>,
        voxel_coils: Vec<[f64; 2]>,
    }
    let make_acc = || Acc {
        k_flat: if want_kspace { vec![[0.0_f64; 2]; n_samples * coils] } else { Vec::new() },
        grad_alpha: if want_grad { vec![0.0_f64; n_tr] } else { Vec::new() },
        grad_phi: if want_grad { vec![0.0_f64; n_tr] } else { Vec::new() },
        grad_kx: if want_grad { vec![0.0_f64; n_samples] } else { Vec::new() },
        grad_ky: if want_grad { vec![0.0_f64; n_samples] } else { Vec::new() },
        mz_hist: vec![0.0_f64; n_tr + 1],
        sin_a: vec![0.0_f64; n_tr],
        cos_a: vec![0.0_f64; n_tr],
        bar_mz_tr: vec![0.0_f64; n_tr],
        voxel_coils: vec![[0.0_f64; 2]; phantom.coil_maps.len()],
    };
    let process_chunk = |mut acc: Acc, chunk: &[ActiveVoxel]| -> Acc {
        for v in chunk {
            // Gather coil weights once per voxel so the inner `(tr, j, c)` loop stays in L1.
            for (dst, cmap) in acc.voxel_coils.iter_mut().zip(&phantom.coil_maps) {
                *dst = cmap[v.voxel_idx];
            }
            acc.mz_hist[0] = 1.0;
            for tr in 0..n_tr {
                let (s, c) = (v.b1 * alpha[tr]).sin_cos();
                acc.sin_a[tr] = s;
                acc.cos_a[tr] = c;
                acc.mz_hist[tr + 1] = acc.mz_hist[tr] * c * v.e1_tr + (1.0 - v.e1_tr);
            }

            let b0_phase_te = -TAU * v.b0_hz * te_s;
            for tr in 0..n_tr {
                let amp = v.m0 * acc.mz_hist[tr] * acc.sin_a[tr] * v.e2_te;
                let base_phase = phi[tr] + b0_phase_te;
                let sample_start = tr * samples_per_tr;
                let mut bar_amp = 0.0_f64;
                let mut bar_base_phase = 0.0_f64;

                for j in 0..samples_per_tr {
                    let s_idx = sample_start + j;
                    let ang = base_phase - TAU * (kx[s_idx] * v.x + ky[s_idx] * v.y);
                    let (si, co) = ang.sin_cos();
                    let row_off = s_idx * coils;
                    if want_kspace {
                        let m_re = amp * co;
                        let m_im = amp * si;
                        if acc.voxel_coils.is_empty() {
                            acc.k_flat[row_off][0] += m_re;
                            acc.k_flat[row_off][1] += m_im;
                        } else {
                            let k_row = &mut acc.k_flat[row_off..row_off + coils];
                            for (dst, &sc) in k_row.iter_mut().zip(&acc.voxel_coils) {
                                dst[0] += m_re * sc[0] - m_im * sc[1];
                                dst[1] += m_re * sc[1] + m_im * sc[0];
                            }
                        }
                    }
                    if want_grad {
                        let (bar_m_re, bar_m_im) = if acc.voxel_coils.is_empty() {
                            (bar_flat[row_off][0], bar_flat[row_off][1])
                        } else {
                            let mut re = 0.0;
                            let mut im = 0.0;
                            let bk_row = &bar_flat[row_off..row_off + coils];
                            for (&bk, &sc) in bk_row.iter().zip(&acc.voxel_coils) {
                                re += bk[0] * sc[0] + bk[1] * sc[1];
                                im += -bk[0] * sc[1] + bk[1] * sc[0];
                            }
                            (re, im)
                        };
                        bar_amp += bar_m_re * co + bar_m_im * si;
                        let bar_ang = amp * (-bar_m_re * si + bar_m_im * co);
                        bar_base_phase += bar_ang;
                        acc.grad_kx[s_idx] += -TAU * v.x * bar_ang;
                        acc.grad_ky[s_idx] += -TAU * v.y * bar_ang;
                    }
                }
                if want_grad {
                    acc.grad_phi[tr] += bar_base_phase;
                    acc.bar_mz_tr[tr] = bar_amp * v.m0 * acc.sin_a[tr] * v.e2_te;
                    acc.grad_alpha[tr] +=
                        bar_amp * v.m0 * acc.mz_hist[tr] * acc.cos_a[tr] * v.b1 * v.e2_te;
                }
            }

            if want_grad {
                let mut adj_mz = 0.0_f64;
                for tr in (0..n_tr).rev() {
                    acc.grad_alpha[tr] +=
                        -adj_mz * acc.mz_hist[tr] * acc.sin_a[tr] * v.b1 * v.e1_tr;
                    adj_mz = adj_mz * acc.cos_a[tr] * v.e1_tr + acc.bar_mz_tr[tr];
                }
            }
        }
        acc
    };

    let merged = if voxels.len() >= 128 && rayon::current_num_threads() > 1 {
        voxels.par_chunks(64).fold(make_acc, process_chunk).reduce(make_acc, |mut a, b| {
            for (x, y) in a.k_flat.iter_mut().zip(&b.k_flat) {
                x[0] += y[0];
                x[1] += y[1];
            }
            for (x, y) in a.grad_alpha.iter_mut().zip(&b.grad_alpha) {
                *x += *y;
            }
            for (x, y) in a.grad_phi.iter_mut().zip(&b.grad_phi) {
                *x += *y;
            }
            for (x, y) in a.grad_kx.iter_mut().zip(&b.grad_kx) {
                *x += *y;
            }
            for (x, y) in a.grad_ky.iter_mut().zip(&b.grad_ky) {
                *x += *y;
            }
            a
        })
    } else {
        process_chunk(make_acc(), voxels)
    };

    let kspace = if want_kspace {
        merged.k_flat.chunks_exact(coils).map(<[[f64; 2]]>::to_vec).collect()
    } else {
        Vec::new()
    };
    Ok(DiffImageEval {
        kspace,
        grad_alpha: merged.grad_alpha,
        grad_phi: merged.grad_phi,
        grad_kx: merged.grad_kx,
        grad_ky: merged.grad_ky,
    })
}

/// MRzero-style differentiable 2D imaging optimization problem:
/// jointly optimizes per-TR flip angles `alpha[0..n_tr]` and/or 2D k-space coordinates
/// `(kx, ky)` to match a target multi-coil k-space `target_kspace` with smooth flip-angle
/// regularisation.
pub struct DiffImageProblem {
    pub phantom: ImagePhantom,
    pub tr_s: f64,
    pub te_s: f64,
    pub n_tr: usize,
    pub samples_per_tr: usize,
    /// Fixed RF phases per TR (rad).
    pub phi: Vec<f64>,
    /// Fixed or initial `(kx, ky)` coordinates (length `n_tr * samples_per_tr`).
    pub base_kx: Vec<f64>,
    pub base_ky: Vec<f64>,
    /// Whether `(kx, ky)` are included in the optimization vector after `alpha[0..n_tr]`.
    pub optimize_trajectory: bool,
    pub target_kspace: Vec<Vec<[f64; 2]>>,
    pub max_flip_rad: f64,
    pub max_k_per_m: f64,
    pub flip_smooth_weight: f64,
}

impl Objective for DiffImageProblem {
    fn dim(&self) -> usize {
        if self.optimize_trajectory {
            self.n_tr + 2 * self.n_tr * self.samples_per_tr
        } else {
            self.n_tr
        }
    }

    fn check(&self) -> Result<(), Error> {
        self.phantom.validate()?;
        let n_samples = self.n_tr.saturating_mul(self.samples_per_tr);
        let coils = self.phantom.coil_maps.len().max(1);
        if n_samples == 0
            || self.phi.len() != self.n_tr
            || self.base_kx.len() != n_samples
            || self.base_ky.len() != n_samples
            || self.target_kspace.len() != n_samples
            || self.target_kspace.iter().any(|row| row.len() != coils)
        {
            return Err(Kind::Usage.error("DiffImageProblem: sizes do not fit together"));
        }
        let numbers = self.phi.iter().chain(&self.base_kx).chain(&self.base_ky);
        if !numbers.chain(self.target_kspace.iter().flatten().flatten()).all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("DiffImageProblem: phases, k and target must be finite"));
        }
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let not_negative = |v: f64| v.is_finite() && v >= 0.0;
        if !positive(self.tr_s)
            || !not_negative(self.te_s)
            || !positive(self.max_flip_rad)
            || !not_negative(self.max_k_per_m)
            || !not_negative(self.flip_smooth_weight)
        {
            return Err(Kind::Usage.error("DiffImageProblem: invalid times, limits or weight"));
        }
        Ok(())
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        let mut b = vec![(0.0, self.max_flip_rad); self.n_tr];
        if self.optimize_trajectory {
            b.extend(std::iter::repeat_n(
                (-self.max_k_per_m, self.max_k_per_m),
                2 * self.n_tr * self.samples_per_tr,
            ));
        }
        b
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        self.check()?;
        if x.len() != self.dim() || !x.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("DiffImageProblem: parameters must be finite and fit"));
        }
        let n_samples = self.n_tr * self.samples_per_tr;
        let alpha = &x[..self.n_tr];
        let (kx, ky): (&[f64], &[f64]) = if self.optimize_trajectory {
            (&x[self.n_tr..self.n_tr + n_samples], &x[self.n_tr + n_samples..])
        } else {
            (&self.base_kx, &self.base_ky)
        };
        let coils = self.phantom.coil_maps.len().max(1);
        let voxels = collect_active_voxels(&self.phantom, self.tr_s, self.te_s);
        let args = DiffImageArgs {
            phantom: &self.phantom,
            tr_s: self.tr_s,
            te_s: self.te_s,
            samples_per_tr: self.samples_per_tr,
            alpha,
            phi: &self.phi,
            kx,
            ky,
        };
        let fwd = eval_with_voxels(&args, &voxels, None, true)?;
        let inv_n = 1.0 / (n_samples * coils) as f64;
        let mut objective = 0.0_f64;
        let mut bar_k = vec![vec![[0.0_f64; 2]; coils]; n_samples];
        for s in 0..n_samples {
            for c in 0..coils {
                let dr = fwd.kspace[s][c][0] - self.target_kspace[s][c][0];
                let di = fwd.kspace[s][c][1] - self.target_kspace[s][c][1];
                objective += inv_n * (dr * dr + di * di);
                bar_k[s][c] = [2.0 * inv_n * dr, 2.0 * inv_n * di];
            }
        }
        let bwd = eval_with_voxels(&args, &voxels, Some(&bar_k), false)?;
        let mut grad = bwd.grad_alpha;
        if self.optimize_trajectory {
            grad.extend(bwd.grad_kx);
            grad.extend(bwd.grad_ky);
        }

        let mut penalty = 0.0_f64;
        if self.flip_smooth_weight > 0.0 && self.n_tr > 1 {
            for i in 0..(self.n_tr - 1) {
                let d = alpha[i + 1] - alpha[i];
                penalty += self.flip_smooth_weight * d * d;
                grad[i] -= 2.0 * self.flip_smooth_weight * d;
                grad[i + 1] += 2.0 * self.flip_smooth_weight * d;
            }
        }
        Ok(ObjectiveEval { loss: objective + penalty, objective, penalty, grad })
    }
}
