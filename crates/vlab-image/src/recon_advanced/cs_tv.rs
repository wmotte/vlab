use super::{check_kspace_inputs, map_power};
use crate::{
    ImagePhantom,
    recon::{Fft3dPlan, ReconstructedImage, cartesian_slots_pub},
};
use vlab_primitives::complex::{cadd, cconj, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

struct TvScratch {
    px: Vec<[f64; 2]>,
    py: Vec<[f64; 2]>,
    pz: Vec<[f64; 2]>,
    div: Vec<[f64; 2]>,
}

/// Warm-started proximal anisotropic 3D Total Variation denoiser via Chambolle dual projection
/// (zero per-iteration allocations: reuses caller's dual & scratch buffers across FISTA steps).
fn tv_prox_complex_into(
    img: &[[f64; 2]],
    dims: [usize; 3],
    lambda: f64,
    iters: usize,
    scr: &mut TvScratch,
    out: &mut [[f64; 2]],
) {
    let TvScratch { px, py, pz, div } = scr;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if lambda <= 0.0 || n == 0 {
        out.copy_from_slice(img);
        return;
    }
    let inv_lam = 1.0 / lambda;
    let tau = 0.125_f64; // <= 1 / (4 * d) for 3D stability
    for _ in 0..iters.max(1) {
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = (iz * ny + iy) * nx + ix;
                    let mut d = [0.0_f64; 2];
                    if nx > 1 {
                        let a = if ix < nx - 1 { px[i] } else { [0.0; 2] };
                        let b = if ix > 0 { px[i - 1] } else { [0.0; 2] };
                        d[0] += a[0] - b[0];
                        d[1] += a[1] - b[1];
                    }
                    if ny > 1 {
                        let a = if iy < ny - 1 { py[i] } else { [0.0; 2] };
                        let b = if iy > 0 { py[i - nx] } else { [0.0; 2] };
                        d[0] += a[0] - b[0];
                        d[1] += a[1] - b[1];
                    }
                    if nz > 1 {
                        let a = if iz < nz - 1 { pz[i] } else { [0.0; 2] };
                        let b = if iz > 0 { pz[i - nx * ny] } else { [0.0; 2] };
                        d[0] += a[0] - b[0];
                        d[1] += a[1] - b[1];
                    }
                    div[i] = [d[0] - img[i][0] * inv_lam, d[1] - img[i][1] * inv_lam];
                }
            }
        }
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = (iz * ny + iy) * nx + ix;
                    let gx = if ix + 1 < nx { csub(div[i + 1], div[i]) } else { [0.0; 2] };
                    let gy = if iy + 1 < ny { csub(div[i + nx], div[i]) } else { [0.0; 2] };
                    let gz = if iz + 1 < nz { csub(div[i + nx * ny], div[i]) } else { [0.0; 2] };
                    let nx_v = [px[i][0] + tau * gx[0], px[i][1] + tau * gx[1]];
                    let ny_v = [py[i][0] + tau * gy[0], py[i][1] + tau * gy[1]];
                    let nz_v = [pz[i][0] + tau * gz[0], pz[i][1] + tau * gz[1]];
                    let norm = (cnorm2(nx_v) + cnorm2(ny_v) + cnorm2(nz_v)).sqrt();
                    let inv_d = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                    px[i] = [nx_v[0] * inv_d, nx_v[1] * inv_d];
                    py[i] = [ny_v[0] * inv_d, ny_v[1] * inv_d];
                    pz[i] = [nz_v[0] * inv_d, nz_v[1] * inv_d];
                }
            }
        }
    }
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = (iz * ny + iy) * nx + ix;
                let mut d = [0.0_f64; 2];
                if nx > 1 {
                    let a = if ix < nx - 1 { px[i] } else { [0.0; 2] };
                    let b = if ix > 0 { px[i - 1] } else { [0.0; 2] };
                    d[0] += a[0] - b[0];
                    d[1] += a[1] - b[1];
                }
                if ny > 1 {
                    let a = if iy < ny - 1 { py[i] } else { [0.0; 2] };
                    let b = if iy > 0 { py[i - nx] } else { [0.0; 2] };
                    d[0] += a[0] - b[0];
                    d[1] += a[1] - b[1];
                }
                if nz > 1 {
                    let a = if iz < nz - 1 { pz[i] } else { [0.0; 2] };
                    let b = if iz > 0 { pz[i - nx * ny] } else { [0.0; 2] };
                    d[0] += a[0] - b[0];
                    d[1] += a[1] - b[1];
                }
                out[i] = [img[i][0] - lambda * d[0], img[i][1] - lambda * d[1]];
            }
        }
    }
}

/// Compressed-sensing FISTA + Total Variation reconstruction (Lustig et al. 2007) for
/// undersampled Cartesian (single- or multi-coil) MRI:
/// solves `min_x 0.5 ||E x - y||_2^2 + tv_lambda * TV(x)`.
pub fn cs_tv_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    tv_lambda: f64,
    max_iter: usize,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, tv_lambda)?;
    let Some((slots, shifts)) = cartesian_slots_pub(k_per_m, phantom.dims, phantom.fov_m) else {
        return Err(Kind::Refused.error("cs_tv_reconstruct currently requires Cartesian k-space"));
    };
    let [nx, ny, nz] = phantom.dims;
    let has_shift = shifts.iter().any(|&s| s.abs() > 1e-9);
    let shift_ramp: Vec<[f64; 2]> = if has_shift {
        let mut r = Vec::with_capacity(nx * ny * nz);
        for iz in 0..nz {
            let pz = shifts[2] * (iz as f64 - (nz / 2) as f64) / nz as f64;
            for iy in 0..ny {
                let py = shifts[1] * (iy as f64 - (ny / 2) as f64) / ny as f64;
                for ix in 0..nx {
                    let px = shifts[0] * (ix as f64 - (nx / 2) as f64) / nx as f64;
                    let (s, c) = (std::f64::consts::TAU * (px + py + pz)).sin_cos();
                    r.push([c, s]);
                }
            }
        }
        r
    } else {
        Vec::new()
    };
    let n = phantom.voxel_count();
    let has_maps = phantom.coil_maps.len() == coils;
    if coils > 1 && !has_maps {
        return Err(Kind::Usage.error("multi-coil CS-TV requires coil_maps matching k-space coils"));
    }
    let uniform = vec![[1.0_f64, 0.0]; n];
    let cmap =
        |c: usize| -> &[[f64; 2]] { if has_maps { &phantom.coil_maps[c] } else { &uniform } };
    let inv_power = if has_maps { 1.0 / map_power(&phantom.coil_maps, n) } else { 1.0 };

    let mut mask = vec![false; n];
    let mut counts = vec![0usize; n];
    let mut y_grid = vec![vec![[0.0_f64; 2]; n]; coils];
    for (&s, row) in slots.iter().zip(kspace) {
        mask[s] = true;
        counts[s] += 1;
        for c in 0..coils {
            y_grid[c][s][0] += row[c][0];
            y_grid[c][s][1] += row[c][1];
        }
    }
    for i in 0..n {
        if counts[i] > 1 {
            let inv = 1.0 / counts[i] as f64;
            for cg in &mut y_grid {
                cg[i][0] *= inv;
                cg[i][1] *= inv;
            }
        }
    }
    let plan_fwd = Fft3dPlan::new(phantom.dims, false);
    let plan_inv = Fft3dPlan::new(phantom.dims, true);
    let scale_f = 1.0 / (n as f64).sqrt();
    let scale_a = (n as f64).sqrt();
    // Estimate Lipschitz constant L = max_i (sum_c |S_c(i)|^2 * inv_power).
    let lip = (0..n)
        .map(|i| (0..coils).map(|c| cnorm2(cmap(c)[i])).sum::<f64>() * inv_power)
        .fold(1.0_f64, f64::max);
    let step = 0.95 / lip;

    let mut x = vec![[0.0_f64; 2]; n];
    let mut x_next = vec![[0.0_f64; 2]; n];
    let mut y_fista = vec![[0.0_f64; 2]; n];
    let mut t_fista = 1.0_f64;
    let mut grad = vec![[0.0_f64; 2]; n];
    let mut buf = vec![[0.0_f64; 2]; n];
    let mut z = vec![[0.0_f64; 2]; n];
    let mut tv_scr = TvScratch {
        px: vec![[0.0_f64; 2]; n],
        py: vec![[0.0_f64; 2]; n],
        pz: vec![[0.0_f64; 2]; n],
        div: vec![[0.0_f64; 2]; n],
    };
    let mut rel_res = 0.0_f64;
    let y_norm2: f64 = y_grid.iter().flatten().map(|&v| cnorm2(v)).sum::<f64>().max(1e-30);

    for _ in 0..max_iter.max(1) {
        grad.fill([0.0, 0.0]);
        let mut res2 = 0.0_f64;
        for (c, y_grid_c) in y_grid.iter().enumerate().take(coils) {
            let sm = cmap(c);
            for i in 0..n {
                let sx = cmul(sm[i], y_fista[i]);
                let sx = if has_shift { cmul(sx, cconj(shift_ramp[i])) } else { sx };
                buf[i] = [sx[0] * scale_f, sx[1] * scale_f];
            }
            plan_fwd.centred_run(&mut buf);
            for i in 0..n {
                if mask[i] {
                    let r = csub(buf[i], [y_grid_c[i][0] * scale_f, y_grid_c[i][1] * scale_f]);
                    res2 += cnorm2(r) * (n as f64);
                    buf[i] = r;
                } else {
                    buf[i] = [0.0, 0.0];
                }
            }
            plan_inv.centred_run(&mut buf);
            for i in 0..n {
                let adj = if has_shift { cmul(buf[i], shift_ramp[i]) } else { buf[i] };
                let v = [adj[0] * scale_a * inv_power, adj[1] * scale_a * inv_power];
                grad[i] = cadd(grad[i], cmul(cconj(sm[i]), v));
            }
        }
        rel_res = (res2 / y_norm2).sqrt();
        for i in 0..n {
            z[i] = [y_fista[i][0] - step * grad[i][0], y_fista[i][1] - step * grad[i][1]];
        }
        // Warm-started Chambolle duals converge in fewer inner iterations with zero allocations.
        tv_prox_complex_into(&z, phantom.dims, tv_lambda * step, 8, &mut tv_scr, &mut x_next);
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_fista * t_fista).sqrt());
        let beta = (t_fista - 1.0) / t_next;
        for i in 0..n {
            y_fista[i] = [
                x_next[i][0] + beta * (x_next[i][0] - x[i][0]),
                x_next[i][1] + beta * (x_next[i][1] - x[i][1]),
            ];
        }
        std::mem::swap(&mut x, &mut x_next);
        t_fista = t_next;
    }
    let magnitude: Vec<f64> = x.iter().map(|v| v[0].hypot(v[1])).collect();
    Ok(ReconstructedImage {
        method: "cs-tv-fista".into(),
        magnitude,
        complex_image: x,
        g_factor: None,
        residual: Some(rel_res),
        converged: Some(rel_res < 0.05),
        warnings: Vec::new(),
    })
}
