use super::{PartialFourierMethod, check_kspace_inputs};
use crate::{
    ImagePhantom,
    recon::{Fft3dPlan, ReconstructedImage, cartesian_slots_pub, combine_coils_pub},
};
use rayon::prelude::*;
use vlab_primitives::complex::{cconj, cmul};
use vlab_primitives::error::{Error, Kind};

/// Phase-constrained Partial Fourier reconstruction (`Homodyne` or iterative `POCS`) on
/// asymmetric Cartesian k-space (missing high-frequency `ky` or `kx` side with symmetric central
/// phase-reference band).
pub fn partial_fourier_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    method: PartialFourierMethod,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, 0.0)?;
    let Some((slots, shifts)) = cartesian_slots_pub(k_per_m, phantom.dims, phantom.fov_m) else {
        return Err(Kind::Refused.error("Partial Fourier requires Cartesian k-space"));
    };
    let [nx, ny, nz] = phantom.dims;
    let n = nx * ny * nz;
    let has_shift = shifts.iter().any(|&s| s.abs() > 1e-9);
    let apply_shift = |img: &mut [[f64; 2]], forward: bool| {
        if !has_shift {
            return;
        }
        let sign = if forward { -1.0 } else { 1.0 };
        for iz in 0..nz {
            let pz = shifts[2] * (iz as f64 - (nz / 2) as f64) / nz as f64;
            for iy in 0..ny {
                let py = shifts[1] * (iy as f64 - (ny / 2) as f64) / ny as f64;
                let row_off = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let px = shifts[0] * (ix as f64 - (nx / 2) as f64) / nx as f64;
                    let (s, c) = (sign * std::f64::consts::TAU * (px + py + pz)).sin_cos();
                    let v = img[row_off + ix];
                    img[row_off + ix] = [v[0] * c - v[1] * s, v[0] * s + v[1] * c];
                }
            }
        }
    };
    let mut kgrid = vec![vec![[0.0_f64; 2]; n]; coils];
    let mut mask = vec![false; n];
    let mut counts = vec![0usize; n];
    for (&s, row) in slots.iter().zip(kspace) {
        mask[s] = true;
        counts[s] += 1;
        for c in 0..coils {
            kgrid[c][s][0] += row[c][0];
            kgrid[c][s][1] += row[c][1];
        }
    }
    for i in 0..n {
        if counts[i] > 1 {
            let inv = 1.0 / counts[i] as f64;
            for cg in &mut kgrid {
                cg[i][0] *= inv;
                cg[i][1] *= inv;
            }
        }
    }
    // Symmetric low-frequency mask: keep k-points where BOTH `k` and `-k` are sampled!
    let sym_idx = |ix: usize, iy: usize, iz: usize| -> Option<usize> {
        let mir = |i: usize, len: usize| -> Option<usize> {
            let c = len / 2;
            let k = i as isize - c as isize;
            let m = c as isize - k;
            (m >= 0 && (m as usize) < len).then_some(m as usize)
        };
        Some((mir(iz, nz)? * ny + mir(iy, ny)?) * nx + mir(ix, nx)?)
    };
    let mut sym_mask = vec![false; n];
    let mut sym_count = 0usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = (iz * ny + iy) * nx + ix;
                if mask[idx] && sym_idx(ix, iy, iz).is_some_and(|m| mask[m]) {
                    sym_mask[idx] = true;
                    sym_count += 1;
                }
            }
        }
    }
    if sym_count == 0 {
        return Err(Kind::Refused.error("Partial Fourier found no symmetric central k-space band"));
    }

    // Compute symmetric-band extent per axis for genuine separable Hanning taper and Noll ramp.
    let (mut sym_min, mut sym_max) = ([usize::MAX; 3], [0usize; 3]);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                if sym_mask[(iz * ny + iy) * nx + ix] {
                    sym_min[0] = sym_min[0].min(ix);
                    sym_max[0] = sym_max[0].max(ix);
                    sym_min[1] = sym_min[1].min(iy);
                    sym_max[1] = sym_max[1].max(iy);
                    sym_min[2] = sym_min[2].min(iz);
                    sym_max[2] = sym_max[2].max(iz);
                }
            }
        }
    }
    let hann = |idx: usize, lo: usize, hi: usize| -> f64 {
        if idx < lo || idx > hi {
            return 0.0;
        }
        if hi <= lo {
            return 1.0;
        }
        let u = (idx - lo) as f64 / (hi - lo) as f64;
        0.5 * (1.0 - (std::f64::consts::TAU * u).cos())
    };
    let mut lp_win = vec![0.0_f64; n];
    for iz in 0..nz {
        let wz = if sym_min[2] < sym_max[2] && sym_max[2] + 1 - sym_min[2] < nz {
            hann(iz, sym_min[2], sym_max[2])
        } else {
            1.0
        };
        for iy in 0..ny {
            let wy = if sym_min[1] < sym_max[1] && sym_max[1] + 1 - sym_min[1] < ny {
                hann(iy, sym_min[1], sym_max[1])
            } else {
                1.0
            };
            for ix in 0..nx {
                let idx = (iz * ny + iy) * nx + ix;
                if sym_mask[idx] {
                    let wx = if sym_min[0] < sym_max[0] && sym_max[0] + 1 - sym_min[0] < nx {
                        hann(ix, sym_min[0], sym_max[0])
                    } else {
                        1.0
                    };
                    lp_win[idx] = (wx * wy * wz).max(1e-3);
                }
            }
        }
    }
    // Noll smooth Homodyne ramp across the asymmetric axis (linear transition 0 -> 2 over symmetric band,
    // preserving Hermitian sum w(k) + w(-k) == 2 everywhere!).
    let mut homodyne_w = vec![0.0_f64; n];
    let asym_axis = [0, 1, 2].into_iter().find(|&a| {
        let len = phantom.dims[a];
        len > 1 && sym_max[a] + 1 - sym_min[a] < len
    });
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = (iz * ny + iy) * nx + ix;
                if !mask[idx] {
                    continue;
                }
                if !sym_mask[idx] {
                    homodyne_w[idx] = 2.0;
                } else if let Some(ax) = asym_axis {
                    let lo = sym_min[ax];
                    let hi = sym_max[ax];
                    let pos = [ix, iy, iz][ax];
                    // Check which side beyond the symmetric band is measured.
                    let upper_measured = (hi + 1 < phantom.dims[ax]) && {
                        let mut p = [ix, iy, iz];
                        p[ax] = hi + 1;
                        mask[(p[2] * ny + p[1]) * nx + p[0]]
                    };
                    let span = (hi.saturating_sub(lo)).max(1) as f64;
                    let u = (pos - lo) as f64 / span;
                    homodyne_w[idx] = if upper_measured { 2.0 * u } else { 2.0 * (1.0 - u) };
                } else {
                    homodyne_w[idx] = 1.0;
                }
            }
        }
    }

    let plan_fwd = Fft3dPlan::new(phantom.dims, false);
    let plan_inv = Fft3dPlan::new(phantom.dims, true);
    let max_dim = nx.max(ny).max(nz);
    let recon_one_coil = |kgrid_c: &Vec<[f64; 2]>| -> Vec<[f64; 2]> {
        let mut tmp = Vec::with_capacity(max_dim);
        let mut col = Vec::with_capacity(max_dim);
        let mut scr = Vec::new();
        // Low-resolution phase estimate from symmetric band with separable Hanning taper.
        let mut lp = vec![[0.0_f64; 2]; n];
        for i in 0..n {
            if sym_mask[i] {
                let w = lp_win[i];
                lp[i] = [kgrid_c[i][0] * w, kgrid_c[i][1] * w];
            }
        }
        plan_inv.centred_run_serial(&mut lp, &mut tmp, &mut col, &mut scr);
        apply_shift(&mut lp, false);
        let phase_unit: Vec<[f64; 2]> = lp
            .iter()
            .map(|&v| {
                let m = v[0].hypot(v[1]);
                if m > 1e-18 { [v[0] / m, v[1] / m] } else { [1.0, 0.0] }
            })
            .collect();

        match method {
            PartialFourierMethod::None => {
                let mut g = kgrid_c.clone();
                plan_inv.centred_run_serial(&mut g, &mut tmp, &mut col, &mut scr);
                apply_shift(&mut g, false);
                g
            }
            PartialFourierMethod::Homodyne => {
                let mut g = vec![[0.0_f64; 2]; n];
                for i in 0..n {
                    let w = homodyne_w[i];
                    if w > 0.0 {
                        g[i] = [kgrid_c[i][0] * w, kgrid_c[i][1] * w];
                    }
                }
                plan_inv.centred_run_serial(&mut g, &mut tmp, &mut col, &mut scr);
                apply_shift(&mut g, false);
                for (v, &p) in g.iter_mut().zip(&phase_unit) {
                    let dem = cmul(*v, cconj(p));
                    let real_part = dem[0];
                    *v = [real_part * p[0], real_part * p[1]];
                }
                g
            }
            PartialFourierMethod::Pocs { iters } => {
                let mut cur_k = kgrid_c.clone();
                let mut cur_img = vec![[0.0_f64; 2]; n];
                for _ in 0..iters.max(1) {
                    cur_img.copy_from_slice(&cur_k);
                    plan_inv.centred_run_serial(&mut cur_img, &mut tmp, &mut col, &mut scr);
                    apply_shift(&mut cur_img, false);
                    for (v, &p) in cur_img.iter_mut().zip(&phase_unit) {
                        let dem = cmul(*v, cconj(p));
                        let mag = dem[0].max(0.0);
                        *v = [mag * p[0], mag * p[1]];
                    }
                    apply_shift(&mut cur_img, true);
                    cur_k.copy_from_slice(&cur_img);
                    plan_fwd.centred_run_serial(&mut cur_k, &mut tmp, &mut col, &mut scr);
                    for i in 0..n {
                        if mask[i] {
                            cur_k[i] = kgrid_c[i];
                        }
                    }
                }
                cur_img.copy_from_slice(&cur_k);
                plan_inv.centred_run_serial(&mut cur_img, &mut tmp, &mut col, &mut scr);
                apply_shift(&mut cur_img, false);
                cur_img
            }
        }
    };
    let coil_images: Vec<Vec<[f64; 2]>> = if coils >= 2 {
        kgrid[..coils].par_iter().map(recon_one_coil).collect()
    } else {
        kgrid[..coils].iter().map(recon_one_coil).collect()
    };
    let (magnitude, complex_image) = combine_coils_pub(&coil_images, phantom);
    let label = match method {
        PartialFourierMethod::None => "partial-fourier-zf".into(),
        PartialFourierMethod::Homodyne => "partial-fourier-homodyne".into(),
        PartialFourierMethod::Pocs { iters } => format!("partial-fourier-pocs-{iters}"),
    };
    Ok(ReconstructedImage {
        method: label,
        magnitude,
        complex_image,
        g_factor: None,
        residual: None,
        converged: None,
        warnings: Vec::new(),
    })
}
