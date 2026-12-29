use super::check_kspace_inputs;
use crate::{
    ImagePhantom,
    recon::{ReconstructedImage, cartesian_slots_pub, combine_coils_pub},
};
use std::f64::consts::TAU;
use vlab_primitives::complex::{cadd, cconj, cmul, cnorm2, csub, solve_complex_multi};
use vlab_primitives::error::{Error, Kind};

/// Autocalibrating 2D/3D **GRAPPA** reconstruction (Griswold 2002):
/// learns multi-coil k-space interpolation weights from a contiguous ACS block around `ky = 0`
/// and synthesizes missing `R`-fold skipped phase-encode lines before inverse FFT.
pub fn grappa_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    reg_lambda: f64,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, reg_lambda)?;
    if coils < 2 {
        return Err(Kind::Usage.error("GRAPPA requires >= 2 receive coils"));
    }
    let Some((slots, shifts)) = cartesian_slots_pub(k_per_m, phantom.dims, phantom.fov_m) else {
        return Err(Kind::Refused.error("GRAPPA requires Cartesian k-space samples"));
    };
    let [nx, ny, nz] = phantom.dims;
    let n = nx * ny * nz;
    let mut kgrid = vec![vec![[0.0_f64; 2]; n]; coils];
    let mut counts = vec![0usize; n];
    for (&s, row) in slots.iter().zip(kspace) {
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

    // Check whether all kx readouts are complete per (ky, kz) line.
    let mut line_sampled = vec![false; ny * nz];
    for iz in 0..nz {
        for iy in 0..ny {
            let base = (iz * ny + iy) * nx;
            let s0 = counts[base] > 0;
            if (1..nx).any(|ix| (counts[base + ix] > 0) != s0) {
                return Err(Kind::Refused
                    .error("GRAPPA needs complete readouts along kx; use --recon cg-sense"));
            }
            line_sampled[iz * ny + iy] = s0;
        }
    }
    let y_sampled: Vec<bool> = (0..ny).map(|iy| line_sampled[iy]).collect();
    let uniform_kz =
        (1..nz).all(|iz| (0..ny).all(|iy| line_sampled[iz * ny + iy] == y_sampled[iy]));
    if !uniform_kz {
        // Attempt 2D-GRAPPA / CAIPIRINHA-GRAPPA when a central 2D contiguous ACS rectangle exists.
        return grappa_2d_reconstruct(
            phantom,
            &mut kgrid,
            &line_sampled,
            shifts,
            coils,
            reg_lambda,
        );
    }
    // Find largest contiguous ACS band of sampled `ky` lines.
    let (mut acs_lo, mut acs_hi) = (0usize, 0usize);
    let mut cur_lo = 0usize;
    let mut in_run = false;
    for (y, &s) in y_sampled.iter().enumerate() {
        if s && !in_run {
            cur_lo = y;
            in_run = true;
        } else if !s && in_run {
            if y - cur_lo > acs_hi - acs_lo {
                acs_lo = cur_lo;
                acs_hi = y;
            }
            in_run = false;
        }
    }
    if in_run && ny - cur_lo > acs_hi - acs_lo {
        acs_lo = cur_lo;
        acs_hi = ny;
    }

    // Detect outer acceleration factor `R` from gaps between sampled lines outside ACS.
    let mut r_acc = if y_sampled.contains(&false) { 2usize } else { 1 };
    let sampled_ys: Vec<usize> = (0..ny).filter(|&y| y_sampled[y]).collect();
    for w in sampled_ys.windows(2) {
        let gap = w[1] - w[0];
        if gap > r_acc {
            r_acc = gap;
        }
    }

    let mut acs_err2 = 0.0_f64;
    let mut acs_ref2 = 0.0_f64;
    let mut underdetermined: Option<(usize, usize)> = None;
    if r_acc >= 2 {
        if acs_hi - acs_lo < r_acc + 2 {
            return Err(Kind::Refused.error(format!(
                "GRAPPA R={r_acc} needs at least {} contiguous ACS lines (found {})",
                r_acc + 2,
                acs_hi - acs_lo
            )));
        }
        // Kernel: kx in {-1, 0, +1} on the nearest sampled line above and below the missing one. A
        // line beyond the last sampled one has a source on one side only, with its own weights.
        // Accumulate normal equations online using one reused `a_row` buffer (zero per-patch heap allocs).
        let kx_offsets: [isize; 3] = [-1, 0, 1];
        let mut kernels: std::collections::BTreeMap<[Option<usize>; 2], Vec<usize>> =
            std::collections::BTreeMap::new();
        for y in (0..ny).filter(|&y| !y_sampled[y]) {
            let above = (1..=y).find(|&d| y_sampled[y - d]);
            let below = (1..ny - y).find(|&d| y_sampled[y + d]);
            kernels.entry([above, below]).or_default().push(y);
        }
        let mut a_row = Vec::with_capacity(6 * coils);
        for (&[above, below], targets) in &kernels {
            let sides = usize::from(above.is_some()) + usize::from(below.is_some());
            let n_src = coils * sides * kx_offsets.len();
            let sources = |y: usize| above.map(|d| y - d).into_iter().chain(below.map(|d| y + d));
            let trained = acs_lo + above.unwrap_or(0)..acs_hi - below.unwrap_or(0).min(acs_hi);
            if trained.is_empty() || nx < 3 {
                return Err(Kind::Refused.error(format!(
                    "GRAPPA cannot learn weights for ky line {} from {} ACS lines of {nx} samples",
                    targets[0],
                    acs_hi - acs_lo
                )));
            }
            let n_eq = trained.len().saturating_mul(nx.saturating_sub(2));
            if n_eq < n_src {
                underdetermined.get_or_insert((n_eq, n_src));
            }
            let mut ata = vec![[0.0_f64; 2]; n_src * n_src];
            let mut atb = vec![[0.0_f64; 2]; n_src * coils];
            for iz in 0..nz {
                ata.fill([0.0, 0.0]);
                atb.fill([0.0, 0.0]);
                let mut diag_scale = 0.0_f64;
                for y in trained.clone() {
                    for x in 1..nx - 1 {
                        a_row.clear();
                        for sy in sources(y) {
                            for &dx in &kx_offsets {
                                let sx = (x as isize + dx) as usize;
                                let idx = (iz * ny + sy) * nx + sx;
                                a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                            }
                        }
                        let tidx = (iz * ny + y) * nx + x;
                        for i in 0..n_src {
                            let ac = cconj(a_row[i]);
                            diag_scale += cnorm2(a_row[i]);
                            let row_off = i * n_src;
                            for j in i..n_src {
                                ata[row_off + j] = cadd(ata[row_off + j], cmul(ac, a_row[j]));
                            }
                            let b_off = i * coils;
                            for (c, cg) in kgrid.iter().enumerate() {
                                atb[b_off + c] = cadd(atb[b_off + c], cmul(ac, cg[tidx]));
                            }
                        }
                    }
                }
                // Mirror Hermitian upper triangle into lower triangle (halves A^H A MACs).
                for i in 0..n_src {
                    for j in 0..i {
                        ata[i * n_src + j] = cconj(ata[j * n_src + i]);
                    }
                }
                // A partition without signal stays zero.
                if diag_scale == 0.0 {
                    continue;
                }
                let reg = reg_lambda.max(1e-6) * diag_scale / n_src as f64;
                for i in 0..n_src {
                    ata[i * n_src + i][0] += reg;
                }
                let weights = solve_complex_multi(&ata, &atb, n_src, coils)?;
                // Check ACS self-consistency residual ||A_acs W - B_acs||_F / ||B_acs||_F.
                for y in trained.clone() {
                    for x in 1..nx - 1 {
                        a_row.clear();
                        for sy in sources(y) {
                            for &dx in &kx_offsets {
                                let sx = (x as isize + dx) as usize;
                                let idx = (iz * ny + sy) * nx + sx;
                                a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                            }
                        }
                        let tidx = (iz * ny + y) * nx + x;
                        for (c, cg) in kgrid.iter().enumerate() {
                            let mut pred = [0.0_f64; 2];
                            for (i, &sv) in a_row.iter().enumerate() {
                                pred = cadd(pred, cmul(sv, weights[i * coils + c]));
                            }
                            acs_err2 += cnorm2(csub(pred, cg[tidx]));
                            acs_ref2 += cnorm2(cg[tidx]);
                        }
                    }
                }
                for &y in targets {
                    for x in 0..nx {
                        a_row.clear();
                        for sy in sources(y) {
                            for &dx in &kx_offsets {
                                let sx = (x as isize + dx).rem_euclid(nx as isize) as usize;
                                let idx = (iz * ny + sy) * nx + sx;
                                a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                            }
                        }
                        let tidx = (iz * ny + y) * nx + x;
                        for (c, cg) in kgrid.iter_mut().enumerate() {
                            let mut val = [0.0_f64; 2];
                            for (i, &sv) in a_row.iter().enumerate() {
                                val = cadd(val, cmul(sv, weights[i * coils + c]));
                            }
                            cg[tidx] = val;
                        }
                    }
                }
            }
        }
    }

    let has_shift = shifts.iter().any(|&s| s.abs() > 1e-12);
    let plan_inv = crate::recon::Fft3dPlan::new(phantom.dims, true);
    let max_dim = nx.max(ny).max(nz);
    let finish_grid = |grid: &mut Vec<[f64; 2]>,
                       tmp: &mut Vec<[f64; 2]>,
                       col: &mut Vec<[f64; 2]>,
                       scr: &mut Vec<[f64; 2]>| {
        plan_inv.centred_run_serial(grid, tmp, col, scr);
        if has_shift {
            for iz in 0..nz {
                let pz = if nz > 1 {
                    shifts[2] * (iz as f64 - (nz / 2) as f64) / nz as f64
                } else {
                    0.0
                };
                for iy in 0..ny {
                    let py = if ny > 1 {
                        shifts[1] * (iy as f64 - (ny / 2) as f64) / ny as f64
                    } else {
                        0.0
                    };
                    for ix in 0..nx {
                        let px = if nx > 1 {
                            shifts[0] * (ix as f64 - (nx / 2) as f64) / nx as f64
                        } else {
                            0.0
                        };
                        let (si, co) = (TAU * (px + py + pz)).sin_cos();
                        let idx = (iz * ny + iy) * nx + ix;
                        grid[idx] = cmul(grid[idx], [co, si]);
                    }
                }
            }
        }
    };
    if coils >= 2 {
        use rayon::prelude::*;
        kgrid.par_iter_mut().for_each_init(
            || (Vec::with_capacity(max_dim), Vec::with_capacity(max_dim), Vec::new()),
            |(tmp, col, scr), grid| finish_grid(grid, tmp, col, scr),
        );
    } else if let Some(grid) = kgrid.first_mut() {
        let (mut tmp, mut col, mut scr) =
            (Vec::with_capacity(max_dim), Vec::with_capacity(max_dim), Vec::new());
        finish_grid(grid, &mut tmp, &mut col, &mut scr);
    }
    let (magnitude, complex_image) = combine_coils_pub(&kgrid, phantom);
    let acs_residual =
        (r_acc >= 2).then(|| if acs_ref2 > 0.0 { (acs_err2 / acs_ref2).sqrt() } else { 0.0 });
    let mut warnings = Vec::new();
    if let Some((n_eq, n_src)) = underdetermined {
        warnings.push(format!(
            "GRAPPA calibration is underdetermined ({n_eq} ACS patches for {n_src} kernel weights); add more ACS lines"
        ));
    }
    if let Some(res) = acs_residual
        && res > 0.1
    {
        warnings.push(format!(
            "GRAPPA ACS calibration relative residual is {res:.2e} (> 0.1); kernel fit is poor"
        ));
    }
    Ok(ReconstructedImage {
        method: format!("grappa-r{r_acc}"),
        magnitude,
        complex_image,
        g_factor: None,
        residual: acs_residual,
        converged: None,
        warnings,
    })
}

/// 2D-GRAPPA / CAIPIRINHA-GRAPPA reconstruction on a 3D Cartesian grid with a contiguous 2D
/// `(ky, kz)` auto-calibration signal (ACS) rectangle around the k-space centre.
fn grappa_2d_reconstruct(
    phantom: &ImagePhantom,
    kgrid: &mut [Vec<[f64; 2]>],
    line_sampled: &[bool],
    shifts: [f64; 3],
    coils: usize,
    reg_lambda: f64,
) -> Result<ReconstructedImage, Error> {
    let [nx, ny, nz] = phantom.dims;
    if nz < 4 || ny < 4 || nx < 3 {
        return Err(Kind::Refused.error(
            "GRAPPA needs complete readouts and the same ky lines in every kz partition; use --recon cg-sense",
        ));
    }
    // Find largest contiguous 2D ACS rectangle containing `(ny/2, nz/2)` (or largest all-true box).
    let (cy, cz) = (ny / 2, nz / 2);
    if !line_sampled[cz * ny + cy] {
        return Err(Kind::Refused.error(
            "2D-GRAPPA requires a contiguous 2D ACS block around k-space centre; use --recon cg-sense",
        ));
    }
    let mut y_lo = cy;
    let mut y_hi = cy + 1;
    let mut z_lo = cz;
    let mut z_hi = cz + 1;
    // Grow maximal 2D rectangle around `(cy, cz)` by alternating y and z expansion.
    loop {
        let mut grew = false;
        if y_lo > 0 && (z_lo..z_hi).all(|z| line_sampled[z * ny + (y_lo - 1)]) {
            y_lo -= 1;
            grew = true;
        }
        if y_hi < ny && (z_lo..z_hi).all(|z| line_sampled[z * ny + y_hi]) {
            y_hi += 1;
            grew = true;
        }
        if z_lo > 0 && (y_lo..y_hi).all(|y| line_sampled[(z_lo - 1) * ny + y]) {
            z_lo -= 1;
            grew = true;
        }
        if z_hi < nz && (y_lo..y_hi).all(|y| line_sampled[z_hi * ny + y]) {
            z_hi += 1;
            grew = true;
        }
        if !grew {
            break;
        }
    }
    if y_hi - y_lo < 4 || z_hi - z_lo < 4 {
        return Err(Kind::Refused.error(format!(
            "2D-GRAPPA needs at least a 4x4 contiguous 2D ACS block (found {}x{}); use --recon cg-sense",
            y_hi - y_lo,
            z_hi - z_lo
        )));
    }

    // Group unsampled `(y, z)` targets by their closest sampled neighbours (preferring `[-1..=1]^2`,
    // expanding to `[-2..=2]^2` only when needed and when the ACS span fits the stencil).
    let acs_ny = (y_hi - y_lo) as isize;
    let acs_nz = (z_hi - z_lo) as isize;
    type Grappa2DKernelMap = std::collections::BTreeMap<Vec<(isize, isize)>, Vec<(usize, usize)>>;
    let mut kernels: Grappa2DKernelMap = std::collections::BTreeMap::new();
    for z in 0..nz {
        for y in 0..ny {
            if line_sampled[z * ny + y] {
                continue;
            }
            let mut neigh = Vec::new();
            for radius in [1isize, 2isize] {
                neigh.clear();
                for dz in -radius..=radius {
                    let sz = z as isize + dz;
                    if sz < 0 || sz >= nz as isize || dz.abs() >= acs_nz {
                        continue;
                    }
                    for dy in -radius..=radius {
                        let sy = y as isize + dy;
                        if sy < 0 || sy >= ny as isize || dy.abs() >= acs_ny {
                            continue;
                        }
                        if line_sampled[sz as usize * ny + sy as usize] && (dy != 0 || dz != 0) {
                            neigh.push((dy, dz));
                        }
                    }
                }
                if !neigh.is_empty() {
                    break;
                }
            }
            // Keep up to 4 closest neighbours whose bounding box fits inside the 2D ACS block.
            neigh.sort_by_key(|&(dy, dz)| (dy * dy + dz * dz, dy, dz));
            let mut kept = Vec::with_capacity(4);
            for (dy, dz) in neigh {
                let mut cand = kept.clone();
                cand.push((dy, dz));
                let span_y = cand.iter().map(|&(a, _)| a).max().unwrap_or(0).max(0)
                    - cand.iter().map(|&(a, _)| a).min().unwrap_or(0).min(0);
                let span_z = cand.iter().map(|&(_, b)| b).max().unwrap_or(0).max(0)
                    - cand.iter().map(|&(_, b)| b).min().unwrap_or(0).min(0);
                if span_y < acs_ny && span_z < acs_nz {
                    kept.push((dy, dz));
                    if kept.len() == 4 {
                        break;
                    }
                }
            }
            if kept.is_empty() {
                return Err(Kind::Refused.error(
                    "2D-GRAPPA found unsampled (ky, kz) line without nearby sampled neighbours",
                ));
            }
            kernels.entry(kept).or_default().push((y, z));
        }
    }

    let kx_offsets: [isize; 3] = [-1, 0, 1];
    let mut a_row = Vec::new();
    let mut acs_err2 = 0.0_f64;
    let mut acs_ref2 = 0.0_f64;
    let mut synthesized = kgrid.to_vec();

    for (neigh, targets) in &kernels {
        let min_dy = neigh.iter().map(|&(dy, _)| dy).min().unwrap_or(0);
        let max_dy = neigh.iter().map(|&(dy, _)| dy).max().unwrap_or(0);
        let min_dz = neigh.iter().map(|&(_, dz)| dz).min().unwrap_or(0);
        let max_dz = neigh.iter().map(|&(_, dz)| dz).max().unwrap_or(0);
        let ty_lo = (y_lo as isize - min_dy.min(0)) as usize;
        let ty_hi = (y_hi as isize - max_dy.max(0)).max(0) as usize;
        let tz_lo = (z_lo as isize - min_dz.min(0)) as usize;
        let tz_hi = (z_hi as isize - max_dz.max(0)).max(0) as usize;
        if ty_lo >= ty_hi || tz_lo >= tz_hi {
            return Err(Kind::Refused
                .error("2D-GRAPPA ACS block is too small for the 2D neighbourhood stencil"));
        }
        let n_src = coils * neigh.len() * kx_offsets.len();
        let mut ata = vec![[0.0_f64; 2]; n_src * n_src];
        let mut atb = vec![[0.0_f64; 2]; n_src * coils];
        let mut diag_scale = 0.0_f64;
        for z in tz_lo..tz_hi {
            for y in ty_lo..ty_hi {
                for x in 1..nx - 1 {
                    a_row.clear();
                    for &(dy, dz) in neigh {
                        let sy = (y as isize + dy) as usize;
                        let sz = (z as isize + dz) as usize;
                        for &dx in &kx_offsets {
                            let sx = (x as isize + dx) as usize;
                            let idx = (sz * ny + sy) * nx + sx;
                            a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                        }
                    }
                    let tidx = (z * ny + y) * nx + x;
                    for i in 0..n_src {
                        let ac = cconj(a_row[i]);
                        diag_scale += cnorm2(a_row[i]);
                        let row_off = i * n_src;
                        for j in 0..n_src {
                            ata[row_off + j] = cadd(ata[row_off + j], cmul(ac, a_row[j]));
                        }
                        let b_off = i * coils;
                        for (c, cg) in kgrid.iter().enumerate() {
                            atb[b_off + c] = cadd(atb[b_off + c], cmul(ac, cg[tidx]));
                        }
                    }
                }
            }
        }
        if diag_scale == 0.0 {
            continue;
        }
        let reg = reg_lambda.max(1e-6) * diag_scale / n_src as f64;
        for i in 0..n_src {
            ata[i * n_src + i][0] += reg;
        }
        let weights = solve_complex_multi(&ata, &atb, n_src, coils)?;
        for z in tz_lo..tz_hi {
            for y in ty_lo..ty_hi {
                for x in 1..nx - 1 {
                    a_row.clear();
                    for &(dy, dz) in neigh {
                        let sy = (y as isize + dy) as usize;
                        let sz = (z as isize + dz) as usize;
                        for &dx in &kx_offsets {
                            let sx = (x as isize + dx) as usize;
                            let idx = (sz * ny + sy) * nx + sx;
                            a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                        }
                    }
                    let tidx = (z * ny + y) * nx + x;
                    for (c, cg) in kgrid.iter().enumerate() {
                        let mut pred = [0.0_f64; 2];
                        for (i, &sv) in a_row.iter().enumerate() {
                            pred = cadd(pred, cmul(sv, weights[i * coils + c]));
                        }
                        acs_err2 += cnorm2(csub(pred, cg[tidx]));
                        acs_ref2 += cnorm2(cg[tidx]);
                    }
                }
            }
        }
        for &(y, z) in targets {
            for x in 0..nx {
                a_row.clear();
                for &(dy, dz) in neigh {
                    let sy = (y as isize + dy) as usize;
                    let sz = (z as isize + dz) as usize;
                    for &dx in &kx_offsets {
                        let sx = (x as isize + dx).rem_euclid(nx as isize) as usize;
                        let idx = (sz * ny + sy) * nx + sx;
                        a_row.extend(kgrid.iter().map(|cg| cg[idx]));
                    }
                }
                let tidx = (z * ny + y) * nx + x;
                for (c, cg) in synthesized.iter_mut().enumerate() {
                    let mut val = [0.0_f64; 2];
                    for (i, &sv) in a_row.iter().enumerate() {
                        val = cadd(val, cmul(sv, weights[i * coils + c]));
                    }
                    cg[tidx] = val;
                }
            }
        }
    }

    let has_shift = shifts.iter().any(|&s| s.abs() > 1e-12);
    let plan_inv = crate::recon::Fft3dPlan::new(phantom.dims, true);
    let max_dim = nx.max(ny).max(nz);
    use rayon::prelude::*;
    synthesized.par_iter_mut().for_each_init(
        || (Vec::with_capacity(max_dim), Vec::with_capacity(max_dim), Vec::new()),
        |(tmp, col, scr), grid| {
            plan_inv.centred_run_serial(grid, tmp, col, scr);
            if has_shift {
                for iz in 0..nz {
                    let pz = shifts[2] * (iz as f64 - (nz / 2) as f64) / nz as f64;
                    for iy in 0..ny {
                        let py = shifts[1] * (iy as f64 - (ny / 2) as f64) / ny as f64;
                        for ix in 0..nx {
                            let px = shifts[0] * (ix as f64 - (nx / 2) as f64) / nx as f64;
                            let (si, co) = (TAU * (px + py + pz)).sin_cos();
                            let idx = (iz * ny + iy) * nx + ix;
                            grid[idx] = cmul(grid[idx], [co, si]);
                        }
                    }
                }
            }
        },
    );
    let (magnitude, complex_image) = combine_coils_pub(&synthesized, phantom);
    let acs_residual = if acs_ref2 > 0.0 { Some((acs_err2 / acs_ref2).sqrt()) } else { Some(0.0) };
    Ok(ReconstructedImage {
        method: "grappa-2d".into(),
        magnitude,
        complex_image,
        g_factor: None,
        residual: acs_residual,
        converged: None,
        warnings: Vec::new(),
    })
}
