use super::{NufftPlan, NufftScratch, check_kspace_inputs, map_power};
use crate::{
    ImagePhantom,
    recon::{Fft3dPlan, ReconstructedImage, cartesian_slots_pub},
};
use rayon::prelude::*;
use std::f64::consts::TAU;
use vlab_primitives::complex::{cadd, cconj, cmul, cnorm2, csub, invert_complex_into};
use vlab_primitives::error::{Error, Kind};

/// Regular undersampling along one phase-encoding axis: every `R`-th line from `offset`.
fn regular_steps(seen: &[bool]) -> Option<(usize, usize)> {
    let n = seen.len();
    let lines: Vec<usize> = (0..n).filter(|&i| seen[i]).collect();
    if n == 1 || lines.len() == n {
        return Some((1, 0));
    }
    let r = lines.get(1)? - lines[0];
    let regular =
        n.is_multiple_of(r) && lines.len() == n / r && lines.windows(2).all(|w| w[1] - w[0] == r);
    regular.then_some((r, lines[0]))
}

/// Detected 2D regular / CAIPIRINHA phase-encode lattice:
/// `z = z_offset + m_z * r_z`, `y = (y_offset + m_y * r_y + m_z * delta) % ny`.
#[derive(Clone, Copy, Debug)]
struct PeLattice {
    r_y: usize,
    y_offset: usize,
    r_z: usize,
    z_offset: usize,
    /// CAIPIRINHA shift in `ky` per `r_z` step (`0` for standard Cartesian SENSE).
    delta: usize,
}

/// Detect standard 2D `R_y x R_z` OR CAIPIRINHA `(R_y, R_z, delta)` regular phase-encode
/// undersampling with complete readouts along `x`.
fn detect_pe_acceleration(slots: &[usize], dims: [usize; 3]) -> Option<PeLattice> {
    let [nx, ny, nz] = dims;
    let mut sampled = vec![false; nx * ny * nz];
    for &s in slots {
        sampled[s] = true;
    }
    // Every (y, z) line must be either completely sampled along x or completely unsampled.
    let mut line_mask = vec![false; ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            let base = (z * ny + y) * nx;
            let first = sampled[base];
            if (1..nx).any(|x| sampled[base + x] != first) {
                return None;
            }
            line_mask[z * ny + y] = first;
        }
    }
    let z_seen: Vec<bool> = (0..nz).map(|z| (0..ny).any(|y| line_mask[z * ny + y])).collect();
    let (r_z, z_offset) = regular_steps(&z_seen)?;
    let first_y_row: Vec<bool> = (0..ny).map(|y| line_mask[z_offset * ny + y]).collect();
    let (r_y, y_offset) = regular_steps(&first_y_row)?;
    let r_acc = r_y * r_z;
    if r_acc <= 1 {
        return None;
    }
    // Determine CAIPIRINHA shift `delta in 0..r_y` from the second sampled z partition (if any).
    let mut delta = 0usize;
    if z_offset + r_z < nz {
        let next_z = z_offset + r_z;
        let next_y_row: Vec<bool> = (0..ny).map(|y| line_mask[next_z * ny + y]).collect();
        let (r_y2, y_off2) = regular_steps(&next_y_row)?;
        if r_y2 != r_y {
            return None;
        }
        delta = (y_off2 + r_y - y_offset % r_y) % r_y;
    }
    // Verify the exact lattice across all partitions and check divisibility for integer alias shifts.
    if delta > 0 {
        let mut g = delta;
        let mut b = r_y;
        while b != 0 {
            let t = g % b;
            g = b;
            b = t;
        }
        let needed_div = (r_y / g) * r_z;
        if !nz.is_multiple_of(needed_div) {
            return None;
        }
    }
    for mz in 0..(nz / r_z) {
        let z = z_offset + mz * r_z;
        let expected_y0 = (y_offset + mz * delta) % r_y;
        for y in 0..ny {
            let want = y % r_y == expected_y0;
            if line_mask[z * ny + y] != want {
                return None;
            }
        }
    }
    let covered = sampled.iter().filter(|&&v| v).count();
    (covered == nx * ny * nz / r_acc).then_some(PeLattice { r_y, y_offset, r_z, z_offset, delta })
}

/// `sum` of the samples of coil `c` on the grid, averaged where a point was sampled more than once.
fn coil_grid(
    slots: &[usize],
    counts: &[usize],
    kspace: &[Vec<[f64; 2]>],
    c: usize,
    grid: &mut [[f64; 2]],
) {
    for (&s, row) in slots.iter().zip(kspace) {
        grid[s][0] += row[c][0];
        grid[s][1] += row[c][1];
    }
    for (g, &cnt) in grid.iter_mut().zip(counts) {
        if cnt > 1 {
            let inv = 1.0 / cnt as f64;
            g[0] *= inv;
            g[1] *= inv;
        }
    }
}

fn samples_per_slot(slots: &[usize], n: usize) -> Vec<usize> {
    let mut counts = vec![0usize; n];
    for &s in slots {
        counts[s] += 1;
    }
    counts
}

/// Work space of the serial transforms of one thread.
type FftScratch = (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>);

/// The image of every coil from the zero-filled samples, with the shift of the grid taken out.
fn zero_filled_images(
    dims: [usize; 3],
    (slots, shifts): (&[usize], [f64; 3]),
    kspace: &[Vec<[f64; 2]>],
    coils: usize,
) -> Vec<Vec<[f64; 2]>> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let has_shift = shifts.iter().any(|&s| s.abs() > 1e-12);
    let counts = samples_per_slot(slots, n);
    let axis_phases = |len: usize, shift: f64| -> Vec<[f64; 2]> {
        (0..len)
            .map(|i| {
                if len > 1 {
                    let (si, co) =
                        (TAU * shift * (i as f64 - (len / 2) as f64) / len as f64).sin_cos();
                    [co, si]
                } else {
                    [1.0, 0.0]
                }
            })
            .collect()
    };
    let [ph_x, ph_y, ph_z] =
        [0, 1, 2].map(|a| if has_shift { axis_phases(dims[a], shifts[a]) } else { Vec::new() });
    let apply_shift = |grid: &mut [[f64; 2]]| {
        for iz in 0..nz {
            let pz = ph_z[iz];
            for iy in 0..ny {
                let pzy = cmul(pz, ph_y[iy]);
                let row = &mut grid[(iz * ny + iy) * nx..(iz * ny + iy + 1) * nx];
                for (g, &px) in row.iter_mut().zip(&ph_x) {
                    *g = cmul(*g, cmul(pzy, px));
                }
            }
        }
    };
    let plan_inv = Fft3dPlan::new(dims, true);
    let mut images = vec![vec![[0.0_f64; 2]; n]; coils];
    images.par_iter_mut().enumerate().for_each_init(FftScratch::default, |scr, (c, grid)| {
        coil_grid(slots, &counts, kspace, c, grid);
        plan_inv.centred_run_serial(grid, &mut scr.0, &mut scr.1, &mut scr.2);
        if has_shift {
            apply_shift(grid);
        }
    });
    images
}

/// Voxels `(y, z)` that fold onto each other, each with its phase relative to the first.
type Orbit = Vec<(usize, usize, [f64; 2])>;

/// Partition the `(ny * nz)` plane into disjoint `R`-voxel alias orbits once.
///
/// With CAIPIRINHA / regular lattice lines `z = z0 + mz*Rz`, `y = (y0 + my*Ry + mz*delta) % ny`,
/// the zero-filled inverse FFT at `(y, z)` aliases the `R = Ry * Rz` voxels:
///   dy(py) = py * (ny / Ry),
///   dz(py, pz) = (pz * (nz / Rz) - delta * py * nz / (Ry * Rz)) mod nz,
/// with exact phase `exp(-i 2 pi (k0_y (y_p - y) / ny + k0_z (z_p - z) / nz))`.
fn alias_orbits(
    lattice: &PeLattice,
    [_, ny, nz]: [usize; 3],
    shifts: [f64; 3],
    unit: f64,
) -> Vec<Orbit> {
    let &PeLattice { r_y, y_offset, r_z, z_offset, delta } = lattice;
    let r_acc = r_y * r_z;
    let (stride_y, stride_z) = (ny / r_y, nz / r_z);
    let k0_y = y_offset as f64 - (ny / 2) as f64 + shifts[1];
    let k0_z = z_offset as f64 - (nz / 2) as f64 + shifts[2];
    let alias_shifts: Vec<(usize, usize)> = (0..r_acc)
        .map(|p| {
            let py = p % r_y;
            let pz = p / r_y;
            let dy = py * stride_y;
            let shift_z = ((delta * py * nz) / r_acc) % nz;
            let dz = (pz * stride_z + nz - shift_z) % nz;
            (dy, dz)
        })
        .collect();
    let mut visited = vec![false; ny * nz];
    let mut orbits: Vec<Orbit> = Vec::with_capacity(ny * nz / r_acc);
    for z0 in 0..nz {
        for y0 in 0..ny {
            if visited[z0 * ny + y0] {
                continue;
            }
            let mut orbit = Vec::with_capacity(r_acc);
            for &(dy, dz) in &alias_shifts {
                let yp = (y0 + dy) % ny;
                let zp = (z0 + dz) % nz;
                visited[zp * ny + yp] = true;
                let turn = k0_y * (yp as f64 - y0 as f64) / ny as f64
                    + k0_z * (zp as f64 - z0 as f64) / nz as f64;
                let (si, co) = (-TAU * turn).sin_cos();
                orbit.push((yp, zp, [co * unit, si * unit]));
            }
            orbits.push(orbit);
        }
    }
    orbits
}

/// Solves the voxels that fold onto each other, one column along x at a time.
struct Unfolder<'a> {
    dims: [usize; 3],
    coil_maps: &'a [Vec<[f64; 2]>],
    aliased: &'a [Vec<[f64; 2]>],
    orbits: &'a [Orbit],
    r_acc: usize,
    gain: f64,
    reg: f64,
}

/// Matrices of one group of voxels.
struct UnfoldScratch {
    s_mat: Vec<[f64; 2]>,
    at: Vec<usize>,
    shs: Vec<[f64; 2]>,
    shs_reg: Vec<[f64; 2]>,
    rhs: Vec<[f64; 2]>,
    work: Vec<[f64; 2]>,
    inv: Vec<[f64; 2]>,
}

/// `(voxel, value, g-factor)` for the voxels of a column, its largest g-factor and the number of
/// groups without a solution.
type Column = (Vec<(usize, [f64; 2], f64)>, f64, usize);

impl Unfolder<'_> {
    fn scratch(&self) -> UnfoldScratch {
        let (r, coils) = (self.r_acc, self.coil_maps.len());
        UnfoldScratch {
            s_mat: vec![[0.0; 2]; coils * r],
            at: vec![0; r],
            shs: vec![[0.0; 2]; r * r],
            shs_reg: vec![[0.0; 2]; r * r],
            rhs: vec![[0.0; 2]; r],
            work: Vec::with_capacity(r * r),
            inv: Vec::with_capacity(r * r),
        }
    }

    fn column(&self, ix: usize, scratch: &mut UnfoldScratch) -> Column {
        let UnfoldScratch { s_mat, at, shs, shs_reg, rhs, work, inv } = scratch;
        let (r_acc, coils, [nx, ny, nz]) = (self.r_acc, self.coil_maps.len(), self.dims);
        let mut entries = Vec::with_capacity(ny * nz);
        let mut local_max_g = 1.0_f64;
        let mut local_singular = 0usize;
        for orbit in self.orbits {
            let mut total_s2 = 0.0_f64;
            for (p, &(yp, zp, ph)) in orbit.iter().enumerate() {
                let idx = (zp * ny + yp) * nx + ix;
                at[p] = idx;
                for c in 0..coils {
                    let s = cmul(self.coil_maps[c][idx], ph);
                    s_mat[c * r_acc + p] = s;
                    total_s2 += cnorm2(s);
                }
            }
            if total_s2 <= 1e-24 {
                continue;
            }
            let idx0 = at[0];
            for p in 0..r_acc {
                let mut acc = [0.0_f64; 2];
                for c in 0..coils {
                    let y_val = self.aliased[c][idx0].map(|v| v * self.gain);
                    acc = cadd(acc, cmul(cconj(s_mat[c * r_acc + p]), y_val));
                }
                rhs[p] = acc;
                for q in 0..r_acc {
                    let mut sum = [0.0_f64; 2];
                    for c in 0..coils {
                        sum = cadd(sum, cmul(cconj(s_mat[c * r_acc + p]), s_mat[c * r_acc + q]));
                    }
                    shs[p * r_acc + q] = sum;
                    shs_reg[p * r_acc + q] = sum;
                }
                shs_reg[p * r_acc + p][0] += self.reg;
            }
            if invert_complex_into(shs_reg, r_acc, work, inv).is_ok() {
                // Exact Pruessmann regularized g-factor for unfolding matrix U = (H + lambda I)^-1 S^H:
                //   Var(U n)_p = (U U^H)_pp = ((H + lambda I)^-1 H (H + lambda I)^-1)_pp,
                //   g_p = sqrt(H_pp * Var(U n)_p).
                for p in 0..r_acc {
                    let mut val = [0.0_f64; 2];
                    for q in 0..r_acc {
                        val = cadd(val, cmul(inv[p * r_acc + q], rhs[q]));
                    }
                    let mut var_p = 0.0_f64;
                    for a in 0..r_acc {
                        let inv_pa = inv[p * r_acc + a];
                        let mut h_inv_ap = [0.0_f64; 2];
                        for b in 0..r_acc {
                            h_inv_ap = cadd(h_inv_ap, cmul(shs[a * r_acc + b], inv[b * r_acc + p]));
                        }
                        var_p += cmul(inv_pa, h_inv_ap)[0];
                    }
                    let diag_a = shs[p * r_acc + p][0].max(0.0);
                    let g = (diag_a * var_p.max(0.0)).sqrt();
                    if g.is_finite() && g > local_max_g {
                        local_max_g = g;
                    }
                    entries.push((at[p], val, g));
                }
            } else {
                local_singular += 1;
            }
        }
        (entries, local_max_g, local_singular)
    }
}

/// Analytic Cartesian SENSE reconstruction with exact per-voxel **g-factor** map (Pruessmann 1999).
/// Requires `coil_maps` with `coils >= R_y * R_z` on a grid that is regularly undersampled along
/// `ky`, `kz` or both; the aliases of both directions are unfolded together. `reg_lambda` is
/// relative to the mean summed squared sensitivity. Falls back to `cg_sense_reconstruct` if the undersampling mask is irregular.
pub fn sense_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    reg_lambda: f64,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, reg_lambda)?;
    if phantom.coil_maps.len() != coils || coils < 2 {
        return Err(Kind::Usage.error("SENSE requires >= 2 coil_maps matching k-space coils"));
    }
    let Some((slots, shifts)) = cartesian_slots_pub(k_per_m, phantom.dims, phantom.fov_m) else {
        return cg_sense_reconstruct(phantom, k_per_m, kspace, reg_lambda, 25);
    };
    let Some(lattice) = detect_pe_acceleration(&slots, phantom.dims) else {
        return cg_sense_reconstruct(phantom, k_per_m, kspace, reg_lambda, 25);
    };
    let PeLattice { r_y, r_z, delta, .. } = lattice;
    let r_acc = r_y * r_z;
    if r_acc > coils {
        return Err(Kind::Refused.error(format!(
            "SENSE acceleration R={r_acc} exceeds available receive coils ({coils})"
        )));
    }
    let [nx, ny, nz] = phantom.dims;
    let n = nx * ny * nz;
    // Aliased image per coil; scaling by `r_acc` restores true amplitude.
    let aliased = zero_filled_images(phantom.dims, (&slots, shifts), kspace, coils);
    let unit = 1.0 / map_power(&phantom.coil_maps, n).sqrt();
    let gain = r_acc as f64 * unit;
    let reg = reg_lambda.max(1e-12);
    let orbits = alias_orbits(&lattice, phantom.dims, shifts, unit);
    let coil_maps = &phantom.coil_maps;
    let unfolder = Unfolder {
        dims: phantom.dims,
        coil_maps,
        aliased: &aliased,
        orbits: &orbits,
        r_acc,
        gain,
        reg,
    };
    let columns: Vec<Column> = if n >= 4096 && nx >= 4 {
        let columns = (0..nx).into_par_iter();
        columns.map_init(|| unfolder.scratch(), |scr, ix| unfolder.column(ix, scr)).collect()
    } else {
        let mut scratch = unfolder.scratch();
        (0..nx).map(|ix| unfolder.column(ix, &mut scratch)).collect()
    };

    let mut unfolded = vec![[0.0_f64; 2]; n];
    let mut g_factor = vec![1.0_f64; n];
    let mut max_g = 1.0_f64;
    let mut singular_groups = 0usize;
    for (entries, column_g, singular) in columns {
        max_g = max_g.max(column_g);
        singular_groups += singular;
        for (idx, val, g) in entries {
            unfolded[idx] = val;
            g_factor[idx] = g;
        }
    }
    let magnitude: Vec<f64> = unfolded.iter().map(|v| v[0].hypot(v[1])).collect();
    if !magnitude.iter().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("non-finite SENSE reconstructed image"));
    }
    let mut warnings = Vec::new();
    if singular_groups > 0 {
        warnings.push(format!(
            "SENSE unfolding matrix was singular at {singular_groups} voxel groups (left zero)"
        ));
    }
    if max_g > 4.0 {
        warnings.push(format!(
            "SENSE peak g-factor is {max_g:.2} (> 4.0), indicating strong noise amplification"
        ));
    }
    Ok(ReconstructedImage {
        method: if delta > 0 {
            format!("sense-caipi-r{r_y}x{r_z}-d{delta}")
        } else if r_z == 1 {
            format!("sense-r{r_y}")
        } else {
            format!("sense-r{r_y}x{r_z}")
        },
        magnitude,
        complex_image: unfolded,
        g_factor: Some(g_factor),
        residual: None,
        converged: None,
        warnings,
    })
}

pub(super) struct CgOutcome {
    pub(super) x: Vec<[f64; 2]>,
    pub(super) residual: f64,
    pub(super) converged: bool,
    pub(super) iterations: usize,
}

/// Complex Conjugate Gradient solver for `(A + lambda I) x = b` with zero-allocation `apply_a`
/// and true residual verification on exit.
pub(super) fn conjugate_gradient(
    n: usize,
    rhs: &[[f64; 2]],
    lambda: f64,
    max_iter: usize,
    tol: f64,
    mut apply_a: impl FnMut(&[[f64; 2]], &mut [[f64; 2]]),
) -> Result<CgOutcome, Error> {
    let mut x = vec![[0.0_f64; 2]; n];
    let mut r = rhs.to_vec();
    let mut p = r.clone();
    let mut ap = vec![[0.0_f64; 2]; n];
    let mut rs_old: f64 = r.iter().map(|&v| cnorm2(v)).sum();
    if !rs_old.is_finite() {
        return Err(Kind::Unsettled.error("non-finite right-hand side in conjugate gradient"));
    }
    if rs_old == 0.0 {
        return Ok(CgOutcome { x, residual: 0.0, converged: true, iterations: 0 });
    }
    let b_norm2 = rs_old;
    let limit = max_iter.max(1);
    let mut iterations = 0usize;
    let mut met_tol = false;
    for iter in 0..limit {
        iterations = iter + 1;
        ap.fill([0.0, 0.0]);
        apply_a(&p, &mut ap);
        if lambda > 0.0 {
            for (dst, &pv) in ap.iter_mut().zip(&p) {
                dst[0] += lambda * pv[0];
                dst[1] += lambda * pv[1];
            }
        }
        let mut denom = 0.0_f64;
        for (&pv, &apv) in p.iter().zip(&ap) {
            denom += pv[0] * apv[0] + pv[1] * apv[1];
        }
        if !denom.is_finite() || denom <= 1e-30 * b_norm2 {
            break;
        }
        let alpha = rs_old / denom;
        let mut rs_new = 0.0_f64;
        for i in 0..n {
            x[i][0] += alpha * p[i][0];
            x[i][1] += alpha * p[i][1];
            r[i][0] -= alpha * ap[i][0];
            r[i][1] -= alpha * ap[i][1];
            rs_new += cnorm2(r[i]);
        }
        if !rs_new.is_finite() {
            return Err(Kind::Unsettled.error("non-finite residual in conjugate gradient"));
        }
        if rs_new <= tol * tol * b_norm2 {
            met_tol = true;
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i][0] = r[i][0] + beta * p[i][0];
            p[i][1] = r[i][1] + beta * p[i][1];
        }
        rs_old = rs_new;
    }
    if !x.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("non-finite iterate in conjugate gradient"));
    }
    // Verify true residual ||(A + lambda I) x - rhs||_2 / ||rhs||_2 against CG drift.
    ap.fill([0.0, 0.0]);
    apply_a(&x, &mut ap);
    if lambda > 0.0 {
        for (dst, &xv) in ap.iter_mut().zip(&x) {
            dst[0] += lambda * xv[0];
            dst[1] += lambda * xv[1];
        }
    }
    let true_res2: f64 = ap.iter().zip(rhs).map(|(&ax, &b)| cnorm2(csub(ax, b))).sum();
    let true_rel = (true_res2 / b_norm2).sqrt();
    if !true_rel.is_finite() {
        return Err(Kind::Unsettled.error("non-finite verified residual in conjugate gradient"));
    }
    let converged = (met_tol || true_rel <= tol) && true_rel <= tol * 10.0;
    Ok(CgOutcome { x, residual: true_rel, converged, iterations })
}

/// What multiplies the image of a coil: its map, and a factor for the normal equations.
struct Maps<'a> {
    coil_maps: Option<&'a [Vec<[f64; 2]>]>,
    uniform: Vec<[f64; 2]>,
    inv_power: f64,
}

impl Maps<'_> {
    fn of(&self, coil: usize) -> &[[f64; 2]] {
        self.coil_maps.map_or(&self.uniform, |maps| &maps[coil])
    }
}

/// `sum_c E_c^H E_c x = sum_c E_c^H y_c` by conjugate gradients, with the coils in parallel.
/// `start` writes `E_c^H y_c` and `normal` writes `E_c^H E_c x` to its image.
fn solve_coils<S: Send>(
    (coils, n): (usize, usize),
    (reg_lambda, max_iter): (f64, usize),
    scratch: impl Fn() -> S,
    start: impl Fn(usize, &mut [[f64; 2]], &mut S) + Sync,
    normal: impl Fn(usize, &[[f64; 2]], &mut [[f64; 2]], &mut S) + Sync,
) -> Result<CgOutcome, Error> {
    let mut images = vec![vec![[0.0_f64; 2]; n]; coils];
    let mut scratch: Vec<S> = (0..coils).map(|_| scratch()).collect();
    let each = images.par_iter_mut().zip(scratch.par_iter_mut()).enumerate();
    each.for_each(|(c, (image, scr))| start(c, image, scr));
    let rhs = if coils == 1 {
        images[0].clone()
    } else {
        let mut sum = vec![[0.0_f64; 2]; n];
        add_all(&mut sum, &images);
        sum
    };
    conjugate_gradient(n, &rhs, reg_lambda.max(0.0), max_iter, 1e-6, |x, out| {
        let each = images.par_iter_mut().zip(scratch.par_iter_mut()).enumerate();
        each.for_each(|(c, (image, scr))| normal(c, x, image, scr));
        add_all(out, &images);
    })
}

pub(super) fn add_all(out: &mut [[f64; 2]], partials: &[Vec<[f64; 2]>]) {
    for partial in partials {
        for (dst, &val) in out.iter_mut().zip(partial) {
            *dst = cadd(*dst, val);
        }
    }
}

/// `exp(i 2 pi shift . r)` for a grid that lies between the points of the transform.
fn shift_phases([nx, ny, nz]: [usize; 3], shifts: [f64; 3]) -> Vec<[f64; 2]> {
    let mut ph = Vec::with_capacity(nx * ny * nz);
    for iz in 0..nz {
        let pz = if nz > 1 { shifts[2] * (iz as f64 - (nz / 2) as f64) / nz as f64 } else { 0.0 };
        for iy in 0..ny {
            let py =
                if ny > 1 { shifts[1] * (iy as f64 - (ny / 2) as f64) / ny as f64 } else { 0.0 };
            for ix in 0..nx {
                let px = if nx > 1 {
                    shifts[0] * (ix as f64 - (nx / 2) as f64) / nx as f64
                } else {
                    0.0
                };
                let (si, co) = (TAU * (px + py + pz)).sin_cos();
                ph.push([co, si]);
            }
        }
    }
    ph
}

/// CG-SENSE for samples on a Cartesian grid, with unitary transforms:
/// forward = FFT / sqrt(N), adjoint = sqrt(N) * IFFT.
fn cg_sense_cartesian(
    dims: [usize; 3],
    (slots, shifts): (&[usize], [f64; 3]),
    kspace: &[Vec<[f64; 2]>],
    (coils, maps): (usize, &Maps<'_>),
    solver: (f64, usize),
) -> Result<CgOutcome, Error> {
    let n: usize = dims.iter().product();
    let phase = shifts.iter().any(|&s| s.abs() > 1e-12).then(|| shift_phases(dims, shifts));
    let counts = samples_per_slot(slots, n);
    let scale_f = 1.0 / (n as f64).sqrt();
    let scale_a = (n as f64).sqrt();
    let plan_fwd = Fft3dPlan::new(dims, false);
    let plan_inv = Fft3dPlan::new(dims, true);
    // One coil has all threads to itself.
    let run = |plan: &Fft3dPlan, grid: &mut [[f64; 2]], scr: &mut FftScratch| {
        if coils == 1 {
            plan.centred_run(grid);
        } else {
            plan.centred_run_serial(grid, &mut scr.0, &mut scr.1, &mut scr.2);
        }
    };
    let to_image = |c: usize, grid: &mut [[f64; 2]], scr: &mut FftScratch| {
        run(&plan_inv, grid, scr);
        for (i, (g, &s)) in grid.iter_mut().zip(maps.of(c)).enumerate() {
            let mut v = [g[0] * scale_a, g[1] * scale_a];
            if let Some(phase) = &phase {
                v = cmul(v, phase[i]);
            }
            *g = cmul(cconj(s), v.map(|v| v * maps.inv_power));
        }
    };
    let mut cg = solve_coils(
        (coils, n),
        solver,
        FftScratch::default,
        |c, grid, scr| {
            coil_grid(slots, &counts, kspace, c, grid);
            to_image(c, grid, scr);
        },
        |c, x, grid, scr| {
            for (i, (g, &s)) in grid.iter_mut().zip(maps.of(c)).enumerate() {
                let mut v = cmul(s, x[i]);
                if let Some(phase) = &phase {
                    v = cmul(v, cconj(phase[i]));
                }
                *g = [v[0] * scale_f, v[1] * scale_f];
            }
            run(&plan_fwd, grid, scr);
            for (g, &count) in grid.iter_mut().zip(&counts) {
                if count == 0 {
                    *g = [0.0, 0.0];
                }
            }
            to_image(c, grid, scr);
        },
    )?;
    // Convert back from unitary scaling (`E_unitary = E_raw / sqrt(N)`).
    for v in &mut cg.x {
        *v = [v[0] * scale_f, v[1] * scale_f];
    }
    Ok(cg)
}

/// CG-SENSE for samples anywhere, with a Kaiser-Bessel NUFFT and its adjoint.
fn cg_sense_nufft(
    plan: &NufftPlan,
    n: usize,
    kspace: &[Vec<[f64; 2]>],
    (coils, maps): (usize, &Maps<'_>),
    solver: (f64, usize),
) -> Result<CgOutcome, Error> {
    let unmap = |c: usize, image: &mut [[f64; 2]]| {
        for (v, &s) in image.iter_mut().zip(maps.of(c)) {
            *v = cmul(cconj(s), v.map(|v| v * maps.inv_power));
        }
    };
    solve_coils(
        (coils, n),
        solver,
        || (NufftScratch::for_plan(plan), vec![[0.0; 2]; n], vec![[0.0; 2]; kspace.len()]),
        |c, image, (scr, _, samples)| {
            for (dst, row) in samples.iter_mut().zip(kspace) {
                *dst = row[c];
            }
            plan.adjoint_into(samples, image, scr);
            unmap(c, image);
        },
        |c, x, image, (scr, mapped, samples)| {
            for ((dst, &s), &v) in mapped.iter_mut().zip(maps.of(c)).zip(x) {
                *dst = cmul(s, v);
            }
            plan.forward_into(mapped, samples, scr);
            plan.adjoint_into(samples, image, scr);
            unmap(c, image);
        },
    )
}

/// Iterative **CG-SENSE** (Pruessmann 2001) supporting arbitrary undersampled Cartesian masks
/// AND non-Cartesian trajectories (via fast Kaiser-Bessel NUFFT). `reg_lambda` is relative to the
/// mean summed squared sensitivity.
pub fn cg_sense_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    reg_lambda: f64,
    max_iter: usize,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, reg_lambda)?;
    let n = phantom.voxel_count();
    let has_maps = phantom.coil_maps.len() == coils;
    if coils > 1 && !has_maps {
        return Err(Kind::Usage.error(
            "CG-SENSE with multiple coils requires coil_maps matching the k-space coil count",
        ));
    }
    // The normal equations divided by the power of the maps have the same solution.
    let maps = Maps {
        coil_maps: has_maps.then_some(phantom.coil_maps.as_slice()),
        uniform: if has_maps { Vec::new() } else { vec![[1.0, 0.0]; n] },
        inv_power: if has_maps { 1.0 / map_power(&phantom.coil_maps, n) } else { 1.0 },
    };
    let solver = (reg_lambda, max_iter);
    let (method, name, cg) =
        if let Some((slots, shifts)) = cartesian_slots_pub(k_per_m, phantom.dims, phantom.fov_m) {
            let grid = (slots.as_slice(), shifts);
            let cg = cg_sense_cartesian(phantom.dims, grid, kspace, (coils, &maps), solver)?;
            ("cg-sense-cartesian", "CG-SENSE", cg)
        } else {
            let plan = NufftPlan::new(k_per_m, phantom.dims, phantom.fov_m)?;
            let cg = cg_sense_nufft(&plan, n, kspace, (coils, &maps), solver)?;
            ("cg-sense-nufft", "CG-SENSE (NUFFT)", cg)
        };
    let mut warnings = Vec::new();
    if !cg.converged {
        warnings.push(format!(
            "{name} did not converge in {} iterations (relative residual {:.2e})",
            cg.iterations, cg.residual
        ));
    }
    Ok(ReconstructedImage {
        method: method.into(),
        magnitude: cg.x.iter().map(|v| v[0].hypot(v[1])).collect(),
        complex_image: cg.x,
        g_factor: None,
        residual: Some(cg.residual),
        converged: Some(cg.converged),
        warnings,
    })
}
