//! Built-in 2D/3D MRI image reconstruction:
//! - Exact arbitrary-length 1D/2D/3D FFT (Cooley-Tukey radix-2 + Bluestein chirp-Z, zero crates),
//! - Automatic Cartesian k-space detection and gridding onto `(nx, ny, nz)`,
//! - Non-Cartesian density-compensated adjoint reconstruction (radial, spiral, arbitrary),
//! - Multi-coil Roemer/SENSE optimal combination and Root-Sum-of-Squares magnitude.

use super::{ImagePhantom, ReconMethod, density::density_weights};
use rayon::prelude::*;
use std::f64::consts::TAU;
use vlab_primitives::complex::{cconj, cmul};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::FftPlan;
pub use vlab_primitives::fft::fft_1d;

pub struct ReconstructedImage {
    pub method: String,
    pub magnitude: Vec<f64>,
    pub complex_image: Vec<[f64; 2]>,
    pub g_factor: Option<Vec<f64>>,
    /// Final relative residual of an iterative or autocalibrating solver, if applicable.
    pub residual: Option<f64>,
    /// Whether an iterative solver met its convergence tolerance, if applicable.
    pub converged: Option<bool>,
    /// Runtime numerical or conditioning warnings from reconstruction.
    pub warnings: Vec<String>,
}

/// Unshifted in-place 3D forward (`inverse == false`) or inverse (`inverse == true`) FFT
/// on a row-major `[z][y][x]` buffer of length `nx * ny * nz`.
pub(crate) fn fft_3d(grid: &mut [[f64; 2]], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    if nx > 1 {
        let plan_x = FftPlan::new(nx, inverse);
        if ny * nz >= 64 {
            grid.par_chunks_exact_mut(nx).for_each_init(Vec::new, |scr, row| {
                plan_x.run(row, scr);
            });
        } else {
            let mut scr = Vec::new();
            for row in grid.chunks_exact_mut(nx) {
                plan_x.run(row, &mut scr);
            }
        }
    }
    if ny > 1 {
        let plan_y = FftPlan::new(ny, inverse);
        if nz >= 4 && plane >= 1024 {
            grid.par_chunks_exact_mut(plane).for_each_init(
                || (vec![[0.0; 2]; ny], Vec::new()),
                |(col, scr), slice| {
                    for x in 0..nx {
                        for y in 0..ny {
                            col[y] = slice[y * nx + x];
                        }
                        plan_y.run(col, scr);
                        for y in 0..ny {
                            slice[y * nx + x] = col[y];
                        }
                    }
                },
            );
        } else {
            let mut col = vec![[0.0; 2]; ny];
            let mut scr = Vec::new();
            for slice in grid.chunks_exact_mut(plane) {
                for x in 0..nx {
                    for y in 0..ny {
                        col[y] = slice[y * nx + x];
                    }
                    plan_y.run(&mut col, &mut scr);
                    for y in 0..ny {
                        slice[y * nx + x] = col[y];
                    }
                }
            }
        }
    }
    if nz > 1 {
        let plan_z = FftPlan::new(nz, inverse);
        if plane >= 64 {
            let mut zbuf = vec![[0.0; 2]; grid.len()];
            zbuf.par_chunks_exact_mut(nz).enumerate().for_each_init(Vec::new, |scr, (p, col)| {
                for z in 0..nz {
                    col[z] = grid[z * plane + p];
                }
                plan_z.run(col, scr);
            });
            grid.par_chunks_exact_mut(plane).enumerate().for_each(|(z, slice)| {
                for (p, dst) in slice.iter_mut().enumerate() {
                    *dst = zbuf[p * nz + z];
                }
            });
        } else {
            let mut col = vec![[0.0; 2]; nz];
            let mut scr = Vec::new();
            for p in 0..plane {
                for z in 0..nz {
                    col[z] = grid[z * plane + p];
                }
                plan_z.run(&mut col, &mut scr);
                for z in 0..nz {
                    grid[z * plane + p] = col[z];
                }
            }
        }
    }
}

#[inline]
fn shift_and_run_1d(
    line: &mut [[f64; 2]],
    plan: &FftPlan,
    tmp: &mut Vec<[f64; 2]>,
    scr: &mut Vec<[f64; 2]>,
) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let half = n / 2;
    tmp.clear();
    tmp.extend_from_slice(&line[half..]);
    tmp.extend_from_slice(&line[..half]);
    plan.run(tmp, scr);
    let back = n - half;
    line[..half].copy_from_slice(&tmp[back..]);
    line[half..].copy_from_slice(&tmp[..back]);
}

/// Reusable 3D FFT plan (caches 1D Bluestein/radix-2 plans along all three axes).
pub(crate) struct Fft3dPlan {
    dims: [usize; 3],
    plan_x: Option<FftPlan>,
    plan_y: Option<FftPlan>,
    plan_z: Option<FftPlan>,
}

impl Fft3dPlan {
    pub(crate) fn new(dims: [usize; 3], inverse: bool) -> Self {
        let [nx, ny, nz] = dims;
        Self {
            dims,
            plan_x: (nx > 1).then(|| FftPlan::new(nx, inverse)),
            plan_y: (ny > 1).then(|| FftPlan::new(ny, inverse)),
            plan_z: (nz > 1).then(|| FftPlan::new(nz, inverse)),
        }
    }

    /// Parallel centred 3D FFT/IFFT (`ifftshift` -> 3D FFT/IFFT -> `fftshift`).
    pub(crate) fn centred_run(&self, grid: &mut [[f64; 2]]) {
        let [nx, ny, nz] = self.dims;
        let plane = nx * ny;
        if let Some(plan_x) = &self.plan_x {
            if ny * nz >= 64 {
                grid.par_chunks_exact_mut(nx).for_each_init(
                    || (Vec::with_capacity(nx), Vec::new()),
                    |(tmp, scr), row| shift_and_run_1d(row, plan_x, tmp, scr),
                );
            } else {
                let mut tmp = Vec::with_capacity(nx);
                let mut scr = Vec::new();
                for row in grid.chunks_exact_mut(nx) {
                    shift_and_run_1d(row, plan_x, &mut tmp, &mut scr);
                }
            }
        }
        if let Some(plan_y) = &self.plan_y {
            if nz >= 4 && plane >= 1024 {
                grid.par_chunks_exact_mut(plane).for_each_init(
                    || (vec![[0.0; 2]; ny], Vec::with_capacity(ny), Vec::new()),
                    |(col, tmp, scr), slice| {
                        for x in 0..nx {
                            for y in 0..ny {
                                col[y] = slice[y * nx + x];
                            }
                            shift_and_run_1d(col, plan_y, tmp, scr);
                            for y in 0..ny {
                                slice[y * nx + x] = col[y];
                            }
                        }
                    },
                );
            } else {
                let mut col = vec![[0.0; 2]; ny];
                let mut tmp = Vec::with_capacity(ny);
                let mut scr = Vec::new();
                for slice in grid.chunks_exact_mut(plane) {
                    for x in 0..nx {
                        for y in 0..ny {
                            col[y] = slice[y * nx + x];
                        }
                        shift_and_run_1d(&mut col, plan_y, &mut tmp, &mut scr);
                        for y in 0..ny {
                            slice[y * nx + x] = col[y];
                        }
                    }
                }
            }
        }
        if let Some(plan_z) = &self.plan_z {
            if plane >= 64 {
                let mut zbuf = vec![[0.0; 2]; grid.len()];
                zbuf.par_chunks_exact_mut(nz).enumerate().for_each_init(
                    || (Vec::with_capacity(nz), Vec::new()),
                    |(tmp, scr), (p, col)| {
                        for z in 0..nz {
                            col[z] = grid[z * plane + p];
                        }
                        shift_and_run_1d(col, plan_z, tmp, scr);
                    },
                );
                grid.par_chunks_exact_mut(plane).enumerate().for_each(|(z, slice)| {
                    for (p, dst) in slice.iter_mut().enumerate() {
                        *dst = zbuf[p * nz + z];
                    }
                });
            } else {
                let mut col = vec![[0.0; 2]; nz];
                let mut tmp = Vec::with_capacity(nz);
                let mut scr = Vec::new();
                for p in 0..plane {
                    for z in 0..nz {
                        col[z] = grid[z * plane + p];
                    }
                    shift_and_run_1d(&mut col, plan_z, &mut tmp, &mut scr);
                    for z in 0..nz {
                        grid[z * plane + p] = col[z];
                    }
                }
            }
        }
    }

    /// Zero-allocation serial centred 3D FFT/IFFT for callers already parallelizing across coils.
    pub(crate) fn centred_run_serial(
        &self,
        grid: &mut [[f64; 2]],
        tmp: &mut Vec<[f64; 2]>,
        col: &mut Vec<[f64; 2]>,
        scr: &mut Vec<[f64; 2]>,
    ) {
        let [nx, ny, nz] = self.dims;
        let plane = nx * ny;
        if let Some(plan_x) = &self.plan_x {
            for row in grid.chunks_exact_mut(nx) {
                shift_and_run_1d(row, plan_x, tmp, scr);
            }
        }
        if let Some(plan_y) = &self.plan_y {
            col.resize(ny, [0.0; 2]);
            for slice in grid.chunks_exact_mut(plane) {
                for x in 0..nx {
                    for y in 0..ny {
                        col[y] = slice[y * nx + x];
                    }
                    shift_and_run_1d(col, plan_y, tmp, scr);
                    for y in 0..ny {
                        slice[y * nx + x] = col[y];
                    }
                }
            }
        }
        if let Some(plan_z) = &self.plan_z {
            col.resize(nz, [0.0; 2]);
            for p in 0..plane {
                for z in 0..nz {
                    col[z] = grid[z * plane + p];
                }
                shift_and_run_1d(col, plan_z, tmp, scr);
                for z in 0..nz {
                    grid[z * plane + p] = col[z];
                }
            }
        }
    }
}

/// Centred 3D forward or inverse FFT matching `voxel_center_m(ix, iy, iz) = (i - n/2) * d`:
/// applies `ifftshift` -> 3D FFT/IFFT -> `fftshift` (no half-voxel phase ramp!).
pub(crate) fn centred_fft_3d(grid: &mut [[f64; 2]], dims: [usize; 3], inverse: bool) {
    Fft3dPlan::new(dims, inverse).centred_run(grid);
}

/// Centred 3D inverse FFT matching `voxel_center_m(ix, iy, iz) = (i - n/2) * d`.
fn centred_ifft_3d(grid: &mut [[f64; 2]], dims: [usize; 3]) {
    centred_fft_3d(grid, dims, true);
}

/// Map `k_per_m` samples onto integer Cartesian grid slots `[0..nx, 0..ny, 0..nz]`, allowing
/// a uniform per-axis sub-sample shift (such as PyPulseq's standard `+0.5` half-dwell offset),
/// returning `None` if samples deviate from a regular Nyquist lattice by more than `0.15` steps.
fn cartesian_slots(
    k_per_m: &[[f64; 3]],
    dims: [usize; 3],
    fov_m: [f64; 3],
) -> Option<(Vec<usize>, [f64; 3])> {
    let [nx, ny, nz] = dims;
    if k_per_m.is_empty() {
        return None;
    }
    // Constant fractional offset per axis. An offset of half a sample is as well `+0.5` as `-0.5`;
    // the one that keeps every sample on the grid is the right one.
    let mut shifts = [0.0_f64; 3];
    for a in 0..3 {
        if dims[a] > 1 {
            let f0 = k_per_m[0][a] * fov_m[a];
            let frac = f0 - f0.round();
            if frac.abs() > 0.15 {
                let lowest = k_per_m.iter().map(|k| k[a] * fov_m[a]).fold(f64::INFINITY, f64::min);
                let other = frac - frac.signum();
                let fits = |shift: f64| {
                    let first = (lowest - shift).round() + (dims[a] / 2) as f64;
                    first >= 0.0
                };
                let (low, high) = (frac.min(other), frac.max(other));
                shifts[a] = if fits(high) { high } else { low };
            }
        }
    }
    let mut slots = Vec::with_capacity(k_per_m.len());
    let mut covered = 0usize;
    let mut seen = vec![false; nx * ny * nz];
    for &k in k_per_m {
        let map_axis = |ka: f64, n: usize, fov: f64, shift: f64| -> Option<usize> {
            if n == 1 {
                return Some(0);
            }
            let f = ka * fov - shift;
            if !f.is_finite() || f.abs() > n as f64 {
                return None;
            }
            let r = f.round();
            if (f - r).abs() > 0.15 {
                return None;
            }
            let idx = r as isize + (n / 2) as isize;
            if idx < 0 || idx >= n as isize {
                return None;
            }
            Some(idx as usize)
        };
        let ix = map_axis(k[0], nx, fov_m[0], shifts[0])?;
        let iy = map_axis(k[1], ny, fov_m[1], shifts[1])?;
        let iz = map_axis(k[2], nz, fov_m[2], shifts[2])?;
        let slot = (iz * ny + iy) * nx + ix;
        if !seen[slot] {
            seen[slot] = true;
            covered += 1;
        }
        slots.push(slot);
    }
    (covered > 0).then_some((slots, shifts))
}

/// Number of positions of the Cartesian grid of the phantom that `k_per_m` holds.
pub(super) fn grid_positions_hit(k_per_m: &[[f64; 3]], phantom: &ImagePhantom) -> usize {
    let Some((mut slots, _)) = cartesian_slots(k_per_m, phantom.dims, phantom.fov_m) else {
        return 0;
    };
    slots.sort_unstable();
    slots.dedup();
    slots.len()
}

/// Part of the energy of the samples that share a position of the Cartesian grid by which they
/// differ from their mean. They are averaged, which is right for repeats of one measurement and not
/// for several contrasts or slices. `signal` holds all coils of a sample side by side.
pub(super) fn spread_of_repeats(
    k_per_m: &[[f64; 3]],
    signal: &[[f64; 2]],
    phantom: &ImagePhantom,
) -> f64 {
    let Some((slots, _)) = cartesian_slots(k_per_m, phantom.dims, phantom.fov_m) else {
        return 0.0;
    };
    let mut counts = vec![0usize; phantom.voxel_count()];
    slots.iter().for_each(|&s| counts[s] += 1);
    if counts.iter().all(|&n| n < 2) {
        return 0.0;
    }
    let coils = signal.len() / slots.len();
    let (mut all, mut apart) = (0.0, 0.0);
    let mut mean = vec![[0.0_f64; 2]; counts.len()];
    for c in 0..coils {
        let own = || slots.iter().zip(signal.iter().skip(c).step_by(coils));
        mean.fill([0.0; 2]);
        for (&s, v) in own() {
            let share = 1.0 / counts[s] as f64;
            mean[s] = [mean[s][0] + share * v[0], mean[s][1] + share * v[1]];
        }
        for (&s, v) in own().filter(|(s, _)| counts[**s] > 1) {
            all += v[0] * v[0] + v[1] * v[1];
            apart += (v[0] - mean[s][0]).powi(2) + (v[1] - mean[s][1]).powi(2);
        }
    }
    if all > 0.0 { apart / all } else { 0.0 }
}

/// Largest distance in units of `1 / fov` from a point of k-space to the nearest sample that still
/// counts as fully sampled, by the number of encoded axes less one. On a full grid it is half the
/// root of that number of axes; without every second line it is 1 or more.
const MAX_K_GAP: [f64; 3] = [0.75, 0.75, 0.9];
/// Smallest part of the measured area with larger gaps that is reported.
const MIN_COARSE_PART: f64 = 0.02;

/// Part of the measured area of k-space, an ellipsoid within the matrix, in which the nearest sample
/// lies further away than `MAX_K_GAP`. `None` when that is less than `MIN_COARSE_PART`.
pub(super) fn coarse_part(k_per_m: &[[f64; 3]], phantom: &ImagePhantom) -> Option<f64> {
    let dims = phantom.dims;
    // An axis of one voxel has no encoding to judge.
    let scaled = |k: &[f64; 3]| -> [f64; 3] {
        std::array::from_fn(|a| if dims[a] > 1 { k[a] * phantom.fov_m[a] } else { 0.0 })
    };
    let radius2 =
        |p: [f64; 3]| -> f64 { (0..3).map(|a| (2.0 * p[a] / dims[a] as f64).powi(2)).sum() };
    let reach = k_per_m.iter().map(|k| radius2(scaled(k))).fold(0.0, f64::max).min(1.0);
    let half = dims.map(|n| (n / 2) as i64);
    let most_gap = MAX_K_GAP[dims.iter().filter(|&&n| n > 1).count().clamp(1, 3) - 1];
    let mut near = vec![false; phantom.voxel_count()];
    let index = |q: [i64; 3]| -> Option<usize> {
        let i: [i64; 3] = std::array::from_fn(|a| q[a] + half[a]);
        (0..3)
            .all(|a| (0..dims[a] as i64).contains(&i[a]))
            .then(|| (i[2] as usize * dims[1] + i[1] as usize) * dims[0] + i[0] as usize)
    };
    for k in k_per_m {
        let p = scaled(k);
        for corner in 0..8 {
            let q = std::array::from_fn(|a| p[a].floor() as i64 + (corner >> a & 1));
            let gap2: f64 = (0..3).map(|a| (q[a] as f64 - p[a]).powi(2)).sum();
            if gap2 <= most_gap * most_gap
                && let Some(i) = index(q)
            {
                near[i] = true;
            }
        }
    }
    let (mut inside, mut coarse) = (0usize, 0usize);
    for (i, &hit) in near.iter().enumerate() {
        let q = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
        // The outermost points have samples on one side only.
        if radius2(std::array::from_fn(|a| (q[a] as i64 - half[a]) as f64)) < 0.95 * reach {
            inside += 1;
            coarse += usize::from(!hit);
        }
    }
    let part = coarse as f64 / inside.max(1) as f64;
    (part >= MIN_COARSE_PART).then_some(part)
}

/// Combine per-coil reconstructed images into `(magnitude, complex_image)`:
/// - If `coil_maps` are provided, uses Roemer/SENSE optimal sensitivity-weighted combination
///   `I = (sum conj(S_c) I_c) / (sum |S_c|^2)` inside the support,
/// - Otherwise returns the single coil directly (or RSS magnitude).
fn combine_coils(
    coil_images: &[Vec<[f64; 2]>],
    phantom: &ImagePhantom,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    let n = phantom.voxel_count();
    let coils = coil_images.len();
    let mut mag = vec![0.0_f64; n];
    let mut cplx = vec![[0.0_f64; 2]; n];
    if coils == 1 && phantom.coil_maps.is_empty() {
        for i in 0..n {
            let v = coil_images[0][i];
            cplx[i] = v;
            mag[i] = v[0].hypot(v[1]);
        }
        return (mag, cplx);
    }
    if phantom.coil_maps.len() == coils {
        let least = 1e-12 * super::recon_advanced::map_power(&phantom.coil_maps, n);
        for i in 0..n {
            let mut num = [0.0_f64; 2];
            let mut den = 0.0_f64;
            for c in 0..coils {
                let s = phantom.coil_maps[c][i];
                let prod = cmul(cconj(s), coil_images[c][i]);
                num[0] += prod[0];
                num[1] += prod[1];
                den += s[0] * s[0] + s[1] * s[1];
            }
            if den > least {
                let inv = 1.0 / den;
                cplx[i] = [num[0] * inv, num[1] * inv];
                mag[i] = cplx[i][0].hypot(cplx[i][1]);
            }
        }
    } else {
        for i in 0..n {
            let mut ss = 0.0_f64;
            for img in coil_images {
                ss += img[i][0] * img[i][0] + img[i][1] * img[i][1];
            }
            mag[i] = ss.sqrt();
            cplx[i] = coil_images[0][i];
        }
    }
    (mag, cplx)
}

pub(super) fn cartesian_slots_pub(
    k_per_m: &[[f64; 3]],
    dims: [usize; 3],
    fov_m: [f64; 3],
) -> Option<(Vec<usize>, [f64; 3])> {
    cartesian_slots(k_per_m, dims, fov_m)
}

pub(super) fn combine_coils_pub(
    coil_images: &[Vec<[f64; 2]>],
    phantom: &ImagePhantom,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    combine_coils(coil_images, phantom)
}

/// Reconstruct a 2D/3D image from simulated multi-coil k-space (without per-sample times).
pub fn reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    method: ReconMethod,
) -> Result<ReconstructedImage, Error> {
    reconstruct_with_times(phantom, k_per_m, &[], kspace, method)
}

/// Reconstruct a 2D/3D image with configurable options (regularization, iterations, k-space
/// apodization, Partial Fourier, FISTA-TV compressed sensing, and readout oversampling crop).
pub fn reconstruct_with_options(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    times_s: &[f64],
    kspace: &[Vec<[f64; 2]>],
    method: ReconMethod,
    opts: &super::recon_advanced::ReconOptions,
) -> Result<ReconstructedImage, Error> {
    use super::recon_advanced::{Apodization, PartialFourierMethod};
    phantom.validate()?;
    if k_per_m.len() != kspace.len() || kspace.is_empty() {
        return Err(Kind::Usage.error("k_per_m and kspace must be non-empty and equal length"));
    }
    // Optional k-space apodization (Hamming, Tukey, Fermi) applied symmetrically in k-space.
    let apodized_owned: Option<Vec<Vec<[f64; 2]>>> = match opts.apodization {
        Apodization::None => None,
        window => {
            let kmax = [0, 1, 2].map(|a| {
                if phantom.dims[a] > 1 {
                    0.5 * phantom.dims[a] as f64 / phantom.fov_m[a]
                } else {
                    1.0
                }
            });
            let win_1d = |u: f64| -> f64 {
                let a = u.abs().min(1.0);
                match window {
                    Apodization::None => 1.0,
                    Apodization::Hamming => 0.54 + 0.46 * (std::f64::consts::PI * a).cos(),
                    Apodization::Tukey(alpha) => {
                        let al = alpha.clamp(1e-6, 1.0);
                        let flat = 1.0 - al;
                        if a <= flat {
                            1.0
                        } else {
                            0.5 * (1.0 + (std::f64::consts::PI * (a - flat) / al).cos())
                        }
                    }
                    Apodization::Fermi { radius, width } => {
                        let w = width.max(1e-6);
                        1.0 / (1.0 + ((a - radius) / w).exp())
                    }
                }
            };
            let weighted = k_per_m
                .iter()
                .zip(kspace)
                .map(|(k, row)| {
                    let mut w = 1.0;
                    for a in 0..3 {
                        if phantom.dims[a] > 1 {
                            w *= win_1d(k[a] / kmax[a]);
                        }
                    }
                    row.iter().map(|&[re, im]| [re * w, im * w]).collect()
                })
                .collect();
            Some(weighted)
        }
    };
    let ks = apodized_owned.as_deref().unwrap_or(kspace);

    let mut img = if opts.partial_fourier != PartialFourierMethod::None {
        super::recon_advanced::partial_fourier_reconstruct(
            phantom,
            k_per_m,
            ks,
            opts.partial_fourier,
        )?
    } else if opts.tv_lambda > 0.0 {
        super::recon_advanced::cs_tv_reconstruct(
            phantom,
            k_per_m,
            ks,
            opts.tv_lambda,
            opts.max_iter,
        )?
    } else {
        match method {
            ReconMethod::Sense => {
                super::recon_advanced::sense_reconstruct(phantom, k_per_m, ks, opts.reg_lambda)?
            }
            ReconMethod::CgSense => super::recon_advanced::cg_sense_reconstruct(
                phantom,
                k_per_m,
                ks,
                opts.reg_lambda,
                opts.max_iter,
            )?,
            ReconMethod::Grappa => {
                super::recon_advanced::grappa_reconstruct(phantom, k_per_m, ks, opts.reg_lambda)?
            }
            ReconMethod::B0Corrected => super::recon_advanced::b0_corrected_reconstruct(
                phantom,
                k_per_m,
                times_s,
                ks,
                opts.reg_lambda,
                opts.max_iter,
            )?,
            other => reconstruct_with_times(phantom, k_per_m, times_s, ks, other)?,
        }
    };

    // Optional readout oversampling crop along x (keeps the central `nx / crop_readout_os` voxels).
    if opts.crop_readout_os > 1 {
        let [nx, ny, nz] = phantom.dims;
        let os = opts.crop_readout_os;
        if !nx.is_multiple_of(os) {
            return Err(Kind::Usage
                .error(format!("crop_readout_os={os} does not divide readout dimension nx={nx}")));
        }
        let nx_c = nx / os;
        let x0 = (nx - nx_c) / 2;
        let mut mag = Vec::with_capacity(nx_c * ny * nz);
        let mut cplx = Vec::with_capacity(nx_c * ny * nz);
        let mut gf = img.g_factor.as_ref().map(|_| Vec::with_capacity(nx_c * ny * nz));
        for iz in 0..nz {
            for iy in 0..ny {
                let base = (iz * ny + iy) * nx + x0;
                mag.extend_from_slice(&img.magnitude[base..base + nx_c]);
                cplx.extend_from_slice(&img.complex_image[base..base + nx_c]);
                if let (Some(dst), Some(src)) = (gf.as_mut(), img.g_factor.as_ref()) {
                    dst.extend_from_slice(&src[base..base + nx_c]);
                }
            }
        }
        img.magnitude = mag;
        img.complex_image = cplx;
        img.g_factor = gf;
    }
    Ok(img)
}

/// Reconstruct a 2D/3D image from simulated multi-coil k-space with optional sample times
/// (required by `ReconMethod::B0Corrected`): the time since the centre of the excitation over
/// which B0 has turned the signal, negative before a spin echo.
pub fn reconstruct_with_times(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    times_s: &[f64],
    kspace: &[Vec<[f64; 2]>],
    method: ReconMethod,
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    if k_per_m.len() != kspace.len() || kspace.is_empty() {
        return Err(Kind::Usage.error("k_per_m and kspace must be non-empty and equal length"));
    }
    let coils = kspace[0].len();
    if coils == 0 || kspace.iter().any(|row| row.len() != coils) {
        return Err(
            Kind::Usage.error("kspace must have >= 1 coil and uniform coil count per sample")
        );
    }
    if !k_per_m.iter().flatten().all(|v| v.is_finite())
        || !kspace.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("k_per_m and kspace must be finite"));
    }
    if k_per_m.iter().any(|k| {
        !(k[0] * phantom.fov_m[0]).is_finite()
            || !(k[1] * phantom.fov_m[1]).is_finite()
            || !(k[2] * phantom.fov_m[2]).is_finite()
    }) {
        return Err(Kind::Usage.error("k_per_m * fov_m overflows f64"));
    }
    match method {
        ReconMethod::None => {
            return Err(Kind::Usage.error("ReconMethod::None cannot be passed to reconstruct"));
        }
        ReconMethod::Nufft => {
            return super::recon_advanced::nufft_reconstruct(phantom, k_per_m, kspace);
        }
        ReconMethod::Sense => {
            return super::recon_advanced::sense_reconstruct(phantom, k_per_m, kspace, 1e-4);
        }
        ReconMethod::CgSense => {
            return super::recon_advanced::cg_sense_reconstruct(phantom, k_per_m, kspace, 1e-4, 25);
        }
        ReconMethod::Grappa => {
            return super::recon_advanced::grappa_reconstruct(phantom, k_per_m, kspace, 1e-4);
        }
        ReconMethod::B0Corrected => {
            return super::recon_advanced::b0_corrected_reconstruct(
                phantom, k_per_m, times_s, kspace, 1e-4, 20,
            );
        }
        _ => {}
    }
    let n = phantom.voxel_count();
    let slots = match method {
        ReconMethod::Auto | ReconMethod::CartesianFft => {
            cartesian_slots(k_per_m, phantom.dims, phantom.fov_m)
        }
        _ => None,
    };

    if let Some((slots, shifts)) = slots {
        // Average any repeated k-space hits (e.g. multiple averages) and run exact 3D centred IFFT.
        let mut counts = vec![0usize; n];
        for &s in &slots {
            counts[s] += 1;
        }
        let has_shift = shifts.iter().any(|&s| s.abs() > 1e-12);
        let [nx, ny, nz] = phantom.dims;
        let coil_images: Vec<Vec<[f64; 2]>> = (0..coils)
            .into_par_iter()
            .map(|c| {
                let mut grid = vec![[0.0_f64; 2]; n];
                for (&s, row) in slots.iter().zip(kspace) {
                    grid[s][0] += row[c][0];
                    grid[s][1] += row[c][1];
                }
                for (g, &cnt) in grid.iter_mut().zip(&counts) {
                    if cnt > 1 {
                        let inv = 1.0 / cnt as f64;
                        g[0] *= inv;
                        g[1] *= inv;
                    }
                }
                centred_ifft_3d(&mut grid, phantom.dims);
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
                grid
            })
            .collect();
        let (magnitude, complex_image) = combine_coils(&coil_images, phantom);
        return Ok(ReconstructedImage {
            method: "cartesian-fft".into(),
            magnitude,
            complex_image,
            g_factor: None,
            residual: None,
            converged: None,
            warnings: Vec::new(),
        });
    }

    if method == ReconMethod::CartesianFft {
        return Err(Kind::Refused.error(
            "k-space trajectory does not lie on the phantom's Cartesian grid; use --recon adjoint or auto",
        ));
    }

    // For large non-Cartesian / measured-trajectory datasets under `ReconMethod::Auto`, switch
    // from O(N * M) exact adjoint to O(N log N + M) Kaiser-Bessel NUFFT.
    if method == ReconMethod::Auto && n.saturating_mul(k_per_m.len()) > 262_144 {
        return super::recon_advanced::nufft_reconstruct(phantom, k_per_m, kspace);
    }

    // Non-Cartesian density-compensated adjoint: compute `sin_cos(2 pi k . r)` ONCE per
    // `(voxel, sample)` and accumulate across all coils simultaneously (coils-x speedup!).
    reconstruct_adjoint_cpu(phantom, k_per_m, kspace)
}

/// Non-Cartesian / arbitrary-trajectory density-compensated adjoint reconstruction on Apple Silicon
/// Metal GPU (`--features metal`). Falls back cleanly on error only when caller opts out; here
/// requires `--features metal` on macOS.
pub fn reconstruct_adjoint_metal(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    if k_per_m.len() != kspace.len() || kspace.is_empty() {
        return Err(Kind::Usage.error("k_per_m and kspace must be non-empty and equal length"));
    }
    let coils = kspace[0].len();
    if coils == 0 || kspace.iter().any(|row| row.len() != coils) {
        return Err(
            Kind::Usage.error("kspace must have >= 1 coil and uniform coil count per sample")
        );
    }
    let dcf = density_weights(k_per_m, phantom.dims, phantom.fov_m);
    if !dcf.iter().all(|w| w.is_finite()) {
        return Err(Kind::Usage.error("non-finite density compensation weights"));
    }
    let [nx, ny, nz] = phantom.dims;
    let n = phantom.voxel_count();
    let mut vox_pos = Vec::with_capacity(n);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = phantom.voxel_center_m(ix, iy, iz);
                vox_pos.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
            }
        }
    }
    let k_weight: Vec<[f32; 4]> = k_per_m
        .iter()
        .zip(&dcf)
        .map(|(k, &w)| [k[0] as f32, k[1] as f32, k[2] as f32, w as f32])
        .collect();
    let mut ks_flat = Vec::with_capacity(kspace.len() * coils);
    for row in kspace {
        for &[re, im] in row {
            ks_flat.push([re as f32, im as f32]);
        }
    }
    let mut coil_flat = Vec::with_capacity(coils * n);
    if phantom.coil_maps.len() == coils {
        for map in &phantom.coil_maps {
            for &[re, im] in map {
                coil_flat.push([re as f32, im as f32]);
            }
        }
    } else if coils == 1 {
        coil_flat.resize(n, [1.0_f32, 0.0]);
    } else {
        // Without explicit coil maps on multi-coil data, RSS combination is not linear in complex
        // coils; run per-coil on GPU and combine via RSS on CPU.
        let unit = vec![[1.0_f32, 0.0]; n];
        let mut coil_images = Vec::with_capacity(coils);
        for c in 0..coils {
            let single_k: Vec<[f32; 2]> =
                kspace.iter().map(|row| [row[c][0] as f32, row[c][1] as f32]).collect();
            coil_images
                .push(vlab_metal::recon_adjoint_gpu(&vox_pos, &k_weight, &single_k, &unit, 1)?);
        }
        let (magnitude, complex_image) = combine_coils(&coil_images, phantom);
        return Ok(ReconstructedImage {
            method: "adjoint-metal".into(),
            magnitude,
            complex_image,
            g_factor: None,
            residual: None,
            converged: None,
            warnings: Vec::new(),
        });
    }
    let complex_image =
        vlab_metal::recon_adjoint_gpu(&vox_pos, &k_weight, &ks_flat, &coil_flat, coils as u32)?;
    let magnitude: Vec<f64> = complex_image.iter().map(|&[re, im]| re.hypot(im)).collect();
    if !magnitude.iter().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("non-finite Metal reconstructed image"));
    }
    Ok(ReconstructedImage {
        method: "adjoint-metal".into(),
        magnitude,
        complex_image,
        g_factor: None,
        residual: None,
        converged: None,
        warnings: Vec::new(),
    })
}

fn reconstruct_adjoint_cpu(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
) -> Result<ReconstructedImage, Error> {
    let coils = kspace[0].len();
    let n = phantom.voxel_count();
    let dcf = density_weights(k_per_m, phantom.dims, phantom.fov_m);
    if !dcf.iter().all(|w| w.is_finite()) {
        return Err(Kind::Usage.error("non-finite density compensation weights"));
    }
    let [nx, ny, nz] = phantom.dims;
    let mut positions = Vec::with_capacity(n);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                positions.push(phantom.voxel_center_m(ix, iy, iz));
            }
        }
    }
    let mut weighted = Vec::with_capacity(kspace.len() * coils);
    for (row, &w) in kspace.iter().zip(&dcf) {
        for &[re, im] in row {
            weighted.push([re * w, im * w]);
        }
    }
    // Single flat `[voxel * coils + c]` buffer avoids N per-voxel heap allocations.
    let mut flat = vec![[0.0_f64; 2]; n * coils];
    flat.par_chunks_exact_mut(coils).zip(positions.par_iter()).for_each(|(acc, &r)| {
        for (s_idx, k) in k_per_m.iter().enumerate() {
            let turns = k[0] * r[0] + k[1] * r[1] + k[2] * r[2];
            let ang = TAU * (turns - turns.round());
            let (s, co) = ang.sin_cos();
            let base = s_idx * coils;
            for c in 0..coils {
                let yv = weighted[base + c];
                acc[c][0] += yv[0] * co - yv[1] * s;
                acc[c][1] += yv[0] * s + yv[1] * co;
            }
        }
    });
    let mut coil_images = vec![vec![[0.0_f64; 2]; n]; coils];
    for i in 0..n {
        let row = &flat[i * coils..(i + 1) * coils];
        for c in 0..coils {
            coil_images[c][i] = row[c];
        }
    }
    let (magnitude, complex_image) = combine_coils(&coil_images, phantom);
    if !magnitude.iter().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("non-finite reconstructed image"));
    }
    Ok(ReconstructedImage {
        method: "adjoint".into(),
        magnitude,
        complex_image,
        g_factor: None,
        residual: None,
        converged: None,
        warnings: Vec::new(),
    })
}

/// Post-reconstruction **Gradwarp** geometric distortion unwarping and optional Jacobian intensity
/// correction for scanner gradient nonlinearity (`NonlinearFields`).
///
/// For each true voxel centre `r`, evaluates the warped apparent coordinate `r' = nl.phi(r)`,
/// trilinearly resamples `image` at `r'`, and when `jacobian_correction` is true scales by
/// `|det(d phi / d r)|` to restore true spin density under volumetric compression/expansion.
pub fn gradwarp_unwarp(
    image: &[f64],
    phantom: &ImagePhantom,
    nl: &vlab_hardware::nonlinear::NonlinearFields,
    jacobian_correction: bool,
) -> Result<Vec<f64>, Error> {
    phantom.validate()?;
    let [nx, ny, nz] = phantom.dims;
    let n = nx * ny * nz;
    if image.len() != n {
        return Err(Kind::Usage.error("gradwarp_unwarp: image length must match phantom voxels"));
    }
    let d = phantom.voxel_size_m();
    let origin = phantom.voxel_center_m(0, 0, 0);
    let sample_trilinear = |p: [f64; 3]| -> f64 {
        let ux = (p[0] - origin[0]) / d[0];
        let uy = (p[1] - origin[1]) / d[1];
        let uz = if nz == 1 { 0.0 } else { (p[2] - origin[2]) / d[2] };
        if ux < -0.5
            || ux > (nx as f64) - 0.5
            || uy < -0.5
            || uy > (ny as f64) - 0.5
            || (nz > 1 && (uz < -0.5 || uz > (nz as f64) - 0.5))
        {
            return 0.0;
        }
        let clamp_coord = |u: f64, len: usize| -> (usize, usize, f64) {
            if len <= 1 {
                return (0, 0, 0.0);
            }
            let uc = u.clamp(0.0, (len - 1) as f64);
            let i0 = (uc.floor() as usize).min(len - 2);
            (i0, i0 + 1, uc - i0 as f64)
        };
        let (x0, x1, tx) = clamp_coord(ux, nx);
        let (y0, y1, ty) = clamp_coord(uy, ny);
        let (z0, z1, tz) = clamp_coord(uz, nz);
        let mut sum = 0.0;
        for (dz_i, wz) in [(z0, 1.0 - tz), (z1, tz)] {
            for (dy_i, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                for (dx_i, wx) in [(x0, 1.0 - tx), (x1, tx)] {
                    sum += wx * wy * wz * image[(dz_i * ny + dy_i) * nx + dx_i];
                }
            }
        }
        sum
    };
    let mut out = vec![0.0_f64; n];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let r = phantom.voxel_center_m(ix, iy, iz);
                let warped = nl.phi(r);
                let mut val = sample_trilinear(warped);
                if jacobian_correction {
                    // Central-difference Jacobian J = d(phi)/dr.
                    let mut j = [[0.0_f64; 3]; 3];
                    for a in 0..3 {
                        let h = (0.25 * d[a]).max(1e-5);
                        let mut rp = r;
                        let mut rm = r;
                        rp[a] += h;
                        rm[a] -= h;
                        let pp = nl.phi(rp);
                        let pm = nl.phi(rm);
                        let inv_2h = 0.5 / h;
                        for row in 0..3 {
                            j[row][a] = (pp[row] - pm[row]) * inv_2h;
                        }
                    }
                    let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
                        - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
                        + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                    if det.is_finite() {
                        val *= det.abs();
                    }
                }
                out[(iz * ny + iy) * nx + ix] = val;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bluestein_fft_matches_direct_dft_for_arbitrary_sizes() {
        for n in [3usize, 5, 12, 15, 24] {
            let input: Vec<[f64; 2]> =
                (0..n).map(|k| [((k * 7 + 1) as f64).sin(), ((k * 3 + 2) as f64).cos()]).collect();
            for inverse in [false, true] {
                let mut got = input.clone();
                fft_1d(&mut got, inverse);
                let sign = if inverse { 1.0 } else { -1.0 };
                let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
                for (m, gm) in got.iter().enumerate() {
                    let mut want = [0.0; 2];
                    for (k, &xk) in input.iter().enumerate() {
                        let ang = sign * TAU * (k * m) as f64 / n as f64;
                        let (s, c) = ang.sin_cos();
                        want[0] += xk[0] * c - xk[1] * s;
                        want[1] += xk[0] * s + xk[1] * c;
                    }
                    want[0] *= scale;
                    want[1] *= scale;
                    assert!(
                        (gm[0] - want[0]).hypot(gm[1] - want[1]) < 1e-12,
                        "n={n} inv={inverse} m={m}: got={gm:?} want={want:?}"
                    );
                }
                let plan = FftPlan::new(n, inverse);
                let mut planned = input.clone();
                let mut scr = Vec::new();
                plan.run(&mut planned, &mut scr);
                for (a, b) in planned.iter().zip(&got) {
                    assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-13);
                }
            }
        }
    }
}
