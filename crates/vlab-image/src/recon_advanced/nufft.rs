use super::check_kspace_inputs;
use crate::{
    ImagePhantom,
    density::density_weights,
    recon::{ReconstructedImage, combine_coils_pub},
};
use rayon::prelude::*;
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::fft::FftPlan;

const MAX_NUFFT_GRID: usize = 16_777_216;

/// Modified Bessel function of the first kind `I_0(x)` (Abramowitz & Stegun 9.8.1/9.8.2, `< 1e-7`).
#[inline]
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.75 {
        let t = (ax / 3.75).powi(2);
        1.0 + t
            * (3.515_622_9
                + t * (3.089_942_4
                    + t * (1.206_749_2 + t * (0.265_973_2 + t * (0.036_076_8 + t * 0.004_581_3)))))
    } else {
        let t = 3.75 / ax;
        (ax.exp() / ax.sqrt())
            * (0.398_942_28
                + t * (0.013_285_92
                    + t * (0.002_253_19
                        + t * (-0.001_575_65
                            + t * (0.009_162_81
                                + t * (-0.020_577_06
                                    + t * (0.026_355_37
                                        + t * (-0.016_476_33 + t * 0.003_923_77))))))))
    }
}

/// 1D Kaiser-Bessel kernel value for offset `u` in `[-half_w, half_w]`.
#[inline]
fn kb_kernel(u: f64, half_w: f64, beta: f64, inv_i0: f64) -> f64 {
    let r = u / half_w;
    if !r.is_finite() || r.abs() >= 1.0 {
        return 0.0;
    }
    bessel_i0(beta * (1.0 - r * r).sqrt()) * inv_i0
}

/// 1D analytical Fourier transform of the Kaiser-Bessel window (for exact deapodization).
#[inline]
fn kb_rolloff(x_norm: f64, width: f64, beta: f64) -> f64 {
    // x_norm = (i - n/2) / n_over in [-0.25, 0.25] for 2x oversampling
    let a = PI * width * x_norm;
    let diff = beta * beta - a * a;
    if diff > 1e-12 {
        let s = diff.sqrt();
        s.sinh() / s
    } else if diff < -1e-12 {
        let s = (-diff).sqrt();
        s.sin() / s
    } else {
        1.0
    }
}

/// Reusable scratch buffers for zero-allocation repeated `NufftPlan` calls inside CG loops.
pub struct NufftScratch {
    grid: Vec<[f64; 2]>,
    tmp: Vec<[f64; 2]>,
    col: Vec<[f64; 2]>,
    scr: Vec<[f64; 2]>,
}

impl NufftScratch {
    pub fn for_plan(plan: &NufftPlan) -> Self {
        let [ox, oy, oz] = plan.odims;
        let max_dim = ox.max(oy).max(oz);
        Self {
            grid: vec![[0.0_f64; 2]; ox * oy * oz],
            tmp: Vec::with_capacity(max_dim),
            col: vec![[0.0_f64; 2]; oy.max(oz)],
            scr: Vec::new(),
        }
    }
}

/// Precomputed 2D/3D Kaiser-Bessel NUFFT plan (`2x` oversampling, width `W = 4`) with hoisted
/// 1D FFT plans for zero-allocation repeated forward/adjoint evaluations in CG loops.
/// Exact linear adjoint pair: `<nufft_forward(x), y> == <x, nufft_adjoint(y)>` to `< 1e-12`.
pub struct NufftPlan {
    dims: [usize; 3],
    odims: [usize; 3],
    fwd_plans: [FftPlan; 3],
    inv_plans: [FftPlan; 3],
    /// Precomputed separable deapodization (rolloff) factor per output voxel.
    deap: Vec<f64>,
    /// Precomputed sparse interpolation indices & weights per k-space sample.
    /// Each sample has `taps_per_sample` `(grid_idx, weight)` entries stored flat.
    taps_per_sample: usize,
    sample_indices: Vec<usize>,
    sample_weights: Vec<f64>,
    n_samples: usize,
}

impl NufftPlan {
    /// Build a Kaiser-Bessel NUFFT plan for trajectory `k_per_m` on `dims` / `fov_m`.
    pub fn new(k_per_m: &[[f64; 3]], dims: [usize; 3], fov_m: [f64; 3]) -> Result<Self, Error> {
        if dims.contains(&0)
            || k_per_m.is_empty()
            || !fov_m.iter().all(|v| v.is_finite() && *v > 0.0)
            || !k_per_m.iter().flatten().all(|v| v.is_finite())
        {
            return Err(Kind::Usage
                .error("NufftPlan requires finite non-empty k_per_m, dims >= 1, and fov_m > 0"));
        }
        let os = 2usize;
        let odims = [
            if dims[0] > 1 { dims[0].saturating_mul(os) } else { 1 },
            if dims[1] > 1 { dims[1].saturating_mul(os) } else { 1 },
            if dims[2] > 1 { dims[2].saturating_mul(os) } else { 1 },
        ];
        if odims[0].saturating_mul(odims[1]).saturating_mul(odims[2]) > MAX_NUFFT_GRID {
            return Err(
                Kind::Refused.error("NUFFT oversampled grid exceeds 16M-voxel memory limit")
            );
        }
        let width = 4.0_f64;
        let half_w = 0.5 * width;
        // Beatty 2005 optimal beta for alpha = 2, W = 4:
        let beta = PI * ((width / 2.0) * (width / 2.0) * (1.5 * 1.5) - 0.8).sqrt();
        let inv_i0 = 1.0 / bessel_i0(beta);

        // Separable exact deapodization factor for each voxel in `dims`.
        let [nx, ny, nz] = dims;
        let [ox, oy, oz] = odims;
        let rx: Vec<f64> = (0..nx)
            .map(|i| {
                if nx == 1 {
                    1.0
                } else {
                    1.0 / kb_rolloff((i as f64 - (nx / 2) as f64) / ox as f64, width, beta)
                }
            })
            .collect();
        let ry: Vec<f64> = (0..ny)
            .map(|i| {
                if ny == 1 {
                    1.0
                } else {
                    1.0 / kb_rolloff((i as f64 - (ny / 2) as f64) / oy as f64, width, beta)
                }
            })
            .collect();
        let rz: Vec<f64> = (0..nz)
            .map(|i| {
                if nz == 1 {
                    1.0
                } else {
                    1.0 / kb_rolloff((i as f64 - (nz / 2) as f64) / oz as f64, width, beta)
                }
            })
            .collect();
        // Match centred IFFT normalization (which divides by ox*oy*oz) and kernel integral.
        let k0_scale = {
            let mut sx = 0.0;
            for d in -2..=2 {
                sx += kb_kernel(d as f64, half_w, beta, inv_i0);
            }
            let c0 = kb_rolloff(0.0, width, beta);
            let factor_1d = |n: usize, on: usize| if n > 1 { (on as f64 / sx) * c0 } else { 1.0 };
            factor_1d(nx, ox) * factor_1d(ny, oy) * factor_1d(nz, oz)
        };
        let mut deap = Vec::with_capacity(nx * ny * nz);
        for &fz in &rz {
            for &fy in &ry {
                for &fx in &rx {
                    deap.push(fx * fy * fz * k0_scale);
                }
            }
        }

        let tx_len = if nx > 1 { 4usize } else { 1 };
        let ty_len = if ny > 1 { 4usize } else { 1 };
        let tz_len = if nz > 1 { 4usize } else { 1 };
        let taps_per_sample = tx_len * ty_len * tz_len;
        let n_samples = k_per_m.len();
        const MAX_NUFFT_TAPS: usize = 64_000_000;
        let total_taps = n_samples
            .checked_mul(taps_per_sample)
            .filter(|&v| v <= MAX_NUFFT_TAPS)
            .ok_or_else(|| Kind::Refused.error("NUFFT sample taps exceed memory limit"))?;
        let mut sample_indices = Vec::with_capacity(total_taps);
        let mut sample_weights = Vec::with_capacity(total_taps);

        let axis_taps = |ka: f64,
                         fov: f64,
                         n: usize,
                         on: usize,
                         out: &mut [(usize, f64); 4]|
         -> Result<usize, Error> {
            if n == 1 {
                out[0] = (0, 1.0);
                return Ok(1);
            }
            // Wrap into `[0, on)` before casting to `isize` so huge finite `ka * fov` never
            // overflows `isize::MAX`; reject products that already overflow `f64`.
            let raw = ka * fov * (os as f64) + (on / 2) as f64;
            if !raw.is_finite() {
                return Err(Kind::Usage.error("NUFFT k-space coordinate * FOV overflows f64"));
            }
            let pos = raw.rem_euclid(on as f64);
            let base = (pos - half_w).ceil() as isize;
            for (j, slot) in out.iter_mut().enumerate() {
                let g = base + j as isize;
                let w = kb_kernel(pos - g as f64, half_w, beta, inv_i0);
                let gi = g.rem_euclid(on as isize) as usize;
                *slot = (gi, w);
            }
            Ok(4)
        };

        let mut tx = [(0usize, 0.0_f64); 4];
        let mut ty = [(0usize, 0.0_f64); 4];
        let mut tz = [(0usize, 0.0_f64); 4];
        for &k in k_per_m {
            let cx = axis_taps(k[0], fov_m[0], nx, ox, &mut tx)?;
            let cy = axis_taps(k[1], fov_m[1], ny, oy, &mut ty)?;
            let cz = axis_taps(k[2], fov_m[2], nz, oz, &mut tz)?;
            for &(iz, wz) in &tz[..cz] {
                for &(iy, wy) in &ty[..cy] {
                    let row = (iz * oy + iy) * ox;
                    for &(ix, wx) in &tx[..cx] {
                        sample_indices.push(row + ix);
                        sample_weights.push(wx * wy * wz);
                    }
                }
            }
        }

        let fwd_plans = [FftPlan::new(ox, false), FftPlan::new(oy, false), FftPlan::new(oz, false)];
        let inv_plans = [FftPlan::new(ox, true), FftPlan::new(oy, true), FftPlan::new(oz, true)];

        Ok(Self {
            dims,
            odims,
            fwd_plans,
            inv_plans,
            deap,
            taps_per_sample,
            sample_indices,
            sample_weights,
            n_samples,
        })
    }

    fn run_centred_fft(&self, scratch: &mut NufftScratch, inverse: bool) {
        let [ox, oy, oz] = self.odims;
        let plans = if inverse { &self.inv_plans } else { &self.fwd_plans };
        let shift_and_run = |line: &mut [[f64; 2]],
                             plan: &FftPlan,
                             tmp: &mut Vec<[f64; 2]>,
                             scr: &mut Vec<[f64; 2]>| {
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
        };
        if ox > 1 {
            for z in 0..oz {
                for y in 0..oy {
                    let row = &mut scratch.grid[(z * oy + y) * ox..(z * oy + y + 1) * ox];
                    shift_and_run(row, &plans[0], &mut scratch.tmp, &mut scratch.scr);
                }
            }
        }
        if oy > 1 {
            for z in 0..oz {
                for x in 0..ox {
                    for y in 0..oy {
                        scratch.col[y] = scratch.grid[(z * oy + y) * ox + x];
                    }
                    shift_and_run(
                        &mut scratch.col[..oy],
                        &plans[1],
                        &mut scratch.tmp,
                        &mut scratch.scr,
                    );
                    for y in 0..oy {
                        scratch.grid[(z * oy + y) * ox + x] = scratch.col[y];
                    }
                }
            }
        }
        if oz > 1 {
            for y in 0..oy {
                for x in 0..ox {
                    for z in 0..oz {
                        scratch.col[z] = scratch.grid[(z * oy + y) * ox + x];
                    }
                    shift_and_run(
                        &mut scratch.col[..oz],
                        &plans[2],
                        &mut scratch.tmp,
                        &mut scratch.scr,
                    );
                    for z in 0..oz {
                        scratch.grid[(z * oy + y) * ox + x] = scratch.col[z];
                    }
                }
            }
        }
    }

    /// Zero-allocation forward NUFFT `out = A image` using reusable `scratch`.
    pub fn forward_into(
        &self,
        image: &[[f64; 2]],
        out: &mut [[f64; 2]],
        scratch: &mut NufftScratch,
    ) {
        let [nx, ny, nz] = self.dims;
        let [ox, oy, oz] = self.odims;
        scratch.grid.fill([0.0_f64; 2]);
        // Voxel `n / 2` of the image and `o / 2` of the grid both lie at the origin, also for odd `n`.
        let off_x = ox / 2 - nx / 2;
        let off_y = oy / 2 - ny / 2;
        let off_z = oz / 2 - nz / 2;
        let inv_scale = 1.0 / (ox * oy * oz) as f64;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let src = (iz * ny + iy) * nx + ix;
                    let dst = ((iz + off_z) * oy + (iy + off_y)) * ox + (ix + off_x);
                    let d = self.deap[src] * inv_scale;
                    scratch.grid[dst] = [image[src][0] * d, image[src][1] * d];
                }
            }
        }
        self.run_centred_fft(scratch, false);
        let tps = self.taps_per_sample;
        for (m, slot) in out.iter_mut().enumerate().take(self.n_samples) {
            let base = m * tps;
            let mut acc = [0.0_f64; 2];
            for t in 0..tps {
                let g = scratch.grid[self.sample_indices[base + t]];
                let w = self.sample_weights[base + t];
                acc[0] += g[0] * w;
                acc[1] += g[1] * w;
            }
            *slot = acc;
        }
    }

    /// Zero-allocation exact adjoint NUFFT `out = A^H samples` using reusable `scratch`.
    pub fn adjoint_into(
        &self,
        samples: &[[f64; 2]],
        out: &mut [[f64; 2]],
        scratch: &mut NufftScratch,
    ) {
        let [nx, ny, nz] = self.dims;
        let [ox, oy, oz] = self.odims;
        scratch.grid.fill([0.0_f64; 2]);
        let tps = self.taps_per_sample;
        for (m, &y) in samples.iter().enumerate().take(self.n_samples) {
            let base = m * tps;
            for t in 0..tps {
                let idx = self.sample_indices[base + t];
                let w = self.sample_weights[base + t];
                scratch.grid[idx][0] += y[0] * w;
                scratch.grid[idx][1] += y[1] * w;
            }
        }
        self.run_centred_fft(scratch, true);
        let off_x = ox / 2 - nx / 2;
        let off_y = oy / 2 - ny / 2;
        let off_z = oz / 2 - nz / 2;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let dst = (iz * ny + iy) * nx + ix;
                    let src = ((iz + off_z) * oy + (iy + off_y)) * ox + (ix + off_x);
                    let d = self.deap[dst];
                    out[dst] = [scratch.grid[src][0] * d, scratch.grid[src][1] * d];
                }
            }
        }
    }

    /// Forward NUFFT `y = A x` (`image [nx*ny*nz] -> kspace [n_samples]`) in `O(N log N + M)`.
    pub fn forward(&self, image: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut scratch = NufftScratch::for_plan(self);
        let mut out = vec![[0.0_f64; 2]; self.n_samples];
        self.forward_into(image, &mut out, &mut scratch);
        out
    }

    /// Exact adjoint NUFFT `x = A^H y` (`kspace [n_samples] -> image [nx*ny*nz]`) in `O(N log N + M)`.
    pub fn adjoint(&self, samples: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut scratch = NufftScratch::for_plan(self);
        let mut out = vec![[0.0_f64; 2]; self.dims[0] * self.dims[1] * self.dims[2]];
        self.adjoint_into(samples, &mut out, &mut scratch);
        out
    }

    /// Pipe & Menon (1999) iterative density compensation weights `w` in `O(iters * M)`:
    /// `w_{k+1} = w_k / (G G^H w_k)`, normalized so `sum(w) = 1`.
    pub fn pipe_menon_dcf(&self, iters: usize) -> Vec<f64> {
        let [ox, oy, oz] = self.odims;
        let tps = self.taps_per_sample;
        let mut w = vec![1.0_f64; self.n_samples];
        let mut grid = vec![0.0_f64; ox * oy * oz];
        for _ in 0..iters.max(1) {
            grid.fill(0.0);
            for (m, &wm) in w.iter().enumerate() {
                let base = m * tps;
                for t in 0..tps {
                    grid[self.sample_indices[base + t]] += wm * self.sample_weights[base + t];
                }
            }
            for (m, wm) in w.iter_mut().enumerate() {
                let base = m * tps;
                let mut conv = 0.0_f64;
                for t in 0..tps {
                    conv += grid[self.sample_indices[base + t]] * self.sample_weights[base + t];
                }
                if conv > 1e-18 {
                    *wm /= conv;
                }
            }
        }
        let sum: f64 = w.iter().sum();
        let inv = 1.0 / sum.max(1e-30);
        for v in &mut w {
            *v *= inv;
        }
        w
    }
}

/// Fast Kaiser-Bessel NUFFT density-compensated reconstruction (`O(N log N + M)`).
pub fn nufft_reconstruct(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
) -> Result<ReconstructedImage, Error> {
    phantom.validate()?;
    let coils = check_kspace_inputs(k_per_m, kspace, 0.0)?;
    let plan = NufftPlan::new(k_per_m, phantom.dims, phantom.fov_m)?;
    let dcf = density_weights(k_per_m, phantom.dims, phantom.fov_m);
    let n = phantom.voxel_count();
    let coil_images: Vec<Vec<[f64; 2]>> = if coils >= 2 {
        (0..coils)
            .into_par_iter()
            .map_init(
                || (NufftScratch::for_plan(&plan), vec![[0.0; 2]; kspace.len()]),
                |(scratch, weighted), c| {
                    for (dst, (row, &w)) in weighted.iter_mut().zip(kspace.iter().zip(&dcf)) {
                        *dst = [row[c][0] * w, row[c][1] * w];
                    }
                    let mut img = vec![[0.0_f64; 2]; n];
                    plan.adjoint_into(weighted, &mut img, scratch);
                    img
                },
            )
            .collect()
    } else {
        let mut weighted = vec![[0.0; 2]; kspace.len()];
        let mut scratch = NufftScratch::for_plan(&plan);
        for (dst, (row, &w)) in weighted.iter_mut().zip(kspace.iter().zip(&dcf)) {
            *dst = [row[0][0] * w, row[0][1] * w];
        }
        let mut img = vec![[0.0_f64; 2]; n];
        plan.adjoint_into(&weighted, &mut img, &mut scratch);
        vec![img]
    };
    let (magnitude, complex_image) = combine_coils_pub(&coil_images, phantom);
    Ok(ReconstructedImage {
        method: "nufft".into(),
        magnitude,
        complex_image,
        g_factor: None,
        residual: None,
        converged: None,
        warnings: Vec::new(),
    })
}
