use crate::invert::{HelmholtzInversionSpec, MAX_MRE_VOXELS, checked_size, smooth_complex_3d};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::complex::{cnorm2 as c_norm2, csub as c_sub};
use vlab_primitives::error::{Error, Kind};

/// Principal-value phase wrapping into `(-pi, pi]`.
#[inline]
fn wrap_rad(d: f64) -> f64 {
    let w = (d + PI).rem_euclid(TAU) - PI;
    if w <= -PI { w + TAU } else { w }
}

/// Strategy for deciding whether spatial phase unwrapping should be applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnwrapMode {
    /// Unwrap only when masked phase lies in the principal range and exhibits spatial jumps > pi,
    /// leaving already-unwrapped smooth fields untouched (avoids degrading pre-unwrapped data).
    #[default]
    Auto,
    /// Always run weighted 3D least-squares Poisson unwrapping.
    Always,
    /// Never unwrap; return the input phase unchanged together with the wrap diagnostics.
    Never,
}

/// Diagnostics describing spatial phase wraps inside an optional voxel mask.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WrapReport {
    /// Total masked interior neighbor edges inspected across x, y and z.
    pub total_masked_edges: usize,
    /// Masked interior edges with `|phi[j] - phi[i]| > pi`.
    pub wrapped_edges: usize,
    /// Per-axis counts `[x, y, z]` of masked interior edges exceeding `pi`.
    pub wrapped_edges_per_axis: [usize; 3],
    /// Fraction `wrapped_edges / total_masked_edges` (0.0 if no edges).
    pub wrapped_fraction: f64,
    /// Largest absolute neighbor phase jump (rad) inside the mask.
    pub max_abs_diff_rad: f64,
    /// True if any masked voxel already lies outside `[-pi, pi]` (indicating pre-unwrapped data).
    pub outside_principal_range: bool,
    /// True when `UnwrapMode::Auto` considers the field wrapped and in need of unwrapping.
    pub needs_unwrap: bool,
}

/// Configuration for masked, magnitude-weighted 3D least-squares Poisson phase unwrapping.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unwrap3DSpec {
    /// Volume dimensions `[nx, ny, nz]` (supports 2D when `nz == 1`).
    pub dims: [usize; 3],
    /// Whether to unwrap automatically, always, or never (default `Auto`).
    #[serde(default)]
    pub mode: UnwrapMode,
    /// Maximum PCG iterations when a non-uniform mask or weight map is supplied (default `200`).
    #[serde(default = "default_unwrap_max_iter")]
    pub max_iter: usize,
    /// Relative residual stopping tolerance for weighted PCG (default `1e-8`).
    #[serde(default = "default_unwrap_tol")]
    pub tol: f64,
    /// Project the least-squares solution onto the exact congruent phase `psi + 2 pi k` inside
    /// the mask so `exp(i phi) == exp(i psi)` holds to machine precision (default `true`).
    #[serde(default = "default_congruent")]
    pub congruent: bool,
}

fn default_unwrap_max_iter() -> usize {
    200
}
fn default_unwrap_tol() -> f64 {
    1e-8
}
fn default_congruent() -> bool {
    true
}

/// Output of [`unwrap_phase_3d`].
#[derive(Clone, Debug, Serialize)]
pub struct Unwrap3DResult {
    /// Unwrapped (or preserved) phase in radians, row-major `[z][y][x]`; unmasked voxels are `0.0`
    /// when unwrapping ran with a mask.
    pub unwrapped_rad: Vec<f64>,
    /// Pre-unwrap spatial jump diagnostics inside the mask.
    pub wrap_report: WrapReport,
    /// Whether spatial unwrapping was actually executed.
    pub unwrapped_applied: bool,
    /// Number of PCG iterations (1 for unweighted exact DCT solve, 0 if skipped).
    pub iterations: usize,
    /// Final relative residual `||L x - b||_2 / ||b||_2` of the weighted Poisson system.
    pub relative_residual: f64,
    /// What the phase does not settle: parts of the mask that do not touch, or a solve that
    /// stopped before `tol`.
    pub warnings: Vec<String>,
}

fn validate_dims(dims: [usize; 3], len: usize) -> Result<usize, Error> {
    let [nx, ny, nz] = dims;
    let n = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| Kind::Usage.error("unwrap_phase_3d dimensions overflow usize"))?;
    let active_axes = dims.iter().filter(|&&d| d >= 2).count();
    if dims.contains(&0) || active_axes == 0 || n > MAX_MRE_VOXELS || len != n {
        return Err(Kind::Usage.error(
            "unwrap_phase_3d requires non-zero dims with at least one axis >= 2 and matching length",
        ));
    }
    Ok(n)
}

/// Inspect masked interior neighbor differences to detect spatial phase wraps without modifying
/// the input phase.
pub fn detect_phase_wraps(
    phase: &[f64],
    dims: [usize; 3],
    mask: Option<&[bool]>,
) -> Result<WrapReport, Error> {
    let n = validate_dims(dims, phase.len())?;
    if !phase.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("detect_phase_wraps requires finite phase values"));
    }
    if let Some(m) = mask
        && m.len() != n
    {
        return Err(Kind::Usage.error("mask length must match dims product"));
    }
    let [nx, ny, nz] = dims;
    let stride = [1, nx, nx * ny];
    let is_in = |i: usize| mask.is_none_or(|m| m[i]);

    let mut total_masked_edges = 0usize;
    let mut wrapped_edges_per_axis = [0usize; 3];
    let mut max_abs_diff_rad = 0.0_f64;
    let mut outside_principal_range = false;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                if !is_in(i) {
                    continue;
                }
                let p = phase[i];
                if p.abs() > PI + 1e-6 {
                    outside_principal_range = true;
                }
                let coords = [x, y, z];
                for a in 0..3 {
                    if coords[a] + 1 < dims[a] {
                        let j = i + stride[a];
                        if is_in(j) {
                            total_masked_edges += 1;
                            let diff = (phase[j] - p).abs();
                            if diff > max_abs_diff_rad {
                                max_abs_diff_rad = diff;
                            }
                            if diff > PI {
                                wrapped_edges_per_axis[a] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    let wrapped_edges: usize = wrapped_edges_per_axis.iter().sum();
    let wrapped_fraction =
        if total_masked_edges > 0 { wrapped_edges as f64 / total_masked_edges as f64 } else { 0.0 };
    // Principal-range phase with jumps > pi clearly needs unwrapping. Phase already outside
    // [-pi, pi] is already unwrapped (e.g. scanner-unwrapped MRE phase with sparse noise spikes);
    // do not automatically re-wrap and degrade it unless caller sets `UnwrapMode::Always`.
    let needs_unwrap = wrapped_edges > 0 && !outside_principal_range;
    Ok(WrapReport {
        total_masked_edges,
        wrapped_edges,
        wrapped_edges_per_axis,
        wrapped_fraction,
        max_abs_diff_rad,
        outside_principal_range,
        needs_unwrap,
    })
}

/// Reusable separable 1D/3D DCT-II / IDCT-II Poisson preconditioner for arbitrary sizes `n >= 1`.
struct Dct3DPoisson {
    dims: [usize; 3],
    plans_fwd: [Option<vlab_primitives::fft::FftPlan>; 3],
    plans_inv: [Option<vlab_primitives::fft::FftPlan>; 3],
    twiddles: [Vec<[f64; 2]>; 3],
    eig: [Vec<f64>; 3],
    buf: Vec<[f64; 2]>,
    scr: Vec<[f64; 2]>,
    line_in: Vec<f64>,
    line_out: Vec<f64>,
}

impl Dct3DPoisson {
    fn new(dims: [usize; 3]) -> Self {
        let max_d = dims.into_iter().max().unwrap_or(1);
        let plans_fwd = std::array::from_fn(|a| {
            (dims[a] > 1).then(|| vlab_primitives::fft::FftPlan::new(dims[a], false))
        });
        let plans_inv = std::array::from_fn(|a| {
            (dims[a] > 1).then(|| vlab_primitives::fft::FftPlan::new(dims[a], true))
        });
        let twiddles = std::array::from_fn(|a| {
            let len = dims[a];
            (0..len)
                .map(|k| {
                    let (s, c) = (PI * k as f64 / (2.0 * len as f64)).sin_cos();
                    [c, s]
                })
                .collect()
        });
        // Eigenvalues of the positive-semidefinite Neumann Laplacian (-Delta): 2 - 2 cos(pi k / N) >= 0.
        let eig = std::array::from_fn(|a| {
            let len = dims[a];
            (0..len).map(|k| 2.0 - 2.0 * (PI * k as f64 / len as f64).cos()).collect()
        });
        Self {
            dims,
            plans_fwd,
            plans_inv,
            twiddles,
            eig,
            buf: Vec::with_capacity(max_d),
            scr: Vec::new(),
            line_in: vec![0.0; max_d],
            line_out: vec![0.0; max_d],
        }
    }

    fn dct1d(
        v: &[f64],
        plan: &vlab_primitives::fft::FftPlan,
        tw: &[[f64; 2]],
        buf: &mut Vec<[f64; 2]>,
        scr: &mut Vec<[f64; 2]>,
        out: &mut [f64],
    ) {
        let len = v.len();
        buf.resize(len, [0.0; 2]);
        let half = len.div_ceil(2);
        for m in 0..half {
            buf[m] = [v[2 * m], 0.0];
            if 2 * m + 1 < len {
                buf[len - 1 - m] = [v[2 * m + 1], 0.0];
            }
        }
        plan.run(buf, scr);
        for k in 0..len {
            let [yr, yi] = buf[k];
            let [c, s] = tw[k];
            out[k] = c * yr + s * yi;
        }
    }

    fn idct1d(
        v: &[f64],
        plan: &vlab_primitives::fft::FftPlan,
        tw: &[[f64; 2]],
        buf: &mut Vec<[f64; 2]>,
        scr: &mut Vec<[f64; 2]>,
        out: &mut [f64],
    ) {
        let len = v.len();
        buf.resize(len, [0.0; 2]);
        buf[0] = [v[0], 0.0];
        for k in 1..len {
            let [c, s] = tw[k];
            let v2 = 2.0 * v[k];
            buf[k] = [v2 * c, v2 * s];
        }
        plan.run(buf, scr);
        let half = len.div_ceil(2);
        for m in 0..half {
            out[2 * m] = buf[m][0];
            if 2 * m + 1 < len {
                out[2 * m + 1] = buf[len - 1 - m][0];
            }
        }
    }

    /// Solves `(-Delta) out = rhs` with Neumann boundary conditions (zero-mean gauge) in O(N log N).
    fn solve_into(&mut self, rhs: &[f64], out: &mut [f64]) {
        let [nx, ny, nz] = self.dims;
        out.copy_from_slice(rhs);
        // Forward 3D DCT-II along X, Y, Z.
        if let Some(plan) = &self.plans_fwd[0] {
            for z in 0..nz {
                for y in 0..ny {
                    let base = (z * ny + y) * nx;
                    Self::dct1d(
                        &out[base..base + nx],
                        plan,
                        &self.twiddles[0],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..nx],
                    );
                    out[base..base + nx].copy_from_slice(&self.line_out[..nx]);
                }
            }
        }
        if let Some(plan) = &self.plans_fwd[1] {
            for z in 0..nz {
                for x in 0..nx {
                    let z_off = z * ny * nx + x;
                    for y in 0..ny {
                        self.line_in[y] = out[z_off + y * nx];
                    }
                    Self::dct1d(
                        &self.line_in[..ny],
                        plan,
                        &self.twiddles[1],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..ny],
                    );
                    for y in 0..ny {
                        out[z_off + y * nx] = self.line_out[y];
                    }
                }
            }
        }
        if let Some(plan) = &self.plans_fwd[2] {
            let plane = nx * ny;
            for y in 0..ny {
                for x in 0..nx {
                    let xy = y * nx + x;
                    for z in 0..nz {
                        self.line_in[z] = out[z * plane + xy];
                    }
                    Self::dct1d(
                        &self.line_in[..nz],
                        plan,
                        &self.twiddles[2],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..nz],
                    );
                    for z in 0..nz {
                        out[z * plane + xy] = self.line_out[z];
                    }
                }
            }
        }
        // Divide by positive Neumann eigenvalues (zero DC mode).
        for z in 0..nz {
            let lz = self.eig[2][z];
            for y in 0..ny {
                let lyz = self.eig[1][y] + lz;
                let base = (z * ny + y) * nx;
                for x in 0..nx {
                    let lam = self.eig[0][x] + lyz;
                    out[base + x] = if lam > 1e-12 { out[base + x] / lam } else { 0.0 };
                }
            }
        }
        // Inverse 3D IDCT-II along Z, Y, X.
        if let Some(plan) = &self.plans_inv[2] {
            let plane = nx * ny;
            for y in 0..ny {
                for x in 0..nx {
                    let xy = y * nx + x;
                    for z in 0..nz {
                        self.line_in[z] = out[z * plane + xy];
                    }
                    Self::idct1d(
                        &self.line_in[..nz],
                        plan,
                        &self.twiddles[2],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..nz],
                    );
                    for z in 0..nz {
                        out[z * plane + xy] = self.line_out[z];
                    }
                }
            }
        }
        if let Some(plan) = &self.plans_inv[1] {
            for z in 0..nz {
                for x in 0..nx {
                    let z_off = z * ny * nx + x;
                    for y in 0..ny {
                        self.line_in[y] = out[z_off + y * nx];
                    }
                    Self::idct1d(
                        &self.line_in[..ny],
                        plan,
                        &self.twiddles[1],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..ny],
                    );
                    for y in 0..ny {
                        out[z_off + y * nx] = self.line_out[y];
                    }
                }
            }
        }
        if let Some(plan) = &self.plans_inv[0] {
            for z in 0..nz {
                for y in 0..ny {
                    let base = (z * ny + y) * nx;
                    Self::idct1d(
                        &out[base..base + nx],
                        plan,
                        &self.twiddles[0],
                        &mut self.buf,
                        &mut self.scr,
                        &mut self.line_out[..nx],
                    );
                    out[base..base + nx].copy_from_slice(&self.line_out[..nx]);
                }
            }
        }
    }
}

/// Masked and magnitude-weighted 3D least-squares Poisson phase unwrapping (Ghiglia & Romero 1994,
/// 3D DCT-II preconditioned conjugate gradient).
///
/// - Voxels outside `mask` receive zero edge weight so air noise never leaks across boundaries.
/// - In [`UnwrapMode::Auto`], already-unwrapped fields pass through untouched without degradation.
/// - When `mask` and `weights` are uniform, the solver takes a single exact O(N log N) 3D DCT solve.
pub fn unwrap_phase_3d(
    wrapped: &[f64],
    spec: &Unwrap3DSpec,
    mask: Option<&[bool]>,
    weights: Option<&[f64]>,
) -> Result<Unwrap3DResult, Error> {
    let n = validate_dims(spec.dims, wrapped.len())?;
    if !wrapped.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("unwrap_phase_3d requires finite phase values"));
    }
    if spec.max_iter == 0 || !spec.tol.is_finite() || spec.tol <= 0.0 {
        return Err(Kind::Usage.error("unwrap_phase_3d requires max_iter >= 1 and finite tol > 0"));
    }
    if let Some(m) = mask
        && m.len() != n
    {
        return Err(Kind::Usage.error("mask length must match dims product"));
    }
    if let Some(w) = weights
        && (w.len() != n || !w.iter().all(|v| v.is_finite() && *v >= 0.0))
    {
        return Err(Kind::Usage.error("weights must match dims product with finite values >= 0"));
    }

    let wrap_report = detect_phase_wraps(wrapped, spec.dims, mask)?;
    let should_run = match spec.mode {
        UnwrapMode::Never => false,
        UnwrapMode::Auto => wrap_report.needs_unwrap,
        UnwrapMode::Always => true,
    };
    if !should_run {
        return Ok(Unwrap3DResult {
            unwrapped_rad: wrapped.to_vec(),
            wrap_report,
            unwrapped_applied: false,
            iterations: 0,
            relative_residual: 0.0,
            warnings: Vec::new(),
        });
    }

    // Build normalized per-voxel weights in [0, 1] (0 outside mask).
    let mut vw = vec![1.0_f64; n];
    if let Some(w) = weights {
        vw.copy_from_slice(w);
    }
    if let Some(m) = mask {
        for (slot, &ok) in vw.iter_mut().zip(m) {
            if !ok {
                *slot = 0.0;
            }
        }
    }
    let w_max = vw.iter().copied().fold(0.0_f64, f64::max);
    if w_max <= 0.0 {
        return Ok(Unwrap3DResult {
            unwrapped_rad: vec![0.0; n],
            wrap_report,
            unwrapped_applied: false,
            iterations: 0,
            relative_residual: 0.0,
            warnings: Vec::new(),
        });
    }
    let inv_wmax = 1.0 / w_max;
    let mut uniform = true;
    for slot in &mut vw {
        *slot *= inv_wmax;
        if (*slot - 1.0).abs() > 1e-12 {
            uniform = false;
        }
    }

    let [nx, ny, nz] = spec.dims;
    let stride = [1, nx, nx * ny];

    // Assemble weighted RHS b_i = sum_{j ~ i} w_ij * wrap(psi_i - psi_j).
    let mut rhs = vec![0.0_f64; n];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                let wi = vw[i];
                if wi <= 0.0 {
                    continue;
                }
                let pi = wrapped[i];
                let coords = [x, y, z];
                for a in 0..3 {
                    if coords[a] + 1 < spec.dims[a] {
                        let j = i + stride[a];
                        let w_edge = wi.min(vw[j]);
                        if w_edge > 0.0 {
                            let d = w_edge * wrap_rad(pi - wrapped[j]);
                            rhs[i] += d;
                            rhs[j] -= d;
                        }
                    }
                }
            }
        }
    }

    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut phi = vec![0.0_f64; n];
    let mut iterations = 0usize;
    let mut relative_residual = 0.0_f64;

    if b_norm > 1e-30 {
        let mut dct = Dct3DPoisson::new(spec.dims);
        if uniform {
            dct.solve_into(&rhs, &mut phi);
            iterations = 1;
            relative_residual = 0.0;
        } else {
            // Weighted 3D Laplacian operator: (L p)_i = sum_{j ~ i} w_ij * (p_i - p_j).
            let apply_l = |p: &[f64], out: &mut [f64]| {
                out.fill(0.0);
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let i = (z * ny + y) * nx + x;
                            let wi = vw[i];
                            if wi <= 0.0 {
                                continue;
                            }
                            let pi = p[i];
                            let coords = [x, y, z];
                            for a in 0..3 {
                                if coords[a] + 1 < spec.dims[a] {
                                    let j = i + stride[a];
                                    let w_edge = wi.min(vw[j]);
                                    if w_edge > 0.0 {
                                        let flux = w_edge * (pi - p[j]);
                                        out[i] += flux;
                                        out[j] -= flux;
                                    }
                                }
                            }
                        }
                    }
                }
            };

            let mut r = rhs.clone();
            let mut z_vec = vec![0.0_f64; n];
            let mut p = vec![0.0_f64; n];
            let mut ap = vec![0.0_f64; n];
            let mut rz_old = 0.0_f64;
            relative_residual = 1.0;

            for iter in 0..spec.max_iter {
                iterations = iter + 1;
                dct.solve_into(&r, &mut z_vec);
                let rz: f64 = r.iter().zip(&z_vec).map(|(ri, zi)| ri * zi).sum();
                if !rz.is_finite() || rz <= 1e-30 {
                    break;
                }
                if iter == 0 {
                    p.copy_from_slice(&z_vec);
                } else {
                    let beta = rz / rz_old;
                    for (pi, &zi) in p.iter_mut().zip(&z_vec) {
                        *pi = zi + beta * *pi;
                    }
                }
                apply_l(&p, &mut ap);
                let pap: f64 = p.iter().zip(&ap).map(|(pi, api)| pi * api).sum();
                if !pap.is_finite() || pap <= 1e-30 {
                    break;
                }
                let alpha = rz / pap;
                let mut r_sq = 0.0_f64;
                for i in 0..n {
                    phi[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    r_sq += r[i] * r[i];
                }
                relative_residual = r_sq.sqrt() / b_norm;
                if relative_residual <= spec.tol {
                    break;
                }
                rz_old = rz;
            }
        }
    }

    // Align global offset to the highest-weight masked voxel so congruence mod 2 pi holds cleanly.
    // Among equal weights the first voxel counts: `max_by` keeps the last, hence `rev`.
    let anchor =
        vw.iter().enumerate().rev().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(idx, _)| idx);
    let shift = wrapped[anchor] - phi[anchor];
    for i in 0..n {
        if vw[i] <= 0.0 {
            phi[i] = 0.0;
        } else {
            let shifted = phi[i] + shift;
            phi[i] = if spec.congruent {
                let turns = ((shifted - wrapped[i]) / TAU).round();
                wrapped[i] + TAU * turns
            } else {
                shifted
            };
        }
    }

    let mut warnings = Vec::new();
    if relative_residual > spec.tol {
        warnings.push(format!(
            "unwrapping stopped after {iterations} iterations at a residual of \
             {relative_residual:.1e}, above tol = {:.1e}: raise max_iter",
            spec.tol
        ));
    }
    let parts = if uniform { Vec::new() } else { connected_parts(&vw, spec.dims) };
    if parts.len() > 1 {
        let largest = parts.iter().copied().max().unwrap_or(0);
        warnings.push(format!(
            "the mask has {} parts that do not touch ({} voxels outside the largest): the phase \
             difference between them is known only up to whole turns",
            parts.len(),
            parts.iter().sum::<usize>() - largest
        ));
    }
    Ok(Unwrap3DResult {
        unwrapped_rad: phi,
        wrap_report,
        unwrapped_applied: true,
        iterations,
        relative_residual,
        warnings,
    })
}

/// The number of voxels in each part of the region with a weight above zero; voxels that share a
/// face belong to one part.
fn connected_parts(weight: &[f64], dims: [usize; 3]) -> Vec<usize> {
    let stride = [1, dims[0], dims[0] * dims[1]];
    let mut seen = vec![false; weight.len()];
    let (mut parts, mut open) = (Vec::new(), Vec::new());
    for start in 0..weight.len() {
        if seen[start] || weight[start] <= 0.0 {
            continue;
        }
        seen[start] = true;
        open.push(start);
        let mut size = 0;
        while let Some(i) = open.pop() {
            size += 1;
            for (&step, &len) in stride.iter().zip(&dims) {
                let at = i / step % len;
                let before = (at > 0).then(|| i - step);
                let after = (at + 1 < len).then(|| i + step);
                for j in before.into_iter().chain(after) {
                    if !seen[j] && weight[j] > 0.0 {
                        seen[j] = true;
                        open.push(j);
                    }
                }
            }
        }
        parts.push(size);
    }
    parts
}

/// 2D least-squares Poisson spatial phase unwrapping (`wrapped in [-pi, pi] -> continuous phase`)
/// via exact Neumann-boundary discrete cosine transform (Ghiglia & Romero 1994).
pub fn unwrap_phase_2d(wrapped: &[f64], nx: usize, ny: usize) -> Result<Vec<f64>, Error> {
    let n = nx
        .checked_mul(ny)
        .ok_or_else(|| Kind::Usage.error("unwrap_phase_2d dimensions overflow usize"))?;
    if nx < 2 || ny < 2 || wrapped.len() != n || !wrapped.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("unwrap_phase_2d requires nx >= 2, ny >= 2 and finite data"));
    }
    let spec = Unwrap3DSpec {
        dims: [nx, ny, 1],
        mode: UnwrapMode::Always,
        max_iter: 1,
        tol: 1e-12,
        congruent: false,
    };
    Ok(unwrap_phase_3d(wrapped, &spec, None, None)?.unwrapped_rad)
}

/// Multi-frequency **k-MDEV** wavenumber shear-wave speed inversion (`c_s(r)` in m/s;
/// Tzschätzsch et al. 2016, Med. Image Anal. 30:1-10):
/// estimates local wavenumber `k_f(r) = ||Im(U* grad U) / |U|^2||` at each vibration frequency `f`
/// using first-order derivatives (no Laplacian erosion or 2nd-derivative noise blow-up) and forms
/// the amplitude-weighted shear-wave speed `c(r) = (sum_f w_f * omega_f / k_f) / sum_f w_f`
/// (`G_eff ~= rho * c^2`).
pub fn kmdev_inversion(
    specs: &[HelmholtzInversionSpec],
    waves: &[&[[f64; 2]]],
    mask: Option<&[bool]>,
) -> Result<Vec<f64>, Error> {
    if specs.is_empty() || specs.len() != waves.len() {
        return Err(
            Kind::Usage.error("kmdev_inversion requires non-empty matching specs and waves")
        );
    }
    let dims = specs[0].dims;
    let voxel_m = specs[0].voxel_m;
    let n = checked_size(&specs[0], waves[0].len(), mask)?;
    for (s, w) in specs.iter().zip(waves) {
        if s.dims != dims || s.voxel_m != voxel_m {
            return Err(Kind::Usage
                .error("kmdev_inversion requires uniform dims and voxel_m across frequencies"));
        }
        checked_size(s, w.len(), mask)?;
    }
    let [nx, ny, _nz] = dims;
    let step = [1, nx, nx * ny];
    let ok = mask.map_or_else(|| vec![true; n], <[bool]>::to_vec);
    let mut num = vec![0.0_f64; n];
    let mut den = vec![0.0_f64; n];

    for (spec, &wave) in specs.iter().zip(waves) {
        let omega = TAU * spec.freq_hz;
        let sm = smooth_complex_3d(wave, dims, dims.map(|d| d > 1), spec.smooth_sigma_vox);
        for idx in 0..n {
            if !ok[idx] {
                continue;
            }
            let u = sm[idx];
            let u2 = c_norm2(u);
            if u2 <= 1e-30 {
                continue;
            }
            let at = [idx % nx, idx / nx % ny, idx / (nx * ny)];
            let mut k2 = 0.0_f64;
            for a in 0..3 {
                if dims[a] <= 1 {
                    continue;
                }
                // Mask-aware one-sided differences at mask boundaries prevent cortical erosion!
                let has_prev = at[a] > 0 && ok[idx - step[a]];
                let has_next = at[a] + 1 < dims[a] && ok[idx + step[a]];
                let du = if has_prev && has_next {
                    c_sub(sm[idx + step[a]], sm[idx - step[a]]).map(|v| v / (2.0 * voxel_m[a]))
                } else if has_next {
                    c_sub(sm[idx + step[a]], u).map(|v| v / voxel_m[a])
                } else if has_prev {
                    c_sub(u, sm[idx - step[a]]).map(|v| v / voxel_m[a])
                } else {
                    [0.0, 0.0]
                };
                // Im(conj(u) * du) / |u|^2 = (u_re * du_im - u_im * du_re) / |u|^2
                let ka = (u[0] * du[1] - u[1] * du[0]) / u2;
                k2 += ka * ka;
            }
            let k_mag = k2.sqrt();
            if k_mag > 1e-9 && k_mag.is_finite() {
                let w = u2.sqrt();
                num[idx] += w * (omega / k_mag);
                den[idx] += w;
            }
        }
    }
    Ok(num.into_iter().zip(den).map(|(a, b)| if b > 1e-30 { a / b } else { 0.0 }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_3d_unwrap_blocks_air_noise_that_corrupts_unweighted_2d() {
        let dims = [16, 16, 6];
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let mut mask = vec![false; n];
        let mut truth = vec![0.0_f64; n];
        let mut wrapped = vec![0.0_f64; n];
        let mut seed = 12345_u64;
        let mut rand_phase = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * TAU
        };
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = (z * ny + y) * nx + x;
                    let dx = x as f64 - 7.5;
                    let dy = y as f64 - 7.5;
                    let inside = dx * dx + dy * dy <= 5.5 * 5.5;
                    mask[i] = inside;
                    if inside {
                        // Smooth 3D field spanning > 3 full turns across x, y and z.
                        let phi = 0.7 * dx + 0.55 * dy + 1.15 * z as f64;
                        truth[i] = phi;
                        wrapped[i] = wrap_rad(phi);
                    } else {
                        // Pure random air noise outside phantom.
                        wrapped[i] = rand_phase();
                    }
                }
            }
        }

        // Regression proof: unweighted 2D DCT on slice z=2 suffers large air-noise leakage.
        let z2_start = 2 * nx * ny;
        let z2_end = z2_start + nx * ny;
        let naive_2d = unwrap_phase_2d(&wrapped[z2_start..z2_end], nx, ny).unwrap();
        let mut naive_err = 0.0_f64;
        let mut shift_2d = None;
        for idx in 0..(nx * ny) {
            if mask[z2_start + idx] {
                let s = *shift_2d.get_or_insert(truth[z2_start + idx] - naive_2d[idx]);
                naive_err = naive_err.max((naive_2d[idx] + s - truth[z2_start + idx]).abs());
            }
        }
        assert!(
            naive_err > 1.0,
            "expected air noise to corrupt unweighted 2D unwrap, got {naive_err}"
        );

        // Masked 3D DCT-PCG unwrapping recovers exact continuous phase across all 6 slices.
        let spec = Unwrap3DSpec {
            dims,
            mode: UnwrapMode::Auto,
            max_iter: 200,
            tol: 1e-8,
            congruent: true,
        };
        let res = unwrap_phase_3d(&wrapped, &spec, Some(&mask), None).unwrap();
        assert!(res.wrap_report.needs_unwrap);
        assert!(res.unwrapped_applied);
        assert!(res.relative_residual <= 1e-8, "residual {}", res.relative_residual);

        let anchor = mask.iter().position(|&m| m).unwrap();
        let shift = truth[anchor] - res.unwrapped_rad[anchor];
        let mut max_err = 0.0_f64;
        for i in 0..n {
            if mask[i] {
                max_err = max_err.max((res.unwrapped_rad[i] + shift - truth[i]).abs());
            } else {
                assert_eq!(res.unwrapped_rad[i], 0.0);
            }
        }
        assert!(max_err < 1e-11, "masked 3D unwrap error {max_err}");
    }

    #[test]
    fn auto_mode_preserves_pre_unwrapped_field_without_degradation() {
        let dims = [10, 10, 4];
        let n = dims.iter().product();
        let mut pre_unwrapped = vec![0.0_f64; n];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = (z * dims[1] + y) * dims[0] + x;
                    // Already unwrapped phase extending to ~11 rad (> pi).
                    pre_unwrapped[i] = 0.6 * x as f64 + 0.5 * y as f64 + 0.4 * z as f64;
                }
            }
        }
        // Even with an isolated noise spike > pi (as in open_mre3), Auto leaves pre-unwrapped data intact.
        pre_unwrapped[55] += 3.5;
        let spec = Unwrap3DSpec {
            dims,
            mode: UnwrapMode::Auto,
            max_iter: 100,
            tol: 1e-8,
            congruent: true,
        };
        let res = unwrap_phase_3d(&pre_unwrapped, &spec, None, None).unwrap();
        assert!(res.wrap_report.outside_principal_range);
        assert!(!res.wrap_report.needs_unwrap);
        assert!(!res.unwrapped_applied);
        assert_eq!(res.iterations, 0);
        assert_eq!(res.unwrapped_rad, pre_unwrapped);
    }

    #[test]
    fn weighted_unwrap_downweights_low_snr_corrupted_voxel() {
        let dims = [12, 12, 1];
        let n = 144;
        let mut truth = vec![0.0; n];
        let mut wrapped = vec![0.0; n];
        let mut weights = vec![1.0; n];
        for y in 0..12 {
            for x in 0..12 {
                let i = y * 12 + x;
                let phi = 0.85 * x as f64 + 0.7 * y as f64;
                truth[i] = phi;
                wrapped[i] = wrap_rad(phi);
            }
        }
        // Corrupt center voxel with low magnitude weight.
        let bad = 6 * 12 + 6;
        wrapped[bad] = wrap_rad(truth[bad] + 2.5);
        weights[bad] = 0.0;
        let spec = Unwrap3DSpec {
            dims,
            mode: UnwrapMode::Always,
            max_iter: 200,
            tol: 1e-8,
            congruent: true,
        };
        let res = unwrap_phase_3d(&wrapped, &spec, None, Some(&weights)).unwrap();
        let shift = truth[0] - res.unwrapped_rad[0];
        for i in 0..n {
            if i != bad {
                assert!(
                    (res.unwrapped_rad[i] + shift - truth[i]).abs() < 1e-11,
                    "voxel {i} leaked error"
                );
            }
        }
    }

    #[test]
    fn unwrap_3d_rejects_adversarial_inputs_without_panic() {
        let spec = Unwrap3DSpec {
            dims: [4, 4, 2],
            mode: UnwrapMode::Auto,
            max_iter: 50,
            tol: 1e-8,
            congruent: true,
        };
        assert!(unwrap_phase_3d(&[f64::NAN; 32], &spec, None, None).is_err());
        assert!(unwrap_phase_3d(&[0.0; 31], &spec, None, None).is_err());
        assert!(unwrap_phase_3d(&[0.0; 32], &spec, Some(&[true; 10]), None).is_err());
        assert!(unwrap_phase_3d(&[0.0; 32], &spec, None, Some(&[-1.0; 32])).is_err());
        let bad_dims = Unwrap3DSpec { dims: [1, 1, 1], ..spec.clone() };
        assert!(unwrap_phase_3d(&[0.0], &bad_dims, None, None).is_err());
        let bad_tol = Unwrap3DSpec { tol: 0.0, ..spec };
        assert!(unwrap_phase_3d(&[0.0; 32], &bad_tol, None, None).is_err());
    }

    #[test]
    fn a_phase_that_the_data_do_not_settle_comes_with_a_warning() {
        // Two islands with one empty column between them, 4 pi apart. The islands themselves come
        // out right, the difference does not: until now nothing said so.
        let dims = [17, 8, 1];
        let truth: Vec<f64> = (0..17 * 8)
            .map(|i| {
                let x = i % 17;
                0.9 * x as f64 + if x > 8 { 4.0 * PI } else { 0.0 }
            })
            .collect();
        let wrapped: Vec<f64> = truth.iter().map(|&v| super::wrap_rad(v)).collect();
        let mask: Vec<bool> = (0..17 * 8).map(|i| i % 17 != 8).collect();
        let mut spec = Unwrap3DSpec {
            dims,
            mode: UnwrapMode::Always,
            max_iter: 200,
            tol: 1e-8,
            congruent: true,
        };
        let res = unwrap_phase_3d(&wrapped, &spec, Some(&mask), None).unwrap();
        for side in [0, 9] {
            for x in 0..8 {
                let d = res.unwrapped_rad[side + x] - res.unwrapped_rad[side];
                assert!((d - 0.9 * x as f64).abs() < 1e-9, "{side} {x}: {d}");
            }
        }
        assert!((res.unwrapped_rad[9] - res.unwrapped_rad[0] - truth[9]).abs() > 1.0);
        assert_eq!(res.warnings.len(), 1, "{:?}", res.warnings);
        assert!(res.warnings[0].contains("2 parts") && res.warnings[0].contains("64 voxels"));

        // One part, enough iterations: nothing to say. One iteration only: not solved.
        let hole: Vec<bool> = (0..17 * 8).map(|i| !(20..28).contains(&i)).collect();
        let res = unwrap_phase_3d(&wrapped, &spec, Some(&hole), None).unwrap();
        assert!(res.warnings.is_empty(), "{:?}", res.warnings);
        spec.max_iter = 1;
        let res = unwrap_phase_3d(&wrapped, &spec, Some(&hole), None).unwrap();
        assert!(res.relative_residual > spec.tol);
        assert!(res.warnings.len() == 1 && res.warnings[0].contains("max_iter"));
    }
}
