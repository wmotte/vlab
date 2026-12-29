use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_hardware::motion::MotionModel;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::{
    cadd as c_add, cdiv_safe as c_div, cmul as c_mul, cnorm2 as c_norm2, csub as c_sub,
};
use vlab_primitives::error::{Error, Kind};

const MAX_HELMHOLTZ_2D_CELLS: usize = 262_144;
/// Largest band matrix for the direct solution of a wave, 256 MiB.
const MAX_BAND_ENTRIES: usize = 1 << 24;

/// Inputs to the heterogeneous 2D viscoelastic Helmholtz forward solver:
/// `div(G*(x, y) grad U(x, y)) + rho * omega^2 U(x, y) = 0`, for motion perpendicular to the plane.
/// The displacement and the shear stress `G* dU/dn` are continuous where the stiffness changes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Helmholtz2DSpec {
    pub nx: usize,
    pub ny: usize,
    pub voxel_m: [f64; 2],
    pub freq_hz: f64,
    pub density_kg_m3: f64,
    /// Per-voxel complex shear modulus `[G', G'']` in Pa (`nx * ny`, x-fastest).
    pub g_star_pa: Vec<[f64; 2]>,
    /// Dirichlet boundary values `[re, im]` in metres (`nx * ny`); boundary cells (`ix == 0`,
    /// `ix == nx-1`, `iy == 0`, `iy == ny-1`) are fixed to these values.
    pub boundary_u_m: Vec<[f64; 2]>,
    #[serde(default = "default_helmholtz_tol")]
    pub tol: f64,
    #[serde(default = "default_helmholtz_max_iter")]
    pub max_iter: usize,
}

fn default_helmholtz_tol() -> f64 {
    1e-9
}

fn default_helmholtz_max_iter() -> usize {
    2000
}

/// Complex 2D scalar displacement wave field solved from a heterogeneous stiffness map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveField2D {
    pub nx: usize,
    pub ny: usize,
    pub voxel_m: [f64; 2],
    pub freq_hz: f64,
    pub u_m: Vec<[f64; 2]>,
    pub iterations: usize,
    pub residual: f64,
    /// Whether the verified unpreconditioned PDE residual met `spec.tol`.
    #[serde(default)]
    pub converged: bool,
    /// Runtime solver convergence and spatial resolution warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl WaveField2D {
    /// Convert this solved 2D complex scalar wave field into a 3D [`MotionModel::WaveField`]
    /// polarized along unit (or scaled) vector `polarization` at trigger phase `phase_rad`.
    pub fn into_motion_model(
        &self,
        origin_m: Vec3,
        slice_thickness_m: f64,
        polarization: Vec3,
        phase_rad: f64,
    ) -> Result<MotionModel, Error> {
        if !slice_thickness_m.is_finite() || slice_thickness_m <= 0.0 {
            return Err(Kind::Usage.error("slice_thickness_m must be finite and > 0"));
        }
        let mut re_m = Vec::with_capacity(self.u_m.len());
        let mut im_m = Vec::with_capacity(self.u_m.len());
        for &[ur, ui] in &self.u_m {
            re_m.push([ur * polarization[0], ur * polarization[1], ur * polarization[2]]);
            im_m.push([ui * polarization[0], ui * polarization[1], ui * polarization[2]]);
        }
        let model = MotionModel::WaveField {
            dims: [self.nx, self.ny, 1],
            origin_m,
            voxel_m: [self.voxel_m[0], self.voxel_m[1], slice_thickness_m],
            freq_hz: self.freq_hz,
            phase_rad,
            re_m,
            im_m,
        };
        model.validate()?;
        Ok(model)
    }
}

/// Inner product `<a, b> = sum conj(a_i) * b_i`.
#[inline]
fn c_dot(a: &[[f64; 2]], b: &[[f64; 2]]) -> [f64; 2] {
    let mut re = 0.0;
    let mut im = 0.0;
    for (x, y) in a.iter().zip(b) {
        re += x[0] * y[0] + x[1] * y[1];
        im += x[0] * y[1] - x[1] * y[0];
    }
    [re, im]
}

/// Triangular factors `L D L^T` of a complex symmetric band matrix, for grids where the iteration
/// stalls. There is no pivoting, so the caller checks the residual.
struct BandFactors {
    /// Number of entries stored per row, the diagonal first.
    width: usize,
    /// `D L^T`, row by row.
    rows: Vec<[f64; 2]>,
}

impl BandFactors {
    fn new(width: usize, mut rows: Vec<[f64; 2]>) -> Self {
        let n_rows = rows.len() / width;
        for k in 0..n_rows {
            let (head, tail) = rows.split_at_mut((k + 1) * width);
            let pivot = &head[k * width..];
            let updates = (width - 1).min(tail.len() / width);
            if updates == 0 {
                continue;
            }
            let active_tail = &mut tail[..updates * width];
            // Only fan out across Rayon when the trailing submatrix update is large enough to
            // amortize fork-join overhead (avoids 10k tiny parallel joins under concurrent tests).
            if width >= 256 && updates >= 128 && width.saturating_mul(updates) >= 65_536 {
                active_tail.par_chunks_exact_mut(width).enumerate().for_each(|(idx, target)| {
                    let i = idx + 1;
                    if pivot[i] == [0.0; 2] {
                        return;
                    }
                    let l = c_div(pivot[i], pivot[0]);
                    for (t, &p) in target.iter_mut().zip(&pivot[i..]) {
                        *t = c_sub(*t, c_mul(l, p));
                    }
                });
            } else {
                for (i, target) in (1..width).zip(active_tail.chunks_exact_mut(width)) {
                    if pivot[i] == [0.0; 2] {
                        continue;
                    }
                    let l = c_div(pivot[i], pivot[0]);
                    for (t, &p) in target.iter_mut().zip(&pivot[i..]) {
                        *t = c_sub(*t, c_mul(l, p));
                    }
                }
            }
        }
        Self { width, rows }
    }

    fn solve(&self, x: &mut [[f64; 2]]) {
        let rows = || self.rows.chunks_exact(self.width).enumerate();
        for (k, row) in rows() {
            let own = c_div(x[k], row[0]);
            for (t, &p) in x[k + 1..].iter_mut().zip(&row[1..]) {
                *t = c_sub(*t, c_mul(p, own));
            }
        }
        for (k, row) in rows().rev() {
            let sum = x[k + 1..]
                .iter()
                .zip(&row[1..])
                .fold([0.0; 2], |sum, (&v, &p)| c_add(sum, c_mul(p, v)));
            x[k] = c_div(c_sub(x[k], sum), row[0]);
        }
    }
}

/// Solve the heterogeneous 2D viscoelastic Helmholtz PDE
/// `div(G* grad U) + rho * omega^2 U = 0` on an `nx x ny` grid with Dirichlet boundary
/// excitation, by finite volumes and Jacobi-preconditioned complex BiCGSTAB. The stiffness on a face
/// is the harmonic mean of its two cells: with the interface halfway, the stress is continuous there.
///
/// Large grids with little damping converge slowly. If the residual does not reach `tol` within
/// `max_iter`, a grid of up to about 250 x 250 is solved directly. Fails with [`Kind::Unsettled`]
/// when that does not reach `tol` either, or when the grid is too large for it.
pub fn solve_helmholtz_2d(spec: &Helmholtz2DSpec) -> Result<WaveField2D, Error> {
    let (nx, ny) = (spec.nx, spec.ny);
    if nx < 3 || ny < 3 {
        return Err(Kind::Usage.error("solve_helmholtz_2d requires nx >= 3 and ny >= 3"));
    }
    let n = nx.checked_mul(ny).ok_or_else(|| Kind::Usage.error("grid size overflow"))?;
    if n > MAX_HELMHOLTZ_2D_CELLS {
        return Err(Kind::Refused.error(format!(
            "solve_helmholtz_2d grid has {n} cells (limit {MAX_HELMHOLTZ_2D_CELLS})"
        )));
    }
    if spec.g_star_pa.len() != n || spec.boundary_u_m.len() != n {
        return Err(Kind::Usage.error("g_star_pa and boundary_u_m lengths must equal nx * ny"));
    }
    if !spec.voxel_m[0].is_finite()
        || spec.voxel_m[0] <= 0.0
        || !spec.voxel_m[1].is_finite()
        || spec.voxel_m[1] <= 0.0
        || !spec.freq_hz.is_finite()
        || spec.freq_hz <= 0.0
        || !spec.density_kg_m3.is_finite()
        || spec.density_kg_m3 <= 0.0
        || !spec.tol.is_finite()
        || spec.tol <= 0.0
        || spec.max_iter == 0
    {
        return Err(Kind::Usage.error("invalid parameters for solve_helmholtz_2d"));
    }
    for &[gp, gpp] in &spec.g_star_pa {
        if !gp.is_finite() || gp <= 0.0 || !gpp.is_finite() || gpp < 0.0 {
            return Err(Kind::Usage.error("g_star_pa requires finite G' > 0 and G'' >= 0"));
        }
    }
    if !spec.boundary_u_m.iter().all(|v| v[0].is_finite() && v[1].is_finite()) {
        return Err(Kind::Usage.error("boundary_u_m must be finite"));
    }

    // Scale interior PDE rows by `cell_area = dx * dy` so interior and Dirichlet rows share units
    // (metres) and relative residual stays scale-invariant at arbitrarily fine voxel spacing.
    let cell_area = spec.voxel_m[0] * spec.voxel_m[1];
    let w_x = cell_area / (spec.voxel_m[0] * spec.voxel_m[0]);
    let w_y = cell_area / (spec.voxel_m[1] * spec.voxel_m[1]);
    let omega = TAU * spec.freq_hz;
    let rho_w2_area = spec.density_kg_m3 * omega * omega * cell_area;

    // The equation is linear: solve for a largest boundary value of one, whatever its unit.
    let on_edge = |i: usize| i < nx || i >= n - nx || i.is_multiple_of(nx) || i % nx == nx - 1;
    let drive = (0..n)
        .filter(|&i| on_edge(i))
        .map(|i| spec.boundary_u_m[i][0].hypot(spec.boundary_u_m[i][1]))
        .fold(0.0, f64::max);
    let scale = if drive > 0.0 { drive } else { 1.0 };

    // Each row is divided by the stiffness of its own cell, so that all rows have the unit of U.
    let mut faces = vec![[[0.0, 0.0]; 4]; n];
    let mut diag = vec![[1.0, 0.0]; n];
    let mut inv_diag = vec![[1.0, 0.0]; n];
    let mut rhs = vec![[0.0, 0.0]; n];
    let diag_floor_sq = 1e-24 * 4.0 * (w_x + w_y) * (w_x + w_y);
    for idx in 0..n {
        if on_edge(idx) {
            rhs[idx] = spec.boundary_u_m[idx].map(|v| v / scale);
            continue;
        }
        let own = spec.g_star_pa[idx];
        let mut d = c_div([rho_w2_area, 0.0], own);
        for (f, (other, w)) in [(idx - 1, w_x), (idx + 1, w_x), (idx - nx, w_y), (idx + nx, w_y)]
            .into_iter()
            .enumerate()
        {
            let next = spec.g_star_pa[other];
            let share = c_div(next.map(|v| 2.0 * w * v), c_add(own, next));
            faces[idx][f] = share;
            d = c_sub(d, share);
        }
        diag[idx] = d;
        // Fall back to identity preconditioner if elastic resonance hits exact zero diagonal.
        if c_norm2(d) > diag_floor_sq {
            inv_diag[idx] = c_div([1.0, 0.0], d);
        }
    }
    let mut x = rhs.clone();

    let apply_a = |v: &[[f64; 2]], out: &mut [[f64; 2]]| {
        // Copy only the Dirichlet boundary edges; interior cells are overwritten below.
        out[..nx].copy_from_slice(&v[..nx]);
        out[n - nx..].copy_from_slice(&v[n - nx..]);
        for iy in 1..(ny - 1) {
            let row_start = iy * nx;
            out[row_start] = v[row_start];
            out[row_start + nx - 1] = v[row_start + nx - 1];
            for idx in row_start + 1..row_start + nx - 1 {
                let f = &faces[idx];
                let along_x = c_add(c_mul(f[0], v[idx - 1]), c_mul(f[1], v[idx + 1]));
                let along_y = c_add(c_mul(f[2], v[idx - nx]), c_mul(f[3], v[idx + nx]));
                out[idx] = c_add(c_mul(diag[idx], v[idx]), c_add(along_x, along_y));
            }
        }
    };

    let mut warnings = Vec::new();
    let max_vox = spec.voxel_m[0].max(spec.voxel_m[1]);
    let mut min_ppw = f64::INFINITY;
    for iy in 1..(ny - 1) {
        for ix in 1..(nx - 1) {
            let [gp, gpp] = spec.g_star_pa[iy * nx + ix];
            let g_abs = gp.hypot(gpp);
            let cs = (2.0 * g_abs * g_abs / (spec.density_kg_m3 * (g_abs + gp))).sqrt();
            min_ppw = min_ppw.min((cs / spec.freq_hz) / max_vox);
        }
    }
    if min_ppw < 8.0 {
        warnings.push(format!(
            "Helmholtz 2D grid has minimum {min_ppw:.2} voxels per shear wavelength (< 8); refine voxel_m to reduce dispersion error"
        ));
    }

    let rhs_norm = c_dot(&rhs, &rhs)[0].sqrt().max(1e-30);
    let mut r = vec![[0.0, 0.0]; n];
    let mut r_hat = vec![[0.0, 0.0]; n];
    let mut p = vec![[0.0, 0.0]; n];
    let mut v = vec![[0.0, 0.0]; n];
    let mut t = vec![[0.0, 0.0]; n];
    let mut y = vec![[0.0, 0.0]; n];
    let mut z = vec![[0.0, 0.0]; n];
    let mut iterations = 0;
    let mut direct: Option<BandFactors> = None;
    let mut corrections = 0;
    // The unknowns inside the edges, counted along the shorter side to keep the band narrow.
    let (short, long) = (nx.min(ny) - 2, nx.max(ny) - 2);
    let inside = |k: usize| {
        let (a, b) = (k % short + 1, k / short + 1);
        if nx <= ny { b * nx + a } else { a * nx + b }
    };
    // Each round starts from the true residual: the one kept up to date drifts away from it.
    let residual = loop {
        apply_a(&x, &mut r);
        for i in 0..n {
            r[i] = c_sub(rhs[i], r[i]);
        }
        let residual = c_dot(&r, &r)[0].sqrt() / rhs_norm;
        if residual <= spec.tol {
            break residual;
        }
        if iterations >= spec.max_iter
            && corrections < 4
            && short * long * (short + 1) <= MAX_BAND_ENTRIES
        {
            if corrections == 0 {
                x.copy_from_slice(&rhs);
                apply_a(&x, &mut v);
                for i in 0..n {
                    r[i] = c_sub(rhs[i], v[i]);
                }
            }
            corrections += 1;
            // Times the stiffness of its own cell every row is symmetric again.
            let factors = direct.get_or_insert_with(|| {
                let mut rows = vec![[0.0, 0.0]; short * long * (short + 1)];
                let (near, far) = if nx <= ny { (1, 3) } else { (3, 1) };
                for (k, row) in rows.chunks_exact_mut(short + 1).enumerate() {
                    let i = inside(k);
                    row[0] = c_mul(diag[i], spec.g_star_pa[i]);
                    if k / short + 1 < long {
                        row[short] = c_mul(faces[i][far], spec.g_star_pa[i]);
                    }
                    if k % short + 1 < short {
                        row[1] = c_add(row[1], c_mul(faces[i][near], spec.g_star_pa[i]));
                    }
                }
                BandFactors::new(short + 1, rows)
            });
            let mut step: Vec<[f64; 2]> =
                (0..short * long).map(|k| c_mul(r[inside(k)], spec.g_star_pa[inside(k)])).collect();
            factors.solve(&mut step);
            for (k, &s) in step.iter().enumerate() {
                x[inside(k)] = c_add(x[inside(k)], s);
            }
            continue;
        }
        if iterations >= spec.max_iter || !residual.is_finite() {
            return Err(Kind::Unsettled.error(format!(
                "the wave did not settle: relative residual {residual:.1e} after {iterations} \
                 iterations, above tol {:.1e}. Raise max_iter, use a smaller grid or more damping",
                spec.tol
            )));
        }
        r_hat.copy_from_slice(&r);
        let r_hat_norm = c_dot(&r_hat, &r_hat)[0].sqrt();
        p.copy_from_slice(&r);
        let mut rho = c_dot(&r_hat, &r);
        while iterations < spec.max_iter {
            iterations += 1;
            for i in 0..n {
                y[i] = c_mul(inv_diag[i], p[i]);
            }
            apply_a(&y, &mut v);
            let alpha = c_div(rho, c_dot(&r_hat, &v));
            for i in 0..n {
                x[i] = c_add(x[i], c_mul(alpha, y[i]));
                r[i] = c_sub(r[i], c_mul(alpha, v[i]));
            }
            if c_dot(&r, &r)[0].sqrt() / rhs_norm <= spec.tol {
                break;
            }
            for i in 0..n {
                z[i] = c_mul(inv_diag[i], r[i]);
            }
            apply_a(&z, &mut t);
            let omega_bi = c_div(c_dot(&t, &r), c_dot(&t, &t));
            for i in 0..n {
                x[i] = c_add(x[i], c_mul(omega_bi, z[i]));
                r[i] = c_sub(r[i], c_mul(omega_bi, t[i]));
            }
            let rho_new = c_dot(&r_hat, &r);
            let left = c_dot(&r, &r)[0].sqrt();
            // Start again when done, or when the first residual has lost its grip on this one.
            if left / rhs_norm <= spec.tol || c_norm2(rho_new).sqrt() <= 1e-12 * left * r_hat_norm {
                break;
            }
            let beta = c_mul(c_div(rho_new, rho), c_div(alpha, omega_bi));
            for i in 0..n {
                p[i] = c_add(r[i], c_mul(beta, c_sub(p[i], c_mul(omega_bi, v[i]))));
            }
            rho = rho_new;
        }
    };

    Ok(WaveField2D {
        nx,
        ny,
        voxel_m: spec.voxel_m,
        freq_hz: spec.freq_hz,
        u_m: x.iter().map(|u| u.map(|v| v * scale)).collect(),
        iterations,
        residual,
        converged: true,
        warnings,
    })
}
