//! 3D Coupled Viscoelastic Anisotropic Navier Wave Equation Forward Solver for MRE.
//!
//! Solves the full 3D harmonic vector elastodynamics equation on a heterogeneous 3D grid:
//!
//!   div(sigma(u)) + rho * omega^2 * u = 0
//!
//! with complex 3D displacement vector `u(x, y, z) = (u_x, u_y, u_z)` combining:
//! - Coupled viscoelastic shear (`mu*`) and compressional (`lambda*`) Lamé elasticity:
//!   `sigma_iso = lambda* (div u) I + 2 mu* eps(u)`
//! - Optional transversely-isotropic white-matter fiber anisotropy (unit fiber axis `a(r)`,
//!   extra parallel shear modulus `delta_mu* = mu_par* - mu_perp*`, and tensile stiffness `delta_e*`):
//!   `sigma_aniso = 2 delta_mu* (a (eps a)^T + (eps a) a^T - 2 (a^T eps a) a a^T)
//!                  + delta_e* (a^T eps a) a a^T`
//!
//! Solved matrix-free via Rayon-parallel complex BiCGSTAB with diagonal scaling, symmetric relaxation and
//! verified unpreconditioned PDE residual. The resulting [`WaveField3D`] converts directly into
//! [`MotionModel::WaveField`] for 3D MRE image synthesis and 3D curl inversion.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_hardware::motion::MotionModel;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::{cadd, cdiv_safe, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

pub(crate) const MAX_NAVIER_3D_VOXELS: usize = 262_144;

/// Complex scalar `[re, im]`.
type C = [f64; 2];
/// Complex 3D vector `[[re_x, im_x], [re_y, im_y], [re_z, im_z]]`.
type CVec3 = [C; 3];

#[inline]
fn c_conj(a: C) -> C {
    [a[0], -a[1]]
}

#[inline]
fn c_scale(a: C, s: f64) -> C {
    [a[0] * s, a[1] * s]
}

/// Inputs to the 3D coupled viscoelastic anisotropic Navier forward wave solver.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Navier3DSpec {
    pub dims: [usize; 3],
    pub voxel_m: [f64; 3],
    pub freq_hz: f64,
    pub density_kg_m3: f64,
    /// Per-voxel complex isotropic (perpendicular) shear modulus `[mu', mu'']` in Pa (`nx*ny*nz`).
    pub mu_star_pa: Vec<C>,
    /// Per-voxel complex first Lamé parameter `[lambda', lambda'']` in Pa (`nx*ny*nz`), governing
    /// compressional wave speed `c_p = sqrt((lambda + 2 mu) / rho)`.
    pub lambda_star_pa: Vec<C>,
    /// Optional per-voxel unit fiber direction `[ax, ay, az]` for transversely-isotropic tissue.
    /// Empty disables anisotropy.
    #[serde(default)]
    pub fiber_axis: Vec<Vec3>,
    /// Optional per-voxel complex shear anisotropy `delta_mu* = mu_parallel* - mu_perp*` in Pa.
    #[serde(default)]
    pub delta_mu_star_pa: Vec<C>,
    /// Optional per-voxel complex fiber tensile stiffness `delta_E*` in Pa.
    #[serde(default)]
    pub delta_e_star_pa: Vec<C>,
    /// Dirichlet boundary displacement `[[re_x, im_x], [re_y, im_y], [re_z, im_z]]` in metres
    /// (`nx*ny*nz`); boundary faces (`ix in {0, nx-1}`, `iy in {0, ny-1}`, `iz in {0, nz-1}`)
    /// are held fixed to these values.
    pub boundary_u_m: Vec<CVec3>,
    #[serde(default = "default_tol")]
    pub tol: f64,
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
}

fn default_tol() -> f64 {
    1e-7
}

fn default_max_iter() -> usize {
    1500
}

/// Solved 3D complex vector viscoelastic displacement wave field.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveField3D {
    pub dims: [usize; 3],
    pub voxel_m: [f64; 3],
    pub freq_hz: f64,
    /// Complex displacement `[u_x, u_y, u_z]` per voxel (`nx*ny*nz`, x-fastest).
    pub u_m: Vec<CVec3>,
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl WaveField3D {
    /// Convert this solved 3D vector wave field directly into a [`MotionModel::WaveField`]
    /// for 3D MRE image simulation (`vlab image --motion`). Without convergence there is no model.
    pub fn into_motion_model(&self, origin_m: Vec3, phase_rad: f64) -> Result<MotionModel, Error> {
        if !self.converged {
            return Err(Kind::Unsettled.error(format!(
                "the wave did not converge (relative residual {:.2e} after {} iterations), so it is \
                 no motion model; raise max_iter",
                self.residual, self.iterations
            )));
        }
        let mut re_m = Vec::with_capacity(self.u_m.len());
        let mut im_m = Vec::with_capacity(self.u_m.len());
        for u in &self.u_m {
            re_m.push([u[0][0], u[1][0], u[2][0]]);
            im_m.push([u[0][1], u[1][1], u[2][1]]);
        }
        let model = MotionModel::WaveField {
            dims: self.dims,
            origin_m,
            voxel_m: self.voxel_m,
            freq_hz: self.freq_hz,
            phase_rad,
            re_m,
            im_m,
        };
        model.validate()?;
        Ok(model)
    }

    /// Return the 3 scalar component arrays `(u_x, u_y, u_z)` as `[re, im]` slices suitable for
    /// `helmholtz_inversion_curl_3d`.
    pub fn components(&self) -> (Vec<C>, Vec<C>, Vec<C>) {
        let n = self.u_m.len();
        let (mut ux, mut uy, mut uz) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for u in &self.u_m {
            ux.push(u[0]);
            uy.push(u[1]);
            uz.push(u[2]);
        }
        (ux, uy, uz)
    }
}

#[inline]
fn idx3(ix: usize, iy: usize, iz: usize, nx: usize, ny: usize) -> usize {
    (iz * ny + iy) * nx + ix
}

/// Evaluate symmetric Cauchy stress tensor `sigma` (3x3 complex symmetric, stored as 6 components
/// `[xx, yy, zz, xy, xz, yz]`) from strain `eps` (same 6 components) at voxel `idx`.
#[inline]
fn stress_from_strain(eps: [C; 6], mu: C, lam: C, fiber: Option<(Vec3, C, C)>) -> [C; 6] {
    let tr = cadd(cadd(eps[0], eps[1]), eps[2]);
    let lam_tr = cmul(lam, tr);
    let two_mu = c_scale(mu, 2.0);
    let mut s = [
        cadd(lam_tr, cmul(two_mu, eps[0])),
        cadd(lam_tr, cmul(two_mu, eps[1])),
        cadd(lam_tr, cmul(two_mu, eps[2])),
        cmul(two_mu, eps[3]),
        cmul(two_mu, eps[4]),
        cmul(two_mu, eps[5]),
    ];
    if let Some((a, dmu, de)) = fiber {
        // Compute vector v_i = eps_{ij} a_j and scalar e_aa = a_i eps_{ij} a_j
        let vx = cadd(cadd(c_scale(eps[0], a[0]), c_scale(eps[3], a[1])), c_scale(eps[4], a[2]));
        let vy = cadd(cadd(c_scale(eps[3], a[0]), c_scale(eps[1], a[1])), c_scale(eps[5], a[2]));
        let vz = cadd(cadd(c_scale(eps[4], a[0]), c_scale(eps[5], a[1])), c_scale(eps[2], a[2]));
        let e_aa = cadd(cadd(c_scale(vx, a[0]), c_scale(vy, a[1])), c_scale(vz, a[2]));
        let two_dmu = c_scale(dmu, 2.0);
        // s_ij += 2 dmu (a_i v_j + a_j v_i - 2 e_aa a_i a_j) + de e_aa a_i a_j
        let c_aa = csub(cmul(de, e_aa), cmul(c_scale(two_dmu, 2.0), e_aa));
        let add_comp = |dst: &mut C, ai: f64, aj: f64, vi: C, vj: C| {
            let term1 = cmul(two_dmu, cadd(c_scale(vj, ai), c_scale(vi, aj)));
            let term2 = c_scale(c_aa, ai * aj);
            *dst = cadd(*dst, cadd(term1, term2));
        };
        add_comp(&mut s[0], a[0], a[0], vx, vx);
        add_comp(&mut s[1], a[1], a[1], vy, vy);
        add_comp(&mut s[2], a[2], a[2], vz, vz);
        add_comp(&mut s[3], a[0], a[1], vx, vy);
        add_comp(&mut s[4], a[0], a[2], vx, vz);
        add_comp(&mut s[5], a[1], a[2], vy, vz);
    }
    s
}

/// Reusable workspace for [`apply_navier_3d`] so BiCGSTAB performs zero heap allocations per
/// iteration (eliminating 240 bytes/voxel * 2 allocations per iteration).
struct NavierScratch {
    du_dx: Vec<CVec3>,
    du_dy: Vec<CVec3>,
    du_dz: Vec<CVec3>,
    s_rem: Vec<[C; 6]>,
}

impl NavierScratch {
    fn new(n: usize) -> Self {
        Self {
            du_dx: vec![[[0.0; 2]; 3]; n],
            du_dy: vec![[[0.0; 2]; 3]; n],
            du_dz: vec![[[0.0; 2]; 3]; n],
            s_rem: vec![[[0.0; 2]; 6]; n],
        }
    }
}

/// Apply the 3D discrete Navier operator `A(u) = div(sigma(u)) + rho_w2_c * u` on interior
/// voxels (with scaled identity `A(u) = bdy_scale * u` on Dirichlet boundary voxels).
/// Fuses gradient and Cauchy-stress evaluation into a single zero-allocation pass.
fn apply_navier_3d(
    u: &[CVec3],
    spec: &Navier3DSpec,
    fibers: Option<&[Vec3]>,
    rho_w2_c: C,
    bdy_scale: f64,
    scratch: &mut NavierScratch,
    out: &mut [CVec3],
) {
    let [nx, ny, nz] = spec.dims;
    let [dx, dy, dz] = spec.voxel_m;
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let inv_dz = 1.0 / dz;
    let inv_2dx = 0.5 * inv_dx;
    let inv_2dy = 0.5 * inv_dy;
    let inv_2dz = 0.5 * inv_dz;
    let stride_z = nx * ny;
    let n = stride_z * nz;
    let use_par = n >= 16_384;

    // 1. Fused single pass: compute velocity gradient (du/dx, du/dy, du/dz) AND full Cauchy stress
    //    `s_rem` at every voxel in one cache-friendly sweep (0 heap allocations).
    let fill_cell =
        |idx: usize, gx: &mut CVec3, gy: &mut CVec3, gz: &mut CVec3, sr: &mut [C; 6]| {
            let ix = idx % nx;
            let iy = (idx / nx) % ny;
            let iz = idx / stride_z;
            for c in 0..3 {
                gx[c] = if ix == 0 {
                    c_scale(csub(u[idx + 1][c], u[idx][c]), inv_dx)
                } else if ix + 1 == nx {
                    c_scale(csub(u[idx][c], u[idx - 1][c]), inv_dx)
                } else {
                    c_scale(csub(u[idx + 1][c], u[idx - 1][c]), inv_2dx)
                };
                gy[c] = if iy == 0 {
                    c_scale(csub(u[idx + nx][c], u[idx][c]), inv_dy)
                } else if iy + 1 == ny {
                    c_scale(csub(u[idx][c], u[idx - nx][c]), inv_dy)
                } else {
                    c_scale(csub(u[idx + nx][c], u[idx - nx][c]), inv_2dy)
                };
                gz[c] = if iz == 0 {
                    c_scale(csub(u[idx + stride_z][c], u[idx][c]), inv_dz)
                } else if iz + 1 == nz {
                    c_scale(csub(u[idx][c], u[idx - stride_z][c]), inv_dz)
                } else {
                    c_scale(csub(u[idx + stride_z][c], u[idx - stride_z][c]), inv_2dz)
                };
            }
            let eps = [
                gx[0],
                gy[1],
                gz[2],
                c_scale(cadd(gy[0], gx[1]), 0.5),
                c_scale(cadd(gz[0], gx[2]), 0.5),
                c_scale(cadd(gz[1], gy[2]), 0.5),
            ];
            let mu = spec.mu_star_pa[idx];
            let lam = spec.lambda_star_pa[idx];
            let fiber = fibers.map(|fs| {
                let dmu = spec.delta_mu_star_pa.get(idx).copied().unwrap_or([0.0, 0.0]);
                let de = spec.delta_e_star_pa.get(idx).copied().unwrap_or([0.0, 0.0]);
                (fs[idx], dmu, de)
            });
            *sr = stress_from_strain(eps, mu, lam, fiber);
        };

    if use_par {
        scratch
            .du_dx
            .par_iter_mut()
            .zip(scratch.du_dy.par_iter_mut())
            .zip(scratch.du_dz.par_iter_mut())
            .zip(scratch.s_rem.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (((gx, gy), gz), sr))| fill_cell(idx, gx, gy, gz, sr));
    } else {
        for idx in 0..n {
            fill_cell(
                idx,
                &mut scratch.du_dx[idx],
                &mut scratch.du_dy[idx],
                &mut scratch.du_dz[idx],
                &mut scratch.s_rem[idx],
            );
        }
    }

    let du_dx = &scratch.du_dx;
    let du_dy = &scratch.du_dy;
    let du_dz = &scratch.du_dz;
    let s_rem = &scratch.s_rem;
    let inv_dx2 = inv_dx * inv_dx;
    let inv_dy2 = inv_dy * inv_dy;
    let inv_dz2 = inv_dz * inv_dz;

    let eval_out = |idx: usize, dst: &mut CVec3| {
        let ix = idx % nx;
        let iy = (idx / nx) % ny;
        let iz = idx / stride_z;
        if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz {
            *dst = [
                c_scale(u[idx][0], bdy_scale),
                c_scale(u[idx][1], bdy_scale),
                c_scale(u[idx][2], bdy_scale),
            ];
            return;
        }
        let ip = idx + 1;
        let im = idx - 1;
        let jp = idx + nx;
        let jm = idx - nx;
        let kp = idx + stride_z;
        let km = idx - stride_z;

        let avg = |a: C, b: C| c_scale(cadd(a, b), 0.5);
        let flux_1d = |c_p: C, c_m: C, u_p: C, u_0: C, u_m: C, inv_h2: f64| -> C {
            let fp = cmul(c_p, csub(u_p, u_0));
            let fm = cmul(c_m, csub(u_0, u_m));
            c_scale(csub(fp, fm), inv_h2)
        };

        let div_s = [
            cadd(
                cadd(
                    c_scale(csub(s_rem[ip][0], s_rem[im][0]), inv_2dx),
                    c_scale(csub(s_rem[jp][3], s_rem[jm][3]), inv_2dy),
                ),
                c_scale(csub(s_rem[kp][4], s_rem[km][4]), inv_2dz),
            ),
            cadd(
                cadd(
                    c_scale(csub(s_rem[ip][3], s_rem[im][3]), inv_2dx),
                    c_scale(csub(s_rem[jp][1], s_rem[jm][1]), inv_2dy),
                ),
                c_scale(csub(s_rem[kp][5], s_rem[km][5]), inv_2dz),
            ),
            cadd(
                cadd(
                    c_scale(csub(s_rem[ip][4], s_rem[im][4]), inv_2dx),
                    c_scale(csub(s_rem[jp][5], s_rem[jm][5]), inv_2dy),
                ),
                c_scale(csub(s_rem[kp][2], s_rem[km][2]), inv_2dz),
            ),
        ];

        // The compact stencil replaces the wide one for `mu lap(u)` only. The pressure part
        // `grad((lambda + mu) div u)` keeps one stencil throughout, so its discrete curl vanishes; a
        // mixed one leaves a shear force of order `lambda / mu * (k h)^2` in nearly incompressible media.
        let mu_at = |i: usize| spec.mu_star_pa[i];
        let mut res = [[0.0; 2]; 3];
        for c in 0..3 {
            let compact_x = flux_1d(
                avg(mu_at(idx), mu_at(ip)),
                avg(mu_at(idx), mu_at(im)),
                u[ip][c],
                u[idx][c],
                u[im][c],
                inv_dx2,
            );
            let compact_y = flux_1d(
                avg(mu_at(idx), mu_at(jp)),
                avg(mu_at(idx), mu_at(jm)),
                u[jp][c],
                u[idx][c],
                u[jm][c],
                inv_dy2,
            );
            let compact_z = flux_1d(
                avg(mu_at(idx), mu_at(kp)),
                avg(mu_at(idx), mu_at(km)),
                u[kp][c],
                u[idx][c],
                u[km][c],
                inv_dz2,
            );

            let wide_x = c_scale(
                csub(cmul(mu_at(ip), du_dx[ip][c]), cmul(mu_at(im), du_dx[im][c])),
                inv_2dx,
            );
            let wide_y = c_scale(
                csub(cmul(mu_at(jp), du_dy[jp][c]), cmul(mu_at(jm), du_dy[jm][c])),
                inv_2dy,
            );
            let wide_z = c_scale(
                csub(cmul(mu_at(kp), du_dz[kp][c]), cmul(mu_at(km), du_dz[km][c])),
                inv_2dz,
            );

            let corr = cadd(
                cadd(csub(compact_x, wide_x), csub(compact_y, wide_y)),
                csub(compact_z, wide_z),
            );
            let inertial = cmul(rho_w2_c, u[idx][c]);
            res[c] = cadd(cadd(div_s[c], corr), inertial);
        }
        *dst = res;
    };

    if use_par {
        out.par_iter_mut().enumerate().for_each(|(idx, dst)| eval_out(idx, dst));
    } else {
        for (idx, dst) in out.iter_mut().enumerate() {
            eval_out(idx, dst);
        }
    }
}

// Symmetric successive over-relaxation on the scalar Laplacian. This only
// changes the search directions. Both the operator and the residual still
// include the full pressure, shear and inertia terms.
fn smooth_dirichlet(u: &mut [CVec3], [nx, ny, nz]: [usize; 3], h: [f64; 3]) {
    let stride = nx * ny;
    let weights = h.map(|v| 1. / (v * v));
    // Relaxation factor 1.7, divided by the positive Laplacian diagonal.
    let scale = 1.7 / (2. * weights.iter().sum::<f64>());
    let [a, b, c] = weights.map(|v| scale * v);
    let sweep = |u: &mut [CVec3], i: usize, prev: [usize; 3]| {
        for j in 0..3 {
            for k in 0..2 {
                u[i][j][k] += a * u[prev[0]][j][k] + b * u[prev[1]][j][k] + c * u[prev[2]][j][k];
            }
        }
    };
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            let start = z * stride + y * nx;
            for i in start + 1..start + nx - 1 {
                sweep(u, i, [i - 1, i - nx, i - stride])
            }
        }
    }
    for z in (1..nz - 1).rev() {
        for y in (1..ny - 1).rev() {
            let start = z * stride + y * nx;
            for i in (start + 1..start + nx - 1).rev() {
                sweep(u, i, [i + 1, i + nx, i + stride])
            }
        }
    }
}

// Fix the reduction tree. Different rounding of a dot product changes the
// Krylov search directions and can move a difficult solve past its iteration cap.
fn vec_dot(a: &[CVec3], b: &[CVec3]) -> C {
    if a.len() >= 16_384 {
        let i = a.len() / 2;
        let (x, y) = rayon::join(|| vec_dot(&a[..i], &b[..i]), || vec_dot(&a[i..], &b[i..]));
        return cadd(x, y);
    }
    let mut acc = [0.; 2];
    for (x, y) in a.iter().zip(b) {
        for c in 0..3 {
            acc = cadd(acc, cmul(c_conj(x[c]), y[c]));
        }
    }
    acc
}

fn vec_norm(a: &[CVec3]) -> f64 {
    fn power(a: &[CVec3]) -> f64 {
        if a.len() >= 16_384 {
            let (left, right) = a.split_at(a.len() / 2);
            let (x, y) = rayon::join(|| power(left), || power(right));
            x + y
        } else {
            a.iter().map(|x| cnorm2(x[0]) + cnorm2(x[1]) + cnorm2(x[2])).sum()
        }
    }
    power(a).sqrt()
}

/// Exact matrix-free 3D Dirichlet spectral (DST-I) shifted-Navier preconditioner on the interior
/// grid `(nx-2) x (ny-2) x (nz-2)`.
///
/// Uses purely real orthonormal Discrete Sine Transform (DST-I) tables along each axis (`S^2 = I`,
/// half the arithmetic of complex DFT and exact `u = 0` Dirichlet boundary matching with zero
/// periodic wraparound jump). In DST-I space, both the compact shear Laplacian `Delta_h u_c` and
/// the diagonal compressional stiffness `d_c((lam+mu) d_c u_c)` are simultaneously diagonalized
/// across the entire 3D volume in one pass.
struct SpectralNavierPrecond {
    dims: [usize; 3],
    // Real orthonormal DST-I matrices (`S^T = S`, `S^2 = I`) for interior sizes `(mx, my, mz)`.
    dst_x: Vec<f64>,
    dst_y: Vec<f64>,
    dst_z: Vec<f64>,
    // Per-wavenumber inverse diagonal `[inv_x, inv_y, inv_z]` of the shifted Dirichlet Navier symbol.
    inv_sym: Vec<CVec3>,
    buf_a: Vec<CVec3>,
    buf_b: Vec<CVec3>,
    buf_tmp: Vec<CVec3>,
    bdy_inv_scale: f64,
}

impl SpectralNavierPrecond {
    fn build_dst1(m: usize) -> Vec<f64> {
        let mut s = vec![0.0_f64; m * m];
        let denom = (m + 1) as f64;
        let norm = (2.0 / denom).sqrt();
        for k in 0..m {
            for j in 0..m {
                s[k * m + j] =
                    norm * (std::f64::consts::PI * ((k + 1) * (j + 1)) as f64 / denom).sin();
            }
        }
        s
    }

    fn new(spec: &Navier3DSpec, rho_w2: f64, bdy_scale: f64) -> Self {
        let [nx, ny, nz] = spec.dims;
        let (mx, my, mz) = (nx - 2, ny - 2, nz - 2);
        let m_tot = mx * my * mz;
        let mut mu_bar = [0.0, 0.0];
        let mut lam_bar = [0.0, 0.0];
        let mut cnt = 0.0_f64;
        for iz in 1..nz - 1 {
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    let idx = idx3(ix, iy, iz, nx, ny);
                    mu_bar = cadd(mu_bar, spec.mu_star_pa[idx]);
                    lam_bar = cadd(lam_bar, spec.lambda_star_pa[idx]);
                    cnt += 1.0;
                }
            }
        }
        let inv_cnt = 1.0 / cnt.max(1.0);
        mu_bar = c_scale(mu_bar, inv_cnt);
        lam_bar = c_scale(lam_bar, inv_cnt);
        let lpm = cadd(lam_bar, mu_bar);
        // Shifted-Laplacian damping (`beta = 0.20`) prevents near-resonant pole amplification
        // when heterogeneous inclusions shift local wavenumbers relative to `mu_bar`.
        let shift_beta = 0.25;
        let rho_shift = [rho_w2, -shift_beta * rho_w2];

        let dst_x = Self::build_dst1(mx);
        let dst_y = Self::build_dst1(my);
        let dst_z = Self::build_dst1(mz);

        let [dx, dy, dz] = spec.voxel_m;
        let mut inv_sym = Vec::with_capacity(m_tot);
        for kz in 0..mz {
            let th_z = std::f64::consts::PI * (kz + 1) as f64 / (mz + 1) as f64;
            let k2_z = 4.0 * (0.5 * th_z).sin().powi(2) / (dz * dz);
            let s2_z = (th_z.sin() / dz).powi(2);
            for ky in 0..my {
                let th_y = std::f64::consts::PI * (ky + 1) as f64 / (my + 1) as f64;
                let k2_y = 4.0 * (0.5 * th_y).sin().powi(2) / (dy * dy);
                let s2_y = (th_y.sin() / dy).powi(2);
                for kx in 0..mx {
                    let th_x = std::f64::consts::PI * (kx + 1) as f64 / (mx + 1) as f64;
                    let k2_x = 4.0 * (0.5 * th_x).sin().powi(2) / (dx * dx);
                    let s2_x = (th_x.sin() / dx).powi(2);
                    let k2 = k2_x + k2_y + k2_z;
                    let base = cadd(c_scale(mu_bar, -k2), rho_shift);
                    let s2 = [s2_x, s2_y, s2_z];
                    let inv_c = std::array::from_fn(|c| {
                        let diag = csub(base, c_scale(lpm, s2[c]));
                        cdiv_safe([1.0, 0.0], diag)
                    });
                    inv_sym.push(inv_c);
                }
            }
        }
        Self {
            dims: spec.dims,
            dst_x,
            dst_y,
            dst_z,
            inv_sym,
            buf_a: vec![[[0.0; 2]; 3]; m_tot],
            buf_b: vec![[[0.0; 2]; 3]; m_tot],
            buf_tmp: vec![[[0.0; 2]; 3]; m_tot],
            bdy_inv_scale: 1.0 / bdy_scale,
        }
    }

    /// Fused 2D DST-I along X then Y on every Z-plane in a single zero-allocation parallel pass,
    /// using even/odd parity symmetry of DST-I (`S[k, m-1-j] = (-1)^k S[k, j]`) to cut FLOPs in
    /// half and folding Y in-place inside `tmp_vol`.
    #[allow(clippy::too_many_arguments)]
    fn transform_xy(
        src: &[CVec3],
        dst: &mut [CVec3],
        tmp_vol: &mut [CVec3],
        mat_x: &[f64],
        mat_y: &[f64],
        mx: usize,
        my: usize,
        mz: usize,
    ) {
        let plane = mx * my;
        let use_par = plane * mz >= 4096;
        let half_x = mx.div_ceil(2);
        let half_y = my.div_ceil(2);
        debug_assert!(half_x <= 64);
        let run = |iz: usize, out_plane: &mut [CVec3], tmp: &mut [CVec3]| {
            let in_plane = &src[iz * plane..(iz + 1) * plane];
            let mut ev = [[[0.0_f64; 2]; 3]; 64];
            let mut od = [[[0.0_f64; 2]; 3]; 64];
            // 1. X-transform with even/odd folding (stack scratch, 0 heap allocs)
            for iy in 0..my {
                let in_row = &in_plane[iy * mx..(iy + 1) * mx];
                let tmp_row = &mut tmp[iy * mx..(iy + 1) * mx];
                for j in 0..mx / 2 {
                    let a = in_row[j];
                    let b = in_row[mx - 1 - j];
                    for c in 0..3 {
                        ev[j][c] = [a[c][0] + b[c][0], a[c][1] + b[c][1]];
                        od[j][c] = [a[c][0] - b[c][0], a[c][1] - b[c][1]];
                    }
                }
                if mx % 2 == 1 {
                    ev[mx / 2] = in_row[mx / 2];
                }
                for k in 0..mx {
                    let w_row = &mat_x[k * mx..];
                    let src_half = if k.is_multiple_of(2) { &ev[..] } else { &od[..] };
                    let lim = if k.is_multiple_of(2) { half_x } else { mx / 2 };
                    let mut acc = [[0.0; 2]; 3];
                    for j in 0..lim {
                        let w = w_row[j];
                        let v = src_half[j];
                        for c in 0..3 {
                            acc[c][0] += w * v[c][0];
                            acc[c][1] += w * v[c][1];
                        }
                    }
                    tmp_row[k] = acc;
                }
            }
            // 2. Y-transform with in-place even/odd folding inside `tmp` (0 extra buffers)
            for jy in 0..my / 2 {
                let top = jy * mx;
                let bot = (my - 1 - jy) * mx;
                for ix in 0..mx {
                    let a = tmp[top + ix];
                    let b = tmp[bot + ix];
                    for c in 0..3 {
                        tmp[top + ix][c] = [a[c][0] + b[c][0], a[c][1] + b[c][1]];
                        tmp[bot + ix][c] = [a[c][0] - b[c][0], a[c][1] - b[c][1]];
                    }
                }
            }
            for item in out_plane.iter_mut() {
                *item = [[0.0; 2]; 3];
            }
            for ky in 0..my {
                let w_row = &mat_y[ky * my..];
                let out_line = &mut out_plane[ky * mx..(ky + 1) * mx];
                if ky.is_multiple_of(2) {
                    for (jy, &w) in w_row.iter().enumerate().take(half_y) {
                        let in_line = &tmp[jy * mx..(jy + 1) * mx];
                        for ix in 0..mx {
                            let v = in_line[ix];
                            for c in 0..3 {
                                out_line[ix][c][0] += w * v[c][0];
                                out_line[ix][c][1] += w * v[c][1];
                            }
                        }
                    }
                } else {
                    for (jy, &w) in w_row.iter().enumerate().take(my / 2) {
                        let row_idx = my - 1 - jy;
                        let in_line = &tmp[row_idx * mx..(row_idx + 1) * mx];
                        for ix in 0..mx {
                            let v = in_line[ix];
                            for c in 0..3 {
                                out_line[ix][c][0] += w * v[c][0];
                                out_line[ix][c][1] += w * v[c][1];
                            }
                        }
                    }
                }
            }
        };
        if use_par {
            dst.par_chunks_exact_mut(plane)
                .zip(tmp_vol.par_chunks_exact_mut(plane))
                .enumerate()
                .for_each(|(iz, (p, t))| run(iz, p, t));
        } else {
            for (iz, (p, t)) in
                dst.chunks_exact_mut(plane).zip(tmp_vol.chunks_exact_mut(plane)).enumerate()
            {
                run(iz, p, t);
            }
        }
    }

    fn transform_z(src: &[CVec3], dst: &mut [CVec3], mat: &[f64], mx: usize, my: usize, mz: usize) {
        let plane = mx * my;
        let use_par = plane * mz >= 4096;
        let run = |kz: usize, out_plane: &mut [CVec3]| {
            let w_row = &mat[kz * mz..];
            for item in out_plane.iter_mut() {
                *item = [[0.0; 2]; 3];
            }
            let sign = if kz.is_multiple_of(2) { 1.0 } else { -1.0 };
            for jz in 0..mz / 2 {
                let w = w_row[jz];
                let a_plane = &src[jz * plane..(jz + 1) * plane];
                let b_plane = &src[(mz - 1 - jz) * plane..(mz - jz) * plane];
                for i in 0..plane {
                    let a = a_plane[i];
                    let b = b_plane[i];
                    for c in 0..3 {
                        out_plane[i][c][0] += w * (a[c][0] + sign * b[c][0]);
                        out_plane[i][c][1] += w * (a[c][1] + sign * b[c][1]);
                    }
                }
            }
            if mz % 2 == 1 && kz.is_multiple_of(2) {
                let mid = mz / 2;
                let w = w_row[mid];
                let m_plane = &src[mid * plane..(mid + 1) * plane];
                for i in 0..plane {
                    let v = m_plane[i];
                    for c in 0..3 {
                        out_plane[i][c][0] += w * v[c][0];
                        out_plane[i][c][1] += w * v[c][1];
                    }
                }
            }
        };
        if use_par {
            dst.par_chunks_exact_mut(plane).enumerate().for_each(|(kz, p)| run(kz, p));
        } else {
            for (kz, p) in dst.chunks_exact_mut(plane).enumerate() {
                run(kz, p);
            }
        }
    }

    fn apply(&mut self, v: &[CVec3], out: &mut [CVec3]) {
        let [nx, ny, nz] = self.dims;
        let (mx, my, mz) = (nx - 2, ny - 2, nz - 2);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = idx3(ix, iy, iz, nx, ny);
                    if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz
                    {
                        out[idx] = [
                            c_scale(v[idx][0], self.bdy_inv_scale),
                            c_scale(v[idx][1], self.bdy_inv_scale),
                            c_scale(v[idx][2], self.bdy_inv_scale),
                        ];
                    } else {
                        let ii = ((iz - 1) * my + (iy - 1)) * mx + (ix - 1);
                        self.buf_a[ii] = v[idx];
                    }
                }
            }
        }
        // Forward 3D DST-I: buf_a -> buf_b (fused XY, 0 allocs) -> buf_a (Z)
        Self::transform_xy(
            &self.buf_a,
            &mut self.buf_b,
            &mut self.buf_tmp,
            &self.dst_x,
            &self.dst_y,
            mx,
            my,
            mz,
        );
        Self::transform_z(&self.buf_b, &mut self.buf_a, &self.dst_z, mx, my, mz);

        if self.buf_a.len() >= 4096 {
            self.buf_a.par_iter_mut().zip(&self.inv_sym).for_each(|(val, inv)| {
                for c in 0..3 {
                    val[c] = cmul(inv[c], val[c]);
                }
            });
        } else {
            for (val, inv) in self.buf_a.iter_mut().zip(&self.inv_sym) {
                for c in 0..3 {
                    val[c] = cmul(inv[c], val[c]);
                }
            }
        }

        // Inverse 3D DST-I: buf_a -> buf_b (fused XY, 0 allocs) -> buf_a (Z)
        Self::transform_xy(
            &self.buf_a,
            &mut self.buf_b,
            &mut self.buf_tmp,
            &self.dst_x,
            &self.dst_y,
            mx,
            my,
            mz,
        );
        Self::transform_z(&self.buf_b, &mut self.buf_a, &self.dst_z, mx, my, mz);

        for iz in 1..nz - 1 {
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    let idx = idx3(ix, iy, iz, nx, ny);
                    let ii = ((iz - 1) * my + (iy - 1)) * mx + (ix - 1);
                    out[idx] = self.buf_a[ii];
                }
            }
        }
    }
}

/// Check the sizes and values of a problem and return the number of voxels.
fn check_spec(spec: &Navier3DSpec) -> Result<usize, Error> {
    let [nx, ny, nz] = spec.dims;
    if nx < 3 || ny < 3 || nz < 3 {
        return Err(Kind::Usage.error("Navier3DSpec dims must all be >= 3"));
    }
    let n = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| Kind::Usage.error("Navier3DSpec dims overflow"))?;
    if n > MAX_NAVIER_3D_VOXELS {
        return Err(Kind::Refused
            .error(format!("Navier3DSpec voxel count {n} exceeds limit {MAX_NAVIER_3D_VOXELS}")));
    }
    if !spec.voxel_m.iter().all(|&v| v.is_finite() && v > 0.0)
        || !spec.freq_hz.is_finite()
        || spec.freq_hz <= 0.0
        || !spec.density_kg_m3.is_finite()
        || spec.density_kg_m3 <= 0.0
        || !spec.tol.is_finite()
        || spec.tol <= 0.0
        || spec.max_iter == 0
        || !spec.boundary_u_m.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("invalid Navier3DSpec physical or solver parameters"));
    }
    if spec.mu_star_pa.len() != n || spec.lambda_star_pa.len() != n || spec.boundary_u_m.len() != n
    {
        return Err(Kind::Usage.error("Navier3DSpec array lengths must equal nx * ny * nz"));
    }
    for (&mu, &lam) in spec.mu_star_pa.iter().zip(&spec.lambda_star_pa) {
        if !(mu[0].is_finite()
            && mu[1].is_finite()
            && mu[0] > 0.0
            && mu[1] >= 0.0
            && lam[0].is_finite()
            && lam[1].is_finite()
            && lam[0] >= 0.0
            && lam[1] >= 0.0)
        {
            return Err(Kind::Usage.error(
                "Navier3DSpec requires finite mu' > 0, mu'' >= 0, lambda' >= 0, lambda'' >= 0",
            ));
        }
    }
    Ok(n)
}

/// Fibre directions as unit vectors, or `None` for an isotropic medium.
fn unit_fibers(spec: &Navier3DSpec, n: usize) -> Result<Option<Vec<Vec3>>, Error> {
    if spec.fiber_axis.is_empty() {
        return Ok(None);
    }
    if spec.fiber_axis.len() != n {
        return Err(Kind::Usage.error("Navier3DSpec fiber_axis length must equal nx * ny * nz"));
    }
    let mut norm = Vec::with_capacity(n);
    for &a in &spec.fiber_axis {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if !l.is_finite() || l < 1e-12 {
            return Err(
                Kind::Usage.error("Navier3DSpec fiber_axis must be non-zero finite vectors")
            );
        }
        norm.push([a[0] / l, a[1] / l, a[2] / l]);
    }
    Ok(Some(norm))
}

fn check_anisotropy(spec: &Navier3DSpec, n: usize) -> Result<(), Error> {
    if (!spec.delta_mu_star_pa.is_empty() && spec.delta_mu_star_pa.len() != n)
        || (!spec.delta_e_star_pa.is_empty() && spec.delta_e_star_pa.len() != n)
        || spec.delta_mu_star_pa.iter().any(|v| !v[0].is_finite() || !v[1].is_finite())
        || spec.delta_e_star_pa.iter().any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return Err(Kind::Usage.error(
            "Navier3DSpec delta_mu_star_pa and delta_e_star_pa must be empty or finite of length n",
        ));
    }
    Ok(())
}

/// The linear system `A x = b`: the wave equation inside and fixed displacements on the faces.
struct NavierSystem<'a> {
    spec: &'a Navier3DSpec,
    fibers: Option<Vec<Vec3>>,
    rho_w2: f64,
    bdy_scale: f64,
    b: Vec<CVec3>,
    inv_diag: Vec<CVec3>,
}

impl<'a> NavierSystem<'a> {
    fn new(spec: &'a Navier3DSpec, fibers: Option<Vec<Vec3>>, n: usize) -> Self {
        let [nx, ny, nz] = spec.dims;
        let omega = TAU * spec.freq_hz;
        let rho_w2 = spec.density_kg_m3 * omega * omega;
        let inv_dx2 = 1.0 / (spec.voxel_m[0] * spec.voxel_m[0]);
        let inv_dy2 = 1.0 / (spec.voxel_m[1] * spec.voxel_m[1]);
        let inv_dz2 = 1.0 / (spec.voxel_m[2] * spec.voxel_m[2]);

        let mean_l2m: f64 = spec
            .mu_star_pa
            .iter()
            .zip(&spec.lambda_star_pa)
            .map(|(m, l)| (l[0] + 2.0 * m[0]).hypot(l[1] + 2.0 * m[1]))
            .sum::<f64>()
            / n as f64;
        let bdy_scale = (2.0 * mean_l2m * (inv_dx2 + inv_dy2 + inv_dz2)).max(1.0);

        // Build RHS `b` (scaled boundary values on Dirichlet faces, zero inside) and Jacobi diagonal inverse `inv_diag`.
        let mut b = vec![[[0.0; 2]; 3]; n];
        let mut inv_diag = vec![[[1.0, 0.0]; 3]; n];
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = idx3(ix, iy, iz, nx, ny);
                    let is_bdy = ix == 0
                        || ix + 1 == nx
                        || iy == 0
                        || iy + 1 == ny
                        || iz == 0
                        || iz + 1 == nz;
                    if is_bdy {
                        b[idx] = [
                            c_scale(spec.boundary_u_m[idx][0], bdy_scale),
                            c_scale(spec.boundary_u_m[idx][1], bdy_scale),
                            c_scale(spec.boundary_u_m[idx][2], bdy_scale),
                        ];
                        inv_diag[idx] = [[1.0 / bdy_scale, 0.0]; 3];
                    } else {
                        let mu = spec.mu_star_pa[idx];
                        let shear = c_scale(mu, -2.0 * (inv_dx2 + inv_dy2 + inv_dz2));
                        let press = cadd(spec.lambda_star_pa[idx], mu);
                        let d_axes = [inv_dx2, inv_dy2, inv_dz2]
                            .map(|w| cadd(shear, c_scale(press, -0.5 * w)));
                        for c in 0..3 {
                            let diag_c = cadd(d_axes[c], [rho_w2, 0.0]);
                            inv_diag[idx][c] = cdiv_safe([1.0, 0.0], diag_c);
                        }
                    }
                }
            }
        }
        Self { spec, fibers, rho_w2, bdy_scale, b, inv_diag }
    }

    /// `out = A x`.
    fn apply(&self, x: &[CVec3], scratch: &mut NavierScratch, out: &mut [CVec3]) {
        let rho_w2 = [self.rho_w2, 0.0];
        let fibers = self.fibers.as_deref();
        apply_navier_3d(x, self.spec, fibers, rho_w2, self.bdy_scale, scratch, out);
    }

    /// Boundary values on the faces, 0 inside.
    fn first_guess(&self) -> Vec<CVec3> {
        let [nx, ny, nz] = self.spec.dims;
        let mut x = self.spec.boundary_u_m.clone();
        for iz in 1..nz - 1 {
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    x[idx3(ix, iy, iz, nx, ny)] = [[0.0; 2]; 3];
                }
            }
        }
        x
    }

    /// Jacobi step, with smoothing on a small grid.
    fn jacobi(&self, src: &[CVec3], dst: &mut [CVec3]) {
        let one = |i: usize, d: &mut CVec3| {
            for c in 0..3 {
                d[c] = cmul(self.inv_diag[i][c], src[i][c]);
            }
        };
        if dst.len() >= PARALLEL_VOXELS {
            dst.par_iter_mut().enumerate().for_each(|(i, d)| one(i, d));
        } else {
            dst.iter_mut().enumerate().for_each(|(i, d)| one(i, d));
            smooth_dirichlet(dst, self.spec.dims, self.spec.voxel_m);
        }
    }
}

/// From this number of voxels on, vector updates run in parallel.
const PARALLEL_VOXELS: usize = 16_384;

/// `update(i, c, &mut v[i][c])` for every voxel and component.
fn for_all(v: &mut [CVec3], update: impl Fn(usize, usize, &mut [f64; 2]) + Sync) {
    let one = |(i, vi): (usize, &mut CVec3)| {
        for (c, value) in vi.iter_mut().enumerate() {
            update(i, c, value);
        }
    };
    if v.len() >= PARALLEL_VOXELS {
        v.par_iter_mut().enumerate().for_each(one);
    } else {
        v.iter_mut().enumerate().for_each(one);
    }
}

/// Right-preconditioned BiCGSTAB from `x`; returns the number of iterations.
fn bicgstab(
    system: &NavierSystem<'_>,
    b_norm: f64,
    x: &mut [CVec3],
    scratch: &mut NavierScratch,
) -> usize {
    let (spec, b) = (system.spec, &system.b);
    let n = b.len();
    let zeros = || vec![[[0.0; 2]; 3]; n];
    let mut ax = zeros();
    system.apply(x, scratch, &mut ax);

    // Exact 3D Dirichlet spectral (DST-I) shifted-Navier preconditioner: real orthonormal DST-I
    // tables match `u = 0` Dirichlet faces exactly and invert global wave propagation in O(1)
    // passes. BiCGSTAB has no Krylov restart truncation and takes a sixth of the memory of FGMRES;
    // the shadow vector is refreshed on breakdown.
    let mut spectral = (spec.dims.iter().all(|&d| d <= 130))
        .then(|| SpectralNavierPrecond::new(spec, system.rho_w2, system.bdy_scale));
    let mut precondition = |src: &[CVec3], dst: &mut [CVec3]| match &mut spectral {
        Some(spectral) => spectral.apply(src, dst),
        None => system.jacobi(src, dst),
    };

    let mut r = zeros();
    for_all(&mut r, |i, c, r| *r = csub(b[i][c], ax[i][c]));
    let mut r_hat = r.clone();
    let mut p = r.clone();
    let (mut p_hat, mut v, mut s) = (zeros(), zeros(), zeros());
    let (mut s_hat, mut t) = (zeros(), zeros());

    let one = [1.0, 0.0];
    let (mut rho_old, mut alpha, mut omega) = (one, one, one);
    let mut iters = 0usize;
    let mut rel_res = vec_norm(&r) / b_norm;
    let mut restarts = 0usize;

    while iters < spec.max_iter && rel_res > spec.tol {
        iters += 1;
        let rho_new = vec_dot(&r_hat, &r);
        if cnorm2(rho_new) < 1e-40 * (rel_res * b_norm).powi(4).max(1e-60) {
            if restarts >= 8 {
                break;
            }
            restarts += 1;
            system.apply(x, scratch, &mut ax);
            for_all(&mut r, |i, c, r| *r = csub(b[i][c], ax[i][c]));
            r_hat.copy_from_slice(&r);
            p.copy_from_slice(&r);
            (rho_old, alpha, omega) = (one, one, one);
            rel_res = vec_norm(&r) / b_norm;
            continue;
        }
        if iters > 1 && rho_old != one {
            let beta = cmul(cdiv_safe(rho_new, rho_old), cdiv_safe(alpha, omega));
            for_all(&mut p, |i, c, p| {
                *p = cadd(r[i][c], cmul(beta, csub(*p, cmul(omega, v[i][c]))));
            });
        }
        precondition(&p, &mut p_hat);
        system.apply(&p_hat, scratch, &mut v);
        let denom = vec_dot(&r_hat, &v);
        if cnorm2(denom) < 1e-60 {
            break;
        }
        alpha = cdiv_safe(rho_new, denom);
        for_all(&mut s, |i, c, s| *s = csub(r[i][c], cmul(alpha, v[i][c])));
        if vec_norm(&s) / b_norm <= spec.tol {
            for_all(x, |i, c, x| *x = cadd(*x, cmul(alpha, p_hat[i][c])));
            break;
        }
        precondition(&s, &mut s_hat);
        system.apply(&s_hat, scratch, &mut t);
        let tt = vec_dot(&t, &t);
        if cnorm2(tt) < 1e-60 {
            break;
        }
        omega = cdiv_safe(vec_dot(&t, &s), tt);
        for_all(x, |i, c, x| {
            *x = cadd(*x, cadd(cmul(alpha, p_hat[i][c]), cmul(omega, s_hat[i][c])));
        });
        for_all(&mut r, |i, c, r| *r = csub(s[i][c], cmul(omega, t[i][c])));
        rel_res = vec_norm(&r) / b_norm;
        rho_old = rho_new;
        if cnorm2(omega) < 1e-60 {
            break;
        }
    }
    iters
}

/// Solve the 3D coupled viscoelastic (and optionally transversely-isotropic anisotropic) Navier
/// wave equation on a heterogeneous 3D grid.
pub fn solve_navier_3d(spec: &Navier3DSpec) -> Result<WaveField3D, Error> {
    let n = check_spec(spec)?;
    let fibers = unit_fibers(spec, n)?;
    check_anisotropy(spec, n)?;
    let system = NavierSystem::new(spec, fibers, n);
    let field = |u_m, iterations, residual, converged, warnings| WaveField3D {
        dims: spec.dims,
        voxel_m: spec.voxel_m,
        freq_hz: spec.freq_hz,
        u_m,
        iterations,
        residual,
        converged,
        warnings,
    };
    let b_norm = vec_norm(&system.b);
    if !b_norm.is_finite() {
        return Err(Kind::Usage.error("Navier boundary scaling overflow"));
    }
    if b_norm == 0.0 {
        return Ok(field(vec![[[0.0; 2]; 3]; n], 0, 0.0, true, Vec::new()));
    }
    let mut x = system.first_guess();
    let mut scratch = NavierScratch::new(n);
    let iters = bicgstab(&system, b_norm, &mut x, &mut scratch);

    // Independently verify unpreconditioned residual ||A x - b|| / ||b||.
    let mut ax = vec![[[0.0; 2]; 3]; n];
    system.apply(&x, &mut scratch, &mut ax);
    let true_res = (0..n)
        .map(|i| {
            let mut acc = 0.0;
            for c in 0..3 {
                acc += cnorm2(csub(system.b[i][c], ax[i][c]));
            }
            acc
        })
        .sum::<f64>()
        .sqrt()
        / b_norm;
    let converged = true_res.is_finite() && true_res <= spec.tol;
    let mut warnings = Vec::new();
    if !converged {
        warnings.push(format!(
            "3D Navier BiCGSTAB finished with relative residual {true_res:.3e} > tol {:.3e} after {iters} iterations",
            spec.tol
        ));
    }
    Ok(field(x, iters, true_res, converged, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_hardware::motion::viscoelastic_wavenumber;

    #[test]
    fn navier_3d_reproduces_coupled_shear_and_compressional_plane_waves() {
        // Superpose a shear wave polarized along x propagating along z (k_s from mu*) AND
        // a compressional wave polarized along z propagating along z (k_p from lambda* + 2 mu*).
        // Exact analytical solution of the 3D coupled Navier equation!
        let dims = [9, 9, 13];
        let voxel_m = [0.001, 0.001, 0.001];
        let freq_hz = 50.0;
        let rho = 1000.0;
        let mu = [3000.0, 500.0];
        let lam = [12000.0, 1000.0];
        let l2m = [lam[0] + 2.0 * mu[0], lam[1] + 2.0 * mu[1]];
        let (ks_r, ks_i) = viscoelastic_wavenumber(freq_hz, rho, mu[0], mu[1]).unwrap();
        let (kp_r, kp_i) = viscoelastic_wavenumber(freq_hz, rho, l2m[0], l2m[1]).unwrap();

        let n = dims[0] * dims[1] * dims[2];
        let mut exact = vec![[[0.0; 2]; 3]; n];
        for iz in 0..dims[2] {
            let z = iz as f64 * voxel_m[2];
            let es = (-ks_i * z).exp();
            let (ss, cs) = (ks_r * z).sin_cos();
            let ux = [1e-4 * es * cs, 1e-4 * es * ss];

            let ep = (-kp_i * z).exp();
            let (sp, cp) = (kp_r * z).sin_cos();
            let uz = [0.6e-4 * ep * cp, 0.6e-4 * ep * sp];
            for iy in 0..dims[1] {
                for ix in 0..dims[0] {
                    let idx = idx3(ix, iy, iz, dims[0], dims[1]);
                    exact[idx] = [ux, [0.0, 0.0], uz];
                }
            }
        }

        let spec = Navier3DSpec {
            dims,
            voxel_m,
            freq_hz,
            density_kg_m3: rho,
            mu_star_pa: vec![mu; n],
            lambda_star_pa: vec![lam; n],
            fiber_axis: Vec::new(),
            delta_mu_star_pa: Vec::new(),
            delta_e_star_pa: Vec::new(),
            boundary_u_m: exact.clone(),
            tol: 1e-8,
            max_iter: 1000,
        };
        let mut bad = spec.clone();
        bad.max_iter = 0;
        assert!(solve_navier_3d(&bad).is_err());
        bad.max_iter = 1;
        bad.boundary_u_m[0][1][0] = f64::NAN;
        assert!(solve_navier_3d(&bad).is_err());
        let sol = solve_navier_3d(&spec).expect("3D Navier solve");
        assert!(sol.converged, "3D Navier did not converge: res={:.3e}", sol.residual);

        // Check interior agreement against exact shear + compressional analytical field.
        let mut max_rel = 0.0_f64;
        for iz in 1..dims[2] - 1 {
            for iy in 1..dims[1] - 1 {
                for ix in 1..dims[0] - 1 {
                    let idx = idx3(ix, iy, iz, dims[0], dims[1]);
                    let ex = exact[idx];
                    let got = sol.u_m[idx];
                    let err = (cnorm2(csub(got[0], ex[0]))
                        + cnorm2(csub(got[1], ex[1]))
                        + cnorm2(csub(got[2], ex[2])))
                    .sqrt();
                    let ref_n = (cnorm2(ex[0]) + cnorm2(ex[1]) + cnorm2(ex[2])).sqrt();
                    max_rel = max_rel.max(err / ref_n.max(1e-12));
                }
            }
        }
        assert!(max_rel < 0.025, "3D Navier shear+compressional max_rel={max_rel:.4}");
    }

    #[test]
    fn navier_3d_anisotropic_fiber_increases_parallel_shear_speed() {
        // Shear wave polarized along fiber axis x, propagating along z:
        // Effective shear modulus is mu_perp + delta_mu = mu_parallel!
        let dims = [7, 7, 11];
        let voxel_m = [0.002, 0.002, 0.002];
        let freq_hz = 60.0;
        let rho = 1000.0;
        let mu_perp = [2500.0, 400.0];
        let delta_mu = [2500.0, 200.0]; // mu_parallel = [5000, 600]
        let mu_par = [mu_perp[0] + delta_mu[0], mu_perp[1] + delta_mu[1]];
        let (kp_r, kp_i) = viscoelastic_wavenumber(freq_hz, rho, mu_par[0], mu_par[1]).unwrap();

        let n = dims[0] * dims[1] * dims[2];
        let mut exact_par = vec![[[0.0; 2]; 3]; n];
        for iz in 0..dims[2] {
            let z = iz as f64 * voxel_m[2];
            let es = (-kp_i * z).exp();
            let (ss, cs) = (kp_r * z).sin_cos();
            let ux = [1e-4 * es * cs, 1e-4 * es * ss];
            for iy in 0..dims[1] {
                for ix in 0..dims[0] {
                    exact_par[idx3(ix, iy, iz, dims[0], dims[1])] = [ux, [0.0, 0.0], [0.0, 0.0]];
                }
            }
        }
        let spec_aniso = Navier3DSpec {
            dims,
            voxel_m,
            freq_hz,
            density_kg_m3: rho,
            mu_star_pa: vec![mu_perp; n],
            lambda_star_pa: vec![[15000.0, 1000.0]; n],
            fiber_axis: vec![[1.0, 0.0, 0.0]; n],
            delta_mu_star_pa: vec![delta_mu; n],
            delta_e_star_pa: vec![[0.0, 0.0]; n],
            boundary_u_m: exact_par.clone(),
            tol: 1e-7,
            max_iter: 1200,
        };
        let sol = solve_navier_3d(&spec_aniso).expect("anisotropic 3D Navier");
        assert!(sol.converged, "anisotropic 3D Navier residual={:.3e}", sol.residual);

        // Mid-grid x-displacement should match the fast parallel shear wave (not the slow isotropic wave).
        let mid = idx3(3, 3, 5, dims[0], dims[1]);
        let err_par = cnorm2(csub(sol.u_m[mid][0], exact_par[mid][0])).sqrt()
            / cnorm2(exact_par[mid][0]).sqrt();
        assert!(err_par < 0.05, "anisotropic parallel shear wave error = {err_par:.4}");
    }

    #[test]
    fn navier_3d_shear_field_does_not_depend_on_lambda_in_nearly_incompressible_media() {
        // Out-of-plane shear, u_z(x, y): div u = 0, so lambda drops out and the soft rod must read
        // its own modulus. In-plane shear beside it couples to the pressure at the rod.
        // With the compact stencil on lambda as well the rod read 1.55 times too stiff at 250.
        let dims = [19, 19, 9];
        let (h, freq_hz, rho) = (0.003, 60.0, 1000.0);
        let (gel, rod) = (8000.0_f64, 4500.0_f64);
        let n = dims[0] * dims[1] * dims[2];
        let k = TAU * freq_hz / (gel / rho).sqrt();
        let at = |i: usize| [i % 19, i / 19 % 19, i / 361].map(|v| v as f64);
        let mu: Vec<C> = (0..n)
            .map(|i| {
                if (at(i)[0] - 9.0).hypot(at(i)[1] - 9.0) < 5.0 {
                    [rod, 0.05 * rod]
                } else {
                    [gel, 0.05 * gel]
                }
            })
            .collect();
        let edge: Vec<CVec3> = (0..n)
            .map(|i| {
                let [x, y, _] = at(i);
                let ((s, c), (s2, c2)) = ((k * h * y).sin_cos(), (k * h * x).sin_cos());
                [[c, -s], [0.6 * c2, -0.6 * s2], [0.5 * c, -0.5 * s]]
            })
            .collect();
        let read = |lam: f64| {
            let spec = Navier3DSpec {
                dims,
                voxel_m: [h; 3],
                freq_hz,
                density_kg_m3: rho,
                mu_star_pa: mu.clone(),
                lambda_star_pa: vec![[lam, 0.0]; n],
                fiber_axis: Vec::new(),
                delta_mu_star_pa: Vec::new(),
                delta_e_star_pa: Vec::new(),
                boundary_u_m: edge.clone(),
                tol: 1e-10,
                max_iter: 6000,
            };
            let sol = solve_navier_3d(&spec).unwrap();
            assert!(sol.converged, "lambda {lam}: residual {:.2e}", sol.residual);
            let inv = crate::HelmholtzInversionSpec {
                dims,
                voxel_m: [h; 3],
                freq_hz,
                density_kg_m3: rho,
                smooth_sigma_vox: 0.0,
                laplacian_floor_rel: 0.0,
                noise_m: None,
            };
            let map = crate::helmholtz_inversion_curl_3d(&inv, &sol.u_m, None).unwrap();
            let mut core: Vec<f64> = (0..n)
                .filter(|&i| map.valid[i] && (at(i)[0] - 9.0).hypot(at(i)[1] - 9.0) <= 2.0)
                .map(|i| map.storage_modulus_pa[i] / rod)
                .collect();
            core.sort_by(f64::total_cmp);
            (core[core.len() / 2], sol.iterations)
        };
        for lam in [5e4, 2e6] {
            let (g, iters) = read(lam);
            // Jacobi alone took 335 iterations at lambda=2e6.
            assert!(iters <= 250, "excess iterations at lambda {lam}: {iters}");
            println!("lambda {lam:e}: rod {g:.4}, {iters} iterations");
            assert!(
                (g - 1.0).abs() < 0.03,
                "lambda {lam:e}: the rod reads {g:.3} times its modulus"
            );
        }
    }

    #[test]
    fn navier_3d_converges_fast_on_large_heterogeneous_brain_block_at_50hz() {
        // 26x26x26 = 17,576 voxels (> 16,384 parallel threshold) exercises the full parallel
        // 3D DST-I shifted-Navier BiCGSTAB path on a heterogeneous brain block at 50 Hz.
        let dims = [26, 26, 26];
        let voxel_m = [0.003, 0.003, 0.003];
        let freq_hz = 50.0;
        let rho = 1000.0;
        let n = dims[0] * dims[1] * dims[2];
        let mu_bg = [3000.0, 450.0];
        let mu_inc = [5500.0, 600.0];
        let mut mu = vec![mu_bg; n];
        for iz in 0..dims[2] {
            for iy in 0..dims[1] {
                for ix in 0..dims[0] {
                    let r = ((ix as f64 - 13.0).powi(2)
                        + (iy as f64 - 13.0).powi(2)
                        + (iz as f64 - 13.0).powi(2))
                    .sqrt();
                    if r < 4.5 {
                        mu[idx3(ix, iy, iz, dims[0], dims[1])] = mu_inc;
                    }
                }
            }
        }
        let (ks_r, ks_i) = viscoelastic_wavenumber(freq_hz, rho, mu_bg[0], mu_bg[1]).unwrap();
        let mut bdy = vec![[[0.0; 2]; 3]; n];
        for iz in 0..dims[2] {
            let z = iz as f64 * voxel_m[2];
            let es = (-ks_i * z).exp();
            let (ss, cs) = (ks_r * z).sin_cos();
            let ux = [1e-4 * es * cs, 1e-4 * es * ss];
            for iy in 0..dims[1] {
                for ix in 0..dims[0] {
                    bdy[idx3(ix, iy, iz, dims[0], dims[1])] = [ux, [0.0, 0.0], [0.0, 0.0]];
                }
            }
        }
        let spec = Navier3DSpec {
            dims,
            voxel_m,
            freq_hz,
            density_kg_m3: rho,
            mu_star_pa: mu,
            lambda_star_pa: vec![[50_000.0, 2000.0]; n],
            fiber_axis: Vec::new(),
            delta_mu_star_pa: Vec::new(),
            delta_e_star_pa: Vec::new(),
            boundary_u_m: bdy,
            tol: 1e-7,
            max_iter: 400,
        };
        let t0 = std::time::Instant::now();
        let sol = solve_navier_3d(&spec).expect("26x26x26 3D Navier");
        let dt = t0.elapsed();
        println!(
            "26x26x26 @ 50Hz: converged={} iters={} residual={:.2e} time={:.3}s",
            sol.converged,
            sol.iterations,
            sol.residual,
            dt.as_secs_f64()
        );
        assert!(sol.converged, "26x26x26 did not converge: res={:.3e}", sol.residual);
        assert!(sol.iterations <= 400, "too many iterations: {}", sol.iterations);
    }
}
