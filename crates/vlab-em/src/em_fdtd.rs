//! 3D Heterogeneous Electromagnetic FDTD Maxwell Solver (Yee 1966) for RF Coil `B1+` / `B1-`,
//! Dielectric Resonance, Local 10g SAR, and Eichfelder-Gebhardt VOP Compression.
//!
//! Solves Maxwell's curl equations in 3D on a staggered Yee lattice with heterogeneous voxel
//! dielectric permittivity `eps_r(r)`, conductivity `sigma(r)` (S/m), and mass density
//! `rho(r)` (kg/m^3), surrounded by impedance-matched graded cubic PML absorbing layers:
//!
//!   dH/dt = -(1 / mu_0) (curl E + sigma* H)
//!   dE/dt =  (1 / (eps_0 eps_r)) (curl H - sigma E - J_src)
//!
//! On-the-fly single-frequency DFT extracts complex 3D phasors `E(r)` and `H(r)` at the Larmor
//! frequency `f0`, yielding rotating `B1+(r)`, `B1-(r)`, point SAR, IEEE/IEC 62704-1 mass-averaged
//! 10g local SAR, and conservative multi-channel VOP matrices directly consumable by `vlab check`.

use crate::cpml::{Cpml, Profile, Stretch, fitting};
use crate::{
    complex::cmul,
    error::{Error, Kind},
    vop::{Complex, VopModel},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MU0: f64 = 1.256_637_062_12e-6;
pub const C0: f64 = 299_792_458.0;

/// Maximum grid voxels allowed in a single 3D FDTD run to bound RAM cleanly.
const MAX_FDTD_VOXELS: usize = 2_000_000;

/// One harmonic RF current-density source voxel `J(t) = Re[amp * exp(i (2 pi f t + phase))]`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentSource {
    /// Grid index `[ix, iy, iz]` in the total FDTD grid (including PML padding if any).
    pub cell: [usize; 3],
    /// Axis component: `0 = Jx`, `1 = Jy`, `2 = Jz`.
    pub axis: usize,
    /// Peak current density amplitude in A/m^2.
    pub amplitude_a_m2: f64,
    /// Drive phase in radians.
    #[serde(default)]
    pub phase_rad: f64,
}

/// Heterogeneous 3D electromagnetic voxel phantom on a uniform cubic grid (`dx = dy = dz`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmGrid {
    pub dims: [usize; 3],
    /// Isotropic spatial cell size `dx` in metres.
    pub dx_m: f64,
    /// Relative dielectric permittivity `eps_r >= 1.0` per voxel (`nx * ny * nz`, x-fastest).
    pub eps_r: Vec<f64>,
    /// Electrical conductivity `sigma >= 0.0` in S/m per voxel.
    pub sigma_s_m: Vec<f64>,
    /// Tissue mass density `rho >= 0.0` in kg/m^3 (`0.0` = air/background, excluded from SAR).
    pub rho_kg_m3: Vec<f64>,
}

impl EmGrid {
    pub fn voxel_count(&self) -> usize {
        self.dims[0].saturating_mul(self.dims[1]).saturating_mul(self.dims[2])
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.dims.iter().any(|&d| d < 3) {
            return Err(Kind::Usage.error("EmGrid dims must all be >= 3"));
        }
        if !self.dx_m.is_finite() || self.dx_m <= 0.0 {
            return Err(Kind::Usage.error("EmGrid dx_m must be finite and > 0"));
        }
        let n = self.voxel_count();
        if n > MAX_FDTD_VOXELS {
            return Err(Kind::Refused
                .error(format!("EmGrid voxel count {n} exceeds FDTD cap {MAX_FDTD_VOXELS}")));
        }
        if self.eps_r.len() != n || self.sigma_s_m.len() != n || self.rho_kg_m3.len() != n {
            return Err(Kind::Usage.error("EmGrid property arrays must match nx * ny * nz"));
        }
        if self.eps_r.iter().any(|&v| !v.is_finite() || v < 1.0)
            || self.sigma_s_m.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.rho_kg_m3.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(
                Kind::Usage.error("EmGrid requires finite eps_r >= 1, sigma >= 0, and rho >= 0")
            );
        }
        Ok(())
    }

    /// Convenience builder for a 3D heterogeneous dielectric sphere (e.g. 7T brain phantom)
    /// centered in an air-padded box.
    pub fn dielectric_sphere(
        dims: [usize; 3],
        dx_m: f64,
        radius_m: f64,
        eps_r_tissue: f64,
        sigma_tissue: f64,
        rho_tissue: f64,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let mut eps_r = vec![1.0; n];
        let mut sigma_s_m = vec![0.0; n];
        let mut rho_kg_m3 = vec![0.0; n];
        let c = [0.5 * (nx as f64 - 1.0), 0.5 * (ny as f64 - 1.0), 0.5 * (nz as f64 - 1.0)];
        let r2 = (radius_m / dx_m).powi(2);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let dx = ix as f64 - c[0];
                    let dy = iy as f64 - c[1];
                    let dz = iz as f64 - c[2];
                    if dx * dx + dy * dy + dz * dz <= r2 {
                        let idx = (iz * ny + iy) * nx + ix;
                        eps_r[idx] = eps_r_tissue;
                        sigma_s_m[idx] = sigma_tissue;
                        rho_kg_m3[idx] = rho_tissue;
                    }
                }
            }
        }
        Self { dims, dx_m, eps_r, sigma_s_m, rho_kg_m3 }
    }
}

/// Configuration for a 3D FDTD harmonic EM run.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FdtdConfig {
    /// RF carrier frequency in Hz (e.g. `297.2e6` for 7T 1H).
    pub freq_hz: f64,
    /// Number of time steps to run (`0` = automatic steady-state + 1 full DFT period).
    pub n_steps: usize,
    /// Courant stability factor in `(0, 0.99]` (default `0.95` of `dx / (sqrt(3) * c0)`).
    pub courant: f64,
    /// Thickness of the absorbing layer (CPML) in cells on each face (default `4`), inside the grid.
    pub pml_cells: usize,
    /// Target averaging mass in kg for local SAR (default `0.010` kg = 10 g).
    pub sar_mass_kg: f64,
    /// Use Apple Silicon Metal GPU acceleration when compiled with `--features metal` (default `false`).
    #[serde(default)]
    pub use_metal: bool,
}

impl Default for FdtdConfig {
    fn default() -> Self {
        Self {
            freq_hz: 297.2e6,
            n_steps: 0,
            courant: 0.95,
            pml_cells: 4,
            sar_mass_kg: 0.010,
            use_metal: false,
        }
    }
}

/// Complex phasor field and SAR output of one 3D FDTD simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FdtdResult {
    pub dims: [usize; 3],
    pub dx_m: f64,
    pub dt_s: f64,
    pub steps_run: usize,
    /// Complex electric field phasors at the voxel centres `[voxel][axis]` (`[re, im]`, V/m).
    pub e_field: Vec<[[f64; 2]; 3]>,
    /// Complex magnetic field phasors at the voxel centres `[voxel][axis]` (`[re, im]`, A/m).
    pub h_field: Vec<[[f64; 2]; 3]>,
    /// Rotating transmit field `B1+ = (mu0/2)(Hx + i Hy)` in tesla (`[re, im]`).
    pub b1_plus_t: Vec<[f64; 2]>,
    /// Rotating receive field `B1- = conj((mu0/2)(Hx - i Hy))` in tesla (`[re, im]`).
    pub b1_minus_t: Vec<[f64; 2]>,
    /// Unaveraged point SAR `sigma |E|^2 / (2 rho)` in W/kg (`0` in air).
    pub point_sar_w_kg: Vec<f64>,
    /// Mass-averaged local SAR (default 10g cubic average) in W/kg.
    pub sar_10g_w_kg: Vec<f64>,
    /// Whole-tissue mass-averaged SAR in W/kg.
    pub whole_body_sar_w_kg: f64,
    /// Peak 10g local SAR in W/kg.
    pub peak_sar_10g_w_kg: f64,
}

struct FdtdSchedule {
    dt: f64,
    n_steps: usize,
    dft_start: usize,
    dft_len: usize,
    ramp_steps: usize,
}

struct UniformYeeCoeffs {
    ca: Vec<f64>,
    cb: Vec<f64>,
    /// `dt / mu0`, the same everywhere: H has no loss, also not in the absorbing layer.
    db: f64,
}

/// Largest time step up to `dt_max` that divides the period, and the number of steps in a period.
/// Over a window that is not a whole period the field at the drive frequency would depend on where
/// the window ends.
pub(crate) fn whole_period_step(freq_hz: f64, dt_max: f64) -> (f64, usize) {
    let steps = (1.0 / (freq_hz * dt_max)).ceil().max(8.0);
    (1.0 / (freq_hz * steps), steps as usize)
}

fn validate_uniform_fdtd(
    grid: &EmGrid,
    sources: &[CurrentSource],
    cfg: FdtdConfig,
) -> Result<FdtdSchedule, Error> {
    grid.validate()?;
    if !cfg.freq_hz.is_finite() || cfg.freq_hz <= 0.0 {
        return Err(Kind::Usage.error("FdtdConfig freq_hz must be finite and > 0"));
    }
    if !cfg.courant.is_finite() || cfg.courant <= 0.0 || cfg.courant > 0.99 {
        return Err(Kind::Usage.error("FdtdConfig courant must be in (0, 0.99]"));
    }
    if sources.is_empty() {
        return Err(Kind::Usage.error("FDTD requires at least one CurrentSource"));
    }
    let [nx, ny, nz] = grid.dims;
    for src in sources {
        if src.axis > 2
            || src.cell[0] >= nx
            || src.cell[1] >= ny
            || src.cell[2] >= nz
            || !src.amplitude_a_m2.is_finite()
            || !src.phase_rad.is_finite()
        {
            return Err(Kind::Usage.error("invalid CurrentSource cell, axis, or amplitude"));
        }
    }
    let dt = cfg.courant * grid.dx_m / (3.0_f64.sqrt() * C0);
    let (dt, steps_per_period) = whole_period_step(cfg.freq_hz, dt);
    let diag_cells = ((nx * nx + ny * ny + nz * nz) as f64).sqrt();
    let auto_steps = ((diag_cells * 3.0) as usize).max(2 * steps_per_period) + steps_per_period;
    let n_steps = if cfg.n_steps == 0 { auto_steps } else { cfg.n_steps.max(steps_per_period) };
    let dft_start = n_steps.saturating_sub(steps_per_period);
    let dft_len = (n_steps - dft_start).max(1);
    let ramp_steps = (steps_per_period / 2).max(4);
    Ok(FdtdSchedule { dt, n_steps, dft_start, dft_len, ramp_steps })
}

fn build_uniform_yee_coeffs(grid: &EmGrid, dt: f64) -> UniformYeeCoeffs {
    let [nx, ny, nz] = grid.dims;
    let n = nx * ny * nz;
    let mut ca = vec![1.0_f64; n];
    let mut cb = vec![0.0_f64; n];
    for idx in 0..n {
        let eps = EPS0 * grid.eps_r[idx];
        let e_loss = 0.5 * grid.sigma_s_m[idx] * dt / eps;
        ca[idx] = (1.0 - e_loss) / (1.0 + e_loss);
        cb[idx] = (dt / eps) / (1.0 + e_loss);
    }
    UniformYeeCoeffs { ca, cb, db: dt / MU0 }
}

type FieldPhasors = (Vec<[Complex; 3]>, Vec<[Complex; 3]>);

fn run_uniform_fdtd_metal(
    grid: &EmGrid,
    pml_cells: usize,
    omega: f64,
    sched: &FdtdSchedule,
    coeffs: &UniformYeeCoeffs,
    sources: &[CurrentSource],
) -> Result<FieldPhasors, Error> {
    if !crate::metal::is_available() {
        return Err(Kind::Refused
            .error("build vlab with `--features metal` on macOS for Metal GPU 3D FDTD"));
    }
    let [nx, ny, nz] = grid.dims;
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let coeffs_f4: Vec<[f32; 4]> =
        (0..n).map(|i| [coeffs.ca[i] as f32, coeffs.cb[i] as f32, 1.0, coeffs.db as f32]).collect();
    let gpu_srcs: Vec<crate::metal::Fdtd3DSourceC> = sources
        .iter()
        .map(|s| crate::metal::Fdtd3DSourceC {
            idx: (s.cell[2] * stride_z + s.cell[1] * stride_y + s.cell[0]) as u32,
            axis: s.axis as u32,
            amp: s.amplitude_a_m2 as f32,
            phase: s.phase_rad as f32,
        })
        .collect();
    let params = crate::metal::Fdtd3DGpuParamsC {
        nx: nx as u32,
        ny: ny as u32,
        nz: nz as u32,
        n_sources: gpu_srcs.len() as u32,
        inv_dx: (1.0 / grid.dx_m) as f32,
        dt_s: sched.dt as f32,
        omega: omega as f32,
        _pad: 0.0,
    };
    let cells = fitting(grid.dims, pml_cells);
    let layer: Vec<[f32; 4]> = grid
        .dims
        .iter()
        .flat_map(|&len| {
            let p = Profile::new(&vec![grid.dx_m; len], cells, sched.dt, omega);
            let row = |(h, e): (Stretch, Stretch)| [h.b, h.c, e.b, e.c].map(|v| v as f32);
            p.half.into_iter().zip(p.edge).map(row).collect::<Vec<_>>()
        })
        .collect();
    let (e_re, e_im, h_re, h_im) = crate::metal::fdtd_3d_gpu(
        &params,
        sched.n_steps as u32,
        sched.dft_start as u32,
        sched.ramp_steps as u32,
        &coeffs_f4,
        &layer,
        &gpu_srcs,
    )?;
    let mut e_acc = vec![[[0.0_f64; 2]; 3]; n];
    let mut h_acc = vec![[[0.0_f64; 2]; 3]; n];
    for i in 0..n {
        for a in 0..3 {
            e_acc[i][a] = [f64::from(e_re[i][a]), f64::from(e_im[i][a])];
            h_acc[i][a] = [f64::from(h_re[i][a]), f64::from(h_im[i][a])];
        }
    }
    Ok((e_acc, h_acc))
}

fn run_uniform_fdtd_cpu(
    dims: [usize; 3],
    inv_dx: f64,
    omega: f64,
    sched: &FdtdSchedule,
    coeffs: &UniformYeeCoeffs,
    sources: &[CurrentSource],
    mut layer: Cpml,
) -> FieldPhasors {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let use_par = n >= 32_768 && nz >= 8;

    let mut ex = vec![0.0_f64; n];
    let mut ey = vec![0.0_f64; n];
    let mut ez = vec![0.0_f64; n];
    let mut hx = vec![0.0_f64; n];
    let mut hy = vec![0.0_f64; n];
    let mut hz = vec![0.0_f64; n];
    let mut e_acc = vec![[[0.0_f64; 2]; 3]; n];
    let mut h_acc = vec![[[0.0_f64; 2]; 3]; n];
    type FieldSlices<'a> = (usize, ((&'a mut [f64], &'a mut [f64]), &'a mut [f64]));
    type AccSlices<'a> = (usize, (&'a mut [[Complex; 3]], &'a mut [[Complex; 3]]));

    for step in 0..sched.n_steps {
        let (ex_ref, ey_ref, ez_ref): (&[f64], &[f64], &[f64]) = (&ex, &ey, &ez);
        let db = coeffs.db;
        let update_h_slice = |(iz, ((hx_z, hy_z), hz_z)): FieldSlices<'_>| {
            let z_base = iz * stride_z;
            let z_next = if iz + 1 < nz { (iz + 1) * stride_z } else { z_base };
            for iy in 0..ny {
                let y_off = iy * stride_y;
                let y_next = if iy + 1 < ny { (iy + 1) * stride_y } else { y_off };
                for ix in 0..nx {
                    let x_next = if ix + 1 < nx { ix + 1 } else { ix };
                    let i = y_off + ix;
                    let g = z_base + i;
                    let d_ez_dy = (ez_ref[z_base + y_next + ix] - ez_ref[g]) * inv_dx;
                    let d_ey_dz = (ey_ref[z_next + i] - ey_ref[g]) * inv_dx;
                    hx_z[i] -= db * (d_ez_dy - d_ey_dz);

                    let d_ex_dz = (ex_ref[z_next + i] - ex_ref[g]) * inv_dx;
                    let d_ez_dx = (ez_ref[z_base + y_off + x_next] - ez_ref[g]) * inv_dx;
                    hy_z[i] -= db * (d_ex_dz - d_ez_dx);

                    let d_ey_dx = (ey_ref[z_base + y_off + x_next] - ey_ref[g]) * inv_dx;
                    let d_ex_dy = (ex_ref[z_base + y_next + ix] - ex_ref[g]) * inv_dx;
                    hz_z[i] -= db * (d_ey_dx - d_ex_dy);
                }
            }
        };
        if use_par {
            hx.par_chunks_mut(stride_z)
                .zip(hy.par_chunks_mut(stride_z))
                .zip(hz.par_chunks_mut(stride_z))
                .enumerate()
                .for_each(update_h_slice);
        } else {
            hx.chunks_mut(stride_z)
                .zip(hy.chunks_mut(stride_z))
                .zip(hz.chunks_mut(stride_z))
                .enumerate()
                .for_each(update_h_slice);
        }

        layer.after_h([&mut hx, &mut hy, &mut hz], [&ex, &ey, &ez], db);

        let (hx_ref, hy_ref, hz_ref): (&[f64], &[f64], &[f64]) = (&hx, &hy, &hz);
        let (ca_ref, cb_ref): (&[f64], &[f64]) = (&coeffs.ca, &coeffs.cb);
        let update_e_slice = |(iz, ((ex_z, ey_z), ez_z)): FieldSlices<'_>| {
            if iz == 0 || iz + 1 == nz {
                ex_z.fill(0.0);
                ey_z.fill(0.0);
                ez_z.fill(0.0);
                return;
            }
            let z_base = iz * stride_z;
            let z_prev = (iz - 1) * stride_z;
            for iy in 1..(ny - 1) {
                let y_off = iy * stride_y;
                let y_prev = (iy - 1) * stride_y;
                for ix in 1..(nx - 1) {
                    let i = y_off + ix;
                    let g = z_base + i;
                    let d_hz_dy = (hz_ref[g] - hz_ref[z_base + y_prev + ix]) * inv_dx;
                    let d_hy_dz = (hy_ref[g] - hy_ref[z_prev + i]) * inv_dx;
                    ex_z[i] = ca_ref[g] * ex_z[i] + cb_ref[g] * (d_hz_dy - d_hy_dz);

                    let d_hx_dz = (hx_ref[g] - hx_ref[z_prev + i]) * inv_dx;
                    let d_hz_dx = (hz_ref[g] - hz_ref[g - 1]) * inv_dx;
                    ey_z[i] = ca_ref[g] * ey_z[i] + cb_ref[g] * (d_hx_dz - d_hz_dx);

                    let d_hy_dx = (hy_ref[g] - hy_ref[g - 1]) * inv_dx;
                    let d_hx_dy = (hx_ref[g] - hx_ref[z_base + y_prev + ix]) * inv_dx;
                    ez_z[i] = ca_ref[g] * ez_z[i] + cb_ref[g] * (d_hy_dx - d_hx_dy);
                }
            }
        };
        if use_par {
            ex.par_chunks_mut(stride_z)
                .zip(ey.par_chunks_mut(stride_z))
                .zip(ez.par_chunks_mut(stride_z))
                .enumerate()
                .for_each(update_e_slice);
        } else {
            ex.chunks_mut(stride_z)
                .zip(ey.chunks_mut(stride_z))
                .zip(ez.chunks_mut(stride_z))
                .enumerate()
                .for_each(update_e_slice);
        }

        layer.after_e([&mut ex, &mut ey, &mut ez], [&hx, &hy, &hz], [&coeffs.cb; 3]);

        let t_e = (step as f64 + 1.0) * sched.dt;
        let ramp = if step < sched.ramp_steps {
            0.5 * (1.0
                - (std::f64::consts::PI * (step as f64 + 1.0) / sched.ramp_steps as f64).cos())
        } else {
            1.0
        };
        for src in sources {
            let idx = src.cell[2] * stride_z + src.cell[1] * stride_y + src.cell[0];
            let j_val = ramp * src.amplitude_a_m2 * (omega * t_e + src.phase_rad).cos();
            let delta = -coeffs.cb[idx] * j_val;
            match src.axis {
                0 => ex[idx] += delta,
                1 => ey[idx] += delta,
                _ => ez[idx] += delta,
            }
        }

        if step >= sched.dft_start {
            let (se, ce) = (omega * t_e).sin_cos();
            let (sh, ch) = (omega * (step as f64 + 0.5) * sched.dt).sin_cos();
            let (ex_r, ey_r, ez_r): (&[f64], &[f64], &[f64]) = (&ex, &ey, &ez);
            let (hx_r, hy_r, hz_r): (&[f64], &[f64], &[f64]) = (&hx, &hy, &hz);
            let acc_slice = |(iz, (ea_z, ha_z)): AccSlices<'_>| {
                let base = iz * stride_z;
                for i in 0..stride_z {
                    let g = base + i;
                    ea_z[i][0][0] += ex_r[g] * ce;
                    ea_z[i][0][1] -= ex_r[g] * se;
                    ea_z[i][1][0] += ey_r[g] * ce;
                    ea_z[i][1][1] -= ey_r[g] * se;
                    ea_z[i][2][0] += ez_r[g] * ce;
                    ea_z[i][2][1] -= ez_r[g] * se;

                    ha_z[i][0][0] += hx_r[g] * ch;
                    ha_z[i][0][1] -= hx_r[g] * sh;
                    ha_z[i][1][0] += hy_r[g] * ch;
                    ha_z[i][1][1] -= hy_r[g] * sh;
                    ha_z[i][2][0] += hz_r[g] * ch;
                    ha_z[i][2][1] -= hz_r[g] * sh;
                }
            };
            if use_par {
                e_acc
                    .par_chunks_mut(stride_z)
                    .zip(h_acc.par_chunks_mut(stride_z))
                    .enumerate()
                    .for_each(acc_slice);
            } else {
                e_acc
                    .chunks_mut(stride_z)
                    .zip(h_acc.chunks_mut(stride_z))
                    .enumerate()
                    .for_each(acc_slice);
            }
        }
    }
    (e_acc, h_acc)
}

/// Fields of a Yee lattice at the centres of its voxels.
///
/// The lattice stores the components of index `(i, j, k)` at different places: `Ex` at
/// `(i+1/2, j, k)`, `Hx` at `(i, j+1/2, k+1/2)`, and so on. B1+ and |E|^2 need all components at one
/// point. In the centre `(i+1/2, j+1/2, k+1/2)` each E component is the mean of the four voxel
/// edges along its axis, as in IEC 62704-1, and each H component that of the two faces across its
/// axis. Both means run in directions in which the component is continuous between materials. The
/// last layer has no neighbour and keeps its own value.
pub(crate) fn fields_at_voxel_centres(
    [nx, ny, nz]: [usize; 3],
    e: &[[Complex; 3]],
    h: &[[Complex; 3]],
) -> (Vec<[Complex; 3]>, Vec<[Complex; 3]>) {
    let stride = [1, nx, nx * ny];
    let centre = |g: usize| {
        let at = [g % nx, g / nx % ny, g / (nx * ny)];
        let step: [usize; 3] =
            std::array::from_fn(|a| if at[a] + 1 < [nx, ny, nz][a] { stride[a] } else { 0 });
        let e_c = std::array::from_fn(|a| {
            let (b, c) = (step[(a + 1) % 3], step[(a + 2) % 3]);
            std::array::from_fn(|p| {
                0.25 * (e[g][a][p] + e[g + b][a][p] + e[g + c][a][p] + e[g + b + c][a][p])
            })
        });
        let h_c = std::array::from_fn(|a| {
            std::array::from_fn(|p| 0.5 * (h[g][a][p] + h[g + step[a]][a][p]))
        });
        (e_c, h_c)
    };
    (0..nx * ny * nz).into_par_iter().map(centre).unzip()
}

fn finalize_uniform_fdtd(
    grid: &EmGrid,
    e_acc: Vec<[Complex; 3]>,
    h_acc: Vec<[Complex; 3]>,
    sched: &FdtdSchedule,
    cfg: FdtdConfig,
) -> FdtdResult {
    let n = grid.voxel_count();
    let norm = 2.0 / sched.dft_len as f64;
    let mut b1_plus_t = vec![[0.0_f64; 2]; n];
    let mut b1_minus_t = vec![[0.0_f64; 2]; n];
    let mut point_sar_w_kg = vec![0.0_f64; n];
    let mut tot_power = 0.0_f64;
    let mut tot_mass = 0.0_f64;
    let vox_vol = grid.dx_m.powi(3);
    let h_mu = 0.5 * MU0;
    let (mut e_acc, mut h_acc) = fields_at_voxel_centres(grid.dims, &e_acc, &h_acc);

    for i in 0..n {
        for a in 0..3 {
            e_acc[i][a][0] *= norm;
            e_acc[i][a][1] *= norm;
            h_acc[i][a][0] *= norm;
            h_acc[i][a][1] *= norm;
        }
        let hx_c = h_acc[i][0];
        let hy_c = h_acc[i][1];
        b1_plus_t[i] = [h_mu * (hx_c[0] - hy_c[1]), h_mu * (hx_c[1] + hy_c[0])];
        let bm = [h_mu * (hx_c[0] + hy_c[1]), h_mu * (hx_c[1] - hy_c[0])];
        b1_minus_t[i] = [bm[0], -bm[1]];

        let rho = grid.rho_kg_m3[i];
        if rho > 0.0 {
            let e2: f64 = (0..3).map(|a| e_acc[i][a][0].powi(2) + e_acc[i][a][1].powi(2)).sum();
            let p_density = 0.5 * grid.sigma_s_m[i] * e2;
            point_sar_w_kg[i] = p_density / rho;
            tot_power += p_density * vox_vol;
            tot_mass += rho * vox_vol;
        }
    }

    let sar_10g_w_kg = average_sar_mass(grid, &point_sar_w_kg, cfg.sar_mass_kg);
    let peak_sar_10g_w_kg = sar_10g_w_kg.iter().copied().fold(0.0_f64, f64::max);
    let whole_body_sar_w_kg = if tot_mass > 0.0 { tot_power / tot_mass } else { 0.0 };

    FdtdResult {
        dims: grid.dims,
        dx_m: grid.dx_m,
        dt_s: sched.dt,
        steps_run: sched.n_steps,
        e_field: e_acc,
        h_field: h_acc,
        b1_plus_t,
        b1_minus_t,
        point_sar_w_kg,
        sar_10g_w_kg,
        whole_body_sar_w_kg,
        peak_sar_10g_w_kg,
    }
}

/// Run a 3D heterogeneous FDTD Maxwell simulation for the supplied RF current sources.
pub fn simulate_em_fdtd(
    grid: &EmGrid,
    sources: &[CurrentSource],
    cfg: FdtdConfig,
) -> Result<FdtdResult, Error> {
    let sched = validate_uniform_fdtd(grid, sources, cfg)?;
    let coeffs = build_uniform_yee_coeffs(grid, sched.dt);
    let inv_dx = 1.0 / grid.dx_m;
    let omega = TAU * cfg.freq_hz;
    let (e_acc, h_acc) = if cfg.use_metal {
        run_uniform_fdtd_metal(grid, cfg.pml_cells, omega, &sched, &coeffs, sources)?
    } else {
        let widths = grid.dims.map(|n| vec![grid.dx_m; n]);
        let widths = widths.each_ref().map(Vec::as_slice);
        let layer = Cpml::new(widths, cfg.pml_cells, sched.dt, omega);
        run_uniform_fdtd_cpu(grid.dims, inv_dx, omega, &sched, &coeffs, sources, layer)
    };
    Ok(finalize_uniform_fdtd(grid, e_acc, h_acc, &sched, cfg))
}

/// Indexing of summed-area tables (integral volumes): entry `(x, y, z)` holds the sum over all
/// voxels below `x`, `y` and `z`, so a table has one entry more than the grid along each axis.
#[derive(Clone, Copy)]
struct BoxTables {
    dims: [usize; 3],
    s_y: usize,
    s_z: usize,
}

/// Averaging cube around one voxel that holds just the target mass.
struct AveragingCube {
    /// Voxel layers around the centre; the outermost counts for a part.
    radius: usize,
    mass: f64,
    /// Table entries per axis (as offsets) with their weights: outer and inner edge on both sides.
    edges: [[(usize, f64); 4]; 3],
}

impl AveragingCube {
    /// The integral over the cube of the density behind a table.
    fn sum(&self, table: impl Fn(usize) -> f64) -> f64 {
        let [xs, ys, zs] = &self.edges;
        let mut total = 0.0;
        for &(z, wz) in zs {
            for &(y, wy) in ys {
                for &(x, wx) in xs {
                    let w = wz * wy * wx;
                    if w != 0.0 {
                        total += w * table(z + y + x);
                    }
                }
            }
        }
        total
    }
}

impl BoxTables {
    fn new(dims: [usize; 3]) -> Self {
        BoxTables { dims, s_y: dims[0] + 1, s_z: (dims[0] + 1) * (dims[1] + 1) }
    }

    fn len(&self) -> usize {
        self.s_z * (self.dims[2] + 1)
    }

    /// First and last-plus-one voxel per axis of the cube with `radius` layers, within the grid.
    fn span(&self, at: [usize; 3], radius: usize) -> [(usize, usize); 3] {
        std::array::from_fn(|a| {
            (at[a].saturating_sub(radius), (at[a] + radius + 1).min(self.dims[a]))
        })
    }

    /// Sum over whole voxels, from the eight corners.
    fn whole<T: Copy, S: std::iter::Sum<T>>(
        &self,
        table: &[T],
        span: [(usize, usize); 3],
        signed: impl Fn(T, bool) -> T,
    ) -> S {
        let [(x0, x1), (y0, y1), (z0, z1)] = span;
        [
            (x1, y1, z1, false),
            (x1, y1, z0, true),
            (x1, y0, z1, true),
            (x0, y1, z1, true),
            (x1, y0, z0, false),
            (x0, y1, z0, false),
            (x0, y0, z1, false),
            (x0, y0, z0, true),
        ]
        .into_iter()
        .map(|(x, y, z, minus)| signed(table[z * self.s_z + y * self.s_y + x], minus))
        .sum()
    }

    fn mass(&self, table: &[f64], span: [(usize, usize); 3]) -> f64 {
        self.whole(table, span, |v, minus| if minus { -v } else { v })
    }

    /// The cube around voxel `at` whose tissue weighs `target` (IEC 62704-1). It grows evenly on
    /// all sides; its last layer counts for the fraction that completes the mass. Whole layers
    /// alone would weigh up to several times the target and thin out the peak. A voxel that already
    /// weighs enough, and tissue that never does, are taken whole.
    fn cube(&self, masses: &[f64], at_voxel: [usize; 3], target: f64) -> AveragingCube {
        // The smallest number of layers that holds the target.
        let (mut radius, mut high) = (0, self.dims.into_iter().max().unwrap_or(0));
        while radius < high {
            let mid = (radius + high) / 2;
            if self.mass(masses, self.span(at_voxel, mid)) >= target {
                high = mid;
            } else {
                radius = mid + 1;
            }
        }
        let outer = self.span(at_voxel, radius);
        let full = self.mass(masses, outer);
        let part = |f: f64, mass: f64| {
            let inner = if radius == 0 { outer } else { self.span(at_voxel, radius - 1) };
            let stride = [1, self.s_y, self.s_z];
            let edges = std::array::from_fn(|a| {
                let s = stride[a];
                [
                    (outer[a].1 * s, f),
                    (inner[a].1 * s, 1.0 - f),
                    (inner[a].0 * s, f - 1.0),
                    (outer[a].0 * s, -f),
                ]
            });
            AveragingCube { radius, mass, edges }
        };
        if radius == 0 || full <= target {
            return part(1.0, full);
        }
        // The mass is a cubic of the fraction, fixed by four values (Newton differences in 3 f). It
        // only rises, so halving the interval closes in on the target.
        let at = |f: f64| part(f, 0.0).sum(|i| masses[i]);
        let m = [
            self.mass(masses, self.span(at_voxel, radius - 1)),
            at(1.0 / 3.0),
            at(2.0 / 3.0),
            full,
        ];
        let d = [m[1] - m[0], m[2] - 2.0 * m[1] + m[0], m[3] - 3.0 * (m[2] - m[1]) - m[0]];
        let cubic = |f: f64| {
            let u = 3.0 * f;
            m[0] + u * (d[0] + (u - 1.0) / 2.0 * (d[1] + (u - 2.0) / 3.0 * d[2]))
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..40 {
            let f = 0.5 * (lo + hi);
            if cubic(f) >= target {
                hi = f;
            } else {
                lo = f;
            }
        }
        let mass = part(hi, 0.0).sum(|i| masses[i]);
        part(hi, mass)
    }
}

/// IEEE/IEC 62704-1 cubic mass-averaged local SAR around every tissue voxel (`rho > 0`), over a
/// concentric cube with exactly `target_mass_kg` of tissue (e.g. 0.010 kg); its outermost voxel
/// layer counts in part.
///
/// Uses 3D summed-area tables (integral volumes) and a binary search over the radius, `O(N log R)`
/// parallelized across z-slices.
pub fn average_sar_mass(grid: &EmGrid, point_sar: &[f64], target_mass_kg: f64) -> Vec<f64> {
    let [nx, ny, nz] = grid.dims;
    let vox_vol = grid.dx_m.powi(3);
    let tables = BoxTables::new(grid.dims);
    let (s_y, s_z) = (tables.s_y, tables.s_z);

    // 1. Build 3D prefix sums (mass and power) in O(N) time.
    let mut sat_m = vec![0.0_f64; tables.len()];
    let mut sat_p = vec![0.0_f64; tables.len()];
    for iz in 0..nz {
        for iy in 0..ny {
            let mut row_m = 0.0_f64;
            let mut row_p = 0.0_f64;
            let dst_base = (iz + 1) * s_z + (iy + 1) * s_y;
            let src_base = (iz * ny + iy) * nx;
            for ix in 0..nx {
                let rho = grid.rho_kg_m3[src_base + ix];
                if rho > 0.0 {
                    let dm = rho * vox_vol;
                    row_m += dm;
                    row_p += dm * point_sar[src_base + ix];
                }
                let idx = dst_base + (ix + 1);
                sat_m[idx] = row_m + sat_m[idx - s_y] + sat_m[idx - s_z] - sat_m[idx - s_y - s_z];
                sat_p[idx] = row_p + sat_p[idx - s_y] + sat_p[idx - s_z] - sat_p[idx - s_y - s_z];
            }
        }
    }

    // 2. One cube per tissue voxel.
    let mut out = vec![0.0_f64; nx * ny * nz];
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(iz, out_z)| {
        for (i, slot) in out_z.iter_mut().enumerate() {
            if grid.rho_kg_m3[iz * nx * ny + i] <= 0.0 {
                continue;
            }
            let cube = tables.cube(&sat_m, [i % nx, i / nx, iz], target_mass_kg);
            if cube.mass > 0.0 {
                *slot = (cube.sum(|k| sat_p[k]) / cube.mass).max(0.0);
            }
        }
    });
    out
}

/// Configuration for IEEE/IEC 62704-1 mass-averaged 10g Q-matrix VOP compression.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sar10gConfig {
    /// Target averaging mass in kg (default `0.010` kg = 10 g).
    pub target_mass_kg: f64,
    /// Maximum allowed fraction of air voxels inside a valid 10g averaging cube (default `0.10`
    /// per IEEE/IEC 62704-1).
    pub max_air_fraction: f64,
    /// When `true`, exclude surface cubes whose air fraction exceeds `max_air_fraction` whenever
    /// at least one valid interior cube exists. When `false` (conservative MRI safety default),
    /// keep all tissue cubes while still reporting the surface-cube count in `Sar10gVopStats`.
    #[serde(default)]
    pub exclude_high_air_cubes: bool,
}

impl Default for Sar10gConfig {
    fn default() -> Self {
        Self { target_mass_kg: 0.010, max_air_fraction: 0.10, exclude_high_air_cubes: false }
    }
}

/// Diagnostics accompanying 10g-averaged Q-matrix VOP compression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sar10gVopStats {
    pub total_tissue_voxels: usize,
    pub valid_interior_cubes: usize,
    pub high_air_surface_cubes: usize,
    pub included_cubes: usize,
    pub compressed_vops: usize,
    pub worst_q10g_trace: f64,
}

/// Shared flat-buffer Eichfelder-Gebhardt VOP compressor (`V_k = Q_core + eps_over * I`).
#[allow(clippy::too_many_arguments)]
fn compress_flat_q_to_vops(
    grid: &EmGrid,
    channel_results: &[FdtdResult],
    field_t: f64,
    overestimation_frac: f64,
    safety_factor: f64,
    q_head: Vec<Vec<Complex>>,
    flat_q: &[Complex],
    mut order: Vec<(f64, usize)>,
    name_tag: &str,
    source_label: &str,
) -> Result<(VopModel, f64), Error> {
    let ch = channel_results.len();
    let stride = ch * ch;
    if order.is_empty() {
        return Err(Kind::Refused.error("EmGrid contains no conductive tissue voxels for VOPs"));
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    let worst_trace = order[0].0;
    let eps_over = (overestimation_frac * worst_trace).max(1e-12);
    let eps_sq = eps_over * eps_over;
    let mut flat_cores: Vec<Complex> = Vec::new();
    let mut vops: Vec<Vec<Vec<Complex>>> = Vec::new();

    for &(_, slot) in &order {
        let q = &flat_q[slot * stride..(slot + 1) * stride];
        let covered = flat_cores.chunks_exact(stride).any(|core| {
            let mut frob2 = 0.0_f64;
            for (qa, ca) in q.iter().zip(core) {
                let dr = qa[0] - ca[0];
                let di = qa[1] - ca[1];
                frob2 += dr * dr + di * di;
                if frob2 > eps_sq {
                    return false;
                }
            }
            frob2 <= eps_sq
        });
        if !covered {
            flat_cores.extend_from_slice(q);
            let mut v = vec![vec![[0.0_f64; 2]; ch]; ch];
            for a in 0..ch {
                for b in 0..ch {
                    v[a][b] = q[a * ch + b];
                }
                v[a][a][0] += eps_over;
            }
            vops.push(v);
        }
    }

    let max_ut_per_volt: Vec<f64> = channel_results
        .iter()
        .map(|r| {
            r.b1_plus_t
                .iter()
                .enumerate()
                .filter(|&(i, _)| grid.rho_kg_m3[i] > 0.0)
                .map(|(_, b)| b[0].hypot(b[1]) * 1e6)
                .fold(0.0_f64, f64::max)
        })
        .collect();

    let model = VopModel {
        name: format!("{name_tag}_{ch}ch_{:.1}T", field_t),
        source: source_label.into(),
        evidence: Some(crate::vop::Evidence::FieldModel),
        field_t: Some(field_t),
        nucleus: Some("h1".into()),
        channels: ch,
        safety_factor: safety_factor.max(1.0),
        head_safety_factor: Some(1.0),
        volts_per_hz: None,
        max_channel_volts: None,
        default_weights: None,
        max_ut_per_volt: Some(max_ut_per_volt),
        q_head,
        vops,
    };
    Ok((model, worst_trace))
}

/// Build whole-head `Q_head` and Eichfelder-Gebhardt compressed point-Q VOPs directly from
/// per-channel 3D FDTD electric-field solutions `channel_results[ch]`.
///
/// Guarantees conservative upper bound `w^H V_k w >= w^H Q_point(r) w` for all tissue voxels `r`
/// and all transmit shims `w` with overestimation margin `overestimation_frac` (e.g. `0.05` = 5% of
/// worst-case local eigenvalue). Uses flat contiguous matrix storage (zero per-voxel heap churn).
pub fn compress_em_to_vops(
    grid: &EmGrid,
    channel_results: &[FdtdResult],
    field_t: f64,
    overestimation_frac: f64,
    safety_factor: f64,
) -> Result<VopModel, Error> {
    let ch = channel_results.len();
    if ch == 0 || ch > 16 {
        return Err(Kind::Usage.error("compress_em_to_vops requires 1..=16 channels"));
    }
    if !overestimation_frac.is_finite() || overestimation_frac <= 0.0 {
        return Err(Kind::Usage.error("overestimation_frac must be finite and > 0"));
    }
    let n = grid.voxel_count();
    let vox_vol = grid.dx_m.powi(3);
    if channel_results.iter().any(|r| r.e_field.len() != n) {
        return Err(Kind::Usage.error("channel_results grid size does not match EmGrid"));
    }

    // 1. Build per-voxel point Q-matrices in ONE flat buffer (stride = ch * ch) + whole-head Q_head.
    let stride = ch * ch;
    let mut q_head = vec![vec![[0.0_f64; 2]; ch]; ch];
    let mut tot_mass = 0.0_f64;
    let active_est =
        grid.rho_kg_m3.iter().zip(&grid.sigma_s_m).filter(|&(&r, &s)| r > 0.0 && s > 0.0).count();
    let mut flat_q: Vec<Complex> = Vec::with_capacity(active_est * stride);
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(active_est);
    let mut q_buf = vec![[0.0_f64; 2]; stride];

    for i in 0..n {
        let rho = grid.rho_kg_m3[i];
        let sig = grid.sigma_s_m[i];
        if rho <= 0.0 || sig <= 0.0 {
            continue;
        }
        let dm = rho * vox_vol;
        tot_mass += dm;
        let coeff = 0.5 * sig / rho;
        let mut trace = 0.0_f64;
        for a in 0..ch {
            for b in a..ch {
                let mut acc = [0.0; 2];
                for axis in 0..3 {
                    let ea = channel_results[a].e_field[i][axis];
                    let eb = channel_results[b].e_field[i][axis];
                    let prod = cmul([ea[0], -ea[1]], eb);
                    acc[0] += prod[0];
                    acc[1] += prod[1];
                }
                let val = [coeff * acc[0], coeff * acc[1]];
                q_buf[a * ch + b] = val;
                q_buf[b * ch + a] = [val[0], -val[1]];
                q_head[a][b][0] += dm * val[0];
                q_head[a][b][1] += dm * val[1];
                if a != b {
                    q_head[b][a][0] += dm * val[0];
                    q_head[b][a][1] -= dm * val[1];
                } else {
                    trace += val[0];
                }
            }
        }
        if trace > 0.0 {
            let slot = order.len();
            flat_q.extend_from_slice(&q_buf);
            order.push((trace, slot));
        }
    }
    if tot_mass > 0.0 {
        for row in &mut q_head {
            for entry in row {
                entry[0] /= tot_mass;
                entry[1] /= tot_mass;
            }
        }
    }
    let (model, _) = compress_flat_q_to_vops(
        grid,
        channel_results,
        field_t,
        overestimation_frac,
        safety_factor,
        q_head,
        &flat_q,
        order,
        "fdtd_em",
        "vlab 3D FDTD heterogeneous EM + Eichfelder-Gebhardt VOP compression",
    )?;
    Ok(model)
}

/// Build mass-averaged 10g local Q-matrices `Q_10g(r)` via 3D Summed-Area Tables (with
/// IEEE/IEC 62704-1 air-fraction classification) and compress them into sharp conservative VOPs.
///
/// Compared to point-Q VOPs (`compress_em_to_vops`), spatially averaging `dm * Q(r)` over 10g
/// before Eichfelder-Gebhardt compression yields tighter, less conservative local SAR upper bounds
/// while guaranteeing `max_k w^H V_k w >= max_r w^H Q_10g(r) w` for every complex transmit shim `w`.
///
/// `w` is in units of the drive with which `channel_results` were computed (a current density of
/// `amplitude_a_m2` per source), not in volts. `volts_per_hz` therefore stays empty; a user of the
/// model must fill it with the drive units per Hz of its own coil calibration.
pub fn compress_em_10g_to_vops(
    grid: &EmGrid,
    channel_results: &[FdtdResult],
    field_t: f64,
    overestimation_frac: f64,
    safety_factor: f64,
    sar_cfg: Sar10gConfig,
) -> Result<VopModel, Error> {
    let (model, _) = compress_em_10g_to_vops_with_stats(
        grid,
        channel_results,
        field_t,
        overestimation_frac,
        safety_factor,
        sar_cfg,
    )?;
    Ok(model)
}

/// Same as [`compress_em_10g_to_vops`], also returning IEEE/IEC 62704-1 cube statistics.
pub fn compress_em_10g_to_vops_with_stats(
    grid: &EmGrid,
    channel_results: &[FdtdResult],
    field_t: f64,
    overestimation_frac: f64,
    safety_factor: f64,
    sar_cfg: Sar10gConfig,
) -> Result<(VopModel, Sar10gVopStats), Error> {
    grid.validate()?;
    let ch = channel_results.len();
    if ch == 0 || ch > 16 {
        return Err(Kind::Usage.error("compress_em_10g_to_vops requires 1..=16 channels"));
    }
    if !overestimation_frac.is_finite() || overestimation_frac <= 0.0 {
        return Err(Kind::Usage.error("overestimation_frac must be finite and > 0"));
    }
    if !sar_cfg.target_mass_kg.is_finite() || sar_cfg.target_mass_kg <= 0.0 {
        return Err(Kind::Usage.error("Sar10gConfig target_mass_kg must be finite and > 0"));
    }
    if !sar_cfg.max_air_fraction.is_finite() || !(0.0..=1.0).contains(&sar_cfg.max_air_fraction) {
        return Err(Kind::Usage.error("Sar10gConfig max_air_fraction must lie in [0, 1]"));
    }
    let [nx, ny, nz] = grid.dims;
    let n = nx * ny * nz;
    if channel_results.iter().any(|r| r.e_field.len() != n) {
        return Err(Kind::Usage.error("channel_results grid size does not match EmGrid"));
    }

    let vox_vol = grid.dx_m.powi(3);
    // Pack only the unique real components (ch*(ch+1)/2) and strictly off-diagonal imaginary
    // components (ch*(ch-1)/2) in voxel-interleaved layout (`idx * n_comp + c`) for L1 locality!
    let n_re = ch * (ch + 1) / 2;
    let n_im = ch * (ch - 1) / 2;
    let n_comp = n_re + n_im;
    let tables = BoxTables::new(grid.dims);
    let (s_y, s_z, sat_len) = (tables.s_y, tables.s_z, tables.len());

    // 1. Build 3D Summed-Area Tables for tissue mass, tissue voxel count, and voxel-interleaved
    //    unique Hermitian entries of `dm * Q_point(v) = 0.5 * sigma * dV * E_a^H E_b` in O(C^2 N).
    let mut sat_m = vec![0.0_f64; sat_len];
    let mut sat_cnt = vec![std::num::Wrapping(0u32); sat_len];
    let mut sat_q = vec![0.0_f64; sat_len * n_comp];
    let mut q_head = vec![vec![[0.0_f64; 2]; ch]; ch];
    let mut tot_mass = 0.0_f64;
    let mut total_tissue_voxels = 0usize;

    let mut row_q = vec![0.0_f64; n_comp];
    for iz in 0..nz {
        for iy in 0..ny {
            let mut row_m = 0.0_f64;
            let mut row_c = std::num::Wrapping(0u32);
            row_q.fill(0.0);
            let dst_base = (iz + 1) * s_z + (iy + 1) * s_y;
            let src_base = (iz * ny + iy) * nx;
            for ix in 0..nx {
                let g = src_base + ix;
                let rho = grid.rho_kg_m3[g];
                let sig = grid.sigma_s_m[g];
                if rho > 0.0 {
                    let dm = rho * vox_vol;
                    row_m += dm;
                    row_c += 1;
                    tot_mass += dm;
                    total_tissue_voxels += 1;
                    if sig > 0.0 {
                        let w_pow = 0.5 * sig * vox_vol;
                        let mut p_re = 0usize;
                        let mut p_im = n_re;
                        for a in 0..ch {
                            for b in a..ch {
                                let mut acc = [0.0; 2];
                                for axis in 0..3 {
                                    let ea = channel_results[a].e_field[g][axis];
                                    let eb = channel_results[b].e_field[g][axis];
                                    let prod = cmul([ea[0], -ea[1]], eb);
                                    acc[0] += prod[0];
                                    acc[1] += prod[1];
                                }
                                let vr = w_pow * acc[0];
                                row_q[p_re] += vr;
                                p_re += 1;
                                q_head[a][b][0] += vr;
                                if a != b {
                                    let vi = w_pow * acc[1];
                                    row_q[p_im] += vi;
                                    p_im += 1;
                                    q_head[a][b][1] += vi;
                                    q_head[b][a][0] += vr;
                                    q_head[b][a][1] -= vi;
                                }
                            }
                        }
                    }
                }
                let idx = dst_base + (ix + 1);
                sat_m[idx] = row_m + sat_m[idx - s_y] + sat_m[idx - s_z] - sat_m[idx - s_y - s_z];
                sat_cnt[idx] =
                    row_c + sat_cnt[idx - s_y] + sat_cnt[idx - s_z] - sat_cnt[idx - s_y - s_z];
                let o_cur = idx * n_comp;
                let o_y = (idx - s_y) * n_comp;
                let o_z = (idx - s_z) * n_comp;
                let o_yz = (idx - s_y - s_z) * n_comp;
                for c in 0..n_comp {
                    sat_q[o_cur + c] = row_q[c] + sat_q[o_y + c] + sat_q[o_z + c] - sat_q[o_yz + c];
                }
            }
        }
    }
    if tot_mass > 0.0 {
        for row in &mut q_head {
            for entry in row {
                entry[0] /= tot_mass;
                entry[1] /= tot_mass;
            }
        }
    }

    // 2. Query Q_10g(r) in parallel across z-slices, over the same cubes as `average_sar_mass`, and
    //    IEEE/IEC 62704-1 air-fraction classification.
    let stride = ch * ch;
    struct SliceQ10g {
        flat: Vec<Complex>,
        traces: Vec<(f64, bool)>,
    }
    let slices: Vec<SliceQ10g> = (0..nz)
        .into_par_iter()
        .map(|iz| {
            let mut flat = Vec::new();
            let mut traces = Vec::new();
            let mut q_buf = vec![[0.0_f64; 2]; stride];
            let z_off = iz * nx * ny;
            for iy in 0..ny {
                let row_off = z_off + iy * nx;
                for ix in 0..nx {
                    let g = row_off + ix;
                    if grid.rho_kg_m3[g] <= 0.0 {
                        continue;
                    }
                    let cube = tables.cube(&sat_m, [ix, iy, iz], sar_cfg.target_mass_kg);
                    let mass = cube.mass;
                    if mass <= 0.0 {
                        continue;
                    }
                    let span = tables.span([ix, iy, iz], cube.radius);
                    let tot_voxels: usize = span.iter().map(|&(from, to)| to - from).product();
                    let tissue_voxels: std::num::Wrapping<u32> =
                        tables.whole(&sat_cnt, span, |v, minus| if minus { -v } else { v });
                    let air_frac = 1.0 - (tissue_voxels.0 as f64 / tot_voxels.max(1) as f64);
                    let valid_air = air_frac <= sar_cfg.max_air_fraction + 1e-12;
                    let q_sum = |c: usize| cube.sum(|k| sat_q[k * n_comp + c]);

                    let inv_m = 1.0 / mass;
                    let mut trace = 0.0_f64;
                    let mut p_re = 0usize;
                    let mut p_im = n_re;
                    for a in 0..ch {
                        for b in a..ch {
                            let vr = q_sum(p_re) * inv_m;
                            p_re += 1;
                            let vi = if a == b {
                                0.0
                            } else {
                                let v = q_sum(p_im) * inv_m;
                                p_im += 1;
                                v
                            };
                            let val = [if a == b { vr.max(0.0) } else { vr }, vi];
                            q_buf[a * ch + b] = val;
                            q_buf[b * ch + a] = [val[0], -val[1]];
                            if a == b {
                                trace += val[0];
                            }
                        }
                    }
                    if trace > 0.0 {
                        flat.extend_from_slice(&q_buf);
                        traces.push((trace, valid_air));
                    }
                }
            }
            SliceQ10g { flat, traces }
        })
        .collect();

    let total_cubes: usize = slices.iter().map(|s| s.traces.len()).sum();
    let valid_interior_cubes: usize =
        slices.iter().flat_map(|s| s.traces.iter()).filter(|&&(_, ok)| ok).count();
    let high_air_surface_cubes = total_cubes.saturating_sub(valid_interior_cubes);
    let filter_surface = sar_cfg.exclude_high_air_cubes && valid_interior_cubes > 0;

    let mut flat_q = Vec::with_capacity(total_cubes * stride);
    let mut order = Vec::with_capacity(total_cubes);
    for sl in slices {
        for (local_i, &(trace, valid_air)) in sl.traces.iter().enumerate() {
            if filter_surface && !valid_air {
                continue;
            }
            let slot = order.len();
            flat_q.extend_from_slice(&sl.flat[local_i * stride..(local_i + 1) * stride]);
            order.push((trace, slot));
        }
    }
    let included_cubes = order.len();
    let (model, worst_q10g_trace) = compress_flat_q_to_vops(
        grid,
        channel_results,
        field_t,
        overestimation_frac,
        safety_factor,
        q_head,
        &flat_q,
        order,
        "fdtd_em_10g",
        "vlab 3D FDTD 10g-averaged Q-matrix + IEEE 62704-1 air check + Eichfelder-Gebhardt VOP compression",
    )?;
    let stats = Sar10gVopStats {
        total_tissue_voxels,
        valid_interior_cubes,
        high_air_surface_cubes,
        included_cubes,
        compressed_vops: model.vops.len(),
        worst_q10g_trace,
    };
    Ok((model, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_centres_are_exact_for_a_linear_field() {
        let dims = [4, 3, 5];
        let slope = [[1.0, -2.0, 0.5], [0.3, 1.7, -1.1], [-0.6, 0.9, 2.0]];
        let value = |a: usize, r: [f64; 3]| -> Complex {
            let v: f64 = (0..3).map(|x| slope[a][x] * r[x]).sum();
            [1.0 + v, 2.0 - 3.0 * v]
        };
        // E_a lies halfway along edge a, H_a in the middle of the face across a.
        let sample = |along: f64, across: f64| -> Vec<[Complex; 3]> {
            (0..60)
                .map(|g| {
                    let at = [g % 4, g / 4 % 3, g / 12];
                    std::array::from_fn(|a| {
                        value(
                            a,
                            std::array::from_fn(|x| {
                                at[x] as f64 + if x == a { along } else { across }
                            }),
                        )
                    })
                })
                .collect()
        };
        let (e, h) = fields_at_voxel_centres(dims, &sample(0.5, 0.0), &sample(0.0, 0.5));
        for g in 0..60 {
            let at = [g % 4, g / 4 % 3, g / 12];
            if (0..3).any(|x| at[x] + 1 == dims[x]) {
                continue;
            }
            for a in 0..3 {
                let want = value(a, at.map(|v| v as f64 + 0.5));
                for (got, name) in [(e[g][a], "E"), (h[g][a], "H")] {
                    let off = (got[0] - want[0]).hypot(got[1] - want[1]);
                    assert!(off < 1e-12, "{name}{a} at {at:?}: {got:?}, expected {want:?}");
                }
            }
        }
    }

    #[test]
    fn steady_field_does_not_depend_on_where_the_run_stops() {
        let n = 21;
        let zero = vec![0.0; n * n * n];
        let grid = EmGrid {
            dims: [n; 3],
            dx_m: 0.01,
            eps_r: vec![1.0; n * n * n],
            sigma_s_m: zero.clone(),
            rho_kg_m3: zero,
        };
        let src = CurrentSource { cell: [10; 3], axis: 2, amplitude_a_m2: 1000.0, phase_rad: 0.0 };
        let run = |n_steps: usize| {
            let cfg = FdtdConfig {
                freq_hz: 1e9,
                n_steps,
                courant: 0.9,
                pml_cells: 6,
                use_metal: false,
                ..Default::default()
            };
            simulate_em_fdtd(&grid, &[src], cfg).unwrap()
        };
        let (a, b) = (run(900), run(914));
        let i = (10 * n + 10) * n + 14;
        let (x, y) = (a.e_field[i][2], b.e_field[i][2]);
        let off = (x[0] - y[0]).hypot(x[1] - y[1]) / x[0].hypot(x[1]);
        assert!(off < 1e-3, "{off:.2e}");
    }

    #[test]
    fn fdtd_runs_on_small_grid_and_rejects_empty_sources() {
        let grid = EmGrid::dielectric_sphere([7, 7, 7], 0.02, 0.04, 40.0, 0.5, 1040.0);
        let cfg = FdtdConfig {
            freq_hz: 127.74e6,
            n_steps: 12,
            courant: 0.9,
            pml_cells: 2,
            use_metal: false,
            ..Default::default()
        };
        // No sources must be cleanly refused rather than returning NaN/panicking.
        assert!(simulate_em_fdtd(&grid, &[], cfg).is_err());

        let src = CurrentSource { cell: [2, 3, 3], axis: 2, amplitude_a_m2: 1.0, phase_rad: 0.0 };
        let res = simulate_em_fdtd(&grid, &[src], cfg).expect("small FDTD run");
        assert_eq!(res.e_field.len(), 7 * 7 * 7);
        assert!(res.peak_sar_10g_w_kg.is_finite() && res.peak_sar_10g_w_kg > 0.0);
    }

    /// Field of a Hertzian dipole along z in vacuum with moment `I dl`, for exp(+i omega t):
    /// `H_phi = I dl k^2 / (4 pi) sin(theta) (i / kr + 1 / (kr)^2) exp(-i k r)`. B1+ is then
    /// `(mu0 / 2) i H_phi exp(i phi)`, zero on the axis. With the components read at different
    /// places of the lattice it was 10 to 22% of the value at the equator there.
    #[test]
    fn hertzian_dipole_in_vacuum_matches_theory_on_absolute_scale() {
        let (n, dx, freq) = (61, 0.01, 1e9);
        let air = vec![0.0; n * n * n];
        let grid = EmGrid {
            dims: [n; 3],
            dx_m: dx,
            eps_r: vec![1.0; n * n * n],
            sigma_s_m: air.clone(),
            rho_kg_m3: air,
        };
        let c = n / 2;
        let src = CurrentSource { cell: [c; 3], axis: 2, amplitude_a_m2: 1000.0, phase_rad: 0.0 };
        let cfg = FdtdConfig {
            freq_hz: freq,
            n_steps: 900,
            courant: 0.9,
            pml_cells: 12,
            use_metal: false,
            ..Default::default()
        };
        let res = simulate_em_fdtd(&grid, &[src], cfg).unwrap();
        let k = TAU * freq / C0;
        let moment = 1000.0 * dx.powi(3);
        let exact = |r: [f64; 3]| -> Complex {
            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let (kr, rho) = (k * d, r[0].hypot(r[1]));
            let a = 0.5 * MU0 * moment * k * k / (4.0 * std::f64::consts::PI) * rho / d;
            let h = cmul([a / (kr * kr), a / kr], [kr.cos(), -kr.sin()]);
            // Times i exp(i phi). The solver sets the current of a step half a step early.
            let lead = 0.5 * TAU * freq * res.dt_s;
            cmul(cmul(h, [-r[1] / rho, r[0] / rho]), [lead.cos(), lead.sin()])
        };
        // The source current runs along the edge from node (c, c, c) to (c, c, c + 1).
        let at = |ix: usize, iy: usize, iz: usize| {
            let r = [ix as f64 - c as f64 + 0.5, iy as f64 - c as f64 + 0.5, iz as f64 - c as f64]
                .map(|v| v * dx);
            ((iz * n + iy) * n + ix, r)
        };
        let around = |a: usize, b: usize| {
            [(c + a, c + b), (c - 1 - b, c + a), (c - 1 - a, c - 1 - b), (c + b, c - 1 - a)]
        };
        for d in 4..=8 {
            let equator = exact(at(c + d, c, c).1);
            let equator = equator[0].hypot(equator[1]);
            // Every voxel on its own: a mean over the quarter turns would hide components that sit
            // half a voxel apart. The absorbing layer reflects up to 4% of the equator; the
            // diagonal is the cleanest direction, and there the half voxel cost 5 to 9%.
            for (a, b, iz, limit) in [
                (d, d, c, 0.02),
                (d, 0, c, 0.05),
                (d, 0, c + d, 0.05),
                (0, 0, c + d, 0.05),
                (0, 0, c - d, 0.05),
            ] {
                for (ix, iy) in around(a, b) {
                    let (i, r) = at(ix, iy, iz);
                    let (got, want) = (res.b1_plus_t[i], exact(r));
                    let off = (got[0] - want[0]).hypot(got[1] - want[1]) / equator;
                    assert!(off < limit, "B1+ in voxel ({ix}, {iy}, {iz}): {off:.3} off");
                }
            }
        }
    }

    /// The averaging cube used to grow by whole layers: at 4 mm it weighed 22.8 g instead of 10 g
    /// and a peak that falls off over 10 mm came out at 0.67 of its true 10 g mean.
    #[test]
    fn averaging_cube_weighs_the_target_at_any_voxel_size() {
        let rho = 1040.0;
        for dx in [2e-3_f64, 3e-3, 4e-3, 5e-3, 1e-2] {
            let n = 2 * (0.03 / dx).round() as usize + 1;
            let count = n * n * n;
            let c = n / 2;
            let len = 0.01;
            // Mean of exp(-|x| / len) over each voxel, along each axis.
            let layer = |i: usize| {
                let d = i.abs_diff(c) as f64 * dx;
                let e = |x: f64| len * (1.0 - (-x / len).exp());
                if i == c {
                    2.0 * e(0.5 * dx) / dx
                } else {
                    (e(d + 0.5 * dx) - e(d - 0.5 * dx)) / dx
                }
            };
            let sar: Vec<f64> =
                (0..count).map(|g| layer(g % n) * layer(g / n % n) * layer(g / (n * n))).collect();
            let grid = EmGrid {
                dims: [n; 3],
                dx_m: dx,
                eps_r: vec![1.0; count],
                sigma_s_m: vec![1.0; count],
                rho_kg_m3: vec![rho; count],
            };
            let got = average_sar_mass(&grid, &sar, 0.010)[(c * n + c) * n + c];
            // A cube of 10 g has a half edge of 10.63 mm; within a voxel the SAR is constant.
            let half = 0.5 * (0.010_f64 / rho).cbrt();
            let line: f64 = (0..n)
                .map(|i| {
                    let mid = (i as f64 - c as f64) * dx;
                    let (from, to) = ((mid - 0.5 * dx).max(-half), (mid + 0.5 * dx).min(half));
                    layer(i) * (to - from).max(0.0)
                })
                .sum();
            let want = (line / (2.0 * half)).powi(3);
            assert!((got / want - 1.0).abs() < 1e-9, "dx={dx}: {got} vs {want}");
        }
    }
}
