//! Advanced 3D FDTD EM Solver: Non-Uniform (Graded) Yee Grid, Lumped-Element Coil Circuit
//! Co-Simulation (R, L, C, Resistive Voltage Ports), and Multi-Port S-Parameter Extraction.
//!
//! Extends [`super::em_fdtd`] with:
//! - Stretched/graded 3D Cartesian Yee grids (`dx[i], dy[j], dz[k]`) for sub-mm resolution around
//!   coil ports, wires, or implants without paying uniform fine-grid memory/time across the bore,
//! - Semi-implicit Piket-May / Taflove lumped-element circuit updates (`Resistor`, `Capacitor`,
//!   energy-conserving trapezoidal `Inductor`, and Thevenin `VoltagePort`) coupled directly into
//!   Maxwell's curl equations,
//! - Full multi-port complex scattering matrix `S_ij` (return loss `S11`, coupling/isolation `S12`)
//!   computed via Kurokawa power waves `a = (V + Z0 I)/(2 sqrt(Z0))`, `b = (V - Z0 I)/(2 sqrt(Z0))`.

use crate::{
    complex::{cdiv, cmul},
    cpml::Cpml,
    em_fdtd::{C0, CurrentSource, EPS0, EmGrid, FdtdConfig, MU0, fields_at_voxel_centres},
    error::{Error, Kind},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

const MAX_FDTD_VOXELS: usize = 2_000_000;

/// Heterogeneous 3D electromagnetic grid with non-uniform cell widths `dx[i], dy[j], dz[k]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NonUniformEmGrid {
    pub dx_m: Vec<f64>,
    pub dy_m: Vec<f64>,
    pub dz_m: Vec<f64>,
    /// Relative dielectric permittivity `eps_r >= 1.0` per voxel (`nx * ny * nz`, x-fastest).
    pub eps_r: Vec<f64>,
    /// Electrical conductivity `sigma >= 0.0` in S/m per voxel.
    pub sigma_s_m: Vec<f64>,
    /// Tissue mass density `rho >= 0.0` in kg/m^3 (`0.0` = air/background).
    pub rho_kg_m3: Vec<f64>,
}

impl NonUniformEmGrid {
    pub fn dims(&self) -> [usize; 3] {
        [self.dx_m.len(), self.dy_m.len(), self.dz_m.len()]
    }

    pub fn voxel_count(&self) -> usize {
        self.dx_m.len().saturating_mul(self.dy_m.len()).saturating_mul(self.dz_m.len())
    }

    pub fn validate(&self) -> Result<(), Error> {
        let [nx, ny, nz] = self.dims();
        if nx < 3 || ny < 3 || nz < 3 {
            return Err(Kind::Usage.error("NonUniformEmGrid dims must all be >= 3"));
        }
        if self.dx_m.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.dy_m.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.dz_m.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(Kind::Usage.error("NonUniformEmGrid cell widths must be finite and > 0"));
        }
        let n = self.voxel_count();
        if n > MAX_FDTD_VOXELS {
            return Err(Kind::Refused.error(format!(
                "NonUniformEmGrid voxel count {n} exceeds FDTD cap {MAX_FDTD_VOXELS}"
            )));
        }
        if self.eps_r.len() != n || self.sigma_s_m.len() != n || self.rho_kg_m3.len() != n {
            return Err(Kind::Usage.error("NonUniformEmGrid arrays must match nx * ny * nz"));
        }
        if self.eps_r.iter().any(|&v| !v.is_finite() || v < 1.0)
            || self.sigma_s_m.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.rho_kg_m3.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(Kind::Usage
                .error("NonUniformEmGrid requires finite eps_r >= 1, sigma >= 0, and rho >= 0"));
        }
        Ok(())
    }

    /// Convert a uniform [`EmGrid`] into an equivalent [`NonUniformEmGrid`].
    pub fn from_uniform(g: &EmGrid) -> Self {
        Self {
            dx_m: vec![g.dx_m; g.dims[0]],
            dy_m: vec![g.dx_m; g.dims[1]],
            dz_m: vec![g.dx_m; g.dims[2]],
            eps_r: g.eps_r.clone(),
            sigma_s_m: g.sigma_s_m.clone(),
            rho_kg_m3: g.rho_kg_m3.clone(),
        }
    }

    /// Build a symmetric graded 3D air grid with fine resolution `fine_dx_m` within
    /// `fine_half_cells` of the center along each axis, smoothly stretched outward by
    /// `stretch_ratio` (clamped to `[1.0, 1.5]`) up to `max_dx_m`.
    pub fn graded_around_center(
        dims: [usize; 3],
        fine_dx_m: f64,
        fine_half_cells: usize,
        stretch_ratio: f64,
        max_dx_m: f64,
    ) -> Self {
        let ratio = stretch_ratio.clamp(1.0, 1.5);
        let build_axis = |len: usize| -> Vec<f64> {
            let mid = len / 2;
            (0..len)
                .map(|i| {
                    let dist = i.abs_diff(mid);
                    if dist <= fine_half_cells {
                        fine_dx_m
                    } else {
                        let extra = (dist - fine_half_cells) as i32;
                        (fine_dx_m * ratio.powi(extra)).min(max_dx_m)
                    }
                })
                .collect()
        };
        let dx_m = build_axis(dims[0]);
        let dy_m = build_axis(dims[1]);
        let dz_m = build_axis(dims[2]);
        let n = dims[0] * dims[1] * dims[2];
        Self {
            dx_m,
            dy_m,
            dz_m,
            eps_r: vec![1.0; n],
            sigma_s_m: vec![0.0; n],
            rho_kg_m3: vec![0.0; n],
        }
    }

    /// Physical cell-center coordinates `(xc, yc, zc)` along each axis, centered at 0.
    pub fn axis_centers(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let centers = |w: &[f64]| -> Vec<f64> {
            let tot: f64 = w.iter().sum();
            let mut acc = -0.5 * tot;
            w.iter()
                .map(|&d| {
                    let c = acc + 0.5 * d;
                    acc += d;
                    c
                })
                .collect()
        };
        (centers(&self.dx_m), centers(&self.dy_m), centers(&self.dz_m))
    }

    /// Fill a dielectric sphere of radius `radius_m` centered at `(0, 0, 0)` on the graded grid.
    pub fn fill_dielectric_sphere(
        &mut self,
        radius_m: f64,
        eps_r_tissue: f64,
        sigma_tissue: f64,
        rho_tissue: f64,
    ) {
        let (xc, yc, zc) = self.axis_centers();
        let [nx, ny, _nz] = self.dims();
        let r2 = radius_m * radius_m;
        for (iz, &z) in zc.iter().enumerate() {
            for (iy, &y) in yc.iter().enumerate() {
                for (ix, &x) in xc.iter().enumerate() {
                    if x * x + y * y + z * z <= r2 {
                        let idx = (iz * ny + iy) * nx + ix;
                        self.eps_r[idx] = eps_r_tissue;
                        self.sigma_s_m[idx] = sigma_tissue;
                        self.rho_kg_m3[idx] = rho_tissue;
                    }
                }
            }
        }
    }
}

/// Lumped circuit component embedded on a single Yee electric-field edge.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum LumpedKind {
    /// Linear resistor `R` in ohms (`> 0`).
    Resistor { r_ohm: f64 },
    /// Linear capacitor `C` in farads (`> 0`).
    Capacitor { c_f: f64 },
    /// Linear inductor `L` in henries (`> 0`), integrated with energy-conserving trapezoidal rule.
    Inductor { l_h: f64 },
    /// Thevenin harmonic voltage port `V_s(t) = v_amp * cos(2 pi f t + phase_rad)` in series with
    /// source/termination resistance `r_source_ohm > 0`. Set `v_amp = 0` for a passive load port.
    VoltagePort {
        r_source_ohm: f64,
        v_amp: f64,
        #[serde(default)]
        phase_rad: f64,
    },
}

/// Placement of a [`LumpedKind`] component on Yee edge `cell` along `axis` (`0=Ex, 1=Ey, 2=Ez`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LumpedElement {
    pub cell: [usize; 3],
    pub axis: usize,
    pub kind: LumpedKind,
}

/// Complex port voltage, current, and Kurokawa power waves recorded at a `VoltagePort`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortMeasurement {
    /// Index into the input `lumped` slice.
    pub element_index: usize,
    /// Complex port voltage phasor `V_p = E * dl` (V).
    pub voltage_v: [f64; 2],
    /// Complex port current phasor flowing into the network `I_p = (V_s - V_p) / R_s` (A).
    pub current_a: [f64; 2],
    /// Complex input impedance `Z_in = V_p / I_p` (ohms) when driven.
    pub impedance_ohm: [f64; 2],
}

/// Output of a non-uniform 3D FDTD + lumped-circuit co-simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NonUniformFdtdResult {
    pub dims: [usize; 3],
    pub dt_s: f64,
    pub steps_run: usize,
    pub e_field: Vec<[[f64; 2]; 3]>,
    pub h_field: Vec<[[f64; 2]; 3]>,
    pub b1_plus_t: Vec<[f64; 2]>,
    pub b1_minus_t: Vec<[f64; 2]>,
    pub point_sar_w_kg: Vec<f64>,
    pub whole_body_sar_w_kg: f64,
    pub ports: Vec<PortMeasurement>,
}

/// Multi-port RF coil S-parameter result at frequency `freq_hz` and reference impedance `z0_ohm`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SParameterResult {
    pub freq_hz: f64,
    pub z0_ohm: f64,
    pub n_ports: usize,
    /// Complex scattering matrix `s_matrix[i][j]` (`[re, im]`).
    pub s_matrix: Vec<Vec<[f64; 2]>>,
    /// Return loss `20 log10(|S_ii|)` in dB per port.
    pub return_loss_db: Vec<f64>,
    /// Maximum inter-port coupling `max_{i != j} |S_ij|` (linear).
    pub max_coupling_linear: f64,
    /// Worst-case passivity column norm `max_j sum_i |S_ij|^2` (<= 1 for passive networks).
    pub max_column_power: f64,
}

struct NonUniformSchedule {
    dt: f64,
    n_steps: usize,
    dft_start: usize,
    dft_len: usize,
    ramp_steps: usize,
    dx_dual: Vec<f64>,
    dy_dual: Vec<f64>,
    dz_dual: Vec<f64>,
    inv_dx: Vec<f64>,
    inv_dy: Vec<f64>,
    inv_dz: Vec<f64>,
    inv_dx_d: Vec<f64>,
    inv_dy_d: Vec<f64>,
    inv_dz_d: Vec<f64>,
}

struct InductorState {
    idx: usize,
    axis: usize,
    inv_area: f64,
    di_coeff: f64,
    i_curr: f64,
    e_prev: f64,
}

struct PortState {
    element_index: usize,
    idx: usize,
    axis: usize,
    dl: f64,
    r_source: f64,
    src_scale: f64,
    v_amp: f64,
    phase_rad: f64,
    v_acc: [f64; 2],
    vs_acc: [f64; 2],
}

struct NonUniformCoeffs {
    ca: [Vec<f64>; 3],
    cb: [Vec<f64>; 3],
    /// `dt / mu0`, the same everywhere.
    db: f64,
    inductors: Vec<InductorState>,
    ports: Vec<PortState>,
}

fn validate_nonuniform_fdtd(
    grid: &NonUniformEmGrid,
    sources: &[CurrentSource],
    lumped: &[LumpedElement],
    cfg: FdtdConfig,
) -> Result<NonUniformSchedule, Error> {
    grid.validate()?;
    if !cfg.freq_hz.is_finite() || cfg.freq_hz <= 0.0 {
        return Err(Kind::Usage.error("FdtdConfig freq_hz must be finite and > 0"));
    }
    if !cfg.courant.is_finite() || cfg.courant <= 0.0 || cfg.courant > 0.99 {
        return Err(Kind::Usage.error("FdtdConfig courant must be in (0, 0.99]"));
    }
    let has_active_port = lumped
        .iter()
        .any(|el| matches!(el.kind, LumpedKind::VoltagePort { v_amp, .. } if v_amp != 0.0));
    if sources.is_empty() && !has_active_port {
        return Err(Kind::Usage
            .error("non-uniform FDTD requires at least one CurrentSource or driven VoltagePort"));
    }

    let [nx, ny, nz] = grid.dims();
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
    for el in lumped {
        if el.axis > 2
            || el.cell[0] == 0
            || el.cell[0] + 1 >= nx
            || el.cell[1] == 0
            || el.cell[1] + 1 >= ny
            || el.cell[2] == 0
            || el.cell[2] + 1 >= nz
        {
            return Err(Kind::Usage.error(
                "LumpedElement cell must lie strictly inside the grid (not on PEC outer boundary)",
            ));
        }
        match el.kind {
            LumpedKind::Resistor { r_ohm } if !r_ohm.is_finite() || r_ohm <= 0.0 => {
                return Err(Kind::Usage.error("Resistor r_ohm must be finite and > 0"));
            }
            LumpedKind::Capacitor { c_f } if !c_f.is_finite() || c_f <= 0.0 => {
                return Err(Kind::Usage.error("Capacitor c_f must be finite and > 0"));
            }
            LumpedKind::Inductor { l_h } if !l_h.is_finite() || l_h <= 0.0 => {
                return Err(Kind::Usage.error("Inductor l_h must be finite and > 0"));
            }
            LumpedKind::VoltagePort { r_source_ohm, v_amp, phase_rad }
                if !r_source_ohm.is_finite()
                    || r_source_ohm <= 0.0
                    || !v_amp.is_finite()
                    || !phase_rad.is_finite() =>
            {
                return Err(Kind::Usage.error("VoltagePort parameters invalid"));
            }
            _ => {}
        }
    }

    let dual = |w: &[f64]| -> Vec<f64> {
        (0..w.len()).map(|i| if i == 0 { w[0] } else { 0.5 * (w[i - 1] + w[i]) }).collect()
    };
    let dx_dual = dual(&grid.dx_m);
    let dy_dual = dual(&grid.dy_m);
    let dz_dual = dual(&grid.dz_m);
    let inv_dx: Vec<f64> = grid.dx_m.iter().map(|&d| 1.0 / d).collect();
    let inv_dy: Vec<f64> = grid.dy_m.iter().map(|&d| 1.0 / d).collect();
    let inv_dz: Vec<f64> = grid.dz_m.iter().map(|&d| 1.0 / d).collect();
    let inv_dx_d: Vec<f64> = dx_dual.iter().map(|&d| 1.0 / d).collect();
    let inv_dy_d: Vec<f64> = dy_dual.iter().map(|&d| 1.0 / d).collect();
    let inv_dz_d: Vec<f64> = dz_dual.iter().map(|&d| 1.0 / d).collect();

    let dx_min = grid.dx_m.iter().copied().fold(f64::INFINITY, f64::min);
    let dy_min = grid.dy_m.iter().copied().fold(f64::INFINITY, f64::min);
    let dz_min = grid.dz_m.iter().copied().fold(f64::INFINITY, f64::min);
    let inv_cfl =
        (1.0 / (dx_min * dx_min) + 1.0 / (dy_min * dy_min) + 1.0 / (dz_min * dz_min)).sqrt();
    let (dt, steps_per_period) =
        crate::em_fdtd::whole_period_step(cfg.freq_hz, cfg.courant / (C0 * inv_cfl));
    let lx: f64 = grid.dx_m.iter().sum();
    let ly: f64 = grid.dy_m.iter().sum();
    let lz: f64 = grid.dz_m.iter().sum();
    let diag_m = (lx * lx + ly * ly + lz * lz).sqrt();
    let transit_steps = ((3.0 * diag_m / (C0 * dt)) as usize).max(2 * steps_per_period);
    let auto_steps = transit_steps + steps_per_period;
    let n_steps = if cfg.n_steps == 0 { auto_steps } else { cfg.n_steps.max(steps_per_period) };
    let dft_start = n_steps.saturating_sub(steps_per_period);
    let dft_len = (n_steps - dft_start).max(1);
    let ramp_steps = (steps_per_period / 2).max(4);

    Ok(NonUniformSchedule {
        dt,
        n_steps,
        dft_start,
        dft_len,
        ramp_steps,
        dx_dual,
        dy_dual,
        dz_dual,
        inv_dx,
        inv_dy,
        inv_dz,
        inv_dx_d,
        inv_dy_d,
        inv_dz_d,
    })
}

fn build_nonuniform_coeffs(
    grid: &NonUniformEmGrid,
    lumped: &[LumpedElement],
    sched: &NonUniformSchedule,
) -> NonUniformCoeffs {
    let [nx, ny, nz] = grid.dims();
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let dt = sched.dt;
    let mut ca = [vec![1.0_f64; n], vec![1.0_f64; n], vec![1.0_f64; n]];
    let mut cb = [vec![0.0_f64; n], vec![0.0_f64; n], vec![0.0_f64; n]];

    let mut inductors: Vec<InductorState> = Vec::new();
    let mut ports: Vec<PortState> = Vec::new();
    let mut edge_deltas: std::collections::HashMap<(usize, usize), (f64, f64)> =
        std::collections::HashMap::with_capacity(lumped.len());

    for (el_i, el) in lumped.iter().enumerate() {
        let [ix, iy, iz] = el.cell;
        let idx = iz * stride_z + iy * stride_y + ix;
        let (dl, area) = match el.axis {
            0 => (grid.dx_m[ix], sched.dy_dual[iy] * sched.dz_dual[iz]),
            1 => (grid.dy_m[iy], sched.dx_dual[ix] * sched.dz_dual[iz]),
            _ => (grid.dz_m[iz], sched.dx_dual[ix] * sched.dy_dual[iy]),
        };
        let entry = edge_deltas.entry((el.axis, idx)).or_insert((0.0, 0.0));
        match el.kind {
            LumpedKind::Resistor { r_ohm } => entry.0 += dl / (r_ohm * area),
            LumpedKind::Capacitor { c_f } => entry.1 += c_f * dl / area,
            LumpedKind::Inductor { l_h } => {
                let beta_l = dt * dl / (4.0 * l_h * area);
                entry.0 += 2.0 * beta_l;
                inductors.push(InductorState {
                    idx,
                    axis: el.axis,
                    inv_area: 1.0 / area,
                    di_coeff: dt * dl / (2.0 * l_h),
                    i_curr: 0.0,
                    e_prev: 0.0,
                });
            }
            LumpedKind::VoltagePort { r_source_ohm, v_amp, phase_rad } => {
                entry.0 += dl / (r_source_ohm * area);
                ports.push(PortState {
                    element_index: el_i,
                    idx,
                    axis: el.axis,
                    dl,
                    r_source: r_source_ohm,
                    src_scale: 1.0 / (r_source_ohm * area),
                    v_amp,
                    phase_rad,
                    v_acc: [0.0; 2],
                    vs_acc: [0.0; 2],
                });
            }
        }
    }

    for idx in 0..n {
        let eps_base = EPS0 * grid.eps_r[idx];
        let e_loss = 0.5 * grid.sigma_s_m[idx] * dt / eps_base;
        let ca0 = (1.0 - e_loss) / (1.0 + e_loss);
        let cb0 = (dt / eps_base) / (1.0 + e_loss);
        for axis in 0..3 {
            ca[axis][idx] = ca0;
            cb[axis][idx] = cb0;
        }
    }
    for ((axis, idx), (dsig, deps)) in edge_deltas {
        let sig_tot = grid.sigma_s_m[idx] + dsig;
        let eps_tot = EPS0 * grid.eps_r[idx] + deps;
        let e_loss = 0.5 * sig_tot * dt / eps_tot;
        ca[axis][idx] = (1.0 - e_loss) / (1.0 + e_loss);
        cb[axis][idx] = (dt / eps_tot) / (1.0 + e_loss);
    }

    NonUniformCoeffs { ca, cb, db: dt / MU0, inductors, ports }
}

type FieldPhasors = (Vec<[[f64; 2]; 3]>, Vec<[[f64; 2]; 3]>);

fn run_nonuniform_fdtd_loop(
    dims: [usize; 3],
    omega: f64,
    sched: &NonUniformSchedule,
    coeffs: &mut NonUniformCoeffs,
    sources: &[CurrentSource],
    mut layer: Cpml,
) -> FieldPhasors {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let use_par = n >= 16_384;

    let mut ex = vec![0.0_f64; n];
    let mut ey = vec![0.0_f64; n];
    let mut ez = vec![0.0_f64; n];
    let mut hx = vec![0.0_f64; n];
    let mut hy = vec![0.0_f64; n];
    let mut hz = vec![0.0_f64; n];
    let mut e_acc = vec![[[0.0_f64; 2]; 3]; n];
    let mut h_acc = vec![[[0.0_f64; 2]; 3]; n];
    type FieldTriple<'a> = ((&'a mut [f64], &'a mut [f64]), &'a mut [f64]);
    type DftPair<'a> = (&'a mut [[[f64; 2]; 3]], &'a mut [[[f64; 2]; 3]]);

    for step in 0..sched.n_steps {
        let (ex_ref, ey_ref, ez_ref): (&[f64], &[f64], &[f64]) = (&ex, &ey, &ez);
        let db = coeffs.db;
        let (inv_dx_r, inv_dy_r, inv_dz_r): (&[f64], &[f64], &[f64]) =
            (&sched.inv_dx, &sched.inv_dy, &sched.inv_dz);
        let update_h_slice = |(iz, ((hx_z, hy_z), hz_z)): (usize, FieldTriple<'_>)| {
            let z_base = iz * stride_z;
            let z_next = if iz + 1 < nz { (iz + 1) * stride_z } else { z_base };
            let idz = inv_dz_r[iz];
            for (iy, &idy) in inv_dy_r.iter().enumerate() {
                let y_off = iy * stride_y;
                let y_next = if iy + 1 < ny { (iy + 1) * stride_y } else { y_off };
                for (ix, &idx_x) in inv_dx_r.iter().enumerate() {
                    let x_next = if ix + 1 < nx { ix + 1 } else { ix };
                    let i = y_off + ix;
                    let g = z_base + i;
                    let d_ez_dy = (ez_ref[z_base + y_next + ix] - ez_ref[g]) * idy;
                    let d_ey_dz = (ey_ref[z_next + i] - ey_ref[g]) * idz;
                    hx_z[i] -= db * (d_ez_dy - d_ey_dz);

                    let d_ex_dz = (ex_ref[z_next + i] - ex_ref[g]) * idz;
                    let d_ez_dx = (ez_ref[z_base + y_off + x_next] - ez_ref[g]) * idx_x;
                    hy_z[i] -= db * (d_ex_dz - d_ez_dx);

                    let d_ey_dx = (ey_ref[z_base + y_off + x_next] - ey_ref[g]) * idx_x;
                    let d_ex_dy = (ex_ref[z_base + y_next + ix] - ex_ref[g]) * idy;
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

        for ind in &mut coeffs.inductors {
            ind.e_prev = match ind.axis {
                0 => ex[ind.idx],
                1 => ey[ind.idx],
                _ => ez[ind.idx],
            };
        }

        let (hx_ref, hy_ref, hz_ref): (&[f64], &[f64], &[f64]) = (&hx, &hy, &hz);
        let (cax, cay, caz): (&[f64], &[f64], &[f64]) =
            (&coeffs.ca[0], &coeffs.ca[1], &coeffs.ca[2]);
        let (cbx, cby, cbz): (&[f64], &[f64], &[f64]) =
            (&coeffs.cb[0], &coeffs.cb[1], &coeffs.cb[2]);
        let (idx_dr, idy_dr, idz_dr): (&[f64], &[f64], &[f64]) =
            (&sched.inv_dx_d, &sched.inv_dy_d, &sched.inv_dz_d);
        let update_e_slice = |(iz, ((ex_z, ey_z), ez_z)): (usize, FieldTriple<'_>)| {
            if iz == 0 || iz + 1 == nz {
                ex_z.fill(0.0);
                ey_z.fill(0.0);
                ez_z.fill(0.0);
                return;
            }
            let z_base = iz * stride_z;
            let z_prev = (iz - 1) * stride_z;
            let idz = idz_dr[iz];
            for (iy, &idy) in idy_dr.iter().enumerate().take(ny - 1).skip(1) {
                let y_off = iy * stride_y;
                let y_prev = (iy - 1) * stride_y;
                for (ix, &idx_x) in idx_dr.iter().enumerate().take(nx - 1).skip(1) {
                    let i = y_off + ix;
                    let g = z_base + i;
                    let d_hz_dy = (hz_ref[g] - hz_ref[z_base + y_prev + ix]) * idy;
                    let d_hy_dz = (hy_ref[g] - hy_ref[z_prev + i]) * idz;
                    ex_z[i] = cax[g] * ex_z[i] + cbx[g] * (d_hz_dy - d_hy_dz);

                    let d_hx_dz = (hx_ref[g] - hx_ref[z_prev + i]) * idz;
                    let d_hz_dx = (hz_ref[g] - hz_ref[g - 1]) * idx_x;
                    ey_z[i] = cay[g] * ey_z[i] + cby[g] * (d_hx_dz - d_hz_dx);

                    let d_hy_dx = (hy_ref[g] - hy_ref[g - 1]) * idx_x;
                    let d_hx_dy = (hx_ref[g] - hx_ref[z_base + y_prev + ix]) * idy;
                    ez_z[i] = caz[g] * ez_z[i] + cbz[g] * (d_hy_dx - d_hx_dy);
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

        let cb = coeffs.cb.each_ref().map(Vec::as_slice);
        layer.after_e([&mut ex, &mut ey, &mut ez], [&hx, &hy, &hz], cb);

        for ind in &mut coeffs.inductors {
            let delta = -coeffs.cb[ind.axis][ind.idx] * ind.i_curr * ind.inv_area;
            let e_new = match ind.axis {
                0 => {
                    ex[ind.idx] += delta;
                    ex[ind.idx]
                }
                1 => {
                    ey[ind.idx] += delta;
                    ey[ind.idx]
                }
                _ => {
                    ez[ind.idx] += delta;
                    ez[ind.idx]
                }
            };
            ind.i_curr += ind.di_coeff * (e_new + ind.e_prev);
        }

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
            let delta = -coeffs.cb[src.axis][idx] * j_val;
            match src.axis {
                0 => ex[idx] += delta,
                1 => ey[idx] += delta,
                _ => ez[idx] += delta,
            }
        }
        for p in &coeffs.ports {
            if p.v_amp != 0.0 {
                let vs = ramp * p.v_amp * (omega * t_e + p.phase_rad).cos();
                let delta = coeffs.cb[p.axis][p.idx] * vs * p.src_scale;
                match p.axis {
                    0 => ex[p.idx] += delta,
                    1 => ey[p.idx] += delta,
                    _ => ez[p.idx] += delta,
                }
            }
        }

        if step >= sched.dft_start {
            let (se, ce) = (omega * t_e).sin_cos();
            let (sh, ch) = (omega * (step as f64 + 0.5) * sched.dt).sin_cos();
            for p in &mut coeffs.ports {
                let e_val = match p.axis {
                    0 => ex[p.idx],
                    1 => ey[p.idx],
                    _ => ez[p.idx],
                };
                let v_edge = e_val * p.dl;
                let vs = if p.v_amp != 0.0 {
                    ramp * p.v_amp * (omega * t_e + p.phase_rad).cos()
                } else {
                    0.0
                };
                p.v_acc[0] += v_edge * ce;
                p.v_acc[1] -= v_edge * se;
                p.vs_acc[0] += vs * ce;
                p.vs_acc[1] -= vs * se;
            }
            let (ex_r, ey_r, ez_r): (&[f64], &[f64], &[f64]) = (&ex, &ey, &ez);
            let (hx_r, hy_r, hz_r): (&[f64], &[f64], &[f64]) = (&hx, &hy, &hz);
            let dft_slice = |(iz, (ea_z, ha_z)): (usize, DftPair<'_>)| {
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
                    .for_each(dft_slice);
            } else {
                e_acc
                    .chunks_mut(stride_z)
                    .zip(h_acc.chunks_mut(stride_z))
                    .enumerate()
                    .for_each(dft_slice);
            }
        }
    }
    (e_acc, h_acc)
}

fn finalize_nonuniform_fdtd(
    grid: &NonUniformEmGrid,
    e_acc: Vec<[[f64; 2]; 3]>,
    h_acc: Vec<[[f64; 2]; 3]>,
    ports: Vec<PortState>,
    sched: &NonUniformSchedule,
) -> NonUniformFdtdResult {
    let [nx, ny, nz] = grid.dims();
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let norm = 2.0 / sched.dft_len as f64;
    let mut b1_plus_t = vec![[0.0_f64; 2]; n];
    let mut b1_minus_t = vec![[0.0_f64; 2]; n];
    let mut point_sar_w_kg = vec![0.0_f64; n];
    let mut tot_power = 0.0_f64;
    let mut tot_mass = 0.0_f64;
    let h_mu = 0.5 * MU0;
    // The faces of a voxel lie at equal distances from its centre, also between unequal voxels.
    let (mut e_acc, mut h_acc) = fields_at_voxel_centres(grid.dims(), &e_acc, &h_acc);

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iz * stride_z + iy * stride_y + ix;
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
                    let vox_vol = grid.dx_m[ix] * grid.dy_m[iy] * grid.dz_m[iz];
                    let e2: f64 =
                        (0..3).map(|a| e_acc[i][a][0].powi(2) + e_acc[i][a][1].powi(2)).sum();
                    let p_density = 0.5 * grid.sigma_s_m[i] * e2;
                    point_sar_w_kg[i] = p_density / rho;
                    tot_power += p_density * vox_vol;
                    tot_mass += rho * vox_vol;
                }
            }
        }
    }

    let port_out: Vec<PortMeasurement> = ports
        .into_iter()
        .map(|p| {
            let v = [p.v_acc[0] * norm, p.v_acc[1] * norm];
            let vs = [p.vs_acc[0] * norm, p.vs_acc[1] * norm];
            let i_cur = [(vs[0] - v[0]) / p.r_source, (vs[1] - v[1]) / p.r_source];
            let i_mag2 = i_cur[0] * i_cur[0] + i_cur[1] * i_cur[1];
            let z_in = if i_mag2 > 1e-30 { cdiv(v, i_cur) } else { [0.0, 0.0] };
            PortMeasurement {
                element_index: p.element_index,
                voltage_v: v,
                current_a: i_cur,
                impedance_ohm: z_in,
            }
        })
        .collect();

    NonUniformFdtdResult {
        dims: grid.dims(),
        dt_s: sched.dt,
        steps_run: sched.n_steps,
        e_field: e_acc,
        h_field: h_acc,
        b1_plus_t,
        b1_minus_t,
        point_sar_w_kg,
        whole_body_sar_w_kg: if tot_mass > 0.0 { tot_power / tot_mass } else { 0.0 },
        ports: port_out,
    }
}

/// Run a non-uniform 3D FDTD Maxwell + lumped-element circuit co-simulation.
pub fn simulate_em_fdtd_nonuniform(
    grid: &NonUniformEmGrid,
    sources: &[CurrentSource],
    lumped: &[LumpedElement],
    cfg: FdtdConfig,
) -> Result<NonUniformFdtdResult, Error> {
    let sched = validate_nonuniform_fdtd(grid, sources, lumped, cfg)?;
    let mut coeffs = build_nonuniform_coeffs(grid, lumped, &sched);
    let omega = TAU * cfg.freq_hz;
    let layer = Cpml::new([&grid.dx_m, &grid.dy_m, &grid.dz_m], cfg.pml_cells, sched.dt, omega);
    let (e_acc, h_acc) =
        run_nonuniform_fdtd_loop(grid.dims(), omega, &sched, &mut coeffs, sources, layer);
    Ok(finalize_nonuniform_fdtd(grid, e_acc, h_acc, coeffs.ports, &sched))
}

/// Compute the full complex `P x P` scattering matrix `S` of a multi-port RF coil embedded on a
/// [`NonUniformEmGrid`] by exciting each port in `port_elements` one at a time while terminating
/// all other ports in `z0_ohm` (solving `S = B A^{-1}` in Kurokawa power-wave coordinates).
pub fn compute_s_parameters(
    grid: &NonUniformEmGrid,
    passive_elements: &[LumpedElement],
    ports: &[([usize; 3], usize)],
    z0_ohm: f64,
    cfg: FdtdConfig,
) -> Result<SParameterResult, Error> {
    if ports.is_empty() || ports.len() > 16 {
        return Err(Kind::Usage.error("compute_s_parameters requires 1..=16 ports"));
    }
    if !z0_ohm.is_finite() || z0_ohm <= 0.0 {
        return Err(Kind::Usage.error("z0_ohm must be finite and > 0"));
    }
    let p_cnt = ports.len();
    let inv_2sqrt_z0 = 1.0 / (2.0 * z0_ohm.sqrt());
    // Columns of A and B matrices (column j = excitation of port j).
    let mut a_mat = vec![vec![[0.0_f64; 2]; p_cnt]; p_cnt];
    let mut b_mat = vec![vec![[0.0_f64; 2]; p_cnt]; p_cnt];

    // Excitations across ports are completely independent; parallelize across ports on compact
    // grids (`<= 32k` voxels) where each single FDTD solve runs serially without Rayon thrashing!
    type PortWaveCol = Vec<(usize, [f64; 2], [f64; 2])>;
    let run_drive = |drive: usize| -> Result<PortWaveCol, Error> {
        let mut elems = passive_elements.to_vec();
        for (pi, &(cell, axis)) in ports.iter().enumerate() {
            elems.push(LumpedElement {
                cell,
                axis,
                kind: LumpedKind::VoltagePort {
                    r_source_ohm: z0_ohm,
                    v_amp: if pi == drive { 1.0 } else { 0.0 },
                    phase_rad: 0.0,
                },
            });
        }
        let res = simulate_em_fdtd_nonuniform(grid, &[], &elems, cfg)?;
        let port_offset = passive_elements.len();
        let mut col = Vec::with_capacity(p_cnt);
        for pm in &res.ports {
            if pm.element_index >= port_offset {
                let row = pm.element_index - port_offset;
                let v = pm.voltage_v;
                let zi = [z0_ohm * pm.current_a[0], z0_ohm * pm.current_a[1]];
                col.push((
                    row,
                    [(v[0] + zi[0]) * inv_2sqrt_z0, (v[1] + zi[1]) * inv_2sqrt_z0],
                    [(v[0] - zi[0]) * inv_2sqrt_z0, (v[1] - zi[1]) * inv_2sqrt_z0],
                ));
            }
        }
        Ok(col)
    };
    let cols: Vec<PortWaveCol> = if p_cnt >= 2 && grid.voxel_count() <= 32_768 {
        (0..p_cnt).into_par_iter().map(run_drive).collect::<Result<_, _>>()?
    } else {
        (0..p_cnt).map(run_drive).collect::<Result<_, _>>()?
    };
    for (drive, col) in cols.into_iter().enumerate() {
        for (row, a_val, b_val) in col {
            a_mat[row][drive] = a_val;
            b_mat[row][drive] = b_val;
        }
    }

    // Solve S * A = B  <=>  A^T * S^T = B^T via small complex Gauss-Jordan inversion of A.
    let a_inv = invert_small_complex(&a_mat)?;
    let mut s_matrix = vec![vec![[0.0_f64; 2]; p_cnt]; p_cnt];
    for i in 0..p_cnt {
        for j in 0..p_cnt {
            let mut acc = [0.0_f64; 2];
            for k in 0..p_cnt {
                let prod = cmul(b_mat[i][k], a_inv[k][j]);
                acc[0] += prod[0];
                acc[1] += prod[1];
            }
            s_matrix[i][j] = acc;
        }
    }

    let return_loss_db: Vec<f64> = (0..p_cnt)
        .map(|i| {
            let m = s_matrix[i][i][0].hypot(s_matrix[i][i][1]).max(1e-12);
            20.0 * m.log10()
        })
        .collect();
    let mut max_coupling_linear = 0.0_f64;
    let mut max_column_power = 0.0_f64;
    for j in 0..p_cnt {
        let mut col_p = 0.0_f64;
        for (i, row) in s_matrix.iter().enumerate() {
            let m2 = row[j][0] * row[j][0] + row[j][1] * row[j][1];
            col_p += m2;
            if i != j {
                max_coupling_linear = max_coupling_linear.max(m2.sqrt());
            }
        }
        max_column_power = max_column_power.max(col_p);
    }

    Ok(SParameterResult {
        freq_hz: cfg.freq_hz,
        z0_ohm,
        n_ports: p_cnt,
        s_matrix,
        return_loss_db,
        max_coupling_linear,
        max_column_power,
    })
}

/// Invert a small `n x n` complex matrix via Gauss-Jordan elimination with partial pivoting.
fn invert_small_complex(a: &[Vec<[f64; 2]>]) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    let n = a.len();
    let mut m = a.to_vec();
    let mut inv = vec![vec![[0.0_f64; 2]; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = [1.0, 0.0];
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col][col][0].hypot(m[col][col][1]);
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            let mag = row[col][0].hypot(row[col][1]);
            if mag > best {
                best = mag;
                piv = r;
            }
        }
        if best < 1e-18 {
            return Err(
                Kind::Unsettled.error("singular incident power-wave matrix in S-parameter solve")
            );
        }
        if piv != col {
            m.swap(col, piv);
            inv.swap(col, piv);
        }
        let diag = m[col][col];
        for c in 0..n {
            m[col][c] = cdiv(m[col][c], diag);
            inv[col][c] = cdiv(inv[col][c], diag);
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r][col];
            if f[0] == 0.0 && f[1] == 0.0 {
                continue;
            }
            for c in 0..n {
                let pm = cmul(f, m[col][c]);
                let pi = cmul(f, inv[col][c]);
                m[r][c][0] -= pm[0];
                m[r][c][1] -= pm[1];
                inv[r][c][0] -= pi[0];
                inv[r][c][1] -= pi[1];
            }
        }
    }
    Ok(inv)
}
