//! 3D Heterogeneous Pennes Bio-Heat Thermal Solver and Multi-Scan SAR Accumulation.
//!
//! Solves the 3D Pennes bio-heat transfer equation (Pennes 1948, J Appl Physiol 1:93-122) on a
//! heterogeneous voxel model with harmonic-mean thermal conductivity across tissue interfaces,
//! blood perfusion cooling, metabolic heat, convective surface cooling to ambient air, and
//! time-varying RF heating from consecutive MRI scans:
//!
//!   rho * c_p * dT/dt = div(k grad T) - w_b * c_b * (T - T_blood) + Q_m + rho * SAR(r, t)
//!
//! Tracks peak tissue temperature (IEC 60601-2-33: 39 °C normal / 40 °C first-level controlled),
//! maximum temperature rise `delta_T_max`, and Sapareto-Dewey cumulative thermal dose `CEM43`
//! (equivalent minutes at 43 °C).

use crate::error::{Error, Kind};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// IEC 60601-2-33 Ed. 4.0 temperature limits in °C (normal mode 39 °C, first-level 40 °C).
pub const IEC_TEMP_NORMAL_C: f64 = 39.0;
pub const IEC_TEMP_FIRST_LEVEL_C: f64 = 40.0;
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Time-integration scheme for the 3D Pennes bio-heat solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThermalIntegrator {
    /// Explicit forward Euler (CFL-limited `dt ~ dx^2 / (6 alpha)`).
    #[default]
    Explicit,
    /// Unconditionally stable 2nd-order 3D Douglas-Gunn ADI (Alternating Direction Implicit)
    /// solved via O(N) parallel 1D Thomas tridiagonal sweeps — permits large time steps on
    /// sub-mm voxel grids while preserving the exact 3D steady state.
    ImplicitAdi,
}

/// Temperature-dependent local vasodilation / thermoregulation model (Laakso & Hirata 2011;
/// Bernardi et al. 2003):
/// `W_b(T) = W_b0 * min(max_factor, 2^((T - t_thresh_c) / delta_t_scale_c))` for `T > t_thresh_c`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thermoregulation {
    /// Threshold tissue temperature in °C above which local perfusion ramps up (default `39.0`).
    pub t_thresh_c: f64,
    /// Temperature rise in °C per doubling of blood perfusion (default `1.6`).
    pub delta_t_scale_c: f64,
    /// Maximum perfusion multiplier (default `4.0`, i.e. up to 4x baseline perfusion).
    pub max_factor: f64,
}

impl Default for Thermoregulation {
    fn default() -> Self {
        Self { t_thresh_c: 39.0, delta_t_scale_c: 1.6, max_factor: 4.0 }
    }
}

/// Advanced physical & numerical options for 3D Pennes bio-heat simulation.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalOptions {
    #[serde(default)]
    pub integrator: ThermalIntegrator,
    /// Optional temperature-dependent vasodilation cooling (`None` = constant basal perfusion).
    #[serde(default)]
    pub thermoregulation: Option<Thermoregulation>,
    /// Optional skin thermal emissivity in `[0, 1]` for linearized Stefan-Boltzmann radiative
    /// cooling to ambient bore air (default `0.0`; human skin ~`0.98`).
    #[serde(default)]
    pub emissivity: f64,
    /// Optional evaporative sweating heat-transfer coefficient in W/(m^2 K) activated above
    /// `t_blood_c` (default `0.0`).
    #[serde(default)]
    pub sweat_w_m2_k: f64,
}

#[inline]
fn effective_perfusion(base: f64, temp_c: f64, reg: Option<Thermoregulation>) -> f64 {
    match reg {
        Some(r) if temp_c > r.t_thresh_c => {
            let exp = ((temp_c - r.t_thresh_c) / r.delta_t_scale_c).min(16.0);
            base * (2.0_f64.powf(exp)).min(r.max_factor)
        }
        _ => base,
    }
}

#[inline]
fn effective_surface_h(grid: &ThermalGrid, temp_c: f64, opts: ThermalOptions) -> f64 {
    let mut h = grid.h_conv_w_m2_k;
    if opts.emissivity > 0.0 {
        let tk = temp_c + 273.15;
        let ta = grid.t_air_c + 273.15;
        h += opts.emissivity * STEFAN_BOLTZMANN * (tk * tk + ta * ta) * (tk + ta);
    }
    if opts.sweat_w_m2_k > 0.0 && temp_c > grid.t_blood_c {
        h += opts.sweat_w_m2_k;
    }
    h
}

/// Heterogeneous 3D thermal tissue grid on a uniform cubic lattice (`dx = dy = dz`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalGrid {
    pub dims: [usize; 3],
    pub dx_m: f64,
    /// Mass density `rho` in kg/m^3 (`0.0` = air/outside tissue).
    pub rho_kg_m3: Vec<f64>,
    /// Specific heat capacity `c_p` in J/(kg K) (e.g. brain ~3630).
    pub specific_heat_j_kg_k: Vec<f64>,
    /// Thermal conductivity `k` in W/(m K) (e.g. brain ~0.51).
    pub conductivity_w_m_k: Vec<f64>,
    /// Volumetric blood perfusion rate `W_b * c_b` in W/(m^3 K) (e.g. GM ~28000, WM ~8000).
    pub perfusion_w_m3_k: Vec<f64>,
    /// Basal metabolic heat generation `Q_m` in W/m^3 (e.g. GM ~16000, WM ~4000).
    pub metabolic_w_m3: Vec<f64>,
    /// Arterial blood temperature `T_blood` in °C (default `37.0`).
    pub t_blood_c: f64,
    /// Ambient bore air temperature `T_air` in °C (default `22.0`).
    pub t_air_c: f64,
    /// Surface convective heat transfer coefficient `h_conv` in W/(m^2 K) (default `10.0`).
    pub h_conv_w_m2_k: f64,
}

impl ThermalGrid {
    pub fn voxel_count(&self) -> usize {
        self.dims[0].saturating_mul(self.dims[1]).saturating_mul(self.dims[2])
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.dims.contains(&0) {
            return Err(Kind::Usage.error("ThermalGrid dims must all be >= 1"));
        }
        if !self.dx_m.is_finite() || self.dx_m <= 0.0 {
            return Err(Kind::Usage.error("ThermalGrid dx_m must be finite and > 0"));
        }
        let n = self.voxel_count();
        if self.rho_kg_m3.len() != n
            || self.specific_heat_j_kg_k.len() != n
            || self.conductivity_w_m_k.len() != n
            || self.perfusion_w_m3_k.len() != n
            || self.metabolic_w_m3.len() != n
        {
            return Err(Kind::Usage.error("ThermalGrid arrays must match nx * ny * nz"));
        }
        for i in 0..n {
            if !self.rho_kg_m3[i].is_finite()
                || self.rho_kg_m3[i] < 0.0
                || !self.specific_heat_j_kg_k[i].is_finite()
                || !self.conductivity_w_m_k[i].is_finite()
                || self.conductivity_w_m_k[i] < 0.0
                || !self.perfusion_w_m3_k[i].is_finite()
                || self.perfusion_w_m3_k[i] < 0.0
                || !self.metabolic_w_m3[i].is_finite()
                || self.metabolic_w_m3[i] < 0.0
            {
                return Err(Kind::Usage.error("ThermalGrid contains invalid tissue values"));
            }
            if self.rho_kg_m3[i] > 0.0 && self.specific_heat_j_kg_k[i] <= 0.0 {
                return Err(
                    Kind::Usage.error("tissue voxel requires positive specific_heat_j_kg_k")
                );
            }
        }
        if !self.t_blood_c.is_finite()
            || !self.t_air_c.is_finite()
            || !self.h_conv_w_m2_k.is_finite()
            || self.h_conv_w_m2_k < 0.0
        {
            return Err(Kind::Usage.error("ThermalGrid boundary temperatures/h_conv invalid"));
        }
        Ok(())
    }

    /// Convenience builder for a uniform brain-tissue sphere in ambient bore air.
    pub fn brain_sphere(dims: [usize; 3], dx_m: f64, radius_m: f64) -> Self {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let mut rho = vec![0.0; n];
        let mut cp = vec![1000.0; n];
        let mut k = vec![0.0; n];
        let mut perf = vec![0.0; n];
        let mut met = vec![0.0; n];
        let c = [0.5 * (nx as f64 - 1.0), 0.5 * (ny as f64 - 1.0), 0.5 * (nz as f64 - 1.0)];
        let r2 = (radius_m / dx_m).powi(2);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let dx = ix as f64 - c[0];
                    let dy = iy as f64 - c[1];
                    let dz = iz as f64 - c[2];
                    if dx * dx + dy * dy + dz * dz <= r2 {
                        let i = (iz * ny + iy) * nx + ix;
                        rho[i] = 1045.0;
                        cp[i] = 3630.0;
                        k[i] = 0.51;
                        perf[i] = 20_000.0; // W/(m^3 K)
                        met[i] = 0.0; // baseline T_0 = T_blood unless metabolic enabled
                    }
                }
            }
        }
        Self {
            dims,
            dx_m,
            rho_kg_m3: rho,
            specific_heat_j_kg_k: cp,
            conductivity_w_m_k: k,
            perfusion_w_m3_k: perf,
            metabolic_w_m3: met,
            t_blood_c: 37.0,
            t_air_c: 22.0,
            h_conv_w_m2_k: 10.0,
        }
    }
}

/// One segment in a multi-scan MRI protocol (active RF scan followed by an optional cool-down gap).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiScanSegment {
    pub name: String,
    /// Active RF acquisition duration in seconds.
    pub duration_s: f64,
    /// Per-voxel SAR map in W/kg during this scan (length `nx * ny * nz`), or empty to reuse
    /// a uniform `scalar_sar_w_kg` on all tissue voxels.
    #[serde(default)]
    pub sar_map_w_kg: Vec<f64>,
    /// Uniform SAR in W/kg applied when `sar_map_w_kg` is empty.
    #[serde(default)]
    pub scalar_sar_w_kg: f64,
    /// Cool-down pause after this scan in seconds (`SAR = 0`).
    #[serde(default)]
    pub pause_after_s: f64,
}

/// Output summary of a 3D Pennes bio-heat simulation across one or more consecutive scans.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalResult {
    pub dims: [usize; 3],
    pub total_duration_s: f64,
    pub dt_s: f64,
    pub steps_run: usize,
    /// Final 3D temperature field in °C (`t_air_c` outside tissue).
    pub temperature_c: Vec<f64>,
    /// Cumulative Sapareto-Dewey thermal dose `CEM43` per voxel in equivalent minutes at 43 °C.
    pub cem43_min: Vec<f64>,
    /// Peak temperature reached anywhere in tissue across the entire protocol (°C).
    pub peak_temp_c: f64,
    /// Maximum temperature increase above initial baseline (°C).
    pub max_delta_t_c: f64,
    /// Peak `CEM43` across all tissue voxels (minutes).
    pub peak_cem43_min: f64,
    /// Whether `peak_temp_c <= 39.0 °C` (IEC normal mode) and `<= 40.0 °C` (first-level mode).
    pub within_iec_normal: bool,
    pub within_iec_first_level: bool,
    /// Per-segment peak temperature trace `(segment_name, end_time_s, peak_temp_c)`.
    pub segment_peaks: Vec<(String, f64, f64)>,
}

/// Simulate 3D Pennes bio-heat temperature evolution and `CEM43` thermal dose across a sequence
/// of consecutive MRI scans and pauses (default explicit CFL integrator, constant basal perfusion).
///
/// If `initial_temp_c` is `None`, tissue voxels start at `grid.t_blood_c` and air voxels at
/// `grid.t_air_c`.
pub fn simulate_multi_scan_thermal(
    grid: &ThermalGrid,
    segments: &[MultiScanSegment],
    initial_temp_c: Option<&[f64]>,
    max_dt_s: Option<f64>,
) -> Result<ThermalResult, Error> {
    simulate_multi_scan_thermal_with_options(
        grid,
        segments,
        initial_temp_c,
        max_dt_s,
        ThermalOptions::default(),
    )
}

#[inline]
fn k_harm(ki: f64, kj: f64) -> f64 {
    let s = ki + kj;
    if s > 0.0 { 2.0 * ki * kj / s } else { 0.0 }
}

struct ThermalState {
    temp: Vec<f64>,
    baseline: Vec<f64>,
    next: Vec<f64>,
    rhs: Vec<f64>,
    work: Vec<f64>,
    cem43: Vec<f64>,
    inv_rhoc: Vec<f64>,
    peak_temp: f64,
    max_rise: f64,
    total_steps: usize,
}

fn validate_thermal_inputs(
    grid: &ThermalGrid,
    segments: &[MultiScanSegment],
    initial_temp_c: Option<&[f64]>,
    opts: ThermalOptions,
) -> Result<Vec<f64>, Error> {
    grid.validate()?;
    if segments.is_empty() {
        return Err(Kind::Usage.error("thermal simulation requires at least one MultiScanSegment"));
    }
    if !opts.emissivity.is_finite() || !(0.0..=1.0).contains(&opts.emissivity) {
        return Err(Kind::Usage.error("ThermalOptions emissivity must lie in [0, 1]"));
    }
    if !opts.sweat_w_m2_k.is_finite() || opts.sweat_w_m2_k < 0.0 {
        return Err(Kind::Usage.error("ThermalOptions sweat_w_m2_k must be finite and >= 0"));
    }
    if let Some(r) = opts.thermoregulation
        && (!r.t_thresh_c.is_finite()
            || !r.delta_t_scale_c.is_finite()
            || r.delta_t_scale_c <= 0.0
            || !r.max_factor.is_finite()
            || r.max_factor < 1.0)
    {
        return Err(Kind::Usage.error("Thermoregulation parameters invalid"));
    }
    let n = grid.voxel_count();
    for seg in segments {
        if !seg.duration_s.is_finite()
            || seg.duration_s < 0.0
            || !seg.pause_after_s.is_finite()
            || seg.pause_after_s < 0.0
            || !seg.scalar_sar_w_kg.is_finite()
            || seg.scalar_sar_w_kg < 0.0
        {
            return Err(Kind::Usage.error("invalid segment duration, pause, or SAR"));
        }
        if !seg.sar_map_w_kg.is_empty()
            && (seg.sar_map_w_kg.len() != n
                || seg.sar_map_w_kg.iter().any(|&v| !v.is_finite() || v < 0.0))
        {
            return Err(Kind::Usage.error("segment sar_map_w_kg must match nx * ny * nz (>= 0)"));
        }
    }
    match initial_temp_c {
        Some(t0) => {
            if t0.len() != n || t0.iter().any(|v| !v.is_finite()) {
                return Err(Kind::Usage.error("initial_temp_c must be finite with length nx*ny*nz"));
            }
            Ok(t0.to_vec())
        }
        None => Ok((0..n)
            .map(|i| if grid.rho_kg_m3[i] > 0.0 { grid.t_blood_c } else { grid.t_air_c })
            .collect()),
    }
}

fn compute_thermal_dt_cap(grid: &ThermalGrid, max_dt_s: Option<f64>, opts: ThermalOptions) -> f64 {
    let inv_dx2 = 1.0 / (grid.dx_m * grid.dx_m);
    match opts.integrator {
        ThermalIntegrator::Explicit => {
            let perf_mult = opts.thermoregulation.map_or(1.0, |r| r.max_factor);
            let h_max = grid.h_conv_w_m2_k
                + opts.sweat_w_m2_k
                + if opts.emissivity > 0.0 { opts.emissivity * 8.0 } else { 0.0 };
            let mut max_rate = 0.0_f64;
            for i in 0..grid.voxel_count() {
                let rho = grid.rho_kg_m3[i];
                if rho <= 0.0 {
                    continue;
                }
                let rhoc = rho * grid.specific_heat_j_kg_k[i];
                let diff_rate = 6.0 * grid.conductivity_w_m_k[i] * inv_dx2 / rhoc;
                let perf_rate = perf_mult * grid.perfusion_w_m3_k[i] / rhoc;
                let conv_rate = 6.0 * h_max / (rhoc * grid.dx_m);
                max_rate = max_rate.max(diff_rate + perf_rate + conv_rate);
            }
            let cfl_dt = if max_rate > 0.0 { 0.45 / max_rate } else { 1.0 };
            max_dt_s.map_or(cfl_dt, |m| m.min(cfl_dt)).max(1e-4)
        }
        ThermalIntegrator::ImplicitAdi => max_dt_s.unwrap_or(2.0).max(1e-4),
    }
}

fn step_thermal_explicit(
    grid: &ThermalGrid,
    sar_map: &[f64],
    sar_scalar: f64,
    dt: f64,
    opts: ThermalOptions,
    state: &mut ThermalState,
) {
    let [nx, ny, nz] = grid.dims;
    let stride_y = nx;
    let stride_z = nx * ny;
    let inv_dx2 = 1.0 / (grid.dx_m * grid.dx_m);
    let dt_min = dt / 60.0;
    let use_map = !sar_map.is_empty();
    let cur: &[f64] = &state.temp;
    let base_ref: &[f64] = &state.baseline;

    let (step_peak, step_rise) = state
        .next
        .par_chunks_mut(stride_z)
        .zip(state.cem43.par_chunks_mut(stride_z))
        .enumerate()
        .map(|(iz, (next_z, cem_z))| {
            let z_base = iz * stride_z;
            let mut loc_peak = f64::NEG_INFINITY;
            let mut loc_rise = 0.0_f64;
            for iy in 0..ny {
                let y_off = iy * stride_y;
                for ix in 0..nx {
                    let local = y_off + ix;
                    let i = z_base + local;
                    let rho = grid.rho_kg_m3[i];
                    if rho <= 0.0 {
                        next_z[local] = grid.t_air_c;
                        continue;
                    }
                    let ti = cur[i];
                    let ki = grid.conductivity_w_m_k[i];
                    let h_surf = effective_surface_h(grid, ti, opts);
                    let mut flux = 0.0_f64;
                    let neigh = [
                        (ix > 0).then(|| i - 1),
                        (ix + 1 < nx).then(|| i + 1),
                        (iy > 0).then(|| i - stride_y),
                        (iy + 1 < ny).then(|| i + stride_y),
                        (iz > 0).then(|| i - stride_z),
                        (iz + 1 < nz).then(|| i + stride_z),
                    ];
                    for nb in neigh {
                        match nb {
                            Some(j) if grid.rho_kg_m3[j] > 0.0 => {
                                flux += k_harm(ki, grid.conductivity_w_m_k[j])
                                    * (cur[j] - ti)
                                    * inv_dx2;
                            }
                            _ => flux += h_surf * (grid.t_air_c - ti) / grid.dx_m,
                        }
                    }
                    let w_eff =
                        effective_perfusion(grid.perfusion_w_m3_k[i], ti, opts.thermoregulation);
                    let perf = w_eff * (grid.t_blood_c - ti);
                    let sar = if use_map { sar_map[i] } else { sar_scalar };
                    let heat = grid.metabolic_w_m3[i] + rho * sar;
                    let rhoc = rho * grid.specific_heat_j_kg_k[i];
                    let t_new = ti + dt * (flux + perf + heat) / rhoc;
                    next_z[local] = t_new;
                    loc_peak = loc_peak.max(t_new);
                    loc_rise = loc_rise.max(t_new - base_ref[i]);
                    let t_mid = 0.5 * (ti + t_new);
                    let r_base: f64 = if t_mid >= 43.0 { 0.5 } else { 0.25 };
                    cem_z[local] += dt_min * r_base.powf(43.0 - t_mid);
                }
            }
            (loc_peak, loc_rise)
        })
        .reduce(|| (f64::NEG_INFINITY, 0.0_f64), |(p1, r1), (p2, r2)| (p1.max(p2), r1.max(r2)));
    std::mem::swap(&mut state.temp, &mut state.next);
    state.total_steps += 1;
    state.peak_temp = state.peak_temp.max(step_peak);
    state.max_rise = state.max_rise.max(step_rise);
}

fn step_thermal_adi_x(
    grid: &ThermalGrid,
    sar_map: &[f64],
    sar_scalar: f64,
    dt: f64,
    opts: ThermalOptions,
    state: &mut ThermalState,
) {
    let [nx, ny, nz] = grid.dims;
    let stride_y = nx;
    let stride_z = nx * ny;
    let half_dt = 0.5 * dt;
    let inv_dx = 1.0 / grid.dx_m;
    let inv_dx2 = inv_dx * inv_dx;
    let use_map = !sar_map.is_empty();
    let cur: &[f64] = &state.temp;
    let inv_rhoc_ref: &[f64] = &state.inv_rhoc;

    state.work.par_chunks_mut(stride_z).enumerate().for_each_init(
        || (vec![0.0_f64; nx], vec![0.0_f64; nx]),
        |(cp, dp), (iz, work_z)| {
            let z_base = iz * stride_z;
            for iy in 0..ny {
                let y_off = iy * stride_y;
                for ix in 0..nx {
                    let i = z_base + y_off + ix;
                    let rho = grid.rho_kg_m3[i];
                    let (a, b, c, d_rhs) = if rho <= 0.0 {
                        (0.0, 1.0, 0.0, 0.0)
                    } else {
                        let irc = inv_rhoc_ref[i];
                        let ti = cur[i];
                        let ki = grid.conductivity_w_m_k[i];
                        let h_surf = effective_surface_h(grid, ti, opts);
                        let w_eff = effective_perfusion(
                            grid.perfusion_w_m3_k[i],
                            ti,
                            opts.thermoregulation,
                        );
                        let (lx_c, bx_lo, fx_lo) = if ix > 0 && grid.rho_kg_m3[i - 1] > 0.0 {
                            let ke = k_harm(ki, grid.conductivity_w_m_k[i - 1]) * inv_dx2;
                            (ke * irc, 0.0, ke * (cur[i - 1] - ti))
                        } else {
                            (0.0, h_surf * inv_dx * irc, h_surf * (grid.t_air_c - ti) * inv_dx)
                        };
                        let (ux_c, bx_hi, fx_hi) = if ix + 1 < nx && grid.rho_kg_m3[i + 1] > 0.0 {
                            let ke = k_harm(ki, grid.conductivity_w_m_k[i + 1]) * inv_dx2;
                            (ke * irc, 0.0, ke * (cur[i + 1] - ti))
                        } else {
                            (0.0, h_surf * inv_dx * irc, h_surf * (grid.t_air_c - ti) * inv_dx)
                        };
                        let fy_lo = if iy > 0 && grid.rho_kg_m3[i - stride_y] > 0.0 {
                            k_harm(ki, grid.conductivity_w_m_k[i - stride_y])
                                * (cur[i - stride_y] - ti)
                                * inv_dx2
                        } else {
                            h_surf * (grid.t_air_c - ti) * inv_dx
                        };
                        let fy_hi = if iy + 1 < ny && grid.rho_kg_m3[i + stride_y] > 0.0 {
                            k_harm(ki, grid.conductivity_w_m_k[i + stride_y])
                                * (cur[i + stride_y] - ti)
                                * inv_dx2
                        } else {
                            h_surf * (grid.t_air_c - ti) * inv_dx
                        };
                        let fz_lo = if iz > 0 && grid.rho_kg_m3[i - stride_z] > 0.0 {
                            k_harm(ki, grid.conductivity_w_m_k[i - stride_z])
                                * (cur[i - stride_z] - ti)
                                * inv_dx2
                        } else {
                            h_surf * (grid.t_air_c - ti) * inv_dx
                        };
                        let fz_hi = if iz + 1 < nz && grid.rho_kg_m3[i + stride_z] > 0.0 {
                            k_harm(ki, grid.conductivity_w_m_k[i + stride_z])
                                * (cur[i + stride_z] - ti)
                                * inv_dx2
                        } else {
                            h_surf * (grid.t_air_c - ti) * inv_dx
                        };
                        let flux = fx_lo + fx_hi + fy_lo + fy_hi + fz_lo + fz_hi;
                        let perf = w_eff * (grid.t_blood_c - ti);
                        let sar = if use_map { sar_map[i] } else { sar_scalar };
                        let heat = grid.metabolic_w_m3[i] + rho * sar;
                        let r_val = dt * (flux + perf + heat) * irc;
                        let p_third = (w_eff * irc) / 3.0;
                        let diag = 1.0 + half_dt * (lx_c + ux_c + bx_lo + bx_hi + p_third);
                        (-half_dt * lx_c, diag, -half_dt * ux_c, r_val)
                    };
                    if ix == 0 {
                        cp[0] = c / b;
                        dp[0] = d_rhs / b;
                    } else {
                        let denom = b - a * cp[ix - 1];
                        cp[ix] = c / denom;
                        dp[ix] = (d_rhs - a * dp[ix - 1]) / denom;
                    }
                }
                work_z[y_off + nx - 1] = dp[nx - 1];
                for ix in (0..nx - 1).rev() {
                    work_z[y_off + ix] = dp[ix] - cp[ix] * work_z[y_off + ix + 1];
                }
            }
        },
    );
}

fn step_thermal_adi_y(grid: &ThermalGrid, dt: f64, opts: ThermalOptions, state: &mut ThermalState) {
    let [nx, ny, _nz] = grid.dims;
    let stride_y = nx;
    let stride_z = nx * ny;
    let half_dt = 0.5 * dt;
    let inv_dx = 1.0 / grid.dx_m;
    let inv_dx2 = inv_dx * inv_dx;
    let cur: &[f64] = &state.temp;
    let work_ref: &[f64] = &state.work;

    state.rhs.par_chunks_mut(stride_z).enumerate().for_each_init(
        || (vec![0.0_f64; ny], vec![0.0_f64; ny]),
        |(cp, dp), (iz, rhs_z)| {
            let z_base = iz * stride_z;
            for ix in 0..nx {
                for iy in 0..ny {
                    let i = z_base + iy * stride_y + ix;
                    let rho = grid.rho_kg_m3[i];
                    let (a, b, c, d_rhs) = if rho <= 0.0 {
                        (0.0, 1.0, 0.0, 0.0)
                    } else {
                        let rhoc = rho * grid.specific_heat_j_kg_k[i];
                        let ki = grid.conductivity_w_m_k[i];
                        let h_surf = effective_surface_h(grid, cur[i], opts);
                        let w_eff = effective_perfusion(
                            grid.perfusion_w_m3_k[i],
                            cur[i],
                            opts.thermoregulation,
                        );
                        let (l_c, b_lo) = if iy > 0 && grid.rho_kg_m3[i - stride_y] > 0.0 {
                            (
                                k_harm(ki, grid.conductivity_w_m_k[i - stride_y]) * inv_dx2 / rhoc,
                                0.0,
                            )
                        } else {
                            (0.0, h_surf * inv_dx / rhoc)
                        };
                        let (u_c, b_hi) = if iy + 1 < ny && grid.rho_kg_m3[i + stride_y] > 0.0 {
                            (
                                k_harm(ki, grid.conductivity_w_m_k[i + stride_y]) * inv_dx2 / rhoc,
                                0.0,
                            )
                        } else {
                            (0.0, h_surf * inv_dx / rhoc)
                        };
                        let p_third = (w_eff / rhoc) / 3.0;
                        let diag = 1.0 + half_dt * (l_c + u_c + b_lo + b_hi + p_third);
                        (-half_dt * l_c, diag, -half_dt * u_c, work_ref[i])
                    };
                    if iy == 0 {
                        cp[0] = c / b;
                        dp[0] = d_rhs / b;
                    } else {
                        let denom = b - a * cp[iy - 1];
                        cp[iy] = c / denom;
                        dp[iy] = (d_rhs - a * dp[iy - 1]) / denom;
                    }
                }
                rhs_z[(ny - 1) * stride_y + ix] = dp[ny - 1];
                for iy in (0..ny - 1).rev() {
                    rhs_z[iy * stride_y + ix] = dp[iy] - cp[iy] * rhs_z[(iy + 1) * stride_y + ix];
                }
            }
        },
    );
}

fn step_thermal_adi_z_and_commit(
    grid: &ThermalGrid,
    dt: f64,
    opts: ThermalOptions,
    state: &mut ThermalState,
) {
    let [nx, ny, nz] = grid.dims;
    let stride_y = nx;
    let stride_z = nx * ny;
    let half_dt = 0.5 * dt;
    let dt_min = dt / 60.0;
    let inv_dx = 1.0 / grid.dx_m;
    let inv_dx2 = inv_dx * inv_dx;
    let cur: &[f64] = &state.temp;
    let rhs_ref: &[f64] = &state.rhs;

    state.work.par_chunks_mut(nx * nz).enumerate().for_each_init(
        || (vec![0.0_f64; nz], vec![0.0_f64; nz]),
        |(cp, dp), (iy, w_row)| {
            for ix in 0..nx {
                let xy = iy * stride_y + ix;
                for iz in 0..nz {
                    let i = iz * stride_z + xy;
                    let rho = grid.rho_kg_m3[i];
                    let (a, b, c, d_rhs) = if rho <= 0.0 {
                        (0.0, 1.0, 0.0, 0.0)
                    } else {
                        let rhoc = rho * grid.specific_heat_j_kg_k[i];
                        let ki = grid.conductivity_w_m_k[i];
                        let h_surf = effective_surface_h(grid, cur[i], opts);
                        let w_eff = effective_perfusion(
                            grid.perfusion_w_m3_k[i],
                            cur[i],
                            opts.thermoregulation,
                        );
                        let (l_c, b_lo) = if iz > 0 && grid.rho_kg_m3[i - stride_z] > 0.0 {
                            (
                                k_harm(ki, grid.conductivity_w_m_k[i - stride_z]) * inv_dx2 / rhoc,
                                0.0,
                            )
                        } else {
                            (0.0, h_surf * inv_dx / rhoc)
                        };
                        let (u_c, b_hi) = if iz + 1 < nz && grid.rho_kg_m3[i + stride_z] > 0.0 {
                            (
                                k_harm(ki, grid.conductivity_w_m_k[i + stride_z]) * inv_dx2 / rhoc,
                                0.0,
                            )
                        } else {
                            (0.0, h_surf * inv_dx / rhoc)
                        };
                        let p_third = (w_eff / rhoc) / 3.0;
                        let diag = 1.0 + half_dt * (l_c + u_c + b_lo + b_hi + p_third);
                        (-half_dt * l_c, diag, -half_dt * u_c, rhs_ref[i])
                    };
                    if iz == 0 {
                        cp[0] = c / b;
                        dp[0] = d_rhs / b;
                    } else {
                        let denom = b - a * cp[iz - 1];
                        cp[iz] = c / denom;
                        dp[iz] = (d_rhs - a * dp[iz - 1]) / denom;
                    }
                }
                let col = &mut w_row[ix * nz..(ix + 1) * nz];
                col[nz - 1] = dp[nz - 1];
                for iz in (0..nz - 1).rev() {
                    col[iz] = dp[iz] - cp[iz] * col[iz + 1];
                }
            }
        },
    );

    let work_ref: &[f64] = &state.work;
    let base_ref: &[f64] = &state.baseline;
    let (step_peak, step_rise) = state
        .next
        .par_chunks_mut(stride_z)
        .zip(state.cem43.par_chunks_mut(stride_z))
        .enumerate()
        .map(|(iz, (next_z, cem_z))| {
            let z_base = iz * stride_z;
            let mut loc_peak = f64::NEG_INFINITY;
            let mut loc_rise = 0.0_f64;
            for iy in 0..ny {
                let y_off = iy * stride_y;
                let w_row_off = iy * nx * nz;
                for ix in 0..nx {
                    let local = y_off + ix;
                    let i = z_base + local;
                    if grid.rho_kg_m3[i] <= 0.0 {
                        next_z[local] = grid.t_air_c;
                        continue;
                    }
                    let ti = cur[i];
                    let t_new = ti + work_ref[w_row_off + ix * nz + iz];
                    next_z[local] = t_new;
                    loc_peak = loc_peak.max(t_new);
                    loc_rise = loc_rise.max(t_new - base_ref[i]);
                    let t_mid = 0.5 * (ti + t_new);
                    let r_base: f64 = if t_mid >= 43.0 { 0.5 } else { 0.25 };
                    cem_z[local] += dt_min * r_base.powf(43.0 - t_mid);
                }
            }
            (loc_peak, loc_rise)
        })
        .reduce(|| (f64::NEG_INFINITY, 0.0_f64), |(p1, r1), (p2, r2)| (p1.max(p2), r1.max(r2)));
    std::mem::swap(&mut state.temp, &mut state.next);
    state.total_steps += 1;
    state.peak_temp = state.peak_temp.max(step_peak);
    state.max_rise = state.max_rise.max(step_rise);
}

fn advance_thermal_phase(
    grid: &ThermalGrid,
    dur_s: f64,
    sar_map: &[f64],
    sar_scalar: f64,
    dt_cap: f64,
    opts: ThermalOptions,
    state: &mut ThermalState,
) {
    if dur_s <= 0.0 {
        return;
    }
    let n_sub = (dur_s / dt_cap).ceil().max(1.0) as usize;
    let dt = dur_s / n_sub as f64;
    match opts.integrator {
        ThermalIntegrator::Explicit => {
            for _ in 0..n_sub {
                step_thermal_explicit(grid, sar_map, sar_scalar, dt, opts, state);
            }
        }
        ThermalIntegrator::ImplicitAdi => {
            for _ in 0..n_sub {
                step_thermal_adi_x(grid, sar_map, sar_scalar, dt, opts, state);
                step_thermal_adi_y(grid, dt, opts, state);
                step_thermal_adi_z_and_commit(grid, dt, opts, state);
            }
        }
    }
}

/// Simulate 3D Pennes bio-heat with selectable integrator (`Explicit` or unconditionally stable
/// `ImplicitAdi`), optional temperature-dependent vasodilation (`Thermoregulation`), and optional
/// skin radiative/evaporative cooling.
pub fn simulate_multi_scan_thermal_with_options(
    grid: &ThermalGrid,
    segments: &[MultiScanSegment],
    initial_temp_c: Option<&[f64]>,
    max_dt_s: Option<f64>,
    opts: ThermalOptions,
) -> Result<ThermalResult, Error> {
    let temp = validate_thermal_inputs(grid, segments, initial_temp_c, opts)?;
    let dt_cap = compute_thermal_dt_cap(grid, max_dt_s, opts);
    let n = grid.voxel_count();
    let adi = opts.integrator == ThermalIntegrator::ImplicitAdi;
    let inv_rhoc: Vec<f64> = (0..n)
        .map(|i| {
            let rho = grid.rho_kg_m3[i];
            if rho > 0.0 { 1.0 / (rho * grid.specific_heat_j_kg_k[i]) } else { 0.0 }
        })
        .collect();
    let mut state = ThermalState {
        baseline: temp.clone(),
        next: temp.clone(),
        temp,
        rhs: if adi { vec![0.0_f64; n] } else { Vec::new() },
        work: if adi { vec![0.0_f64; n] } else { Vec::new() },
        cem43: vec![0.0_f64; n],
        inv_rhoc,
        peak_temp: f64::NEG_INFINITY,
        max_rise: 0.0,
        total_steps: 0,
    };

    let mut total_time = 0.0_f64;
    let mut segment_peaks = Vec::with_capacity(segments.len());
    for seg in segments {
        advance_thermal_phase(
            grid,
            seg.duration_s,
            &seg.sar_map_w_kg,
            seg.scalar_sar_w_kg,
            dt_cap,
            opts,
            &mut state,
        );
        total_time += seg.duration_s;
        let seg_peak = state
            .temp
            .iter()
            .enumerate()
            .filter(|&(i, _)| grid.rho_kg_m3[i] > 0.0)
            .map(|(_, &t)| t)
            .fold(f64::NEG_INFINITY, f64::max);
        segment_peaks.push((seg.name.clone(), total_time, seg_peak));

        if seg.pause_after_s > 0.0 {
            advance_thermal_phase(grid, seg.pause_after_s, &[], 0.0, dt_cap, opts, &mut state);
            total_time += seg.pause_after_s;
        }
    }

    let peak_temp = if state.peak_temp.is_finite() { state.peak_temp } else { grid.t_blood_c };
    let peak_cem43_min = state.cem43.iter().copied().fold(0.0_f64, f64::max);

    Ok(ThermalResult {
        dims: grid.dims,
        total_duration_s: total_time,
        dt_s: dt_cap,
        steps_run: state.total_steps,
        temperature_c: state.temp,
        cem43_min: state.cem43,
        peak_temp_c: peak_temp,
        max_delta_t_c: state.max_rise,
        peak_cem43_min,
        within_iec_normal: peak_temp <= IEC_TEMP_NORMAL_C + 1e-9,
        within_iec_first_level: peak_temp <= IEC_TEMP_FIRST_LEVEL_C + 1e-9,
        segment_peaks,
    })
}
