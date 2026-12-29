//! General time-dependent 3D spin motion `x(t)` during RF pulses and gradients
//! (KomaMRI / JEMRIS style).
//!
//! Supports constant velocity & acceleration, sinusoidal cardiac/respiratory pulsation,
//! arbitrary piecewise-linear 3D trajectories (curved vessels, FEA waveforms),
//! 3D rigid-body rotation + translation around a pivot, and arbitrary sums thereof.

use crate::{
    bloch::Vec3,
    error::{Error, Kind},
};
mod drift;
mod flow;
mod phase;

use drift::eval_table1;
pub use drift::{DynamicB0Drift, SlicePhase};
pub use flow::FlowTube;
pub use phase::{PhaseQuery, PhaseScratch};

use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MotionModel {
    #[default]
    Static,
    /// Constant velocity and optional constant acceleration: `dx(t) = v*t + 0.5*a*t^2`.
    Linear {
        velocity_m_s: Vec3,
        #[serde(default)]
        accel_m_s2: Vec3,
    },
    /// Sinusoidal motion (cardiac / respiratory): `dx(t) = A * (sin(2 pi f t + phi) - sin(phi))`.
    Harmonic {
        amplitude_m: Vec3,
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
    },
    /// Arbitrary piecewise-linear 3D displacement table `dx(t)` (e.g. curved vessel or FEA).
    Table {
        times_s: Vec<f64>,
        displacements_m: Vec<Vec3>,
        #[serde(default)]
        periodic: bool,
    },
    /// 3D rigid-body motion around `pivot_m`: `x(t) = R(t) (x0 - pivot) + pivot + translation(t)`.
    /// Rotations are Euler angles in degrees about the fixed axes, first x, then y, then z:
    /// `R = Rz Ry Rx`.
    Rigid {
        #[serde(default)]
        pivot_m: Vec3,
        times_s: Vec<f64>,
        rotations_deg: Vec<Vec3>,
        translations_m: Vec<Vec3>,
        #[serde(default)]
        periodic: bool,
    },
    /// Non-rigid 3D elastic deformation around `pivot_m`:
    /// `x(t) = x0 + w(t) * (strain * (x0 - pivot_m))`, where `strain` is a 3x3 linear strain/shear
    /// tensor (e.g. cardiac brain pulsation or respiratory expansion) and `w(t)` is either a
    /// sinusoidal modulation `sin(2 pi f t + phi) - sin(phi)` or a piecewise-linear table.
    Deformable {
        #[serde(default)]
        pivot_m: Vec3,
        strain: [[f64; 3]; 3],
        #[serde(default)]
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
        #[serde(default)]
        times_s: Vec<f64>,
        #[serde(default)]
        amplitudes: Vec<f64>,
        #[serde(default)]
        periodic: bool,
    },
    /// Spatially propagating, attenuated viscoelastic shear wave for MR elastography (MRE):
    /// `x(t) = x0 + amplitude_m * exp(-attenuation_per_m * s) * cos(2 pi f t - k . (x0 - origin_m) + phase_rad)`,
    /// where `s = (x0 - origin_m) . (k / |k|)` is the propagation distance along `wavevector_rad_m`.
    ShearWave {
        amplitude_m: Vec3,
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
        wavevector_rad_m: Vec3,
        #[serde(default)]
        attenuation_per_m: f64,
        #[serde(default)]
        origin_m: Vec3,
    },
    /// Spatially varying 3D complex harmonic displacement field on a regular grid (for
    /// heterogeneous brain MRE phantoms, stiff inclusions, or FEM/Helmholtz wave solutions):
    /// `x(t) = x0 + Re[U(x0) * exp(i (2 pi f t + phase_rad))]`,
    /// interpolated trilinearly from `re_m` and `im_m` (`nx * ny * nz`, x-fastest). Outside the grid
    /// the displacement stays that of the nearest edge.
    WaveField {
        dims: [usize; 3],
        origin_m: Vec3,
        voxel_m: Vec3,
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
        re_m: Vec<Vec3>,
        im_m: Vec<Vec3>,
    },
    /// Cylindrical laminar / plug / power-law pulsatile vessel flow:
    /// `v(r, t) = v_max * (1 - (r/R)^n) * (1 + pulsatile_amp * sin(2 pi f t + phi))` inside
    /// `r < radius_m`, and stationary (`v = 0`) outside the lumen. Optional `periodic_length_m`
    /// recirculates spins and `reset_on_wrap` refreshes equilibrium magnetization on inlet re-entry
    /// (Time-of-Flight inflow enhancement).
    PoiseuilleFlow {
        #[serde(default)]
        origin_m: Vec3,
        axis: Vec3,
        radius_m: f64,
        v_max_m_s: f64,
        #[serde(default = "flow::default_profile_exp")]
        profile_exponent: f64,
        #[serde(default)]
        pulsatile_amp: f64,
        #[serde(default)]
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
        #[serde(default)]
        periodic_length_m: Option<f64>,
        #[serde(default)]
        reset_on_wrap: bool,
    },
    /// 3D Eulerian / 4D-flow gridded velocity field integrated via 4th-order Runge-Kutta
    /// (`dx/dt = v(x) * (1 + pulsatile_amp * sin(2 pi f t + phi))`), supporting arbitrary
    /// 3D hemodynamic / CFD velocity maps inside `vlab image`, `signal`, and `compartment`.
    FlowField {
        dims: [usize; 3],
        origin_m: Vec3,
        voxel_m: Vec3,
        velocity_m_s: Vec<Vec3>,
        #[serde(default)]
        pulsatile_amp: f64,
        #[serde(default)]
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
        #[serde(default = "flow::default_rk4_step_s")]
        rk4_step_s: f64,
        #[serde(default)]
        periodic_box_m: Option<Vec3>,
        #[serde(default)]
        reset_on_wrap: bool,
    },
    /// Curved 3D vessel centerlines / Lagrangian flow tubes (KomaMRI `FlowPath` parity) with
    /// cross-sectional laminar/plug profiles, Bishop-frame transport, and optional TOF inflow wrap.
    FlowPaths { tubes: Vec<FlowTube> },
    /// Superposition of multiple motion models (e.g. heartbeat + breathing + head drift).
    Sum { models: Vec<MotionModel> },
}

pub(super) fn finite3(v: Vec3) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn eval_table3(times: &[f64], vals: &[Vec3], t: f64, periodic: bool) -> Vec3 {
    let n = times.len();
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 {
        return vals[0];
    }
    let t0 = times[0];
    let t_end = times[n - 1];
    let t = if periodic && t_end > t0 {
        t0 + (t - t0).rem_euclid(t_end - t0)
    } else if t <= t0 {
        return vals[0];
    } else if t >= t_end {
        return vals[n - 1];
    } else {
        t
    };
    let idx = times.partition_point(|&x| x <= t).saturating_sub(1).min(n - 2);
    let (a, b) = (times[idx], times[idx + 1]);
    if b <= a {
        return vals[idx];
    }
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    [0, 1, 2].map(|k| vals[idx][k] + u * (vals[idx + 1][k] - vals[idx][k]))
}

/// 3x3 rotation matrix `Rz Ry Rx` from angles in degrees: about the fixed axes, x first.
pub fn euler_xyz_matrix(deg: Vec3) -> [[f64; 3]; 3] {
    let (sx, cx) = (deg[0] * PI / 180.0).sin_cos();
    let (sy, cy) = (deg[1] * PI / 180.0).sin_cos();
    let (sz, cz) = (deg[2] * PI / 180.0).sin_cos();
    // R = Rz(z) * Ry(y) * Rx(x)
    [
        [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy, cy * sx, cx * cy],
    ]
}

/// Modulation `w(t)` of a deformation: the table, or without one the harmonic.
fn strain_weight(
    times: &[f64],
    amplitudes: &[f64],
    freq_hz: f64,
    phase_rad: f64,
    periodic: bool,
    t: f64,
) -> f64 {
    if times.is_empty() {
        (TAU * freq_hz * t + phase_rad).sin() - phase_rad.sin()
    } else {
        eval_table1(times, amplitudes, t, periodic)
    }
}

fn mat_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(super) fn mat_t_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

const MAX_MOTION_DEPTH: usize = 8;
const MAX_PERIODIC_REPS: i64 = 10_000;
pub(super) const MIN_PERIOD_S: f64 = 1e-4;
/// Highest frequency of harmonic motion.
const MAX_FREQ_HZ: f64 = 20e3;
/// Straight pieces per period when harmonic motion is written as a waveform. The chord loses
/// 0.08 % of the amplitude.
pub(super) const PARTS_PER_PERIOD: f64 = 64.0;
/// Most points on the waveforms of a sequence with motion.
pub(super) const MAX_POINTS: usize = 1 << 22;
/// Maximum number of voxels in a `MotionModel::WaveField` grid (prevents OOM on malformed input).
const MAX_WAVEFIELD_VOXELS: usize = 1 << 22;
/// Exponent clamp for `ShearWave` spatial attenuation to prevent floating-point overflow.
const MAX_ATTEN_EXP: f64 = 40.0;
/// How far from a knot a step in the motion is read, in s. Rounding of the global time stays far
/// below it, and nothing moves noticeably in this time.
pub(super) const STEP_PROBE_S: f64 = 1e-11;

/// Exact real wavenumber `k` (rad/m) and spatial attenuation `alpha` (1/m) for a linear
/// viscoelastic shear wave in tissue with density `density_kg_m3`, storage modulus `G'` (Pa),
/// and loss modulus `G''` (Pa) at driving frequency `freq_hz` (Hz):
/// `k^* = k - i alpha = omega * sqrt(rho / (G' + i G''))`.
pub fn viscoelastic_wavenumber(
    freq_hz: f64,
    density_kg_m3: f64,
    storage_modulus_pa: f64,
    loss_modulus_pa: f64,
) -> Result<(f64, f64), Error> {
    if !freq_hz.is_finite()
        || freq_hz <= 0.0
        || !density_kg_m3.is_finite()
        || density_kg_m3 <= 0.0
        || !storage_modulus_pa.is_finite()
        || storage_modulus_pa <= 0.0
        || !loss_modulus_pa.is_finite()
        || loss_modulus_pa < 0.0
    {
        return Err(Kind::Usage.error(
            "viscoelastic shear wave requires finite freq_hz > 0, density > 0, G' > 0 and G'' >= 0",
        ));
    }
    check_frequency(freq_hz)?;
    let omega = TAU * freq_hz;
    let g_abs = storage_modulus_pa.hypot(loss_modulus_pa);
    let fac = density_kg_m3 / (2.0 * g_abs * g_abs);
    let k = omega * (fac * (g_abs + storage_modulus_pa)).sqrt();
    let alpha = omega * (fac * (g_abs - storage_modulus_pa).max(0.0)).sqrt();
    Ok((k, alpha))
}

#[derive(Clone, Copy)]
struct WaveGridRef<'a> {
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    re_m: &'a [Vec3],
    im_m: &'a [Vec3],
}

#[inline]
fn trilinear_wave_at(grid: WaveGridRef<'_>, x0: Vec3) -> (Vec3, Vec3) {
    let [nx, ny, nz] = grid.dims;
    let coord = |axis: usize, n: usize| -> (usize, usize, f64) {
        if n <= 1 {
            return (0, 0, 0.0);
        }
        let u = ((x0[axis] - grid.origin_m[axis]) / grid.voxel_m[axis]).clamp(0.0, (n - 1) as f64);
        let i0 = (u.floor() as usize).min(n - 2);
        (i0, i0 + 1, u - i0 as f64)
    };
    let (ix0, ix1, tx) = coord(0, nx);
    let (iy0, iy1, ty) = coord(1, ny);
    let (iz0, iz1, tz) = coord(2, nz);
    let mut ur = [0.0; 3];
    let mut ui = [0.0; 3];
    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let wz = [1.0 - tz, tz];
    let xs = [ix0, ix1];
    let ys = [iy0, iy1];
    let zs = [iz0, iz1];
    for (cz, &iz) in zs.iter().enumerate() {
        let z_off = iz * nx * ny;
        for (cy, &iy) in ys.iter().enumerate() {
            let yz_off = z_off + iy * nx;
            let wyz = wy[cy] * wz[cz];
            for (cx, &ix) in xs.iter().enumerate() {
                let w = wx[cx] * wyz;
                let idx = yz_off + ix;
                let vr = grid.re_m[idx];
                let vi = grid.im_m[idx];
                for k in 0..3 {
                    ur[k] += w * vr[k];
                    ui[k] += w * vi[k];
                }
            }
        }
    }
    (ur, ui)
}

#[inline]
fn trilinear_wave_jacobian(
    grid: WaveGridRef<'_>,
    x0: Vec3,
    cos_p: f64,
    sin_p: f64,
) -> [[f64; 3]; 3] {
    let [nx, ny, nz] = grid.dims;
    let coord = |axis: usize, n: usize| -> (usize, usize, f64, f64) {
        if n <= 1 {
            return (0, 0, 0.0, 0.0);
        }
        let wanted = (x0[axis] - grid.origin_m[axis]) / grid.voxel_m[axis];
        let u = wanted.clamp(0.0, (n - 1) as f64);
        let i0 = (u.floor() as usize).min(n - 2);
        // Outside the grid the displacement no longer changes with the place.
        let slope = if u == wanted { 1.0 / grid.voxel_m[axis] } else { 0.0 };
        (i0, i0 + 1, u - i0 as f64, slope)
    };
    let (ix0, ix1, tx, inv_dx) = coord(0, nx);
    let (iy0, iy1, ty, inv_dy) = coord(1, ny);
    let (iz0, iz1, tz, inv_dz) = coord(2, nz);

    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let wz = [1.0 - tz, tz];
    let dwx = [-inv_dx, inv_dx];
    let dwy = [-inv_dy, inv_dy];
    let dwz = [-inv_dz, inv_dz];
    let xs = [ix0, ix1];
    let ys = [iy0, iy1];
    let zs = [iz0, iz1];

    let mut jac = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (cz, &iz) in zs.iter().enumerate() {
        let z_off = iz * nx * ny;
        for (cy, &iy) in ys.iter().enumerate() {
            let yz_off = z_off + iy * nx;
            for (cx, &ix) in xs.iter().enumerate() {
                let idx = yz_off + ix;
                let vr = grid.re_m[idx];
                let vi = grid.im_m[idx];
                let d0 = dwx[cx] * wy[cy] * wz[cz];
                let d1 = wx[cx] * dwy[cy] * wz[cz];
                let d2 = wx[cx] * wy[cy] * dwz[cz];
                for row in 0..3 {
                    let u_val = vr[row] * cos_p - vi[row] * sin_p;
                    jac[row][0] += u_val * d0;
                    jac[row][1] += u_val * d1;
                    jac[row][2] += u_val * d2;
                }
            }
        }
    }
    jac
}

fn check_frequency(freq_hz: f64) -> Result<(), Error> {
    if freq_hz > MAX_FREQ_HZ {
        return Err(Kind::Usage
            .error(format!("motion at {freq_hz} Hz is not supported, at most {MAX_FREQ_HZ} Hz")));
    }
    Ok(())
}

/// Physical parameters of a viscoelastic MRE plane shear wave.
#[derive(Clone, Copy, Debug)]
pub struct ShearWaveSpec {
    pub amplitude_m: Vec3,
    pub freq_hz: f64,
    pub phase_rad: f64,
    pub propagation_dir: Vec3,
    pub origin_m: Vec3,
    pub density_kg_m3: f64,
    pub storage_modulus_pa: f64,
    pub loss_modulus_pa: f64,
}

impl MotionModel {
    /// Construct a physically consistent viscoelastic MRE [`MotionModel::ShearWave`] directly from
    /// tissue density `rho` (kg/m^3), storage modulus `G'` (Pa), and loss modulus `G''` (Pa).
    pub fn viscoelastic_shear_wave(spec: ShearWaveSpec) -> Result<Self, Error> {
        if !finite3(spec.propagation_dir) {
            return Err(Kind::Usage.error("shear wave propagation_dir must be finite"));
        }
        let d_norm = (spec.propagation_dir[0] * spec.propagation_dir[0]
            + spec.propagation_dir[1] * spec.propagation_dir[1]
            + spec.propagation_dir[2] * spec.propagation_dir[2])
            .sqrt();
        if d_norm < 1e-12 {
            return Err(Kind::Usage.error("shear wave propagation_dir must be non-zero"));
        }
        let (k, alpha) = viscoelastic_wavenumber(
            spec.freq_hz,
            spec.density_kg_m3,
            spec.storage_modulus_pa,
            spec.loss_modulus_pa,
        )?;
        let scale = k / d_norm;
        let model = MotionModel::ShearWave {
            amplitude_m: spec.amplitude_m,
            freq_hz: spec.freq_hz,
            phase_rad: spec.phase_rad,
            wavevector_rad_m: [
                spec.propagation_dir[0] * scale,
                spec.propagation_dir[1] * scale,
                spec.propagation_dir[2] * scale,
            ],
            attenuation_per_m: alpha,
            origin_m: spec.origin_m,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn validate(&self) -> Result<(), Error> {
        self.validate_depth(0)
    }

    fn validate_depth(&self, depth: usize) -> Result<(), Error> {
        if depth > MAX_MOTION_DEPTH {
            return Err(Kind::Usage.error("motion model nesting exceeds maximum depth (8)"));
        }
        match self {
            MotionModel::Static => Ok(()),
            MotionModel::Linear { velocity_m_s, accel_m_s2 } => {
                if !finite3(*velocity_m_s) || !finite3(*accel_m_s2) {
                    return Err(Kind::Usage.error("linear motion velocity/accel must be finite"));
                }
                Ok(())
            }
            MotionModel::Harmonic { amplitude_m, freq_hz, phase_rad } => {
                if !finite3(*amplitude_m)
                    || !freq_hz.is_finite()
                    || *freq_hz < 0.0
                    || !phase_rad.is_finite()
                {
                    return Err(Kind::Usage.error(
                        "harmonic motion requires finite amplitude, phase and freq_hz >= 0",
                    ));
                }
                check_frequency(*freq_hz)?;
                Ok(())
            }
            MotionModel::Table { times_s, displacements_m, periodic } => {
                if times_s.len() < 2
                    || times_s.len() != displacements_m.len()
                    || !times_s.iter().all(|t| t.is_finite())
                    || times_s.windows(2).any(|w| w[1] < w[0])
                    || !displacements_m.iter().all(|&v| finite3(v))
                {
                    return Err(Kind::Usage.error(
                        "motion table requires >= 2 non-decreasing finite times and 3D displacements",
                    ));
                }
                if *periodic && times_s[times_s.len() - 1] - times_s[0] < MIN_PERIOD_S {
                    return Err(
                        Kind::Usage.error("periodic motion table requires period >= 0.1 ms")
                    );
                }
                Ok(())
            }
            MotionModel::Rigid { pivot_m, times_s, rotations_deg, translations_m, periodic } => {
                if !finite3(*pivot_m)
                    || times_s.len() < 2
                    || times_s.len() != rotations_deg.len()
                    || times_s.len() != translations_m.len()
                    || !times_s.iter().all(|t| t.is_finite())
                    || times_s.windows(2).any(|w| w[1] < w[0])
                    || !rotations_deg.iter().all(|&v| finite3(v))
                    || !translations_m.iter().all(|&v| finite3(v))
                {
                    return Err(Kind::Usage.error(
                        "rigid motion requires finite pivot, >= 2 times, rotations_deg and translations_m",
                    ));
                }
                if *periodic && times_s[times_s.len() - 1] - times_s[0] < MIN_PERIOD_S {
                    return Err(
                        Kind::Usage.error("periodic rigid motion requires period >= 0.1 ms")
                    );
                }
                Ok(())
            }
            MotionModel::Deformable {
                pivot_m,
                strain,
                freq_hz,
                phase_rad,
                times_s,
                amplitudes,
                periodic,
            } => {
                if !finite3(*pivot_m)
                    || !strain.iter().flatten().all(|v| v.is_finite())
                    || !freq_hz.is_finite()
                    || *freq_hz < 0.0
                    || !phase_rad.is_finite()
                {
                    return Err(Kind::Usage.error(
                        "deformable motion requires finite pivot, strain, phase and freq_hz >= 0",
                    ));
                }
                check_frequency(*freq_hz)?;
                if !times_s.is_empty() {
                    if times_s.len() < 2
                        || times_s.len() != amplitudes.len()
                        || !times_s.iter().all(|t| t.is_finite())
                        || times_s.windows(2).any(|w| w[1] < w[0])
                        || !amplitudes.iter().all(|a| a.is_finite())
                    {
                        return Err(Kind::Usage.error(
                            "deformable motion table requires >= 2 non-decreasing finite times and amplitudes",
                        ));
                    }
                    if *periodic && times_s[times_s.len() - 1] - times_s[0] < MIN_PERIOD_S {
                        return Err(Kind::Usage
                            .error("periodic deformable motion requires period >= 0.1 ms"));
                    }
                }
                Ok(())
            }
            MotionModel::ShearWave {
                amplitude_m,
                freq_hz,
                phase_rad,
                wavevector_rad_m,
                attenuation_per_m,
                origin_m,
            } => {
                if !finite3(*amplitude_m)
                    || !freq_hz.is_finite()
                    || *freq_hz < 0.0
                    || !phase_rad.is_finite()
                    || !finite3(*wavevector_rad_m)
                    || !attenuation_per_m.is_finite()
                    || *attenuation_per_m < 0.0
                    || !finite3(*origin_m)
                {
                    return Err(Kind::Usage.error(
                        "shear wave motion requires finite fields, freq_hz >= 0 and attenuation_per_m >= 0",
                    ));
                }
                check_frequency(*freq_hz)?;
                let k_norm = (wavevector_rad_m[0] * wavevector_rad_m[0]
                    + wavevector_rad_m[1] * wavevector_rad_m[1]
                    + wavevector_rad_m[2] * wavevector_rad_m[2])
                    .sqrt();
                if *attenuation_per_m > 0.0 && k_norm < 1e-12 {
                    return Err(Kind::Usage.error(
                        "shear wave with attenuation_per_m > 0 requires a non-zero wavevector_rad_m",
                    ));
                }
                Ok(())
            }
            MotionModel::WaveField { dims, origin_m, voxel_m, freq_hz, phase_rad, re_m, im_m } => {
                if dims.contains(&0) {
                    return Err(Kind::Usage.error("wave field dims must all be >= 1"));
                }
                let n = dims[0]
                    .checked_mul(dims[1])
                    .and_then(|v| v.checked_mul(dims[2]))
                    .ok_or_else(|| Kind::Usage.error("wave field dims overflow"))?;
                if n > MAX_WAVEFIELD_VOXELS {
                    return Err(Kind::Refused.error(format!(
                        "wave field has {n} voxels (limit {MAX_WAVEFIELD_VOXELS})"
                    )));
                }
                if re_m.len() != n || im_m.len() != n {
                    return Err(Kind::Usage.error(
                        "wave field re_m and im_m lengths must match dims[0] * dims[1] * dims[2]",
                    ));
                }
                if !finite3(*origin_m)
                    || !finite3(*voxel_m)
                    || voxel_m.iter().any(|&v| v <= 0.0)
                    || !freq_hz.is_finite()
                    || *freq_hz < 0.0
                    || !phase_rad.is_finite()
                    || !re_m.iter().all(|&v| finite3(v))
                    || !im_m.iter().all(|&v| finite3(v))
                {
                    return Err(Kind::Usage.error(
                        "wave field requires finite values, positive voxel_m and freq_hz >= 0",
                    ));
                }
                check_frequency(*freq_hz)?;
                Ok(())
            }
            MotionModel::PoiseuilleFlow {
                origin_m,
                axis,
                radius_m,
                v_max_m_s,
                profile_exponent,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                periodic_length_m,
                ..
            } => flow::validate_poiseuille(
                *origin_m,
                *axis,
                *radius_m,
                *v_max_m_s,
                *profile_exponent,
                *pulsatile_amp,
                *freq_hz,
                *phase_rad,
                *periodic_length_m,
            ),
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                rk4_step_s,
                periodic_box_m,
                ..
            } => flow::validate_flow_field(
                *dims,
                *origin_m,
                *voxel_m,
                velocity_m_s,
                *pulsatile_amp,
                *freq_hz,
                *phase_rad,
                *rk4_step_s,
                *periodic_box_m,
            ),
            MotionModel::FlowPaths { tubes } => flow::validate_flow_paths(tubes),
            MotionModel::Sum { models } => {
                if models.len() > 64 {
                    return Err(Kind::Usage.error("motion Sum may hold at most 64 terms"));
                }
                for m in models {
                    m.validate_depth(depth + 1)?;
                }
                Ok(())
            }
        }
    }

    /// Highest frequency in Hz of the harmonic components.
    fn highest_frequency(&self) -> f64 {
        match self {
            MotionModel::Harmonic { freq_hz, .. }
            | MotionModel::ShearWave { freq_hz, .. }
            | MotionModel::WaveField { freq_hz, .. } => *freq_hz,
            MotionModel::PoiseuilleFlow { pulsatile_amp, freq_hz, .. }
            | MotionModel::FlowField { pulsatile_amp, freq_hz, .. }
                if *pulsatile_amp != 0.0 =>
            {
                *freq_hz
            }
            MotionModel::FlowPaths { tubes } => tubes
                .iter()
                .filter(|t| t.pulsatile_amp != 0.0)
                .map(|t| t.freq_hz)
                .fold(0.0, f64::max),
            MotionModel::Deformable { freq_hz, times_s, .. } if times_s.is_empty() => *freq_hz,
            MotionModel::Sum { models } => {
                models.iter().map(MotionModel::highest_frequency).fold(0.0, f64::max)
            }
            _ => 0.0,
        }
    }

    /// True if any component rotates or spatially deforms the voxel frame, so that
    /// `local_jacobian_at` is not always the identity.
    pub fn has_rotation(&self) -> bool {
        match self {
            MotionModel::Deformable { strain, .. } => strain.iter().flatten().any(|&v| v != 0.0),
            MotionModel::Rigid { rotations_deg, .. } => {
                rotations_deg.iter().any(|&r| r != [0.0; 3])
            }
            MotionModel::ShearWave { amplitude_m, wavevector_rad_m, attenuation_per_m, .. } => {
                *amplitude_m != [0.0; 3]
                    && (*wavevector_rad_m != [0.0; 3] || *attenuation_per_m != 0.0)
            }
            MotionModel::WaveField { dims, re_m, im_m, .. } => {
                dims.iter().any(|&d| d > 1)
                    && (re_m.iter().any(|&v| v != [0.0; 3]) || im_m.iter().any(|&v| v != [0.0; 3]))
            }
            MotionModel::PoiseuilleFlow { v_max_m_s, profile_exponent, .. } => {
                *v_max_m_s != 0.0 && *profile_exponent < 100.0
            }
            MotionModel::FlowField { velocity_m_s, .. } => {
                velocity_m_s.iter().any(|&v| v != [0.0; 3])
            }
            MotionModel::FlowPaths { tubes } => tubes.iter().any(|t| t.v_max_m_s != 0.0),
            MotionModel::Sum { models } => models.iter().any(MotionModel::has_rotation),
            _ => false,
        }
    }

    pub fn is_static(&self) -> bool {
        match self {
            MotionModel::Static => true,
            MotionModel::Linear { velocity_m_s, accel_m_s2 } => {
                *velocity_m_s == [0.0; 3] && *accel_m_s2 == [0.0; 3]
            }
            MotionModel::Harmonic { amplitude_m, freq_hz, .. } => {
                *amplitude_m == [0.0; 3] || *freq_hz == 0.0
            }
            MotionModel::Table { displacements_m, .. } => {
                displacements_m.iter().all(|&v| v == [0.0; 3])
            }
            MotionModel::Rigid { rotations_deg, translations_m, .. } => {
                rotations_deg.iter().all(|&v| v == [0.0; 3])
                    && translations_m.iter().all(|&v| v == [0.0; 3])
            }
            MotionModel::Deformable { strain, freq_hz, times_s, amplitudes, .. } => {
                strain.iter().flatten().all(|&v| v == 0.0)
                    || (times_s.is_empty() && *freq_hz == 0.0)
                    || (!times_s.is_empty() && amplitudes.iter().all(|&a| a == 0.0))
            }
            MotionModel::ShearWave { amplitude_m, .. } => *amplitude_m == [0.0; 3],
            MotionModel::WaveField { re_m, im_m, .. } => {
                re_m.iter().all(|&v| v == [0.0; 3]) && im_m.iter().all(|&v| v == [0.0; 3])
            }
            MotionModel::PoiseuilleFlow { v_max_m_s, .. } => *v_max_m_s == 0.0,
            MotionModel::FlowField { velocity_m_s, .. } => {
                velocity_m_s.iter().all(|&v| v == [0.0; 3])
            }
            MotionModel::FlowPaths { tubes } => tubes.iter().all(|t| t.v_max_m_s == 0.0),
            MotionModel::Sum { models } => models.iter().all(MotionModel::is_static),
        }
    }

    /// True if a spin starting at `x0` remains strictly stationary (`position(x0, t) == x0` for
    /// all `t`), enabling the exact zero-overhead static fast path for stationary tissue outside
    /// localized blood vessels (`PoiseuilleFlow`, `FlowField`, `FlowPaths`).
    #[inline]
    pub fn is_stationary_at(&self, x0: Vec3) -> bool {
        match self {
            MotionModel::Static => true,
            MotionModel::PoiseuilleFlow { origin_m, axis, radius_m, v_max_m_s, .. } => {
                !flow::poiseuille_is_moving_at(*origin_m, *axis, *radius_m, *v_max_m_s, x0)
            }
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                periodic_box_m,
                ..
            } => !flow::flow_field_is_moving_at(
                *dims,
                *origin_m,
                *voxel_m,
                velocity_m_s,
                *periodic_box_m,
                x0,
            ),
            MotionModel::FlowPaths { tubes } => !flow::flow_paths_is_moving_at(tubes, x0),
            MotionModel::Sum { models } => models.iter().all(|m| m.is_stationary_at(x0)),
            _ => self.is_static(),
        }
    }

    /// Whether `position(x0, t)` is an exact affine function `A(t) * x0 + b(t)` of `x0`.
    pub fn is_affine(&self) -> bool {
        match self {
            MotionModel::Static
            | MotionModel::Linear { .. }
            | MotionModel::Harmonic { .. }
            | MotionModel::Table { .. }
            | MotionModel::Rigid { .. }
            | MotionModel::Deformable { .. } => true,
            MotionModel::ShearWave { .. }
            | MotionModel::WaveField { .. }
            | MotionModel::PoiseuilleFlow { .. }
            | MotionModel::FlowField { .. }
            | MotionModel::FlowPaths { .. } => false,
            MotionModel::Sum { models } => models.iter().all(MotionModel::is_affine),
        }
    }

    /// Whether any component enables fresh-blood Time-of-Flight equilibrium reset upon wrap.
    pub fn has_inflow_reset(&self) -> bool {
        match self {
            MotionModel::PoiseuilleFlow { periodic_length_m, reset_on_wrap, .. } => {
                *reset_on_wrap && periodic_length_m.is_some()
            }
            MotionModel::FlowField { periodic_box_m, reset_on_wrap, .. } => {
                *reset_on_wrap && periodic_box_m.is_some()
            }
            MotionModel::FlowPaths { tubes } => tubes.iter().any(|t| t.periodic && t.reset_on_wrap),
            MotionModel::Sum { models } => models.iter().any(MotionModel::has_inflow_reset),
            _ => false,
        }
    }

    /// Cumulative periodic wrap counter for a spin starting at `x0` evaluated at time `t`.
    /// When `has_inflow_reset()` is true and this counter changes between two time points,
    /// the spin exited the vessel outlet and was replaced by fresh unsaturated inflowing blood.
    pub fn inflow_wrap_count(&self, x0: Vec3, t: f64) -> i64 {
        match self {
            MotionModel::PoiseuilleFlow {
                origin_m,
                axis,
                radius_m,
                v_max_m_s,
                profile_exponent,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                periodic_length_m,
                reset_on_wrap,
            } if *reset_on_wrap && periodic_length_m.is_some() => {
                flow::poiseuille_velocity_and_wrap(
                    *origin_m,
                    *axis,
                    *radius_m,
                    *v_max_m_s,
                    *profile_exponent,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *periodic_length_m,
                    x0,
                    t,
                )
                .2
            }
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                rk4_step_s,
                periodic_box_m,
                reset_on_wrap,
            } if *reset_on_wrap && periodic_box_m.is_some() => {
                flow::flow_field_position_vel_wrap(
                    *dims,
                    *origin_m,
                    *voxel_m,
                    velocity_m_s,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *rk4_step_s,
                    *periodic_box_m,
                    x0,
                    t,
                )
                .2
            }
            MotionModel::FlowPaths { tubes }
                if tubes.iter().any(|tb| tb.periodic && tb.reset_on_wrap) =>
            {
                flow::flow_paths_position_vel_wrap(tubes, x0, t).2
            }
            MotionModel::Sum { models } => {
                let mut cur = x0;
                let mut total = 0_i64;
                for m in models {
                    total = total.wrapping_add(m.inflow_wrap_count(cur, t));
                    cur = m.position(cur, t);
                }
                total
            }
            _ => 0,
        }
    }

    /// Exact affine matrix and translation `(A(t), b(t))` such that `position(x0, t) = A x0 + b`,
    /// or `None` for spatially nonlinear wave fields.
    pub fn affine_at(&self, t: f64) -> Option<([[f64; 3]; 3], Vec3)> {
        if !self.is_affine() {
            return None;
        }
        let b = self.position([0.0, 0.0, 0.0], t);
        let c0 = self.position([1.0, 0.0, 0.0], t);
        let c1 = self.position([0.0, 1.0, 0.0], t);
        let c2 = self.position([0.0, 0.0, 1.0], t);
        let a = [
            [c0[0] - b[0], c1[0] - b[0], c2[0] - b[0]],
            [c0[1] - b[1], c1[1] - b[1], c2[1] - b[1]],
            [c0[2] - b[2], c1[2] - b[2], c2[2] - b[2]],
        ];
        Some((a, b))
    }

    /// Position `x(t)` in metres of a spin whose rest position at `t = 0` is `x0`.
    pub fn position(&self, x0: Vec3, t: f64) -> Vec3 {
        match self {
            MotionModel::Static => x0,
            MotionModel::Linear { velocity_m_s: v, accel_m_s2: a } => {
                [0, 1, 2].map(|k| x0[k] + v[k] * t + 0.5 * a[k] * t * t)
            }
            MotionModel::Harmonic { amplitude_m: amp, freq_hz, phase_rad } => {
                let s = (TAU * freq_hz * t + phase_rad).sin() - phase_rad.sin();
                [0, 1, 2].map(|k| x0[k] + amp[k] * s)
            }
            MotionModel::Table { times_s, displacements_m, periodic } => {
                let d = eval_table3(times_s, displacements_m, t, *periodic);
                [x0[0] + d[0], x0[1] + d[1], x0[2] + d[2]]
            }
            MotionModel::Rigid { pivot_m: p, times_s, rotations_deg, translations_m, periodic } => {
                let deg = eval_table3(times_s, rotations_deg, t, *periodic);
                let tr = eval_table3(times_s, translations_m, t, *periodic);
                let rot = euler_xyz_matrix(deg);
                let rel = [x0[0] - p[0], x0[1] - p[1], x0[2] - p[2]];
                let r = mat_vec(&rot, rel);
                [p[0] + r[0] + tr[0], p[1] + r[1] + tr[1], p[2] + r[2] + tr[2]]
            }
            MotionModel::Deformable {
                pivot_m: p,
                strain,
                freq_hz,
                phase_rad,
                times_s,
                amplitudes,
                periodic,
            } => {
                let w = strain_weight(times_s, amplitudes, *freq_hz, *phase_rad, *periodic, t);
                let rel = [x0[0] - p[0], x0[1] - p[1], x0[2] - p[2]];
                let d = mat_vec(strain, rel);
                [x0[0] + w * d[0], x0[1] + w * d[1], x0[2] + w * d[2]]
            }
            MotionModel::ShearWave {
                amplitude_m,
                freq_hz,
                phase_rad,
                wavevector_rad_m: kv,
                attenuation_per_m: alpha,
                origin_m,
            } => {
                let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
                let k_dot = kv[0] * rel[0] + kv[1] * rel[1] + kv[2] * rel[2];
                let env = if *alpha > 0.0 {
                    let k_norm = (kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]).sqrt();
                    let s = if k_norm > 1e-12 { k_dot / k_norm } else { 0.0 };
                    (-alpha * s).clamp(-MAX_ATTEN_EXP, MAX_ATTEN_EXP).exp()
                } else {
                    1.0
                };
                let fac = env * (TAU * freq_hz * t - k_dot + phase_rad).cos();
                [0, 1, 2].map(|k| x0[k] + amplitude_m[k] * fac)
            }
            MotionModel::WaveField { dims, origin_m, voxel_m, freq_hz, phase_rad, re_m, im_m } => {
                let grid =
                    WaveGridRef { dims: *dims, origin_m: *origin_m, voxel_m: *voxel_m, re_m, im_m };
                let (ur, ui) = trilinear_wave_at(grid, x0);
                let (sin_p, cos_p) = (TAU * freq_hz * t + phase_rad).sin_cos();
                [0, 1, 2].map(|k| x0[k] + ur[k] * cos_p - ui[k] * sin_p)
            }
            MotionModel::PoiseuilleFlow {
                origin_m,
                axis,
                radius_m,
                v_max_m_s,
                profile_exponent,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                periodic_length_m,
                ..
            } => {
                flow::poiseuille_velocity_and_wrap(
                    *origin_m,
                    *axis,
                    *radius_m,
                    *v_max_m_s,
                    *profile_exponent,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *periodic_length_m,
                    x0,
                    t,
                )
                .0
            }
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                rk4_step_s,
                periodic_box_m,
                ..
            } => {
                flow::flow_field_position_vel_wrap(
                    *dims,
                    *origin_m,
                    *voxel_m,
                    velocity_m_s,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *rk4_step_s,
                    *periodic_box_m,
                    x0,
                    t,
                )
                .0
            }
            MotionModel::FlowPaths { tubes } => flow::flow_paths_position_vel_wrap(tubes, x0, t).0,
            MotionModel::Sum { models } => models.iter().fold(x0, |cur, m| m.position(cur, t)),
        }
    }

    /// Instantaneous velocity `dx(x0, t)/dt` in m/s for a spin whose rest position is `x0`.
    pub fn velocity_at(&self, x0: Vec3, t: f64) -> Vec3 {
        match self {
            MotionModel::Static => [0.0; 3],
            MotionModel::Linear { velocity_m_s: v, accel_m_s2: a } => {
                [0, 1, 2].map(|k| v[k] + a[k] * t)
            }
            MotionModel::Harmonic { amplitude_m: amp, freq_hz, phase_rad } => {
                let w = TAU * freq_hz;
                let c = w * (w * t + phase_rad).cos();
                [0, 1, 2].map(|k| amp[k] * c)
            }
            MotionModel::PoiseuilleFlow {
                origin_m,
                axis,
                radius_m,
                v_max_m_s,
                profile_exponent,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                periodic_length_m,
                ..
            } => {
                flow::poiseuille_velocity_and_wrap(
                    *origin_m,
                    *axis,
                    *radius_m,
                    *v_max_m_s,
                    *profile_exponent,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *periodic_length_m,
                    x0,
                    t,
                )
                .1
            }
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                rk4_step_s,
                periodic_box_m,
                ..
            } => {
                flow::flow_field_position_vel_wrap(
                    *dims,
                    *origin_m,
                    *voxel_m,
                    velocity_m_s,
                    *pulsatile_amp,
                    *freq_hz,
                    *phase_rad,
                    *rk4_step_s,
                    *periodic_box_m,
                    x0,
                    t,
                )
                .1
            }
            MotionModel::FlowPaths { tubes } => flow::flow_paths_position_vel_wrap(tubes, x0, t).1,
            MotionModel::ShearWave {
                amplitude_m,
                freq_hz,
                phase_rad,
                wavevector_rad_m: kv,
                attenuation_per_m: alpha,
                origin_m,
            } => {
                let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
                let k_dot = kv[0] * rel[0] + kv[1] * rel[1] + kv[2] * rel[2];
                let env = if *alpha > 0.0 {
                    let k_norm = (kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]).sqrt();
                    let s = if k_norm > 1e-12 { k_dot / k_norm } else { 0.0 };
                    (-alpha * s).clamp(-MAX_ATTEN_EXP, MAX_ATTEN_EXP).exp()
                } else {
                    1.0
                };
                let fac = -env * TAU * freq_hz * (TAU * freq_hz * t - k_dot + phase_rad).sin();
                [0, 1, 2].map(|k| amplitude_m[k] * fac)
            }
            MotionModel::WaveField { dims, origin_m, voxel_m, freq_hz, phase_rad, re_m, im_m } => {
                let grid =
                    WaveGridRef { dims: *dims, origin_m: *origin_m, voxel_m: *voxel_m, re_m, im_m };
                let (ur, ui) = trilinear_wave_at(grid, x0);
                let w = TAU * freq_hz;
                let (sin_p, cos_p) = (w * t + phase_rad).sin_cos();
                [0, 1, 2].map(|k| w * (-ur[k] * sin_p - ui[k] * cos_p))
            }
            MotionModel::Table { .. }
            | MotionModel::Rigid { .. }
            | MotionModel::Deformable { .. }
            | MotionModel::Sum { .. } => {
                let h = 1e-7;
                let pp = self.position(x0, t + h);
                let pm = self.position(x0, t - h);
                [0, 1, 2].map(|k| (pp[k] - pm[k]) / (2.0 * h))
            }
        }
    }

    /// Displacement `x(t) - x0` in metres.
    #[inline]
    pub fn displacement(&self, x0: Vec3, t: f64) -> Vec3 {
        let p = self.position(x0, t);
        [p[0] - x0[0], p[1] - x0[1], p[2] - x0[2]]
    }

    /// Local 3x3 Jacobian `dx(t)/dx0` evaluated at rest position `x0` and time `t`.
    /// Equals `rotation_at(t)` for rigid/linearly deforming motion, and includes exact spatial
    /// strain gradients for [`MotionModel::ShearWave`] and [`MotionModel::WaveField`].
    pub fn local_jacobian_at(&self, x0: Vec3, t: f64) -> [[f64; 3]; 3] {
        match self {
            MotionModel::ShearWave {
                amplitude_m,
                freq_hz,
                phase_rad,
                wavevector_rad_m: kv,
                attenuation_per_m: alpha,
                origin_m,
            } => {
                let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
                let k_dot = kv[0] * rel[0] + kv[1] * rel[1] + kv[2] * rel[2];
                let k_norm = (kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]).sqrt();
                let (env, k_hat) = if k_norm > 1e-12 {
                    let s = k_dot / k_norm;
                    let e = if *alpha > 0.0 {
                        (-alpha * s).clamp(-MAX_ATTEN_EXP, MAX_ATTEN_EXP).exp()
                    } else {
                        1.0
                    };
                    (e, [kv[0] / k_norm, kv[1] / k_norm, kv[2] / k_norm])
                } else {
                    (1.0, [0.0; 3])
                };
                let (sin_a, cos_a) = (TAU * freq_hz * t - k_dot + phase_rad).sin_cos();
                let grad_s = env * (-alpha * cos_a + k_norm * sin_a);
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        (if i == j { 1.0 } else { 0.0 }) + amplitude_m[i] * grad_s * k_hat[j]
                    })
                })
            }
            MotionModel::WaveField { dims, origin_m, voxel_m, freq_hz, phase_rad, re_m, im_m } => {
                let grid =
                    WaveGridRef { dims: *dims, origin_m: *origin_m, voxel_m: *voxel_m, re_m, im_m };
                let (sin_p, cos_p) = (TAU * freq_hz * t + phase_rad).sin_cos();
                trilinear_wave_jacobian(grid, x0, cos_p, sin_p)
            }
            MotionModel::PoiseuilleFlow {
                origin_m,
                axis,
                radius_m,
                v_max_m_s,
                profile_exponent,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                ..
            } => flow::poiseuille_jacobian(
                *origin_m,
                *axis,
                *radius_m,
                *v_max_m_s,
                *profile_exponent,
                *pulsatile_amp,
                *freq_hz,
                *phase_rad,
                x0,
                t,
            ),
            MotionModel::FlowField {
                dims,
                origin_m,
                voxel_m,
                velocity_m_s,
                pulsatile_amp,
                freq_hz,
                phase_rad,
                rk4_step_s,
                periodic_box_m,
                ..
            } => flow::flow_field_jacobian(
                *dims,
                *origin_m,
                *voxel_m,
                velocity_m_s,
                *pulsatile_amp,
                *freq_hz,
                *phase_rad,
                *rk4_step_s,
                *periodic_box_m,
                x0,
                t,
            ),
            MotionModel::FlowPaths { tubes } => flow::flow_paths_jacobian(tubes, x0, t),
            MotionModel::Sum { models } => {
                let mut cur = x0;
                let mut acc = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for m in models {
                    let r = m.local_jacobian_at(cur, t);
                    cur = m.position(cur, t);
                    let mut next = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            next[i][j] =
                                r[i][0] * acc[0][j] + r[i][1] * acc[1][j] + r[i][2] * acc[2][j];
                        }
                    }
                    acc = next;
                }
                acc
            }
            _ => self.rotation_at(t),
        }
    }

    /// Local 3x3 matrix `dx(t)/dx0` at time `t`: the rotation of a rigid body, `1 + w(t) * strain`
    /// for a deformation, and the identity for a pure translation.
    pub fn rotation_at(&self, t: f64) -> [[f64; 3]; 3] {
        match self {
            MotionModel::Rigid { times_s, rotations_deg, periodic, .. } => {
                euler_xyz_matrix(eval_table3(times_s, rotations_deg, t, *periodic))
            }
            MotionModel::Deformable {
                strain,
                freq_hz,
                phase_rad,
                times_s,
                amplitudes,
                periodic,
                ..
            } => {
                let w = strain_weight(times_s, amplitudes, *freq_hz, *phase_rad, *periodic, t);
                let unit = |i, j| if i == j { 1.0 } else { 0.0 };
                std::array::from_fn(|i| std::array::from_fn(|j| unit(i, j) + w * strain[i][j]))
            }
            MotionModel::Sum { models } => {
                let mut acc = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for m in models {
                    let r = m.rotation_at(t);
                    let mut next = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            next[i][j] =
                                r[i][0] * acc[0][j] + r[i][1] * acc[1][j] + r[i][2] * acc[2][j];
                        }
                    }
                    acc = next;
                }
                acc
            }
            _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// Unit direction of the laboratory main magnetic field `B0 = B0 z_hat` expressed in the
    /// object's rest frame at time `t`, i.e., `normalize(R(t)^T [0, 0, 1])`.
    ///
    /// For pure translations this is always `[0, 0, 1]`. For rigid-body rotation `x(t) = R(t) x0`
    /// it equals the third row of `R(t)`, which directly drives the 6-term rotating susceptibility
    /// dipole field `dB0(r0, t) = sum_{p<=q} b'_p(t) b'_q(t) Phi_{pq}(r0)`.
    pub fn field_dir_in_object_frame(&self, t: f64) -> Vec3 {
        if !self.has_rotation() {
            return [0.0, 0.0, 1.0];
        }
        let r = self.rotation_at(t);
        // R^T * [0, 0, 1]^T is the third row of R: [R[2][0], R[2][1], R[2][2]].
        let v = [r[2][0], r[2][1], r[2][2]];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n > 1e-12 && n.is_finite() { [v[0] / n, v[1] / n, v[2] / n] } else { [0.0, 0.0, 1.0] }
    }

    /// Collects internal breakpoint times (seconds, global) in `(t_lo, t_hi)`.
    fn knots_in(&self, t_lo: f64, t_hi: f64, out: &mut Vec<f64>) {
        match self {
            MotionModel::Table { times_s, periodic, .. }
            | MotionModel::Rigid { times_s, periodic, .. }
            | MotionModel::Deformable { times_s, periodic, .. } => {
                if times_s.len() < 2 {
                    return;
                }
                let period = times_s[times_s.len() - 1] - times_s[0];
                if *periodic && period >= MIN_PERIOD_S {
                    let k0 = ((t_lo - times_s[0]) / period).floor() as i64;
                    let k1 = (((t_hi - times_s[0]) / period).ceil() as i64)
                        .min(k0.saturating_add(MAX_PERIODIC_REPS));
                    for k in k0..=k1 {
                        let shift = k as f64 * period;
                        for &t in times_s {
                            let tg = t + shift;
                            if tg > t_lo + 1e-12 && tg < t_hi - 1e-12 {
                                out.push(tg);
                            }
                        }
                    }
                } else {
                    for &t in times_s {
                        if t > t_lo + 1e-12 && t < t_hi - 1e-12 {
                            out.push(t);
                        }
                    }
                }
            }
            MotionModel::Sum { models } => {
                for m in models {
                    m.knots_in(t_lo, t_hi, out);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod flow_tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn poiseuille_flow_profile_pulsatility_and_wrap_count_match_analytics() {
        let m = MotionModel::PoiseuilleFlow {
            origin_m: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius_m: 0.01,
            v_max_m_s: 0.5,
            profile_exponent: 2.0,
            pulsatile_amp: 0.4,
            freq_hz: 1.0,
            phase_rad: 0.2,
            periodic_length_m: Some(0.02),
            reset_on_wrap: true,
        };
        m.validate().unwrap();
        // Centerline (r=0): v(0) = 0.5 * (1 + 0.4 sin(0.2))
        let v0 = m.velocity_at([0.0, 0.0, 0.0], 0.0);
        let expect_v0 = 0.5 * (1.0 + 0.4 * 0.2_f64.sin());
        assert!((v0[2] - expect_v0).abs() < 1e-12);
        // Half-radius (r = R/2): v = 0.75 * v_center
        let vh = m.velocity_at([0.005, 0.0, 0.0], 0.0);
        assert!((vh[2] - 0.75 * expect_v0).abs() < 1e-12);
        // Outside vessel (r > R): strictly stationary
        assert_eq!(m.velocity_at([0.015, 0.0, 0.0], 0.0), [0.0; 3]);
        assert_eq!(m.position([0.015, 0.0, 0.003], 0.2), [0.015, 0.0, 0.003]);
        // Periodic wrap count at t = 0.05 s: displacement > 0.02 m -> wraps at least once
        assert!(m.has_inflow_reset());
        assert!(m.inflow_wrap_count([0.0, 0.0, 0.0], 0.05) >= 1);
        assert_eq!(m.inflow_wrap_count([0.015, 0.0, 0.0], 0.05), 0);
    }

    #[test]
    fn flow_field_rk4_tracks_solid_body_vortex_accurately() {
        // Solid-body rotation velocity field: v(x, y, z) = (-omega*y, omega*x, 0)
        // Exact trajectory from (r0, 0, 0) at time t: (r0 cos(omega t), r0 sin(omega t), 0)
        // Trilinear interpolation is exact for linear functions of (x, y, z)!
        let omega = 4.0_f64;
        let origin = [-0.1, -0.1, -0.1];
        let step = 0.2;
        let mut vels = Vec::with_capacity(8);
        for iz in 0..2 {
            for iy in 0..2 {
                for ix in 0..2 {
                    let x = origin[0] + ix as f64 * step;
                    let y = origin[1] + iy as f64 * step;
                    let _ = iz;
                    vels.push([-omega * y, omega * x, 0.0]);
                }
            }
        }
        let field = MotionModel::FlowField {
            dims: [2, 2, 2],
            origin_m: origin,
            voxel_m: [step; 3],
            velocity_m_s: vels,
            pulsatile_amp: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            rk4_step_s: 1e-3,
            periodic_box_m: None,
            reset_on_wrap: false,
        };
        field.validate().unwrap();
        let x0 = [0.04, 0.0, 0.0];
        let t = 0.25; // omega * t = 1.0 rad
        let pos = field.position(x0, t);
        let expect = [0.04 * (omega * t).cos(), 0.04 * (omega * t).sin(), 0.0];
        assert!(
            (pos[0] - expect[0]).abs() < 1e-8 && (pos[1] - expect[1]).abs() < 1e-8,
            "RK4 vortex mismatch: got {pos:?} vs exact {expect:?}"
        );
    }

    fn flow_along_x(v: Vec<f64>, pulsatile_amp: f64, box_m: f64) -> MotionModel {
        MotionModel::FlowField {
            dims: [v.len(), 1, 1],
            origin_m: [0.0; 3],
            voxel_m: [1e-3; 3],
            velocity_m_s: v.into_iter().map(|v| [v, 0.0, 0.0]).collect(),
            pulsatile_amp,
            freq_hz: 1.0,
            phase_rad: FRAC_PI_2,
            rk4_step_s: 2e-3,
            periodic_box_m: Some([box_m, 1e-3, 1e-3]),
            reset_on_wrap: true,
        }
    }

    /// Ten nodes of 1 mm in a box of 10 mm: between the last node and the end of the box the
    /// velocity was zero, so every spin stopped at 9.1 mm.
    #[test]
    fn periodic_flow_field_passes_the_box_edge() {
        let m = flow_along_x(vec![0.1; 10], 0.0, 0.01);
        m.validate().unwrap();
        for (t, x) in [(0.05, 5e-3), (0.095, 9.5e-3), (0.25, 5e-3), (1.003, 3e-4)] {
            let p = m.position([0.0; 3], t);
            assert!((p[0] - x).abs() < 1e-9, "t={t}: {p:?}");
        }
        assert_eq!(m.inflow_wrap_count([0.0; 3], 0.25), 2);
        // Neighbours on both sides of the edge stay neighbours.
        let j = m.local_jacobian_at([0.0, 0.0, 0.0], 0.1);
        assert!((j[0][0] - 1.0).abs() < 1e-6, "{j:?}");
        // A box with a hole in it has no velocities there.
        assert!(flow_along_x(vec![0.1; 10], 0.0, 0.012).validate().is_err());
    }

    /// 512 steps for 512 s took one sample per heartbeat: 0.4267 m instead of 0.512 m.
    #[test]
    fn long_pulsatile_flow_field_follows_the_exact_displacement() {
        let mut m = flow_along_x(vec![1e-3; 1000], 0.5, 1.0);
        m.validate().unwrap();
        let p = m.position([0.0; 3], 512.0);
        assert!((p[0] - 0.512).abs() < 1e-9, "{p:?}");
        // At a quarter beat the pulsation adds amp / (2 pi f).
        let p = m.position([0.0; 3], 100.25);
        assert!((p[0] - 1e-3 * (100.25 + 0.5 / std::f64::consts::TAU)).abs() < 1e-9, "{p:?}");
        // dx/dt = a x w(t) grows as exp(a s), also with a fast pulsation.
        if let MotionModel::FlowField { velocity_m_s, freq_hz, .. } = &mut m {
            *velocity_m_s = (0..1000).map(|i| [0.5e-3 * i as f64, 0.0, 0.0]).collect();
            *freq_hz = 400.0;
        }
        let p = m.position([0.1, 0.0, 0.0], 1.0);
        assert!((p[0] - 0.1 * 0.5_f64.exp()).abs() < 1e-6, "{p:?}");
    }

    /// At the outlet one neighbour is already back at the inlet; the difference between the two
    /// used to give a stretch of about -50 instead of 1.
    #[test]
    fn flow_paths_jacobian_does_not_jump_at_the_outlet() {
        let m = MotionModel::FlowPaths {
            tubes: vec![FlowTube {
                centerline_m: vec![[0.0; 3], [0.01, 0.0, 0.0]],
                radius_m: 0.01,
                v_max_m_s: 0.1,
                profile_exponent: 200.0,
                pulsatile_amp: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                periodic: true,
                reset_on_wrap: true,
            }],
        };
        let j = m.local_jacobian_at([0.005, 0.0, 0.0], 0.05);
        assert!((j[0][0] - 1.0).abs() < 1e-6, "{j:?}");
    }

    #[test]
    fn flow_paths_curved_90deg_vessel_conserves_arc_length_and_cross_section() {
        // 90-degree circular arc of radius R_bend = 0.1 m in the x-y plane
        let r_bend = 0.1_f64;
        let n_pts = 65;
        let centerline: Vec<Vec3> = (0..n_pts)
            .map(|i| {
                let th = FRAC_PI_2 * (i as f64 / (n_pts - 1) as f64);
                [r_bend * th.cos(), r_bend * th.sin(), 0.0]
            })
            .collect();
        let paths = MotionModel::FlowPaths {
            tubes: vec![FlowTube {
                centerline_m: centerline,
                radius_m: 0.01,
                v_max_m_s: 0.2,
                profile_exponent: 2.0,
                pulsatile_amp: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                periodic: true,
                reset_on_wrap: true,
            }],
        };
        paths.validate().unwrap();
        // Start on centerline at theta = 0 (x = 0.1, y = 0, z = 0); after dt = 0.25 s, arc s = 0.05 m
        let s_expect = 0.05;
        let th_expect = s_expect / r_bend;
        let pos = paths.position([r_bend, 0.0, 0.0], 0.25);
        assert!(
            (pos[0] - r_bend * th_expect.cos()).abs() < 2e-4
                && (pos[1] - r_bend * th_expect.sin()).abs() < 2e-4
                && pos[2].abs() < 1e-10,
            "curved FlowPaths pos={pos:?}"
        );
        // Far outside vessel: stationary
        assert_eq!(paths.position([0.0, 0.0, 0.0], 0.25), [0.0; 3]);
    }

    #[test]
    fn flow_models_reject_adversarial_inputs() {
        // Zero axis
        assert!(
            MotionModel::PoiseuilleFlow {
                origin_m: [0.0; 3],
                axis: [0.0; 3],
                radius_m: 0.01,
                v_max_m_s: 0.2,
                profile_exponent: 2.0,
                pulsatile_amp: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                periodic_length_m: None,
                reset_on_wrap: false,
            }
            .validate()
            .is_err()
        );
        // Bad grid length in FlowField
        assert!(
            MotionModel::FlowField {
                dims: [2, 2, 2],
                origin_m: [0.0; 3],
                voxel_m: [0.01; 3],
                velocity_m_s: vec![[0.0; 3]; 3],
                pulsatile_amp: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                rk4_step_s: 1e-3,
                periodic_box_m: None,
                reset_on_wrap: false,
            }
            .validate()
            .is_err()
        );
        // Duplicate consecutive points in FlowPaths
        assert!(
            MotionModel::FlowPaths {
                tubes: vec![FlowTube {
                    centerline_m: vec![[0.0; 3], [0.0; 3]],
                    radius_m: 0.01,
                    v_max_m_s: 0.2,
                    profile_exponent: 2.0,
                    pulsatile_amp: 0.0,
                    freq_hz: 0.0,
                    phase_rad: 0.0,
                    periodic: false,
                    reset_on_wrap: false,
                }],
            }
            .validate()
            .is_err()
        );
    }
}
