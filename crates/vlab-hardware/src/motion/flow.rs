//! General 3D hemodynamic & fluid flow kinematics for [`super::MotionModel`]:
//! - [`PoiseuilleFlow`]: cylindrical laminar/plug/power-law pulsatile vessel flow with optional
//!   periodic recirculation and Time-of-Flight (TOF) fresh-blood inflow reset,
//! - [`FlowField`]: 3D Eulerian / 4D-flow gridded velocity field integrated via 4th-order
//!   Runge-Kutta (JEMRIS / 4D-flow MRI parity),
//! - [`FlowTube`] / [`MotionModel::FlowPaths`]: curved 3D vessel centerlines with Bishop-frame
//!   parallel transport and cross-sectional velocity profiles (KomaMRI `FlowPath` parity).

use super::{MAX_FREQ_HZ, MAX_WAVEFIELD_VOXELS, check_frequency, finite3};
use crate::{
    bloch::Vec3,
    error::{Error, Kind},
    linalg::{cross3, dot3, norm3},
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Maximum curved tubes in a single [`MotionModel::FlowPaths`] model.
const MAX_FLOW_TUBES: usize = 64;
/// Maximum polyline vertices per [`FlowTube`].
const MAX_TUBE_POINTS: usize = 4096;

/// One curved 3D vessel centerline tube for [`super::MotionModel::FlowPaths`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FlowTube {
    /// Ordered 3D centerline points `[x, y, z]` in metres (`>= 2` distinct consecutive points).
    pub centerline_m: Vec<Vec3>,
    /// Vessel lumen radius in metres (`> 0`). Spins outside the tube remain stationary.
    pub radius_m: f64,
    /// Peak centerline velocity in m/s (positive flows from `centerline_m[0]` toward the end).
    pub v_max_m_s: f64,
    /// Power-law velocity profile exponent `n > 0`: `v(r) = v_max * (1 - (r/R)^n)`.
    /// Default `2.0` gives exact parabolic laminar Poiseuille flow; large `n` approaches plug flow.
    #[serde(default = "default_profile_exp")]
    pub profile_exponent: f64,
    /// Optional fractional sinusoidal cardiac pulsatility `v(t) = v0 * (1 + amp * sin(2 pi f t + phi))`.
    #[serde(default)]
    pub pulsatile_amp: f64,
    #[serde(default)]
    pub freq_hz: f64,
    #[serde(default)]
    pub phase_rad: f64,
    /// Wrap arc-length periodically from vessel outlet back to inlet.
    #[serde(default)]
    pub periodic: bool,
    /// When `periodic` is true, reset magnetization to fresh thermal equilibrium on inlet re-entry
    /// (models Time-of-Flight bright-blood inflow enhancement).
    #[serde(default)]
    pub reset_on_wrap: bool,
}

pub(super) fn default_profile_exp() -> f64 {
    2.0
}

pub(super) fn default_rk4_step_s() -> f64 {
    2e-3
}

/// Exact temporal scale `w(t) = 1 + A * sin(2 pi f t + phi)` for pulsatile flow.
#[inline]
pub(super) fn pulsatile_scale(amp: f64, freq_hz: f64, phase_rad: f64, t: f64) -> f64 {
    if amp == 0.0 || freq_hz == 0.0 {
        1.0
    } else {
        1.0 + amp * (TAU * freq_hz * t + phase_rad).sin()
    }
}

/// Exact analytical time integral `int_0^t (1 + A * sin(2 pi f u + phi)) du`.
#[inline]
pub(super) fn pulsatile_integral(amp: f64, freq_hz: f64, phase_rad: f64, t: f64) -> f64 {
    if amp == 0.0 || freq_hz == 0.0 {
        t
    } else {
        let w = TAU * freq_hz;
        t + (amp / w) * (phase_rad.cos() - (w * t + phase_rad).cos())
    }
}

#[inline]
fn normalize_axis(axis: Vec3) -> Option<Vec3> {
    let n = norm3(axis);
    if n > 1e-12 && n.is_finite() { Some([axis[0] / n, axis[1] / n, axis[2] / n]) } else { None }
}

/// Radial velocity factor `1 - (r / R)^n` inside a circular lumen (`0.0` outside).
#[inline]
fn lumen_factor(r: f64, radius_m: f64, exp: f64) -> f64 {
    if r >= radius_m {
        return 0.0;
    }
    let ratio = (r / radius_m).clamp(0.0, 1.0);
    if exp >= 100.0 {
        1.0
    } else if (exp - 2.0).abs() <= 1e-12 {
        1.0 - ratio * ratio
    } else {
        (1.0 - ratio.powf(exp)).max(0.0)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_poiseuille(
    origin_m: Vec3,
    axis: Vec3,
    radius_m: f64,
    v_max_m_s: f64,
    profile_exponent: f64,
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    periodic_length_m: Option<f64>,
) -> Result<(), Error> {
    if !finite3(origin_m)
        || !finite3(axis)
        || normalize_axis(axis).is_none()
        || !radius_m.is_finite()
        || radius_m <= 0.0
        || !v_max_m_s.is_finite()
        || !profile_exponent.is_finite()
        || profile_exponent <= 0.0
        || !pulsatile_amp.is_finite()
        || !freq_hz.is_finite()
        || freq_hz < 0.0
        || !phase_rad.is_finite()
    {
        return Err(Kind::Usage.error(
            "poiseuille_flow requires finite fields, non-zero axis, radius_m > 0, profile_exponent > 0 and freq_hz >= 0",
        ));
    }
    check_frequency(freq_hz)?;
    if let Some(len) = periodic_length_m
        && (!len.is_finite() || len <= 0.0)
    {
        return Err(Kind::Usage.error("poiseuille_flow periodic_length_m must be finite and > 0"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn poiseuille_velocity_and_wrap(
    origin_m: Vec3,
    axis: Vec3,
    radius_m: f64,
    v_max_m_s: f64,
    profile_exponent: f64,
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    periodic_length_m: Option<f64>,
    x0: Vec3,
    t: f64,
) -> (Vec3, Vec3, i64) {
    let Some(hat) = normalize_axis(axis) else {
        return (x0, [0.0; 3], 0);
    };
    let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
    let s0 = dot3(rel, hat);
    let perp = [rel[0] - s0 * hat[0], rel[1] - s0 * hat[1], rel[2] - s0 * hat[2]];
    let r = norm3(perp);
    let fac = lumen_factor(r, radius_m, profile_exponent);
    if fac == 0.0 || v_max_m_s == 0.0 {
        return (x0, [0.0; 3], 0);
    }
    let v_r = v_max_m_s * fac;
    let ds = v_r * pulsatile_integral(pulsatile_amp, freq_hz, phase_rad, t);
    let v_inst = v_r * pulsatile_scale(pulsatile_amp, freq_hz, phase_rad, t);
    let vel = [v_inst * hat[0], v_inst * hat[1], v_inst * hat[2]];
    if let Some(len) = periodic_length_m {
        let s_raw = s0 + ds;
        let wrap = (s_raw / len).floor() as i64;
        let s_wrapped = s_raw - wrap as f64 * len;
        let pos = [
            origin_m[0] + perp[0] + s_wrapped * hat[0],
            origin_m[1] + perp[1] + s_wrapped * hat[1],
            origin_m[2] + perp[2] + s_wrapped * hat[2],
        ];
        (pos, vel, wrap)
    } else {
        let pos = [x0[0] + ds * hat[0], x0[1] + ds * hat[1], x0[2] + ds * hat[2]];
        (pos, vel, 0)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn poiseuille_jacobian(
    origin_m: Vec3,
    axis: Vec3,
    radius_m: f64,
    v_max_m_s: f64,
    profile_exponent: f64,
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    x0: Vec3,
    t: f64,
) -> [[f64; 3]; 3] {
    let mut jac = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let Some(hat) = normalize_axis(axis) else {
        return jac;
    };
    let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
    let s0 = dot3(rel, hat);
    let perp = [rel[0] - s0 * hat[0], rel[1] - s0 * hat[1], rel[2] - s0 * hat[2]];
    let r = norm3(perp);
    if r >= radius_m || r <= 1e-15 || v_max_m_s == 0.0 || profile_exponent >= 100.0 {
        return jac;
    }
    let ratio = r / radius_m;
    let dv_dr = -v_max_m_s * profile_exponent * ratio.powf(profile_exponent - 1.0) / radius_m;
    let tau = pulsatile_integral(pulsatile_amp, freq_hz, phase_rad, t);
    let coeff = dv_dr * tau / r;
    for i in 0..3 {
        for j in 0..3 {
            jac[i][j] += coeff * hat[i] * perp[j];
        }
    }
    jac
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_flow_field(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    rk4_step_s: f64,
    periodic_box_m: Option<Vec3>,
) -> Result<(), Error> {
    if dims.contains(&0) {
        return Err(Kind::Usage.error("flow_field dims must all be >= 1"));
    }
    let n = dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .ok_or_else(|| Kind::Usage.error("flow_field dims overflow"))?;
    if n > MAX_WAVEFIELD_VOXELS {
        return Err(Kind::Refused
            .error(format!("flow_field has {n} voxels (limit {MAX_WAVEFIELD_VOXELS})")));
    }
    if velocity_m_s.len() != n {
        return Err(Kind::Usage.error("flow_field velocity_m_s length must match nx * ny * nz"));
    }
    if !finite3(origin_m)
        || !finite3(voxel_m)
        || voxel_m.iter().any(|&v| v <= 0.0)
        || !velocity_m_s.iter().all(|&v| finite3(v))
        || !pulsatile_amp.is_finite()
        || !freq_hz.is_finite()
        || freq_hz < 0.0
        || !phase_rad.is_finite()
        || !rk4_step_s.is_finite()
        || rk4_step_s <= 0.0
    {
        return Err(Kind::Usage.error(
            "flow_field requires finite values, positive voxel_m, rk4_step_s > 0 and freq_hz >= 0",
        ));
    }
    check_frequency(freq_hz)?;
    if let Some(pbox) = periodic_box_m
        && (!finite3(pbox) || pbox.iter().any(|&v| v <= 0.0))
    {
        return Err(Kind::Usage.error("flow_field periodic_box_m must be finite and > 0"));
    }
    // The last node connects to the first of the next box over at most one voxel. A wider gap has
    // no velocities, and spins would stand still in it.
    if let Some(pbox) = periodic_box_m
        && (0..3).any(|a| pbox[a] > dims[a] as f64 * voxel_m[a] * (1.0 + 1e-6))
    {
        return Err(Kind::Usage
            .error("flow_field periodic_box_m must not exceed dims * voxel_m on any axis"));
    }
    Ok(())
}

/// Trilinear velocity at `pos`; zero outside the grid. With a periodic box the gap between the
/// last node and the end of the box runs to the first node of the next box.
#[inline]
fn sample_velocity_grid(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    periodic_box_m: Option<Vec3>,
    pos: Vec3,
) -> Vec3 {
    let [nx, ny, nz] = dims;
    let coord = |axis: usize, n: usize| -> Option<(usize, usize, f64)> {
        let u = (pos[axis] - origin_m[axis]) / voxel_m[axis];
        let period = periodic_box_m.map_or(0.0, |b| b[axis] / voxel_m[axis]);
        let last = (n - 1) as f64;
        if u > last && u < period {
            return Some((n - 1, 0, (u - last) / (period - last)));
        }
        if n <= 1 {
            // Single-voxel slab: accept within half a voxel of center.
            if u.abs() <= 0.5 + 1e-9 { Some((0, 0, 0.0)) } else { None }
        } else if u < -1e-9 || u > (n - 1) as f64 + 1e-9 {
            None
        } else {
            let uc = u.clamp(0.0, (n - 1) as f64);
            let i0 = (uc.floor() as usize).min(n - 2);
            Some((i0, i0 + 1, uc - i0 as f64))
        }
    };
    let (Some((ix0, ix1, tx)), Some((iy0, iy1, ty)), Some((iz0, iz1, tz))) =
        (coord(0, nx), coord(1, ny), coord(2, nz))
    else {
        return [0.0; 3];
    };
    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let wz = [1.0 - tz, tz];
    let xs = [ix0, ix1];
    let ys = [iy0, iy1];
    let zs = [iz0, iz1];
    let mut v = [0.0; 3];
    for (cz, &iz) in zs.iter().enumerate() {
        let z_off = iz * nx * ny;
        for (cy, &iy) in ys.iter().enumerate() {
            let yz_off = z_off + iy * nx;
            let wyz = wy[cy] * wz[cz];
            for (cx, &ix) in xs.iter().enumerate() {
                let w = wx[cx] * wyz;
                let gv = velocity_m_s[yz_off + ix];
                v[0] += w * gv[0];
                v[1] += w * gv[1];
                v[2] += w * gv[2];
            }
        }
    }
    v
}

#[inline]
fn wrap_box(pos: Vec3, origin_m: Vec3, periodic_box_m: Option<Vec3>) -> (Vec3, i64) {
    let Some(pbox) = periodic_box_m else {
        return (pos, 0);
    };
    let mut out = pos;
    let mut wraps = 0_i64;
    for a in 0..3 {
        let rel = pos[a] - origin_m[a];
        let w = (rel / pbox[a]).floor() as i64;
        if w != 0 {
            out[a] = origin_m[a] + (rel - w as f64 * pbox[a]);
            wraps = wraps.wrapping_add(w.abs());
        }
    }
    (out, wraps)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flow_field_position_vel_wrap(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    rk4_step_s: f64,
    periodic_box_m: Option<Vec3>,
    x0: Vec3,
    t: f64,
) -> (Vec3, Vec3, i64) {
    let sc = pulsatile_scale(pulsatile_amp, freq_hz, phase_rad, t);
    let velocity = |p: Vec3| {
        sample_velocity_grid(dims, origin_m, voxel_m, velocity_m_s, periodic_box_m, p)
            .map(|v| v * sc)
    };
    if t.abs() <= 1e-15 || velocity(x0) == [0.0; 3] && sc != 0.0 {
        return (x0, velocity(x0), 0);
    }
    let pos = flow_field_path(
        dims,
        origin_m,
        voxel_m,
        velocity_m_s,
        pulsatile_amp,
        freq_hz,
        phase_rad,
        rk4_step_s,
        periodic_box_m,
        x0,
        t,
    );
    let (wrapped_pos, wraps) = wrap_box(pos, origin_m, periodic_box_m);
    (wrapped_pos, velocity(wrapped_pos), wraps)
}

/// Position at `t` without wrapping it back into the periodic box.
///
/// The velocity is a map times one factor of time, `dx/dt = v(x) w(t)`. In the time
/// `s = int_0^t w` this reads `dx/ds = v(x)`: the pulsation is then exact at any frequency, and
/// the RK4 steps only have to follow the map. Their number grows with `t`; fewer steps would
/// quietly give another position.
#[allow(clippy::too_many_arguments)]
fn flow_field_path(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    rk4_step_s: f64,
    periodic_box_m: Option<Vec3>,
    x0: Vec3,
    t: f64,
) -> Vec3 {
    let vel_at = |p: Vec3| -> Vec3 {
        let (pw, _) = wrap_box(p, origin_m, periodic_box_m);
        sample_velocity_grid(dims, origin_m, voxel_m, velocity_m_s, periodic_box_m, pw)
    };
    let s_end = pulsatile_integral(pulsatile_amp, freq_hz, phase_rad, t);
    // At the peak of the pulsation a step in `s` lasts no longer than `rk4_step_s` in time.
    let peak = if freq_hz == 0.0 { 1.0 } else { 1.0 + pulsatile_amp.abs() };
    let n_steps = (s_end.abs() * peak / rk4_step_s).ceil().max(1.0) as usize;
    let h = s_end / n_steps as f64;
    let mut pos = x0;
    for _ in 0..n_steps {
        let k1 = vel_at(pos);
        if k1 == [0.0; 3] {
            // Outside the grid or in a stagnation point the spin stays.
            break;
        }
        let p2 = [pos[0] + 0.5 * h * k1[0], pos[1] + 0.5 * h * k1[1], pos[2] + 0.5 * h * k1[2]];
        let k2 = vel_at(p2);
        let p3 = [pos[0] + 0.5 * h * k2[0], pos[1] + 0.5 * h * k2[1], pos[2] + 0.5 * h * k2[2]];
        let k3 = vel_at(p3);
        let p4 = [pos[0] + h * k3[0], pos[1] + h * k3[1], pos[2] + h * k3[2]];
        let k4 = vel_at(p4);
        for a in 0..3 {
            pos[a] += (h / 6.0) * (k1[a] + 2.0 * k2[a] + 2.0 * k3[a] + k4[a]);
        }
    }
    pos
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flow_field_jacobian(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    pulsatile_amp: f64,
    freq_hz: f64,
    phase_rad: f64,
    rk4_step_s: f64,
    periodic_box_m: Option<Vec3>,
    x0: Vec3,
    t: f64,
) -> [[f64; 3]; 3] {
    let mut jac = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if t.abs() <= 1e-15 {
        return jac;
    }
    // The unwrapped path, so that two neighbours on both sides of the box edge stay neighbours.
    let path = |x: Vec3| {
        flow_field_path(
            dims,
            origin_m,
            voxel_m,
            velocity_m_s,
            pulsatile_amp,
            freq_hz,
            phase_rad,
            rk4_step_s,
            periodic_box_m,
            x,
            t,
        )
    };
    for j in 0..3 {
        let eps = 0.05 * voxel_m[j];
        let mut xp = x0;
        let mut xm = x0;
        xp[j] += eps;
        xm[j] -= eps;
        let (pp, pm) = (path(xp), path(xm));
        for i in 0..3 {
            jac[i][j] = (pp[i] - pm[i]) / (2.0 * eps);
        }
    }
    jac
}

pub(super) fn validate_flow_paths(tubes: &[FlowTube]) -> Result<(), Error> {
    if tubes.is_empty() || tubes.len() > MAX_FLOW_TUBES {
        return Err(
            Kind::Usage.error(format!("flow_paths requires between 1 and {MAX_FLOW_TUBES} tubes"))
        );
    }
    for (ti, tube) in tubes.iter().enumerate() {
        if tube.centerline_m.len() < 2 || tube.centerline_m.len() > MAX_TUBE_POINTS {
            return Err(Kind::Usage.error(format!(
                "flow_paths tube {ti} requires between 2 and {MAX_TUBE_POINTS} centerline points"
            )));
        }
        if !tube.centerline_m.iter().all(|&p| finite3(p))
            || !tube.radius_m.is_finite()
            || tube.radius_m <= 0.0
            || !tube.v_max_m_s.is_finite()
            || !tube.profile_exponent.is_finite()
            || tube.profile_exponent <= 0.0
            || !tube.pulsatile_amp.is_finite()
            || !tube.freq_hz.is_finite()
            || tube.freq_hz < 0.0
            || !tube.phase_rad.is_finite()
        {
            return Err(Kind::Usage.error(format!(
                "flow_paths tube {ti} has invalid non-finite or non-positive parameters"
            )));
        }
        if tube.freq_hz > MAX_FREQ_HZ {
            check_frequency(tube.freq_hz)?;
        }
        let mut total_len = 0.0;
        for seg in tube.centerline_m.windows(2) {
            let d = [seg[1][0] - seg[0][0], seg[1][1] - seg[0][1], seg[1][2] - seg[0][2]];
            let l = norm3(d);
            if l <= 1e-12 {
                return Err(Kind::Usage.error(format!(
                    "flow_paths tube {ti} contains zero-length centerline segment"
                )));
            }
            total_len += l;
        }
        if total_len <= 1e-12 {
            return Err(Kind::Usage.error(format!("flow_paths tube {ti} has zero length")));
        }
    }
    Ok(())
}

/// Parallel-transport an orthonormal frame `(t_hat, n1, n2)` from tangent `t_prev` to `t_next`
/// (minimal-twist Bishop frame).
#[inline]
fn transport_frame(t_prev: Vec3, n1_prev: Vec3, t_next: Vec3) -> (Vec3, Vec3) {
    let c = dot3(t_prev, t_next).clamp(-1.0, 1.0);
    let n1 = if c > 1.0 - 1e-12 {
        n1_prev
    } else if c < -1.0 + 1e-12 {
        [-n1_prev[0], -n1_prev[1], -n1_prev[2]]
    } else {
        let axis = cross3(t_prev, t_next);
        let s = norm3(axis);
        let k = [axis[0] / s, axis[1] / s, axis[2] / s];
        let k_dot_n = dot3(k, n1_prev);
        let k_x_n = cross3(k, n1_prev);
        [
            n1_prev[0] * c + k_x_n[0] * s + k[0] * k_dot_n * (1.0 - c),
            n1_prev[1] * c + k_x_n[1] * s + k[1] * k_dot_n * (1.0 - c),
            n1_prev[2] * c + k_x_n[2] * s + k[2] * k_dot_n * (1.0 - c),
        ]
    };
    // Re-orthonormalize cleanly against `t_next`.
    let proj = dot3(n1, t_next);
    let n1_o = [n1[0] - proj * t_next[0], n1[1] - proj * t_next[1], n1[2] - proj * t_next[2]];
    let len = norm3(n1_o).max(1e-15);
    let n1_u = [n1_o[0] / len, n1_o[1] / len, n1_o[2] / len];
    let n2_u = cross3(t_next, n1_u);
    (n1_u, n2_u)
}

#[inline]
fn initial_normal(t0: Vec3) -> (Vec3, Vec3) {
    let ref_v = if t0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let n1 = cross3(t0, ref_v);
    let l = norm3(n1).max(1e-15);
    let n1_u = [n1[0] / l, n1[1] / l, n1[2] / l];
    (n1_u, cross3(t0, n1_u))
}

/// Fast zero-`sqrt` check whether `x0` lies inside any vessel lumen of `tubes` with non-zero flow.
#[inline]
pub(super) fn flow_paths_is_moving_at(tubes: &[FlowTube], x0: Vec3) -> bool {
    for tube in tubes {
        if tube.v_max_m_s == 0.0 || tube.centerline_m.len() < 2 {
            continue;
        }
        let r2_max = tube.radius_m * tube.radius_m;
        let pts = &tube.centerline_m;
        for seg_i in 0..(pts.len() - 1) {
            let p0 = pts[seg_i];
            let p1 = pts[seg_i + 1];
            let sx = p1[0] - p0[0];
            let sy = p1[1] - p0[1];
            let sz = p1[2] - p0[2];
            let seg_len2 = sx * sx + sy * sy + sz * sz;
            if seg_len2 <= 1e-30 {
                continue;
            }
            let rx = x0[0] - p0[0];
            let ry = x0[1] - p0[1];
            let rz = x0[2] - p0[2];
            let u = ((rx * sx + ry * sy + rz * sz) / seg_len2).clamp(0.0, 1.0);
            let ox = rx - u * sx;
            let oy = ry - u * sy;
            let oz = rz - u * sz;
            if ox * ox + oy * oy + oz * oz < r2_max {
                return true;
            }
        }
    }
    false
}

#[inline]
pub(super) fn poiseuille_is_moving_at(
    origin_m: Vec3,
    axis: Vec3,
    radius_m: f64,
    v_max_m_s: f64,
    x0: Vec3,
) -> bool {
    if v_max_m_s == 0.0 {
        return false;
    }
    let Some(hat) = normalize_axis(axis) else {
        return false;
    };
    let rel = [x0[0] - origin_m[0], x0[1] - origin_m[1], x0[2] - origin_m[2]];
    let s0 = dot3(rel, hat);
    let perp = [rel[0] - s0 * hat[0], rel[1] - s0 * hat[1], rel[2] - s0 * hat[2]];
    dot3(perp, perp) < radius_m * radius_m
}

#[inline]
pub(super) fn flow_field_is_moving_at(
    dims: [usize; 3],
    origin_m: Vec3,
    voxel_m: Vec3,
    velocity_m_s: &[Vec3],
    periodic_box_m: Option<Vec3>,
    x0: Vec3,
) -> bool {
    sample_velocity_grid(dims, origin_m, voxel_m, velocity_m_s, periodic_box_m, x0) != [0.0; 3]
}

/// Evaluate curved-tube Lagrangian position, instantaneous velocity, and wrap count for `x0` at `t`.
///
/// Uses a zero-`sqrt`, zero-`transport_frame` distance-only first pass over all tubes so spins
/// outside every vessel lumen exit immediately without computing any Bishop frames or arc lengths.
pub(super) fn flow_paths_position_vel_wrap(
    tubes: &[FlowTube],
    x0: Vec3,
    t: f64,
) -> (Vec3, Vec3, i64) {
    // Pass 1 (zero sqrt, zero cross product): find closest segment within lumen radius `R`.
    let mut best: Option<(usize, usize, f64, f64)> = None; // (tube_idx, seg_idx, d2, u_frac)
    for (ti, tube) in tubes.iter().enumerate() {
        let pts = &tube.centerline_m;
        if pts.len() < 2 {
            continue;
        }
        let r2_max = tube.radius_m * tube.radius_m;
        for seg_i in 0..(pts.len() - 1) {
            let p0 = pts[seg_i];
            let p1 = pts[seg_i + 1];
            let sx = p1[0] - p0[0];
            let sy = p1[1] - p0[1];
            let sz = p1[2] - p0[2];
            let seg_len2 = sx * sx + sy * sy + sz * sz;
            if seg_len2 <= 1e-30 {
                continue;
            }
            let rx = x0[0] - p0[0];
            let ry = x0[1] - p0[1];
            let rz = x0[2] - p0[2];
            let u = ((rx * sx + ry * sy + rz * sz) / seg_len2).clamp(0.0, 1.0);
            let ox = rx - u * sx;
            let oy = ry - u * sy;
            let oz = rz - u * sz;
            let d2 = ox * ox + oy * oy + oz * oz;
            if d2 < r2_max && best.is_none_or(|b| d2 < b.2) {
                best = Some((ti, seg_i, d2, u));
            }
        }
    }

    let Some((ti, best_seg, d2, best_u)) = best else {
        return (x0, [0.0; 3], 0);
    };
    let tube = &tubes[ti];
    let r = d2.sqrt();
    let fac = lumen_factor(r, tube.radius_m, tube.profile_exponent);
    if fac == 0.0 || tube.v_max_m_s == 0.0 {
        return (x0, [0.0; 3], 0);
    }

    // Pass 2 (only for spins actually inside a lumen!): walk winning tube to get `s0`, `(u1, u2)`,
    // and (if periodic) `total_len` in one single sweep.
    let pts = &tube.centerline_m;
    let d0 = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]];
    let l0 = norm3(d0);
    if l0 <= 1e-15 {
        return (x0, [0.0; 3], 0);
    }
    let t0_hat = [d0[0] / l0, d0[1] / l0, d0[2] / l0];
    let (n1_0, n2_0) = initial_normal(t0_hat);
    let mut t_prev = t0_hat;
    let (mut n1, mut n2) = (n1_0, n2_0);
    let mut s_acc = 0.0;
    let mut s0 = 0.0;
    let mut u1 = 0.0;
    let mut u2 = 0.0;

    for seg_i in 0..(pts.len() - 1) {
        let p0 = pts[seg_i];
        let p1 = pts[seg_i + 1];
        let seg = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let seg_len = norm3(seg);
        if seg_len <= 1e-15 {
            continue;
        }
        let t_hat = [seg[0] / seg_len, seg[1] / seg_len, seg[2] / seg_len];
        if seg_i > 0 && (seg_i <= best_seg) {
            (n1, n2) = transport_frame(t_prev, n1, t_hat);
        }
        if seg_i == best_seg {
            let proj = best_u * seg_len;
            s0 = s_acc + proj;
            let off = [
                x0[0] - (p0[0] + proj * t_hat[0]),
                x0[1] - (p0[1] + proj * t_hat[1]),
                x0[2] - (p0[2] + proj * t_hat[2]),
            ];
            u1 = dot3(off, n1);
            u2 = dot3(off, n2);
            if !tube.periodic {
                // Non-periodic tubes don't even need `total_len`!
                break;
            }
        }
        s_acc += seg_len;
        t_prev = t_hat;
    }
    let total_len = s_acc;

    let v_r = tube.v_max_m_s * fac;
    let ds = v_r * pulsatile_integral(tube.pulsatile_amp, tube.freq_hz, tube.phase_rad, t);
    let v_inst = v_r * pulsatile_scale(tube.pulsatile_amp, tube.freq_hz, tube.phase_rad, t);

    let s_raw = s0 + ds;
    let (s_target, wrap) = if tube.periodic && total_len > 1e-15 {
        let w = (s_raw / total_len).floor() as i64;
        (s_raw - w as f64 * total_len, w)
    } else {
        (s_raw, 0)
    };

    // Walk centerline to `s_target` (linearly extrapolating past inlet/outlet if non-periodic).
    if s_target < 0.0 {
        let pos = [
            pts[0][0] + s_target * t0_hat[0] + u1 * n1_0[0] + u2 * n2_0[0],
            pts[0][1] + s_target * t0_hat[1] + u1 * n1_0[1] + u2 * n2_0[1],
            pts[0][2] + s_target * t0_hat[2] + u1 * n1_0[2] + u2 * n2_0[2],
        ];
        return (pos, [v_inst * t0_hat[0], v_inst * t0_hat[1], v_inst * t0_hat[2]], wrap);
    }
    t_prev = t0_hat;
    n1 = n1_0;
    n2 = n2_0;
    let mut s_walk = 0.0;
    for seg_i in 0..(pts.len() - 1) {
        let p0 = pts[seg_i];
        let p1 = pts[seg_i + 1];
        let seg = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let seg_len = norm3(seg);
        if seg_len <= 1e-15 {
            continue;
        }
        let t_hat = [seg[0] / seg_len, seg[1] / seg_len, seg[2] / seg_len];
        if seg_i > 0 {
            (n1, n2) = transport_frame(t_prev, n1, t_hat);
        }
        let is_last = seg_i + 2 == pts.len();
        if s_target <= s_walk + seg_len || is_last {
            let local = s_target - s_walk;
            let pos = [
                p0[0] + local * t_hat[0] + u1 * n1[0] + u2 * n2[0],
                p0[1] + local * t_hat[1] + u1 * n1[1] + u2 * n2[1],
                p0[2] + local * t_hat[2] + u1 * n1[2] + u2 * n2[2],
            ];
            return (pos, [v_inst * t_hat[0], v_inst * t_hat[1], v_inst * t_hat[2]], wrap);
        }
        s_walk += seg_len;
        t_prev = t_hat;
    }
    (x0, [0.0; 3], wrap)
}

pub(super) fn flow_paths_jacobian(tubes: &[FlowTube], x0: Vec3, t: f64) -> [[f64; 3]; 3] {
    let mut jac = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if t.abs() <= 1e-15 {
        return jac;
    }
    let min_r = tubes.iter().map(|tb| tb.radius_m).fold(f64::INFINITY, f64::min);
    let eps = (0.01 * min_r).clamp(1e-7, 1e-4);
    let (p0, _, wrap) = flow_paths_position_vel_wrap(tubes, x0, t);
    for j in 0..3 {
        let mut xp = x0;
        let mut xm = x0;
        xp[j] += eps;
        xm[j] -= eps;
        let (pp, _, wp) = flow_paths_position_vel_wrap(tubes, xp, t);
        let (pm, _, wm) = flow_paths_position_vel_wrap(tubes, xm, t);
        // A neighbour that went round the vessel once more or less lies at the other end; the
        // difference then runs to the spin itself.
        let (hi, lo, width) = match (wp == wrap, wm == wrap) {
            (true, true) => (pp, pm, 2.0 * eps),
            (true, false) => (pp, p0, eps),
            (false, true) => (p0, pm, eps),
            (false, false) => continue,
        };
        for i in 0..3 {
            jac[i][j] = (hi[i] - lo[i]) / width;
        }
    }
    jac
}
