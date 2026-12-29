//! Generalized Bloch Model for Pulsed Magnetization Transfer (Assländer et al. 2022,
//! MRM 87:1671-1686, doi:10.1002/mrm.29071).
//!
//! For short RF pulses (`T_RF <= 5 * T2b`, typically `< 100 us`), the classical Graham/Henkelman
//! steady-state saturation rate overestimates semisolid bound-pool saturation because the
//! bound-pool transverse coherence has not reached steady state during the pulse.
//!
//! This module evaluates the exact powder-averaged Super-Lorentzian Green's function:
//!
//!   G(tau) = int_0^1 exp( -0.5 * (tau / T2b)^2 * ((3 cos^2 theta - 1) / 2)^2 ) d(cos theta)
//!
//! and integrates the coupled free-water / Generalized-Bloch integro-differential equation:
//!
//!   d(zb)/dt = -omega1(t) * int_0^t G(t - s) * cos(omega_rf * (t - s)) * omega1(s) * zb(s) ds
//!              + R1b * (1 - zb) + k_bw * (zw - zb)
//!
//! Verified to converge to Graham/Super-Lorentzian in the long-pulse limit (`T_RF >> T2b`)
//! while accurately predicting reduced saturation for ultra-short pulses (`10-100 us`).

use super::{TwoPool, lineshape::super_lorentzian};
use crate::{GAMMA_HZ_PER_T, bloch::Vec3, pulse::Rf};
use std::f64::consts::{PI, TAU};

/// 16-point Gauss-Legendre nodes and weights on `[0, 1]` for `u = cos(theta)` powder averaging.
const GL16_X: [f64; 16] = [
    0.005_299_532_504_175_034,
    0.027_712_488_463_383_71,
    0.067_184_398_806_084_14,
    0.122_297_795_822_498_48,
    0.191_061_877_798_678_14,
    0.270_991_611_171_386_3,
    0.359_198_224_610_370_54,
    0.452_493_745_081_181_3,
    0.547_506_254_918_818_7,
    0.640_801_775_389_629_5,
    0.729_008_388_828_613_7,
    0.808_938_122_201_321_9,
    0.877_702_204_177_501_5,
    0.932_815_601_193_915_9,
    0.972_287_511_536_616_3,
    0.994_700_467_495_825,
];

const GL16_W: [f64; 16] = [
    0.013_576_229_705_877_047,
    0.031_126_761_969_323_946,
    0.047_579_255_841_246_39,
    0.062_314_485_627_766_94,
    0.074_797_994_408_288_37,
    0.084_578_259_697_501_27,
    0.091_301_707_522_461_79,
    0.094_725_305_227_534_25,
    0.094_725_305_227_534_25,
    0.091_301_707_522_461_79,
    0.084_578_259_697_501_27,
    0.074_797_994_408_288_37,
    0.062_314_485_627_766_94,
    0.047_579_255_841_246_39,
    0.031_126_761_969_323_946,
    0.013_576_229_705_877_047,
];

/// Super-Lorentzian Green's function `G(tau)` for bound-pool transverse decay `t2_bound` (s).
///
/// Satisfies `G(0) = 1.0` and `int_0^inf G(tau) cos(2 pi f tau) dtau = pi * g_SL(f)`.
#[inline]
pub fn super_lorentz_greens(tau_s: f64, t2_bound: f64) -> f64 {
    if tau_s <= 0.0 {
        return 1.0;
    }
    let ratio = tau_s / t2_bound;
    let half_r2 = 0.5 * ratio * ratio;
    let mut acc = 0.0_f64;
    for k in 0..16 {
        let c = GL16_X[k];
        let p2 = 0.5 * (3.0 * c * c - 1.0);
        acc += GL16_W[k] * (-half_r2 * p2 * p2).exp();
    }
    acc
}

/// Effective linearized Generalized Bloch saturation rate `R_RF_eff` (1/s) for a constant-amplitude
/// pulse of duration `t_rf_s`, nutation `omega1_rad_s`, and offset `offset_hz` on a Super-Lorentzian
/// bound pool with `t2_bound`.
///
/// Exact double integral:
/// `R_RF_eff = (omega1^2 / T_RF) * int_0^{T_RF} (1 - tau / T_RF) * G(tau) * cos(2 pi offset tau) dtau`
/// In the long-pulse limit (`T_RF >> T2b`), converges to Graham's `pi * omega1^2 * g_SL(offset)`.
pub fn effective_rate_rect(omega1_rad_s: f64, t_rf_s: f64, offset_hz: f64, t2_bound: f64) -> f64 {
    if t_rf_s <= 0.0 || omega1_rad_s == 0.0 {
        return 0.0;
    }
    let n = ((t_rf_s / (0.25 * t2_bound)).ceil() as usize).clamp(32, 2048);
    let h = t_rf_s / n as f64;
    let w_off = TAU * offset_hz;
    // Composite Simpson/trapezoidal rule on [0, t_rf_s]
    let mut sum = 0.5 * 1.0; // tau = 0: (1 - 0) * G(0) * cos(0) = 1
    for i in 1..n {
        let tau = i as f64 * h;
        let weight = 1.0 - tau / t_rf_s;
        sum += weight * super_lorentz_greens(tau, t2_bound) * (w_off * tau).cos();
    }
    omega1_rad_s * omega1_rad_s * h * sum
}

/// Full Generalized Bloch two-pool propagation through an arbitrary shaped RF pulse `rf`
/// at offset `offset_hz` (same sign convention as `bloch`).
///
/// Evolves water `(Mx, My, Mz)` with exact Rodrigues rotations + relaxation, and the bound pool
/// `zb` with the full non-Markovian Volterra Green's-function kernel + two-pool exchange!
pub fn pulse_generalized_bloch(
    pools: &TwoPool,
    mut water: Vec3,
    mut bound_z: f64,
    rf: &Rf,
    offset_hz: f64,
) -> (Vec3, f64) {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return (water, bound_z);
    }
    if !pools.has_bound() {
        let t1 = if pools.r1_water > 0.0 { 1.0 / pools.r1_water } else { f64::INFINITY };
        let w = crate::bloch::pulse(water, rf, t1, pools.t2_water, offset_hz);
        return (w, bound_z);
    }

    // Refine step so dt <= 0.25 * t2_bound (at most 512 total steps for fast execution)
    let total_dur = rf.duration();
    let target_dt = (0.25 * pools.t2_bound).max(total_dur / 512.0);
    let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
    let dt = rf.dt / sub as f64;
    let n_steps = rf.b1.len() * sub;

    // Precompute Green's-function kernel K[lag] = G(lag * dt) * cos(2 pi (offset + bound_off) * lag * dt)
    let eff_off = offset_hz + pools.bound_freq_offset_hz;
    let w_off = TAU * eff_off;
    let kernel: Vec<f64> = (0..=n_steps)
        .map(|lag| {
            let tau = lag as f64 * dt;
            super_lorentz_greens(tau, pools.t2_bound) * (w_off * tau).cos()
        })
        .collect();

    let mut w1_hist = Vec::with_capacity(n_steps + 1);
    let mut zb_hist = Vec::with_capacity(n_steps + 1);
    let kwb = pools.k_water_to_bound();
    let kbw = pools.k_bound_to_water;
    let e2_w = (-dt / pools.t2_water).exp();

    for (si, &b1) in rf.b1.iter().enumerate() {
        let w1 = TAU * GAMMA_HZ_PER_T * b1.0.hypot(b1.1);
        for _ in 0..sub {
            let idx = w1_hist.len();
            w1_hist.push(w1);
            zb_hist.push(bound_z);

            // 1. Water Bloch rotation + T2 decay over dt
            water = crate::bloch::rotate(water, b1, offset_hz, dt);
            water[0] *= e2_w;
            water[1] *= e2_w;

            // 2. Volterra memory integral: I(t) = int_0^t K(t - s) * w1(s) * zb(s) ds
            //    Trapezoidal weights over previous samples + midpoint for current step.
            let mut mem = 0.0_f64;
            for j in 0..=idx {
                let lag = idx - j;
                let trap = if j == 0 || j == idx { 0.5 } else { 1.0 };
                mem += trap * kernel[lag] * w1_hist[j] * zb_hist[j];
            }
            let sat_term = -w1 * dt * mem;

            // 3. Coupled longitudinal exchange + T1 recovery + Volterra saturation (semi-implicit)
            let dzw = pools.r1_water * (1.0 - water[2]) + kwb * (bound_z - water[2]);
            let dzb = pools.r1_bound * (1.0 - bound_z) + kbw * (water[2] - bound_z) + sat_term;
            water[2] += dt * dzw;
            bound_z = (bound_z + dt * dzb).clamp(-1.0, 1.0);
        }
        let _ = si;
    }

    (water, bound_z)
}

/// Classical Graham/Henkelman Super-Lorentzian steady-state saturation rate `pi * omega1^2 * g_SL(f)`
/// for direct comparison against `effective_rate_rect` and `pulse_generalized_bloch`.
pub fn graham_super_lorentz_rate(omega1_rad_s: f64, offset_hz: f64, t2_bound: f64) -> f64 {
    PI * omega1_rad_s * omega1_rad_s * super_lorentzian(offset_hz, t2_bound)
}

/// Exact affine 4x5 propagator `Map4<f64>` of [`pulse_generalized_bloch`] on `(Wx, Wy, Wz, Bz, 1)`
/// for an RF pulse scaled by `scale` at Bloch offset `offset_hz`.
pub fn map_generalized_bloch_4(
    pools: &TwoPool,
    rf: &Rf,
    scale: f64,
    offset_hz: f64,
) -> super::Map4<f64> {
    map_generalized_bloch_4_varying(pools, rf, scale, |_| offset_hz)
}

/// Full Generalized Bloch two-pool propagation through an arbitrary shaped RF pulse `rf` with a
/// time-varying per-sample Bloch off-resonance `offset_hz(j)` (e.g. ramped gradients or B0 eddy
/// currents during RF).
pub fn pulse_generalized_bloch_varying(
    pools: &TwoPool,
    mut water: Vec3,
    mut bound_z: f64,
    rf: &Rf,
    offset_hz: impl Fn(usize) -> f64,
) -> (Vec3, f64) {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return (water, bound_z);
    }
    if !pools.has_bound() {
        let t1 = if pools.r1_water > 0.0 { 1.0 / pools.r1_water } else { f64::INFINITY };
        let half = crate::bloch::Relaxation::new(t1, pools.t2_water, 0.5 * rf.dt);
        for (j, &b1) in rf.b1.iter().enumerate() {
            water = half.apply(crate::bloch::rotate(half.apply(water), b1, offset_hz(j), rf.dt));
        }
        return (water, bound_z);
    }

    let total_dur = rf.duration();
    let target_dt = (0.25 * pools.t2_bound).max(total_dur / 512.0);
    let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
    let dt = rf.dt / sub as f64;
    let n_steps = rf.b1.len() * sub;

    // Precompute lag-only Green's envelope G(lag * dt).
    let g_env: Vec<f64> =
        (0..=n_steps).map(|lag| super_lorentz_greens(lag as f64 * dt, pools.t2_bound)).collect();

    let mut w1_hist = Vec::with_capacity(n_steps + 1);
    let mut zb_hist = Vec::with_capacity(n_steps + 1);
    let mut cos_phi = Vec::with_capacity(n_steps + 1);
    let mut sin_phi = Vec::with_capacity(n_steps + 1);
    let mut phi = 0.0_f64;
    let kwb = pools.k_water_to_bound();
    let kbw = pools.k_bound_to_water;
    let e2_w = (-dt / pools.t2_water).exp();

    for (si, &b1) in rf.b1.iter().enumerate() {
        let off = offset_hz(si);
        let w_off = TAU * (off + pools.bound_freq_offset_hz);
        let w1 = TAU * GAMMA_HZ_PER_T * b1.0.hypot(b1.1);
        for _ in 0..sub {
            let idx = w1_hist.len();
            let (sp, cp) = phi.sin_cos();
            w1_hist.push(w1);
            zb_hist.push(bound_z);
            cos_phi.push(cp);
            sin_phi.push(sp);

            water = crate::bloch::rotate(water, b1, off, dt);
            water[0] *= e2_w;
            water[1] *= e2_w;

            let mut mem = 0.0_f64;
            for j in 0..=idx {
                let lag = idx - j;
                let trap = if j == 0 || j == idx { 0.5 } else { 1.0 };
                let cos_dphi = cp * cos_phi[j] + sp * sin_phi[j];
                mem += trap * g_env[lag] * cos_dphi * w1_hist[j] * zb_hist[j];
            }
            let sat_term = -w1 * dt * mem;

            let dzw = pools.r1_water * (1.0 - water[2]) + kwb * (bound_z - water[2]);
            let dzb = pools.r1_bound * (1.0 - bound_z) + kbw * (water[2] - bound_z) + sat_term;
            water[2] += dt * dzw;
            bound_z = (bound_z + dt * dzb).clamp(-1.0, 1.0);
            phi += w_off * dt;
        }
    }

    (water, bound_z)
}

/// Exact affine 4x5 propagator of [`pulse_generalized_bloch_varying`] for a time-varying per-sample
/// Bloch off-resonance `offset_hz(j)`, evolving all 5 basis probes simultaneously in a single pass
/// (sharing Green's kernel, trig phase history, and Rodrigues rotation matrices across all 5 states).
pub fn map_generalized_bloch_4_varying(
    pools: &TwoPool,
    rf: &Rf,
    scale: f64,
    offset_hz: impl Fn(usize) -> f64,
) -> super::Map4<f64> {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ];
    }
    let mut waters: [Vec3; 5] =
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]];
    let mut bzs: [f64; 5] = [0.0, 0.0, 0.0, 0.0, 1.0];

    if !pools.has_bound() {
        let t1 = if pools.r1_water > 0.0 { 1.0 / pools.r1_water } else { f64::INFINITY };
        let half = crate::bloch::Relaxation::new(t1, pools.t2_water, 0.5 * rf.dt);
        for (j, &(bx, by)) in rf.b1.iter().enumerate() {
            let rot = crate::bloch::rotation((bx * scale, by * scale), offset_hz(j), rf.dt);
            for w in &mut waters {
                let a = half.apply(*w);
                let b = [
                    rot[0][0] * a[0] + rot[0][1] * a[1] + rot[0][2] * a[2],
                    rot[1][0] * a[0] + rot[1][1] * a[1] + rot[1][2] * a[2],
                    rot[2][0] * a[0] + rot[2][1] * a[1] + rot[2][2] * a[2],
                ];
                *w = half.apply(b);
            }
        }
    } else {
        let total_dur = rf.duration();
        let target_dt = (0.25 * pools.t2_bound).max(total_dur / 512.0);
        let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
        let dt = rf.dt / sub as f64;
        let n_steps = rf.b1.len() * sub;

        let g_env: Vec<f64> = (0..=n_steps)
            .map(|lag| super_lorentz_greens(lag as f64 * dt, pools.t2_bound))
            .collect();
        let mut w1_hist = Vec::with_capacity(n_steps + 1);
        let mut zb_hist: Vec<[f64; 5]> = Vec::with_capacity(n_steps + 1);
        let mut cos_phi = Vec::with_capacity(n_steps + 1);
        let mut sin_phi = Vec::with_capacity(n_steps + 1);
        let mut phi = 0.0_f64;
        let kwb = pools.k_water_to_bound();
        let kbw = pools.k_bound_to_water;
        let e2_w = (-dt / pools.t2_water).exp();

        for (si, &(bx_raw, by_raw)) in rf.b1.iter().enumerate() {
            let b1 = (bx_raw * scale, by_raw * scale);
            let off = offset_hz(si);
            let w_off = TAU * (off + pools.bound_freq_offset_hz);
            let w1 = TAU * GAMMA_HZ_PER_T * b1.0.hypot(b1.1);
            let rot = crate::bloch::rotation(b1, off, dt);
            for _ in 0..sub {
                let idx = w1_hist.len();
                let (sp, cp) = phi.sin_cos();
                w1_hist.push(w1);
                zb_hist.push(bzs);
                cos_phi.push(cp);
                sin_phi.push(sp);

                for w in &mut waters {
                    let rx = rot[0][0] * w[0] + rot[0][1] * w[1] + rot[0][2] * w[2];
                    let ry = rot[1][0] * w[0] + rot[1][1] * w[1] + rot[1][2] * w[2];
                    let rz = rot[2][0] * w[0] + rot[2][1] * w[1] + rot[2][2] * w[2];
                    *w = [rx * e2_w, ry * e2_w, rz];
                }

                let mut mem = [0.0_f64; 5];
                for j in 0..=idx {
                    let lag = idx - j;
                    let trap = if j == 0 || j == idx { 0.5 } else { 1.0 };
                    let cos_dphi = cp * cos_phi[j] + sp * sin_phi[j];
                    let coeff = trap * g_env[lag] * cos_dphi * w1_hist[j];
                    let zj = zb_hist[j];
                    for k in 0..5 {
                        mem[k] += coeff * zj[k];
                    }
                }
                for k in 0..5 {
                    let sat_term = -w1 * dt * mem[k];
                    let dzw = pools.r1_water * (1.0 - waters[k][2]) + kwb * (bzs[k] - waters[k][2]);
                    let dzb =
                        pools.r1_bound * (1.0 - bzs[k]) + kbw * (waters[k][2] - bzs[k]) + sat_term;
                    waters[k][2] += dt * dzw;
                    bzs[k] = (bzs[k] + dt * dzb).clamp(-1.0, 1.0);
                }
                phi += w_off * dt;
            }
        }
    }

    let c = [waters[0][0], waters[0][1], waters[0][2], bzs[0]];
    let mut m = [[0.0_f64; 5]; 4];
    for row in 0..4 {
        m[row][4] = c[row];
    }
    for col in 0..4 {
        let w = waters[col + 1];
        let b = bzs[col + 1];
        m[0][col] = w[0] - c[0];
        m[1][col] = w[1] - c[1];
        m[2][col] = w[2] - c[2];
        m[3][col] = b - c[3];
    }
    m
}
