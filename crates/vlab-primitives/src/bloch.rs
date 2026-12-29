//! Bloch equations for one pool of water.
//!
//! Convention: dM/dt = gamma M x B, so a spin with offset f gets a transverse phase of
//! -2 pi f t. The equilibrium magnetisation is 1.
//!
//! A pulse keeps the complex plane of its file, where Pulseq writes a frequency offset `f` as
//! `exp(+2 pi i f t)`. A spin follows such a pulse when its phase runs the same way, which here
//! is an offset of `-f`. So a spin whose Larmor frequency lies `f` above the centre frequency has
//! the offset `-f` in this module and in `mt`. `signal` and the command line take the frequency
//! itself and turn the sign, see `signal::Settings::b0`.

use crate::{GAMMA_HZ_PER_T, lanes::Num, pulse::Rf};
use std::f64::consts::PI;

pub type Vec3 = [f64; 3];

pub const EQUILIBRIUM: Vec3 = [0.0, 0.0, 1.0];

/// Taylor coefficients of sin(a) / a (`first` 1) or (1 - cos(a)) / a^2 (`first` 2) in a^2, highest
/// power first.
const fn series<const N: usize>(first: usize) -> [f64; N] {
    let mut out = [0.0; N];
    let mut term = 1.0 / first as f64;
    let mut k = 0;
    while k < N {
        out[N - 1 - k] = term;
        let n = (2 * k + first) as f64;
        term /= -(n + 1.0) * (n + 2.0);
        k += 1;
    }
    out
}

/// Largest squared angle for the short and for the long series; what they leave out is below 1e-16.
const SMALL: f64 = 0.25;
const MEDIUM: f64 = 4.0;

#[inline(always)]
fn sine_parts<T: Num, const N: usize>(q: T, sin: &[f64; N], cos: &[f64; N]) -> (T, T) {
    let (mut a, mut b) = (T::splat(sin[0]), T::splat(cos[0]));
    for k in 1..N {
        a = a.mul_add(q, T::splat(sin[k]));
        b = b.mul_add(q, T::splat(cos[k]));
    }
    (a, b)
}

/// Matrix of the rotation during `dt` around the effective field (bx, by in tesla; offset in Hz).
///
/// With `w` the axis times the angle, it is `cos + a [w]x + b w w'`, where a = sin(|w|) / |w| and
/// b = (1 - cos(|w|)) / |w|^2 are smooth functions of |w|^2. A step of a pulse turns little, so a few
/// terms of their series give them to rounding, without a root, a division or a sine.
#[inline(always)]
pub fn rotation<T: Num>(b1: (f64, f64), offset: T, dt: f64) -> [[T; 3]; 3] {
    let turn = -2.0 * PI * dt;
    let (x, y) = (b1.0 * GAMMA_HZ_PER_T * turn, b1.1 * GAMMA_HZ_PER_T * turn);
    rotation_vector(T::splat(x), T::splat(y), offset * T::splat(turn), T::splat(x * x + y * y))
}

/// Rodrigues rotation with a differentiable transverse field.
#[inline(always)]
pub(crate) fn rotation_vector<T: Num>(x: T, y: T, z: T, across: T) -> [[T; 3]; 3] {
    const SHORT: ([f64; 7], [f64; 7]) = (series(1), series(2));
    const LONG: ([f64; 13], [f64; 13]) = (series(1), series(2));
    let q = z.mul_add(z, across);
    let most = q.largest();
    let (a, b) = if most <= SMALL {
        sine_parts(q, &SHORT.0, &SHORT.1)
    } else if most <= MEDIUM {
        sine_parts(q, &LONG.0, &LONG.1)
    } else {
        // A lane without any field would divide by zero; this much changes nothing in the others.
        let q = q + T::splat(1e-30);
        let norm = q.sqrt();
        let (s, c) = (norm * T::splat(0.5 / PI)).sin_cos_turns();
        (s / norm, (T::splat(1.0) - c) / q)
    };
    let one = T::splat(1.0);
    let (bx, by, bz) = (b * x, b * y, b * z);
    let (ax, ay, az) = (a * x, a * y, a * z);
    let (xy, xz, yz) = (bx * y, bx * z, by * z);
    // cos + b x^2 = 1 - b (y^2 + z^2), and so on.
    let (xx, yy, zz) = (bx * x, by * y, bz * z);
    [
        [one - (yy + zz), xy - az, xz + ay],
        [xy + az, one - (xx + zz), yz - ax],
        [xz - ay, yz + ax, one - (xx + yy)],
    ]
}

/// Whether relaxation keeps every magnetisation of at most its equilibrium size within that size.
///
/// `stored` is the rate in 1/s at which only the longitudinal part leaves for another pool, such
/// as bound protons. What comes back is at most the equilibrium, while the transverse part does not
/// take part. On the unit sphere |M| then changes by at most
/// `(1 - z) * ((r1 + stored) * z - r2 * (1 + z))`, which is never positive if `2 r2 >= r1 + stored`.
/// Without exchange this is `T2 <= 2 T1`. Exchange of the whole vector between water pools is an
/// average and needs no extra room.
pub fn stays_in_sphere(r1: f64, r2: f64, stored: f64) -> bool {
    2.0 * r2 >= (r1 + stored) * (1.0 - 1e-9)
}

/// Rotates `m` during `dt` around the effective field.
#[inline]
pub fn rotate(m: Vec3, b1: (f64, f64), offset: f64, dt: f64) -> Vec3 {
    rotation(b1, offset, dt).map(|r| r[0] * m[0] + r[1] * m[1] + r[2] * m[2])
}

#[derive(Clone, Copy, Debug)]
pub struct Relaxation {
    e1: f64,
    e2: f64,
}

impl Relaxation {
    pub fn new(t1: f64, t2: f64, dt: f64) -> Self {
        Relaxation { e1: (-dt / t1).exp(), e2: (-dt / t2).exp() }
    }

    #[inline]
    pub fn apply(&self, m: Vec3) -> Vec3 {
        [m[0] * self.e2, m[1] * self.e2, 1.0 + (m[2] - 1.0) * self.e1]
    }
}

/// Free precession with relaxation; exact for any duration.
pub fn free(m: Vec3, t1: f64, t2: f64, offset: f64, t: f64) -> Vec3 {
    let (s, c) = (-2.0 * PI * offset * t).sin_cos();
    Relaxation::new(t1, t2, t).apply([m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]])
}

/// Applies a pulse. `t1` and `t2` may be infinite. Relaxation is split symmetrically
/// around each rotation, so the error falls with the square of the step.
pub fn pulse(mut m: Vec3, rf: &Rf, t1: f64, t2: f64, offset: f64) -> Vec3 {
    const MAX_STEP: f64 = 10e-6;
    let parts = (rf.dt / MAX_STEP).ceil().max(1.0);
    let dt = rf.dt / parts;
    let half = Relaxation::new(t1, t2, dt / 2.0);
    for &b1 in &rf.b1 {
        for _ in 0..parts as usize {
            m = half.apply(rotate(half.apply(m), b1, offset, dt));
        }
    }
    m
}

/// Exact laboratory-frame Bloch integrator without the Rotating-Wave Approximation (RWA),
/// designed for ultra-low-field MRI (`B0 <= 0.1 T`, e.g. 50 mT or earth's field).
///
/// Integrates:
///   `dM/dt = gamma * M x (B0 z_hat + 2 * (Bx(t) cos(w_rf t) - By(t) sin(w_rf t)) x_hat)`
/// plus symmetric Strang-split `T1`/`T2` relaxation, where the factor `2` corresponds to a
/// linearly polarized coil whose co-rotating component has amplitude `B1(t)` and counter-rotating
/// component produces the exact Bloch-Siegert resonance shift `dw_BS = (gamma B1)^2 / (4 w_0)`.
///
/// Returns the final magnetization demodulated back into the rotating frame at `rf_freq_hz`.
pub fn simulate_lab_frame(
    mut m: Vec3,
    b0_t: f64,
    rf_freq_hz: f64,
    rf: &Rf,
    t1: f64,
    t2: f64,
    steps_per_larmor_cycle: usize,
) -> Vec3 {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return m;
    }
    let f0_hz = GAMMA_HZ_PER_T * b0_t;
    let fastest_hz = f0_hz.abs().max(rf_freq_hz.abs()).max(1.0);
    let spc = steps_per_larmor_cycle.max(16) as f64;
    let target_dt = 1.0 / (fastest_hz * spc);
    let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
    let dt = rf.dt / sub as f64;
    let half = Relaxation::new(t1, t2, 0.5 * dt);
    let w_rf = 2.0 * PI * rf_freq_hz;
    let mut t = 0.0_f64;

    for &(bx, by) in &rf.b1 {
        for _ in 0..sub {
            let t_mid = t + 0.5 * dt;
            let (s, c) = (w_rf * t_mid).sin_cos();
            // Linearly polarized lab-frame coil along x: B_x_lab(t) = 2*(bx cos(w_rf t) + by sin(w_rf t))
            // so the co-rotating component matches rotating-frame (bx, by) in vlab's sign convention.
            let bx_lab = 2.0 * (bx * c + by * s);
            m = half.apply(rotate(half.apply(m), (bx_lab, 0.0), f0_hz, dt));
            t += dt;
        }
    }

    // Demodulate from laboratory frame back into the rotating frame at `rf_freq_hz`
    // (removing `-2 pi rf_freq_hz * t` free precession): rotate by `+2 pi rf_freq_hz * t`.
    let (s, c) = (w_rf * t).sin_cos();
    [m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]]
}

/// Laboratory-frame Bloch propagation with a per-sample off-resonance `offset_hz(j)` (e.g. from a
/// time-varying slice/spoiler gradient or B0 eddy current during the RF pulse).
#[allow(clippy::too_many_arguments)]
pub fn simulate_lab_frame_varying(
    mut m: Vec3,
    b0_t: f64,
    rf_freq_hz: f64,
    rf: &Rf,
    offset_hz: impl Fn(usize) -> f64,
    t1: f64,
    t2: f64,
    steps_per_larmor_cycle: usize,
) -> Vec3 {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return m;
    }
    let f0_base_hz = GAMMA_HZ_PER_T * b0_t;
    let mut max_off = 0.0_f64;
    for j in 0..rf.b1.len() {
        max_off = max_off.max(offset_hz(j).abs());
    }
    let fastest_hz = (f0_base_hz.abs() + max_off).max(rf_freq_hz.abs()).max(1.0);
    let spc = steps_per_larmor_cycle.max(16) as f64;
    let target_dt = 1.0 / (fastest_hz * spc);
    let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
    let dt = rf.dt / sub as f64;
    let half = Relaxation::new(t1, t2, 0.5 * dt);
    let w_rf = 2.0 * PI * rf_freq_hz;
    let mut t = 0.0_f64;

    for (j, &(bx, by)) in rf.b1.iter().enumerate() {
        let f0_hz = f0_base_hz + offset_hz(j);
        for _ in 0..sub {
            let t_mid = t + 0.5 * dt;
            let (s, c) = (w_rf * t_mid).sin_cos();
            let bx_lab = 2.0 * (bx * c + by * s);
            m = half.apply(rotate(half.apply(m), (bx_lab, 0.0), f0_hz, dt));
            t += dt;
        }
    }

    let (s, c) = (w_rf * t).sin_cos();
    [m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]]
}

/// Exact affine 3x4 propagator of [`simulate_lab_frame_varying`] for a time-varying per-sample
/// off-resonance `offset_hz(j)`, evolving all 4 affine columns in a single pass (4x fewer
/// `sin_cos` and Rodrigues calls, zero heap allocations).
#[allow(clippy::too_many_arguments)]
pub fn map_lab_frame_3_varying(
    b0_t: f64,
    rf: &Rf,
    scale: f64,
    offset_hz: impl Fn(usize) -> f64,
    t1: f64,
    t2: f64,
    steps_per_larmor_cycle: usize,
) -> [[f64; 4]; 3] {
    if rf.b1.is_empty() || rf.dt <= 0.0 {
        return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    }
    let rf_freq_hz = GAMMA_HZ_PER_T * b0_t;
    let mut max_off = 0.0_f64;
    for j in 0..rf.b1.len() {
        max_off = max_off.max(offset_hz(j).abs());
    }
    let fastest_hz = (rf_freq_hz.abs() + max_off).max(1.0);
    let spc = steps_per_larmor_cycle.max(16) as f64;
    let target_dt = 1.0 / (fastest_hz * spc);
    let sub = ((rf.dt / target_dt).ceil() as usize).max(1);
    let dt = rf.dt / sub as f64;
    let half = Relaxation::new(t1, t2, 0.5 * dt);
    let w_rf = 2.0 * PI * rf_freq_hz;
    let mut t = 0.0_f64;

    let mut cols: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut c_vec: Vec3 = [0.0, 0.0, 0.0];

    let apply_lin = |r: &[[f64; 3]; 3], v: Vec3| -> Vec3 {
        let a = [v[0] * half.e2, v[1] * half.e2, v[2] * half.e1];
        let b = [
            r[0][0] * a[0] + r[0][1] * a[1] + r[0][2] * a[2],
            r[1][0] * a[0] + r[1][1] * a[1] + r[1][2] * a[2],
            r[2][0] * a[0] + r[2][1] * a[1] + r[2][2] * a[2],
        ];
        [b[0] * half.e2, b[1] * half.e2, b[2] * half.e1]
    };

    for (j, &(bx_raw, by_raw)) in rf.b1.iter().enumerate() {
        let bx = bx_raw * scale;
        let by = by_raw * scale;
        let f0_hz = rf_freq_hz + offset_hz(j);
        for _ in 0..sub {
            let t_mid = t + 0.5 * dt;
            let (s, c) = (w_rf * t_mid).sin_cos();
            let bx_lab = 2.0 * (bx * c + by * s);
            let rot = rotation((bx_lab, 0.0), f0_hz, dt);
            let ca = half.apply(c_vec);
            let cb = [
                rot[0][0] * ca[0] + rot[0][1] * ca[1] + rot[0][2] * ca[2],
                rot[1][0] * ca[0] + rot[1][1] * ca[1] + rot[1][2] * ca[2],
                rot[2][0] * ca[0] + rot[2][1] * ca[1] + rot[2][2] * ca[2],
            ];
            c_vec = half.apply(cb);
            for col in &mut cols {
                *col = apply_lin(&rot, *col);
            }
            t += dt;
        }
    }

    let (s, c) = (w_rf * t).sin_cos();
    let demod = |v: Vec3| [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
    c_vec = demod(c_vec);
    for col in &mut cols {
        *col = demod(*col);
    }
    [
        [cols[0][0], cols[1][0], cols[2][0], c_vec[0]],
        [cols[0][1], cols[1][1], cols[2][1], c_vec[1]],
        [cols[0][2], cols[1][2], cols[2][2], c_vec[2]],
    ]
}

/// Exact affine 3x4 propagator `[[f64; 4]; 3]` of [`simulate_lab_frame`] on `(Mx, My, Mz, 1)`
/// at main field `b0_t` (tesla) and Bloch off-resonance `offset_hz` (`f_larmor = gamma * b0_t + offset_hz`,
/// carrier at `f0 = gamma * b0_t`), capturing counter-rotating Bloch-Siegert shifts without the RWA.
pub fn map_lab_frame_3(
    b0_t: f64,
    rf: &Rf,
    scale: f64,
    offset_hz: f64,
    t1: f64,
    t2: f64,
    steps_per_larmor_cycle: usize,
) -> [[f64; 4]; 3] {
    map_lab_frame_3_varying(b0_t, rf, scale, |_| offset_hz, t1, t2, steps_per_larmor_cycle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::{LANES, Lanes};

    /// The largest growth of |M| on the unit sphere, with all other pools at equilibrium.
    #[test]
    fn the_sphere_holds_exactly_when_the_transverse_part_fades_fast_enough() {
        for (r1, stored) in [(1.0, 0.0), (0.5, 4.0), (1e-3, 100.0)] {
            for (share, holds) in [(0.9, false), (0.999, false), (1.0, true), (3.0, true)] {
                let r2 = share * (r1 + stored) / 2.0;
                assert_eq!(stays_in_sphere(r1, r2, stored), holds);
                let growth =
                    |z: f64| -r2 * (1.0 - z * z) + z * (r1 * (1.0 - z) + stored * (1.0 - z));
                let most = (0..=100_000).map(|i| growth(i as f64 * 1e-5)).fold(f64::MIN, f64::max);
                assert_eq!(most <= 1e-15 * (r1 + stored), holds, "{r1} {stored} {share}: {most:e}");
            }
        }
    }

    /// All three branches against the textbook formula, alone and side by side.
    #[test]
    fn rotation_equals_the_formula_of_rodrigues() {
        let formula = |b1: (f64, f64), offset: f64, dt: f64| {
            let f = [b1.0 * GAMMA_HZ_PER_T, b1.1 * GAMMA_HZ_PER_T, offset];
            let norm = f.iter().map(|v| v * v).sum::<f64>().sqrt();
            let [x, y, z] = f.map(|v| v / norm);
            let (s, c) = (-2.0 * PI * norm * dt).sin_cos();
            let d = 1.0 - c;
            [
                [c + x * x * d, x * y * d - z * s, x * z * d + y * s],
                [y * x * d + z * s, c + y * y * d, y * z * d - x * s],
                [z * x * d - y * s, z * y * d + x * s, c + z * z * d],
            ]
        };
        let b1 = (7e-6, -11e-6);
        let mut worst = 0.0_f64;
        for dt in [2e-6, 1e-5, 3e-4, 5e-3] {
            let offset: [f64; LANES] = std::array::from_fn(|l| 90.0 * (l as f64 - 3.3).powi(3));
            for scale in [1.0, 40.0] {
                let offset = offset.map(|v| v * scale);
                let side = rotation(b1, Lanes(offset), dt);
                for l in 0..LANES {
                    let (alone, good) = (rotation(b1, offset[l], dt), formula(b1, offset[l], dt));
                    // The formula rounds its angle in radians, so its own error grows with it.
                    let room = 1.0 + 2.0 * PI * dt * (offset[l].abs() + 1e3);
                    for i in 0..3 {
                        for j in 0..3 {
                            worst = worst.max((alone[i][j] - good[i][j]).abs() / room);
                            worst = worst.max((side[i][j].0[l] - good[i][j]).abs() / room);
                        }
                    }
                }
            }
        }
        assert!(worst < 1e-15, "{worst}");
        assert_eq!(rotation((0.0, 0.0), 0.0, 1e-3), [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    }

    #[test]
    fn single_pass_lab_frame_and_gen_bloch_maps_match_direct_propagation() {
        let rf = Rf { dt: 2e-5, b1: vec![(12e-6, 3e-6); 8] };
        let off = |j: usize| -150.0 + 40.0 * j as f64;
        let b0_t = 0.05;
        let rf_freq = GAMMA_HZ_PER_T * b0_t;
        let m_in = [0.25, -0.4, 0.75];
        let map3 = map_lab_frame_3_varying(b0_t, &rf, 1.0, off, 0.8, 0.06, 24);
        let mapped = [
            map3[0][0] * m_in[0] + map3[0][1] * m_in[1] + map3[0][2] * m_in[2] + map3[0][3],
            map3[1][0] * m_in[0] + map3[1][1] * m_in[1] + map3[1][2] * m_in[2] + map3[1][3],
            map3[2][0] * m_in[0] + map3[2][1] * m_in[1] + map3[2][2] * m_in[2] + map3[2][3],
        ];
        let direct = simulate_lab_frame_varying(m_in, b0_t, rf_freq, &rf, off, 0.8, 0.06, 24);
        for a in 0..3 {
            assert!(
                (mapped[a] - direct[a]).abs() < 1e-13,
                "lab_frame map axis {a}: mapped={} direct={}",
                mapped[a],
                direct[a]
            );
        }

        let pools = crate::mt::TwoPool {
            r1_water: 1.0,
            t2_water: 0.07,
            bound_fraction: 0.12,
            k_bound_to_water: 25.0,
            r1_bound: 1.0,
            t2_bound: 12e-6,
            bound_freq_offset_hz: -120.0,
        };
        let bz_in = 0.65;
        let map4 = crate::mt::gen_bloch::map_generalized_bloch_4_varying(&pools, &rf, 1.0, off);
        let (dw, db) =
            crate::mt::gen_bloch::pulse_generalized_bloch_varying(&pools, m_in, bz_in, &rf, off);
        let st = [m_in[0], m_in[1], m_in[2], bz_in];
        let mut got = [0.0; 4];
        for r in 0..4 {
            got[r] = map4[r][4] + (0..4).map(|c| map4[r][c] * st[c]).sum::<f64>();
        }
        let want = [dw[0], dw[1], dw[2], db];
        for r in 0..4 {
            assert!(
                (got[r] - want[r]).abs() < 1e-12,
                "gen_bloch map row {r}: got={} want={}",
                got[r],
                want[r]
            );
        }
    }
}
