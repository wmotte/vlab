//! What a pulse does to the magnetisation of one spin.

use std::{borrow::Cow, f64::consts::TAU};
use vlab_hardware::{
    concomitant::Concomitant,
    motion::{DynamicB0Drift, MotionModel},
    nonlinear::NonlinearFields,
};
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::linalg::dot3;
use vlab_primitives::mt::{self, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;

use super::place::Around;
use crate::{ImagePhantom, engine::compile::CompiledPulse};

#[inline]
pub(super) fn apply_map(map: &mt::Map, s: mt::State) -> mt::State {
    let x = mt::pack(&s);
    let row = |r: usize| {
        map[r][6]
            + map[r][0] * x[0]
            + map[r][1] * x[1]
            + map[r][2] * x[2]
            + map[r][3] * x[3]
            + map[r][4] * x[4]
            + map[r][5] * x[5]
    };
    mt::State { water: [row(0), row(1), row(2)], bound: [row(3), row(4), row(5)] }
}

pub(super) struct PulseCtx<'a> {
    pub(super) scale: f64,
    pub(super) gamma_ratio: f64,
    /// When static: total B0 (scanner + object-fixed + static dipole).
    /// When moving: object-fixed B0 only (intrinsic + static non-rotating dipole); scanner `b0_hz`
    /// is evaluated Eulerian at `pos(t)` and rotating susceptibility via `rotating_dipole`.
    pub(super) base_b0_hz: f64,
    pub(super) pos_mapped: Vec3,
    pub(super) pos_raw: Vec3,
    /// Static nonlinear B0 at `pos_raw`; read only without motion.
    pub(super) static_nl_b0: f64,
    pub(super) t_pulse_global: f64,
    /// Start of the pulse within its repetition, the clock of the dynamic B0 waveforms.
    pub(super) t_pulse_cycle: f64,
    pub(super) concomitant: Option<Concomitant>,
    pub(super) nonlinear: Option<&'a NonlinearFields>,
    pub(super) motion: Option<&'a MotionModel>,
    pub(super) b0_drift: Option<&'a DynamicB0Drift>,
    pub(super) phantom: &'a ImagePhantom,
    pub(super) rotating_dipole: Option<&'a crate::dipole::RotatingDipoleBasis>,
    pub(super) rest_around: Around,
}

impl PulseCtx<'_> {
    /// Returns the constant frequency offset when no time-varying field, gradient, or motion
    /// changes the offset across RF samples, allowing hot loops to hoist `offset()` out.
    #[inline]
    pub(super) fn constant_offset(&self, pulse: &CompiledPulse) -> Option<f64> {
        if self.motion.is_none()
            && pulse.grad_hz_per_m.is_none()
            && pulse.b0_eddy_hz.is_none()
            && self.b0_drift.is_none()
            && self.nonlinear.is_none_or(|nl| nl.dynamic_b0.is_empty())
        {
            Some(self.offset(pulse, 0))
        } else {
            None
        }
    }

    /// Frequency in the frame of RF sample `j`, negated for `bloch` and `mt`.
    #[inline]
    pub(super) fn offset(&self, pulse: &CompiledPulse, j: usize) -> f64 {
        let into = (j as f64 + 0.5) * pulse.rf.dt;
        let mut f_pulseq = self.base_b0_hz;
        let t_mid = self.t_pulse_global + into;
        let (p_raw, p_map) = match self.motion {
            Some(mot) => {
                let read = pulse.grad_hz_per_m.is_some()
                    || !self.phantom.b0_hz.is_empty()
                    || self.nonlinear.is_some()
                    || self.b0_drift.is_some();
                let p = if read { mot.position(self.pos_raw, t_mid) } else { self.pos_raw };
                if !self.phantom.b0_hz.is_empty() {
                    f_pulseq += Around::new(self.phantom, p).scalar(&self.phantom.b0_hz);
                }
                if let Some(basis) = self.rotating_dipole {
                    let b_obj = mot.field_dir_in_object_frame(t_mid);
                    f_pulseq += basis.eval_corners(&self.rest_around.0, b_obj);
                }
                (p, self.nonlinear.map_or(p, |nl| nl.phi(p)))
            }
            None => (self.pos_raw, self.pos_mapped),
        };
        if let Some(g) = &pulse.grad_hz_per_m {
            f_pulseq += dot3(g[j], p_map) * self.gamma_ratio;
            if let Some(c) = self.concomitant {
                let g_t = g[j].map(|v| v / vlab_primitives::GAMMA_HZ_PER_T);
                f_pulseq +=
                    c.field_t(g_t, p_raw) * vlab_primitives::GAMMA_HZ_PER_T * self.gamma_ratio;
            }
        }
        if let Some(e) = &pulse.b0_eddy_hz {
            f_pulseq += e[j] * self.gamma_ratio;
        }
        if let Some(nl) = self.nonlinear {
            f_pulseq += if self.motion.is_some() { nl.static_b0(p_raw) } else { self.static_nl_b0 };
            if !nl.dynamic_b0.is_empty() {
                f_pulseq += nl.dynamic_b0_at(p_raw, self.t_pulse_cycle + into);
            }
        }
        if let Some(drift) = self.b0_drift {
            f_pulseq += drift.field_hz(p_raw, t_mid);
        }
        -f_pulseq + pulse.carrier_hz
    }

    /// Mean of `offset` over the samples, for models that take one field per pulse.
    pub(super) fn mean_offset(&self, pulse: &CompiledPulse, samples: usize) -> f64 {
        if samples <= 1 {
            return self.offset(pulse, 0);
        }
        (0..samples).map(|j| self.offset(pulse, j)).sum::<f64>() / samples as f64
    }
}

/// Apply a compiled RF pulse directly to a 1-pool water magnetization vector (zero allocations).
#[inline]
pub(super) fn apply_pulse_1pool(
    mut m: Vec3,
    t1: f64,
    t2: f64,
    pulse: &CompiledPulse,
    rf: &Rf,
    ctx: &PulseCtx<'_>,
) -> Vec3 {
    let dt = rf.dt;
    let carrier = pulse.carrier_hz;
    let const_off = ctx.constant_offset(pulse);
    if dt <= 10e-6 && dt <= 0.01 * t1 && dt <= 0.01 * t2 {
        let e1 = (-0.5 * dt / t1).exp();
        let e2 = (-0.5 * dt / t2).exp();
        let rec = 1.0 - e1;
        let scale = ctx.scale * ctx.gamma_ratio;
        for (j, &(bx, by)) in rf.b1.iter().enumerate() {
            m = [m[0] * e2, m[1] * e2, m[2] * e1 + rec];
            let b1 = (bx * scale, by * scale);
            let off = const_off.unwrap_or_else(|| ctx.offset(pulse, j));
            m = bloch::rotate(m, b1, off, dt);
            m = [m[0] * e2, m[1] * e2, m[2] * e1 + rec];
        }
    } else {
        // Relaxation during a long sample does not commute with the rotation.
        let pools = Tissue::water(1.0, t1, t2, t2).pools;
        let scale = ctx.scale * ctx.gamma_ratio;
        let map = pools.pulse_map(rf, scale, |j| const_off.unwrap_or_else(|| ctx.offset(pulse, j)));
        m = apply_map(&map, mt::State { water: m, bound: [0.0, 0.0, 1.0] }).water;
    }
    if carrier != 0.0 {
        let (s, c) = (TAU * carrier * rf.duration()).sin_cos();
        m = [m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]];
    }
    m
}

/// The affine map `[A | b]` of a whole pulse on one-pool magnetisation in a single pass.
pub(super) fn pulse_map_1pool(
    t1: f64,
    t2: f64,
    pulse: &CompiledPulse,
    rf: &Rf,
    ctx: &PulseCtx<'_>,
) -> [[f64; 4]; 3] {
    let dt = rf.dt;
    let carrier = pulse.carrier_hz;
    let scale = ctx.scale * ctx.gamma_ratio;
    let const_off = ctx.constant_offset(pulse);
    let mut map: [[f64; 4]; 3] = if dt <= 10e-6 && dt <= 0.01 * t1 && dt <= 0.01 * t2 {
        let e1 = (-0.5 * dt / t1).exp();
        let e2 = (-0.5 * dt / t2).exp();
        let rec = 1.0 - e1;
        let mut a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut b = [0.0; 3];
        for (j, &(bx, by)) in rf.b1.iter().enumerate() {
            let off = const_off.unwrap_or_else(|| ctx.offset(pulse, j));
            let r = bloch::rotation::<f64>((bx * scale, by * scale), off, dt);
            for col in 0..3 {
                let v0 = a[0][col] * e2;
                let v1 = a[1][col] * e2;
                let v2 = a[2][col] * e1;
                let w0 = r[0][0] * v0 + r[0][1] * v1 + r[0][2] * v2;
                let w1 = r[1][0] * v0 + r[1][1] * v1 + r[1][2] * v2;
                let w2 = r[2][0] * v0 + r[2][1] * v1 + r[2][2] * v2;
                a[0][col] = w0 * e2;
                a[1][col] = w1 * e2;
                a[2][col] = w2 * e1;
            }
            let b0 = b[0] * e2;
            let b1 = b[1] * e2;
            let b2 = b[2] * e1 + rec;
            let u0 = r[0][0] * b0 + r[0][1] * b1 + r[0][2] * b2;
            let u1 = r[1][0] * b0 + r[1][1] * b1 + r[1][2] * b2;
            let u2 = r[2][0] * b0 + r[2][1] * b1 + r[2][2] * b2;
            b = [u0 * e2, u1 * e2, u2 * e1 + rec];
        }
        [
            [a[0][0], a[0][1], a[0][2], b[0]],
            [a[1][0], a[1][1], a[1][2], b[1]],
            [a[2][0], a[2][1], a[2][2], b[2]],
        ]
    } else {
        // Relaxation during a long sample does not commute with the rotation.
        let pools = Tissue::water(1.0, t1, t2, t2).pools;
        let m6 = pools.pulse_map(rf, scale, |j| ctx.offset(pulse, j));
        [0, 1, 2].map(|r| [m6[r][0], m6[r][1], m6[r][2], m6[r][6]])
    };
    if carrier != 0.0 {
        let (s, c) = (TAU * carrier * rf.duration()).sin_cos();
        let (r0, r1) = (map[0], map[1]);
        for col in 0..4 {
            map[0][col] = r0[col] * c - r1[col] * s;
            map[1][col] = r0[col] * s + r1[col] * c;
        }
    }
    map
}

/// The affine map of a compiled RF pulse on a 2-pool MT state.
#[inline]
pub(super) fn pulse_map_2pool(
    pools: &TwoPool,
    sl: Option<&mt::PulseSteps>,
    pulse: &CompiledPulse,
    rf: &Rf,
    ctx: &PulseCtx<'_>,
) -> mt::Map {
    let scale = ctx.scale * ctx.gamma_ratio;
    let mut map = match sl {
        Some(steps) => steps.pulse_map6_super_lorentz(rf, scale, |j| ctx.offset(pulse, j)),
        None => pools.pulse_map(rf, scale, |j| ctx.offset(pulse, j)),
    };
    leave_carrier_frame(&mut map, pulse, rf);
    map
}

/// The map of a pulse on water and a bound pool that remembers its own nutation, which has no
/// transverse part between pulses.
pub(super) fn generalized_bloch_map(
    pools: &TwoPool,
    rf: &Rf,
    scale: f64,
    offset_hz: f64,
) -> mt::Map {
    with_bound_vector(&mt::gen_bloch::map_generalized_bloch_4(pools, rf, scale, offset_hz))
}

/// The same with an own offset for every sample of the pulse.
pub(super) fn generalized_bloch_map_varying(
    pools: &TwoPool,
    rf: &Rf,
    scale: f64,
    offset_hz: impl Fn(usize) -> f64,
) -> mt::Map {
    with_bound_vector(&mt::gen_bloch::map_generalized_bloch_4_varying(pools, rf, scale, offset_hz))
}

/// Water, the bound z-magnetisation and the constant, in the numbering of `mt::Map`.
fn with_bound_vector(small: &[[f64; 5]; 4]) -> mt::Map {
    let mut map = mt::IDENTITY;
    (map[3][3], map[4][4]) = (0.0, 0.0);
    for (from, to) in [(0, 0), (1, 1), (2, 2), (3, 5)] {
        map[to][..3].copy_from_slice(&small[from][..3]);
        map[to][5] = small[from][3];
        map[to][6] = small[from][4];
    }
    map
}

/// The waveform times a factor.
pub(super) fn scaled(rf: &Rf, factor: f64) -> Cow<'_, Rf> {
    if (factor - 1.0).abs() <= 1e-15 {
        return Cow::Borrowed(rf);
    }
    let b1 = rf.b1.iter().map(|&(bx, by)| (bx * factor, by * factor)).collect();
    Cow::Owned(Rf { dt: rf.dt, b1 })
}

/// Turn the outcome of a pulse from the frame of its carrier into that of the scanner.
pub(super) fn leave_carrier_frame<const N: usize>(
    map: &mut [[f64; N]],
    pulse: &CompiledPulse,
    rf: &Rf,
) {
    if pulse.carrier_hz == 0.0 {
        return;
    }
    let (si, co) = (TAU * pulse.carrier_hz * rf.duration()).sin_cos();
    let (r0, r1) = (map[0], map[1]);
    for col in 0..N {
        map[0][col] = co * r0[col] - si * r1[col];
        map[1][col] = si * r0[col] + co * r1[col];
    }
}
