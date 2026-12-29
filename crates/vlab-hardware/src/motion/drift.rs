use super::{MIN_PERIOD_S, finite3};
use crate::{
    bloch::Vec3,
    error::{Error, Kind},
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Whole periods count once, however many there are.
pub(super) fn integrate_table1(times: &[f64], vals: &[f64], a: f64, b: f64, periodic: bool) -> f64 {
    let (first, last) = (times[0], times[times.len() - 1]);
    // From `a` to `b` inside the table.
    let walk = |a: f64, b: f64| {
        let (mut from, mut sum) = (a, 0.0);
        let start = times.partition_point(|&x| x <= a).saturating_sub(1);
        for i in start..times.len() - 1 {
            if from >= b {
                break;
            }
            let (t0, t1) = (times[i], times[i + 1]);
            let to = t1.min(b);
            if to > from {
                let slope = (vals[i + 1] - vals[i]) / (t1 - t0);
                sum += (to - from) * (vals[i] + slope * (0.5 * (from + to) - t0));
                from = to;
            }
        }
        sum
    };
    let period = last - first;
    if periodic && period > 0.0 {
        let turns = ((b - a) / period).floor();
        let whole = if turns > 0.0 { turns * walk(first, last) } else { 0.0 };
        let from = first + (a - first).rem_euclid(period);
        let to = from + (b - a - turns * period).max(0.0);
        return whole + walk(from, to.min(last)) + walk(first, first + (to - last).max(0.0));
    }
    let before = (first.min(b) - a).max(0.0) * vals[0];
    let after = (b - last.max(a)).max(0.0) * vals[vals.len() - 1];
    before + walk(a.clamp(first, last), b.clamp(first, last)) + after
}

pub(super) fn eval_table1(times: &[f64], vals: &[f64], t: f64, periodic: bool) -> f64 {
    let n = times.len();
    if n == 0 {
        return 0.0;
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
    vals[idx] + u * (vals[idx + 1] - vals[idx])
}

/// Per-slice harmonic phase offset for multi-slice continuous-time fMRI breathing, where each slice
/// `iz` starts its readout at its own slice-timed phase of the respiratory cycle.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SlicePhase {
    /// Lower z-boundary of slice 0 in meters (`-0.5 * fov_z`).
    pub z_origin_m: f64,
    /// Slice thickness in meters (`fov_z / nz`).
    pub dz_m: f64,
    /// Phase offset in radians per slice (`len == nz`), added to `phase_rad`.
    pub phases_rad: Vec<f64>,
}

/// Time-varying spatially linear B0 drift (e.g. respiratory susceptibility modulation or thermal
/// shim drift): `dB0(r, t) = (base_hz + dot(grad_hz_per_m, r)) * w(t)`, where `w(t)` is harmonic
/// `sin(2 pi f t + phase)` when `times_s` is empty, or piecewise-linear `amplitudes(t)` otherwise.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicB0Drift {
    /// Uniform (0th-order) B0 amplitude in Hz.
    #[serde(default)]
    pub base_hz: f64,
    /// First-order spatial B0 gradient amplitude `[gx, gy, gz]` in Hz/m.
    #[serde(default)]
    pub grad_hz_per_m: Vec3,
    /// Harmonic frequency in Hz (used when `times_s` is empty).
    #[serde(default)]
    pub freq_hz: f64,
    /// Harmonic phase offset in radians.
    #[serde(default)]
    pub phase_rad: f64,
    /// Optional per-slice harmonic phase offset along z (used for multi-slice continuous fMRI).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_phase: Option<SlicePhase>,
    /// Optional piecewise-linear sample times in seconds.
    #[serde(default)]
    pub times_s: Vec<f64>,
    /// Optional piecewise-linear dimensionless modulation amplitudes.
    #[serde(default)]
    pub amplitudes: Vec<f64>,
    #[serde(default)]
    pub periodic: bool,
    /// Other changes of the field at the same time, such as breathing beside scanner drift. Each has
    /// its own place and time dependence, and all of them add up.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<DynamicB0Drift>,
}

impl DynamicB0Drift {
    /// All `modes` at once; `None` without any.
    pub fn sum(modes: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut modes = modes.into_iter();
        let mut first = modes.next()?;
        first.also.extend(modes);
        Some(first)
    }

    /// Whether the change differs from place to place.
    pub fn varies_in_space(&self) -> bool {
        self.grad_hz_per_m != [0.0; 3]
            || self.slice_phase.is_some()
            || self.also.iter().any(Self::varies_in_space)
    }

    pub fn validate(&self) -> Result<(), Error> {
        self.also.iter().try_for_each(Self::validate)?;
        if !self.base_hz.is_finite()
            || !finite3(self.grad_hz_per_m)
            || !self.freq_hz.is_finite()
            || self.freq_hz < 0.0
            || !self.phase_rad.is_finite()
        {
            return Err(Kind::Usage.error(
                "DynamicB0Drift requires finite base_hz, grad_hz_per_m, phase_rad and freq_hz >= 0",
            ));
        }
        if let Some(sp) = &self.slice_phase
            && (!sp.z_origin_m.is_finite()
                || !sp.dz_m.is_finite()
                || sp.dz_m <= 0.0
                || sp.phases_rad.is_empty()
                || !sp.phases_rad.iter().all(|p| p.is_finite()))
        {
            return Err(Kind::Usage.error(
                "DynamicB0Drift slice_phase requires finite z_origin_m, dz_m > 0, and non-empty finite phases_rad",
            ));
        }
        if !self.times_s.is_empty() {
            if self.times_s.len() < 2
                || self.times_s.len() != self.amplitudes.len()
                || !self.times_s.iter().all(|t| t.is_finite())
                || self.times_s.windows(2).any(|w| w[1] < w[0])
                || !self.amplitudes.iter().all(|a| a.is_finite())
            {
                return Err(Kind::Usage.error(
                    "DynamicB0Drift table requires >= 2 non-decreasing finite times and amplitudes",
                ));
            }
            if self.periodic
                && self.times_s[self.times_s.len() - 1] - self.times_s[0] < MIN_PERIOD_S
            {
                return Err(Kind::Usage.error("periodic DynamicB0Drift requires period >= 0.1 ms"));
            }
        }
        Ok(())
    }

    /// Amplitude of this change alone, without `also`.
    #[inline]
    fn spatial_hz(&self, r: Vec3) -> f64 {
        self.base_hz
            + self.grad_hz_per_m[0] * r[0]
            + self.grad_hz_per_m[1] * r[1]
            + self.grad_hz_per_m[2] * r[2]
    }

    /// Effective harmonic phase at position `r`.
    #[inline]
    fn phase_at(&self, r: Vec3) -> f64 {
        match &self.slice_phase {
            Some(sp) => {
                let iz = ((r[2] - sp.z_origin_m) / sp.dz_m)
                    .floor()
                    .clamp(0.0, (sp.phases_rad.len() - 1) as f64) as usize;
                self.phase_rad + sp.phases_rad[iz]
            }
            None => self.phase_rad,
        }
    }

    /// Instantaneous B0 shift (Hz, Pulseq +B0 sign) at position `r` and global time `t` (s).
    #[inline]
    pub fn field_hz(&self, r: Vec3, t: f64) -> f64 {
        let w = if !self.times_s.is_empty() {
            eval_table1(&self.times_s, &self.amplitudes, t, self.periodic)
        } else {
            let phase = self.phase_at(r);
            if self.freq_hz == 0.0 { phase.sin() } else { (TAU * self.freq_hz * t + phase).sin() }
        };
        self.also.iter().fold(self.spatial_hz(r) * w, |sum, d| sum + d.field_hz(r, t))
    }

    /// Exact integral `int_{t_a}^{t_b} dB0(r, t) dt` in cycles (Pulseq +B0 sign).
    pub fn integral_cycles(&self, r: Vec3, t_a: f64, t_b: f64) -> f64 {
        let dt = t_b - t_a;
        if dt.abs() <= 1e-18 {
            return 0.0;
        }
        let others = |own| self.also.iter().fold(own, |s, d| s + d.integral_cycles(r, t_a, t_b));
        let amp = self.spatial_hz(r);
        if amp == 0.0 {
            return others(0.0);
        }
        let int_w = if self.times_s.is_empty() {
            let phase = self.phase_at(r);
            if self.freq_hz == 0.0 {
                phase.sin() * dt
            } else {
                let omega = TAU * self.freq_hz;
                // 2 sin(mid) sin(half) / omega avoids catastrophic cancellation when omega * dt << 1.
                2.0 * (0.5 * omega * (t_a + t_b) + phase).sin() * (0.5 * omega * dt).sin() / omega
            }
        } else {
            let (a, b) = (t_a.min(t_b), t_a.max(t_b));
            dt.signum() * integrate_table1(&self.times_s, &self.amplitudes, a, b, self.periodic)
        };
        others(amp * int_w)
    }
}
