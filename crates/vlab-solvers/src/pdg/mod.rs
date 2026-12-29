//! Phase Distribution Graphs (PDG) solver in Rust (MRzero style, Endres et al. 2024).
//!
//! Tracks magnetization as a sparse graph of coherent 3D phase distributions
//! `(k_x, k_y, k_z, tau_deph)` carrying both transverse components `(F_+, F_-)` and
//! longitudinal water + bound-MT components `(Z_w, Z_b)`.
//!
//! Supports both:
//! - Non-selective RF pulses (single fast graph, exact continuous 3D wavevectors, zero
//!   spin-aliasing even for extreme spoilers, analytical Lorentzian T2' integration).
//! - 1D slice-selective RF pulses (parallel slice-profile PDG over sub-slabs
//!   with exact sub-slab `sinc((k_sl - k_demod) * dz)` integration and zero slice aliasing).
//!   A pulse acts on a sub-slab as at its centre; the dephasing across the sub-slab counts up
//!   to and from the centre of the pulse.
//!
//! Dephasing within the T2' line also counts up to and from the centre of a pulse. Where the line
//! turns noticeably during a pulse, the pulse is played in several parts, except in long trains.

use crate::signal::moment;
use serde::Serialize;
use std::{
    collections::HashMap,
    f64::consts::{PI, TAU},
};
use vlab_hardware::girf::{b0_integral_cycles, eval_wave};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::complex::cnorm2 as c_abs_sq;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::PulseqB0Hz;
use vlab_primitives::mt::{self, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_pulseq::seq::{Sequence, Waveform};

pub(super) use vlab_primitives::linalg::FxBuildHasher as FastKeyBuildHasher;

pub(super) type StateMap<const N: usize> = HashMap<Key, Dist<N>, FastKeyBuildHasher>;

#[derive(Clone, Copy, Debug)]
pub struct PdgSettings {
    pub b1: f64,
    pub b0_hz: f64,
    /// Optional fixed number of cycles from rest. `None` iterates to steady state.
    pub cycles: Option<usize>,
    /// Isotropic free diffusion coefficient in m^2/s.
    pub diffusion_m2_s: f64,
    /// Remove nominal spatial encoding phase at readouts (default `true`).
    pub demodulate: bool,
    /// Drop non-zero pathways whose norm falls below this threshold (default `1e-7`).
    pub prune_tol: f64,
    /// Opt in to differentiating the retained graph for long trains.
    /// No derivative is taken through the discrete prune decision.
    pub prune_vjp: bool,
    /// Maximum number of active phase distributions kept after pruning (default `16384`).
    pub max_states: usize,
    /// Maximum steady-state iterations when `cycles` is `None` (default `2000`).
    pub max_cycles: usize,
    /// Steady-state convergence tolerance on readout signals (default `1e-5`).
    pub steady_tol: f64,
    /// Number of slice-profile sub-slabs for 1D slice-selective RF pulses. `None` refines until
    /// the estimated error is small enough.
    pub slice_samples: Option<usize>,
    /// Bound-pool MT absorption lineshape (`Lorentz` default, or `SuperLorentz`).
    pub lineshape: mt::Lineshape,
    /// Optional Gaussian intravoxel dephasing width `sigma_omega` (rad/s) for Voigt/Gaussian T2*
    /// decay `exp(-r2_prime * |tau| - 0.5 * (r2_prime_gauss_per_s * tau)^2)` (default `0.0` = pure
    /// Lorentzian).
    pub r2_prime_gauss_per_s: f64,
    /// When `true`, record the complex transverse readout vector of every simulated cycle in
    /// [`PdgResult::cycle_transverse`] (for startup transients, MRF, and convergence analysis).
    pub record_all_cycles: bool,
}

impl Default for PdgSettings {
    fn default() -> Self {
        Self {
            b1: 1.0,
            b0_hz: 0.0,
            cycles: None,
            diffusion_m2_s: 0.0,
            demodulate: true,
            prune_tol: 1e-7,
            prune_vjp: false,
            max_states: 16_384,
            max_cycles: 2000,
            steady_tol: 1e-5,
            slice_samples: None,
            lineshape: mt::Lineshape::Lorentz,
            r2_prime_gauss_per_s: 0.0,
            record_all_cycles: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PdgResult {
    /// Complex transverse signal `[re, im]` per readout, relative to equilibrium water M0.
    pub transverse: Vec<[f64; 2]>,
    /// Longitudinal water magnetization at each readout (q = 0 mode).
    pub longitudinal: Vec<f64>,
    /// Optional per-cycle transverse readout history (`[cycle][readout]`), populated when
    /// `PdgSettings::record_all_cycles` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_transverse: Option<Vec<Vec<[f64; 2]>>>,
    pub cycles_run: usize,
    pub converged: bool,
    pub peak_states: usize,
    pub final_states: usize,
    /// Conservative upper bound on total pruned pathway norm across the simulation.
    pub pruned_bound: f64,
    /// Sub-slabs behind this signal; 1 without a slice-selective pulse.
    pub slice_samples: usize,
    /// Estimated largest error of `transverse` through the finite number of sub-slabs.
    pub slice_error: f64,
    /// Whether `slice_error` is at most 0.5% of the largest readout.
    pub slices_resolved: bool,
    /// Error of `M / M0` after the pulse that suffers most from the dephasing of the T2' line while
    /// it plays, from equilibrium. An echo train repairs part of it, so this is no error of
    /// `transverse`, and `within_tolerance` leaves it out.
    pub line_error: f64,
    /// False if `pruned_bound` exceeded 1%, the steady-state iteration did not converge or the
    /// sub-slabs do not resolve the signal.
    pub within_tolerance: bool,
    /// Human-readable runtime diagnostics explaining any tolerance, convergence, or cap issue.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl PdgResult {
    fn grade_slices(&mut self, slabs: usize, error: f64) {
        let all_finite = self.transverse.iter().all(|t| t[0].is_finite() && t[1].is_finite())
            && self.longitudinal.iter().all(|z| z.is_finite());
        let largest = self.transverse.iter().map(|t| t[0].hypot(t[1])).fold(0.0_f64, f64::max);
        self.slice_samples = slabs;
        self.slice_error = error;
        self.slices_resolved = all_finite
            && error.is_finite()
            && largest.is_finite()
            && error <= SLICE_TOL * largest.max(SMALL_SIGNAL);
        self.within_tolerance &= self.slices_resolved;
    }

    /// Enforce physical Bloch bounds and populate runtime warnings explaining any failure mode.
    fn finalize(
        mut self,
        set: &PdgSettings,
        span_scale: f64,
        bounded: bool,
    ) -> Result<Self, Error> {
        let trans_limit = span_scale.max(1.0) * (1.0 + 1e-4) + 1e-9;
        let long_limit = 1.0 + 1e-4;
        for (i, (&t, &z)) in self.transverse.iter().zip(&self.longitudinal).enumerate() {
            let amp = t[0].hypot(t[1]);
            if !(t[0].is_finite() && t[1].is_finite()) || (bounded && amp > trans_limit) {
                return Err(Kind::Unsettled.error(format!(
                    "PDG transverse signal at readout {i} violated physical bound (|S|={amp:.6} > {trans_limit:.4})"
                )));
            }
            if !z.is_finite() || (bounded && z.abs() > long_limit) {
                return Err(Kind::Unsettled.error(format!(
                    "PDG longitudinal magnetization at readout {i} violated physical bound (Mz={z:.6})"
                )));
            }
        }
        self.warnings.clear();
        if !self.converged {
            self.warnings.push(format!(
                "PDG steady-state iteration did not converge within {} cycles",
                self.cycles_run
            ));
        }
        if !self.pruned_bound.is_finite() || self.pruned_bound > 1e-2 {
            self.warnings.push(format!(
                "PDG pruned pathway norm bound ({:.2e}) exceeds 1e-2; lower prune_tol or raise max_states",
                self.pruned_bound
            ));
        }
        if !self.slices_resolved {
            self.warnings.push(format!(
                "PDG slice profile error ({:.2e}) exceeds 0.5% tolerance with {} sub-slabs; increase slice_samples",
                self.slice_error, self.slice_samples
            ));
        }
        if self.peak_states >= set.max_states {
            self.warnings.push(format!(
                "PDG reached max_states cap ({}); pathways were truncated by state budget",
                set.max_states
            ));
        }
        if self.line_error.is_finite() && self.line_error > 1e-2 {
            self.warnings.push(format!(
                "PDG intra-pulse T2' dephasing error ({:.2e} M0) exceeds 1%; pulse cutting was capped",
                self.line_error
            ));
        }
        Ok(self)
    }
}

/// Change per cycle that is only rounding.
pub(super) const ROUNDING: f64 = 1e-13;
/// Largest number of cycles accepted by PDG (prevents unbounded loops on corrupted inputs).
pub(super) const MAX_CYCLES: usize = 10_000_000;
/// Largest number of sub-slabs, and of sub-slabs times readouts.
pub(super) const MAX_SLICE_SAMPLES: usize = 1 << 16;
pub(super) const MAX_SLICE_READOUTS: usize = 1 << 24;
/// Automatic grids start between these numbers and grow no further than the last one.
pub(super) const MIN_SLABS: usize = 32;
pub(super) const MAX_FIRST_SLABS: usize = 256;
pub(super) const MAX_AUTO_SLABS: usize = 1024;
/// Allowed slab error as a part of the largest readout, or of this signal if that is larger.
pub(super) const SLICE_TOL: f64 = 5e-3;
pub(super) const SMALL_SIGNAL: f64 = 1e-2;
/// Error, as a part of M0, from which a pulse is cut because the T2' line dephases while it plays.
pub(super) const LINE_TOL: f64 = 1e-3;
/// Every part splits all pathways once more, so the pulses of a cycle with more of them than this,
/// such as a train of refocusing pulses, stay whole.
pub(super) const MOST_CUT_PULSES: usize = 4;

pub(super) type C = [f64; 2];

pub(super) type Key = [i64; 4];

#[derive(Clone, Copy)]
pub(super) struct Dist<const N: usize> {
    ids: [u32; N],
    pub(super) k: Vec3,
    pub(super) tau: f64,
    pub(super) fp: C,
    pub(super) fm: C,
    zw: C,
    zb: C,
}

impl<const N: usize> Default for Dist<N> {
    fn default() -> Self {
        Self {
            ids: [0; N],
            k: [0.; 3],
            tau: 0.,
            fp: [0.; 2],
            fm: [0.; 2],
            zw: [0.; 2],
            zb: [0.; 2],
        }
    }
}

impl<const N: usize> Dist<N> {
    #[inline]
    fn norm_sq(&self) -> f64 {
        c_abs_sq(self.fp).max(c_abs_sq(self.fm)).max(c_abs_sq(self.zw)).max(c_abs_sq(self.zb))
    }
}

#[inline]
fn quant(v: f64) -> i64 {
    v.clamp(-1e15, 1e15).round() as i64
}

#[inline]
pub(super) fn canonical_key(
    k: Vec3,
    tau: f64,
    inv_dk: Vec3,
    inv_dtau: f64,
) -> (Key, bool, Vec3, f64) {
    let raw = [
        quant(k[0] * inv_dk[0]),
        quant(k[1] * inv_dk[1]),
        quant(k[2] * inv_dk[2]),
        quant(tau * inv_dtau),
    ];
    for &c in &raw {
        if c > 0 {
            return (raw, false, k, tau);
        }
        if c < 0 {
            return ([-raw[0], -raw[1], -raw[2], -raw[3]], true, [-k[0], -k[1], -k[2]], -tau);
        }
    }
    ([0, 0, 0, 0], false, [0.0; 3], 0.0)
}

#[inline]
pub(super) fn sinc_cycles(u: f64) -> f64 {
    if u.abs() < 1e-8 {
        1.0 - (PI * u).powi(2) / 6.0
    } else {
        let x = PI * u;
        x.sin() / x
    }
}

pub(super) fn diffusion_moments_1d(w: Option<&Waveform>, a: f64, b: f64) -> (f64, f64, f64) {
    let dt = b - a;
    if dt <= 0.0 {
        return (0., 0., 0.);
    }
    let Some(w) = w else {
        return (0., 0., 0.);
    };
    if w.len() < 2 {
        return (0., 0., 0.);
    }
    let mut knots = vec![a];
    let first = w.partition_point(|p| p.0 <= a + 1e-12);
    for &(t, _) in &w[first..] {
        if t >= b - 1e-12 {
            break;
        }
        knots.push(t);
    }
    knots.push(b);
    let gl_x = [-0.6_f64.sqrt(), 0.0, 0.6_f64.sqrt()];
    let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
    let mut m_cur = 0.0;
    let mut i1 = 0.0;
    let mut ramp = 0.;
    let mut i2 = 0.0;
    for pair in knots.windows(2) {
        let (t0, t1) = (pair[0], pair[1]);
        let h = t1 - t0;
        if h <= 1e-15 {
            continue;
        }
        let eps = (h * 1e-9).min(1e-12);
        let g0 = eval_wave(w, t0 + eps) * GAMMA_HZ_PER_T;
        let g1 = eval_wave(w, t1 - eps) * GAMMA_HZ_PER_T;
        for (&xi, &wi) in gl_x.iter().zip(&gl_w) {
            let s = 0.5 * h * (1.0 + xi);
            let ms = m_cur + g0 * s + 0.5 * (g1 - g0) * s * s / h;
            let w_h = wi * h;
            ramp += w_h * ms * ((t0 - a + s) / dt);
            i1 += w_h * ms;
            i2 += w_h * ms * ms;
        }
        m_cur += 0.5 * (g0 + g1) * h;
    }
    (i1, i2, ramp)
}

/// Dephasing within a sub-slab and within the T2' line while half a pulse plays, and the time over
/// which the pathways diffuse. The pulse map already holds the rotation of the sub-slab centre, the
/// relaxation and the phase.
#[derive(Clone, Copy, Default)]
pub(super) struct Shift {
    pub(super) k: Vec3,
    pub(super) tau: f64,
    /// Zero without diffusion, as are the moments of `diffusion_moments_1d`.
    pub(super) dt: f64,
    pub(super) i1: Vec3,
    pub(super) i2: f64,
}

/// Integral of `|k|^2` over `dt` for a pathway that starts at `k`.
#[inline]
pub(super) fn b_value(k: Vec3, dt: f64, i1: Vec3, i2: f64) -> f64 {
    let along = k[0] * i1[0] + k[1] * i1[1] + k[2] * i1[2];
    ((k[0] * k[0] + k[1] * k[1] + k[2] * k[2]) * dt + 2.0 * along + i2).max(0.0)
}

impl Shift {
    fn is_zero(&self) -> bool {
        self.k == [0.0; 3] && self.tau == 0.0 && self.dt == 0.0
    }
}

// Nearly every other step is `Free`, so there is nothing to win by boxing it.
#[allow(clippy::large_enum_variant)]
pub(super) enum Step {
    Free {
        /// Free control index, absent for shifts internal to RF.
        interval: Option<usize>,
        /// Integral of k(t) * t/dt for a uniform field added to this interval.
        ramp: Vec3,
        /// Second half of the pulse before this interval.
        before: Shift,
        /// First half of the pulse after this interval.
        after: Shift,
        dt: f64,
        moment: Vec3,
        rot_p_e2: C,
        cw: f64,
        cb: f64,
        a_ww: f64,
        a_wb: f64,
        a_bw: f64,
        a_bb: f64,
        diff_i1: Vec3,
        diff_i2: f64,
    },
    Pulse {
        map_idx: usize,
    },
    Read {
        k_demod: Vec3,
        rx_rot: C,
    },
}

impl Step {
    /// An interval without duration that only moves the pathways.
    fn instant(before: Shift, after: Shift) -> Self {
        Self::Free {
            interval: None,
            ramp: [0.; 3],
            before,
            after,
            dt: 0.0,
            moment: [0.0; 3],
            rot_p_e2: [1.0, 0.0],
            cw: 0.0,
            cb: 0.0,
            a_ww: 1.0,
            a_wb: 0.0,
            a_bw: 0.0,
            a_bb: 1.0,
            diff_i1: [0.0; 3],
            diff_i2: 0.0,
        }
    }
}

/// Plays a shift that no interval has taken up yet.
pub(super) fn flush(steps: &mut Vec<Step>, pending: &mut Shift) {
    let shift = std::mem::take(pending);
    if !shift.is_zero() {
        steps.push(Step::instant(shift, Shift::default()));
    }
}

pub(super) struct PulseTemplate {
    pub(super) rf: Rf,
    pub(super) b0_eddy_hz: Vec<f64>,
    pub(super) slice_grad_hz_per_m: Option<Vec<f64>>,
    pub(super) carrier_hz: f64,
    /// Time over which the frame of the carrier turns back at the end of this pulse.
    pub(super) carrier_s: f64,
    /// For a part: what the pulse did just before it, which still shapes the transverse
    /// magnetisation of the bound pool.
    pub(super) lead: Option<Box<PulseTemplate>>,
}

/// Nodes and weights over a Lorentzian line of half width 1, for `u = 2 sinh(t)`.
pub fn line_nodes() -> impl Iterator<Item = (f64, f64)> {
    const STEP: f64 = 0.15;
    (-60..=60).map(|i| {
        let t = STEP * f64::from(i);
        let u = 2.0 * t.sinh();
        (u, STEP * 2.0 * t.cosh() / (PI * (1.0 + u * u)))
    })
}

struct LineParts {
    count: usize,
    error: f64,
    whole_error: f64,
}

impl PulseTemplate {
    fn build(seq: &Sequence, bi: usize, rf_idx: usize, slice_axis: Option<usize>) -> Self {
        let ev = &seq.rf[rf_idx];
        let blk = &seq.blocks[bi];
        let b0_wave = seq.b0_offset(bi);
        let grad_w = slice_axis.and_then(|ax| blk.gradients[ax]).map(|g| &seq.gradients[g]);

        let mut rf = ev.rf.clone();
        if rf.dt > 10e-6 && (grad_w.is_some() || b0_wave.is_some()) {
            let parts = (rf.dt / 10e-6).ceil().max(1.0) as usize;
            rf = Rf {
                dt: rf.dt / parts as f64,
                b1: rf.b1.iter().flat_map(|b| std::iter::repeat_n(*b, parts)).collect(),
            };
        }
        let n = rf.b1.len();
        let dt = rf.dt;
        let b0_eddy_hz: Vec<f64> = match b0_wave {
            Some(w) => (0..n)
                .map(|i| {
                    let a = ev.delay + i as f64 * dt;
                    b0_integral_cycles(w, a, a + dt) / dt
                })
                .collect(),
            None => vec![0.0; n],
        };
        let slice_grad_hz_per_m = grad_w.map(|w| {
            (0..n)
                .map(|i| {
                    let a = ev.delay + i as f64 * dt;
                    moment(w, a, a + dt) / dt
                })
                .collect()
        });
        let carrier_hz = if ev.is_carrier_block() { ev.freq } else { 0.0 };
        let carrier_s = rf.duration();
        Self { rf, b0_eddy_hz, slice_grad_hz_per_m, carrier_hz, carrier_s, lead: None }
    }

    /// Number of parts in which to play this pulse, and the error of `M / M0` that is left. Each
    /// part turns the whole T2' line as it turns its centre, with half of the dephasing before and
    /// half after it. The error is that of the average over the line after a pulse on equilibrium,
    /// without relaxation. It does not always fall with more parts: those of a pulse that sweeps
    /// or turns more than once can be worse than the whole, so every number is tried.
    fn line_parts(&self, b1: f64, r2_prime_per_s: f64) -> LineParts {
        const TRIED: [usize; 10] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48];
        let duration = self.rf.duration();
        // The error stays below the angle over which the half width of the line turns.
        let turn = r2_prime_per_s * duration;
        if turn <= LINE_TOL {
            return LineParts { count: 1, error: turn, whole_error: turn };
        }
        let turned = |mut m: Vec3, from: usize, to: usize, copies: usize, line_hz: f64| {
            let dt = self.rf.dt / copies as f64;
            for j in from..to {
                let i = j / copies;
                let (x, y) = self.rf.b1[i];
                let own = PulseqB0Hz(self.b0_eddy_hz[i]).to_bloch().hz() + self.carrier_hz;
                m = bloch::rotate(m, (b1 * x, b1 * y), own + line_hz, dt);
            }
            m
        };
        let average = |after: &dyn Fn(f64) -> Vec3| {
            let mut sum = [0.0; 3];
            for (u, weight) in line_nodes() {
                let m = after(u * r2_prime_per_s / TAU);
                for a in 0..3 {
                    sum[a] += weight * m[a];
                }
            }
            sum
        };
        let up = [0.0, 0.0, 1.0];
        let n = self.rf.b1.len();
        let want = average(&|line| turned(up, 0, n, 1, line));
        let error = |parts: usize| {
            let copies = parts.div_ceil(n);
            let all = n * copies;
            let maps: Vec<([Vec3; 3], f64)> = (0..parts)
                .map(|p| {
                    let (from, to) = (p * all / parts, (p + 1) * all / parts);
                    let columns = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], up]
                        .map(|m| turned(m, from, to, copies, 0.0));
                    (columns, (to - from) as f64 * self.rf.dt / copies as f64)
                })
                .collect();
            let got = average(&|line| {
                let wait = |m: Vec3, t: f64| bloch::rotate(m, (0.0, 0.0), line, t);
                maps.iter().fold(up, |m, (c, time)| {
                    let m = wait(m, 0.5 * time);
                    let m = [0, 1, 2].map(|a| c[0][a] * m[0] + c[1][a] * m[1] + c[2][a] * m[2]);
                    wait(m, 0.5 * time)
                })
            });
            (0..3).map(|a| (got[a] - want[a]).powi(2)).sum::<f64>().sqrt()
        };
        let whole_error = error(1);
        let mut best = LineParts { count: 1, error: whole_error, whole_error };
        for parts in TRIED {
            if best.error <= LINE_TOL {
                break;
            }
            let next = error(parts);
            if next < best.error {
                best.count = parts;
                best.error = next;
            }
        }
        best
    }

    /// The pulse in `parts` successive ones, each with what happens up to and from its centre.
    /// The bound pool remembers its transverse magnetisation for `memory_s`.
    fn cut(
        &self,
        parts: usize,
        slice_axis: Option<usize>,
        memory_s: f64,
    ) -> Vec<(Self, [Shift; 2])> {
        let copies = parts.div_ceil(self.rf.b1.len());
        let n = self.rf.b1.len() * copies;
        let dt = self.rf.dt / copies as f64;
        (0..parts)
            .map(|i| {
                let (from, to) = (i * n / parts, (i + 1) * n / parts);
                let stretch = |from: usize, to: usize| {
                    let samples = |v: &[f64]| (from..to).map(|j| v[j / copies]).collect::<Vec<_>>();
                    Self {
                        rf: Rf { dt, b1: (from..to).map(|j| self.rf.b1[j / copies]).collect() },
                        b0_eddy_hz: samples(&self.b0_eddy_hz),
                        slice_grad_hz_per_m: self.slice_grad_hz_per_m.as_deref().map(samples),
                        carrier_hz: self.carrier_hz,
                        carrier_s: 0.0,
                        lead: None,
                    }
                };
                let before = from.saturating_sub((memory_s / dt).ceil() as usize);
                let part = Self {
                    carrier_s: if to == n { self.carrier_s } else { 0.0 },
                    lead: (before < from).then(|| Box::new(stretch(before, from))),
                    ..stretch(from, to)
                };
                // Half samples, so that the centre of every part lies between two of them.
                let half = |a: usize, b: usize| {
                    let h = 0.5 * dt;
                    let time = (b - a) as f64 * h;
                    let mut shift = Shift { tau: time, dt: time, ..Shift::default() };
                    if let (Some(ax), Some(g)) = (slice_axis, &self.slice_grad_hz_per_m) {
                        let mut k = 0.0;
                        for j in a..b {
                            let step = g[j / 2 / copies] * h;
                            shift.i1[ax] += (k + 0.5 * step) * h;
                            shift.i2 += (k * k + k * step + step * step / 3.0) * h;
                            k += step;
                        }
                        shift.k[ax] = k;
                    }
                    shift
                };
                (part, [half(2 * from, from + to), half(from + to, 2 * to)])
            })
            .collect()
    }

    // Three extra squarings reduce the splitting error in the slope near 90 degrees.
    // This also resolves the phase and exchange slopes of a two-pool block.
    fn parts(&self, pools: &TwoPool) -> usize {
        let n = pools.parts(&self.rf);
        if self.rf.b1.len() == 1 && self.slice_grad_hz_per_m.is_none() {
            n.saturating_mul(8)
        } else {
            n
        }
    }

    fn offset(&self, i: usize, b0_hz: f64, z_slice: f64) -> f64 {
        let base = PulseqB0Hz(b0_hz + self.b0_eddy_hz[i]).to_bloch().hz();
        base + self.slice_grad_hz_per_m.as_ref().map_or(0., |g| g[i] * z_slice) + self.carrier_hz
    }

    fn pulse_map(
        &self,
        pools: &TwoPool,
        b1: f64,
        b0_hz: f64,
        z_slice: f64,
        lineshape: mt::Lineshape,
    ) -> mt::Map {
        let offset = |i| self.offset(i, b0_hz, z_slice);
        let mut map = if lineshape == mt::Lineshape::GeneralizedBloch && pools.has_bound() {
            let m4 = mt::gen_bloch::map_generalized_bloch_4_varying(pools, &self.rf, b1, offset);
            let mut m6 = mt::IDENTITY;
            for r in 0..3 {
                for c in 0..3 {
                    m6[r][c] = m4[r][c];
                }
                m6[r][5] = m4[r][3];
                m6[r][6] = m4[r][4];
            }
            for c in 0..3 {
                m6[3][c] = 0.0;
                m6[4][c] = 0.0;
                m6[5][c] = m4[3][c];
            }
            m6[3][3] = 0.0;
            m6[4][4] = 0.0;
            m6[5][5] = m4[3][3];
            m6[5][6] = m4[3][4];
            m6
        } else if lineshape == mt::Lineshape::SuperLorentz && pools.has_bound() {
            let steps = mt::PulseSteps::super_for_design(pools, &self.rf, &offset);
            steps.pulse_map6_super_lorentz(&self.rf, b1, offset)
        } else {
            pools.pulse_map_with_parts(&self.rf, b1, offset, self.parts(pools))
        };
        if let Some(lead) = self.lead.as_ref().filter(|_| pools.has_bound()) {
            // The transverse part that the lead leaves behind, for each unit of bound Mz.
            let before = lead.pulse_map(pools, b1, b0_hz, z_slice, lineshape);
            let [x, y] = [3, 4].map(|r| before[r][5] / before[5][5]);
            if x.is_finite() && y.is_finite() {
                for row in &mut map {
                    row[5] += x * row[3] + y * row[4];
                }
            }
        }
        if self.carrier_hz != 0.0 {
            let (s, c) = (TAU * self.carrier_hz * self.carrier_s).sin_cos();
            let (r0, r1) = (map[0], map[1]);
            for col in 0..7 {
                map[0][col] = c * r0[col] - s * r1[col];
                map[1][col] = s * r0[col] + c * r1[col];
            }
        }
        map
    }
}

mod derivative;
pub use derivative::{Gradients, Pullback, RfVjp};
mod layer;
mod prepared;

pub use prepared::{Interval, PdgBatchCell, Prepared, simulate};
