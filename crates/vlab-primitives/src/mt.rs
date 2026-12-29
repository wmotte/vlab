//! Two pools with magnetisation transfer: free water and protons bound to tissue.
//!
//! Each pool is normalised to its own equilibrium. The bound pool follows the Bloch
//! equations with a very short T2, which gives it a Lorentzian line, as in the simulations
//! of Van Gelderen 2016 (10.1016/j.neuroimage.2015.12.032). Exchange also acts during a pulse.
//!
//! That line fits a pulse on resonance. Far from resonance it is too narrow, and
//! `pulse_super_lorentz` lets the bound pool saturate along a Super-Lorentzian line instead.
//!
//! Offsets are in Hz and in the sign of `bloch`: a pool whose Larmor frequency lies above the
//! centre frequency has a negative offset.

use crate::{
    GAMMA,
    bloch::{self, EQUILIBRIUM, Vec3},
    lanes::{Num, spread},
    linalg::{apply_affine_cols, compose_affine, power_affine},
    pulse::Rf,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Absorption lineshape of a bound macromolecular pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Lineshape {
    #[default]
    Lorentz,
    SuperLorentz,
    /// Generalized Bloch non-Markovian Volterra Green's-function MT (Assländer et al. 2022)
    /// for accurate short-pulse (`T_RF <= 5 * T2b`) semisolid saturation.
    GeneralizedBloch,
}

/// Unified bound-pool absorption lineshape specification shared across MT, CEST, compartment,
/// and image solvers (Lorentzian, powder Super-Lorentzian, smooth-capped Super-Lorentzian,
/// and Pampel 2015 cylindrical white-matter fibre Super-Lorentzian).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum BoundLineshape {
    #[default]
    Lorentz,
    SuperLorentz,
    SuperLorentzSmooth,
    Fiber {
        axis: Vec3,
    },
}

impl BoundLineshape {
    /// Evaluate the normalized bound-pool absorption lineshape `g(freq_hz)` in seconds (`1/Hz`)
    /// at offset `freq_hz` (Hz), transverse decay `t2_bound` (s), and main field direction `b0_dir`.
    pub fn absorption_hz(self, freq_hz: f64, t2_bound: f64, b0_dir: Vec3) -> f64 {
        match self {
            Self::Lorentz => {
                let x = 2.0 * PI * freq_hz * t2_bound;
                t2_bound / (PI * (1.0 + x * x))
            }
            Self::SuperLorentz => tabled(freq_hz, t2_bound),
            Self::SuperLorentzSmooth => super_lorentzian_smooth(freq_hz, t2_bound, CUTOFF_HZ),
            Self::Fiber { axis } => {
                let an = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                let bn =
                    (b0_dir[0] * b0_dir[0] + b0_dir[1] * b0_dir[1] + b0_dir[2] * b0_dir[2]).sqrt();
                let cos_alpha = if an > 0.0 && bn > 0.0 {
                    ((axis[0] * b0_dir[0] + axis[1] * b0_dir[1] + axis[2] * b0_dir[2]) / (an * bn))
                        .clamp(-1.0, 1.0)
                } else {
                    1.0
                };
                tabled_fiber(freq_hz, t2_bound, cos_alpha)
            }
        }
    }
}

pub mod gen_bloch;
mod lineshape;
mod step;
mod steps;

pub use lineshape::CUTOFF_HZ;
pub use lineshape::{
    Bands, DipolarOrder, Line, gather, is_short_rf_for_super_lorentz, power_spectrum,
    provotorov_spectral_moments, provotorov_step_2x2, provotorov_step_2x2_general,
    super_lorentzian, super_lorentzian_fiber, super_lorentzian_smooth,
    super_lorentzian_val_and_deriv, tabled, tabled_fiber, tabled_val_and_deriv,
};
pub use step::{IDENTITY, Map, Step, pack, unpack};
pub use step::{IDENTITY3, IDENTITY4, Map3, Map4, apply_cols, turn_two_cols, turn_two_rows};
use step::{SEED5, compose, power, rotate_rows};
pub use steps::{Path, PulseSteps};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct TwoPool {
    /// Fraction of all protons that is bound.
    pub bound_fraction: f64,
    /// Exchange rate from bound to water, 1/s.
    pub k_bound_to_water: f64,
    pub r1_water: f64,
    pub r1_bound: f64,
    pub t2_water: f64,
    pub t2_bound: f64,
    /// Chemical-shift offset of the macromolecular bound pool relative to water, in Hz
    /// (Pulseq `+B0` sign, e.g. `-2.34 ppm` ≈ `-700 Hz` at 7 T; default `0.0`).
    #[serde(default)]
    pub bound_freq_offset_hz: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub water: Vec3,
    pub bound: Vec3,
}

pub const REST: State = State { water: EQUILIBRIUM, bound: EQUILIBRIUM };

/// Propagator of the longitudinal deviations from equilibrium.
#[derive(Clone, Copy, Debug)]
struct Exchange([[f64; 2]; 2]);

/// Two exponential components of longitudinal recovery: rates in 1/s.
struct Modes {
    slow: f64,
    fast: f64,
    matrix: [[f64; 2]; 2],
}

/// Threshold of sub-steps per sample above which repeated squaring beats the direct loop.
const SQUARE_1POOL: usize = 8;
const SQUARE_2POOL: usize = 12;

/// Shortest T2 in s of a bound pool that is taken from outside: a pulse needs steps of a thirtieth
/// of it, and tissue has some 10 us.
pub const SHORTEST_T2_BOUND: f64 = 1e-6;
/// Standard Super-Lorentzian bound-pool T2b in seconds (Morrison & Henkelman 1995; Gloor 2008).
pub const DEFAULT_SUPER_LORENTZ_T2B_S: f64 = 12e-6;

impl TwoPool {
    /// Validate that all physical two-pool parameters are finite and in their physical domain.
    pub fn validate(&self) -> Result<(), crate::error::Error> {
        let bad = |msg: &str| Err(crate::error::Kind::Usage.error(msg));
        if !self.t2_water.is_finite() || self.t2_water <= 0.0 || !(1.0 / self.t2_water).is_finite()
        {
            return bad("TwoPool t2_water must be finite and > 0");
        }
        if !self.r1_water.is_finite() || self.r1_water < 0.0 {
            return bad("TwoPool r1_water must be finite and >= 0");
        }
        if !self.bound_fraction.is_finite() || !(0.0..1.0).contains(&self.bound_fraction) {
            return bad("TwoPool bound_fraction must be finite and in [0, 1)");
        }
        if !self.k_bound_to_water.is_finite()
            || self.k_bound_to_water < 0.0
            || !self.r1_bound.is_finite()
            || self.r1_bound < 0.0
        {
            return bad("TwoPool exchange and r1_bound rates must be finite and >= 0");
        }
        if self.has_bound() && (!self.t2_bound.is_finite() || self.t2_bound < SHORTEST_T2_BOUND) {
            return bad("TwoPool t2_bound must be finite and >= 1 us when bound_fraction > 0");
        }
        if !self.bound_freq_offset_hz.is_finite() {
            return bad("TwoPool bound_freq_offset_hz must be finite");
        }
        Ok(())
    }

    /// Without bound protons the second pool is left alone: it counts for nothing.
    pub fn has_bound(&self) -> bool {
        self.bound_fraction > 0.0
    }

    pub fn k_water_to_bound(&self) -> f64 {
        self.k_bound_to_water * self.bound_fraction / (1.0 - self.bound_fraction)
    }

    fn modes(&self) -> Modes {
        let (kwb, kbw) = (self.k_water_to_bound(), self.k_bound_to_water);
        let m = [[self.r1_water + kwb, -kwb], [-kbw, self.r1_bound + kbw]];
        let half_trace = 0.5 * (m[0][0] + m[1][1]);
        let half_diff = 0.5 * (m[0][0] - m[1][1]);
        let root = half_diff.hypot(kwb.sqrt() * kbw.sqrt());
        let fast = half_trace + root;
        // Exact non-cancelling determinant: r1_w*r1_b + r1_w*kbw + r1_b*kwb >= 0.
        let det = self.r1_water * self.r1_bound + self.r1_water * kbw + self.r1_bound * kwb;
        let slow = if fast > 0.0 { (det / fast).max(0.0) } else { 0.0 };
        Modes { slow, fast, matrix: m }
    }

    /// The T1 that a long inversion-recovery experiment sees, in seconds.
    pub fn t1_slow(&self) -> f64 {
        1.0 / self.modes().slow
    }

    pub fn t1_fast(&self) -> f64 {
        1.0 / self.modes().fast
    }

    fn exchange(&self, t: f64) -> Exchange {
        // exp(-M t) = P_slow e^{-slow t} + P_fast e^{-fast t}, with P from Sylvester's formula.
        let Modes { slow, fast, matrix: m } = self.modes();
        let (es, ef) = ((-slow * t).exp(), (-fast * t).exp());
        let gap = fast - slow;
        if gap < 1e-12 * fast.max(1.0) {
            // Exact confluent / Jordan limit: for 2x2 M with equal eigenvalues s, (M - s I)^2 = 0,
            // so exp(-M t) = exp(-s t) * (I - (M - s I) t).
            let s = 0.5 * (slow + fast);
            let e = (-s * t).exp();
            return Exchange([
                [e * (1.0 - (m[0][0] - s) * t), -e * m[0][1] * t],
                [-e * m[1][0] * t, e * (1.0 - (m[1][1] - s) * t)],
            ]);
        }
        let entry = |i: usize, j: usize| {
            let id = f64::from(u8::from(i == j));
            ((fast * id - m[i][j]) * es + (m[i][j] - slow * id) * ef) / gap
        };
        Exchange([[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]])
    }

    /// Apparent inversion efficiency e, in the sense of M -> -e M: once the fast part has
    /// gone, the water recovers as 1 - (1 + e) exp(-t / T1_slow). Perfect inversion gives 1
    /// and saturation gives 0, as in Marques 2010 and Olsson 2025.
    pub fn apparent_efficiency(&self, s: &State) -> f64 {
        if !self.has_bound() {
            // Water alone recovers with one rate, so there is no fast part to wait for.
            return -s.water[2];
        }
        let Modes { slow, fast, matrix: m } = self.modes();
        if fast - slow < 1e-12 {
            return -s.water[2];
        }
        let (u, v) = (s.water[2] - 1.0, s.bound[2] - 1.0);
        let slow_part = ((fast - m[0][0]) * u - m[0][1] * v) / (fast - slow);
        -slow_part - 1.0
    }

    /// Exact 2x2 longitudinal relaxation-exchange propagator `exp(-M * dt)` for `[water_z, bound_z]`.
    pub fn longitudinal_matrix(&self, dt: f64) -> [[f64; 2]; 2] {
        self.exchange(dt).0
    }

    pub fn stepper(&self, dt: f64) -> Step {
        let exchange = self.exchange(dt);
        let e = &exchange.0;
        let bound_extra_turn = if self.bound_freq_offset_hz == 0.0 {
            (0.0, 1.0)
        } else {
            (2.0 * PI * self.bound_freq_offset_hz * dt).sin_cos()
        };
        Step {
            exchange,
            recovery: [1.0 - e[0][0] - e[0][1], 1.0 - e[1][0] - e[1][1]],
            e2w: (-dt / self.t2_water).exp(),
            e2b: if self.has_bound() { (-dt / self.t2_bound).exp() } else { 0.0 },
            bound_extra_turn,
        }
    }

    pub fn free(&self, s: State, offset: f64, t: f64) -> State {
        let (sin_w, cos_w) = (-2.0 * PI * offset * t).sin_cos();
        let (sin_b, cos_b) = if self.bound_freq_offset_hz == 0.0 {
            (sin_w, cos_w)
        } else {
            (-2.0 * PI * (offset - self.bound_freq_offset_hz) * t).sin_cos()
        };
        let turn =
            |v: Vec3, sin: f64, cos: f64| [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos, v[2]];
        let s = State { water: turn(s.water, sin_w, cos_w), bound: turn(s.bound, sin_b, cos_b) };
        self.stepper(t).apply(s)
    }

    pub fn pulse(&self, s: State, rf: &Rf, offset: f64) -> State {
        self.pulse_along(s, rf, 1.0, |_| offset)
    }

    /// A pulse with its amplitude times `scale` and an offset that may differ per sample.
    pub fn pulse_along(
        &self,
        s: State,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> f64,
    ) -> State {
        self.pulse_with_parts(s, rf, scale, offset, self.parts(rf))
    }

    pub fn pulse_with_parts(
        &self,
        s: State,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> f64,
        parts: usize,
    ) -> State {
        let steps = PulseSteps::with_parts(self, rf, &offset, parts);
        if !self.has_bound() {
            let mut w = s.water.map(|v| [v]);
            steps.propagate3(&mut w, rf, scale, offset);
            let bound = self.stepper(rf.duration()).apply(s).bound;
            return State { water: w.map(|r| r[0]), bound };
        }
        let mut m = pack(&s).map(|v| [v]);
        steps.propagate6(&mut m, rf, scale, offset);
        unpack(&m.map(|r| r[0]))
    }

    /// Propagate several independent initial magnetisations with the same RF and offset.
    /// Each one recovers towards equilibrium, including those starting at zero.
    pub fn pulse_states<const N: usize>(
        &self,
        starts: [State; N],
        rf: &Rf,
        scale: f64,
        offset: f64,
    ) -> [State; N] {
        if !self.has_bound() {
            return starts.map(|s| self.pulse_along(s, rf, scale, |_| offset));
        }
        let steps = PulseSteps::new(self, rf, &|_| offset);
        let mut states = starts.map(|s| pack(&s).map(|v| [v]));
        steps.propagate_states(&mut states, rf, scale, |_| offset);
        states.map(|m| unpack(&m.map(|r| r[0])))
    }

    /// A pulse during which the bound pool saturates along a Super-Lorentzian line, at the rate
    /// `pi * omega1^2 * g(delta)` of Dortch 2013 (10.1016/j.neuroimage.2012.08.047), while the
    /// water follows the Bloch equations. For pulses far from resonance, where the Lorentzian
    /// line of `pulse_along` is too narrow.
    ///
    /// `delta` is how far the pulse lies from the line of the pool. The pulse counts its frequency
    /// in the plane of the file and the pool its offset in the sign of `bloch`, so the two add up.
    pub fn pulse_super_lorentz(&self, s: State, rf: &Rf, scale: f64, offset: f64) -> State {
        self.prepare_super_lorentz(rf, offset)(s, scale)
    }

    /// The absorption at each sample depends on the pulse frequency, B0 and
    /// the tissue. All transmit amplitudes at this offset share the same integral.
    pub fn prepare_super_lorentz<'a>(
        &'a self,
        rf: &'a Rf,
        offset: f64,
    ) -> impl Fn(State, f64) -> State + 'a {
        let run = self.prepare_super_lorentz_states(rf, offset);
        move |s, scale| run([s], scale)[0]
    }

    /// Share the absorption, rotation and saturation calculations across initial states.
    pub fn prepare_super_lorentz_states<'a, const N: usize>(
        &'a self,
        rf: &'a Rf,
        offset: f64,
    ) -> impl Fn([State; N], f64) -> [State; N] + 'a {
        self.super_lorentz(rf).at(offset)
    }

    /// A pulse along the Super-Lorentzian line for many offsets, which share its spectrum.
    pub fn super_lorentz<'a>(&'a self, rf: &'a Rf) -> SuperLorentz<'a> {
        let spectrum = (self.has_bound() && !rf.b1.is_empty()).then(|| {
            let freq = rf.instantaneous_freq();
            (Bands::new(rf, 0.0, &freq, self.t2_bound), freq)
        });
        SuperLorentz { pools: self, rf, spectrum }
    }

    /// The same pulse as a linear map, which serves every state at once.
    pub fn pulse_map(&self, rf: &Rf, scale: f64, offset: impl Fn(usize) -> f64) -> Map {
        self.pulse_map_with_parts(rf, scale, offset, self.parts(rf))
    }

    pub fn pulse_map_with_parts(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> f64,
        parts: usize,
    ) -> Map {
        let steps = PulseSteps::with_parts(self, rf, &offset, parts);
        if !self.has_bound() {
            let m3 = steps.pulse_map3(rf, scale, offset);
            let step = self.stepper(rf.duration());
            let e = &step.exchange.0;
            let mut m = [[0.0; 7]; 6];
            for i in 0..3 {
                m[i][0] = m3[i][0];
                m[i][1] = m3[i][1];
                m[i][2] = m3[i][2];
                m[i][6] = m3[i][3];
            }
            m[3][3] = step.e2b;
            m[4][4] = step.e2b;
            m[5][2] = e[1][0];
            m[5][5] = e[1][1];
            m[5][6] = 1.0 - e[1][0] - e[1][1];
            return m;
        }
        steps.pulse_map6(rf, scale, offset)
    }

    /// Steps per sample of a pulse. A step must be short against the T2 of the bound pool, if
    /// there is one.
    pub fn parts(&self, rf: &Rf) -> usize {
        self.parts_for(rf, Lineshape::Lorentz)
    }

    pub fn parts_for(&self, rf: &Rf, lineshape: Lineshape) -> usize {
        let longest = if self.has_bound() && lineshape == Lineshape::Lorentz {
            (self.t2_bound / 30.0).min(10e-6)
        } else {
            10e-6
        };
        let mut parts = (rf.dt / longest).ceil().max(1.0) as usize;
        // Two short, opposite block pulses can almost cancel. Resolving their
        // duration alone leaves a large relative error in the residual signal.
        // Limit the nominal rotation per split step to three degrees in water.
        if rf.b1.len() == 1 && (!self.has_bound() || lineshape != Lineshape::Lorentz) {
            let flip = rf.dt * GAMMA * rf.peak();
            parts = parts.max((flip / 3.0_f64.to_radians()).ceil() as usize);
        }
        parts
    }

    /// Cost weight per spin for a pulse, accounting for repeated squaring of block pulses.
    pub fn pulse_cost(&self, rf: &Rf) -> usize {
        self.pulse_cost_for(rf, Lineshape::Lorentz)
    }

    pub fn pulse_cost_for(&self, rf: &Rf, lineshape: Lineshape) -> usize {
        let parts = self.parts_for(rf, lineshape);
        let threshold = if self.has_bound() { SQUARE_2POOL } else { SQUARE_1POOL };
        let per_sample = if parts >= threshold {
            (usize::BITS - parts.leading_zeros()) as usize * 2
        } else {
            parts
        };
        rf.b1.len().saturating_mul(per_sample)
    }
}

/// A pulse and its spectrum, from `TwoPool::super_lorentz`.
pub struct SuperLorentz<'a> {
    pools: &'a TwoPool,
    rf: &'a Rf,
    /// With the frequency of each sample; `None` without a bound pool.
    spectrum: Option<(Bands, Vec<f64>)>,
}

impl<'a> SuperLorentz<'a> {
    /// The pulse at one offset, for any transmit amplitude.
    pub fn at<const N: usize>(
        &self,
        offset: f64,
    ) -> impl Fn([State; N], f64) -> [State; N] + use<'a, N> {
        let (pools, rf) = (self.pools, self.rf);
        let mut absorption = Vec::new();
        if let Some((bands, freq)) = &self.spectrum {
            let mut last = Line::default();
            let bound_off = offset - pools.bound_freq_offset_hz;
            let ratio = bands.ratio(bound_off, pools.t2_bound);
            absorption =
                freq.iter().map(|f| ratio * last.at(f + bound_off, pools.t2_bound)).collect();
        }
        move |mut states, scale| {
            if !pools.has_bound() {
                return pools.pulse_states(states, rf, scale, offset);
            }
            if rf.b1.is_empty() {
                return states;
            }
            let parts = (rf.dt / 10e-6).ceil().max(1.0) as usize;
            let dt = rf.dt / parts as f64;
            let half = pools.stepper(dt / 2.0);
            // The bound pool has no coherent transverse magnetisation in the lineshape picture.
            for s in &mut states {
                s.bound[0] = 0.0;
                s.bound[1] = 0.0;
            }
            for (i, &(x, y)) in rf.b1.iter().enumerate() {
                let b1 = (x * scale, y * scale);
                let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
                let rate = PI * w1_sq * absorption[i];
                let sat = (-rate * dt).exp();
                let turn = bloch::rotation(b1, offset, dt);
                for _ in 0..parts {
                    for s in &mut states {
                        *s = half.apply(*s);
                        let w = s.water;
                        s.water = turn.map(|r| r[0] * w[0] + r[1] * w[1] + r[2] * w[2]);
                        s.bound[2] *= sat;
                        *s = half.apply(*s);
                    }
                }
            }
            states
        }
    }
}
