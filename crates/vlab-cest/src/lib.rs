//! Saturation spectra with any number of exchanging pools: the Bloch-McConnell equations for
//! water, solutes with their own chemical shift, and one bound pool.
//!
//! This follows the conventions of Pulseq-CEST (Herz 2021, 10.1002/mrm.28825), so that its library
//! of sequences and tissues can be used: one ADC event per offset, magnetisation that starts anew
//! after each, and a crusher that clears everything transverse. A full image acquisition with the
//! same pools goes through `compartment`.
//!
//! A pulse at frequency f is worked out in the frame that turns with f. There only its envelope
//! still changes. The same pulse at the same offset occurs dozens of times in a train, so its map
//! is made once. Before and after it, a turn about z goes between that frame and the fixed one.

#![forbid(unsafe_code)]

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::PI};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::C64;
use vlab_primitives::mt;
use vlab_pulseq::seq::saturation::{Envelope, Saturation, Step};

const TAU: f64 = 2.0 * PI;
/// The spectrum may change by this much, as a part of the equilibrium of water, when every shaped
/// pulse is cut twice as fine.
pub const TOLERANCE: f64 = 1e-5;
/// The same for the Metal solver against [`Prepared::at`], in single precision.
pub const METAL_TOLERANCE: f64 = 2e-3;
/// Pieces of a shaped pulse to start with, and the share of its energy that they must keep.
const PIECES: usize = 128;
const KEPT: f64 = 0.99;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Water {
    #[serde(default = "one")]
    pub fraction: f64,
    /// Relaxation rates in 1/s, here and below.
    pub r1: f64,
    pub r2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solute {
    pub name: String,
    /// Protons relative to water with `fraction` 1.
    pub fraction: f64,
    pub r1: f64,
    pub r2: f64,
    /// Exchange from this pool to water, in 1/s (used when `kinetics` is `None` or `Model` has no
    /// `ph`/`temp_k`).
    pub rate: f64,
    /// Chemical shift from water.
    pub ppm: f64,
    /// Optional 3-parameter pH/temperature exchange kinetics (overrides `rate` when `Model.ph` or
    /// `Model.temp_k` is provided).
    #[serde(default)]
    pub kinetics: Option<ExchangeKinetics>,
}

/// Typical human-brain macromolecular MT chemical-shift asymmetry relative to water (ppm;
/// Hua et al. 2007, MRM 58:786-793).
pub const MT_ASYMMETRY_PPM: f64 = -2.34;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Line {
    Lorentz,
    SuperLorentz,
    None,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bound {
    pub fraction: f64,
    pub r1: f64,
    /// In seconds.
    pub t2: f64,
    pub rate: f64,
    #[serde(default)]
    pub ppm: f64,
    pub lineshape: Line,
    /// Super-Lorentz only: closer than this many hertz to its centre the line keeps the value it
    /// has there, as in `mt` with `mt::CUTOFF_HZ`. Without it a cubic bridges the innermost 1 ppm,
    /// as in Pulseq-CEST. The two differ most between 1 ppm and 1 kHz.
    #[serde(default)]
    pub cutoff_hz: Option<f64>,
    /// When `true` (Super-Lorentz only), use the C1-smooth near-resonance regularisation shared
    /// with `vlab_primitives::mt::super_lorentzian_smooth` instead of the flat plateau or Pulseq-CEST
    /// cubic bridge.
    #[serde(default)]
    pub smooth_cutoff: bool,
}

/// Three-parameter acid/base/spontaneous pH and Arrhenius temperature exchange kinetics for
/// CEST labile protons (Zhou et al. 2003, Cai et al. 2012, Ward & Balaban 2000):
/// `k(pH, T) = (k0 + ka * 10^(-pH) + kb * 10^(pH - 7)) * exp((Ea / R) * (1/T0 - 1/T))`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeKinetics {
    /// Spontaneous pH-independent exchange rate at `ref_temp_k` (1/s).
    pub k0: f64,
    /// Acid-catalyzed coefficient at `ref_temp_k` (1/s, scaled by `10^(-pH)`).
    pub ka: f64,
    /// Base-catalyzed rate at pH 7.0 and `ref_temp_k` (1/s, scaled by `10^(pH - 7.0)`).
    pub kb: f64,
    /// Arrhenius activation energy in kJ/mol (typically 40-65 kJ/mol for amide/amine protons).
    pub ea_kj_mol: f64,
    /// Reference temperature in kelvin (typically `310.15 K` = 37 C).
    pub ref_temp_k: f64,
}

impl ExchangeKinetics {
    fn valid(&self) -> bool {
        [self.k0, self.ka, self.kb].iter().all(|k| k.is_finite() && *k >= 0.0)
            && self.ea_kj_mol.is_finite()
            && (250.0..=350.0).contains(&self.ref_temp_k)
    }

    /// Evaluate the exchange rate in `1/s` at tissue `ph` and absolute temperature `temp_k` (K).
    pub fn rate(&self, ph: f64, temp_k: f64) -> f64 {
        const R_KJ_MOL_K: f64 = 8.314_462_618e-3;
        let base = self.k0 + self.ka * 10.0_f64.powf(-ph) + self.kb * 10.0_f64.powf(ph - 7.0);
        let arrhenius = ((self.ea_kj_mol / R_KJ_MOL_K) * (1.0 / self.ref_temp_k - 1.0 / temp_k))
            .clamp(-40.0, 40.0)
            .exp();
        (base * arrhenius).max(0.0)
    }

    /// Back-bone amide protons (~3.5 ppm, base-catalyzed, ~30 s^-1 at pH 7.0, 37 C; Zhou 2003).
    pub const fn amide() -> Self {
        Self { k0: 1.0, ka: 0.0, kb: 29.0, ea_kj_mol: 55.0, ref_temp_k: 310.15 }
    }

    /// Glutamate amine protons (~3.0 ppm, ~2000 s^-1 at pH 7.0, 37 C; Cai 2012).
    pub const fn glutamate() -> Self {
        Self { k0: 50.0, ka: 1.0e8, kb: 1950.0, ea_kj_mol: 48.0, ref_temp_k: 310.15 }
    }

    /// Creatine guanidinium protons (~2.0 ppm, ~950 s^-1 at pH 7.0, 37 C; Goerke 2014).
    pub const fn creatine() -> Self {
        Self { k0: 20.0, ka: 1.0e7, kb: 930.0, ea_kj_mol: 52.0, ref_temp_k: 310.15 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub water: Water,
    #[serde(default)]
    pub solutes: Vec<Solute>,
    #[serde(default)]
    pub bound: Option<Bound>,
    /// In tesla.
    pub field: f64,
    #[serde(default = "gamma")]
    pub gamma_hz_per_t: f64,
    /// How far the Larmor frequency lies above the centre frequency.
    #[serde(default)]
    pub b0_ppm: f64,
    #[serde(default = "one")]
    pub relative_b1: f64,
    /// Start every measurement anew, with `start` times the equilibrium.
    #[serde(default = "yes")]
    pub reset: bool,
    #[serde(default = "one")]
    pub start: f64,
    /// Optional tissue pH (e.g. `7.0` healthy, `6.5` ischaemia/tumour) for solutes with
    /// [`ExchangeKinetics`].
    #[serde(default)]
    pub ph: Option<f64>,
    /// Optional absolute tissue temperature in kelvin (default `310.15 K` = 37 C when `ph` is set).
    #[serde(default)]
    pub temp_k: Option<f64>,
}

/// Apply post-saturation GRE/FLASH readout-train longitudinal attenuation to `mz_after_sat`:
/// returns the longitudinal magnetisation after `n_pulses` RF excitations of `flip_deg` spaced by
/// `tr_s` with water `t1_s` (normalised to equilibrium `M0 = 1`).
pub fn apply_readout_train(
    mz_after_sat: f64,
    t1_s: f64,
    tr_s: f64,
    flip_deg: f64,
    n_pulses: usize,
) -> f64 {
    if n_pulses == 0 || !(t1_s.is_finite() && t1_s > 0.0 && tr_s.is_finite() && tr_s > 0.0) {
        return mz_after_sat;
    }
    let e1 = (-tr_s / t1_s).exp();
    let c = flip_deg.to_radians().cos();
    let a = c * e1;
    let b = 1.0 - e1;
    let a_n = a.powi(n_pulses as i32);
    let steady = if (1.0 - a).abs() > 1e-12 { b / (1.0 - a) } else { 0.0 };
    a_n * mz_after_sat + (1.0 - a_n) * steady
}

fn one() -> f64 {
    1.0
}
fn yes() -> bool {
    true
}
fn gamma() -> f64 {
    GAMMA_HZ_PER_T
}

impl Model {
    pub fn validate(&self) -> Result<(), Error> {
        let wrong = |what: &str| Err(Kind::Usage.error(format!("pools: {what}")));
        let good = |v: f64| v.is_finite() && v > 0.0;
        let rate = |v: f64| v.is_finite() && v >= 0.0;
        if !(good(self.field) && good(self.gamma_hz_per_t) && rate(self.relative_b1)) {
            return wrong("field, gamma and relative B1 must be positive");
        }
        if !(self.b0_ppm.is_finite() && self.start.is_finite()) {
            return wrong("b0_ppm and start must be finite");
        }
        let w = &self.water;
        if !(good(w.fraction) && good(w.r1) && good(w.r2)) {
            return wrong("water needs a positive fraction, R1 and R2");
        }
        if let Some(ph) = self.ph
            && !(ph.is_finite() && (2.0..=12.0).contains(&ph))
        {
            return wrong("ph must lie in [2, 12]");
        }
        if let Some(tk) = self.temp_k
            && !(tk.is_finite() && (250.0..=350.0).contains(&tk))
        {
            return wrong("temp_k must lie in [250, 350] K");
        }
        for s in &self.solutes {
            if s.kinetics.is_some_and(|k| !k.valid()) {
                return wrong(&format!(
                    "the kinetics of '{}' need finite rates of zero or more and ref_temp_k in \
                     [250, 350] K",
                    s.name
                ));
            }
            let eff = self.effective_solute_rate(s);
            if !(rate(s.fraction) && good(s.r1) && good(s.r2) && rate(eff) && s.ppm.is_finite()) {
                return wrong(&format!("'{}' has an invalid value", s.name));
            }
        }
        if let Some(b) = &self.bound
            && !(rate(b.fraction) && good(b.r1) && good(b.t2) && rate(b.rate) && b.ppm.is_finite())
        {
            return wrong("the bound pool has an invalid value");
        }
        if let Some(b) = &self.bound
            && b.cutoff_hz.is_some_and(|hz| !good(hz) || b.lineshape != Line::SuperLorentz)
        {
            return wrong("cutoff_hz must be positive and belongs to a super-lorentz line");
        }
        if self.bound.is_some_and(|b| b.smooth_cutoff && b.lineshape != Line::SuperLorentz) {
            return wrong("smooth_cutoff belongs to a super-lorentz line");
        }
        Ok(())
    }

    /// Effective solute-to-water exchange rate (1/s), evaluating `s.kinetics` at `(ph, temp_k)`
    /// when supplied.
    pub fn effective_solute_rate(&self, s: &Solute) -> f64 {
        match (s.kinetics, self.ph, self.temp_k) {
            (Some(kin), Some(ph), temp_k) => kin.rate(ph, temp_k.unwrap_or(kin.ref_temp_k)),
            (Some(kin), None, Some(tk)) => kin.rate(7.0, tk),
            _ => s.rate,
        }
    }

    fn mhz(&self) -> f64 {
        self.gamma_hz_per_t * self.field * 1e-6
    }
}

impl Bound {
    /// Rate of saturation of a Lorentz pool is `omega1^2` times this, for a pulse at `hz` from its
    /// centre. The transverse part of the pool follows the envelope and decays with T2; the work of
    /// the pulse on it is the line averaged over the power spectrum of the pulse, without a spectrum.
    fn lorentz(&self, envelope: &Envelope, hz: f64) -> f64 {
        let (decay, turn) = (1.0 / self.t2, TAU * hz);
        let inverse = C64::new(decay, -turn).scale(1.0 / (decay * decay + turn * turn));
        let (mut m, mut work, mut energy) = (C64::ZERO, 0.0, 0.0);
        for &(b, phase, dt) in envelope {
            let b1 = C64::from_angle(phase).scale(b);
            let settled = b1.mul(inverse);
            let left = C64::from_angle(-turn * dt).scale((-decay * dt).exp());
            let away = m.sub(settled);
            let sum = settled.scale(dt).add(away.mul(C64::ONE.sub(left)).mul(inverse));
            work += b1.re * sum.re + b1.im * sum.im;
            energy += b * b * dt;
            m = settled.add(away.mul(left));
        }
        if energy > 0.0 { work / energy } else { 0.0 }
    }

    /// The same for the super-Lorentz line, averaged over `lines`: distances to the centre of the
    /// pool in Hz, by rising frequency, with their share of the power.
    ///
    /// The line has a pole at zero. Within 1 ppm Pulseq-CEST bridges it with a cubic, whose slope
    /// constant of 30 it calls empirical; the same is done here to read its tissues, unless
    /// `cutoff_hz` is given.
    fn super_lorentz(&self, lines: impl Iterator<Item = (f64, f64)> + Clone, mhz: f64) -> f64 {
        if self.smooth_cutoff {
            let fc = self.cutoff_hz.unwrap_or(mt::CUTOFF_HZ);
            let neg = mt::gather(lines.clone().filter(|v| v.0 < 0.0));
            let pos = mt::gather(lines.filter(|v| v.0 >= 0.0));
            return neg
                .iter()
                .chain(&pos)
                .map(|&(hz, p)| p * PI * mt::super_lorentzian_smooth(hz, self.t2, fc))
                .sum();
        }
        // The line is T2 times a function of `hz * T2`. Stretching the axis by `k` keeps the
        // argument above the frequency where `mt` stops following the line.
        let at = |hz: f64| {
            let ahz = hz.abs();
            if !(ahz > 0.0 && ahz.is_finite()) {
                return 0.0;
            }
            // Keep `hz * k` above 1024 Hz without overflowing `k` or underflowing `t2 / k`.
            let max_k = (self.t2 / (f64::MIN_POSITIVE * 1e6)).clamp(1.0, 1e150);
            let k = if ahz < 1024.0 {
                (1024.0 / ahz).min(max_k).max(1.0).log2().ceil().exp2().min(max_k)
            } else {
                1.0
            };
            PI * k * mt::tabled(hz * k, self.t2 / k)
        };
        let (near, far) = (100.0 / TAU + mhz, 300.0 / TAU + mhz);
        let y = at(near);
        let slope = 30.0 * (y - at(far));
        let bridge = |hz: f64| {
            let (a, b) = (TAU * near, TAU * hz);
            let c = (b + a + 1.0) / (2.0 * a + 1.0);
            y + slope * (c * c * c - 2.0 * c * c + c) - slope * (c * c * c - c * c)
        };
        let edge = self.cutoff_hz.unwrap_or(mhz);
        let inside = |v: &(f64, f64)| v.0.abs() < edge;
        let within = lines.clone().filter(inside);
        let middle: f64 = match self.cutoff_hz {
            Some(hz) => at(hz) * within.map(|v| v.1).sum::<f64>(),
            None => within.map(|(hz, p)| p * bridge(hz)).sum(),
        };
        // Gather negative and positive flanks separately so symmetric low-field lines never
        // cancel across zero into `hz == 0.0`.
        let neg = mt::gather(lines.clone().filter(|v| !inside(v) && v.0 < 0.0));
        let pos = mt::gather(lines.filter(|v| !inside(v) && v.0 > 0.0));
        middle
            + neg.iter().map(|&(hz, p)| p * at(hz)).sum::<f64>()
            + pos.iter().map(|&(hz, p)| p * at(hz)).sum::<f64>()
    }
}

/// A square matrix in one piece, row after row. The last column holds the constant part of a map.
#[derive(Clone)]
struct Mat {
    n: usize,
    v: Vec<f64>,
}

impl Mat {
    fn zero(n: usize) -> Self {
        Mat { n, v: vec![0.0; n * n] }
    }

    fn one(n: usize) -> Self {
        let mut m = Mat::zero(n);
        (0..n).for_each(|i| m.v[i * n + i] = 1.0);
        m
    }

    /// `self` after `o`.
    fn times_into(&self, o: &Mat, out: &mut Mat) {
        let n = self.n;
        out.v.fill(0.0);
        for (row, to) in self.v.chunks_exact(n).zip(out.v.chunks_exact_mut(n)) {
            for (&a, from) in row.iter().zip(o.v.chunks_exact(n)) {
                if a != 0.0 {
                    to.iter_mut().zip(from).for_each(|(t, f)| *t += a * f);
                }
            }
        }
    }

    fn apply_into(&self, x: &[f64], out: &mut [f64]) {
        for (to, row) in out.iter_mut().zip(self.v.chunks_exact(self.n)) {
            *to = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
    }
}

/// Room for one thread, so that the steps of a pulse allocate nothing.
struct Room {
    /// What to take the exponential of; `exp` scales it.
    a: Mat,
    a2: Mat,
    a3: Mat,
    a4: Mat,
    sum: Mat,
    spare: Mat,
    max_halvings: i32,
}

impl Room {
    fn new(n: usize) -> Self {
        Room {
            a: Mat::zero(n),
            a2: Mat::zero(n),
            a3: Mat::zero(n),
            a4: Mat::zero(n),
            sum: Mat::zero(n),
            spare: Mat::zero(n),
            max_halvings: 0,
        }
    }

    /// `sum` becomes exp(a * t) by scaling and squaring using 5-product Paterson-Stockmeyer
    /// degree-12 Taylor below norm 1/2 (first omitted term < 2^-13 / 13! = 2e-14).
    fn exp(&mut self, t: f64) {
        const INV_FAC: [f64; 13] = [
            1.0,
            1.0,
            1.0 / 2.0,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5_040.0,
            1.0 / 40_320.0,
            1.0 / 362_880.0,
            1.0 / 3_628_800.0,
            1.0 / 39_916_800.0,
            1.0 / 479_001_600.0,
        ];
        let Room { a, a2, a3, a4, sum, spare, max_halvings } = self;
        let n = a.n;
        if !t.is_finite() || a.v.iter().any(|v| !v.is_finite()) {
            sum.v.fill(f64::NAN);
            return;
        }
        let norm = (a.v.chunks_exact(n))
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
            * t.abs();
        // Squaring this often leaves no correct digit; the caller reports what is not finite.
        if !norm.is_finite() || norm > 1e12 {
            sum.v.fill(f64::NAN);
            return;
        }
        let halvings = if norm > 0.5 { (2.0 * norm).log2().ceil() as i32 } else { 0 };
        if halvings > *max_halvings {
            *max_halvings = halvings;
        }
        let h = t / f64::from(halvings).exp2();
        a.v.iter_mut().for_each(|v| *v *= h);
        // Paterson-Stockmeyer degree 12: 5 matrix products instead of 12 (2.4x fewer O(n^3) mults).
        // P12(A) = (I + c1 A + c2 A2 + c3 A3) + A4 * (c4 I + c5 A + c6 A2 + c7 A3
        //          + A4 * (c8 I + c9 A + c10 A2 + c11 A3 + c12 A4))
        a.times_into(a, a2);
        a2.times_into(a, a3);
        a2.times_into(a2, a4);
        let len = n * n;
        for idx in 0..len {
            spare.v[idx] = INV_FAC[9] * a.v[idx]
                + INV_FAC[10] * a2.v[idx]
                + INV_FAC[11] * a3.v[idx]
                + INV_FAC[12] * a4.v[idx];
        }
        for i in 0..n {
            spare.v[i * n + i] += INV_FAC[8];
        }
        a4.times_into(spare, sum);
        for idx in 0..len {
            sum.v[idx] += INV_FAC[5] * a.v[idx] + INV_FAC[6] * a2.v[idx] + INV_FAC[7] * a3.v[idx];
        }
        for i in 0..n {
            sum.v[i * n + i] += INV_FAC[4];
        }
        a4.times_into(sum, spare);
        for idx in 0..len {
            sum.v[idx] = spare.v[idx]
                + INV_FAC[1] * a.v[idx]
                + INV_FAC[2] * a2.v[idx]
                + INV_FAC[3] * a3.v[idx];
        }
        // Carry `E = exp(A) - I` through the squarings (`E <- 2E + E^2`) so slow R1 relaxation
        // next to fast chemical exchange / large off-resonance never cancels near `1.0`.
        for _ in 0..halvings {
            sum.times_into(sum, spare);
            for (dst, &sq) in sum.v.iter_mut().zip(&spare.v) {
                *dst = 2.0 * *dst + sq;
            }
        }
        for i in 0..n {
            sum.v[i * n + i] += 1.0;
        }
    }
}

/// Order of the state: x, y and z of water and each solute, z of the bound pool, and 1.
struct System<'a> {
    model: &'a Model,
    n: usize,
    /// Relaxation and exchange, and the turn of every pool about z in the fixed frame.
    free: Mat,
    b1: f64,
    /// Larmor frequency above the centre frequency, in Hz.
    b0: f64,
}

impl<'a> System<'a> {
    fn new(model: &'a Model, b1: f64, b0: f64) -> Self {
        let pools = 1 + model.solutes.len();
        let n = 3 * pools + 1 + usize::from(model.bound.is_some());
        let b0 = b0 + model.b0_ppm * model.mhz();
        let mut free = Mat::zero(n);
        let w = &model.water;
        let mut add = |i: usize, j: usize, v: f64| free.v[i * n + j] += v;
        for a in 0..3 {
            add(a, a, if a == 2 { -w.r1 } else { -w.r2 });
        }
        add(2, n - 1, w.r1 * w.fraction);
        let mut turn = |i: usize, hz: f64| {
            add(i, i + 1, -TAU * hz);
            add(i + 1, i, TAU * hz);
        };
        turn(0, b0);
        for (k, s) in model.solutes.iter().enumerate() {
            turn(3 * (k + 1), b0 + s.ppm * model.mhz());
        }
        for (k, s) in model.solutes.iter().enumerate() {
            let i = 3 * (k + 1);
            // Detailed balance: as much goes from water to the solute as comes back.
            let sr = model.effective_solute_rate(s);
            let back = sr * s.fraction / w.fraction;
            for a in 0..3 {
                add(i + a, i + a, -sr - if a == 2 { s.r1 } else { s.r2 });
                add(a, i + a, sr);
                add(i + a, a, back);
                add(a, a, -back);
            }
            add(i + 2, n - 1, s.r1 * s.fraction);
        }
        if let Some(b) = &model.bound {
            let i = 3 * pools;
            let back = b.rate * b.fraction / w.fraction;
            add(i, i, -b.rate - b.r1);
            add(2, i, b.rate);
            add(i, 2, back);
            add(2, 2, -back);
            add(i, n - 1, b.r1 * b.fraction);
        }
        System { model, n, free, b1: b1 * model.relative_b1, b0 }
    }

    fn start(&self) -> Vec<f64> {
        let m = self.model;
        let mut x = vec![0.0; self.n];
        x[2] = m.start * m.water.fraction;
        for (k, s) in m.solutes.iter().enumerate() {
            x[3 * (k + 1) + 2] = m.start * s.fraction;
        }
        if let Some(b) = &m.bound {
            x[self.n - 2] = m.start * b.fraction;
        }
        x[self.n - 1] = 1.0;
        x
    }

    /// The map of a pulse in its own frame, with phase zero at its start.
    fn pulse(&self, room: &mut Room, envelope: &Envelope, freq: f64, line: f64) -> Mat {
        let n = self.n;
        let pools = 1 + self.model.solutes.len();
        let mut frame = self.free.clone();
        for i in (0..3 * pools).step_by(3) {
            frame.v[i * n + i + 1] += TAU * freq;
            frame.v[(i + 1) * n + i] -= TAU * freq;
        }
        let mut all = Mat::one(n);
        for &(hz, phase, dt) in envelope {
            let m = &mut room.a;
            m.v.copy_from_slice(&frame.v);
            let w1 = TAU * hz * self.b1;
            let (s, c) = phase.sin_cos();
            // Phase 0 takes z to +y, as in `bloch`.
            for i in (0..3 * pools).step_by(3) {
                m.v[i * n + i + 2] -= w1 * s;
                m.v[(i + 1) * n + i + 2] += w1 * c;
                m.v[(i + 2) * n + i] += w1 * s;
                m.v[(i + 2) * n + i + 1] -= w1 * c;
            }
            if self.model.bound.is_some() {
                let i = n - 2;
                m.v[i * n + i] -= w1 * w1 * line;
            }
            room.exp(dt);
            room.sum.times_into(&all, &mut room.spare);
            std::mem::swap(&mut all, &mut room.spare);
        }
        all
    }

    /// Absorption by the bound pool from a pulse at `freq` with this envelope and power spectrum.
    fn absorption(&self, envelope: &Envelope, shares: &[(f64, f64)], freq: f64) -> f64 {
        self.model.bound.map_or(0.0, |b| {
            let mhz = self.model.mhz();
            let centre = freq - self.b0 - b.ppm * mhz;
            match b.lineshape {
                Line::None => 0.0,
                Line::Lorentz => b.lorentz(envelope, centre),
                Line::SuperLorentz => {
                    b.super_lorentz(shares.iter().map(|&(f, share)| (centre + f, share)), mhz)
                }
            }
        })
    }

    /// Clears everything transverse.
    fn clear(&self, x: &mut [f64]) {
        for p in x[..3 * (1 + self.model.solutes.len())].as_chunks_mut::<3>().0 {
            (p[0], p[1]) = (0.0, 0.0);
        }
    }

    fn turn(&self, x: &mut [f64], angle: f64) {
        let (s, c) = angle.sin_cos();
        for p in x[..3 * (1 + self.model.solutes.len())].as_chunks_mut::<3>().0 {
            (p[0], p[1]) = (c * p[0] - s * p[1], s * p[0] + c * p[1]);
        }
    }
}

/// Cuts a shaped pulse into at most `pieces` equal parts, each with the mean of its complex B1.
fn coarse(envelope: &Envelope, pieces: usize) -> Envelope {
    if envelope.len() <= pieces {
        return envelope.clone();
    }
    let total: f64 = envelope.iter().map(|r| r.2).sum();
    let step = total / pieces as f64;
    let mut sums = vec![(0.0, 0.0); pieces];
    let mut t = 0.0;
    for &(b, phase, dt) in envelope {
        let (sin_p, cos_p) = phase.sin_cos();
        let (bx, by) = (b * cos_p, b * sin_p);
        let (mut from, end) = (t, t + dt);
        while from < end - 1e-15 {
            let i = ((from / step + 1e-9) as usize).min(pieces - 1);
            let to = if i + 1 == pieces { end } else { end.min((i + 1) as f64 * step) };
            let seg = to - from;
            sums[i].0 += bx * seg;
            sums[i].1 += by * seg;
            from = to;
        }
        t = end;
    }
    sums.iter().map(|s| (s.0.hypot(s.1) / step, s.1.atan2(s.0), step)).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spectrum {
    /// Water at every readout, relative to its equilibrium.
    pub z: Vec<f64>,
    /// Transverse water at every readout; zero after a crusher.
    pub xy: Vec<(f64, f64)>,
    /// Largest change of `z` when shaped pulses were cut twice as fine; zero if none was cut.
    pub difference: f64,
    pub pieces: usize,
    /// Whether pulse-discretization refinement converged within `TOLERANCE`.
    pub converged: bool,
    /// Runtime discretization or matrix-exponential conditioning warnings.
    pub warnings: Vec<String>,
}

/// `b1` relative to nominal and `b0` in Hz, both on top of what the model holds.
pub fn spectrum(seq: &Saturation, model: &Model, b1: f64, b0: f64) -> Result<Spectrum, Error> {
    Prepared::new(seq, model)?.at(b1, b0)
}

/// A sequence and a tissue with what does not depend on B1 and B0.
pub struct Prepared<'a> {
    seq: &'a Saturation,
    model: &'a Model,
    /// The power spectrum of every envelope, for a super-Lorentz pool.
    spectra: Vec<Vec<(f64, f64)>>,
    /// Pieces to start with, and the most samples of any pulse.
    pieces: usize,
    shaped: usize,
}

impl<'a> Prepared<'a> {
    pub fn new(seq: &'a Saturation, model: &'a Model) -> Result<Self, Error> {
        model.validate()?;
        let wide = model.bound.filter(|b| b.lineshape == Line::SuperLorentz);
        let spectra = (seq.envelopes.par_iter())
            .map(|e| {
                let Some(b) = wide else { return vec![(0.0, 1.0)] };
                let pulse: Vec<_> =
                    e.iter().map(|&(b, p, dt)| (b * p.cos(), b * p.sin(), dt)).collect();
                mt::power_spectrum(&pulse, b.t2)
            })
            .collect();
        let shaped = seq.envelopes.iter().map(Vec::len).max().unwrap_or(0);
        // A band whose period fits in a piece has mean zero, with twice as many pieces as well.
        let energy = |e: &Envelope| e.iter().map(|r| r.0 * r.0 * r.2).sum::<f64>();
        let mut pieces = PIECES;
        while pieces < shaped
            && (seq.envelopes.iter()).any(|e| energy(&coarse(e, pieces)) < KEPT * energy(e))
        {
            pieces *= 2;
        }
        Ok(Prepared { seq, model, spectra, pieces, shaped })
    }

    /// `b1` relative to nominal and `b0` in Hz, both on top of what the model holds.
    pub fn at(&self, b1: f64, b0: f64) -> Result<Spectrum, Error> {
        if !(b1.is_finite() && b1 >= 0.0 && b0.is_finite()) {
            return Err(Kind::Usage.error("B1 must be zero or more, and B0 finite"));
        }
        let (seq, system) = (self.seq, System::new(self.model, b1, b0));
        let (waits, wait_halvings) = waits(seq, &system);
        let lines = lines(seq, &system, &self.spectra);
        let mut pieces = self.pieces;
        let mut last = run(seq, &system, &waits, &lines, pieces, wait_halvings)?;
        if pieces >= self.shaped && self.pieces > PIECES && self.shaped >= 2 {
            // Energy pre-refinement already jumped all the way to the raw Pulseq sample count;
            // compare against half resolution so an aliased Nyquist waveform cannot report 0.0.
            let half = run(seq, &system, &waits, &lines, self.shaped / 2, wait_halvings)?;
            let gap = |(a, b): (&f64, &f64)| (a - b).abs();
            last.difference = last.z.iter().zip(&half.z).map(gap).fold(0.0, f64::max);
        }
        while pieces < self.shaped {
            pieces *= 2;
            let mut next = run(seq, &system, &waits, &lines, pieces, wait_halvings)?;
            let gap = |(a, b): (&f64, &f64)| (a - b).abs();
            next.difference = next.z.iter().zip(&last.z).map(gap).fold(0.0, f64::max);
            next.pieces = pieces.min(self.shaped);
            last = next;
            if last.difference <= TOLERANCE {
                break;
            }
        }
        let conditioning_ok = last.warnings.is_empty();
        // When refinement reaches every sample of the input Pulseq envelope, accept small
        // residual steps (<= 10 * TOLERANCE) as exact to the input raster, but flag and refuse
        // larger jumps that indicate an undersampled/aliased input RF waveform.
        let limit = if last.pieces >= self.shaped { 10.0 * TOLERANCE } else { TOLERANCE };
        last.converged = conditioning_ok && last.difference <= limit;
        if last.difference > limit {
            last.warnings.push(format!(
                "CEST pulse refinement did not reach tolerance {:.1e} (difference {:.2e} at {} pieces)",
                limit, last.difference, last.pieces
            ));
        }
        Ok(last)
    }

    /// Evaluate a batch of `(b1_rel, b0_hz)` saturation spectra on Apple Silicon Metal GPU
    /// (`--features metal`). Supports water plus up to 5 exchanging solute pools (single precision).
    /// The point with the strongest pulses is worked out by [`Prepared::at`] as well: its distance
    /// is `difference` of every spectrum, and up to [`METAL_TOLERANCE`] they count as converged.
    pub fn at_batch_metal(&self, points: &[(f64, f64)]) -> Result<Vec<Spectrum>, Error> {
        use vlab_metal::{
            CestCellGpuC, CestEventGpuC, CestGpuParamsC, CestPoolGpuC, cest_multipool_gpu,
        };
        if !vlab_metal::is_available() {
            return Err(Kind::Refused
                .error("build vlab with `--features metal` on macOS for Metal GPU CEST"));
        }
        if self.model.bound.is_some() {
            return Err(Kind::Refused.error(
                "Metal CEST multi-pool solver covers water + up to 5 solute pools without a semi-solid bound pool; omit --metal",
            ));
        }
        if !self.model.reset || (self.model.start - 1.0).abs() > 1e-12 {
            return Err(Kind::Refused.error(
                "Metal CEST multi-pool solver requires reset=true and start=1.0; omit --metal",
            ));
        }
        let n_pools = 1 + self.model.solutes.len();
        if n_pools > 6 {
            return Err(Kind::Refused.error(
                "Metal CEST multi-pool solver supports at most 6 pools (water + 5 solutes); omit --metal",
            ));
        }
        for &(b1, b0) in points {
            if !(b1.is_finite() && b1 >= 0.0 && b0.is_finite()) {
                return Err(Kind::Usage.error("B1 must be zero or more, and B0 finite"));
            }
        }
        let mhz = self.model.mhz();
        let gamma_hz_per_t = self.model.gamma_hz_per_t;
        let gamma_rad_s_t = (gamma_hz_per_t * TAU) as f32;
        let w_frac = self.model.water.fraction.max(1e-12);
        let mut gpu_pools = Vec::with_capacity(n_pools);
        gpu_pools.push(CestPoolGpuC {
            r1: self.model.water.r1 as f32,
            r2: self.model.water.r2 as f32,
            dw_hz: 0.0,
            m0: w_frac as f32,
            k_to_water: 0.0,
            k_from_water: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
        });
        for s in &self.model.solutes {
            let k_sw = self.model.effective_solute_rate(s);
            let k_ws = k_sw * (s.fraction / w_frac);
            gpu_pools.push(CestPoolGpuC {
                r1: s.r1 as f32,
                r2: s.r2 as f32,
                dw_hz: (s.ppm * mhz) as f32,
                m0: s.fraction as f32,
                k_to_water: k_sw as f32,
                k_from_water: k_ws as f32,
                _pad0: 0.0,
                _pad1: 0.0,
            });
        }

        // Partition `Saturation.steps` into independent readout segments (magnetization resets to
        // equilibrium after every ADC readout, matching Pulseq-CEST).
        let cut: Vec<Envelope> =
            self.seq.envelopes.iter().map(|e| coarse(e, self.pieces)).collect();
        let mut segments: Vec<(Vec<CestEventGpuC>, Vec<[f32; 2]>)> = Vec::new();
        let mut cur_ev: Vec<CestEventGpuC> = Vec::new();
        let mut cur_rf: Vec<[f32; 2]> = Vec::new();
        let mut pending_crush = false;
        let push_wait = |ev: &mut Vec<CestEventGpuC>, dt: f64, crush: &mut bool| {
            if dt > 0.0 || *crush {
                ev.push(CestEventGpuC {
                    kind: 0,
                    u0: u32::from(*crush),
                    u1: 0,
                    _pad: 0,
                    a: [dt as f32, 0.0, 0.0, 0.0],
                });
                *crush = false;
            }
        };
        for step in &self.seq.steps {
            match *step {
                Step::Wait(t) => push_wait(&mut cur_ev, t, &mut pending_crush),
                Step::Crush(t) => {
                    pending_crush = true;
                    push_wait(&mut cur_ev, t, &mut pending_crush);
                }
                Step::Pulse { envelope, freq, phase, before, after } => {
                    if before > 0.0 || pending_crush {
                        push_wait(&mut cur_ev, before, &mut pending_crush);
                    }
                    let env = &cut[envelope];
                    if !env.is_empty() {
                        // Subdivide any sample longer than 100 us so Strang splitting + exchange stays accurate.
                        let max_dt = 1e-4;
                        let mut i = 0;
                        while i < env.len() {
                            let (hz0, ph0, dt0) = env[i];
                            let n_sub = ((dt0 / max_dt).ceil() as usize).max(1);
                            let sub_dt = dt0 / n_sub as f64;
                            let off = cur_rf.len() as u32;
                            if n_sub > 1 {
                                let amp_t = hz0 / gamma_hz_per_t;
                                let tot = ph0 + phase;
                                let b = [(amp_t * tot.cos()) as f32, (amp_t * tot.sin()) as f32];
                                for _ in 0..n_sub {
                                    cur_rf.push(b);
                                }
                                cur_ev.push(CestEventGpuC {
                                    kind: 1,
                                    u0: off,
                                    u1: n_sub as u32,
                                    _pad: 0,
                                    a: [sub_dt as f32, freq as f32, 0.0, 0.0],
                                });
                                i += 1;
                            } else {
                                // Batch consecutive samples with matching dt0.
                                let start = i;
                                while i < env.len() && (env[i].2 - dt0).abs() <= 1e-12 {
                                    let (hz, ph, _) = env[i];
                                    let amp_t = hz / gamma_hz_per_t;
                                    let tot = ph + phase;
                                    cur_rf.push([
                                        (amp_t * tot.cos()) as f32,
                                        (amp_t * tot.sin()) as f32,
                                    ]);
                                    i += 1;
                                }
                                cur_ev.push(CestEventGpuC {
                                    kind: 1,
                                    u0: off,
                                    u1: (i - start) as u32,
                                    _pad: 0,
                                    a: [dt0 as f32, freq as f32, 0.0, 0.0],
                                });
                            }
                        }
                    }
                    if after > 0.0 {
                        push_wait(&mut cur_ev, after, &mut pending_crush);
                    }
                }
                Step::Adc { .. } => {
                    if pending_crush {
                        push_wait(&mut cur_ev, 0.0, &mut pending_crush);
                    }
                    segments.push((std::mem::take(&mut cur_ev), std::mem::take(&mut cur_rf)));
                }
            }
        }

        let n_seg = segments.len();
        let n_pts = points.len();
        let mut spectra: Vec<Spectrum> = points
            .iter()
            .map(|_| Spectrum {
                z: vec![0.0; n_seg],
                xy: vec![(0.0, 0.0); n_seg],
                difference: f64::INFINITY,
                pieces: self.pieces,
                converged: false,
                warnings: Vec::new(),
            })
            .collect();

        let base_b0_hz = self.model.b0_ppm * mhz;

        // Batch readout segments that share identical wait/pulse structure and RF waveforms
        // differing only in a single per-segment RF carrier frequency into ONE GPU dispatch via
        // `CestCellGpuC::rf_freq_hz` (cutting command-buffer launches by ~N_offsets x!).
        let seg_template = |events: &[CestEventGpuC]| -> Option<(Vec<CestEventGpuC>, f32)> {
            let mut common_freq: Option<f32> = None;
            let mut tmpl = Vec::with_capacity(events.len());
            for &ev in events {
                let mut e = ev;
                if ev.kind == 1 {
                    match common_freq {
                        None => common_freq = Some(ev.a[1]),
                        Some(f) if (f - ev.a[1]).abs() <= 1e-6 => {}
                        Some(_) => return None,
                    }
                    e.a[1] = 0.0;
                }
                tmpl.push(e);
            }
            Some((tmpl, common_freq.unwrap_or(0.0)))
        };

        let mut handled = vec![false; n_seg];
        for s0 in 0..n_seg {
            if handled[s0] {
                continue;
            }
            if let Some((tmpl0, f0)) = seg_template(&segments[s0].0) {
                let rf0 = &segments[s0].1;
                let mut group: Vec<(usize, f32)> = vec![(s0, f0)];
                handled[s0] = true;
                for s1 in (s0 + 1)..n_seg {
                    if handled[s1] || segments[s1].1.len() != rf0.len() {
                        continue;
                    }
                    if let Some((tmpl1, f1)) = seg_template(&segments[s1].0)
                        && tmpl1.len() == tmpl0.len()
                        && tmpl1.iter().zip(&tmpl0).all(|(a, b)| {
                            a.kind == b.kind
                                && a.u0 == b.u0
                                && a.u1 == b.u1
                                && a.a[0].to_bits() == b.a[0].to_bits()
                        })
                        && segments[s1].1.iter().zip(rf0).all(|(a, b)| {
                            a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits()
                        })
                    {
                        group.push((s1, f1));
                        handled[s1] = true;
                    }
                }
                let mut batch_cells = Vec::with_capacity(n_pts * group.len());
                for &(_, seg_freq) in &group {
                    for &(b1, b0) in points {
                        batch_cells.push(CestCellGpuC {
                            b1_scale: (b1 * self.model.relative_b1) as f32,
                            b0_hz: (b0 + base_b0_hz) as f32,
                            rf_freq_hz: seg_freq,
                            _pad: 0.0,
                        });
                    }
                }
                let params = CestGpuParamsC {
                    n_cells: batch_cells.len() as u32,
                    n_pools: gpu_pools.len() as u32,
                    n_events: tmpl0.len() as u32,
                    sub_steps: 2,
                    gamma_rad_s_t,
                };
                let out = cest_multipool_gpu(&params, &gpu_pools, &tmpl0, rf0, &batch_cells)?;
                for (gi, &(seg_idx, _)) in group.iter().enumerate() {
                    let slice = &out[gi * n_pts..(gi + 1) * n_pts];
                    for (spec, row) in spectra.iter_mut().zip(slice) {
                        spec.z[seg_idx] = row[2] / w_frac;
                        spec.xy[seg_idx] = (row[0] / w_frac, row[1] / w_frac);
                    }
                }
            } else {
                handled[s0] = true;
                let (events, rf_b1) = &segments[s0];
                let cells: Vec<CestCellGpuC> = points
                    .iter()
                    .map(|&(b1, b0)| CestCellGpuC {
                        b1_scale: (b1 * self.model.relative_b1) as f32,
                        b0_hz: (b0 + base_b0_hz) as f32,
                        rf_freq_hz: 0.0,
                        _pad: 0.0,
                    })
                    .collect();
                let params = CestGpuParamsC {
                    n_cells: cells.len() as u32,
                    n_pools: gpu_pools.len() as u32,
                    n_events: events.len() as u32,
                    sub_steps: 2,
                    gamma_rad_s_t,
                };
                let out = cest_multipool_gpu(&params, &gpu_pools, events, rf_b1, &cells)?;
                for (spec, row) in spectra.iter_mut().zip(out) {
                    spec.z[s0] = row[2] / w_frac;
                    spec.xy[s0] = (row[0] / w_frac, row[1] / w_frac);
                }
            }
        }
        self.check_metal(points, &mut spectra)?;
        Ok(spectra)
    }
}

impl Prepared<'_> {
    /// Hold the spectra of the Metal solver against the solver in double precision at one point.
    fn check_metal(&self, points: &[(f64, f64)], spectra: &mut [Spectrum]) -> Result<(), Error> {
        let strongest = |a: &(usize, &(f64, f64)), b: &(usize, &(f64, f64))| {
            a.1.0.total_cmp(&b.1.0).then(a.1.1.abs().total_cmp(&b.1.1.abs()))
        };
        let Some((at, &(b1, b0))) = points.iter().enumerate().max_by(strongest) else {
            return Ok(());
        };
        let exact = self.at(b1, b0)?;
        let gap = |(a, b): (&f64, &f64)| (a - b).abs();
        // `f64::max` drops a value that is not a number.
        let off = |s: &Spectrum| s.z.iter().any(|z| !z.is_finite());
        let difference = if off(&spectra[at]) {
            f64::INFINITY
        } else {
            spectra[at].z.iter().zip(&exact.z).map(gap).fold(0.0, f64::max)
        };
        let mut warnings = exact.warnings.clone();
        if difference > METAL_TOLERANCE {
            warnings.push(format!(
                "Metal CEST lies {difference:.2e} from the solution in double precision at \
                 b1 = {b1}, b0 = {b0} Hz, more than {METAL_TOLERANCE:.0e}; omit --metal"
            ));
        } else if points.len() > 1 {
            warnings.push(format!(
                "Metal CEST was compared with the solution in double precision at one point only: \
                 b1 = {b1}, b0 = {b0} Hz"
            ));
        }
        for s in spectra {
            s.difference = difference;
            s.converged = exact.converged && difference <= METAL_TOLERANCE && !off(s);
            s.warnings.clone_from(&warnings);
        }
        Ok(())
    }
}

/// The map of every distinct time without a pulse, by the bits of that time, plus max squarings.
fn waits(seq: &Saturation, system: &System) -> (BTreeMap<u64, Mat>, i32) {
    let mut times: Vec<u64> = (seq.steps.iter())
        .flat_map(|step| match *step {
            Step::Wait(t) | Step::Crush(t) => [t, 0.0],
            Step::Pulse { before, after, .. } => [before, after],
            Step::Adc { after, .. } => [after, 0.0],
        })
        .filter(|&t| t > 0.0)
        .map(f64::to_bits)
        .collect();
    times.sort_unstable();
    times.dedup();
    let entries: Vec<(u64, Mat, i32)> = (times.into_par_iter())
        .map_init(
            || Room::new(system.n),
            |room, t| {
                room.max_halvings = 0;
                room.a.v.copy_from_slice(&system.free.v);
                room.exp(f64::from_bits(t));
                (t, room.sum.clone(), room.max_halvings)
            },
        )
        .collect();
    let mut max_h = 0i32;
    let mut map = BTreeMap::new();
    for (t, mat, h) in entries {
        max_h = max_h.max(h);
        map.insert(t, mat);
    }
    (map, max_h)
}

/// Absorption by the bound pool for every distinct envelope and frequency.
fn lines(
    seq: &Saturation,
    system: &System,
    spectra: &[Vec<(f64, f64)>],
) -> BTreeMap<(usize, u64), f64> {
    let mut keys: Vec<(usize, u64)> = (seq.steps.iter())
        .filter_map(|step| match *step {
            Step::Pulse { envelope, freq, .. } => Some((envelope, freq.to_bits())),
            _ => None,
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    (keys.into_par_iter())
        .map(|(e, freq)| {
            ((e, freq), system.absorption(&seq.envelopes[e], &spectra[e], f64::from_bits(freq)))
        })
        .collect()
}

fn step_with(map: &Mat, x: &mut Vec<f64>, spare: &mut Vec<f64>) {
    map.apply_into(x, spare);
    std::mem::swap(x, spare);
}

fn run(
    seq: &Saturation,
    system: &System,
    waits: &BTreeMap<u64, Mat>,
    lines: &BTreeMap<(usize, u64), f64>,
    pieces: usize,
    wait_halvings: i32,
) -> Result<Spectrum, Error> {
    let cut: Vec<Envelope> = seq.envelopes.iter().map(|e| coarse(e, pieces)).collect();
    let lengths: Vec<f64> = cut.iter().map(|e| e.iter().map(|r| r.2).sum()).collect();
    let pulse_entries: Vec<((usize, u64), Mat, i32)> = (lines.par_iter())
        .map_init(
            || Room::new(system.n),
            |room, (&(e, freq), &line)| {
                room.max_halvings = 0;
                let mat = system.pulse(room, &cut[e], f64::from_bits(freq), line);
                ((e, freq), mat, room.max_halvings)
            },
        )
        .collect();
    let mut max_halvings = wait_halvings;
    let mut pulses: BTreeMap<(usize, u64), Mat> = BTreeMap::new();
    for (k, mat, h) in pulse_entries {
        max_halvings = max_halvings.max(h);
        pulses.insert(k, mat);
    }

    let mut x = system.start();
    let mut spare = x.clone();
    let (mut z, mut xy) = (Vec::new(), Vec::new());
    let full = system.model.water.fraction;
    let free = |x: &mut Vec<f64>, spare: &mut Vec<f64>, t: f64| {
        if t > 0.0 {
            step_with(&waits[&t.to_bits()], x, spare);
        }
    };
    for step in &seq.steps {
        match *step {
            Step::Wait(t) => free(&mut x, &mut spare, t),
            Step::Crush(t) => {
                free(&mut x, &mut spare, t);
                system.clear(&mut x);
            }
            Step::Pulse { envelope, freq, phase, before, after } => {
                free(&mut x, &mut spare, before);
                system.turn(&mut x, -phase);
                step_with(&pulses[&(envelope, freq.to_bits())], &mut x, &mut spare);
                system.turn(&mut x, phase + TAU * (freq * lengths[envelope]).fract());
                free(&mut x, &mut spare, after);
            }
            Step::Adc { after, crush } => {
                z.push(x[2] / full);
                xy.push((x[0] / full, x[1] / full));
                if system.model.reset {
                    x = system.start();
                } else {
                    free(&mut x, &mut spare, after);
                    if crush {
                        system.clear(&mut x);
                    }
                }
            }
        }
    }
    if !z.iter().all(|v| v.is_finite())
        || !xy.iter().all(|(re, im)| re.is_finite() && im.is_finite())
    {
        return Err(Kind::Unsettled.error("the saturation spectrum is not finite"));
    }
    let Model { water, solutes, bound, .. } = system.model;
    let stored = bound.as_ref().map_or(0.0, |b| b.rate * b.fraction / water.fraction);
    let bounded = bloch::stays_in_sphere(water.r1, water.r2, stored)
        && solutes.iter().all(|s| bloch::stays_in_sphere(s.r1, s.r2, 0.0));
    if bounded {
        let m_bound = system.model.start.abs().max(1.0) * (1.0 + 1e-3) + 1e-6;
        for (k, (&zv, &(xr, xi))) in z.iter().zip(&xy).enumerate() {
            let mag = xr.hypot(xi).hypot(zv);
            if mag > m_bound {
                return Err(Kind::Unsettled.error(format!(
                    "CEST water magnetization at readout {k} violated physical bound (|M|={mag:.6} > {m_bound:.4})"
                )));
            }
        }
    }
    let mut warnings = Vec::new();
    if max_halvings > 30 {
        warnings.push(format!(
            "CEST matrix exponential required {max_halvings} squarings (> 30); accuracy may degrade for extreme rates or long steps"
        ));
    }
    Ok(Spectrum { z, xy, difference: 0.0, pieces, converged: true, warnings })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tissue(bound: Option<Bound>) -> Model {
        let amide = Solute {
            name: "amide".into(),
            fraction: 1e-3,
            r1: 1.0,
            r2: 66.0,
            rate: 50.0,
            ppm: 3.5,
            kinetics: None,
        };
        Model {
            water: Water { fraction: 1.0, r1: 0.5, r2: 20.0 },
            solutes: vec![amide],
            bound,
            field: 7.0,
            gamma_hz_per_t: GAMMA_HZ_PER_T,
            b0_ppm: 0.0,
            relative_b1: 1.0,
            reset: true,
            start: 1.0,
            ph: None,
            temp_k: None,
        }
    }

    fn macromolecules(lineshape: Line) -> Option<Bound> {
        Some(Bound {
            fraction: 0.1,
            r1: 1.0,
            t2: 10e-6,
            rate: 30.0,
            ppm: 0.0,
            lineshape,
            cutoff_hz: None,
            smooth_cutoff: false,
        })
    }

    /// A pulse with bands at `band` Hz on both sides, in steps of `dt`, and one readout.
    fn two_bands(length: f64, band: f64, dt: f64) -> Saturation {
        let n = (length / dt).round() as usize;
        let envelope = (0..n)
            .map(|i| 120.0 * (TAU * band * (i as f64 + 0.5) * dt).cos())
            .map(|b| (b.abs(), if b < 0.0 { PI } else { 0.0 }, dt))
            .collect();
        let pulse = Step::Pulse { envelope: 0, freq: 0.0, phase: 0.0, before: 0.0, after: 0.0 };
        Saturation {
            definitions: BTreeMap::new(),
            signature: None,
            envelopes: vec![envelope],
            steps: vec![pulse, Step::Adc { after: 0.0, crush: false }],
        }
    }

    /// Water after the pulse from turns and Euler steps of 1 us, with `line` for the bound pool.
    fn stepped(seq: &Saturation, m: &Model, line: f64) -> f64 {
        const DT: f64 = 1e-6;
        let s = &m.solutes[0];
        let (shift, back) = (TAU * s.ppm * m.mhz() * DT / 2.0, s.rate * s.fraction);
        let (rate, size) = m.bound.map_or((0.0, 0.0), |b| (b.rate, b.fraction));
        let nutate = |v: &mut [f64; 3], (sin, cos): (f64, f64)| {
            (v[1], v[2]) = (v[1] * cos - v[2] * sin, v[1] * sin + v[2] * cos);
        };
        let precess = |v: &mut [f64; 3]| {
            let (sin, cos) = shift.sin_cos();
            (v[0], v[1]) = (v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos);
        };
        let (mut a, mut c, mut z) = ([0.0, 0.0, 1.0], [0.0, 0.0, s.fraction], size);
        for &(b, phase, dt) in &seq.envelopes[0] {
            let w = TAU * b * phase.cos();
            let half = (w * DT / 2.0).sin_cos();
            for _ in 0..(dt / DT).round() as usize {
                nutate(&mut a, half);
                precess(&mut c);
                nutate(&mut c, half);
                let (was, had) = (a, c);
                for q in 0..3 {
                    let (ra, rc) = if q == 2 { (m.water.r1, s.r1) } else { (m.water.r2, s.r2) };
                    let rest = f64::from(u8::from(q == 2));
                    let over = s.rate * had[q] - back * was[q];
                    a[q] += DT * (over - ra * (was[q] - rest));
                    c[q] += DT * (-over - rc * (had[q] - rest * s.fraction));
                }
                let over = rate * z - rate * size * was[2];
                a[2] += DT * over;
                z -= DT * (over + (z - size) + w * w * line * z);
                nutate(&mut a, half);
                nutate(&mut c, half);
                precess(&mut c);
            }
        }
        a[2]
    }

    #[test]
    fn settings_without_effect_and_impossible_kinetics_are_refused() {
        let smooth = |lineshape| {
            let bound = macromolecules(lineshape).map(|b| Bound { smooth_cutoff: true, ..b });
            tissue(bound).validate()
        };
        assert!(smooth(Line::SuperLorentz).is_ok());
        assert!(smooth(Line::Lorentz).is_err() && smooth(Line::None).is_err());
        let with = |kinetics: ExchangeKinetics| {
            let mut model = tissue(None);
            (model.ph, model.solutes[0].kinetics) = (Some(7.0), Some(kinetics));
            model.validate()
        };
        let amide = ExchangeKinetics::amide();
        assert!(with(amide).is_ok());
        // Rates below zero were clamped, and a temperature of zero gave the largest rate there is.
        assert!(with(ExchangeKinetics { ka: -1e8, ..amide }).is_err());
        assert!(with(ExchangeKinetics { ea_kj_mol: f64::NAN, ..amide }).is_err());
        assert!(with(ExchangeKinetics { ref_temp_k: 0.0, ..amide }).is_err());
    }

    #[test]
    fn bands_that_fit_in_the_pieces_are_not_averaged_away() {
        // 1280 Hz has ten periods per piece at 128 pieces, and 1043 Hz no whole number.
        for (length, band) in [(0.1, 1280.0), (0.1, 1043.0), (0.128, 2000.0), (0.064, 4000.0)] {
            let seq = two_bands(length, band, 5e-6);
            for bound in [None, macromolecules(Line::Lorentz)] {
                let m = tissue(bound);
                // The pool takes power where the bands are, and steps of 5 us leave this part there.
                let x = PI * band * 5e-6;
                let line = bound.map_or(0.0, |b| {
                    (x.sin() / x).powi(2) * b.t2 / (1.0 + (TAU * band * b.t2).powi(2))
                });
                let right = stepped(&seq, &m, line);
                let got = spectrum(&seq, &m, 1.0, 0.0).unwrap();
                assert!((got.z[0] - right).abs() < 3e-5, "{band} Hz: {} and {right}", got.z[0]);
                assert!(right < 0.9995 && got.pieces <= seq.envelopes[0].len());
            }
        }
    }

    #[test]
    fn bands_far_out_are_found_in_a_long_pulse() {
        let m = tissue(macromolecules(Line::SuperLorentz));
        for length in [0.1, 0.6] {
            let seq = two_bands(length, 5000.0, 1e-5);
            // Steps of 10 us leave this part of the power in the bands.
            let stairs = ((PI * 0.05).sin() / (PI * 0.05)).powi(2);
            let line =
                stairs * m.bound.unwrap().super_lorentz([(5000.0, 1.0)].into_iter(), m.mhz());
            let right = stepped(&seq, &m, line);
            let got = spectrum(&seq, &m, 1.0, 0.0).unwrap().z[0];
            assert!((got - right).abs() < 1e-4, "{length} s: {got} against {right}");
        }
    }
}
