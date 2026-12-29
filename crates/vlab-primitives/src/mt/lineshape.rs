//! Super-Lorentzian bound-pool absorption lineshape, derivative, and multi-band power spectra.

use super::*;
use crate::fft::fft_1d;
use std::{
    cell::RefCell,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

/// Offset in Hz below which every route through `mt` holds the super-Lorentzian at its value here,
/// because the line has a pole at zero. `cest` bridges the innermost 1 ppm instead, unless its bound
/// pool gives `cutoff_hz`.
pub const CUTOFF_HZ: f64 = 1000.0;
static NEXT_BANDS_ID: AtomicU64 = AtomicU64::new(1);

/// One entry is enough for a block pulse or a sweep inside the cutoff.
#[derive(Clone, Copy, Default)]
pub struct Line {
    last: Option<(f64, f64, f64)>,
}

impl Line {
    pub fn at(&mut self, delta_f: f64, t2_bound: f64) -> f64 {
        let f = delta_f.abs().max(CUTOFF_HZ);
        if let Some((prev, t, value)) = self.last
            && f == prev
            && t.to_bits() == t2_bound.to_bits()
        {
            return value;
        }
        let value = tabled(f, t2_bound);
        self.last = Some((f, t2_bound, value));
        value
    }
}

/// Where the power of a pulse lies: frequency from its carrier in Hz and share of the energy, by
/// rising frequency. `pulse` holds constant stretches: complex B1 and duration.
///
/// A pulse of 0.2 ms covers kilohertz, and two bands at once cancel at the carrier. Steps of half
/// the inverse duration hold the whole energy (Parseval), also for a block pulse. The 100 Hz grid keeps them
/// narrow beside the peak of the line. The sum stops at `REST`, or where the line of a pool with
/// this `t2` has ended. The outermost frequencies stand for what lies beyond.
pub fn power_spectrum(pulse: &[(f64, f64, f64)], t2: f64) -> Vec<(f64, f64)> {
    spectrum_at_step(pulse, t2, 100.)
}

fn spectrum_at_step(pulse: &[(f64, f64, f64)], t2: f64, step_hz: f64) -> Vec<(f64, f64)> {
    const REST: f64 = 1e-5;
    const MOST: usize = 1 << 18;
    /// Up to this many stretches a plain sum is cheap enough.
    const FEW: usize = 64;
    let energy: f64 = pulse.iter().map(|&(x, y, dt)| (x * x + y * y) * dt).sum();
    let length: f64 = pulse.iter().map(|v| v.2).sum();
    if !(energy > 0.0 && energy.is_finite() && length > 0.0 && length.is_finite()) {
        return vec![(0.0, 1.0)];
    }
    let cells = cells(pulse, length, FEW);
    let pulse = cells.as_deref().unwrap_or(pulse);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
    if pulse.len() <= FEW {
        let step = (0.5 / length).min(step_hz);
        return shares(step, (1.0 / (t2 * step)).ceil().min(MOST as f64) as usize, REST, |k| {
            let f = k as f64 * step;
            let (mut re, mut im, mut t) = (0.0, 0.0, 0.0);
            for &(x, y, dt) in pulse {
                let size = dt * sinc(PI * f * dt);
                let (s, c) = (-2.0 * PI * f * (t + 0.5 * dt)).sin_cos();
                re += size * (x * c - y * s);
                im += size * (x * s + y * c);
                t += dt;
            }
            (re * re + im * im) * step / energy
        });
    }
    let dt = length / pulse.len() as f64;
    let size = (2 * pulse.len()).max((1.0 / (step_hz * dt)).ceil() as usize).next_power_of_two();
    let step = 1.0 / (size as f64 * dt);
    let mut wave = vec![[0.0; 2]; size];
    for (w, &(x, y, _)) in wave.iter_mut().zip(pulse) {
        *w = [x, y];
    }
    fft_1d(&mut wave, false);
    shares(step, (1.0 / (t2 * step)).ceil().min(MOST as f64) as usize, REST, |k| {
        let [re, im] = wave[k.rem_euclid(size as i64) as usize];
        (re * re + im * im) * (dt * sinc(PI * k as f64 * step * dt)).powi(2) * step / energy
    })
}

/// The pulse in equal cells of about 1 us, each with its mean B1; `None` if it already consists of
/// a `few` stretches or of equal ones that are not shorter.
fn cells(pulse: &[(f64, f64, f64)], length: f64, few: usize) -> Option<Vec<(f64, f64, f64)>> {
    const CELL: f64 = 1e-6;
    const MOST: usize = 1 << 17;
    let mean = length / pulse.len() as f64;
    let equal = || pulse.iter().all(|v| (v.2 - mean).abs() <= 1e-6 * mean);
    if pulse.len() <= few || pulse.len() <= MOST && mean > 0.999 * CELL && equal() {
        return None;
    }
    let count = (length / CELL).ceil().clamp(1.0, MOST as f64) as usize;
    let cell = length / count as f64;
    let mut out = vec![(0.0, 0.0, cell); count];
    let mut from = 0.0;
    for &(x, y, dt) in pulse {
        let end = from + dt;
        let last = ((end / cell) as usize).min(count - 1);
        for (i, sum) in out.iter_mut().enumerate().take(last + 1).skip((from / cell) as usize) {
            let part = end.min((i + 1) as f64 * cell) - from.max(i as f64 * cell);
            sum.0 += x * part.max(0.0) / cell;
            sum.1 += y * part.max(0.0) / cell;
        }
        from = end;
    }
    Some(out)
}

/// Lines at multiples of `step`, outwards from zero until `rest` of the energy is left.
fn shares(step: f64, most: usize, rest: f64, power: impl Fn(i64) -> f64) -> Vec<(f64, f64)> {
    let (mut up, mut down) = (vec![(0.0, power(0))], vec![]);
    let mut found = up[0].1;
    for k in 1..=most as i64 {
        if found >= 1.0 - rest {
            break;
        }
        let (p, m) = (power(k), power(-k));
        found += p + m;
        up.push((k as f64 * step, p));
        down.push((-(k as f64) * step, m));
    }
    let beyond = 0.5 * (1.0 - found).max(0.0);
    up.last_mut().expect("zero is there").1 += beyond;
    match down.last_mut() {
        Some(v) => v.1 += beyond,
        None => up[0].1 += beyond,
    }
    down.reverse();
    down.append(&mut up);
    down
}

/// Joins neighbouring lines, given by rising frequency, at their mean frequency. The absorption
/// is close to straight over 5 Hz, or over 2% of the distance to the centre of the bound pool.
pub fn gather(lines: impl Iterator<Item = (f64, f64)>) -> Vec<(f64, f64)> {
    const BIN: f64 = 5.0;
    const EVEN: f64 = 250.0;
    let key = |f: f64| {
        let a = f.abs();
        let n = if a < EVEN { a / BIN } else { EVEN / BIN * (1.0 + (a / EVEN).ln()) };
        n.round().copysign(f) as i64
    };
    let mut out: Vec<(f64, f64)> = vec![];
    let mut last = None;
    for (f, p) in lines.filter(|v| v.1 > 0.0) {
        let k = key(f);
        match out.last_mut() {
            Some(bin) if last == Some(k) => {
                bin.0 += f * p;
                bin.1 += p;
            }
            _ => out.push((f * p, p)),
        }
        last = Some(k);
    }
    for bin in &mut out {
        bin.0 /= bin.1;
    }
    out
}

/// Corrects the absorption that follows from the frequency of each sample. That is enough for a
/// long slow sweep, but a short pulse covers kilohertz, and two bands at once, as in a
/// cosine-modulated pulse, look like a single band halfway between them.
#[derive(Debug)]
pub struct Bands {
    /// Unique identifier for lock-free per-thread memoisation.
    id: u64,
    /// Frequency in Hz and share of the energy, from the spectrum of the whole pulse.
    spectrum: Vec<(f64, f64)>,
    /// The same from the frequency of each sample.
    samples: Vec<(f64, f64)>,
}

/// Small per-thread LRU-like ring cache for `Bands::ratio` (zero lock contention under Rayon).
struct RatioCache {
    entries: [(u64, u64, u64, f64); 16],
    len: usize,
    next: usize,
}

impl RatioCache {
    const fn new() -> Self {
        Self { entries: [(0, 0, 0, 0.0); 16], len: 0, next: 0 }
    }

    fn get(&self, id: u64, a: u64, b: u64) -> Option<f64> {
        self.entries[..self.len].iter().find(|e| e.0 == id && e.1 == a && e.2 == b).map(|e| e.3)
    }

    fn insert(&mut self, id: u64, a: u64, b: u64, val: f64) {
        self.entries[self.next] = (id, a, b, val);
        self.next = (self.next + 1) % self.entries.len();
        if self.len < self.entries.len() {
            self.len += 1;
        }
    }
}

thread_local! {
    static BANDS_RATIO_CACHE: RefCell<RatioCache> = const { RefCell::new(RatioCache::new()) };
}

impl Bands {
    /// Resolve the kink at the absorption cutoff for a single rectangular
    /// pulse. Its normalised spectrum is independent of amplitude and phase.
    pub(super) fn rectangular(dt: f64, t2: f64) -> Self {
        Self {
            id: NEXT_BANDS_ID.fetch_add(1, Ordering::Relaxed),
            spectrum: spectrum_at_step(&[(1., 0., dt)], t2, 20.),
            samples: vec![(0., 1.)],
        }
    }

    /// `rf` in the frame that rotates at `carrier`, `freq` per sample in the frame of the file, for
    /// bound pools with at least this `t2`.
    pub fn new(rf: &Rf, carrier: f64, freq: &[f64], t2: f64) -> Self {
        let pulse: Vec<_> = rf.b1.iter().map(|&(x, y)| (x, y, rf.dt)).collect();
        let spectrum = power_spectrum(&pulse, t2);
        let mut samples: Vec<_> =
            (freq.iter().zip(&rf.b1)).map(|(&f, b)| (f, b.0 * b.0 + b.1 * b.1)).collect();
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut samples = gather(samples.into_iter());
        let total: f64 = samples.iter().map(|v| v.1).sum();
        samples.iter_mut().for_each(|v| v.1 /= total);
        Bands {
            id: NEXT_BANDS_ID.fetch_add(1, Ordering::Relaxed),
            spectrum: gather(spectrum.into_iter().map(|(f, p)| (carrier + f, p))),
            samples,
        }
    }

    /// Absorption according to the spectrum over that according to the separate samples.
    pub fn ratio(&self, offset: f64, t2_bound: f64) -> f64 {
        let (a, b) = (offset.to_bits(), t2_bound.to_bits());
        if let Some(found) = BANDS_RATIO_CACHE.with(|c| c.borrow().get(self.id, a, b)) {
            return found;
        }
        let mean = |lines: &[(f64, f64)]| {
            lines.iter().map(|&(f, p)| p * tabled(f + offset, t2_bound)).sum::<f64>()
        };
        let samples = mean(&self.samples);
        let ratio = if samples > 0.0 { mean(&self.spectrum) / samples } else { 1.0 };
        BANDS_RATIO_CACHE.with(|c| c.borrow_mut().insert(self.id, a, b, ratio));
        ratio
    }
}

const SL_NODES: usize = 4096;
const SL_FROM: f64 = 1e-3;
const SL_TO: f64 = 8.0;

/// Shared cubic Hermite table of `g_SL(x / T2) / T2` and its `ln x`-slope over `x = |df| * T2`.
fn sl_table() -> &'static [(f64, f64)] {
    static TABLE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    let step = (SL_TO / SL_FROM).ln() / (SL_NODES - 1) as f64;
    // Value and slope against `ln x`, for a T2 that keeps every node above the cutoff.
    TABLE.get_or_init(|| {
        const T2: f64 = 1e-7;
        (0..SL_NODES)
            .map(|i| {
                let x = SL_FROM * (i as f64 * step).exp();
                let (g, slope) = super_lorentzian_val_and_deriv(x / T2, T2);
                (g / T2, slope * x / (T2 * T2))
            })
            .collect()
    })
}

/// `super_lorentzian` to within ~1e-14 of its value at 1 kHz, at a hundredth of the cost. The line
/// is T2 times a function of `delta_f * t2_bound` alone, so one table serves every pool.
pub fn tabled(delta_f: f64, t2_bound: f64) -> f64 {
    let step = (SL_TO / SL_FROM).ln() / (SL_NODES - 1) as f64;
    let x = delta_f.abs().max(CUTOFF_HZ) * t2_bound;
    if !(SL_FROM..SL_TO).contains(&x) {
        return super_lorentzian(delta_f, t2_bound);
    }
    let table = sl_table();
    let u = (x / SL_FROM).ln() / step;
    let i = (u as usize).min(SL_NODES - 2);
    let (t, (a, da), (b, db)) = (u - i as f64, table[i], table[i + 1]);
    let (da, db, rise) = (da * step, db * step, b - a);
    t2_bound * (a + t * (da + t * (3.0 * rise - 2.0 * da - db + t * (da + db - 2.0 * rise))))
}

/// Fast tabulated `(g_SL(delta_f, t2_bound), dg_SL / d(delta_f))` using the shared cubic Hermite
/// spline, matching `super_lorentzian_val_and_deriv` within ~1e-11 on both value and derivative.
pub fn tabled_val_and_deriv(delta_f: f64, t2_bound: f64) -> (f64, f64) {
    let step = (SL_TO / SL_FROM).ln() / (SL_NODES - 1) as f64;
    let abs_f = delta_f.abs();
    let clamped = abs_f <= CUTOFF_HZ;
    let f_eff = abs_f.max(CUTOFF_HZ);
    let x = f_eff * t2_bound;
    if !(SL_FROM..SL_TO).contains(&x) {
        return super_lorentzian_val_and_deriv(delta_f, t2_bound);
    }
    let table = sl_table();
    let u = (x / SL_FROM).ln() / step;
    let i = (u as usize).min(SL_NODES - 2);
    let (t, (a, da), (b, db)) = (u - i as f64, table[i], table[i + 1]);
    let (h1, h2, rise) = (da * step, db * step, b - a);
    let c2 = 3.0 * rise - 2.0 * h1 - h2;
    let c3 = h1 + h2 - 2.0 * rise;
    let g = t2_bound * (a + t * (h1 + t * (c2 + t * c3)));
    let dg = if clamped {
        0.0
    } else {
        let dg_dlnx = (h1 + t * (2.0 * c2 + 3.0 * t * c3)) / step;
        delta_f.signum() * (t2_bound / f_eff) * dg_dlnx
    };
    (g, dg)
}

/// Super-Lorentzian absorption lineshape `g_SL(2 pi delta_f)` in rad^-1 s AND its exact
/// derivative `dg_SL / d(delta_f)` in a single 256-point quadrature pass.
///
/// The line has a singularity on resonance. Below 1 kHz it therefore keeps its value at 1 kHz
/// (derivative zero), the extrapolation that Dortch 2013 (10.1016/j.neuroimage.2012.08.047)
/// ascribes to Gloor 2008.
pub fn super_lorentzian_val_and_deriv(delta_f: f64, t2_bound: f64) -> (f64, f64) {
    super_lorentz_quadrature::<true>(delta_f, t2_bound)
}

/// The quadrature behind both functions. Without `DERIV` the derivative stays zero and costs
/// nothing; the value has the same bits either way.
fn super_lorentz_quadrature<const DERIV: bool>(delta_f: f64, t2_bound: f64) -> (f64, f64) {
    const N: usize = 256;
    let abs_f = delta_f.abs();
    let clamped = abs_f <= CUTOFF_HZ;
    let dw = 2.0 * PI * abs_f.max(CUTOFF_HZ);
    let sign = if clamped { 0.0 } else { delta_f.signum() };
    let pre = (2.0 / PI).sqrt() * t2_bound;
    let u0 = (1.0 / 3.0_f64).sqrt();
    // Quadratic clustering near the magic angle `u0 = 1 / sqrt(3)` resolves sharp peaks accurately.
    let h = 1.0 / N as f64;
    let eval = |u: f64| -> (f64, f64) {
        let d = (3.0 * u * u - 1.0).abs();
        if d < 1e-12 {
            return (0.0, 0.0);
        }
        let arg = dw * t2_bound / d;
        let exp_arg = -2.0 * arg * arg;
        if exp_arg < -700.0 {
            (0.0, 0.0)
        } else {
            let g = pre / d * exp_arg.exp();
            let dg = if clamped || !DERIV {
                0.0
            } else {
                g * (-4.0 * arg * (2.0 * PI * t2_bound / d) * sign)
            };
            (g, dg)
        }
    };
    let mut sum_g = 0.0;
    let mut sum_dg = 0.0;
    for i in 0..N {
        let t = (i as f64 + 0.5) * h;
        let t2 = t * t;
        let (gl, dgl) = eval(u0 * (1.0 - t2));
        let (gr, dgr) = eval(u0 + (1.0 - u0) * t2);
        let jl = 2.0 * u0 * t;
        let jr = 2.0 * (1.0 - u0) * t;
        sum_g += (gl * jl + gr * jr) * h;
        if DERIV {
            sum_dg += (dgl * jl + dgr * jr) * h;
        }
    }
    (sum_g, sum_dg)
}

/// Super-Lorentzian absorption lineshape `g_SL(2 pi delta_f)` in rad^-1 s, normalised so that
/// the integral over angular frequency `d(Delta omega)` is 1.
pub fn super_lorentzian(delta_f: f64, t2_bound: f64) -> f64 {
    super_lorentz_quadrature::<false>(delta_f, t2_bound).0
}

/// C1-smooth near-resonance regularised Super-Lorentzian lineshape `g_SL(2 pi delta_f)`:
/// matches both value `g(cutoff_hz)` and derivative `g'(cutoff_hz)` at `|delta_f| == cutoff_hz`
/// with zero slope at `delta_f == 0`, eliminating the flat-plateau derivative discontinuity and
/// empirical bridge constants.
pub fn super_lorentzian_smooth(delta_f: f64, t2_bound: f64, cutoff_hz: f64) -> f64 {
    let fc = cutoff_hz.abs().max(1.0);
    let af = delta_f.abs();
    if af >= fc {
        let scale = if af <= CUTOFF_HZ { 2.0 * CUTOFF_HZ / af } else { 1.0 };
        return scale * super_lorentzian(af * scale, t2_bound / scale);
    }
    // Scale strictly above `CUTOFF_HZ` so `super_lorentzian_val_and_deriv` returns the true slope.
    let scale = (2.0 * CUTOFF_HZ / fc).max(2.0);
    let (g_s, dg_s) = super_lorentzian_val_and_deriv(fc * scale, t2_bound / scale);
    let g_c = scale * g_s;
    let dg_c = scale * scale * dg_s; // negative for fc > 0
    let u = af / fc;
    (g_c - 0.5 * fc * dg_c * (1.0 - u * u)).max(0.0)
}

/// Anisotropic cylindrical myelin-bilayer Super-Lorentzian lineshape (Pampel et al. 2015,
/// NeuroImage 114:136-146): integrates the dipolar Gaussian over azimuthal bilayer normals around
/// an axon whose axis makes angle `theta_f` with `B0` (`fiber_cos_theta = cos(theta_f)`).
///
/// - At `|fiber_cos_theta| == 1` (fiber parallel to `B0`), every bilayer normal is perpendicular
///   to `B0` (`|3 cos^2(alpha) - 1| = 1`), yielding a pure Gaussian with no magic-angle pole.
/// - Normalised so `int_{-inf}^{inf} g_fiber(delta_f) d(2 pi delta_f) = 1` for every angle.
pub fn super_lorentzian_fiber(delta_f: f64, t2_bound: f64, fiber_cos_theta: f64) -> f64 {
    let c_f = fiber_cos_theta.clamp(-1.0, 1.0);
    let sin2_f = (1.0 - c_f * c_f).max(0.0);
    let dw = 2.0 * PI * delta_f.abs().max(if sin2_f > 1.0 / 3.0 { CUTOFF_HZ } else { 0.0 });
    let pre = (2.0 / PI).sqrt() * t2_bound;
    if sin2_f < 1e-12 {
        let arg = dw * t2_bound;
        return pre * (-2.0 * arg * arg).exp();
    }
    // Quadrature over phi in [0, pi/2], splitting at the magic angle 3 sin^2(theta_f) cos^2(phi) = 1
    // when sin^2(theta_f) > 1/3 so the sharp peak is resolved accurately.
    const N: usize = 128;
    let eval = |phi: f64| -> f64 {
        let c = phi.cos();
        let d = (3.0 * sin2_f * c * c - 1.0).abs();
        if d < 1e-12 {
            return 0.0;
        }
        let arg = dw * t2_bound / d;
        let e = -2.0 * arg * arg;
        if e < -700.0 { 0.0 } else { pre / d * e.exp() }
    };
    let half_pi = 0.5 * PI;
    let h = 1.0 / N as f64;
    let mut sum = 0.0;
    if sin2_f > 1.0 / 3.0 {
        let phi0 = (1.0 / (3.0 * sin2_f)).sqrt().clamp(0.0, 1.0).acos();
        for i in 0..N {
            let t = (i as f64 + 0.5) * h;
            let t2 = t * t;
            let p_l = phi0 * (1.0 - t2);
            let p_r = phi0 + (half_pi - phi0) * t2;
            sum += (eval(p_l) * 2.0 * phi0 * t + eval(p_r) * 2.0 * (half_pi - phi0) * t) * h;
        }
    } else {
        for i in 0..N {
            let phi = (i as f64 + 0.5) * half_pi * h;
            sum += eval(phi) * half_pi * h;
        }
    }
    (2.0 / PI) * sum
}

/// Fast 2D split-grid lookup table for [`super_lorentzian_fiber`], ~50-100x faster than 128-point
/// azimuthal quadrature while matching it to `< 5e-4` relative error across all fiber angles.
///
/// The table splits cleanly at the magic-angle threshold `sin^2(theta_f) = 1/3` so interpolation
/// never crosses the singular kink.
pub fn tabled_fiber(delta_f: f64, t2_bound: f64, fiber_cos_theta: f64) -> f64 {
    const NS1: usize = 33; // sin^2 in [0, 1/3]
    const NS2: usize = 49; // sin^2 in [1/3, 1]
    const NX: usize = 160;
    const X_MIN: f64 = 1e-4;
    const X_MAX: f64 = 8.0;
    const MAGIC_S: f64 = 1.0 / 3.0;
    const T2_REF: f64 = 1e-7;

    struct FiberTables {
        /// Sub-magic `x = 0` row (`NS1`) + log-spaced `x` grid (`NS1 * NX`).
        sub_zero: Vec<f64>,
        sub: Vec<f64>,
        /// Super-magic log-spaced `x` grid (`NS2 * NX`).
        sup: Vec<f64>,
    }

    static TABLES: OnceLock<FiberTables> = OnceLock::new();
    let log_step = (X_MAX / X_MIN).ln() / (NX - 1) as f64;
    let tables = TABLES.get_or_init(|| {
        let mut sub_zero = Vec::with_capacity(NS1);
        let mut sub = Vec::with_capacity(NS1 * NX);
        for si in 0..NS1 {
            // Cluster gently near sin^2 = 1/3 from below: s = MAGIC_S * (1 - (1 - u)^2)
            let u = si as f64 / (NS1 - 1) as f64;
            let s = (MAGIC_S * (1.0 - (1.0 - u) * (1.0 - u))).clamp(0.0, MAGIC_S - 1e-9);
            let c_f = (1.0 - s).max(0.0).sqrt();
            sub_zero.push(super_lorentzian_fiber(0.0, T2_REF, c_f) / T2_REF);
            for xi in 0..NX {
                let x = X_MIN * (xi as f64 * log_step).exp();
                sub.push(super_lorentzian_fiber(x / T2_REF, T2_REF, c_f) / T2_REF);
            }
        }
        let mut sup = Vec::with_capacity(NS2 * NX);
        for si in 0..NS2 {
            // Cluster quadratically near sin^2 = 1/3 from above: s = MAGIC_S + (2/3) * u^2
            let u = si as f64 / (NS2 - 1) as f64;
            let s = (MAGIC_S + (1.0 - MAGIC_S) * u * u).clamp(MAGIC_S + 1e-7, 1.0);
            let c_f = (1.0 - s).max(0.0).sqrt();
            for xi in 0..NX {
                let x = X_MIN * (xi as f64 * log_step).exp();
                sup.push(super_lorentzian_fiber(x / T2_REF, T2_REF, c_f) / T2_REF);
            }
        }
        FiberTables { sub_zero, sub, sup }
    });

    let c_f = fiber_cos_theta.clamp(-1.0, 1.0);
    let sin2_f = (1.0 - c_f * c_f).max(0.0);
    if sin2_f < 1e-12 {
        let dw = 2.0 * PI * delta_f.abs();
        let arg = dw * t2_bound;
        return (2.0 / PI).sqrt() * t2_bound * (-2.0 * arg * arg).exp();
    }
    let af = delta_f.abs();
    let f_eff = if sin2_f > MAGIC_S { af.max(CUTOFF_HZ) } else { af };
    let x = f_eff * t2_bound;
    if x > X_MAX {
        return super_lorentzian_fiber(delta_f, t2_bound, fiber_cos_theta);
    }

    if sin2_f <= MAGIC_S {
        let u = (1.0 - (1.0 - (sin2_f / MAGIC_S).clamp(0.0, 1.0)).sqrt()) * (NS1 - 1) as f64;
        let si = (u as usize).min(NS1 - 2);
        let ts = u - si as f64;
        if x <= X_MIN {
            let g00 = tables.sub_zero[si];
            let g10 = tables.sub_zero[si + 1];
            let g01 = tables.sub[si * NX];
            let g11 = tables.sub[(si + 1) * NX];
            let tx = (x / X_MIN).clamp(0.0, 1.0);
            let tx2 = tx * tx; // even Gaussian curvature near x = 0
            let a = g00 + ts * (g10 - g00);
            let b = g01 + ts * (g11 - g01);
            return t2_bound * (a + tx2 * (b - a));
        }
        let ux = (x / X_MIN).ln() / log_step;
        let xi = (ux as usize).min(NX - 2);
        let tx = ux - xi as f64;
        let g00 = tables.sub[si * NX + xi];
        let g01 = tables.sub[si * NX + xi + 1];
        let g10 = tables.sub[(si + 1) * NX + xi];
        let g11 = tables.sub[(si + 1) * NX + xi + 1];
        let a = g00 + tx * (g01 - g00);
        let b = g10 + tx * (g11 - g10);
        t2_bound * (a + ts * (b - a))
    } else {
        if x < X_MIN {
            return super_lorentzian_fiber(delta_f, t2_bound, fiber_cos_theta);
        }
        let u = ((sin2_f - MAGIC_S) / (1.0 - MAGIC_S)).clamp(0.0, 1.0).sqrt() * (NS2 - 1) as f64;
        let si = (u as usize).min(NS2 - 2);
        let ts = u - si as f64;
        let ux = (x / X_MIN).ln() / log_step;
        let xi = (ux as usize).min(NX - 2);
        let tx = ux - xi as f64;
        let g00 = tables.sup[si * NX + xi];
        let g01 = tables.sup[si * NX + xi + 1];
        let g10 = tables.sup[(si + 1) * NX + xi];
        let g11 = tables.sup[(si + 1) * NX + xi + 1];
        let a = g00 + tx * (g01 - g00);
        let b = g10 + tx * (g11 - g10);
        t2_bound * (a + ts * (b - a))
    }
}

/// Returns `true` when an RF pulse is shorter than `3 * t2_bound`, where the Markov / Redfield
/// Super-Lorentzian rate approximation loses validity and coherent dipolar evolution dominates.
#[inline]
pub fn is_short_rf_for_super_lorentz(duration_s: f64, t2_bound: f64) -> bool {
    duration_s.is_finite()
        && t2_bound.is_finite()
        && duration_s > 0.0
        && t2_bound > 0.0
        && duration_s < 3.0 * t2_bound
}

/// Dipolar order reservoir parameters for inhomogeneous Magnetisation Transfer (ihMT;
/// Varma et al. 2015, MRM 73:2166-2177, doi:10.1002/mrm.25372).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DipolarOrder {
    /// Dipolar longitudinal relaxation time `T1D` in seconds (typically 1-15 ms in myelin).
    pub t1d: f64,
    /// Local dipolar field frequency `D_loc = omega_loc / (2 pi)` in Hz (typically 3-10 kHz).
    pub local_hz: f64,
    /// Fraction of the bound pool carrying long-lived dipolar order in `(0, 1]` (default `1.0`).
    #[serde(default = "default_one")]
    pub fraction: f64,
}

fn default_one() -> f64 {
    1.0
}

/// Exact analytical 2x2 Provotorov RF propagator on `[M_zb, beta_D]` over step `dt` for RF
/// saturation rate `r_rf` (1/s) at frequency offset `df_hz` (Hz) with local dipolar frequency
/// `local_hz` (Hz):
/// `exp(dt * r_rf * [[-1, eta], [eta, -eta^2]])` where `eta = df_hz / local_hz`.
///
/// When `dual_symmetric` is true (simultaneous symmetric `+-df_hz` irradiation), the off-diagonal
/// coupling cancels (`eta -> 0` off-diagonal) while dipolar saturation doubles, crushing `beta_D`.
#[inline]
pub fn provotorov_step_2x2(
    r_rf: f64,
    df_hz: f64,
    local_hz: f64,
    dt: f64,
    dual_symmetric: bool,
) -> [[f64; 2]; 2] {
    if r_rf <= 0.0 || dt <= 0.0 || local_hz <= 0.0 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    let eta = df_hz / local_hz;
    if dual_symmetric {
        return [[(-r_rf * dt).exp(), 0.0], [0.0, (-r_rf * eta * eta * dt).exp()]];
    }
    let denom = 1.0 + eta * eta;
    let lam = r_rf * denom;
    let s = -(-lam * dt).exp_m1() / denom;
    [[1.0 - s, eta * s], [eta * s, 1.0 - eta * eta * s]]
}

/// Exact analytical 2x2 Provotorov RF propagator on `[M_zb, beta_D]` over step `dt` for an
/// arbitrary spectral distribution with first and second normalised frequency moments
/// `mean_eta = <df / D_loc>` and `mean_eta2 = <(df / D_loc)^2>` (`mean_eta2 >= mean_eta^2`):
/// `exp(dt * r_rf * [[-1, mean_eta], [mean_eta, -mean_eta2]])`.
///
/// Reduces identically to single-band (`mean_eta = eta, mean_eta2 = eta^2`) and symmetric
/// dual-band (`mean_eta = 0, mean_eta2 = eta^2`), while handling arbitrary sinc/shaped/asymmetric
/// pulses without heuristic sign-flip detection.
#[inline]
pub fn provotorov_step_2x2_general(
    r_rf: f64,
    mean_eta: f64,
    mean_eta2: f64,
    dt: f64,
) -> [[f64; 2]; 2] {
    if r_rf <= 0.0 || dt <= 0.0 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    let eta2 = mean_eta2.max(mean_eta * mean_eta);
    let a = -r_rf * dt;
    let d = -r_rf * eta2 * dt;
    let b = r_rf * mean_eta * dt;
    let half_tr = 0.5 * (a + d);
    let half_diff = 0.5 * (a - d);
    let rad = half_diff.hypot(b);
    let e_tr = half_tr.exp();
    if rad < 1e-12 {
        return [[e_tr * (1.0 + half_diff), e_tr * b], [e_tr * b, e_tr * (1.0 - half_diff)]];
    }
    let cosh_r = rad.cosh();
    let sinh_over_r = rad.sinh() / rad;
    [
        [e_tr * (cosh_r + half_diff * sinh_over_r), e_tr * (b * sinh_over_r)],
        [e_tr * (b * sinh_over_r), e_tr * (cosh_r - half_diff * sinh_over_r)],
    ]
}

/// Compute absorption-weighted Provotorov spectral moments `(mean_eta, mean_eta2)` for a pulse
/// power spectrum `[(f_k_hz, p_k), ...]` shifted by `base_offset_hz` relative to the bound-pool
/// centre, with bound-pool `t2_bound` (s) and local dipolar field `local_hz` (Hz):
/// `mean_eta^m = sum_k p_k g_SL(f_k + df0) ((f_k + df0) / D_loc)^m / sum_k p_k g_SL(f_k + df0)`.
pub fn provotorov_spectral_moments(
    spectrum: &[(f64, f64)],
    base_offset_hz: f64,
    t2_bound: f64,
    local_hz: f64,
) -> (f64, f64) {
    if spectrum.is_empty() || local_hz <= 0.0 {
        return (0.0, 0.0);
    }
    let inv_d = 1.0 / local_hz;
    let (mut w_sum, mut m1, mut m2) = (0.0, 0.0, 0.0);
    for &(f_k, p_k) in spectrum {
        if p_k <= 0.0 {
            continue;
        }
        let df = f_k + base_offset_hz;
        let w = p_k * tabled(df, t2_bound);
        let eta = df * inv_d;
        w_sum += w;
        m1 += w * eta;
        m2 += w * eta * eta;
    }
    if w_sum <= 0.0 { (0.0, 0.0) } else { (m1 / w_sum, m2 / w_sum) }
}

#[cfg(test)]
mod tests {
    use super::{
        power_spectrum, provotorov_spectral_moments, provotorov_step_2x2,
        provotorov_step_2x2_general, super_lorentzian, super_lorentzian_fiber,
        super_lorentzian_val_and_deriv, tabled, tabled_fiber, tabled_val_and_deriv,
    };

    #[test]
    fn the_fiber_table_follows_quadrature() {
        for &t2 in &[8e-6, 12e-6, 25e-6] {
            for &cos_th in &[0.0, 0.25, 0.5, 0.65, 0.85, 1.0] {
                let top = super_lorentzian_fiber(0.0, t2, cos_th).max(1e-30);
                for &f in &[0.0, 500.0, 1200.0, 3500.0, 8000.0, 20000.0] {
                    let exact = super_lorentzian_fiber(f, t2, cos_th);
                    let fast = tabled_fiber(f, t2, cos_th);
                    assert!(
                        (exact - fast).abs() <= 5e-3 * top,
                        "t2={t2} cos={cos_th} f={f}: exact={exact:.6e} fast={fast:.6e}"
                    );
                }
            }
        }
    }

    #[test]
    fn provotorov_general_matches_single_dual_and_offres_sinc() {
        let r = 250.0;
        let dt = 2e-3;
        let d_loc = 5000.0;
        let df = 7000.0;
        let eta = df / d_loc;
        let single = provotorov_step_2x2(r, df, d_loc, dt, false);
        let gen_s = provotorov_step_2x2_general(r, eta, eta * eta, dt);
        let dual = provotorov_step_2x2(r, df, d_loc, dt, true);
        let gen_d = provotorov_step_2x2_general(r, 0.0, eta * eta, dt);
        for i in 0..2 {
            for j in 0..2 {
                assert!((single[i][j] - gen_s[i][j]).abs() < 1e-12);
                assert!((dual[i][j] - gen_d[i][j]).abs() < 1e-12);
            }
        }
        // Off-resonance windowed sinc (has sign flips in real part, NOT dual-frequency!):
        // spectral moments must give mean_eta ≈ df / d_loc != 0.
        let n = 64usize;
        let sinc_pulse: Vec<(f64, f64, f64)> = (0..n)
            .map(|k| {
                let x = (k as f64 + 0.5) / n as f64 - 0.5;
                let arg = 6.0 * std::f64::consts::PI * x;
                let s = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                (1e-5 * s, 0.0, 20e-6)
            })
            .collect();
        // Off-resonance windowed sinc (has sign flips in real part, NOT dual-frequency!):
        // absorption-weighted spectral moments give positive mean_eta slightly below df / d_loc
        // because g_SL(f) decreases with |f| across the finite sinc bandwidth.
        let spec = power_spectrum(&sinc_pulse, 12e-6);
        let (m1, m2) = provotorov_spectral_moments(&spec, df, 12e-6, d_loc);
        assert!(m1 > 1.2 && m1 < eta, "off-resonance sinc mean_eta={m1}, expected in (1.2, {eta})");
        assert!(m2 >= m1 * m1);
        // Cosine-modulated dual-band pulse at +/- 7 kHz: mean_eta ≈ 0, mean_eta2 ≈ eta^2.
        let cos_pulse: Vec<(f64, f64, f64)> = (0..200)
            .map(|k| {
                let t = k as f64 * 10e-6;
                (1e-5 * (2.0 * std::f64::consts::PI * df * t).cos(), 0.0, 10e-6)
            })
            .collect();
        let cspec = power_spectrum(&cos_pulse, 12e-6);
        let (cm1, cm2) = provotorov_spectral_moments(&cspec, 0.0, 12e-6, d_loc);
        assert!(cm1.abs() < 0.05, "cosine dual-band mean_eta={cm1}, expected ~0");
        assert!(
            (cm2 - eta * eta).abs() < 0.15,
            "cosine dual-band mean_eta2={cm2}, expected ~{}",
            eta * eta
        );
    }

    #[test]
    fn the_table_follows_the_line() {
        for t2 in [1e-7, 2e-6, 12e-6, 1e-4, 9e-3] {
            let top = super_lorentzian(0.0, t2);
            for i in 0..4000 {
                let f = -500.0 * (1.0 + 0.0023 * i as f64).powi(2);
                let (g, h) = (super_lorentzian(f, t2), tabled(f, t2));
                assert!((g - h).abs() <= 1e-9 * top, "{t2} {f}: {g} {h}");
            }
        }
    }

    #[test]
    fn the_table_derivative_follows_exact_quadrature() {
        for t2 in [2e-6, 12e-6, 70e-6] {
            let (_, ref_slope) = super_lorentzian_val_and_deriv(1001.0, t2);
            let scale = ref_slope.abs().max(1e-30);
            for &f in &[-50000.0, -10000.0, -3500.0, -1005.0, -500.0, 0.0, 1005.0, 4200.0, 25000.0]
            {
                let (g, dg) = super_lorentzian_val_and_deriv(f, t2);
                let (tg, tdg) = tabled_val_and_deriv(f, t2);
                assert!((g - tg).abs() <= 1e-9 * super_lorentzian(0.0, t2), "{t2} {f}: {g} {tg}");
                assert!((dg - tdg).abs() <= 1e-7 * scale, "{t2} {f}: {dg} {tdg}");
            }
        }
    }
}
