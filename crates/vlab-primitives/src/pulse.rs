//! RF pulse shapes, sampled at interval midpoints.
//!
//! Every pulse is a list of complex B1 values in tesla. A frequency sweep is stored as
//! phase, so a simulated pulse and a pulse read from a Pulseq file have the same form.

use crate::GAMMA_HZ_PER_T;
use crate::error::{Error, Kind};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Rf {
    /// Duration of one sample in seconds.
    pub dt: f64,
    /// Complex B1 per sample, in tesla: (real, imaginary).
    pub b1: Vec<(f64, f64)>,
}

impl Rf {
    /// Builds a pulse from a relative amplitude and a frequency offset in Hz, both as a
    /// function of normalised time tau in [-1, 1]. The amplitude is scaled to `peak`.
    pub fn from_am_fm(
        tp: f64,
        peak: f64,
        dt: f64,
        am: impl Fn(f64) -> f64,
        fm: impl Fn(f64) -> f64,
    ) -> Rf {
        let n = (tp / dt).round().max(1.0) as usize;
        let dt = tp / n as f64;
        let tau = |i: f64| 2.0 * i / n as f64 - 1.0;
        let amp: Vec<f64> = (0..n).map(|i| am(tau(i as f64 + 0.5))).collect();
        let max = amp.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let mut phase = 0.0;
        let b1 = (0..n)
            .map(|i| {
                let f = 2.0 * PI * fm(tau(i as f64 + 0.5)) * dt;
                let p = phase + f / 2.0;
                phase += f;
                let a = if max > 0.0 { amp[i] / max * peak } else { 0.0 };
                (a * p.cos(), a * p.sin())
            })
            .collect();
        Rf { dt, b1 }
    }

    pub fn duration(&self) -> f64 {
        self.dt * self.b1.len() as f64
    }

    /// Integral of B1 squared, in T^2 s.
    pub fn energy(&self) -> f64 {
        self.b1.iter().map(|b| b.0 * b.0 + b.1 * b.1).sum::<f64>() * self.dt
    }

    pub fn peak(&self) -> f64 {
        self.b1.iter().fold(0.0, |m, b| m.max(b.0.hypot(b.1)))
    }

    /// Root-mean-square B1 over the duration of the pulse, in tesla.
    pub fn rms(&self) -> f64 {
        let d = self.duration();
        if d > 0.0 { (self.energy() / d).sqrt() } else { 0.0 }
    }

    /// Frequency of each sample in Hz, from the phase step between neighbours, in the plane of the
    /// file: positive when the phase runs up. A step of half a turn is a change of sign of the
    /// amplitude, as between the lobes of a sinc, and counts as no step. Frequencies up to a
    /// quarter of the sample rate come out right.
    pub fn instantaneous_freq(&self) -> Vec<f64> {
        let n = self.b1.len();
        if n <= 1 || self.dt <= 0.0 {
            return vec![0.0; n];
        }
        let step_hz = |a: (f64, f64), b: (f64, f64)| -> Option<f64> {
            let re = b.0 * a.0 + b.1 * a.1;
            let im = b.1 * a.0 - b.0 * a.1;
            if re * re + im * im == 0.0 {
                return None;
            }
            let turn = im.atan2(re) / PI;
            Some((turn - turn.round()) / (2.0 * self.dt))
        };
        let mut out = vec![0.0; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let prev = if i > 0 { step_hz(self.b1[i - 1], self.b1[i]) } else { None };
            let next = if i + 1 < n { step_hz(self.b1[i], self.b1[i + 1]) } else { None };
            *slot = match (prev, next) {
                (Some(a), Some(b)) => 0.5 * (a + b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 0.0,
            };
        }
        out
    }

    /// Energy-weighted mean frequency offset of the pulse, in Hz. Symmetric sweeps around
    /// resonance average to zero; an off-resonance MT pulse averages to its offset.
    pub fn mean_freq(&self) -> f64 {
        let freqs = self.instantaneous_freq();
        let (mut num, mut den) = (0.0, 0.0);
        for (&(x, y), &f) in self.b1.iter().zip(&freqs) {
            let p = x * x + y * y;
            num += p * f;
            den += p;
        }
        if den > 0.0 { num / den } else { 0.0 }
    }

    pub fn scaled(&self, factor: f64) -> Rf {
        Rf { dt: self.dt, b1: self.b1.iter().map(|b| (b.0 * factor, b.1 * factor)).collect() }
    }

    /// Rotates the pulse so its largest sample lies on the positive x axis; returns the rotated
    /// pulse, the phase that was taken off (radians), and the peak amplitude (tesla).
    pub fn canonicalize(&self) -> (Rf, f64, f64) {
        let mut best = (0.0_f64, 0.0_f64, 0.0_f64);
        for &(x, y) in &self.b1 {
            let sq = x * x + y * y;
            if sq > best.0 {
                best = (sq, x, y);
            }
        }
        if best.0 == 0.0 {
            return (self.clone(), 0.0, 0.0);
        }
        let peak = best.0.sqrt();
        let phase = best.2.atan2(best.1);
        if phase.abs() <= 1e-12 {
            return (self.clone(), 0.0, peak);
        }
        let (s, c) = phase.sin_cos();
        let b1 = self.b1.iter().map(|&(x, y)| (x * c + y * s, -x * s + y * c)).collect();
        (Rf { dt: self.dt, b1 }, phase, peak)
    }

    /// Checks whether two canonicalised RF waveforms match within relative tolerance `1e-12`.
    pub fn approx_eq(&self, other: &Rf, peak: f64) -> bool {
        if self.b1.len() != other.b1.len()
            || (self.dt - other.dt).abs() > 1e-12 * self.dt.max(1e-12)
        {
            return false;
        }
        let tol = 1e-12 * peak.max(1e-18);
        self.b1
            .iter()
            .zip(&other.b1)
            .all(|(x, y)| (x.0 - y.0).abs() <= tol && (x.1 - y.1).abs() <= tol)
    }
}

/// Custom pulse loaded from a JSON file (`dt_us`, `b1_ut`, optional `freq_hz`, `name`, `note`).
/// `freq_hz` shifts the pulse as `freq_offset` does in Pulseq: +f puts it f Hz above the centre
/// frequency.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub name: Option<String>,
    pub note: Option<String>,
    pub rf: Rf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PulseFile {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    note: Option<String>,
    dt_us: f64,
    b1_ut: Vec<[f64; 2]>,
    #[serde(default)]
    freq_hz: f64,
}

/// Reads a custom RF pulse from JSON: `{"dt_us": 2.0, "b1_ut": [[re, im], ...]}`.
pub fn parse_json(text: &str) -> Result<Loaded, Error> {
    const MAX_SAMPLES: usize = 1_000_000;
    let raw: PulseFile = serde_json::from_str(text).map_err(|e| Kind::File.error(e.to_string()))?;
    if !(raw.dt_us.is_finite() && raw.dt_us > 0.0) {
        return Err(Kind::File.error("dt_us must be a positive finite number"));
    }
    if !raw.freq_hz.is_finite() {
        return Err(Kind::File.error("freq_hz must be a finite number"));
    }
    if raw.b1_ut.is_empty() || raw.b1_ut.len() > MAX_SAMPLES {
        return Err(
            Kind::File.error(format!("b1_ut must contain between 1 and {MAX_SAMPLES} samples"))
        );
    }
    if raw.b1_ut.iter().any(|s| !(s[0].is_finite() && s[1].is_finite())) {
        return Err(Kind::File.error("b1_ut contains non-finite values"));
    }
    let mut dt = raw.dt_us * 1e-6;
    let mut samples: Vec<(f64, f64)> =
        raw.b1_ut.iter().map(|s| (s[0] * 1e-6, s[1] * 1e-6)).collect();
    if raw.freq_hz != 0.0 {
        // A block pulse of one sample gets two at least, so that its frequency can be read back.
        let least = if samples.len() == 1 { 2.0 } else { 1.0 };
        let parts = steps_under_offset(dt, raw.freq_hz).max(least);
        if parts * samples.len() as f64 > MAX_SAMPLES as f64 {
            return Err(Kind::File.error("pulse duration and frequency require too many samples"));
        }
        let parts = parts as usize;
        dt /= parts as f64;
        samples = samples.iter().flat_map(|s| std::iter::repeat_n(*s, parts)).collect();
        for (i, b) in samples.iter_mut().enumerate() {
            let (s, c) = (2.0 * PI * raw.freq_hz * (i as f64 + 0.5) * dt).sin_cos();
            *b = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
        }
    }
    Ok(Loaded { name: raw.name, note: raw.note, rf: Rf { dt, b1: samples } })
}

/// The number of steps that a sample of `dt` seconds is split in under a frequency offset.
///
/// The amplitude of a sample holds while the offset turns its phase on. Here the phase is fixed
/// per step, which weakens the pulse by `sinc` of the turn per step and adds copies at other
/// frequencies. With at most 0.002 of a turn per step the pulse loses less than 7 parts in a
/// million. Steps of a twentieth of a turn, as before, cost up to 0.4 % of the amplitude.
pub fn steps_under_offset(dt: f64, freq: f64) -> f64 {
    // Less a hair, so that rounding does not add a step to a whole number.
    (dt * freq.abs() / 0.002 * (1.0 - 1e-12)).ceil().max(1.0)
}

/// Rectangular pulse with the given flip angle in degrees.
pub fn block(tp: f64, flip_deg: f64) -> Rf {
    let b1 = flip_deg / 360.0 / (GAMMA_HZ_PER_T * tp);
    Rf { dt: tp, b1: vec![(b1, 0.0)] }
}

/// Hyperbolic secant with beta in rad/s and dimensionless mu.
pub fn hs1(tp: f64, beta: f64, mu: f64, peak: f64, dt: f64) -> Rf {
    let x = beta * tp / 2.0;
    let sweep = mu * beta / (2.0 * PI);
    Rf::from_am_fm(tp, peak, dt, |t| 1.0 / (x * t).cosh(), |t| -sweep * (x * t).tanh())
}

/// Offset-independent adiabatic pulse: the sweep follows from the amplitude, F2 = int F1^2.
/// `half_sweep` is the frequency at the edge, in Hz.
pub fn offset_independent(
    tp: f64,
    half_sweep: f64,
    peak: f64,
    dt: f64,
    f1: impl Fn(f64) -> f64,
) -> Rf {
    // Simpson integration of F1^2 from 0 to 1 on a grid fine enough for sech(beta tau^8).
    const N: usize = 4000;
    let h = 1.0 / N as f64;
    let mut cumulative = Vec::with_capacity(N + 1);
    cumulative.push(0.0);
    for i in 0..N {
        let a = i as f64 * h;
        let (y0, y1, y2) = (f1(a).powi(2), f1(a + h / 2.0).powi(2), f1(a + h).powi(2));
        cumulative.push(cumulative[i] + h / 6.0 * (y0 + 4.0 * y1 + y2));
    }
    let total = cumulative[N];
    let f2 = move |t: f64| {
        if total <= 0.0 || !total.is_finite() {
            return 0.0;
        }
        let x = t.abs() / h;
        let i = (x as usize).min(N - 1);
        let w = x - i as f64;
        t.signum() * (cumulative[i] * (1.0 - w) + cumulative[i + 1] * w) / total
    };
    Rf::from_am_fm(tp, peak, dt, &f1, move |t| -half_sweep * f2(t))
}

/// HSn pulse: amplitude sech(beta tau^n), truncated at 1%.
pub fn hsn(n: i32, tp: f64, half_sweep: f64, peak: f64, dt: f64) -> Rf {
    let beta = 100.0_f64.acosh();
    offset_independent(tp, half_sweep, peak, dt, move |t| 1.0 / (beta * t.abs().powi(n)).cosh())
}

/// WURST pulse: amplitude 1 - |sin(pi tau / 2)|^n with a linear sweep.
pub fn wurst(n: f64, tp: f64, half_sweep: f64, peak: f64, dt: f64) -> Rf {
    Rf::from_am_fm(tp, peak, dt, |t| 1.0 - (PI * t / 2.0).sin().abs().powf(n), |t| -half_sweep * t)
}

/// tanh/tan pulse for inversion, with xi = 10 and tan(kappa) = 20.
pub fn tanh_tan(tp: f64, half_sweep: f64, peak: f64, dt: f64) -> Rf {
    let (xi, kappa) = (10.0_f64, 20.0_f64.atan());
    Rf::from_am_fm(
        tp,
        peak,
        dt,
        |t| (xi * (1.0 - t.abs())).tanh(),
        |t| -half_sweep * (kappa * t).tan() / kappa.tan(),
    )
}

/// Parameters of a time-resampled FOCI pulse, in the order of Hurley 2010, table 1.
#[derive(Clone, Copy, Debug)]
pub struct TrFoci {
    pub a_max: f64,
    pub w: f64,
    pub r: [f64; 5],
    pub mu: f64,
    pub beta: f64,
    pub tau1: f64,
    pub tau2: f64,
}

/// Hurley 2010 (10.1002/mrm.22167), table 1: 13 ms pulse for a 50 mm slab.
pub const TR_FOCI_HURLEY_50MM: TrFoci = TrFoci {
    a_max: 5.98,
    w: 0.32,
    r: [0.73, 0.18, 0.33, 0.81, 0.04],
    mu: 4.9,
    beta: 4.90,
    tau1: 0.0,
    tau2: 0.83,
};

impl TrFoci {
    /// Gradient modulation A(tau); it scales both the amplitude and the sweep.
    fn modulation(&self, t: f64) -> f64 {
        let t = -t.abs();
        let [r1, r2, r3, r4, r5] = self.r;
        if t < self.w - 1.0 {
            return self.a_max * (1.0 - r1 * (t + 1.0) / self.w);
        }
        let c = self.a_max * (1.0 - r1);
        let low = r2 * c;
        let x = (t / (self.w - 1.0)).powi(2);
        let d = c - low;
        low + d
            * (r3 * x
                + r4 * (1.0 - r3) * x.powi(2)
                + r5 * (1.0 - r4) * (1.0 - r3) * x.powi(3)
                + (1.0 - r5) * (1.0 - r4) * (1.0 - r3) * x.powi(4))
    }

    fn warp(&self, t: f64) -> f64 {
        (self.tau1 * t.powi(5) + self.tau2 * t.powi(3) + t) / (self.tau1 + self.tau2 + 1.0)
    }

    pub fn pulse(&self, tp: f64, peak: f64, dt: f64) -> Rf {
        let sweep = self.mu * self.beta / (tp / 2.0) / (2.0 * PI);
        Rf::from_am_fm(
            tp,
            peak,
            dt,
            |t| self.modulation(t) / (self.beta * self.warp(t)).cosh(),
            |t| -self.modulation(t) * sweep * (self.beta * self.warp(t)).tanh(),
        )
    }
}

/// A pulse with fully specified settings and a published source.
pub struct Named {
    pub name: &'static str,
    pub source: &'static str,
    pub nominal_peak: f64,
    build: fn(f64) -> Rf,
}

impl Named {
    pub fn pulse(&self, peak: f64) -> Rf {
        (self.build)(peak)
    }
}

/// Sample duration for the named pulses. Their sweeps stay below 4 kHz.
const DT: f64 = 2e-6;

pub const NAMED: &[Named] = &[
    Named {
        name: "hs1-utrecht",
        source: "Visser 2010, 10.1002/mrm.22397",
        nominal_peak: 20e-6,
        build: |p| hs1(15.2e-3, 525.0, 8.4, p, DT),
    },
    Named {
        name: "tr-foci",
        source: "settings: Hurley 2010, 10.1002/mrm.22167 (50 mm slab, assumed); \
                 duration and peak: Olsson 2025, 10.1002/nbm.70067",
        nominal_peak: 13e-6,
        build: |p| TR_FOCI_HURLEY_50MM.pulse(13e-3, p, DT),
    },
    Named {
        name: "hs6-pracht",
        source: "Pracht 2018, 10.1002/mrm.26913 (peak 14 uT: assumed reading)",
        nominal_peak: 14e-6,
        build: |p| hsn(6, 10.24e-3, 1200.0, p, DT),
    },
    Named {
        name: "block180",
        source: "definition: 180 degrees in 1 ms at 11.74 uT",
        nominal_peak: 11.743_300e-6,
        build: |p| Rf { dt: 1e-3, b1: vec![(p, 0.0)] },
    },
];

pub fn named(name: &str) -> Option<&'static Named> {
    NAMED.iter().find(|n| n.name == name)
}
