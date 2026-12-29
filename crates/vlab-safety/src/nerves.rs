//! Peripheral nerve stimulation from the gradient waveform, with the convolution model of
//! Schulte & Noeske 2015 (10.1002/mrm.25440):
//!
//! P(t) = 1/SRmin * integral of S(u) c / (c + t - u)^2 du,
//!
//! with S the slew rate, c the chronaxie and SRmin = rheobase / effective coil length. P = 1 is the
//! mean threshold of the volunteers behind the parameters. A single ramp of duration d reaches
//! exactly the linear law G = SRmin (d + c). The axes add up as the root of the sum of squares.
//!
//! The kernel is a sum of exponentials, c/(c+t)^2 = integral of c s exp(-s(c+t)) ds, so one pass
//! along the waveform is enough, and a straight piece of gradient is integrated exactly.

use super::{MAX_GRADIENT, MAX_SLEW};
use crate::seq::{Sequence, Waveform};
use serde::{Deserialize, Serialize};

/// Share of the mean threshold that the normal operating mode of IEC 60601-2-33 allows.
pub const MAX_STIMULATION: f64 = 0.8;
/// Longest step in s between two looks at the stimulation while a gradient changes.
const LOOK: f64 = 10e-6;
/// Nodes of the kernel: ln(s c) from LOW, in steps of STEP.
const LOW: f64 = -14.0;
const STEP: f64 = 0.4;
const NODES: usize = 46;

/// One axis of a gradient system. The thresholds are optional; an axis in use without them is
/// not assessed unless the gradient system is marked `preclinical`.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    /// Minimum slew rate for stimulation with an endless ramp, SRmin.
    pub slew_min_t_per_m_per_s: Option<f64>,
    pub chronaxie_us: Option<f64>,
    /// Limits of the hardware on this axis; those of the design screening if omitted.
    pub gradient_mt_per_m: Option<f64>,
    pub slew_t_per_m_per_s: Option<f64>,
    /// Optional per-axis RMS gradient limit over one repeating cycle, in mT/m.
    #[serde(default)]
    pub gradient_rms_mt_per_m: Option<f64>,
    /// Optional maximum fraction of the cycle in (0, 1] during which this axis is active.
    #[serde(default)]
    pub gradient_duty_cycle_max: Option<f64>,
}

/// Forbidden mechanical / acoustic resonance band of a gradient coil.
/// Any axis whose in-band spectral RMS over one cycle exceeds `max_rms_mt_per_m` is rejected.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ForbiddenBand {
    pub low_hz: f64,
    pub high_hz: f64,
    pub max_rms_mt_per_m: f64,
}

/// Spectral RMS screening result for one forbidden acoustic/mechanical resonance band.
#[derive(Clone, Debug, Serialize)]
pub struct AcousticBandReport {
    pub low_hz: f64,
    pub high_hz: f64,
    pub max_rms_mt_per_m: f64,
    pub axis_rms_mt_per_m: [f64; 3],
    pub worst_rms_mt_per_m: f64,
    pub ratio: f64,
    pub exceeded: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradientSystem {
    pub name: String,
    /// Where the numbers come from, and which are assumptions.
    pub source: String,
    /// Preclinical small-animal or ex-vivo system: human PNS thresholds are optional.
    #[serde(default)]
    pub preclinical: bool,
    pub x: Axis,
    pub y: Axis,
    pub z: Axis,
    /// Optional mechanical/acoustic forbidden frequency bands (Hz) with max allowed in-band RMS.
    #[serde(default)]
    pub forbidden_bands: Vec<ForbiddenBand>,
    /// Optional sliding-window length in seconds for thermal gradient RMS screening
    /// (e.g. 60 s or 360 s; checked against each axis's `gradient_rms_mt_per_m`).
    #[serde(default)]
    pub rms_window_s: Option<f64>,
}

impl Axis {
    pub(super) fn threshold(&self) -> Option<(f64, f64)> {
        let good = |v: &f64| v.is_finite() && *v > 0.0;
        Some((self.slew_min_t_per_m_per_s.filter(good)?, self.chronaxie_us.filter(good)? * 1e-6))
    }

    /// Hardware limits in T/m and T/m/s. A value that is no positive number allows nothing.
    pub(super) fn hardware(&self) -> (f64, f64) {
        let or = |v: Option<f64>, unit: f64, usual: f64| {
            v.map_or(usual, |v| if v.is_finite() && v > 0.0 { v * unit } else { 0.0 })
        };
        (or(self.gradient_mt_per_m, 1e-3, MAX_GRADIENT), or(self.slew_t_per_m_per_s, 1.0, MAX_SLEW))
    }

    pub(super) fn has_duty_limits(&self) -> bool {
        self.gradient_rms_mt_per_m.is_some() || self.gradient_duty_cycle_max.is_some()
    }
}

impl GradientSystem {
    pub(super) fn axes(&self) -> [&Axis; 3] {
        [&self.x, &self.y, &self.z]
    }

    pub fn has_duty_limits(&self) -> bool {
        self.axes().iter().any(|a| a.has_duty_limits()) || self.rms_window_s.is_some()
    }

    pub fn has_any_pns_threshold(&self) -> bool {
        self.axes().iter().any(|a| a.slew_min_t_per_m_per_s.is_some() || a.chronaxie_us.is_some())
    }
}

/// Highest stimulation relative to the mean threshold.
#[derive(Clone, Debug, Serialize)]
pub struct Stimulation {
    pub system: String,
    pub source: String,
    /// x, y and z by themselves; null if the axis is used and its threshold is unknown.
    pub axes: [Option<f64>; 3],
    /// Root of the sum of squares, at the worst moment; null if any axis in use is unknown.
    pub combined: Option<f64>,
    /// When the worst moment comes, in s from the start of the cycle.
    pub time_s: f64,
    pub limit: f64,
}

struct Memory {
    /// 1/s, and the weight of each node over SRmin.
    nodes: Vec<(f64, f64)>,
    state: Vec<f64>,
    decay: Vec<f64>,
    step: f64,
}

impl Memory {
    fn new(slew_min: f64, c: f64) -> Memory {
        let nodes: Vec<_> = (0..NODES)
            .map(|k| {
                let s = (LOW + k as f64 * STEP).exp();
                // c s exp(-s c) ds with ds = s dx, and s in units of 1/c.
                (s / c, STEP * s * s * (-s).exp() / (c * slew_min))
            })
            .collect();
        Memory { state: vec![0.0; NODES], decay: vec![1.0; NODES], step: 0.0, nodes }
    }

    fn advance(&mut self, dt: f64, slew: f64) {
        if dt != self.step {
            self.step = dt;
            for (d, (s, _)) in self.decay.iter_mut().zip(&self.nodes) {
                *d = (-s * dt).exp_m1();
            }
        }
        for ((y, d), (s, _)) in self.state.iter_mut().zip(&self.decay).zip(&self.nodes) {
            *y += *d * (*y - slew / s);
        }
    }

    fn value(&self) -> f64 {
        self.state.iter().zip(&self.nodes).map(|(y, (_, w))| y * w).sum()
    }

    /// From the state after one cycle that began at rest to the state after endless repetition.
    /// A gradient that is still on at the `end` does not switch on again in the next cycle.
    fn settle(&mut self, cycle: f64, end: f64) {
        if !cycle.is_finite() || cycle <= 0.0 {
            return;
        }
        for (y, (s, _)) in self.state.iter_mut().zip(&self.nodes) {
            let decay = (-s * cycle).exp();
            *y = (*y - end * decay) / -(-s * cycle).exp_m1();
        }
    }
}

struct Peak {
    axes: [f64; 3],
    combined: f64,
    time: f64,
}

/// One cycle. A jump in the gradient adds its full size at once.
fn pass(traces: &[[Waveform; 3]], memory: &mut [Memory; 3], last: &mut [f64; 3], peak: &mut Peak) {
    let mut start = 0.0;
    let look = |memory: &[Memory; 3], time: f64, peak: &mut Peak| {
        let v: [f64; 3] = std::array::from_fn(|i| memory[i].value().abs());
        let all = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for (p, x) in peak.axes.iter_mut().zip(v) {
            *p = if x.is_nan() { f64::NAN } else { p.max(x) };
        }
        if all > peak.combined || all.is_nan() {
            (peak.combined, peak.time) = (all, time);
        }
    };
    for block in traces {
        let mut times: Vec<f64> = block.iter().flatten().map(|p| p.0).collect();
        times.sort_by(f64::total_cmp);
        times.dedup_by(|b, a| *b - *a <= 1e-9);
        let mut at = [0; 3];
        for (j, &t) in times.iter().enumerate() {
            // Values that change at this very moment.
            let mut jump = false;
            for i in 0..3 {
                while at[i] < block[i].len() && block[i][at[i]].0 <= t + 1e-9 {
                    let g = block[i][at[i]].1;
                    // Points on a ramp were already reached by the step before.
                    let step = g - last[i];
                    if step != 0.0 {
                        memory[i].state.iter_mut().for_each(|y| *y += step);
                        jump = true;
                        last[i] = g;
                    }
                    at[i] += 1;
                }
            }
            if jump {
                look(memory, start + t, peak);
            }
            let Some(&next) = times.get(j + 1) else { continue };
            let length = next - t;
            let slew: [f64; 3] = std::array::from_fn(|i| {
                let (Some(&a), Some(&b)) = (block[i].get(at[i] - 1), block[i].get(at[i])) else {
                    return 0.0;
                };
                let rate = (b.1 - a.1) / (b.0 - a.0);
                last[i] += rate * length;
                // The same number as in the file, so that rounding is no jump.
                if (b.0 - next).abs() <= 1e-9 {
                    last[i] = b.1;
                }
                rate
            });
            if slew == [0.0; 3] {
                // Only decay: look at ever longer steps.
                let (mut done, mut step) = (0.0, LOOK);
                while done < length {
                    let dt = step.min(length - done);
                    (0..3).for_each(|i| memory[i].advance(dt, 0.0));
                    (done, step) = (done + dt, 2.0 * step);
                    look(memory, start + t + done, peak);
                }
            } else {
                let parts = (length / LOOK - 1e-6).ceil().max(1.0);
                for p in 1..=parts as usize {
                    (0..3).for_each(|i| memory[i].advance(length / parts, slew[i]));
                    look(memory, start + t + p as f64 * length / parts, peak);
                }
            }
        }
        start += times.last().copied().unwrap_or(0.0);
    }
}

/// The highest stimulation of a cycle played once from rest and of one repeated without end.
pub fn stimulation(seq: &Sequence, system: &GradientSystem) -> Stimulation {
    let traces: Vec<_> =
        seq.blocks.iter().map(|b| [0, 1, 2].map(|axis| seq.gradient_trace(b, axis))).collect();
    let used = [0, 1, 2].map(|i| traces.iter().any(|block| block[i].iter().any(|p| p.1 != 0.0)));
    let thresholds = system.axes().map(Axis::threshold);
    // An unknown axis counts as zero while adding up, and its answer is withheld below.
    let mut memory = thresholds.map(|t| {
        let (slew_min, c) = t.unwrap_or((f64::INFINITY, 360e-6));
        Memory::new(slew_min, c)
    });
    let mut peak = Peak { axes: [0.0; 3], combined: 0.0, time: 0.0 };
    let mut last = [0.0; 3];
    pass(&traces, &mut memory, &mut last, &mut peak);
    for (m, end) in memory.iter_mut().zip(last) {
        m.settle(seq.duration(), end);
    }
    pass(&traces, &mut memory, &mut last, &mut peak);
    let known = |i: usize| !used[i] || thresholds[i].is_some();
    Stimulation {
        system: system.name.clone(),
        source: system.source.clone(),
        axes: std::array::from_fn(|i| known(i).then_some(peak.axes[i])),
        combined: (0..3).all(known).then_some(peak.combined),
        time_s: peak.time,
        limit: MAX_STIMULATION,
    }
}

/// Evaluates Parseval-exact per-axis gradient spectral RMS (mT/m) inside each forbidden mechanical
/// or acoustic resonance band over one repeating cycle.
pub fn acoustic_bands(
    seq: &Sequence,
    bands: &[ForbiddenBand],
) -> Result<Vec<AcousticBandReport>, String> {
    if bands.is_empty() {
        return Ok(Vec::new());
    }
    let cycle = seq.duration();
    if !cycle.is_finite() || cycle <= 0.0 {
        return Err("invalid cycle duration for the check of acoustic bands".into());
    }
    let mut f_top = 0.0_f64;
    for b in bands {
        if !b.low_hz.is_finite()
            || !b.high_hz.is_finite()
            || !b.max_rms_mt_per_m.is_finite()
            || b.low_hz < 0.0
            || b.high_hz <= b.low_hz
            || b.max_rms_mt_per_m <= 0.0
        {
            return Err("invalid forbidden acoustic frequency band in the gradient system".into());
        }
        f_top = f_top.max(b.high_hz);
    }
    // Sample finely enough to resolve `f_top` (at least 4x oversampling and <= 100 us) while
    // keeping FFT memory bounded (<= 2^20 samples = 16 MiB per buffer).
    let max_dt = (0.25 / f_top.max(1.0)).clamp(5e-6, 100e-6);
    let n_raw = (cycle / max_dt).ceil().max(16.0);
    if !n_raw.is_finite() || n_raw > (1usize << 20) as f64 {
        return Err("cycle too long for the FFT check of acoustic resonances".into());
    }
    let n = (n_raw as usize).next_power_of_two().min(1 << 20);
    let dt = cycle / n as f64;
    if f_top > 0.5 / dt {
        return Err(format!(
            "forbidden acoustic frequency band up to {f_top:.0} Hz lies above the Nyquist limit ({:.0} Hz)",
            0.5 / dt
        ));
    }
    let df = 1.0 / cycle;
    let half = n / 2;
    let inv_n2 = 1.0 / ((n as f64) * (n as f64));

    let mut block_starts = Vec::with_capacity(seq.blocks.len() + 1);
    let mut acc = 0.0;
    block_starts.push(0.0);
    for blk in &seq.blocks {
        acc += blk.duration;
        block_starts.push(acc);
    }

    let mut band_energy = vec![[0.0_f64; 3]; bands.len()];
    let mut buf = vec![[0.0_f64; 2]; n];
    for axis in 0..3 {
        if !seq.blocks.iter().any(|b| b.gradients[axis].is_some()) {
            continue;
        }
        let mut bi = 0usize;
        for (i, slot) in buf.iter_mut().enumerate() {
            let t = (i as f64 + 0.5) * dt;
            while bi + 1 < seq.blocks.len() && block_starts[bi + 1] <= t {
                bi += 1;
            }
            let val = seq.blocks[bi].gradients[axis].map_or(0.0, |gid| {
                crate::seq::eval_waveform(&seq.gradients[gid], t - block_starts[bi])
            });
            *slot = [val * 1e3, 0.0]; // mT/m
        }
        crate::hardware::pns::fft(&mut buf, false);
        for (bi_idx, band) in bands.iter().enumerate() {
            let k_lo = (band.low_hz / df).ceil().max(0.0) as usize;
            let k_hi = ((band.high_hz / df).floor() as usize).min(half);
            let mut sum = 0.0_f64;
            for (k, &[re, im]) in buf.iter().enumerate().take(k_hi + 1).skip(k_lo) {
                let weight = if k == 0 || k == half { 1.0 } else { 2.0 };
                sum += weight * (re * re + im * im) * inv_n2;
            }
            band_energy[bi_idx][axis] = sum;
        }
    }

    Ok(bands
        .iter()
        .zip(band_energy)
        .map(|(b, e)| {
            let axis_rms = e.map(f64::sqrt);
            let worst = axis_rms.into_iter().fold(0.0_f64, f64::max);
            let ratio = worst / b.max_rms_mt_per_m;
            AcousticBandReport {
                low_hz: b.low_hz,
                high_hz: b.high_hz,
                max_rms_mt_per_m: b.max_rms_mt_per_m,
                axis_rms_mt_per_m: axis_rms,
                worst_rms_mt_per_m: worst,
                ratio,
                exceeded: !ratio.is_finite() || ratio > 1.0 + super::ROUNDING,
            }
        })
        .collect())
}
