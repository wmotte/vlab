//! Peripheral nerve stimulation (PNS) screening for Pulseq sequences.
//!
//! Supports two standard literature models:
//! - `iec_hyperbolic`: IEC 60601-2-33 / Irnich & Schmitt (1995) hyperbolic
//!   strength-duration convolution with chronaxie and rheobase.
//! - `safe`: Hebrank & Gebhardt (2000) three-filter SAFE model.
//!
//! Both models take the highest response of a cycle that starts from rest and of one that repeats
//! without end, and reject gradient jumps (infinite slew rate).

use crate::{
    error::{Error, Kind},
    limits::{JUMP_T_PER_M, ROUNDING},
    seq::Sequence,
};
use serde::{Deserialize, Serialize};

/// Switch to rasterized FFT convolution above this many nonzero-slew segments
/// so long arbitrary sequences stay O(N log N).
const EXACT_SEGMENT_LIMIT: usize = 4096;
/// Maximum FFT length in rasterized IEC PNS evaluation (guards memory: two buffers of 64 MiB).
const MAX_PNS_FFT: usize = 1 << 22;
/// Maximum number of evaluation timestamps in exact/SAFE PNS (guards memory).
const MAX_EVAL_TIMES: usize = 1 << 20;

#[derive(Clone, Debug, Deserialize)]
pub struct PnsModel {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub source: String,
    /// Stimulation threshold limit in percent (e.g. 80.0 for IEC Normal Mode,
    /// 100.0 for First Level Controlled Mode). `vlab check` allows at most 80.0 unless the coil is
    /// preclinical.
    pub limit_percent: f64,
    /// Optional inter-subject population coefficient of variation (e.g. `0.25`) for reporting
    /// 5th/50th/95th percentile volunteer stimulation bands alongside the nominal median peak.
    #[serde(default)]
    pub population_cv: Option<f64>,
    #[serde(flatten)]
    pub kind: PnsKind,
}

/// Population stimulation percentile band derived from inter-subject threshold variability.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct PnsPopulationBand {
    /// Coefficient of variation assumed for volunteer PNS thresholds.
    pub cv: f64,
    /// Peak response for a sensitive 5th-percentile subject (`peak / (1 - 1.64485 * cv)`).
    pub p05_peak_percent: f64,
    /// Median (50th-percentile) peak response (`== peak_percent`).
    pub p50_peak_percent: f64,
    /// Peak response for a less-sensitive 95th-percentile subject (`peak / (1 + 1.64485 * cv)`).
    pub p95_peak_percent: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum PnsKind {
    /// IEC 60601-2-33 hyperbolic nerve response kernel:
    /// R_a(t) = (alpha_a / rheobase) * int_{-inf}^t S_a(u) * c / (c + t - u)^2 du.
    /// For a single constant ramp of duration dt, delta_G_thresh = (rheobase / alpha) * (c + dt).
    IecHyperbolic {
        /// dB/dt rheobase in T/s (e.g. 20.0 T/s in IEC 60601-2-33).
        rheobase_t_per_s: f64,
        /// Chronaxie time constant in seconds (e.g. 0.00036 s in IEC 60601-2-33).
        chronaxie_s: f64,
        /// Effective dB/dt per unit gradient slew rate per axis [x, y, z], in metres. Zero means
        /// that the threshold of the axis is unknown.
        axis_scale_m: [f64; 3],
    },
    /// IEC 60601-2-33 hyperbolic nerve response with independent per-axis chronaxie constants
    /// `[cx, cy, cz]` (e.g. head-gradient insert vs body coil axes).
    IecPerAxis { rheobase_t_per_s: f64, chronaxie_per_axis_s: [f64; 3], axis_scale_m: [f64; 3] },
    /// Hebrank & Gebhardt (2000) SAFE 3-filter model per axis.
    Safe { axes: [SafeAxis; 3] },
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafeAxis {
    /// Three RC filter time constants [tau1, tau2, tau3] in seconds.
    pub tau_s: [f64; 3],
    /// Filter weights [a1, a2, a3] (nonnegative, typically summing to 1).
    pub a: [f64; 3],
    /// Stimulation threshold slew scale in T/m/s (slew that gives 100% at DC).
    pub g_scale: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PnsReport {
    pub model: &'static str,
    /// NaN if an axis in use has no threshold, unless the other axes already exceed the limit.
    pub peak_percent: f64,
    /// NaN for an axis in use without a threshold.
    pub peak_per_axis_percent: [f64; 3],
    pub peak_time_s: f64,
    pub limit_percent: f64,
    pub ratio: f64,
    pub exceeded: bool,
    /// Axes in use without a threshold. If there are any, `exceeded` = false clears nothing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unknown_axes: Vec<&'static str>,
    /// Optional inter-subject 5th/50th/95th percentile response band when `population_cv` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub population_band: Option<PnsPopulationBand>,
}

impl PnsReport {
    /// Judges the peak against another limit in percent.
    pub fn limit(&mut self, limit_percent: f64) {
        self.limit_percent = limit_percent;
        self.ratio = self.peak_percent / limit_percent;
        self.exceeded = self.ratio > 1.0 + ROUNDING
            || (self.unknown_axes.is_empty() && !self.ratio.is_finite());
    }
}

#[derive(Clone, Copy, Debug)]
struct SlewSeg {
    t0: f64,
    t1: f64,
    slew: f64,
}

impl PnsModel {
    pub fn validate(&self) -> Result<(), Error> {
        if !self.limit_percent.is_finite() || self.limit_percent <= 0.0 {
            return Err(Kind::Usage.error("PNS limit_percent must be positive and finite"));
        }
        if let Some(cv) = self.population_cv
            && (!cv.is_finite() || cv < 0.0 || 1.6448536269514722 * cv >= 1.0)
        {
            return Err(Kind::Usage.error(
                "PNS population_cv must be finite and in [0, 0.6079) so the 5th percentile stays positive",
            ));
        }
        match &self.kind {
            PnsKind::IecHyperbolic { rheobase_t_per_s, chronaxie_s, axis_scale_m } => {
                if !rheobase_t_per_s.is_finite()
                    || *rheobase_t_per_s <= 0.0
                    || !chronaxie_s.is_finite()
                    || *chronaxie_s <= 0.0
                    || !axis_scale_m.iter().all(|v| v.is_finite() && *v >= 0.0)
                    || axis_scale_m.iter().all(|&v| v == 0.0)
                {
                    return Err(Kind::Usage.error(
                        "IEC PNS requires positive rheobase, positive chronaxie and nonnegative axis_scale_m",
                    ));
                }
            }
            PnsKind::IecPerAxis { rheobase_t_per_s, chronaxie_per_axis_s, axis_scale_m } => {
                if !rheobase_t_per_s.is_finite()
                    || *rheobase_t_per_s <= 0.0
                    || !chronaxie_per_axis_s.iter().all(|c| c.is_finite() && *c > 0.0)
                    || !axis_scale_m.iter().all(|v| v.is_finite() && *v >= 0.0)
                    || axis_scale_m.iter().all(|&v| v == 0.0)
                {
                    return Err(Kind::Usage.error(
                        "IEC per-axis PNS requires positive rheobase, positive per-axis chronaxies and nonnegative axis_scale_m",
                    ));
                }
            }
            PnsKind::Safe { axes } => {
                for ax in axes {
                    if !ax.g_scale.is_finite()
                        || ax.g_scale <= 0.0
                        || !ax.tau_s.iter().all(|t| t.is_finite() && *t > 0.0)
                        || !ax.a.iter().all(|w| w.is_finite() && *w >= 0.0)
                        || ax.a.iter().sum::<f64>() <= 0.0
                    {
                        return Err(Kind::Usage.error(
                            "SAFE PNS requires positive tau_s, positive g_scale and nonnegative weights",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn evaluate(&self, seq: &Sequence) -> Result<PnsReport, Error> {
        self.validate()?;
        let cycle = seq.duration();
        if !cycle.is_finite() || cycle <= 0.0 {
            return Err(Kind::Refused.error("sequence duration must be positive and finite"));
        }
        let (axes_segs, jumped) = extract_slew_segments(seq);
        let model_name = match self.kind {
            PnsKind::IecHyperbolic { .. } => "iec_hyperbolic",
            PnsKind::IecPerAxis { .. } => "iec_per_axis",
            PnsKind::Safe { .. } => "safe",
        };
        if jumped {
            let mut per_axis = [0.0; 3];
            for (a, segs) in axes_segs.iter().enumerate() {
                if segs.iter().any(|s| !s.slew.is_finite()) {
                    per_axis[a] = f64::INFINITY;
                }
            }
            return Ok(PnsReport {
                model: model_name,
                peak_percent: f64::INFINITY,
                peak_per_axis_percent: per_axis,
                peak_time_s: 0.0,
                limit_percent: self.limit_percent,
                ratio: f64::INFINITY,
                exceeded: true,
                unknown_axes: Vec::new(),
                population_band: None,
            });
        }
        let (peak_norm, peak_per_axis, peak_time) = match &self.kind {
            PnsKind::IecHyperbolic { rheobase_t_per_s, chronaxie_s, axis_scale_m } => {
                eval_iec(&axes_segs, cycle, *rheobase_t_per_s, [*chronaxie_s; 3], *axis_scale_m)?
            }
            PnsKind::IecPerAxis { rheobase_t_per_s, chronaxie_per_axis_s, axis_scale_m } => {
                // Exact time-synchronous 3D vector norm across per-axis chronaxies:
                // max_t sqrt(Rx(t)^2 + Ry(t)^2 + Rz(t)^2), without over-combining asynchronous peaks.
                eval_iec(
                    &axes_segs,
                    cycle,
                    *rheobase_t_per_s,
                    *chronaxie_per_axis_s,
                    *axis_scale_m,
                )?
            }
            PnsKind::Safe { axes } => eval_safe(&axes_segs, cycle, axes)?,
        };
        let peak_percent = 100.0 * peak_norm;
        let population_band = self.population_cv.map(|cv| {
            const Z95: f64 = 1.644_853_626_951_472_2;
            PnsPopulationBand {
                cv,
                p05_peak_percent: peak_percent / (1.0 - Z95 * cv),
                p50_peak_percent: peak_percent,
                p95_peak_percent: peak_percent / (1.0 + Z95 * cv),
            }
        });
        let mut report = PnsReport {
            model: model_name,
            peak_percent,
            peak_per_axis_percent: peak_per_axis.map(|v| 100.0 * v),
            peak_time_s: peak_time,
            limit_percent: self.limit_percent,
            ratio: f64::NAN,
            exceeded: false,
            unknown_axes: Vec::new(),
            population_band,
        };
        if let PnsKind::IecHyperbolic { axis_scale_m, .. }
        | PnsKind::IecPerAxis { axis_scale_m, .. } = &self.kind
        {
            for (a, name) in ["x", "y", "z"].into_iter().enumerate() {
                if axis_scale_m[a] == 0.0 && axes_segs[a].iter().any(|s| s.slew != 0.0) {
                    report.unknown_axes.push(name);
                    report.peak_per_axis_percent[a] = f64::NAN;
                }
            }
        }
        report.limit(self.limit_percent);
        if !report.unknown_axes.is_empty() && !report.exceeded {
            report.peak_percent = f64::NAN;
            report.peak_time_s = f64::NAN;
            report.ratio = f64::NAN;
            report.population_band = None;
        }
        Ok(report)
    }
}

/// Extracts merged piecewise-constant slew segments on `[0, cycle]` per axis.
/// Returns `(segments_per_axis, any_jump_or_nan)`.
fn extract_slew_segments(seq: &Sequence) -> ([Vec<SlewSeg>; 3], bool) {
    let mut out: [Vec<SlewSeg>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut jumped = false;
    let mut t_block = 0.0;
    let mut prev = [0.0_f64; 3];
    let mut first_val = [0.0_f64; 3];
    for (idx, block) in seq.blocks.iter().enumerate() {
        for axis in 0..3 {
            let pts = seq.gradient_trace(block, axis);
            if idx == 0 {
                first_val[axis] = pts[0].1;
                // Sequence starts from rest (0.0), matching `safety::gradient_extremes`.
                if !pts[0].1.is_finite() || pts[0].1.abs() > JUMP_T_PER_M {
                    jumped = true;
                    out[axis].push(SlewSeg { t0: 0.0, t1: 0.0, slew: f64::INFINITY });
                }
                prev[axis] = pts[0].1;
            } else {
                let dg = (pts[0].1 - prev[axis]).abs();
                if !dg.is_finite() || dg > JUMP_T_PER_M {
                    jumped = true;
                    out[axis].push(SlewSeg { t0: t_block, t1: t_block, slew: f64::INFINITY });
                }
            }
            for w in pts.windows(2) {
                let (a, b) = (w[0], w[1]);
                let dt = b.0 - a.0;
                let dg = b.1 - a.1;
                if !dt.is_finite() || !dg.is_finite() {
                    jumped = true;
                    out[axis].push(SlewSeg {
                        t0: t_block + a.0,
                        t1: t_block + b.0,
                        slew: f64::INFINITY,
                    });
                    continue;
                }
                if dt <= 1e-9 {
                    if dg.abs() > JUMP_T_PER_M {
                        jumped = true;
                        out[axis].push(SlewSeg {
                            t0: t_block + a.0,
                            t1: t_block + b.0,
                            slew: f64::INFINITY,
                        });
                    }
                    continue;
                }
                let slew = dg / dt;
                let t0 = t_block + a.0;
                let t1 = t_block + b.0;
                if let Some(last) = out[axis].last_mut()
                    && (last.t1 - t0).abs() <= 1e-11
                    && (last.slew - slew).abs() <= 1e-9 * slew.abs().max(1.0)
                {
                    last.t1 = t1;
                } else {
                    out[axis].push(SlewSeg { t0, t1, slew });
                }
            }
            prev[axis] = pts[pts.len() - 1].1;
        }
        t_block += block.duration;
    }
    // Check continuity across the periodic cycle boundary (end of cycle -> start of next cycle).
    for axis in 0..3 {
        let dg = (first_val[axis] - prev[axis]).abs();
        if !dg.is_finite() || dg > JUMP_T_PER_M {
            jumped = true;
            out[axis].push(SlewSeg { t0: t_block, t1: t_block, slew: f64::INFINITY });
        }
    }
    (out, jumped)
}

/// Builds evaluation timestamps across `[0, cycle]` containing all segment knots
/// plus sub-grid points during active slew intervals so multi-axis vector peaks
/// are captured accurately.
fn eval_times(axes: &[Vec<SlewSeg>; 3], cycle: f64, max_step: f64) -> Result<Vec<f64>, Error> {
    let mut times = vec![0.0, cycle];
    for segs in axes {
        for s in segs {
            times.push(s.t0);
            times.push(s.t1);
            if s.slew.abs() > 1e-9 {
                let dt = s.t1 - s.t0;
                if dt > max_step {
                    let n = (dt / max_step).ceil().min(2048.0) as usize;
                    if times.len().saturating_add(n) > MAX_EVAL_TIMES {
                        return Err(Kind::Refused.error("too many evaluation points for PNS"));
                    }
                    for k in 1..n {
                        times.push(s.t0 + dt * (k as f64 / n as f64));
                    }
                }
            }
            if times.len() > MAX_EVAL_TIMES {
                return Err(Kind::Refused.error("too many evaluation points for PNS"));
            }
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);
    Ok(times)
}

/// Exact IEC 60601-2-33 hyperbolic response evaluation using an O(1)-memory modular
/// sliding window over periodic cycles, supporting shared or per-axis chronaxies synchronously.
fn eval_iec(
    axes: &[Vec<SlewSeg>; 3],
    cycle: f64,
    rheobase: f64,
    chronaxie: [f64; 3],
    axis_scale: [f64; 3],
) -> Result<(f64, [f64; 3], f64), Error> {
    let nonzero: [Vec<SlewSeg>; 3] = std::array::from_fn(|a| {
        axes[a].iter().copied().filter(|s| s.slew.abs() > 1e-12 && s.t1 > s.t0).collect()
    });
    let total_nonzero: usize = nonzero.iter().map(Vec::len).sum();
    if total_nonzero == 0 {
        return Ok((0.0, [0.0; 3], 0.0));
    }
    let min_c = chronaxie.into_iter().fold(f64::INFINITY, f64::min);
    let max_c = chronaxie.into_iter().fold(0.0_f64, f64::max);
    // Tail beyond 2000 * chronaxie is bounded by 2 / 2001^2 < 5e-7 of a full step.
    let lookback_per_axis = chronaxie.map(|c| 2000.0 * c);
    let extra_cycles = ((2000.0 * max_c) / cycle).ceil().min(200.0) as i64;
    if total_nonzero > EXACT_SEGMENT_LIMIT
        || total_nonzero.saturating_mul((extra_cycles + 1) as usize) > 100_000
    {
        return eval_iec_raster(&nonzero, cycle, rheobase, chronaxie, axis_scale);
    }
    let step = (min_c * 0.25).clamp(20e-6, 200e-6);
    let times = match eval_times(axes, cycle, step) {
        Ok(t) => t,
        Err(_) => return eval_iec_raster(&nonzero, cycle, rheobase, chronaxie, axis_scale),
    };

    // Virtual periodic segment lookup: index `idx` (possibly negative) maps to
    // cycle `q = idx.div_euclid(m)` and segment `r = idx.rem_euclid(m)`.
    let seg_at = |segs: &[SlewSeg], idx: i64| -> SlewSeg {
        let m = segs.len() as i64;
        let q = idx.div_euclid(m);
        let r = idx.rem_euclid(m) as usize;
        let s = segs[r];
        let shift = q as f64 * cycle;
        SlewSeg { t0: s.t0 + shift, t1: s.t1 + shift, slew: s.slew }
    };

    let mut lo: [i64; 3] = std::array::from_fn(|a| -extra_cycles * nonzero[a].len() as i64);
    let mut hi: [i64; 3] = lo;
    let max_idx: [i64; 3] = std::array::from_fn(|a| nonzero[a].len() as i64);

    let mut peak_norm = 0.0_f64;
    let mut peak_axis = [0.0_f64; 3];
    let mut peak_time = 0.0_f64;
    for &t in &times {
        // From rest, and in the steady state.
        let mut r = [[0.0_f64; 2]; 3];
        for a in 0..3 {
            if axis_scale[a] == 0.0 || nonzero[a].is_empty() {
                continue;
            }
            let c = chronaxie[a];
            let cutoff = t - lookback_per_axis[a];
            let segs = &nonzero[a];
            while hi[a] < max_idx[a] && seg_at(segs, hi[a]).t0 < t {
                hi[a] += 1;
            }
            while lo[a] < hi[a] && seg_at(segs, lo[a]).t1 < cutoff {
                lo[a] += 1;
            }
            let sum = |from: i64, to: i64| {
                let mut sum = 0.0;
                for idx in from..to {
                    let s = seg_at(segs, idx);
                    let u1 = s.t1.min(t);
                    if u1 <= s.t0 {
                        continue;
                    }
                    // Exact integral of c / (c + t - u)^2 du from t0 to u1:
                    let k = c / (c + (t - u1)) - c / (c + (t - s.t0));
                    sum += s.slew * k;
                }
                sum * (axis_scale[a] / rheobase)
            };
            // Segments with a negative index belong to earlier cycles.
            let this_cycle = lo[a].max(0).min(hi[a]);
            let first = sum(this_cycle, hi[a]);
            r[a] = [first, sum(lo[a], this_cycle) + first];
            peak_axis[a] = peak_axis[a].max(r[a][0].abs()).max(r[a][1].abs());
        }
        let norm = highest_norm(&r);
        if norm > peak_norm {
            peak_norm = norm;
            peak_time = t.rem_euclid(cycle);
        }
    }
    Ok((peak_norm, peak_axis, peak_time))
}

/// Highest vector sum of three axes over two histories, [axis][history].
fn highest_norm(r: &[[f64; 2]; 3]) -> f64 {
    let sum = |h: usize| r.iter().map(|v| v[h] * v[h]).sum::<f64>();
    sum(0).max(sum(1)).sqrt()
}

/// O(N log N) rasterized FFT evaluation of IEC hyperbolic PNS for very long arbitrary sequences,
/// supporting shared or per-axis chronaxies synchronously.
fn eval_iec_raster(
    nonzero: &[Vec<SlewSeg>; 3],
    cycle: f64,
    rheobase: f64,
    chronaxie: [f64; 3],
    axis_scale: [f64; 3],
) -> Result<(f64, [f64; 3], f64), Error> {
    let min_c = chronaxie.into_iter().fold(f64::INFINITY, f64::min);
    let max_c = chronaxie.into_iter().fold(0.0_f64, f64::max);
    // The peaks lie at the corners of the waveform, which are on the gradient raster of 10 us. A
    // grid that misses them loses up to 2 % of the peak.
    let dt = if min_c < 200e-6 { 5e-6 } else { 10e-6 };
    let n_cycle_f = (cycle / dt).round();
    if !n_cycle_f.is_finite() || n_cycle_f > (MAX_PNS_FFT / 2) as f64 {
        return Err(Kind::Refused.error("sequence too long for rasterized PNS evaluation"));
    }
    let n_cycle = (n_cycle_f as usize).max(1);
    let dt = cycle / n_cycle as f64;
    let lookback = (1000.0 * max_c).max(cycle);
    let n_kern = ((lookback / dt).ceil() as usize).min(1 << 19).max(n_cycle);
    let n_fft = n_cycle
        .checked_add(n_kern)
        .and_then(usize::checked_next_power_of_two)
        .filter(|&n| n <= MAX_PNS_FFT)
        .ok_or_else(|| Kind::Refused.error("FFT buffer exceeds rasterized PNS memory limit"))?;
    let plan = Radix2Plan::new(n_fft);
    let mut kern = vec![[0.0; 2]; n_fft];
    let mut last_c = f64::NAN;

    let mut norm_sq = vec![[0.0_f64; 2]; n_cycle];
    let mut s_one = vec![0.0_f64; n_cycle];
    let mut buf = vec![[0.0; 2]; n_fft];
    let mut peak_axis = [0.0_f64; 3];
    for a in 0..3 {
        if axis_scale[a] == 0.0 || nonzero[a].is_empty() {
            continue;
        }
        let c = chronaxie[a];
        if (c - last_c).abs() > 1e-15 || !last_c.is_finite() {
            kern.fill([0.0; 2]);
            for (k, slot) in kern.iter_mut().enumerate().take(n_kern) {
                let u0 = k as f64 * dt;
                let u1 = (k + 1) as f64 * dt;
                slot[0] = c / (c + u0) - c / (c + u1);
            }
            plan.run(&mut kern, false);
            last_c = c;
        }
        s_one.fill(0.0);
        for &seg in &nonzero[a] {
            let i0 = ((seg.t0 / dt).floor() as usize).min(n_cycle - 1);
            let i1 = ((seg.t1 / dt).ceil() as usize).min(n_cycle);
            for (i, slot) in s_one.iter_mut().enumerate().take(i1).skip(i0) {
                let from = (i as f64 * dt).max(seg.t0);
                let to = ((i + 1) as f64 * dt).min(seg.t1);
                if to > from {
                    *slot += seg.slew * (to - from) / dt;
                }
            }
        }
        let total = n_kern + n_cycle;
        let shift = n_cycle - (n_kern % n_cycle);
        for (i, slot) in buf.iter_mut().enumerate().take(total) {
            // The steady state is the real part, the cycle from rest the imaginary part: the
            // kernel is real and keeps them apart.
            let rest = if i >= n_kern { s_one[i - n_kern] } else { 0.0 };
            *slot = [s_one[(i + shift) % n_cycle], rest];
        }
        buf[total..].fill([0.0; 2]);
        plan.run(&mut buf, false);
        for (b, k) in buf.iter_mut().zip(&kern) {
            *b = [b[0] * k[0] - b[1] * k[1], b[0] * k[1] + b[1] * k[0]];
        }
        plan.run(&mut buf, true);
        let scale = axis_scale[a] / rheobase;
        for (i, nsq) in norm_sq.iter_mut().enumerate() {
            for (sum, value) in nsq.iter_mut().zip(buf[n_kern + i]) {
                let val = value * scale;
                *sum += val * val;
                peak_axis[a] = peak_axis[a].max(val.abs());
            }
        }
    }
    let mut peak_sq = 0.0_f64;
    let mut peak_time = 0.0_f64;
    for (i, &[rest, steady]) in norm_sq.iter().enumerate() {
        let sq = rest.max(steady);
        if sq > peak_sq {
            peak_sq = sq;
            peak_time = (i as f64 + 1.0) * dt;
        }
    }
    Ok((peak_sq.sqrt(), peak_axis, peak_time.rem_euclid(cycle)))
}

/// Exact evaluation of the 3-filter SAFE model (Hebrank & Gebhardt 2000) from rest and in the
/// periodic steady state, streaming all three axes in O(1) extra memory.
fn eval_safe(
    axes_segs: &[Vec<SlewSeg>; 3],
    cycle: f64,
    axes: &[SafeAxis; 3],
) -> Result<(f64, [f64; 3], f64), Error> {
    let min_tau = axes.iter().flat_map(|ax| ax.tau_s).fold(f64::INFINITY, f64::min);
    let step = (min_tau * 0.25).clamp(10e-6, 100e-6);
    let times = eval_times(axes_segs, cycle, step)?;

    let advance = |states: &mut [[f64; 3]], cfg: &SafeAxis, dt: f64, s: f64| {
        if dt <= 0.0 {
            return;
        }
        let inputs = [s, s.abs(), s];
        for k in 0..3 {
            let one_minus_e = -(-dt / cfg.tau_s[k]).exp_m1();
            let e = 1.0 - one_minus_e;
            for y in states.iter_mut() {
                y[k] = y[k] * e + inputs[k] * one_minus_e;
            }
        }
    };
    let score = |y: [f64; 3], cfg: &SafeAxis| -> f64 {
        (cfg.a[0] * y[0].abs() + cfg.a[1] * y[1] + cfg.a[2] * y[2].abs()) / cfg.g_scale
    };

    // Pass 1: exact periodic steady-state initial state directly over coarse `axes_segs` (zero alloc).
    let mut y = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        let cfg = &axes[a];
        let state = std::slice::from_mut(&mut y[a]);
        let mut t_cur = 0.0;
        for seg in &axes_segs[a] {
            if seg.t0 > t_cur {
                advance(state, cfg, seg.t0 - t_cur, 0.0);
            }
            advance(state, cfg, seg.t1 - seg.t0, seg.slew);
            t_cur = seg.t1;
        }
        if cycle > t_cur {
            advance(state, cfg, cycle - t_cur, 0.0);
        }
        for k in 0..3 {
            let denom = -(-cycle / cfg.tau_s[k]).exp_m1();
            state[0][k] = if denom > 0.0 { state[0][k] / denom } else { 0.0 };
        }
    }

    // Pass 2: stream all 3 axes simultaneously across `times` with O(1) extra memory and
    // cached `(last_dt -> one_minus_e)` so uniform ramp sub-steps avoid 9 exp_m1 calls/step.
    let mut seg_idx = [0usize; 3];
    let mut peak_axis = [0.0_f64; 3];
    let mut last_dt = -1.0_f64;
    let mut cached_one_minus_e = [[0.0_f64; 3]; 3];
    // Per axis the state from rest and the one of the steady state.
    let mut y = y.map(|steady| [[0.0; 3], steady]);
    let mut r = [[0.0_f64; 2]; 3];
    for a in 0..3 {
        r[a] = y[a].map(|y| score(y, &axes[a]));
        peak_axis[a] = r[a][1];
    }
    let mut peak_norm = highest_norm(&r);
    let mut peak_time = 0.0_f64;

    for w in times.windows(2) {
        let dt = w[1] - w[0];
        if dt > 0.0 && (dt - last_dt).abs() > 1e-15 {
            for a in 0..3 {
                for k in 0..3 {
                    cached_one_minus_e[a][k] = -(-dt / axes[a].tau_s[k]).exp_m1();
                }
            }
            last_dt = dt;
        }
        let mid = 0.5 * (w[0] + w[1]);
        for a in 0..3 {
            let segs = &axes_segs[a];
            while seg_idx[a] + 1 < segs.len() && segs[seg_idx[a]].t1 <= mid {
                seg_idx[a] += 1;
            }
            let s = segs
                .get(seg_idx[a])
                .filter(|s| mid >= s.t0 - 1e-11 && mid <= s.t1 + 1e-11)
                .map_or(0.0, |s| s.slew);
            if dt > 0.0 {
                let inputs = [s, s.abs(), s];
                for k in 0..3 {
                    let one_minus_e = cached_one_minus_e[a][k];
                    let e = 1.0 - one_minus_e;
                    for st in y[a].iter_mut() {
                        st[k] = st[k] * e + inputs[k] * one_minus_e;
                    }
                }
            }
            r[a] = y[a].map(|y| score(y, &axes[a]));
            peak_axis[a] = peak_axis[a].max(r[a][0]).max(r[a][1]);
        }
        let norm = highest_norm(&r);
        if norm > peak_norm {
            peak_norm = norm;
            peak_time = w[1].rem_euclid(cycle);
        }
    }
    Ok((peak_norm, peak_axis, peak_time))
}

/// Reusable radix-2 Cooley-Tukey FFT plan and helper (canonical definition in `vlab_primitives::fft`).
pub use vlab_primitives::fft::{Radix2Plan, fft_radix2_planned as fft};

/// IEC 60601-2-33 §201.12.4.105 cardiac stimulation screening:
/// uses the exact exponential strength-duration kernel `h(t) = (1/tau_c) exp(-t/tau_c)` with
/// `tau_c = 3.0 ms` and rheobase `20.0 T/s`, yielding step threshold `20 / (1 - exp(-t / 3 ms))`
/// (`limit = 100%` of the cardiac stimulation threshold, strictly enforced at all operating modes).
pub fn evaluate_cardiac_stimulation(
    seq: &Sequence,
    axis_scale_m: [f64; 3],
) -> Result<PnsReport, Error> {
    const RHEOBASE: f64 = 20.0;
    const TAU_C: f64 = 3.0e-3;
    if !axis_scale_m.iter().all(|v| v.is_finite() && *v >= 0.0)
        || axis_scale_m.iter().all(|&v| v == 0.0)
    {
        return Err(Kind::Usage.error(
            "cardiac stimulation requires finite nonnegative axis_scale_m with at least one positive axis",
        ));
    }
    let cycle = seq.duration();
    if !cycle.is_finite() || cycle <= 0.0 {
        return Err(Kind::Refused.error("sequence duration must be positive and finite"));
    }
    let (axes_segs, jumped) = extract_slew_segments(seq);
    if jumped {
        let mut per_axis = [0.0; 3];
        for (a, segs) in axes_segs.iter().enumerate() {
            if segs.iter().any(|s| !s.slew.is_finite()) {
                per_axis[a] = f64::INFINITY;
            }
        }
        return Ok(PnsReport {
            model: "iec_cardiac_exponential",
            peak_percent: f64::INFINITY,
            peak_per_axis_percent: per_axis,
            peak_time_s: 0.0,
            limit_percent: 100.0,
            ratio: f64::INFINITY,
            exceeded: true,
            unknown_axes: Vec::new(),
            population_band: None,
        });
    }
    // Collect unique event endpoints across all axes; on each constant-slew interval the leaky
    // exponential integrator is monotonic so extrema occur at endpoints.
    let mut knots = vec![0.0, cycle];
    for segs in &axes_segs {
        for s in segs {
            knots.push(s.t0.clamp(0.0, cycle));
            knots.push(s.t1.clamp(0.0, cycle));
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    // First pass from rest computes r_1(T); steady-state initial condition is r_1(T)/(1 - exp(-T/tau)).
    let advance = |r0: [f64; 3]| -> ([f64; 3], f64, [f64; 3], f64) {
        let mut r = r0;
        let mut idx = [0usize; 3];
        let mut peak_norm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let mut peak_axis = [r[0].abs(), r[1].abs(), r[2].abs()];
        let mut peak_time = 0.0;
        for w in knots.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            let dt = t1 - t0;
            if dt <= 1e-15 {
                continue;
            }
            let mid = 0.5 * (t0 + t1);
            let e = (-dt / TAU_C).exp();
            let one_m_e = -(-dt / TAU_C).exp_m1();
            for a in 0..3 {
                if axis_scale_m[a] <= 0.0 {
                    r[a] = 0.0;
                    continue;
                }
                let segs = &axes_segs[a];
                while idx[a] < segs.len() && segs[idx[a]].t1 <= t0 + 1e-12 {
                    idx[a] += 1;
                }
                let slew =
                    if idx[a] < segs.len() && segs[idx[a]].t0 <= mid && mid <= segs[idx[a]].t1 {
                        segs[idx[a]].slew
                    } else {
                        0.0
                    };
                r[a] = r[a] * e + (slew * axis_scale_m[a] / RHEOBASE) * one_m_e;
                peak_axis[a] = peak_axis[a].max(r[a].abs());
            }
            let norm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            if norm > peak_norm {
                peak_norm = norm;
                peak_time = t1.rem_euclid(cycle);
            }
        }
        (r, peak_norm, peak_axis, peak_time)
    };
    let (end1, pn1, pa1, pt1) = advance([0.0; 3]);
    let denom = -(-cycle / TAU_C).exp_m1();
    let r_ss0 = if denom > 1e-15 { end1.map(|v| v / denom) } else { [0.0; 3] };
    let (_, pn_ss, pa_ss, pt_ss) = advance(r_ss0);
    let (peak_norm, peak_time) = if pn_ss > pn1 { (pn_ss, pt_ss) } else { (pn1, pt1) };
    let peak_axis = [0, 1, 2].map(|a| pa1[a].max(pa_ss[a]));
    let mut report = PnsReport {
        model: "iec_cardiac_exponential",
        peak_percent: 100.0 * peak_norm,
        peak_per_axis_percent: peak_axis.map(|v| 100.0 * v),
        peak_time_s: peak_time,
        limit_percent: 100.0,
        ratio: f64::NAN,
        exceeded: false,
        unknown_axes: Vec::new(),
        population_band: None,
    };
    for (a, name) in ["x", "y", "z"].into_iter().enumerate() {
        if axis_scale_m[a] == 0.0 && axes_segs[a].iter().any(|s| s.slew != 0.0) {
            report.unknown_axes.push(name);
            report.peak_per_axis_percent[a] = f64::NAN;
        }
    }
    report.limit(100.0);
    if !report.unknown_axes.is_empty() && !report.exceeded {
        report.peak_percent = f64::NAN;
        report.peak_time_s = f64::NAN;
        report.ratio = f64::NAN;
    }
    Ok(report)
}

/// 0D Pennes bioheat temperature rise estimator (`dT(t)` in degrees Celsius) from a time series
/// of local/head SAR values `sar_w_per_kg` sampled at uniform step `dt_s`:
/// `c_p d(dT)/dt = SAR(t) - c_p * perfusion_s_inv * dT`, integrated exactly per step via
/// exponential Euler.
///
/// Typical human brain parameters: `c_p_j_kg_k = 3650.0` J/(kg K),
/// `perfusion_s_inv = 0.008` s^-1 (steady-state `dT_inf = SAR / (c_p * w_b) ~= 0.034 C / (W/kg)`).
pub fn estimate_pennes_temp_rise_c(
    sar_w_per_kg: &[f64],
    dt_s: f64,
    perfusion_s_inv: f64,
    c_p_j_kg_k: f64,
) -> Result<Vec<f64>, Error> {
    if !(dt_s.is_finite()
        && dt_s > 0.0
        && perfusion_s_inv.is_finite()
        && perfusion_s_inv >= 0.0
        && c_p_j_kg_k.is_finite()
        && c_p_j_kg_k > 0.0)
    {
        return Err(Kind::Usage.error(
            "estimate_pennes_temp_rise_c requires positive dt_s and c_p_j_kg_k, and perfusion >= 0",
        ));
    }
    if !sar_w_per_kg.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(Kind::Usage.error("sar_w_per_kg values must be finite and >= 0"));
    }
    let mut out = Vec::with_capacity(sar_w_per_kg.len());
    let mut dt_c = 0.0_f64;
    let decay = (-perfusion_s_inv * dt_s).exp();
    let gain = if perfusion_s_inv > 1e-12 {
        (1.0 - decay) / (c_p_j_kg_k * perfusion_s_inv)
    } else {
        dt_s / c_p_j_kg_k
    };
    for &sar in sar_w_per_kg {
        dt_c = dt_c * decay + sar * gain;
        out.push(dt_c);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trap_seq(async_xy: bool) -> Sequence {
        // Two 40 mT/m trapezoids (0.2 ms rise/fall, 0.4 ms flat) on X and Y: either separated by
        // 50 ms (`async_xy = true`) or simultaneous (`async_xy = false`), total cycle 100 ms.
        let g_hz_m = 0.04 * vlab_primitives::GAMMA_HZ_PER_T;
        let blocks = if async_xy {
            "1 80 0 1 0 0 0 0\n2 4920 0 0 0 0 0 0\n3 80 0 0 2 0 0 0\n4 4920 0 0 0 0 0 0\n"
        } else {
            "1 80 0 1 2 0 0 0\n2 9920 0 0 0 0 0 0\n"
        };
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n\
             [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\n\
             RadiofrequencyRasterTime 1e-06\nAdcRasterTime 1e-07\n\n\
             [BLOCKS]\n{blocks}\n\
             [TRAP]\n1 {g_hz_m:.6} 200 400 200 0\n2 {g_hz_m:.6} 200 400 200 0\n"
        );
        crate::seq::parse(&text, 7.0).unwrap()
    }

    #[test]
    fn iec_per_axis_is_time_synchronous_not_asynchronous_quadrature() {
        let model = PnsModel {
            name: "test-per-axis".into(),
            source: "unit-test".into(),
            limit_percent: 80.0,
            population_cv: Some(0.20),
            kind: PnsKind::IecPerAxis {
                rheobase_t_per_s: 20.0,
                chronaxie_per_axis_s: [0.0005, 0.0007, 0.0006],
                axis_scale_m: [0.25, 0.25, 0.25],
            },
        };
        // Asynchronous ramps separated by 50 ms (>> chronaxie): the old buggy implementation
        // combined peak_x and peak_y in quadrature (sqrt(px^2 + py^2) ~ 1.41x too high).
        let seq_async = trap_seq(true);
        let rep_async = model.evaluate(&seq_async).unwrap();
        let px = rep_async.peak_per_axis_percent[0];
        let py = rep_async.peak_per_axis_percent[1];
        let naive_quad = px.hypot(py);
        let max_single = px.max(py);
        assert!(
            (rep_async.peak_percent - max_single).abs() < 0.05,
            "async peak {} should match max_single {} (old buggy quad would be {})",
            rep_async.peak_percent,
            max_single,
            naive_quad
        );
        assert!(naive_quad > rep_async.peak_percent * 1.25);

        // Simultaneous ramps: vector norm genuinely combines both axes (~sqrt(px^2 + py^2)).
        let seq_sync = trap_seq(false);
        let rep_sync = model.evaluate(&seq_sync).unwrap();
        assert!(
            (rep_sync.peak_percent
                - rep_sync.peak_per_axis_percent[0].hypot(rep_sync.peak_per_axis_percent[1]))
            .abs()
                < 0.05,
            "sync peak {} vs quad {}",
            rep_sync.peak_percent,
            rep_sync.peak_per_axis_percent[0].hypot(rep_sync.peak_per_axis_percent[1])
        );

        // Verify population percentile band ordering: p05 > p50 > p95.
        let band = rep_sync.population_band.expect("population_band populated");
        assert!((band.p50_peak_percent - rep_sync.peak_percent).abs() < 1e-12);
        assert!(band.p05_peak_percent > band.p50_peak_percent);
        assert!(band.p95_peak_percent < band.p50_peak_percent);

        // Adversarial population_cv >= 1/1.64485 rejected cleanly.
        let bad = PnsModel { population_cv: Some(0.65), ..model };
        assert!(bad.validate().is_err());
    }
}
