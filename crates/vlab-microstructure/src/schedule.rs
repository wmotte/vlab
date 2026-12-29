use std::f64::consts::TAU;
use vlab_primitives::GAMMA;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{cross3, dot3, scale3};
use vlab_pulseq::seq::{RfEvent, RfUse, Sequence, Waveform};

use super::GradientSchedule;

const MAX_STEPS: usize = 2_000_000;
/// Below this flip angle a refocusing pulse loses more than 2% of the echo: `sin^2(flip / 2)`.
const MIN_REFOCUSING_DEG: f64 = 164.0;
/// Steps per period of an oscillating gradient: the mean over a step then follows the waveform to
/// within 0.1% in b.
const STEPS_PER_PERIOD: f64 = 100.0;

pub(super) type Basis3 = ([f64; 3], [f64; 3], [f64; 3]);

pub(super) struct DiscretizedSchedule {
    pub(super) dt_s: f64,
    pub(super) waves: Vec<[f64; 3]>,
    pub(super) b_val: f64,
    pub(super) q_peak: f64,
}

/// Gradient waveform of a Pulseq sequence as the transverse magnetisation feels it, from the centre
/// of the excitation to the centre of the first readout (or the end if there is none).
#[derive(Clone, Debug)]
pub struct SequenceSchedule {
    /// Signed by the refocusing pulses; every step holds the exact mean gradient over that step.
    pub schedule: GradientSchedule,
    /// Refocusing times from the start of the schedule, in seconds.
    pub refocus_times_s: Vec<f64>,
    /// What this schedule leaves out of the sequence.
    pub warnings: Vec<String>,
}

/// `n` equal steps from `start`, in seconds.
pub(super) struct StepGrid {
    pub(super) start: f64,
    pub(super) step: f64,
    pub(super) n: usize,
}

impl StepGrid {
    /// Hand `add(k, mean)` the part of `wave` (times from `t_block`) between `from` and `to`,
    /// integrated over every step `k` and divided by its length: the area stays exact.
    pub(super) fn add_mean(
        &self,
        wave: &Waveform,
        t_block: f64,
        [from, to]: [f64; 2],
        mut add: impl FnMut(usize, f64),
    ) {
        for w in wave.windows(2) {
            let ((t0, g0), (t1, g1)) = (w[0], w[1]);
            let (mut a, to) = ((t_block + t0).max(from), (t_block + t1).min(to));
            if t1 <= t0 || to <= a {
                continue;
            }
            let slope = (g1 - g0) / (t1 - t0);
            let first = (((a - self.start) / self.step).max(0.0) as usize).min(self.n - 1);
            for k in first..self.n {
                let edge = self.start + (k + 1) as f64 * self.step;
                let b = if k + 1 < self.n { to.min(edge) } else { to };
                if b > a {
                    add(k, (g0 + slope * (0.5 * (a + b) - t_block - t0)) * (b - a) / self.step);
                    a = b;
                }
                if a >= to {
                    break;
                }
            }
        }
    }
}

/// What a pulse does to magnetisation that is already transverse.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum PulseRole {
    Excites,
    Refocuses,
    Prepares,
}

/// The declared use decides; without one, the flip angle that the pulse gives on its own frequency.
pub(super) fn pulse_role(ev: &RfEvent) -> PulseRole {
    match ev.use_ {
        RfUse::Excitation => return PulseRole::Excites,
        RfUse::Refocusing => return PulseRole::Refocuses,
        RfUse::Inversion | RfUse::Saturation | RfUse::Preparation | RfUse::Other => {
            return PulseRole::Prepares;
        }
        RfUse::Undefined => {}
    }
    if flip_angle_deg(ev) >= 135.0 { PulseRole::Refocuses } else { PulseRole::Excites }
}

/// Flip angle, between 0 and 180 degrees, that a pulse gives equilibrium magnetisation on its own
/// frequency.
fn flip_angle_deg(ev: &RfEvent) -> f64 {
    let mut m = [0.0, 0.0, 1.0];
    for (i, &(x, y)) in ev.rf.b1.iter().enumerate() {
        let (bx, by) = if ev.freq == 0.0 || ev.is_carrier_block() {
            (x, y)
        } else {
            let (s, c) = (TAU * ev.freq * (i as f64 + 0.5) * ev.rf.dt).sin_cos();
            (x * c + y * s, y * c - x * s)
        };
        let amp = bx.hypot(by);
        if amp > 0.0 {
            let axis = [-bx / amp, -by / amp, 0.0];
            let (s, c) = (GAMMA * amp * ev.rf.dt).sin_cos();
            let along = dot3(axis, m) * (1.0 - c);
            let turned = cross3(axis, m);
            m = std::array::from_fn(|k| m[k] * c + turned[k] * s + axis[k] * along);
        }
    }
    m[2].clamp(-1.0, 1.0).acos().to_degrees()
}

/// [`sequence_schedule`] without the refocusing times.
pub fn gradient_waveform_from_sequence(
    seq: &Sequence,
    dt_s: f64,
) -> Result<GradientSchedule, Error> {
    Ok(sequence_schedule(seq, dt_s)?.schedule)
}

/// Follow the magnetisation that the excitation of `seq` tips, up to the first readout.
///
/// Pulses and gradients before the excitation leave it untouched and are skipped. A second
/// excitation or a preparation pulse in between mixes coherences, which one phase per walker cannot
/// hold: that is refused. A sequence without an excitation counts from its start.
pub fn sequence_schedule(seq: &Sequence, dt_s: f64) -> Result<SequenceSchedule, Error> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(Kind::Usage.error("dt_s must be finite and positive"));
    }
    let mut start = 0.0_f64;
    let mut excited = false;
    let mut refocus = Vec::new();
    let mut worst_flip = 180.0_f64;
    let mut t_block = 0.0_f64;
    let mut end = None;
    for block in &seq.blocks {
        let adc_centre = block.adc.map(|i| {
            let adc = &seq.adc[i];
            t_block + (adc.delay + 0.5 * adc.dwell * adc.samples as f64).min(block.duration)
        });
        if let Some(ev) = block.rf.map(|i| &seq.rf[i]) {
            let centre = t_block + ev.delay + ev.center_time();
            if adc_centre.is_none_or(|t| centre < t) {
                match pulse_role(ev) {
                    PulseRole::Refocuses => {
                        refocus.push(centre);
                        worst_flip = worst_flip.min(flip_angle_deg(ev));
                    }
                    PulseRole::Excites if !excited => {
                        excited = true;
                        start = centre;
                        refocus.clear();
                        worst_flip = 180.0;
                    }
                    PulseRole::Prepares if !excited => {}
                    _ => {
                        return Err(Kind::Refused.error(
                            "a pulse between the excitation and the first readout is neither \
                             declared nor simulated as refocusing; the gradient-phase walk follows \
                             one coherence only, use `--bloch`",
                        ));
                    }
                }
            }
        }
        if adc_centre.is_some() {
            end = adc_centre;
            break;
        }
        t_block += block.duration;
    }
    let end = end.unwrap_or(t_block);
    let total = end - start;
    if !(total.is_finite() && total > 0.0) {
        return Err(Kind::Usage.error("sequence produced an empty gradient waveform"));
    }
    let n = (total / dt_s - 1e-9).ceil().max(1.0);
    if n > MAX_STEPS as f64 {
        return Err(Kind::Usage.error(format!("sequence exceeds {MAX_STEPS} Monte-Carlo steps")));
    }
    let n = n as usize;
    let step = total / n as f64;
    let mut g_t_m = vec![[0.0_f64; 3]; n];
    let mut t_block = 0.0_f64;
    for block in &seq.blocks {
        if t_block >= end {
            break;
        }
        let (lo, hi) = (t_block.max(start), (t_block + block.duration).min(end));
        for axis in 0..3 {
            let Some(id) = block.gradients[axis] else { continue };
            let grid = StepGrid { start, step, n };
            // Between two refocusing pulses the sign is constant.
            let mut from = lo;
            let mut flips = refocus.partition_point(|&t| t <= from);
            while from < hi {
                let to = refocus.get(flips).map_or(hi, |t| t.min(hi));
                let sign = if flips % 2 == 0 { 1.0 } else { -1.0 };
                grid.add_mean(&seq.gradients[id], t_block, [from, to], |k, mean| {
                    g_t_m[k][axis] += sign * mean;
                });
                from = to;
                flips += 1;
            }
        }
        t_block += block.duration;
    }
    Ok(SequenceSchedule {
        schedule: GradientSchedule::Waveform { dt_s: step, g_t_m },
        refocus_times_s: refocus.iter().map(|t| t - start).collect(),
        warnings: if worst_flip < MIN_REFOCUSING_DEG {
            vec![format!(
                "a refocusing pulse turns {worst_flip:.0} degrees from equilibrium; the \
                 gradient-phase walk refocuses fully, use `--bloch` for the lost signal"
            )]
        } else {
            Vec::new()
        },
    })
}

/// Discretize a `GradientSchedule` onto uniform steps of at most `dt_s` and compute `(b, q_peak)`.
pub(super) fn discretize_schedule(
    sched: &GradientSchedule,
    dt_s: f64,
    gamma_ratio: f64,
) -> Result<DiscretizedSchedule, Error> {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(Kind::Usage.error("dt_s must be finite and positive"));
    }
    let (eff_dt, mut waves) = match sched {
        GradientSchedule::Pgse { g_t_m, delta_s, big_delta_s } => {
            if !g_t_m.iter().all(|v| v.is_finite())
                || !delta_s.is_finite()
                || !big_delta_s.is_finite()
                || *delta_s <= 0.0
                || *big_delta_s < *delta_s
            {
                return Err(Kind::Usage.error(
                    "PGSE requires finite gradient, delta_s > 0, and big_delta_s >= delta_s",
                ));
            }
            let total_t = big_delta_s + delta_s;
            let n = ((total_t / dt_s).ceil() as usize).max(2);
            if n > MAX_STEPS {
                return Err(Kind::Usage.error(format!("PGSE requires {n} > {MAX_STEPS} steps")));
            }
            let step = total_t / n as f64;
            let mut w = vec![[0.0; 3]; n];
            for (i, slot) in w.iter_mut().enumerate() {
                let t0 = i as f64 * step;
                let t1 = t0 + step;
                let f_pos = ((t1.min(*delta_s) - t0.max(0.0)).max(0.0)) / step;
                let f_neg =
                    ((t1.min(*big_delta_s + *delta_s) - t0.max(*big_delta_s)).max(0.0)) / step;
                let scale = f_pos - f_neg;
                *slot = [g_t_m[0] * scale, g_t_m[1] * scale, g_t_m[2] * scale];
            }
            (step, w)
        }
        GradientSchedule::Ogse { g_t_m, delta_s, big_delta_s, frequency_hz, cosine } => {
            if !g_t_m.iter().all(|v| v.is_finite())
                || !delta_s.is_finite()
                || !big_delta_s.is_finite()
                || !frequency_hz.is_finite()
                || *delta_s <= 0.0
                || *big_delta_s < *delta_s
                || *frequency_hz <= 0.0
            {
                return Err(Kind::Usage.error(
                    "OGSE requires finite gradient, positive delta_s/frequency_hz, big_delta_s >= delta_s",
                ));
            }
            let total_t = big_delta_s + delta_s;
            let max_step = dt_s.min(1.0 / (STEPS_PER_PERIOD * frequency_hz));
            let n = ((total_t / max_step).ceil() as usize).max(4);
            if n > MAX_STEPS {
                return Err(Kind::Usage.error(format!("OGSE requires {n} > {MAX_STEPS} steps")));
            }
            let step = total_t / n as f64;
            let omega = TAU * frequency_hz;
            if !omega.is_finite() {
                return Err(Kind::Usage.error("OGSE angular frequency overflows f64"));
            }
            let lobe_int = |a: f64, b: f64, t_start: f64| -> f64 {
                if b <= a {
                    return 0.0;
                }
                let p0 = omega * (a - t_start);
                let p1 = omega * (b - t_start);
                if *cosine { (p1.sin() - p0.sin()) / omega } else { (p0.cos() - p1.cos()) / omega }
            };
            let mut w = vec![[0.0; 3]; n];
            for (i, slot) in w.iter_mut().enumerate() {
                let t0 = i as f64 * step;
                let t1 = (i + 1) as f64 * step;
                let pos = lobe_int(t0.max(0.0), t1.min(*delta_s), 0.0);
                let neg =
                    lobe_int(t0.max(*big_delta_s), t1.min(*big_delta_s + *delta_s), *big_delta_s);
                let amp = (pos - neg) / step;
                *slot = [g_t_m[0] * amp, g_t_m[1] * amp, g_t_m[2] * amp];
            }
            (step, w)
        }
        GradientSchedule::Waveform { dt_s: wdt, g_t_m } => {
            if !wdt.is_finite() || *wdt <= 0.0 || g_t_m.is_empty() || g_t_m.len() > MAX_STEPS {
                return Err(Kind::Usage.error("invalid gradient waveform"));
            }
            if !g_t_m.iter().all(|g| g.iter().all(|v| v.is_finite())) {
                return Err(Kind::Usage.error("gradient waveform contains non-finite values"));
            }
            let parts = (*wdt / dt_s - 1e-6).ceil().max(1.0);
            if parts * g_t_m.len() as f64 > MAX_STEPS as f64 {
                return Err(Kind::Usage.error(format!(
                    "gradient waveform needs more than {MAX_STEPS} steps of at most dt_s {dt_s:.3e}"
                )));
            }
            let parts = parts as usize;
            let fine = g_t_m.iter().flat_map(|&g| std::iter::repeat_n(g, parts)).collect();
            (*wdt / parts as f64, fine)
        }
    };

    if (gamma_ratio - 1.0).abs() > 1e-15 {
        for g in &mut waves {
            g[0] *= gamma_ratio;
            g[1] *= gamma_ratio;
            g[2] *= gamma_ratio;
        }
    }

    let mut q = [0.0_f64; 3];
    let mut b_val = 0.0_f64;
    let mut q_peak = 0.0_f64;
    for g in &waves {
        let q0 = q;
        let q1 = [
            q0[0] + GAMMA * g[0] * eff_dt,
            q0[1] + GAMMA * g[1] * eff_dt,
            q0[2] + GAMMA * g[2] * eff_dt,
        ];
        let q0_sq = dot3(q0, q0);
        let q1_sq = dot3(q1, q1);
        let q01 = dot3(q0, q1);
        b_val += (q0_sq + q01 + q1_sq) * (eff_dt / 3.0);
        q_peak = q_peak.max(q1_sq.sqrt() / TAU);
        q = q1;
    }
    Ok(DiscretizedSchedule { dt_s: eff_dt, waves, b_val, q_peak })
}

pub(super) fn orthonormal_basis(axis: [f64; 3]) -> Result<Basis3, Error> {
    if !axis.iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("axis contains non-finite values"));
    }
    let n = dot3(axis, axis).sqrt();
    if n < 1e-12 {
        return Err(Kind::Usage.error("axis vector must be non-zero"));
    }
    let w = scale3(axis, 1.0 / n);
    let helper = if w[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u_raw = cross3(helper, w);
    let un = dot3(u_raw, u_raw).sqrt();
    let u = scale3(u_raw, 1.0 / un);
    let v = cross3(w, u);
    Ok((u, v, w))
}
