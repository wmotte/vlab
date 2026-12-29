//! A Pulseq cycle cut into steps of equal length, and the gradient moments along it.

use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use crate::schedule::{PulseRole, StepGrid, pulse_role};

const MAX_SEQ_STEPS: usize = 200_000;
/// Part of the area of a pulse that may vanish because its phase or sign changes within a step.
const MOST_RF_LOST: f64 = 0.01;

/// One uniform-`dt` step of a compiled Pulseq sequence.
#[derive(Clone, Copy)]
pub(super) struct SeqStep {
    /// Average gradient in T/m over this step.
    pub(super) g_t_m: [f64; 3],
    /// Integrated rotating-frame RF field `(int B1x dt, int B1y dt)` in T*s (scaled by `b1_scale`),
    /// with the start and end of the RF overlap within the step in seconds, if active.
    pub(super) rf: Option<([f64; 2], [f64; 2])>,
    /// Extra uniform B0 eddy/offset frequency in rad/s (from `seq.b0_offsets`).
    pub(super) b0_eddy_rad_s: f64,
}

/// Centre of one readout.
#[derive(Clone, Copy)]
pub(super) struct AdcPoint {
    /// The step that contains it.
    pub(super) step: usize,
    pub(super) readout: usize,
    /// Seconds from the readout centre to the end of that step.
    pub(super) early_s: f64,
    /// Receiver phase in radians.
    pub(super) phase: f64,
    /// Place in k-space in cycles per metre, that the receiver takes out of the signal.
    pub(super) k: [f64; 3],
}

pub(super) struct CompiledSeq {
    /// Step length in seconds: a whole number of them fills one cycle.
    pub(super) dt_s: f64,
    pub(super) steps: Vec<SeqStep>,
    /// Sorted by step and by time within it.
    pub(super) adcs: Vec<AdcPoint>,
    pub(super) readout_times: Vec<f64>,
    pub(super) ref_phase: f64,
}

/// Cut a cycle into steps. With `every_sample` the readouts are the centres of the ADC blocks,
/// followed by every sample of those blocks.
pub(super) fn compile_sequence(
    seq: &Sequence,
    max_dt_s: f64,
    b1_scale: f64,
    every_sample: bool,
) -> Result<CompiledSeq, Error> {
    let total_t = seq.duration();
    if !total_t.is_finite() || total_t <= 0.0 {
        return Err(Kind::Usage.error("sequence duration must be finite and positive"));
    }
    let steps = (total_t / max_dt_s - 1e-9).ceil().max(1.0);
    if steps > MAX_SEQ_STEPS as f64 {
        return Err(Kind::Refused.error(format!(
            "Bloch-MC sequence requires {steps} steps per cycle (limit {MAX_SEQ_STEPS}); increase dt_s"
        )));
    }
    let n_steps = steps as usize;
    let dt_s = total_t / n_steps as f64;
    let grid = StepGrid { start: 0.0, step: dt_s, n: n_steps };
    let mut steps = vec![SeqStep { g_t_m: [0.0; 3], rf: None, b0_eddy_rad_s: 0.0 }; n_steps];
    let mut adcs: Vec<AdcPoint> = Vec::new();
    let point = |readout: usize, time: f64, phase: f64| {
        let step = ((time / dt_s - 1e-9).ceil() as usize).clamp(1, n_steps) - 1;
        let early_s = ((step + 1) as f64 * dt_s - time).clamp(0.0, dt_s);
        AdcPoint { step, readout, early_s, phase, k: [0.0; 3] }
    };
    let mut readout_times = Vec::new();
    let mut first_exc_phase: Option<f64> = None;
    let mut first_adc_phase: Option<f64> = None;
    let mut t_block = 0.0_f64;

    for (bi, blk) in seq.blocks.iter().enumerate() {
        let t_end = t_block + blk.duration;

        if let Some(rf_id) = blk.rf {
            let ev = &seq.rf[rf_id];
            if !ev.rf.b1.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
                return Err(Kind::Usage.error("RF waveform contains non-finite samples"));
            }
            if first_exc_phase.is_none() {
                let peak = ev
                    .rf
                    .b1
                    .iter()
                    .copied()
                    .max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))
                    .unwrap_or((1.0, 0.0));
                first_exc_phase = Some(peak.1.atan2(peak.0));
            }
            let carrier = ev.is_carrier_block();
            let rf_start = t_block + ev.delay;
            let rf_dur = ev.rf.duration();
            let rf_end = rf_start + rf_dur;
            let k0 = ((rf_start / dt_s).floor() as usize).min(n_steps);
            let k1 = ((rf_end / dt_s).ceil() as usize).min(n_steps);
            // What the samples have, and what is left of it in the mean of each step.
            let (mut played, mut kept) = (0.0_f64, 0.0_f64);
            for (k, slot) in steps[k0..k1].iter_mut().enumerate() {
                let s_start = (k0 + k) as f64 * dt_s;
                let s_end = s_start + dt_s;
                let a = s_start.max(rf_start);
                let b = s_end.min(rf_end);
                if b <= a {
                    continue;
                }
                let rf_dt = ev.rf.dt.max(1e-9);
                let j0 = (((a - rf_start) / rf_dt).floor() as usize).min(ev.rf.b1.len());
                let j1 = (((b - rf_start) / rf_dt).ceil() as usize).min(ev.rf.b1.len());
                let mut bx = 0.0_f64;
                let mut by = 0.0_f64;
                for j in j0..j1 {
                    let ta = rf_start + j as f64 * rf_dt;
                    let tb = ta + rf_dt;
                    let w = (tb.min(b) - ta.max(a)).max(0.0);
                    if w <= 0.0 {
                        continue;
                    }
                    let (r0, r1) = ev.rf.b1[j];
                    let (rx, ry) = if carrier && ev.freq != 0.0 {
                        if ev.freq.abs() * dt_s > 0.05 {
                            return Err(Kind::Usage.error(format!(
                                "Bloch-MC dt_s ({dt_s:.3e} s) is too coarse for carrier-block RF offset ({:.1} Hz); reduce dt_s",
                                ev.freq
                            )));
                        }
                        let tm = 0.5 * (ta.max(a) + tb.min(b)) - rf_start;
                        let (sa, ca) = (TAU * ev.freq * tm).sin_cos();
                        (r0 * ca - r1 * sa, r0 * sa + r1 * ca)
                    } else {
                        (r0, r1)
                    };
                    bx += rx * w;
                    by += ry * w;
                    played += rx.hypot(ry) * w;
                }
                kept += bx.hypot(by);
                let (cur_b, span) = slot.rf.unwrap_or(([0.0, 0.0], [dt_s, 0.0]));
                slot.rf = Some((
                    [cur_b[0] + bx * b1_scale, cur_b[1] + by * b1_scale],
                    [span[0].min(a - s_start), span[1].max((b - s_start).min(dt_s))],
                ));
            }
            if kept < (1.0 - MOST_RF_LOST) * played {
                return Err(Kind::Usage.error(format!(
                    "Bloch-MC dt_s ({dt_s:.3e} s) is too coarse for an RF pulse whose phase turns \
                     within a step: {:.1}% of its area would be lost; reduce dt_s",
                    100.0 * (1.0 - kept / played)
                )));
            }
        }

        for axis in 0..3 {
            let Some(gid) = blk.gradients[axis] else { continue };
            grid.add_mean(&seq.gradients[gid], t_block, [t_block, t_end], |k, mean| {
                steps[k].g_t_m[axis] += mean;
            });
        }
        if let Some(wave) = seq.b0_offset(bi) {
            grid.add_mean(wave, t_block, [t_block, t_end], |k, mean| {
                steps[k].b0_eddy_rad_s += TAU * mean;
            });
        }

        if let Some(aid) = blk.adc {
            let adc = &seq.adc[aid];
            let dur = adc.samples as f64 * adc.dwell;
            let t_mid = t_block + adc.delay + 0.5 * dur;
            let rx_phase = seq.adc_mid_phase(aid);
            if first_adc_phase.is_none() {
                first_adc_phase = Some(rx_phase);
            }
            adcs.push(point(readout_times.len(), t_mid, rx_phase));
            readout_times.push(t_mid);
        }

        t_block = t_end;
    }

    if readout_times.is_empty() {
        return Err(Kind::Usage.error("sequence has no ADC readouts for Bloch-MC simulation"));
    }
    let ref_phase = first_adc_phase.unwrap_or(0.0)
        - first_exc_phase.unwrap_or(0.0)
        - std::f64::consts::FRAC_PI_2;
    if every_sample {
        let mut t_block = 0.0_f64;
        for block in &seq.blocks {
            if let Some(aid) = block.adc {
                let adc = &seq.adc[aid];
                for k in 0..adc.samples {
                    let time = adc.delay + (k as f64 + 0.5) * adc.dwell;
                    // Only the receiver itself counts, not the reference of the centres.
                    let phase = seq.adc_sample_phase(aid, k, time) + ref_phase;
                    adcs.push(point(readout_times.len(), t_block + time, phase));
                    readout_times.push(t_block + time);
                }
            }
            t_block += block.duration;
        }
    }
    adcs.sort_by(|a, b| {
        a.step.cmp(&b.step).then(b.early_s.total_cmp(&a.early_s)).then(a.readout.cmp(&b.readout))
    });
    Ok(CompiledSeq { dt_s, steps, adcs, readout_times, ref_phase })
}

/// Gradient moments along a sequence, in cycles per metre.
pub(super) struct Moments {
    /// k-space place of every readout, counted from the last excitation.
    pub(super) readouts: Vec<[f64; 3]>,
    /// Largest component of the moment between two consecutive pulses, also from the last pulse of
    /// one cycle to the first of the next.
    pub(super) between_pulses: f64,
}

/// Follow the gradients, with a readout at the centre of every ADC block or at `every_sample`.
pub(super) fn follow_moments(
    seq: &Sequence,
    gamma_hz: f64,
    cycles: usize,
    every_sample: bool,
) -> Moments {
    let largest = |m: [f64; 3]| m.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let (mut k, mut gap) = ([0.0_f64; 3], [0.0_f64; 3]);
    let mut before_first: Option<[f64; 3]> = None;
    let mut out = Moments { readouts: Vec::new(), between_pulses: 0.0 };
    let mut t_block = 0.0_f64;
    for block in &seq.blocks {
        let end = t_block + block.duration;
        let pulse = block.rf.map(|i| (t_block + seq.rf[i].delay + seq.rf[i].center_time(), true));
        let mut events: Vec<(f64, bool)> = pulse.into_iter().collect();
        if let Some(adc) = block.adc.map(|i| &seq.adc[i]) {
            let start = t_block + adc.delay;
            if every_sample {
                let sample = |k: usize| (start + (k as f64 + 0.5) * adc.dwell, false);
                events.extend((0..adc.samples).map(sample));
            } else {
                events.push((start + 0.5 * adc.samples as f64 * adc.dwell, false));
            }
        }
        // The pulse comes first where both fall together.
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut from = t_block;
        for event in events.into_iter().map(Some).chain([None]) {
            let to = event.map_or(end, |(t, _)| t.clamp(from, end));
            if to > from {
                let grid = StepGrid { start: from, step: to - from, n: 1 };
                for axis in 0..3 {
                    let Some(id) = block.gradients[axis] else { continue };
                    grid.add_mean(&seq.gradients[id], t_block, [from, to], |_, mean| {
                        let moment = gamma_hz * mean * (to - from);
                        k[axis] += moment;
                        gap[axis] += moment;
                    });
                }
            }
            from = to;
            match (event, block.rf) {
                (Some((_, true)), Some(id)) => {
                    if before_first.is_none() {
                        before_first = Some(gap);
                    } else {
                        out.between_pulses = out.between_pulses.max(largest(gap));
                    }
                    gap = [0.0; 3];
                    match pulse_role(&seq.rf[id]) {
                        PulseRole::Excites => k = [0.0; 3],
                        PulseRole::Refocuses => k = k.map(|v| -v),
                        PulseRole::Prepares => {}
                    }
                }
                (Some((_, false)), _) => out.readouts.push(k),
                _ => {}
            }
        }
        t_block = end;
    }
    if cycles > 1
        && let Some(first) = before_first
    {
        let wrap = std::array::from_fn(|a| gap[a] + first[a]);
        out.between_pulses = out.between_pulses.max(largest(wrap));
    }
    out
}
