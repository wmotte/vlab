//! Pulseq `.seq` import (`DiffSequence::from_pulseq`) and MD5-signed Pulseq 1.5.0 export
//! (`DiffSequence::to_pulseq_text`).

use super::{DiffEvent, DiffSequence, FreeEvent, ReadoutEvent, RfEventDiff};
use md5::{Digest as _, Md5};
use std::f64::consts::PI;
use vlab_hardware::limits::{MAX_GRADIENT, MAX_SLEW};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::{RfUse, Sequence, given::Object};
use vlab_solvers::signal::{Program, constant, moment};

const BLOCK_RASTER: f64 = 10e-6;
const GRAD_RASTER: f64 = 10e-6;
const RF_RASTER: f64 = 1e-6;
const ADC_RASTER: f64 = 1e-7;
/// Usual ramp of a gradient, in blocks of 10 us.
const RAMP_TICKS: i64 = 20;

fn ticks_near(us: f64) -> i64 {
    (us / 10.0).round() as i64
}

/// The block of one event: first and last border in blocks of 10 us, and the gradient moment in
/// cycles/m that its ramps add before and after the pulse.
#[derive(Clone, Copy)]
struct Place {
    from: i64,
    to: i64,
    delay_us: i64,
    before: [f64; 3],
    after: [f64; 3],
}

impl Place {
    fn new(event: &DiffEvent, start_us: f64, end_us: f64) -> Self {
        let around = |start_us: f64, length_us: f64, ramp: i64| {
            let start = start_us.round() as i64;
            let from = start.div_euclid(10) - ramp;
            // Rounding in the length should not take another block.
            let to = ((start as f64 + length_us) / 10.0 - 1e-6).ceil() as i64 + ramp;
            Place { from, to, delay_us: start - 10 * from, before: [0.0; 3], after: [0.0; 3] }
        };
        match event {
            DiffEvent::Free(_) => Place {
                from: ticks_near(start_us),
                to: ticks_near(end_us),
                delay_us: 0,
                before: [0.0; 3],
                after: [0.0; 3],
            },
            DiffEvent::Readout(_) => around(start_us - 10.0, 20.0, 0),
            DiffEvent::Rf(r) => {
                let length_us = end_us - start_us;
                let ramp = if r.is_selective() { RAMP_TICKS } else { 0 };
                let mut place = around(start_us, length_us, ramp);
                // Ensure every non-empty RF block has at least one raster tick of flat/active time.
                place.to = place.to.max(place.from + 1 + 2 * ramp);
                let half_ramp = 5.0 * ramp as f64;
                let before_us = place.delay_us as f64 - half_ramp;
                let after_us =
                    10.0 * place.ticks() as f64 - place.delay_us as f64 - length_us - half_ramp;
                place.before = r.grad_hz_per_m.map(|g| g * before_us * 1e-6);
                place.after = r.grad_hz_per_m.map(|g| g * after_us * 1e-6);
                place
            }
        }
    }

    fn ticks(&self) -> i64 {
        self.to - self.from
    }

    fn shifted(self, ticks: i64) -> Self {
        Place { from: self.from + ticks, to: self.to + ticks, ..self }
    }
}

/// The `[TRAP]` section.
#[derive(Default)]
struct Traps {
    text: String,
    count: usize,
}

impl Traps {
    /// A trapezoid that fills `ticks`, or nothing if it goes beyond the gradient system.
    fn add(&mut self, hz_per_m: f64, ramp: i64, ticks: i64) -> Option<usize> {
        const ROOM: f64 = 1.0 - 1e-6;
        let tesla = hz_per_m.abs() / GAMMA_HZ_PER_T;
        let slew = tesla / (ramp as f64 * GRAD_RASTER);
        let flat = ticks - 2 * ramp;
        if flat < 1 || tesla > MAX_GRADIENT * ROOM || slew > MAX_SLEW * ROOM {
            return None;
        }
        self.count += 1;
        let ramp = 10 * ramp;
        self.text.push_str(&format!(
            "{} {hz_per_m:.6} {ramp} {} {ramp} 0\n",
            self.count,
            10 * flat
        ));
        Some(self.count)
    }

    fn with_height(&mut self, hz_per_m: f64, ticks: i64) -> Option<usize> {
        self.add(hz_per_m, RAMP_TICKS, ticks)
    }

    /// The usual ramp, or a shorter one if the interval asks for it.
    fn with_area(&mut self, cycles_per_m: f64, ticks: i64) -> Option<usize> {
        (1..=RAMP_TICKS).rev().find_map(|ramp| {
            let effective = (ticks - ramp) as f64 * GRAD_RASTER;
            (effective > 0.0).then(|| self.add(cycles_per_m / effective, ramp, ticks)).flatten()
        })
    }
}

impl DiffSequence {
    /// Convert a parsed Pulseq `Sequence` into a `DiffSequence` so any `.seq` file can be
    /// differentiated or directly optimised.
    ///
    /// The region with spins and the moment of each readout, where it passes the centre of k-space,
    /// are those of `vlab signal`. For `Object::Voxel` the region is one voxel, and a slice may lie
    /// beside it.
    pub fn from_pulseq(seq: &Sequence) -> Result<Self, Error> {
        let program = match seq.object {
            Object::File => Program::new(seq)?,
            Object::Voxel => Program::anywhere(seq)?,
        };
        let mut reads = program.readouts.iter();
        let mut start = 0.0;
        let mut events: Vec<DiffEvent> = Vec::new();
        let mut free_t = 0.0;
        let mut free_m = [0.0; 3];
        let mut k_running = [0.0; 3];
        let mut last_exc_reset = false;

        let flush_free = |events: &mut Vec<DiffEvent>, t: &mut f64, m: &mut [f64; 3]| {
            if *t > 0.0 || m.iter().any(|&v| v != 0.0) {
                events.push(DiffEvent::Free(FreeEvent { duration_s: *t, moment_cycles_per_m: *m }));
                *t = 0.0;
                *m = [0.0; 3];
            }
        };

        let grad_moment = |grads: [Option<usize>; 3], a: f64, b: f64| -> [f64; 3] {
            std::array::from_fn(|axis| {
                grads[axis].map_or(0.0, |idx| moment(&seq.gradients[idx], a, b))
            })
        };

        // Pre-pass across one full cycle so early readouts before the first excitation inherit
        // the wrapped k-space state from the end of the previous cycle (matching `signal::Program`).
        for block in &seq.blocks {
            let mut cursor = 0.0;
            if let Some(rf_idx) = block.rf {
                let ev = &seq.rf[rf_idx];
                let rf_start = ev.delay;
                let rf_end = rf_start + ev.rf.duration();
                let center = (rf_start + ev.center_time()).clamp(rf_start, rf_end);
                let before = grad_moment(block.gradients, cursor, center);
                for (k, dm) in k_running.iter_mut().zip(before) {
                    *k += dm;
                }
                match ev.use_ {
                    RfUse::Excitation => {
                        k_running = [0.0; 3];
                        last_exc_reset = true;
                    }
                    RfUse::Refocusing => {
                        for k in &mut k_running {
                            *k = -*k;
                        }
                    }
                    RfUse::Inversion | RfUse::Saturation | RfUse::Preparation => {
                        k_running = [0.0; 3];
                        last_exc_reset = false;
                    }
                    RfUse::Other | RfUse::Undefined => {}
                }
                let after = grad_moment(block.gradients, center, rf_end);
                for (k, dm) in k_running.iter_mut().zip(after) {
                    *k += dm;
                }
                cursor = rf_end;
            }
            if block.duration > cursor {
                let dm = grad_moment(block.gradients, cursor, block.duration);
                for (k, dm) in k_running.iter_mut().zip(dm) {
                    *k += dm;
                }
            }
        }

        for (i, block) in seq.blocks.iter().enumerate() {
            let refuse = |what: &str| Err(Kind::Refused.error(format!("block {}: {what}", i + 1)));
            let mut read_at = 0.0;
            if let Some(adc) = block.adc.map(|a| &seq.adc[a]) {
                if adc.freq != 0.0 {
                    return refuse("readouts with a frequency offset are not supported");
                }
                read_at = reads.next().map_or(0.0, |r| r.time - start);
                if let Some(ev) = block.rf.map(|r| &seq.rf[r])
                    && read_at < ev.delay + ev.rf.duration()
                {
                    return refuse("a readout before or during the pulse of its block");
                }
            }
            let mut cursor = 0.0;
            if let Some(rf_idx) = block.rf {
                let ev = &seq.rf[rf_idx];
                let rf_start = ev.delay;
                let rf_end = rf_start + ev.rf.duration();
                if rf_start > cursor {
                    let dm = grad_moment(block.gradients, cursor, rf_start);
                    free_t += rf_start - cursor;
                    for a in 0..3 {
                        free_m[a] += dm[a];
                        k_running[a] += dm[a];
                    }
                }
                flush_free(&mut events, &mut free_t, &mut free_m);
                let rf_dur = ev.rf.duration();
                let steady = |g: Option<usize>| {
                    g.is_none_or(|g| constant(&seq.gradients[g], rf_start, rf_end))
                };
                if rf_dur > 0.0 && !block.gradients.into_iter().all(steady) {
                    return refuse("the gradient changes during the pulse");
                }
                let grad_hz_per_m = if rf_dur > 0.0 {
                    let dm = grad_moment(block.gradients, rf_start, rf_end);
                    std::array::from_fn(|a| dm[a] / rf_dur)
                } else {
                    [0.0; 3]
                };
                events.push(DiffEvent::Rf(RfEventDiff {
                    rf: ev.rf.clone(),
                    scale: 1.0,
                    phase_rad: 0.0,
                    freq_hz: if ev.is_carrier_block() { ev.freq } else { 0.0 },
                    grad_hz_per_m,
                    use_: ev.use_,
                }));
                // k-space starts or turns round at the centre of the pulse.
                let center = (rf_start + ev.center_time()).clamp(rf_start, rf_end);
                let before = grad_moment(block.gradients, rf_start, center);
                for (k, dm) in k_running.iter_mut().zip(before) {
                    *k += dm;
                }
                match ev.use_ {
                    RfUse::Excitation => {
                        k_running = [0.0; 3];
                        last_exc_reset = true;
                    }
                    RfUse::Refocusing => {
                        for k in &mut k_running {
                            *k = -*k;
                        }
                    }
                    RfUse::Inversion | RfUse::Saturation | RfUse::Preparation => {
                        k_running = [0.0; 3];
                        last_exc_reset = false;
                    }
                    RfUse::Other | RfUse::Undefined => {}
                }
                let after = grad_moment(block.gradients, center, rf_end);
                for (k, dm) in k_running.iter_mut().zip(after) {
                    *k += dm;
                }
                cursor = rf_end;
            }
            if let Some(adc_idx) = block.adc {
                let adc = &seq.adc[adc_idx];
                if read_at > cursor {
                    let dm = grad_moment(block.gradients, cursor, read_at);
                    free_t += read_at - cursor;
                    for a in 0..3 {
                        free_m[a] += dm[a];
                        k_running[a] += dm[a];
                    }
                    cursor = read_at;
                }
                flush_free(&mut events, &mut free_t, &mut free_m);
                let demod = if last_exc_reset { k_running } else { [0.0; 3] };
                let mid_k = (((read_at - adc.delay) / adc.dwell).floor() as isize)
                    .clamp(0, adc.samples.saturating_sub(1) as isize)
                    as usize;
                events.push(DiffEvent::Readout(ReadoutEvent {
                    phase_rad: seq.adc_sample_phase(adc_idx, mid_k, read_at),
                    demod_k: demod,
                }));
            }
            if block.duration > cursor {
                let dm = grad_moment(block.gradients, cursor, block.duration);
                free_t += block.duration - cursor;
                for a in 0..3 {
                    free_m[a] += dm[a];
                    k_running[a] += dm[a];
                }
            }
            start += block.duration;
        }
        flush_free(&mut events, &mut free_t, &mut free_m);

        let voxel_m = seq.definition_vec3("VoxelSize")?.expect("a program needs the voxel size");
        Ok(DiffSequence { events, voxel_m, span: program.span })
    }

    /// Export this `DiffSequence` as a valid, MD5-signed Pulseq 1.5.0 `.seq` file that
    /// `vlab check` and `vlab signal` can read directly.
    ///
    /// A pulse or readout starts within 1 us of its own time. The ramps of its gradient, the time a
    /// readout takes and what is left of the block raster come out of the free intervals next to
    /// it, so the repetition time and the gradient moments stay. Without room for that it refuses.
    pub fn to_pulseq_text(&self) -> Result<String, Error> {
        self.validate()?;
        let mut blocks_sec = String::new();
        let mut rf_sec = String::new();
        let mut traps = Traps::default();
        let mut adc_sec = String::new();
        let mut shapes_sec = String::new();
        let (mut block_id, mut rf_id, mut adc_id, mut shape_id) = (0usize, 0usize, 0usize, 0usize);

        let mut add_shape = |values: &[f64]| -> usize {
            shape_id += 1;
            shapes_sec.push_str(&format!("\nshape_id {shape_id}\nnum_samples {}\n", values.len()));
            for &v in values {
                shapes_sec.push_str(&format!("{v:.12}\n"));
            }
            shape_id
        };
        let mut add_block = |ticks: i64, rf: usize, g: [usize; 3], adc: usize| {
            block_id += 1;
            blocks_sec
                .push_str(&format!("{block_id} {ticks} {rf} {} {} {} {adc} 0\n", g[0], g[1], g[2]));
        };

        // Where every event lies, in blocks of 10 us from the start of the cycle.
        let mut events = Vec::with_capacity(self.events.len());
        let mut t_us = 0.0;
        for (index, event) in self.events.iter().enumerate() {
            let start = t_us;
            match event {
                DiffEvent::Rf(r) if r.rf.b1.is_empty() => continue,
                DiffEvent::Rf(r) => t_us += r.duration() * 1e6,
                DiffEvent::Free(f) => t_us += f.duration_s * 1e6,
                DiffEvent::Readout(_) => {}
            }
            events.push((index, event, Place::new(event, start, t_us)));
        }
        let cycle = ticks_near(t_us);
        let n = events.len();
        if n == 0 || cycle <= 0 {
            return Err(Kind::Refused
                .error("cannot export an empty or zero-duration DiffSequence to Pulseq"));
        }
        // The neighbours of event `i`, also across the end of the cycle.
        let previous = |i: usize| match i {
            0 => (events[n - 1].1, events[n - 1].2.shifted(-cycle)),
            _ => (events[i - 1].1, events[i - 1].2),
        };
        let next = |i: usize| match i + 1 {
            i if i == n => (events[0].1, events[0].2.shifted(cycle)),
            i => (events[i].1, events[i].2),
        };

        for (i, &(index, event, place)) in events.iter().enumerate() {
            match event {
                DiffEvent::Free(f) => {
                    // Between two free intervals the time itself is the border.
                    let (before, after) = (previous(i), next(i));
                    let from = match before.0 {
                        DiffEvent::Free(_) => place.from,
                        _ => before.1.to,
                    };
                    let to = match after.0 {
                        DiffEvent::Free(_) => place.to,
                        _ => after.1.from,
                    };
                    let ticks = to - from;
                    if ticks < 0 {
                        return Err(Kind::Refused.error(format!(
                            "free event {index} is {} us too short for the gradient ramps and the \
                             readout next to it",
                            -10 * ticks
                        )));
                    }
                    let mut g_ids = [0usize; 3];
                    for (a, id) in g_ids.iter_mut().enumerate() {
                        let area = f.moment_cycles_per_m[a] - before.1.after[a] - after.1.before[a];
                        if area.abs() > 1e-9 {
                            *id = traps.with_area(area, ticks).ok_or_else(|| {
                                Kind::Refused.error(format!(
                                    "free event {index}: a gradient moment of {area:.1} cycles/m \
                                     does not fit in {} us at {:.0} mT/m and {MAX_SLEW:.0} T/m/s",
                                    10 * ticks,
                                    MAX_GRADIENT * 1e3
                                ))
                            })?;
                        }
                    }
                    if ticks > 0 {
                        add_block(ticks, 0, g_ids, 0);
                    }
                    continue;
                }
                DiffEvent::Rf(r) => {
                    let mut g_ids = [0usize; 3];
                    for (id, &g) in g_ids.iter_mut().zip(&r.grad_hz_per_m) {
                        if g != 0.0 {
                            *id = traps.with_height(g, place.ticks()).ok_or_else(|| {
                                Kind::Refused.error(format!(
                                    "RF event {index}: a gradient of {:.1} mT/m is above the limits",
                                    g / GAMMA_HZ_PER_T * 1e3
                                ))
                            })?;
                        }
                    }
                    let rf_rot = r.rotated_rf();
                    let amps_hz: Vec<f64> = rf_rot
                        .b1
                        .iter()
                        .map(|&(x, y)| (x * r.scale).hypot(y * r.scale) * GAMMA_HZ_PER_T)
                        .collect();
                    let peak_hz = amps_hz.iter().copied().fold(0.0_f64, f64::max);
                    let dur_s = r.duration();
                    let mut this_rf = 0;
                    if peak_hz > 0.0 {
                        let mag_norm: Vec<f64> = amps_hz.iter().map(|&a| a / peak_hz).collect();
                        let phase_norm: Vec<f64> = rf_rot
                            .b1
                            .iter()
                            .map(|&(x, y)| {
                                let p = (y * r.scale).atan2(x * r.scale);
                                p.rem_euclid(2.0 * PI) / (2.0 * PI)
                            })
                            .collect();
                        let (mag_s, ph_s, time_s) = if let [phase] = phase_norm[..] {
                            let ms = add_shape(&[1.0, 1.0]);
                            let ps = add_shape(&[phase, phase]);
                            let ts = add_shape(&[0.0, (dur_s / RF_RASTER).round().max(1.0)]);
                            (ms, ps, ts)
                        } else {
                            let ms = add_shape(&mag_norm);
                            let ps = add_shape(&phase_norm);
                            let times: Vec<f64> = (0..mag_norm.len())
                                .map(|i| (i as f64 + 0.5) * r.rf.dt / RF_RASTER)
                                .collect();
                            let ts = add_shape(&times);
                            (ms, ps, ts)
                        };
                        let use_char = match r.use_ {
                            RfUse::Excitation => 'e',
                            RfUse::Refocusing => 'r',
                            RfUse::Inversion => 'i',
                            RfUse::Saturation => 's',
                            RfUse::Preparation => 'p',
                            RfUse::Other => 'o',
                            RfUse::Undefined => 'u',
                        };
                        rf_id += 1;
                        this_rf = rf_id;
                        rf_sec.push_str(&format!(
                            "{rf_id} {:.9} {mag_s} {ph_s} {time_s} {:.3} {} 0 0 {:.9} 0 {use_char}\n",
                            peak_hz,
                            0.5 * dur_s * 1e6,
                            place.delay_us,
                            r.freq_hz
                        ));
                    }
                    add_block(place.ticks(), this_rf, g_ids, 0);
                }
                DiffEvent::Readout(ro) => {
                    adc_id += 1;
                    adc_sec.push_str(&format!(
                        "{adc_id} 2 10000 {} 0 0 0 {:.12} 0\n",
                        place.delay_us,
                        ro.phase_rad.rem_euclid(2.0 * PI)
                    ));
                    add_block(place.ticks(), 0, [0; 3], adc_id);
                }
            }
            // A pulse or readout with no free interval behind it.
            let after = next(i);
            if !matches!(after.0, DiffEvent::Free(_)) {
                match after.1.from - place.to {
                    0 => {}
                    gap if gap > 0 => add_block(gap, 0, [0; 3], 0),
                    gap => {
                        return Err(Kind::Refused.error(format!(
                            "event {index} needs a free event of at least {} us behind it for the \
                             gradient ramps, the readout or the block raster",
                            -10 * gap
                        )));
                    }
                }
            }
        }
        let trap_sec = traps.text;
        let total_dur = cycle as f64 * BLOCK_RASTER;

        let mut body = String::new();
        body.push_str("# Pulseq sequence file\n# Created by vlab optimize\n\n");
        body.push_str("[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n");
        body.push_str("[DEFINITIONS]\n");
        body.push_str(&format!("AdcRasterTime {ADC_RASTER:e}\n"));
        body.push_str(&format!("BlockDurationRaster {BLOCK_RASTER:e}\n"));
        body.push_str(&format!("GradientRasterTime {GRAD_RASTER:e}\n"));
        body.push_str(&format!("RadiofrequencyRasterTime {RF_RASTER:e}\n"));
        body.push_str(&format!("TotalDuration {total_dur:.9}\n"));
        body.push_str(&format!(
            "VoxelSize {:.9} {:.9} {:.9}\n",
            self.voxel_m[0], self.voxel_m[1], self.voxel_m[2]
        ));
        if self.span != [1.0; 3] {
            let [x, y, z] = self.span;
            body.push_str(&format!("VoxelSpan {x} {y} {z}\n"));
        }
        body.push('\n');
        body.push_str("[BLOCKS]\n");
        body.push_str(&blocks_sec);
        body.push('\n');
        if !rf_sec.is_empty() {
            body.push_str("[RF]\n");
            body.push_str(&rf_sec);
            body.push('\n');
        }
        if !trap_sec.is_empty() {
            body.push_str("[TRAP]\n");
            body.push_str(&trap_sec);
            body.push('\n');
        }
        if !adc_sec.is_empty() {
            body.push_str("[ADC]\n");
            body.push_str(&adc_sec);
            body.push('\n');
        }
        if !shapes_sec.is_empty() {
            body.push_str("[SHAPES]\n");
            body.push_str(&shapes_sec);
            body.push('\n');
        }
        let trimmed = body.strip_suffix('\n').unwrap_or(&body);
        let hash = format!("{:x}", Md5::digest(trimmed.as_bytes()));
        body.push_str("[SIGNATURE]\nType md5\nHash ");
        body.push_str(&hash);
        body.push('\n');
        Ok(body)
    }
}
