//! Reader for Pulseq files, versions 1.4.x and 1.5.x.
//!
//! Anything the reader does not know is an error. A file that cannot be read completely must
//! never reach the safety module or the signal calculation.

use crate::{
    GAMMA_HZ_PER_T,
    bloch::Vec3,
    error::{Error, Kind},
    pulse::Rf,
};
use std::{cell::Cell, collections::BTreeMap};

mod extensions;
pub mod generate;
pub mod given;
mod parse;
pub mod ptx;
mod rotations;
pub mod saturation;
use extensions::*;
use parse::{after_signature, read_with_gamma, rf_samples, signature, signature_offset};
pub use parse::{parse, parse_for_nucleus};

/// What an RF pulse is for. Files of version 1.4 do not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfUse {
    Excitation,
    Refocusing,
    Inversion,
    Saturation,
    Preparation,
    Other,
    Undefined,
}

#[derive(Clone, Debug)]
pub struct RfEvent {
    /// Seconds from the start of the block to the first sample.
    pub delay: f64,
    /// Samples including the phase offset, and the frequency offset except for a single-sample
    /// off-resonance block pulse (`is_carrier_block()`), which stays in the frame rotating at
    /// `freq` so multi-second CW pulses need only one sample.
    pub rf: Rf,
    /// Seconds from the first sample to the effective centre, if the file gives it.
    pub center: Option<f64>,
    /// Frequency offset of the event in Hz.
    pub freq: f64,
    pub use_: RfUse,
}

impl RfEvent {
    /// Seconds from the first sample to the effective centre: the middle if the file is silent.
    pub fn center_time(&self) -> f64 {
        self.center.unwrap_or(self.rf.duration() / 2.0)
    }

    /// Whether `rf` is stored as one constant sample in the frame rotating at `self.freq`
    /// rather than pre-modulated across many time samples.
    #[inline]
    pub fn is_carrier_block(&self) -> bool {
        self.freq != 0.0 && self.rf.b1.len() == 1
    }
}

/// Piecewise linear gradient: (time from the start of the block in s, amplitude in T/m).
pub type Waveform = Vec<(f64, f64)>;

/// Evaluates a piecewise-linear [`Waveform`] at time `t` (seconds) in O(log N) time.
/// Returns `0.0` outside `[w.first().0, w.last().0]` (with `1e-12 s` endpoint tolerance).
pub fn eval_waveform(w: &Waveform, t: f64) -> f64 {
    if w.len() < 2 {
        return 0.0;
    }
    let first_t = w[0].0;
    let last_t = w[w.len() - 1].0;
    if t < first_t - 1e-12 || t > last_t + 1e-12 {
        return 0.0;
    }
    if t <= first_t {
        return w[0].1;
    }
    if t >= last_t {
        return w[w.len() - 1].1;
    }
    let idx = w.partition_point(|p| p.0 <= t).saturating_sub(1).min(w.len() - 2);
    let (t0, g0) = w[idx];
    let (t1, g1) = w[idx + 1];
    if t1 <= t0 {
        return g0;
    }
    let u = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
    g0 + (g1 - g0) * u
}

#[derive(Clone, Debug)]
pub struct Adc {
    pub samples: usize,
    pub dwell: f64,
    pub delay: f64,
    pub freq: f64,
    pub phase: f64,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub duration: f64,
    /// Index into `Sequence::rf`.
    pub rf: Option<usize>,
    /// Indices into `Sequence::gradients`, for x, y and z.
    pub gradients: [Option<usize>; 3],
    /// Index into `Sequence::adc`.
    pub adc: Option<usize>,
}

impl Block {
    /// Whether the pulse and the readout of this block share more than a moment.
    pub fn readout_during_pulse(&self, seq: &Sequence) -> bool {
        let (Some(rf), Some(adc)) = (self.rf, self.adc) else { return false };
        let (rf, adc) = (&seq.rf[rf], &seq.adc[adc]);
        adc.delay + adc.samples as f64 * adc.dwell > rf.delay + 1e-9
            && adc.delay < rf.delay + rf.rf.duration() - 1e-9
    }
}

/// Nominal gradient waveforms and per-block axis indices preserved before hardware distortion.
pub type NominalGradients = (Vec<Waveform>, Vec<[Option<usize>; 3]>);

/// Cumulative Pulseq 1.4/1.5 k-space and acquisition counters active at one block
/// (from `LABELSET` and `LABELINC` extensions).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockLabels {
    pub lin: i32,
    pub par: i32,
    pub slc: i32,
    pub eco: i32,
    pub phs: i32,
    pub rep: i32,
    pub set: i32,
    pub avg: i32,
    pub seg: i32,
    pub trid: i32,
    pub rev: bool,
    pub nav: bool,
    pub noise: bool,
    pub pmc: bool,
    /// 0 for every repetition, 1 for the first only, 2 for the last only.
    pub once: i32,
    pub has_labels: bool,
}

/// Labels of the Pulseq specification that set no counter kept in [`BlockLabels`]. They steer the
/// scanner's reconstruction or prescription, not the spins.
const OTHER_LABELS: [&str; 9] =
    ["ACQ", "IMA", "NOISE", "NOPOS", "NOROT", "NOSCL", "OFF", "REF", "SMS"];
const COUNTERS: [&str; 14] = [
    "AVG", "ECO", "LIN", "NAV", "ONCE", "PAR", "PHS", "PMC", "REP", "REV", "SEG", "SET", "SLC",
    "TRID",
];

/// Labels in the file that the Pulseq specification does not name. The reader skips them, for a
/// label changes no pulse, gradient or readout.
pub fn unknown_labels(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (name, rows) in sections(text).unwrap_or_default() {
        if !name.starts_with("extension LABEL") {
            continue;
        }
        for (_, row) in rows {
            let label = row.split_whitespace().nth(2).unwrap_or_default().to_ascii_uppercase();
            let known =
                COUNTERS.contains(&label.as_str()) || OTHER_LABELS.contains(&label.as_str());
            if !known && !out.contains(&label) {
                out.push(label);
            }
        }
    }
    out
}

fn apply_label(dst: &mut BlockLabels, name: &str, val: i32, inc: bool) {
    dst.has_labels = true;
    let upd = |slot: &mut i32| {
        if inc {
            *slot = slot.saturating_add(val);
        } else {
            *slot = val;
        }
    };
    let upd_flag = |slot: &mut bool| {
        if inc {
            *slot = i32::from(*slot).saturating_add(val) != 0;
        } else {
            *slot = val != 0;
        }
    };
    match name {
        "LIN" => upd(&mut dst.lin),
        "PAR" => upd(&mut dst.par),
        "SLC" => upd(&mut dst.slc),
        "ECO" => upd(&mut dst.eco),
        "PHS" => upd(&mut dst.phs),
        "REP" => upd(&mut dst.rep),
        "SET" => upd(&mut dst.set),
        "AVG" => upd(&mut dst.avg),
        "SEG" => upd(&mut dst.seg),
        "TRID" => upd(&mut dst.trid),
        "REV" => upd_flag(&mut dst.rev),
        "NAV" => upd_flag(&mut dst.nav),
        "NOISE" => upd_flag(&mut dst.noise),
        "PMC" => upd_flag(&mut dst.pmc),
        "ONCE" => upd(&mut dst.once),
        _ => {}
    }
}

/// Physiological or external trigger attached to a block via Pulseq `TRIGGERS` extension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriggerEvent {
    pub trigger_type: usize,
    pub channel: usize,
    pub delay_s: f64,
    pub duration_s: f64,
}

/// Pulseq 1.5 `SOFT_DELAY` extension attached to a block.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftDelay {
    pub num: usize,
    pub offset_s: f64,
    pub factor: f64,
    pub hint: String,
}

#[derive(Clone, Debug)]
pub struct Sequence {
    pub version: (u32, u32, u32),
    pub definitions: BTreeMap<String, String>,
    pub blocks: Vec<Block>,
    pub rf: Vec<RfEvent>,
    /// Number of every pulse of `rf` in the file.
    pub rf_numbers: Vec<usize>,
    pub gradients: Vec<Waveform>,
    pub adc: Vec<Adc>,
    /// Optional per-sample Pulseq 1.5 ADC phase modulation (radians) indexed by ADC event
    /// (empty when no ADC event uses a `phase_mod` shape).
    pub adc_phase_mod: Vec<Option<Vec<f64>>>,
    /// True if the file holds a valid MD5 signature.
    pub signed: bool,
    /// Extensions that drive several transmit channels.
    pub parallel_transmit: bool,
    /// Optional time-varying zeroth-order B0 offsets (Hz, Pulseq +B0 sign) per block,
    /// populated by hardware models (B0 eddy currents and/or concomitant Maxwell fields).
    pub b0_offsets: Vec<Option<Waveform>>,
    /// Nominal (undistorted) gradients preserved when a hardware model (GIRF or concomitant)
    /// modifies `gradients`, so receiver demodulation (`readout.k`) uses the nominal k-space
    /// rather than cancelling hardware imperfections.
    pub nominal_gradients: Option<NominalGradients>,
    /// Cumulative Pulseq `LABELSET`/`LABELINC` state per block (empty if no label extensions).
    pub block_labels: Vec<BlockLabels>,
    /// Optional Pulseq `TRIGGERS` extension per block (empty if no trigger extensions).
    pub triggers: Vec<Option<TriggerEvent>>,
    /// Optional Pulseq 1.5 `SOFT_DELAY` extension per block (empty if no soft delays).
    pub soft_delays: Vec<Option<SoftDelay>>,
    /// Optional Pulseq 1.5.1 `RF_SHIMS` complex channel weights `[re, im]` per block (empty if none).
    pub rf_shims: Vec<Option<Vec<[f64; 2]>>>,
    /// Optional dynamic multi-channel pTx RF waveforms indexed by `rf_idx` -> `[channel][sample] = (bx_t, by_t)`
    /// in tesla (populated by [`ptx::drives_for_nucleus`] / [`ptx::parse_ptx_for_nucleus`]).
    pub ptx_rf_waves: BTreeMap<usize, Vec<Vec<(f64, f64)>>>,
    /// Optional Pulseq 1.5.1 `ROTATIONS` 3x3 orthogonal rotation matrices per block (logical -> physical
    /// scanner frame). When present, the block's gradients are already rotated into the physical frame.
    pub rotations: Vec<Option<[[f64; 3]; 3]>>,
    /// Target NMR nucleus whose gyromagnetic ratio converted Pulseq Hz / Hz/m into SI T / T/m.
    pub nucleus: crate::Nucleus,
    /// How much tissue the spins stand for; the file itself cannot say so.
    pub object: given::Object,
}

impl Default for Sequence {
    fn default() -> Self {
        Self {
            version: (1, 4, 0),
            definitions: BTreeMap::new(),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: crate::Nucleus::H1,
            object: given::Object::File,
        }
    }
}

impl Sequence {
    pub fn duration(&self) -> f64 {
        self.blocks.iter().map(|b| b.duration).sum()
    }

    /// Optional per-sample Pulseq 1.5 ADC phase modulation (radians) for `adc_idx`.
    #[inline]
    pub fn adc_phase_mod(&self, adc_idx: usize) -> Option<&[f64]> {
        self.adc_phase_mod.get(adc_idx).and_then(|o| o.as_deref())
    }

    /// Receiver demodulation phase (radians) at sample `sample_k` and local block time `time_s`
    /// of ADC event `adc_idx`: `adc.phase + 2*pi*adc.freq*(time_s - adc.delay) + phase_mod[sample_k]`.
    #[inline]
    pub fn adc_sample_phase(&self, adc_idx: usize, sample_k: usize, time_s: f64) -> f64 {
        let a = &self.adc[adc_idx];
        let base = a.phase + std::f64::consts::TAU * a.freq * (time_s - a.delay);
        match self.adc_phase_mod(adc_idx) {
            Some(pm) if sample_k < pm.len() => base + pm[sample_k],
            _ => base,
        }
    }

    /// Receiver demodulation phase (radians) at the midpoint of ADC event `adc_idx`.
    #[inline]
    pub fn adc_mid_phase(&self, adc_idx: usize) -> f64 {
        let a = &self.adc[adc_idx];
        let dur = a.samples as f64 * a.dwell;
        let mid_k = a.samples / 2;
        self.adc_sample_phase(adc_idx, mid_k, a.delay + 0.5 * dur)
    }

    /// Distinct hint names of any `SOFT_DELAY` extensions still active on blocks.
    pub fn soft_delay_hints(&self) -> Vec<String> {
        let mut hints = Vec::new();
        for sd in self.soft_delays.iter().flatten() {
            if !hints.contains(&sd.hint) {
                hints.push(sd.hint.clone());
            }
        }
        hints
    }

    /// True if any block carries a Pulseq `TRIGGERS` extension.
    pub fn has_triggers(&self) -> bool {
        self.triggers.iter().any(Option::is_some)
    }

    /// Return a copy whose RF (`T`) and gradient (`T/m`) waveforms are scaled by
    /// `gamma_X / gamma_1H` so proton-gamma Bloch solvers (`bloch`, `mt`, `signal`, `compartment`)
    /// evolve the target `nucleus` with the exact physical nutation and gradient frequencies.
    pub fn scaled_for_nucleus(&self, nucleus: crate::Nucleus) -> Result<Self, Error> {
        let ratio = nucleus.relative_to_h1()?;
        if (ratio - 1.0).abs() < 1e-15 {
            return Ok(self.clone());
        }
        let mut out = self.clone();
        out.nucleus = nucleus;
        for ev in &mut out.rf {
            for (bx, by) in &mut ev.rf.b1 {
                *bx *= ratio;
                *by *= ratio;
            }
        }
        for channels in out.ptx_rf_waves.values_mut() {
            for wave in channels {
                for (bx, by) in wave {
                    *bx *= ratio;
                    *by *= ratio;
                }
            }
        }
        for w in &mut out.gradients {
            for (_, g) in w {
                *g *= ratio;
            }
        }
        if let Some((nom_g, _)) = &mut out.nominal_gradients {
            for w in nom_g {
                for (_, g) in w {
                    *g *= ratio;
                }
            }
        }
        for w in out.b0_offsets.iter_mut().flatten() {
            for (_, f) in w {
                *f *= ratio;
            }
        }
        Ok(out)
    }

    /// Applies Pulseq 1.5 `SOFT_DELAY` duration overrides (`(hint_or_num, value_s)`).
    ///
    /// For every block carrying a matching `SOFT_DELAY` extension (matched case-insensitively by
    /// `hint` or by `#<num>`), sets `block.duration = value_s / factor + offset_s` rounded to
    /// `BlockDurationRaster` (if present), verifies the new duration still fits all RF/gradient/ADC
    /// events in the block, and removes the applied extension entry.
    pub fn apply_soft_delays(&mut self, overrides: &[(String, f64)]) -> Result<usize, Error> {
        if overrides.is_empty() {
            return Ok(0);
        }
        if self.soft_delays.is_empty() {
            return Err(Kind::Usage.error("the sequence contains no SOFT_DELAY extensions"));
        }
        let block_raster = self
            .definitions
            .get("BlockDurationRaster")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let mut applied_blocks = 0usize;
        for (key, value_s) in overrides {
            if !value_s.is_finite() {
                return Err(Kind::Usage.error(format!("soft delay '{key}': value must be finite")));
            }
            let key_trimmed = key.trim();
            let by_num = key_trimmed.strip_prefix('#').and_then(|s| s.parse::<usize>().ok());
            let mut matched = false;
            for bi in 0..self.blocks.len() {
                let Some(sd) = self.soft_delays.get(bi).and_then(Option::as_ref) else {
                    continue;
                };
                let is_match = match by_num {
                    Some(n) => sd.num == n,
                    None => sd.hint.eq_ignore_ascii_case(key_trimmed),
                };
                if !is_match {
                    continue;
                }
                matched = true;
                let raw_dur = value_s / sd.factor + sd.offset_s;
                if !raw_dur.is_finite() || raw_dur < 0.0 {
                    return Err(Kind::Usage.error(format!(
                        "soft delay '{}' on block {} yields invalid duration {:.6} s",
                        sd.hint,
                        bi + 1,
                        raw_dur
                    )));
                }
                let dur = match block_raster {
                    Some(r) => (raw_dur / r).round().max(1.0) * r,
                    None => raw_dur,
                };
                // Verify all events inside this block still fit inside `dur`.
                let blk = &self.blocks[bi];
                let mut min_end = 0.0_f64;
                if let Some(rf_i) = blk.rf {
                    let ev = &self.rf[rf_i];
                    min_end = min_end.max(ev.delay + ev.rf.duration());
                }
                for g_i in blk.gradients.into_iter().flatten() {
                    if let Some(&(t_end, _)) = self.gradients[g_i].last() {
                        min_end = min_end.max(t_end);
                    }
                }
                if let Some(adc_i) = blk.adc {
                    let adc = &self.adc[adc_i];
                    min_end = min_end.max(adc.delay + adc.samples as f64 * adc.dwell);
                }
                if dur + 1e-9 < min_end {
                    return Err(Kind::Usage.error(format!(
                        "soft delay '{}' on block {} ({:.3} ms) is shorter than its events ({:.3} ms)",
                        sd.hint,
                        bi + 1,
                        dur * 1e3,
                        min_end * 1e3
                    )));
                }
                self.blocks[bi].duration = dur;
                self.soft_delays[bi] = None;
                applied_blocks += 1;
            }
            if !matched {
                return Err(
                    Kind::Usage.error(format!("no SOFT_DELAY extension matches '{key_trimmed}'"))
                );
            }
        }
        if self.soft_delays.iter().all(Option::is_none) {
            self.soft_delays.clear();
        }
        Ok(applied_blocks)
    }

    /// Zeroth gradient moment in cycles/m on each axis. Times in seconds are
    /// relative to the beginning of the zero-based block. Uses the gradients
    /// currently present in the sequence, including any applied system response.
    pub fn gradient_moment(&self, block: usize, from: f64, to: f64) -> Result<Vec3, Error> {
        let b = self.blocks.get(block).ok_or_else(|| Kind::Usage.error("unknown block"))?;
        if !(from.is_finite()
            && to.is_finite()
            && b.duration.is_finite()
            && 0.0 <= from
            && from <= to
            && to <= b.duration)
        {
            return Err(Kind::Usage.error("expected 0 <= from <= to <= block duration"));
        }
        if b.gradients.iter().flatten().any(|&id| id >= self.gradients.len()) {
            return Err(Kind::File.error("unknown gradient in block"));
        }
        let moment = crate::echo::moments(self, b, from, to);
        if moment.iter().any(|v| !v.is_finite()) {
            return Err(Kind::File.error("non-finite gradient moment"));
        }
        Ok(moment)
    }

    /// Refuse a file with a readout during a pulse, as in SWIFT and ZTE, for a calculation that
    /// takes every pulse as a whole.
    pub fn refuse_readout_during_pulse(&self) -> Result<(), Error> {
        let during = |b: &Block| b.readout_during_pulse(self);
        match self.blocks.iter().position(during) {
            None => Ok(()),
            Some(i) => Err(Kind::Refused.error(format!(
                "block {}: a readout during the pulse; only 'vlab signal' and 'vlab image' follow \
                 the magnetisation within a pulse",
                i + 1
            ))),
        }
    }

    pub fn b0_offset(&self, block: usize) -> Option<&Waveform> {
        self.b0_offsets.get(block).and_then(Option::as_ref)
    }

    /// Returns a view of this sequence with its original nominal gradients restored
    /// (for echo-centre / receiver-demodulation calculation).
    pub fn with_nominal_gradients(&self) -> Option<Sequence> {
        let (grads, block_grads) = self.nominal_gradients.as_ref()?;
        let mut s = self.clone();
        s.gradients = grads.clone();
        for (b, &g) in s.blocks.iter_mut().zip(block_grads) {
            b.gradients = g;
        }
        s.nominal_gradients = None;
        Some(s)
    }

    pub fn definition_numbers(&self, key: &str) -> Option<Vec<f64>> {
        self.definitions.get(key)?.split_whitespace().map(|v| v.parse().ok()).collect()
    }

    /// Reads a `[DEFINITIONS]` entry expecting three strictly positive finite numbers.
    pub fn definition_vec3(&self, key: &str) -> Result<Option<Vec3>, Error> {
        if !self.definitions.contains_key(key) {
            return Ok(None);
        }
        self.definition_numbers(key)
            .and_then(|v| Vec3::try_from(v).ok())
            .filter(|v| v.iter().all(|x| x.is_finite() && *x > 0.0))
            .map(Some)
            .ok_or_else(|| {
                Kind::File.error(format!("definition {key} must hold three positive numbers"))
            })
    }
}

impl Sequence {
    /// The gradient on one axis from the start to the end of a block. Two points at the same time are
    /// a jump.
    pub fn gradient_trace(&self, block: &Block, axis: usize) -> Waveform {
        let wave = block.gradients[axis].map_or(&[][..], |i| &self.gradients[i]);
        let (Some(first), Some(last)) = (wave.first(), wave.last()) else {
            return vec![(0.0, 0.0), (block.duration, 0.0)];
        };
        // Before its delay and after its end a gradient is zero.
        let mut points = Vec::with_capacity(wave.len() + 4);
        if first.0 > 1e-9 {
            points.extend([(0.0, 0.0), (first.0, 0.0)]);
        }
        points.extend_from_slice(wave);
        if block.duration - last.0 > 1e-9 {
            points.extend([(last.0, 0.0), (block.duration, 0.0)]);
        }
        points
    }
}
