use super::{
    Adc, Block, BlockLabels, RfEvent, RfUse, Sequence, SoftDelay, TriggerEvent, apply_label,
    extensions::*,
    given, ptx,
    rotations::{Rotated, rotate_block_gradients},
};
use crate::{
    error::{Error, Kind},
    pulse::{Rf, steps_under_offset},
};
use std::{cell::Cell, collections::BTreeMap};

/// Byte offset of the `\n` immediately before a `[SIGNATURE]` header line (or `0` if on line 1).
pub(super) fn signature_offset(text: &str) -> Option<(usize, usize)> {
    let mut offset = 0usize;
    for raw in text.split('\n') {
        if raw.trim() == "[SIGNATURE]" {
            let signed_end = offset.saturating_sub(1);
            return Some((signed_end, offset));
        }
        offset += raw.len() + 1;
    }
    None
}

/// Checks the MD5 signature, if there is one. Pulseq signs lines that end in a line feed; a copy
/// made on Windows can have a carriage return as well, which does not count.
pub(super) fn signature(text: &str) -> Result<bool, String> {
    use md5::{Digest, Md5};
    let Some((signed_end, sig_start)) = signature_offset(text) else { return Ok(false) };
    let field = |key: &str| {
        text[sig_start..]
            .lines()
            .find_map(|l| l.trim_start().strip_prefix(key))
            .map(str::trim)
            .map(str::to_lowercase)
    };
    if field("Type ").as_deref() != Some("md5") {
        return Err("signature of an unknown type".into());
    }
    let mut md5 = Md5::new();
    for (i, line) in text[..signed_end].split('\n').enumerate() {
        if i > 0 {
            md5.update(b"\n");
        }
        md5.update(line.strip_suffix('\r').unwrap_or(line));
    }
    let hash: String = md5.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if field("Hash ") != Some(hash) {
        return Err(
            "the signature does not match: the file was changed after it was written".into()
        );
    }
    Ok(true)
}

/// The first section behind the signature, which covers only what comes before it.
pub(super) fn after_signature<'a>(sections: &'a [(String, Rows)]) -> Option<&'a str> {
    let at = sections.iter().position(|s| s.0 == "[SIGNATURE]")?;
    sections.get(at + 1).map(|s| s.0.as_str())
}

/// Reads a complete sequence for protons (`1H`). `b0` (tesla) converts offsets in ppm, which
/// only 1.5 files have.
pub fn parse(text: &str, b0: f64) -> Result<Sequence, Error> {
    parse_for_nucleus(text, b0, crate::Nucleus::H1)
}

/// Reads a complete sequence for an arbitrary NMR [`crate::Nucleus`], converting Pulseq RF (`Hz`),
/// gradient (`Hz/m`), and `ppm` offsets using `nucleus.gamma_hz_per_t()` into physical SI units
/// (tesla, T/m, and Hz).
pub fn parse_for_nucleus(text: &str, b0: f64, nucleus: crate::Nucleus) -> Result<Sequence, Error> {
    let gamma = nucleus.gamma_hz_per_t()?;
    let mut seq = read_with_gamma(text, b0, gamma, None, false).map_err(|e| Kind::File.error(e))?;
    seq.nucleus = nucleus;
    Ok(seq)
}

/// What the readers of the events share.
struct Context {
    gamma_hz_per_t: f64,
    /// Proton-like offset in Hz of 1 ppm.
    mhz: f64,
    v13: bool,
    v15: bool,
    raster: Raster,
    budget: Budget,
    shapes: BTreeMap<usize, Vec<f64>>,
}

impl Context {
    fn shape(&self, id: usize) -> Result<&Vec<f64>, String> {
        self.shapes.get(&id).ok_or_else(|| format!("shape {id} does not exist"))
    }
}

/// Refuse unknown sections; returns whether the file has shims for several transmit channels.
fn check_sections(sections: &[(String, Rows)]) -> Result<bool, String> {
    let mut parallel_transmit = false;
    for (name, _) in sections {
        match name.as_str() {
            "[VERSION]" | "[DEFINITIONS]" | "[BLOCKS]" | "[RF]" | "[GRADIENTS]" | "[TRAP]"
            | "[ADC]" | "[DELAYS]" | "[EXTENSIONS]" | "[SHAPES]" | "[SIGNATURE]" => {}
            other => match other.split_whitespace().nth(1) {
                Some("TRIGGERS" | "LABELSET" | "LABELINC" | "SOFT_DELAY" | "ROTATIONS") => {}
                Some("RF_SHIMS") => parallel_transmit = true,
                _ => return Err(format!("unknown section '{other}'")),
            },
        }
    }
    Ok(parallel_transmit)
}

fn version(rows: &Rows) -> Result<(u32, u32, u32), String> {
    let mut version = [None; 3];
    for &row in rows {
        let mut f = Fields::new(row);
        let slot = match f.text()? {
            "major" => 0,
            "minor" => 1,
            "revision" => 2,
            other => return Err(format!("line {}: unknown version field '{other}'", row.0)),
        };
        let value = f.id()?;
        version[slot] = Some(
            u32::try_from(value)
                .map_err(|_| format!("line {}: version number {value} is too large", row.0))?,
        );
        f.end()?;
    }
    let [Some(major), Some(minor), Some(revision)] = version else {
        return Err("no complete [VERSION] section; is this a Pulseq file?".into());
    };
    Ok((major, minor, revision))
}

fn definitions(rows: &Rows) -> Result<BTreeMap<String, String>, String> {
    let mut definitions = BTreeMap::new();
    for &(line, text) in rows {
        let (key, value) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
        if definitions.insert(key.to_string(), value.trim().to_string()).is_some() {
            return Err(format!("line {line}: definition {key} occurs twice"));
        }
    }
    Ok(definitions)
}

fn rasters(definitions: &BTreeMap<String, String>, v13: bool) -> Result<Raster, String> {
    let raster_time = |key: &str, default_v13: f64| -> Result<f64, String> {
        match definitions.get(key) {
            None if v13 => Ok(default_v13),
            Some(v) => v
                .parse::<f64>()
                .ok()
                .filter(|v| *v > 0.0 && v.is_finite())
                .ok_or_else(|| format!("definition {key} is missing or invalid")),
            None => Err(format!("definition {key} is missing or invalid")),
        }
    };
    Ok(Raster {
        rf: raster_time("RadiofrequencyRasterTime", 1e-6)?,
        gradient: raster_time("GradientRasterTime", 10e-6)?,
        block: raster_time("BlockDurationRaster", 10e-6)?,
    })
}

fn rf_use(name: &str) -> Result<RfUse, String> {
    Ok(match name {
        "e" => RfUse::Excitation,
        "r" => RfUse::Refocusing,
        "i" => RfUse::Inversion,
        "s" => RfUse::Saturation,
        "p" => RfUse::Preparation,
        "o" => RfUse::Other,
        "u" => RfUse::Undefined,
        other => return Err(format!("unknown use '{other}'")),
    })
}

/// The carrier of an RF pulse, and whether a constant pulse may stay in its frame.
struct Carrier {
    amplitude: f64,
    phase0: f64,
    freq: f64,
    may_stay: bool,
    channels: usize,
}

/// The waveform in tesla with its carrier, on a finer raster `dt` where the carrier needs that.
fn modulated(
    ctx: &Context,
    carrier: &Carrier,
    mut samples: Vec<(f64, f64)>,
    start: f64,
    dt: &mut f64,
) -> Result<Vec<(f64, f64)>, String> {
    let &Carrier { amplitude, phase0, freq, may_stay, channels } = carrier;
    // Compute the explicit modulation sample count first. Short off-resonance block pulses
    // (up to 65,536 samples) are still expanded explicitly on the raster so every consumer sees
    // the modulated waveform; long constant-envelope CW block pulses above that threshold stay
    // as one sample in the carrier frame (`is_carrier_block()`) to avoid blowing the ctx.budget.
    const MAX_MODULATED_BLOCK: usize = 65_536;
    let block = if samples.len() == channels { (*dt * freq.abs() * 3600.0).ceil() } else { 1.0 };
    let parts = (*dt / ctx.raster.rf).round().max(steps_under_offset(*dt, freq)).max(block);
    if !parts.is_finite() {
        return Err("the frequency is out of range".into());
    }
    let parts = parts as usize;
    let carrier_block = may_stay
        && channels == 1
        && freq != 0.0
        && parts > MAX_MODULATED_BLOCK
        && !samples.is_empty()
        && (samples.len() == 1 || samples.iter().all(|&s| s == samples[0]));
    Ok(if carrier_block {
        let (m, p) = samples[0];
        *dt *= samples.len() as f64;
        if !(2.0 * std::f64::consts::PI * freq * *dt).is_finite() {
            return Err("the frequency is out of range".into());
        }
        let angle = p + phase0 + 2.0 * std::f64::consts::PI * freq * start;
        vec![(amplitude * m * angle.cos(), amplitude * m * angle.sin())]
    } else {
        if freq != 0.0 && parts > 1 {
            ctx.budget.take(samples.len().saturating_mul(parts - 1))?;
            *dt /= parts as f64;
            samples = samples.iter().flat_map(|s| std::iter::repeat_n(*s, parts)).collect();
        }
        let per_channel = samples.len() / channels;
        samples
            .iter()
            .enumerate()
            .map(|(i, &(m, p))| {
                let j = if channels == 1 { i } else { i % per_channel };
                let t = start + (j as f64 + 0.5) * *dt;
                let angle = p + phase0 + 2.0 * std::f64::consts::PI * freq * t;
                (amplitude * m * angle.cos(), amplitude * m * angle.sin())
            })
            .collect()
    })
}

/// Reads one RF event; also returns whether it holds several transmit channels.
fn rf_event(
    f: &mut Fields<'_>,
    ctx: &Context,
    tx: Option<&mut ptx::Selection>,
) -> Result<(RfEvent, bool), String> {
    let amplitude = f.num()? / ctx.gamma_hz_per_t;
    let magnitude = ctx.shape(f.id()?)?;
    let phase = match f.id()? {
        0 => None,
        id => Some(ctx.shape(id)?),
    };
    let time = if ctx.v13 { TimeShape::Raster } else { f.time_shape()? };
    let center = if ctx.v15 { Some(f.time(1e-6)?) } else { None };
    let delay = f.time(1e-6)?;
    let (ppm, phase_ppm) = if ctx.v15 { (f.num()?, f.num()?) } else { (0.0, 0.0) };
    let freq = f.num()? + ppm * ctx.mhz;
    let phase0 = f.num()? + phase_ppm * ctx.mhz;
    let use_ = rf_use(if ctx.v15 { f.text()? } else { "u" })?;
    let n = magnitude.len();
    ctx.budget.take(n)?;
    if phase.is_some_and(|p| p.len() != n) {
        return Err("magnitude and phase differ in length".into());
    }
    // Only the explicit pTx reader can interpret a repeated RF time axis (2..=64 channels).
    // The ordinary reader continues to reject these waveforms.
    let repeated = if tx.is_some()
        && let TimeShape::Id(id) = time
    {
        ptx::repeated_dwell(ctx.shape(id)?, n)?
    } else {
        None
    };
    let (mut dt, start, samples) = if let Some((_n_ch, step)) = repeated {
        let (_, _, samples) =
            rf_samples(magnitude, phase, TimeShape::Raster, &ctx.raster, &ctx.shapes, &ctx.budget)?;
        (step * ctx.raster.rf, 0.0, samples)
    } else {
        rf_samples(magnitude, phase, time, &ctx.raster, &ctx.shapes, &ctx.budget)?
    };
    let channels = repeated.map_or(1, |(ch, _)| ch);
    let carrier = Carrier { amplitude, phase0, freq, may_stay: tx.is_none(), channels };
    let mut b1 = modulated(ctx, &carrier, samples, start, &mut dt)?;
    let per_channel = b1.len() / channels;
    if !b1.iter().all(|b| b.0.is_finite() && b.1.is_finite()) {
        return Err("amplitude, phase or frequency is out of range".into());
    }
    if repeated.is_some() {
        if let Some(tx) = tx {
            tx.capture(f.line, &b1, channels)?;
        }
        // The common timeline only needs the duration of one channel.
        b1.truncate(per_channel);
    }
    let rf = Rf { dt, b1 };
    // A time shape can start after zero. Like the delay above, centre
    // times in the internal event refer to the first represented sample.
    let center = center.map(|t| t - start);
    if center.is_some_and(|t| t < -1e-12 || t > rf.duration() + 1e-12) {
        return Err("RF centre outside the pulse".into());
    }
    let center = center.map(|t| t.clamp(0.0, rf.duration()));
    Ok((RfEvent { delay: delay + start, rf, center, freq, use_ }, repeated.is_some()))
}

/// A gradient waveform of a 1.3 file, whose samples lie halfway the raster.
fn gradient_v13(f: &mut Fields<'_>, ctx: &Context) -> Result<Vec<(f64, f64)>, String> {
    let amp = f.num()? / ctx.gamma_hz_per_t;
    let s = ctx.shape(f.id()?)?;
    let delay = f.time(1e-6)?;
    ctx.budget.take(s.len())?;
    if !amp.is_finite() || s.is_empty() {
        return Err("invalid 1.3 gradient amplitude or empty shape".into());
    }
    let mut pts = Vec::with_capacity(s.len() + 2);
    // The samples lie halfway the ctx.raster, so the gradient needs its own start from zero.
    pts.push((0.0, 0.0));
    if delay > 0.0 {
        pts.push((delay, 0.0));
    }
    for (k, &v) in s.iter().enumerate() {
        let t = delay + (k as f64 + 0.5) * ctx.raster.gradient;
        pts.push((t, amp * v));
    }
    pts.push((delay + s.len() as f64 * ctx.raster.gradient, 0.0));
    Ok(pts)
}

/// Reads one readout with its phase modulation.
fn adc_event(f: &mut Fields<'_>, ctx: &Context) -> Result<(Adc, Option<Vec<f64>>), String> {
    let samples = f.id()?;
    let dwell = f.time(1e-9)?;
    let delay = f.time(1e-6)?;
    let (ppm, phase_ppm) = if ctx.v15 { (f.num()?, f.num()?) } else { (0.0, 0.0) };
    let freq = f.num()? + ppm * ctx.mhz;
    let phase = f.num()? + phase_ppm * ctx.mhz;
    let phase_mod_id = if ctx.v15 { f.id()? } else { 0 };
    if samples == 0 || dwell == 0.0 || !freq.is_finite() || !phase.is_finite() {
        return Err("no samples, no dwell time, or non-finite ADC frequency/phase".into());
    }
    let pm = if phase_mod_id != 0 {
        let s = ctx.shape(phase_mod_id)?;
        if s.len() != samples {
            return Err(format!(
                "ADC phase modulation shape {phase_mod_id} has {} samples, expected {samples}",
                s.len()
            ));
        }
        if !s.iter().all(|v| v.is_finite()) {
            return Err("ADC phase modulation shape contains non-finite values".into());
        }
        ctx.budget.take(samples)?;
        Some(s.clone())
    } else {
        None
    };
    ctx.budget.take(samples)?;
    Ok((Adc { samples, dwell, delay, freq, phase }, pm))
}

fn shim_weights(shim_row: (usize, &str)) -> Result<Vec<[f64; 2]>, String> {
    let mut sf = Fields::new(shim_row);
    sf.id()?;
    let n_ch = sf.id()?;
    if n_ch == 0 || n_ch > 64 {
        return Err(format!("line {}: invalid RF_SHIMS channel count {n_ch}", shim_row.0));
    }
    let mut weights = Vec::with_capacity(n_ch);
    for _ in 0..n_ch {
        let amp = sf.num()?;
        let ph = sf.num()?;
        if amp < 0.0 {
            return Err(format!("line {}: negative RF_SHIMS magnitude", shim_row.0));
        }
        weights.push([amp * ph.cos(), amp * ph.sin()]);
    }
    sf.end()?;
    Ok(weights)
}

/// The extensions of the file: type, reference and next, by their place and by their number.
struct Chain {
    entries: Vec<(usize, usize, usize)>,
    index: BTreeMap<usize, usize>,
}

/// What the extensions add to one block.
#[derive(Default)]
struct BlockExtras {
    labelled: bool,
    trigger: Option<TriggerEvent>,
    soft_delay: Option<SoftDelay>,
    shim: Option<Vec<[f64; 2]>>,
    rot: Option<[[f64; 3]; 3]>,
}

impl BlockExtras {
    fn read(
        line: usize,
        extension: Option<usize>,
        chain: &Chain,
        payloads: &Payloads<'_>,
        labels: &mut BlockLabels,
    ) -> Result<Self, String> {
        // Walk the linked list of extensions attached to this block (cycle-guarded).
        let mut blk = BlockExtras::default();
        let mut cur_ext = extension;
        let mut hops = 0usize;
        while let Some(ei) = cur_ext {
            if hops >= 64 {
                return Err(format!("line {line}: extension chain exceeds 64 entries"));
            }
            hops += 1;
            let (ty, ref_id, next_id) = chain.entries[ei];
            match payloads.kinds.get(&ty) {
                Some(ExtensionKind::Label { inc }) => {
                    let (val, label) = &payloads.labels[&(ty, ref_id)];
                    apply_label(labels, label, *val, *inc);
                    blk.labelled = true;
                }
                Some(ExtensionKind::Trigger) => {
                    if blk.trigger.is_some() {
                        return Err(format!(
                            "line {line}: multiple TRIGGERS extensions attached to one block"
                        ));
                    }
                    blk.trigger = Some(payloads.triggers[&ref_id]);
                }
                Some(ExtensionKind::SoftDelay) => {
                    if blk.soft_delay.is_some() {
                        return Err(format!(
                            "line {line}: multiple SOFT_DELAY extensions attached to one block"
                        ));
                    }
                    blk.soft_delay = Some(payloads.soft_delays[&ref_id].clone());
                }
                Some(ExtensionKind::Shim) => {
                    if blk.shim.is_some() {
                        return Err(format!(
                            "line {line}: multiple RF_SHIMS extensions attached to one block"
                        ));
                    }
                    if let Some(&shim_row) = payloads.shims.get(&ref_id) {
                        blk.shim = Some(shim_weights(shim_row)?);
                    }
                }
                Some(ExtensionKind::Rotation) => {
                    if blk.rot.is_some() {
                        return Err(format!(
                            "line {line}: multiple ROTATIONS extensions attached to one block"
                        ));
                    }
                    blk.rot = Some(payloads.rotations[&ref_id]);
                }
                None => {}
            }
            cur_ext = if next_id == 0 { None } else { Some(chain.index[&next_id]) };
        }
        Ok(blk)
    }
}

/// The values of all blocks, or nothing when no block has one.
fn if_any<T>(values: Vec<Option<T>>) -> Vec<Option<T>> {
    if values.iter().any(Option::is_some) { values } else { Vec::new() }
}

/// The sequence lasts a while, and as long as it says.
fn check_duration(sequence: &Sequence) -> Result<(), String> {
    // Blocks may last no time at all, but a cycle that does has no mean energy and no signal.
    let duration = sequence.duration();
    if duration <= 0.0 || !duration.is_finite() {
        return Err(format!("the sequence lasts {duration} s"));
    }
    if sequence.definitions.contains_key("TotalDuration") {
        let total = match sequence.definition_numbers("TotalDuration").as_deref() {
            Some(&[total]) if total.is_finite() => total,
            _ => return Err("definition TotalDuration must hold one number".into()),
        };
        if (total - duration).abs() > 1e-6 * total.max(1.0) {
            return Err("TotalDuration does not match the sum of the blocks".into());
        }
    }
    Ok(())
}

pub(super) fn read_with_gamma(
    text: &str,
    b0: f64,
    gamma_hz_per_t: f64,
    mut tx: Option<&mut ptx::Selection>,
    changed: bool,
) -> Result<Sequence, String> {
    if !(b0.is_finite() && b0 > 0.0) {
        return Err(format!("main field B0 ({b0} T) must be positive and finite"));
    }
    let mut signed = if changed { signature(text).unwrap_or(false) } else { signature(text)? };
    let sections = sections(text)?;
    if let Some(name) = after_signature(&sections) {
        if !changed {
            return Err(format!("section {name} follows [SIGNATURE], so it is not signed"));
        }
        signed = false;
    }
    let empty = Rows::new();
    let get = |name: &str| sections.iter().find(|s| s.0 == name).map_or(&empty, |s| &s.1);
    if let Some(tx) = tx.as_deref_mut() {
        tx.select(get("[BLOCKS]"), get("[RF]"))?;
    }

    let mut parallel_transmit = check_sections(&sections)?;
    let (major, minor, revision) = version(get("[VERSION]"))?;
    let (v13, v15) = match (major, minor) {
        (1, 3) => (true, false),
        (1, 4) => (false, false),
        (1, 5) => (false, true),
        _ => return Err(format!("Pulseq version {major}.{minor}.{revision} is not supported")),
    };
    if !v13 && !get("[DELAYS]").is_empty() {
        return Err("section '[DELAYS]' is only valid in Pulseq 1.3".into());
    }

    let definitions = definitions(get("[DEFINITIONS]"))?;
    let raster = rasters(&definitions, v13)?;
    let budget = Budget(Cell::new(MAX_SAMPLES));
    let shapes = shapes(get("[SHAPES]"), &budget, v13)?;
    let mhz = gamma_hz_per_t * b0 * 1e-6;
    let ctx = Context { gamma_hz_per_t, mhz, v13, v15, raster, budget, shapes };

    let mut delay_index = BTreeMap::new();
    let delays = if v13 {
        events(get("[DELAYS]"), "delay", 0, &mut delay_index, |f| f.time(1e-6))?
    } else {
        Vec::new()
    };

    let mut rf_index = BTreeMap::new();
    let rf = events(get("[RF]"), "rf", 0, &mut rf_index, |f| {
        let (event, channels) = rf_event(f, &ctx, tx.as_deref_mut())?;
        parallel_transmit |= channels;
        Ok(event)
    })?;

    let mut gradient_index = BTreeMap::new();
    let mut gradients = events(get("[GRADIENTS]"), "gradient", 0, &mut gradient_index, |f| {
        if v13 {
            gradient_v13(f, &ctx)
        } else {
            free_gradient(f, gamma_hz_per_t, v15, ctx.raster.gradient, &ctx.shapes, &ctx.budget)
        }
    })?;
    let trapezoids =
        events(get("[TRAP]"), "gradient", gradients.len(), &mut gradient_index, |f| {
            trapezoid(f, gamma_hz_per_t)
        })?;
    gradients.extend(trapezoids);

    let mut adc_index = BTreeMap::new();
    let mut adc_phase_mod: Vec<Option<Vec<f64>>> = Vec::new();
    let adc = events(get("[ADC]"), "adc", 0, &mut adc_index, |f| {
        let (adc, phase_mod) = adc_event(f, &ctx)?;
        adc_phase_mod.push(phase_mod);
        Ok(adc)
    })?;

    let mut index = BTreeMap::new();
    let entries = events(get("[EXTENSIONS]"), "extension", 0, &mut index, |f| {
        Ok((f.id()?, f.id()?, f.id()?))
    })?;

    let chain = Chain { entries, index };
    let payloads = Payloads::read(&sections)?;
    let mut checked = vec![false; chain.entries.len()];

    let find = |index: &BTreeMap<usize, usize>, id: usize, what: &str, line: usize| match id {
        0 => Ok(None),
        id => index
            .get(&id)
            .map(|&i| Some(i))
            .ok_or_else(|| format!("line {line}: {what} {id} does not exist")),
    };
    let mut blocks = Vec::with_capacity(get("[BLOCKS]").len());
    let mut cur_labels = BlockLabels::default();
    let mut block_labels = Vec::with_capacity(get("[BLOCKS]").len());
    let mut triggers: Vec<Option<TriggerEvent>> = Vec::with_capacity(get("[BLOCKS]").len());
    let mut soft_delays: Vec<Option<SoftDelay>> = Vec::with_capacity(get("[BLOCKS]").len());
    let mut rf_shims: Vec<Option<Vec<[f64; 2]>>> = Vec::with_capacity(get("[BLOCKS]").len());
    let mut rotations: Vec<Option<[[f64; 3]; 3]>> = Vec::with_capacity(get("[BLOCKS]").len());
    let mut any_labels = false;

    let mut rotated = Rotated::new();
    for &row in get("[BLOCKS]") {
        let line = row.0;
        let mut f = Fields::new(row);
        if f.id()? != blocks.len() + 1 {
            return Err(format!("line {line}: block numbers do not count up from 1"));
        }
        let col1 = f.id()?;
        let delay_s_v13 = if v13 {
            find(&delay_index, col1, "delay", line)?.map_or(0.0, |i| delays[i])
        } else {
            0.0
        };
        let mut duration = if v13 { delay_s_v13 } else { col1 as f64 * ctx.raster.block };
        let rf_id = find(&rf_index, f.id()?, "rf", line)?;
        let mut g = [None; 3];
        for axis in &mut g {
            *axis = find(&gradient_index, f.id()?, "gradient", line)?;
        }
        let adc_id = find(&adc_index, f.id()?, "adc", line)?;
        let extension_id = if v13 { f.id_or_zero()? } else { f.id()? };
        let extension = find(&chain.index, extension_id, "extension", line)?;
        payloads.check(extension_id, &chain.entries, &chain.index, &mut checked)?;
        if let Some(selection) = tx.as_deref_mut()
            && selection.wants(blocks.len())
        {
            selection.shims(&payloads, extension, &chain.index, &chain.entries)?;
            selection.next_block(rf_id)?;
        }
        f.end()?;

        let extras = BlockExtras::read(line, extension, &chain, &payloads, &mut cur_labels)?;
        any_labels |= extras.labelled;
        // Apply Pulseq 1.5.1 ROTATIONS matrix (logical -> physical scanner axes) to block gradients.
        if let Some(rot) = extras.rot
            && g.iter().any(Option::is_some)
        {
            g = rotate_block_gradients(&mut gradients, g, rot, &ctx.budget, &mut rotated)
                .map_err(|e| format!("line {line}: {e}"))?;
        }
        block_labels.push(cur_labels);
        triggers.push(extras.trigger);
        soft_delays.push(extras.soft_delay);
        rf_shims.push(extras.shim);
        rotations.push(extras.rot);

        let end = [
            rf_id.map(|i| rf[i].delay + rf[i].rf.duration()),
            adc_id.map(|i| adc[i].delay + adc[i].samples as f64 * adc[i].dwell),
            // Pulseq output triggers (`trigger_type == 2`) emit a TTL pulse within the block;
            // input physio triggers (`trigger_type == 1`) wait before the block starts.
            extras.trigger.filter(|tr| tr.trigger_type == 2).map(|tr| tr.delay_s + tr.duration_s),
        ]
        .into_iter()
        .chain(g.iter().map(|g| g.map(|i: usize| gradients[i].last().map_or(0.0, |p| p.0))))
        .flatten()
        .fold(0.0, f64::max);
        if v13 {
            duration = duration.max(end);
        } else if end > duration + 1e-9 {
            return Err(format!("line {line}: an event lasts longer than its block"));
        }
        blocks.push(Block { duration, rf: rf_id, gradients: g, adc: adc_id });
    }
    if blocks.is_empty() {
        return Err("the file contains no blocks".into());
    }

    let mut rf_numbers = vec![0; rf.len()];
    for (&number, &i) in &rf_index {
        rf_numbers[i] = number;
    }
    let sequence = Sequence {
        version: (major, minor, revision),
        definitions,
        blocks,
        rf,
        rf_numbers,
        gradients,
        adc,
        adc_phase_mod: if_any(adc_phase_mod),
        signed,
        parallel_transmit,
        b0_offsets: Vec::new(),
        nominal_gradients: None,
        block_labels: if any_labels { block_labels } else { Vec::new() },
        triggers: if_any(triggers),
        soft_delays: if_any(soft_delays),
        rf_shims: if_any(rf_shims),
        ptx_rf_waves: BTreeMap::new(),
        rotations: if_any(rotations),
        nucleus: crate::Nucleus::H1,
        object: given::Object::File,
    };
    check_duration(&sequence)?;
    Ok(sequence)
}

type RfSamples = (f64, f64, Vec<(f64, f64)>);

/// Returns sample duration, start of the first sample and (magnitude, phase in rad) per sample.
/// Supports uniform midpoint grids, constant block pulses at interval edges, non-block RF sampled
/// at interval edges, and strictly increasing uneven RF time shapes (via exact piecewise-linear
/// complex resampling onto a uniform midpoint grid).
pub(super) fn rf_samples(
    magnitude: &[f64],
    phase: Option<&Vec<f64>>,
    time: TimeShape,
    raster: &Raster,
    shapes: &BTreeMap<usize, Vec<f64>>,
    budget: &Budget,
) -> Result<RfSamples, String> {
    const TURN: f64 = 2.0 * std::f64::consts::PI;
    let at = |i: usize| (magnitude[i], phase.map_or(0.0, |p| p[i] * TURN));
    let n = magnitude.len();
    let all = || (0..n).map(at).collect::<Vec<_>>();
    let id = match time {
        TimeShape::Raster => return Ok((raster.rf, 0.0, all())),
        // Pulseq defines -1 for gradients only. PyPulseq reads an RF pulse with it on the whole
        // raster, which is twice as long as on half of it, so neither reading is safe.
        TimeShape::HalfRaster => {
            return Err("time shape -1 (oversampling) exists for gradients only; give the RF \
                        pulse its own time shape or a finer RadiofrequencyRasterTime"
                .into());
        }
        TimeShape::Id(id) => id,
    };
    let t = shapes.get(&id).ok_or_else(|| format!("time shape {id} does not exist"))?;
    if t.len() != n || n < 2 {
        return Err("time shape and magnitude differ in length".into());
    }
    if !t[0].is_finite() || t[0] < 0.0 {
        return Err("time shape does not increase".into());
    }
    let mut min_step = f64::INFINITY;
    for w in t.windows(2) {
        if !w[1].is_finite() || w[1] <= w[0] {
            return Err("time shape does not increase".into());
        }
        min_step = min_step.min(w[1] - w[0]);
    }
    let step = t[1] - t[0];
    let tol = 1e-3 * step;
    let uniform = t.windows(2).all(|w| (w[1] - w[0] - step).abs() <= tol);
    if uniform && (t[0] - step / 2.0).abs() < tol {
        // Samples at interval midpoints, with a dwell time longer than the raster.
        return Ok((step * raster.rf, 0.0, all()));
    }
    // Samples at the interval edges, as Pulseq writes a block pulse: constant in between.
    let flat = magnitude.iter().all(|m| *m == magnitude[0])
        && phase.is_none_or(|p| p.iter().all(|v| *v == p[0]));
    if flat {
        let span = t[n - 1] - t[0];
        return Ok((span * raster.rf, t[0] * raster.rf, vec![at(0)]));
    }
    // Arbitrary shaped RF on interval edges or uneven strictly increasing time knots:
    // resample the piecewise-linear complex envelope onto a uniform midpoint grid via exact
    // cell-averaged integration `(1 / dt_r) * int_{a}^{b} f(t) dt` over every overlapping knot
    // segment, preserving total complex RF area (flip angle) to machine precision even when sharp
    // waveform corners fall inside raster cells.
    let span = t[n - 1] - t[0];
    let target_step = min_step.clamp(1e-3, 1.0);
    let n_out = (span / target_step).ceil().max(1.0) as usize;
    if n_out > n {
        budget.take(n_out - n)?;
    }
    let dt_r = span / n_out as f64;
    let knots: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let (m, p) = at(i);
            (m * p.cos(), m * p.sin())
        })
        .collect();
    let eval_seg = |seg_i: usize, tau: f64| -> (f64, f64) {
        let u = ((tau - t[seg_i]) / (t[seg_i + 1] - t[seg_i])).clamp(0.0, 1.0);
        (
            knots[seg_i].0 + u * (knots[seg_i + 1].0 - knots[seg_i].0),
            knots[seg_i].1 + u * (knots[seg_i + 1].1 - knots[seg_i].1),
        )
    };
    let mut out = Vec::with_capacity(n_out);
    let mut seg = 0usize;
    for j in 0..n_out {
        let a = t[0] + j as f64 * dt_r;
        let b = if j + 1 == n_out { t[n - 1] } else { t[0] + (j + 1) as f64 * dt_r };
        while seg + 1 < n - 1 && t[seg + 1] <= a {
            seg += 1;
        }
        let mut s = seg;
        let mut area_re = 0.0_f64;
        let mut area_im = 0.0_f64;
        while s < n - 1 && t[s] < b {
            let lo = a.max(t[s]);
            let hi = b.min(t[s + 1]);
            if hi > lo {
                let (r0, i0) = eval_seg(s, lo);
                let (r1, i1) = eval_seg(s, hi);
                let w = 0.5 * (hi - lo);
                area_re += w * (r0 + r1);
                area_im += w * (i0 + i1);
            }
            if t[s + 1] <= b {
                s += 1;
            } else {
                break;
            }
        }
        let re = area_re / dt_r;
        let im = area_im / dt_r;
        out.push((re.hypot(im), im.atan2(re)));
    }
    Ok((dt_r * raster.rf, t[0] * raster.rf, out))
}

#[cfg(test)]
mod adc_phase_mod_tests {
    use super::*;

    fn pulseq_15_with_adc_phase_mod(
        samples: usize,
        shape_vals: &str,
        phase_mod_id: usize,
    ) -> String {
        format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
             [DEFINITIONS]\nAdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n\
             GradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
             [BLOCKS]\n1 100 0 0 0 0 1 0\n\
             [ADC]\n1 {samples} 100000 0 0 0 100 0.25 {phase_mod_id}\n\
             [SHAPES]\nshape_id 1\n{shape_vals}\n"
        )
    }

    #[test]
    fn parses_pulseq_15_adc_phase_modulation_exact_per_sample() {
        let text = pulseq_15_with_adc_phase_mod(4, "num_samples 4\n0.1\n0.4\n-0.7\n1.2", 1);
        let seq = parse(&text, 7.0).expect("valid Pulseq 1.5 ADC phase modulation");
        let pm = seq.adc_phase_mod(0).expect("phase mod present");
        assert_eq!(pm.len(), 4);
        assert!((pm[0] - 0.1).abs() < 1e-12);
        assert!((pm[2] - (-0.7)).abs() < 1e-12);
        let adc = &seq.adc[0];
        let p2 = seq.adc_sample_phase(0, 2, 2.5 * adc.dwell);
        let expect = 0.25 + std::f64::consts::TAU * 100.0 * (2.5 * adc.dwell) - 0.7;
        assert!((p2 - expect).abs() < 1e-12);
    }

    #[test]
    fn rejects_mismatched_or_missing_adc_phase_modulation_shape() {
        let wrong_len = pulseq_15_with_adc_phase_mod(4, "num_samples 3\n0.1\n0.2\n0.3", 1);
        assert!(parse(&wrong_len, 7.0).is_err());

        let missing_id = pulseq_15_with_adc_phase_mod(4, "num_samples 4\n0\n0\n0\n0", 99);
        assert!(parse(&missing_id, 7.0).is_err());
    }
}
