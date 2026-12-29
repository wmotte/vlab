//! Preparation-only Pulseq files, as the Pulseq-CEST library holds them: long pulses, waits, a
//! crusher and one ADC event per measurement. There is no encoding, so there is no `Program`.
//!
//! The main reader puts the frequency offset into the samples of each pulse. For a pulse of 2 s
//! at 60 offsets that takes a hundred million samples. Here the envelope stays apart from the
//! frequency, and equal samples in a row become one. Version 1.3 is read as well.
use super::*;
use crate::echo::moment;

/// Constant stretches of a pulse: B1 in Hz, phase in radians, duration in seconds.
pub type Envelope = Vec<(f64, f64, f64)>;

#[derive(Clone, Debug)]
pub enum Step {
    Wait(f64),
    /// `envelope` is an index into `Saturation::envelopes`, and `freq` is in Hz.
    Pulse {
        envelope: usize,
        freq: f64,
        phase: f64,
        before: f64,
        after: f64,
    },
    /// Gradients with a net moment: nothing transverse is left at the end of the block.
    Crush(f64),
    /// A readout at the start of its block, which goes on for `after` seconds.
    Adc {
        after: f64,
        crush: bool,
    },
}

/// Net gradient moment of a block in cycles over the voxel (`VoxelSize`, or 1 mm). At least `CRUSH`
/// leaves at most 13% of anything transverse, and none for a whole number of cycles; it counts as
/// nothing. At most `WAIT` takes 2e-4 away, and counts as no gradient.
const CRUSH: f64 = 2.0;
const WAIT: f64 = 0.01;

#[derive(Debug)]
pub struct Saturation {
    pub definitions: BTreeMap<String, String>,
    /// Whether the file is as it was signed; `None` without a signature.
    pub signature: Option<bool>,
    pub envelopes: Vec<Envelope>,
    pub steps: Vec<Step>,
}

/// `field` in tesla and the gyromagnetic ratio of the nucleus convert offsets in ppm, which only 1.5
/// files have.
pub fn parse(text: &str, field: f64, gamma_hz_per_t: f64) -> Result<Saturation, Error> {
    read(text, field, gamma_hz_per_t).map_err(|e| Kind::File.error(e))
}

fn read(text: &str, field: f64, gamma_hz_per_t: f64) -> Result<Saturation, String> {
    if !(field.is_finite() && field > 0.0) {
        return Err(format!("main field B0 ({field} T) must be positive and finite"));
    }
    if !(gamma_hz_per_t.is_finite() && gamma_hz_per_t > 0.0) {
        return Err("the gyromagnetic ratio must be positive and finite".into());
    }
    // The library adds to its files after they were signed. Nothing here judges safety, so a
    // signature that does not match is passed on instead of refused.
    let sections = sections(text)?;
    let signature = signature_offset(text)
        .map(|_| signature(text).is_ok() && after_signature(&sections).is_none());
    let empty = Rows::new();
    let get = |name: &str| sections.iter().find(|s| s.0 == name).map_or(&empty, |s| &s.1);
    let known = [
        "[VERSION]",
        "[DEFINITIONS]",
        "[BLOCKS]",
        "[RF]",
        "[GRADIENTS]",
        "[TRAP]",
        "[ADC]",
        "[DELAYS]",
        "[EXTENSIONS]",
        "[SHAPES]",
        "[SIGNATURE]",
    ];
    for (name, _) in &sections {
        if name.starts_with("extension RF_SHIMS") {
            return Err("the pulses differ per transmit channel; only one channel is read".into());
        }
        let kind = name.split_whitespace().nth(1);
        if !known.contains(&name.as_str())
            && !matches!(kind, Some("TRIGGERS" | "LABELSET" | "LABELINC" | "SOFT_DELAY"))
        {
            return Err(format!("section '{name}' is not supported in a saturation sequence"));
        }
    }
    let mut minor = None;
    for &row in get("[VERSION]") {
        let mut f = Fields::new(row);
        let (key, value) = (f.text()?, f.text()?);
        if key == "major" && value != "1" {
            return Err(format!("Pulseq version {value} is not supported"));
        }
        if key == "minor" {
            minor = value.parse::<u32>().ok();
        }
    }
    let minor = minor.filter(|v| (3..=5).contains(v)).ok_or("only Pulseq 1.3 to 1.5 is read")?;
    let (old, v15) = (minor == 3, minor == 5);

    // PyPulseq repeats a definition now and then; the last one counts there, and so it does here.
    let definitions: BTreeMap<String, String> = (get("[DEFINITIONS]").iter())
        .map(|&(_, l)| l.split_once(char::is_whitespace).unwrap_or((l, "")))
        .map(|(k, v)| (k.to_string(), v.trim().to_string()))
        .collect();
    let raster_time = |key: &str, fixed: f64| -> Result<f64, String> {
        if old {
            return Ok(fixed);
        }
        (definitions.get(key).and_then(|v| v.parse::<f64>().ok()))
            .filter(|v| *v > 0.0 && v.is_finite())
            .ok_or_else(|| format!("definition {key} is missing or invalid"))
    };
    let raster = Raster {
        rf: raster_time("RadiofrequencyRasterTime", 1e-6)?,
        gradient: raster_time("GradientRasterTime", 1e-5)?,
        block: raster_time("BlockDurationRaster", 1e-5)?,
    };
    let budget = Budget(Cell::new(MAX_SAMPLES));
    let shapes = shapes(get("[SHAPES]"), &budget, old)?;
    let mhz = gamma_hz_per_t * field * 1e-6;

    struct Pulse {
        envelope: usize,
        delay: f64,
        duration: f64,
        freq: f64,
        phase: f64,
    }
    let mut envelopes: Vec<Envelope> = Vec::new();
    let mut have: BTreeMap<(u64, usize, usize, String), (usize, f64)> = BTreeMap::new();
    let mut rf_index = BTreeMap::new();
    let rf = events(get("[RF]"), "rf", 0, &mut rf_index, |f| {
        let amplitude = f.num()?;
        let (magnitude, phase) = (f.id()?, f.id()?);
        let (time, name) = if old {
            (TimeShape::Raster, String::new())
        } else {
            let text = f.text()?;
            let time = Fields { line: f.line, it: text.split_whitespace() }.time_shape()?;
            (time, text.to_string())
        };
        if v15 {
            f.time(1e-6)?; // the centre, which only matters for an echo
        }
        let delay = f.time(1e-6)?;
        let (ppm, phase_ppm) = if v15 { (f.num()?, f.num()?) } else { (0.0, 0.0) };
        let freq = f.num()? + ppm * mhz;
        let phase0 = f.num()? + phase_ppm * mhz;
        if !(freq.is_finite() && phase0.is_finite()) {
            return Err("RF frequency or phase is not finite".into());
        }
        if v15 {
            f.text()?;
        } else {
            // Some 1.4 files name a shim in two more fields.
            for id in f.it.by_ref() {
                if id != "0" {
                    return Err("the pulse differs per transmit channel; only one is read".into());
                }
            }
        }
        let shape = |id: usize| shapes.get(&id).ok_or_else(|| format!("shape {id} is missing"));
        let key = (amplitude.to_bits(), magnitude, phase, name);
        // The same shape in the file is one envelope here; `offset` is where its samples start.
        let (envelope, offset) = match have.get(&key) {
            Some(&found) => found,
            None => {
                let m = shape(magnitude)?;
                let p = if phase == 0 { None } else { Some(shape(phase)?) };
                if p.is_some_and(|p| p.len() != m.len()) {
                    return Err("magnitude and phase differ in length".into());
                }
                budget.take(m.len())?;
                let (dt, start, samples) = rf_samples(m, p, time, &raster, &shapes, &budget)?;
                let mut runs = Envelope::new();
                for (m, p) in samples {
                    let b = m * amplitude;
                    if !(b.is_finite() && p.is_finite()) {
                        return Err("RF sample amplitude or phase is not finite".into());
                    }
                    match runs.last_mut() {
                        // Rounding in the file, not a change of the pulse.
                        Some(last)
                            if (last.0 - b).abs() <= 1e-7 * amplitude.abs()
                                && (last.1 - p).abs() <= 1e-7 =>
                        {
                            last.2 += dt;
                        }
                        _ => runs.push((b, p, dt)),
                    }
                }
                envelopes.push(runs);
                have.insert(key, (envelopes.len() - 1, start));
                (envelopes.len() - 1, start)
            }
        };
        let duration = envelopes[envelope].iter().map(|r| r.2).sum();
        Ok(Pulse { envelope, delay: delay + offset, duration, freq, phase: phase0 })
    })?;

    let mut gradient_index = BTreeMap::new();
    let mut gradients = events(get("[GRADIENTS]"), "gradient", 0, &mut gradient_index, |f| {
        if old {
            return Err(format!("line {}: a free gradient shape in a 1.3 file", f.line));
        }
        free_gradient(f, GAMMA_HZ_PER_T, v15, raster.gradient, &shapes, &budget)
    })?;
    let trapezoids =
        events(get("[TRAP]"), "gradient", gradients.len(), &mut gradient_index, |f| {
            trapezoid(f, GAMMA_HZ_PER_T)
        })?;
    gradients.extend(trapezoids);
    // Cycles over the voxel per hertz per metre times second.
    let voxel: [f64; 3] = (definitions.get("VoxelSize"))
        .and_then(|v| v.split_whitespace().map(|x| x.parse().ok()).collect::<Option<Vec<f64>>>())
        .and_then(|v| v.try_into().ok())
        .filter(|v: &[f64; 3]| v.iter().all(|x| x.is_finite() && *x > 0.0))
        .unwrap_or([1e-3; 3]);

    let mut adc_index = BTreeMap::new();
    let adc_ends = events(get("[ADC]"), "adc", 0, &mut adc_index, |f| {
        let (samples, dwell, delay) = (f.id()?, f.time(1e-9)?, f.time(1e-6)?);
        // Only the time counts here, not the frequency and phase that follow.
        f.it.by_ref().for_each(drop);
        Ok(delay + samples as f64 * dwell)
    })?;
    let mut delays = BTreeMap::new();
    for &row in get("[DELAYS]") {
        let mut f = Fields::new(row);
        let id = f.id()?;
        let t = f.time(1e-6)?;
        f.end()?;
        if id == 0 || delays.insert(id, t).is_some() {
            return Err(format!("line {}: delay id {id} is zero or occurs twice", row.0));
        }
    }

    let mut steps = Vec::new();
    for &row in get("[BLOCKS]") {
        let line = row.0;
        let mut f = Fields::new(row);
        f.id()?;
        let length = f.id()?;
        let pulse = match f.id()? {
            0 => None,
            id => Some(rf_index.get(&id).ok_or(format!("line {line}: rf {id} does not exist"))?),
        };
        let (mut waves, mut twists) = (0, 0.0_f64);
        let mut end = 0.0_f64;
        for size in voxel {
            let id = f.id()?;
            if id > 0 {
                let g = gradient_index
                    .get(&id)
                    .ok_or(format!("line {line}: gradient {id} does not exist"))?;
                let wave = &gradients[*g];
                waves += 1;
                end = wave.last().map_or(end, |p| end.max(p.0));
                twists = twists.hypot(moment(wave, 0.0, f64::INFINITY) * size);
            }
        }
        let adc = match f.id()? {
            0 => None,
            id => Some(adc_index.get(&id).ok_or(format!("line {line}: adc {id} does not exist"))?),
        };
        let pulse = pulse.map(|&i| &rf[i]);
        let busy = pulse.map_or(0.0, |p| p.delay + p.duration);
        let duration = if old {
            let wait = match length {
                0 => 0.0,
                id => *delays.get(&id).ok_or(format!("line {line}: delay {id} does not exist"))?,
            };
            adc.map_or(0.0, |&a| adc_ends[a]).max(wait).max(busy).max(end)
        } else {
            length as f64 * raster.block
        };
        if busy > duration + 1e-9 {
            return Err(format!("line {line}: a pulse lasts longer than its block"));
        }
        let crush = twists >= CRUSH;
        if !crush && twists > WAIT {
            return Err(format!(
                "line {line}: the gradients leave {twists:.2} cycles over the voxel; this route \
                 knows a crusher of at least {CRUSH} cycles or no net gradient; use `signal` or \
                 `compartment`"
            ));
        }
        steps.push(match (pulse, adc) {
            (Some(_), Some(_)) => {
                return Err(format!("line {line}: a pulse and a readout in one block"));
            }
            (Some(_), None) if waves > 0 => {
                return Err(format!(
                    "line {line}: a pulse under a gradient; use `signal` or `compartment`"
                ));
            }
            (Some(p), None) => Step::Pulse {
                envelope: p.envelope,
                freq: p.freq,
                phase: p.phase,
                before: p.delay,
                after: (duration - busy).max(0.0),
            },
            (None, Some(_)) => Step::Adc { after: duration, crush },
            (None, None) if crush => Step::Crush(duration),
            (None, None) => Step::Wait(duration),
        });
    }
    if !steps.iter().any(|s| matches!(s, Step::Adc { .. })) {
        return Err("the file has no readout".into());
    }
    Ok(Saturation { definitions, signature, envelopes, steps })
}
