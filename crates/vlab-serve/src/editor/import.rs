//! From a Pulseq 1.4 or 1.5 file to a project, without loss.
//!
//! The ordinary reader checks the file first. The numbers then come from its text and not from
//! that reader, which already folded frequency and phase offsets into the samples.

use super::project::{Adc, Block, Gradient, ImportedAdc, ImportedRf, Node, Project, Raster, Rf};
use super::project::{Shape, Size};
use std::collections::BTreeMap;
use vlab_core::{
    GAMMA_HZ_PER_T,
    error::{Error, Kind},
    seq,
};

/// More rows than anyone edits by hand; the browser would crawl.
pub const MAX_IMPORT: usize = 20_000;

type Rows<'a> = BTreeMap<usize, Vec<&'a str>>;

fn num(row: &[&str], i: usize) -> Result<f64, Error> {
    row.get(i).and_then(|v| v.parse().ok()).ok_or_else(|| {
        Kind::File.error(format!("cannot read field {} of ‘{}’", i + 1, row.join(" ")))
    })
}

fn id(row: &[&str], i: usize) -> Result<usize, Error> {
    Ok(num(row, i)? as usize)
}

/// The project, and what the user should know about it.
pub fn import(text: &str, field_t: f64) -> Result<(Project, Vec<String>), Error> {
    let parsed = seq::parse(text, field_t)?;
    let v15 = match parsed.version {
        (1, 4, _) => false,
        (1, 5, _) => true,
        (a, b, _) => {
            return Err(Kind::File.error(format!(
                "the editor opens Pulseq 1.4 and 1.5, not {a}.{b}; convert the file first"
            )));
        }
    };
    if parsed.blocks.len() > MAX_IMPORT {
        return Err(Kind::File.error(format!(
            "the file has {} blocks; the editor opens up to {MAX_IMPORT}",
            parsed.blocks.len()
        )));
    }
    let mut notes = Vec::new();
    let mut tables: BTreeMap<&str, Rows> = BTreeMap::new();
    let mut shapes: BTreeMap<usize, Shape> = BTreeMap::new();
    let mut extensions = String::new();
    let (mut section, mut shape) = ("", 0);
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let extension = line.starts_with("extension ");
        if line.starts_with('[') || extension {
            section = line;
            if extension || line == "[EXTENSIONS]" {
                extensions.push_str(&format!("{line}\n"));
            }
            continue;
        }
        if section == "[EXTENSIONS]" || section.starts_with("extension ") {
            extensions.push_str(&format!("{line}\n"));
            continue;
        }
        let row: Vec<&str> = line.split_whitespace().collect();
        if section == "[SHAPES]" {
            match row[0] {
                "shape_id" | "Shape_ID" => {
                    shape = id(&row, 1)?;
                    shapes.insert(shape, Shape { samples: 0, data: Vec::new() });
                }
                key => {
                    let s = shapes
                        .get_mut(&shape)
                        .ok_or_else(|| Kind::File.error("a sample comes before its shape"))?;
                    if key == "num_samples" || key == "Num_Uncompressed" {
                        s.samples = id(&row, 1)?;
                    } else {
                        s.data.push(num(&row, 0)?);
                    }
                }
            }
        } else if matches!(section, "[BLOCKS]" | "[RF]" | "[GRADIENTS]" | "[TRAP]" | "[ADC]") {
            tables.entry(section).or_default().insert(id(&row, 0)?, row);
        }
    }

    let mut pulses: BTreeMap<usize, Rf> = BTreeMap::new();
    for (&nr, row) in tables.get("[RF]").into_iter().flatten() {
        // From 1.5 on: centre, two offsets in ppm and the use of the pulse.
        let i = usize::from(v15);
        let event = parsed.rf_numbers.iter().position(|n| *n == nr);
        let center = match event {
            Some(e) if !v15 => parsed.rf[e].center_time() * 1e6,
            _ => num(row, 5)?,
        };
        let tail = if v15 { 9 } else { 6 };
        pulses.insert(
            nr,
            Rf::Imported(ImportedRf {
                amplitude_hz: num(row, 1)?.into(),
                magnitude: id(row, 2)?,
                phase_shape: id(row, 3)?,
                time: num(row, 4)? as i64,
                center_us: center,
                delay_us: num(row, 5 + i)?,
                freq_ppm: if v15 { num(row, 7)? } else { 0.0 },
                phase_ppm: if v15 { num(row, 8)? } else { 0.0 },
                freq_hz: num(row, tail)?.into(),
                phase_rad: num(row, tail + 1)?.into(),
                use_: if v15 { row.get(11).copied().unwrap_or("u").into() } else { "u".into() },
            }),
        );
    }
    let mut gradients: BTreeMap<usize, Gradient> = BTreeMap::new();
    for (&nr, row) in tables.get("[GRADIENTS]").into_iter().flatten() {
        let i = if v15 { 2 } else { 0 };
        let (amplitude, wave, time) = (num(row, 1)?, id(row, 2 + i)?, num(row, 3 + i)? as i64);
        let (first, last) = if v15 {
            (num(row, 2)?, num(row, 3)?)
        } else {
            edges(amplitude, shapes.get(&wave), time)?
        };
        gradients.insert(
            nr,
            Gradient::Imported {
                amplitude_hz_per_m: amplitude.into(),
                first_hz_per_m: first,
                last_hz_per_m: last,
                waveform: wave,
                time,
                delay_us: num(row, 4 + i)?,
            },
        );
    }
    for (&nr, row) in tables.get("[TRAP]").into_iter().flatten() {
        gradients.insert(
            nr,
            Gradient::Trapezoid {
                size: Size::Amplitude((num(row, 1)? * 1e3 / GAMMA_HZ_PER_T).into()),
                rise: num(row, 2)?.into(),
                flat: num(row, 3)?.into(),
                fall: num(row, 4)?.into(),
                delay: num(row, 5)?.into(),
                when: 1.0.into(),
            },
        );
    }
    let mut readouts: BTreeMap<usize, Adc> = BTreeMap::new();
    for (&nr, row) in tables.get("[ADC]").into_iter().flatten() {
        let i = if v15 { 6 } else { 4 };
        readouts.insert(
            nr,
            Adc {
                samples: num(row, 1)?.into(),
                dwell: (num(row, 2)? * 1e-3).into(),
                delay: num(row, 3)?.into(),
                freq: num(row, i)?.into(),
                phase: num(row, i + 1)?.to_degrees().into(),
                when: 1.0.into(),
                imported: Some(ImportedAdc {
                    freq_ppm: if v15 { num(row, 4)? } else { 0.0 },
                    phase_ppm: if v15 { num(row, 5)? } else { 0.0 },
                    phase_shape: if v15 { id(row, 8)? } else { 0 },
                }),
            },
        );
    }

    let mut items = Vec::with_capacity(parsed.blocks.len());
    for (&nr, row) in tables.get("[BLOCKS]").into_iter().flatten() {
        let gradient = |i| Ok::<_, Error>(gradients.get(&id(row, i)?).cloned());
        items.push(Node::Block(Box::new(Block {
            id: nr as u32,
            name: String::new(),
            duration: Some((parsed.blocks[nr - 1].duration * 1e3).into()),
            rf: pulses.get(&id(row, 2)?).cloned(),
            gx: gradient(3)?,
            gy: gradient(4)?,
            gz: gradient(5)?,
            adc: readouts.get(&id(row, 6)?).cloned(),
            ext: id(row, 7)?,
        })));
    }

    let definition = |key: &str| parsed.definition_numbers(key).and_then(|v| v.first().copied());
    let raster = Raster {
        rf: definition("RadiofrequencyRasterTime").unwrap_or(1e-6),
        gradient: definition("GradientRasterTime").unwrap_or(1e-5),
        block: definition("BlockDurationRaster").unwrap_or(1e-5),
        // Files finer than their own ADC raster exist; keep every dwell time as it is.
        adc: 1e-9,
    };
    let fov = parsed.definition_vec3("FOV").ok().flatten().filter(|f| f.iter().all(|v| *v > 0.0));
    if fov.is_none() {
        notes.push("The file gives no field of view. Set it before you run a scan.".into());
    }
    let fov = fov.unwrap_or([0.22, 0.22, 0.005]);
    let samples = parsed.adc.iter().map(|a| a.samples).max().unwrap_or(1);
    let lines = parsed.blocks.iter().filter(|b| b.adc.is_some()).count();
    let matrix = [samples, lines].map(|n| (n.clamp(1, 256) as f64).into());
    notes.push(format!(
        "The matrix of {} × {} comes from the readouts, for the file does not name one.",
        samples.clamp(1, 256),
        lines.clamp(1, 256)
    ));
    if !v15 {
        notes
            .push("Pulseq 1.4 does not say what a pulse is for. Export writes version 1.5.".into());
    }
    let mut definitions = parsed.definitions.clone();
    for key in ["TotalDuration", "FOV"] {
        definitions.remove(key);
    }
    let name = definitions.remove("Name").unwrap_or_default();
    let project = Project {
        format: 1,
        name,
        field_t,
        fov_mm: fov.map(|v| (v * 1e3).into()),
        matrix,
        params: Vec::new(),
        items,
        raster,
        definitions,
        shapes,
        extensions,
    };
    Ok((project, notes))
}

/// Version 1.4 leaves out the values at the edges: extrapolate, as the reader does.
fn edges(amplitude: f64, shape: Option<&Shape>, time: i64) -> Result<(f64, f64), Error> {
    let shape = shape.ok_or_else(|| Kind::File.error("a gradient waveform does not exist"))?;
    let w = super::compile::unpacked(shape).map_err(|m| Kind::File.error(m))?;
    let n = w.len();
    Ok(match n {
        0 => (0.0, 0.0),
        _ if time > 0 => (amplitude * w[0], amplitude * w[n - 1]),
        1 => (amplitude * w[0], amplitude * w[0]),
        _ => (amplitude * (3.0 * w[0] - w[1]) / 2.0, amplitude * (3.0 * w[n - 1] - w[n - 2]) / 2.0),
    })
}
