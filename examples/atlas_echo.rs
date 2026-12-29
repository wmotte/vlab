//! Evaluate both echoes of an atlas pair at multiple fields, sharing the Pulseq program.
use rayon::prelude::*;
use serde::Deserialize;
use std::{error::Error, fs, io, path::PathBuf};
use vlab::{
    compartment::{self, Experiment, Lineshape, PresetOptions},
    seq,
};

#[derive(Deserialize)]
struct Batch {
    sequence: PathBuf,
    table: PathBuf,
    groups: Vec<Group>,
}

// Decimal strings use the same float parser as the single-field command.
#[derive(Deserialize)]
struct Group {
    line: Lineshape,
    b1: String,
    rate: String,
    offsets: Vec<String>,
}

type Pair = [[(f64, f64); 2]; 2];

fn main() -> Result<(), Box<dyn Error>> {
    let batch: Batch = serde_json::from_reader(io::stdin())?;
    let sequence = seq::parse(&fs::read_to_string(batch.sequence)?, 7.0)?;
    let experiment = Experiment::new(&sequence)?;
    let table = compartment::load_preset_rows(&batch.table)?;
    let calculate = |group: &Group| -> Result<Vec<Pair>, String> {
        let parse = |s: &str| s.parse::<f64>().map_err(|e| e.to_string());
        let rate = parse(&group.rate)?;
        let b1 = parse(&group.b1)?;
        if !rate.is_finite() || rate <= 0. || !b1.is_finite() || b1 <= 0. {
            return Err("invalid scale".into());
        }
        let mut pairs = vec![[[(0., 0.); 2]; 2]; group.offsets.len()];
        for (i, factor) in [1.0, 1.1].into_iter().enumerate() {
            let options = PresetOptions {
                target_scale: factor * rate,
                lineshape: group.line,
                ..PresetOptions::default()
            };
            let model = compartment::preset_from_rows(&table, "myelin_mt", options)?;
            let prepared = experiment.prepare(&model, b1).map_err(|e| e.to_string())?;
            for (pair, hz) in pairs.iter_mut().zip(&group.offsets) {
                let out = prepared.at(parse(hz)?, None, true).map_err(|e| e.to_string())?;
                if !out.warnings.is_empty() {
                    return Err(out.warnings.join(", "));
                }
                if out.total.len() != 2
                    || !out.total.iter().all(|(x, y)| x.is_finite() && y.is_finite())
                {
                    return Err("expected two finite echoes".into());
                }
                pair[i].copy_from_slice(&out.total);
            }
        }
        Ok(pairs)
    };
    let results = batch.groups.par_iter().map(calculate).collect::<Result<Vec<_>, _>>()?;
    serde_json::to_writer(io::stdout(), &results)?;
    Ok(())
}
