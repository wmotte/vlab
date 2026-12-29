//! Batch x, y and z responses for the experimental atlas, without one process per pulse.
use rayon::prelude::*;
use serde::Deserialize;
use std::{error::Error, io, path::Path};
use vlab::{
    mt::{REST, State, TwoPool},
    pulse, tissue,
};

#[derive(Deserialize)]
struct Batch {
    #[serde(default)]
    both: bool,
    #[serde(default)]
    separate: bool,
    fields: Vec<(f64, f64)>,
    pulses: Vec<serde_json::Value>,
}

// Water starts along x, y, z, then at zero to separate the affine recovery term.
// Bound protons start at equilibrium in all four calculations.
fn starts() -> [State; 4] {
    std::array::from_fn(|axis| {
        let mut start = REST;
        start.water = [0.; 3];
        if axis < 3 {
            start.water[axis] = 1.;
        }
        start
    })
}

fn responses(states: [State; 4]) -> [f64; 16] {
    let mut row = [0.; 16];
    for (end, chunk) in states.iter().zip(row.chunks_mut(4)) {
        chunk[..3].copy_from_slice(&end.water);
        chunk[3] = end.bound[2];
    }
    row
}

fn profiles(
    pools: TwoPool,
    rf: &pulse::Rf,
    fields: &[(f64, f64)],
    separate: bool,
) -> [Vec<[f64; 16]>; 2] {
    let alt = TwoPool { t2_bound: 12e-6, ..pools };
    let mut l = Vec::with_capacity(fields.len());
    let mut sl = Vec::with_capacity(fields.len());
    let pulse = alt.super_lorentz(rf);
    for block in fields.chunk_by(|a, b| a.1 == b.1) {
        let offset = -block[0].1;
        if separate {
            let prepared = alt.prepare_super_lorentz(rf, offset);
            for &(scale, _) in block {
                l.push(responses(starts().map(|s| pools.pulse_along(s, rf, scale, |_| offset))));
                sl.push(responses(starts().map(|s| prepared(s, scale))));
            }
        } else {
            let prepared = pulse.at(offset);
            for &(scale, _) in block {
                l.push(responses(pools.pulse_states(starts(), rf, scale, offset)));
                sl.push(responses(prepared(starts(), scale)));
            }
        }
    }
    [l, sl]
}

fn main() -> Result<(), Box<dyn Error>> {
    let batch: Batch = serde_json::from_reader(io::stdin())?;
    let pools = tissue::load(Path::new("data/brain_7t.csv"))?["WM"].pools;
    let pulses = batch
        .pulses
        .iter()
        .map(|p| pulse::parse_json(&p.to_string()).map(|r| r.rf))
        .collect::<Result<Vec<_>, _>>()?;
    if batch.both {
        let rows: Vec<_> = pulses
            .par_iter()
            .map(|rf| profiles(pools, rf, &batch.fields, batch.separate))
            .collect();
        serde_json::to_writer(io::stdout(), &rows)?;
        return Ok(());
    }
    let table: Vec<Vec<_>> = pulses
        .par_iter()
        .map(|rf| {
            batch
                .fields
                .iter()
                .map(|&(scale, hz)| {
                    let states: [State; 3] = std::array::from_fn(|i| starts()[i]);
                    let ends = pools.pulse_states(states, rf, scale, -hz);
                    let mut row = [0.0; 12];
                    for (end, chunk) in ends.iter().zip(row.chunks_mut(4)) {
                        chunk[..3].copy_from_slice(&end.water);
                        chunk[3] = end.bound[2];
                    }
                    row
                })
                .collect()
        })
        .collect();
    serde_json::to_writer(io::stdout(), &table)?;
    Ok(())
}
