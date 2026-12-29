use crate::common::{in_file, read};
use clap::Args;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    compartment,
    error::{Error, Kind},
};

#[derive(Args)]
pub(crate) struct IhmtArgs {
    pub(crate) file: PathBuf,
    /// Read a batch of SPGR experiments and return water xy just before final recovery.
    #[arg(long, conflicts_with = "seq")]
    pub(crate) spgr_echoes: bool,
    /// Give the echo of every experiment after each of these numbers of cycles, for example 0,1,8.
    #[arg(long, value_delimiter = ',', requires = "spgr_echoes")]
    pub(crate) after: Vec<u32>,
    /// Populate the ihMT pulse blocks directly from a Pulseq `.seq` file (using `file` JSON for
    /// the tissue model, `water_t2`, `bound_t2`, `b0_hz`, `spgr`, `gaussian`).
    #[arg(long)]
    pub(crate) seq: Option<PathBuf>,
    /// Field strength in tesla for ppm offsets when reading `--seq` (default 7.0 T).
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
}

pub(crate) fn run(a: &IhmtArgs) -> Result<Value, Error> {
    if a.spgr_echoes {
        let experiments: Vec<compartment::ihmt::Experiment> = serde_json::from_str(&read(&a.file)?)
            .map_err(|e| in_file(&a.file, Kind::File.error(e.to_string())))?;
        if experiments.is_empty() {
            return Err(Kind::Usage.error("expected a batch of SPGR experiments"));
        }
        let echo =
            |states: Vec<[f64; 6]>| [states[states.len() - 2][0], states[states.len() - 2][1]];
        let echoes = |experiment: &compartment::ihmt::Experiment| {
            if !experiment.spgr || experiment.steps.len() < 2 {
                return Err(Kind::Usage.error("expected SPGR with a readout before final recovery"));
            }
            let refused = |e: &str| Kind::Refused.error(e.to_string());
            if a.after.is_empty() {
                return Ok(json!(echo(experiment.run().map_err(refused)?)));
            }
            if experiment.dummy_cycles.is_some() {
                return Err(
                    Kind::Usage.error("give the cycles either with --after or per experiment")
                );
            }
            let mut prepared = experiment.prepare().map_err(refused)?;
            let one = |&n: &u32| prepared.after(Some(n)).map(echo).map_err(refused);
            Ok(json!(a.after.iter().map(one).collect::<Result<Vec<_>, _>>()?))
        };
        // The first experiment that fails is reported, whichever thread is first.
        let echoes: Vec<Result<Value, Error>> = experiments.par_iter().map(echoes).collect();
        let echoes = echoes.into_iter().collect::<Result<Vec<_>, _>>()?;
        return Ok(json!({"vlab": env!("CARGO_PKG_VERSION"), "echoes": echoes}));
    }
    let mut experiment: compartment::ihmt::Experiment = serde_json::from_str(&read(&a.file)?)
        .map_err(|e| in_file(&a.file, Kind::File.error(e.to_string())))?;
    if let Some(seq_path) = &a.seq {
        let seq_text = read(seq_path)?;
        experiment =
            experiment.with_pulseq_steps(&seq_text, a.field).map_err(|e| in_file(seq_path, e))?;
    }
    let states = experiment.run().map_err(|e| Kind::Refused.error(e.to_string()))?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "columns": ["mx", "my", "mz", "bound", "ordered_z", "dipolar"],
        "states": states,
        "approximation": if experiment.resolve_sidebands {
            "fast modulation of bound pools, coherent sampled water RF"
        } else {
            "fast modulation, direct water RF from central band only"
        },
        "spgr": experiment.spgr,
        "lineshape": if experiment.gaussian {
            "Gaussian"
        } else {
            "super-Lorentzian capped below 1 kHz"
        }
    }))
}
