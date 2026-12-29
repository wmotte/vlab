use crate::common::{fields, in_file, read};
use clap::Args;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::PathBuf};
use vlab::{
    cest,
    error::{Error, Kind},
    seq::saturation,
};

#[derive(Args)]
pub(crate) struct CestArgs {
    /// Pulseq `.seq` file, version 1.3 to 1.5. Gradients with a net moment of two cycles or more
    /// over the voxel (`VoxelSize`, or 1 mm) clear everything transverse.
    pub(crate) file: PathBuf,
    /// JSON with water, solutes and a bound pool.
    /// A super-lorentz pool may give `cutoff_hz`, below which the line keeps its value.
    #[arg(long)]
    pub(crate) pools: PathBuf,
    /// Transmit field relative to nominal: one value or start:stop:step.
    #[arg(long, default_value = "1")]
    pub(crate) b1: String,
    /// Off-resonance in Hz: one value or start:stop:step.
    #[arg(long, default_value = "0", allow_hyphen_values = true)]
    pub(crate) b0: String,
    /// Return unconverged spectra instead of refusing with an error (for diagnostics only).
    #[arg(long)]
    pub(crate) allow_uncertain: bool,
    /// Evaluate multi-pool CEST saturation spectra on Apple Silicon Metal GPU (`--features metal`).
    #[arg(long)]
    pub(crate) metal: bool,
}

/// The offsets that the file names in its definitions, if there is one for every readout.
fn offsets(definitions: &BTreeMap<String, String>, n: usize) -> Option<Vec<f64>> {
    let text = definitions.get("offsets_ppm")?;
    let v: Vec<f64> = text.split_whitespace().map(|s| s.parse().ok()).collect::<Option<_>>()?;
    (v.len() == n).then_some(v)
}

pub(crate) fn run(a: &CestArgs) -> Result<Value, Error> {
    let (file, pools) = (&a.file, &a.pools);
    let (text, model_text) = (read(file)?, read(pools)?);
    let model: cest::Model = serde_json::from_str(&model_text)
        .map_err(|e| in_file(pools, Kind::File.error(e.to_string())))?;
    model.validate().map_err(|e| in_file(pools, e))?;
    let sequence = saturation::parse(&text, model.field, model.gamma_hz_per_t)
        .map_err(|e| in_file(file, e))?;
    let prepared = cest::Prepared::new(&sequence, &model)?;
    let pts = fields(&a.b1, &a.b0)?;
    let mut rows = Vec::new();
    let mut count = 0;
    let spectra = if a.metal {
        prepared.at_batch_metal(&pts)?
    } else {
        pts.iter().map(|&(b1, b0)| prepared.at(b1, b0)).collect::<Result<_, _>>()?
    };
    for ((b1, b0), s) in pts.into_iter().zip(spectra) {
        if !s.converged && !a.allow_uncertain {
            let reason = s.warnings.first().cloned().unwrap_or_else(|| {
                format!("CEST difference {:.2e} exceeded tolerance", s.difference)
            });
            return Err(
                Kind::Unsettled.error(format!("{reason} (pass --allow-uncertain to inspect)"))
            );
        }
        count = s.z.len();
        rows.push(json!({
            "b1": b1,
            "b0_hz": b0,
            "z": s.z,
            "transverse": s.xy,
            "difference_between_runs": s.difference,
            "pieces_per_pulse": s.pieces,
            "converged": s.converged,
            "warnings": s.warnings,
        }));
    }
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "file": file,
        "sha256": format!("{:x}", Sha256::digest(&text)),
        "pools_sha256": format!("{:x}", Sha256::digest(&model_text)),
        "unit": "longitudinal water at every readout, relative to equilibrium",
        "signature_matches": sequence.signature,
        "readouts": count,
        "offsets_ppm": offsets(&sequence.definitions, count),
        "definitions": sequence.definitions,
        "spectra": rows,
    }))
}
