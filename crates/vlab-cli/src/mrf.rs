//! CLI subcommand `vlab mrf` for MR Fingerprinting SVD dictionary simulation, matching, and
//! low-rank temporal subspace reconstruction.

use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    image::mrf::{
        MrfAtomParams, MrfSchedule, compute_svd_basis, match_mrf_dictionary, project_to_subspace,
        reconstruct_mrf_subspace, simulate_mrf_dictionary,
    },
};

#[derive(Args)]
pub(crate) struct MrfArgs {
    /// JSON specification describing the MRF schedule, dictionary grid, and optional voxel signals
    /// or multi-TR k-space frames.
    pub(crate) spec: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MrfSpec {
    schedule: MrfSchedule,
    grid: Vec<MrfAtomParams>,
    #[serde(default)]
    svd_rank: Option<usize>,
    #[serde(default)]
    voxels: Option<Vec<Vec<[f64; 2]>>>,
    #[serde(default)]
    kspace_recon: Option<MrfSubspaceReconSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MrfSubspaceReconSpec {
    dims: [usize; 3],
    fov_m: [f64; 3],
    k_per_m_frames: Vec<Vec<[f64; 3]>>,
    kspace_frames: Vec<Vec<[f64; 2]>>,
    #[serde(default = "default_lambda")]
    lambda: f64,
    #[serde(default = "default_iter")]
    max_iter: usize,
}

fn default_lambda() -> f64 {
    1e-4
}
fn default_iter() -> usize {
    20
}

pub(crate) fn run(a: &MrfArgs) -> Result<Value, Error> {
    let text = std::fs::read_to_string(&a.spec)
        .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", a.spec.display())))?;
    let spec: MrfSpec = serde_json::from_str(&text)
        .map_err(|e| Kind::File.error(format!("invalid MRF JSON: {e}")))?;
    if spec.voxels.is_some() && spec.kspace_recon.is_some() {
        return Err(Kind::Usage.error("MRF spec: give either voxels or kspace_recon, not both"));
    }
    let dict = simulate_mrf_dictionary(&spec.schedule, &spec.grid)?;
    let subspace = match spec.svd_rank {
        Some(r) => Some(compute_svd_basis(&dict, r)?),
        None if spec.kspace_recon.is_some() => Some(compute_svd_basis(&dict, 5.min(dict.n_tr))?),
        None => None,
    };
    let mut out = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "mrf",
        "n_atoms": dict.atoms.len(),
        "n_tr": dict.n_tr,
    });
    if let Some(sub) = &subspace {
        out["svd"] = json!({
            "rank": sub.rank,
            "singular_values": sub.singular_values,
            "energy_captured": sub.energy_captured,
        });
    }
    if let Some(rec) = &spec.kspace_recon {
        let sub = subspace.as_ref().expect("subspace built for kspace_recon");
        let coeffs = reconstruct_mrf_subspace(
            rec.dims,
            rec.fov_m,
            sub,
            &rec.k_per_m_frames,
            &rec.kspace_frames,
            rec.lambda,
            rec.max_iter,
        )?;
        let matched = match_mrf_dictionary(&dict, &coeffs, Some(sub))?;
        out["subspace_match"] = json!(matched);
    } else if let Some(vox) = &spec.voxels {
        let matched = if let Some(sub) = &subspace {
            let proj: Vec<Vec<[f64; 2]>> =
                vox.iter()
                    .map(|v| {
                        if v.len() == sub.n_tr {
                            project_to_subspace(sub, v)
                        } else {
                            Ok(v.clone())
                        }
                    })
                    .collect::<Result<_, _>>()?;
            match_mrf_dictionary(&dict, &proj, Some(sub))?
        } else {
            match_mrf_dictionary(&dict, vox, None)?
        };
        out["match"] = json!(matched);
    } else {
        out["dictionary"] = json!(dict);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misspelled_and_conflicting_keys_are_refused() {
        let base = json!({
            "schedule": {"flips_deg": [20.0, 40.0], "trs_s": [0.01, 0.01], "te_s": 0.002},
            "grid": [{"t1_s": 1.0, "t2_s": 0.08}],
        });
        let path = std::env::temp_dir().join(format!("vlab_mrf_keys_{}.json", std::process::id()));
        let go = |spec: &Value| {
            std::fs::write(&path, spec.to_string()).unwrap();
            run(&MrfArgs { spec: path.clone() })
        };
        assert!(go(&base).is_ok());
        for at in ["", "/schedule", "/grid/0"] {
            let mut bad = base.clone();
            bad.pointer_mut(at).unwrap()["b1_scale"] = json!(0.8);
            let e = go(&bad).unwrap_err().to_string();
            assert!(e.contains("b1_scale"), "{at}: {e}");
        }
        let mut both = base.clone();
        both["voxels"] = json!([[[1.0, 0.0], [0.5, 0.0]]]);
        assert!(go(&both).is_ok());
        both["kspace_recon"] = json!({"dims": [1, 1, 1], "fov_m": [0.1, 0.1, 0.1],
            "k_per_m_frames": [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]],
            "kspace_frames": [[[1.0, 0.0]], [[1.0, 0.0]]]});
        assert!(go(&both).unwrap_err().to_string().contains("not both"));
        std::fs::remove_file(&path).unwrap();
    }
}
