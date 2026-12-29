//! CLI subcommand `vlab qsm` for multi-echo R2*/B0 fitting, homodyne SWI, and 3D QSM dipole
//! inversion (TKD & regularized CG).

use clap::{Args, ValueEnum};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    Nucleus,
    error::{Error, Kind},
    image::qsm::{
        QsmCgConfig, compute_swi, fit_multi_echo_r2star_b0, invert_qsm_cg, invert_qsm_tkd,
    },
};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum QsmMode {
    Fit,
    Tkd,
    Cg,
    Swi,
}

#[derive(Args)]
pub(crate) struct QsmArgs {
    /// Mode: `fit` (multi-echo R2*/B0), `tkd` (3D TKD QSM), `cg` (3D regularized CG QSM), `swi`.
    #[arg(long, value_enum)]
    pub(crate) mode: QsmMode,
    /// JSON input specification file.
    pub(crate) spec: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FitSpec {
    echoes: Vec<Vec<[f64; 2]>>,
    te_s: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QsmInvSpec {
    b0_hz: Vec<f64>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
    dims: [usize; 3],
    fov_m: [f64; 3],
    #[serde(default = "default_field")]
    field_t: f64,
    #[serde(default = "default_b0_dir")]
    b0_dir: [f64; 3],
    /// For `tkd` alone, by default 0.15.
    threshold: Option<f64>,
    /// For `cg` alone, by default 1e-3.
    lambda: Option<f64>,
    /// For `cg` alone, by default 40.
    max_iter: Option<usize>,
}

/// Refuses the fields that the chosen inversion would leave unused.
fn unused(mode: &str, fields: &[(&str, bool)]) -> Result<(), Error> {
    match fields.iter().find(|(_, given)| *given) {
        Some((name, _)) => {
            Err(Kind::Usage.error(format!("'{name}' has no effect with --mode {mode}")))
        }
        None => Ok(()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SwiSpec {
    complex_img: Vec<[f64; 2]>,
    dims: [usize; 3],
    #[serde(default = "default_sigma")]
    sigma_k_frac: f64,
    #[serde(default = "default_power")]
    mask_power: u32,
}

fn default_field() -> f64 {
    7.0
}
fn default_b0_dir() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_sigma() -> f64 {
    0.25
}
fn default_power() -> u32 {
    4
}

pub(crate) fn run(a: &QsmArgs) -> Result<Value, Error> {
    let text = std::fs::read_to_string(&a.spec)
        .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", a.spec.display())))?;
    match a.mode {
        QsmMode::Fit => {
            let s: FitSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid multi-echo fit JSON: {e}")))?;
            let res = fit_multi_echo_r2star_b0(&s.echoes, &s.te_s)?;
            Ok(
                json!({"vlab": env!("CARGO_PKG_VERSION"), "solver": "multi-echo-fit", "result": res}),
            )
        }
        QsmMode::Tkd => {
            let s: QsmInvSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid QSM TKD JSON: {e}")))?;
            unused(
                "tkd",
                &[
                    ("weights", s.weights.is_some()),
                    ("lambda", s.lambda.is_some()),
                    ("max_iter", s.max_iter.is_some()),
                ],
            )?;
            let chi = invert_qsm_tkd(
                &s.b0_hz,
                s.dims,
                s.fov_m,
                s.field_t,
                s.b0_dir,
                s.threshold.unwrap_or(0.15),
                Nucleus::H1,
            )?;
            Ok(json!({"vlab": env!("CARGO_PKG_VERSION"), "solver": "qsm-tkd", "chi_ppm": chi}))
        }
        QsmMode::Cg => {
            let s: QsmInvSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid QSM CG JSON: {e}")))?;
            unused("cg", &[("threshold", s.threshold.is_some())])?;
            let chi = invert_qsm_cg(
                &s.b0_hz,
                s.weights.as_deref(),
                QsmCgConfig {
                    dims: s.dims,
                    fov_m: s.fov_m,
                    field_t: s.field_t,
                    b0_dir: s.b0_dir,
                    lambda: s.lambda.unwrap_or(1e-3),
                    max_iter: s.max_iter.unwrap_or(40),
                    nucleus: Nucleus::H1,
                },
            )?;
            Ok(json!({"vlab": env!("CARGO_PKG_VERSION"), "solver": "qsm-cg", "chi_ppm": chi}))
        }
        QsmMode::Swi => {
            let s: SwiSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid SWI JSON: {e}")))?;
            let res = compute_swi(&s.complex_img, s.dims, s.sigma_k_frac, s.mask_power)?;
            Ok(json!({"vlab": env!("CARGO_PKG_VERSION"), "solver": "swi", "result": res}))
        }
    }
}
