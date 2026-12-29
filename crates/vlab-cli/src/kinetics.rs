//! CLI subcommand `vlab kinetics` for DCE-MRI Tofts, DSC-MRI bolus perfusion, and hyperpolarized
//! 13C metabolic exchange kinetics.

use clap::{Args, ValueEnum};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    compartment::kinetics::{
        HyperpolC13Spec, ToftsParams, analyze_dsc_bolus, dce_spgr_signal, fit_extended_tofts,
        gamma_variate_bolus, parker_aif_mm, simulate_dsc_signal, simulate_extended_tofts,
        simulate_hyperpol_c13,
    },
    error::{Error, Kind},
};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum KineticsMode {
    Dce,
    DceFit,
    Dsc,
    HyperpolC13,
}

#[derive(Args)]
pub(crate) struct KineticsArgs {
    /// Mode: `dce` (Tofts/Extended Tofts), `dce-fit`, `dsc` (bolus perfusion), or `hyperpol-c13`.
    #[arg(long, value_enum)]
    pub(crate) mode: KineticsMode,
    /// JSON input specification file.
    pub(crate) spec: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DceSpec {
    times_s: Vec<f64>,
    #[serde(default)]
    cp_mm: Option<Vec<f64>>,
    params: ToftsParams,
    #[serde(default)]
    spgr: Option<DceSpgrSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DceSpgrSpec {
    t1_0_s: f64,
    r1_per_mm_s: f64,
    tr_s: f64,
    flip_deg: f64,
    #[serde(default = "default_s0")]
    s0: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DceFitSpec {
    times_s: Vec<f64>,
    #[serde(default)]
    cp_mm: Option<Vec<f64>>,
    ct_mm: Vec<f64>,
    #[serde(default = "default_true")]
    allow_vp: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DscSpec {
    times_s: Vec<f64>,
    #[serde(default)]
    aif_mm: Option<Vec<f64>>,
    #[serde(default)]
    signal: Option<Vec<f64>>,
    #[serde(default = "default_te")]
    te_s: f64,
    #[serde(default = "default_r2s")]
    r2star_per_mm_s: f64,
    #[serde(default = "default_reg")]
    reg_frac: f64,
}

fn default_s0() -> f64 {
    100.0
}
fn default_true() -> bool {
    true
}
fn default_te() -> f64 {
    0.030
}
fn default_r2s() -> f64 {
    80.0
}
fn default_reg() -> f64 {
    1e-3
}

pub(crate) fn run(a: &KineticsArgs) -> Result<Value, Error> {
    let text = std::fs::read_to_string(&a.spec)
        .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", a.spec.display())))?;
    match a.mode {
        KineticsMode::Dce => {
            let s: DceSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid DCE JSON: {e}")))?;
            let cp = s
                .cp_mm
                .unwrap_or_else(|| s.times_s.iter().map(|&t| parker_aif_mm(t / 60.0)).collect());
            let ct = simulate_extended_tofts(&s.times_s, &cp, s.params)?;
            let signal = match s.spgr {
                Some(sp) => Some(dce_spgr_signal(
                    &ct,
                    sp.t1_0_s,
                    sp.r1_per_mm_s,
                    sp.tr_s,
                    sp.flip_deg,
                    sp.s0,
                )?),
                None => None,
            };
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "dce-tofts",
                "times_s": s.times_s,
                "cp_mm": cp,
                "ct_mm": ct,
                "signal": signal,
            }))
        }
        KineticsMode::DceFit => {
            let s: DceFitSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid DCE fit JSON: {e}")))?;
            let cp = s
                .cp_mm
                .unwrap_or_else(|| s.times_s.iter().map(|&t| parker_aif_mm(t / 60.0)).collect());
            let (params, rms) = fit_extended_tofts(&s.times_s, &cp, &s.ct_mm, s.allow_vp)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "dce-tofts-fit",
                "params": params,
                "rms_residual_mm": rms,
            }))
        }
        KineticsMode::Dsc => {
            let s: DscSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid DSC JSON: {e}")))?;
            let aif =
                s.aif_mm.unwrap_or_else(|| gamma_variate_bolus(&s.times_s, 10.0, 3.0, 1.5, 4.0));
            let sig = s
                .signal
                .unwrap_or_else(|| simulate_dsc_signal(&aif, s.te_s, s.r2star_per_mm_s, 1000.0));
            let res =
                analyze_dsc_bolus(&s.times_s, &aif, &sig, s.te_s, s.r2star_per_mm_s, s.reg_frac)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "dsc-bolus",
                "result": res,
            }))
        }
        KineticsMode::HyperpolC13 => {
            let s: HyperpolC13Spec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid 13C JSON: {e}")))?;
            let res = simulate_hyperpol_c13(&s)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "hyperpol-c13",
                "result": res,
            }))
        }
    }
}
