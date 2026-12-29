use clap::{Args, ValueEnum};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    hardware::{
        em_advanced::{
            LumpedElement, NonUniformEmGrid, compute_s_parameters, simulate_em_fdtd_nonuniform,
        },
        em_fdtd::{
            CurrentSource, EmGrid, FdtdConfig, Sar10gConfig, compress_em_10g_to_vops_with_stats,
            simulate_em_fdtd,
        },
        thermal::{
            MultiScanSegment, ThermalGrid, ThermalOptions, simulate_multi_scan_thermal_with_options,
        },
    },
};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum EmThermalMode {
    /// 3D heterogeneous Maxwell FDTD solver (B1+, B1-, E-field, point & 10g local SAR).
    Fdtd,
    /// Non-uniform (graded) 3D FDTD + lumped-element circuit co-simulation (R, L, C, VoltagePort).
    FdtdNonuniform,
    /// Multi-port RF coil S-parameter extraction (S11, S12) on a graded 3D FDTD grid.
    SParams,
    /// Multi-channel 3D FDTD -> IEEE 62704-1 10g-averaged Q-matrix VOP compression.
    Fdtd10gVops,
    /// 3D Pennes bio-heat thermal solver across consecutive MRI scans (Explicit or Implicit ADI).
    Thermal,
}

#[derive(Args)]
pub(crate) struct EmThermalArgs {
    /// Solver mode (`fdtd`, `fdtd-nonuniform`, `s-params`, `fdtd-10g-vops`, or `thermal`).
    #[arg(long, value_enum)]
    pub(crate) mode: EmThermalMode,
    /// JSON specification file describing the grid and sources/segments.
    pub(crate) spec: PathBuf,
    /// Use Apple Silicon Metal GPU acceleration for 3D uniform FDTD (`--features metal`).
    #[arg(long)]
    pub(crate) metal: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FdtdSpec {
    grid: EmGrid,
    sources: Vec<CurrentSource>,
    #[serde(default)]
    config: FdtdConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NonUniformFdtdSpec {
    grid: NonUniformEmGrid,
    #[serde(default)]
    sources: Vec<CurrentSource>,
    #[serde(default)]
    lumped: Vec<LumpedElement>,
    #[serde(default)]
    config: FdtdConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SParamSpec {
    grid: NonUniformEmGrid,
    #[serde(default)]
    passive_elements: Vec<LumpedElement>,
    ports: Vec<([usize; 3], usize)>,
    #[serde(default = "default_z0")]
    z0_ohm: f64,
    #[serde(default)]
    config: FdtdConfig,
}

fn default_z0() -> f64 {
    50.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fdtd10gVopSpec {
    grid: EmGrid,
    channel_sources: Vec<Vec<CurrentSource>>,
    #[serde(default = "default_field_t")]
    field_t: f64,
    #[serde(default = "default_overest")]
    overestimation_frac: f64,
    #[serde(default = "default_sf")]
    safety_factor: f64,
    #[serde(default)]
    sar_10g: Sar10gConfig,
    #[serde(default)]
    config: FdtdConfig,
}

fn default_field_t() -> f64 {
    7.0
}
fn default_overest() -> f64 {
    0.05
}
fn default_sf() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ThermalSpec {
    grid: ThermalGrid,
    segments: Vec<MultiScanSegment>,
    #[serde(default)]
    initial_temp_c: Option<Vec<f64>>,
    #[serde(default)]
    max_dt_s: Option<f64>,
    #[serde(default)]
    options: ThermalOptions,
}

pub(crate) fn run(a: &EmThermalArgs) -> Result<Value, Error> {
    let text = std::fs::read_to_string(&a.spec)
        .map_err(|e| Kind::File.error(format!("cannot read {}: {e}", a.spec.display())))?;
    match a.mode {
        EmThermalMode::Fdtd => {
            let mut spec: FdtdSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid FDTD JSON: {e}")))?;
            if a.metal {
                spec.config.use_metal = true;
            }
            let res = simulate_em_fdtd(&spec.grid, &spec.sources, spec.config)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "em-fdtd",
                "dims": res.dims,
                "dx_m": res.dx_m,
                "dt_s": res.dt_s,
                "steps_run": res.steps_run,
                "whole_body_sar_w_kg": res.whole_body_sar_w_kg,
                "peak_sar_10g_w_kg": res.peak_sar_10g_w_kg,
                "result": res,
            }))
        }
        EmThermalMode::FdtdNonuniform => {
            if a.metal {
                return Err(Kind::Refused
                    .error("Metal 3D FDTD covers uniform grids (`--mode fdtd` / `fdtd-10g-vops`); omit --metal"));
            }
            let spec: NonUniformFdtdSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid non-uniform FDTD JSON: {e}")))?;
            let res =
                simulate_em_fdtd_nonuniform(&spec.grid, &spec.sources, &spec.lumped, spec.config)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "em-fdtd-nonuniform",
                "result": res,
            }))
        }
        EmThermalMode::SParams => {
            if a.metal {
                return Err(Kind::Refused
                    .error("Metal 3D FDTD covers uniform grids (`--mode fdtd` / `fdtd-10g-vops`); omit --metal"));
            }
            let spec: SParamSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid S-parameter JSON: {e}")))?;
            let res = compute_s_parameters(
                &spec.grid,
                &spec.passive_elements,
                &spec.ports,
                spec.z0_ohm,
                spec.config,
            )?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "em-s-params",
                "result": res,
            }))
        }
        EmThermalMode::Fdtd10gVops => {
            let mut spec: Fdtd10gVopSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid FDTD 10g VOP JSON: {e}")))?;
            if a.metal {
                spec.config.use_metal = true;
            }
            let mut ch_res = Vec::with_capacity(spec.channel_sources.len());
            for srcs in &spec.channel_sources {
                ch_res.push(simulate_em_fdtd(&spec.grid, srcs, spec.config)?);
            }
            let (vops, stats) = compress_em_10g_to_vops_with_stats(
                &spec.grid,
                &ch_res,
                spec.field_t,
                spec.overestimation_frac,
                spec.safety_factor,
                spec.sar_10g,
            )?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "em-fdtd-10g-vops",
                "stats": stats,
                "vop_model": vops,
            }))
        }
        EmThermalMode::Thermal => {
            if a.metal {
                return Err(Kind::Refused
                    .error("Metal 3D FDTD covers uniform grids (`--mode fdtd` / `fdtd-10g-vops`); omit --metal"));
            }
            let spec: ThermalSpec = serde_json::from_str(&text)
                .map_err(|e| Kind::File.error(format!("invalid thermal JSON: {e}")))?;
            let res = simulate_multi_scan_thermal_with_options(
                &spec.grid,
                &spec.segments,
                spec.initial_temp_c.as_deref(),
                spec.max_dt_s,
                spec.options,
            )?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "pennes-thermal",
                "result": res,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A misspelt option used to be dropped without a word, and the run went on with the default.
    #[test]
    fn unknown_fields_in_a_specification_are_refused() {
        let spec = |grid: &str, rest: &str| {
            format!(
                r#"{{"grid": {{"dims": [1, 1, 1], "dx_m": 0.01, "eps_r": [1], "sigma_s_m": [0],
                    "rho_kg_m3": [0]{grid}}}, "sources": []{rest}}}"#
            )
        };
        assert!(serde_json::from_str::<FdtdSpec>(&spec("", "")).is_ok());
        for (grid, rest) in [("", r#", "confg": {}"#), (r#", "sigma": [1]"#, "")] {
            let e = serde_json::from_str::<FdtdSpec>(&spec(grid, rest)).err().expect("refusal");
            assert!(e.to_string().contains("unknown field"), "{e}");
        }
    }
}
