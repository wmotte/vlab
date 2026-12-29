use crate::common::json_file;
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    hardware::coil::{
        BiotSavartOptions, CoilElement, LoopArraySpec, build_loop_array, evaluate_array,
    },
};

#[derive(Args)]
pub(crate) struct CoilArgs {
    /// JSON file describing `elements` (or `loop_array`), `points_m`, and optional `options`.
    pub(crate) spec: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CoilSpecFile {
    #[serde(default)]
    elements: Vec<CoilElement>,
    #[serde(default)]
    loop_array: Option<LoopArraySpec>,
    points_m: Vec<[f64; 3]>,
    #[serde(default)]
    options: BiotSavartOptions,
}

pub(crate) fn run(a: &CoilArgs) -> Result<Value, Error> {
    let spec: CoilSpecFile = json_file(&Some(a.spec.clone()))?
        .ok_or_else(|| Kind::Usage.error("missing Biot-Savart coil specification file"))?;
    let mut elements = spec.elements;
    if let Some(arr) = spec.loop_array {
        elements.extend(build_loop_array(arr)?);
    }
    if elements.is_empty() {
        return Err(Kind::Usage.error("specify at least one coil element or `loop_array`"));
    }
    let channels = evaluate_array(&elements, &spec.points_m, spec.options)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "biot-savart",
        "channels": channels.len(),
        "points": spec.points_m.len(),
        "fields": channels,
    }))
}
