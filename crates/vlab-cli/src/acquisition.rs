use crate::{
    common::{GivenArgs, in_file, json_file, read},
    compartments,
};
use clap::Args;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use vlab::{
    acquisition,
    error::{Error, Kind},
    hardware::nonlinear::NonlinearFields,
};

#[derive(Args)]
pub(crate) struct AcquisitionArgs {
    pub(crate) file: PathBuf,
    /// JSON with the decays of a gradient system. Without it the gradients are ideal.
    #[arg(long)]
    pub(crate) gradients: Option<PathBuf>,
    /// Optional nonlinear gradient / higher-order B0 field model JSON (with --at).
    #[arg(long, requires = "at")]
    pub(crate) field_model: Option<PathBuf>,
    /// Voxel position `x,y,z` in mm for nonlinear displacement and effective b-matrix diagnostics.
    #[arg(long, allow_hyphen_values = true, requires = "field_model")]
    pub(crate) at: Option<String>,
    /// Field strength in tesla, for frequency offsets given in ppm.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    #[command(flatten)]
    pub(crate) given: GivenArgs,
}

pub(crate) fn run(a: &AcquisitionArgs) -> Result<Value, Error> {
    let text = read(&a.file)?;
    let sequence = a.given.sequence(&a.file, &text, a.field)?;
    let system: Option<acquisition::System> = json_file(&a.gradients)?;
    let nonlinear: Option<NonlinearFields> = match &a.field_model {
        None => None,
        Some(p) => {
            let nl: NonlinearFields = serde_json::from_str(&read(p)?)
                .map_err(|e| in_file(p, Kind::File.error(e.to_string())))?;
            nl.validate().map_err(|e| in_file(p, e))?;
            Some(nl)
        }
    };
    let found =
        acquisition::acquisition(&sequence, system.as_ref()).map_err(|e| in_file(&a.file, e))?;
    let mut value = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "file": a.file,
        "sha256": format!("{:x}", Sha256::digest(&text)),
        "gradient_system": system.map(|s| json!({"name": s.name, "source": s.source})),
    });
    let Value::Object(more) = serde_json::to_value(&found).expect("plain numbers") else {
        unreachable!("a struct is an object")
    };
    let transmit = if sequence.parallel_transmit {
        acquisition::transmit(&text, a.field).map_err(|e| in_file(&a.file, e))?
    } else {
        acquisition::Transmit::Single
    };
    let Value::Object(drive) = serde_json::to_value(&transmit).expect("plain numbers") else {
        unreachable!("a tagged enum is an object")
    };
    let object = value.as_object_mut().expect("an object");
    object.extend(more);
    object.extend(drive);
    if transmit == acquisition::Transmit::Varies
        && let Some(ps) =
            acquisition::pulse_shims(&text, a.field).map_err(|e| in_file(&a.file, e))?
    {
        object.insert("shims".into(), json!(ps.shims));
        object.insert("pulse_shim_index".into(), json!(ps.pulse_shim_index));
    }
    if let (Some(nl), Some(at_str)) = (&nonlinear, a.at.as_deref()) {
        let r_mm = compartments::triple(at_str)?;
        let r_m = r_mm.map(|v| v * 1e-3);
        let disp_mm = nl.displacement(r_m).map(|v| v * 1e3);
        let jacobian = nl.jacobian(r_m);
        let b_eff: Vec<Option<[f64; 6]>> = found
            .lines
            .iter()
            .map(|l| l.history.as_ref().map(|h| nl.effective_b_matrix(h.b_s_per_m2, r_m)))
            .collect();
        object.insert(
            "nonlinear".into(),
            json!({
                "name": nl.name,
                "source": nl.source,
                "at_mm": r_mm,
                "displacement_mm": disp_mm,
                "jacobian": jacobian,
                "static_b0_hz": nl.static_b0(r_m),
                "b_eff_s_per_m2": b_eff,
            }),
        );
    }
    if let Some(given) = a.given.report() {
        object.insert("given".into(), given);
    }
    let mut seq_notes: Vec<String> = Vec::new();
    let unapplied_sd = sequence.soft_delay_hints();
    if !unapplied_sd.is_empty() {
        seq_notes.push(format!(
            "sequence contains Pulseq SOFT_DELAY extensions ({}) evaluated at nominal block durations; pass --soft-delay HINT=MS to override",
            unapplied_sd.join(", ")
        ));
    }
    if sequence.has_triggers() {
        seq_notes.push(
            "sequence contains Pulseq TRIGGERS extensions that are not gated in vlab acquisition"
                .into(),
        );
    }
    if !seq_notes.is_empty() {
        object.insert("sequence_notes".into(), json!(seq_notes));
    }
    Ok(value)
}
