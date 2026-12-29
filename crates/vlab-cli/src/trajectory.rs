use crate::common::{in_file, json_file, read};
use clap::Args;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    hardware::{concomitant::Concomitant, girf::GradientModel, nonlinear::NonlinearFields},
    tissue,
};

#[derive(Args)]
pub(crate) struct TrajectoryArgs {
    /// JSON with point coordinates, coil sensitivities, fields and excitation.
    pub(crate) file: PathBuf,
    /// A single excitation or a pTx block selected by sequence_ptx, followed by ADC events.
    #[arg(long)]
    pub(crate) sequence: Option<PathBuf>,
    /// Tissue parameters for an eight-channel excitation or a chain of pulses, by default
    /// data/brain_7t.csv.
    #[arg(long)]
    pub(crate) input: Option<PathBuf>,
    /// Encode the receiver samples in single precision on a Mac built with --features metal.
    #[arg(long)]
    pub(crate) metal: bool,
    /// Optional GIRF / eddy-current model JSON applied to the Pulseq gradients (needs --sequence).
    #[arg(long, requires = "sequence")]
    pub(crate) gradient_model: Option<PathBuf>,
    /// Optional nonlinear gradient / higher-order B0 field model JSON.
    #[arg(long)]
    pub(crate) field_model: Option<PathBuf>,
    /// Include concomitant (Maxwell) magnetic fields during excitation and readout (needs --sequence).
    #[arg(long, requires = "sequence")]
    pub(crate) concomitant: bool,
    /// Main magnetic field B0 in tesla (used for ppm offsets and concomitant fields; needs --sequence).
    #[arg(long, default_value_t = 7.0, requires = "sequence")]
    pub(crate) field: f64,
    /// Target NMR nucleus (h1, f19, p31, na23, c13; needs --sequence).
    #[arg(long, default_value = "h1", requires = "sequence")]
    pub(crate) nucleus: String,
    /// Coil symmetry factor alpha in [0, 1] for concomitant fields (0.5 = symmetric coil).
    #[arg(long, default_value_t = 0.5, requires = "concomitant")]
    pub(crate) concomitant_alpha: f64,
}

// Keep large arrays in their original representation until the writer needs them.
#[derive(serde::Serialize)]
pub(crate) struct TrajectoryReport {
    vlab: &'static str,
    input_sha256: String,
    sequence_sha256: Option<String>,
    tissue_sha256: Option<String>,
    encoding: &'static str,
    unit: &'static str,
    times_s: Vec<f64>,
    #[serde(flatten)]
    acquired: vlab::trajectory::Samples,
    safety: &'static str,
}

pub(crate) fn run(a: &TrajectoryArgs) -> Result<TrajectoryReport, Error> {
    let text = read(&a.file)?;
    let mut request: vlab::trajectory::Acquisition = serde_json::from_str(&text)
        .map_err(|e| in_file(&a.file, Kind::File.error(e.to_string())))?;
    let input_sha256 = format!("{:x}", Sha256::digest(&text));
    drop(text);
    if a.input.is_some() && !request.has_chain() && request.ptx.is_none() {
        return Err(Kind::Usage.error(
            "--input has no effect: this file describes neither an eight-channel excitation nor a chain of pulses",
        ));
    }
    let tissue_file = a.input.clone().unwrap_or_else(|| "data/brain_7t.csv".into());
    let girf: Option<GradientModel> = json_file(&a.gradient_model)?;
    let nonlinear: Option<NonlinearFields> = match &a.field_model {
        None => None,
        Some(p) => {
            let nl: NonlinearFields = serde_json::from_str(&read(p)?)
                .map_err(|e| in_file(p, Kind::File.error(e.to_string())))?;
            nl.validate().map_err(|e| in_file(p, e))?;
            Some(nl)
        }
    };
    let conc =
        if a.concomitant { Some(Concomitant::new(a.field, a.concomitant_alpha)?) } else { None };
    let nucleus = vlab::Nucleus::from_name(&a.nucleus)?;
    let mut hash = None;
    if let Some(path) = &a.sequence {
        let contents = read(path)?;
        if request.has_chain() {
            if nucleus != vlab::Nucleus::H1 {
                return Err(Kind::Refused.error("trajectory chain currently supports 1H only"));
            }
            if a.metal {
                return Err(Kind::Refused.error("a chain of pulses runs on the CPU"));
            }
            let csv = read(&tissue_file)?;
            let tissues = tissue::from_reader(&tissue_file, csv.as_bytes())?;
            let (times, acquired) = request
                .run_chain_with_fields(
                    &contents,
                    a.field,
                    &tissues,
                    girf.as_ref(),
                    conc,
                    nonlinear.as_ref(),
                )
                .map_err(|e| in_file(path, e))?;
            return Ok(TrajectoryReport {
                vlab: env!("CARGO_PKG_VERSION"),
                input_sha256,
                sequence_sha256: Some(format!("{:x}", Sha256::digest(&contents))),
                tissue_sha256: Some(format!("{:x}", Sha256::digest(&csv))),
                encoding: "cpu_f64",
                unit: "complex [real, imaginary], ADC sample then receive channel",
                times_s: times,
                acquired,
                safety: "not assessed",
            });
        }
        request
            .use_pulseq_for_nucleus(&contents, a.field, nucleus, girf.as_ref(), conc, nonlinear)
            .map_err(|e| in_file(path, e))?;
        hash = Some(format!("{:x}", Sha256::digest(&contents)));
    } else if nonlinear.is_some() {
        request.set_nonlinear(nonlinear)?;
    }
    let (tissues, tissue_sha256) = if request.ptx.is_some() {
        let csv = read(&tissue_file)?;
        (
            tissue::from_reader(&tissue_file, csv.as_bytes())?,
            Some(format!("{:x}", Sha256::digest(&csv))),
        )
    } else {
        (Default::default(), None)
    };
    let acquired = request.sample(&tissues, a.metal)?;
    Ok(TrajectoryReport {
        vlab: env!("CARGO_PKG_VERSION"),
        input_sha256,
        sequence_sha256: hash,
        tissue_sha256,
        encoding: if a.metal { "metal_f32" } else { "cpu_f64" },
        unit: "complex [real, imaginary], ADC sample then receive channel",
        times_s: request.times_s.expect("sample validated ADC times"),
        acquired,
        safety: "not assessed",
    })
}
