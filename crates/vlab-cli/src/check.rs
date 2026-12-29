use crate::{
    common::{in_file, json_file, parse_soft_delay, read},
    components, readouts,
};
use clap::Args;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    hardware::{
        concomitant::Concomitant,
        girf::{GradAmpReport, GradAmpSpec, GradientModel, check_gradient_amplifier},
        nonlinear::NonlinearFields,
        pns::{
            PnsKind, PnsModel, PnsReport, estimate_pennes_temp_rise_c, evaluate_cardiac_stimulation,
        },
        vop::VopModel,
    },
    safety::{
        self,
        acoustic::{AcousticThermalModel, screen_acoustic_thermal},
    },
    seq,
};

#[derive(Args)]
pub(crate) struct CheckArgs {
    /// One cycle of the sequence; the check repeats it without end.
    pub(crate) file: PathBuf,
    /// JSON file with the transmit coil. Without it the outcome is 'not assessed' at best.
    #[arg(long)]
    pub(crate) coil: Option<PathBuf>,
    /// Field strength in tesla, for frequency offsets given in ppm.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Estimate gradient acoustic noise (SPL dBA, IEC 61672-1) and coil Joule heating.
    #[arg(long)]
    pub(crate) acoustic: bool,
    /// Target NMR nucleus (h1, f19, p31, na23, c13). Converts Pulseq Hz / Hz/m to physical T / T/m.
    #[arg(long, default_value = "h1")]
    pub(crate) nucleus: String,
    /// JSON file with the gradient system: hardware limits, thermal/acoustic limits and optional
    /// built-in nerve stimulation per axis. Can be combined with --pns (e.g. SAFE).
    #[arg(long, conflicts_with = "joint_gradients")]
    pub(crate) gradients: Option<PathBuf>,
    /// JSON file with matrices of the SAR over 10 g per transmit channel. Also reads files with
    /// eight RF channels. Without it local SAR is not assessed, and the output says so.
    #[arg(long, conflicts_with_all = ["joint_gradients", "vops"])]
    pub(crate) fields: Option<PathBuf>,
    /// Also impose the per-axis limits on the vector norms for virtual E2 designs.
    #[arg(long)]
    pub(crate) joint_gradients: bool,
    /// Also return the Cartesian readout layout for the contrast workbench, if simple.
    #[arg(long, hide = true)]
    pub(crate) readout_layout: bool,
    /// Also return physical RF and gradient waveform identifiers for catalogue comparisons.
    #[arg(long)]
    pub(crate) components: bool,
    /// Optional peripheral nerve stimulation (PNS) model JSON (IEC hyperbolic or SAFE).
    #[arg(long)]
    pub(crate) pns: Option<PathBuf>,
    /// Optional multi-channel VOP SAR model JSON for pTx head and 10g local SAR screening.
    #[arg(long)]
    pub(crate) vops: Option<PathBuf>,
    /// Override V/Hz transmit drive scale for --vops.
    #[arg(long, requires = "vops")]
    pub(crate) volts_per_hz: Option<f64>,
    /// Also compute concomitant (Maxwell) field diagnostics at `--concomitant-radius-m` / `--concomitant-voxel-m`.
    #[arg(long)]
    pub(crate) concomitant: bool,
    /// Coil symmetry factor alpha in [0, 1] for --concomitant (0.5 = symmetric coil).
    #[arg(long, default_value_t = 0.5, requires = "concomitant")]
    pub(crate) concomitant_alpha: f64,
    /// Reference off-isocentre radius in metres for --concomitant (default 0.08 m for human head).
    #[arg(long, default_value_t = 0.08, requires = "concomitant")]
    pub(crate) concomitant_radius_m: f64,
    /// Reference voxel size in metres for --concomitant (default 0.002 m).
    #[arg(long, default_value_t = 2e-3, requires = "concomitant")]
    pub(crate) concomitant_voxel_m: f64,
    /// Asymmetric gradient coil z-offset `z0_x,z0_y` in mm for --concomitant (default 0,0).
    #[arg(long, requires = "concomitant")]
    pub(crate) concomitant_z0_mm: Option<String>,
    /// Override a Pulseq 1.5 SOFT_DELAY extension as `HINT=MS` or `#NUM=MS`.
    #[arg(long, value_delimiter = ',', value_name = "HINT=MS")]
    pub(crate) soft_delay: Vec<String>,
    /// Optional GIRF / eddy-current model JSON: screens distorted physical gradients alongside
    /// the nominal waveforms (never relaxes a nominal rejection).
    #[arg(long)]
    pub(crate) gradient_model: Option<PathBuf>,
    /// Optional nonlinear gradient / higher-order B0 field model JSON: reports worst-case
    /// geometric displacement and effective gradient scale `||L(r)^T||` over `--concomitant-radius-m`.
    #[arg(long)]
    pub(crate) field_model: Option<PathBuf>,
    /// Also evaluate IEC 60601-2-33 cardiac stimulation threshold (3 ms chronaxie).
    #[arg(long)]
    pub(crate) cardiac_pns: bool,
    /// Optional gradient power amplifier envelope JSON (`GradAmpSpec`: L, R, sensitivity, V_max, I_max).
    #[arg(long)]
    pub(crate) grad_amp: Option<PathBuf>,
    /// Optional scan duration in minutes for 0D Pennes bioheat temperature-rise estimate (`dT` in C).
    #[arg(long)]
    pub(crate) bioheat_duration_min: Option<f64>,
}

/// Every model file that the command line names.
struct Models {
    coil: safety::Coil,
    gradients: Option<safety::nerves::GradientSystem>,
    fields: Option<safety::local::FieldModel>,
    pns: Option<PnsModel>,
    vops: Option<VopModel>,
    girf: Option<GradientModel>,
    nonlinear: Option<NonlinearFields>,
    concomitant: Option<(Concomitant, safety::ConcomitantRef)>,
}

impl Models {
    fn read(a: &CheckArgs) -> Result<Self, Error> {
        let coil = json_file(&a.coil)?.unwrap_or_default();
        let gradients = json_file(&a.gradients)?;
        let fields = json_file(&a.fields)?;
        let pns = json_file(&a.pns)?;
        let vops = json_file(&a.vops)?;
        let girf = json_file(&a.gradient_model)?;
        let nonlinear: Option<NonlinearFields> = json_file(&a.field_model)?;
        if let Some(nl) = &nonlinear {
            nl.validate()?;
        }
        let concomitant = match a.concomitant {
            true => Some(concomitant(a)?),
            false => None,
        };
        Ok(Models { coil, gradients, fields, pns, vops, girf, nonlinear, concomitant })
    }

    fn preclinical(&self) -> bool {
        self.coil.preclinical || self.gradients.as_ref().is_some_and(|g| g.preclinical)
    }
}

fn concomitant(a: &CheckArgs) -> Result<(Concomitant, safety::ConcomitantRef), Error> {
    let z0_m = match &a.concomitant_z0_mm {
        Some(s) => {
            let parts: Vec<f64> = s
                .split(',')
                .map(|p| {
                    p.trim().parse::<f64>().map_err(|_| {
                        Kind::Usage.error("--concomitant-z0-mm expects 'z0x,z0y' in mm")
                    })
                })
                .collect::<Result<_, _>>()?;
            if parts.len() == 1 {
                [parts[0] * 1e-3, parts[0] * 1e-3]
            } else if parts.len() == 2 {
                [parts[0] * 1e-3, parts[1] * 1e-3]
            } else {
                return Err(Kind::Usage
                    .error("--concomitant-z0-mm expects one or two comma-separated numbers"));
            }
        }
        None => [0.0, 0.0],
    };
    let field = Concomitant::asymmetric(a.field, a.concomitant_alpha, z0_m)?;
    let at =
        safety::ConcomitantRef { radius_m: a.concomitant_radius_m, voxel_m: a.concomitant_voxel_m };
    Ok((field, at))
}

/// The sequence, with what every transmit channel does if a model needs it.
struct Played {
    sequence: seq::Sequence,
    /// For the field model.
    drive: Option<safety::local::Drive>,
    /// For the VOPs.
    drives: Option<Vec<seq::ptx::BlockDrive>>,
}

fn play(a: &CheckArgs, text: &str, models: &Models) -> Result<Played, Error> {
    let Models { fields, vops, .. } = models;
    let mut drive = None;
    let mut drives = None;
    let soft_delays =
        a.soft_delay.iter().map(|s| parse_soft_delay(s)).collect::<Result<Vec<_>, _>>()?;
    let nucleus = vlab::Nucleus::from_name(&a.nucleus)?;
    let mut sequence = if let (Some(model), Some(path)) = (fields, &a.fields) {
        model.validate().map_err(|e| in_file(path, e))?;
        let (s, d) =
            model.drive_for_nucleus(text, a.field, nucleus).map_err(|e| in_file(&a.file, e))?;
        drive = Some(d);
        s
    } else if let Some(v) = vops {
        v.validate()?;
        let (s, d) = seq::ptx::cycle_drives_with_defaults_for_nucleus(
            text,
            a.field,
            nucleus,
            v.channels,
            v.default_weights.as_deref(),
        )
        .map_err(|e| in_file(&a.file, e))?;
        drives = Some(d);
        s
    } else {
        seq::parse_for_nucleus(text, a.field, nucleus).map_err(|e| in_file(&a.file, e))?
    };
    if !soft_delays.is_empty() {
        sequence.apply_soft_delays(&soft_delays).map_err(|e| in_file(&a.file, e))?;
        if let Some(ds) = drives.as_mut() {
            let mut t_block = 0.0;
            let mut di = 0usize;
            for block in &sequence.blocks {
                if block.rf.is_some()
                    && let Some(d) = ds.get_mut(di)
                {
                    d.block_start_s = t_block;
                    di += 1;
                }
                t_block += block.duration;
            }
        }
    }
    Ok(Played { sequence, drive, drives })
}

/// The verdict on the file as it stands and, with `--gradient-model`, on the gradients that the
/// system makes of it. The second can only add objections.
fn screen(
    a: &CheckArgs,
    models: &Models,
    played: &Played,
) -> Result<(safety::Report, &'static str), Error> {
    let Models { coil, gradients, fields, pns, vops, girf, concomitant, .. } = models;
    let sequence = &played.sequence;
    let scanner = safety::Scanner {
        gradients: gradients.as_ref(),
        fields: fields.as_ref().zip(played.drive.as_ref()),
        field_t: Some(a.field),
        skip_builtin_nerves: pns.is_some(),
    };
    let (mut report, mut module) = if a.joint_gradients {
        (safety::check_joint_with(sequence, coil, &scanner)?, safety::JOINT_MODULE_VERSION)
    } else if gradients.is_some() || fields.is_some() || vops.is_some() || coil.field_t.is_some() {
        (safety::check_with(sequence, coil, &scanner)?, safety::EXTENDED_MODULE_VERSION)
    } else {
        (safety::check(sequence, coil), safety::MODULE_VERSION)
    };
    let distorted = girf.as_ref().map(|g| g.apply(sequence)).transpose()?;
    // Screen nominal sequence first so GIRF low-pass filtering can never relax nominal PNS.
    if pns.is_some()
        || vops.is_some()
        || concomitant.is_some()
        || girf.is_some()
        || coil.sar_local_10g_factor.is_some()
        || coil.has_extended_limits()
    {
        let ptx = vops.as_ref().zip(played.drives.as_deref());
        let ptx = ptx.map(|(v, d)| (v, d, a.volts_per_hz));
        report = safety::extend_with_ref(report, sequence, coil, pns.as_ref(), ptx, *concomitant)?;
        module = safety::EXTENDED_MODULE_VERSION;
    }
    // If a GIRF model is supplied, also screen the distorted physical gradients against the
    // gradient/acoustic/PNS/concomitant limits (never relaxing any nominal rejection).
    if let Some(sequence) = &distorted {
        let scanner = safety::Scanner { fields: None, ..scanner };
        let mut found = match a.joint_gradients {
            true => safety::check_joint_with(sequence, coil, &scanner)?,
            false => safety::check_with(sequence, coil, &scanner)?,
        };
        if pns.is_some() || concomitant.is_some() {
            found =
                safety::extend_with_ref(found, sequence, coil, pns.as_ref(), None, *concomitant)?;
        }
        add_distorted(&mut report, found);
    }
    Ok((report, module))
}

/// Keep the worst of the report on the file and that on the distorted gradients.
fn add_distorted(report: &mut safety::Report, distorted: safety::Report) {
    report.gradient_max_mt_per_m =
        report.gradient_max_mt_per_m.max(distorted.gradient_max_mt_per_m);
    report.slew_max_t_per_m_per_s =
        report.slew_max_t_per_m_per_s.max(distorted.slew_max_t_per_m_per_s);
    report.gradient_norm_max_mt_per_m =
        report.gradient_norm_max_mt_per_m.max(distorted.gradient_norm_max_mt_per_m);
    report.slew_norm_max_t_per_m_per_s =
        report.slew_norm_max_t_per_m_per_s.max(distorted.slew_norm_max_t_per_m_per_s);
    report.gradient_jump |= distorted.gradient_jump;
    if let (Some(p0), Some(p1)) = (&mut report.pns, &distorted.pns) {
        if p1.peak_percent > p0.peak_percent {
            *p0 = p1.clone();
        }
    } else if report.pns.is_none() {
        report.pns = distorted.pns;
    }
    if let (Some(c0), Some(c1)) = (&mut report.concomitant, &distorted.concomitant) {
        if c1.max_phase_rad > c0.max_phase_rad {
            *c0 = c1.clone();
        }
    } else if report.concomitant.is_none() {
        report.concomitant = distorted.concomitant;
    }
    for dm in &distorted.margins {
        if let Some(existing) = report.margins.iter_mut().find(|m| m.limit == dm.limit) {
            if let (Some(er), Some(dr)) = (existing.ratio, dm.ratio) {
                existing.ratio = Some(er.max(dr));
            }
        } else {
            report.margins.push(dm.clone());
        }
    }
    if let (Some(n0), Some(n1)) = (&mut report.nerves, &distorted.nerves) {
        if n1.combined > n0.combined {
            *n0 = n1.clone();
        }
    } else if report.nerves.is_none() {
        report.nerves = distorted.nerves;
    }
    if let Some(d_bands) = distorted.acoustic_bands {
        match &mut report.acoustic_bands {
            Some(nom_bands) if nom_bands.len() == d_bands.len() => {
                for (nb, db) in nom_bands.iter_mut().zip(d_bands) {
                    for (na, da) in nb.axis_rms_mt_per_m.iter_mut().zip(db.axis_rms_mt_per_m) {
                        *na = na.max(da);
                    }
                    if db.worst_rms_mt_per_m > nb.worst_rms_mt_per_m {
                        nb.worst_rms_mt_per_m = db.worst_rms_mt_per_m;
                        nb.ratio = db.ratio;
                    }
                    nb.exceeded |= db.exceeded;
                }
            }
            _ => report.acoustic_bands = Some(d_bands),
        }
    }
    if distorted.verdict == safety::Verdict::Rejected {
        report.verdict = safety::Verdict::Rejected;
        // Tag only newly introduced gradient/acoustic/PNS rejection reasons (never unrelated
        // coil/RF unknowns that `check_with` also appends to `reasons`).
        for r in distorted.reasons {
            if report.reasons.contains(&r) {
                continue;
            }
            let is_grad_related = r.contains("gradient")
                || r.contains("Gradient")
                || r.contains("slew")
                || r.contains("nerve")
                || r.contains("acoustic")
                || r.contains("jump")
                || r.contains("duty");
            let entry = if is_grad_related { format!("after GIRF: {r}") } else { r };
            if !report.reasons.contains(&entry) {
                report.reasons.push(entry);
            }
        }
    } else if distorted.verdict == safety::Verdict::NotAssessed
        && report.verdict == safety::Verdict::NotRejected
    {
        report.verdict = safety::Verdict::NotAssessed;
    }
}

fn cardiac(
    models: &Models,
    sequence: &seq::Sequence,
    report: &mut safety::Report,
) -> Result<PnsReport, Error> {
    let axis_scale = match models.pns.as_ref().map(|m| &m.kind) {
        Some(
            PnsKind::IecHyperbolic { axis_scale_m, .. } | PnsKind::IecPerAxis { axis_scale_m, .. },
        ) => *axis_scale_m,
        _ if models.preclinical() => [0.15, 0.15, 0.15],
        _ => [0.33, 0.33, 0.33],
    };
    let cardiac = evaluate_cardiac_stimulation(sequence, axis_scale)?;
    if cardiac.exceeded {
        report.verdict = safety::Verdict::Rejected;
        report.reasons.push(format!(
            "cardiac stimulation (IEC 60601-2-33) reaches {:.1}% (>= 100%)",
            cardiac.peak_percent
        ));
    }
    Ok(cardiac)
}

fn amplifier(
    spec: &GradAmpSpec,
    sequence: &seq::Sequence,
    report: &mut safety::Report,
) -> Result<GradAmpReport, Error> {
    let rep = check_gradient_amplifier(sequence, spec)?;
    if rep.exceeded {
        let max_v = rep.peak_voltage_v.into_iter().fold(0.0_f64, f64::max);
        let max_i = rep.peak_current_a.into_iter().fold(0.0_f64, f64::max);
        report.verdict = safety::Verdict::Rejected;
        report.reasons.push(format!(
                "gradient amplifier exceeds its voltage or current limit (peak {max_v:.1} V, {max_i:.1} A)"
            ));
    }
    Ok(rep)
}

/// What the check could not assess for lack of a model, and what the outcome is good for.
fn caveats(models: &Models, report: &safety::Report) -> (Vec<&'static str>, &'static str) {
    let Models { gradients, pns, .. } = models;
    let preclinical = models.preclinical();
    let missing: Vec<_> = if preclinical {
        Vec::new()
    } else {
        [
            (gradients.is_none() && pns.is_none())
                .then_some("peripheral nerve stimulation: give --gradients or --pns"),
            (report.local_sar.is_none()
                && report.local_windows.is_none()
                && report.ptx_sar.is_none())
            .then_some("local SAR over 10 g: give --fields or --vops"),
        ]
        .into_iter()
        .flatten()
        .collect()
    };
    let note = if preclinical {
        "Aid for preclinical design. Limits of the hardware and the animal protocol are checked on the scanner."
    } else {
        "Aid for design. The clinical physicist clears a scan for use in people."
    };
    (missing, note)
}

/// Warming of the brain after `dur_min` minutes at the SAR of the report.
fn bioheat(dur_min: f64, report: &safety::Report) -> Result<Value, Error> {
    if !dur_min.is_finite() || dur_min <= 0.0 {
        return Err(Kind::Usage.error("--bioheat-duration-min must be finite and > 0"));
    }
    // An SAR that is no number is unknown, not zero.
    let worst = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
    let local_sar = report
        .local_windows
        .as_ref()
        .into_iter()
        .flatten()
        .map(|w| w.sar_local_10g_w_per_kg)
        .chain(
            report
                .local_sar
                .as_ref()
                .into_iter()
                .flat_map(|l| l.windows.iter().map(|w| w.sar_10g_w_per_kg)),
        )
        .chain(
            report
                .ptx_sar
                .as_ref()
                .into_iter()
                .flat_map(|p| p.local_10g_windows.iter().map(|w| w.sar_w_per_kg)),
        )
        .reduce(worst);
    let head_sar = report.windows.iter().filter_map(|w| w.sar_head_w_per_kg).reduce(worst);
    let known = |v: &f64| v.is_finite();
    let basis = local_sar
        .filter(known)
        .map(|v| (v, "local_10g"))
        .or(head_sar.filter(known).map(|v| (v, "head_average")));
    // Brain grey-matter perfusion ~0.008 s^-1, c_p ~3630 J/(kg K).
    let peak_dt_c = match basis {
        None => None,
        Some((sar_w_kg, _)) => {
            let n_steps = (dur_min * 60.0).ceil().clamp(1.0, 36_000.0) as usize;
            let temps = estimate_pennes_temp_rise_c(&vec![sar_w_kg; n_steps], 1.0, 0.008, 3630.0)?;
            Some(temps.iter().copied().fold(0.0_f64, f64::max))
        }
    };
    let mut out = json!({
        "sar_w_per_kg": basis.map(|b| b.0),
        "sar_basis": basis.map(|b| b.1),
        "duration_min": dur_min,
        "peak_temp_rise_c": peak_dt_c,
        "perfusion_s_inv": 0.008,
        "specific_heat_j_kg_k": 3630.0,
    });
    if basis.is_none() {
        out["reason"] = json!("SAR unknown: the warming cannot be estimated");
    }
    Ok(out)
}

/// How far a field model moves and stretches the image on a sphere with radius `r`.
fn field_model(nl: &NonlinearFields, r: f64) -> Value {
    let mut max_disp_m = 0.0_f64;
    let mut max_grad_scale = 1.0_f64;
    let mut min_grad_scale = 1.0_f64;
    for ix in [-1_i32, 0, 1] {
        for iy in [-1_i32, 0, 1] {
            for iz in [-1_i32, 0, 1] {
                let n = ((ix * ix + iy * iy + iz * iz) as f64).sqrt();
                let p = if n > 0.0 {
                    [ix as f64 / n * r, iy as f64 / n * r, iz as f64 / n * r]
                } else {
                    [0.0; 3]
                };
                let d = nl.displacement(p);
                max_disp_m = max_disp_m.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                let l = nl.jacobian(p);
                for row in &l {
                    let col_norm = (row[0].powi(2) + row[1].powi(2) + row[2].powi(2)).sqrt();
                    max_grad_scale = max_grad_scale.max(col_norm);
                    min_grad_scale = min_grad_scale.min(col_norm);
                }
            }
        }
    }
    json!({
        "name": nl.name,
        "source": nl.source,
        "reference_radius_m": r,
        "max_displacement_mm": max_disp_m * 1e3,
        "min_effective_gradient_scale": min_grad_scale,
        "max_effective_gradient_scale": max_grad_scale,
    })
}

fn warnings(text: &str, sequence: &seq::Sequence) -> Vec<String> {
    let mut warnings = Vec::new();
    let unknown = seq::unknown_labels(text);
    if !unknown.is_empty() {
        warnings.push(format!(
            "unknown labels skipped, they change no pulse or gradient: {}",
            unknown.join(", ")
        ));
    }
    let unapplied_sd = sequence.soft_delay_hints();
    if !unapplied_sd.is_empty() {
        warnings.push(format!(
            "sequence contains Pulseq SOFT_DELAY extensions ({}) screened at nominal block durations; pass --soft-delay HINT=MS to override",
            unapplied_sd.join(", ")
        ));
    }
    if sequence.has_triggers() {
        warnings.push(
            "sequence contains Pulseq TRIGGERS extensions; SAR/duty-cycle screening uses the nominal ungated cycle duration"
                .into(),
        );
    }
    warnings
}

pub(crate) fn run(a: &CheckArgs) -> Result<(Value, u8), Error> {
    let text = read(&a.file)?;
    let models = Models::read(a)?;
    let played = play(a, &text, &models)?;
    let sequence = &played.sequence;
    let (mut report, module) = screen(a, &models, &played)?;
    let cardiac = match a.cardiac_pns {
        true => Some(cardiac(&models, sequence, &mut report)?),
        false => None,
    };
    let amplifier =
        json_file(&a.grad_amp)?.map(|spec| amplifier(&spec, sequence, &mut report)).transpose()?;
    let (code, outcome) = match report.verdict {
        safety::Verdict::NotRejected => (0, "not rejected in the design screening"),
        safety::Verdict::Rejected => (2, "rejected"),
        safety::Verdict::NotAssessed => (3, "not assessed"),
    };
    let (missing, note) = caveats(&models, &report);
    let mut value = json!({
        "file": a.file,
        "sha256": format!("{:x}", Sha256::digest(&text)),
        "signed": sequence.signed,
        "vlab": env!("CARGO_PKG_VERSION"),
        "safety_module": module,
        "outcome": outcome,
        "note": note,
        "coil": {"name": models.coil.name, "source": models.coil.source},
        "not_assessed": missing,
        "report": report,
    });
    if let Some(m) = &models.pns {
        value["pns_model"] = json!({"name": m.name, "source": m.source});
    }
    if let Some(v) = &models.vops {
        value["vop_model"] = json!({"name": v.name, "source": v.source});
    }
    if let Some(g) = &models.girf {
        value["gradient_model"] = json!({"name": g.name, "source": g.source});
    }
    if let Some(cardiac) = cardiac {
        value["cardiac_pns"] = json!(cardiac);
    }
    if let Some(amplifier) = amplifier {
        value["gradient_amplifier"] = json!(amplifier);
    }
    if a.acoustic {
        let model = AcousticThermalModel { field_t: a.field, ..Default::default() };
        value["acoustic_thermal"] = json!(screen_acoustic_thermal(sequence, model)?);
    }
    if let Some(minutes) = a.bioheat_duration_min {
        value["pennes_bioheat"] = bioheat(minutes, &report)?;
    }
    if let Some(nl) = &models.nonlinear {
        value["field_model"] = field_model(nl, a.concomitant_radius_m);
    }
    if a.joint_gradients {
        value["joint_gradients"] = json!({
            "basis": "virtual design assumption, no nerve stimulation assessment",
            "gradient_norm_limit_mt_per_m": safety::MAX_GRADIENT * 1e3,
            "slew_norm_limit_t_per_m_per_s": safety::MAX_SLEW,
        });
    }
    let warnings = warnings(&text, sequence);
    if !warnings.is_empty() {
        value["warnings"] = json!(warnings);
    }
    if a.components {
        value["components"] = components::components(sequence);
    }
    if a.readout_layout && code == 0 {
        value["readout_layout"] = readouts::layout(sequence, &text).unwrap_or(Value::Null);
    }
    Ok((value, code))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        check: CheckArgs,
    }

    const SEQ: &str = "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\
        [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\n\
        GradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
        [BLOCKS]\n1 1000 1 0 0 0 0 0\n[RF]\n1 100 1 0 0 0 0 0\n\
        [SHAPES]\nshape_id 1\nnum_samples 200\n1\n0\n0\n197\n";

    fn check(files: &[(&str, &str)], extra: &[&str]) -> Value {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        std::fs::write(path("a.seq"), SEQ).unwrap();
        let mut line = vec!["check".to_owned(), path("a.seq")];
        for (option, text) in files {
            std::fs::write(path(&option[2..]), text).unwrap();
            line.extend([option.to_string(), path(&option[2..])]);
        }
        line.extend(extra.iter().map(|s| s.to_string()));
        run(&Line::parse_from(line).check).unwrap().0
    }

    /// Without a usable SAR factor the estimate used to be 0.0 degrees, as if nothing warms up.
    #[test]
    fn bioheat_without_a_known_sar_is_unknown() {
        let minutes = ["--bioheat-duration-min", "6"];
        let v = check(&[], &minutes);
        let heat = &v["pennes_bioheat"];
        assert!(heat["peak_temp_rise_c"].is_null() && heat["sar_w_per_kg"].is_null(), "{heat}");
        assert!(heat["sar_basis"].is_null() && heat["reason"].is_string(), "{heat}");

        let coil = r#"{"name": "c", "source": "test", "sar_head_w_per_kg_per_ut2": 2.5,
                       "transmit_channels": 1}"#;
        let v = check(&[("--coil", coil)], &minutes);
        let heat = &v["pennes_bioheat"];
        assert_eq!(heat["sar_basis"], "head_average");
        assert!(heat["peak_temp_rise_c"].as_f64().unwrap() > 0.0, "{heat}");
    }

    /// A field model for 3 T used to clear a scan at 7 T when the coil file named no field.
    #[test]
    fn vops_for_another_field_than_the_scan_are_not_assessed() {
        let vops = r#"{"name": "v", "source": "x", "field_t": 3.0, "channels": 1,
            "safety_factor": 1.4, "volts_per_hz": 0.1, "max_ut_per_volt": [0.05],
            "q_head": [[[1e-9, 0]]], "vops": [[[[1e-9, 0]]]]}"#;
        let coil = r#"{"name": "c", "source": "x", "transmit_channels": 1}"#;
        let run = |field: &str| {
            check(&[("--vops", vops), ("--coil", coil)], &["--field", field])["report"].clone()
        };
        let r = run("7");
        assert_eq!(r["verdict"], "not_assessed", "{r}");
        assert!(r["reasons"].to_string().contains("VOP model is for 3.0 T"), "{r}");
        assert_eq!(run("3")["verdict"], "not_rejected");
    }
}
