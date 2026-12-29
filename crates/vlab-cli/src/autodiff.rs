//! CLI handlers for `vlab grad` and `vlab optimize`.

use crate::common::{in_file, read};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use vlab::{
    autodiff::{
        DiffEvent, DiffSequence, FreeEvent, ImageBlochControls, ImageBlochProblem,
        ImageBlochVjpOptions, Lineshape, Objective, ObjectiveEval, OptimConfig, ParamSpec,
        PenaltyConfig, PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel,
        PulseObjective, PulseProblem, ReadoutEvent, RfEventDiff, SequenceObjective,
        SequenceProblem, SimConfig, apply_image_bloch_controls,
        bloch::{REST6, State6},
        image_bloch_forward_vjp_with_options,
        objectives::{FieldPoint, PulsePoint},
        optim::optimize,
    },
    error::{Error, Kind},
    hardware::{
        concomitant::Concomitant,
        girf::GradientModel,
        motion::{DynamicB0Drift, MotionModel},
        nonlinear::NonlinearFields,
        vop::VopModel,
    },
    image::{ImagePhantom, ImageSettings, ReconMethod},
    mt, pulse,
    seq::{
        self,
        given::{Given, Object, parse_given},
    },
    tissue,
};

#[derive(Args)]
pub(crate) struct GradArgs {
    /// JSON specification with `"mode": "pulse"`, `"sequence"`, `"ptx"`, or `"image_bloch"`.
    pub(crate) file: PathBuf,
    /// Tissue table CSV (used when tissues are named rather than inline).
    #[arg(long, default_value = "data/brain_7t.csv")]
    pub(crate) input: PathBuf,
    /// Field strength in tesla (for ppm offsets in optional Pulseq inputs).
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Cross-check analytical reverse-mode gradients against central finite differences.
    #[arg(long)]
    pub(crate) check_grad: bool,
    /// Step size for `--check-grad` central finite differences.
    #[arg(long, default_value_t = 1e-6, requires = "check_grad")]
    pub(crate) fd_eps: f64,
    /// Evaluate 1-pool / 2-pool-MT GRAPE pulse gradients on Apple Silicon Metal GPU (`--features metal`).
    #[arg(long)]
    pub(crate) metal: bool,
}

#[derive(Args)]
pub(crate) struct OptimizeArgs {
    /// JSON specification with `"mode": "pulse"`, `"sequence"`, `"ptx"`, or `"image_bloch"`.
    pub(crate) file: PathBuf,
    /// Tissue table CSV (used when tissues are named rather than inline).
    #[arg(long, default_value = "data/brain_7t.csv")]
    pub(crate) input: PathBuf,
    /// Field strength in tesla (for ppm offsets in optional Pulseq inputs).
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Write optimised RF pulse to this JSON file (`vlab pulse --file` format). Needs mode pulse
    /// or ptx.
    #[arg(long)]
    pub(crate) out_pulse: Option<PathBuf>,
    /// Write optimised MRI sequence to this Pulseq 1.5.0 `.seq` file. Needs mode sequence or ptx.
    #[arg(long)]
    pub(crate) out_seq: Option<PathBuf>,
    /// Verify the optimised sequence with full Pulseq export, `vlab check` safety screening, and
    /// adaptive `vlab signal` truth evaluation to report any surrogate gap (mode sequence).
    #[arg(long)]
    pub(crate) verify_with_signal: bool,
}

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
enum Spec {
    Pulse(Box<PulseSpec>),
    Sequence(Box<SequenceSpec>),
    Ptx(Box<PtxSpec>),
    ImageBloch(Box<ImageBlochSpec>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageBlochSpec {
    pulseq_file: PathBuf,
    #[serde(default)]
    phantom: Option<ImagePhantom>,
    #[serde(default)]
    phantom_file: Option<PathBuf>,
    #[serde(default)]
    controls: Option<ImageBlochControls>,
    #[serde(default)]
    bar_kspace: Option<Vec<Vec<[f64; 2]>>>,
    #[serde(default)]
    target_kspace: Option<Vec<Vec<[f64; 2]>>>,
    #[serde(default)]
    lower: Option<Vec<f64>>,
    #[serde(default)]
    upper: Option<Vec<f64>>,
    #[serde(default = "default_sub_voxels")]
    sub_voxels: [usize; 3],
    #[serde(default)]
    dummies: usize,
    #[serde(default)]
    one_pool: bool,
    #[serde(default)]
    lineshape: Lineshape,
    #[serde(default)]
    gradient_model: Option<GradientModel>,
    #[serde(default)]
    field_model: Option<NonlinearFields>,
    #[serde(default)]
    motion: Option<MotionModel>,
    #[serde(default)]
    b0_drift: Option<DynamicB0Drift>,
    #[serde(default)]
    concomitant: bool,
    #[serde(default = "default_half")]
    concomitant_alpha: f64,
    #[serde(default)]
    field_t: Option<f64>,
    #[serde(default)]
    want_rf_wave: bool,
    #[serde(default)]
    want_phantom_grad: bool,
    #[serde(default)]
    optimizer: OptimConfig,
}

fn default_sub_voxels() -> [usize; 3] {
    [1, 1, 1]
}
fn default_half() -> f64 {
    0.5
}

fn load_image_bloch_inputs(
    spec: &ImageBlochSpec,
    spec_dir: &Path,
    default_field: f64,
) -> Result<(vlab::seq::Sequence, ImagePhantom, ImageSettings, ImageBlochControls), Error> {
    let field_t = spec.field_t.unwrap_or(default_field);
    let seq_path = if spec.pulseq_file.is_absolute() {
        spec.pulseq_file.clone()
    } else {
        spec_dir.join(&spec.pulseq_file)
    };
    let parsed = seq::parse(&read(&seq_path)?, field_t).map_err(|e| in_file(&seq_path, e))?;
    let phantom = match (&spec.phantom, &spec.phantom_file) {
        (Some(p), None) => p.clone(),
        (None, Some(pf)) => {
            let full = if pf.is_absolute() { pf.clone() } else { spec_dir.join(pf) };
            let txt = read(&full)?;
            serde_json::from_str(&txt)
                .map_err(|e| in_file(&full, Kind::File.error(e.to_string())))?
        }
        (Some(_), Some(_)) => {
            return Err(Kind::Usage.error("give either phantom or phantom_file, not both"));
        }
        (None, None) => {
            return Err(Kind::Usage.error("image_bloch requires either phantom or phantom_file"));
        }
    };
    let concomitant = if spec.concomitant {
        Some(Concomitant::new(field_t, spec.concomitant_alpha)?)
    } else {
        None
    };
    let settings = ImageSettings {
        sub_voxels: spec.sub_voxels,
        dummies: spec.dummies,
        one_pool: spec.one_pool,
        lineshape: spec.lineshape,
        recon: ReconMethod::None,
        concomitant,
        nonlinear: spec.field_model.clone(),
        motion: spec.motion.clone(),
        b0_drift: spec.b0_drift.clone(),
        field_t,
        ..ImageSettings::default()
    };
    let controls = spec.controls.clone().unwrap_or_else(|| {
        let mut all = ImageBlochControls::nominal(&parsed);
        // Eddy currents outlast a block, so its duration has no derivative with a gradient model.
        if spec.gradient_model.is_some() {
            all.block_dt_s.clear();
        }
        all
    });
    Ok((parsed, phantom, settings, controls))
}

/// What the derivatives of `mode: image_bloch` belong to.
#[derive(Clone)]
struct ImageBlochCase<'a> {
    seq: vlab::seq::Sequence,
    phantom: ImagePhantom,
    controls: ImageBlochControls,
    settings: &'a ImageSettings,
    girf: Option<&'a GradientModel>,
    bar: &'a [Vec<[f64; 2]>],
}

impl ImageBlochCase<'_> {
    /// The loss after a change, from the image engine itself.
    fn loss(&self, change: impl Fn(&mut Self)) -> Result<f64, Error> {
        let mut case = self.clone();
        change(&mut case);
        let mut played = apply_image_bloch_controls(&case.seq, &case.controls)?;
        if let Some(model) = case.girf {
            played = model.apply(&played)?;
        }
        let settings = ImageSettings {
            include_kspace: true,
            recon: ReconMethod::None,
            ..self.settings.clone()
        };
        let image = vlab::image::simulate_image(&played, &case.phantom, &settings)?;
        let kspace = image.kspace.unwrap_or_default();
        let pairs = kspace.iter().flatten().zip(self.bar.iter().flatten());
        Ok(pairs.map(|(k, b)| k[0] * b[0] + k[1] * b[1]).sum())
    }

    /// Central difference for a change of size `h`.
    fn slope(&self, h: f64, change: impl Fn(&mut Self, f64)) -> Result<f64, Error> {
        Ok((self.loss(|c| change(c, h))? - self.loss(|c| change(c, -h))?) / (2.0 * h))
    }

    /// Difference for a change that can only go up.
    fn slope_up(&self, h: f64, change: impl Fn(&mut Self, f64)) -> Result<f64, Error> {
        let mut sum = 0.0;
        for (k, weight) in [-25.0, 48.0, -36.0, 16.0, -3.0].into_iter().enumerate() {
            sum += weight * self.loss(|c| change(c, k as f64 * h))?;
        }
        Ok(sum / (12.0 * h))
    }
}

/// Compare the derivatives with respect to every control and map with differences of the image
/// engine. The relative error is a part of the largest derivative of its kind.
fn check_image_bloch(
    case: &ImageBlochCase<'_>,
    ev: &vlab::autodiff::ImageBlochEval,
    eps: f64,
) -> Result<Value, Error> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Kind::Usage.error("--fd-eps must be positive and finite"));
    }
    let mut kinds = serde_json::Map::new();
    let (mut max_abs, mut max_rel) = (0.0_f64, 0.0_f64);
    let mut book = |kind: &str, pairs: Vec<(f64, f64)>| -> Result<(), Error> {
        if pairs.is_empty() {
            return Ok(());
        }
        if pairs.iter().any(|(a, b)| !a.is_finite() || !b.is_finite()) {
            return Err(Kind::Refused.error(format!(
                "the gradient check of {kind} is not finite; try another --fd-eps"
            )));
        }
        let largest = pairs.iter().fold(1e-12_f64, |most, (a, b)| most.max(a.abs()).max(b.abs()));
        let apart = pairs.iter().fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
        max_abs = max_abs.max(apart);
        max_rel = max_rel.max(apart / largest);
        kinds.insert(
            kind.into(),
            json!({"checked": pairs.len(), "max_abs_err": apart, "max_rel_err": apart / largest}),
        );
        Ok(())
    };
    let each = |n: usize, pair: &dyn Fn(usize) -> Result<(f64, f64), Error>| {
        (0..n).map(pair).collect::<Result<Vec<_>, Error>>()
    };

    for (k, kind) in ["rf_scale", "rf_phase_rad"].into_iter().enumerate() {
        let pairs = each(ev.grad_rf.len(), &|i| {
            Ok((ev.grad_rf[i][k], case.slope(eps, |c, by| c.controls.rf[i][k] += by)?))
        })?;
        book(kind, pairs)?;
    }
    // A block that ends with a pulse or a gradient can only become longer.
    let pairs = each(ev.grad_block_dt_s.len(), &|i| {
        let slope = case.slope_up(0.1 * eps, |c, by| c.controls.block_dt_s[i] += by)?;
        Ok((ev.grad_block_dt_s[i], slope))
    })?;
    book("block_dt_s", pairs)?;
    let pairs = each(ev.grad_grad_scale.len(), &|i| {
        let slope = case.slope(0.1 * eps, |c, by| c.controls.grad_scale[i] += by)?;
        Ok((ev.grad_grad_scale[i], slope))
    })?;
    book("grad_scale", pairs)?;

    let mut pairs = Vec::new();
    for (i, wave) in ev.grad_rf_wave.iter().enumerate() {
        let top = case.seq.rf[i].rf.b1.iter().fold(0.0_f64, |most, b| most.max(b.0.hypot(b.1)));
        let h = eps * if top > 0.0 { top } else { 1e-6 };
        for (j, slope) in wave.iter().enumerate() {
            // In units of the top of the pulse, like its scale.
            pairs.push((slope[0] * h / eps, {
                case.slope(h, |c, by| c.seq.rf[i].rf.b1[j].0 += by)? * h / eps
            }));
            pairs.push((slope[1] * h / eps, {
                case.slope(h, |c, by| c.seq.rf[i].rf.b1[j].1 += by)? * h / eps
            }));
        }
    }
    book("rf_wave", pairs)?;

    // An empty map stands for a field without errors. A voxel without spins has no derivative.
    let n = ev.grad_m0.len();
    let mut full = case.clone();
    if n > 0 && full.phantom.b0_hz.is_empty() {
        full.phantom.b0_hz = vec![0.0; n];
    }
    if n > 0 && full.phantom.b1_rel.is_empty() {
        full.phantom.b1_rel = vec![1.0; n];
    }
    let voxels: Vec<usize> = (0..n).filter(|&v| case.phantom.m0[v] > 0.0).collect();
    let pairs = each(voxels.len(), &|i| {
        let v = voxels[i];
        let h = eps * full.phantom.m0[v];
        Ok((ev.grad_m0[v], full.slope(h, |c, by| c.phantom.m0[v] += by)?))
    })?;
    book("m0", pairs)?;
    let pairs = each(n, &|v| {
        Ok((ev.grad_b0_hz[v], full.slope(100.0 * eps, |c, by| c.phantom.b0_hz[v] += by)?))
    })?;
    book("b0_hz", pairs)?;
    let pairs = each(n, &|v| {
        let slope = if full.phantom.b1_rel[v] > eps {
            full.slope(eps, |c, by| c.phantom.b1_rel[v] += by)?
        } else {
            full.slope_up(eps, |c, by| c.phantom.b1_rel[v] += by)?
        };
        Ok((ev.grad_b1_rel[v], slope))
    })?;
    book("b1_rel", pairs)?;
    Ok(json!({
        "fd_eps": eps,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "by_control": kinds,
    }))
}

/// A name from the table, or the tissue itself.
#[derive(Deserialize)]
#[serde(try_from = "Value")]
enum TissueRef {
    Name(String),
    Custom(CustomTissue),
}

impl TryFrom<Value> for TissueRef {
    type Error = serde_json::Error;

    fn try_from(v: Value) -> Result<Self, serde_json::Error> {
        Ok(match v {
            Value::String(name) => TissueRef::Name(name),
            other => TissueRef::Custom(serde_json::from_value(other)?),
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomTissue {
    #[serde(default = "default_custom_name")]
    name: String,
    #[serde(default = "default_m0")]
    m0: f64,
    t1_ms: f64,
    t2_ms: f64,
    #[serde(default)]
    t2star_ms: Option<f64>,
    #[serde(default)]
    bound_fraction: f64,
    #[serde(default)]
    k_bound_to_water: f64,
    #[serde(default)]
    r1_water: Option<f64>,
    #[serde(default)]
    r1_bound: Option<f64>,
    #[serde(default = "default_t2b_us")]
    t2_bound_us: f64,
    #[serde(default)]
    bound_freq_offset_hz: f64,
}

fn default_custom_name() -> String {
    "custom".into()
}
fn default_m0() -> f64 {
    1.0
}
fn default_t2b_us() -> f64 {
    70.0
}

fn resolve_tissue(
    r: &TissueRef,
    table: &std::collections::BTreeMap<String, tissue::Tissue>,
    one_pool: bool,
    lineshape: Lineshape,
    t2b_us: Option<f64>,
    bound_offset_ppm: Option<f64>,
    field_t: f64,
) -> Result<(String, tissue::Tissue), Error> {
    if let Some(v) = t2b_us
        && (!v.is_finite() || v * 1e-6 < mt::SHORTEST_T2_BOUND)
    {
        return Err(Kind::Usage.error("t2b_us must be finite and >= 1"));
    }
    if let Some(v) = bound_offset_ppm
        && !v.is_finite()
    {
        return Err(Kind::Usage.error("bound_offset_ppm must be finite"));
    }
    let apply_mt_overrides = |mut t: tissue::Tissue, from_table: bool| -> tissue::Tissue {
        if !one_pool && t.pools.has_bound() {
            if let Some(v) = t2b_us {
                t.pools.t2_bound = v * 1e-6;
            } else if from_table && lineshape == Lineshape::SuperLorentz {
                t.pools.t2_bound = mt::DEFAULT_SUPER_LORENTZ_T2B_S;
            }
            if let Some(ppm) = bound_offset_ppm {
                t.pools.bound_freq_offset_hz = ppm * 1e-6 * vlab::GAMMA_HZ_PER_T * field_t;
            }
        }
        t
    };
    match r {
        TissueRef::Name(name) => {
            let t = *table
                .get(name)
                .ok_or_else(|| Kind::Usage.error(format!("unknown tissue '{name}'")))?;
            let t = if one_pool {
                tissue::Tissue::water(t.m0, t.t1, t.t2, t.t2star)
            } else {
                apply_mt_overrides(t, true)
            };
            Ok((name.clone(), t))
        }
        TissueRef::Custom(c) => {
            let refuse =
                |what: &str| Err(Kind::Usage.error(format!("tissue '{}': {what}", c.name)));
            let positive = |v: f64| v.is_finite() && v > 0.0;
            let not_negative = |v: f64| v.is_finite() && v >= 0.0;
            let t1 = c.t1_ms * 1e-3;
            let t2 = c.t2_ms * 1e-3;
            let t2star = c.t2star_ms.map_or(t2, |v| v * 1e-3);
            if !(positive(t1) && positive(t2) && positive(t2star) && t2star <= t2) {
                return refuse("invalid T1, T2 or T2*");
            }
            if !positive(c.m0) {
                return refuse("m0 must be positive and finite");
            }
            if !(0.0..1.0).contains(&c.bound_fraction) {
                return refuse("bound_fraction must be from 0 to below 1");
            }
            let pools = mt::TwoPool {
                bound_fraction: c.bound_fraction,
                k_bound_to_water: c.k_bound_to_water,
                r1_water: c.r1_water.unwrap_or(1.0 / t1),
                r1_bound: c.r1_bound.unwrap_or(1.0 / t1),
                t2_water: t2,
                t2_bound: c.t2_bound_us * 1e-6,
                bound_freq_offset_hz: c.bound_freq_offset_hz,
            };
            if !pools.bound_freq_offset_hz.is_finite() {
                return refuse("bound_freq_offset_hz must be finite");
            }
            if !not_negative(pools.k_bound_to_water)
                || !positive(pools.r1_water)
                || !not_negative(pools.r1_bound)
            {
                return refuse("invalid exchange or relaxation rate");
            }
            if !(pools.t2_bound.is_finite() && pools.t2_bound >= mt::SHORTEST_T2_BOUND) {
                return refuse("t2_bound_us must be at least 1");
            }
            let t = if one_pool || !pools.has_bound() {
                tissue::Tissue::water(c.m0, t1, t2, t2star)
            } else {
                apply_mt_overrides(tissue::Tissue { m0: c.m0, t1, t2, t2star, pools }, false)
            };
            Ok((c.name.clone(), t))
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PulsePointSpec {
    #[serde(default = "default_one")]
    b1: f64,
    #[serde(default)]
    b0_hz: f64,
    #[serde(default)]
    pos_m: f64,
    #[serde(default = "default_one")]
    weight: f64,
    target: PulseObjective,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PulseSpec {
    tissue: TissueRef,
    #[serde(default)]
    one_pool: bool,
    #[serde(default)]
    lineshape: Lineshape,
    #[serde(default)]
    t2b_us: Option<f64>,
    #[serde(default)]
    bound_offset_ppm: Option<f64>,
    dt_us: f64,
    b1_ut: Vec<[f64; 2]>,
    #[serde(default)]
    freq_hz: f64,
    #[serde(default)]
    grad_hz_per_m: f64,
    #[serde(default = "default_b1_max_ut")]
    b1_max_ut: f64,
    #[serde(default)]
    start: Option<String>,
    points: Vec<PulsePointSpec>,
    #[serde(default)]
    penalties: PenaltyConfig,
    #[serde(default)]
    optimizer: OptimConfig,
}

fn default_b1_max_ut() -> f64 {
    20.0
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum EventSpec {
    Rf {
        #[serde(default)]
        duration_ms: Option<f64>,
        #[serde(default)]
        flip_deg: Option<f64>,
        #[serde(default)]
        dt_us: Option<f64>,
        #[serde(default)]
        b1_ut: Option<Vec<[f64; 2]>>,
        #[serde(default = "default_one")]
        scale: f64,
        #[serde(default)]
        phase_rad: f64,
        #[serde(default)]
        freq_hz: f64,
        #[serde(default)]
        grad_hz_per_m: [f64; 3],
        #[serde(default)]
        #[serde(rename = "use")]
        use_: Option<String>,
    },
    Free {
        duration_ms: f64,
        #[serde(default)]
        moment_cycles_per_m: [f64; 3],
    },
    Readout {
        #[serde(default)]
        phase_rad: f64,
        #[serde(default)]
        demod_k: [f64; 3],
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SequenceSpec {
    #[serde(default)]
    pulseq_file: Option<PathBuf>,
    #[serde(default)]
    events: Vec<EventSpec>,
    #[serde(default)]
    voxel_mm: Option<[f64; 3]>,
    params: Vec<ParamSpec>,
    tissues: Vec<TissueRef>,
    #[serde(default)]
    one_pool: bool,
    #[serde(default)]
    lineshape: Lineshape,
    #[serde(default)]
    t2b_us: Option<f64>,
    #[serde(default)]
    bound_offset_ppm: Option<f64>,
    #[serde(default)]
    cycles: Option<usize>,
    /// Places in the voxel. Without it as many as the gradients of the sequence need.
    #[serde(default)]
    spins: Option<usize>,
    /// Frequencies per place for the spread of T2*. Without it as many as the tissues need.
    #[serde(default)]
    t2star_points: Option<usize>,
    /// One voxel with nothing around it, or as many as an excited slice takes (`file`).
    #[serde(default)]
    object: ObjectSpec,
    #[serde(default)]
    fields: Vec<FieldPoint>,
    objective: SequenceObjective,
    #[serde(default)]
    penalties: PenaltyConfig,
    #[serde(default)]
    optimizer: OptimConfig,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ObjectSpec {
    #[default]
    File,
    Voxel,
}

/// Places for a sequence with gradients, and frequencies per place for a tissue with T2* < T2.
const SPINS: usize = 512;
const T2STAR_POINTS: usize = 8;

fn parse_rf_use(s: Option<&str>) -> Result<seq::RfUse, Error> {
    Ok(match s.unwrap_or("other") {
        "excitation" | "e" => seq::RfUse::Excitation,
        "refocusing" | "r" => seq::RfUse::Refocusing,
        "inversion" | "i" => seq::RfUse::Inversion,
        "saturation" | "s" => seq::RfUse::Saturation,
        "preparation" | "p" => seq::RfUse::Preparation,
        "undefined" | "u" => seq::RfUse::Undefined,
        "other" | "o" => seq::RfUse::Other,
        other => return Err(Kind::Usage.error(format!("unknown use '{other}' of an rf event"))),
    })
}

fn build_pulse_problem(
    spec: &PulseSpec,
    table: &std::collections::BTreeMap<String, tissue::Tissue>,
    field_t: f64,
) -> Result<(PulseProblem, Vec<f64>, String), Error> {
    if !(spec.dt_us.is_finite() && spec.dt_us > 0.0) || spec.b1_ut.is_empty() {
        return Err(Kind::Usage.error("pulse requires positive dt_us and non-empty b1_ut"));
    }
    if spec.points.is_empty() {
        return Err(Kind::Usage.error("pulse requires at least one target point"));
    }
    if !spec.b1_max_ut.is_finite() || spec.b1_max_ut <= 0.0 {
        return Err(Kind::Usage.error("b1_max_ut must be positive and finite"));
    }
    if spec.points.iter().any(|p| !p.weight.is_finite() || p.weight < 0.0) {
        return Err(Kind::Usage.error("target point weights must be finite and non-negative"));
    }
    let (tname, tissue) = resolve_tissue(
        &spec.tissue,
        table,
        spec.one_pool,
        spec.lineshape,
        spec.t2b_us,
        spec.bound_offset_ppm,
        field_t,
    )?;
    let initial: State6 = match spec.start.as_deref().unwrap_or("z") {
        "z" => REST6,
        "x" => [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "y" => [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        other => return Err(Kind::Usage.error(format!("unknown start axis '{other}'"))),
    };
    let w_sum: f64 = spec.points.iter().map(|p| p.weight).sum();
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(Kind::Usage.error("target point weights must sum to a positive number"));
    }
    let points = spec
        .points
        .iter()
        .map(|p| PulsePoint {
            b1_scale: p.b1,
            b0_hz: p.b0_hz,
            pos_m: p.pos_m,
            weight: p.weight / w_sum,
            target: p.target,
        })
        .collect();
    let x0: Vec<f64> = spec.b1_ut.iter().flat_map(|c| [c[0], c[1]]).collect();
    let prob = PulseProblem {
        tissue,
        lineshape: spec.lineshape,
        initial,
        dt_s: spec.dt_us * 1e-6,
        n_samples: spec.b1_ut.len(),
        freq_hz: spec.freq_hz,
        grad_hz_per_m: spec.grad_hz_per_m,
        b1_max_ut: spec.b1_max_ut,
        points,
        penalties: spec.penalties,
    };
    Ok((prob, x0, tname))
}

fn build_sequence_problem(
    spec: &SequenceSpec,
    spec_dir: &Path,
    table: &std::collections::BTreeMap<String, tissue::Tissue>,
    field_t: f64,
) -> Result<SequenceProblem, Error> {
    let mut base = if let Some(ref ppath) = spec.pulseq_file {
        if !spec.events.is_empty() {
            return Err(Kind::Usage.error("sequence takes pulseq_file or events, not both"));
        }
        let resolved = if ppath.is_absolute() { ppath.clone() } else { spec_dir.join(ppath) };
        let text = read(&resolved)?;
        let given = Given {
            voxel: spec.voxel_mm.map(|v| v.map(|x| x * 1e-3)),
            object: match spec.object {
                ObjectSpec::File => Object::File,
                ObjectSpec::Voxel => Object::Voxel,
            },
            ..Given::default()
        };
        let parsed = parse_given(&text, field_t, &given).map_err(|e| in_file(&resolved, e))?;
        DiffSequence::from_pulseq(&parsed)?
    } else {
        if spec.events.is_empty() {
            return Err(Kind::Usage.error("sequence requires either pulseq_file or events"));
        }
        let mut events = Vec::with_capacity(spec.events.len());
        for ev in &spec.events {
            match ev {
                EventSpec::Rf {
                    duration_ms,
                    flip_deg,
                    dt_us,
                    b1_ut,
                    scale,
                    phase_rad,
                    freq_hz,
                    grad_hz_per_m,
                    use_,
                } => {
                    let rf = if let Some(samples) = b1_ut {
                        if duration_ms.is_some() || flip_deg.is_some() || samples.is_empty() {
                            return Err(Kind::Usage.error(
                                "rf event takes samples in b1_ut with dt_us, or duration_ms with \
                                 flip_deg",
                            ));
                        }
                        let dt = dt_us.ok_or_else(|| {
                            Kind::Usage.error("rf event with b1_ut requires dt_us")
                        })? * 1e-6;
                        pulse::Rf {
                            dt,
                            b1: samples.iter().map(|c| (c[0] * 1e-6, c[1] * 1e-6)).collect(),
                        }
                    } else {
                        if dt_us.is_some() {
                            return Err(Kind::Usage.error("rf event with dt_us requires b1_ut"));
                        }
                        let dur = duration_ms.ok_or_else(|| {
                            Kind::Usage.error("rf event requires duration_ms or b1_ut")
                        })? * 1e-3;
                        let flip = flip_deg.unwrap_or(90.0);
                        pulse::block(dur, flip)
                    };
                    events.push(DiffEvent::Rf(RfEventDiff {
                        rf,
                        scale: *scale,
                        phase_rad: *phase_rad,
                        freq_hz: *freq_hz,
                        grad_hz_per_m: *grad_hz_per_m,
                        use_: parse_rf_use(use_.as_deref())?,
                    }));
                }
                EventSpec::Free { duration_ms, moment_cycles_per_m } => {
                    events.push(DiffEvent::Free(FreeEvent {
                        duration_s: duration_ms * 1e-3,
                        moment_cycles_per_m: *moment_cycles_per_m,
                    }));
                }
                EventSpec::Readout { phase_rad, demod_k } => {
                    events.push(DiffEvent::Readout(ReadoutEvent {
                        phase_rad: *phase_rad,
                        demod_k: *demod_k,
                    }));
                }
            }
        }
        DiffSequence::new(events)
    };
    if let Some(v) = spec.voxel_mm {
        base.voxel_m = [v[0] * 1e-3, v[1] * 1e-3, v[2] * 1e-3];
    }

    let tissues: Vec<(String, tissue::Tissue)> = spec
        .tissues
        .iter()
        .map(|t| {
            resolve_tissue(
                t,
                table,
                spec.one_pool,
                spec.lineshape,
                spec.t2b_us,
                spec.bound_offset_ppm,
                field_t,
            )
        })
        .collect::<Result<_, _>>()?;
    if tissues.is_empty() {
        return Err(Kind::Usage.error("sequence requires at least one tissue"));
    }
    for (i, (name, _)) in tissues.iter().enumerate() {
        if tissues[..i].iter().any(|(other, _)| other == name) {
            return Err(Kind::Usage.error(format!("two tissues are called '{name}'")));
        }
    }
    if spec.penalties.duty_tr_s != PenaltyConfig::default().duty_tr_s {
        return Err(Kind::Usage.error("duty_tr_s has no effect on a sequence: it has its own TR"));
    }

    let raw_fields = if spec.fields.is_empty() {
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }]
    } else {
        spec.fields.clone()
    };
    let w_sum: f64 = raw_fields.iter().map(|f| f.weight).sum();
    if raw_fields.iter().any(|f| !f.weight.is_finite() || f.weight < 0.0)
        || !w_sum.is_finite()
        || w_sum <= 0.0
    {
        return Err(Kind::Usage.error("field weights must be finite, non-negative, and sum > 0"));
    }
    let fields: Vec<FieldPoint> = raw_fields
        .into_iter()
        .map(|f| FieldPoint { b1: f.b1, b0_hz: f.b0_hz, weight: f.weight / w_sum })
        .collect();

    let sim = SimConfig {
        spins: spec.spins.unwrap_or(if base.depends_on_place() { SPINS } else { 1 }),
        t2star_points: spec.t2star_points.unwrap_or({
            let spread = tissues.iter().any(|(_, t)| t.t2star < t.t2 * (1.0 - 1e-9));
            if spread { T2STAR_POINTS } else { 1 }
        }),
        cycles: spec.cycles,
        lineshape: spec.lineshape,
        b1_scale: 1.0,
        b0_hz: 0.0,
    };

    let prob = SequenceProblem::new(
        base,
        spec.params.clone(),
        tissues,
        fields,
        sim,
        spec.objective.clone(),
        spec.penalties,
    );
    prob.validate()?;
    Ok(prob)
}

/// Finite-difference check of an `Objective` at `x` with step `eps`: central differences, or
/// one-sided ones of the same order where a bound leaves no room.
fn check_finite_diff<O: Objective>(
    obj: &O,
    x: &[f64],
    ev: &ObjectiveEval,
    eps: f64,
) -> Result<Value, Error> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Kind::Usage.error("--fd-eps must be positive and finite"));
    }
    let bounds = obj.bounds();
    let mut x_pert = x.to_vec();
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut fd_grad = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let orig = x[i];
        let h = eps * (1.0 + orig.abs());
        let mut at = |to: f64| -> Result<f64, Error> {
            x_pert[i] = to;
            let loss = obj.evaluate(&x_pert)?.loss;
            x_pert[i] = orig;
            Ok(loss)
        };
        let (lo, hi) = bounds[i];
        let side = match (orig - h < lo, orig + h > hi) {
            (true, false) => h,
            (false, true) => -h,
            _ => 0.0,
        };
        let fd = if side == 0.0 {
            (at(orig + h)? - at(orig - h)?) / (2.0 * h)
        } else {
            (4.0 * at(orig + side)? - at(orig + 2.0 * side)? - 3.0 * ev.loss) / (2.0 * side)
        };
        if !fd.is_finite() || !ev.grad[i].is_finite() {
            return Err(Kind::Refused.error(format!(
                "the gradient check of parameter {i} is not finite; try another --fd-eps"
            )));
        }
        fd_grad.push(fd);
        let abs_err = (ev.grad[i] - fd).abs();
        let rel_err = abs_err / (1.0 + ev.grad[i].abs().max(fd.abs()));
        max_abs = max_abs.max(abs_err);
        max_rel = max_rel.max(rel_err);
    }
    Ok(json!({
        "eps": eps,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "fd_grad": fd_grad,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PtxVoxelSpec {
    #[serde(default)]
    xyz_m: [f64; 3],
    #[serde(default)]
    b0_hz: f64,
    hz_per_volt: Vec<[f64; 2]>,
    #[serde(default = "default_one")]
    weight: f64,
    #[serde(default = "default_flip_90")]
    target_flip_deg: f64,
    #[serde(default = "default_target_y")]
    target_state: [f64; 3],
}

fn default_flip_90() -> f64 {
    90.0
}
fn default_target_y() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PtxSpec {
    tissue: TissueRef,
    #[serde(default)]
    one_pool: bool,
    #[serde(default)]
    lineshape: Lineshape,
    #[serde(default)]
    t2b_us: Option<f64>,
    #[serde(default)]
    bound_offset_ppm: Option<f64>,
    #[serde(default)]
    initial: Option<State6>,
    channels: usize,
    dt_us: f64,
    /// Initial complex voltage drive `[sample][channel] = [re, im]` in volts.
    initial_volts: Vec<Vec<[f64; 2]>>,
    /// Optional 3D gradient waveform per sample in T/m.
    #[serde(default)]
    gradient_t_m: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    optimize_gradient: bool,
    voxels: Vec<PtxVoxelSpec>,
    #[serde(default)]
    objective: PtxObjective,
    #[serde(default)]
    penalties: PtxPenalties,
    /// Optional path to a VOP JSON file (`VopModel`), relative to the spec file.
    #[serde(default)]
    vops_file: Option<String>,
    /// Optional inline VOP model (`VopModel`).
    #[serde(default)]
    vops: Option<VopModel>,
    #[serde(default)]
    optimizer: OptimConfig,
}

fn build_ptx_problem(
    ps: &PtxSpec,
    spec_dir: &Path,
    table: &std::collections::BTreeMap<String, tissue::Tissue>,
    field_t: f64,
) -> Result<(PtxPulseProblem, Vec<f64>, String), Error> {
    if ps.channels == 0 || ps.channels > 16 {
        return Err(Kind::Usage.error("pTx channels must be between 1 and 16"));
    }
    let (tname, t) = resolve_tissue(
        &ps.tissue,
        table,
        ps.one_pool,
        ps.lineshape,
        ps.t2b_us,
        ps.bound_offset_ppm,
        field_t,
    )?;
    let samples = ps.initial_volts.len();
    if samples == 0 {
        return Err(Kind::Usage.error("initial_volts must have at least one time sample"));
    }
    let rf_dim = samples
        .checked_mul(ps.channels)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Kind::Usage.error("pTx problem dimensions overflow"))?;
    let grad_dim = if ps.optimize_gradient {
        samples
            .checked_mul(3)
            .ok_or_else(|| Kind::Usage.error("pTx gradient dimensions overflow"))?
    } else {
        0
    };
    let total_dim = rf_dim
        .checked_add(grad_dim)
        .ok_or_else(|| Kind::Usage.error("pTx parameter count overflow"))?;
    let mut x0 = Vec::with_capacity(total_dim);
    for (j, row) in ps.initial_volts.iter().enumerate() {
        if row.len() != ps.channels {
            return Err(Kind::Usage.error(format!(
                "initial_volts[{j}] has {} channels, expected {}",
                row.len(),
                ps.channels
            )));
        }
        for &[r, i] in row {
            x0.push(r);
            x0.push(i);
        }
    }
    if ps.optimize_gradient {
        if let Some(gs) = &ps.gradient_t_m {
            if gs.len() != samples {
                return Err(Kind::Usage.error("gradient_t_m length must match initial_volts"));
            }
            for &[gx, gy, gz] in gs {
                x0.push(gx * 1e3);
                x0.push(gy * 1e3);
                x0.push(gz * 1e3);
            }
        } else {
            x0.resize(x0.len() + 3 * samples, 0.0);
        }
    }
    if ps.vops.is_some() && ps.vops_file.is_some() {
        return Err(Kind::Usage.error("give vops or vops_file, not both"));
    }
    let vop_loaded = if let Some(path_str) = &ps.vops_file {
        let p = Path::new(path_str);
        let full = if p.is_absolute() { p.to_path_buf() } else { spec_dir.join(p) };
        let txt = read(&full)?;
        let vm: VopModel = serde_json::from_str(&txt)
            .map_err(|e| in_file(&full, Kind::File.error(e.to_string())))?;
        Some(vm)
    } else {
        ps.vops.clone()
    };
    let voxels: Vec<PtxVoxel> = ps
        .voxels
        .iter()
        .map(|v| PtxVoxel {
            xyz_m: v.xyz_m,
            b0_hz: v.b0_hz,
            hz_per_volt: v.hz_per_volt.clone(),
            weight: v.weight,
            target_flip_deg: v.target_flip_deg,
            target_state: v.target_state,
        })
        .collect();
    let prob = PtxPulseProblem::new(PtxConfig {
        tissue: t.pools,
        lineshape: ps.lineshape,
        initial: ps.initial.unwrap_or(REST6),
        channels: ps.channels,
        samples,
        dt_s: ps.dt_us * 1e-6,
        voxels,
        objective: ps.objective,
        penalties: ps.penalties.clone(),
        fixed_gradient_t_m: if ps.optimize_gradient { None } else { ps.gradient_t_m.clone() },
        optimize_gradient: ps.optimize_gradient,
        vop_model: vop_loaded.as_ref(),
    })?;
    Ok((prob, x0, tname))
}

#[derive(Serialize)]
struct StateReport {
    water: [f64; 3],
    bound_z: f64,
}

#[derive(Serialize)]
struct TissueSignalReport {
    signal: Vec<[f64; 2]>,
    mz: Vec<f64>,
    bz: Vec<f64>,
}

#[derive(Serialize)]
struct FieldSignalReport {
    b1: f64,
    b0_hz: f64,
    tissues: BTreeMap<String, TissueSignalReport>,
}

#[derive(Serialize)]
struct GradParamReport {
    name: String,
    value: f64,
    grad: f64,
}

#[derive(Serialize)]
struct OptParamReport {
    name: String,
    value: f64,
    lower: f64,
    upper: f64,
}

#[derive(Serialize)]
struct PulseExport {
    name: &'static str,
    dt_us: f64,
    freq_hz: f64,
    b1_ut: Vec<[f64; 2]>,
}

#[derive(Serialize)]
struct PtxPulseExport {
    name: &'static str,
    channels: usize,
    dt_us: f64,
    volts: Vec<Vec<[f64; 2]>>,
    gradient_t_m: Option<Vec<[f64; 3]>>,
}

fn format_states(states: &[State6]) -> Vec<StateReport> {
    states.iter().map(|s| StateReport { water: [s[0], s[1], s[2]], bound_z: s[5] }).collect()
}

fn format_field_signals(
    prob: &SequenceProblem,
    sigs: &[Vec<vlab::autodiff::sequence::SequenceEval>],
) -> Vec<FieldSignalReport> {
    prob.fields
        .iter()
        .enumerate()
        .map(|(fi, fp)| {
            let tissues = prob
                .tissues
                .iter()
                .enumerate()
                .map(|(ti, (name, _))| {
                    let s = &sigs[fi][ti];
                    (
                        name.clone(),
                        TissueSignalReport {
                            signal: s.signals.iter().map(|&(r, i)| [r, i]).collect(),
                            mz: s.mz.clone(),
                            bz: s.bz.clone(),
                        },
                    )
                })
                .collect();
            FieldSignalReport { b1: fp.b1, b0_hz: fp.b0_hz, tissues }
        })
        .collect()
}

fn format_ptx_volts(prob: &PtxPulseProblem, x: &[f64]) -> Vec<Vec<[f64; 2]>> {
    let flat = prob.volts_from_x(x);
    (0..prob.samples).map(|j| flat[j * prob.channels..(j + 1) * prob.channels].to_vec()).collect()
}

fn needs_tissue_table(spec: &Spec) -> bool {
    match spec {
        Spec::Pulse(ps) => matches!(ps.tissue, TissueRef::Name(_)),
        Spec::Ptx(ps) => matches!(ps.tissue, TissueRef::Name(_)),
        Spec::Sequence(ss) => ss.tissues.iter().any(|t| matches!(t, TissueRef::Name(_))),
        Spec::ImageBloch(_) => false,
    }
}

pub(crate) fn run_grad(a: &GradArgs) -> Result<Value, Error> {
    let file = a.file.as_path();
    let text = read(file)?;
    let spec: Spec =
        serde_json::from_str(&text).map_err(|e| in_file(file, Kind::File.error(e.to_string())))?;
    let table = if needs_tissue_table(&spec) {
        tissue::load(&a.input)?
    } else {
        std::collections::BTreeMap::new()
    };
    let spec_dir = file.parent().unwrap_or_else(|| Path::new("."));

    if a.metal && !matches!(spec, Spec::Pulse(_)) {
        return Err(Kind::Refused.error(
            "Metal GPU `vlab grad --metal` currently covers `mode: pulse`; omit --metal for other modes",
        ));
    }

    match spec {
        Spec::Pulse(ps) => {
            let (prob, x0, tname) = build_pulse_problem(&ps, &table, a.field)?;
            if a.metal {
                let rf = prob.rf_from_x(&x0);
                let w_sum: f64 = prob.points.iter().map(|p| p.weight).sum::<f64>().max(1e-30);
                let mut gpu_pts = Vec::with_capacity(prob.points.len());
                for pt in &prob.points {
                    let target_m = match pt.target {
                        vlab::autodiff::PulseObjective::State { water, .. } => water,
                        _ => {
                            return Err(Kind::Refused.error(
                                "Metal `vlab grad --metal` requires State vector targets; omit --metal",
                            ));
                        }
                    };
                    let b0_eff = pt.b0_hz + prob.grad_hz_per_m * pt.pos_m - prob.freq_hz;
                    gpu_pts.push(vlab::autodiff::GpuBlochPoint {
                        b1_scale: pt.b1_scale,
                        b0_hz: b0_eff,
                        weight: pt.weight / w_sum,
                        target_m,
                    });
                }
                let (loss, grad_t) = if prob.tissue.pools.has_bound() {
                    vlab::autodiff::autodiff_mt2_vjp_gpu(
                        &rf.b1,
                        rf.dt,
                        &prob.tissue.pools,
                        prob.lineshape,
                        &gpu_pts,
                    )?
                } else {
                    vlab::autodiff::autodiff_bloch_vjp_gpu(
                        &rf.b1,
                        rf.dt,
                        prob.tissue.t1,
                        prob.tissue.t2,
                        &gpu_pts,
                    )?
                };
                // Convert dL/dB1_T -> dL/dB1_uT (multiply by 1e-6).
                let grad_ut: Vec<[f64; 2]> =
                    grad_t.into_iter().map(|(gx, gy)| [gx * 1e-6, gy * 1e-6]).collect();
                return Ok(json!({
                    "vlab": env!("CARGO_PKG_VERSION"),
                    "mode": "pulse",
                    "backend": "metal_f32",
                    "tissue": tname,
                    "lineshape": ps.lineshape,
                    "loss": loss,
                    "grad_b1_ut": grad_ut,
                }));
            }
            let ev = prob.evaluate(&x0)?;
            let states = prob.states_at(&x0);
            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "pulse",
                "tissue": tname,
                "lineshape": ps.lineshape,
                "loss": ev.loss,
                "objective": ev.objective,
                "penalty": ev.penalty,
                "grad_b1_ut": ev.grad.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect::<Vec<_>>(),
                "states": format_states(&states),
            });
            if a.check_grad {
                out["grad_check"] = check_finite_diff(&prob, &x0, &ev, a.fd_eps)?;
            }
            Ok(out)
        }
        Spec::Sequence(ss) => {
            let prob = build_sequence_problem(&ss, spec_dir, &table, a.field)?;
            let x0 = prob.initial_x()?;
            let theta0 = prob.theta_from_x(&x0);
            let (ev_phys, sigs) = prob.evaluate_physical(&theta0)?;
            let params_out: Vec<GradParamReport> = prob
                .params
                .iter()
                .zip(&theta0)
                .zip(&ev_phys.grad)
                .map(|((p, &value), &grad)| GradParamReport { name: p.name.clone(), value, grad })
                .collect();
            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "sequence",
                "steady_state": ss.cycles.is_none(),
                "lineshape": ss.lineshape,
                "loss": ev_phys.loss,
                "objective": ev_phys.objective,
                "penalty": ev_phys.penalty,
                "cycle_duration_s": prob.base.duration_s(),
                "rf_energy_ut2_s": prob.base.rf_energy_t2_s() * 1e12,
                "parameters": params_out,
                "fields": format_field_signals(&prob, &sigs),
                "warnings": prob.warnings(),
            });
            if a.check_grad {
                let ev_scaled = vlab::autodiff::ObjectiveEval {
                    loss: ev_phys.loss,
                    objective: ev_phys.objective,
                    penalty: ev_phys.penalty,
                    grad: ev_phys.grad.iter().zip(&prob.scales).map(|(&g, &s)| g * s).collect(),
                };
                out["grad_check"] = check_finite_diff(&prob, &x0, &ev_scaled, a.fd_eps)?;
            }
            Ok(out)
        }
        Spec::Ptx(ps) => {
            let (prob, x0, tname) = build_ptx_problem(&ps, spec_dir, &table, a.field)?;
            let ev = prob.evaluate(&x0)?;
            let states = prob.states_at(&x0);
            let sar = prob.sar_summary(&x0);
            let grad_volts: Vec<Vec<[f64; 2]>> = (0..prob.samples)
                .map(|j| {
                    let base = 2 * j * prob.channels;
                    (0..prob.channels)
                        .map(|c| [ev.grad[base + 2 * c], ev.grad[base + 2 * c + 1]])
                        .collect()
                })
                .collect();
            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "ptx",
                "tissue": tname,
                "lineshape": ps.lineshape,
                "channels": prob.channels,
                "loss": ev.loss,
                "objective": ev.objective,
                "penalty": ev.penalty,
                "sar": sar,
                "grad_volts": grad_volts,
                "states": format_states(&states),
            });
            if prob.optimize_gradient {
                let waveform = ev.grad[prob.rf_dim()..].as_chunks::<3>().0;
                out["grad_gradient_mt_per_m"] = json!(waveform);
            }
            if a.check_grad {
                out["grad_check"] = check_finite_diff(&prob, &x0, &ev, a.fd_eps)?;
            }
            Ok(out)
        }
        Spec::ImageBloch(ib) => {
            let (parsed, phantom, settings, controls) =
                load_image_bloch_inputs(&ib, spec_dir, a.field)?;
            if let Some(bar) = &ib.bar_kspace {
                let opts = ImageBlochVjpOptions {
                    want_rf_wave: ib.want_rf_wave,
                    want_phantom_grad: ib.want_phantom_grad,
                };
                let ev = image_bloch_forward_vjp_with_options(
                    &parsed,
                    &phantom,
                    &settings,
                    ib.gradient_model.as_ref(),
                    &controls,
                    bar,
                    opts,
                )?;
                let mut proj = 0.0_f64;
                for (rk, rb) in ev.kspace.iter().zip(bar) {
                    for (&k, &b) in rk.iter().zip(rb) {
                        proj += k[0] * b[0] + k[1] * b[1];
                    }
                }
                let mut out = json!({
                    "vlab": env!("CARGO_PKG_VERSION"),
                    "mode": "image_bloch",
                    "loss": proj,
                    "kspace": ev.kspace,
                    "grad_rf": ev.grad_rf,
                    "grad_block_dt_s": ev.grad_block_dt_s,
                    "grad_grad_scale": ev.grad_grad_scale,
                });
                if ib.want_rf_wave {
                    out["grad_rf_wave"] = json!(ev.grad_rf_wave);
                }
                if ib.want_phantom_grad {
                    out["grad_m0"] = json!(ev.grad_m0);
                    out["grad_b0_hz"] = json!(ev.grad_b0_hz);
                    out["grad_b1_rel"] = json!(ev.grad_b1_rel);
                }
                if a.check_grad {
                    let case = ImageBlochCase {
                        seq: parsed,
                        phantom,
                        controls,
                        settings: &settings,
                        girf: ib.gradient_model.as_ref(),
                        bar,
                    };
                    out["grad_check"] = check_image_bloch(&case, &ev, a.fd_eps)?;
                }
                Ok(out)
            } else if let Some(target) = &ib.target_kspace {
                let n_rf = parsed.rf.len();
                let lower = ib.lower.clone().unwrap_or_else(|| {
                    (0..n_rf).flat_map(|_| [0.05, -std::f64::consts::PI]).collect()
                });
                let upper = ib.upper.clone().unwrap_or_else(|| {
                    (0..n_rf).flat_map(|_| [4.0, std::f64::consts::PI]).collect()
                });
                let prob = ImageBlochProblem {
                    seq: &parsed,
                    phantom: &phantom,
                    settings,
                    girf: ib.gradient_model.as_ref(),
                    fixed: controls.clone(),
                    target_kspace: target.clone(),
                    lower,
                    upper,
                };
                let x0: Vec<f64> = controls.rf.iter().flat_map(|&[s, p]| [s, p]).collect();
                let ev = prob.evaluate(&x0)?;
                let grad_rf: Vec<[f64; 2]> =
                    ev.grad.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect();
                let mut out = json!({
                    "vlab": env!("CARGO_PKG_VERSION"),
                    "mode": "image_bloch",
                    "loss": ev.loss,
                    "objective": ev.objective,
                    "penalty": ev.penalty,
                    "grad_rf": grad_rf,
                });
                if a.check_grad {
                    out["grad_check"] = check_finite_diff(&prob, &x0, &ev, a.fd_eps)?;
                }
                Ok(out)
            } else {
                Err(Kind::Usage.error(
                    "mode image_bloch requires either bar_kspace or target_kspace for vlab grad",
                ))
            }
        }
    }
}

pub(crate) fn run_optimize(a: &OptimizeArgs) -> Result<Value, Error> {
    let file = a.file.as_path();
    let text = read(file)?;
    let spec: Spec =
        serde_json::from_str(&text).map_err(|e| in_file(file, Kind::File.error(e.to_string())))?;
    let table = if needs_tissue_table(&spec) {
        tissue::load(&a.input)?
    } else {
        std::collections::BTreeMap::new()
    };
    let spec_dir = file.parent().unwrap_or_else(|| Path::new("."));

    match spec {
        Spec::Pulse(ps) => {
            if a.out_seq.is_some() {
                return Err(Kind::Usage.error("--out-seq needs mode sequence or ptx"));
            }
            let (prob, x0, tname) = build_pulse_problem(&ps, &table, a.field)?;
            let res = optimize(&prob, &x0, &ps.optimizer)?;
            let b1_ut: Vec<[f64; 2]> =
                res.x.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect();
            let states = prob.states_at(&res.x);
            let rf = prob.rf_from_x(&res.x);
            let energy_ut2_s = rf.energy() * 1e12;
            let peak_ut = rf.peak() * 1e6;

            let pulse_export = PulseExport {
                name: "vlab_optimized_pulse",
                dt_us: ps.dt_us,
                freq_hz: ps.freq_hz,
                b1_ut,
            };
            if let Some(path) = &a.out_pulse {
                let text = serde_json::to_string_pretty(&pulse_export)
                    .map_err(|e| Kind::File.error(e.to_string()))?;
                fs::write(path, text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }

            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "pulse",
                "tissue": tname,
                "lineshape": ps.lineshape,
                "method": ps.optimizer.method,
                "initial_loss": res.initial_loss,
                "final_loss": res.final_loss,
                "final_objective": res.final_objective,
                "final_penalty": res.final_penalty,
                "iterations": res.iterations,
                "evaluations": res.evaluations,
                "converged": res.converged,
                "stop_reason": res.stop_reason,
                "warnings": res.warnings,
                "peak_b1_ut": peak_ut,
                "energy_ut2_s": energy_ut2_s,
                "states": format_states(&states),
                "pulse": pulse_export,
                "history": res.history,
            }))
        }
        Spec::Sequence(ss) => {
            if a.out_pulse.is_some() {
                return Err(Kind::Usage.error("--out-pulse needs mode pulse or ptx"));
            }
            let prob = build_sequence_problem(&ss, spec_dir, &table, a.field)?;
            let x0 = prob.initial_x()?;
            let res = optimize(&prob, &x0, &ss.optimizer)?;
            let theta_opt = prob.theta_from_x(&res.x);
            let seq_opt = prob.sequence_at(&res.x)?;
            let (_, sigs) = prob.evaluate_physical(&theta_opt)?;
            // The longest wait may have changed.
            let mut warnings = res.warnings;
            let prob_opt = SequenceProblem { base: seq_opt.clone(), ..prob.clone() };
            warnings.extend(prob_opt.warnings());

            let pulseq_text = if a.out_seq.is_some() || a.verify_with_signal {
                Some(seq_opt.to_pulseq_text()?)
            } else {
                None
            };
            if let (Some(path), Some(text)) = (&a.out_seq, &pulseq_text) {
                fs::write(path, text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }

            let verification = if let Some(text) =
                pulseq_text.as_deref().filter(|_| a.verify_with_signal)
            {
                let parsed = vlab::seq::parse(text, a.field)?;
                let safety_rep = vlab::safety::check(&parsed, &vlab::safety::Coil::default());
                let prog = vlab::signal::Program::new(&parsed)?;
                let mut max_gap = 0.0_f64;
                for (fi, fp) in prob.fields.iter().enumerate() {
                    for (ti, (_, tis)) in prob.tissues.iter().enumerate() {
                        let set = vlab::signal::Settings {
                            b1: fp.b1,
                            b0: fp.b0_hz,
                            cycles: ss.cycles,
                            lineshape: ss.lineshape,
                            ..Default::default()
                        };
                        let truth = vlab::measure::measure(&prog, tis, &set, None)?;
                        for (sur, tr_s) in sigs[fi][ti].signals.iter().zip(&truth.signal.transverse)
                        {
                            let s_mag = sur.0.hypot(sur.1);
                            let t_mag = (tr_s.0 * tis.m0).hypot(tr_s.1 * tis.m0);
                            max_gap = max_gap.max((s_mag - t_mag).abs());
                        }
                    }
                }
                Some(json!({
                    "safety_verdict": safety_rep.verdict,
                    "safety_reasons": safety_rep.reasons,
                    "max_signal_magnitude_gap": max_gap,
                }))
            } else {
                None
            };

            let params_out: Vec<OptParamReport> = prob
                .params
                .iter()
                .zip(&theta_opt)
                .map(|(p, &value)| OptParamReport {
                    name: p.name.clone(),
                    value,
                    lower: p.lower,
                    upper: p.upper,
                })
                .collect();

            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "sequence",
                "steady_state": ss.cycles.is_none(),
                "lineshape": ss.lineshape,
                "method": ss.optimizer.method,
                "initial_loss": res.initial_loss,
                "final_loss": res.final_loss,
                "final_objective": res.final_objective,
                "final_penalty": res.final_penalty,
                "iterations": res.iterations,
                "evaluations": res.evaluations,
                "converged": res.converged,
                "stop_reason": res.stop_reason,
                "warnings": warnings,
                "cycle_duration_s": seq_opt.duration_s(),
                "rf_energy_ut2_s": seq_opt.rf_energy_t2_s() * 1e12,
                "mean_sar_w_per_kg": seq_opt.mean_sar_w_per_kg(ss.penalties.sar_factor),
                "parameters": params_out,
                "fields": format_field_signals(&prob, &sigs),
                "history": res.history,
            });
            if let Some(v) = verification {
                out["verification"] = v;
            }
            Ok(out)
        }
        Spec::Ptx(ps) => {
            let (prob, x0, tname) = build_ptx_problem(&ps, spec_dir, &table, a.field)?;
            if a.out_seq.is_some() && prob.channels != 8 {
                return Err(Kind::Usage.error("--out-seq needs eight channels"));
            }
            let res = optimize(&prob, &x0, &ps.optimizer)?;
            let states = prob.states_at(&res.x);
            let sar = prob.sar_summary(&res.x);
            let pulse_export = PtxPulseExport {
                name: "vlab_optimized_ptx_pulse",
                channels: prob.channels,
                dt_us: ps.dt_us,
                volts: format_ptx_volts(&prob, &res.x),
                gradient_t_m: prob.gradient_from_x(&res.x),
            };
            if let Some(path) = &a.out_pulse {
                let text = serde_json::to_string_pretty(&pulse_export)
                    .map_err(|e| Kind::File.error(e.to_string()))?;
                fs::write(path, text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }
            if let Some(path) = &a.out_seq {
                let seq_text = prob.to_pulseq_15(&res.x, 1.0)?;
                fs::write(path, seq_text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "ptx",
                "tissue": tname,
                "lineshape": ps.lineshape,
                "channels": prob.channels,
                "method": ps.optimizer.method,
                "initial_loss": res.initial_loss,
                "final_loss": res.final_loss,
                "final_objective": res.final_objective,
                "final_penalty": res.final_penalty,
                "iterations": res.iterations,
                "evaluations": res.evaluations,
                "converged": res.converged,
                "stop_reason": res.stop_reason,
                "warnings": res.warnings,
                "sar": sar,
                "states": format_states(&states),
                "pulse": pulse_export,
                "history": res.history,
            }))
        }
        Spec::ImageBloch(ib) => {
            if a.out_pulse.is_some() || a.out_seq.is_some() {
                return Err(Kind::Usage
                    .error("--out-pulse and --out-seq are not supported for mode image_bloch"));
            }
            let target = ib.target_kspace.clone().ok_or_else(|| {
                Kind::Usage.error("mode image_bloch requires target_kspace for vlab optimize")
            })?;
            let (parsed, phantom, settings, controls) =
                load_image_bloch_inputs(&ib, spec_dir, a.field)?;
            let n_rf = parsed.rf.len();
            let lower = ib
                .lower
                .clone()
                .unwrap_or_else(|| (0..n_rf).flat_map(|_| [0.05, -std::f64::consts::PI]).collect());
            let upper = ib
                .upper
                .clone()
                .unwrap_or_else(|| (0..n_rf).flat_map(|_| [4.0, std::f64::consts::PI]).collect());
            let prob = ImageBlochProblem {
                seq: &parsed,
                phantom: &phantom,
                settings,
                girf: ib.gradient_model.as_ref(),
                fixed: controls.clone(),
                target_kspace: target,
                lower,
                upper,
            };
            let x0: Vec<f64> = controls.rf.iter().flat_map(|&[s, p]| [s, p]).collect();
            let res = optimize(&prob, &x0, &ib.optimizer)?;
            let rf_opt: Vec<[f64; 2]> =
                res.x.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect();
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "image_bloch",
                "method": ib.optimizer.method,
                "initial_loss": res.initial_loss,
                "final_loss": res.final_loss,
                "final_objective": res.final_objective,
                "final_penalty": res.final_penalty,
                "iterations": res.iterations,
                "evaluations": res.evaluations,
                "converged": res.converged,
                "stop_reason": res.stop_reason,
                "warnings": res.warnings,
                "rf": rf_opt,
                "history": res.history,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
    }

    fn input_csv() -> PathBuf {
        root().join("data/brain_7t.csv")
    }

    fn grad_args(file: PathBuf, check_grad: bool, fd_eps: f64) -> GradArgs {
        GradArgs { file, input: input_csv(), field: 7.0, check_grad, fd_eps, metal: false }
    }

    fn opt_args(
        file: PathBuf,
        out_pulse: Option<PathBuf>,
        out_seq: Option<PathBuf>,
    ) -> OptimizeArgs {
        OptimizeArgs {
            file,
            input: input_csv(),
            field: 7.0,
            out_pulse,
            out_seq,
            verify_with_signal: false,
        }
    }

    fn write_json(dir: &Path, name: &str, val: &Value) -> PathBuf {
        let p = dir.join(name);
        fs::write(&p, serde_json::to_string(val).unwrap()).unwrap();
        p
    }

    fn gre_spec() -> Value {
        json!({
            "mode": "sequence",
            "events": [
                {"type": "rf", "duration_ms": 0.5, "flip_deg": 30.0, "use": "excitation"},
                {"type": "free", "duration_ms": 4.0},
                {"type": "readout"},
                {"type": "free", "duration_ms": 20.0, "moment_cycles_per_m": [4000.0, 0.0, 0.0]}
            ],
            "params": [{"name": "s", "kind": "rf_scale", "event": 0, "lower": 0.1, "upper": 2.0}],
            "tissues": [{"name": "w", "t1_ms": 1200.0, "t2_ms": 50.0}],
            "objective": {"kind": "signal_max", "tissue": 0, "readout": 0},
            "optimizer": {"max_iters": 2}
        })
    }

    /// The check compared the RF pulses only, so an error in another derivative went unseen.
    #[test]
    fn grad_check_covers_every_control_of_an_image() {
        let dir = std::env::temp_dir().join(format!("vlab-image-check-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let tissue = json!({
            "m0": 1.0, "t1": 0.8, "t2": 0.08, "t2star": 0.08,
            "pools": {
                "bound_fraction": 0.0, "k_bound_to_water": 0.0, "r1_water": 1.25,
                "r1_bound": 1.25, "t2_water": 0.08, "t2_bound": 7e-5, "bound_freq_offset_hz": 0.0
            }
        });
        let mut spec = json!({
            "mode": "image_bloch",
            "pulseq_file": root().join("tests/seq/small.seq"),
            "phantom": {
                "dims": [2, 2, 1], "fov_m": [0.08, 0.08, 0.005], "tissues": [tissue],
                "m0": [1.0, 0.8, 0.6, 0.0], "tissue_idx": [0, 0, 0, 0],
                "diffusion_um2_ms": [1.0, 2.0, 0.5, 1.0]
            },
            "one_pool": true, "want_phantom_grad": true, "want_rf_wave": true, "dummies": 1
        });
        let ask = |spec: &Value| {
            let args = grad_args(write_json(&dir, "grad.json", spec), true, 1e-6);
            run_grad(&args)
        };
        let count = {
            let text = fs::read_to_string(root().join("tests/seq/small.seq")).unwrap();
            let seq = seq::parse(&text, 7.0).unwrap();
            seq.blocks.iter().filter_map(|b| b.adc).map(|a| seq.adc[a].samples).sum::<usize>()
        };
        spec["bar_kspace"] = json!(vec![vec![[0.5, -0.25]]; count]);
        let out = ask(&spec).unwrap();
        let check = &out["grad_check"];
        assert!(check["max_rel_err"].as_f64().unwrap() < 1e-5, "{check}");
        for kind in ["rf_scale", "rf_phase_rad", "block_dt_s", "grad_scale", "rf_wave", "m0"] {
            assert!(check["by_control"][kind]["checked"].as_u64().unwrap() > 0, "{kind}: {check}");
        }
        for kind in ["b0_hz", "b1_rel"] {
            assert_eq!(check["by_control"][kind]["checked"], 4, "{check}");
        }
        // With a gradient model the durations are left out, not guessed.
        spec["gradient_model"] = json!({
            "model": "parametric", "raster_s": null, "scale": [1.0, 1.0, 1.0],
            "delay_s": [1e-6, 0.0, 0.0], "lowpass_hz": [null, null, null],
            "eddy_linear": [{"from_axis": 0, "to_axis": 0, "amplitude": 0.02, "tau_s": 1e-3}],
            "eddy_b0": []
        });
        let out = ask(&spec).unwrap();
        assert_eq!(out["grad_block_dt_s"], json!([]));
        assert!(out["grad_check"]["max_rel_err"].as_f64().unwrap() < 1e-5, "{}", out["grad_check"]);
        fs::remove_dir_all(&dir).unwrap();
    }

    fn pulse_spec() -> Value {
        let b1 = vec![[3.0_f64, 1.0]; 8];
        json!({
            "mode": "pulse",
            "dt_us": 100.0,
            "b1_ut": b1,
            "tissue": {"t1_ms": 1200.0, "t2_ms": 50.0},
            "points": [{"target": {"kind": "mz", "water_z": 0.0}}],
            "optimizer": {"max_iters": 2}
        })
    }

    fn ptx_spec() -> Value {
        let init_v = vec![vec![[5.0_f64, 0.0], [3.0, 1.0]]; 4];
        json!({
            "mode": "ptx",
            "tissue": {"t1_ms": 1200.0, "t2_ms": 50.0},
            "channels": 2,
            "dt_us": 100.0,
            "initial_volts": init_v,
            "voxels": [{"xyz_m": [0.01, 0.02, 0.03], "hz_per_volt": [[5.0, 0.0], [4.0, 1.0]]}],
            "optimizer": {"max_iters": 2}
        })
    }

    fn merge(mut base: Value, patch: Value) -> Value {
        for (k, v) in patch.as_object().unwrap() {
            base[k] = v.clone();
        }
        base
    }

    #[test]
    fn migrated_grad_check_pulse_two_pool_mt_lorentz_and_super_lorentz() {
        let dir = tempfile::tempdir().unwrap();
        let n = 12_usize;
        let b1: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let x = -1.0 + 2.0 * (i as f64) / (n as f64 - 1.0);
                [6.0 * (1.5 * x).cos(), 4.0 * (1.2 * x).sin()]
            })
            .collect();
        for (lineshape, freq_hz, target) in [
            (
                "lorentz",
                0.0,
                json!({"kind": "mz", "water_z": -1.0, "bound_z": 1.0, "bound_weight": 0.5}),
            ),
            (
                "super-lorentz",
                2200.0,
                json!({"kind": "mz", "water_z": 1.0, "bound_z": 0.0, "bound_weight": 1.0}),
            ),
        ] {
            let spec = json!({
                "mode": "pulse",
                "tissue": "WM",
                "lineshape": lineshape,
                "dt_us": 100.0,
                "b1_ut": b1,
                "freq_hz": freq_hz,
                "b1_max_ut": 18.0,
                "points": [
                    {"b1": 0.8, "b0_hz": -100.0, "weight": 1.0, "target": target},
                    {"b1": 1.1, "b0_hz": 120.0, "weight": 1.0, "target": target}
                ],
                "penalties": {
                    "rf_energy_weight": 0.01,
                    "smoothness_weight": 0.005,
                    "sar_limit_w_per_kg": 0.001,
                    "sar_factor": 2.5,
                    "sar_weight": 0.5,
                    "duty_tr_s": 1.0
                }
            });
            let p = write_json(dir.path(), &format!("pulse_{lineshape}.json"), &spec);
            let out = run_grad(&grad_args(p, true, 1e-6)).unwrap();
            assert_eq!(out["mode"], "pulse");
            assert!(out["grad_check"]["max_rel_err"].as_f64().unwrap() < 1e-7);
        }
    }

    #[test]
    fn migrated_optimize_pulse_roundtrips_and_ernst_sequence_exports_pulseq() {
        let dir = tempfile::tempdir().unwrap();
        // 1. Optimise a B1+/B0-robust inversion pulse and verify exported JSON matches `mt::pulse`.
        let b1_init: Vec<[f64; 2]> =
            (0..30).map(|i| [4.0 * (0.1 * i as f64).cos(), 2.0 * (0.1 * i as f64).sin()]).collect();
        let mut points = Vec::new();
        for b1 in [0.75, 1.0, 1.25] {
            for b0 in [-120.0, 0.0, 120.0] {
                points.push(json!({"b1": b1, "b0_hz": b0, "weight": 1.0, "target": {"kind": "mz", "water_z": -1.0}}));
            }
        }
        let p_spec = json!({
            "mode": "pulse",
            "tissue": "WM",
            "lineshape": "lorentz",
            "dt_us": 100.0,
            "b1_ut": b1_init,
            "b1_max_ut": 15.0,
            "points": points,
            "penalties": {"rf_energy_weight": 0.001, "smoothness_weight": 0.0005},
            "optimizer": {"method": "lbfgs-b", "max_iters": 60, "grad_tol": 1e-6}
        });
        let p_path = write_json(dir.path(), "opt_pulse.json", &p_spec);
        let out_pulse = dir.path().join("optimized_pulse.json");
        let o = run_optimize(&opt_args(p_path, Some(out_pulse.clone()), None)).unwrap();
        assert!(o["final_loss"].as_f64().unwrap() < o["initial_loss"].as_f64().unwrap() * 0.1);
        assert!(o["peak_b1_ut"].as_f64().unwrap() <= 15.0 + 1e-6);
        let exported_rf = pulse::parse_json(&fs::read_to_string(&out_pulse).unwrap()).unwrap().rf;
        let wm = &tissue::load(&input_csv()).unwrap()["WM"];
        let st = wm.pools.pulse(mt::REST, &exported_rf, 0.0);
        let mz_opt = o["states"][4]["water"][2].as_f64().unwrap();
        let bz_opt = o["states"][4]["bound_z"].as_f64().unwrap();
        assert!((st.water[2] - mz_opt).abs() < 1e-6);
        assert!((st.bound[2] - bz_opt).abs() < 1e-6);
        assert!(st.water[2] < -0.85);

        // 2. Direct steady-state sequence optimisation converges to analytical Ernst angle and passes safety::check.
        let (t1_ms, t2_ms, tr_ms, te_ms, start_flip) =
            (1200.0_f64, 3.0_f64, 30.0_f64, 1.5_f64, 60.0_f64);
        let e_spec = json!({
            "mode": "sequence",
            "events": [
                {"type": "rf", "duration_ms": 0.05, "flip_deg": start_flip, "phase_rad": 0.0, "use": "excitation"},
                {"type": "free", "duration_ms": te_ms - 0.025, "moment_cycles_per_m": [0.0, 0.0, 0.0]},
                {"type": "readout", "phase_rad": 0.0},
                {"type": "free", "duration_ms": tr_ms - te_ms - 0.025, "moment_cycles_per_m": [4000.0, 0.0, 0.0]}
            ],
            "params": [{"name": "flip_scale", "kind": "rf_scale", "event": 0, "lower": 0.02, "upper": 2.0}],
            "tissues": [{"name": "water", "m0": 1.0, "t1_ms": t1_ms, "t2_ms": t2_ms}],
            "cycles": null,
            "spins": 32,
            "fields": [{"b1": 1.0, "b0_hz": 0.0, "weight": 1.0}],
            "objective": {"kind": "signal_max", "tissue": 0, "readout": 0},
            "optimizer": {"method": "lbfgs-b", "max_iters": 40, "grad_tol": 1e-9}
        });
        let e_path = write_json(dir.path(), "ernst.json", &e_spec);
        let gout = run_grad(&grad_args(e_path.clone(), true, 1e-6)).unwrap();
        assert_eq!(gout["steady_state"], true);
        assert!(gout["grad_check"]["max_rel_err"].as_f64().unwrap() < 1e-7);

        let out_seq = dir.path().join("ernst_opt.seq");
        let oout = run_optimize(&opt_args(e_path, None, Some(out_seq.clone()))).unwrap();
        let opt_flip = start_flip * oout["parameters"][0]["value"].as_f64().unwrap();
        let expected_deg = (-tr_ms / t1_ms).exp().acos().to_degrees();
        assert!((opt_flip - expected_deg).abs() < 0.05, "got {opt_flip} vs {expected_deg}");
        let parsed = seq::parse(&fs::read_to_string(&out_seq).unwrap(), 7.0).unwrap();
        let nova: vlab::safety::Coil =
            serde_json::from_str(&fs::read_to_string(root().join("data/coil_nova.json")).unwrap())
                .unwrap();
        assert_eq!(vlab::safety::check(&parsed, &nova).verdict, vlab::safety::Verdict::NotRejected);
    }

    #[test]
    fn migrated_pulseq_file_grad_and_two_pool_mt_ir_contrast_optimization() {
        let dir = tempfile::tempdir().unwrap();
        let raw = fs::read_to_string(root().join("tests/seq/small.seq")).unwrap();
        let body = raw.split("[SIGNATURE]").next().unwrap();
        let ex_seq = dir.path().join("excitation.seq");
        fs::write(
            &ex_seq,
            body.replace("1          500 1 2 3 500 0 0 0 0 0 r", "1 250 1 2 3 500 0 0 0 0 0 e"),
        )
        .unwrap();
        let p_spec = json!({
            "mode": "sequence",
            "pulseq_file": ex_seq,
            "voxel_mm": [1.0, 1.0, 1.0],
            "params": [
                {"name": "rf_scale", "kind": "rf_scale", "event": 0, "lower": 0.1, "upper": 2.0},
                {"name": "rf_phase", "kind": "rf_phase", "event": 0, "lower": -std::f64::consts::PI, "upper": std::f64::consts::PI}
            ],
            "tissues": ["GM", "WM"],
            "cycles": 2,
            "spins": 8,
            "fields": [{"b1": 0.9, "b0_hz": 30.0, "weight": 1.0}],
            "objective": {"kind": "contrast", "tissue_a": 0, "tissue_b": 1, "readout": 0}
        });
        let p_path = write_json(dir.path(), "from_pulseq.json", &p_spec);
        let gout = run_grad(&grad_args(p_path, true, 1e-6)).unwrap();
        assert!(gout["grad_check"]["max_rel_err"].as_f64().unwrap() < 1e-7);

        let ir_spec = json!({
            "mode": "sequence",
            "events": [
                {"type": "rf", "duration_ms": 1.0, "flip_deg": 180.0, "use": "inversion"},
                {"type": "free", "duration_ms": 400.0, "moment_cycles_per_m": [2000.0, 0.0, 0.0]},
                {"type": "rf", "duration_ms": 0.5, "flip_deg": 40.0, "use": "excitation"},
                {"type": "free", "duration_ms": 4.0},
                {"type": "readout"},
                {"type": "free", "duration_ms": 1800.0, "moment_cycles_per_m": [4000.0, 0.0, 0.0]}
            ],
            "params": [
                {"name": "ti_s", "kind": "free_duration", "event": 1, "lower": 0.1, "upper": 2.5},
                {"name": "exc_scale", "kind": "rf_scale", "event": 2, "lower": 0.1, "upper": 2.5}
            ],
            "tissues": ["GM", "WM", "CSF"],
            "cycles": null,
            "spins": 16,
            "fields": [
                {"b1": 0.8, "b0_hz": -50.0, "weight": 1.0},
                {"b1": 1.0, "b0_hz": 0.0, "weight": 1.0}
            ],
            "objective": {
                "kind": "contrast", "tissue_a": 0, "tissue_b": 1, "readout": 0,
                "suppress": [[2, 1.5]], "softmin_beta": 2.0
            },
            "penalties": {"sar_limit_w_per_kg": 2.0, "sar_factor": 2.5, "sar_weight": 5.0},
            "optimizer": {"method": "lbfgs-b", "max_iters": 40}
        });
        let ir_path = write_json(dir.path(), "ir_mt.json", &ir_spec);
        let ir_seq = dir.path().join("ir_mt_opt.seq");
        let oout = run_optimize(&opt_args(ir_path, None, Some(ir_seq.clone()))).unwrap();
        assert!(oout["final_loss"].as_f64().unwrap() < oout["initial_loss"].as_f64().unwrap());
        assert!(oout["mean_sar_w_per_kg"].as_f64().unwrap() <= 2.0 + 1e-6);
        let parsed = seq::parse(&fs::read_to_string(&ir_seq).unwrap(), 7.0).unwrap();
        let nova: vlab::safety::Coil =
            serde_json::from_str(&fs::read_to_string(root().join("data/coil_nova.json")).unwrap())
                .unwrap();
        assert_eq!(vlab::safety::check(&parsed, &nova).verdict, vlab::safety::Verdict::NotRejected);
    }

    #[test]
    fn migrated_all_invalid_tissues_specs_outputs_and_edge_cases_in_process() {
        let dir = tempfile::tempdir().unwrap();
        let two_pools = json!({
            "name": "m", "t1_ms": 1200.0, "t2_ms": 50.0,
            "bound_fraction": 0.14, "k_bound_to_water": 25.0,
            "r1_water": 0.8, "r1_bound": 1.0, "t2_bound_us": 12.0
        });

        // Baseline valid specs succeed.
        let p_ok = write_json(
            dir.path(),
            "ok_two.json",
            &merge(gre_spec(), json!({"tissues": [two_pools]})),
        );
        assert!(run_grad(&grad_args(p_ok, false, 1e-6)).is_ok());
        for (i, good) in [gre_spec(), pulse_spec(), ptx_spec()].into_iter().enumerate() {
            let p = write_json(dir.path(), &format!("good_{i}.json"), &good);
            assert!(run_optimize(&opt_args(p, None, None)).is_ok());
        }

        // All 14 impossible tissue patches refused.
        for (i, patch) in [
            json!({"t2_bound_us": 0}),
            json!({"t2_bound_us": -5}),
            json!({"bound_fraction": 1.0}),
            json!({"bound_fraction": 1.5}),
            json!({"bound_fraction": -0.1}),
            json!({"k_bound_to_water": -3}),
            json!({"r1_water": -1}),
            json!({"r1_water": 0}),
            json!({"r1_bound": -1}),
            json!({"m0": -1}),
            json!({"m0": 0}),
            json!({"t1_ms": 0}),
            json!({"t2star_ms": 80}),
            json!({"t2_boundus": 12}),
        ]
        .into_iter()
        .enumerate()
        {
            let spec =
                merge(gre_spec(), json!({"tissues": [merge(two_pools.clone(), patch.clone())]}));
            let p = write_json(dir.path(), &format!("bad_t_{i}.json"), &spec);
            assert!(run_grad(&grad_args(p, false, 1e-6)).is_err(), "expected error for {patch}");
        }

        // All 35 meaningless / contradictory specs refused by both `run_grad` and `run_optimize`.
        let gre = gre_spec();
        let rf = gre["events"][0].clone();
        let wait = gre["events"][1].clone();
        let read = gre["events"][2].clone();
        let spoil = gre["events"][3].clone();
        let param = gre["params"][0].clone();
        let small_seq = root().join("tests/seq/small.seq").to_string_lossy().into_owned();
        let bad_specs = [
            merge(gre_spec(), json!({"spinz": 8})),
            merge(gre_spec(), json!({"optimizer": {"max_iter": 3}})),
            merge(gre_spec(), json!({"penalties": {"sar_wieght": 1.0}})),
            merge(gre_spec(), json!({"params": [merge(param.clone(), json!({"uper": 3}))]})),
            merge(gre_spec(), json!({"params": [merge(param.clone(), json!({"axis": 1}))]})),
            merge(
                gre_spec(),
                json!({"params": [param.clone(), merge(param.clone(), json!({"name": "again"}))]}),
            ),
            merge(
                gre_spec(),
                json!({"objective": {"kind": "signal_max", "tissue": 0, "readout": 0, "softmin": 2}}),
            ),
            merge(gre_spec(), json!({"fields": [{"b1": 1, "b0_hz": 0, "weight": 1, "b0": 5}]})),
            merge(gre_spec(), json!({"tissues": [two_pools.clone(), two_pools.clone()]})),
            merge(
                gre_spec(),
                json!({"events": [merge(rf.clone(), json!({"use": "excite"})), wait.clone(), read.clone(), spoil.clone()]}),
            ),
            merge(
                gre_spec(),
                json!({"events": [merge(rf.clone(), json!({"b1_ut": [[1, 0]], "dt_us": 100})), wait.clone(), read.clone(), spoil.clone()]}),
            ),
            merge(
                gre_spec(),
                json!({"events": [merge(rf.clone(), json!({"dt_us": 100})), wait.clone(), read.clone(), spoil.clone()]}),
            ),
            merge(
                gre_spec(),
                json!({"events": [rf.clone(), merge(wait.clone(), json!({"moment": [1, 0, 0]})), read.clone(), spoil.clone()]}),
            ),
            merge(gre_spec(), json!({"pulseq_file": small_seq})),
            merge(gre_spec(), json!({"spins": 10_000_000_000_000_u64})),
            merge(gre_spec(), json!({"spins": 0})),
            merge(gre_spec(), json!({"penalties": {"sar_limit_w_per_kg": 2.0}})),
            merge(gre_spec(), json!({"penalties": {"sar_weight": 2.0}})),
            merge(
                gre_spec(),
                json!({"penalties": {"sar_limit_w_per_kg": -2.0, "sar_weight": 1.0}}),
            ),
            merge(gre_spec(), json!({"penalties": {"rf_energy_weight": -1.0}})),
            merge(gre_spec(), json!({"penalties": {"duration_weight": -1.0}})),
            merge(gre_spec(), json!({"penalties": {"sar_factor": -1.0}})),
            merge(pulse_spec(), json!({"b1ut": 1})),
            merge(
                pulse_spec(),
                json!({"points": [{"target": {"kind": "mz", "water_z": 0.0}, "b0": 3}]}),
            ),
            merge(
                pulse_spec(),
                json!({"points": [{"target": {"kind": "mz", "water_z": 0.0, "bound": 0.3}}]}),
            ),
            merge(
                pulse_spec(),
                json!({"points": [{"target": {"kind": "mz", "water_z": 0, "bound_z": 1, "bound_weight": -1}}]}),
            ),
            merge(
                pulse_spec(),
                json!({"points": [{"target": {"kind": "transverse", "target_mxy": 1, "mz_weight": -1}}]}),
            ),
            merge(pulse_spec(), json!({"penalties": {"smoothness_weight": -1.0}})),
            merge(
                pulse_spec(),
                json!({"penalties": {"duty_tr_s": 0, "sar_limit_w_per_kg": 1, "sar_weight": 1}}),
            ),
            merge(pulse_spec(), json!({"penalties": {"duration_weight": 1.0}})),
            merge(ptx_spec(), json!({"volts": 1})),
            merge(ptx_spec(), json!({"penalties": {"head_sar_wieght": 1.0}})),
            merge(ptx_spec(), json!({"penalties": {"head_sar_weight": 1.0}})),
            merge(
                ptx_spec(),
                json!({"voxels": [{"xyz_mm": [1, 2, 3], "hz_per_volt": [[5, 0], [4, 1]]}]}),
            ),
            merge(ptx_spec(), json!({"vops_file": "a.json", "vops": {"channels": 2}})),
        ];
        for (i, bad) in bad_specs.into_iter().enumerate() {
            let p = write_json(dir.path(), &format!("bad_s_{i}.json"), &bad);
            assert!(
                run_grad(&grad_args(p.clone(), false, 1e-6)).is_err(),
                "grad accepted bad spec #{i}"
            );
            assert!(
                run_optimize(&opt_args(p, None, None)).is_err(),
                "optimize accepted bad spec #{i}"
            );
        }

        // Wrong output flags refused without creating files.
        let p_pulse = write_json(dir.path(), "o_pulse.json", &pulse_spec());
        let o_seq = dir.path().join("nope.seq");
        assert!(run_optimize(&opt_args(p_pulse, None, Some(o_seq.clone()))).is_err());
        assert!(!o_seq.exists());
        let p_gre = write_json(dir.path(), "o_gre.json", &gre_spec());
        let o_json = dir.path().join("nope.json");
        assert!(run_optimize(&opt_args(p_gre, Some(o_json.clone()), None)).is_err());
        assert!(!o_json.exists());
        let p_ptx = write_json(dir.path(), "o_ptx.json", &ptx_spec());
        assert!(run_optimize(&opt_args(p_ptx.clone(), None, Some(o_seq.clone()))).is_err());
        assert!(!o_seq.exists());

        // Huge optimiser history runs cleanly.
        let p_hist = write_json(
            dir.path(),
            "hist.json",
            &merge(pulse_spec(), json!({"optimizer": {"max_iters": 2, "history": 1_u64 << 62}})),
        );
        assert!(run_optimize(&opt_args(p_hist, None, None)).is_ok());

        // SAR fields are null without coil model.
        let sar_out = run_grad(&grad_args(p_ptx, false, 1e-6)).unwrap();
        assert!(sar_out["sar"]["head_sar_w_per_kg"].is_null());
        assert!(sar_out["sar"]["max_local_10g_sar_w_per_kg"].is_null());
        assert!((sar_out["sar"]["peak_channel_volts"].as_f64().unwrap() - 5.0).abs() < 1e-12);

        // Gradient waveform derivative matches FD.
        let grad4 = vec![[1e-3_f64, 0.0, 2e-3]; 4];
        let p_gw = write_json(
            dir.path(),
            "gw.json",
            &merge(ptx_spec(), json!({"optimize_gradient": true, "gradient_t_m": grad4})),
        );
        let gw_out = run_grad(&grad_args(p_gw, true, 1e-6)).unwrap();
        let fd = gw_out["grad_check"]["fd_grad"].as_array().unwrap();
        let got = gw_out["grad_gradient_mt_per_m"].as_array().unwrap();
        let mut max_fd = 0.0_f64;
        for s in 0..4 {
            for a in 0..3 {
                let f = fd[16 + s * 3 + a].as_f64().unwrap();
                let g = got[s][a].as_f64().unwrap();
                max_fd = max_fd.max(f.abs());
                assert!((g - f).abs() < 1e-7);
            }
        }
        assert!(max_fd > 1e-6);

        // Invalid fd_eps values refused.
        let p_eps = write_json(dir.path(), "eps.json", &pulse_spec());
        for eps in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            assert!(run_grad(&grad_args(p_eps.clone(), true, eps)).is_err());
        }

        // Gradient check at zero duration uses one-sided FD cleanly.
        let zero_spec = merge(
            gre_spec(),
            json!({
                "events": [rf, {"type": "free", "duration_ms": 0.0}, wait, read, spoil],
                "params": [{"name": "t", "kind": "free_duration", "event": 1, "lower": 0.0, "upper": 0.05}]
            }),
        );
        let p_zero = write_json(dir.path(), "zero_dur.json", &zero_spec);
        let z_out = run_grad(&grad_args(p_zero, true, 1e-6)).unwrap();
        let z_fd = z_out["grad_check"]["fd_grad"][0].as_f64().unwrap().abs();
        assert!(z_fd > 1e-5);
        assert!(z_out["grad_check"]["max_abs_err"].as_f64().unwrap() < 1e-3 * z_fd);
    }
}
