use crate::common::{in_file, json_file, read};
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use vlab::{
    error::{Error, Kind},
    image::{ImagePhantom, UnifiedMrsiSpec, simulate_image_with_mrs},
    mrs::{
        BasisMetabolite, FitConfig, GeneralQuadrupolarSystem, LiouvilleConfig, MrsResult,
        MrsSequence, MrsSettings, MrsStep, MrsiPhantom, QuadrupolarStep, RedfieldModel,
        SequenceReadout, SpinSystem, TwoDimKind, Voxel, add_macromolecular_baseline,
        apply_voigt_and_eddy_current, brain_mm_baseline_peaks, fit_spectrum, mega_press_difference,
        preset, preset_t2_s, quadrupolar_steps_from_sequence, semi_laser_sequence, simulate,
        simulate_2d_mrs, simulate_large_system, simulate_liouville, simulate_liouville_voxel,
        simulate_mrsi, simulate_quadrupolar_general, simulate_quadrupolar_voxel, simulate_voxel,
        steps_from_sequence, steps_from_sequence_localized,
    },
    seq,
};

#[derive(Args)]
pub(crate) struct MrsArgs {
    /// Built-in metabolite preset (gaba, lactate, glutamate, naa, naa_aspartyl, creatine, choline).
    #[arg(long, conflicts_with = "spec")]
    pub(crate) metabolite: Option<String>,
    /// JSON file with a spin system and optionally a sequence and settings; a flag wins over its
    /// settings.
    #[arg(long)]
    pub(crate) spec: Option<PathBuf>,
    /// JSON file for quadrupolar MRS (`I = 3/2, 5/2, 7/2`, e.g. 23Na TQF, 17O 5QF, 133Cs) with
    /// optional rotational-correlation-time `tau_c` Redfield relaxation.
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "liouville_spec", "fit_spec", "twod_spec", "mrsi_spec"])]
    pub(crate) quadrupolar_spec: Option<PathBuf>,
    /// JSON file for Spinach-style Liouville IK-basis MRS (up to 32 spins) with Redfield NOE,
    /// cross-correlated relaxation (CCR), and chemical exchange.
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "quadrupolar_spec", "fit_spec", "twod_spec", "mrsi_spec"])]
    pub(crate) liouville_spec: Option<PathBuf>,
    /// JSON file for LCModel/Osprey-style linear-combination spectral fitting with CRLB%.
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "quadrupolar_spec", "liouville_spec", "twod_spec", "mrsi_spec"])]
    pub(crate) fit_spec: Option<PathBuf>,
    /// JSON file for 2D-MRS (COSY or J-PRESS) two-dimensional spectroscopy.
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "quadrupolar_spec", "liouville_spec", "fit_spec", "mrsi_spec"])]
    pub(crate) twod_spec: Option<PathBuf>,
    /// JSON file for 2D/3D spatially encoded MRSI over a heterogeneous phantom.
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "quadrupolar_spec", "liouville_spec", "fit_spec", "twod_spec", "mrsi_image_spec"])]
    pub(crate) mrsi_spec: Option<PathBuf>,
    /// JSON file for unified Pulseq-driven 2D/3D J-coupled MRSI (`simulate_image_with_mrs`).
    #[arg(long, conflicts_with_all = ["spec", "metabolite", "quadrupolar_spec", "liouville_spec", "fit_spec", "twod_spec", "mrsi_spec"])]
    pub(crate) mrsi_image_spec: Option<PathBuf>,
    /// Pulseq `.seq` file (supports 3D slice/crusher gradients when `--voxel` is provided).
    #[arg(long, conflicts_with = "sequence")]
    pub(crate) seq_file: Option<PathBuf>,
    /// Optional 3D localization voxel for `--seq-file` with gradients, formatted as
    /// `sx,sy,sz:nx,ny,nz` in mm and grid points (e.g. `20,20,20:1,1,5`).
    #[arg(long)]
    pub(crate) voxel: Option<String>,
    /// Sequence mode: pulse-acquire, spin-echo, press, semi-laser, mega-press-diff (default pulse-acquire).
    #[arg(long)]
    pub(crate) sequence: Option<String>,
    /// Echo time in ms for spin-echo, press and mega-press-diff (default 68 ms).
    #[arg(long)]
    pub(crate) te_ms: Option<f64>,
    /// MEGA-PRESS ON editing frequency in ppm (default 1.9 ppm for GABA).
    #[arg(long)]
    pub(crate) edit_on_ppm: Option<f64>,
    /// MEGA-PRESS OFF editing frequency in ppm (default 7.5 ppm).
    #[arg(long)]
    pub(crate) edit_off_ppm: Option<f64>,
    /// Main field strength in tesla (default 7.0 T).
    #[arg(long)]
    pub(crate) field: Option<f64>,
    /// Spectrometer centre frequency in ppm (default 4.7 ppm).
    #[arg(long)]
    pub(crate) center_ppm: Option<f64>,
    /// Number of complex FID samples (default 1024).
    #[arg(long)]
    pub(crate) samples: Option<usize>,
    /// Spectral bandwidth in Hz (default 4000 Hz); a resonance outside it gives a warning.
    #[arg(long)]
    pub(crate) bandwidth_hz: Option<f64>,
    /// Extra Lorentzian line broadening in Hz (default 2.0 Hz).
    #[arg(long)]
    pub(crate) line_broadening_hz: Option<f64>,
    /// T2 in ms, for the whole echo time and the readout; wins over the preset or the spec.
    #[arg(long, conflicts_with = "no_t2")]
    pub(crate) t2_ms: Option<f64>,
    /// Switch transverse relaxation off.
    #[arg(long)]
    pub(crate) no_t2: bool,
    /// Optional repetition time TR in ms for T1 steady-state weighting (requires --t1-ms).
    #[arg(long, requires = "t1_ms")]
    pub(crate) tr_ms: Option<f64>,
    /// Optional metabolite T1 in ms for T1/TR steady-state weighting (requires --tr-ms).
    #[arg(long, requires = "tr_ms")]
    pub(crate) t1_ms: Option<f64>,
    /// Add empirical 9-peak human brain macromolecular baseline to the simulated FID.
    #[arg(long)]
    pub(crate) mm_baseline: bool,
    /// Scale factor for --mm-baseline (default 0.15).
    #[arg(long, requires = "mm_baseline")]
    pub(crate) mm_scale: Option<f64>,
    /// Optional Gaussian FWHM broadening in Hz (Voigt lineshape).
    #[arg(long)]
    pub(crate) gaussian_hz: Option<f64>,
    /// Optional eddy-current phase in radians that the FID approaches: phase * (1 - exp(-t / tau)).
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) eddy_phase_rad: Option<f64>,
    /// Eddy-current decay time constant in ms (default 50 ms).
    #[arg(long, requires = "eddy_phase_rad")]
    pub(crate) eddy_tau_ms: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MrsSpecFile {
    system: SpinSystem,
    #[serde(default)]
    sequence: Option<MrsSequence>,
    #[serde(default)]
    settings: SpecSettings,
    /// Places for a sequence with slice-selective pulses.
    #[serde(default)]
    voxel: Option<Voxel>,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SpecSettings {
    field_t: Option<f64>,
    center_ppm: Option<f64>,
    samples: Option<usize>,
    bandwidth_hz: Option<f64>,
    line_broadening_hz: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuadrupolarSpecFile {
    system: GeneralQuadrupolarSystem,
    #[serde(default)]
    steps: Vec<QuadrupolarStep>,
    #[serde(default = "default_quad_samples")]
    samples: usize,
    #[serde(default = "default_quad_bw")]
    bandwidth_hz: f64,
    #[serde(default = "default_b1")]
    b1_scale: f64,
    #[serde(default)]
    voxel: Option<Voxel>,
}

fn default_quad_samples() -> usize {
    512
}
fn default_quad_bw() -> f64 {
    2000.0
}
fn default_b1() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiouvilleSpecFile {
    system: SpinSystem,
    #[serde(default)]
    steps: Vec<MrsStep>,
    #[serde(default)]
    redfield: RedfieldModel,
    #[serde(default)]
    config: LiouvilleConfig,
    #[serde(default)]
    settings: MrsSettings,
    #[serde(default)]
    voxel: Option<Voxel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MrsiImageSpecFile {
    seq_file: PathBuf,
    phantom: ImagePhantom,
    systems: Vec<SpinSystem>,
    concentrations: Vec<Vec<f64>>,
    #[serde(default)]
    mrs_settings: MrsSettings,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FitSpecFile {
    data_fid: Vec<[f64; 2]>,
    basis: Vec<BasisMetabolite>,
    #[serde(default)]
    config: FitConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TwoDimSpecFile {
    system: SpinSystem,
    kind: TwoDimKind,
    n_t1: usize,
    dt1_s: f64,
    #[serde(default)]
    settings: MrsSettings,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MrsiSpecFile {
    phantom: MrsiPhantom,
    sequence: MrsSequence,
    #[serde(default)]
    settings: MrsSettings,
    #[serde(default)]
    apply_kspace_hann: bool,
}

fn parse_voxel_flag(s: &str) -> Result<Voxel, Error> {
    let (sz_s, pts_s) = s.split_once(':').ok_or_else(|| {
        Kind::Usage.error("--voxel must have format `sx,sy,sz:nx,ny,nz` (mm : grid points)")
    })?;
    let sz: Vec<f64> = sz_s
        .split(',')
        .map(|p| p.trim().parse::<f64>().map_err(|_| Kind::Usage.error("invalid --voxel size")))
        .collect::<Result<_, _>>()?;
    let pts: Vec<usize> = pts_s
        .split(',')
        .map(|p| p.trim().parse::<usize>().map_err(|_| Kind::Usage.error("invalid --voxel points")))
        .collect::<Result<_, _>>()?;
    if sz.len() != 3 || pts.len() != 3 {
        return Err(Kind::Usage.error("--voxel expects 3 sizes and 3 point counts"));
    }
    Ok(Voxel {
        size_m: [sz[0] * 1e-3, sz[1] * 1e-3, sz[2] * 1e-3],
        points: [pts[0], pts[1], pts[2]],
        centre_m: [0.0; 3],
    })
}

/// Refuse the flags that a mode with its own JSON file does not read. With `sequence_file` the mode
/// takes `--seq-file` and `--voxel`, and `--field` for the parts per million in that file.
fn only_spec(a: &MrsArgs, mode: &str, sequence_file: bool) -> Result<(), Error> {
    let given = [
        ("--seq-file", a.seq_file.is_some() && !sequence_file),
        ("--voxel", a.voxel.is_some() && !sequence_file),
        ("--field", a.field.is_some() && !(sequence_file && a.seq_file.is_some())),
        ("--sequence", a.sequence.is_some()),
        ("--te-ms", a.te_ms.is_some()),
        ("--edit-on-ppm", a.edit_on_ppm.is_some()),
        ("--edit-off-ppm", a.edit_off_ppm.is_some()),
        ("--center-ppm", a.center_ppm.is_some()),
        ("--samples", a.samples.is_some()),
        ("--bandwidth-hz", a.bandwidth_hz.is_some()),
        ("--line-broadening-hz", a.line_broadening_hz.is_some()),
        ("--t2-ms", a.t2_ms.is_some()),
        ("--no-t2", a.no_t2),
        ("--tr-ms", a.tr_ms.is_some()),
        ("--t1-ms", a.t1_ms.is_some()),
        ("--mm-baseline", a.mm_baseline),
        ("--gaussian-hz", a.gaussian_hz.is_some()),
        ("--eddy-phase-rad", a.eddy_phase_rad.is_some()),
    ];
    let unused: Vec<&str> = given.iter().filter(|(_, on)| *on).map(|(name, _)| *name).collect();
    if unused.is_empty() {
        return Ok(());
    }
    Err(Kind::Usage.error(format!("{mode} does not use {}; set it in the JSON", unused.join(", "))))
}

/// Quadrupolar nuclei, from a JSON file.
fn quadrupolar(a: &MrsArgs, qpath: &Path) -> Result<Value, Error> {
    only_spec(a, "--quadrupolar-spec", true)?;
    let qs: QuadrupolarSpecFile = json_file(&Some(qpath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing quadrupolar spec"))?;
    let cli_voxel = a.voxel.as_deref().map(parse_voxel_flag).transpose()?;
    let voxel = cli_voxel.or(qs.voxel);
    let mut quad_ro = None;
    let (steps, samples, bandwidth_hz) = if let Some(path) = &a.seq_file {
        let field_t = a.field.unwrap_or(7.0);
        let parsed = seq::parse(&read(path)?, field_t).map_err(|e| in_file(path, e))?;
        let ro = quadrupolar_steps_from_sequence(&parsed, voxel.is_some())
            .map_err(|e| in_file(path, e))?;
        let steps = ro.steps.clone();
        let s = ro.samples;
        let bw = ro.bandwidth_hz;
        quad_ro = Some(ro);
        (steps, s, bw)
    } else {
        (qs.steps, qs.samples, qs.bandwidth_hz)
    };
    let mut res = match &voxel {
        Some(v) => {
            simulate_quadrupolar_voxel(&qs.system, &steps, samples, bandwidth_hz, qs.b1_scale, v)?
        }
        None => {
            simulate_quadrupolar_general(&qs.system, &steps, samples, bandwidth_hz, qs.b1_scale)?
        }
    };
    if let Some(ro) = &quad_ro {
        ro.apply_to_result(&mut res);
    }
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "quadrupolar-mrs",
        "result": res,
    }))
}

/// Liouville space with relaxation and exchange, from a JSON file.
fn liouville(a: &MrsArgs, lpath: &Path) -> Result<Value, Error> {
    only_spec(a, "--liouville-spec", true)?;
    let mut ls: LiouvilleSpecFile = json_file(&Some(lpath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing liouville spec"))?;
    let cli_voxel = a.voxel.as_deref().map(parse_voxel_flag).transpose()?;
    let voxel = cli_voxel.or(ls.voxel);
    let mut seq_readout = None;
    let steps = if let Some(path) = &a.seq_file {
        let field_t = a.field.unwrap_or(ls.settings.field_t);
        ls.settings.field_t = field_t;
        let parsed = seq::parse(&read(path)?, field_t).map_err(|e| in_file(path, e))?;
        let ro = if voxel.is_some() {
            steps_from_sequence_localized(&parsed).map_err(|e| in_file(path, e))?
        } else {
            steps_from_sequence(&parsed).map_err(|e| in_file(path, e))?
        };
        ls.settings.samples = ro.samples;
        ls.settings.bandwidth_hz = 1.0 / ro.dwell_s;
        let steps = ro.steps.clone();
        seq_readout = Some(ro);
        steps
    } else {
        ls.steps
    };
    let mut res = match &voxel {
        Some(v) => {
            simulate_liouville_voxel(&ls.system, &steps, &ls.redfield, ls.config, ls.settings, v)?
        }
        None => simulate_liouville(&ls.system, &steps, &ls.redfield, ls.config, ls.settings)?,
    };
    if let Some(ro) = &seq_readout {
        ro.apply_to_liouville(&mut res);
    }
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "liouville-ik-mrs",
        "result": res,
    }))
}

/// Spectroscopic imaging driven by a Pulseq file.
fn image_with_mrs(a: &MrsArgs, mipath: &Path) -> Result<Value, Error> {
    only_spec(a, "--mrsi-image-spec", false)?;
    let ms: MrsiImageSpecFile = json_file(&Some(mipath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing unified MRSI image spec"))?;
    let spec_dir = mipath.parent().unwrap_or_else(|| Path::new("."));
    let seq_path =
        if ms.seq_file.is_absolute() { ms.seq_file.clone() } else { spec_dir.join(&ms.seq_file) };
    let parsed = seq::parse(&read(&seq_path)?, ms.mrs_settings.field_t)
        .map_err(|e| in_file(&seq_path, e))?;
    let spec = UnifiedMrsiSpec {
        systems: ms.systems,
        concentrations: ms.concentrations,
        mrs_settings: ms.mrs_settings,
    };
    let res = simulate_image_with_mrs(&parsed, &ms.phantom, &spec)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "unified-pulseq-mrsi",
        "result": res,
    }))
}

/// Fit of a measured spectrum with a basis set.
fn spectral_fit(a: &MrsArgs, fpath: &Path) -> Result<Value, Error> {
    only_spec(a, "--fit-spec", false)?;
    let fs: FitSpecFile = json_file(&Some(fpath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing spectral fit spec"))?;
    let res = fit_spectrum(&fs.data_fid, &fs.basis, fs.config)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "mrs-spectral-fit",
        "result": res,
    }))
}

/// Two-dimensional spectroscopy.
fn two_dimensional(a: &MrsArgs, tpath: &Path) -> Result<Value, Error> {
    only_spec(a, "--twod-spec", false)?;
    let ts: TwoDimSpecFile = json_file(&Some(tpath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing 2D-MRS spec"))?;
    let res = simulate_2d_mrs(&ts.system, ts.kind, ts.n_t1, ts.dt1_s, &ts.settings)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "mrs-2d",
        "result": res,
    }))
}

/// Spectra over a phantom.
fn spectroscopic_imaging(a: &MrsArgs, mpath: &Path) -> Result<Value, Error> {
    only_spec(a, "--mrsi-spec", false)?;
    let ms: MrsiSpecFile = json_file(&Some(mpath.to_path_buf()))?
        .ok_or_else(|| Kind::Usage.error("missing MRSI spec"))?;
    let res = simulate_mrsi(&ms.phantom, &ms.sequence, &ms.settings, ms.apply_kspace_hann)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "mrsi",
        "result": res,
    }))
}

/// Changes of the FID after the simulation.
struct Broadening {
    gaussian_hz: f64,
    eddy_phase_rad: f64,
    eddy_tau_s: f64,
    /// Scale of the macromolecular baseline, when asked for.
    mm_scale: Option<f64>,
}

impl Broadening {
    fn new(a: &MrsArgs) -> Result<Self, Error> {
        let gaussian_hz = a.gaussian_hz.unwrap_or(0.0);
        let eddy_phase_rad = a.eddy_phase_rad.unwrap_or(0.0);
        let eddy_tau_s = a.eddy_tau_ms.unwrap_or(50.0) * 1e-3;
        let mm_scale = a.mm_scale.unwrap_or(0.15);
        if !(gaussian_hz.is_finite() && gaussian_hz >= 0.0) {
            return Err(Kind::Usage.error("`--gaussian-hz` must be finite and not negative"));
        }
        if !(eddy_phase_rad.is_finite() && eddy_tau_s.is_finite() && eddy_tau_s > 0.0) {
            return Err(Kind::Usage.error(
                "`--eddy-phase-rad` must be finite and `--eddy-tau-ms` finite and positive",
            ));
        }
        if !(mm_scale.is_finite() && mm_scale >= 0.0) {
            return Err(Kind::Usage.error("`--mm-scale` must be finite and not negative"));
        }
        let mm_scale = a.mm_baseline.then_some(mm_scale);
        Ok(Self { gaussian_hz, eddy_phase_rad, eddy_tau_s, mm_scale })
    }

    fn apply(&self, res: &mut MrsResult, settings: &MrsSettings) {
        let &Self { gaussian_hz, eddy_phase_rad, eddy_tau_s, mm_scale } = self;
        if let Some(mm_scale) = mm_scale {
            let peaks = brain_mm_baseline_peaks(settings.field_t);
            add_macromolecular_baseline(&mut res.fid, settings, &peaks, mm_scale);
        }
        if gaussian_hz > 0.0 || eddy_phase_rad != 0.0 {
            // The phase tends to 2 pi * amplitude * tau.
            let eddy_hz = eddy_phase_rad / (std::f64::consts::TAU * eddy_tau_s);
            let dwell_s = 1.0 / settings.bandwidth_hz;
            apply_voigt_and_eddy_current(&mut res.fid, dwell_s, gaussian_hz, eddy_hz, eddy_tau_s);
        }
        if mm_scale.is_some() || gaussian_hz > 0.0 || eddy_phase_rad != 0.0 {
            res.refresh();
        }
    }
}

fn add_missing(warnings: &mut Vec<String>, more: &[String]) {
    for w in more {
        if !warnings.contains(w) {
            warnings.push(w.clone());
        }
    }
}

/// MEGA-PRESS with the editing pulse on and off, and the difference.
fn mega_press(
    a: &MrsArgs,
    system: &SpinSystem,
    te_s: f64,
    settings: MrsSettings,
    mut warnings: Vec<String>,
) -> Result<Value, Error> {
    if a.mm_baseline || a.gaussian_hz.is_some() || a.eddy_phase_rad.is_some() {
        return Err(Kind::Usage.error(
            "`--sequence mega-press-diff` does not use `--mm-baseline`, `--gaussian-hz` or \
             `--eddy-phase-rad`",
        ));
    }
    let (on, off, diff) = mega_press_difference(
        system,
        te_s,
        a.edit_on_ppm.unwrap_or(1.9),
        a.edit_off_ppm.unwrap_or(7.5),
        0.014,
        settings,
    )?;
    add_missing(&mut warnings, &on.warnings);
    add_missing(&mut warnings, &off.warnings);
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "quantum-mrs-mega-press",
        "warnings": warnings,
        "on": on,
        "off": off,
        "diff_spectrum": diff,
    }))
}

/// The steps of a Pulseq file. Its ADC sets the number of samples and the bandwidth; other values
/// in the spec or the flags are refused.
fn from_pulseq(
    path: &Path,
    localized: bool,
    (samples, bandwidth_hz): (Option<usize>, Option<f64>),
    settings: &mut MrsSettings,
) -> Result<SequenceReadout, Error> {
    let parsed = seq::parse(&read(path)?, settings.field_t).map_err(|e| in_file(path, e))?;
    let readout = if localized {
        steps_from_sequence_localized(&parsed).map_err(|e| in_file(path, e))?
    } else {
        steps_from_sequence(&parsed).map_err(|e| in_file(path, e))?
    };
    let file_bandwidth = 1.0 / readout.dwell_s;
    if samples.is_some_and(|n| n != readout.samples)
        || bandwidth_hz.is_some_and(|b| (b / file_bandwidth - 1.0).abs() > 1e-6)
    {
        return Err(Kind::Usage.error(format!(
            "the ADC of the sequence takes {} samples at {file_bandwidth} Hz; leave out \
             samples and bandwidth or give the same values",
            readout.samples
        )));
    }
    settings.samples = readout.samples;
    settings.bandwidth_hz = file_bandwidth;
    Ok(readout)
}

/// The sequence that `--sequence` names.
fn built_in_sequence(mode: &str, te_s: f64) -> Result<MrsSequence, Error> {
    Ok(match mode {
        "pulse-acquire" => MrsSequence::PulseAcquire,
        "spin-echo" => MrsSequence::SpinEcho { te_s },
        "press" => MrsSequence::Press { te1_s: 0.4 * te_s, te2_s: 0.6 * te_s },
        "semi-laser" => semi_laser_sequence(te_s)?,
        other => {
            return Err(Kind::Usage.error(format!(
                "unknown MRS sequence '{other}' (expected pulse-acquire, spin-echo, press, semi-laser, mega-press-diff)"
            )));
        }
    })
}

pub(crate) fn run(a: &MrsArgs) -> Result<Value, Error> {
    let own_file = [
        (&a.quadrupolar_spec, quadrupolar as fn(&MrsArgs, &Path) -> Result<Value, Error>),
        (&a.liouville_spec, liouville),
        (&a.mrsi_image_spec, image_with_mrs),
        (&a.fit_spec, spectral_fit),
        (&a.twod_spec, two_dimensional),
        (&a.mrsi_spec, spectroscopic_imaging),
    ];
    for (path, solve) in own_file {
        if let Some(path) = path {
            return solve(a, path);
        }
    }

    let custom: Option<MrsSpecFile> = json_file(&a.spec)?;
    let (spec_system, spec_sequence, spec, spec_voxel) = match custom {
        Some(c) => (Some(c.system), c.sequence, c.settings, c.voxel),
        None => (None, None, SpecSettings::default(), None),
    };
    let cli_voxel = a.voxel.as_deref().map(parse_voxel_flag).transpose()?;
    let voxel = cli_voxel.or(spec_voxel);
    if spec_voxel.is_some() && spec_sequence.is_none() && a.seq_file.is_none() {
        return Err(Kind::Usage.error("a voxel needs a sequence with gradients in the same spec"));
    }
    let samples = a.samples.or(spec.samples);
    let bandwidth_hz = a.bandwidth_hz.or(spec.bandwidth_hz);
    let mut settings = MrsSettings {
        field_t: a.field.or(spec.field_t).unwrap_or(7.0),
        center_ppm: a.center_ppm.or(spec.center_ppm).unwrap_or(4.7),
        samples: samples.unwrap_or(1024),
        bandwidth_hz: bandwidth_hz.unwrap_or(4000.0),
        line_broadening_hz: a.line_broadening_hz.or(spec.line_broadening_hz).unwrap_or(2.0),
        tr_s: a.tr_ms.map(|t| t * 1e-3),
        t1_s: a.t1_ms.map(|t| t * 1e-3),
        ..MrsSettings::default()
    };

    let mut system = match (spec_system, &a.metabolite) {
        (Some(system), _) => system,
        (None, Some(name)) => {
            let mut system = preset(name)?;
            system.t2_s = preset_t2_s(name, settings.field_t);
            system
        }
        (None, None) => {
            return Err(Kind::Usage.error("specify either `--metabolite` or `--spec`"));
        }
    };
    if a.no_t2 {
        system.t2_s = None;
    } else if let Some(t2) = a.t2_ms {
        system.t2_s = Some(t2 * 1e-3);
    }
    let mut warnings = Vec::new();
    if system.t2_s.is_none() && !a.no_t2 {
        warnings.push(format!(
            "no T2 known for {} at {} T: the signal does not decay during the echo time or the \
             readout; give --t2-ms, or --no-t2 if that is intended",
            system.name, settings.field_t
        ));
    }

    if spec_sequence.is_some() && (a.sequence.is_some() || a.seq_file.is_some()) {
        return Err(
            Kind::Usage.error("the spec holds a sequence; leave out `--sequence` and `--seq-file`")
        );
    }
    let mode = a.sequence.as_deref().unwrap_or("pulse-acquire").to_ascii_lowercase();
    let built_in = spec_sequence.is_none() && a.seq_file.is_none();
    let mega = built_in && mode == "mega-press-diff";
    if a.te_ms.is_some() && !(built_in && mode != "pulse-acquire") {
        return Err(Kind::Usage
            .error("`--te-ms` applies only to `--sequence` spin-echo, press and mega-press-diff"));
    }
    if (a.edit_on_ppm.is_some() || a.edit_off_ppm.is_some()) && !mega {
        return Err(Kind::Usage.error(
            "`--edit-on-ppm` and `--edit-off-ppm` apply only to `--sequence mega-press-diff`",
        ));
    }
    let te_s = a.te_ms.unwrap_or(68.0) * 1e-3;
    let broadening = Broadening::new(a)?;
    if mega {
        return mega_press(a, &system, te_s, settings, warnings);
    }

    let mut seq_readout = None;
    let sequence = if let Some(sequence) = spec_sequence {
        sequence
    } else if let Some(path) = &a.seq_file {
        let readout = from_pulseq(path, voxel.is_some(), (samples, bandwidth_hz), &mut settings)?;
        let steps = readout.steps.clone();
        seq_readout = Some(readout);
        MrsSequence::Custom { steps }
    } else {
        built_in_sequence(&mode, te_s)?
    };

    let mut res = match &voxel {
        Some(voxel) => simulate_voxel(&system, &sequence, settings, voxel)?,
        None if system.shifts_ppm.len() > vlab::mrs::MAX_SPINS => {
            simulate_large_system(&system, &sequence, &settings)?
        }
        None => simulate(&system, &sequence, settings)?,
    };
    if let Some(ro) = &seq_readout {
        ro.apply_to_result(&mut res);
    }
    broadening.apply(&mut res, &settings);
    add_missing(&mut warnings, &res.warnings);
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "quantum-mrs",
        "warnings": warnings,
        "result": res,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Mrs {
        #[command(flatten)]
        args: MrsArgs,
    }

    fn mrs(args: &[&str]) -> Result<Value, Error> {
        let parsed = Mrs::try_parse_from(std::iter::once(&"mrs").chain(args))
            .map_err(|e| Kind::Usage.error(e.to_string()))?;
        run(&parsed.args)
    }

    fn fid(v: &Value) -> Vec<[f64; 2]> {
        serde_json::from_value(v["result"]["fid"].clone()).unwrap()
    }

    const NAA: [&str; 7] =
        ["--metabolite", "naa", "--no-t2", "--samples", "256", "--bandwidth-hz", "4000"];

    #[test]
    fn the_spectrum_belongs_to_the_fid_after_every_change_of_it() {
        let extra = ["--mm-baseline", "--gaussian-hz", "8", "--eddy-phase-rad", "0.5"];
        let out = mrs(&[&NAA[..], &extra].concat()).unwrap();
        let (time, spectrum) = (fid(&out), &out["result"]["spectrum"]);
        let spectrum: Vec<[f64; 2]> = serde_json::from_value(spectrum.clone()).unwrap();
        // The bin at 0 Hz is the sum, with half of the first sample. It was that of the FID without
        // the extras.
        let half = time[0].map(|v| -0.5 * v);
        let sum = time.iter().fold(half, |s, v| [s[0] + v[0], s[1] + v[1]]);
        let bin = spectrum[128];
        assert!((sum[0] - bin[0]).hypot(sum[1] - bin[1]) < 1e-9, "{sum:?} {bin:?}");
    }

    #[test]
    fn broadening_and_eddy_currents_have_the_size_that_was_asked() {
        let plain = fid(&mrs(&NAA).unwrap());
        let wide = fid(&mrs(&[&NAA[..], &["--gaussian-hz", "8"]].concat()).unwrap());
        let eddy = ["--eddy-phase-rad", "0.5", "--eddy-tau-ms", "10"];
        let eddy = fid(&mrs(&[&NAA[..], &eddy].concat()).unwrap());
        // Once the bandwidth went in as the time per sample: nothing was left after the first.
        for k in [1, 40, 200] {
            let t = k as f64 / 4000.0;
            let gauss = (-(std::f64::consts::PI * 8.0 * t).powi(2) / (4.0 * 2.0_f64.ln())).exp();
            assert!((wide[k][0] - gauss * plain[k][0]).abs() < 1e-12);
            let (s, c) = (0.5 * (1.0 - (-t / 0.010_f64).exp())).sin_cos();
            assert!((eddy[k][0] - (plain[k][0] * c - plain[k][1] * s)).abs() < 1e-12);
        }
    }

    #[test]
    fn tr_and_t1_give_the_steady_state_of_the_sequence() {
        let echo = ["--sequence", "spin-echo", "--te-ms", "68"];
        let full = fid(&mrs(&[&NAA[..], &echo].concat()).unwrap());
        let time = ["--tr-ms", "2000", "--t1-ms", "1400"];
        let less = fid(&mrs(&[&NAA[..], &echo, &time].concat()).unwrap());
        // 0.7603 without the inversion by the refocusing pulse.
        let share = less[0][0].hypot(less[0][1]) / full[0][0].hypot(full[0][1]);
        let expected = 1.0 - 2.0 * (-1.966_f64 / 1.4).exp() + (-2.0_f64 / 1.4).exp();
        assert!((share - expected).abs() < 1e-9, "{share} {expected}");
    }

    #[test]
    fn flags_without_effect_are_refused() {
        let dir = std::env::temp_dir().join(format!("vlab-mrs-flags-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spec.json");
        let singlet = json!({"name": "s", "shifts_ppm": [2.0]});
        let steps = json!([{"kind": "hard-pulse", "angle_deg": 90.0, "phase_deg": 0.0}]);
        std::fs::write(&path, json!({"system": singlet, "steps": steps}).to_string()).unwrap();
        let spec = path.to_str().unwrap();
        assert!(mrs(&["--liouville-spec", spec]).is_ok());
        for flag in [
            &["--field", "3"][..],
            &["--samples", "64"],
            &["--no-t2"],
            &["--gaussian-hz", "5"],
            &["--tr-ms", "2000", "--t1-ms", "1400"],
        ] {
            for mode in ["--liouville-spec", "--quadrupolar-spec", "--fit-spec", "--twod-spec"] {
                let e = mrs(&[&[mode, spec], flag].concat()).unwrap_err().to_string();
                assert!(e.contains(flag[0]), "{mode} {flag:?}: {e}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        let mega = [&NAA[..], &["--sequence", "mega-press-diff"]].concat();
        assert!(mrs(&[&mega[..], &["--mm-baseline"]].concat()).is_err());
        assert!(mrs(&[&NAA[..], &["--gaussian-hz", "-3"]].concat()).is_err());
        assert!(mrs(&[&NAA[..], &["--gaussian-hz", "NaN"]].concat()).is_err());
    }
}
