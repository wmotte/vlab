use crate::common::{GivenArgs, LineshapeArg, in_file, json_file, read, used_models};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use vlab::{
    Nucleus,
    error::{Error, Kind},
    hardware::{
        concomitant::Concomitant,
        girf::GradientModel,
        motion::{DynamicB0Drift, MotionModel},
        nonlinear::NonlinearFields,
    },
    image::{
        Apodization, ImagePhantom, ImageSettings, LabelFilter, MreImageSpec, MultiPoolVoxel,
        PartialFourierMethod, Realism, ReconMethod, ReconOptions, birdcage_coil_maps, brain_slice,
        rat_brain_slice, reconstruct_with_options, shepp_logan, simulate_image, sphere_phantom,
    },
    tissue,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum PhantomArg {
    #[default]
    SheppLogan,
    Brain,
    BrainLesion,
    /// Coronal slice of a rat brain at 7 T; needs a field of view of at most 60 mm.
    RatBrain,
    Sphere,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum ReconArg {
    #[default]
    Auto,
    Fft,
    Adjoint,
    Nufft,
    Sense,
    CgSense,
    Grappa,
    B0Corrected,
    None,
}

#[derive(Args)]
pub(crate) struct ImageArgs {
    /// Pulseq `.seq` file driving the complete 2D/3D image acquisition (omit when using `--ismrmrd-in`).
    #[arg(required_unless_present = "ismrmrd_in", conflicts_with = "ismrmrd_in")]
    pub(crate) file: Option<PathBuf>,
    /// Optional input ISMRMRD file (`.h5`/`.hdf5` HDF5 or `.mrd` wire stream) to load & reconstruct directly.
    #[arg(long)]
    pub(crate) ismrmrd_in: Option<PathBuf>,
    /// Independent walker seeds, including the primary run. Set >=2 to report sampling uncertainty.
    #[arg(long)]
    pub(crate) mc_repeats: Option<usize>,
    /// Built-in digital phantom (ignored when --phantom-file is given).
    #[arg(long, value_enum, default_value_t = PhantomArg::SheppLogan, conflicts_with = "phantom_file")]
    pub(crate) phantom: PhantomArg,
    /// Custom `ImagePhantom` JSON file with explicit 2D/3D parameter maps.
    #[arg(long)]
    pub(crate) phantom_file: Option<PathBuf>,
    /// Tissue table CSV used by built-in brain phantoms.
    #[arg(long, default_value = "data/brain_7t.csv")]
    pub(crate) input: PathBuf,
    /// Phantom grid size `nx,ny` (2D) or `nx,ny,nz` (3D).
    #[arg(long, default_value = "32,32")]
    pub(crate) size: String,
    /// Field of view in mm as `fx,fy` (2D, default slice thickness 5 mm) or `fx,fy,fz`.
    #[arg(long, default_value = "200,200,5")]
    pub(crate) fov_mm: String,
    /// Sub-voxel isochromats per active voxel as `s` or `sx,sy,sz` (default `1,1,1`).
    #[arg(long, default_value = "1,1,1")]
    pub(crate) sub_voxels: String,
    /// Re-run the noiseless forward model on a doubled sub-voxel grid to detect silent spoiler or
    /// slice-profile undersampling (reports `subvoxel_convergence`).
    #[arg(long, conflicts_with = "whole_voxels")]
    pub(crate) verify_subvoxels: bool,
    /// Relative complex k-space tolerance for `--verify-subvoxels` (default `0.01`).
    #[arg(long, default_value_t = 0.01, requires = "verify_subvoxels")]
    pub(crate) verify_subvoxel_tol: f64,
    /// Refuse the simulation if `--verify-subvoxels` exceeds `--verify-subvoxel-tol`.
    #[arg(long, requires = "verify_subvoxels")]
    pub(crate) refuse_unconverged_subvoxels: bool,
    /// Average over the whole rectangular voxel, with as many points as the gradients ask for. For
    /// one resting water pool with T2* = T2 and no gradient during the pulses.
    #[arg(long, conflicts_with_all = ["sub_voxels", "metal"])]
    pub(crate) whole_voxels: bool,
    /// Number of synthetic phased-array receive coils (1 = uniform single coil).
    #[arg(long, default_value_t = 1)]
    pub(crate) coils: usize,
    /// Number of synthetic phased-array transmit channels (birdcage pTx `tx_maps`; 0 = none).
    #[arg(long, default_value_t = 0)]
    pub(crate) tx_coils: usize,
    /// Add realistic 7T B0/B1+ inhomogeneity maps to built-in brain phantoms.
    #[arg(long)]
    pub(crate) fields_7t: bool,
    /// Number of dummy preparation cycles before the recorded acquisition cycle.
    #[arg(long, default_value_t = 0)]
    pub(crate) dummies: usize,
    /// Ignore bound protons and run pure 1-pool Bloch evolution.
    #[arg(long)]
    pub(crate) one_pool: bool,
    /// Bound-pool absorption lineshape: lorentz (default) or super-lorentz.
    #[arg(long, value_enum, default_value_t = LineshapeArg::Lorentz)]
    pub(crate) lineshape: LineshapeArg,
    /// Override bound-pool T2b in microseconds (default from tissue table, or 12 us for super-lorentz).
    #[arg(long, conflicts_with = "one_pool")]
    pub(crate) t2b_us: Option<f64>,
    /// Optional chemical-shift offset of the bound macromolecular pool in ppm (e.g. -2.34 for
    /// asymmetric brain MT; default 0).
    #[arg(long, allow_hyphen_values = true, conflicts_with = "one_pool")]
    pub(crate) bound_offset_ppm: Option<f64>,
    /// Optional path to write simulated multi-coil k-space as an ISMRMRD file: HDF5 (`.h5`/`.hdf5`)
    /// or MRD wire stream (`.mrd`).
    #[arg(long)]
    pub(crate) ismrmrd_out: Option<PathBuf>,
    /// Optional path to write reconstructed 3D magnitude image as a NIfTI-1 (`.nii`) volume.
    #[arg(long)]
    pub(crate) nifti_out: Option<PathBuf>,
    /// Optional base path to write reconstructed complex image and k-space as BART `.cfl`/`.hdr`.
    #[arg(long)]
    pub(crate) bart_out: Option<PathBuf>,
    /// Use Apple Silicon Metal GPU acceleration when compiled with `--features metal`.
    #[arg(long)]
    pub(crate) metal: bool,
    /// Reconstruction strategy: auto (Cartesian FFT when aligned, else adjoint), fft, adjoint, none.
    #[arg(long, value_enum, default_value_t = ReconArg::Auto)]
    pub(crate) recon: ReconArg,
    /// Complex Gaussian thermal noise std-dev added to k-space samples.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) noise_sigma: f64,
    /// Noise per root of the receiver bandwidth: every sample gets a std-dev of this number
    /// divided by the root of its dwell time in seconds.
    #[arg(long, default_value_t = 0.0, conflicts_with = "noise_sigma")]
    pub(crate) noise_density: f64,
    /// JSON file with the noise covariance between the receive coils, relative to the square of the
    /// noise std-dev: one row per coil of [re, im]. The data are whitened before reconstruction.
    #[arg(long)]
    pub(crate) noise_covariance: Option<PathBuf>,
    /// JSON file with the noise covariance between the receive coils in absolute units, so that no
    /// other noise option is needed: `E[e e^H]` of the complex noise per sample.
    #[arg(long, conflicts_with_all = ["noise_sigma", "noise_density", "noise_covariance"])]
    pub(crate) noise_cov: Option<PathBuf>,
    /// Deterministic PRNG seed for noise.
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
    #[command(flatten)]
    pub(crate) rf_chain: crate::common::RfChainArgs,
    /// Omit raw `kspace` from JSON output (keep reconstructed image & metadata compact).
    #[arg(long)]
    pub(crate) no_kspace: bool,
    /// Include full complex reconstructed image in addition to magnitude.
    #[arg(long)]
    pub(crate) complex_image: bool,
    /// Main field strength in tesla, for ppm offsets and concomitant fields.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Integrate RF pulses in the full laboratory frame without RWA (ultra-low-field Bloch-Siegert).
    #[arg(long)]
    pub(crate) lab_frame: bool,
    /// Optional GIRF / eddy-current model JSON applied to gradients before simulation. The image is
    /// reconstructed with the k-space positions that the file asks for, as a scanner does.
    #[arg(long)]
    pub(crate) gradient_model: Option<PathBuf>,
    /// Reconstruct with the k-space positions that --gradient-model really gives, as if a field
    /// camera had measured them.
    #[arg(long, requires = "gradient_model")]
    pub(crate) measured_trajectory: bool,
    /// Reconstruct at the k-space positions of the stimulated echo (STEAM, DENSE), which also holds
    /// the encoding between the first two of three pulses. The sequence has to crush other echoes.
    #[arg(long)]
    pub(crate) stimulated_echo: bool,
    /// Optional nonlinear gradient / higher-order B0 field model JSON.
    #[arg(long)]
    pub(crate) field_model: Option<PathBuf>,
    /// Optional time-dependent 3D motion model JSON.
    #[arg(long)]
    pub(crate) motion: Option<PathBuf>,
    /// Optional coupled viscoelastic MRE PDE specification JSON (`helmholtz2_d` or `navier3_d`).
    #[arg(long)]
    pub(crate) mre_spec: Option<PathBuf>,
    /// Optional CEST/ihMT solute-exchange preset (`amide`, `glutamate`, `creatine`, `gm`, `wm`, `ihmt_wm`, `ihmt_hair`).
    #[arg(long)]
    pub(crate) cest_preset: Option<String>,
    /// Optional time-varying spatially linear B0 drift JSON.
    #[arg(long)]
    pub(crate) b0_drift: Option<PathBuf>,
    /// JSON with what a real head and session add: `fibres` (R2 and R2* by the angle with B0),
    /// `prescan` (shim, transmit reference), `breathing` and `drift_hz_per_min`.
    #[arg(long)]
    pub(crate) realism: Option<PathBuf>,
    /// Nucleus that the file images (h1, f19, p31, na23, c13). Its gyromagnetic ratio converts the
    /// Hz/m, Hz and ppm of the file.
    #[arg(long, default_value = "h1")]
    pub(crate) nucleus: String,
    /// Optional physiological trigger gating period in ms (uses Pulseq TRIGGERS extensions).
    #[arg(long)]
    pub(crate) trigger_period_ms: Option<f64>,
    /// Include concomitant (Maxwell) fields during RF and readout.
    #[arg(long)]
    pub(crate) concomitant: bool,
    /// Coil symmetry factor alpha in [0, 1] for --concomitant.
    #[arg(long, default_value_t = 0.5, requires = "concomitant")]
    pub(crate) concomitant_alpha: f64,
    /// Optional Pulseq `SLC` label filter (select only ADCs with matching slice index).
    #[arg(long)]
    pub(crate) slc: Option<i32>,
    /// Optional Pulseq `ECO` label filter (select only ADCs with matching echo index).
    #[arg(long)]
    pub(crate) eco: Option<i32>,
    /// Optional Pulseq `SET` label filter (select only ADCs with matching contrast set index).
    #[arg(long)]
    pub(crate) set: Option<i32>,
    /// Optional Pulseq `REP` label filter (select only ADCs with matching repetition index).
    #[arg(long)]
    pub(crate) rep: Option<i32>,
    /// Include `NAV != 0` navigator ADC blocks in k-space (excluded by default).
    #[arg(long)]
    pub(crate) include_nav: bool,
    /// Include `NOISE != 0` noise-adjust ADC blocks in k-space (excluded by default).
    #[arg(long)]
    pub(crate) include_noise: bool,
    /// Optional k-space apodization window: none, hamming, tukey, fermi.
    #[arg(long, default_value = "none")]
    pub(crate) apodization: String,
    /// Optional Partial Fourier reconstruction: none, homodyne, pocs.
    #[arg(long, default_value = "none")]
    pub(crate) partial_fourier: String,
    /// Anisotropic Total Variation L1 weight (`> 0` enables FISTA-TV compressed sensing).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) tv_lambda: f64,
    /// Readout oversampling factor to crop symmetrically along `x` (`<= 1` disables cropping).
    #[arg(long, default_value_t = 1)]
    pub(crate) crop_readout_os: usize,
    #[command(flatten)]
    pub(crate) given: GivenArgs,
}

fn estimate_cartesian_espirit_maps(
    phantom: &ImagePhantom,
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    coils: usize,
) -> Option<Vec<Vec<[f64; 2]>>> {
    let [nx, ny, nz] = phantom.dims;
    if nz != 1 || nx < 8 || ny < 8 || coils < 2 {
        return None;
    }
    let mut kgrid = vec![vec![[0.0_f64; 2]; nx * ny]; coils];
    let mut counts = vec![0usize; nx * ny];
    for (k, row) in k_per_m.iter().zip(kspace) {
        let fx = k[0] * phantom.fov_m[0];
        let fy = k[1] * phantom.fov_m[1];
        if (fx - fx.round()).abs() > 0.15 || (fy - fy.round()).abs() > 0.15 {
            return None;
        }
        let ix = fx.round() as isize + (nx / 2) as isize;
        let iy = fy.round() as isize + (ny / 2) as isize;
        if ix < 0 || ix >= nx as isize || iy < 0 || iy >= ny as isize {
            return None;
        }
        let slot = iy as usize * nx + ix as usize;
        counts[slot] += 1;
        for c in 0..coils {
            kgrid[c][slot][0] += row[c][0];
            kgrid[c][slot][1] += row[c][1];
        }
    }
    for i in 0..(nx * ny) {
        if counts[i] > 1 {
            let inv = 1.0 / counts[i] as f64;
            for cg in &mut kgrid {
                cg[i][0] *= inv;
                cg[i][1] *= inv;
            }
        }
    }
    // Locate largest contiguous sampled ky band (ACS region) around DC.
    let mut best = (0usize, 0usize);
    let mut cur = 0usize;
    let mut in_run = false;
    for iy in 0..ny {
        let full = (0..nx).all(|ix| counts[iy * nx + ix] > 0);
        if full && !in_run {
            cur = iy;
            in_run = true;
        } else if !full && in_run {
            if iy - cur > best.1 - best.0 {
                best = (cur, iy);
            }
            in_run = false;
        }
    }
    if in_run && ny - cur > best.1 - best.0 {
        best = (cur, ny);
    }
    let acs_ny_avail = best.1.saturating_sub(best.0);
    let ksize = 6usize.min(((512 / coils) as f64).sqrt() as usize).max(2);
    if acs_ny_avail < ksize + 2 {
        return None;
    }
    let ay = acs_ny_avail.min(32);
    let ax = nx.min(32);
    let y0 = (best.0 + best.1).saturating_sub(ay) / 2;
    let x0 = (nx - ax) / 2;
    let acs: Vec<Vec<[f64; 2]>> = (0..coils)
        .map(|c| {
            let mut blk = Vec::with_capacity(ax * ay);
            for dy in 0..ay {
                for dx in 0..ax {
                    blk.push(kgrid[c][(y0 + dy) * nx + (x0 + dx)]);
                }
            }
            blk
        })
        .collect();
    let cfg = vlab::image::EspiritConfig { kernel_size: ksize, sv_thresh: 0.02, eig_thresh: 0.0 };
    match vlab::image::espirit_coil_maps(&acs, [ax, ay], [nx, ny], cfg) {
        Ok(r) => Some(r.coil_maps),
        Err(e) => {
            eprintln!("vlab image: ESPIRiT coil-map estimation failed, falling back: {e}");
            None
        }
    }
}

fn parse_usize_triple(
    text: &str,
    name: &str,
    single_third: Option<usize>,
    pair_third: usize,
) -> Result<[usize; 3], Error> {
    let bad = || Kind::Usage.error(format!("invalid --{name} '{text}'"));
    let parts: Vec<usize> = text
        .split(',')
        .map(|s| s.trim().parse::<usize>().ok())
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    match parts[..] {
        [a] => Ok([a, a, single_third.unwrap_or(a)]),
        [x, y] => Ok([x, y, pair_third]),
        [x, y, z] => Ok([x, y, z]),
        _ => Err(bad()),
    }
}

fn parse_fov_m(text: &str) -> Result<[f64; 3], Error> {
    let bad = || Kind::Usage.error(format!("invalid --fov-mm '{text}'"));
    let parts: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0))
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    match parts[..] {
        [a] => Ok([a * 1e-3, a * 1e-3, 5e-3]),
        [x, y] => Ok([x * 1e-3, y * 1e-3, 5e-3]),
        [x, y, z] => Ok([x * 1e-3, y * 1e-3, z * 1e-3]),
        _ => Err(bad()),
    }
}

fn write_nifti(
    path: &Path,
    dims: [usize; 3],
    fov_m: [f64; 3],
    magnitude: Option<&Vec<f64>>,
) -> Result<(), Error> {
    let magnitude = magnitude.ok_or_else(|| {
        Kind::Usage
            .error("--nifti-out requires a reconstructed magnitude image (omit --recon none)")
    })?;
    vlab::image::NiftiVolume::from_3d_fov_m(dims, fov_m, magnitude.clone(), "vlab image magnitude")?
        .write_file(path, vlab::image::DT_FLOAT32)
}

/// Write the image to `base` and the samples to `base_kspace`, as far as they are there.
fn write_bart_files(
    base: &Path,
    image: Option<([usize; 3], &Vec<[f64; 2]>)>,
    kspace: Option<&[Vec<[f64; 2]>]>,
) -> Result<(), Error> {
    if let Some((dims, image)) = image {
        vlab::image::write_bart(base, &dims, image)?;
    }
    let Some(kspace) = kspace else { return Ok(()) };
    let (samples, coils) = (kspace.len(), kspace.first().map_or(0, Vec::len));
    if samples == 0 || coils == 0 {
        return Ok(());
    }
    // BART counts fastest along the first dimension: `[samples, coils]`.
    let columns: Vec<[f64; 2]> =
        (0..coils).flat_map(|c| kspace.iter().map(move |row| row[c])).collect();
    let path = PathBuf::from(format!("{}_kspace", base.display()));
    vlab::image::write_bart(&path, &[samples, coils], &columns)
}

/// `vlab image --ismrmrd-in`: reconstruct measured or saved raw data.
fn reconstruct_raw_data(
    a: &ImageArgs,
    in_path: &Path,
    mut phantom: ImagePhantom,
    method: ReconMethod,
    options: &ReconOptions,
    select: &LabelFilter,
) -> Result<Value, Error> {
    if phantom.mc_settings.as_ref().is_some_and(|s| s.mc_repeats != 1) {
        return Err(Kind::Usage.error("mc_repeats requires simulation, not imported raw data"));
    }
    let ds = vlab::image::IsmrmrdDataset::read_auto(in_path)?;
    if a.phantom_file.is_none()
        && a.size == "32,32"
        && a.fov_mm == "200,200,5"
        && let Some(enc) = ds.parse_encoding_space()
    {
        let nv = enc.dims[0] * enc.dims[1] * enc.dims[2];
        phantom = ImagePhantom {
            dims: enc.dims,
            fov_m: enc.fov_m,
            tissues: vec![vlab::tissue::Tissue::water(1.0, 1.0, 0.1, 0.05)],
            m0: vec![0.0; nv],
            tissue_idx: vec![0; nv],
            ..Default::default()
        };
    }
    let noise_acqs = ds.noise_acquisition_count();
    let vlab::image::IsmrmrdSamples { k_per_m, kspace, times_s, times_known, left_out } =
        ds.to_kspace(select)?;
    let coils = kspace.first().map_or(1, Vec::len).max(1);
    let needs_coil_maps =
        matches!(method, ReconMethod::Sense | ReconMethod::CgSense | ReconMethod::B0Corrected);
    if coils > 1 && phantom.coil_maps.is_empty() && needs_coil_maps {
        if let Some(maps) = estimate_cartesian_espirit_maps(&phantom, &k_per_m, &kspace, coils) {
            phantom.coil_maps = maps;
        } else {
            phantom.coil_maps = birdcage_coil_maps(phantom.dims, phantom.fov_m, coils)?;
        }
    }
    let mut out = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "image-ismrmrd",
        "ismrmrd_in": in_path,
        "xml_header": ds.xml_header,
        "acquisitions": ds.acquisitions.len(),
        "noise_acquisitions": noise_acqs,
        "left_out_acquisitions": left_out,
        "adc_samples": k_per_m.len(),
        "coils": coils,
        "dims": phantom.dims,
        "fov_m": phantom.fov_m,
        "k_per_m": k_per_m,
    });
    if !a.no_kspace {
        out["kspace"] = json!(kspace);
    }
    let mut image = None;
    if method != ReconMethod::None {
        let rec = reconstruct_with_options(&phantom, &k_per_m, &times_s, &kspace, method, options)?;
        let (dims, fov_m) = options.image_size(phantom.dims, phantom.fov_m);
        out["dims"] = json!(dims);
        out["fov_m"] = json!(fov_m);
        out["recon_method"] = json!(rec.method);
        out["peak_magnitude"] = json!(rec.magnitude.iter().copied().fold(0.0_f64, f64::max));
        out["magnitude"] = json!(rec.magnitude);
        if a.complex_image {
            out["complex_image"] = json!(rec.complex_image);
        }
        if let Some(g) = &rec.g_factor {
            out["g_factor"] = json!(g);
        }
        let mut warnings = rec.warnings.clone();
        if method == ReconMethod::B0Corrected && !times_known {
            warnings.push(
                "the file does not say when each readout started after its excitation; the B0 \
                 correction counts every readout from its own centre, which holds for one \
                 readout per excitation and not for an EPI train"
                    .into(),
            );
        }
        if !warnings.is_empty() {
            out["warnings"] = json!(warnings);
        }
        image = Some((dims, fov_m, rec));
    }
    if let Some(path) = &a.nifti_out {
        let (dims, fov_m, magnitude) = match &image {
            Some((dims, fov_m, rec)) => (*dims, *fov_m, Some(&rec.magnitude)),
            None => (phantom.dims, phantom.fov_m, None),
        };
        write_nifti(path, dims, fov_m, magnitude)?;
    }
    if let Some(base) = &a.bart_out {
        let complex = image.as_ref().map(|(dims, _, rec)| (*dims, &rec.complex_image));
        write_bart_files(base, complex, Some(&kspace))?;
    }
    if let Some(mrd_path) = &a.ismrmrd_out {
        ds.write_auto(mrd_path)?;
    }
    Ok(out)
}

pub(crate) fn run(a: &ImageArgs) -> Result<Value, Error> {
    if a.coils == 0 {
        return Err(Kind::Usage.error("--coils must be at least 1"));
    }
    let brain = matches!(a.phantom, PhantomArg::Brain | PhantomArg::BrainLesion);
    if a.fields_7t && (a.phantom_file.is_some() || !brain) {
        return Err(Kind::Usage.error("--fields-7t needs --phantom brain or brain-lesion"));
    }
    let nucleus = Nucleus::from_name(&a.nucleus)?;
    let nonlinear: Option<NonlinearFields> = json_file(&a.field_model)?;
    let motion: Option<MotionModel> = json_file(&a.motion)?;
    let mre: Option<MreImageSpec> = json_file(&a.mre_spec)?;
    let b0_drift: Option<DynamicB0Drift> = json_file(&a.b0_drift)?;
    let noise_cov: Option<Vec<Vec<[f64; 2]>>> = json_file(&a.noise_cov)?;
    let realism: Option<Realism> = json_file(&a.realism)?;
    if realism.is_some() && a.ismrmrd_in.is_some() {
        return Err(Kind::Usage.error("--realism needs a simulation, not imported raw data"));
    }
    let trigger_period_s = a.trigger_period_ms.map(|ms| ms * 1e-3);
    let concomitant =
        if a.concomitant { Some(Concomitant::new(a.field, a.concomitant_alpha)?) } else { None };

    let mut phantom: ImagePhantom = if let Some(pf) = &a.phantom_file {
        json_file(&Some(pf.clone()))?
            .ok_or_else(|| Kind::Usage.error("missing phantom JSON file"))?
    } else {
        let dims = parse_usize_triple(&a.size, "size", Some(1), 1)?;
        let fov_m = parse_fov_m(&a.fov_mm)?;
        match a.phantom {
            PhantomArg::SheppLogan => shepp_logan(dims, fov_m)?,
            PhantomArg::Brain => {
                let tbl = tissue::load(&a.input)?;
                brain_slice(dims, fov_m, Some(&tbl), false, a.fields_7t)?
            }
            PhantomArg::BrainLesion => {
                let tbl = tissue::load(&a.input)?;
                brain_slice(dims, fov_m, Some(&tbl), true, a.fields_7t)?
            }
            PhantomArg::RatBrain => rat_brain_slice(dims, fov_m)?,
            PhantomArg::Sphere => {
                let r = 0.35 * fov_m[0].min(fov_m[1]);
                sphere_phantom(dims, fov_m, r, tissue::Tissue::water(1.0, 1.0, 0.08, 0.08))?
            }
        }
    };
    if a.coils > 1 {
        if !phantom.coil_maps.is_empty() {
            return Err(Kind::Usage.error("the phantom file has its own coil maps; omit --coils"));
        }
        phantom.coil_maps = birdcage_coil_maps(phantom.dims, phantom.fov_m, a.coils)?;
    }
    if a.tx_coils > 0 {
        if !phantom.tx_maps.is_empty() {
            return Err(Kind::Usage.error("the phantom file has its own tx_maps; omit --tx-coils"));
        }
        phantom.tx_maps = birdcage_coil_maps(phantom.dims, phantom.fov_m, a.tx_coils)?;
    }
    if let Some(preset_name) = &a.cest_preset {
        if !phantom.compartment_models.is_empty() {
            return Err(Kind::Usage
                .error("the phantom file already defines compartment_models; omit --cest-preset"));
        }
        let vox = MultiPoolVoxel::cest_preset(preset_name, a.field)?;
        let n_vox = phantom.voxel_count();
        phantom.compartment_models = vec![vox];
        phantom.compartment_idx = (0..n_vox).map(|i| (phantom.m0[i] > 0.0).then_some(0)).collect();
    }
    if let Some(t2b) = a.t2b_us
        && !(t2b.is_finite() && t2b * 1e-6 >= vlab::mt::SHORTEST_T2_BOUND)
    {
        return Err(Kind::Usage.error("t2b-us must be finite and at least 1 us"));
    }
    let bound_offset_hz = match a.bound_offset_ppm {
        Some(ppm) => {
            if !ppm.is_finite() {
                return Err(Kind::Usage.error("bound-offset-ppm must be finite"));
            }
            Some(ppm * 1e-6 * nucleus.gamma_hz_per_t()? * a.field)
        }
        None => None,
    };
    if !a.one_pool {
        for t in phantom
            .tissues
            .iter_mut()
            .chain(phantom.spectral_components.iter_mut().map(|s| &mut s.tissue))
        {
            if t.pools.has_bound() {
                if let Some(t2b) = a.t2b_us {
                    t.pools.t2_bound = t2b * 1e-6;
                } else if a.lineshape == LineshapeArg::SuperLorentz {
                    t.pools.t2_bound = vlab::mt::DEFAULT_SUPER_LORENTZ_T2B_S;
                }
                if let Some(hz) = bound_offset_hz {
                    t.pools.bound_freq_offset_hz = hz;
                }
            }
        }
    }
    let sub_voxels = parse_usize_triple(&a.sub_voxels, "sub-voxels", None, 1)?;
    let label_filter = if a.slc.is_some()
        || a.eco.is_some()
        || a.set.is_some()
        || a.rep.is_some()
        || a.include_nav
        || a.include_noise
    {
        Some(LabelFilter {
            slc: a.slc,
            eco: a.eco,
            set: a.set,
            rep: a.rep,
            include_nav: a.include_nav,
            include_noise: a.include_noise,
        })
    } else {
        None
    };
    let apod = match a.apodization.trim().to_ascii_lowercase().as_str() {
        "none" => Apodization::None,
        "hamming" => Apodization::Hamming,
        "tukey" => Apodization::Tukey(0.25),
        "fermi" => Apodization::Fermi { radius: 0.85, width: 0.05 },
        other => {
            return Err(Kind::Usage.error(format!(
                "unknown --apodization '{other}' (expected none, hamming, tukey, fermi)"
            )));
        }
    };
    let pf = match a.partial_fourier.trim().to_ascii_lowercase().as_str() {
        "none" => PartialFourierMethod::None,
        "homodyne" => PartialFourierMethod::Homodyne,
        "pocs" => PartialFourierMethod::Pocs { iters: 8 },
        other => {
            return Err(Kind::Usage.error(format!(
                "unknown --partial-fourier '{other}' (expected none, homodyne, pocs)"
            )));
        }
    };
    let recon_options = ReconOptions {
        apodization: apod,
        partial_fourier: pf,
        tv_lambda: a.tv_lambda,
        crop_readout_os: a.crop_readout_os,
        ..ReconOptions::default()
    };
    let recon_method = match a.recon {
        ReconArg::Auto => ReconMethod::Auto,
        ReconArg::Fft => ReconMethod::CartesianFft,
        ReconArg::Adjoint => ReconMethod::Adjoint,
        ReconArg::Nufft => ReconMethod::Nufft,
        ReconArg::Sense => ReconMethod::Sense,
        ReconArg::CgSense => ReconMethod::CgSense,
        ReconArg::Grappa => ReconMethod::Grappa,
        ReconArg::B0Corrected => ReconMethod::B0Corrected,
        ReconArg::None => ReconMethod::None,
    };
    if let Some(n) = a.mc_repeats {
        phantom.mc_settings.get_or_insert_default().mc_repeats = n;
    }
    if let Some(path) = &a.ismrmrd_in {
        let noise = a.noise_sigma != 0.0 || a.noise_density != 0.0 || a.noise_covariance.is_some();
        if noise || noise_cov.is_some() {
            return Err(
                Kind::Usage.error("noise settings need a simulation, not imported raw data")
            );
        }
        let filter = label_filter.unwrap_or_default();
        return reconstruct_raw_data(a, path, phantom, recon_method, &recon_options, &filter);
    }

    let seq_file = a.file.as_ref().ok_or_else(|| Kind::Usage.error("missing Pulseq .seq file"))?;
    let text = read(seq_file)?;
    let mut sequence = a.given.sequence_ptx_for_nucleus(seq_file, &text, a.field, nucleus)?;
    if let Some(girf) = json_file::<GradientModel>(&a.gradient_model)? {
        sequence = girf.apply(&sequence)?;
    }

    let mut settings = ImageSettings {
        sub_voxels,
        whole_voxels: a.whole_voxels,
        dummies: a.dummies,
        one_pool: a.one_pool,
        lineshape: a.lineshape.into_mt(),
        recon: recon_method,
        recon_options,
        noise_sigma: a.noise_sigma,
        noise_density: a.noise_density,
        noise_covariance: json_file(&a.noise_covariance)?.unwrap_or_default(),
        noise_cov,
        seed: a.seed,
        rf_grad_delay_s: a.rf_chain.rf_grad_delay_us * 1e-6,
        rf_compression_ut: a.rf_chain.rf_compression_ut,
        rf_am_pm_deg: a.rf_chain.rf_am_pm_deg,
        include_kspace: a.ismrmrd_out.is_some() || a.bart_out.is_some() || !a.no_kspace,
        include_complex_image: a.complex_image || a.bart_out.is_some(),
        concomitant,
        nonlinear,
        motion,
        b0_drift,
        nucleus,
        trigger_period_s,
        measured_trajectory: a.measured_trajectory,
        stimulated_echo: a.stimulated_echo,
        label_filter,
        field_t: a.field,
        lab_frame: a.lab_frame,
        mre,
        use_metal: a.metal,
        verify_subvoxels: a.verify_subvoxels,
        verify_subvoxel_tol: a.verify_subvoxel_tol,
        refuse_unconverged_subvoxels: a.refuse_unconverged_subvoxels,
        ..ImageSettings::default()
    };
    let realism = realism.map(|r| r.apply(&mut phantom, &mut settings)).transpose()?;
    if a.rf_chain.rf_droop_frac != 0.0 {
        vlab::hardware::apply_rf_droop(
            &mut sequence,
            a.rf_chain.rf_droop_frac,
            a.rf_chain.rf_droop_tau_ms * 1e-3,
        )?;
    }
    let mut res =
        simulate_image(&sequence, &phantom, &settings).map_err(|e| in_file(seq_file, e))?;
    if let Some(r) = &realism {
        res.warnings.extend(r.warnings.iter().cloned());
    }
    if let Some(mrd_path) = &a.ismrmrd_out {
        let mrd = vlab::image::IsmrmrdDataset::from_image_result(
            &res,
            &phantom,
            a.field,
            &seq_file.display().to_string(),
        )?;
        mrd.write_auto(mrd_path)?;
    }
    if let Some(path) = &a.nifti_out {
        write_nifti(path, res.dims, res.fov_m, res.magnitude.as_ref())?;
    }
    if let Some(base) = &a.bart_out {
        let complex = res.complex_image.as_ref().map(|image| (res.dims, image));
        write_bart_files(base, complex, res.kspace.as_deref())?;
    }
    if a.no_kspace {
        res.kspace = None;
        if let Some(report) = &mut res.mc_uncertainty {
            report.estimates.kspace.clear();
        }
    }
    for warning in &res.warnings {
        eprintln!("warning: {warning}");
    }
    let mut out = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "image",
        "file": seq_file,
        "sha256": format!("{:x}", Sha256::digest(&text)),
        "result": res,
    });
    if a.lineshape == LineshapeArg::SuperLorentz && !a.one_pool {
        out["lineshape"] = a.lineshape.label().into();
    }
    if let Some(preset_name) = &a.cest_preset {
        out["cest_preset"] = preset_name.as_str().into();
    }
    if let Some(t2b) = a.t2b_us {
        out["t2b_us"] = t2b.into();
    }
    if nucleus != vlab::Nucleus::H1 {
        out["nucleus"] = a.nucleus.as_str().into();
    }
    if let Some(ppm) = a.bound_offset_ppm {
        out["bound_offset_ppm"] = ppm.into();
    }
    if let Some(r) = realism {
        out["realism"] = json!(r);
    }
    if let Some(given) = a.given.report() {
        out["given"] = given;
    }
    let mut models = used_models(&[
        ("gradient_model", &a.gradient_model),
        ("field_model", &a.field_model),
        ("motion", &a.motion),
        ("mre_spec", &a.mre_spec),
        ("b0_drift", &a.b0_drift),
        ("realism_model", &a.realism),
    ])?;
    out.as_object_mut().expect("just made as an object").append(&mut models);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::{Cli, CommandOutput, dispatch};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;
    use vlab::error::Error;

    fn image(args: &[&str]) -> Result<Value, Error> {
        let cli = Cli::try_parse_from(["vlab", "image"].iter().chain(args)).unwrap();
        match dispatch(cli.command)? {
            CommandOutput::Pretty(v, _) | CommandOutput::Brief(v) => Ok(v),
            _ => panic!("vlab image answers with JSON"),
        }
    }

    /// `--nifti-out` and `--bart-out` were ignored next to `--ismrmrd-in`.
    #[test]
    fn raw_data_give_the_same_files_as_the_simulation() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let seq = root.join("tests/seq/small.seq").display().to_string();
        let dir = std::env::temp_dir().join(format!("vlab-raw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str| dir.join(name).display().to_string();
        let grid = ["--size", "8,8", "--fov-mm", "200,200,5", "--recon", "adjoint"];
        let (raw, a, b) = (file("raw.h5"), file("a"), file("b"));
        let (a_nii, b_nii) = (file("a.nii"), file("b.nii"));
        let first = [&seq, "--ismrmrd-out", &raw, "--nifti-out", &a_nii, "--bart-out", &a];
        image(&[&first[..], &grid].concat()).unwrap();
        let second = ["--ismrmrd-in", &raw, "--nifti-out", &b_nii, "--bart-out", &b];
        let again = image(&[&second[..], &grid].concat()).unwrap();
        assert_eq!(again["left_out_acquisitions"], 0);
        for (x, y) in [("a.nii", "b.nii"), ("a.cfl", "b.cfl"), ("a_kspace.cfl", "b_kspace.cfl")] {
            let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
            let floats = |bytes: Vec<u8>| -> Vec<f32> {
                let body = if x == "a.nii" { &bytes[352..] } else { &bytes[..] };
                body.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
            };
            let (p, q) = (floats(read(x)), floats(read(y)));
            assert_eq!(p.len(), q.len(), "{x}");
            let top = p.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert!(top > 0.0 && p.iter().zip(&q).all(|(a, b)| (a - b).abs() < 1e-5 * top), "{x}");
        }
        // Without an image there is nothing to write.
        let none = ["--ismrmrd-in", &raw, "--nifti-out", &b_nii, "--recon", "none"];
        assert!(image(&none).is_err());
        assert!(image(&["--ismrmrd-in", &raw, "--noise-sigma", "0.1"]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
