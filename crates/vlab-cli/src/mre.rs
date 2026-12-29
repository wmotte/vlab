use crate::common::{GivenArgs, in_file, json_file, parse_axis_index, parse_vec3, read};
use clap::{Args, Subcommand, ValueEnum};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    Nucleus,
    error::{Error, Kind},
    mre::{
        EncodingWindow, Helmholtz2DSpec, HelmholtzInversionSpec, Navier3DSpec, PhaseSign,
        Unwrap3DSpec, WeakSpec, extract_wave_field, helmholtz_inversion, helmholtz_inversion_curl,
        helmholtz_inversion_curl_3d, kmdev_inversion, meg_encoding_efficiency, region_moduli,
        region_moduli_weak, solve_helmholtz_2d, solve_navier_3d, unwrap_phase_2d, unwrap_phase_3d,
    },
};

#[derive(Args)]
pub(crate) struct MreArgs {
    #[command(subcommand)]
    pub(crate) action: MreAction,
}

/// Where the phase of the images comes from.
#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SignArg {
    /// `vlab image`: minus 2 pi times the integral of gamma G . u.
    Image,
    /// `vlab signal` and `vlab compartment`: plus that integral.
    Signal,
}

#[derive(Subcommand)]
pub(crate) enum MreAction {
    /// Estimate regional stiffness and viscosity from multiple 3D displacement fields.
    Fit { input: PathBuf },
    /// Inspect phase jumps, orientation, wavelength and SNR before inversion.
    Quality { input: PathBuf },
    /// Compute exact complex MEG motion-encoding efficiency xi (rad/m) of a Pulseq `.seq` file,
    /// from the centre of the excitation to the centre of the readout.
    Meg {
        /// Pulseq `.seq` file.
        file: PathBuf,
        /// Gradient axis: x, y, or z (or 0, 1, 2).
        #[arg(long, default_value = "z")]
        axis: String,
        /// Mechanical driving frequency in Hz.
        #[arg(long)]
        freq_hz: f64,
        /// Refocusing times in ms, separated by commas, instead of the refocusing pulses of the
        /// file. Each turns the phase gathered before it.
        #[arg(long, value_delimiter = ',')]
        refocus_ms: Vec<f64>,
        /// Start of the encoding in ms from the start of the file, instead of the centre of the
        /// excitation. Needed when the file has several excitations or does not name its pulses.
        #[arg(long)]
        from_ms: Option<f64>,
        /// End of the encoding in ms, instead of the centre of the readout. Needed when the file has
        /// several readouts after the start.
        #[arg(long)]
        to_ms: Option<f64>,
        /// Nucleus label (default 1H).
        #[arg(long, default_value = "1H")]
        nucleus: String,
        /// Main field strength in tesla, for ppm offsets.
        #[arg(long, default_value_t = 7.0)]
        field: f64,
        #[command(flatten)]
        given: GivenArgs,
    },
    /// Solve div(G* grad U) + rho omega^2 U = 0 for a shear wave that moves perpendicular to a 2D
    /// plane of varying stiffness, from a JSON spec. Without convergence there is no outcome.
    Solve2d {
        /// JSON file holding a `Helmholtz2DSpec`.
        spec: PathBuf,
        /// Optional output path for a ready-to-use `MotionModel::WaveField` JSON.
        #[arg(long)]
        motion_out: Option<PathBuf>,
        /// Polarization vector `[px, py, pz]` used when writing `--motion-out`.
        #[arg(long, default_value = "0,0,1", requires = "motion_out", allow_hyphen_values = true)]
        polarization: String,
        /// Volume origin in mm `[x, y, z]` used when writing `--motion-out`.
        #[arg(long, default_value = "0,0,0", requires = "motion_out", allow_hyphen_values = true)]
        origin_mm: String,
        /// Slice thickness in mm used when writing `--motion-out`.
        #[arg(long, default_value_t = 2.0, requires = "motion_out")]
        slice_thickness_mm: f64,
        /// Trigger phase offset in radians used when writing `--motion-out`.
        #[arg(long, default_value_t = 0.0, requires = "motion_out", allow_hyphen_values = true)]
        phase_rad: f64,
    },
    /// Solve the full 3D coupled viscoelastic anisotropic Navier wave equation
    /// `div(sigma(u)) + rho omega^2 u = 0` from a JSON `Navier3DSpec`.
    Solve3d {
        /// JSON file holding a `Navier3DSpec`.
        spec: PathBuf,
        /// Optional output path for a ready-to-use `MotionModel::WaveField` JSON.
        #[arg(long)]
        motion_out: Option<PathBuf>,
        /// Volume origin in mm `[x, y, z]` used when writing `--motion-out`.
        #[arg(long, default_value = "0,0,0", requires = "motion_out", allow_hyphen_values = true)]
        origin_mm: String,
        /// Trigger phase offset in radians used when writing `--motion-out`.
        #[arg(long, default_value_t = 0.0, requires = "motion_out", allow_hyphen_values = true)]
        phase_rad: f64,
    },
    /// Extract complex displacement wave field U(r) from multi-offset MRE complex images JSON, by
    /// default images of `vlab image`. Voxels without signal or a fitting vibration get valid = false.
    Extract {
        /// JSON file holding `{phase_offset_images, offsets_rad, encoding_eff_rad_per_m}`.
        input: PathBuf,
        /// Sign of the phase in the data: that of `vlab image` or of `vlab signal`.
        #[arg(long, value_enum, default_value = "image")]
        phase_sign: SignArg,
    },
    /// Direct 2D/3D viscoelastic Helmholtz elastogram inversion from complex wave field JSON.
    ///
    /// Wrong within one voxel of an interface. Compression in the wave needs all three components:
    /// their curl leaves only shear.
    Invert {
        /// JSON file holding `{spec: HelmholtzInversionSpec, wave_re_im: [[re, im], ...]}`, or
        /// `wave_xyz_re_im: [[[re, im], [re, im], [re, im]], ...]` for three components. Optional:
        /// `valid` with one boolean per voxel, as `extract` gives, and in the spec `noise_m`. With
        /// `labels` (a number per voxel, 0 for none), `--curl-3d` and `noise_m` it adds `regions`: one
        /// modulus per region, corrected for the noise.
        input: PathBuf,
        /// Use full 3D curl Helmholtz inversion (requires `wave_xyz_re_im` and `dims[2] >= 3`).
        #[arg(long)]
        curl_3d: bool,
    },
    /// One modulus per region of known outline from the weak form of the wave equation: also for an
    /// inclusion that is small against the wavelength. JSON `{spec: WeakSpec, wave_xyz_re_im,
    /// fractions: [[part of each voxel in the region, ...], ...], places?: [...], valid?: [...]}`.
    Regions {
        /// JSON file with the displacement in three components and the regions.
        input: PathBuf,
    },
    /// Multi-frequency mask-aware k-MDEV shear-wave speed inversion from JSON
    /// `{specs: [HelmholtzInversionSpec, ...], waves_re_im: [[[re, im], ...], ...], valid?: [...]}`.
    Kmdev {
        /// JSON file with multi-frequency specs and complex wave fields.
        input: PathBuf,
    },
    /// Exact 2D DCT-II Poisson phase unwrapping from JSON `{nx, ny, wrapped_rad: [...]}`.
    Unwrap2d {
        /// JSON file with wrapped 2D phase map in radians.
        input: PathBuf,
    },
    /// Masked, magnitude-weighted 3D DCT-PCG Poisson phase unwrapping with automatic wrap
    /// detection from JSON `{spec: Unwrap3DSpec, wrapped_rad: [...], mask?: [...], weights?: [...]}`.
    Unwrap3d {
        /// JSON file with 3D wrapped phase, optional mask, and optional magnitude weights.
        input: PathBuf,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegionsInput {
    spec: WeakSpec,
    wave_xyz_re_im: Vec<[[f64; 2]; 3]>,
    fractions: Vec<Vec<f64>>,
    places: Option<Vec<bool>>,
    valid: Option<Vec<bool>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KmdevInput {
    specs: Vec<HelmholtzInversionSpec>,
    waves_re_im: Vec<Vec<[f64; 2]>>,
    valid: Option<Vec<bool>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Unwrap2dInput {
    nx: usize,
    ny: usize,
    wrapped_rad: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Unwrap3dInput {
    spec: Unwrap3DSpec,
    wrapped_rad: Vec<f64>,
    mask: Option<Vec<bool>>,
    weights: Option<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractInput {
    phase_offset_images: Vec<Vec<[f64; 2]>>,
    offsets_rad: Vec<f64>,
    encoding_eff_rad_per_m: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InvertInput {
    spec: HelmholtzInversionSpec,
    wave_re_im: Option<Vec<[f64; 2]>>,
    wave_xyz_re_im: Option<Vec<[[f64; 2]; 3]>>,
    valid: Option<Vec<bool>>,
    labels: Option<Vec<u32>>,
}

pub(crate) fn run(a: &MreArgs) -> Result<Value, Error> {
    match &a.action {
        MreAction::Fit { input } => {
            let s = json_file(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing fit input"))?;
            Ok(json!(vlab::mre::fit_fields(&s)?))
        }
        MreAction::Quality { input } => {
            let s = json_file(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing quality input"))?;
            Ok(json!(vlab::mre::quality(&s)?))
        }
        MreAction::Meg {
            file,
            axis,
            freq_hz,
            refocus_ms,
            from_ms,
            to_ms,
            nucleus,
            field,
            given,
        } => {
            let ax = parse_axis_index(axis)?;
            let nuc = Nucleus::from_name(nucleus)?;
            let text = read(file)?;
            let seq = given.sequence_for_nucleus(file, &text, *field, nuc)?;
            let refocus_s: Vec<f64> = refocus_ms.iter().map(|t| t * 1e-3).collect();
            let window = EncodingWindow::of(
                &seq,
                from_ms.map(|t| t * 1e-3),
                to_ms.map(|t| t * 1e-3),
                &refocus_s,
            )
            .map_err(|e| {
                in_file(file, e.kind.error(format!("{e} (--from-ms, --to-ms or --pulse-use)")))
            })?;
            let xi = meg_encoding_efficiency(&seq, ax, *freq_hz, &window, nuc)?;
            let mag = xi[0].hypot(xi[1]);
            let phase_rad = xi[1].atan2(xi[0]);
            let axis_label = ["x", "y", "z"][ax];
            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "file": file,
                "axis": axis_label,
                "freq_hz": freq_hz,
                "from_ms": window.from_s * 1e3,
                "to_ms": window.to_s * 1e3,
                "refocus_ms": window.refocus_s.iter().map(|t| t * 1e3).collect::<Vec<_>>(),
                "nucleus": nuc,
                "encoding_eff_rad_per_m": xi,
                "encoding_eff_abs_rad_per_m": mag,
                "encoding_eff_phase_rad": phase_rad,
            });
            if let Some(g) = given.report() {
                out["given"] = g;
            }
            Ok(out)
        }
        MreAction::Solve2d {
            spec,
            motion_out,
            polarization,
            origin_mm,
            slice_thickness_mm,
            phase_rad,
        } => {
            let hspec = json_file::<Helmholtz2DSpec>(&Some(spec.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing Helmholtz2DSpec file"))?;
            let wave = solve_helmholtz_2d(&hspec)?;
            if let Some(path) = motion_out {
                let pol = parse_vec3(polarization, "polarization")?;
                let orig_mm = parse_vec3(origin_mm, "origin-mm")?;
                let origin_m = [orig_mm[0] * 1e-3, orig_mm[1] * 1e-3, orig_mm[2] * 1e-3];
                let model =
                    wave.into_motion_model(origin_m, slice_thickness_mm * 1e-3, pol, *phase_rad)?;
                let text = serde_json::to_string_pretty(&model)
                    .map_err(|e| Kind::Usage.error(e.to_string()))?;
                std::fs::write(path, text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "wave": wave,
                "motion_out": motion_out,
            }))
        }
        MreAction::Solve3d { spec, motion_out, origin_mm, phase_rad } => {
            let nspec = json_file::<Navier3DSpec>(&Some(spec.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing Navier3DSpec file"))?;
            let wave = solve_navier_3d(&nspec)?;
            if let Some(path) = motion_out {
                let orig_mm = parse_vec3(origin_mm, "origin-mm")?;
                let origin_m = [orig_mm[0] * 1e-3, orig_mm[1] * 1e-3, orig_mm[2] * 1e-3];
                let model = wave.into_motion_model(origin_m, *phase_rad)?;
                let text = serde_json::to_string_pretty(&model)
                    .map_err(|e| Kind::Usage.error(e.to_string()))?;
                std::fs::write(path, text)
                    .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
            }
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "solver": "navier-3d",
                "wave": wave,
                "motion_out": motion_out,
            }))
        }
        MreAction::Extract { input, phase_sign } => {
            let data = json_file::<ExtractInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing extract input file"))?;
            let slices: Vec<&[[f64; 2]]> =
                data.phase_offset_images.iter().map(Vec::as_slice).collect();
            let sign = match phase_sign {
                SignArg::Image => PhaseSign::Image,
                SignArg::Signal => PhaseSign::Signal,
            };
            let wave =
                extract_wave_field(&slices, &data.offsets_rad, data.encoding_eff_rad_per_m, sign)?;
            let mut out = json!(wave);
            out["vlab"] = env!("CARGO_PKG_VERSION").into();
            Ok(out)
        }
        MreAction::Invert { input, curl_3d } => {
            let data = json_file::<InvertInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing invert input file"))?;
            let mask = data.valid.as_deref();
            let elastogram = match (&data.wave_re_im, &data.wave_xyz_re_im, *curl_3d) {
                (Some(u), None, false) => helmholtz_inversion(&data.spec, u, mask)?,
                (None, Some(u), false) => helmholtz_inversion_curl(&data.spec, u, mask)?,
                (None, Some(u), true) => helmholtz_inversion_curl_3d(&data.spec, u, mask)?,
                (Some(_), None, true) => {
                    return Err(Kind::Usage.error("--curl-3d requires wave_xyz_re_im"));
                }
                _ => {
                    return Err(Kind::Usage.error("give either wave_re_im or wave_xyz_re_im"));
                }
            };
            let mut out = json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "elastogram": elastogram,
            });
            if !elastogram.laplacian_snr.is_empty() {
                let relative: Vec<_> = elastogram
                    .laplacian_snr
                    .iter()
                    .zip(&elastogram.valid)
                    .map(|(&snr, &ok)| {
                        if ok && snr > 0. && snr.is_finite() && snr.recip().is_finite() {
                            Some(snr.recip())
                        } else {
                            None
                        }
                    })
                    .collect();
                out["confidence"] =
                    json!({"relative_noise_approx":relative,"calibration_status":"not_assessed"});
            }
            if let Some(labels) = &data.labels {
                let (Some(u), true) = (&data.wave_xyz_re_im, *curl_3d) else {
                    return Err(Kind::Usage.error("labels require --curl-3d and wave_xyz_re_im"));
                };
                out["regions"] = json!(region_moduli(&data.spec, u, labels, mask)?);
            }
            Ok(out)
        }
        MreAction::Regions { input } => {
            let data = json_file::<RegionsInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing regions input file"))?;
            let mut out = json!(region_moduli_weak(
                &data.spec,
                &data.wave_xyz_re_im,
                &data.fractions,
                data.places.as_deref(),
                data.valid.as_deref(),
            )?);
            out["vlab"] = env!("CARGO_PKG_VERSION").into();
            Ok(out)
        }
        MreAction::Kmdev { input } => {
            let data = json_file::<KmdevInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing kmdev input file"))?;
            let slices: Vec<&[[f64; 2]]> = data.waves_re_im.iter().map(Vec::as_slice).collect();
            let c_m_s = kmdev_inversion(&data.specs, &slices, data.valid.as_deref())?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "shear_wave_speed_m_s": c_m_s,
            }))
        }
        MreAction::Unwrap2d { input } => {
            let data = json_file::<Unwrap2dInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing unwrap2d input file"))?;
            let unwrapped = unwrap_phase_2d(&data.wrapped_rad, data.nx, data.ny)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "nx": data.nx,
                "ny": data.ny,
                "unwrapped_rad": unwrapped,
            }))
        }
        MreAction::Unwrap3d { input } => {
            let data = json_file::<Unwrap3dInput>(&Some(input.clone()))?
                .ok_or_else(|| Kind::Usage.error("missing unwrap3d input file"))?;
            let mut out = json!(unwrap_phase_3d(
                &data.wrapped_rad,
                &data.spec,
                data.mask.as_deref(),
                data.weights.as_deref(),
            )?);
            out["vlab"] = env!("CARGO_PKG_VERSION").into();
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Mre {
        #[command(flatten)]
        args: MreArgs,
    }

    #[test]
    fn a_wave_that_did_not_converge_is_no_motion_model_and_unknown_keys_are_refused() {
        let dir = std::env::temp_dir().join(format!("vlab-mre-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mre = |action: &str, input: &Value, more: &[&str]| {
            let path = dir.join("input.json");
            std::fs::write(&path, input.to_string()).unwrap();
            let args = ["mre", action, path.to_str().unwrap()];
            run(&Mre::try_parse_from(args.iter().chain(more)).unwrap().args)
        };
        let n = 6 * 6 * 6;
        let wave = |i: usize| (0.6 * (i % 6) as f64).sin_cos();
        let edge: Vec<_> =
            (0..n).map(|i| [[0.0; 2], [0.0; 2], [1e-6 * wave(i).1, 1e-6 * wave(i).0]]).collect();
        let spec = |iterations: usize| {
            json!({"dims": [6, 6, 6], "voxel_m": [2e-3, 2e-3, 2e-3], "freq_hz": 60.0,
                "density_kg_m3": 1000.0, "mu_star_pa": vec![[3000.0, 600.0]; n],
                "lambda_star_pa": vec![[30_000.0, 0.0]; n], "boundary_u_m": edge,
                "max_iter": iterations})
        };
        let motion = dir.join("motion.json");
        let out = ["--motion-out", motion.to_str().unwrap()];
        let e = mre("solve3d", &spec(1), &out).unwrap_err();
        assert!(e.kind == Kind::Unsettled && !motion.exists(), "{e}");
        mre("solve3d", &spec(5000), &out).unwrap();
        assert!(motion.exists());

        let field: Vec<[f64; 2]> = (0..64).map(|i| [(0.7 * i as f64).cos(), 0.0]).collect();
        let grid = json!({"dims": [8, 8, 1], "voxel_m": [1e-3, 1e-3, 1e-3], "freq_hz": 50.0,
            "density_kg_m3": 1000.0});
        let good = json!({"spec": grid, "wave_re_im": field, "valid": vec![true; 64]});
        mre("invert", &good, &[]).unwrap();
        for wrong in ["mask", "vaild"] {
            // Once the same outcome as without a mask.
            let mut bad = good.clone();
            bad[wrong] = bad["valid"].take();
            bad.as_object_mut().unwrap().remove("valid");
            assert!(mre("invert", &bad, &[]).unwrap_err().to_string().contains(wrong));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
