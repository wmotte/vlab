use crate::common::{in_file, json_file, read};
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use vlab::{
    error::{Error, Kind},
    microstructure::{
        GradientSchedule, McSettings, Substrate, load_mesh_file, sample_field_hz,
        sequence_schedule, simulate, simulate_sequence,
    },
    seq::{self, parse_for_nucleus},
};

#[derive(Args)]
pub(crate) struct McDiffusionArgs {
    /// JSON specification file describing `substrate`, optional `schedule`, and `settings`.
    pub(crate) spec: PathBuf,
    /// Optional Pulseq `.seq` file whose effective gradient waveform drives the random walks.
    #[arg(long)]
    pub(crate) seq_file: Option<PathBuf>,
    /// Independent walker seeds, including the primary run. Set >=2 to report sampling uncertainty.
    #[arg(long)]
    pub(crate) mc_repeats: Option<usize>,
    /// Override number of random walkers.
    #[arg(long)]
    pub(crate) walkers: Option<usize>,
    /// Override the largest time step in microseconds.
    #[arg(long)]
    pub(crate) dt_us: Option<f64>,
    /// Override PRNG seed.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Main field strength in tesla for the `.seq` file and the local fields; overrides
    /// `settings.field_t` (default 7 T).
    #[arg(long)]
    pub(crate) field: Option<f64>,
    /// Use Apple Silicon Metal GPU acceleration when compiled with `--features metal`.
    #[arg(long)]
    pub(crate) metal: bool,
    /// Evolve full 3D Bloch vectors across all RF pulses and readouts of `--seq-file`. The walkers
    /// lie spread over the voxel (`settings.voxel_m` or the definition VoxelSize).
    #[arg(long, requires = "seq_file")]
    pub(crate) bloch: bool,
    /// Number of sequence repetitions in `--bloch` mode (default 1).
    #[arg(long, requires = "bloch")]
    pub(crate) cycles: Option<usize>,
    /// Global off-resonance B0 in Hz for `--bloch` mode (default 0).
    #[arg(long, requires = "bloch", allow_negative_numbers = true)]
    pub(crate) b0: Option<f64>,
    /// Relative transmit B1+ scale for `--bloch` mode (default 1).
    #[arg(long, requires = "bloch")]
    pub(crate) b1: Option<f64>,
    /// Optional 3D triangle mesh file (`.stl`, `.obj`, or `.ply`) replacing vertices/triangles of
    /// a `triangle-mesh` substrate in `spec`.
    #[arg(long)]
    pub(crate) mesh_file: Option<PathBuf>,
    /// Coordinate scale factor converting `--mesh-file` units into metres (default `1.0`; e.g. `1e-6` for um).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) mesh_scale_m: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McSpecFile {
    substrate: Substrate,
    #[serde(default)]
    schedule: Option<GradientSchedule>,
    #[serde(default)]
    settings: McSettings,
    /// Optional 3D probe coordinates (in metres) where the local susceptibility field (Hz) is sampled.
    #[serde(default)]
    field_probe_m: Option<Vec<[f64; 3]>>,
}

/// Reads the file with the gyromagnetic ratio of the simulated nucleus: Pulseq gives gradients and
/// pulses in Hz.
fn sequence_file(path: &Path, settings: &McSettings) -> Result<seq::Sequence, Error> {
    parse_for_nucleus(&read(path)?, settings.field_t, settings.nucleus)
        .map_err(|e| in_file(path, e))
}

pub(crate) fn run(a: &McDiffusionArgs) -> Result<Value, Error> {
    let mut spec: McSpecFile = json_file(&Some(a.spec.clone()))?
        .ok_or_else(|| Kind::Usage.error("missing Monte-Carlo specification file"))?;
    if let Some(mesh_path) = &a.mesh_file {
        let (verts, tris) = load_mesh_file(mesh_path, a.mesh_scale_m)?;
        match &mut spec.substrate {
            Substrate::TriangleMesh { vertices, triangles, .. } => {
                *vertices = verts;
                *triangles = tris;
            }
            _ => {
                return Err(Kind::Usage.error(
                    "--mesh-file requires a `triangle-mesh` substrate in the specification JSON",
                ));
            }
        }
    }
    let mut settings = spec.settings;
    if let Some(n) = a.mc_repeats {
        settings.mc_repeats = n;
    }
    if let Some(w) = a.walkers {
        settings.walkers = w;
    }
    if let Some(dt_us) = a.dt_us {
        settings.dt_s = dt_us * 1e-6;
    }
    if let Some(seed) = a.seed {
        settings.seed = seed;
    }
    if let Some(field) = a.field {
        settings.field_t = field;
    }
    if a.metal {
        settings.use_metal = true;
    }
    let sequence = a.seq_file.as_ref().map(|p| sequence_file(p, &settings)).transpose()?;
    if sequence.is_some() && spec.schedule.is_some() {
        return Err(Kind::Usage.error("give either `schedule` in the spec or `--seq-file`"));
    }
    let field_probe = if let Some(pts) = &spec.field_probe_m {
        Some(sample_field_hz(&spec.substrate, &settings, pts)?)
    } else {
        None
    };
    if a.bloch {
        let sequence = sequence.ok_or_else(|| {
            Kind::Usage.error("--bloch requires `--seq-file` with a Pulseq `.seq` sequence")
        })?;
        let (cycles, b0, b1) = (a.cycles.unwrap_or(1), a.b0.unwrap_or(0.0), a.b1.unwrap_or(1.0));
        let mut res = simulate_sequence(&spec.substrate, &sequence, settings, cycles, b0, b1)?;
        let warnings = std::mem::take(&mut res.warnings);
        let mut out = json!({
            "vlab": env!("CARGO_PKG_VERSION"),
            "solver": "mc-diffusion-bloch",
            "result": res,
        });
        if !warnings.is_empty() {
            out["warnings"] = json!(warnings);
        }
        if let Some(samples) = field_probe {
            out["field_probe"] = json!(
                samples
                    .into_iter()
                    .map(|(hz, region)| json!({"delta_f_hz": hz, "region": region}))
                    .collect::<Vec<_>>()
            );
        }
        return Ok(out);
    }

    let mut warnings = Vec::new();
    let schedule = if let Some(sequence) = &sequence {
        let from_file = sequence_schedule(sequence, settings.dt_s)?;
        if settings.refocus_times_s.is_empty() && !settings.refocus_b0 {
            settings.refocus_times_s = from_file.refocus_times_s;
        }
        warnings = from_file.warnings;
        from_file.schedule
    } else {
        spec.schedule.ok_or_else(|| {
            Kind::Usage.error("provide either `schedule` in spec JSON or `--seq-file`")
        })?
    };

    let mut res = simulate(&spec.substrate, &schedule, settings)?;
    warnings.append(&mut res.warnings);
    let mut out = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "mc-diffusion",
        "result": res,
    });
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    if let Some(samples) = field_probe {
        out["field_probe"] = json!(
            samples
                .into_iter()
                .map(|(hz, region)| json!({"delta_f_hz": hz, "region": region}))
                .collect::<Vec<_>>()
        );
    }
    Ok(out)
}
