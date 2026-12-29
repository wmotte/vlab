use crate::common::{in_file, json_file, read};
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    image::{
        BalloonWindkesselParams, ContinuousFmriSpec, FmriSpec, ImagePhantom, ImageSettings,
        PhysioNoise, SliceOrder, shepp_logan, simulate_4d_fmri, simulate_4d_fmri_continuous,
    },
    seq,
};

#[derive(Args)]
pub(crate) struct FmriArgs {
    /// Pulseq `.seq` file executed per fMRI volume / slice.
    pub(crate) file: PathBuf,
    /// JSON file with 4D-fMRI parameters (`volume_tr_s`, `te_s`, `stimulus`, `activation_map`,
    /// optional `phantom`, `dims`, `fov_mm`, `balloon`, `physio`, `head_motion_per_vol`,
    /// `continuous`, `slice_order`, `slice_thickness_mm`).
    pub(crate) spec: PathBuf,
    /// Main field strength in tesla (default 7.0 T).
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Run pure 1-pool water Bloch evolution for speed.
    #[arg(long)]
    pub(crate) one_pool: bool,
    /// Use Apple Silicon Metal GPU acceleration when built with `--features metal`.
    #[arg(long)]
    pub(crate) metal: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FmriJsonSpec {
    volume_tr_s: f64,
    te_s: f64,
    stimulus: Vec<f64>,
    #[serde(default)]
    activation_map: Vec<f64>,
    #[serde(default)]
    phantom: Option<ImagePhantom>,
    #[serde(default)]
    dims: Option<[usize; 3]>,
    #[serde(default)]
    fov_mm: Option<[f64; 3]>,
    #[serde(default)]
    balloon: BalloonWindkesselParams,
    #[serde(default)]
    physio: PhysioNoise,
    #[serde(default)]
    head_motion_per_vol: Vec<[f64; 6]>,
    /// Enable continuous intra-volume motion + 2D multi-slice interleaved spin-history simulation.
    #[serde(default)]
    continuous: bool,
    #[serde(default)]
    slice_order: SliceOrder,
    #[serde(default = "default_flip_deg")]
    flip_angle_deg: f64,
    #[serde(default = "default_dummy_volumes")]
    dummy_volumes: usize,
    #[serde(default = "default_sub_slices")]
    sub_slices: usize,
    #[serde(default)]
    motion_times_s: Vec<f64>,
    #[serde(default)]
    motion_poses: Vec<[f64; 6]>,
    #[serde(default = "default_motion_knots")]
    intra_volume_motion_knots: usize,
    #[serde(default = "default_sub")]
    sub_voxels: [usize; 3],
}

fn default_flip_deg() -> f64 {
    70.0
}

fn default_dummy_volumes() -> usize {
    5
}

fn default_sub_slices() -> usize {
    5
}

fn default_motion_knots() -> usize {
    16
}

fn default_sub() -> [usize; 3] {
    [1, 1, 1]
}

pub(crate) fn run(a: &FmriArgs) -> Result<Value, Error> {
    let text = read(&a.file)?;
    let sequence = seq::parse(&text, a.field).map_err(|e| in_file(&a.file, e))?;
    let js: FmriJsonSpec = json_file(&Some(a.spec.clone()))?
        .ok_or_else(|| Kind::Usage.error("missing fMRI JSON spec"))?;
    let phantom = match js.phantom {
        Some(ph) => ph,
        None => {
            let dims = js.dims.unwrap_or([16, 16, 1]);
            let fov_mm = js.fov_mm.unwrap_or([192.0, 192.0, 5.0]);
            shepp_logan(dims, [fov_mm[0] * 1e-3, fov_mm[1] * 1e-3, fov_mm[2] * 1e-3])?
        }
    };
    let n_vox = phantom.voxel_count();
    let activation_map = if js.activation_map.is_empty() {
        let mut m = vec![0.0; n_vox];
        let mid = n_vox / 2;
        if mid < n_vox {
            m[mid] = 1.0;
        }
        m
    } else {
        js.activation_map
    };
    let n_volumes = js.stimulus.len();
    let image_settings = ImageSettings {
        sub_voxels: js.sub_voxels,
        one_pool: a.one_pool,
        field_t: a.field,
        use_metal: a.metal,
        include_kspace: false,
        ..ImageSettings::default()
    };
    let base = FmriSpec {
        volume_tr_s: js.volume_tr_s,
        n_volumes,
        te_s: js.te_s,
        stimulus: js.stimulus,
        activation_map,
        balloon: js.balloon,
        physio: js.physio,
        head_motion_per_vol: js.head_motion_per_vol,
        image_settings,
    };
    if js.continuous {
        let cont = ContinuousFmriSpec {
            base,
            slice_order: js.slice_order,
            flip_angle_deg: js.flip_angle_deg,
            dummy_volumes: js.dummy_volumes,
            sub_slices: js.sub_slices,
            motion_times_s: js.motion_times_s,
            motion_poses: js.motion_poses,
            intra_volume_motion_knots: js.intra_volume_motion_knots,
        };
        let res = simulate_4d_fmri_continuous(&sequence, &phantom, &cont)?;
        Ok(json!({
            "vlab": env!("CARGO_PKG_VERSION"),
            "solver": "4d-fmri-continuous",
            "result": res,
        }))
    } else {
        let res = simulate_4d_fmri(&sequence, &phantom, &base)?;
        Ok(json!({
            "vlab": env!("CARGO_PKG_VERSION"),
            "solver": "4d-fmri",
            "result": res,
        }))
    }
}
