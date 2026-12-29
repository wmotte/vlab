//! The routes under `/api/editor/`.

use super::{compile, import, project::Project, view};
use serde::Deserialize;
use serde_json::{Value, json};
use vlab_core::{
    error::{Error, Kind},
    safety::{self, Coil, Scanner, nerves::GradientSystem},
    seq,
};
use vlab_image::{
    ImageSettings, ReconMethod, birdcage_coil_maps, brain_slice, rat_brain_slice, shepp_logan,
    simulate_image, sphere_phantom,
};

/// Ready-made designs, in the order of the menu.
pub const TEMPLATES: [(&str, &str); 9] = [
    ("gre", include_str!("templates/gre.json")),
    ("se", include_str!("templates/se.json")),
    ("tse", include_str!("templates/tse.json")),
    ("epi", include_str!("templates/epi.json")),
    ("bssfp", include_str!("templates/bssfp.json")),
    ("ir", include_str!("templates/ir.json")),
    ("radial", include_str!("templates/radial.json")),
    ("spiral", include_str!("templates/spiral.json")),
    ("rat", include_str!("templates/rat.json")),
];

const COIL_7T: &str = include_str!("../../../../data/coil_nova.json");
const COIL_3T: &str = include_str!("../../../../data/hardware/coil_3t_head.json");
const COIL_RAT: &str = include_str!("../../../../data/hardware/coil_preclinical_7t_volume.json");
const GRADIENTS_RAT: &str = include_str!("../../../../data/hardware/bruker_7t_bga12s_hp.json");
const GRADIENTS_7T: &str = include_str!("../../../../data/gradients_7t.json");
const GRADIENTS_3T: &str = include_str!("../../../../data/hardware/gradients_3t_clinical.json");

/// Points in the object times readout samples; beyond this a scan takes many minutes.
const MAX_WORK: f64 = 6e9;

fn read<'a, T: Deserialize<'a>>(body: &'a [u8], what: &str) -> Result<T, Error> {
    serde_json::from_slice(body).map_err(|e| Kind::Usage.error(format!("invalid {what}: {e}")))
}

/// A scanner by name, or files the user pasted.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hardware {
    #[serde(default)]
    scanner: String,
    #[serde(default)]
    coil: Option<Coil>,
    #[serde(default)]
    gradients: Option<GradientSystem>,
}

impl Hardware {
    fn parts(self) -> Result<(Coil, Option<GradientSystem>), Error> {
        let preset = match self.scanner.as_str() {
            "7t" => Some((COIL_7T, GRADIENTS_7T)),
            "3t" => Some((COIL_3T, GRADIENTS_3T)),
            "7t-rat" => Some((COIL_RAT, GRADIENTS_RAT)),
            "" | "none" | "custom" => None,
            other => return Err(Kind::Usage.error(format!("unknown scanner ‘{other}’"))),
        };
        let Some((coil, gradients)) = preset else {
            return Ok((self.coil.unwrap_or_default(), self.gradients));
        };
        Ok((read(coil.as_bytes(), "coil")?, Some(read(gradients.as_bytes(), "gradients")?)))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompileRequest {
    project: Value,
    #[serde(default)]
    hardware: Hardware,
}

/// Every key of what was sent must come back when the project is written again. Otherwise the
/// reader skipped a field, such as a misspelt one in a file edited by hand.
fn skipped(sent: &Value, kept: &Value, path: &str) -> Option<String> {
    match (sent, kept) {
        (Value::Object(a), Value::Object(b)) => a.iter().find_map(|(key, v)| {
            let path = format!("{path}{}{key}", if path.is_empty() { "" } else { "." });
            match b.get(key) {
                Some(w) => skipped(v, w, &path),
                // Left out on writing because it says nothing.
                None if v.is_null() || *v == json!(0) || *v == json!("") || *v == json!({}) => None,
                None => Some(path),
            }
        }),
        (Value::Array(a), Value::Array(b)) => a
            .iter()
            .zip(b)
            .enumerate()
            .find_map(|(i, (v, w))| skipped(v, w, &format!("{path}[{i}]"))),
        _ => None,
    }
}

fn project(value: Value) -> Result<Project, Error> {
    let project: Project = Project::deserialize(&value)
        .map_err(|e| Kind::Usage.error(format!("this is no valid sequence project: {e}")))?;
    let kept = serde_json::to_value(&project)
        .map_err(|e| Kind::Usage.error(format!("cannot write the project again: {e}")))?;
    match skipped(&value, &kept, "") {
        Some(path) => Err(Kind::Usage.error(format!("the project has an unknown field {path}"))),
        None => Ok(project),
    }
}

/// A mistake in the design is an ordinary answer: it happens while someone types.
pub fn compile(body: &[u8]) -> Result<Value, Error> {
    let request: CompileRequest = read(body, "request")?;
    let project = project(request.project)?;
    let made = match compile::compile(&project) {
        Ok(made) => made,
        Err(problem) => return Ok(json!({"problem": problem})),
    };
    let parsed = match seq::parse(&made.text, project.field_t) {
        Ok(parsed) => parsed,
        Err(e) => return Ok(json!({"problem": compile::Problem::general("file", e.message)})),
    };
    let (coil, gradients) = request.hardware.parts()?;
    let scanner = Scanner { gradients: gradients.as_ref(), ..Scanner::default() };
    let safety = safety::check_with(&parsed, &coil, &scanner)?;
    Ok(json!({
        "seq_text": made.text,
        "nodes": made.nodes,
        "warnings": made.warnings,
        "values": made.values,
        "params": made.params,
        "fov_mm": made.fov_mm,
        "matrix": made.matrix,
        "view": view::view(&parsed),
        "safety": safety,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportRequest {
    seq_text: String,
    field_t: f64,
}

pub fn import(body: &[u8]) -> Result<Value, Error> {
    let request: ImportRequest = read(body, "request")?;
    let (project, notes) = import::import(&request.seq_text, request.field_t)?;
    Ok(json!({"project": project, "notes": notes}))
}

pub fn templates() -> Result<Value, Error> {
    let mut list = Vec::new();
    for (key, text) in TEMPLATES {
        let project: Value = read(text.as_bytes(), key)?;
        // What the design was made for: its scanner and the object that fits its field of view.
        let (scanner, phantom) =
            if key == "rat" { ("7t-rat", "rat-brain") } else { ("7t", "brain-7t") };
        // Spoiling adds up over the repetitions, and too few points through the slice undo it.
        let points = if ["gre", "radial", "spiral"].contains(&key) { 33 } else { 17 };
        list.push(json!({"key": key, "project": project, "scanner": scanner, "phantom": phantom,
                         "points": points}));
    }
    Ok(Value::Array(list))
}

fn one() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScanRequest {
    seq_text: String,
    field_t: f64,
    fov_mm: [f64; 3],
    matrix: [usize; 2],
    phantom: String,
    #[serde(default = "one")]
    coils: usize,
    /// Points per voxel along each in-plane axis and through the slice. Spoilers and the slice
    /// profile need many through the slice.
    points: [usize; 2],
    /// Average over the whole voxel instead, with as many points as that takes.
    #[serde(default)]
    whole_voxels: bool,
    /// Signal-to-noise ratio of a voxel of pure water with all its magnetisation in the
    /// transverse plane; 0 leaves the noise out.
    #[serde(default)]
    snr: f64,
    #[serde(default)]
    dummies: usize,
    #[serde(default)]
    bound_pool: bool,
}

pub fn scan(body: &[u8]) -> Result<Value, Error> {
    let r: ScanRequest = read(body, "request")?;
    let usage = |m: &str| Err(Kind::Usage.error(m));
    let [nx, ny] = r.matrix;
    if !(4..=256).contains(&nx) || !(4..=256).contains(&ny) {
        return usage("the image matrix runs from 4 to 256");
    }
    let [plane, slice] = r.points;
    if !(1..=8).contains(&plane) || !(1..=128).contains(&slice) {
        return usage("use 1 to 8 points per voxel in the plane and 1 to 128 through the slice");
    }
    if !(1..=16).contains(&r.coils) || r.dummies > 100 {
        return usage("use 1 to 16 coils and at most 100 preparation cycles");
    }
    if !(0.0..=1e6).contains(&r.snr) {
        return usage("the signal-to-noise ratio runs from 0 (no noise) to 1000000");
    }
    let sequence = seq::parse(&r.seq_text, r.field_t)?;
    let samples: usize =
        sequence.blocks.iter().filter_map(|b| b.adc).map(|a| sequence.adc[a].samples).sum();
    if samples == 0 {
        return Err(Kind::Refused.error("the sequence reads out no signal"));
    }
    let dims = [nx, ny, 1];
    let fov = r.fov_mm.map(|v| v * 1e-3);
    let mut phantom = match r.phantom.as_str() {
        "brain" => brain_slice(dims, fov, None, false, false)?,
        "brain-7t" => brain_slice(dims, fov, None, false, true)?,
        "rat-brain" => rat_brain_slice(dims, fov)?,
        "shepp-logan" => shepp_logan(dims, fov)?,
        "sphere" => sphere_phantom(
            dims,
            fov,
            0.35 * fov[0].min(fov[1]),
            vlab_core::tissue::Tissue::water(1.0, 1.0, 0.08, 0.04),
        )?,
        other => return usage(&format!("unknown phantom ‘{other}’")),
    };
    let filled = phantom.m0.iter().filter(|m| **m > 0.0).count();
    if samples as f64 * (filled * plane * plane * slice) as f64 > MAX_WORK {
        return Err(Kind::Refused.error(
            "this scan would take many minutes here; lower the matrix or the points per voxel, or \
             export the file and use the command line",
        ));
    }
    if r.coils > 1 {
        phantom.coil_maps = birdcage_coil_maps(dims, fov, r.coils)?;
    }
    let settings = ImageSettings {
        one_pool: !r.bound_pool,
        whole_voxels: r.whole_voxels,
        sub_voxels: if r.whole_voxels { [1; 3] } else { [plane, plane, slice] },
        dummies: r.dummies,
        include_complex_image: true,
        field_t: r.field_t,
        // The transform averages over the samples, and so divides their noise by the root.
        noise_sigma: if r.snr > 0.0 { (samples as f64).sqrt() / r.snr } else { 0.0 },
        recon: ReconMethod::Auto,
        ..ImageSettings::default()
    };
    let started = std::time::Instant::now();
    let result = simulate_image(&sequence, &phantom, &settings)?;
    let seconds = started.elapsed().as_secs_f64();

    // The strongest sample of the first coil in each cell of the grid.
    let mut grid = vec![0.0_f64; nx * ny];
    if let Some(kspace) = &result.kspace {
        for (k, coils) in result.k_per_m.iter().zip(kspace) {
            let s = coils[0];
            let cell = |k: f64, fov: f64, n: usize| (k * fov).round() + (n / 2) as f64;
            let (x, y) = (cell(k[0], fov[0], nx), cell(k[1], fov[1], ny));
            if x >= 0.0 && y >= 0.0 && x < nx as f64 && y < ny as f64 {
                let c = &mut grid[y as usize * nx + x as usize];
                *c = c.max(s[0].hypot(s[1]));
            }
        }
    }
    let phase: Vec<f64> =
        result.complex_image.iter().flatten().map(|v| v[1].atan2(v[0]).to_degrees()).collect();
    Ok(json!({
        "nx": nx,
        "ny": ny,
        "magnitude": result.magnitude,
        "phase": phase,
        "kspace": grid,
        "truth": phantom.m0,
        "active_voxels": result.active_voxels,
        "spins": result.active_spins,
        "samples": result.adc_samples,
        "recon": result.recon_method,
        "seconds": seconds,
        "warnings": result
            .warnings
            .iter()
            .map(|w| w.replace("--sub-voxels", "points per voxel"))
            .collect::<Vec<_>>(),
    }))
}
