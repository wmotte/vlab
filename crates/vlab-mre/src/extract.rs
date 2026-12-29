use serde::Serialize;
use std::f64::consts::{PI, TAU};
use vlab_primitives::complex::{cdiv_safe as c_div, cnorm2 as c_norm2};
use vlab_primitives::error::{Error, Kind};

const MAX_MRE_VOXELS: usize = 1 << 22;
/// Largest root-mean-square residual (rad) of a trusted fit over the phase offsets.
const MAX_FIT_RESIDUAL_RAD: f64 = 0.5;

/// Invert a symmetric 3x3 matrix; returns `None` if singular.
fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [c00 * inv, c01 * inv, c02 * inv],
        [
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
        ],
        [
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

/// Sign of the phase that a displacement along the gradient leaves in the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSign {
    /// `-2 pi int gamma G . u dt`: the images of `vlab image`, which hold `Mx - i My`.
    Image,
    /// `+2 pi int gamma G . u dt`: `vlab signal` and `vlab compartment`.
    Signal,
}

/// Displacement per voxel with the quality of its fit.
#[derive(Clone, Debug, Serialize)]
pub struct ExtractedWave {
    /// Complex displacement `U(r)` in metres, `[re, im]`; zero where `valid` is false.
    pub wave_re_im: Vec<[f64; 2]>,
    /// Root-mean-square residual of the fit over the offsets, rad. Three offsets always fit exactly.
    pub fit_residual_rad: Vec<f64>,
    /// Voxels with signal at every offset whose phases follow one vibration.
    pub valid: Vec<bool>,
    /// Phase amplitude up to which unwrapping over these offsets is right. Three or four offsets
    /// cannot show that a voxel lies above it; more offsets give a large residual.
    pub wrap_limit_rad: f64,
}

/// Extract the complex MRE displacement wave field `U(r)` from `N >= 3` complex images acquired at
/// mechanical trigger phase offsets `offsets_rad`.
///
/// The phase is unwrapped from each offset to the next and fitted with
/// `phase(theta) = c0 + Re[W * exp(i * theta)]`; `c0` takes up the static phase of B0 and coils.
/// `U` is `W` over `encoding_eff_rad_per_m`, with the sign of `phase_sign`.
pub fn extract_wave_field(
    phase_offset_images: &[&[[f64; 2]]],
    offsets_rad: &[f64],
    encoding_eff_rad_per_m: [f64; 2],
    phase_sign: PhaseSign,
) -> Result<ExtractedWave, Error> {
    let n_off = phase_offset_images.len();
    if n_off < 3 || offsets_rad.len() != n_off {
        return Err(Kind::Usage.error(
            "extract_wave_field requires >= 3 phase-offset images matching offsets_rad length",
        ));
    }
    let n_vox = phase_offset_images[0].len();
    if n_vox == 0 || n_vox > MAX_MRE_VOXELS {
        return Err(Kind::Usage.error("invalid voxel count in extract_wave_field"));
    }
    if phase_offset_images.iter().any(|img| img.len() != n_vox) {
        return Err(Kind::Usage.error("all phase-offset images must have the same voxel count"));
    }
    if !offsets_rad.iter().all(|v| v.is_finite())
        || !encoding_eff_rad_per_m[0].is_finite()
        || !encoding_eff_rad_per_m[1].is_finite()
        || c_norm2(encoding_eff_rad_per_m) <= 1e-24
    {
        return Err(Kind::Usage.error(
            "extract_wave_field requires finite offsets and non-zero encoding_eff_rad_per_m",
        ));
    }
    if phase_offset_images.iter().any(|img| img.iter().flatten().any(|v| !v.is_finite())) {
        return Err(Kind::Usage.error("phase-offset image contains non-finite value"));
    }

    // In the order of the offsets on the circle, so that neighbours differ least.
    let mut order: Vec<(f64, &[[f64; 2]])> = offsets_rad
        .iter()
        .map(|t| t.rem_euclid(TAU))
        .zip(phase_offset_images.iter().copied())
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let widest = (0..n_off)
        .map(|m| (0.5 * (order[(m + 1) % n_off].0 - order[m].0)).sin().abs())
        .fold(0.0, f64::max);

    // The 3x3 normal matrix for [1, cos(theta), -sin(theta)].
    let mut cos_v = Vec::with_capacity(n_off);
    let mut nsin_v = Vec::with_capacity(n_off);
    let mut ata = [[0.0; 3]; 3];
    for &(th, _) in &order {
        let (s, c) = th.sin_cos();
        let row = [1.0, c, -s];
        cos_v.push(c);
        nsin_v.push(-s);
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    let ata_inv = invert_3x3(ata)
        .ok_or_else(|| Kind::Usage.error("MRE offsets_rad do not span the first harmonic"))?;

    let xi = match phase_sign {
        PhaseSign::Signal => encoding_eff_rad_per_m,
        PhaseSign::Image => encoding_eff_rad_per_m.map(|v| -v),
    };
    let mut out = ExtractedWave {
        wave_re_im: vec![[0.0, 0.0]; n_vox],
        fit_residual_rad: vec![0.0; n_vox],
        valid: vec![false; n_vox],
        wrap_limit_rad: PI / (2.0 * widest),
    };
    let mut phase = vec![0.0; n_off];
    for vox in 0..n_vox {
        if order.iter().any(|(_, img)| c_norm2(img[vox]) <= 1e-60) {
            continue;
        }
        // The step to the next offset, the last one back to the first: together they must close.
        let step = |m: usize| {
            let (a, b) = (order[m].1[vox], order[(m + 1) % n_off].1[vox]);
            (b[1] * a[0] - b[0] * a[1]).atan2(b[0] * a[0] + b[1] * a[1])
        };
        for m in 1..n_off {
            phase[m] = phase[m - 1] + step(m - 1);
        }
        let closes = (phase[n_off - 1] + step(n_off - 1)).abs() < 1.0;
        let mut rhs = [0.0; 3];
        for (m, &p) in phase.iter().enumerate() {
            rhs[0] += p;
            rhs[1] += p * cos_v[m];
            rhs[2] += p * nsin_v[m];
        }
        let c = ata_inv.map(|row| row[0] * rhs[0] + row[1] * rhs[1] + row[2] * rhs[2]);
        let sq: f64 = (0..n_off)
            .map(|m| (phase[m] - c[0] - c[1] * cos_v[m] - c[2] * nsin_v[m]).powi(2))
            .sum();
        let residual = (sq / n_off as f64).sqrt();
        out.fit_residual_rad[vox] = residual;
        if closes && residual <= MAX_FIT_RESIDUAL_RAD {
            out.valid[vox] = true;
            out.wave_re_im[vox] = c_div([c[1], c[2]], xi);
        }
    }
    Ok(out)
}
