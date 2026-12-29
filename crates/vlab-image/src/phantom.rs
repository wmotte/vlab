//! Built-in analytical 2D/3D MRI phantoms (Shepp-Logan, brain slice with optional focal lesion,
//! uniform sphere/disk) and synthetic phased-array receive sensitivity maps.

use super::{ImagePhantom, MAX_COIL_VALUES, MAX_VOXELS};
use std::{collections::BTreeMap, f64::consts::TAU};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::TwoPool;
use vlab_primitives::tissue::Tissue;

/// Realistic 7T default brain tissue palette (CSF, GM, WM, deep GM, focal lesion) when no CSV
/// table is supplied. Parameters match `data/brain_7t.csv` (including intrinsic `r1_water`
/// so two-pool MT longitudinal recovery reproduces observed 7T T1).
fn default_7t_palette() -> Vec<Tissue> {
    let make = |m0, t1, t2, t2s, f, k, r1_w, r1_b, t2b| Tissue {
        m0,
        t1,
        t2,
        t2star: t2s,
        pools: TwoPool {
            bound_fraction: f,
            k_bound_to_water: k,
            r1_water: r1_w,
            r1_bound: r1_b,
            t2_water: t2,
            t2_bound: t2b,
            bound_freq_offset_hz: 0.0,
        },
    };
    vec![
        // 0: CSF (free water, data/brain_7t.csv)
        Tissue::water(1.00, 4.425, 0.141, 0.100),
        // 1: GM (cortical grey matter, data/brain_7t.csv)
        make(0.81, 2.033, 0.055, 0.0332, 0.096, 7.396, 0.370, 1.85, 70e-6),
        // 2: WM (white matter, data/brain_7t.csv)
        make(0.71, 1.292, 0.046, 0.0268, 0.268, 5.580, 0.406, 2.00, 70e-6),
        // 3: Deep GM (striatum / thalamus, iron-rich 7T)
        make(0.78, 1.550, 0.042, 0.0200, 0.130, 6.500, 0.480, 1.90, 70e-6),
        // 4: Focal cortical lesion (FCD-like: elevated T1/T2/T2*, reduced myelin MT)
        make(0.84, 2.150, 0.068, 0.0400, 0.055, 6.000, 0.380, 1.85, 70e-6),
    ]
}

/// 2D/3D Modified Shepp-Logan phantom mapped to realistic 7T MRI tissues (CSF, GM, WM, deep GM,
/// focal lesion) so every contrast weighting (T1w, T2w, PDw, MT, T2*) is physically meaningful.
pub fn shepp_logan(dims: [usize; 3], fov_m: [f64; 3]) -> Result<ImagePhantom, Error> {
    check_grid(dims, fov_m)?;
    let tissues = default_7t_palette();
    let n = dims[0] * dims[1] * dims[2];
    let mut m0 = vec![0.0_f64; n];
    let mut tissue_idx = vec![0usize; n];
    struct Ellipsoid {
        c: [f64; 3],
        a: [f64; 3],
        deg: f64,
        ti: usize,
        rho: f64,
    }
    let e = |c, a, deg, ti, rho| Ellipsoid { c, a, deg, ti, rho };
    let ellipsoids: [Ellipsoid; 10] = [
        // Outer cortex shell (GM)
        e([0.0, 0.0, 0.0], [0.69, 0.92, 0.90], 0.0, 1, 0.85),
        // Inner white matter core (WM)
        e([0.0, -0.0184, 0.0], [0.6624, 0.874, 0.86], 0.0, 2, 0.72),
        // Right ventricle (CSF)
        e([0.22, 0.0, 0.0], [0.11, 0.31, 0.35], -18.0, 0, 1.00),
        // Left ventricle (CSF)
        e([-0.22, 0.0, 0.0], [0.16, 0.41, 0.35], 18.0, 0, 1.00),
        // Superior deep GM structure
        e([0.0, 0.35, 0.0], [0.21, 0.25, 0.30], 0.0, 3, 0.78),
        // Central deep GM
        e([0.0, 0.10, 0.0], [0.046, 0.046, 0.15], 0.0, 3, 0.82),
        // Inferior deep GM
        e([0.0, -0.10, 0.0], [0.046, 0.046, 0.15], 0.0, 3, 0.82),
        // Three small focal structures (lesion-like contrast probes)
        e([-0.08, -0.605, 0.0], [0.046, 0.023, 0.12], 0.0, 4, 0.90),
        e([0.0, -0.606, 0.0], [0.023, 0.023, 0.12], 0.0, 4, 0.90),
        e([0.06, -0.605, 0.0], [0.023, 0.046, 0.12], 0.0, 4, 0.90),
    ];

    let [nx, ny, nz] = dims;
    let half_fov = [0.5 * fov_m[0], 0.5 * fov_m[1], 0.5 * fov_m[2]];
    let mut phantom = ImagePhantom { dims, fov_m, tissues, ..ImagePhantom::default() };
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = phantom.voxel_center_m(ix, iy, iz);
                let x = p[0] / half_fov[0];
                let y = p[1] / half_fov[1];
                let z = if nz == 1 { 0.0 } else { p[2] / half_fov[2] };
                let idx = (iz * ny + iy) * nx + ix;
                for el in &ellipsoids {
                    let (s, c) = el.deg.to_radians().sin_cos();
                    let dx = x - el.c[0];
                    let dy = y - el.c[1];
                    let dz = z - el.c[2];
                    let rx = (dx * c + dy * s) / el.a[0];
                    let ry = (-dx * s + dy * c) / el.a[1];
                    let rz = dz / el.a[2];
                    if rx * rx + ry * ry + rz * rz <= 1.0 {
                        tissue_idx[idx] = el.ti;
                        m0[idx] = el.rho;
                    }
                }
            }
        }
    }
    phantom.m0 = m0;
    phantom.tissue_idx = tissue_idx;
    Ok(phantom)
}

/// Concentric 2D/3D anatomical brain phantom using tissues from `table` (or 7T defaults)
/// with realistic cortical ribbon (GM), white matter core (WM), central ventricles (CSF),
/// and an optional focal cortical dysplasia (FCD) lesion + smooth 7T B0/B1+ inhomogeneity.
pub fn brain_slice(
    dims: [usize; 3],
    fov_m: [f64; 3],
    table: Option<&BTreeMap<String, Tissue>>,
    with_lesion: bool,
    with_7t_fields: bool,
) -> Result<ImagePhantom, Error> {
    check_grid(dims, fov_m)?;
    let fallback = default_7t_palette();
    let pick = |name: &str, def_idx: usize| -> Tissue {
        table.and_then(|t| t.get(name)).copied().unwrap_or(fallback[def_idx])
    };
    let tissues = vec![pick("CSF", 0), pick("GM", 1), pick("WM", 2), pick("FCD_GM", 4)];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut m0 = vec![0.0_f64; n];
    let mut tissue_idx = vec![0usize; n];
    let mut b0_hz = if with_7t_fields { vec![0.0_f64; n] } else { Vec::new() };
    let mut b1_rel = if with_7t_fields { vec![1.0_f64; n] } else { Vec::new() };

    let mut phantom =
        ImagePhantom { dims, fov_m, tissues: tissues.clone(), ..ImagePhantom::default() };
    let half = [0.5 * fov_m[0], 0.5 * fov_m[1], 0.5 * fov_m[2]];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = phantom.voxel_center_m(ix, iy, iz);
                let x = p[0] / half[0];
                let y = p[1] / half[1];
                let z = if nz == 1 { 0.0 } else { p[2] / half[2] };
                let idx = (iz * ny + iy) * nx + ix;
                let r_head = (x / 0.72).powi(2) + (y / 0.86).powi(2) + (z / 0.85).powi(2);
                if r_head <= 1.0 {
                    // Cortical GM outer ribbon
                    let ti = if r_head <= 0.76 {
                        // White matter core, with butterfly ventricles (CSF) inside
                        let vr = ((x.abs() - 0.14) / 0.10).powi(2)
                            + ((y - 0.04) / 0.24).powi(2)
                            + (z / 0.30).powi(2);
                        if vr <= 1.0 { 0 } else { 2 }
                    } else {
                        1
                    };
                    let ti = if with_lesion {
                        let lr = ((x - 0.50) / 0.10).powi(2)
                            + ((y - 0.36) / 0.10).powi(2)
                            + (z / 0.20).powi(2);
                        if lr <= 1.0 { 3 } else { ti }
                    } else {
                        ti
                    };
                    tissue_idx[idx] = ti;
                    m0[idx] = tissues[ti].m0;
                    if with_7t_fields {
                        // Typical 7T central B1+ brightening & frontal-sinus B0 dipole gradient
                        let r2 = x * x + y * y;
                        b1_rel[idx] = (1.15 - 0.45 * r2).clamp(0.45, 1.30);
                        let sin_r2 = ((x) * (x) + (y - 0.72) * (y - 0.72) + 0.08).max(0.08);
                        b0_hz[idx] = 28.0 * (0.08 / sin_r2) - 10.0 * y;
                    }
                }
            }
        }
    }
    phantom.m0 = m0;
    phantom.tissue_idx = tissue_idx;
    phantom.b0_hz = b0_hz;
    phantom.b1_rel = b1_rel;
    Ok(phantom)
}

/// A slice cut from the Waxholm Space atlas; row 0 is ventral.
#[derive(serde::Deserialize)]
struct RatSlice {
    voxel_mm: f64,
    tissues: Vec<String>,
    /// 0 outside the brain, else the place in `tissues` counted from 1.
    rows: Vec<String>,
    b0_hz: Vec<Vec<f64>>,
    b0_slope_hz_per_mm: Vec<Vec<f64>>,
}

/// Coronal slice of a rat brain in vivo at 7 T, with x to the right and y dorsal: regions of the
/// Waxholm Space atlas (0.2 mm), relaxation from `data/rat_7t_invivo.csv` and the computed main
/// field after shimming. The brain is 16 mm wide and lies in the middle of the field of view.
pub fn rat_brain_slice(dims: [usize; 3], fov_m: [f64; 3]) -> Result<ImagePhantom, Error> {
    check_grid(dims, fov_m)?;
    if dims[2] != 1 {
        return Err(Kind::Usage.error("the rat brain is a single slice: use one voxel along z"));
    }
    if fov_m[0].max(fov_m[1]) > 0.06 {
        return Err(Kind::Usage.error(
            "the rat brain is 16 mm wide: use a field of view of at most 60 mm, such as 19.2 mm",
        ));
    }
    let slice: RatSlice = serde_json::from_str(include_str!("../../../data/rat_brain_slice.json"))
        .map_err(|e| Kind::File.error(format!("data/rat_brain_slice.json: {e}")))?;
    let table = vlab_primitives::tissue::from_reader(
        std::path::Path::new("data/rat_7t_invivo.csv"),
        include_str!("../../../data/rat_7t_invivo.csv").as_bytes(),
    )?;
    let tissues = slice
        .tissues
        .iter()
        .map(|name| {
            table.get(name).copied().ok_or_else(|| {
                Kind::File.error(format!("data/rat_7t_invivo.csv has no tissue {name}"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let n = dims[0] * dims[1];
    let mut phantom = ImagePhantom {
        dims,
        fov_m,
        m0: vec![0.0; n],
        tissue_idx: vec![0; n],
        b0_hz: vec![0.0; n],
        b0_grad_z_hz_per_m: vec![0.0; n],
        ..ImagePhantom::default()
    };
    let (rows, columns) = (slice.rows.len() as f64, slice.rows[0].len() as f64);
    // The atlas voxel that holds the centre of an image voxel.
    let nearest = |m: f64, count: f64| {
        let i = (m * 1e3 / slice.voxel_mm + 0.5 * count + 1e-6).floor();
        (0.0..count).contains(&i).then_some(i as usize)
    };
    for iy in 0..dims[1] {
        for ix in 0..dims[0] {
            let p = phantom.voxel_center_m(ix, iy, 0);
            let (Some(x), Some(y)) = (nearest(p[0], columns), nearest(p[1], rows)) else {
                continue;
            };
            let label = usize::from(slice.rows[y].as_bytes()[x] - b'0');
            if label > 0 {
                let i = iy * dims[0] + ix;
                phantom.tissue_idx[i] = label - 1;
                phantom.m0[i] = tissues[label - 1].m0;
                phantom.b0_hz[i] = slice.b0_hz[y][x];
                phantom.b0_grad_z_hz_per_m[i] = 1e3 * slice.b0_slope_hz_per_mm[y][x];
            }
        }
    }
    phantom.tissues = tissues;
    Ok(phantom)
}

/// Uniform disk (`nz == 1`) or sphere (`nz > 1`) phantom of given radius (m) and tissue.
/// Ideal for exact PSF, off-resonance shift, and Parseval energy verification.
pub fn sphere_phantom(
    dims: [usize; 3],
    fov_m: [f64; 3],
    radius_m: f64,
    tissue: Tissue,
) -> Result<ImagePhantom, Error> {
    check_grid(dims, fov_m)?;
    if !radius_m.is_finite() || radius_m <= 0.0 {
        return Err(Kind::Usage.error("radius_m must be finite and > 0"));
    }
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut m0 = vec![0.0_f64; n];
    let tissue_idx = vec![0usize; n];
    let mut phantom =
        ImagePhantom { dims, fov_m, tissues: vec![tissue], tissue_idx, ..ImagePhantom::default() };
    let r2 = radius_m * radius_m;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = phantom.voxel_center_m(ix, iy, iz);
                if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= r2 {
                    m0[(iz * ny + iy) * nx + ix] = tissue.m0;
                }
            }
        }
    }
    phantom.m0 = m0;
    Ok(phantom)
}

/// Synthetic phased-array receive coil sensitivity maps (`n_coils` surface elements arranged on a
/// ring around the FOV with smooth radial attenuation and azimuthal phase).
pub fn birdcage_coil_maps(
    dims: [usize; 3],
    fov_m: [f64; 3],
    n_coils: usize,
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    check_grid(dims, fov_m)?;
    if n_coils == 0 || n_coils > 64 {
        return Err(Kind::Usage.error("n_coils must be in 1..=64"));
    }
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if n * n_coils > MAX_COIL_VALUES {
        return Err(Kind::Refused.error("voxels * coils exceeds memory limit"));
    }
    if n_coils == 1 {
        return Ok(vec![vec![[1.0, 0.0]; n]]);
    }
    let radius = 0.65 * fov_m[0].max(fov_m[1]);
    let sigma = 0.55 * radius;
    let inv_2s2 = 0.5 / (sigma * sigma);
    let dummy = ImagePhantom {
        dims,
        fov_m,
        tissues: vec![Tissue::water(1.0, 1.0, 0.1, 0.1)],
        m0: vec![0.0; n],
        tissue_idx: vec![0; n],
        ..ImagePhantom::default()
    };
    let mut maps = vec![vec![[0.0; 2]; n]; n_coils];
    for (c, cmap) in maps.iter_mut().enumerate() {
        let ang = TAU * (c as f64) / (n_coils as f64);
        let cx = radius * ang.cos();
        let cy = radius * ang.sin();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let p = dummy.voxel_center_m(ix, iy, iz);
                    let dx = p[0] - cx;
                    let dy = p[1] - cy;
                    let d2 = dx * dx + dy * dy + 0.25 * p[2] * p[2];
                    let mag = (-d2 * inv_2s2).exp();
                    let phase = (p[1] - cy).atan2(p[0] - cx) - ang;
                    let (s, co) = phase.sin_cos();
                    cmap[(iz * ny + iy) * nx + ix] = [mag * co, mag * s];
                }
            }
        }
    }
    // Normalize RSS sensitivity to 1.0 at the centre for clean image scaling.
    let mid = ((nz / 2) * ny + (ny / 2)) * nx + (nx / 2);
    let rss0 = maps.iter().map(|m| m[mid][0].powi(2) + m[mid][1].powi(2)).sum::<f64>().sqrt();
    if rss0 > 1e-12 {
        let inv = 1.0 / rss0;
        for m in &mut maps {
            for v in m {
                v[0] *= inv;
                v[1] *= inv;
            }
        }
    }
    Ok(maps)
}

fn check_grid(dims: [usize; 3], fov_m: [f64; 3]) -> Result<(), Error> {
    if dims.contains(&0) {
        return Err(Kind::Usage.error("phantom dims must all be >= 1"));
    }
    if !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Kind::Usage.error("phantom fov_m must be three positive finite numbers"));
    }
    let voxels = dims.iter().try_fold(1usize, |p, &n| p.checked_mul(n));
    if voxels.is_none_or(|n| n > MAX_VOXELS) {
        return Err(Kind::Refused.error(format!("a phantom has at most {MAX_VOXELS} voxels")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At the voxel size of the atlas every voxel must come back once, the right way up.
    #[test]
    fn the_rat_brain_keeps_its_anatomy() {
        let ph = rat_brain_slice([96, 96, 1], [0.0192, 0.0192, 1e-3]).unwrap();
        assert_eq!(ph.m0.iter().filter(|m| **m > 0.0).count(), 3770);
        let centre = |tissue: usize| {
            let at: Vec<_> =
                (0..96 * 96).filter(|i| ph.m0[*i] > 0.0 && ph.tissue_idx[*i] == tissue).collect();
            let mean = |f: &dyn Fn(usize) -> usize| {
                at.iter().map(|i| f(*i) as f64).sum::<f64>() / at.len() as f64
            };
            [mean(&|i| i % 96), mean(&|i| i / 96)]
        };
        let (hippocampus, thalamus) = (centre(3), centre(4));
        assert!(hippocampus[1] > thalamus[1] + 5.0, "{hippocampus:?} {thalamus:?}");
        assert!((hippocampus[0] - 48.0).abs() < 2.0 && (thalamus[0] - 48.0).abs() < 2.0);
        assert!(rat_brain_slice([96, 96, 1], [0.22, 0.22, 1e-3]).is_err());
        assert!(rat_brain_slice([96, 96, 2], [0.0192, 0.0192, 1e-3]).is_err());
    }
}
