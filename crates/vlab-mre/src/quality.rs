//! Diagnostics before inversion. Never silently unwrap or change axis order.
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::complex::{cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualitySpec {
    pub dims: [usize; 3],
    pub voxel_m: [f64; 3],
    pub valid: Vec<bool>,
    pub wave_xyz_re_im: Vec<[[f64; 2]; 3]>,
    pub noise_m: Option<f64>,
    /// Optional raw spatial phase maps, one per encoding and offset.
    #[serde(default)]
    pub phase_rad: Vec<Vec<f64>>,
}

#[derive(Serialize, Debug)]
pub struct Orientation {
    pub axes: [usize; 3],
    pub signs: [i8; 3],
    pub divergence_to_curl_power: f64,
}

#[derive(Serialize, Debug)]
pub struct Quality {
    pub phase_status: &'static str,
    pub phase_jumps: usize,
    pub interior_voxels: usize,
    pub orientation: Option<Orientation>,
    pub best_to_next: Option<f64>,
    pub rms_snr: Option<f64>,
    pub gradient_wavelength_m: Option<f64>,
    pub warnings: Vec<&'static str>,
}

pub fn quality(s: &QualitySpec) -> Result<Quality, Error> {
    let [nx, ny, nz] = s.dims;
    let n = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).unwrap_or(0);
    if s.dims.iter().any(|&v| v < 3)
        || n == 0
        || n > crate::invert::MAX_MRE_VOXELS
        || s.valid.len() != n
        || s.wave_xyz_re_im.len() != n
        || !s.wave_xyz_re_im.iter().flatten().flatten().all(|v| v.is_finite())
        || s.phase_rad.iter().any(|p| p.len() != n || !p.iter().all(|v| v.is_finite()))
        || !s.voxel_m.iter().all(|&v| v.is_finite() && v > 0.)
        || s.noise_m.is_some_and(|v| v <= 0. || !v.is_finite())
    {
        return Err(Kind::Usage.error(
            "quality requires finite 3D maps, a matching mask, positive spacing and noise",
        ));
    }
    let stride = [1, nx, nx * ny];
    let axes = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let signs = [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]];
    let mut scores = [[0.; 2]; 24];
    let (mut jumps, mut outside, mut count) = (0, false, 0);
    let (mut power, mut gradient) = (0., 0.);
    for (i, u) in s.wave_xyz_re_im.iter().enumerate() {
        if !s.valid[i] {
            continue;
        }
        let p = [i % nx, (i / nx) % ny, i / (nx * ny)];
        for phase in &s.phase_rad {
            outside |= phase[i].abs() > PI;
            for a in 0..3 {
                if p[a] > 0
                    && s.valid[i - stride[a]]
                    && (phase[i] - phase[i - stride[a]]).abs() > PI
                {
                    jumps += 1
                }
            }
        }
        if (0..3).any(|a| {
            p[a] == 0 || p[a] + 1 == s.dims[a] || !s.valid[i - stride[a]] || !s.valid[i + stride[a]]
        }) {
            continue;
        }
        count += 1;
        power += u.iter().copied().map(cnorm2).sum::<f64>();
        let g = [0, 1, 2].map(|c| {
            [0, 1, 2].map(|a| {
                let d = stride[a];
                csub(s.wave_xyz_re_im[i + d][c], s.wave_xyz_re_im[i - d][c])
                    .map(|v| v / (2. * s.voxel_m[a]))
            })
        });
        gradient += g.iter().flatten().copied().map(cnorm2).sum::<f64>();
        for (k, score) in scores.iter_mut().enumerate() {
            let v =
                |a: usize, b: usize, j: usize| g[axes[k / 4][a]][b][j] * f64::from(signs[k % 4][a]);
            for j in 0..2 {
                score[0] += (v(0, 0, j) + v(1, 1, j) + v(2, 2, j)).powi(2);
                for a in 0..3 {
                    let b = (a + 1) % 3;
                    score[1] += (v(a, b, j) - v(b, a, j)).powi(2);
                }
            }
        }
    }
    if count == 0 || !power.is_finite() || !gradient.is_finite() {
        return Err(Kind::Usage.error("no usable interior or wave power overflow"));
    }
    let mut order: Vec<_> = scores
        .iter()
        .enumerate()
        .filter_map(|(k, &[d, r])| {
            let ratio = d / r;
            ratio.is_finite().then_some(Orientation {
                axes: axes[k / 4],
                signs: signs[k % 4],
                divergence_to_curl_power: ratio,
            })
        })
        .collect();
    order.sort_by(|x, y| x.divergence_to_curl_power.total_cmp(&y.divergence_to_curl_power));
    let ratio = order
        .get(1)
        .map(|b| order[0].divergence_to_curl_power / b.divergence_to_curl_power)
        .filter(|v| v.is_finite());
    let mut warnings = Vec::new();
    if ratio.is_none_or(|v| v > 0.5) {
        warnings.push("ambiguous_orientation")
    }
    let snr = s
        .noise_m
        .map(|noise| (power / (3. * count as f64)).sqrt() / noise)
        .filter(|x| x.is_finite());
    if snr.is_none_or(|x| x < 10.) {
        warnings.push("snr_unknown_or_below_10")
    }
    let wavelength = (gradient > 0.)
        .then(|| TAU * (power / gradient).sqrt())
        .filter(|v| v.is_finite() && *v > 0.);
    if wavelength.is_none() {
        warnings.push("wavelength_unresolved")
    }
    let phase_status = if s.phase_rad.is_empty() {
        "not_assessed"
    } else if outside {
        "outside_principal_range"
    } else if jumps > 0 {
        "possible_wraps"
    } else {
        "no_jumps_detected"
    };
    if jumps > 0 {
        warnings.push("spatial_jumps_over_pi")
    }
    Ok(Quality {
        phase_status,
        phase_jumps: jumps,
        interior_voxels: count,
        orientation: if ratio.is_some_and(|r| r <= 0.5) { order.into_iter().next() } else { None },
        best_to_next: ratio,
        rms_snr: snr,
        gradient_wavelength_m: wavelength,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quality_never_unwraps_twice_or_guesses_from_one_component() {
        let mut s = QualitySpec {
            dims: [3; 3],
            voxel_m: [0.002; 3],
            valid: vec![true; 27],
            wave_xyz_re_im: vec![[[0.; 2]; 3]; 27],
            phase_rad: vec![vec![3.; 27]],
            noise_m: Some(0.1),
        };
        s.phase_rad[0][13] = -3.;
        s.wave_xyz_re_im[14][1] = [1., 0.];
        let q = quality(&s).unwrap();
        assert_eq!(q.phase_jumps, 6);
        assert!(q.orientation.is_none());
        s.phase_rad[0][13] = TAU - 3.;
        assert_eq!(quality(&s).unwrap().phase_status, "outside_principal_range");
        s.valid[12] = false;
        assert!(quality(&s).is_err());
    }
}
