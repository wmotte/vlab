//! 3D Biot-Savart magnetic field and RF coil sensitivity (`B1+`, `B1-`) calculator.
//!
//! Computes exact quasi-static magnetic fields `B(r) = (Bx, By, Bz)` for arbitrary 3D
//! piecewise-linear current filaments using the numerically stable Hanson-Hirshman (2002)
//! finite-segment formula, and converts them to rotating transmit (`B1+`) and receive (`B1-`)
//! components. With a wavelength the field also travels: every piece of wire then gives the
//! retarded field of Biot-Savart in a uniform medium without boundaries or losses.
//!
//! Phasors turn as `exp(-i omega t)`, so a wave from the coil has the phase `exp(+i k r)`. By
//! reciprocity the coil then receives a transverse magnetization `M+` as `conj(B1-) M+`: a coil map
//! for `vlab image` or SENSE is the complex conjugate of `b1_minus_t`.

use crate::{
    complex::cmul,
    error::{Error, Kind},
    linalg::{cross3, norm3, sub3},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Magnetic permeability of free space `mu_0 / (4 pi) = 1e-7 T m / A`.
const MU0_OVER_4PI: f64 = 1e-7;
const MAX_SEGMENTS: usize = 200_000;
const MAX_POINTS: usize = 2_000_000;
/// Most channels times points that `evaluate_array` keeps in memory, 80 bytes each.
const MAX_FIELDS: usize = 1 << 24;
const CHUNK: usize = 256;
/// Pieces of wire per wavelength. The phase over one piece then differs by less than 0.1 rad from
/// that at its middle, and the field by about 0.1%.
const PIECES_PER_WAVELENGTH: f64 = 40.0;

/// One straight wire segment from `a` to `b` carrying complex current `[Re(I), Im(I)]` (A).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSegment {
    pub a: [f64; 3],
    pub b: [f64; 3],
    /// Complex current `[Re(I), Im(I)]` in amperes (allows quadrature birdcage / phase shifts).
    #[serde(default = "default_unit_current")]
    pub current: [f64; 2],
}

fn default_unit_current() -> [f64; 2] {
    [1.0, 0.0]
}

/// Parametric RF coil element or multi-channel array definition.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum CoilElement {
    /// Arbitrary list of 3D wire segments.
    Filaments { segments: Vec<WireSegment> },
    /// Circular surface loop with given centre, unit normal, and radius.
    CircularLoop {
        center: [f64; 3],
        normal: [f64; 3],
        radius_m: f64,
        #[serde(default = "default_loop_segments")]
        segments: usize,
        #[serde(default = "default_unit_current")]
        current: [f64; 2],
    },
    /// Cylindrical saddle coil (standard transverse RF coil pair).
    Saddle {
        radius_m: f64,
        length_m: f64,
        #[serde(default = "default_saddle_arc")]
        arc_deg: f64,
        #[serde(default)]
        azimuth_deg: f64,
        #[serde(default)]
        z_center_m: f64,
        #[serde(default = "default_unit_current")]
        current: [f64; 2],
    },
    /// Cylindrical birdcage coil with sinusoidal rung current distribution.
    Birdcage {
        radius_m: f64,
        length_m: f64,
        #[serde(default = "default_rungs")]
        rungs: usize,
        #[serde(default = "default_true")]
        quadrature: bool,
        #[serde(default)]
        z_center_m: f64,
        #[serde(default = "default_unit_current")]
        current: [f64; 2],
    },
}

fn default_loop_segments() -> usize {
    64
}
fn default_saddle_arc() -> f64 {
    120.0
}
fn default_rungs() -> usize {
    16
}
fn default_true() -> bool {
    true
}

/// Specification for a multi-channel circular ring array of surface loops (e.g. 8-ch pTx or 32-ch Rx).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopArraySpec {
    pub channels: usize,
    /// Radius of the cylindrical ring on which loop centres lie, in metres.
    pub ring_radius_m: f64,
    /// Radius of each circular loop element, in metres.
    pub loop_radius_m: f64,
    /// Axial position of the ring centre, in metres.
    #[serde(default)]
    pub z_center_m: f64,
    /// Number of straight segments per loop (default 48).
    #[serde(default = "default_array_segments")]
    pub segments_per_loop: usize,
}

fn default_array_segments() -> usize {
    48
}

/// Evaluation options for Biot-Savart fields.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BiotSavartOptions {
    /// Conductor core regularization radius in metres (avoids singularities right on the wire).
    pub wire_radius_m: f64,
    /// Optional effective RF wavelength in tissue (m, e.g. ~0.12 m at 7 T brain). The field of a
    /// piece of wire at distance `r` is then multiplied by `(1 - i k r) exp(i k r)` with
    /// `k = 2 pi / lambda + i * attenuation_per_m`; `None` = exact quasi-static Biot-Savart.
    #[serde(default)]
    pub rf_wavelength_m: Option<f64>,
    /// Optional RF conductive attenuation constant `alpha` in `1/m` (`k = beta + i*alpha`),
    /// modeling conductive tissue losses at ultra-high field (e.g. `~14 m^-1` in 7 T brain).
    #[serde(default)]
    pub attenuation_per_m: f64,
}

impl Default for BiotSavartOptions {
    fn default() -> Self {
        Self { wire_radius_m: 1e-3, rf_wavelength_m: None, attenuation_per_m: 0.0 }
    }
}

/// Exact Helmholtz complex propagation constant `(wavelength_m, attenuation_per_m)` in a uniform
/// conductive dielectric medium (`freq_hz`, relative permittivity `eps_r`, conductivity `sigma_s_m`):
/// `k = beta + i*alpha = omega * sqrt(mu_0 * eps_0 * eps_r + i * mu_0 * sigma / omega)`.
pub fn tissue_wavenumber(freq_hz: f64, eps_r: f64, sigma_s_m: f64) -> Result<(f64, f64), Error> {
    if !(freq_hz.is_finite()
        && freq_hz > 0.0
        && eps_r.is_finite()
        && eps_r >= 1.0
        && sigma_s_m.is_finite()
        && sigma_s_m >= 0.0)
    {
        return Err(Kind::Usage
            .error("tissue_wavenumber requires freq_hz > 0, eps_r >= 1, and sigma_s_m >= 0"));
    }
    const MU0: f64 = 4.0e-7 * std::f64::consts::PI;
    const EPS0: f64 = 8.854_187_812_8e-12;
    let w = TAU * freq_hz;
    let re_k2 = w * w * MU0 * EPS0 * eps_r;
    let im_k2 = w * MU0 * sigma_s_m;
    let mag_k2 = re_k2.hypot(im_k2);
    let beta = (0.5 * (mag_k2 + re_k2)).sqrt();
    let alpha = (0.5 * (mag_k2 - re_k2).max(0.0)).sqrt();
    Ok((TAU / beta, alpha))
}

/// Complex per-channel 3D sensitivity maps `[re, im]` indexed as `maps[channel][voxel]`.
pub type ComplexFieldMaps = Vec<Vec<[f64; 2]>>;

/// Evaluate a multi-channel circular ring array directly on a 3D image grid `(dims, fov_m)`,
/// returning `(tx_b1_plus_maps, rx_conj_b1_minus_maps)` normalized to mean unit transmit power
/// for direct use in `ImagePhantom::tx_maps` and `ImagePhantom::coil_maps`.
pub fn coil_maps_from_loop_array(
    spec: &LoopArraySpec,
    dims: [usize; 3],
    fov_m: [f64; 3],
    opts: BiotSavartOptions,
) -> Result<(ComplexFieldMaps, ComplexFieldMaps), Error> {
    if dims.contains(&0) || !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Kind::Usage.error("coil_maps_from_loop_array requires dims >= 1 and fov_m > 0"));
    }
    let elems = build_loop_array(*spec)?;
    let [nx, ny, nz] = dims;
    let n = nx.saturating_mul(ny).saturating_mul(nz);
    let mut pts = Vec::with_capacity(n);
    for iz in 0..nz {
        let z = (iz as f64 - (nz / 2) as f64) * (fov_m[2] / nz as f64);
        for iy in 0..ny {
            let y = (iy as f64 - (ny / 2) as f64) * (fov_m[1] / ny as f64);
            for ix in 0..nx {
                let x = (ix as f64 - (nx / 2) as f64) * (fov_m[0] / nx as f64);
                pts.push([x, y, z]);
            }
        }
    }
    let fields = evaluate_array(&elems, &pts, opts)?;
    let mut tx_maps = Vec::with_capacity(fields.len());
    let mut rx_maps = Vec::with_capacity(fields.len());
    let mut peak = 0.0_f64;
    for ch in &fields {
        for p in ch {
            peak = peak.max(p.b1_plus_t[0].hypot(p.b1_plus_t[1]));
            peak = peak.max(p.b1_minus_t[0].hypot(p.b1_minus_t[1]));
        }
    }
    let inv = if peak > 1e-30 { 1.0 / peak } else { 1.0 };
    for ch in fields {
        let mut tx = Vec::with_capacity(n);
        let mut rx = Vec::with_capacity(n);
        for p in ch {
            tx.push([p.b1_plus_t[0] * inv, p.b1_plus_t[1] * inv]);
            // Reciprocity: receive map is conj(B1-).
            rx.push([p.b1_minus_t[0] * inv, -p.b1_minus_t[1] * inv]);
        }
        tx_maps.push(tx);
        rx_maps.push(rx);
    }
    Ok((tx_maps, rx_maps))
}

/// Field evaluated at one 3D point for one coil channel.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoilFieldPoint {
    /// Complex Cartesian magnetic field `[(Re Bx, Im Bx), (Re By, Im By), (Re Bz, Im Bz)]` in T.
    pub b_t: [[f64; 2]; 3],
    /// Left-hand circularly polarized transmit component `B1+ = 0.5 * (Bx + i By)` in T.
    pub b1_plus_t: [f64; 2],
    /// Right-hand circularly polarized receive component `B1- = 0.5 * (Bx - i By)*` in T. The
    /// sensitivity for the signal is its conjugate.
    pub b1_minus_t: [f64; 2],
}

/// Expand a `CoilElement` into validated straight `WireSegment`s.
pub fn expand_element(elem: &CoilElement) -> Result<Vec<WireSegment>, Error> {
    match elem {
        CoilElement::Filaments { segments } => {
            if segments.is_empty() || segments.len() > MAX_SEGMENTS {
                return Err(Kind::Usage.error(format!("segments must be in 1..={MAX_SEGMENTS}")));
            }
            for s in segments {
                if !s.a.iter().all(|v| v.is_finite())
                    || !s.b.iter().all(|v| v.is_finite())
                    || !s.current.iter().all(|v| v.is_finite())
                {
                    return Err(Kind::Usage.error("wire segment contains non-finite values"));
                }
            }
            Ok(segments.clone())
        }
        CoilElement::CircularLoop { center, normal, radius_m, segments, current } => {
            if !center.iter().all(|v| v.is_finite())
                || !normal.iter().all(|v| v.is_finite())
                || !current.iter().all(|v| v.is_finite())
                || !radius_m.is_finite()
                || *radius_m <= 0.0
                || *segments < 8
                || *segments > MAX_SEGMENTS
            {
                return Err(Kind::Usage.error("invalid circular loop parameters"));
            }
            let n_len =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            if n_len < 1e-12 {
                return Err(Kind::Usage.error("loop normal must be non-zero"));
            }
            let w = [normal[0] / n_len, normal[1] / n_len, normal[2] / n_len];
            let helper = if w[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            let u_raw = cross3(helper, w);
            let un = norm3(u_raw);
            let u = [u_raw[0] / un, u_raw[1] / un, u_raw[2] / un];
            let v = cross3(w, u);
            let mut out = Vec::with_capacity(*segments);
            let pt = |k: usize| {
                let th = TAU * (k as f64) / (*segments as f64);
                let (s, c) = th.sin_cos();
                [
                    center[0] + radius_m * (c * u[0] + s * v[0]),
                    center[1] + radius_m * (c * u[1] + s * v[1]),
                    center[2] + radius_m * (c * u[2] + s * v[2]),
                ]
            };
            for k in 0..*segments {
                out.push(WireSegment { a: pt(k), b: pt((k + 1) % *segments), current: *current });
            }
            Ok(out)
        }
        CoilElement::Saddle { radius_m, length_m, arc_deg, azimuth_deg, z_center_m, current } => {
            if ![radius_m, length_m, arc_deg, azimuth_deg, z_center_m].iter().all(|v| v.is_finite())
                || !current.iter().all(|v| v.is_finite())
                || *radius_m <= 0.0
                || *length_m <= 0.0
                || *arc_deg <= 0.0
                || *arc_deg >= 180.0
            {
                return Err(Kind::Usage.error("invalid saddle coil parameters"));
            }
            let half_l = 0.5 * length_m;
            let half_arc = 0.5 * arc_deg.to_radians();
            let az0 = azimuth_deg.to_radians();
            let arc_steps = 16usize;
            let mut segs = Vec::with_capacity(2 * (2 * arc_steps + 2));
            for side in [0.0_f64, std::f64::consts::PI] {
                let base = az0 + side;
                let a0 = base - half_arc;
                let a1 = base + half_arc;
                let z_bot = z_center_m - half_l;
                let z_top = z_center_m + half_l;
                let cyl = |ang: f64, z: f64| [radius_m * ang.cos(), radius_m * ang.sin(), z];
                // Bottom arc: a0 -> a1
                for k in 0..arc_steps {
                    let t0 = a0 + (a1 - a0) * (k as f64 / arc_steps as f64);
                    let t1 = a0 + (a1 - a0) * ((k + 1) as f64 / arc_steps as f64);
                    segs.push(WireSegment {
                        a: cyl(t0, z_bot),
                        b: cyl(t1, z_bot),
                        current: *current,
                    });
                }
                // Right vertical leg: bottom -> top
                segs.push(WireSegment { a: cyl(a1, z_bot), b: cyl(a1, z_top), current: *current });
                // Top arc: a1 -> a0
                for k in 0..arc_steps {
                    let t0 = a1 - (a1 - a0) * (k as f64 / arc_steps as f64);
                    let t1 = a1 - (a1 - a0) * ((k + 1) as f64 / arc_steps as f64);
                    segs.push(WireSegment {
                        a: cyl(t0, z_top),
                        b: cyl(t1, z_top),
                        current: *current,
                    });
                }
                // Left vertical leg: top -> bottom
                segs.push(WireSegment { a: cyl(a0, z_top), b: cyl(a0, z_bot), current: *current });
            }
            Ok(segs)
        }
        CoilElement::Birdcage { radius_m, length_m, rungs, quadrature, z_center_m, current } => {
            if ![radius_m, length_m, z_center_m].iter().all(|v| v.is_finite())
                || !current.iter().all(|v| v.is_finite())
                || *radius_m <= 0.0
                || *length_m <= 0.0
                || *rungs < 4
                || *rungs > 128
            {
                return Err(Kind::Usage.error("invalid birdcage parameters"));
            }
            let z_bot = z_center_m - 0.5 * length_m;
            let z_top = z_center_m + 0.5 * length_m;
            let mut segs = Vec::with_capacity(rungs * 3);
            let dphi = TAU / (*rungs as f64);
            let ring_gain = 1.0 / (2.0 * (0.5 * dphi).sin());
            for k in 0..*rungs {
                let phi = dphi * (k as f64);
                let phi_next = dphi * ((k + 1) % *rungs) as f64;
                // Left-hand circularly polarized drive exp(-i phi) produces pure B1+ at centre.
                let rung_w = if *quadrature { [phi.cos(), -phi.sin()] } else { [phi.cos(), 0.0] };
                let i_rung = cmul(*current, rung_w);
                let p_bot = [radius_m * phi.cos(), radius_m * phi.sin(), z_bot];
                let p_top = [radius_m * phi.cos(), radius_m * phi.sin(), z_top];
                segs.push(WireSegment { a: p_bot, b: p_top, current: i_rung });

                // Matching end-ring currents (exact Kirchhoff conservation at every rung node):
                // I_ring[k] = i * exp(-i * phi_mid) / (2 * sin(dphi/2)) -> I_ring[k] - I_ring[k-1] = I_rung[k].
                let phi_mid = phi + 0.5 * dphi;
                let ring_w = if *quadrature {
                    [ring_gain * phi_mid.sin(), ring_gain * phi_mid.cos()]
                } else {
                    [ring_gain * phi_mid.sin(), 0.0]
                };
                let i_ring = cmul(*current, ring_w);
                let p_bot_n = [radius_m * phi_next.cos(), radius_m * phi_next.sin(), z_bot];
                let p_top_n = [radius_m * phi_next.cos(), radius_m * phi_next.sin(), z_top];
                segs.push(WireSegment { a: p_top, b: p_top_n, current: i_ring });
                segs.push(WireSegment { a: p_bot_n, b: p_bot, current: i_ring });
            }
            Ok(segs)
        }
    }
}

/// Construct a multi-channel circular array of inward-facing surface loops around the z-axis.
pub fn build_loop_array(spec: LoopArraySpec) -> Result<Vec<CoilElement>, Error> {
    if spec.channels == 0
        || spec.channels > 128
        || ![spec.ring_radius_m, spec.loop_radius_m, spec.z_center_m].iter().all(|v| v.is_finite())
        || spec.ring_radius_m <= 0.0
        || spec.loop_radius_m <= 0.0
        || spec.segments_per_loop < 8
        || spec.channels.saturating_mul(spec.segments_per_loop) > MAX_SEGMENTS
    {
        return Err(Kind::Usage.error("invalid loop array specification"));
    }
    Ok((0..spec.channels)
        .map(|c| {
            let ang = TAU * (c as f64) / (spec.channels as f64);
            let (s, co) = ang.sin_cos();
            CoilElement::CircularLoop {
                center: [spec.ring_radius_m * co, spec.ring_radius_m * s, spec.z_center_m],
                normal: [-co, -s, 0.0],
                radius_m: spec.loop_radius_m,
                segments: spec.segments_per_loop,
                current: [1.0, 0.0],
            }
        })
        .collect())
}

/// Evaluate exact 3D Biot-Savart magnetic field + `(B1+, B1-)` at `points` for one coil element.
pub fn evaluate_element(
    element: &CoilElement,
    points: &[[f64; 3]],
    opts: BiotSavartOptions,
) -> Result<Vec<CoilFieldPoint>, Error> {
    let segs = expand_element(element)?;
    evaluate_segments(&segs, points, opts)
}

/// Evaluate exact 3D Biot-Savart magnetic field + `(B1+, B1-)` for multiple channels in parallel.
/// Returns `out[channel][point]`.
pub fn evaluate_array(
    elements: &[CoilElement],
    points: &[[f64; 3]],
    opts: BiotSavartOptions,
) -> Result<Vec<Vec<CoilFieldPoint>>, Error> {
    if elements.is_empty() {
        return Err(Kind::Usage.error("coil array must contain at least one element"));
    }
    if elements.len().saturating_mul(points.len()) > MAX_FIELDS {
        return Err(Kind::Refused.error(format!(
            "{} channels at {} points exceed the limit of {MAX_FIELDS} fields",
            elements.len(),
            points.len()
        )));
    }
    elements.iter().map(|el| evaluate_element(el, points, opts)).collect()
}

/// The same wire in pieces of at most `longest` metres.
fn split_segments(segments: &[WireSegment], longest: f64) -> Result<Vec<WireSegment>, Error> {
    let pieces = |s: &WireSegment| (norm3(sub3(s.b, s.a)) / longest).ceil().max(1.0);
    let total: f64 = segments.iter().map(pieces).sum();
    if total > MAX_SEGMENTS as f64 {
        return Err(Kind::Refused.error(format!(
            "the wire needs {total:.0} pieces at this rf_wavelength_m, more than {MAX_SEGMENTS}"
        )));
    }
    let mut out = Vec::with_capacity(total as usize);
    for s in segments {
        let n = pieces(s) as usize;
        let at = |i: usize| {
            if i == n {
                return s.b;
            }
            let w = i as f64 / n as f64;
            [0, 1, 2].map(|a| s.a[a] + w * (s.b[a] - s.a[a]))
        };
        out.extend((0..n).map(|i| WireSegment { a: at(i), b: at(i + 1), current: s.current }));
    }
    Ok(out)
}

/// Evaluate `WireSegment` list at 3D points `points` (Rayon-parallel over point chunks).
pub fn evaluate_segments(
    segments: &[WireSegment],
    points: &[[f64; 3]],
    opts: BiotSavartOptions,
) -> Result<Vec<CoilFieldPoint>, Error> {
    if segments.is_empty() || segments.len() > MAX_SEGMENTS {
        return Err(Kind::Usage.error(format!("segments must be in 1..={MAX_SEGMENTS}")));
    }
    if points.len() > MAX_POINTS {
        return Err(Kind::Usage.error(format!("points exceeds limit {MAX_POINTS}")));
    }
    if !opts.wire_radius_m.is_finite() || opts.wire_radius_m < 0.0 {
        return Err(Kind::Usage.error("wire_radius_m must be finite and >= 0"));
    }
    if let Some(lam) = opts.rf_wavelength_m
        && (!lam.is_finite() || lam <= 0.0)
    {
        return Err(Kind::Usage.error("rf_wavelength_m must be finite and > 0"));
    }
    if !segments.iter().all(|s| {
        s.a.iter().all(|c| c.is_finite())
            && s.b.iter().all(|c| c.is_finite())
            && s.current.iter().all(|v| v.is_finite())
    }) {
        return Err(Kind::Usage.error("wire segments contain non-finite values"));
    }
    if !points.iter().all(|p| p.iter().all(|c| c.is_finite())) {
        return Err(Kind::Usage.error("evaluation points contain non-finite values"));
    }

    if !opts.attenuation_per_m.is_finite() || opts.attenuation_per_m < 0.0 {
        return Err(Kind::Usage.error("attenuation_per_m must be finite and >= 0"));
    }
    let k_wave = opts.rf_wavelength_m.map(|lam| TAU / lam);
    let alpha = opts.attenuation_per_m;
    let split;
    let segments = match opts.rf_wavelength_m {
        Some(lam) => {
            split = split_segments(segments, lam / PIECES_PER_WAVELENGTH)?;
            &split
        }
        None => segments,
    };

    // Precompute segment vectors, lengths, and midpoints once outside the point loop.
    #[derive(Clone, Copy)]
    struct PrepSeg {
        a: [f64; 3],
        b: [f64; 3],
        l_vec: [f64; 3],
        l_sq: f64,
        mid: [f64; 3],
        current: [f64; 2],
    }
    let prep: Vec<PrepSeg> = segments
        .iter()
        .filter_map(|s| {
            let l_vec = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
            let l_sq = l_vec[0] * l_vec[0] + l_vec[1] * l_vec[1] + l_vec[2] * l_vec[2];
            if l_sq < 1e-30 {
                return None;
            }
            Some(PrepSeg {
                a: s.a,
                b: s.b,
                l_vec,
                l_sq,
                mid: [0.5 * (s.a[0] + s.b[0]), 0.5 * (s.a[1] + s.b[1]), 0.5 * (s.a[2] + s.b[2])],
                current: s.current,
            })
        })
        .collect();

    let core_sq = opts.wire_radius_m * opts.wire_radius_m;

    let mut out =
        vec![
            CoilFieldPoint { b_t: [[0.0; 2]; 3], b1_plus_t: [0.0; 2], b1_minus_t: [0.0; 2] };
            points.len()
        ];

    out.par_chunks_mut(CHUNK).zip(points.par_chunks(CHUNK)).for_each(|(out_chunk, pt_chunk)| {
        for (slot, &p) in out_chunk.iter_mut().zip(pt_chunk) {
            let mut bx = [0.0_f64; 2];
            let mut by = [0.0_f64; 2];
            let mut bz = [0.0_f64; 2];

            for seg in &prep {
                let ri = [p[0] - seg.a[0], p[1] - seg.a[1], p[2] - seg.a[2]];
                let rf = [p[0] - seg.b[0], p[1] - seg.b[1], p[2] - seg.b[2]];
                let r_i = (ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2]).sqrt();
                let r_f = (rf[0] * rf[0] + rf[1] * rf[1] + rf[2] * rf[2]).sqrt();
                let sum_r = r_i + r_f;
                let denom = r_i * r_f * (sum_r * sum_r - seg.l_sq + 4.0 * core_sq);
                if denom < 1e-36 {
                    continue;
                }
                let geom = MU0_OVER_4PI * 2.0 * sum_r / denom;
                let cross = cross3(seg.l_vec, ri);
                let cur = if let Some(beta) = k_wave {
                    let dm = [p[0] - seg.mid[0], p[1] - seg.mid[1], p[2] - seg.mid[2]];
                    let r = norm3(dm);
                    let br = beta * r;
                    let ar = alpha * r;
                    let (s, c) = br.sin_cos();
                    let att = (-ar).exp();
                    // (1 - i (beta + i alpha) r) exp(i (beta + i alpha) r)
                    // = exp(-alpha r) * ((1 + alpha r) - i beta r) * (cos(beta r) + i sin(beta r))
                    let pre_re = 1.0 + ar;
                    let pre_im = -br;
                    let fac_re = att * (pre_re * c - pre_im * s);
                    let fac_im = att * (pre_re * s + pre_im * c);
                    cmul(seg.current, [fac_re, fac_im])
                } else if alpha > 0.0 {
                    let dm = [p[0] - seg.mid[0], p[1] - seg.mid[1], p[2] - seg.mid[2]];
                    let ar = alpha * norm3(dm);
                    let att = (1.0 + ar) * (-ar).exp();
                    [seg.current[0] * att, seg.current[1] * att]
                } else {
                    seg.current
                };
                let gx = geom * cross[0];
                let gy = geom * cross[1];
                let gz = geom * cross[2];
                bx[0] += gx * cur[0];
                bx[1] += gx * cur[1];
                by[0] += gy * cur[0];
                by[1] += gy * cur[1];
                bz[0] += gz * cur[0];
                bz[1] += gz * cur[1];
            }

            // B1+ = 0.5 * (Bx + i By) = 0.5 * ((Bx_r - By_i) + i (Bx_i + By_r))
            let b1_plus_t = [0.5 * (bx[0] - by[1]), 0.5 * (bx[1] + by[0])];
            // B1- = 0.5 * (Bx - i By)* = 0.5 * ((Bx_r + By_i) + i (-Bx_i + By_r))
            let b1_minus_t = [0.5 * (bx[0] + by[1]), 0.5 * (-bx[1] + by[0])];
            *slot = CoilFieldPoint { b_t: [bx, by, bz], b1_plus_t, b1_minus_t };
        }
    });

    Ok(out)
}
