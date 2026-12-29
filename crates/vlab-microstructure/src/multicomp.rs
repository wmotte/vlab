//! Multi-compartment 3D microstructural geometries:
//! - Mixed/composite substrates combining analytical spheres, finite cylinders, and arbitrary
//!   triangle meshes in one run (`Substrate::Composite`),
//! - Multi-label closed triangle meshes with nested intracellular organelles and per-compartment
//!   `(D, T1, T2, M0, b0_offset_hz, permeability)` (`Substrate::MultiCompartmentMesh`),
//! - Dynamic wall swelling/shrinking/oscillation (`WallDynamics`).

use std::f64::consts::{PI, TAU};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{add3, dot3, scale3, sub3};

use super::{
    MAX_SPAWN_TRIES, McSettings, bvh::MeshBvh, schedule::orthonormal_basis,
    sphere_field::ScatteredSpheres, step::Walls, walker::Rng,
};

const MAX_BOUNCES_PER_STEP: usize = 16;

/// Time-dependent isotropic membrane scaling `s(t)` modeling cell swelling, shrinkage, or
/// oscillatory wall motion during diffusion encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum WallDynamics {
    #[default]
    Static,
    /// Linear radial scaling `s(t) = clamp(1 + rate_per_s * t, min_scale, max_scale)`.
    Linear {
        rate_per_s: f64,
        #[serde(default = "default_min_scale")]
        min_scale: f64,
        #[serde(default = "default_max_scale")]
        max_scale: f64,
    },
    /// Sinusoidal wall oscillation `s(t) = 1 + amp_frac * (sin(2 pi f t + phi) - sin(phi))`.
    Harmonic {
        amp_frac: f64,
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
    },
}

fn default_min_scale() -> f64 {
    0.25
}

fn default_max_scale() -> f64 {
    4.0
}

impl WallDynamics {
    pub fn validate(&self) -> Result<(), Error> {
        match *self {
            Self::Static => Ok(()),
            Self::Linear { rate_per_s, min_scale, max_scale } => {
                if !(rate_per_s.is_finite()
                    && min_scale.is_finite()
                    && max_scale.is_finite()
                    && min_scale > 0.0
                    && min_scale <= 1.0
                    && max_scale >= 1.0
                    && max_scale >= min_scale)
                {
                    return Err(Kind::Usage.error(
                        "WallDynamics::Linear requires finite rate_per_s and 0 < min_scale <= 1 <= max_scale",
                    ));
                }
                Ok(())
            }
            Self::Harmonic { amp_frac, freq_hz, phase_rad } => {
                if !(amp_frac.is_finite()
                    && freq_hz.is_finite()
                    && phase_rad.is_finite()
                    && amp_frac.abs() < 0.45
                    && freq_hz >= 0.0)
                {
                    return Err(Kind::Usage.error(
                        "WallDynamics::Harmonic requires |amp_frac| < 0.45, freq_hz >= 0, and finite phase_rad",
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::Static)
    }

    #[inline]
    pub fn scale_at(&self, t_s: f64) -> f64 {
        match *self {
            Self::Static => 1.0,
            Self::Linear { rate_per_s, min_scale, max_scale } => {
                (1.0 + rate_per_s * t_s).clamp(min_scale, max_scale)
            }
            Self::Harmonic { amp_frac, freq_hz, phase_rad } => (1.0
                + amp_frac * ((TAU * freq_hz * t_s + phase_rad).sin() - phase_rad.sin()))
            .max(0.1),
        }
    }
}

/// One labeled closed triangle-mesh compartment (cell type or nested intracellular organelle).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshCompartment {
    pub name: String,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub diffusivity_m2_s: f64,
    #[serde(default)]
    pub permeability_m_s: f64,
    #[serde(default)]
    pub t1_s: Option<f64>,
    #[serde(default)]
    pub t2_s: Option<f64>,
    #[serde(default = "default_m0")]
    pub m0: f64,
    #[serde(default)]
    pub b0_offset_hz: f64,
}

/// One geometric component inside a [`super::Substrate::Composite`] mixed substrate.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum CompositeComponent {
    Sphere {
        name: String,
        center_m: [f64; 3],
        radius_m: f64,
        diffusivity_m2_s: f64,
        #[serde(default)]
        permeability_m_s: f64,
        #[serde(default)]
        t1_s: Option<f64>,
        #[serde(default)]
        t2_s: Option<f64>,
        #[serde(default = "default_m0")]
        m0: f64,
        #[serde(default)]
        b0_offset_hz: f64,
    },
    Cylinder {
        name: String,
        center_m: [f64; 3],
        #[serde(default = "default_z")]
        axis: [f64; 3],
        radius_m: f64,
        /// Half-length along `axis` in metres (`None` or very large approximates infinite cylinder).
        #[serde(default)]
        half_length_m: Option<f64>,
        diffusivity_m2_s: f64,
        #[serde(default)]
        permeability_m_s: f64,
        #[serde(default)]
        t1_s: Option<f64>,
        #[serde(default)]
        t2_s: Option<f64>,
        #[serde(default = "default_m0")]
        m0: f64,
        #[serde(default)]
        b0_offset_hz: f64,
    },
    Mesh(MeshCompartment),
}

fn default_m0() -> f64 {
    1.0
}

fn default_z() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

pub(super) enum CompGeom {
    Sphere {
        center: [f64; 3],
        radius: f64,
        radius_sq: f64,
    },
    Cylinder {
        center: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        radius_sq: f64,
        half_length: Option<f64>,
    },
    Mesh(MeshBvh),
}

impl CompGeom {
    fn contains(&self, p: [f64; 3]) -> bool {
        match self {
            Self::Sphere { center, radius_sq, .. } => {
                let d = sub3(p, *center);
                dot3(d, d) < *radius_sq
            }
            Self::Cylinder { center, axis, radius_sq, half_length, .. } => {
                let d = sub3(p, *center);
                let axial = dot3(d, *axis);
                if let Some(hl) = *half_length
                    && axial.abs() >= hl
                {
                    return false;
                }
                let perp = sub3(d, scale3(*axis, axial));
                dot3(perp, perp) < *radius_sq
            }
            Self::Mesh(bvh) => bvh.contains(p),
        }
    }

    /// Nearest intersection along segment `p + t * s` for `t in (1e-11, 1.0]`.
    /// Returns `(t, unit_normal)`.
    fn intersect(&self, p: [f64; 3], s: [f64; 3]) -> Option<(f64, [f64; 3])> {
        match self {
            Self::Sphere { center, radius, radius_sq } => {
                let oc = sub3(p, *center);
                let a = dot3(s, s);
                if a < 1e-36 {
                    return None;
                }
                let b = dot3(oc, s);
                let c = dot3(oc, oc) - *radius_sq;
                let disc = b * b - a * c;
                if disc < 0.0 {
                    return None;
                }
                let sd = disc.sqrt();
                let t1 = (-b - sd) / a;
                let t2 = (-b + sd) / a;
                let t = if t1 > 1e-11 && t1 <= 1.0 {
                    t1
                } else if t2 > 1e-11 && t2 <= 1.0 {
                    t2
                } else {
                    return None;
                };
                let hit = add3(p, scale3(s, t));
                let n = scale3(sub3(hit, *center), 1.0 / radius.max(1e-30));
                Some((t, n))
            }
            Self::Cylinder { center, axis, radius, radius_sq, half_length } => {
                let oc = sub3(p, *center);
                let s_ax = dot3(s, *axis);
                let oc_ax = dot3(oc, *axis);
                let s_perp = sub3(s, scale3(*axis, s_ax));
                let oc_perp = sub3(oc, scale3(*axis, oc_ax));
                let mut best: Option<(f64, [f64; 3])> = None;

                // Lateral cylindrical wall
                let a = dot3(s_perp, s_perp);
                if a > 1e-36 {
                    let b = dot3(oc_perp, s_perp);
                    let c = dot3(oc_perp, oc_perp) - *radius_sq;
                    let disc = b * b - a * c;
                    if disc >= 0.0 {
                        let sd = disc.sqrt();
                        for cand in [(-b - sd) / a, (-b + sd) / a] {
                            if cand > 1e-11 && cand <= 1.0 {
                                let z_hit = oc_ax + cand * s_ax;
                                if half_length.is_none_or(|hl| z_hit.abs() <= hl + 1e-12)
                                    && best.is_none_or(|(bt, _)| cand < bt)
                                {
                                    let r_vec = add3(oc_perp, scale3(s_perp, cand));
                                    let n = scale3(r_vec, 1.0 / radius.max(1e-30));
                                    best = Some((cand, n));
                                }
                            }
                        }
                    }
                }
                // Optional endcaps
                if let Some(hl) = *half_length
                    && s_ax.abs() > 1e-24
                {
                    for sign in [-1.0_f64, 1.0] {
                        let t = (sign * hl - oc_ax) / s_ax;
                        if t > 1e-11 && t <= 1.0 && best.is_none_or(|(bt, _)| t < bt) {
                            let r_vec = add3(oc_perp, scale3(s_perp, t));
                            if dot3(r_vec, r_vec) <= *radius_sq * (1.0 + 1e-9) {
                                best = Some((t, scale3(*axis, sign)));
                            }
                        }
                    }
                }
                best
            }
            Self::Mesh(bvh) => bvh.intersect_segment(p, s, 1e-11, 1.0),
        }
    }

    fn bounds(&self) -> [[f64; 3]; 2] {
        match self {
            Self::Sphere { center, radius, .. } => [
                [center[0] - radius, center[1] - radius, center[2] - radius],
                [center[0] + radius, center[1] + radius, center[2] + radius],
            ],
            Self::Cylinder { center, axis, radius, half_length, .. } => {
                let hl = half_length.unwrap_or(5.0 * radius);
                let ex = (axis[0].abs() * hl + *radius).max(*radius);
                let ey = (axis[1].abs() * hl + *radius).max(*radius);
                let ez = (axis[2].abs() * hl + *radius).max(*radius);
                [
                    [center[0] - ex, center[1] - ey, center[2] - ez],
                    [center[0] + ex, center[1] + ey, center[2] + ez],
                ]
            }
            Self::Mesh(bvh) => bvh.bounds,
        }
    }

    fn volume_estimate(&self) -> f64 {
        match self {
            Self::Sphere { radius, .. } => (4.0 / 3.0) * PI * radius.powi(3),
            Self::Cylinder { radius, half_length, .. } => {
                PI * radius * radius * 2.0 * half_length.unwrap_or(1e3 * radius)
            }
            Self::Mesh(bvh) => {
                let [mn, mx] = bvh.bounds;
                ((mx[0] - mn[0]) * (mx[1] - mn[1]) * (mx[2] - mn[2])).abs().max(1e-30)
            }
        }
    }
}

pub(super) struct CompiledComp {
    pub(super) geom: CompGeom,
    pub(super) diffusivity: f64,
    pub(super) sigma: f64,
    pub(super) permeability: f64,
    pub(super) e1_step: f64,
    pub(super) e2_step: f64,
    pub(super) m0: f64,
    pub(super) omega_rad_s: f64,
    pub(super) surf_factor: f64,
}

/// Compiled multi-compartment geometry (ordered by volume ascending so innermost nested
/// organelle takes precedence in `classify`). Compartment index `compartments.len()` denotes
/// extracellular background.
pub(super) struct MultiCompData {
    pub(super) compartments: Vec<CompiledComp>,
    pub(super) extra_diffusivity: f64,
    pub(super) extra_sigma: f64,
    pub(super) extra_e1_step: f64,
    pub(super) extra_e2_step: f64,
    pub(super) extra_m0: f64,
    pub(super) extra_surf_factor: f64,
    pub(super) spawn_bounds: [[f64; 3]; 2],
    pub(super) periodic_box: Option<[f64; 3]>,
    pub(super) dt_s: f64,
    pub(super) wall_dynamics: WallDynamics,
    pub(super) max_m0: f64,
    field: Option<ScatteredSpheres>,
}

fn surf_factor(settings: &McSettings, dt_s: f64, d: f64) -> f64 {
    let rate = settings.surface_relaxivity_m_s + settings.surface_mt_rate_m_s;
    if rate <= 0.0 || d <= 0.0 {
        return 1.0;
    }
    let p_loss = (rate * (PI * dt_s / d).sqrt()).min(1.0);
    (1.0 - p_loss).clamp(0.0, 1.0)
}

fn step_exp(dt_s: f64, t_opt: Option<f64>) -> f64 {
    match t_opt {
        Some(t) if t.is_finite() && t > 0.0 => (-dt_s / t).exp(),
        _ => 1.0,
    }
}

fn validate_t_opt(label: &str, v: Option<f64>) -> Result<(), Error> {
    if let Some(t) = v
        && (!t.is_finite() || t <= 0.0)
    {
        return Err(Kind::Usage.error(format!("{label} must be finite and > 0")));
    }
    Ok(())
}

/// Where the walkers start: the given region, or else the box around all components. In a periodic
/// box the region starts at its lower corner and may not stick out.
fn spawn_region(
    given: Option<[[f64; 3]; 2]>,
    around: [[f64; 3]; 2],
    periodic_box: Option<[f64; 3]>,
) -> Result<[[f64; 3]; 2], Error> {
    let [mn, mut mx] = given.unwrap_or(around);
    if given.is_some() && !(0..3).all(|k| mn[k].is_finite() && mx[k].is_finite() && mx[k] > mn[k]) {
        return Err(Kind::Usage.error("spawn_bounds_m must satisfy min < max"));
    }
    if let Some(sides) = periodic_box {
        for k in 0..3 {
            let end = mn[k] + sides[k];
            if given.is_some() && mx[k] > end + 1e-9 * sides[k] {
                return Err(Kind::Usage.error("spawn_bounds_m must fit in periodic_box_m"));
            }
            mx[k] = mx[k].min(end);
        }
    }
    Ok([mn, mx])
}

/// A sphere through a face of the periodic box also needs its wall at the opposite face.
fn add_sphere_images(items: &mut Vec<(f64, CompiledComp)>, origin: [f64; 3], sides: [f64; 3]) {
    for i in 0..items.len() {
        let CompGeom::Sphere { center, radius, radius_sq } = items[i].1.geom else { continue };
        let home: [f64; 3] =
            std::array::from_fn(|k| origin[k] + (center[k] - origin[k]).rem_euclid(sides[k]));
        let mut first = true;
        for n in 0..27 {
            let shift = [n % 3, n / 3 % 3, n / 9].map(|s| [0.0, -1.0, 1.0][s]);
            let center: [f64; 3] = std::array::from_fn(|k| home[k] + shift[k] * sides[k]);
            let gap: [f64; 3] = std::array::from_fn(|k| {
                center[k] - center[k].clamp(origin[k], origin[k] + sides[k])
            });
            if dot3(gap, gap) >= radius_sq {
                continue;
            }
            let geom = CompGeom::Sphere { center, radius, radius_sq };
            if std::mem::take(&mut first) {
                items[i].1.geom = geom;
            } else {
                let copy = CompiledComp { geom, ..items[i].1 };
                items.push((items[i].0, copy));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_multicomp(
    components: &[CompositeComponent],
    extra_diffusivity: f64,
    extra_t1_s: Option<f64>,
    extra_t2_s: Option<f64>,
    extra_m0: f64,
    spawn_bounds_opt: Option<[[f64; 3]; 2]>,
    periodic_box: Option<[f64; 3]>,
    dt_s: f64,
    settings: &McSettings,
) -> Result<MultiCompData, Error> {
    settings.wall_dynamics.validate()?;
    if components.is_empty() {
        return Err(Kind::Usage.error("composite/multi-compartment substrate needs >= 1 component"));
    }
    if !extra_diffusivity.is_finite() || extra_diffusivity < 0.0 {
        return Err(Kind::Usage.error("extra_diffusivity_m2_s must be finite and >= 0"));
    }
    if !extra_m0.is_finite() || extra_m0 < 0.0 {
        return Err(Kind::Usage.error("extra_m0 must be finite and >= 0"));
    }
    validate_t_opt("extra_t1_s", extra_t1_s)?;
    validate_t_opt("extra_t2_s", extra_t2_s)?;
    if let Some(pb) = periodic_box
        && !pb.iter().all(|&v| v.is_finite() && v > 0.0)
    {
        return Err(Kind::Usage.error("periodic_box_m entries must be finite and > 0"));
    }

    let mut items: Vec<(f64, CompiledComp)> = Vec::with_capacity(components.len());
    let mut spheres: Vec<([f64; 3], f64)> = Vec::new();
    let mut gmin = [f64::INFINITY; 3];
    let mut gmax = [f64::NEG_INFINITY; 3];

    for comp in components {
        let (geom, d, perm, t1, t2, m0, b0_hz) = match comp {
            CompositeComponent::Sphere {
                center_m,
                radius_m,
                diffusivity_m2_s,
                permeability_m_s,
                t1_s,
                t2_s,
                m0,
                b0_offset_hz,
                ..
            } => {
                if !center_m.iter().all(|v| v.is_finite())
                    || !radius_m.is_finite()
                    || *radius_m <= 0.0
                {
                    return Err(
                        Kind::Usage.error("composite Sphere requires finite center and radius > 0")
                    );
                }
                spheres.push((*center_m, *radius_m));
                (
                    CompGeom::Sphere {
                        center: *center_m,
                        radius: *radius_m,
                        radius_sq: radius_m * radius_m,
                    },
                    *diffusivity_m2_s,
                    *permeability_m_s,
                    *t1_s,
                    *t2_s,
                    *m0,
                    *b0_offset_hz,
                )
            }
            CompositeComponent::Cylinder {
                center_m,
                axis,
                radius_m,
                half_length_m,
                diffusivity_m2_s,
                permeability_m_s,
                t1_s,
                t2_s,
                m0,
                b0_offset_hz,
                ..
            } => {
                if !center_m.iter().all(|v| v.is_finite())
                    || !radius_m.is_finite()
                    || *radius_m <= 0.0
                {
                    return Err(Kind::Usage
                        .error("composite Cylinder requires finite center and radius > 0"));
                }
                if let Some(hl) = *half_length_m
                    && (!hl.is_finite() || hl <= 0.0)
                {
                    return Err(Kind::Usage.error("Cylinder half_length_m must be finite and > 0"));
                }
                let (ax, _, _) = orthonormal_basis(*axis)?;
                (
                    CompGeom::Cylinder {
                        center: *center_m,
                        axis: ax,
                        radius: *radius_m,
                        radius_sq: radius_m * radius_m,
                        half_length: *half_length_m,
                    },
                    *diffusivity_m2_s,
                    *permeability_m_s,
                    *t1_s,
                    *t2_s,
                    *m0,
                    *b0_offset_hz,
                )
            }
            CompositeComponent::Mesh(mc) => {
                let bvh = MeshBvh::build(&mc.vertices, &mc.triangles)?;
                (
                    CompGeom::Mesh(bvh),
                    mc.diffusivity_m2_s,
                    mc.permeability_m_s,
                    mc.t1_s,
                    mc.t2_s,
                    mc.m0,
                    mc.b0_offset_hz,
                )
            }
        };
        if !d.is_finite()
            || d < 0.0
            || !perm.is_finite()
            || perm < 0.0
            || !m0.is_finite()
            || m0 < 0.0
            || !b0_hz.is_finite()
        {
            return Err(Kind::Usage
                .error("invalid compartment diffusivity, permeability, m0, or b0_offset_hz"));
        }
        validate_t_opt("compartment t1_s", t1)?;
        validate_t_opt("compartment t2_s", t2)?;
        let [bmin, bmax] = geom.bounds();
        for k in 0..3 {
            gmin[k] = gmin[k].min(bmin[k]);
            gmax[k] = gmax[k].max(bmax[k]);
        }
        let vol = geom.volume_estimate();
        items.push((
            vol,
            CompiledComp {
                geom,
                diffusivity: d,
                sigma: (2.0 * d * dt_s).sqrt(),
                permeability: perm,
                e1_step: step_exp(dt_s, t1.or(settings.t1_intra_s)),
                e2_step: step_exp(dt_s, t2.or(settings.t2_intra_s)),
                m0,
                omega_rad_s: TAU * b0_hz,
                surf_factor: surf_factor(settings, dt_s, d),
            },
        ));
    }

    let spawn_bounds = spawn_region(spawn_bounds_opt, [gmin, gmax], periodic_box)?;
    let field = if settings.sphere_chi_ppm == 0.0 {
        None
    } else if spheres.len() < components.len() {
        return Err(Kind::Refused.error(
            "sphere_chi_ppm on a composite substrate needs spheres only: cylinders and meshes have no field there",
        ));
    } else if periodic_box.is_some() && spawn_bounds_opt.is_none() {
        return Err(Kind::Usage.error(
            "magnetic spheres in a periodic box need spawn_bounds_m, whose lower corner places the box",
        ));
    } else {
        let periodic = periodic_box.map(|sides| (spawn_bounds[0], sides));
        Some(ScatteredSpheres::new(&spheres, periodic, settings)?)
    };
    if let Some(sides) = periodic_box {
        add_sphere_images(&mut items, spawn_bounds[0], sides);
    }

    // Sort ascending by bounding volume so innermost nested organelles match first in `classify`.
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let compartments: Vec<CompiledComp> = items.into_iter().map(|(_, c)| c).collect();

    let mut max_m0 = extra_m0;
    for c in &compartments {
        max_m0 = max_m0.max(c.m0);
    }
    if max_m0 <= 0.0 {
        return Err(
            Kind::Usage.error("at least one compartment or extracellular space must have m0 > 0")
        );
    }

    let extra_t1 = extra_t1_s.or(settings.t1_extra_s);
    let extra_t2 = extra_t2_s.or(settings.t2_extra_s);
    Ok(MultiCompData {
        compartments,
        extra_diffusivity,
        extra_sigma: (2.0 * extra_diffusivity * dt_s).sqrt(),
        extra_e1_step: step_exp(dt_s, extra_t1),
        extra_e2_step: step_exp(dt_s, extra_t2),
        extra_m0,
        extra_surf_factor: surf_factor(settings, dt_s, extra_diffusivity),
        spawn_bounds,
        periodic_box,
        dt_s,
        wall_dynamics: settings.wall_dynamics,
        max_m0,
        field,
    })
}

impl MultiCompData {
    #[inline]
    pub(super) fn extra_id(&self) -> usize {
        self.compartments.len()
    }

    /// Returns the innermost compartment containing `p`, or `self.extra_id()` for extracellular.
    #[inline]
    pub(super) fn classify(&self, p: [f64; 3]) -> usize {
        for (i, c) in self.compartments.iter().enumerate() {
            if c.geom.contains(p) {
                return i;
            }
        }
        self.extra_id()
    }

    #[inline]
    pub(super) fn diffusivity(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_diffusivity, |c| c.diffusivity)
    }

    #[inline]
    pub(super) fn sigma(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_sigma, |c| c.sigma)
    }

    #[inline]
    pub(super) fn e1_step(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_e1_step, |c| c.e1_step)
    }

    #[inline]
    pub(super) fn e2_step(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_e2_step, |c| c.e2_step)
    }

    #[inline]
    pub(super) fn m0(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_m0, |c| c.m0)
    }

    /// Frequency shift (rad/s) at `p` in `comp`: its fixed offset and the field of the spheres.
    #[inline]
    pub(super) fn omega_rad_s(&self, comp: usize, p: [f64; 3]) -> f64 {
        self.compartments.get(comp).map_or(0.0, |c| c.omega_rad_s)
            + self.field.as_ref().map_or(0.0, |f| f.omega(p))
    }

    /// Shift in Hz at any place, and whether it lies in a compartment (0) or outside (2).
    pub(super) fn sample_hz(&self, p: [f64; 3]) -> (f64, u8) {
        let origin = self.spawn_bounds[0];
        let q = self.periodic_box.map_or(p, |sides| {
            std::array::from_fn(|k| origin[k] + (p[k] - origin[k]).rem_euclid(sides[k]))
        });
        let comp = self.classify(q);
        (self.omega_rad_s(comp, q) / TAU, if comp == self.extra_id() { 2 } else { 0 })
    }

    #[inline]
    pub(super) fn surf_factor(&self, comp: usize) -> f64 {
        self.compartments.get(comp).map_or(self.extra_surf_factor, |c| c.surf_factor)
    }

    /// Spawn a walker inside `spawn_bounds` with rejection weighting proportional to `m0`.
    pub(super) fn spawn(&self, rng: &mut Rng) -> Result<([f64; 3], usize, f64), Error> {
        let [mn, mx] = self.spawn_bounds;
        for _ in 0..MAX_SPAWN_TRIES {
            let p = [
                mn[0] + rng.uniform_open() * (mx[0] - mn[0]),
                mn[1] + rng.uniform_open() * (mx[1] - mn[1]),
                mn[2] + rng.uniform_open() * (mx[2] - mn[2]),
            ];
            let comp = self.classify(p);
            let m0 = self.m0(comp);
            if m0 > 0.0 && (m0 >= self.max_m0 || rng.uniform_open() * self.max_m0 < m0) {
                return Ok((p, comp, 1.0));
            }
        }
        Err(Kind::Usage
            .error("could not spawn walker with m0 > 0 inside spawn_bounds_m (check geometry/m0)"))
    }

    /// Advance one diffusion step `step` (in reference unscaled geometry coordinates) from `pos`
    /// inside `comp`, handling multiple compartment boundaries, nested organelles, detailed-balance
    /// permeability across unequal diffusivities, and optional 3D periodic box wrapping.
    /// Returns `(surface_survival_factor, unwrapped_delta)`.
    pub(super) fn step_walker(
        &self,
        pos: &mut [f64; 3],
        comp: &mut usize,
        mut rem: [f64; 3],
        walls: &mut Walls,
        rng: &mut Rng,
    ) -> (f64, [f64; 3]) {
        let mut cur = *pos;
        let mut cur_comp = *comp;
        let mut delta = [0.0_f64; 3];
        let mut surf = 1.0_f64;
        let mut completed = false;
        let origin = self.spawn_bounds[0];

        for _ in 0..MAX_BOUNCES_PER_STEP {
            let seg_len = dot3(rem, rem).sqrt();
            if seg_len < 1e-18 {
                completed = true;
                break;
            }
            // Nearest boundary intersection across all compartment geometries.
            let mut best_hit: Option<(f64, [f64; 3], usize)> = None;
            for (ci, c) in self.compartments.iter().enumerate() {
                if let Some((t, n)) = c.geom.intersect(cur, rem)
                    && best_hit.is_none_or(|(bt, _, _)| t < bt)
                {
                    best_hit = Some((t, n, ci));
                }
            }
            // Also check intersection with the 3D periodic box boundary so a walker crossing a
            // periodic face wraps at the face and then interacts physically with any compartment
            // on the opposite side (never teleporting through impermeable membranes!).
            let mut box_hit: Option<(f64, usize, f64)> = None;
            if let Some(pbox) = self.periodic_box {
                for k in 0..3 {
                    let lo = origin[k];
                    let hi = origin[k] + pbox[k];
                    let d = rem[k];
                    if d > 1e-18 {
                        let t = (hi - cur[k]) / d;
                        if t > 0.0 && t < 1.0 && box_hit.is_none_or(|(bt, _, _)| t < bt) {
                            box_hit = Some((t, k, lo));
                        }
                    } else if d < -1e-18 {
                        let t = (lo - cur[k]) / d;
                        if t > 0.0 && t < 1.0 && box_hit.is_none_or(|(bt, _, _)| t < bt) {
                            box_hit = Some((t, k, hi));
                        }
                    }
                }
            }
            if let Some((tb, axis, wrap_to)) = box_hit
                && best_hit.is_none_or(|(th, _, _)| tb < th)
            {
                let travel = scale3(rem, tb);
                cur = add3(cur, travel);
                delta = add3(delta, travel);
                // Wrap exactly across the periodic face without crossing any membrane.
                cur[axis] = wrap_to + (1e-12_f64).copysign(rem[axis]);
                rem = scale3(rem, 1.0 - tb);
                continue;
            }
            match best_hit {
                None => {
                    cur = add3(cur, rem);
                    delta = add3(delta, rem);
                    completed = true;
                    break;
                }
                Some((t, raw_n, hit_ci)) => {
                    let travel = scale3(rem, t);
                    let hit = add3(cur, travel);
                    delta = add3(delta, travel);
                    let rest = scale3(rem, 1.0 - t);
                    // Orient normal to oppose incoming step (`dot(rem, n) < 0`).
                    let n = if dot3(rem, raw_n) > 0.0 { scale3(raw_n, -1.0) } else { raw_n };
                    let eps = (1e-9_f64).max(1e-7 * seg_len);
                    let far_pt = add3(hit, scale3(n, -eps));
                    let next_comp = self.classify(far_pt);
                    let d_cur = self.diffusivity(cur_comp);
                    let d_next = self.diffusivity(next_comp);
                    let kappa = self.compartments[hit_ci].permeability;
                    surf *= self.surf_factor(cur_comp);

                    let p_cross = if kappa > 0.0 && d_cur > 0.0 && d_next > 0.0 {
                        let pa = kappa * (PI * self.dt_s / d_cur).sqrt();
                        let pb = kappa * (PI * self.dt_s / d_next).sqrt();
                        (pa / (1.0 + 0.5 * (pa + pb))).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };

                    if p_cross > 0.0 && rng.uniform_open() < p_cross {
                        // Cross membrane with detailed-balance step rescaling sqrt(D_next / D_cur).
                        let scale = (d_next / d_cur).sqrt();
                        cur = far_pt;
                        cur_comp = next_comp;
                        rem = scale3(rest, scale);
                        walls.crossings += 1;
                    } else {
                        // Specular reflection back into current compartment.
                        let dot_rn = dot3(rest, n);
                        rem = sub3(rest, scale3(n, 2.0 * dot_rn));
                        cur = add3(hit, scale3(n, eps));
                        walls.reflections += 1;
                    }
                }
            }
        }
        if !completed {
            walls.bounce_cap_hits += 1;
        }
        *pos = cur;
        *comp = cur_comp;
        (surf, delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradientSchedule, McSettings, Substrate, simulate};

    fn cube_mesh(center: [f64; 3], half: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let [cx, cy, cz] = center;
        let h = half;
        let verts = vec![
            [cx - h, cy - h, cz - h],
            [cx + h, cy - h, cz - h],
            [cx + h, cy + h, cz - h],
            [cx - h, cy + h, cz - h],
            [cx - h, cy - h, cz + h],
            [cx + h, cy - h, cz + h],
            [cx + h, cy + h, cz + h],
            [cx - h, cy + h, cz + h],
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (verts, tris)
    }

    /// The signal used to stay exactly 1 around magnetic grains, as if they had no field.
    #[test]
    fn composite_mixed_substrate_with_nested_organelle_and_exchange() {
        let (mv, mt) = cube_mesh([12e-6, 0.0, 0.0], 3e-6);
        let sub = Substrate::Composite {
            components: vec![
                // Outer soma sphere
                CompositeComponent::Sphere {
                    name: "soma".into(),
                    center_m: [0.0, 0.0, 0.0],
                    radius_m: 6e-6,
                    diffusivity_m2_s: 2.0e-9,
                    permeability_m_s: 1e-4,
                    t1_s: Some(1.5),
                    t2_s: Some(0.080),
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
                // Nested nucleus organelle inside soma with shorter T2 and lower D
                CompositeComponent::Sphere {
                    name: "nucleus".into(),
                    center_m: [0.0, 0.0, 0.0],
                    radius_m: 3e-6,
                    diffusivity_m2_s: 0.8e-9,
                    permeability_m_s: 5e-5,
                    t1_s: Some(1.1),
                    t2_s: Some(0.030),
                    m0: 1.0,
                    b0_offset_hz: 15.0,
                },
                // Neighbouring axon cylinder
                CompositeComponent::Cylinder {
                    name: "axon".into(),
                    center_m: [-12e-6, 0.0, 0.0],
                    axis: [0.0, 0.0, 1.0],
                    radius_m: 2e-6,
                    half_length_m: Some(15e-6),
                    diffusivity_m2_s: 2.0e-9,
                    permeability_m_s: 0.0,
                    t1_s: Some(1.0),
                    t2_s: Some(0.050),
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
                // Neighbouring triangle-mesh glial cell
                CompositeComponent::Mesh(MeshCompartment {
                    name: "glia".into(),
                    vertices: mv,
                    triangles: mt,
                    diffusivity_m2_s: 1.5e-9,
                    permeability_m_s: 2e-4,
                    t1_s: Some(1.3),
                    t2_s: Some(0.060),
                    m0: 1.0,
                    b0_offset_hz: -10.0,
                }),
            ],
            extra_diffusivity_m2_s: 2.5e-9,
            extra_t1_s: Some(2.0),
            extra_t2_s: Some(0.100),
            extra_m0: 1.0,
            spawn_bounds_m: Some([[-16e-6, -8e-6, -8e-6], [16e-6, 8e-6, 8e-6]]),
            periodic_box_m: Some([32e-6, 16e-6, 16e-6]),
        };
        let sched =
            GradientSchedule::Pgse { g_t_m: [0.04, 0.0, 0.0], delta_s: 4e-3, big_delta_s: 12e-3 };
        let settings = McSettings { walkers: 1024, dt_s: 2e-5, seed: 7, ..McSettings::default() };
        let res = simulate(&sub, &sched, settings).expect("composite MC simulation");
        assert!(res.magnitude > 0.05 && res.magnitude < 1.0, "mag={}", res.magnitude);
        assert!(
            res.membrane_crossings > 0,
            "expected membrane crossings across permeable compartments"
        );
        assert!(res.membrane_reflections > 0, "expected reflections off membranes");
    }

    #[test]
    fn dynamic_wall_swelling_increases_restricted_sphere_msd() {
        let sub = Substrate::Sphere {
            radius_m: 4e-6,
            intra_diffusivity_m2_s: 2.0e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            spacing_m: None,
        };
        let sched =
            GradientSchedule::Pgse { g_t_m: [0.05, 0.0, 0.0], delta_s: 5e-3, big_delta_s: 15e-3 };
        let base = McSettings { walkers: 2048, dt_s: 2e-5, seed: 11, ..McSettings::default() };
        let res_static = simulate(&sub, &sched, base.clone()).expect("static sphere");
        let swelling = McSettings {
            wall_dynamics: WallDynamics::Linear {
                rate_per_s: 25.0, // +50% radius over 20 ms
                min_scale: 0.5,
                max_scale: 2.0,
            },
            ..base
        };
        let res_swell = simulate(&sub, &sched, swelling).expect("swelling sphere");
        assert!(
            res_swell.msd_m2 > res_static.msd_m2 * 1.25,
            "swelling MSD ({:.3e}) should significantly exceed static MSD ({:.3e})",
            res_swell.msd_m2,
            res_static.msd_m2
        );
        assert!(
            res_swell.magnitude < res_static.magnitude,
            "swelling sphere should have stronger diffusion attenuation ({} vs {})",
            res_swell.magnitude,
            res_static.magnitude
        );
    }

    #[test]
    fn multi_compartment_mesh_differentiates_t2_and_exchanges() {
        let (v1, t1) = cube_mesh([-5e-6, 0.0, 0.0], 3e-6);
        let (v2, t2) = cube_mesh([5e-6, 0.0, 0.0], 3e-6);
        let sub_fast_t2 = Substrate::MultiCompartmentMesh {
            compartments: vec![
                MeshCompartment {
                    name: "cell_a".into(),
                    vertices: v1.clone(),
                    triangles: t1.clone(),
                    diffusivity_m2_s: 1.5e-9,
                    permeability_m_s: 1e-4,
                    t1_s: Some(1.0),
                    t2_s: Some(0.010), // short T2
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
                MeshCompartment {
                    name: "cell_b".into(),
                    vertices: v2.clone(),
                    triangles: t2.clone(),
                    diffusivity_m2_s: 1.5e-9,
                    permeability_m_s: 1e-4,
                    t1_s: Some(1.0),
                    t2_s: Some(0.010),
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
            ],
            extra_diffusivity_m2_s: 2.0e-9,
            extra_t1_s: Some(2.0),
            extra_t2_s: Some(0.100),
            extra_m0: 1.0,
            spawn_bounds_m: Some([[-9e-6, -4e-6, -4e-6], [9e-6, 4e-6, 4e-6]]),
            periodic_box_m: None,
        };
        let sub_long_t2 = Substrate::MultiCompartmentMesh {
            compartments: vec![
                MeshCompartment {
                    name: "cell_a".into(),
                    vertices: v1,
                    triangles: t1,
                    diffusivity_m2_s: 1.5e-9,
                    permeability_m_s: 1e-4,
                    t1_s: Some(1.0),
                    t2_s: Some(0.100), // long T2
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
                MeshCompartment {
                    name: "cell_b".into(),
                    vertices: v2,
                    triangles: t2,
                    diffusivity_m2_s: 1.5e-9,
                    permeability_m_s: 1e-4,
                    t1_s: Some(1.0),
                    t2_s: Some(0.100),
                    m0: 1.0,
                    b0_offset_hz: 0.0,
                },
            ],
            extra_diffusivity_m2_s: 2.0e-9,
            extra_t1_s: Some(2.0),
            extra_t2_s: Some(0.100),
            extra_m0: 1.0,
            spawn_bounds_m: Some([[-9e-6, -4e-6, -4e-6], [9e-6, 4e-6, 4e-6]]),
            periodic_box_m: None,
        };
        let sched =
            GradientSchedule::Pgse { g_t_m: [0.0, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 10e-3 };
        let settings = McSettings { walkers: 1024, dt_s: 5e-5, seed: 13, ..McSettings::default() };
        let r_short = simulate(&sub_fast_t2, &sched, settings.clone()).expect("short T2 mesh");
        let r_long = simulate(&sub_long_t2, &sched, settings).expect("long T2 mesh");
        assert!(
            r_long.magnitude > r_short.magnitude + 0.15,
            "per-compartment T2 should strongly attenuate short-T2 cells ({} vs {})",
            r_short.magnitude,
            r_long.magnitude
        );
    }

    #[test]
    fn periodic_wrap_never_teleports_walkers_into_impermeable_cell() {
        // Regression: previously wrapping at the end of a step re-classified `cur_comp` after
        // wrapping, allowing extracellular walkers stepping across a periodic face to teleport
        // inside an impermeable compartment placed near the opposite face.
        let sub = Substrate::Composite {
            components: vec![CompositeComponent::Sphere {
                name: "edge_cell".into(),
                center_m: [-3.5e-6, 0.0, 0.0], // close to left periodic boundary x = -5e-6
                radius_m: 1.4e-6,
                diffusivity_m2_s: 1.0e-9,
                permeability_m_s: 0.0, // strictly impermeable!
                t1_s: Some(1.0),
                t2_s: Some(0.005), // very short T2: any trapped walker would rapidly decay
                m0: 0.0,           // spawn strictly in extracellular space only!
                b0_offset_hz: 0.0,
            }],
            extra_diffusivity_m2_s: 2.5e-9,
            extra_t1_s: Some(2.0),
            extra_t2_s: Some(10.0), // virtually no T2 decay in extracellular space
            extra_m0: 1.0,
            spawn_bounds_m: Some([[-5e-6, -5e-6, -5e-6], [5e-6, 5e-6, 5e-6]]),
            periodic_box_m: Some([10e-6, 10e-6, 10e-6]),
        };
        let sched =
            GradientSchedule::Pgse { g_t_m: [0.0, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 10e-3 };
        let settings = McSettings { walkers: 512, dt_s: 4e-5, seed: 29, ..McSettings::default() };
        let res = simulate(&sub, &sched, settings).expect("periodic impermeable test");
        assert_eq!(res.membrane_crossings, 0, "impermeable cell must allow zero crossings");
        // With extra T2 = 10 s over 12 ms, exp(-0.012/10) = 0.9988; any teleported walker into
        // T2 = 5 ms would drop magnitude well below 0.99!
        assert!(
            res.magnitude > 0.995,
            "extracellular walkers teleported into short-T2 impermeable cell: mag={}",
            res.magnitude
        );
    }
}
