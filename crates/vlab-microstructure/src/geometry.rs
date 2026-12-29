use std::{
    collections::HashMap,
    f64::consts::{PI, TAU},
};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::dot3;

use super::{
    CompositeComponent, CylinderSpec, MAX_SPAWN_TRIES, McSettings, SpawnRegion, Substrate,
    bvh::MeshBvh,
    multicomp::{MultiCompData, compile_multicomp},
    myelin::{MeshDipoleField, MyelinDipole, SheathField, SphereDipole, myelin_dipole_omega},
    schedule::orthonormal_basis,
    walker::Rng,
};

/// Largest standard deviation of a step per axis, in half-widths of the compartment that holds it.
const MAX_STEP_PER_HALF_WIDTH: f64 = 5.0;

/// Largest variance of a step per axis, in units of `R * gap` of the spaces between cells. Measured
/// between parallel cylinders on a square lattice, the diffusivity comes out 14 percent too low at
/// 0.9, 5 percent at 0.22 and 2 to 3 percent here. Between spheres the error is smaller.
const MAX_STEP_VARIANCE_PER_THROAT: f64 = 0.1;
/// Walls closer than this fraction of their radius touch: no water passes.
const TOUCHING: f64 = 1e-3;

/// Crossing probabilities `(a -> b, b -> a)` per wall encounter of a membrane with permeability
/// `kappa` between diffusivities `d_a` and `d_b`.
///
/// With `p0_i = kappa * sqrt(pi * dt / D_i)` the net flux of a random walk through the wall is
/// `kappa * (c_a - c_b)` when `P_i = p0_i / (1 + (p0_a + p0_b) / 2)`: the denominator accounts for
/// the concentration gradient over one step length on both sides. The common denominator keeps
/// `P_a * sqrt(D_a) = P_b * sqrt(D_b)`, so equal concentrations exchange equal numbers.
fn membrane_trans_probs(kappa: f64, dt_s: f64, d_a: f64, d_b: f64) -> Result<(f64, f64), Error> {
    if kappa <= 0.0 {
        return Ok((0.0, 0.0));
    }
    if d_a <= 0.0 || d_b <= 0.0 {
        return Err(Kind::Usage
            .error("permeability_m_s > 0 needs a positive diffusivity on both sides of the wall"));
    }
    let p0 = |d: f64| kappa * (PI * dt_s / d).sqrt();
    let (a, b) = (p0(d_a), p0(d_b));
    let norm = 1.0 / (1.0 + 0.5 * (a + b));
    let (p_ab, p_ba) = (a * norm, b * norm);
    if !p_ab.is_finite() || !p_ba.is_finite() || p_ab.max(p_ba) > 1.0 {
        let dt_max = dt_s * (2.0 / (a - b)).powi(2);
        return Err(Kind::Usage.error(format!(
            "dt_s {dt_s:.3e} is too coarse for permeability_m_s {kappa:.3e} between these \
             diffusivities; use at most {dt_max:.3e}"
        )));
    }
    Ok((p_ab, p_ba))
}

/// Precomputed cylinder geometry for zero-division / zero-`ln` hot inner loops.
#[derive(Clone, Copy)]
pub(super) struct PreparedCylinder {
    pub(super) cx: f64,
    pub(super) cy: f64,
    pub(super) r_in: f64,
    pub(super) r_in_sq: f64,
    pub(super) r_wall: f64,
    pub(super) r_wall_sq: f64,
    pub(super) area_diff: f64,
    pub(super) ln_ratio: f64,
    pub(super) has_sheath: bool,
}

impl PreparedCylinder {
    fn from_spec(c: CylinderSpec, box_size: [f64; 2]) -> Self {
        let has_sheath = c.outer_radius_m > c.radius_m;
        let r_wall = if has_sheath { c.outer_radius_m } else { c.radius_m };
        let r_in_sq = c.radius_m * c.radius_m;
        let r_wall_sq = r_wall * r_wall;
        Self {
            cx: c.center[0].rem_euclid(box_size[0]),
            cy: c.center[1].rem_euclid(box_size[1]),
            r_in: c.radius_m,
            r_in_sq,
            r_wall,
            r_wall_sq,
            area_diff: (r_wall_sq - r_in_sq).max(0.0),
            ln_ratio: if has_sheath { (r_wall / c.radius_m).ln() } else { 0.0 },
            has_sheath,
        }
    }
}

/// Validated cylinders of a periodic cell: finite radii, each smaller than half the cell, and no
/// two overlapping (myelin included), also across the cell border.
fn prepare_cylinders(
    cylinders: &[CylinderSpec],
    box_size: [f64; 2],
) -> Result<Vec<PreparedCylinder>, Error> {
    check_cylinders(cylinders)?;
    if !box_size.iter().all(|&b| b.is_finite() && b > 0.0) {
        return Err(Kind::Usage.error("box_size_m must be finite and > 0"));
    }
    let half = 0.5 * box_size[0].min(box_size[1]);
    let prep: Vec<PreparedCylinder> =
        cylinders.iter().map(|&c| PreparedCylinder::from_spec(c, box_size)).collect();
    if prep.iter().any(|c| c.r_wall >= half) {
        return Err(Kind::Usage.error(
            "periodic cylinder outer radius must be strictly smaller than half box_size_m",
        ));
    }
    let grid = CellGrid2D::build(&prep, box_size, 0.0);
    for (i, a) in prep.iter().enumerate() {
        let mut overlap = None;
        grid.for_each_nearby(a.cx, a.cy, |j| {
            let b = &prep[j];
            let (dx, dy) = periodic_delta_wrapped(a.cx, a.cy, b.cx, b.cy, box_size);
            if j > i && dx.hypot(dy) < (a.r_wall + b.r_wall) * (1.0 - 1e-9) {
                overlap = Some(j);
            }
        });
        if let Some(j) = overlap {
            return Err(Kind::Usage.error(format!("cylinders {i} and {j} overlap")));
        }
    }
    Ok(prep)
}

fn check_cylinders(cylinders: &[CylinderSpec]) -> Result<(), Error> {
    if cylinders.is_empty() {
        return Err(Kind::Usage.error("cylinders must not be empty"));
    }
    for c in cylinders {
        if !c.radius_m.is_finite() || c.radius_m <= 0.0 {
            return Err(Kind::Usage.error("cylinder radius_m must be finite and > 0"));
        }
        if !c.center.iter().all(|v| v.is_finite())
            || !c.outer_radius_m.is_finite()
            || c.outer_radius_m < 0.0
            || (c.outer_radius_m > 0.0 && c.outer_radius_m < c.radius_m)
        {
            return Err(Kind::Usage.error(
                "cylinder parameters must be finite and outer_radius_m must be 0 or >= radius_m",
            ));
        }
    }
    Ok(())
}

/// A closed cylinder stands alone.
fn single_cylinder(cylinders: &[CylinderSpec]) -> Result<CylinderSpec, Error> {
    check_cylinders(cylinders)?;
    match cylinders {
        [c] => Ok(*c),
        _ => Err(Kind::Usage.error("several cylinders need box_size_m")),
    }
}

pub(super) struct CellGrid2D {
    nx: usize,
    ny: usize,
    inv_cx: f64,
    inv_cy: f64,
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl CellGrid2D {
    fn build(cyls: &[PreparedCylinder], box_size: [f64; 2], step_margin: f64) -> Self {
        let max_r = cyls.iter().map(|c| c.r_wall).fold(0.0_f64, f64::max).max(1e-9);
        // The 3x3 neighbourhood must hold every cylinder that a step can reach.
        let target =
            (2.2 * max_r).max(max_r + step_margin).max(box_size[0] / 64.0).max(box_size[1] / 64.0);
        let nx = ((box_size[0] / target).floor() as usize).clamp(1, 64);
        let ny = ((box_size[1] / target).floor() as usize).clamp(1, 64);
        let inv_cx = nx as f64 / box_size[0];
        let inv_cy = ny as f64 / box_size[1];
        let n_cells = nx * ny;

        let mut counts = vec![0usize; n_cells];
        for c in cyls {
            let ix = ((c.cx * inv_cx) as usize).min(nx - 1);
            let iy = ((c.cy * inv_cy) as usize).min(ny - 1);
            counts[iy * nx + ix] += 1;
        }
        let mut offsets = vec![0usize; n_cells + 1];
        for i in 0..n_cells {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..n_cells].to_vec();
        let mut items = vec![0usize; cyls.len()];
        for (idx, c) in cyls.iter().enumerate() {
            let ix = ((c.cx * inv_cx) as usize).min(nx - 1);
            let iy = ((c.cy * inv_cy) as usize).min(ny - 1);
            let cell = iy * nx + ix;
            items[cursor[cell]] = idx;
            cursor[cell] += 1;
        }
        Self { nx, ny, inv_cx, inv_cy, offsets, items }
    }

    #[inline]
    pub(super) fn for_each_nearby(&self, wx: f64, wy: f64, mut f: impl FnMut(usize)) {
        let cx = ((wx * self.inv_cx) as usize).min(self.nx - 1);
        let cy = ((wy * self.inv_cy) as usize).min(self.ny - 1);
        let dx_range: &[isize] = if self.nx == 1 {
            &[0]
        } else if self.nx == 2 {
            &[0, 1]
        } else {
            &[-1, 0, 1]
        };
        let dy_range: &[isize] = if self.ny == 1 {
            &[0]
        } else if self.ny == 2 {
            &[0, 1]
        } else {
            &[-1, 0, 1]
        };
        for &dy in dy_range {
            let ny_i = (cy as isize + dy).rem_euclid(self.ny as isize) as usize;
            let row = ny_i * self.nx;
            for &dx in dx_range {
                let nx_i = (cx as isize + dx).rem_euclid(self.nx as isize) as usize;
                let cell = row + nx_i;
                for &idx in &self.items[self.offsets[cell]..self.offsets[cell + 1]] {
                    f(idx);
                }
            }
        }
    }
}

/// Precomputed refocusing and multi-echo step indices shared read-only across Rayon threads.
pub(super) struct EventPlan {
    /// Sorted 0-based step indices where a 180-deg refocusing pulse negates `phi_b0`.
    pub(super) refocus_steps: Vec<usize>,
    /// Sorted 1-based step counts (`1..=n_steps`) where intermediate echoes are recorded.
    pub(super) echo_steps: Vec<usize>,
}

impl EventPlan {
    pub(super) fn build(n_steps: usize, dt_s: f64, settings: &McSettings) -> Result<Self, Error> {
        if n_steps < 2 && (settings.refocus_b0 || !settings.refocus_times_s.is_empty()) {
            return Err(Kind::Usage.error("refocusing needs at least two time steps; reduce dt_s"));
        }
        let total_t = n_steps as f64 * dt_s;
        let mut refocus_steps = Vec::new();
        if !settings.refocus_times_s.is_empty() {
            for &t in &settings.refocus_times_s {
                if !t.is_finite() || t <= 0.0 || t >= total_t {
                    return Err(Kind::Usage.error(
                        "refocus_times_s entries must be finite and strictly inside (0, total_duration)",
                    ));
                }
                let step = ((t / dt_s).round() as usize).clamp(1, n_steps - 1);
                refocus_steps.push(step);
            }
            refocus_steps.sort_unstable();
        } else if settings.refocus_b0 {
            refocus_steps.push(n_steps / 2);
        }

        let mut echo_steps = Vec::with_capacity(settings.echo_times_s.len());
        for &t in &settings.echo_times_s {
            if !t.is_finite() || t <= 0.0 || t > total_t + 0.5 * dt_s {
                return Err(Kind::Usage
                    .error("echo_times_s entries must be finite and in (0, total_duration]"));
            }
            let step = ((t / dt_s).round() as usize).clamp(1, n_steps);
            echo_steps.push(step);
        }
        echo_steps.sort_unstable();
        Ok(Self { refocus_steps, echo_steps })
    }
}

/// Precomputed per-step T1/T2 (full and half-step) and surface factors per wall encounter.
#[derive(Clone, Copy)]
pub(super) struct RelaxFactors {
    pub(super) step_in: f64,
    pub(super) step_myelin: f64,
    pub(super) step_ex: f64,
    pub(super) step_half_in: f64,
    pub(super) step_half_myelin: f64,
    pub(super) step_half_ex: f64,
    pub(super) t1_in: f64,
    pub(super) t1_myelin: f64,
    pub(super) t1_ex: f64,
    pub(super) t1_half_in: f64,
    pub(super) t1_half_myelin: f64,
    pub(super) t1_half_ex: f64,
    pub(super) surf_in: f64,
    pub(super) surf_myelin: f64,
    pub(super) surf_ex: f64,
}

/// Transverse magnetisation left after one wall encounter from a side with diffusivity `d`.
///
/// Water that swaps with the macromolecules of the membrane loses its transverse magnetisation
/// there, whatever their saturation, so both surface rates count in full.
pub(super) fn surface_keep(settings: &McSettings, dt_s: f64, d: f64) -> f64 {
    let rho = settings.surface_relaxivity_m_s + settings.surface_mt_rate_m_s;
    if rho > 0.0 && d > 0.0 { (-rho * (PI * dt_s / d).sqrt()).exp() } else { 1.0 }
}

impl RelaxFactors {
    fn new(
        settings: &McSettings,
        dt_s: f64,
        d_in: f64,
        d_myelin: f64,
        d_ex: f64,
    ) -> Result<Self, Error> {
        let step_for = |t: Option<f64>, label: &str| -> Result<(f64, f64), Error> {
            match t {
                None => Ok((1.0, 1.0)),
                Some(v) if v.is_finite() && v > 0.0 => {
                    Ok(((-dt_s / v).exp(), (-0.5 * dt_s / v).exp()))
                }
                _ => Err(Kind::Usage.error(format!("{label} must be finite and positive"))),
            }
        };
        if !settings.surface_relaxivity_m_s.is_finite() || settings.surface_relaxivity_m_s < 0.0 {
            return Err(Kind::Usage.error("surface_relaxivity_m_s must be finite and >= 0"));
        }
        if !settings.surface_mt_rate_m_s.is_finite() || settings.surface_mt_rate_m_s < 0.0 {
            return Err(Kind::Usage.error("surface_mt_rate_m_s must be finite and >= 0"));
        }
        if !settings.mt_saturation.is_finite() || !(0.0..=1.0).contains(&settings.mt_saturation) {
            return Err(Kind::Usage.error("mt_saturation must be finite and in [0, 1]"));
        }
        let (step_in, step_half_in) = step_for(settings.t2_intra_s, "T2")?;
        let (step_myelin, step_half_myelin) = step_for(settings.t2_myelin_s, "T2")?;
        let (step_ex, step_half_ex) = step_for(settings.t2_extra_s.or(settings.t2_intra_s), "T2")?;
        let (t1_in, t1_half_in) = step_for(settings.t1_intra_s, "T1")?;
        let (t1_myelin, t1_half_myelin) = step_for(settings.t1_myelin_s, "T1")?;
        let (t1_ex, t1_half_ex) = step_for(settings.t1_extra_s.or(settings.t1_intra_s), "T1")?;
        let surf = |d: f64| surface_keep(settings, dt_s, d);
        Ok(Self {
            step_in,
            step_myelin,
            step_ex,
            step_half_in,
            step_half_myelin,
            step_half_ex,
            t1_in,
            t1_myelin,
            t1_ex,
            t1_half_in,
            t1_half_myelin,
            t1_half_ex,
            surf_in: surf(d_in),
            surf_myelin: surf(d_myelin),
            surf_ex: surf(d_ex),
        })
    }
}

impl CompiledSubstrate {
    /// Net exchange per wall crossing: `kappa` times this factor gives the crossing rate per unit
    /// area and concentration (see `membrane_trans_probs`).
    pub(super) fn crossing_factor(&self) -> f64 {
        match self {
            CompiledSubstrate::PeriodicSpheres(d) => 1.0 - 0.5 * (d.p_in_ex + d.p_ex_in),
            CompiledSubstrate::PeriodicCylinders(d) => 1.0 - 0.5 * (d.p_in_ex + d.p_ex_in),
            _ => 1.0,
        }
    }
}

pub(super) struct PeriodicSpheresData {
    pub(super) radius: f64,
    pub(super) spacing: f64,
    pub(super) sigma_in: f64,
    pub(super) sigma_ex: f64,
    pub(super) p_in_ex: f64,
    pub(super) p_ex_in: f64,
    pub(super) relax: RelaxFactors,
    pub(super) dipole: SphereDipole,
}

pub(super) struct ClosedCylinderData {
    pub(super) basis: [[f64; 3]; 3],
    pub(super) center: [f64; 2],
    pub(super) radius: f64,
    pub(super) outer_radius: f64,
    pub(super) waves_local: Vec<[f64; 3]>,
    pub(super) sigma: f64,
    pub(super) sigma_myelin: f64,
    pub(super) myelin_density: f64,
    pub(super) relax: RelaxFactors,
    pub(super) dipole: MyelinDipole,
}

pub(super) struct PeriodicCylindersData {
    pub(super) basis: [[f64; 3]; 3],
    pub(super) cyls: Vec<PreparedCylinder>,
    pub(super) grid: CellGrid2D,
    pub(super) box_size: [f64; 2],
    pub(super) waves_local: Vec<[f64; 3]>,
    pub(super) sigma_in: f64,
    pub(super) sigma_myelin: f64,
    pub(super) sigma_ex: f64,
    pub(super) myelin_density: f64,
    pub(super) p_in_ex: f64,
    pub(super) p_ex_in: f64,
    pub(super) relax: RelaxFactors,
    pub(super) dipole: MyelinDipole,
    pub(super) field: SheathField,
}

pub(super) struct ParallelPlatesData {
    pub(super) basis: [[f64; 3]; 3],
    pub(super) spacing: f64,
    pub(super) waves_local: Vec<[f64; 3]>,
    pub(super) sigma: f64,
    pub(super) p_trans: f64,
    pub(super) relax: RelaxFactors,
}

pub(super) struct MeshData {
    pub(super) bvh: MeshBvh,
    /// Every edge joins exactly two triangles: the surface has an inside.
    pub(super) closed: bool,
    pub(super) region: SpawnRegion,
    pub(super) spawn: [[f64; 3]; 2],
    /// Optional 3D periodic unit-cell origin and box extents `[Lx, Ly, Lz]` in metres.
    pub(super) periodic_origin: [f64; 3],
    pub(super) periodic_box: Option<[f64; 3]>,
    /// Minimum characteristic triangle edge / feature length for narrow-passage step-size checks.
    pub(super) min_feature_m: f64,
    pub(super) sigma_in: f64,
    pub(super) sigma_ex: f64,
    pub(super) p_in_ex: f64,
    pub(super) p_ex_in: f64,
    pub(super) relax: RelaxFactors,
    pub(super) dipole: MeshDipoleField,
}

impl MeshData {
    /// Uniform place in the spawn box with its side of the surface, unless `region` excludes it.
    /// An open mesh has no inside; its water counts as one compartment.
    fn try_spawn(&self, rng: &mut Rng) -> Option<([f64; 3], bool)> {
        let [lo, hi] = self.spawn;
        let p = std::array::from_fn(|k| lo[k] + rng.uniform_open() * (hi[k] - lo[k]));
        let inside = !self.closed || self.bvh.contains(p);
        let wanted = match self.region {
            SpawnRegion::All => true,
            SpawnRegion::Intra => inside,
            SpawnRegion::Extra => !inside,
        };
        wanted.then_some((p, inside))
    }

    pub(super) fn spawn(&self, rng: &mut Rng) -> Result<([f64; 3], bool), Error> {
        (0..MAX_SPAWN_TRIES).find_map(|_| self.try_spawn(rng)).ok_or_else(|| {
            Kind::Refused.error("found no starting place in the requested spawn_region")
        })
    }
}

/// Whether every edge joins exactly two triangles. Vertices at the same place count as one.
fn mesh_is_closed(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> bool {
    let place = |i: usize| vertices[i].map(|c| (c + 0.0).to_bits());
    let mut edges = HashMap::with_capacity(triangles.len() * 3 / 2);
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (place(a), place(b));
            // A triangle without area may collapse an edge to a point.
            if a != b {
                *edges.entry(if a < b { (a, b) } else { (b, a) }).or_insert(0_u32) += 1;
            }
        }
    }
    edges.values().all(|&n| n == 2)
}

/// Walls reflect at most `MAX_BOUNCES_PER_STEP` times per step. Steps up to five times the
/// half-width of a compartment stay clear of that limit.
fn check_step(sigma: f64, half_width: f64, dt_s: f64, what: &str) -> Result<(), Error> {
    if sigma > MAX_STEP_PER_HALF_WIDTH * half_width {
        let dt_max = dt_s * (MAX_STEP_PER_HALF_WIDTH * half_width / sigma).powi(2);
        return Err(Kind::Usage.error(format!(
            "dt_s {dt_s:.3e} is too coarse for the size of the {what}; use at most {dt_max:.3e}"
        )));
    }
    Ok(())
}

impl CompiledSubstrate {
    /// Says so when the steps are long for the spaces between the cells. Walkers then rarely find
    /// the narrow passages, and diffusion around the cells comes out too low.
    pub(super) fn throat_warning(&self, dt_s: f64) -> Option<String> {
        let (sigma, throat) = match self {
            Self::PeriodicSpheres(d) => {
                let gap = d.spacing - 2.0 * d.radius;
                (d.sigma_ex, if gap > TOUCHING * d.radius { d.radius * gap } else { f64::INFINITY })
            }
            Self::PeriodicCylinders(d) => {
                let reach = d.sigma_ex * d.sigma_ex / MAX_STEP_VARIANCE_PER_THROAT;
                (d.sigma_ex, typical_throat(&d.cyls, d.box_size, reach))
            }
            Self::Mesh(d) => {
                // Warn if step std exceeds half the smallest triangle feature length of the mesh.
                let feat = d.min_feature_m;
                let sig = d.sigma_in.max(d.sigma_ex);
                if feat.is_finite() && feat > 0.0 && sig > 0.5 * feat {
                    let dt_max = dt_s * (0.5 * feat / sig).powi(2);
                    return Some(format!(
                        "dt_s {dt_s:.3e} is coarse relative to triangle-mesh feature size {feat:.3e} m; use at most {dt_max:.3e}"
                    ));
                }
                return None;
            }
            _ => return None,
        };
        let ratio = sigma * sigma / (MAX_STEP_VARIANCE_PER_THROAT * throat);
        (ratio > 1.0 + 1e-9).then(|| {
            format!(
                "dt_s {dt_s:.3e} is long for the narrow spaces between the cells: diffusion there \
                 comes out too low; use at most {:.3e}",
                dt_s / ratio
            )
        })
    }
}

/// Median over the cylinders of `R * gap` towards the nearest neighbour that does not touch it.
/// Values above `reach` count as infinite.
fn typical_throat(cyls: &[PreparedCylinder], box_size: [f64; 2], reach: f64) -> f64 {
    let (r_min, r_max) = cyls
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(lo, hi), c| (lo.min(c.r_wall), hi.max(c.r_wall)));
    let grid = CellGrid2D::build(cyls, box_size, r_max + reach / r_min);
    let mut throats: Vec<f64> = cyls
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let mut best = f64::INFINITY;
            let mut consider = |radius: f64, gap: f64| {
                if gap > TOUCHING * radius && radius * gap <= reach {
                    best = best.min(radius * gap);
                }
            };
            consider(a.r_wall, box_size[0].min(box_size[1]) - 2.0 * a.r_wall);
            grid.for_each_nearby(a.cx, a.cy, |j| {
                if j != i {
                    let b = &cyls[j];
                    let (dx, dy) = periodic_delta_wrapped(a.cx, a.cy, b.cx, b.cy, box_size);
                    let radius = 2.0 * a.r_wall * b.r_wall / (a.r_wall + b.r_wall);
                    consider(radius, dx.hypot(dy) - a.r_wall - b.r_wall);
                }
            });
            best
        })
        .collect();
    let middle = (throats.len() - 1) / 2;
    *throats.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// Precompiled substrate (validated once, shared read-only across Rayon threads).
pub(super) enum CompiledSubstrate {
    Free { sigma: f64, relax: RelaxFactors },
    ParallelPlates(ParallelPlatesData),
    ClosedSphere { radius: f64, sigma: f64, relax: RelaxFactors },
    PeriodicSpheres(PeriodicSpheresData),
    ClosedCylinder(ClosedCylinderData),
    PeriodicCylinders(PeriodicCylindersData),
    Mesh(MeshData),
    MultiComp(MultiCompData),
}

fn project_waves(waves: &[[f64; 3]], u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> Vec<[f64; 3]> {
    waves.iter().map(|&g| [dot3(g, u), dot3(g, v), dot3(g, w)]).collect()
}

fn check_not_negative(d: f64, name: &str) -> Result<(), Error> {
    if !d.is_finite() || d < 0.0 {
        return Err(Kind::Usage.error(format!("{name} must be finite and >= 0")));
    }
    Ok(())
}

fn check_positive(v: f64, name: &str) -> Result<(), Error> {
    if !v.is_finite() || v <= 0.0 {
        return Err(Kind::Usage.error(format!("{name} must be finite and > 0")));
    }
    Ok(())
}

/// Root-mean-square step along one axis.
fn step_sigma(diffusivity: f64, dt_s: f64) -> f64 {
    (2.0 * diffusivity * dt_s).sqrt()
}

/// What every kind of substrate needs to be compiled.
struct Compiler<'a> {
    waves: &'a [[f64; 3]],
    dt_s: f64,
    settings: &'a McSettings,
    d_myelin: f64,
}

/// Diffusivity inside, optionally outside, and the permeability of the wall between them.
#[derive(Clone, Copy)]
struct Water {
    inside: f64,
    outside: Option<f64>,
    permeability: f64,
}

impl Water {
    fn check(&self, inside_name: &str) -> Result<(), Error> {
        check_not_negative(self.inside, inside_name)?;
        check_not_negative(self.outside.unwrap_or(0.0), "extra_diffusivity_m2_s")?;
        check_not_negative(self.permeability, "permeability_m_s")
    }

    /// Outside, or the value inside when none is given.
    fn d_ex(&self) -> f64 {
        self.outside.unwrap_or(self.inside)
    }
}

impl Compiler<'_> {
    fn new<'a>(
        waves: &'a [[f64; 3]],
        dt_s: f64,
        settings: &'a McSettings,
    ) -> Result<Compiler<'a>, Error> {
        if !settings.field_t.is_finite()
            || settings.field_t <= 0.0
            || !settings.myelin_chi_iso_ppm.is_finite()
            || !settings.myelin_chi_aniso_ppm.is_finite()
            || !settings.myelin_shift_ppm.is_finite()
            || !settings.myelin_water_density.is_finite()
            || settings.myelin_water_density < 0.0
        {
            return Err(Kind::Usage.error(
                "field_t, myelin susceptibilities, shift, and water density must be valid",
            ));
        }
        let d_myelin = settings.myelin_diffusivity_m2_s.unwrap_or(0.0);
        check_not_negative(d_myelin, "myelin_diffusivity_m2_s")?;
        Ok(Compiler { waves, dt_s, settings, d_myelin })
    }

    fn sigma(&self, diffusivity: f64) -> f64 {
        step_sigma(diffusivity, self.dt_s)
    }

    fn relax(&self, d_in: f64, d_myelin: f64, d_ex: f64) -> Result<RelaxFactors, Error> {
        RelaxFactors::new(self.settings, self.dt_s, d_in, d_myelin, d_ex)
    }

    fn plates(
        &self,
        spacing: f64,
        normal: [f64; 3],
        d: f64,
        permeability: f64,
    ) -> Result<CompiledSubstrate, Error> {
        check_positive(spacing, "spacing_m")?;
        check_not_negative(d, "diffusivity_m2_s")?;
        check_not_negative(permeability, "permeability_m_s")?;
        let sigma = self.sigma(d);
        check_step(sigma, 0.5 * spacing, self.dt_s, "gap between the plates")?;
        let (u, v, n) = orthonormal_basis(normal)?;
        let relax = self.relax(d, 0.0, d)?;
        let (p_trans, _) = membrane_trans_probs(permeability, self.dt_s, d, d)?;
        Ok(CompiledSubstrate::ParallelPlates(ParallelPlatesData {
            basis: [u, v, n],
            spacing,
            waves_local: project_waves(self.waves, u, v, n),
            sigma,
            p_trans,
            relax,
        }))
    }

    fn sphere(
        &self,
        radius: f64,
        water: Water,
        spacing: Option<f64>,
    ) -> Result<CompiledSubstrate, Error> {
        check_positive(radius, "radius_m")?;
        water.check("intra_diffusivity_m2_s")?;
        let sigma_in = self.sigma(water.inside);
        check_step(sigma_in, radius, self.dt_s, "sphere")?;
        let Some(spacing) = spacing else {
            if water.permeability > 0.0 {
                return Err(Kind::Usage
                    .error("a closed sphere has no outside; permeability_m_s needs spacing_m"));
            }
            let relax = self.relax(water.inside, 0.0, water.inside)?;
            return Ok(CompiledSubstrate::ClosedSphere { radius, sigma: sigma_in, relax });
        };
        if !spacing.is_finite() || spacing <= 2.0 * radius {
            return Err(Kind::Usage.error("sphere spacing_m must exceed 2 * radius_m"));
        }
        let d_ex = water.d_ex();
        let relax = self.relax(water.inside, 0.0, d_ex)?;
        let dipole = SphereDipole::new(radius, Some(spacing), self.settings)?;
        let (p_in_ex, p_ex_in) =
            membrane_trans_probs(water.permeability, self.dt_s, water.inside, d_ex)?;
        Ok(CompiledSubstrate::PeriodicSpheres(PeriodicSpheresData {
            radius,
            spacing,
            sigma_in,
            sigma_ex: self.sigma(d_ex),
            p_in_ex,
            p_ex_in,
            relax,
            dipole,
        }))
    }

    fn cylinders(
        &self,
        cylinders: &[CylinderSpec],
        axis: [f64; 3],
        water: Water,
        box_size: Option<[f64; 2]>,
    ) -> Result<CompiledSubstrate, Error> {
        water.check("intra_diffusivity_m2_s")?;
        let (u, v, w) = orthonormal_basis(axis)?;
        let dipole = MyelinDipole::new(u, v, w, self.settings)?;
        let waves_local = project_waves(self.waves, u, v, w);
        check_cylinders(cylinders)?;
        let sigma_in = self.sigma(water.inside);
        let sigma_myelin = self.sigma(self.d_myelin);
        let myelin_density = self.settings.myelin_water_density;
        for c in cylinders {
            check_step(sigma_in, c.radius_m, self.dt_s, "cylinder")?;
            if myelin_density > 0.0 && c.outer_radius_m > c.radius_m {
                let half_width = 0.5 * (c.outer_radius_m - c.radius_m);
                check_step(sigma_myelin, half_width, self.dt_s, "myelin sheath")?;
            }
        }
        let Some(box_size) = box_size else {
            let c = single_cylinder(cylinders)?;
            if water.permeability > 0.0 {
                return Err(Kind::Usage
                    .error("a closed cylinder has no outside; permeability_m_s needs box_size_m"));
            }
            return Ok(CompiledSubstrate::ClosedCylinder(ClosedCylinderData {
                basis: [u, v, w],
                center: c.center,
                radius: c.radius_m,
                outer_radius: c.outer_radius_m.max(c.radius_m),
                waves_local,
                sigma: sigma_in,
                sigma_myelin,
                myelin_density,
                relax: self.relax(water.inside, self.d_myelin, water.inside)?,
                dipole,
            }));
        };
        let cyls = prepare_cylinders(cylinders, box_size)?;
        if water.permeability > 0.0 && cyls.iter().all(|c| c.has_sheath) {
            return Err(Kind::Usage.error(
                "permeability_m_s has no effect: every cylinder has a closed myelin sheath",
            ));
        }
        let d_ex = water.d_ex();
        let sigma_ex = self.sigma(d_ex);
        let relax = self.relax(water.inside, self.d_myelin, d_ex)?;
        let grid = CellGrid2D::build(&cyls, box_size, 6.0 * sigma_in.max(sigma_ex));
        let field = SheathField::build(&cyls, box_size, dipole, self.settings.lorentz_radius_m)?;
        if myelin_density == 0.0 && !has_free_water(&cyls, &grid, box_size) {
            return Err(Kind::Usage.error(
                "periodic cylinder myelin sheaths cover the entire unit cell (no water space)",
            ));
        }
        let (p_in_ex, p_ex_in) =
            membrane_trans_probs(water.permeability, self.dt_s, water.inside, d_ex)?;
        Ok(CompiledSubstrate::PeriodicCylinders(PeriodicCylindersData {
            basis: [u, v, w],
            cyls,
            grid,
            box_size,
            waves_local,
            sigma_in,
            sigma_myelin,
            sigma_ex,
            myelin_density,
            p_in_ex,
            p_ex_in,
            relax,
            dipole,
            field,
        }))
    }

    fn mesh(
        &self,
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        water: Water,
        spawn_bounds: Option<[[f64; 3]; 2]>,
        region: SpawnRegion,
        periodic_box: Option<[f64; 3]>,
    ) -> Result<CompiledSubstrate, Error> {
        water.check("diffusivity_m2_s")?;
        if let Some(pbox) = periodic_box
            && !pbox.iter().all(|&v| v.is_finite() && v > 0.0)
        {
            return Err(Kind::Usage.error("periodic_box_m entries must be finite and > 0"));
        }
        let bvh = MeshBvh::build(vertices, triangles)?;
        let spawn = spawn_bounds.unwrap_or(bvh.bounds);
        for k in 0..3 {
            if !spawn[0][k].is_finite() || !spawn[1][k].is_finite() || spawn[1][k] < spawn[0][k] {
                return Err(Kind::Usage.error("invalid spawn_bounds_m"));
            }
        }
        let closed = mesh_is_closed(vertices, triangles);
        if region != SpawnRegion::All && !closed {
            return Err(Kind::Usage.error(
                "spawn_region needs a closed mesh: every edge must join exactly two triangles",
            ));
        }
        if water.outside.is_some() && !closed {
            return Err(Kind::Usage.error(
                "extra_diffusivity_m2_s on a triangle mesh needs a closed manifold surface",
            ));
        }
        let d_ex = water.d_ex();
        let relax = self.relax(water.inside, 0.0, d_ex)?;
        let dipole = MeshDipoleField::build(vertices, triangles, self.settings)?;
        let (p_in_ex, p_ex_in) =
            membrane_trans_probs(water.permeability, self.dt_s, water.inside, d_ex)?;
        let data = MeshData {
            bvh,
            closed,
            region,
            spawn,
            periodic_origin: spawn[0],
            periodic_box,
            min_feature_m: shortest_edge(vertices, triangles),
            sigma_in: self.sigma(water.inside),
            sigma_ex: self.sigma(d_ex),
            p_in_ex,
            p_ex_in,
            relax,
            dipole,
        };
        // A share of at least 0.2% keeps 10,000 tries per walker enough.
        let mut probe = Rng::from_seed(0xA5A5_5A5A);
        if region != SpawnRegion::All
            && (0..MAX_SPAWN_TRIES).filter(|_| data.try_spawn(&mut probe).is_some()).count() < 20
        {
            return Err(Kind::Usage
                .error("spawn_bounds_m holds almost no water of the requested spawn_region"));
        }
        Ok(CompiledSubstrate::Mesh(data))
    }
}

/// Whether one of 256 random places lies outside every myelin sheath.
fn has_free_water(cyls: &[PreparedCylinder], grid: &CellGrid2D, box_size: [f64; 2]) -> bool {
    let mut rng = Rng::from_seed(0xA5A5_5A5A);
    (0..256).any(|_| {
        let x = rng.uniform_open() * box_size[0];
        let y = rng.uniform_open() * box_size[1];
        !matches!(classify_cylinder_grid(x, y, cyls, grid, box_size), CylRegion::Myelin(_))
    })
}

fn shortest_edge(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
    let mut shortest = f64::INFINITY;
    for &[a, b, c] in triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let dx = vertices[u][0] - vertices[v][0];
            let dy = vertices[u][1] - vertices[v][1];
            let dz = vertices[u][2] - vertices[v][2];
            let length = (dx * dx + dy * dy + dz * dz).sqrt();
            if length > 1e-15 {
                shortest = shortest.min(length);
            }
        }
    }
    shortest
}

pub(super) fn compile_substrate(
    sub: &Substrate,
    waves: &[[f64; 3]],
    dt_s: f64,
    settings: &McSettings,
) -> Result<CompiledSubstrate, Error> {
    let compiler = Compiler::new(waves, dt_s, settings)?;
    match sub {
        &Substrate::Free { diffusivity_m2_s: d } => {
            check_not_negative(d, "diffusivity_m2_s")?;
            let relax = compiler.relax(d, 0.0, d)?;
            Ok(CompiledSubstrate::Free { sigma: compiler.sigma(d), relax })
        }
        &Substrate::ParallelPlates { spacing_m, normal, diffusivity_m2_s, permeability_m_s } => {
            compiler.plates(spacing_m, normal, diffusivity_m2_s, permeability_m_s)
        }
        &Substrate::Sphere {
            radius_m,
            intra_diffusivity_m2_s: inside,
            extra_diffusivity_m2_s: outside,
            permeability_m_s: permeability,
            spacing_m,
        } => compiler.sphere(radius_m, Water { inside, outside, permeability }, spacing_m),
        &Substrate::Cylinders {
            ref cylinders,
            axis,
            intra_diffusivity_m2_s: inside,
            extra_diffusivity_m2_s: outside,
            permeability_m_s: permeability,
            box_size_m,
        } => {
            let water = Water { inside, outside, permeability };
            compiler.cylinders(cylinders, axis, water, box_size_m)
        }
        &Substrate::TriangleMesh {
            ref vertices,
            ref triangles,
            diffusivity_m2_s: inside,
            extra_diffusivity_m2_s: outside,
            permeability_m_s: permeability,
            spawn_bounds_m,
            spawn_region,
            periodic_box_m,
        } => {
            let water = Water { inside, outside, permeability };
            compiler.mesh(vertices, triangles, water, spawn_bounds_m, spawn_region, periodic_box_m)
        }
        Substrate::MultiCompartmentMesh {
            compartments,
            extra_diffusivity_m2_s,
            extra_t1_s,
            extra_t2_s,
            extra_m0,
            spawn_bounds_m,
            periodic_box_m,
        } => {
            let comps: Vec<CompositeComponent> =
                compartments.iter().cloned().map(CompositeComponent::Mesh).collect();
            let data = compile_multicomp(
                &comps,
                *extra_diffusivity_m2_s,
                *extra_t1_s,
                *extra_t2_s,
                *extra_m0,
                *spawn_bounds_m,
                *periodic_box_m,
                dt_s,
                settings,
            )?;
            Ok(CompiledSubstrate::MultiComp(data))
        }
        Substrate::Composite {
            components,
            extra_diffusivity_m2_s,
            extra_t1_s,
            extra_t2_s,
            extra_m0,
            spawn_bounds_m,
            periodic_box_m,
        } => {
            let data = compile_multicomp(
                components,
                *extra_diffusivity_m2_s,
                *extra_t1_s,
                *extra_t2_s,
                *extra_m0,
                *spawn_bounds_m,
                *periodic_box_m,
                dt_s,
                settings,
            )?;
            Ok(CompiledSubstrate::MultiComp(data))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CylRegion {
    Intra(usize),
    Myelin(usize),
    Extra,
}

impl CylRegion {
    #[inline(always)]
    pub(super) fn code(self) -> u8 {
        match self {
            CylRegion::Intra(_) => 0,
            CylRegion::Myelin(_) => 1,
            CylRegion::Extra => 2,
        }
    }
}

/// Periodic minimum-image vector `(wx - cx, wy - cy)` for coordinates already in `[0, box_size)`.
#[inline(always)]
pub(super) fn periodic_delta_wrapped(
    wx: f64,
    wy: f64,
    cx: f64,
    cy: f64,
    box_size: [f64; 2],
) -> (f64, f64) {
    let mut dx = wx - cx;
    let mut dy = wy - cy;
    let hx = 0.5 * box_size[0];
    let hy = 0.5 * box_size[1];
    if dx > hx {
        dx -= box_size[0];
    } else if dx < -hx {
        dx += box_size[0];
    }
    if dy > hy {
        dy -= box_size[1];
    } else if dy < -hy {
        dy += box_size[1];
    }
    (dx, dy)
}

#[inline]
pub(super) fn classify_cylinder_grid(
    x: f64,
    y: f64,
    cyls: &[PreparedCylinder],
    grid: &CellGrid2D,
    box_size: [f64; 2],
) -> CylRegion {
    let wx = x.rem_euclid(box_size[0]);
    let wy = y.rem_euclid(box_size[1]);
    let mut region = CylRegion::Extra;
    grid.for_each_nearby(wx, wy, |idx| {
        if region != CylRegion::Extra {
            return;
        }
        let c = cyls[idx];
        let (dx, dy) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, box_size);
        let d2 = dx * dx + dy * dy;
        if d2 <= c.r_in_sq {
            region = CylRegion::Intra(idx);
        } else if c.has_sheath && d2 <= c.r_wall_sq {
            region = CylRegion::Myelin(idx);
        }
    });
    region
}

/// Sample the exact local susceptibility off-resonance field `(delta_f_hz, region)` at arbitrary
/// 3D coordinates `[x, y, z]` in metres (`region`: `0 = intra`, `1 = myelin`, `2 = extra`).
pub fn sample_substrate_field_hz(
    substrate: &Substrate,
    settings: &McSettings,
    positions_m: &[[f64; 3]],
) -> Result<Vec<(f64, u8)>, Error> {
    if !settings.field_t.is_finite()
        || settings.field_t <= 0.0
        || !settings.myelin_chi_iso_ppm.is_finite()
        || !settings.myelin_chi_aniso_ppm.is_finite()
        || !settings.myelin_shift_ppm.is_finite()
        || !settings.sphere_chi_ppm.is_finite()
    {
        return Err(Kind::Usage.error("field_t and susceptibility parameters must be valid"));
    }
    for p in positions_m {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("field sample positions must be finite"));
        }
    }
    match substrate {
        Substrate::Cylinders { cylinders, axis, box_size_m, .. } => {
            let (u, v, w) = orthonormal_basis(*axis)?;
            let dipole = MyelinDipole::new(u, v, w, settings)?;
            if let Some(bs) = box_size_m {
                let prep = prepare_cylinders(cylinders, *bs)?;
                let grid = CellGrid2D::build(&prep, *bs, 0.0);
                let field = SheathField::build(&prep, *bs, dipole, settings.lorentz_radius_m)?;
                Ok(positions_m
                    .iter()
                    .map(|&p| {
                        let px = dot3(p, u);
                        let py = dot3(p, v);
                        let comp = classify_cylinder_grid(px, py, &prep, &grid, *bs);
                        let omega = if dipole.active {
                            myelin_dipole_omega(
                                [px.rem_euclid(bs[0]), py.rem_euclid(bs[1])],
                                comp,
                                &prep,
                                *bs,
                                dipole,
                                &field,
                            )
                        } else {
                            0.0
                        };
                        (omega / TAU, comp.code())
                    })
                    .collect())
            } else {
                let c = single_cylinder(cylinders)?;
                let r_in = c.radius_m;
                let r_out = c.outer_radius_m.max(r_in);
                let has_sheath = r_out > r_in;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let area_diff = (r_out_sq - r_in_sq).max(0.0);
                let ln_ratio = if has_sheath { (r_out / r_in).ln() } else { 0.0 };
                Ok(positions_m
                    .iter()
                    .map(|&p| {
                        let dx = dot3(p, u) - c.center[0];
                        let dy = dot3(p, v) - c.center[1];
                        let r2 = dx * dx + dy * dy;
                        if r2 < r_in_sq {
                            let omega = if dipole.active && has_sheath {
                                dipole.int_coeff_rad_s * ln_ratio
                            } else {
                                0.0
                            };
                            (omega / TAU, 0)
                        } else if has_sheath && r2 < r_out_sq {
                            let omega = if dipole.active {
                                dipole.sheath_self_omega(dx, dy, r_in_sq, r_out_sq)
                            } else {
                                0.0
                            };
                            (omega / TAU, 1)
                        } else {
                            let omega = if dipole.ext_active && has_sheath {
                                dipole.ext_dipole(dx, dy, r2, area_diff)
                            } else {
                                0.0
                            };
                            (omega / TAU, 2)
                        }
                    })
                    .collect())
            }
        }
        Substrate::Sphere { radius_m, spacing_m, .. } => {
            if !radius_m.is_finite() || *radius_m <= 0.0 {
                return Err(Kind::Usage.error("radius_m must be finite and > 0"));
            }
            if spacing_m.is_some_and(|sp| !sp.is_finite() || sp <= 2.0 * radius_m) {
                return Err(Kind::Usage.error("sphere spacing_m must exceed 2 * radius_m"));
            }
            let dipole = SphereDipole::new(*radius_m, *spacing_m, settings)?;
            let r_sq = radius_m * radius_m;
            Ok(positions_m
                .iter()
                .map(|&p| {
                    let rw = if let Some(sp) = spacing_m {
                        let half = 0.5 * sp;
                        [
                            (p[0] + half).rem_euclid(*sp) - half,
                            (p[1] + half).rem_euclid(*sp) - half,
                            (p[2] + half).rem_euclid(*sp) - half,
                        ]
                    } else {
                        p
                    };
                    let inside = dot3(rw, rw) < r_sq;
                    let omega = dipole.omega(rw, inside);
                    (omega / TAU, if inside { 0 } else { 2 })
                })
                .collect())
        }
        Substrate::TriangleMesh { vertices, triangles, spawn_bounds_m, periodic_box_m, .. } => {
            if triangles.is_empty() {
                return Err(Kind::Usage.error("triangle mesh must not be empty"));
            }
            if !vertices.iter().all(|v| v.iter().all(|c| c.is_finite())) {
                return Err(Kind::Usage.error("triangle mesh vertices must be finite"));
            }
            if triangles
                .iter()
                .any(|&[a, b, c]| a >= vertices.len() || b >= vertices.len() || c >= vertices.len())
            {
                return Err(Kind::Usage.error("triangle index out of vertex bounds"));
            }
            let dipole = MeshDipoleField::build(vertices, triangles, settings)?;
            if let Some(pbox) = *periodic_box_m {
                let origin = match spawn_bounds_m {
                    Some([lo, _]) => *lo,
                    None => {
                        let mut lo = [f64::INFINITY; 3];
                        for v in vertices {
                            for k in 0..3 {
                                lo[k] = lo[k].min(v[k]);
                            }
                        }
                        lo
                    }
                };
                Ok(positions_m
                    .iter()
                    .map(|&p| (dipole.omega_periodic(p, origin, pbox) / TAU, 0))
                    .collect())
            } else {
                Ok(positions_m.iter().map(|&p| (dipole.omega(p) / TAU, 0)).collect())
            }
        }
        Substrate::MultiCompartmentMesh { .. } | Substrate::Composite { .. } => {
            let CompiledSubstrate::MultiComp(d) =
                compile_substrate(substrate, &[], 1e-6, settings)?
            else {
                unreachable!("a composite compiles to its compartments")
            };
            Ok(positions_m.iter().map(|&p| d.sample_hz(p)).collect())
        }
        _ => Ok(positions_m.iter().map(|_| (0.0, 0)).collect()),
    }
}
