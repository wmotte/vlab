//! One diffusion step against the walls of each geometry, shared by the gradient-phase walk
//! (`walker.rs`) and the Bloch walk (`bloch_seq.rs`).
//!
//! Every step follows the straight path to the first wall it meets. There the walker crosses with
//! the membrane probability or is mirrored, and the rest of the step continues from the wall. What
//! remains after a crossing is scaled by `sigma_new / sigma_old`, the diffusion length on the other
//! side. Together with `P_a sigma_a = P_b sigma_b` (`geometry::membrane_trans_probs`) this keeps
//! equal concentrations equal.
//!
//! The surface acts on every encounter, crossing or reflection, with the factor of the side the
//! walker comes from. Its loss therefore does not depend on the permeability.

use vlab_primitives::linalg::{add3, dot3, scale3, sub3};

use super::geometry::{
    CylRegion, MeshData, ParallelPlatesData, PeriodicCylindersData, PeriodicSpheresData,
    periodic_delta_wrapped,
};
use super::walker::Rng;

const MAX_BOUNCES_PER_STEP: usize = 16;

/// Wall encounters of one walker.
#[derive(Clone, Copy, Default)]
pub(super) struct Walls {
    pub(super) crossings: u64,
    pub(super) reflections: u64,
    pub(super) bounce_cap_hits: u64,
}

impl Walls {
    pub(super) fn add(&mut self, o: &Self) {
        self.crossings += o.crossings;
        self.reflections += o.reflections;
        self.bounce_cap_hits += o.bounce_cap_hits;
    }
}

#[inline]
fn crosses(p: f64, rng: &mut Rng) -> bool {
    p > 0.0 && rng.uniform_open() < p
}

/// The neighbouring lattice image that a step `s` can reach from wrapped offset `r`.
#[inline]
fn image_ahead(r: f64, s: f64, period: f64, radius: f64) -> Option<f64> {
    (s != 0.0 && period - r * s.signum() - radius <= s.abs()).then(|| r - period.copysign(s))
}

/// Step along the plate normal. `x` is the position within plate gap `cell`.
#[inline]
pub(super) fn step_plates(
    d: &ParallelPlatesData,
    x: &mut f64,
    cell: &mut i64,
    mut rem: f64,
    walls: &mut Walls,
    rng: &mut Rng,
) -> f64 {
    let spacing = d.spacing;
    let mut surf = 1.0_f64;
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let cand = *x + rem;
        if cand < 0.0 {
            surf *= d.relax.surf_in;
            if crosses(d.p_trans, rng) {
                *cell -= 1;
                *x = spacing;
                rem = cand;
                walls.crossings += 1;
            } else {
                *x = 0.0;
                rem = -cand;
                walls.reflections += 1;
            }
        } else if cand > spacing {
            surf *= d.relax.surf_in;
            if crosses(d.p_trans, rng) {
                *cell += 1;
                *x = 0.0;
                rem = cand - spacing;
                walls.crossings += 1;
            } else {
                *x = spacing;
                rem = -(cand - spacing);
                walls.reflections += 1;
            }
        } else {
            *x = cand;
            completed = true;
            break;
        }
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    surf
}

/// Step inside a closed sphere of `radius` centred at the origin.
#[inline]
pub(super) fn step_ball(
    pos: &mut [f64; 3],
    mut step: [f64; 3],
    radius: f64,
    surf_factor: f64,
    walls: &mut Walls,
) -> f64 {
    let r_sq = radius * radius;
    let mut cur = *pos;
    let mut surf = 1.0_f64;
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let cand = add3(cur, step);
        if dot3(cand, cand) <= r_sq {
            cur = cand;
            completed = true;
            break;
        }
        let a = dot3(step, step);
        if a < 1e-36 {
            completed = true;
            break;
        }
        let b = dot3(cur, step);
        let c = dot3(cur, cur) - r_sq;
        let disc = (b * b - a * c).max(0.0).sqrt();
        let t = ((-b + disc) / a).clamp(0.0, 1.0);
        let hit = add3(cur, scale3(step, t));
        let hn = dot3(hit, hit).sqrt().max(1e-30);
        let normal = scale3(hit, 1.0 / hn);
        let rem = scale3(step, 1.0 - t);
        let dot_rn = dot3(rem, normal);
        step = sub3(rem, scale3(normal, 2.0 * dot_rn));
        cur = scale3(hit, (radius - 1e-12 * radius) / hn);
        walls.reflections += 1;
        surf *= surf_factor;
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    *pos = cur;
    surf
}

/// Step inside a closed circle of `radius` centred at the origin.
#[inline]
pub(super) fn step_disk(
    x: &mut f64,
    y: &mut f64,
    [mut su, mut sv]: [f64; 2],
    radius: f64,
    surf_factor: f64,
    walls: &mut Walls,
) -> f64 {
    let r_sq = radius * radius;
    let mut surf = 1.0_f64;
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let cu = *x + su;
        let cv = *y + sv;
        if cu * cu + cv * cv <= r_sq {
            *x = cu;
            *y = cv;
            completed = true;
            break;
        }
        let a = su * su + sv * sv;
        if a < 1e-36 {
            completed = true;
            break;
        }
        let b = *x * su + *y * sv;
        let c = *x * *x + *y * *y - r_sq;
        let disc = (b * b - a * c).max(0.0).sqrt();
        let t = ((-b + disc) / a).clamp(0.0, 1.0);
        let hu = *x + t * su;
        let hv = *y + t * sv;
        let hn = hu.hypot(hv).max(1e-30);
        let (nu, nv) = (hu / hn, hv / hn);
        let (ru, rv) = ((1.0 - t) * su, (1.0 - t) * sv);
        let drn = ru * nu + rv * nv;
        su = ru - 2.0 * drn * nu;
        sv = rv - 2.0 * drn * nv;
        *x = hu * ((radius - 1e-12 * radius) / hn);
        *y = hv * ((radius - 1e-12 * radius) / hn);
        walls.reflections += 1;
        surf *= surf_factor;
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    surf
}

/// Step through a cubic lattice of spheres; `unit` is a standard normal displacement and `drift`
/// is an optional deterministic advection vector `v(r, t) * dt`.
#[inline]
pub(super) fn step_periodic_spheres(
    d: &PeriodicSpheresData,
    pos: &mut [f64; 3],
    inside: &mut bool,
    unit: [f64; 3],
    drift: [f64; 3],
    walls: &mut Walls,
    rng: &mut Rng,
) -> f64 {
    let r_sq = d.radius * d.radius;
    let mut cur = *pos;
    let mut step = add3(scale3(unit, if *inside { d.sigma_in } else { d.sigma_ex }), drift);
    let mut surf = 1.0_f64;
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let a = dot3(step, step);
        if a < 1e-36 {
            completed = true;
            break;
        }
        let rw = wrap3(cur, d.spacing);
        let mut hit: Option<(f64, [f64; 3])> = None;
        if *inside {
            let end = add3(rw, step);
            if dot3(end, end) > r_sq {
                let b = dot3(rw, step);
                let c = dot3(rw, rw) - r_sq;
                let t = ((-b + (b * b - a * c).max(0.0).sqrt()) / a).clamp(0.0, 1.0);
                hit = Some((t, add3(rw, scale3(step, t))));
            }
        } else {
            let reach = d.radius + a.sqrt();
            let mut offsets = rw;
            let mut ahead = 0usize;
            for k in 0..3 {
                if let Some(v) = image_ahead(rw[k], step[k], d.spacing, d.radius) {
                    offsets[k] = v;
                    ahead |= 1 << k;
                }
            }
            for m in 0..8usize {
                if m & !ahead != 0 {
                    continue;
                }
                let q: [f64; 3] =
                    std::array::from_fn(|k| if (m >> k) & 1 == 1 { offsets[k] } else { rw[k] });
                if dot3(q, q) > reach * reach {
                    continue;
                }
                let b = dot3(q, step);
                if b >= 0.0 {
                    continue;
                }
                let disc = b * b - a * (dot3(q, q) - r_sq);
                if disc < 0.0 {
                    continue;
                }
                let t = ((-b - disc.sqrt()) / a).max(0.0);
                if t <= 1.0 && hit.is_none_or(|(u, _)| t < u) {
                    hit = Some((t, add3(q, scale3(step, t))));
                }
            }
        }
        let Some((t, h)) = hit else {
            cur = add3(cur, step);
            completed = true;
            break;
        };
        let n = scale3(h, 1.0 / dot3(h, h).sqrt().max(1e-30));
        let rem = scale3(step, 1.0 - t);
        surf *= if *inside { d.relax.surf_in } else { d.relax.surf_ex };
        // The side the walker continues on: towards the centre when `outward` is negative.
        let outward = if *inside { -1.0 } else { 1.0 };
        if crosses(if *inside { d.p_in_ex } else { d.p_ex_in }, rng) {
            cur = add3(cur, add3(scale3(step, t), scale3(n, -outward * 1e-12 * d.radius)));
            step = scale3(
                rem,
                if *inside { d.sigma_ex / d.sigma_in } else { d.sigma_in / d.sigma_ex },
            );
            *inside = !*inside;
            walls.crossings += 1;
        } else {
            cur = add3(cur, add3(scale3(step, t), scale3(n, outward * 1e-12 * d.radius)));
            step = sub3(rem, scale3(n, 2.0 * dot3(rem, n)));
            walls.reflections += 1;
        }
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    *pos = cur;
    surf
}

#[derive(Clone, Copy)]
pub(super) struct AnnulusGeom {
    pub(super) r_in: f64,
    pub(super) r_in_sq: f64,
    pub(super) r_out: f64,
    pub(super) r_out_sq: f64,
    pub(super) surf_factor: f64,
}

/// Bounce a 2D displacement `(su, sv)` inside an annulus `r_in <= r <= r_out` centered at `(0, 0)`.
/// Updates relative position `(rx, ry)`, records reflections/cap hits in `walls`, and returns
/// the surface weight factor.
#[inline]
pub(super) fn step_in_annulus(
    rx: &mut f64,
    ry: &mut f64,
    mut su: f64,
    mut sv: f64,
    g: AnnulusGeom,
    walls: &mut Walls,
) -> f64 {
    let mut w = 1.0_f64;
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let a = su * su + sv * sv;
        if a < 1e-36 {
            completed = true;
            break;
        }
        let b = *rx * su + *ry * sv;
        let r0_sq = *rx * *rx + *ry * *ry;

        let t_in = if b < 0.0 {
            let c_in = r0_sq - g.r_in_sq;
            let disc = b * b - a * c_in;
            if disc >= 0.0 {
                let t = (-b - disc.sqrt()) / a;
                ((0.0..=1.0).contains(&t)).then_some(t)
            } else {
                None
            }
        } else {
            None
        };

        let cu = *rx + su;
        let cv = *ry + sv;
        let t_out = if cu * cu + cv * cv > g.r_out_sq {
            let c_out = r0_sq - g.r_out_sq;
            let disc = (b * b - a * c_out).max(0.0).sqrt();
            Some(((-b + disc) / a).clamp(0.0, 1.0))
        } else {
            None
        };

        let eps = (1e-12 * g.r_in).min(0.25 * (g.r_out - g.r_in));
        match (t_in, t_out) {
            (None, None) => {
                *rx = cu;
                *ry = cv;
                completed = true;
                break;
            }
            (Some(ti), None) => {
                let hx = *rx + ti * su;
                let hy = *ry + ti * sv;
                let hn = hx.hypot(hy).max(1e-30);
                let (ux, uy) = (hx / hn, hy / hn);
                let (rem_u, rem_v) = ((1.0 - ti) * su, (1.0 - ti) * sv);
                let drn = rem_u * ux + rem_v * uy;
                *rx = ux * (g.r_in + eps);
                *ry = uy * (g.r_in + eps);
                su = rem_u - 2.0 * drn * ux;
                sv = rem_v - 2.0 * drn * uy;
                walls.reflections += 1;
                w *= g.surf_factor;
            }
            (Some(ti), Some(to)) if ti <= to => {
                let hx = *rx + ti * su;
                let hy = *ry + ti * sv;
                let hn = hx.hypot(hy).max(1e-30);
                let (ux, uy) = (hx / hn, hy / hn);
                let (rem_u, rem_v) = ((1.0 - ti) * su, (1.0 - ti) * sv);
                let drn = rem_u * ux + rem_v * uy;
                *rx = ux * (g.r_in + eps);
                *ry = uy * (g.r_in + eps);
                su = rem_u - 2.0 * drn * ux;
                sv = rem_v - 2.0 * drn * uy;
                walls.reflections += 1;
                w *= g.surf_factor;
            }
            (_, Some(to)) => {
                let hx = *rx + to * su;
                let hy = *ry + to * sv;
                let hn = hx.hypot(hy).max(1e-30);
                let (ux, uy) = (hx / hn, hy / hn);
                let (rem_u, rem_v) = ((1.0 - to) * su, (1.0 - to) * sv);
                let drn = rem_u * ux + rem_v * uy;
                *rx = ux * (g.r_out - eps);
                *ry = uy * (g.r_out - eps);
                su = rem_u - 2.0 * drn * ux;
                sv = rem_v - 2.0 * drn * uy;
                walls.reflections += 1;
                w *= g.surf_factor;
            }
        }
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    w
}

/// Transverse step `(su, sv)` through a periodic cylinder packing, starting in `comp`.
#[inline]
pub(super) fn step_periodic_cylinders(
    d: &PeriodicCylindersData,
    x: &mut f64,
    y: &mut f64,
    comp: &mut CylRegion,
    [mut su, mut sv]: [f64; 2],
    walls: &mut Walls,
    rng: &mut Rng,
) -> f64 {
    let mut surf = 1.0_f64;
    if let CylRegion::Myelin(idx) = *comp {
        let c = &d.cyls[idx];
        let (mut rx, mut ry) = periodic_delta_wrapped(
            x.rem_euclid(d.box_size[0]),
            y.rem_euclid(d.box_size[1]),
            c.cx,
            c.cy,
            d.box_size,
        );
        let (rx0, ry0) = (rx, ry);
        let ann = AnnulusGeom {
            r_in: c.r_in,
            r_in_sq: c.r_in_sq,
            r_out: c.r_wall,
            r_out_sq: c.r_wall_sq,
            surf_factor: d.relax.surf_myelin,
        };
        let w = step_in_annulus(&mut rx, &mut ry, su, sv, ann, walls);
        *x += rx - rx0;
        *y += ry - ry0;
        return w;
    }
    let mut completed = false;
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let a = su * su + sv * sv;
        if a < 1e-36 {
            completed = true;
            break;
        }
        let wx = x.rem_euclid(d.box_size[0]);
        let wy = y.rem_euclid(d.box_size[1]);
        if let CylRegion::Intra(idx) = *comp {
            let c = &d.cyls[idx];
            let (rx, ry) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, d.box_size);
            let nx = rx + su;
            let ny = ry + sv;
            if nx * nx + ny * ny <= c.r_in_sq {
                *x += su;
                *y += sv;
                completed = true;
                break;
            }
            let b = rx * su + ry * sv;
            let cc = rx * rx + ry * ry - c.r_in_sq;
            let disc = (b * b - a * cc).max(0.0).sqrt();
            let t = ((-b + disc) / a).clamp(0.0, 1.0);
            surf *= d.relax.surf_in;
            if !c.has_sheath && crosses(d.p_in_ex, rng) {
                let hx = rx + t * su;
                let hy = ry + t * sv;
                let hn = hx.hypot(hy).max(1e-30);
                let (ux, uy) = (hx / hn, hy / hn);
                let rest = (1.0 - t) * (d.sigma_ex / d.sigma_in);
                *x += t * su + 1e-12 * c.r_in * ux;
                *y += t * sv + 1e-12 * c.r_in * uy;
                su *= rest;
                sv *= rest;
                *comp = CylRegion::Extra;
                walls.crossings += 1;
            } else {
                let hx = rx + t * su;
                let hy = ry + t * sv;
                let hn = hx.hypot(hy).max(1e-30);
                let (ux, uy) = (hx / hn, hy / hn);
                let (rem_u, rem_v) = ((1.0 - t) * su, (1.0 - t) * sv);
                let drn = rem_u * ux + rem_v * uy;
                *x += t * su - 1e-12 * c.r_in * ux;
                *y += t * sv - 1e-12 * c.r_in * uy;
                su = rem_u - 2.0 * drn * ux;
                sv = rem_v - 2.0 * drn * uy;
                walls.reflections += 1;
            }
            continue;
        }
        let len = a.sqrt();
        let mut best_t = 2.0_f64;
        let mut best_hit: Option<(usize, f64, f64)> = None;
        // Rounding can leave the start or the end just inside a wall.
        let mut ends_inside = false;
        d.grid.for_each_nearby(wx, wy, |idx| {
            let c = &d.cyls[idx];
            let (rx, ry) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, d.box_size);
            let mut test = |rx: f64, ry: f64| {
                let r_sq = rx * rx + ry * ry;
                let reach = c.r_wall + len;
                if r_sq > reach * reach {
                    return;
                }
                let (ex, ey) = (rx + su, ry + sv);
                ends_inside |= ex * ex + ey * ey <= c.r_wall_sq;
                let b = rx * su + ry * sv;
                let cc = r_sq - c.r_wall_sq;
                let disc = b * b - a * cc;
                if b >= 0.0 || cc <= 0.0 || disc < 0.0 {
                    return;
                }
                let t = (-b - disc.sqrt()) / a;
                if t <= 1.0 && t < best_t {
                    best_t = t;
                    best_hit = Some((idx, rx + t * su, ry + t * sv));
                }
            };
            test(rx, ry);
            let ax = image_ahead(rx, su, d.box_size[0], c.r_wall);
            let ay = image_ahead(ry, sv, d.box_size[1], c.r_wall);
            if let Some(ax) = ax {
                test(ax, ry);
            }
            if let Some(ay) = ay {
                test(rx, ay);
                if let Some(ax) = ax {
                    test(ax, ay);
                }
            }
        });
        let Some((hit_idx, hx, hy)) = best_hit else {
            if ends_inside {
                walls.reflections += 1;
                surf *= d.relax.surf_ex;
            } else {
                *x += su;
                *y += sv;
            }
            completed = true;
            break;
        };
        let c = &d.cyls[hit_idx];
        surf *= d.relax.surf_ex;
        if !c.has_sheath && crosses(d.p_ex_in, rng) {
            let hn = hx.hypot(hy).max(1e-30);
            let (ux, uy) = (hx / hn, hy / hn);
            let rest = (1.0 - best_t) * (d.sigma_in / d.sigma_ex);
            *x += best_t * su - 1e-12 * c.r_wall * ux;
            *y += best_t * sv - 1e-12 * c.r_wall * uy;
            su *= rest;
            sv *= rest;
            *comp = CylRegion::Intra(hit_idx);
            walls.crossings += 1;
        } else {
            let hn = hx.hypot(hy).max(1e-30);
            let (ux, uy) = (hx / hn, hy / hn);
            let (rem_u, rem_v) = ((1.0 - best_t) * su, (1.0 - best_t) * sv);
            let drn = rem_u * ux + rem_v * uy;
            *x += best_t * su + 1e-12 * c.r_wall * ux;
            *y += best_t * sv + 1e-12 * c.r_wall * uy;
            su = rem_u - 2.0 * drn * ux;
            sv = rem_v - 2.0 * drn * uy;
            walls.reflections += 1;
        }
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    surf
}

/// Step through a triangle mesh with exact periodic unit-cell segment splitting and separated
/// intra/extra-compartment diffusivity rescaling across permeable walls.
#[inline]
pub(super) fn step_mesh(
    d: &MeshData,
    pos: &mut [f64; 3],
    inside: &mut bool,
    mut step: [f64; 3],
    walls: &mut Walls,
    rng: &mut Rng,
) -> f64 {
    let mut cur = *pos;
    let mut surf = 1.0_f64;
    let mut completed = false;
    let wrap_to_cell = |p: [f64; 3], pbox: [f64; 3]| -> [f64; 3] {
        [
            d.periodic_origin[0] + (p[0] - d.periodic_origin[0]).rem_euclid(pbox[0]),
            d.periodic_origin[1] + (p[1] - d.periodic_origin[1]).rem_euclid(pbox[1]),
            d.periodic_origin[2] + (p[2] - d.periodic_origin[2]).rem_euclid(pbox[2]),
        ]
    };
    for _ in 0..MAX_BOUNCES_PER_STEP {
        let len2 = dot3(step, step);
        if len2 < 1e-36 {
            completed = true;
            break;
        }
        let (q_orig, t_max, exit_nudge) = match d.periodic_box {
            Some(pbox) => {
                let q = wrap_to_cell(cur, pbox);
                // Compute exact ray exit fraction `t_exit in (0, 1]` from `[origin, origin + pbox)`.
                let mut t_exit = 1.0_f64;
                let mut exit_axis: Option<usize> = None;
                for k in 0..3 {
                    let lo = d.periodic_origin[k];
                    let hi = lo + pbox[k];
                    if step[k] > 1e-18 {
                        let t = (hi - q[k]) / step[k];
                        if t < t_exit {
                            t_exit = t;
                            exit_axis = Some(k);
                        }
                    } else if step[k] < -1e-18 {
                        let t = (lo - q[k]) / step[k];
                        if t < t_exit {
                            t_exit = t;
                            exit_axis = Some(k);
                        }
                    }
                }
                let nudge = exit_axis.map(|k| {
                    let eps_t = (1e-11 * pbox[k] / step[k].abs()).max(1e-12);
                    (t_exit.max(0.0) + eps_t).min(1.0)
                });
                (q, t_exit.max(0.0), nudge)
            }
            None => (cur, 1.0, None),
        };
        let Some((t, normal)) = d.bvh.intersect_segment(q_orig, step, 1e-12, t_max) else {
            if let Some(nudge) = exit_nudge {
                // Split segment cleanly at periodic cell face and continue wrapped into next cell.
                cur = add3(cur, scale3(step, nudge));
                step = scale3(step, (1.0 - nudge).max(0.0));
                if nudge >= 1.0 - 1e-15 {
                    completed = true;
                    break;
                }
                continue;
            }
            cur = add3(cur, step);
            completed = true;
            break;
        };
        let len = len2.sqrt();
        let hit = add3(cur, scale3(step, t));
        let rem = scale3(step, 1.0 - t);
        let side = if dot3(step, normal) >= 0.0 { 1.0 } else { -1.0 };
        surf *= if *inside { d.relax.surf_in } else { d.relax.surf_ex };
        let p_cross = if *inside { d.p_in_ex } else { d.p_ex_in };
        if crosses(p_cross, rng) {
            cur = add3(hit, scale3(normal, side * 1e-9 * len));
            step = if d.sigma_in != d.sigma_ex && d.sigma_in > 0.0 && d.sigma_ex > 0.0 {
                scale3(rem, if *inside { d.sigma_ex / d.sigma_in } else { d.sigma_in / d.sigma_ex })
            } else {
                rem
            };
            *inside = !*inside;
            walls.crossings += 1;
        } else {
            let dn = dot3(rem, normal);
            cur = add3(hit, scale3(normal, -side * 1e-9 * len));
            step = sub3(rem, scale3(normal, 2.0 * dn));
            walls.reflections += 1;
        }
    }
    if !completed {
        walls.bounce_cap_hits += 1;
    }
    *pos = cur;
    surf
}

#[inline]
pub(super) fn wrap3(p: [f64; 3], spacing: f64) -> [f64; 3] {
    let half = 0.5 * spacing;
    [
        (p[0] + half).rem_euclid(spacing) - half,
        (p[1] + half).rem_euclid(spacing) - half,
        (p[2] + half).rem_euclid(spacing) - half,
    ]
}
