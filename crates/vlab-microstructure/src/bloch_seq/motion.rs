//! Where the walkers start, and one diffusion step of one walker in any substrate.

use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{add3, dot3, scale3, sub3};

use crate::{
    MAX_SPAWN_TRIES, McSettings,
    flow::CompiledVelocity,
    geometry::{CompiledSubstrate, CylRegion, RelaxFactors, classify_cylinder_grid},
    myelin::myelin_dipole_omega,
    step::{
        AnnulusGeom, Walls, step_ball, step_disk, step_in_annulus, step_mesh,
        step_periodic_cylinders, step_periodic_spheres, step_plates, wrap3,
    },
    walker::{Rng, sample_uniform_ball, sample_uniform_disk, split_mix},
};

/// Place of walker `id` in the voxel, relative to its centre. Along each axis every walker has its
/// own slice of `1 / walkers`, at a random place in it and in a random order per axis, so that no
/// spoiler can fall in step with the places.
pub(super) fn voxel_place(voxel: [f64; 3], id: usize, settings: &McSettings) -> [f64; 3] {
    let n = settings.walkers as u64;
    let mut state = !settings.seed;
    let mut rng = Rng::for_walker(split_mix(&mut state), id);
    std::array::from_fn(|axis| {
        let slot = permute(id as u64, n, split_mix(&mut state));
        voxel[axis] * ((slot as f64 + rng.uniform_open()) / n as f64 - 0.5)
    })
}

/// Random permutation of `0..n` without a table: a bijection on the next power of two, repeated
/// until it lands below `n`.
fn permute(mut i: u64, n: u64, key: u64) -> u64 {
    let bits = u64::BITS - (n - 1).leading_zeros();
    if bits == 0 {
        return 0;
    }
    let mask = u64::MAX >> (u64::BITS - bits);
    loop {
        for round in 0..4 {
            i ^= (key >> (16 * round)) & mask;
            i = i.wrapping_mul(0xD6E8_FEB8_6659_FD93) & mask;
            i ^= i >> (bits / 2).max(1);
        }
        if i < n {
            return i;
        }
    }
}

/// Mutable state of one diffusing spin inside any compiled microstructural substrate.
pub(super) struct WalkerState {
    pub(super) pos: [f64; 3],
    pub(super) region: u8,
    pub(super) cyl_region: CylRegion,
    pub(super) inside: bool,
    /// Index of the compartment, where there are many.
    pub(super) comp_idx: usize,
    /// Local shift (rad/s) at the end of the last step, in a composite substrate.
    omega_end: f64,
    /// Whole periodic boxes travelled in a composite substrate, whose walkers wrap at the faces.
    travelled: [f64; 3],
    pub(super) init_weight: f64,
    pub(super) m: [f64; 3],
    /// Plate gap and position within it, for parallel plates.
    pub(super) plate: (i64, f64),
    pub(super) walls: Walls,
    pub(super) omega_sum: [f64; 3],
    pub(super) omega_cnt: [u64; 3],
}

pub(super) fn spawn_walker(sub: &CompiledSubstrate, rng: &mut Rng) -> Result<WalkerState, Error> {
    let mut comp_idx = 0;
    let mut omega_end = 0.0;
    let (pos, region, cyl_region, inside, init_weight) = match sub {
        CompiledSubstrate::Free { .. } => ([0.0; 3], 0, CylRegion::Extra, true, 1.0),
        CompiledSubstrate::ParallelPlates(d) => {
            ([0.0, 0.0, rng.uniform_open() * d.spacing], 0, CylRegion::Extra, true, 1.0)
        }
        CompiledSubstrate::ClosedSphere { radius, .. } => {
            let p = sample_uniform_ball(*radius, rng);
            (p, 0, CylRegion::Extra, true, 1.0)
        }
        CompiledSubstrate::PeriodicSpheres(d) => {
            let p = [
                (rng.uniform_open() - 0.5) * d.spacing,
                (rng.uniform_open() - 0.5) * d.spacing,
                (rng.uniform_open() - 0.5) * d.spacing,
            ];
            let ins = dot3(p, p) < d.radius * d.radius;
            (p, if ins { 0 } else { 2 }, CylRegion::Extra, ins, 1.0)
        }
        CompiledSubstrate::ClosedCylinder(d) => {
            // Uniform over the area: `init_weight` carries the myelin water density.
            let r_in_sq = d.radius * d.radius;
            let has_myelin = d.outer_radius > d.radius && d.myelin_density > 0.0;
            let spawn_r = if has_myelin { d.outer_radius } else { d.radius };
            let (u, v) = sample_uniform_disk(spawn_r, rng);
            if has_myelin && u * u + v * v > r_in_sq {
                ([u, v, 0.0], 1, CylRegion::Myelin(0), false, d.myelin_density)
            } else {
                ([u, v, 0.0], 0, CylRegion::Intra(0), true, 1.0)
            }
        }
        CompiledSubstrate::PeriodicCylinders(d) => {
            let mut found = None;
            for _ in 0..MAX_SPAWN_TRIES {
                let xu = rng.uniform_open() * d.box_size[0];
                let xv = rng.uniform_open() * d.box_size[1];
                let c = classify_cylinder_grid(xu, xv, &d.cyls, &d.grid, d.box_size);
                match c {
                    CylRegion::Myelin(_) if d.myelin_density <= 0.0 => continue,
                    CylRegion::Myelin(_) => {
                        found = Some(([xu, xv, 0.0], c, d.myelin_density));
                        break;
                    }
                    _ => {
                        found = Some(([xu, xv, 0.0], c, 1.0));
                        break;
                    }
                }
            }
            let Some((pos, comp, w)) = found else {
                return Err(Kind::Refused.error(
                    "could not spawn walker outside excluded myelin region after 10000 tries",
                ));
            };
            (pos, comp.code(), comp, matches!(comp, CylRegion::Intra(_)), w)
        }
        CompiledSubstrate::Mesh(d) => {
            let (p, inside) = d.spawn(rng)?;
            (p, if inside { 0 } else { 2 }, CylRegion::Extra, inside, 1.0)
        }
        CompiledSubstrate::MultiComp(d) => {
            let (p, ci, w) = d.spawn(rng)?;
            comp_idx = ci;
            omega_end = d.omega_rad_s(ci, p);
            let extra = d.extra_id();
            let inside = ci != extra;
            (p, if inside { 0 } else { 2 }, CylRegion::Extra, inside, w)
        }
    };
    Ok(WalkerState {
        pos,
        region,
        cyl_region,
        inside,
        comp_idx,
        omega_end,
        travelled: [0.0; 3],
        init_weight,
        m: [0.0, 0.0, 1.0],
        plate: (0, pos[2]),
        walls: Walls::default(),
        omega_sum: [0.0; 3],
        omega_cnt: [0; 3],
    })
}

/// Per-step geometry output for full 3D Bloch evolution.
pub(super) struct StepOut {
    pub(super) om_local: f64,
    pub(super) surf: f64,
    pub(super) e1: f64,
    pub(super) e2: f64,
    pub(super) h1: f64,
    pub(super) h2: f64,
    pub(super) mid: [f64; 3],
}

/// Advances walker position by one diffusion step with zero heap allocations.
#[inline]
pub(super) fn step_walker_geometry(
    sub: &CompiledSubstrate,
    st: &mut WalkerState,
    vel: &CompiledVelocity,
    t_s: f64,
    dt: f64,
    rng: &mut Rng,
) -> StepOut {
    let prev = st.pos;
    let mut unwrapped_mid = prev;
    let pick_relax = |r: RelaxFactors, code: u8| match code {
        0 => (r.t1_in, r.step_in, r.t1_half_in, r.step_half_in, r.surf_in),
        1 => (r.t1_myelin, r.step_myelin, r.t1_half_myelin, r.step_half_myelin, r.surf_myelin),
        _ => (r.t1_ex, r.step_ex, r.t1_half_ex, r.step_half_ex, r.surf_ex),
    };
    let drift_lab = |pos_lab: [f64; 3]| {
        if vel.is_active() { scale3(vel.eval(pos_lab, t_s), dt) } else { [0.0; 3] }
    };
    let to_lab = |basis: &[[f64; 3]; 3], p: [f64; 3]| {
        [
            basis[0][0] * p[0] + basis[1][0] * p[1] + basis[2][0] * p[2],
            basis[0][1] * p[0] + basis[1][1] * p[1] + basis[2][1] * p[2],
            basis[0][2] * p[0] + basis[1][2] * p[1] + basis[2][2] * p[2],
        ]
    };
    let to_local = |basis: &[[f64; 3]; 3], v: [f64; 3]| {
        [
            basis[0][0] * v[0] + basis[0][1] * v[1] + basis[0][2] * v[2],
            basis[1][0] * v[0] + basis[1][1] * v[1] + basis[1][2] * v[2],
            basis[2][0] * v[0] + basis[2][1] * v[1] + basis[2][2] * v[2],
        ]
    };
    let (om_local, surf, (e1, e2, h1, h2)) = match sub {
        CompiledSubstrate::Free { sigma, relax } => {
            let d = add3(scale3(rng.normal3(), *sigma), drift_lab(prev));
            st.pos = add3(prev, d);
            (0.0, 1.0, (relax.t1_in, relax.step_in, relax.t1_half_in, relax.step_half_in))
        }
        CompiledSubstrate::ParallelPlates(d) => {
            let dv = to_local(&d.basis, drift_lab(to_lab(&d.basis, prev)));
            let step = add3(scale3(rng.normal3(), d.sigma), dv);
            let (cell, x) = &mut st.plate;
            let surf = step_plates(d, x, cell, step[2], &mut st.walls, rng);
            st.pos = [prev[0] + step[0], prev[1] + step[1], *cell as f64 * d.spacing + *x];
            (0.0, surf, (d.relax.t1_in, d.relax.step_in, d.relax.t1_half_in, d.relax.step_half_in))
        }
        CompiledSubstrate::ClosedSphere { radius, sigma, relax } => {
            let step = add3(scale3(rng.normal3(), *sigma), drift_lab(prev));
            let surf = step_ball(&mut st.pos, step, *radius, relax.surf_in, &mut st.walls);
            (0.0, surf, (relax.t1_in, relax.step_in, relax.t1_half_in, relax.step_half_in))
        }
        CompiledSubstrate::PeriodicSpheres(d) => {
            let prev_inside = st.inside;
            let prev_region = st.region;
            let unit = rng.normal3();
            let dv = drift_lab(prev);
            let surf =
                step_periodic_spheres(d, &mut st.pos, &mut st.inside, unit, dv, &mut st.walls, rng);
            st.region = if st.inside { 0 } else { 2 };
            // Evaluate dipole field at the step midpoint (matching walker.rs and Mesh), or average
            // endpoint fields when the walker crossed a membrane during the step.
            let om = if prev_inside == st.inside {
                let mid = scale3(add3(prev, st.pos), 0.5);
                d.dipole.omega(wrap3(mid, d.spacing), st.inside)
            } else {
                0.5 * (d.dipole.omega(wrap3(prev, d.spacing), prev_inside)
                    + d.dipole.omega(wrap3(st.pos, d.spacing), st.inside))
            };
            let (e1, e2, h1, h2) = if prev_region == st.region {
                let (a, b, c, f, _) = pick_relax(d.relax, st.region);
                (a, b, c, f)
            } else {
                let (a0, b0, c0, f0, _) = pick_relax(d.relax, prev_region);
                let (a1, b1, c1, f1, _) = pick_relax(d.relax, st.region);
                ((a0 * a1).sqrt(), (b0 * b1).sqrt(), (c0 * c1).sqrt(), (f0 * f1).sqrt())
            };
            (om, surf, (e1, e2, h1, h2))
        }
        CompiledSubstrate::ClosedCylinder(d) => {
            let mut surf = 1.0;
            let r_in_sq = d.radius * d.radius;
            let r_out_sq = d.outer_radius * d.outer_radius;
            let pos_lab = to_lab(&d.basis, [prev[0] + d.center[0], prev[1] + d.center[1], prev[2]]);
            let dv = to_local(&d.basis, drift_lab(pos_lab));
            if st.region == 1 {
                if d.sigma_myelin > 0.0 || vel.is_active() {
                    let s = add3(scale3(rng.normal3(), d.sigma_myelin), dv);
                    let ann = AnnulusGeom {
                        r_in: d.radius,
                        r_in_sq,
                        r_out: d.outer_radius,
                        r_out_sq,
                        surf_factor: d.relax.surf_myelin,
                    };
                    let [x, y, z] = &mut st.pos;
                    let w = step_in_annulus(x, y, s[0], s[1], ann, &mut st.walls);
                    *z += s[2];
                    surf = w;
                }
            } else {
                let s = add3(scale3(rng.normal3(), d.sigma), dv);
                let [x, y, z] = &mut st.pos;
                surf = step_disk(x, y, [s[0], s[1]], d.radius, d.relax.surf_in, &mut st.walls);
                *z += s[2];
            }
            let om = if d.dipole.active && d.outer_radius > d.radius {
                if st.region == 1 {
                    let mid_x = 0.5 * (prev[0] + st.pos[0]);
                    let mid_y = 0.5 * (prev[1] + st.pos[1]);
                    let mid_r2 = mid_x * mid_x + mid_y * mid_y;
                    if mid_r2 >= r_in_sq && mid_r2 <= r_out_sq {
                        d.dipole.sheath_self_omega(mid_x, mid_y, r_in_sq, r_out_sq)
                    } else {
                        0.5 * (d.dipole.sheath_self_omega(prev[0], prev[1], r_in_sq, r_out_sq)
                            + d.dipole.sheath_self_omega(st.pos[0], st.pos[1], r_in_sq, r_out_sq))
                    }
                } else {
                    d.dipole.int_coeff_rad_s * (d.outer_radius / d.radius).ln()
                }
            } else {
                0.0
            };
            let (e1, e2, h1, h2, _) = pick_relax(d.relax, st.region);
            (om, surf, (e1, e2, h1, h2))
        }
        CompiledSubstrate::PeriodicCylinders(d) => {
            let prev_cyl = st.cyl_region;
            let prev_region = st.region;
            let mut surf = 1.0;
            let sig = match st.cyl_region {
                CylRegion::Intra(_) => d.sigma_in,
                CylRegion::Myelin(_) => d.sigma_myelin,
                CylRegion::Extra => d.sigma_ex,
            };
            if sig > 0.0 || vel.is_active() {
                let dv = to_local(&d.basis, drift_lab(to_lab(&d.basis, prev)));
                let s = add3(scale3(rng.normal3(), sig), dv);
                let [x, y, z] = &mut st.pos;
                let comp = &mut st.cyl_region;
                surf = step_periodic_cylinders(d, x, y, comp, [s[0], s[1]], &mut st.walls, rng);
                *z += s[2];
                st.region = st.cyl_region.code();
            }
            let om = if d.dipole.active {
                let eval_at = |p: [f64; 3], reg: CylRegion| {
                    let wx = p[0].rem_euclid(d.box_size[0]);
                    let wy = p[1].rem_euclid(d.box_size[1]);
                    myelin_dipole_omega([wx, wy], reg, &d.cyls, d.box_size, d.dipole, &d.field)
                };
                if prev_cyl == st.cyl_region {
                    let mid = scale3(add3(prev, st.pos), 0.5);
                    eval_at(mid, st.cyl_region)
                } else {
                    0.5 * (eval_at(prev, prev_cyl) + eval_at(st.pos, st.cyl_region))
                }
            } else {
                0.0
            };
            let (e1, e2, h1, h2) = if prev_region == st.region {
                let (a, b, c, f, _) = pick_relax(d.relax, st.region);
                (a, b, c, f)
            } else {
                let (a0, b0, c0, f0, _) = pick_relax(d.relax, prev_region);
                let (a1, b1, c1, f1, _) = pick_relax(d.relax, st.region);
                ((a0 * a1).sqrt(), (b0 * b1).sqrt(), (c0 * c1).sqrt(), (f0 * f1).sqrt())
            };
            (om, surf, (e1, e2, h1, h2))
        }
        CompiledSubstrate::Mesh(d) => {
            let prev_region = st.region;
            let sig = if st.inside { d.sigma_in } else { d.sigma_ex };
            let step = add3(scale3(rng.normal3(), sig), drift_lab(prev));
            let surf = step_mesh(d, &mut st.pos, &mut st.inside, step, &mut st.walls, rng);
            st.region = if st.inside { 0 } else { 2 };
            let mid = scale3(add3(prev, st.pos), 0.5);
            let om = if let Some(pbox) = d.periodic_box {
                d.dipole.omega_periodic(mid, d.periodic_origin, pbox)
            } else {
                d.dipole.omega(mid)
            };
            let (e1, e2, h1, h2) = if prev_region == st.region {
                let (a, b, c, f, _) = pick_relax(d.relax, st.region);
                (a, b, c, f)
            } else {
                let (a0, b0, c0, f0, _) = pick_relax(d.relax, prev_region);
                let (a1, b1, c1, f1, _) = pick_relax(d.relax, st.region);
                ((a0 * a1).sqrt(), (b0 * b1).sqrt(), (c0 * c1).sqrt(), (f0 * f1).sqrt())
            };
            (om, surf, (e1, e2, h1, h2))
        }
        CompiledSubstrate::MultiComp(d) => {
            let prev_comp = st.comp_idx;
            let sig = d.sigma(prev_comp);
            let step = add3(scale3(rng.normal3(), sig), drift_lab(add3(prev, st.travelled)));
            let (surf, moved) =
                d.step_walker(&mut st.pos, &mut st.comp_idx, step, &mut st.walls, rng);
            let cur_comp = st.comp_idx;
            let from = add3(prev, st.travelled);
            unwrapped_mid = add3(from, scale3(moved, 0.5));
            st.travelled = sub3(add3(from, moved), st.pos);
            st.inside = cur_comp != d.extra_id();
            st.region = if st.inside { 0 } else { 2 };
            let om_next = d.omega_rad_s(cur_comp, st.pos);
            let om = 0.5 * (st.omega_end + om_next);
            st.omega_end = om_next;
            let e1 = if cur_comp == prev_comp {
                d.e1_step(cur_comp)
            } else {
                (d.e1_step(prev_comp) * d.e1_step(cur_comp)).sqrt()
            };
            let e2 = if cur_comp == prev_comp {
                d.e2_step(cur_comp)
            } else {
                (d.e2_step(prev_comp) * d.e2_step(cur_comp)).sqrt()
            };
            (om, surf, (e1, e2, e1.sqrt(), e2.sqrt()))
        }
    };
    let mut mid = scale3(add3(prev, st.pos), 0.5);
    match sub {
        CompiledSubstrate::ClosedCylinder(d) => {
            mid[0] += d.center[0];
            mid[1] += d.center[1];
        }
        CompiledSubstrate::MultiComp(_) => mid = unwrapped_mid,
        _ => {}
    }
    StepOut { om_local, surf, e1, e2, h1, h2, mid }
}
