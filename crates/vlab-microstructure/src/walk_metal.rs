//! The phase route on the GPU: one function per kernel, each returning the sums of the CPU.

use rayon::prelude::*;
use vlab_metal::{
    McCylGpuParamsC, McFlowGpuParamsC, McGpuParamsC, McMeshGpuParamsC, mc_walk_cylinders_gpu,
    mc_walk_flow_gpu, mc_walk_gpu, mc_walk_mesh_gpu,
};
use vlab_primitives::error::{Error, Kind};

use super::{
    MAX_SPAWN_TRIES, SpawnRegion, Substrate,
    geometry::{self, CompiledSubstrate},
    metal_support, schedule,
    step::Walls,
    tally::{Precision, Tally, Walked},
    walk::Walk,
    walker::Rng,
};

/// Rounding that single precision may leave on a signal of one.
const SLACK: f64 = 1e-4;

pub(crate) fn run(walk: &Walk<'_>) -> Result<(Tally, Precision), Error> {
    metal_support::refuse_unsupported(
        walk.substrate,
        walk.settings,
        walk.vel.is_active(),
        metal_support::Route::Walk,
    )?;
    // The kernel for meshes does not say on which side a walker ended.
    let regions_known = !matches!(walk.compiled, CompiledSubstrate::Mesh(_));
    let tally = if walk.vel.is_active() {
        single_body_flow(walk)?
    } else {
        match &walk.compiled {
            CompiledSubstrate::PeriodicCylinders(d) => periodic_cylinders(walk, d)?,
            CompiledSubstrate::Mesh(d) => mesh(walk, d)?,
            _ => single_body(walk)?,
        }
    };
    Ok((tally, Precision { slack: SLACK, regions_known }))
}

fn single(g: &[f64; 3]) -> [f32; 4] {
    [g[0] as f32, g[1] as f32, g[2] as f32, 0.0]
}

/// Packings of cylinders with sheaths, and the local fields of those sheaths.
fn periodic_cylinders(
    walk: &Walk<'_>,
    d: &geometry::PeriodicCylindersData,
) -> Result<Tally, Error> {
    let settings = walk.settings;
    if walk.plan.refocus_steps.len() > 1 {
        return Err(Kind::Refused.error(
            "Metal periodic-cylinders MC supports single spin-echo refocus_b0 (not multi-refocus_times_s); leave out use_metal",
        ));
    }
    let g_local_f32: Vec<[f32; 4]> =
        d.waves_local.iter().map(|g| [g[0] as f32, g[1] as f32, g[2] as f32, 0.0]).collect();
    let cyls_f32: Vec<[f32; 4]> =
        d.cyls.iter().map(|c| [c.cx as f32, c.cy as f32, c.r_in as f32, c.r_wall as f32]).collect();
    let (images_f32, far_grid_f32, grid_nx, grid_ny, inv_near_sq, lorentz_r2) =
        d.field.export_gpu();
    let allow_myelin = d.myelin_density > 0.0;
    // Parallelize walker spawn across CPU cores (saves ~4-10 ms on 50k-200k walkers).
    let spawned: Vec<([f32; 4], [i32; 2])> = (0..settings.walkers)
        .into_par_iter()
        .map(|wid| {
            let mut rng = Rng::for_walker(settings.seed, wid);
            let mut found = (d.cyls[0].cx, d.cyls[0].cy, geometry::CylRegion::Intra(0));
            for _ in 0..MAX_SPAWN_TRIES {
                let x = rng.uniform_open() * d.box_size[0];
                let y = rng.uniform_open() * d.box_size[1];
                let c = geometry::classify_cylinder_grid(x, y, &d.cyls, &d.grid, d.box_size);
                if allow_myelin || !matches!(c, geometry::CylRegion::Myelin(_)) {
                    found = (x, y, c);
                    break;
                }
            }
            let (x, y, c) = found;
            let w0 =
                if matches!(c, geometry::CylRegion::Myelin(_)) { d.myelin_density } else { 1.0 };
            let (code, cidx) = match c {
                geometry::CylRegion::Intra(i) => (0i32, i as i32),
                geometry::CylRegion::Myelin(i) => (1i32, i as i32),
                geometry::CylRegion::Extra => (2i32, -1i32),
            };
            ([x as f32, y as f32, 0.0_f32, w0 as f32], [code, cidx])
        })
        .collect();
    let (init_pos, init_comp): (Vec<[f32; 4]>, Vec<[i32; 2]>) = spawned.into_iter().unzip();
    let refocus_step = walk.plan.refocus_steps.first().copied().unwrap_or(0) as u32;
    let params = McCylGpuParamsC {
        n_walkers: settings.walkers as u32,
        n_steps: d.waves_local.len() as u32,
        n_cyls: cyls_f32.len() as u32,
        n_images: images_f32.len() as u32,
        grid_nx: grid_nx as u32,
        grid_ny: grid_ny as u32,
        seed_lo: settings.seed as u32,
        seed_hi: (settings.seed >> 32) as u32,
        refocus_step,
        dipole_active: u32::from(d.dipole.active),
        ext_active: u32::from(d.dipole.ext_active),
        inv_near_sq,
        dt_s: walk.dt_s as f32,
        box_x: d.box_size[0] as f32,
        box_y: d.box_size[1] as f32,
        sigma_in: d.sigma_in as f32,
        sigma_myelin: d.sigma_myelin as f32,
        sigma_ex: d.sigma_ex as f32,
        p_in_ex: d.p_in_ex as f32,
        p_ex_in: d.p_ex_in as f32,
        step_in: d.relax.step_in as f32,
        step_myelin: d.relax.step_myelin as f32,
        step_ex: d.relax.step_ex as f32,
        surf_in: d.relax.surf_in as f32,
        surf_myelin: d.relax.surf_myelin as f32,
        surf_ex: d.relax.surf_ex as f32,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        int_coeff_rad_s: d.dipole.int_coeff_rad_s as f32,
        ext_coeff_rad_s: d.dipole.ext_coeff_rad_s as f32,
        sheath_const_rad_s: d.dipole.sheath_const_rad_s as f32,
        sheath_c1_rad_s: d.dipole.sheath_c1_rad_s as f32,
        sheath_c2_rad_s: d.dipole.sheath_c2_rad_s as f32,
        sheath_ln_rad_s: d.dipole.sheath_ln_rad_s as f32,
        b0_proj_u: d.dipole.b0_proj_uv[0] as f32,
        b0_proj_v: d.dipole.b0_proj_uv[1] as f32,
        lorentz_r2,
    };
    let (stats, aux, counts) = mc_walk_cylinders_gpu(
        &params,
        &g_local_f32,
        &cyls_f32,
        &images_f32,
        &far_grid_f32,
        &init_pos,
        &init_comp,
    )?;
    let mut tally = Tally::new(0);
    for (((st, ax), ct), start) in stats.iter().zip(&aux).zip(&counts).zip(&init_pos) {
        tally.add(&Walked {
            init_weight: f64::from(start[3]),
            signal: [f64::from(st[0]), f64::from(st[1])],
            signal_b0: [f64::from(ax[0]), f64::from(ax[1])],
            phi_gradient: f64::from(st[2]),
            msd: f64::from(st[3]),
            region: ax[3].round() as usize,
            omega_sum: f64::from(ax[2]),
            walls: Walls {
                crossings: ct[0].into(),
                reflections: ct[1].into(),
                bounce_cap_hits: ct[2].into(),
            },
        });
    }
    Ok(tally)
}

/// Sums of a kernel without local fields and with walkers of equal weight.
fn equal_walkers<'s>(walkers: impl Iterator<Item = (&'s [f32; 4], Walls)>) -> Tally {
    let mut tally = Tally::new(0);
    for (st, walls) in walkers {
        let signal = [f64::from(st[0]), f64::from(st[1])];
        tally.add(&Walked {
            init_weight: 1.0,
            signal,
            // Without gradients only the weight is left.
            signal_b0: [signal[0].hypot(signal[1]), 0.0],
            phi_gradient: f64::from(st[2]),
            msd: f64::from(st[3]),
            region: 0,
            omega_sum: 0.0,
            walls,
        });
    }
    tally
}

/// Triangle meshes with permeability, relaxivity, exchange with the membrane and a spawn region.
fn mesh(walk: &Walk<'_>, mesh: &geometry::MeshData) -> Result<Tally, Error> {
    let settings = walk.settings;
    let g_f32: Vec<[f32; 4]> = walk.waves.iter().map(single).collect();
    let (gpu_nodes, gpu_tris) = mesh.bvh.pack_gpu();
    let mut init_pos: Vec<[f32; 4]> = Vec::with_capacity(settings.walkers);
    let [lo, hi] = mesh.spawn;
    for wid in 0..settings.walkers {
        let mut rng = Rng::for_walker(settings.seed, wid);
        let mut p = [0.0; 3];
        let mut ok = false;
        for _ in 0..MAX_SPAWN_TRIES {
            let cand = [
                lo[0] + rng.uniform_open() * (hi[0] - lo[0]),
                lo[1] + rng.uniform_open() * (hi[1] - lo[1]),
                lo[2] + rng.uniform_open() * (hi[2] - lo[2]),
            ];
            let keep = match mesh.region {
                SpawnRegion::All => true,
                SpawnRegion::Intra => mesh.bvh.contains(cand),
                SpawnRegion::Extra => !mesh.bvh.contains(cand),
            };
            if keep {
                p = cand;
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(Kind::Refused
                .error("could not spawn walker inside requested triangle-mesh spawn_region"));
        }
        init_pos.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
    }
    let params = McMeshGpuParamsC {
        n_walkers: settings.walkers as u32,
        n_steps: walk.waves.len() as u32,
        seed_lo: settings.seed as u32,
        seed_hi: (settings.seed >> 32) as u32,
        dt_s: walk.dt_s as f32,
        sigma: mesh.sigma_in as f32,
        p_cross: mesh.p_in_ex as f32,
        step_keep: mesh.relax.step_in as f32,
        surf_keep: mesh.relax.surf_in as f32,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        n_nodes: gpu_nodes.len() as u32,
        n_tris: gpu_tris.len() as u32,
    };
    let (stats, counts) = mc_walk_mesh_gpu(&params, &g_f32, &gpu_nodes, &gpu_tris, &init_pos)?;
    Ok(equal_walkers(stats.iter().zip(&counts).map(|(st, ct)| {
        let walls = Walls {
            crossings: ct[0].into(),
            reflections: ct[1].into(),
            bounce_cap_hits: ct[2].into(),
        };
        (st, walls)
    })))
}

/// Free water, impermeable plates, and one closed sphere or cylinder.
fn single_body(walk: &Walk<'_>) -> Result<Tally, Error> {
    let settings = walk.settings;
    let Some((geom_kind, d_val, geom_param, axis, u_vec, v_vec, cyl_center)) =
        gpu_geometry_descriptor(walk.substrate)?
    else {
        return Err(Kind::Refused.error(
            "Metal Monte-Carlo handles free diffusion, impermeable plates, a single closed \
             sphere or cylinder, and triangle meshes; leave out use_metal for this substrate",
        ));
    };
    let g_f32: Vec<[f32; 4]> = walk.waves.iter().map(single).collect();
    let step_keep = settings.t2_intra_s.map_or(1.0, |t2| (-walk.dt_s / t2).exp());
    let surf_keep = geometry::surface_keep(settings, walk.dt_s, d_val);
    let params = McGpuParamsC {
        n_walkers: settings.walkers as u32,
        n_steps: walk.waves.len() as u32,
        geom_kind,
        seed_lo: settings.seed as u32,
        seed_hi: (settings.seed >> 32) as u32,
        dt_s: walk.dt_s as f32,
        sigma: (2.0 * d_val * walk.dt_s).sqrt() as f32,
        geom_param: geom_param as f32,
        step_keep: step_keep as f32,
        surf_keep: surf_keep as f32,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        _pad: 0.0,
        axis: [axis[0] as f32, axis[1] as f32, axis[2] as f32, 0.0],
        basis_u: [u_vec[0] as f32, u_vec[1] as f32, u_vec[2] as f32, cyl_center[0] as f32],
        basis_v: [v_vec[0] as f32, v_vec[1] as f32, v_vec[2] as f32, cyl_center[1] as f32],
    };
    let (stats, counts) = mc_walk_gpu(&params, &g_f32)?;
    Ok(equal_walkers(stats.iter().zip(&counts).map(|(st, ct)| {
        let walls =
            Walls { crossings: 0, reflections: ct[1].into(), bounce_cap_hits: ct[0].into() };
        (st, walls)
    })))
}

/// Free water, plates, sphere, or single cylinder with velocity-field flow advection on Metal GPU.
fn single_body_flow(walk: &Walk<'_>) -> Result<Tally, Error> {
    use super::flow::CompiledVelocity;
    let settings = walk.settings;
    let Some((geom_kind, d_val, geom_param, _axis, _u, _v, _center)) =
        gpu_geometry_descriptor(walk.substrate)?
    else {
        return Err(Kind::Refused.error(
            "Metal flow MC supports free diffusion, plates, sphere, or single cylinder; leave out use_metal",
        ));
    };
    let (flow_kind, flow_a, flow_dir) = match &walk.vel {
        CompiledVelocity::Uniform(v) => {
            (1u32, [v[0] as f32, v[1] as f32, v[2] as f32, 0.0], [0.0; 4])
        }
        CompiledVelocity::PoiseuilleTube { origin, axis_hat, inv_r2, v_max } => {
            if *origin != [0.0; 3] {
                return Err(Kind::Refused.error(
                    "Metal PoiseuilleTube flow requires origin_m = [0, 0, 0]; leave out use_metal",
                ));
            }
            let r_max = (1.0 / inv_r2.max(1e-30)).sqrt();
            (
                2u32,
                [*v_max as f32, r_max as f32, 0.0, 0.0],
                [axis_hat[0] as f32, axis_hat[1] as f32, axis_hat[2] as f32, 0.0],
            )
        }
        CompiledVelocity::Shear { origin, flow_hat, grad_hat, shear_rate } => {
            if *origin != [0.0; 3] || (*grad_hat != [0.0, 1.0, 0.0]) {
                return Err(Kind::Refused.error(
                    "Metal Shear flow requires origin_m = [0, 0, 0] and grad_dir = [0, 1, 0]; leave out use_metal",
                ));
            }
            (
                3u32,
                [*shear_rate as f32, 0.0, 0.0, 0.0],
                [flow_hat[0] as f32, flow_hat[1] as f32, flow_hat[2] as f32, 0.0],
            )
        }
        CompiledVelocity::Pulsatile { base, amp, omega, phase } => {
            let bn = (base[0] * base[0] + base[1] * base[1] + base[2] * base[2]).sqrt();
            let an = (amp[0] * amp[0] + amp[1] * amp[1] + amp[2] * amp[2]).sqrt();
            let dir = if bn > 1e-18 {
                [base[0] / bn, base[1] / bn, base[2] / bn]
            } else if an > 1e-18 {
                [amp[0] / an, amp[1] / an, amp[2] / an]
            } else {
                [1.0, 0.0, 0.0]
            };
            let v_mean = base[0] * dir[0] + base[1] * dir[1] + base[2] * dir[2];
            let v_amp = amp[0] * dir[0] + amp[1] * dir[1] + amp[2] * dir[2];
            let freq_hz = omega / std::f64::consts::TAU;
            (
                4u32,
                [v_mean as f32, v_amp as f32, freq_hz as f32, *phase as f32],
                [dir[0] as f32, dir[1] as f32, dir[2] as f32, 0.0],
            )
        }
        CompiledVelocity::None => (0u32, [0.0; 4], [0.0; 4]),
        CompiledVelocity::Grid3D { .. } => {
            return Err(Kind::Refused.error("Metal MC does not cover Grid3D velocity_field"));
        }
    };
    let g_f32: Vec<[f32; 4]> = walk.waves.iter().map(single).collect();
    let step_keep = settings.t2_intra_s.map_or(1.0, |t2| (-walk.dt_s / t2).exp());
    let surf_keep = geometry::surface_keep(settings, walk.dt_s, d_val);
    let params = McFlowGpuParamsC {
        n_walkers: settings.walkers as u32,
        n_steps: walk.waves.len() as u32,
        geom_kind,
        flow_kind,
        seed_lo: settings.seed as u32,
        seed_hi: (settings.seed >> 32) as u32,
        dt_s: walk.dt_s as f32,
        sigma: (2.0 * d_val * walk.dt_s).sqrt() as f32,
        geom_param: geom_param as f32,
        step_keep: step_keep as f32,
        surf_keep: surf_keep as f32,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        flow_a,
        flow_dir,
    };
    let stats = mc_walk_flow_gpu(&params, &g_f32)?;
    Ok(equal_walkers(stats.iter().map(|st| (st, Walls::default()))))
}

type GpuGeomDesc = (u32, f64, f64, [f64; 3], [f64; 3], [f64; 3], [f64; 2]);

fn gpu_geometry_descriptor(substrate: &Substrate) -> Result<Option<GpuGeomDesc>, Error> {
    match substrate {
        Substrate::Free { diffusivity_m2_s } => Ok(Some((
            0,
            *diffusivity_m2_s,
            0.0,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
        ))),
        Substrate::ParallelPlates { spacing_m, normal, diffusivity_m2_s, permeability_m_s }
            if *permeability_m_s == 0.0 =>
        {
            let (u, v, w) = schedule::orthonormal_basis(*normal)?;
            Ok(Some((1, *diffusivity_m2_s, *spacing_m, w, u, v, [0.0, 0.0])))
        }
        Substrate::Sphere {
            radius_m,
            intra_diffusivity_m2_s,
            permeability_m_s,
            spacing_m: None,
            ..
        } if *permeability_m_s == 0.0 => Ok(Some((
            2,
            *intra_diffusivity_m2_s,
            *radius_m,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
        ))),
        Substrate::Cylinders {
            cylinders,
            axis,
            intra_diffusivity_m2_s,
            permeability_m_s,
            box_size_m: None,
            ..
        } if cylinders.len() == 1 && *permeability_m_s == 0.0 => {
            let (u, v, w) = schedule::orthonormal_basis(*axis)?;
            Ok(Some((
                3,
                *intra_diffusivity_m2_s,
                cylinders[0].radius_m,
                w,
                u,
                v,
                cylinders[0].center,
            )))
        }
        _ => Ok(None),
    }
}
