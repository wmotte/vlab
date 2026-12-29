//! The Bloch walkers on the GPU.

use vlab_metal::{
    GpuAdcPointC, GpuBvhNodeC, GpuSeqStepC, GpuTriC, McBlochGpuParamsC, mc_bloch_seq_gpu,
};
use vlab_primitives::error::{Error, Kind};

use super::{
    Precision, ReadAcc, Run, Totals,
    motion::{spawn_walker, voxel_place},
};
use crate::{
    geometry::CompiledSubstrate,
    metal_support::{Route, refuse_unsupported},
    step::Walls,
    walker::Rng,
};

/// The substrate in the terms of the kernel.
struct GpuGeom {
    kind: u32,
    sigma: f64,
    param: f64,
    p_cross: f64,
    cyl_c: [f64; 2],
    nodes: Vec<GpuBvhNodeC>,
    tris: Vec<GpuTriC>,
}

fn geometry(compiled: &CompiledSubstrate) -> Result<GpuGeom, Error> {
    Ok(match compiled {
        CompiledSubstrate::Free { sigma, .. } => GpuGeom {
            kind: 0,
            sigma: *sigma,
            param: 0.0,
            p_cross: 0.0,
            cyl_c: [0.0; 2],
            nodes: Vec::new(),
            tris: Vec::new(),
        },
        CompiledSubstrate::ParallelPlates(d) if d.p_trans == 0.0 => GpuGeom {
            kind: 1,
            sigma: d.sigma,
            param: d.spacing,
            p_cross: 0.0,
            cyl_c: [0.0; 2],
            nodes: Vec::new(),
            tris: Vec::new(),
        },
        CompiledSubstrate::ClosedSphere { radius, sigma, .. } => GpuGeom {
            kind: 2,
            sigma: *sigma,
            param: *radius,
            p_cross: 0.0,
            cyl_c: [0.0; 2],
            nodes: Vec::new(),
            tris: Vec::new(),
        },
        CompiledSubstrate::ClosedCylinder(d) => GpuGeom {
            kind: 3,
            sigma: d.sigma,
            param: d.radius,
            p_cross: 0.0,
            cyl_c: d.center,
            nodes: Vec::new(),
            tris: Vec::new(),
        },
        CompiledSubstrate::Mesh(m) => {
            let (nodes, tris) = m.bvh.pack_gpu();
            GpuGeom {
                kind: 4,
                sigma: m.sigma_in,
                param: 0.0,
                p_cross: m.p_in_ex,
                cyl_c: [0.0; 2],
                nodes,
                tris,
            }
        }
        _ => {
            return Err(Kind::Refused.error(
                "Metal Bloch-MC supports free diffusion, impermeable plates, closed sphere/cylinder, and triangle meshes; omit --metal",
            ));
        }
    })
}

pub(super) fn run(run: &Run<'_>) -> Result<(Totals, Precision), Error> {
    let settings = run.settings;
    if !vlab_metal::is_available() {
        return Err(Kind::Refused
            .error("build vlab with `--features metal` on macOS for Metal GPU Bloch-MC"));
    }
    refuse_unsupported(run.substrate, settings, run.vel.is_active(), Route::Bloch)?;
    let geom = geometry(&run.compiled)?;
    let dt = run.seq.dt_s;
    let local_waves = run.local_waves();
    let (geom_kind, sigma, geom_param, p_cross, cyl_c, gpu_nodes, gpu_tris) =
        (geom.kind, geom.sigma, geom.param, geom.p_cross, geom.cyl_c, geom.nodes, geom.tris);
    let (axis, basis_u, basis_v) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let mut init_pos = Vec::with_capacity(settings.walkers);
    let mut voxel_pos = Vec::with_capacity(settings.walkers);
    for wi in 0..settings.walkers {
        let mut rng = Rng::for_walker(settings.seed, wi);
        let st = spawn_walker(&run.compiled, &mut rng)?;
        let place = run.voxel.map_or([0.0; 3], |v| voxel_place(v, wi, settings));
        init_pos.push([st.pos[0] as f32, st.pos[1] as f32, st.pos[2] as f32, 0.0]);
        voxel_pos.push([place[0] as f32, place[1] as f32, place[2] as f32, st.init_weight as f32]);
    }
    let gpu_steps: Vec<GpuSeqStepC> = run
        .seq
        .steps
        .iter()
        .enumerate()
        .map(|(si, step)| {
            let g = local_waves[si];
            let rf = match step.rf {
                Some(([bx, by], [rs, re])) => [bx as f32, by as f32, rs as f32, re as f32],
                None => [0.0; 4],
            };
            GpuSeqStepC {
                g_eddy: [
                    g[0] as f32,
                    g[1] as f32,
                    g[2] as f32,
                    (run.b0_rad_s + step.b0_eddy_rad_s) as f32,
                ],
                rf,
            }
        })
        .collect();
    let gpu_adcs: Vec<GpuAdcPointC> = run
        .seq
        .adcs
        .iter()
        .map(|ap| GpuAdcPointC {
            meta: [ap.step as u32, ap.readout as u32, 0, 0],
            p0: [
                ap.early_s as f32,
                (run.seq.ref_phase - ap.phase) as f32,
                ap.k[0] as f32,
                ap.k[1] as f32,
            ],
            p1: [ap.k[2] as f32, 0.0, 0.0, 0.0],
        })
        .collect();
    let e1 = settings.t1_intra_s.map_or(1.0, |t1| (-dt / t1).exp());
    let e2 = settings.t2_intra_s.map_or(1.0, |t2| (-dt / t2).exp());
    let surf_keep = match &run.compiled {
        CompiledSubstrate::Free { .. } => 1.0,
        CompiledSubstrate::ParallelPlates(d) => d.relax.surf_in,
        CompiledSubstrate::ClosedSphere { relax, .. } => relax.surf_in,
        CompiledSubstrate::ClosedCylinder(d) => d.relax.surf_in,
        CompiledSubstrate::Mesh(d) => d.relax.surf_in,
        _ => 1.0,
    };
    let params = McBlochGpuParamsC {
        n_walkers: settings.walkers as u32,
        n_steps: gpu_steps.len() as u32,
        n_cycles: run.cycles as u32,
        n_adcs: gpu_adcs.len() as u32,
        n_readouts: run.seq.readout_times.len() as u32,
        geom_kind,
        seed_lo: settings.seed as u32,
        seed_hi: (settings.seed >> 32) as u32,
        n_nodes: gpu_nodes.len() as u32,
        n_tris: gpu_tris.len() as u32,
        n_groups: settings.walkers.div_ceil(128) as u32,
        _pad0: 0,
        dt_s: dt as f32,
        sigma: sigma as f32,
        geom_param: geom_param as f32,
        p_cross: p_cross as f32,
        e1: e1 as f32,
        e2: e2 as f32,
        surf_keep: surf_keep as f32,
        mt_sat: settings.mt_saturation as f32,
        gamma_rad_s_t: run.gamma_rad as f32,
        surf_mt_frac: run.surf_mt_frac as f32,
        _pad2: 0.0,
        _pad3: 0.0,
        axis: [axis[0] as f32, axis[1] as f32, axis[2] as f32, 0.0],
        basis_u: [basis_u[0] as f32, basis_u[1] as f32, basis_u[2] as f32, cyl_c[0] as f32],
        basis_v: [basis_v[0] as f32, basis_v[1] as f32, basis_v[2] as f32, cyl_c[1] as f32],
    };
    let (accum, counts) = mc_bloch_seq_gpu(
        &params, &gpu_steps, &gpu_adcs, &init_pos, &voxel_pos, &gpu_nodes, &gpu_tris,
    )?;
    let n = settings.walkers as f64;
    let totals = Totals {
        // The kernel adds up the signal, Mz and the squared magnitude of walkers of equal weight.
        acc: accum
            .iter()
            .map(|a| ReadAcc {
                re: a[0],
                im: a[1],
                mz: a[2],
                re2: a[3],
                wre: a[0],
                wim: a[1],
                ..ReadAcc::default()
            })
            .collect(),
        w: n,
        w2: n,
        comp_w: [n, 0.0, 0.0],
        walls: Walls { crossings: counts[0], reflections: counts[1], bounce_cap_hits: counts[2] },
        ..Totals::default()
    };
    // Single precision adds up more rounding than the CPU, and does not split by compartment.
    Ok((totals, Precision { slack: 1e-3, regions_known: false }))
}
