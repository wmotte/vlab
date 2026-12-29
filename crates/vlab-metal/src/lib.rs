//! Optional Apple Silicon Metal GPU solvers (`--features metal` on macOS):
//! - **Image simulation (`image_sim_gpu`)**: full 2D/3D 1-pool Bloch multi-coil k-space forward
//!   simulation with lockstep workgroup reduction (zero atomic contention),
//! - **Monte-Carlo diffusion (`mc_walk_gpu`)**: massively parallel 3D random walkers (free,
//!   parallel plates, closed spheres, closed cylinders, surface relaxivity & membrane MT),
//! - **Autodiff Bloch VJP (`autodiff_bloch_vjp_gpu`)**: parallel 1-pool Bloch GRAPE forward +
//!   reverse-mode VJP over large `(B1+, B0)` spin ensembles.

#[cfg(all(target_os = "macos", feature = "metal"))]
use std::ffi::{CStr, c_char};

use vlab_primitives::{
    error::{Error, Kind},
    mt,
};

/// Whether this binary was compiled with Apple Silicon Metal GPU support.
pub const fn is_available() -> bool {
    cfg!(all(target_os = "macos", feature = "metal"))
}

/// One spin point for `autodiff_bloch_vjp_gpu`: `(b1_scale, b0_hz, weight, target_mx, target_my, target_mz)`.
#[derive(Clone, Copy, Debug)]
pub struct GpuBlochPoint {
    pub b1_scale: f64,
    pub b0_hz: f64,
    pub weight: f64,
    pub target_m: [f64; 3],
}

/// Packed spin record matching `GpuSpin` in `solvers.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSpinC {
    pub pos_weight: [f32; 4],
    pub b0_b1_t1_t2: [f32; 4],
    pub voxel_idx: u32,
    pub _pad: [u32; 3],
}

/// Packed event tape entry matching `GpuEvent` in `solvers.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuEventC {
    pub kind: u32,
    pub u0: u32,
    pub u1: u32,
    pub u2: u32,
    pub a: [f32; 4],
    pub b: [f32; 4],
}

#[repr(C)]
pub struct ImageGpuParamsC {
    pub n_spins: u32,
    pub n_events: u32,
    pub n_samples: u32,
    pub n_coils: u32,
    pub rounds: u32,
    pub n_groups: u32,
    pub gamma_rad_s_t: f32,
}

#[repr(C)]
pub struct McGpuParamsC {
    pub n_walkers: u32,
    pub n_steps: u32,
    pub geom_kind: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub dt_s: f32,
    pub sigma: f32,
    pub geom_param: f32,
    pub step_keep: f32,
    pub surf_keep: f32,
    pub gamma_rad_s_t: f32,
    pub _pad: f32,
    pub axis: [f32; 4],
    pub basis_u: [f32; 4],
    pub basis_v: [f32; 4],
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[repr(C)]
struct AdBlochParamsC {
    n_points: u32,
    n_steps: u32,
    dt_s: f32,
    e1: f32,
    e2: f32,
    gamma_rad_s_t: f32,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe extern "C" {
    fn vlab_image_sim_gpu(
        shader: *const u8,
        length: usize,
        params: *const ImageGpuParamsC,
        spins: *const GpuSpinC,
        spins_bytes: usize,
        events: *const GpuEventC,
        events_bytes: usize,
        rf_b1: *const [f32; 2],
        rf_b1_bytes: usize,
        rf_grad_eddy: *const [f32; 4],
        rf_grad_bytes: usize,
        coil_maps: *const [f32; 2],
        coil_bytes: usize,
        n_voxels: u32,
        max_groups_per_batch: u32,
        kspace_out: *mut f64,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_mc_walk_gpu(
        shader: *const u8,
        length: usize,
        params: *const McGpuParamsC,
        grad_wave: *const [f32; 4],
        out_stats: *mut [f32; 4],
        out_counts: *mut [u32; 2],
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_autodiff_bloch_vjp_gpu(
        shader: *const u8,
        length: usize,
        params: *const AdBlochParamsC,
        rf_b1: *const [f32; 2],
        points: *const [f32; 8],
        loss_out: *mut f32,
        grad_out: *mut [f32; 2],
        message: *mut c_char,
        size: usize,
    ) -> i32;
}

#[cfg(all(target_os = "macos", feature = "metal"))]
const SOLVER_SHADER: &[u8] = include_bytes!("solvers.metal");

/// Dispatch 1-pool 2D/3D MRI image forward simulation on Apple Metal GPU.
/// Uploads static sequence and coil buffers once and tiles spins into batches so the GPU
/// reduction buffer never exceeds 64 MiB.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn image_sim_gpu(
    params: &ImageGpuParamsC,
    spins: &[GpuSpinC],
    events: &[GpuEventC],
    rf_b1: &[[f32; 2]],
    rf_grad_eddy: &[[f32; 4]],
    coil_maps: &[[f32; 2]],
    n_voxels: u32,
) -> Result<Vec<[f64; 2]>, Error> {
    const MAX_GPU_OUT_BYTES: usize = 64 << 20;
    let buf_len = (params.n_samples as usize)
        .checked_mul(params.n_coils as usize)
        .ok_or_else(|| Kind::Usage.error("Metal image buffer size overflow"))?;
    let bytes_per_group = buf_len.saturating_mul(std::mem::size_of::<[f32; 2]>()).max(1);
    let max_groups = (MAX_GPU_OUT_BYTES / bytes_per_group).clamp(1, u32::MAX as usize) as u32;
    let mut flat = vec![[0.0_f64; 2]; buf_len];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_image_sim_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            spins.as_ptr(),
            std::mem::size_of_val(spins),
            events.as_ptr(),
            std::mem::size_of_val(events),
            rf_b1.as_ptr(),
            std::mem::size_of_val(rf_b1),
            rf_grad_eddy.as_ptr(),
            std::mem::size_of_val(rf_grad_eddy),
            coil_maps.as_ptr(),
            std::mem::size_of_val(coil_maps),
            n_voxels,
            max_groups,
            flat.as_mut_ptr().cast::<f64>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal image: {reason}")));
    }
    Ok(flat)
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn image_sim_gpu(
    _params: &ImageGpuParamsC,
    _spins: &[GpuSpinC],
    _events: &[GpuEventC],
    _rf_b1: &[[f32; 2]],
    _rf_grad_eddy: &[[f32; 4]],
    _coil_maps: &[[f32; 2]],
    _n_voxels: u32,
) -> Result<Vec<[f64; 2]>, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU image simulation"))
}

pub type McGpuOutput = (Vec<[f32; 4]>, Vec<[u32; 2]>);

/// Dispatch 3D Monte-Carlo random-walk diffusion on Apple Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn mc_walk_gpu(params: &McGpuParamsC, grad_wave: &[[f32; 4]]) -> Result<McGpuOutput, Error> {
    let nw = params.n_walkers as usize;
    let mut stats = vec![[0.0_f32; 4]; nw];
    let mut counts = vec![[0_u32; 2]; nw];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_mc_walk_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            grad_wave.as_ptr(),
            stats.as_mut_ptr(),
            counts.as_mut_ptr(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal MC: {reason}")));
    }
    Ok((stats, counts))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn mc_walk_gpu(_params: &McGpuParamsC, _grad_wave: &[[f32; 4]]) -> Result<McGpuOutput, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU Monte-Carlo"))
}

/// Massively parallel 1-pool Bloch GRAPE forward + reverse-mode VJP over `points` on Apple Metal GPU.
/// Batches points so GPU state/gradient buffers never exceed 64 MiB.
/// Returns `(total_loss, d(loss)/d(rf_b1))` where `rf_b1` is in tesla `(bx, by)`.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn autodiff_bloch_vjp_gpu(
    rf_b1: &[(f64, f64)],
    dt_s: f64,
    t1_s: f64,
    t2_s: f64,
    points: &[GpuBlochPoint],
) -> Result<(f64, Vec<(f64, f64)>), Error> {
    if rf_b1.is_empty()
        || points.is_empty()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !t1_s.is_finite()
        || t1_s <= 0.0
        || !t2_s.is_finite()
        || t2_s <= 0.0
        || !rf_b1.iter().all(|&(x, y)| x.is_finite() && y.is_finite())
        || points.iter().any(|p| !p.weight.is_finite() || p.weight < 0.0)
    {
        return Err(Kind::Usage.error("invalid inputs to autodiff_bloch_vjp_gpu"));
    }
    let dt_f32 = dt_s as f32;
    if !dt_f32.is_finite() || dt_f32 <= 0.0 {
        return Err(Kind::Usage.error("dt_s is outside representable positive f32 range"));
    }
    const MAX_GPU_BYTES: usize = 64 << 20;
    let ns = rf_b1.len();
    let n_steps_u32 =
        u32::try_from(ns).map_err(|_| Kind::Usage.error("rf_b1 length exceeds GPU u32 limit"))?;
    let bytes_per_point = (4 * (ns + 1) + 2 * ns + 1) * std::mem::size_of::<f32>();
    let batch_pts = (MAX_GPU_BYTES / bytes_per_point.max(1)).max(1);
    let rf_f32: Vec<[f32; 2]> = rf_b1.iter().map(|&(x, y)| [x as f32, y as f32]).collect();
    if !rf_f32.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("autodiff_bloch_vjp_gpu RF amplitude exceeds f32 range"));
    }
    let e1 = (-dt_s / t1_s).exp() as f32;
    let e2 = (-dt_s / t2_s).exp() as f32;
    let mut total_loss = 0.0_f64;
    let mut grad = vec![(0.0_f64, 0.0_f64); ns];
    let mut pts_f32: Vec<[f32; 8]> = Vec::new();
    let mut loss_out: Vec<f32> = Vec::new();
    let mut grad_out: Vec<[f32; 2]> = Vec::new();
    let mut msg = [0 as c_char; 1024];

    for chunk in points.chunks(batch_pts) {
        pts_f32.clear();
        pts_f32.extend(chunk.iter().map(|p| {
            [
                p.b1_scale as f32,
                p.b0_hz as f32,
                p.weight as f32,
                0.0,
                p.target_m[0] as f32,
                p.target_m[1] as f32,
                p.target_m[2] as f32,
                0.0,
            ]
        }));
        if !pts_f32.iter().flatten().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("autodiff_bloch_vjp_gpu point exceeds f32 range"));
        }
        let n_points_u32 = u32::try_from(chunk.len())
            .map_err(|_| Kind::Usage.error("point batch exceeds GPU u32 limit"))?;
        let params = AdBlochParamsC {
            n_points: n_points_u32,
            n_steps: n_steps_u32,
            dt_s: dt_f32,
            e1,
            e2,
            gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        };
        loss_out.resize(chunk.len(), 0.0_f32);
        grad_out.resize(chunk.len() * ns, [0.0_f32; 2]);
        let status = unsafe {
            vlab_autodiff_bloch_vjp_gpu(
                SOLVER_SHADER.as_ptr(),
                SOLVER_SHADER.len(),
                &params,
                rf_f32.as_ptr(),
                pts_f32.as_ptr(),
                loss_out.as_mut_ptr(),
                grad_out.as_mut_ptr(),
                msg.as_mut_ptr(),
                msg.len(),
            )
        };
        if status != 0 {
            let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
            return Err(Kind::Refused.error(format!("Metal autodiff: {reason}")));
        }
        for &lv in &loss_out {
            if !lv.is_finite() {
                return Err(Kind::Unsettled.error("nonfinite Metal autodiff loss"));
            }
            total_loss += f64::from(lv);
        }
        for p_idx in 0..chunk.len() {
            let base = p_idx * ns;
            for k in 0..ns {
                let g = grad_out[base + k];
                if !g[0].is_finite() || !g[1].is_finite() {
                    return Err(Kind::Unsettled.error("nonfinite Metal autodiff gradient"));
                }
                grad[k].0 += f64::from(g[0]);
                grad[k].1 += f64::from(g[1]);
            }
        }
    }
    Ok((total_loss, grad))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn autodiff_bloch_vjp_gpu(
    _rf_b1: &[(f64, f64)],
    _dt_s: f64,
    _t1_s: f64,
    _t2_s: f64,
    _points: &[GpuBlochPoint],
) -> Result<(f64, Vec<(f64, f64)>), Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU autodiff"))
}

// ============================================================================
// Extended Apple Silicon Metal GPU Solvers (2-pool MT, pTx, motion, BVH mesh,
// Bloch-MC Pulseq, 2-pool MT GRAPE autodiff, 3D differentiable MRI imaging)
// ============================================================================

/// Log-spaced 512-entry Super-Lorentzian absorption table `g_hat(u) = g(f, T2b) / T2b`
/// for `u = 2 * pi * |f| * T2b in [1e-4, 100.0]`, evaluated strictly above `CUTOFF_HZ` so
/// the GPU applies the physical `max(|f|, 1000 Hz)` cutoff at runtime.
pub fn super_lorentz_gpu_table() -> &'static [f32] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            let log_min = (1.0e-4_f64).ln();
            let log_max = (100.0_f64).ln();
            let f_ref = 10_000.0_f64; // > CUTOFF_HZ (1000 Hz)
            (0..512)
                .map(|i| {
                    let frac = i as f64 / 511.0;
                    let u = (log_min + frac * (log_max - log_min)).exp();
                    let t2_ref = u / (std::f64::consts::TAU * f_ref);
                    (mt::super_lorentzian(f_ref, t2_ref) / t2_ref) as f32
                })
                .collect()
        })
        .as_slice()
}

/// Extended GPU spin record (96 bytes) matching `GpuSpinExt` in `solvers.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSpinExtC {
    pub pos_weight: [f32; 4],
    pub pos_raw_b0: [f32; 4],
    pub b1_relax: [f32; 4],
    pub mt_params: [f32; 4],
    pub diff0: [f32; 4],
    pub diff1_meta: [f32; 4],
}

/// Extended GPU event record (48 bytes) matching `GpuEventExt` in `solvers.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuEventExtC {
    pub u: [u32; 4],
    pub a: [f32; 4],
    pub b: [f32; 4],
}

/// Optional per-event auxiliary physics record (112 bytes) matching `GpuEventAux`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuEventAuxC {
    pub b_inc0: [f32; 4],
    pub b_inc1: [f32; 4],
    pub mw1: [f32; 4],
    pub drift_grad: [f32; 4],
    pub mot_r0: [f32; 4],
    pub mot_r1: [f32; 4],
    pub mot_r2: [f32; 4],
    /// b-matrix of the magnetisation stored along B0, in the order of `b_inc0` and `b_inc1`.
    pub b_mz0: [f32; 4],
    pub b_mz1: [f32; 4],
}

/// Extended image simulation parameters matching `ImageExtParams` in `solvers.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageExtParamsC {
    pub n_spins: u32,
    pub n_events: u32,
    pub n_samples: u32,
    pub n_coils: u32,
    pub n_voxels: u32,
    pub n_tx: u32,
    pub rounds: u32,
    pub n_groups: u32,
    pub dim_x: u32,
    pub dim_y: u32,
    pub dim_z: u32,
    pub flags: u32,
    pub gamma_rad_s_t: f32,
    pub b0_t: f32,
    pub mw_alpha: f32,
    pub gamma_ratio: f32,
    pub first_center_m: [f32; 4],
    pub voxel_size_m: [f32; 4],
    pub z0_m: [f32; 4],
}

/// Packed GPU BVH node (32 bytes) matching `GpuBvhNode`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuBvhNodeC {
    pub bmin_first: [f32; 4],
    pub bmax_count: [f32; 4],
}

/// Packed GPU triangle (64 bytes) matching `GpuTri`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuTriC {
    pub v0: [f32; 4],
    pub e1: [f32; 4],
    pub e2: [f32; 4],
    pub normal: [f32; 4],
}

/// Parameters for BVH triangle-mesh Monte-Carlo on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct McMeshGpuParamsC {
    pub n_walkers: u32,
    pub n_steps: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub dt_s: f32,
    pub sigma: f32,
    pub p_cross: f32,
    pub step_keep: f32,
    pub surf_keep: f32,
    pub gamma_rad_s_t: f32,
    pub n_nodes: u32,
    pub n_tris: u32,
}

/// Compiled sequence step for Bloch-MC on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSeqStepC {
    pub g_eddy: [f32; 4],
    pub rf: [f32; 4],
}

/// Compiled ADC readout point for Bloch-MC on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuAdcPointC {
    pub meta: [u32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
}

/// Parameters for full 3D Bloch-Torrey Pulseq Monte-Carlo on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct McBlochGpuParamsC {
    pub n_walkers: u32,
    pub n_steps: u32,
    pub n_cycles: u32,
    pub n_adcs: u32,
    pub n_readouts: u32,
    pub geom_kind: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub n_nodes: u32,
    pub n_tris: u32,
    pub n_groups: u32,
    pub _pad0: u32,
    pub dt_s: f32,
    pub sigma: f32,
    pub geom_param: f32,
    pub p_cross: f32,
    pub e1: f32,
    pub e2: f32,
    pub surf_keep: f32,
    pub mt_sat: f32,
    pub gamma_rad_s_t: f32,
    /// Share of the wall loss that exchanges Mz with the membrane.
    pub surf_mt_frac: f32,
    pub _pad2: f32,
    pub _pad3: f32,
    pub axis: [f32; 4],
    pub basis_u: [f32; 4],
    pub basis_v: [f32; 4],
}

/// Parameters for 2-pool MT GRAPE forward + VJP on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AdMt2ParamsC {
    pub n_points: u32,
    pub n_steps: u32,
    pub lineshape: u32,
    pub _pad0: u32,
    pub dt_s: f32,
    pub r1w: f32,
    pub r2w: f32,
    pub r1b: f32,
    pub r2b: f32,
    pub f_bound: f32,
    pub k_bw: f32,
    pub bound_offset_hz: f32,
    pub gamma_rad_s_t: f32,
    pub _p0: f32,
    pub _p1: f32,
    pub _p2: f32,
}

/// Packed voxel record for differentiable 3D imaging on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuAdVoxelC {
    pub pos_m0: [f32; 4],
    pub b0_b1_e1_it2s: [f32; 4],
    pub meta: [u32; 4],
}

/// Parameters for differentiable 3D imaging forward + VJP on Metal GPU.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AdImg3DParamsC {
    pub n_voxels: u32,
    pub n_tr: u32,
    pub samples_per_tr: u32,
    pub n_coils: u32,
    pub n_phantom_voxels: u32,
    pub n_groups: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe extern "C" {
    fn vlab_image_sim_ext_gpu(
        shader: *const u8,
        length: usize,
        params: *const ImageExtParamsC,
        spins: *const GpuSpinExtC,
        spins_bytes: usize,
        events: *const GpuEventExtC,
        events_bytes: usize,
        aux: *const GpuEventAuxC,
        aux_bytes: usize,
        rf_b1: *const [f32; 2],
        rf_b1_bytes: usize,
        rf_grad_eddy: *const [f32; 4],
        rf_grad_bytes: usize,
        coil_maps: *const [f32; 2],
        coil_bytes: usize,
        tx_maps: *const [f32; 2],
        tx_bytes: usize,
        ptx_shims: *const [f32; 2],
        ptx_shims_bytes: usize,
        sl_table: *const f32,
        sl_bytes: usize,
        b0_map: *const f32,
        b0_bytes: usize,
        rot_dip6: *const f32,
        rot_dip6_bytes: usize,
        max_groups_per_batch: u32,
        kspace_out: *mut f64,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_mc_walk_mesh_gpu(
        shader: *const u8,
        length: usize,
        params: *const McMeshGpuParamsC,
        grad_wave: *const [f32; 4],
        bvh_nodes: *const GpuBvhNodeC,
        nodes_bytes: usize,
        tris: *const GpuTriC,
        tris_bytes: usize,
        init_pos: *const [f32; 4],
        out_stats: *mut [f32; 4],
        out_counts: *mut [u32; 4],
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_mc_bloch_seq_gpu(
        shader: *const u8,
        length: usize,
        params: *const McBlochGpuParamsC,
        steps: *const GpuSeqStepC,
        steps_bytes: usize,
        adcs: *const GpuAdcPointC,
        adcs_bytes: usize,
        init_pos: *const [f32; 4],
        voxel_pos: *const [f32; 4],
        bvh_nodes: *const GpuBvhNodeC,
        nodes_bytes: usize,
        tris: *const GpuTriC,
        tris_bytes: usize,
        readout_accum: *mut f64,
        count_accum: *mut u64,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_autodiff_mt2_vjp_gpu(
        shader: *const u8,
        length: usize,
        params: *const AdMt2ParamsC,
        rf_b1: *const [f32; 2],
        points: *const [f32; 8],
        sl_table: *const f32,
        sl_bytes: usize,
        loss_out: *mut f32,
        grad_out: *mut [f32; 2],
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_autodiff_img3d_vjp_gpu(
        shader: *const u8,
        length: usize,
        params: *const AdImg3DParamsC,
        voxels: *const GpuAdVoxelC,
        voxels_bytes: usize,
        coil_maps: *const [f32; 2],
        coil_bytes: usize,
        alpha_phi: *const [f32; 2],
        k_and_t: *const [f32; 4],
        bar_kspace: *const [f32; 2],
        max_groups_per_batch: u32,
        kspace_out: *mut f64,
        grad_tr_out: *mut f64,
        grad_k_out: *mut f64,
        message: *mut c_char,
        size: usize,
    ) -> i32;
}

/// Buffers passed into [`image_sim_ext_gpu`].
pub struct ImageExtBuffers<'a> {
    pub spins: &'a [GpuSpinExtC],
    pub events: &'a [GpuEventExtC],
    pub aux: &'a [GpuEventAuxC],
    pub rf_b1: &'a [[f32; 2]],
    pub rf_grad_eddy: &'a [[f32; 4]],
    pub coil_maps: &'a [[f32; 2]],
    pub tx_maps: &'a [[f32; 2]],
    pub ptx_shims: &'a [[f32; 2]],
    pub b0_map: &'a [f32],
    pub rot_dip6: &'a [f32],
}

/// Extended 2D/3D MRI image simulation on Apple Silicon Metal GPU (supports 2-pool MT,
/// multi-channel pTx, diffusion tensors, motion, concomitant fields, B0 drift, susceptibility,
/// and triggered dummies).
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn image_sim_ext_gpu(
    params: &ImageExtParamsC,
    bufs: &ImageExtBuffers<'_>,
) -> Result<Vec<[f64; 2]>, Error> {
    const MAX_GPU_OUT_BYTES: usize = 64 << 20;
    let buf_len = (params.n_samples as usize)
        .checked_mul(params.n_coils as usize)
        .ok_or_else(|| Kind::Usage.error("Metal image buffer size overflow"))?;
    let bytes_per_group = buf_len.saturating_mul(std::mem::size_of::<[f32; 2]>()).max(1);
    let max_groups = (MAX_GPU_OUT_BYTES / bytes_per_group).clamp(1, u32::MAX as usize) as u32;
    let sl_table = super_lorentz_gpu_table();
    let mut flat = vec![[0.0_f64; 2]; buf_len];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_image_sim_ext_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            bufs.spins.as_ptr(),
            std::mem::size_of_val(bufs.spins),
            bufs.events.as_ptr(),
            std::mem::size_of_val(bufs.events),
            bufs.aux.as_ptr(),
            std::mem::size_of_val(bufs.aux),
            bufs.rf_b1.as_ptr(),
            std::mem::size_of_val(bufs.rf_b1),
            bufs.rf_grad_eddy.as_ptr(),
            std::mem::size_of_val(bufs.rf_grad_eddy),
            bufs.coil_maps.as_ptr(),
            std::mem::size_of_val(bufs.coil_maps),
            bufs.tx_maps.as_ptr(),
            std::mem::size_of_val(bufs.tx_maps),
            bufs.ptx_shims.as_ptr(),
            std::mem::size_of_val(bufs.ptx_shims),
            sl_table.as_ptr(),
            std::mem::size_of_val(sl_table),
            bufs.b0_map.as_ptr(),
            std::mem::size_of_val(bufs.b0_map),
            bufs.rot_dip6.as_ptr(),
            std::mem::size_of_val(bufs.rot_dip6),
            max_groups,
            flat.as_mut_ptr().cast::<f64>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal extended image: {reason}")));
    }
    Ok(flat)
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn image_sim_ext_gpu(
    _params: &ImageExtParamsC,
    _bufs: &ImageExtBuffers<'_>,
) -> Result<Vec<[f64; 2]>, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU image simulation"))
}

pub type McMeshGpuOutput = (Vec<[f32; 4]>, Vec<[u32; 4]>);

/// Dispatch BVH triangle-mesh Monte-Carlo diffusion on Apple Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn mc_walk_mesh_gpu(
    params: &McMeshGpuParamsC,
    grad_wave: &[[f32; 4]],
    bvh_nodes: &[GpuBvhNodeC],
    tris: &[GpuTriC],
    init_pos: &[[f32; 4]],
) -> Result<McMeshGpuOutput, Error> {
    let nw = params.n_walkers as usize;
    let mut stats = vec![[0.0_f32; 4]; nw];
    let mut counts = vec![[0_u32; 4]; nw];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_mc_walk_mesh_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            grad_wave.as_ptr(),
            bvh_nodes.as_ptr(),
            std::mem::size_of_val(bvh_nodes),
            tris.as_ptr(),
            std::mem::size_of_val(tris),
            init_pos.as_ptr(),
            stats.as_mut_ptr(),
            counts.as_mut_ptr(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal mesh MC: {reason}")));
    }
    Ok((stats, counts))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn mc_walk_mesh_gpu(
    _params: &McMeshGpuParamsC,
    _grad_wave: &[[f32; 4]],
    _bvh_nodes: &[GpuBvhNodeC],
    _tris: &[GpuTriC],
    _init_pos: &[[f32; 4]],
) -> Result<McMeshGpuOutput, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU mesh Monte-Carlo"))
}

/// Output of [`mc_bloch_seq_gpu`]: per-readout `(sum_re, sum_im, sum_mz, sum_mag2)` and
/// total `(crossings, reflections, bounce_cap_hits)`.
pub type McBlochGpuOutput = (Vec<[f64; 4]>, [u64; 3]);

/// Dispatch full 3D Bloch-Torrey Pulseq Monte-Carlo on Apple Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn mc_bloch_seq_gpu(
    params: &McBlochGpuParamsC,
    steps: &[GpuSeqStepC],
    adcs: &[GpuAdcPointC],
    init_pos: &[[f32; 4]],
    voxel_pos: &[[f32; 4]],
    bvh_nodes: &[GpuBvhNodeC],
    tris: &[GpuTriC],
) -> Result<McBlochGpuOutput, Error> {
    let nr = params.n_readouts as usize;
    let mut accum = vec![[0.0_f64; 4]; nr];
    let mut counts = [0_u64; 3];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_mc_bloch_seq_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            steps.as_ptr(),
            std::mem::size_of_val(steps),
            adcs.as_ptr(),
            std::mem::size_of_val(adcs),
            init_pos.as_ptr(),
            voxel_pos.as_ptr(),
            bvh_nodes.as_ptr(),
            std::mem::size_of_val(bvh_nodes),
            tris.as_ptr(),
            std::mem::size_of_val(tris),
            accum.as_mut_ptr().cast::<f64>(),
            counts.as_mut_ptr(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal Bloch-MC: {reason}")));
    }
    Ok((accum, counts))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn mc_bloch_seq_gpu(
    _params: &McBlochGpuParamsC,
    _steps: &[GpuSeqStepC],
    _adcs: &[GpuAdcPointC],
    _init_pos: &[[f32; 4]],
    _voxel_pos: &[[f32; 4]],
    _bvh_nodes: &[GpuBvhNodeC],
    _tris: &[GpuTriC],
) -> Result<McBlochGpuOutput, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU Bloch-MC"))
}

/// Massively parallel 2-pool MT GRAPE forward + reverse-mode VJP on Apple Metal GPU
/// (Lorentz or Super-Lorentz bound pool).
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn autodiff_mt2_vjp_gpu(
    rf_b1: &[(f64, f64)],
    dt_s: f64,
    pools: &mt::TwoPool,
    lineshape: mt::Lineshape,
    points: &[GpuBlochPoint],
) -> Result<(f64, Vec<(f64, f64)>), Error> {
    if rf_b1.is_empty()
        || points.is_empty()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || pools.validate().is_err()
        || !rf_b1.iter().all(|&(x, y)| x.is_finite() && y.is_finite())
        || points.iter().any(|p| !p.weight.is_finite() || p.weight < 0.0)
    {
        return Err(Kind::Usage.error("invalid inputs to autodiff_mt2_vjp_gpu"));
    }
    if lineshape == mt::Lineshape::GeneralizedBloch {
        return Err(Kind::Refused
            .error("the Metal pulse gradient has the Lorentz and Super-Lorentz lineshapes only"));
    }
    const MAX_GPU_BYTES: usize = 64 << 20;
    let ns = rf_b1.len();
    let n_steps_u32 =
        u32::try_from(ns).map_err(|_| Kind::Usage.error("rf_b1 length exceeds GPU u32 limit"))?;
    let bytes_per_point = (8 * (ns + 1) + 2 * ns + 1) * std::mem::size_of::<f32>();
    let batch_pts = (MAX_GPU_BYTES / bytes_per_point.max(1)).max(1);
    let rf_f32: Vec<[f32; 2]> = rf_b1.iter().map(|&(x, y)| [x as f32, y as f32]).collect();
    let sl_table = super_lorentz_gpu_table();
    let mut total_loss = 0.0_f64;
    let mut grad = vec![(0.0_f64, 0.0_f64); ns];
    let mut pts_f32: Vec<[f32; 8]> = Vec::new();
    let mut loss_out: Vec<f32> = Vec::new();
    let mut grad_out: Vec<[f32; 2]> = Vec::new();
    let mut msg = [0 as c_char; 1024];

    for chunk in points.chunks(batch_pts) {
        pts_f32.clear();
        pts_f32.extend(chunk.iter().map(|p| {
            [
                p.b1_scale as f32,
                p.b0_hz as f32,
                p.weight as f32,
                0.0,
                p.target_m[0] as f32,
                p.target_m[1] as f32,
                p.target_m[2] as f32,
                0.0,
            ]
        }));
        let params = AdMt2ParamsC {
            n_points: chunk.len() as u32,
            n_steps: n_steps_u32,
            lineshape: match lineshape {
                mt::Lineshape::Lorentz => 0,
                mt::Lineshape::SuperLorentz | mt::Lineshape::GeneralizedBloch => 1,
            },
            _pad0: 0,
            dt_s: dt_s as f32,
            r1w: pools.r1_water as f32,
            r2w: (1.0 / pools.t2_water) as f32,
            r1b: pools.r1_bound as f32,
            r2b: (1.0 / pools.t2_bound) as f32,
            f_bound: pools.bound_fraction as f32,
            k_bw: pools.k_bound_to_water as f32,
            bound_offset_hz: pools.bound_freq_offset_hz as f32,
            gamma_rad_s_t: vlab_primitives::GAMMA as f32,
            _p0: 0.0,
            _p1: 0.0,
            _p2: 0.0,
        };
        loss_out.resize(chunk.len(), 0.0_f32);
        grad_out.resize(chunk.len() * ns, [0.0_f32; 2]);
        let status = unsafe {
            vlab_autodiff_mt2_vjp_gpu(
                SOLVER_SHADER.as_ptr(),
                SOLVER_SHADER.len(),
                &params,
                rf_f32.as_ptr(),
                pts_f32.as_ptr(),
                sl_table.as_ptr(),
                std::mem::size_of_val(sl_table),
                loss_out.as_mut_ptr(),
                grad_out.as_mut_ptr(),
                msg.as_mut_ptr(),
                msg.len(),
            )
        };
        if status != 0 {
            let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
            return Err(Kind::Refused.error(format!("Metal MT2 autodiff: {reason}")));
        }
        for &lv in &loss_out {
            if !lv.is_finite() {
                return Err(Kind::Unsettled.error("nonfinite Metal MT2 autodiff loss"));
            }
            total_loss += f64::from(lv);
        }
        for p_idx in 0..chunk.len() {
            let base = p_idx * ns;
            for k in 0..ns {
                let g = grad_out[base + k];
                if !g[0].is_finite() || !g[1].is_finite() {
                    return Err(Kind::Unsettled.error("nonfinite Metal MT2 autodiff gradient"));
                }
                grad[k].0 += f64::from(g[0]);
                grad[k].1 += f64::from(g[1]);
            }
        }
    }
    Ok((total_loss, grad))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn autodiff_mt2_vjp_gpu(
    _rf_b1: &[(f64, f64)],
    _dt_s: f64,
    _pools: &mt::TwoPool,
    _lineshape: mt::Lineshape,
    _points: &[GpuBlochPoint],
) -> Result<(f64, Vec<(f64, f64)>), Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU MT2 autodiff"))
}

/// Output of [`autodiff_img3d_vjp_gpu`]: `(kspace, grad_alpha_phi, grad_kxyz)`.
pub type AdImg3DGpuOutput = (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 4]>);

/// Massively parallel 2D/3D differentiable spoiled-GRE k-space forward + VJP on Apple Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn autodiff_img3d_vjp_gpu(
    params: &AdImg3DParamsC,
    voxels: &[GpuAdVoxelC],
    coil_maps: &[[f32; 2]],
    alpha_phi: &[[f32; 2]],
    k_and_t: &[[f32; 4]],
    bar_kspace: &[[f32; 2]],
) -> Result<AdImg3DGpuOutput, Error> {
    if params.n_tr == 0 || params.n_tr > 512 {
        return Err(Kind::Refused.error("Metal img3d autodiff supports 1..=512 TRs"));
    }
    const MAX_GPU_BYTES: usize = 64 << 20;
    let n_samples = (params.n_tr as usize) * (params.samples_per_tr as usize);
    let kc_len = n_samples * (params.n_coils as usize);
    let bytes_per_group =
        (2 * kc_len + 2 * (params.n_tr as usize) + 4 * n_samples) * std::mem::size_of::<f32>();
    let max_groups = (MAX_GPU_BYTES / bytes_per_group.max(1)).clamp(1, u32::MAX as usize) as u32;
    let mut kspace_out = vec![[0.0_f64; 2]; kc_len];
    let mut grad_tr_out = vec![[0.0_f64; 2]; params.n_tr as usize];
    let mut grad_k_out = vec![[0.0_f64; 4]; n_samples];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_autodiff_img3d_vjp_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            voxels.as_ptr(),
            std::mem::size_of_val(voxels),
            coil_maps.as_ptr(),
            std::mem::size_of_val(coil_maps),
            alpha_phi.as_ptr(),
            k_and_t.as_ptr(),
            bar_kspace.as_ptr(),
            max_groups,
            kspace_out.as_mut_ptr().cast::<f64>(),
            grad_tr_out.as_mut_ptr().cast::<f64>(),
            grad_k_out.as_mut_ptr().cast::<f64>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal img3d autodiff: {reason}")));
    }
    Ok((kspace_out, grad_tr_out, grad_k_out))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn autodiff_img3d_vjp_gpu(
    _params: &AdImg3DParamsC,
    _voxels: &[GpuAdVoxelC],
    _coil_maps: &[[f32; 2]],
    _alpha_phi: &[[f32; 2]],
    _k_and_t: &[[f32; 4]],
    _bar_kspace: &[[f32; 2]],
) -> Result<AdImg3DGpuOutput, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU img3d autodiff"))
}

// ============================================================================
// 9. 3D Heterogeneous Maxwell Yee-FDTD Metal GPU Solver
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Fdtd3DGpuParamsC {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub n_sources: u32,
    pub inv_dx: f32,
    pub dt_s: f32,
    pub omega: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Fdtd3DSourceC {
    pub idx: u32,
    pub axis: u32,
    pub amp: f32,
    pub phase: f32,
}

/// Output of [`fdtd_3d_gpu`]: `(e_acc_re, e_acc_im, h_acc_re, h_acc_im)` as `float4` per voxel.
pub type Fdtd3DGpuOutput = (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>);

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe extern "C" {
    fn vlab_fdtd_3d_gpu(
        shader: *const u8,
        length: usize,
        params: *const Fdtd3DGpuParamsC,
        n_steps: u32,
        dft_start: u32,
        ramp_steps: u32,
        coeffs_f4: *const [f32; 4],
        layer_f4: *const [f32; 4],
        sources: *const Fdtd3DSourceC,
        sources_bytes: usize,
        e_acc_re_out: *mut f32,
        e_acc_im_out: *mut f32,
        h_acc_re_out: *mut f32,
        h_acc_im_out: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_pdg_batch_gpu(
        shader: *const u8,
        length: usize,
        params: *const PdgGpuParamsC,
        cells: *const GpuPdgCellC,
        cells_bytes: usize,
        steps: *const GpuPdgStepC,
        steps_bytes: usize,
        pulses: *const GpuPdgPulseC,
        pulses_bytes: usize,
        rf_b1: *const [f32; 2],
        rf_b1_bytes: usize,
        out_transverse: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_mc_walk_cylinders_gpu(
        shader: *const u8,
        length: usize,
        params: *const McCylGpuParamsC,
        grad_wave: *const [f32; 4],
        grad_bytes: usize,
        cyls: *const [f32; 4],
        cyls_bytes: usize,
        images: *const [f32; 2],
        images_bytes: usize,
        far_grid: *const f32,
        far_bytes: usize,
        init_pos: *const [f32; 4],
        init_pos_bytes: usize,
        init_comp: *const [i32; 2],
        init_comp_bytes: usize,
        out_stats: *mut f32,
        out_aux: *mut f32,
        out_counts: *mut u32,
        message: *mut c_char,
        size: usize,
    ) -> i32;
}

/// Run the 3D heterogeneous Maxwell Yee-FDTD time-stepping and on-the-fly DFT on Apple Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn fdtd_3d_gpu(
    params: &Fdtd3DGpuParamsC,
    n_steps: u32,
    dft_start: u32,
    ramp_steps: u32,
    coeffs_f4: &[[f32; 4]],
    layer_f4: &[[f32; 4]],
    sources: &[Fdtd3DSourceC],
) -> Result<Fdtd3DGpuOutput, Error> {
    let n = (params.nx as usize) * (params.ny as usize) * (params.nz as usize);
    if coeffs_f4.len() != n {
        return Err(Kind::Usage.error("coeffs_f4 length must match nx * ny * nz"));
    }
    // One row (b, c for H, b, c for E) per index along x, then y, then z.
    if layer_f4.len() != (params.nx + params.ny + params.nz) as usize {
        return Err(Kind::Usage.error("layer_f4 length must match nx + ny + nz"));
    }
    let mut e_re = vec![[0.0_f32; 4]; n];
    let mut e_im = vec![[0.0_f32; 4]; n];
    let mut h_re = vec![[0.0_f32; 4]; n];
    let mut h_im = vec![[0.0_f32; 4]; n];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_fdtd_3d_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            n_steps,
            dft_start,
            ramp_steps,
            coeffs_f4.as_ptr(),
            layer_f4.as_ptr(),
            sources.as_ptr(),
            std::mem::size_of_val(sources),
            e_re.as_mut_ptr().cast::<f32>(),
            e_im.as_mut_ptr().cast::<f32>(),
            h_re.as_mut_ptr().cast::<f32>(),
            h_im.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal 3D FDTD: {reason}")));
    }
    Ok((e_re, e_im, h_re, h_im))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn fdtd_3d_gpu(
    _params: &Fdtd3DGpuParamsC,
    _n_steps: u32,
    _dft_start: u32,
    _ramp_steps: u32,
    _coeffs_f4: &[[f32; 4]],
    _layer_f4: &[[f32; 4]],
    _sources: &[Fdtd3DSourceC],
) -> Result<Fdtd3DGpuOutput, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU 3D FDTD"))
}

// ============================================================================
// 10. Batched 3D PDG Imaging Metal GPU Solver
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PdgGpuParamsC {
    pub n_cells: u32,
    pub n_steps: u32,
    pub n_pulses: u32,
    pub n_readouts: u32,
    pub max_cycles: u32,
    pub fixed_cycles: u32,
    pub prune_tol: f32,
    pub steady_tol: f32,
    pub gamma_rad_s_t: f32,
    pub diffusion_m2_s: f32,
    pub r2_prime_gauss: f32,
    pub _pad: f32,
    pub voxel_m: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPdgStepC {
    pub kind: u32,
    pub u0: u32,
    pub u1: u32,
    pub u2: u32,
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPdgPulseC {
    pub offset: u32,
    pub len: u32,
    pub dt_s: f32,
    pub carrier_hz: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPdgCellC {
    pub relax_b1: [f32; 4], // (inv_t1, inv_t2, r2_prime, b1_rel)
    pub b0_pad: [f32; 4],   // (b0_hz, 0, 0, 0)
}

/// Evaluate a batch of 1-pool PDG cells `(T1, T2, R2', B1, B0)` in parallel on Apple Metal GPU.
/// Returns `out[cell * n_readouts + readout]` as `[re, im]` in f64.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn pdg_batch_gpu(
    params: &PdgGpuParamsC,
    cells: &[GpuPdgCellC],
    steps: &[GpuPdgStepC],
    pulses: &[GpuPdgPulseC],
    rf_b1: &[[f32; 2]],
) -> Result<Vec<[f64; 2]>, Error> {
    if cells.is_empty() || params.n_readouts == 0 {
        return Ok(Vec::new());
    }
    let out_len = cells.len() * (params.n_readouts as usize);
    let mut out_f32 = vec![[0.0_f32; 2]; out_len];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_pdg_batch_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            cells.as_ptr(),
            std::mem::size_of_val(cells),
            steps.as_ptr(),
            std::mem::size_of_val(steps),
            pulses.as_ptr(),
            std::mem::size_of_val(pulses),
            rf_b1.as_ptr(),
            std::mem::size_of_val(rf_b1),
            out_f32.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal PDG batch: {reason}")));
    }
    Ok(out_f32.into_iter().map(|v| [f64::from(v[0]), f64::from(v[1])]).collect())
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn pdg_batch_gpu(
    _params: &PdgGpuParamsC,
    _cells: &[GpuPdgCellC],
    _steps: &[GpuPdgStepC],
    _pulses: &[GpuPdgPulseC],
    _rf_b1: &[[f32; 2]],
) -> Result<Vec<[f64; 2]>, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU PDG"))
}

// ============================================================================
// 11. 2D-Periodic Cylinders + Hollow Myelin Sheaths + Wharton-Bowtell MC GPU
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct McCylGpuParamsC {
    pub n_walkers: u32,
    pub n_steps: u32,
    pub n_cyls: u32,
    pub n_images: u32,
    pub grid_nx: u32,
    pub grid_ny: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub refocus_step: u32,
    pub dipole_active: u32,
    pub ext_active: u32,
    pub inv_near_sq: f32,
    pub dt_s: f32,
    pub box_x: f32,
    pub box_y: f32,
    pub sigma_in: f32,
    pub sigma_myelin: f32,
    pub sigma_ex: f32,
    pub p_in_ex: f32,
    pub p_ex_in: f32,
    pub step_in: f32,
    pub step_myelin: f32,
    pub step_ex: f32,
    pub surf_in: f32,
    pub surf_myelin: f32,
    pub surf_ex: f32,
    pub gamma_rad_s_t: f32,
    pub int_coeff_rad_s: f32,
    pub ext_coeff_rad_s: f32,
    pub sheath_const_rad_s: f32,
    pub sheath_c1_rad_s: f32,
    pub sheath_c2_rad_s: f32,
    pub sheath_ln_rad_s: f32,
    pub b0_proj_u: f32,
    pub b0_proj_v: f32,
    pub lorentz_r2: f32,
}

/// Output of [`mc_walk_cylinders_gpu`]: `(stats_f4, aux_f4, counts_u4)`.
pub type McCylGpuOutput = (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[u32; 4]>);

/// Dispatch 2D-periodic cylinders + hollow myelin sheath + Wharton-Bowtell dipole MC on Metal GPU.
#[allow(clippy::too_many_arguments)]
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn mc_walk_cylinders_gpu(
    params: &McCylGpuParamsC,
    grad_wave: &[[f32; 4]],
    cyls: &[[f32; 4]],
    images: &[[f32; 2]],
    far_grid: &[f32],
    init_pos: &[[f32; 4]],
    init_comp: &[[i32; 2]],
) -> Result<McCylGpuOutput, Error> {
    let nw = params.n_walkers as usize;
    let mut stats = vec![[0.0_f32; 4]; nw];
    let mut aux = vec![[0.0_f32; 4]; nw];
    let mut counts = vec![[0u32; 4]; nw];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_mc_walk_cylinders_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            grad_wave.as_ptr(),
            std::mem::size_of_val(grad_wave),
            cyls.as_ptr(),
            std::mem::size_of_val(cyls),
            images.as_ptr(),
            std::mem::size_of_val(images),
            far_grid.as_ptr(),
            std::mem::size_of_val(far_grid),
            init_pos.as_ptr(),
            std::mem::size_of_val(init_pos),
            init_comp.as_ptr(),
            std::mem::size_of_val(init_comp),
            stats.as_mut_ptr().cast::<f32>(),
            aux.as_mut_ptr().cast::<f32>(),
            counts.as_mut_ptr().cast::<u32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal periodic-cylinders MC: {reason}")));
    }
    Ok((stats, aux, counts))
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn mc_walk_cylinders_gpu(
    _params: &McCylGpuParamsC,
    _grad_wave: &[[f32; 4]],
    _cyls: &[[f32; 4]],
    _images: &[[f32; 2]],
    _far_grid: &[f32],
    _init_pos: &[[f32; 4]],
    _init_comp: &[[i32; 2]],
) -> Result<McCylGpuOutput, Error> {
    Err(Kind::Refused
        .error("build vlab with `--features metal` on macOS for Metal GPU periodic-cylinders MC"))
}

// ============================================================================
// 12. Multi-Pool CEST / Bloch-McConnell Solute Exchange GPU (up to 6 pools)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CestPoolGpuC {
    pub r1: f32,
    pub r2: f32,
    pub dw_hz: f32,
    pub m0: f32,
    pub k_to_water: f32,
    pub k_from_water: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CestEventGpuC {
    pub kind: u32,
    pub u0: u32,
    pub u1: u32,
    pub _pad: u32,
    pub a: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CestGpuParamsC {
    pub n_cells: u32,
    pub n_pools: u32,
    pub n_events: u32,
    pub sub_steps: u32,
    pub gamma_rad_s_t: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CestCellGpuC {
    pub b1_scale: f32,
    pub b0_hz: f32,
    pub rf_freq_hz: f32,
    pub _pad: f32,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe extern "C" {
    fn vlab_cest_multipool_gpu(
        shader: *const u8,
        length: usize,
        params: *const CestGpuParamsC,
        pools: *const CestPoolGpuC,
        pools_bytes: usize,
        events: *const CestEventGpuC,
        events_bytes: usize,
        rf_b1: *const [f32; 2],
        rf_bytes: usize,
        cells: *const CestCellGpuC,
        cells_bytes: usize,
        out_water: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_signal_batch_gpu(
        shader: *const u8,
        length: usize,
        params: *const SignalBatchParamsC,
        cells: *const SignalCellGpuC,
        cells_bytes: usize,
        spin_offsets: *const [f32; 4],
        spins_bytes: usize,
        events: *const GpuEventC,
        events_bytes: usize,
        rf_b1: *const [f32; 2],
        rf_bytes: usize,
        rf_grad_eddy: *const [f32; 4],
        rf_grad_bytes: usize,
        out_readouts: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_recon_adjoint_gpu(
        shader: *const u8,
        length: usize,
        params: *const ReconGpuParamsC,
        vox_pos: *const [f32; 4],
        vox_bytes: usize,
        k_weight: *const [f32; 4],
        kw_bytes: usize,
        kspace: *const [f32; 2],
        ks_bytes: usize,
        coil_maps: *const [f32; 2],
        coil_bytes: usize,
        out_img: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_mc_walk_flow_gpu(
        shader: *const u8,
        length: usize,
        params: *const McFlowGpuParamsC,
        grad_wave: *const [f32; 4],
        grad_bytes: usize,
        out_stats: *mut f32,
        message: *mut c_char,
        size: usize,
    ) -> i32;
}

/// Evaluate a batch of multi-pool CEST / Bloch-McConnell saturation points `(b1, b0, rf_freq)` on
/// Apple Silicon Metal GPU (up to 6 coupled proton pools). Returns `[Mx, My, Mz_water, Mz_pool1]`.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn cest_multipool_gpu(
    params: &CestGpuParamsC,
    pools: &[CestPoolGpuC],
    events: &[CestEventGpuC],
    rf_b1: &[[f32; 2]],
    cells: &[CestCellGpuC],
) -> Result<Vec<[f64; 4]>, Error> {
    if cells.is_empty() {
        return Ok(Vec::new());
    }
    if params.n_cells as usize != cells.len()
        || params.n_pools == 0
        || params.n_pools > 6
        || (params.n_pools as usize) > pools.len()
        || (params.n_events as usize) > events.len()
    {
        return Err(Kind::Usage.error("invalid buffer dimensions for Metal CEST multi-pool"));
    }
    for ev in &events[..params.n_events as usize] {
        if ev.kind == 1 {
            let end = (ev.u0 as usize).saturating_add(ev.u1 as usize);
            if end > rf_b1.len() {
                return Err(Kind::Usage.error("Metal CEST RF event slice exceeds rf_b1 buffer"));
            }
        }
    }
    let mut out = vec![[0.0_f32; 4]; cells.len()];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_cest_multipool_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            pools.as_ptr(),
            std::mem::size_of_val(pools),
            events.as_ptr(),
            std::mem::size_of_val(events),
            rf_b1.as_ptr(),
            std::mem::size_of_val(rf_b1),
            cells.as_ptr(),
            std::mem::size_of_val(cells),
            out.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal CEST multi-pool: {reason}")));
    }
    Ok(out
        .into_iter()
        .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2]), f64::from(v[3])])
        .collect())
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn cest_multipool_gpu(
    _params: &CestGpuParamsC,
    _pools: &[CestPoolGpuC],
    _events: &[CestEventGpuC],
    _rf_b1: &[[f32; 2]],
    _cells: &[CestCellGpuC],
) -> Result<Vec<[f64; 4]>, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU CEST"))
}

// ============================================================================
// 13. Batched Single-Voxel Spin Ensemble Solver (`signal_batch_gpu`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SignalBatchParamsC {
    pub n_cells: u32,
    pub spins_per_cell: u32,
    pub n_events: u32,
    pub n_readouts: u32,
    pub rounds: u32,
    pub gamma_rad_s_t: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SignalCellGpuC {
    pub relax_b1_b0: [f32; 4], // (inv_t1, inv_t2, b1_rel, b0_hz)
    pub mt_params: [f32; 4],   // (bound_frac, k_bw, r1_b, t2_b)
}

/// Evaluate a batch of single-voxel 1-pool / 2-pool MT spin ensembles on Apple Silicon Metal GPU.
/// Returns `out[cell * n_readouts + r] = [Mx, My, Mz]`.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn signal_batch_gpu(
    params: &SignalBatchParamsC,
    cells: &[SignalCellGpuC],
    spin_offsets: &[[f32; 4]],
    events: &[GpuEventC],
    rf_b1: &[[f32; 2]],
    rf_grad_eddy: &[[f32; 4]],
) -> Result<Vec<[f64; 3]>, Error> {
    if cells.is_empty() || params.n_readouts == 0 {
        return Ok(Vec::new());
    }
    if params.n_cells as usize != cells.len()
        || (params.spins_per_cell as usize) > spin_offsets.len()
        || params.spins_per_cell == 0
        || (params.n_events as usize) > events.len()
    {
        return Err(Kind::Usage.error("invalid buffer dimensions for Metal signal batch"));
    }
    for ev in &events[..params.n_events as usize] {
        if ev.kind == 1 {
            let rf_end = (ev.u0 as usize).saturating_add(ev.u1 as usize);
            if rf_end > rf_b1.len() {
                return Err(Kind::Usage.error("Metal signal batch RF event exceeds rf_b1 buffer"));
            }
            if ev.u2 > 0 {
                let g_end = ((ev.u2 - 1) as usize).saturating_add(ev.u1 as usize);
                if g_end > rf_grad_eddy.len() {
                    return Err(Kind::Usage.error(
                        "Metal signal batch RF gradient slice exceeds rf_grad_eddy buffer",
                    ));
                }
            }
        }
    }
    let n_out = cells.len() * (params.n_readouts as usize);
    let mut out = vec![[0.0_f32; 4]; n_out];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_signal_batch_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            cells.as_ptr(),
            std::mem::size_of_val(cells),
            spin_offsets.as_ptr(),
            std::mem::size_of_val(spin_offsets),
            events.as_ptr(),
            std::mem::size_of_val(events),
            rf_b1.as_ptr(),
            std::mem::size_of_val(rf_b1),
            rf_grad_eddy.as_ptr(),
            std::mem::size_of_val(rf_grad_eddy),
            out.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal signal batch: {reason}")));
    }
    Ok(out.into_iter().map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]).collect())
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn signal_batch_gpu(
    _params: &SignalBatchParamsC,
    _cells: &[SignalCellGpuC],
    _spin_offsets: &[[f32; 4]],
    _events: &[GpuEventC],
    _rf_b1: &[[f32; 2]],
    _rf_grad_eddy: &[[f32; 4]],
) -> Result<Vec<[f64; 3]>, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU signal"))
}

// ============================================================================
// 14. Multi-Coil 2D/3D Adjoint DFT / Non-Cartesian Reconstruction on Metal GPU
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReconGpuParamsC {
    pub n_voxels: u32,
    pub n_samples: u32,
    pub n_coils: u32,
    pub _pad: u32,
}

/// Multi-coil 2D/3D adjoint DFT / non-Cartesian reconstruction on Apple Silicon Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn recon_adjoint_gpu(
    vox_pos: &[[f32; 4]],
    k_weight: &[[f32; 4]],
    kspace: &[[f32; 2]],
    coil_maps: &[[f32; 2]],
    n_coils: u32,
) -> Result<Vec<[f64; 2]>, Error> {
    if vox_pos.is_empty() {
        return Ok(Vec::new());
    }
    let nc = n_coils as usize;
    if nc == 0
        || kspace.len() < k_weight.len().saturating_mul(nc)
        || coil_maps.len() < vox_pos.len().saturating_mul(nc)
    {
        return Err(Kind::Usage.error("invalid buffer dimensions for Metal recon adjoint"));
    }
    let n_voxels = u32::try_from(vox_pos.len())
        .map_err(|_| Kind::Usage.error("too many voxels for Metal recon adjoint"))?;
    let n_samples = u32::try_from(k_weight.len())
        .map_err(|_| Kind::Usage.error("too many samples for Metal recon adjoint"))?;
    let params = ReconGpuParamsC { n_voxels, n_samples, n_coils, _pad: 0 };
    let mut out = vec![[0.0_f32; 2]; vox_pos.len()];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_recon_adjoint_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            &params,
            vox_pos.as_ptr(),
            std::mem::size_of_val(vox_pos),
            k_weight.as_ptr(),
            std::mem::size_of_val(k_weight),
            kspace.as_ptr(),
            std::mem::size_of_val(kspace),
            coil_maps.as_ptr(),
            std::mem::size_of_val(coil_maps),
            out.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal recon adjoint: {reason}")));
    }
    Ok(out.into_iter().map(|v| [f64::from(v[0]), f64::from(v[1])]).collect())
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn recon_adjoint_gpu(
    _vox_pos: &[[f32; 4]],
    _k_weight: &[[f32; 4]],
    _kspace: &[[f32; 2]],
    _coil_maps: &[[f32; 2]],
    _n_coils: u32,
) -> Result<Vec<[f64; 2]>, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU recon"))
}

// ============================================================================
// 15. 3D MC Diffusion + Velocity-Field Flow Advection on Metal GPU
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct McFlowGpuParamsC {
    pub n_walkers: u32,
    pub n_steps: u32,
    pub geom_kind: u32,
    pub flow_kind: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub dt_s: f32,
    pub sigma: f32,
    pub geom_param: f32,
    pub step_keep: f32,
    pub surf_keep: f32,
    pub gamma_rad_s_t: f32,
    pub flow_a: [f32; 4],
    pub flow_dir: [f32; 4],
}

/// 3D Monte-Carlo diffusion with velocity-field flow advection on Apple Silicon Metal GPU.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn mc_walk_flow_gpu(
    params: &McFlowGpuParamsC,
    grad_wave: &[[f32; 4]],
) -> Result<Vec<[f32; 4]>, Error> {
    if params.n_walkers == 0 {
        return Ok(Vec::new());
    }
    if (params.n_steps as usize) > grad_wave.len() {
        return Err(Kind::Usage.error("Metal MC flow grad_wave shorter than n_steps"));
    }
    let mut out = vec![[0.0_f32; 4]; params.n_walkers as usize];
    let mut msg = [0 as c_char; 1024];
    let status = unsafe {
        vlab_mc_walk_flow_gpu(
            SOLVER_SHADER.as_ptr(),
            SOLVER_SHADER.len(),
            params,
            grad_wave.as_ptr(),
            std::mem::size_of_val(grad_wave),
            out.as_mut_ptr().cast::<f32>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal MC flow: {reason}")));
    }
    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn mc_walk_flow_gpu(
    _params: &McFlowGpuParamsC,
    _grad_wave: &[[f32; 4]],
) -> Result<Vec<[f32; 4]>, Error> {
    Err(Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU MC flow"))
}

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod metal_extended_tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn metal_cest_multipool_shows_amide_z_spectrum_dip_at_plus_3_5_ppm() {
        let gamma = (42.577_478_518e6_f64 * TAU) as f32;
        let amide_hz = (3.5 * 42.577_478_518_f64 * 7.0) as f32; // ~1043 Hz at 7T
        let pools = [
            CestPoolGpuC {
                r1: 0.5,
                r2: 14.0,
                dw_hz: 0.0,
                m0: 1.0,
                k_to_water: 0.0,
                k_from_water: 0.0,
                _pad0: 0.0,
                _pad1: 0.0,
            },
            CestPoolGpuC {
                r1: 1.0,
                r2: 100.0,
                dw_hz: amide_hz,
                m0: 0.005,
                k_to_water: 30.0,
                k_from_water: 0.15,
                _pad0: 0.0,
                _pad1: 0.0,
            },
        ];
        // 1 s CW saturation at 2 uT
        let rf_b1 = vec![[2.0e-6_f32, 0.0]; 1000];
        let events =
            [CestEventGpuC { kind: 1, u0: 0, u1: 1000, _pad: 0, a: [1e-3, 0.0, 0.0, 0.0] }];
        let cells = [
            CestCellGpuC { b1_scale: 1.0, b0_hz: 0.0, rf_freq_hz: amide_hz, _pad: 0.0 },
            CestCellGpuC { b1_scale: 1.0, b0_hz: 0.0, rf_freq_hz: -amide_hz, _pad: 0.0 },
        ];
        let params = CestGpuParamsC {
            n_cells: 2,
            n_pools: 2,
            n_events: 1,
            sub_steps: 2,
            gamma_rad_s_t: gamma,
        };
        let res = cest_multipool_gpu(&params, &pools, &events, &rf_b1, &cells).expect("Metal CEST");
        // MTR_asym = Mz(-dw) - Mz(+dw) > 0 at amide resonance!
        let mtr_asym = res[1][2] - res[0][2];
        assert!(
            mtr_asym > 0.02,
            "expected positive CEST MTR_asym at +3.5 ppm (mz+={:.4}, mz-={:.4}, asym={:.4})",
            res[0][2],
            res[1][2],
            mtr_asym
        );

        // Verify PulseqB0Hz sign consistency between RF and free precession:
        // a +200 Hz B0 shift must shift the Z-spectrum by +200 Hz so both Mz(b0 + amide) == ref_Mz(+amide)
        // AND Mz(b0 - amide) == ref_Mz(-amide) (preserving MTR_asym identically!).
        let shifted_cells = [
            CestCellGpuC { b1_scale: 1.0, b0_hz: 200.0, rf_freq_hz: 200.0 + amide_hz, _pad: 0.0 },
            CestCellGpuC { b1_scale: 1.0, b0_hz: 200.0, rf_freq_hz: 200.0 - amide_hz, _pad: 0.0 },
        ];
        let shifted_params = CestGpuParamsC { n_cells: 2, ..params };
        let sres = cest_multipool_gpu(&shifted_params, &pools, &events, &rf_b1, &shifted_cells)
            .expect("Metal CEST B0-shifted");
        let shifted_asym = sres[1][2] - sres[0][2];
        assert!(
            (sres[0][2] - res[0][2]).abs() < 1e-4
                && (sres[1][2] - res[1][2]).abs() < 1e-4
                && (shifted_asym - mtr_asym).abs() < 1e-4,
            "B0 shift must translate CEST Z-spectrum by +B0 (shifted={:.4}/{:.4}, ref={:.4}/{:.4})",
            sres[0][2],
            sres[1][2],
            res[0][2],
            res[1][2]
        );
    }

    #[test]
    fn metal_signal_batch_and_recon_adjoint_and_mc_flow_match_analytical() {
        let gamma_hz = 42.577_478_518e6_f64;
        let gamma_rad = (gamma_hz * TAU) as f32;
        // 1. Signal batch: 90-deg excitation (+x -> M_y = +1 -> S = Mx - i My = -i) followed by
        //    free precession at PulseqB0Hz = +125 Hz for 2 ms (quarter turn -> phi = +pi/2,
        //    so M rotates from +y to -x -> S = -1 + 0i). Tests BOTH magnitude AND signed phase!
        let dt = 1e-5_f32;
        let b1_90 = (std::f64::consts::FRAC_PI_2 / (TAU * gamma_hz * dt as f64)) as f32;
        let rf_b1 = vec![[b1_90, 0.0]];
        let events = [
            GpuEventC { kind: 1, u0: 0, u1: 1, u2: 0, a: [dt, 0.0, 0.0, 0.0], b: [0.0; 4] },
            GpuEventC { kind: 0, u0: 0, u1: 0, u2: 0, a: [0.0, 0.0, 0.0, 2e-3], b: [0.0; 4] },
            GpuEventC { kind: 2, u0: 0, u1: 0, u2: 0, a: [1.0, 0.0, 0.0, 0.0], b: [0.0; 4] },
        ];
        let cells = [
            SignalCellGpuC { relax_b1_b0: [1e-6, 1e-6, 1.0, 0.0], mt_params: [0.0; 4] },
            SignalCellGpuC { relax_b1_b0: [1e-6, 1e-6, 1.0, 125.0], mt_params: [0.0; 4] },
            SignalCellGpuC { relax_b1_b0: [1e-6, 1e-6, 0.5, 0.0], mt_params: [0.0; 4] },
        ];
        let spins = vec![[0.0_f32; 4]; 64];
        let params = SignalBatchParamsC {
            n_cells: 3,
            spins_per_cell: 64,
            n_events: 3,
            n_readouts: 1,
            rounds: 1,
            gamma_rad_s_t: gamma_rad,
        };
        let sig =
            signal_batch_gpu(&params, &cells, &spins, &events, &rf_b1, &[]).expect("Metal signal");
        // On-resonance 90-deg +x pulse: M_y = +1 -> S = Mx - i My = (0, -1).
        assert!(
            sig[0][0].abs() < 1e-3 && (sig[0][1] + 1.0).abs() < 1e-3,
            "on-res 90-deg signed signal={:?}",
            sig[0]
        );
        // +125 Hz for 2 ms = +0.25 turn: M rotates +y -> -x -> S = (-1, +4*125*dt) including exact
        // off-resonance rotation during the 10 us pulse (`+0.00500`). Flipping sign gives (+1, ...).
        let expected_im = 4.0 * 125.0 * (dt as f64);
        assert!(
            (sig[1][0] + 1.0).abs() < 2e-4 && (sig[1][1] - expected_im).abs() < 2e-4,
            "+125Hz quarter-turn signed signal={:?} (expected -1, +{expected_im:.5})",
            sig[1]
        );
        let mxy2 = sig[2][0].hypot(sig[2][1]);
        assert!((mxy2 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3, "45-deg signal mxy={mxy2}");

        // Adversarial bounds checks must refuse out-of-bounds descriptors without touching GPU.
        let bad_events =
            [GpuEventC { kind: 1, u0: 0, u1: 99, u2: 0, a: [dt, 0.0, 0.0, 0.0], b: [0.0; 4] }];
        assert!(signal_batch_gpu(&params, &cells, &spins, &bad_events, &rf_b1, &[]).is_err());

        // 2. Multi-coil (2 complex coils) adjoint recon: exact point-source recovery on 4x4 grid
        let n = 4usize;
        let fov = 0.04_f32;
        let mut vox_pos = Vec::new();
        for iy in 0..n {
            for ix in 0..n {
                vox_pos.push([
                    ((ix as f32) - 2.0) * (fov / n as f32),
                    ((iy as f32) - 2.0) * (fov / n as f32),
                    0.0,
                    0.0,
                ]);
            }
        }
        let target_v = 2 * n + 1;
        let tp = vox_pos[target_v];
        let mut coils = vec![[0.0_f32; 2]; 2 * n * n];
        for v in 0..n * n {
            coils[v] = [0.8, 0.6]; // coil 0
            coils[n * n + v] = [-0.6, 0.8]; // coil 1
        }
        let mut kw = Vec::new();
        let mut ks = Vec::new();
        let dcf = 1.0_f32 / (n * n) as f32;
        for ky in -2..2 {
            for kx in -2..2 {
                let kxv = kx as f32 / fov;
                let kyv = ky as f32 / fov;
                kw.push([kxv, kyv, 0.0, dcf]);
                let ph = -std::f32::consts::TAU * (kxv * tp[0] + kyv * tp[1]);
                let (sn, cs) = ph.sin_cos();
                for c in 0..2 {
                    let s = coils[c * n * n + target_v];
                    ks.push([s[0] * cs - s[1] * sn, s[0] * sn + s[1] * cs]);
                }
            }
        }
        let img = recon_adjoint_gpu(&vox_pos, &kw, &ks, &coils, 2).expect("Metal multi-coil recon");
        assert!((img[target_v][0] - 1.0).abs() < 1e-4, "adjoint point-source={:?}", img[target_v]);
        assert!(img[target_v][1].abs() < 1e-4, "adjoint imag={:?}", img[target_v]);
        assert!(img[0][0].hypot(img[0][1]) < 1e-4, "adjoint sidelobe={:?}", img[0]);
        assert!(recon_adjoint_gpu(&vox_pos, &kw, &ks[..2], &coils, 2).is_err());

        // 3. MC flow: bipolar velocity-encoding gradient on uniform plug flow v_x = 0.1 m/s
        //    + closed-sphere specular reflection confinement check
        let g = 0.01_f32; // 10 mT/m
        let dt_mc = 1e-4_f32;
        let half_steps = 50usize; // T = 5 ms
        let mut gwave = vec![[0.0_f32; 4]; 2 * half_steps];
        for slot in &mut gwave[..half_steps] {
            *slot = [g, 0.0, 0.0, 0.0];
        }
        for slot in &mut gwave[half_steps..] {
            *slot = [-g, 0.0, 0.0, 0.0];
        }
        let v_x = 0.1_f32;
        let fparams = McFlowGpuParamsC {
            n_walkers: 128,
            n_steps: (2 * half_steps) as u32,
            geom_kind: 0,
            flow_kind: 1,
            seed_lo: 1,
            seed_hi: 2,
            dt_s: dt_mc,
            sigma: 0.0, // pure plug flow
            geom_param: 1.0,
            step_keep: 1.0,
            surf_keep: 1.0,
            gamma_rad_s_t: gamma_rad,
            flow_a: [v_x, 0.0, 0.0, 0.0],
            flow_dir: [1.0, 0.0, 0.0, 0.0],
        };
        let stats = mc_walk_flow_gpu(&fparams, &gwave).expect("Metal MC flow");
        let t_lobe = half_steps as f64 * dt_mc as f64;
        // Bipolar +G on [0, T], -G on [T, 2T]: int G(t) v t dt = -G v T^2
        let expected_phi = -(gamma_hz * TAU) * (g as f64) * (v_x as f64) * t_lobe * t_lobe;
        let got_phi = stats[0][2] as f64;
        assert!(
            (got_phi - expected_phi).abs() < 1e-2,
            "Metal MC bipolar flow phase got={got_phi:.5} expected={expected_phi:.5}"
        );
        // Closed sphere with large diffusion step: every walker stays strictly inside 2*R diameter.
        let r_sph = 5e-6_f32;
        let sph_params = McFlowGpuParamsC {
            geom_kind: 2,
            flow_kind: 0,
            sigma: 3e-6,
            geom_param: r_sph,
            ..fparams
        };
        let sph_stats = mc_walk_flow_gpu(&sph_params, &gwave).expect("Metal MC sphere");
        let max_msd = sph_stats.iter().map(|s| s[3]).fold(0.0_f32, f32::max);
        assert!(
            max_msd <= 4.0 * r_sph * r_sph * 1.001,
            "walkers must stay confined inside sphere (max_msd={max_msd:e}, 4R^2={:e})",
            4.0 * r_sph * r_sph
        );
        assert!(mc_walk_flow_gpu(&fparams, &gwave[..5]).is_err());
    }
}
