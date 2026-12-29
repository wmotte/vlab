use rayon::prelude::*;
use std::{ffi::c_char, mem::size_of, slice};
use vlab_autodiff::{
    Objective, PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel,
    bloch::{REST6, pulse_forward},
};
use vlab_hardware::vop::VopModel;
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::PulseqB0Hz;
use vlab_primitives::pulse::Rf;

use super::{FfiTissue, check_disjoint, checked_len, guard_ffi, optional_cstr};

/// Request descriptor for `vlab_ffi_ptx_excite`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiPtxExciteReq {
    pub n: usize,
    pub samples: usize,
    pub channels: usize,
    pub dt_s: f64,
    pub tissue: *const FfiTissue,
    pub xyz_m: *const f64,
    pub b0_hz: *const f64,
    pub hz_per_volt: *const f64,
    pub volts: *const f64,
    pub grad_t_m: *const f64,
    pub use_metal: u8,
    pub out_states: *mut f64,
}

/// Zero-copy 3D multi-channel pTx Bloch / 2-pool MT excitation across `n` voxels.
/// Uses Apple Metal GPU when `use_metal != 0` and built with `--features metal` (1-pool).
///
/// # Safety
/// `req` and all non-null pointers inside `req` must reference valid C-contiguous memory for their
/// declared lengths, and `out_states` must not alias any input buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_ptx_excite(
    req: *const FfiPtxExciteReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() {
            return Err(Kind::Usage.error("null request in vlab_ffi_ptx_excite"));
        }
        let r = unsafe { *req };
        let (n, samples, channels, dt_s) = (r.n, r.samples, r.channels, r.dt_s);
        if n == 0
            || samples == 0
            || channels == 0
            || channels > 16
            || !dt_s.is_finite()
            || dt_s <= 0.0
        {
            return Err(Kind::Usage.error("invalid dimensions or dt_s in vlab_ffi_ptx_excite"));
        }
        if r.tissue.is_null()
            || r.xyz_m.is_null()
            || r.b0_hz.is_null()
            || r.hz_per_volt.is_null()
            || r.volts.is_null()
            || r.out_states.is_null()
        {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_ptx_excite"));
        }
        let xyz_len = checked_len(&[n, 3], size_of::<f64>(), "xyz_m")?;
        let sens_len = checked_len(&[n, channels, 2], size_of::<f64>(), "hz_per_volt")?;
        let drv_len = checked_len(&[samples, channels, 2], size_of::<f64>(), "volts")?;
        let out_len = checked_len(&[n, 6], size_of::<f64>(), "out_states")?;
        let g_len = if r.grad_t_m.is_null() {
            0
        } else {
            checked_len(&[samples, 3], size_of::<f64>(), "grad_t_m")?
        };
        let out_bytes = out_len * size_of::<f64>();
        for (ptr, len) in [
            (r.xyz_m, xyz_len),
            (r.b0_hz, n),
            (r.hz_per_volt, sens_len),
            (r.volts, drv_len),
            (r.grad_t_m, g_len),
        ] {
            if !ptr.is_null() {
                check_disjoint(
                    r.out_states.cast(),
                    out_bytes,
                    ptr.cast(),
                    len * size_of::<f64>(),
                    "vlab_ffi_ptx_excite",
                )?;
            }
        }
        let ft = unsafe { *r.tissue };
        let (pools, _, ls) = ft.to_two_pool()?;
        let xyz = unsafe { slice::from_raw_parts(r.xyz_m, xyz_len) };
        let b0 = unsafe { slice::from_raw_parts(r.b0_hz, n) };
        let sens = unsafe { slice::from_raw_parts(r.hz_per_volt, sens_len) };
        let drv = unsafe { slice::from_raw_parts(r.volts, drv_len) };
        let grad_opt = if r.grad_t_m.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(r.grad_t_m, g_len) })
        };
        let out = unsafe { slice::from_raw_parts_mut(r.out_states, out_len) };

        if !xyz.iter().chain(b0).chain(sens).chain(drv).all(|v| v.is_finite())
            || grad_opt.is_some_and(|g| !g.iter().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error("nonfinite input in vlab_ffi_ptx_excite"));
        }

        if r.use_metal != 0 {
            if pools.has_bound() {
                return Err(Kind::Refused
                    .error("Metal pTx kernel supports 1-pool water (bound_fraction == 0)"));
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                let xyz_v: Vec<Vec3> = xyz.as_chunks::<3>().0.to_vec();
                let sens_c: Vec<[f64; 2]> = sens.as_chunks::<2>().0.to_vec();
                let drv_c: Vec<[f64; 2]> = drv.as_chunks::<2>().0.to_vec();
                let g_v: Option<Vec<Vec3>> = grad_opt.map(|g| g.as_chunks::<3>().0.to_vec());
                let states = vlab_solvers::trajectory::metal::ptx_excite_gpu(
                    &vlab_solvers::trajectory::metal::MetalPtxArgs {
                        xyz: &xyz_v,
                        b0_hz: b0,
                        hz_per_volt: &sens_c,
                        volts: &drv_c,
                        channels,
                        samples,
                        dt_s,
                        grad_t_m: g_v.as_deref(),
                        b0_eddy_hz: None,
                        t1_s: ft.t1_s,
                        t2_s: ft.t2_s,
                    },
                )?;
                for (i, st) in states.iter().enumerate() {
                    for (dst, &v) in out[6 * i..6 * (i + 1)].iter_mut().zip(st) {
                        *dst = v * ft.m0;
                    }
                }
                return Ok(());
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                return Err(
                    Kind::Refused.error("Metal GPU requires macOS build with --features metal")
                );
            }
        }

        let inv_gamma = 1.0 / GAMMA_HZ_PER_T;
        out.par_chunks_exact_mut(6).enumerate().for_each_init(
            || vec![(0.0, 0.0); samples],
            |b1_buf, (i, dst)| {
                let sbase = i * channels * 2;
                for (j, slot) in b1_buf.iter_mut().enumerate().take(samples) {
                    let dbase = j * channels * 2;
                    let (mut bx, mut by) = (0.0, 0.0);
                    for c in 0..channels {
                        let (sr, si) = (sens[sbase + 2 * c], sens[sbase + 2 * c + 1]);
                        let (vr, vi) = (drv[dbase + 2 * c], drv[dbase + 2 * c + 1]);
                        bx += sr * vr - si * vi;
                        by += sr * vi + si * vr;
                    }
                    *slot = (bx * inv_gamma, by * inv_gamma);
                }
                let rf = Rf { dt: dt_s, b1: std::mem::take(b1_buf) };
                let pos = [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]];
                let off = |j: usize| {
                    let gs = grad_opt.map_or(0.0, |g| {
                        (g[3 * j] * pos[0] + g[3 * j + 1] * pos[1] + g[3 * j + 2] * pos[2])
                            * GAMMA_HZ_PER_T
                    });
                    PulseqB0Hz(b0[i] + gs).to_bloch().hz()
                };
                let st = pulse_forward(&pools, ls, REST6, &rf, 1.0, off, None);
                *b1_buf = rf.b1;
                for (slot, v) in dst.iter_mut().zip(st) {
                    *slot = v * ft.m0;
                }
            },
        );
        Ok(())
    })
}

/// Request descriptor for `vlab_ffi_ptx_eval`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiPtxEvalReq {
    pub n: usize,
    pub samples: usize,
    pub channels: usize,
    pub dt_s: f64,
    pub tissue: *const FfiTissue,
    pub xyz_m: *const f64,
    pub b0_hz: *const f64,
    pub hz_per_volt: *const f64,
    pub weights: *const f64,
    pub target_flip_deg: *const f64,
    pub volts: *const f64,
    pub grad_t_m: *const f64,
    pub objective_kind: u32,
    pub penalties_json: *const c_char,
    pub vops_json: *const c_char,
    pub out_loss: *mut f64,
    pub out_grad_volts: *mut f64,
}

/// The problem that a request describes, and the number of values in its drive.
///
/// # Safety
/// The arrays of `r` must be valid for the lengths that `n`, `channels` and `samples` imply; only
/// `grad_t_m`, `penalties_json` and `vops_json` may be null.
unsafe fn read_problem(r: &FfiPtxEvalReq) -> Result<(PtxPulseProblem, usize), Error> {
    let xyz_len = checked_len(&[r.n, 3], size_of::<f64>(), "xyz_m")?;
    let sens_len = checked_len(&[r.n, r.channels, 2], size_of::<f64>(), "hz_per_volt")?;
    let drv_len = checked_len(&[r.samples, r.channels, 2], size_of::<f64>(), "volts")?;
    let ft = unsafe { *r.tissue };
    let (pools, _, ls) = ft.to_two_pool()?;
    let xyz = unsafe { slice::from_raw_parts(r.xyz_m, xyz_len) };
    let b0 = unsafe { slice::from_raw_parts(r.b0_hz, r.n) };
    let sens = unsafe { slice::from_raw_parts(r.hz_per_volt, sens_len) };
    let ws = unsafe { slice::from_raw_parts(r.weights, r.n) };
    let flips = unsafe { slice::from_raw_parts(r.target_flip_deg, r.n) };
    let g_fixed: Option<Vec<Vec3>> = if r.grad_t_m.is_null() {
        None
    } else {
        let g_len = checked_len(&[r.samples, 3], size_of::<f64>(), "grad_t_m")?;
        let gs = unsafe { slice::from_raw_parts(r.grad_t_m, g_len) };
        Some(gs.as_chunks::<3>().0.to_vec())
    };
    let obj = match r.objective_kind {
        0 => PtxObjective::MagnitudeFlip,
        1 => PtxObjective::Inversion,
        _ => {
            return Err(
                Kind::Usage.error("objective_kind must be 0 (MagnitudeFlip) or 1 (Inversion)")
            );
        }
    };
    let penalties: PtxPenalties = match optional_cstr(r.penalties_json)? {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| Kind::Usage.error(format!("invalid penalties_json: {e}")))?,
        None => PtxPenalties::default(),
    };
    let vop_model: Option<VopModel> = match optional_cstr(r.vops_json)? {
        Some(s) => Some(
            serde_json::from_str(s)
                .map_err(|e| Kind::Usage.error(format!("invalid vops_json: {e}")))?,
        ),
        None => None,
    };
    let voxels: Vec<PtxVoxel> = (0..r.n)
        .map(|i| PtxVoxel {
            xyz_m: [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]],
            b0_hz: b0[i],
            hz_per_volt: (0..r.channels)
                .map(|c| {
                    let base = i * r.channels * 2 + 2 * c;
                    [sens[base], sens[base + 1]]
                })
                .collect(),
            weight: ws[i],
            target_flip_deg: flips[i],
            target_state: [0.0, 1.0, 0.0],
        })
        .collect();
    let prob = PtxPulseProblem::new(PtxConfig {
        tissue: pools,
        lineshape: ls,
        initial: REST6,
        channels: r.channels,
        samples: r.samples,
        dt_s: r.dt_s,
        voxels,
        objective: obj,
        penalties,
        fixed_gradient_t_m: g_fixed,
        optimize_gradient: false,
        vop_model: vop_model.as_ref(),
    })?;
    Ok((prob, drv_len))
}

/// Zero-copy reverse-mode autodiff evaluation (loss + exact gradient) for multi-channel pTx pulses.
///
/// # Safety
/// `req` and all non-null pointers inside `req` must reference valid C-contiguous memory for their
/// declared lengths, and outputs must not alias inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_ptx_eval(
    req: *const FfiPtxEvalReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() {
            return Err(Kind::Usage.error("null request in vlab_ffi_ptx_eval"));
        }
        let r = unsafe { *req };
        if r.n == 0
            || r.samples == 0
            || r.channels == 0
            || r.channels > 16
            || !r.dt_s.is_finite()
            || r.dt_s <= 0.0
        {
            return Err(Kind::Usage.error("invalid dimensions or dt_s in vlab_ffi_ptx_eval"));
        }
        if r.tissue.is_null()
            || r.xyz_m.is_null()
            || r.b0_hz.is_null()
            || r.hz_per_volt.is_null()
            || r.weights.is_null()
            || r.target_flip_deg.is_null()
            || r.volts.is_null()
            || r.out_loss.is_null()
            || r.out_grad_volts.is_null()
        {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_ptx_eval"));
        }
        // SAFETY: the pointers were checked above; the caller vouches for the lengths.
        let (prob, drv_len) = unsafe { read_problem(&r) }?;
        let x_rf = unsafe { slice::from_raw_parts(r.volts, drv_len) };
        let ev = prob.evaluate(x_rf)?;
        if ev.grad.len() != drv_len {
            return Err(Kind::Refused.error("internal pTx gradient length mismatch"));
        }
        let grad_bytes = drv_len
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Kind::Usage.error("out_grad_volts byte length overflow"))?;
        check_disjoint(
            r.out_loss.cast(),
            size_of::<f64>(),
            r.out_grad_volts.cast(),
            grad_bytes,
            "vlab_ffi_ptx_eval",
        )?;
        unsafe {
            *r.out_loss = ev.loss;
            let dst = slice::from_raw_parts_mut(r.out_grad_volts, drv_len);
            dst.copy_from_slice(&ev.grad);
        }
        Ok(())
    })
}

/// Opaque handle holding a pre-parsed, pre-validated `PtxPulseProblem` (avoids re-parsing VOPs,
/// penalties JSON and rebuilding voxels on every optimizer iteration).
pub struct FfiPtxProblemHandle {
    prob: PtxPulseProblem,
    drv_len: usize,
}

/// Construct a reusable stateful `FfiPtxProblemHandle` from `FfiPtxEvalReq` (ignoring `volts`,
/// `out_loss`, `out_grad_volts`). Free with [`vlab_ffi_ptx_problem_free`].
///
/// # Safety
/// `req` and `out_handle` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_ptx_problem_new(
    req: *const FfiPtxEvalReq,
    out_handle: *mut *mut FfiPtxProblemHandle,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() || out_handle.is_null() {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_ptx_problem_new"));
        }
        let r = unsafe { *req };
        if r.n == 0
            || r.samples == 0
            || r.channels == 0
            || r.channels > 16
            || !r.dt_s.is_finite()
            || r.dt_s <= 0.0
            || r.tissue.is_null()
            || r.xyz_m.is_null()
            || r.b0_hz.is_null()
            || r.hz_per_volt.is_null()
            || r.weights.is_null()
            || r.target_flip_deg.is_null()
        {
            return Err(Kind::Usage.error("invalid arguments in vlab_ffi_ptx_problem_new"));
        }
        // SAFETY: the pointers were checked above; the caller vouches for the lengths.
        let (prob, drv_len) = unsafe { read_problem(&r) }?;
        let handle = Box::new(FfiPtxProblemHandle { prob, drv_len });
        unsafe {
            *out_handle = Box::into_raw(handle);
        }
        Ok(())
    })
}

/// Evaluate loss and gradient on a pre-built `FfiPtxProblemHandle` (zero JSON/VOP/voxel overhead).
///
/// # Safety
/// `handle` must come from [`vlab_ffi_ptx_problem_new`] and not yet be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_ptx_problem_eval(
    handle: *const FfiPtxProblemHandle,
    volts: *const f64,
    out_loss: *mut f64,
    out_grad_volts: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let h = unsafe { handle.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null handle in vlab_ffi_ptx_problem_eval"))?;
        if volts.is_null() || out_loss.is_null() || out_grad_volts.is_null() {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_ptx_problem_eval"));
        }
        let x_rf = unsafe { slice::from_raw_parts(volts, h.drv_len) };
        let ev = h.prob.evaluate(x_rf)?;
        if ev.grad.len() != h.drv_len {
            return Err(Kind::Refused.error("internal pTx gradient length mismatch"));
        }
        let grad_bytes = h.drv_len * size_of::<f64>();
        check_disjoint(
            out_loss.cast(),
            size_of::<f64>(),
            out_grad_volts.cast(),
            grad_bytes,
            "vlab_ffi_ptx_problem_eval",
        )?;
        unsafe {
            *out_loss = ev.loss;
            slice::from_raw_parts_mut(out_grad_volts, h.drv_len).copy_from_slice(&ev.grad);
        }
        Ok(())
    })
}

/// Free a handle created by [`vlab_ffi_ptx_problem_new`]. Null is a no-op.
///
/// # Safety
/// Must be called at most once per handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_ptx_problem_free(handle: *mut FfiPtxProblemHandle) {
    if !handle.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}
