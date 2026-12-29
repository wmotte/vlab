use rayon::prelude::*;
use std::{ffi::c_char, mem::size_of, slice};
use vlab_primitives::error::Kind;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq;
use vlab_solvers::{measure, signal};

use super::{FfiTissue, check_disjoint, checked_len, guard_ffi, optional_cstr};

/// Request descriptor for `vlab_ffi_signal_table`: zero-copy multi-field Bloch/MT signal table
/// directly from an in-memory Pulseq `.seq` string without subprocesses or JSON.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiSignalTableReq {
    pub seq_text: *const c_char,
    pub field_t: f64,
    pub tissue: *const FfiTissue,
    pub n_fields: usize,
    pub b1: *const f64,
    pub b0_hz: *const f64,
    /// `0` = steady state; `> 0` = fixed cycle count from equilibrium.
    pub cycles: usize,
    /// Output capacity in readouts per field (`0` with null output buffers queries `out_readouts`).
    pub out_readout_capacity: usize,
    pub out_readouts: *mut usize,
    /// `[n_fields * out_readouts * 2]` interleaved `[re, im]` transverse signal scaled by `m0`.
    pub out_transverse: *mut f64,
}

/// Zero-copy parallel Bloch / two-pool MT signal evaluation over `(b1, b0_hz)` field pairs.
///
/// # Safety
/// `req` and all non-null pointers must reference valid C-contiguous memory for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_signal_table(
    req: *const FfiSignalTableReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let r = unsafe { req.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null request in vlab_ffi_signal_table"))?;
        let text = optional_cstr(r.seq_text)?
            .ok_or_else(|| Kind::Usage.error("empty seq_text in vlab_ffi_signal_table"))?;
        if r.tissue.is_null()
            || r.out_readouts.is_null()
            || !r.field_t.is_finite()
            || r.field_t <= 0.0
        {
            return Err(Kind::Usage.error("invalid scalar arguments in vlab_ffi_signal_table"));
        }
        let ft = unsafe { *r.tissue };
        let (pools, _, lineshape) = ft.to_two_pool()?;
        let t = Tissue { m0: ft.m0, t1: ft.t1_s, t2: ft.t2_s, t2star: ft.t2star_s, pools };
        let sequence = seq::parse(text, r.field_t)?;
        let program = signal::Program::new(&sequence)?;
        let n_readouts = program.readouts.len();
        unsafe {
            *r.out_readouts = n_readouts;
        }
        if r.out_readout_capacity == 0 && r.out_transverse.is_null() {
            return Ok(());
        }
        if r.n_fields == 0 || r.b1.is_null() || r.b0_hz.is_null() || r.out_transverse.is_null() {
            return Err(Kind::Usage.error("null array pointer in vlab_ffi_signal_table"));
        }
        if r.out_readout_capacity < n_readouts {
            return Err(Kind::Usage.error(format!(
                "out_readout_capacity too small: need {n_readouts}, got {}",
                r.out_readout_capacity
            )));
        }
        let b1 = unsafe { slice::from_raw_parts(r.b1, r.n_fields) };
        let b0 = unsafe { slice::from_raw_parts(r.b0_hz, r.n_fields) };
        if !b1.iter().all(|v| v.is_finite() && *v >= 0.0) || !b0.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("b1 and b0_hz must be finite (b1 >= 0)"));
        }
        let out_len =
            checked_len(&[r.n_fields, n_readouts, 2], size_of::<f64>(), "out_transverse")?;
        let out_bytes = out_len
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Kind::Usage.error("out_transverse byte overflow"))?;
        check_disjoint(
            r.b1.cast(),
            r.n_fields * size_of::<f64>(),
            r.out_transverse.cast(),
            out_bytes,
            "vlab_ffi_signal_table",
        )?;
        check_disjoint(
            r.b0_hz.cast(),
            r.n_fields * size_of::<f64>(),
            r.out_transverse.cast(),
            out_bytes,
            "vlab_ffi_signal_table",
        )?;

        let cycles = if r.cycles == 0 { None } else { Some(r.cycles) };
        let results: Vec<Vec<(f64, f64)>> = (0..r.n_fields)
            .into_par_iter()
            .map(|i| {
                let set = signal::Settings {
                    b1: b1[i],
                    b0: b0[i],
                    cycles,
                    lineshape,
                    ..Default::default()
                };
                let m = measure::measure(&program, &t, &set, None)?;
                Ok(m.signal.transverse)
            })
            .collect::<Result<_, vlab_primitives::error::Error>>()?;

        let out = unsafe { slice::from_raw_parts_mut(r.out_transverse, out_len) };
        for (i, row) in results.iter().enumerate() {
            let base = i * n_readouts * 2;
            for (j, &(re, im)) in row.iter().enumerate() {
                out[base + 2 * j] = re * t.m0;
                out[base + 2 * j + 1] = im * t.m0;
            }
        }
        Ok(())
    })
}
