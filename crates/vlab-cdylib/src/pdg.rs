use std::{ffi::c_char, mem::size_of, slice};
use vlab_primitives::error::Kind;
use vlab_pulseq::seq;
use vlab_solvers::pdg::{self, PdgSettings};

use super::{FfiTissue, check_disjoint, checked_len, guard_ffi, optional_cstr};

/// Request descriptor for `vlab_ffi_pdg_seq`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiPdgReq {
    pub seq_text: *const c_char,
    pub field_t: f64,
    pub tissue: *const FfiTissue,
    pub b1: f64,
    pub b0_hz: f64,
    pub cycles: usize,
    pub diffusion_m2_s: f64,
    /// Zero refines until the estimated error is small enough.
    pub slice_samples: usize,
    pub out_capacity: usize,
    pub out_len: *mut usize,
    pub out_transverse: *mut f64,
    pub out_longitudinal: *mut f64,
}

/// Zero-copy PDG simulation directly from an in-memory Pulseq `.seq` string.
///
/// # Safety
/// `req` and its pointers must be valid; `seq_text` must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_seq(
    req: *const FfiPdgReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe { vlab_ffi_pdg_seq_voigt(req, 0., std::ptr::null_mut(), err_buf, err_len) }
}

/// Additional Gaussian spread in rad/s.
///
/// # Safety
/// Same request and pointer requirements as [`vlab_ffi_pdg_seq`].
/// If present, line_error must point to a separate writable double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_seq_voigt(
    req: *const FfiPdgReq,
    sigma: f64,
    line_error: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() {
            return Err(Kind::Usage.error("null request in vlab_ffi_pdg_seq"));
        }
        let r = unsafe { *req };
        let Some(text) = optional_cstr(r.seq_text)? else {
            return Err(Kind::Usage.error("empty seq_text in vlab_ffi_pdg_seq"));
        };
        if r.tissue.is_null() || r.out_len.is_null() {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_pdg_seq"));
        }
        if !r.field_t.is_finite()
            || r.field_t <= 0.0
            || !r.b1.is_finite()
            || r.b1 < 0.0
            || !r.b0_hz.is_finite()
            || !r.diffusion_m2_s.is_finite()
            || r.diffusion_m2_s < 0.0
        {
            return Err(Kind::Usage.error("invalid scalar parameters in vlab_ffi_pdg_seq"));
        }
        let ft = unsafe { *r.tissue };
        let (pools, r2_prime, lineshape) = ft.to_two_pool()?;
        // The file alone sets the number of readouts: a query or a buffer that is too small
        // gets its answer before the simulation, not after it.
        let prepared = pdg::Prepared::new(&seq::parse(text, r.field_t)?)?;
        let count = prepared.program().readouts.len();
        unsafe {
            *r.out_len = count;
        }
        if r.out_capacity == 0 && r.out_transverse.is_null() && r.out_longitudinal.is_null() {
            return Ok(());
        }
        if r.out_transverse.is_null() || r.out_longitudinal.is_null() {
            return Err(Kind::Usage.error(
                "out_transverse and out_longitudinal must both be non-null (or both null with out_capacity == 0 for a length query)",
            ));
        }
        if r.out_capacity < count {
            return Err(Kind::Usage.error(format!(
                "output buffer too small: need {count} readouts, got {}",
                r.out_capacity
            )));
        }
        let set = PdgSettings {
            lineshape,
            b1: r.b1,
            b0_hz: r.b0_hz,
            cycles: if r.cycles == 0 { None } else { Some(r.cycles) },
            diffusion_m2_s: r.diffusion_m2_s,
            r2_prime_gauss_per_s: sigma,
            slice_samples: Some(r.slice_samples).filter(|&n| n > 0),
            ..PdgSettings::default()
        };
        let res = prepared.simulate(&pools, r2_prime, &set)?;
        if !res.converged {
            return Err(Kind::Refused.error(format!(
                "no steady state after {} cycles; give a number of cycles",
                res.cycles_run
            )));
        }
        if !res.slices_resolved {
            return Err(Kind::Refused.error(format!(
                "{} sub-slabs leave an estimated error of {:.2e} M0; give more slice samples",
                res.slice_samples, res.slice_error
            )));
        }
        if let Some(out) = unsafe { line_error.as_mut() } {
            *out = res.line_error;
        }
        let td_len = checked_len(&[count, 2], size_of::<f64>(), "out_transverse")?;
        let td_bytes = td_len
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Kind::Usage.error("out_transverse byte length overflow"))?;
        let ld_bytes = count
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Kind::Usage.error("out_longitudinal byte length overflow"))?;
        check_disjoint(
            r.out_transverse.cast(),
            td_bytes,
            r.out_longitudinal.cast(),
            ld_bytes,
            "vlab_ffi_pdg_seq",
        )?;
        unsafe {
            let td = slice::from_raw_parts_mut(r.out_transverse, td_len);
            let ld = slice::from_raw_parts_mut(r.out_longitudinal, count);
            for (i, (&[re, im], &mz)) in res.transverse.iter().zip(&res.longitudinal).enumerate() {
                td[2 * i] = re * ft.m0;
                td[2 * i + 1] = im * ft.m0;
                ld[i] = mz * ft.m0;
            }
        }
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiPdgVjpReq {
    pub seq_text: *const c_char,
    pub field_t: f64,
    pub tissue: *const FfiTissue,
    pub b1: f64,
    pub b0_hz: f64,
    pub cycles: usize,
    pub diffusion_m2_s: f64,
    pub pulses: usize,
    pub readouts: usize,
    pub controls: *const [f64; 2],
    pub weights: *const [f64; 2],
    pub signal: *mut [f64; 2],
    pub gradient: *mut [f64; 2],
}

/// # Safety
/// Supply a NUL-terminated sequence, valid tissue and aligned pairs of doubles.
/// Controls and gradient have `pulses` pairs, weights and signal have `readouts`.
/// The outputs must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_rf_vjp(
    req: *const FfiPdgVjpReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let r = unsafe { req.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null PDG derivative request"))?;
        evaluate(None, r, None, 0., false, None, None)
    })
}

/// Extended request. The original RF-only ABI remains available.
#[repr(C)]
pub struct FfiPdgJointReq {
    pub rf: FfiPdgVjpReq,
    pub prune_tol: f64,
    pub slice_samples: usize,
    pub intervals: usize,
    pub free: *const [f64; 4],
    pub free_gradient: *mut [f64; 4],
}

/// # Safety
/// Same guarantees as `vlab_ffi_pdg_rf_vjp`. Optional free arrays must both be
/// null or hold `intervals` rows of four doubles. All outputs must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_vjp(
    req: *const FfiPdgJointReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let r = unsafe { req.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null PDG derivative request"))?;
        evaluate(None, &r.rf, Some(r), 0., false, None, None)
    })
}

/// # Safety
/// Supply a valid NUL-terminated sequence and three writable counts. When
/// non-null, rows points to capacity rows of six writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_layout(
    text: *const c_char,
    field: f64,
    counts: *mut usize,
    rows: *mut [f64; 6],
    capacity: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let raw = optional_cstr(text)?.ok_or_else(|| Kind::Usage.error("missing sequence"))?;
        if counts.is_null() || !field.is_finite() || field <= 0. {
            return Err(Kind::Usage.error("invalid PDG layout request"));
        }
        let prep = pdg::Prepared::new(&seq::parse(raw, field)?)?;
        let n = prep.intervals().count();
        let sizes = [prep.pulse_count(), prep.program().readouts.len(), n];
        unsafe {
            std::ptr::copy_nonoverlapping(sizes.as_ptr(), counts, 3);
        }
        if !rows.is_null() {
            if capacity < n {
                return Err(Kind::Usage.error("too few PDG layout rows"));
            }
            for (i, t) in prep.intervals().enumerate() {
                let [x, y, z] = t.moment;
                unsafe {
                    rows.add(i).write([t.block as f64, t.start_s, t.duration_s, x, y, z]);
                }
            }
        }
        Ok(())
    })
}

/// A reusable derivative tape. Concurrent backward calls share its scratch space.
pub struct FfiPdgPullback {
    inner: std::sync::Mutex<pdg::Pullback>,
    m0: f64,
    sizes: [usize; 3],
}

/// Apply a PDG control set. A non-null output handle defers the reverse pass.
///
/// # Safety
/// Same buffers as [`vlab_ffi_pdg_vjp`]. If supplied, the prepared handle must
/// remain live. A writable output handle must be freed once after the last use.
/// If present, line_error must point to a separate writable double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_apply(
    handle: *const FfiPdgPreparedHandle,
    req: *const FfiPdgJointReq,
    sigma: f64,
    resolve_gaussian: u8,
    save: *mut *mut FfiPdgPullback,
    line_error: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let r = unsafe { req.as_ref() }.ok_or_else(|| Kind::Usage.error("missing PDG request"))?;
        evaluate(
            unsafe { handle.as_ref() },
            &r.rf,
            Some(r),
            sigma,
            resolve_gaussian != 0,
            unsafe { save.as_mut() },
            unsafe { line_error.as_mut() },
        )
    })
}

/// # Safety
/// Keep the tape alive for the call. Supply weights and disjoint writable
/// gradient buffers of the lengths recorded in the request, as for [`vlab_ffi_pdg_vjp`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_backward(
    handle: *const FfiPdgPullback,
    req: *const FfiPdgJointReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let h =
            unsafe { handle.as_ref() }.ok_or_else(|| Kind::Usage.error("missing PDG pullback"))?;
        let e = unsafe { req.as_ref() }.ok_or_else(|| Kind::Usage.error("missing PDG request"))?;
        let r = &e.rf;
        if [r.pulses, r.readouts, e.intervals] != h.sizes
            || r.weights.is_null()
            || r.gradient.is_null()
            || (e.intervals > 0 && e.free_gradient.is_null())
        {
            return Err(Kind::Usage.error("invalid PDG pullback buffers"));
        }
        if e.intervals > 0 {
            check_disjoint(
                r.gradient.cast(),
                checked_len(&[r.pulses], size_of::<[f64; 2]>(), "PDG RF")? * size_of::<[f64; 2]>(),
                e.free_gradient.cast(),
                checked_len(&[e.intervals], size_of::<[f64; 4]>(), "PDG intervals")?
                    * size_of::<[f64; 4]>(),
                "PDG pullback",
            )?;
        }
        let weights = unsafe { slice::from_raw_parts(r.weights, r.readouts) };
        let mut tape = h.inner.lock().map_err(|_| Kind::Usage.error("invalid PDG tape"))?;
        let g = tape.backward(weights)?;
        write_scaled(r.gradient, g.rf, h.m0);
        write_scaled(e.free_gradient, g.free, h.m0);
        Ok(())
    })
}

/// # Safety
/// The handle must be null or a live pullback with no active readers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_pullback_free(handle: *mut FfiPdgPullback) {
    if !handle.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}

fn write_scaled<const N: usize>(ptr: *mut [f64; N], rows: &[[f64; N]], m0: f64) {
    if rows.is_empty() || ptr.is_null() {
        return;
    }
    for (i, row) in rows.iter().enumerate() {
        unsafe { ptr.add(i).write(row.map(|x| x * m0)) };
    }
}

fn evaluate(
    handle: Option<&FfiPdgPreparedHandle>,
    r: &FfiPdgVjpReq,
    extra: Option<&FfiPdgJointReq>,
    sigma: f64,
    resolve_gaussian: bool,
    save: Option<&mut *mut FfiPdgPullback>,
    line_error: Option<&mut f64>,
) -> Result<(), vlab_primitives::error::Error> {
    let owned;
    let prep = if let Some(h) = handle {
        &h.prep
    } else {
        let text =
            optional_cstr(r.seq_text)?.ok_or_else(|| Kind::Usage.error("missing sequence"))?;
        if !r.field_t.is_finite() || r.field_t <= 0. {
            return Err(Kind::Usage.error("invalid PDG field"));
        }
        owned = pdg::Prepared::new(&seq::parse(text, r.field_t)?)?;
        &owned
    };
    if r.tissue.is_null()
        || r.controls.is_null()
        || r.weights.is_null()
        || r.signal.is_null()
        || r.gradient.is_null()
        || r.pulses == 0
        || r.readouts == 0
    {
        return Err(Kind::Usage.error("invalid PDG derivative request"));
    }
    if r.pulses != prep.pulse_count() || r.readouts != prep.program().readouts.len() {
        return Err(
            Kind::Usage.error("expected one control per RF block and one weight per readout")
        );
    }
    let tissue = unsafe { *r.tissue };
    let (pools, r2, lineshape) = tissue.to_two_pool()?;
    let bytes = |n| checked_len(&[n, size_of::<[f64; 2]>()], 1, "PDG pairs");
    check_disjoint(
        r.signal.cast(),
        bytes(r.readouts)?,
        r.gradient.cast(),
        bytes(r.pulses)?,
        "PDG derivatives",
    )?;
    let controls = unsafe { slice::from_raw_parts(r.controls, r.pulses) };
    let weights = unsafe { slice::from_raw_parts(r.weights, r.readouts) };
    let set = PdgSettings {
        b1: r.b1,
        b0_hz: r.b0_hz,
        cycles: (r.cycles != 0).then_some(r.cycles),
        r2_prime_gauss_per_s: sigma,
        prune_tol: extra.map_or(0., |e| e.prune_tol),
        prune_vjp: extra.is_some_and(|e| e.prune_tol > 0.),
        slice_samples: extra.map(|e| e.slice_samples).filter(|&n| n > 0),
        diffusion_m2_s: r.diffusion_m2_s,
        lineshape,
        ..Default::default()
    };
    let free = if let Some(e) =
        extra.filter(|e| e.intervals > 0 || !e.free.is_null() || !e.free_gradient.is_null())
    {
        if e.intervals != prep.intervals().count() || e.free.is_null() || e.free_gradient.is_null()
        {
            return Err(Kind::Usage.error("expected one row per free interval"));
        }
        let nbytes = checked_len(&[e.intervals, size_of::<[f64; 4]>()], 1, "PDG free")?;
        for (ptr, n) in [(r.signal, r.readouts), (r.gradient, r.pulses)] {
            check_disjoint(
                ptr.cast(),
                bytes(n)?,
                e.free_gradient.cast(),
                nbytes,
                "PDG free derivatives",
            )?;
        }
        Some(unsafe { slice::from_raw_parts(e.free, e.intervals) })
    } else {
        None
    };
    if save.is_some() || resolve_gaussian {
        let (signal, mut graph) = if resolve_gaussian {
            prep.linearize_gaussian(&pools, r2, &set, controls, free)?
        } else {
            prep.linearize(&pools, r2, &set, controls, free)?
        };
        if let Some(v) = line_error {
            *v = signal.line_error;
        }
        write_scaled(r.signal, &signal.transverse, tissue.m0);
        let Some(out) = save else {
            let g = graph.backward(weights)?;
            write_scaled(r.gradient, g.rf, tissue.m0);
            if let Some(e) = extra {
                write_scaled(e.free_gradient, g.free, tissue.m0);
            }
            return Ok(());
        };
        *out = Box::into_raw(Box::new(FfiPdgPullback {
            inner: std::sync::Mutex::new(graph),
            m0: tissue.m0,
            sizes: [r.pulses, r.readouts, free.map_or(0, |f| f.len())],
        }));
    } else {
        let result = if let Some(deltas) = free {
            prep.vjp(&pools, r2, &set, controls, deltas, weights)?
        } else {
            prep.rf_vjp(&pools, r2, &set, controls, weights)?
        };
        if let Some(e) = extra {
            write_scaled(e.free_gradient, &result.free_gradient, tissue.m0);
        }
        if let Some(v) = line_error {
            *v = result.signal.line_error;
        }
        write_scaled(r.signal, &result.signal.transverse, tissue.m0);
        write_scaled(r.gradient, &result.gradient, tissue.m0);
    }
    Ok(())
}

/// Opaque handle holding a pre-parsed Pulseq `pdg::Prepared` (avoids re-parsing the `.seq` text
/// on repeated `rf_vjp` optimizer iterations).
pub struct FfiPdgPreparedHandle {
    prep: pdg::Prepared,
}

/// Parse a Pulseq `.seq` string once into a reusable `FfiPdgPreparedHandle`.
///
/// # Safety
/// `seq_text` must be NUL-terminated UTF-8 and `out_handle` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_prepared_new(
    seq_text: *const c_char,
    field_t: f64,
    out_pulses: *mut usize,
    out_readouts: *mut usize,
    out_handle: *mut *mut FfiPdgPreparedHandle,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let text = optional_cstr(seq_text)?.ok_or_else(|| Kind::Usage.error("missing sequence"))?;
        if out_handle.is_null() || !field_t.is_finite() || field_t <= 0.0 {
            return Err(Kind::Usage.error("invalid arguments in vlab_ffi_pdg_prepared_new"));
        }
        let seq = seq::parse(text, field_t)?;
        let pulses = seq.blocks.iter().filter(|b| b.rf.is_some()).count();
        let prep = pdg::Prepared::new(&seq)?;
        let readouts = prep.program().readouts.len();
        unsafe {
            if !out_pulses.is_null() {
                *out_pulses = pulses;
            }
            if !out_readouts.is_null() {
                *out_readouts = readouts;
            }
            *out_handle = Box::into_raw(Box::new(FfiPdgPreparedHandle { prep }));
        }
        Ok(())
    })
}

/// Evaluate PDG RF-control VJP on a pre-built `FfiPdgPreparedHandle` (ignores `req.seq_text` and `req.field_t`).
///
/// # Safety
/// `handle` must come from [`vlab_ffi_pdg_prepared_new`] and not yet be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_prepared_vjp(
    handle: *const FfiPdgPreparedHandle,
    req: *const FfiPdgVjpReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let h = unsafe { handle.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null handle in vlab_ffi_pdg_prepared_vjp"))?;
        let r = unsafe { req.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null request in vlab_ffi_pdg_prepared_vjp"))?;
        evaluate(Some(h), r, None, 0., false, None, None)
    })
}

/// Evaluate the joint RF and free-interval derivative on a reusable graph input.
///
/// # Safety
/// Keep the prepared handle alive for the call. Buffers must satisfy
/// [`vlab_ffi_pdg_vjp`]. The sequence and field come from the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_prepared_joint_vjp(
    handle: *const FfiPdgPreparedHandle,
    req: *const FfiPdgJointReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let h = unsafe { handle.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null prepared PDG handle"))?;
        let r =
            unsafe { req.as_ref() }.ok_or_else(|| Kind::Usage.error("null joint PDG request"))?;
        evaluate(Some(h), &r.rf, Some(r), 0., false, None, None)
    })
}

/// Free a handle created by [`vlab_ffi_pdg_prepared_new`]. Null is a no-op.
///
/// # Safety
/// Must be called at most once per handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_pdg_prepared_free(handle: *mut FfiPdgPreparedHandle) {
    if !handle.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}
