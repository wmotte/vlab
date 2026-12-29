use std::{ffi::c_char, mem::size_of, slice};
use vlab_hardware::coil::{BiotSavartOptions, LoopArraySpec, build_loop_array, evaluate_element};
use vlab_primitives::error::Kind;

use super::{check_disjoint, checked_len, guard_ffi};

/// Request descriptor for `vlab_ffi_biot_savart_loop_array`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiBiotSavartReq {
    pub channels: usize,
    pub ring_radius_m: f64,
    pub loop_radius_m: f64,
    pub z_center_m: f64,
    pub segments_per_loop: usize,
    pub wire_radius_m: f64,
    pub rf_wavelength_m: f64,
    pub n_points: usize,
    pub xyz_m: *const f64,
    pub out_b1_plus: *mut f64,
    pub out_b1_minus: *mut f64,
}

/// Zero-copy 3D Biot-Savart circular loop-array evaluation returning `B1+` and `B1-` (T)
/// directly into NumPy complex128 buffers of shape `(n_points, channels)`.
///
/// # Safety
/// `req` and its buffer pointers must reference valid C-contiguous memory for their declared sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_biot_savart_loop_array(
    req: *const FfiBiotSavartReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() {
            return Err(Kind::Usage.error("null request in vlab_ffi_biot_savart_loop_array"));
        }
        let r = unsafe { *req };
        if !r.rf_wavelength_m.is_finite() || r.rf_wavelength_m < 0.0 {
            return Err(
                Kind::Usage.error("rf_wavelength_m must be finite and >= 0 in biot_savart FFI")
            );
        }
        if !r.wire_radius_m.is_finite() || r.wire_radius_m < 0.0 {
            return Err(
                Kind::Usage.error("wire_radius_m must be finite and >= 0 in biot_savart FFI")
            );
        }
        let elems = build_loop_array(LoopArraySpec {
            channels: r.channels,
            ring_radius_m: r.ring_radius_m,
            loop_radius_m: r.loop_radius_m,
            z_center_m: r.z_center_m,
            segments_per_loop: r.segments_per_loop,
        })?;
        if r.n_points == 0 {
            return Ok(());
        }
        if r.xyz_m.is_null() || r.out_b1_plus.is_null() || r.out_b1_minus.is_null() {
            return Err(Kind::Usage.error("null pointer in vlab_ffi_biot_savart_loop_array"));
        }
        let xyz_len = checked_len(&[r.n_points, 3], size_of::<f64>(), "xyz_m")?;
        let out_len = checked_len(&[r.n_points, r.channels, 2], size_of::<f64>(), "out_b1")?;
        let out_bytes = out_len
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Kind::Usage.error("out_b1 byte length overflow"))?;
        check_disjoint(
            r.out_b1_plus.cast(),
            out_bytes,
            r.out_b1_minus.cast(),
            out_bytes,
            "vlab_ffi_biot_savart_loop_array",
        )?;
        let xyz_raw = unsafe { slice::from_raw_parts(r.xyz_m, xyz_len) };
        let points: Vec<[f64; 3]> = xyz_raw.as_chunks::<3>().0.to_vec();
        let opts = BiotSavartOptions {
            wire_radius_m: r.wire_radius_m,
            rf_wavelength_m: (r.rf_wavelength_m > 0.0).then_some(r.rf_wavelength_m),
            ..Default::default()
        };
        let out_p = unsafe { slice::from_raw_parts_mut(r.out_b1_plus, out_len) };
        let out_m = unsafe { slice::from_raw_parts_mut(r.out_b1_minus, out_len) };
        // One channel at a time, so that the memory does not grow with their number.
        for (c, elem) in elems.iter().enumerate() {
            for (i, pt) in evaluate_element(elem, &points, opts)?.iter().enumerate() {
                let idx = (i * r.channels + c) * 2;
                out_p[idx] = pt.b1_plus_t[0];
                out_p[idx + 1] = pt.b1_plus_t[1];
                out_m[idx] = pt.b1_minus_t[0];
                out_m[idx + 1] = pt.b1_minus_t[1];
            }
        }
        Ok(())
    })
}
