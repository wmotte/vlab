//! Zero-copy C-ABI foreign function interface (`cdylib`) for direct in-process NumPy / PyTorch
//! calls into `vlab` without subprocess or JSON serialisation overhead.
//!
//! Every entrypoint takes a single `#[repr(C)]` request descriptor plus a caller-owned UTF-8 error
//! buffer `(req, err_buf, err_len)`, catches all Rust panics (`catch_unwind`), validates pointer
//! nullity, buffer lengths, and finiteness, and returns `0` on success or non-zero on error.

use std::{
    ffi::{CStr, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
};
use vlab_autodiff::Lineshape;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::{SHORTEST_T2_BOUND, TwoPool};

mod check;
mod coil;
mod pdg;
mod ptx;
mod signal;
mod trajectory;

pub use check::{FfiCheckReq, vlab_ffi_check_seq};
pub use coil::{FfiBiotSavartReq, vlab_ffi_biot_savart_loop_array};
pub use pdg::{
    FfiPdgJointReq, FfiPdgPreparedHandle, FfiPdgPullback, FfiPdgReq, FfiPdgVjpReq,
    vlab_ffi_pdg_apply, vlab_ffi_pdg_backward, vlab_ffi_pdg_layout, vlab_ffi_pdg_prepared_free,
    vlab_ffi_pdg_prepared_joint_vjp, vlab_ffi_pdg_prepared_new, vlab_ffi_pdg_prepared_vjp,
    vlab_ffi_pdg_pullback_free, vlab_ffi_pdg_rf_vjp, vlab_ffi_pdg_seq, vlab_ffi_pdg_seq_voigt,
    vlab_ffi_pdg_vjp,
};
pub use ptx::{
    FfiPtxEvalReq, FfiPtxExciteReq, FfiPtxProblemHandle, vlab_ffi_ptx_eval, vlab_ffi_ptx_excite,
    vlab_ffi_ptx_problem_eval, vlab_ffi_ptx_problem_free, vlab_ffi_ptx_problem_new,
};
pub use signal::{FfiSignalTableReq, vlab_ffi_signal_table};
pub use trajectory::{FfiTrajectoryReq, vlab_ffi_trajectory_encode};

pub(crate) fn checked_len(dims: &[usize], elem_bytes: usize, label: &str) -> Result<usize, Error> {
    let mut len = 1usize;
    for &d in dims {
        len = len
            .checked_mul(d)
            .ok_or_else(|| Kind::Usage.error(format!("buffer length overflow for {label}")))?;
    }
    let max_elems = (isize::MAX as usize) / elem_bytes.max(1);
    if len > max_elems {
        return Err(
            Kind::Usage.error(format!("buffer length exceeds addressable size for {label}"))
        );
    }
    Ok(len)
}

fn write_err(msg: &str, err_buf: *mut c_char, err_len: usize) {
    if err_buf.is_null() || err_len == 0 {
        return;
    }
    let copy_len = msg.floor_char_boundary(err_len - 1);
    // SAFETY: caller guarantees `err_buf` points to `err_len` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(msg.as_ptr(), err_buf.cast::<u8>(), copy_len);
        *err_buf.add(copy_len) = 0;
    }
}

pub(crate) fn optional_cstr<'a>(ptr: *const c_char) -> Result<Option<&'a str>, Error> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: caller guarantees a NUL-terminated UTF-8 string when non-null.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| Kind::Usage.error(format!("invalid UTF-8 string in FFI: {e}")))?;
    if s.is_empty() { Ok(None) } else { Ok(Some(s)) }
}

pub(crate) fn check_disjoint(
    a: *const u8,
    a_bytes: usize,
    b: *const u8,
    b_bytes: usize,
    label: &str,
) -> Result<(), Error> {
    if a_bytes == 0 || b_bytes == 0 {
        return Ok(());
    }
    let a_addr = a as usize;
    let b_addr = b as usize;
    if a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes) {
        return Err(Kind::Usage.error(format!("{label}: output buffers must not overlap")));
    }
    Ok(())
}

pub(crate) fn guard_ffi(
    err_buf: *mut c_char,
    err_len: usize,
    f: impl FnOnce() -> Result<(), Error>,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            write_err(&e.to_string(), err_buf, err_len);
            match e.kind {
                Kind::Usage => 1,
                Kind::File => 2,
                Kind::Refused => 3,
                Kind::Unsettled => 4,
            }
        }
        Err(_) => {
            write_err("internal panic in vlab FFI", err_buf, err_len);
            5
        }
    }
}

/// Tissue parameters for FFI calls (`bound_fraction == 0.0` runs exact 1-pool Bloch).
///
/// For 2-pool MT tissues (`bound_fraction > 0.0`), set `r1_water > 0.0` to the intrinsic water
/// relaxation rate (s^-1) from the tissue table; leaving `r1_water == 0.0` falls back to
/// `1.0 / t1_s` (exact for 1-pool water).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiTissue {
    pub m0: f64,
    pub t1_s: f64,
    pub t2_s: f64,
    pub t2star_s: f64,
    pub bound_fraction: f64,
    pub k_bound_to_water: f64,
    pub r1_water: f64,
    pub r1_bound: f64,
    pub t2_bound_s: f64,
    pub bound_freq_offset_hz: f64,
    /// `0` = Lorentzian Bloch-McConnell, `1` = Super-Lorentzian absorption.
    pub lineshape: u32,
}

impl FfiTissue {
    pub(crate) fn to_two_pool(self) -> Result<(TwoPool, f64, Lineshape), Error> {
        if !self.m0.is_finite()
            || self.m0 <= 0.0
            || !self.t1_s.is_finite()
            || self.t1_s <= 0.0
            || !self.t2_s.is_finite()
            || self.t2_s <= 0.0
            || !self.t2star_s.is_finite()
            || self.t2star_s <= 0.0
            || self.t2star_s > self.t2_s * (1.0 + 1e-9)
            || !self.bound_fraction.is_finite()
            || !(0.0..1.0).contains(&self.bound_fraction)
            || !self.k_bound_to_water.is_finite()
            || self.k_bound_to_water < 0.0
            || !self.r1_water.is_finite()
            || self.r1_water < 0.0
            || !self.r1_bound.is_finite()
            || self.r1_bound < 0.0
            || !self.t2_bound_s.is_finite()
            || self.t2_bound_s < 0.0
            || !self.bound_freq_offset_hz.is_finite()
            || (self.bound_fraction > 0.0 && self.t2_bound_s < SHORTEST_T2_BOUND)
        {
            return Err(Kind::Usage.error("invalid tissue parameters in FFI"));
        }
        let ls = match self.lineshape {
            0 => Lineshape::Lorentz,
            1 => Lineshape::SuperLorentz,
            2 => Lineshape::GeneralizedBloch,
            _ => {
                return Err(Kind::Usage.error(
                    "lineshape must be 0 (Lorentz), 1 (SuperLorentz), or 2 (GeneralizedBloch)",
                ));
            }
        };
        let r1_w = if self.r1_water > 0.0 { self.r1_water } else { 1.0 / self.t1_s };
        let pools = TwoPool {
            bound_fraction: self.bound_fraction,
            k_bound_to_water: self.k_bound_to_water,
            r1_water: r1_w,
            r1_bound: if self.r1_bound > 0.0 { self.r1_bound } else { 1.0 / self.t1_s },
            t2_water: self.t2_s,
            t2_bound: self.t2_bound_s,
            bound_freq_offset_hz: self.bound_freq_offset_hz,
        };
        let r2_prime = (1.0 / self.t2star_s - 1.0 / self.t2_s).max(0.0);
        Ok((pools, r2_prime, ls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn sample_tissue(m0: f64, r1_water: f64, bound_fraction: f64) -> FfiTissue {
        FfiTissue {
            m0,
            t1_s: 1.292,
            t2_s: 0.045,
            t2star_s: 0.030,
            bound_fraction,
            k_bound_to_water: if bound_fraction > 0.0 { 5.58 } else { 0.0 },
            r1_water,
            r1_bound: 2.0,
            t2_bound_s: if bound_fraction > 0.0 { 12e-6 } else { 0.0 },
            bound_freq_offset_hz: if bound_fraction > 0.0 { -700.0 } else { 0.0 },
            lineshape: 0,
        }
    }

    #[test]
    fn ffi_adversarial_null_overflow_utf8_and_err_bounds() {
        let mut err = [0 as c_char; 64];
        // Null requests fail cleanly on all 5 C-ABI entrypoints with NUL-terminated error message.
        unsafe {
            assert_ne!(
                vlab_ffi_trajectory_encode(std::ptr::null(), err.as_mut_ptr(), err.len()),
                0
            );
            assert_ne!(vlab_ffi_ptx_excite(std::ptr::null(), err.as_mut_ptr(), err.len()), 0);
            assert_ne!(vlab_ffi_ptx_eval(std::ptr::null(), err.as_mut_ptr(), err.len()), 0);
            assert_ne!(vlab_ffi_pdg_seq(std::ptr::null(), err.as_mut_ptr(), err.len()), 0);
            assert_ne!(
                vlab_ffi_biot_savart_loop_array(std::ptr::null(), err.as_mut_ptr(), err.len()),
                0
            );
            // Tiny error buffer (len == 0 and len == 1) never overflows and NUL-terminates len == 1.
            assert_ne!(vlab_ffi_pdg_seq(std::ptr::null(), std::ptr::null_mut(), 0), 0);
            let mut one = [42 as c_char; 1];
            assert_ne!(vlab_ffi_pdg_seq(std::ptr::null(), one.as_mut_ptr(), 1), 0);
            assert_eq!(one[0], 0);
        }
        // Buffer length overflow is rejected cleanly without panic.
        assert!(checked_len(&[usize::MAX / 2, 4], 8, "overflow").is_err());

        // Invalid UTF-8 C string in `vlab_ffi_pdg_seq` fails cleanly.
        let bad_utf8: [u8; 2] = [0xff, 0x00];
        let tis = sample_tissue(1.0, 0.0, 0.0);
        let mut out_len = 0usize;
        let req = FfiPdgReq {
            seq_text: bad_utf8.as_ptr().cast(),
            field_t: 7.0,
            tissue: &tis,
            b1: 1.0,
            b0_hz: 0.0,
            cycles: 1,
            diffusion_m2_s: 0.0,
            slice_samples: 0,
            out_capacity: 0,
            out_len: &mut out_len,
            out_transverse: std::ptr::null_mut(),
            out_longitudinal: std::ptr::null_mut(),
        };
        let rc = unsafe { vlab_ffi_pdg_seq(&req, err.as_mut_ptr(), err.len()) };
        assert_ne!(rc, 0);
    }

    #[test]
    fn ffi_rejects_overlapping_outputs_and_preserves_r1_water_and_m0() {
        // Two-pool WM parameters: `r1_water = 0.406` != `1/1.292 = 0.774`, asymmetric MT `-700 Hz`.
        let wm = sample_tissue(0.71, 0.406, 0.268);
        let (pools, _, _) = wm.to_two_pool().unwrap();
        assert!((pools.r1_water - 0.406).abs() < 1e-12);
        assert!((pools.bound_freq_offset_hz - (-700.0)).abs() < 1e-12);

        // `vlab_ffi_ptx_excite` scales output states by `m0` and matches `m0 = 1.0` scaled by 0.71.
        let mut err = [0 as c_char; 128];
        let xyz = [0.0_f64; 3];
        let b0 = [0.0_f64; 1];
        let sens = [500.0_f64, 0.0];
        let volts = [1.0_f64, 0.0];
        let mut out_wm = [0.0_f64; 6];
        let mut out_unit = [0.0_f64; 6];
        let unit = sample_tissue(1.0, 0.406, 0.268);
        let make_req = |t: &FfiTissue, out: &mut [f64; 6]| FfiPtxExciteReq {
            n: 1,
            samples: 1,
            channels: 1,
            dt_s: 2e-4,
            tissue: t,
            xyz_m: xyz.as_ptr(),
            b0_hz: b0.as_ptr(),
            hz_per_volt: sens.as_ptr(),
            volts: volts.as_ptr(),
            grad_t_m: std::ptr::null(),
            use_metal: 0,
            out_states: out.as_mut_ptr(),
        };
        let req_wm = make_req(&wm, &mut out_wm);
        let req_unit = make_req(&unit, &mut out_unit);
        assert_eq!(unsafe { vlab_ffi_ptx_excite(&req_wm, err.as_mut_ptr(), err.len()) }, 0);
        assert_eq!(unsafe { vlab_ffi_ptx_excite(&req_unit, err.as_mut_ptr(), err.len()) }, 0);
        for (a, b) in out_wm.iter().zip(out_unit.iter()) {
            assert!((a - b * 0.71).abs() < 1e-12, "m0 scaling mismatch: {a} vs {}", b * 0.71);
        }

        // `vlab_ffi_ptx_eval` rejects aliased `out_loss` / `out_grad_volts`.
        let weights = [1.0_f64];
        let flips = [30.0_f64];
        let mut shared = [0.0_f64; 2];
        let eval_req = FfiPtxEvalReq {
            n: 1,
            samples: 1,
            channels: 1,
            dt_s: 2e-4,
            tissue: &unit,
            xyz_m: xyz.as_ptr(),
            b0_hz: b0.as_ptr(),
            hz_per_volt: sens.as_ptr(),
            weights: weights.as_ptr(),
            target_flip_deg: flips.as_ptr(),
            volts: volts.as_ptr(),
            grad_t_m: std::ptr::null(),
            objective_kind: 0,
            penalties_json: std::ptr::null(),
            vops_json: std::ptr::null(),
            out_loss: shared.as_mut_ptr(),
            out_grad_volts: shared.as_mut_ptr(),
        };
        assert_ne!(unsafe { vlab_ffi_ptx_eval(&eval_req, err.as_mut_ptr(), err.len()) }, 0);

        // `vlab_ffi_pdg_seq`: length query (`capacity == 0`), overlapping output rejection, and `m0` scaling.
        let seq_cstr = CString::new(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\n[BLOCKS]\n1 100 1 0 0 0 0 0\n2 10 0 0 0 0 1 0\n\n[RF]\n1 250 1 2 0 500 0 0 0 0 0 e\n\n[ADC]\n1 1 10000 0 0 0 0 0 0\n\n[SHAPES]\nshape_id 1\nnum_samples 1000\n1\n1\n998\nshape_id 2\nnum_samples 1000\n0\n0\n998\n",
        )
        .unwrap();
        let tis_m0 = sample_tissue(0.71, 0.0, 0.0);
        let mut count = 0usize;
        let query = FfiPdgReq {
            seq_text: seq_cstr.as_ptr(),
            field_t: 7.0,
            tissue: &tis_m0,
            b1: 1.0,
            b0_hz: 0.0,
            cycles: 1,
            diffusion_m2_s: 0.0,
            slice_samples: 0,
            out_capacity: 0,
            out_len: &mut count,
            out_transverse: std::ptr::null_mut(),
            out_longitudinal: std::ptr::null_mut(),
        };
        let q_rc = unsafe { vlab_ffi_pdg_seq(&query, err.as_mut_ptr(), err.len()) };
        assert_eq!(q_rc, 0, "pdg query failed: {:?}", unsafe { CStr::from_ptr(err.as_ptr()) });
        assert_eq!(count, 1);
        // The length follows from the file, before any simulation: this spread is one that a
        // simulation refuses. A query used to simulate everything first and returned an error here.
        count = 0;
        let mut voigt = |req: &FfiPdgReq| unsafe {
            vlab_ffi_pdg_seq_voigt(req, -1.0, std::ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert_eq!(voigt(&FfiPdgReq { out_len: &mut count, ..query }), 0);
        assert_eq!(count, 1);
        let (mut one, mut two) = ([0.0; 2], [0.0; 1]);
        let full = FfiPdgReq {
            out_capacity: 1,
            out_transverse: one.as_mut_ptr(),
            out_longitudinal: two.as_mut_ptr(),
            ..query
        };
        assert_ne!(voigt(&full), 0);

        // Overlapping `out_transverse` & `out_longitudinal` rejected without UB.
        let mut alias = vec![0.0_f64; count * 2];
        let bad_pdg = FfiPdgReq {
            out_capacity: count,
            out_transverse: alias.as_mut_ptr(),
            out_longitudinal: alias.as_mut_ptr(),
            ..query
        };
        assert_ne!(unsafe { vlab_ffi_pdg_seq(&bad_pdg, err.as_mut_ptr(), err.len()) }, 0);

        // Clean call scales BOTH transverse and longitudinal by `m0`.
        let mut td = vec![0.0_f64; count * 2];
        let mut ld = vec![0.0_f64; count];
        let ok_pdg = FfiPdgReq {
            out_capacity: count,
            out_transverse: td.as_mut_ptr(),
            out_longitudinal: ld.as_mut_ptr(),
            ..query
        };
        assert_eq!(unsafe { vlab_ffi_pdg_seq(&ok_pdg, err.as_mut_ptr(), err.len()) }, 0);
        let tis_1 = sample_tissue(1.0, 0.0, 0.0);
        let mut td1 = vec![0.0_f64; count * 2];
        let mut ld1 = vec![0.0_f64; count];
        let ok_pdg1 = FfiPdgReq {
            tissue: &tis_1,
            out_transverse: td1.as_mut_ptr(),
            out_longitudinal: ld1.as_mut_ptr(),
            ..ok_pdg
        };
        assert_eq!(unsafe { vlab_ffi_pdg_seq(&ok_pdg1, err.as_mut_ptr(), err.len()) }, 0);
        for i in 0..count {
            assert!((td[2 * i] - td1[2 * i] * 0.71).abs() < 1e-12);
            assert!((ld[i] - ld1[i] * 0.71).abs() < 1e-12);
        }
    }

    #[test]
    fn ffi_trajectory_encode_matches_moving_field_and_rejects_bad_times() {
        use std::f64::consts::TAU;
        let (v, x) = (0.3, 0.013);
        let k = [0.0, 20.0, 60.0, 60.0];
        let t = [1e-3, 3e-3, 4e-3, 9e-3];
        let k_per_m: Vec<[f64; 3]> = k.iter().map(|&kv| [kv, 0.0, 0.0]).collect();
        let mut cycles = 0.0;
        let want: Vec<f64> = (0..4)
            .map(|j| {
                if j > 0 {
                    cycles += (k[j] - k[j - 1]) * (x + 0.5 * v * (t[j] + t[j - 1]));
                }
                cycles + 4000.0 * (x * t[j] + 0.5 * v * t[j] * t[j])
            })
            .collect();
        let field =
            CString::new(r#"{"static_b0_hz": [{"px": 1, "py": 0, "pz": 0, "coeff": 4000.0}]}"#)
                .unwrap();
        let motion_text =
            CString::new(r#"{"kind": "linear", "velocity_m_s": [0.3, 0.0, 0.0]}"#).unwrap();
        let encode = |k_slice: &[[f64; 3]], t_slice: &[f64], r2: f64| {
            let mut out = vec![0.0; 2 * t_slice.len()];
            let mut message = [0; 256];
            let (place, one, zero, decay) = ([x, 0.0, 0.0], [1.0, 0.0], [0.0], [r2]);
            let request = FfiTrajectoryReq {
                n: 1,
                m: t_slice.len(),
                channels: 1,
                xyz_m: place.as_ptr(),
                receive: one.as_ptr(),
                b0_hz: zero.as_ptr(),
                r2star_per_s: decay.as_ptr(),
                image: one.as_ptr(),
                k_per_m: k_slice.as_flattened().as_ptr(),
                times_s: t_slice.as_ptr(),
                field_model_json: field.as_ptr(),
                motion_json: if r2 == 0.0 { motion_text.as_ptr() } else { std::ptr::null() },
                out_samples: out.as_mut_ptr(),
            };
            let status = unsafe {
                vlab_ffi_trajectory_encode(&request, message.as_mut_ptr(), message.len())
            };
            (status, out)
        };
        let (status, out) = encode(&k_per_m, &t, 0.0);
        assert_eq!(status, 0);
        for (j, (pair, &cyc)) in out.as_chunks::<2>().0.iter().zip(&want).enumerate() {
            let (s, c) = (-TAU * cyc).sin_cos();
            let off = (pair[0] - c).hypot(pair[1] - s);
            assert!(off < 1e-9, "sample {j}: {pair:?} vs [{c}, {s}]");
        }
        assert_ne!(encode(&k_per_m[1..], &t[1..], 0.0).0, 0);
        assert_ne!(encode(&k_per_m[..1], &[-1e-3], 50.0).0, 0);
    }

    #[test]
    fn ffi_signal_table_check_seq_and_stateful_handles() {
        let mut err = [0 as c_char; 256];
        let seq_cstr = CString::new(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\n[BLOCKS]\n1 100 1 0 0 0 0 0\n2 10 0 0 0 0 1 0\n\n[RF]\n1 250 1 2 0 500 0 0 0 0 0 e\n\n[ADC]\n1 1 10000 0 0 0 0 0 0\n\n[SHAPES]\nshape_id 1\nnum_samples 1000\n1\n1\n998\nshape_id 2\nnum_samples 1000\n0\n0\n998\n",
        )
        .unwrap();

        // 1. `vlab_ffi_check_seq`
        let mut verdict = -1i32;
        let mut peak_b1 = 0.0;
        let mut peak_g = 0.0;
        let mut peak_s = 0.0;
        let mut head_sar = 0.0;
        let chk_req = FfiCheckReq {
            seq_text: seq_cstr.as_ptr(),
            field_t: 7.0,
            coil_json: std::ptr::null(),
            joint_gradients: 1,
            out_verdict: &mut verdict,
            out_peak_b1_ut: &mut peak_b1,
            out_peak_grad_mt_per_m: &mut peak_g,
            out_peak_slew_t_per_m_per_s: &mut peak_s,
            out_head_sar_w_per_kg: &mut head_sar,
        };
        assert_eq!(unsafe { vlab_ffi_check_seq(&chk_req, err.as_mut_ptr(), err.len()) }, 0);
        assert!(peak_b1 > 0.0);
        assert!(verdict == 0 || verdict == 2);

        // 2. `vlab_ffi_signal_table`: query + 2-field eval
        let tis = sample_tissue(0.8, 0.0, 0.0);
        let mut n_read = 0usize;
        let q_req = FfiSignalTableReq {
            seq_text: seq_cstr.as_ptr(),
            field_t: 7.0,
            tissue: &tis,
            n_fields: 0,
            b1: std::ptr::null(),
            b0_hz: std::ptr::null(),
            cycles: 1,
            out_readout_capacity: 0,
            out_readouts: &mut n_read,
            out_transverse: std::ptr::null_mut(),
        };
        assert_eq!(unsafe { vlab_ffi_signal_table(&q_req, err.as_mut_ptr(), err.len()) }, 0);
        assert_eq!(n_read, 1);
        let b1s = [0.5_f64, 1.0_f64];
        let b0s = [0.0_f64, 25.0_f64];
        let mut out_sig = vec![0.0_f64; 2 * n_read * 2];
        let s_req = FfiSignalTableReq {
            n_fields: 2,
            b1: b1s.as_ptr(),
            b0_hz: b0s.as_ptr(),
            out_readout_capacity: n_read,
            out_transverse: out_sig.as_mut_ptr(),
            ..q_req
        };
        assert_eq!(unsafe { vlab_ffi_signal_table(&s_req, err.as_mut_ptr(), err.len()) }, 0);
        assert!(out_sig[0].hypot(out_sig[1]) > 0.0 && out_sig[2].hypot(out_sig[3]) > 0.0);

        // 3. `FfiPtxProblemHandle` matches one-shot `vlab_ffi_ptx_eval` bit-for-bit.
        let unit = sample_tissue(1.0, 0.406, 0.268);
        let xyz = [0.0_f64; 3];
        let b0 = [15.0_f64];
        let sens = [500.0_f64, 0.0];
        let weights = [1.0_f64];
        let flips = [30.0_f64];
        let volts = [0.8_f64, 0.2];
        let mut loss_one = 0.0;
        let mut grad_one = [0.0_f64; 2];
        let eval_req = FfiPtxEvalReq {
            n: 1,
            samples: 1,
            channels: 1,
            dt_s: 2e-4,
            tissue: &unit,
            xyz_m: xyz.as_ptr(),
            b0_hz: b0.as_ptr(),
            hz_per_volt: sens.as_ptr(),
            weights: weights.as_ptr(),
            target_flip_deg: flips.as_ptr(),
            volts: volts.as_ptr(),
            grad_t_m: std::ptr::null(),
            objective_kind: 0,
            penalties_json: std::ptr::null(),
            vops_json: std::ptr::null(),
            out_loss: &mut loss_one,
            out_grad_volts: grad_one.as_mut_ptr(),
        };
        assert_eq!(unsafe { vlab_ffi_ptx_eval(&eval_req, err.as_mut_ptr(), err.len()) }, 0);
        let mut ptx_h: *mut FfiPtxProblemHandle = std::ptr::null_mut();
        assert_eq!(
            unsafe { vlab_ffi_ptx_problem_new(&eval_req, &mut ptx_h, err.as_mut_ptr(), err.len()) },
            0
        );
        let mut loss_h = 0.0;
        let mut grad_h = [0.0_f64; 2];
        assert_eq!(
            unsafe {
                vlab_ffi_ptx_problem_eval(
                    ptx_h,
                    volts.as_ptr(),
                    &mut loss_h,
                    grad_h.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        unsafe { vlab_ffi_ptx_problem_free(ptx_h) };
        assert_eq!(loss_h, loss_one);
        assert_eq!(grad_h, grad_one);

        // 4. `FfiPdgPreparedHandle` matches one-shot `vlab_ffi_pdg_rf_vjp` bit-for-bit.
        let mut pdg_h: *mut FfiPdgPreparedHandle = std::ptr::null_mut();
        let (mut n_p, mut n_r) = (0usize, 0usize);
        assert_eq!(
            unsafe {
                vlab_ffi_pdg_prepared_new(
                    seq_cstr.as_ptr(),
                    7.0,
                    &mut n_p,
                    &mut n_r,
                    &mut pdg_h,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        assert_eq!((n_p, n_r), (1, 1));
        let ctrl = [[1.0_f64, 0.1]];
        let wt = [[1.0_f64, -0.5]];
        let (mut sig1, mut grd1) = ([[0.0; 2]], [[0.0; 2]]);
        let (mut sig2, mut grd2) = ([[0.0; 2]], [[0.0; 2]]);
        let vjp_req = FfiPdgVjpReq {
            seq_text: seq_cstr.as_ptr(),
            field_t: 7.0,
            tissue: &tis,
            b1: 1.0,
            b0_hz: 0.0,
            cycles: 1,
            diffusion_m2_s: 0.0,
            pulses: 1,
            readouts: 1,
            controls: ctrl.as_ptr(),
            weights: wt.as_ptr(),
            signal: sig1.as_mut_ptr(),
            gradient: grd1.as_mut_ptr(),
        };
        assert_eq!(unsafe { vlab_ffi_pdg_rf_vjp(&vjp_req, err.as_mut_ptr(), err.len()) }, 0);
        let h_req = FfiPdgVjpReq {
            seq_text: std::ptr::null(),
            signal: sig2.as_mut_ptr(),
            gradient: grd2.as_mut_ptr(),
            ..vjp_req
        };
        assert_eq!(
            unsafe { vlab_ffi_pdg_prepared_vjp(pdg_h, &h_req, err.as_mut_ptr(), err.len()) },
            0
        );
        unsafe { vlab_ffi_pdg_prepared_free(pdg_h) };
        assert_eq!(sig2, sig1);
        assert_eq!(grd2, grd1);
    }

    #[test]
    fn ffi_rejects_aliased_trajectory_and_ptx_excite_and_preserves_utf8_err() {
        let mut err = [0 as c_char; 128];
        // 1. Overlapping output and input in `vlab_ffi_trajectory_encode` must be rejected cleanly.
        let mut shared = [0.0_f64; 6];
        let one = [1.0_f64, 0.0];
        let zero = [0.0_f64];
        let t = [1e-3_f64];
        let traj_req = FfiTrajectoryReq {
            n: 1,
            m: 1,
            channels: 1,
            xyz_m: shared.as_ptr(),
            receive: one.as_ptr(),
            b0_hz: zero.as_ptr(),
            r2star_per_s: zero.as_ptr(),
            image: one.as_ptr(),
            k_per_m: shared.as_ptr(),
            times_s: t.as_ptr(),
            field_model_json: std::ptr::null(),
            motion_json: std::ptr::null(),
            out_samples: shared.as_mut_ptr(),
        };
        assert_ne!(
            unsafe { vlab_ffi_trajectory_encode(&traj_req, err.as_mut_ptr(), err.len()) },
            0
        );

        // 2. Overlapping output and input in `vlab_ffi_ptx_excite` must be rejected cleanly.
        let tis = sample_tissue(1.0, 0.0, 0.0);
        let sens = [500.0_f64, 0.0];
        let volts = [1.0_f64, 0.0];
        let ptx_req = FfiPtxExciteReq {
            n: 1,
            samples: 1,
            channels: 1,
            dt_s: 2e-4,
            tissue: &tis,
            xyz_m: shared.as_ptr(),
            b0_hz: zero.as_ptr(),
            hz_per_volt: sens.as_ptr(),
            volts: volts.as_ptr(),
            grad_t_m: std::ptr::null(),
            use_metal: 0,
            out_states: shared.as_mut_ptr(),
        };
        assert_ne!(unsafe { vlab_ffi_ptx_excite(&ptx_req, err.as_mut_ptr(), err.len()) }, 0);

        // 3. `write_err` never splits a multi-byte UTF-8 sequence.
        let mut small = [0 as c_char; 5]; // 4 bytes + NUL; "aéé" is 1 + 2 + 2 = 5 bytes
        write_err("aéé", small.as_mut_ptr(), small.len());
        let s = unsafe { CStr::from_ptr(small.as_ptr()) }.to_str().expect("valid UTF-8");
        assert_eq!(s, "aé");
    }
}
