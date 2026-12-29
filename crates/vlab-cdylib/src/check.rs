use std::ffi::c_char;
use vlab_primitives::error::Kind;
use vlab_pulseq::seq;
use vlab_safety::{self as safety, Coil, Scanner, Verdict};

use super::{guard_ffi, optional_cstr};

/// Request descriptor for `vlab_ffi_check_seq`: fast in-process Pulseq safety screening without
/// subprocess or JSON overhead.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiCheckReq {
    pub seq_text: *const c_char,
    pub field_t: f64,
    /// Optional JSON for `Coil` (null = no coil known: the head SAR stays unknown and the verdict
    /// is not_assessed at best).
    pub coil_json: *const c_char,
    /// Nonzero enables joint vector gradient/slew screening.
    pub joint_gradients: u32,
    /// Outputs: verdict code (`0` = not_rejected, `2` = rejected, `3` = not_assessed).
    pub out_verdict: *mut i32,
    pub out_peak_b1_ut: *mut f64,
    pub out_peak_grad_mt_per_m: *mut f64,
    pub out_peak_slew_t_per_m_per_s: *mut f64,
    /// Highest head SAR of the windows; NaN if the coil gives no usable SAR factor.
    pub out_head_sar_w_per_kg: *mut f64,
}

/// Fast in-process safety screening of an in-memory Pulseq `.seq` string.
///
/// # Safety
/// `req` and all non-null pointers must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_check_seq(
    req: *const FfiCheckReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        let r = unsafe { req.as_ref() }
            .ok_or_else(|| Kind::Usage.error("null request in vlab_ffi_check_seq"))?;
        let text = optional_cstr(r.seq_text)?
            .ok_or_else(|| Kind::Usage.error("empty seq_text in vlab_ffi_check_seq"))?;
        if !r.field_t.is_finite() || r.field_t <= 0.0 || r.out_verdict.is_null() {
            return Err(Kind::Usage.error("invalid arguments in vlab_ffi_check_seq"));
        }
        let coil: Coil = match optional_cstr(r.coil_json)? {
            Some(s) => serde_json::from_str(s)
                .map_err(|e| Kind::Usage.error(format!("invalid coil_json: {e}")))?,
            None => Coil::default(),
        };
        let sequence = seq::parse(text, r.field_t)?;
        let scanner = Scanner { field_t: Some(r.field_t), ..Scanner::default() };
        let report = if r.joint_gradients != 0 {
            safety::check_joint_with(&sequence, &coil, &scanner)?
        } else {
            safety::check_with(&sequence, &coil, &scanner)?
        };
        let verdict_code = match report.verdict {
            Verdict::NotRejected => 0,
            Verdict::Rejected => 2,
            Verdict::NotAssessed => 3,
        };
        let head_sar = report
            .windows
            .iter()
            .map(|w| w.sar_head_w_per_kg.unwrap_or(f64::NAN))
            .reduce(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) })
            .unwrap_or(f64::NAN);
        unsafe {
            *r.out_verdict = verdict_code;
            if !r.out_peak_b1_ut.is_null() {
                *r.out_peak_b1_ut = report.b1_peak_ut;
            }
            if !r.out_peak_grad_mt_per_m.is_null() {
                *r.out_peak_grad_mt_per_m = report.gradient_max_mt_per_m;
            }
            if !r.out_peak_slew_t_per_m_per_s.is_null() {
                *r.out_peak_slew_t_per_m_per_s = report.slew_max_t_per_m_per_s;
            }
            if !r.out_head_sar_w_per_kg.is_null() {
                *r.out_head_sar_w_per_kg = head_sar;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    /// Without a coil the head SAR is unknown; the caller used to read 0.0 W/kg.
    #[test]
    fn unknown_head_sar_is_nan() {
        let text = CString::new(
            "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\
             [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\n\
             GradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
             [BLOCKS]\n1 1000 1 0 0 0 0 0\n[RF]\n1 100 1 0 0 0 0 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 200\n1\n0\n0\n197\n",
        )
        .unwrap();
        let head_sar = |coil: Option<&CString>| {
            let mut err = [0 as c_char; 256];
            let (mut verdict, mut sar) = (-1, -1.0);
            let req = FfiCheckReq {
                seq_text: text.as_ptr(),
                field_t: 7.0,
                coil_json: coil.map_or(std::ptr::null(), |c| c.as_ptr()),
                joint_gradients: 0,
                out_verdict: &mut verdict,
                out_peak_b1_ut: std::ptr::null_mut(),
                out_peak_grad_mt_per_m: std::ptr::null_mut(),
                out_peak_slew_t_per_m_per_s: std::ptr::null_mut(),
                out_head_sar_w_per_kg: &mut sar,
            };
            assert_eq!(unsafe { vlab_ffi_check_seq(&req, err.as_mut_ptr(), err.len()) }, 0);
            (verdict, sar)
        };
        let (verdict, sar) = head_sar(None);
        assert!(verdict == 3 && sar.is_nan(), "{verdict} {sar}");
        let coil = CString::new(
            r#"{"name": "c", "source": "x", "sar_head_w_per_kg_per_ut2": 2.5,
                "transmit_channels": 1}"#,
        )
        .unwrap();
        let (verdict, sar) = head_sar(Some(&coil));
        assert!(verdict == 0 && sar > 0.0, "{verdict} {sar}");
    }
}
