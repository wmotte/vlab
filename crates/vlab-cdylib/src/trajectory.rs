use rayon::prelude::*;
use std::{borrow::Cow, f64::consts::TAU, ffi::c_char, mem::size_of, slice};
use vlab_hardware::{motion::MotionModel, nonlinear::NonlinearFields};
use vlab_primitives::error::Kind;
use vlab_primitives::lanes::{self, LANES, Lanes, Num};
use vlab_solvers::trajectory::path::{Fields, Path, each_batch};

use super::{check_disjoint, checked_len, guard_ffi, optional_cstr};

/// Request descriptor for `vlab_ffi_trajectory_encode`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiTrajectoryReq {
    pub n: usize,
    pub m: usize,
    pub channels: usize,
    pub xyz_m: *const f64,
    pub receive: *const f64,
    pub b0_hz: *const f64,
    pub r2star_per_s: *const f64,
    pub image: *const f64,
    pub k_per_m: *const f64,
    pub times_s: *const f64,
    pub field_model_json: *const c_char,
    pub motion_json: *const c_char,
    pub out_samples: *mut f64,
}

/// Zero-copy multi-coil trajectory receiver encoding from NumPy float64/complex128 buffers.
/// With `motion_json`, k moves in straight lines from sample to sample and starts at 0.
///
/// # Safety
/// `req` and all non-null buffer pointers inside `req` must reference valid C-contiguous memory
/// for their declared lengths, and `out_samples` must not alias any input buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vlab_ffi_trajectory_encode(
    req: *const FfiTrajectoryReq,
    err_buf: *mut c_char,
    err_len: usize,
) -> i32 {
    guard_ffi(err_buf, err_len, || {
        if req.is_null() {
            return Err(Kind::Usage.error("null request in vlab_ffi_trajectory_encode"));
        }
        let r = unsafe { *req };
        let (n, m, channels) = (r.n, r.m, r.channels);
        if n == 0 || m == 0 || channels == 0 {
            return Err(Kind::Usage.error("n, m, and channels must all be > 0"));
        }
        if r.xyz_m.is_null()
            || r.receive.is_null()
            || r.b0_hz.is_null()
            || r.r2star_per_s.is_null()
            || r.image.is_null()
            || r.k_per_m.is_null()
            || r.times_s.is_null()
            || r.out_samples.is_null()
        {
            return Err(Kind::Usage.error("null buffer pointer in vlab_ffi_trajectory_encode"));
        }
        let xyz_len = checked_len(&[n, 3], size_of::<f64>(), "xyz_m")?;
        let recv_len = checked_len(&[n, channels, 2], size_of::<f64>(), "receive")?;
        let img_len = checked_len(&[n, 2], size_of::<f64>(), "image")?;
        let k_len = checked_len(&[m, 3], size_of::<f64>(), "k_per_m")?;
        let out_len = checked_len(&[m, channels, 2], size_of::<f64>(), "out_samples")?;
        let out_bytes = out_len * size_of::<f64>();
        for (ptr, len) in [
            (r.xyz_m, xyz_len),
            (r.receive, recv_len),
            (r.b0_hz, n),
            (r.r2star_per_s, n),
            (r.image, img_len),
            (r.k_per_m, k_len),
            (r.times_s, m),
        ] {
            check_disjoint(
                r.out_samples.cast(),
                out_bytes,
                ptr.cast(),
                len * size_of::<f64>(),
                "vlab_ffi_trajectory_encode",
            )?;
        }
        let xyz = unsafe { slice::from_raw_parts(r.xyz_m, xyz_len) };
        let recv = unsafe { slice::from_raw_parts(r.receive, recv_len) };
        let b0 = unsafe { slice::from_raw_parts(r.b0_hz, n) };
        let r2 = unsafe { slice::from_raw_parts(r.r2star_per_s, n) };
        let img = unsafe { slice::from_raw_parts(r.image, img_len) };
        let k_arr = unsafe { slice::from_raw_parts(r.k_per_m, k_len) };
        let t_arr = unsafe { slice::from_raw_parts(r.times_s, m) };
        let out = unsafe { slice::from_raw_parts_mut(r.out_samples, out_len) };

        if !xyz
            .iter()
            .chain(recv)
            .chain(b0)
            .chain(r2)
            .chain(img)
            .chain(k_arr)
            .chain(t_arr)
            .all(|v| v.is_finite())
        {
            return Err(Kind::Usage.error("nonfinite input in vlab_ffi_trajectory_encode"));
        }
        if r2.iter().any(|&v| v < 0.0) {
            return Err(
                Kind::Usage.error("r2star_per_s must be >= 0 in vlab_ffi_trajectory_encode")
            );
        }

        if t_arr.iter().any(|&v| v < 0.0) {
            return Err(Kind::Usage.error("times_s must be >= 0 in vlab_ffi_trajectory_encode"));
        }

        let nl: Option<NonlinearFields> = match optional_cstr(r.field_model_json)? {
            Some(s) => {
                let f: NonlinearFields = serde_json::from_str(s)
                    .map_err(|e| Kind::Usage.error(format!("invalid field_model_json: {e}")))?;
                f.validate()?;
                Some(f)
            }
            None => None,
        };
        let motion: Option<MotionModel> = match optional_cstr(r.motion_json)? {
            Some(s) => {
                let mot: MotionModel = serde_json::from_str(s)
                    .map_err(|e| Kind::Usage.error(format!("invalid motion_json: {e}")))?;
                mot.validate()?;
                if mot.is_static() { None } else { Some(mot) }
            }
            None => None,
        };

        // Pre-multiply image[i] * receive[i, ch] once in O(N * C) to save M * N complex multiplies.
        let mut w_recv = vec![0.0_f64; recv_len];
        for i in 0..n {
            let (ir, ii) = (img[2 * i], img[2 * i + 1]);
            let base = i * channels * 2;
            for ch in 0..channels {
                let sr = recv[base + 2 * ch];
                let si = recv[base + 2 * ch + 1];
                w_recv[base + 2 * ch] = ir * sr - ii * si;
                w_recv[base + 2 * ch + 1] = ir * si + ii * sr;
            }
        }
        let uniform_r2 = r2.iter().all(|&v| v == r2[0]).then_some(r2[0]);

        let finite = |out: &[f64]| {
            if out.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(Kind::Unsettled.error("nonfinite receiver signal"))
            }
        };

        if let Some(mot) = &motion {
            let k: Vec<[f64; 3]> = k_arr.as_chunks::<3>().0.to_vec();
            let path = Path::through(&k, t_arr, &[0, m])?;
            let fields = Fields { nonlinear: nl.as_ref(), concomitant: None, origin_s: 0.0 };
            let point = |i: usize| (mot, [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]]);
            out.fill(0.0);
            each_batch(n, m, &[(&path, 0..m)], &fields, point, |points, phases| {
                out.par_chunks_exact_mut(channels * 2).enumerate().for_each(|(j, row)| {
                    let t = t_arr[j];
                    for (own, i) in phases.chunks_exact(m).zip(points.clone()) {
                        let (s, c) = (-TAU * (own[j] + t * b0[i])).sin_cos();
                        let gain = (-t * r2[i]).exp();
                        let (ec, es) = (gain * c, gain * s);
                        let source = &w_recv[i * channels * 2..][..channels * 2];
                        for (o, w) in
                            row.as_chunks_mut::<2>().0.iter_mut().zip(source.as_chunks::<2>().0)
                        {
                            o[0] += ec * w[0] - es * w[1];
                            o[1] += ec * w[1] + es * w[0];
                        }
                    }
                });
            })?;
            return finite(out);
        }

        let dyn_ints: Vec<Vec<f64>> =
            nl.as_ref().map_or_else(Vec::new, |f| f.precompute_dynamic_integrals(t_arr));

        // SoA coordinates for contiguous 4-wide SIMD/ILP evaluation in the hot k-space loop.
        let (mut px, mut py, mut pz) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        match &nl {
            Some(f) => {
                for i in 0..n {
                    let p = f.phi([xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]]);
                    px.push(p[0]);
                    py.push(p[1]);
                    pz.push(p[2]);
                }
            }
            None => {
                for i in 0..n {
                    px.push(xyz[3 * i]);
                    py.push(xyz[3 * i + 1]);
                    pz.push(xyz[3 * i + 2]);
                }
            }
        }
        let b0_eff: Cow<'_, [f64]> = match &nl {
            Some(f) => Cow::Owned(
                (0..n)
                    .map(|i| b0[i] + f.static_b0([xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]]))
                    .collect(),
            ),
            None => Cow::Borrowed(b0),
        };
        let b0_s: &[f64] = &b0_eff;
        let dyn_sens: Vec<Vec<f64>> = match &nl {
            Some(f) if !f.dynamic_b0.is_empty() => f
                .dynamic_b0
                .iter()
                .map(|ch| {
                    (0..n)
                        .map(|i| {
                            let pt = [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]];
                            ch.terms.iter().map(|p| p.eval(pt)).sum()
                        })
                        .collect()
                })
                .collect(),
            _ => Vec::new(),
        };

        out.par_chunks_exact_mut(channels * 2).enumerate().for_each(|(idx, row)| {
            row.fill(0.0);
            let qx = k_arr[3 * idx];
            let qy = k_arr[3 * idx + 1];
            let qz = k_arr[3 * idx + 2];
            let t = t_arr[idx];
            let n_vec = n - (n % LANES);
            let mut i = 0;
            while i < n_vec {
                let turns: [f64; LANES] = std::array::from_fn(|l| {
                    let j = i + l;
                    let mut dyn_c = 0.0;
                    for (ci, sens_c) in dyn_sens.iter().enumerate() {
                        dyn_c += sens_c[j] * dyn_ints[ci][idx];
                    }
                    -(qx * px[j] + qy * py[j] + qz * pz[j] + t * b0_s[j] + dyn_c)
                });
                let (s_arr, c_arr) = if turns.iter().all(|v| v.abs() < 1e12) {
                    let (sv, cv) = Lanes(turns).sin_cos_turns();
                    (sv.0, cv.0)
                } else {
                    let sc = turns.map(|v| (TAU * v).sin_cos());
                    (sc.map(|p| p.0), sc.map(|p| p.1))
                };
                let gains = if uniform_r2.is_some() {
                    [1.0; LANES]
                } else {
                    lanes::exp([-t * r2[i], -t * r2[i + 1], -t * r2[i + 2], -t * r2[i + 3]])
                };
                for l in 0..LANES {
                    let ec = gains[l] * c_arr[l];
                    let es = gains[l] * s_arr[l];
                    let rbase = (i + l) * channels * 2;
                    for ch in 0..channels {
                        let wr = w_recv[rbase + 2 * ch];
                        let wi = w_recv[rbase + 2 * ch + 1];
                        row[2 * ch] += ec * wr - es * wi;
                        row[2 * ch + 1] += ec * wi + es * wr;
                    }
                }
                i += LANES;
            }
            while i < n {
                let mut dyn_c = 0.0;
                for (ci, sens_c) in dyn_sens.iter().enumerate() {
                    dyn_c += sens_c[i] * dyn_ints[ci][idx];
                }
                let phase = -TAU * (qx * px[i] + qy * py[i] + qz * pz[i] + t * b0_s[i] + dyn_c);
                let (s, c) = phase.sin_cos();
                let (ec, es) = if uniform_r2.is_some() {
                    (c, s)
                } else {
                    let g = (-t * r2[i]).exp();
                    (g * c, g * s)
                };
                let rbase = i * channels * 2;
                for ch in 0..channels {
                    let wr = w_recv[rbase + 2 * ch];
                    let wi = w_recv[rbase + 2 * ch + 1];
                    row[2 * ch] += ec * wr - es * wi;
                    row[2 * ch + 1] += ec * wi + es * wr;
                }
                i += 1;
            }
            if let Some(r2_0) = uniform_r2 {
                let g = (-t * r2_0).exp();
                for v in row.iter_mut() {
                    *v *= g;
                }
            }
        });
        finite(out)
    })
}
