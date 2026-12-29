//! Optional single-precision Apple Metal GPU kernels on macOS:
//! - `encode`: fast static linear receiver encoding
//! - `encode_extended`: nonlinear gradients Phi(r), static/dynamic B0 shims, B0 eddy & Maxwell
//! - `ptx_excite_gpu`: 3D parallel multi-channel pTx Bloch excitation (1 thread per voxel)

use super::*;
use std::ffi::{CStr, c_char};
use vlab_hardware::concomitant::Concomitant;

#[repr(C)]
struct ExtendedParamsC {
    n: u32,
    channels: u32,
    m: u32,
    n_dyn: u32,
    has_maxwell: u32,
    maxwell_scale: f32,
    alpha: f32,
    alpha_comp: f32,
}

#[repr(C)]
struct PtxGpuParamsC {
    n: u32,
    samples: u32,
    channels: u32,
    has_grad: u32,
    substeps: u32,
    dt_sub: f32,
    e1_half: f32,
    e2_half: f32,
    rec_half: f32,
    gamma_hz_per_t: f32,
}

unsafe extern "C" {
    fn vlab_encode(
        shader: *const u8,
        length: usize,
        n: u32,
        m: u32,
        channels: u32,
        points: *const [f32; 4],
        decay: *const f32,
        source: *const [f32; 2],
        samples: *const [f32; 4],
        result: *mut [f32; 2],
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_encode_extended(
        shader: *const u8,
        length: usize,
        params: *const ExtendedParamsC,
        mapped_b0: *const [f32; 4],
        orig_r2: *const [f32; 4],
        source: *const [f32; 2],
        samples: *const [f32; 4],
        b0_eddy: *const f32,
        maxwell: *const f32,
        dyn_sens: *const f32,
        dyn_int: *const f32,
        result: *mut [f32; 2],
        message: *mut c_char,
        size: usize,
    ) -> i32;

    fn vlab_ptx_excite_gpu(
        shader: *const u8,
        length: usize,
        params: *const PtxGpuParamsC,
        xyz_b0: *const [f32; 4],
        hz_per_volt: *const [f32; 2],
        volts: *const [f32; 2],
        grad_eddy: *const [f32; 4],
        out_m: *mut [f32; 4],
        message: *mut c_char,
        size: usize,
    ) -> i32;
}

const SHADER: &[u8] = include_bytes!("encode.metal");

pub(super) fn encode(
    scan: &Acquisition,
    k: &[Vec3],
    times: &[f64],
    image: &[Complex],
) -> Result<Vec<Vec<Complex>>, Error> {
    let (n, m, channels) = (image.len(), k.len(), scan.receive[0].len());
    let pack = |v: &[Vec3], w: &[f64]| -> Vec<[f32; 4]> {
        v.iter().zip(w).map(|(&[x, y, z], &t)| [x, y, z, t].map(|a| a as f32)).collect()
    };
    let points = pack(&scan.xyz_m, &scan.b0_hz);
    let samples = pack(k, times);
    let decay: Vec<f32> = scan.r2star_per_s.iter().map(|&v| v as f32).collect();
    let source: Vec<[f32; 2]> = scan
        .receive
        .iter()
        .zip(image)
        .flat_map(|(coils, &x)| coils.iter().map(move |&s| product(x, s).map(|v| v as f32)))
        .collect();
    if !points
        .iter()
        .chain(&samples)
        .flatten()
        .chain(&decay)
        .chain(source.iter().flatten())
        .all(|v| v.is_finite())
    {
        return Err(Kind::Refused.error("inputs exceed single precision range"));
    }
    let out_len = m
        .checked_mul(channels)
        .ok_or_else(|| Kind::Usage.error("Metal trajectory output length overflow"))?;
    let n_u32 = u32::try_from(n)
        .map_err(|_| Kind::Usage.error("too many points for Metal trajectory encode"))?;
    let m_u32 = u32::try_from(m)
        .map_err(|_| Kind::Usage.error("too many samples for Metal trajectory encode"))?;
    let ch_u32 = u32::try_from(channels)
        .map_err(|_| Kind::Usage.error("too many channels for Metal trajectory encode"))?;
    let mut result = vec![[f32::NAN; 2]; out_len];
    let mut message = [0; 1024];
    assert_eq!((points.len(), samples.len(), decay.len(), source.len()), (n, m, n, n * channels));
    let status = unsafe {
        vlab_encode(
            SHADER.as_ptr(),
            SHADER.len(),
            n_u32,
            m_u32,
            ch_u32,
            points.as_ptr(),
            decay.as_ptr(),
            source.as_ptr(),
            samples.as_ptr(),
            result.as_mut_ptr(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal: {reason}")));
    }
    if !result.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("nonfinite Metal receiver signal"));
    }
    Ok(result
        .chunks_exact(channels)
        .map(|r| r.iter().map(|c| c.map(f64::from)).collect())
        .collect())
}

/// Extended Metal GPU encoding supporting nonlinear Phi(r), static/dynamic B0 shims,
/// B0 eddy currents, and concomitant Maxwell fields.
pub(super) fn encode_extended(
    scan: &Acquisition,
    k: &[Vec3],
    times: &[f64],
    image: &[Complex],
    (sample_offset, origin_s): (usize, f64),
) -> Result<Vec<Vec<Complex>>, Error> {
    let (n, m, channels) = (image.len(), k.len(), scan.receive[0].len());
    let nl = scan.nonlinear.as_ref();
    let mapped_b0: Vec<[f32; 4]> = scan
        .xyz_m
        .iter()
        .zip(&scan.b0_hz)
        .map(|(&r, &b0)| {
            let p = nl.map_or(r, |f| f.phi(r));
            let b = b0 + nl.map_or(0.0, |f| f.static_b0(r));
            [p[0] as f32, p[1] as f32, p[2] as f32, b as f32]
        })
        .collect();
    let orig_r2: Vec<[f32; 4]> = scan
        .xyz_m
        .iter()
        .zip(&scan.r2star_per_s)
        .map(|(&r, &r2)| [r[0] as f32, r[1] as f32, r[2] as f32, r2 as f32])
        .collect();
    let source: Vec<[f32; 2]> = scan
        .receive
        .iter()
        .zip(image)
        .flat_map(|(coils, &x)| coils.iter().map(move |&s| product(x, s).map(|v| v as f32)))
        .collect();
    let samples: Vec<[f32; 4]> = k
        .iter()
        .zip(times)
        .map(|(&q, &t)| [q[0] as f32, q[1] as f32, q[2] as f32, t as f32])
        .collect();
    let b0_eddy: Vec<f32> = match &scan.b0_eddy_cycles {
        Some(c) => (0..m).map(|idx| c[sample_offset + idx] as f32).collect(),
        None => vec![0.0_f32; m],
    };
    let (has_maxwell, maxwell_scale, alpha, maxwell_buf) =
        match (scan.concomitant, &scan.maxwell_moments) {
            (Some(Concomitant { b0_t, alpha, z0_m }), Some(mw)) => {
                if z0_m[0] != 0.0 || z0_m[1] != 0.0 {
                    return Err(Kind::Refused.error(
                        "asymmetric concomitant z0_m is not supported on Metal GPU; run on CPU",
                    ));
                }
                let mut buf = Vec::with_capacity(6 * m);
                for idx in 0..m {
                    let mm = mw[sample_offset + idx];
                    for v in [mm.xx, mm.yy, mm.zz, mm.xy, mm.xz, mm.yz] {
                        buf.push(v as f32);
                    }
                }
                (1u32, (GAMMA_HZ_PER_T / (2.0 * b0_t)) as f32, alpha as f32, buf)
            }
            _ => (0u32, 0.0_f32, 0.5_f32, Vec::new()),
        };

    let n_dyn = nl.map_or(0, |f| f.dynamic_b0.len());
    let mut dyn_sens = Vec::with_capacity(n_dyn * n);
    let mut dyn_int = Vec::with_capacity(n_dyn * m);
    if let Some(f) = nl
        && n_dyn > 0
    {
        for ch in &f.dynamic_b0 {
            for &r in &scan.xyz_m {
                let s: f64 = ch.terms.iter().map(|p| p.eval(r)).sum();
                dyn_sens.push(s as f32);
            }
        }
        let ints = dynamic_integrals(f, times, origin_s);
        for row in ints {
            for v in row {
                dyn_int.push(v as f32);
            }
        }
    }

    if !mapped_b0
        .iter()
        .chain(&orig_r2)
        .chain(&samples)
        .flatten()
        .chain(source.iter().flatten())
        .chain(&b0_eddy)
        .chain(&maxwell_buf)
        .chain(&dyn_sens)
        .chain(&dyn_int)
        .all(|v| v.is_finite())
    {
        return Err(Kind::Refused.error("extended Metal inputs exceed single precision range"));
    }

    let out_len = m
        .checked_mul(channels)
        .ok_or_else(|| Kind::Usage.error("extended Metal output length overflow"))?;
    let params = ExtendedParamsC {
        n: u32::try_from(n).map_err(|_| Kind::Usage.error("too many points for Metal"))?,
        channels: u32::try_from(channels)
            .map_err(|_| Kind::Usage.error("too many channels for Metal"))?,
        m: u32::try_from(m).map_err(|_| Kind::Usage.error("too many samples for Metal"))?,
        n_dyn: u32::try_from(n_dyn)
            .map_err(|_| Kind::Usage.error("too many dynamic B0 channels for Metal"))?,
        has_maxwell,
        maxwell_scale,
        alpha,
        alpha_comp: 1.0 - alpha,
    };
    let mut result = vec![[f32::NAN; 2]; out_len];
    let mut message = [0; 1024];
    let status = unsafe {
        vlab_encode_extended(
            SHADER.as_ptr(),
            SHADER.len(),
            &params,
            mapped_b0.as_ptr(),
            orig_r2.as_ptr(),
            source.as_ptr(),
            samples.as_ptr(),
            b0_eddy.as_ptr(),
            maxwell_buf.as_ptr(),
            dyn_sens.as_ptr(),
            dyn_int.as_ptr(),
            result.as_mut_ptr(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal: {reason}")));
    }
    if !result.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("nonfinite Metal extended receiver signal"));
    }
    Ok(result
        .chunks_exact(channels)
        .map(|r| r.iter().map(|c| c.map(f64::from)).collect())
        .collect())
}

/// Arguments for parallel 3D multi-channel pTx Bloch excitation on Apple Metal GPU.
pub struct MetalPtxArgs<'a> {
    pub xyz: &'a [Vec3],
    pub b0_hz: &'a [f64],
    pub hz_per_volt: &'a [Complex],
    pub volts: &'a [Complex],
    pub channels: usize,
    pub samples: usize,
    pub dt_s: f64,
    pub grad_t_m: Option<&'a [Vec3]>,
    pub b0_eddy_hz: Option<&'a [f64]>,
    pub t1_s: f64,
    pub t2_s: f64,
}

/// Parallel 3D multi-channel pTx 1-pool Bloch excitation on Apple Metal GPU (1 thread per voxel).
pub fn ptx_excite_gpu(args: &MetalPtxArgs<'_>) -> Result<Vec<[f64; 6]>, Error> {
    let MetalPtxArgs {
        xyz,
        b0_hz,
        hz_per_volt,
        volts,
        channels,
        samples,
        dt_s,
        grad_t_m,
        b0_eddy_hz,
        t1_s,
        t2_s,
    } = *args;
    let n = xyz.len();
    if channels == 0 || channels > 16 || samples == 0 || n == 0 {
        return Err(Kind::Usage.error("invalid Metal pTx excitation dimensions"));
    }
    if b0_hz.len() != n
        || hz_per_volt.len() != n.saturating_mul(channels)
        || volts.len() != samples.saturating_mul(channels)
        || grad_t_m.is_some_and(|gs| gs.len() != samples)
        || b0_eddy_hz.is_some_and(|es| es.len() != samples)
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !t1_s.is_finite()
        || t1_s <= 0.0
        || !t2_s.is_finite()
        || t2_s <= 0.0
    {
        return Err(Kind::Usage.error("invalid Metal pTx excitation slice lengths or timings"));
    }
    let n_u32 = u32::try_from(n).map_err(|_| Kind::Refused.error("too many voxels for Metal"))?;
    let samples_u32 =
        u32::try_from(samples).map_err(|_| Kind::Refused.error("too many samples for Metal"))?;
    let xyz_b0: Vec<[f32; 4]> = xyz
        .iter()
        .zip(b0_hz)
        .map(|(&r, &b)| [r[0] as f32, r[1] as f32, r[2] as f32, b as f32])
        .collect();
    let sens: Vec<[f32; 2]> = hz_per_volt.iter().map(|&[r, i]| [r as f32, i as f32]).collect();
    let drv: Vec<[f32; 2]> = volts.iter().map(|&[r, i]| [r as f32, i as f32]).collect();
    let has_grad = u32::from(grad_t_m.is_some() || b0_eddy_hz.is_some());
    let grad_eddy: Vec<[f32; 4]> = if has_grad != 0 {
        (0..samples)
            .map(|j| {
                let g = grad_t_m.map_or([0.0; 3], |gs| gs[j]);
                let e = b0_eddy_hz.map_or(0.0, |es| es[j]);
                [g[0] as f32, g[1] as f32, g[2] as f32, e as f32]
            })
            .collect()
    } else {
        Vec::new()
    };
    if !xyz_b0.iter().flatten().all(|v| v.is_finite())
        || !sens.iter().flatten().all(|v| v.is_finite())
        || !drv.iter().flatten().all(|v| v.is_finite())
        || !grad_eddy.iter().flatten().all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("Metal pTx excitation input overflows f32 or is non-finite"));
    }
    let substeps_f = (dt_s / 10e-6).ceil().max(1.0);
    if !substeps_f.is_finite() || substeps_f > 4096.0 {
        return Err(Kind::Refused.error("Metal pTx dt_s requires too many substeps"));
    }
    let substeps = substeps_f as u32;
    let dt_sub = dt_s / f64::from(substeps);
    let x1_half = 0.5 * dt_sub / t1_s;
    let e1_half = (-x1_half).exp() as f32;
    let e2_half = (-0.5 * dt_sub / t2_s).exp() as f32;
    let rec_half = -(-x1_half).exp_m1() as f32;

    let params = PtxGpuParamsC {
        n: n_u32,
        samples: samples_u32,
        channels: channels as u32,
        has_grad,
        substeps,
        dt_sub: dt_sub as f32,
        e1_half,
        e2_half,
        rec_half,
        gamma_hz_per_t: GAMMA_HZ_PER_T as f32,
    };
    let mut out_m = vec![[f32::NAN; 4]; n];
    let mut message = [0; 1024];
    let status = unsafe {
        vlab_ptx_excite_gpu(
            SHADER.as_ptr(),
            SHADER.len(),
            &params,
            xyz_b0.as_ptr(),
            sens.as_ptr(),
            drv.as_ptr(),
            grad_eddy.as_ptr(),
            out_m.as_mut_ptr(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        let reason = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
        return Err(Kind::Refused.error(format!("Metal pTx: {reason}")));
    }
    if !out_m.iter().flatten().all(|v| v.is_finite()) {
        return Err(Kind::Unsettled.error("nonfinite Metal pTx state"));
    }
    Ok(out_m
        .into_iter()
        .map(|[mx, my, mz, _]| [f64::from(mx), f64::from(my), f64::from(mz), 0.0, 0.0, 1.0])
        .collect())
}
