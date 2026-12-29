//! Exact 3D Fourier-space magnetic susceptibility dipole convolution (`chi_ppm -> dB0_hz`).
//!
//! Implements the Salomir (2003) / Marques & Bowtell (2005) k-space Lorentz-sphere dipole kernel:
//! `D(k) = 1/3 - (k . b0_hat)^2 / ||k||^2`, with `D(0) = 0`,
//! `dB0(r) [Hz] = (gamma / 2 pi) * B0 * 1e-6 * IFFT(D(k) * FFT(chi_ppm))`.
//!
//! Uses `vlab`'s arbitrary-length 3D FFT (radix-2 + Bluestein), optional 2x zero-padding to
//! suppress periodic boundary wrap-around, and configurable `Nucleus` gyromagnetic ratio.

use super::recon::fft_3d;
use rayon::prelude::*;
use vlab_primitives::Nucleus;
use vlab_primitives::error::{Error, Kind};

/// Compute the 3D magnetic field perturbation `dB0` (in Hz, Pulseq `+B0` sign) from a 3D
/// volume magnetic susceptibility distribution `chi_ppm` (in ppm, row-major `[z][y][x]`).
///
/// - `dims`: `[nx, ny, nz]` (all `>= 1`)
/// - `fov_m`: `[fov_x, fov_y, fov_z]` in metres (all `> 0`)
/// - `field_t`: main magnetic field strength `B0` in tesla (`> 0`)
/// - `b0_dir`: unit/nonzero direction of `B0` (e.g. `[0.0, 0.0, 1.0]`)
/// - `zero_pad`: when `true`, pads each axis with size `> 1` to `2 * n` before convolution and
///   crops back to `dims` so non-periodic objects (e.g. spheres, heads) avoid wrap-around aliases.
pub fn dipole_field_hz(
    chi_ppm: &[f64],
    dims: [usize; 3],
    fov_m: [f64; 3],
    field_t: f64,
    b0_dir: [f64; 3],
    zero_pad: bool,
    nucleus: Nucleus,
) -> Result<Vec<f64>, Error> {
    if dims.contains(&0) {
        return Err(Kind::Usage.error("dipole_field_hz: dims must all be >= 1"));
    }
    if !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Kind::Usage.error("dipole_field_hz: fov_m must be finite and > 0"));
    }
    if !field_t.is_finite() || field_t <= 0.0 {
        return Err(Kind::Usage.error("dipole_field_hz: field_t must be finite and > 0"));
    }
    let b_norm = (b0_dir[0] * b0_dir[0] + b0_dir[1] * b0_dir[1] + b0_dir[2] * b0_dir[2]).sqrt();
    if !b_norm.is_finite() || b_norm <= 0.0 {
        return Err(Kind::Usage.error("dipole_field_hz: b0_dir must be finite and nonzero"));
    }
    let b_hat = [b0_dir[0] / b_norm, b0_dir[1] / b_norm, b0_dir[2] / b_norm];
    let n_orig = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if chi_ppm.len() != n_orig || !chi_ppm.iter().all(|v| v.is_finite()) {
        return Err(
            Kind::Usage.error("dipole_field_hz: chi_ppm must be finite and match nx * ny * nz")
        );
    }
    let gamma_hz_per_t = nucleus.gamma_hz_per_t()?;

    let pdims = if zero_pad {
        [
            if dims[0] > 1 { dims[0] * 2 } else { 1 },
            if dims[1] > 1 { dims[1] * 2 } else { 1 },
            if dims[2] > 1 { dims[2] * 2 } else { 1 },
        ]
    } else {
        dims
    };
    let n_pad = pdims[0].saturating_mul(pdims[1]).saturating_mul(pdims[2]);
    if n_pad > 16_777_216 {
        return Err(Kind::Refused.error("dipole_field_hz: padded 3D grid exceeds 16M voxels"));
    }
    let mut buf = vec![[0.0_f64; 2]; n_pad];
    let [nx, ny, nz] = dims;
    let [px, py, pz] = pdims;
    for iz in 0..nz {
        for iy in 0..ny {
            let src_off = (iz * ny + iy) * nx;
            let dst_off = (iz * py + iy) * px;
            for ix in 0..nx {
                buf[dst_off + ix][0] = chi_ppm[src_off + ix];
            }
        }
    }

    fft_3d(&mut buf, pdims, false);

    // Physical voxel spacing stays unchanged under zero-padding, so k-space step is
    // `dk_a = 1 / (pdims[a] * dx_a) = dims[a] / (pdims[a] * fov_m[a])`.
    let dk = [
        dims[0] as f64 / (px as f64 * fov_m[0]),
        dims[1] as f64 / (py as f64 * fov_m[1]),
        dims[2] as f64 / (pz as f64 * fov_m[2]),
    ];
    let freq = |i: usize, n: usize, step: f64| -> f64 {
        let m = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
        m * step
    };
    let scale = gamma_hz_per_t * field_t * 1e-6;
    buf.par_chunks_exact_mut(py * px).enumerate().for_each(|(iz, slice)| {
        let kz = freq(iz, pz, dk[2]);
        let nyq_z = pz.is_multiple_of(2) && iz == pz / 2;
        for iy in 0..py {
            let ky = freq(iy, py, dk[1]);
            let nyq_y = py.is_multiple_of(2) && iy == py / 2;
            let row_off = iy * px;
            for ix in 0..px {
                let kx = freq(ix, px, dk[0]);
                let nyq_x = px.is_multiple_of(2) && ix == px / 2;
                let k2 = kx * kx + ky * ky + kz * kz;
                let d_k = if k2 > 0.0 {
                    // Symmetrize (k . b_hat)^2 over +/-k_a on any Nyquist plane so D(-k) == D(k)
                    // and the inverse FFT of a real susceptibility map remains strictly real.
                    let (mut kb_reg, mut kb2_nyq) = (0.0, 0.0);
                    for (t, nyq) in
                        [(kx * b_hat[0], nyq_x), (ky * b_hat[1], nyq_y), (kz * b_hat[2], nyq_z)]
                    {
                        if nyq {
                            kb2_nyq += t * t;
                        } else {
                            kb_reg += t;
                        }
                    }
                    let kb2 = kb_reg * kb_reg + kb2_nyq;
                    (1.0 / 3.0 - kb2 / k2) * scale
                } else {
                    0.0
                };
                slice[row_off + ix][0] *= d_k;
                slice[row_off + ix][1] *= d_k;
            }
        }
    });

    fft_3d(&mut buf, pdims, true);

    let mut out = vec![0.0_f64; n_orig];
    for iz in 0..nz {
        for iy in 0..ny {
            let src_off = (iz * py + iy) * px;
            let dst_off = (iz * ny + iy) * nx;
            for ix in 0..nx {
                out[dst_off + ix] = buf[src_off + ix][0];
            }
        }
    }
    Ok(out)
}

/// Precomputed 6-component Salomir/Marques-Bowtell dipole basis for exact O(1) evaluation of
/// susceptibility-induced `dB0(r0, t)` under arbitrary 3D rigid-body head rotation `R(t)`.
///
/// With the laboratory `B0` direction expressed in the object's rest frame as
/// `b'(t) = R(t)^T [0, 0, 1] = [bx, by, bz]` (`||b'|| = 1`), the dipole kernel decomposes
/// identically into 6 static k-space terms:
/// ```text
/// D(k; b') = 1/3 - (k . b')^2 / ||k||^2
///          = bx^2 (1/3 - kx^2/k^2) + by^2 (1/3 - ky^2/k^2) + bz^2 (1/3 - kz^2/k^2)
///          + bx*by (-2 kx ky / k^2) + bx*bz (-2 kx kz / k^2) + by*bz (-2 ky kz / k^2)
/// ```
/// One forward 3D FFT of `chi_ppm` and 6 inverse 3D FFTs precompute the 6 real basis volumes
/// `[Phi_xx, Phi_yy, Phi_zz, Phi_xy, Phi_xz, Phi_yz]` (in Hz), so evaluating `dB0(r0, t)` at
/// any rotation angle costs just 6 multiply-adds per spin.
#[derive(Clone, Debug)]
pub struct RotatingDipoleBasis {
    pub dims: [usize; 3],
    /// Six basis volumes `[xx, yy, zz, xy, xz, yz]` in Hz, each of length `nx * ny * nz`.
    pub fields: [Vec<f64>; 6],
}

impl RotatingDipoleBasis {
    /// Precompute the 6-term rotating dipole basis from `chi_ppm`.
    pub fn from_chi(
        chi_ppm: &[f64],
        dims: [usize; 3],
        fov_m: [f64; 3],
        field_t: f64,
        zero_pad: bool,
        nucleus: Nucleus,
    ) -> Result<Self, Error> {
        if dims.contains(&0) {
            return Err(Kind::Usage.error("RotatingDipoleBasis: dims must all be >= 1"));
        }
        if !fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Kind::Usage.error("RotatingDipoleBasis: fov_m must be finite and > 0"));
        }
        if !field_t.is_finite() || field_t <= 0.0 {
            return Err(Kind::Usage.error("RotatingDipoleBasis: field_t must be finite and > 0"));
        }
        let n_orig = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        if chi_ppm.len() != n_orig || !chi_ppm.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage
                .error("RotatingDipoleBasis: chi_ppm must be finite and match nx * ny * nz"));
        }
        let gamma_hz_per_t = nucleus.gamma_hz_per_t()?;
        let pdims = if zero_pad {
            [
                if dims[0] > 1 { dims[0] * 2 } else { 1 },
                if dims[1] > 1 { dims[1] * 2 } else { 1 },
                if dims[2] > 1 { dims[2] * 2 } else { 1 },
            ]
        } else {
            dims
        };
        let n_pad = pdims[0].saturating_mul(pdims[1]).saturating_mul(pdims[2]);
        if n_pad > 16_777_216 {
            return Err(Kind::Refused.error("RotatingDipoleBasis: padded 3D grid exceeds 16M"));
        }
        let [nx, ny, nz] = dims;
        let [px, py, pz] = pdims;
        let mut chi_k = vec![[0.0_f64; 2]; n_pad];
        for iz in 0..nz {
            for iy in 0..ny {
                let src_off = (iz * ny + iy) * nx;
                let dst_off = (iz * py + iy) * px;
                for ix in 0..nx {
                    chi_k[dst_off + ix][0] = chi_ppm[src_off + ix];
                }
            }
        }
        fft_3d(&mut chi_k, pdims, false);

        let dk = [
            dims[0] as f64 / (px as f64 * fov_m[0]),
            dims[1] as f64 / (py as f64 * fov_m[1]),
            dims[2] as f64 / (pz as f64 * fov_m[2]),
        ];
        let freq = |i: usize, n: usize, step: f64| -> f64 {
            let m = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
            m * step
        };
        let scale = gamma_hz_per_t * field_t * 1e-6;

        let mut fields: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0_f64; n_orig]);
        let mut buf = vec![[0.0_f64; 2]; n_pad];
        // Pack two real dipole basis components into one complex IFFT (`(D_a + i D_b) * chi_k`),
        // halving 6 inverse 3D FFTs to 3 and reusing one shared `Fft3dPlan`.
        let kernel = |comp: usize,
                      kx: f64,
                      ky: f64,
                      kz: f64,
                      k2: f64,
                      nyq_x: bool,
                      nyq_y: bool,
                      nyq_z: bool|
         -> f64 {
            if k2 <= 0.0 {
                return 0.0;
            }
            let k = match comp {
                0 => 1.0 / 3.0 - (kx * kx) / k2,
                1 => 1.0 / 3.0 - (ky * ky) / k2,
                2 => 1.0 / 3.0 - (kz * kz) / k2,
                3 => {
                    if nyq_x || nyq_y {
                        0.0
                    } else {
                        -2.0 * kx * ky / k2
                    }
                }
                4 => {
                    if nyq_x || nyq_z {
                        0.0
                    } else {
                        -2.0 * kx * kz / k2
                    }
                }
                _ => {
                    if nyq_y || nyq_z {
                        0.0
                    } else {
                        -2.0 * ky * kz / k2
                    }
                }
            };
            k * scale
        };
        for pair in 0..3 {
            let ca = 2 * pair;
            let cb = 2 * pair + 1;
            buf.par_chunks_exact_mut(py * px)
                .zip(chi_k.par_chunks_exact(py * px))
                .enumerate()
                .for_each(|(iz, (dst_slice, src_slice))| {
                    let kz = freq(iz, pz, dk[2]);
                    let nyq_z = pz.is_multiple_of(2) && iz == pz / 2;
                    for iy in 0..py {
                        let ky = freq(iy, py, dk[1]);
                        let nyq_y = py.is_multiple_of(2) && iy == py / 2;
                        let row_off = iy * px;
                        for ix in 0..px {
                            let kx = freq(ix, px, dk[0]);
                            let nyq_x = px.is_multiple_of(2) && ix == px / 2;
                            let k2 = kx * kx + ky * ky + kz * kz;
                            let da = kernel(ca, kx, ky, kz, k2, nyq_x, nyq_y, nyq_z);
                            let db = kernel(cb, kx, ky, kz, k2, nyq_x, nyq_y, nyq_z);
                            let src = src_slice[row_off + ix];
                            dst_slice[row_off + ix] =
                                [da * src[0] - db * src[1], da * src[1] + db * src[0]];
                        }
                    }
                });
            fft_3d(&mut buf, pdims, true);
            let (left, right) = fields.split_at_mut(cb);
            let out_a = &mut left[ca];
            let out_b = &mut right[0];
            for iz in 0..nz {
                for iy in 0..ny {
                    let src_off = (iz * py + iy) * px;
                    let dst_off = (iz * ny + iy) * nx;
                    for ix in 0..nx {
                        let [re, im] = buf[src_off + ix];
                        out_a[dst_off + ix] = re;
                        out_b[dst_off + ix] = im;
                    }
                }
            }
        }
        Ok(Self { dims, fields })
    }

    /// Evaluate `dB0` (Hz) at `voxel_idx` for a given unit field direction `b_obj = R(t)^T [0, 0, 1]`.
    #[inline]
    pub fn eval_voxel(&self, voxel_idx: usize, b_obj: [f64; 3]) -> f64 {
        let [bx, by, bz] = b_obj;
        bx * bx * self.fields[0][voxel_idx]
            + by * by * self.fields[1][voxel_idx]
            + bz * bz * self.fields[2][voxel_idx]
            + bx * by * self.fields[3][voxel_idx]
            + bx * bz * self.fields[4][voxel_idx]
            + by * bz * self.fields[5][voxel_idx]
    }

    /// Return the 6 interpolated dipole basis coefficients at `(voxel_idx, weight)` corners.
    #[inline]
    pub fn basis_at_corners(&self, corners: &[(usize, f64); 8]) -> [f64; 6] {
        let mut out = [0.0; 6];
        for &(idx, cw) in corners {
            if cw != 0.0 {
                for k in 0..6 {
                    out[k] += cw * self.fields[k][idx];
                }
            }
        }
        out
    }

    /// Evaluate the 6 basis values interpolated by `(voxel_idx, weight)` corners.
    #[inline]
    pub fn eval_corners(&self, corners: &[(usize, f64); 8], b_obj: [f64; 3]) -> f64 {
        let w = [
            b_obj[0] * b_obj[0],
            b_obj[1] * b_obj[1],
            b_obj[2] * b_obj[2],
            b_obj[0] * b_obj[1],
            b_obj[0] * b_obj[2],
            b_obj[1] * b_obj[2],
        ];
        let mut acc = 0.0;
        for &(idx, cw) in corners {
            if cw != 0.0 {
                let v = w[0] * self.fields[0][idx]
                    + w[1] * self.fields[1][idx]
                    + w[2] * self.fields[2][idx]
                    + w[3] * self.fields[3][idx]
                    + w[4] * self.fields[4][idx]
                    + w[5] * self.fields[5][idx];
                acc += cw * v;
            }
        }
        acc
    }
}
