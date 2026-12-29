//! Exact arbitrary-length 1D FFT (Cooley-Tukey radix-2 + Bluestein chirp-Z, zero crates).

use crate::complex::{cconj, cmul};
use std::f64::consts::{PI, TAU};

/// In-place radix-2 Cooley-Tukey FFT (`inverse == true` computes `sum x_k exp(+i 2 pi k n / N) / N`).
fn fft_radix2(buf: &mut [[f64; 2]], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * TAU / len as f64;
        let (ws, wc) = ang.sin_cos();
        let mut start = 0;
        while start < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let u = buf[start + k];
                let v = cmul(buf[start + k + half], [wr, wi]);
                buf[start + k] = [u[0] + v[0], u[1] + v[1]];
                buf[start + k + half] = [u[0] - v[0], u[1] - v[1]];
                let next_wr = wr * wc - wi * ws;
                wi = wr * ws + wi * wc;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / n as f64;
        for v in buf {
            v[0] *= inv;
            v[1] *= inv;
        }
    }
}

/// Exact `O(N log N)` 1D FFT for any length `N >= 1` (radix-2 fast path + Bluestein chirp-Z).
pub fn fft_1d(buf: &mut [[f64; 2]], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2(buf, inverse);
        return;
    }
    // Bluestein chirp-Z algorithm: exact for arbitrary non-power-of-two sizes.
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let ang = sign * PI * ((k * k) % (2 * n)) as f64 / n as f64;
        let (s, c) = ang.sin_cos();
        chirp.push([c, s]);
    }
    let mut a = vec![[0.0; 2]; m];
    let mut b = vec![[0.0; 2]; m];
    for k in 0..n {
        a[k] = cmul(buf[k], chirp[k]);
        let conj = cconj(chirp[k]);
        b[k] = conj;
        if k > 0 {
            b[m - k] = conj;
        }
    }
    fft_radix2(&mut a, false);
    fft_radix2(&mut b, false);
    for (av, bv) in a.iter_mut().zip(&b) {
        *av = cmul(*av, *bv);
    }
    fft_radix2(&mut a, true);
    let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
    for k in 0..n {
        let y = cmul(a[k], chirp[k]);
        buf[k] = [y[0] * scale, y[1] * scale];
    }
}

/// Precomputed Bluestein / radix-2 plan for repeated 1D forward or inverse FFTs of the same
/// length, avoiding per-row/per-column chirp & scratch allocations in 2D/3D transforms.
pub struct FftPlan {
    n: usize,
    inverse: bool,
    chirp: Vec<[f64; 2]>,
    b_fft: Vec<[f64; 2]>,
}

impl FftPlan {
    pub fn new(n: usize, inverse: bool) -> Self {
        if n <= 1 || n.is_power_of_two() {
            return Self { n, inverse, chirp: Vec::new(), b_fft: Vec::new() };
        }
        let m = (2 * n - 1).next_power_of_two();
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut chirp = Vec::with_capacity(n);
        for k in 0..n {
            let ang = sign * PI * ((k * k) % (2 * n)) as f64 / n as f64;
            let (s, c) = ang.sin_cos();
            chirp.push([c, s]);
        }
        let mut b_fft = vec![[0.0; 2]; m];
        for k in 0..n {
            let conj = cconj(chirp[k]);
            b_fft[k] = conj;
            if k > 0 {
                b_fft[m - k] = conj;
            }
        }
        fft_radix2(&mut b_fft, false);
        Self { n, inverse, chirp, b_fft }
    }

    pub fn run(&self, buf: &mut [[f64; 2]], a_scratch: &mut Vec<[f64; 2]>) {
        if self.n <= 1 {
            return;
        }
        if self.chirp.is_empty() {
            fft_radix2(buf, self.inverse);
            return;
        }
        let m = self.b_fft.len();
        a_scratch.clear();
        a_scratch.resize(m, [0.0; 2]);
        for k in 0..self.n {
            a_scratch[k] = cmul(buf[k], self.chirp[k]);
        }
        fft_radix2(a_scratch, false);
        for (av, &bv) in a_scratch.iter_mut().zip(&self.b_fft) {
            *av = cmul(*av, bv);
        }
        fft_radix2(a_scratch, true);
        let scale = if self.inverse { 1.0 / self.n as f64 } else { 1.0 };
        for k in 0..self.n {
            let y = cmul(a_scratch[k], self.chirp[k]);
            buf[k] = [y[0] * scale, y[1] * scale];
        }
    }
}

/// 2D complex FFT in-place on row-major `[iy * nx + ix]` buffer (`nx * ny` elements),
/// reusing caller-supplied 1D `FftPlan`s and scratch buffers (zero inner-loop allocations).
pub fn fft_2d_with_plans(
    buf: &mut [[f64; 2]],
    nx: usize,
    ny: usize,
    px: &FftPlan,
    py: &FftPlan,
    scratch: &mut Vec<[f64; 2]>,
    col: &mut [[f64; 2]],
) {
    debug_assert_eq!(buf.len(), nx * ny);
    debug_assert_eq!(col.len(), ny);
    if nx == 0 || ny == 0 {
        return;
    }
    for y in 0..ny {
        px.run(&mut buf[y * nx..(y + 1) * nx], scratch);
    }
    for x in 0..nx {
        for y in 0..ny {
            col[y] = buf[y * nx + x];
        }
        py.run(col, scratch);
        for y in 0..ny {
            buf[y * nx + x] = col[y];
        }
    }
}

/// 2D complex FFT in-place on row-major `[iy * nx + ix]` buffer (`nx * ny` elements).
pub fn fft_2d(buf: &mut [[f64; 2]], nx: usize, ny: usize, inverse: bool) {
    debug_assert_eq!(buf.len(), nx * ny);
    if nx == 0 || ny == 0 {
        return;
    }
    let px = FftPlan::new(nx, inverse);
    let py = FftPlan::new(ny, inverse);
    let mut scratch = Vec::new();
    let mut col = vec![[0.0; 2]; ny];
    fft_2d_with_plans(buf, nx, ny, &px, &py, &mut scratch, &mut col);
}

/// 3D complex FFT in-place on row-major `[iz][iy][ix]` buffer (`nx * ny * nz` elements).
pub fn fft_3d(buf: &mut [[f64; 2]], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    debug_assert_eq!(buf.len(), nx * ny * nz);
    if nx == 0 || ny == 0 || nz == 0 {
        return;
    }
    let mut scratch = Vec::new();
    if nx > 1 {
        let plan = FftPlan::new(nx, inverse);
        for row in buf.chunks_exact_mut(nx) {
            plan.run(row, &mut scratch);
        }
    }
    if ny > 1 {
        let plan = FftPlan::new(ny, inverse);
        let mut line = vec![[0.0; 2]; ny];
        for iz in 0..nz {
            let zoff = iz * ny * nx;
            for ix in 0..nx {
                for iy in 0..ny {
                    line[iy] = buf[zoff + iy * nx + ix];
                }
                plan.run(&mut line, &mut scratch);
                for iy in 0..ny {
                    buf[zoff + iy * nx + ix] = line[iy];
                }
            }
        }
    }
    if nz > 1 {
        let plan = FftPlan::new(nz, inverse);
        let mut line = vec![[0.0; 2]; nz];
        let plane = nx * ny;
        for xy in 0..plane {
            for iz in 0..nz {
                line[iz] = buf[iz * plane + xy];
            }
            plan.run(&mut line, &mut scratch);
            for iz in 0..nz {
                buf[iz * plane + xy] = line[iz];
            }
        }
    }
}

/// Reusable radix-2 Cooley-Tukey FFT plan with precomputed exact forward twiddles.
/// Sharing one plan across forward/inverse and multi-axis FFTs avoids repeated `sin_cos` calls.
pub struct Radix2Plan {
    n: usize,
    /// Exact forward twiddles `exp(-i * 2*pi*k / n)` for `k in 0..n/2`.
    twiddles: Vec<[f64; 2]>,
}

impl Radix2Plan {
    pub fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        if n <= 1 {
            return Self { n, twiddles: Vec::new() };
        }
        let half_n = n / 2;
        let step = -TAU / n as f64;
        let twiddles = (0..half_n)
            .map(|k| {
                let (s, c) = (step * k as f64).sin_cos();
                [c, s]
            })
            .collect();
        Self { n, twiddles }
    }

    pub fn run(&self, buf: &mut [[f64; 2]], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        if n <= 1 {
            return;
        }
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut len = 2;
        if inverse {
            while len <= n {
                let half = len / 2;
                let stride = n / len;
                for chunk in buf.chunks_exact_mut(len) {
                    for k in 0..half {
                        let [wr, nwi] = self.twiddles[k * stride];
                        let wi = -nwi;
                        let u = chunk[k];
                        let v = chunk[k + half];
                        let tr = v[0] * wr - v[1] * wi;
                        let ti = v[0] * wi + v[1] * wr;
                        chunk[k] = [u[0] + tr, u[1] + ti];
                        chunk[k + half] = [u[0] - tr, u[1] - ti];
                    }
                }
                len <<= 1;
            }
            let inv = 1.0 / n as f64;
            for c in buf.iter_mut() {
                c[0] *= inv;
                c[1] *= inv;
            }
        } else {
            while len <= n {
                let half = len / 2;
                let stride = n / len;
                for chunk in buf.chunks_exact_mut(len) {
                    for k in 0..half {
                        let [wr, wi] = self.twiddles[k * stride];
                        let u = chunk[k];
                        let v = chunk[k + half];
                        let tr = v[0] * wr - v[1] * wi;
                        let ti = v[0] * wi + v[1] * wr;
                        chunk[k] = [u[0] + tr, u[1] + ti];
                        chunk[k + half] = [u[0] - tr, u[1] - ti];
                    }
                }
                len <<= 1;
            }
        }
    }
}

/// Convenience one-shot radix-2 FFT using [`Radix2Plan`].
pub fn fft_radix2_planned(buf: &mut [[f64; 2]], inverse: bool) {
    Radix2Plan::new(buf.len()).run(buf, inverse);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix2_plan_and_fft_3d_roundtrip() {
        let mut a: Vec<[f64; 2]> =
            (0..16).map(|k| [(k as f64 * 0.3).sin(), (k as f64 * 0.7).cos()]).collect();
        let orig = a.clone();
        let plan = Radix2Plan::new(16);
        plan.run(&mut a, false);
        plan.run(&mut a, true);
        for (x, y) in a.iter().zip(&orig) {
            assert!((x[0] - y[0]).hypot(x[1] - y[1]) < 1e-13);
        }

        let dims = [3, 4, 5];
        let mut vol: Vec<[f64; 2]> =
            (0..60).map(|k| [(k as f64 * 0.2).cos(), (k as f64 * 0.5).sin()]).collect();
        let orig3 = vol.clone();
        fft_3d(&mut vol, dims, false);
        fft_3d(&mut vol, dims, true);
        for (x, y) in vol.iter().zip(&orig3) {
            assert!((x[0] - y[0]).hypot(x[1] - y[1]) < 1e-12);
        }
    }
}
