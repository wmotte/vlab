//! Shared lightweight complex arithmetic and small dense complex linear algebra on `[f64; 2]`.
//!
//! Centralises `[re, im]` helpers used across FFT, Biot-Savart coil maps, image reconstruction,
//! and clinical post-processing so sign/conjugation conventions stay single-sourced.

use crate::error::{Error, Kind};

/// Complex addition `a + b`.
#[inline]
pub fn cadd(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// Complex subtraction `a - b`.
#[inline]
pub fn csub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Complex multiplication `a * b`.
#[inline]
pub fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Complex conjugate `conj(a)`.
#[inline]
pub fn cconj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

/// Squared modulus `|a|^2 = re^2 + im^2`.
#[inline]
pub fn cnorm2(a: [f64; 2]) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

/// Modulus `|a| = hypot(re, im)`.
#[inline]
pub fn cabs(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

/// Scalar multiplication `s * a`.
#[inline]
pub fn cscale(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

/// Complex division `a / b`.
#[inline]
pub fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
}

/// Overflow-safe complex division `a / b` (Smith's formula; returns `[0, 0]` for `b == 0`
/// and `[NaN, NaN]` for non-finite inputs).
#[inline]
pub fn cdiv_safe(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    if !(a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite()) {
        return [f64::NAN, f64::NAN];
    }
    if b[0] == 0.0 && b[1] == 0.0 {
        return [0.0, 0.0];
    }
    if b[0].abs() >= b[1].abs() {
        let r = b[1] / b[0];
        let denom = b[0] + b[1] * r;
        [(a[0] + a[1] * r) / denom, (a[1] - a[0] * r) / denom]
    } else {
        let r = b[0] / b[1];
        let denom = b[1] + b[0] * r;
        [(a[0] * r + a[1]) / denom, (a[1] * r - a[0]) / denom]
    }
}

/// Unit phasor `exp(i * theta) = [cos(theta), sin(theta)]`.
#[inline]
pub fn cexp_i(theta: f64) -> [f64; 2] {
    let (s, c) = theta.sin_cos();
    [c, s]
}

/// Solve complex dense linear system `A X = B` (`A` is `n x n`, `B` is `n x nrhs`, row-major)
/// via Gauss-Jordan elimination with partial pivoting. Returns `Err(Kind::Refused)` if singular.
pub fn solve_complex_multi(
    a_in: &[[f64; 2]],
    b_in: &[[f64; 2]],
    n: usize,
    nrhs: usize,
) -> Result<Vec<[f64; 2]>, Error> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    let largest = a.iter().map(|&v| cnorm2(v)).fold(0.0, f64::max);
    for col in 0..n {
        let mut piv = col;
        let mut best = cnorm2(a[col * n + col]);
        for row in (col + 1)..n {
            let v = cnorm2(a[row * n + col]);
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best <= 1e-28 * largest {
            return Err(Kind::Refused.error("singular linear system in parallel imaging solver"));
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            for k in 0..nrhs {
                b.swap(col * nrhs + k, piv * nrhs + k);
            }
        }
        let diag = a[col * n + col];
        for k in col..n {
            a[col * n + k] = cdiv(a[col * n + k], diag);
        }
        for k in 0..nrhs {
            b[col * nrhs + k] = cdiv(b[col * nrhs + k], diag);
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = a[row * n + col];
            if f[0] == 0.0 && f[1] == 0.0 {
                continue;
            }
            for k in col..n {
                let p = cmul(f, a[col * n + k]);
                a[row * n + k] = csub(a[row * n + k], p);
            }
            for k in 0..nrhs {
                let p = cmul(f, b[col * nrhs + k]);
                b[row * nrhs + k] = csub(b[row * nrhs + k], p);
            }
        }
    }
    Ok(b)
}

/// Invert a small `n x n` complex matrix `a_in` into `out` reusing `work_a` and `out`
/// (zero heap allocations after first call).
pub fn invert_complex_into(
    a_in: &[[f64; 2]],
    n: usize,
    work_a: &mut Vec<[f64; 2]>,
    out: &mut Vec<[f64; 2]>,
) -> Result<(), Error> {
    work_a.clear();
    work_a.extend_from_slice(a_in);
    out.clear();
    out.resize(n * n, [0.0; 2]);
    for i in 0..n {
        out[i * n + i] = [1.0, 0.0];
    }
    let largest = work_a.iter().map(|&v| cnorm2(v)).fold(0.0, f64::max);
    for col in 0..n {
        let mut piv = col;
        let mut best = cnorm2(work_a[col * n + col]);
        for row in (col + 1)..n {
            let v = cnorm2(work_a[row * n + col]);
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best <= 1e-28 * largest {
            return Err(Kind::Refused.error("singular linear system in parallel imaging solver"));
        }
        if piv != col {
            for k in 0..n {
                work_a.swap(col * n + k, piv * n + k);
                out.swap(col * n + k, piv * n + k);
            }
        }
        let diag = work_a[col * n + col];
        for k in col..n {
            work_a[col * n + k] = cdiv(work_a[col * n + k], diag);
        }
        for k in 0..n {
            out[col * n + k] = cdiv(out[col * n + k], diag);
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = work_a[row * n + col];
            if f[0] == 0.0 && f[1] == 0.0 {
                continue;
            }
            for k in col..n {
                let p = cmul(f, work_a[col * n + k]);
                work_a[row * n + k] = csub(work_a[row * n + k], p);
            }
            for k in 0..n {
                let p = cmul(f, out[col * n + k]);
                out[row * n + k] = csub(out[row * n + k], p);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_ops_and_inversion_round_trip() {
        let a = [2.0, -3.0];
        let b = [-1.5, 4.0];
        let prod = cmul(a, b);
        let back = cdiv(prod, b);
        assert!((back[0] - a[0]).abs() < 1e-12 && (back[1] - a[1]).abs() < 1e-12);

        let mat = [[2.0, 1.0], [0.5, -1.0], [-0.5, 0.25], [3.0, 0.5]];
        let mut wa = Vec::new();
        let mut inv = Vec::new();
        invert_complex_into(&mat, 2, &mut wa, &mut inv).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let mut acc = [0.0, 0.0];
                for k in 0..2 {
                    acc = cadd(acc, cmul(mat[i * 2 + k], inv[k * 2 + j]));
                }
                let want = if i == j { [1.0, 0.0] } else { [0.0, 0.0] };
                assert!((acc[0] - want[0]).abs() < 1e-12 && (acc[1] - want[1]).abs() < 1e-12);
            }
        }
    }
}
