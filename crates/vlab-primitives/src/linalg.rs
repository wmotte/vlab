//! Shared small-matrix linear algebra, complex numbers, 3D vector ops, and frequency-sign
//! newtypes used across `vlab`.
//!
//! Centralises `C64`, `Vec3` helpers, Gaussian elimination, affine map composition/exponentiation,
//! and the Pulseq (`+B0`) vs. Bloch (`dM/dt = gamma M x B`, `-B0`) frequency-offset sign
//! convention so every solver shares one audited implementation.

use crate::{bloch::Vec3, lanes::Num};

/// Cached forward intermediates for `expm2x2` so reverse-mode passes reuse `P` and its
/// scalar derivatives without recomputing `exp`/`sinh`/`cosh`/`sqrt`.
#[derive(Clone, Copy, Default)]
pub struct Expm2Cache {
    pub p: [f64; 4],
    c1: f64,
    dc0_dx: f64,
    dc1_dx: f64,
    h: f64,
    a01: f64,
    a10: f64,
}

#[inline]
pub fn expm2x2_forward(a: [f64; 4]) -> Expm2Cache {
    let [a00, a01, a10, a11] = a;
    let mu = 0.5 * (a00 + a11);
    let h = 0.5 * (a00 - a11);
    let x = h * h + a01 * a10;

    // Evaluate (c0, c1) = (cosh(sqrt(x)), sinh(sqrt(x))/sqrt(x)) and their derivatives w.r.t. x,
    // all times `exp(mu)`; for a large root the two exponents go together, as each overflows alone:
    // d(cosh(sqrt(x)))/dx = 0.5 * sinhc(x)
    // d(sinhc(x))/dx = (cosh(sqrt(x)) - sinhc(x)) / (2 * x)
    let (c0, c1, dc0_dx, dc1_dx) = if x > 1.0 {
        let s = x.sqrt();
        let (grow, fall) = ((mu + s).exp(), (mu - s).exp());
        let ch = 0.5 * (grow + fall);
        let sh_s = 0.5 * (grow - fall) / s;
        (ch, sh_s, 0.5 * sh_s, (ch - sh_s) / (2.0 * x))
    } else {
        let emu = mu.exp();
        let (c0, c1, dc0, dc1) = if x.abs() < 1e-4 {
            let x2 = x * x;
            let x3 = x2 * x;
            let c0 = 1.0 + x / 2.0 + x2 / 24.0 + x3 / 720.0;
            let c1 = 1.0 + x / 6.0 + x2 / 120.0 + x3 / 5040.0;
            let dc0 = 0.5 + x / 12.0 + x2 / 240.0 + x3 / 10080.0;
            let dc1 = 1.0 / 6.0 + x / 60.0 + x2 / 1680.0 + x3 / 90720.0;
            (c0, c1, dc0, dc1)
        } else if x > 0.0 {
            let s = x.sqrt();
            let ch = s.cosh();
            let sh_s = s.sinh() / s;
            (ch, sh_s, 0.5 * sh_s, (ch - sh_s) / (2.0 * x))
        } else {
            let s = (-x).sqrt();
            let cs = s.cos();
            let sn_s = s.sin() / s;
            (cs, sn_s, 0.5 * sn_s, (cs - sn_s) / (2.0 * x))
        };
        (emu * c0, emu * c1, emu * dc0, emu * dc1)
    };

    let p = [c0 + c1 * h, c1 * a01, c1 * a10, c0 - c1 * h];
    Expm2Cache { p, c1, dc0_dx, dc1_dx, h, a01, a10 }
}

#[inline]
pub fn expm2x2_vjp(cache: &Expm2Cache, bar_p: [f64; 4]) -> [f64; 4] {
    let [p00, p01, p10, p11] = cache.p;
    let [bp00, bp01, bp10, bp11] = bar_p;
    let bar_mu = bp00 * p00 + bp01 * p01 + bp10 * p10 + bp11 * p11;
    let bar_c0 = bp00 + bp11;
    let bar_c1 = bp00 * cache.h + bp01 * cache.a01 + bp10 * cache.a10 - bp11 * cache.h;
    let bar_x = bar_c0 * cache.dc0_dx + bar_c1 * cache.dc1_dx;

    let bar_h = cache.c1 * (bp00 - bp11) + 2.0 * cache.h * bar_x;
    let bar_a00 = 0.5 * bar_mu + 0.5 * bar_h;
    let bar_a11 = 0.5 * bar_mu - 0.5 * bar_h;
    let bar_a01 = cache.c1 * bp01 + cache.a10 * bar_x;
    let bar_a10 = cache.c1 * bp10 + cache.a01 * bar_x;
    [bar_a00, bar_a01, bar_a10, bar_a11]
}

/// Exact 2x2 real matrix exponential `P = exp(A)` for `A = [[a, b], [c, d]]`, plus exact
/// reverse-mode VJP `dL/dA` given `dL/dP`.
///
/// Uses `P = exp(mu) * (cosh(s) * I + sinhc(s) * B)` where `mu = (a + d)/2`,
/// `h = (a - d)/2`, `x = s^2 = h^2 + b * c`, and `B = [[h, b], [c, -h]]`.
/// Smooth across `x = 0` (including negative `x` via `cos`/`sinc` branch or Taylor series).
#[inline]
pub fn expm2x2_forward_vjp(a: [f64; 4], bar_p: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let cache = expm2x2_forward(a);
    let bar_a = expm2x2_vjp(&cache, bar_p);
    (cache.p, bar_a)
}

/// Double-precision complex number with C-compatible `[re, im]` layout (zero external deps).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: r * c, im: r * s }
    }

    #[inline(always)]
    pub fn from_angle(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: c, im: s }
    }

    #[inline(always)]
    pub const fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline(always)]
    pub const fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline(always)]
    pub const fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }

    #[inline(always)]
    pub const fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }

    #[inline(always)]
    pub const fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline(always)]
    pub const fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline(always)]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline(always)]
    pub const fn to_array(self) -> [f64; 2] {
        [self.re, self.im]
    }

    /// Principal square root with non-negative real part.
    pub fn sqrt(self) -> Self {
        let size = self.norm();
        let big = ((size + self.re.abs()) / 2.0).sqrt();
        if big == 0.0 {
            return Self::ZERO;
        }
        let small = self.im / (2.0 * big);
        if self.re >= 0.0 {
            Self { re: big, im: small }
        } else {
            Self { re: small.abs(), im: big.copysign(self.im) }
        }
    }

    /// Resolve common cases by bounds, keeping `hypot` only near the threshold.
    #[inline]
    pub fn exceeds(self, floor: f64) -> bool {
        let (x, y) = (self.re.abs(), self.im.abs());
        if x <= floor * 0.5 && y <= floor * 0.5 {
            return false;
        }
        (x > floor && !y.is_nan()) || (y > floor && !x.is_nan()) || self.norm() > floor
    }

    #[inline]
    pub fn exp(self) -> Self {
        let r = self.re.exp();
        let (s, c) = self.im.sin_cos();
        Self { re: r * c, im: r * s }
    }
}

impl From<[f64; 2]> for C64 {
    #[inline(always)]
    fn from([re, im]: [f64; 2]) -> Self {
        Self { re, im }
    }
}

impl From<C64> for [f64; 2] {
    #[inline(always)]
    fn from(z: C64) -> Self {
        [z.re, z.im]
    }
}

#[inline(always)]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
pub fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

#[inline(always)]
pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Frequency offset in the Pulseq convention: `+f` means a spin `f` Hz above centre frequency.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct PulseqB0Hz(pub f64);

/// Frequency offset in the `bloch`/`mt` convention (`dM/dt = gamma M x B`): a spin `+f` Hz
/// above centre frequency has `BlochOffsetHz(-f)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct BlochOffsetHz(pub f64);

impl PulseqB0Hz {
    #[inline(always)]
    pub const fn to_bloch(self) -> BlochOffsetHz {
        BlochOffsetHz(-self.0)
    }

    #[inline(always)]
    pub const fn hz(self) -> f64 {
        self.0
    }
}

impl BlochOffsetHz {
    #[inline(always)]
    pub const fn to_pulseq(self) -> PulseqB0Hz {
        PulseqB0Hz(-self.0)
    }

    #[inline(always)]
    pub const fn hz(self) -> f64 {
        self.0
    }
}

impl From<PulseqB0Hz> for BlochOffsetHz {
    #[inline(always)]
    fn from(v: PulseqB0Hz) -> Self {
        v.to_bloch()
    }
}

impl From<BlochOffsetHz> for PulseqB0Hz {
    #[inline(always)]
    fn from(v: BlochOffsetHz) -> Self {
        v.to_pulseq()
    }
}

/// Apply affine `D x W` map `a` (translation in column `W - 1`) in-place onto `N` columns of `m`,
/// where the last column of `m` is a state (includes translation) and earlier columns are linear
/// basis vectors.
#[inline(always)]
pub fn apply_affine_cols<T: Num, const D: usize, const W: usize, const N: usize>(
    a: &[[T; W]; D],
    m: &mut [[T; N]; D],
) {
    for j in 0..N {
        let col: [T; D] = std::array::from_fn(|k| m[k][j]);
        for (row, a) in m.iter_mut().zip(a) {
            let mut sum = if j == N - 1 { a[W - 1] } else { T::splat(0.0) };
            for k in 0..D {
                sum = a[k].mul_add(col[k], sum);
            }
            row[j] = sum;
        }
    }
}

/// Write `after` applied after `before` straight into `out`, without a copy in between.
/// Same order of operations, and so the same bits, as `apply_affine_cols`.
#[inline(always)]
pub fn compose_affine_into<T: Num, const D: usize, const W: usize>(
    after: &[[T; W]; D],
    before: &[[T; W]; D],
    out: &mut [[T; W]; D],
) {
    for (row, a) in out.iter_mut().zip(after) {
        for j in 0..W {
            let mut sum = if j == W - 1 { a[W - 1] } else { T::splat(0.0) };
            for k in 0..D {
                sum = a[k].mul_add(before[k][j], sum);
            }
            row[j] = sum;
        }
    }
}

/// Compose two `D x W` affine maps: `after` applied after `before`.
#[inline(always)]
pub fn compose_affine<T: Num, const D: usize, const W: usize>(
    after: &[[T; W]; D],
    before: &[[T; W]; D],
) -> [[T; W]; D] {
    let mut out = *before;
    apply_affine_cols(after, &mut out);
    out
}

/// Binary exponentiation of a `D x W` affine map (`exp >= 1`).
pub fn power_affine<T: Num, const D: usize, const W: usize>(
    mut base: [[T; W]; D],
    mut exp: usize,
) -> [[T; W]; D] {
    debug_assert!(exp > 0);
    while exp & 1 == 0 {
        base = compose_affine(&base, &base);
        exp >>= 1;
    }
    let mut acc = base;
    exp >>= 1;
    while exp > 0 {
        base = compose_affine(&base, &base);
        if exp & 1 == 1 {
            acc = compose_affine(&base, &acc);
        }
        exp >>= 1;
    }
    acc
}

/// Solve `D x D` linear system `m x = rhs` by Gaussian elimination with partial pivoting.
pub fn solve_linear<const D: usize>(
    mut m: [[f64; D]; D],
    mut rhs: [f64; D],
    pivot_tol: f64,
) -> Option<[f64; D]> {
    for col in 0..D {
        let (mut pivot, mut best) = (col, m[col][col].abs());
        for (row, r) in m.iter().enumerate().skip(col + 1) {
            let v = r[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if !best.is_finite() || best < pivot_tol {
            return None;
        }
        if pivot != col {
            m.swap(col, pivot);
            rhs.swap(col, pivot);
        }
        let diag = m[col][col];
        for row in (col + 1)..D {
            let factor = m[row][col] / diag;
            if factor != 0.0 {
                for k in col..D {
                    m[row][k] -= factor * m[col][k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
    }
    let mut x = [0.0; D];
    for row in (0..D).rev() {
        let mut sum = rhs[row];
        for k in (row + 1)..D {
            sum -= m[row][k] * x[k];
        }
        x[row] = sum / m[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Fixed point of an affine `D x (D + 1)` map (`(I - A) m = b`), by Gauss-Jordan with partial
/// pivoting (bit-preserving for `signal::solve`).
pub fn solve_fixed_point<const D: usize, const W: usize>(map: &[[f64; W]; D]) -> Option<[f64; D]> {
    if map.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let mut a = *map;
    for (i, row) in a.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate().take(D) {
            *v = f64::from(u8::from(i == j)) - *v;
        }
    }
    for i in 0..D {
        let best = (i..D).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        a.swap(i, best);
        let pivot = a[i];
        if !pivot[i].is_finite() || pivot[i].abs() < 1e-13 {
            return None;
        }
        for (k, row) in a.iter_mut().enumerate() {
            if k != i {
                let factor = row[i] / pivot[i];
                for j in i..W {
                    row[j] -= factor * pivot[j];
                }
            }
        }
    }
    let out = std::array::from_fn(|i| a[i][D] / a[i][i]);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Gauss-Legendre points and weights on `[0, 1]`.
pub fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..100 {
                let (mut p, mut before) = (1.0, 0.0);
                for k in 0..n {
                    let k = k as f64;
                    (p, before) = (((2.0 * k + 1.0) * x * p - k * before) / (k + 1.0), p);
                }
                slope = n as f64 * (before - x * p) / (1.0 - x * x);
                let step = p / slope;
                x -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// Fast deterministic Fx-style hasher for small integer/word keys (zero external deps).
#[derive(Default)]
pub struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let v = u64::from_ne_bytes(*chunk);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        self.0 = h;
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

/// Deterministic `BuildHasher` for [`FxHasher`].
#[derive(Clone, Copy, Default)]
pub struct FxBuildHasher;

impl std::hash::BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c64_and_vec3_identities() {
        let a = C64::new(3.0, -4.0);
        assert!((a.norm() - 5.0).abs() < 1e-14);
        assert!((a.mul(a.conj()).re - 25.0).abs() < 1e-14);
        let root = a.sqrt();
        let sq = root.mul(root);
        assert!((sq.re - a.re).abs() < 1e-13 && (sq.im - a.im).abs() < 1e-13);
        assert_eq!(cross3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
        assert!((norm3([3.0, 4.0, 0.0]) - 5.0).abs() < 1e-14);
    }

    #[test]
    fn frequency_sign_newtypes_invert_cleanly() {
        let p = PulseqB0Hz(150.0);
        assert_eq!(p.to_bloch(), BlochOffsetHz(-150.0));
        assert_eq!(p.to_bloch().to_pulseq(), p);
    }

    #[test]
    fn composing_in_place_and_into_another_map_give_the_same_bits() {
        let map = |seed: f64| -> [[f64; 5]; 4] {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (seed + (7 * i + 3 * j) as f64).sin() / 3.0)
            })
        };
        let (after, before) = (map(0.3), map(1.7));
        let mut out = [[f64::NAN; 5]; 4];
        compose_affine_into(&after, &before, &mut out);
        assert_eq!(out, compose_affine(&after, &before));
    }

    #[test]
    fn solve_linear_handles_exact_and_singular_systems() {
        let m = [[2.0, 1.0], [5.0, 3.0]];
        let x = solve_linear(m, [4.0, 11.0], 1e-15).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-14);
        assert!((x[1] - 2.0).abs() < 1e-14);
        assert!(solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0], 1e-15).is_none());
    }
}
