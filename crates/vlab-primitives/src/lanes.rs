//! A number, or a few numbers side by side.
//!
//! The spins of a voxel all go through the same steps, each with its own numbers. Code written
//! for `Num` runs once for one spin (`f64`) or once for `LANES` spins (`Lanes`). Every lane does
//! the same arithmetic as a single number. A branch based on the largest lane, such as the
//! choice of rotation series, can change the last bits. Working on several spins at once avoids
//! waiting for the result of each spin before starting the next step.

use std::{
    f64::consts::FRAC_PI_2,
    ops::{Add, Div, Mul, Sub},
};

/// Spins that go side by side.
pub const LANES: usize = 4;

pub trait Num:
    Copy
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + 'static
{
    /// The same number in every lane.
    fn splat(v: f64) -> Self;
    /// `self * a + b`, rounded once where the processor has an instruction for it.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `b - self * a`, the same way.
    fn neg_mul_add(self, a: Self, b: Self) -> Self;
    /// Sine and cosine of `2 pi self`: the argument counts turns.
    fn sin_cos_turns(self) -> (Self, Self);
    fn sqrt(self) -> Self;
    /// Vectorized `exp(self)` across all lanes.
    fn exp(self) -> Self;
    /// The largest number of all lanes. A lane that is not a number makes it infinite.
    fn largest(self) -> f64;
    /// Apply a scalar function to each lane, passing the lane index `0..LANES` (or `0` for `f64`).
    fn map_indexed(self, f: impl FnMut(usize, f64) -> f64) -> Self;
}

/// Without the instruction `f64::mul_add` calls a slow library function.
const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Taylor coefficients of sin(pi r / 2) / r and cos(pi r / 2) in r^2, highest power first. With
/// `|r| <= 1/2` the first term left out is below 5e-17.
const fn quarter<const N: usize>(first: usize) -> [f64; N] {
    let mut out = [0.0; N];
    let mut term = if first == 1 { FRAC_PI_2 } else { 1.0 };
    let mut k = 0;
    while k < N {
        out[N - 1 - k] = term;
        let n = (2 * k + first) as f64;
        term *= -(FRAC_PI_2 * FRAC_PI_2) / ((n + 1.0) * (n + 2.0));
        k += 1;
    }
    out
}
const SIN: [f64; 8] = quarter(1);
const COS: [f64; 9] = quarter(0);

/// `1 / k!`, highest `k` first. With `|r| <= ln(2) / 2` the first term left out is below 5e-18.
const EXP: [f64; 14] = {
    let mut out = [1.0; 14];
    let mut k = 1;
    let mut term = 1.0;
    while k < 14 {
        term /= k as f64;
        out[13 - k] = term;
        k += 1;
    }
    out
};

/// The exponential of each number, to within two units in the last place. Between -700 and 700 it
/// has no branch and no call, so the compiler works on several numbers at once.
#[inline(always)]
pub fn exp<const L: usize>(x: [f64; L]) -> [f64; L] {
    const ROUND: f64 = 6_755_399_441_055_744.0;
    const LN2_HIGH: f64 = 6.931_471_803_691_238e-1;
    const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    // Also true for a lane that is not a number.
    if !x.iter().fold(true, |all, x| all & (x.abs() <= 700.0)) {
        return x.map(f64::exp);
    }
    let shifted = x.map(|x| fused(x, std::f64::consts::LOG2_E, ROUND));
    let mut r = [0.0; L];
    for i in 0..L {
        let whole = shifted[i] - ROUND;
        r[i] = fused(-whole, LN2_LOW, fused(-whole, LN2_HIGH, x[i]));
    }
    let mut sum = [EXP[0]; L];
    for c in &EXP[1..] {
        for i in 0..L {
            sum[i] = fused(sum[i], r[i], *c);
        }
    }
    // The lowest bits of `shifted` hold the power of two.
    let power =
        shifted.map(|s| f64::from_bits((s.to_bits() << 52).wrapping_add(1.0_f64.to_bits())));
    std::array::from_fn(|i| sum[i] * power[i])
}

/// Fast branchless sine and cosine of `2 pi x` for `|x| < 2^49`.
#[inline(always)]
fn sin_cos_turns_fast(x: f64) -> (f64, f64) {
    // Adding 1.5 * 2^52 rounds to a whole number, which then stands in the lowest bits.
    const ROUND: f64 = 6_755_399_441_055_744.0;
    let t = 4.0 * x;
    let shifted = t + ROUND;
    let r = t - (shifted - ROUND);
    let z = r * r;
    let (mut s, mut c) = (SIN[0], COS[0]);
    let mut k = 1;
    while k < SIN.len() {
        s = fused(s, z, SIN[k]);
        k += 1;
    }
    k = 1;
    while k < COS.len() {
        c = fused(c, z, COS[k]);
        k += 1;
    }
    let (s, c, q) = ((s * r).to_bits(), c.to_bits(), shifted.to_bits());
    let odd = 0_u64.wrapping_sub(q & 1);
    let sin = ((s & !odd) | (c & odd)) ^ ((q & 2) << 62);
    let cos = ((c & !odd) | (s & odd)) ^ ((q.wrapping_add(1) & 2) << 62);
    (f64::from_bits(sin), f64::from_bits(cos))
}

/// Limit below which `4.0 * x + ROUND` retains exact quarter-turn quadrant bits.
const TURN_FAST_LIMIT: f64 = 562_949_953_421_312.0; // 2^49

/// Sine and cosine of `2 pi x`. Whole quarter turns come off exactly, so a large phase loses nothing
/// to a rounded multiple of pi. Values with `|x| >= 2^49` are reduced modulo 1 turn first.
#[inline(always)]
fn sin_cos_turns(x: f64) -> (f64, f64) {
    if x.abs() < TURN_FAST_LIMIT {
        sin_cos_turns_fast(x)
    } else if x.is_finite() {
        sin_cos_turns_fast(x - x.floor())
    } else {
        (f64::NAN, f64::NAN)
    }
}

impl Num for f64 {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        fused(self, a, b)
    }
    #[inline(always)]
    fn neg_mul_add(self, a: Self, b: Self) -> Self {
        fused(-self, a, b)
    }
    #[inline(always)]
    fn sin_cos_turns(self) -> (Self, Self) {
        sin_cos_turns(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline(always)]
    fn largest(self) -> f64 {
        if self.is_nan() { f64::INFINITY } else { self }
    }
    #[inline(always)]
    fn map_indexed(self, mut f: impl FnMut(usize, f64) -> f64) -> Self {
        f(0, self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lanes(pub [f64; LANES]);

macro_rules! lanewise {
    ($trait:ident, $name:ident, $op:tt) => {
        impl $trait for Lanes {
            type Output = Lanes;
            #[inline(always)]
            fn $name(self, other: Lanes) -> Lanes {
                Lanes(std::array::from_fn(|l| self.0[l] $op other.0[l]))
            }
        }
    };
}
lanewise!(Add, add, +);
lanewise!(Sub, sub, -);
lanewise!(Mul, mul, *);
lanewise!(Div, div, /);

impl Num for Lanes {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        Lanes([v; LANES])
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Lanes(std::array::from_fn(|l| fused(self.0[l], a.0[l], b.0[l])))
    }
    #[inline(always)]
    fn neg_mul_add(self, a: Self, b: Self) -> Self {
        Lanes(std::array::from_fn(|l| fused(-self.0[l], a.0[l], b.0[l])))
    }
    #[inline(always)]
    fn sin_cos_turns(self) -> (Self, Self) {
        let (mut sin, mut cos) = ([0.0; LANES], [0.0; LANES]);
        if self.0.iter().all(|&x| x.abs() < TURN_FAST_LIMIT) {
            for l in 0..LANES {
                (sin[l], cos[l]) = sin_cos_turns_fast(self.0[l]);
            }
        } else {
            for l in 0..LANES {
                (sin[l], cos[l]) = sin_cos_turns(self.0[l]);
            }
        }
        (Lanes(sin), Lanes(cos))
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Lanes(self.0.map(f64::sqrt))
    }
    #[inline(always)]
    fn exp(self) -> Self {
        Lanes(exp(self.0))
    }
    #[inline(always)]
    fn largest(self) -> f64 {
        self.0.iter().map(|v| v.largest()).fold(f64::NEG_INFINITY, f64::max)
    }
    #[inline(always)]
    fn map_indexed(self, mut f: impl FnMut(usize, f64) -> f64) -> Self {
        Lanes(std::array::from_fn(|l| f(l, self.0[l])))
    }
}

impl Lanes {
    /// The natural logarithm of positive numbers that are not subnormal, to within 3e-16 of its
    /// value or of 1. No branch and no call, for the same reason as `sin_cos_turns`.
    #[inline(always)]
    pub fn ln(self) -> Self {
        use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
        Lanes(self.0.map(|x| {
            // x = m 2^e with m between sqrt(1/2) and sqrt(2), so ln m is small when e is zero.
            let bits = x.to_bits().wrapping_sub(FRAC_1_SQRT_2.to_bits());
            let e = (bits as i64 >> 52) as f64;
            let m = f64::from_bits((bits & ((1 << 52) - 1)).wrapping_add(FRAC_1_SQRT_2.to_bits()));
            // ln m = 2 (t + t^3 / 3 + t^5 / 5 + ...), with |t| below 0.172.
            let t = (m - 1.0) / (m + 1.0);
            let z = t * t;
            let mut sum = 1.0 / 21.0;
            let mut k = 19;
            while k > 0 {
                sum = fused(sum, z, 1.0 / k as f64);
                k -= 2;
            }
            fused(e, LN_2, 2.0 * t * sum)
        }))
    }
}

/// The same matrix in every lane.
#[inline]
pub fn spread<T: Num, const D: usize, const W: usize>(m: &[[f64; W]; D]) -> [[T; W]; D] {
    m.map(|row| row.map(T::splat))
}

/// The matrix of one lane.
#[inline]
pub fn lane<const D: usize, const W: usize>(m: &[[Lanes; W]; D], l: usize) -> [[f64; W]; D] {
    m.map(|row| row.map(|v| v.0[l]))
}

/// Puts a matrix in one lane.
#[inline]
pub fn set_lane<const D: usize, const W: usize>(
    m: &mut [[Lanes; W]; D],
    l: usize,
    value: &[[f64; W]; D],
) {
    for (row, from) in m.iter_mut().zip(value) {
        for (v, x) in row.iter_mut().zip(from) {
            v.0[l] = *x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_equal_the_sine_and_cosine_of_the_library() {
        let mut worst = 0.0_f64;
        for i in -40_000..=40_000 {
            let x = f64::from(i) * 1.23456789e-4;
            let (s, c) = sin_cos_turns(x);
            let (s0, c0) = (2.0 * std::f64::consts::PI * (x - x.round())).sin_cos();
            worst = worst.max((s - s0).abs()).max((c - c0).abs());
        }
        assert!(worst < 5e-16, "{worst}");
        for whole in [0.0, 1.0, -3.0, 1e6, -1e9, 1e12] {
            assert_eq!(sin_cos_turns(whole), (0.0, 1.0));
            assert_eq!(sin_cos_turns(whole + 0.25).0, 1.0);
            assert_eq!(sin_cos_turns(whole + 0.5).1, -1.0);
            assert_eq!(sin_cos_turns(whole - 0.25).0, -1.0);
        }
        // Values >= 2^49 must reduce cleanly modulo 1 turn and propagate NaN/Inf.
        let big = 2.0_f64.powi(50);
        let (s, c) = sin_cos_turns(big + 0.25);
        assert!((s - 1.0).abs() < 1e-14 && c.abs() < 1e-14, "got ({s}, {c})");
        let (s2, c2) = sin_cos_turns(big + 0.5);
        assert!(s2.abs() < 1e-14 && (c2 + 1.0).abs() < 1e-14, "got ({s2}, {c2})");
        let x = Lanes(std::array::from_fn(|l| match l {
            0 => big + 0.25,
            1 => -big - 0.25,
            2 => f64::NAN,
            _ => f64::INFINITY,
        }));
        let (ls, lc) = x.sin_cos_turns();
        assert!((ls.0[0] - 1.0).abs() < 1e-14 && lc.0[0].abs() < 1e-14);
        assert!((ls.0[1] + 1.0).abs() < 1e-14 && lc.0[1].abs() < 1e-14);
        assert!(ls.0[2].is_nan() && lc.0[2].is_nan());
        assert!(ls.0[3].is_nan() && lc.0[3].is_nan());
    }

    #[test]
    fn logarithms_equal_those_of_the_library() {
        let mut worst = 0.0_f64;
        for i in 1..200_000 {
            let x = f64::from(i) * 1e-5;
            for x in [x, 1.0 - 0.4999 * x, x * 2.0_f64.powi(-52), x * 1e200] {
                let got = Lanes([x; LANES]).ln().0[LANES - 1];
                worst = worst.max((got - x.ln()).abs() / x.ln().abs().max(1.0));
            }
        }
        assert!(worst < 5e-16, "{worst}");
    }

    #[test]
    fn a_lane_equals_a_single_number() {
        let x: [f64; LANES] = std::array::from_fn(|l| 17.3 * (l as f64 - 3.1).powi(3));
        let (s, c) = Lanes(x).sin_cos_turns();
        for l in 0..LANES {
            assert_eq!((s.0[l], c.0[l]), x[l].sin_cos_turns());
        }
        assert_eq!(Lanes(x).largest(), x[LANES - 1]);
        let mut bad = x;
        bad[2] = f64::NAN;
        assert_eq!(Lanes(bad).largest(), f64::INFINITY);
    }

    #[test]
    fn exponential_matches_the_library() {
        let at = |i: usize| (i as f64 - 70_000.0) * 0.0101;
        for i in (0..140_000).step_by(2) {
            let x = [at(i), at(i + 1) * 1e-3];
            for (y, x) in exp(x).iter().zip(x) {
                assert!((y / x.exp() - 1.0).abs() < 4.5e-16 || y == &x.exp(), "{x}");
            }
        }
        assert_eq!(exp([0.0, -0.0]), [1.0; 2]);
        assert_eq!(exp([-1e4, 1e4]), [0.0, f64::INFINITY]);
        assert!(exp([f64::NAN, 0.0])[0].is_nan());
    }
}
