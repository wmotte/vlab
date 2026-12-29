//! Small complex products with the real and imaginary parts apart, so that a row fits in whole
//! registers.
#[cfg(any(test, not(all(target_arch = "aarch64", not(miri)))))]
use super::Num;

/// A complex matrix. An odd `N` gets an empty last column: `W` is even.
#[derive(Clone, Copy)]
pub(super) struct Split<const N: usize, const W: usize> {
    pub(super) re: [[f64; W]; N],
    pub(super) im: [[f64; W]; N],
}

impl<const N: usize, const W: usize> Split<N, W> {
    pub(super) const ZERO: Self = Split { re: [[0.0; W]; N], im: [[0.0; W]; N] };

    /// `self * b`; `REAL` if neither has an imaginary part.
    #[inline(always)]
    pub(super) fn times<const REAL: bool>(&self, b: &Self) -> Self {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        return self.times_neon::<REAL>(b);
        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        self.times_plain::<REAL>(b)
    }

    #[cfg(any(test, not(all(target_arch = "aarch64", not(miri)))))]
    #[inline(always)]
    fn times_plain<const REAL: bool>(&self, b: &Self) -> Self {
        let mut out = Self::ZERO;
        for i in 0..N {
            let (mut re, mut im) = ([0.0; W], [0.0; W]);
            for k in 0..N {
                let (x, y) = (self.re[i][k], self.im[i][k]);
                for j in 0..W {
                    re[j] = Num::mul_add(x, b.re[k][j], re[j]);
                }
                if !REAL {
                    for j in 0..W {
                        re[j] = Num::neg_mul_add(y, b.im[k][j], re[j]);
                        im[j] = Num::mul_add(x, b.im[k][j], im[j]);
                        im[j] = Num::mul_add(y, b.re[k][j], im[j]);
                    }
                }
            }
            (out.re[i], out.im[i]) = (re, im);
        }
        out
    }

    /// The same operations in the same order as `times_plain`, two columns at a time (real & complex,
    /// supporting up to `W = 8` for 7-8 pool CEST/ihMT on the stack).
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[inline(always)]
    fn times_neon<const REAL: bool>(&self, b: &Self) -> Self {
        use std::arch::aarch64::*;
        const { assert!(W.is_multiple_of(2) && W >= N && W <= 8) };
        let mut out = Self::ZERO;
        // SAFETY: NEON is part of every aarch64 target. All pointers stay within a row of `W`
        // numbers, because `h < W / 2`.
        unsafe {
            for i in 0..N {
                let mut re = [vdupq_n_f64(0.0); 4];
                let mut im = [vdupq_n_f64(0.0); 4];
                for k in 0..N {
                    let x = vdupq_n_f64(self.re[i][k]);
                    if REAL {
                        for (h, acc_r) in re.iter_mut().enumerate().take(W / 2) {
                            let of_re = vld1q_f64(b.re[k].as_ptr().add(2 * h));
                            *acc_r = vfmaq_f64(*acc_r, x, of_re);
                        }
                    } else {
                        let y = vdupq_n_f64(self.im[i][k]);
                        for (h, (acc_r, acc_i)) in
                            re.iter_mut().zip(im.iter_mut()).enumerate().take(W / 2)
                        {
                            let of_re = vld1q_f64(b.re[k].as_ptr().add(2 * h));
                            let of_im = vld1q_f64(b.im[k].as_ptr().add(2 * h));
                            *acc_r = vfmsq_f64(vfmaq_f64(*acc_r, x, of_re), y, of_im);
                            *acc_i = vfmaq_f64(vfmaq_f64(*acc_i, x, of_im), y, of_re);
                        }
                    }
                }
                for h in 0..W / 2 {
                    vst1q_f64(out.re[i].as_mut_ptr().add(2 * h), re[h]);
                    if !REAL {
                        vst1q_f64(out.im[i].as_mut_ptr().add(2 * h), im[h]);
                    }
                }
            }
        }
        out
    }
}

#[cfg(all(test, target_arch = "aarch64", not(miri)))]
mod tests {
    use super::*;

    fn check<const N: usize, const W: usize>() {
        // Signed zeros, small and large magnitudes, and the aliasing used by squaring.
        let values = [0., -0., 1., -1., f64::MIN_POSITIVE, 1e-100, -1e-100, 1e100, -1e100];
        let mut state = 43_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            if state & 256 == 0 {
                values[(state >> 32) as usize % values.len()]
            } else {
                (state as i64 as f64) * 1e-18
            }
        };
        let mut matrix = || {
            let mut m = Split::<N, W>::ZERO;
            for i in 0..N {
                for j in 0..N {
                    (m.re[i][j], m.im[i][j]) = (next(), next());
                }
            }
            m
        };
        let bits =
            |m: Split<N, W>| (m.re.map(|r| r.map(f64::to_bits)), m.im.map(|r| r.map(f64::to_bits)));
        for _ in 0..1000 {
            let (a, b) = (matrix(), matrix());
            assert_eq!(bits(a.times_neon::<false>(&b)), bits(a.times_plain::<false>(&b)), "N={N}");
            assert_eq!(bits(a.times_neon::<false>(&a)), bits(a.times_plain::<false>(&a)), "N={N}");
            assert_eq!(
                bits(a.times_neon::<true>(&b)),
                bits(a.times_plain::<true>(&b)),
                "real N={N}"
            );
        }
    }

    #[test]
    fn same_bits_as_plain_product() {
        check::<2, 2>();
        check::<3, 4>();
        check::<4, 4>();
        check::<5, 6>();
        check::<6, 6>();
        check::<7, 8>();
        check::<8, 8>();
    }
}
