//! Dense matrix exponentials and per-step exponential caching for EPG-X propagation.

use std::{collections::HashMap, hash::BuildHasherDefault};
use vlab_primitives::linalg::C64;

use super::Split;

// ---------------------------------------------------------------------------
// Small dense matrix exponential (uses shared `vlab_primitives::linalg::C64`)
// ---------------------------------------------------------------------------

pub(super) fn matmul_real(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    product_real(a, b, &mut out, n);
    out
}

pub(super) fn product_real(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    for (row, dst) in a.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        dst.fill(0.0);
        for (&x, src) in row.iter().zip(b.chunks_exact(n)) {
            if x != 0.0 {
                for (o, &y) in dst.iter_mut().zip(src) {
                    *o += x * y;
                }
            }
        }
    }
}

pub(super) fn matmul_complex(a: &[C64], b: &[C64], n: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; n * n];
    product_complex(a, b, &mut out, n);
    out
}

pub(super) fn product_complex(a: &[C64], b: &[C64], out: &mut [C64], n: usize) {
    for (row, dst) in a.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        dst.fill(C64::ZERO);
        for (&x, src) in row.iter().zip(b.chunks_exact(n)) {
            if x != C64::ZERO {
                for (o, &y) in dst.iter_mut().zip(src) {
                    *o = o.add(x.mul(y));
                }
            }
        }
    }
}

/// Matrix exponential `exp(A)` for a real `n x n` matrix via Paterson-Stockmeyer degree-12
/// scaling and squaring (5 matrix products instead of 11).
///
/// It carries `exp(A) - I` through the squarings. A slow decay beside a fast one would otherwise
/// be lost in the rounding of numbers close to one, and each squaring doubles that error.
pub(super) fn expm_real(a: &[f64], n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a[0].exp()];
    }
    let nn = n * n;
    if a.iter().any(|v| !v.is_finite()) {
        return vec![f64::NAN; nn];
    }
    let norm = a.chunks_exact(n).map(|r| r.iter().map(|v| v.abs()).sum()).fold(0.0_f64, f64::max);
    if norm == 0.0 {
        let mut eye = vec![0.0; nn];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return eye;
    }
    if !norm.is_finite() {
        return vec![f64::NAN; nn];
    }
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    if s > 1024 {
        return vec![f64::NAN; nn];
    }
    // In two factors applied sequentially: a single factor would vanish beyond 2^-1074.
    let inv = 0.5_f64.powi((s / 2) as i32);
    let rest = 0.5_f64.powi((s - s / 2) as i32);
    let one: Vec<f64> = a.iter().map(|&v| v * inv * rest).collect();
    let two = matmul_real(&one, &one, n);
    let three = matmul_real(&two, &one, n);
    let four = matmul_real(&two, &two, n);
    let mut acc: Vec<f64> = four.iter().map(|&v| v * SERIES_LAST).collect();
    let mut work = vec![0.0; nn];

    let add = |dst: &mut [f64], [c0, c1, c2, c3]: [f64; 4]| {
        for i in 0..nn {
            dst[i] += one[i] * c1 + two[i] * c2 + three[i] * c3;
        }
        if c0 != 0.0 {
            for i in 0..n {
                dst[i * n + i] += c0;
            }
        }
    };
    // With a norm of at most 1/4 the next term is below 1e-17 of the first.
    add(&mut acc, SERIES[2]);
    product_real(&acc, &four, &mut work, n);
    std::mem::swap(&mut acc, &mut work);
    add(&mut acc, SERIES[1]);
    product_real(&acc, &four, &mut work, n);
    std::mem::swap(&mut acc, &mut work);
    // Omit the identity term so `acc = exp(one) - I`.
    add(&mut acc, [0.0, SERIES[0][1], SERIES[0][2], SERIES[0][3]]);

    for _ in 0..s {
        product_real(&acc, &acc, &mut work, n);
        for (dst, square) in acc.iter_mut().zip(&work) {
            *dst = 2.0 * *dst + square;
        }
    }
    for i in 0..n {
        acc[i * n + i] += 1.0;
    }
    acc
}

/// `1 / k!` for `k` from 0 to 11, and for 12. With a norm of at most 1/4 the next term of the
/// exponential is below 1e-17.
const SERIES: [[f64; 4]; 3] = [
    [1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0],
    [1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0],
    [1.0 / 40320.0, 1.0 / 362_880.0, 1.0 / 3_628_800.0, 1.0 / 39_916_800.0],
];
const SERIES_LAST: f64 = 1.0 / 479_001_600.0;

/// `expm_complex` for a size that the compiler knows: without asking for memory. `W` is `N`
/// rounded up to an even number.
pub(super) fn expm_small<const N: usize, const W: usize>(a: &[C64], out: &mut [C64]) {
    if a.iter().all(|v| v.im == 0.0) {
        expm_split::<N, W, true>(a, out)
    } else {
        expm_split::<N, W, false>(a, out)
    }
}

fn expm_split<const N: usize, const W: usize, const REAL: bool>(a: &[C64], out: &mut [C64]) {
    if a.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        out.fill(C64::new(f64::NAN, f64::NAN));
        return;
    }
    let rows = a.as_chunks::<N>().0;
    let size = |v: &C64| (v.re * v.re + v.im * v.im).sqrt();
    let norm = rows.iter().map(|r| r.iter().map(size).sum()).fold(0.0_f64, f64::max);
    if !norm.is_finite() {
        out.fill(C64::new(f64::NAN, f64::NAN));
        return;
    }
    if norm == 0.0 {
        out.fill(C64::ZERO);
        for i in 0..N {
            out[i * N + i] = C64::ONE;
        }
        return;
    }
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    if s > 1024 {
        out.fill(C64::new(f64::NAN, f64::NAN));
        return;
    }
    let inv = 0.5_f64.powi((s / 2) as i32);
    let rest = 0.5_f64.powi((s - s / 2) as i32);
    let mut one = Split::<N, W>::ZERO;
    for i in 0..N {
        for j in 0..N {
            (one.re[i][j], one.im[i][j]) = (rows[i][j].re * inv * rest, rows[i][j].im * inv * rest);
        }
    }
    // Powers up to the fourth, then the series in steps of four: five products in all.
    let two = one.times::<REAL>(&one);
    let three = two.times::<REAL>(&one);
    let four = two.times::<REAL>(&two);
    let add = |to: &mut Split<N, W>, [c0, c1, c2, c3]: [f64; 4]| {
        for i in 0..N {
            for j in 0..W {
                to.re[i][j] += one.re[i][j] * c1 + two.re[i][j] * c2 + three.re[i][j] * c3;
                to.im[i][j] += one.im[i][j] * c1 + two.im[i][j] * c2 + three.im[i][j] * c3;
            }
            if c0 != 0.0 {
                to.re[i][i] += c0;
            }
        }
    };
    let mut acc = four;
    acc.re.as_flattened_mut().iter_mut().for_each(|v| *v *= SERIES_LAST);
    acc.im.as_flattened_mut().iter_mut().for_each(|v| *v *= SERIES_LAST);
    add(&mut acc, SERIES[2]);
    acc = acc.times::<REAL>(&four);
    add(&mut acc, SERIES[1]);
    acc = acc.times::<REAL>(&four);
    // Carry `acc = exp(one) - I` through the squarings to preserve slow modes beside fast exchange.
    add(&mut acc, [0.0, SERIES[0][1], SERIES[0][2], SERIES[0][3]]);
    for _ in 0..s {
        let sq = acc.times::<REAL>(&acc);
        for i in 0..N {
            for j in 0..W {
                acc.re[i][j] = 2.0 * acc.re[i][j] + sq.re[i][j];
                acc.im[i][j] = 2.0 * acc.im[i][j] + sq.im[i][j];
            }
        }
    }
    for (i, row) in acc.re.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    for (i, row) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        *row = std::array::from_fn(|j| C64::new(acc.re[i][j], acc.im[i][j]));
    }
}

/// `1 / (2 k)!` and `1 / (2 k + 1)!`, highest `k` first: the series of `cosh(s)` and `sinh(s) / s`
/// in `s^2`.
const EVEN: [f64; 8] = [
    1.0 / 87_178_291_200.0,
    1.0 / 479_001_600.0,
    1.0 / 3_628_800.0,
    1.0 / 40320.0,
    1.0 / 720.0,
    1.0 / 24.0,
    1.0 / 2.0,
    1.0,
];
const ODD: [f64; 8] = [
    1.0 / 1_307_674_368_000.0,
    1.0 / 6_227_020_800.0,
    1.0 / 39_916_800.0,
    1.0 / 362_880.0,
    1.0 / 5040.0,
    1.0 / 120.0,
    1.0 / 6.0,
    1.0,
];

/// Two pools that exchange: the exponential of `[[a, down], [up, d]]`, column by column, without
/// the factor `exp(mean)` that comes with it. That factor is a number, so the matrices of many
/// parts of a step can share one. With `s^2 = ((a - d) / 2)^2 + up * down` and `B` the matrix
/// less its mean, the exponential is `exp(mean) * (cosh(s) + sinh(s) / s * B)`. Both functions
/// are smooth in `s^2`; what their series leave out is below 1e-16. For a large `s` the factor is
/// inside the matrix, where it cannot overflow, and `mean` is zero.
#[inline]
pub(super) fn exp_pair(a: C64, d: C64, up: C64, down: C64) -> ([C64; 4], C64) {
    let mean = a.add(d).scale(0.5);
    let half = a.sub(d).scale(0.5);
    let x = half.mul(half).add(up.mul(down));
    let size = x.re.abs() + x.im.abs();
    let series = |from: usize| {
        let (mut even, mut odd) = (C64::new(EVEN[from], 0.0), C64::new(ODD[from], 0.0));
        for (e, o) in EVEN[from + 1..].iter().zip(&ODD[from + 1..]) {
            even = even.mul(x);
            even.re += e;
            odd = odd.mul(x);
            odd.re += o;
        }
        (even, odd)
    };
    let (cosh, sinh, mean) = if size <= 1e-3 {
        let (cosh, sinh) = series(4);
        (cosh, sinh, mean)
    } else if size <= 0.25 {
        let (cosh, sinh) = series(0);
        (cosh, sinh, mean)
    } else {
        let s = x.sqrt();
        let (plus, minus) = (mean.add(s).exp(), mean.sub(s).exp());
        let over = s.conj().scale(0.5 / (s.re * s.re + s.im * s.im));
        (plus.add(minus).scale(0.5), plus.sub(minus).mul(over), C64::ZERO)
    };
    let turn = sinh.mul(half);
    ([cosh.add(turn), sinh.mul(up), sinh.mul(down), cosh.sub(turn)], mean)
}

pub(super) fn expm_pair(a: &[C64]) -> Vec<C64> {
    let ([a, up, down, d], mean) = exp_pair(a[0], a[3], a[2], a[1]);
    let factor = mean.exp();
    vec![a.mul(factor), down.mul(factor), up.mul(factor), d.mul(factor)]
}

/// Whether any of the numbers is larger than `floor`. Bounds on all parts together settle nearly
/// every case.
#[inline]
pub(super) fn any_exceeds(v: &[C64], floor: f64) -> bool {
    if v.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
        return true;
    }
    // A large pool often suffices to keep the whole pathway.
    if v.last().is_some_and(|v| v.re.abs().max(v.im.abs()) > floor) {
        return true;
    }
    let most = v.iter().fold(0.0_f64, |most, v| {
        let part = v.re.abs().max(v.im.abs());
        if part > most { part } else { most }
    });
    most > floor || most > floor * 0.5 && v.iter().any(|v| v.exceeds(floor))
}

/// Matrix exponential `exp(A)` for a small complex `n x n` matrix via scaling and squaring.
pub(super) fn expm_complex(a: &[C64], n: usize) -> Vec<C64> {
    let small = match n {
        1 => return vec![a[0].exp()],
        2 => return expm_pair(a),
        3 => expm_small::<3, 4>,
        4 => expm_small::<4, 4>,
        5 => expm_small::<5, 6>,
        6 => expm_small::<6, 6>,
        7 => expm_small::<7, 8>,
        8 => expm_small::<8, 8>,
        _ => return expm_large(a, n),
    };
    let mut out = vec![C64::ZERO; n * n];
    small(a, &mut out);
    out
}

pub(super) fn expm_large(a: &[C64], n: usize) -> Vec<C64> {
    let nn = n * n;
    if a.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return vec![C64::new(f64::NAN, f64::NAN); nn];
    }
    // Fast path: when off-diagonals are purely real and all diagonals share one imaginary shift
    // `phi0` (as in `nexi_gm` and `sandix_gm` at ANY B0), `exp(R + i*phi0*I) = exp(i*phi0) * exp(R)`.
    // Cuts flops by ~10x and working memory by 2x vs dense complex Taylor expansion.
    let phi0 = a[0].im;
    let mut uniform_phase = true;
    for i in 0..n {
        if a[i * n + i].im != phi0 {
            uniform_phase = false;
            break;
        }
        for j in 0..n {
            if i != j && a[i * n + j].im != 0.0 {
                uniform_phase = false;
                break;
            }
        }
        if !uniform_phase {
            break;
        }
    }
    if uniform_phase {
        let real_a: Vec<f64> = a.iter().map(|v| v.re).collect();
        let exp_r = expm_real(&real_a, n);
        if phi0 == 0.0 {
            return exp_r.into_iter().map(|re| C64::new(re, 0.0)).collect();
        }
        let (s, c) = phi0.sin_cos();
        return exp_r.into_iter().map(|re| C64::new(re * c, re * s)).collect();
    }

    let mut norm = 0.0_f64;
    for i in 0..n {
        let row: f64 = (0..n).map(|j| a[i * n + j].norm()).sum();
        norm = norm.max(row);
    }
    if !norm.is_finite() {
        return vec![C64::new(f64::NAN, f64::NAN); nn];
    }
    if norm == 0.0 {
        let mut eye = vec![C64::ZERO; nn];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        return eye;
    }
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    if s > 1024 {
        return vec![C64::new(f64::NAN, f64::NAN); nn];
    }
    let inv = 0.5_f64.powi((s / 2) as i32);
    let rest = 0.5_f64.powi((s - s / 2) as i32);
    let one: Vec<C64> = a.iter().map(|v| v.scale(inv).scale(rest)).collect();
    let two = matmul_complex(&one, &one, n);
    let three = matmul_complex(&two, &one, n);
    let four = matmul_complex(&two, &two, n);
    let mut acc: Vec<C64> = four.iter().map(|v| v.scale(SERIES_LAST)).collect();
    let mut work = vec![C64::ZERO; nn];

    let add = |dst: &mut [C64], [c0, c1, c2, c3]: [f64; 4]| {
        for i in 0..nn {
            dst[i].re += one[i].re * c1 + two[i].re * c2 + three[i].re * c3;
            dst[i].im += one[i].im * c1 + two[i].im * c2 + three[i].im * c3;
        }
        if c0 != 0.0 {
            for i in 0..n {
                dst[i * n + i].re += c0;
            }
        }
    };
    add(&mut acc, SERIES[2]);
    product_complex(&acc, &four, &mut work, n);
    std::mem::swap(&mut acc, &mut work);
    add(&mut acc, SERIES[1]);
    product_complex(&acc, &four, &mut work, n);
    std::mem::swap(&mut acc, &mut work);
    // Carry `E = exp(one) - I` through squarings to preserve slow decays beside fast ones.
    add(&mut acc, [0.0, SERIES[0][1], SERIES[0][2], SERIES[0][3]]);

    for _ in 0..s {
        product_complex(&acc, &acc, &mut work, n);
        for (dst, sq) in acc.iter_mut().zip(&work) {
            dst.re = 2.0 * dst.re + sq.re;
            dst.im = 2.0 * dst.im + sq.im;
        }
    }
    for i in 0..n {
        acc[i * n + i].re += 1.0;
    }
    acc
}

/// Bytes of matrices that one `simulate` keeps in its `ExpCache`.
const EXP_CACHE_BYTES: usize = 32 << 20;
/// Questions after which an `ExpCache` that answers fewer than half of them gives up.
pub(super) const EXP_CACHE_TRIAL: usize = 20_000;

#[derive(Clone, Copy)]
pub(super) enum Evolution {
    Transverse,
    Longitudinal,
}

/// One cache per model. The generator is determined by its complex diagonal
/// before exchange, the duration and which pools exchange. All other entries
/// come from the same model. Keep these bits so a hit takes linear space for
/// the key and avoids building the matrix. Stop storing at EXP_CACHE_BYTES,
/// and release the cache if fewer than half the trial lookups succeed.
/// One or two pools do without: their exponential costs less than looking it up.
///
/// One thread asks the cache itself, and it learns at once. Several threads
/// ask through an `Asking` each, which changes nothing in the cache.
pub(super) struct ExpCache {
    /// Where in `values` the exponential of each input is.
    pub(super) known: HashMap<Box<[u64]>, usize, BuildHasherDefault<WordHasher>>,
    pub(super) values: Vec<Box<[C64]>>,
    key: Vec<u64>,
    bytes: usize,
    pub(super) asked: usize,
    pub(super) found: usize,
    /// The trial is over: the cache stays, or it is `off`.
    tried: bool,
    pub(super) off: bool,
}

/// Where a free step gets its matrix exponentials, stored column by column.
pub(super) trait Exponentials {
    /// Counts a question that the asker could answer from its own memory.
    fn again(&mut self);

    fn expm(
        &mut self,
        diagonal: &[C64],
        dt: f64,
        evolution: Evolution,
        exchange: impl FnOnce(&mut [C64]),
    ) -> std::borrow::Cow<'_, [C64]>;
}

/// Exponential, column by column, of the matrix with this diagonal; `exchange` adds what lies
/// beside it.
fn exponential(diagonal: &[C64], exchange: impl FnOnce(&mut [C64])) -> Vec<C64> {
    let n = diagonal.len();
    let mut a = vec![C64::ZERO; n * n];
    for (i, &v) in diagonal.iter().enumerate() {
        a[i * n + i] = v;
    }
    exchange(&mut a);
    let mut e = expm_complex(&a, n);
    for i in 0..n {
        for j in 0..i {
            e.swap(i * n + j, j * n + i);
        }
    }
    e
}

fn write_key(key: &mut Vec<u64>, diagonal: &[C64], dt: f64, evolution: Evolution) {
    key.clear();
    key.extend([evolution as u64, dt.to_bits()]);
    key.extend(diagonal.iter().flat_map(|v| [v.re.to_bits(), v.im.to_bits()]));
}

impl ExpCache {
    pub(super) fn new() -> Self {
        ExpCache {
            known: HashMap::default(),
            values: Vec::new(),
            key: Vec::new(),
            bytes: 0,
            asked: 0,
            found: 0,
            tried: false,
            off: false,
        }
    }

    /// After the trial: lets everything go if less than half came back.
    fn judge(&mut self) {
        if !self.tried && self.asked >= EXP_CACHE_TRIAL {
            self.tried = true;
            if 2 * self.found < self.asked {
                (self.off, self.known, self.values, self.bytes) =
                    (true, HashMap::default(), vec![], 0);
            }
        }
    }

    /// Takes in what a thread asked and worked out through an `Asking`, and leaves `ask` empty.
    pub(super) fn absorb(&mut self, ask: &mut ExpAsk) {
        self.asked += std::mem::take(&mut ask.asked);
        self.found += std::mem::take(&mut ask.found);
        ask.fresh_index.clear();
        ask.fresh_bytes = 0;
        for Fresh { key, value } in ask.fresh.drain(..) {
            let size = key.len() * size_of::<u64>() + value.len() * size_of::<C64>();
            if self.off || self.bytes + size > EXP_CACHE_BYTES {
                continue;
            }
            // Another thread may have worked out the same one.
            if let std::collections::hash_map::Entry::Vacant(slot) = self.known.entry(key) {
                slot.insert(self.values.len());
                self.values.push(value);
                self.bytes += size;
            }
        }
        self.judge();
    }
}

impl Exponentials for ExpCache {
    fn again(&mut self) {
        self.asked += 1;
        self.found += 1;
    }

    fn expm(
        &mut self,
        diagonal: &[C64],
        dt: f64,
        evolution: Evolution,
        exchange: impl FnOnce(&mut [C64]),
    ) -> std::borrow::Cow<'_, [C64]> {
        let n = diagonal.len();
        let compute = || exponential(diagonal, exchange);
        if n <= 2 || self.off {
            return compute().into();
        }
        self.asked += 1;
        self.judge();
        if self.off {
            return compute().into();
        }
        write_key(&mut self.key, diagonal, dt, evolution);
        if let Some(&i) = self.known.get(self.key.as_slice()) {
            self.found += 1;
            return self.values[i][..].into();
        }
        let value = compute();
        let size = self.key.len() * size_of::<u64>() + value.len() * size_of::<C64>();
        if self.bytes + size > EXP_CACHE_BYTES {
            return value.into();
        }
        self.bytes += size;
        self.known.insert(self.key.as_slice().into(), self.values.len());
        self.values.push(value.into_boxed_slice());
        self.values[self.values.len() - 1][..].into()
    }
}

/// An exponential that is not in the cache yet, with the key it belongs under.
pub(super) struct Fresh {
    key: Box<[u64]>,
    value: Box<[C64]>,
}

/// What the pathways that one thread took together asked an `ExpCache`, and the exponentials
/// they had to work out themselves.
#[derive(Default)]
pub(super) struct ExpAsk {
    fresh: Vec<Fresh>,
    fresh_index: HashMap<Box<[u64]>, usize, BuildHasherDefault<WordHasher>>,
    fresh_bytes: usize,
    key: Vec<u64>,
    asked: usize,
    found: usize,
}

/// A cache that several threads read at once, with the `ExpAsk` of one of them. What is new
/// stays in the `ExpAsk` until `ExpCache::absorb`.
pub(super) struct Asking<'a> {
    pub(super) cache: &'a ExpCache,
    pub(super) ask: &'a mut ExpAsk,
}

impl Exponentials for Asking<'_> {
    fn again(&mut self) {
        self.ask.asked += 1;
        self.ask.found += 1;
    }

    fn expm(
        &mut self,
        diagonal: &[C64],
        dt: f64,
        evolution: Evolution,
        exchange: impl FnOnce(&mut [C64]),
    ) -> std::borrow::Cow<'_, [C64]> {
        let (cache, n) = (self.cache, diagonal.len());
        let ExpAsk { fresh, fresh_index, fresh_bytes, key, asked, found } = &mut *self.ask;
        let compute = || exponential(diagonal, exchange);
        if n <= 2 || cache.off {
            return compute().into();
        }
        *asked += 1;
        write_key(key, diagonal, dt, evolution);
        if let Some(&i) = cache.known.get(key.as_slice()) {
            *found += 1;
            return cache.values[i][..].into();
        }
        if let Some(&i) = fresh_index.get(key.as_slice()) {
            *found += 1;
            return fresh[i].value[..].into();
        }
        let value = compute();
        let size = key.len() * size_of::<u64>() + value.len() * size_of::<C64>();
        if cache.bytes + *fresh_bytes + size > EXP_CACHE_BYTES {
            return value.into();
        }
        *fresh_bytes += size;
        let boxed_key: Box<[u64]> = key.as_slice().into();
        let idx = fresh.len();
        fresh_index.insert(boxed_key.clone(), idx);
        fresh.push(Fresh { key: boxed_key, value: value.into_boxed_slice() });
        fresh[idx].value[..].into()
    }
}

/// Shared deterministic Fx hasher for `ExpCache` (canonical definition in `vlab_primitives::linalg`).
pub(super) type WordHasher = vlab_primitives::linalg::FxHasher;
