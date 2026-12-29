//! Exact two-pool relaxation/exchange steppers, affine maps, and linear-algebra helpers.

use super::*;

/// A linear map on water only, with a constant in the last column: `[Wx, Wy, Wz, 1]`.
pub type Map3<T = f64> = [[T; 4]; 3];

/// A linear map on `(Wx, Wy, Wz, Bz)`, with a constant in the last column.
pub type Map4<T = f64> = [[T; 5]; 4];

/// A linear map on both pools, with a constant in the last column. Rows and columns hold x, y and
/// z of the water and then of the bound pool.
pub type Map<T = f64> = [[T; 7]; 6];

pub const IDENTITY3: Map3 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

pub const IDENTITY4: Map4 = [
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
];

/// Basis columns for `(Wx, Wy, Wz, Bz, 1)` inside the 6-component state vector.
pub(super) const SEED5: [[f64; 5]; 6] = [
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
];

pub const IDENTITY: Map = {
    let mut m = [[0.0; 7]; 6];
    let mut i = 0;
    while i < 6 {
        m[i][i] = 1.0;
        i += 1;
    }
    m
};

pub fn pack(s: &State) -> [f64; 6] {
    let (w, b) = (s.water, s.bound);
    [w[0], w[1], w[2], b[0], b[1], b[2]]
}

pub fn unpack(v: &[f64; 6]) -> State {
    State { water: [v[0], v[1], v[2]], bound: [v[3], v[4], v[5]] }
}

/// `m` becomes `a` after `m`, one column at a time and in place.
#[inline(always)]
pub fn apply_cols<T: Num, const D: usize, const W: usize, const N: usize>(
    a: &[[T; W]; D],
    m: &mut [[T; N]; D],
) {
    apply_affine_cols(a, m);
}

/// `a` after `b`.
#[inline(always)]
pub(super) fn compose<T: Num, const D: usize, const W: usize>(
    a: &[[T; W]; D],
    b: &[[T; W]; D],
) -> [[T; W]; D] {
    compose_affine(a, b)
}

/// Shortest run of samples that `runs` hands back.
const MIN_RUN: usize = 16;

/// Runs of samples that differ only by a turn about z: the same amplitude, a phase that grows by
/// the same step `delta` from one sample to the next, and the same offset. `seq` cuts a block pulse
/// with a frequency offset into thousands of such samples. Relaxation and exchange do not change
/// under a turn about z, so the map of sample `i` of a run is `Rz(i delta) Q Rz(-i delta)`, with
/// `Q` the map of its first sample, and the whole run is `Rz((L - 1) delta) (Q Rz(-delta))^(L - 1) Q`.
/// That takes some log2(L) products instead of L, and steps exactly as before.
///
/// Gives `(start, length, delta)` for every run of at least `MIN_RUN` samples. The phase step may
/// differ by 1e-12 radian within a run; over a run of 100,000 samples that adds up to 1e-7.
pub(super) fn runs(rf: &Rf, offset: &impl Fn(usize) -> f64) -> Vec<(usize, usize, f64)> {
    let b = &rf.b1;
    let n = b.len();
    // b[j] times the conjugate of b[j - 1], and the power of b[j].
    let step = |j: usize| {
        let ((x0, y0), (x1, y1)) = (b[j - 1], b[j]);
        (x1 * x0 + y1 * y0, y1 * x0 - x1 * y0)
    };
    let power = |j: usize| b[j].0 * b[j].0 + b[j].1 * b[j].1;
    let mut out = Vec::new();
    let mut i = 0;
    while i + MIN_RUN <= n {
        let (p, f, z) = (power(i), offset(i), step(i + 1));
        let tol = 1e-12 * p;
        let mut j = i + 1;
        while j < n {
            let zj = step(j);
            if (power(j) - p).abs() > tol
                || (zj.0 - z.0).abs() > tol
                || (zj.1 - z.1).abs() > tol
                || offset(j) != f
            {
                break;
            }
            j += 1;
        }
        if j - i >= MIN_RUN {
            out.push((i, j - i, z.1.atan2(z.0)));
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// `Rz(phi) m` on the rows `first` and `first + 1`; `sc` holds the sine and cosine of `phi`.
#[inline(always)]
pub fn turn_two_rows<T: Num, const D: usize, const W: usize>(
    m: &mut [[T; W]; D],
    first: usize,
    (s, c): (T, T),
) {
    for j in 0..W {
        let (x, y) = (m[first][j], m[first + 1][j]);
        m[first][j] = s.neg_mul_add(y, x * c);
        m[first + 1][j] = x.mul_add(s, y * c);
    }
}

/// `m Rz(phi)` on the columns `first` and `first + 1`.
#[inline(always)]
pub fn turn_two_cols<T: Num, const D: usize, const W: usize>(
    m: &mut [[T; W]; D],
    first: usize,
    (s, c): (T, T),
) {
    for row in m.iter_mut() {
        let (x, y) = (row[first], row[first + 1]);
        row[first] = x.mul_add(c, y * s);
        row[first + 1] = s.neg_mul_add(x, y * c);
    }
}

pub(super) fn power<T: Num, const D: usize, const W: usize>(
    base: [[T; W]; D],
    exp: usize,
) -> [[T; W]; D] {
    power_affine(base, exp)
}

/// Rotates the rows `first` to `first + 2`.
#[inline(always)]
pub(super) fn rotate_rows<T: Num, const N: usize, const D: usize>(
    m: &mut [[T; N]; D],
    first: usize,
    r: &[[T; 3]; 3],
) {
    for j in 0..N {
        let v = [m[first][j], m[first + 1][j], m[first + 2][j]];
        for (i, r) in r.iter().enumerate() {
            m[first + i][j] = r[2].mul_add(v[2], r[1].mul_add(v[1], r[0] * v[0]));
        }
    }
}

/// Relaxation and exchange over a fixed time, without rotation.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub(super) exchange: Exchange,
    pub(super) e2w: f64,
    pub(super) e2b: f64,
    /// What both longitudinal parts recover from zero.
    pub(super) recovery: [f64; 2],
    /// Additional z-rotation `(sin, cos)` of the bound pool relative to water during free evolution
    /// (`+2 * pi * bound_freq_offset_hz * dt`). `(0.0, 1.0)` when `bound_freq_offset_hz == 0.0`.
    pub bound_extra_turn: (f64, f64),
}

impl Step {
    #[inline]
    pub fn apply(&self, s: State) -> State {
        unpack(&self.apply6(pack(&s)))
    }

    /// The same on x, y and z of the water and then of the bound pool.
    #[inline(always)]
    pub fn apply6<T: Num>(&self, s: [T; 6]) -> [T; 6] {
        let one = T::splat(1.0);
        let (u, v) = (s[2] - one, s[5] - one);
        let e = &self.exchange.0;
        let e = [[T::splat(e[0][0]), T::splat(e[0][1])], [T::splat(e[1][0]), T::splat(e[1][1])]];
        let (e2w, e2b) = (T::splat(self.e2w), T::splat(self.e2b));
        [
            s[0] * e2w,
            s[1] * e2w,
            e[0][1].mul_add(v, e[0][0].mul_add(u, one)),
            s[3] * e2b,
            s[4] * e2b,
            e[1][1].mul_add(v, e[1][0].mul_add(u, one)),
        ]
    }

    #[inline(always)]
    pub fn apply3<T: Num>(&self, w: [T; 3]) -> [T; 3] {
        let (one, e1) = (T::splat(1.0), T::splat(self.exchange.0[0][0]));
        let e2w = T::splat(self.e2w);
        [w[0] * e2w, w[1] * e2w, (w[2] - one).mul_add(e1, one)]
    }

    #[inline(always)]
    pub fn apply4<T: Num>(&self, s: [T; 4]) -> [T; 4] {
        let one = T::splat(1.0);
        let (u, v) = (s[2] - one, s[3] - one);
        let e = &self.exchange.0;
        let e = [[T::splat(e[0][0]), T::splat(e[0][1])], [T::splat(e[1][0]), T::splat(e[1][1])]];
        let e2w = T::splat(self.e2w);
        [
            s[0] * e2w,
            s[1] * e2w,
            e[0][1].mul_add(v, e[0][0].mul_add(u, one)),
            e[1][1].mul_add(v, e[1][0].mul_add(u, one)),
        ]
    }

    /// The factor by which the transverse water decays.
    #[inline(always)]
    pub fn decay(&self) -> f64 {
        self.e2w
    }

    /// Longitudinal relaxation of the water alone, on row 2 of `N` columns.
    #[inline(always)]
    pub fn recover3<T: Num, const N: usize>(&self, m: &mut [[T; N]; 3]) {
        let e1 = T::splat(self.exchange.0[0][0]);
        for (j, v) in m[2].iter_mut().enumerate() {
            let rest = if j == N - 1 { self.recovery[0] } else { 0.0 };
            *v = v.mul_add(e1, T::splat(rest));
        }
    }

    /// Longitudinal relaxation and exchange, on rows 2 and 3 of `(Wx, Wy, Wz, Bz)`.
    #[inline(always)]
    pub fn recover4<T: Num, const N: usize>(&self, m: &mut [[T; N]; 4]) {
        let e = self.exchange.0.map(|r| r.map(T::splat));
        for j in 0..N {
            let (u, v) = (m[2][j], m[3][j]);
            for (i, e) in e.iter().enumerate() {
                let rest = if j == N - 1 { self.recovery[i] } else { 0.0 };
                m[2 + i][j] = e[1].mul_add(v, e[0].mul_add(u, T::splat(rest)));
            }
        }
    }

    /// One-pool relaxation for the columns of a map; only the last one recovers towards equilibrium.
    #[inline]
    pub fn relax3<T: Num, const N: usize>(&self, m: &mut [[T; N]; 3]) {
        let e1 = self.exchange.0[0][0];
        let (e2w, e1w) = (T::splat(self.e2w), T::splat(e1));
        for j in 0..N {
            m[0][j] = m[0][j] * e2w;
            m[1][j] = m[1][j] * e2w;
            m[2][j] = m[2][j] * e1w;
        }
        m[2][N - 1] = m[2][N - 1] + T::splat(1.0 - e1);
    }

    /// Reduced two-pool relaxation on a single state vector `(Wx, Wy, Wz, Bz)`.
    #[inline(always)]
    pub fn relax4_state<T: Num>(&self, s: &mut [T; 4]) {
        *s = self.apply4(*s);
    }

    /// Reduced two-pool relaxation on `(Wx, Wy, Wz, Bz)`.
    #[inline]
    pub fn relax4<T: Num, const N: usize>(&self, m: &mut [[T; N]; 4]) {
        let e = &self.exchange.0;
        let x = [[T::splat(e[0][0]), T::splat(e[0][1])], [T::splat(e[1][0]), T::splat(e[1][1])]];
        let e2w = T::splat(self.e2w);
        for j in 0..N {
            let (u, v) = (m[2][j], m[3][j]);
            m[0][j] = m[0][j] * e2w;
            m[1][j] = m[1][j] * e2w;
            m[2][j] = x[0][1].mul_add(v, x[0][0] * u);
            m[3][j] = x[1][1].mul_add(v, x[1][0] * u);
        }
        m[2][N - 1] = m[2][N - 1] + T::splat(1.0 - e[0][0] - e[0][1]);
        m[3][N - 1] = m[3][N - 1] + T::splat(1.0 - e[1][0] - e[1][1]);
    }

    /// The same for the columns of a map; only the last one recovers towards equilibrium.
    #[inline]
    pub fn relax<T: Num, const N: usize>(&self, m: &mut [[T; N]; 6]) {
        let e = &self.exchange.0;
        let x = [[T::splat(e[0][0]), T::splat(e[0][1])], [T::splat(e[1][0]), T::splat(e[1][1])]];
        let (e2w, e2b) = (T::splat(self.e2w), T::splat(self.e2b));
        for j in 0..N {
            let (u, v) = (m[2][j], m[5][j]);
            m[0][j] = m[0][j] * e2w;
            m[1][j] = m[1][j] * e2w;
            m[2][j] = x[0][1].mul_add(v, x[0][0] * u);
            m[3][j] = m[3][j] * e2b;
            m[4][j] = m[4][j] * e2b;
            m[5][j] = x[1][1].mul_add(v, x[1][0] * u);
        }
        m[2][N - 1] = m[2][N - 1] + T::splat(1.0 - e[0][0] - e[0][1]);
        m[5][N - 1] = m[5][N - 1] + T::splat(1.0 - e[1][0] - e[1][1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mt::lineshape;

    #[test]
    fn the_line_without_its_derivative_has_the_same_bits() {
        for f in [0.0, 400.0, 1000.0, -1000.1, 2500.0, -7300.0, 40e3, 1e6] {
            for t2 in [7e-6, 12e-6, 70e-6] {
                let both = super_lorentzian_val_and_deriv(f, t2).0;
                assert_eq!(super_lorentzian(f, t2).to_bits(), both.to_bits(), "{f} Hz, {t2} s");
            }
        }
    }

    /// Absorption over that of all power at one frequency, for a square pulse of duration `t` with
    /// bands at `bands` Hz, integrated over the spectrum that the formula gives.
    fn over_the_spectrum(t: f64, bands: &[f64], carrier: f64, t2: f64) -> f64 {
        let step = (0.05 / t).min(50.0);
        let (mut sum, mut whole) = (0.0, 0.0);
        let most = (250e3 / step) as i64;
        for k in -most..=most {
            let f = (k as f64 + 0.5) * step;
            // The wave is even about the middle of the pulse, so its spectrum is real.
            let b: f64 = bands.iter().map(|b| (PI * (f - b) * t).sin() / (PI * (f - b))).sum();
            sum += b * b * step * super_lorentzian(carrier + f, t2);
            whole += b * b * step;
        }
        // Beyond 250 kHz the line has ended.
        let energy = bands.len() as f64 * t;
        assert!(whole < 1.001 * energy && whole > 0.95 * energy, "{whole} of {energy}");
        sum / energy / super_lorentzian(carrier, t2)
    }

    #[test]
    fn a_block_pulse_absorbs_over_its_whole_spectrum() {
        for t2 in [7e-6, 12e-6] {
            for (t, carrier) in [
                (1e-4, 0.0),
                (2e-4, 0.0),
                (2e-4, 6000.0),
                (5e-4, 0.0),
                (1e-3, 0.0),
                (1e-3, -3000.0),
            ] {
                let right = over_the_spectrum(t, &[0.0], carrier, t2);
                for n in [1, 50, 200] {
                    let rf = Rf { dt: t / n as f64, b1: vec![(1e-5, 0.0); n] };
                    let got = Bands::new(&rf, carrier, &vec![carrier; n], t2).ratio(0.0, t2);
                    let label = format!("{t} s in {n}, {carrier} Hz: {got} against {right}");
                    assert!((got / right - 1.0).abs() < 1e-3, "{label}");
                }
            }
        }
        assert!(over_the_spectrum(2e-4, &[0.0], 0.0, 12e-6) < 0.8);
    }

    #[test]
    fn a_long_pulse_keeps_the_absorption_at_its_frequency() {
        for carrier in [0.0, 4000.0] {
            let off = |t: f64| {
                let rf = Rf { dt: t, b1: vec![(1e-6, 0.0)] };
                (Bands::new(&rf, carrier, &[carrier], 12e-6).ratio(0.0, 12e-6) - 1.0).abs()
            };
            assert!(off(0.1) < 5e-4 && off(1.0) < 1e-4, "{} {}", off(0.1), off(1.0));
        }
    }

    #[test]
    fn a_long_pulse_with_two_bands_finds_them() {
        let dt = 5e-6;
        for (t, band) in [(0.1, 5000.0), (0.5, 5000.0), (1.0, 1200.0)] {
            let n = (t / dt) as usize;
            let wave = |i: usize| (2.0 * PI * band * (i as f64 + 0.5) * dt).cos();
            let rf = Rf { dt, b1: (0..n).map(|i| (2e-6 * wave(i), 0.0)).collect() };
            let ratio = Bands::new(&rf, 0.0, &vec![0.0; n], 10e-6).ratio(0.0, 10e-6);
            // Steps of 5 us put a little of the power at 200 kHz, where the line has ended.
            let stairs = ((PI * band * dt).sin() / (PI * band * dt)).powi(2);
            let right = stairs * super_lorentzian(band, 10e-6) / super_lorentzian(0.0, 10e-6);
            assert!((ratio / right - 1.0).abs() < 1e-3, "{t} s: {ratio} against {right}");
        }
    }

    #[test]
    fn a_pulse_of_uneven_stretches_has_the_same_spectrum() {
        // The same two-band pulse as 3000 equal samples and with some of them cut in two.
        let dt = 1e-6;
        let wave = |i: usize| (2.0 * PI * 6000.0 * (i as f64 + 0.5) * dt).cos();
        let even: Vec<_> = (0..3000).map(|i| (wave(i), 0.3 * wave(i), dt)).collect();
        let uneven: Vec<_> = (even.iter().enumerate())
            .flat_map(|(i, &(x, y, dt))| match i % 7 {
                0 => vec![(x, y, 0.3 * dt), (x, y, 0.7 * dt)],
                _ => vec![(x, y, dt)],
            })
            .collect();
        let mean = |pulse: &[(f64, f64, f64)]| {
            let lines = lineshape::power_spectrum(pulse, 12e-6);
            assert!((lines.iter().map(|v| v.1).sum::<f64>() - 1.0).abs() < 1e-9);
            assert!(lines.windows(2).all(|w| w[0].0 < w[1].0));
            lines.iter().map(|&(f, p)| p * super_lorentzian(f, 12e-6)).sum::<f64>()
        };
        let gap = mean(&uneven) / mean(&even) - 1.0;
        // The mean over a cell takes away as much as a cell of 1 us does at 6 kHz.
        assert!(gap.abs() < 3e-4, "{gap}");
    }

    #[test]
    fn two_bands_absorb_where_their_power_lies() {
        let dt = 1e-6;
        let wave = |i: usize| (2.0 * PI * 3000.0 * (i as f64 + 0.5) * dt).cos();
        for t in [2e-3, 10e-3] {
            let n = (t / dt).round() as usize;
            let rf = Rf { dt, b1: (0..n).map(|i| (1e-5 * wave(i), 0.0)).collect() };
            // Sample by sample the pulse only changes sign, which looks like no offset at all.
            let ratio = Bands::new(&rf, 0.0, &vec![0.0; n], 12e-6).ratio(0.0, 12e-6);
            let expected = over_the_spectrum(t, &[-3000.0, 3000.0], 0.0, 12e-6);
            assert!((ratio / expected - 1.0).abs() < 1e-3, "{ratio} against {expected}");
            assert!(expected < 0.8);
        }
    }
}
