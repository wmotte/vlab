//! Exact forward and reverse-mode (adjoint / VJP) derivatives for 1-pool Bloch and 2-pool
//! Bloch-McConnell (MT) dynamics with finite-duration shaped RF pulses.
//!
//! Sign convention matches `vlab_primitives::bloch` and `vlab_primitives::mt`:
//! - `offset` is in Hz in the `bloch` sign (a spin `+f` Hz above centre has `offset = -f`).
//! - `b1` is `(Bx, By)` in tesla in the rotating frame of the file.

use super::absorption::Absorption;
use std::f64::consts::PI;
use vlab_primitives::GAMMA;
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::linalg::{compose_affine, cross3, dot3, power_affine};
use vlab_primitives::mt::{TwoPool, super_lorentzian_val_and_deriv};
use vlab_primitives::pulse::Rf;

/// Bound-pool absorption lineshape for two-pool MT differentiation (shared with [`vlab_primitives::mt`]).
pub use vlab_primitives::mt::Lineshape;

/// 6-component two-pool state `[Wx, Wy, Wz, Bx, By, Bz]`.
pub type State6 = [f64; 6];

/// Equilibrium state `[0, 0, 1, 0, 0, 1]`.
pub const REST6: State6 = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];

/// Small-angle threshold `q = |w|^2 <= SMALL_Q` where 9-term Taylor series achieve `< 1e-16`.
const SMALL_Q: f64 = 0.25;

/// Threshold of sub-steps per sample above which binary matrix exponentiation beats direct stepping.
const SQUARE_THRESHOLD_1POOL: usize = 8;
const SQUARE_THRESHOLD_2POOL: usize = 12;

/// Taylor coefficients of `sin(a)/a` (first=1) and `(1-cos(a))/a^2` (first=2) in `q = a^2`,
/// highest power first.
const fn series<const N: usize>(first: usize) -> [f64; N] {
    let mut out = [0.0; N];
    let mut term = 1.0 / first as f64;
    let mut k = 0;
    while k < N {
        out[N - 1 - k] = term;
        let n = (2 * k + first) as f64;
        term /= -(n + 1.0) * (n + 2.0);
        k += 1;
    }
    out
}

/// Derivative of a polynomial `sum_{k=0}^{N-1} c_k q^k` (stored highest-power-first),
/// returning `N-1` coefficients highest-power-first.
const fn poly_deriv<const N: usize, const M: usize>(p: [f64; N]) -> [f64; M] {
    let mut out = [0.0; M];
    let mut i = 0;
    while i < M {
        let power = (N - 1 - i) as f64;
        out[i] = p[i] * power;
        i += 1;
    }
    out
}

#[inline(always)]
fn eval_poly<const N: usize>(c: &[f64; N], q: f64) -> f64 {
    let mut acc = c[0];
    for &coeff in &c[1..] {
        acc = acc.mul_add(q, coeff);
    }
    acc
}

/// Evaluates `(cos(theta), a, b, d(cos)/dq, da/dq, db/dq)` where `q = theta^2`,
/// `a = sin(theta)/theta`, `b = (1 - cos(theta))/q`. Exact and smooth at `q = 0`.
#[inline(always)]
fn rodrigues_scalars(q: f64) -> (f64, f64, f64, f64, f64, f64) {
    const A_COEFF: [f64; 9] = series(1);
    const B_COEFF: [f64; 9] = series(2);
    const DA_COEFF: [f64; 8] = poly_deriv(A_COEFF);
    const DB_COEFF: [f64; 8] = poly_deriv(B_COEFF);
    if q <= SMALL_Q {
        let a = eval_poly(&A_COEFF, q);
        let b = eval_poly(&B_COEFF, q);
        let c = 1.0 - q * b;
        let dc = -0.5 * a;
        let da = eval_poly(&DA_COEFF, q);
        let db = eval_poly(&DB_COEFF, q);
        (c, a, b, dc, da, db)
    } else {
        let theta = q.sqrt();
        let (s, c) = theta.sin_cos();
        let a = s / theta;
        let b = (1.0 - c) / q;
        let dc = -0.5 * a;
        let da = (c - a) / (2.0 * q);
        let db = (a - 2.0 * b) / (2.0 * q);
        (c, a, b, dc, da, db)
    }
}

/// Precomputed Rodrigues rotation parameters shared across all `parts` sub-steps of one RF sample
/// and across both water and bound pools, avoiding redundant `sin_cos`/`sqrt`/Taylor work.
#[derive(Clone, Copy, Debug)]
struct RotCache {
    w: Vec3,
    turn: f64,
    c: f64,
    a: f64,
    b: f64,
    dc: f64,
    da: f64,
    db: f64,
}

impl RotCache {
    #[inline(always)]
    fn new(b1: (f64, f64), offset: f64, dt: f64) -> Self {
        let turn = -2.0 * PI * dt;
        let w = [b1.0 * GAMMA_HZ_PER_T * turn, b1.1 * GAMMA_HZ_PER_T * turn, offset * turn];
        let q = dot3(w, w);
        let (c, a, b, dc, da, db) = rodrigues_scalars(q);
        RotCache { w, turn, c, a, b, dc, da, db }
    }

    #[inline(always)]
    fn apply(&self, m: Vec3) -> Vec3 {
        let wxm = cross3(self.w, m);
        let wm = dot3(self.w, m);
        [
            self.c * m[0] + self.a * wxm[0] + self.b * wm * self.w[0],
            self.c * m[1] + self.a * wxm[1] + self.b * wm * self.w[1],
            self.c * m[2] + self.a * wxm[2] + self.b * wm * self.w[2],
        ]
    }

    #[inline(always)]
    fn matrix(&self) -> [[f64; 3]; 3] {
        let [x, y, z] = self.w;
        let (ax, ay, az) = (self.a * x, self.a * y, self.a * z);
        let (bx, by, bz) = (self.b * x, self.b * y, self.b * z);
        let (xy, xz, yz) = (bx * y, bx * z, by * z);
        let (xx, yy, zz) = (bx * x, by * y, bz * z);
        [
            [1.0 - (yy + zz), xy - az, xz + ay],
            [xy + az, 1.0 - (xx + zz), yz - ax],
            [xz - ay, yz + ax, 1.0 - (xx + yy)],
        ]
    }

    #[inline(always)]
    fn vjp(
        &self,
        m_in: Vec3,
        adj_out: Vec3,
        b1: (f64, f64),
        offset: f64,
    ) -> (Vec3, (f64, f64), f64, f64) {
        let wxa = cross3(self.w, adj_out);
        let wa = dot3(self.w, adj_out);
        let adj_m_in = [
            self.c * adj_out[0] - self.a * wxa[0] + self.b * wa * self.w[0],
            self.c * adj_out[1] - self.a * wxa[1] + self.b * wa * self.w[1],
            self.c * adj_out[2] - self.a * wxa[2] + self.b * wa * self.w[2],
        ];

        let mxa = cross3(m_in, adj_out);
        let wm = dot3(self.w, m_in);
        let ma = dot3(m_in, adj_out);
        let scalar = 2.0 * (self.dc * ma + self.da * dot3(self.w, mxa) + self.db * wm * wa);
        let adj_w = [
            scalar * self.w[0] + self.a * mxa[0] + self.b * (wa * m_in[0] + wm * adj_out[0]),
            scalar * self.w[1] + self.a * mxa[1] + self.b * (wa * m_in[1] + wm * adj_out[1]),
            scalar * self.w[2] + self.a * mxa[2] + self.b * (wa * m_in[2] + wm * adj_out[2]),
        ];

        let adj_b1 = (adj_w[0] * GAMMA_HZ_PER_T * self.turn, adj_w[1] * GAMMA_HZ_PER_T * self.turn);
        let adj_offset = adj_w[2] * self.turn;
        let adj_dt = -2.0
            * PI
            * (b1.0 * GAMMA_HZ_PER_T * adj_w[0]
                + b1.1 * GAMMA_HZ_PER_T * adj_w[1]
                + offset * adj_w[2]);
        (adj_m_in, adj_b1, adj_offset, adj_dt)
    }
}

/// Forward Rodrigues rotation around effective field `(b1.0, b1.1)` in T and `offset` in Hz
/// over duration `dt` in s.
#[inline]
pub fn rotate_forward(m: Vec3, b1: (f64, f64), offset: f64, dt: f64) -> Vec3 {
    RotCache::new(b1, offset, dt).apply(m)
}

/// Exact reverse-mode VJP of `m_out = rotate_forward(m_in, b1, offset, dt)`.
///
/// Given incoming adjoint `adj_out = dL/dm_out`, returns:
/// `(adj_m_in, adj_b1, adj_offset, adj_dt)`.
#[inline]
pub fn rotation_vjp(
    b1: (f64, f64),
    offset: f64,
    dt: f64,
    m_in: Vec3,
    adj_out: Vec3,
) -> (Vec3, (f64, f64), f64, f64) {
    RotCache::new(b1, offset, dt).vjp(m_in, adj_out, b1, offset)
}

/// Sine and cosine of a turn about z. Computed once per spin and event, and then shared by the
/// forward pass, the adjoint pass, and every cycle.
pub type SinCos = (f64, f64);

/// Forward z-rotation of transverse components over the angle with this sine and cosine:
/// `(x', y', z') = (x cos - y sin, x sin + y cos, z)`.
#[inline(always)]
pub fn z_turn_forward(m: Vec3, (s, c): SinCos) -> Vec3 {
    [m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]]
}

/// Exact reverse-mode VJP of `m_out = z_turn_forward(m_in, turn)`.
/// Returns `(adj_m_in, adj_angle)`.
#[inline(always)]
pub fn z_turn_vjp(m_out: Vec3, (s, c): SinCos, adj_out: Vec3) -> (Vec3, f64) {
    let adj_in = [adj_out[0] * c + adj_out[1] * s, -adj_out[0] * s + adj_out[1] * c, adj_out[2]];
    let adj_angle = adj_out[1] * m_out[0] - adj_out[0] * m_out[1];
    (adj_in, adj_angle)
}

/// Relaxation and two-pool longitudinal exchange propagator over duration `dt`, with exact
/// reverse-mode differentiation w.r.t. state, duration `dt`, and tissue relaxation parameters.
#[derive(Clone, Copy, Debug)]
pub struct RelaxOp {
    pub has_bound: bool,
    pub dt: f64,
    pub e2w: f64,
    pub e2b: f64,
    pub t2_water: f64,
    pub t2_bound: f64,
    /// Bound-pool chemical-shift offset relative to water in Hz (Pulseq `+B0` sign).
    pub bound_freq_offset_hz: f64,
    /// Additional free-evolution z-rotation `(sin, cos)` for the bound pool (`+2 pi f_b dt`).
    pub bound_extra_turn: SinCos,
    /// Longitudinal generator matrix `M` such that `d(u, v)/dt = -M (u, v)`.
    pub rate_m: [[f64; 2]; 2],
    /// Propagator `E = exp(-M * dt)`.
    pub exp_m: [[f64; 2]; 2],
}

impl RelaxOp {
    pub fn new(tissue: &TwoPool, dt: f64) -> Self {
        let has_bound = tissue.has_bound();
        let e2w = (-dt / tissue.t2_water).exp();
        let e2b = if has_bound { (-dt / tissue.t2_bound).exp() } else { 1.0 };
        let (rate_m, exp_m) = if !has_bound {
            let e1w = (-tissue.r1_water * dt).exp();
            let e1b = (-tissue.r1_bound * dt).exp();
            ([[tissue.r1_water, 0.0], [0.0, tissue.r1_bound]], [[e1w, 0.0], [0.0, e1b]])
        } else {
            let kwb = tissue.k_water_to_bound();
            let kbw = tissue.k_bound_to_water;
            let m = [[tissue.r1_water + kwb, -kwb], [-kbw, tissue.r1_bound + kbw]];
            let half_trace = 0.5 * (m[0][0] + m[1][1]);
            let root = ((0.5 * (m[0][0] - m[1][1])).powi(2) + m[0][1] * m[1][0]).sqrt();
            let (slow, fast) = (half_trace - root, half_trace + root);
            let (es, ef) = ((-slow * dt).exp(), (-fast * dt).exp());
            let gap = fast - slow;
            let exp_m = if gap < 1e-12 {
                [[es, 0.0], [0.0, es]]
            } else {
                let entry = |i: usize, j: usize| {
                    let id = f64::from(u8::from(i == j));
                    ((fast * id - m[i][j]) * es + (m[i][j] - slow * id) * ef) / gap
                };
                [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]]
            };
            (m, exp_m)
        };
        let bound_extra_turn = if tissue.bound_freq_offset_hz == 0.0 {
            (0.0, 1.0)
        } else {
            (2.0 * PI * tissue.bound_freq_offset_hz * dt).sin_cos()
        };
        RelaxOp {
            has_bound,
            dt,
            e2w,
            e2b,
            t2_water: tissue.t2_water,
            t2_bound: tissue.t2_bound,
            bound_freq_offset_hz: tissue.bound_freq_offset_hz,
            bound_extra_turn,
            rate_m,
            exp_m,
        }
    }

    #[inline(always)]
    pub fn apply(&self, s: State6) -> State6 {
        let e = &self.exp_m;
        let u = s[2] - 1.0;
        if !self.has_bound {
            [s[0] * self.e2w, s[1] * self.e2w, 1.0 + e[0][0] * u, s[3], s[4], s[5]]
        } else {
            let v = s[5] - 1.0;
            [
                s[0] * self.e2w,
                s[1] * self.e2w,
                1.0 + e[0][0] * u + e[0][1] * v,
                s[3] * self.e2b,
                s[4] * self.e2b,
                1.0 + e[1][0] * u + e[1][1] * v,
            ]
        }
    }

    /// The adjoint before the interval from the one after it: `vjp` without the duration.
    #[inline(always)]
    pub fn vjp_state(&self, adj_out: State6) -> State6 {
        let e = &self.exp_m;
        if !self.has_bound {
            [
                self.e2w * adj_out[0],
                self.e2w * adj_out[1],
                e[0][0] * adj_out[2],
                adj_out[3],
                adj_out[4],
                adj_out[5],
            ]
        } else {
            [
                self.e2w * adj_out[0],
                self.e2w * adj_out[1],
                e[0][0] * adj_out[2] + e[1][0] * adj_out[5],
                self.e2b * adj_out[3],
                self.e2b * adj_out[4],
                e[0][1] * adj_out[2] + e[1][1] * adj_out[5],
            ]
        }
    }

    /// Reverse-mode VJP of `s_out = self.apply(s_in)`.
    /// Returns `(adj_s_in, adj_dt)`.
    #[inline(always)]
    pub fn vjp(&self, s_out: State6, adj_out: State6) -> (State6, f64) {
        let adj_in = self.vjp_state(adj_out);
        let m = &self.rate_m;
        if !self.has_bound {
            let adj_dt = -(adj_out[0] * s_out[0] + adj_out[1] * s_out[1]) / self.t2_water
                - adj_out[2] * m[0][0] * (s_out[2] - 1.0);
            (adj_in, adj_dt)
        } else {
            let u_out = s_out[2] - 1.0;
            let v_out = s_out[5] - 1.0;
            let dm0 = m[0][0] * u_out + m[0][1] * v_out;
            let dm1 = m[1][0] * u_out + m[1][1] * v_out;
            let adj_dt = -(adj_out[0] * s_out[0] + adj_out[1] * s_out[1]) / self.t2_water
                - (adj_out[3] * s_out[3] + adj_out[4] * s_out[4]) / self.t2_bound
                - (adj_out[2] * dm0 + adj_out[5] * dm1);
            (adj_in, adj_dt)
        }
    }

    /// Sensitivity of `s_out = self.apply(s_in)` w.r.t. `(R1_water, R2_water)` (1/s),
    /// for Cramér-Rao Bound / quantitative MRI Fisher information calculations.
    #[inline]
    pub fn vjp_r1_r2_water(&self, s_in: State6, s_out: State6, adj_out: State6) -> (f64, f64) {
        let adj_r2 = -self.dt * (adj_out[0] * s_out[0] + adj_out[1] * s_out[1]);
        let adj_r1 = if !self.has_bound {
            -self.dt * adj_out[2] * (s_out[2] - 1.0)
        } else {
            let m = &self.rate_m;
            let half_trace = 0.5 * (m[0][0] + m[1][1]);
            let root = ((0.5 * (m[0][0] - m[1][1])).powi(2) + m[0][1] * m[1][0]).sqrt();
            let (l1, l2) = (half_trace - root, half_trace + root);
            let u_in = s_in[2] - 1.0;
            let v_in = s_in[5] - 1.0;
            if (l2 - l1).abs() < 1e-12 {
                let e = (-l1 * self.dt).exp();
                -self.dt * e * adj_out[2] * u_in
            } else {
                let gap = l2 - l1;
                let p1 = [
                    [(l2 - m[0][0]) / gap, -m[0][1] / gap],
                    [-m[1][0] / gap, (l2 - m[1][1]) / gap],
                ];
                let p2 =
                    [[(m[0][0] - l1) / gap, m[0][1] / gap], [m[1][0] / gap, (m[1][1] - l1) / gap]];
                let e1 = (-l1 * self.dt).exp();
                let e2 = (-l2 * self.dt).exp();
                let f11 = -self.dt * e1;
                let f22 = -self.dt * e2;
                let f12 = (e2 - e1) / gap;
                let mut de = [[0.0; 2]; 2];
                let ps = [p1, p2];
                let fs = [[f11, f12], [f12, f22]];
                for a in 0..2 {
                    for b in 0..2 {
                        let w = fs[a][b];
                        for i in 0..2 {
                            for j in 0..2 {
                                de[i][j] += w * ps[a][i][0] * ps[b][0][j];
                            }
                        }
                    }
                }
                adj_out[2] * (de[0][0] * u_in + de[0][1] * v_in)
                    + adj_out[5] * (de[1][0] * u_in + de[1][1] * v_in)
            }
        };
        (adj_r1, adj_r2)
    }

    /// Apply this relaxation operator in-place to an affine matrix `[[f64; W]; D]`
    /// whose last column `W - 1` holds the translation vector `b`.
    #[inline(always)]
    fn apply_affine3(&self, m: &mut [[f64; 4]; 3]) {
        let e1 = self.exp_m[0][0];
        let rec = 1.0 - e1;
        for j in 0..4 {
            m[0][j] *= self.e2w;
            m[1][j] *= self.e2w;
            m[2][j] = m[2][j] * e1 + if j == 3 { rec } else { 0.0 };
        }
    }

    #[inline(always)]
    fn apply_affine6(&self, m: &mut [[f64; 7]; 6]) {
        let e = &self.exp_m;
        let rec0 = 1.0 - e[0][0] - e[0][1];
        let rec1 = 1.0 - e[1][0] - e[1][1];
        for j in 0..7 {
            m[0][j] *= self.e2w;
            m[1][j] *= self.e2w;
            m[3][j] *= self.e2b;
            m[4][j] *= self.e2b;
            let (u, v) = (m[2][j], m[5][j]);
            let r0 = if j == 6 { rec0 } else { 0.0 };
            let r1 = if j == 6 { rec1 } else { 0.0 };
            m[2][j] = e[0][0] * u + e[0][1] * v + r0;
            m[5][j] = e[1][0] * u + e[1][1] * v + r1;
        }
    }
}

/// Derivative `d(super_lorentzian(delta_f, t2_bound)) / d(delta_f)`.
/// Zero inside the 1 kHz cutoff where `super_lorentzian` is held constant.
pub fn super_lorentzian_deriv(delta_f: f64, t2_bound: f64) -> f64 {
    super_lorentzian_val_and_deriv(delta_f, t2_bound).1
}

/// Whether the bound pool only saturates, along a super-Lorentzian / Generalized Bloch line.
fn saturates(tissue: &TwoPool, lineshape: Lineshape) -> bool {
    lineshape != Lineshape::Lorentz && tissue.has_bound()
}

/// What is left of the bound pool after `dt` at this absorption; 1 without one.
#[inline]
fn saturation(b1: (f64, f64), line: Option<f64>, dt: f64) -> f64 {
    line.map_or(1.0, |g| (-PI * GAMMA * GAMMA * (b1.0 * b1.0 + b1.1 * b1.1) * g * dt).exp())
}

/// Number of Strang-split sub-steps per RF sample for a given tissue and lineshape.
/// Matches `vlab::mt::TwoPool::parts` (Lorentz) and `prepare_super_lorentz_states` (Super-Lorentz).
pub fn pulse_parts(tissue: &TwoPool, rf: &Rf, lineshape: Lineshape) -> usize {
    match lineshape {
        Lineshape::Lorentz => tissue.parts(rf),
        Lineshape::SuperLorentz | Lineshape::GeneralizedBloch => {
            if !tissue.has_bound() {
                tissue.parts(rf)
            } else {
                (rf.dt / 10e-6 * (1.0 - 1e-12)).ceil().max(1.0) as usize
            }
        }
    }
}

/// Reusable scratch buffers for `pulse_forward_and_vjp_with` to eliminate per-call heap churn.
#[derive(Clone, Debug, Default)]
pub struct PulseScratch {
    checkpoints: Vec<State6>,
    rot_cache: Vec<RotCache>,
    rot_b_cache: Vec<RotCache>,
    sat_cache: Vec<f64>,
    sub_start: Vec<State6>,
    sub_pre_rot: Vec<State6>,
    sub_post_rot: Vec<State6>,
    sub_end: Vec<State6>,
}

/// Forward propagation of a finite-duration shaped RF pulse with optional amplitude `scale`,
/// per-sample frequency offset `offset_hz(i)` (in `bloch` sign!) and lineshape. `absorbed` holds the
/// super-Lorentzian absorption of this pulse at this offset, if the caller already has it.
pub fn pulse_forward(
    tissue: &TwoPool,
    lineshape: Lineshape,
    mut state: State6,
    rf: &Rf,
    scale: f64,
    offset_hz: impl Fn(usize) -> f64,
    absorbed: Option<&Absorption>,
) -> State6 {
    if rf.b1.is_empty() {
        return state;
    }
    let parts = pulse_parts(tissue, rf, lineshape);
    let dt = rf.dt / parts as f64;
    let half = RelaxOp::new(tissue, 0.5 * dt);
    let has_bound = tissue.has_bound();
    let b_shift = tissue.bound_freq_offset_hz;
    let line = saturates(tissue, lineshape).then(|| match absorbed {
        Some(known) => known.line,
        None => Absorption::new(rf, tissue.t2_bound, |i| offset_hz(i) - b_shift, false, false).line,
    });

    match lineshape {
        Lineshape::Lorentz => {
            for (i, &(bx, by)) in rf.b1.iter().enumerate() {
                let b1 = (bx * scale, by * scale);
                let off = offset_hz(i);
                let rot = RotCache::new(b1, off, dt);
                let rot_b = if has_bound && b_shift != 0.0 {
                    RotCache::new(b1, off - b_shift, dt)
                } else {
                    rot
                };
                for _ in 0..parts {
                    state = half.apply(state);
                    let w = rot.apply([state[0], state[1], state[2]]);
                    state[0] = w[0];
                    state[1] = w[1];
                    state[2] = w[2];
                    if has_bound {
                        let b = rot_b.apply([state[3], state[4], state[5]]);
                        state[3] = b[0];
                        state[4] = b[1];
                        state[5] = b[2];
                    }
                    state = half.apply(state);
                }
            }
        }
        Lineshape::GeneralizedBloch => {
            let scaled_rf = if (scale - 1.0).abs() <= 1e-15 {
                rf.clone()
            } else {
                Rf { dt: rf.dt, b1: rf.b1.iter().map(|&(x, y)| (x * scale, y * scale)).collect() }
            };
            let (w, bz) = vlab_primitives::mt::gen_bloch::pulse_generalized_bloch(
                tissue,
                [state[0], state[1], state[2]],
                state[5],
                &scaled_rf,
                offset_hz(0),
            );
            state = [w[0], w[1], w[2], 0.0, 0.0, bz];
        }
        Lineshape::SuperLorentz => {
            if has_bound {
                state[3] = 0.0;
                state[4] = 0.0;
            }
            for (i, &(bx, by)) in rf.b1.iter().enumerate() {
                let b1 = (bx * scale, by * scale);
                let off = offset_hz(i);
                let rot = RotCache::new(b1, off, dt);
                let sat = saturation(b1, line, dt);
                for _ in 0..parts {
                    state = half.apply(state);
                    let w = rot.apply([state[0], state[1], state[2]]);
                    state[0] = w[0];
                    state[1] = w[1];
                    state[2] = w[2];
                    if has_bound {
                        state[5] *= sat;
                    }
                    state = half.apply(state);
                }
            }
        }
    }
    state
}

#[inline(always)]
fn rotate_affine_rows<const D: usize, const W: usize>(
    m: &mut [[f64; W]; D],
    first: usize,
    r: &[[f64; 3]; 3],
) {
    for j in 0..W {
        let [v0, v1, v2] = [m[first][j], m[first + 1][j], m[first + 2][j]];
        m[first][j] = r[0][0] * v0 + r[0][1] * v1 + r[0][2] * v2;
        m[first + 1][j] = r[1][0] * v0 + r[1][1] * v1 + r[1][2] * v2;
        m[first + 2][j] = r[2][0] * v0 + r[2][1] * v1 + r[2][2] * v2;
    }
}

/// Build the exact 6x6+6 affine map `(A, b)` of a finite-duration RF pulse in a single fused
/// pass (computing each rotation matrix and Super-Lorentzian absorption ONCE per sample, and
/// using binary matrix exponentiation when `parts` is large).
pub fn pulse_affine(
    tissue: &TwoPool,
    lineshape: Lineshape,
    rf: &Rf,
    scale: f64,
    offset_hz: impl Fn(usize) -> f64,
    absorbed: Option<&Absorption>,
) -> ([[f64; 6]; 6], State6) {
    let mut a = [[0.0; 6]; 6];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut b = [0.0; 6];
    if rf.b1.is_empty() {
        return (a, b);
    }

    let parts = pulse_parts(tissue, rf, lineshape);
    let dt = rf.dt / parts as f64;
    let half = RelaxOp::new(tissue, 0.5 * dt);
    let has_bound = tissue.has_bound();

    if !has_bound {
        let mut m = [[0.0; 4]; 3];
        m[0][0] = 1.0;
        m[1][1] = 1.0;
        m[2][2] = 1.0;
        for (i, &(bx, by)) in rf.b1.iter().enumerate() {
            let r = RotCache::new((bx * scale, by * scale), offset_hz(i), dt).matrix();
            if parts >= SQUARE_THRESHOLD_1POOL {
                let mut step = [[0.0; 4]; 3];
                step[0][0] = 1.0;
                step[1][1] = 1.0;
                step[2][2] = 1.0;
                half.apply_affine3(&mut step);
                rotate_affine_rows(&mut step, 0, &r);
                half.apply_affine3(&mut step);
                let pow = power_affine(step, parts);
                m = compose_affine(&pow, &m);
            } else {
                for _ in 0..parts {
                    half.apply_affine3(&mut m);
                    rotate_affine_rows(&mut m, 0, &r);
                    half.apply_affine3(&mut m);
                }
            }
        }
        for i in 0..3 {
            b[i] = m[i][3];
            for j in 0..3 {
                a[i][j] = m[i][j];
            }
        }
        return (a, b);
    }

    // Two-pool (Lorentz or Super-Lorentz): fused 6x7 affine matrix.
    let mut m = [[0.0; 7]; 6];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if lineshape == Lineshape::SuperLorentz {
        m[3][3] = 0.0;
        m[4][4] = 0.0;
    }
    let b_shift = tissue.bound_freq_offset_hz;
    let line = saturates(tissue, lineshape).then(|| match absorbed {
        Some(known) => known.line,
        None => Absorption::new(rf, tissue.t2_bound, |i| offset_hz(i) - b_shift, false, false).line,
    });

    for (i, &(bx, by)) in rf.b1.iter().enumerate() {
        let b1 = (bx * scale, by * scale);
        let off = offset_hz(i);
        let r = RotCache::new(b1, off, dt).matrix();
        let rb = if lineshape == Lineshape::Lorentz && b_shift != 0.0 {
            RotCache::new(b1, off - b_shift, dt).matrix()
        } else {
            r
        };
        let sat = saturation(b1, line, dt);

        if parts >= SQUARE_THRESHOLD_2POOL {
            let mut step = [[0.0; 7]; 6];
            for (d, row) in step.iter_mut().enumerate() {
                row[d] = 1.0;
            }
            half.apply_affine6(&mut step);
            rotate_affine_rows(&mut step, 0, &r);
            if lineshape == Lineshape::Lorentz {
                rotate_affine_rows(&mut step, 3, &rb);
            } else {
                for v in &mut step[5] {
                    *v *= sat;
                }
            }
            half.apply_affine6(&mut step);
            let pow = power_affine(step, parts);
            m = compose_affine(&pow, &m);
        } else {
            for _ in 0..parts {
                half.apply_affine6(&mut m);
                rotate_affine_rows(&mut m, 0, &r);
                if lineshape == Lineshape::Lorentz {
                    rotate_affine_rows(&mut m, 3, &rb);
                } else {
                    for v in &mut m[5] {
                        *v *= sat;
                    }
                }
                half.apply_affine6(&mut m);
            }
        }
    }

    for i in 0..6 {
        b[i] = m[i][6];
        for j in 0..6 {
            a[i][j] = m[i][j];
        }
    }
    (a, b)
}

/// Reverse-mode sensitivities of a finite-duration RF pulse.
#[derive(Clone, Debug)]
pub struct PulseGrad {
    /// Adjoint w.r.t. initial 6-state `dL/ds_in`.
    pub adj_state: State6,
    /// Adjoint w.r.t. each complex RF sample `dL/d(bx_i, by_i)` in T^-1 (empty when `!want_b1`).
    pub adj_b1: Vec<(f64, f64)>,
    /// Adjoint w.r.t. overall amplitude multiplier `scale`.
    pub adj_scale: f64,
    /// Adjoint w.r.t. uniform RF phase shift `dL/d(phase_rad)` computed on-the-fly without
    /// needing `adj_b1` allocated!
    pub adj_phase: f64,
    /// Sum of adjoints w.r.t. `offset_hz(i)` across all samples, in Hz^-1 (in `bloch` sign).
    pub adj_offset_sum: f64,
    /// Per-sample adjoint w.r.t. `offset_hz(i)` (populated only when `want_offset_vec` is true).
    pub adj_offset_per_sample: Vec<f64>,
    /// Adjoint w.r.t. total pulse sample duration `rf.dt` in s^-1.
    pub adj_dt: f64,
    /// Adjoint w.r.t. `(R1_water, R2_water)` (1/s) during the pulse.
    pub adj_r1_r2_water: (f64, f64),
}

/// Configuration for a single-pass pulse forward + VJP call.
#[derive(Clone, Copy, Debug)]
pub struct PulseVjpConfig<'a> {
    pub lineshape: Lineshape,
    pub scale: f64,
    /// The super-Lorentzian absorption of this pulse, if the caller already has it. Without its
    /// derivatives to each sample, those of the pulse miss their part in the saturation.
    pub absorbed: Option<&'a Absorption>,
    pub want_b1: bool,
    pub want_offset_vec: bool,
    pub want_r1_r2: bool,
}

/// Single-pass forward + exact reverse-mode VJP through a finite-duration RF pulse.
///
/// Calls `seed(final_state) -> (extra, adj_out)` once after the forward checkpoint pass and
/// immediately backpropagates from those checkpoints, eliminating a redundant second forward pass.
pub fn pulse_forward_and_vjp_with<R>(
    tissue: &TwoPool,
    initial: State6,
    rf: &Rf,
    cfg: PulseVjpConfig<'_>,
    offset_hz: impl Fn(usize) -> f64,
    scratch: &mut PulseScratch,
    seed: impl FnOnce(State6) -> (R, State6),
) -> (State6, R, PulseGrad) {
    let PulseVjpConfig { lineshape, scale, absorbed, want_b1, want_offset_vec, want_r1_r2 } = cfg;
    let n = rf.b1.len();
    let mut adj_b1 = if want_b1 { vec![(0.0, 0.0); n] } else { Vec::new() };
    let mut adj_offset_per_sample = if want_offset_vec { vec![0.0; n] } else { Vec::new() };
    if n == 0 {
        let (extra, adj_out) = seed(initial);
        return (
            initial,
            extra,
            PulseGrad {
                adj_state: adj_out,
                adj_b1,
                adj_scale: 0.0,
                adj_phase: 0.0,
                adj_offset_sum: 0.0,
                adj_offset_per_sample,
                adj_dt: 0.0,
                adj_r1_r2_water: (0.0, 0.0),
            },
        );
    }

    let parts = pulse_parts(tissue, rf, lineshape);
    let dt = rf.dt / parts as f64;
    let half = RelaxOp::new(tissue, 0.5 * dt);
    let has_bound = tissue.has_bound();

    let b_shift = tissue.bound_freq_offset_hz;
    let own;
    let absorbed = match absorbed {
        _ if !saturates(tissue, lineshape) => None,
        Some(known) => Some(known),
        None => {
            own = Absorption::new(
                rf,
                tissue.t2_bound,
                |i| offset_hz(i) - b_shift,
                want_b1,
                want_offset_vec,
            );
            Some(&own)
        }
    };
    let line = absorbed.map(|a| a.line);

    // Forward pass: checkpoint state and cache per-sample `RotCache` & saturation so the reverse
    // pass never recomputes `sqrt`/`sin_cos`/`exp` (~2x faster inner loop in GRAPE/pTx).
    let separate_bound_rot = has_bound && lineshape == Lineshape::Lorentz && b_shift != 0.0;
    scratch.checkpoints.clear();
    scratch.checkpoints.reserve(n + 1);
    scratch.rot_cache.clear();
    scratch.rot_cache.reserve(n);
    scratch.rot_b_cache.clear();
    if separate_bound_rot {
        scratch.rot_b_cache.reserve(n);
    }
    scratch.sat_cache.clear();
    if has_bound && lineshape == Lineshape::SuperLorentz {
        scratch.sat_cache.reserve(n);
    }
    let mut state = initial;
    if lineshape == Lineshape::SuperLorentz && has_bound {
        state[3] = 0.0;
        state[4] = 0.0;
    }
    scratch.checkpoints.push(state);
    for (i, &(bx, by)) in rf.b1.iter().enumerate() {
        let b1 = (bx * scale, by * scale);
        let off = offset_hz(i);
        let rot = RotCache::new(b1, off, dt);
        scratch.rot_cache.push(rot);
        let rot_b = if separate_bound_rot {
            let rb = RotCache::new(b1, off - b_shift, dt);
            scratch.rot_b_cache.push(rb);
            rb
        } else {
            rot
        };
        let sat = if has_bound && lineshape == Lineshape::SuperLorentz {
            let s = saturation(b1, line, dt);
            scratch.sat_cache.push(s);
            s
        } else {
            1.0
        };
        for _ in 0..parts {
            state = half.apply(state);
            let w = rot.apply([state[0], state[1], state[2]]);
            state[0] = w[0];
            state[1] = w[1];
            state[2] = w[2];
            if has_bound {
                if lineshape == Lineshape::Lorentz {
                    let b = rot_b.apply([state[3], state[4], state[5]]);
                    state[3] = b[0];
                    state[4] = b[1];
                    state[5] = b[2];
                } else {
                    state[5] *= sat;
                }
            }
            state = half.apply(state);
        }
        scratch.checkpoints.push(state);
    }
    let final_state = state;
    let (extra, mut adj_out) = seed(final_state);

    // Reverse pass: recompute sub-steps inside each sample from its checkpoint using cached RotCache.
    scratch.sub_pre_rot.resize(parts, REST6);
    scratch.sub_post_rot.resize(parts, REST6);
    scratch.sub_end.resize(parts, REST6);
    if want_r1_r2 {
        scratch.sub_start.resize(parts, REST6);
    }

    let mut adj_scale = 0.0;
    let mut adj_phase = 0.0;
    let mut adj_offset_sum = 0.0;
    let mut adj_dt_sub = 0.0;
    let mut adj_line = 0.0;
    let g_sl = line.unwrap_or(0.0);
    let mut adj_r1 = 0.0;
    let mut adj_r2 = 0.0;

    for i in (0..n).rev() {
        let (bx, by) = rf.b1[i];
        let b1 = (bx * scale, by * scale);
        let off = offset_hz(i);
        let off_b = off - b_shift;
        let rot = scratch.rot_cache[i];
        let rot_b = if separate_bound_rot { scratch.rot_b_cache[i] } else { rot };
        let sat = if has_bound && lineshape == Lineshape::SuperLorentz {
            scratch.sat_cache[i]
        } else {
            1.0
        };

        // Replay the `parts` sub-steps of sample `i` with precomputed `rot`.
        let mut s = scratch.checkpoints[i];
        for p in 0..parts {
            if want_r1_r2 {
                scratch.sub_start[p] = s;
            }
            s = half.apply(s);
            scratch.sub_pre_rot[p] = s;
            let w = rot.apply([s[0], s[1], s[2]]);
            s[0] = w[0];
            s[1] = w[1];
            s[2] = w[2];
            if has_bound {
                if lineshape == Lineshape::Lorentz {
                    let b = rot_b.apply([s[3], s[4], s[5]]);
                    s[3] = b[0];
                    s[4] = b[1];
                    s[5] = b[2];
                } else {
                    s[5] *= sat;
                }
            }
            scratch.sub_post_rot[p] = s;
            s = half.apply(s);
            scratch.sub_end[p] = s;
        }

        let mut sample_adj_b1 = (0.0, 0.0);
        let mut sample_adj_off = 0.0;

        for p in (0..parts).rev() {
            if want_r1_r2 {
                let (dr1, dr2) =
                    half.vjp_r1_r2_water(scratch.sub_post_rot[p], scratch.sub_end[p], adj_out);
                adj_r1 += dr1;
                adj_r2 += dr2;
            }
            let (mut adj_mid, adt2) = half.vjp(scratch.sub_end[p], adj_out);
            adj_dt_sub += 0.5 * adt2;

            let pre = scratch.sub_pre_rot[p];
            let (aw_in, ab1_w, aoff_w, adt_w) =
                rot.vjp([pre[0], pre[1], pre[2]], [adj_mid[0], adj_mid[1], adj_mid[2]], b1, off);
            adj_mid[0] = aw_in[0];
            adj_mid[1] = aw_in[1];
            adj_mid[2] = aw_in[2];
            sample_adj_b1.0 += ab1_w.0;
            sample_adj_b1.1 += ab1_w.1;
            sample_adj_off += aoff_w;
            adj_dt_sub += adt_w;

            if has_bound {
                if lineshape == Lineshape::Lorentz {
                    let (ab_in, ab1_b, aoff_b, adt_b) = rot_b.vjp(
                        [pre[3], pre[4], pre[5]],
                        [adj_mid[3], adj_mid[4], adj_mid[5]],
                        b1,
                        off_b,
                    );
                    adj_mid[3] = ab_in[0];
                    adj_mid[4] = ab_in[1];
                    adj_mid[5] = ab_in[2];
                    sample_adj_b1.0 += ab1_b.0;
                    sample_adj_b1.1 += ab1_b.1;
                    sample_adj_off += aoff_b;
                    adj_dt_sub += adt_b;
                } else {
                    let post_bz = scratch.sub_post_rot[p][5];
                    let adj_bz_post = adj_mid[5];
                    adj_mid[5] = sat * adj_bz_post;
                    let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
                    let common = -PI * post_bz * adj_bz_post;
                    let factor_b1 = common * g_sl * dt * 2.0 * GAMMA * GAMMA;
                    sample_adj_b1.0 += factor_b1 * b1.0;
                    sample_adj_b1.1 += factor_b1 * b1.1;
                    adj_line += common * w1_sq * dt;
                    adj_dt_sub += common * w1_sq * g_sl;
                }
            }

            if want_r1_r2 {
                let (dr1, dr2) =
                    half.vjp_r1_r2_water(scratch.sub_start[p], scratch.sub_pre_rot[p], adj_mid);
                adj_r1 += dr1;
                adj_r2 += dr2;
            }
            let (adj_prev, adt1) = half.vjp(scratch.sub_pre_rot[p], adj_mid);
            adj_dt_sub += 0.5 * adt1;
            adj_out = adj_prev;
        }

        // Chain rule from `b1 = (bx * scale, by * scale)` and uniform phase rotation:
        // d(bx cos p - by sin p)/dp = -by, d(bx sin p + by cos p)/dp = +bx (evaluated at p=0).
        let gb1x = sample_adj_b1.0 * scale;
        let gb1y = sample_adj_b1.1 * scale;
        adj_scale += sample_adj_b1.0 * bx + sample_adj_b1.1 * by;
        adj_phase += -gb1x * by + gb1y * bx;
        adj_offset_sum += sample_adj_off;
        if want_b1 {
            adj_b1[i] = (gb1x, gb1y);
        }
        if want_offset_vec {
            adj_offset_per_sample[i] = sample_adj_off;
        }
    }

    let mut adj_dt = adj_dt_sub / parts as f64;
    if let Some(a) = absorbed {
        adj_out[3] = 0.0;
        adj_out[4] = 0.0;
        // The mean absorption does not change with the amplitude or the phase of the whole pulse.
        adj_offset_sum += adj_line * a.by_offset;
        adj_dt += adj_line * a.by_dt;
        for (sum, by) in adj_b1.iter_mut().zip(&a.by_b1) {
            sum.0 += adj_line * by.0;
            sum.1 += adj_line * by.1;
        }
        for (sum, by) in adj_offset_per_sample.iter_mut().zip(&a.by_sample_offset) {
            *sum += adj_line * by;
        }
    }

    (
        final_state,
        extra,
        PulseGrad {
            adj_state: adj_out,
            adj_b1,
            adj_scale,
            adj_phase,
            adj_offset_sum,
            adj_offset_per_sample,
            adj_dt,
            adj_r1_r2_water: (adj_r1, adj_r2),
        },
    )
}

/// Convenience wrapper for `pulse_forward_and_vjp_with` when `adj_out` is already known.
pub fn pulse_vjp(
    tissue: &TwoPool,
    initial: State6,
    rf: &Rf,
    cfg: PulseVjpConfig<'_>,
    offset_hz: impl Fn(usize) -> f64,
    adj_out: State6,
) -> (State6, PulseGrad) {
    let mut scratch = PulseScratch::default();
    let (final_s, (), grad) =
        pulse_forward_and_vjp_with(tissue, initial, rf, cfg, offset_hz, &mut scratch, |_| {
            ((), adj_out)
        });
    (final_s, grad)
}
