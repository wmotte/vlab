//! Exact 6x6+6 affine event propagators and steady-state / implicit-adjoint linear solvers.

use super::{RfEventDiff, SimConfig};
use crate::{
    absorption::Absorption,
    bloch::{Lineshape, RelaxOp, SinCos, State6, pulse_affine},
};
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::solve_linear;
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;

/// Exact affine 6x6+6 map `m_out = A m_in + b` of a single event (for exact steady state
/// and fast backprop through fixed RF events).
#[derive(Clone, Copy)]
pub(super) struct Affine6 {
    pub a: [[f64; 6]; 6],
    pub b: State6,
}

impl Affine6 {
    pub fn identity() -> Self {
        let mut a = [[0.0; 6]; 6];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Affine6 { a, b: [0.0; 6] }
    }

    /// Closed-form affine map of `FreeEvent` (a turn about z followed by `relax`).
    #[inline]
    pub fn from_free(relax: &RelaxOp, (s, c): SinCos) -> Self {
        let mut a = [[0.0; 6]; 6];
        let mut b = [0.0; 6];
        let e2w = relax.e2w;
        a[0][0] = e2w * c;
        a[0][1] = -e2w * s;
        a[1][0] = e2w * s;
        a[1][1] = e2w * c;
        if !relax.has_bound {
            let e1 = relax.exp_m[0][0];
            a[2][2] = e1;
            b[2] = 1.0 - e1;
            a[3][3] = 1.0;
            a[4][4] = 1.0;
            a[5][5] = 1.0;
        } else {
            let e2b = relax.e2b;
            let (bs, bc) = relax.bound_extra_turn;
            // Combine water z-turn (s, c) with bound extra z-turn (bs, bc).
            let sb = s * bc + c * bs;
            let cb = c * bc - s * bs;
            let e = &relax.exp_m;
            a[2][2] = e[0][0];
            a[2][5] = e[0][1];
            b[2] = 1.0 - e[0][0] - e[0][1];
            a[3][3] = e2b * cb;
            a[3][4] = -e2b * sb;
            a[4][3] = e2b * sb;
            a[4][4] = e2b * cb;
            a[5][2] = e[1][0];
            a[5][5] = e[1][1];
            b[5] = 1.0 - e[1][0] - e[1][1];
        }
        Affine6 { a, b }
    }

    /// Fused affine map of an `RfEventDiff` (including optional carrier frame-exit z-turn).
    pub fn from_rf(
        r: &RfEventDiff,
        rf_rot: &Rf,
        tissue: &Tissue,
        cfg: &SimConfig,
        eff_offset: f64,
        absorbed: Option<&Absorption>,
    ) -> Self {
        let (mut a, mut b) = pulse_affine(
            &tissue.pools,
            cfg.lineshape,
            rf_rot,
            r.scale * cfg.b1_scale,
            |_| eff_offset,
            absorbed,
        );
        if r.freq_hz != 0.0 {
            let angle = 2.0 * PI * r.freq_hz * r.duration();
            let (s, c) = angle.sin_cos();
            let turn_rows = |a: &mut [[f64; 6]; 6], b: &mut State6, first: usize| {
                for j in 0..6 {
                    let (x, y) = (a[first][j], a[first + 1][j]);
                    a[first][j] = x * c - y * s;
                    a[first + 1][j] = x * s + y * c;
                }
                let (bx, by) = (b[first], b[first + 1]);
                b[first] = bx * c - by * s;
                b[first + 1] = bx * s + by * c;
            };
            turn_rows(&mut a, &mut b, 0);
            if tissue.pools.has_bound() && cfg.lineshape == Lineshape::Lorentz {
                turn_rows(&mut a, &mut b, 3);
            }
        }
        Affine6 { a, b }
    }

    #[inline(always)]
    pub fn apply(&self, s: State6, has_bound: bool) -> State6 {
        if !has_bound {
            [
                self.a[0][0] * s[0] + self.a[0][1] * s[1] + self.a[0][2] * s[2] + self.b[0],
                self.a[1][0] * s[0] + self.a[1][1] * s[1] + self.a[1][2] * s[2] + self.b[1],
                self.a[2][0] * s[0] + self.a[2][1] * s[1] + self.a[2][2] * s[2] + self.b[2],
                s[3],
                s[4],
                s[5],
            ]
        } else {
            let mut out = self.b;
            for i in 0..6 {
                let row = &self.a[i];
                out[i] += row[0] * s[0]
                    + row[1] * s[1]
                    + row[2] * s[2]
                    + row[3] * s[3]
                    + row[4] * s[4]
                    + row[5] * s[5];
            }
            out
        }
    }

    /// Compose `after(before(x))`.
    pub fn compose(&self, before: &Self, has_bound: bool) -> Self {
        let dim = if has_bound { 6 } else { 3 };
        let mut a = [[0.0; 6]; 6];
        let mut b = self.b;
        for i in 0..dim {
            for k in 0..dim {
                let aik = self.a[i][k];
                if aik != 0.0 {
                    b[i] += aik * before.b[k];
                    for j in 0..dim {
                        a[i][j] += aik * before.a[k][j];
                    }
                }
            }
        }
        if !has_bound {
            a[3][3] = 1.0;
            a[4][4] = 1.0;
            a[5][5] = 1.0;
        }
        Affine6 { a, b }
    }

    /// Multiply `A^T v` (exact linear adjoint through this event!).
    #[inline(always)]
    pub fn apply_transpose(&self, v: State6, has_bound: bool) -> State6 {
        if !has_bound {
            [
                self.a[0][0] * v[0] + self.a[1][0] * v[1] + self.a[2][0] * v[2],
                self.a[0][1] * v[0] + self.a[1][1] * v[1] + self.a[2][1] * v[2],
                self.a[0][2] * v[0] + self.a[1][2] * v[1] + self.a[2][2] * v[2],
                v[3],
                v[4],
                v[5],
            ]
        } else {
            let mut out = [0.0; 6];
            for i in 0..6 {
                let vi = v[i];
                if vi != 0.0 {
                    let row = &self.a[i];
                    for j in 0..6 {
                        out[j] += row[j] * vi;
                    }
                }
            }
            out
        }
    }
}

/// Solve `(I - A) m = b` for steady-state magnetisation.
pub(super) fn solve_steady(map: &Affine6, has_bound: bool) -> Result<State6, Error> {
    if !has_bound {
        let mut lhs = [[0.0; 3]; 3];
        let mut rhs = [0.0; 3];
        for i in 0..3 {
            rhs[i] = map.b[i];
            for j in 0..3 {
                lhs[i][j] = f64::from(u8::from(i == j)) - map.a[i][j];
            }
        }
        let w = solve_linear(lhs, rhs, 1e-15).ok_or_else(|| {
            Kind::Refused.error("steady-state fixed point is singular (no relaxation?)")
        })?;
        Ok([w[0], w[1], w[2], 0.0, 0.0, 1.0])
    } else {
        let mut lhs = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                lhs[i][j] = f64::from(u8::from(i == j)) - map.a[i][j];
            }
        }
        solve_linear(lhs, map.b, 1e-15).ok_or_else(|| {
            Kind::Refused.error("steady-state fixed point is singular (no relaxation?)")
        })
    }
}

/// Solve `(I - A^T) lambda = g0` for steady-state adjoint vector (implicit function theorem!).
pub(super) fn solve_steady_adjoint(
    map: &Affine6,
    g0: State6,
    has_bound: bool,
) -> Result<State6, Error> {
    if !has_bound {
        let mut lhs = [[0.0; 3]; 3];
        let mut rhs = [0.0; 3];
        for i in 0..3 {
            rhs[i] = g0[i];
            for j in 0..3 {
                lhs[i][j] = f64::from(u8::from(i == j)) - map.a[j][i];
            }
        }
        let w = solve_linear(lhs, rhs, 1e-15)
            .ok_or_else(|| Kind::Refused.error("steady-state adjoint system is singular"))?;
        Ok([w[0], w[1], w[2], 0.0, 0.0, 0.0])
    } else {
        let mut lhs = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                lhs[i][j] = f64::from(u8::from(i == j)) - map.a[j][i];
            }
        }
        solve_linear(lhs, g0, 1e-15)
            .ok_or_else(|| Kind::Refused.error("steady-state adjoint system is singular"))
    }
}
