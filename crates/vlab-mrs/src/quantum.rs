use std::f64::consts::TAU;
use vlab_primitives::linalg::C64;

/// 2x2 unitary `exp(i * angle * (cos_p I_x + sin_p I_y))` from pre-normalized `(cos_p, sin_p)`.
#[inline]
fn single_spin_rot_xy(angle: f64, cos_p: f64, sin_p: f64) -> [[C64; 2]; 2] {
    let (sh, ch) = (0.5 * angle).sin_cos();
    // i * sin(a/2) * [0, e^{-i ph}; e^{+i ph}, 0]
    let u01 = C64::new(sh * sin_p, sh * cos_p);
    let u10 = C64::new(-sh * sin_p, sh * cos_p);
    [[C64::new(ch, 0.0), u01], [u10, C64::new(ch, 0.0)]]
}

/// 2x2 unitary `exp(i * angle * (cos(phase) I_x + sin(phase) I_y))`: 90 degrees with phase 0 takes z
/// to +y, as in `bloch`.
#[inline]
pub(super) fn single_spin_rot(angle: f64, phase: f64) -> [[C64; 2]; 2] {
    let (sp, cp) = phase.sin_cos();
    single_spin_rot_xy(angle, cp, sp)
}

/// Apply `rho <- U rho U^H` where `U = kron_{k=0..n} u1` in `O(n * D^2)` via Kronecker butterfly.
pub(super) fn apply_global_single_spin_unitary(rho: &mut [C64], n: usize, u1: [[C64; 2]; 2]) {
    let d = 1usize << n;
    let u00 = u1[0][0];
    let u01 = u1[0][1];
    let u10 = u1[1][0];
    let u11 = u1[1][1];
    let u00c = u00.conj();
    let u01c = u01.conj();
    let u10c = u10.conj();
    let u11c = u11.conj();

    for bit in 0..n {
        let step = 1usize << bit;
        // Left multiply: rows (r, r + step) <- U * (r, r + step)
        for base in (0..d).step_by(step * 2) {
            for off in 0..step {
                let r0 = (base + off) * d;
                let r1 = (base + off + step) * d;
                for c in 0..d {
                    let a = rho[r0 + c];
                    let b = rho[r1 + c];
                    rho[r0 + c] = u00.mul(a).add(u01.mul(b));
                    rho[r1 + c] = u10.mul(a).add(u11.mul(b));
                }
            }
        }
        // Right multiply by U^H: cols (c, c + step) <- (c, c + step) * U^H
        for r in 0..d {
            let row = r * d;
            for base in (0..d).step_by(step * 2) {
                for off in 0..step {
                    let c0 = row + base + off;
                    let c1 = c0 + step;
                    let a = rho[c0];
                    let b = rho[c1];
                    rho[c0] = a.mul(u00c).add(b.mul(u01c));
                    rho[c1] = a.mul(u10c).add(b.mul(u11c));
                }
            }
        }
    }
}

/// Zeeman `M_z`-sector eigendecomposition of `H0` for block-sparse exact propagation.
pub(super) struct SectorEigen<'a> {
    pub(super) n: usize,
    pub(super) d: usize,
    pub(super) states: &'a [Vec<usize>],
    pub(super) evals: &'a [Vec<f64>],
    pub(super) vecs: &'a [Vec<f64>],
    /// Transverse relaxation rate in 1/s.
    pub(super) r2: f64,
}

impl SectorEigen<'_> {
    /// Build block-diagonal propagator `U_k = V_k diag(e^{-i 2pi E_k dt}) V_k^T` per Zeeman sector.
    pub(super) fn build_propagator(&self, dt_s: f64) -> Vec<Vec<C64>> {
        self.vecs
            .iter()
            .zip(self.evals)
            .map(|(v, ev)| {
                let m = ev.len();
                let phases: Vec<C64> =
                    ev.iter().map(|&e| C64::from_angle(-TAU * e * dt_s)).collect();
                let mut u = vec![C64::ZERO; m * m];
                for r in 0..m {
                    for c in r..m {
                        let mut sum = C64::ZERO;
                        for k in 0..m {
                            sum = sum.add(phases[k].scale(v[r * m + k] * v[c * m + k]));
                        }
                        u[r * m + c] = sum;
                        u[c * m + r] = sum;
                    }
                }
                u
            })
            .collect()
    }

    /// Block-sparse unitary conjugation `rho <- U rho U^H` using Zeeman sectors (no inner allocs).
    pub(super) fn conjugate(&self, rho: &mut [C64], u_blocks: &[Vec<C64>], tmp: &mut [C64]) {
        let d = self.d;
        // Pass 1: tmp = U * rho (row-sparse by sector).
        for (sec, u) in self.states.iter().zip(u_blocks) {
            let m = sec.len();
            if m == 1 {
                let r = sec[0];
                let u0 = u[0];
                let row = r * d;
                for j in 0..d {
                    tmp[row + j] = u0.mul(rho[row + j]);
                }
                continue;
            }
            if m == 2 {
                let (s0, s1) = (sec[0] * d, sec[1] * d);
                let (u00, u01, u10, u11) = (u[0], u[1], u[2], u[3]);
                for j in 0..d {
                    let a = rho[s0 + j];
                    let b = rho[s1 + j];
                    tmp[s0 + j] = u00.mul(a).add(u01.mul(b));
                    tmp[s1 + j] = u10.mul(a).add(u11.mul(b));
                }
                continue;
            }
            for (a, &r) in sec.iter().enumerate() {
                let dst = r * d;
                let u_row = a * m;
                let u0 = u[u_row];
                let s0 = sec[0] * d;
                for j in 0..d {
                    tmp[dst + j] = u0.mul(rho[s0 + j]);
                }
                for (b, &sb) in sec.iter().enumerate().skip(1) {
                    let uab = u[u_row + b];
                    let src = sb * d;
                    for j in 0..d {
                        tmp[dst + j] = tmp[dst + j].add(uab.mul(rho[src + j]));
                    }
                }
            }
        }
        // Pass 2: rho = tmp * U^H (column-sparse by sector).
        for i in 0..d {
            let row = i * d;
            for (sec, u) in self.states.iter().zip(u_blocks) {
                let m = sec.len();
                if m == 1 {
                    let c = sec[0];
                    rho[row + c] = tmp[row + c].mul(u[0].conj());
                    continue;
                }
                if m == 2 {
                    let (c0, c1) = (sec[0], sec[1]);
                    let a = tmp[row + c0];
                    let b = tmp[row + c1];
                    rho[row + c0] = a.mul(u[0].conj()).add(b.mul(u[1].conj()));
                    rho[row + c1] = a.mul(u[2].conj()).add(b.mul(u[3].conj()));
                    continue;
                }
                for (a, &c) in sec.iter().enumerate() {
                    let u_row = a * m;
                    let mut acc = C64::ZERO;
                    for (b, &sb) in sec.iter().enumerate() {
                        acc = acc.add(tmp[row + sb].mul(u[u_row + b].conj()));
                    }
                    rho[row + c] = acc;
                }
            }
        }
    }

    /// Transverse relaxation: scale every off-diagonal coherence (including zero-quantum
    /// coherences within the same Zeeman sector), leaving diagonal populations intact.
    pub(super) fn relax(&self, rho: &mut [C64], factor: f64) {
        if factor == 1.0 {
            return;
        }
        for (r, row) in rho.chunks_exact_mut(self.d).enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                if c != r {
                    *x = x.scale(factor);
                }
            }
        }
    }

    /// Keeps only the coherences of `order`; element (r, c) belongs to order `popcount(c) - popcount(r)`.
    pub(super) fn filter(&self, rho: &mut [C64], order: i32) {
        for (r, row) in rho.chunks_exact_mut(self.d).enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                if c.count_ones() as i32 - r.count_ones() as i32 != order {
                    *x = C64::ZERO;
                }
            }
        }
    }

    /// Turn by `cycles` about z for all spins together: a gradient at one place, or a field offset.
    /// Zero heap allocations and a single `sin_cos` call (powers built iteratively).
    #[inline]
    pub(super) fn turn(&self, rho: &mut [C64], cycles: f64) {
        if cycles == 0.0 {
            return;
        }
        self.relax_and_turn(rho, 1.0, cycles);
    }

    /// Fused transverse `T2` relaxation (`factor`) and global `z`-rotation (`cycles`) in one pass
    /// over `rho` using a single `sin_cos` call.
    #[inline]
    pub(super) fn relax_and_turn(&self, rho: &mut [C64], factor: f64, cycles: f64) {
        if cycles == 0.0 {
            self.relax(rho, factor);
            return;
        }
        debug_assert!(self.n <= crate::MAX_SPINS);
        let n = self.n;
        let step = C64::from_angle(-TAU * cycles);
        let mut factors = [C64::ONE; 2 * crate::MAX_SPINS + 1];
        let mut pow = C64::ONE;
        for k in 1..=n {
            pow = pow.mul(step);
            factors[n + k] = pow.scale(factor);
            factors[n - k] = pow.conj().scale(factor);
        }
        let zero_order_offdiag = C64::new(factor, 0.0);
        for a in 0..self.d {
            let a_ones = a.count_ones() as usize;
            let row = a * self.d;
            for b in 0..self.d {
                if a == b {
                    continue;
                }
                let k = n + b.count_ones() as usize - a_ones;
                let f = if k == n { zero_order_offdiag } else { factors[k] };
                rho[row + b] = rho[row + b].mul(f);
            }
        }
    }

    /// Merged Strang-split shaped RF propagation:
    /// `U_half -> U_rf[0] -> U_full -> U_rf[1] -> ... -> U_rf[M-1] -> U_half`.
    /// Merging interior `U_half * U_half = U_full` halves free conjugations at identical accuracy.
    /// Every sample is held for `substeps` equal steps of the splitting.
    pub(super) fn propagate_shaped_pulse(
        &self,
        rho: &mut [C64],
        dt_s: f64,
        b1_hz: &[[f64; 2]],
        substeps: usize,
        df_hz: f64,
        tmp: &mut [C64],
    ) {
        let step_dt = dt_s / substeps as f64;
        let total = b1_hz.len() * substeps;
        let u_half = self.build_propagator(0.5 * step_dt);
        let u_full = if total > 1 { Some(self.build_propagator(step_dt)) } else { None };
        self.propagate_shaped_pulse_with(
            rho,
            step_dt,
            b1_hz,
            substeps,
            df_hz,
            &u_half,
            u_full.as_deref(),
            tmp,
        );
    }

    /// Zero-allocation variant of [`Self::propagate_shaped_pulse`] reusing caller-cached
    /// `u_half = build_propagator(0.5 * step_dt)` and `u_full = build_propagator(step_dt)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propagate_shaped_pulse_with(
        &self,
        rho: &mut [C64],
        step_dt: f64,
        b1_hz: &[[f64; 2]],
        substeps: usize,
        df_hz: f64,
        u_half: &[Vec<C64>],
        u_full: Option<&[Vec<C64>]>,
        tmp: &mut [C64],
    ) {
        let total = b1_hz.len() * substeps;
        let (relax_half, relax_full) =
            ((-0.5 * self.r2 * step_dt).exp(), (-self.r2 * step_dt).exp());
        let step_mod = C64::from_angle(TAU * df_hz * step_dt);
        let mut cur_mod = C64::from_angle(TAU * df_hz * 0.5 * step_dt);

        self.conjugate(rho, u_half, tmp);
        self.relax(rho, relax_half);
        let held = b1_hz.iter().flat_map(|b| std::iter::repeat_n(b, substeps));
        for (idx, &[bx, by]) in held.enumerate() {
            let bx_mod = bx * cur_mod.re - by * cur_mod.im;
            let by_mod = bx * cur_mod.im + by * cur_mod.re;
            let amp = bx_mod.hypot(by_mod);
            if amp > 0.0 {
                let inv_amp = 1.0 / amp;
                let u1 =
                    single_spin_rot_xy(TAU * amp * step_dt, bx_mod * inv_amp, by_mod * inv_amp);
                apply_global_single_spin_unitary(rho, self.n, u1);
            }
            if idx + 1 < total {
                if let Some(uf) = u_full {
                    self.conjugate(rho, uf, tmp);
                    self.relax(rho, relax_full);
                }
                cur_mod = cur_mod.mul(step_mod);
            }
        }
        self.conjugate(rho, u_half, tmp);
        self.relax(rho, relax_half);
    }

    /// Transform matrix `a` into the flattened sector eigenbasis `V^T a V`.
    pub(super) fn to_eigenbasis(
        &self,
        a: &[C64],
        sector_offsets: &[usize],
        tmp: &mut [C64],
    ) -> Vec<C64> {
        let d = self.d;
        for ((sec, v), &off) in self.states.iter().zip(self.vecs).zip(sector_offsets) {
            let m = sec.len();
            for a_loc in 0..m {
                let dst = (off + a_loc) * d;
                let s0 = sec[0] * d;
                let v0 = v[a_loc];
                for j in 0..d {
                    tmp[dst + j] = a[s0 + j].scale(v0);
                }
                for (b_loc, &sb) in sec.iter().enumerate().skip(1) {
                    let vba = v[b_loc * m + a_loc];
                    let src = sb * d;
                    for j in 0..d {
                        tmp[dst + j] = tmp[dst + j].add(a[src + j].scale(vba));
                    }
                }
            }
        }
        let mut out = vec![C64::ZERO; d * d];
        for i in 0..d {
            let row = i * d;
            for ((sec, v), &off) in self.states.iter().zip(self.vecs).zip(sector_offsets) {
                let m = sec.len();
                for a_loc in 0..m {
                    let mut acc = C64::ZERO;
                    for (b_loc, &sb) in sec.iter().enumerate() {
                        acc = acc.add(tmp[row + sb].scale(v[b_loc * m + a_loc]));
                    }
                    out[row + off + a_loc] = acc;
                }
            }
        }
        out
    }
}

/// Cyclic Jacobi symmetric eigensolver: `A = V diag(evals) V^T`, accurate to `< 1e-14`.
pub(super) fn jacobi_symmetric_eigh(a_in: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    if d <= 1 {
        return (vec![a.first().copied().unwrap_or(0.0)], v);
    }

    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        for p in 0..d {
            for q in (p + 1)..d {
                max_off = max_off.max(a[p * d + q].abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for k in 0..d {
                    if k != p && k != q {
                        let akp = a[k * d + p];
                        let akq = a[k * d + q];
                        let np = c * akp - s * akq;
                        let nq = s * akp + c * akq;
                        a[k * d + p] = np;
                        a[p * d + k] = np;
                        a[k * d + q] = nq;
                        a[q * d + k] = nq;
                    }
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let evals = (0..d).map(|i| a[i * d + i]).collect();
    (evals, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_eigh_reconstructs_symmetric_matrix() {
        let a = [2.0, -1.0, 0.5, -1.0, 3.0, 1.2, 0.5, 1.2, 1.5];
        let (evals, v) = jacobi_symmetric_eigh(&a, 3);
        for i in 0..3 {
            for j in 0..3 {
                let mut rec = 0.0;
                for k in 0..3 {
                    rec += v[i * 3 + k] * evals[k] * v[j * 3 + k];
                }
                assert!((rec - a[i * 3 + j]).abs() < 1e-13);
            }
        }
    }
}
