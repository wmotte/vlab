//! Spinach-style spin-order-restricted Liouville-space (IK-basis) and Redfield/Lindblad
//! relaxation + chemical-exchange MRS simulator for large spin-1/2 networks (up to 32 spins).
//!
//! Uses a bit-packed product-operator basis (`2 bits/spin`: `0 = E, 1 = I_z, 2 = I_+, 3 = I_-`)
//! restricted to spin order `<= max_spin_order` (Spinach `IK-2(k)` state-space reduction),
//! enabling exact polynomial-size simulation of 10-32+ coupled spins with:
//! - Coherent chemical shifts and isotropic scalar J-couplings (`L_coh = -i [H, .]`),
//! - Spin-by-spin exact `SO(3)` hard RF rotations in `O(N * dim)` time,
//! - Redfield / Lindblad relaxation superoperator:
//!   - Auto-relaxation (`R1_k` with thermal equilibrium recovery, `R2_k`),
//!   - Dipolar cross-relaxation / NOE (`sigma_ij` coupling `I_z^i <-> I_z^j`, Solomon equations),
//!   - Cross-correlated relaxation / CCR (`eta_ij` coupling `I_+-^i <-> 2 I_+-^i I_z^j`,
//!     producing differential multiplet line broadening),
//!   - First-order chemical exchange (`k_ab` between exchanging spins `a <-> b`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{C64, dot3};

use crate::{JCoupling, MrsSettings, MrsStep, SpinSystem, Voxel, spectrum::compute_spectrum};

/// Maximum spins representable in a single 64-bit packed product operator (`2 bits/spin`).
pub const MAX_LIOUVILLE_SPINS: usize = 32;
/// Safety cap on restricted Liouville basis dimension.
const MAX_BASIS_DIM: usize = 65_536;

/// Dipolar cross-relaxation (NOE) rate `sigma_ij` (1/s) between spins `i` and `j`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoeCoupling {
    pub i: usize,
    pub j: usize,
    /// Solomon cross-relaxation rate `sigma_ij` in 1/s (positive for small molecules, negative for
    /// large slow-tumbling macromolecules).
    pub sigma_per_s: f64,
}

/// CSA-dipolar cross-correlated relaxation (CCR) rate `eta_ij` (1/s) on spin `i` coupled to spin `j`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CcrCoupling {
    pub i: usize,
    pub j: usize,
    /// Transverse CCR rate `eta_xy` in 1/s coupling `I_+-^i <-> 2 I_+-^i I_z^j`.
    pub eta_per_s: f64,
}

/// First-order chemical exchange rate `k_ab` (1/s) between spin `a` and spin `b`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeLink {
    pub a: usize,
    pub b: usize,
    /// Forward rate `a -> b` in 1/s.
    pub k_ab_per_s: f64,
    /// Backward rate `b -> a` in 1/s (equal to `k_ab_per_s` for symmetric two-site exchange).
    pub k_ba_per_s: f64,
}

/// Redfield/Lindblad relaxation and chemical-exchange specification for Liouville-space MRS.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedfieldModel {
    /// Optional per-spin longitudinal relaxation rates `R1_k` (1/s); falls back to `1/system.t1_s`.
    #[serde(default)]
    pub r1_per_s: Vec<f64>,
    /// Optional per-spin transverse relaxation rates `R2_k` (1/s); falls back to `1/system.t2_s`.
    #[serde(default)]
    pub r2_per_s: Vec<f64>,
    /// Dipolar cross-relaxation (NOE) pairs.
    #[serde(default)]
    pub noe: Vec<NoeCoupling>,
    /// CSA-dipolar cross-correlated relaxation pairs (differential doublet broadening).
    #[serde(default)]
    pub ccr: Vec<CcrCoupling>,
    /// Two-site chemical exchange links.
    #[serde(default)]
    pub exchange: Vec<ExchangeLink>,
}

/// Basis reduction and propagation settings for the Spinach-style Liouville/IK-basis solver.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiouvilleConfig {
    /// Maximum spin order kept in the IK product-operator basis (`1..=4`, default `2`).
    #[serde(default = "default_max_order")]
    pub max_spin_order: usize,
    /// Restrict multi-spin operators to spins within graph distance `<= max_graph_dist` along
    /// J/NOE/CCR links (`None` = all spin pairs up to `max_spin_order`).
    #[serde(default)]
    pub max_graph_dist: Option<usize>,
    /// Maximum sub-step duration for sparse Taylor/Krylov Liouvillian integration (default `1e-3 s`).
    #[serde(default = "default_substep")]
    pub max_substep_s: f64,
}

fn default_max_order() -> usize {
    2
}

fn default_substep() -> f64 {
    1e-3
}

impl Default for LiouvilleConfig {
    fn default() -> Self {
        Self { max_spin_order: 2, max_graph_dist: None, max_substep_s: 1e-3 }
    }
}

/// Output of a Liouville-space IK-basis + Redfield MRS simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiouvilleResult {
    pub dwell_s: f64,
    pub fid: Vec<[f64; 2]>,
    pub spectrum: Vec<[f64; 2]>,
    pub freq_hz: Vec<f64>,
    pub ppm: Vec<f64>,
    pub echo_signal: [f64; 2],
    /// Dimension of the spin-order-restricted Liouville basis (vs `4^N` full space).
    pub basis_dim: usize,
    /// Final longitudinal expectation values `<I_z^k>` per spin (normalized to `1.0` at rest).
    pub mz_per_spin: Vec<f64>,
}

// Operator codes per 2-bit spin slot:
// 0 = E (identity), 1 = I_z, 2 = I_+ (= I_x + i I_y), 3 = I_- (= I_x - i I_y).
const OP_E: u64 = 0;
const OP_Z: u64 = 1;
const OP_P: u64 = 2;
const OP_M: u64 = 3;

#[inline]
fn get_op(state: u64, spin: usize) -> u64 {
    (state >> (2 * spin)) & 3
}

#[inline]
fn set_op(state: u64, spin: usize, op: u64) -> u64 {
    (state & !(3u64 << (2 * spin))) | (op << (2 * spin))
}

#[inline]
fn coherence_order(state: u64, n: usize) -> i32 {
    let mut q = 0i32;
    for k in 0..n {
        match get_op(state, k) {
            OP_P => q += 1,
            OP_M => q -= 1,
            _ => {}
        }
    }
    q
}

/// Build the IK-basis of packed product operators up to `max_spin_order` (always includes identity `0`
/// for thermal equilibrium recovery).
fn build_ik_basis(
    n: usize,
    max_order: usize,
    adj: &[Vec<usize>],
    max_graph_dist: Option<usize>,
) -> Result<(Vec<u64>, HashMap<u64, usize>), Error> {
    // Precompute shortest-path distances if graph locality pruning is enabled.
    let dist_mat: Option<Vec<Vec<usize>>> = max_graph_dist.map(|_| {
        let mut dm = vec![vec![usize::MAX; n]; n];
        for (s, row) in dm.iter_mut().enumerate().take(n) {
            row[s] = 0;
            let mut q = std::collections::VecDeque::new();
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                let d = row[u];
                for &v in &adj[u] {
                    if row[v] == usize::MAX {
                        row[v] = d + 1;
                        q.push_back(v);
                    }
                }
            }
        }
        dm
    });

    let mut states = vec![0u64]; // index 0 = identity E (for thermal recovery)
    let mut chosen = Vec::with_capacity(max_order);

    fn rec(
        n: usize,
        start: usize,
        remaining: usize,
        chosen: &mut Vec<usize>,
        dist_mat: &Option<Vec<Vec<usize>>>,
        max_dist: Option<usize>,
        states: &mut Vec<u64>,
    ) -> Result<(), Error> {
        if remaining == 0 {
            // Enumerate all 3^k non-identity operator combinations for `chosen` spins.
            let k = chosen.len();
            let combos = 3usize.pow(k as u32);
            if states.len() + combos > MAX_BASIS_DIM {
                return Err(Kind::Refused.error(format!(
                    "Liouville IK-basis exceeds {MAX_BASIS_DIM} states; lower max_spin_order or set max_graph_dist"
                )));
            }
            for mut mask in 0..combos {
                let mut st = 0u64;
                for &sp in chosen.iter() {
                    let op = (mask % 3) as u64 + 1;
                    mask /= 3;
                    st = set_op(st, sp, op);
                }
                states.push(st);
            }
            return Ok(());
        }
        for sp in start..n {
            if let (Some(dm), Some(md)) = (dist_mat, max_dist)
                && chosen.iter().any(|&prev| dm[prev][sp] > md)
            {
                continue;
            }
            chosen.push(sp);
            rec(n, sp + 1, remaining - 1, chosen, dist_mat, max_dist, states)?;
            chosen.pop();
        }
        Ok(())
    }

    for order in 1..=max_order {
        rec(n, 0, order, &mut chosen, &dist_mat, max_graph_dist, &mut states)?;
    }
    let mut index = HashMap::with_capacity(states.len() * 2);
    for (idx, &st) in states.iter().enumerate() {
        index.insert(st, idx);
    }
    Ok((states, index))
}

/// Sparse CSR superoperator `L` acting on Liouville state vector `v`: `dv/dt = L v`.
struct SparseSuperOp {
    dim: usize,
    /// `(row, col, val)` stored grouped by row via CSR arrays.
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    vals: Vec<C64>,
    /// Maximum column/row 1-norm estimate for adaptive Taylor-step sizing.
    norm_inf: f64,
}

impl SparseSuperOp {
    fn from_triplets(dim: usize, triplets: Vec<(usize, usize, C64)>) -> Self {
        let mut by_row: Vec<Vec<(usize, C64)>> = vec![Vec::new(); dim];
        for (r, c, v) in triplets {
            if v.norm_sq() == 0.0 {
                continue;
            }
            if let Some(entry) = by_row[r].iter_mut().find(|(col, _)| *col == c) {
                entry.1 = entry.1.add(v);
            } else {
                by_row[r].push((c, v));
            }
        }
        let mut row_ptr = Vec::with_capacity(dim + 1);
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        let mut norm_inf = 0.0_f64;
        row_ptr.push(0);
        for row in by_row {
            let mut rsum = 0.0_f64;
            for (c, v) in row {
                let nrm = v.norm();
                if nrm > 1e-18 {
                    col_idx.push(c);
                    vals.push(v);
                    rsum += nrm;
                }
            }
            norm_inf = norm_inf.max(rsum);
            row_ptr.push(col_idx.len());
        }
        Self { dim, row_ptr, col_idx, vals, norm_inf }
    }

    /// Sparse matrix-vector multiply `out = L * x`.
    #[inline]
    fn matvec(&self, x: &[C64], out: &mut [C64]) {
        for r in 0..self.dim {
            let mut acc = C64::ZERO;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc = acc.add(self.vals[idx].mul(x[self.col_idx[idx]]));
            }
            out[r] = acc;
        }
    }

    /// Propagate `v <- exp(dt * L) * v` via adaptive sub-stepped 14-term Taylor expansion using
    /// caller-supplied scratch buffers (`term`, `next`, both length `self.dim`) for zero heap
    /// allocations per dwell/substep (`O(nnz)` per matvec, exact to `< 1e-12`).
    fn propagate_with_scratch(
        &self,
        v: &mut [C64],
        dt_s: f64,
        max_substep_s: f64,
        term: &mut [C64],
        next: &mut [C64],
    ) {
        if dt_s <= 0.0 || self.norm_inf == 0.0 {
            return;
        }
        let steps_norm = (self.norm_inf * dt_s / 0.5).ceil() as usize;
        let steps_max = (dt_s / max_substep_s.max(1e-7)).ceil() as usize;
        let n_steps = steps_norm.max(steps_max).max(1);
        let h = dt_s / n_steps as f64;

        for _ in 0..n_steps {
            term.copy_from_slice(v);
            for k in 1..=14 {
                self.matvec(term, next);
                let fac = h / k as f64;
                let mut max_t = 0.0_f64;
                for i in 0..self.dim {
                    let t_i = next[i].scale(fac);
                    term[i] = t_i;
                    v[i] = v[i].add(t_i);
                    max_t = max_t.max(t_i.norm());
                }
                if max_t < 1e-15 {
                    break;
                }
            }
        }
    }
}

/// Exact single-spin commutator action `-i * [op_A, op_B]` on `(E, Z, P, M)` basis:
/// Returns up to 2 `(coeff, result_op)` terms.
/// Using standard conventions:
/// `[Z, P] = +P`, `[Z, M] = -M`, `[P, M] = 2 Z`,
/// and in product basis `2 * O_i O_j` carries an extra factor of 1/2 for `I_z^2 = 1/4 E` etc.
/// Specifically for isotropic J-coupling `H_J = 2 pi J (I_z^i I_z^j + 0.5 (I_+^i I_-^j + I_-^i I_+^j))`:
/// Let `op` be normalized product operator `prod_k B_k` where `B_k in {E, I_z, I_+, I_-}`.
/// Notice `I_z I_+ = +0.5 I_+`, `I_+ I_z = -0.5 I_+`, `I_z I_- = -0.5 I_-`, `I_- I_z = +0.5 I_-`,
/// `I_+ I_- = 0.5 E + I_z`, `I_- I_+ = 0.5 E - I_z`, `I_z I_z = 0.25 E`.
fn mul_single(a: u64, b: u64) -> [(C64, u64); 2] {
    match (a, b) {
        (OP_E, x) | (x, OP_E) => [(C64::ONE, x), (C64::ZERO, OP_E)],
        (OP_Z, OP_Z) => [(C64::new(0.25, 0.0), OP_E), (C64::ZERO, OP_E)],
        (OP_Z, OP_P) => [(C64::new(0.5, 0.0), OP_P), (C64::ZERO, OP_E)],
        (OP_P, OP_Z) => [(C64::new(-0.5, 0.0), OP_P), (C64::ZERO, OP_E)],
        (OP_Z, OP_M) => [(C64::new(-0.5, 0.0), OP_M), (C64::ZERO, OP_E)],
        (OP_M, OP_Z) => [(C64::new(0.5, 0.0), OP_M), (C64::ZERO, OP_E)],
        (OP_P, OP_M) => [(C64::new(0.5, 0.0), OP_E), (C64::ONE, OP_Z)],
        (OP_M, OP_P) => [(C64::new(0.5, 0.0), OP_E), (C64::new(-1.0, 0.0), OP_Z)],
        (OP_P, OP_P) | (OP_M, OP_M) => [(C64::ZERO, OP_E), (C64::ZERO, OP_E)],
        _ => unreachable!(),
    }
}

/// Add `-i * coeff * [A_i A_j, B_i B_j]` for a two-spin Hamiltonian term `coeff * A_i A_j`
/// acting on basis state `col_state` (with other spins unchanged).
#[allow(clippy::too_many_arguments)]
fn add_two_spin_commutator(
    triplets: &mut Vec<(usize, usize, C64)>,
    index: &HashMap<u64, usize>,
    col_idx: usize,
    col_state: u64,
    spin_i: usize,
    spin_j: usize,
    a_i: u64,
    a_j: u64,
    minus_i_coeff: C64,
) {
    let b_i = get_op(col_state, spin_i);
    let b_j = get_op(col_state, spin_j);
    // Compute A*B - B*A on (spin_i, spin_j):
    let ab_i = mul_single(a_i, b_i);
    let ab_j = mul_single(a_j, b_j);
    let ba_i = mul_single(b_i, a_i);
    let ba_j = mul_single(b_j, a_j);

    for (ci, oi) in ab_i {
        if ci.norm_sq() == 0.0 {
            continue;
        }
        for (cj, oj) in ab_j {
            if cj.norm_sq() == 0.0 {
                continue;
            }
            let st = set_op(set_op(col_state, spin_i, oi), spin_j, oj);
            if let Some(&row_idx) = index.get(&st) {
                triplets.push((row_idx, col_idx, minus_i_coeff.mul(ci.mul(cj))));
            }
        }
    }
    for (ci, oi) in ba_i {
        if ci.norm_sq() == 0.0 {
            continue;
        }
        for (cj, oj) in ba_j {
            if cj.norm_sq() == 0.0 {
                continue;
            }
            let st = set_op(set_op(col_state, spin_i, oi), spin_j, oj);
            if let Some(&row_idx) = index.get(&st) {
                triplets.push((row_idx, col_idx, minus_i_coeff.mul(ci.mul(cj)).scale(-1.0)));
            }
        }
    }
}

/// Precomputed per-spin index lookup table for zero-HashMap, zero-allocation RF pulse rotations
/// across `ShapedPulse` waveforms (eliminating `O(N * dim * steps)` hash lookups).
struct PulseTable {
    /// For each spin `0..n`, lists `(col_idx, op_local (0=Z,1=P,2=M), [dst_Z, dst_P, dst_M])`
    /// with `usize::MAX` when a destination falls outside the truncated IK basis.
    per_spin: Vec<Vec<(usize, usize, [usize; 3])>>,
}

impl PulseTable {
    fn build(states: &[u64], index: &HashMap<u64, usize>, n: usize) -> Self {
        let mut per_spin = Vec::with_capacity(n);
        for spin in 0..n {
            let mut entries = Vec::new();
            for (col_idx, &st) in states.iter().enumerate() {
                let op = get_op(st, spin);
                if op == OP_E {
                    continue;
                }
                let dsts = [OP_Z, OP_P, OP_M].map(|dst_op| {
                    index.get(&set_op(st, spin, dst_op)).copied().unwrap_or(usize::MAX)
                });
                entries.push((col_idx, (op - 1) as usize, dsts));
            }
            per_spin.push(entries);
        }
        Self { per_spin }
    }

    fn apply(&self, v: &mut [C64], next: &mut [C64], angle_rad: f64, phase_rad: f64) {
        let (sa, ca) = angle_rad.sin_cos();
        let (sp, cp) = phase_rad.sin_cos();
        let e_pp = C64::new(cp, sp);
        let e_mp = C64::new(cp, -sp);
        let e_2p = e_pp.mul(e_pp);
        let e_2m = e_mp.mul(e_mp);
        let i_unit = C64::new(0.0, 1.0);
        let c2 = 0.5 * (1.0 + ca);
        let s2 = 0.5 * (1.0 - ca);
        let m: [[C64; 3]; 3] = [
            [C64::new(ca, 0.0), i_unit.scale(-sa).mul(e_pp), i_unit.scale(sa).mul(e_mp)],
            [i_unit.scale(-0.5 * sa).mul(e_mp), C64::new(c2, 0.0), e_2m.scale(s2)],
            [i_unit.scale(0.5 * sa).mul(e_pp), e_2p.scale(s2), C64::new(c2, 0.0)],
        ];

        for entries in &self.per_spin {
            // Identity-on-this-spin components stay copied; active spin components are overwritten.
            next.copy_from_slice(v);
            for &(col_idx, _, _) in entries {
                next[col_idx] = C64::ZERO;
            }
            for &(col_idx, c_local, dsts) in entries {
                let coeff = v[col_idx];
                if coeff.norm_sq() == 0.0 {
                    continue;
                }
                for (r_local, &dst_idx) in dsts.iter().enumerate() {
                    if dst_idx != usize::MAX {
                        let w = m[r_local][c_local];
                        if w.norm_sq() > 0.0 {
                            next[dst_idx] = next[dst_idx].add(coeff.mul(w));
                        }
                    }
                }
            }
            v.copy_from_slice(next);
        }
    }
}

/// Apply a spatially uniform z-phase turn `cycles` to every product operator in the IK basis:
/// coherence order `p` rotates by `exp(-i 2 pi cycles * p)` in O(dim) time (stack-allocated).
fn turn_liouville(rho: &mut [C64], states: &[u64], n: usize, cycles: f64) {
    if cycles == 0.0 {
        return;
    }
    let mut cache = [C64::ONE; 2 * MAX_LIOUVILLE_SPINS + 1];
    for (k, slot) in cache.iter_mut().take(2 * n + 1).enumerate() {
        let p = k as i32 - n as i32;
        *slot = C64::from_angle(-TAU * cycles * p as f64);
    }
    for (val, &st) in rho.iter_mut().zip(states) {
        if st != 0 && val.norm_sq() > 0.0 {
            let idx = (coherence_order(st, n) + n as i32) as usize;
            *val = val.mul(cache[idx]);
        }
    }
}

/// Simulate a spin-1/2 system in Spinach-style spin-order-restricted Liouville space (up to 32
/// spins) with full Redfield/Lindblad relaxation (auto-relaxation, NOE dipolar cross-relaxation,
/// CSA-dipolar cross-correlated relaxation, and McConnell chemical exchange).
pub fn simulate_liouville(
    system: &SpinSystem,
    steps: &[MrsStep],
    redfield: &RedfieldModel,
    config: LiouvilleConfig,
    settings: MrsSettings,
) -> Result<LiouvilleResult, Error> {
    simulate_liouville_impl(system, steps, redfield, config, settings, None)
}

/// 3D spatially localized Liouville IK-basis MRS simulation over a [`Voxel`] grid (supporting
/// `SlicePulse`, `Gradient`, `ShapedPulse`, `GaussianPulse`, `PhaseShift`, `HardPulse`, `Delay`,
/// and `CoherenceFilter`) for large J-coupled spin systems up to 32 spins with Redfield NOE/CCR
/// and chemical exchange.
pub fn simulate_liouville_voxel(
    system: &SpinSystem,
    steps: &[MrsStep],
    redfield: &RedfieldModel,
    config: LiouvilleConfig,
    settings: MrsSettings,
    voxel: &Voxel,
) -> Result<LiouvilleResult, Error> {
    simulate_liouville_impl(system, steps, redfield, config, settings, Some(voxel))
}

fn check_input(
    system: &SpinSystem,
    config: &LiouvilleConfig,
    settings: &MrsSettings,
) -> Result<(), Error> {
    let n = system.shifts_ppm.len();
    if n == 0 || n > MAX_LIOUVILLE_SPINS {
        return Err(Kind::Usage
            .error(format!("Liouville MRS requires 1..={MAX_LIOUVILLE_SPINS} spins, got {n}")));
    }
    if !(1..=4).contains(&config.max_spin_order) {
        return Err(Kind::Usage.error("LiouvilleConfig::max_spin_order must be in 1..=4"));
    }
    if !config.max_substep_s.is_finite() || config.max_substep_s <= 0.0 {
        return Err(Kind::Usage.error("LiouvilleConfig::max_substep_s must be finite and > 0"));
    }
    crate::validate_settings(settings)?;
    if settings.tr_s.is_some() || settings.t1_s.is_some() {
        return Err(Kind::Usage.error(
            "simulate_liouville takes relaxation from the spin system and the Redfield model; \
             tr_s and t1_s in the settings do not apply",
        ));
    }

    if !system.shifts_ppm.iter().all(|v| v.is_finite())
        || !system.scale.is_finite()
        || system.scale < 0.0
        || system.t2_s.is_some_and(|v| !v.is_finite() || v <= 0.0)
        || system.t1_s.is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err(Kind::Usage.error("invalid SpinSystem parameters in simulate_liouville"));
    }
    Ok(())
}

/// Which spins are joined by a coupling, cross-relaxation or exchange; the basis can be pruned by the
/// distance in this graph.
fn spin_graph(system: &SpinSystem, redfield: &RedfieldModel) -> Result<Vec<Vec<usize>>, Error> {
    let n = system.shifts_ppm.len();
    let mut adj = vec![Vec::<usize>::new(); n];
    for c in &system.couplings {
        if c.i >= n || c.j >= n || c.i == c.j || !c.hz.is_finite() {
            return Err(Kind::Usage.error("invalid JCoupling in simulate_liouville"));
        }
        adj[c.i].push(c.j);
        adj[c.j].push(c.i);
    }
    for e in &redfield.noe {
        if e.i >= n || e.j >= n || e.i == e.j || !e.sigma_per_s.is_finite() {
            return Err(Kind::Usage.error("invalid NoeCoupling in RedfieldModel"));
        }
        adj[e.i].push(e.j);
        adj[e.j].push(e.i);
    }
    for c in &redfield.ccr {
        if c.i >= n || c.j >= n || c.i == c.j || !c.eta_per_s.is_finite() {
            return Err(Kind::Usage.error("invalid CcrCoupling in RedfieldModel"));
        }
        adj[c.i].push(c.j);
        adj[c.j].push(c.i);
    }
    for ex in &redfield.exchange {
        if ex.a >= n
            || ex.b >= n
            || ex.a == ex.b
            || !ex.k_ab_per_s.is_finite()
            || ex.k_ab_per_s < 0.0
            || !ex.k_ba_per_s.is_finite()
            || ex.k_ba_per_s < 0.0
        {
            return Err(Kind::Usage.error("invalid ExchangeLink in RedfieldModel"));
        }
        adj[ex.a].push(ex.b);
        adj[ex.b].push(ex.a);
    }
    Ok(adj)
}

/// `R1` and `R2` of every spin: from the Redfield model, else from the spin system.
fn auto_relaxation(
    system: &SpinSystem,
    redfield: &RedfieldModel,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = system.shifts_ppm.len();
    let default_r1 = system.t1_s.map_or(0.0, f64::recip);
    let default_r2 = system.t2_s.map_or(0.0, f64::recip);
    let r1_vec: Vec<f64> =
        (0..n).map(|k| redfield.r1_per_s.get(k).copied().unwrap_or(default_r1)).collect();
    let r2_vec: Vec<f64> =
        (0..n).map(|k| redfield.r2_per_s.get(k).copied().unwrap_or(default_r2)).collect();
    if r1_vec.iter().chain(&r2_vec).any(|&v| !v.is_finite() || v < 0.0) {
        return Err(Kind::Usage.error("Redfield R1/R2 rates must be finite and >= 0"));
    }
    Ok((r1_vec, r2_vec))
}

/// Shifts, couplings, auto-relaxation and cross-correlated relaxation of every product operator.
fn coherent_and_ccr_terms(
    system: &SpinSystem,
    redfield: &RedfieldModel,
    states: &[u64],
    index: &HashMap<u64, usize>,
    omega_hz: &[f64],
    (r1_vec, r2_vec): (&[f64], &[f64]),
) -> Vec<(usize, usize, C64)> {
    let n = omega_hz.len();
    let mut triplets: Vec<(usize, usize, C64)> = Vec::with_capacity(states.len() * 6);
    for (col_idx, &st) in states.iter().enumerate() {
        if st == 0 {
            continue; // Identity E does not evolve under [H, .], only sources thermal recovery
        }
        // 1. Chemical shift diagonal: -i * 2 pi * sum_k f_k * q_k,
        //    The Hilbert-space route has `H0 = -sum_k f_k I_z^k`, so `I_+` turns as
        //    `exp(+2 pi i f t)` and `I_-` as `exp(-2 pi i f t)`.
        let mut diag_im = 0.0_f64;
        let mut diag_re = 0.0_f64;
        for k in 0..n {
            match get_op(st, k) {
                OP_P => {
                    diag_im -= TAU * omega_hz[k];
                    diag_re -= r2_vec[k];
                }
                OP_M => {
                    diag_im += TAU * omega_hz[k];
                    diag_re -= r2_vec[k];
                }
                OP_Z => {
                    diag_re -= r1_vec[k];
                }
                _ => {}
            }
        }
        if diag_re != 0.0 || diag_im != 0.0 {
            triplets.push((col_idx, col_idx, C64::new(diag_re, diag_im)));
        }

        // 2. Isotropic J-coupling: H_J = +2 pi J (I_z^i I_z^j + 0.5 (I_+^i I_-^j + I_-^i I_+^j)).
        //    (In `lib.rs` line 447: `H0` has `+0.25 J` for parallel spins => `+J I_z^i I_z^j`.)
        for &JCoupling { i, j, hz } in &system.couplings {
            if hz == 0.0 {
                continue;
            }
            if get_op(st, i) == OP_E && get_op(st, j) == OP_E {
                continue;
            }
            let minus_i_j = C64::new(0.0, -TAU * hz);
            add_two_spin_commutator(&mut triplets, index, col_idx, st, i, j, OP_Z, OP_Z, minus_i_j);
            let half_j = minus_i_j.scale(0.5);
            add_two_spin_commutator(&mut triplets, index, col_idx, st, i, j, OP_P, OP_M, half_j);
            add_two_spin_commutator(&mut triplets, index, col_idx, st, i, j, OP_M, OP_P, half_j);
        }

        // 3. CSA-dipolar cross-correlated relaxation (CCR):
        //    Couples `I_+-^i` <-> `2 I_+-^i I_z^j` with rate `-eta_ij` symmetrically:
        //    Since our basis uses unnormalized `I_+-^i I_z^j` (norm 1/2 of `I_+-^i`),
        //    in `2 I_z^j` units: `d(I_+-^i)/dt = -eta * (2 I_+-^i I_z^j)` => coeff `-2 * eta` on `I_+-^i I_z^j`,
        //    and `d(2 I_+-^i I_z^j)/dt = -eta * I_+-^i` => `d(I_+-^i I_z^j)/dt = -0.5 * eta * I_+-^i`.
        //    Eigenvalues of `[[ -R2, -2 eta ], [ -0.5 eta, -R2 ]]` are `-(R2 +- eta)`, the two lines of the doublet.
        for &CcrCoupling { i, j, eta_per_s } in &redfield.ccr {
            if eta_per_s == 0.0 {
                continue;
            }
            let op_i = get_op(st, i);
            let op_j = get_op(st, j);
            if (op_i == OP_P || op_i == OP_M) && op_j == OP_E {
                let partner = set_op(st, j, OP_Z);
                if let Some(&r_idx) = index.get(&partner) {
                    triplets.push((r_idx, col_idx, C64::new(-0.5 * eta_per_s, 0.0)));
                }
            } else if (op_i == OP_P || op_i == OP_M) && op_j == OP_Z {
                let partner = set_op(st, j, OP_E);
                if let Some(&r_idx) = index.get(&partner) {
                    triplets.push((r_idx, col_idx, C64::new(-2.0 * eta_per_s, 0.0)));
                }
            }
        }
    }
    triplets
}

/// Thermal recovery and cross-relaxation; returns the equilibrium `I_z` of every spin.
fn add_equilibrium_and_noe(
    triplets: &mut Vec<(usize, usize, C64)>,
    redfield: &RedfieldModel,
    index: &HashMap<u64, usize>,
    r1_vec: &[f64],
) -> Vec<f64> {
    let n = r1_vec.len();
    // Equilibrium populations (detailed balance under McConnell exchange: p_a k_ab = p_b k_ba,
    //    default 1.0 per spin) and thermal recovery from identity E (index 0) into single-spin `I_z^k`:
    //    `d(I_z^k)/dt = -R1_k (I_z^k - I_z^{k,eq}) - sum_j sigma_{kj} (I_z^j - I_z^{j,eq})`.
    let mut iz_eq = vec![1.0_f64; n];
    for &ExchangeLink { a, b, k_ab_per_s, k_ba_per_s } in &redfield.exchange {
        let sum_k = k_ab_per_s + k_ba_per_s;
        if sum_k > 0.0 {
            let tot = iz_eq[a] + iz_eq[b];
            iz_eq[a] = tot * (k_ba_per_s / sum_k);
            iz_eq[b] = tot * (k_ab_per_s / sum_k);
        }
    }
    let mut eq_drive = vec![0.0_f64; n];
    for k in 0..n {
        eq_drive[k] += r1_vec[k] * iz_eq[k];
    }
    for &NoeCoupling { i, j, sigma_per_s } in &redfield.noe {
        if sigma_per_s == 0.0 {
            continue;
        }
        let st_i = set_op(0, i, OP_Z);
        let st_j = set_op(0, j, OP_Z);
        if let (Some(&idx_i), Some(&idx_j)) = (index.get(&st_i), index.get(&st_j)) {
            triplets.push((idx_i, idx_j, C64::new(-sigma_per_s, 0.0)));
            triplets.push((idx_j, idx_i, C64::new(-sigma_per_s, 0.0)));
            eq_drive[i] += sigma_per_s * iz_eq[j];
            eq_drive[j] += sigma_per_s * iz_eq[i];
        }
    }
    for (k, &drv) in eq_drive.iter().enumerate() {
        if drv != 0.0
            && let Some(&idx_k) = index.get(&set_op(0, k, OP_Z))
        {
            triplets.push((idx_k, 0, C64::new(drv, 0.0)));
        }
    }
    iz_eq
}

/// McConnell first-order chemical exchange between spins `a <-> b` on single-spin operators.
fn add_exchange(
    triplets: &mut Vec<(usize, usize, C64)>,
    redfield: &RedfieldModel,
    index: &HashMap<u64, usize>,
) {
    for &ExchangeLink { a, b, k_ab_per_s, k_ba_per_s } in &redfield.exchange {
        for op in [OP_Z, OP_P, OP_M] {
            if let (Some(&ia), Some(&ib)) =
                (index.get(&set_op(0, a, op)), index.get(&set_op(0, b, op)))
            {
                if k_ab_per_s > 0.0 {
                    triplets.push((ia, ia, C64::new(-k_ab_per_s, 0.0)));
                    triplets.push((ib, ia, C64::new(k_ab_per_s, 0.0)));
                }
                if k_ba_per_s > 0.0 {
                    triplets.push((ib, ib, C64::new(-k_ba_per_s, 0.0)));
                    triplets.push((ia, ib, C64::new(k_ba_per_s, 0.0)));
                }
            }
        }
    }
}

/// Buffers that one thread reuses for every step.
struct Scratch {
    term: Vec<C64>,
    next: Vec<C64>,
}

impl Scratch {
    fn new(dim: usize) -> Self {
        Self { term: vec![C64::ZERO; dim], next: vec![C64::ZERO; dim] }
    }
}

/// An RF pulse cut into pieces of `dt_s`.
struct RfTrain {
    dt_s: f64,
    pieces: usize,
    /// Carrier, and the largest amplitude, in Hz.
    df_hz: f64,
    max_b1_hz: f64,
}

/// What the state goes through at any place in the voxel.
struct Propagator<'a> {
    steps: &'a [MrsStep],
    settings: MrsSettings,
    max_substep_s: f64,
    n: usize,
    states: &'a [u64],
    omega_hz: &'a [f64],
    hz_per_ppm: f64,
    liouvillian: SparseSuperOp,
    pulse_table: PulseTable,
    rho_init: Vec<C64>,
}

impl Propagator<'_> {
    fn wait(&self, rho: &mut [C64], duration_s: f64, scratch: &mut Scratch) {
        self.liouvillian.propagate_with_scratch(
            rho,
            duration_s,
            self.max_substep_s,
            &mut scratch.term,
            &mut scratch.next,
        );
    }

    /// Merged Strang splitting: half -> RF[0] -> full -> RF[1] -> ... -> half. `piece(k, sub_dt)`
    /// gives the angle in one substep of piece `k` and the phase without the carrier; no angle
    /// means no RF.
    fn play_rf(
        &self,
        rho: &mut [C64],
        scratch: &mut Scratch,
        train: &RfTrain,
        piece: impl Fn(usize, f64) -> Option<(f64, f64)>,
    ) {
        let &RfTrain { dt_s, pieces, df_hz, max_b1_hz } = train;
        let fastest = self
            .omega_hz
            .iter()
            .map(|f| f.abs().max((f - df_hz).abs()))
            .fold(max_b1_hz.max(df_hz.abs()), f64::max);
        let substeps = ((fastest * dt_s / crate::MAX_RF_TURN).ceil() as usize).max(1);
        let sub_dt = dt_s / substeps as f64;
        let total_subs = pieces * substeps;
        self.wait(rho, 0.5 * sub_dt, scratch);
        for k in 0..pieces {
            let rf = piece(k, sub_dt);
            for sub in 0..substeps {
                let idx = k * substeps + sub;
                if let Some((angle, base_phase)) = rf {
                    let t_mid = (idx as f64 + 0.5) * sub_dt;
                    let phase = base_phase + TAU * df_hz * t_mid;
                    self.pulse_table.apply(rho, &mut scratch.next, angle, phase);
                }
                if idx + 1 < total_subs {
                    self.wait(rho, sub_dt, scratch);
                }
            }
        }
        self.wait(rho, 0.5 * sub_dt, scratch);
    }

    /// Play a pulse given by its samples in Hz.
    fn play_samples(
        &self,
        rho: &mut [C64],
        scratch: &mut Scratch,
        (dt_s, b1_hz): (f64, &[[f64; 2]]),
        df_hz: f64,
    ) {
        let b1_scale = self.settings.b1_scale;
        let max_b1_hz = b1_hz.iter().map(|b| b[0].hypot(b[1]) * b1_scale).fold(0.0_f64, f64::max);
        let train = RfTrain { dt_s, pieces: b1_hz.len(), df_hz, max_b1_hz };
        self.play_rf(rho, scratch, &train, |k, sub_dt| {
            let [bx, by] = b1_hz[k];
            let b_amp = bx.hypot(by) * b1_scale;
            (b_amp > 0.0).then(|| (TAU * b_amp * sub_dt, by.atan2(bx)))
        });
    }

    /// The state after all steps at `place`.
    fn run_place(
        &self,
        place: [f64; 3],
        rho: &mut [C64],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        rho.copy_from_slice(&self.rho_init);
        for step in self.steps {
            self.run_step(step, place, rho, scratch)?;
        }
        Ok(())
    }

    fn run_step(
        &self,
        step: &MrsStep,
        place: [f64; 3],
        rho: &mut [C64],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let &Self { ref settings, n, states, hz_per_ppm, .. } = self;
        match step {
            MrsStep::Delay { duration_s } => {
                if !duration_s.is_finite() || *duration_s < 0.0 {
                    return Err(Kind::Usage.error("negative delay in simulate_liouville"));
                }
                self.wait(rho, *duration_s, scratch);
            }
            MrsStep::HardPulse { angle_deg, phase_deg } => {
                if !angle_deg.is_finite() || !phase_deg.is_finite() {
                    return Err(Kind::Usage.error("non-finite HardPulse angle/phase"));
                }
                self.pulse_table.apply(
                    rho,
                    &mut scratch.next,
                    (angle_deg * settings.b1_scale).to_radians(),
                    phase_deg.to_radians(),
                );
            }
            MrsStep::CoherenceFilter { order } => {
                for (i, &st) in states.iter().enumerate() {
                    if st != 0 && coherence_order(st, n) != *order {
                        rho[i] = C64::ZERO;
                    }
                }
            }
            MrsStep::PhaseShift { cycles } => {
                if !cycles.is_finite() {
                    return Err(Kind::Usage.error("non-finite PhaseShift in simulate_liouville"));
                }
                turn_liouville(rho, states, n, *cycles);
            }
            MrsStep::Gradient { cycles_per_m } => {
                if !cycles_per_m.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error("non-finite Gradient in simulate_liouville"));
                }
                turn_liouville(rho, states, n, dot3(*cycles_per_m, place));
            }
            MrsStep::ShapedPulse { dt_s, b1_hz, offset_ppm } => {
                if !dt_s.is_finite()
                    || *dt_s <= 0.0
                    || !offset_ppm.is_finite()
                    || !b1_hz.iter().all(|b| b[0].is_finite() && b[1].is_finite())
                {
                    return Err(
                        Kind::Usage.error("ShapedPulse requires finite dt_s > 0 and offset_ppm")
                    );
                }
                if b1_hz.is_empty() {
                    return Ok(());
                }
                let df_hz = offset_ppm * hz_per_ppm;
                self.play_samples(rho, scratch, (*dt_s, b1_hz), df_hz);
            }
            MrsStep::SlicePulse { dt_s, b1_hz, offset_ppm, gradient_hz_per_m } => {
                if !dt_s.is_finite()
                    || *dt_s <= 0.0
                    || !offset_ppm.is_finite()
                    || !gradient_hz_per_m.iter().all(|v| v.is_finite())
                    || !b1_hz.iter().all(|b| b[0].is_finite() && b[1].is_finite())
                {
                    return Err(Kind::Usage.error("invalid SlicePulse in simulate_liouville"));
                }
                if b1_hz.is_empty() {
                    return Ok(());
                }
                let here = dot3(*gradient_hz_per_m, place);
                let df_hz = offset_ppm * hz_per_ppm - here;
                self.play_samples(rho, scratch, (*dt_s, b1_hz), df_hz);
                turn_liouville(rho, states, n, here * dt_s * b1_hz.len() as f64);
            }
            MrsStep::GaussianPulse { duration_s, angle_deg, phase_deg, offset_ppm, samples } => {
                if !duration_s.is_finite()
                    || *duration_s <= 0.0
                    || !angle_deg.is_finite()
                    || !phase_deg.is_finite()
                    || !offset_ppm.is_finite()
                    || *samples < 4
                {
                    return Err(Kind::Usage.error("invalid GaussianPulse in simulate_liouville"));
                }
                let dt_s = duration_s / *samples as f64;
                let sigma = duration_s / 6.0;
                let envelope = |k: usize| {
                    let t = (k as f64 + 0.5) * dt_s - 0.5 * duration_s;
                    (-0.5 * (t / sigma).powi(2)).exp()
                };
                let mut area = 0.0;
                let mut w_max = 0.0_f64;
                for k in 0..*samples {
                    let w = envelope(k);
                    area += w * dt_s;
                    w_max = w_max.max(w);
                }
                let scale = (angle_deg * settings.b1_scale / 360.0) / area;
                let ph_base = phase_deg.to_radians();
                let df_hz = (offset_ppm - settings.center_ppm) * hz_per_ppm;
                let max_b1_hz = w_max * scale.abs();
                let train = RfTrain { dt_s, pieces: *samples, df_hz, max_b1_hz };
                self.play_rf(rho, scratch, &train, |k, sub_dt| {
                    let angle = TAU * envelope(k) * scale * sub_dt;
                    (angle.abs() > 0.0).then_some((angle, ph_base))
                });
            }
        }
        Ok(())
    }

    /// The state averaged over all places, computed in parallel.
    fn average(&self, places: &[[f64; 3]]) -> Result<Vec<C64>, Error> {
        let dim = self.rho_init.len();
        if let &[place] = places {
            let mut rho = vec![C64::ZERO; dim];
            self.run_place(place, &mut rho, &mut Scratch::new(dim))?;
            return Ok(rho);
        }
        let chunk = places.len().div_ceil(rayon::current_num_threads().max(1));
        let partials: Vec<Vec<C64>> = places
            .par_chunks(chunk)
            .map(|ps| -> Result<Vec<C64>, Error> {
                let mut sum = vec![C64::ZERO; dim];
                let mut r = vec![C64::ZERO; dim];
                let mut scratch = Scratch::new(dim);
                for &place in ps {
                    self.run_place(place, &mut r, &mut scratch)?;
                    for (dst, &src) in sum.iter_mut().zip(&r) {
                        *dst = dst.add(src);
                    }
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut avg = vec![C64::ZERO; dim];
        let inv = 1.0 / places.len() as f64;
        for p in partials {
            for (dst, src) in avg.iter_mut().zip(p) {
                *dst = dst.add(src.scale(inv));
            }
        }
        Ok(avg)
    }

    /// Read out `sum_k coeff(I_-^k)` at every dwell step.
    fn acquire(
        &self,
        mut rho: Vec<C64>,
        index: &HashMap<u64, usize>,
        dwell_s: f64,
        scale: f64,
    ) -> Vec<[f64; 2]> {
        let &Self { ref settings, n, .. } = self;
        let mut scratch = Scratch::new(rho.len());
        // Note: in `vlab-mrs`, `I_x = 0.5 (I_+ + I_-)` gives `Tr(F_+ I_x) / (D/4) = 2 * coeff(I_-)`.
        let detect_indices: Vec<usize> =
            (0..n).filter_map(|k| index.get(&set_op(0, k, OP_M)).copied()).collect();
        let lb_decay = (-PI * settings.line_broadening_hz * dwell_s).exp();
        let mut fid = Vec::with_capacity(settings.samples);
        let mut lb_cur = 1.0_f64;
        for s in 0..settings.samples {
            if s > 0 {
                self.wait(&mut rho, dwell_s, &mut scratch);
                lb_cur *= lb_decay;
            }
            let mut sig = C64::ZERO;
            for &idx in &detect_indices {
                sig = sig.add(rho[idx]);
            }
            // Match Hilbert-space `vlab-mrs` normalization: 90y on 1 spin gives `echo_signal = [1.0, 0.0]`
            // (`rho = I_x = 0.5(I_+ + I_-)`, `coeff(I_-) = 0.5`, multiplied by `2.0 * scale` => `1.0 * scale`).
            let scaled = sig.scale(2.0 * scale * lb_cur);
            fid.push([scaled.re, scaled.im]);
        }
        fid
    }
}

fn simulate_liouville_impl(
    system: &SpinSystem,
    steps: &[MrsStep],
    redfield: &RedfieldModel,
    config: LiouvilleConfig,
    settings: MrsSettings,
    voxel: Option<&Voxel>,
) -> Result<LiouvilleResult, Error> {
    check_input(system, &config, &settings)?;
    let n = system.shifts_ppm.len();
    let adj = spin_graph(system, redfield)?;
    let eff_order = config.max_spin_order.min(n);
    let (states, index) = build_ik_basis(n, eff_order, &adj, config.max_graph_dist)?;
    let dim = states.len();

    let hz_per_ppm = settings.field_t * GAMMA_HZ_PER_T * 1e-6;
    let omega_hz: Vec<f64> =
        system.shifts_ppm.iter().map(|&p| (p - settings.center_ppm) * hz_per_ppm).collect();
    let (r1, r2) = auto_relaxation(system, redfield)?;

    // Sparse free-evolution Liouvillian `L = L_coh + L_rel + L_ex`.
    let mut triplets =
        coherent_and_ccr_terms(system, redfield, &states, &index, &omega_hz, (&r1, &r2));
    let iz_eq = add_equilibrium_and_noe(&mut triplets, redfield, &index, &r1);
    add_exchange(&mut triplets, redfield, &index);

    let graded =
        steps.iter().any(|s| matches!(s, MrsStep::SlicePulse { .. } | MrsStep::Gradient { .. }));
    if graded && voxel.is_none() {
        return Err(Kind::Usage.error(
            "Liouville MRS steps with SlicePulse or Gradient require simulate_liouville_voxel",
        ));
    }
    let places = voxel.map_or(Ok(vec![[0.0; 3]]), Voxel::places)?;

    // Initial thermal equilibrium state: identity E = 1.0 + sum_k iz_eq[k] * I_z^k.
    let mut rho_init = vec![C64::ZERO; dim];
    rho_init[0] = C64::ONE;
    for (k, &eq_k) in iz_eq.iter().enumerate() {
        if let Some(&idx) = index.get(&set_op(0, k, OP_Z)) {
            rho_init[idx] = C64::new(eq_k, 0.0);
        }
    }

    let propagator = Propagator {
        steps,
        settings,
        max_substep_s: config.max_substep_s,
        n,
        states: &states,
        omega_hz: &omega_hz,
        hz_per_ppm,
        liouvillian: SparseSuperOp::from_triplets(dim, triplets),
        pulse_table: PulseTable::build(&states, &index, n),
        rho_init,
    };
    let rho = propagator.average(&places)?;
    let mz_per_spin: Vec<f64> =
        (0..n).map(|k| index.get(&set_op(0, k, OP_Z)).map_or(0.0, |&idx| rho[idx].re)).collect();
    let dwell_s = 1.0 / settings.bandwidth_hz;
    let fid = propagator.acquire(rho, &index, dwell_s, system.scale);

    let (spectrum, freq_hz) = compute_spectrum(&fid, settings.bandwidth_hz);
    let ppm: Vec<f64> = freq_hz.iter().map(|&f| settings.center_ppm + f / hz_per_ppm).collect();
    let echo_signal = fid.first().copied().unwrap_or([0.0, 0.0]);

    Ok(LiouvilleResult {
        dwell_s,
        fid,
        spectrum,
        freq_hz,
        ppm,
        echo_signal,
        basis_dim: dim,
        mz_per_spin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MrsSequence, simulate};

    #[test]
    fn liouville_matches_exact_hilbert_solver_for_coupled_spin_echo() {
        let sys = SpinSystem {
            name: "ax_pair".into(),
            shifts_ppm: vec![1.3, 4.1],
            couplings: vec![JCoupling { i: 0, j: 1, hz: 7.0 }],
            scale: 1.0,
            t2_s: Some(0.12),
            t1_s: None,
        };
        let settings = MrsSettings {
            field_t: 3.0,
            center_ppm: 2.7,
            samples: 128,
            bandwidth_hz: 1000.0,
            line_broadening_hz: 0.0,
            ..MrsSettings::default()
        };
        let te = 0.040;
        let steps = vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::Delay { duration_s: 0.5 * te },
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: 0.5 * te },
        ];
        let hilb = simulate(&sys, &MrsSequence::SpinEcho { te_s: te }, settings).unwrap();
        let liouv = simulate_liouville(
            &sys,
            &steps,
            &RedfieldModel::default(),
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: None, max_substep_s: 1e-3 },
            settings,
        )
        .unwrap();
        let mut max_err = 0.0_f64;
        for (a, b) in hilb.fid.iter().zip(&liouv.fid) {
            max_err = max_err.max((a[0] - b[0]).hypot(a[1] - b[1]));
        }
        assert!(max_err < 1e-6, "Liouville vs Hilbert max FID error = {max_err:.3e}");
    }

    #[test]
    fn liouville_solomon_noe_transfers_longitudinal_magnetization() {
        let sys = SpinSystem {
            name: "noe_pair".into(),
            shifts_ppm: vec![1.0, 2.0],
            couplings: vec![],
            scale: 1.0,
            t2_s: Some(0.2),
            t1_s: Some(1.0),
        };
        // Invert spin 0 alone via selective-like initial state? Use 180 pulse + wait with NOE:
        // Compare R1 recovery WITH positive NOE (sigma = +0.5/s -> faster recovery of inverted pair:
        // d(Mz-1)/dt = -(R1 + sigma)(Mz-1)) vs without NOE!
        let steps = vec![
            MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
            MrsStep::Delay { duration_s: 0.4 },
        ];
        let settings = MrsSettings { samples: 16, bandwidth_hz: 500.0, ..MrsSettings::default() };
        let no_noe = simulate_liouville(
            &sys,
            &steps,
            &RedfieldModel::default(),
            LiouvilleConfig::default(),
            settings,
        )
        .unwrap();
        let with_noe = simulate_liouville(
            &sys,
            &steps,
            &RedfieldModel {
                noe: vec![NoeCoupling { i: 0, j: 1, sigma_per_s: 0.5 }],
                ..RedfieldModel::default()
            },
            LiouvilleConfig::default(),
            settings,
        )
        .unwrap();
        // Exact analytical Solomon solution for symmetric inverted pair: Mz(t) = 1 - 2 exp(-(R1 + sigma) t)
        let exact_no = 1.0 - 2.0 * (-0.4_f64).exp();
        let exact_yes = 1.0 - 2.0 * (-1.5 * 0.4_f64).exp();
        assert!((no_noe.mz_per_spin[0] - exact_no).abs() < 1e-8);
        assert!((with_noe.mz_per_spin[0] - exact_yes).abs() < 1e-8);
    }

    #[test]
    fn liouville_ccr_produces_differential_doublet_linewidth() {
        let sys = SpinSystem {
            name: "ccr_doublet".into(),
            shifts_ppm: vec![2.0, 5.0],
            couplings: vec![JCoupling { i: 0, j: 1, hz: 40.0 }],
            scale: 1.0,
            t2_s: Some(0.1), // R2 = 10/s
            t1_s: Some(1.0),
        };
        let settings = MrsSettings {
            field_t: 3.0,
            center_ppm: 2.0,
            samples: 512,
            bandwidth_hz: 1000.0,
            ..MrsSettings::default()
        };
        let steps = vec![MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 }];
        let res = simulate_liouville(
            &sys,
            &steps,
            &RedfieldModel {
                r2_per_s: vec![10.0, 10.0],
                ccr: vec![CcrCoupling { i: 0, j: 1, eta_per_s: 6.0 }],
                ..RedfieldModel::default()
            },
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: None, max_substep_s: 1e-3 },
            settings,
        )
        .unwrap();
        // Spin 0 doublet lines sit at -20 Hz and +20 Hz; CCR makes one line narrow (R2 - eta = 4/s)
        // and the other broad (R2 + eta = 16/s), so their peak heights differ by ~4x!
        let peak_in = |f_lo: f64, f_hi: f64| -> f64 {
            res.freq_hz
                .iter()
                .zip(&res.spectrum)
                .filter(|&(&f, _)| f >= f_lo && f <= f_hi)
                .map(|(_, s)| s[0].hypot(s[1]))
                .fold(0.0_f64, f64::max)
        };
        let p_left = peak_in(-30.0, -10.0);
        let p_right = peak_in(10.0, 30.0);
        let ratio = p_left.max(p_right) / p_left.min(p_right).max(1e-12);
        assert!(
            ratio > 2.5,
            "CCR should create strong doublet peak asymmetry, got ratio={ratio:.2}"
        );
    }

    #[test]
    fn liouville_scales_to_twelve_coupled_spins() {
        let n = 12;
        let shifts_ppm: Vec<f64> = (0..n).map(|k| 1.0 + 0.25 * k as f64).collect();
        let couplings: Vec<JCoupling> =
            (0..n - 1).map(|k| JCoupling { i: k, j: k + 1, hz: 7.0 }).collect();
        let sys = SpinSystem {
            name: "chain12".into(),
            shifts_ppm,
            couplings,
            scale: 1.0,
            t2_s: Some(0.15),
            t1_s: Some(1.2),
        };
        let settings = MrsSettings {
            field_t: 7.0,
            center_ppm: 2.5,
            samples: 64,
            bandwidth_hz: 2000.0,
            ..MrsSettings::default()
        };
        let steps = vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::Delay { duration_s: 0.015 },
        ];
        let res = simulate_liouville(
            &sys,
            &steps,
            &RedfieldModel::default(),
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: Some(1), max_substep_s: 1e-3 },
            settings,
        )
        .expect("12-spin Liouville IK-basis simulation");
        // Full 12-spin Liouville space is 4^12 = 16,777,216; IK-2(1) is just 1 + 3*12 + 9*11 = 136!
        assert_eq!(res.basis_dim, 136);
        assert!(res.echo_signal[0].hypot(res.echo_signal[1]) > 1.0);
    }

    #[test]
    fn liouville_asymmetric_mcconnell_preserves_equilibrium_and_rejects_bad_shaped_pulse() {
        // Regression: asymmetric chemical exchange `k_ab = 10, k_ba = 30` has detailed-balance
        // equilibrium `p_a / p_b = 3` (total = 2 -> p_a = 1.5, p_b = 0.5). Free evolution from
        // equilibrium must keep both populations stationary (`L * rho_eq == 0`).
        let sys = SpinSystem {
            name: "ex_asym".into(),
            shifts_ppm: vec![2.0, 3.0],
            couplings: vec![],
            scale: 1.0,
            t2_s: Some(0.1),
            t1_s: Some(1.0),
        };
        let redfield = RedfieldModel {
            r1_per_s: vec![1.0, 1.0],
            r2_per_s: vec![10.0, 10.0],
            exchange: vec![ExchangeLink { a: 0, b: 1, k_ab_per_s: 10.0, k_ba_per_s: 30.0 }],
            ..RedfieldModel::default()
        };
        let settings = MrsSettings {
            field_t: 7.0,
            center_ppm: 2.5,
            samples: 16,
            bandwidth_hz: 1000.0,
            ..MrsSettings::default()
        };
        let res = simulate_liouville(
            &sys,
            &[MrsStep::Delay { duration_s: 0.5 }],
            &redfield,
            LiouvilleConfig::default(),
            settings,
        )
        .unwrap();
        assert!((res.mz_per_spin[0] - 1.5).abs() < 1e-10, "mz_a={}", res.mz_per_spin[0]);
        assert!((res.mz_per_spin[1] - 0.5).abs() < 1e-10, "mz_b={}", res.mz_per_spin[1]);

        // Adversarial ShapedPulse inputs must return Usage error, never NaN/panic.
        let bad = simulate_liouville(
            &sys,
            &[MrsStep::ShapedPulse { dt_s: -1e-5, b1_hz: vec![[100.0, 0.0]], offset_ppm: 0.0 }],
            &RedfieldModel::default(),
            LiouvilleConfig::default(),
            settings,
        );
        assert!(bad.is_err());
        let bad_nan = simulate_liouville(
            &sys,
            &[MrsStep::ShapedPulse { dt_s: 1e-5, b1_hz: vec![[f64::NAN, 0.0]], offset_ppm: 0.0 }],
            &RedfieldModel::default(),
            LiouvilleConfig::default(),
            settings,
        );
        assert!(bad_nan.is_err());
    }

    #[test]
    fn liouville_voxel_matches_hilbert_voxel_on_localized_coupled_spin_echo() {
        let sys = SpinSystem {
            name: "ax_loc".into(),
            shifts_ppm: vec![2.0, 3.2],
            couplings: vec![JCoupling { i: 0, j: 1, hz: 14.0 }],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        };
        let dt = 20e-6;
        let b1_90 = 0.25 / (4.0 * dt);
        let b1_180 = 0.5 / (4.0 * dt);
        let steps = vec![
            MrsStep::SlicePulse {
                dt_s: dt,
                b1_hz: vec![[0.0, -b1_90]; 4],
                offset_ppm: 2.6,
                gradient_hz_per_m: [0.0, 0.0, 20_000.0],
            },
            MrsStep::Gradient { cycles_per_m: [0.0, 0.0, -20_000.0 * 2.0 * dt] },
            MrsStep::Delay { duration_s: 0.015 },
            MrsStep::SlicePulse {
                dt_s: dt,
                b1_hz: vec![[b1_180, 0.0]; 4],
                offset_ppm: 2.6,
                gradient_hz_per_m: [0.0, 0.0, 15_000.0],
            },
            MrsStep::Delay { duration_s: 0.015 },
        ];
        let vox = Voxel { size_m: [0.01, 0.01, 0.01], points: [1, 1, 5], centre_m: [0.0; 3] };
        let settings = MrsSettings {
            field_t: 7.0,
            center_ppm: 2.6,
            samples: 64,
            bandwidth_hz: 2000.0,
            line_broadening_hz: 0.0,
            ..MrsSettings::default()
        };
        let hilb = crate::simulate_voxel(
            &sys,
            &crate::MrsSequence::Custom { steps: steps.clone() },
            settings,
            &vox,
        )
        .unwrap();
        let liouv = simulate_liouville_voxel(
            &sys,
            &steps,
            &RedfieldModel::default(),
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: None, max_substep_s: 1e-3 },
            settings,
            &vox,
        )
        .unwrap();
        let max_err = hilb
            .fid
            .iter()
            .zip(&liouv.fid)
            .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-4, "Liouville voxel vs Hilbert voxel max FID diff = {max_err:.3e}");

        // 10-spin coupled system with 3D SlicePulse + Redfield NOE
        let sys10 = SpinSystem {
            name: "chain10_loc".into(),
            shifts_ppm: (0..10).map(|k| 1.5 + 0.2 * k as f64).collect(),
            couplings: (0..9).map(|k| JCoupling { i: k, j: k + 1, hz: 7.5 }).collect(),
            scale: 1.0,
            t2_s: Some(0.12),
            t1_s: Some(1.2),
        };
        let res10 = simulate_liouville_voxel(
            &sys10,
            &steps,
            &RedfieldModel {
                noe: vec![NoeCoupling { i: 0, j: 1, sigma_per_s: 0.3 }],
                ..RedfieldModel::default()
            },
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: Some(1), max_substep_s: 1e-3 },
            settings,
            &vox,
        )
        .unwrap();
        assert!(res10.echo_signal[0].hypot(res10.echo_signal[1]) > 0.5);

        // Gaussian selective editing pulse matches Hilbert solver accurately
        let g_steps = vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::GaussianPulse {
                duration_s: 0.010,
                angle_deg: 180.0,
                phase_deg: 0.0,
                offset_ppm: 2.0,
                samples: 32,
            },
        ];
        let g_hilb =
            crate::simulate(&sys, &crate::MrsSequence::Custom { steps: g_steps.clone() }, settings)
                .unwrap();
        let g_liouv = simulate_liouville(
            &sys,
            &g_steps,
            &RedfieldModel::default(),
            LiouvilleConfig { max_spin_order: 2, max_graph_dist: None, max_substep_s: 1e-3 },
            settings,
        )
        .unwrap();
        let g_err = g_hilb
            .fid
            .iter()
            .zip(&g_liouv.fid)
            .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
            .fold(0.0_f64, f64::max);
        assert!(g_err < 1e-4, "GaussianPulse Liouville vs Hilbert diff = {g_err:.3e}");
    }
}
