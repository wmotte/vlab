//! Independent water pools can have identical trajectories when gradients span
//! only part of space. Keep the original pool order wherever amplitudes add.
use super::*;

pub(super) struct PoolGroups {
    pub(super) model: VoxelModel,
    /// Representative of every original water pool.
    pub(super) original: Vec<usize>,
    /// Original pairs of lanes in the vector exponential. Equal members share a slot.
    pub(super) pairs: Vec<[usize; 2]>,
}

impl PoolGroups {
    pub(super) fn new(active: [bool; 3], model: &VoxelModel) -> Option<Self> {
        let water = &model.water;
        if water.len() < 3
            || !model.bound.is_empty()
            || !model.water_exchange.is_empty()
            || !model.bound_exchange.is_empty()
            || water
                .iter()
                .any(|w| w.velocity != [0.0; 3] || w.freq_offset_hz != water[0].freq_offset_hz)
        {
            return None;
        }
        let same = |a: &WaterPool, b: &WaterPool| {
            a.restriction.is_none()
                && b.restriction.is_none()
                && a.fraction == b.fraction
                && a.t1 == b.t1
                && a.t2 == b.t2
                && a.t2star == b.t2star
                && a.inflow_rate == b.inflow_rate
                && (0..3).all(|i| {
                    !active[i]
                        || (0..3).all(|j| !active[j] || a.diffusion[i][j] == b.diffusion[i][j])
                })
        };
        let mut representatives: Vec<WaterPool> = Vec::new();
        let mut pairs: Vec<[usize; 2]> = Vec::new();
        let mut original = Vec::with_capacity(water.len());
        for chunk in water.chunks(2) {
            if let [a, b] = chunk {
                // Preserve the partners of each exponential. An extreme exponent in either
                // lane selects the library exponential for both members of the pair.
                let known = pairs.iter().find_map(|&[i, j]| {
                    if same(a, &representatives[i]) && same(b, &representatives[j]) {
                        Some([i, j])
                    } else if same(b, &representatives[i]) && same(a, &representatives[j]) {
                        Some([j, i])
                    } else {
                        None
                    }
                });
                let pair = known.unwrap_or_else(|| {
                    let i = representatives.len();
                    representatives.push(a.clone());
                    let j = if same(a, b) {
                        i
                    } else {
                        representatives.push(b.clone());
                        i + 1
                    };
                    pairs.push([i, j]);
                    [i, j]
                });
                original.extend(pair);
            } else if let [a] = chunk {
                let idx = representatives.iter().position(|r| same(a, r)).unwrap_or_else(|| {
                    let i = representatives.len();
                    representatives.push(a.clone());
                    pairs.push([i, i]);
                    i
                });
                original.push(idx);
            }
        }
        if representatives.len() < 2 || representatives.len() == water.len() {
            return None;
        }
        let model = VoxelModel { water: representatives, ..model.clone() };
        Some(Self { model, original, pairs })
    }

    pub(super) fn expand<T: Clone>(&self, values: &[T]) -> Vec<T> {
        self.original.iter().map(|&i| values[i].clone()).collect()
    }
}

/// One independent connected component of a `VoxelModel`, normalized so its water fractions sum
/// to 1 and its `m0` carries the original component's equilibrium share (`model.m0 * fraction_sum`).
pub(super) struct IndependentPart {
    pub(super) model: VoxelModel,
    pub(super) water_indices: Vec<usize>,
    pub(super) bound_indices: Vec<usize>,
    pub(super) fraction_sum: f64,
}

/// Decomposes a `VoxelModel` into independent sub-models whenever uncoupled pools have different
/// physics (e.g. an impermeable restricted `soma` alongside exchanging `neurite <-> extracellular`
/// pools in `sandix_gm`, or an impermeable `soma` alongside free sticks in `micro_gm`, or a bound
/// MT pool alongside non-exchanging CSF/blood in `glymphatic`).
///
/// All plain uncoupled, unrestricted water pools are kept together in one sub-model so they share
/// one EPG state table and `PoolGroups`. Returns `None` when a single monolithic pass is optimal.
pub(super) fn split_independent(model: &VoxelModel) -> Option<Vec<IndependentPart>> {
    let nw = model.water.len();
    let nb = model.bound.len();
    if nw <= 1 {
        return None;
    }
    let total_nodes = nw + nb;
    let mut adj = vec![Vec::new(); total_nodes];
    for ex in &model.water_exchange {
        if ex.rate > 0.0 {
            adj[ex.from].push(ex.to);
            adj[ex.to].push(ex.from);
        }
    }
    for ex in &model.bound_exchange {
        if ex.rate_bound_to_water > 0.0 {
            adj[ex.water].push(nw + ex.bound);
            adj[nw + ex.bound].push(ex.water);
        }
    }

    let mut visited = vec![false; total_nodes];
    let mut plain_water = Vec::new();
    let mut special: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    for start in 0..total_nodes {
        if visited[start] {
            continue;
        }
        let mut stack = vec![start];
        visited[start] = true;
        let mut w_idx = Vec::new();
        let mut b_idx = Vec::new();
        while let Some(u) = stack.pop() {
            if u < nw {
                w_idx.push(u);
            } else {
                b_idx.push(u - nw);
            }
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        // An orphan bound pool (no active exchange with any water pool) cannot stand alone
        // because `VoxelModel::validate` requires at least one water pool; keep monolithic.
        if w_idx.is_empty() {
            return None;
        }
        w_idx.sort_unstable();
        b_idx.sort_unstable();
        let is_plain =
            w_idx.len() == 1 && b_idx.is_empty() && model.water[w_idx[0]].restriction.is_none();
        if is_plain {
            plain_water.push(w_idx[0]);
        } else {
            special.push((w_idx, b_idx));
        }
    }

    // Split when a large exchanging component (> 6 pools, hitting dense `expm_large` + fine
    // exchange substeps) would otherwise be entangled with a disconnected restricted pool
    // (whose wall-memory key splits every pathway across the whole model), or when multiple
    // disconnected exchanging components exist (`(N1+N2)^3` vs `N1^3 + N2^3`).
    let exchanging_parts = special.iter().filter(|(w, b)| w.len() > 1 || !b.is_empty()).count();
    let large_exchanging = special.iter().any(|(w, b)| w.len() + b.len() > 6);
    let has_disconnected_wall = special
        .iter()
        .any(|(w, b)| w.len() == 1 && b.is_empty() && model.water[w[0]].restriction.is_some());
    if exchanging_parts < 2 && !(large_exchanging && has_disconnected_wall) {
        return None;
    }

    if !plain_water.is_empty() {
        plain_water.sort_unstable();
        special.push((plain_water, Vec::new()));
    }
    if special.len() <= 1 {
        return None;
    }

    let mut parts = Vec::with_capacity(special.len());
    for (water_indices, bound_indices) in special {
        let fraction_sum: f64 = water_indices.iter().map(|&i| model.water[i].fraction).sum();
        if !(fraction_sum.is_finite() && fraction_sum > 0.0) {
            return None;
        }
        let mut water_map = vec![usize::MAX; nw];
        let mut water = Vec::with_capacity(water_indices.len());
        for (local, &orig) in water_indices.iter().enumerate() {
            water_map[orig] = local;
            let mut wp = model.water[orig].clone();
            wp.fraction /= fraction_sum;
            water.push(wp);
        }
        let mut bound_map = vec![usize::MAX; nb];
        let mut bound = Vec::with_capacity(bound_indices.len());
        for (local, &orig) in bound_indices.iter().enumerate() {
            bound_map[orig] = local;
            let mut bp = model.bound[orig].clone();
            bp.pool_ratio /= fraction_sum;
            bound.push(bp);
        }
        let water_exchange: Vec<WaterExchange> = model
            .water_exchange
            .iter()
            .filter(|ex| ex.rate > 0.0 && water_map[ex.from] != usize::MAX)
            .map(|ex| WaterExchange {
                from: water_map[ex.from],
                to: water_map[ex.to],
                rate: ex.rate,
            })
            .collect();
        let bound_exchange: Vec<BoundExchange> = model
            .bound_exchange
            .iter()
            .filter(|ex| ex.rate_bound_to_water > 0.0 && bound_map[ex.bound] != usize::MAX)
            .map(|ex| BoundExchange {
                bound: bound_map[ex.bound],
                water: water_map[ex.water],
                rate_bound_to_water: ex.rate_bound_to_water,
            })
            .collect();
        let sub_model = VoxelModel {
            name: model.name.clone(),
            m0: model.m0 * fraction_sum,
            water,
            bound,
            water_exchange,
            bound_exchange,
        };
        parts.push(IndependentPart {
            model: sub_model,
            water_indices,
            bound_indices,
            fraction_sum,
        });
    }
    Some(parts)
}

/// Returns true when two normalized independent sub-models have identical physics on the active
/// gradient axes (up to their overall equilibrium scale `m0` / `fraction_sum`).
pub(super) fn parts_equivalent(
    a: &IndependentPart,
    b: &IndependentPart,
    active_axes: [bool; 3],
) -> bool {
    let (ma, mb) = (&a.model, &b.model);
    if ma.water.len() != mb.water.len()
        || ma.bound.len() != mb.bound.len()
        || ma.water_exchange.len() != mb.water_exchange.len()
        || ma.bound_exchange.len() != mb.bound_exchange.len()
    {
        return false;
    }
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-13 * (x.abs() + y.abs() + 1.0);
    // Only the angle between axis and gradient counts, so two axes are alike if their outer products
    // are, on the axes that have a gradient.
    let same_axis = |x: Vec3, y: Vec3| {
        let (xx, yy) = (dot3(x, x), dot3(y, y));
        (0..3).all(|i| {
            (0..3).all(|j| {
                !(active_axes[i] && active_axes[j]) || close(x[i] * x[j] / xx, y[i] * y[j] / yy)
            })
        })
    };
    let same_restriction = |ra: &Option<Restriction>, rb: &Option<Restriction>| match (ra, rb) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.shape == y.shape
                && close(x.radius, y.radius)
                && close(x.diffusivity, y.diffusivity)
                && (x.shape == Shape::Sphere || same_axis(x.axis, y.axis))
        }
        _ => false,
    };
    let water_ok = ma.water.iter().zip(&mb.water).all(|(wa, wb)| {
        close(wa.fraction, wb.fraction)
            && close(wa.t1, wb.t1)
            && close(wa.t2, wb.t2)
            && close(wa.t2star, wb.t2star)
            && close(wa.freq_offset_hz, wb.freq_offset_hz)
            && close(wa.inflow_rate, wb.inflow_rate)
            && (0..3).all(|i| !active_axes[i] || close(wa.velocity[i], wb.velocity[i]))
            && (0..3).all(|i| {
                !active_axes[i]
                    || (0..3)
                        .all(|j| !active_axes[j] || close(wa.diffusion[i][j], wb.diffusion[i][j]))
            })
            && same_restriction(&wa.restriction, &wb.restriction)
    });
    if !water_ok {
        return false;
    }
    let same_fiber_axis = |a: Option<[f64; 3]>, b: Option<[f64; 3]>| match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_axis(x, y),
        _ => false,
    };
    let same_dipolar = |a: Option<vlab_primitives::mt::DipolarOrder>,
                        b: Option<vlab_primitives::mt::DipolarOrder>| match (
        a, b,
    ) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            close(x.t1d, y.t1d) && close(x.local_hz, y.local_hz) && close(x.fraction, y.fraction)
        }
        _ => false,
    };
    let bound_ok = ma.bound.iter().zip(&mb.bound).all(|(ba, bb)| {
        ba.lineshape == bb.lineshape
            && close(ba.pool_ratio, bb.pool_ratio)
            && close(ba.r1, bb.r1)
            && close(ba.t2, bb.t2)
            && close(ba.freq_offset_hz, bb.freq_offset_hz)
            && same_fiber_axis(ba.fiber_axis, bb.fiber_axis)
            && same_dipolar(ba.dipolar, bb.dipolar)
    });
    if !bound_ok {
        return false;
    }
    ma.water_exchange
        .iter()
        .zip(&mb.water_exchange)
        .all(|(ea, eb)| ea.from == eb.from && ea.to == eb.to && close(ea.rate, eb.rate))
        && ma.bound_exchange.iter().zip(&mb.bound_exchange).all(|(ea, eb)| {
            ea.bound == eb.bound
                && ea.water == eb.water
                && close(ea.rate_bound_to_water, eb.rate_bound_to_water)
        })
}
