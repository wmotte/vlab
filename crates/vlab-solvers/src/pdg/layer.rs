use super::derivative::Tape;
use super::{
    C, Dist, FastKeyBuildHasher, Key, PdgResult, PdgSettings, ROUNDING, StateMap, Step, b_value,
    canonical_key, sinc_cycles,
};
use std::{
    collections::{HashMap, HashSet},
    f64::consts::TAU,
};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::{
    cadd as c_add, cmul as c_mul, cnorm2 as c_abs_sq, cscale as c_scale,
};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::{self, TwoPool};

/// Largest share of the equilibrium magnetisation that pruned states may hold at a readout.
const MOST_PRUNED: f64 = 1e-2;

/// Bound on what the pruned states would still hold. It relaxes as they would have.
#[derive(Default)]
struct Pruned {
    current: f64,
    /// Largest value at a readout of this cycle.
    at_read: f64,
}

impl Pruned {
    fn pass(&mut self, decay: f64) {
        self.current *= decay;
    }
}

pub(super) struct LayerEnv<'a> {
    pub(super) steps: &'a [Step],
    pub(super) pulse_maps: &'a [mt::Map],
    pub(super) pools: &'a TwoPool,
    pub(super) n_readouts: usize,
    pub(super) voxel: Vec3,
    pub(super) r2_prime_per_s: f64,
    pub(super) diff_scale: f64,
    pub(super) set: &'a PdgSettings,
}

pub(super) fn run_pdg_layer(env: &LayerEnv<'_>, slice_cfg: Option<(usize, f64, f64)>) -> PdgResult {
    run::<0>(env, slice_cfg, &mut Tape::default()).expect("no reverse pass")
}

/// States below this squared magnitude are not carried on.
const EPS_SQ: f64 = 1e-30;

/// Steps in `k` and in dephasing time that count as different, and what a new state records.
#[derive(Clone, Copy)]
struct Grid {
    inv_dk: Vec3,
    inv_dtau: f64,
    diffusion: bool,
}

impl Grid {
    /// Add transverse magnetisation `val` at `(k, tau)`.
    #[allow(clippy::too_many_arguments)]
    fn insert<const N: usize>(
        self,
        map: &mut StateMap<N>,
        k: Vec3,
        tau: f64,
        val: C,
        id: u32,
        rot: C,
        tape: &mut Tape,
    ) {
        if id == 0 && c_abs_sq(val) < EPS_SQ {
            return;
        }
        let (key, flipped, kc, tauc) = canonical_key(k, tau, self.inv_dk, self.inv_dtau);
        let entry =
            map.entry(key).or_insert_with(|| Dist { k: kc, tau: tauc, ..Default::default() });
        if N > 0 {
            tape.shift(id, &mut entry.ids[usize::from(flipped)], self.diffusion.then_some(rot));
        }
        if key == [0, 0, 0, 0] || !flipped {
            entry.fp = c_add(entry.fp, val);
        } else {
            entry.fm = c_add(entry.fm, val);
        }
    }
}

/// Stored magnetisation of a harmonic after an interval in which water diffuses, with the matrix
/// that did it. `times` are the parts of the pulses on both sides and the interval between them.
fn stored_with_diffusion<const N: usize>(
    pools: &TwoPool,
    diff_scale: f64,
    dist: &Dist<N>,
    [[a_ww, _], _]: [[f64; 2]; 2],
    [before, dt, after]: [f64; 3],
) -> ([[f64; 2]; 2], C, C) {
    let k2 = dist.k[0] * dist.k[0] + dist.k[1] * dist.k[1] + dist.k[2] * dist.k[2];
    if !pools.has_bound() {
        let diff_z = (-diff_scale * k2 * (before + dt + after)).exp();
        let z_map = [[diff_z * a_ww, 0.], [0.; 2]];
        return (z_map, [diff_z * a_ww * dist.zw[0], diff_z * a_ww * dist.zw[1]], [0.0, 0.0]);
    }
    // Only water diffuses; bound macromolecular protons are immobile.
    // Evaluate exp((A_MT - diag(D*(2*pi*k)^2, 0)) * dt) exactly.
    // The parts of the pulses on both sides only add diffusion.
    let loss = diff_scale * k2;
    let sides = before + after;
    let e = if dt > 0.0 {
        let r1_water = pools.r1_water + loss * (1.0 + sides / dt);
        TwoPool { r1_water, ..*pools }.longitudinal_matrix(dt)
    } else {
        [[(-loss * sides).exp(), 0.0], [0.0, 1.0]]
    };
    let row = |r: [f64; 2]| {
        [r[0] * dist.zw[0] + r[1] * dist.zb[0], r[0] * dist.zw[1] + r[1] * dist.zb[1]]
    };
    (e, row(e[0]), row(e[1]))
}

/// The states of one layer and what is decided once for all cycles.
struct Layer<'a, const N: usize> {
    env: &'a LayerEnv<'a>,
    slice_cfg: Option<(usize, f64, f64)>,
    eff_voxel: Vec3,
    joint: bool,
    grid: Grid,
    /// No component relaxes more slowly than this.
    slowest: f64,
    fixed_point: bool,
    states: StateMap<N>,
    next: StateMap<N>,
    ranked: Vec<(Key, f64)>,
    peak_states: usize,
    pruned: Pruned,
    previous_edges: HashSet<(usize, Key)>,
    edges: HashSet<(usize, Key)>,
}

impl<const N: usize> Layer<'_, N> {
    fn pulse(&mut self, tape: &mut Tape<'_>, map_idx: usize, part: usize) {
        let pulse_maps = self.env.pulse_maps;
        let map = &pulse_maps[map_idx];
        let idx4 = [0usize, 1, 2, 5];
        let m4: [[f64; 4]; 4] = idx4.map(|ri| {
            let r = &map[ri];
            [r[0], r[1], r[2], r[5]]
        });
        let c4: [f64; 4] = idx4.map(|ri| map[ri][6]);
        if N > 0 {
            tape.begin_pulse(map_idx, part);
        }
        for (&key, dist) in self.states.iter_mut() {
            if key == [0, 0, 0, 0] {
                let v = [dist.fp[0], dist.fp[1], dist.zw[0], dist.zb[0]];
                if N > 0 {
                    tape.pulse(dist, true, [v, [0.; 4]]);
                }
                let mut out = c4;
                for r in 0..4 {
                    out[r] += m4[r][0] * v[0] + m4[r][1] * v[1] + m4[r][2] * v[2] + m4[r][3] * v[3];
                }
                dist.fp = [out[0], out[1]];
                dist.fm = [0.0, 0.0];
                dist.zw = [out[2], 0.0];
                dist.zb = [out[3], 0.0];
            } else {
                let mx0 = 0.5 * (dist.fp[0] + dist.fm[0]);
                let mx1 = 0.5 * (dist.fp[1] - dist.fm[1]);
                let my0 = 0.5 * (dist.fp[1] + dist.fm[1]);
                let my1 = -0.5 * (dist.fp[0] - dist.fm[0]);
                let v0 = [mx0, my0, dist.zw[0], dist.zb[0]];
                let v1 = [mx1, my1, dist.zw[1], dist.zb[1]];
                if N > 0 {
                    tape.pulse(dist, false, [v0, v1]);
                }
                let mut o0 = [0.0_f64; 4];
                let mut o1 = [0.0_f64; 4];
                for r in 0..4 {
                    let row = m4[r];
                    o0[r] = row[0] * v0[0] + row[1] * v0[1] + row[2] * v0[2] + row[3] * v0[3];
                    o1[r] = row[0] * v1[0] + row[1] * v1[1] + row[2] * v1[2] + row[3] * v1[3];
                }
                dist.fp = [o0[0] - o1[1], o1[0] + o0[1]];
                dist.fm = [o0[0] + o1[1], o0[1] - o1[0]];
                dist.zw = [o0[2], o1[2]];
                dist.zb = [o0[3], o1[3]];
            }
        }
    }

    fn free(&mut self, tape: &mut Tape<'_>, step_index: usize, step: &Step) -> Result<(), Error> {
        let &LayerEnv { pools, r2_prime_per_s, diff_scale, set, .. } = self.env;
        let (slice_cfg, grid) = (self.slice_cfg, self.grid);
        let &Step::Free {
            interval: _,
            ramp: _,
            before,
            after,
            dt,
            moment: m0,
            rot_p_e2,
            cw,
            cb,
            a_ww,
            a_wb,
            a_bw,
            a_bb,
            diff_i1,
            diff_i2,
        } = step
        else {
            unreachable!("only for free precession")
        };
        self.pruned.pass((-self.slowest * dt).exp());
        // Without T2' (Lorentzian or Gaussian) dephasing time would only split equal states.
        let has_dephasing = r2_prime_per_s > 0.0 || set.r2_prime_gauss_per_s > 0.0;
        let dephasing = if has_dephasing { dt } else { 0.0 };
        self.next.clear();
        let rot_eff = match slice_cfg {
            Some((ax, z_s, _)) if m0[ax] != 0.0 && z_s != 0.0 => {
                let (s, c) = (-TAU * m0[ax] * z_s).sin_cos();
                c_mul(rot_p_e2, [c, s])
            }
            _ => rot_p_e2,
        };
        if N > 0 {
            tape.begin_free(step_index, rot_eff, [[a_ww, a_wb], [a_bw, a_bb]]);
        }
        for (key, dist) in self.states.drain() {
            let is_zero = key == [0, 0, 0, 0];
            let decay = [[a_ww, a_wb], [a_bw, a_bb]];
            let (z_map, nzw, nzb) = if is_zero {
                (
                    decay,
                    [cw + a_ww * dist.zw[0] + a_wb * dist.zb[0], 0.0],
                    [cb + a_bw * dist.zw[0] + a_bb * dist.zb[0], 0.0],
                )
            } else if diff_scale > 0.0 {
                let times = [before.dt, dt, after.dt];
                stored_with_diffusion(pools, diff_scale, &dist, decay, times)
            } else {
                (
                    decay,
                    [a_ww * dist.zw[0] + a_wb * dist.zb[0], a_ww * dist.zw[1] + a_wb * dist.zb[1]],
                    [a_bw * dist.zw[0] + a_bb * dist.zb[0], a_bw * dist.zw[1] + a_bb * dist.zb[1]],
                )
            };
            if is_zero
                || (N > 0 && dist.ids[2] != 0)
                || c_abs_sq(nzw) >= EPS_SQ
                || c_abs_sq(nzb) >= EPS_SQ
            {
                let entry = self.next.entry(key).or_insert_with(|| Dist {
                    k: dist.k,
                    tau: dist.tau,
                    ..Default::default()
                });
                if N > 0 {
                    if self.joint && dist.ids[2] != 0 {
                        tape.path(dist.k, dist.zw, Some(dist.zb), is_zero, diff_scale > 0.);
                    }
                    tape.store(dist.ids[2], &mut entry.ids[2], (diff_scale > 0.).then_some(z_map));
                }
                entry.zw = c_add(entry.zw, nzw);
                entry.zb = c_add(entry.zb, nzb);
            }

            let mut advance = |sign: f64, val: C| {
                let id = if N > 0 { dist.ids[usize::from(sign < 0.)] } else { 0 };
                if id == 0 && c_abs_sq(val) < EPS_SQ {
                    return;
                }
                let start = dist.k.map(|k| sign * k);
                let k0 = [0, 1, 2].map(|a| start[a] + before.k[a]);
                let k1 = [0, 1, 2].map(|a| k0[a] + m0[a]);
                let damp = if diff_scale > 0.0 {
                    let b = b_value(start, before.dt, before.i1, before.i2)
                        + b_value(k0, dt, diff_i1, diff_i2)
                        + b_value(k1, after.dt, after.i1, after.i2);
                    (-diff_scale * b).exp()
                } else {
                    1.0
                };
                if self.joint {
                    tape.path(start, val, None, false, diff_scale > 0.);
                }
                grid.insert(
                    &mut self.next,
                    [0, 1, 2].map(|a| k1[a] + after.k[a]),
                    sign * dist.tau + before.tau + dephasing + after.tau,
                    c_scale(c_mul(val, rot_eff), damp),
                    id,
                    c_scale(rot_eff, damp),
                    tape,
                );
            };
            advance(1.0, dist.fp);
            if !is_zero {
                advance(-1.0, dist.fm);
            }
        }

        self.prune(step_index);
        self.cap()?;
        self.peak_states = self.peak_states.max(self.next.len());
        std::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }

    /// Drop the states of `next` below the tolerance.
    fn prune(&mut self, step_index: usize) {
        let set = self.env.set;
        let Self { next, pruned, previous_edges, edges, fixed_point, .. } = self;
        if (N == 0 || set.prune_vjp) && set.prune_tol > 0.0 {
            let prune_sq = set.prune_tol * set.prune_tol;
            next.retain(|&key, dist| {
                if key == [0, 0, 0, 0] {
                    return true;
                }
                let nrm_sq = dist.norm_sq();
                // If an edge is just on the cutoff, dropping it can put
                // it back above the cutoff on the next cycle. Retain
                // such edges down to half the threshold at equilibrium.
                if *fixed_point
                    && nrm_sq >= 0.25 * prune_sq
                    && nrm_sq <= 4. * prune_sq
                    && (nrm_sq >= prune_sq || previous_edges.contains(&(step_index, key)))
                {
                    edges.insert((step_index, key));
                    return true;
                }
                if nrm_sq < prune_sq {
                    pruned.current += nrm_sq.sqrt();
                    false
                } else {
                    true
                }
            });
        }
    }

    /// Drop the weakest states of `next` beyond `max_states`.
    fn cap(&mut self) -> Result<(), Error> {
        let set = self.env.set;
        let Self { next, pruned, ranked, .. } = self;
        if next.len() > set.max_states {
            if N > 0 {
                return Err(Kind::Refused.error("PDG reverse pass requires more than max_states"));
            }
            ranked.clear();
            ranked.extend(
                next.iter().filter(|&(&k, _)| k != [0, 0, 0, 0]).map(|(&k, d)| (k, d.norm_sq())),
            );
            let drop_n = next.len() - set.max_states;
            if drop_n < ranked.len() {
                ranked.select_nth_unstable_by(drop_n, |a, b| a.1.total_cmp(&b.1));
            }
            for &(k, nrm_sq) in ranked.iter().take(drop_n) {
                next.remove(&k);
                pruned.current += nrm_sq.sqrt();
            }
        }
        Ok(())
    }

    /// Transverse and stored magnetisation at a readout.
    fn read(
        &mut self,
        tape: &mut Tape<'_>,
        (k_demod, rx_rot): (Vec3, C),
        readout: usize,
        last_cycle: bool,
    ) -> (C, f64) {
        let &LayerEnv { r2_prime_per_s, set, .. } = self.env;
        let slice_cfg = self.slice_cfg;
        self.pruned.at_read = self.pruned.at_read.max(self.pruned.current);
        let mut sum = [0.0_f64; 2];
        let mut stored = 0.0_f64;
        let seed = if N > 0 && last_cycle {
            let mut rx = rx_rot;
            if let Some((axis, z, _)) = slice_cfg {
                let (sin, cos) = (TAU * k_demod[axis] * z).sin_cos();
                rx = c_mul(rx, [cos, sin]);
            }
            if tape.deferred.is_some() {
                [rx[0], -rx[1]]
            } else {
                c_mul(tape.weights[readout], [rx[0], -rx[1]])
            }
        } else {
            [0.; 2]
        };
        let has_dephasing = r2_prime_per_s > 0.0 || set.r2_prime_gauss_per_s > 0.0;
        for (&key, dist) in &self.states {
            // The Voigt envelope is even. Its log derivative is odd,
            // with the symmetric derivative at the Lorentzian cusp.
            let (decay_prime, slope) = if has_dephasing && dist.tau != 0. {
                let sigma = set.r2_prime_gauss_per_s;
                let gt = sigma * dist.tau;
                (
                    (-r2_prime_per_s * dist.tau.abs() - 0.5 * gt * gt).exp(),
                    -r2_prime_per_s * dist.tau.signum() - sigma * gt,
                )
            } else {
                (1., 0.)
            };
            if decay_prime < 1e-15 {
                continue;
            }
            // A harmonic of Mz and its mirror image add up to twice the real part.
            if key == [0, 0, 0, 0] {
                stored += dist.zw[0];
            } else if dist.zw[0] != 0.0 {
                let w = (0..3).map(|a| sinc_cycles(dist.k[a] * self.eff_voxel[a]));
                stored += 2.0 * dist.zw[0] * decay_prime * w.product::<f64>();
            }
            if (N > 0 && dist.ids[0] != 0) || c_abs_sq(dist.fp) >= 1e-30 {
                let w = decay_prime
                    * sinc_cycles((dist.k[0] - k_demod[0]) * self.eff_voxel[0])
                    * sinc_cycles((dist.k[1] - k_demod[1]) * self.eff_voxel[1])
                    * sinc_cycles((dist.k[2] - k_demod[2]) * self.eff_voxel[2]);
                if N > 0 {
                    let u = [0, 1, 2].map(|i| (dist.k[i] - k_demod[i]) * self.eff_voxel[i]);
                    tape.read(dist.ids[0], seed, w, u, self.eff_voxel, [decay_prime, slope]);
                }
                sum = c_add(sum, c_scale(dist.fp, w));
            }
            if key != [0, 0, 0, 0] && ((N > 0 && dist.ids[1] != 0) || c_abs_sq(dist.fm) >= 1e-30) {
                let w = decay_prime
                    * sinc_cycles((-dist.k[0] - k_demod[0]) * self.eff_voxel[0])
                    * sinc_cycles((-dist.k[1] - k_demod[1]) * self.eff_voxel[1])
                    * sinc_cycles((-dist.k[2] - k_demod[2]) * self.eff_voxel[2]);
                if N > 0 {
                    let u = [0, 1, 2].map(|i| (-dist.k[i] - k_demod[i]) * self.eff_voxel[i]);
                    tape.read(dist.ids[1], seed, w, u, self.eff_voxel, [decay_prime, -slope]);
                }
                sum = c_add(sum, c_scale(dist.fm, w));
            }
        }
        if let Some((ax, z_s, _)) = slice_cfg
            && k_demod[ax] != 0.0
            && z_s != 0.0
        {
            let (s, c) = (TAU * k_demod[ax] * z_s).sin_cos();
            sum = c_mul(sum, [c, s]);
        }
        let [c, s] = rx_rot;
        let demod = [sum[0] * c - sum[1] * s, sum[0] * s + sum[1] * c];
        if N > 0 && last_cycle {
            tape.end_readout();
        }
        (demod, stored)
    }
}

// N = 0 leaves no tape indices in a forward-only state. With gradients each
// distribution holds the indices of F+, F- and the pair (Zw, Zb).
pub(super) fn run<const N: usize>(
    env: &LayerEnv<'_>,
    slice_cfg: Option<(usize, f64, f64)>,
    tape: &mut Tape<'_>,
) -> Result<PdgResult, Error> {
    let LayerEnv { steps, pools, n_readouts, voxel, diff_scale, set, .. } = *env;
    let eff_voxel = match slice_cfg {
        Some((ax, _, dz)) => {
            let mut v = voxel;
            v[ax] = dz;
            v
        }
        None => voxel,
    };
    // Quantize against the full voxel size (not sub-slab thickness dz) at fine resolution so
    // non-zero gradients never collapse onto k = 0 when refining slices.
    let joint = N > 0 && !tape.free.is_empty();
    let inv_dk = voxel.map(|l| if joint { 1e10 * l } else { 1e4 * l });
    let inv_dtau = if joint { 1e11 } else { 1e6 };

    let mut states: StateMap<N> = HashMap::with_capacity_and_hasher(64, FastKeyBuildHasher);
    states.insert(
        [0, 0, 0, 0],
        Dist {
            ids: [0; N],
            k: [0.0; 3],
            tau: 0.0,
            fp: [0.0, 0.0],
            fm: [0.0, 0.0],
            zw: [1.0, 0.0],
            zb: [1.0, 0.0],
        },
    );

    let max_iters = set.cycles.unwrap_or(set.max_cycles);
    let slowest = [pools.r1_water, 1.0 / pools.t2_water]
        .into_iter()
        .chain(pools.has_bound().then_some(pools.r1_bound))
        .fold(f64::INFINITY, f64::min);
    let mut prev_trans: Vec<C> = Vec::new();
    let mut trans = Vec::with_capacity(n_readouts);
    let mut long = Vec::with_capacity(n_readouts);
    let mut cycle_history: Option<Vec<Vec<[f64; 2]>>> =
        set.record_all_cycles.then(|| Vec::with_capacity(max_iters.min(4096)));
    let mut cycles_run = 0usize;
    let mut converged = false;
    let mut last_diff = f64::INFINITY;
    let mut last_ratio = 1.0_f64;

    let fixed_point = N > 0 && set.cycles.is_none() && set.prune_vjp && set.prune_tol > 0.;
    let mut layer = Layer::<N> {
        env,
        slice_cfg,
        eff_voxel,
        joint,
        grid: Grid { inv_dk, inv_dtau, diffusion: diff_scale > 0. },
        slowest,
        fixed_point,
        states,
        next: HashMap::with_capacity_and_hasher(64, FastKeyBuildHasher),
        ranked: Vec::new(),
        peak_states: 1,
        pruned: Pruned::default(),
        previous_edges: HashSet::new(),
        edges: HashSet::new(),
    };
    for cycle_i in 0..max_iters {
        std::mem::swap(&mut layer.previous_edges, &mut layer.edges);
        layer.edges.clear();
        if fixed_point {
            tape.checkpoint(&mut layer.states);
        }
        cycles_run = cycle_i + 1;
        trans.clear();
        long.clear();
        layer.pruned.at_read = 0.0;

        let mut part = 0;
        if N > 0 {
            tape.begin_cycle();
        }
        for (step_index, step) in steps.iter().enumerate() {
            if N > 0 && !tape.fits(layer.states.len()) {
                return Err(Kind::Refused.error("PDG reverse pass exceeds memory budget"));
            }
            match *step {
                Step::Pulse { map_idx } => {
                    layer.pulse(tape, map_idx, part);
                    part += 1;
                }
                Step::Free { .. } => layer.free(tape, step_index, step)?,
                Step::Read { k_demod, rx_rot } => {
                    let last = set.cycles.is_none() || cycle_i + 1 == max_iters;
                    let (t, z) = layer.read(tape, (k_demod, rx_rot), trans.len(), last);
                    trans.push(t);
                    long.push(z);
                }
            }
        }

        let all_finite = trans.iter().all(|t| t[0].is_finite() && t[1].is_finite())
            && long.iter().all(|z| z.is_finite());
        if !all_finite {
            converged = false;
            break;
        }
        if let Some(hist) = &mut cycle_history {
            hist.push(trans.clone());
        }
        if set.cycles.is_none() && cycle_i > 0 {
            let max_diff = trans
                .iter()
                .zip(&prev_trans)
                .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                .fold(0.0_f64, f64::max);
            // A change that shrinks by `ratio` each cycle leaves `ratio / (1 - ratio)` times
            // itself to go. The larger of two ratios covers a change that oscillates.
            let ratio = max_diff / last_diff;
            let worst = ratio.max(last_ratio);
            let settled = worst < 1.0 && max_diff * worst <= set.steady_tol * (1.0 - worst);
            if max_diff.is_finite()
                && (max_diff <= ROUNDING.min(set.steady_tol) || settled)
                && (N == 0
                    || if fixed_point {
                        tape.stationary(&layer.states, env, slice_cfg)?
                    } else {
                        tape.settled(env, slice_cfg, cycles_run)
                    })
            {
                converged = true;
                break;
            }
            // More cycles do not bring back what the cap on the states takes from every one.
            if layer.pruned.at_read > MOST_PRUNED && max_diff <= layer.pruned.at_read {
                break;
            }
            last_diff = max_diff;
            last_ratio = ratio;
        }
        prev_trans.clone_from(&trans);
    }

    let all_finite = trans.iter().all(|t| t[0].is_finite() && t[1].is_finite())
        && long.iter().all(|z| z.is_finite());
    if set.cycles.is_some() {
        converged = all_finite;
    } else {
        converged &= all_finite;
    }
    if N > 0 && converged && set.cycles.is_some() && tape.deferred.is_none() {
        tape.reverse(env, slice_cfg);
    }
    let within_tolerance = converged && layer.pruned.at_read <= MOST_PRUNED;
    Ok(PdgResult {
        transverse: trans,
        longitudinal: long,
        cycle_transverse: cycle_history,
        cycles_run,
        converged,
        peak_states: layer.peak_states,
        final_states: layer.states.len(),
        pruned_bound: layer.pruned.at_read,
        slice_samples: 1,
        slice_error: 0.0,
        slices_resolved: true,
        line_error: 0.0,
        within_tolerance,
        warnings: Vec::new(),
    })
}
