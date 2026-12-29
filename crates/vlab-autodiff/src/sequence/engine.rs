//! Cached two-phase forward & reverse-mode adjoint engine for `DiffSequence`.
//!
//! Uses a typed `PreparedEvent` enum (eliminating parallel `Vec<Option<...>>` unwraps) and
//! compact context structs (`BackwardOptions`, `CycleBackpropCtx`) so zero `too_many_arguments`
//! suppressions are needed.

use super::{
    DiffEvent, DiffSequence, RfEventDiff, SequenceEval, SequenceGrad, SimConfig, Spin,
    affine::{Affine6, solve_steady, solve_steady_adjoint},
    build_spins_with_freqs,
};
use crate::{
    absorption::{Absorption, Spectrum},
    bloch::{
        Lineshape, PulseScratch, PulseVjpConfig, REST6, RelaxOp, SinCos, State6, pulse_forward,
        pulse_forward_and_vjp_with, z_turn_forward, z_turn_vjp,
    },
};
use rayon::prelude::*;
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::PulseqB0Hz;
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;

/// Offset in Hz (`bloch` sign) that one spin sees during an RF event, in the carrier frame.
#[inline]
fn rf_offset(r: &RfEventDiff, cfg: &SimConfig, spin: &Spin) -> f64 {
    let grad_off = -(r.grad_hz_per_m[0] * spin.pos_m[0]
        + r.grad_hz_per_m[1] * spin.pos_m[1]
        + r.grad_hz_per_m[2] * spin.pos_m[2]);
    PulseqB0Hz(cfg.b0_hz + spin.df_hz).to_bloch().hz() + grad_off + r.freq_hz
}

/// Precomputed data for an RF event shared across all spins.
struct PreparedRf {
    rotated: Rf,
    /// Turn that leaves the carrier frame after the pulse.
    exit: SinCos,
    /// Non-selective RF affine maps indexed by `spin.freq_idx`.
    shared_affine: Option<Vec<Affine6>>,
    /// For the absorption by a bound pool with a super-Lorentzian line.
    spectrum: Option<Spectrum>,
    /// That absorption per `spin.freq_idx`, for a non-selective pulse.
    shared_absorption: Vec<Absorption>,
}

impl PreparedRf {
    /// The map that spins with this frequency share, or else the spin's `own`.
    #[inline]
    fn map_for<'a>(&'a self, spin: &Spin, own: Option<&'a Affine6>) -> Option<&'a Affine6> {
        self.shared_affine.as_ref().map(|maps| &maps[spin.freq_idx]).or(own)
    }

    #[inline]
    fn affine(&self, r: &RfEventDiff, tissue: &Tissue, cfg: &SimConfig, spin: &Spin) -> Affine6 {
        if let Some(ref maps) = self.shared_affine {
            return maps[spin.freq_idx];
        }
        let eff_off = rf_offset(r, cfg, spin);
        let absorbed = self
            .spectrum
            .as_ref()
            .map(|s| s.at(eff_off - tissue.pools.bound_freq_offset_hz, false));
        Affine6::from_rf(r, &self.rotated, tissue, cfg, eff_off, absorbed.as_ref())
    }

    #[inline]
    fn apply_forward(
        &self,
        r: &RfEventDiff,
        tissue: &Tissue,
        cfg: &SimConfig,
        state: State6,
        spin: &Spin,
    ) -> State6 {
        if let Some(ref maps) = self.shared_affine {
            return maps[spin.freq_idx].apply(state, tissue.pools.has_bound());
        }
        let eff_offset = rf_offset(r, cfg, spin);
        let absorbed = self
            .spectrum
            .as_ref()
            .map(|s| s.at(eff_offset - tissue.pools.bound_freq_offset_hz, false));
        let mut s = pulse_forward(
            &tissue.pools,
            cfg.lineshape,
            state,
            &self.rotated,
            r.scale * cfg.b1_scale,
            |_| eff_offset,
            absorbed.as_ref(),
        );
        if r.freq_hz != 0.0 {
            let w = z_turn_forward([s[0], s[1], s[2]], self.exit);
            s[0] = w[0];
            s[1] = w[1];
            s[2] = w[2];
            if tissue.pools.has_bound() && cfg.lineshape == Lineshape::Lorentz {
                let b = z_turn_forward([s[3], s[4], s[5]], self.exit);
                s[3] = b[0];
                s[4] = b[1];
                s[5] = b[2];
            }
        }
        s
    }
}

/// Precomputed per-event data shared across all spins — typed to match `DiffEvent` so no
/// parallel `Vec<Option<...>>` indexing or `.unwrap()` is ever needed.
enum PreparedEvent {
    Rf(PreparedRf),
    Free(RelaxOp),
    Readout,
}

impl PreparedEvent {
    fn build_all(
        seq: &DiffSequence,
        tissue: &Tissue,
        cfg: &SimConfig,
        unique_df: &[f64],
        want_b1: &[bool],
    ) -> Vec<Self> {
        seq.events
            .iter()
            .enumerate()
            .map(|(k, ev)| match ev {
                DiffEvent::Rf(r) => {
                    let rotated = r.rotated_rf();
                    let wb = want_b1.get(k).copied().unwrap_or(false);
                    let spectrum = (cfg.lineshape == Lineshape::SuperLorentz
                        && tissue.pools.has_bound())
                    .then(|| Spectrum::new(&rotated, tissue.pools.t2_bound));
                    let shared_offset =
                        |df: f64| PulseqB0Hz(cfg.b0_hz + df).to_bloch().hz() + r.freq_hz;
                    let b_shift = tissue.pools.bound_freq_offset_hz;
                    let shared_absorption: Vec<Absorption> = match &spectrum {
                        Some(s) if !r.is_selective() => unique_df
                            .iter()
                            .map(|&df| s.at(shared_offset(df) - b_shift, wb))
                            .collect(),
                        _ => vec![],
                    };
                    let shared_affine = (!r.is_selective()).then(|| {
                        unique_df
                            .iter()
                            .enumerate()
                            .map(|(i, &df)| {
                                let absorbed = shared_absorption.get(i);
                                let offset = shared_offset(df);
                                Affine6::from_rf(r, &rotated, tissue, cfg, offset, absorbed)
                            })
                            .collect()
                    });
                    PreparedEvent::Rf(PreparedRf {
                        rotated,
                        exit: (2.0 * PI * r.freq_hz * r.duration()).sin_cos(),
                        shared_affine,
                        spectrum,
                        shared_absorption,
                    })
                }
                DiffEvent::Free(f) => {
                    PreparedEvent::Free(RelaxOp::new(&tissue.pools, f.duration_s))
                }
                DiffEvent::Readout(_) => PreparedEvent::Readout,
            })
            .collect()
    }
}

/// Sine and cosine of the turn about z that belongs to each event, for one spin: precession during
/// a free interval and demodulation at a readout. They are the same in every cycle. A gradient
/// raises the frequency towards positive `r`, as in `rf_offset`: opposite to the `bloch` sign.
fn fill_turns(seq: &DiffSequence, cfg: &SimConfig, spin: &Spin, turns: &mut Vec<SinCos>) {
    let base_offset = PulseqB0Hz(cfg.b0_hz + spin.df_hz).to_bloch().hz();
    let dot = |a: &[f64; 3]| a[0] * spin.pos_m[0] + a[1] * spin.pos_m[1] + a[2] * spin.pos_m[2];
    turns.clear();
    turns.extend(seq.events.iter().map(|event| {
        let angle = match event {
            DiffEvent::Rf(_) => return (0.0, 1.0),
            DiffEvent::Free(f) => {
                2.0 * PI * (dot(&f.moment_cycles_per_m) - base_offset * f.duration_s)
            }
            DiffEvent::Readout(ro) => -2.0 * PI * dot(&ro.demod_k) - ro.phase_rad,
        };
        angle.sin_cos()
    }));
}

/// Combine two z-rotations `(sin1, cos1)` and `(sin2, cos2)`.
#[inline(always)]
fn compose_turn((s1, c1): SinCos, (s2, c2): SinCos) -> SinCos {
    (s1 * c2 + c1 * s2, c1 * c2 - s1 * s2)
}

/// The state after the turn of a free interval and before its relaxation.
#[inline]
fn turn_free(relax: &RelaxOp, state: State6, turn: SinCos) -> State6 {
    let w = z_turn_forward([state[0], state[1], state[2]], turn);
    let mut turned = [w[0], w[1], w[2], state[3], state[4], state[5]];
    if relax.has_bound {
        let b_turn = compose_turn(turn, relax.bound_extra_turn);
        let b = z_turn_forward([state[3], state[4], state[5]], b_turn);
        turned[3] = b[0];
        turned[4] = b[1];
        turned[5] = b[2];
    }
    turned
}

/// The adjoint before the turn of a free interval, from the one after it.
#[inline]
fn turn_free_back(relax: &RelaxOp, adj: State6, (s, c): SinCos) -> State6 {
    let w = z_turn_forward([adj[0], adj[1], adj[2]], (-s, c));
    let mut out = [w[0], w[1], w[2], adj[3], adj[4], adj[5]];
    if relax.has_bound {
        let (sb, cb) = compose_turn((s, c), relax.bound_extra_turn);
        let b = z_turn_forward([adj[3], adj[4], adj[5]], (-sb, cb));
        out[3] = b[0];
        out[4] = b[1];
    }
    out
}

#[inline]
fn readout_forward(state: State6, turn: SinCos) -> (f64, f64) {
    let w = z_turn_forward([state[0], state[1], state[2]], turn);
    (w[0], w[1])
}

#[inline]
fn readout_vjp(
    state: State6,
    turn: SinCos,
    adj_sig: (f64, f64),
    adj_mz: f64,
    adj_bz: f64,
) -> (State6, f64) {
    let w_out = z_turn_forward([state[0], state[1], state[2]], turn);
    let (aw_in, adj_angle) = z_turn_vjp(w_out, turn, [adj_sig.0, adj_sig.1, adj_mz]);
    ([aw_in[0], aw_in[1], aw_in[2], 0.0, 0.0, adj_bz], -adj_angle)
}

struct SteadySpin {
    whole: Affine6,
    tables: SpinTables,
    pre_states: Vec<State6>,
}

/// What every spin needs to run through the events of one cycle.
#[derive(Clone, Copy)]
struct EventCtx<'a> {
    seq: &'a DiffSequence,
    prep: &'a [PreparedEvent],
    tissue: &'a Tissue,
    cfg: &'a SimConfig,
}

impl EventCtx<'_> {
    fn fill_tables(&self, spin: &Spin, n_cycles: usize, tables: &mut SpinTables) {
        fill_turns(self.seq, self.cfg, spin, &mut tables.turns);
        self.fill_maps(spin, n_cycles, &mut tables.maps);
    }

    /// Applying a pulse this many times costs as much as working out its map or, in the adjoint
    /// pass, the sensitivities of that map: one run through the pulse per column.
    fn columns(&self) -> usize {
        if self.tissue.pools.has_bound() { 7 } else { 4 }
    }

    /// The map of every pulse that differs from spin to spin, if the cycles repay working it out.
    fn fill_maps(&self, spin: &Spin, n_cycles: usize, maps: &mut Vec<Option<Box<Affine6>>>) {
        maps.clear();
        maps.extend(self.seq.events.iter().zip(self.prep).map(|(event, pe)| match (event, pe) {
            (DiffEvent::Rf(r), PreparedEvent::Rf(prf))
                if prf.shared_affine.is_none() && n_cycles > self.columns() =>
            {
                Some(Box::new(prf.affine(r, self.tissue, self.cfg, spin)))
            }
            _ => None,
        }));
    }

    /// One cycle from `state` to the returned state; `visit` sees the state before every event.
    #[inline]
    fn run_cycle(
        &self,
        spin: &Spin,
        SpinTables { turns, maps }: &SpinTables,
        mut state: State6,
        mut visit: impl FnMut(usize, State6),
    ) -> State6 {
        for (k, ((event, pe), &turn)) in
            self.seq.events.iter().zip(self.prep).zip(turns).enumerate()
        {
            visit(k, state);
            match (event, pe) {
                (DiffEvent::Rf(_), _) if let Some(map) = &maps[k] => {
                    state = map.apply(state, self.tissue.pools.has_bound());
                }
                (DiffEvent::Rf(r), PreparedEvent::Rf(prf)) => {
                    state = prf.apply_forward(r, self.tissue, self.cfg, state, spin);
                }
                (DiffEvent::Free(_), PreparedEvent::Free(relax)) => {
                    state = relax.apply(turn_free(relax, state, turn));
                }
                _ => {}
            }
        }
        state
    }
}

/// What stays the same for one spin over all cycles, per event.
#[derive(Default)]
struct SpinTables {
    turns: Vec<SinCos>,
    /// Only for a pulse that differs from spin to spin; the rest comes from `PreparedEvent`.
    maps: Vec<Option<Box<Affine6>>>,
}

/// Up to this many cycles a spin simply keeps the state before every event.
pub(crate) const KEEP_ALL_CYCLES: usize = 8;

/// Number of cycles between two stored states. The adjoint pass recomputes one such stretch at a
/// time, so a spin keeps about `sqrt(n)` states instead of one per event and cycle.
fn checkpoint_interval(n_cycles: usize) -> usize {
    n_cycles.isqrt().max(1)
}

/// Homogeneous per-spin forward cache (avoids enum padding and per-spin branching).
enum SpinCaches {
    Steady(Vec<SteadySpin>),
    /// Per spin the state before every event of every cycle, for few cycles.
    Short {
        pre_states: Vec<Vec<State6>>,
        n_cycles: usize,
    },
    /// Per spin the state at the start of cycle 0, `every`, `2 * every`, ...
    Long {
        starts: Vec<Vec<State6>>,
        n_cycles: usize,
        every: usize,
    },
}

/// Cached forward evaluation of one `(DiffSequence, Tissue, SimConfig)`, reusable by
/// `backward_from_cache` so multi-tissue / multi-field objectives never run forward twice!
pub struct ForwardCache {
    pub eval: SequenceEval,
    tissue: Tissue,
    cfg: SimConfig,
    spins: Vec<Spin>,
    prep: Vec<PreparedEvent>,
    spin_caches: SpinCaches,
    want_b1: Vec<bool>,
}

/// Options controlling what `backward_from_cache` computes.
#[derive(Clone, Copy, Debug, Default)]
pub struct BackwardOptions<'a> {
    /// Compute exact water `(R1, R2)` sensitivities (for Cramér-Rao Bound / Fisher information).
    pub want_r1_r2: bool,
    /// Optional per-event mask of RF pulses that have active optimisation parameters; fixed RF
    /// pulses propagate adjoints in O(1) via `A_k^T` instead of replaying Bloch sub-steps.
    pub want_rf_grad: Option<&'a [bool]>,
}

/// Phase 1: Forward evaluate `(seq, tissue, cfg)` and cache per-spin trajectories / affine maps.
pub fn forward_cached(
    seq: &DiffSequence,
    tissue: &Tissue,
    cfg: &SimConfig,
    want_b1: &[bool],
) -> Result<ForwardCache, Error> {
    forward(seq, tissue, cfg, want_b1, true)
}

/// `forward_cached`, which only `keep`s the trajectories if an adjoint pass will follow.
fn forward(
    seq: &DiffSequence,
    tissue: &Tissue,
    cfg: &SimConfig,
    want_b1: &[bool],
    keep: bool,
) -> Result<ForwardCache, Error> {
    seq.validate()?;
    cfg.validate()?;
    tissue.pools.validate()?;
    if !(tissue.t2.is_finite()
        && tissue.t2 > 0.0
        && tissue.t2star.is_finite()
        && tissue.t2star > 0.0
        && tissue.m0.is_finite()
        && tissue.m0 >= 0.0)
    {
        return Err(Kind::Usage.error("autodiff forward requires valid finite tissue parameters"));
    }
    let (spins, unique_df) = build_spins_with_freqs(seq.region_m(), tissue, cfg);
    let m0 = tissue.m0 * seq.span.iter().product::<f64>();
    let prep = PreparedEvent::build_all(seq, tissue, cfg, &unique_df, want_b1);
    let n_ro = seq.readout_count();
    let n_ev = seq.events.len();
    let has_bound = tissue.pools.has_bound();

    let mut signals = vec![(0.0, 0.0); n_ro];
    let mut mz = vec![0.0; n_ro];
    let mut bz = vec![0.0; n_ro];
    let mut add_spin = |p: &SequenceEval| {
        for r in 0..n_ro {
            signals[r].0 += p.signals[r].0;
            signals[r].1 += p.signals[r].1;
            mz[r] += p.mz[r];
            bz[r] += p.bz[r];
        }
    };

    let spin_caches = match cfg.cycles {
        None => {
            let run_spin = |spin: &Spin| -> Result<(SequenceEval, Option<SteadySpin>), Error> {
                let mut turns = Vec::with_capacity(n_ev);
                fill_turns(seq, cfg, spin, &mut turns);
                let mut sigs = vec![(0.0, 0.0); n_ro];
                let mut mzs = vec![0.0; n_ro];
                let mut bzs = vec![0.0; n_ro];

                let mut own_maps = Vec::with_capacity(n_ev);
                let mut whole = Affine6::identity();
                for ((event, pe), &turn) in seq.events.iter().zip(&prep).zip(&turns) {
                    let mut own = None;
                    match (event, pe) {
                        (DiffEvent::Rf(r), PreparedEvent::Rf(prf)) => match &prf.shared_affine {
                            Some(maps) => whole = maps[spin.freq_idx].compose(&whole, has_bound),
                            None => {
                                let m = prf.affine(r, tissue, cfg, spin);
                                whole = m.compose(&whole, has_bound);
                                own = Some(Box::new(m));
                            }
                        },
                        (DiffEvent::Free(_), PreparedEvent::Free(relax)) => {
                            whole = Affine6::from_free(relax, turn).compose(&whole, has_bound);
                        }
                        _ => {}
                    }
                    own_maps.push(own);
                }

                let mut state = solve_steady(&whole, has_bound)?;
                let mut pre_states = Vec::with_capacity(if keep { n_ev } else { 0 });
                let mut r_idx = 0;
                for (((event, pe), own), &turn) in
                    seq.events.iter().zip(&prep).zip(&own_maps).zip(&turns)
                {
                    if keep {
                        pre_states.push(state);
                    }
                    match (event, pe) {
                        (DiffEvent::Rf(_), PreparedEvent::Rf(prf)) => {
                            if let Some(m) = prf.map_for(spin, own.as_deref()) {
                                state = m.apply(state, has_bound);
                            }
                        }
                        (DiffEvent::Free(_), PreparedEvent::Free(relax)) => {
                            state = relax.apply(turn_free(relax, state, turn));
                        }
                        (DiffEvent::Readout(_), _) => {
                            let s = readout_forward(state, turn);
                            sigs[r_idx] = (s.0 * spin.weight * m0, s.1 * spin.weight * m0);
                            mzs[r_idx] = state[2] * spin.weight;
                            bzs[r_idx] = state[5] * spin.weight;
                            r_idx += 1;
                        }
                        _ => {}
                    }
                }
                Ok((
                    SequenceEval { signals: sigs, mz: mzs, bz: bzs },
                    keep.then_some(SteadySpin {
                        whole,
                        tables: SpinTables { turns, maps: own_maps },
                        pre_states,
                    }),
                ))
            };
            let partials: Vec<_> = if spins.len() >= 16 {
                spins.par_iter().map(run_spin).collect::<Result<Vec<_>, _>>()?
            } else {
                spins.iter().map(run_spin).collect::<Result<Vec<_>, _>>()?
            };
            let mut caches = Vec::with_capacity(if keep { spins.len() } else { 0 });
            for (p, sc) in partials {
                add_spin(&p);
                caches.extend(sc);
            }
            SpinCaches::Steady(caches)
        }
        Some(n_cycles) => {
            let short = n_cycles <= KEEP_ALL_CYCLES;
            let every = checkpoint_interval(n_cycles);
            let ctx = EventCtx { seq, prep: &prep, tissue, cfg };
            let run_spin = |tables: &mut SpinTables, spin: &Spin| -> (SequenceEval, Vec<State6>) {
                ctx.fill_tables(spin, n_cycles, tables);
                let mut sigs = vec![(0.0, 0.0); n_ro];
                let mut mzs = vec![0.0; n_ro];
                let mut bzs = vec![0.0; n_ro];
                let mut kept = Vec::new();
                let mut state = REST6;
                for c in 0..n_cycles {
                    if keep && !short && c % every == 0 {
                        kept.push(state);
                    }
                    if c + 1 < n_cycles {
                        state = ctx.run_cycle(spin, tables, state, |_, s| {
                            if keep && short {
                                kept.push(s);
                            }
                        });
                        continue;
                    }
                    let mut r_idx = 0;
                    ctx.run_cycle(spin, tables, state, |k, state| {
                        if keep && short {
                            kept.push(state);
                        }
                        if matches!(seq.events[k], DiffEvent::Readout(_)) {
                            let s = readout_forward(state, tables.turns[k]);
                            sigs[r_idx] = (s.0 * spin.weight * m0, s.1 * spin.weight * m0);
                            mzs[r_idx] = state[2] * spin.weight;
                            bzs[r_idx] = state[5] * spin.weight;
                            r_idx += 1;
                        }
                    });
                }
                (SequenceEval { signals: sigs, mz: mzs, bz: bzs }, kept)
            };
            let partials: Vec<_> = if spins.len() >= 16 {
                spins.par_iter().map_init(SpinTables::default, run_spin).collect()
            } else {
                let mut tables = SpinTables::default();
                spins.iter().map(|spin| run_spin(&mut tables, spin)).collect()
            };
            let mut all = Vec::with_capacity(if keep { spins.len() } else { 0 });
            for (p, kept) in partials {
                add_spin(&p);
                if keep {
                    all.push(kept);
                }
            }
            if short {
                SpinCaches::Short { pre_states: all, n_cycles }
            } else {
                SpinCaches::Long { starts: all, n_cycles, every }
            }
        }
    };

    Ok(ForwardCache {
        eval: SequenceEval { signals, mz, bz },
        tissue: *tissue,
        cfg: *cfg,
        spins,
        prep,
        spin_caches,
        want_b1: want_b1.to_vec(),
    })
}

/// Incoming readout adjoint seeds for one cycle.
#[derive(Clone, Copy)]
pub struct ReadoutAdjoints<'a> {
    pub signals: &'a [(f64, f64)],
    pub mz: &'a [f64],
    pub bz: &'a [f64],
}

/// Immutable per-spin context passed to `backprop_one_cycle`.
struct CycleBackpropCtx<'a> {
    run: EventCtx<'a>,
    want_b1: &'a [bool],
    opts: BackwardOptions<'a>,
}

/// Phase 2: Exact reverse-mode adjoint pass reusing `ForwardCache` (zero redundant forward work!).
pub fn backward_from_cache(
    seq: &DiffSequence,
    cache: &ForwardCache,
    seeds: ReadoutAdjoints<'_>,
    opts: BackwardOptions<'_>,
) -> Result<SequenceGrad, Error> {
    let n_ro = seq.readout_count();
    let m0 = cache.tissue.m0 * seq.span.iter().product::<f64>();
    if seeds.signals.len() != n_ro || seeds.mz.len() != n_ro || seeds.bz.len() != n_ro {
        return Err(
            Kind::Usage.error(format!("adjoint vector lengths must match readout count ({n_ro})"))
        );
    }

    let ctx = CycleBackpropCtx {
        run: EventCtx { seq, prep: &cache.prep, tissue: &cache.tissue, cfg: &cache.cfg },
        want_b1: &cache.want_b1,
        opts,
    };
    let has_bound = cache.tissue.pools.has_bound();

    let n_spins = cache.spins.len();
    let n_cycles = match &cache.spin_caches {
        SpinCaches::Steady(_) => 1,
        SpinCaches::Short { n_cycles, .. } | SpinCaches::Long { n_cycles, .. } => *n_cycles,
    };

    const CHUNK: usize = 32;
    let process_chunk = |range: std::ops::Range<usize>| -> Result<_, Error> {
        let mut w_sig = vec![(0.0, 0.0); n_ro];
        let mut w_mz = vec![0.0; n_ro];
        let mut w_bz = vec![0.0; n_ro];
        let mut tables = SpinTables::default();
        let mut stretch = Vec::new();
        let n_ev = seq.events.len();
        let mut st = BackpropState {
            adj: [0.0; 6],
            grad: SequenceGrad::zeros(seq, &cache.want_b1),
            scratch: PulseScratch::default(),
            shared: ctx.shared_moments(n_spins, n_cycles),
            own: Vec::new(),
        };

        for idx in range {
            let spin = &cache.spins[idx];
            for r in 0..n_ro {
                w_sig[r] =
                    (seeds.signals[r].0 * spin.weight * m0, seeds.signals[r].1 * spin.weight * m0);
                w_mz[r] = seeds.mz[r] * spin.weight;
                w_bz[r] = seeds.bz[r] * spin.weight;
            }
            let weighted = ReadoutAdjoints { signals: &w_sig, mz: &w_mz, bz: &w_bz };

            match &cache.spin_caches {
                SpinCaches::Steady(steady_spins) => {
                    let SteadySpin { whole, tables, pre_states } = &steady_spins[idx];
                    let mut g0 = [0.0; 6];
                    let mut r_rev = n_ro;
                    for (k, event) in seq.events.iter().enumerate().rev() {
                        match event {
                            DiffEvent::Readout(_) => {
                                r_rev -= 1;
                                let (da, _) = readout_vjp(
                                    pre_states[k],
                                    tables.turns[k],
                                    w_sig[r_rev],
                                    w_mz[r_rev],
                                    w_bz[r_rev],
                                );
                                for i in 0..6 {
                                    g0[i] += da[i];
                                }
                            }
                            DiffEvent::Rf(_) | DiffEvent::Free(_) => match &cache.prep[k] {
                                PreparedEvent::Rf(prf) => {
                                    if let Some(m) = prf.map_for(spin, tables.maps[k].as_deref()) {
                                        g0 = m.apply_transpose(g0, has_bound);
                                    }
                                }
                                PreparedEvent::Free(relax) => {
                                    g0 =
                                        turn_free_back(relax, relax.vjp_state(g0), tables.turns[k]);
                                }
                                PreparedEvent::Readout => {}
                            },
                        }
                    }

                    let adj = solve_steady_adjoint(whole, g0, has_bound)?;
                    st.adj = adj;
                    st.own.clear();
                    st.own.resize(n_ev, None);
                    backprop_one_cycle(&ctx, pre_states, tables, spin, Some(weighted), &mut st);
                }
                SpinCaches::Short { pre_states, .. } => {
                    ctx.run.fill_tables(spin, n_cycles, &mut tables);
                    st.start_spin(&tables);
                    backprop_stretch(
                        &ctx,
                        &pre_states[idx],
                        &tables,
                        spin,
                        Some(weighted),
                        &mut st,
                    );
                    st.finish_spin(&ctx, spin);
                }
                SpinCaches::Long { starts, every, .. } => {
                    ctx.run.fill_tables(spin, n_cycles, &mut tables);
                    st.start_spin(&tables);
                    let mut end = n_cycles;
                    for (i, &start) in starts[idx].iter().enumerate().rev() {
                        let first = i * every;
                        stretch.clear();
                        let mut state = start;
                        for _ in first..end {
                            state = ctx.run.run_cycle(spin, &tables, state, |_, s| stretch.push(s));
                        }
                        let seed = (end == n_cycles).then_some(weighted);
                        backprop_stretch(&ctx, &stretch, &tables, spin, seed, &mut st);
                        end = first;
                    }
                    st.finish_spin(&ctx, spin);
                }
            }
        }
        Ok((st.grad, st.shared))
    };

    let ranges: Vec<_> = (0..n_spins).step_by(CHUNK).map(|s| s..(s + CHUNK).min(n_spins)).collect();
    let chunk_grads: Vec<(SequenceGrad, Moments)> = if ranges.len() >= 2 {
        ranges.into_par_iter().map(process_chunk).collect::<Result<Vec<_>, _>>()?
    } else {
        ranges.into_iter().map(process_chunk).collect::<Result<Vec<_>, _>>()?
    };

    let mut total = SequenceGrad::zeros(seq, &cache.want_b1);
    let mut shared = ctx.shared_moments(n_spins, n_cycles);
    for (g, moments) in &chunk_grads {
        total.add_assign(g);
        for (a, b) in shared.iter_mut().flatten().zip(moments.iter().flatten()) {
            a.add_assign(b);
        }
    }
    ctx.finish_moments(&shared, &cache.spins, &mut total, &mut PulseScratch::default());
    Ok(total)
}

/// Forward evaluation only (no backward pass) for one `(DiffSequence, Tissue, SimConfig)`.
pub fn evaluate_forward(
    seq: &DiffSequence,
    tissue: &Tissue,
    cfg: &SimConfig,
) -> Result<SequenceEval, Error> {
    let want_b1 = vec![false; seq.events.len()];
    Ok(forward(seq, tissue, cfg, &want_b1, false)?.eval)
}

/// Mutable accumulation state threaded through `backprop_one_cycle`.
struct BackpropState {
    adj: State6,
    grad: SequenceGrad,
    scratch: PulseScratch,
    shared: Moments,
    /// The sums of the current spin, for pulses with a map of its own.
    own: Vec<Option<Moment>>,
}

impl BackpropState {
    fn start_spin(&mut self, tables: &SpinTables) {
        self.adj = [0.0; 6];
        self.own.clear();
        self.own.extend(tables.maps.iter().map(|m| m.as_ref().map(|_| Moment::ZERO)));
    }

    fn finish_spin(&mut self, ctx: &CycleBackpropCtx<'_>, spin: &Spin) {
        for (k, sum) in self.own.iter().enumerate() {
            if let Some(sum) = sum
                && ctx.needs_rf_grad(k)
            {
                ctx.finish_moment(k, spin, sum, &mut self.grad, &mut self.scratch);
            }
        }
    }
}

/// Sum over spins and cycles of the adjoint after a pulse times the state before it: one column per
/// entry of the state, and a seventh for the adjoint alone.
///
/// A pulse with fixed settings is an affine map `A s + b`, so the sensitivity to any setting is
/// `adj . (dA s + db)`: linear in this product. Summing the products first and going back through
/// the pulse once per column afterwards replaces one adjoint run per spin and cycle.
#[derive(Clone, Copy)]
struct Moment([State6; 7]);

/// Per event one sum per frequency; empty where every spin and cycle goes through the pulse itself.
type Moments = Vec<Vec<Moment>>;

impl Moment {
    const ZERO: Self = Moment([[0.0; 6]; 7]);

    #[inline(always)]
    fn add(&mut self, s: State6, adj: State6, has_bound: bool) {
        let dim = if has_bound { 6 } else { 3 };
        for (column, v) in self.0.iter_mut().zip(s).take(dim) {
            for (sum, a) in column.iter_mut().zip(adj) {
                *sum += a * v;
            }
        }
        for (sum, a) in self.0[6].iter_mut().zip(adj) {
            *sum += a;
        }
    }

    fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.0.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a += b;
        }
    }
}

impl CycleBackpropCtx<'_> {
    fn needs_rf_grad(&self, k: usize) -> bool {
        self.opts.want_r1_r2
            || self.opts.want_rf_grad.is_none_or(|mask| mask.get(k).copied().unwrap_or(true))
    }

    /// Empty sums for the pulses that spins with the same frequency share, where that saves work.
    fn shared_moments(&self, n_spins: usize, n_cycles: usize) -> Moments {
        let events = self.run.prep.iter().enumerate();
        events
            .map(|(k, pe)| match pe {
                PreparedEvent::Rf(PreparedRf { shared_affine: Some(maps), .. })
                    if self.needs_rf_grad(k)
                        && (n_spins / maps.len()).saturating_mul(n_cycles) > self.run.columns() =>
                {
                    vec![Moment::ZERO; maps.len()]
                }
                _ => Vec::new(),
            })
            .collect()
    }

    /// The sensitivities that belong to the sums over all spins.
    fn finish_moments(
        &self,
        moments: &Moments,
        spins: &[Spin],
        grad: &mut SequenceGrad,
        scratch: &mut PulseScratch,
    ) {
        for (k, sums) in moments.iter().enumerate() {
            for (freq_idx, sum) in sums.iter().enumerate() {
                if let Some(spin) = spins.iter().find(|s| s.freq_idx == freq_idx) {
                    self.finish_moment(k, spin, sum, grad, scratch);
                }
            }
        }
    }

    /// One adjoint run per column: `sum_j v(e_j, M_j) + v(0, M_6 - sum_j M_j)`, with `v` the
    /// sensitivity for one start state and adjoint. `v` is linear in the adjoint, and the second
    /// term takes out the constant that every `e_j` brings along.
    fn finish_moment(
        &self,
        k: usize,
        spin: &Spin,
        sum: &Moment,
        grad: &mut SequenceGrad,
        scratch: &mut PulseScratch,
    ) {
        let mut rest = sum.0[6];
        for (j, &adj) in sum.0.iter().enumerate().take(self.run.columns() - 1) {
            let unit: State6 = std::array::from_fn(|i| f64::from(u8::from(i == j)));
            for (r, a) in rest.iter_mut().zip(adj) {
                *r -= a;
            }
            rf_vjp(self, k, spin, unit, adj, grad, scratch);
        }
        rf_vjp(self, k, spin, [0.0; 6], rest, grad, scratch);
    }
}

/// Forward evaluation + exact reverse-mode VJP for one `(DiffSequence, Tissue, SimConfig)`.
pub fn evaluate_and_vjp(
    seq: &DiffSequence,
    tissue: &Tissue,
    cfg: &SimConfig,
    want_b1: &[bool],
    seeds: ReadoutAdjoints<'_>,
    opts: BackwardOptions<'_>,
) -> Result<(SequenceEval, SequenceGrad), Error> {
    let cache = forward_cached(seq, tissue, cfg, want_b1)?;
    let grad = backward_from_cache(seq, &cache, seeds, opts)?;
    Ok((cache.eval, grad))
}

/// The adjoint of consecutive cycles, given the state before every event of each. Only the last
/// cycle of all has readouts that count: `ro_seed` belongs to the last one here.
fn backprop_stretch(
    ctx: &CycleBackpropCtx<'_>,
    pre_states: &[State6],
    tables: &SpinTables,
    spin: &Spin,
    mut ro_seed: Option<ReadoutAdjoints<'_>>,
    st: &mut BackpropState,
) {
    let n_ev = ctx.run.seq.events.len();
    if n_ev == 0 {
        return;
    }
    for cycle in pre_states.chunks_exact(n_ev).rev() {
        backprop_one_cycle(ctx, cycle, tables, spin, ro_seed.take(), st);
    }
}

fn backprop_one_cycle(
    ctx: &CycleBackpropCtx<'_>,
    pre_states: &[State6],
    SpinTables { turns, maps }: &SpinTables,
    spin: &Spin,
    ro_seed: Option<ReadoutAdjoints<'_>>,
    st: &mut BackpropState,
) {
    let BackpropState { adj, grad, scratch, shared, own } = st;
    let EventCtx { seq, prep, tissue, cfg } = ctx.run;
    let mut r_rev = seq.readout_count();
    let has_bound = tissue.pools.has_bound();
    let base_offset = PulseqB0Hz(cfg.b0_hz + spin.df_hz).to_bloch().hz();

    for (k, (event, pe)) in seq.events.iter().zip(prep).enumerate().rev() {
        let s_in = pre_states[k];
        let turn = turns[k];
        match (event, pe) {
            (DiffEvent::Readout(_), _) => {
                r_rev -= 1;
                if let Some(s) = ro_seed {
                    let (da, aph) =
                        readout_vjp(s_in, turn, s.signals[r_rev], s.mz[r_rev], s.bz[r_rev]);
                    for i in 0..6 {
                        adj[i] += da[i];
                    }
                    grad.readout_phase[k] += aph;
                }
            }
            (DiffEvent::Free(f), PreparedEvent::Free(relax)) => {
                let turned = turn_free(relax, s_in, turn);
                let s_out = relax.apply(turned);

                if ctx.opts.want_r1_r2 {
                    let (dr1, dr2) = relax.vjp_r1_r2_water(turned, s_out, *adj);
                    grad.r1_water += dr1;
                    grad.r2_water += dr2;
                }
                let (adj_turned, adj_dt_relax) = relax.vjp(s_out, *adj);
                let (aw_in, adj_angle_w) = z_turn_vjp(
                    [turned[0], turned[1], turned[2]],
                    turn,
                    [adj_turned[0], adj_turned[1], adj_turned[2]],
                );
                let mut adj_angle = adj_angle_w;
                let mut adj_dt_bound_turn = 0.0;
                let mut adj_in =
                    [aw_in[0], aw_in[1], aw_in[2], adj_turned[3], adj_turned[4], adj_turned[5]];
                if has_bound {
                    let b_turn = compose_turn(turn, relax.bound_extra_turn);
                    let (ab_in, adj_angle_b) = z_turn_vjp(
                        [turned[3], turned[4], turned[5]],
                        b_turn,
                        [adj_turned[3], adj_turned[4], adj_turned[5]],
                    );
                    adj_in[3] = ab_in[0];
                    adj_in[4] = ab_in[1];
                    adj_in[5] = ab_in[2];
                    adj_angle += adj_angle_b;
                    adj_dt_bound_turn = adj_angle_b * (2.0 * PI * relax.bound_freq_offset_hz);
                }
                *adj = adj_in;
                grad.free_duration[k] +=
                    adj_dt_relax + adj_angle * (-2.0 * PI * base_offset) + adj_dt_bound_turn;
                for a in 0..3 {
                    grad.free_moment[k][a] += adj_angle * (2.0 * PI * spin.pos_m[a]);
                }
                grad.b0_hz += adj_angle * (2.0 * PI * f.duration_s);
            }
            (DiffEvent::Rf(_), PreparedEvent::Rf(PreparedRf { shared_affine, .. })) => {
                if !ctx.needs_rf_grad(k) {
                    if let Some(m) = &maps[k] {
                        *adj = m.apply_transpose(*adj, has_bound);
                        continue;
                    }
                    if let Some(maps) = shared_affine {
                        *adj = maps[spin.freq_idx].apply_transpose(*adj, has_bound);
                        continue;
                    }
                }
                let summed = match (shared_affine, &maps[k], &mut own[k]) {
                    (Some(maps), _, _) => {
                        shared[k].get_mut(spin.freq_idx).map(|sum| (&maps[spin.freq_idx], sum))
                    }
                    (None, Some(map), Some(sum)) => Some((map.as_ref(), sum)),
                    _ => None,
                };
                if let Some((map, sum)) = summed {
                    sum.add(s_in, *adj, has_bound);
                    *adj = map.apply_transpose(*adj, has_bound);
                } else {
                    *adj = rf_vjp(ctx, k, spin, s_in, *adj, grad, scratch);
                }
            }
            _ => {}
        }
    }
}

/// Adjoint of RF event `k` for one start state `s_in` and the adjoint `adj` after the pulse.
/// Adds the sensitivities to `grad` and returns the adjoint before the pulse.
fn rf_vjp(
    ctx: &CycleBackpropCtx<'_>,
    k: usize,
    spin: &Spin,
    s_in: State6,
    adj: State6,
    grad: &mut SequenceGrad,
    scratch: &mut PulseScratch,
) -> State6 {
    let EventCtx { seq, prep, tissue, cfg } = ctx.run;
    let (DiffEvent::Rf(r), PreparedEvent::Rf(prepared)) = (&seq.events[k], &prep[k]) else {
        return adj;
    };
    let PreparedRf { rotated, exit, spectrum, shared_absorption, .. } = prepared;
    let has_bound = tissue.pools.has_bound();
    let wb = ctx.want_b1.get(k).copied().unwrap_or(false);
    let turn = *exit;
    let (s_ang, c_ang) = turn;
    let eff_offset = rf_offset(r, cfg, spin);
    let own = match spectrum {
        Some(s) if shared_absorption.is_empty() => {
            Some(s.at(eff_offset - tissue.pools.bound_freq_offset_hz, wb))
        }
        _ => None,
    };
    let absorbed = own.as_ref().or_else(|| shared_absorption.get(spin.freq_idx));
    let adj_after_exit = adj;
    let mut adj_in_pulse = adj;
    if r.freq_hz != 0.0 {
        adj_in_pulse[0] = adj_after_exit[0] * c_ang + adj_after_exit[1] * s_ang;
        adj_in_pulse[1] = -adj_after_exit[0] * s_ang + adj_after_exit[1] * c_ang;
        if has_bound && cfg.lineshape == Lineshape::Lorentz {
            adj_in_pulse[3] = adj_after_exit[3] * c_ang + adj_after_exit[4] * s_ang;
            adj_in_pulse[4] = -adj_after_exit[3] * s_ang + adj_after_exit[4] * c_ang;
        }
    }

    let (post_pulse, (), pgrad) = pulse_forward_and_vjp_with(
        &tissue.pools,
        s_in,
        rotated,
        PulseVjpConfig {
            lineshape: cfg.lineshape,
            scale: r.scale * cfg.b1_scale,
            absorbed,
            want_b1: wb,
            want_offset_vec: false,
            want_r1_r2: ctx.opts.want_r1_r2,
        },
        |_| eff_offset,
        scratch,
        |_| ((), adj_in_pulse),
    );

    // The exit turn also changes with the frequency at 0 Hz, where the turn itself is nothing.
    let mut adj_freq = pgrad.adj_offset_sum;
    let w_exit = z_turn_forward([post_pulse[0], post_pulse[1], post_pulse[2]], turn);
    let (_, aw) =
        z_turn_vjp(w_exit, turn, [adj_after_exit[0], adj_after_exit[1], adj_after_exit[2]]);
    adj_freq += aw * 2.0 * PI * r.duration();
    if has_bound && cfg.lineshape == Lineshape::Lorentz {
        let b_exit = z_turn_forward([post_pulse[3], post_pulse[4], post_pulse[5]], turn);
        let (_, ab) =
            z_turn_vjp(b_exit, turn, [adj_after_exit[3], adj_after_exit[4], adj_after_exit[5]]);
        adj_freq += ab * 2.0 * PI * r.duration();
    }

    grad.rf_scale[k] += pgrad.adj_scale * cfg.b1_scale;
    grad.rf_phase[k] += pgrad.adj_phase;
    grad.rf_freq[k] += adj_freq;
    if wb {
        if r.phase_rad == 0.0 {
            for (dst, &(ax, ay)) in grad.rf_b1[k].iter_mut().zip(&pgrad.adj_b1) {
                dst.0 += ax;
                dst.1 += ay;
            }
        } else {
            let (sp, cp) = r.phase_rad.sin_cos();
            for (dst, &(arx, ary)) in grad.rf_b1[k].iter_mut().zip(&pgrad.adj_b1) {
                dst.0 += arx * cp + ary * sp;
                dst.1 += -arx * sp + ary * cp;
            }
        }
    }
    grad.b1_scale += pgrad.adj_scale * r.scale;
    grad.b0_hz += -pgrad.adj_offset_sum;
    grad.r1_water += pgrad.adj_r1_r2_water.0;
    grad.r2_water += pgrad.adj_r1_r2_water.1;
    pgrad.adj_state
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_pulseq::seq::RfUse;

    /// Averages over a voxel are symmetric in position, so only one spin shows this sign.
    #[test]
    fn a_pulse_above_the_centre_frequency_excites_the_slice_up_the_gradient() {
        let mut r = RfEventDiff::block(2e-3, 90.0, 0.0, RfUse::Excitation);
        r.grad_hz_per_m = [0.0, 0.0, 400e3];
        r.freq_hz = 800.0;
        let cfg = SimConfig { b0_hz: 120.0, ..Default::default() };
        let at = |z: f64| {
            rf_offset(
                &r,
                &cfg,
                &Spin { pos_m: [0.0, 0.0, z], df_hz: 0.0, freq_idx: 0, weight: 1.0 },
            )
        };
        // On resonance where the field and the gradient add up to the frequency of the pulse.
        assert!(at((800.0 - 120.0) / 400e3).abs() < 1e-9);
        assert!((at(-2e-3) - 1480.0).abs() < 1e-9);
    }
}
