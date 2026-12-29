//! Signal of one voxel for every readout of a Pulseq file that is repeated without end.
//!
//! Spins lie spread over the voxel and feel the gradients of the file, so spoilers work as they
//! do on the scanner. Every readout is taken where it passes the centre of k-space, and the
//! phase of that point in k-space is removed. Spatial encoding then drops out, and what is left
//! is the signal of the tissue in the voxel.
//!
//! Which magnetisation passes the centre follows from what the file says its pulses are for. If
//! that gives no echo inside the image, `echo` looks for the strongest one that does, such as a
//! stimulated echo. A readout without any echo is refused.
//!
//! Not included: noise, receive coils, and neighbouring voxels.

use rayon::prelude::*;
use std::{
    f64::consts::{FRAC_1_SQRT_2, PI},
    sync::{Arc, Mutex, OnceLock},
};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::lanes::{LANES, Lanes, Num};
use vlab_primitives::linalg::dot3;
use vlab_primitives::mt::{self, PulseSteps, Step, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_pulseq::seq::Sequence;

mod cycle;
mod histories;
mod lattice;
mod model;
mod moving;
pub mod profile;
mod program;
mod tables;
#[cfg(test)]
mod tests;

use cycle::{Cycle, Event, Product};
pub use lattice::{Quadrature, blind};
use lattice::{frequency, offsets, places, position, shift, steps};
use model::{FullTwoPool, Model, OnePool, ReducedTwoPool, pulse_map, turn};
use moving::{Walk, run_moving};
use program::Op;
pub use program::{Coherence, constant, first_moment, moment};
pub use program::{Program, Readout};
use tables::{Kept, PulseTable, build_tables};
#[cfg(test)]
use tables::{KeptAxis, eval_1d, kept_table};

/// Frequencies inside the voxel, on top of `Settings::b0` and with its sign. They also act during
/// the pulses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spread {
    /// Every spin is this many Hz off.
    Same(f64),
    /// The spread that makes a signal decay as exp(-rate * t), with the rate in 1/s.
    Lorentz(f64),
}

/// Ways to place the spins. An error of the placing differs between the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lattice {
    First,
    Second,
    /// Reassign the spatial steps to expose correlations of a slice profile with other axes.
    Cross,
}

/// What the calculation may vary apart from the tissue.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Transmit field relative to nominal.
    pub b1: f64,
    /// Off-resonance in Hz: how far the Larmor frequency of the voxel lies above the centre
    /// frequency. A pulse that the file shifts by +f Hz is on resonance at `b0 = f`, as on the
    /// scanner and in KomaMRI. `bloch` counts the other way, so the sign turns in `offsets`.
    pub b0: f64,
    /// Number of spins; a power of two from 64.
    pub spins: usize,
    /// This many cycles from rest; `None` gives the steady state.
    pub cycles: Option<usize>,
    /// Remove the phase of the point in k-space. Without it the sum is what a coil receives.
    pub demodulate: bool,
    pub lattice: Lattice,
    pub spread: Spread,
    /// Every spin moves at this velocity in m/s, from its place at the start of the first cycle.
    /// Needs `cycles`: a moving spin has no steady state.
    pub velocity: Vec3,
    /// Every spin also diffuses freely with this coefficient, in m^2/s. Needs `cycles`, like a
    /// velocity: each spin takes its own random walk.
    pub diffusion: f64,
    /// Most bytes that one run may take, see `Prepared::run_bytes`. A run that would take more is
    /// refused, and `measure` stops adding spins before it gets there.
    pub max_bytes: usize,
    /// `measure` tries no fewer spins than this when it has to add them, for instance the number
    /// that a neighbouring field needed. Zero starts at the bottom.
    pub from: usize,
    /// Allow two more spatial lattices and four more frequency-step halvings near difficult nulls.
    pub refine: bool,
    /// For nonzero T2' rates, measure the full distribution instead of probing a few frequencies.
    pub resolve_frequencies: bool,
    /// Bound-pool absorption lineshape (`Lorentz` default, `SuperLorentz`, or `GeneralizedBloch`).
    pub lineshape: mt::Lineshape,
    /// When `true`, integrate RF pulses in the full laboratory frame (no RWA, capturing the
    /// Bloch-Siegert counter-rotating shift at ultra-low fields `field_t <= 0.1 T`).
    pub lab_frame: bool,
    /// Main field strength in tesla used when `lab_frame` is `true` (default `7.0`).
    pub field_t: f64,
}

/// Default of `Settings::max_bytes`: 4 GiB.
pub const MAX_BYTES: usize = 4 << 30;

impl Default for Settings {
    fn default() -> Self {
        Settings {
            b1: 1.0,
            b0: 0.0,
            spins: 1024,
            cycles: None,
            demodulate: true,
            lattice: Lattice::First,
            spread: Spread::Same(0.0),
            velocity: [0.0; 3],
            diffusion: 0.0,
            max_bytes: MAX_BYTES,
            from: 0,
            refine: false,
            resolve_frequencies: false,
            lineshape: mt::Lineshape::Lorentz,
            lab_frame: false,
            field_t: 7.0,
        }
    }
}

/// Signal per readout, relative to the equilibrium magnetisation of the water in one voxel.
#[derive(Clone, Debug)]
pub struct Signal {
    pub transverse: Vec<(f64, f64)>,
    /// Mean longitudinal magnetisation of water at each readout.
    pub longitudinal: Vec<f64>,
}

#[inline]
fn dot(a: &Vec3, b: &Vec3) -> f64 {
    dot3(*a, *b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Regime {
    One,
    Reduced,
    Full,
}

/// Reusable setup for one `(Program, TwoPool)` pair across multiple `Settings` and `measure` runs.
pub struct Prepared<'a> {
    program: &'a Program,
    tissue: TwoPool,
    pub lineshape: mt::Lineshape,
    /// The main field in tesla when the pulses run in the laboratory frame.
    lab_field: Option<f64>,
    steps: Vec<Step>,
    regime: Regime,
    kept: Kept,
    /// With and without the phase of each readout in k-space taken off.
    cycle: [OnceLock<Cycle>; 2],
    /// Per RF waveform, for an offset that does not change during the pulse.
    constant: Vec<PulseSteps>,
    /// Per pulse, with the gradient that may change under it.
    varying: Vec<PulseSteps>,
}

/// Spins per task. Fixed, so that the order of adding does not depend on the number of threads.
/// A multiple of `LANES`, the spins that go through the cycle side by side in `run_model`. Large
/// enough that the exact pulse maps gathered in one chunk fill their lanes, see `Table::fill`.
const CHUNK: usize = 128;
/// Bytes that the sums of the chunks in `sum_chunks` may take at once, unless that leaves fewer
/// than `MIN_BATCH` chunks to share among the threads.
const BATCH_BYTES: usize = 1 << 20;
const MIN_BATCH: usize = 64;

/// Chunks whose sums `sum_chunks` holds at once, for a program with this many readouts.
fn batch(readouts: usize) -> usize {
    (BATCH_BYTES / (readouts.max(1) * std::mem::size_of::<Vec3>())).max(MIN_BATCH)
}
/// Most pulse steps for all spins together, counting a repeated matrix by its powering cost.
const MAX_WORK: usize = 20_000_000_000;

impl<'a> Prepared<'a> {
    pub fn new(program: &'a Program, tissue: &TwoPool) -> Self {
        Self::with_lineshape(program, tissue, mt::Lineshape::Lorentz)
    }

    pub fn with_lineshape(
        program: &'a Program,
        tissue: &TwoPool,
        lineshape: mt::Lineshape,
    ) -> Self {
        Self::with_options(program, tissue, lineshape, false, 7.0)
    }

    /// The pulse steps that `set` asks for: its line shape and frame.
    pub fn for_settings(program: &'a Program, tissue: &TwoPool, set: &Settings) -> Self {
        Self::with_options(program, tissue, set.lineshape, set.lab_frame, set.field_t)
    }

    pub fn with_options(
        program: &'a Program,
        tissue: &TwoPool,
        lineshape: mt::Lineshape,
        lab_frame: bool,
        field_t: f64,
    ) -> Self {
        let regime = if !tissue.has_bound() || lab_frame {
            Regime::One
        } else if lineshape != mt::Lineshape::Lorentz
            || program.min_pulse_gap >= 23.0 * tissue.t2_bound
        {
            Regime::Reduced
        } else {
            Regime::Full
        };
        let t1_w = if tissue.r1_water > 0.0 { 1.0 / tissue.r1_water } else { f64::INFINITY };
        let steps = (program.ops.iter())
            .map(|op| tissue.stepper(if let Op::Free { t, .. } = op { *t } else { 0.0 }))
            .collect();
        let make_step = |rf: &vlab_primitives::pulse::Rf, offset: &dyn Fn(usize) -> f64| {
            let s = PulseSteps::new_with_lineshape(tissue, rf, &offset, lineshape);
            if lab_frame && field_t > 0.0 {
                s.with_lab_frame(field_t, t1_w, tissue.t2_water)
            } else {
                s
            }
        };
        Prepared {
            program,
            tissue: *tissue,
            lineshape,
            lab_field: lab_frame.then_some(field_t),
            steps,
            regime,
            kept: Kept::new(),
            cycle: Default::default(),
            constant: program.rf.iter().map(|rf| make_step(rf, &|_| 0.0)).collect(),
            varying: (program.pulses.iter())
                .map(|q| {
                    // The offset of a spin only changes where the gradient or B0 eddy field does.
                    let len = q
                        .offset
                        .as_ref()
                        .map_or(0, Vec::len)
                        .max(q.b0_eddy.as_ref().map_or(0, Vec::len));
                    let mut number = vec![0.0; len];
                    for i in 1..number.len() {
                        let same_g = q.offset.as_ref().is_none_or(|g| g[i] == g[i - 1]);
                        let same_b = q.b0_eddy.as_ref().is_none_or(|b| b[i] == b[i - 1]);
                        number[i] = number[i - 1] + f64::from(u8::from(!(same_g && same_b)));
                    }
                    let offset = |i: usize| number.get(i).copied().unwrap_or(0.0);
                    make_step(&program.rf[q.rf], &offset)
                })
                .collect(),
        }
    }

    /// Whether an optional refinement fits the normal pulse and memory budgets.
    pub fn fits(&self, set: &Settings) -> bool {
        self.run_bytes(set) <= set.max_bytes && self.check(set, 1).is_ok()
    }

    /// Whether `set` can run, for `walks` walks per spin, with the pulse steps made here.
    fn check(&self, set: &Settings, walks: usize) -> Result<(), Error> {
        check_ensemble(self.program, &self.tissue, set, walks)?;
        if set.lab_frame.then_some(set.field_t) != self.lab_field {
            return Err(Kind::Usage.error(
                "lab_frame and field_t differ from those of the pulse steps: use \
                 Prepared::for_settings",
            ));
        }
        let Some(field) = self.lab_field else { return Ok(()) };
        if !(field.is_finite() && field > 0.0) {
            return Err(Kind::Usage.error("the laboratory frame needs a main field above zero"));
        }
        if self.tissue.has_bound() {
            return Err(Kind::Refused.error("the laboratory frame has no pool of bound protons"));
        }
        if set.velocity != [0.0; 3] || set.diffusion > 0.0 {
            return Err(Kind::Refused.error("the laboratory frame is for spins that stay in place"));
        }
        Ok(())
    }

    /// The signal for `set`. Pulse tables are made for each call: the two lattices have
    /// different places, so tables of one do not serve the other. Only a pulse under a constant
    /// gradient along one axis reads from a table kept per lattice, see `Kept`.
    pub fn simulate_with(&self, set: &Settings, rule: Quadrature) -> Result<Signal, Error> {
        self.check(set, 1)?;
        self.check_bytes(set, self.program.readouts.len())?;
        match self.regime {
            Regime::One => self.run::<OnePool>(set, rule),
            Regime::Reduced => self.run::<ReducedTwoPool>(set, rule),
            Regime::Full => self.run::<FullTwoPool>(set, rule),
        }
    }

    /// Simulate `cycles` repetitions from rest and record the signal at every cycle (`0..cycles`)
    /// in a single pass, for startup transients and MR fingerprinting (MRF).
    pub fn simulate_cycles(&self, set: &Settings) -> Result<Vec<Signal>, Error> {
        let Some(n_cycles) = set.cycles else {
            return Err(Kind::Usage.error("simulate_cycles requires cycles: Some(n)"));
        };
        self.check(set, 1)?;
        if set.velocity != [0.0; 3] || set.diffusion > 0.0 {
            return Err(Kind::Usage.error(
                "simulate_cycles currently supports static spins (velocity == 0, diffusion == 0)",
            ));
        }
        let slots = n_cycles
            .checked_mul(self.program.readouts.len())
            .ok_or_else(|| Kind::Refused.error("cycles * readouts overflow"))?;
        if slots > 10_000_000 {
            return Err(Kind::Refused.error("cycles * readouts exceeds 10M limit"));
        }
        self.check_bytes(set, slots)?;
        let rule = Quadrature::Uniform;
        match self.regime {
            Regime::One => self.run_cycles::<OnePool>(set, rule),
            Regime::Reduced => self.run_cycles::<ReducedTwoPool>(set, rule),
            Regime::Full => self.run_cycles::<FullTwoPool>(set, rule),
        }
    }

    fn run_cycles<M: Model>(&self, set: &Settings, rule: Quadrature) -> Result<Vec<Signal>, Error> {
        run_model::<M>(self, rule, set, &build_tables::<M>(self, rule, set), true)
    }

    /// Refuse a run whose spins and sums for `slots` readouts take more than `set.max_bytes`.
    fn check_bytes(&self, set: &Settings, slots: usize) -> Result<(), Error> {
        let need = self.bytes(set, slots);
        if need > set.max_bytes {
            return Err(Kind::Refused.error(format!(
                "{} spins would take about {} MB, more than the limit of {} MB",
                set.spins,
                need >> 20,
                set.max_bytes >> 20
            )));
        }
        Ok(())
    }

    fn run<M: Model>(&self, set: &Settings, rule: Quadrature) -> Result<Signal, Error> {
        let tables = build_tables::<M>(self, rule, set);
        if set.velocity != [0.0; 3] || set.diffusion > 0.0 {
            debug_assert!(rule == Quadrature::Uniform);
            run_moving::<M>(self, set, &tables)
        } else {
            run_model::<M>(self, rule, set, &tables, false).map(|mut one| one.remove(0))
        }
    }
}

impl Prepared<'_> {
    /// Conservative budget beyond the program and worker scratch space. Continue
    /// charging for a full lattice even when generated on demand, so the configured
    /// limit still bounds refinement. Moving spins no longer need a table per spin.
    pub fn run_bytes(&self, set: &Settings) -> usize {
        self.bytes(set, self.program.readouts.len())
    }

    /// As [`Prepared::run_bytes`] for sums over `readouts` readouts, those of every cycle counted.
    fn bytes(&self, set: &Settings, readouts: usize) -> usize {
        let n = places(set.spins, set.lattice);
        let sums = n.div_ceil(CHUNK).min(batch(readouts)) * readouts * std::mem::size_of::<Vec3>();
        n.saturating_mul(std::mem::size_of::<Vec3>() + std::mem::size_of::<f64>())
            .saturating_add(sums)
    }
}

/// Only motion under an RF gradient needs every trajectory step in every cycle.
/// Other per-spin maps use repeated squaring and are reused across cycles.
fn pulse_work(t: &TwoPool, rf: &Rf, gradient: bool, set: &Settings) -> usize {
    if gradient && (set.velocity != [0.0; 3] || set.diffusion > 0.0) {
        PulseSteps::moving_cost_for(t, rf, set.lineshape).saturating_mul(set.cycles.unwrap_or(1))
    } else if gradient || matches!(set.spread, Spread::Lorentz(_)) {
        t.pulse_cost_for(rf, set.lineshape)
    } else {
        0
    }
}

/// Largest speed in m/s and diffusion coefficient in m^2/s, beyond any fluid or gas in a scanner.
const MAX_SPEED: f64 = 1e3;
const MAX_DIFFUSION: f64 = 1e-2;

fn check_ensemble(p: &Program, t: &TwoPool, set: &Settings, walks: usize) -> Result<(), Error> {
    t.validate()?;
    let valid_spread = match set.spread {
        Spread::Lorentz(rate) => rate.is_finite() && rate >= 0.0,
        Spread::Same(off) => off.is_finite(),
    };
    if !valid_spread {
        return Err(Kind::Usage.error("invalid frequency spread (rate must be finite and >= 0)"));
    }
    if !set.spins.is_power_of_two() || set.spins < 64 {
        return Err(Kind::Usage.error("the number of spins must be a power of two from 64"));
    }
    if !(set.b1.is_finite() && set.b1 >= 0.0 && set.b0.is_finite()) || set.cycles == Some(0) {
        return Err(
            Kind::Usage.error("B1 and the number of cycles must be positive, and B0 a number")
        );
    }
    let moving = set.velocity != [0.0; 3] || set.diffusion > 0.0;
    let fine = set.velocity.iter().all(|v| v.abs() <= MAX_SPEED)
        && (0.0..=MAX_DIFFUSION).contains(&set.diffusion);
    if !fine || (moving && set.cycles.is_none()) {
        return Err(Kind::Usage.error(
            "a velocity must stay within 1000 m/s, diffusion between 0 and 10^7 um^2/ms, and either \
             needs a number of cycles: a moving spin has no steady state",
        ));
    }
    let work = p.pulses.iter().fold(0usize, |total, q| {
        // The two antithetic walks and repeated RF events share only maps that
        // are independent of position. Include every evaluation under a gradient.
        let selective = q.offset.is_some();
        let repetitions = if moving && selective { q.visits.saturating_mul(walks) } else { 1 };
        let steps = pulse_work(t, &p.rf[q.rf], selective, set);
        total.saturating_add(steps.saturating_mul(repetitions))
    });
    if work.saturating_mul(set.spins) > MAX_WORK {
        return Err(Kind::Refused
            .error(format!("the pulses take too much time to work out for {} spins", set.spins)));
    }
    Ok(())
}

/// The signal of still spins: in equilibrium, after the last of `set.cycles` cycles, or with
/// `every_cycle` after each of them.
fn run_model<M: Model>(
    prep: &Prepared,
    rule: Quadrature,
    set: &Settings,
    tables: &[PulseTable<M>],
    every_cycle: bool,
) -> Result<Vec<Signal>, Error> {
    let p = prep.program;
    let (b0, spread) = offsets(set);
    let spins = places(set.spins, set.lattice);
    let lattice_steps = steps(spins, set.lattice);
    // The maps that all spins share, and for each other pulse its place among the maps of a chunk.
    let mut own = 0;
    let maps: Vec<Result<M::Map<Lanes>, usize>> = tables
        .iter()
        .map(|tab| match tab {
            PulseTable::Shared(m) => Ok(M::spread_map(m)),
            _ => {
                own += 1;
                Err(own - 1)
            }
        })
        .collect();
    const GROUPS: usize = CHUNK / LANES;
    let cycle = prep.cycle[usize::from(set.demodulate)]
        .get_or_init(|| Cycle::new(p, &prep.tissue, set.demodulate));
    let folded = (rule == Quadrature::Folded).then(|| {
        debug_assert!(matches!(spread, Spread::Lorentz(_)) && set.cycles.is_none());
        lattice::Axis::for_cycle(p, cycle)
    });
    let still = (Lanes::splat(0.0), Lanes::splat(1.0));
    let decay: Vec<Lanes> = cycle.angles.iter().map(|a| Lanes::splat(M::decay(&a.step))).collect();
    let steady = set.cycles.is_none();
    let cycles = set.cycles.unwrap_or(1);
    // The cycles before this one leave no signal behind.
    let kept_from = if every_cycle || steady { 0 } else { cycles - 1 };
    let kept = if steady { 1 } else { cycles - kept_from };
    let readouts = p.readouts.len();
    let scratch = || {
        let maps = |n: usize| vec![M::spread_map(&M::IDENTITY); n];
        let store = maps(if steady { cycle.places } else { 0 });
        let turns = (vec![still; cycle.bases.len()], vec![still; cycle.angles.len()]);
        (maps(own * GROUPS), store, turns)
    };
    let sums = sum_chunks(
        spins,
        kept * readouts,
        scratch,
        |(own_maps, store, (bases, angles)), first, sums| {
            let end = (first + CHUNK).min(spins);
            // Past `end` a lane repeats the last spin and adds nothing.
            let spin: [usize; CHUNK] = std::array::from_fn(|i| (first + i).min(end - 1));
            let used = (end - first).next_multiple_of(LANES);
            let points = folded.as_ref().map(|axes| {
                spin.map(|i| lattice::Axis::point(axes, i, spins, &lattice_steps, &p.region))
            });
            let place = |n: usize| match &points {
                Some(points) => points[n - first].0,
                None => position(n, spins, &lattice_steps, &p.region),
            };
            let offset =
                |n: usize| b0 + frequency(n, spins, &lattice_steps, set.lattice, spread, rule);
            for (index, ((q, tab), slot)) in p.pulses.iter().zip(tables).zip(&maps).enumerate() {
                let Err(slot) = *slot else { continue };
                let out = &mut own_maps[slot * GROUPS..(slot + 1) * GROUPS];
                match tab {
                    PulseTable::Shared(_) => {}
                    PulseTable::PerAxis { axis, table } => {
                        let k = spin.map(|n| (n * lattice_steps[*axis]) % spins);
                        table.fill(&k[..used], out);
                    }
                    PulseTable::Slice { axis, gradient, table } => {
                        let f = spin.map(|n| gradient.mul_add(place(n)[*axis], offset(n)));
                        table.fill(&f[..used], out);
                    }
                    PulseTable::PerSpin => {
                        let steps = if q.offset.is_some() || q.b0_eddy.is_some() {
                            &prep.varying[index]
                        } else {
                            &prep.constant[q.rf]
                        };
                        for (spin, out) in spin[..used].as_chunks::<LANES>().0.iter().zip(out) {
                            let r: [Vec3; LANES] = std::array::from_fn(|l| place(spin[l]));
                            let [x, y, z] = [0, 1, 2].map(|a| Lanes(r.map(|r| r[a])));
                            let off = Lanes(std::array::from_fn(|l| offset(spin[l])));
                            let at = |i: usize| {
                                let base = match &q.b0_eddy {
                                    None => off,
                                    Some(e) => off - Lanes::splat(e[i]),
                                };
                                match &q.offset {
                                    None => base,
                                    Some(g) => {
                                        let [gx, gy, gz] = g[i].map(Lanes::splat);
                                        gz.mul_add(z, gy.mul_add(y, gx.mul_add(x, base)))
                                    }
                                }
                            };
                            *out = pulse_map::<M, _>(steps, &p.rf[q.rf], set.b1, q.carrier, at);
                        }
                    }
                }
            }
            // `LANES` spins go through the cycle side by side, as the lanes of one state and one
            // map. Each spin is worked out as on its own, and adds to the sums in the same order.
            for j in 0..rule.shifts() {
                for (group, spin) in spin[..used].as_chunks::<LANES>().0.iter().enumerate() {
                    let real = (end - first - group * LANES).min(LANES);
                    let lanes =
                        |f: &dyn Fn(usize) -> f64| Lanes(std::array::from_fn(|l| f(spin[l])));
                    let mut divisors =
                        lanes(&|n| rule.divisor(n, spins, lattice_steps[3], set.lattice));
                    if let Some(points) = &points {
                        divisors = divisors / lanes(&|n| points[n - first].1);
                    }
                    divisors = divisors * Lanes::splat(rule.shifts() as f64);
                    let r: [Vec3; LANES] =
                        std::array::from_fn(|l| rule.shifted(place(spin[l]), &p.region, j));
                    let r = [0, 1, 2].map(|a| Lanes(r.map(|r| r[a])));
                    let off = lanes(&offset);
                    let turns = |k: &Vec3, rest: Lanes| {
                        let [x, y, z] = k.map(Lanes::splat);
                        z.mul_add(r[2], y.mul_add(r[1], x.mul_add(r[0], rest)))
                    };
                    let map = |index: usize| match &maps[index] {
                        Ok(m) => m,
                        Err(slot) => &own_maps[slot * GROUPS + group],
                    };
                    for (dst, (t, moment)) in bases.iter_mut().zip(&cycle.bases) {
                        let (s, c) = turns(moment, off * Lanes::splat(*t)).sin_cos_turns();
                        *dst = (Lanes::splat(0.0) - s, c);
                    }
                    for ((dst, a), decay) in angles.iter_mut().zip(&cycle.angles).zip(&decay) {
                        let (s, c) = bases[a.base];
                        let (sin, cos) = (Lanes::splat(a.sin), Lanes::splat(a.cos));
                        let turned = (s.mul_add(cos, c * sin), s.neg_mul_add(sin, c * cos));
                        *dst = (turned.0 * *decay, turned.1 * *decay);
                    }
                    let mut s = M::spread_state(&M::REST);
                    if steady {
                        let mut whole = None;
                        for product in &cycle.products {
                            whole = Some(match *product {
                                Product::Link { to, pulse, angle } => {
                                    let step = &cycle.angles[angle].step;
                                    M::link(step, map(pulse), &mut store[to], angles[angle]);
                                    to
                                }
                                Product::Pair { to, first, second } => {
                                    match store.get_disjoint_mut([to, first, second]) {
                                        Ok([out, m, a]) => M::pair(a, m, out),
                                        Err(_) => {
                                            let mut m = store[first];
                                            M::put_after(&store[second], &mut m);
                                            store[to] = m;
                                        }
                                    }
                                    to
                                }
                            });
                        }
                        for l in (0..LANES).filter(|_| whole.is_some()) {
                            let m = M::lane_map(&store[whole.unwrap_or(0)], l);
                            let fixed = M::steady(&m).ok_or_else(|| {
                                Kind::Refused
                                    .error("no steady state: the magnetisation does not recover")
                            })?;
                            M::set_lane_state(&mut s, l, &fixed);
                        }
                    }
                    // `row` is the place of the first readout of a cycle in the sums.
                    let mut read = |row: usize, number: usize, s: M::State<Lanes>| {
                        let w = M::water(s).map(|v| v / divisors);
                        for (sum, v) in sums[row + number].iter_mut().zip(&w) {
                            for v in &v.0[..real] {
                                *sum += v;
                            }
                        }
                    };
                    let row = |at: usize| {
                        let kept = (kept_from..kept_from + kept).contains(&at);
                        kept.then(|| (at - kept_from) * readouts)
                    };
                    // The walk starts at the first pulse. From rest nothing happens before it, so a
                    // readout there sees the end of the cycle before, or magnetisation at rest.
                    if let (false, Some(row)) = (steady, row(0)) {
                        for event in &cycle.events {
                            if let Event::Read { number, early: true } = *event {
                                read(row, number, s);
                            }
                        }
                    }
                    for at in 0..cycles {
                        // Where the readouts of this walk go: an early one belongs to the next cycle.
                        let rows = [row(at), row(at + usize::from(!steady))];
                        for event in &cycle.events {
                            match *event {
                                Event::Free { angle } => {
                                    s = M::free_state(&cycle.angles[angle].step, s, angles[angle]);
                                }
                                Event::Pulse { index } => s = M::apply(map(index), &s),
                                Event::Read { number, early } => {
                                    if let Some(row) = rows[usize::from(early)] {
                                        read(row, number, s);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    let signal = |at: usize| {
        let sums = &sums[at * readouts..(at + 1) * readouts];
        let turned: Vec<Vec3> = sums.iter().zip(&cycle.frames).map(|(m, f)| turn(*m, *f)).collect();
        finish(p, &turned)
    };
    Ok((0..kept).map(signal).collect())
}

/// Accumulate in chunk order, independent of the number of threads. Reuse the
/// scratch space and a flat array of partial sums across chunks.
fn sum_chunks<S>(
    spins: usize,
    readouts: usize,
    scratch: impl Fn() -> S + Sync + Send,
    part: impl Fn(&mut S, usize, &mut [Vec3]) -> Result<(), Error> + Sync,
) -> Result<Vec<Vec3>, Error> {
    let chunks = spins.div_ceil(CHUNK);
    let mut sums = vec![[0.0; 3]; readouts];
    let mut add = |row: &[Vec3]| {
        for (a, b) in sums.iter_mut().flatten().zip(row.iter().flatten()) {
            *a += b;
        }
    };
    if rayon::current_num_threads() == 1 {
        let mut state = scratch();
        let mut row = vec![[0.0; 3]; readouts];
        for first in (0..spins).step_by(CHUNK) {
            row.fill([0.0; 3]);
            part(&mut state, first, &mut row)?;
            add(&row);
        }
    } else {
        let count = chunks.min(batch(readouts));
        let mut rows = vec![[0.0; 3]; count * readouts];
        for start in (0..chunks).step_by(count) {
            let rows = &mut rows[..(chunks - start).min(count) * readouts];
            rows.par_chunks_mut(readouts).enumerate().try_for_each_init(
                &scratch,
                |state, (i, row)| {
                    if start != 0 {
                        row.fill([0.0; 3]);
                    }
                    part(state, (start + i) * CHUNK, row)
                },
            )?;
            rows.chunks_exact(readouts).for_each(&mut add);
        }
    }
    Ok(sums)
}

pub fn simulate(p: &Program, t: &TwoPool, set: &Settings) -> Result<Signal, Error> {
    Prepared::for_settings(p, t, set).simulate_with(set, Quadrature::Uniform)
}

/// Evaluate a batch of `(TwoPool, Settings)` cells on Apple Silicon Metal GPU (`--features metal`)
/// using `vlab_metal::signal_batch_gpu` in single precision.
///
/// Requires finite `cycles` (no steady-state fixed-point search on GPU), Lorentzian/1-pool MT,
/// no motion/diffusion/lab-frame, and uniform spin counts across the batch.
pub fn simulate_batch_metal(
    p: &Program,
    cells: &[(&TwoPool, &Settings)],
) -> Result<Vec<Signal>, Error> {
    use vlab_metal::{GpuEventC, SignalBatchParamsC, SignalCellGpuC, signal_batch_gpu};
    if !vlab_metal::is_available() {
        return Err(
            Kind::Refused.error("build vlab with `--features metal` on macOS for Metal GPU signal")
        );
    }
    if cells.is_empty() {
        return Ok(Vec::new());
    }
    let first_set = cells[0].1;
    let spins = first_set.spins;
    let rounds = first_set.cycles.ok_or_else(|| {
        Kind::Usage.error("Metal signal batch requires explicit `cycles` (e.g. --cycles 10)")
    })?;
    if rounds == 0 {
        return Err(Kind::Usage.error("cycles must be at least 1"));
    }
    for &(pool, set) in cells {
        if set.spins != spins || set.cycles != Some(rounds) {
            return Err(Kind::Usage.error("all Metal signal batch cells must share spins & cycles"));
        }
        if set.lab_frame {
            return Err(Kind::Refused.error("Metal signal batch does not cover --lab-frame"));
        }
        if set.velocity != [0.0; 3] || set.diffusion != 0.0 {
            return Err(
                Kind::Refused.error("Metal signal batch does not cover velocity or diffusion")
            );
        }
        if pool.has_bound() && set.lineshape != mt::Lineshape::Lorentz {
            return Err(Kind::Refused.error(
                "Metal signal batch supports 1-pool and Lorentzian 2-pool MT; omit --metal",
            ));
        }
        if !matches!(set.spread, Spread::Same(0.0)) {
            return Err(Kind::Refused.error("Metal signal batch requires zero T2* spread"));
        }
    }

    let mut rf_b1: Vec<[f32; 2]> = Vec::new();
    let mut rf_grad_eddy: Vec<[f32; 4]> = Vec::new();
    let mut pulse_meta: Vec<(u32, u32, u32, f32, f32)> = Vec::with_capacity(p.pulses.len());
    for pulse in &p.pulses {
        let rf = &p.rf[pulse.rf];
        let rf_off = rf_b1.len() as u32;
        let rf_len = rf.b1.len() as u32;
        for &(bx, by) in &rf.b1 {
            rf_b1.push([bx as f32, by as f32]);
        }
        let grad_off1 = if pulse.offset.is_some() || pulse.b0_eddy.is_some() {
            let off1 = (rf_grad_eddy.len() + 1) as u32;
            for j in 0..rf.b1.len() {
                let g = pulse.offset.as_ref().map_or([0.0; 3], |v| v[j]);
                let e = pulse.b0_eddy.as_ref().map_or(0.0, |v| v[j]);
                rf_grad_eddy.push([g[0] as f32, g[1] as f32, g[2] as f32, e as f32]);
            }
            off1
        } else {
            0u32
        };
        pulse_meta.push((rf_off, rf_len, grad_off1, rf.dt as f32, pulse.carrier as f32));
    }

    let mut events: Vec<GpuEventC> = Vec::new();
    let mut readout_idx = 0u32;
    for op in &p.ops {
        match *op {
            Op::Free { t, moment, b0_phase, .. } => {
                events.push(GpuEventC {
                    kind: 0,
                    u0: 0,
                    u1: 0,
                    u2: 0,
                    a: [moment[0] as f32, moment[1] as f32, moment[2] as f32, t as f32],
                    b: [b0_phase as f32, 0.0, 0.0, 0.0],
                });
            }
            Op::Pulse { index, sin, cos, rotated } => {
                let (rf_off, rf_len, grad_off1, dt, carrier) = pulse_meta[index];
                if rotated {
                    let off_rot = rf_b1.len() as u32;
                    for j in 0..(rf_len as usize) {
                        let [bx, by] = rf_b1[rf_off as usize + j];
                        let (bx64, by64) = (f64::from(bx), f64::from(by));
                        rf_b1.push([
                            (bx64 * cos - by64 * sin) as f32,
                            (bx64 * sin + by64 * cos) as f32,
                        ]);
                    }
                    events.push(GpuEventC {
                        kind: 1,
                        u0: off_rot,
                        u1: rf_len,
                        u2: grad_off1,
                        a: [dt, carrier, 0.0, 0.0],
                        b: [0.0; 4],
                    });
                } else {
                    events.push(GpuEventC {
                        kind: 1,
                        u0: rf_off,
                        u1: rf_len,
                        u2: grad_off1,
                        a: [dt, carrier, 0.0, 0.0],
                        b: [0.0; 4],
                    });
                }
            }
            Op::Read => {
                // Capture raw `[Mx, -My, Mz]` on GPU (cos_rx=1, sin_rx=0), then apply `finish()`
                // on CPU so receiver demodulation and sign convention match `signal::simulate` identically.
                events.push(GpuEventC {
                    kind: 2,
                    u0: readout_idx,
                    u1: 0,
                    u2: 0,
                    a: [1.0, 0.0, 0.0, 0.0],
                    b: [0.0; 4],
                });
                readout_idx += 1;
            }
        }
    }

    let step = steps(spins, first_set.lattice);
    let spin_offsets: Vec<[f32; 4]> = (0..spins)
        .map(|k| {
            let pos = position(k, spins, &step, &p.region);
            [pos[0] as f32, pos[1] as f32, pos[2] as f32, 0.0]
        })
        .collect();

    let gpu_cells: Vec<SignalCellGpuC> = cells
        .iter()
        .map(|&(pool, set)| {
            let has_b = pool.has_bound();
            let inv_t1 = pool.r1_water;
            let inv_t2 = 1.0 / pool.t2_water;
            let (fb, kbw, r1b, t2b) = if has_b {
                (pool.bound_fraction, pool.k_bound_to_water, pool.r1_bound, pool.t2_bound)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            SignalCellGpuC {
                relax_b1_b0: [inv_t1 as f32, inv_t2 as f32, set.b1 as f32, set.b0 as f32],
                mt_params: [fb as f32, kbw as f32, r1b as f32, t2b as f32],
            }
        })
        .collect();

    let params = SignalBatchParamsC {
        n_cells: gpu_cells.len() as u32,
        spins_per_cell: spins as u32,
        n_events: events.len() as u32,
        n_readouts: readout_idx,
        rounds: rounds as u32,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
    };
    let raw = signal_batch_gpu(&params, &gpu_cells, &spin_offsets, &events, &rf_b1, &rf_grad_eddy)?;
    let nr = readout_idx as usize;
    let mut out = Vec::with_capacity(cells.len());
    for (ci, &(_, set)) in cells.iter().enumerate() {
        let sums: Vec<Vec3> = (0..nr)
            .map(|r| {
                let v = raw[ci * nr + r];
                // Kernel computes `sy = m.x * sin_rx - m.y * cos_rx`, so at (1, 0) `v[1] == -My`.
                [v[0], -v[1], v[2]]
            })
            .collect();
        let sig = if set.demodulate {
            finish(p, &sums)
        } else {
            Signal {
                transverse: sums.iter().map(|m| (m[0] * p.voxels, m[1] * p.voxels)).collect(),
                longitudinal: sums.iter().map(|m| m[2]).collect(),
            }
        };
        out.push(sig);
    }
    Ok(out)
}

/// Takes off the receiver phase. One constant phase for the whole file remains free; it is chosen
/// such that the first readout counts as positive if it comes from upright magnetisation.
/// An excitation with phase f turns upright magnetisation to f + 90 degrees.
fn finish(p: &Program, sums: &[Vec3]) -> Signal {
    let reference = p.readouts[0].phase - p.excitation - PI / 2.0;
    let transverse = p
        .readouts
        .iter()
        .zip(sums)
        .map(|(read, m)| {
            let m = turn(*m, (reference - read.phase).sin_cos());
            (m[0] * p.voxels, m[1] * p.voxels)
        })
        .collect();
    Signal { transverse, longitudinal: sums.iter().map(|m| m[2]).collect() }
}
