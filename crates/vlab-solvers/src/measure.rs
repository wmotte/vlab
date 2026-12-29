//! The signal of a tissue, with a check that it does not depend on how it was worked out.
//!
//! `signal::simulate` gives what one set of spins gives. Two things come on top of that.
//!
//! - **The spread of frequencies behind T2\*.** An echo whose magnetisation was all dephased for the
//!   same time loses one factor. Other magnetisation does not, and neither does a pulse act the same
//!   on every frequency. So the sequence is run at some six frequencies; what deviates from that
//!   factor is added, weighted by how many spins have that frequency. If that is more than a little,
//!   every spin gets a frequency of its own, as a few cannot follow what happens in between.
//! - **Frequencies a cycle apart.** Magnetisation that lasts from one cycle into the next makes the
//!   signal depend on the frequency with a period of one over the cycle. The few frequencies above
//!   cannot see that, and may even all fall on the same point of that period. So the signal is also
//!   worked out at shifts of an eighth of that period; if it changes there, every spin gets a
//!   frequency of its own.
//! - **A second opinion.** Everything is done again with other places and other frequencies. If the
//!   two disagree, there are more spins, until two runs agree. If they never do, there is no answer.
//!   The first tries take 256 and 512 spins; there the places must agree ten times as well.

use crate::signal::{Lattice, Prepared, Program, Quadrature, Settings, Signal, Spread, blind};
use rayon::prelude::*;
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::tissue::Tissue;

/// Largest difference between two runs, as a fraction of the echo or of a tenth of the largest one.
pub const AGREEMENT: f64 = 0.01;
/// A spatial harmonic can alias with a different part of the frequency distribution at
/// each size. A larger discrepancy at 65536 does not predict the next pair of lattices.
const INTERMEDIATE: usize = 131072;
pub const LARGER: [usize; 8] =
    [4096, 16384, 65536, INTERMEDIATE, 262144, 1048576, 2097152, 4194304];
/// Numbers of spins to try before `Settings::spins`. Most sequences need no more.
pub const SMALL: [usize; 2] = [256, 512];
/// Largest difference between two of these small lattices at a single frequency, where only the
/// places of the spins count. Few spins agree by chance more often: at 128 spins two lattices once
/// were 0.3% apart and both 5.8% off. The two sets of frequencies differ by some 0.3% in tissue
/// whatever the number of spins, so that part keeps the usual limit.
const PLACES: f64 = AGREEMENT / 10.0;
/// Step and number of the frequencies at which the spread is sampled, see `nodes`.
const STEP: f64 = 2.5;
const NODES: i32 = 3;
/// Two sets of a few frequencies can be wrong in the same way by chance, if far frequencies turn
/// many times. So they only count if all that each of them adds, whatever the sign, is this little.
pub const LITTLE: f64 = 0.02;
/// Shifts, in parts of one over the cycle, at which the signal must follow one factor per echo.
const PROBES: i32 = 8;

type Transverse = Vec<(f64, f64)>;

pub struct Measured {
    /// Signal with T2* included, relative to the water of the tissue.
    pub signal: Signal,
    pub spins: usize,
    /// Every spin had its own frequency, instead of all spins at a few frequencies.
    pub own_frequencies: bool,
    /// Difference with the second run; `None` if there was none.
    pub difference: Option<f64>,
    /// The transverse signal of the first run minus that of the second. The difference between two
    /// tissues is only known to within the difference between their gaps.
    pub gap: Option<Vec<(f64, f64)>>,
    /// The answer comes from one line of frequencies for all offsets, see `line`.
    pub line: bool,
    /// Largest number of phase combinations integrated analytically for moving spins.
    /// With paired walks `spins` counts position-frequency pairs for each sign.
    /// Otherwise it counts samples in one grid, including a single common offset.
    pub phase_histories: Option<usize>,
    /// A separate spatial change of variables determined the refined equilibrium signal.
    pub folded: bool,
    /// Number of spatial samples per frequency, counting both signs of a paired walk.
    pub positions_per_frequency: usize,
}

pub fn minus(a: &Signal, b: &Signal) -> Vec<(f64, f64)> {
    a.transverse.iter().zip(&b.transverse).map(|(a, b)| (a.0 - b.0, a.1 - b.1)).collect()
}

pub fn difference(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    if a.iter().chain(b.iter()).any(|v| !(v.0.is_finite() && v.1.is_finite())) {
        return f64::NAN;
    }
    let size = |v: &(f64, f64)| v.0.hypot(v.1);
    let floor = a.iter().map(size).fold(1e-6, f64::max) * 0.1;
    let one =
        |(a, b): (&(f64, f64), &(f64, f64))| (a.0 - b.0).hypot(a.1 - b.1) / size(a).max(floor);
    a.iter().zip(b).map(one).fold(0.0, f64::max)
}

/// The frequencies of two runs lie halfway between each other, so together they are more accurate.
pub fn mean(mut a: Signal, b: &Signal) -> Signal {
    for (a, b) in a.transverse.iter_mut().zip(&b.transverse) {
        *a = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    }
    for (a, b) in a.longitudinal.iter_mut().zip(&b.longitudinal) {
        *a = (*a + b) / 2.0;
    }
    a
}

/// A separate spatial integral for difficult raw samples. Require agreement of
/// three lattices and of two successive resolutions on the same error scale.
fn spatial_refinement(
    prep: &Prepared,
    p: &Program,
    t: &Tissue,
    set: &Settings,
    rate: f64,
    rule: Quadrature,
) -> Result<Option<Measured>, Error> {
    let mut previous: Option<Signal> = None;
    for spins in [65536, 262144, 1048576, 2097152, 4194304] {
        if rule.shifts() > 1 && (spins == 65536 || spins * rule.shifts() > 1 << 26) {
            continue;
        }
        let grid = |lattice| Settings { spins, lattice, spread: Spread::Lorentz(rate), ..*set };
        if !prep.fits(&grid(Lattice::First)) {
            break;
        }
        let all = [Lattice::First, Lattice::Second, Lattice::Cross];
        if all.iter().any(|&l| blind(p, t.t2, spins, l, rule)) {
            previous = None;
            continue;
        }
        let run = |lattice| prep.simulate_with(&grid(lattice), rule);
        let a = run(Lattice::First)?;
        let b = run(Lattice::Second)?;
        let c = run(Lattice::Cross)?;
        let mut found = difference(&a.transverse, &b.transverse);
        let d_ac = difference(&a.transverse, &c.transverse);
        let d_bc = difference(&b.transverse, &c.transverse);
        if !(found.is_finite() && d_ac.is_finite() && d_bc.is_finite()) {
            previous = None;
            continue;
        }
        found = found.max(d_ac).max(d_bc);
        let gap = minus(&a, &b);
        let signal = mean(a, &b);
        if let Some(coarse) = &previous {
            let d_prev = difference(&signal.transverse, &coarse.transverse);
            if !d_prev.is_finite() {
                previous = None;
                continue;
            }
            found = found.max(d_prev);
            if found <= AGREEMENT {
                return Ok(Some(Measured {
                    signal,
                    spins,
                    own_frequencies: true,
                    gap: Some(gap),
                    difference: Some(found),
                    line: false,
                    phase_histories: None,
                    folded: rule == Quadrature::Folded,
                    positions_per_frequency: rule.shifts(),
                }));
            }
        }
        previous = Some(signal);
    }
    Ok(None)
}

/// Frequencies at which the spread is sampled, in units of `rate` / 2 pi, with their weights. The
/// places are even in s with f = sinh(s), so that the far tails count as well: this is the trapezium
/// rule, which converges very fast here. The outermost places also stand for all that lies beyond
/// them. The two sets lie halfway between each other, and their mean is far better than either.
///
/// Only what deviates from one factor per echo is sampled. Where that deviation sets in smoothly,
/// beyond three times the width, its mean is off by 1%.
fn nodes(set: Lattice) -> Vec<(f64, f64)> {
    let (n, step) = (NODES, STEP);
    let places: Vec<f64> = match set {
        Lattice::First | Lattice::Cross => (-n..=n).map(|i| step * f64::from(i)).collect(),
        Lattice::Second => (-n..n).map(|i| step * (f64::from(i) + 0.5)).collect(),
    };
    let below = |s: f64| s.sinh().atan() / PI + 0.5;
    let last = places.len() - 1;
    let tail = below(places[0] - step / 2.0);
    let weight = |i, s: f64| step / PI / s.cosh() + if i == 0 || i == last { tail } else { 0.0 };
    places.iter().enumerate().map(|(i, &s)| (s.sinh(), weight(i, s))).collect()
}

/// With `spins` the number is fixed and nothing is checked.
pub fn measure(
    p: &Program,
    t: &Tissue,
    set: &Settings,
    spins: Option<usize>,
) -> Result<Measured, Error> {
    measure_prepared(&Prepared::for_settings(p, &t.pools, set), p, t, set, spins)
}

/// Same as `measure`, with the relaxation steps of `p` and `t` worked out once. The pulse tables
/// are made anew for every run: the two lattices have different places. A pulse under a constant
/// gradient along one axis is the exception: its table is kept per lattice (`signal::Kept`).
pub fn measure_prepared(
    prep: &Prepared,
    p: &Program,
    t: &Tissue,
    set: &Settings,
    spins: Option<usize>,
) -> Result<Measured, Error> {
    let found = attempt(prep, p, t, set, spins, false)?;
    Ok(found.expect("only a first look ends without an answer"))
}

/// The answer of `measure_prepared` if a few frequencies settle it, which costs little. `None` if
/// every spin needs a frequency of its own, or more spins.
pub fn first_look(
    prep: &Prepared,
    p: &Program,
    t: &Tissue,
    set: &Settings,
) -> Result<Option<Measured>, Error> {
    attempt(prep, p, t, set, None, true)
}

fn size(v: &(f64, f64)) -> f64 {
    v.0.hypot(v.1)
}

/// How far `other`, at `shift` Hz, lies from the centre frequency `one` at an echo that was
/// dephased for `time`. A spin above the centre frequency runs ahead by 2 pi times its offset times
/// that time, so the echo on resonance is turned forward to compare.
fn deviation(one: (f64, f64), other: (f64, f64), shift: f64, time: f64) -> (f64, f64) {
    let (sin, cos) = (2.0 * PI * shift * time).sin_cos();
    (other.0 - (one.0 * cos - one.1 * sin), other.1 - (one.0 * sin + one.1 * cos))
}

/// The signal of one lattice, from a few frequencies.
struct Estimate {
    signal: Signal,
    /// How much the frequencies add to one factor per echo, all counted as positive.
    added: f64,
    /// The transverse signal at the centre frequency alone.
    centre: Transverse,
}

/// One tissue in one field, tried with ever more spins.
struct Trial<'a> {
    prep: &'a Prepared<'a>,
    p: &'a Program,
    t2: f64,
    set: &'a Settings,
    /// The spread of frequencies inside a voxel, on top of T2.
    rate: f64,
    /// Spins that neither flow nor diffuse, with a spread of frequencies.
    stationary: bool,
    /// Whether the number of spins is given.
    fixed: bool,
    /// Whether a third spatial lattice checks the first two.
    cross: bool,
}

impl Trial<'_> {
    /// The positions can alias with the frequencies even at a single echo.
    /// Resolve the tails on every larger pair. Keep fixed-spin calls unchanged.
    fn rule(&self, spins: usize) -> Quadrature {
        if !self.fixed && self.stationary && spins >= 65536 {
            Quadrature::Tails
        } else {
            Quadrature::Uniform
        }
    }

    fn settings(&self, spins: usize, lattice: Lattice, spread: Spread) -> Settings {
        Settings { spins, lattice, spread, ..*self.set }
    }

    /// All spins at one frequency.
    fn at(&self, spins: usize, lattice: Lattice, shift: f64) -> Result<Signal, Error> {
        let set = self.settings(spins, lattice, Spread::Same(shift));
        self.prep.simulate_with(&set, Quadrature::Uniform)
    }

    /// Without a spread, all spins share one map per pulse, or a table along the gradient.
    fn spread(&self) -> Spread {
        if self.rate > 0.0 { Spread::Lorentz(self.rate) } else { Spread::Same(0.0) }
    }

    /// Every spin at a frequency of its own.
    fn own(&self, spins: usize, lattice: Lattice) -> Result<Signal, Error> {
        if self.rate > 0.0 {
            let set = self.settings(spins, lattice, self.spread());
            self.prep.simulate_with(&set, self.rule(spins))
        } else {
            self.at(spins, lattice, 0.0)
        }
    }

    /// The signals at some shifts, each with its weight.
    fn at_shifts(
        &self,
        spins: usize,
        lattice: Lattice,
        shifts: Vec<(f64, f64)>,
    ) -> Result<Vec<(f64, f64, Signal)>, Error> {
        shifts
            .into_par_iter()
            .map(|(shift, weight)| Ok((shift, weight, self.at(spins, lattice, shift)?)))
            .collect()
    }

    fn estimate(&self, spins: usize, lattice: Lattice) -> Result<Estimate, Error> {
        let one = self.at(spins, lattice, 0.0)?;
        if self.rate == 0.0 {
            let centre = one.transverse.clone();
            return Ok(Estimate { signal: one, added: 0.0, centre });
        }
        let readouts = &self.p.readouts;
        let mut sum = one.clone();
        for (m, r) in sum.transverse.iter_mut().zip(readouts) {
            let f = (-self.rate * r.dephasing_time.abs()).exp();
            *m = (m.0 * f, m.1 * f);
        }
        let mut added = vec![0.0; readouts.len()];
        let shifts = (nodes(lattice).into_iter())
            .filter(|(f, _)| *f != 0.0)
            .map(|(f, weight)| (f * self.rate / (2.0 * PI), weight))
            .collect();
        for (shift, weight, other) in self.at_shifts(spins, lattice, shifts)? {
            for (i, r) in readouts.iter().enumerate() {
                let (m, o) = (one.transverse[i], other.transverse[i]);
                let d = deviation(m, o, shift, r.dephasing_time);
                sum.transverse[i].0 += weight * d.0;
                sum.transverse[i].1 += weight * d.1;
                added[i] += weight * d.0.hypot(d.1);
                sum.longitudinal[i] += weight * (other.longitudinal[i] - one.longitudinal[i]);
            }
        }
        let floor = sum.transverse.iter().map(size).fold(1e-6, f64::max) * 0.1;
        let part = |(m, a): (&(f64, f64), &f64)| a / size(m).max(floor);
        let mut most = sum.transverse.iter().zip(&added).map(part).fold(0.0, f64::max);
        // The deviation at shifts within one period of the cycle, each counted in full. The nodes
        // lie much further apart than that period whenever a cycle is short against T2*.
        // The probes can only raise the maximum. Once it exceeds LITTLE the
        // estimate is discarded and each spin gets its own frequency anyway.
        if lattice == Lattice::First && most <= LITTLE {
            for (shift, weight, other) in self.at_shifts(spins, lattice, self.probes())? {
                for (i, r) in readouts.iter().enumerate() {
                    let (m, o) = (one.transverse[i], other.transverse[i]);
                    let d = deviation(m, o, shift, r.dephasing_time);
                    most = most.max(weight * d.0.hypot(d.1) / size(&sum.transverse[i]).max(floor));
                }
            }
        }
        Ok(Estimate { signal: sum, added: most, centre: one.transverse })
    }

    /// Shifts at which the signal must follow one factor per echo.
    fn probes(&self) -> Vec<(f64, f64)> {
        let period = self.p.period();
        let gamma = self.rate / (2.0 * PI);
        let mut shifts: Vec<(f64, f64)> =
            (1..PROBES).map(|j| (f64::from(j) / f64::from(PROBES) / period, 1.0)).collect();
        // In long cycles containing a faster echo train (e.g. prepared bSSFP or TSE), 1/TR
        // lies well below the train's spectral period 1/tp. Also probe fractions of 1/tp,
        // weighted by the Lorentzian density so intra-train banding is caught without
        // triggering on negligible far-off-resonance wings.
        if let Some(tp) = self.p.train_period() {
            for j in 1..PROBES {
                let shift = f64::from(j) / f64::from(PROBES) / tp;
                let rel = shift / gamma.max(1e-12);
                let weight = 1.0 / (1.0 + rel * rel);
                if weight >= 0.5 * LITTLE {
                    shifts.push((shift, weight));
                }
            }
        }
        shifts
    }

    /// Two lattices that both miss a dephasing agree on a wrong answer: those are passed over.
    fn sees(&self, spins: usize, grid: Quadrature) -> bool {
        let sees = |lattice| !blind(self.p, self.t2, spins, lattice, grid);
        sees(Lattice::First) && sees(Lattice::Second) && (!self.cross || sees(Lattice::Cross))
    }

    fn checks_tails(&self, spins: usize) -> bool {
        self.stationary && spins == 16384 && self.p.spatial_moment()
    }

    /// The mean of two lattices, and the largest difference between those and the ones that check
    /// them.
    fn settled(
        &self,
        a: Signal,
        b: &Signal,
        spins: usize,
        own_frequencies: bool,
    ) -> Result<(f64, Measured), Error> {
        let mut found = difference(&a.transverse, &b.transverse);
        let apart = |found: f64, c: &Signal| {
            found
                .max(difference(&a.transverse, &c.transverse))
                .max(difference(&b.transverse, &c.transverse))
        };
        if self.cross && found <= AGREEMENT {
            // Integrate the pulse profile and free evolution on a third spatial lattice. Its result
            // checks both estimates but does not change the quadrature weights of their mean.
            let c = if own_frequencies {
                self.own(spins, Lattice::Cross)?
            } else {
                let c = self.estimate(spins, Lattice::Cross)?;
                if c.added > LITTLE {
                    found = found.max(c.added);
                }
                c.signal
            };
            found = apart(found, &c);
        }
        // Trials 907 and 5692: the two uniform grids agreed within 0.6% but
        // both missed the echo. Change the frequency rule and the spatial
        // lattice together before accepting the first pair. The two original
        // grids still provide the mean and the signed gap.
        if found <= AGREEMENT && own_frequencies && self.checks_tails(spins) {
            let set = self.settings(spins, Lattice::Cross, Spread::Lorentz(self.rate));
            found = apart(found, &self.prep.simulate_with(&set, Quadrature::Tails)?);
        }
        let gap = Some(minus(&a, b));
        let difference = Some(found);
        let signal = mean(a, b);
        Ok((found, Measured { difference, gap, ..unchecked(signal, spins, own_frequencies) }))
    }

    /// Without a check: a few frequencies if those add little, otherwise one for every spin.
    fn with_fixed_spins(&self, spins: usize, resolve: bool) -> Result<Measured, Error> {
        if !resolve {
            let few = self.estimate(spins, Lattice::First)?;
            if few.added <= LITTLE {
                return Ok(unchecked(few.signal, spins, false));
            }
        }
        Ok(unchecked(self.own(spins, Lattice::First)?, spins, true))
    }

    /// A few frequencies for all spins. Tried whatever `set.from` says. Otherwise the answer for
    /// one field would depend on which other fields are asked for in the same call.
    fn with_few_frequencies(&self) -> Result<Option<Measured>, Error> {
        let small = SMALL.into_iter().filter(|&n| n < self.set.spins);
        for spins in small.chain([self.set.spins]) {
            if !self.sees(spins, Quadrature::Uniform) {
                continue;
            }
            let a = self.estimate(spins, Lattice::First)?;
            // Either set alone can fall in a dip of the deviation, so both must add little.
            if a.added > LITTLE {
                // More spins at the same few frequencies will not change that, unless it is close.
                if a.added > 2.0 * LITTLE {
                    break;
                }
                continue;
            }
            let b = self.estimate(spins, Lattice::Second)?;
            let few = spins < self.set.spins;
            if b.added > LITTLE || (few && difference(&a.centre, &b.centre) > PLACES) {
                continue;
            }
            let (found, m) = self.settled(a.signal, &b.signal, spins, false)?;
            if found <= AGREEMENT {
                return Ok(Some(m));
            }
        }
        Ok(None)
    }
}

/// The signal of one run, without a second opinion.
fn unchecked(signal: Signal, spins: usize, own_frequencies: bool) -> Measured {
    Measured {
        signal,
        spins,
        own_frequencies,
        difference: None,
        gap: None,
        line: false,
        phase_histories: None,
        folded: false,
        positions_per_frequency: 1,
    }
}

fn attempt(
    prep: &Prepared,
    p: &Program,
    t: &Tissue,
    set: &Settings,
    spins: Option<usize>,
    look: bool,
) -> Result<Option<Measured>, Error> {
    if !(t.t2.is_finite() && t.t2 > 0.0 && t.t2star.is_finite() && t.t2star > 0.0) {
        return Err(Kind::Usage.error("tissue T2 and T2* must be positive and finite"));
    }
    let rate = (1.0 / t.t2star - 1.0 / t.t2).max(0.0);
    let at_rest = set.velocity == [0.0; 3] && set.diffusion == 0.0;
    if spins.is_none()
        && !at_rest
        && let Some(measured) = prep.histories(set, rate)
    {
        return measured.map(Some);
    }
    let stationary = rate > 0.0 && at_rest;
    // Two spatial lattices missed a sample by 2.28% without frequency spread (8448)
    // and by 2.29% with a single net moment and Lorentzian frequencies (134/2566).
    let cross = p.cross_check() || (at_rest && p.spatial_moment());
    let trial = Trial { prep, p, t2: t.t2, set, rate, stationary, fixed: spins.is_some(), cross };
    let resolve = set.resolve_frequencies && rate > 0.0;
    if let Some(spins) = spins {
        return trial.with_fixed_spins(spins, resolve).map(Some);
    }
    if !resolve && let Some(measured) = trial.with_few_frequencies()? {
        return Ok(Some(measured));
    }
    if look {
        return Ok(None);
    }
    // Trials 3681 and 8288 had two spatial phases. The first pair missed
    // the same echo even with a single frequency or at 65536 spins.
    let multiple = at_rest && p.multiple_moments();
    let (one, two) = (Lattice::First, Lattice::Second);
    // With as many frequencies as spins, it takes more of them than for the places alone.
    let (mut last, mut tried) = (f64::INFINITY, 0);
    let mut limit = "";
    let end = if set.refine { LARGER.len() } else { LARGER.len() - 2 };
    let ladder = &LARGER[usize::from(rate > 0.0)..end];
    // A neighbour that needed many spins: start just there, unless that is already the top.
    let from = if resolve { set.from.max(65536) } else { set.from };
    let skip = ladder.iter().take_while(|&&n| n < from).count().min(ladder.len() - 1);
    let always = if stationary { INTERMEDIATE } else { 65536 };
    let mut previous = f64::INFINITY;
    let mut passed = 0;
    for &spins in &ladder[skip..] {
        if spins == 2097152
            && tried == 1048576
            && stationary
            && set.cycles.is_none()
            && let Some(measured) = spatial_refinement(prep, p, t, set, rate, Quadrature::Folded)?
        {
            return Ok(Some(measured));
        }
        if spins == INTERMEDIATE && !stationary {
            continue;
        }
        if !trial.sees(spins, trial.rule(spins))
            || (trial.checks_tails(spins)
                && blind(p, t.t2, spins, Lattice::Cross, Quadrature::Tails))
        {
            passed = spins;
            continue;
        }
        // Stop before a run that would take more memory than allowed, rather than be refused.
        let of = |lattice| trial.settings(spins, lattice, trial.spread());
        let need = prep.run_bytes(&of(one)).max(prep.run_bytes(&of(two)));
        if set.refine && tried > 0 && stationary && !prep.fits(&of(one)) {
            limit = "; more would exceed the pulse or memory budget";
            break;
        }
        if tried > 0 && need > set.max_bytes {
            limit = "; more would take more memory than allowed";
            break;
        }
        let (found, m) =
            trial.settled(trial.own(spins, one)?, &trial.own(spins, two)?, spins, rate > 0.0)?;
        if found <= AGREEMENT {
            return Ok(Some(m));
        }
        (last, tried) = (found, spins);
        // Keep the original comparison between 65536 and 262144. An unsuccessful
        // intermediate pair must not cut off a previously converging refinement.
        if spins != INTERMEDIATE {
            // With several spatial phases a temporarily larger difference
            // need not persist (trial 3681 fell from 4.9% to 0.19%).
            if !set.refine && !multiple && spins >= always && found >= previous {
                break;
            }
            previous = found;
        }
    }
    if set.refine
        && stationary
        && multiple
        && set.cycles.is_none()
        && let Some(axis) = p.only_rf_axis()
        && let Some(measured) =
            spatial_refinement(prep, p, t, set, rate, Quadrature::Shifted(axis))?
    {
        return Ok(Some(measured));
    }
    if set.refine
        && stationary
        && set.cycles.is_none()
        && p.spatial_moment()
        && p.nonselective()
        && let Some(measured) = spatial_refinement(prep, p, t, set, rate, Quadrature::Translated)?
    {
        return Ok(Some(measured));
    }
    if tried == 0 {
        return Err(Kind::Unsettled.error(format!(
            "the gradients put the spins of every lattice up to {passed} back in phase, where they \
             should spread them out"
        )));
    }
    Err(Kind::Unsettled.error(format!(
        "the signal still depends on the places of the spins: {:.1}% between two runs of {} \
         spins{limit}",
        last * 100.0,
        tried
    )))
}
