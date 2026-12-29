//! All offsets of the main field at one transmit field, from one line of frequencies.
//!
//! A voxel that lies `b0` Hz off and a spin that runs `b0` Hz ahead inside a voxel are the same to
//! the calculation. With S(f) the signal of a voxel in which every spin has frequency f, the signal
//! at any `b0` is the mean of S over the Lorentz line around `b0`, with half width 1 / (2 pi T2').
//! `measure` works that mean out anew at every offset, with a frequency per spin. Here S is laid
//! down once, and every offset is a weighted sum of the same numbers.
//!
//! - **Phase.** An echo turns by 2 pi f times the time it has been dephasing. That turn is taken off
//!   before S is interpolated and put back inside the weights, which integrate line, turn and
//!   interpolant together. Only what the pulses and earlier cycles add must be smooth.
//! - **Frequencies.** They lie densely around every requested offset and ever wider away from it,
//!   where the line weighs little. The step is halved until the outcome stays the same. No step is
//!   a simple fraction of a hertz: a signal that repeats per hertz would else look constant.
//! - **A second opinion.** Everything is done on two lattices of places, each with frequencies of its
//!   own, and on a third one where `measure` asks for it too.
//! - **What a line cannot see.** Magnetisation that lasts into the next cycle makes S periodic in one
//!   over the cycle, far finer than any step here. S is therefore also worked out within one such
//!   period. If it does not follow the line there, there is no answer from the line.
//!
//! An offset without an answer is left to `measure`.

use crate::{
    measure::{AGREEMENT, LARGER, LITTLE, Measured, difference, mean},
    signal::{Lattice, Prepared, Program, Quadrature, Settings, Signal, Spread, blind},
};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
};
use vlab_primitives::error::Error;
use vlab_primitives::tissue::Tissue;

/// Below this difference an outcome is not refined further. It is stricter than `AGREEMENT`,
/// because a lesion differs little from the tissue around it and more frequencies cost little.
const CLOSE: f64 = 0.002;
/// Widest step around an offset, in Hz, per lattice.
const STEPS: [f64; 3] = [4.236_067_977, 3.316_624_790, 3.741_657_387];
const HALVINGS: i32 = 5;
/// Near a fluid null the echoes can cancel to a few parts per million. The frequency integral
/// then needs smaller steps even when many more spatial points give the same answer.
const REFINED_HALVINGS: i32 = 9;
/// How many half widths the line of frequencies reaches beyond the outermost offsets, per lattice.
/// Two pulses that nearly cancel leave a signal that rests on the far tails: with 4000 on both
/// lattices it was off by 1.8%, and they agreed. The reach differs, so that this now shows.
const REACH: [f64; 3] = [262_144.0, 65_536.0, 131_072.0];
/// Most spins times frequencies on one lattice.
const MOST: usize = 1 << 25;
/// Offsets at which, and parts of one over the cycle in which, the line is compared with S itself.
const PLACES: usize = 5;
const PARTS: i32 = 8;
/// Runs of a first look at one offset, for `pays_off`.
const LOOK_RUNS: usize = 28;
/// Work of an offset at which every spin gets its own frequency, in spins times runs of a line. In
/// the reference sequences it lies between 0.13 and 1.2 million; this is halfway on a log scale.
const OWN_WORK: usize = 384 << 10;

type C = (f64, f64);

fn times(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn turn(turns: f64) -> C {
    let (s, c) = (TAU * turns).sin_cos();
    (c, s)
}

/// Six-point Gauss-Legendre rule on -1..1.
const GAUSS: [(f64, f64); 6] = [
    (-0.932_469_514_203_152, 0.171_324_492_379_170_35),
    (-0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (-0.238_619_186_083_196_9, 0.467_913_934_572_691),
    (0.238_619_186_083_196_9, 0.467_913_934_572_691),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_35),
];

/// The four nodes around interval `j`, and the cubic Lagrange polynomials of those nodes at `f`.
fn cubic(nodes: &[f64], j: usize, f: f64) -> (usize, [f64; 4]) {
    let first = j.saturating_sub(1).min(nodes.len() - 4);
    let x: [f64; 4] = std::array::from_fn(|i| nodes[first + i]);
    let basis = std::array::from_fn(|i| {
        (0..4).filter(|&k| k != i).map(|k| (f - x[k]) / (x[i] - x[k])).product()
    });
    (first, basis)
}

/// Weights `w` with which the sum of `w[i] D(nodes[i])` is the integral of `L(f - b0) D(f)
/// exp(2 pi i f time)`, for the Lorentz line L of half width `gamma`. It is cut evenly in s with
/// `f = b0 + gamma sinh s`, so that a line far narrower than the step is still followed.
fn weights(nodes: &[f64], b0: f64, gamma: f64, time: f64) -> Vec<C> {
    let mut w = vec![(0.0, 0.0); nodes.len()];
    let mut total = (0.0, 0.0);
    let s = |f: f64| ((f - b0) / gamma).asinh();
    for (j, ends) in nodes.windows(2).enumerate() {
        let (a, b) = (s(ends[0]), s(ends[1]));
        // Pieces of at most one in s, over which the line changes little, and of half a turn.
        let pieces = (b - a).ceil().max(1.0) as usize;
        let edge = |i: usize| match i {
            0 => ends[0],
            i if i == pieces => ends[1],
            i => b0 + gamma * (a + (b - a) * i as f64 / pieces as f64).sinh(),
        };
        for piece in 0..pieces {
            let (from, to) = (edge(piece), edge(piece + 1));
            let parts = (2.0 * (to - from) * time.abs()).ceil().max(1.0);
            let size = (to - from) / parts;
            for part in 0..parts as usize {
                for (x, g) in GAUSS {
                    let f = from + (part as f64 + 0.5 * (x + 1.0)) * size;
                    let off = (f - b0) / gamma;
                    let mass = 0.5 * g * size / (PI * gamma * (1.0 + off * off));
                    let (c, s) = turn(f * time);
                    let here = (mass * c, mass * s);
                    total = (total.0 + here.0, total.1 + here.1);
                    let (first, basis) = cubic(nodes, j, f);
                    for (w, b) in w[first..first + 4].iter_mut().zip(basis) {
                        *w = (w.0 + b * here.0, w.1 + b * here.1);
                    }
                }
            }
        }
    }
    // The whole integral of line and turn is known; what lies beyond the ends goes to them.
    let (c, s) = turn(b0 * time);
    let decay = (-TAU * gamma * time.abs()).exp();
    let rest = (0.5 * (decay * c - total.0), 0.5 * (decay * s - total.1));
    for i in [0, nodes.len() - 1] {
        w[i] = (w[i].0 + rest.0, w[i].1 + rest.1);
    }
    w
}

/// Distance to the nearest of `sorted`.
fn distance(sorted: &[f64], f: f64) -> f64 {
    let i = sorted.partition_point(|&v| v < f);
    let near = |v: Option<&f64>| v.map_or(f64::INFINITY, |v| (v - f).abs());
    near(sorted.get(i)).min(near(i.checked_sub(1).map(|i| &sorted[i])))
}

/// Signals of one lattice at its frequencies, with the turn of every echo taken off.
struct Line {
    nodes: Vec<f64>,
    signals: Vec<Signal>,
}

/// Times that the echoes have been dephasing, without repeats, and which one each echo has.
struct Times {
    distinct: Vec<f64>,
    of: Vec<usize>,
}

impl Times {
    fn new(p: &Program) -> Self {
        let mut distinct = vec![0.0]; // for the longitudinal part
        let mut known = BTreeMap::from([(0, 0)]);
        let of = (p.readouts.iter())
            .map(|r| {
                // A thousandth of a nanosecond turns nothing.
                let key = (r.dephasing_time * 1e12).round() as i64;
                *known.entry(key).or_insert_with(|| {
                    distinct.push(key as f64 * 1e-12);
                    distinct.len() - 1
                })
            })
            .collect();
        Times { distinct, of }
    }

    /// `m` without the turn that its echoes make at frequency `f`.
    fn still(&self, mut m: Signal, f: f64) -> Signal {
        for (v, &t) in m.transverse.iter_mut().zip(&self.of) {
            *v = times(*v, turn(-f * self.distinct[t]));
        }
        m
    }
}

impl Line {
    /// The mean over the Lorentz line around `b0`.
    fn at(&self, b0: f64, gamma: f64, t: &Times) -> Signal {
        let w: Vec<_> = t.distinct.iter().map(|&t| weights(&self.nodes, b0, gamma, t)).collect();
        let mut out = Signal {
            transverse: vec![(0.0, 0.0); t.of.len()],
            longitudinal: vec![0.0; t.of.len()],
        };
        for (i, m) in self.signals.iter().enumerate() {
            for ((sum, v), &time) in out.transverse.iter_mut().zip(&m.transverse).zip(&t.of) {
                let part = times(w[time][i], *v);
                *sum = (sum.0 + part.0, sum.1 + part.1);
            }
            for (sum, v) in out.longitudinal.iter_mut().zip(&m.longitudinal) {
                *sum += w[0][i].0 * v;
            }
        }
        out
    }

    /// The transverse signal at frequency `f` itself, without its turn.
    fn between(&self, f: f64) -> Vec<C> {
        let j = self.nodes.partition_point(|&n| n <= f).clamp(1, self.nodes.len() - 1) - 1;
        let (first, basis) = cubic(&self.nodes, j, f);
        (0..self.signals[0].transverse.len())
            .map(|r| {
                (basis.iter().zip(&self.signals[first..])).fold((0.0, 0.0), |sum, (b, m)| {
                    (sum.0 + b * m.transverse[r].0, sum.1 + b * m.transverse[r].1)
                })
            })
            .collect()
    }
}

/// Half width of the Lorentz line in Hz, if a line of frequencies can serve this tissue at all.
pub fn width(t: &Tissue, set: &Settings) -> Option<f64> {
    let gamma = (1.0 / t.t2star - 1.0 / t.t2) / TAU;
    // Without a spread there is nothing to share between the offsets.
    (gamma > 0.0 && set.velocity == [0.0; 3] && set.diffusion == 0.0).then_some(gamma)
}

fn lattices(p: &Program) -> Vec<Lattice> {
    let mut lattices = vec![Lattice::First, Lattice::Second];
    if p.cross_check() {
        lattices.push(Lattice::Cross);
    }
    lattices
}

/// Numbers of spins to try, without those that miss a dephasing.
fn ladder(p: &Program, t: &Tissue, set: &Settings, lattices: &[Lattice]) -> Vec<usize> {
    std::iter::once(set.spins)
        .chain(LARGER)
        .filter(|&n| n >= set.spins)
        .take(3)
        .filter(|&n| !lattices.iter().any(|&l| blind(p, t.t2, n, l, Quadrature::Uniform)))
        .collect()
}

/// How many offsets of a row get a first look before `pays_off` chooses.
pub const LOOKS: usize = 5;

/// Is one line for all of `b0` cheaper than the usual way? `open` of the `looks` offsets that had a
/// `measure::first_look` are not settled by it, and the rest of the row is taken to be alike. The
/// others took `spent` spins together.
/// Counts spins times runs, so the same question always gets the same answer.
pub fn pays_off(
    p: &Program,
    t: &Tissue,
    set: &Settings,
    b0: &[f64],
    looks: usize,
    open: usize,
    spent: usize,
) -> bool {
    if looks == 0 || looks >= b0.len() {
        return false;
    }
    let Some(gamma) = width(t, set) else { return false };
    let lattices = lattices(p);
    let Some(&spins) = ladder(p, t, set, &lattices).first() else { return false };
    let mut near = b0.to_vec();
    near.sort_by(f64::total_cmp);
    let nodes: usize = (lattices.iter().zip(STEPS).zip(REACH))
        .map(|((_, step), reach)| coarse(&near, gamma, step, reach).len())
        .sum();
    // Most lines settle after the step is halved once.
    let line = (2 * nodes + PLACES * PARTS as usize) * spins;
    let rest =
        (b0.len() - looks) * (LOOK_RUNS * (spent + set.spins * open) + OWN_WORK * open) / looks;
    OWN_WORK * open + rest > line
}

/// Step at frequency `f` before any halving: `step` at an offset, ever wider away from it.
fn widest(near: &[f64], gamma: f64, step: f64, f: f64) -> f64 {
    let slope = step / (8.0 * gamma).max(4.0 * step);
    step + slope * distance(near, f)
}

/// The first frequencies of a line around the sorted offsets `near`.
fn coarse(near: &[f64], gamma: f64, step: f64, reach: f64) -> Vec<f64> {
    let (Some(&low), Some(&high)) = (near.first(), near.last()) else { return vec![] };
    let reach = reach * gamma + step;
    let (mut new, mut f) = (vec![], low - reach);
    while f < high + reach || new.len() < 4 {
        new.push(f);
        let next = f + widest(near, gamma, step, f);
        if !(next > f && next.is_finite()) {
            break;
        }
        f = next;
    }
    new
}

/// The signal at every offset of `b0`, in Hz. `set.b0` is not used. `None` where the line gives no
/// answer that can be trusted, and for a moving voxel, a fixed number of spins being no option here.
pub fn measure_line(
    prep: &Prepared,
    p: &Program,
    t: &Tissue,
    set: &Settings,
    b0: &[f64],
) -> Vec<Option<Measured>> {
    let mut done: Vec<Option<Measured>> = b0.iter().map(|_| None).collect();
    let Some(gamma) = width(t, set) else { return done };
    let lattices = lattices(p);
    let echoes = Times::new(p);
    for spins in ladder(p, t, set, &lattices) {
        let grid = Settings { spins, ..*set };
        let run = |lattice, f: f64| {
            let spread = Spread::Same(0.0);
            let one = Settings { lattice, spread, b0: f, ..grid };
            prep.simulate_with(&one, Quadrature::Uniform).map(|m| echoes.still(m, f))
        };
        let line = climb(&run, &lattices, &grid, b0, gamma, &echoes, &mut done);
        // Only what this round settled: around earlier answers its frequencies lie far apart.
        let new = |m: &Option<Measured>| m.as_ref().is_some_and(|m| m.spins == spins);
        let settled = b0.iter().zip(&done).filter(|(_, m)| new(m)).map(|(&f, _)| f).collect();
        if !line.is_some_and(|line| follows(&run, &line, settled, p.period())) {
            // A refusal comes back from `measure`, with its reason.
            done.iter_mut().filter(|m| new(m)).for_each(|m| *m = None);
            break;
        }
        if done.iter().flatten().filter(|m| m.difference <= Some(CLOSE)).count() == b0.len() {
            break;
        }
    }
    done
}

/// Halves the step until every offset is settled, or more places are what it takes. Gives the line
/// of the first lattice.
fn climb(
    run: &(impl Fn(Lattice, f64) -> Result<Signal, Error> + Sync),
    lattices: &[Lattice],
    grid: &Settings,
    b0: &[f64],
    gamma: f64,
    echoes: &Times,
    done: &mut [Option<Measured>],
) -> Option<Line> {
    let spins = grid.spins;
    let halvings = if grid.refine { REFINED_HALVINGS } else { HALVINGS };
    let mut lines: Vec<Line> =
        lattices.iter().map(|_| Line { nodes: vec![], signals: vec![] }).collect();
    let close = |m: &Option<Measured>| m.as_ref().is_some_and(|m| m.difference <= Some(CLOSE));
    let mut before: BTreeMap<usize, Vec<Signal>> = BTreeMap::new();
    for halving in 0..=halvings {
        let open: Vec<usize> = (0..b0.len()).filter(|&i| !close(&done[i])).collect();
        let mut near: Vec<f64> = open.iter().map(|&i| b0[i]).collect();
        near.sort_by(f64::total_cmp);
        if near.is_empty() {
            break;
        }
        for (((line, &lattice), step), reach) in
            lines.iter_mut().zip(lattices).zip(STEPS).zip(REACH)
        {
            let new = if halving == 0 {
                coarse(&near, gamma, step, reach)
            } else {
                let fits = |middle| widest(&near, gamma, step, middle) / 2.0_f64.powi(halving);
                (line.nodes.windows(2))
                    .map(|ends| (ends[1] - ends[0], 0.5 * (ends[0] + ends[1])))
                    .filter(|&(gap, middle)| gap > 1.4 * fits(middle))
                    .map(|(_, middle)| middle)
                    .collect()
            };
            if (line.nodes.len() + new.len()).saturating_mul(spins) > MOST {
                return (halving > 0).then(|| lines.swap_remove(0));
            }
            let found: Vec<Signal> =
                new.par_iter().map(|&f| run(lattice, f)).collect::<Result<_, _>>().ok()?;
            let old = std::mem::take(&mut line.nodes).into_iter();
            let mut all: Vec<_> = old.zip(std::mem::take(&mut line.signals)).collect();
            all.extend(new.into_iter().zip(found));
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            (line.nodes, line.signals) = all.into_iter().unzip();
        }
        let now: Vec<Vec<Signal>> = (open.par_iter())
            .map(|&i| lines.iter().map(|line| line.at(b0[i], gamma, echoes)).collect())
            .collect();
        let mut places = true;
        for (&i, now) in open.iter().zip(&now) {
            let Some(before) = before.get(&i) else {
                places = false;
                continue;
            };
            let off = |a: &Signal, b: &Signal| difference(&a.transverse, &b.transverse);
            let step = now.iter().zip(before).map(|(a, b)| off(a, b)).fold(0.0, f64::max);
            let mut gap = off(&now[0], &now[1]);
            if let Some(cross) = now.get(2) {
                gap = gap.max(off(&now[0], cross)).max(off(&now[1], cross));
            }
            places &= step <= CLOSE;
            let found = step.max(gap);
            let best = done[i].as_ref().and_then(|m| m.difference).unwrap_or(AGREEMENT);
            if found <= best {
                let gap = Some(crate::measure::minus(&now[0], &now[1]));
                done[i] = Some(Measured {
                    signal: mean(now[0].clone(), &now[1]),
                    spins,
                    own_frequencies: true,
                    difference: Some(found),
                    gap,
                    line: true,
                    phase_histories: None,
                    folded: false,
                    positions_per_frequency: 1,
                });
            }
        }
        // The step no longer matters: what is still open needs more places.
        if places {
            break;
        }
        before = open.into_iter().zip(now).collect();
    }
    Some(lines.swap_remove(0))
}

/// Does the signal within one period of the cycle lie on the line?
fn follows(
    run: &(impl Fn(Lattice, f64) -> Result<Signal, Error> + Sync),
    line: &Line,
    mut settled: Vec<f64>,
    period: f64,
) -> bool {
    settled.sort_by(f64::total_cmp);
    let count = settled.len().min(PLACES);
    let probes: Vec<f64> = (0..count)
        .map(|i| settled[i * (settled.len() - 1) / (count - 1).max(1)])
        .flat_map(|f| (0..PARTS).map(move |j| f + f64::from(j) / f64::from(PARTS) / period))
        .collect();
    probes.par_iter().all(|&f| {
        run(Lattice::First, f).is_ok_and(|m| difference(&m.transverse, &line.between(f)) <= LITTLE)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_integrate_line_turn_and_a_smooth_response() {
        // 1 / (f + i a) has its only pole below the axis, so for a turn that closes above it the
        // mean over the line around b0 is the value at b0 + i gamma. The turn makes it decay.
        let a = 30.0;
        for (gamma, time) in [(0.1, 0.0), (0.5, 0.004), (2.0, 0.03), (12.0, 0.001)] {
            let mut nodes = vec![-60_000.0];
            while nodes[nodes.len() - 1] < 60_000.0 {
                let f: f64 = nodes[nodes.len() - 1];
                nodes.push(f + 1.0 + f.abs() / 40.0);
            }
            for b0 in [-20.0, 0.3, 7.0] {
                let w = weights(&nodes, b0, gamma, time);
                let value = |re: f64, im: f64| {
                    let size = re * re + im * im;
                    (a * re / size, -a * im / size)
                };
                let sum = nodes.iter().zip(&w).fold((0.0, 0.0), |sum, (&f, &w)| {
                    let v = times(w, value(f, a));
                    (sum.0 + v.0, sum.1 + v.1)
                });
                let (c, s) = turn(b0 * time);
                let decay = (-TAU * gamma * time).exp();
                let right = times((decay * c, decay * s), value(b0, a + gamma));
                let off = (sum.0 - right.0).hypot(sum.1 - right.1);
                assert!(off < 2e-5, "{gamma} {time} {b0}: {off}");
            }
        }
    }

    #[test]
    fn distance_is_to_the_nearest_offset() {
        assert_eq!(distance(&[-5.0, 1.0, 8.0], 3.0), 2.0);
        assert_eq!(distance(&[-5.0, 1.0, 8.0], -9.0), 4.0);
        assert_eq!(distance(&[2.0], 2.0), 0.0);
    }
}
