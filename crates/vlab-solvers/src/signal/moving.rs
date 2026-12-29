//! Moving-spin (velocity and Brownian diffusion random-walk) Monte-Carlo signal solver.

use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::Error;
use vlab_primitives::lanes::{LANES, Lanes, Num};
use vlab_primitives::mt::{self, PulseSteps};

use super::{
    CHUNK, Lattice, Model, Op, PI, Prepared, PulseTable, Quadrature, Settings, Signal, dot, finish,
    frequency, offsets, places, position, pulse_map, steps, sum_chunks, turn,
};

/// Normal numbers for the random walks of `LANES` spins: SplitMix64 and Box-Muller, so that a run
/// gives the same outcome on every machine and with any number of threads. Each spin has its own
/// stream, whichever spins go beside it.
pub(super) struct Walk {
    pub(super) state: [u64; LANES],
    spare: Option<Lanes>,
}

impl Walk {
    pub(super) fn new(spins: [usize; LANES], lattice: Lattice) -> Self {
        // The odd increment visits every low word once in 2^32 draws. Starting all
        // streams with low word zero keeps their first 2^32 draws disjoint. Using
        // the increment to space adjacent seeds made long walks share draws.
        let seed = |spin: usize| (((spin as u64) << 2) | lattice as u64) << 32;
        Walk { state: spins.map(seed), spare: None }
    }

    #[inline(always)]
    pub(super) fn uniform(&mut self) -> Lanes {
        Lanes(self.state.each_mut().map(|state| {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }))
    }

    /// Two independent normal numbers per spin.
    #[inline(always)]
    pub(super) fn pair(&mut self) -> (Lanes, Lanes) {
        let (u, v) = (self.uniform(), self.uniform());
        let (sin, cos) = v.sin_cos_turns();
        let size = (Lanes::splat(-2.0) * u.ln()).sqrt();
        (size * cos, size * sin)
    }

    #[inline(always)]
    pub(super) fn normal(&mut self) -> Lanes {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let (x, spare) = self.pair();
        self.spare = Some(spare);
        x
    }
}

/// The gradient during a pulse, for spins that diffuse.
struct Slope {
    /// Its direction, if that stays the same during the pulse. The phase of a spin then depends
    /// only on its walk in that direction.
    direction: Option<Vec3>,
    /// Its size per sample, with the sign along `direction`.
    size: Vec<f64>,
}

impl Slope {
    pub(super) fn new(g: &[Vec3]) -> Self {
        let norm = |g: &Vec3| dot(g, g).sqrt();
        let largest = g.iter().fold([0.0; 3], |a, b| if norm(b) > norm(&a) { *b } else { a });
        let unit = largest.map(|v| v / norm(&largest));
        let size: Vec<f64> = g.iter().map(|g| dot(g, &unit)).collect();
        let off_axis = |(g, s): (&Vec3, &f64)| norm(&[0, 1, 2].map(|a| g[a] - s * unit[a]));
        let straight = g.iter().zip(&size).all(|x| off_axis(x) <= 1e-9 * norm(&largest));
        if straight {
            Slope { direction: Some(unit), size }
        } else {
            Slope { direction: None, size: g.iter().map(norm).collect() }
        }
    }
}

/// Like `run_model` for spins that move at `set.velocity`, and diffuse with `set.diffusion`, from
/// rest for `set.cycles` cycles; the last cycle is read. Without diffusion a spin is at its place
/// in the region when the last cycle starts: it came from upstream, and it keeps going, also out of
/// the region. A diffusing spin also takes a random walk from the start of the first cycle.
/// A free interval adds the phase of its first moment times the velocity, a pulse under a gradient
/// sees the spin where it is during each sample, and the readout takes off the phase of the place
/// where the spin is at that moment. What remains is 2 pi times the first moment about the readout,
/// `Readout::first_moment`, times the velocity: the sign of a spin above the centre frequency.
/// In a free interval the walk W ends at a normal displacement with variance 2 D t per axis, and
/// the gradient adds the phase of its integral of g W, which is normal too: variance 2 D times
/// `second_moment`, and covariance 2 D times the first moment with the displacement. A pulse moves
/// the spin in each integration step under a gradient, otherwise once at the end.
pub(super) fn run_moving<M: Model>(
    prep: &Prepared,
    set: &Settings,
    tables: &[PulseTable<M>],
) -> Result<Signal, Error> {
    let p = prep.program;
    // The gradients keep the sign of `bloch`, which mirrors the voxel (see `offsets`); so does the
    // velocity, and a spin that moves along a gradient turns like one above the centre frequency.
    let v = set.velocity.map(|x| -x);
    let (b0, spread) = offsets(set);
    let spins = places(set.spins, set.lattice);
    let lattice_steps = steps(spins, set.lattice);
    let (starts, period) = p.starts();
    let cycles = set.cycles.unwrap_or(1);
    let d = set.diffusion;
    let paths: Vec<Option<(mt::Path, Slope)>> = (p.pulses.iter())
        .map(|q| {
            let g = q.offset.as_ref()?;
            Some((
                PulseSteps::moving_with_lineshape(&prep.tissue, &p.rf[q.rf], prep.lineshape),
                Slope::new(g),
            ))
        })
        .collect();
    let all = Lanes::splat;
    let along = |k: &Vec3, r: &[Lanes; 3]| {
        all(k[2]).mul_add(r[2], all(k[1]).mul_add(r[1], all(k[0]) * r[0]))
    };
    // A moving spin reuses the same frequency-dependent maps in every cycle. Keep those of one group
    // of spins. A pulse under a gradient follows its changing position.
    let scratch = || vec![M::spread_map(&M::IDENTITY); tables.len()];
    let sums = sum_chunks(spins, p.readouts.len(), scratch, |maps, from, sums| {
        let end = (from + CHUNK).min(spins);
        for group in (from..end).step_by(LANES) {
            // Past `end` a lane repeats the last spin and adds nothing.
            let spin: [usize; LANES] = std::array::from_fn(|l| (group + l).min(end - 1));
            let real = (end - group).min(LANES);
            let r = spin.map(|n| position(n, spins, &lattice_steps, &p.region));
            let r = [0, 1, 2].map(|a| Lanes(r.map(|r| r[a])));
            let off = Lanes(spin.map(|n| {
                b0 + frequency(n, spins, &lattice_steps, set.lattice, spread, Quadrature::Uniform)
            }));
            for (index, (slot, tab)) in maps.iter_mut().zip(tables).enumerate() {
                match tab {
                    PulseTable::Shared(m) => *slot = M::spread_map(m),
                    PulseTable::PerAxis { axis, table } => {
                        let k = spin.map(|n| (n * lattice_steps[*axis]) % spins);
                        table.fill(&k, std::slice::from_mut(slot));
                    }
                    PulseTable::Slice { .. } => {
                        unreachable!("a moving spin needs its RF trajectory")
                    }
                    PulseTable::PerSpin if paths[index].is_none() => {
                        *slot = hard_map::<M>(prep, index, set.b1, off);
                    }
                    PulseTable::PerSpin => {}
                }
            }
            let mut s = M::spread_state(&M::REST);
            let mut walk = Walk::new(spin, set.lattice);
            // Where the random walks have taken the spins so far.
            let mut w = [all(0.0); 3];
            let place =
                |since: f64, w: &[Lanes; 3]| [0, 1, 2].map(|a| r[a] + all(v[a] * since) + w[a]);
            for number in 0..cycles {
                // Time since the start of the last cycle, when the spins are at `r`.
                let cycle = (number as f64 - (cycles - 1) as f64) * period;
                let mut read = 0;
                for ((op, step), &start) in p.ops.iter().zip(&prep.steps).zip(&starts) {
                    let since = cycle + start;
                    match *op {
                        Op::Free { t, moment, first, second, b0_phase } => {
                            let still = all(dot(&first, &v) - b0_phase) + off * all(t);
                            let mut phase = along(&moment, &place(since, &w)) + still;
                            if d > 0.0 && t > 0.0 {
                                for a in 0..3 {
                                    let end = all((2.0 * d * t).sqrt()) * walk.normal();
                                    let left = (second[a] - first[a] * first[a] / t).max(0.0);
                                    phase = phase
                                        + all(first[a] / t) * end
                                        + all((2.0 * d * left).sqrt()) * walk.normal();
                                    w[a] = w[a] + end;
                                }
                            }
                            let (sin, cos) = phase.sin_cos_turns();
                            let d = all(M::decay(step));
                            s = M::free_state(step, s, ((all(0.0) - sin) * d, cos * d));
                        }
                        Op::Pulse { index, sin, cos, rotated } => {
                            let rf = &p.rf[p.pulses[index].rf];
                            if rotated {
                                s = M::turn_state(s, (all(-sin), all(cos)));
                            }
                            if let (Some(g), Some((path, slope))) =
                                (&p.pulses[index].offset, &paths[index])
                            {
                                // Before the pulse, and since then along the gradient.
                                let (before, mut x) = (w, all(0.0));
                                let e = slope.direction.unwrap_or([0.0; 3]);
                                let (here, speed) =
                                    (along(&e, &place(since, &before)), dot(&e, &v));
                                // The mean place in this step of the walk, along the gradient or
                                // else independently on each axis (including its 3D Brownian bridge).
                                let (mut mean, mut means) = (all(0.0), w);
                                let offset = |i: usize, time: f64, step: Option<f64>| {
                                    if let (Some(t), true) = (step, d > 0.0) {
                                        // The mean of a random walk is half its displacement plus
                                        // a part that does not depend on it, with a twelfth of its
                                        // variance.
                                        let sigma = (2.0 * d * t).sqrt();
                                        let part = all(sigma / 12.0_f64.sqrt());
                                        if slope.direction.is_some() {
                                            // Only the walk along the gradient counts.
                                            let (a, b) = walk.pair();
                                            let a = a * all(sigma);
                                            mean = b.mul_add(part, a.mul_add(all(0.5), x));
                                            x = x + a;
                                        } else {
                                            for a in 0..3 {
                                                let (disp, bridge) = walk.pair();
                                                let end = disp * all(sigma);
                                                means[a] = bridge
                                                    .mul_add(part, end.mul_add(all(0.5), w[a]));
                                                w[a] = w[a] + end;
                                            }
                                        }
                                    }
                                    let base = match &p.pulses[index].b0_eddy {
                                        None => off + all(p.pulses[index].carrier),
                                        Some(e) => off + all(p.pulses[index].carrier - e[i]),
                                    };
                                    if slope.direction.is_some() {
                                        let size = all(slope.size[i]);
                                        size.mul_add(here + all(speed * time) + mean, base)
                                    } else {
                                        base + along(&g[i], &place(since + time, &means))
                                    }
                                };
                                s = M::follow(path, s, rf, set.b1, offset);
                                if p.pulses[index].carrier != 0.0 {
                                    let (cs, cc) =
                                        (2.0 * PI * p.pulses[index].carrier * rf.duration())
                                            .sin_cos();
                                    s = M::turn_state(s, (all(cs), all(cc)));
                                }
                                if let (Some(e), true) = (slope.direction, d > 0.0) {
                                    // Across the gradient only the whole displacement counts.
                                    let step = all((2.0 * d * rf.duration()).sqrt());
                                    let h = [0; 3].map(|_| step * walk.normal());
                                    let x = x - along(&e, &h);
                                    for a in 0..3 {
                                        w[a] = w[a] + h[a] + all(e[a]) * x;
                                    }
                                }
                            } else {
                                s = M::apply(&maps[index], &s);
                                if d > 0.0 {
                                    let step = all((2.0 * d * rf.duration()).sqrt());
                                    for x in &mut w {
                                        *x = *x + step * walk.normal();
                                    }
                                }
                            }
                            if rotated {
                                s = M::turn_state(s, (all(sin), all(cos)));
                            }
                        }
                        Op::Read if number + 1 < cycles => {}
                        Op::Read => {
                            let k = &p.readouts[read].k;
                            let mut water = M::water(s);
                            if set.demodulate {
                                let turns = along(k, &place(since, &w));
                                water = turn(water, turns.sin_cos_turns());
                            }
                            for (sum, x) in sums[read].iter_mut().zip(water) {
                                for x in &x.0[..real] {
                                    *sum += x / spins as f64;
                                }
                            }
                            read += 1;
                            if read == sums.len() {
                                break;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(finish(p, &sums))
}

/// Map of a pulse without a gradient at offsets `off`, with the uniform field that may vary during it.
pub(super) fn hard_map<M: Model>(
    prep: &Prepared,
    index: usize,
    b1: f64,
    off: Lanes,
) -> M::Map<Lanes> {
    let q = &prep.program.pulses[index];
    let rf = &prep.program.rf[q.rf];
    match &q.b0_eddy {
        Some(e) => {
            let at = |i: usize| off - Lanes::splat(e[i]);
            pulse_map::<M, _>(&prep.varying[index], rf, b1, q.carrier, at)
        }
        None => pulse_map::<M, _>(&prep.constant[q.rf], rf, b1, q.carrier, |_| off),
    }
}
