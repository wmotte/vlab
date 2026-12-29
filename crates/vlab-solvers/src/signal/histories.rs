//! Free flow and diffusion over finitely many gradient intervals.
//!
//! A Cartesian spin state depends linearly on sin and cos of each interval's phase, even
//! after all subsequent pulses. Evaluate at three angles per interval. A three-point Fourier
//! transform of the joint characteristic function gives the exact spatial weights of these
//! states, including correlations across cycles. With a slice gradient, condition on the
//! trajectory along that one axis and still integrate both perpendicular axes analytically.

use super::*;
use crate::measure::{self, Measured};
use std::mem::size_of;

pub(super) const MAX_PHASES: usize = 3usize.pow(8);
pub(super) const SIN_120: f64 = 0.866_025_403_784_438_6;
type Complex = [f64; 2];

#[derive(Default, Clone, Copy)]
struct Gap {
    t: f64,
    moment: Vec3,
    first: Vec3,
    square: f64,
    b0_phase: f64,
}

impl Gap {
    /// A readout or a cycle boundary does not change the phase order.
    fn append(&mut self, t: f64, moment: Vec3, first: Vec3, second: Vec3, b0_phase: f64) {
        self.square += second.iter().sum::<f64>()
            + 2.0 * dot(&moment, &self.first)
            + self.t * dot(&moment, &moment);
        for a in 0..3 {
            self.first[a] += first[a] + self.t * moment[a];
            self.moment[a] += moment[a];
        }
        self.t += t;
        self.b0_phase += b0_phase;
    }

    fn active(&self) -> bool {
        self.square != 0.0 || self.moment != [0.0; 3] || self.first != [0.0; 3]
    }
}

struct PulseEvent {
    index: usize,
    rotation: Option<(f64, f64)>,
    start: f64,
    gap: Gap,
    step: Step,
    duration: f64,
    // If nonzero, combine this many earlier angle choices with three new ones.
    stride: usize,
    z: [Vec<f64>; 2],
    reads: Vec<Sample>,
}

struct Sample {
    time: f64,
    b0_phase: f64,
    step: Step,
    factor: Complex,
    axial: f64,
    projection: Projection,
}

enum Projection {
    Mean,
    Previous,
    Weighted([Vec<Complex>; 2]),
}

struct Plan {
    axis: Option<usize>,
    pulses: Vec<PulseEvent>,
    count: usize,
    bytes: usize,
    terms: usize,
}

/// Motion since the last pulse contributes the same complex factor to every history.
/// Only q, the remaining moment at that pulse, enters the earlier intervals.
fn readout(set: &Settings, last: Gap, read: &Readout) -> (Vec3, Complex) {
    let receiver = if set.demodulate { read.k.map(|k| -k) } else { [0.0; 3] };
    let start = read.time - last.t;
    let phase = read.time * dot(&receiver, &set.velocity)
        + dot(&last.first, &set.velocity)
        + start * dot(&last.moment, &set.velocity);
    let variance =
        last.t * dot(&receiver, &receiver) + 2.0 * dot(&receiver, &last.first) + last.square;
    let scale = (-4.0 * PI * PI * set.diffusion * variance.max(0.0)).exp();
    let (sin, cos) = (2.0 * PI * phase).sin_cos();
    (std::array::from_fn(|i| last.moment[i] + receiver[i]), [scale * cos, scale * sin])
}

/// The diffusion exponent is -4 pi² D times the integral of |q|² over earlier intervals.
fn spatial(
    p: &Program,
    set: &Settings,
    pulses: &[PulseEvent],
    mut q: Vec3,
    history: usize,
    axis: Option<usize>,
) -> Complex {
    let mut phase = 0.0;
    let mut variance = 0.0;
    for pulse in pulses.iter().rev() {
        let h = &pulse.gap;
        variance += (h.t + pulse.duration) * dot(&q, &q);
        if pulse.stride == 0 {
            continue;
        }
        let order = [0.0, 1.0, -1.0][(history / pulse.stride) % 3];
        // Along the RF axis, the endpoint displacement is drawn explicitly. Only
        // the independent residual of the integrated Brownian phase remains here.
        let mut square = h.square;
        if let Some(a) = axis
            && h.t > 0.0
        {
            square -= h.first[a] * h.first[a] / h.t;
        }
        variance += 2.0 * order * dot(&q, &h.first) + order * order * square;
        phase +=
            order * (dot(&h.first, &set.velocity) + pulse.start * dot(&h.moment, &set.velocity));
        for (x, m) in q.iter_mut().zip(h.moment) {
            *x += order * m;
        }
        if let Some(a) = axis {
            q[a] = 0.0;
        }
    }
    let position: f64 = q.iter().zip(p.region).map(|(x, d)| lattice::sinc(x * d)).product();
    let scale = position * (-4.0 * PI * PI * set.diffusion * variance.max(0.0)).exp();
    let (sin, cos) = (2.0 * PI * phase).sin_cos();
    [scale * cos, scale * sin]
}

/// Transform each axis in place. The second grid is shifted by half a turn in each
/// interval, so both nonzero Fourier orders change sign on that grid.
pub(super) fn weights(values: Vec<Complex>) -> [Vec<Complex>; 2] {
    let transform = |mut values: Vec<Complex>, sign: f64| {
        let mut stride = 1;
        while stride < values.len() {
            for group in values.chunks_exact_mut(3 * stride) {
                for j in 0..stride {
                    let [a, b, c] = [group[j], group[j + stride], group[j + 2 * stride]];
                    let both = [0, 1].map(|i| sign * (b[i] + c[i]));
                    let odd = [b[1] - c[1], c[0] - b[0]].map(|x| sign * SIN_120 * x);
                    let even = [0, 1].map(|i| a[i] - 0.5 * both[i]);
                    group[j] = [0, 1].map(|i| (a[i] + both[i]) / 3.0);
                    group[j + stride] = [0, 1].map(|i| (even[i] + odd[i]) / 3.0);
                    group[j + 2 * stride] = [0, 1].map(|i| (even[i] - odd[i]) / 3.0);
                }
            }
            stride *= 3;
        }
        values
    };
    [transform(values.clone(), 1.0), transform(values, -1.0)]
}

/// None means that no RF was selective. Mixed RF axes need a different solver.
pub(super) fn rf_axis(p: &Program) -> Result<Option<usize>, &'static str> {
    let mut axis = None;
    for pulse in p.pulses.iter().filter(|q| q.offset.is_some()) {
        if pulse.single_axis.is_none() || axis.is_some() && axis != pulse.single_axis {
            return Err("expected a single gradient axis during RF");
        }
        axis = pulse.single_axis;
    }
    Ok(axis)
}

impl Plan {
    fn new(prep: &Prepared, set: &Settings) -> Option<Self> {
        let p = prep.program;
        let cycles = set.cycles?;
        if cycles == 0 || p.ops.len().checked_mul(cycles)? > 65536 || p.readouts.is_empty() {
            return None;
        }
        let axis = rf_axis(p).ok()?;
        let (mut count, mut terms, mut read) = (1, 0usize, 0);
        let pulse_count = p.ops.iter().filter(|op| matches!(op, Op::Pulse { .. })).count() * cycles;
        let mut gap = Gap::default();
        let mut start = -((cycles - 1) as f64) * p.period();
        // A Vec of samples can initially reserve four slots even for a single read.
        let mut bytes =
            4 * p.readouts.len() * size_of::<Sample>() + pulse_count * size_of::<PulseEvent>();
        if axis.is_some() {
            bytes += p.pulses.len() * size_of::<Option<mt::Path>>();
        }
        if bytes > set.max_bytes {
            return None;
        }
        let mut pulses: Vec<PulseEvent> = Vec::with_capacity(pulse_count);
        let mut previous = None;
        let mut work = 0usize;
        for cycle in 0..cycles {
            for op in &p.ops {
                match *op {
                    Op::Free { t, moment, first, second, b0_phase } => {
                        gap.append(t, moment, first, second, b0_phase)
                    }
                    Op::Pulse { index, sin, cos, rotated } => {
                        let duration = p.rf[p.pulses[index].rf].duration();
                        let stride = if !pulses.is_empty() && gap.active() { count } else { 0 };
                        if stride != 0 {
                            count *= 3;
                            if count > MAX_PHASES {
                                return None;
                            }
                        }
                        terms += count;
                        pulses.push(PulseEvent {
                            index,
                            rotation: rotated.then_some((sin, cos)),
                            start,
                            gap,
                            step: prep.tissue.stepper(gap.t),
                            duration,
                            stride,
                            z: Default::default(),
                            reads: vec![],
                        });
                        start += gap.t + duration;
                        gap = Gap::default();
                        previous = None;
                    }
                    Op::Read if cycle + 1 == cycles => {
                        let r = &p.readouts[read];
                        let first = pulses.last()?.reads.is_empty();
                        let (mut q, factor) = readout(set, gap, r);
                        let axial = axis.map_or(0.0, |a| std::mem::take(&mut q[a]));
                        let project = q != [0.0; 3] && previous != Some(q);
                        terms += count;
                        bytes += count
                            * 2
                            * (usize::from(project) * size_of::<Complex>()
                                + usize::from(first) * size_of::<f64>());
                        // Account for long runs of inactive intervals before building the weights.
                        work += count * pulses.len() * (usize::from(first) + usize::from(project));
                        if bytes + 4 * count * size_of::<Complex>() > set.max_bytes
                            || terms > 1 << 20
                            || work > 1 << 26
                        {
                            return None;
                        }
                        let projection = |moment| {
                            weights(
                                (0..count)
                                    .map(|h| spatial(p, set, &pulses, moment, h, axis))
                                    .collect(),
                            )
                        };
                        let xy = if q == [0.0; 3] {
                            Projection::Mean
                        } else if project {
                            Projection::Weighted(projection(q))
                        } else {
                            Projection::Previous
                        };
                        if first {
                            let z = projection([0.0; 3]);
                            pulses.last_mut()?.z = z.map(|v| v.into_iter().map(|x| x[0]).collect());
                        }
                        previous = Some(q);
                        pulses.last_mut()?.reads.push(Sample {
                            time: gap.t,
                            b0_phase: gap.b0_phase,
                            step: prep.tissue.stepper(gap.t),
                            factor,
                            axial,
                            projection: xy,
                        });
                        read += 1;
                        if read == p.readouts.len() {
                            return Some(Self { axis, pulses, count, bytes, terms });
                        }
                    }
                    Op::Read => {}
                }
            }
        }
        None
    }
}

/// Use a complete translated lattice along the slice for every Brownian trajectory.
/// This cancellation costs no extra pulse steps: the outer grid is smaller by the same factor.
const POSITIONS: usize = 32;

fn translated(x: f64, length: f64, j: usize, k: usize) -> f64 {
    (x + (j as f64 + 0.5 - 0.5 * k as f64) * length) / k as f64
}

/// A point on the slice axis, including its accumulated displacement but excluding
/// deterministic flow. The latter is already in the analytical spatial weights.
struct Motion<'a> {
    p: &'a Program,
    set: &'a Settings,
    paths: &'a [Option<mt::Path>],
    axis: usize,
    x: Lanes,
    walk: Walk,
    sign: f64,
}

impl Motion<'_> {
    /// Conditional on the displacement over the interval, the mean integrated
    /// phase is the first moment times that displacement divided by duration.
    fn gap(&mut self, h: Gap) -> Lanes {
        let all = Lanes::splat;
        let mut phase = self.x * all(h.moment[self.axis]);
        if self.set.diffusion > 0.0 && h.t > 0.0 {
            let dx = all(self.sign * (2.0 * self.set.diffusion * h.t).sqrt()) * self.walk.normal();
            phase = dx.mul_add(all(h.first[self.axis] / h.t), phase);
            self.x = self.x + dx;
        }
        phase
    }

    /// Advance the walk even under pulses without gradients. The mean coordinate
    /// over a Brownian step is the midpoint plus an independent bridge term.
    fn pulse<M: Model>(&mut self, pulse: &PulseEvent, off: Lanes, map: &mut M::Map<Lanes>) {
        let all = Lanes::splat;
        let d = self.set.diffusion;
        let Some(path) = &self.paths[pulse.index] else {
            if d > 0.0 {
                let sd = self.sign * (2.0 * d * pulse.duration).sqrt();
                self.x = self.walk.normal().mul_add(all(sd), self.x);
            }
            return;
        };
        let q = &self.p.pulses[pulse.index];
        let g = q.offset.as_ref().expect("gradient offset present during motion pulse");
        let speed = self.set.velocity[self.axis];
        let start = pulse.start + pulse.gap.t;
        let mut mean = self.x;
        let field = |i: usize, time: f64, step: Option<f64>| {
            if let Some(t) = step
                && d > 0.0
            {
                let sd = self.sign * (2.0 * d * t).sqrt();
                let (end, bridge) = self.walk.pair();
                let dx = end * all(sd);
                mean = bridge.mul_add(all(sd / 12.0_f64.sqrt()), dx.mul_add(all(0.5), self.x));
                self.x = self.x + dx;
            }
            let centre = mean + all(speed * (start + time));
            let base = match &q.b0_eddy {
                None => off + all(q.carrier),
                Some(e) => off + all(q.carrier - e[i]),
            };
            centre.neg_mul_add(all(g[i][self.axis]), base)
        };
        *map = M::moving_map(path, &self.p.rf[q.rf], self.set.b1, field);
        if q.carrier != 0.0 {
            let (cs, cc) = (2.0 * PI * q.carrier * self.p.rf[q.rf].duration()).sin_cos();
            M::turn_rows(map, (all(cs), all(cc)));
        }
    }
}

struct Group<'a> {
    off: Lanes,
    scale: Lanes,
    grid: usize,
    motion: Option<Motion<'a>>,
}

/// For one group of frequencies, branch the Cartesian state only at active gaps.
/// A readout observes the state without changing the order of the next gap.
impl Plan {
    fn evaluate<M: Model>(
        &self,
        maps: &mut [M::Map<Lanes>],
        states: &mut [M::State<Lanes>],
        group: Group,
        sums: &mut [Vec3],
    ) where
        M::State<Lanes>: AsRef<[Lanes]> + AsMut<[Lanes]>,
    {
        let all = Lanes::splat;
        let Group { off, scale, grid, mut motion } = group;
        let mut count = 1;
        let mut read = 0;
        states[0] = M::spread_state(&M::REST);
        for pulse in &self.pulses {
            let shift = if pulse.stride > 0 && grid != 0 { 0.5 } else { 0.0 };
            let mut phase = all(shift + pulse.gap.b0_phase) - off * all(pulse.gap.t);
            if let Some(m) = &mut motion {
                phase = phase + m.gap(pulse.gap);
                m.pulse::<M>(pulse, off, &mut maps[pulse.index]);
            }
            let (sin, cos) = phase.sin_cos_turns();
            let decay = all(M::decay(&pulse.step));
            let rotation = (sin * decay, cos * decay);
            for state in &mut states[..count] {
                *state = M::free_state(&pulse.step, *state, rotation);
            }
            if pulse.stride > 0 {
                debug_assert_eq!(pulse.stride, count);
                for i in 0..count {
                    states[i + count] = M::turn_state(states[i], (all(SIN_120), all(-0.5)));
                    states[i + 2 * count] = M::turn_state(states[i], (all(-SIN_120), all(-0.5)));
                }
                count *= 3;
            }
            let map = &maps[pulse.index];
            for state in &mut states[..count] {
                if let Some((sin, cos)) = pulse.rotation {
                    *state = M::turn_state(*state, (all(-sin), all(cos)));
                    *state = M::apply(map, state);
                    *state = M::turn_state(*state, (all(sin), all(cos)));
                } else {
                    *state = M::apply(map, state);
                }
            }
            if pulse.reads.is_empty() {
                continue;
            }
            // The real zero-moment weights sum to one. Longitudinal recovery and exchange
            // therefore commute with averaging, including their constant term.
            let mut mean = M::spread_state(&M::REST);
            mean.as_mut().fill(all(0.0));
            for (state, &weight) in states[..count].iter().zip(&pulse.z[grid]) {
                for (sum, &v) in mean.as_mut().iter_mut().zip(state.as_ref()) {
                    *sum = all(weight).mul_add(v, *sum);
                }
            }
            let [mut x, mut y, _] = M::water(mean);
            for sample in &pulse.reads {
                match &sample.projection {
                    Projection::Mean => [x, y, _] = M::water(mean),
                    Projection::Previous => {}
                    Projection::Weighted(xy) => {
                        [x, y] = [all(0.0); 2];
                        for (&state, weight) in states[..count].iter().zip(&xy[grid]) {
                            let [a, b, _] = M::water(state);
                            let [re, im] = weight.map(all);
                            x = im.neg_mul_add(b, re.mul_add(a, x));
                            y = im.mul_add(a, re.mul_add(b, y));
                        }
                    }
                }
                let z = M::water(M::relax_state(&sample.step, mean))[2];
                let [re, im] = sample.factor.map(|v| all(v * sample.step.decay()));
                let mut phase = all(sample.b0_phase) - off * all(sample.time);
                if let Some(m) = &motion {
                    phase = m.x.mul_add(all(sample.axial), phase);
                }
                let (s, c) = phase.sin_cos_turns();
                let water = turn([x, y, z], (s.mul_add(re, c * im), s.neg_mul_add(im, c * re)));
                for (sum, v) in sums[read].iter_mut().zip(water) {
                    *sum += (v * scale).0.iter().sum::<f64>();
                }
                read += 1;
            }
        }
        debug_assert_eq!(read, sums.len());
    }

    fn run<M: Model>(&self, prep: &Prepared, set: &Settings) -> Result<Signal, Error>
    where
        M::State<Lanes>: AsRef<[Lanes]> + AsMut<[Lanes]>,
    {
        let p = prep.program;
        let grid = usize::from(set.lattice == Lattice::Second);
        let (b0, spread) = offsets(set);
        let same = matches!(spread, Spread::Same(_));
        let rule = if same { Quadrature::Uniform } else { Quadrature::Tails };
        let walks = self.walks(set);
        let positions = if walks == 2 { POSITIONS } else { 1 };
        let outer = Settings { spins: set.spins / positions, ..*set };
        let n = if same && self.axis.is_none() { 1 } else { places(outer.spins, set.lattice) };
        // Without spatial samples, traverse the table in frequency order as before.
        let stride = if self.axis.is_some() { steps(n, set.lattice) } else { [1; 4] };
        let paths: Vec<_> = if self.axis.is_some() {
            p.pulses
                .iter()
                .map(|q| {
                    q.offset.as_ref().map(|_| {
                        PulseSteps::moving_with_lineshape(&prep.tissue, &p.rf[q.rf], prep.lineshape)
                    })
                })
                .collect()
        } else {
            vec![]
        };
        let tables = build_tables::<M>(prep, rule, &outer);
        let scratch = || {
            (
                vec![M::spread_map(&M::IDENTITY); tables.len()],
                vec![M::spread_state(&M::REST); self.count],
            )
        };
        let sums = sum_chunks(n, p.readouts.len(), scratch, |(maps, states), from, sums| {
            let end = n.min(from + CHUNK);
            for group in (from..end).step_by(LANES) {
                let spin: [usize; LANES] = std::array::from_fn(|i| (group + i).min(end - 1));
                let indices = spin.map(|i| i * stride[3] % n);
                let off =
                    Lanes(spin.map(|i| b0 + frequency(i, n, &stride, set.lattice, spread, rule)));
                let scale = Lanes(std::array::from_fn(|i| {
                    if group + i >= end {
                        0.0
                    } else if n == 1 {
                        1.0
                    } else {
                        rule.divisor(group + i, n, stride[3], set.lattice).recip()
                            / (walks * positions) as f64
                    }
                }));
                for (index, (slot, table)) in maps.iter_mut().zip(&tables).enumerate() {
                    match table {
                        PulseTable::Shared(m) => *slot = M::spread_map(m),
                        PulseTable::PerAxis { axis: 3, table } => {
                            table.fill(&indices, std::slice::from_mut(slot))
                        }
                        PulseTable::PerSpin if p.pulses[index].offset.is_none() => {
                            *slot = moving::hard_map::<M>(prep, index, set.b1, off);
                        }
                        PulseTable::PerSpin if self.axis.is_some() => {}
                        _ => unreachable!("only frequency tables or explicit trajectories"),
                    }
                }
                for j in 0..positions {
                    for &sign in &[1.0, -1.0][..walks] {
                        let motion = self.axis.map(|axis| Motion {
                            p,
                            set,
                            paths: &paths,
                            axis,
                            x: Lanes(spin.map(|i| {
                                let x = -position(i, n, &stride, &p.region)[axis];
                                translated(x, p.region[axis], j, positions)
                            })),
                            walk: Walk::new(spin, set.lattice),
                            sign,
                        });
                        self.evaluate::<M>(maps, states, Group { off, grid, scale, motion }, sums);
                    }
                }
            }
            Ok(())
        })?;
        Ok(finish(p, &sums))
    }

    fn walks(&self, set: &Settings) -> usize {
        if self.axis.is_some() && set.diffusion > 0.0 { 2 } else { 1 }
    }

    fn measure(&self, prep: &Prepared, set: &Settings, rate: f64) -> Result<Measured, Error> {
        let one = rate == 0.0 && self.axis.is_none();
        let walks = self.walks(set);
        let end = if set.refine { measure::LARGER.len() } else { measure::LARGER.len() - 2 };
        let ladder = if one { &[1][..] } else { &measure::LARGER[..end] };
        let from = if set.resolve_frequencies { set.from.max(65536) } else { set.from };
        let skip = ladder.iter().take_while(|&&n| n < from).count().min(ladder.len() - 1);
        let skip = skip.saturating_sub(usize::from(self.axis.is_some()));
        let spread = if rate == 0.0 { Spread::Same(0.0) } else { Spread::Lorentz(rate) };
        let mut last = (0, f64::INFINITY);
        let mut previous: Option<Signal> = None;
        for &spins in &ladder[skip..] {
            let base = Settings { spins: if one { set.spins } else { spins }, spread, ..*set };
            if self.bytes.saturating_add(prep.run_bytes(&base)) > set.max_bytes {
                return Err(Kind::Refused
                    .error("the phase histories and frequency grids exceed the memory limit"));
            }
            if self.terms.saturating_mul(spins).saturating_mul(walks) > MAX_WORK {
                return Err(Kind::Refused.error("too many phase histories for this frequency grid"));
            }
            prep.check(&base, walks)?;
            let run = |lattice| {
                let grid = Settings { lattice, ..base };
                match prep.regime {
                    Regime::One => self.run::<OnePool>(prep, &grid),
                    Regime::Reduced => self.run::<ReducedTwoPool>(prep, &grid),
                    Regime::Full => self.run::<FullTwoPool>(prep, &grid),
                }
            };
            let a = run(Lattice::First)?;
            let b = run(Lattice::Second)?;
            let mut found = measure::difference(&a.transverse, &b.transverse);
            let gap = measure::minus(&a, &b);
            let signal = measure::mean(a, &b);
            if self.axis.is_some() {
                if let Some(coarse) = &previous {
                    found = found.max(measure::difference(&signal.transverse, &coarse.transverse));
                } else {
                    previous = Some(signal);
                    continue;
                }
            }
            if found <= measure::AGREEMENT {
                return Ok(Measured {
                    gap: Some(gap),
                    signal,
                    spins,
                    own_frequencies: rate > 0.0,
                    difference: Some(found),
                    phase_histories: Some(self.count),
                    folded: false,
                    positions_per_frequency: if walks == 2 { walks * POSITIONS } else { 1 },
                    line: false,
                });
            }
            if self.axis.is_some() {
                previous = Some(signal);
            }
            last = (spins, found);
        }
        Err(Kind::Unsettled.error(format!(
            "the signal still depends on the grid: {:.1}% at {} samples per sign",
            last.1 * 100.0,
            last.0
        )))
    }
}

impl Prepared<'_> {
    /// Large products and off-axis RF gradients use the explicit trajectories in run_moving.
    pub fn histories(&self, set: &Settings, rate: f64) -> Option<Result<Measured, Error>> {
        if let Err(e) = self.check(set, 1) {
            return Some(Err(e));
        }
        let mut plan = Plan::new(self, set)?;
        let scratch = plan.count * size_of::<[Lanes; 6]>()
            + self.program.pulses.len() * size_of::<[[Lanes; 7]; 6]>();
        plan.bytes =
            plan.bytes.saturating_add(scratch.saturating_mul(rayon::current_num_threads()));
        if plan.bytes > set.max_bytes || (rate > 0.0 && plan.terms * measure::LARGER[0] > MAX_WORK)
        {
            return None;
        }
        Some(plan.measure(self, set, rate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translated_walks_cover_the_whole_voxel_once_with_unit_weight() {
        for lattice in [Lattice::First, Lattice::Second] {
            for spins in measure::LARGER {
                let n = places(spins / POSITIONS, lattice);
                let stride = steps(n, lattice);
                let mut frequencies = vec![false; n];
                let mut weight = 0.;
                for i in 0..n {
                    let f = i * stride[3] % n;
                    assert!(!frequencies[f]);
                    frequencies[f] = true;
                    let one = Quadrature::Tails.divisor(i, n, stride[3], lattice).recip();
                    weight += one;
                }
                assert!((weight - 1.).abs() < 1e-12);
                for axis in 0..3 {
                    let mut covered = vec![false; n * POSITIONS];
                    for i in 0..n {
                        let x = -position(i, n, &stride, &[1.; 3])[axis];
                        for j in 0..POSITIONS {
                            let place =
                                (translated(x, 1., j, POSITIONS) + 0.5) * covered.len() as f64;
                            let index = place.floor() as usize;
                            assert!((place - index as f64 - 0.5).abs() < 1e-8);
                            assert!(!covered[index]);
                            covered[index] = true;
                        }
                    }
                    assert!(covered.iter().all(|&b| b));
                }
            }
        }
    }
}
