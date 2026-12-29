//! A pulse that selects a slice, taken in one go.
//!
//! `cut_selective` and `cut_pulse` turn a pulse under a gradient into tens of equal parts with the
//! same step of the gradient between them. Taken one by one, every part splits every pathway. But
//! all steps are equal, so pathways only ever move over a raster: `q = rest + n * step`. The
//! Fourier series over `n` is the magnetisation at places along the gradient, and there the
//! step is a turn about z. So the whole pulse is one real matrix per place, the same for every
//! group of pathways, every repetition and every phase of the pulse. The outcome is that of the
//! parts one by one, except that faint pathways halfway are not left out.
//!
//! Only diffusion and flow do not fit: they depend on the wavevector and not on the place. They
//! happen half before and half after the pulse. If that is too coarse the pulse is
//! divided in stages, see `Kernel::stages`.

use super::{
    rf::RfOp,
    states::{Scratch, States, on_raster},
    timeline::StepOp,
    *,
};

/// Fewer parts than this go one by one.
const FEWEST: usize = 8;
/// Largest dimension of a matrix: x, y and z of each water pool, and z of each bound pool.
const WIDEST: usize = 16;

/// Pulse parts with the same step of the gradient between them, from the first part to the last.
pub(super) struct Train {
    /// Its place in the operations of the timeline.
    pub(super) start: usize,
    pub(super) end: usize,
    /// Trains with the same number differ only in their phase.
    pub(super) kind: usize,
    /// How many trains in the timeline are of this kind.
    often: usize,
    phase: f64,
    /// The pulse of each part and its phase with respect to the first.
    parts: Vec<(usize, f64)>,
    /// What a step takes from the wavevector, and how long it lasts.
    moved: Vec3,
    dt: f64,
}

/// The step of the gradient between two parts, if it is constant.
fn step(op: &StepOp) -> Option<(Vec3, f64)> {
    let StepOp::GradOnly(segs) = op else { return None };
    let first = segs.first()?;
    if segs.iter().any(|s| s.g0 != first.g0 || s.g1 != first.g0) {
        return None;
    }
    let dt: f64 = segs.iter().map(|s| s.dt).sum();
    (dt > 1e-15).then(|| (first.g0.map(|g| GAMMA * g * dt), dt))
}

/// Finds the trains in a timeline.
pub(super) fn find(ops: &[StepOp], voxel: &Vec3) -> Vec<Train> {
    let mut found: Vec<Train> = Vec::new();
    let mut at = 0;
    while at < ops.len() {
        let StepOp::Pulse { index, phase } = ops[at] else {
            at += 1;
            continue;
        };
        let (start, mut parts, mut unit) = (at, vec![(index, 0.0)], None);
        while let (Some(gap), Some(StepOp::Pulse { index, phase: next })) =
            (ops.get(at + 1).and_then(step), ops.get(at + 2))
        {
            let (moved, dt) = *unit.get_or_insert(gap);
            // All steps together must stay far below the raster of the keys.
            let far = (0..3).any(|a| (gap.0[a] - moved[a]).abs() * voxel[a] > 1e-9);
            if far || (gap.1 - dt).abs() > 1e-12 {
                break;
            }
            parts.push((*index, next - phase));
            at += 2;
        }
        at += 1;
        let Some((moved, dt)) = unit.filter(|_| parts.len() >= FEWEST) else { continue };
        let turn = |a: f64, b: f64| ((a - b) / (2.0 * PI)).fract().abs();
        let like = |t: &&Train| {
            t.parts.len() == parts.len()
                && (0..3).all(|a| (t.moved[a] - moved[a]).abs() * voxel[a] < 1e-9)
                && (t.dt - dt).abs() < 1e-15
                && t.parts.iter().zip(&parts).all(|(a, b)| {
                    let turn = turn(a.1, b.1);
                    a.0 == b.0 && turn.min(1.0 - turn) < 1e-13
                })
        };
        // Twice the half step that comes before and after a train, on the raster of `on_raster`. So
        // pathways that end up at one wavevector get the very same number, whatever they went
        // through, and share what follows from it.
        let moved = on_raster(moved.map(|v| 0.5 * v), voxel).map(|v| 2.0 * v);
        let kind = found.iter().find(like).map_or(found.len(), |t| t.kind);
        found.push(Train { start, end: at, kind, often: 0, phase, parts, moved, dt });
    }
    let mut often = vec![0; found.len()];
    found.iter().for_each(|train| often[train.kind] += 1);
    found.iter_mut().for_each(|train| train.often = often[train.kind]);
    found
}

/// One place on the raster, or one place along the gradient: a complex number per component.
#[derive(Clone, Copy)]
struct Cell<const W: usize> {
    re: [f64; W],
    im: [f64; W],
}

impl<const W: usize> Cell<W> {
    const ZERO: Self = Cell { re: [0.0; W], im: [0.0; W] };

    #[inline]
    fn add(&self, o: &Self) -> Self {
        Cell {
            re: std::array::from_fn(|i| self.re[i] + o.re[i]),
            im: std::array::from_fn(|i| self.im[i] + o.im[i]),
        }
    }

    #[inline]
    fn sub(&self, o: &Self) -> Self {
        Cell {
            re: std::array::from_fn(|i| self.re[i] - o.re[i]),
            im: std::array::from_fn(|i| self.im[i] - o.im[i]),
        }
    }

    #[inline]
    fn mul(&self, (c, s): (f64, f64)) -> Self {
        Cell {
            re: std::array::from_fn(|i| self.re[i] * c - self.im[i] * s),
            im: std::array::from_fn(|i| self.re[i] * s + self.im[i] * c),
        }
    }
}

/// To places along the gradient, in the order of the reversed bits of their number.
fn forward<const W: usize>(cells: &mut [Cell<W>], turns: &[(f64, f64)]) {
    let mut size = cells.len();
    while size > 1 {
        let stride = cells.len() / size;
        for block in cells.chunks_exact_mut(size) {
            let (a, b) = block.split_at_mut(size / 2);
            for ((a, b), &(c, s)) in a.iter_mut().zip(b).zip(turns.iter().step_by(stride)) {
                let (sum, gap) = (a.add(b), a.sub(b));
                (*a, *b) = (sum, gap.mul((c, -s)));
            }
        }
        size /= 2;
    }
}

/// Back from that order, without the division by the number of places.
fn backward<const W: usize>(cells: &mut [Cell<W>], turns: &[(f64, f64)]) {
    let mut size = 2;
    while size <= cells.len() {
        let stride = cells.len() / size;
        for block in cells.chunks_exact_mut(size) {
            let (a, b) = block.split_at_mut(size / 2);
            for ((a, b), &turn) in a.iter_mut().zip(b).zip(turns.iter().step_by(stride)) {
                let turned = b.mul(turn);
                (*a, *b) = (a.add(&turned), a.sub(&turned));
            }
        }
        size *= 2;
    }
}

/// The matrix of a stage at one place, column by column, and what recovers during it.
#[derive(Clone, Copy)]
struct Map<const W: usize> {
    columns: [[f64; W]; W],
    rest: [f64; W],
}

/// Consecutive parts of a train.
struct Stage<const W: usize> {
    /// How far a pathway can move over the raster.
    reach: usize,
    /// Places along the gradient, a power of two.
    size: usize,
    turns: Vec<(f64, f64)>,
    /// Per place, for each group of components that exchange with each other.
    maps: Vec<Vec<Map<W>>>,
    /// How long the diffusion lasts.
    time: f64,
}

/// A pulse part as a real matrix on `[x, y, z]` of each water pool and z of each bound pool.
fn real(op: &RfOp, c: usize, b: usize, phase: f64) -> (Vec<f64>, Vec<f64>) {
    let (d, rows) = (3 * c + b, 2 * c + b);
    let at = |row: usize, column: usize| match &op.alone {
        // Pools with nothing in common have only their own numbers, see `RfOp::alone`.
        Some(alone) if op.columns.is_empty() => {
            if row % c == column % c {
                alone[row % c][row / c][column / c]
            } else {
                C64::ZERO
            }
        }
        _ => op.columns[column * rows + row],
    };
    let (s, o) = phase.sin_cos();
    let mut m = vec![0.0; d * d];
    // Places of the stored components in the full matrix.
    let slot = |i: usize| if i < c { 3 * i + 2 } else { 2 * c + i };
    for v in 0..c {
        let (cx, cy) = (3 * v, 3 * v + 1);
        for w in 0..c {
            let (plus, minus) = (at(w, v), at(w, c + v));
            let (rx, ry) = (3 * w * d, (3 * w + 1) * d);
            m[rx + cx] = plus.re + minus.re;
            m[ry + cy] = plus.re - minus.re;
            m[ry + cx] = plus.im + minus.im;
            m[rx + cy] = minus.im - plus.im;
        }
        for i in 0..c + b {
            let plus = at(c + i, v);
            m[slot(i) * d + cx] = 2.0 * plus.re;
            m[slot(i) * d + cy] = -2.0 * plus.im;
        }
    }
    for j in 0..c + b {
        for w in 0..c {
            let v = at(w, 2 * c + j);
            m[3 * w * d + slot(j)] = v.re;
            m[(3 * w + 1) * d + slot(j)] = v.im;
        }
        for i in 0..c + b {
            m[slot(i) * d + slot(j)] = at(c + i, 2 * c + j).re;
        }
    }
    let mut rest = vec![0.0; d];
    for w in 0..c {
        (rest[3 * w], rest[3 * w + 1]) = (op.offset[w].re, op.offset[w].im);
    }
    for i in 0..c + b {
        rest[slot(i)] = op.offset[c + i].re;
    }
    // The phase turns the axis of the pulse: back before it and forth after it.
    for w in 0..c {
        let (x, y) = (3 * w, 3 * w + 1);
        for r in 0..d {
            let (a, b) = (m[r * d + x], m[r * d + y]);
            (m[r * d + x], m[r * d + y]) = (a * o - b * s, a * s + b * o);
        }
        for k in 0..d {
            let (a, b) = (m[x * d + k], m[y * d + k]);
            (m[x * d + k], m[y * d + k]) = (a * o - b * s, a * s + b * o);
        }
        (rest[x], rest[y]) = (rest[x] * o - rest[y] * s, rest[x] * s + rest[y] * o);
    }
    (m, rest)
}

/// The parts of a train as real matrices, one after another: `d * d` numbers row by row and then
/// what recovers. `span` are the components that belong together.
struct Part<const W: usize> {
    rows: [[f64; W]; W],
    rest: [f64; W],
}

impl<const W: usize> Stage<W> {
    /// Places along the gradient for pathways that move this far.
    fn places(reach: usize) -> usize {
        (6 * reach).next_power_of_two().max(16)
    }

    /// `leads` says that a step of the gradient comes before the first part.
    fn new(parts: &[Vec<Part<W>>], pools: &[usize], d: usize, leads: bool, dt: f64) -> Self {
        let count = parts[0].len();
        let reach = count - !leads as usize;
        let size = Self::places(reach);
        let turns: Vec<(f64, f64)> = (0..size)
            .map(|i| {
                let (s, c) = (2.0 * PI * i as f64 / size as f64).sin_cos();
                (c, s)
            })
            .collect();
        let bits = size.ilog2();
        let maps = (parts.iter().zip(pools))
            .map(|(parts, &water)| {
                (0..size)
                    .map(|i| {
                        let place = i.reverse_bits() >> (usize::BITS - bits);
                        Self::map(parts, water, d, leads, turns[place], size as f64)
                    })
                    .collect()
            })
            .collect();
        Stage { reach, size, turns, maps, time: reach as f64 * dt }
    }

    /// Works out the product of the parts at one place, where a step turns by an angle with this
    /// cosine and sine.
    fn map(
        parts: &[Part<W>],
        water: usize,
        d: usize,
        leads: bool,
        (c, s): (f64, f64),
        size: f64,
    ) -> Map<W> {
        // Row by row, so that a product adds rows.
        let mut now: [[f64; W]; W] =
            std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
        let mut rest = [0.0; W];
        for (i, part) in parts.iter().enumerate() {
            if i > 0 || leads {
                for w in 0..water {
                    let (x, y) = (now[3 * w], now[3 * w + 1]);
                    now[3 * w] = std::array::from_fn(|k| c * x[k] - s * y[k]);
                    now[3 * w + 1] = std::array::from_fn(|k| s * x[k] + c * y[k]);
                    let (x, y) = (rest[3 * w], rest[3 * w + 1]);
                    (rest[3 * w], rest[3 * w + 1]) = (c * x - s * y, s * x + c * y);
                }
            }
            let mut next = [[0.0; W]; W];
            let mut after = part.rest;
            for (r, next) in next[..d].iter_mut().enumerate() {
                for (k, row) in now[..d].iter().enumerate() {
                    let by = part.rows[r][k];
                    for (to, v) in next.iter_mut().zip(row) {
                        *to = Num::mul_add(by, *v, *to);
                    }
                    after[r] += by * rest[k];
                }
            }
            (now, rest) = (next, after);
        }
        Map {
            columns: std::array::from_fn(|j| std::array::from_fn(|i| now[i][j] / size)),
            rest: rest.map(|v| v / size),
        }
    }

    /// Takes the components of one group through the stage. `cells` begins at `first` on the raster
    /// and what comes out `reach` earlier. `source` is half the recovery at zero.
    fn apply(
        &self,
        group: usize,
        d: usize,
        first: i64,
        cells: &[Cell<W>],
        source: bool,
        work: &mut Vec<Cell<W>>,
    ) -> Vec<Cell<W>> {
        let mut out = vec![Cell::ZERO; cells.len() + 2 * self.reach];
        let most = self.size - 2 * self.reach;
        for (i, block) in cells.chunks(most).enumerate() {
            let begin = i * most;
            let zero = -(first + begin as i64);
            let source = source && (0..block.len() as i64).contains(&zero);
            work.clear();
            work.resize(self.size, Cell::ZERO);
            work[self.reach..][..block.len()].copy_from_slice(block);
            forward(work, &self.turns);
            let bits = self.size.ilog2();
            for (j, (cell, map)) in work.iter_mut().zip(&self.maps[group]).enumerate() {
                let mut to = Cell::ZERO;
                for (k, column) in map.columns[..d].iter().enumerate() {
                    let (re, im) = (cell.re[k], cell.im[k]);
                    for i in 0..W {
                        to.re[i] = Num::mul_add(column[i], re, to.re[i]);
                        to.im[i] = Num::mul_add(column[i], im, to.im[i]);
                    }
                }
                if source {
                    let place = j.reverse_bits() >> (usize::BITS - bits);
                    let turn = place * (zero as usize + self.reach) % self.size;
                    let (c, s) = self.turns[turn];
                    for i in 0..W {
                        to.re[i] += 0.5 * c * map.rest[i];
                        to.im[i] -= 0.5 * s * map.rest[i];
                    }
                }
                *cell = to;
            }
            backward(work, &self.turns);
            for (to, from) in out[begin..].iter_mut().zip(&work[..block.len() + 2 * self.reach]) {
                *to = to.add(from);
            }
        }
        out
    }
}

/// Largest error of the magnetisation by taking diffusion and flow apart from the pulse. It is well below
/// what cutting the pulse in parts may cost, see `SELECTIVE_ERROR`.
const DIFFUSION_ERROR: f64 = 1e-5;

/// Longer stages need more places along the gradient, and matrices for each of them. With 4 to 8
/// stages for 80 parts a run takes equally long, with one it takes a third more.
const LONGEST: usize = 20;

/// What a run knows of a kind of train.
enum Known {
    /// So far it went part by part, which cost this much.
    Waits(f64),
    /// `None` is one that always has to go part by part.
    Ready(Option<Kernel>),
}

/// The trains that a run has met, by their kind.
#[derive(Default)]
pub(super) struct Kernels(HashMap<usize, Known>);

/// Working out the matrices of a train costs one unit per product of two numbers. This many units
/// cost as much time as one such product in the parts one by one, with the free step that goes
/// with it. Measured for 1 to 700 pathways and for models of 7 to 16 components.
const PART_BY_PART: f64 = 20.0;
/// How many cycles a steady state takes at least, for the choice whether matrices are worth it.
const FEWEST_CYCLES: usize = 5;

impl Kernels {
    /// Takes the pathways through a train, or returns `false` if its parts have to do that.
    pub(super) fn apply(
        &mut self,
        train: &Train,
        states: &mut States,
        scratch: &mut Scratch,
        env: &Env<'_>,
    ) -> bool {
        let known = self.0.get(&train.kind);
        let model = env.model;
        // Walls remember the gradient, and the parts of a model that
        // `refine_diffusive_rf` cuts finer are there for the diffusion itself. Without a
        // gradient or T2' there is no raster.
        let fades = model.water.iter().any(|w| w.r2_prime() > 0.0);
        if model.water.iter().any(|w| w.restriction.is_some())
            || model.refine_diffusive_rf()
            || train.moved == [0.0; 3] && !fades
        {
            return false;
        }
        let stages = train.stages(states, model, env.ease).max(train.parts.len() / LONGEST);
        // With so many stages the parts one by one are as fast.
        if 4 * stages > train.parts.len() {
            return false;
        }
        let enough = match known {
            Some(Known::Ready(Some(kernel))) => kernel.stages() >= stages,
            Some(Known::Waits(_)) | None => {
                let spent = if let Some(Known::Waits(spent)) = known { *spent } else { 0.0 };
                let (own, matrices) = train.costs(states.len(), stages, env);
                let left = train.often * env.cycles.unwrap_or(FEWEST_CYCLES);
                if spent + own * (left as f64) < matrices {
                    self.0.insert(train.kind, Known::Waits(spent + own));
                    return false;
                }
                false
            }
            Some(Known::Ready(None)) => return false,
        };
        if !enough {
            let kernel = Kernel::new(train, env.ops, model, stages);
            self.0.insert(train.kind, Known::Ready(kernel));
        }
        let Some(Known::Ready(Some(kernel))) = self.0.get(&train.kind) else { return false };
        match kernel {
            Kernel::Narrow(kernel) => kernel.apply(train, states, scratch, env),
            Kernel::Middle(kernel) => kernel.apply(train, states, scratch, env),
            Kernel::Wide(kernel) => kernel.apply(train, states, scratch, env),
        }
        true
    }
}

impl Train {
    /// The cost of the parts one by one, and that of working out the matrices.
    fn costs(&self, rows: usize, stages: usize, env: &Env<'_>) -> (f64, f64) {
        let (c, b) = (env.model.water.len(), env.model.bound.len());
        let parts = self.parts.len();
        let alone = self.parts.iter().all(|&(i, _)| env.ops[i].alone.is_some());
        let (groups, d) = if alone { (c, 3) } else { (1, 3 * c + b) };
        let width = [4, 8, WIDEST].into_iter().find(|w| d <= *w).unwrap_or(WIDEST);
        let places = Stage::<WIDEST>::places(parts.div_ceil(stages));
        // Halfway the parts have made about as many pathways as there are parts.
        let own = parts * (rows + parts) * groups * d * (d - d / 3);
        let matrices = places * parts * groups * d * d * width;
        (PART_BY_PART * own as f64, matrices as f64)
    }

    /// How many stages keep diffusion and flow within `DIFFUSION_ERROR`, over all pools together.
    /// During the pulse they follow the wavevector, while a stage takes the mean of before and after. The error of that falls with
    /// the square of the number of stages.
    fn stages(&self, states: &States, model: &VoxelModel, ease: f64) -> usize {
        let steps = (self.parts.len() - 1) as f64;
        let (time, whole) = (steps * self.dt, self.moved.map(|v| steps * v));
        let mut error = 0.0;
        for (w, pool) in model.water.iter().enumerate() {
            let tensor = &pool.diffusion;
            let along = [0, 1, 2].map(|a| {
                0.5 * (dot3(tensor[a], whole)
                    + (0..3).map(|b| tensor[b][a] * whole[b]).sum::<f64>())
            });
            // What this pool exchanges with others during the train, both ways.
            let mut mixed = 0.0;
            for e in model.water_exchange.iter().filter(|e| e.from == w || e.to == w) {
                let back = model.water[e.from].fraction / model.water[e.to].fraction;
                mixed += time * e.rate * (1.0 + back);
            }
            for e in model.bound_exchange.iter().filter(|e| e.water == w) {
                let back = model.bound[e.bound].pool_ratio / pool.fraction;
                mixed += time * e.rate_bound_to_water * (1.0 + back);
            }
            let far = (0..states.len())
                .map(|i| {
                    let size = states.f(i)[w].norm().max(states.z(i)[w].norm());
                    let turned = time * dot3(states.q[i], pool.velocity);
                    size * (AHEAD * time * dot3(states.q[i], along).abs()
                        + mixed * turned * turned / 12.0)
                })
                .fold(0.0, f64::max);
            let own = OWN * dot3(whole, along) + FLOW * dot3(whole, pool.velocity).abs();
            error += pool.fraction * time * own + far;
        }
        (error / (ease * DIFFUSION_ERROR)).sqrt().ceil().max(1.0) as usize
    }
}

/// Error of a single stage, as a share of the duration times what a pathway gains in `q'Dq`: by the
/// step of the whole pulse alone, and by that step on top of the wavevector it came with.
const OWN: f64 = 0.1;
const AHEAD: f64 = 0.35;
/// The same for water that flows: a share of the duration times what the step of the whole pulse gains
/// in `q . v`.
const FLOW: f64 = 0.1;

/// A train worked out for one frequency of the water.
enum Kernel {
    Narrow(Sized<4>),
    Middle(Sized<8>),
    Wide(Sized<WIDEST>),
}

struct Sized<const W: usize> {
    stages: Vec<Stage<W>>,
    /// First component of each group, over all of them.
    groups: Vec<usize>,
    d: usize,
}

impl Kernel {
    /// `None` if this model or pulse has to go part by part.
    fn new(train: &Train, ops: &[RfOp], model: &VoxelModel, stages: usize) -> Option<Self> {
        let (c, b) = (model.water.len(), model.bound.len());
        let alone = train.parts.iter().all(|&(i, _)| ops[i].alone.is_some());
        let d = if alone { 3 } else { 3 * c + b };
        let fits = d <= WIDEST && train.parts.iter().all(|&(i, _)| ops[i].finite);
        fits.then(|| match d {
            ..=4 => Kernel::Narrow(Sized::new(train, ops, (c, b), alone, stages)),
            5..=8 => Kernel::Middle(Sized::new(train, ops, (c, b), alone, stages)),
            _ => Kernel::Wide(Sized::new(train, ops, (c, b), alone, stages)),
        })
    }

    fn stages(&self) -> usize {
        match self {
            Kernel::Narrow(kernel) => kernel.stages.len(),
            Kernel::Middle(kernel) => kernel.stages.len(),
            Kernel::Wide(kernel) => kernel.stages.len(),
        }
    }
}

pub(super) struct Env<'a> {
    /// How often the sequence is played, or `None` up to the steady state.
    pub(super) cycles: Option<usize>,
    /// How many times larger an error may be than `DIFFUSION_ERROR`, see `Node`.
    pub(super) ease: f64,
    pub(super) model: &'a VoxelModel,
    pub(super) ops: &'a [RfOp],
    pub(super) voxel: &'a Vec3,
}

/// Pathways go through a train together only if their wavevectors are equal but for rounding. With
/// the coarse raster of `Key` they would all get the wavevector of one of them. As faint pathways
/// come and go that is now one and then another, which moves strong ones to the next key and back,
/// and the steady state is never reached.
const FINER: f64 = 1e3;

/// Part of a pathway on the raster of a train: its transverse or stored part, or the conjugate of
/// that at the opposite wavevector.
struct Entry {
    /// What is left of wavevector and time, in the units of `Key` divided by `FINER`.
    class: [i64; 4],
    n: i64,
    row: usize,
    stored: bool,
    opposite: bool,
    rest: [f64; 4],
}

/// What a pathway carries after the train, before equal ones meet.
pub(super) struct Piece {
    pub(super) key: Key,
    pub(super) stored: bool,
    pub(super) q: Vec3,
    pub(super) tau_d: f64,
    /// Where its numbers begin.
    pub(super) at: usize,
}

/// `exp(-along(n))` for `count` steps from `first` on, where `along` is a quadratic function that is
/// nowhere negative. Then the ratio of two neighbours changes by the same factor each step. It starts
/// anew now and then, so that rounding does not add up.
fn fading(along: impl Fn(i64) -> f64, first: i64, count: usize) -> impl Iterator<Item = f64> {
    const ANEW: usize = 32;
    // Such a function is largest at one of the ends. Beyond this a number may become zero on the way
    // and stay so.
    const MOST: f64 = 300.0;
    let (mut now, mut ratio, mut by, mut direct) = (0.0, 0.0, 0.0, false);
    (0..count).map(move |i| {
        let n = first + i as i64;
        if i % ANEW == 0 {
            let [a, b, c] = [0, 1, 2].map(|k| along(n + k));
            direct = a.max(along(n + ANEW as i64)) > MOST;
            if !direct {
                (now, ratio, by) = ((-a).exp(), (a - b).exp(), (2.0 * b - a - c).exp());
            }
        } else if !direct {
            now *= ratio;
            ratio *= by;
        }
        if direct { (-along(n)).exp() } else { now }
    })
}

impl<const W: usize> Sized<W> {
    fn new(
        train: &Train,
        ops: &[RfOp],
        (c, b): (usize, usize),
        alone: bool,
        stages: usize,
    ) -> Self {
        let whole = 3 * c + b;
        let d = if alone { 3 } else { whole };
        let groups: Vec<usize> = if alone { (0..c).map(|w| 3 * w).collect() } else { vec![0] };
        let water = if alone { 1 } else { c };
        let count = train.parts.len();
        let steps = count - 1;
        let stages = stages.min(steps);
        let edges: Vec<usize> = (0..=stages).map(|i| i * steps / stages).collect();
        let stages = (edges.windows(2).enumerate())
            .map(|(i, edge)| {
                let from = if i == 0 { 0 } else { edge[0] + 1 };
                let real: Vec<_> = (train.parts[from..=edge[1]].iter())
                    .map(|&(op, phase)| real(&ops[op], c, b, phase))
                    .collect();
                let parts: Vec<Vec<Part<W>>> = (groups.iter())
                    .map(|&o| {
                        (real.iter())
                            .map(|(m, rest)| {
                                let mut part = Part { rows: [[0.0; W]; W], rest: [0.0; W] };
                                for r in 0..d {
                                    let row = &m[(o + r) * whole + o..][..d];
                                    part.rows[r][..d].copy_from_slice(row);
                                    part.rest[r] = rest[o + r];
                                }
                                part
                            })
                            .collect()
                    })
                    .collect();
                Stage::new(&parts, &vec![water; groups.len()], d, i > 0, train.dt)
            })
            .collect();
        Sized { stages, groups, d }
    }

    fn apply(&self, train: &Train, states: &mut States, scratch: &mut Scratch, env: &Env<'_>) {
        let (c, b) = (env.model.water.len(), env.model.bound.len());
        let unit = train.moved;
        // Whether the time since the pulse tells pathways apart, as `FreeStep::dephasing_dt`.
        let fades = env.model.water.iter().any(|w| w.r2_prime() > 0.0);
        let late = if fades { train.dt } else { 0.0 };
        let square = dot3(unit, unit);
        let entries = {
            let mut entries: Vec<Entry> = Vec::with_capacity(2 * states.len());
            for row in 0..states.len() {
                let (q, time) = (states.q[row], states.tau_d[row]);
                let along = if square > 0.0 { dot3(q, unit) / square } else { -time / late };
                let n = (along + 0.5 + 1e-6).floor();
                let mut rest =
                    [0, 1, 2, 3].map(|a| if a < 3 { q[a] - n * unit[a] } else { time + n * late });
                let mut n = n as i64;
                let fine = rest.map(|v| FINER * v);
                let key = Key::from_state([fine[0], fine[1], fine[2]], fine[3], 0, env.voxel);
                let opposite = key.is_mirrored();
                let class = if opposite { key.neg() } else { key };
                if opposite {
                    (rest, n) = (rest.map(|v| -v), -n);
                }
                let class = [class.0[0], class.0[1], class.0[2], class.0[3]];
                for (has, stored) in [(states.has_f(row), false), (states.has_z(row), true)] {
                    if has {
                        entries.push(Entry { class, n, row, stored, opposite, rest });
                    }
                }
            }
            entries.sort_unstable_by_key(|e| (e.class, e.n, e.row, e.stored));
            entries
        };
        let reach: usize = self.stages.iter().map(|s| s.reach).sum();
        // Pathways far apart on the raster do not meet, and what lies between them costs time.
        let far = 2 * reach as i64 + self.stages[0].size as i64;
        let clusters: Vec<&[Entry]> =
            entries.chunk_by(|a, b| a.class == b.class && b.n - a.n <= far).collect();
        let old = &*states;
        let work = |entries: &&[Entry]| self.cluster(train, entries, old, env, late);
        let done: Vec<(Vec<Piece>, Vec<C64>)> =
            if rayon::current_num_threads() > 1 && clusters.len() >= 8 {
                clusters.par_iter().map(work).collect()
            } else {
                clusters.iter().map(work).collect()
            };
        let (mut pieces, mut numbers) = (Vec::new(), Vec::new());
        for (more, own) in done {
            let shift = numbers.len();
            pieces.extend(more.into_iter().map(|p| Piece { at: p.at + shift, ..p }));
            numbers.extend(own);
        }
        debug_assert_eq!(c + b, old.z(0).len());
        states.replace(pieces, &numbers, scratch);
    }

    /// One group of pathways that lie close together on the raster.
    fn cluster(
        &self,
        train: &Train,
        entries: &[Entry],
        old: &States,
        env: &Env<'_>,
        late: f64,
    ) -> (Vec<Piece>, Vec<C64>) {
        let (c, b) = (env.model.water.len(), env.model.bound.len());
        let (unit, rest) = (train.moved, entries[0].rest);
        let mut first = entries[0].n;
        let count = (entries[entries.len() - 1].n - first) as usize + 1;
        let place = |n: i64| -> (Vec3, f64) {
            let n = n as f64;
            ([0, 1, 2].map(|a| rest[a] + n * unit[a]), rest[3] - n * late)
        };
        let mut groups = vec![vec![Cell::<W>::ZERO; count]; self.groups.len()];
        let into = C64::from_polar(1.0, -train.phase);
        let mut source = false;
        // Where each component lies: its group and place in there.
        let spot = |i: usize| {
            if self.groups.len() > 1 { (i / 3, i % 3) } else { (0, i) }
        };
        for e in entries {
            let at = (e.n - first) as usize;
            let mut put = |i: usize, v: C64| {
                let (group, i) = spot(i);
                let cell = &mut groups[group][at];
                cell.re[i] += v.re;
                cell.im[i] += v.im;
            };
            if e.stored {
                // Uniform magnetisation is its own opposite, so here goes half of it.
                let uniform = old.keys[e.row] == Key::ZERO;
                source |= uniform;
                let by = if uniform { 0.5 } else { 1.0 };
                for (i, v) in old.z(e.row).iter().enumerate() {
                    let v = if e.opposite { v.conj() } else { *v };
                    put(if i < c { 3 * i + 2 } else { 2 * c + i }, v.scale(by));
                }
            } else {
                for (w, v) in old.f(e.row).iter().enumerate() {
                    // F+ = x + iy and F- = x - iy.
                    let v = v.mul(into).scale(0.5);
                    let (v, y) = if e.opposite {
                        let v = v.conj();
                        (v, C64::new(-v.im, v.re))
                    } else {
                        (v, C64::new(v.im, -v.re))
                    };
                    put(3 * w, v);
                    put(3 * w + 1, y);
                }
            }
        }
        let water = &env.model.water;
        let still = water.iter().all(|w| w.diffusion == [[0.0; 3]; 3] && w.velocity == [0.0; 3]);
        // Diffusion makes a pathway smaller, and water that flows turns it.
        let mut smaller = Vec::new();
        let mut fade = |groups: &mut [Vec<Cell<W>>], first: i64, time: f64| {
            if still {
                return;
            }
            let count = groups[0].len();
            let mut last: Option<&[[f64; 3]; 3]> = None;
            for (w, pool) in water.iter().enumerate() {
                if last != Some(&pool.diffusion) {
                    let along = |n: i64| time * quad_form(place(n).0, &pool.diffusion);
                    smaller.clear();
                    smaller.extend(fading(along, first, count));
                    last = Some(&pool.diffusion);
                }
                let (group, at) = spot(3 * w);
                for (i, (cell, &by)) in groups[group].iter_mut().zip(&*smaller).enumerate() {
                    if pool.velocity == [0.0; 3] {
                        for k in at..at + 3 {
                            cell.re[k] *= by;
                            cell.im[k] *= by;
                        }
                    } else {
                        let q = place(first + i as i64).0;
                        let by = C64::from_polar(by, time * dot3(q, pool.velocity));
                        for k in at..at + 3 {
                            let v = C64::new(cell.re[k], cell.im[k]).mul(by);
                            (cell.re[k], cell.im[k]) = (v.re, v.im);
                        }
                    }
                }
            }
        };
        let mut work = Vec::new();
        let mut waits = 0.0;
        for stage in &self.stages {
            fade(&mut groups, first, waits + 0.5 * stage.time);
            waits = 0.5 * stage.time;
            for (i, group) in groups.iter_mut().enumerate() {
                *group = stage.apply(i, self.d, first, group, source, &mut work);
            }
            first -= stage.reach as i64;
        }
        fade(&mut groups, first, waits);

        // Pieces meet others of the same key, but only of a few groups.
        let floor = 0.1 * old.faint;
        let out = C64::from_polar(1.0, train.phase);
        let (mut pieces, mut numbers): (Vec<Piece>, Vec<C64>) = (Vec::new(), Vec::new());
        let points = groups[0].len();
        for (i, n) in (first..).take(points).enumerate() {
            // Most of the raster holds nothing. `x + iy` is at most twice the largest of the four.
            let holds = groups.iter().any(|group| {
                let cell = &group[i];
                cell.re.iter().chain(&cell.im).any(|v| v.is_nan() || v.abs() > 0.25 * floor)
            });
            if !holds && !source {
                continue;
            }
            let (q, time) = place(n);
            let get = |i_: usize| {
                let (group, k) = spot(i_);
                C64::new(groups[group][i].re[k], groups[group][i].im[k])
            };
            let key = Key::from_state(q, time, 0, env.voxel);
            let mut push =
                |key: Key, stored: bool, sign: f64, at: usize, numbers: &mut Vec<C64>| {
                    if key != Key::ZERO && !any_exceeds(&numbers[at..], floor) {
                        numbers.truncate(at);
                        return;
                    }
                    let (q, tau_d) = (q.map(|v| sign * v + 0.0), sign * time + 0.0);
                    pieces.push(Piece { key, stored, q, tau_d, at });
                };
            for sign in [1.0, -1.0] {
                let at = numbers.len();
                numbers.extend((0..c).map(|w| {
                    let (x, y) = (get(3 * w), get(3 * w + 1));
                    let turned = C64::new(-y.im, y.re).scale(sign);
                    let v = x.add(turned);
                    (if sign > 0.0 { v } else { v.conj() }).mul(out)
                }));
                push(if sign > 0.0 { key } else { key.neg() }, false, sign, at, &mut numbers);
            }
            let at = numbers.len();
            let mirrored = key.is_mirrored();
            numbers.extend((0..c + b).map(|i| {
                let v = get(if i < c { 3 * i + 2 } else { 2 * c + i });
                match key {
                    Key::ZERO => C64::new(2.0 * v.re, 0.0),
                    _ if mirrored => v.conj(),
                    _ => v,
                }
            }));
            let (key, sign) = if mirrored { (key.neg(), -1.0) } else { (key, 1.0) };
            push(key, true, sign, at, &mut numbers);
        }
        (pieces, numbers)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{rf::build_rf_op, timeline::cut_selective};
    use super::*;
    use crate::tests::preset;
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse, Sequence};

    /// Two pulses of a lopsided shape under a gradient, each with its own phase, a readout and a
    /// spoiler along another axis. The second gradient that rephases is off on purpose, so that
    /// pathways of both pulses do not share one raster.
    fn sequence(degrees: f64, gradient: Vec3, spoiler: f64) -> Sequence {
        let mut seq =
            vlab_pulseq::seq::parse(include_str!("../../../tests/seq/one_set_in_a_dip.seq"), 7.0)
                .unwrap();
        (seq.blocks, seq.rf, seq.gradients, seq.adc) = (vec![], vec![], vec![], vec![]);
        seq.block_labels.clear();
        seq.b0_offsets.clear();
        seq.definitions.retain(|name, _| name == "VoxelSize");
        seq.definitions.insert("VoxelSize".into(), "0.0016 0.0016 0.0016".into());
        let (samples, dt) = (100, 20e-6);
        let mut constant = |duration: f64, g: Vec3| {
            g.map(|g| {
                (g != 0.0).then(|| {
                    seq.gradients.push(vec![(0.0, g), (duration, g)]);
                    seq.gradients.len() - 1
                })
            })
        };
        for (i, phase) in [0.4_f64, 2.1].into_iter().enumerate() {
            let shape: Vec<f64> = (0..samples)
                .map(|k| {
                    let t = (k as f64 + 0.5) / samples as f64;
                    (PI * t).sin().powi(2) * (1.0 + 0.6 * (5.0 * t).sin())
                })
                .collect();
            let area: f64 = shape.iter().sum::<f64>() * dt;
            let peak = degrees.to_radians() / (GAMMA * area);
            let b1 = (shape.iter().enumerate())
                .map(|(k, v)| {
                    let turn = phase + 0.01 * k as f64;
                    (peak * v * turn.cos(), peak * v * turn.sin())
                })
                .collect();
            let duration = samples as f64 * dt;
            let rf = Rf { dt, b1 };
            seq.rf.push(RfEvent {
                delay: 0.0,
                rf,
                center: None,
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            let under = constant(duration, gradient);
            seq.blocks.push(Block { duration, rf: Some(i), gradients: under, adc: None });
            let back = constant(1e-3, gradient.map(|g| -(1.0 + 0.07 * i as f64) * g));
            seq.blocks.push(Block { duration: 1e-3, rf: None, gradients: back, adc: None });
            seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
            seq.blocks.push(Block { duration: 2e-3, rf: None, gradients: [None; 3], adc: Some(i) });
            let spoil = constant(3e-3, [0.0, spoiler, 0.3 * spoiler]);
            seq.blocks.push(Block { duration: 0.02, rf: None, gradients: spoil, adc: None });
        }
        seq
    }

    /// Exchanging pools without T2' or diffusion, and what each case adds to that.
    fn models() -> Vec<(&'static str, VoxelModel, f64)> {
        let mut still = preset("myelin_mt");
        for w in &mut still.water {
            w.t2star = w.t2;
            w.diffusion = [[0.0; 3]; 3];
        }
        let mut single = still.clone();
        single.water.remove(0);
        single.water[0].t2star = 0.02;
        (single.bound, single.water_exchange, single.bound_exchange) = (vec![], vec![], vec![]);
        single.water[0].fraction = 1.0;
        let mut moving = still.clone();
        for w in &mut moving.water {
            // Fast, so that it counts during a short pulse.
            w.diffusion = WaterPool::iso_diffusion(25.0);
        }
        let mut wide = still.clone();
        wide.bound[0].lineshape = Lineshape::SuperLorentz;
        let mut many = still.clone();
        for shift in [40.0, -25.0] {
            let mut pool = many.water[0].clone();
            pool.fraction /= 3.0;
            pool.freq_offset_hz += shift;
            pool.name = format!("myelin {shift}");
            many.water.push(pool);
        }
        many.water[0].fraction /= 3.0;
        let mut apart = still.clone();
        (apart.bound, apart.water_exchange, apart.bound_exchange) = (vec![], vec![], vec![]);
        apart.water[1].diffusion = WaterPool::iso_diffusion(20.0);
        let mut alike = apart.clone();
        for w in &mut alike.water {
            (w.t1, w.t2, w.t2star, w.diffusion) = (1.0, 0.04, 0.04, [[0.0; 3]; 3]);
        }
        let mut flowing = still.clone();
        flowing.water[0].velocity = [0.0, 0.0, 0.004];
        vec![
            ("flow", flowing, DIFFUSION_ERROR),
            ("pools apart", apart, DIFFUSION_ERROR),
            ("alike", alike, 1e-8),
            ("exchange", still, 1e-8),
            ("t2 prime", single, 1e-8),
            ("super-lorentz", wide, 1e-8),
            ("four pools", many, 1e-8),
            ("diffusion", moving, DIFFUSION_ERROR),
        ]
    }

    /// Largest difference with the parts one by one, over everything that comes out.
    fn gap(seq: &Sequence, model: &VoxelModel, b0: f64, cycles: Option<usize>) -> (f64, f64) {
        let experiment = Experiment::new(seq).unwrap();
        let mut prepared = experiment.prepare(model, 1.1).unwrap();
        let trains = prepared.single().timeline.trains.len();
        assert_eq!(trains, 2, "both pulses go in one go");
        let fast = prepared.at(b0, cycles, false).unwrap();
        prepared.single_mut().timeline.trains.clear();
        let slow = prepared.at(b0, cycles, false).unwrap();
        assert_eq!(fast.warnings, slow.warnings);
        assert_ne!(fast.total, slow.total, "the parts went one by one after all");
        let complex = |o: &Output| -> Vec<f64> {
            let all = o.total.iter().chain(o.compartments.iter().flatten());
            let stored = o.longitudinal.iter().chain(&o.bound_mz).flatten().copied();
            all.flat_map(|v| [v.0, v.1]).chain(stored).collect()
        };
        let (fast, slow) = (complex(&fast), complex(&slow));
        let most = fast.iter().zip(&slow).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        (most, slow[0].hypot(slow[1]))
    }

    #[test]
    fn a_train_does_what_its_parts_do_one_by_one() {
        let cases: Vec<_> = models()
            .into_iter()
            .flat_map(|m| {
                [
                    (35.0, [0.0, 0.0, 0.006], 0.004, Some(2)),
                    (170.0, [0.0, 0.0, -0.004], 0.0, Some(1)),
                    (90.0, [0.003, 0.0, 0.004], 0.01, Some(1)),
                ]
                .map(|c| (m.clone(), c))
            })
            .collect();
        cases.par_iter().for_each(|((name, model, most), (degrees, g, spoiler, cycles))| {
            let seq = sequence(*degrees, *g, *spoiler);
            let (gap, signal) = gap(&seq, model, 23.0, *cycles);
            assert!(gap < *most, "{name} at {degrees} degrees: {gap:.1e}");
            assert!(signal > 1e-3, "{name} at {degrees} degrees gives no signal");
        });
    }

    /// Pathways with almost the same wavevector stay apart. When they shared one, it depended on the
    /// faintest of them, strong pathways went back and forth between two keys, and there was no
    /// steady state within `MAX_STEADY_CYCLES`. A spin echo with a sinc of 180 degrees and a
    /// spoiler along the same axis; `test_slice_selection.py` checks its signal.
    #[test]
    fn a_refocused_slice_settles() {
        let text = include_str!("../../../tests/seq/refocused_slice.seq");
        let seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
        let mut model = preset("myelin_mt");
        for (w, (t1, t2)) in model.water.iter_mut().zip([(1.0, 0.012), (2.6, 0.052)]) {
            (w.t1, w.t2, w.t2star, w.diffusion) = (t1, t2, t2, [[0.0; 3]; 3]);
        }
        let experiment = Experiment::new(&seq).unwrap();
        let prepared = experiment.prepare(&model, 1.2).unwrap();
        assert!(!prepared.single().timeline.trains.is_empty());
        let cycles = prepared.at(10.0, None, false).unwrap().cycles_run;
        assert!(cycles < 60, "{cycles} cycles");
    }

    /// What a pulse in parts does at one place, with the gradient between them.
    fn played(parts: &[Stretch], model: &VoxelModel, rate: f64) -> Vec<f64> {
        let (c, b) = (model.water.len(), model.bound.len());
        let mut m: Vec<f64> = model.water.iter().flat_map(|w| [0.0, 0.0, w.fraction]).collect();
        m.extend(model.bound.iter().map(|b| b.pool_ratio));
        let mut elapsed = 0.0;
        // A higher frequency turns the other way than a phase.
        let turn = |m: &mut [f64], angle: f64| {
            for w in 0..c {
                let v = C64::new(m[3 * w], m[3 * w + 1]).mul(C64::from_polar(1.0, -angle));
                (m[3 * w], m[3 * w + 1]) = (v.re, v.im);
            }
        };
        for part in parts {
            let half = part.rf.duration() / 2.0;
            let phase = 2.0 * PI * part.carrier * (elapsed + if part.between { half } else { 0.0 });
            let (by, rest) = real(&build_rf_op(model, part, 1.0, 0.0).unwrap(), c, b, phase);
            turn(&mut m, rate * half);
            m = (by.chunks(m.len()).zip(&rest))
                .map(|(row, rest)| rest + row.iter().zip(&m).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            turn(&mut m, rate * half);
            elapsed += 2.0 * half;
        }
        m
    }

    /// The parts of a pulse on a slice far from the isocentre against the pulse sample by sample. With
    /// the carrier inside the parts that took five times as many as in the isocentre.
    #[test]
    fn a_slice_far_away_needs_no_more_parts() {
        let model = preset("myelin_mt");
        let (gradient, offset) = (13_090.0, 1_666.0);
        let pulse = |offset: f64| {
            let b1 = (0..400).map(|k| {
                let t = (k as f64 + 0.5) / 200.0 - 1.0;
                let size =
                    9e-6 * (3.0 * PI * t).sin() / (3.0 * PI * t) * (0.5 * PI * t).cos().powi(2);
                let turn = 2.0 * PI * offset * (k as f64 + 0.5) * 1e-5;
                (size * turn.cos(), size * turn.sin())
            });
            let rf = Rf { dt: 1e-5, b1: b1.collect() };
            Stretch::whole(&rf, offset).for_bound(&model, &mut Default::default())
        };
        let (near, _) = cut_selective(pulse(0.0), 1.0, gradient, 1.0, &mut vec![]);
        let (far, enough) = cut_selective(pulse(offset), 1.0, gradient, 1.0, &mut vec![]);
        assert!(enough && far.len() as f64 <= 1.3 * near.len() as f64, "{} parts", far.len());
        // One sample per part, with the carrier inside it.
        let (exact, _) = pulse(offset).split_every(4, 1);
        for i in -4..=4 {
            let rate = gradient * i as f64 / 4.0;
            let (got, wanted) = (played(&far, &model, rate), played(&exact, &model, rate));
            for (k, (a, b)) in got.iter().zip(&wanted).enumerate() {
                assert!((a - b).abs() < 5e-4, "component {k} at {rate}: {a} for {b}");
            }
        }
        let inside = played(&exact, &model, -2.0 * PI * offset);
        assert!(
            inside[3].hypot(inside[4]) > 0.3,
            "the slice is not where it should be: {inside:?}"
        );
    }

    /// Also where it starts or ends with numbers too small for a double.
    #[test]
    fn fading_by_steps_equals_the_exponential() {
        for (rate, middle) in [(1e-6, 0.0), (1e-3, 40.3), (0.02, 150.0), (3.0, 99.5), (0.0, 0.0)] {
            let along = |n: i64| rate * (n as f64 - middle).powi(2);
            for (i, seen) in fading(along, -7, 230).enumerate() {
                let true_ = (-along(i as i64 - 7)).exp();
                assert!((seen - true_).abs() < 1e-13 + 1e-11 * true_, "{rate} {i}: {seen} {true_}");
            }
        }
    }

    #[test]
    fn the_transform_goes_there_and_back() {
        let turns: Vec<(f64, f64)> =
            (0..32).map(|i| (2.0 * PI * i as f64 / 32.0).sin_cos()).map(|(s, c)| (c, s)).collect();
        let start: Vec<Cell<4>> = (0..32)
            .map(|i| Cell {
                re: std::array::from_fn(|k| ((i * 7 + k) % 11) as f64),
                im: std::array::from_fn(|k| ((i * 5 + 3 * k) % 13) as f64),
            })
            .collect();
        let mut cells = start.clone();
        forward(&mut cells, &turns);
        for (i, cell) in cells.iter().enumerate() {
            let place = i.reverse_bits() >> (usize::BITS - 5);
            let sum = (start.iter().enumerate()).fold(C64::ZERO, |sum, (n, v)| {
                let (c, s) = turns[n * place % 32];
                sum.add(C64::new(v.re[2], v.im[2]).mul(C64::new(c, -s)))
            });
            assert!(sum.sub(C64::new(cell.re[2], cell.im[2])).norm() < 1e-10);
        }
        backward(&mut cells, &turns);
        for (a, b) in cells.iter().zip(&start) {
            for k in 0..4 {
                assert!((a.re[k] / 32.0 - b.re[k]).abs() < 1e-12);
                assert!((a.im[k] / 32.0 - b.im[k]).abs() < 1e-12);
            }
        }
    }
}
