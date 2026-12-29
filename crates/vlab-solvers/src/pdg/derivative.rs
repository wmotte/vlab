//! Differentiate each finite pulse once in forward mode. The graph pulls the readout
//! weights back through every use of that pulse, including uses in previous cycles.
use super::{C, Dist, PulseTemplate};
use std::{
    f64::consts::TAU,
    ops::{Add, Div, Mul, Sub},
};
use vlab_primitives::complex::{cadd, cconj, cmul, cscale};
use vlab_primitives::lanes::Num;
use vlab_primitives::mt::{self, TwoPool};

#[derive(Clone, Copy)]
struct Dual(f64, f64);

impl Add for Dual {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1.mul_add(b.0, self.0 * b.1))
    }
}
impl Div for Dual {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let q = self.0 / b.0;
        Self(q, (self.1 - q * b.1) / b.0)
    }
}
impl Num for Dual {
    fn splat(v: f64) -> Self {
        Self(v, 0.)
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self(Num::mul_add(self.0, a.0, b.0), self.1.mul_add(a.0, self.0.mul_add(a.1, b.1)))
    }
    fn neg_mul_add(self, a: Self, b: Self) -> Self {
        Self(-self.0, -self.1).mul_add(a, b)
    }
    fn sin_cos_turns(self) -> (Self, Self) {
        let (s, c) = self.0.sin_cos_turns();
        (Self(s, TAU * c * self.1), Self(c, -TAU * s * self.1))
    }
    fn sqrt(self) -> Self {
        let x = self.0.sqrt();
        Self(x, self.1 / (2. * x))
    }
    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e, e * self.1)
    }
    fn largest(self) -> f64 {
        self.0.largest()
    }
    // A black-box scalar function has no derivative. Propagate an invalid tangent
    // if one is ever added to the pulse propagator.
    fn map_indexed(self, mut f: impl FnMut(usize, f64) -> f64) -> Self {
        Self(f(0, self.0), f64::NAN)
    }
}

impl PulseTemplate {
    fn dual_map(
        &self,
        pools: &TwoPool,
        scale: Dual,
        set: &super::PdgSettings,
        z: f64,
    ) -> mt::Map<Dual> {
        let offset = |i| self.offset(i, set.b0_hz, z);
        let super_line = pools.has_bound() && set.lineshape == mt::Lineshape::SuperLorentz;
        let mut m = if super_line {
            mt::PulseSteps::scaled_super_map(pools, &self.rf, scale, offset)
        } else {
            mt::PulseSteps::scaled_map(pools, &self.rf, scale, offset, self.parts(pools))
        };
        if let Some(lead) = self.lead.as_ref().filter(|_| !super_line) {
            let prev = lead.dual_map(pools, scale, set, z);
            let [x, y] = [3, 4].map(|r| prev[r][5] / prev[5][5]);
            for row in &mut m {
                row[5] = row[5] + x * row[3] + y * row[4];
            }
        }
        let (s, c) = (TAU * self.carrier_hz * self.carrier_s).sin_cos();
        mt::turn_two_rows(&mut m, 0, (Dual::splat(s), Dual::splat(c)));
        m
    }

    pub(super) fn with_derivatives(
        &self,
        pools: &TwoPool,
        set: &super::PdgSettings,
        z: f64,
        control: C,
    ) -> (mt::Map, [mt::Map4; 2]) {
        let mut m = self.dual_map(pools, Dual(set.b1 * control[0], set.b1), set, z);
        // Changing RF phase by p conjugates the map by Rz(p). The receiver stays fixed.
        let (s, c) = control[1].sin_cos();
        mt::turn_two_rows(&mut m, 0, (Dual::splat(s), Dual::splat(c)));
        mt::turn_two_cols(&mut m, 0, (Dual::splat(-s), Dual::splat(c)));
        let v = m.map(|row| row.map(|x| x.0));
        let scale = [0, 1, 2, 5].map(|i| [0, 1, 2, 5, 6].map(|j| m[i][j].1));
        let phase = [0, 1, 2, 5].map(|i| {
            [0, 1, 2, 5, 6].map(|j| {
                let left = match i {
                    0 => -v[1][j],
                    1 => v[0][j],
                    _ => 0.,
                };
                let right = match j {
                    0 => v[i][1],
                    1 => -v[i][0],
                    _ => 0.,
                };
                left - right
            })
        });
        (v, [scale, phase])
    }
}

/// Each pair gives dL/d(amplitude multiplier) and dL/d(phase in radians).
/// Entries follow RF occurrences in the Pulseq blocks, even when they share an RF ID.
#[derive(Debug)]
pub struct RfVjp {
    pub signal: super::PdgResult,
    pub gradient: Vec<[f64; 2]>,
    /// Per free interval, derivatives per second and per cycle/m on x, y and z.
    pub free_gradient: Vec<[f64; 4]>,
}

type Id = u32;
#[derive(Clone, Copy)]
enum Link {
    Shift { from: Id, to: Id },
    Store { from: Id, to: Id },
}

struct Pulse {
    from: [Id; 3],
    zero: bool,
    v: [[f64; 4]; 2],
}

// Each stage replaces the entire state. Its input IDs can therefore be reused
// for the next output, provided we keep both sides separate during reversal.
enum Stage {
    Free { first: usize, step: usize, rot: C, m: [[f64; 2]; 2] },
    Pulse { first: usize, map: usize, pulse: usize },
}

struct Readout {
    stage: usize,
    end: usize,
}

#[derive(Default)]
struct Adjoints {
    values: Vec<C>,
    moments: Vec<[C; 4]>,
}

impl Adjoints {
    fn reset(&mut self, n: usize, joint: bool) {
        self.values.clear();
        self.values.resize(n, [0.; 2]);
        if joint {
            self.moments.clear();
            self.moments.resize(n, [[0.; 2]; 4]);
        }
    }
}

/// The graph is recorded before the loss supplies complex readout weights.
/// Each readout occupies a consecutive range of seeds, including empty ranges.
#[derive(Default)]
pub(super) struct Deferred {
    pub steps: Vec<super::Step>,
    pub maps: Vec<mt::Map>,
}

/// Saved derivative of a complex PDG signal. All data are owned. Multiple
/// losses can reuse this graph without repeating the simulation.
pub struct Pullback {
    tape: Tape<'static>,
    graph: Box<Deferred>,
    pub(super) offsets: Vec<(f64, Pullback)>,
    pools: TwoPool,
    set: super::PdgSettings,
    voxel: [f64; 3],
    r2: f64,
}

pub struct Gradients<'a> {
    pub rf: &'a [C],
    pub free: &'a [[f64; 4]],
}

impl Pullback {
    pub(super) fn new(
        mut tape: Tape<'_>,
        pools: TwoPool,
        set: super::PdgSettings,
        voxel: [f64; 3],
        r2: f64,
    ) -> Self {
        let graph = tape.deferred.take().expect("deferred trace");
        // No references to the caller's controls or sequence survive forward.
        Self {
            tape: Tape { weights: &[], deltas: &[], ..tape },
            graph,
            offsets: Vec::new(),
            pools,
            set,
            voxel,
            r2,
        }
    }

    /// Budget all retained graphs together, including the adjoint buffers
    /// allocated on first use. Each control occurs once per graph.
    pub(super) fn work(&self) -> usize {
        let t = &self.tape;
        t.operations()
            .max(t.seeds.len())
            .max(t.total_slots / if t.free.is_empty() { 4 } else { 1 })
            .max(self.graph.steps.len())
            .max(self.graph.maps.len().saturating_mul(8))
    }

    /// Derivatives of Re(sum(conj(weights) * signal)) in the original units.
    pub fn backward(
        &mut self,
        weights: &[C],
    ) -> Result<Gradients<'_>, vlab_primitives::error::Error> {
        use vlab_primitives::error::Kind;
        if weights.len() != self.tape.reads.len()
            || !weights.iter().flatten().all(|v| v.is_finite())
        {
            return Err(Kind::Usage.error("expected a finite complex weight per readout"));
        }
        let env = super::layer::LayerEnv {
            steps: &self.graph.steps,
            pulse_maps: &self.graph.maps,
            pools: &self.pools,
            n_readouts: weights.len(),
            voxel: self.voxel,
            r2_prime_per_s: self.r2,
            diff_scale: self.set.diffusion_m2_s * TAU * TAU,
            set: &self.set,
        };
        self.tape.reverse_seeded(&env, None, Some(weights));
        if !self.offsets.is_empty() {
            let mut norm = 1.;
            for (p, g) in &mut self.offsets {
                let part = g.backward(weights)?;
                norm += *p;
                for (sum, &v) in self
                    .tape
                    .gradient
                    .iter_mut()
                    .flatten()
                    .zip(part.rf.iter().flatten())
                    .chain(self.tape.free.iter_mut().flatten().zip(part.free.iter().flatten()))
                {
                    *sum += *p * v;
                }
            }
            for v in
                self.tape.gradient.iter_mut().flatten().chain(self.tape.free.iter_mut().flatten())
            {
                *v /= norm;
            }
        }
        if !self.tape.finite() {
            return Err(Kind::Unsettled.error("nonfinite PDG pullback"));
        }
        Ok(Gradients { rf: &self.tape.gradient, free: &self.tape.free })
    }
}

/// Slot zero denotes a structurally absent component. An RF rotation creates
/// slots even for vanishing values, e.g. Mz after a perfect 90 degree pulse.
#[derive(Default)]
pub(super) struct Tape<'a> {
    pub deltas: &'a [[f64; 4]],
    pub free: Vec<[f64; 4]>,
    pub weights: &'a [C],
    pub deferred: Option<Box<Deferred>>,
    pub occurrences: Vec<usize>,
    pub derivatives: Vec<[mt::Map4; 2]>,
    pub gradient: Vec<C>,
    stages: Vec<(usize, Stage)>,
    links: Vec<Link>,
    pulses: Vec<Pulse>,
    // Only diffusion makes these propagators depend on the pathway.
    rotations: Vec<C>,
    stores: Vec<[[f64; 2]; 2]>,
    reads: Vec<Readout>,
    total_slots: usize,
    slots: usize,
    seeds: Vec<(Id, C)>,
    slopes: Vec<[C; 4]>,
    // One transverse value per shift, two longitudinal values per store.
    inputs: Vec<C>,
    geometry: Vec<([f64; 3], bool)>,
    adj: Adjoints,
    next: Adjoints,
    boundary: Vec<Boundary>,
    previous: Vec<f64>,
    checks: usize,
    next_check: usize,
}
impl<'a> Tape<'a> {
    pub fn new(weights: &'a [C], n: usize, deltas: &'a [[f64; 4]], nf: usize) -> Self {
        let mut tape = Self {
            weights,
            deltas,
            free: vec![[0.; 4]; nf],
            slots: 1,
            total_slots: 1,
            ..Default::default()
        };
        tape.gradient.resize(n, [0.; 2]);
        tape
    }
    fn operations(&self) -> usize {
        self.links.len() + self.pulses.len()
    }
    pub fn begin_free(&mut self, step: usize, rot: C, m: [[f64; 2]; 2]) {
        // Before excitation there are no differentiable inputs. An idle
        // interval creates no links and must not consume space per cycle.
        if self.slots == 1 {
            return;
        }
        self.stages.push((self.slots, Stage::Free { first: self.links.len(), step, rot, m }));
        self.slots = 1;
    }
    pub fn begin_pulse(&mut self, map: usize, part: usize) {
        self.stages.push((
            self.slots,
            Stage::Pulse { first: self.pulses.len(), map, pulse: self.occurrences[part] },
        ));
        self.slots = 1;
    }
    pub fn fits(&self, n: usize) -> bool {
        // At most three operations and four complex adjoints per incoming state.
        self.operations() + 3 * n <= 1_000_000
            && self.seeds.len() + 2 * n <= 1_000_000
            && self.total_slots + 4 * n <= if self.free.is_empty() { 4_000_000 } else { 1_500_000 }
    }
    fn alloc(&mut self, n: usize) -> Id {
        let id = self.slots;
        self.slots += n;
        self.total_slots += n;
        id as Id
    }
    pub fn shift(&mut self, from: Id, to: &mut Id, rot: Option<C>) {
        if *to == 0 {
            *to = self.alloc(1);
        }
        self.links.push(Link::Shift { from, to: *to });
        if let Some(rot) = rot {
            self.rotations.push(rot);
        }
    }
    pub fn store(&mut self, from: Id, to: &mut Id, m: Option<[[f64; 2]; 2]>) {
        if from != 0 {
            *to = self.alloc(2);
            self.links.push(Link::Store { from, to: *to });
            if let Some(m) = m {
                self.stores.push(m);
            }
        }
    }
    pub fn pulse<const N: usize>(&mut self, d: &mut Dist<N>, zero: bool, v: [[f64; 4]; 2]) {
        let from = [d.ids[0], d.ids[1], d.ids[2]];
        let to = self.alloc(4);
        d.ids[0] = to;
        d.ids[1] = if zero { 0 } else { to + 1 };
        d.ids[2] = to + 2;
        self.pulses.push(Pulse { from, zero, v });
    }
    pub fn reset_layer(&mut self) {
        self.links.clear();
        self.stages.clear();
        self.pulses.clear();
        self.rotations.clear();
        self.stores.clear();
        self.total_slots = 1;
        self.inputs.clear();
        self.geometry.clear();
        self.slots = 1;
        self.previous.clear();
        self.next_check = 0;
        self.checks = 0;
    }
    /// Retain the graph of one cycle. At equilibrium the state inherits its
    /// derivative from the preceding cycle through the same linear map.
    pub fn checkpoint<const N: usize>(&mut self, states: &mut super::StateMap<N>) {
        self.reset_layer();
        self.boundary.clear();
        for (&key, d) in states.iter_mut() {
            for (j, id) in d.ids.iter_mut().enumerate() {
                if *id != 0 {
                    *id = self.alloc(if j == 2 { 2 } else { 1 });
                }
            }
            self.boundary.push(Boundary {
                key,
                values: [d.fp, d.fm, d.zw, d.zb],
                start: ids([d.ids[0], d.ids[1], d.ids[2]]),
                ..Default::default()
            });
        }
    }

    /// Solve lambda = readout_seed + A^T lambda by iteration. Compare all
    /// boundary states and adjoints, even those invisible at the last echo.
    pub fn stationary<const N: usize>(
        &mut self,
        states: &super::StateMap<N>,
        env: &super::layer::LayerEnv<'_>,
        slice: Option<(usize, f64, f64)>,
    ) -> Result<bool, vlab_primitives::error::Error> {
        if self.boundary.len() != states.len() {
            return Ok(false);
        }
        let tol = env.set.steady_tol.min(1e-12);
        for b in &mut self.boundary {
            let Some(d) = states.get(&b.key) else {
                return Ok(false);
            };
            b.end = ids([d.ids[0], d.ids[1], d.ids[2]]);
            if b.start.iter().zip(b.end).any(|(&i, j)| (i == 0) != (j == 0))
                || b.values
                    .iter()
                    .flatten()
                    .zip([d.fp, d.fm, d.zw, d.zb].into_iter().flatten())
                    .any(|(x, y)| (x - y).abs() > tol)
            {
                return Ok(false);
            }
        }
        let joint = !self.free.is_empty();
        for _ in 0..env.set.max_cycles {
            self.reverse(env, slice);
            let mut settled = true;
            for b in &mut self.boundary {
                for (i, &id) in b.start.iter().enumerate() {
                    if id == 0 {
                        continue;
                    }
                    for axis in 0..if joint { 5 } else { 1 } {
                        let x = if axis == 0 {
                            self.adj.values[id as usize]
                        } else {
                            self.adj.moments[id as usize][axis - 1]
                        };
                        let old = &mut b.dual[i][axis];
                        for j in 0..2 {
                            settled &= (old[j] - x[j]).abs() <= tol * (1. + x[j].abs());
                        }
                        *old = x;
                    }
                }
            }
            if settled {
                return Ok(true);
            }
        }
        Err(vlab_primitives::error::Kind::Unsettled
            .error("PDG steady-state adjoint failed to converge"))
    }

    pub fn end_readout(&mut self) {
        // Only a deferred loss needs an index for an empty readout.
        if self.deferred.is_none() && self.seeds.len() == self.reads.last().map_or(0, |r| r.end) {
            return;
        }
        self.reads.push(Readout { stage: self.stages.len(), end: self.seeds.len() });
    }

    pub fn begin_cycle(&mut self) {
        self.reads.clear();
        self.seeds.clear();
        self.slopes.clear();
    }
    pub fn path(&mut self, k: [f64; 3], v: C, b: Option<C>, origin: bool, diffusion: bool) {
        let rest = if origin { 1. } else { 0. };
        self.inputs.push([v[0] - rest, v[1]]);
        if let Some(b) = b {
            self.inputs.push([b[0] - rest, b[1]]);
        }
        if diffusion {
            self.geometry.push((k, origin));
        }
    }
    pub fn read(
        &mut self,
        id: Id,
        seed: C,
        weight: f64,
        u: [f64; 3],
        voxel: [f64; 3],
        line: [f64; 2],
    ) {
        if id == 0 || seed == [0.; 2] {
            return;
        }
        self.seeds.push((id, cscale(seed, weight)));
        if !self.free.is_empty() {
            let factors = u.map(super::sinc_cycles);
            let mut dw = [[0.; 2]; 4];
            // Symmetric derivative at the cusp of the Lorentzian envelope.
            dw[0] = cscale(seed, weight * line[1]);
            for i in 0..3 {
                let other = factors[(i + 1) % 3] * factors[(i + 2) % 3];
                dw[1 + i] = cscale(seed, line[0] * other * voxel[i] * sinc_slope(u[i]));
            }
            self.slopes.push(dw);
        }
    }
    pub fn finite(&self) -> bool {
        self.values().all(f64::is_finite)
    }
    fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.gradient.iter().flatten().chain(self.free.iter().flatten()).copied()
    }
    pub fn settled(
        &mut self,
        env: &super::layer::LayerEnv<'_>,
        slice: Option<(usize, f64, f64)>,
        cycle: usize,
    ) -> bool {
        if cycle < self.next_check {
            return false;
        }
        self.reverse(env, slice);
        let tol = env.set.steady_tol.min(1e-10);
        let same = !self.previous.is_empty()
            && self
                .values()
                .zip(&self.previous)
                .all(|(a, b)| (a - b).abs() <= tol * (1. + a.abs()));
        self.checks = if same { self.checks + 1 } else { 0 };
        // Check at separated cycles, then at adjacent ones to detect oscillations.
        self.next_check = if same { cycle + 1 } else { cycle + 1 + cycle / 3 };
        self.previous.clear();
        self.previous
            .extend(self.gradient.iter().flatten().chain(self.free.iter().flatten()).copied());
        self.checks >= 3
    }
    pub fn reverse(&mut self, env: &super::layer::LayerEnv<'_>, slice: Option<(usize, f64, f64)>) {
        self.reverse_seeded(env, slice, None);
    }

    fn reverse_seeded(
        &mut self,
        env: &super::layer::LayerEnv<'_>,
        slice: Option<(usize, f64, f64)>,
        loss: Option<&[C]>,
    ) {
        let joint = !self.free.is_empty();
        self.gradient.fill([0.; 2]);
        self.free.fill([0.; 4]);
        self.adj.reset(self.slots, joint);
        for b in &self.boundary {
            for (i, &id) in b.end.iter().enumerate() {
                if id == 0 {
                    continue;
                }
                add(&mut self.adj.values, id, b.dual[i][0]);
                if joint {
                    self.adj.moments[id as usize].copy_from_slice(&b.dual[i][1..]);
                }
            }
        }
        // A readout can share a stage with other readouts or have no
        // seeds. Add them in acquisition order, before later contributions.
        let mut unread = self.reads.len();
        let mut seed = |stage: usize, adj: &mut Adjoints| {
            let end = unread;
            while unread > 0 && self.reads[unread - 1].stage == stage {
                unread -= 1;
            }
            for r in unread..end {
                let start = if r == 0 { 0 } else { self.reads[r - 1].end };
                for i in start..self.reads[r].end {
                    let (id, value) = self.seeds[i];
                    let apply = |v| if let Some(weights) = loss { cmul(weights[r], v) } else { v };
                    add(&mut adj.values, id, apply(value));
                    if joint {
                        accumulate(&mut adj.moments, id, self.slopes[i].map(apply));
                    }
                }
            }
        };
        seed(self.stages.len(), &mut self.adj);
        let mut values = self.inputs.iter().rev().copied();
        let mut geometry = self.geometry.iter().rev().copied();
        let mut path = |step, store| {
            let (k, origin) =
                if env.diff_scale > 0. { geometry.next().unwrap() } else { ([0.; 3], false) };
            let b = if store { values.next().unwrap() } else { [0.; 2] };
            Path { step, k, origin, v: values.next().unwrap(), b }
        };
        let mut rotations = self.rotations.iter().rev();
        let mut stores = self.stores.iter().rev();
        let mut link_end = self.links.len();
        let mut pulse_end = self.pulses.len();
        for (index, &(inputs, ref stage)) in self.stages.iter().enumerate().rev() {
            std::mem::swap(&mut self.adj, &mut self.next);
            self.adj.reset(inputs, joint);
            seed(index, &mut self.adj);
            let get = |id: Id| self.next.values[id as usize];
            let moments = &mut self.adj.moments;
            match *stage {
                Stage::Free { first, step, rot, m } => {
                    for &link in self.links[first..link_end].iter().rev() {
                        match link {
                            Link::Shift { from, to } => {
                                let rot = if env.diff_scale > 0. {
                                    *rotations.next().unwrap()
                                } else {
                                    rot
                                };
                                let a = get(to);
                                if joint {
                                    let path = path(step, false);
                                    let upstream = path.shift(
                                        env,
                                        slice,
                                        rot,
                                        a,
                                        self.next.moments[to as usize],
                                        &mut self.free,
                                    );
                                    accumulate(moments, from, upstream);
                                }
                                add(&mut self.adj.values, from, cmul(a, cconj(rot)));
                            }
                            Link::Store { from, to } => {
                                let m =
                                    if env.diff_scale > 0. { *stores.next().unwrap() } else { m };
                                let (a, b) = (get(to), get(to + 1));
                                if joint {
                                    let path = path(step, true);
                                    let dm = path.store(env, m, [a, b], &mut self.free);
                                    let [x, y] =
                                        [to, to + 1].map(|id| &self.next.moments[id as usize]);
                                    for j in 0..2 {
                                        let slope = cadd(cscale(a, dm[0][j]), cscale(b, dm[1][j]));
                                        let upstream = std::array::from_fn(|axis| {
                                            let base = cadd(
                                                cscale(x[axis], m[0][j]),
                                                cscale(y[axis], m[1][j]),
                                            );
                                            if axis == 0 || env.diff_scale == 0. {
                                                base
                                            } else {
                                                cadd(base, cscale(slope, path.k[axis - 1]))
                                            }
                                        });
                                        accumulate(moments, from + j as Id, upstream);
                                    }
                                }
                                for j in 0..2 {
                                    add(
                                        &mut self.adj.values,
                                        from + j as Id,
                                        cadd(cscale(a, m[0][j]), cscale(b, m[1][j])),
                                    );
                                }
                            }
                        }
                    }
                    link_end = first;
                }
                Stage::Pulse { first, map, pulse } => {
                    for (i, &Pulse { from, zero, v }) in
                        self.pulses[first..pulse_end].iter().enumerate().rev()
                    {
                        // RF rotation always allocates four consecutive outputs.
                        let to = 1 + 4 * i as Id;
                        let values = [get(to), get(to + 1), get(to + 2), get(to + 3)];
                        let matrix = &env.pulse_maps[map];
                        let (back, out) = transpose(matrix, values, zero, false);
                        for (dst, val) in ids(from).into_iter().zip(back) {
                            if dst != 0 {
                                add(&mut self.adj.values, dst, val);
                            }
                        }
                        for (p, g) in self.gradient[pulse].iter_mut().enumerate() {
                            for h in 0..if zero { 1 } else { 2 } {
                                for (i, row) in self.derivatives[map][p].iter().enumerate() {
                                    let mut dv = if zero { row[4] } else { 0. };
                                    for (coef, x) in row.iter().zip(v[h]) {
                                        dv += coef * x;
                                    }
                                    *g += out[h][i] * dv;
                                }
                            }
                        }
                        if joint {
                            let [a, b, c, d] =
                                [0, 1, 2, 3].map(|i| &self.next.moments[to as usize + i]);
                            for (axis, &x) in a.iter().enumerate() {
                                let v = [x, b[axis], c[axis], d[axis]];
                                let (back, _) = transpose(matrix, v, zero, true);
                                for (dst, val) in ids(from).into_iter().zip(back) {
                                    if dst != 0 {
                                        add(&mut moments[dst as usize], axis as Id, val);
                                    }
                                }
                            }
                        }
                    }
                    pulse_end = first;
                }
            }
        }
    }
}

fn ids([p, m, z]: [Id; 3]) -> [Id; 4] {
    [p, m, z, if z == 0 { 0 } else { z + 1 }]
}
fn add(a: &mut [C], i: Id, b: C) {
    a[i as usize] = cadd(a[i as usize], b);
}
fn accumulate(a: &mut [[C; 4]], i: Id, b: [C; 4]) {
    for (x, y) in a[i as usize].iter_mut().zip(b) {
        *x = cadd(*x, y);
    }
}

// F- is the transverse coefficient at the opposite wavevector. For a first
// moment its displacement also changes sign. At the origin a displaced pair
// contributes both transverse branches and only the odd (imaginary) Z moment.
fn transpose(m: &mt::Map, values: [C; 4], zero: bool, odd: bool) -> ([C; 4], [[f64; 4]; 2]) {
    let [[a, b], minus, z, w] = values;
    let [c, d] = if odd { cscale(if zero { [a, b] } else { minus }, -1.) } else { minus };
    let out = [[a + c, b + d, z[0], w[0]], [b - d, c - a, z[1], w[1]]];
    let mut back = [[0.; 4]; 2];
    for h in 0..if zero && !odd { 1 } else { 2 } {
        for (i, r) in [0, 1, 2, 5].into_iter().enumerate() {
            for (j, col) in [0, 1, 2, 5].into_iter().enumerate() {
                back[h][j] += out[h][i] * m[r][col];
            }
        }
    }
    let [x, y] = back;
    let plus = if zero && !odd { [x[0], x[1]] } else { [0.5 * (x[0] - y[1]), 0.5 * (x[1] + y[0])] };
    let sign = if odd { -0.5 } else { 0.5 };
    let minus = [sign * (x[0] + y[1]), sign * (x[1] - y[0])];
    ([plus, minus, [x[2], y[2]], [x[3], y[3]]], out)
}

fn sinc_slope(u: f64) -> f64 {
    let x = 0.5 * TAU * u;
    if x.abs() < 1e-3 {
        0.5 * TAU * x * (-1. / 3. + x * x * (1. / 30. - x * x / 840.))
    } else {
        (x.cos() - x.sin() / x) / u
    }
}

fn dot(x: C, y: C) -> f64 {
    x[0] * y[0] + x[1] * y[1]
}

struct Path {
    step: usize,
    k: [f64; 3],
    v: C,
    b: C,
    origin: bool,
}

impl Path {
    fn shift(
        &self,
        env: &super::layer::LayerEnv<'_>,
        slice: Option<(usize, f64, f64)>,
        rot: C,
        a: C,
        mut slope: [C; 4],
        free: &mut [[f64; 4]],
    ) -> [C; 4] {
        let super::Step::Free {
            interval, ramp, before, after, dt, moment, diff_i1, diff_i2, ..
        } = env.steps[self.step]
        else {
            unreachable!()
        };
        let k0 = [0, 1, 2].map(|i| self.k[i] + before.k[i]);
        let k1 = [0, 1, 2].map(|i| k0[i] + moment[i]);
        let out = cmul(self.v, rot);
        let value = dot(out, a);
        let angle = dot([-out[1], out[0]], a);
        let d = env.diff_scale;
        if let Some(idx) = interval {
            let g = &mut free[idx];
            let attenuation =
                -1. / env.pools.t2_water - d * super::b_value(k0, dt, diff_i1, diff_i2) / dt;
            g[0] += value * attenuation + angle * TAU * env.set.b0_hz + dot(out, slope[0]);
            for i in 0..3 {
                let drift = 0.5 * dt * k0[i] + ramp[i] + k1[i] * after.dt + after.i1[i];
                g[i + 1] += dot(out, slope[i + 1]) - 2. * d * drift * value;
            }
            if let Some((axis, z, _)) = slice {
                g[axis + 1] -= angle * TAU * z;
            }
        }
        if d > 0. {
            for i in 0..3 {
                let drift = self.k[i] * before.dt
                    + before.i1[i]
                    + k0[i] * dt
                    + diff_i1[i]
                    + k1[i] * after.dt
                    + after.i1[i];
                slope[i + 1] = cadd(slope[i + 1], cscale(a, -2. * d * drift));
            }
        }
        slope.map(|v| cmul(v, cconj(rot)))
    }

    /// Time and wavevector derivatives of the longitudinal exchange propagator.
    /// Only water diffuses. The pulse halves contribute diffusion at fixed duration.
    fn store(
        &self,
        env: &super::layer::LayerEnv<'_>,
        m: [[f64; 2]; 2],
        adj: [C; 2],
        free: &mut [[f64; 4]],
    ) -> [[f64; 2]; 2] {
        let super::Step::Free { interval, dt, before, after, .. } = env.steps[self.step] else {
            unreachable!()
        };
        let p = env.pools;
        let (wb, bw) =
            if p.has_bound() { (p.k_water_to_bound(), p.k_bound_to_water) } else { (0., 0.) };
        let loss = env.diff_scale * self.k.iter().map(|x| x * x).sum::<f64>();
        let duration = dt + before.dt + after.dt;
        let side_loss = loss * (before.dt + after.dt);
        let generator = [[-p.r1_water - wb - loss, wb], [bw, -p.r1_bound - bw]];
        let mut deriv = [[0.; 2]; 2];
        if env.diff_scale > 0. && !self.origin {
            if p.has_bound() {
                let [[a, b], [c, e]] = generator;
                // The transpose of the exponential's Frechet derivative is the
                // Frechet derivative at the transposed argument.
                let (_, g) = vlab_primitives::linalg::expm2x2_forward_vjp(
                    [a * dt - side_loss, c * dt, b * dt, e * dt],
                    [1., 0., 0., 0.],
                );
                deriv = [[g[0], g[1]], [g[2], g[3]]];
            } else {
                deriv[0][0] = m[0][0];
            }
        }
        if let Some(idx) = interval {
            let input = [self.v, self.b];
            for i in 0..2 {
                for (j, &v) in input.iter().enumerate() {
                    let dm = generator[i][0] * m[0][j]
                        + generator[i][1] * m[1][j]
                        + side_loss / dt * (deriv[i][j] - if i == 0 { m[0][j] } else { 0. });
                    free[idx][0] += dm * dot(adj[i], v);
                }
            }
        }
        deriv.map(|row| row.map(|v| -2. * env.diff_scale * duration * v))
    }
}

#[derive(Default)]
struct Boundary {
    key: super::Key,
    values: [C; 4],
    start: [Id; 4],
    end: [Id; 4],
    dual: [[C; 5]; 4],
}

#[cfg(test)]
mod tests {
    use super::Tape;

    #[test]
    fn idle_intervals_do_not_grow_the_reverse_graph() {
        let mut tape = Tape::new(&[], 0, &[], 0);
        for i in 0..100 {
            tape.begin_free(i, [1., 0.], [[1., 0.], [0., 1.]]);
            tape.end_readout();
        }
        assert_eq!(tape.stages.len(), 0);
        assert_eq!(tape.reads.len(), 0);
    }
}
