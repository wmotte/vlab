//! Free precession, relaxation, exchange, diffusion and restricted-wall attenuation steps.

use super::*;

// ---------------------------------------------------------------------------
// A free step
// ---------------------------------------------------------------------------

/// A stretch of a free step with one exponential: a whole gradient segment, or a part of it when
/// water exchanges.
struct Part {
    dt: f64,
    /// The exchange between two pools, if there are exactly two: the numbers that `add_exchange`
    /// puts in a two by two matrix.
    exchange: [C64; 4],
    walls: Vec<WallStep>,
}

/// A free step: what every pathway goes through between two pulses.
pub(crate) struct FreeStep<'a> {
    pub(super) groups: Option<&'a PoolGroups>,
    parts: Vec<Part>,
    /// How far each segment moves the wavevector.
    ends: Vec<Vec3>,
    /// Per part and per water pool, or per pool for the whole step if nothing couples them.
    drifts: Vec<Drift>,
    /// The diffusion tensor of each water pool, laid out for `products`.
    tensors: Vec<[f64; 6]>,
    /// Free precession and longitudinal decay rate for independent stationary water pools.
    pub(super) stationary: Vec<(C64, f64)>,
    total_dt: f64,
    /// With no static broadening, the extra RF steps for diffusion need
    /// not split a single spatial harmonic into different dephasing times.
    pub(super) dephasing_dt: f64,
    /// What the whole step does to the memory of transverse magnetisation, if no pools exchange.
    /// Then `Part::walls` is empty.
    whole: Vec<WallStep>,
    /// How the memory of stored magnetisation fades.
    fading: Vec<WallStep>,
    model: &'a VoxelModel,
    pub(super) walls: &'a Walls,
    pub(super) voxel: &'a Vec3,
    /// Relaxation and exchange also happen, not only movement.
    relaxes: bool,
    /// The water pools exchange, so a part needs a matrix and not a factor per pool.
    coupled: bool,
    /// Two water pools exchange and none has walls, see `exp_pair`.
    pair: bool,
    /// See `Scratch::recurs`.
    pub(super) recurs: bool,
    /// The same as `coupled` for stored magnetisation, which also exchanges with the bound pools.
    z_coupled: bool,
}

/// How one water pool decays and turns over a stretch of time, for every wavevector `q` that a
/// pathway can have when the step begins. The gradient takes `m(t)` from it, so diffusion costs the
/// integral of `(q - m)' D (q - m)`. Written out in `q` that is `time * q'Dq - along . q + own`,
/// and only the first two terms differ between pathways. A pathway stands for `exp(-i q . r)`, so
/// water that moves by `v` turns it by `+q . v` per second.
#[derive(Clone, Default)]
struct Drift {
    time: f64,
    rate: f64,
    turn: f64,
    along: Vec3,
    own: f64,
    /// First moments in time, counted from the middle of the stretch and over its length: `along`,
    /// `own` and `turn` once more, but from the change within the stretch.
    tilt: (Vec3, f64, f64),
}

impl Drift {
    /// Adds a stretch `dt` in which the gradient has taken `points` from the wavevector at the
    /// three points of Gauss-Legendre.
    fn add(&mut self, wp: &WaterPool, b0: f64, relaxes: bool, points: &[Vec3; 3], dt: f64) {
        let relaxes = relaxes as u8 as f64;
        self.time += dt;
        self.rate += relaxes * (1.0 / wp.t2 + wp.inflow_rate) * dt;
        self.turn += relaxes * (2.0 * PI * (b0 - wp.freq_offset_hz)) * dt;
        for ((w, x), m) in GL3_W.iter().zip(GL3_X).zip(points) {
            let w = w * dt;
            let off = w * (x - 0.5);
            self.tilt.1 += off * quad_form(*m, &wp.diffusion);
            self.tilt.2 += off * dot3(*m, wp.velocity);
            for a in 0..3 {
                self.tilt.0[a] += 2.0 * off * dot3(wp.diffusion[a], *m);
            }
            self.turn += w * dot3(*m, wp.velocity);
            self.own += w * quad_form(*m, &wp.diffusion);
            for a in 0..3 {
                self.along[a] += 2.0 * w * dot3(wp.diffusion[a], *m);
            }
        }
    }

    /// The exponent for a pathway with wavevector `q`; `square` is `q'Dq` and `flow` is `q . v`.
    #[inline(always)]
    fn exponent(&self, q: Vec3, square: f64, flow: f64) -> C64 {
        let spread = self.time * square - dot3(self.along, q) + self.own;
        C64::new(-(self.rate + spread.max(0.0)), self.time * flow - self.turn)
    }

    /// First moment of the exponent in time, over the length of the stretch.
    #[inline(always)]
    fn tilted(&self, q: Vec3) -> C64 {
        let (along, own, turn) = self.tilt;
        C64::new(dot3(along, q) - own, -turn)
    }
}

/// Rounds the movement of a wavevector to a power of two of at most 1e-13 cycles per voxel. Sums of
/// such numbers are exact, up to 900 cycles per voxel. So pathways that saw the same steps in
/// another order have the very same wavevector, also many repetitions later, and can share
/// everything that follows from it. `gather` does the same for gradients that cancel up to this
/// rounding.
pub(crate) fn on_raster(moved: Vec3, voxel: &Vec3) -> Vec3 {
    std::array::from_fn(|i| {
        let step = (2.0 * PI * 1e-13 / voxel[i]).log2().floor().exp2();
        (moved[i] / step).round() * step + 0.0
    })
}

#[inline(always)]
fn minus(q: &mut Vec3, moved: &Vec3) {
    q.iter_mut().zip(moved).for_each(|(q, m)| *q -= m);
}

/// The products of the parts of `q` that `q'Dq` needs, the same for every pool.
#[inline(always)]
pub(super) fn products(q: Vec3) -> [f64; 6] {
    [q[0] * q[0], q[1] * q[1], q[2] * q[2], q[0] * q[1], q[0] * q[2], q[1] * q[2]]
}

#[inline(always)]
fn weighted(products: &[f64; 6], tensor: &[f64; 6]) -> f64 {
    let [a, b, c, d, e, f] = std::array::from_fn(|i| products[i] * tensor[i]);
    ((a + d) + (b + e) + (c + f)).max(0.0)
}

/// The product `b * a` of two matrices of `exp_pair`.
#[inline(always)]
fn after(b: &[C64; 4], a: &[C64; 4]) -> [C64; 4] {
    let &[b0, up, down, b3] = b;
    let column = |x: C64, y: C64| [b0.mul(x).add(down.mul(y)), up.mul(x).add(b3.mul(y))];
    let ([p, q], [r, s]) = (column(a[0], a[1]), column(a[2], a[3]));
    [p, q, r, s]
}

/// Keep the same phase for consecutive equal angles, including either sign of zero.
fn phase_at(im: f64, last: &mut (f64, C64)) -> C64 {
    if im != last.0 {
        *last = (im, C64::from_polar(1.0, im));
    }
    last.1
}

/// Take real exponentials two pools at a time; the last pool can stand alone.
#[inline]
fn exp_factors(
    to: &mut [C64],
    exponent: impl Fn(usize) -> f64,
    mut factor: impl FnMut(usize, f64) -> C64,
) {
    let (pairs, rest) = to.as_chunks_mut::<2>();
    for (pair, i) in pairs.iter_mut().zip((0..).step_by(2)) {
        let sizes = lanes::exp([exponent(i), exponent(i + 1)]);
        *pair = [factor(i, sizes[0]), factor(i + 1, sizes[1])];
    }
    if let [last] = rest {
        let i = pairs.len() * 2;
        *last = factor(i, lanes::exp([exponent(i)])[0]);
    }
}

/// The exponential of each number. Pools often turn alike, and then share a sine and cosine.
fn exp_all(from: &[C64], to: &mut [C64]) {
    let mut last = (0.0, C64::ONE);
    exp_factors(to, |i| from[i].re, |i, size| phase_at(from[i].im, &mut last).scale(size));
}

/// A few exact wavevectors recur in different memory pathways within the same
/// step. A collision replaces a row; only a full bitwise key match is a hit.
#[derive(Default)]
pub(super) struct FactorCache {
    keys: Vec<Option<[u64; 3]>>,
    values: Vec<C64>,
}

impl FactorCache {
    pub(super) fn factors(&mut self, q: Vec3, out: &mut [C64], compute: impl FnOnce(&mut [C64])) {
        const SLOTS: usize = 32;
        let key = q.map(f64::to_bits);
        let hash = key[0]
            .wrapping_add(17_u64.wrapping_mul(key[1]))
            .wrapping_add(31_u64.wrapping_mul(key[2]));
        let slot = (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.ilog2())) as usize;
        if self.keys.is_empty() {
            self.keys.resize(SLOTS, None);
            self.values.resize(SLOTS * out.len(), C64::ZERO);
        }
        let cached = &mut self.values[slot * out.len()..][..out.len()];
        if self.keys[slot] == Some(key) {
            out.copy_from_slice(cached);
        } else {
            compute(out);
            cached.copy_from_slice(out);
            self.keys[slot] = Some(key);
        }
    }
}

/// What one thread remembers within a free step. Pathways with the same wavevector lie side by
/// side, and up to the walls they go through the same matrices.
pub(super) struct Memo {
    /// Wavevector for which `end`, `exponents` and `factors` hold.
    q: Option<[u64; 3]>,
    end: Vec3,
    /// Wavevector and dephasing time at the end of a pathway, and their key.
    key: ([f64; 4], Key),
    /// Exponent of each water pool, before exchange and the walls: per part if they exchange.
    exponents: Vec<C64>,
    /// Its exponential: a matrix per part, column by column, or a number per pool.
    factors: Vec<C64>,
    /// For a pair of pools: the matrix of the whole step, column by column. Without `recurs` it is
    /// what all matrices in `factors` share, on the diagonal.
    pair: [C64; 4],
    ready: Vec<bool>,
    /// The same for stored magnetisation.
    f_cache: FactorCache,
    z_cache: FactorCache,
    z_q: Option<[u64; 3]>,
    z_factors: Vec<C64>,
    diagonal: Vec<C64>,
    product: Vec<C64>,
    lost: Vec<f64>,
    /// See `States::faint`.
    faint: f64,
}

impl Memo {
    pub(super) fn new(step: &FreeStep, faint: f64) -> Self {
        let c = step.model.water.len();
        let n = step.model.z_len();
        let parts = if step.coupled { step.parts.len() } else { 1 };
        Memo {
            q: None,
            end: [0.0; 3],
            exponents: vec![C64::ZERO; parts * c],
            factors: vec![C64::ZERO; parts * if step.coupled { c * c } else { c }],
            key: ([f64::NAN; 4], Key::ZERO),
            pair: [C64::ZERO; 4],
            ready: vec![false; parts],
            f_cache: FactorCache::default(),
            z_cache: FactorCache::default(),
            z_q: None,
            z_factors: vec![C64::ZERO; if step.z_coupled { n * n } else { n }],
            diagonal: vec![C64::ZERO; n],
            product: vec![C64::ZERO; n],
            lost: vec![0.0; c],
            faint,
        }
    }
}

impl<'a> FreeStep<'a> {
    pub(crate) fn new(
        segs: &[GradSeg],
        model: &'a VoxelModel,
        walls: &'a Walls,
        b0: f64,
        voxel: &'a Vec3,
        (relaxes, recurs): (bool, bool),
    ) -> Self {
        let coupled = relaxes && !model.water_exchange.is_empty();
        let z_coupled = coupled || relaxes && !model.bound_exchange.is_empty();
        let c = model.water.len();
        let pair = coupled && c == 2 && walls.is_empty();
        let total_dt = segs.iter().map(|s| s.dt).sum();
        // Without T2' the dephasing time would only tell equal pathways apart.
        let fades = model.water.iter().any(|w| w.r2_prime() > 0.0);
        let dephasing_dt = if fades && !model.refine_diffusive_rf() { total_dt } else { 0.0 };
        let mut parts = Vec::new();
        let mut ends: Vec<Vec3> = Vec::with_capacity(segs.len());
        let mut drifts = vec![Drift::default(); if coupled { 0 } else { c }];
        let tensors = model.water.iter().map(|wp| {
            let d = &wp.diffusion;
            [d[0][0], d[1][1], d[2][2], d[0][1] + d[1][0], d[0][2] + d[2][0], d[1][2] + d[2][1]]
        });
        let tensors = tensors.collect();
        let mut before = [0.0; 3];
        for seg in segs {
            let moved = |u: f64| -> Vec3 {
                let t = u * seg.dt;
                let t2 = 0.5 * t * u;
                [0, 1, 2].map(|a| GAMMA * (seg.g0[a] * t + (seg.g1[a] - seg.g0[a]) * t2))
            };
            let count = if coupled { substeps(seg, model) } else { 1 };
            let dt = seg.dt / count as f64;
            let slope = [0, 1, 2].map(|a| -GAMMA * (seg.g1[a] - seg.g0[a]) / seg.dt);
            for s in 0..count {
                let from = s as f64 / count as f64;
                let to = (s + 1) as f64 / count as f64;
                let rate = [0, 1, 2].map(|a| -GAMMA * seg.g0[a] + slope[a] * from * seg.dt);
                let points = GL3_X.map(|x| {
                    let within = moved(from + (to - from) * x);
                    [0, 1, 2].map(|a| before[a] + within[a])
                });
                if coupled {
                    drifts.resize(drifts.len() + c, Drift::default());
                }
                let last = drifts.len() - c;
                let b0_extra = seg.b0.0 + (seg.b0.1 - seg.b0.0) * 0.5 * (from + to);
                for (drift, wp) in drifts[last..].iter_mut().zip(&model.water) {
                    drift.add(wp, b0 - b0_extra, relaxes, &points, dt);
                }
                let mut exchange = [C64::ZERO; 4];
                if pair {
                    add_exchange(&mut exchange, model, 2, dt);
                }
                parts.push(Part { dt, exchange, walls: walls.step(rate, slope, dt) });
            }
            let end = if recurs { on_raster(moved(1.0), voxel) } else { moved(1.0) };
            before = [0, 1, 2].map(|a| before[a] + end[a]);
            ends.push(end);
        }
        let whole = if coupled {
            Vec::new()
        } else {
            Walls::chain(parts.iter_mut().map(|part: &mut Part| std::mem::take(&mut part.walls)))
        };
        let fading = walls.step([0.0; 3], [0.0; 3], total_dt);
        let mut last_phase = (0.0, C64::ONE);
        let stationary = if c >= 2
            && !z_coupled
            && model.bound.is_empty()
            && model.water.iter().all(|wp| wp.velocity == [0.0; 3])
        {
            model
                .water
                .iter()
                .zip(&drifts)
                .map(|(wp, drift)| {
                    let phase = phase_at(-drift.turn, &mut last_phase);
                    (phase, if relaxes { 1.0 / wp.t1 + wp.inflow_rate } else { 0.0 })
                })
                .collect()
        } else {
            Vec::new()
        };
        FreeStep {
            groups: None,
            parts,
            ends,
            drifts,
            tensors,
            stationary,
            total_dt,
            dephasing_dt,
            whole,
            fading,
            model,
            walls,
            voxel,
            relaxes,
            coupled,
            pair,
            recurs,
            z_coupled,
        }
    }

    /// Exponents of the water pools for a pathway that enters with wavevector `start`: per part, or
    /// for the whole step if nothing couples the pools.
    fn prepare(&self, start: Vec3, memo: &mut Memo) {
        let bits = start.map(f64::to_bits);
        if memo.q == Some(bits) {
            return;
        }
        memo.q = Some(bits);
        memo.ready.fill(false);
        let c = self.model.water.len();
        let square = products(start);
        if !self.stationary.is_empty() {
            memo.f_cache.factors(start, &mut memo.factors, |out| {
                self.stationary_factors::<true>(start, &square, out)
            });
            memo.ready[0] = true;
        } else {
            for (p, (wp, tensor)) in self.model.water.iter().zip(&self.tensors).enumerate() {
                let (square, flow) = (weighted(&square, tensor), dot3(start, wp.velocity));
                let exponents = memo.exponents[p..].iter_mut().step_by(c);
                for (out, drift) in exponents.zip(self.drifts[p..].iter().step_by(c)) {
                    *out = drift.exponent(start, square, flow);
                }
            }
        }
        memo.end = start;
        self.ends.iter().for_each(|end| minus(&mut memo.end, end));
    }

    /// Without flow the phase is fixed over all pathways. Compute the real attenuation
    /// two pools at a time, keeping the order of operations of the general exponent.
    pub(super) fn stationary_factors<const TRANSVERSE: bool>(
        &self,
        q: Vec3,
        square: &[f64; 6],
        out: &mut [C64],
    ) {
        let exponent = |i: usize| {
            let diffusion = weighted(square, &self.tensors[i]);
            if TRANSVERSE {
                self.drifts[i].exponent(q, diffusion, 0.0).re
            } else {
                -(self.stationary[i].1 + diffusion) * self.total_dt
            }
        };
        let factor = |i: usize, size: f64| {
            if TRANSVERSE { self.stationary[i].0.scale(size) } else { C64::new(size, 0.0) }
        };
        if let Some(groups) = self.groups {
            for &[i, j] in &groups.pairs {
                if i == j {
                    out[i] = factor(i, lanes::exp([exponent(i)])[0]);
                } else {
                    let sizes = lanes::exp([exponent(i), exponent(j)]);
                    out[i] = factor(i, sizes[0]);
                    out[j] = factor(j, sizes[1]);
                }
            }
        } else {
            exp_factors(out, exponent, factor);
        }
    }

    /// The matrix of the whole step for two pools that exchange, from the exponents of its parts.
    ///
    /// Within a part the decay `D(t)` of the pools changes and does not commute with the exchange
    /// `K`. The expansion of Magnus adds half the double integral of `[D(t), K] - [D(s), K]` over
    /// `s < t`. That is `K` with each entry `ij` times the difference of the first moments of
    /// `D_i` and `D_j`, and leaves an error of the fourth order in the length of a part.
    fn prepare_pair(&self, q: Vec3, memo: &mut Memo) {
        // With very many parts the matrices could outgrow what they share.
        let together = self.parts.len() <= 1000;
        let mut sum = C64::ZERO;
        let exponents = memo.exponents.as_chunks::<2>().0;
        let factors = memo.factors.as_chunks_mut::<4>().0;
        let mut all = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
        let drifts = self.drifts.as_chunks::<2>().0;
        for (i, ((part, &[a, d]), [first, second])) in
            self.parts.iter().zip(exponents).zip(drifts).enumerate()
        {
            let [aa, down, up, dd] = part.exchange;
            let tilt = second.tilted(q).sub(first.tilted(q));
            let (up, down) = (up.add(up.mul(tilt)), down.sub(down.mul(tilt)));
            let (mut matrix, mean) = exp_pair(a.add(aa), d.add(dd), up, down);
            if together {
                sum = sum.add(mean);
            } else {
                let own = mean.exp();
                matrix = matrix.map(|v| v.mul(own));
            }
            if self.recurs {
                all = if i == 0 { matrix } else { after(&matrix, &all) };
            } else {
                factors[i] = matrix;
            }
        }
        let shared = sum.exp();
        memo.pair = all.map(|v| v.mul(shared));
    }

    /// Takes the transverse part `f` of a pathway through the step. Returns its last wavevector.
    pub(super) fn move_f(
        &self,
        q: Vec3,
        f: &mut [C64],
        aux: &mut [f64],
        cache: &mut impl Exponentials,
        memo: &mut Memo,
    ) -> Vec3 {
        self.prepare(q, memo);
        let c = f.len();
        if !self.coupled {
            memo.lost.fill(0.0);
            self.walls.advance(&self.whole, aux, &mut memo.lost);
            if !memo.ready[0] {
                memo.ready[0] = true;
                exp_all(&memo.exponents, &mut memo.factors);
            }
            for (f, factor) in f.iter_mut().zip(&memo.factors) {
                *f = f.mul(*factor);
            }
            self.walls.attenuate(f, &memo.lost);
            return memo.end;
        }
        if self.pair {
            if !memo.ready[0] {
                memo.ready[0] = true;
                self.prepare_pair(q, memo);
            }
            let [a, up, down, d] = memo.pair;
            let (mut x, mut y) = (f[0], f[1]);
            if !self.recurs {
                for &[a, up, down, d] in memo.factors.as_chunks::<4>().0 {
                    (x, y) = (a.mul(x).add(down.mul(y)), up.mul(x).add(d.mul(y)));
                }
                (f[0], f[1]) = (x.mul(a), y.mul(d));
                return memo.end;
            }
            (f[0], f[1]) = (a.mul(x).add(down.mul(y)), up.mul(x).add(d.mul(y)));
            return memo.end;
        }
        for (i, part) in self.parts.iter().enumerate() {
            let exponents = &memo.exponents[i * c..(i + 1) * c];
            memo.lost.fill(0.0);
            let walled = self.walls.advance(&part.walls, aux, &mut memo.lost);
            let product = &mut memo.product[..c];
            product.fill(C64::ZERO);
            let exchange = |a: &mut [C64]| add_exchange(a, self.model, c, part.dt);
            if walled {
                let diagonal = &mut memo.diagonal[..c];
                for ((to, x), lost) in diagonal.iter_mut().zip(exponents).zip(&memo.lost) {
                    *to = C64::new(x.re - lost, x.im);
                }
                let matrix = cache.expm(diagonal, part.dt, Evolution::Transverse, exchange);
                add_product(product, &matrix, f, false);
            } else {
                let matrix = &mut memo.factors[i * c * c..(i + 1) * c * c];
                if memo.ready[i] {
                    cache.again();
                } else {
                    memo.ready[i] = true;
                    let new = cache.expm(exponents, part.dt, Evolution::Transverse, exchange);
                    matrix.copy_from_slice(&new);
                }
                add_product(product, matrix, f, false);
            }
            f.copy_from_slice(product);
        }
        memo.end
    }

    /// Takes the stored part `z` of a pathway through the step; its wavevector stays.
    pub(super) fn move_z(
        &self,
        q: Vec3,
        uniform: bool,
        z: &mut [C64],
        cache: &mut impl Exponentials,
        memo: &mut Memo,
    ) {
        let (model, dt) = (self.model, self.total_dt);
        let c = model.water.len();
        let n = z.len();
        let bits = Some(q.map(f64::to_bits));
        if memo.z_q != bits {
            memo.z_q = bits;
            let diagonal = &mut memo.diagonal;
            let square = products(q);
            if !self.stationary.is_empty() {
                memo.z_cache.factors(q, &mut memo.z_factors, |out| {
                    self.stationary_factors::<false>(q, &square, out)
                });
            } else {
                for ((to, wp), tensor) in diagonal.iter_mut().zip(&model.water).zip(&self.tensors) {
                    let rate = if self.relaxes { 1.0 / wp.t1 + wp.inflow_rate } else { 0.0 };
                    let damp = -(rate + weighted(&square, tensor)) * dt;
                    *to = C64::new(damp, dot3(q, wp.velocity) * dt);
                }
                let b = model.bound.len();
                for (to, bp) in diagonal[c..c + b].iter_mut().zip(&model.bound) {
                    *to = C64::new(if self.relaxes { -bp.r1 * dt } else { 0.0 }, 0.0);
                }
                let mut dip_i = c + b;
                for bp in &model.bound {
                    if bp.lineshape != Lineshape::Lorentz
                        && let Some(dip) = bp.dipolar
                    {
                        diagonal[dip_i] =
                            C64::new(if self.relaxes { -dt / dip.t1d } else { 0.0 }, 0.0);
                        dip_i += 1;
                    }
                }
                if self.z_coupled {
                    let new = cache.expm(diagonal, dt, Evolution::Longitudinal, |a| {
                        add_exchange(a, model, n, dt);
                        add_bound_exchange(a, model, n, dt);
                    });
                    memo.z_factors.copy_from_slice(&new);
                } else {
                    exp_all(diagonal, &mut memo.z_factors);
                }
            }
        } else if self.z_coupled {
            cache.again();
        }
        if !self.relaxes {
            z.iter_mut().zip(&memo.z_factors).for_each(|(z, factor)| *z = z.mul(*factor));
            return;
        }
        if !uniform && !self.z_coupled {
            for (z, factor) in z.iter_mut().zip(&memo.z_factors) {
                *z = C64::ZERO.add(factor.mul(*z));
            }
            return;
        }
        let product = &mut memo.product;
        if uniform {
            // Z(dt) = Z_eq + exp(A dt) * (Z(0) - Z_eq)
            let rest = model
                .water
                .iter()
                .map(|w| w.fraction)
                .chain(model.bound.iter().map(|b| b.pool_ratio))
                .chain(std::iter::repeat_n(0.0, model.dipolar_count()));
            for ((to, z), rest) in product.iter_mut().zip(z.iter_mut()).zip(rest) {
                *to = C64::new(rest, 0.0);
                *z = z.sub(*to);
            }
        } else {
            product.fill(C64::ZERO);
        }
        if self.z_coupled {
            add_product(product, &memo.z_factors, z, false);
        } else {
            for ((to, factor), z) in product.iter_mut().zip(&memo.z_factors).zip(&*z) {
                *to = to.add(factor.mul(*z));
            }
        }
        copy_few(z, product);
    }

    /// Works out in place where one pathway goes. A pulse can split it: its transverse part then
    /// leaves with the wavevector `moved.q` and its own copy `aux_f` of the memory.
    fn evolve(&self, row: Row, cache: &mut impl Exponentials, memo: &mut Memo) {
        let Row { key, q, tau_d, has, f, z, aux, aux_f, moved } = row;
        let uniform = key == Key::ZERO;
        // Every surviving disjoint row already passed the threshold on its sole component.
        let disjoint = aux_f.is_empty();
        let has_f = *has & HAS_F != 0 && (disjoint || any_exceeds(f, memo.faint));
        // Uniform Z recovers even when a transverse pathway arrived alone.
        let has_z = uniform || *has & HAS_Z != 0 && (disjoint || any_exceeds(z, memo.faint));
        *has = 0;
        if has_f {
            *has |= HAS_F;
            let aux_f = if aux_f.is_empty() {
                &mut *aux
            } else {
                if !self.walls.is_empty() {
                    aux_f.copy_from_slice(aux);
                }
                aux_f
            };
            moved.q = self.move_f(q, f, aux_f, cache, memo);
            moved.strong_f = any_exceeds(f, memo.faint);
            let ([x, y, z], time) = (moved.q, tau_d + self.dephasing_dt);
            if memo.key.0 != [x, y, z, time] {
                memo.key = ([x, y, z, time], Key::from_state(moved.q, time, 0, self.voxel));
            }
            moved.f_key = memo.key.1.with_memory(self.walls.hash(aux_f));
        }
        if has_z {
            *has |= HAS_Z;
            self.move_z(q, uniform, z, cache, memo);
            moved.strong_z = any_exceeds(z, memo.faint);
            // Stored magnetisation feels no gradient, so its memory only fades.
            self.walls.advance(&self.fading, aux, &mut []);
            moved.z_memory = if uniform { 0 } else { self.walls.hash(aux) };
        }
    }

    /// One stationary, non-diffusing water pool, e.g. the CSF reference of a panel.
    /// The gradients move each pathway, but its complex gain is independent of q.
    /// Keep the usual keys, pruning before and after the step, and uniform recovery.
    fn still_water(&self, states: &mut States, moved: &mut [Moved], water: &WaterPool) {
        let faint = states.faint;
        let mut f_gain = [C64::ZERO];
        let mut z_gain = [C64::ZERO];
        let rate = if self.relaxes { 1.0 / water.t1 + water.inflow_rate } else { 0.0 };
        exp_all(&[self.drifts[0].exponent([0.0; 3], 0.0, 0.0)], &mut f_gain);
        exp_all(&[C64::new(-rate * self.total_dt, 0.0)], &mut z_gain);
        let rest = C64::new(water.fraction, 0.0);
        for (i, out) in moved.iter_mut().enumerate() {
            let uniform = states.keys[i] == Key::ZERO;
            let (f, z) = (&mut states.f[i], &mut states.z[i]);
            let has = &mut states.has[i];
            if *has & HAS_F != 0 && any_exceeds(std::slice::from_ref(f), faint) {
                *f = f.mul(f_gain[0]);
                out.strong_f = any_exceeds(std::slice::from_ref(f), faint);
                out.q = states.q[i];
                for end in &self.ends {
                    minus(&mut out.q, end);
                }
                let time = states.tau_d[i] + self.dephasing_dt;
                out.f_key = Key::from_state(out.q, time, 0, self.voxel);
            } else {
                *has &= !HAS_F;
            }
            if uniform || *has & HAS_Z != 0 && any_exceeds(std::slice::from_ref(z), faint) {
                *has |= HAS_Z;
                if self.relaxes {
                    let equilibrium = if uniform { rest } else { C64::ZERO };
                    *z = equilibrium.add(z_gain[0].mul(z.sub(equilibrium)));
                } else {
                    *z = z.mul(z_gain[0]);
                }
                out.strong_z = any_exceeds(std::slice::from_ref(z), faint);
                out.z_memory = 0;
            } else {
                *has &= !HAS_Z;
            }
        }
    }

    /// Takes all pathways through the step. Several threads take a batch together. Within a
    /// batch every thread sees the cache as it was before, and a new exponential is often wanted
    /// by many pathways at once. So a share of pathways has one `ExpAsk` together, and works that
    /// exponential out once.
    pub(crate) fn apply(&self, states: &mut States, cache: &mut ExpCache, scratch: &mut Scratch) {
        let (c, a) = (states.c, states.a);
        let rows = states.len();
        let z_width = states.z_width();
        let disjoint = states.disjoint;
        let still =
            Moved { q: [0.0; 3], f_key: Key::ZERO, z_memory: 0, strong_f: false, strong_z: false };
        scratch.moved.resize(rows, still);
        let f_width = if disjoint { 1 } else { a };
        scratch.aux.resize(rows * f_width, 0.0);
        let threads = rayon::current_num_threads();
        if let [water] = self.model.water.as_slice()
            && self.model.bound.is_empty()
            && !self.z_coupled
            && water.restriction.is_none()
            && water.velocity == [0.0; 3]
            && water.diffusion == [[0.0; 3]; 3]
            && (threads == 1 || rows < 4 * SHARE)
        {
            self.still_water(states, &mut scratch.moved, water);
            self.gather(states, scratch);
            return;
        }
        let faint = states.faint;
        let mut own = Memo::new(self, faint);
        let mut first = 0;
        while first < rows {
            // Independent pools never publish a matrix into the exchange cache. All of
            // their shares can run together without waiting between batches.
            let last =
                if threads == 1 || !self.z_coupled { rows } else { rows.min(first + FREE_BATCH) };
            let shared = threads > 1 && last - first >= 4 * SHARE;
            let share = if !shared {
                last - first
            } else if self.z_coupled {
                SHARE
            } else {
                SHARE.max((last - first).div_ceil(4 * threads))
            };
            let fixed = (&states.keys[..], &states.q[..], &states.tau_d[..]);
            let has = &mut states.has[first..last];
            let f = &mut states.f[first * c..last * c];
            let z = &mut states.z[first * z_width..last * z_width];
            let aux = &mut states.aux[first * a..last * a];
            let aux_f = &mut scratch.aux[first * f_width..last * f_width];
            let moved = &mut scratch.moved[first..last];
            if shared {
                let asks = &mut scratch.asks;
                asks.resize_with((last - first).div_ceil(share), ExpAsk::default);
                let seen = &*cache;
                has.par_chunks_mut(share)
                    .zip(f.par_chunks_mut(share * c).zip(z.par_chunks_mut(share * z_width)))
                    .zip(aux.par_chunks_mut(share * a).zip(aux_f.par_chunks_mut(share * f_width)))
                    .zip(moved.par_chunks_mut(share))
                    .zip(asks.par_iter_mut())
                    .enumerate()
                    .for_each_init(
                        || Memo::new(self, faint),
                        |memo, (i, ((((has, numbers), memories), moved), ask))| {
                            let mut asking = Asking { cache: seen, ask };
                            let start = first + i * share;
                            let rows = (has, numbers, memories, moved);
                            for row in split(fixed, (c, z_width, a), start, rows, disjoint) {
                                self.evolve(row, &mut asking, memo);
                            }
                        },
                    );
                asks.iter_mut().for_each(|ask| cache.absorb(ask));
            } else {
                let rows = (has, (f, z), (aux, aux_f), moved);
                for row in split(fixed, (c, z_width, a), first, rows, disjoint) {
                    self.evolve(row, cache, &mut own);
                }
            }
            first = last;
        }
        self.gather(states, scratch);
    }
}

/// One pathway on its way through a free step.
struct Row<'a> {
    key: Key,
    q: Vec3,
    tau_d: f64,
    has: &'a mut u8,
    f: &'a mut [C64],
    z: &'a mut [C64],
    aux: &'a mut [f64],
    aux_f: &'a mut [f64],
    moved: &'a mut Moved,
}

type Parts<'a> =
    (&'a mut [u8], (&'a mut [C64], &'a mut [C64]), (&'a mut [f64], &'a mut [f64]), &'a mut [Moved]);

/// The rows from `start` on, one by one. `parts` holds only those rows, `fixed` all of them.
fn split<'a>(
    (keys, q, tau_d): (&'a [Key], &'a [Vec3], &'a [f64]),
    (c, n, a): (usize, usize, usize),
    start: usize,
    (has, (f, z), (aux, aux_f), moved): Parts<'a>,
    disjoint: bool,
) -> impl Iterator<Item = Row<'a>> {
    let numbers = f.chunks_exact_mut(c).zip(z.chunks_exact_mut(n));
    let memories =
        aux.chunks_exact_mut(a).zip(aux_f.chunks_exact_mut(if disjoint { 1 } else { a }));
    let rows = has.iter_mut().zip(numbers).zip(memories).zip(moved).enumerate();
    rows.map(move |(i, (((has, (f, z)), (aux, aux_f)), moved))| {
        let i = start + i;
        let (f, z) = if disjoint && *has == HAS_Z { (z, f) } else { (f, z) };
        let aux_f = if disjoint { &mut aux_f[..0] } else { aux_f };
        Row { key: keys[i], q: q[i], tau_d: tau_d[i], has, f, z, aux, aux_f, moved }
    })
}

pub(crate) struct FreeEnv<'a> {
    pub model: &'a VoxelModel,
    pub b0: f64,
    pub voxel: &'a Vec3,
    pub relaxes: bool,
}

pub(crate) fn apply_free(
    states: &mut States,
    segs: &[GradSeg],
    env: FreeEnv<'_>,
    walls: &mut Walls,
    cache: &mut ExpCache,
    scratch: &mut Scratch,
) {
    let FreeEnv { model, b0, voxel, relaxes } = env;
    let total_dt: f64 = segs.iter().map(|s| s.dt).sum();
    if total_dt <= 1e-15 {
        return;
    }
    // Every pathway asks the walls for the same few durations.
    if !walls.is_empty() {
        let exchanges = relaxes && !model.water_exchange.is_empty();
        let step =
            |seg: &GradSeg| if exchanges { seg.dt / substeps(seg, model) as f64 } else { seg.dt };
        let durations: Vec<f64> = segs.iter().map(step).chain([total_dt]).collect();
        walls.prepare(&durations);
    }
    let mut step = FreeStep::new(segs, model, walls, b0, voxel, (relaxes, scratch.recurs));
    step.groups = scratch.groups;
    step.apply(states, cache, scratch);
}
