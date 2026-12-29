//! RF rotation, relaxation and exchange.

use super::*;

// ---------------------------------------------------------------------------
// Finite-duration RF propagator in EPG basis (F+, F-, Z)
// ---------------------------------------------------------------------------

/// Complex EPG transition matrix for one canonical RF pulse.
/// State vector ordering: `[F+_0..C-1, F-_0..C-1, Z_w0..C-1, Z_b0..B-1]` (length `3*C + B`).
pub(super) struct RfOp {
    /// The rows for `F+` and `Z`, column by column. The partner pathway gives the rows for `F-`.
    pub(super) columns: Vec<C64>,
    /// Recovery offset of those rows, added only to the `q = 0, tau_d = 0` mode.
    pub(super) offset: Vec<C64>,
    pub(super) finite: bool,
    /// Without exchange every water pool turns by itself: its rows for `F+` and `Z`, each with a
    /// number for its own `F+`, `F-` and `Z`.
    pub(super) alone: Option<Vec<[[C64; 3]; 2]>>,
}

/// Builds the real relaxation + exchange generator matrix `A_rel` for the full RF state vector.
/// Layout: water pools `0..C` occupy `(3*w, 3*w+1, 3*w+2)`; each bound pool occupies either
/// 3 slots (Lorentz: `x, y, z`) or 1 slot (Super-Lorentz: `z`).
struct RfLayout {
    dim: usize,
    bound_offset: Vec<usize>,
    bound_is_3d: Vec<bool>,
    bound_has_dipolar: Vec<bool>,
    eq: Vec<f64>,
}

impl RfLayout {
    fn new(model: &VoxelModel) -> Self {
        let c = model.water.len();
        let mut bound_offset = Vec::with_capacity(model.bound.len());
        let mut bound_is_3d = Vec::with_capacity(model.bound.len());
        let mut bound_has_dipolar = Vec::with_capacity(model.bound.len());
        let mut cur = 3 * c;
        for b in &model.bound {
            bound_offset.push(cur);
            let is_3d = b.lineshape == Lineshape::Lorentz;
            let has_dip = !is_3d && b.dipolar.is_some();
            bound_is_3d.push(is_3d);
            bound_has_dipolar.push(has_dip);
            cur += if is_3d {
                3
            } else if has_dip {
                2
            } else {
                1
            };
        }
        let mut eq = vec![0.0; cur];
        for (w, wp) in model.water.iter().enumerate() {
            eq[3 * w + 2] = wp.fraction;
        }
        for (b, bp) in model.bound.iter().enumerate() {
            let z_idx = bound_offset[b] + if bound_is_3d[b] { 2 } else { 0 };
            eq[z_idx] = bp.pool_ratio;
        }
        RfLayout { dim: cur, bound_offset, bound_is_3d, bound_has_dipolar, eq }
    }

    fn bound_z(&self, b: usize) -> usize {
        self.bound_offset[b] + if self.bound_is_3d[b] { 2 } else { 0 }
    }

    fn generator(&self, model: &VoxelModel) -> Vec<f64> {
        let d = self.dim;
        let mut a = vec![0.0; d * d];
        for (w, wp) in model.water.iter().enumerate() {
            let r1 = 1.0 / wp.t1 + wp.inflow_rate;
            let r2 = 1.0 / wp.t2 + wp.inflow_rate;
            a[(3 * w) * d + (3 * w)] -= r2;
            a[(3 * w + 1) * d + (3 * w + 1)] -= r2;
            a[(3 * w + 2) * d + (3 * w + 2)] -= r1;
        }
        for (b, bp) in model.bound.iter().enumerate() {
            if self.bound_is_3d[b] {
                let o = self.bound_offset[b];
                let r2b = 1.0 / bp.t2;
                a[o * d + o] -= r2b;
                a[(o + 1) * d + (o + 1)] -= r2b;
                a[(o + 2) * d + (o + 2)] -= bp.r1;
            } else {
                let z = self.bound_z(b);
                a[z * d + z] -= bp.r1;
                if self.bound_has_dipolar[b]
                    && let Some(dip) = bp.dipolar
                {
                    a[(z + 1) * d + (z + 1)] -= 1.0 / dip.t1d;
                }
            }
        }
        for ex in &model.water_exchange {
            let k_ft = ex.rate;
            let k_tf = k_ft * model.water[ex.from].fraction / model.water[ex.to].fraction;
            for comp in 0..3 {
                let i = 3 * ex.from + comp;
                let j = 3 * ex.to + comp;
                a[i * d + i] -= k_ft;
                a[j * d + i] += k_ft;
                a[j * d + j] -= k_tf;
                a[i * d + j] += k_tf;
            }
        }
        for ex in &model.bound_exchange {
            let k_bw = ex.rate_bound_to_water;
            let k_wb = k_bw * model.bound[ex.bound].pool_ratio / model.water[ex.water].fraction;
            let bz = self.bound_z(ex.bound);
            let wz = 3 * ex.water + 2;
            a[bz * d + bz] -= k_bw;
            a[wz * d + bz] += k_bw;
            a[wz * d + wz] -= k_wb;
            a[bz * d + wz] += k_wb;
        }
        a
    }
}

/// An affine map that acts on many affine maps in turn, by its nonzero numbers only.
#[derive(Default)]
struct Sparse {
    /// Per row the end of its links.
    ends: Vec<usize>,
    /// Column and number.
    links: Vec<(usize, f64)>,
    constant: Vec<f64>,
}

impl Sparse {
    fn new(m: &[f64], constant: Vec<f64>) -> Self {
        let mut links = Vec::new();
        let ends = m.chunks_exact(constant.len()).map(|row| {
            links.extend(row.iter().copied().enumerate().filter(|&(_, x)| x != 0.0));
            links.len()
        });
        Self { ends: ends.collect(), links, constant }
    }
}

/// Affine maps on `d` numbers: `d` rows with the constant in column `d`, in blocks of `W` columns
/// that the compiler can lay out side by side.
struct Maps<const W: usize> {
    d: usize,
    blocks: usize,
    now: Vec<[f64; W]>,
    next: Vec<[f64; W]>,
}

#[inline(always)]
fn add_scaled<const W: usize>(to: &mut [[f64; W]], x: f64, from: &[[f64; W]]) {
    for (to, from) in to.iter_mut().zip(from) {
        for (o, y) in to.iter_mut().zip(from) {
            *o += x * y;
        }
    }
}

/// Writes `after` applied after `before` into `out`.
fn compose<const W: usize>(
    after: &[[f64; W]],
    before: &[[f64; W]],
    out: &mut [[f64; W]],
    (d, blocks): (usize, usize),
) {
    for (row, a) in out.chunks_exact_mut(blocks).zip(after.chunks_exact(blocks)) {
        let a = a.as_flattened();
        row.fill([0.0; W]);
        row.as_flattened_mut()[d] = a[d];
        for (&x, from) in a[..d].iter().zip(before.chunks_exact(blocks)) {
            if x != 0.0 {
                add_scaled(row, x, from);
            }
        }
    }
}

impl<const W: usize> Maps<W> {
    fn identity(d: usize) -> Self {
        let blocks = (d + 1).div_ceil(W);
        let mut maps =
            Self { d, blocks, now: vec![[0.0; W]; d * blocks], next: vec![[0.0; W]; d * blocks] };
        maps.reset();
        maps
    }

    fn reset(&mut self) {
        self.now.fill([0.0; W]);
        for i in 0..self.d {
            self.set(i, i, 1.0);
        }
    }

    fn set(&mut self, row: usize, column: usize, value: f64) {
        self.now.as_flattened_mut()[row * self.blocks * W + column] = value;
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.now.as_flattened()[i * self.blocks * W..][..=self.d]
    }

    fn apply(&mut self, map: &Sparse) {
        let mut from = 0;
        let rows = self.next.chunks_exact_mut(self.blocks);
        for ((row, &end), &constant) in rows.zip(&map.ends).zip(&map.constant) {
            row.fill([0.0; W]);
            row.as_flattened_mut()[self.d] = constant;
            for &(j, x) in &map.links[from..end] {
                add_scaled(row, x, &self.now[j * self.blocks..][..self.blocks]);
            }
            from = end;
        }
        std::mem::swap(&mut self.now, &mut self.next);
    }

    /// Turns rows `first..first + 3`.
    fn rotate(&mut self, r: &[Vec3; 3], first: usize) {
        let rows = &mut self.now[first * self.blocks..][..3 * self.blocks];
        let (x, rest) = rows.split_at_mut(self.blocks);
        let (y, z) = rest.split_at_mut(self.blocks);
        for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
            for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
                let v = [*x, *y, *z];
                [*x, *y, *z] = r.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
            }
        }
    }

    fn scale(&mut self, row: usize, by: f64) {
        self.now[row * self.blocks..][..self.blocks].as_flattened_mut().iter_mut().for_each(|v| {
            *v *= by;
        });
    }

    /// Applies a 2x2 real matrix `m` to consecutive rows `first` and `first + 1` (used for
    /// Provotorov `[M_zb, beta_D]` dipolar-order ihMT coupling).
    fn apply_2x2(&mut self, m: &[[f64; 2]; 2], first: usize) {
        let rows = &mut self.now[first * self.blocks..][..2 * self.blocks];
        let (r0, r1) = rows.split_at_mut(self.blocks);
        for (a, b) in r0.as_flattened_mut().iter_mut().zip(r1.as_flattened_mut().iter_mut()) {
            let (x, y) = (*a, *b);
            *a = m[0][0] * x + m[0][1] * y;
            *b = m[1][0] * x + m[1][1] * y;
        }
    }

    /// Repeats the map `count` times, at least once.
    fn power(&mut self, mut count: usize, total: &mut Vec<[f64; W]>) {
        let shape = (self.d, self.blocks);
        let mut started = false;
        while count > 0 {
            if count & 1 == 1 {
                if started {
                    compose(&self.now, total, &mut self.next, shape);
                    std::mem::swap(total, &mut self.next);
                } else {
                    total.clone_from(&self.now);
                    started = true;
                }
            }
            count >>= 1;
            if count > 0 {
                compose(&self.now, &self.now, &mut self.next, shape);
                std::mem::swap(&mut self.now, &mut self.next);
            }
        }
    }
}

pub(super) fn build_rf_op(
    model: &VoxelModel,
    part: &Stretch,
    b1_scale: f64,
    b0: f64,
) -> Result<RfOp, Error> {
    if let Some(op) = independent_rf(model, part, b1_scale, b0) {
        return Ok(op);
    }
    dense_rf(model, part, b1_scale, b0)
}

// Equal relaxation rates give each independent 3×3 block the same scaling
// in the exponential as the full matrix. Diffusion and walls act outside RF.
fn independent_rf(model: &VoxelModel, part: &Stretch, b1: f64, b0: f64) -> Option<RfOp> {
    let water = &model.water;
    let c = water.len();
    let first = &water[0];
    if c < 2
        || !model.bound.is_empty()
        || !model.water_exchange.is_empty()
        || !model.bound_exchange.is_empty()
        || !water
            .iter()
            .all(|w| w.t1 == first.t1 && w.t2 == first.t2 && w.inflow_rate == first.inflow_rate)
    {
        return None;
    }
    let mut single = VoxelModel { water: vec![first.clone()], ..model.clone() };
    let mut blocks = BTreeMap::new();
    let mut alone = Vec::with_capacity(c);
    let mut offset = vec![C64::ZERO; 2 * c];

    for (p, w) in water.iter().enumerate() {
        let block =
            blocks.entry((w.fraction.to_bits(), w.freq_offset_hz.to_bits())).or_insert_with(|| {
                single.water[0].fraction = w.fraction;
                single.water[0].freq_offset_hz = w.freq_offset_hz;
                dense_rf(&single, part, b1, b0).expect("a single water pool has no bound component")
            });
        if !block.offset.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return None;
        }
        let rows = block.alone.as_ref()?[0];
        alone.push(rows);
        for r in 0..2 {
            offset[r * c + p] = block.offset[r];
        }
    }
    Some(RfOp { columns: Vec::new(), offset, finite: true, alone: Some(alone) })
}

pub(super) fn dense_rf(
    model: &VoxelModel,
    part: &Stretch,
    b1_scale: f64,
    b0: f64,
) -> Result<RfOp, Error> {
    Ok(RfPlan::new(model, part, b1_scale, b0)?.op(model))
}

/// What a pulse does apart from the frequency of the water. The frequencies behind T2' share it.
pub(super) struct RfPlan<'a> {
    part: &'a Stretch,
    b1_scale: f64,
    b0: f64,
    layout: RfLayout,
    /// Equal steps per sample, and their duration.
    parts: usize,
    dt: f64,
    /// Transverse state of the bound pools at the start of a cut piece, as a share of their Mz.
    tilts: Vec<(usize, f64, f64)>,
    /// Relaxation and exchange over half a step.
    half: Sparse,
    /// Per sample and bound pool.
    bound: Vec<BoundStep>,
}

enum BoundStep {
    Turn([Vec3; 3]),
    Saturate(f64),
    Provotorov([[f64; 2]; 2]),
}

impl<'a> RfPlan<'a> {
    pub(super) fn new(
        model: &VoxelModel,
        part: &'a Stretch,
        b1_scale: f64,
        b0: f64,
    ) -> Result<Self, Error> {
        let rf = &part.rf;
        let layout = RfLayout::new(model);
        let d = layout.dim;
        let min_lorentz_t2 = model
            .bound
            .iter()
            .filter(|bp| bp.lineshape == Lineshape::Lorentz)
            .map(|bp| bp.t2 / 30.0)
            .fold(10e-6_f64, f64::min);
        let parts = (rf.dt / min_lorentz_t2).ceil().max(1.0) as usize;
        let dt = rf.dt / parts as f64;
        let mut plan = Self {
            part,
            b1_scale,
            b0,
            parts,
            dt,
            tilts: Vec::new(),
            half: Sparse::default(),
            bound: Vec::with_capacity(rf.b1.len() * model.bound.len()),
            layout,
        };
        if rf.b1.is_empty() {
            return Ok(plan);
        }
        let layout = &plan.layout;

        let rel_gen = layout.generator(model);
        let scaled_half: Vec<f64> = rel_gen.iter().map(|&v| v * (dt / 2.0)).collect();
        let e_half = expm_real(&scaled_half, d);
        let eq_half: Vec<f64> = (0..d)
            .map(|i| {
                let mut s = layout.eq[i];
                for j in 0..d {
                    s -= e_half[i * d + j] * layout.eq[j];
                }
                s
            })
            .collect();
        plan.half = Sparse::new(&e_half, eq_half);

        let frame_b0 = b0 + part.carrier;
        // Within a cut pulse the bound pool is already tilted when a piece starts. Its transverse
        // part forgets in a few T2, so the last bit of the pulse gives it as a share of Mz.
        for (bi, bp) in model.bound.iter().enumerate() {
            if !layout.bound_is_3d[bi] || part.lead.b1.is_empty() {
                continue;
            }
            let steps = (part.lead.dt / min_lorentz_t2).ceil().max(1.0) as usize;
            let step = part.lead.dt / steps as f64;
            let decay = (-step / (2.0 * bp.t2)).exp();
            let (mut x, mut y) = (0.0, 0.0);
            for &(bx, by) in &part.lead.b1 {
                let r = bloch::rotation(
                    (bx * b1_scale, by * b1_scale),
                    frame_b0 - bp.freq_offset_hz,
                    step,
                );
                for _ in 0..steps {
                    let v = [x * decay, y * decay, 1.0];
                    let [u, v, z] =
                        [0, 1, 2].map(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2]);
                    // Re-express the transverse state as a fraction of *remaining* Mz.
                    // A zero crossing invalidates this reduced description of the bound pool.
                    if !z.is_finite() || z <= f64::EPSILON.sqrt() {
                        return Err(Kind::Unsettled
                            .error("cut RF: bound longitudinal magnetisation lost its reference"));
                    }
                    [x, y] = [decay * u / z, decay * v / z];
                }
            }
            plan.tilts.push((layout.bound_offset[bi], x, y));
        }
        let mut lines = vec![mt::Line::default(); model.bound.len()];
        let ratio = |bp: &BoundPool| {
            part.bands.as_ref().map_or(1.0, |v| v.ratio(b0 - bp.freq_offset_hz, bp.t2))
        };
        let ratios: Vec<f64> = model.bound.iter().map(ratio).collect();
        debug_assert_eq!(part.freq.len(), rf.b1.len());
        // The power spectrum of the whole pulse for each dipolar bound pool, so dual-band
        // cosine-modulated pulses, off-resonance sinc pulses, and arbitrary waveforms use exact
        // spectral moments `(mean_eta, mean_eta2)` instead of a sign-flip heuristic.
        let dipolar = |bi: usize| part.dipolar.as_ref().and_then(|v| v[bi].as_deref());
        for (i, &freq) in part.freq.iter().enumerate() {
            let b1 = plan.b1(i);
            let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
            let extra_b0 = plan.extra_b0(i);
            for (bi, bp) in model.bound.iter().enumerate() {
                plan.bound.push(if layout.bound_is_3d[bi] {
                    let offset = frame_b0 - extra_b0 - bp.freq_offset_hz;
                    BoundStep::Turn(bloch::rotation(b1, offset, dt))
                } else {
                    // As in `mt::pulse_super_lorentz`: the pulse frequency plus the offset.
                    let df = freq + b0 - extra_b0 - bp.freq_offset_hz;
                    let g_sl = if let Some(ax) = bp.fiber_axis {
                        let n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
                        mt::tabled_fiber(df, bp.t2, ax[2] / n)
                    } else {
                        lines[bi].at(df, bp.t2)
                    };
                    let rate = PI * w1_sq * ratios[bi] * g_sl;
                    if let Some(dip) = bp.dipolar {
                        let base_offset = part.carrier + b0 - extra_b0 - bp.freq_offset_hz;
                        let (m1, m2) = dipolar(bi).map_or_else(
                            || {
                                let eta = df / dip.local_hz;
                                (eta, eta * eta)
                            },
                            |spec| {
                                mt::provotorov_spectral_moments(
                                    spec,
                                    base_offset,
                                    bp.t2,
                                    dip.local_hz,
                                )
                            },
                        );
                        let m = mt::provotorov_step_2x2_general(rate, m1, m2, dt);
                        // Blend dipolar-bearing fraction with non-dipolar fraction (1 - f).
                        let f = dip.fraction;
                        let plain = (-rate * dt).exp();
                        BoundStep::Provotorov([
                            [f * m[0][0] + (1.0 - f) * plain, f * m[0][1]],
                            [m[1][0], m[1][1]],
                        ])
                    } else {
                        BoundStep::Saturate((-rate * dt).exp())
                    }
                });
            }
        }
        Ok(plan)
    }

    fn b1(&self, sample: usize) -> (f64, f64) {
        let (x, y) = self.part.rf.b1[sample];
        (x * self.b1_scale, y * self.b1_scale)
    }

    fn extra_b0(&self, sample: usize) -> f64 {
        self.part.b0_eddy.as_ref().map_or(0.0, |e| e[sample])
    }

    /// The pulse for water with the frequencies of `model`. Everything else in it is as in `new`.
    pub(super) fn op(&self, model: &VoxelModel) -> RfOp {
        match self.layout.dim + 1 {
            ..=4 => self.build::<4>(model),
            5..=8 => self.build::<8>(model),
            9..=10 => self.build::<10>(model),
            _ => self.build::<16>(model),
        }
    }

    fn build<const W: usize>(&self, model: &VoxelModel) -> RfOp {
        let mut maps = Maps::<W>::identity(self.layout.dim);
        for &(o, x, y) in &self.tilts {
            maps.set(o, o + 2, x);
            maps.set(o + 1, o + 2, y);
        }
        let samples = self.part.rf.b1.len();
        let pools = model.bound.len();
        let repeats = self.parts >= 12;
        let (mut before, mut total) = (Vec::new(), Vec::new());
        if repeats {
            before.clone_from(&maps.now);
        }
        let carrier = if self.part.between { 0.0 } else { self.part.carrier };
        let mut turns = vec![[[0.0; 3]; 3]; model.water.len()];
        for i in 0..samples {
            let (b1, extra_b0) = (self.b1(i), self.extra_b0(i));
            if i == 0 || b1 != self.b1(i - 1) || extra_b0 != self.extra_b0(i - 1) {
                for (turn, wp) in turns.iter_mut().zip(&model.water) {
                    let offset = self.b0 + carrier - extra_b0 - wp.freq_offset_hz;
                    *turn = bloch::rotation(b1, offset, self.dt);
                }
            }
            if repeats {
                maps.reset();
            }
            for _ in 0..if repeats { 1 } else { self.parts } {
                maps.apply(&self.half);
                for (w, turn) in turns.iter().enumerate() {
                    maps.rotate(turn, 3 * w);
                }
                for (step, &o) in
                    self.bound[i * pools..][..pools].iter().zip(&self.layout.bound_offset)
                {
                    match step {
                        BoundStep::Turn(r) => maps.rotate(r, o),
                        BoundStep::Saturate(by) => maps.scale(o, *by),
                        BoundStep::Provotorov(m) => maps.apply_2x2(m, o),
                    }
                }
                maps.apply(&self.half);
            }
            if repeats {
                maps.power(self.parts, &mut total);
                compose(&total, &before, &mut maps.next, (maps.d, maps.blocks));
                std::mem::swap(&mut before, &mut maps.next);
            }
        }
        if repeats {
            std::mem::swap(&mut maps.now, &mut before);
        }

        // Return the transverse water components to the frame at the start of this stretch.
        if carrier != 0.0 {
            let (s, c) = (2.0 * PI * carrier * self.part.rf.duration()).sin_cos();
            let back = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
            for w in 0..model.water.len() {
                maps.rotate(&back, 3 * w);
            }
        }
        self.epg(model, &maps)
    }

    fn epg<const W: usize>(&self, model: &VoxelModel, maps: &Maps<W>) -> RfOp {
        let layout = &self.layout;
        let (c, b) = (model.water.len(), model.bound.len());
        let dip_slots: Vec<usize> = (0..b)
            .filter(|&bi| layout.bound_has_dipolar[bi])
            .map(|bi| layout.bound_z(bi) + 1)
            .collect();
        let d_dip = dip_slots.len();

        // Direct O((3C+B+D)^2) conversion from real [x, y, z, b_z, beta_D] to complex EPG
        // [F+_0..C-1, F-_0..C-1, Z_w0..C-1, Z_b0..B-1, beta_D0..D-1], keeping rows F+ (0..c)
        // and Z/B/D (2c..dim) in column-major order with zero intermediate matrix allocations.
        let dim = 3 * c + b + d_dip;
        let out_rows = 2 * c + b + d_dip;
        let d = layout.dim;
        let mut columns = Vec::with_capacity(dim * out_rows);
        let mut offset = Vec::with_capacity(out_rows);
        for w in 0..c {
            let rx = maps.row(3 * w);
            let ry = maps.row(3 * w + 1);
            offset.push(C64::new(rx[d], ry[d]));
        }
        for w in 0..c {
            offset.push(C64::new(maps.row(3 * w + 2)[d], 0.0));
        }
        for bi in 0..b {
            offset.push(C64::new(maps.row(layout.bound_z(bi))[d], 0.0));
        }
        for &ds in &dip_slots {
            offset.push(C64::new(maps.row(ds)[d], 0.0));
        }

        let mut finite = offset.iter().all(|v| v.re.is_finite() && v.im.is_finite());
        let mut apart = b == 0 && d_dip == 0;
        let mut push = |val: C64, off_block: bool| {
            if !(val.re.is_finite() && val.im.is_finite()) {
                finite = false;
            }
            if off_block && val != C64::ZERO {
                apart = false;
            }
            columns.push(val);
        };

        // Columns 0..c: F+_v  (x_v = 0.5 F+_v, y_v = -0.5i F+_v)
        for v in 0..c {
            let (cx, cy) = (3 * v, 3 * v + 1);
            for w in 0..c {
                let rx = maps.row(3 * w);
                let ry = maps.row(3 * w + 1);
                push(C64::new(0.5 * (rx[cx] + ry[cy]), 0.5 * (ry[cx] - rx[cy])), w != v);
            }
            for w in 0..c {
                let rz = maps.row(3 * w + 2);
                push(C64::new(0.5 * rz[cx], -0.5 * rz[cy]), w != v);
            }
            for bi in 0..b {
                let rb = maps.row(layout.bound_z(bi));
                push(C64::new(0.5 * rb[cx], -0.5 * rb[cy]), true);
            }
            for &ds in &dip_slots {
                let rd = maps.row(ds);
                push(C64::new(0.5 * rd[cx], -0.5 * rd[cy]), true);
            }
        }
        // Columns c..2c: F-_v  (x_v = 0.5 F-_v, y_v = +0.5i F-_v)
        for v in 0..c {
            let (cx, cy) = (3 * v, 3 * v + 1);
            for w in 0..c {
                let rx = maps.row(3 * w);
                let ry = maps.row(3 * w + 1);
                push(C64::new(0.5 * (rx[cx] - ry[cy]), 0.5 * (ry[cx] + rx[cy])), w != v);
            }
            for w in 0..c {
                let rz = maps.row(3 * w + 2);
                push(C64::new(0.5 * rz[cx], 0.5 * rz[cy]), w != v);
            }
            for bi in 0..b {
                let rb = maps.row(layout.bound_z(bi));
                push(C64::new(0.5 * rb[cx], 0.5 * rb[cy]), true);
            }
            for &ds in &dip_slots {
                let rd = maps.row(ds);
                push(C64::new(0.5 * rd[cx], 0.5 * rd[cy]), true);
            }
        }
        // Columns 2c..3c: Z_v
        for v in 0..c {
            let cz = 3 * v + 2;
            for w in 0..c {
                let rx = maps.row(3 * w);
                let ry = maps.row(3 * w + 1);
                push(C64::new(rx[cz], ry[cz]), w != v);
            }
            for w in 0..c {
                let rz = maps.row(3 * w + 2);
                push(C64::new(rz[cz], 0.0), w != v);
            }
            for bi in 0..b {
                let rb = maps.row(layout.bound_z(bi));
                push(C64::new(rb[cz], 0.0), true);
            }
            for &ds in &dip_slots {
                let rd = maps.row(ds);
                push(C64::new(rd[cz], 0.0), true);
            }
        }
        // Columns 3c..3c+b: B_k
        for bk in 0..b {
            let cb = layout.bound_z(bk);
            for w in 0..c {
                let rx = maps.row(3 * w);
                let ry = maps.row(3 * w + 1);
                push(C64::new(rx[cb], ry[cb]), true);
            }
            for w in 0..c {
                let rz = maps.row(3 * w + 2);
                push(C64::new(rz[cb], 0.0), true);
            }
            for bi in 0..b {
                let rb = maps.row(layout.bound_z(bi));
                push(C64::new(rb[cb], 0.0), true);
            }
            for &ds in &dip_slots {
                let rd = maps.row(ds);
                push(C64::new(rd[cb], 0.0), true);
            }
        }
        // Columns 3c+b..3c+b+d_dip: beta_D_k
        for &cd in &dip_slots {
            for w in 0..c {
                let rx = maps.row(3 * w);
                let ry = maps.row(3 * w + 1);
                push(C64::new(rx[cd], ry[cd]), true);
            }
            for w in 0..c {
                let rz = maps.row(3 * w + 2);
                push(C64::new(rz[cd], 0.0), true);
            }
            for bi in 0..b {
                let rb = maps.row(layout.bound_z(bi));
                push(C64::new(rb[cd], 0.0), true);
            }
            for &ds in &dip_slots {
                let rd = maps.row(ds);
                push(C64::new(rd[cd], 0.0), true);
            }
        }

        let alone = (finite && apart).then(|| {
            let at = |row: usize, col: usize| columns[col * out_rows + row];
            (0..c)
                .map(|w| {
                    [
                        [at(w, w), at(w, c + w), at(w, 2 * c + w)],
                        [at(c + w, w), at(c + w, c + w), at(c + w, 2 * c + w)],
                    ]
                })
                .collect()
        });
        RfOp { columns, offset, finite, alone }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::preset;

    fn bits(op: &RfOp) -> Vec<[u64; 2]> {
        (op.columns.iter().chain(&op.offset)).map(|v| [v.re.to_bits(), v.im.to_bits()]).collect()
    }

    fn pulse(dt: f64) -> Stretch {
        let b1 = (0..24).map(|i| {
            let i = (i / 2) as f64;
            (9e-6 * (0.7 * i).sin(), 6e-6 * (1.3 * i).cos())
        });
        Stretch::whole(&Rf { dt, b1: b1.collect() }, 0.0)
    }

    fn models() -> Vec<VoxelModel> {
        let mut found = Vec::new();
        for shape in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
            let mut model = preset("myelin_mt");
            model.bound.iter_mut().for_each(|b| b.lineshape = shape);
            // More pools than one block of columns can hold.
            let mut wide = model.clone();
            for i in 0..4 {
                let mut extra = model.water[1].clone();
                extra.freq_offset_hz += 7.0 * i as f64;
                wide.water.push(extra);
            }
            found.extend([model, wide]);
        }
        found
    }

    #[test]
    fn the_layout_of_the_columns_does_not_change_a_bit() {
        for model in models() {
            for dt in [5e-6, 67e-6] {
                let part = pulse(dt);
                let plan = RfPlan::new(&model, &part, 0.9, 17.0).unwrap();
                let good = bits(&plan.build::<4>(&model));
                assert_eq!(good, bits(&plan.build::<8>(&model)));
                assert_eq!(good, bits(&plan.build::<16>(&model)));
                assert_eq!(good, bits(&plan.op(&model)));
            }
        }
    }

    #[test]
    fn one_plan_serves_every_frequency_of_the_water() {
        for model in models() {
            let part = pulse(67e-6);
            let plan = RfPlan::new(&model, &part, 0.9, 17.0).unwrap();
            for shift in [-36_000.0, -3.0, 250.0] {
                let mut moved = model.clone();
                moved.water.iter_mut().for_each(|w| w.freq_offset_hz += shift);
                let alone = dense_rf(&moved, &part, 0.9, 17.0).unwrap();
                assert_eq!(bits(&alone), bits(&plan.op(&moved)));
            }
        }
    }

    #[test]
    fn repeated_squaring_equals_the_steps_one_by_one() {
        for model in models() {
            let part = pulse(200e-6);
            let plan = RfPlan::new(&model, &part, 1.1, -30.0).unwrap();
            assert!(plan.parts >= 12);
            let mut fine = part.rf.clone();
            fine.b1 = fine.b1.iter().flat_map(|&b| std::iter::repeat_n(b, plan.parts)).collect();
            fine.dt /= plan.parts as f64;
            let mut slow = Stretch::whole(&fine, 0.0);
            slow.freq = part.freq.iter().flat_map(|&f| [f].repeat(plan.parts)).collect();
            let slow = dense_rf(&model, &slow, 1.1, -30.0).unwrap();
            let fast = plan.op(&model);
            for (a, b) in
                fast.columns.iter().chain(&fast.offset).zip(slow.columns.iter().chain(&slow.offset))
            {
                assert!(a.sub(*b).re.hypot(a.sub(*b).im) < 1e-12);
            }
        }
    }

    #[test]
    fn a_pulse_without_samples_does_nothing() {
        let model = preset("myelin_mt");
        let part = Stretch::whole(&Rf { dt: 1e-6, b1: vec![] }, 0.0);
        let op = dense_rf(&model, &part, 1.0, 0.0).unwrap();
        assert!(op.finite && op.offset.iter().all(|v| *v == C64::ZERO));
    }

    #[test]
    fn dipolar_order_follows_the_whole_pulse_when_it_is_cut() {
        // Both sides at 7 kHz at once build no dipolar order. Cut into pieces of 10 us, each piece
        // used its own spectrum, 100 kHz wide.
        let mut model = preset("myelin_mt");
        for pool in &mut model.bound {
            pool.lineshape = Lineshape::SuperLorentz;
            pool.dipolar = Some(mt::DipolarOrder { t1d: 8e-3, local_hz: 6000.0, fraction: 1.0 });
        }
        for sides in [1.0, 2.0] {
            let b1 = (0..200).map(|i| {
                let (s, c) = (2.0 * PI * 7000.0 * (f64::from(i) + 0.5) * 1e-5).sin_cos();
                if sides == 2.0 { (8e-6 * c, 0.0) } else { (8e-6 * c, 8e-6 * s) }
            });
            let rf = Rf { dt: 1e-5, b1: b1.collect() };
            let ready = || Stretch::whole(&rf, 0.0).for_bound(&model, &mut Default::default());
            let steps = |part: &Stretch| -> Vec<[[f64; 2]; 2]> {
                let plan = RfPlan::new(&model, part, 1.0, 0.0).unwrap();
                (plan.bound.iter())
                    .map(|step| match step {
                        BoundStep::Provotorov(m) => *m,
                        _ => panic!("a pool without dipolar order"),
                    })
                    .collect()
            };
            let whole = steps(&ready());
            let cut: Vec<_> = ready().split_every(1, 1).0.iter().flat_map(&steps).collect();
            let far = (whole.iter().flatten().flatten().zip(cut.iter().flatten().flatten()))
                .fold(0.0, |far: f64, (a, b)| far.max((a - b).abs()));
            // What a pool at rest holds afterwards: the one-sided pulse left 4.1e-4 of dipolar order
            // as a whole and nothing at all in pieces.
            let order = |steps: &[[[f64; 2]; 2]]| {
                let rest = [1.0, 0.0];
                steps
                    .iter()
                    .fold(rest, |[z, d], m| [m[0][0] * z + m[0][1] * d, m[1][0] * z + m[1][1] * d])
                    [1]
            };
            assert!(sides == 2.0 || order(&cut) > 4e-4, "{:.1e}", order(&cut));
            assert!(whole.len() == cut.len() && far < 1e-12, "{sides} sides: {far:.1e}");
        }
    }
}
