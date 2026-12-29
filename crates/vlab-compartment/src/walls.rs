use super::*;

// ---------------------------------------------------------------------------
// Restricted diffusion in the Gaussian phase approximation
// ---------------------------------------------------------------------------
//
// Inside walls the position of a spin stays correlated with where it was:
// `<x(t) x(t')> = sum_m B_m exp(-kappa_m |t - t'|)` along every restricted direction. For a
// pathway whose wavevector changes at the rate `u(t)`, the signal falls by `exp(-sum_m B_m I_m)`
// with `I_m = integral u(t) . a_m(t) dt` and `a_m' = u - kappa_m a_m`. The vectors `a_m` are the
// memory: they remember earlier gradients for a time `1 / kappa_m`. A pathway that is stored
// along z feels no gradient, so its memory only fades; a pulse that turns F- into F+ hands over
// the memory with the opposite sign. With `kappa -> 0` this is free diffusion again.

/// Number of slowest terms that are followed one by one. The first alone carries 99% of the
/// correlation.
pub(super) const WALL_OWN: usize = 6;
/// All terms that keep a memory: the slowest ones and one that stands for all the others. That
/// last one has their summed weight and their summed `B_m / kappa_m`, so both a sudden and a slow
/// gradient see the right total. In between it is an approximation, and it leaves out up to 3% of
/// the signal loss when the space is so wide (`radius^2 / diffusivity` hundreds of times the
/// gradient duration) that the water hardly meets a wall; such water belongs in
/// `WaterPool::diffusion`.
const WALL_TERMS: usize = WALL_OWN + 1;

/// How finely `Walls::hash` tells memories apart, in units of `1 / radius`, for the slowest term.
/// Pathways that differ less count as one. A finer step hardly changes the signal, but it keeps
/// so many pathways apart that the limit on their number throws away far more than it gains.
const WALL_STEP: f64 = 1e-2;

/// First zeros of `J1'(x)` (cylinder) to three digits; `wall_modes` refines them.
const CYLINDER_NEAR: [f64; WALL_OWN] = [1.841, 5.331, 8.536, 11.706, 14.864, 18.016];

/// Bessel function of the first kind for whole `n`, from its integral over half a turn. The
/// trapezium rule converges faster than any power here; 96 points are exact to rounding below
/// `x = 40`.
pub(super) fn bessel_j(n: i32, x: f64) -> f64 {
    const STEPS: usize = 96;
    let h = PI / STEPS as f64;
    let term = |tau: f64| (n as f64 * tau - x * tau.sin()).cos();
    let inner: f64 = (1..STEPS).map(|k| term(k as f64 * h)).sum();
    (0.5 * (term(0.0) + term(PI)) + inner) / STEPS as f64
}

fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut f_lo = f(lo);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if (f_mid < 0.0) == (f_lo < 0.0) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Diffusion between reflecting walls of radius 1 with diffusivity 1: the decay rates
/// `kappa_m = mu_m^2` and the weights `B_m` of the position correlation along one restricted
/// direction. The last entry stands for all terms beyond the first `WALL_OWN`.
pub(super) fn wall_modes(shape: Shape) -> ([f64; WALL_TERMS], [f64; WALL_TERMS]) {
    use std::sync::OnceLock;
    static SPHERE_MODES: OnceLock<([f64; WALL_TERMS], [f64; WALL_TERMS])> = OnceLock::new();
    static CYLINDER_MODES: OnceLock<([f64; WALL_TERMS], [f64; WALL_TERMS])> = OnceLock::new();
    let slot = match shape {
        Shape::Sphere => &SPHERE_MODES,
        Shape::Cylinder => &CYLINDER_MODES,
    };
    *slot.get_or_init(|| compute_wall_modes(shape))
}

fn compute_wall_modes(shape: Shape) -> ([f64; WALL_TERMS], [f64; WALL_TERMS]) {
    let mut rate = [0.0; WALL_TERMS];
    let mut weight = [0.0; WALL_TERMS];
    // `sum B_m` is the mean square of one coordinate; `sum B_m / kappa_m` sets the loss under a
    // slow gradient (Neuman 1974).
    let (shift, all, all_over_rate) = match shape {
        Shape::Sphere => (2.0, 1.0 / 5.0, 8.0 / 175.0),
        Shape::Cylinder => (1.0, 1.0 / 4.0, 7.0 / 96.0),
    };
    for m in 0..WALL_OWN {
        let mu = match shape {
            Shape::Sphere => {
                // Zeros of the derivative of the spherical Bessel function j1, one per interval.
                let f = |x: f64| 2.0 * x * x.cos() - (2.0 - x * x) * x.sin();
                let k = (m + 1) as f64;
                bisect(f, (k - 0.5) * PI, k * PI)
            }
            Shape::Cylinder => {
                let f = |x: f64| bessel_j(0, x) - bessel_j(1, x) / x;
                bisect(f, CYLINDER_NEAR[m] - 0.3, CYLINDER_NEAR[m] + 0.3)
            }
        };
        rate[m] = mu * mu;
        weight[m] = 2.0 / (mu * mu * (mu * mu - shift));
    }
    let own: f64 = weight[..WALL_OWN].iter().sum();
    let own_over_rate: f64 = (0..WALL_OWN).map(|m| weight[m] / rate[m]).sum();
    weight[WALL_OWN] = all - own;
    rate[WALL_OWN] = (all - own) / (all_over_rate - own_over_rate);
    (rate, weight)
}

/// The integrals of `exp(-x s)` against powers of `s` that one straight piece of gradient needs.
pub(super) struct Fading {
    pub(super) decay: f64,
    pub(super) f1: f64,
    pub(super) f2: f64,
    pub(super) f3: f64,
    pub(super) m1: f64,
    pub(super) h1: f64,
    pub(super) h2: f64,
}

impl Fading {
    pub(super) fn new(x: f64) -> Self {
        if x < 0.5 {
            // Power series; the closed forms below lose digits when `x` is small.
            let (mut f1, mut f2, mut f3, mut m1, mut h1, mut h2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut power = 1.0; // (-x)^j
            let mut fact = 1.0; // j!
            for j in 0..18 {
                let jf = j as f64;
                let f1_term = power / (fact * (jf + 1.0));
                let f2_term = f1_term / (jf + 2.0);
                f1 += f1_term;
                f2 += f2_term;
                f3 += f2_term / (jf + 3.0);
                m1 += power / (fact * (jf + 2.0));
                h1 += f1_term / (jf + 3.0);
                h2 += f2_term / (jf + 4.0);
                power *= -x;
                fact *= jf + 1.0;
            }
            return Fading { decay: (-x).exp(), f1, f2, f3, m1, h1, h2 };
        }
        let decay = (-x).exp();
        let inv = 1.0 / x;
        let f1 = (1.0 - decay) * inv;
        let f2 = (1.0 - f1) * inv;
        let f3 = (0.5 - f2) * inv;
        let m1 = (inv - decay * (inv + 1.0)) * inv;
        let h1 = (0.5 - m1) * inv;
        let h2 = (1.0 / 3.0 - h1) * inv;
        Fading { decay, f1, f2, f3, m1, h1, h2 }
    }
}

/// One restricted compartment, prepared for the simulation.
struct Wall {
    pool: usize,
    /// First slot in the pathway memory, followed by one vector per wall mode.
    first: usize,
    axes: [usize; 3],
    width: usize,
    radius: f64,
    /// Decay rates `kappa_m` of the memory, in 1/s.
    kappa: [f64; WALL_TERMS],
    /// Weights `B_m` of the position correlation, in m^2.
    weight: [f64; WALL_TERMS],
    /// Unit axis of a cylinder; a sphere restricts every direction.
    axis: Option<Vec3>,
}

impl Wall {
    pub(super) fn across(&self, v: Vec3) -> Vec3 {
        match self.axis {
            Some(n) => {
                let along = dot3(v, n);
                [v[0] - along * n[0], v[1] - along * n[1], v[2] - along * n[2]]
            }
            None => v,
        }
    }
}

/// What a stretch of time does to one term of the memory. The memory after it and the loss in it
/// are both linear in the memory before it.
#[derive(Clone, Copy)]
struct TermStep {
    decay: f64,
    /// What the gradient adds to the memory.
    gain: Vec3,
    /// How much each part of the memory adds to the loss.
    line: Vec3,
}

/// What a stretch of time does to the memory of one restricted compartment.
#[derive(Clone)]
pub(super) struct WallStep {
    /// The wavevector does not change across the walls, so the memory only fades.
    still: bool,
    /// The loss that does not depend on the memory.
    own: f64,
    terms: [TermStep; WALL_TERMS],
}

impl WallStep {
    fn advance<const D: usize>(&self, memory: &mut [[f64; D]]) -> Option<f64> {
        if self.still {
            for (a, k) in memory.iter_mut().zip(&self.terms) {
                *a = a.map(|v| v * k.decay);
            }
            return None;
        }
        let mut sum = [0.0; D];
        for (a, k) in memory.iter_mut().zip(&self.terms) {
            for i in 0..D {
                sum[i] = Num::mul_add(a[i], k.line[i], sum[i]);
                a[i] = Num::mul_add(a[i], k.decay, k.gain[i]);
            }
        }
        Some(sum.iter().fold(self.own, |all, v| all + v))
    }

    /// This stretch and then `next`, as one.
    fn then(&mut self, next: &WallStep) {
        self.own += next.own;
        for (a, b) in self.terms.iter_mut().zip(&next.terms) {
            // Before `next` the memory is `decay * memory + gain`.
            self.own += dot3(a.gain, b.line);
            for i in 0..3 {
                a.line[i] += a.decay * b.line[i];
                a.gain[i] = a.gain[i] * b.decay + b.gain[i];
            }
            a.decay *= b.decay;
        }
        self.still &= next.still;
    }
}

/// All restricted compartments of a voxel model.
#[derive(Default)]
pub(super) struct Walls {
    list: Vec<Wall>,
    fading: HashMap<u64, Vec<[Fading; WALL_TERMS]>>,
    /// Length of `Mode::aux`.
    pub(super) len: usize,
    multipliers: Vec<i64>,
    /// Steps per unit of memory in each slot, see `hash`.
    steps: Vec<f64>,
}

impl Walls {
    #[cfg(test)]
    pub(super) fn new(model: &VoxelModel) -> Self {
        Self::with_axes(model, [true; 3])
    }

    pub(super) fn with_axes(model: &VoxelModel, active: [bool; 3]) -> Self {
        let mut list = Vec::new();
        let mut len = 0;
        let mut slots = Vec::new();
        let mut steps = Vec::new();
        for (pool, wp) in model.water.iter().enumerate() {
            let Some(r) = &wp.restriction else { continue };
            let (rate, share) = wall_modes(r.shape);
            let kappa = rate.map(|k| k * r.diffusivity / (r.radius * r.radius));
            let weight = share.map(|s| s * r.radius * r.radius);
            let axis = (r.shape == Shape::Cylinder).then(|| {
                let n = dot3(r.axis, r.axis).sqrt();
                [r.axis[0] / n, r.axis[1] / n, r.axis[2] / n]
            });
            // A sphere keeps the Cartesian axes independent. A tilted cylinder
            // projects the gradient and can generate memory on all three.
            let mut axes = [0; 3];
            let mut width = 0;
            for (i, &used) in active.iter().enumerate() {
                if axis.is_some() || used {
                    axes[width] = i;
                    width += 1;
                }
            }
            // Keep the full-space identity of each slot in the quantised key.
            let base = list.len() * 3 * WALL_TERMS;
            for mode in 0..WALL_TERMS {
                slots.extend(axes[..width].iter().map(|&i| base + 3 * mode + i));
                let fine = r.radius / WALL_STEP * share[mode] / share[0];
                steps.extend(axes[..width].iter().map(|_| fine));
            }
            list.push(Wall {
                pool,
                first: len,
                axes,
                width,
                radius: r.radius,
                kappa,
                weight,
                axis,
            });
            len += width * WALL_TERMS;
        }
        let multipliers = slots
            .into_iter()
            .map(|i| {
                let mut z = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) | 1) as i64
            })
            .collect();
        Walls { list, len, multipliers, steps, fading: HashMap::new() }
    }

    /// Every pathway sees the same decay integrals at a given duration. They are worked out
    /// here, before the pathways ask for them, so that asking changes nothing and many threads
    /// can ask at once. Only a small set of recent durations is kept, even for irregular trains.
    pub(super) fn prepare(&mut self, durations: &[f64]) {
        if self.is_empty() {
            return;
        }
        let new = durations.iter().filter(|t| !self.fading.contains_key(&t.to_bits())).count();
        if new > 0 && self.fading.len() + new > 64 {
            self.fading.clear();
        }
        for &t in durations {
            self.fading.entry(t.to_bits()).or_insert_with(|| {
                self.list.iter().map(|w| w.kappa.map(|k| Fading::new(k * t))).collect()
            });
        }
    }

    fn at(&self, t: f64) -> impl Iterator<Item = (&Wall, &[Fading; WALL_TERMS])> {
        let terms = self.fading.get(&t.to_bits()).expect("prepared for this duration");
        self.list.iter().zip(terms.iter())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// What a time `t`, one of those given to `prepare`, does to every memory while the wavevector
    /// changes at the rate `rate + slope * time`. All pathways share it.
    pub(super) fn step(&self, rate: Vec3, slope: Vec3, t: f64) -> Vec<WallStep> {
        if self.is_empty() {
            return Vec::new();
        }
        let step = |(wall, terms): (&Wall, &[Fading; WALL_TERMS])| {
            let u0 = wall.across(rate);
            let u1 = wall.across(slope);
            let (u00, u01, u11) = (dot3(u0, u0), dot3(u0, u1), dot3(u1, u1));
            // Beyond `width` nothing holds a memory.
            let on = |u: Vec3| {
                std::array::from_fn(|i| if i < wall.width { u[wall.axes[i]] } else { 0.0 })
            };
            let (u0, u1): (Vec3, Vec3) = (on(u0), on(u1));
            let mut own = 0.0;
            let terms = std::array::from_fn(|m| {
                let (k, weight) = (&terms[m], wall.weight[m]);
                own += weight
                    * (u00 * t * t * k.f2
                        + u01 * t.powi(3) * (k.h1 + k.f3)
                        + u11 * t.powi(4) * k.h2);
                TermStep {
                    decay: k.decay,
                    gain: [0, 1, 2].map(|i| u0[i] * t * k.f1 + u1[i] * t * t * k.f2),
                    line: [0, 1, 2].map(|i| weight * (u0[i] * t * k.f1 + u1[i] * t * t * k.m1)),
                }
            });
            WallStep { still: u00 == 0.0 && u11 == 0.0, own, terms }
        };
        self.at(t).map(step).collect()
    }

    /// The steps of consecutive stretches as one.
    pub(super) fn chain(steps: impl Iterator<Item = Vec<WallStep>>) -> Vec<WallStep> {
        let join = |mut all: Vec<WallStep>, next: Vec<WallStep>| {
            all.iter_mut().zip(&next).for_each(|(a, b)| a.then(b));
            all
        };
        steps.reduce(join).unwrap_or_default()
    }

    /// Carries the memory of one pathway through a `step` and adds to `lost[pool]` how much the
    /// logarithm of the signal of each restricted compartment falls. False if the memory only
    /// faded: then nothing is lost and `lost` is not read.
    pub(super) fn advance(&self, step: &[WallStep], aux: &mut [f64], lost: &mut [f64]) -> bool {
        let mut any = false;
        for (wall, step) in self.list.iter().zip(step) {
            let memory = &mut aux[wall.first..wall.first + wall.width * WALL_TERMS];
            let decay = match wall.width {
                0 => continue,
                1 => step.advance(memory.as_chunks_mut::<1>().0),
                2 => step.advance(memory.as_chunks_mut::<2>().0),
                _ => step.advance(memory.as_chunks_mut::<3>().0),
            };
            if let Some(decay) = decay {
                lost[wall.pool] += decay;
                any = true;
            }
        }
        any
    }

    /// Only restricted pools incur the additional loss accumulated by `advance`.
    pub(super) fn attenuate(&self, f: &mut [C64], losses: &[f64]) {
        for wall in &self.list {
            let loss = losses[wall.pool];
            if loss != 0.0 {
                f[wall.pool] = f[wall.pool].scale((-loss).exp());
            }
        }
    }

    /// Largest `q * radius` among the restricted compartments that still hold more than a
    /// thousandth of their water as transverse magnetisation with that wavevector and dephasing
    /// time in one of the `states`. Pathways that differ in their memory alone are added up first,
    /// so it does not matter how finely `hash` tells memories apart.
    pub(super) fn reach(&self, states: &States, model: &VoxelModel) -> f64 {
        let mut most = 0.0_f64;
        for wall in &self.list {
            let floor = 1e-3 * model.water[wall.pool].fraction;
            let mut from = 0;
            for same in states.keys.chunk_by(|a, b| a.0[..4] == b.0[..4]) {
                let rows = from..from + same.len();
                from = rows.end;
                let q = wall.across(states.q[rows.start]);
                let reach = dot3(q, q).sqrt() * wall.radius;
                // Few wavevectors reach further than all before them, so few have to be weighed.
                if reach > most
                    && rows.fold(C64::ZERO, |sum, i| sum.add(states.f(i)[wall.pool])).exceeds(floor)
                {
                    most = reach;
                }
            }
        }
        most
    }

    /// One number for the whole memory, so that pathways with a different history stay apart. A
    /// term counts in the loss by its weight `B_m`, so a term with a small weight takes larger
    /// steps: one step of any term changes the logarithm of the signal by less than
    /// `WALL_STEP * B_1 / radius^2 * q * radius`, and `B_1 / radius^2` is about 0.2. The sum is
    /// linear, so the opposite memory gives the opposite number, and no memory gives zero.
    pub(super) fn hash(&self, aux: &[f64]) -> i64 {
        // Without walls there is one number per row, but no step for it.
        let mut sum = 0_i64;
        for ((a, steps), &factor) in aux.iter().zip(&self.steps).zip(&self.multipliers) {
            sum = sum.wrapping_add(((a * steps).round() as i64).wrapping_mul(factor));
        }
        sum
    }
}
