use super::*;

/// How to sample the frequency quantile. The uniform rule is also used for
/// explicit spin counts, random walks and pulses at a single frequency.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quadrature {
    Uniform,
    Tails,
    /// The same frequency rule as Tails, with a different spatial integral in equilibrium.
    Folded,
    /// Keep the RF coordinate and average over shifts of the other two axes.
    Shifted(usize),
    /// A rank-one grid in all three coordinates when RF is independent of position.
    Translated,
}

// Numerical choice: limit the increase in sampling density near the two
// endpoints to a factor of 64. The map stays strictly increasing.
const STRENGTH: f64 = 63.0 / 64.0;

impl Quadrature {
    pub fn shifts(self) -> usize {
        match self {
            Self::Shifted(_) | Self::Translated => 13,
            _ => 1,
        }
    }

    /// The origin is at the centre of the voxel. Wrap each shift to preserve
    /// the uniform measure. No RF gradient can see a shifted coordinate.
    pub(super) fn shifted(self, mut r: Vec3, region: &Vec3, j: usize) -> Vec3 {
        let steps = match self {
            Self::Shifted(0) => [0, 1, 5],
            Self::Shifted(1) => [1, 0, 5],
            Self::Shifted(2) => [1, 5, 0],
            Self::Shifted(_) => unreachable!("invalid RF axis"),
            Self::Translated => [1, 3, 5],
            _ => return r,
        };
        for a in 0..3 {
            if steps[a] == 0 {
                continue;
            }
            let k = (j * steps[a]) % self.shifts();
            r[a] += region[a] * (k as f64 / self.shifts() as f64);
            if r[a] >= 0.5 * region[a] {
                r[a] -= region[a];
            }
        }
        r
    }

    /// Change variables in the Lorentz integral with
    /// q(u) = u - a sin(2 pi u)/(2 pi). Evaluate from the nearer endpoint
    /// to avoid losing the small tail probability when u is close to 1.
    #[inline]
    pub(super) fn lorentz(self, u: f64, rate: f64) -> f64 {
        if self == Self::Uniform || u == 0.5 {
            return rate / (2.0 * PI) * (PI * (u - 0.5)).tan();
        }
        let v = u.min(1.0 - u);
        let q = v - STRENGTH * (2.0 * PI * v).sin() / (2.0 * PI);
        rate / (2.0 * PI) * (u - 0.5).signum() / (PI * q).tan()
    }

    /// How much the spins at `u` count, compared with the average spin.
    pub(super) fn weight(self, u: f64) -> f64 {
        if self == Self::Uniform { 1.0 } else { 1.0 - STRENGTH * (2.0 * PI * u).cos() }
    }

    /// Divide each spin by n/q'(u). The cosine sums to zero over a full
    /// lattice, including the shifted prime lattice, so weights sum to one.
    #[inline]
    pub(super) fn divisor(self, i: usize, n: usize, step: usize, lattice: Lattice) -> f64 {
        if self == Self::Uniform {
            return n as f64;
        }
        let u = place(i, step, n, shift(lattice));
        n as f64 / (1.0 - STRENGTH * (2.0 * PI * u).cos())
    }
}

/// Steps of the lattice along x, y, z and the frequency axis.
///
/// A lattice cancels whole cycles of dephasing exactly, but not every combination of axes: with
/// steps 1, 19 and 49 a spoiler of 19 cycles along x and -1 along y leaves all spins in phase.
/// With 1024 places it also takes 1024 cycles along one axis for none at all. The second lattice
/// therefore has a prime number of places, so that the two never miss the same spoiler. Its steps
/// were found by trying random ones; the two sets share no such combination up to 30 cycles.
/// From 131,072 places on, each lattice alone misses none up to 40 cycles, and none up to 14 with
/// the frequency axis included. `measure` compares the two.
pub(super) fn steps(n: usize, lattice: Lattice) -> [usize; 4] {
    match (n, lattice) {
        (4096, Lattice::First) => [1, 965, 3823, 1517],
        (4093, Lattice::Second) => [1, 217, 2712, 3889],
        (16384, Lattice::First) => [1, 9175, 6501, 10491],
        (16381, Lattice::Second) => [1, 13346, 1052, 13732],
        (65536, Lattice::First) => [1, 65441, 47177, 36835],
        (65521, Lattice::Second) => [1, 59739, 33072, 27079],
        // Long echo trains accumulate x cycles and the preparation adds eight z cycles.
        // In frequency order the x step is the modular inverse of the frequency step.
        // Choose 279 and 340 so adjacent x harmonics stay apart. Search y and z under
        // the bounds above, with 8*z*inverse mod n near 0.40*n and 0.61*n respectively.
        // This keeps the spoiler away from low frequency harmonics in both lattices.
        (131072, Lattice::First) => [1, 40479, 69435, 83623],
        (131071, Lattice::Second) => [1, 95487, 17377, 65150],
        (262144, Lattice::First) => [1, 72591, 250125, 57125],
        (262139, Lattice::Second) => [1, 219561, 68580, 28655],
        (1048576, Lattice::First) => [1, 298007, 335533, 680051],
        (1048573, Lattice::Second) => [1, 761728, 988863, 924208],
        (2097152, Lattice::First) => [1, 1734209, 1402305, 1415639],
        (2097143, Lattice::Second) => [1, 1784091, 1171941, 369371],
        (4194304, Lattice::First) => [1, 3277035, 993895, 2483123],
        (4194301, Lattice::Second) => [1, 1322775, 2719839, 3094361],
        (_, Lattice::Cross) => {
            let [x, y, z, f] = steps(n, Lattice::First);
            [y, z, x, f]
        }
        (_, Lattice::First) => [1, 19, 49, 745],
        (_, Lattice::Second) => [1, 987, 555, 601],
    }
}

/// Dephasing between two pulses, in cycles across the region, and how long that gap lasts, for every
/// gap in one cycle. The time before the first pulse belongs to the gap after the last one, which
/// runs on into the next cycle.
fn gaps(p: &Program) -> Vec<(Vec3, f64)> {
    let (mut out, mut sum, mut time) = (Vec::new(), [0.0; 3], 0.0);
    for op in &p.ops {
        match op {
            Op::Free { t, moment, .. } => {
                (0..3).for_each(|a| sum[a] += moment[a] * p.region[a]);
                time += t;
            }
            Op::Pulse { .. } => {
                out.push((
                    std::mem::replace(&mut sum, [0.0; 3]),
                    std::mem::replace(&mut time, 0.0),
                ));
            }
            Op::Read => {}
        }
    }
    match out.first_mut() {
        Some(first) => {
            (0..3).for_each(|a| first.0[a] += sum[a]);
            first.1 += time;
        }
        None => out.push((sum, time)),
    }
    out
}

/// Part of the magnetisation that a lattice may keep in phase where the gradients of the sequence
/// should have spread it out, see `blind`. Above it that lattice is not used.
const BLIND: f64 = 0.01;

/// Cycles of the sequence over which `blind` follows dephasing that keeps growing.
const CYCLES_SEEN: usize = 16;

#[inline]
pub(super) fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

/// Does a lattice keep too much signal that a gradient should have spread out?
///
/// A lattice of n places with steps g puts all spins back in phase after k whole cycles across the
/// region whenever k . g is a multiple of n. Two lattices can share such a k: with 1024 and 1021
/// places a spoiler of (67, 30, -13) cycles fools both, and then they agree on a wrong answer. For
/// a dephasing m that is not whole, each such k nearby keeps about the product of sinc(m - k). That
/// is weighed by exp(-time / T2) for the time the magnetisation stands across the field to collect
/// m: a sum over hundreds of readouts in a train may be missed, but nothing is left of it. The
/// first excess is enough to reject the lattice. Cache only the verdict. The full
/// list of paths takes quadratic space in the number of pulses.
pub fn blind(p: &Program, t2: f64, spins: usize, lattice: Lattice, rule: Quadrature) -> bool {
    let key = (t2.to_bits(), spins, lattice, rule);
    if let Some(&answer) = p.blind.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return answer;
    }
    let answer = check_paths(&gaps(p), t2, spins, lattice, rule);
    let mut cache = p.blind.lock().unwrap_or_else(|e| e.into_inner());
    if cache.len() < 512 {
        cache.insert(key, answer);
    }
    answer
}

/// Dephasings that magnetisation can collect, each with the time it stands across the field to do
/// so: every gap, sums of neighbouring gaps over up to two cycles (a free decay), small combinations
/// with either sign (an echo, or a stimulated echo that rests along z in between), and whole cycles
/// over and over (what survives many cycles).
fn check_paths(
    g: &[(Vec3, f64)],
    t2: f64,
    spins: usize,
    lattice: Lattice,
    rule: Quadrature,
) -> bool {
    let n = places(spins, lattice);
    let step = steps(n, lattice);
    // `k` holds whole numbers, so the remainder of each is exact, and the products stay far below
    // 2^64 for a lattice under a few million places.
    let rem = |k: f64| k.rem_euclid(n as f64) as u64;
    let missed = |m: Vec3, time: f64| {
        let base = m.map(f64::floor);
        let mut kept = 0.0;
        for corner in 0..8 {
            let k: [f64; 3] = std::array::from_fn(|a| base[a] + f64::from((corner >> a) & 1));
            if k.iter().all(|&v| v == 0.0) {
                continue;
            }
            let dot: u64 = (0..3).map(|a| rem(k[a]) * step[a] as u64 % n as u64).sum();
            let residue = (dot % n as u64) as usize;
            // The Jacobian adds one harmonic on either side of zero. Each
            // can rephase a spatial spoiler even when the uniform rule cannot.
            let s3 = step[3] % n;
            let fraction = if residue == 0 {
                1.0
            } else if rule != Quadrature::Uniform && (residue == s3 || residue == (n - s3) % n) {
                STRENGTH / 2.0
            } else {
                continue;
            };
            kept += fraction * (0..3).map(|a| sinc(m[a] - k[a]).abs()).product::<f64>();
        }
        kept > BLIND && kept * (-time / t2).exp() > BLIND
    };
    const { assert!(BLIND >= 0.003) }; // 8 exp(-8) < 0.003
    let n = g.len();
    let add = |a: Vec3, b: Vec3, c: f64| [a[0] + c * b[0], a[1] + c * b[1], a[2] + c * b[2]];
    for start in 0..n {
        let (mut sum, mut time) = ([0.0; 3], 0.0);
        for k in 0..2 * n {
            let (m, t) = g[(start + k) % n];
            (sum, time) = (add(sum, m, 1.0), time + t);
            // At most eight corners, each contributing at most one. After
            // eight T2 even their sum is below BLIND. Later gaps only add time.
            if time > 8.0 * t2 {
                break;
            }
            if missed(sum, time) {
                return true;
            }
        }
    }
    let cycle = g.iter().fold(([0.0; 3], 0.0), |s, &(m, t)| (add(s.0, m, 1.0), s.1 + t));
    for j in 2..=CYCLES_SEEN {
        if missed(add([0.0; 3], cycle.0, j as f64), j as f64 * cycle.1) {
            return true;
        }
    }
    let most: i32 = if n <= 5 {
        2
    } else if n <= 8 {
        1
    } else {
        0
    };
    if most > 0 {
        let base = 2 * most as usize + 1;
        for code in 0..base.pow(n as u32) {
            let (mut c, mut sum, mut time) = (code, [0.0; 3], 0.0);
            for &(m, t) in g {
                let k = (c % base) as f64 - f64::from(most);
                (sum, time) = (add(sum, m, k), time + k.abs() * t);
                c /= base;
            }
            if missed(sum, time) {
                return true;
            }
        }
    }
    false
}

/// Number of places in a lattice that is asked for `spins` of them.
pub(super) fn places(spins: usize, lattice: Lattice) -> usize {
    match (lattice, spins) {
        (Lattice::First | Lattice::Cross, n) => n,
        // Also cover the outer grids for motion with 32 translated slice positions.
        // Both the spatial and frequency strides must be coprime to this size.
        (Lattice::Second, n) if n <= 2 => n,
        (Lattice::Second, 4) => 3,
        (Lattice::Second, 8) => 7,
        (Lattice::Second, 16) => 13,
        (Lattice::Second, 32) => 31,
        (Lattice::Second, 64) => 61,
        (Lattice::Second, 128) => 127,
        (Lattice::Second, 256) => 251,
        (Lattice::Second, 512) => 509,
        (Lattice::Second, 1024) => 1021,
        (Lattice::Second, 2048) => 2039,
        (Lattice::Second, 4096) => 4093,
        (Lattice::Second, 8192) => 8191,
        (Lattice::Second, 16384) => 16381,
        (Lattice::Second, 32768) => 32749,
        (Lattice::Second, 65536) => 65521,
        (Lattice::Second, 131072) => 131071,
        (Lattice::Second, 262144) => 262139,
        (Lattice::Second, 524288) => 524287,
        (Lattice::Second, 1048576) => 1048573,
        (Lattice::Second, 2097152) => 2097143,
        (Lattice::Second, 4194304) => 4194301,
        (Lattice::Second, 8388608) => 8388593,
        (Lattice::Second, 16777216) => 16777213,
        (Lattice::Second, n) => {
            // Find the largest integer below `n` coprime to the fallback Second-lattice strides
            // [1, 987, 555, 601] so no axis collapses onto a small subgroup.
            fn gcd(mut a: usize, mut b: usize) -> usize {
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            }
            let mut m = n - 1;
            while m > 1 && (gcd(m, 987) != 1 || gcd(m, 555) != 1 || gcd(m, 601) != 1) {
                m -= 1;
            }
            m
        }
    }
}

/// Where along the frequency axis the places of a lattice sit within their cell. The few spins far
/// out must differ between the lattices, or both miss the same there.
pub(super) fn shift(lattice: Lattice) -> f64 {
    match lattice {
        Lattice::First => 0.5,
        Lattice::Second => 0.25,
        Lattice::Cross => 0.75,
    }
}

/// Place number `i` of `n` along one axis of the lattice, between 0 and 1.
#[inline]
fn place(i: usize, step: usize, n: usize, shift: f64) -> f64 {
    ((i * step % n) as f64 + shift) / n as f64
}

/// `Settings::b0` and the spread in the sign of `bloch`, where a spin above the centre frequency
/// has a negative offset. The gradients keep their sign, which mirrors the voxel; a voxel of one
/// tissue around the isocentre has no left or right.
pub(super) fn offsets(set: &Settings) -> (f64, Spread) {
    let spread = match set.spread {
        Spread::Same(f) => Spread::Same(-f),
        lorentz => lorentz,
    };
    (-set.b0, spread)
}

/// Generate each spin where it is used. Even the largest lattice needs only one
/// group of positions and frequencies per worker.
#[inline]
pub(super) fn position(i: usize, n: usize, step: &[usize; 4], region: &Vec3) -> Vec3 {
    [0, 1, 2].map(|a| (place(i, step[a], n, 0.5) - 0.5) * region[a])
}

/// Spatial change of variables, one axis at a time. Folding is exact only when all
/// dependence on this axis is periodic, including the receiver, every pulse and every gap.
#[derive(Clone, Copy, Debug)]
pub(super) enum Axis {
    Unused,
    Smooth,
    Fold { split: f64, inner: f64, outer: f64 },
}

impl Axis {
    fn new(rf: bool, turns: impl Iterator<Item = f64> + Clone) -> Self {
        const ROUNDING: f64 = 1e-12;
        if rf {
            return Self::Smooth;
        }
        let length =
            turns.clone().map(f64::abs).filter(|&x| x > ROUNDING).fold(f64::INFINITY, f64::min);
        if length == f64::INFINITY {
            return Self::Unused;
        }
        if length < 2.0
            || turns.into_iter().any(|x| (x - (x / length).round() * length).abs() > ROUNDING)
        {
            return Self::Smooth;
        }
        // A uniform interval of k + r turns covers a whole period k times. The
        // extra r turns lie around zero for even k, around half a turn for odd k.
        // Invert that two-level CDF, returning position in units of voxel width.
        let k = length.floor();
        let r = length - k;
        let (width, a, b) = if k % 2.0 == 0.0 { (r, k + 1.0, k) } else { (1.0 - r, k, k + 1.0) };
        Self::Fold { split: 0.5 * width * a / length, inner: a.recip(), outer: b.recip() }
    }

    pub(super) fn for_cycle(p: &Program, cycle: &Cycle) -> [Self; 3] {
        std::array::from_fn(|a| {
            let rf = p
                .pulses
                .iter()
                .any(|q| q.offset.as_ref().is_some_and(|g| g.iter().any(|v| v[a] != 0.0)));
            Self::new(rf, cycle.bases.iter().map(|(_, m)| m[a] * p.region[a]))
        })
    }

    #[inline]
    fn at(self, x: f64) -> (f64, f64) {
        match self {
            Self::Unused => (x, 1.0),
            Self::Smooth => {
                let (s, c) = (2.0 * PI * x).sin_cos();
                (x + s / (2.0 * PI), 1.0 + c)
            }
            Self::Fold { split, inner, outer } => {
                let u = x.abs();
                let r = u.min(split) * inner + (u - split).max(0.0) * outer;
                (r.copysign(x), 1.0)
            }
        }
    }

    pub(super) fn point(
        axes: &[Self; 3],
        i: usize,
        n: usize,
        step: &[usize; 4],
        region: &Vec3,
    ) -> (Vec3, f64) {
        let mut weight = 1.0;
        let pos = std::array::from_fn(|a| {
            let (x, w) = axes[a].at(place(i, step[a], n, 0.5) - 0.5);
            weight *= w;
            x * region[a]
        });
        (pos, weight)
    }
}

#[inline]
pub(super) fn frequency(
    i: usize,
    n: usize,
    step: &[usize; 4],
    lattice: Lattice,
    spread: Spread,
    rule: Quadrature,
) -> f64 {
    match spread {
        Spread::Same(f) => f,
        Spread::Lorentz(rate) => rule.lorentz(place(i, step[3], n, shift(lattice)), rate),
    }
}

impl Program {
    /// Shifting the two other coordinates may never change an RF map.
    pub fn only_rf_axis(&self) -> Option<usize> {
        let mut occupied = [false; 3];
        for g in self.pulses.iter().filter_map(|q| q.offset.as_ref()).flatten() {
            for a in 0..3 {
                occupied[a] |= g[a] != 0.0;
            }
        }
        if occupied.iter().filter(|&&b| b).count() == 1 {
            occupied.iter().position(|&b| b)
        } else {
            None
        }
    }

    pub fn nonselective(&self) -> bool {
        self.pulses.iter().all(|q| q.offset.is_none())
    }

    pub fn spatial_moment(&self) -> bool {
        self.ops.iter().any(|op| matches!(op, Op::Free { moment, .. } if *moment != [0.0; 3]))
    }

    /// Two net moments in different pulse intervals can refocus each other.
    /// Count in cycles per voxel, including the gap across the cycle boundary.
    pub fn multiple_moments(&self) -> bool {
        gaps(self)
            .into_iter()
            .filter(|(moment, _)| moment.iter().any(|v| v.abs() > 1e-10))
            .nth(1)
            .is_some()
    }

    /// A selective pulse can leave a spatial profile with high harmonics. The free moments
    /// alone cannot tell whether a spoiler on another axis aliases with one of those harmonics.
    pub fn cross_check(&self) -> bool {
        self.pulses.iter().any(|q| {
            q.offset.is_some()
                && match q.single_axis {
                    None => true,
                    Some(axis) => self.ops.iter().any(|op| match op {
                        Op::Free { moment, .. } => (0..3).any(|a| a != axis && moment[a] != 0.0),
                        Op::Pulse { index, .. } => {
                            self.pulses[*index].single_axis.is_some_and(|a| a != axis)
                        }
                        Op::Read => false,
                    }),
                }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translated_positions_integrate_nonresonant_whole_turns() {
        let rule = Quadrature::Translated;
        let region = [1.71, 0.73, 2.44];
        let r = [0.83, -0.32, 0.18];
        for k in [[1., 0., 0.], [0., 2., 0.], [0., 0., -7.], [3., 1., -2.]] {
            let mut sum = [0.0; 2];
            for j in 0..rule.shifts() {
                let x = rule.shifted(r, &region, j);
                let mut angle = 0.0;
                for a in 0..3 {
                    let u = x[a] / region[a];
                    assert!((-0.5..0.5).contains(&u));
                    angle += u * k[a];
                }
                let (s, c) = (2.0 * PI * angle).sin_cos();
                sum[0] += s;
                sum[1] += c;
            }
            assert!(sum[0].hypot(sum[1]) < 1e-12);
        }
    }

    #[test]
    fn shifted_positions_leave_the_rf_axis_alone_and_cover_the_voxel() {
        let region = [1.7, 0.81, 3.42];
        let r = [0.83, -0.07, 0.18];
        for axis in 0..3 {
            let rule = Quadrature::Shifted(axis);
            let mut harmonic = [0.0; 3];
            let mut seen = [[false; 13]; 3];
            for j in 0..rule.shifts() {
                let x = rule.shifted(r, &region, j);
                assert_eq!(x[axis], r[axis]);
                for a in 0..3 {
                    let u = x[a] / region[a] + 0.5;
                    assert!((0.0..1.0).contains(&u));
                    seen[a][(u * 13.0) as usize] = true;
                    harmonic[a] += (2.0 * PI * u).cos();
                }
            }
            for a in (0..3).filter(|&a| a != axis) {
                assert!(seen[a].iter().all(|&b| b) && harmonic[a].abs() < 1e-12);
            }
        }
        assert_eq!(Quadrature::Tails.shifted(r, &region, 0), r);
    }

    #[test]
    fn folded_axis_preserves_the_whole_voxel_including_partial_turns() {
        for length in [2.0, 2.45, 3.0, 3.22, 21.529, 54.0, 68.331, 110.21] {
            let axis = Axis::new(false, [0.0, -length, length * 3.0].into_iter());
            assert!(matches!(axis, Axis::Fold { .. }));
            for order in [-5., -2., -1., 0., 1., 3., 7.] {
                let turns = length * order;
                let (mut re, mut im) = (0.0, 0.0);
                let n = 65536;
                for i in 0..n {
                    let (r, w) = axis.at((i as f64 + 0.5) / n as f64 - 0.5);
                    assert!(r.abs() <= 0.5 / length && w == 1.0);
                    let (s, c) = (2.0 * PI * turns * r).sin_cos();
                    re += c / n as f64;
                    im += s / n as f64;
                }
                assert!((re - sinc(turns)).hypot(im) < 1e-9, "{length} {order} {re}");
            }
        }
    }

    #[test]
    fn nonperiodic_axes_are_smoothed_instead_of_folded() {
        for (rf, moments) in [(true, [11.0, 22.0]), (false, [11.0, 21.8]), (false, [1.1, 2.2])] {
            let axis = Axis::new(rf, moments.into_iter());
            assert!(matches!(axis, Axis::Smooth));
            let n = 4096;
            let (mut mass, mut mean) = (0.0, 0.0);
            for i in 0..n {
                let (x, w) = axis.at((i as f64 + 0.5) / n as f64 - 0.5);
                assert!(x.abs() <= 0.5 && (0.0..=2.0).contains(&w));
                mass += w / n as f64;
                mean += w * (2.0 * PI * x * moments[1]).cos() / n as f64;
            }
            assert!((mass - 1.0).abs() < 1e-12 && (mean - sinc(moments[1])).abs() < 1e-12);
        }
    }

    #[test]
    fn folded_rule_preserves_mass_with_frequency_and_three_smooth_coordinates() {
        for lattice in [Lattice::First, Lattice::Second, Lattice::Cross] {
            let n = places(65536, lattice);
            let step = steps(n, lattice);
            let weight = |i| {
                let (_, w) = Axis::point(&[Axis::Smooth; 3], i, n, &step, &[1.0; 3]);
                w / Quadrature::Folded.divisor(i, n, step[3], lattice)
            };
            assert!(((0..n).map(weight).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn weighted_lorentz_preserves_mass_and_free_decay() {
        let rule = Quadrature::Tails;
        for lattice in [Lattice::First, Lattice::Second, Lattice::Cross] {
            let n = places(65536, lattice);
            let step = steps(n, lattice);
            let mut mass = 0.0;
            let (mut re, mut im) = (0.0, 0.0);
            let rate = 25.0;
            let time = 0.02;
            for i in 0..n {
                let w = 1.0 / rule.divisor(i, n, step[3], lattice);
                let f = frequency(i, n, &step, lattice, Spread::Lorentz(rate), rule);
                let (sin, cos) = (2.0 * PI * f * time).sin_cos();
                mass += w;
                re += w * cos;
                im += w * sin;
            }
            assert!((mass - 1.0).abs() < 1e-12);
            assert!((re - (-rate * time).exp()).hypot(im) < 1e-5);
        }
    }

    #[test]
    fn weighted_lattice_checks_both_frequency_sidebands() {
        let spins = 65536;
        for lattice in [Lattice::First, Lattice::Second] {
            let f = steps(places(spins, lattice), lattice)[3] as f64;
            for x in [f, -f] {
                let gaps = [([x, 0., 0.], 0.001)];
                assert!(!check_paths(&gaps, 0.1, spins, lattice, Quadrature::Uniform));
                assert!(check_paths(&gaps, 0.1, spins, lattice, Quadrature::Tails));
            }
        }
    }
}
