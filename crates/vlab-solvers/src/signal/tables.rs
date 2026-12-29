//! Interpolation and storage of pulse maps for a single lattice.

use super::*;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Adaptive Chebyshev-Lobatto interpolation, with 5, 9 or 17 nodes per panel, over `u_k = (k + shift) / n` for `k in 0..n`.
///
/// The carrier `half_turns(u) = mean_offset(u) * duration / 2` is factored out before
/// interpolating (`M_smooth = R_z(+alpha) * M * R_z(+alpha)`) and restored afterwards. Outside a
/// slice or in the far tails of a Lorentzian spread, `M_smooth` is nearly constant instead of
/// oscillating rapidly, so few panels are needed.
///
/// `turns(u)` is the offset at `u` times the duration of the pulse: how many turns the spin there
/// makes during the pulse. Five nodes that agree say nothing about what lies between them. A
/// pulse of duration T can not act on a band narrower than 1 / T, which is one turn, and a band
/// with edges that fall below the tolerance is several turns wide. So a panel that spans more
/// than `MAX_TURNS` is split whatever its nodes say; its widest gap between nodes is then 1.4
/// turns. A panel with more nodes may span more turns, but its widest gap is smaller: 1.2 turns
/// for 9 nodes over `RAISE_TURNS`. Without that, a thin slice of a weak pulse between two nodes went unseen. A strong
/// pulse gives itself away, because it shifts the phase of spins far outside its band.
///
/// `weight(u)` is how much a spin at `u` counts in the signal, 1 on average. Where the spins count
/// for less, the maps may be off by as much more, up to an error of `TOL` in the signal.
const TOL: f64 = 1e-6;
const MIN_PANEL_SPINS: usize = 8;
const MAX_TURNS: f64 = 4.0;

/// Pulses from this many steps on may have panels of 9 and 17 nodes. For a cheap pulse the longer
/// polynomials cost more than the nodes that they save.
const HIGH_COST: usize = 200;
/// A panel of more turns is cut in two before it gets more than five nodes.
const RAISE_TURNS: f64 = 6.0;

/// Node `i` of the `degree + 1` Chebyshev-Lobatto nodes between `a` and `b`.
fn node(a: f64, b: f64, i: usize, degree: usize) -> f64 {
    let x = (PI * i as f64 / degree as f64).cos();
    0.5 * (a + b) - 0.5 * (b - a) * x
}

fn build_chebyshev_weights(n: usize) -> Vec<f64> {
    let edge = |i: usize| if i == 0 || i == n { 0.5 } else { 1.0 };
    let mut w = Vec::with_capacity((n + 1) * (n + 1));
    for k in 0..=n {
        for i in 0..=n {
            // The nodes run from -1 to 1, so the cosine is that of the angle from the far end.
            let angle = PI * ((k * (n - i)) % (2 * n)) as f64 / n as f64;
            w.push(2.0 / n as f64 * edge(i) * edge(k) * angle.cos());
        }
    }
    w
}

fn chebyshev_weights(n: usize) -> Option<&'static [f64]> {
    static W4: OnceLock<Vec<f64>> = OnceLock::new();
    static W8: OnceLock<Vec<f64>> = OnceLock::new();
    static W16: OnceLock<Vec<f64>> = OnceLock::new();
    match n {
        4 => Some(W4.get_or_init(|| build_chebyshev_weights(4))),
        8 => Some(W8.get_or_init(|| build_chebyshev_weights(8))),
        16 => Some(W16.get_or_init(|| build_chebyshev_weights(16))),
        _ => None,
    }
}

/// Coefficients of the Chebyshev polynomials through the values at those nodes.
fn chebyshev_maps<M: Model>(vals: &[M::Map<f64>]) -> Vec<M::Map<f64>> {
    let n = vals.len() - 1;
    let stride = n + 1;
    if let Some(weights) = chebyshev_weights(n) {
        return (0..=n)
            .map(|k| {
                let mut c = M::zero_map();
                let row = &weights[k * stride..(k + 1) * stride];
                for (v, &w) in vals.iter().zip(row) {
                    for (c, v) in M::as_mut_slice(&mut c).iter_mut().zip(M::as_slice(v)) {
                        *c = v.mul_add(w, *c);
                    }
                }
                c
            })
            .collect();
    }
    let edge = |i: usize| if i == 0 || i == n { 0.5 } else { 1.0 };
    (0..=n)
        .map(|k| {
            let mut c = M::zero_map();
            for (i, v) in vals.iter().enumerate() {
                let angle = PI * ((k * (n - i)) % (2 * n)) as f64 / n as f64;
                let w = 2.0 / n as f64 * edge(i) * edge(k) * angle.cos();
                for (c, v) in M::as_mut_slice(&mut c).iter_mut().zip(M::as_slice(v)) {
                    *c = v.mul_add(w, *c);
                }
            }
            c
        })
        .collect()
}

pub(super) struct Grid {
    pub n: usize,
    pub shift: f64,
    pub edge_bytes: usize,
}

/// Exact spins near either end are scattered in the spatial lattice. Group them
/// by frequency here so that a single one in a chunk doesn't cost a whole vector.
/// The middle (possibly with gaps of its own) still uses the normal panel lookup.
fn edges<M: Model>(
    grid: &Grid,
    middle: std::ops::Range<usize>,
    map: impl Fn(Lanes) -> M::Map<Lanes> + Sync,
) -> Vec<M::Map<f64>> {
    let count = grid.n - middle.len();
    let bytes = size_of::<M::Map<f64>>() + size_of::<f64>();
    if count == 0 || count > grid.edge_bytes / bytes {
        return Vec::new();
    }
    let mut places = Vec::with_capacity(count);
    for k in (0..middle.start).chain(middle.end..grid.n) {
        places.push((k as f64 + grid.shift) / grid.n as f64);
    }
    at_nodes::<M>(&places, map)
}

pub(super) fn eval_1d<'a, M: Model>(
    grid: Grid,
    pulse_cost: usize,
    half_turns: impl Fn(f64) -> f64 + Clone + Send + Sync + 'a,
    turns: impl Fn(f64) -> f64 + Sync,
    weight: impl Fn(f64) -> f64,
    eval_at: impl Fn(Lanes) -> M::Map<Lanes> + Send + Sync + 'a,
) -> Table<'a, M> {
    let Grid { n, shift, .. } = grid;
    let u_of = move |k: usize| (k as f64 + shift) / n as f64;
    if n < 256 || pulse_cost < 8 {
        return Table {
            fit: Box::new(|_| None),
            exact: Box::new(move |k| eval_at(Lanes(k.map(u_of)))),
        };
    }
    let demod = |u: Lanes| {
        let mut m = eval_at(u);
        let sc = Lanes(u.0.map(&half_turns)).sin_cos_turns();
        M::turn_rows(&mut m, sc);
        M::turn_cols(&mut m, sc);
        m
    };

    let u_min = u_of(0);
    let u_max = u_of(n - 1);
    let init_panels = 16_usize.min(n / 16).max(4);

    // Initial panels partition `[u_min, u_max]` uniformly; boundaries are shared between neighbours.
    let total_nodes = 4 * init_panels + 1;
    let places: Vec<f64> = (0..total_nodes)
        .map(|idx| {
            let p = idx / 4;
            let local = idx % 4;
            let a = u_min + (u_max - u_min) * (p as f64 / init_panels as f64);
            let b = u_min + (u_max - u_min) * ((p + 1) as f64 / init_panels as f64);
            let u = match local {
                0 => a,
                1 => a + 0.5 * (1.0 - FRAC_1_SQRT_2) * (b - a),
                2 => 0.5 * (a + b),
                3 => a + 0.5 * (1.0 + FRAC_1_SQRT_2) * (b - a),
                _ => unreachable!(),
            };
            u.clamp(u_min, u_max)
        })
        .collect();
    let init_vals = at_nodes::<M>(&places, demod);

    /// The spins `k_lo..k_hi` between `a` and `b`, with the maps at 5, 9 or 17 nodes.
    struct Panel<Map> {
        a: f64,
        b: f64,
        k_lo: usize,
        k_hi: usize,
        vals: Vec<Map>,
    }

    let mut panels: Vec<Panel<M::Map<f64>>> = Vec::with_capacity(init_panels);
    let mut k_cursor = 0;
    for p in 0..init_panels {
        let a = u_min + (u_max - u_min) * (p as f64 / init_panels as f64);
        let b = u_min + (u_max - u_min) * ((p + 1) as f64 / init_panels as f64);
        let k_hi = if p + 1 == init_panels {
            n
        } else {
            let mut k = k_cursor;
            while k < n && u_of(k) < b {
                k += 1;
            }
            k
        };
        let vals = init_vals[4 * p..4 * p + 5].to_vec();
        panels.push(Panel { a, b, k_lo: k_cursor, k_hi, vals });
        k_cursor = k_hi;
    }

    let mut fits: Vec<Fit<M::Map<f64>>> = Vec::new();
    let most = if pulse_cost >= HIGH_COST { 16 } else { 4 };

    while !panels.is_empty() {
        // Panels that get more nodes, and panels that are cut in two.
        let mut open: Vec<(Panel<M::Map<f64>>, bool)> = Vec::new();
        let mut places: Vec<f64> = Vec::new();
        for panel in panels {
            if panel.k_lo >= panel.k_hi {
                continue;
            }
            let degree = panel.vals.len() - 1;
            let spins = panel.k_hi - panel.k_lo;
            let span = (turns(panel.b) - turns(panel.a)).abs();
            // An error counts as much as the spins that it reaches. The middle is included because
            // the heaviest spins lie halfway, inside a panel that holds the whole axis.
            let middle = 0.5 * (panel.a + panel.b);
            let heaviest = [panel.a, middle, panel.b].map(&weight).into_iter().fold(0.0, f64::max);
            let heaviest = heaviest.min(1.0);
            // The spins can lie far closer together at one end than at the other.
            let end = (panel.b - panel.a) / 8.0;
            let densest = (turns(panel.a + end) - turns(panel.a))
                .abs()
                .min((turns(panel.b) - turns(panel.b - end)).abs());
            let c = chebyshev_maps::<M>(&panel.vals);
            let size = |c: &M::Map<f64>, e: usize| M::as_slice(c)[e].abs();
            let err = (0..M::as_slice(&c[0]).len())
                .map(|e| size(&c[degree - 1], e) + size(&c[degree], e))
                .fold(0.0_f64, f64::max);
            let (a, b) = (panel.a, panel.b);
            if err * heaviest <= TOL && span <= MAX_TURNS * (degree / 4) as f64 {
                fits.push(Fit {
                    a,
                    inv_span: 2.0 / (b - a),
                    k_lo: panel.k_lo,
                    k_hi: panel.k_hi,
                    c,
                });
            } else if degree < most && span <= RAISE_TURNS && spins > 2 * degree {
                // The nodes of a finer set that are not in this one.
                places.extend((0..degree).map(|i| node(a, b, 2 * i + 1, 2 * degree)));
                open.push((panel, true));
            } else if spins <= MIN_PANEL_SPINS
                || spins as f64 / 8.0 * MAX_TURNS <= MIN_PANEL_SPINS as f64 * densest
            {
                // Too few spins to gain from more nodes, or so many turns that splitting down to
                // `MAX_TURNS` would end with that few: these are worked out exactly.
            } else {
                // The ends and the middle of this panel serve its two halves.
                let mid = 0.5 * (a + b);
                places.extend(
                    [(a, mid), (mid, b)]
                        .iter()
                        .flat_map(|&(a, b)| [1, 2, 3].map(|i| node(a, b, i, 4))),
                );
                open.push((panel, false));
            }
        }
        let new = at_nodes::<M>(&places, demod);
        let mut new = &new[..];
        panels = Vec::with_capacity(open.len() * 2);
        for (p, raise) in open {
            let Panel { a, b, k_lo, k_hi, ref vals } = p;
            let degree = vals.len() - 1;
            if raise {
                let (own, rest) = new.split_at(degree);
                new = rest;
                let finer = |i: usize| if i.is_multiple_of(2) { vals[i / 2] } else { own[i / 2] };
                let vals = (0..=2 * degree).map(finer).collect();
                panels.push(Panel { vals, ..p });
                continue;
            }
            let (own, rest) = new.split_at(6);
            new = rest;
            let mid = 0.5 * (a + b);
            let mut k_mid = ((mid * n as f64 - 0.5).ceil().max(0.0) as usize).clamp(k_lo, k_hi);
            while k_mid > k_lo && u_of(k_mid - 1) >= mid {
                k_mid -= 1;
            }
            while k_mid < k_hi && u_of(k_mid) < mid {
                k_mid += 1;
            }
            let (first, middle, last) = (vals[0], vals[degree / 2], vals[degree]);
            let left = vec![first, own[0], own[1], own[2], middle];
            let right = vec![middle, own[3], own[4], own[5], last];
            panels.push(Panel { a, b: mid, k_lo, k_hi: k_mid, vals: left });
            panels.push(Panel { a: mid, b, k_lo: k_mid, k_hi, vals: right });
        }
    }

    fits.sort_by_key(|f| f.k_lo);
    let (left, right) = match (fits.first(), fits.last()) {
        (Some(a), Some(b)) if pulse_cost >= HIGH_COST => (a.k_lo, b.k_hi),
        _ => (0, n),
    };
    let exact_edges = edges::<M>(&grid, left..right, &eval_at);
    let fit = {
        let half_turns = half_turns.clone();
        move |k: usize| {
            if !exact_edges.is_empty() {
                if k < left {
                    return Some(exact_edges[k]);
                }
                if k >= right {
                    return Some(exact_edges[k - right + left]);
                }
            }
            let i = fits.partition_point(|f| f.k_hi <= k);
            let fit = fits.get(i).filter(|f| f.k_lo <= k)?;
            let u = u_of(k);
            let x = (u - fit.a) * fit.inv_span - 1.0;
            let mut m = polynomial_map::<M>(&fit.c, x);
            with_carrier::<M>(&mut m, half_turns(u));
            Some(m)
        }
    };
    Table { fit: Box::new(fit), exact: Box::new(move |k| eval_at(Lanes(k.map(u_of)))) }
}

#[inline]
fn polynomial_map<M: Model>(coeff: &[M::Map<f64>], x: f64) -> M::Map<f64> {
    let mut m = coeff[0];
    let (mut before, mut t) = (1.0, x);
    for c in &coeff[1..] {
        for (d, c) in M::as_mut_slice(&mut m).iter_mut().zip(M::as_slice(c)) {
            *d = c.mul_add(t, *d);
        }
        (before, t) = (t, 2.0 * x * t - before);
    }
    m
}

/// For a constant slice gradient the RF map depends on just one continuous
/// coordinate, f = B0 + Lorentz offset + g * position. Fit this coordinate,
/// not either of the two lattice indices: shifting one of them changes f.
fn slice_table<'a, M: Model>(
    bytes: usize,
    duration: f64,
    centre: f64,
    radius: f64,
    map: impl Fn(Lanes) -> M::Map<Lanes> + Send + Sync + 'a,
) -> Option<Table<'a, M, f64>> {
    // At most a half turn over the pulse. This also resolves the phase
    // of the carrier, so neither the map nor the probes are demodulated.
    const DEGREE: usize = 12;
    const CHECKS: [f64; 3] = [-0.77, -0.155, 0.43];
    const N: usize = DEGREE + 1 + CHECKS.len();
    let width = 0.5 / duration;
    let size = size_of::<M::Map<f64>>();
    let scratch = N * (size + size_of::<f64>()) + (LANES + 2) * size;
    let per = size_of::<Option<Vec<M::Map<f64>>>>() + (DEGREE + 1) * size;
    let room = bytes.saturating_sub(scratch) / per / 2;
    let half = room.min(128).min(((radius / width).ceil() as usize).saturating_add(1));
    if half == 0 {
        return None;
    }
    let start = centre - half as f64 * width;
    let mut fits = Vec::with_capacity(2 * half);
    for j in 0..2 * half {
        let a = start + j as f64 * width;
        let points: [f64; N] = std::array::from_fn(|i| {
            if i <= DEGREE {
                node(a, a + width, i, DEGREE)
            } else {
                a + 0.5 * (1.0 + CHECKS[i - DEGREE - 1]) * width
            }
        });
        let values = at_nodes_serial::<M>(&points, &map);
        let c = chebyshev_maps::<M>(&values[..=DEGREE]);
        let valid = CHECKS.iter().zip(&values[DEGREE + 1..]).all(|(&x, reference)| {
            let got = polynomial_map::<M>(&c, x);
            M::as_slice(&got)
                .iter()
                .zip(M::as_slice(reference))
                .all(|(v, r)| (v - r).abs() <= 1e-10)
        });
        fits.push(valid.then_some(c));
    }
    let fit = move |f: f64| {
        let u = (f - start) / width;
        if !(0.0..fits.len() as f64).contains(&u) {
            return None;
        }
        let c = fits[u as usize].as_ref()?;
        Some(polynomial_map::<M>(c, 2.0 * u.fract() - 1.0))
    };
    Some(Table { fit: Box::new(fit), exact: Box::new(move |f| map(Lanes(f))) })
}

/// Relative rounding of the samples of a flat gradient. `sample_gradients` rounds both edges of a
/// sample to within half an ulp of times up to `delay + duration` and divides by the sample time, so
/// two samples differ by at most two ulps of that ratio, and a few more from the products.
fn gradient_rounding(delay: f64, duration: f64, samples: usize) -> f64 {
    f64::EPSILON * (2.0 * (delay + duration) / duration * samples as f64 + 8.0)
}

/// Only collapse a time series when it differs from its start by no more than the rounding of its
/// samples, or when the drift over the whole pulse at full voxel width is roundoff in the phase.
fn constant_gradient(g: &[Vec3], axis: usize, size: f64, duration: f64, delay: f64) -> Option<f64> {
    let first = g.first()?[axis];
    let limit =
        (gradient_rounding(delay, duration, g.len()) * first.abs()).max(1e-12 / (size * duration));
    g.iter().all(|v| (v[axis] - first).abs() <= limit).then_some(first)
}

/// Maps at any number of places, `LANES` at a time, shared among the threads.
fn at_nodes<M: Model>(
    places: &[f64],
    map: impl Fn(Lanes) -> M::Map<Lanes> + Sync,
) -> Vec<M::Map<f64>> {
    let mut out = vec![M::zero_map(); places.len()];
    (out.par_chunks_mut(LANES).zip(places.par_chunks(LANES)))
        .for_each(|(out, u)| fill_nodes::<M>(out, u, &map));
    out
}

/// `at_nodes` on this thread alone, for a caller that holds a lock: a thread that waits for others
/// takes up other work meanwhile, and that work may ask for the same lock.
fn at_nodes_serial<M: Model>(
    places: &[f64],
    map: impl Fn(Lanes) -> M::Map<Lanes>,
) -> Vec<M::Map<f64>> {
    let mut out = vec![M::zero_map(); places.len()];
    for (out, u) in out.chunks_mut(LANES).zip(places.chunks(LANES)) {
        fill_nodes::<M>(out, u, &map);
    }
    out
}

fn fill_nodes<M: Model>(out: &mut [M::Map<f64>], u: &[f64], map: impl Fn(Lanes) -> M::Map<Lanes>) {
    let side = map(Lanes(std::array::from_fn(|l| u[l.min(u.len() - 1)])));
    for (l, m) in out.iter_mut().enumerate() {
        *m = M::lane_map(&side, l);
    }
}

/// The Chebyshev polynomials of degree 1 to 4 at `x`.
#[inline(always)]
fn powers(x: f64) -> [f64; 4] {
    let x2 = x * x;
    let t2 = 2.0 * x2 - 1.0;
    [x, t2, x * (4.0 * x2 - 3.0), 2.0 * t2 * t2 - 1.0]
}

#[inline(always)]
fn polynomial(c: &[f64; 5], t: &[f64; 4]) -> f64 {
    let mut sum = c[0];
    for i in 0..4 {
        sum = c[i + 1].mul_add(t[i], sum);
    }
    sum
}

/// Puts the carrier back that `demod` took off.
#[inline(always)]
fn with_carrier<M: Model>(m: &mut M::Map<f64>, half_turns: f64) {
    let (s, c) = half_turns.sin_cos_turns();
    M::turn_rows(m, (-s, c));
    M::turn_cols(m, (-s, c));
}

/// A panel of `eval_1d` that its Chebyshev polynomial describes well enough: the places
/// `k_lo..k_hi`, from `a` on, with `inv_span` two over its width.
struct Fit<Map> {
    a: f64,
    inv_span: f64,
    k_lo: usize,
    k_hi: usize,
    /// Of the Chebyshev polynomials of degree 0 and up.
    c: Vec<Map>,
}

type FitFn<'a, M, K> = Box<dyn Fn(K) -> Option<<M as Model>::Map<f64>> + Send + Sync + 'a>;
type ExactFn<'a, M, K> = Box<dyn Fn([K; LANES]) -> <M as Model>::Map<Lanes> + Send + Sync + 'a>;

/// The maps of one pulse at the places `k = 0..n` along one axis. Each is worked out when a spin
/// asks for it, except for a bounded set of exact maps at the edges of a frequency table.
/// Keeping every map of a million spins would take hundreds of megabytes.
pub struct Table<'a, M: Model, K = usize> {
    /// From a polynomial or a stored exact map. Otherwise evaluate in the current chunk.
    fit: FitFn<'a, M, K>,
    exact: ExactFn<'a, M, K>,
}

impl<M: Model, K: Copy> Table<'_, M, K> {
    /// The maps at the places `k`, place `i` in lane `i % LANES` of `out[i / LANES]`.
    ///
    /// An exact map takes thousands of steps, and `LANES` of them hardly longer than one. The
    /// places that need one lie scattered among the spins, so they are gathered over all of `k`.
    pub(super) fn fill(&self, k: &[K], out: &mut [M::Map<Lanes>]) {
        let mut open = [0; LANES];
        let mut count = 0;
        let close = |open: &[usize], out: &mut [M::Map<Lanes>]| {
            let maps = (self.exact)(std::array::from_fn(|l| k[open[l.min(open.len() - 1)]]));
            for (l, &i) in open.iter().enumerate() {
                M::set_lane_map(&mut out[i / LANES], i % LANES, &M::lane_map(&maps, l));
            }
        };
        for (i, &place) in k.iter().enumerate() {
            if let Some(m) = (self.fit)(place) {
                M::set_lane_map(&mut out[i / LANES], i % LANES, &m);
                continue;
            }
            open[count] = i;
            count += 1;
            if count == LANES {
                close(&open, out);
                count = 0;
            }
        }
        if count > 0 {
            close(&open[..count], out);
        }
    }

    #[cfg(test)]
    pub(super) fn at(&self, k: K) -> M::Map<f64> {
        let mut out = [M::spread_map(&M::IDENTITY)];
        self.fill(&[k], &mut out);
        M::lane_map(&out[0], 0)
    }
}

/// The coefficients of the Chebyshev polynomial through the five nodes of a panel, per entry of the
/// map, and the error estimate of `eval_1d`: the size of the two highest ones.
fn chebyshev(vals: &[&[f64]; 5]) -> (Vec<[f64; 5]>, f64) {
    let mut err = 0.0_f64;
    let coef = (0..vals[0].len())
        .map(|e| {
            let (v0, v1, v2, v3, v4) = (vals[0][e], vals[1][e], vals[2][e], vals[3][e], vals[4][e]);
            let s04 = 0.5 * (v0 + v4);
            let d04 = 0.5 * (v4 - v0);
            let s13 = v1 + v3;
            let d13 = v3 - v1;
            let c = [
                0.25 * (s04 + s13 + v2),
                0.5 * (d04 + FRAC_1_SQRT_2 * d13),
                0.5 * (s04 - v2),
                0.5 * (d04 - FRAC_1_SQRT_2 * d13),
                0.25 * (s04 - s13 + v2),
            ];
            err = err.max(c[3].abs() + c[4].abs());
            c
        })
        .collect();
    (coef, err)
}

/// One panel of a kept table: from `a` to `b`, with Chebyshev coefficients per entry, or `None`
/// where the map must be worked out exactly at every spin.
struct Leaf {
    a: f64,
    b: f64,
    coef: Option<Vec<[f64; 5]>>,
}

/// Which kept table: lattice, pulse, B1, and the number of places along the axis it is made for.
type KeptKey = (u8, usize, u64, usize, i64);

/// Pulse maps under a gradient that stays constant along one axis during the pulse, kept for all
/// runs of one lattice with the same B1 and number of places.
///
/// There an offset of the frequency is a shift of the place: `off0 + G pos = G (pos + off0 / G)`.
/// So the map depends only on `x = pos + off0 / G`, and the runs at the frequencies of `measure`
/// all read the same function at shifted places. It is laid down once, on cells of a sixteenth
/// of the voxel, with the same panels, tolerance and turns as `eval_1d`. The two lattices each
/// keep their own, on cells shifted by half a cell, so that they stay a second opinion.
pub struct Kept {
    cells: Mutex<CellCache>,
}

type Cell = Arc<OnceLock<Vec<Leaf>>>;

#[derive(Default)]
struct CellCache {
    entries: HashMap<KeptKey, Cell>,
    bytes: usize,
}

impl Kept {
    pub(super) fn new() -> Self {
        Kept { cells: Mutex::default() }
    }
}

/// One-dimensional constant-gradient pulse axis specification for `kept_table`.
#[derive(Clone, Copy)]
pub(super) struct KeptAxis {
    pub pulse: usize,
    pub g: f64,
    pub off0: f64,
    pub carrier: f64,
    pub size: f64,
    pub n: usize,
}

/// The table of `eval_1d` for a pulse under a constant gradient `g` along an axis of `size`, from
/// the cells of `kept`.
pub(super) fn kept_table<'a, M: Model>(
    steps: &'a PulseSteps,
    kept: &Kept,
    set: &Settings,
    rf: &'a Rf,
    axis: KeptAxis,
) -> Table<'a, M> {
    let KeptAxis { pulse, g, off0, carrier, size, n } = axis;
    let dur = rf.duration();
    let width = size / 16.0;
    let origin = width
        * match set.lattice {
            Lattice::First => 0.0,
            Lattice::Second => 0.5,
            Lattice::Cross => 0.25,
        };
    // Places per unit of x, for the rule that a panel with few spins is worked out exactly. Some
    // twenty runs read the same table, so few spins are served as if there were 1024 of them.
    // Then the runs with 1024 use the same cells, if the few do not settle it.
    let served = n.max(places(1024, set.lattice));
    let density = served as f64 / size;
    let b1 = set.b1;
    let exact =
        move |x: Lanes| pulse_map::<M, _>(steps, rf, b1, carrier, |_| Lanes(x.0.map(|x| g * x)));
    let half = move |x: f64| 0.5 * g * x * dur;
    let demod = |x: Lanes| {
        let mut m = exact(x);
        let sc = Lanes(x.0.map(half)).sin_cos_turns();
        M::turn_rows(&mut m, sc);
        M::turn_cols(&mut m, sc);
        m
    };
    let lattice = set.lattice as u8;
    let key = |cell: i64| (lattice, pulse, set.b1.to_bits(), served, cell);
    let x_of = move |k: usize| ((k as f64 + 0.5) / n as f64 - 0.5) * size + off0 / g;
    let cell_of = move |x: f64| ((x - origin) / width).floor() as i64;
    let (lo, hi) =
        (cell_of(x_of(0)).min(cell_of(x_of(n - 1))), cell_of(x_of(0)).max(cell_of(x_of(n - 1))));

    // Reserve the cells before building them. Concurrent offsets can overlap
    // almost completely. Initialisation is serial within one cell, so no worker
    // holding its OnceLock needs another worker to finish.
    let cells: Vec<Cell> = {
        let mut have = kept.cells.lock().unwrap_or_else(|e| e.into_inner());
        (lo..=hi).map(|c| Arc::clone(have.entries.entry(key(c)).or_default())).collect()
    };
    let build = |c: i64| {
        let a = origin + c as f64 * width;
        let b = a + width;
        let nodes = |a: f64, b: f64| {
            [
                a + 0.5 * (1.0 - FRAC_1_SQRT_2) * (b - a),
                0.5 * (a + b),
                a + 0.5 * (1.0 + FRAC_1_SQRT_2) * (b - a),
            ]
        };
        // All panels of one width together, so that the lanes are well filled.
        let [x, y, z] = nodes(a, b);
        let first = at_nodes_serial::<M>(&[a, x, y, z, b], demod);
        let mut leaves = Vec::new();
        let mut todo = vec![(a, b, [first[0], first[1], first[2], first[3], first[4]])];
        while !todo.is_empty() {
            let mut split = Vec::new();
            for (a, b, vals) in todo {
                let slices: [&[f64]; 5] = std::array::from_fn(|i| M::as_slice(&vals[i]));
                let (coef, err) = chebyshev(&slices);
                let span = g.abs() * (b - a) * dur;
                let spins = (b - a) * density;
                let mid = 0.5 * (a + b);
                if err <= TOL && span <= MAX_TURNS && b > a {
                    leaves.push(Leaf { a, b, coef: Some(coef) });
                } else if spins <= MIN_PANEL_SPINS as f64
                    || spins * MAX_TURNS <= MIN_PANEL_SPINS as f64 * span
                    || !(mid > a && mid < b)
                {
                    leaves.push(Leaf { a, b, coef: None });
                } else {
                    split.push((a, b, vals));
                }
            }
            let places: Vec<f64> = (split.iter())
                .flat_map(|&(a, b, _)| {
                    let mid = 0.5 * (a + b);
                    nodes(a, mid).into_iter().chain(nodes(mid, b))
                })
                .collect();
            let new = at_nodes_serial::<M>(&places, demod);
            todo = (split.into_iter().zip(new.as_chunks::<6>().0))
                .flat_map(|((a, b, v), n)| {
                    let mid = 0.5 * (a + b);
                    [
                        (a, mid, [v[0], n[0], n[1], n[2], v[2]]),
                        (mid, b, [v[2], n[3], n[4], n[5], v[4]]),
                    ]
                })
                .collect();
        }
        leaves.sort_by(|p, q| p.a.total_cmp(&q.a));
        leaves
    };
    if cells.iter().any(|cell| cell.get().is_none()) {
        cells.par_iter().enumerate().for_each(|(i, cell)| {
            cell.get_or_init(|| {
                let c = lo + i as i64;
                let leaves = build(c);
                let bytes = leaves.capacity() * size_of::<Leaf>()
                    + leaves
                        .iter()
                        .filter_map(|leaf| leaf.coef.as_ref())
                        .map(|v| v.capacity() * size_of::<[f64; 5]>())
                        .sum::<usize>();
                let mut have = kept.cells.lock().unwrap_or_else(|e| e.into_inner());
                // Excess cells live only as long as their current readers.
                if have.bytes + bytes <= 8 << 20 {
                    have.bytes += bytes;
                } else {
                    have.entries.remove(&key(c));
                }
                leaves
            });
        });
    }

    let fit = move |k: usize| {
        let x = x_of(k);
        let leaves = cells[(cell_of(x) - lo) as usize].get().expect("built above");
        let i = leaves.partition_point(|leaf| leaf.b <= x).min(leaves.len() - 1);
        let leaf = &leaves[i];
        let coef = leaf.coef.as_ref()?;
        let span = leaf.b - leaf.a;
        if span <= 0.0 || !span.is_finite() {
            return None;
        }
        let t = powers(2.0 * (x - leaf.a) / span - 1.0);
        let mut m = M::zero_map();
        for (d, c) in M::as_mut_slice(&mut m).iter_mut().zip(coef) {
            *d = polynomial(c, &t);
        }
        with_carrier::<M>(&mut m, half(x));
        Some(m)
    };
    Table { fit: Box::new(fit), exact: Box::new(move |k| exact(Lanes(k.map(x_of)))) }
}

/// Precomputed pulse maps for one `(b1, b0, spins, spread, lattice)`.
pub enum PulseTable<'a, M: Model> {
    Shared(M::Map<f64>),
    /// Indexed by `k = (spin * step[axis]) % spins`, where `axis` is 0..=2 (space) or 3 (freq).
    PerAxis {
        axis: usize,
        table: Table<'a, M>,
    },
    /// One pulse at a constant gradient, indexed by total frequency in Hz.
    Slice {
        axis: usize,
        gradient: f64,
        table: Table<'a, M, f64>,
    },
    /// Depends on several axes at once: computed per spin inside the chunk.
    PerSpin,
}

pub(super) fn build_tables<'a, M: Model>(
    prep: &'a Prepared,
    rule: Quadrature,
    set: &Settings,
) -> Vec<PulseTable<'a, M>> {
    let p = prep.program;
    let t = &prep.tissue;
    let (b0, spread) = offsets(set);
    let n = places(set.spins, set.lattice);
    // Use at most half the 32 bytes per spin already charged by run_bytes.
    let edge_bytes = n.saturating_mul(16).min(4 << 20) / p.pulses.len().max(1);
    p.pulses
        .par_iter()
        .enumerate()
        .map(|(i, q)| {
            let rf = &p.rf[q.rf];
            let steps = &prep.constant[q.rf];
            let carrier = q.carrier;
            // Motion changes the position during the pulse itself. Both moving
            // solvers build the map from the actual trajectory.
            if q.offset.is_some() && (set.velocity != [0.0; 3] || set.diffusion > 0.0) {
                return PulseTable::PerSpin;
            }
            if let Some(eddy) = &q.b0_eddy {
                return match (&q.offset, spread) {
                    (None, Spread::Same(shift)) => {
                        let off = b0 + shift;
                        PulseTable::Shared(pulse_map::<M, _>(
                            &prep.varying[i],
                            rf,
                            set.b1,
                            carrier,
                            |k| off - eddy[k],
                        ))
                    }
                    _ => PulseTable::PerSpin,
                };
            }
            let cost = t.pulse_cost_for(rf, prep.lineshape);
            match (&q.offset, spread) {
                (None, Spread::Same(shift)) => {
                    let off = b0 + shift;
                    PulseTable::Shared(pulse_map::<M, _>(steps, rf, set.b1, carrier, |_| off))
                }
                (None, Spread::Lorentz(rate)) => {
                    let dur = rf.duration();
                    let b1 = set.b1;
                    let table = eval_1d::<M>(
                        Grid { n, shift: shift(set.lattice), edge_bytes },
                        cost,
                        move |u| 0.5 * (b0 + rule.lorentz(u, rate)) * dur,
                        |u| (b0 + rule.lorentz(u, rate)) * dur,
                        |u| rule.weight(u),
                        move |u| {
                            let off = Lanes(u.0.map(|u| b0 + rule.lorentz(u, rate)));
                            pulse_map::<M, _>(steps, rf, b1, carrier, |_| off)
                        },
                    );
                    PulseTable::PerAxis { axis: 3, table }
                }
                (Some(g), Spread::Same(shift)) if q.single_axis.is_some() => {
                    let axis = q.single_axis.expect("guarded by is_some()");
                    let off0 = b0 + shift;
                    let size = p.region[axis];
                    let dur = rf.duration();
                    let mean_g = g.iter().map(|v| v[axis]).sum::<f64>() / g.len() as f64;
                    // A gradient that changes sign still resolves as finely as its lobes do.
                    let mean_abs = g.iter().map(|v| v[axis].abs()).sum::<f64>() / g.len() as f64;
                    // Constant up to rounding: then the offsets differ by a millionth of a Hz.
                    let first = g[0][axis];
                    let constant = g.iter().all(|v| (v[axis] - first).abs() <= 1e-9 * first.abs());
                    if set.spins >= 256 && cost >= 8 && first != 0.0 && constant {
                        let table = kept_table::<M>(
                            steps,
                            &prep.kept,
                            set,
                            rf,
                            KeptAxis { pulse: i, g: first, off0, carrier, size, n },
                        );
                        return PulseTable::PerAxis { axis, table };
                    }
                    let b1 = set.b1;
                    let table = eval_1d::<M>(
                        Grid { n, shift: 0.5, edge_bytes: 0 },
                        cost,
                        move |u| 0.5 * (off0 + mean_g * (u - 0.5) * size) * dur,
                        |u| mean_abs * (u - 0.5) * size * dur,
                        |_| 1.0,
                        move |u| {
                            let pos = Lanes(u.0.map(|u| (u - 0.5) * size));
                            let at = |i: usize| {
                                pos.mul_add(Lanes::splat(g[i][axis]), Lanes::splat(off0))
                            };
                            pulse_map::<M, _>(&prep.varying[i], rf, b1, carrier, at)
                        },
                    );
                    PulseTable::PerAxis { axis, table }
                }
                (Some(g), Spread::Lorentz(rate)) if rule != Quadrature::Uniform && cost >= 64 => {
                    let Some(axis) = q.single_axis else { return PulseTable::PerSpin };
                    let size = p.region[axis];
                    let dur = rf.duration();
                    let Some(gradient) = constant_gradient(g, axis, size, dur, q.delay) else {
                        return PulseTable::PerSpin;
                    };
                    let b1 = set.b1;
                    let steps = &prep.varying[i];
                    let radius = 0.5 * gradient.abs() * size + 96.0 * rate / (2.0 * PI);
                    let func = move |off| pulse_map::<M, _>(steps, rf, b1, carrier, |_| off);
                    match slice_table::<M>(edge_bytes, dur, b0, radius, func) {
                        Some(table) => PulseTable::Slice { axis, gradient, table },
                        None => PulseTable::PerSpin,
                    }
                }
                _ => PulseTable::PerSpin,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn continuous_offsets_match_direct_maps_between_nodes_and_outside_the_table() {
        fn check<M: Model>(bound_fraction: f64) {
            let pools = TwoPool {
                bound_fraction,
                k_bound_to_water: 23.0,
                r1_water: 0.9,
                r1_bound: 1.0,
                t2_water: 0.07,
                t2_bound: 1.1e-5,
                bound_freq_offset_hz: 0.0,
            };
            let rf = Rf {
                dt: 20e-6,
                b1: (0..120)
                    .map(|i| {
                        let a = i as f64 / 23.;
                        (7e-6 * a.cos(), 4e-6 * (a * 3.2).sin())
                    })
                    .collect(),
            };
            let steps = PulseSteps::new(&pools, &rf, &|_| 0.0);
            let direct = |f| M::prepared_map(&steps, &rf, 1.07, |_| f);
            let table = slice_table::<M>(512 << 10, rf.duration(), -47., 530., direct).unwrap();
            let mut used = 0;
            for i in -48..=48 {
                let f = i as f64 * 24.7 + 0.37;
                let wanted = M::lane_map(&direct(Lanes::splat(f)), 0);
                let found = table.at(f);
                if (table.fit)(f).is_some() {
                    used += 1;
                }
                for (a, b) in M::as_slice(&found).iter().zip(M::as_slice(&wanted)) {
                    assert!((a - b).abs() <= 1e-10, "offset {f}: {a} versus {b}");
                }
            }
            assert!(used > 32 && used < 97, "used {used} interpolated frequencies");
        }
        check::<OnePool>(0.0);
        check::<ReducedTwoPool>(0.12);
        check::<FullTwoPool>(0.12);
    }

    #[test]
    fn slice_tables_refuse_ramps_small_budgets_and_failed_checks() {
        let g = [[1.1e5, 0., 0.], [1.1e5 + 2e-10, 0., 0.]];
        assert_eq!(constant_gradient(&g, 0, 0.001, 0.01, 0.0), Some(1.1e5));
        let ramp = [g[0], [1.1001e5, 0., 0.]];
        assert!(constant_gradient(&ramp, 0, 0.001, 0.01, 0.0).is_none());
        let abrupt = |f: Lanes| {
            let mut map = OnePool::spread_map(&OnePool::IDENTITY);
            map[0][0] = Lanes(f.0.map(|f| f64::from(f >= 2.5)));
            map
        };
        assert!(slice_table::<OnePool>(8, 0.01, 0., 100., abrupt).is_none());
        let table = slice_table::<OnePool>(1 << 20, 0.01, 0., 100., abrupt).unwrap();
        assert!((table.fit)(2.49).is_none());
        assert_eq!(table.at(2.49)[0][0], 0.);
        assert_eq!(table.at(2.51)[0][0], 1.);
    }

    #[test]
    fn both_edges_land_in_the_original_spatial_lanes() {
        let n = 16381;
        let make = |edge_bytes| {
            let grid = Grid { n, shift: 0.25, edge_bytes };
            // The very steep ends prevent a fit there. The exact map marks
            // each place so a reversal or an off-by-one error will be visible.
            eval_1d::<OnePool>(
                grid,
                HIGH_COST,
                |_| 0.0,
                |u| (PI * (u - 0.5)).tan(),
                |_| 1.0,
                |u| {
                    let mut m = OnePool::spread_map(&OnePool::IDENTITY);
                    m[0][0] = u;
                    m
                },
            )
        };
        let old = make(0);
        let fast = make(n * 16);
        for k in [0, 1, n - 2, n - 1] {
            assert!((old.fit)(k).is_none());
            assert!((fast.fit)(k).is_some());
        }
        let order = [n - 1, 0, n / 2, 1, n - 2, 34, n - 53, 117];
        let mut got = [OnePool::spread_map(&OnePool::IDENTITY); 8_usize.div_ceil(LANES)];
        fast.fill(&order, &mut got);
        for (i, k) in order.into_iter().enumerate() {
            assert_eq!(OnePool::lane_map(&got[i / LANES], i % LANES), old.at(k));
        }
    }

    #[test]
    fn exact_edges_use_their_own_grid_and_obey_the_budget() {
        let bytes = size_of::<<OnePool as Model>::Map<f64>>() + size_of::<f64>();
        for (n, offset) in [(16384, 0.5), (16381, 0.25)] {
            let calls = AtomicUsize::new(0);
            let map = |u: Lanes| {
                calls.fetch_add(1, Ordering::Relaxed);
                let mut m = OnePool::spread_map(&OnePool::IDENTITY);
                m[0][0] = u;
                m
            };
            let mut grid = Grid { n, shift: offset, edge_bytes: 7 * bytes };
            let values = edges::<OnePool>(&grid, 3..n - 4, map);
            assert_eq!(calls.load(Ordering::Relaxed), 7_usize.div_ceil(LANES));
            assert_eq!(values.len(), 7);
            for (m, k) in values.iter().zip((0..3).chain(n - 4..n)) {
                assert_eq!(m[0][0], (k as f64 + offset) / n as f64);
            }
            grid.edge_bytes -= 1;
            assert!(edges::<OnePool>(&grid, 3..n - 4, map).is_empty());
            assert!(edges::<OnePool>(&grid, 0..n, map).is_empty());
            assert_eq!(calls.load(Ordering::Relaxed), 7_usize.div_ceil(LANES));
        }
    }

    /// A flat gradient sampled every microsecond differs from itself by the rounding of the sample
    /// times. That is still one gradient, but a slope just above that rounding is not.
    #[test]
    fn a_flat_gradient_is_constant_up_to_the_rounding_of_its_samples() {
        let (dt, n, size) = (1e-6, 3000, 0.01);
        let duration = dt * n as f64;
        for delay in [0.0, 1e-4, 0.1 + 1e-6, 0.7] {
            for g in [0.031, -0.0173] {
                let end = delay + duration + 1e-4;
                let wave = vec![(0.0, 0.0), (0.7 * delay, g), (end, g), (end + 1e-4, 0.0)];
                let samples = |w: &vlab_pulseq::seq::Waveform| -> Vec<Vec3> {
                    let flat = super::super::program::sample_gradients(w, delay, dt, n);
                    flat.into_iter().map(|v| [v, 0.0, 0.0]).collect()
                };
                let flat = samples(&wave);
                assert_eq!(constant_gradient(&flat, 0, size, duration, delay), Some(flat[0][0]));

                // A steady rise to four times the bound over the pulse.
                let bound = gradient_rounding(delay, duration, n) * flat[0][0].abs();
                let slope: Vec<Vec3> = (0..n)
                    .map(|i| [flat[0][0] + 4.0 * bound * i as f64 / (n - 1) as f64, 0.0, 0.0])
                    .collect();
                assert_eq!(constant_gradient(&slope, 0, size, duration, delay), None);
                // Taken as constant, the outermost spin would have turned too little by at most
                // the area of that rise. Below the bound the error is smaller still.
                let rf = Rf { dt, b1: vec![(2e-6, 0.0); n] };
                let steps = PulseSteps::new(
                    &vlab_primitives::tissue::Tissue::water(1.0, 1.2, 0.05, 0.05).pools,
                    &rf,
                    &|i| i as f64,
                );
                let map = |g: &dyn Fn(usize) -> f64| {
                    OnePool::prepared_map(&steps, &rf, 1.0, |i| 0.5 * size * g(i))
                };
                let (one, own) = (map(&|_| flat[0][0]), map(&|i| slope[i][0]));
                let turns = 0.5 * size * duration * 4.0 * bound;
                assert!(turns < 1e-7, "{turns}");
                for (a, b) in OnePool::as_slice(&one).iter().zip(OnePool::as_slice(&own)) {
                    assert!((a - b).abs() <= 2.0 * PI * turns + 1e-11, "{a} {b} {turns}");
                }
            }
        }
    }
}
