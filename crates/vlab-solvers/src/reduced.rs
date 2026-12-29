//! Echo of water under any gradient waveform, from a reduced model of the tissue.
//!
//! The model is a small symmetric generator a + b cos(q dx) + c sin(q dx) in 1/ms. The decay over one
//! time step is a smooth function of q, so a few exact exponentials at Chebyshev points give the whole
//! table. All waveforms share that table.

use rayon::prelude::*;
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};

/// The table runs from -QMAX to QMAX rad/µm, with NODES entries.
pub const QMAX: f64 = 0.5;
pub const NODES: usize = 1001;
const POINTS: usize = 32;
/// Largest error of the table that is accepted where it is checked, relative to a decay of one.
const TOLERANCE: f64 = 1e-9;
/// Largest number of values in the table: 2 GB.
const MAX_TABLE: usize = 1 << 28;

pub struct Model {
    pub dt: f64,
    pub dx: f64,
    /// Row by row, `start.len()` squared values each.
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub start: Vec<f64>,
}

/// Adds the rows of a matrix to `out`, each times its weight. Every product in this file takes this
/// form. Eight rows at a time keep the sum in registers.
fn combine(out: &mut [f64], weights: &[f64], rows: &[f64]) {
    let n = out.len();
    let (eights, last) = weights.as_chunks::<8>();
    let (blocks, tail) = rows.split_at(8 * n * eights.len());
    for (w, block) in eights.iter().zip(blocks.chunks_exact(8 * n)) {
        let row: [&[f64]; 8] = std::array::from_fn(|k| &block[k * n..][..n]);
        for (j, o) in out.iter_mut().enumerate() {
            *o += (row[0][j] * w[0] + row[1][j] * w[1] + row[2][j] * w[2] + row[3][j] * w[3])
                + (row[4][j] * w[4] + row[5][j] * w[5] + row[6][j] * w[6] + row[7][j] * w[7]);
        }
    }
    for (row, w) in tail.chunks_exact(n).zip(last) {
        out.iter_mut().zip(row).for_each(|(o, x)| *o += x * w);
    }
}

fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    a.chunks_exact(n).zip(out.chunks_exact_mut(n)).for_each(|(row, out)| combine(out, row, b));
    out
}

/// Exponential of a matrix, by scaling to a norm of at most 1/4, a series and repeated squaring.
fn exponential(mut m: Vec<f64>, n: usize) -> Vec<f64> {
    let norm = m.chunks_exact(n).map(|r| r.iter().map(|x| x.abs()).sum()).fold(0.0, f64::max);
    let halvings = if norm > 0.25 { (norm * 4.0).log2().ceil() as i32 } else { 0 };
    let scale = 0.5_f64.powi(halvings);
    m.iter_mut().for_each(|x| *x *= scale);
    let identity = |x: &mut [f64]| x.iter_mut().step_by(n + 1).for_each(|d| *d += 1.0);
    // 1 + m (1 + m/2 (1 + m/3 (...))); the first term left out is below 1e-15.
    let mut out = vec![0.0; n * n];
    identity(&mut out);
    for k in (1..=10).rev() {
        out = product(&m, &out, n);
        out.iter_mut().for_each(|x| *x /= f64::from(k));
        identity(&mut out);
    }
    for _ in 0..halvings {
        out = product(&out, &out, n);
    }
    out
}

impl Model {
    fn decay(&self, q: f64) -> Vec<f64> {
        let (s, c) = (q * self.dx).sin_cos();
        let parts = self.a.iter().zip(&self.b).zip(&self.c);
        exponential(
            parts.map(|((a, b), d)| self.dt * (a + c * b + s * d)).collect(),
            self.start.len(),
        )
    }

    /// Decay over one step at every q of the table.
    fn table(&self) -> Vec<f64> {
        let size = self.start.len().pow(2);
        let angle = |k: usize| PI * (k as f64 + 0.5) / POINTS as f64;
        let exact: Vec<f64> = (0..POINTS)
            .into_par_iter()
            .flat_map_iter(|k| self.decay(QMAX * angle(k).cos()))
            .collect();
        let mut table = vec![0.0; NODES * size];
        table.par_chunks_exact_mut(size).enumerate().for_each(|(i, out)| {
            let x = 2.0 * i as f64 / (NODES - 1) as f64 - 1.0;
            // Barycentric interpolation. No table entry coincides with a point.
            let weight = |k: usize| {
                (if k.is_multiple_of(2) { 1.0 } else { -1.0 }) * angle(k).sin()
                    / (x - angle(k).cos())
            };
            let total: f64 = (0..POINTS).map(weight).sum();
            let weights: [f64; POINTS] = std::array::from_fn(|k| weight(k) / total);
            combine(out, &weights, &exact);
        });
        table
    }

    /// A generator that is too large has no finite scaling, and one that changes too fast with q
    /// does not fit the points of the table.
    fn check(&self) -> Result<(), Error> {
        let bad = |what: &str| Err(Kind::Usage.error(format!("reduced model: {what}")));
        let n = self.start.len();
        let size = n.saturating_mul(n);
        if n == 0 || [&self.a, &self.b, &self.c].iter().any(|m| m.len() != size) {
            return bad("a, b and c need the square of the size of start");
        }
        if NODES.saturating_mul(size) > MAX_TABLE {
            return bad("too many states");
        }
        if !(self.dt > 0.0 && self.dt.is_finite() && self.dx.is_finite()) {
            return bad("the time step must be positive and the place step a number");
        }
        if !self.start.iter().all(|v| v.is_finite())
            || [&self.a, &self.b, &self.c].iter().any(|m| m.iter().any(|v| !v.is_finite()))
        {
            return bad("start and operator matrices must be finite");
        }
        let row = |i: usize| -> f64 {
            let row = |m: &[f64]| m[i * n..][..n].iter().map(|x| x.abs()).sum::<f64>();
            self.dt * (row(&self.a) + row(&self.b) + row(&self.c))
        };
        // At most forty halvings; an exchange or decay this fast within a step is a mistake.
        if !(0..n).all(|i| row(i) <= 1e12) {
            return bad("rates too large for the time step");
        }
        Ok(())
    }

    /// Echo per waveform. `waves` holds `steps` values of q each, all within ±QMAX.
    pub fn echoes(&self, waves: &[f64], steps: usize) -> Result<Vec<f64>, Error> {
        self.check()?;
        if steps == 0
            || !waves.len().is_multiple_of(steps)
            || !waves.iter().all(|q| q.is_finite() && q.abs() <= QMAX)
        {
            return Err(Kind::Usage.error(
                "reduced model: no steps, incomplete waveform length, or q outside the table",
            ));
        }
        let n = self.start.len();
        let table = self.table();
        // The middle and a node towards the edge, both between two points.
        for i in [NODES / 2, NODES - 5] {
            let exact = self.decay(QMAX * (2.0 * i as f64 / (NODES - 1) as f64 - 1.0));
            let near = |(a, b): (&f64, &f64)| (a - b).abs() <= TOLERANCE;
            if !table[i * n * n..].iter().zip(&exact).all(near) {
                return Err(Kind::Unsettled
                    .error("reduced model: the decay changes too fast with q for the table"));
            }
        }
        Ok(waves
            .par_chunks_exact(steps)
            .map_init(
                || (vec![0.0; n], vec![0.0; n]),
                |(now, next), wave| {
                    now.copy_from_slice(&self.start);
                    for q in wave {
                        let i = ((q + QMAX) / (2.0 * QMAX) * (NODES - 1) as f64).round_ties_even()
                            as usize;
                        let decay = &table[i * n * n..][..n * n];
                        next.fill(0.0);
                        // The matrix is symmetric, so its rows serve as columns.
                        combine(next, now, decay);
                        std::mem::swap(now, next);
                    }
                    now.iter().zip(&self.start).map(|(m, s)| m * s).sum()
                },
            )
            .collect())
    }
}

/// Parameters for independent 3D Monte-Carlo walkers in a periodic cubic lattice of permeable
/// spheres (units: um, ms, rad/(ms*um)).
#[derive(Clone, Copy, Debug)]
pub struct SphereWalkSpec {
    pub dt: f64,
    pub radius: f64,
    pub fraction: f64,
    pub d_in: f64,
    pub d_out: f64,
    pub permeability: f64,
    pub count: usize,
    pub seed: u64,
    pub substeps: usize,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform(state: &mut u64) -> f64 {
    // 53-bit uniform in [0, 1)
    ((splitmix64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn next_unit_vec3(state: &mut u64) -> [f64; 3] {
    // Marsaglia uniform point on the unit sphere (zero trig, branch-rare).
    loop {
        let u1 = 2.0 * next_uniform(state) - 1.0;
        let u2 = 2.0 * next_uniform(state) - 1.0;
        let s = u1 * u1 + u2 * u2;
        if s < 1.0 && s > 1e-30 {
            let f = 2.0 * (1.0 - s).sqrt();
            return [u1 * f, u2 * f, 1.0 - 2.0 * s];
        }
    }
}

/// Independent Monte-Carlo particle simulation between smooth permeable spheres on a cubic lattice.
///
/// `gradients` holds `n_waves` waveforms row-major, each of length `steps`, in `rad/(ms*um)` at
/// step midpoints. Returns `(mean_echo, std_error)` each of length `n_waves`.
pub fn sphere_lattice_walkers(
    spec: &SphereWalkSpec,
    gradients: &[f64],
    steps: usize,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let bad = |what: &str| Err(Kind::Usage.error(format!("sphere walkers: {what}")));
    if steps == 0 || !gradients.len().is_multiple_of(steps) || gradients.is_empty() {
        return bad("gradients must be a non-empty multiple of steps");
    }
    if !gradients.iter().all(|x| x.is_finite()) {
        return bad("non-finite gradient value");
    }
    if ![spec.dt, spec.radius, spec.fraction, spec.d_in, spec.d_out, spec.permeability]
        .iter()
        .all(|x| x.is_finite())
        || spec.dt <= 0.0
        || spec.radius <= 0.0
        || !(0.0 < spec.fraction && spec.fraction < PI / 6.0)
        || spec.d_in < 0.0
        || spec.d_out < 0.0
        || spec.permeability < 0.0
        || spec.count < 2
        || spec.substeps == 0
    {
        return bad("invalid physical or sampling parameters");
    }
    let n_waves = gradients.len() / steps;
    let side = (4.0 * PI * spec.radius.powi(3) / (3.0 * spec.fraction)).cbrt();
    let inv_side = 1.0 / side;
    let r2 = spec.radius * spec.radius;
    let inv_r = 1.0 / spec.radius;
    let step_dt = spec.dt / spec.substeps as f64;
    let lengths = [(6.0 * spec.d_out * step_dt).sqrt(), (6.0 * spec.d_in * step_dt).sqrt()];
    let chances = [
        if lengths[0] > 0.0 { 4.0 * spec.permeability * step_dt / lengths[0] } else { 0.0 },
        if lengths[1] > 0.0 { 4.0 * spec.permeability * step_dt / lengths[1] } else { 0.0 },
    ];
    if chances[0] > 1.0 || chances[1] > 1.0 || lengths[0].max(lengths[1]) > spec.radius * 0.5 {
        return bad("shorten the step (transmission probability > 1 or step > radius / 2)");
    }

    // Transpose gradients to [step][wave] for contiguous inner accumulation.
    let mut grad_t = vec![0.0; gradients.len()];
    for w in 0..n_waves {
        for s in 0..steps {
            grad_t[s * n_waves + w] = gradients[w * steps + s];
        }
    }

    // Deterministic chunked parallel reduction over walkers (zero per-step heap allocations).
    const CHUNK: usize = 512;
    let n_chunks = spec.count.div_ceil(CHUNK);
    let partials: Vec<(Vec<f64>, Vec<f64>)> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let start_i = ci * CHUNK;
            let end_i = (start_i + CHUNK).min(spec.count);
            let mut sum = vec![0.0_f64; n_waves];
            let mut sum2 = vec![0.0_f64; n_waves];
            let mut phases = vec![0.0_f64; n_waves];
            for idx in start_i..end_i {
                let mut rng = spec
                    .seed
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ 0x94d0_49bb_1331_11eb;
                let mut x = [
                    (next_uniform(&mut rng) - 0.5) * side,
                    (next_uniform(&mut rng) - 0.5) * side,
                    (next_uniform(&mut rng) - 0.5) * side,
                ];
                let mut moved = x[0];
                phases.fill(0.0);
                for s in 0..steps {
                    let mut path = 0.0_f64;
                    for _ in 0..spec.substeps {
                        let before = x[0];
                        let mut u = next_unit_vec3(&mut rng);
                        let mut inside = usize::from(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < r2);
                        let mut left = lengths[inside];
                        let mut bounces = 0usize;
                        while left > 0.0 && bounces < 32 {
                            let along = x[0] * u[0] + x[1] * u[1] + x[2] * u[2];
                            let rad =
                                along * along + r2 - (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                            let dist = if rad > 0.0 {
                                let root = rad.sqrt();
                                let near = -along - root;
                                if near > 1e-9 { near } else { -along + root }
                            } else {
                                -1.0
                            };
                            if dist > 1e-9 && dist < left {
                                x[0] += dist * u[0];
                                x[1] += dist * u[1];
                                x[2] += dist * u[2];
                                left -= dist;
                                if next_uniform(&mut rng) < chances[inside] {
                                    let old_len = lengths[inside];
                                    inside = 1 - inside;
                                    if old_len > 0.0 {
                                        left *= lengths[inside] / old_len;
                                    }
                                } else {
                                    let nx = x[0] * inv_r;
                                    let ny = x[1] * inv_r;
                                    let nz = x[2] * inv_r;
                                    let dot = 2.0 * (u[0] * nx + u[1] * ny + u[2] * nz);
                                    u[0] -= dot * nx;
                                    u[1] -= dot * ny;
                                    u[2] -= dot * nz;
                                }
                                bounces += 1;
                            } else {
                                x[0] += left * u[0];
                                x[1] += left * u[1];
                                x[2] += left * u[2];
                                break;
                            }
                        }
                        let after = moved + (x[0] - before);
                        path += step_dt * 0.5 * (moved + after);
                        moved = after;
                        x[0] -= side * (x[0] * inv_side).round();
                        x[1] -= side * (x[1] * inv_side).round();
                        x[2] -= side * (x[2] * inv_side).round();
                    }
                    let row = &grad_t[s * n_waves..(s + 1) * n_waves];
                    for (ph, &g) in phases.iter_mut().zip(row) {
                        *ph += g * path;
                    }
                }
                for w in 0..n_waves {
                    let c = phases[w].cos();
                    sum[w] += c;
                    sum2[w] += c * c;
                }
            }
            (sum, sum2)
        })
        .collect();

    let mut mean = vec![0.0_f64; n_waves];
    let mut se = vec![0.0_f64; n_waves];
    let nf = spec.count as f64;
    for w in 0..n_waves {
        let s: f64 = partials.iter().map(|(a, _)| a[w]).sum();
        let s2: f64 = partials.iter().map(|(_, b)| b[w]).sum();
        let m = s / nf;
        let var = ((s2 - nf * m * m) / (nf - 1.0)).max(0.0);
        mean[w] = m;
        se[w] = (var / nf).sqrt();
    }
    Ok((mean, se))
}

/// Parameters for independent 3D Monte-Carlo walkers inside a reflecting cube or concentric shell
/// containing a permeable sphere (units: um, ms, rad/um).
#[derive(Clone, Copy, Debug)]
pub struct MembraneWalkSpec {
    pub radius: f64,
    pub box_side: f64,
    pub fraction: f64,
    pub diffusivity: f64,
    pub permeability: f64,
    pub q: f64,
    pub steps_per_ms: usize,
    pub seed: u64,
    pub count: usize,
    pub shell_outer: bool,
}

/// Independent Monte-Carlo walker simulation for a permeable sphere in a reflecting cube or shell.
/// `weights` holds the signed x-position integration weight at each time step (length >= 2).
pub fn membrane_box_walkers(spec: &MembraneWalkSpec, weights: &[f64]) -> Result<f64, Error> {
    let bad = |what: &str| Err(Kind::Usage.error(format!("membrane walkers: {what}")));
    if weights.len() < 2 || !weights.iter().all(|w| w.is_finite()) {
        return bad("weights must have at least 2 finite entries");
    }
    if ![spec.radius, spec.box_side, spec.fraction, spec.diffusivity, spec.permeability, spec.q]
        .iter()
        .all(|x| x.is_finite())
        || spec.radius <= 0.0
        || spec.box_side <= 2.0 * spec.radius
        || !(0.0 < spec.fraction && spec.fraction < 1.0)
        || spec.diffusivity < 0.0
        || spec.permeability < 0.0
        || spec.steps_per_ms == 0
        || spec.count < 2
    {
        return bad("invalid physical or sampling parameters");
    }
    let dt = 1.0 / spec.steps_per_ms as f64;
    let length = (6.0 * spec.diffusivity * dt).sqrt();
    let transmit = if length > 0.0 { 4.0 * spec.permeability * dt / length } else { 0.0 };
    if transmit > 1.0 || length >= spec.box_side * 0.5 - spec.radius {
        return bad("shorten the step");
    }
    let r2 = spec.radius * spec.radius;
    let inv_r = 1.0 / spec.radius;
    let half_l = spec.box_side * 0.5;
    let edge = spec.radius * spec.fraction.powf(-1.0 / 3.0);

    const CHUNK: usize = 512;
    let n_chunks = spec.count.div_ceil(CHUNK);
    let total: f64 = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let start_i = ci * CHUNK;
            let end_i = (start_i + CHUNK).min(spec.count);
            let mut sum = 0.0_f64;
            for idx in start_i..end_i {
                let mut rng = spec
                    .seed
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((spec.steps_per_ms as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    .wrapping_add((idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ 0x94d0_49bb_1331_11eb;
                let mut x = if spec.shell_outer {
                    let dir = next_unit_vec3(&mut rng);
                    let rad = edge * next_uniform(&mut rng).cbrt();
                    [dir[0] * rad, dir[1] * rad, dir[2] * rad]
                } else {
                    [
                        (next_uniform(&mut rng) - 0.5) * spec.box_side,
                        (next_uniform(&mut rng) - 0.5) * spec.box_side,
                        (next_uniform(&mut rng) - 0.5) * spec.box_side,
                    ]
                };
                let mut phase = weights[0] * x[0];
                for &w in &weights[1..] {
                    let mut u = next_unit_vec3(&mut rng);
                    let mut left = length;
                    let mut bounces = 0usize;
                    while left > 0.0 && bounces < 32 {
                        let along = x[0] * u[0] + x[1] * u[1] + x[2] * u[2];
                        let inner = along * along + r2 - (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                        let dist = if inner > 0.0 {
                            let root = inner.sqrt();
                            let near = -along - root;
                            if near > 1e-10 { near } else { -along + root }
                        } else {
                            -1.0
                        };
                        if dist > 1e-10 && dist < left {
                            x[0] += dist * u[0];
                            x[1] += dist * u[1];
                            x[2] += dist * u[2];
                            left -= dist;
                            if next_uniform(&mut rng) >= transmit {
                                let nx = x[0] * inv_r;
                                let ny = x[1] * inv_r;
                                let nz = x[2] * inv_r;
                                let dot = 2.0 * (u[0] * nx + u[1] * ny + u[2] * nz);
                                u[0] -= dot * nx;
                                u[1] -= dot * ny;
                                u[2] -= dot * nz;
                            }
                            bounces += 1;
                        } else {
                            x[0] += left * u[0];
                            x[1] += left * u[1];
                            x[2] += left * u[2];
                            break;
                        }
                    }
                    if spec.shell_outer {
                        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                        if r > edge {
                            let s = 2.0 * edge / r.max(1e-9) - 1.0;
                            x[0] *= s;
                            x[1] *= s;
                            x[2] *= s;
                        }
                    } else {
                        for xi in &mut x {
                            if xi.abs() > half_l {
                                *xi = xi.signum() * spec.box_side - *xi;
                            }
                        }
                    }
                    phase += w * x[0];
                }
                sum += (spec.q * phase).cos();
            }
            sum
        })
        .sum();
    Ok(total / spec.count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_walkers_match_free_diffusion_and_reject_invalid_specs() {
        // Equal diffusivity + high permeability (with short substep so chance <= 1) matches exp(-D b).
        let steps = 40;
        let dt = 0.25;
        let mut grad = vec![0.0; steps];
        let g_amp = 0.08; // rad/(ms*um)
        for v in grad.iter_mut().take(10) {
            *v = g_amp;
        }
        for v in grad.iter_mut().skip(20).take(10) {
            *v = -g_amp;
        }
        // Compute exact b-value from midpoint gradient integration.
        let mut q = 0.0;
        let mut b = 0.0;
        for &g in &grad {
            let q_next = q + g * dt;
            let q_mid = 0.5 * (q + q_next);
            b += q_mid * q_mid * dt;
            q = q_next;
        }
        let d = 1.5;
        let spec = SphereWalkSpec {
            dt,
            radius: 5.0,
            fraction: 0.28,
            d_in: d,
            d_out: d,
            permeability: 0.0, // impermeable -> must decay LESS than free water
            count: 8000,
            seed: 7,
            substeps: 8,
        };
        let (echo_imp, se_imp) = sphere_lattice_walkers(&spec, &grad, steps).unwrap();
        let free_want = (-d * b).exp();
        assert!(echo_imp[0] > free_want && se_imp[0] < 0.01);

        // Adversarial rejection: negative permeability / step too large.
        assert!(
            sphere_lattice_walkers(&SphereWalkSpec { permeability: -1.0, ..spec }, &grad, steps)
                .is_err()
        );
        assert!(
            sphere_lattice_walkers(&SphereWalkSpec { permeability: 1e6, ..spec }, &grad, steps)
                .is_err()
        );
    }

    #[test]
    fn membrane_box_walkers_stay_bounded_and_reject_invalid_specs() {
        let mut weights = vec![0.0; 161];
        weights[0] = 1.0;
        weights[160] = -1.0;
        let spec = MembraneWalkSpec {
            radius: 4.0,
            box_side: 10.0,
            fraction: 0.268,
            diffusivity: 2.0,
            permeability: 0.25,
            q: 0.4,
            steps_per_ms: 32,
            seed: 1,
            count: 4000,
            shell_outer: true,
        };
        let v_shell = membrane_box_walkers(&spec, &weights).unwrap();
        let v_cube =
            membrane_box_walkers(&MembraneWalkSpec { shell_outer: false, ..spec }, &weights)
                .unwrap();
        assert!((0.0..1.0).contains(&v_shell) && (0.0..1.0).contains(&v_cube));
        assert!(membrane_box_walkers(&MembraneWalkSpec { count: 1, ..spec }, &weights).is_err());
    }

    /// Two pools that exchange, one of them with a phase that depends on q.
    fn model() -> Model {
        let (k, d) = (0.3, 4.0);
        Model {
            dt: 0.25,
            dx: 1.1,
            a: vec![-k - d, k, k, -k],
            b: vec![d, 0.0, 0.0, 0.0],
            c: vec![0.0, 0.2, 0.2, 0.0],
            start: vec![0.6, 0.8],
        }
    }

    #[test]
    fn the_exponential_matches_its_closed_form() {
        // A rotation and a decay, with a norm that needs scaling.
        let (w, r) = (3.0_f64, -2.0_f64);
        let got = exponential(vec![r, -w, w, r], 2);
        let want = [w.cos(), -w.sin(), w.sin(), w.cos()].map(|x| x * r.exp());
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-14));
    }

    #[test]
    fn the_table_matches_exact_exponentials() {
        let m = model();
        let table = m.table();
        for i in (0..NODES).step_by(7) {
            let exact = m.decay(QMAX * (2.0 * i as f64 / (NODES - 1) as f64 - 1.0));
            assert!(table[i * 4..].iter().zip(exact).all(|(&a, b)| (a - b).abs() < 1e-12));
        }
    }

    #[test]
    fn an_echo_is_the_product_of_its_steps() {
        let m = model();
        let wave = [0.1, -0.4, 0.25, 0.5];
        let mut state = m.start.clone();
        for q in wave {
            state =
                product(&m.decay(q), &state.iter().flat_map(|&x| [x, 0.0]).collect::<Vec<_>>(), 2)
                    .iter()
                    .step_by(2)
                    .copied()
                    .collect();
        }
        let want: f64 = state.iter().zip(&m.start).map(|(a, b)| a * b).sum();
        let got = m.echoes(&[wave, [0.0; 4]].concat(), 4).unwrap();
        assert!((got[0] - want).abs() < 1e-12 && got[1] < 1.0);
    }

    #[test]
    fn a_generator_outside_the_table_or_without_a_scaling_is_refused() {
        let run = |m: Model| m.echoes(&[0.1, -0.1], 2).map_err(|e| e.kind);
        assert!(run(model()).is_ok());
        let huge = Model { a: vec![-1.7e308; 4], c: vec![-1.7e308; 4], ..model() };
        assert_eq!(run(huge), Err(Kind::Usage));
        for dt in [f64::MAX, 0.0, -1.0, f64::NAN] {
            assert_eq!(run(Model { dt, ..model() }), Err(Kind::Usage));
        }
        assert_eq!(run(Model { b: vec![0.0; 3], ..model() }), Err(Kind::Usage));
        // One state with a decay exp(-k (1 - cos(q dx))), known in closed form.
        for (k, dx, fits) in [(4.0, 1.1, true), (1e4, 1.1, false), (1.0, 100.0, false)] {
            let m = Model { dt: 1.0, dx, a: vec![-k], b: vec![k], c: vec![0.0], start: vec![1.0] };
            let want = (-2.0 * k * (1.0 - (0.1 * dx).cos())).exp();
            match run(m) {
                Ok(got) => assert!(fits && (got[0] - want).abs() < 1e-9, "{got:?} {want}"),
                Err(kind) => assert!(!fits && kind == Kind::Unsettled),
            }
        }
        assert!(model().echoes(&[0.51], 1).is_err() && model().echoes(&[f64::NAN], 1).is_err());
    }
}
