//! Density compensation: the area (2D) or volume (3D) of k-space that every sample stands for.
//!
//! In units of `1 / fov` a complete Cartesian grid has one unit per sample. Weights that are this
//! area divided by the number of voxels give the adjoint image the amplitude of the object.

use rayon::prelude::*;
use std::{collections::HashMap, f64::consts::TAU};

/// Coordinates closer than this (units of `1 / fov`) are the same position.
const SAME: f64 = 1e-3;
/// Directions closer than this (radians) are the same spoke.
const SAME_ANGLE: f64 = 1e-5;

pub(super) fn density_weights(k_per_m: &[[f64; 3]], dims: [usize; 3], fov_m: [f64; 3]) -> Vec<f64> {
    let k: Vec<[f64; 3]> = k_per_m
        .iter()
        .map(|k| [0, 1, 2].map(|a| if dims[a] > 1 { k[a] * fov_m[a] } else { 0.0 }))
        .collect();
    let mut area = lattice(&k).or_else(|| radial(&k)).unwrap_or_else(|| local(&k));
    let voxels: f64 = dims.iter().map(|&n| n as f64).product();
    for w in &mut area {
        *w /= voxels;
    }
    area
}

/// Distinct sorted values, with the index of the value of every sample.
fn distinct(values: impl Iterator<Item = f64>, same: f64) -> (Vec<f64>, Vec<usize>) {
    let values: Vec<f64> = values.collect();
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let (mut out, mut index) = (Vec::<f64>::new(), vec![0; values.len()]);
    for i in order {
        let v = values[i];
        let push = match out.last() {
            None => true,
            Some(&anchor) => v != anchor && ((v - anchor).is_nan() || v - anchor > same),
        };
        if push {
            out.push(v);
        }
        index[i] = out.len() - 1;
    }
    (out, index)
}

/// Width around each sorted position: half the way to both neighbours, at an end the whole
/// distance to the only neighbour. A single position is one unit wide.
fn widths(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| match i {
            0 => x[1] - x[0],
            i if i == n - 1 => x[n - 1] - x[n - 2],
            i => 0.5 * (x[i + 1] - x[i - 1]),
        })
        .collect()
}

/// Exact areas when the samples fill a grid of lines along the axes, also with uneven spacing.
fn lattice(k: &[[f64; 3]]) -> Option<Vec<f64>> {
    let axes = [0, 1, 2].map(|a| distinct(k.iter().map(|k| k[a]), SAME));
    let cells = axes.iter().try_fold(1usize, |p, a| p.checked_mul(a.0.len()))?;
    if cells > k.len() {
        return None;
    }
    let cell =
        |i: usize| (axes[2].1[i] * axes[1].0.len() + axes[1].1[i]) * axes[0].0.len() + axes[0].1[i];
    let mut hits = vec![0u32; cells];
    (0..k.len()).for_each(|i| hits[cell(i)] += 1);
    if hits.contains(&0) {
        return None;
    }
    let width = [0, 1, 2].map(|a| widths(&axes[a].0));
    Some(
        (0..k.len())
            .map(|i| {
                let size: f64 = (0..3).map(|a| width[a][axes[a].1[i]]).product();
                size / f64::from(hits[cell(i)])
            })
            .collect(),
    )
}

/// Exact polar areas when the samples lie on straight spokes through the centre of the x-y plane,
/// also stacked along z. `None` when the directions do not repeat, as in a spiral.
fn radial(k: &[[f64; 3]]) -> Option<Vec<f64>> {
    let (planes, plane) = distinct(k.iter().map(|k| k[2]), SAME);
    let thickness = widths(&planes);
    let mut members = vec![Vec::new(); planes.len()];
    for (i, &p) in plane.iter().enumerate() {
        members[p].push(i);
    }
    let mut out = vec![0.0; k.len()];
    for (samples, dz) in members.iter().zip(thickness) {
        let (centre, rest): (Vec<usize>, Vec<usize>) =
            samples.iter().partition(|&&i| k[i][0].hypot(k[i][1]) <= SAME);
        // Rays run outward from the centre; a spoke through the centre is two of them.
        let angle = |i: usize| k[i][1].atan2(k[i][0]).rem_euclid(TAU);
        let (mut rays, mut ray) = distinct(rest.iter().map(|&i| angle(i)), SAME_ANGLE);
        if rays.len() > 1 && rays[0] + TAU - rays[rays.len() - 1] <= SAME_ANGLE {
            let last = rays.len() - 1;
            rays.pop();
            ray.iter_mut().filter(|r| **r == last).for_each(|r| *r = 0);
        }
        if rays.len() < 3 || rest.len() < 3 * rays.len() {
            return None;
        }
        let mut along = vec![Vec::new(); rays.len()];
        for (&i, &r) in rest.iter().zip(&ray) {
            along[r].push(i);
        }
        let mut middle = 0.0;
        for (r, on_ray) in along.iter().enumerate() {
            let before = if r == 0 { rays[rays.len() - 1] - TAU } else { rays[r - 1] };
            let after = if r + 1 == rays.len() { rays[0] + TAU } else { rays[r + 1] };
            let wedge = 0.5 * (after - before);
            let (radii, at) = distinct(on_ray.iter().map(|&i| k[i][0].hypot(k[i][1])), SAME);
            if radii.len() < 3 {
                return None;
            }
            let n = radii.len();
            let inner = if centre.is_empty() { 0.0 } else { 0.5 * radii[0] };
            middle += 0.5 * wedge * inner * inner;
            let edge = |j: usize| match j {
                0 => inner,
                j if j == n => 1.5 * radii[n - 1] - 0.5 * radii[n - 2],
                j => 0.5 * (radii[j - 1] + radii[j]),
            };
            let mut hits = vec![0u32; n];
            at.iter().for_each(|&j| hits[j] += 1);
            for (&i, &j) in on_ray.iter().zip(&at) {
                let ring = edge(j + 1).powi(2) - edge(j).powi(2);
                out[i] = dz * 0.5 * wedge * ring / f64::from(hits[j]);
            }
        }
        for &i in &centre {
            out[i] = dz * middle / centre.len() as f64;
        }
    }
    Some(out)
}

/// One over the number of samples per unit around each sample, counted with a tent that reaches one
/// unit along every axis. It counts exactly one per unit on a grid at the Nyquist distance.
fn local(k: &[[f64; 3]]) -> Vec<f64> {
    let flat = k.iter().all(|k| k[2] == 0.0);
    // Crowded samples are merged at their mean position, so the work per sample is bounded.
    let index = |v: f64, scale: f64| (v * scale).floor() as i64;
    let mut order: Vec<([i64; 3], [i64; 3], usize)> = k
        .iter()
        .enumerate()
        .map(|(i, k)| (k.map(|v| index(v, 1.0)), k.map(|v| index(v, 8.0)), i))
        .collect();
    order.sort_unstable();
    let mut points: Vec<([f64; 3], f64)> = Vec::new();
    let mut bins: HashMap<[i64; 3], (usize, usize)> = HashMap::new();
    for group in order.chunk_by(|a, b| a.1 == b.1) {
        let count = group.len() as f64;
        let mean = [0, 1, 2].map(|a| group.iter().map(|g| k[g.2][a]).sum::<f64>() / count);
        points.push((mean, count));
        bins.entry(group[0].0).or_insert((points.len() - 1, 0)).1 = points.len();
    }
    let reach: std::ops::RangeInclusive<i64> = if flat { 0..=0 } else { -1..=1 };
    k.par_iter()
        .map(|q| {
            let home = q.map(|v| index(v, 1.0));
            let mut density = 0.0;
            for dz in reach.clone() {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let bin = [
                            home[0].saturating_add(dx),
                            home[1].saturating_add(dy),
                            home[2].saturating_add(dz),
                        ];
                        let Some(&(from, to)) = bins.get(&bin) else { continue };
                        for (p, count) in &points[from..to] {
                            let tent = |a: usize| (1.0 - (q[a] - p[a]).abs()).max(0.0);
                            density += count * tent(0) * tent(1) * tent(2);
                        }
                    }
                }
            }
            1.0 / density.max(1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn areas_add_up_to_the_covered_part_of_k_space() {
        let dims = [32, 32, 1];
        let fov = [0.2, 0.3, 5e-3];
        let total = |k: &[[f64; 3]]| {
            let k: Vec<[f64; 3]> =
                k.iter().map(|k| [k[0] / fov[0], k[1] / fov[1], k[2] / fov[2]]).collect();
            density_weights(&k, dims, fov).iter().sum::<f64>() * 1024.0
        };
        // Two averages of a grid, one of them reversed, are one grid.
        let grid = |j: usize| [(j % 32) as f64 - 16.0, (j / 32 % 32) as f64 - 16.0, 0.0];
        let twice: Vec<_> = (0..2048).map(|j| grid(if j < 1024 { j } else { 2047 - j })).collect();
        assert!((total(&twice) - 1024.0).abs() < 1e-9);
        // Spokes through the centre and rays from the centre, in golden steps: a disc.
        for (step, first) in [(0.5, -16.0), (0.5, -15.75), (0.25, 0.0)] {
            let read = ((16.0 - first) / step) as usize;
            let k: Vec<[f64; 3]> = (0..101 * read)
                .map(|j| {
                    let (s, c) = ((j / read) as f64 * 2.399_963_229_728_653).sin_cos();
                    let q = first + step * (j % read) as f64;
                    [q * c, q * s, 0.0]
                })
                .collect();
            let disc = 0.5 * TAU * 16.0 * 16.0;
            assert!((total(&k) / disc - 1.0).abs() < 0.04, "{first}: {}", total(&k) / disc);
        }
    }

    #[test]
    fn local_density_matches_a_sum_over_all_pairs() {
        let mut seed = 7u64;
        let mut u = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for depth in [0.0, 6.0] {
            // Denser towards the centre, as in a spiral or a kooshball.
            let k: Vec<[f64; 3]> = (0..3000)
                .map(|_| {
                    let r = u();
                    [(u() - 0.5) * 20.0 * r, (u() - 0.5) * 20.0 * r, (u() - 0.5) * depth * r]
                })
                .collect();
            let got = local(&k);
            for (q, w) in k.iter().zip(got).step_by(37) {
                let all: f64 = k
                    .iter()
                    .map(|p| (0..3).map(|a| (1.0 - (q[a] - p[a]).abs()).max(0.0)).product::<f64>())
                    .sum();
                assert!((w * all.max(1.0) - 1.0).abs() < 0.02, "{w} against {}", 1.0 / all);
            }
        }
    }
}
