//! One modulus per region from the weak form of the wave equation.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::{cadd, cdiv, cmul, cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

type C = [f64; 2];

/// Settings for [`region_moduli_weak`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeakSpec {
    /// Grid dimensions, x fastest.
    pub dims: [usize; 3],
    pub voxel_m: Vec3,
    pub freq_hz: f64,
    pub density_kg_m3: f64,
    /// Radius of the test functions. About half a wavelength or less, and at least four voxels: a
    /// larger one averages more noise, but leaves fewer places in a small volume.
    pub test_radius_m: f64,
}

/// Outcome of [`region_moduli_weak`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeakModuli {
    /// `[G', G'']` in Pa per region, in the order of the fractions.
    pub modulus_pa: Vec<C>,
    /// Number of test functions: three per place.
    pub equations: usize,
    /// Root of the squared misfit over that of the inertia: noise, and errors in the regions.
    pub relative_residual: f64,
}

/// Moduli of regions with a known outline, each uniform, from a displacement in three components.
///
/// For every test field `w` that vanishes at its edge and has no divergence, equilibrium gives
/// `sum_j G_j int f_j 2 eps(u) : grad w = rho omega^2 int u . w`, with `f_j` the fraction of a voxel
/// in region `j`. The pressure drops out, interfaces need no special care, and only one derivative
/// falls on the data. `w` is the curl of `(1 - r^2 / a^2)^5` along each axis, on every voxel of
/// `places` whose support lies in `mask`. Least squares then gives all moduli at once.
///
/// Noise is not subtracted: it stays in the first derivative, which the test field averages.
pub fn region_moduli_weak(
    spec: &WeakSpec,
    wave: &[[C; 3]],
    fractions: &[Vec<f64>],
    places: Option<&[bool]>,
    mask: Option<&[bool]>,
) -> Result<WeakModuli, Error> {
    let bad = |text: &str| Err(Kind::Usage.error(text));
    let [nx, ny, nz] = spec.dims;
    let n = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).unwrap_or(0);
    if n == 0 || n > crate::invert::MAX_MRE_VOXELS || wave.len() != n {
        return bad("the wave must match dims and stay in limits");
    }
    if places.is_some_and(|p| p.len() != n) || mask.is_some_and(|m| m.len() != n) {
        return bad("places and mask need one value per voxel");
    }
    if fractions.is_empty() || fractions.len() > 16 || fractions.iter().any(|f| f.len() != n) {
        return bad("give 1 to 16 regions, each with one fraction per voxel");
    }
    if fractions.iter().flatten().any(|f| !(0.0..=1.0).contains(f)) {
        return bad("the fractions must lie between 0 and 1");
    }
    if !wave.iter().flatten().flatten().all(|v| v.is_finite()) {
        return bad("the displacement contains non-finite values");
    }
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !(spec.voxel_m.iter().all(|&v| positive(v))
        && positive(spec.freq_hz)
        && positive(spec.density_kg_m3)
        && positive(spec.test_radius_m))
    {
        return bad("voxel_m, freq_hz, density_kg_m3 and test_radius_m must be positive");
    }
    let reach = spec.voxel_m.map(|h| (spec.test_radius_m / h).floor());
    if reach.iter().any(|&r| r < 3.0) {
        return bad("test_radius_m must span at least 3 voxels along each axis");
    }
    if (0..3).any(|a| 2.0 * reach[a] + 5.0 > spec.dims[a] as f64) {
        return bad("the test functions do not fit in the volume: lower test_radius_m");
    }
    let reach = reach.map(|r| r as isize);
    let step = [1, nx as isize, (nx * ny) as isize];
    let at = |i: usize| [i % nx, i / nx % ny, i / (nx * ny)];
    let inside = |i: usize, margin: [isize; 3]| {
        let p = at(i);
        (0..3).all(|a| {
            p[a] as isize >= margin[a] && (p[a] as isize) < spec.dims[a] as isize - margin[a]
        })
    };
    let known = |i: usize| mask.is_none_or(|m| m[i]);

    // Twice the strain, xx yy zz xy xz yz, with differences of the fourth order.
    let strain: Vec<Option<[C; 6]>> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !inside(i, [2; 3]) {
                return None;
            }
            let near = |a: usize, k: isize| (i as isize + k * step[a]) as usize;
            if (0..3).any(|a| (-2..=2).any(|k| !known(near(a, k)))) {
                return None;
            }
            let slope = |c: usize, a: usize| -> C {
                let one = csub(wave[near(a, 1)][c], wave[near(a, -1)][c]);
                let two = csub(wave[near(a, 2)][c], wave[near(a, -2)][c]);
                [0, 1].map(|k| (8.0 * one[k] - two[k]) / (12.0 * spec.voxel_m[a]))
            };
            let pair = |a, b| cadd(slope(a, b), slope(b, a));
            Some([pair(0, 0), pair(1, 1), pair(2, 2), pair(0, 1), pair(0, 2), pair(1, 2)])
        })
        .collect();

    // First and second derivatives of the bump at every voxel of its support.
    let a2 = spec.test_radius_m * spec.test_radius_m;
    let mut kernel: Vec<(isize, Vec3, [f64; 6])> = Vec::new();
    for z in -reach[2]..=reach[2] {
        for y in -reach[1]..=reach[1] {
            for x in -reach[0]..=reach[0] {
                let p = [x, y, z];
                let r: Vec3 = [0, 1, 2].map(|a| p[a] as f64 * spec.voxel_m[a]);
                let s = 1.0 - r.iter().map(|v| v * v).sum::<f64>() / a2;
                if s <= 0.0 {
                    continue;
                }
                let (one, two) = (-10.0 / a2 * s.powi(4), 80.0 / (a2 * a2) * s.powi(3));
                let h = |a: usize, b: usize| two * r[a] * r[b] + if a == b { one } else { 0.0 };
                kernel.push((
                    x * step[0] + y * step[1] + z * step[2],
                    r.map(|v| one * v),
                    [h(0, 0), h(1, 1), h(2, 2), h(0, 1), h(0, 2), h(1, 2)],
                ));
            }
        }
    }

    let m = fractions.len();
    let margin = reach.map(|r| r + 2);
    // Normal matrix, right-hand side, sum of squares of the right-hand side, number of places.
    let empty = || (vec![[0.0; 2]; m * m], vec![[0.0; 2]; m], 0.0, 0_usize);
    let scaled = |v: C, w: f64| v.map(|x| x * w);
    let (normal, right, total, count) = (0..n)
        .into_par_iter()
        .filter(|&i| places.is_none_or(|p| p[i]) && inside(i, margin))
        .fold(empty, |mut sum, i| {
            let mut rows = vec![[[0.0; 2]; 3]; m];
            let mut inertia = [[0.0; 2]; 3];
            for (offset, d, h) in &kernel {
                let j = (i as isize + offset) as usize;
                let Some(e) = &strain[j] else { return sum };
                let u = &wave[j];
                // The test field along axis q is the gradient of the bump crossed with q.
                for (q, sum) in inertia.iter_mut().enumerate() {
                    let (a, b) = ((q + 1) % 3, (q + 2) % 3);
                    *sum = cadd(*sum, csub(scaled(u[a], d[b]), scaled(u[b], d[a])));
                }
                let e = [[e[0], e[3], e[4]], [e[3], e[1], e[5]], [e[4], e[5], e[2]]];
                let h = [[h[0], h[3], h[4]], [h[3], h[1], h[5]], [h[4], h[5], h[2]]];
                let product = |a: usize, b: usize| {
                    (0..3).fold([0.0; 2], |s, k| cadd(s, scaled(e[a][k], h[b][k])))
                };
                let t = [0, 1, 2].map(|q| {
                    let (a, b) = ((q + 1) % 3, (q + 2) % 3);
                    csub(product(a, b), product(b, a))
                });
                for (row, f) in rows.iter_mut().zip(fractions) {
                    if f[j] > 0.0 {
                        for q in 0..3 {
                            row[q] = cadd(row[q], scaled(t[q], f[j]));
                        }
                    }
                }
            }
            for (q, y) in inertia.iter().enumerate() {
                for a in 0..m {
                    let left = [rows[a][q][0], -rows[a][q][1]];
                    for b in 0..m {
                        sum.0[a * m + b] = cadd(sum.0[a * m + b], cmul(left, rows[b][q]));
                    }
                    sum.1[a] = cadd(sum.1[a], cmul(left, *y));
                }
                sum.2 += cnorm2(*y);
            }
            sum.3 += 1;
            sum
        })
        .reduce(empty, |mut x, y| {
            x.0.iter_mut().zip(y.0).for_each(|(a, b)| *a = cadd(*a, b));
            x.1.iter_mut().zip(y.1).for_each(|(a, b)| *a = cadd(*a, b));
            (x.0, x.1, x.2 + y.2, x.3 + y.3)
        });
    if count == 0 {
        return bad(
            "no test function lies wholly in the data: lower test_radius_m or widen the mask",
        );
    }
    let Some(g) = solve(normal, right.clone(), m) else {
        return bad("a region is not covered by the test functions, or the wave is zero there");
    };
    // |y - A g|^2 = |y|^2 - Re(g^H A^H y) at the least-squares solution.
    let fitted: f64 = g.iter().zip(&right).map(|(a, b)| a[0] * b[0] + a[1] * b[1]).sum();
    let rho_w2 = spec.density_kg_m3 * (TAU * spec.freq_hz).powi(2);
    Ok(WeakModuli {
        modulus_pa: g.iter().map(|v| v.map(|x| x * rho_w2)).collect(),
        equations: 3 * count,
        relative_residual: ((total - fitted).max(0.0) / total).sqrt(),
    })
}

/// Gaussian elimination with pivoting; nothing for a singular matrix.
fn solve(mut a: Vec<C>, mut b: Vec<C>, m: usize) -> Option<Vec<C>> {
    let largest = (0..m).map(|i| cnorm2(a[i * m + i])).fold(0.0, f64::max);
    for k in 0..m {
        let p = (k..m).max_by(|&i, &j| cnorm2(a[i * m + k]).total_cmp(&cnorm2(a[j * m + k])))?;
        if cnorm2(a[p * m + k]) <= 1e-24 * largest || largest == 0.0 {
            return None;
        }
        (0..m).for_each(|j| a.swap(k * m + j, p * m + j));
        b.swap(k, p);
        for i in k + 1..m {
            let f = cdiv(a[i * m + k], a[k * m + k]);
            for j in k..m {
                a[i * m + j] = csub(a[i * m + j], cmul(f, a[k * m + j]));
            }
            b[i] = csub(b[i], cmul(f, b[k]));
        }
    }
    for k in (0..m).rev() {
        for j in k + 1..m {
            b[k] = csub(b[k], cmul(a[k * m + j], b[j]));
        }
        b[k] = cdiv(b[k], a[k * m + k]);
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Navier3DSpec, solve_navier_3d};

    #[test]
    fn a_small_stiff_rod_reads_its_own_modulus_next_to_softer_gel() {
        let (dims, h, freq_hz) = ([25, 25, 21], 0.002, 70.0);
        let (gel, rod, radius) = (3340.0_f64, 8150.0_f64, 4.5);
        let n: usize = dims.iter().product();
        let k = TAU * freq_hz / (gel / 1000.0).sqrt();
        let at = |i: usize| [i % 25, i / 25 % 25, i / 625].map(|v| v as f64);
        // Part of each voxel in the rod, from 5 x 5 points.
        let part: Vec<f64> = (0..n)
            .map(|i| {
                let points = (0..25).filter(|&s| {
                    let shift = |v: i32| 0.2 * f64::from(v) - 0.4;
                    (at(i)[0] - 12.0 + shift(s % 5)).hypot(at(i)[1] - 12.0 + shift(s / 5)) < radius
                });
                points.count() as f64 / 25.0
            })
            .collect();
        let edge: Vec<[C; 3]> = (0..n)
            .map(|i| {
                let [x, y, z] = at(i).map(|v| (k * h * v).sin_cos());
                [[y.1, -y.0], [0.8 * x.1, -0.8 * x.0], [0.5 * x.1, 0.5 * x.0 + 0.3 * z.1]]
            })
            .collect();
        let sol = solve_navier_3d(&Navier3DSpec {
            dims,
            voxel_m: [h; 3],
            freq_hz,
            density_kg_m3: 1000.0,
            mu_star_pa: part
                .iter()
                .map(|p| 1.0 / ((1.0 - p) / gel + p / rod))
                .map(|g| [g, 0.05 * g])
                .collect(),
            lambda_star_pa: vec![[3e4, 0.0]; n],
            fiber_axis: Vec::new(),
            delta_mu_star_pa: Vec::new(),
            delta_e_star_pa: Vec::new(),
            boundary_u_m: edge,
            tol: 1e-9,
            max_iter: 6000,
        })
        .unwrap();
        assert!(sol.converged, "{:?}", sol.warnings);
        let rest: Vec<f64> = part.iter().map(|p| 1.0 - p).collect();
        let spec = WeakSpec {
            dims,
            voxel_m: [h; 3],
            freq_hz,
            density_kg_m3: 1000.0,
            test_radius_m: 0.011,
        };
        let mut seed = 7_u64;
        let mut draw = |size: f64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963);
            ((seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 12.0_f64.sqrt() * size
        };
        for noise in [0.0, 0.05] {
            let u: Vec<[C; 3]> =
                sol.u_m.iter().map(|v| v.map(|c| c.map(|x| x + draw(noise)))).collect();
            let got =
                region_moduli_weak(&spec, &u, &[rest.clone(), part.clone()], None, None).unwrap();
            println!("noise {noise}: {got:?}");
            let [g, r] = [got.modulus_pa[0], got.modulus_pa[1]];
            assert!((g[0] / gel - 1.0).abs() < 0.03, "gel {g:?}");
            assert!((r[0] / rod - 1.0).abs() < 0.07, "rod {r:?}");
            assert!((g[1] / g[0] - 0.05).abs() < 0.02, "loss {g:?}");
        }
        // A region outside the reach of the test functions, and a radius that does not fit.
        let mut corner = vec![0.0; n];
        corner[0] = 1.0;
        assert!(region_moduli_weak(&spec, &sol.u_m, &[rest, corner], None, None).is_err());
        let wide = WeakSpec { test_radius_m: 0.03, ..spec };
        assert!(region_moduli_weak(&wide, &sol.u_m, &[part], None, None).is_err());
    }
}
