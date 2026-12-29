//! Absorbing edge of the FDTD grids: a convolutional perfectly matched layer (CPML).
//!
//! In the layer every derivative across it is replaced by `d + psi`, with
//! `psi <- b psi + c d` (Roden and Gedney 2000, doi:10.1002/1098-2760(20001205)27:5<334::AID-MOP14>3.0.CO;2-A).
//! That stretches the coordinate and leaves the material alone, so a wave enters at any angle without
//! an echo. A layer that only adds loss does so at normal incidence and in the far field only; around
//! a head at 7T it sits in the near field and took up to 17% off the absorbed power.

use crate::em_fdtd::{C0, EPS0};
use rayon::prelude::*;

/// Frequency shift at the inner side of the layer in units of `omega eps0`, falling to zero at the
/// wall. Without it the near field of a coil comes back: on four cells around a head-sized sphere
/// at 7T B1+ was then 2.4% off, and 0.25% with it. Between 0.9 and 2.4 it stays within 0.4%.
const SHIFT: f64 = 1.2;

/// Memory coefficients of one row of derivatives.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Stretch {
    pub b: f64,
    pub c: f64,
}

/// Coefficients along one axis: `edge` for E, on the cell faces, `half` for H, half a cell further.
#[derive(Clone, Debug)]
pub(crate) struct Profile {
    pub edge: Vec<Stretch>,
    pub half: Vec<Stretch>,
}

impl Profile {
    /// The grid ends in a conducting wall at the first and the last E plane.
    pub fn new(width: &[f64], cells: usize, dt: f64, omega: f64) -> Self {
        let n = width.len();
        let mut out = Self { edge: vec![Stretch::default(); n], half: vec![Stretch::default(); n] };
        if cells == 0 {
            return out;
        }
        let low: f64 = width[..cells].iter().sum();
        // The cell behind the last plane lies outside the walls.
        let high: f64 = width[n - 1 - cells..n - 1].iter().sum();
        let end: f64 = width[..n - 1].iter().sum();
        let at = |x: f64| {
            let (depth, thick) = if x < low { (low - x, low) } else { (x - (end - high), high) };
            if depth <= 1e-9 * thick {
                return Stretch::default();
            }
            let d = (depth / thick).min(1.0);
            // The best grading for a cubic layer, `0.8 (m + 1) / (eta0 dx)` with m = 3.
            let sigma = 3.2 * EPS0 * C0 * cells as f64 / thick * d.powi(3);
            let shift = SHIFT * omega * EPS0 * (1.0 - d);
            let b = (-(sigma + shift) * dt / EPS0).exp();
            Stretch { b, c: sigma * (b - 1.0) / (sigma + shift) }
        };
        let mut x = 0.0;
        for i in 0..n {
            out.edge[i] = at(x);
            if i + 1 < n {
                out.half[i] = at(x + 0.5 * width[i]);
            }
            x += width[i];
        }
        out
    }
}

/// The layer takes at most a third of an axis on each side.
pub(crate) fn fitting(dims: [usize; 3], cells: usize) -> usize {
    dims.iter().fold(cells, |c, n| c.min(n / 3))
}

/// Rows of an axis that lie in the layer, with their coefficients.
type Rows = Vec<(usize, Stretch)>;

fn rows(all: &[Stretch]) -> Rows {
    all.iter().copied().enumerate().filter(|(_, s)| *s != Stretch::default()).collect()
}

/// Memory of one z-plane: two components for each axis.
#[derive(Clone, Default)]
struct Plane {
    x: Vec<[f64; 2]>,
    y: Vec<[f64; 2]>,
    z: Vec<[f64; 2]>,
}

/// The layer around one grid. `half` serves the H update, `edge` the E update.
pub(crate) struct Cpml {
    dims: [usize; 3],
    /// One over the cell widths, and over the distances between cell centres.
    inv: [Vec<f64>; 3],
    inv_dual: [Vec<f64>; 3],
    half: Side,
    edge: Side,
}

struct Side {
    x: Rows,
    y: Rows,
    z: Vec<Stretch>,
    planes: Vec<Plane>,
}

impl Side {
    fn new([nx, ny, nz]: [usize; 3], [x, y, z]: [&[Stretch]; 3]) -> Self {
        let (x, y) = (rows(x), rows(y));
        let plane = |iz: usize| Plane {
            x: vec![[0.0; 2]; x.len() * ny],
            y: vec![[0.0; 2]; y.len() * nx],
            z: vec![[0.0; 2]; if z[iz] == Stretch::default() { 0 } else { nx * ny }],
        };
        Self { planes: (0..nz).map(plane).collect(), z: z.to_vec(), x, y }
    }

    fn is_empty(&self) -> bool {
        self.x.is_empty() && self.y.is_empty() && self.z.iter().all(|s| *s == Stretch::default())
    }
}

/// `psi <- b psi + c d`; returns what has to be added to the derivative `d`.
#[inline(always)]
fn step(psi: &mut f64, s: Stretch, d: f64) -> f64 {
    *psi = s.b * *psi + s.c * d;
    *psi
}

type Fields<'a> = [&'a mut [f64]; 3];

impl Cpml {
    /// `cells` layers on each face of a grid with these cell widths, at most a third of an axis.
    pub fn new(width: [&[f64]; 3], cells: usize, dt: f64, omega: f64) -> Self {
        let dims = width.map(<[f64]>::len);
        let cells = fitting(dims, cells);
        let inv = width.map(|w| w.iter().map(|d| 1.0 / d).collect());
        let inv_dual = width.map(|w| {
            let behind = |i: usize| if i == 0 { w[0] } else { w[i - 1] };
            (0..w.len()).map(|i| 2.0 / (behind(i) + w[i])).collect()
        });
        let p = width.map(|w| Profile::new(w, cells, dt, omega));
        let side = |f: fn(&Profile) -> &[Stretch]| Side::new(dims, [f(&p[0]), f(&p[1]), f(&p[2])]);
        Self { dims, inv, inv_dual, half: side(|p| &p.half), edge: side(|p| &p.edge) }
    }

    /// Add the memory to H, right after its plain update with `db = dt / mu0`.
    pub fn after_h(&mut self, h: Fields<'_>, e: [&[f64]; 3], db: f64) {
        let [nx, ny, nz] = self.dims;
        let area = nx * ny;
        let (side, inv) = (&mut self.half, &self.inv);
        if side.is_empty() {
            return;
        }
        let (xs, ys, zs) = (&side.x, &side.y, &side.z);
        let [hx, hy, hz] = h;
        side.planes
            .par_iter_mut()
            .zip(hx.par_chunks_mut(area))
            .zip(hy.par_chunks_mut(area))
            .zip(hz.par_chunks_mut(area))
            .enumerate()
            .for_each(|(iz, (((m, hx), hy), hz))| {
                let base = iz * area;
                let mut mem = m.x.iter_mut();
                for iy in 0..ny {
                    for (&(ix, s), psi) in xs.iter().zip(&mut mem) {
                        let i = iy * nx + ix;
                        let g = base + i;
                        let dz = step(&mut psi[0], s, (e[2][g + 1] - e[2][g]) * inv[0][ix]);
                        let dy = step(&mut psi[1], s, (e[1][g + 1] - e[1][g]) * inv[0][ix]);
                        hy[i] += db * dz;
                        hz[i] -= db * dy;
                    }
                }
                let mut mem = m.y.iter_mut();
                for &(iy, s) in ys {
                    for (ix, psi) in (0..nx).zip(&mut mem) {
                        let i = iy * nx + ix;
                        let g = base + i;
                        let dz = step(&mut psi[0], s, (e[2][g + nx] - e[2][g]) * inv[1][iy]);
                        let dx = step(&mut psi[1], s, (e[0][g + nx] - e[0][g]) * inv[1][iy]);
                        hx[i] -= db * dz;
                        hz[i] += db * dx;
                    }
                }
                debug_assert!(m.z.is_empty() || iz + 1 < nz);
                for (i, psi) in m.z.iter_mut().enumerate() {
                    let g = base + i;
                    let dy = step(&mut psi[0], zs[iz], (e[1][g + area] - e[1][g]) * inv[2][iz]);
                    let dx = step(&mut psi[1], zs[iz], (e[0][g + area] - e[0][g]) * inv[2][iz]);
                    hx[i] += db * dy;
                    hy[i] -= db * dx;
                }
            });
    }

    /// Add the memory to E, right after its plain update. The walls stay at zero.
    pub fn after_e(&mut self, e: Fields<'_>, h: [&[f64]; 3], cb: [&[f64]; 3]) {
        let [nx, ny, nz] = self.dims;
        let area = nx * ny;
        let (side, inv) = (&mut self.edge, &self.inv_dual);
        if side.is_empty() {
            return;
        }
        let (xs, ys, zs) = (&side.x, &side.y, &side.z);
        let inside = |i: usize, n: usize| i > 0 && i + 1 < n;
        let [ex, ey, ez] = e;
        side.planes
            .par_iter_mut()
            .zip(ex.par_chunks_mut(area))
            .zip(ey.par_chunks_mut(area))
            .zip(ez.par_chunks_mut(area))
            .enumerate()
            .filter(|(iz, _)| inside(*iz, nz))
            .for_each(|(iz, (((m, ex), ey), ez))| {
                let base = iz * area;
                for iy in 1..ny - 1 {
                    let mem = &mut m.x[iy * xs.len()..][..xs.len()];
                    for (&(ix, s), psi) in xs.iter().zip(mem).filter(|((ix, _), _)| inside(*ix, nx))
                    {
                        let i = iy * nx + ix;
                        let g = base + i;
                        let dz = step(&mut psi[0], s, (h[2][g] - h[2][g - 1]) * inv[0][ix]);
                        let dy = step(&mut psi[1], s, (h[1][g] - h[1][g - 1]) * inv[0][ix]);
                        ey[i] -= cb[1][g] * dz;
                        ez[i] += cb[2][g] * dy;
                    }
                }
                for (&(iy, s), mem) in
                    ys.iter().zip(m.y.chunks_mut(nx)).filter(|((iy, _), _)| inside(*iy, ny))
                {
                    for (ix, psi) in mem.iter_mut().enumerate().take(nx - 1).skip(1) {
                        let i = iy * nx + ix;
                        let g = base + i;
                        let dz = step(&mut psi[0], s, (h[2][g] - h[2][g - nx]) * inv[1][iy]);
                        let dx = step(&mut psi[1], s, (h[0][g] - h[0][g - nx]) * inv[1][iy]);
                        ex[i] += cb[0][g] * dz;
                        ez[i] -= cb[2][g] * dx;
                    }
                }
                if m.z.is_empty() {
                    return;
                }
                for iy in 1..ny - 1 {
                    for ix in 1..nx - 1 {
                        let i = iy * nx + ix;
                        let g = base + i;
                        let psi = &mut m.z[i];
                        let dy = step(&mut psi[0], zs[iz], (h[1][g] - h[1][g - area]) * inv[2][iz]);
                        let dx = step(&mut psi[1], zs[iz], (h[0][g] - h[0][g - area]) * inv[2][iz]);
                        ex[i] -= cb[0][g] * dy;
                        ey[i] += cb[1][g] * dx;
                    }
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_ends_of_the_layer_are_alike_and_the_inside_is_free() {
        let width = [0.01; 20];
        let p = Profile::new(&width, 4, 1e-11, 1.87e9);
        for i in 0..20 {
            let (edge, half) = (p.edge[i] != Stretch::default(), p.half[i] != Stretch::default());
            assert_eq!(edge, !(4..=15).contains(&i), "{i}");
            assert_eq!(half, i < 4 || (15..19).contains(&i), "{i}");
        }
        for i in 0..4 {
            assert!((p.edge[i].c - p.edge[19 - i].c).abs() < 1e-12);
            assert!((p.half[i].c - p.half[18 - i].c).abs() < 1e-12);
        }
        assert_eq!(Profile::new(&width, 0, 1e-11, 1.87e9).edge, [Stretch::default(); 20]);
    }
    /// A head-sized sphere in a ring of eight coil elements at 7T, on 12 mm cells. Compare a tight
    /// grid with four absorbing cells to one that ends 13 cells further out. The layer that only
    /// added loss gave 13.2% less SAR in the sphere here, and B1+ was 9.7% off.
    #[test]
    fn a_tight_grid_gives_the_fields_of_a_wide_one() {
        use crate::em_fdtd::{CurrentSource, EmGrid, FdtdConfig, simulate_em_fdtd};
        const DX: f64 = 0.012;
        let run = |half: usize, pml_cells: usize| {
            let grid = EmGrid::dielectric_sphere([2 * half + 1; 3], DX, 0.09, 52.0, 0.55, 1040.0);
            let mut sources = Vec::new();
            for k in 0..8 {
                let phase_rad = f64::from(k) * std::f64::consts::FRAC_PI_4;
                let at = |v: f64| (half as f64 + 10.0 * v).round() as usize;
                for z in 0..8 {
                    sources.push(CurrentSource {
                        cell: [at(phase_rad.cos()), at(phase_rad.sin()), half + z - 4],
                        axis: 2,
                        amplitude_a_m2: 1e4,
                        phase_rad,
                    });
                }
            }
            let cfg = FdtdConfig { pml_cells, n_steps: 700, ..Default::default() };
            let out = simulate_em_fdtd(&grid, &sources, cfg).unwrap();
            let inside = grid.rho_kg_m3.iter().zip(&out.b1_plus_t).filter(|(r, _)| **r > 0.0);
            let b1: Vec<[f64; 2]> = inside.map(|(_, b)| *b).collect();
            (b1, out.whole_body_sar_w_kg, out.peak_sar_10g_w_kg)
        };
        let ((tight, sar, peak), (wide, sar_wide, peak_wide)) =
            rayon::join(|| run(16, 4), || run(29, 8));
        let size = |b: &[f64; 2]| b[0].hypot(b[1]);
        let off: f64 =
            tight.iter().zip(&wide).map(|(a, b)| size(&[a[0] - b[0], a[1] - b[1]]).powi(2)).sum();
        let all: f64 = wide.iter().map(|b| size(b).powi(2)).sum();
        println!("{} {} {}", (off / all).sqrt(), sar / sar_wide - 1.0, peak / peak_wide - 1.0);
        assert!((off / all).sqrt() < 0.01);
        assert!((sar / sar_wide - 1.0).abs() < 0.01);
        assert!((peak / peak_wide - 1.0).abs() < 0.01);
    }
}
