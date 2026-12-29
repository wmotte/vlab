//! Wharton & Bowtell (2012) hollow-cylinder myelin susceptibility fields,
//! spherical susceptibility dipoles, and Lorentz-cavity periodic summation.
//!
//! The dipole sum over an infinite lattice depends on the order of summation. A growing circle or
//! sphere around the point itself is the order that belongs to the Lorentz cavity.
//!
//! Reference: Wharton & Bowtell, PNAS 109(45):18559-18564 (2012), Table 1.
//! Signs match `vlab::bloch`.

use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{cross3, dot3, scale3, sub3};

use super::McSettings;
use super::geometry::{CylRegion, PreparedCylinder, periodic_delta_wrapped};

/// Maximum number of exact periodic cylinder-image pairs before switching far images to a
/// precomputed periodic 2D bilinear field grid.
const EXACT_IMAGE_PAIR_LIMIT: usize = 256;
/// Points of the precomputed periodic far-field 2D grid along the short side of the cell.
const FAR_GRID_N: usize = 64;
/// Most points along the long side.
const FAR_GRID_MAX: usize = 1024;
/// Largest number of cylinder-image pairs behind each point of the far-field grid.
const MAX_IMAGE_PAIRS: f64 = 250_000.0;
/// Intervals per axis of the grid with the field of all but the nearest sphere.
const SPHERE_GRID_N: usize = 40;
/// The lattice sum of spheres runs over a ball whose weight falls smoothly from 1 to 0 between
/// these radii, in lattice spacings. A sharp edge would need a far larger ball.
const SPHERE_TAPER: [f64; 2] = [2.0, 6.0];
/// Largest number of sphere images summed at every step.
const MAX_SPHERE_IMAGES: usize = 4096;
/// Cylinders per block of the vectorised sum.
const WIDTH: usize = 4;

/// Precomputed Wharton-Bowtell (2012) hollow-cylinder myelin susceptibility parameters.
#[derive(Clone, Copy)]
pub(super) struct MyelinDipole {
    pub(super) active: bool,
    pub(super) ext_active: bool,
    pub(super) int_coeff_rad_s: f64,
    pub(super) ext_coeff_rad_s: f64,
    pub(super) sheath_const_rad_s: f64,
    pub(super) sheath_c1_rad_s: f64,
    pub(super) sheath_c2_rad_s: f64,
    pub(super) sheath_ln_rad_s: f64,
    pub(super) b0_proj_uv: [f64; 2],
}

impl MyelinDipole {
    pub(super) fn new(
        u: [f64; 3],
        v: [f64; 3],
        w: [f64; 3],
        settings: &McSettings,
    ) -> Result<Self, Error> {
        let chi_i = settings.myelin_chi_iso_ppm;
        let chi_a = settings.myelin_chi_aniso_ppm;
        let shift = settings.myelin_shift_ppm;
        let active = chi_i.abs() > 0.0 || chi_a.abs() > 0.0 || shift.abs() > 0.0;
        if !active {
            return Ok(Self {
                active: false,
                ext_active: false,
                int_coeff_rad_s: 0.0,
                ext_coeff_rad_s: 0.0,
                sheath_const_rad_s: 0.0,
                sheath_c1_rad_s: 0.0,
                sheath_c2_rad_s: 0.0,
                sheath_ln_rad_s: 0.0,
                b0_proj_uv: [1.0, 0.0],
            });
        }
        if !settings.b0_dir.iter().all(|c| c.is_finite()) {
            return Err(Kind::Usage.error("b0_dir must be finite"));
        }
        let bn = dot3(settings.b0_dir, settings.b0_dir).sqrt();
        if bn < 1e-12 {
            return Err(Kind::Usage.error("b0_dir must be non-zero"));
        }
        let bhat = scale3(settings.b0_dir, 1.0 / bn);
        let cos_th = dot3(bhat, w).clamp(-1.0, 1.0);
        let cos2_th = cos_th * cos_th;
        let sin2_th = (1.0 - cos2_th).max(0.0);
        let pu = dot3(bhat, u);
        let pv = dot3(bhat, v);
        let pn = pu.hypot(pv);
        let b0_proj_uv = if pn > 1e-12 { [pu / pn, pv / pn] } else { [1.0, 0.0] };
        let omega0_ppm = TAU * settings.nucleus.gamma_hz_per_t()? * settings.field_t * 1e-6;
        let ext_coeff_rad_s = omega0_ppm * sin2_th * (0.5 * chi_i + 0.125 * chi_a);
        Ok(Self {
            active: true,
            ext_active: ext_coeff_rad_s.abs() > 0.0,
            int_coeff_rad_s: omega0_ppm * sin2_th * (0.75 * chi_a),
            ext_coeff_rad_s,
            sheath_const_rad_s: omega0_ppm
                * (shift
                    + 0.5 * chi_i * (cos2_th - 1.0 / 3.0)
                    + chi_a * (-5.0 / 12.0 * sin2_th - cos2_th / 6.0)),
            sheath_c1_rad_s: omega0_ppm * (-0.125 * chi_a * sin2_th),
            sheath_c2_rad_s: omega0_ppm * ((-0.5 * chi_i - 0.125 * chi_a) * sin2_th),
            sheath_ln_rad_s: omega0_ppm * (0.75 * chi_a * sin2_th),
            b0_proj_uv,
        })
    }

    /// Exact Wharton & Bowtell (2012) Table 1 self-field inside a cylinder's myelin sheath
    /// (`r_in <= r <= r_wall`) given relative offset `(dx, dy)` from the cylinder center.
    #[inline(always)]
    pub(super) fn sheath_self_omega(&self, dx: f64, dy: f64, r_in_sq: f64, r_wall_sq: f64) -> f64 {
        let r2 = (dx * dx + dy * dy).max(r_in_sq);
        let u = r_in_sq / r2;
        let [bu, bv] = self.b0_proj_uv;
        let proj = dx * bu + dy * bv;
        let cos2phi = 2.0 * (proj * proj) / r2 - 1.0;
        let ln_term =
            if self.sheath_ln_rad_s != 0.0 { 0.5 * (r_wall_sq / r2).max(1.0).ln() } else { 0.0 };
        self.sheath_const_rad_s
            + (self.sheath_c1_rad_s + self.sheath_c2_rad_s * u) * cos2phi
            + self.sheath_ln_rad_s * ln_term
    }

    /// External dipole shift of one hollow cylinder at displacement `(dx, dy)` (`r2 >= r_wall_sq`).
    #[inline(always)]
    pub(super) fn ext_dipole(&self, dx: f64, dy: f64, r2: f64, area_diff: f64) -> f64 {
        let [bu, bv] = self.b0_proj_uv;
        let proj = dx * bu + dy * bv;
        let cos2phi = 2.0 * (proj * proj) / r2 - 1.0;
        self.ext_coeff_rad_s * (area_diff / r2) * cos2phi
    }

    /// External dipole shift, per unit of sheath area, of all images of a cylinder but the nearest
    /// one at offset `d`, summed over a rectangular lattice within a growing circle.
    ///
    /// With `z = dx + i dy` one cylinder gives `Re(b^2 / z^2)`, where `b` is the direction of B0.
    /// A row of images with period `p` sums to `(pi / p)^2 / sin^2(pi z / p)`, which falls off as
    /// `exp(-2 pi |dy| / p)`. Rows first leaves the strip next to the point out of balance: it adds
    /// `pi` per unit cell to the circular sum.
    fn far_lattice(&self, d: [f64; 2], box_size: [f64; 2]) -> f64 {
        // Rows run along the short side, for which few are needed.
        let short = usize::from(box_size[1] < box_size[0]);
        let (row, gap) = (box_size[short], box_size[1 - short]);
        let (x, y) = (d[short], d[1 - short]);
        let (bx, by) = (self.b0_proj_uv[short], self.b0_proj_uv[1 - short]);
        let (mut re, mut im) = (-PI / (row * gap), 0.0_f64);
        let scale = PI / row;
        for m in -4..=4_i32 {
            let (a, b) = (scale * x, scale * (y + f64::from(m) * gap));
            // Below 1e-16 of the nearest row, and before cosh overflows.
            if b.abs() > 20.0 {
                continue;
            }
            // 1 / sin^2(a + i b) = 2 / (1 - cos(2a + 2ib))
            let (s, c) = (2.0 * a).sin_cos();
            let (u, v) = (1.0 - c * (2.0 * b).cosh(), s * (2.0 * b).sinh());
            let norm = u * u + v * v;
            if m == 0 && a.hypot(b) < 0.05 {
                // 1/sin^2 z - 1/z^2 = 1/3 + z^2/15 + ...: no difference of two large numbers.
                re += scale * scale * (1.0 / 3.0 + (a * a - b * b) / 15.0);
                im += scale * scale * (2.0 * a * b / 15.0);
                continue;
            }
            re += scale * scale * 2.0 * u / norm;
            im -= scale * scale * 2.0 * v / norm;
            if m == 0 {
                let r2 = x * x + y * y;
                re -= (x * x - y * y) / (r2 * r2);
                im += 2.0 * x * y / (r2 * r2);
            }
        }
        // b^2 = (bx + i by)^2; both axes swap together, which mirrors the plane and leaves the
        // real part of the product as it is.
        self.ext_coeff_rad_s * ((bx * bx - by * by) * re - 2.0 * bx * by * im)
    }
}

/// Up to `WIDTH` myelinated cylinders side by side; unused places have no area.
#[derive(Clone, Copy)]
struct SheathBlock {
    cx: [f64; WIDTH],
    cy: [f64; WIDTH],
    r_wall_sq: [f64; WIDTH],
    area: [f64; WIDTH],
}

/// Field of all myelin sheaths in a periodic 2D cell outside the sheath that holds the walker.
///
/// Every cylinder counts at its nearest image, with a weight that falls smoothly to 0 at half the
/// short side of the cell. The grid holds the rest: the other images and what the weight leaves
/// out. It has no jump where another image becomes the nearest. Without a Lorentz radius the grid
/// comes from the closed form of the infinite lattice sum.
///
/// With one, for small cylinder-image counts (`<= EXACT_IMAGE_PAIR_LIMIT`), all periodic images within
/// `lorentz_radius` are summed analytically on the fly. For denser packings, non-local periodic
/// images outside the minimum-image neighborhood are precomputed on a smooth periodic bilinear
/// grid so per-step evaluation remains `O(1)`.
pub(super) struct SheathField {
    blocks: Vec<SheathBlock>,
    /// Squared Lorentz radius; infinite without one.
    radius_sq: f64,
    /// Periodic image shifts `(ox, oy)` for direct exact summation (always empty if `far_grid` is used).
    exact_images: Vec<[f64; 2]>,
    /// Precomputed smooth far field over `[0, Lx) x [0, Ly)`.
    far_grid: Option<FarGrid>,
    /// One over the squared distance at which the weight of the nearest image reaches 0.
    inv_near_sq: f64,
}

struct FarGrid {
    size: [usize; 2],
    values: Vec<f64>,
}

/// Part of the nearest image at squared distance `r2` that the grid holds.
#[inline(always)]
fn grid_share(r2: f64, inv_near_sq: f64) -> f64 {
    let u = (r2 * inv_near_sq).min(1.0);
    u * u * (3.0 - 2.0 * u)
}

/// `field(cylinder, nearest offset)` summed over the cylinders at every point of the far grid. The
/// points lie equally close along both sides of the cell.
fn far_grid(
    sheathed: &[&PreparedCylinder],
    box_size: [f64; 2],
    field: impl Fn(&PreparedCylinder, [f64; 2]) -> f64 + Sync,
) -> FarGrid {
    let short = box_size[0].min(box_size[1]);
    let [nx, ny] =
        box_size.map(|l| ((l / short * FAR_GRID_N as f64).ceil() as usize).min(FAR_GRID_MAX));
    let values = (0..nx * ny)
        .into_par_iter()
        .map(|idx| {
            let wx = ((idx % nx) as f64 / nx as f64) * box_size[0];
            let wy = ((idx / nx) as f64 / ny as f64) * box_size[1];
            sheathed
                .iter()
                .map(|c| {
                    let (dx, dy) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, box_size);
                    field(c, [dx, dy])
                })
                .sum()
        })
        .collect();
    FarGrid { size: [nx, ny], values }
}

impl SheathField {
    pub(super) fn build(
        cyls: &[PreparedCylinder],
        box_size: [f64; 2],
        dipole: MyelinDipole,
        lorentz_radius_m: Option<f64>,
    ) -> Result<Self, Error> {
        let sheathed: Vec<&PreparedCylinder> = cyls.iter().filter(|c| c.has_sheath).collect();
        let blocks = sheathed
            .chunks(WIDTH)
            .map(|chunk| {
                let at = |f: fn(&PreparedCylinder) -> f64, rest: f64| {
                    std::array::from_fn(|l| chunk.get(l).map_or(rest, |c| f(c)))
                };
                SheathBlock {
                    cx: at(|c| c.cx, 0.0),
                    cy: at(|c| c.cy, 0.0),
                    r_wall_sq: at(|c| c.r_wall_sq, f64::INFINITY),
                    area: at(|c| c.area_diff, 0.0),
                }
            })
            .collect();
        let inv_near_sq = (0.5 * box_size[0].min(box_size[1])).powi(-2);
        let near = |radius_sq| Self {
            blocks,
            radius_sq,
            exact_images: Vec::new(),
            far_grid: None,
            inv_near_sq,
        };
        // What the weight of the nearest image leaves to the grid, also inside the wall.
        let rest_of_nearest = |c: &PreparedCylinder, [dx, dy]: [f64; 2]| {
            let r2 = dx * dx + dy * dy;
            if r2 > 0.0 {
                dipole.ext_dipole(dx, dy, r2, c.area_diff) * grid_share(r2, inv_near_sq)
            } else {
                0.0
            }
        };
        let Some(r_l) = lorentz_radius_m else {
            if !dipole.ext_active || sheathed.is_empty() {
                return Ok(near(f64::INFINITY));
            }
            let grid = far_grid(&sheathed, box_size, |c, d| {
                dipole.far_lattice(d, box_size) * c.area_diff + rest_of_nearest(c, d)
            });
            return Ok(Self { far_grid: Some(grid), ..near(f64::INFINITY) });
        };
        if !r_l.is_finite() || r_l <= 0.0 {
            return Err(Kind::Usage.error("lorentz_radius_m must be finite and > 0"));
        }
        let r_l_sq = r_l * r_l;
        if !dipole.ext_active || sheathed.is_empty() {
            return Ok(near(r_l_sq));
        }
        let max_diag = 0.5 * box_size[0].hypot(box_size[1]);
        let reach = r_l + max_diag;
        let rings = [(r_l / box_size[0]).ceil() + 1.0, (r_l / box_size[1]).ceil() + 1.0];
        let pairs = sheathed.len() as f64 * PI * reach * reach / (box_size[0] * box_size[1]);
        if pairs > MAX_IMAGE_PAIRS || rings[0] * rings[1] > MAX_IMAGE_PAIRS {
            return Err(Kind::Refused.error(format!(
                "lorentz_radius_m {r_l:.3e} covers about {pairs:.0} cylinder images \
                 (limit {MAX_IMAGE_PAIRS:.0}); use a smaller radius"
            )));
        }
        let (nx_ring, ny_ring) = (rings[0] as i32, rings[1] as i32);
        let mut images = Vec::new();
        for iy in -ny_ring..=ny_ring {
            for ix in -nx_ring..=nx_ring {
                let ox = ix as f64 * box_size[0];
                let oy = iy as f64 * box_size[1];
                if ox.hypot(oy) <= reach {
                    images.push([ox, oy]);
                }
            }
        }
        if sheathed.len().saturating_mul(images.len()) <= EXACT_IMAGE_PAIR_LIMIT {
            return Ok(Self { exact_images: images, ..near(r_l_sq) });
        }
        // Dense packing: all but the nearest images go to the grid.
        let far_images: Vec<[f64; 2]> =
            images.into_iter().filter(|&[ox, oy]| ox != 0.0 || oy != 0.0).collect();
        let grid = far_grid(&sheathed, box_size, |c, [dx0, dy0]| {
            let inside = dx0 * dx0 + dy0 * dy0 <= r_l_sq;
            let mut sum = if inside { rest_of_nearest(c, [dx0, dy0]) } else { 0.0 };
            for &[ox, oy] in &far_images {
                let dx = dx0 + ox;
                let dy = dy0 + oy;
                let r2 = dx * dx + dy * dy;
                if r2 >= c.r_wall_sq && r2 <= r_l_sq {
                    sum += dipole.ext_dipole(dx, dy, r2, c.area_diff);
                }
            }
            sum
        });
        Ok(Self { far_grid: Some(grid), ..near(r_l_sq) })
    }

    /// Weighted dipole sum over the nearest image of every sheath that lies outside its wall and
    /// within the Lorentz radius.
    #[inline]
    fn nearest_images(&self, wx: f64, wy: f64, box_size: [f64; 2], dipole: &MyelinDipole) -> f64 {
        let [bu, bv] = dipole.b0_proj_uv;
        let [lx, ly] = box_size;
        let (hx, hy) = (0.5 * lx, 0.5 * ly);
        let wrap =
            |d: f64, h: f64, l: f64| d - if d > h { l } else { 0.0 } + if d < -h { l } else { 0.0 };
        let mut sum = [0.0_f64; WIDTH];
        for b in &self.blocks {
            for l in 0..WIDTH {
                let dx = wrap(wx - b.cx[l], hx, lx);
                let dy = wrap(wy - b.cy[l], hy, ly);
                let r2 = dx * dx + dy * dy;
                let proj = dx * bu + dy * bv;
                let term = b.area[l] * (2.0 * proj * proj - r2) / (r2 * r2);
                let seen = (r2 >= b.r_wall_sq[l]) & (r2 <= self.radius_sq);
                let weight = 1.0 - grid_share(r2, self.inv_near_sq);
                sum[l] += if seen { term * weight } else { 0.0 };
            }
        }
        dipole.ext_coeff_rad_s * sum.iter().sum::<f64>()
    }

    #[inline(always)]
    fn sample_far_grid(&self, wx: f64, wy: f64, box_size: [f64; 2]) -> f64 {
        let Some(FarGrid { size: [nx, ny], values }) = &self.far_grid else { return 0.0 };
        let (nx, ny) = (*nx, *ny);
        let fx = (wx / box_size[0]) * nx as f64;
        let fy = (wy / box_size[1]) * ny as f64;
        let x0 = (fx.floor() as isize).rem_euclid(nx as isize) as usize;
        let y0 = (fy.floor() as isize).rem_euclid(ny as isize) as usize;
        let x1 = (x0 + 1) % nx;
        let y1 = (y0 + 1) % ny;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let v00 = values[y0 * nx + x0];
        let v10 = values[y0 * nx + x1];
        let v01 = values[y1 * nx + x0];
        let v11 = values[y1 * nx + x1];
        let a = v00 + tx * (v10 - v00);
        let b = v01 + tx * (v11 - v01);
        a + ty * (b - a)
    }

    /// Export near-field image shifts and optional periodic bilinear far-field grid for Metal GPU.
    /// Guarantees `images[0] == [0.0, 0.0]` so the GPU kernel can skip the self-cylinder image cleanly.
    pub(super) fn export_gpu(&self) -> (Vec<[f32; 2]>, Vec<f32>, usize, usize, f32, f32) {
        let lorentz_r2 = if self.radius_sq.is_finite() { self.radius_sq as f32 } else { 0.0 };
        if let Some(fg) = &self.far_grid {
            let vals: Vec<f32> = fg.values.iter().map(|&v| v as f32).collect();
            (
                vec![[0.0_f32, 0.0_f32]],
                vals,
                fg.size[0],
                fg.size[1],
                self.inv_near_sq as f32,
                lorentz_r2,
            )
        } else {
            // Put [0, 0] at index 0, followed by all remaining exact images.
            let mut imgs = Vec::with_capacity(self.exact_images.len().max(1));
            imgs.push([0.0_f32, 0.0_f32]);
            for &[ox, oy] in &self.exact_images {
                if ox != 0.0 || oy != 0.0 {
                    imgs.push([ox as f32, oy as f32]);
                }
            }
            (imgs, Vec::new(), 0, 0, 0.0, lorentz_r2)
        }
    }
}

/// Exact Wharton & Bowtell (2012) hollow-cylinder myelin susceptibility frequency shift `dw` (rad/s)
/// across intra-axonal, myelin sheath, and extra-axonal compartments, with optional Lorentz-cavity
/// periodic summation. Expects `(wx, wy)` already wrapped into `[0, box_size)`.
#[inline]
pub(super) fn myelin_dipole_omega(
    pos: [f64; 2],
    comp: CylRegion,
    cyls: &[PreparedCylinder],
    box_size: [f64; 2],
    dipole: MyelinDipole,
    field: &SheathField,
) -> f64 {
    let [wx, wy] = pos;
    let mut omega = 0.0_f64;
    let self_idx = match comp {
        CylRegion::Intra(idx) => {
            let c = cyls[idx];
            if c.has_sheath {
                omega += dipole.int_coeff_rad_s * c.ln_ratio;
            }
            Some(idx)
        }
        CylRegion::Myelin(idx) => {
            let c = cyls[idx];
            let (dx, dy) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, box_size);
            omega += dipole.sheath_self_omega(dx, dy, c.r_in_sq, c.r_wall_sq);
            Some(idx)
        }
        CylRegion::Extra => None,
    };

    if !dipole.ext_active {
        return omega;
    }

    if !field.exact_images.is_empty() {
        let r_l_sq = field.radius_sq;
        for (idx, c) in cyls.iter().enumerate() {
            if !c.has_sheath {
                continue;
            }
            let (dx0, dy0) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, box_size);
            for &[ox, oy] in &field.exact_images {
                if self_idx == Some(idx) && ox == 0.0 && oy == 0.0 {
                    continue;
                }
                let dx = dx0 + ox;
                let dy = dy0 + oy;
                let r2 = dx * dx + dy * dy;
                if r2 >= c.r_wall_sq && r2 <= r_l_sq {
                    omega += dipole.ext_dipole(dx, dy, r2, c.area_diff);
                }
            }
        }
        return omega;
    }

    omega += field.nearest_images(wx, wy, box_size, &dipole);
    // The own sheath is in the self term. The grid holds a part of it, and the sum the rest for a
    // point just past its wall.
    if let Some(c) = self_idx.map(|i| &cyls[i])
        && c.has_sheath
    {
        let (dx, dy) = periodic_delta_wrapped(wx, wy, c.cx, c.cy, box_size);
        let r2 = dx * dx + dy * dy;
        if r2 > 0.0 && r2 <= field.radius_sq {
            let share = if r2 >= c.r_wall_sq { 1.0 } else { grid_share(r2, field.inv_near_sq) };
            omega -= dipole.ext_dipole(dx, dy, r2, c.area_diff) * share;
        }
    }
    omega + field.sample_far_grid(wx, wy, box_size)
}

/// Direction of the main field, and the shift (rad/s) at the equator of a sphere with its sign
/// turned: `omega0 * chi / 3`.
pub(super) fn sphere_dipole_strength(settings: &McSettings) -> Result<([f64; 3], f64), Error> {
    if !settings.sphere_chi_ppm.is_finite() {
        return Err(Kind::Usage.error("sphere_chi_ppm must be finite"));
    }
    if !settings.b0_dir.iter().all(|c| c.is_finite()) {
        return Err(Kind::Usage.error("b0_dir must be finite"));
    }
    let bn = dot3(settings.b0_dir, settings.b0_dir).sqrt();
    if bn < 1e-12 {
        return Err(Kind::Usage.error("b0_dir must be non-zero"));
    }
    let omega0_ppm = TAU * settings.nucleus.gamma_hz_per_t()? * settings.field_t * 1e-6;
    Ok((scale3(settings.b0_dir, 1.0 / bn), omega0_ppm * (settings.sphere_chi_ppm / 3.0)))
}

/// Spherical magnetic susceptibility dipole field (`dw = omega0 * (chi / 3) * (R / r)^3 * (3 cos^2 th - 1)`).
pub(super) struct SphereDipole {
    pub(super) active: bool,
    coeff_rad_s: f64,
    r_cubed: f64,
    r_sq: f64,
    bhat: [f64; 3],
    lorentz_sq: f64,
    images: Vec<[f64; 3]>,
    /// Without a Lorentz radius: the lattice spacing and the field of all but the nearest sphere
    /// (rad/s) on `SPHERE_GRID_N + 1` points per axis of the cell around it.
    far: Option<(f64, Vec<f64>)>,
}

impl SphereDipole {
    pub(super) fn new(
        radius: f64,
        spacing: Option<f64>,
        settings: &McSettings,
    ) -> Result<Self, Error> {
        if !settings.sphere_chi_ppm.is_finite() {
            return Err(Kind::Usage.error("sphere_chi_ppm must be finite"));
        }
        if settings.sphere_chi_ppm == 0.0 {
            return Ok(Self {
                active: false,
                coeff_rad_s: 0.0,
                r_cubed: 0.0,
                r_sq: radius * radius,
                bhat: [0.0, 0.0, 1.0],
                lorentz_sq: 0.0,
                images: Vec::new(),
                far: None,
            });
        }
        let (bhat, coeff_rad_s) = sphere_dipole_strength(settings)?;
        let mut images = vec![[0.0; 3]];
        let lorentz_sq = if let (Some(sp), Some(r_l)) = (spacing, settings.lorentz_radius_m) {
            if !r_l.is_finite() || r_l <= 0.0 {
                return Err(Kind::Usage.error("lorentz_radius_m must be finite and > 0"));
            }
            let rings = (r_l / sp).ceil() + 1.0;
            // A sphere of `rings` lattice steps holds more than twice `rings` cubed images.
            if 2.0 * (rings - 1.0).powi(3) > MAX_SPHERE_IMAGES as f64 {
                return Err(Kind::Refused.error(format!(
                    "lorentz_radius_m {r_l:.3e} covers too many sphere images \
                     (limit {MAX_SPHERE_IMAGES}); use a smaller radius"
                )));
            }
            let n = rings as i32;
            images.clear();
            let reach = r_l + 0.87 * sp;
            for iz in -n..=n {
                for iy in -n..=n {
                    for ix in -n..=n {
                        let o = [ix as f64 * sp, iy as f64 * sp, iz as f64 * sp];
                        if dot3(o, o).sqrt() <= reach {
                            images.push(o);
                        }
                    }
                }
            }
            r_l * r_l
        } else {
            f64::INFINITY
        };
        let r_cubed = radius * radius * radius;
        let far = spacing
            .filter(|_| settings.lorentz_radius_m.is_none())
            .map(|sp| (sp, far_spheres(bhat, coeff_rad_s * r_cubed / (sp * sp * sp))));
        Ok(Self {
            active: true,
            coeff_rad_s,
            r_cubed,
            r_sq: radius * radius,
            bhat,
            lorentz_sq,
            images,
            far,
        })
    }

    /// Frequency shift (rad/s) at minimum-image offset `rw` from the nearest sphere center.
    #[inline]
    pub(super) fn omega(&self, rw: [f64; 3], inside: bool) -> f64 {
        if !self.active {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for &o in &self.images {
            if inside && o == [0.0; 3] {
                continue;
            }
            let d = [rw[0] + o[0], rw[1] + o[1], rw[2] + o[2]];
            let r2 = dot3(d, d);
            if r2 < self.r_sq || r2 > self.lorentz_sq {
                continue;
            }
            let inv_r2 = 1.0 / r2;
            let inv_r = inv_r2.sqrt();
            let along = dot3(d, self.bhat);
            sum += (inv_r2 * inv_r) * (3.0 * along * along * inv_r2 - 1.0);
        }
        sum *= self.coeff_rad_s * self.r_cubed;
        if let Some((spacing, grid)) = &self.far {
            sum += sample_far_spheres(grid, rw.map(|x| x / spacing + 0.5));
        }
        sum
    }
}

/// Dipole field `scale * (3 cos^2 th - 1) / r^3` of a cubic lattice with spacing 1, without the
/// nearest point, over the cell around that point.
pub(super) fn far_spheres(bhat: [f64; 3], scale: f64) -> Vec<f64> {
    let [from, to] = SPHERE_TAPER;
    let n = to.ceil() as i32 + 1;
    let reach = to + 0.87;
    let axis = -n..=n;
    let images: Vec<[f64; 3]> = axis
        .clone()
        .flat_map(|z| axis.clone().map(move |y| (y, z)))
        .flat_map(|(y, z)| axis.clone().map(move |x| [x, y, z].map(f64::from)))
        .filter(|&o| o != [0.0; 3] && dot3(o, o) <= reach * reach)
        .collect();
    let side = SPHERE_GRID_N + 1;
    (0..side * side * side)
        .into_par_iter()
        .map(|i| {
            let p = [i % side, i / side % side, i / (side * side)]
                .map(|k| k as f64 / SPHERE_GRID_N as f64 - 0.5);
            let sum: f64 = images
                .iter()
                .map(|&o| {
                    let d = sub3(p, o);
                    let r2 = dot3(d, d);
                    let r = r2.sqrt();
                    let t = ((r - from) / (to - from)).clamp(0.0, 1.0);
                    let weight = 0.5 * (1.0 + (PI * t).cos());
                    let along = dot3(d, bhat);
                    weight * (3.0 * along * along / r2 - 1.0) / (r2 * r)
                })
                .sum();
            scale * sum
        })
        .collect()
}

/// Trilinear value at `p`, in cells from the lower corner.
#[inline]
pub(super) fn sample_far_spheres(grid: &[f64], p: [f64; 3]) -> f64 {
    sample_cube::<SPHERE_GRID_N>(grid, p)
}

/// Trilinear value at `p` (0 to 1 along each side) of a table with `N + 1` points per axis.
#[inline]
pub(super) fn sample_cube<const N: usize>(grid: &[f64], p: [f64; 3]) -> f64 {
    let side = N + 1;
    let at = p.map(|x| (x * N as f64).clamp(0.0, N as f64));
    let low = at.map(|x| (x as usize).min(N - 1));
    let t: [f64; 3] = std::array::from_fn(|k| at[k] - low[k] as f64);
    let base = low[0] + side * (low[1] + side * low[2]);
    let mix = |a: f64, b: f64, t: f64| a + t * (b - a);
    let row = |i: usize| mix(grid[i], grid[i + 1], t[0]);
    let plane = |i: usize| mix(row(i), row(i + side), t[1]);
    mix(plane(base), plane(base + side * side), t[2])
}

/// One precomputed triangle surface-myelin dipole element for arbitrary 3D `TriangleMesh`
/// substrates (exact traceless Wharton & Bowtell 2012 isotropic + radial-anisotropic tensor).
#[derive(Clone, Copy)]
struct TriDipole {
    center: [f64; 3],
    /// Pre-scaled dipole moment `(omega0 / (4 pi)) * h * A * [(chi_i - 0.5 chi_a) bhat + 1.5 chi_a (n.bhat) n]`.
    moment: [f64; 3],
    /// Precomputed `moment . bhat`.
    m_dot_b: f64,
    /// Squared distance threshold below which exact analytic triangle-edge integration replaces
    /// the point-dipole approximation (eliminating near-wall quadrature and softening bias).
    near_sq: f64,
    /// Index into `MeshDipoleField::exact` (compact separation keeps `TriDipole` cache-friendly).
    exact_idx: u32,
}

/// Precomputed exact triangle geometry and edge weights for near-field analytic dipole integration
/// via Stokes' theorem (Biot-Savart solid-angle gradient) + 2D divergence theorem (edge charges).
#[derive(Clone, Copy)]
struct TriExact {
    verts: [[f64; 3]; 3],
    e_hat: [[f64; 3]; 3],
    sigma_perp: f64,
    edge_q: [f64; 3],
}

/// Minimum triangle count before switching `MeshDipoleField` from direct scan to Barnes-Hut BVH.
const MESH_DIPOLE_BVH_THRESHOLD: usize = 64;
/// Maximum triangles stored in one BVH leaf node.
const MESH_DIPOLE_LEAF_SIZE: usize = 8;
/// Barnes-Hut opening angle squared `(1 / theta)^2` (`theta ~ 0.29` -> `dist > 3.46 * diag`, `< 0.01%` cancellation error).
const BARNES_HUT_INV_THETA_SQ: f64 = 12.0;

/// Flat cache-friendly Barnes-Hut multipole BVH node over `TriDipole`s (zero pointers).
#[derive(Clone, Copy)]
struct DipoleNode {
    bmin: [f64; 3],
    bmax: [f64; 3],
    /// Moment-magnitude-weighted centroid of all dipoles in this subtree.
    center: [f64; 3],
    /// Sum of dipole moments in this subtree.
    moment: [f64; 3],
    /// Precomputed `moment . bhat`.
    m_dot_b: f64,
    /// Squared AABB diagonal length (`|bmax - bmin|^2`).
    diag_sq: f64,
    /// Precomputed AABB diagonal length (`|bmax - bmin|`).
    diag: f64,
    /// Maximum `near_sq` across all triangles in this subtree (prevents large triangles from
    /// bypassing exact near-field integration under the Barnes-Hut multipole check).
    max_near_sq: f64,
    /// For internal nodes: `left = first`, `right = second` (`count == 0`).
    /// For leaf nodes: `dipoles[first..first + count]` (`count > 0`).
    first: u32,
    second_or_count: u32,
    is_leaf: bool,
}

/// 3D magnetic susceptibility field generated by a myelinated `TriangleMesh` of arbitrary shape
/// (e.g. bent, undulating, branching, or crossing myelinated axons).
///
/// Uses exact analytic triangle-edge integration in the near field (`r < 3 * r_tri`, zero wall
/// softening bias), point-dipole evaluation in the mid field, and a stack-traversed flat
/// Barnes-Hut multipole BVH (`O(log N)` per query, zero heap allocations) in the far field.
pub(super) struct MeshDipoleField {
    pub(super) active: bool,
    bhat: [f64; 3],
    lorentz_sq: f64,
    edge_eps_sq: f64,
    dipoles: Vec<TriDipole>,
    exact: Vec<TriExact>,
    nodes: Vec<DipoleNode>,
}

/// Exact surface integral of the traceless dipole field over a uniformly magnetized flat triangle
/// `t` projected onto `bhat`, using Stokes' theorem (normal component -> edge Biot-Savart) and
/// the 2D divergence theorem (tangential component -> edge line charges). Shared edges of flat
/// adjacent triangles cancel identically even with `eps_sq > 0`, eliminating near-wall bias.
#[inline]
fn eval_tri_exact(pos: [f64; 3], t: &TriExact, bhat: [f64; 3], eps_sq: f64) -> f64 {
    // Precompute the 3 vertex relative vectors and distances once (3 sqrts instead of 6).
    let rv = [sub3(pos, t.verts[0]), sub3(pos, t.verts[1]), sub3(pos, t.verts[2])];
    let dist = [
        (dot3(rv[0], rv[0]) + eps_sq).sqrt(),
        (dot3(rv[1], rv[1]) + eps_sq).sqrt(),
        (dot3(rv[2], rv[2]) + eps_sq).sqrt(),
    ];
    let inv_d = [1.0 / dist[0], 1.0 / dist[1], 1.0 / dist[2]];
    let mut bx = 0.0_f64;
    let mut by = 0.0_f64;
    let mut bz = 0.0_f64;
    for e in 0..3 {
        let e1 = (e + 1) % 3;
        let ra = rv[e];
        let rb = rv[e1];
        let a = dist[e];
        let b = dist[e1];
        let eh = t.e_hat[e];
        let denom = a * b + dot3(ra, rb);
        let fac = (inv_d[e] + inv_d[e1]) / denom.max(eps_sq);
        let cr = cross3(ra, rb);
        let i1 = scale3(cr, fac);
        let i1_x_e = cross3(i1, eh);
        let inv_diff = inv_d[e1] - inv_d[e];
        let q = t.edge_q[e];
        bx += t.sigma_perp * i1[0] + q * (i1_x_e[0] + eh[0] * inv_diff);
        by += t.sigma_perp * i1[1] + q * (i1_x_e[1] + eh[1] * inv_diff);
        bz += t.sigma_perp * i1[2] + q * (i1_x_e[2] + eh[2] * inv_diff);
    }
    bx * bhat[0] + by * bhat[1] + bz * bhat[2]
}

fn build_dipole_bvh(
    dipoles: &mut [TriDipole],
    bhat: [f64; 3],
    start: usize,
    end: usize,
    nodes: &mut Vec<DipoleNode>,
) -> u32 {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut moment = [0.0; 3];
    let mut w_pos = [0.0; 3];
    let mut w_sum = 0.0;
    let mut max_near_sq = 0.0_f64;
    for d in &dipoles[start..end] {
        max_near_sq = max_near_sq.max(d.near_sq);
        for k in 0..3 {
            bmin[k] = bmin[k].min(d.center[k]);
            bmax[k] = bmax[k].max(d.center[k]);
            moment[k] += d.moment[k];
        }
        let w = dot3(d.moment, d.moment).sqrt().max(1e-30);
        for k in 0..3 {
            w_pos[k] += w * d.center[k];
        }
        w_sum += w;
    }
    let center = if w_sum > 0.0 {
        [w_pos[0] / w_sum, w_pos[1] / w_sum, w_pos[2] / w_sum]
    } else {
        [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])]
    };
    let dx = bmax[0] - bmin[0];
    let dy = bmax[1] - bmin[1];
    let dz = bmax[2] - bmin[2];
    let diag_sq = dx * dx + dy * dy + dz * dz;
    let diag = diag_sq.sqrt();
    let m_dot_b = dot3(moment, bhat);

    let count = end - start;
    let idx = nodes.len() as u32;
    if count <= MESH_DIPOLE_LEAF_SIZE || diag_sq <= 1e-30 {
        nodes.push(DipoleNode {
            bmin,
            bmax,
            center,
            moment,
            m_dot_b,
            diag_sq,
            diag,
            max_near_sq,
            first: start as u32,
            second_or_count: count as u32,
            is_leaf: true,
        });
        return idx;
    }

    let axis = if dx >= dy && dx >= dz {
        0
    } else if dy >= dz {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    dipoles[start..end]
        .select_nth_unstable_by(mid - start, |a, b| a.center[axis].total_cmp(&b.center[axis]));

    nodes.push(DipoleNode {
        bmin,
        bmax,
        center,
        moment,
        m_dot_b,
        diag_sq,
        diag,
        max_near_sq,
        first: 0,
        second_or_count: 0,
        is_leaf: false,
    });
    let left = build_dipole_bvh(dipoles, bhat, start, mid, nodes);
    let right = build_dipole_bvh(dipoles, bhat, mid, end, nodes);
    nodes[idx as usize].first = left;
    nodes[idx as usize].second_or_count = right;
    idx
}

#[inline(always)]
fn aabb_min_dist_sq(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        if p[k] < bmin[k] {
            let d = bmin[k] - p[k];
            d2 += d * d;
        } else if p[k] > bmax[k] {
            let d = p[k] - bmax[k];
            d2 += d * d;
        }
    }
    d2
}

impl MeshDipoleField {
    pub(super) fn build(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        settings: &McSettings,
    ) -> Result<Self, Error> {
        let chi_i = settings.myelin_chi_iso_ppm;
        let chi_a = settings.myelin_chi_aniso_ppm;
        let Some(thickness) = settings.mesh_myelin_thickness_m else {
            return Ok(Self {
                active: false,
                bhat: [0.0, 0.0, 1.0],
                lorentz_sq: f64::INFINITY,
                edge_eps_sq: 0.0,
                dipoles: Vec::new(),
                exact: Vec::new(),
                nodes: Vec::new(),
            });
        };
        if !thickness.is_finite() || thickness < 0.0 {
            return Err(Kind::Usage.error("mesh_myelin_thickness_m must be finite and >= 0"));
        }
        if thickness == 0.0 || (chi_i == 0.0 && chi_a == 0.0) {
            return Ok(Self {
                active: false,
                bhat: [0.0, 0.0, 1.0],
                lorentz_sq: f64::INFINITY,
                edge_eps_sq: 0.0,
                dipoles: Vec::new(),
                exact: Vec::new(),
                nodes: Vec::new(),
            });
        }
        if !settings.b0_dir.iter().all(|c| c.is_finite()) {
            return Err(Kind::Usage.error("b0_dir must be finite"));
        }
        let bn = dot3(settings.b0_dir, settings.b0_dir).sqrt();
        if bn < 1e-12 {
            return Err(Kind::Usage.error("b0_dir must be non-zero"));
        }
        let bhat = scale3(settings.b0_dir, 1.0 / bn);
        let lorentz_sq = if let Some(r_l) = settings.lorentz_radius_m {
            if !r_l.is_finite() || r_l <= 0.0 {
                return Err(Kind::Usage.error("lorentz_radius_m must be finite and > 0"));
            }
            r_l * r_l
        } else {
            f64::INFINITY
        };
        let omega0_ppm = TAU * settings.nucleus.gamma_hz_per_t()? * settings.field_t * 1e-6;
        let pref = omega0_ppm * thickness / (4.0 * PI);
        let iso_part = chi_i - 0.5 * chi_a;
        let aniso_part = 1.5 * chi_a;
        let edge_eps = (0.25 * thickness).max(1e-12);
        let edge_eps_sq = edge_eps * edge_eps;

        const MAX_MESH_TRIS: usize = 500_000;
        if triangles.len() > MAX_MESH_TRIS || vertices.len() > MAX_MESH_TRIS * 3 {
            return Err(
                Kind::Usage.error(format!("triangle mesh exceeds {MAX_MESH_TRIS} triangles"))
            );
        }
        if !vertices.iter().all(|v| v.iter().all(|c| c.is_finite())) {
            return Err(Kind::Usage.error("triangle mesh vertices must be finite"));
        }

        let mut dipoles = Vec::with_capacity(triangles.len());
        let mut exact = Vec::with_capacity(triangles.len());
        for &[i0, i1, i2] in triangles {
            if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                return Err(Kind::Usage.error("triangle index out of vertex bounds"));
            }
            let (v0, v1, v2) = (vertices[i0], vertices[i1], vertices[i2]);
            let e1 = sub3(v1, v0);
            let e2 = sub3(v2, v0);
            let cr = cross3(e1, e2);
            let norm = dot3(cr, cr).sqrt();
            if norm < 1e-24 {
                continue;
            }
            let area = 0.5 * norm;
            let nhat = scale3(cr, 1.0 / norm);
            let nb = dot3(nhat, bhat);
            let sigma_m = [
                pref * (iso_part * bhat[0] + aniso_part * nb * nhat[0]),
                pref * (iso_part * bhat[1] + aniso_part * nb * nhat[1]),
                pref * (iso_part * bhat[2] + aniso_part * nb * nhat[2]),
            ];
            let moment = scale3(sigma_m, area);
            let m_dot_b = dot3(moment, bhat);
            let center = [
                (v0[0] + v1[0] + v2[0]) / 3.0,
                (v0[1] + v1[1] + v2[1]) / 3.0,
                (v0[2] + v1[2] + v2[2]) / 3.0,
            ];
            let verts = [v0, v1, v2];
            let mut r_max_sq = 0.0_f64;
            let mut e_hat = [[0.0; 3]; 3];
            let mut edge_q = [0.0; 3];
            let sigma_perp = dot3(sigma_m, nhat);
            let sigma_par = sub3(sigma_m, scale3(nhat, sigma_perp));
            let mut valid = true;
            for e in 0..3 {
                let d_vc = sub3(verts[e], center);
                r_max_sq = r_max_sq.max(dot3(d_vc, d_vc));
                let edge = sub3(verts[(e + 1) % 3], verts[e]);
                let elen = dot3(edge, edge).sqrt();
                if elen < 1e-18 {
                    valid = false;
                    break;
                }
                let eh = scale3(edge, 1.0 / elen);
                e_hat[e] = eh;
                let m_out = cross3(eh, nhat);
                edge_q[e] = dot3(sigma_par, m_out);
            }
            if !valid {
                continue;
            }
            // Switch to exact analytic triangle-edge integration within `3 * r_max` of the
            // triangle centroid (eliminates near-wall quadrature and softening bias).
            let near_sq = (9.0 * r_max_sq).max(4.0 * thickness * thickness);
            let exact_idx = exact.len() as u32;
            exact.push(TriExact { verts, e_hat, sigma_perp, edge_q });
            dipoles.push(TriDipole { center, moment, m_dot_b, near_sq, exact_idx });
        }
        let mut nodes = Vec::new();
        if dipoles.len() > MESH_DIPOLE_BVH_THRESHOLD {
            nodes.reserve(2 * dipoles.len() / MESH_DIPOLE_LEAF_SIZE + 8);
            let n = dipoles.len();
            build_dipole_bvh(&mut dipoles, bhat, 0, n, &mut nodes);
        }
        Ok(Self {
            active: !dipoles.is_empty(),
            bhat,
            lorentz_sq,
            edge_eps_sq,
            dipoles,
            exact,
            nodes,
        })
    }

    /// Frequency shift `dw` (rad/s) at 3D position `pos` (m). Zero heap allocations;
    /// uses exact analytic triangle-edge integration in the near field and an `O(log N)`
    /// Barnes-Hut multipole BVH in the far field when `dipoles.len() > 64`.
    #[inline]
    pub(super) fn omega(&self, pos: [f64; 3]) -> f64 {
        if !self.active {
            return 0.0;
        }
        let b = self.bhat;
        let r_cut = self.lorentz_sq;
        let eps_sq = self.edge_eps_sq;
        let exact = &self.exact;
        let eval_slice = |slice: &[TriDipole]| -> f64 {
            let mut s = 0.0_f64;
            for d in slice {
                let rx = pos[0] - d.center[0];
                let ry = pos[1] - d.center[1];
                let rz = pos[2] - d.center[2];
                let r2 = rx * rx + ry * ry + rz * rz;
                if r2 > r_cut {
                    continue;
                }
                if r2 < d.near_sq {
                    s += eval_tri_exact(pos, &exact[d.exact_idx as usize], b, eps_sq);
                } else {
                    let inv_r2 = 1.0 / r2;
                    let inv_r = inv_r2.sqrt();
                    let mr = d.moment[0] * rx + d.moment[1] * ry + d.moment[2] * rz;
                    let rb = rx * b[0] + ry * b[1] + rz * b[2];
                    s += (3.0 * mr * rb * inv_r2 - d.m_dot_b) * (inv_r2 * inv_r);
                }
            }
            s
        };
        if self.nodes.is_empty() {
            return eval_slice(&self.dipoles);
        }

        let mut sum = 0.0_f64;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        let mut overflow: Vec<usize> = Vec::new();
        stack[0] = 0;
        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.nodes[idx];
            let min_d2 = aabb_min_dist_sq(pos, node.bmin, node.bmax);
            if min_d2 > r_cut {
                continue;
            }
            if node.is_leaf {
                let s = node.first as usize;
                let c = node.second_or_count as usize;
                sum += eval_slice(&self.dipoles[s..s + c]);
                continue;
            }
            let rx = pos[0] - node.center[0];
            let ry = pos[1] - node.center[1];
            let rz = pos[2] - node.center[2];
            let r2 = rx * rx + ry * ry + rz * rz;
            // Accept multipole approximation only when strictly outside the AABB, far enough
            // (`r > 3.46 * diag`), outside every triangle's near-field radius, and completely
            // inside `r_cut` (or `r_cut == inf`). Check `far_enough` before taking any `sqrt`.
            let far_enough = min_d2 > 0.0
                && min_d2 >= node.max_near_sq
                && r2 > BARNES_HUT_INV_THETA_SQ * node.diag_sq;
            let accept = far_enough
                && (!r_cut.is_finite() || {
                    let r_max = r2.sqrt() + node.diag;
                    r_max * r_max <= r_cut
                });
            if accept {
                let inv_r2 = 1.0 / r2;
                let inv_r = inv_r2.sqrt();
                let mr = node.moment[0] * rx + node.moment[1] * ry + node.moment[2] * rz;
                let rb = rx * b[0] + ry * b[1] + rz * b[2];
                sum += (3.0 * mr * rb * inv_r2 - node.m_dot_b) * (inv_r2 * inv_r);
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.first as usize;
                stack[sp + 1] = node.second_or_count as usize;
                sp += 2;
            } else {
                overflow.push(node.first as usize);
                overflow.push(node.second_or_count as usize);
            }
        }
        sum
    }

    /// Periodic 3D unit-cell frequency shift `dw` (rad/s) summing the primary unit cell and its
    /// 26 nearest periodic image cells (`-1..=1` along each axis) around wrapped position `pos`.
    #[inline]
    pub(super) fn omega_periodic(&self, pos: [f64; 3], origin: [f64; 3], pbox: [f64; 3]) -> f64 {
        if !self.active {
            return 0.0;
        }
        let pw = [
            origin[0] + (pos[0] - origin[0]).rem_euclid(pbox[0]),
            origin[1] + (pos[1] - origin[1]).rem_euclid(pbox[1]),
            origin[2] + (pos[2] - origin[2]).rem_euclid(pbox[2]),
        ];
        let mut total = 0.0_f64;
        for iz in -1..=1 {
            let oz = iz as f64 * pbox[2];
            for iy in -1..=1 {
                let oy = iy as f64 * pbox[1];
                for ix in -1..=1 {
                    let ox = ix as f64 * pbox[0];
                    total += self.omega([pw[0] - ox, pw[1] - oy, pw[2] - oz]);
                }
            }
        }
        total
    }
}
