//! Dipole field of magnetic spheres at arbitrary places, alone or repeated in a cubic box.

use rayon::prelude::*;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{dot3, sub3};

use super::{
    McSettings,
    myelin::{far_spheres, sample_cube, sample_far_spheres, sphere_dipole_strength},
};

/// Intervals per axis of the table with the smooth part of the field.
const GRID_N: usize = 64;
/// Between these distances, in sides of the box, the field of a sphere passes from the exact sum
/// at every step into the table.
const HANDOVER: [f64; 2] = [0.15, 0.45];

struct Magnet {
    center: [f64; 3],
    radius_sq: f64,
    /// `omega0 * chi / 3 * R^3`.
    moment: f64,
}

struct Lattice {
    origin: [f64; 3],
    side: f64,
    table: Vec<f64>,
}

pub(super) struct ScatteredSpheres {
    magnets: Vec<Magnet>,
    bhat: [f64; 3],
    lattice: Option<Lattice>,
}

/// Share of the exact sum at distance `r` in sides of the box.
#[inline]
fn near_share(r: f64) -> f64 {
    let t = ((r - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0])).clamp(0.0, 1.0);
    1.0 - t * t * t * (10.0 + t * (6.0 * t - 15.0))
}

#[inline]
fn nearest_image(d: [f64; 3], side: f64) -> [f64; 3] {
    d.map(|x| x - side * (x / side).round())
}

#[inline]
fn dipole(d: [f64; 3], r2: f64, bhat: [f64; 3]) -> f64 {
    let along = dot3(d, bhat);
    (3.0 * along * along / r2 - 1.0) / (r2 * r2.sqrt())
}

impl ScatteredSpheres {
    /// `spheres` holds centre and radius. `periodic` holds the lower corner and the sides of the box.
    pub(super) fn new(
        spheres: &[([f64; 3], f64)],
        periodic: Option<([f64; 3], [f64; 3])>,
        settings: &McSettings,
    ) -> Result<Self, Error> {
        let (bhat, strength) = sphere_dipole_strength(settings)?;
        if settings.lorentz_radius_m.is_some() {
            return Err(Kind::Refused.error(
                "lorentz_radius_m does not apply to magnetic spheres in a composite substrate",
            ));
        }
        if settings.wall_dynamics.is_active() {
            return Err(
                Kind::Refused.error("magnetic spheres cannot be combined with moving walls")
            );
        }
        let cube = match periodic {
            Some((origin, [a, b, c])) => {
                if (a - b).abs().max((a - c).abs()) > 1e-9 * a {
                    return Err(Kind::Refused
                        .error("magnetic spheres need a periodic_box_m with three equal sides"));
                }
                Some((origin, a))
            }
            None => None,
        };
        for (i, &(ci, ri)) in spheres.iter().enumerate() {
            let clash = cube.is_some_and(|(_, side)| 2.0 * ri > side * (1.0 + 1e-9))
                || spheres[..i].iter().any(|&(cj, rj)| {
                    let d = sub3(ci, cj);
                    let d = cube.map_or(d, |(_, side)| nearest_image(d, side));
                    dot3(d, d).sqrt() < (ri + rj) * (1.0 - 1e-9)
                });
            if clash {
                return Err(Kind::Refused.error(format!(
                    "magnetic sphere {i} overlaps another one or its own periodic image"
                )));
            }
        }
        let magnets: Vec<Magnet> = spheres
            .iter()
            .map(|&(center, r)| Magnet { center, radius_sq: r * r, moment: strength * r * r * r })
            .collect();
        let lattice = cube.map(|(origin, side)| Lattice {
            origin,
            side,
            table: smooth_part(&magnets, origin, side, bhat),
        });
        Ok(Self { magnets, bhat, lattice })
    }

    /// Frequency shift (rad/s) at `p`. A sphere has no field of its own inside.
    #[inline]
    pub(super) fn omega(&self, p: [f64; 3]) -> f64 {
        let Some(Lattice { origin, side, table }) = &self.lattice else {
            return self
                .magnets
                .iter()
                .map(|m| {
                    let d = sub3(p, m.center);
                    let r2 = dot3(d, d);
                    if r2 < m.radius_sq { 0.0 } else { m.moment * dipole(d, r2, self.bhat) }
                })
                .sum();
        };
        let (reach_sq, per_side) = ((HANDOVER[1] * side).powi(2), 1.0 / side);
        let mut sum = 0.0;
        for m in &self.magnets {
            let d = nearest_image(sub3(p, m.center), *side);
            let r2 = dot3(d, d);
            let inside = r2 < m.radius_sq;
            if r2 >= reach_sq && !inside {
                continue;
            }
            // Inside a large sphere the table already holds part of its field: take that out.
            let share = near_share(r2.sqrt() * per_side) - if inside { 1.0 } else { 0.0 };
            if share != 0.0 {
                sum += share * m.moment * dipole(d, r2, self.bhat);
            }
        }
        sum + sample_cube::<GRID_N>(
            table,
            std::array::from_fn(|k| ((p[k] - origin[k]) * per_side).rem_euclid(1.0)),
        )
    }
}

/// The whole periodic field without the share that `omega` adds exactly.
fn smooth_part(magnets: &[Magnet], origin: [f64; 3], side: f64, bhat: [f64; 3]) -> Vec<f64> {
    let far = far_spheres(bhat, 1.0);
    let n = GRID_N + 1;
    let per_volume = 1.0 / (side * side * side);
    (0..n * n * n)
        .into_par_iter()
        .map(|i| {
            let at = [i % n, i / n % n, i / (n * n)];
            let p: [f64; 3] =
                std::array::from_fn(|k| origin[k] + side * at[k] as f64 / GRID_N as f64);
            let sum: f64 = magnets
                .iter()
                .map(|m| {
                    let d = nearest_image(sub3(p, m.center), side).map(|x| x / side);
                    let r2 = dot3(d, d);
                    let rest = 1.0 - near_share(r2.sqrt());
                    let own = if rest > 0.0 { rest * dipole(d, r2, bhat) } else { 0.0 };
                    m.moment * (own + sample_far_spheres(&far, d.map(|x| x + 0.5)))
                })
                .sum();
            sum * per_volume
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;
    use crate::{
        CompositeComponent, GradientSchedule, Substrate, WallDynamics, multicomp::MeshCompartment,
        sample_field_hz, simulate, walker::Rng,
    };

    const LOW: [f64; 3] = [-3e-6, 2e-6, 1e-6];

    fn grain(center_m: [f64; 3], radius_m: f64) -> CompositeComponent {
        CompositeComponent::Sphere {
            name: "grain".into(),
            center_m,
            radius_m,
            diffusivity_m2_s: 0.0,
            permeability_m_s: 0.0,
            t1_s: None,
            t2_s: None,
            m0: 0.0,
            b0_offset_hz: 0.0,
        }
    }

    fn packed(components: Vec<CompositeComponent>, d: f64, side: f64) -> Substrate {
        Substrate::Composite {
            components,
            extra_diffusivity_m2_s: d,
            extra_t1_s: None,
            extra_t2_s: None,
            extra_m0: 1.0,
            spawn_bounds_m: Some([LOW, LOW.map(|x| x + side)]),
            periodic_box_m: Some([side; 3]),
        }
    }

    fn magnetic(walkers: usize, dt_s: f64) -> McSettings {
        McSettings {
            walkers,
            dt_s,
            seed: 11,
            sphere_chi_ppm: 0.5,
            b0_dir: [0.6, 0.0, 0.8],
            ..McSettings::default()
        }
    }

    fn rest(time_s: f64) -> GradientSchedule {
        GradientSchedule::Waveform { dt_s: time_s / 20.0, g_t_m: vec![[0.0; 3]; 20] }
    }

    fn places(n: usize, side: f64) -> Vec<[f64; 3]> {
        let mut rng = Rng::for_walker(5, 0);
        (0..n).map(|_| LOW.map(|x| x + side * rng.uniform_open())).collect()
    }

    /// Spheres of one radius, placed one by one where they still fit.
    fn scatter(n: usize, radius: f64, side: f64) -> Vec<CompositeComponent> {
        let mut found: Vec<[f64; 3]> = Vec::new();
        for p in places(100 * n, side) {
            let free = found.iter().all(|&q| {
                let d = nearest_image(sub3(p, q), side);
                dot3(d, d) > 4.0 * radius * radius
            });
            if free && found.len() < n {
                found.push(p);
            }
        }
        assert_eq!(found.len(), n);
        found.into_iter().map(|c| grain(c, radius)).collect()
    }

    /// The table and the exact part together give the plain sum over every sphere of a large ball
    /// of boxes, also through the faces and inside a sphere that reaches past the handover.
    #[test]
    fn field_is_the_sum_over_all_periodic_spheres() {
        let side = 10e-6;
        let balls = [
            ([0.02, 0.5, 0.97], 0.09),
            ([0.5, 0.5, 0.5], 0.28),
            ([0.9, 0.1, 0.3], 0.05),
            ([0.15, 0.95, 0.4], 0.12),
        ]
        .map(|(c, r)| (std::array::from_fn(|k| LOW[k] + side * c[k]), side * r));
        let set = magnetic(1, 1e-5);
        let substrate = packed(balls.iter().map(|&(c, r)| grain(c, r)).collect(), 2e-9, side);
        let points = places(150, side);
        let got = sample_field_hz(&substrate, &set, &points).unwrap();
        let (mut square, mut total, mut within) = (0.0, 0.0, 0);
        for (p, (hz, region)) in points.iter().zip(got) {
            let mut want = 0.0;
            let mut inside = false;
            for (c, radius) in balls {
                for i in 0..25_i32.pow(3) {
                    let o = [i % 25, i / 25 % 25, i / 625].map(|k| f64::from(k - 12) * side);
                    let q: [f64; 3] = std::array::from_fn(|k| p[k] - c[k] + o[k]);
                    let r = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if r <= radius {
                        inside = true;
                        continue;
                    }
                    let t = ((r / side - 4.0) / 7.0).clamp(0.0, 1.0);
                    let along = (0.6 * q[0] + 0.8 * q[2]) / r;
                    want += 0.5
                        * (1.0 + (PI * t).cos())
                        * (radius / r).powi(3)
                        * (3.0 * along * along - 1.0);
                }
            }
            want *= set.nucleus.gamma_hz_per_t().unwrap() * set.field_t * 0.5e-6 / 3.0;
            assert_eq!(region, if inside { 0 } else { 2 });
            within += usize::from(inside);
            square += (hz - want).powi(2);
            total += want * want;
        }
        assert!(within > 5);
        let error = (square / total).sqrt();
        assert!(error < 0.003, "rms {error}");
    }

    /// One sphere per box is the cubic lattice, wherever the faces cut through it.
    #[test]
    fn one_sphere_per_box_is_the_lattice() {
        let (side, radius) = (10e-6, 3e-6);
        let lattice = Substrate::Sphere {
            radius_m: radius,
            intra_diffusivity_m2_s: 0.0,
            extra_diffusivity_m2_s: Some(2e-9),
            permeability_m_s: 0.0,
            spacing_m: Some(side),
        };
        let set = McSettings { sphere_chi_ppm: 3.0, ..magnetic(8000, 2e-5) };
        let want = simulate(&lattice, &rest(8e-3), set.clone()).unwrap();
        let want = want.compartments.unwrap().extra.unwrap();
        assert!(want.magnitude < 0.9, "{}", want.magnitude);
        for center in [LOW, LOW.map(|x| x + 0.5 * side)] {
            let one = packed(vec![grain(center, radius)], 2e-9, side);
            let got = simulate(&one, &rest(8e-3), set.clone()).unwrap();
            assert!(
                (got.magnitude - want.magnitude).abs() < 5.0 * got.stderr,
                "{} against {}, error {}",
                got.magnitude,
                want.magnitude,
                got.stderr
            );
        }
    }

    /// Water at rest between scattered spheres: every sphere takes the same share of the signal,
    /// `ln S = -f * integral of (1 - cos(w t)) dV / V_sphere` (Yablonskiy and Haacke 1994).
    #[test]
    fn still_water_follows_static_dephasing() {
        let (side, n, radius) = (20e-6, 200, 0.6e-6_f64);
        let share = n as f64 * 4.0 / 3.0 * PI * (radius / side).powi(3);
        let set = magnetic(20_000, 1e-4);
        let shift = TAU * set.nucleus.gamma_hz_per_t().unwrap() * set.field_t * 0.5e-6 / 3.0;
        let time = 12.0 / shift;
        let cells = 1500;
        let mut integral = 0.0;
        for i in 0..cells {
            // u = (R / r)^3 runs from 0 to 1 and dV / V = du / u^2.
            let u = (f64::from(i) + 0.5) / f64::from(cells);
            for j in 0..cells {
                let c = (f64::from(j) + 0.5) / f64::from(cells);
                integral += (1.0 - (12.0 * u * (3.0 * c * c - 1.0)).cos()) / (u * u);
            }
        }
        integral /= f64::from(cells).powi(2);
        let r = simulate(&packed(scatter(n, radius, side), 0.0, side), &rest(time), set).unwrap();
        let got = -r.magnitude.ln() / share;
        assert!((got / integral - 1.0).abs() < 0.06, "{got} against {integral}");
    }

    #[test]
    fn what_has_no_field_is_refused() {
        let side = 10e-6;
        let at = |x: f64| [LOW[0] + x * side, 5e-6, 5e-6];
        let run = |s: &Substrate, set: McSettings| simulate(s, &rest(1e-3), set).map(|_| ());
        let two = |a: f64, b: f64| packed(vec![grain(at(a), 1e-6), grain(at(b), 1e-6)], 2e-9, side);
        let set = magnetic(10, 1e-5);
        assert!(run(&two(0.2, 0.6), set.clone()).is_ok());
        assert!(run(&two(0.2, 0.35), set.clone()).is_err(), "overlap");
        assert!(run(&two(0.02, 0.95), set.clone()).is_err(), "overlap through a face");
        let big = packed(vec![grain(at(0.5), 5.1e-6)], 2e-9, side);
        assert!(run(&big, set.clone()).is_err(), "overlap with itself");

        let good = two(0.2, 0.6);
        let bad = |change: fn(&mut McSettings)| {
            let mut s = magnetic(10, 1e-5);
            change(&mut s);
            run(&good, s).is_err()
        };
        assert!(bad(|s| s.sphere_chi_ppm = f64::NAN));
        assert!(bad(|s| s.b0_dir = [0.0; 3]));
        assert!(bad(|s| s.lorentz_radius_m = Some(5e-6)));
        assert!(bad(|s| s.wall_dynamics =
            WallDynamics::Harmonic { amp_frac: 0.1, freq_hz: 1.0, phase_rad: 0.0 }));

        let start = Some([LOW, LOW.map(|x| x + side)]);
        let change = |extra: Option<CompositeComponent>, start, sides| {
            let mut s = good.clone();
            let Substrate::Composite { components, spawn_bounds_m, periodic_box_m, .. } = &mut s
            else {
                unreachable!()
            };
            components.extend(extra);
            (*spawn_bounds_m, *periodic_box_m) = (start, sides);
            run(&s, set.clone())
        };
        assert!(change(None, start, Some([side, side, 1.1 * side])).is_err(), "not a cube");
        assert!(change(None, start, Some([0.9 * side; 3])).is_err(), "start outside the box");
        assert!(change(None, None, Some([side; 3])).is_err(), "place of the box unknown");
        assert!(change(None, start, None).is_ok(), "loose spheres");
        let mesh = MeshCompartment {
            name: "cell".into(),
            vertices: vec![[0.0; 3], [1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            diffusivity_m2_s: 1e-9,
            permeability_m_s: 0.0,
            t1_s: None,
            t2_s: None,
            m0: 1.0,
            b0_offset_hz: 0.0,
        };
        let e = change(Some(CompositeComponent::Mesh(mesh)), start, Some([side; 3])).unwrap_err();
        assert!(e.to_string().contains("spheres only"), "{e}");
    }
}
