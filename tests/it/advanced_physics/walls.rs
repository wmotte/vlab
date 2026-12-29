use crate::common;
#[allow(unused_imports)]
use common::Builder;
#[allow(unused_imports)]
use std::{collections::BTreeMap, f64::consts::PI, path::Path};
#[allow(unused_imports)]
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, PresetOptions},
    hardware::{
        motion::MotionModel,
        nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm},
    },
    pdg::{self, PdgSettings},
    pulse::block,
    seq::{Adc, Block, RfUse, Sequence},
    signal::{self, Program, Settings, Spread},
    tissue::Tissue,
    trajectory,
};

// =========================================================================
// Microstructure: walls, exchange, local fields and Pulseq schedules
// =========================================================================

use vlab::microstructure::{
    CompositeComponent, CylinderSpec, GradientSchedule, McResult, McSettings, SpawnRegion,
    Substrate, gradient_waveform_from_sequence, sample_field_hz, sequence_schedule, simulate,
    simulate_sequence,
};

fn rest(time_s: f64, dt_s: f64) -> GradientSchedule {
    GradientSchedule::Waveform { dt_s, g_t_m: vec![[0.0; 3]; (time_s / dt_s).round() as usize] }
}

fn sphere(d_in: f64, d_ex: f64, kappa: f64, spacing_m: Option<f64>) -> Substrate {
    Substrate::Sphere {
        radius_m: 5e-6,
        intra_diffusivity_m2_s: d_in,
        extra_diffusivity_m2_s: Some(d_ex),
        permeability_m_s: kappa,
        spacing_m,
    }
}

fn cylinder(radius_m: f64, outer_radius_m: f64, d: [f64; 2], kappa: f64, l: f64) -> Substrate {
    Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.3 * l, 0.6 * l], radius_m, outer_radius_m }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: d[0],
        extra_diffusivity_m2_s: Some(d[1]),
        permeability_m_s: kappa,
        box_size_m: Some([l, l]),
    }
}

fn plates(kappa: f64, spacing_m: f64) -> Substrate {
    Substrate::ParallelPlates {
        spacing_m,
        normal: [1.0, 0.0, 0.0],
        diffusivity_m2_s: 2e-9,
        permeability_m_s: kappa,
    }
}

fn intra(r: &McResult) -> (f64, f64) {
    let c = r.compartments.as_ref().unwrap().intra.as_ref().unwrap();
    (c.magnitude, c.fraction)
}

fn set(walkers: usize, dt_s: f64) -> McSettings {
    McSettings { walkers, dt_s, seed: 7, ..McSettings::default() }
}

/// 90, gradient lobe, 180, gradient lobe along x, readout; `rest_s` between the lobes.
fn spin_echo(g: f64, delta: f64, rest_s: f64) -> Sequence {
    Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [g, 0.0, 0.0])
        .wait(0.5 * rest_s)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(0.5 * rest_s)
        .grad_const(delta, [g, 0.0, 0.0])
        .read()
        .finish()
}

/// Long-time diffusion through equidistant membranes: `1/D_eff = 1/D + 1/(kappa L)`.
#[test]
fn membranes_pass_the_stated_permeability() {
    let (l, d, kappa) = (2e-6, 2e-9, 1e-3);
    let want = 1.0 / (1.0 / d + 1.0 / (kappa * l));
    for dt in [57e-6, 10e-6] {
        let q: f64 = 1.3e5;
        let g = q / (GAMMA_HZ_PER_T * 2.0 * PI * 2.0 * dt);
        let log_s = |time_s: f64, seed: u64| {
            let n = (time_s / dt).round() as usize;
            let mut g_t_m = vec![[0.0; 3]; n + 2];
            for (at, sign) in [(0, 1.0), (1, 1.0), (n, -1.0), (n + 1, -1.0)] {
                g_t_m[at][0] = sign * g;
            }
            let settings = McSettings { seed, ..set(60_000, dt) };
            let schedule = GradientSchedule::Waveform { dt_s: dt, g_t_m };
            let r = simulate(&plates(kappa, l), &schedule, settings).unwrap();
            (-r.magnitude.ln(), n as f64 * dt)
        };
        let ((a, ta), (b, tb)) = (log_s(10e-3, 1), log_s(40e-3, 2));
        let got = (b - a) / (q * q * (tb - ta));
        assert!((got / want - 1.0).abs() < 0.025, "dt {dt:e}: D_eff {got:e}, want {want:e}");
    }
}

/// Water spreads evenly whatever the diffusivities on the two sides of the wall.
#[test]
fn exchange_keeps_equal_concentrations_equal() {
    let share = |v: f64| v;
    let cases = [
        (cylinder(3e-6, 0.0, [0.5e-9, 3e-9], 1e-3, 8e-6), share(PI * 9.0 / 64.0)),
        (cylinder(3e-6, 0.0, [3e-9, 0.5e-9], 1e-3, 8e-6), share(PI * 9.0 / 64.0)),
        // The cylinder almost touches its own image.
        (cylinder(3.6e-6, 0.0, [1e-9, 1e-9], 1e-3, 8e-6), share(PI * 3.6 * 3.6 / 64.0)),
        (sphere(0.5e-9, 3e-9, 1e-3, Some(12e-6)), share(4.0 / 3.0 * PI * 125.0 / 1728.0)),
        (sphere(3e-9, 0.5e-9, 1e-3, Some(10.2e-6)), 4.0 / 3.0 * PI * 125.0 / 10.2_f64.powi(3)),
    ];
    let echo = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(20e-3).read().finish();
    for (i, (substrate, want)) in cases.iter().enumerate() {
        let n = 10_000;
        let r = simulate(substrate, &rest(20e-3, 20e-6), set(n, 20e-6)).unwrap();
        let se = (want * (1.0 - want) / n as f64).sqrt();
        let got = intra(&r).1;
        assert!((got - want).abs() < 4.0 * se, "case {i}: {got} in the cells, want {want}");
        let b = simulate_sequence(substrate, &echo, set(n, 20e-6), 1, 0.0, 1.0).unwrap();
        let [re, im] = b.readouts[0].intra.unwrap();
        let got = re.hypot(im);
        assert!((got - want).abs() < 4.0 * se, "Bloch case {i}: {got}, want {want}");
    }
}

/// `t_ex = (1 - f) R / (d kappa)` with surface-to-volume ratio `d / R` in `d` dimensions.
#[test]
fn exchange_time_follows_from_the_surface() {
    let kappa = 2e-4;
    let f_cyl = PI * 9.0 / 64.0;
    let f_sph = 4.0 / 3.0 * PI * 125.0 / 1728.0;
    let cases = [
        (cylinder(3e-6, 0.0, [0.8e-9, 2e-9], kappa, 8e-6), (1.0 - f_cyl) * 3e-6 / 2.0 / kappa),
        (sphere(0.8e-9, 2e-9, kappa, Some(12e-6)), (1.0 - f_sph) * 5e-6 / 3.0 / kappa),
    ];
    for (i, (substrate, want)) in cases.iter().enumerate() {
        let r = simulate(substrate, &rest(20e-3, 40e-6), set(20_000, 40e-6)).unwrap();
        let got = r.apparent_exchange_time_s.unwrap();
        assert!((got / want - 1.0).abs() < 0.03, "case {i}: t_ex {got}, want {want}");
    }
}

/// Without exchange the water inside a lattice of spheres cannot tell it from a closed sphere.
#[test]
fn impermeable_lattice_equals_the_closed_sphere() {
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.1, 0.0, 0.0], delta_s: 10e-3, big_delta_s: 20e-3 };
    let alone =
        simulate(&sphere(2e-9, 0.0, 0.0, None), &pgse, set(20_000, 20e-6)).unwrap().magnitude;
    for spacing in [12e-6, 10.001e-6] {
        let lattice = sphere(2e-9, 2e-9, 0.0, Some(spacing));
        for dt in [100e-6, 20e-6] {
            let got = intra(&simulate(&lattice, &pgse, set(20_000, dt)).unwrap()).0;
            assert!((got - alone).abs() < 0.008, "{spacing:e} {dt:e}: {got}, want {alone}");
        }
    }
}

/// The Bloch walk and the gradient-phase walk are the same walk.
#[test]
fn bloch_walk_equals_phase_walk_in_every_geometry() {
    let (g, delta, wait) = (0.05, 8e-3, 12e-3);
    let seq = spin_echo(g, delta, wait);
    let pgse =
        GradientSchedule::Pgse { g_t_m: [g, 0.0, 0.0], delta_s: delta, big_delta_s: delta + wait };
    for (name, substrate) in [
        ("open plates", plates(1.0, 5e-6)),
        ("plates", plates(1e-4, 5e-6)),
        ("closed plates", plates(0.0, 5e-6)),
        ("spheres", sphere(1e-9, 2e-9, 1e-4, Some(12e-6))),
        ("cylinder", cylinder(3e-6, 0.0, [1e-9, 2e-9], 1e-4, 8e-6)),
        ("sheath", cylinder(2e-6, 3e-6, [1e-9, 2e-9], 0.0, 8e-6)),
    ] {
        let settings = McSettings { myelin_water_density: 0.5, ..set(20_000, 40e-6) };
        let settings = McSettings { myelin_diffusivity_m2_s: Some(0.3e-9), ..settings };
        let a = simulate(&substrate, &pgse, settings.clone()).unwrap();
        let b = simulate_sequence(&substrate, &seq, settings, 1, 0.0, 1.0).unwrap();
        let got = b.readouts[0].magnitude;
        let tol = 4.0 * 2.0_f64.sqrt() * a.stderr;
        assert!((got - a.magnitude).abs() < tol, "{name}: Bloch {got}, phase {}", a.magnitude);
    }
}

/// A myelin sheath is closed, however thin, and holds water in proportion to its area.
#[test]
fn sheaths_are_closed_and_counted_once() {
    let mixed = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2e-6, 2e-6], radius_m: 1.4e-6, outer_radius_m: 1.5e-6 },
            CylinderSpec { center: [6e-6, 6e-6], radius_m: 1.0, outer_radius_m: 0.0 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: Some(2e-9),
        permeability_m_s: 1e-3,
        box_size_m: Some([8e-6, 8e-6]),
    };
    let echo = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(5e-3).read().finish();
    // Only the sheathed cylinder: nothing may cross, so permeability is refused.
    let Substrate::Cylinders { mut cylinders, .. } = mixed.clone() else { unreachable!() };
    cylinders.truncate(1);
    let mut sheathed = mixed.clone();
    if let Substrate::Cylinders { cylinders: c, .. } = &mut sheathed {
        *c = cylinders;
    }
    assert!(simulate(&sheathed, &rest(5e-3, 50e-6), set(100, 50e-6)).is_err());
    // With an open cylinder next to it, water still cannot enter the sheathed one.
    let mut open = mixed;
    if let Substrate::Cylinders { cylinders: c, .. } = &mut open {
        c[1].radius_m = 1.0e-6;
    }
    let b = simulate_sequence(&open, &echo, set(20_000, 50e-6), 1, 0.0, 1.0).unwrap();
    let [re, im] = b.readouts[0].intra.unwrap();
    let free = 64.0 - PI * (1.5_f64.powi(2) - 1.4_f64.powi(2));
    let want = PI * (1.4_f64.powi(2) + 1.0) / free;
    let se = (want * (1.0 - want) / 20_000.0).sqrt();
    assert!((re.hypot(im) - want).abs() < 4.0 * se, "{} in cells, want {want}", re.hypot(im));

    let alone = Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0; 2], radius_m: 1e-6, outer_radius_m: 1.5e-6 }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: None,
    };
    let settings = McSettings { myelin_water_density: 0.5, ..set(20_000, 50e-6) };
    let r = simulate_sequence(&alone, &echo, settings, 1, 0.0, 1.0).unwrap();
    let want = 0.5 * 1.25 / (1.0 + 0.5 * 1.25);
    let got = r.compartment_fractions[1];
    assert!((got - want).abs() < 0.012, "myelin water {got}, want {want}");
}

/// The readout holds the phase of its own time, not of one step later.
#[test]
fn bloch_readout_falls_on_its_own_time() {
    let mut echo = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(5e-3).read().finish();
    echo.blocks[2].duration = 1e-3;
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    let phase = |b0: f64| {
        let r = simulate_sequence(&free, &echo, set(1, 50e-6), 1, b0, 1.0).unwrap();
        r.readouts[0].phase_rad
    };
    let evolved = (phase(20.0) - phase(0.0)).abs() / (2.0 * PI * 20.0);
    assert!((evolved - 5e-3).abs() < 2e-6, "evolved {evolved} s, want 5e-3");
}

/// Fine triangles stop a walker as well as coarse ones.
#[test]
fn fine_mesh_does_not_leak() {
    let (radius, n) = (0.3e-6, 24usize);
    let mut vertices = Vec::new();
    for i in 0..=n {
        let (st, ct) = (PI * i as f64 / n as f64).sin_cos();
        for j in 0..2 * n {
            let (sp, cp) = (PI * j as f64 / n as f64).sin_cos();
            vertices.push([radius * st * cp, radius * st * sp, radius * ct]);
        }
    }
    let mut triangles = Vec::new();
    for i in 0..n {
        for j in 0..2 * n {
            let at = |a: usize, b: usize| a * 2 * n + b % (2 * n);
            triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    let inner = 0.4 * radius;
    let mesh = Substrate::TriangleMesh {
        vertices,
        triangles,
        diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: Some([[-inner; 3], [inner; 3]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    let r = simulate(&mesh, &rest(5e-3, 5e-6), set(1000, 5e-6)).unwrap();
    // Uniform in the ball: 3/5 R^2, plus the same for the start in the cube.
    let want = 0.6 * radius * radius + inner * inner;
    assert!((r.msd_m2 / want - 1.0).abs() < 0.1, "msd {} m^2, want {want}", r.msd_m2);
}

/// Every myelinated axon in the cell adds to the field, whatever their number.
#[test]
fn field_sums_every_cylinder() {
    let (side, pitch) = (7usize, 4e-6);
    let l = side as f64 * pitch;
    let cylinders: Vec<CylinderSpec> = (0..side * side)
        .map(|i| {
            let jitter = |k: f64| 0.4e-6 * (k * i as f64).sin();
            CylinderSpec {
                center: [
                    (0.5 + (i % side) as f64) * pitch + jitter(12.9),
                    (0.5 + (i / side) as f64) * pitch + jitter(78.2),
                ],
                radius_m: 0.9e-6,
                outer_radius_m: 1.4e-6,
            }
        })
        .collect();
    let substrate = Substrate::Cylinders {
        cylinders: cylinders.clone(),
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: Some(1e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([l, l]),
    };
    let points: Vec<[f64; 3]> = (0..400)
        .map(|i| [(0.618 * i as f64).fract() * l, (0.7549 * i as f64).fract() * l, 0.0])
        .collect();
    // For an axis along z the transverse frame is `u = -y`, `v = x`.
    let in_space: Vec<[f64; 3]> = points.iter().map(|&[u, v, _]| [v, -u, 0.0]).collect();
    for lorentz_radius_m in [None, Some(1.6 * l)] {
        let settings = McSettings {
            field_t: 7.0,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: -0.1,
            lorentz_radius_m,
            ..McSettings::default()
        };
        let got = sample_field_hz(&substrate, &settings, &in_space).unwrap();
        let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
        for (p, &(hz, region)) in points.iter().zip(&got) {
            // Isotropic myelin gives no field in its own lumen; skip the sheaths themselves.
            if region == 1 {
                continue;
            }
            let rings: i32 = if lorentz_radius_m.is_some() { 3 } else { 5 };
            let mut want = 0.0;
            for c in &cylinders {
                let near = |d: f64| d - l * (d / l).round();
                let (x, y) = (near(p[0] - c.center[0]), near(p[1] - c.center[1]));
                for i in -rings..=rings {
                    for j in -rings..=rings {
                        let (x, y) = (x + f64::from(i) * l, y + f64::from(j) * l);
                        let r = x.hypot(y);
                        let weight = lorentz_radius_m
                            .map_or_else(|| taper(r, [1.5 * l, 4.5 * l]), |c| f64::from(r <= c));
                        if r >= 1.4e-6 {
                            let ring = (1.4e-6_f64.powi(2) - 0.9e-6_f64.powi(2)) / (r * r);
                            let cos2 = (y * y - x * x) / (r * r);
                            want += weight * GAMMA_HZ_PER_T * 7.0e-6 * 0.5 * -0.1 * ring * cos2;
                        }
                    }
                }
            }
            worst = worst.max((hz - want).abs());
            largest = largest.max(want.abs());
        }
        assert!(worst < 0.01 * largest, "{lorentz_radius_m:?}: off by {worst} of {largest} Hz");
    }
}

/// A narrow cell needs many images along its short side: the result does not depend on how the
/// same packing is cut into cells.
#[test]
fn field_does_not_depend_on_the_choice_of_cell() {
    let field = |copies: usize| {
        let substrate = Substrate::Cylinders {
            cylinders: (0..copies)
                .map(|i| CylinderSpec {
                    center: [(2 * i + 1) as f64 * 1e-6, 20e-6],
                    radius_m: 0.5e-6,
                    outer_radius_m: 0.8e-6,
                })
                .collect(),
            axis: [0.0, 0.0, 1.0],
            intra_diffusivity_m2_s: 1e-9,
            extra_diffusivity_m2_s: Some(1e-9),
            permeability_m_s: 0.0,
            box_size_m: Some([copies as f64 * 2e-6, 40e-6]),
        };
        let settings = McSettings {
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: -0.1,
            lorentz_radius_m: Some(60e-6),
            ..McSettings::default()
        };
        sample_field_hz(&substrate, &settings, &[[0.05e-6, 22e-6, 0.0], [1.4e-6, 30e-6, 0.0]])
            .unwrap()
    };
    for (a, b) in field(1).iter().zip(field(8)) {
        assert!((a.0 - b.0).abs() < 0.01, "{} against {} Hz", a.0, b.0);
    }
    let mut wide = McSettings { sphere_chi_ppm: 0.1, ..McSettings::default() };
    wide.lorentz_radius_m = Some(1e-3);
    let lattice = sphere(1e-9, 1e-9, 0.0, Some(12e-6));
    assert!(sample_field_hz(&lattice, &wide, &[[6e-6, 0.0, 0.0]]).is_err());
}

/// Relaxation is not diffusion.
#[test]
fn adc_leaves_relaxation_out() {
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.05, 0.0, 0.0], delta_s: 10e-3, big_delta_s: 20e-3 };
    let settings = McSettings { t2_intra_s: Some(0.03), ..set(20_000, 100e-6) };
    let r = simulate(&Substrate::Free { diffusivity_m2_s: 2e-9 }, &pgse, settings).unwrap();
    assert!((r.adc_m2_s / 2e-9 - 1.0).abs() < 0.03, "ADC {}", r.adc_m2_s);
}

fn b_value(seq: &Sequence, dt: f64) -> f64 {
    let schedule = gradient_waveform_from_sequence(seq, dt).unwrap();
    let free = Substrate::Free { diffusivity_m2_s: 1e-9 };
    simulate(&free, &schedule, set(1, dt)).unwrap().b_s_m2
}

/// Slice-selective pulses, crushers in front and block boundaries off the grid leave b alone.
#[test]
fn sequence_schedule_counts_only_what_the_transverse_magnetisation_feels() {
    let (g, delta, wait) = (0.05, 8.013e-3, 12.007e-3);
    let gap = delta + wait;
    let q = 2.0 * PI * GAMMA_HZ_PER_T * g * delta;
    let want = q * q * (gap - delta / 3.0);
    assert!((b_value(&spin_echo(g, delta, wait), 100e-6) / want - 1.0).abs() < 2e-3);

    // A sinc of four lobes: its |B1| integral says 290 degrees, its rotation 180.
    let sinc = |degrees: f64| {
        let n = 200;
        let shape: Vec<f64> = (0..n)
            .map(|i| {
                let x = 4.0 * PI * ((i as f64 + 0.5) / n as f64 - 0.5);
                x.sin() / x
            })
            .collect();
        let dt = 5e-6;
        let scale = degrees / 360.0 / (GAMMA_HZ_PER_T * dt * shape.iter().sum::<f64>());
        let mut rf = block(1.0, 1.0);
        rf.dt = dt;
        rf.b1 = shape.iter().map(|s| (s * scale, 0.0)).collect();
        rf
    };
    for use_ in [RfUse::Refocusing, RfUse::Undefined] {
        let first = if use_ == RfUse::Undefined { use_ } else { RfUse::Excitation };
        let seq = Builder::new()
            .grad_const(5e-3, [0.04, 0.04, 0.0])
            .rf_event(sinc(90.0), 0.0, first)
            .grad_const(delta, [g, 0.0, 0.0])
            .wait(0.5 * wait - 0.5e-3)
            .rf_event(sinc(180.0), 0.0, use_)
            .wait(0.5 * wait - 0.5e-3)
            .grad_const(delta, [g, 0.0, 0.0])
            .read()
            .finish();
        let got = b_value(&seq, 100e-6);
        assert!((got / want - 1.0).abs() < 2e-3, "{use_:?}: b {got:e}, want {want:e}");
    }
    // Three excitations: more than one coherence.
    let steam = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(5e-3)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(5e-3)
        .read()
        .finish();
    assert!(gradient_waveform_from_sequence(&steam, 100e-6).is_err());
}

/// Settings that cannot act are refused, and so is geometry that cannot exist.
#[test]
fn substrates_refuse_what_they_cannot_do() {
    let run =
        |s: &Substrate, set: McSettings| simulate(s, &rest(1e-3, 50e-6), set).map(|r| r.magnitude);
    let base = || set(64, 50e-6);
    assert!(run(&sphere(1e-9, 0.0, 1e-4, None), base()).is_err());
    assert!(run(&cylinder(1e-6, 1.5e-6, [1e-9, 1e-9], 1e-4, 8e-6), base()).is_err());
    let pair = |gap: f64, box_size_m| Substrate::Cylinders {
        cylinders: [2e-6, 2e-6 + gap]
            .map(|x| CylinderSpec { center: [x, 2e-6], radius_m: 1.5e-6, outer_radius_m: 0.0 })
            .to_vec(),
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: Some(1e-9),
        permeability_m_s: 0.0,
        box_size_m,
    };
    assert!(run(&pair(3.1e-6, Some([8e-6; 2])), base()).is_ok());
    assert!(run(&pair(2.9e-6, Some([8e-6; 2])), base()).is_err());
    // Overlap across the border of the cell.
    assert!(run(&pair(5.1e-6, Some([8e-6; 2])), base()).is_err());
    assert!(run(&pair(3.1e-6, None), base()).is_err());
    let bad = pair(0.5e-6, Some([8e-6; 2]));
    assert!(sample_field_hz(&bad, &base(), &[[0.0; 3]]).is_err());
    // Too coarse for the ratio of diffusivities: no probability above one.
    let fast = cylinder(3e-6, 0.0, [1e-12, 3e-9], 1e-3, 8e-6);
    let e = run(&fast, base()).unwrap_err().to_string();
    assert!(e.contains("at most"), "{e}");
    // One step has no middle to refocus in.
    let one = McSettings { refocus_times_s: vec![25e-6], ..base() };
    let free = Substrate::Free { diffusivity_m2_s: 1e-9 };
    assert!(simulate(&free, &rest(50e-6, 50e-6), one).is_err());
    assert!(
        serde_json::from_str::<Substrate>(
            r#"{"kind":"free","diffusivity_m2_s":1e-9,"permeability":1}"#
        )
        .is_err()
    );
}

fn echo_magnitude(substrate: &Substrate, seq: &Sequence, settings: McSettings) -> f64 {
    simulate_sequence(substrate, seq, settings, 1, 0.0, 1.0).unwrap().readouts[0].magnitude
}

/// Gradient of `cycles` turns over the voxel of the test sequences, during 1 ms.
fn turns(cycles: f64) -> f64 {
    cycles / (common::VOXEL * GAMMA_HZ_PER_T * 1e-3)
}

/// Behind crushers only the refocused part of a pulse of angle `beta` is left: `sin^2(beta/2)`,
/// whatever the phase of the pulse.
#[test]
fn a_pulse_that_turns_within_a_step_is_refused() {
    // The phase of the samples turns at 2 kHz: 72 degrees in 0.1 ms.
    let b1 = PI / 2.0 / (vlab::GAMMA * 2e-3);
    let turned = |i: usize| {
        let (s, c) = (2.0 * PI * 2000.0 * (i as f64 + 0.5) * 1e-5).sin_cos();
        (b1 * c, b1 * s)
    };
    let rf = vlab::pulse::Rf { dt: 1e-5, b1: (0..200).map(turned).collect() };
    let seq = Builder::new().rf_event(rf, 0.0, RfUse::Excitation).read().finish();
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    let run = |dt| simulate_sequence(&free, &seq, set(10, dt), 1, 0.0, 1.0);
    let e = run(1e-4).unwrap_err().to_string();
    assert!(e.contains("too coarse"), "{e}");
    assert!(run(1e-5).is_ok());
}

#[test]
fn recovery_without_transverse_decay_is_no_error() {
    let seq = Builder::new().pulse(30.0, 0.0, RfUse::Excitation).wait(5e-3).read().finish();
    let own = McSettings { t1_intra_s: Some(0.02), t1_extra_s: Some(0.02), ..set(10, 1e-4) };
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    assert!(simulate_sequence(&free, &seq, own, 60, 0.0, 1.0).is_ok());
}

#[test]
fn crushers_leave_only_the_refocused_echo() {
    let echo = |beta: f64, phase: f64, axis: usize| {
        let mut g = [0.0; 3];
        g[axis] = turns(8.0);
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(1e-3, g)
            .pulse(beta, phase, RfUse::Refocusing)
            .grad_const(1e-3, g)
            .read()
            .finish()
    };
    for substrate in
        [Substrate::Free { diffusivity_m2_s: 0.0 }, sphere(1e-12, 1e-12, 0.0, Some(12e-6))]
    {
        for beta in [90.0_f64, 120.0, 150.0] {
            for (phase, axis) in [(0.0, 0), (PI / 2.0, 0), (0.3, 1), (0.0, 2)] {
                let got = echo_magnitude(&substrate, &echo(beta, phase, axis), set(4000, 1e-4));
                let want = (beta.to_radians() / 2.0).sin().powi(2);
                assert!((got - want).abs() < 0.005, "{beta} {phase} {axis}: {got} not {want}");
            }
        }
    }
    // Without a voxel nothing can dephase: refused, unless the settings give one.
    let mut bare = echo(120.0, 0.0, 0);
    bare.definitions.clear();
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    let e = simulate_sequence(&free, &bare, set(100, 1e-4), 1, 0.0, 1.0).unwrap_err();
    assert!(e.to_string().contains("voxel_m"), "{e}");
    let own = McSettings { voxel_m: Some([common::VOXEL; 3]), ..set(4000, 1e-4) };
    assert!((echo_magnitude(&free, &bare, own) - 0.75).abs() < 0.005);
    let flat = McSettings { voxel_m: Some([1e-3, 0.0, 1e-3]), ..set(100, 1e-4) };
    assert!(simulate_sequence(&free, &bare, flat, 1, 0.0, 1.0).is_err());
    let mut balanced = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(1e-3);
    balanced.0.definitions.clear();
    assert!(echo_magnitude(&free, &balanced.read().finish(), set(10, 1e-4)) > 0.999);
}

/// The receiver takes out the phase of a place inside the image; further out the voxel dephases
/// as a box does.
#[test]
fn readout_is_the_signal_of_the_voxel() {
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    for (cycles, want) in [(0.4, 1.0), (1.5, 1.0 / (1.5 * PI))] {
        let seq = Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(1e-3, [0.0, turns(cycles), 0.0])
            .read()
            .finish();
        let got = echo_magnitude(&free, &seq, set(2000, 1e-4));
        assert!((got - want).abs() < 2e-3, "{cycles} turns: {got}, want {want}");
    }
}

/// Steady state of a spoiled gradient echo against a chain of isochromats of its own.
#[test]
fn spoiler_sets_the_steady_state() {
    let (flip, tr, t1, t2, cycles) = (20.0_f64, 5e-3_f64, 0.5, 0.05, 400);
    let steady = |places: usize| {
        let (s, c) = flip.to_radians().sin_cos();
        let (e1, e2) = ((-tr / t1).exp(), (-tr / t2).exp());
        let mut sum = [0.0; 2];
        for i in 0..places {
            let (sp, cp) = (2.0 * PI * i as f64 / places as f64).sin_cos();
            let mut m = [0.0, 0.0, 1.0];
            for n in 0..cycles {
                m = [m[0], m[1] * c - m[2] * s, m[1] * s + m[2] * c];
                if n + 1 == cycles {
                    sum[0] += m[0] / places as f64;
                    sum[1] += m[1] / places as f64;
                }
                m = [
                    (m[0] * cp - m[1] * sp) * e2,
                    (m[0] * sp + m[1] * cp) * e2,
                    1.0 + (m[2] - 1.0) * e1,
                ];
            }
        }
        sum[0].hypot(sum[1])
    };
    let settings = McSettings { t1_intra_s: Some(t1), t2_intra_s: Some(t2), ..set(500, 100e-6) };
    let free = Substrate::Free { diffusivity_m2_s: 0.0 };
    for (cycles_over_voxel, places) in [(0.0, 1), (4.0, 1000)] {
        let seq = Builder::new()
            .pulse(flip, 0.0, RfUse::Excitation)
            .read()
            .grad_const(1e-3, [turns(cycles_over_voxel), 0.0, 0.0])
            .wait(tr - 1e-3)
            .finish();
        let r = simulate_sequence(&free, &seq, settings.clone(), cycles, 0.0, 1.0).unwrap();
        let (got, want) = (r.readouts[0].magnitude, steady(places));
        assert!((got / want - 1.0).abs() < 0.01, "{cycles_over_voxel}: {got}, want {want}");
    }
}

/// Water between equal walls that relax on both sides cannot tell whether they let it through.
/// Brownstein and Tarr (1979) give the decay between two such walls.
#[test]
fn surface_relaxation_does_not_depend_on_the_permeability() {
    let (l, d, rho, time) = (2e-6, 3e-9, 1e-5, 20e-3);
    let half = 0.5 * l;
    let want: f64 = (0..5)
        .map(|n| {
            // xi tan xi = rho a / D
            let (mut lo, mut hi) = (f64::from(n) * PI, (f64::from(n) + 0.5) * PI);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let excess = mid * mid.sin() - rho * half / d * mid.cos();
                if excess * mid.cos() > 0.0 { hi = mid } else { lo = mid }
            }
            let xi = 0.5 * (lo + hi);
            let (s, c) = xi.sin_cos();
            2.0 * s * s / (xi * (xi + s * c)) * (-xi * xi * d * time / (half * half)).exp()
        })
        .sum();
    for kappa in [0.0, 2e-4, 1e-3] {
        let substrate = Substrate::ParallelPlates {
            spacing_m: l,
            normal: [1.0, 0.0, 0.0],
            diffusivity_m2_s: d,
            permeability_m_s: kappa,
        };
        let settings = McSettings { surface_relaxivity_m_s: rho, ..set(4000, 20e-6) };
        let r = simulate(&substrate, &rest(time, 20e-6), settings).unwrap();
        let got = r.magnitude;
        assert!((got - want).abs() < 0.003, "kappa {kappa}: {got}, want {want}");
    }

    // Fast exchange: both sides of the wall drain all water, at 2 rho times surface over volume.
    let r = 1e-6;
    let f = |share: f64, dims: f64| (-2.0 * rho * share * dims / r * time).exp();
    let lattice = Substrate::Sphere {
        radius_m: r,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: Some(3e-9),
        permeability_m_s: 1e-3,
        spacing_m: Some(2.4e-6),
    };
    let cases = [
        ("spheres", lattice, f(4.0 / 3.0 * PI / 2.4_f64.powi(3), 3.0)),
        ("cylinders", cylinder(r, 0.0, [2e-9, 3e-9], 1e-3, 2.4e-6), f(PI / 5.76, 2.0)),
    ];
    for (name, substrate, want) in cases {
        let settings = McSettings { surface_relaxivity_m_s: rho, ..set(2000, 10e-6) };
        let got = simulate(&substrate, &rest(time, 10e-6), settings).unwrap().magnitude;
        assert!((got.ln() / want.ln() - 1.0).abs() < 0.03, "{name}: {got}, want {want}");
    }
}

/// Cube or octahedron around the origin with half-diagonal or half-side `a`.
fn solid(cube: bool, a: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    if cube {
        let vertices =
            (0..8).map(|i| [0, 1, 2].map(|k| if (i >> k) & 1 == 1 { a } else { -a })).collect();
        let quads =
            [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
        return (
            vertices,
            quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect(),
        );
    }
    let vertices = vec![
        [a, 0.0, 0.0],
        [-a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, -a, 0.0],
        [0.0, 0.0, a],
        [0.0, 0.0, -a],
    ];
    let triangles = (0..8).map(|i| [i & 1, 2 + (i >> 1 & 1), 4 + (i >> 2)]).collect();
    (vertices, triangles)
}

fn mesh(cube: bool, a: f64, kappa: f64, side: Option<f64>, region: SpawnRegion) -> Substrate {
    let (vertices, triangles) = solid(cube, a);
    Substrate::TriangleMesh {
        vertices,
        triangles,
        diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: kappa,
        spawn_bounds_m: side.map(|s| [[-0.5 * s; 3], [0.5 * s; 3]]),
        spawn_region: region,
        periodic_box_m: None,
    }
}

/// An octahedron fills a sixth of its bounding box, and its water stays in.
#[test]
fn mesh_water_starts_on_the_side_that_was_asked_for() {
    let a = 2e-6;
    let n = 20_000;
    let run = |region, bounds| {
        let substrate = mesh(false, a, 0.0, bounds, region);
        simulate(&substrate, &rest(10e-3, 20e-6), set(n, 20e-6)).unwrap()
    };
    let all = run(SpawnRegion::All, None);
    let se = (1.0_f64 / 6.0 * 5.0 / 6.0 / n as f64).sqrt();
    assert!((intra(&all).1 - 1.0 / 6.0).abs() < 4.0 * se, "{} inside", intra(&all).1);
    let inside = run(SpawnRegion::Intra, None);
    assert_eq!(intra(&inside).1, 1.0);
    // Two independent places: the mean square of each coordinate is a^2 / 10.
    let want = 0.6 * a * a;
    assert!((inside.msd_m2 / want - 1.0).abs() < 0.03, "{} not {want}", inside.msd_m2);
    let outside = run(SpawnRegion::Extra, None);
    assert!(outside.compartments.unwrap().intra.is_none());
    assert!(outside.msd_m2 > 10.0 * want);

    // A lid less: no inside. A box outside the cell holds no water of the cell.
    let mut open = mesh(false, a, 0.0, None, SpawnRegion::Intra);
    if let Substrate::TriangleMesh { triangles, .. } = &mut open {
        triangles.pop();
    }
    assert!(simulate(&open, &rest(1e-3, 50e-6), set(10, 50e-6)).is_err());
    let mut away = mesh(false, a, 0.0, None, SpawnRegion::Intra);
    if let Substrate::TriangleMesh { spawn_bounds_m, .. } = &mut away {
        *spawn_bounds_m = Some([[3e-6; 3], [4e-6; 3]]);
    }
    assert!(simulate(&away, &rest(1e-3, 50e-6), set(10, 50e-6)).is_err());
}

/// Water leaves a cube at `kappa` times surface over volume, and the wall takes its share of the
/// transverse magnetisation on both sides, open or closed.
#[test]
fn mesh_walls_leak_and_relax() {
    let (a, kappa, time) = (5e-6, 1e-5, 10e-3);
    let n = 20_000;
    let r = simulate(
        &mesh(true, a, kappa, None, SpawnRegion::Intra),
        &rest(time, 50e-6),
        set(n, 50e-6),
    )
    .unwrap();
    let want = 1.0 - (-3.0 * kappa / a * time).exp();
    let left = 1.0 - intra(&r).1;
    let se = (want / n as f64).sqrt();
    assert!((left - want).abs() < 4.0 * se, "{left} left, want {want}");

    // A cube of 4 um in water that fills a box of 12 um evenly.
    let (rho, time) = (1e-6, 250e-6);
    let want = 2.0 * rho * 6.0 * 16e-12 * time / 1.728e-15;
    for kappa in [0.0, 1e-3] {
        let settings = McSettings { surface_relaxivity_m_s: rho, ..set(200_000, 5e-6) };
        let substrate = mesh(true, 2e-6, kappa, Some(12e-6), SpawnRegion::All);
        let lost = 1.0 - simulate(&substrate, &rest(time, 5e-6), settings).unwrap().magnitude;
        assert!((lost / want - 1.0).abs() < 0.04, "kappa {kappa}: {lost}, want {want}");
    }
}

/// Water that swaps with the membrane loses its transverse magnetisation however saturated the
/// membrane is. Its Mz settles between recovery towards 1 and exchange towards `1 - s`.
#[test]
fn membrane_exchange_drives_both_components() {
    let (radius, rho_mt, t1, time) = (1e-6, 1e-5, 0.1, 0.3);
    let cell = Substrate::Sphere {
        radius_m: radius,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let k = 3.0 * rho_mt / radius;
    let wait = Builder::new().wait(time).read().finish();
    for s in [0.0, 0.25, 0.5, 1.0] {
        let settings = McSettings {
            surface_mt_rate_m_s: rho_mt,
            mt_saturation: s,
            t1_intra_s: Some(t1),
            ..set(400, 50e-6)
        };
        let schedule = rest(20e-3, 50e-6);
        let transverse = simulate(&cell, &schedule, settings.clone()).unwrap().magnitude;
        let want = (-k * 20e-3).exp();
        assert!((transverse - want).abs() < 0.01, "s {s}: {transverse}, want {want}");
        let mz = simulate_sequence(&cell, &wait, settings, 1, 0.0, 1.0).unwrap().readouts[0].mz;
        let end = (1.0 / t1 + k * (1.0 - s)) / (1.0 / t1 + k);
        let want = end + (1.0 - end) * (-(1.0 / t1 + k) * time).exp();
        assert!((mz - want).abs() < 0.01, "s {s}: Mz {mz}, want {want}");
    }
}

/// Weight that falls smoothly from 1 to 0 between two radii: a lattice sum in circles or
/// spheres without the noise of a sharp edge.
fn taper(r: f64, [from, to]: [f64; 2]) -> f64 {
    0.5 * (1.0 + (PI * ((r - from) / (to - from)).clamp(0.0, 1.0)).cos())
}

/// Without a Lorentz radius the field is that of the whole lattice, also in a narrow cell and
/// with B0 aslant.
#[test]
fn default_field_is_the_lattice_sum() {
    for (lx, ly) in [(5e-6, 5e-6), (4e-6, 16e-6), (16e-6, 4e-6)] {
        let center = [0.3 * lx, 0.45 * ly];
        let substrate = Substrate::Cylinders {
            cylinders: vec![CylinderSpec { center, radius_m: 1.2e-6, outer_radius_m: 1.7e-6 }],
            axis: [0.0, 0.0, 1.0],
            intra_diffusivity_m2_s: 1e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            box_size_m: Some([lx, ly]),
        };
        // Transverse frame `u = -y`, `v = x`.
        let (bu, bv) = (0.8, 0.6);
        let settings = McSettings {
            b0_dir: [bv, -bu, 0.0],
            myelin_chi_iso_ppm: -0.1,
            ..McSettings::default()
        };
        let points: Vec<[f64; 2]> = (0..200)
            .map(|i| [(0.618 * i as f64).fract() * lx, (0.7549 * i as f64).fract() * ly])
            .collect();
        let space: Vec<[f64; 3]> = points.iter().map(|&[u, v]| [v, -u, 0.0]).collect();
        let got = sample_field_hz(&substrate, &settings, &space).unwrap();
        let edge = [20e-6, 80e-6];
        let (nx, ny) = ((edge[1] / lx) as i32 + 1, (edge[1] / ly) as i32 + 1);
        let (mut square, mut total, mut worst) = (0.0, 0.0, 0.0_f64);
        for (p, &(hz, region)) in points.iter().zip(&got) {
            if region == 1 {
                continue;
            }
            let mut want = 0.0;
            for i in -nx..=nx {
                for j in -ny..=ny {
                    let x = p[0] - center[0] + f64::from(i) * lx;
                    let y = p[1] - center[1] + f64::from(j) * ly;
                    let r2 = x * x + y * y;
                    if r2 > 1.7e-6 * 1.7e-6 {
                        let along = x * bu + y * bv;
                        want += taper(r2.sqrt(), edge) * (2.0 * along * along / r2 - 1.0) / r2;
                    }
                }
            }
            want *= GAMMA_HZ_PER_T * 7e-6 * 0.5 * -0.1 * (1.7 * 1.7 - 1.2 * 1.2) * 1e-12;
            square += (hz - want).powi(2);
            total += want * want;
            worst = worst.max((hz - want).abs());
        }
        let error = (square / total).sqrt();
        assert!(error < 0.005, "{lx:e} x {ly:e}: rms {error}, worst {worst} Hz");
    }

    // Spheres.
    let (radius, spacing) = (3e-6, 7e-6);
    let lattice = Substrate::Sphere {
        radius_m: radius,
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: Some(spacing),
    };
    let b = [0.6, 0.0, 0.8];
    let settings = McSettings { sphere_chi_ppm: 0.5, b0_dir: b, ..McSettings::default() };
    let points: Vec<[f64; 3]> = (0..60)
        .map(|i| [0.618, 0.7549, 0.5698].map(|a: f64| ((a * i as f64).fract() - 0.5) * spacing))
        .collect();
    let got = sample_field_hz(&lattice, &settings, &points).unwrap();
    let (mut square, mut total) = (0.0, 0.0);
    for (p, &(hz, _)) in points.iter().zip(&got) {
        let mut want = 0.0;
        for i in 0..29_i32.pow(3) {
            let o = [i % 29, i / 29 % 29, i / 841].map(|k| f64::from(k - 14) * spacing);
            let q: [f64; 3] = std::array::from_fn(|k| p[k] + o[k]);
            let r = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            if r > radius {
                let along = (0..3).map(|k| q[k] * b[k]).sum::<f64>() / r;
                let weight = taper(r, [4.0 * spacing, 13.0 * spacing]);
                want += weight * (radius / r).powi(3) * (3.0 * along * along - 1.0);
            }
        }
        want *= GAMMA_HZ_PER_T * 7e-6 * 0.5 / 3.0;
        square += (hz - want).powi(2);
        total += want * want;
    }
    let error = (square / total).sqrt();
    assert!(error < 0.005, "spheres: rms {error}");
}

/// A step longer than the period of the gradient, or than a sample of the waveform, is divided.
#[test]
fn coarse_steps_still_follow_the_gradient() {
    // Whole periods: q = gamma g sin(omega t) / omega, so b = (gamma g / omega)^2 delta.
    let (g, delta, f) = (0.3, 20e-3, 200.0);
    let want = (GAMMA_HZ_PER_T * g / f).powi(2) * delta;
    for dt in [10e-6, 1e-3, 5e-3] {
        let ogse = GradientSchedule::Ogse {
            g_t_m: [g, 0.0, 0.0],
            delta_s: delta,
            big_delta_s: 25e-3,
            frequency_hz: f,
            cosine: true,
        };
        let free = Substrate::Free { diffusivity_m2_s: 2e-9 };
        let r = simulate(&free, &ogse, set(20_000, dt)).unwrap();
        assert!((r.b_s_m2 / want - 1.0).abs() < 1e-3, "dt {dt}: b {}, want {want}", r.b_s_m2);
        let signal = (-want * 2e-9).exp();
        assert!((r.magnitude - signal).abs() < 4.0 * r.stderr, "dt {dt}: {}", r.magnitude);
    }

    // A steady gradient that is turned once, between closed plates. The spectrum of the position
    // gives the variance of the phase (Neuman 1974), and here the phase stays small.
    let (l, d, g, tau) = (5e-6_f64, 2e-9, 0.15, 20e-3);
    let gamma = 2.0 * PI * GAMMA_HZ_PER_T;
    let half_variance: f64 = (0..20)
        .map(|i| {
            let n = f64::from(2 * i + 1);
            let rate = (n * PI / l).powi(2) * d;
            let echo =
                2.0 * tau - (3.0 - 4.0 * (-rate * tau).exp() + (-2.0 * rate * tau).exp()) / rate;
            (gamma * g * l).powi(2) * 8.0 / (n * PI).powi(4) * echo / rate
        })
        .sum();
    let schedule =
        GradientSchedule::Waveform { dt_s: tau, g_t_m: vec![[g, 0.0, 0.0], [-g, 0.0, 0.0]] };
    let r = simulate(&plates(0.0, l), &schedule, set(20_000, 20e-6)).unwrap();
    let want = (-half_variance).exp();
    assert_eq!(r.steps, 2000);
    assert!((r.magnitude - want).abs() < 0.006, "{}, want {want}", r.magnitude);
    let endless = GradientSchedule::Waveform { dt_s: 1e3, g_t_m: vec![[0.0; 3]; 10] };
    assert!(simulate(&plates(0.0, l), &endless, set(10, 20e-6)).is_err());
}

/// The kurtosis belongs to the gradients: none without them, none for free water, and -3/5 for
/// the difference of two independent uniform places, with or without local fields.
#[test]
fn kurtosis_comes_from_the_gradients_alone() {
    let mut settings = McSettings { sphere_chi_ppm: 0.3, ..set(20_000, 50e-6) };
    let lattice = sphere(2e-9, 2e-9, 0.0, Some(12e-6));
    let still = simulate(&lattice, &rest(5e-3, 50e-6), settings.clone()).unwrap();
    assert_eq!((still.b_s_m2, still.kurtosis_app), (0.0, 0.0));
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.02, 0.0, 0.0], delta_s: 1e-3, big_delta_s: 40e-3 };
    let with = simulate(&lattice, &pgse, settings.clone()).unwrap().kurtosis_app;
    settings.sphere_chi_ppm = 0.0;
    let without = simulate(&lattice, &pgse, settings.clone()).unwrap().kurtosis_app;
    assert!((with - without).abs() < 1e-9, "{with} against {without}");
    let free = Substrate::Free { diffusivity_m2_s: 2e-9 };
    let k = simulate(&free, &pgse, settings.clone()).unwrap().kurtosis_app;
    assert!(k.abs() < 4.0 * (24.0_f64 / 20_000.0).sqrt(), "free: {k}");
    let short =
        GradientSchedule::Pgse { g_t_m: [0.1, 0.0, 0.0], delta_s: 50e-6, big_delta_s: 40e-3 };
    let k = simulate(&plates(0.0, 5e-6), &short, settings).unwrap().kurtosis_app;
    assert!((k + 0.6).abs() < 0.04, "plates: {k}");
}

/// Still water between the cells keeps its signal.
#[test]
fn extracellular_water_can_stand_still() {
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.1, 0.0, 0.0], delta_s: 10e-3, big_delta_s: 20e-3 };
    for substrate in
        [sphere(2e-9, 0.0, 0.0, Some(12e-6)), cylinder(3e-6, 0.0, [2e-9, 0.0], 0.0, 8e-6)]
    {
        let r = simulate(&substrate, &pgse, set(1000, 100e-6)).unwrap();
        let extra = r.compartments.unwrap().extra.unwrap().magnitude;
        assert!((extra - 1.0).abs() < 1e-9, "{extra}");
    }
}

/// A step many times the size of a cell would need more bounces than a step allows.
#[test]
fn steps_far_beyond_the_cell_are_refused() {
    let small = |radius_m| Substrate::Sphere {
        radius_m,
        intra_diffusivity_m2_s: 3e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let run = |s: &Substrate, dt: f64| simulate(s, &rest(200.0 * dt, dt), set(20_000, dt));
    let e = run(&small(20e-9), 10e-6).unwrap_err().to_string();
    assert!(e.contains("at most"), "{e}");
    // At 4.9 radii the water still fills the sphere evenly: 6/5 R^2 between two places.
    let radius = (2.0 * 3e-9 * 10e-6_f64).sqrt() / 4.9;
    let msd = run(&small(radius), 10e-6).unwrap().msd_m2;
    assert!((msd / (1.2 * radius * radius) - 1.0).abs() < 0.015, "{msd}");
    assert!(run(&plates(0.0, 50e-9), 10e-6).is_err());
    assert!(run(&cylinder(50e-9, 0.0, [3e-9, 3e-9], 0.0, 8e-6), 50e-6).is_err());
    let sheath = McSettings {
        myelin_water_density: 0.5,
        myelin_diffusivity_m2_s: Some(3e-9),
        ..set(100, 50e-6)
    };
    let thin = cylinder(2e-6, 2.1e-6, [1e-9, 1e-9], 0.0, 8e-6);
    assert!(simulate(&thin, &rest(1e-3, 50e-6), sheath).is_err());
}

/// The gradient-phase walk refocuses fully and says so when the pulse does not.
#[test]
fn weak_refocusing_is_reported() {
    let warnings = |degrees: f64| {
        let seq = Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .wait(5e-3)
            .pulse(degrees, 0.0, RfUse::Refocusing)
            .wait(5e-3)
            .read()
            .finish();
        sequence_schedule(&seq, 50e-6).unwrap().warnings
    };
    assert!(warnings(180.0).is_empty());
    assert!(warnings(150.0)[0].contains("150 degrees"), "{:?}", warnings(150.0));
}

/// Water between small spheres in a periodic box: the Bloch walkers keep their place in the voxel
/// when they pass a face, and feel the same field of magnetic spheres as the phase walkers.
#[test]
fn bloch_walkers_pass_the_faces_of_a_composite_box() {
    let l = 6e-6;
    let grain = |center_m: [f64; 3], radius_m: f64| CompositeComponent::Sphere {
        name: "grain".into(),
        center_m,
        radius_m,
        diffusivity_m2_s: 0.0,
        permeability_m_s: 0.0,
        t1_s: None,
        t2_s: None,
        m0: 0.0,
        b0_offset_hz: 0.0,
    };
    let boxed = |components| Substrate::Composite {
        components,
        extra_diffusivity_m2_s: 2e-9,
        extra_t1_s: None,
        extra_t2_s: None,
        extra_m0: 1.0,
        spawn_bounds_m: Some([[0.0; 3], [l; 3]]),
        periodic_box_m: Some([l; 3]),
    };
    let seq = spin_echo(0.05, 4e-3, 6e-3);
    let bloch = |s: &Substrate, set: McSettings| {
        let [re, im] = simulate_sequence(s, &seq, set, 1, 0.0, 1.0).unwrap().readouts[0].signal;
        re.hypot(im)
    };
    let free = bloch(&Substrate::Free { diffusivity_m2_s: 2e-9 }, set(4000, 50e-6));
    let almost_free = bloch(&boxed(vec![grain([3e-6; 3], 0.1e-6)]), set(4000, 50e-6));
    assert!((almost_free - free).abs() < 0.03, "{almost_free} against {free}");

    let magnets = boxed(vec![grain([0.2e-6, 3e-6, 1e-6], 1e-6), grain([3.5e-6; 3], 1.2e-6)]);
    let magnetic = McSettings { sphere_chi_ppm: 8.0, ..set(4000, 20e-6) };
    let gre = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(6e-3).read().finish();
    let readout = &simulate_sequence(&magnets, &gre, magnetic.clone(), 1, 0.0, 1.0).unwrap();
    let [re, im] = readout.readouts[0].signal;
    let want = simulate(&magnets, &rest(6e-3, 20e-6), magnetic).unwrap();
    assert!(want.magnitude < 0.8, "{}", want.magnitude);
    assert!((re.hypot(im) - want.magnitude).abs() < 0.04, "{} vs {}", re.hypot(im), want.magnitude);
}
