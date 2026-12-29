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
// Round 3 Feature 5b: 3D Biot-Savart Coil Fields (B1+, B1-)
// =========================================================================

#[test]
fn biot_savart_matches_analytic_loop_ampere_and_divergence_free() {
    use vlab::hardware::coil::{
        BiotSavartOptions, CoilElement, LoopArraySpec, WireSegment, build_loop_array,
        evaluate_array, evaluate_element, evaluate_segments,
    };

    let opts =
        BiotSavartOptions { wire_radius_m: 0.0, rf_wavelength_m: None, ..Default::default() };

    // 1. Exact circular loop on-axis formula: Bz(0,0,z) = mu_0 * I * R^2 / (2 * (R^2 + z^2)^(3/2))
    let r = 0.05;
    let current = 2.5;
    let loop_el = CoilElement::CircularLoop {
        center: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        radius_m: r,
        segments: 256,
        current: [current, 0.0],
    };
    let zs = [0.0, 0.025, 0.05, 0.12];
    let pts: Vec<[f64; 3]> = zs.iter().map(|&z| [0.0, 0.0, z]).collect();
    let res = evaluate_element(&loop_el, &pts, opts).expect("loop eval");
    let mu0 = 4.0 * std::f64::consts::PI * 1e-7;
    for (&z, f) in zs.iter().zip(&res) {
        let bz_exact = mu0 * current * r * r / (2.0 * (r * r + z * z).powf(1.5));
        assert!(
            (f.b_t[2][0] - bz_exact).abs() / bz_exact < 2e-4,
            "z={z}: got {:.8e}, exact {:.8e}",
            f.b_t[2][0],
            bz_exact
        );
        assert!(f.b_t[0][0].abs() < 1e-14 && f.b_t[1][0].abs() < 1e-14);
    }

    // 2. Long straight wire matches Ampère's law B_phi = mu_0 I / (2 pi d)
    let wire = vec![WireSegment { a: [0.0, 0.0, -50.0], b: [0.0, 0.0, 50.0], current: [1.0, 0.0] }];
    let d = 0.03;
    let wf = evaluate_segments(&wire, &[[d, 0.0, 0.0]], opts).expect("wire");
    let b_ampere = mu0 / (2.0 * std::f64::consts::PI * d);
    assert!((wf[0].b_t[1][0] - b_ampere).abs() / b_ampere < 1e-6);

    // 3. Maxwell's div(B) = 0 off-wire via central differences
    let p0 = [0.015, -0.022, 0.031];
    let h = 1e-6;
    let dpts = [
        [p0[0] + h, p0[1], p0[2]],
        [p0[0] - h, p0[1], p0[2]],
        [p0[0], p0[1] + h, p0[2]],
        [p0[0], p0[1] - h, p0[2]],
        [p0[0], p0[1], p0[2] + h],
        [p0[0], p0[1], p0[2] - h],
    ];
    let df = evaluate_element(&loop_el, &dpts, opts).expect("div pts");
    let div_b = (df[0].b_t[0][0] - df[1].b_t[0][0] + df[2].b_t[1][0] - df[3].b_t[1][0]
        + df[4].b_t[2][0]
        - df[5].b_t[2][0])
        / (2.0 * h);
    let b_scale = df[0].b_t[2][0].abs() / r;
    assert!(div_b.abs() / b_scale < 1e-8, "div(B) non-zero: {div_b:.3e}");

    // 4. Quadrature birdcage produces strongly circularly polarized B1+ at centre (|B1+| >> |B1-|)
    let bc = CoilElement::Birdcage {
        radius_m: 0.14,
        length_m: 0.24,
        rungs: 16,
        quadrature: true,
        z_center_m: 0.0,
        current: [1.0, 0.0],
    };
    let bc_c = evaluate_element(&bc, &[[0.0, 0.0, 0.0]], BiotSavartOptions::default()).expect("bc");
    let b1p = bc_c[0].b1_plus_t[0].hypot(bc_c[0].b1_plus_t[1]);
    let b1m = bc_c[0].b1_minus_t[0].hypot(bc_c[0].b1_minus_t[1]);
    assert!(b1p > 1e-6 && b1m / b1p < 1e-6, "birdcage polarization: b1p={b1p:.3e}, b1m={b1m:.3e}");

    // 5. 8-channel loop array symmetry + wire regularization (no NaN right on wire)
    let arr = build_loop_array(LoopArraySpec {
        channels: 8,
        ring_radius_m: 0.14,
        loop_radius_m: 0.055,
        z_center_m: 0.0,
        segments_per_loop: 48,
    })
    .expect("8ch");
    let af =
        evaluate_array(&arr, &[[0.0, 0.0, 0.0], [0.14, 0.0, 0.055]], BiotSavartOptions::default())
            .expect("eval 8ch");
    let c0_mag = af[0][0].b1_plus_t[0].hypot(af[0][0].b1_plus_t[1]);
    for ch in &af {
        let m = ch[0].b1_plus_t[0].hypot(ch[0].b1_plus_t[1]);
        assert!((m - c0_mag).abs() / c0_mag < 1e-10);
        assert!(ch[1].b1_plus_t[0].is_finite() && ch[1].b1_plus_t[1].is_finite());
    }

    // 6. Adversarial guards
    assert!(evaluate_element(&loop_el, &[[f64::NAN, 0.0, 0.0]], opts).is_err());
    assert!(
        build_loop_array(LoopArraySpec {
            channels: 0,
            ring_radius_m: 0.14,
            loop_radius_m: 0.05,
            z_center_m: 0.0,
            segments_per_loop: 32,
        })
        .is_err()
    );
}

/// Every point of a circular loop is equally far from its axis, so the retarded field there has a
/// closed form. A straight wire of one segment gives the sum over short pieces.
#[test]
fn a_travelling_field_is_that_of_a_loop_and_of_a_long_wire() {
    use vlab::hardware::coil::{
        BiotSavartOptions, CoilElement, WireSegment, evaluate_element, evaluate_segments,
    };
    let lambda = 0.12;
    let k = 2.0 * std::f64::consts::PI / lambda;
    let opts = BiotSavartOptions {
        wire_radius_m: 0.0,
        rf_wavelength_m: Some(lambda),
        ..Default::default()
    };
    // (1 - i x) exp(i x)
    let wave = |x: f64| [x.cos() + x * x.sin(), x.sin() - x * x.cos()];
    let radius = 0.05;
    let el = CoilElement::CircularLoop {
        center: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        radius_m: radius,
        segments: 512,
        current: [1.0, 0.0],
    };
    let depths = [0.0, 0.02, 0.05, 0.10, 0.15];
    let on_axis = evaluate_element(&el, &depths.map(|z| [0.0, 0.0, z]), opts).unwrap();
    for (z, f) in depths.iter().zip(&on_axis) {
        let d = (radius * radius + z * z).sqrt();
        let size = 2e-7 * std::f64::consts::PI * radius * radius / d.powi(3);
        for (got, want) in f.b_t[2].iter().zip(wave(k * d)) {
            assert!((got - size * want).abs() < 1e-3 * size, "z {z}: {got:e} {:e}", size * want);
        }
    }

    let half = 0.1;
    let wire = [WireSegment { a: [0.13, 0.0, -half], b: [0.13, 0.0, half], current: [1.0, 0.0] }];
    let at = [[0.03, 0.0, 0.0], [0.10, 0.0, 0.0], [0.125, 0.0, 0.04]];
    for (p, f) in at.iter().zip(evaluate_segments(&wire, &at, opts).unwrap()) {
        let (n, x) = (20_000, p[0] - 0.13);
        let dz = 2.0 * half / n as f64;
        let mut by = [0.0; 2];
        for i in 0..n {
            let z = p[2] + half - (i as f64 + 0.5) * dz;
            let r = (x * x + z * z).sqrt();
            let w = wave(k * r);
            by = [0, 1].map(|c| by[c] + 1e-7 * x * dz / r.powi(3) * w[c]);
        }
        let size = by[0].hypot(by[1]);
        let miss = (f.b_t[1][0] - by[0]).hypot(f.b_t[1][1] - by[1]);
        assert!(miss < 2e-3 * size, "{p:?}: {:?} {by:?}", f.b_t[1]);
    }
    let long = [WireSegment { a: [0.0; 3], b: [1e4, 0.0, 0.0], current: [1.0, 0.0] }];
    assert!(evaluate_segments(&long, &at, opts).is_err());
}

/// The flux that a turning dipole sends through a small loop, from the field of the dipole, is the
/// conjugate of `B1-` that the loop makes at the dipole.
#[test]
fn a_coil_receives_with_the_conjugate_of_b1_minus() {
    use vlab::hardware::coil::{BiotSavartOptions, CoilElement, evaluate_element};
    let lambda = 0.12;
    let k = 2.0 * std::f64::consts::PI / lambda;
    let (normal, radius) = ([0.6, 0.64, 0.48], 5e-4);
    let segments = 64;
    let el = CoilElement::CircularLoop {
        center: [0.0; 3],
        normal,
        radius_m: radius,
        segments,
        current: [1.0, 0.0],
    };
    let turn = 2.0 * std::f64::consts::PI / segments as f64;
    let area = 0.5 * segments as f64 * radius * radius * turn.sin();
    // Clockwise around B0 with exp(-i omega t): m = (1, -i, 0).
    let m = [[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]];
    let mul = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let opts = BiotSavartOptions {
        wire_radius_m: 0.0,
        rf_wavelength_m: Some(lambda),
        ..Default::default()
    };
    for p in [[0.03, 0.0, 0.0], [0.0, -0.05, 0.02], [0.04, 0.03, -0.06], [-0.02, 0.07, 0.01]] {
        let r = p.iter().map(|v| v * v).sum::<f64>().sqrt();
        let n = p.map(|v| -v / r); // from the dipole to the loop
        let along = [0, 1].map(|c| (0..3).map(|a| n[a] * m[a][c]).sum::<f64>());
        let x = k * r;
        let mut flux = [0.0; 2];
        for a in 0..3 {
            let far = [0, 1].map(|c| x * x * (m[a][c] - n[a] * along[c]));
            let near = [0, 1].map(|c| 3.0 * n[a] * along[c] - m[a][c]);
            let near = mul(near, [1.0, -x]);
            for c in 0..2 {
                flux[c] += normal[a] * area * 1e-7 / r.powi(3) * (far[c] + near[c]);
            }
        }
        let flux = mul(flux, [x.cos(), x.sin()]);
        let f = evaluate_element(&el, &[p], opts).unwrap()[0];
        let got = [2.0 * f.b1_minus_t[0], -2.0 * f.b1_minus_t[1]];
        let miss = (got[0] - flux[0]).hypot(got[1] - flux[1]);
        assert!(miss < 2e-3 * flux[0].hypot(flux[1]), "{p:?}: {got:?} {flux:?}");
    }
}

/// The pathway solvers against isochromats, where one shortcut in either of them used to fail.
mod pathways {
    use super::common::Builder;
    use std::f64::consts::PI;
    use vlab::{
        compartment::{self, BoundExchange, BoundPool, VoxelModel, WaterExchange, WaterPool},
        mt::TwoPool,
        pdg::{self, PdgSettings},
        pulse::block,
        seq::{RfUse, Sequence},
        signal::{self, Program, Settings, Spread},
        tissue::Tissue,
    };

    fn pool(name: &str, fraction: f64, [t1, t2, t2star]: [f64; 3]) -> WaterPool {
        WaterPool {
            name: name.into(),
            fraction,
            t1,
            t2,
            t2star,
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }
    }

    fn voxel(water: Vec<WaterPool>) -> VoxelModel {
        VoxelModel {
            name: "test".into(),
            m0: 1.0,
            water,
            bound: vec![],
            water_exchange: vec![],
            bound_exchange: vec![],
        }
    }

    fn spins(seq: &Sequence, pools: &TwoPool, r2_prime: f64, spins: usize) -> signal::Signal {
        let spread = if r2_prime > 0.0 { Spread::Lorentz(r2_prime) } else { Spread::Same(0.0) };
        let set = Settings { cycles: Some(1), spins, spread, ..Settings::default() };
        signal::simulate(&Program::new(seq).unwrap(), pools, &set).unwrap()
    }

    fn once() -> compartment::Settings {
        compartment::Settings { cycles: Some(1), ..Default::default() }
    }

    /// 90, wait, 90: the first pulse leaves the second only transverse magnetisation, which a
    /// gradient has wound up by part of a turn.
    fn stored() -> Sequence {
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .spoil(2e-3, 0.3)
            .wait(8e-3)
            .pulse(90.0, 0.0, RfUse::Excitation)
            .read()
            .finish()
    }

    #[test]
    fn a_cut_pulse_keeps_the_transverse_part_of_the_bound_pool() {
        // A pulse of 10 ms is cut for T2'; the bound pool forgets in 0.1 ms. In the second case the
        // pulse is stronger for the bound pool, whose resonance then lies elsewhere.
        let tissue = Tissue::water(1.0, 1.2, 0.05, 0.02);
        let run = |k_bound_to_water, wait, shift| {
            let pools = TwoPool {
                bound_fraction: 0.2,
                k_bound_to_water,
                r1_bound: 1.0,
                t2_bound: 1e-4,
                bound_freq_offset_hz: shift,
                ..tissue.pools
            };
            let mut seq = Builder::new();
            seq = seq.rf_event(block(10e-3, 180.0), 0.0, RfUse::Inversion).read();
            if wait > 0.0 {
                seq = seq.wait(wait);
            }
            let seq = seq.pulse(90.0, 0.0, RfUse::Excitation).read().finish();
            let want = spins(&seq, &pools, 30.0, 1 << 14);
            let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
            let got = pdg::simulate(&seq, &pools, 30.0, &set).unwrap();
            for (got, want) in got.longitudinal.iter().zip(&want.longitudinal) {
                assert!((got - want).abs() < 2e-3, "{shift}: {got} {want}");
            }
            for (got, want) in got.transverse.iter().zip(&want.transverse) {
                assert!((got[0] - want.0).hypot(got[1] - want.1) < 2e-3, "{got:?} {want:?}");
            }
            got.transverse[1]
        };
        run(20.0, 0.0, 0.0);
        let ([a, b], [c, d]) = (run(60.0, 30e-3, 0.0), run(60.0, 30e-3, 2500.0));
        // Three times the margin above, so that a forgotten shift would show.
        assert!((a - c).hypot(b - d) > 6e-3, "the shift spares the bound pool: {a} {b} {c} {d}");
    }

    #[test]
    fn a_strong_pulse_with_dephasing_follows_the_line() {
        // More than 1.5 pi in 10 ms, too strong to cut around its longitudinal reference.
        let seq = Builder::new()
            .rf_event(block(10e-3, 274.0), 0.0, RfUse::Inversion)
            .wait(1e-3)
            .read()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .read()
            .finish();
        let times = [2.7, 0.055, 0.0332];
        let pools = Tissue::water(1.0, times[0], times[1], times[1]).pools;
        let want = spins(&seq, &pools, 1.0 / times[2] - 1.0 / times[1], 1 << 14);
        let got =
            compartment::simulate(&seq, &voxel(vec![pool("w", 1.0, times)]), &once()).unwrap();
        for (got, want) in got.total.iter().zip(&want.transverse) {
            assert!((got.0 - want.0).hypot(got.1 - want.1) < 1e-3, "{got:?} {want:?}");
        }
    }

    #[test]
    fn longitudinal_magnetisation_counts_the_stored_pathways() {
        let seq = stored();
        for t2star in [0.05, 0.03] {
            let pools = Tissue::water(1.0, 1.0, 0.05, t2star).pools;
            let want = spins(&seq, &pools, 1.0 / t2star - 20.0, 1 << 14).longitudinal[0];
            let model = voxel(vec![pool("w", 1.0, [1.0, 0.05, t2star])]);
            let got = compartment::simulate(&seq, &model, &once()).unwrap().longitudinal[0][0];
            assert!(want < -0.3 && (got - want).abs() < 2e-3, "{t2star}: {got} {want}");
        }
        // With a bound pool, per pool.
        let pools = TwoPool {
            bound_fraction: 0.2,
            k_bound_to_water: 40.0,
            r1_bound: 1.0,
            t2_bound: 1e-5,
            ..Tissue::water(1.0, 1.0, 0.05, 0.05).pools
        };
        let want = spins(&seq, &pools, 0.0, 1 << 14).longitudinal[0];
        let mut model = voxel(vec![pool("w", 1.0, [1.0, 0.05, 0.05])]);
        model.bound.push(BoundPool {
            name: "b".into(),
            pool_ratio: 0.25,
            r1: 1.0,
            t2: 1e-5,
            lineshape: compartment::Lineshape::Lorentz,
            freq_offset_hz: 0.0,
            ..BoundPool::default()
        });
        model.bound_exchange.push(BoundExchange { bound: 0, water: 0, rate_bound_to_water: 40.0 });
        let got = compartment::simulate(&seq, &model, &once()).unwrap().longitudinal[0][0];
        assert!((got - want).abs() < 2e-3, "with a bound pool: {got} {want}");
    }

    /// A balanced train whose intervals differ, so that every pathway has its own dephasing time.
    fn uneven_train() -> Sequence {
        let mut seq = Builder::new().pulse(20.0, 0.0, RfUse::Excitation).wait(2.5e-3);
        for i in 0..32 {
            let wait = 2.5e-3 + 1e-5 * f64::from(i * 37 % 100);
            seq = seq.pulse(40.0, PI * f64::from((i + 1) % 2), RfUse::Excitation).wait(wait);
            if i == 31 {
                seq = seq.read();
            }
            seq = seq.wait(wait);
        }
        seq.finish()
    }

    #[test]
    fn dephasing_time_does_not_split_states_without_t2_prime() {
        let seq = uneven_train();
        let pools = Tissue::water(1.0, 1.0, 0.05, 0.05).pools;
        let want = spins(&seq, &pools, 0.0, 64).transverse[0];
        let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
        let got = pdg::simulate(&seq, &pools, 0.0, &set).unwrap();
        assert!(got.peak_states < 16, "{}", got.peak_states);
        let [x, y] = got.transverse[0];
        assert!((x - want.0).hypot(y - want.1) < 1e-6, "{x} {y} {want:?}");
    }

    #[test]
    fn a_lossy_state_cap_is_reported_and_stops() {
        let seq = uneven_train();
        let pools = Tissue::water(1.0, 1.0, 0.05, 0.045).pools;
        let set = PdgSettings { max_states: 64, ..PdgSettings::default() };
        let got = pdg::simulate(&seq, &pools, 1.0 / 0.045 - 20.0, &set).unwrap();
        assert!(got.pruned_bound > 1e-2 && !got.within_tolerance, "{got:?}");
        assert!(got.cycles_run < 40, "{}", got.cycles_run);
    }

    #[test]
    fn a_steady_state_over_the_line_has_arrived() {
        // Unequal T2' in exchange: every frequency has its own steady state.
        let seq = Builder::new()
            .pulse(30.0, 0.0, RfUse::Excitation)
            .wait(4e-3)
            .read()
            .wait(18e-3)
            .spoil(3e-3, 4.0)
            .finish();
        let mut model =
            voxel(vec![pool("a", 0.2, [1.0, 0.015, 0.008]), pool("b", 0.8, [2.0, 0.06, 0.04])]);
        model.water[0].freq_offset_hz = 10.0;
        model.water_exchange.push(WaterExchange { from: 0, to: 1, rate: 10.0 });
        let run = |cycles| {
            let set = compartment::Settings { cycles, ..Default::default() };
            compartment::simulate(&seq, &model, &set).unwrap().total[0]
        };
        let (got, want) = (run(None), run(Some(900)));
        assert!((got.0 - want.0).hypot(got.1 - want.1) < 2e-5, "{got:?} {want:?}");
    }

    #[test]
    fn exchange_too_fast_for_the_memory_is_refused() {
        let mut model =
            voxel(vec![pool("a", 0.5, [1.0, 0.05, 0.05]), pool("b", 0.5, [1.0, 0.05, 0.05])]);
        for (w, d) in model.water.iter_mut().zip([1e-9, 2e-9]) {
            w.diffusion = [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]];
        }
        model.water_exchange.push(WaterExchange { from: 0, to: 1, rate: 5e9 });
        let e = compartment::simulate(&stored(), &model, &once()).unwrap_err();
        assert!(e.to_string().contains("merge the pools"), "{e}");
    }
}
