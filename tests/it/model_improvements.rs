//! Targeted integration tests for the five tissue- and protocol-model improvements:
//! 1. Super-Lorentz lineshape in `vlab::signal` and `vlab::image`.
//! 2. Asymmetric macromolecular MT (`-2.34 ppm`) + azimuthal myelin sheath (`myelin_fibre_asym`)
//!    and intracortical myelin water (`gm_myelin`).
//! 4. 3-pool permeable soma + neurite exchange (`sandix_ex_gm`).
//! 5. Multi-B1 7T CEST/NOE presets (`cest_7t_gm`, `cest_7t_wm`).

use crate::common;

use common::{Builder, mag};
use std::{f64::consts::PI, path::Path};
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, Lineshape, PresetOptions, Settings as CSettings, VoxelModel},
    hardware::motion::{DynamicB0Drift, MotionModel},
    image::{ImagePhantom, ImageSettings, ReconMethod, simulate_image},
    pulse::{Rf, block},
    seq::RfUse,
    signal::{Program, Settings as SSettings, simulate as simulate_signal},
    tissue::{self, Tissue},
};

fn gm_super_lorentz_tissue() -> Tissue {
    let mut t = tissue::load(Path::new("data/brain_7t.csv")).unwrap()["GM"];
    t.pools.t2_bound = 12e-6;
    t.t2star = t.t2;
    t
}

#[test]
fn signal_and_image_super_lorentz_match_compartment_off_resonance() {
    let gm = gm_super_lorentz_tissue();

    // 200 ms CW off-resonance saturation at +2000 Hz (5 uT) -> spoiler -> 90 deg hard readout.
    let dur = 0.2;
    let b1_t = 5e-6;
    let sat = Rf { dt: dur, b1: vec![(b1_t, 0.0)] };
    let exc = block(10e-6, 90.0);
    let seq = Builder::new()
        .rf_event(sat, 2000.0, RfUse::Saturation)
        .spoil(2e-3, 8.0)
        .rf_event(exc, 0.0, RfUse::Excitation)
        .read()
        .finish();
    let prog = Program::new(&seq).unwrap();

    for &(b0_hz, b1_rel) in &[(0.0, 1.0), (1500.0, 0.8), (-1500.0, 1.1)] {
        let s_sl = simulate_signal(
            &prog,
            &gm.pools,
            &SSettings {
                b0: b0_hz,
                b1: b1_rel,
                cycles: Some(1),
                lineshape: Lineshape::SuperLorentz,
                ..Default::default()
            },
        )
        .unwrap();
        let s_lor = simulate_signal(
            &prog,
            &gm.pools,
            &SSettings {
                b0: b0_hz,
                b1: b1_rel,
                cycles: Some(1),
                lineshape: Lineshape::Lorentz,
                ..Default::default()
            },
        )
        .unwrap();
        let model_sl =
            VoxelModel::from_two_pool("GM", 1.0, gm.t2, &gm.pools, Lineshape::SuperLorentz);
        let c_sl = compartment::simulate(
            &seq,
            &model_sl,
            &CSettings { b0: b0_hz, b1: b1_rel, cycles: Some(1), ..Default::default() },
        )
        .unwrap();

        let sig_sl = mag(s_sl.transverse[0]);
        let sig_lor = mag(s_lor.transverse[0]);
        let sig_comp = mag(c_sl.total[0]);
        assert!(
            (sig_sl - sig_comp).abs() < 1e-5,
            "b0={b0_hz}, b1={b1_rel}: signal_sl={sig_sl} vs comp_sl={sig_comp}"
        );
        // At 12 us T2b and +/-500..3500 Hz offset, Super-Lorentz absorption differs markedly
        // from Lorentzian absorption.
        assert!(
            (sig_sl - sig_lor).abs() > 0.02,
            "expected clear Lorentz vs Super-Lorentz separation at b0={b0_hz}: lor={sig_lor}, sl={sig_sl}"
        );

        // Also check `vlab::image` (both nominal cached and non-nominal uncached paths).
        // Use a non-spoiled sequence for single-spin image phantom so spoiler dephasing doesn't
        // depend on sub-voxel count.
        let seq_img = Builder::new()
            .rf_event(Rf { dt: dur, b1: vec![(b1_t, 0.0)] }, 2000.0, RfUse::Saturation)
            .wait(2e-3)
            .rf_event(block(10e-6, 90.0), 0.0, RfUse::Excitation)
            .read()
            .finish();
        let prog_img = Program::new(&seq_img).unwrap();
        let s_img_ref = simulate_signal(
            &prog_img,
            &gm.pools,
            &SSettings {
                b0: b0_hz,
                b1: b1_rel,
                cycles: Some(1),
                lineshape: Lineshape::SuperLorentz,
                ..Default::default()
            },
        )
        .unwrap();
        let phantom = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [1e-3, 1e-3, 1e-3],
            tissues: vec![Tissue { m0: 1.0, ..gm }],
            m0: vec![1.0],
            tissue_idx: vec![0],
            b0_hz: vec![b0_hz],
            b1_rel: vec![b1_rel],
            coil_maps: vec![],
            tx_maps: vec![],
            diffusion_um2_ms: vec![],
            spectral_components: vec![],
            ..ImagePhantom::default()
        };
        let img = simulate_image(
            &seq_img,
            &phantom,
            &ImageSettings {
                one_pool: false,
                lineshape: Lineshape::SuperLorentz,
                recon: ReconMethod::None,
                ..Default::default()
            },
        )
        .unwrap();
        let k = img.kspace.as_ref().unwrap()[0][0];
        let sig_img = k[0].hypot(k[1]);
        let sig_ref = mag(s_img_ref.transverse[0]);
        assert!(
            (sig_img - sig_ref).abs() < 1e-9,
            "image vs signal Super-Lorentz mismatch at b0={b0_hz}, b1={b1_rel}: img={sig_img}, ref={sig_ref}"
        );
    }
}

/// A field that changes during an even pulse comes from the drift or the motion, which the waveform
/// and the gradient do not show. The image engine once took all even samples together at the field
/// of the first one. A ripple of a millionth on B1 forces every sample to be stepped by itself.
#[test]
fn image_super_lorentz_follows_a_field_that_changes_during_an_even_pulse() {
    let gm = gm_super_lorentz_tissue();
    let phantom = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [1e-3; 3],
        tissues: vec![Tissue { m0: 1.0, ..gm }],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: vec![0.0],
        b1_rel: vec![1.0],
        coil_maps: vec![],
        tx_maps: vec![],
        diffusion_um2_ms: vec![],
        spectral_components: vec![],
        ..ImagePhantom::default()
    };
    let (n, dt) = (1000, 1e-5);
    let rippled = |ripple: f64| {
        let wave =
            |i: usize| (5e-6 * (1.0 + if i.is_multiple_of(2) { ripple } else { -ripple }), 0.0);
        Rf { dt, b1: (0..n).map(wave).collect() }
    };
    let drift = ImageSettings {
        b0_drift: Some(DynamicB0Drift { base_hz: 300.0, freq_hz: 40.0, ..Default::default() }),
        ..Default::default()
    };
    let motion = ImageSettings {
        motion: Some(MotionModel::Linear { velocity_m_s: [0.5, 0.0, 0.0], accel_m_s2: [0.0; 3] }),
        ..Default::default()
    };
    for (label, set) in [("drift", drift), ("motion", motion)] {
        for lineshape in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
            let signal = |ripple: f64| {
                let mut seq = Builder::new()
                    .rf_event(rippled(ripple), 0.0, RfUse::Excitation)
                    .read()
                    .finish();
                if label == "motion" {
                    let t = n as f64 * dt;
                    seq.gradients.push(vec![(0.0, 1e-3), (t, 1e-3)]);
                    seq.blocks[0].gradients[0] = Some(0);
                }
                let set = ImageSettings { lineshape, recon: ReconMethod::None, ..set.clone() };
                simulate_image(&seq, &phantom, &set).unwrap().kspace.unwrap()[0][0]
            };
            let (even, single) = (signal(0.0), signal(1e-6));
            let gap = (even[0] - single[0]).hypot(even[1] - single[1]);
            assert!(gap < 1e-5, "{label} {lineshape:?}: {even:?} against {single:?}");
        }
    }
}

#[test]
fn signal_super_lorentz_shaped_pulse_and_moving_spin_match_reference() {
    let gm = gm_super_lorentz_tissue();

    // Shaped Gaussian off-resonance MT pulse (10 ms, 1000 samples at 10 us, peak 8 uT, +1500 Hz
    // baked into the complex waveform as `seq::read` does for multi-sample pulses).
    let n = 1000usize;
    let dt = 1e-5;
    let freq_hz = 1500.0;
    let b1: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) / n as f64 - 0.5;
            let amp = 8e-6 * (-18.0 * x * x).exp();
            let ph = 2.0 * PI * freq_hz * (i as f64 + 0.5) * dt;
            (amp * ph.cos(), amp * ph.sin())
        })
        .collect();
    let sat = Rf { dt, b1 };
    let seq = Builder::new()
        .rf_event(sat, 0.0, RfUse::Saturation)
        .spoil(2e-3, 8.0)
        .rf_event(block(10e-6, 90.0), 0.0, RfUse::Excitation)
        .read()
        .finish();
    let prog = Program::new(&seq).unwrap();

    let s_sl = simulate_signal(
        &prog,
        &gm.pools,
        &SSettings { cycles: Some(1), lineshape: Lineshape::SuperLorentz, ..Default::default() },
    )
    .unwrap();
    let model_sl = VoxelModel::from_two_pool("GM", 1.0, gm.t2, &gm.pools, Lineshape::SuperLorentz);
    let c_sl = compartment::simulate(
        &seq,
        &model_sl,
        &CSettings { cycles: Some(1), ..Default::default() },
    )
    .unwrap();
    assert!(
        (mag(s_sl.transverse[0]) - mag(c_sl.total[0])).abs() < 1e-4,
        "shaped pulse SL mismatch: signal={} vs comp={}",
        mag(s_sl.transverse[0]),
        mag(c_sl.total[0])
    );

    // Moving spin (diffusion = 1e-9 m^2/s) with no gradient during pulse must match static spin.
    let s_mov = simulate_signal(
        &prog,
        &gm.pools,
        &SSettings {
            cycles: Some(1),
            diffusion: 1e-9,
            lineshape: Lineshape::SuperLorentz,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (mag(s_mov.transverse[0]) - mag(s_sl.transverse[0])).abs() < 5e-4,
        "moving vs static SL mismatch: mov={} vs static={}",
        mag(s_mov.transverse[0]),
        mag(s_sl.transverse[0])
    );

    // Pure 1-pool water (bound_fraction == 0) must give identical signal for Lorentz & SuperLorentz.
    let water = Tissue::water(1.0, 1.5, 0.08, 0.08).pools;
    let w_lor = simulate_signal(
        &prog,
        &water,
        &SSettings { cycles: Some(1), lineshape: Lineshape::Lorentz, ..Default::default() },
    )
    .unwrap();
    let w_sl = simulate_signal(
        &prog,
        &water,
        &SSettings { cycles: Some(1), lineshape: Lineshape::SuperLorentz, ..Default::default() },
    )
    .unwrap();
    assert!((mag(w_lor.transverse[0]) - mag(w_sl.transverse[0])).abs() < 1e-12);
}

#[test]
fn myelin_sheath_azimuthal_bins_and_asymmetric_presets() {
    let csv = Path::new("data/compartments.csv");

    // 1. Azimuthal bins must preserve the exact Wharton-Bowtell mean frequency at every angle,
    //    have zero spread parallel to B0 (0 deg), and positive spread perpendicular to B0 (90 deg).
    for &deg in &[0.0_f64, 30.0, 54.7, 90.0] {
        let rad = deg.to_radians();
        let axis = [rad.sin(), 0.0, rad.cos()];
        let base = compartment::load_preset(
            csv,
            "myelin_fibre",
            PresetOptions { field_t: 7.0, axis, ..Default::default() },
        )
        .unwrap();
        let asym = compartment::load_preset(
            csv,
            "myelin_fibre_asym",
            PresetOptions { field_t: 7.0, axis, ..Default::default() },
        )
        .unwrap();
        let m_mean = base.water[0].freq_offset_hz;
        let bins: Vec<f64> = asym.water[0..3].iter().map(|w| w.freq_offset_hz).collect();
        let avg = (bins[0] + bins[1] + bins[2]) / 3.0;
        assert!(
            (avg - m_mean).abs() < 1e-10,
            "angle {deg}: bin mean {avg} != analytic mean {m_mean}"
        );
        if deg == 0.0 {
            assert!((bins[2] - bins[0]).abs() < 1e-10);
        } else if deg == 90.0 {
            assert!(
                bins[2] - bins[0] > 20.0,
                "expected >20 Hz azimuthal span at 90 deg, got {bins:?}"
            );
        }
    }

    // 2. Bound shift scales linearly with field_t (-2.34 ppm -> ~-697 Hz at 7T, ~-299 Hz at 3T).
    let f7 = compartment::load_preset(
        csv,
        "myelin_fibre_asym",
        PresetOptions { field_t: 7.0, axis: [1.0, 0.0, 0.0], ..Default::default() },
    )
    .unwrap();
    let f3 = compartment::load_preset(
        csv,
        "myelin_fibre_asym",
        PresetOptions { field_t: 3.0, axis: [1.0, 0.0, 0.0], ..Default::default() },
    )
    .unwrap();
    assert_eq!(f7.water.len(), 5, "axon + 3 myelin azimuthal bins + extra");
    assert!((f7.bound[0].freq_offset_hz / f3.bound[0].freq_offset_hz - 7.0 / 3.0).abs() < 1e-10);
    assert!(f7.bound[0].freq_offset_hz < -650.0 && f7.bound[0].freq_offset_hz > -750.0);

    // 3. gm_myelin: target_scale = 0 removes myelin water cleanly; invalid scales are rejected.
    let gm0 = compartment::load_preset(
        csv,
        "gm_myelin",
        PresetOptions { target_scale: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(gm0.water.len(), 1);
    assert!((gm0.water[0].fraction - 1.0).abs() < 1e-12);
    for bad in [-0.1, 26.0, f64::NAN, f64::INFINITY] {
        assert!(
            compartment::load_preset(
                csv,
                "gm_myelin",
                PresetOptions { target_scale: bad, ..Default::default() }
            )
            .is_err(),
            "gm_myelin should reject target_scale={bad}"
        );
    }
}

#[test]
fn nexi_hetero_gm_fast_early_and_flat_late_decay() {
    let csv = Path::new("data/compartments.csv");
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            compartment::load_preset(
                csv,
                "nexi_hetero_gm",
                PresetOptions { target_scale: bad, ..Default::default() }
            )
            .is_err(),
            "nexi_hetero_gm should reject target_scale={bad}"
        );
    }

    let open = compartment::load_preset(csv, "nexi_hetero_gm", PresetOptions::default()).unwrap();
    let closed = compartment::load_preset(
        csv,
        "nexi_hetero_gm",
        PresetOptions { target_scale: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(open.water.len(), 192 * 4);
    assert_eq!(open.water_exchange.len(), 192 * 2);
    assert_eq!(closed.water_exchange.len(), 0);

    let make_pgse = |big_delta: f64| {
        let delta = 5e-3;
        let b = 5.0e9;
        let g = (b / (big_delta - delta / 3.0)).sqrt() / (2.0 * PI * GAMMA_HZ_PER_T * delta);
        let half = (big_delta - delta) / 2.0;
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(delta, [0.0, 0.0, g])
            .wait(half)
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .wait(half)
            .grad_const(delta, [0.0, 0.0, g])
            .read()
            .finish()
    };
    let make_b0 = |big_delta: f64| {
        let half = (big_delta - 5e-3) / 2.0;
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .wait(5e-3 + half)
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .wait(5e-3 + half)
            .read()
            .finish()
    };
    let set = CSettings { cycles: Some(1), ..Default::default() };
    let norm = |model: &VoxelModel, big_delta: f64| {
        mag(compartment::simulate(&make_pgse(big_delta), model, &set).unwrap().total[0])
            / mag(compartment::simulate(&make_b0(big_delta), model, &set).unwrap().total[0])
    };
    let s15 = norm(&open, 15e-3);
    let s27 = norm(&open, 27e-3);
    let s45 = norm(&open, 45e-3);
    let early = s15 - s27;
    let late = s27 - s45;
    assert!(early > 0.002 && late > 0.0, "expected positive decay: early={early}, late={late}");
    // Heterogeneous fast+slow exchange must make late decay (27->45 ms) smaller than early decay (15->27 ms),
    // unlike single-tex NEXI where late > early.
    assert!(late < early, "expected late ({late}) < early ({early}) for heterogeneous exchange");
}

#[test]
fn sandix_ex_gm_exchange_and_delta_dependence() {
    let csv = Path::new("data/compartments.csv");
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            compartment::load_preset(
                csv,
                "sandix_ex_gm",
                PresetOptions { target_scale: bad, ..Default::default() }
            )
            .is_err(),
            "sandix_ex_gm should reject target_scale={bad}"
        );
    }

    let open = compartment::load_preset(csv, "sandix_ex_gm", PresetOptions::default()).unwrap();
    let closed = compartment::load_preset(
        csv,
        "sandix_ex_gm",
        PresetOptions { target_scale: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(open.water.len(), 192 * 3);
    assert_eq!(closed.water_exchange.len(), 0);
    assert_eq!(open.water_exchange.len(), 192 * 2);

    // PGSE at fixed b = 7.5 ms/um^2 (7.5e9 s/m^2) at Delta = 15 ms vs 45 ms (delta = 5 ms).
    let make_pgse = |big_delta: f64| {
        let delta = 5e-3;
        let b = 7.5e9;
        let g = (b / (big_delta - delta / 3.0)).sqrt() / (2.0 * PI * GAMMA_HZ_PER_T * delta);
        let gap = big_delta - delta;
        let half = gap / 2.0;
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(delta, [0.0, 0.0, g])
            .wait(half)
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .wait(half)
            .grad_const(delta, [0.0, 0.0, g])
            .read()
            .finish()
    };
    let seq15 = make_pgse(15e-3);
    let seq45 = make_pgse(45e-3);
    let seq15_b0 = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(10e-3)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(10e-3)
        .read()
        .finish();
    let seq45_b0 = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(25e-3)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(25e-3)
        .read()
        .finish();
    let set = CSettings { cycles: Some(1), ..Default::default() };

    let norm = |model: &VoxelModel, s_b: &vlab::seq::Sequence, s_0: &vlab::seq::Sequence| {
        mag(compartment::simulate(s_b, model, &set).unwrap().total[0])
            / mag(compartment::simulate(s_0, model, &set).unwrap().total[0])
    };
    let s15_open = norm(&open, &seq15, &seq15_b0);
    let s45_open = norm(&open, &seq45, &seq45_b0);
    let s15_closed = norm(&closed, &seq15, &seq15_b0);
    let s45_closed = norm(&closed, &seq45, &seq45_b0);

    // With permeable membranes, exchange overcomes restricted soma diffusion so signal drops at longer Delta.
    assert!(
        s15_open - s45_open > 0.001,
        "expected exchange drop > 0.001 from 15 ms ({s15_open}) to 45 ms ({s45_open})"
    );
    // Without exchange, the restricted 7 um soma has lower D_app at longer Delta, so signal rises.
    assert!(
        s45_closed - s15_closed > 0.01,
        "closed restricted soma should rise with Delta: 15ms={s15_closed}, 45ms={s45_closed}"
    );
}

#[test]
fn cest_7t_presets_reproduce_low_b1_noe_and_high_b1_glucest() {
    let csv = Path::new("data/compartments.csv");
    let ppm_hz = GAMMA_HZ_PER_T * 7e-6;
    let set_for = |ppm: f64| CSettings { cycles: Some(1), b0: -ppm * ppm_hz, ..Default::default() };
    let run_z = |model: &VoxelModel, b1_ut: f64, dur: f64, ppm: f64| {
        let sat = Rf { dt: dur, b1: vec![(b1_ut * 1e-6, 0.0)] };
        let seq_on = Builder::new()
            .rf_event(sat, 0.0, RfUse::Saturation)
            .spoil(4e-3, 10.0)
            .rf_event(block(10e-6, 90.0), 0.0, RfUse::Excitation)
            .read()
            .finish();
        let seq_off = Builder::new()
            .wait(dur)
            .spoil(4e-3, 10.0)
            .rf_event(block(10e-6, 90.0), 0.0, RfUse::Excitation)
            .read()
            .finish();
        let on = mag(compartment::simulate(&seq_on, model, &set_for(ppm)).unwrap().total[0]);
        let off = mag(compartment::simulate(&seq_off, model, &set_for(ppm)).unwrap().total[0]);
        on / off
    };

    let gm = compartment::load_preset(
        csv,
        "cest_7t_gm",
        PresetOptions { lineshape: Lineshape::SuperLorentz, ..Default::default() },
    )
    .unwrap();
    let wm = compartment::load_preset(
        csv,
        "cest_7t_wm",
        PresetOptions { lineshape: Lineshape::SuperLorentz, ..Default::default() },
    )
    .unwrap();

    // Low B1 (1.0 uT, 4 s): rNOE dominates -> Z(-3.5 ppm) < Z(+3.5 ppm) in both GM and WM.
    assert!(run_z(&gm, 1.0, 4.0, -3.5) < run_z(&gm, 1.0, 4.0, 3.5));
    assert!(run_z(&wm, 1.0, 4.0, -3.5) < run_z(&wm, 1.0, 4.0, 3.5));

    // High B1 (3.6 uT, 1 s): GluCEST dominates -> positive MTRasym at 3.0 ppm and GM > WM.
    let glu_gm = {
        let up = run_z(&gm, 3.6, 1.0, 3.0);
        let dn = run_z(&gm, 3.6, 1.0, -3.0);
        (dn - up) / dn
    };
    let glu_wm = {
        let up = run_z(&wm, 3.6, 1.0, 3.0);
        let dn = run_z(&wm, 3.6, 1.0, -3.0);
        (dn - up) / dn
    };
    assert!(glu_gm > 0.08 && glu_gm < 0.14, "GM GluCEST={glu_gm:.4} outside expected [0.08, 0.14]");
    assert!(glu_wm > 0.03 && glu_wm < 0.09, "WM GluCEST={glu_wm:.4} outside expected [0.03, 0.09]");
    assert!(glu_gm > glu_wm, "expected GM GluCEST ({glu_gm:.4}) > WM ({glu_wm:.4})");
}

fn table_preset(name: &str, target_scale: f64, field_t: f64) -> Result<VoxelModel, String> {
    let options = PresetOptions { target_scale, field_t, ..Default::default() };
    compartment::load_preset(Path::new("data/compartments.csv"), name, options)
        .map_err(|e| e.to_string())
}

/// The T1 that a measurement sees: how fast the water recovers between 1 and 2 s after all pools
/// were inverted. The bound protons take their share in it.
fn observed_t1(model: &VoxelModel) -> f64 {
    let rest: Vec<f64> = model
        .water
        .iter()
        .map(|w| w.fraction)
        .chain(model.bound.iter().map(|b| b.pool_ratio))
        .collect();
    let c = model.water.len();
    let rates: Vec<f64> =
        model.water.iter().map(|w| 1.0 / w.t1).chain(model.bound.iter().map(|b| b.r1)).collect();
    let mut links: Vec<(usize, usize, f64)> =
        model.water_exchange.iter().map(|e| (e.from, e.to, e.rate)).collect();
    links
        .extend(model.bound_exchange.iter().map(|e| (c + e.bound, e.water, e.rate_bound_to_water)));
    let mut missing = rest.clone();
    let dt = 2e-5;
    let (mut early, mut late) = (0.0, 0.0);
    for i in 0..=100_000 {
        match i {
            50_000 => early = missing[0],
            100_000 => late = missing[0],
            _ => {}
        }
        let mut change: Vec<f64> = missing.iter().zip(&rates).map(|(m, r)| -m * r).collect();
        for &(from, to, rate) in &links {
            let flow = rate * (missing[from] - missing[to] * rest[from] / rest[to]);
            change[from] -= flow;
            change[to] += flow;
        }
        missing.iter_mut().zip(change).for_each(|(m, d)| *m += dt * d);
    }
    50_000.0 * dt / (early / late).ln()
}

#[test]
fn cest_7t_presets_show_the_measured_water_t1() {
    // The table gave the measured T1 to the water itself. The recovery through the bound protons
    // came on top of it, and the presets showed 1906 and 1133 ms.
    for (name, measured) in [("cest_7t_gm", 2.033), ("cest_7t_wm", 1.292)] {
        let t1 = observed_t1(&table_preset(name, 1.0, 7.0).unwrap());
        assert!((t1 - measured).abs() < 2e-3, "{name}: {t1:.4} s instead of {measured}");
    }
}

#[test]
fn preset_offsets_in_hertz_grow_with_the_field() {
    let at = |field| table_preset("myelin_mt", 1.0, field).unwrap();
    let (high, low) = (at(7.0), at(3.0));
    assert!(high.water.iter().any(|w| w.freq_offset_hz != 0.0));
    for (h, l) in high.water.iter().zip(&low.water) {
        // This stayed 15 Hz at 3 T.
        assert!((l.freq_offset_hz - h.freq_offset_hz * 3.0 / 7.0).abs() < 1e-9, "{}", h.name);
    }
}

#[test]
fn preset_scale_is_applied_or_refused() {
    for name in ["cest_gm", "cest_wm", "cest_7t_gm", "cest_7t_wm"] {
        let full = table_preset(name, 1.0, 7.0).unwrap();
        let none = table_preset(name, 0.0, 7.0).unwrap();
        assert!(full.water.iter().any(|w| w.name == "glutamate"));
        assert!(none.water.iter().all(|w| w.name != "glutamate"), "{name}");
        assert_eq!(none.water.len() + 1, full.water.len(), "{name}");
        assert!((none.water.iter().map(|w| w.fraction).sum::<f64>() - 1.0).abs() < 1e-12);
        // Exchange still leads from every solute to the water.
        let from: Vec<usize> = none.water_exchange.iter().map(|e| e.from).collect();
        assert_eq!(from, (1..none.water.len()).collect::<Vec<_>>(), "{name}");
    }
    // Accepted before, with the same outcome as a scale of one.
    for scale in [0.0, 1.5, -1.0, f64::NAN] {
        assert!(table_preset("fat_6peak", scale, 7.0).is_err(), "{scale}");
    }
    for scale in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(table_preset("bbb_gm", scale, 7.0).is_err(), "{scale}");
    }
}

#[test]
fn hamilton_six_peak_water_fat_matches_closed_form_at_3t_and_7t() {
    // Independent analytical verification of `fat_6peak` and `water_fat` against Hamilton et al.
    // (2011, NMR Biomed 24:784-790, doi:10.1002/nbm.1622, Table 2) 6-peak liver fat spectrum.
    const PEAKS: [(f64, f64); 6] = [
        (0.087, -3.80),
        (0.693, -3.40),
        (0.128, -2.60),
        (0.004, -1.94),
        (0.039, -0.39),
        (0.049, 0.60),
    ];
    let t2s_fat = 0.030_f64;
    let t2s_water = 0.033_f64;
    let csv = Path::new("data/compartments.csv");

    for (field_t, echoes_ms) in
        [(3.0_f64, [1.15_f64, 2.30, 3.45, 4.60]), (7.0_f64, [0.50_f64, 1.00, 1.50, 2.00])]
    {
        let f0 = vlab::GAMMA_HZ_PER_T * field_t;
        let model = compartment::load_preset(
            csv,
            "water_fat",
            PresetOptions { field_t, target_scale: 1.0, ..Default::default() },
        )
        .unwrap();
        let f_fat = 0.20_f64;
        for &te_ms in &echoes_ms {
            let te = te_ms * 1e-3;
            let seq = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(te).read().finish();
            let out = compartment::simulate(
                &seq,
                &model,
                &CSettings { cycles: Some(1), ..Default::default() },
            )
            .unwrap();
            assert!(out.converged && out.missing_envelope == 0.0);
            let got = out.total[0];
            let mut want_re = (1.0 - f_fat) * (-te / t2s_water).exp();
            let mut want_im = 0.0_f64;
            for &(w, ppm) in &PEAKS {
                let amp = f_fat * w * (-te / t2s_fat).exp();
                let phi = 2.0 * PI * (ppm * 1e-6 * f0) * te;
                want_re += amp * phi.cos();
                want_im += amp * phi.sin();
            }
            let got_mag = got.0.hypot(got.1);
            let want_mag = want_re.hypot(want_im);
            assert!(
                (got_mag - want_mag).abs() < 1e-5,
                "{field_t}T TE={te_ms}ms: got |S|={got_mag:.6} vs Hamilton closed form {want_mag:.6}"
            );
        }
    }
}

#[test]
fn mega_press_gaba_3t_matches_near2013_edden2014_editing() {
    // Verify 3T MEGA-PRESS (TE=68 ms, ON=1.9 ppm, OFF=7.5 ppm; Near 2013, Edden 2014):
    // 3.01 ppm GABA resonance edits strongly, while uncoupled Creatine at 3.03 ppm cancels out.
    let gaba = vlab::mrs::preset("gaba").unwrap();
    let cr = vlab::mrs::preset("cr").unwrap();
    let settings = vlab::mrs::MrsSettings {
        field_t: 3.0,
        center_ppm: 4.7,
        bandwidth_hz: 2000.0,
        samples: 1024,
        line_broadening_hz: 3.0,
        ..Default::default()
    };
    let (on_g, off_g, diff_g) =
        vlab::mrs::mega_press_difference(&gaba, 0.068, 1.9, 7.5, 0.020, settings).unwrap();
    let (on_cr, _, diff_cr) =
        vlab::mrs::mega_press_difference(&cr, 0.068, 1.9, 7.5, 0.020, settings).unwrap();

    // Locate max |diff| around 3.01 ppm (2.8 - 3.2 ppm)
    let peak_in = |spec: &[[f64; 2]], ppm: &[f64], lo: f64, hi: f64| -> f64 {
        spec.iter()
            .zip(ppm)
            .filter(|(_, p)| **p >= lo && **p <= hi)
            .map(|(v, _)| v[0].hypot(v[1]))
            .fold(0.0_f64, f64::max)
    };
    let gaba_diff_3ppm = peak_in(&diff_g, &on_g.ppm, 2.8, 3.2);
    let gaba_on_3ppm = peak_in(&on_g.spectrum, &on_g.ppm, 2.8, 3.2);
    let gaba_off_3ppm = peak_in(&off_g.spectrum, &off_g.ppm, 2.8, 3.2);
    let cr_on_3ppm = peak_in(&on_cr.spectrum, &on_g.ppm, 2.8, 3.2);
    let cr_diff_3ppm = peak_in(&diff_cr, &on_g.ppm, 2.8, 3.2);

    assert!(
        gaba_diff_3ppm > 0.25 * gaba_on_3ppm && gaba_on_3ppm > gaba_off_3ppm,
        "3T TE=68ms MEGA-PRESS GABA 3.0 ppm should edit cleanly: on={gaba_on_3ppm:.4}, off={gaba_off_3ppm:.4}, diff={gaba_diff_3ppm:.4}"
    );
    assert!(
        cr_diff_3ppm < 0.02 * cr_on_3ppm,
        "uncoupled Creatine 3.03 ppm should cancel cleanly in 20 ms MEGA-PRESS ON-OFF: diff={cr_diff_3ppm:.3e} vs on={cr_on_3ppm:.3e}"
    );
}

#[test]
fn cest_convergence_self_check_flags_undersampled_high_freq_pulse() {
    use std::collections::BTreeMap;
    use vlab::cest::{Model, Solute, Water};
    use vlab::seq::saturation::{Saturation, Step};

    let model = Model {
        water: Water { fraction: 1.0, r1: 0.5, r2: 20.0 },
        solutes: vec![Solute {
            name: "amide".into(),
            fraction: 1e-3,
            r1: 1.0,
            r2: 66.0,
            rate: 50.0,
            ppm: 3.5,
            kinetics: None,
        }],
        bound: None,
        field: 7.0,
        gamma_hz_per_t: vlab::GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: true,
        start: 1.0,
        ph: None,
        temp_k: None,
    };

    // 1. Smooth Gaussian pulse (256 samples): must converge cleanly.
    let n_good = 256;
    let dt_good = 0.05 / n_good as f64;
    let env_good: Vec<(f64, f64, f64)> = (0..n_good)
        .map(|i| {
            let x = (i as f64 + 0.5) / n_good as f64 * 2.0 - 1.0;
            (85.0 * (-4.5 * x * x).exp(), 0.0, dt_good)
        })
        .collect();
    let seq_good = Saturation {
        definitions: BTreeMap::new(),
        signature: None,
        envelopes: vec![env_good],
        steps: vec![
            Step::Pulse { envelope: 0, freq: 1000.0, phase: 0.0, before: 0.0, after: 0.0 },
            Step::Adc { after: 0.0, crush: false },
        ],
    };
    let ok = vlab::cest::spectrum(&seq_good, &model, 1.0, 0.0).unwrap();
    assert!(
        ok.converged && ok.warnings.is_empty(),
        "smooth pulse should converge: diff={}, warnings={:?}",
        ok.difference,
        ok.warnings
    );

    // 2. Pathological alternating-sign Nyquist waveform (256 samples) with large amplitude:
    //    half-resolution averaging cancels opposite samples -> huge jump at full resolution,
    //    so anti-gaming self-check must flag converged == false instead of silently returning 0.0.
    let env_bad: Vec<(f64, f64, f64)> = (0..256)
        .map(|i| {
            let phase = if i % 2 == 0 { 0.0 } else { PI };
            (400.0, phase, 5e-4)
        })
        .collect();
    let seq_bad = Saturation {
        definitions: BTreeMap::new(),
        signature: None,
        envelopes: vec![env_bad],
        steps: vec![
            Step::Pulse { envelope: 0, freq: 0.0, phase: 0.0, before: 0.0, after: 0.0 },
            Step::Adc { after: 0.0, crush: false },
        ],
    };
    let flagged = vlab::cest::spectrum(&seq_bad, &model, 1.0, 0.0).unwrap();
    assert!(
        !flagged.converged && !flagged.warnings.is_empty() && flagged.difference > 1e-4,
        "aliased Nyquist pulse must be flagged unconverged: diff={:.3e}, converged={}, warnings={:?}",
        flagged.difference,
        flagged.converged,
        flagged.warnings
    );
}
