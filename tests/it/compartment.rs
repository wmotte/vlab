//! Tests for the multi-compartment Bloch-Torrey-McConnell EPG-X engine (`vlab::compartment`).
//!
//! Covers:
//! - detailed balance at rest for all presets,
//! - exact agreement with `vlab::signal` on 1-pool and 2-pool MT sequences,
//! - Stejskal-Tanner PGSE diffusion (isotropic, anisotropic, trapezoidal ramps),
//! - stimulated-echo (STEAM) diffusion with mixing-time T1 decay,
//! - coherent flow phase (bipolar, spin echo, and flow-compensated m1=0 gradients),
//! - BBB water exchange via Filter-Exchange Imaging (FEXI),
//! - T2-MT coupling in 3-pool myelin water (Lorentz & Super-Lorentz off-resonance MT),
//! - glymphatic / perivascular fluid separation and cardiac pulsation contrast.

use crate::common;

use common::{Builder, VOXEL, mag};
use std::{f64::consts::PI, path::Path};
use vlab::{
    GAMMA, GAMMA_HZ_PER_T,
    compartment::{
        self, Lineshape, PresetOptions, Settings as CSettings, VoxelModel, WaterExchange, WaterPool,
    },
    pulse::{Rf, block},
    seq::{RfUse, Waveform},
    signal::{Program, Settings as SSettings, simulate as simulate_signal},
    tissue,
};

#[test]
fn all_presets_load_and_preserve_detailed_balance_at_rest() {
    let csv = Path::new("data/compartments.csv");
    let presets = compartment::list_presets(csv).unwrap();
    assert_eq!(
        presets,
        vec![
            "bbb_gm",
            "bbb_wm",
            "cest_7t_gm",
            "cest_7t_wm",
            "cest_gm",
            "cest_wm",
            "fat_6peak",
            "glymphatic",
            "gm_mt",
            "gm_myelin",
            "micro_gm",
            "micro_wm",
            "myelin_fibre",
            "myelin_fibre_asym",
            "myelin_mt",
            "nexi_gm",
            "nexi_hetero_gm",
            "nexi_lognormal_gm",
            "sandix_ex_gm",
            "sandix_gm",
            "water_fat",
        ]
    );

    // Wait 5 s without RF, then probe with a gentle 1 ms 0.01 deg flip so Mz stays at equilibrium
    // without saturating the bound pool.
    let probe = block(1e-3, 0.01);
    let seq = Builder::new().wait(5.0).rf_event(probe, 0.0, RfUse::Excitation).read().finish();
    let set = CSettings { cycles: Some(1), ..Default::default() };

    for name in &presets {
        for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
            let model = compartment::load_preset(
                csv,
                name,
                PresetOptions { lineshape: ls, ..Default::default() },
            )
            .unwrap();
            let out = compartment::simulate(&seq, &model, &set).unwrap();
            for (ci, wp) in model.water.iter().enumerate() {
                let mz = out.longitudinal[ci][0];
                assert!(
                    (mz - wp.fraction).abs() < 1e-6,
                    "{name} ({ls:?}) water '{}': Mz={mz} vs eq={}",
                    wp.name,
                    wp.fraction
                );
            }
            for (bi, bp) in model.bound.iter().enumerate() {
                let bmz = out.bound_mz[bi][0];
                assert!(
                    (bmz - bp.pool_ratio).abs() < 1e-6,
                    "{name} ({ls:?}) bound '{}': Mz={bmz} vs eq={}",
                    bp.name,
                    bp.pool_ratio
                );
            }
        }
    }
}

#[test]
fn matches_vlab_signal_one_and_two_pool() {
    let tissues = tissue::load(Path::new("data/brain_7t.csv")).unwrap();
    let wm = tissues["WM"];

    // 2 ms inversion pulse (real duration -> MT matters!) + TI + 1 ms excitation + TE + readout.
    let inv = block(2e-3, 180.0);
    let exc = block(1e-3, 90.0);
    let seq = Builder::new()
        .rf_event(inv, 0.0, RfUse::Inversion)
        .spoil(0.5, 8.0)
        .rf_event(exc, 0.0, RfUse::Excitation)
        .wait(0.015)
        .read()
        .spoil(2.5, 6.0)
        .finish();

    let prog = Program::new(&seq).unwrap();
    let s_ref =
        simulate_signal(&prog, &wm.pools, &SSettings { cycles: Some(3), ..Default::default() })
            .unwrap();
    let ref_sig = (s_ref.transverse[0].0 * wm.m0, s_ref.transverse[0].1 * wm.m0);
    // Apply T2* decay matching `measure` (dephasing_time = echo_time for GRE)
    let r2p = (1.0 / wm.t2star - 1.0 / wm.t2).max(0.0);
    let f_t2p = (-r2p * prog.readouts[0].dephasing_time.abs()).exp();
    let ref_t2s = (ref_sig.0 * f_t2p, ref_sig.1 * f_t2p);

    let model = VoxelModel::from_two_pool("WM", wm.m0, wm.t2star, &wm.pools, Lineshape::Lorentz);
    let out =
        compartment::simulate(&seq, &model, &CSettings { cycles: Some(3), ..Default::default() })
            .unwrap();
    let got = out.total[0];
    let err = (got.0 - ref_t2s.0).hypot(got.1 - ref_t2s.1) / mag(ref_t2s);
    assert!(err < 5e-3, "2-pool IR mismatch: got={got:?}, ref={ref_t2s:?}, err={err:.5}");
}

#[test]
fn stejskal_tanner_isotropic_anisotropic_and_trapezoid() {
    let (t1, t2) = (2.0, 0.1);
    let (delta, big_delta, g_amp) = (10e-3, 25e-3, 0.03); // 30 mT/m
    let gap = big_delta - delta;
    let te = 2.0 * big_delta;

    // Rectangular PGSE along z
    let seq_z = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g_amp])
        .wait(gap)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(delta, [0.0, 0.0, g_amp])
        .wait(gap)
        .read()
        .finish();

    let b_rect = (GAMMA * g_amp * delta).powi(2) * (big_delta - delta / 3.0);

    // Anisotropic model: d_par = 15 um^2/ms along z, d_perp = 3 um^2/ms along x/y.
    let model = VoxelModel {
        name: "aniso".into(),
        m0: 1.0,
        water: vec![WaterPool {
            name: "fluid".into(),
            fraction: 1.0,
            t1,
            t2,
            t2star: t2,
            freq_offset_hz: 0.0,
            diffusion: WaterPool::aniso_diffusion(15.0, 3.0, [0.0, 0.0, 1.0]),
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }],
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };

    let set = CSettings { cycles: Some(1), ..Default::default() };
    let out_z = compartment::simulate(&seq_z, &model, &set).unwrap();
    let expected_z = (-te / t2).exp() * (-b_rect * 15e-9).exp();
    let rel_z = (mag(out_z.total[0]) - expected_z).abs() / expected_z;
    assert!(rel_z < 1e-4, "PGSE along z: got {}, expected {expected_z}", mag(out_z.total[0]));

    // Same gradient along x -> feels d_perp = 3 um^2/ms
    let seq_x = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [g_amp, 0.0, 0.0])
        .wait(gap)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(delta, [g_amp, 0.0, 0.0])
        .wait(gap)
        .read()
        .finish();
    let out_x = compartment::simulate(&seq_x, &model, &set).unwrap();
    let expected_x = (-te / t2).exp() * (-b_rect * 3e-9).exp();
    let rel_x = (mag(out_x.total[0]) - expected_x).abs() / expected_x;
    assert!(rel_x < 1e-4, "PGSE along x: got {}, expected {expected_x}", mag(out_x.total[0]));

    // Trapezoidal PGSE: ramp eps = 2 ms, flat = 8 ms, ramp = 2 ms (total lobe = 12 ms, delta_eff = 10 ms)
    let (eps, flat) = (2e-3, 8e-3);
    let lobe = flat + 2.0 * eps;
    let d_eff = flat + eps;
    let trap: Waveform = vec![(0.0, 0.0), (eps, g_amp), (eps + flat, g_amp), (lobe, 0.0)];
    let seq_trap = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_wave(lobe, 2, trap.clone())
        .wait(big_delta - lobe)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_wave(lobe, 2, trap)
        .wait(big_delta - lobe)
        .read()
        .finish();
    // Exact trapezoidal Stejskal-Tanner b-value:
    // b = (gamma G)^2 * [ d_eff^2 * (Delta - d_eff/3) + eps^3 / 30 - d_eff * eps^2 / 6 ]
    let b_trap = (GAMMA * g_amp).powi(2)
        * (d_eff.powi(2) * (big_delta - d_eff / 3.0) + eps.powi(3) / 30.0
            - d_eff * eps.powi(2) / 6.0);
    let out_trap = compartment::simulate(&seq_trap, &model, &set).unwrap();
    let expected_trap = (-te / t2).exp() * (-b_trap * 15e-9).exp();
    let rel_trap = (mag(out_trap.total[0]) - expected_trap).abs() / expected_trap;
    assert!(
        rel_trap < 1e-4,
        "trapezoidal PGSE: got {}, expected {expected_trap}",
        mag(out_trap.total[0])
    );
}

#[test]
fn steam_diffusion_with_mixing_time() {
    let (t1, t2, d_iso) = (1.5, 0.08, 2.5); // 2.5 um^2/ms
    let (delta, tm) = (5e-3, 80e-3);
    // Exact 8 cycles/voxel along z so the unrefocused FID from pulse 3 is nulled cleanly,
    // plus an orthogonal crusher along x during TM to suppress the spin-echo pathway.
    let g_amp = 8.0 / VOXEL / delta / GAMMA_HZ_PER_T;
    let crush_dur = 2e-3;
    let big_delta = delta + tm;
    let te = 2.0 * delta;

    // 90x - grad_z(delta) - 90x - [spoil_x + wait] (total TM) - 90x - grad_z(delta) - read
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g_amp])
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(crush_dur, 10.0)
        .wait(tm - crush_dur)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g_amp])
        .read()
        .finish();

    let model = VoxelModel {
        name: "steam".into(),
        m0: 1.0,
        water: vec![WaterPool {
            name: "water".into(),
            fraction: 1.0,
            t1,
            t2,
            t2star: t2,
            freq_offset_hz: 0.0,
            diffusion: WaterPool::iso_diffusion(d_iso),
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }],
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };

    let b_steam = (GAMMA * g_amp * delta).powi(2) * (big_delta - delta / 3.0);
    let expected = 0.5 * (-te / t2).exp() * (-tm / t1).exp() * (-b_steam * d_iso * 1e-9).exp();
    let out =
        compartment::simulate(&seq, &model, &CSettings { cycles: Some(1), ..Default::default() })
            .unwrap();
    let got = mag(out.total[0]);
    let rel = (got - expected).abs() / expected;
    assert!(rel < 1e-4, "STEAM diffusion: got={got}, expected={expected}, rel={rel}");
}

#[test]
fn coherent_flow_bipolar_spin_echo_and_flow_compensation() {
    let (t1, t2) = (2.0, 0.2);
    let (tau, g_amp, v) = (5e-3, 0.01, 0.015); // 10 mT/m, 15 mm/s

    let make_model = |vel: f64| VoxelModel {
        name: "flow".into(),
        m0: 1.0,
        water: vec![WaterPool {
            name: "blood".into(),
            fraction: 1.0,
            t1,
            t2,
            t2star: t2,
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0, 0.0, vel],
            inflow_rate: 0.0,
            restriction: None,
        }],
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };
    let set = CSettings { cycles: Some(1), ..Default::default() };

    // The phase is gamma times the integral of G(t) v t, with the sign of a higher frequency.
    // 1) Bipolar gradient (+G, -G): G v (tau^2 / 2 - 3 tau^2 / 2) = -G v tau^2
    let seq_bip = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(tau, [0.0, 0.0, g_amp])
        .grad_const(tau, [0.0, 0.0, -g_amp])
        .read()
        .finish();
    let s0 = compartment::simulate(&seq_bip, &make_model(0.0), &set).unwrap().total[0];
    let sv = compartment::simulate(&seq_bip, &make_model(v), &set).unwrap().total[0];
    let phase_bip = sv.1.atan2(sv.0) - s0.1.atan2(s0.0);
    let expected_bip = -GAMMA * g_amp * tau * tau * v;
    assert!(
        (phase_bip - expected_bip).abs() < 1e-5,
        "bipolar flow phase: got={phase_bip}, expected={expected_bip}"
    );

    // 2) Spin echo (+G before 180y, +G after 180y): the pulse reverses the first half, +G v tau^2
    let seq_se = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(tau, [0.0, 0.0, g_amp])
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(tau, [0.0, 0.0, g_amp])
        .read()
        .finish();
    let s0_se = compartment::simulate(&seq_se, &make_model(0.0), &set).unwrap().total[0];
    let sv_se = compartment::simulate(&seq_se, &make_model(v), &set).unwrap().total[0];
    let phase_se = sv_se.1.atan2(sv_se.0) - s0_se.1.atan2(s0_se.0);
    let expected_se = GAMMA * g_amp * tau * tau * v;
    assert!(
        (phase_se - expected_se).abs() < 1e-5,
        "spin-echo flow phase: got={phase_se}, expected={expected_se}"
    );

    // 3) Flow-compensated gradient (+G for tau, -2G for tau, +G for tau => m0=0, m1=0): zero phase!
    let seq_fc = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(tau, [0.0, 0.0, g_amp])
        .grad_const(tau, [0.0, 0.0, -2.0 * g_amp])
        .grad_const(tau, [0.0, 0.0, g_amp])
        .read()
        .finish();
    let s0_fc = compartment::simulate(&seq_fc, &make_model(0.0), &set).unwrap().total[0];
    let sv_fc = compartment::simulate(&seq_fc, &make_model(v), &set).unwrap().total[0];
    let phase_fc = sv_fc.1.atan2(sv_fc.0) - s0_fc.1.atan2(s0_fc.0);
    assert!(phase_fc.abs() < 1e-6, "flow-compensated phase must be zero, got {phase_fc}");
}

#[test]
fn bbb_fexi_water_exchange_recovers_with_mixing_time() {
    // Clean 2-compartment FEXI test: long T1 (no T1-recovery bias, Lasic 2011) and equal T2 so
    // ONLY diffusion + water exchange drives the apparent diffusivity recovery!
    // Slow tissue (80%, D=0.8 um^2/ms) exchanging with fast blood (20%, D=20 um^2/ms) at kw=2.0 s^-1.
    // Total exchange rate k_axr = k_{b->e} + k_{e->b} = 2.0 + 2.0*(0.2/0.8) = 2.5 s^-1.
    let (f_e, f_b, k_be) = (0.8, 0.2, 2.0);
    let k_axr = k_be * (1.0 + f_b / f_e); // 2.5 1/s
    let model = VoxelModel {
        name: "fexi_test".into(),
        m0: 1.0,
        water: vec![
            WaterPool {
                name: "tissue".into(),
                fraction: f_e,
                t1: 1000.0,
                t2: 0.1,
                t2star: 0.1,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(0.8),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
            WaterPool {
                name: "blood".into(),
                fraction: f_b,
                t1: 1000.0,
                t2: 0.1,
                t2star: 0.1,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(20.0),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
        ],
        bound: vec![],
        water_exchange: vec![WaterExchange { from: 1, to: 0, rate: k_be }],
        bound_exchange: vec![],
    };

    // Build FEXI sequence: filter PGSE (b_f ~ 250 s/mm^2) -> 90 store -> spoil + wait(tm) -> detect PGSE (b_d)
    let run_fexi = |tm: f64, g_det: f64| -> f64 {
        let delta = 4e-3;
        let g_filt = 0.032; // filters fast pool strongly, leaves slow pool mostly intact
        let seq = Builder::new()
            // Filter block: 90x -> +G -> 180y -> +G -> 90(-x) stores into +z
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(delta, [0.0, 0.0, g_filt])
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .grad_const(delta, [0.0, 0.0, g_filt])
            .pulse(90.0, PI, RfUse::Preparation)
            // Mixing block: crush transverse + wait tm
            .spoil(2e-3, 12.0)
            .wait(tm)
            // Detection PGSE block
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(delta, [0.0, 0.0, g_det])
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .grad_const(delta, [0.0, 0.0, g_det])
            .read()
            .finish();
        let out = compartment::simulate(
            &seq,
            &model,
            &CSettings { cycles: Some(1), ..Default::default() },
        )
        .unwrap();
        mag(out.total[0])
    };

    // Measure apparent ADC = -ln(S(b_det)/S(0)) / b_det at small b_det (~5 s/mm^2) for tm = 0.02, 0.3, 2.0 s.
    let delta = 4e-3;
    let g_det = 0.005;
    let b_det = (GAMMA * g_det * delta).powi(2) * (delta * 2.0 / 3.0);
    let adc_at = |tm: f64| -(run_fexi(tm, g_det) / run_fexi(tm, 0.0)).ln() / b_det;

    let adc_short = adc_at(0.01);
    let adc_mid = adc_at(0.4);
    let adc_long = adc_at(2.5);

    // At short tm, fast pool is suppressed so ADC is low; at long tm, exchange restores equilibrium ADC!
    assert!(
        adc_short < adc_mid && adc_mid < adc_long,
        "FEXI ADC should recover with tm: short={adc_short:.3e}, mid={adc_mid:.3e}, long={adc_long:.3e}"
    );
    // Check exponential recovery rate matches k_axr = 2.5 s^-1!
    let ratio = (adc_long - adc_mid) / (adc_long - adc_short);
    let expected_ratio = (-k_axr * (0.4 - 0.01)).exp();
    assert!(
        (ratio - expected_ratio).abs() < 0.02,
        "FEXI recovery rate mismatch: ratio={ratio:.4}, expected={expected_ratio:.4}"
    );
}

#[test]
fn t2_mt_coupling_off_resonance_mt_shifts_apparent_t2() {
    let csv = Path::new("data/compartments.csv");

    // 10 ms off-resonance MT pulse at +2.5 kHz, 6 uT, followed by a 2-echo CPMG (TE = 8 ms, 40 ms).
    let mt_dur: f64 = 10e-3;
    let dt: f64 = 20e-6;
    let n_mt = (mt_dur / dt).round() as usize;
    let b1_mt = 6e-6;
    let df_mt = 2500.0;
    let mt_b1: Vec<(f64, f64)> = (0..n_mt)
        .map(|i| {
            let t = (i as f64 + 0.5) * dt;
            let (s, c) = (2.0 * PI * df_mt * t).sin_cos();
            (b1_mt * c, b1_mt * s)
        })
        .collect();
    let mt_rf = Rf { dt, b1: mt_b1 };

    // Realistic 1 ms excitation and 2 ms refocusing pulses (instantaneous 1 ns pulses have huge
    // B1^2*dt and would saturate the bound pool by themselves).
    let exc = block(1e-3, 90.0);
    let mut refoc = block(2e-3, 180.0);
    refoc.b1 = refoc.b1.into_iter().map(|(x, y)| (-y, x)).collect(); // 90 deg phase (y-axis)

    let make_seq = |with_mt: bool| {
        let mut b = Builder::new();
        if with_mt {
            b = b.rf_event(mt_rf.clone(), df_mt, RfUse::Preparation).spoil(4e-3, 10.0);
        }
        // Two spin echoes at TE1 ~ 10 ms and TE2 ~ 44 ms
        b.rf_event(exc.clone(), 0.0, RfUse::Excitation)
            .wait(3.5e-3)
            .rf_event(refoc.clone(), 0.0, RfUse::Refocusing)
            .wait(4e-3)
            .read()
            .wait(16e-3)
            .rf_event(refoc.clone(), 0.0, RfUse::Refocusing)
            .wait(16e-3)
            .read()
            .finish()
    };

    let seq_no_mt = make_seq(false);
    let seq_mt = make_seq(true);
    let set = CSettings { cycles: Some(1), ..Default::default() };

    for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        // Use slower mw<->ie exchange (k = 2 s^-1) so the preferential MT drain of myelin water is clear.
        let model = compartment::load_preset(
            csv,
            "myelin_mt",
            PresetOptions { lineshape: ls, target_scale: 0.2, ..Default::default() },
        )
        .unwrap();
        let out0 = compartment::simulate(&seq_no_mt, &model, &set).unwrap();
        let out_mt = compartment::simulate(&seq_mt, &model, &set).unwrap();

        // Bound pool must be significantly saturated by the off-resonance MT pulse.
        assert!(
            out_mt.bound_mz[0][0] < 0.7 * out0.bound_mz[0][0],
            "{ls:?}: expected bound saturation, got {} vs {}",
            out_mt.bound_mz[0][0],
            out0.bound_mz[0][0]
        );
        // Myelin water (index 0) loses a larger fraction of signal than IE water (index 1).
        let mw_retain = mag(out_mt.compartments[0][0]) / mag(out0.compartments[0][0]);
        let ie_retain = mag(out_mt.compartments[1][0]) / mag(out0.compartments[1][0]);
        assert!(
            mw_retain < ie_retain - 0.02,
            "{ls:?}: myelin water should saturate more than IE water: mw={mw_retain:.4}, ie={ie_retain:.4}"
        );
        // Because short-T2 myelin water is preferentially suppressed, the late/early echo ratio
        // (apparent T2) increases under MT!
        let ratio0 = mag(out0.total[1]) / mag(out0.total[0]);
        let ratio_mt = mag(out_mt.total[1]) / mag(out_mt.total[0]);
        assert!(
            ratio_mt > ratio0,
            "{ls:?}: apparent T2 ratio should increase with MT: {ratio_mt:.5} vs {ratio0:.5}"
        );
    }
}

#[test]
fn glymphatic_perivascular_filtering_and_cardiac_modulation() {
    let csv = Path::new("data/compartments.csv");
    // Long-TE (200 ms) low-b (~50 s/mm^2, matching mobility_scan in data/living_tissue.csv)
    // spin-echo along vessel axis z: suppresses parenchyma (T2=46 ms) and blood (T2=49 ms),
    // isolates perivascular fluid (T2=600 ms) and probes its directed mobility (d_par=28.1, d_perp=8.4 um^2/ms).
    let make_low_b = |axis: usize, g_amp: f64| {
        let mut g = [0.0; 3];
        g[axis] = g_amp;
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .grad_const(15e-3, g)
            .wait(85e-3)
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .grad_const(15e-3, g)
            .wait(85e-3)
            .read()
            .finish()
    };

    let seq_b0 = make_low_b(2, 0.0);
    let seq_par = make_low_b(2, 0.0057); // b ~ 50 s/mm^2 along vessel (z)
    let seq_perp = make_low_b(0, 0.0057); // same b perpendicular to vessel (x)
    let set = CSettings { cycles: Some(1), ..Default::default() };

    let model_sys = compartment::load_preset(
        csv,
        "glymphatic",
        PresetOptions { axis: [0.0, 0.0, 1.0], cardiac_phase: Some(0.0), ..Default::default() },
    )
    .unwrap();
    let model_dia = compartment::load_preset(
        csv,
        "glymphatic",
        PresetOptions { axis: [0.0, 0.0, 1.0], cardiac_phase: Some(0.5), ..Default::default() },
    )
    .unwrap();

    let out_b0 = compartment::simulate(&seq_b0, &model_sys, &set).unwrap();
    let out_par_sys = compartment::simulate(&seq_par, &model_sys, &set).unwrap();
    let out_par_dia = compartment::simulate(&seq_par, &model_dia, &set).unwrap();
    let out_perp_sys = compartment::simulate(&seq_perp, &model_sys, &set).unwrap();

    // At TE=200 ms, perivascular fluid (only 0.8% of voxel!) contributes a substantial share of signal.
    let pvs_frac_b0 = mag(out_b0.compartments[1][0]) / mag(out_b0.total[0]);
    assert!(
        pvs_frac_b0 > 0.25,
        "expected long-TE to enrich perivascular fraction >25%, got {:.1}%",
        pvs_frac_b0 * 100.0
    );

    // Along-vessel low-b attenuates perivascular signal far more strongly than perpendicular!
    let att_par = mag(out_par_sys.compartments[1][0]) / mag(out_b0.compartments[1][0]);
    let att_perp = mag(out_perp_sys.compartments[1][0]) / mag(out_b0.compartments[1][0]);
    assert!(
        att_par < 0.4 && att_perp > 0.5 && att_par < att_perp,
        "expected strong directional PVS attenuation: par={att_par:.4}, perp={att_perp:.4}"
    );

    // Systole (higher mobility) attenuates perivascular signal more than diastole.
    let pvs_sys = mag(out_par_sys.compartments[1][0]);
    let pvs_dia = mag(out_par_dia.compartments[1][0]);
    assert!(
        pvs_sys < pvs_dia,
        "expected systole ({pvs_sys:.6}) < diastole ({pvs_dia:.6}) under low-b diffusion"
    );
}

#[test]
fn b0_sign_matches_pulseq_and_vlab_signal() {
    // A 5 ms selective 90 deg pulse shifted by +300 Hz (Pulseq exp(+2 pi i f t)) must excite
    // on-resonance at b0 = +300 Hz and leave b0 = -300 Hz barely tipped, matching `signal`.
    let (dur, dt, shift_hz) = (5e-3_f64, 10e-6_f64, 300.0_f64);
    let n = (dur / dt).round() as usize;
    let amp = 0.25 / (GAMMA_HZ_PER_T * dur);
    let b1: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let t = (i as f64 + 0.5) * dt;
            let (s, c) = (2.0 * PI * shift_hz * t).sin_cos();
            (amp * c, amp * s)
        })
        .collect();
    let rf = Rf { dt, b1 };
    let seq = Builder::new().rf_event(rf, shift_hz, RfUse::Excitation).wait(5e-3).read().finish();

    let t = tissue::Tissue::water(1.0, 2.0, 0.1, 0.1);
    let model = VoxelModel::from_two_pool("water", 1.0, 0.1, &t.pools, Lineshape::Lorentz);
    let prog = Program::new(&seq).unwrap();

    for b0 in [300.0, -300.0] {
        let s_ref = simulate_signal(
            &prog,
            &t.pools,
            &SSettings { b0, cycles: Some(1), ..Default::default() },
        )
        .unwrap();
        let out = compartment::simulate(
            &seq,
            &model,
            &CSettings { b0, cycles: Some(1), ..Default::default() },
        )
        .unwrap();
        let diff =
            (out.total[0].0 - s_ref.transverse[0].0).hypot(out.total[0].1 - s_ref.transverse[0].1);
        assert!(
            diff < 1e-4,
            "b0={b0} Hz mismatch vs signal: got={:?}, ref={:?}",
            out.total[0],
            s_ref.transverse[0]
        );
    }
    let on = compartment::simulate(
        &seq,
        &model,
        &CSettings { b0: 300.0, cycles: Some(1), ..Default::default() },
    )
    .unwrap();
    let off = compartment::simulate(
        &seq,
        &model,
        &CSettings { b0: -300.0, cycles: Some(1), ..Default::default() },
    )
    .unwrap();
    assert!(mag(on.total[0]) > 0.9 && mag(off.total[0]) < 0.2);
}

/// Without exchange the pools have a shorter way through a pulse and a free step. An exchange far
/// too slow to matter takes the long way with full matrices, and both must give the same.
#[test]
fn uncoupled_pools_equal_the_coupled_calculation() {
    let csv = Path::new("data/compartments.csv");
    let trap: Waveform = vec![(0.0, 0.0), (1e-3, 0.03), (5e-3, 0.03), (6e-3, 0.0)];
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_wave(6e-3, 2, trap.clone())
        .grad_const(2e-3, [0.004, -0.003, 0.001])
        .pulse(120.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(2e-3, [0.004, -0.003, 0.001])
        .grad_wave(6e-3, 2, trap)
        .read()
        .wait(0.2)
        .finish();
    for name in ["micro_gm", "micro_wm"] {
        let alone = compartment::load_preset(csv, name, PresetOptions::default()).unwrap();
        assert!(alone.water_exchange.is_empty() && alone.bound_exchange.is_empty());
        let mut coupled = alone.clone();
        coupled.water_exchange = vec![WaterExchange { from: 0, to: 1, rate: 1e-300 }];
        let set = CSettings { cycles: Some(3), b1: 0.9, b0: 12.0, ..Default::default() };
        let a = compartment::simulate(&seq, &alone, &set).unwrap();
        let b = compartment::simulate(&seq, &coupled, &set).unwrap();
        assert!(mag(a.total[0]) > 1e-3, "{name}: no signal");
        for (x, y) in a.compartments.iter().zip(&b.compartments) {
            let off = mag((x[0].0 - y[0].0, x[0].1 - y[0].1));
            assert!(off < 1e-13, "{name}: {off:e}");
        }
        for (x, y) in a.longitudinal.iter().zip(&b.longitudinal) {
            assert!((x[0] - y[0]).abs() < 1e-13, "{name}: {x:?} {y:?}");
        }
    }
}

/// Exact 2-compartment narrow-pulse NEXI Kärger attenuation `E(b, td)` for intra-neurite
/// diffusivity `d1 = d_i * eps^2`, extra diffusivity `d2 = d_e`, fraction `f`, exchange time
/// `t_ex = 1 / (r_ie + r_ei)` (Jelescu et al. 2022, NeuroImage 256:119277, Eq. 2-5).
fn nexi_karger_narrow(f: f64, d1: f64, d2: f64, t_ex: f64, b_s_m2: f64, td_s: f64) -> f64 {
    let q2 = b_s_m2 / td_s;
    let r_ie = (1.0 - f) / t_ex;
    let r_ei = f / t_ex;
    // Matrix M = [-(q^2 d1 + r_ie), r_ei; r_ie, -(q^2 d2 + r_ei)] -> exact 2x2 exp(td * M) * [f, 1-f].
    let a = -(q2 * d1 + r_ie);
    let d = -(q2 * d2 + r_ei);
    let tr = 0.5 * (a + d);
    let diff = 0.5 * (a - d);
    let disc = (diff * diff + r_ie * r_ei).sqrt();
    let l1 = tr + disc;
    let l2 = tr - disc;
    let e1 = (td_s * l1).exp();
    let e2 = (td_s * l2).exp();
    if disc < 1e-15 {
        return e1;
    }
    let m0 = [f, 1.0 - f];
    // (M - l2 I) / (l1 - l2) projects onto eigenvalue l1; (l1 I - M) / (l1 - l2) onto l2.
    let inv = 1.0 / (2.0 * disc);
    let p1_0 = ((a - l2) * m0[0] + r_ei * m0[1]) * inv;
    let p1_1 = (r_ie * m0[0] + (d - l2) * m0[1]) * inv;
    let p2_0 = m0[0] - p1_0;
    let p2_1 = m0[1] - p1_1;
    e1 * (p1_0 + p1_1) + e2 * (p2_0 + p2_1)
}

/// Exact finite-pulse SMEX ODE integrator (Olesen et al. 2022, NeuroImage 251:118976, Eq. 8):
/// integrates `dm/dt = (-q(t)^2 * diag(d1, d2) + K) m` over rectangular PGSE lobes of width `delta`
/// and separation `big_delta` using exact 2x2 step-midpoint matrix exponentials.
fn smex_wide_pulse_ode(
    f: f64,
    d1: f64,
    d2: f64,
    t_ex: f64,
    g_t_m: f64,
    delta_s: f64,
    big_delta_s: f64,
) -> f64 {
    let r_ie = (1.0 - f) / t_ex;
    let r_ei = f / t_ex;
    let gamma = vlab::GAMMA;
    let total_t = big_delta_s + delta_s;
    let steps = 4000usize;
    let dt = total_t / steps as f64;
    let mut m = [f, 1.0 - f];
    let q_at = |t: f64| -> f64 {
        if t <= delta_s {
            gamma * g_t_m * t
        } else if t <= big_delta_s {
            gamma * g_t_m * delta_s
        } else {
            gamma * g_t_m * (total_t - t).max(0.0)
        }
    };
    for s in 0..steps {
        let t_mid = (s as f64 + 0.5) * dt;
        let q = q_at(t_mid);
        let q2 = q * q;
        let a = -(q2 * d1 + r_ie);
        let d = -(q2 * d2 + r_ei);
        let tr = 0.5 * (a + d);
        let diff = 0.5 * (a - d);
        let disc = (diff * diff + r_ie * r_ei).sqrt();
        let e1 = (dt * (tr + disc)).exp();
        let e2 = (dt * (tr - disc)).exp();
        if disc < 1e-15 {
            m = [m[0] * e1, m[1] * e1];
        } else {
            let l2 = tr - disc;
            let inv = 1.0 / (2.0 * disc);
            let p1_0 = ((a - l2) * m[0] + r_ei * m[1]) * inv;
            let p1_1 = (r_ie * m[0] + (d - l2) * m[1]) * inv;
            let p2_0 = m[0] - p1_0;
            let p2_1 = m[1] - p1_1;
            m = [e1 * p1_0 + e2 * p2_0, e1 * p1_1 + e2 * p2_1];
        }
    }
    m[0] + m[1]
}

fn pgse_seq(g_t_m: f64, delta_s: f64, big_delta_s: f64) -> vlab::seq::Sequence {
    let gap = (big_delta_s - delta_s).max(0.0);
    let half_gap = 0.5 * gap;
    Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta_s, [g_t_m, 0.0, 0.0])
        .wait(half_gap)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(half_gap)
        .grad_const(delta_s, [g_t_m, 0.0, 0.0])
        .read()
        .wait(0.2)
        .finish()
}

/// Validates `vlab compartment` directly against the exact narrow-pulse NEXI (Jelescu 2022) and
/// finite-pulse SMEX (Olesen 2022) Kärger equations, and checks the new `nexi_gm` and `sandix_gm`
/// presets for diffusion-time dependence, soma restriction, and parameter validation.
#[test]
fn nexi_smex_and_sandix_match_exact_karger_equations() {
    let (f, d_i, d_e, t_ex) = (0.38_f64, 2.5e-9_f64, 0.92e-9_f64, 0.025_f64);
    let set = CSettings { cycles: Some(1), ..Default::default() };

    let single_stick_model = |eps: f64| {
        let sin_th = (1.0 - eps * eps).max(0.0).sqrt();
        VoxelModel {
            name: "nexi_single_stick".into(),
            m0: 1.0,
            water: vec![
                WaterPool {
                    name: "stick".into(),
                    fraction: f,
                    t1: 2.0,
                    t2: 0.08,
                    t2star: 0.08,
                    freq_offset_hz: 0.0,
                    diffusion: WaterPool::aniso_diffusion(d_i * 1e9, 0.0, [eps, sin_th, 0.0]),
                    velocity: [0.0; 3],
                    inflow_rate: 0.0,
                    restriction: None,
                },
                WaterPool {
                    name: "extra".into(),
                    fraction: 1.0 - f,
                    t1: 2.0,
                    t2: 0.08,
                    t2star: 0.08,
                    freq_offset_hz: 0.0,
                    diffusion: WaterPool::iso_diffusion(d_e * 1e9),
                    velocity: [0.0; 3],
                    inflow_rate: 0.0,
                    restriction: None,
                },
            ],
            bound: vec![],
            water_exchange: vec![WaterExchange { from: 0, to: 1, rate: (1.0 - f) / t_ex }],
            bound_exchange: vec![],
        }
    };

    // 1. Narrow-pulse NEXI validation (delta = 0.2 ms, Delta = 15 ms and 45 ms, b = 1 & 5 ms/um^2)
    for &(delta, big_delta, b_ms_um2) in
        &[(0.2e-3, 15e-3, 1.0), (0.2e-3, 45e-3, 5.0), (0.2e-3, 30e-3, 5.0)]
    {
        let td = big_delta - delta / 3.0;
        let b_si = b_ms_um2 * 1e9;
        let g = (b_si / (vlab::GAMMA * vlab::GAMMA * delta * delta * td)).sqrt();
        let seq_b = pgse_seq(g, delta, big_delta);
        let seq_0 = pgse_seq(0.0, delta, big_delta);
        for eps in [0.0_f64, 0.5, 1.0] {
            let model = single_stick_model(eps);
            let s_b = mag(compartment::simulate(&seq_b, &model, &set).unwrap().total[0]);
            let s_0 = mag(compartment::simulate(&seq_0, &model, &set).unwrap().total[0]);
            let got = s_b / s_0;
            let want_nexi = nexi_karger_narrow(f, d_i * eps * eps, d_e, t_ex, b_si, td);
            let want_smex = smex_wide_pulse_ode(f, d_i * eps * eps, d_e, t_ex, g, delta, big_delta);
            assert!(
                (got - want_smex).abs() < 2e-4 && (got - want_nexi).abs() < 2e-3,
                "narrow PGSE eps={eps} Delta={big_delta}: got={got:.6} smex={want_smex:.6} nexi={want_nexi:.6}"
            );
        }
    }

    // 2. Wide clinical pulse SMEX validation (delta = 15 ms, Delta = 30 ms, b = 5 ms/um^2, t_ex = 25 ms):
    //    `vlab compartment` must match exact finite-pulse SMEX ODE to < 2e-4 and differ clearly
    //    from the narrow-pulse NEXI approximation (proving exchange during finite gradient lobes!).
    let (delta_w, big_delta_w, b_w) = (15e-3, 30e-3, 5.0e9);
    let td_w = big_delta_w - delta_w / 3.0;
    let g_w = (b_w / (vlab::GAMMA * vlab::GAMMA * delta_w * delta_w * td_w)).sqrt();
    let seq_wb = pgse_seq(g_w, delta_w, big_delta_w);
    let seq_w0 = pgse_seq(0.0, delta_w, big_delta_w);
    let model_perp = single_stick_model(0.0);
    let got_w = mag(compartment::simulate(&seq_wb, &model_perp, &set).unwrap().total[0])
        / mag(compartment::simulate(&seq_w0, &model_perp, &set).unwrap().total[0]);
    let want_smex_w = smex_wide_pulse_ode(f, 0.0, d_e, t_ex, g_w, delta_w, big_delta_w);
    let approx_nexi_w = nexi_karger_narrow(f, 0.0, d_e, t_ex, b_w, td_w);
    assert!(
        (got_w - want_smex_w).abs() < 2e-4,
        "wide-pulse SMEX mismatch: got={got_w:.6} smex={want_smex_w:.6}"
    );
    assert!(
        (want_smex_w - approx_nexi_w).abs() > 0.005,
        "expected wide pulse to separate SMEX ({want_smex_w:.5}) from narrow NEXI ({approx_nexi_w:.5})"
    );

    // 3. Full 3D isotropic `nexi_gm` & `sandix_gm` presets:
    //    - `nexi_gm` shows strong Delta-dependence with exchange (`target_scale = 1`),
    //      and zero Delta-dependence without exchange (`target_scale = 0`).
    //    - `sandix_gm` combines impermeable spherical soma restriction with neurite exchange.
    let csv = Path::new("data/compartments.csv");
    let nexi = compartment::load_preset(csv, "nexi_gm", PresetOptions::default()).unwrap();
    let nexi_noex = compartment::load_preset(
        csv,
        "nexi_gm",
        PresetOptions { target_scale: 0.0, ..Default::default() },
    )
    .unwrap();
    let sandix = compartment::load_preset(csv, "sandix_gm", PresetOptions::default()).unwrap();
    let sandix_noex = compartment::load_preset(
        csv,
        "sandix_gm",
        PresetOptions { target_scale: 0.0, ..Default::default() },
    )
    .unwrap();
    assert_eq!(nexi.water.len(), 384); // 192 local (neurite, extra) pairs
    assert_eq!(nexi.water_exchange.len(), 192);
    assert_eq!(sandix.water.len(), 385); // 192 pairs + 1 impermeable spherical soma
    assert_eq!(sandix.water_exchange.len(), 192);

    let eval_att = |model: &VoxelModel, delta: f64, big_delta: f64, b_si: f64| {
        let td = big_delta - delta / 3.0;
        let g = (b_si / (vlab::GAMMA * vlab::GAMMA * delta * delta * td)).sqrt();
        let sb = mag(compartment::simulate(&pgse_seq(g, delta, big_delta), model, &set)
            .unwrap()
            .total[0]);
        let s0 = mag(compartment::simulate(&pgse_seq(0.0, delta, big_delta), model, &set)
            .unwrap()
            .total[0]);
        sb / s0
    };
    let e_short = eval_att(&nexi, 10e-3, 20e-3, 6e9);
    let e_long = eval_att(&nexi, 10e-3, 60e-3, 6e9);
    assert!(
        e_long < e_short - 0.015,
        "nexi_gm must attenuate more at longer Delta due to exchange: short={e_short:.5}, long={e_long:.5}"
    );
    let e0_short = eval_att(&nexi_noex, 10e-3, 20e-3, 6e9);
    let e0_long = eval_att(&nexi_noex, 10e-3, 60e-3, 6e9);
    assert!(
        (e0_short - e0_long).abs() < 1e-5,
        "nexi_gm without exchange must be Delta-independent: short={e0_short:.6}, long={e0_long:.6}"
    );

    let sx_ex = eval_att(&sandix, 10e-3, 60e-3, 6e9);
    let sx_no = eval_att(&sandix_noex, 10e-3, 60e-3, 6e9);
    assert!(
        sx_ex < sx_no - 0.005,
        "sandix_gm exchange must reduce high-b signal at long Delta: ex={sx_ex:.5}, noex={sx_no:.5}"
    );

    // Adversarial guard: negative target_scale is refused cleanly.
    assert!(
        compartment::load_preset(
            csv,
            "nexi_gm",
            PresetOptions { target_scale: -0.5, ..Default::default() }
        )
        .is_err()
    );
}

/// Still water beside a bound pool that keeps to itself, so that only pulses change it.
fn lonely_bound(t2star: f64, t2: f64) -> VoxelModel {
    serde_json::from_value(serde_json::json!({
        "name": "lonely", "m0": 1.0,
        "water": [{"name": "w", "fraction": 1.0, "t1": 1.5, "t2": 0.05, "t2star": t2star}],
        "bound": [{"name": "b", "pool_ratio": 0.1, "r1": 0.0, "t2": t2, "lineshape": "super-lorentz"}],
    }))
    .unwrap()
}

/// What is left of the bound pool after these pulses, as a share of equilibrium.
fn bound_left(model: &VoxelModel, pulses: &[(&Rf, f64)]) -> f64 {
    let mut seq = Builder::new();
    for &(rf, freq) in pulses {
        seq = seq.rf_event(rf.clone(), freq, RfUse::Excitation).wait(0.01);
    }
    let set = CSettings { cycles: Some(1), ..Default::default() };
    compartment::simulate(&seq.read().finish(), model, &set).unwrap().bound_mz[0][0] / 0.1
}

#[test]
fn a_short_block_saturates_the_bound_pool_over_its_spectrum() {
    let t2 = 12e-6;
    let model = lonely_bound(0.05, t2);
    for (t, b1) in [(1e-4, 40e-6), (2e-4, 30e-6), (5e-4, 20e-6), (1e-3, 10e-6)] {
        // The rate of saturation integrated over the spectrum of a block, which is a sinc.
        let step = (0.05_f64 / t).min(20.0);
        let share = |f: f64| (PI * f * t).sin().powi(2) / (PI * f * t).powi(2) * t * step;
        let most = (300e3 / step) as i64;
        let line: f64 = (-most..most)
            .map(|k| (k as f64 + 0.5) * step)
            .map(|f| share(f) * vlab::mt::super_lorentzian(f, t2))
            .sum();
        let right = (-PI * (GAMMA * b1).powi(2) * t * line).exp();
        let centre = (-PI * (GAMMA * b1).powi(2) * t * vlab::mt::super_lorentzian(0.0, t2)).exp();
        for n in [1, 100] {
            let rf = Rf { dt: t / n as f64, b1: vec![(b1, 0.0); n] };
            let got = bound_left(&model, &[(&rf, 0.0)]);
            assert!((got - right).abs() < 2e-4, "{t} s in {n}: {got} against {right}");
        }
        assert!(right - centre > 2e-3, "{t} s: {right} and {centre} have to differ");
    }
}

#[test]
fn pieces_of_different_pulses_saturate_by_their_own_spectrum() {
    // Both pulses start alike, but only one keeps its two bands. Nothing recovers or exchanges, so
    // together they leave the product of what each leaves, in either order.
    let dt = 1e-5;
    let wave = |i: usize| (2.0 * PI * 5000.0 * (i as f64 + 0.5) * dt).cos();
    let a = Rf { dt, b1: (0..400).map(|i| (5e-6 * wave(i), 0.0)).collect() };
    let mut b = a.clone();
    b.b1[200..].fill((5e-6, 0.0));
    for t2star in [0.05, 0.02, 0.01] {
        let model = lonely_bound(t2star, 10e-6);
        let (only_a, only_b) = (bound_left(&model, &[(&a, 0.0)]), bound_left(&model, &[(&b, 0.0)]));
        assert!(only_a - only_b > 0.05);
        for order in [[(&a, 0.0), (&b, 0.0)], [(&b, 0.0), (&a, 0.0)]] {
            let both = bound_left(&model, &order);
            assert!((both - only_a * only_b).abs() < 1e-9, "T2* {t2star}: {both}");
        }
    }
}

#[test]
fn the_length_of_a_cylinder_axis_does_not_matter() {
    let model = |axes: [[f64; 3]; 2]| -> VoxelModel {
        let pool = |i: usize| {
            serde_json::json!({
                "name": format!("w{i}"), "fraction": 0.5, "t1": 1.5, "t2": 0.08, "t2star": 0.08,
                "restriction": {"shape": "cylinder", "radius": 5e-6, "diffusivity": 2e-9, "axis": axes[i]},
            })
        };
        let bound = [0, 1].map(|i| {
            serde_json::json!({
                "name": format!("b{i}"), "pool_ratio": 0.05, "r1": 1.0, "t2": 1e-5, "lineshape": "lorentz",
            })
        });
        let exchange = [0, 1]
            .map(|i| serde_json::json!({"bound": i, "water": i, "rate_bound_to_water": 20.0}));
        serde_json::from_value(serde_json::json!({
            "name": "cylinders", "m0": 1.0, "water": [pool(0), pool(1)],
            "bound": bound, "bound_exchange": exchange,
        }))
        .unwrap()
    };
    let g = [0.0, 0.0, 0.3];
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(0.02, g)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(0.02, g)
        .read()
        .finish();
    let set = CSettings { cycles: Some(1), ..Default::default() };
    let both = |axes| {
        let out = compartment::simulate(&seq, &model(axes), &set).unwrap();
        [mag(out.compartments[0][0]), mag(out.compartments[1][0])]
    };
    let long = 26.0_f64.sqrt();
    let unit = both([[0.0, 0.0, 1.0], [5.0 / long, 0.0, 1.0 / long]]);
    assert!(unit[0] > 10.0 * unit[1]);
    for axis in [[5.0, 0.0, 1.0], [-5.0, 0.0, -1.0]] {
        let there = both([[0.0, 0.0, 1.0], axis]);
        let back = both([axis, [0.0, 0.0, 1.0]]);
        for (got, want) in
            [(there[0], unit[0]), (there[1], unit[1]), (back[1], unit[0]), (back[0], unit[1])]
        {
            assert!((got - want).abs() < 1e-9, "{axis:?}: {got} against {want}");
        }
    }
}

#[test]
fn chemical_shifts_of_presets_scale_with_the_field() {
    let csv = Path::new("data/compartments.csv");
    let ppm = [("amide", 3.5), ("noe", -3.5), ("glutamate", 3.0)];
    for preset in ["cest_gm", "cest_wm"] {
        for field_t in [3.0, 7.0, 9.4] {
            let opts = PresetOptions { field_t, ..Default::default() };
            let model = compartment::load_preset(csv, preset, opts).unwrap();
            for (name, shift) in ppm {
                let pool = model.water.iter().find(|w| w.name == name).unwrap();
                let want = shift * 1e-6 * GAMMA_HZ_PER_T * field_t;
                assert!((pool.freq_offset_hz - want).abs() < 1e-9, "{preset} {name} {field_t} T");
            }
        }
    }
    for field_t in [0.0, -7.0, f64::NAN] {
        let opts = PresetOptions { field_t, ..Default::default() };
        assert!(compartment::load_preset(csv, "cest_gm", opts).is_err());
    }
    let late = PresetOptions { cardiac_phase: Some(7.0), ..Default::default() };
    assert!(compartment::load_preset(csv, "glymphatic", late).is_err());
    let still = PresetOptions { cardiac_phase: Some(0.5), ..Default::default() };
    assert!(compartment::load_preset(csv, "gm_mt", still).is_err());
}

#[test]
fn models_that_would_be_misread_are_refused() {
    let good = lonely_bound(0.05, 1e-5);
    assert!(good.validate().is_ok());
    let mut shifted = good.clone();
    shifted.bound[0].freq_offset_hz = f64::INFINITY;
    assert!(shifted.validate().is_err());
    let mut twice = good.clone();
    twice.water[0].fraction = 0.5;
    twice.water.push(twice.water[0].clone());
    assert!(twice.validate().unwrap_err().contains("'w'"));
    twice.water[1].name = "v".into();
    twice.water_exchange = vec![WaterExchange { from: 0, to: 1, rate: 10.0 }];
    assert!(twice.validate().is_ok());
    twice.water_exchange[0].rate = 1e18;
    assert!(twice.validate().is_err());
}

#[test]
fn b0_sign_in_compartment_matches_vlab_signal() {
    // `--b0` means Hz above center in both kernels.
    let seq = Builder::new()
        .pulse(30.0, 0.0, RfUse::Excitation)
        .wait(10e-3)
        .read()
        .spoil(2e-3, 8.0)
        .wait(30e-3)
        .finish();
    let prog = vlab::signal::Program::new(&seq).unwrap();
    let tissue = vlab::tissue::Tissue::water(1.0, 1.5, 0.05, 0.05).pools;
    let model = VoxelModel {
        name: "water".into(),
        m0: 1.0,
        water: vec![WaterPool {
            name: "w".into(),
            fraction: 1.0,
            t1: 1.5,
            t2: 0.05,
            t2star: 0.05,
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }],
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };
    for hz in [10.0_f64, -10.0] {
        let s = vlab::signal::simulate(
            &prog,
            &tissue,
            &vlab::signal::Settings { b0: hz, cycles: Some(1), ..Default::default() },
        )
        .unwrap();
        let c = compartment::simulate(
            &seq,
            &model,
            &CSettings { b0: hz, cycles: Some(1), ..Default::default() },
        )
        .unwrap();
        let p_sig = s.transverse[0].1.atan2(s.transverse[0].0);
        let p_cmp = c.total[0].1.atan2(c.total[0].0);
        assert!(p_sig.abs() > 0.5, "expected clear phase accrual at {hz} Hz: {p_sig}");
        assert!((p_sig - p_cmp).abs() < 1e-4, "b0={hz} Hz: signal={p_sig} vs compartment={p_cmp}");
    }
}

#[test]
fn restricted_water_wall_reach_scales_linearly_with_radius() {
    // q * radius scales exactly with radius.
    let seq = Builder::new()
        .pulse(20.0, 0.0, RfUse::Excitation)
        .grad_const(2e-3, [-0.015, 0.0, 0.0])
        .grad_const(2e-3, [0.015, 0.0, 0.0])
        .read()
        .finish();
    let run_radius = |radius: f64| -> f64 {
        let model = VoxelModel {
            name: "cell".into(),
            m0: 1.0,
            water: vec![WaterPool {
                name: "w".into(),
                fraction: 1.0,
                t1: 1.5,
                t2: 0.05,
                t2star: 0.05,
                freq_offset_hz: 0.0,
                diffusion: [[0.0; 3]; 3],
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: Some(vlab::compartment::Restriction {
                    shape: vlab::compartment::Shape::Sphere,
                    radius,
                    diffusivity: 3e-9,
                    axis: [0.0, 0.0, 1.0],
                }),
            }],
            bound: vec![],
            water_exchange: vec![],
            bound_exchange: vec![],
        };
        compartment::simulate(&seq, &model, &CSettings { cycles: Some(1), ..Default::default() })
            .unwrap()
            .wall_reach
    };
    let r5 = run_radius(5e-6);
    let r50 = run_radius(50e-6);
    assert!(r5 > 0.0 && (r50 - 10.0 * r5).abs() < 1e-9 * r50, "r5={r5}, r50={r50}");
}

#[test]
fn nexi_and_sandix_pgse_exchange_attenuation_increases_with_target_scale() {
    // faster exchange attenuates high-b PGSE.
    let csv = Path::new("data/compartments.csv");
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(10e-3, [0.06, 0.0, 0.0])
        .wait(15e-3)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(15e-3)
        .grad_const(10e-3, [0.06, 0.0, 0.0])
        .read()
        .finish();
    for preset in ["nexi_gm", "sandix_gm", "nexi_hetero_gm"] {
        let m0 = compartment::load_preset(
            csv,
            preset,
            PresetOptions { target_scale: 0.0, ..Default::default() },
        )
        .unwrap();
        let m2 = compartment::load_preset(
            csv,
            preset,
            PresetOptions { target_scale: 2.0, ..Default::default() },
        )
        .unwrap();
        let s0 = mag(compartment::simulate(
            &seq,
            &m0,
            &CSettings { cycles: Some(1), ..Default::default() },
        )
        .unwrap()
        .total[0]);
        let s2 = mag(compartment::simulate(
            &seq,
            &m2,
            &CSettings { cycles: Some(1), ..Default::default() },
        )
        .unwrap()
        .total[0]);
        assert!(s2 < s0 - 1e-4, "{preset}: expected exchange attenuation ({s2} vs {s0})");
    }
}

#[test]
fn myelin_fibre_frequency_follows_hollow_cylinder_orientation_angle() {
    // orientation angle sets axon & myelin shift.
    let csv = Path::new("data/compartments.csv");
    let par = compartment::load_preset(
        csv,
        "myelin_fibre",
        PresetOptions { axis: [0.0, 0.0, 1.0], field_t: 7.0, ..Default::default() },
    )
    .unwrap();
    let perp = compartment::load_preset(
        csv,
        "myelin_fibre",
        PresetOptions { axis: [1.0, 0.0, 0.0], field_t: 7.0, ..Default::default() },
    )
    .unwrap();
    // Parallel (0 deg): axon shift = 0, outer = 0; perpendicular (90 deg): strong myelin/axon shift.
    assert!(par.water.iter().find(|w| w.name == "outer_water").unwrap().freq_offset_hz == 0.0);
    assert!(perp.water.iter().find(|w| w.name == "outer_water").unwrap().freq_offset_hz == 0.0);
    let m_par = par.water.iter().find(|w| w.name == "myelin_water").unwrap().freq_offset_hz;
    let m_perp = perp.water.iter().find(|w| w.name == "myelin_water").unwrap().freq_offset_hz;
    let a_perp = perp.water.iter().find(|w| w.name == "axon_water").unwrap().freq_offset_hz;
    assert!(m_perp > m_par + 10.0, "myelin shift should rise at 90 deg: {m_par} vs {m_perp}");
    assert!(a_perp < -5.0, "axon shift should be negative at 90 deg: {a_perp}");
}

#[test]
fn smooth_and_anisotropic_super_lorentz_ihmt_blood_ivim_watson_and_fcd_models() {
    use vlab::cest::ExchangeKinetics;
    use vlab::compartment::{
        asl_blood_magnetization, blood_pool, fcd_iib_lesion_model, ivim_ballistic_model,
        load_preset_rows, myelin_fibre_anisotropic, watson_axes,
    };
    use vlab::mt::{
        DipolarOrder, super_lorentzian, super_lorentzian_fiber, super_lorentzian_smooth,
    };

    // 1. C1-smooth Super-Lorentzian matches exact SL above cutoff and is strictly peaking & smooth at 0:
    let t2b = 12e-6;
    assert!(
        (super_lorentzian_smooth(2500.0, t2b, 1000.0) - super_lorentzian(2500.0, t2b)).abs()
            < 1e-12
    );
    let g0 = super_lorentzian_smooth(0.0, t2b, 1000.0);
    let g500 = super_lorentzian_smooth(500.0, t2b, 1000.0);
    let g1000 = super_lorentzian_smooth(1000.0, t2b, 1000.0);
    assert!(g0 > g500 && g500 > g1000 && (g1000 - super_lorentzian(1000.0, t2b)).abs() < 1e-12);

    // 2. Anisotropic cylindrical myelin-bilayer Super-Lorentzian (Pampel 2015):
    //    - Parallel fiber (cos=1) is a pure Gaussian: sqrt(2/pi) * T2b * exp(-2 (2*pi*df*T2b)^2).
    //    - Perpendicular fiber (cos=0) has |3 cos^2(phi) - 1| up to 2 -> broader far wing (>= 15 kHz)
    //      and narrower intermediate shoulder (~3 kHz).
    let g_par_0 = super_lorentzian_fiber(0.0, t2b, 1.0);
    let want_par_0 = (2.0 / PI).sqrt() * t2b;
    assert!((g_par_0 - want_par_0).abs() < 1e-12);
    let g_par_3k = super_lorentzian_fiber(3000.0, t2b, 1.0);
    let g_perp_3k = super_lorentzian_fiber(3000.0, t2b, 0.0);
    let g_par_20k = super_lorentzian_fiber(20_000.0, t2b, 1.0);
    let g_perp_20k = super_lorentzian_fiber(20_000.0, t2b, 0.0);
    assert!(
        g_par_3k > g_perp_3k && g_perp_20k > 3.0 * g_par_20k,
        "fiber orientation contrast: 3kHz ({g_par_3k:.4e} vs {g_perp_3k:.4e}), 20kHz ({g_par_20k:.4e} vs {g_perp_20k:.4e})"
    );

    // 3. Dipolar order (ihMT) in compartment::simulate:
    //    Single-offset (+7 kHz) saturation builds dipolar order and protects M_zb, whereas
    //    dual-frequency cosine-modulated (+-7 kHz) of equal B1_rms crushes dipolar order ->
    //    strictly lower bound Mz (positive ihMTR)!
    let mut ihmt_model = lonely_bound(0.05, 12e-6);
    ihmt_model.bound[0].dipolar = Some(DipolarOrder { t1d: 8e-3, local_hz: 6000.0, fraction: 1.0 });
    let dt = 1e-5;
    let n_samp = 1000usize; // 10 ms pulse
    let b1_single = 8e-6;
    let single_rf = Rf {
        dt,
        b1: (0..n_samp)
            .map(|i| {
                let ph = 2.0 * PI * 7000.0 * (i as f64 + 0.5) * dt;
                (b1_single * ph.cos(), b1_single * ph.sin())
            })
            .collect(),
    };
    // Cosine-modulated dual-frequency (+-7 kHz) with equal B1_rms (amplitude = sqrt(2) * b1_single):
    let dual_rf = Rf {
        dt,
        b1: (0..n_samp)
            .map(|i| {
                let ph = 2.0 * PI * 7000.0 * (i as f64 + 0.5) * dt;
                (b1_single * std::f64::consts::SQRT_2 * ph.cos(), 0.0)
            })
            .collect(),
    };
    let mz_single = bound_left(&ihmt_model, &[(&single_rf, 0.0)]);
    let mz_dual = bound_left(&ihmt_model, &[(&dual_rf, 0.0)]);
    assert!(
        mz_single - mz_dual > 0.03,
        "ihMT dipolar protection expected mz_single ({mz_single:.4}) > mz_dual ({mz_dual:.4})"
    );

    // 4. Watson orientation dispersion, biophysical blood, ballistic IVIM, ASL, Arrhenius CEST,
    //    anisotropic myelin_fibre, and FCD IIb lesion model:
    let w_iso = watson_axes([0.0, 0.0, 1.0], 0.0);
    let w_tight = watson_axes([0.0, 0.0, 1.0], 100.0);
    assert!((w_iso.iter().map(|&(_, w)| w).sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(w_tight.len(), 1);

    let art = blood_pool(0.44, 0.98, 7.0, 10e-3).unwrap();
    let ven = blood_pool(0.44, 0.60, 7.0, 10e-3).unwrap();
    assert!(ven.t2 < art.t2 && ven.t2star < art.t2star && ven.freq_offset_hz > art.freq_offset_hz);

    // Ballistic IVIM: bipolar gradient (M1 != 0) attenuates capillary pool, whereas symmetric
    // flow-compensated gradient (M1 == 0) preserves it!
    let ivim = ivim_ballistic_model(0.15, 2e-3, 0.8, 1.5, 0.08).unwrap();
    let set1 = CSettings { cycles: Some(1), ..Default::default() };
    let seq_bipolar = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(15e-3, [0.02, 0.0, 0.0])
        .grad_const(15e-3, [-0.02, 0.0, 0.0])
        .read()
        .finish();
    // Flow-compensated 1:-2:1 gradient (M0 = 0, M1 = 0!):
    let seq_fc = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(7.5e-3, [0.02, 0.0, 0.0])
        .grad_const(15e-3, [-0.02, 0.0, 0.0])
        .grad_const(7.5e-3, [0.02, 0.0, 0.0])
        .read()
        .finish();
    let s_bp = mag(compartment::simulate(&seq_bipolar, &ivim, &set1).unwrap().total[0]);
    let s_fc = mag(compartment::simulate(&seq_fc, &ivim, &set1).unwrap().total[0]);
    assert!(
        s_fc > s_bp + 0.03,
        "flow-compensated IVIM ({s_fc:.4}) must exceed bipolar ({s_bp:.4})"
    );

    assert!(asl_blood_magnetization(1.0, 1.8, 0.5, 1.65, 0.85) < 0.2);
    assert_eq!(asl_blood_magnetization(0.2, 1.8, 0.5, 1.65, 0.85), 1.0);

    let amide = ExchangeKinetics::amide();
    assert!(amide.rate(7.4, 310.15) > amide.rate(7.0, 310.15) * 2.0);
    assert!(amide.rate(7.0, 313.15) > amide.rate(7.0, 310.15) * 1.15);

    let rows = load_preset_rows(Path::new("data/compartments.csv")).unwrap();
    let mf_par = myelin_fibre_anisotropic(
        &rows,
        PresetOptions {
            axis: [0.0, 0.0, 1.0],
            lineshape: Lineshape::SuperLorentz,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let mf_perp = myelin_fibre_anisotropic(
        &rows,
        PresetOptions {
            axis: [1.0, 0.0, 0.0],
            lineshape: Lineshape::SuperLorentz,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(
        mf_perp.water[2].t2star < mf_par.water[2].t2star,
        "extracellular R2* must increase at 90 deg"
    );

    let healthy = fcd_iib_lesion_model(&rows, 7.0, 1.0, 1.0).unwrap();
    let lesion = fcd_iib_lesion_model(&rows, 7.0, 19.0 / 30.1, 0.5).unwrap();
    assert!(
        lesion.water[1].t2star > healthy.water[1].t2star,
        "iron depletion raises T2* in FCD IIb"
    );
}

#[test]
fn noise_model_bound_lineshape_and_tissue_voxel_bridge() {
    use vlab::image::{ImageSettings, NoiseModel};
    use vlab::mt::{BoundLineshape, Lineshape, TwoPool};
    use vlab::tissue::Tissue;

    // 1. Type-safe NoiseModel clears conflicting fields and validates conflicts:
    let s = ImageSettings::default().with_noise(NoiseModel::Density(1e-4));
    assert_eq!(s.noise_model().unwrap(), NoiseModel::Density(1e-4));
    let mut bad = s.clone();
    bad.noise_sigma = 0.01;
    assert!(bad.noise_model().is_err(), "both sigma and density must fail");

    // 2. Unified BoundLineshape evaluator:
    let g_lor = BoundLineshape::Lorentz.absorption_hz(5000.0, 12e-6, [0.0, 0.0, 1.0]);
    let g_sl = BoundLineshape::SuperLorentz.absorption_hz(5000.0, 12e-6, [0.0, 0.0, 1.0]);
    let g_sm = BoundLineshape::SuperLorentzSmooth.absorption_hz(500.0, 12e-6, [0.0, 0.0, 1.0]);
    let g_par = BoundLineshape::Fiber { axis: [0.0, 0.0, 1.0] }.absorption_hz(
        20_000.0,
        12e-6,
        [0.0, 0.0, 1.0],
    );
    let g_perp = BoundLineshape::Fiber { axis: [1.0, 0.0, 0.0] }.absorption_hz(
        20_000.0,
        12e-6,
        [0.0, 0.0, 1.0],
    );
    assert!(g_sl > g_lor && g_sm > 0.0 && g_perp > 2.0 * g_par);

    // 3. Tissue -> VoxelModel bridge preserves asymmetric bound pool:
    let mut wm = Tissue::water(0.7, 1.2, 0.045, 0.025);
    wm.pools = TwoPool {
        bound_fraction: 0.2,
        k_bound_to_water: 25.0,
        r1_water: 1.0 / 1.2,
        r1_bound: 1.0,
        t2_water: 0.045,
        t2_bound: 12e-6,
        bound_freq_offset_hz: -700.0,
    };
    let vm = VoxelModel::from_tissue("WM_bridge", &wm, Lineshape::SuperLorentz);
    assert!(vm.validate().is_ok());
    assert_eq!(vm.bound.len(), 1);
    assert!((vm.bound[0].pool_ratio - 0.25).abs() < 1e-12);
    assert!((vm.bound[0].freq_offset_hz - (-700.0)).abs() < 1e-12);
}
