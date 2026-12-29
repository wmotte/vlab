//! Verification tests for scanner hardware physics:
//! PNS (IEC hyperbolic & SAFE), local 10g & pTx VOP SAR, GIRF / eddy currents,
//! and concomitant (Maxwell) magnetic fields.

use crate::common;

use std::f64::consts::{PI, TAU};
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, Lineshape, VoxelModel},
    hardware::{
        concomitant::Concomitant,
        girf::{B0Eddy, GradientModel, GradientModelKind, LinearEddy},
        pns::{PnsKind, PnsModel, SafeAxis},
        vop::{BlockDrive, VopModel},
    },
    pulse::{Rf, block},
    safety::{self, Coil, Verdict},
    seq::{RfEvent, RfUse, Sequence, Waveform},
    signal::{self, Program, Settings, profile::Profile},
    tissue::Tissue,
};

fn add_grad(b: &mut common::Builder, w: Waveform) -> usize {
    b.0.gradients.push(w);
    b.0.gradients.len() - 1
}

fn add_rf(b: &mut common::Builder, mut rf: Rf, phase: f64, use_: RfUse) -> usize {
    if phase != 0.0 {
        let (s, c) = phase.sin_cos();
        for (x, y) in &mut rf.b1 {
            (*x, *y) = (*x * c - *y * s, *x * s + *y * c);
        }
    }
    b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
    b.0.rf.len() - 1
}

fn water_model(t1: f64, t2: f64) -> VoxelModel {
    let t = Tissue::water(1.0, t1, t2, t2);
    VoxelModel::from_two_pool("water", 1.0, t2, &t.pools, Lineshape::Lorentz)
}

fn iec_model() -> PnsModel {
    PnsModel {
        name: "IEC test".into(),
        source: "IEC 60601-2-33".into(),
        limit_percent: 80.0,
        population_cv: None,
        kind: PnsKind::IecHyperbolic {
            rheobase_t_per_s: 20.0,
            chronaxie_s: 0.00036,
            axis_scale_m: [0.33, 0.33, 0.33],
        },
    }
}

fn single_trapezoid(axis: usize, amp: f64, rise: f64, flat: f64, cycle: f64) -> Sequence {
    let mut b = common::Builder::new();
    let w = vec![(0.0, 0.0), (rise, amp), (rise + flat, amp), (2.0 * rise + flat, 0.0)];
    let g = add_grad(&mut b, w);
    let mut grads = [None; 3];
    grads[axis] = Some(g);
    b.block(cycle, None, grads, false).finish()
}

#[test]
fn iec_pns_matches_exact_strength_duration_formula() {
    // Long cycle (1 s) so prior cycles have negligible tail; single ramp of duration `dt`
    // has exact peak R = (alpha * amp) / (rheobase * (chronaxie + dt)).
    let model = iec_model();
    let amp = 0.025; // 25 mT/m -> single axis 68.75% (< 80%), oblique 119.1% (> 80%)
    let rise = 0.00024;
    let seq = single_trapezoid(0, amp, rise, 0.010, 1.0);
    let r = model.evaluate(&seq).unwrap();
    let expected = 100.0 * (0.33 * amp) / (20.0 * (0.00036 + rise));
    assert!(
        (r.peak_percent - expected).abs() < 1e-4,
        "got {}, expected {}",
        r.peak_percent,
        expected
    );
    assert!((r.peak_per_axis_percent[0] - expected).abs() < 1e-4);
    assert_eq!(r.peak_per_axis_percent[1], 0.0);
    assert!(!r.exceeded);

    // Oblique ramp on all three axes simultaneously: vector sum = sqrt(3) * single axis.
    let mut b = common::Builder::new();
    let w = vec![(0.0, 0.0), (rise, amp), (rise + 0.010, amp), (2.0 * rise + 0.010, 0.0)];
    let g = add_grad(&mut b, w);
    let oblique = b.block(1.0, None, [Some(g), Some(g), Some(g)], false).finish();
    let ro = model.evaluate(&oblique).unwrap();
    assert!((ro.peak_percent - expected * 3.0_f64.sqrt()).abs() < 1e-4);
    assert!(ro.exceeded);
}

#[test]
fn safe_pns_matches_analytical_first_order_response() {
    let tau = [0.0005, 0.002, 0.010];
    let a = [0.3, 0.5, 0.2];
    let g_scale = 100.0; // T/m/s
    let axis = SafeAxis { tau_s: tau, a, g_scale };
    let model = PnsModel {
        name: "SAFE test".into(),
        source: "Hebrank & Gebhardt 2000".into(),
        limit_percent: 80.0,
        population_cv: None,
        kind: PnsKind::Safe { axes: [axis, axis, axis] },
    };
    let slew = 120.0; // T/m/s
    let rise = 0.0003; // 36 mT/m
    let seq = single_trapezoid(2, slew * rise, rise, 0.1, 2.0);
    let r = model.evaluate(&seq).unwrap();
    // On first ramp from rest (long 2 s cycle -> steady-state initial value ~ 0):
    let expected =
        100.0 * (0..3).map(|k| a[k] * slew * (1.0 - (-rise / tau[k]).exp())).sum::<f64>() / g_scale;
    assert!(
        (r.peak_percent - expected).abs() < 1e-6,
        "got {}, expected {}",
        r.peak_percent,
        expected
    );
}

#[test]
fn pns_rejects_gradient_jump() {
    let mut b = common::Builder::new();
    let g = add_grad(&mut b, vec![(0.0, 0.02), (0.01, 0.02)]);
    let seq = b.block(0.02, None, [Some(g), None, None], false).finish();
    let r = iec_model().evaluate(&seq).unwrap();
    assert!(r.peak_percent.is_infinite() && r.exceeded);
}

#[test]
fn single_channel_local_10g_sar_flips_at_design_limit() {
    let coil = Coil {
        name: "Nova lokaal".into(),
        source: "test".into(),
        sar_factor: Some(2.5),
        sar_local_10g_factor: Some(9.5),
        transmit_channels: Some(1),
        ..Coil::default()
    };
    // 7.1 W/kg / 9.5 W/kg/uT^2 => B1+rms = 0.8645 uT (below 0.894 uT head-SAR limit,
    // so local 10g SAR triggers FIRST!).
    let b1_lim = (7.1_f64 / 9.5).sqrt() * 1e-6;
    let make = |b1: f64| {
        let mut b = common::Builder::new();
        let rf = add_rf(&mut b, Rf { dt: 1.0, b1: vec![(b1, 0.0)] }, 0.0, RfUse::Other);
        b.block(1.0, Some(rf), [None; 3], false).finish()
    };
    let ok = safety::check(&make(0.995 * b1_lim), &coil);
    assert_eq!(ok.verdict, Verdict::NotRejected);
    assert!(ok.local_windows.is_some());

    let bad = safety::check(&make(1.005 * b1_lim), &coil);
    assert_eq!(bad.verdict, Verdict::Rejected);
    assert!(bad.reasons.iter().any(|r| r.contains("local SAR (10 g)")));

    // Invalid local factor lower than head factor must never be cleared.
    let invalid = Coil { sar_local_10g_factor: Some(1.0), ..coil };
    assert_eq!(safety::check(&make(0.5 * b1_lim), &invalid).verdict, Verdict::NotAssessed);
}

#[test]
fn ptx_vop_sar_matches_quadratic_form_and_rejects_non_psd() {
    // 2-channel Hermitian PSD Q-matrix with off-diagonal coupling:
    // Q = [[2, 1 - i], [1 + i, 2]]; eigenvalues are 2 +/- sqrt(2) > 0.
    let q_local = vec![vec![[2.0, 0.0], [1.0, -1.0]], vec![[1.0, 1.0], [2.0, 0.0]]];
    let q_head = vec![vec![[0.5, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [0.5, 0.0]]];
    let model = VopModel {
        name: "2ch test".into(),
        source: "synthetic".into(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: Some(1.0),
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: q_head.clone(),
        vops: vec![q_local.clone()],
        ..VopModel::default()
    };
    // Drive b = [1, 1 + i] / sqrt(2) (so |b0|^2 = 0.5, |b1|^2 = 1.0):
    // b^H Q b = 2*0.5 + 2*1.0 + 2 Re( (1/sqrt(2)) * (1 - i) * ((1 + i)/sqrt(2)) )
    //         = 3.0 + 2 Re( 2 / 2 ) = 5.0 W/kg unscaled -> 1.4 * 5.0 = 7.0 W/kg.
    let s2 = 2.0_f64.sqrt();
    let drive = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s: 1.0,
        channels: 2,
        hz: vec![[1.0 / s2, 0.0], [1.0 / s2, 1.0 / s2]],
    };
    let rep = model.evaluate_cycle(1.0, &[drive], None).unwrap();
    assert!((rep.local_10g_windows[1].sar_w_per_kg - 7.0).abs() < 1e-12);
    assert!((rep.head_windows[1].sar_w_per_kg - 1.4 * 0.75).abs() < 1e-12);
    assert!(!rep.exceeded);

    // Opposite phase on channel 1 gives destructive interference:
    // b = [1/sqrt(2), -(1+i)/sqrt(2)] => b^H Q b = 3.0 - 2.0 = 1.0 -> 1.4 W/kg.
    let destructive = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s: 1.0,
        channels: 2,
        hz: vec![[1.0 / s2, 0.0], [-1.0 / s2, -1.0 / s2]],
    };
    let rep_d = model.evaluate_cycle(1.0, &[destructive], None).unwrap();
    assert!((rep_d.local_10g_windows[1].sar_w_per_kg - 1.4).abs() < 1e-12);

    // Non-PSD matrix (eigenvalue 1 - 2 = -1) must be rejected by validate!
    let bad_vop = VopModel {
        vops: vec![vec![vec![[1.0, 0.0], [2.0, 0.0]], vec![[2.0, 0.0], [1.0, 0.0]]]],
        ..model
    };
    assert!(bad_vop.validate().is_err());
}

#[test]
fn girf_parametric_and_tabulated_match_analytical_eddy_and_b0_phase() {
    // Simple gradient echo with a trapezoidal gradient on z and a zeroth-order B0 eddy current.
    let mut b = common::Builder::new();
    let exc = add_rf(&mut b, block(1e-6, 90.0), 0.0, RfUse::Excitation);
    b = b.block(1e-4, Some(exc), [None; 3], false);
    // Step-like fast ramp (20 us) to 20 mT/m held for 2 ms, then ramp down, followed by readout at 4 ms.
    let amp = 0.020;
    let ramp = 2e-5;
    let flat = 0.002;
    let g_wave = vec![(0.0, 0.0), (ramp, amp), (ramp + flat, amp), (2.0 * ramp + flat, 0.0)];
    let g = add_grad(&mut b, g_wave);
    let b_rephase = add_grad(
        &mut b,
        vec![(0.0, 0.0), (ramp, -amp), (ramp + flat, -amp), (2.0 * ramp + flat, 0.0)],
    );
    let seq = b
        .block(0.004, None, [None, None, Some(g)], false)
        .block(0.0021, None, [None, None, Some(b_rephase)], false)
        .block(0.002, None, [None; 3], true)
        .finish();

    let tau_b0 = 0.005;
    let beta = 400.0; // Hz / (T/m) -> 8 Hz peak B0 eddy shift for 20 mT/m
    let tau_lin = 0.003;
    let alpha = 0.05;
    let girf = GradientModel {
        name: "test girf".into(),
        source: "synthetic".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [0.0, 0.0, 2e-5],
            lowpass_hz: [None, None, Some(15_000.0)],
            eddy_linear: vec![LinearEddy {
                from_axis: 2,
                to_axis: 2,
                amplitude: alpha,
                tau_s: tau_lin,
            }],
            eddy_b0: vec![B0Eddy { from_axis: 2, hz_per_t_per_m: beta, tau_s: tau_b0 }],
        },
    };
    let distorted = girf.apply(&seq).unwrap();
    assert!(!distorted.b0_offsets.is_empty());

    // Build an equivalent tabulated frequency-domain GIRF from the exact analytic transfer function
    // and verify the distorted z-gradient and B0 eddy waveform match closely.
    let n_f = 2001;
    let f_max = 50_000.0;
    let freqs: Vec<f64> = (0..n_f).map(|i| f_max * i as f64 / (n_f - 1) as f64).collect();
    let mut linear = vec![vec![vec![[0.0; 2]; n_f]; 3]; 3];
    let mut b0_tbl = vec![vec![[0.0; 2]; n_f]; 3];
    for (k, &f) in freqs.iter().enumerate() {
        let (h, h0) = girf.analytic_response(f).unwrap();
        for to in 0..3 {
            for from in 0..3 {
                linear[to][from][k] = h[to][from];
            }
            b0_tbl[to][k] = h0[to];
        }
    }
    let tabulated = GradientModel {
        name: "tabulated".into(),
        source: "analytic".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Tabulated {
            frequencies_hz: freqs,
            linear,
            b0_hz_per_t_per_m: Some(b0_tbl),
        },
    };
    let dist_tab = tabulated.apply(&seq).unwrap();

    // Compare total gradient moment and total B0 eddy phase between parametric and tabulated GIRF.
    let m_param: f64 = distorted
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, blk)| {
            blk.gradients[2].map_or(0.0, |gid| {
                let w = &distorted.gradients[gid];
                w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum::<f64>()
            }) + 0.0 * bi as f64
        })
        .sum();
    let m_tab: f64 = dist_tab
        .blocks
        .iter()
        .map(|blk| {
            blk.gradients[2].map_or(0.0, |gid| {
                let w = &dist_tab.gradients[gid];
                w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum::<f64>()
            })
        })
        .sum();
    assert!((m_param - m_tab).abs() < 2e-7, "m_param={m_param}, m_tab={m_tab}");

    // Verify B0 eddy current shifts the signal phase identically in `vlab::signal` and `vlab::compartment`!
    let b0_only = GradientModel {
        name: "b0 only".into(),
        source: "synthetic".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [0.0; 3],
            lowpass_hz: [None; 3],
            eddy_linear: vec![],
            eddy_b0: vec![B0Eddy { from_axis: 2, hz_per_t_per_m: 1500.0, tau_s: 0.005 }],
        },
    };
    let seq_b0 = b0_only.apply(&seq).unwrap();
    // Compute exact integrated B0 eddy phase up to readout (at block 3, t = 0).
    let expected_cycles: f64 = (0..3)
        .map(|bi| {
            seq_b0.b0_offset(bi).map_or(0.0, |w| {
                w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum::<f64>()
            })
        })
        .sum();
    assert!(expected_cycles.abs() > 0.02, "expected nontrivial B0 eddy phase");

    let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let set = Settings { cycles: Some(1), spins: 64, ..Default::default() };
    let s_nom = signal::simulate(&Program::new(&seq).unwrap(), &tissue.pools, &set).unwrap();
    let s_eddy = signal::simulate(&Program::new(&seq_b0).unwrap(), &tissue.pools, &set).unwrap();
    let phase_nom = s_nom.transverse[0].1.atan2(s_nom.transverse[0].0);
    let phase_eddy = s_eddy.transverse[0].1.atan2(s_eddy.transverse[0].0);
    let mut dphi_sig = phase_eddy - phase_nom;
    while dphi_sig > PI {
        dphi_sig -= TAU;
    }
    while dphi_sig < -PI {
        dphi_sig += TAU;
    }
    assert!(
        (dphi_sig - TAU * expected_cycles).abs() < 1e-4,
        "signal dphi={dphi_sig}, expected={}",
        TAU * expected_cycles
    );

    let model = water_model(1.0, 0.08);
    let cset = compartment::Settings { cycles: Some(1), ..Default::default() };
    let c_nom = compartment::simulate(&seq, &model, &cset).unwrap();
    let c_eddy = compartment::simulate(&seq_b0, &model, &cset).unwrap();
    let mut dphi_comp =
        c_eddy.total[0].1.atan2(c_eddy.total[0].0) - c_nom.total[0].1.atan2(c_nom.total[0].0);
    while dphi_comp > PI {
        dphi_comp -= TAU;
    }
    while dphi_comp < -PI {
        dphi_comp += TAU;
    }
    assert!(
        (dphi_comp - TAU * expected_cycles).abs() < 1e-4,
        "compartment dphi={dphi_comp}, expected={}",
        TAU * expected_cycles
    );
}

#[test]
fn concomitant_maxwell_field_gradient_and_spin_echo_dephasing() {
    let conc = Concomitant::new(7.0, 0.35).unwrap();
    let g = [0.025, -0.018, 0.032];
    let r = [0.06, -0.04, 0.07];
    let grad = conc.gradient_t_per_m(g, r);
    // Finite-difference check of grad B_c against B_c.
    let h = 1e-7;
    for axis in 0..3 {
        let mut rp = r;
        let mut rm = r;
        rp[axis] += h;
        rm[axis] -= h;
        let fd = (conc.field_t(g, rp) - conc.field_t(g, rm)) / (2.0 * h);
        assert!((grad[axis] - fd).abs() < 1e-10, "axis {axis}: {} vs {fd}", grad[axis]);
    }

    // Asymmetric spin echo along z (e.g. 200 mT/m head-insert lobe vs 50 mT/m lobe at 1.5 T):
    // lobe 1 has amplitude G1 over T1, lobe 2 has G2 = 4*G1 over T2 = T1/4 so linear moment
    // G1*T1 == G2*T2 (perfect spin echo at isocentre), while quadratic Maxwell integral differs!
    let b0_test = 1.5;
    let conc_test = Concomitant::new(b0_test, 0.5).unwrap();
    let g1 = 0.050; // 50 mT/m
    let t1 = 0.020; // 20 ms
    let g2 = 0.200; // 200 mT/m
    let t2 = 0.005; // 5 ms
    let build_se = |sym: bool| {
        let mut b = common::Builder::new();
        let exc = add_rf(&mut b, block(1e-6, 90.0), 0.0, RfUse::Excitation);
        let refoc = add_rf(&mut b, block(1e-6, 180.0), PI / 2.0, RfUse::Refocusing);
        let l1 = add_grad(&mut b, vec![(0.0, 0.0), (0.0, g1), (t1, g1), (t1, 0.0)]);
        let l2 = if sym {
            add_grad(&mut b, vec![(0.0, 0.0), (0.0, g1), (t1, g1), (t1, 0.0)])
        } else {
            add_grad(&mut b, vec![(0.0, 0.0), (0.0, g2), (t2, g2), (t2, 0.0)])
        };
        b.block(1e-4, Some(exc), [None; 3], false)
            .block(0.022, None, [None, None, Some(l1)], false)
            .block(1e-4, Some(refoc), [None; 3], false)
            .block(0.022, None, [None, None, Some(l2)], false)
            .block(1e-4, None, [None; 3], true)
            .finish()
    };

    // Place a 2 mm voxel at x = 80 mm (r = [0.08, 0, 0]).
    // For z-gradient with alpha = 0.5:
    // B_c = G^2 x^2 / (8 B0), dB_c/dx = G^2 x / (4 B0).
    let mut seq_asym = build_se(false);
    seq_asym.definitions.insert("VoxelSize".into(), "0.002 0.002 0.002".into());
    let mut seq_sym = build_se(true);
    seq_sym.definitions.insert("VoxelSize".into(), "0.002 0.002 0.002".into());

    let r_pos = [0.08, 0.0, 0.0];
    let seq_asym_mw = conc_test.apply_at_voxel(&seq_asym, r_pos, true).unwrap();
    let seq_sym_mw = conc_test.apply_at_voxel(&seq_sym, r_pos, true).unwrap();

    // Analytical net concomitant phase & attenuation after 180° refocusing:
    // After 180°, phase before refocusing flips sign, so net integral is (G2^2 T2 - G1^2 T1).
    let delta_g2t = g2 * g2 * t2 - g1 * g1 * t1;
    let expected_phase_rad =
        TAU * GAMMA_HZ_PER_T * (delta_g2t * r_pos[0].powi(2) / (8.0 * b0_test));
    let voxel_spread_rad = TAU * GAMMA_HZ_PER_T * (delta_g2t * r_pos[0] / (4.0 * b0_test)) * 0.002;
    let expected_sinc = (voxel_spread_rad / 2.0).sin() / (voxel_spread_rad / 2.0);
    assert!(expected_sinc < 0.99, "expected clear concomitant attenuation, got {expected_sinc}");

    // Check with `Profile` (`vlab signal --at --concomitant`) AND `compartment` (`vlab compartment --at --concomitant`).
    let prof_nom = Profile::new(&seq_asym, 10.0, 10.0, true).unwrap().at(r_pos, 1.0, 0.0).unwrap();
    let prof_mw =
        Profile::new(&seq_asym_mw, 10.0, 10.0, true).unwrap().at(r_pos, 1.0, 0.0).unwrap();
    let prof_sym =
        Profile::new(&seq_sym_mw, 10.0, 10.0, true).unwrap().at(r_pos, 1.0, 0.0).unwrap();

    let mag = |(x, y): (f64, f64)| x.hypot(y);
    let ang = |(x, y): (f64, f64)| y.atan2(x);
    let wrap = |a: f64| {
        let mut x = (a + PI).rem_euclid(TAU) - PI;
        if x < -PI {
            x += TAU;
        }
        x
    };
    let ratio = mag(prof_mw.signal[0]) / mag(prof_nom.signal[0]);
    let dphi = wrap(ang(prof_mw.signal[0]) - ang(prof_nom.signal[0]) - expected_phase_rad);
    assert!(
        (ratio - expected_sinc.abs()).abs() < 1e-4,
        "profile attenuation ratio={ratio}, expected sinc={}",
        expected_sinc.abs()
    );
    assert!(dphi.abs() < 1e-3, "profile phase residual={dphi}, expected={expected_phase_rad}");
    // Symmetric spin echo cancels Maxwell phase and dephasing completely!
    let sym_nom = Profile::new(&seq_sym, 10.0, 10.0, true).unwrap().at(r_pos, 1.0, 0.0).unwrap();
    assert!((mag(prof_sym.signal[0]) - mag(sym_nom.signal[0])).abs() < 1e-6);
    assert!(wrap(ang(prof_sym.signal[0]) - ang(sym_nom.signal[0])).abs() < 1e-6);

    // Cross-check with `compartment::Experiment::at_places`!
    let model = water_model(10.0, 10.0);
    let c_nom = compartment::Experiment::at_places(&seq_asym, vec![r_pos])
        .unwrap()
        .prepare(&model, 1.0)
        .unwrap()
        .at(0.0, Some(1), true)
        .unwrap();
    let c_mw = compartment::Experiment::at_places(&seq_asym_mw, vec![r_pos])
        .unwrap()
        .prepare(&model, 1.0)
        .unwrap()
        .at(0.0, Some(1), true)
        .unwrap();
    let (nx, ny) = c_nom.places[0][0];
    let (mx, my) = c_mw.places[0][0];
    let c_ratio = mx.hypot(my) / nx.hypot(ny);
    let c_dphi = wrap(my.atan2(mx) - ny.atan2(nx) - expected_phase_rad);
    assert!(
        (c_ratio - expected_sinc.abs()).abs() < 1e-4,
        "compartment attenuation ratio={c_ratio}, expected sinc={}",
        expected_sinc.abs()
    );
    assert!(
        c_dphi.abs() < 1e-3,
        "compartment phase residual={c_dphi}, expected={expected_phase_rad}"
    );
}

#[test]
fn tabulated_girf_steady_state_matches_parametric_with_non_pow2_cycle() {
    // 3 ms cycle = 300 samples at 10 us -> n_fft is NOT a multiple of n_cycle!
    // Eddy tau (12 ms) > cycle (3 ms) so periodic steady-state accumulation is substantial.
    let mut b = common::Builder::new();
    let g = add_grad(&mut b, vec![(0.0, 0.0), (1e-4, 0.025), (1.1e-3, 0.025), (1.2e-3, 0.0)]);
    let seq = b.block(0.003, None, [Some(g), None, None], false).finish();

    let param = GradientModel {
        name: "ss param".into(),
        source: "synthetic".into(),
        raster_s: Some(1e-5),
        steady_state: true,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [2e-5, 0.0, 0.0],
            lowpass_hz: [Some(12_000.0), None, None],
            eddy_linear: vec![LinearEddy {
                from_axis: 0,
                to_axis: 0,
                amplitude: 0.04,
                tau_s: 0.008,
            }],
            eddy_b0: vec![B0Eddy { from_axis: 0, hz_per_t_per_m: 300.0, tau_s: 0.012 }],
        },
    };
    let dist_p = param.apply(&seq).unwrap();

    let n_f = 2001;
    let f_max = 50_000.0;
    let freqs: Vec<f64> = (0..n_f).map(|i| f_max * i as f64 / (n_f - 1) as f64).collect();
    let mut linear = vec![vec![vec![[0.0; 2]; n_f]; 3]; 3];
    let mut b0_tbl = vec![vec![[0.0; 2]; n_f]; 3];
    for (k, &f) in freqs.iter().enumerate() {
        let (h, h0) = param.analytic_response(f).unwrap();
        for to in 0..3 {
            for from in 0..3 {
                linear[to][from][k] = h[to][from];
            }
            b0_tbl[to][k] = h0[to];
        }
    }
    let tab = GradientModel {
        name: "ss tab".into(),
        source: "analytic".into(),
        raster_s: Some(1e-5),
        steady_state: true,
        thermal_drift: None,
        kind: GradientModelKind::Tabulated {
            frequencies_hz: freqs,
            linear,
            b0_hz_per_t_per_m: Some(b0_tbl),
        },
    };
    let dist_t = tab.apply(&seq).unwrap();

    // Sample both distorted waveforms on a fine grid and assert RMS agreement (catches any
    // phase shift or zero-gap seam bug!).
    let wp = &dist_p.gradients[dist_p.blocks[0].gradients[0].unwrap()];
    let wt = &dist_t.gradients[dist_t.blocks[0].gradients[0].unwrap()];
    let eval = |w: &Waveform, t: f64| -> f64 {
        let idx = w.partition_point(|p| p.0 <= t).saturating_sub(1).min(w.len() - 2);
        let ((t0, g0), (t1, g1)) = (w[idx], w[idx + 1]);
        if t1 <= t0 { g0 } else { g0 + (g1 - g0) * ((t - t0) / (t1 - t0)) }
    };
    let mut sq_err = 0.0;
    let mut sq_ref = 0.0;
    let n_check = 290;
    for i in 5..(5 + n_check) {
        let t = (i as f64 + 0.5) * 1e-5;
        let vp = eval(wp, t);
        let vt = eval(wt, t);
        sq_err += (vp - vt).powi(2);
        sq_ref += vp.powi(2);
    }
    let rel_rms = (sq_err / sq_ref).sqrt();
    assert!(rel_rms < 2e-3, "steady-state tabulated vs parametric rel_rms={rel_rms}");

    // B0 eddy waveforms must also match closely (both in phase and amplitude).
    let b0p = dist_p.b0_offset(0).unwrap();
    let b0t = dist_t.b0_offset(0).unwrap();
    let mut b0_err = 0.0;
    let mut b0_ref = 0.0;
    for i in 5..(5 + n_check) {
        let t = (i as f64 + 0.5) * 1e-5;
        let vp = eval(b0p, t);
        let vt = eval(b0t, t);
        b0_err += (vp - vt).powi(2);
        b0_ref += vp.powi(2);
    }
    let b0_rel = (b0_err / b0_ref).sqrt();
    assert!(b0_rel < 2e-3, "steady-state B0 tabulated vs parametric rel_rms={b0_rel}");
}

#[test]
fn vop_adversarial_zero_matrices_channel_peak_order_and_branch_and_bound() {
    let eye2 = vec![vec![[1.0, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1.0, 0.0]]];
    let zero2 = vec![vec![[0.0, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [0.0, 0.0]]];

    // All-zero q_head or all-zero vops must be rejected.
    let bad_head = VopModel {
        name: "zero head".into(),
        source: "test".into(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: Some(1.0),
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: zero2.clone(),
        vops: vec![eye2.clone()],
        ..VopModel::default()
    };
    assert!(bad_head.validate().is_err());

    let bad_vops = VopModel { q_head: eye2.clone(), vops: vec![zero2.clone()], ..bad_head };
    assert!(bad_vops.validate().is_err());

    // Peak voltage on channel 1 (with channel 0 == 0) must be caught by max_channel_volts.
    let model_peak = VopModel {
        name: "peak".into(),
        source: "test".into(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: Some(0.1),
        max_channel_volts: Some(5.0),
        max_ut_per_volt: None,
        q_head: eye2.clone(),
        vops: vec![eye2],
        ..VopModel::default()
    };
    let high_ch1 = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s: 1e-4,
        channels: 2,
        hz: vec![[0.0, 0.0], [80.0, 0.0]], // 80 * 0.1 = 8 V > 5 V limit
    };
    let rep_peak = model_peak.evaluate_cycle(1.0, &[high_ch1], None).unwrap();
    assert!((rep_peak.peak_channel_volts - 8.0).abs() < 1e-12);
    assert!(rep_peak.exceeded);

    // Out-of-order RF events must be rejected cleanly.
    let d1 = BlockDrive {
        block_start_s: 0.5,
        delay_s: 0.0,
        dt_s: 1e-3,
        channels: 2,
        hz: vec![[1.0, 0.0], [0.0, 0.0]],
    };
    let d2 = BlockDrive { block_start_s: 0.1, ..d1.clone() };
    assert!(model_peak.evaluate_cycle(1.0, &[d1, d2], None).is_err());

    // Branch-and-bound exactness test: 40 deterministic 4x4 Hermitian PSD VOPs with
    // bursty multi-sample drives over a 15 s cycle (so 10 s window < cycle < 360 s window!).
    let nch = 4usize;
    let make_psd = |seed: usize| -> Vec<Vec<[f64; 2]>> {
        let mut q = vec![vec![[0.0; 2]; nch]; nch];
        // Sum of two rank-1 Hermitian outer products + small diagonal -> strictly PSD.
        for r in 0..2 {
            let mut v = [[0.0; 2]; 4];
            for (i, slot) in v.iter_mut().enumerate() {
                let a = ((seed * 31 + r * 17 + i * 13) % 97) as f64 / 40.0 - 1.0;
                let b = ((seed * 19 + r * 23 + i * 7) % 89) as f64 / 40.0 - 1.0;
                *slot = [a, b];
            }
            for i in 0..nch {
                for j in 0..nch {
                    // v[i] * conj(v[j])
                    q[i][j][0] += v[i][0] * v[j][0] + v[i][1] * v[j][1];
                    q[i][j][1] += v[i][1] * v[j][0] - v[i][0] * v[j][1];
                }
            }
        }
        for (i, row) in q.iter_mut().enumerate() {
            row[i][0] += 0.05;
        }
        q
    };
    let q_head = make_psd(999);
    let vops: Vec<_> = (0..40).map(make_psd).collect();
    let mut drives = Vec::new();
    for e in 0..16 {
        // Cluster first 8 events in [0, 3 s], next 8 events spread in [5, 14 s].
        let t0 = if e < 8 { e as f64 * 0.35 } else { 5.0 + (e - 8) as f64 * 1.1 };
        let mut hz = Vec::with_capacity(20 * nch);
        for s in 0..20 {
            for c in 0..nch {
                let re = ((e * 11 + s * 7 + c * 5) % 41) as f64 * 0.1 - 2.0;
                let im = ((e * 13 + s * 3 + c * 9) % 37) as f64 * 0.1 - 1.8;
                hz.push([re, im]);
            }
        }
        drives.push(BlockDrive { block_start_s: t0, delay_s: 0.0, dt_s: 1e-3, channels: nch, hz });
    }
    let full_model = VopModel {
        name: "40 vops".into(),
        source: "test".into(),
        channels: nch,
        safety_factor: 1.4,
        volts_per_hz: Some(0.5),
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: q_head.clone(),
        vops: vops.clone(),
        ..VopModel::default()
    };
    let rep_all = full_model.evaluate_cycle(15.0, &drives, None).unwrap();

    // Brute-force check every VOP individually (no pruning possible with 1 VOP).
    let mut brute_10 = (0.0_f64, 0usize);
    let mut brute_360 = (0.0_f64, 0usize);
    for (idx, vop) in vops.iter().enumerate() {
        let single = VopModel { vops: vec![vop.clone()], ..full_model.clone() };
        let r = single.evaluate_cycle(15.0, &drives, None).unwrap();
        let s10 = r.local_10g_windows[0].sar_w_per_kg;
        let s360 = r.local_10g_windows[1].sar_w_per_kg;
        if s10 > brute_10.0 {
            brute_10 = (s10, idx);
        }
        if s360 > brute_360.0 {
            brute_360 = (s360, idx);
        }
    }
    assert_eq!(rep_all.local_10g_windows[0].worst_vop, Some(brute_10.1));
    assert_eq!(rep_all.local_10g_windows[1].worst_vop, Some(brute_360.1));
    assert!((rep_all.local_10g_windows[0].sar_w_per_kg - brute_10.0).abs() < 1e-12);
    assert!((rep_all.local_10g_windows[1].sar_w_per_kg - brute_360.0).abs() < 1e-12);
}

#[test]
fn pns_adversarial_nonzero_start_and_memory_guard() {
    // Nonzero constant gradient from t=0 to t=cycle (start == end == 20 mT/m != 0):
    // must be rejected as a jump from rest at t=0, matching `safety::gradient_extremes`.
    let mut b = common::Builder::new();
    let g = add_grad(&mut b, vec![(0.0, 0.02), (0.01, 0.02)]);
    let seq = b.block(0.01, None, [Some(g), None, None], false).finish();
    let r = iec_model().evaluate(&seq).unwrap();
    assert!(r.peak_percent.is_infinite() && r.exceeded);

    // Huge cycle with >4096 ramps must fail cleanly with Refused rather than OOMing.
    let mut b2 = common::Builder::new();
    let ramp = add_grad(&mut b2, vec![(0.0, 0.0), (2e-4, 0.01), (4e-4, 0.0)]);
    for _ in 0..2100 {
        b2 = b2.block(0.05, None, [Some(ramp), None, None], false);
    }
    let huge = b2.finish(); // 105 s cycle, 4200 ramps -> exceeds MAX_PNS_FFT
    assert!(iec_model().evaluate(&huge).is_err());
}

#[test]
fn adaptive_girf_handles_long_idle_gap_accurately_and_compactly() {
    // 2.0 s cycle with a single 2 ms trapezoid and 1.998 s idle delay.
    let mut b = common::Builder::new();
    let g = add_grad(&mut b, vec![(0.0, 0.0), (2e-4, 0.03), (1.8e-3, 0.03), (2e-3, 0.0)]);
    let seq = b.block(2.0, None, [Some(g), None, None], false).finish();
    let model = GradientModel {
        name: "adaptive test".into(),
        source: "test".into(),
        raster_s: Some(1e-5),
        steady_state: true,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [1e-5, 0.0, 0.0],
            lowpass_hz: [Some(15_000.0), None, None],
            eddy_linear: vec![LinearEddy {
                from_axis: 0,
                to_axis: 0,
                amplitude: 0.02,
                tau_s: 0.02,
            }],
            eddy_b0: vec![B0Eddy { from_axis: 0, hz_per_t_per_m: 100.0, tau_s: 0.05 }],
        },
    };
    let out = model.apply(&seq).unwrap();
    let gx = &out.gradients[out.blocks[0].gradients[0].unwrap()];
    // Uniform 10 us raster would produce 200,000 points; adaptive must be < 1,500 points!
    assert!(gx.len() < 1500, "expected compact adaptive waveform, got {} points", gx.len());
    // Conservation of total gradient area over a full periodic cycle:
    // lowpass has H(0)=1, eddy has H(0)=0, so periodic integral MUST equal nominal area!
    let nom_area = 0.03 * 1.8e-3;
    let act_area: f64 = gx.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum();
    assert!((act_area - nom_area).abs() < 1e-8, "act={act_area}, nom={nom_area}");
    // Total B0 eddy integral over a full periodic cycle must be ~0 (H_b0(0) = 0).
    let b0 = out.b0_offset(0).unwrap();
    let b0_area: f64 = b0.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum();
    assert!(b0_area.abs() < 1e-4, "periodic B0 eddy integral should vanish, got {b0_area}");
}

#[test]
fn concomitant_streaming_integrator_matches_piecewise_exact() {
    let mut b = common::Builder::new();
    // Delayed trapezoid on x + step pulse on z.
    let gx = add_grad(&mut b, vec![(0.001, 0.0), (0.002, 0.02), (0.004, 0.02), (0.005, 0.0)]);
    let gz = add_grad(&mut b, vec![(0.0, 0.0), (0.0, 0.03), (0.003, 0.03), (0.003, 0.0)]);
    let seq = b.block(0.006, None, [Some(gx), None, Some(gz)], false).finish();
    let blk = &seq.blocks[0];

    let mut integ = Concomitant::block_integrator(&seq, blk, Default::default());
    for i in 1..=60 {
        let t = i as f64 * 1e-4;
        let streamed = integ.advance_to(t);
        let direct = Concomitant::block_moments(&seq, blk, 0.0, t);
        assert!((streamed.xx - direct.xx).abs() < 1e-15);
        assert!((streamed.zz - direct.zz).abs() < 1e-15);
        assert!((streamed.xz - direct.xz).abs() < 1e-15);
    }
    // Exact analytical check at end of block (t = 0.006):
    // int gx^2 = 2 * (0.02^2 * 0.001 / 3) + 0.02^2 * 0.002 = 0.0004 * (2/3 + 2) * 1e-3
    let total = integ.advance_to(0.006);
    let exp_xx = 0.02_f64.powi(2) * (2.0 * 0.001 / 3.0 + 0.002);
    let exp_zz = 0.03_f64.powi(2) * 0.003;
    // Overlap [0.001, 0.003]: ramp [0.001, 0.002] mean 0.01 + flat [0.002, 0.003] val 0.02
    let exp_xz = 0.03 * (0.01 * 0.001 + 0.02 * 0.001);
    assert!((total.xx - exp_xx).abs() < 1e-15);
    assert!((total.zz - exp_zz).abs() < 1e-15);
    assert!((total.xz - exp_xz).abs() < 1e-15);
}

#[test]
fn tabulated_girf_epi_ramp_sampling_matches_fine_reference() {
    // Regression: a tabulated GIRF with default
    // 10 us raster used to incur > 0.015 k-step RMS error on 2 us ramp-sampled EPI readouts.
    let json = std::fs::read_to_string("data/hardware/girf_wuerzburg_7t.json").unwrap();
    let model: GradientModel = serde_json::from_str(&json).unwrap();
    let mut ref_model = model.clone();
    ref_model.raster_s = Some(1e-6);

    // Build an 8-line alternating EPI train with 2 us ramp-sampled ADCs (FOV = 221 mm, 340 pts).
    let fov_m = 0.221;
    let k_step = 1.0 / fov_m;
    let g_amp = 0.028; // T/m
    let rise = 1.2e-4; // 120 us
    let flat = 5.4e-4; // 540 us
    let lobe_dur = 2.0 * rise + flat; // 780 us
    let mut b = common::Builder::new();
    let exc = add_rf(&mut b, block(1e-4, 90.0), 0.0, RfUse::Excitation);
    let pre_x = add_grad(&mut b, vec![(0.0, 0.0), (1e-4, -g_amp), (3.5e-4, -g_amp), (4.5e-4, 0.0)]);
    let pos_x =
        add_grad(&mut b, vec![(0.0, 0.0), (rise, g_amp), (rise + flat, g_amp), (lobe_dur, 0.0)]);
    let neg_x =
        add_grad(&mut b, vec![(0.0, 0.0), (rise, -g_amp), (rise + flat, -g_amp), (lobe_dur, 0.0)]);
    let blip_y = add_grad(&mut b, vec![(0.0, 0.0), (3e-5, 0.008), (6e-5, 0.0)]);
    let adc_id = b.0.adc.len();
    b.0.adc.push(vlab::seq::Adc { samples: 340, dwell: 2e-6, delay: 5e-5, freq: 0.0, phase: 0.0 });
    b = b.block(2e-4, Some(exc), [None; 3], false);
    b = b.block(5e-4, None, [Some(pre_x), None, None], false);
    for line in 0..8 {
        let gx = if line % 2 == 0 { pos_x } else { neg_x };
        b.0.blocks.push(vlab::seq::Block {
            duration: lobe_dur,
            rf: None,
            gradients: [Some(gx), None, None],
            adc: Some(adc_id),
        });
        b = b.block(8e-5, None, [None, Some(blip_y), None], false);
    }
    b = b.block(0.02, None, [None; 3], false);
    let seq = b.finish();

    let seq_auto = model.apply(&seq).unwrap();
    let seq_ref = ref_model.apply(&seq).unwrap();

    // Compare k-space trajectory (in k-steps) at every ADC sample.
    let traj = |s: &vlab::seq::Sequence| -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        let mut kx = 0.0;
        let mut ky = 0.0;
        for blk in &s.blocks {
            let int_axis = |axis: usize, t0: f64, t1: f64| -> f64 {
                let Some(gid) = blk.gradients[axis] else { return 0.0 };
                let w = &s.gradients[gid];
                // Piecewise-linear exact integral of gradient (T/m) * GAMMA_HZ_PER_T -> 1/m
                let mut area = 0.0;
                for p in w.windows(2) {
                    let a = t0.max(p[0].0);
                    let b = t1.min(p[1].0);
                    if b > a && p[1].0 > p[0].0 {
                        let slope = (p[1].1 - p[0].1) / (p[1].0 - p[0].0);
                        let va = p[0].1 + slope * (a - p[0].0);
                        let vb = p[0].1 + slope * (b - p[0].0);
                        area += 0.5 * (va + vb) * (b - a);
                    }
                }
                area * vlab::GAMMA_HZ_PER_T
            };
            if let Some(aid) = blk.adc {
                let adc = &s.adc[aid];
                let mut prev = 0.0;
                for i in 0..adc.samples {
                    let t = adc.delay + (i as f64 + 0.5) * adc.dwell;
                    kx += int_axis(0, prev, t);
                    ky += int_axis(1, prev, t);
                    out.push([kx, ky]);
                    prev = t;
                }
                kx += int_axis(0, prev, blk.duration);
                ky += int_axis(1, prev, blk.duration);
            } else {
                kx += int_axis(0, 0.0, blk.duration);
                ky += int_axis(1, 0.0, blk.duration);
            }
        }
        out
    };
    let k_auto = traj(&seq_auto);
    let k_ref = traj(&seq_ref);
    assert_eq!(k_auto.len(), 8 * 340);
    let rms_steps = (k_auto
        .iter()
        .zip(&k_ref)
        .map(|(a, b)| ((a[0] - b[0]).hypot(a[1] - b[1]) / k_step).powi(2))
        .sum::<f64>()
        / k_auto.len() as f64)
        .sqrt();
    assert!(
        rms_steps < 0.008,
        "tabulated GIRF EPI ramp-sampling trajectory error should be < 0.008 k-steps, got {rms_steps:.5}"
    );
}

/// Highest stimulation at the knots of a waveform on one axis with equal parameters as
/// `iec_model`, by adding up every segment of `cycles` repetitions.
fn direct_iec_peak(wave: &[(f64, f64)], cycle: f64, cycles: usize) -> f64 {
    let c = 0.00036;
    let mut peak = 0.0_f64;
    for &(t, _) in wave {
        let t = t + (cycles - 1) as f64 * cycle;
        let mut sum = 0.0;
        for n in 0..cycles {
            for w in wave.windows(2) {
                let (a, b) = (w[0].0 + n as f64 * cycle, w[1].0 + n as f64 * cycle);
                if a < t {
                    let slew = (w[1].1 - w[0].1) / (b - a);
                    sum += slew * (c / (c + t - b.min(t)) - c / (c + t - a));
                }
            }
        }
        peak = peak.max(sum.abs());
    }
    100.0 * 0.33 / 20.0 * peak
}

#[test]
fn pns_counts_the_first_cycle_from_rest() {
    let (amp, rise) = (0.030, 0.0002);
    for (flat, cycle) in [(1e-4, 0.6e-3), (1e-4, 1e-3), (1e-3, 5e-3)] {
        let seq = single_trapezoid(0, amp, rise, flat, cycle);
        let wave = [(0.0, 0.0), (rise, amp), (rise + flat, amp), (2.0 * rise + flat, 0.0)];
        let rest = direct_iec_peak(&wave, cycle, 1);
        // The first ramp alone, in closed form.
        assert!(rest >= 100.0 * 0.33 * amp / (20.0 * (0.00036 + rise)) - 1e-9);
        let expected = rest.max(direct_iec_peak(&wave, cycle, 200));
        let r = iec_model().evaluate(&seq).unwrap();
        assert!((r.peak_percent - expected).abs() < 2e-2, "{} vs {expected}", r.peak_percent);
        assert!((r.peak_per_axis_percent[0] - r.peak_percent).abs() < 1e-9);
    }

    // The rasterised path: a bipolar train, strongest in its very first ramps.
    let quarter = 0.00025;
    let mut wave = vec![(0.0, 0.0)];
    for i in 0..4200 {
        wave.push(((2 * i + 1) as f64 * quarter, if i % 2 == 0 { 0.02 } else { -0.02 }));
    }
    wave.push((8400.0 * quarter, 0.0));
    let cycle = 8400.0 * quarter;
    let rest = direct_iec_peak(&wave[..40], cycle, 1);
    let mut b = common::Builder::new();
    let g = add_grad(&mut b, wave);
    let r = iec_model().evaluate(&b.block(cycle, None, [Some(g), None, None], false).finish());
    let r = r.unwrap();
    assert!(r.peak_percent > rest * (1.0 - 1e-3), "{} vs {rest}", r.peak_percent);

    // SAFE with only the signed filter: the ramp from rest in closed form.
    let tau = [0.0015, 0.002, 0.010];
    let axis = SafeAxis { tau_s: tau, a: [1.0, 0.0, 0.0], g_scale: 100.0 };
    let model = PnsModel { kind: PnsKind::Safe { axes: [axis; 3] }, ..iec_model() };
    let r = model.evaluate(&single_trapezoid(1, amp, rise, 1e-4, 0.6e-3)).unwrap();
    let first = 100.0 * (amp / rise) * (1.0 - (-rise / tau[0]).exp()) / 100.0;
    assert!(r.peak_percent > first * (1.0 - 1e-9), "{} vs {first}", r.peak_percent);
}

#[test]
fn pns_without_a_threshold_on_a_used_axis_is_never_cleared() {
    let coil = Coil { sar_factor: Some(2.5), transmit_channels: Some(1), ..Coil::default() };
    let kind = PnsKind::IecHyperbolic {
        rheobase_t_per_s: 20.0,
        chronaxie_s: 0.00036,
        axis_scale_m: [0.0, 0.0, 0.12],
    };
    let insert = PnsModel { kind, ..iec_model() };
    let screen = |seq: &Sequence, coil: &Coil, model: &PnsModel| {
        safety::check_hardware(seq, coil, false, Some(model), None, None).unwrap()
    };
    let x = single_trapezoid(0, 0.030, 0.0002, 1e-3, 0.1);
    let r = screen(&x, &coil, &insert);
    assert_eq!(r.verdict, Verdict::NotAssessed);
    assert!(r.reasons.iter().any(|r| r.contains("no threshold for nerve stimulation")));
    assert_eq!(r.margins.iter().find(|m| m.limit == "pns").unwrap().ratio, None);
    // Another axis that exceeds its limit still rejects.
    let mut both = x.clone();
    both.gradients.push(vec![(0.0, 0.0), (0.0003, 0.3), (0.001, 0.3), (0.0013, 0.0)]);
    both.blocks[0].gradients[2] = Some(both.gradients.len() - 1);
    assert_eq!(screen(&both, &coil, &insert).verdict, Verdict::Rejected);
    // An axis at rest needs no threshold.
    let z = single_trapezoid(2, 0.030, 0.0002, 1e-3, 0.1);
    assert_eq!(screen(&z, &coil, &insert).verdict, Verdict::NotRejected);

    // A human system gets no more than 80 %, whatever the file says; a preclinical one does.
    let loose = PnsModel { limit_percent: 1000.0, population_cv: None, ..iec_model() };
    let r = screen(&x, &coil, &loose);
    assert_eq!(r.verdict, Verdict::Rejected);
    assert!(r.reasons.iter().any(|r| r.contains("human limit")));
    assert_eq!(r.pns.unwrap().limit_percent, 80.0);
    let weak = single_trapezoid(0, 0.010, 0.0002, 1e-3, 0.1);
    assert_eq!(screen(&weak, &coil, &loose).verdict, Verdict::NotAssessed);
    let animal = Coil { preclinical: true, ..coil };
    assert_eq!(screen(&x, &animal, &loose).verdict, Verdict::NotRejected);
}

#[test]
fn ptx_peak_b1_is_bounded_by_all_channels() {
    let model = |most: &str| -> VopModel {
        serde_json::from_str(&format!(
            r#"{{"channels": 2, "safety_factor": 1.4, "volts_per_hz": 0.1 {most},
                "q_head": [[[1e-6, 0], [0, 0]], [[0, 0], [1e-6, 0]]],
                "vops": [[[[1e-6, 0], [0, 0]], [[0, 0], [1e-6, 0]]]]}}"#
        ))
        .unwrap()
    };
    let coil = Coil { transmit_channels: Some(2), ..Coil::default() };
    let screen = |coil: &Coil, model: &VopModel, hz: [[f64; 2]; 2]| {
        let mut b = common::Builder::new();
        let rf = Rf { dt: 1e-4, b1: vec![(hz[0][0] / GAMMA_HZ_PER_T, 0.0)] };
        let rf = add_rf(&mut b, rf, 0.0, RfUse::Excitation);
        let mut seq = b.block(1.0, Some(rf), [None; 3], false).finish();
        seq.parallel_transmit = true;
        let (dt_s, hz) = (1e-4, hz.to_vec());
        let drive = BlockDrive { block_start_s: 0.0, delay_s: 0.0, dt_s, channels: 2, hz };
        safety::check_hardware(&seq, coil, false, None, Some((model, &[drive], None)), None)
            .unwrap()
    };
    let peak = |r: &safety::Report| r.margins.iter().find(|m| m.limit == "b1_peak").unwrap().ratio;
    // Channel 0 is silent, channel 1 gives 50 V.
    let second = [[0.0, 0.0], [0.0, 500.0]];
    let r = screen(&coil, &model(""), second);
    assert_eq!(r.verdict, Verdict::NotAssessed);
    assert!(r.b1_peak_ut.is_nan() && peak(&r).is_none());
    // 50 V at 0.3 and at 0.5 uT/V.
    let r = screen(&coil, &model(r#", "max_ut_per_volt": [0.3, 0.3]"#), second);
    assert_eq!(r.verdict, Verdict::NotRejected);
    assert!((r.b1_peak_ut - 15.0).abs() < 1e-9 && (peak(&r).unwrap() - 0.75).abs() < 1e-9);
    let strong = model(r#", "max_ut_per_volt": [0.3, 0.5]"#);
    assert_eq!(screen(&coil, &strong, second).verdict, Verdict::Rejected);
    // Magnitudes add up, whatever the phases: 40 * 0.3 + 20 * 0.5.
    let r = screen(&coil, &strong, [[400.0, 0.0], [-120.0, 160.0]]);
    assert!((r.b1_peak_ut - 22.0).abs() < 1e-9 && r.verdict == Verdict::Rejected);
    // The limit is that of the coil.
    let low = Coil { b1_peak_max_ut: Some(10.0), ..coil.clone() };
    let some = model(r#", "max_ut_per_volt": [0.3, 0.3]"#);
    assert_eq!(screen(&low, &some, second).verdict, Verdict::Rejected);
    // A rejection stays, also without a bound.
    let high = [[2000.0, 0.0], [0.0, 0.0]];
    assert_eq!(screen(&coil, &model(""), high).verdict, Verdict::Rejected);
    for wrong in ["[0.3]", "[0.3, 0]", "[0.3, -1]"] {
        assert!(model(&format!(r#", "max_ut_per_volt": {wrong}"#)).validate().is_err());
    }
}

#[test]
fn matrix_checks_do_not_depend_on_the_unit() {
    let model = |s: f64, q: Vec<Vec<[f64; 2]>>| VopModel {
        name: String::new(),
        source: String::new(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: None,
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: vec![vec![[s, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [s, 0.0]]],
        vops: vec![q],
        ..VopModel::default()
    };
    for s in [1e-12, 1e-9, 1e-6, 1.0, 1e6] {
        let good = vec![vec![[s, 0.0], [0.0, s]], vec![[0.0, -s], [s, 0.0]]];
        assert!(model(s, good).validate().is_ok(), "{s}");
        let indefinite = vec![vec![[s, 0.0], [2.0 * s, 0.0]], vec![[2.0 * s, 0.0], [s, 0.0]]];
        assert!(model(s, indefinite).validate().is_err(), "{s}");
        let skew = vec![vec![[s, 0.0], [0.1 * s, 0.0]], vec![[0.0, 0.0], [s, 0.0]]];
        assert!(model(s, skew).validate().is_err(), "{s}");
    }
}

#[test]
fn a_field_model_with_other_channels_than_the_coil_is_not_assessed() {
    let coil = Coil { sar_factor: Some(2.5), transmit_channels: Some(1), ..Coil::default() };
    let text = std::fs::read_to_string("tests/seq/cycle_alias.seq").unwrap();
    let q = "[[[1e-9, 0], [0, 0]], [[0, 0], [1e-9, 0]]]";
    let model: safety::local::FieldModel = serde_json::from_str(&format!(
        r#"{{"name": "", "source": "", "evidence": "field_model", "volts_per_hz": 0.01,
            "local": [{q}], "head": {q}, "default_weights": [[1, 0], [1, 0]],
            "max_ut_per_volt": [0.01, 0.01]}}"#
    ))
    .unwrap();
    let (seq, drive) = model.drive(&text, 7.0).unwrap();
    let scanner = safety::Scanner {
        gradients: None,
        fields: Some((&model, &drive)),
        ..safety::Scanner::default()
    };
    let screen = |n| {
        let coil = Coil { transmit_channels: Some(n), ..coil.clone() };
        safety::check_with(&seq, &coil, &scanner).unwrap()
    };
    assert_eq!(screen(2).verdict, Verdict::NotRejected);
    let r = screen(1);
    assert!(r.reasons.iter().any(|r| r.contains("number of transmit channels")), "{:?}", r.reasons);
    assert_ne!(r.verdict, Verdict::NotRejected);
}

#[test]
fn concomitant_report_is_the_worst_of_the_whole_sphere() {
    let lobe = |a: f64| vec![(0.0, 0.0), (2e-4, a), (1.2e-3, a), (1.4e-3, 0.0)];
    let radius = 0.08;
    for alpha in [0.5, 0.35] {
        let conc = Concomitant::new(7.0, alpha).unwrap();
        for g in [[0.02, 0.02, 0.02], [0.01, -0.03, 0.02], [0.03, 0.03, 0.0], [0.0, 0.0, 0.03]] {
            let mut b = common::Builder::new();
            let ids = g.map(|a| Some(add_grad(&mut b, lobe(a))));
            let seq = b.block(2e-3, None, ids, false).finish();
            let area = |a: f64, c: f64| a * c * (1e-3 + 2.0 * 2e-4 / 3.0);
            let (mut freq, mut slope) = (0.0_f64, 0.0_f64);
            let n = 400;
            for i in 0..=n {
                let (sin, z) = (PI * i as f64 / n as f64).sin_cos();
                for j in 0..n {
                    let (s, c) = (TAU * j as f64 / n as f64).sin_cos();
                    let r = [radius * sin * c, radius * sin * s, radius * z];
                    freq = freq.max(conc.freq_hz(g, r));
                    let d = conc.gradient_t_per_m(g, r);
                    slope = slope.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                }
            }
            let r = conc.analyze(&seq, radius, 2e-3);
            let time = area(1.0, 1.0);
            let near =
                |found: f64, grid: f64| found >= grid * (1.0 - 1e-12) && found < grid * 1.0002;
            assert!(near(r.peak_freq_hz, freq), "{} vs {freq} for {g:?}", r.peak_freq_hz);
            assert!(near(r.max_phase_rad, TAU * freq * time), "{} for {g:?}", r.max_phase_rad);
            let spread = TAU * GAMMA_HZ_PER_T * slope * 2e-3 * time;
            assert!(near(r.max_voxel_dephasing_rad, spread), "{g:?}");
        }
    }
}

#[test]
fn concomitant_ramps_keep_their_exact_integral() {
    let conc = Concomitant::new(3.0, 0.4).unwrap();
    let mut b = common::Builder::new();
    let gx = add_grad(
        &mut b,
        vec![(0.0, 0.0), (2e-4, 0.03), (5e-4, 0.03), (6.3e-4, -0.02), (8e-4, 0.0)],
    );
    let gz = add_grad(&mut b, vec![(1e-4, 0.0), (4e-4, 0.04), (9e-4, 0.0)]);
    let seq = b.block(1e-3, None, [Some(gx), None, Some(gz)], false).finish();
    let r = [0.05, -0.03, 0.07];
    let moments = Concomitant::block_moments(&seq, &seq.blocks[0], 0.0, 1e-3);
    let exact = conc.phase_cycles(&moments, r);
    let area = |w: &Waveform| {
        w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum::<f64>()
    };
    let centre = conc.apply_at_voxel(&seq, r, false).unwrap();
    let got = area(centre.b0_offset(0).unwrap());
    assert!((got / exact - 1.0).abs() < 1e-9, "{got} vs {exact}");
    // With the gradient of the field: the total at the place itself, and next to it.
    let local = conc.apply_at_voxel(&seq, r, true).unwrap();
    let step = [1e-3, 2e-3, -1e-3];
    let total = |s: &Sequence, r: [f64; 3]| {
        let grads = s.blocks[0].gradients;
        let linear = (0..3).map(|a| r[a] * grads[a].map_or(0.0, |g| area(&s.gradients[g])));
        GAMMA_HZ_PER_T * linear.sum::<f64>() + s.b0_offset(0).map_or(0.0, area)
    };
    let got = total(&local, r) - total(&seq, r);
    assert!((got / exact - 1.0).abs() < 1e-9, "{got} vs {exact}");
    let next = [0, 1, 2].map(|a| r[a] + step[a]);
    let back = [0, 1, 2].map(|a| r[a] - step[a]);
    let slope = 0.5 * (conc.phase_cycles(&moments, next) - conc.phase_cycles(&moments, back));
    let got = total(&local, next) - total(&seq, next) - got;
    assert!((got / slope - 1.0).abs() < 1e-6, "{got} vs {slope}");
}

#[test]
fn coil_input_refuses_unknown_names_and_huge_output() {
    use vlab::hardware::coil::{BiotSavartOptions, CoilElement, LoopArraySpec, evaluate_array};
    let bad = r#"{"wire_radius_m": 1e-3, "wavelength_m": 0.12}"#;
    assert!(serde_json::from_str::<BiotSavartOptions>(bad).is_err());
    let good = r#"{"wire_radius_m": 1e-3, "rf_wavelength_m": 0.12}"#;
    assert_eq!(
        serde_json::from_str::<BiotSavartOptions>(good).unwrap().rf_wavelength_m,
        Some(0.12)
    );
    let bad = r#"{"kind": "birdcage", "radius_m": 0.1, "length_m": 0.1, "rung": 8}"#;
    assert!(serde_json::from_str::<CoilElement>(bad).is_err());
    let bad = r#"{"channels": 4, "ring_radius_m": 0.1, "loop_radius_m": 0.05, "segments": 8}"#;
    assert!(serde_json::from_str::<LoopArraySpec>(bad).is_err());
    let bad = r#"{"kind": "filaments", "segments": [{"a": [0,0,0], "b": [0,0,1], "i": [2,0]}]}"#;
    assert!(serde_json::from_str::<CoilElement>(bad).is_err());

    let one = r#"{"kind": "circular-loop", "center": [0,0,0], "normal": [0,0,1], "radius_m": 0.05,
        "segments": 8}"#;
    let elements = vec![serde_json::from_str::<CoilElement>(one).unwrap(); 128];
    let points = vec![[0.0; 3]; 200_000];
    assert!(evaluate_array(&elements, &points, BiotSavartOptions::default()).is_err());
}

#[test]
fn concomitant_step_trap_peak_freq_and_zero_vop_safety_guards() {
    // 1. Step-edged [TRAP] gradient (no interior knots) must still report non-zero peak_freq_hz.
    let conc = Concomitant::new(3.0, 0.5).unwrap();
    let mut b = common::Builder::new();
    let g_step = add_grad(&mut b, vec![(0.0, 0.03), (1e-3, 0.03)]);
    let seq = b.block(1e-3, None, [Some(g_step), None, None], false).finish();
    let rep = conc.analyze(&seq, 0.08, 2e-3);
    let expected_freq = conc.freq_hz([0.03, 0.0, 0.0], [0.0, 0.0, 0.08]);
    assert!(
        (rep.peak_freq_hz - expected_freq).abs() / expected_freq < 1e-6,
        "step-edged TRAP peak_freq_hz = {} vs expected {}",
        rep.peak_freq_hz,
        expected_freq
    );

    // 2. FieldModel::validate rejects all-zero local SAR or head SAR matrices.
    let q_zero = "[[[0, 0], [0, 0]], [[0, 0], [0, 0]]]";
    let q_ok = "[[[1e-9, 0], [0, 0]], [[0, 0], [1e-9, 0]]]";
    let bad_local: safety::local::FieldModel = serde_json::from_str(&format!(
        r#"{{"name": "", "source": "", "evidence": "field_model", "volts_per_hz": 0.01,
            "local": [{q_zero}], "head": {q_ok}, "default_weights": [[1, 0], [1, 0]]}}"#
    ))
    .unwrap();
    assert!(bad_local.validate().is_err());
    let bad_head: safety::local::FieldModel = serde_json::from_str(&format!(
        r#"{{"name": "", "source": "", "evidence": "field_model", "volts_per_hz": 0.01,
            "local": [{q_ok}], "head": {q_zero}, "default_weights": [[1, 0], [1, 0]]}}"#
    ))
    .unwrap();
    assert!(bad_head.validate().is_err());
}

#[test]
fn complex_wavenumber_coil_maps_cardiac_pns_pennes_bioheat_grad_amp_and_girf_preemphasis() {
    use vlab::hardware::{
        coil::{
            BiotSavartOptions, LoopArraySpec, build_loop_array, coil_maps_from_loop_array,
            evaluate_array, tissue_wavenumber,
        },
        girf::{GradAmpSpec, check_gradient_amplifier},
        pns::{estimate_pennes_temp_rise_c, evaluate_cardiac_stimulation},
    };

    // 1. Complex Helmholtz wavenumber at 7T brain (298 MHz, eps_r=52, sigma=0.55 S/m):
    let (lam, alpha) = tissue_wavenumber(298e6, 52.0, 0.55).unwrap();
    assert!((0.10..0.16).contains(&lam), "7T brain wavelength={lam:.4} m");
    assert!((8.0..20.0).contains(&alpha), "7T brain attenuation={alpha:.2} 1/m");
    let spec = LoopArraySpec {
        channels: 4,
        ring_radius_m: 0.14,
        loop_radius_m: 0.05,
        z_center_m: 0.0,
        segments_per_loop: 24,
    };
    let elems = build_loop_array(spec).unwrap();
    let f_lossless = evaluate_array(
        &elems,
        &[[0.0, 0.0, 0.0]],
        BiotSavartOptions {
            wire_radius_m: 1e-3,
            rf_wavelength_m: Some(lam),
            attenuation_per_m: 0.0,
        },
    )
    .unwrap();
    let f_lossy = evaluate_array(
        &elems,
        &[[0.0, 0.0, 0.0]],
        BiotSavartOptions {
            wire_radius_m: 1e-3,
            rf_wavelength_m: Some(lam),
            attenuation_per_m: alpha,
        },
    )
    .unwrap();
    let mag_ll = f_lossless[0][0].b1_plus_t[0].hypot(f_lossless[0][0].b1_plus_t[1]);
    let mag_ly = f_lossy[0][0].b1_plus_t[0].hypot(f_lossy[0][0].b1_plus_t[1]);
    assert!(
        mag_ly < mag_ll * 0.6,
        "conductive attenuation should reduce deep B1+: {mag_ly} vs {mag_ll}"
    );
    let (tx, rx) = coil_maps_from_loop_array(
        &spec,
        [4, 4, 2],
        [0.16, 0.16, 0.08],
        BiotSavartOptions::default(),
    )
    .unwrap();
    assert_eq!(tx.len(), 4);
    assert_eq!(rx[0].len(), 32);

    // 2. Per-axis IEC chronaxie, IEC cardiac stimulation, and Pennes bioheat temperature rise:
    let seq = single_trapezoid(0, 0.04, 0.0002, 0.001, 0.02);
    let per_axis_pns = PnsModel {
        name: "per-axis".into(),
        source: "test".into(),
        limit_percent: 80.0,
        population_cv: None,
        kind: PnsKind::IecPerAxis {
            rheobase_t_per_s: 20.0,
            chronaxie_per_axis_s: [0.00036, 0.00040, 0.00050],
            axis_scale_m: [0.33, 0.33, 0.33],
        },
    };
    let r_pa = per_axis_pns.evaluate(&seq).unwrap();
    let r_iec = iec_model().evaluate(&seq).unwrap();
    assert!((r_pa.peak_percent - r_iec.peak_percent).abs() < 1e-6);
    let r_cardiac = evaluate_cardiac_stimulation(&seq, [0.33, 0.33, 0.33]).unwrap();
    assert!(
        r_cardiac.peak_percent < r_iec.peak_percent,
        "3 ms cardiac chronaxie filters short ramps"
    );

    // Pennes bioheat: constant 10 W/kg converges to SAR / (c_p * w_b).
    let sar = vec![10.0; 2000];
    let temps = estimate_pennes_temp_rise_c(&sar, 1.0, 0.008, 3650.0).unwrap();
    let want_ss = 10.0 / (3650.0 * 0.008);
    assert!(
        (temps.last().unwrap() - want_ss).abs() < 1e-4,
        "Pennes steady state: {} vs {want_ss}",
        temps.last().unwrap()
    );

    // 3. Gradient amplifier voltage envelope check (|L dI/dt + R I| <= V_max):
    // 40 mT/m over 0.2 ms = 200 T/m/s -> I = 400 A, dI/dt = 2e6 A/s -> V = 0.5e-3 * 2e6 + 0.15 * 400 = 1060 V
    let amp_ok = GradAmpSpec {
        inductance_h: [0.5e-3; 3],
        resistance_ohm: [0.15; 3],
        sensitivity_t_m_per_a: [1e-4; 3],
        v_max_v: [1200.0; 3],
        i_max_a: [500.0; 3],
    };
    let rep_ok = check_gradient_amplifier(&seq, &amp_ok).unwrap();
    assert!(!rep_ok.exceeded && (rep_ok.peak_voltage_v[0] - 1060.0).abs() < 1e-3);
    let amp_tight = GradAmpSpec { v_max_v: [900.0; 3], ..amp_ok };
    let rep_bad = check_gradient_amplifier(&seq, &amp_tight).unwrap();
    assert!(rep_bad.exceeded);

    // 4. GIRF pre-emphasis: applying model to preemphasized sequence reduces distortion vs raw!
    let girf = GradientModel {
        name: "lp-delay".into(),
        source: "test".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [0.95, 1.0, 1.0],
            delay_s: [2e-5, 0.0, 0.0],
            lowpass_hz: [Some(8000.0), None, None],
            eddy_linear: Vec::new(),
            eddy_b0: Vec::new(),
        },
    };
    let raw_out = girf.apply(&seq).unwrap();
    let pre_seq = girf.preemphasize(&seq, 1e-3).unwrap();
    let comp_out = girf.apply(&pre_seq).unwrap();
    let peak_of = |s: &Sequence| {
        s.gradients[s.blocks[0].gradients[0].unwrap()]
            .iter()
            .map(|&(_, g)| g)
            .fold(0.0_f64, f64::max)
    };
    // Raw output is attenuated by scale=0.95 (~0.038); pre-emphasized output restores ~0.040!
    assert!(
        (peak_of(&comp_out) - 0.04).abs() < (peak_of(&raw_out) - 0.04).abs(),
        "pre-emphasis peak={:.5} vs raw={:.5} (target 0.040)",
        peak_of(&comp_out),
        peak_of(&raw_out)
    );
}

#[test]
fn fdtd_3d_em_b1_sar_vop_compression_and_pennes_3d_bioheat() {
    use vlab::hardware::{
        em_fdtd::{CurrentSource, EmGrid, FdtdConfig, compress_em_to_vops, simulate_em_fdtd},
        thermal::{
            IEC_TEMP_FIRST_LEVEL_C, IEC_TEMP_NORMAL_C, MultiScanSegment, ThermalGrid,
            simulate_multi_scan_thermal,
        },
    };

    // --- 1. 3D Heterogeneous FDTD EM solver (2-channel 7T head sphere) ---
    let dims = [15, 15, 15];
    let dx = 0.015; // 15 mm -> 22.5 cm cube
    let grid = EmGrid::dielectric_sphere(dims, dx, 0.055, 52.0, 0.55, 1045.0);
    let tissue_voxels = grid.rho_kg_m3.iter().filter(|&&r| r > 0.0).count();
    assert!(tissue_voxels > 100);

    let cfg = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 0,
        courant: 0.90,
        pml_cells: 3,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let src_ch0 =
        vec![CurrentSource { cell: [3, 7, 7], axis: 2, amplitude_a_m2: 1.0e4, phase_rad: 0.0 }];
    let src_ch1 = vec![CurrentSource {
        cell: [7, 3, 7],
        axis: 2,
        amplitude_a_m2: 1.0e4,
        phase_rad: PI / 2.0,
    }];
    let r0 = simulate_em_fdtd(&grid, &src_ch0, cfg).unwrap();
    let r1 = simulate_em_fdtd(&grid, &src_ch1, cfg).unwrap();

    let center = (7 * dims[1] + 7) * dims[0] + 7;
    let b1p_center = r0.b1_plus_t[center][0].hypot(r0.b1_plus_t[center][1]);
    let b1m_center = r0.b1_minus_t[center][0].hypot(r0.b1_minus_t[center][1]);
    assert!(b1p_center > 1e-12 && b1p_center.is_finite(), "b1+={b1p_center}");
    assert!(b1m_center > 1e-12 && b1m_center.is_finite(), "b1-={b1m_center}");
    let max_point_sar = r0.point_sar_w_kg.iter().copied().fold(0.0_f64, f64::max);
    assert!(max_point_sar > 0.0);
    assert!(r0.peak_sar_10g_w_kg > 0.0 && r0.peak_sar_10g_w_kg <= max_point_sar + 1e-12);
    assert!(r0.whole_body_sar_w_kg > 0.0 && r0.whole_body_sar_w_kg <= r0.peak_sar_10g_w_kg + 1e-12);
    // Air corner must have zero SAR.
    assert_eq!(r0.point_sar_w_kg[0], 0.0);
    assert_eq!(r0.sar_10g_w_kg[0], 0.0);

    // Exact Maxwell linearity: 2x source current -> 2x B1+ and 4x SAR everywhere.
    let src_2x =
        vec![CurrentSource { amplitude_a_m2: 2.0 * src_ch0[0].amplitude_a_m2, ..src_ch0[0] }];
    let r_2x = simulate_em_fdtd(&grid, &src_2x, cfg).unwrap();
    let b1p_2x = r_2x.b1_plus_t[center][0].hypot(r_2x.b1_plus_t[center][1]);
    assert!(
        (b1p_2x / b1p_center - 2.0).abs() < 1e-10,
        "Maxwell linearity failed for B1+: ratio={}",
        b1p_2x / b1p_center
    );
    assert!(
        (r_2x.whole_body_sar_w_kg / r0.whole_body_sar_w_kg - 4.0).abs() < 1e-10,
        "Quadratic SAR scaling failed: ratio={}",
        r_2x.whole_body_sar_w_kg / r0.whole_body_sar_w_kg
    );

    // Lossless tissue (sigma = 0) yields zero SAR and higher deep B1+ than conductive brain tissue.
    let mut lossless = grid.clone();
    lossless.sigma_s_m.fill(0.0);
    let r_lossless = simulate_em_fdtd(&lossless, &src_ch0, cfg).unwrap();
    assert_eq!(r_lossless.whole_body_sar_w_kg, 0.0);
    let b1p_lossless = r_lossless.b1_plus_t[center][0].hypot(r_lossless.b1_plus_t[center][1]);
    assert!(
        b1p_center < b1p_lossless,
        "conductive tissue should attenuate deep B1+: lossy={b1p_center}, lossless={b1p_lossless}"
    );

    // Eichfelder-Gebhardt VOP compression from 2-channel FDTD fields:
    let vop_model = compress_em_to_vops(&grid, &[r0.clone(), r1.clone()], 7.0, 0.05, 1.0).unwrap();
    vop_model.validate().unwrap();
    assert!(
        vop_model.vops.len() < tissue_voxels,
        "VOP compression should reduce {} voxels to fewer VOPs, got {}",
        tissue_voxels,
        vop_model.vops.len()
    );

    // Verify conservative VOP upper bound w^H V_k w >= max_r w^H Q(r) w over 30 complex shims!
    let quad = |q: &[Vec<[f64; 2]>], w: &[[f64; 2]; 2]| -> f64 {
        let mut s = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                // Re(conj(w_a) * q_ab * w_b)
                let qw_re = q[a][b][0] * w[b][0] - q[a][b][1] * w[b][1];
                let qw_im = q[a][b][0] * w[b][1] + q[a][b][1] * w[b][0];
                s += w[a][0] * qw_re + w[a][1] * qw_im;
            }
        }
        s
    };
    for k in 0..30 {
        let ph = TAU * k as f64 / 30.0;
        let a0 = 0.3 + 0.7 * ((k * 7) % 11) as f64 / 10.0;
        let a1 = 0.3 + 0.7 * ((k * 5) % 13) as f64 / 12.0;
        let w = [[a0, 0.0], [a1 * ph.cos(), a1 * ph.sin()]];

        // Exact worst-case tissue point SAR for shim w:
        let mut exact_max = 0.0_f64;
        for i in 0..grid.voxel_count() {
            let rho = grid.rho_kg_m3[i];
            let sig = grid.sigma_s_m[i];
            if rho <= 0.0 || sig <= 0.0 {
                continue;
            }
            let mut e2 = 0.0;
            for axis in 0..3 {
                let e0 = r0.e_field[i][axis];
                let e1 = r1.e_field[i][axis];
                let er = w[0][0] * e0[0] - w[0][1] * e0[1] + w[1][0] * e1[0] - w[1][1] * e1[1];
                let ei = w[0][0] * e0[1] + w[0][1] * e0[0] + w[1][0] * e1[1] + w[1][1] * e1[0];
                e2 += er * er + ei * ei;
            }
            exact_max = exact_max.max(0.5 * sig * e2 / rho);
        }
        let vop_max = vop_model.vops.iter().map(|v| quad(v, &w)).fold(0.0_f64, f64::max);
        assert!(
            vop_max + 1e-12 >= exact_max,
            "VOP violated conservative bound on shim {k}: vop={vop_max} < exact={exact_max}"
        );
    }

    // Adversarial FDTD input rejection:
    assert!(simulate_em_fdtd(&grid, &[], cfg).is_err());
    assert!(simulate_em_fdtd(&grid, &src_ch0, FdtdConfig { courant: 1.5, ..cfg }).is_err());
    let mut bad_grid = grid.clone();
    bad_grid.eps_r[0] = 0.5;
    assert!(simulate_em_fdtd(&bad_grid, &src_ch0, cfg).is_err());

    // --- 2. 3D Pennes Bio-Heat Thermal Solver ---
    // 2a. Exact analytical verification in adiabatic uniform perfused block (h_conv = 0):
    //     T(t) = T_blood + (rho * SAR / W_b_c_b) * (1 - exp(-t / tau)), tau = rho * c_p / W_b_c_b.
    let n_blk = 5 * 5 * 5;
    let rho = 1045.0;
    let cp = 3630.0;
    let perf = 20_000.0; // W/(m^3 K)
    let sar_u = 10.0; // W/kg
    let dur = 300.0; // s
    let uniform_grid = ThermalGrid {
        dims: [5, 5, 5],
        dx_m: 0.01,
        rho_kg_m3: vec![rho; n_blk],
        specific_heat_j_kg_k: vec![cp; n_blk],
        conductivity_w_m_k: vec![0.51; n_blk],
        perfusion_w_m3_k: vec![perf; n_blk],
        metabolic_w_m3: vec![0.0; n_blk],
        t_blood_c: 37.0,
        t_air_c: 22.0,
        h_conv_w_m2_k: 0.0,
    };
    let th_uni = simulate_multi_scan_thermal(
        &uniform_grid,
        &[MultiScanSegment {
            name: "uniform".into(),
            duration_s: dur,
            sar_map_w_kg: vec![],
            scalar_sar_w_kg: sar_u,
            pause_after_s: 0.0,
        }],
        None,
        Some(0.5),
    )
    .unwrap();
    let tau = rho * cp / perf;
    let expected_t = 37.0 + (rho * sar_u / perf) * (1.0 - (-dur / tau).exp());
    assert!(
        (th_uni.peak_temp_c - expected_t).abs() < 1e-3,
        "3D Pennes analytical mismatch: got {:.6}, expected {:.6}",
        th_uni.peak_temp_c,
        expected_t
    );
    assert!(th_uni.within_iec_normal);

    // 2b. Heterogeneous brain sphere with air cooling + consecutive multi-scan heating/cool-down:
    let sphere = ThermalGrid::brain_sphere([9, 9, 9], 0.015, 0.055);
    let low_proto = simulate_multi_scan_thermal(
        &sphere,
        &[
            MultiScanSegment {
                name: "MP2RAGE".into(),
                duration_s: 120.0,
                sar_map_w_kg: vec![],
                scalar_sar_w_kg: 12.0,
                pause_after_s: 180.0,
            },
            MultiScanSegment {
                name: "TSE".into(),
                duration_s: 120.0,
                sar_map_w_kg: vec![],
                scalar_sar_w_kg: 25.0,
                pause_after_s: 0.0,
            },
        ],
        None,
        Some(1.0),
    )
    .unwrap();
    assert_eq!(low_proto.segment_peaks.len(), 2);
    assert!(low_proto.segment_peaks[1].2 > low_proto.segment_peaks[0].2);
    assert!(low_proto.peak_temp_c < IEC_TEMP_NORMAL_C);
    assert!(low_proto.within_iec_normal && low_proto.within_iec_first_level);
    assert!(low_proto.peak_cem43_min > 0.0);

    // High localized SAR pushes peak temperature above 40 °C (violating both IEC thresholds):
    let high_proto = simulate_multi_scan_thermal(
        &sphere,
        &[MultiScanSegment {
            name: "high_sar".into(),
            duration_s: 600.0,
            sar_map_w_kg: vec![],
            scalar_sar_w_kg: 80.0,
            pause_after_s: 0.0,
        }],
        None,
        Some(1.0),
    )
    .unwrap();
    assert!(high_proto.peak_temp_c > IEC_TEMP_FIRST_LEVEL_C);
    assert!(!high_proto.within_iec_normal && !high_proto.within_iec_first_level);
    assert!(high_proto.peak_cem43_min > low_proto.peak_cem43_min * 100.0);

    // Adversarial thermal checks:
    assert!(simulate_multi_scan_thermal(&sphere, &[], None, None).is_err());
    assert!(
        simulate_multi_scan_thermal(
            &sphere,
            &[MultiScanSegment {
                name: "neg".into(),
                duration_s: 10.0,
                sar_map_w_kg: vec![],
                scalar_sar_w_kg: -1.0,
                pause_after_s: 0.0,
            }],
            None,
            None,
        )
        .is_err()
    );
}

/// A dielectric sphere under two current sources, with the field of each.
fn sphere_with_two_sources() -> (
    vlab::hardware::em_fdtd::EmGrid,
    vlab::hardware::em_fdtd::FdtdConfig,
    [vlab::hardware::em_fdtd::CurrentSource; 2],
) {
    use vlab::hardware::em_fdtd::{CurrentSource, EmGrid, FdtdConfig};
    let grid = EmGrid::dielectric_sphere([18, 18, 18], 0.010, 0.065, 52.0, 0.55, 1045.0);
    let cfg = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 90,
        courant: 0.90,
        pml_cells: 4,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let source = |cell, phase_rad| CurrentSource { cell, axis: 2, amplitude_a_m2: 1e4, phase_rad };
    (grid, cfg, [source([4, 9, 9], 0.0), source([9, 4, 9], PI / 2.0)])
}

/// VOPs of the Q matrix over 10 g, with the air-fraction check of IEEE 62704-1.
#[test]
fn vops_over_10_g_bound_the_sar_more_tightly_than_point_vops() {
    use vlab::hardware::em_fdtd::{
        Sar10gConfig, average_sar_mass, compress_em_10g_to_vops_with_stats, compress_em_to_vops,
        simulate_em_fdtd,
    };
    let (grid, cfg, [s0, s1]) = sphere_with_two_sources();
    let r0 = simulate_em_fdtd(&grid, &[s0], cfg).unwrap();
    let r1 = simulate_em_fdtd(&grid, &[s1], cfg).unwrap();

    // Single-channel Q_10g worst trace must match peak average_sar_mass to machine precision!
    let sar10_ref = average_sar_mass(&grid, &r0.point_sar_w_kg, 0.010);
    let peak_sar10_ref = sar10_ref.iter().copied().fold(0.0_f64, f64::max);
    let (vop_1ch, stats_1ch) = compress_em_10g_to_vops_with_stats(
        &grid,
        std::slice::from_ref(&r0),
        7.0,
        0.05,
        1.0,
        Sar10gConfig::default(),
    )
    .unwrap();
    vop_1ch.validate().unwrap();
    assert!(
        (stats_1ch.worst_q10g_trace - peak_sar10_ref).abs() <= 1e-10 * peak_sar10_ref.max(1e-12),
        "1-ch Q_10g trace {:.6e} must match average_sar_mass peak {:.6e}",
        stats_1ch.worst_q10g_trace,
        peak_sar10_ref
    );
    assert!(stats_1ch.valid_interior_cubes > 0 && stats_1ch.high_air_surface_cubes > 0);

    // 2-channel 10g VOPs are strictly tighter than point-Q VOPs and still conservatively bound
    //     true 10g SAR across 24 complex transmit shims.
    let vop_pt = compress_em_to_vops(&grid, &[r0.clone(), r1.clone()], 7.0, 0.05, 1.0).unwrap();
    let (vop_10g, stats_10g) = compress_em_10g_to_vops_with_stats(
        &grid,
        &[r0.clone(), r1.clone()],
        7.0,
        0.05,
        1.0,
        Sar10gConfig::default(),
    )
    .unwrap();
    vop_10g.validate().unwrap();
    let (_, stats_strict) = compress_em_10g_to_vops_with_stats(
        &grid,
        &[r0.clone(), r1.clone()],
        7.0,
        0.05,
        1.0,
        Sar10gConfig { exclude_high_air_cubes: true, ..Default::default() },
    )
    .unwrap();
    assert!(
        stats_strict.included_cubes == stats_strict.valid_interior_cubes
            && stats_strict.included_cubes < stats_10g.included_cubes
    );

    let quad = |m: &[Vec<[f64; 2]>], w: &[[f64; 2]; 2]| -> f64 {
        let mut s = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                // conj(w[a]) * m[a][b] * w[b]
                let wc = [w[a][0], -w[a][1]];
                let mw = [
                    m[a][b][0] * w[b][0] - m[a][b][1] * w[b][1],
                    m[a][b][0] * w[b][1] + m[a][b][1] * w[b][0],
                ];
                s += wc[0] * mw[0] - wc[1] * mw[1];
            }
        }
        s
    };
    let n = grid.voxel_count();
    let mut point_combined = vec![0.0_f64; n];
    let mut tighter_count = 0usize;
    for k in 0..24 {
        let ang = 2.0 * PI * (k as f64) / 24.0;
        let w = [[1.0, 0.0], [ang.cos(), ang.sin()]];
        // Compute exact combined 10g SAR for this shim directly from superposed E = w0 E0 + w1 E1
        for i in 0..n {
            let rho = grid.rho_kg_m3[i];
            if rho <= 0.0 {
                point_combined[i] = 0.0;
                continue;
            }
            let mut e2 = 0.0;
            for axis in 0..3 {
                let e0 = r0.e_field[i][axis];
                let e1 = r1.e_field[i][axis];
                let er = w[0][0] * e0[0] - w[0][1] * e0[1] + w[1][0] * e1[0] - w[1][1] * e1[1];
                let ei = w[0][0] * e0[1] + w[0][1] * e0[0] + w[1][0] * e1[1] + w[1][1] * e1[0];
                e2 += er * er + ei * ei;
            }
            point_combined[i] = 0.5 * grid.sigma_s_m[i] * e2 / rho;
        }
        let exact_10g_peak =
            average_sar_mass(&grid, &point_combined, 0.010).into_iter().fold(0.0_f64, f64::max);
        let bound_10g = vop_10g.vops.iter().map(|v| quad(v, &w)).fold(0.0_f64, f64::max);
        let bound_pt = vop_pt.vops.iter().map(|v| quad(v, &w)).fold(0.0_f64, f64::max);
        assert!(
            bound_10g + 1e-10 >= exact_10g_peak,
            "10g VOP violated conservative bound at shim {k}: vop={bound_10g:.5e} < exact={exact_10g_peak:.5e}"
        );
        if bound_10g < bound_pt {
            tighter_count += 1;
        }
    }
    assert_eq!(
        tighter_count, 24,
        "10g VOP upper bound must be tighter than point-Q VOPs on all shims"
    );

    assert!(
        compress_em_10g_to_vops_with_stats(
            &grid,
            &[r0],
            7.0,
            0.05,
            1.0,
            Sar10gConfig { target_mass_kg: 0.0, ..Default::default() }
        )
        .is_err()
    );
}

#[test]
fn a_graded_em_grid_agrees_with_the_uniform_one_and_runs_stably() {
    use vlab::hardware::{
        em_advanced::{LumpedElement, LumpedKind, NonUniformEmGrid, simulate_em_fdtd_nonuniform},
        em_fdtd::{FdtdConfig, simulate_em_fdtd},
    };
    let (grid, cfg, [s0, _]) = sphere_with_two_sources();
    let r0 = simulate_em_fdtd(&grid, std::slice::from_ref(&s0), cfg).unwrap();

    // Uniform NonUniformEmGrid matches EmGrid bit-for-bit (< 1e-12)
    let nu_unif = NonUniformEmGrid::from_uniform(&grid);
    let r_nu = simulate_em_fdtd_nonuniform(&nu_unif, &[s0], &[], cfg).unwrap();
    assert!(
        (r_nu.whole_body_sar_w_kg - r0.whole_body_sar_w_kg).abs()
            <= 1e-12 * r0.whole_body_sar_w_kg.max(1e-15),
        "uniform NonUniformEmGrid SAR mismatch: {} vs {}",
        r_nu.whole_body_sar_w_kg,
        r0.whole_body_sar_w_kg
    );
    let max_b1_diff = r_nu
        .b1_plus_t
        .iter()
        .zip(&r0.b1_plus_t)
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0_f64, f64::max);
    assert!(max_b1_diff < 1e-14, "uniform NonUniformEmGrid B1+ mismatch: {max_b1_diff:.3e}");

    // Graded sub-mm mesh (1 mm center stretched to 1.5 cm outer) runs stably with dielectric load
    let mut graded = NonUniformEmGrid::graded_around_center([16, 16, 16], 0.001, 2, 1.35, 0.015);
    graded.fill_dielectric_sphere(0.025, 52.0, 0.55, 1045.0);
    let res_graded = simulate_em_fdtd_nonuniform(
        &graded,
        &[],
        &[LumpedElement {
            cell: [8, 8, 8],
            axis: 2,
            kind: LumpedKind::VoltagePort { r_source_ohm: 50.0, v_amp: 1.0, phase_rad: 0.0 },
        }],
        FdtdConfig {
            freq_hz: 297.2e6,
            n_steps: 120,
            courant: 0.90,
            pml_cells: 3,
            sar_mass_kg: 0.01,
            use_metal: false,
        },
    )
    .unwrap();
    assert!(res_graded.whole_body_sar_w_kg > 0.0 && res_graded.whole_body_sar_w_kg.is_finite());
    assert_eq!(res_graded.ports.len(), 1);
    assert!(res_graded.ports[0].voltage_v[0].hypot(res_graded.ports[0].voltage_v[1]) > 0.0);
}

/// Resistor matching, capacitive and inductive reactance, and two-port S-parameters.
#[test]
fn lumped_elements_match_load_and_couple_ports() {
    use vlab::hardware::{
        em_advanced::{
            LumpedElement, LumpedKind, NonUniformEmGrid, compute_s_parameters,
            simulate_em_fdtd_nonuniform,
        },
        em_fdtd::{EmGrid, FdtdConfig},
    };
    let air_nu = NonUniformEmGrid::from_uniform(&EmGrid::dielectric_sphere(
        [15, 15, 15],
        0.015,
        0.0,
        1.0,
        0.0,
        0.0,
    ));
    let sp_cfg = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 160,
        courant: 0.90,
        pml_cells: 4,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let port_a = ([6, 7, 7], 2usize);
    let port_b = ([8, 7, 7], 2usize);
    // Open port vs 50-ohm matched resistor across same edge -> |S11| drops dramatically!
    let s_open = compute_s_parameters(&air_nu, &[], &[port_a], 50.0, sp_cfg).unwrap();
    let s_matched = compute_s_parameters(
        &air_nu,
        &[LumpedElement {
            cell: port_a.0,
            axis: port_a.1,
            kind: LumpedKind::Resistor { r_ohm: 50.0 },
        }],
        &[port_a],
        50.0,
        sp_cfg,
    )
    .unwrap();
    assert!(
        s_matched.return_loss_db[0] < s_open.return_loss_db[0] - 10.0,
        "50-ohm resistor load must match port: matched={:.2} dB vs open={:.2} dB",
        s_matched.return_loss_db[0],
        s_open.return_loss_db[0]
    );

    // Parallel capacitor vs inductor on the same port shifts Im(Z_in) in opposite directions!
    let run_react = |kind: LumpedKind| {
        let r = simulate_em_fdtd_nonuniform(
            &air_nu,
            &[],
            &[
                LumpedElement {
                    cell: port_a.0,
                    axis: port_a.1,
                    kind: LumpedKind::VoltagePort {
                        r_source_ohm: 50.0,
                        v_amp: 1.0,
                        phase_rad: 0.0,
                    },
                },
                LumpedElement { cell: port_a.0, axis: port_a.1, kind },
            ],
            sp_cfg,
        )
        .unwrap();
        r.ports[0].impedance_ohm[1]
    };
    let x_cap = run_react(LumpedKind::Capacitor { c_f: 15e-12 });
    let x_ind = run_react(LumpedKind::Inductor { l_h: 25e-9 });
    assert!(
        x_cap < 0.0 && x_ind > 0.0,
        "capacitor must yield negative reactance (Im Z={x_cap:.2}), inductor positive (Im Z={x_ind:.2})"
    );

    // 2-port symmetric reciprocal coil network: verify S12 == S21, S11 == S22, and passivity!
    let s2 = compute_s_parameters(&air_nu, &[], &[port_a, port_b], 50.0, sp_cfg).unwrap();
    let s12 = s2.s_matrix[0][1];
    let s21 = s2.s_matrix[1][0];
    let s11 = s2.s_matrix[0][0];
    let s22 = s2.s_matrix[1][1];
    assert!(
        (s12[0] - s21[0]).hypot(s12[1] - s21[1]) < 1e-3,
        "2-port network must be reciprocal: S12={s12:?} vs S21={s21:?}"
    );
    assert!(
        (s11[0] - s22[0]).hypot(s11[1] - s22[1]) < 1e-3,
        "symmetric 2-port network must have S11==S22: {s11:?} vs {s22:?}"
    );
    assert!(
        s2.max_column_power <= 1.0 + 1e-3 && s2.max_coupling_linear > 1e-3,
        "2-port S-matrix must be passive (col_pow={:.4}) with non-zero coupling ({:.4})",
        s2.max_column_power,
        s2.max_coupling_linear
    );

    assert!(compute_s_parameters(&air_nu, &[], &[port_a], 0.0, sp_cfg).is_err());
    // Adversarial: lumped element on outer PEC boundary must be refused cleanly.
    assert!(
        simulate_em_fdtd_nonuniform(
            &air_nu,
            &[],
            &[LumpedElement {
                cell: [0, 7, 7],
                axis: 2,
                kind: LumpedKind::VoltagePort { r_source_ohm: 50.0, v_amp: 1.0, phase_rad: 0.0 },
            }],
            sp_cfg
        )
        .is_err()
    );
}

#[test]
fn implicit_heating_agrees_with_explicit_and_stays_stable_with_large_steps() {
    use vlab::hardware::thermal::{
        MultiScanSegment, ThermalGrid, ThermalIntegrator, ThermalOptions,
        simulate_multi_scan_thermal, simulate_multi_scan_thermal_with_options,
    };

    let th_grid = ThermalGrid::brain_sphere([13, 13, 13], 0.008, 0.040);
    let segs = vec![MultiScanSegment {
        name: "high_sar".into(),
        duration_s: 120.0,
        sar_map_w_kg: vec![],
        scalar_sar_w_kg: 50.0,
        pause_after_s: 30.0,
    }];
    let th_exp = simulate_multi_scan_thermal(&th_grid, &segs, None, Some(0.5)).unwrap();
    let th_adi = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &segs,
        None,
        Some(2.0),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    assert!(
        (th_adi.peak_temp_c - th_exp.peak_temp_c).abs() < 0.015,
        "ImplicitAdi peak {:.4} C vs Explicit {:.4} C",
        th_adi.peak_temp_c,
        th_exp.peak_temp_c
    );
    assert!(th_adi.steps_run < th_exp.steps_run / 2);

    // Unconditional stability on sub-mm grid (dx = 0.5 mm -> explicit CFL dt < 0.14 s,
    //     ImplicitAdi runs stably at dt = 5.0 s — >35x larger step!)
    let fine_grid = ThermalGrid::brain_sphere([11, 11, 11], 0.0005, 0.0020);
    let fine_seg = vec![MultiScanSegment {
        name: "implant_fine".into(),
        duration_s: 60.0,
        sar_map_w_kg: vec![],
        scalar_sar_w_kg: 40.0,
        pause_after_s: 0.0,
    }];
    let fine_adi_big = simulate_multi_scan_thermal_with_options(
        &fine_grid,
        &fine_seg,
        None,
        Some(5.0),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    let fine_adi_ref = simulate_multi_scan_thermal_with_options(
        &fine_grid,
        &fine_seg,
        None,
        Some(0.25),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    assert_eq!(fine_adi_big.steps_run, 12);
    let max_final_err = fine_adi_big
        .temperature_c
        .iter()
        .zip(&fine_adi_ref.temperature_c)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        fine_adi_big.peak_temp_c.is_finite() && max_final_err < 0.02,
        "sub-mm ImplicitAdi dt=5s must stay stable and match dt=0.25s final 3D field: max_err={max_final_err:.4} C"
    );
}

#[test]
fn vasodilation_and_the_skin_cool_warm_tissue() {
    use vlab::hardware::thermal::{
        MultiScanSegment, ThermalGrid, ThermalIntegrator, ThermalOptions, Thermoregulation,
        simulate_multi_scan_thermal_with_options,
    };

    let th_grid = ThermalGrid::brain_sphere([13, 13, 13], 0.008, 0.040);
    let segs = vec![MultiScanSegment {
        name: "high_sar".into(),
        duration_s: 120.0,
        sar_map_w_kg: vec![],
        scalar_sar_w_kg: 50.0,
        pause_after_s: 30.0,
    }];

    // Thermoregulation vasodilation W_b(T): cools strictly above 39 C, identical below 39 C
    let hot_segs = vec![MultiScanSegment {
        name: "hot".into(),
        duration_s: 180.0,
        sar_map_w_kg: vec![],
        scalar_sar_w_kg: 120.0,
        pause_after_s: 0.0,
    }];
    let th_no_reg = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &hot_segs,
        None,
        Some(2.0),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    let th_reg = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &hot_segs,
        None,
        Some(2.0),
        ThermalOptions {
            integrator: ThermalIntegrator::ImplicitAdi,
            thermoregulation: Some(Thermoregulation::default()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        th_no_reg.peak_temp_c > 40.0 && th_reg.peak_temp_c < th_no_reg.peak_temp_c - 0.3,
        "vasodilation must cool tissue above 39 C: with_reg={:.3} C vs no_reg={:.3} C",
        th_reg.peak_temp_c,
        th_no_reg.peak_temp_c
    );
    let mild_segs = vec![MultiScanSegment {
        name: "mild".into(),
        duration_s: 60.0,
        sar_map_w_kg: vec![],
        scalar_sar_w_kg: 10.0,
        pause_after_s: 0.0,
    }];
    let th_mild_a = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &mild_segs,
        None,
        Some(2.0),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    let th_mild_b = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &mild_segs,
        None,
        Some(2.0),
        ThermalOptions {
            integrator: ThermalIntegrator::ImplicitAdi,
            thermoregulation: Some(Thermoregulation::default()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        th_mild_a.peak_temp_c < 39.0
            && (th_mild_a.peak_temp_c - th_mild_b.peak_temp_c).abs() < 1e-12,
        "below t_thresh_c=39 C thermoregulation must leave T unchanged"
    );

    // Radiative + evaporative skin cooling strictly lowers surface temperature
    let th_adi = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &segs,
        None,
        Some(2.0),
        ThermalOptions { integrator: ThermalIntegrator::ImplicitAdi, ..Default::default() },
    )
    .unwrap();
    let th_rad = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &segs,
        None,
        Some(2.0),
        ThermalOptions {
            integrator: ThermalIntegrator::ImplicitAdi,
            emissivity: 0.98,
            sweat_w_m2_k: 5.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        th_rad.peak_temp_c < th_adi.peak_temp_c,
        "radiative+evaporative cooling must reduce temperature: {:.4} vs {:.4}",
        th_rad.peak_temp_c,
        th_adi.peak_temp_c
    );

    // Adversarial invalid inputs rejected cleanly
    assert!(
        simulate_multi_scan_thermal_with_options(
            &th_grid,
            &segs,
            None,
            None,
            ThermalOptions { emissivity: 1.5, ..Default::default() }
        )
        .is_err()
    );
    assert!(
        simulate_multi_scan_thermal_with_options(
            &th_grid,
            &segs,
            None,
            None,
            ThermalOptions {
                thermoregulation: Some(Thermoregulation { max_factor: 0.5, ..Default::default() }),
                ..Default::default()
            }
        )
        .is_err()
    );
}

/// Realistic-size performance & memory benchmark for adversarial review (run with `--release -- --ignored --nocapture`).
#[test]
#[ignore]
fn bench_adversarial_hotspots() {
    use std::time::Instant;
    use vlab::{
        hardware::{
            em_fdtd::{
                CurrentSource, EmGrid, FdtdConfig, average_sar_mass, compress_em_to_vops,
                simulate_em_fdtd,
            },
            thermal::{MultiScanSegment, ThermalGrid, simulate_multi_scan_thermal},
        },
        image::{
            EspiritConfig, WaveletKind, birdcage_coil_maps, espirit_coil_maps,
            l1_wavelet_reconstruct, low_rank_sparse_reconstruct, sms_sense_reconstruct,
        },
    };

    // 1. 32^3 FDTD + 10g SAR + 2ch VOP compression (dx = 6 mm, 10g cube radius ~ 2 voxels)
    let grid = EmGrid::dielectric_sphere([32, 32, 32], 0.006, 0.065, 52.0, 0.55, 1045.0);
    let cfg = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 120,
        courant: 0.90,
        pml_cells: 4,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let s0 =
        vec![CurrentSource { cell: [5, 16, 16], axis: 2, amplitude_a_m2: 1e4, phase_rad: 0.0 }];
    let s1 = vec![CurrentSource {
        cell: [16, 5, 16],
        axis: 2,
        amplitude_a_m2: 1e4,
        phase_rad: PI / 2.0,
    }];
    let t0 = Instant::now();
    let r0 = simulate_em_fdtd(&grid, &s0, cfg).unwrap();
    let t_fdtd = t0.elapsed();
    let r1 = simulate_em_fdtd(&grid, &s1, cfg).unwrap();

    let t1 = Instant::now();
    let sar10 = average_sar_mass(&grid, &r0.point_sar_w_kg, 0.010);
    let t_sar = t1.elapsed();

    let t2 = Instant::now();
    let vops = compress_em_to_vops(&grid, &[r0, r1], 7.0, 0.05, 1.0).unwrap();
    let t_vop = t2.elapsed();

    // 2. 32^3 3D Pennes bio-heat over 120 s
    let th_grid = ThermalGrid::brain_sphere([32, 32, 32], 0.006, 0.065);
    let t3 = Instant::now();
    let th = simulate_multi_scan_thermal(
        &th_grid,
        &[MultiScanSegment {
            name: "scan".into(),
            duration_s: 120.0,
            sar_map_w_kg: vec![],
            scalar_sar_w_kg: 20.0,
            pause_after_s: 0.0,
        }],
        None,
        Some(0.5),
    )
    .unwrap();
    let t_th = t3.elapsed();

    // 3. 64x64 4-coil ESPIRiT, L1-Wavelet (30 iters), 32x32x12 L+S (15 iters), 64x64 MB=3 SMS-SENSE
    let cmaps64 = birdcage_coil_maps([64, 64, 1], [0.22, 0.22, 0.01], 4).unwrap();
    let acs: Vec<Vec<[f64; 2]>> = cmaps64
        .iter()
        .map(|c| {
            let mut out = Vec::with_capacity(16 * 16);
            for iy in 24..40 {
                for ix in 24..40 {
                    out.push(c[iy * 64 + ix]);
                }
            }
            out
        })
        .collect();
    let t4 = Instant::now();
    let esp = espirit_coil_maps(&acs, [16, 16], [64, 64], EspiritConfig::default()).unwrap();
    let t_esp = t4.elapsed();

    let mask64: Vec<bool> = (0..64 * 64).map(|i| i % 2 == 0).collect();
    let t5 = Instant::now();
    let wrec = l1_wavelet_reconstruct(
        &cmaps64,
        &mask64,
        &cmaps64,
        [64, 64],
        0.01,
        WaveletKind::Daubechies4,
        3,
        30,
    )
    .unwrap();
    let t_wav = t5.elapsed();

    let cmaps32 = birdcage_coil_maps([32, 32, 1], [0.22, 0.22, 0.01], 4).unwrap();
    let frames = vec![cmaps32.clone(); 12];
    let masks32 = vec![vec![true; 32 * 32]; 12];
    let t6 = Instant::now();
    let ls =
        low_rank_sparse_reconstruct(&frames, &masks32, &cmaps32, [32, 32], 0.05, 0.02, 15).unwrap();
    let t_ls = t6.elapsed();

    let mb_maps = vec![cmaps64.clone(), cmaps64.clone(), cmaps64.clone()];
    let t7 = Instant::now();
    let sms = sms_sense_reconstruct(&cmaps64, &mb_maps, &[0, 21, 42], [64, 64], 1e-3).unwrap();
    let t_sms = t7.elapsed();

    println!(
        "BENCH: fdtd={:.1}ms sar10g={:.1}ms vop={:.1}ms({} vops) thermal={:.1}ms(T={:.3}) \
         espirit={:.1}ms(r={}) wav={:.1}ms ls={:.1}ms sms={:.1}ms | checks: {:.3e} {:.3e} {:.3e} {:.3e}",
        t_fdtd.as_secs_f64() * 1e3,
        t_sar.as_secs_f64() * 1e3,
        t_vop.as_secs_f64() * 1e3,
        vops.vops.len(),
        t_th.as_secs_f64() * 1e3,
        th.peak_temp_c,
        t_esp.as_secs_f64() * 1e3,
        esp.subspace_rank,
        t_wav.as_secs_f64() * 1e3,
        t_ls.as_secs_f64() * 1e3,
        t_sms.as_secs_f64() * 1e3,
        sar10.iter().copied().fold(0.0_f64, f64::max),
        wrec[0][0],
        ls.frames[0][0][0],
        sms.slices[0][0][0],
    );
}

/// Realistic-size benchmark for adversarial review of Items 3, 4, and 5
/// (run with `cargo test --release --features metal --test it -- bench_items_3_4_5 --ignored --nocapture`).
#[test]
#[ignore]
fn bench_items_3_4_5() {
    use std::time::Instant;
    use vlab::hardware::{
        em_advanced::{LumpedElement, LumpedKind, NonUniformEmGrid, compute_s_parameters},
        em_fdtd::{
            CurrentSource, EmGrid, FdtdConfig, Sar10gConfig, compress_em_10g_to_vops_with_stats,
            simulate_em_fdtd,
        },
        thermal::{
            MultiScanSegment, ThermalGrid, ThermalIntegrator, ThermalOptions, Thermoregulation,
            simulate_multi_scan_thermal_with_options,
        },
    };
    use vlab::image::{ImagePhantom, SliceOrder, compute_multislice_spin_history};
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, SpawnRegion, Substrate, VelocityField,
        simulate as mc_simulate,
    };
    use vlab::pdg::{PdgBatchCell, PdgSettings, Prepared};
    use vlab::pulse::block;
    use vlab::seq::RfUse;
    use vlab::tissue::Tissue;

    // 1. Item 3: Periodic mesh with separated D + Poiseuille flow (15k walkers, 200 steps)
    let a = 3.0e-6;
    let verts: Vec<[f64; 3]> =
        (0..8).map(|i| [0, 1, 2].map(|k| if (i >> k) & 1 == 1 { a } else { -a })).collect();
    let quads =
        [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
    let tris: Vec<[usize; 3]> =
        quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
    let mesh = Substrate::TriangleMesh {
        vertices: verts,
        triangles: tris,
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(3.0e-9),
        permeability_m_s: 2.0e-4,
        spawn_bounds_m: Some([[-5e-6; 3], [5e-6; 3]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: Some([10e-6; 3]),
    };
    let pgse = GradientSchedule::Pgse { g_t_m: [0.1, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 8e-3 };
    let t0 = Instant::now();
    let r_mc3 = mc_simulate(
        &mesh,
        &pgse,
        McSettings {
            walkers: 15_000,
            dt_s: 50e-6,
            seed: 42,
            velocity_field: Some(VelocityField::PoiseuilleTube {
                origin_m: [0.0; 3],
                axis: [0.0, 0.0, 1.0],
                radius_m: 1e-3,
                v_max_m_s: 0.02,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let dt_mc3 = t0.elapsed();

    // 2. Item 4A + 5B1: 32^3 3D FDTD (CPU vs Metal GPU) + 4-ch 10g-Q VOP compression
    let grid = EmGrid::dielectric_sphere([32, 32, 32], 0.006, 0.065, 52.0, 0.55, 1045.0);
    let cfg = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 160,
        courant: 0.90,
        pml_cells: 4,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let srcs = [
        vec![CurrentSource { cell: [5, 16, 16], axis: 2, amplitude_a_m2: 1e4, phase_rad: 0.0 }],
        vec![CurrentSource {
            cell: [16, 5, 16],
            axis: 2,
            amplitude_a_m2: 1e4,
            phase_rad: PI / 2.0,
        }],
        vec![CurrentSource { cell: [26, 16, 16], axis: 2, amplitude_a_m2: 1e4, phase_rad: PI }],
        vec![CurrentSource {
            cell: [16, 26, 16],
            axis: 2,
            amplitude_a_m2: 1e4,
            phase_rad: 1.5 * PI,
        }],
    ];
    let t1 = Instant::now();
    let fdtd_cpu = simulate_em_fdtd(&grid, &srcs[0], cfg).unwrap();
    let dt_fdtd_cpu = t1.elapsed();
    let dt_fdtd_gpu = if vlab::metal::is_available() {
        // One-time Metal pipeline warm-up before measuring steady GPU kernel runtime.
        let warm_grid = EmGrid::dielectric_sphere([8, 8, 8], 0.01, 0.02, 52.0, 0.55, 1045.0);
        let _ = simulate_em_fdtd(
            &warm_grid,
            &[CurrentSource { cell: [4, 4, 4], axis: 2, amplitude_a_m2: 1.0, phase_rad: 0.0 }],
            FdtdConfig { n_steps: 4, pml_cells: 1, use_metal: true, ..cfg },
        )
        .unwrap();
        let tg = Instant::now();
        let _ = simulate_em_fdtd(&grid, &srcs[0], FdtdConfig { use_metal: true, ..cfg }).unwrap();
        tg.elapsed()
    } else {
        std::time::Duration::ZERO
    };
    let mut ch_res = vec![fdtd_cpu];
    for s in &srcs[1..] {
        ch_res.push(simulate_em_fdtd(&grid, s, cfg).unwrap());
    }
    let t2 = Instant::now();
    let (_vop10, st10) =
        compress_em_10g_to_vops_with_stats(&grid, &ch_res, 7.0, 0.05, 1.0, Sar10gConfig::default())
            .unwrap();
    let dt_10g_vop = t2.elapsed();

    // 3. Item 4B: Graded 20^3 2-port S-parameters with lumped R+C
    let graded = NonUniformEmGrid::graded_around_center([20, 20, 20], 0.004, 3, 1.25, 0.015);
    let t3 = Instant::now();
    let sp = compute_s_parameters(
        &graded,
        &[LumpedElement {
            cell: [9, 10, 10],
            axis: 2,
            kind: LumpedKind::Capacitor { c_f: 10e-12 },
        }],
        &[([8, 10, 10], 2), ([12, 10, 10], 2)],
        50.0,
        FdtdConfig {
            freq_hz: 297.2e6,
            n_steps: 140,
            courant: 0.90,
            pml_cells: 4,
            sar_mass_kg: 0.010,
            use_metal: false,
        },
    )
    .unwrap();
    let dt_sparam = t3.elapsed();

    // 4. Item 4C: 24^3 sub-mm ImplicitAdi Pennes + Thermoregulation (120 s, dt=2s)
    let th_grid = ThermalGrid::brain_sphere([24, 24, 24], 0.001, 0.009);
    let t4 = Instant::now();
    let th_adi = simulate_multi_scan_thermal_with_options(
        &th_grid,
        &[MultiScanSegment {
            name: "adi".into(),
            duration_s: 120.0,
            sar_map_w_kg: vec![],
            scalar_sar_w_kg: 80.0,
            pause_after_s: 0.0,
        }],
        None,
        Some(2.0),
        ThermalOptions {
            integrator: ThermalIntegrator::ImplicitAdi,
            thermoregulation: Some(Thermoregulation::default()),
            emissivity: 0.95,
            sweat_w_m2_k: 4.0,
        },
    )
    .unwrap();
    let dt_adi = t4.elapsed();

    // 5. Item 5A: 12-slice 20-volume multi-slice spin history (16x16x12, 5 sub-slices)
    let ph_sh = ImagePhantom {
        dims: [16, 16, 12],
        fov_m: [0.16, 0.16, 0.036],
        tissues: vec![Tissue::water(1.0, 1.4, 0.05, 0.03)],
        m0: vec![1.0; 16 * 16 * 12],
        tissue_idx: vec![0; 16 * 16 * 12],
        ..Default::default()
    };
    let t5 = Instant::now();
    let sh = compute_multislice_spin_history(
        &ph_sh,
        1.5,
        20,
        SliceOrder::Interleaved,
        75.0,
        10,
        5,
        &[0.0, 30.0],
        &[[0.0; 6], [0.0, 0.0, 0.003, 1.5, 0.0, 0.0]],
    )
    .unwrap();
    let dt_sh = t5.elapsed();

    // 6. Item 5B2: 2048 unique bSSFP PDG cells (CPU vs Metal GPU)
    let seq_bssfp = common::Builder::new()
        .rf_event(block(200e-6, 35.0), 0.0, RfUse::Excitation)
        .wait(2.5e-3)
        .read()
        .wait(2.5e-3)
        .finish();
    let prep = Prepared::new(&seq_bssfp).unwrap();
    let pdg_set = PdgSettings { cycles: Some(30), ..Default::default() };
    let cells: Vec<PdgBatchCell> = (0..2048)
        .map(|i| PdgBatchCell {
            t1_s: 0.8 + 0.0004 * i as f64,
            t2_s: 0.06,
            r2_prime_per_s: 10.0,
            b1_rel: 0.7 + 0.6 * ((i % 64) as f64 / 64.0),
            b0_hz: -80.0 + 160.0 * ((i / 64) as f64 / 32.0),
        })
        .collect();
    let t6 = Instant::now();
    use rayon::prelude::*;
    let _pdg_cpu: Vec<_> = cells
        .par_iter()
        .map(|c| {
            let t = Tissue::water(1.0, c.t1_s, c.t2_s, 1.0 / (1.0 / c.t2_s + c.r2_prime_per_s));
            let s = PdgSettings { b1: c.b1_rel, b0_hz: c.b0_hz, ..pdg_set };
            prep.simulate(&t.pools, c.r2_prime_per_s, &s).unwrap().transverse[0]
        })
        .collect();
    let dt_pdg_cpu = t6.elapsed();
    let dt_pdg_gpu = if vlab::metal::is_available() {
        let tg = Instant::now();
        let _ = prep.eval_batch_metal(&cells, &pdg_set).unwrap();
        tg.elapsed()
    } else {
        std::time::Duration::ZERO
    };

    // 7. Item 5B3: 50k walkers myelinated periodic cylinders + dipole (CPU vs Metal GPU)
    let my_cyls = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2.5e-6, 2.5e-6], radius_m: 1.0e-6, outer_radius_m: 1.5e-6 },
            CylinderSpec { center: [7.5e-6, 7.5e-6], radius_m: 1.0e-6, outer_radius_m: 1.5e-6 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([10.0e-6, 10.0e-6]),
    };
    let gre = GradientSchedule::Waveform { dt_s: 50e-6, g_t_m: vec![[0.0; 3]; 200] };
    let my_set = McSettings {
        walkers: 50_000,
        dt_s: 50e-6,
        seed: 77,
        field_t: 7.0,
        b0_dir: [1.0, 0.0, 0.0],
        myelin_chi_iso_ppm: -0.1,
        myelin_chi_aniso_ppm: -0.1,
        myelin_shift_ppm: 0.02,
        myelin_water_density: 0.5,
        myelin_diffusivity_m2_s: Some(0.2e-9),
        ..Default::default()
    };
    let t7 = Instant::now();
    let _mc_cpu =
        mc_simulate(&my_cyls, &gre, McSettings { use_metal: false, ..my_set.clone() }).unwrap();
    let dt_mc_cpu = t7.elapsed();
    let dt_mc_gpu = if vlab::metal::is_available() {
        let tg = Instant::now();
        let _ = mc_simulate(&my_cyls, &gre, McSettings { use_metal: true, ..my_set }).unwrap();
        tg.elapsed()
    } else {
        std::time::Duration::ZERO
    };

    println!(
        "BENCH_345:\n  \
         mc3_periodic_flow={:.1}ms (|S|={:.4})\n  \
         fdtd32_cpu={:.1}ms  fdtd32_metal={:.1}ms ({:.2}x)\n  \
         vop_10g_4ch={:.1}ms ({} vops, {} valid)\n  \
         sparam_graded_2p={:.1}ms (col_pow={:.4})\n  \
         thermal_adi_24={:.1}ms (T={:.3}C, {} steps)\n  \
         spin_history_12sl={:.1}ms (mz0={:.4})\n  \
         pdg_2048_cpu={:.1}ms  pdg_2048_metal={:.1}ms ({:.2}x)\n  \
         mc_myelin_50k_cpu={:.1}ms  mc_myelin_50k_metal={:.1}ms ({:.2}x)",
        dt_mc3.as_secs_f64() * 1e3,
        r_mc3.magnitude,
        dt_fdtd_cpu.as_secs_f64() * 1e3,
        dt_fdtd_gpu.as_secs_f64() * 1e3,
        dt_fdtd_cpu.as_secs_f64() / dt_fdtd_gpu.as_secs_f64().max(1e-9),
        dt_10g_vop.as_secs_f64() * 1e3,
        st10.compressed_vops,
        st10.valid_interior_cubes,
        dt_sparam.as_secs_f64() * 1e3,
        sp.max_column_power,
        dt_adi.as_secs_f64() * 1e3,
        th_adi.peak_temp_c,
        th_adi.steps_run,
        dt_sh.as_secs_f64() * 1e3,
        sh[0][0],
        dt_pdg_cpu.as_secs_f64() * 1e3,
        dt_pdg_gpu.as_secs_f64() * 1e3,
        dt_pdg_cpu.as_secs_f64() / dt_pdg_gpu.as_secs_f64().max(1e-9),
        dt_mc_cpu.as_secs_f64() * 1e3,
        dt_mc_gpu.as_secs_f64() * 1e3,
        dt_mc_cpu.as_secs_f64() / dt_mc_gpu.as_secs_f64().max(1e-9),
    );
}

/// Build the 8-channel static or dynamic pTx Pulseq 1.5.1 sequence used by `test_ptx_sequence` / `test_ptx_chain`.
fn ptx_test_seq(dynamic: bool) -> String {
    let m0 = [0.5_f64, 1.0];
    let p0 = [0.1_f64, 0.2];
    let t0 = [0.5_f64, 1.5];
    let (m, p, t, ext) = if dynamic {
        let mut m = Vec::with_capacity(16);
        let mut p = Vec::with_capacity(16);
        let mut t = Vec::with_capacity(16);
        for ch in 0..8 {
            let scale = (ch + 1) as f64 / 8.0;
            let ph = ch as f64 * 0.5 / std::f64::consts::TAU;
            for j in 0..2 {
                m.push(scale * m0[j]);
                let sign = if j == 0 { 1.0 } else { -1.0 };
                p.push((ph * sign + p0[j]).rem_euclid(1.0));
                t.push(t0[j]);
            }
        }
        (m, p, t, String::new())
    } else {
        let weights = (0..8)
            .map(|ch| format!("{} {}", (ch + 1) as f64 / 8.0, ch as f64 * 0.5))
            .collect::<Vec<_>>()
            .join(" ");
        let ext = format!(
            "\n[EXTENSIONS]\n7 1 4 9\n9 6 3 0\nextension LABELSET 1\n4 1 LIN\nextension RF_SHIMS 6\n3 8 {weights}\n"
        );
        (m0.to_vec(), p0.to_vec(), t0.to_vec(), ext)
    };
    let mut text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 4 1 1 0 0 0 {}\n2 2 0 0 0 0 1 0\n3 4 1 1 0 0 0 0\n4 2 0 0 0 0 1 0\n\
         [RF]\n1 100 1 2 3 10 10 0 0 6 0.4 e\n\
         [TRAP]\n1 25000 10 20 10 0\n\
         [ADC]\n1 2 10000 0 0 0 0 0 0\n{ext}\n[SHAPES]\n",
        if dynamic { 0 } else { 7 }
    );
    for (id, vals) in [(1, &m), (2, &p), (3, &t)] {
        text.push_str(&format!("shape_id {id}\nnum_samples {}\n", vals.len()));
        for v in vals {
            text.push_str(&format!("{v}\n"));
        }
    }
    text
}

/// Migrated from `test_ptx_sequence.py`: 10 invalid shim/extension chains, incomplete/conflicting
/// pulses, single-channel rejections, and missing-shim block 3 refusal.
#[test]
fn migrated_ptx_sequence_validation_and_extension_chains() {
    use vlab::{seq::ptx, trajectory::Acquisition};

    let tissues = vlab::tissue::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/brain_7t.csv"
    )))
    .unwrap();
    let static_seq = ptx_test_seq(false);
    let dyn_seq = ptx_test_seq(true);

    // Block 3 has no static shim event: succeeds for dynamic, fails for static.
    assert!(ptx::shot(&dyn_seq, 7.0, 3).is_ok());
    assert!(ptx::shot(&static_seq, 7.0, 3).is_err());

    // Single-channel parser rejects dynamic concatenated pTx, and single-channel safety check never clears static pTx.
    assert!(vlab::seq::parse(&dyn_seq, 7.0).is_err());
    let parsed_static = vlab::seq::parse(&static_seq, 7.0).unwrap();
    assert_ne!(
        vlab::safety::check(&parsed_static, &vlab::safety::Coil::default()).verdict,
        vlab::safety::Verdict::NotRejected
    );

    // 10 invalid RF_SHIMS & extension chain mutations must all be rejected.
    for (old, new) in [
        ("3 8 ", "3 7 "),
        ("3 8 ", "3 8 -1 "),
        ("9 6 3 0", "9 6 3 7"),
        ("9 6 3 0", "9 6 3 9"),
        ("9 6 3 0", "9 6 3 33"),
        ("9 6 3 0", "9 6 2 0"),
        ("9 6 3 0", "9 6 3 11\n11 6 3 0"),
        ("revision 1", "revision 0"),
        ("RF_SHIMS 6", "RF_SHIMS 1"),
        ("RF_SHIMS 6", "RF_SHIMS 7"),
    ] {
        assert!(static_seq.contains(old), "pattern not found: {old}");
        let bad = static_seq.replace(old, new);
        assert!(ptx::shot(&bad, 7.0, 1).is_err(), "expected failure for {old} -> {new}");
    }

    // Incomplete / conflicting pTx pulse and Acquisition spec validation.
    let maps = vec![vec![[0.5, 0.1]; 8]; 4];
    let recv4 = vec![vec![[1.0_f64, 0.0]]; 4];
    let base_req = || {
        serde_json::json!({
            "xyz_m": [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [-0.01, 0.0, 0.0], [0.0, -0.01, 0.0]],
            "receive": &recv4,
            "b0_hz": [0.0, 50.0, 100.0, 150.0],
            "r2star_per_s": [0.0, 15.0, 30.0, 45.0],
            "sequence_ptx": {
                "tissue": "WM",
                "volts_per_hz": 0.75,
                "hz_per_volt": &maps,
                "block": 1
            }
        })
    };

    // Missing --sequence fails.
    let acq_no_seq: Acquisition = serde_json::from_value(base_req()).unwrap();
    assert!(acq_no_seq.sample(&tissues, false).is_err());

    // Corrupted time sample in dynamic sequence fails.
    let bad_time = format!("{}1.25\n", dyn_seq.strip_suffix("1.5\n").unwrap());
    assert!(ptx::shot(&bad_time, 7.0, 1).is_err());

    // Mixing static RF_SHIMS header with dynamic concatenated shapes fails.
    let mixed = format!(
        "{}[SHAPES]{}",
        static_seq.split("[SHAPES]").next().unwrap(),
        dyn_seq.split("[SHAPES]").nth(1).unwrap()
    );
    assert!(ptx::shot(&mixed, 7.0, 1).is_err());

    // Invalid sequence_ptx fields (block 0/2/5, volts_per_hz 0, empty hz_per_volt, conflicting image).
    for patch in [
        serde_json::json!({"block": 0}),
        serde_json::json!({"block": 2}),
        serde_json::json!({"block": 5}),
        serde_json::json!({"volts_per_hz": 0.0}),
        serde_json::json!({"hz_per_volt": []}),
    ] {
        let mut req = base_req();
        for (k, v) in patch.as_object().unwrap() {
            req["sequence_ptx"][k] = v.clone();
        }
        let mut acq: Acquisition = serde_json::from_value(req).unwrap();
        let ok = acq.use_pulseq(&dyn_seq, 7.0).and_then(|()| acq.sample(&tissues, false));
        assert!(ok.is_err(), "expected failure for patch {patch}");
    }
    let mut with_img = base_req();
    let img4 = vec![[1.0_f64, 0.0]; 4];
    with_img["image"] = serde_json::json!(img4);
    let mut acq_img: Acquisition = serde_json::from_value(with_img).unwrap();
    assert!(acq_img.use_pulseq(&dyn_seq, 7.0).is_err());
}

/// Migrated from `test_ptx_chain.py`: chain vs single excitation, per-point tissue/weights linearity,
/// invalid chain refusal, single-shim == single-channel summed field, and dynamic B0 field clock checks.
#[test]
fn migrated_ptx_chain_and_dynamic_field_invariants() {
    use vlab::{hardware::nonlinear::NonlinearFields, trajectory::Acquisition};

    let tissues = vlab::tissue::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/brain_7t.csv"
    )))
    .unwrap();
    let dyn_seq = ptx_test_seq(true);
    let xyz = [
        [0.008, -0.004, 0.003],
        [-0.005, 0.009, -0.002],
        [0.002, 0.006, 0.007],
        [-0.007, -0.003, 0.004],
    ];
    let b0 = [0.0, 50.0, 100.0, 150.0];
    let maps: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|i| {
            (0..8)
                .map(|c| [0.3 * ((i + c + 1) as f64).cos(), 0.25 * ((2 * i + c) as f64).sin()])
                .collect()
        })
        .collect();
    let coils: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|i| {
            vec![[0.6 + 0.1 * i as f64, -0.2 * i as f64], [-0.1 * i as f64, 0.5 + 0.05 * i as f64]]
        })
        .collect();

    let chain_req = |tissues_v: serde_json::Value, extra_chain: serde_json::Value| {
        let mut chain = serde_json::json!({
            "tissues": tissues_v,
            "volts_per_hz": 0.75,
            "hz_per_volt": &maps
        });
        for (k, v) in extra_chain.as_object().unwrap() {
            chain[k] = v.clone();
        }
        serde_json::json!({
            "xyz_m": xyz,
            "receive": &coils,
            "b0_hz": b0,
            "r2star_per_s": [0.0, 0.0, 0.0, 0.0],
            "sequence_chain": chain
        })
    };

    // 1. First pulse in chain matches single excitation (`sequence_ptx`).
    let acq_chain: Acquisition =
        serde_json::from_value(chain_req(serde_json::json!(["WM"]), serde_json::json!({})))
            .unwrap();
    let (_, out_chain) = acq_chain.run_chain(&dyn_seq, 7.0, &tissues).unwrap();
    let mut acq_single: Acquisition = serde_json::from_value(serde_json::json!({
        "xyz_m": xyz, "receive": &coils, "b0_hz": b0, "r2star_per_s": [0.0, 0.0, 0.0, 0.0],
        "sequence_ptx": {"tissue": "WM", "volts_per_hz": 0.75, "hz_per_volt": &maps, "block": 1}
    }))
    .unwrap();
    acq_single.use_pulseq(&dyn_seq, 7.0).unwrap();
    let out_single = acq_single.sample(&tissues, false).unwrap();
    let peak_b =
        out_single.samples[..2].iter().flatten().map(|s| s[0].hypot(s[1])).fold(0.0_f64, f64::max);
    for (ra, rb) in out_chain.samples[..2].iter().zip(&out_single.samples[..2]) {
        for (a, b) in ra.iter().zip(rb) {
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 2e-3 * peak_b);
        }
    }

    // 2. Per-point tissue & weights equals linear sum of single-point runs.
    let names = ["WM", "GM", "WM", "GM"];
    let weights = [0.5, 1.0, 0.0, 2.0];
    let acq_all: Acquisition = serde_json::from_value(chain_req(
        serde_json::json!(names),
        serde_json::json!({"weights": weights}),
    ))
    .unwrap();
    let (_, whole) = acq_all.run_chain(&dyn_seq, 7.0, &tissues).unwrap();
    let mut sum = vec![vec![[0.0_f64; 2]; 2]; whole.samples.len()];
    for i in 0..4 {
        let one: Acquisition = serde_json::from_value(serde_json::json!({
            "xyz_m": [xyz[i]], "receive": [&coils[i]], "b0_hz": [b0[i]], "r2star_per_s": [0.0],
            "sequence_chain": {
                "tissues": [names[i]], "volts_per_hz": 0.75, "hz_per_volt": [&maps[i]], "weights": [weights[i]]
            }
        }))
        .unwrap();
        let (_, part) = one.run_chain(&dyn_seq, 7.0, &tissues).unwrap();
        for (s_row, p_row) in sum.iter_mut().zip(&part.samples) {
            for (s, p) in s_row.iter_mut().zip(p_row) {
                s[0] += p[0];
                s[1] += p[1];
            }
        }
    }
    let peak_w = whole.samples.iter().flatten().map(|s| s[0].hypot(s[1])).fold(0.0_f64, f64::max);
    for (rw, rs) in whole.samples.iter().zip(&sum) {
        for (w, s) in rw.iter().zip(rs) {
            assert!((w[0] - s[0]).hypot(w[1] - s[1]) < 1e-12 * peak_w);
        }
    }

    // 3. Invalid chain configurations are refused.
    let img4 = vec![[1.0_f64, 0.0]; 4];
    for patch in [
        serde_json::json!({"r2star_per_s": [1.0, 0.0, 0.0, 0.0]}),
        serde_json::json!({"image": img4}),
        serde_json::json!({"b0_hz": [0.0]}),
        serde_json::json!({"times_s": [0.0]}),
    ] {
        let mut req = chain_req(serde_json::json!(["WM"]), serde_json::json!({}));
        for (k, v) in patch.as_object().unwrap() {
            req[k] = v.clone();
        }
        let acq_bad: Acquisition = serde_json::from_value(req).unwrap();
        assert!(acq_bad.run_chain(&dyn_seq, 7.0, &tissues).is_err(), "expected error for {patch}");
    }

    // 4. Dynamic B0 field repeating with the file equals adding +3000 Hz to b0_hz (including dummies).
    let const_field: NonlinearFields = serde_json::from_value(serde_json::json!({
        "dynamic_b0": [{"terms": [{"px": 0, "py": 0, "pz": 0, "coeff": 3000.0}], "waveform": [[0.0, 1.0], [1.2e-4, 1.0]]}]
    }))
    .unwrap();
    let acq_d: Acquisition = serde_json::from_value(chain_req(
        serde_json::json!(["WM"]),
        serde_json::json!({"dummies": 2}),
    ))
    .unwrap();
    let (_, waved) = acq_d
        .run_chain_with_fields(&dyn_seq, 7.0, &tissues, None, None, Some(&const_field))
        .unwrap();
    let mut shifted_req = chain_req(serde_json::json!(["WM"]), serde_json::json!({"dummies": 2}));
    shifted_req["b0_hz"] = serde_json::json!(b0.map(|v| v + 3000.0));
    let acq_s: Acquisition = serde_json::from_value(shifted_req).unwrap();
    let (_, direct) = acq_s.run_chain(&dyn_seq, 7.0, &tissues).unwrap();
    let peak_d = direct.samples.iter().flatten().map(|s| s[0].hypot(s[1])).fold(0.0_f64, f64::max);
    for (rw, rd) in waved.samples.iter().zip(&direct.samples) {
        for (w, d) in rw.iter().zip(rd) {
            assert!((w[0] - d[0]).hypot(w[1] - d[1]) < 1e-9 * peak_d);
        }
    }

    // 5. Single excitation reads dynamic B0 on the global clock of the file (blocks 1 and 3).
    let angle = -std::f64::consts::TAU * 0.025; // 5 kHz * 5 us = 0.025 cycles
    let (ca, sa) = (angle.cos(), angle.sin());
    for block in [1_usize, 3] {
        let on = if block == 1 { 47e-6 } else { 107e-6 };
        let pulse_field: NonlinearFields = serde_json::from_value(serde_json::json!({
            "dynamic_b0": [{"terms": [{"px": 0, "py": 0, "pz": 0, "coeff": 5000.0}],
                            "waveform": [[0.0, 0.0], [on, 0.0], [on, 1.0], [on + 5e-6, 1.0], [on + 5e-6, 0.0]]}]
        }))
        .unwrap();
        let req = serde_json::json!({
            "xyz_m": xyz, "receive": &coils, "b0_hz": b0, "r2star_per_s": [0.0, 0.0, 0.0, 0.0],
            "sequence_ptx": {"tissue": "WM", "volts_per_hz": 0.75, "hz_per_volt": &maps, "block": block}
        });
        let mut a_with: Acquisition = serde_json::from_value(req.clone()).unwrap();
        a_with.use_pulseq_with_fields(&dyn_seq, 7.0, None, None, Some(pulse_field)).unwrap();
        let with_f = a_with.sample(&tissues, false).unwrap();
        let mut a_without: Acquisition = serde_json::from_value(req).unwrap();
        a_without.use_pulseq(&dyn_seq, 7.0).unwrap();
        let without_f = a_without.sample(&tissues, false).unwrap();
        for (w0, u0) in with_f.samples[0].iter().zip(&without_f.samples[0]) {
            assert!((w0[0] - u0[0]).hypot(w0[1] - u0[1]) < 1e-12);
        }
        for (w1, u1) in with_f.samples[1].iter().zip(&without_f.samples[1]) {
            let exp_re = u1[0] * ca - u1[1] * sa;
            let exp_im = u1[0] * sa + u1[1] * ca;
            assert!((w1[0] - exp_re).hypot(w1[1] - exp_im) < 1e-12 * u1[0].hypot(u1[1]));
        }
    }
}

/// Migrated from `test_hardware.py`: `signal` vs `compartment` concomitant agreement at isocentre &
/// 80 mm off-centre, GIRF on `signal`, multi-shot trajectory concomitant reset, and `sequence_chain`
/// analytical Bernstein Maxwell phase + B0 eddy shift.
#[test]
fn migrated_hardware_concomitant_girf_signal_compartment_and_chain() {
    use vlab::{
        compartment::{self, VoxelModel},
        hardware::{HardwareContext, concomitant::Concomitant, girf::GradientModel},
        seq::{self, RfUse},
        signal,
        tissue::Tissue,
        trajectory::Acquisition,
    };

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let girf_7t: GradientModel = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/hardware/girf_7t_assumed.json")).unwrap(),
    )
    .unwrap();
    let conc3 = Concomitant::new(3.0, 0.5).unwrap();

    // 1. Asymmetric spin echo along z: `signal` and `compartment` agree at (0,0,0) and (80,0,0) mm.
    let mut b = common::Builder::new();
    b.0.definitions.insert("VoxelSize".into(), "0.002 0.002 0.002".into());
    let a1 = 0.015_f64;
    let a2 = a1 * 8.2 / 3.75;
    let asym = b
        .rf_event(vlab::pulse::block(1e-4, 90.0), 0.0, RfUse::Excitation)
        .grad_wave(8.4e-3, 2, vec![(0.0, 0.0), (2e-4, a1), (8.2e-3, a1), (8.4e-3, 0.0)])
        .rf_event(
            {
                let mut r = vlab::pulse::block(1e-4, 180.0);
                r.b1 = vec![(0.0, r.b1[0].0)];
                r
            },
            0.0,
            RfUse::Refocusing,
        )
        .grad_wave(4.0e-3, 2, vec![(0.0, 0.0), (2.5e-4, a2), (3.75e-3, a2), (4.0e-3, 0.0)])
        .read()
        .finish();

    // GIRF applies cleanly to `signal::Program`.
    let asym_girf = girf_7t.apply(&asym).unwrap();
    let prog_g = signal::Program::new(&asym_girf).unwrap();
    let water = Tissue::water(1.0, 10.0, 10.0, 10.0);
    let res_g = signal::simulate(
        &prog_g,
        &water.pools,
        &signal::Settings { cycles: Some(1), ..Default::default() },
    )
    .unwrap();
    assert_eq!(res_g.transverse.len(), 1);

    let comp_model: VoxelModel = serde_json::from_value(serde_json::json!({
        "name": "water", "m0": 1.0,
        "water": [{"name": "free", "fraction": 1.0, "t1": 10.0, "t2": 10.0, "t2star": 10.0}]
    }))
    .unwrap();
    let hw = HardwareContext { concomitant: Some(conc3), ..Default::default() };
    let eval_pair = |pos: [f64; 3]| {
        let local_seq = hw.apply_at_voxel(&asym, pos, true, Some(1)).unwrap();
        let prof = signal::profile::Profile::new(&local_seq, 10.0, 10.0, true).unwrap();
        let s = prof.field(1.0, 0.0).unwrap().at(pos).unwrap().signal[0];
        let exp = compartment::Experiment::at_places(&local_seq, vec![pos]).unwrap();
        let c = exp.prepare(&comp_model, 1.0).unwrap().at(0.0, Some(1), true).unwrap().places[0][0];
        (s, c)
    };
    let (s0, c0) = eval_pair([0.0, 0.0, 0.0]);
    let (s80, c80) = eval_pair([0.08, 0.0, 0.0]);
    assert!((s0.0 - c0.0).hypot(s0.1 - c0.1) < 1e-4);
    assert!((s80.0 - c80.0).hypot(s80.1 - c80.1) < 1e-4);
    assert!(s80.0.hypot(s80.1) < s0.0.hypot(s0.1));
    let dphi = (s80.1 * s0.0 - s80.0 * s0.1).atan2(s80.0 * s0.0 + s80.1 * s0.1);
    assert!(dphi.abs() > 0.05);

    // 2. Multi-shot trajectory concomitant resets Maxwell phase on each excitation.
    let g_hz = 0.02 * vlab::GAMMA_HZ_PER_T;
    let mshot_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 200 0 1 0 0 1 0\n3 10 1 0 0 0 0 0\n4 200 0 1 0 0 1 0\n\
         [RF]\n1 2500 1 0 2 50 0 0 0 0 0 e\n\
         [TRAP]\n1 {g_hz:.6} 200 1600 200 0\n\
         [ADC]\n1 10 200000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n10\n"
    );
    let mut acq_ms: Acquisition = serde_json::from_value(serde_json::json!({
        "xyz_m": [[0.0, 0.0, 0.08]],
        "receive": [[[1.0, 0.0]]],
        "b0_hz": [0.0],
        "r2star_per_s": [0.0],
        "shot_images": [[[1.0, 0.0]], [[1.0, 0.0]]]
    }))
    .unwrap();
    let tissues = vlab::tissue::load(root.join("data/brain_7t.csv").as_path()).unwrap();
    acq_ms.use_pulseq_with_hardware(&mshot_text, 3.0, None, Some(conc3)).unwrap();
    let out_ms = acq_ms.sample(&tissues, false).unwrap();
    for i in 0..10 {
        let a = out_ms.samples[i][0];
        let b = out_ms.samples[i + 10][0];
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-12);
    }

    // 3. `sequence_chain` exact analytical Bernstein Maxwell phase + uniform B0 eddy shift.
    let gz_hz = 0.03 * vlab::GAMMA_HZ_PER_T;
    let chain_seq = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 440 0 0 0 1 0 0\n3 440 0 0 0 2 0 0\n4 10 0 0 0 0 1 0\n\
         [RF]\n1 2500 1 0 2 50 0 0 0 0 0 e\n\
         [TRAP]\n1 {gz_hz:.6} 200 4000 200 0\n2 -{gz_hz:.6} 200 4000 200 0\n\
         [ADC]\n1 1 100000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n10\n"
    );
    let tx_one: Vec<[f64; 2]> =
        std::iter::once([1.0, 0.0]).chain(std::iter::repeat_n([0.0, 0.0], 7)).collect();
    let chain_acq: Acquisition = serde_json::from_value(serde_json::json!({
        "xyz_m": [[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]],
        "receive": [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]],
        "b0_hz": [0.0, 0.0],
        "r2star_per_s": [0.0, 0.0],
        "sequence_chain": {"tissues": ["GM"], "hz_per_volt": [&tx_one, &tx_one], "volts_per_hz": 1.0, "dummies": 0}
    }))
    .unwrap();
    let (_, o0) = chain_acq.run_chain(&chain_seq, 3.0, &tissues).unwrap();
    let (_, omw) =
        chain_acq.run_chain_with_hardware(&chain_seq, 3.0, &tissues, None, Some(conc3)).unwrap();
    let s0_0 = o0.samples[0][0];
    let s0_1 = o0.samples[0][1];
    let sm_0 = omw.samples[0][0];
    let sm_1 = omw.samples[0][1];
    assert!((sm_0[0] - s0_0[0]).hypot(sm_0[1] - s0_0[1]) < 1e-12);
    let parsed_c = seq::parse(&chain_seq, 3.0).unwrap();
    let amp = parsed_c.gradients[0][1].1;
    let int_g2 = 2.0 * amp * amp * (0.004 + 2.0 * 2e-4 / 3.0);
    let expected_phase =
        -std::f64::consts::TAU * vlab::GAMMA_HZ_PER_T * (int_g2 * 0.08 * 0.08 / (8.0 * 3.0));
    let got_dphi =
        (sm_1[1] * s0_1[0] - sm_1[0] * s0_1[1]).atan2(sm_1[0] * s0_1[0] + sm_1[1] * s0_1[1]);
    let diff_phase = (got_dphi - expected_phase).sin().atan2((got_dphi - expected_phase).cos());
    assert!(diff_phase.abs() < 1e-5, "got {got_dphi} vs {expected_phase}");

    let b0_girf: GradientModel = serde_json::from_value(serde_json::json!({
        "name": "b0 eddy", "source": "test", "model": "parametric",
        "eddy_b0": [{"from_axis": 2, "hz_per_t_per_m": 800.0, "tau_s": 0.005}]
    }))
    .unwrap();
    let (_, og) =
        chain_acq.run_chain_with_hardware(&chain_seq, 3.0, &tissues, Some(&b0_girf), None).unwrap();
    let dphi_0 = (og.samples[0][0][1] * s0_0[0] - og.samples[0][0][0] * s0_0[1])
        .atan2(og.samples[0][0][0] * s0_0[0] + og.samples[0][0][1] * s0_0[1]);
    let dphi_1 = (og.samples[0][1][1] * s0_1[0] - og.samples[0][1][0] * s0_1[1])
        .atan2(og.samples[0][1][0] * s0_1[0] + og.samples[0][1][1] * s0_1[1]);
    assert!(dphi_0.abs() > 0.05 && (dphi_0 - dphi_1).abs() < 1e-9);
}
