//! Verification and adversarial tests for Milestone 3:
//! - GIRF block-waveform deduplication, parallel tabulated FFT, smooth roll-off above f_max
//! - Fast Cholesky + parallel VOP PSD validation (and exact rejection of non-PSD matrices)
//! - O(N log N) FFT IEC PNS, 3-axis vector PNS, SAFE 3-filter PNS, and concomitant Maxwell
//!   reverse-mode adjoints verified against central finite differences (< 1e-7)

use std::f64::consts::TAU;
use vlab::{
    autodiff::{
        PnsConstraint, concomitant_penalty_and_grad, pns_penalty_and_grad,
        safe_pns_penalty_and_grad, vector_pns_penalty_and_grad,
    },
    hardware::{
        concomitant::Concomitant,
        girf::{GradientModel, GradientModelKind},
        pns::SafeAxis,
        vop::VopModel,
    },
    seq::{Block, Sequence},
};

#[test]
fn fft_pns_matches_finite_differences_for_long_waveform() {
    // 700 > PNS_FFT_THRESHOLD (512), exercising the exact O(N log N) FFT forward & adjoint.
    let n = 700;
    let dt = 10e-6;
    let pns = PnsConstraint {
        chronaxie_s: 360e-6,
        s_min_t_m_s: 20.0,
        limit_fraction: 0.25,
        weight: 100.0,
    };
    let g: Vec<f64> = (0..n).map(|k| 0.035 * (TAU * 500.0 * k as f64 * dt).sin()).collect();
    let (loss, grad) = pns_penalty_and_grad(&pns, &g, dt).unwrap();
    assert!(loss > 0.0, "expected active PNS penalty");

    let eps = 1e-7;
    for &idx in &[0usize, 17, 150, 350, 512, 699] {
        let mut gp = g.clone();
        let mut gm = g.clone();
        gp[idx] += eps;
        gm[idx] -= eps;
        let lp = pns_penalty_and_grad(&pns, &gp, dt).unwrap().0;
        let lm = pns_penalty_and_grad(&pns, &gm, dt).unwrap().0;
        let fd = (lp - lm) / (2.0 * eps);
        let rel = (grad[idx] - fd).abs() / fd.abs().max(1.0);
        assert!(rel < 1e-7, "FFT PNS idx {idx}: ana={} fd={} rel={rel:.2e}", grad[idx], fd);
    }
}

#[test]
fn vector_pns_safe_pns_and_concomitant_match_finite_differences() {
    let n = 80;
    let dt = 20e-6;
    let g: Vec<[f64; 3]> = (0..n)
        .map(|k| {
            let t = k as f64 * dt;
            [
                0.030 * (TAU * 420.0 * t + 0.3).sin(),
                0.025 * (TAU * 310.0 * t + 1.1).cos(),
                0.028 * (TAU * 250.0 * t - 0.5).sin(),
            ]
        })
        .collect();

    // 1. 3-axis Euclidean vector IEC PNS
    let iec_axes = [
        PnsConstraint { chronaxie_s: 360e-6, s_min_t_m_s: 25.0, limit_fraction: 0.1, weight: 1.0 },
        PnsConstraint { chronaxie_s: 360e-6, s_min_t_m_s: 20.0, limit_fraction: 0.1, weight: 1.0 },
        PnsConstraint { chronaxie_s: 400e-6, s_min_t_m_s: 30.0, limit_fraction: 0.1, weight: 1.0 },
    ];
    let (v_loss, v_grad) = vector_pns_penalty_and_grad(&iec_axes, 0.2, 50.0, &g, dt).unwrap();
    assert!(v_loss > 0.0);

    // 2. 3-axis SAFE 3-filter PNS
    let safe_axes = [
        SafeAxis { tau_s: [0.2e-3, 1.0e-3, 10.0e-3], a: [0.25, 0.55, 0.20], g_scale: 25.0 },
        SafeAxis { tau_s: [0.2e-3, 1.0e-3, 12.0e-3], a: [0.30, 0.50, 0.20], g_scale: 20.0 },
        SafeAxis { tau_s: [0.3e-3, 1.5e-3, 15.0e-3], a: [0.20, 0.60, 0.20], g_scale: 30.0 },
    ];
    let (s_loss, s_grad) = safe_pns_penalty_and_grad(&safe_axes, 0.15, 50.0, &g, dt).unwrap();
    assert!(s_loss > 0.0);

    // 3. Concomitant Maxwell field phase penalty
    let conc = Concomitant::new(7.0, 0.5).unwrap();
    let r_m = [0.06, -0.04, 0.08];
    let (c_loss, c_grad) = concomitant_penalty_and_grad(conc, r_m, 10.0, &g, dt).unwrap();
    assert!(c_loss > 0.0);

    let eps = 1e-7;
    for &idx in &[0usize, 13, 39, 79] {
        for axis in 0..3 {
            let mut gp = g.clone();
            let mut gm = g.clone();
            gp[idx][axis] += eps;
            gm[idx][axis] -= eps;

            let v_fd = (vector_pns_penalty_and_grad(&iec_axes, 0.2, 50.0, &gp, dt).unwrap().0
                - vector_pns_penalty_and_grad(&iec_axes, 0.2, 50.0, &gm, dt).unwrap().0)
                / (2.0 * eps);
            let v_rel = (v_grad[idx][axis] - v_fd).abs() / v_fd.abs().max(1.0);
            assert!(v_rel < 1e-7, "vector PNS [{idx}][{axis}]: rel={v_rel:.2e}");

            let s_fd = (safe_pns_penalty_and_grad(&safe_axes, 0.15, 50.0, &gp, dt).unwrap().0
                - safe_pns_penalty_and_grad(&safe_axes, 0.15, 50.0, &gm, dt).unwrap().0)
                / (2.0 * eps);
            let s_rel = (s_grad[idx][axis] - s_fd).abs() / s_fd.abs().max(1.0);
            assert!(s_rel < 1e-7, "SAFE PNS [{idx}][{axis}]: rel={s_rel:.2e}");

            let c_fd = (concomitant_penalty_and_grad(conc, r_m, 10.0, &gp, dt).unwrap().0
                - concomitant_penalty_and_grad(conc, r_m, 10.0, &gm, dt).unwrap().0)
                / (2.0 * eps);
            let c_rel = (c_grad[idx][axis] - c_fd).abs() / c_fd.abs().max(1.0);
            assert!(c_rel < 1e-7, "concomitant [{idx}][{axis}]: rel={c_rel:.2e}");
        }
    }
}

#[test]
fn girf_deduplicates_identical_distorted_blocks() {
    let trap = vec![(0.0, 0.0), (1e-4, 0.02), (9e-4, 0.02), (1e-3, 0.0)];
    let n_reps = 20;
    let seq = Sequence {
        version: (1, 5, 0),
        definitions: [("GradientRasterTime".into(), "1e-5".into())].into_iter().collect(),
        blocks: (0..n_reps)
            .map(|_| Block {
                duration: 2e-3,
                rf: None,
                gradients: [Some(0), None, None],
                adc: None,
            })
            .collect(),
        rf: Vec::new(),
        rf_numbers: Vec::new(),
        gradients: vec![trap],
        ..Sequence::default()
    };
    // Pure scale + delay parametric model yields identical distorted waveforms across all 20 blocks.
    let model = GradientModel {
        name: "gain".into(),
        source: "test".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [0.98, 1.0, 1.0],
            delay_s: [0.0; 3],
            lowpass_hz: [None; 3],
            eddy_linear: Vec::new(),
            eddy_b0: Vec::new(),
        },
    };
    let out = model.apply(&seq).unwrap();
    assert_eq!(out.gradients.len(), 1, "20 identical distorted blocks should intern to 1 waveform");
}

#[test]
fn parallel_cholesky_vop_validation_accepts_psd_and_rejects_indefinite() {
    let psd = |diag: f64| vec![vec![[diag, 0.0], [0.2, 0.1]], vec![[0.2, -0.1], [diag, 0.0]]];
    // 24 VOPs triggers the Rayon parallel validation path (>= 16).
    let model = VopModel {
        name: "many-vops".into(),
        source: "test".into(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: Some(0.1),
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: psd(1.0),
        vops: (0..24).map(|k| psd(1.0 + 0.05 * k as f64)).collect(),
        ..VopModel::default()
    };
    assert!(model.validate().is_ok());

    let mut bad = model;
    // Negative eigenvalue (-0.5) on VOP #19 must be caught and reported.
    bad.vops[19] = vec![vec![[0.5, 0.0], [1.0, 0.0]], vec![[1.0, 0.0], [0.5, 0.0]]];
    let err = bad.validate().unwrap_err().to_string();
    assert!(err.contains("positive semidefinite"), "unexpected error: {err}");
}
