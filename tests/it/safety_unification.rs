//! Integration tests for Milestone 4: unified safety screening, acoustic/thermal checks,
//! synthetic VOP evidence & default weights, field-strength-aware coil validation,
//! GIRF screening in `vlab check`, `acquisition::System::from_girf`, and 3T hardware profiles.

use crate::common;

use vlab::{
    acquisition,
    hardware::{
        girf::{B0Eddy, GradientModel, GradientModelKind, LinearEddy},
        pns::{PnsKind, PnsModel, SafeAxis},
        vop::{BlockDrive, VopModel},
    },
    pulse::Rf,
    safety::{
        self, Coil, Scanner, Verdict,
        local::Evidence,
        nerves::{Axis, ForbiddenBand, GradientSystem, acoustic_bands},
    },
    seq::{RfEvent, RfUse, Sequence},
};

fn make_seq(duration: f64, wave: Vec<(f64, f64)>, axis: usize) -> Sequence {
    common::Builder::new().grad_wave(duration, axis, wave).finish()
}

fn coil_7t() -> Coil {
    Coil {
        name: "Nova 7T".into(),
        source: "test".into(),
        sar_factor: Some(2.5),
        transmit_channels: Some(1),
        ..Coil::default()
    }
}

#[test]
fn acoustic_forbidden_bands_match_parseval_exact_rms_for_pure_sine() {
    // Pure 800 Hz sine wave of amplitude A = 10 mT/m over 10 ms (exactly 8 cycles).
    // Exact RMS = A / sqrt(2) = 7.0710678 mT/m.
    let dur = 0.010;
    let freq = 800.0;
    let amp = 0.010; // 10 mT/m
    let n = 400; // 25 us step -> Nyquist 20 kHz
    let wave: Vec<(f64, f64)> = (0..=n)
        .map(|i| {
            let t = dur * i as f64 / n as f64;
            (t, amp * (2.0 * std::f64::consts::PI * freq * t).sin())
        })
        .collect();
    let seq = make_seq(dur, wave, 1);

    let bands = [
        ForbiddenBand { low_hz: 700.0, high_hz: 900.0, max_rms_mt_per_m: 6.0 },
        ForbiddenBand { low_hz: 1200.0, high_hz: 1500.0, max_rms_mt_per_m: 1.0 },
    ];
    let reports = acoustic_bands(&seq, &bands).unwrap();
    assert_eq!(reports.len(), 2);

    let expected_rms = 10.0 / 2.0_f64.sqrt();
    // In-band RMS must match A/sqrt(2) tightly and exceed the 6 mT/m limit.
    assert!(
        (reports[0].axis_rms_mt_per_m[1] - expected_rms).abs() < 0.05,
        "in-band RMS = {}, expected {expected_rms}",
        reports[0].axis_rms_mt_per_m[1]
    );
    assert!(reports[0].exceeded);
    assert!(reports[0].axis_rms_mt_per_m[0] < 1e-12);

    // Out-of-band RMS must be negligible and pass.
    assert!(reports[1].worst_rms_mt_per_m < 0.05);
    assert!(!reports[1].exceeded);

    // Full safety::check_with must reject via forbidden band.
    let ax = Axis {
        slew_min_t_per_m_per_s: Some(1e4),
        chronaxie_us: Some(360.0),
        gradient_mt_per_m: Some(40.0),
        slew_t_per_m_per_s: Some(200.0),
        ..Axis::default()
    };
    let gs = GradientSystem {
        name: "acoustic test".into(),
        source: "test".into(),
        x: ax,
        y: ax,
        z: ax,
        forbidden_bands: bands.to_vec(),
        ..GradientSystem::default()
    };
    let rep = safety::check_with(
        &seq,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep.verdict, Verdict::Rejected);
    assert!(rep.reasons.iter().any(|r| r.contains("acoustic resonance band")));
    assert_eq!(rep.acoustic_bands.as_ref().unwrap().len(), 2);
}

#[test]
fn thermal_rms_window_catches_burst_within_long_cycle() {
    // 20 s cycle with a 1 s burst at 30 mT/m followed by 19 s idle.
    // Cycle-average RMS = 30 * sqrt(1/20) = 6.71 mT/m (passes 15 mT/m cycle limit),
    // but 2 s sliding-window RMS = 30 * sqrt(1/2) = 21.21 mT/m (exceeds 15 mT/m limit!).
    let seq = common::Builder::new()
        .grad_wave(1.0, 0, vec![(0.0, 0.0), (1e-3, 0.030), (0.999, 0.030), (1.0, 0.0)])
        .wait(19.0)
        .finish();
    let ax = Axis {
        slew_min_t_per_m_per_s: Some(1e4),
        chronaxie_us: Some(360.0),
        gradient_mt_per_m: Some(45.0),
        slew_t_per_m_per_s: Some(200.0),
        gradient_rms_mt_per_m: Some(15.0),
        ..Axis::default()
    };
    let mut gs = GradientSystem {
        name: "thermal".into(),
        source: "test".into(),
        x: ax,
        y: ax,
        z: ax,
        ..GradientSystem::default()
    };
    // Without rms_window_s, cycle RMS (6.71 mT/m) passes.
    let ok = safety::check_with(
        &seq,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(ok.verdict, Verdict::NotRejected, "reasons: {:?}", ok.reasons);

    // With 2 s sliding window, window RMS (~21.2 mT/m) exceeds 15 mT/m and rejects.
    gs.rms_window_s = Some(2.0);
    let bad = safety::check_with(
        &seq,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(bad.verdict, Verdict::Rejected);
    let win_rms = bad.duty.as_ref().unwrap().gradient_rms_window_mt_per_m.unwrap()[0];
    assert!((win_rms - 30.0 / 2.0_f64.sqrt()).abs() < 0.2, "window RMS = {win_rms}");
}

#[test]
fn combined_gradients_and_safe_pns_skip_builtin_nerves_and_apply_safe() {
    // Gradient system WITHOUT built-in PNS thresholds (would normally yield NotAssessed),
    // paired with skip_builtin_nerves=true + external SAFE PNS model.
    let seq_mild = make_seq(0.05, vec![(0.0, 0.0), (5e-4, 0.010), (2e-3, 0.010), (2.5e-3, 0.0)], 2);
    let seq_steep =
        make_seq(0.05, vec![(0.0, 0.0), (5e-4, 0.030), (2e-3, 0.030), (2.5e-3, 0.0)], 2);
    let ax =
        Axis { gradient_mt_per_m: Some(45.0), slew_t_per_m_per_s: Some(200.0), ..Axis::default() };
    let gs = GradientSystem {
        name: "no-builtin-pns".into(),
        source: "test".into(),
        x: ax,
        y: ax,
        z: ax,
        ..GradientSystem::default()
    };
    let rep_no_skip = safety::check_with(
        &seq_mild,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), skip_builtin_nerves: false, ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_no_skip.verdict, Verdict::NotAssessed);

    let rep_skip = safety::check_with(
        &seq_mild,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), skip_builtin_nerves: true, ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_skip.verdict, Verdict::NotRejected);
    assert!(rep_skip.nerves.is_none());

    let safe_axis =
        SafeAxis { tau_s: [0.2e-3, 12.0e-3, 0.5e-3], a: [0.4, 0.1, 0.5], g_scale: 50.0 };
    let safe = PnsModel {
        name: "SAFE test".into(),
        source: "test".into(),
        limit_percent: 80.0,
        population_cv: None,
        kind: PnsKind::Safe { axes: [safe_axis; 3] },
    };
    let ext_ok = safety::extend(rep_skip, &seq_mild, &coil_7t(), Some(&safe), None, None).unwrap();
    assert!(ext_ok.pns.is_some());
    assert_eq!(ext_ok.verdict, Verdict::NotRejected);

    let rep_steep = safety::check_with(
        &seq_steep,
        &coil_7t(),
        &Scanner { gradients: Some(&gs), skip_builtin_nerves: true, ..Scanner::default() },
    )
    .unwrap();
    let ext_bad =
        safety::extend(rep_steep, &seq_steep, &coil_7t(), Some(&safe), None, None).unwrap();
    assert_eq!(ext_bad.verdict, Verdict::Rejected);
}

#[test]
fn synthetic_vop_never_clears_and_default_weights_apply_to_unshimmed_seq() {
    let q = vec![vec![[1e-6, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1e-6, 0.0]]];
    let vop = VopModel {
        name: "synthetic 2ch".into(),
        source: "test".into(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: Some(0.01),
        max_channel_volts: None,
        max_ut_per_volt: None,
        q_head: q.clone(),
        vops: vec![q],
        evidence: Some(Evidence::Synthetic),
        default_weights: Some(vec![[1.0, 0.0], [0.0, 1.0]]),
        ..VopModel::default()
    };
    vop.validate().unwrap();

    // Non-pTx Pulseq text with a single RF pulse: default_weights should build 2-channel drives.
    let text = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
[BLOCKS]
1 100 1 0 0 0 0 0
[RF]
1 100 1 2 0 0 0 0
[SHAPES]
shape_id 1
num_samples 10
1
0
0
7
shape_id 2
num_samples 10
0
0
8
";
    let (seq, drives) =
        vlab::seq::ptx::cycle_drives_with_defaults(text, 7.0, 2, vop.default_weights.as_deref())
            .unwrap();
    assert_eq!(drives.len(), 1);
    assert_eq!(drives[0].channels, 2);
    // Channel 0 has real drive, channel 1 has imaginary drive (from [1,0] and [0,1]).
    assert!(drives[0].hz[0][0].abs() > 50.0);
    assert!(drives[0].hz[1][1].abs() > 50.0);

    // Screening with Evidence::Synthetic must NOT return NotRejected.
    let coil2 = Coil { transmit_channels: Some(2), sar_factor: Some(2.5), ..Coil::default() };
    let base = safety::check(&seq, &coil2);
    let rep = safety::extend(base, &seq, &coil2, None, Some((&vop, &drives, None)), None).unwrap();
    assert_eq!(rep.verdict, Verdict::NotAssessed);
    assert!(rep.reasons.iter().any(|r| r.contains("synthetic")));

    // Invalid default_weights length must fail validation.
    let mut bad = vop;
    bad.default_weights = Some(vec![[1.0, 0.0]]);
    assert!(bad.validate().is_err());
}

#[test]
fn coil_field_strength_allows_3t_sar_factor_and_rejects_field_mismatch() {
    let coil_3t: Coil =
        serde_json::from_str(&std::fs::read_to_string("data/hardware/coil_3t_head.json").unwrap())
            .unwrap();
    let grad_3t: GradientSystem = serde_json::from_str(
        &std::fs::read_to_string("data/hardware/gradients_3t_clinical.json").unwrap(),
    )
    .unwrap();
    assert_eq!(coil_3t.field_t, Some(3.0));
    assert_eq!(grad_3t.rms_window_s, Some(60.0));
    assert_eq!(grad_3t.forbidden_bands.len(), 2);

    // Small 3T sequence: safe on 3T coil + 3T gradients at 3T.
    let mut seq = make_seq(0.05, vec![(0.0, 0.0), (5e-4, 0.015), (2e-3, 0.015), (2.5e-3, 0.0)], 0);
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt: 1e-5, b1: vec![(5e-6, 0.0); 50] },
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.blocks[0].rf = Some(0);

    let ok_3t = safety::check_with(
        &seq,
        &coil_3t,
        &Scanner { gradients: Some(&grad_3t), field_t: Some(3.0), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(ok_3t.verdict, Verdict::NotRejected, "reasons: {:?}", ok_3t.reasons);

    // Screening the 3T coil at 7T must yield NotAssessed due to field mismatch.
    let mismatch = safety::check_with(
        &seq,
        &coil_3t,
        &Scanner { gradients: Some(&grad_3t), field_t: Some(7.0), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(mismatch.verdict, Verdict::NotAssessed);
    assert!(
        mismatch.reasons.iter().any(|r| r.contains("coil file is for")),
        "reasons: {:?}",
        mismatch.reasons
    );

    // Without field_t (default 7T), a low 0.45 SAR factor still cannot clear 7T human screening.
    let mut no_field = coil_3t;
    no_field.field_t = None;
    let rep_7t = safety::check(&seq, &no_field);
    assert_eq!(rep_7t.verdict, Verdict::NotAssessed);
}

#[test]
fn acquisition_system_from_girf_preserves_eddy_sign_and_rejects_cross_terms() {
    let model = GradientModel {
        name: "param".into(),
        source: "test".into(),
        raster_s: None,
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0; 3],
            delay_s: [0.0; 3],
            lowpass_hz: [Some(19_000.0); 3],
            eddy_linear: vec![LinearEddy {
                from_axis: 2,
                to_axis: 2,
                amplitude: 0.02,
                tau_s: 0.005,
            }],
            eddy_b0: vec![B0Eddy { from_axis: 2, hz_per_t_per_m: 150.0, tau_s: 0.01 }],
        },
    };
    let sys = acquisition::System::from_girf(&model).unwrap();
    assert_eq!(sys.linear[2].len(), 1);
    assert!((sys.linear[2][0].amplitude + 0.02).abs() < 1e-15);
    assert!((sys.linear[2][0].tau_s - 0.005).abs() < 1e-15);
    assert_eq!(sys.b0[2].len(), 1);
    assert!((sys.b0[2][0].amplitude - 150.0).abs() < 1e-15);

    // Cross-axis eddy terms must be cleanly rejected instead of silently dropped.
    let cross = GradientModel {
        name: "cross".into(),
        source: "test".into(),
        raster_s: None,
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0; 3],
            delay_s: [0.0; 3],
            lowpass_hz: [Some(19_000.0); 3],
            eddy_linear: vec![LinearEddy {
                from_axis: 0,
                to_axis: 2,
                amplitude: 0.01,
                tau_s: 0.005,
            }],
            eddy_b0: Vec::new(),
        },
    };
    assert!(acquisition::System::from_girf(&cross).is_err());

    let _d = BlockDrive { block_start_s: 0.0, delay_s: 0.0, dt_s: 1e-5, channels: 1, hz: vec![] };
}

#[test]
fn open_7t_8ch_em_vops_and_impulse_pns_validate_in_safety_check() {
    use vlab::hardware::pns::PnsModel;

    let vop: VopModel = serde_json::from_str(
        &std::fs::read_to_string("data/hardware/vops_7t_head_8ch_em.json").unwrap(),
    )
    .unwrap();
    assert_eq!(vop.channels, 8);
    assert!(vop.vops.len() >= 10);
    assert_eq!(vop.evidence, Some(Evidence::FieldModel));
    vop.validate().unwrap();

    let pns: PnsModel = serde_json::from_str(
        &std::fs::read_to_string("data/hardware/pns_impulse_7t_head.json").unwrap(),
    )
    .unwrap();
    pns.validate().unwrap();

    // Gentle 7T sequence with 8-channel CP-mode RF drive (1 uT -> constructive bound ~12.4 uT <= 20 uT).
    let mut seq = make_seq(0.10, vec![(0.0, 0.0), (5e-4, 0.015), (2e-3, 0.015), (2.5e-3, 0.0)], 0);
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt: 1e-5, b1: vec![(1e-6, 0.0); 50] },
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.blocks[0].rf = Some(0);

    let coil8 = Coil {
        transmit_channels: Some(8),
        sar_factor: Some(2.5),
        field_t: Some(7.0),
        ..Coil::default()
    };
    let w_cp = vop.default_weights.clone().unwrap();
    let make_drives = |b1_t: f64| {
        let b1_hz = b1_t * vlab::GAMMA_HZ_PER_T;
        let mut hz = Vec::with_capacity(50 * 8);
        for _ in 0..50 {
            for &[re, im] in &w_cp {
                hz.push([b1_hz * re, b1_hz * im]);
            }
        }
        vec![BlockDrive { block_start_s: 0.0, delay_s: 0.0, dt_s: 1e-5, channels: 8, hz }]
    };

    let base = safety::check(&seq, &coil8);
    let rep = safety::extend(
        base,
        &seq,
        &coil8,
        Some(&pns),
        Some((&vop, &make_drives(1e-6), None)),
        None,
    )
    .unwrap();
    assert_eq!(rep.verdict, Verdict::NotRejected, "reasons: {:?}", rep.reasons);
    let ptx = rep.ptx_sar.expect("ptx_sar report");
    assert_eq!(ptx.channels, 8);
    assert!(ptx.local_10g_windows[1].sar_w_per_kg > ptx.head_windows[1].sar_w_per_kg);
    assert!(ptx.b1_peak_bound_ut.is_some());
    assert!(rep.pns.is_some());

    // Higher drive (2 uT per CP mode -> constructive peak bound ~24.8 uT > 20 uT) must be rejected.
    let base_hi = safety::check(&seq, &coil8);
    let rep_hi = safety::extend(
        base_hi,
        &seq,
        &coil8,
        Some(&pns),
        Some((&vop, &make_drives(2e-6), None)),
        None,
    )
    .unwrap();
    assert_eq!(rep_hi.verdict, Verdict::Rejected);
}

#[test]
fn x_nuclei_coil_and_vop_mismatch_refused_and_peak_b1_uses_target_gamma() {
    use vlab::Nucleus;
    use vlab::hardware::concomitant::Concomitant;

    // 7T Na-23 sequence (1 ms 250 Hz block RF = 90 deg for Na-23 -> 22.18 uT).
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
[BLOCKS]
1 100 1 0 0 0 0 0
[RF]
1 10 1 2 0 50 0 0 0 0 0 e
[SHAPES]
shape_id 1
num_samples 10
1
0
0
7
shape_id 2
num_samples 10
0
0
8
";
    let seq_na = vlab::seq::parse_for_nucleus(seq_text, 7.0, Nucleus::Na23).unwrap();
    assert_eq!(seq_na.nucleus, Nucleus::Na23);

    // 1H coil must NOT clear an X-nucleus sequence (returns NotAssessed).
    let mut coil_h1 = coil_7t();
    coil_h1.b1_peak_max_ut = Some(30.0);
    coil_h1.preclinical = true;
    let rep_mismatch = safety::check(&seq_na, &coil_h1);
    assert_eq!(rep_mismatch.verdict, Verdict::NotAssessed);
    assert!(rep_mismatch.reasons.iter().any(|r| r.contains("na23")));

    // VOP evaluate_cycle_for_nucleus must convert Hz -> uT using target gamma (3.78x higher for Na23).
    let q = vec![vec![[1e-6, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1e-6, 0.0]]];
    let vop = VopModel {
        name: "2ch".into(),
        source: "test".into(),
        channels: 2,
        safety_factor: 1.4,
        head_safety_factor: Some(1.0),
        volts_per_hz: Some(0.01),
        q_head: q.clone(),
        vops: vec![q],
        evidence: Some(Evidence::UniformSphere),
        ..VopModel::default()
    };
    let drive = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s: 1e-3,
        channels: 2,
        hz: vec![[250.0, 0.0], [0.0, 0.0]],
    };
    let rep_h1 = vop
        .evaluate_cycle_for_nucleus(0.1, std::slice::from_ref(&drive), None, Nucleus::H1)
        .unwrap();
    let rep_na = vop
        .evaluate_cycle_for_nucleus(0.1, std::slice::from_ref(&drive), None, Nucleus::Na23)
        .unwrap();
    let gamma_ratio =
        Nucleus::H1.gamma_hz_per_t().unwrap() / Nucleus::Na23.gamma_hz_per_t().unwrap();
    assert!(
        (rep_na.peak_channel_b1_ut / rep_h1.peak_channel_b1_ut - gamma_ratio).abs() < 1e-12,
        "ratio = {}, expected {gamma_ratio}",
        rep_na.peak_channel_b1_ut / rep_h1.peak_channel_b1_ut
    );
    // head_safety_factor = 1.0 must NOT double-penalise q_head with the 1.4 local margin.
    assert!(
        (rep_h1.local_10g_windows[1].sar_w_per_kg / rep_h1.head_windows[1].sar_w_per_kg - 1.4)
            .abs()
            < 1e-12
    );

    // UniformSphere evidence must not silently clear as NotRejected.
    let coil2 = Coil {
        transmit_channels: Some(2),
        sar_factor: Some(2.5),
        nucleus: Some("h1".into()),
        ..Coil::default()
    };
    let seq_h1 = vlab::seq::parse(seq_text, 7.0).unwrap();
    let d1 = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s: 1e-3,
        channels: 2,
        hz: vec![[10.0, 0.0], [10.0, 0.0]],
    };
    let ext = safety::extend(
        safety::check(&seq_h1, &coil2),
        &seq_h1,
        &coil2,
        None,
        Some((&vop, &[d1], None)),
        None,
    )
    .unwrap();
    assert_eq!(ext.verdict, Verdict::NotAssessed);
    assert!(ext.reasons.iter().any(|r| r.contains("uniform sphere")));

    // Asymmetric concomitant head insert (z0 = 15 cm, Gx = 200 mT/m at 7T) produces ~2737 Hz
    // at isocentre (where symmetric z0 = 0 gave 0 Hz) and scales with seq.nucleus in analyze().
    let asym = Concomitant::asymmetric(7.0, 0.5, [0.15, 0.15]).unwrap();
    let f_iso = asym.freq_hz([0.2, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let expected_iso = (0.2 * 0.15_f64).powi(2) / 14.0 * vlab::GAMMA_HZ_PER_T;
    assert!((f_iso - expected_iso).abs() < 1e-9 && f_iso > 2700.0);

    let gseq_h1 = make_seq(0.002, vec![(0.0, 0.2), (0.002, 0.2)], 0);
    let mut gseq_na = gseq_h1.clone();
    gseq_na.nucleus = Nucleus::Na23;
    let r_h1 = asym.analyze(&gseq_h1, 0.08, 2e-3);
    let r_na = asym.analyze(&gseq_na, 0.08, 2e-3);
    assert!(r_h1.peak_freq_hz > f_iso);
    assert!((r_h1.peak_freq_hz / r_na.peak_freq_hz - gamma_ratio).abs() < 1e-10);
}

#[test]
fn tr_switch_dead_time_and_ringdown_violations_are_rejected_including_wrap_around() {
    use vlab::safety::{self, Coil, Verdict};
    // RF pulse in block 1 (delay=0, dur=100 us) immediately followed by ADC in block 2 (delay=0),
    // and then cycle wrap-around back to block 1 RF with only 10 us gap.
    let text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
RfDeadTime 100e-6
RfRingdownTime 30e-6
AdcDeadTime 20e-6
[BLOCKS]
1 10 1 0 0 0 0 0
2 20 0 0 0 0 1 0
[RF]
1 10 1 0 0 0 0 0 0 0 0 e
[ADC]
1 10 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 100
1
0
0
97
";
    let seq = vlab::seq::parse(text, 7.0).unwrap();
    let coil = Coil {
        sar_factor: Some(2.5),
        rf_dead_time_us: Some(100.0),
        rf_ringdown_time_us: Some(30.0),
        adc_dead_time_us: Some(20.0),
        ..Coil::default()
    };
    let rep = safety::check(&seq, &coil);
    assert_eq!(rep.verdict, Verdict::Rejected, "expected rejection, got {rep:?}");
    let joined = rep.reasons.join(" | ");
    assert!(joined.contains("dead"), "{joined}");
    assert!(joined.contains("ADC"), "{joined}");

    // With generous delays (RF center=50 us, delay=150 us, block 1 = 300 us -> 50 us ringdown,
    // ADC delay=50 us, block 2 = 300 us -> 150 us after 100 us ADC), all T/R switch checks pass.
    let ok_text = text
        .replace("1 10 1 0 0 0 0 0\n", "1 30 1 0 0 0 0 0\n")
        .replace("2 20 0 0 0 0 1 0\n", "2 30 0 0 0 0 1 0\n")
        .replace("1 10 1 0 0 0 0 0 0 0 0 e\n", "1 10 1 0 0 50 150 0 0 0 0 e\n")
        .replace("1 10 10000 0 0 0 0 0 0\n", "1 10 10000 50 0 0 0 0 0\n");
    let ok_seq = vlab::seq::parse(&ok_text, 7.0).unwrap();
    let ok_rep = safety::check(&ok_seq, &coil);
    assert_ne!(
        ok_rep.verdict,
        Verdict::Rejected,
        "clean T/R gaps should pass: {:?}",
        ok_rep.reasons
    );
}
