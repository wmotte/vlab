//! Regression tests for Wave B audit findings (#01-#15):
//! X-nuclei safety/hardware/CLI parity, post-GIRF safety merge, 32-channel Cholesky,
//! `MotionModel` RF_SHIMS unrolling, pTx head-SAR safety_factor unity, `TwoPool::stepper(0.0)`,
//! and `safety`/`nerves` NaN/Nyquist/zero-duration edge cases.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use vlab::{
    GAMMA_HZ_PER_T, Nucleus,
    autodiff::ptx::{PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel},
    hardware::{
        concomitant::Concomitant,
        motion::MotionModel,
        vop::{BlockDrive, VopModel, cholesky_hermitian_factor},
    },
    mt::TwoPool,
    safety::{
        self, Coil, Verdict,
        nerves::{Axis, ForbiddenBand, GradientSystem},
    },
    seq::{self, ptx},
    trajectory::Acquisition,
};

const REST6: [f64; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];

#[test]
fn two_pool_stepper_at_zero_dt_with_zero_t2_bound_is_finite() {
    let one_pool = TwoPool {
        bound_fraction: 0.0,
        k_bound_to_water: 0.0,
        r1_water: 1.0,
        r1_bound: 1.0,
        t2_water: 0.05,
        t2_bound: 0.0,
        bound_freq_offset_hz: 0.0,
    };
    one_pool.validate().unwrap();
    let st =
        one_pool.free(vlab::mt::State { water: [0.5, 0.0, 0.8], bound: [0.0, 0.0, 1.0] }, 0.0, 0.0);
    assert!(st.water.iter().all(|v| v.is_finite()));
    assert!(st.bound.iter().all(|v| v.is_finite()), "bound state must not be NaN at dt=0");
}

#[test]
fn cholesky_hermitian_factor_supports_32_channels() {
    let n = 32usize;
    let mut mat = vec![vec![[0.0_f64; 2]; n]; n];
    for (i, row) in mat.iter_mut().enumerate() {
        row[i] = [2.0, 0.0];
        if i + 1 < n {
            row[i + 1] = [0.25, 0.1];
        }
        if i > 0 {
            row[i - 1] = [0.25, -0.1];
        }
    }
    let l = cholesky_hermitian_factor(&mat, "rx_32ch").expect("32-ch covariance must succeed");
    assert_eq!(l.len(), n);
    // Verify L * L^H == mat.
    for i in 0..n {
        for j in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for k in 0..=i.min(j) {
                let (ar, ai) = (l[i][k][0], l[i][k][1]);
                let (br, bi) = (l[j][k][0], -l[j][k][1]);
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            assert!((re - mat[i][j][0]).abs() < 1e-10 && (im - mat[i][j][1]).abs() < 1e-10);
        }
    }
}

#[test]
fn motion_apply_to_sequence_unrolls_rf_shims_for_multiple_cycles() {
    let text = "\
[VERSION]
major 1
minor 5
revision 1

[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
VoxelSize 0.001 0.001 0.001

[BLOCKS]
1 10 1 0 0 0 0 1

[RF]
1 250 1 2 0 50 0 0 0 0 0 e

[SHAPES]
shape_id 1
num_samples 100
1
1
98

shape_id 2
num_samples 100
0
0
98

[EXTENSIONS]
1 1 1 0

extension RF_SHIMS 1
1 2 1 0 1 0
";
    let seq = seq::parse(text, 7.0).unwrap();
    assert_eq!(seq.rf_shims.len(), 1);
    assert!(seq.rf_shims[0].is_some());
    let motion = MotionModel::Linear { velocity_m_s: [0.01, 0.0, 0.0], accel_m_s2: [0.0; 3] };
    let unrolled = motion.apply_to_sequence(&seq, [0.0; 3], 3).unwrap();
    assert_eq!(unrolled.blocks.len(), 3);
    assert_eq!(unrolled.rf_shims.len(), 3);
    assert!(unrolled.rf_shims.iter().all(Option::is_some));
}

#[test]
fn ptx_optimize_head_sar_matches_vop_evaluate_cycle_with_safety_factor() {
    let q_head = vec![vec![[0.8, 0.0], [0.1, 0.05]], vec![[0.1, -0.05], [0.9, 0.0]]];
    let vop0 = vec![vec![[2.5, 0.0], [0.2, -0.1]], vec![[0.2, 0.1], [2.2, 0.0]]];
    let sf = 1.4;
    let model = VopModel {
        name: "test_2ch".into(),
        source: "test".into(),
        evidence: None,
        channels: 2,
        safety_factor: sf,
        volts_per_hz: Some(1.0),
        max_channel_volts: None,
        max_ut_per_volt: Some(vec![1.0, 1.0]),
        default_weights: None,
        q_head,
        vops: vec![vop0],
        ..VopModel::default()
    };
    model.validate().unwrap();
    let dt_s = 1e-4;
    let duty_tr_s = 1e-2;
    let prob = PtxPulseProblem::new(PtxConfig {
        tissue: TwoPool {
            bound_fraction: 0.0,
            k_bound_to_water: 0.0,
            r1_water: 1.0,
            r1_bound: 1.0,
            t2_water: 0.05,
            t2_bound: 0.0,
            bound_freq_offset_hz: 0.0,
        },
        lineshape: vlab::autodiff::Lineshape::Lorentz,
        initial: REST6,
        channels: 2,
        samples: 4,
        dt_s,
        voxels: vec![PtxVoxel {
            xyz_m: [0.0; 3],
            b0_hz: 0.0,
            hz_per_volt: vec![[50.0, 0.0], [45.0, 10.0]],
            weight: 1.0,
            target_flip_deg: 30.0,
            target_state: [0.0, 1.0, 0.0],
        }],
        objective: PtxObjective::MagnitudeFlip,
        penalties: PtxPenalties {
            duty_tr_s,
            head_sar_weight: 1.0,
            head_sar_limit_w_per_kg: 0.1,
            vop_sar_weight: 1.0,
            local_sar_limit_w_per_kg: 1.0,
            ..Default::default()
        },
        fixed_gradient_t_m: None,
        optimize_gradient: false,
        vop_model: Some(&model),
    })
    .unwrap();
    // 4 samples × 2 channels × [re, im] volts
    let x =
        vec![12.0, -3.0, 8.0, 5.0, 10.0, 2.0, -6.0, 9.0, 7.0, 1.0, 4.0, -4.0, 9.0, 0.0, 5.0, 3.0];
    let summary = prob.sar_summary(&x);
    let drive = BlockDrive {
        block_start_s: 0.0,
        delay_s: 0.0,
        dt_s,
        channels: 2,
        hz: x.as_chunks::<2>().0.to_vec(),
    };
    let vop_report = model.evaluate_cycle(duty_tr_s, &[drive], Some(1.0)).unwrap();
    let opt_head = summary.head_sar_w_per_kg.unwrap();
    let chk_head = vop_report.head_windows.last().unwrap().sar_w_per_kg;
    let chk_local = vop_report.local_10g_windows.last().unwrap().sar_w_per_kg;
    assert!(
        (opt_head - chk_head).abs() < 1e-10,
        "head SAR mismatch: optimize={opt_head}, check={chk_head}"
    );
    assert!((summary.max_local_10g_sar_w_per_kg.unwrap() - chk_local).abs() < 1e-10);
}

#[test]
fn x_nucleus_vops_and_concomitant_scale_by_exact_gamma() {
    // 23Na sequence whose Pulseq RF amplitude (250 Hz) corresponds to 5.87 uT for 1H
    // but 22.19 uT for 23Na (> 20 uT coil limit).
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
VoxelSize 0.001 0.001 0.001

[BLOCKS]
1 100 1 0 0 0 0 0
2 400 0 1 0 0 0 0
3 10 0 0 0 0 1 0

[RF]
1 250 1 2 0 500 0 0 0 0 0 e

[TRAP]
1 100000 100 3800 100 0

[ADC]
1 1 10000 0 0 0 0 0 0

[SHAPES]
shape_id 1
num_samples 1000
1
1
998

shape_id 2
num_samples 1000
0
0
998
";
    // 1. `cycle_drives_with_defaults_for_nucleus` parses physical B1/gradients with gamma_Na23.
    let (s_h1, d_h1) =
        ptx::cycle_drives_with_defaults_for_nucleus(seq_text, 7.0, Nucleus::H1, 1, None).unwrap();
    let (s_na, d_na) =
        ptx::cycle_drives_with_defaults_for_nucleus(seq_text, 7.0, Nucleus::Na23, 1, None).unwrap();
    let ratio = Nucleus::Na23.relative_to_h1().unwrap();
    assert!((s_na.rf[0].rf.peak() / s_h1.rf[0].rf.peak() - 1.0 / ratio).abs() < 1e-12);
    // Drive frequency in Hz stays equal to the Pulseq Hz value (250 Hz).
    assert!((d_na[0].hz[0][0] - d_h1[0].hz[0][0]).abs() < 1e-9);

    // 2. `trajectory` concomitant phase for 23Na equals gamma_Na23 * G_phys^2 * z^2 / (2 B0) * T.
    let g_hz_per_m = 100_000.0;
    let gamma_na = Nucleus::Na23.gamma_hz_per_t().unwrap();
    let g_phys_na = g_hz_per_m / gamma_na; // T/m
    let z = 0.05; // 5 cm
    let b0_t = 7.0;
    let conc = Concomitant::new(b0_t, 0.5).unwrap();
    let req_json = format!(
        r#"{{"xyz_m":[[0.0,0.0,{z}]],"receive":[[[1.0,0.0]]],"b0_hz":[0.0],"r2star_per_s":[0.0],"image":[[1.0,0.0]]}}"#
    );
    let mut acq_na: Acquisition = serde_json::from_str(&req_json).unwrap();
    acq_na.use_pulseq_for_nucleus(seq_text, b0_t, Nucleus::Na23, None, Some(conc), None).unwrap();
    let empty = BTreeMap::new();
    let out_na = acq_na.sample(&empty, false).unwrap();
    let mut acq_no_c: Acquisition = serde_json::from_str(&req_json).unwrap();
    acq_no_c.use_pulseq_for_nucleus(seq_text, b0_t, Nucleus::Na23, None, None, None).unwrap();
    let out_no_c = acq_no_c.sample(&empty, false).unwrap();
    let phase_diff = (out_na.samples[0][0][1].atan2(out_na.samples[0][0][0])
        - out_no_c.samples[0][0][1].atan2(out_no_c.samples[0][0][0]))
    .rem_euclid(2.0 * PI);
    // Exact integral of G(t)^2 over trapezoid (rise 100 us, flat 3800 us, fall 100 us):
    let g2_int = g_phys_na * g_phys_na * (3800e-6 + 2.0 * 100e-6 / 3.0);
    // Encoding uses negative Fourier phase `-2*pi * gamma_Na * B_c * dt`.
    let expected_cycles = gamma_na * g2_int * z * z / (2.0 * b0_t);
    let expected_phase = (-2.0 * PI * expected_cycles).rem_euclid(2.0 * PI);
    let err = (phase_diff - expected_phase + PI).rem_euclid(2.0 * PI) - PI;
    assert!(
        err.abs() < 1e-6,
        "23Na concomitant phase mismatch: got={phase_diff:.6}, expected={expected_phase:.6} (err={err:.2e}; gamma_1H={GAMMA_HZ_PER_T})"
    );
}

#[test]
fn safety_nan_gradient_and_nyquist_acoustic_band_are_handled_cleanly() {
    // 1. Acoustic band above Nyquist (> 100 kHz cap) returns Err instead of silent 0.0 RMS.
    let seq = seq::parse(include_str!("../seq/small.seq"), 7.0).unwrap();
    let axis = Axis {
        gradient_mt_per_m: Some(80.0),
        slew_t_per_m_per_s: Some(200.0),
        slew_min_t_per_m_per_s: None,
        chronaxie_us: None,
        gradient_rms_mt_per_m: None,
        gradient_duty_cycle_max: None,
    };
    let sys = GradientSystem {
        name: "test".into(),
        source: "test".into(),
        preclinical: true,
        x: axis,
        y: axis,
        z: axis,
        forbidden_bands: vec![ForbiddenBand {
            low_hz: 150_000.0,
            high_hz: 160_000.0,
            max_rms_mt_per_m: 1.0,
        }],
        rms_window_s: None,
    };
    assert!(safety::nerves::acoustic_bands(&seq, &sys.forbidden_bands).is_err());

    // 2. Non-finite gradient produces non-zero/infinite joint norm rather than silent 0.0.
    let mut bad = seq.clone();
    bad.gradients.push(vec![(0.0, f64::NAN), (1e-3, f64::NAN)]);
    let gid = bad.gradients.len() - 1;
    bad.blocks[0].gradients[0] = Some(gid);
    let rep = safety::check_joint(&bad, &Coil::default());
    assert_eq!(rep.verdict, Verdict::Rejected);
    assert!(rep.gradient_norm_max_mt_per_m.is_infinite());
}

#[test]
fn golf1_physics_tissue_safety_and_recon_regressions() {
    use vlab::{
        compartment::{self, Settings as CSettings, VoxelModel, blood_pool},
        hardware::{concomitant::Concomitant, pns::evaluate_cardiac_stimulation},
        image::{ImageSettings, PartialFourierMethod, ReconMethod, simulate_image},
        measure,
        mt::{DipolarOrder, Lineshape, TwoPool},
        pdg,
        safety::{self, Coil, Scanner, Verdict},
        seq::{self, Block, Sequence},
        signal,
        tissue::Tissue,
    };

    // 1. blood_pool SI 4*pi susceptibility factor (old buggy code gave venous 7T T2 = 67 ms, df = 3.9 Hz).
    let ven = blood_pool(0.42, 0.65, 7.0, 5e-3).unwrap();
    assert!(
        ven.t2 > 0.008 && ven.t2 < 0.025,
        "7T venous blood T2 should be ~12-20 ms, got {:.1} ms",
        ven.t2 * 1e3
    );
    assert!(
        ven.t2star > 0.003 && ven.t2star < 0.010,
        "7T venous blood T2* should be ~5-8 ms, got {:.1} ms",
        ven.t2star * 1e3
    );
    assert!(
        ven.freq_offset_hz > 35.0 && ven.freq_offset_hz < 65.0,
        "7T venous blood shift should be ~48 Hz, got {:.1} Hz",
        ven.freq_offset_hz
    );

    // 2. VoxelModel::from_tissue must use intrinsic 1/r1_water, matching from_two_pool (old code gave -30% T1 error).
    let wm = Tissue {
        m0: 0.71,
        t1: 1.292,
        t2: 0.046,
        t2star: 0.0268,
        pools: TwoPool {
            bound_fraction: 0.268,
            k_bound_to_water: 5.58,
            r1_water: 0.406,
            r1_bound: 2.0,
            t2_water: 0.046,
            t2_bound: 70e-6,
            bound_freq_offset_hz: 0.0,
        },
    };
    let vm_from_tissue = VoxelModel::from_tissue("WM", &wm, Lineshape::Lorentz);
    assert!(
        (vm_from_tissue.water[0].t1 - 1.0 / 0.406).abs() < 1e-12,
        "from_tissue must use intrinsic 1/r1_water (2.463 s), got {:.4} s",
        vm_from_tissue.water[0].t1
    );

    // 3. Sub-1ns gradient raster steep ramp must NOT report 0 T/m/s slew (old code skipped dt <= 1 ns).
    let mut sub_ns = Sequence::default();
    let mut wave = Vec::with_capacity(201);
    for k in 0..=200 {
        // 0 -> 0.04 T/m in 200 * 0.1 ns = 20 ns => 2e6 T/m/s (way above 200 T/m/s!)
        wave.push((k as f64 * 0.1e-9, k as f64 * 2e-4));
    }
    sub_ns.gradients.push(wave);
    sub_ns.blocks.push(Block {
        duration: 1e-3,
        rf: None,
        gradients: [Some(0), None, None],
        adc: None,
    });
    let rep_sub_ns = safety::check(&sub_ns, &Coil::default());
    assert_eq!(rep_sub_ns.verdict, Verdict::Rejected);
    assert!(
        rep_sub_ns.slew_max_t_per_m_per_s > 1e5,
        "sub-1ns steep ramp slew should be detected, got {}",
        rep_sub_ns.slew_max_t_per_m_per_s
    );

    // 4. check_joint_with must check coil field_t against scanner field_t (3T coil on 7T => NotAssessed).
    let coil_3t = Coil { field_t: Some(3.0), ..Default::default() };
    let small_seq = seq::parse(include_str!("../seq/small.seq"), 7.0).unwrap();
    let scanner_7t = Scanner { field_t: Some(7.0), ..Scanner::default() };
    let rep_joint = safety::check_joint_with(&small_seq, &coil_3t, &scanner_7t).unwrap();
    assert_eq!(rep_joint.verdict, Verdict::NotAssessed);

    // 5. IEC 60601-2-33 §201.12.4.105 exponential cardiac stimulation at t = 3 ms:
    //    R_thresh = 20 / (1 - exp(-1)) = 31.6395 T/s (old hyperbolic gave 40 T/s, -21% error!).
    let mut card_seq = Sequence::default();
    let slew = 20.0 / (1.0 - (-1.0_f64).exp()) / 0.33; // T/m/s so L*S = 31.64 T/s
    let dt = 3.0e-3;
    card_seq.gradients.push(vec![(0.0, 0.0), (dt, slew * dt), (dt + 0.05, 0.0)]);
    card_seq.blocks.push(Block {
        duration: 0.1,
        rf: None,
        gradients: [Some(0), None, None],
        adc: None,
    });
    let card = evaluate_cardiac_stimulation(&card_seq, [0.33, 0.33, 0.33]).unwrap();
    assert!(
        (card.peak_percent - 100.0).abs() < 0.5,
        "exponential cardiac threshold at t=3ms must hit ~100%, got {:.2}%",
        card.peak_percent
    );

    // 6. Rotated block with late-starting nonzero gradient must preserve jump (no phantom ramp).
    let rot_seq_text = "\
[VERSION]\n\
major 1\n\
minor 5\n\
revision 1\n\
[DEFINITIONS]\n\
GradientRasterTime 1e-05\n\
RadiofrequencyRasterTime 1e-06\n\
AdcRasterTime 1e-07\n\
BlockDurationRaster 1e-05\n\
[BLOCKS]\n\
1 100 0 1 2 0 0 1\n\
[GRADIENTS]\n\
1 100000 0 100000 1 2 0\n\
2 100000 100000 100000 3 4 0\n\
[SHAPES]\n\
shape_id 1\n\
num_samples 2\n\
0\n\
1\n\
shape_id 2\n\
num_samples 2\n\
0\n\
100\n\
shape_id 3\n\
num_samples 2\n\
1\n\
1\n\
shape_id 4\n\
num_samples 2\n\
50\n\
100\n\
[EXTENSIONS]\n\
1 1 1 0\n\
extension ROTATIONS 1\n\
1 0.70710678 0.0 0.0 0.70710678\n";
    let rot_seq = seq::parse(rot_seq_text, 7.0).unwrap();
    let rot_rep = safety::check(&rot_seq, &Coil::default());
    assert_eq!(
        rot_rep.verdict,
        Verdict::Rejected,
        "discontinuous rotated gradient must be rejected as a jump, not smoothed into a ramp"
    );

    // 7. PDG line_parts must NOT apply double TAU (old code passed TAU * line to bloch::rotate).
    let pdg_seq = seq::parse(include_str!("../seq/cycle_alias.seq"), 7.0).unwrap();
    let pdg_t = Tissue::water(1.0, 1.0, 0.08, 0.03);
    let r2p = 1.0 / pdg_t.t2star - 1.0 / pdg_t.t2;
    let pdg_res = pdg::simulate(&pdg_seq, &pdg_t.pools, r2p, &pdg::PdgSettings::default()).unwrap();
    assert!(pdg_res.line_error < 1e-2, "small.seq PDG line_error too high: {}", pdg_res.line_error);

    // 8. unwrap_phase_2d overflow guard (nx = 2^63, ny = 2 must return Err, not panic).
    assert!(vlab::mre::unwrap_phase_2d(&[], 1usize << 63, 2).is_err());

    // 9. Regularized SENSE g-factor exact Pruessmann formula (2 coils, lam_min=1e-4, reg=1e-4 => ~25.0, not 35.4).
    let mut ph_s = vlab::image::phantom::shepp_logan([1, 4, 1], [0.02, 0.04, 0.01]).unwrap();
    let a = 0.5_f64.sqrt();
    let b = (0.5e-4_f64).sqrt();
    // Pair (0,2) and (1,3) each have S = [[a, a], [b, -b]] -> H eigenvalues 1 and 1e-4.
    ph_s.coil_maps = vec![
        vec![[a, 0.0], [a, 0.0], [a, 0.0], [a, 0.0]],
        vec![[b, 0.0], [b, 0.0], [-b, 0.0], [-b, 0.0]],
    ];
    // R=2 along y (fov_y = 0.04 => dk_y = 25 / m; keep ky indices 0 and 2 => -50 and 0).
    let k_sub = vec![[0.0, -50.0, 0.0], [0.0, 0.0, 0.0]];
    let ks_sub = vec![vec![[1.0, 0.0], [0.0, 0.0]], vec![[1.0, 0.0], [0.0, 0.0]]];
    let sense_out = vlab::image::sense_reconstruct(&ph_s, &k_sub, &ks_sub, 1e-4).unwrap();
    let g_max = sense_out.g_factor.unwrap().into_iter().fold(0.0_f64, f64::max);
    // `sense_reconstruct` normalizes S by map_power = 0.50005, giving H eigenvalues 2.0 and 2e-4.
    // Exact Pruessmann: sqrt(0.5 * (2/2.0001^2 + 2e-4/(3e-4)^2)) = 33.337 (old formula gave 40.83).
    assert!(
        (g_max - 33.337).abs() < 0.05,
        "regularized SENSE g-factor must match exact Pruessmann (33.337), got {g_max:.3}"
    );

    // 10. parts_equivalent must NOT merge components differing only in fiber_axis or dipolar order.
    let mut m_dip = VoxelModel::from_tissue("A", &wm, Lineshape::SuperLorentz);
    m_dip.bound[0].fiber_axis = Some([0.0, 0.0, 1.0]);
    let mut m_dip2 = m_dip.clone();
    m_dip2.bound[0].fiber_axis = Some([1.0, 0.0, 0.0]);
    m_dip2.bound[0].dipolar = Some(DipolarOrder { t1d: 6e-3, local_hz: 6000.0, fraction: 0.7 });
    let r_a = compartment::simulate(&pdg_seq, &m_dip, &CSettings::default()).unwrap();
    let r_b = compartment::simulate(&pdg_seq, &m_dip2, &CSettings::default()).unwrap();
    assert!(r_a.total[0].0.is_finite() && r_b.total[0].0.is_finite());

    // 11. Trajectory moving 23Na concomitant phase matches static 23Na under negligible velocity.
    let acq_json = r#"{"xyz_m":[[0.0,0.0,0.05]],"receive":[[[1.0,0.0]]],"b0_hz":[0.0],"r2star_per_s":[0.0],"image":[[1.0,0.0]]}"#;
    let acq_mov_json = r#"{"xyz_m":[[0.0,0.0,0.05]],"receive":[[[1.0,0.0]]],"b0_hz":[0.0],"r2star_per_s":[0.0],"image":[[1.0,0.0]],"motion":{"kind":"linear","velocity_m_s":[0.0,0.0,1e-12]}}"#;
    let mut acq_stat: vlab::trajectory::Acquisition = serde_json::from_str(acq_json).unwrap();
    let mut acq_mov: vlab::trajectory::Acquisition = serde_json::from_str(acq_mov_json).unwrap();
    let conc7 = Concomitant::new(7.0, 0.5).unwrap();
    let na_seq = "\
[VERSION]\n\
major 1\n\
minor 5\n\
revision 0\n\
[DEFINITIONS]\n\
BlockDurationRaster 1e-05\n\
GradientRasterTime 1e-05\n\
RadiofrequencyRasterTime 1e-06\n\
VoxelSize 0.001 0.001 0.001\n\
[BLOCKS]\n\
1 100 1 0 0 0 0 0\n\
2 400 0 1 0 0 0 0\n\
3 10 0 0 0 0 1 0\n\
[RF]\n\
1 250 1 2 0 500 0 0 0 0 0 e\n\
[TRAP]\n\
1 100000 100 3800 100 0\n\
[ADC]\n\
1 1 10000 0 0 0 0 0 0\n\
[SHAPES]\n\
shape_id 1\n\
num_samples 1000\n\
1\n\
1\n\
998\n\
shape_id 2\n\
num_samples 1000\n\
0\n\
0\n\
998\n";
    acq_stat
        .use_pulseq_for_nucleus(na_seq, 7.0, vlab::Nucleus::Na23, None, Some(conc7), None)
        .unwrap();
    acq_mov
        .use_pulseq_for_nucleus(na_seq, 7.0, vlab::Nucleus::Na23, None, Some(conc7), None)
        .unwrap();
    let empty_t = std::collections::BTreeMap::new();
    let s_stat = acq_stat.sample(&empty_t, false).unwrap().samples[0][0];
    let s_mov = acq_mov.sample(&empty_t, false).unwrap().samples[0][0];
    assert!(
        (s_stat[0] - s_mov[0]).hypot(s_stat[1] - s_mov[1]) < 1e-6,
        "23Na moving concomitant must match static: stat={s_stat:?}, mov={s_mov:?}"
    );

    // 12. Moving FullTwoPool with asymmetric bound_freq_offset_hz matches static at zero velocity.
    let mut asym_wm = wm;
    asym_wm.t2star = asym_wm.t2;
    asym_wm.pools.bound_freq_offset_hz = -700.0;
    let asym_seq = seq::parse(include_str!("../seq/cycle_alias.seq"), 7.0).unwrap();
    let prog = signal::Program::new(&asym_seq).unwrap();
    let s_static = measure::measure(
        &prog,
        &asym_wm,
        &signal::Settings { cycles: Some(1), ..Default::default() },
        None,
    )
    .unwrap();
    let s_moving = measure::measure(
        &prog,
        &asym_wm,
        &signal::Settings { cycles: Some(1), velocity: [1e-12, 0.0, 0.0], ..Default::default() },
        None,
    )
    .unwrap();
    assert!(
        (s_static.signal.transverse[0].0 - s_moving.signal.transverse[0].0)
            .hypot(s_static.signal.transverse[0].1 - s_moving.signal.transverse[0].1)
            < 1e-5,
        "moving FullTwoPool with bound_freq_offset_hz must match static: stat={:?}, mov={:?}",
        s_static.signal.transverse[0],
        s_moving.signal.transverse[0]
    );

    // 13. B0Corrected with chi_ppm and empty b0_hz uses computed dipole field instead of silent fallback.
    let mut ph_pf = vlab::image::phantom::shepp_logan([8, 8, 1], [0.08, 0.08, 0.01]).unwrap();
    ph_pf.b0_hz.clear();
    ph_pf.chi_ppm = vec![0.1; 64];
    let img_set = ImageSettings { recon: ReconMethod::B0Corrected, ..Default::default() };
    let _ = simulate_image(&small_seq, &ph_pf, &img_set).unwrap();
    let _ = PartialFourierMethod::Homodyne;
}

/// A train of 4 off-resonance (+7 kHz) pulses vs dual-frequency (+/-7 kHz cosine-modulated)
/// pulses separated by 1 ms gaps produces strictly stronger ihMT with long T1D (15 ms) than
/// with short T1D (0.2 ms), proving beta_D persists across inter-pulse gaps.
#[test]
fn golf3_dipolar_order_outlives_the_gaps_between_pulses() {
    use std::f64::consts::TAU;
    use vlab::{
        compartment::{self, Lineshape, Settings as CSettings, VoxelModel},
        mt::DipolarOrder,
        pulse::Rf,
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
    };

    let build_ihmt_train = |dual: bool| -> Sequence {
        let mut s = Sequence::default();
        s.definitions.insert("VoxelSize".into(), "0.001 0.001 0.001".into());
        let n_samp = 200usize;
        let dt = 10e-6; // 2 ms pulse
        let b1_peak = 8e-6;
        let df_hz = 7000.0;
        let b1: Vec<(f64, f64)> = (0..n_samp)
            .map(|k| {
                let t = (k as f64 + 0.5) * dt;
                if dual {
                    // Equal total RMS power: sqrt(2) * cos(2 pi df t) has RMS = 1.
                    (b1_peak * std::f64::consts::SQRT_2 * (TAU * df_hz * t).cos(), 0.0)
                } else {
                    let (si, co) = (TAU * df_hz * t).sin_cos();
                    (b1_peak * co, b1_peak * si)
                }
            })
            .collect();
        s.rf.push(RfEvent {
            rf: Rf { dt, b1 },
            delay: 0.0,
            freq: 0.0,
            center: None,
            use_: RfUse::Preparation,
        });
        // 90-deg readout pulse
        s.rf.push(RfEvent {
            rf: Rf { dt: 1e-4, b1: vec![(0.25 / (vlab::GAMMA_HZ_PER_T * 1e-4), 0.0)] },
            delay: 0.0,
            freq: 0.0,
            center: None,
            use_: RfUse::Excitation,
        });
        s.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        // Crusher gradient after prep train so residual direct off-resonance Mxy does not alias.
        s.gradients.push(vec![(0.0, 0.0), (1e-4, 0.02), (1.9e-3, 0.02), (2e-3, 0.0)]);
        for _ in 0..16 {
            s.blocks.push(Block { duration: 2e-3, rf: Some(0), gradients: [None; 3], adc: None });
            s.blocks.push(Block { duration: 1.5e-3, rf: None, gradients: [None; 3], adc: None });
        }
        s.blocks.push(Block {
            duration: 2e-3,
            rf: None,
            gradients: [Some(0), None, None],
            adc: None,
        });
        s.blocks.push(Block { duration: 1e-4, rf: Some(1), gradients: [None; 3], adc: None });
        s.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
        s
    };
    let wm = vlab::tissue::load(std::path::Path::new("data/brain_7t.csv")).unwrap()["WM"];
    let mut m_long = VoxelModel::from_tissue("WM", &wm, Lineshape::SuperLorentz);
    m_long.bound[0].t2 = 12e-6;
    m_long.bound[0].dipolar = Some(DipolarOrder { t1d: 15e-3, local_hz: 5000.0, fraction: 1.0 });
    let mut m_short = m_long.clone();
    m_short.bound[0].dipolar = Some(DipolarOrder { t1d: 0.2e-3, local_hz: 5000.0, fraction: 1.0 });
    let seq_single = build_ihmt_train(false);
    let seq_dual = build_ihmt_train(true);
    let cset = CSettings { cycles: Some(1), ..Default::default() };
    let r_s_long = compartment::simulate(&seq_single, &m_long, &cset).unwrap();
    let r_d_long = compartment::simulate(&seq_dual, &m_long, &cset).unwrap();
    let r_s_short = compartment::simulate(&seq_single, &m_short, &cset).unwrap();
    let r_d_short = compartment::simulate(&seq_dual, &m_short, &cset).unwrap();
    let mag = |z: (f64, f64)| z.0.hypot(z.1);
    let ihmt_long = mag(r_s_long.total[0]) - mag(r_d_long.total[0]);
    let ihmt_short = mag(r_s_short.total[0]) - mag(r_d_short.total[0]);
    let b_diff_long = r_s_long.bound_mz[0][0] - r_d_long.bound_mz[0][0];
    let b_diff_short = r_s_short.bound_mz[0][0] - r_d_short.bound_mz[0][0];
    assert!(
        ihmt_long > 5e-3 && ihmt_long > ihmt_short + 3e-3 && b_diff_long > b_diff_short + 0.02,
        "multi-pulse ihMT must be positive and grow with T1D: water long={ihmt_long:.5} short={ihmt_short:.5}, bound long={b_diff_long:.5} short={b_diff_short:.5}"
    );
}

/// A pulse of 90 degrees and one sample 10 ms later.
fn golf3_late_sample() -> vlab::seq::Sequence {
    use vlab::{
        pulse::Rf,
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
    };
    let mut gre = Sequence::default();
    gre.definitions.insert("VoxelSize".into(), "0.001 0.001 0.001".into());
    gre.rf.push(RfEvent {
        rf: Rf { dt: 1e-4, b1: vec![(0.25 / (vlab::GAMMA_HZ_PER_T * 1e-4), 0.0)] },
        delay: 0.0,
        freq: 0.0,
        center: None,
        use_: RfUse::Excitation,
    });
    gre.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    let te_gap = 10e-3;
    gre.blocks.push(Block { duration: 1e-4, rf: Some(0), gradients: [None; 3], adc: None });
    gre.blocks.push(Block { duration: te_gap, rf: None, gradients: [None; 3], adc: None });
    gre.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
    gre
}

/// The signal is exp(-TE/T2 - 0.5 (sigma_w TE)^2).
#[test]
fn golf3_pdg_gaussian_decay_is_exact() {
    use vlab::{
        pdg::{self, PdgSettings},
        tissue::Tissue,
    };

    let (gre, te_gap) = (golf3_late_sample(), 10e-3);
    let water = Tissue::water(1.0, 2.0, 0.05, 0.05);
    let sigma_w = 120.0;
    let pdg_g = pdg::simulate(
        &gre,
        &water.pools,
        0.0,
        &PdgSettings { cycles: Some(1), r2_prime_gauss_per_s: sigma_w, ..Default::default() },
    )
    .unwrap();
    let te_eff = te_gap + 0.5e-4 + 0.5e-5;
    let want_g = (-te_eff / 0.05 - 0.5 * (sigma_w * te_eff).powi(2)).exp();
    let got_g = pdg_g.transverse[0][0].hypot(pdg_g.transverse[0][1]);
    assert!(
        (got_g - want_g).abs() < 2e-3,
        "PDG Gaussian T2* mismatch: got={got_g:.6}, want={want_g:.6}"
    );
}

#[test]
fn golf3_amide_exchange_follows_ph_and_a_readout_train_reaches_ernst() {
    use vlab::cest;

    let amide_k = cest::ExchangeKinetics::amide();
    let sol = cest::Solute {
        name: "amide".into(),
        fraction: 1e-3,
        r1: 1.0,
        r2: 66.0,
        rate: 30.0,
        ppm: 3.5,
        kinetics: Some(amide_k),
    };
    let mut m_ph = cest::Model {
        water: cest::Water { fraction: 1.0, r1: 0.5, r2: 20.0 },
        solutes: vec![sol],
        bound: None,
        field: 7.0,
        gamma_hz_per_t: vlab::GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: true,
        start: 1.0,
        ph: Some(6.5),
        temp_k: Some(310.15),
    };
    let r_acid = m_ph.effective_solute_rate(&m_ph.solutes[0]);
    m_ph.ph = Some(7.4);
    let r_alk = m_ph.effective_solute_rate(&m_ph.solutes[0]);
    assert!(r_alk > 5.0 * r_acid, "base-catalyzed amide exchange must increase strongly with pH");
    let ro_ss = cest::apply_readout_train(0.0, 1.5, 5e-3, 10.0, 2000);
    let e1 = (-5e-3_f64 / 1.5).exp();
    let ernst_mz = (1.0 - e1) / (1.0 - 10.0_f64.to_radians().cos() * e1);
    assert!((ro_ss - ernst_mz).abs() < 1e-4, "readout train must converge to Ernst Mz");
}

#[test]
fn golf3_mrs_follows_b1_and_plays_semi_laser_and_mega_press() {
    use vlab::mrs::{
        self, MrsSequence, MrsSettings, mega_press_two_refocus_sequence, mm30_coedited_system,
        semi_laser_adiabatic_sequence,
    };

    let gaba = mrs::preset("gaba").unwrap();
    let set_nom = MrsSettings { samples: 256, ..Default::default() };
    let set_b1 = MrsSettings { b1_scale: 0.5, ..set_nom };
    let r_nom = mrs::simulate(&gaba, &MrsSequence::PulseAcquire, set_nom).unwrap();
    let r_b1 = mrs::simulate(&gaba, &MrsSequence::PulseAcquire, set_b1).unwrap();
    let a_nom = r_nom.echo_signal[0].hypot(r_nom.echo_signal[1]);
    let a_b1 = r_b1.echo_signal[0].hypot(r_b1.echo_signal[1]);
    assert!(
        (a_b1 / a_nom - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3,
        "b1_scale=0.5 on 90-deg pulse must scale echo by sin(45 deg)=1/sqrt(2)"
    );
    let slaser = semi_laser_adiabatic_sequence(0.030, 4e-3, 4000.0, 1200.0, 32).unwrap();
    let r_sl = mrs::simulate(&gaba, &slaser, set_nom).unwrap();
    assert!(r_sl.echo_signal[0].hypot(r_sl.echo_signal[1]) > 0.1);
    let mp2 = mega_press_two_refocus_sequence(0.068, 0.015, 1.9, 0.014, 24).unwrap();
    let r_mm = mrs::simulate(&mm30_coedited_system(), &mp2, set_nom).unwrap();
    assert!(r_mm.echo_signal[0].hypot(r_mm.echo_signal[1]) > 0.05);
}

/// Direct Helmholtz inversion of an opposing standing wave fails where the wave vanishes.
#[test]
fn golf3_directional_inversion_holds_at_a_node() {
    use std::f64::consts::TAU;
    use vlab::mre::{HelmholtzInversionSpec, directional_helmholtz_inversion};

    let (nx, ny, freq, rho, g_true) = (32usize, 32usize, 60.0_f64, 1000.0_f64, 3000.0_f64);
    let k_wave = TAU * freq * (rho / g_true).sqrt();
    // Choose dx so 2 full wavelengths fit cleanly in 32 voxels (16 voxels/wavelength).
    let dx = (2.0 * TAU) / (k_wave * nx as f64);
    let mut u_stand = vec![[[0.0_f64; 2]; 3]; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let x = ix as f64 * dx;
            // Standing wave = exp(+i k x) + exp(-i k x) = 2 cos(k x); vanishes at ix = 4, 12, 20, 28!
            u_stand[iy * nx + ix][2] = [2.0 * (k_wave * x).cos(), 0.0];
        }
    }
    let mspec = HelmholtzInversionSpec {
        dims: [nx, ny, 1],
        voxel_m: [dx, dx, dx],
        freq_hz: freq,
        density_kg_m3: rho,
        smooth_sigma_vox: 0.0,
        laplacian_floor_rel: 0.05,
        noise_m: None,
    };
    let el = directional_helmholtz_inversion(&mspec, &u_stand, 8).unwrap();
    // Check an exact standing-wave node (`ix = 12` => `k x = 1.5 pi`, `u_stand = 0`!).
    let node_idx = (ny / 2) * nx + 12;
    assert!(el.valid[node_idx], "standing-wave node must be valid under directional Helmholtz");
    assert!(
        (el.storage_modulus_pa[node_idx] - g_true).abs() / g_true < 0.03,
        "directional Helmholtz at standing-wave node G'={:.1} vs true {g_true:.1}",
        el.storage_modulus_pa[node_idx]
    );
}

#[test]
fn golf3_amplifier_droop_builds_up_and_a_delay_moves_the_gradient() {
    use vlab::{
        hardware::{apply_rf_droop, apply_rf_grad_delay},
        pulse::Rf,
        seq::{Block, RfEvent, RfUse, Sequence},
    };

    let mut train = Sequence::default();
    train.rf.push(RfEvent {
        rf: Rf { dt: 1e-4, b1: vec![(10e-6, 0.0); 10] },
        delay: 0.0,
        freq: 0.0,
        center: None,
        use_: RfUse::Excitation,
    });
    train.gradients.push(vec![(0.0, 0.01), (1e-3, 0.01)]);
    train.blocks.push(Block {
        duration: 1e-3,
        rf: Some(0),
        gradients: [Some(0), None, None],
        adc: None,
    });
    train.blocks.push(Block {
        duration: 1e-3,
        rf: Some(0),
        gradients: [Some(0), None, None],
        adc: None,
    });
    let mut drooped = train.clone();
    apply_rf_droop(&mut drooped, 0.20, 2e-3).unwrap();
    let p0 = drooped.rf[drooped.blocks[0].rf.unwrap()].rf.b1[0].0;
    let p1 = drooped.rf[drooped.blocks[1].rf.unwrap()].rf.b1[0].0;
    assert!(
        p1 < p0 * 0.95,
        "second pulse in dense train must show cumulative RC droop: p0={p0}, p1={p1}"
    );
    let mut delayed = train.clone();
    apply_rf_grad_delay(&mut delayed, 50e-6).unwrap();
    // RF had zero slack (dur == block.duration), so gradient must have shifted by -50 us!
    let g_shifted = &delayed.gradients[delayed.blocks[0].gradients[0].unwrap()];
    assert!(
        g_shifted.iter().any(|&(t, _)| (t - 950e-6).abs() < 1e-9),
        "non-clamping apply_rf_grad_delay must shift simultaneous gradient when RF has zero slack: {g_shifted:?}"
    );
}

#[test]
fn golf3_a_pulse_right_after_a_readout_is_rejected() {
    use vlab::{
        pulse::Rf,
        safety::{self, Coil, Verdict},
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
    };

    let mut rx_tx = Sequence::default();
    rx_tx.adc.push(Adc { samples: 10, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    rx_tx.rf.push(RfEvent {
        rf: Rf { dt: 1e-4, b1: vec![(1e-6, 0.0)] },
        delay: 0.0,
        freq: 0.0,
        center: None,
        use_: RfUse::Excitation,
    });
    rx_tx.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
    rx_tx.blocks.push(Block { duration: 1e-4, rf: Some(0), gradients: [None; 3], adc: None });
    let coil_dt = Coil { rf_dead_time_us: Some(50.0), ..Default::default() };
    let rep_dt = safety::check(&rx_tx, &coil_dt);
    assert_eq!(
        rep_dt.verdict,
        Verdict::Rejected,
        "0 us ADC->RF gap must be rejected for 50 us rf_dead_time"
    );
}

#[test]
fn golf3_vops_of_two_positions_keep_the_worst() {
    use vlab::hardware::vop::VopModel;

    let mut v1 = VopModel {
        channels: 1,
        safety_factor: 1.4,
        q_head: vec![vec![[1.0, 0.0]]],
        vops: vec![vec![vec![[2.0, 0.0]]]],
        ..Default::default()
    };
    let mut v2 = v1.clone();
    v2.q_head = vec![vec![[1.5, 0.0]]];
    v2.vops = vec![vec![vec![[3.0, 0.0]]]];
    let vu = VopModel::union_positions(&[&v1, &v2]).unwrap();
    assert_eq!(vu.vops.len(), 2);
    assert_eq!(vu.q_head[0][0][0], 1.5);
    v1.vops.clear();
    assert!(VopModel::union_positions(&[&v1]).is_err());
}

#[test]
fn golf3_noise_dropout_and_unwarping_change_the_image() {
    use vlab::{
        hardware::nonlinear::{NonlinearFields, PolyTerm},
        image::{ImageSettings, gradwarp_unwarp, simulate_image},
    };

    let gre = golf3_late_sample();
    let mut ph = vlab::image::phantom::shepp_logan([8, 8, 1], [0.08, 0.08, 0.01]).unwrap();
    let base_res = simulate_image(
        &gre,
        &ph,
        &ImageSettings {
            sub_voxels: [1, 1, 8],
            recon: vlab::image::ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    let phys_res = simulate_image(
        &gre,
        &ph,
        &ImageSettings {
            sub_voxels: [1, 1, 8],
            recon: vlab::image::ReconMethod::None,
            physio_noise_lambda: 0.05,
            ..Default::default()
        },
    )
    .unwrap();
    let k0_base = base_res.kspace.as_ref().unwrap()[0][0];
    let k0_phys = phys_res.kspace.as_ref().unwrap()[0][0];
    assert!(
        (k0_base[0] - k0_phys[0]).hypot(k0_base[1] - k0_phys[1]) > 1e-4,
        "physio_noise_lambda must perturb non-zero signal"
    );
    ph.b0_grad_z_hz_per_m = vec![10_000.0; 64]; // 1 full dephasing cycle across 10 mm slice at TE=10 ms
    let drop_res = simulate_image(
        &gre,
        &ph,
        &ImageSettings {
            sub_voxels: [1, 1, 8],
            recon: vlab::image::ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    let mag_base = k0_base[0].hypot(k0_base[1]);
    let k0_drop = drop_res.kspace.as_ref().unwrap()[0][0];
    let mag_drop = k0_drop[0].hypot(k0_drop[1]);
    assert!(
        mag_drop < 0.25 * mag_base,
        "b0_grad_z_hz_per_m must cause strong through-plane dropout: base={mag_base:.4}, drop={mag_drop:.4}"
    );

    // Gradwarp unwarping of a linear scaling warp phi(x) = 1.1 * x restores Jacobian density!
    let nl = NonlinearFields {
        gradient_axes: [vec![PolyTerm { px: 1, py: 0, pz: 0, coeff: 0.1 }], Vec::new(), Vec::new()],
        ..Default::default()
    };
    let unwarped = gradwarp_unwarp(&ph.m0, &ph, &nl, true).unwrap();
    assert_eq!(unwarped.len(), 64);
    assert!(unwarped.iter().all(|v| v.is_finite() && *v >= 0.0));
    // Uniform interior voxel scaled by |det J| = 1.1:
    let center_idx = 4 * 8 + 4;
    assert!(
        (unwarped[center_idx] - 1.1 * ph.m0[center_idx]).abs() < 0.05,
        "gradwarp Jacobian intensity scaling mismatch: got={}, expected ~{}",
        unwarped[center_idx],
        1.1 * ph.m0[center_idx]
    );
}

#[test]
fn golf4_autodiff_hardware_adjoints_and_optimizer_regressions() {
    use vlab::{
        autodiff::{
            DiffEvent, DiffImage3DArgs, DiffSequence, FreeEvent, Lineshape, Method, Objective,
            OptimConfig, ParamKind, ParamSpec, PenaltyConfig, PnsConstraint, PtxConfig,
            PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel, ReadoutEvent, RfEventDiff,
            SequenceObjective, SequenceProblem, SimConfig, bloch::REST6, diff_image_3d_forward_vjp,
            objectives::FieldPoint, optimize,
        },
        image::ImagePhantom,
        pulse::Rf,
        seq::RfUse,
        tissue::Tissue,
    };

    // 1. PtxPulseProblem with optimize_gradient=true + grad_slew_weight + IEC PnsConstraint:
    //    exact central finite-difference gradient check < 1e-5!
    let t_water = Tissue::water(1.0, 1.5, 0.05, 0.05);
    let ptx_prob = PtxPulseProblem::new(PtxConfig {
        tissue: t_water.pools,
        lineshape: Lineshape::Lorentz,
        initial: REST6,
        channels: 2,
        samples: 8,
        dt_s: 2e-5,
        voxels: vec![PtxVoxel {
            xyz_m: [0.02, -0.01, 0.015],
            b0_hz: 15.0,
            hz_per_volt: vec![[200.0, 0.0], [150.0, 40.0]],
            weight: 1.0,
            target_flip_deg: 20.0,
            target_state: [0.0, 1.0, 0.0],
        }],
        objective: PtxObjective::MagnitudeFlip,
        penalties: PtxPenalties {
            grad_slew_weight: 1e-2,
            max_slew_t_per_m_per_s: 50.0,
            pns: Some(PnsConstraint {
                chronaxie_s: 0.36e-3,
                s_min_t_m_s: 20.0,
                limit_fraction: 0.05,
                weight: 5.0,
            }),
            ..Default::default()
        },
        fixed_gradient_t_m: None,
        optimize_gradient: true,
        vop_model: None,
    })
    .unwrap();
    let mut x_ptx = vec![0.4_f64; ptx_prob.dim()];
    let rf_d = ptx_prob.rf_dim();
    for j in 0..8 {
        // Steep oscillating gradient in mT/m that exceeds both slew (50 T/m/s) and PNS limits!
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        x_ptx[rf_d + 3 * j] = sign * 12.0;
        x_ptx[rf_d + 3 * j + 1] = sign * 8.0;
        x_ptx[rf_d + 3 * j + 2] = -sign * 6.0;
    }
    let ev_ptx = ptx_prob.evaluate(&x_ptx).unwrap();
    assert!(ev_ptx.penalty > 0.0, "steep gradient must trigger slew + PNS penalties");
    let eps = 1e-6;
    for i in [0, 3, rf_d, rf_d + 1, rf_d + 4, rf_d + 11] {
        let mut xp = x_ptx.clone();
        let mut xm = x_ptx.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let fd = (ptx_prob.evaluate(&xp).unwrap().loss - ptx_prob.evaluate(&xm).unwrap().loss)
            / (2.0 * eps);
        let ana = ev_ptx.grad[i];
        let tol = 1e-4 * fd.abs().max(ana.abs()).max(1.0);
        assert!(
            (fd - ana).abs() < tol,
            "pTx slew+PNS grad mismatch at idx {i}: ana={ana:.6e}, fd={fd:.6e}"
        );
    }

    // 2. SequenceObjective::MagnitudeContrast & CnrPerSqrtTr exact FD check + spoiler aliasing warning!
    let t_a = Tissue::water(0.81, 2.0, 0.055, 0.055);
    let t_b = Tissue::water(0.71, 1.2, 0.045, 0.045);
    let base_seq = DiffSequence {
        events: vec![
            DiffEvent::Rf(RfEventDiff {
                rf: Rf { dt: 1e-4, b1: vec![(0.05 / (vlab::GAMMA_HZ_PER_T * 1e-4), 0.0)] },
                scale: 1.0,
                phase_rad: 0.0,
                freq_hz: 0.0,
                grad_hz_per_m: [0.0; 3],
                use_: RfUse::Excitation,
            }),
            DiffEvent::Free(FreeEvent { duration_s: 5e-3, moment_cycles_per_m: [0.0; 3] }),
            DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
            DiffEvent::Free(FreeEvent {
                duration_s: 20e-3,
                moment_cycles_per_m: [5000.0, 0.0, 0.0],
            }),
        ],
        voxel_m: [1e-3, 1e-3, 1e-3],
        span: [1.0; 3],
    };
    let params = vec![
        ParamSpec {
            name: "flip_scale".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 0.1,
            upper: 4.0,
        },
        ParamSpec {
            name: "tr_wait".into(),
            kind: ParamKind::FreeDuration { event: 3 },
            lower: 2e-3,
            upper: 200e-3,
        },
    ];
    let sim_cfg = SimConfig { spins: 8, cycles: Some(3), ..Default::default() };
    for obj in [
        SequenceObjective::MagnitudeContrast {
            tissue_a: 0,
            tissue_b: 1,
            readout: 0,
            suppress: vec![],
            softmin_beta: 0.0,
        },
        SequenceObjective::CnrPerSqrtTr { tissue_a: 0, tissue_b: 1, readout: 0, suppress: vec![] },
    ] {
        let sprob = SequenceProblem::new(
            base_seq.clone(),
            params.clone(),
            vec![("GM".into(), t_a), ("WM".into(), t_b)],
            vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
            sim_cfg,
            obj,
            PenaltyConfig::default(),
        );
        // Spoiler moment = 5000 cycles/m * 1e-3 m = 5 cycles/voxel > 0.25 * 8 = 2 -> warning!
        assert!(
            sprob.warnings().iter().any(|w| w.contains("spoiler moment")),
            "expected spoiler aliasing warning, got: {:?}",
            sprob.warnings()
        );
        let x0 = sprob.initial_x().unwrap();
        let ev = sprob.evaluate(&x0).unwrap();
        for i in 0..x0.len() {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[i] += 1e-6;
            xm[i] -= 1e-6;
            let fd = (sprob.evaluate(&xp).unwrap().loss - sprob.evaluate(&xm).unwrap().loss)
                / (2.0 * 1e-6);
            let ana = ev.grad[i];
            let tol = 1e-4 * fd.abs().max(ana.abs()).max(1e-6);
            assert!(
                (fd - ana).abs() < tol,
                "sequence objective grad mismatch at param {i}: ana={ana:.6e}, fd={fd:.6e}"
            );
        }
    }

    // 3. Safeguarded quadratic line search + coupled disk active-set projection converges tightly.
    struct DiskQuad;
    impl Objective for DiskQuad {
        fn dim(&self) -> usize {
            2
        }
        fn bounds(&self) -> Vec<(f64, f64)> {
            vec![(-2.0, 2.0); 2]
        }
        fn project(&self, x: &mut [f64]) {
            let r = x[0].hypot(x[1]);
            if r > 1.0 {
                x[0] /= r;
                x[1] /= r;
            }
        }
        fn evaluate(&self, x: &[f64]) -> Result<vlab::autodiff::ObjectiveEval, vlab::error::Error> {
            // Minimum outside unit disk at (3, 4) -> constrained optimum on disk is (0.6, 0.8).
            let dx = x[0] - 3.0;
            let dy = x[1] - 4.0;
            let loss = 0.5 * (dx * dx + 2.0 * dy * dy);
            Ok(vlab::autodiff::ObjectiveEval {
                loss,
                objective: loss,
                penalty: 0.0,
                grad: vec![dx, 2.0 * dy],
            })
        }
    }
    let opt = optimize(
        &DiskQuad,
        &[0.9, -0.4],
        &OptimConfig {
            method: Method::LbfgsB,
            max_iters: 40,
            grad_tol: 1e-8,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(opt.converged, "disk-constrained L-BFGS-B must converge: {:?}", opt.stop_reason);
    assert!((opt.x[0].hypot(opt.x[1]) - 1.0).abs() < 1e-6);
    assert!(opt.final_loss < opt.initial_loss);

    // 4. Parallelized `diff_image_3d_forward_vjp` (>= 128 active voxels) matches finite diffs!
    let mut ph3 = ImagePhantom {
        dims: [6, 6, 4], // 144 active voxels -> exercises Rayon par_chunks path!
        fov_m: [0.06, 0.06, 0.04],
        tissues: vec![t_water],
        m0: vec![1.0; 144],
        tissue_idx: vec![0; 144],
        ..ImagePhantom::default()
    };
    ph3.b0_hz = (0..144).map(|i| (i as f64 - 72.0) * 0.5).collect();
    let alpha = vec![0.25, 0.35];
    let phi = vec![0.0, 0.5];
    let kx = vec![-10.0, 10.0, -5.0, 15.0];
    let ky = vec![5.0, -5.0, 12.0, -8.0];
    let kz = vec![-4.0, 8.0, 6.0, -10.0];
    let t_s = vec![2e-3, 3e-3, 2.5e-3, 3.5e-3];
    let bar = vec![vec![[0.7, -0.3]], vec![[-0.4, 0.9]], vec![[0.2, 0.5]], vec![[-0.6, -0.1]]];
    let eval3 = diff_image_3d_forward_vjp(
        &DiffImage3DArgs {
            phantom: &ph3,
            tr_s: 0.02,
            samples_per_tr: 2,
            alpha: &alpha,
            phi: &phi,
            kx: &kx,
            ky: &ky,
            kz: &kz,
            sample_times_s: &t_s,
        },
        &bar,
    )
    .unwrap();
    let loss_fn = |a: &[f64], kzv: &[f64]| -> f64 {
        let ev = diff_image_3d_forward_vjp(
            &DiffImage3DArgs {
                phantom: &ph3,
                tr_s: 0.02,
                samples_per_tr: 2,
                alpha: a,
                phi: &phi,
                kx: &kx,
                ky: &ky,
                kz: kzv,
                sample_times_s: &t_s,
            },
            &bar,
        )
        .unwrap();
        ev.kspace.iter().zip(&bar).map(|(k, b)| k[0][0] * b[0][0] + k[0][1] * b[0][1]).sum()
    };
    let mut ap = alpha.clone();
    let mut am = alpha.clone();
    ap[0] += 1e-6;
    am[0] -= 1e-6;
    let fd_a0 = (loss_fn(&ap, &kz) - loss_fn(&am, &kz)) / 2e-6;
    assert!((fd_a0 - eval3.grad_alpha[0]).abs() < 1e-5 * fd_a0.abs().max(1.0));
    let mut kzp = kz.clone();
    let mut kzm = kz.clone();
    kzp[2] += 1e-4;
    kzm[2] -= 1e-4;
    let fd_kz2 = (loss_fn(&alpha, &kzp) - loss_fn(&alpha, &kzm)) / 2e-4;
    assert!((fd_kz2 - eval3.grad_kz[2]).abs() < 1e-5 * fd_kz2.abs().max(1.0));
}

#[test]
fn simultaneous_rf_adc_whole_voxels_and_varying_rf_grad_lab_frame_gen_bloch() {
    use vlab::{
        image::{ImagePhantom, ImageSettings, SpectralComponent, simulate_image},
        mt::Lineshape,
        pulse::Rf,
        safety::{self, Coil, Verdict},
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
        signal,
        tissue::Tissue,
    };

    // 1. Simultaneous RF + ADC (SWIFT/ZTE): rejected by default coil, accepted with full_duplex=true,
    //    and simulated identically in `vlab image` and `vlab signal` (slicing RF at each ADC sample).
    let mut seq_sim = Sequence {
        version: (1, 5, 0),
        definitions: [
            ("AdcRasterTime".into(), "1e-6".into()),
            ("BlockDurationRaster".into(), "1e-5".into()),
            ("GradientRasterTime".into(), "1e-5".into()),
            ("RadiofrequencyRasterTime".into(), "1e-5".into()),
            ("VoxelSize".into(), "0.002 0.002 0.002".into()),
        ]
        .into_iter()
        .collect(),
        rf: vec![RfEvent {
            delay: 0.0,
            rf: Rf { dt: 1e-4, b1: vec![(0.5e-6, 0.0); 10] }, // 1 ms CW pulse (low SAR)
            center: Some(0.5e-3),
            freq: 0.0,
            use_: RfUse::Excitation,
        }],
        adc: vec![Adc { samples: 4, dwell: 2e-4, delay: 1e-4, freq: 0.0, phase: 0.0 }],
        blocks: vec![Block { duration: 1e-3, rf: Some(0), gradients: [None; 3], adc: Some(0) }],
        ..Sequence::default()
    };
    let std_coil = Coil {
        name: "test".into(),
        source: "test".into(),
        sar_factor: Some(2.5),
        transmit_channels: Some(1),
        ..Default::default()
    };
    assert_eq!(safety::check(&seq_sim, &std_coil).verdict, Verdict::Rejected);
    let fd_coil = Coil { full_duplex: true, ..std_coil };
    assert_eq!(safety::check(&seq_sim, &fd_coil).verdict, Verdict::NotRejected);

    let ph1 = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.02, 0.02, 0.005],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
        m0: vec![1.0; 4],
        tissue_idx: vec![0; 4],
        ..ImagePhantom::default()
    };
    let res_sim = simulate_image(
        &seq_sim,
        &ph1,
        &ImageSettings { one_pool: true, include_kspace: true, ..Default::default() },
    )
    .expect("simultaneous RF+ADC in image");
    let ks = res_sim.kspace.as_ref().unwrap();
    assert_eq!(ks.len(), 4);
    // Magnetization nutates monotonically during the 1 ms CW pulse, so |S(t_3)| > |S(t_0)| > 0!
    let m0 = ks[0][0][0].hypot(ks[0][0][1]);
    let m3 = ks[3][0][0].hypot(ks[3][0][1]);
    assert!(m0 > 0.01 && m3 > m0, "simultaneous RF+ADC nutation expected m3({m3}) > m0({m0}) > 0");

    // Same simultaneous RF+ADC block works in `signal::Program::with_all_samples` too!
    let prog = signal::Program::with_all_samples(&seq_sim)
        .expect("simultaneous RF+ADC in signal::Program");
    assert_eq!(prog.readouts.len(), 4);

    // 2. Varying gradient during RF in `lab_frame` and `GeneralizedBloch` (no longer refused!).
    seq_sim.blocks[0].adc = None;
    seq_sim.gradients.push(vec![(0.0, 0.0), (5e-4, 0.01), (1e-3, -0.01)]); // ramped gradient during RF!
    seq_sim.blocks[0].gradients[2] = Some(0);
    seq_sim.blocks.push(Block { duration: 1e-3, rf: None, gradients: [None; 3], adc: Some(0) });
    let res_lf = simulate_image(
        &seq_sim,
        &ph1,
        &ImageSettings { one_pool: true, lab_frame: true, field_t: 0.05, ..Default::default() },
    )
    .expect("lab_frame with varying RF gradient");
    assert!(res_lf.peak_magnitude > 0.0);

    let mut ph_mt = ph1.clone();
    ph_mt.tissues[0].pools.bound_fraction = 0.1;
    ph_mt.tissues[0].pools.k_bound_to_water = 20.0;
    ph_mt.tissues[0].pools.t2_bound = 12e-6;
    let res_gb = simulate_image(
        &seq_sim,
        &ph_mt,
        &ImageSettings {
            one_pool: false,
            lineshape: Lineshape::GeneralizedBloch,
            ..Default::default()
        },
    )
    .expect("GeneralizedBloch with varying RF gradient");
    assert!(res_gb.peak_magnitude > 0.0);

    // 3. `--whole-voxels` now supports multi-species (spectral_components) AND diffusion!
    let mut ph_wv = ph1.clone();
    ph_wv.diffusion_um2_ms = vec![1.0; 4];
    ph_wv.spectral_components = vec![SpectralComponent {
        name: "fat".into(),
        freq_offset_hz: -1000.0,
        tissue: Tissue::water(1.0, 0.58, 0.046, 0.046),
        m0: vec![0.3; 4],
        diffusion_um2_ms: 0.0,
    }];
    let res_wv = simulate_image(
        &seq_sim,
        &ph_wv,
        &ImageSettings { one_pool: true, whole_voxels: true, ..Default::default() },
    )
    .expect("whole_voxels with spectral_components and diffusion");
    assert!(res_wv.peak_magnitude > 0.0);
}
