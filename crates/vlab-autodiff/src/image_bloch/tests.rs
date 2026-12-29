use super::*;
use std::collections::BTreeMap;
use vlab_hardware::concomitant::Concomitant;
use vlab_hardware::girf::{B0Eddy, GradientModelKind, LinearEddy, ThermalDrift};
use vlab_hardware::motion::{DynamicB0Drift, MotionModel};
use vlab_hardware::nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::mt::{Lineshape, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::{Adc, Block, BlockLabels, RfEvent, RfUse};

fn eval_projected_fd(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
    bar_kspace: &[Vec<[f64; 2]>],
) -> f64 {
    let mut perturbed = apply_image_bloch_controls(seq, controls).unwrap();
    if let Some(g) = girf {
        perturbed = g.apply(&perturbed).unwrap();
    }
    let mut sim_set = settings.clone();
    sim_set.include_kspace = true;
    sim_set.recon = vlab_image::ReconMethod::None;
    let res = vlab_image::simulate_image(&perturbed, phantom, &sim_set).unwrap();
    let ks = res.kspace.unwrap();
    let mut proj = 0.0;
    for (rk, rb) in ks.iter().zip(bar_kspace) {
        for (&k, &b) in rk.iter().zip(rb) {
            proj += k[0] * b[0] + k[1] * b[1];
        }
    }
    proj
}

fn test_seq_base() -> Sequence {
    let mut seq = Sequence {
        version: (1, 5, 0),
        definitions: BTreeMap::from([
            ("FOV".into(), "0.08 0.08 0.005".into()),
            ("GradientRasterTime".into(), "1e-5".into()),
            ("RadiofrequencyRasterTime".into(), "1e-6".into()),
        ]),
        blocks: Vec::new(),
        rf: Vec::new(),
        rf_numbers: Vec::new(),
        gradients: Vec::new(),
        adc: Vec::new(),
        adc_phase_mod: Vec::new(),
        signed: false,
        parallel_transmit: false,
        b0_offsets: Vec::new(),
        nominal_gradients: None,
        block_labels: Vec::new(),
        triggers: Vec::new(),
        soft_delays: Vec::new(),
        rf_shims: Vec::new(),
        ptx_rf_waves: std::collections::BTreeMap::new(),
        rotations: Vec::new(),
        nucleus: vlab_primitives::Nucleus::H1,
        object: vlab_pulseq::seq::given::Object::File,
    };
    let dt = 10e-6;
    let b1 = 0.25 / (GAMMA_HZ_PER_T * 2.0 * dt);
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt, b1: vec![(b1, 0.0), (b1, 0.0)] },
        center: Some(dt),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.rf_numbers.push(1);
    seq.gradients.push(vec![(0.0, 0.01), (1e-3, 0.01)]);
    seq.adc.push(Adc { samples: 4, dwell: 2e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 2.0 * dt, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: 1e-3,
        rf: None,
        gradients: [Some(0), None, None],
        adc: None,
    });
    seq.blocks.push(Block { duration: 8e-4, rf: None, gradients: [None; 3], adc: Some(0) });
    seq
}

#[test]
fn reverse_mode_image_bloch_vjp_matches_fd_with_motion_and_girf() {
    let seq = test_seq_base();
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.08, 0.08, 0.005],
        tissues: vec![Tissue::water(1.0, 1.2, 0.06, 0.06)],
        m0: vec![1.0, 0.8, 0.5, 0.9],
        tissue_idx: vec![0; 4],
        b0_hz: vec![15.0, -10.0, 5.0, 20.0],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings {
        one_pool: true,
        motion: Some(MotionModel::Linear {
            velocity_m_s: [0.02, -0.01, 0.0],
            accel_m_s2: [0.0; 3],
        }),
        ..ImageSettings::default()
    };
    let girf = GradientModel {
        name: "test-girf".into(),
        source: "unit-test".into(),
        raster_s: None,
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [5e-6, 5e-6, 5e-6],
            lowpass_hz: [Some(15_000.0), Some(15_000.0), Some(15_000.0)],
            eddy_linear: vec![LinearEddy {
                from_axis: 0,
                to_axis: 0,
                amplitude: 0.03,
                tau_s: 2e-3,
            }],
            eddy_b0: vec![],
        },
    };
    let ctrl =
        ImageBlochControls { rf: vec![[0.7, 0.3]], block_dt_s: Vec::new(), grad_scale: vec![1.0] };
    let bar = vec![vec![[1.0, -0.5]]; 4];
    let ev = image_bloch_forward_vjp_with_options(
        &seq,
        &ph,
        &settings,
        Some(&girf),
        &ctrl,
        &bar,
        ImageBlochVjpOptions { want_rf_wave: true, want_phantom_grad: true },
    )
    .unwrap();

    let h = 1e-6;
    let check = |name: &str, analytic: f64, fd: f64| {
        let tol = 1e-7 * (1.0 + fd.abs());
        assert!(
            (analytic - fd).abs() < tol,
            "{name} mismatch: analytic={analytic:.12e} vs fd={fd:.12e} (diff={:.3e})",
            (analytic - fd).abs()
        );
    };

    // RF scale & phase
    let mut cp = ctrl.clone();
    cp.rf[0][0] += h;
    let mut cm = ctrl.clone();
    cm.rf[0][0] -= h;
    check(
        "rf_scale",
        ev.grad_rf[0][0],
        (eval_projected_fd(&seq, &ph, &settings, Some(&girf), &cp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, Some(&girf), &cm, &bar))
            / (2.0 * h),
    );

    let mut pp = ctrl.clone();
    pp.rf[0][1] += h;
    let mut pm = ctrl.clone();
    pm.rf[0][1] -= h;
    check(
        "rf_phase",
        ev.grad_rf[0][1],
        (eval_projected_fd(&seq, &ph, &settings, Some(&girf), &pp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, Some(&girf), &pm, &bar))
            / (2.0 * h),
    );

    // Grad scale through GIRF + linear eddy + motion
    let mut gp = ctrl.clone();
    gp.grad_scale[0] += h;
    let mut gm = ctrl.clone();
    gm.grad_scale[0] -= h;
    let fd_grad = (eval_projected_fd(&seq, &ph, &settings, Some(&girf), &gp, &bar)
        - eval_projected_fd(&seq, &ph, &settings, Some(&girf), &gm, &bar))
        / (2.0 * h);
    check("grad_scale_girf", ev.grad_grad_scale[0], fd_grad);
    assert!(ev.grad_grad_scale[0].abs() > 1e-4);

    // Per-sample RF waveform gradient (GRAPE!)
    let hw = 1e-9;
    let mut sp = seq.clone();
    sp.rf[0].rf.b1[0].0 += hw;
    let mut sm = seq.clone();
    sm.rf[0].rf.b1[0].0 -= hw;
    let fd_wave = (eval_projected_fd(&sp, &ph, &settings, Some(&girf), &ctrl, &bar)
        - eval_projected_fd(&sm, &ph, &settings, Some(&girf), &ctrl, &bar))
        / (2.0 * hw);
    check("rf_wave_0_bx", ev.grad_rf_wave[0][0][0], fd_wave);

    // Phantom M0 sensitivity
    let mut mp = ph.clone();
    mp.m0[1] += h;
    let mut mm = ph.clone();
    mm.m0[1] -= h;
    let fd_m0 = (eval_projected_fd(&seq, &mp, &settings, Some(&girf), &ctrl, &bar)
        - eval_projected_fd(&seq, &mm, &settings, Some(&girf), &ctrl, &bar))
        / (2.0 * h);
    check("phantom_m0_1", ev.grad_m0[1], fd_m0);
}

#[test]
fn reverse_mode_2pool_mt_multicoil_block_dt_and_poiseuille_flow_matches_fd() {
    let mut seq = test_seq_base();
    // Add a slice-select gradient during RF and a pure delay block to test `block_dt_s`.
    seq.gradients.push(vec![(0.0, 0.005), (20e-6, 0.005)]);
    seq.blocks[0].gradients[2] = Some(1);
    seq.blocks.insert(1, Block { duration: 3.5e-3, rf: None, gradients: [None; 3], adc: None });

    let wm = Tissue {
        m0: 1.0,
        t1: 1.0,
        t2: 0.05,
        t2star: 0.05,
        pools: TwoPool {
            bound_fraction: 0.15,
            k_bound_to_water: 25.0,
            r1_water: 1.0,
            r1_bound: 1.0,
            t2_water: 0.05,
            t2_bound: 10e-6,
            bound_freq_offset_hz: 0.0,
        },
    };
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.04, 0.04, 0.005],
        tissues: vec![wm],
        m0: vec![1.0, 0.9, 0.7, 0.8],
        tissue_idx: vec![0; 4],
        b0_hz: vec![20.0, -15.0, 10.0, -5.0],
        b1_rel: vec![0.9, 1.05, 0.85, 1.1],
        coil_maps: vec![
            vec![[1.0, 0.1], [0.8, -0.2], [0.6, 0.3], [0.9, 0.0]],
            vec![[0.5, -0.4], [0.9, 0.2], [1.0, -0.1], [0.7, 0.3]],
        ],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings {
        one_pool: false,
        lineshape: Lineshape::SuperLorentz,
        dummies: 1,
        motion: Some(MotionModel::PoiseuilleFlow {
            origin_m: [0.0, 0.0, 0.0],
            axis: [1.0, 0.0, 0.0],
            radius_m: 0.025,
            v_max_m_s: 0.08,
            profile_exponent: 2.0,
            pulsatile_amp: 0.25,
            freq_hz: 1.2,
            phase_rad: 0.4,
            periodic_length_m: None,
            reset_on_wrap: false,
        }),
        ..ImageSettings::default()
    };
    let ctrl = ImageBlochControls {
        rf: vec![[0.85, -0.4]],
        block_dt_s: vec![0.0; seq.blocks.len()],
        grad_scale: vec![1.0, 1.0],
    };
    let bar = vec![vec![[0.6, -0.3], [-0.2, 0.8]]; 4];
    let ev = image_bloch_forward_vjp_with_options(
        &seq,
        &ph,
        &settings,
        None,
        &ctrl,
        &bar,
        ImageBlochVjpOptions { want_rf_wave: true, want_phantom_grad: true },
    )
    .unwrap();

    let h = 1e-6;
    let check = |name: &str, analytic: f64, fd: f64| {
        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (analytic - fd).abs() < tol,
            "{name} mismatch: analytic={analytic:.12e} vs fd={fd:.12e} (diff={:.3e})",
            (analytic - fd).abs()
        );
    };

    // RF scale & phase (2-pool Super-Lorentz MT + dummies + multi-coil + PoiseuilleFlow!)
    let mut cp = ctrl.clone();
    cp.rf[0][0] += h;
    let mut cm = ctrl.clone();
    cm.rf[0][0] -= h;
    check(
        "2pool_rf_scale",
        ev.grad_rf[0][0],
        (eval_projected_fd(&seq, &ph, &settings, None, &cp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &cm, &bar))
            / (2.0 * h),
    );

    let mut pp = ctrl.clone();
    pp.rf[0][1] += h;
    let mut pm = ctrl.clone();
    pm.rf[0][1] -= h;
    check(
        "2pool_rf_phase",
        ev.grad_rf[0][1],
        (eval_projected_fd(&seq, &ph, &settings, None, &pp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &pm, &bar))
            / (2.0 * h),
    );

    // Pure delay block duration sensitivity (includes relaxation + B0 + downstream flow time shift!)
    let hd = 1e-7;
    let mut dp = ctrl.clone();
    dp.block_dt_s[1] += hd;
    let mut dm = ctrl.clone();
    dm.block_dt_s[1] -= hd;
    check(
        "block_dt_1",
        ev.grad_block_dt_s[1],
        (eval_projected_fd(&seq, &ph, &settings, None, &dp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &dm, &bar))
            / (2.0 * hd),
    );

    // Both gradient scales (phase-encode + slice-select during RF!)
    for g_idx in 0..2 {
        let mut gp = ctrl.clone();
        gp.grad_scale[g_idx] += h;
        let mut gm = ctrl.clone();
        gm.grad_scale[g_idx] -= h;
        check(
            &format!("grad_scale_{g_idx}"),
            ev.grad_grad_scale[g_idx],
            (eval_projected_fd(&seq, &ph, &settings, None, &gp, &bar)
                - eval_projected_fd(&seq, &ph, &settings, None, &gm, &bar))
                / (2.0 * h),
        );
    }
}

#[test]
fn reverse_mode_image_bloch_optimization_converges_on_multicoil_moving_phantom() {
    let seq = test_seq_base();
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.08, 0.08, 0.005],
        tissues: vec![Tissue::water(1.0, 0.9, 0.08, 0.08)],
        m0: vec![1.0, 0.7, 0.5, 0.9],
        tissue_idx: vec![0; 4],
        b0_hz: vec![-25.0, 10.0, 20.0, -5.0],
        b1_rel: vec![0.9, 1.0, 1.1, 0.95],
        coil_maps: vec![
            vec![[1.0, 0.1], [0.8, -0.2], [0.6, 0.3], [0.9, 0.0]],
            vec![[0.5, -0.4], [1.0, 0.2], [0.7, 0.5], [0.8, -0.1]],
        ],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings {
        one_pool: true,
        motion: Some(MotionModel::Linear {
            velocity_m_s: [0.05, -0.03, 0.0],
            accel_m_s2: [0.0; 3],
        }),
        ..ImageSettings::default()
    };
    let true_ctrl = ImageBlochControls {
        rf: vec![[0.82, 0.55]],
        block_dt_s: Vec::new(),
        grad_scale: Vec::new(),
    };
    let target_seq = apply_image_bloch_controls(&seq, &true_ctrl).unwrap();
    let mut sim_set = settings.clone();
    sim_set.include_kspace = true;
    sim_set.recon = vlab_image::ReconMethod::None;
    let target_ks = vlab_image::simulate_image(&target_seq, &ph, &sim_set).unwrap().kspace.unwrap();

    let prob = ImageBlochProblem {
        seq: &seq,
        phantom: &ph,
        settings,
        girf: None,
        fixed: ImageBlochControls::default(),
        target_kspace: target_ks,
        lower: vec![0.1, -std::f64::consts::PI],
        upper: vec![3.0, std::f64::consts::PI],
    };
    let cfg = crate::OptimConfig {
        method: crate::Method::LbfgsB,
        max_iters: 30,
        grad_tol: 1e-10,
        ..crate::OptimConfig::default()
    };
    let res = crate::optimize(&prob, &[0.45, -0.25], &cfg).unwrap();
    assert!(
        res.final_loss < 1e-10 * res.initial_loss.max(1.0),
        "expected convergence: init={:.3e} final={:.3e}",
        res.initial_loss,
        res.final_loss
    );
    assert!((res.x[0] - 0.82).abs() < 1e-5, "scale={}", res.x[0]);
    assert!((res.x[1] - 0.55).abs() < 1e-5, "phase={}", res.x[1]);
}

#[test]
fn reverse_mode_image_bloch_concomitant_nonlinear_flow_field_and_phantom_grads_match_fd() {
    let seq = test_seq_base();
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.08, 0.08, 0.005],
        tissues: vec![Tissue::water(1.0, 0.8, 0.07, 0.07)],
        m0: vec![1.0, 0.8, 0.6, 0.9],
        tissue_idx: vec![0; 4],
        b0_hz: vec![15.0, -20.0, 35.0, -10.0],
        b1_rel: vec![0.92, 1.05, 0.88, 1.0],
        ..ImagePhantom::default()
    };
    let flow_field = MotionModel::FlowField {
        dims: [2, 2, 2],
        origin_m: [-0.05, -0.05, -0.01],
        voxel_m: [0.1, 0.1, 0.02],
        velocity_m_s: vec![
            [0.08, 0.02, 0.0],
            [0.04, -0.05, 0.01],
            [-0.02, 0.06, 0.0],
            [0.05, 0.01, -0.01],
            [0.08, 0.02, 0.0],
            [0.04, -0.05, 0.01],
            [-0.02, 0.06, 0.0],
            [0.05, 0.01, -0.01],
        ],
        pulsatile_amp: 0.25,
        freq_hz: 1.5,
        phase_rad: 0.3,
        rk4_step_s: 1e-3,
        periodic_box_m: None,
        reset_on_wrap: false,
    };
    let nl = NonlinearFields {
        static_b0_hz: vec![vlab_hardware::nonlinear::PolyTerm {
            px: 2,
            py: 0,
            pz: 0,
            coeff: 2500.0,
        }],
        gradient_axes: [
            vec![vlab_hardware::nonlinear::PolyTerm { px: 2, py: 0, pz: 0, coeff: 1.5 }],
            Vec::new(),
            Vec::new(),
        ],
        ..NonlinearFields::default()
    };
    let settings = ImageSettings {
        one_pool: true,
        field_t: 1.5,
        concomitant: Some(Concomitant::new(1.5, 0.5).unwrap()),
        nonlinear: Some(nl),
        motion: Some(flow_field),
        ..ImageSettings::default()
    };
    let ctrl = ImageBlochControls {
        rf: vec![[1.1, 0.25]],
        block_dt_s: vec![0.0; seq.blocks.len()],
        grad_scale: vec![1.0],
    };
    let bar = vec![vec![[0.7, -0.4]]; 4];
    let ev = image_bloch_forward_vjp_with_options(
        &seq,
        &ph,
        &settings,
        None,
        &ctrl,
        &bar,
        ImageBlochVjpOptions { want_rf_wave: false, want_phantom_grad: true },
    )
    .unwrap();

    let h = 1e-6;
    let check = |name: &str, an: f64, fd: f64| {
        let tol = 1e-6 * (1.0 + fd.abs());
        assert!(
            (an - fd).abs() < tol,
            "{name}: analytic={an:.12e} vs fd={fd:.12e} (diff={:.3e})",
            (an - fd).abs()
        );
    };
    // grad_scale through Concomitant + Nonlinear + FlowField!
    let mut gp = ctrl.clone();
    gp.grad_scale[0] += h;
    let mut gm = ctrl.clone();
    gm.grad_scale[0] -= h;
    check(
        "grad_scale_conc_nl_flow",
        ev.grad_grad_scale[0],
        (eval_projected_fd(&seq, &ph, &settings, None, &gp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &gm, &bar))
            / (2.0 * h),
    );
    // Phantom b0_hz and b1_rel gradients on voxel 2
    let mut php = ph.clone();
    let mut phm = ph.clone();
    php.b0_hz[2] += 1e-4;
    phm.b0_hz[2] -= 1e-4;
    check(
        "grad_b0_hz[2]",
        ev.grad_b0_hz[2],
        (eval_projected_fd(&seq, &php, &settings, None, &ctrl, &bar)
            - eval_projected_fd(&seq, &phm, &settings, None, &ctrl, &bar))
            / 2e-4,
    );
    let mut phb1p = ph.clone();
    let mut phb1m = ph.clone();
    phb1p.b1_rel[2] += h;
    phb1m.b1_rel[2] -= h;
    check(
        "grad_b1_rel[2]",
        ev.grad_b1_rel[2],
        (eval_projected_fd(&seq, &phb1p, &settings, None, &ctrl, &bar)
            - eval_projected_fd(&seq, &phb1m, &settings, None, &ctrl, &bar))
            / (2.0 * h),
    );
}

#[test]
fn reverse_mode_image_bloch_rejects_adversarial_inputs() {
    let seq = test_seq_base();
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.08, 0.08, 0.005],
        tissues: vec![Tissue::water(1.0, 0.8, 0.08, 0.08)],
        m0: vec![1.0; 4],
        tissue_idx: vec![0; 4],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings::default();
    let ok_ctrl = ImageBlochControls::nominal(&seq);
    let ok_bar = vec![vec![[1.0, 0.0]]; 4];

    // Non-finite RF control
    let mut bad_nan = ok_ctrl.clone();
    bad_nan.rf[0][0] = f64::NAN;
    assert!(image_bloch_forward_vjp(&seq, &ph, &settings, None, &bad_nan, &ok_bar).is_err());

    // Mismatched bar_kspace sample length
    let bad_bar = vec![vec![[1.0, 0.0]]; 2];
    assert!(image_bloch_forward_vjp(&seq, &ph, &settings, None, &ok_ctrl, &bad_bar).is_err());

    // Negative resulting block duration
    let mut bad_dt = ok_ctrl.clone();
    bad_dt.block_dt_s[1] = -10.0;
    assert!(image_bloch_forward_vjp(&seq, &ph, &settings, None, &bad_dt, &ok_bar).is_err());

    // Wrong rf controls count
    let bad_len = ImageBlochControls { rf: Vec::new(), ..ok_ctrl };
    assert!(image_bloch_forward_vjp(&seq, &ph, &settings, None, &bad_len, &ok_bar).is_err());

    // Mismatched target_kspace on ImageBlochProblem returns Usage error cleanly
    let bad_prob = ImageBlochProblem {
        seq: &seq,
        phantom: &ph,
        settings,
        girf: None,
        fixed: ImageBlochControls::default(),
        target_kspace: vec![vec![[0.0, 0.0]]; 2],
        lower: vec![0.1, -std::f64::consts::PI],
        upper: vec![2.0, std::f64::consts::PI],
    };
    assert!(bad_prob.evaluate(&[1.0, 0.0]).is_err());
}

#[test]
fn reverse_mode_image_bloch_multi_rf_and_tof_inflow_reset_match_fd() {
    // Two RF pulses separated by a wait long enough for fast blood (reset_on_wrap=true)
    // to refresh to REST6 between RF0 and RF1: RF0's gradient must be ZERO for fresh blood
    // and NON-ZERO for static tissue, matching central FD to < 1e-6!
    let mut seq = test_seq_base();
    let dt = 10e-6;
    let b1 = 0.25 / (GAMMA_HZ_PER_T * 2.0 * dt);
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt, b1: vec![(b1, 0.0), (b1, 0.0)] },
        center: Some(dt),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.rf_numbers.push(2);
    // Sequence: RF0 -> 10 ms wait (blood wraps!) -> RF1 -> grad -> ADC
    seq.blocks = vec![
        Block { duration: 2.0 * dt, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 10e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 2.0 * dt, rf: Some(1), gradients: [None; 3], adc: None },
        Block { duration: 1e-3, rf: None, gradients: [Some(0), None, None], adc: None },
        Block { duration: 8e-4, rf: None, gradients: [None; 3], adc: Some(0) },
    ];
    // Voxel at origin (inside fast blood lumen, wraps during 10 ms wait: v=1.0 m/s -> 10 mm > 5 mm)
    let ph = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.005, 0.005, 0.005],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
        m0: vec![1.0],
        tissue_idx: vec![0],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings {
        one_pool: true,
        motion: Some(MotionModel::PoiseuilleFlow {
            origin_m: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            radius_m: 0.01,
            v_max_m_s: 1.0,
            profile_exponent: 100.0,
            pulsatile_amp: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            periodic_length_m: Some(0.005),
            reset_on_wrap: true,
        }),
        ..ImageSettings::default()
    };
    let ctrl = ImageBlochControls {
        rf: vec![[0.8, 0.3], [0.9, -0.2]],
        block_dt_s: Vec::new(),
        grad_scale: vec![1.0],
    };
    let bar = vec![vec![[0.7, -0.4]]; 4];
    let ev = image_bloch_forward_vjp(&seq, &ph, &settings, None, &ctrl, &bar).unwrap();
    // Because blood refreshed to REST6 between RF0 and RF1, RF0 has zero sensitivity!
    assert!(ev.grad_rf[0][0].abs() < 1e-12 && ev.grad_rf[0][1].abs() < 1e-12);
    // While RF1's gradient matches central FD to < 1e-6!
    let h = 1e-6;
    for k in 0..2 {
        let mut cp = ctrl.clone();
        let mut cm = ctrl.clone();
        cp.rf[1][k] += h;
        cm.rf[1][k] -= h;
        let fd = (eval_projected_fd(&seq, &ph, &settings, None, &cp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &cm, &bar))
            / (2.0 * h);
        assert!(
            (ev.grad_rf[1][k] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "TOF RF1[{k}]: an={} fd={fd}",
            ev.grad_rf[1][k]
        );
    }
}

#[test]
fn image_bloch_vjp_matches_fd_for_dynamic_pulseq_ptx() {
    let text = "\
[VERSION]
major 1
minor 5
revision 1

[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6

[BLOCKS]
1 10 1 0 0 0 0 0
2 50 0 0 0 0 1 0

[RF]
1 1500 1 2 3 50.0 0 0 0 0 0 e

[ADC]
1 4 100000 0 0 0 0 0 0

[SHAPES]
shape_id 1
num_samples 8
1.0
0.8
0.6
0.4
0.2
0.5
0.9
0.3

shape_id 2
num_samples 8
0.0
0.1
0.2
0.0
0.25
0.15
0.05
0.0

shape_id 3
num_samples 8
12.5
37.5
62.5
87.5
12.5
37.5
62.5
87.5
";
    let seq = vlab_pulseq::seq::ptx::parse_ptx(text, 7.0).unwrap();
    let ph = ImagePhantom {
        dims: [2, 1, 1],
        fov_m: [0.04, 0.04, 0.005],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
        m0: vec![1.0, 0.8],
        tissue_idx: vec![0, 0],
        tx_maps: vec![vec![[0.9, 0.1], [0.3, -0.2]], vec![[0.2, 0.4], [0.85, -0.15]]],
        ..ImagePhantom::default()
    };
    let settings = ImageSettings { one_pool: true, ..ImageSettings::default() };
    let ctrl = ImageBlochControls {
        rf: vec![[0.85, 0.25]],
        block_dt_s: Vec::new(),
        grad_scale: Vec::new(),
    };
    let bar = vec![vec![[0.6, -0.5]]; 4];
    let ev = image_bloch_forward_vjp(&seq, &ph, &settings, None, &ctrl, &bar).unwrap();
    let h = 1e-6;
    for k in 0..2 {
        let mut cp = ctrl.clone();
        let mut cm = ctrl.clone();
        cp.rf[0][k] += h;
        cm.rf[0][k] -= h;
        let fd = (eval_projected_fd(&seq, &ph, &settings, None, &cp, &bar)
            - eval_projected_fd(&seq, &ph, &settings, None, &cm, &bar))
            / (2.0 * h);
        assert!(
            (ev.grad_rf[0][k] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "dynamic pTx RF[{k}]: an={} fd={fd}",
            ev.grad_rf[0][k]
        );
    }
}

/// Compare every derivative with central differences of the image engine, and the signal with that
/// of the engine. Returns the largest derivative of each kind, so that a test can see that there was
/// something to compare.
fn check_all(
    name: &str,
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
) -> [f64; 5] {
    let recorded = |controls: &ImageBlochControls, phantom: &ImagePhantom| {
        let mut played = apply_image_bloch_controls(seq, controls).unwrap();
        if let Some(model) = girf {
            played = model.apply(&played).unwrap();
        }
        let mut settings = settings.clone();
        settings.include_kspace = true;
        settings.recon = vlab_image::ReconMethod::None;
        vlab_image::simulate_image(&played, phantom, &settings).unwrap().kspace.unwrap()
    };
    let signal = recorded(controls, phantom);
    let coils = signal[0].len();
    let bar: Vec<Vec<[f64; 2]>> = (0..signal.len())
        .map(|s| {
            let x = |c: usize, k: f64| (1.3 * s as f64 + 0.7 * c as f64 + k).cos();
            (0..coils).map(|c| [x(c, 0.2), x(c, 1.9)]).collect()
        })
        .collect();
    let maps = !phantom.b0_hz.is_empty() && !phantom.b1_rel.is_empty();
    let options = ImageBlochVjpOptions { want_rf_wave: false, want_phantom_grad: maps };
    let ev =
        image_bloch_forward_vjp_with_options(seq, phantom, settings, girf, controls, &bar, options)
            .unwrap();
    for (a, b) in ev.kspace.iter().flatten().zip(signal.iter().flatten()) {
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-12, "{name}: {a:?} is not the signal {b:?}");
    }
    let project = |controls: &ImageBlochControls, phantom: &ImagePhantom| -> f64 {
        let all = recorded(controls, phantom);
        let both = all.iter().flatten().zip(bar.iter().flatten());
        both.map(|(k, b)| k[0] * b[0] + k[1] * b[1]).sum()
    };
    let mut largest = [0.0_f64; 5];
    let mut wrong = Vec::new();
    let mut check = |kind: usize, what: String, exact: f64, fd: f64| {
        largest[kind] = largest[kind].max(exact.abs());
        if (exact - fd).abs() > 2e-6 * (1.0 + fd.abs()) {
            wrong.push(format!("{what}: {exact:.9e} instead of {fd:.9e}"));
        }
    };
    let slope = |change: &dyn Fn(&mut ImageBlochControls, &mut ImagePhantom, f64), h: f64| {
        let at = |by: f64| {
            let (mut c, mut p) = (controls.clone(), phantom.clone());
            change(&mut c, &mut p, by);
            project(&c, &p)
        };
        (at(h) - at(-h)) / (2.0 * h)
    };
    for i in 0..controls.rf.len() {
        for k in 0..2 {
            let fd = slope(&|c, _, by| c.rf[i][k] += by, 1e-6);
            check(0, format!("rf {i} {k}"), ev.grad_rf[i][k], fd);
        }
    }
    for i in 0..controls.block_dt_s.len() {
        // A block that ends with a pulse or a gradient can only become longer.
        let at = |by: f64| {
            let mut c = controls.clone();
            c.block_dt_s[i] += by;
            project(&c, phantom)
        };
        let h = 1e-7;
        let weights = [-25.0, 48.0, -36.0, 16.0, -3.0].iter().enumerate();
        let fd = weights.map(|(k, w)| w * at(k as f64 * h)).sum::<f64>() / (12.0 * h);
        check(1, format!("block {i}"), ev.grad_block_dt_s[i], fd);
    }
    for i in 0..controls.grad_scale.len() {
        let fd = slope(&|c, _, by| c.grad_scale[i] += by, 1e-7);
        check(2, format!("gradient {i}"), ev.grad_grad_scale[i], fd);
    }
    for i in (0..if maps { phantom.m0.len() } else { 0 }).filter(|&i| phantom.m0[i] > 0.0) {
        let fd = slope(&|_, p, by| p.m0[i] += by, 1e-5);
        check(3, format!("m0 {i}"), ev.grad_m0[i], fd);
        let fd = slope(&|_, p, by| p.b0_hz[i] += by, 1e-4);
        check(4, format!("b0 {i}"), ev.grad_b0_hz[i], fd);
        let fd = slope(&|_, p, by| p.b1_rel[i] += by, 1e-6);
        check(3, format!("b1 {i}"), ev.grad_b1_rel[i], fd);
    }
    assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
    largest
}

/// The waits last no whole number of milliseconds: the engine follows a moving spin in steps of at
/// most 1 ms, and a longer block would then get one step more.
/// Excitation in a slice gradient, diffusion gradients around a second pulse, and a readout.
fn diffusion_seq(second: RfUse) -> Sequence {
    let mut seq = test_seq_base();
    seq.rf.clear();
    seq.rf_numbers.clear();
    let sample = 1e-3 / 8.0;
    let mut pulse = |angle: f64, use_: RfUse| {
        let b1 = angle / 360.0 / (GAMMA_HZ_PER_T * 8.0 * sample);
        let rf = Rf { dt: sample, b1: vec![(b1, 0.0); 8] };
        seq.rf.push(RfEvent { delay: 1e-4, rf, center: Some(5e-4), freq: 0.0, use_ });
        seq.rf_numbers.push(seq.rf.len());
    };
    pulse(70.0, RfUse::Excitation);
    pulse(130.0, second);
    let lobe = |top: f64| vec![(0.0, 0.0), (2e-4, top), (2.8e-3, top), (3e-3, 0.0)];
    seq.gradients = vec![
        vec![(0.0, 0.0), (1e-4, 4e-3), (1.1e-3, 4e-3), (1.2e-3, 0.0)],
        lobe(0.022),
        lobe(-0.017),
        lobe(0.012),
        vec![(0.0, 0.0), (1e-4, 2e-3), (9e-4, 2e-3), (1e-3, 0.0)],
    ];
    seq.adc = vec![Adc { samples: 4, dwell: 2e-4, delay: 1e-4, freq: 0.0, phase: 0.3 }];
    let block = |duration, rf, gradients, adc| Block { duration, rf, gradients, adc };
    seq.blocks = vec![
        block(1.2e-3, Some(0), [None, None, Some(0)], None),
        block(4.3e-3, None, [Some(1), Some(2), None], None),
        // Ends with the pulse itself.
        block(1.1e-3, Some(1), [None; 3], None),
        block(3.2e-3, None, [Some(1), Some(3), None], None),
        block(1e-3, None, [Some(4), None, None], Some(0)),
        block(8.4e-3, None, [None, None, Some(3)], None),
    ];
    seq
}

fn diffusing_phantom() -> ImagePhantom {
    ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.08, 0.06, 0.005],
        tissues: vec![Tissue::water(1.0, 0.9, 0.05, 0.05)],
        m0: vec![1.0, 0.8, 0.5, 0.9],
        tissue_idx: vec![0; 4],
        b0_hz: vec![15.0, -20.0, 12.0, -9.0],
        b1_rel: vec![0.95, 1.05, 0.9, 1.0],
        diffusion_tensor_um2_ms: vec![
            [1.0, 0.7, 0.9, 0.1, -0.2, 0.05],
            [2.0, 2.0, 2.0, 0.0, 0.0, 0.0],
            [0.0; 6],
            [1.7, 0.3, 0.4, 0.2, 0.0, 0.1],
        ],
        ..ImagePhantom::default()
    }
}

fn controls_for(seq: &Sequence, block_dt: bool) -> ImageBlochControls {
    let mut c = ImageBlochControls::nominal(seq);
    c.rf.iter_mut().enumerate().for_each(|(i, rf)| *rf = [0.9 + 0.05 * i as f64, 0.3 * i as f64]);
    c.grad_scale.iter_mut().enumerate().for_each(|(i, s)| *s = 1.0 - 0.1 * i as f64);
    if !block_dt {
        c.block_dt_s.clear();
    }
    c
}

/// Longer blocks and stronger gradients weigh the diffusion more. The way back left this out: 3.146
/// per second instead of 2.637 for the second block of the spin echo. A block that ends with its
/// pulse had 0.0 instead of -87.7.
#[test]
fn diffusion_counts_in_the_derivatives() {
    let settings = ImageSettings { one_pool: true, dummies: 1, ..ImageSettings::default() };
    let phantom = diffusing_phantom();
    let seq = diffusion_seq(RfUse::Refocusing);
    let controls = controls_for(&seq, true);
    check_all("spin echo", &seq, &phantom, &settings, None, &controls);
    let still = ImagePhantom { diffusion_tensor_um2_ms: Vec::new(), ..phantom.clone() };
    check_all("without diffusion", &seq, &still, &settings, None, &controls);

    let nonlinear = NonlinearFields {
        gradient_axes: [
            vec![PolyTerm { px: 2, py: 0, pz: 0, coeff: 2.0 }],
            vec![PolyTerm { px: 1, py: 1, pz: 0, coeff: -1.5 }],
            Vec::new(),
        ],
        ..NonlinearFields::default()
    };
    let curved = ImageSettings { nonlinear: Some(nonlinear.clone()), ..settings.clone() };
    check_all("curved gradients", &seq, &phantom, &curved, None, &controls);
    let moving = ImageSettings {
        motion: Some(MotionModel::Linear {
            velocity_m_s: [0.05, -0.04, 0.01],
            accel_m_s2: [0.0; 3],
        }),
        ..curved
    };
    let no_dt = controls_for(&seq, false);
    check_all("curved gradients under motion", &seq, &phantom, &moving, None, &no_dt);
    let refused = image_bloch_forward_vjp(&seq, &phantom, &moving, None, &controls, &[]);
    assert!(refused.unwrap_err().to_string().contains("block_dt_s"));

    // Three excitations with a stimulated echo: diffusion works on what lies along B0 too.
    let mut three = diffusion_seq(RfUse::Excitation);
    three.blocks.insert(3, three.blocks[2].clone());
    three.blocks.insert(3, Block { rf: None, duration: 6e-3, ..three.blocks[2].clone() });
    let echo = ImageSettings { stimulated_echo: true, dummies: 0, ..settings };
    let controls = controls_for(&three, true);
    check_all("stimulated echo", &three, &phantom, &echo, None, &controls);
}

/// The place in an asymmetric coil counts from its centre at `z0`. The derivative took `z + z0`.
/// At scale zero a gradient still has a derivative through its product with another.
#[test]
fn concomitant_fields_count_in_the_derivatives() {
    let seq = diffusion_seq(RfUse::Refocusing);
    let phantom = diffusing_phantom();
    let concomitant = Concomitant { b0_t: 0.55, alpha: 0.4, z0_m: [0.12, 0.1] };
    let settings = ImageSettings {
        one_pool: true,
        field_t: 0.55,
        concomitant: Some(concomitant),
        ..ImageSettings::default()
    };
    let mut controls = controls_for(&seq, true);
    check_all("asymmetric coil", &seq, &phantom, &settings, None, &controls);
    controls.grad_scale[0] = 0.0;
    controls.grad_scale[2] = 0.0;
    controls.rf[1][0] = 0.0;
    check_all("controls at zero", &seq, &phantom, &settings, None, &controls);
    let moving = ImageSettings {
        motion: Some(MotionModel::Linear {
            velocity_m_s: [0.05, -0.04, 0.03],
            accel_m_s2: [0.0; 3],
        }),
        ..settings
    };
    check_all("controls at zero under motion", &seq, &phantom, &moving, None, &controls);
}

/// A longer block moves what comes later in its repetition and all later repetitions, but not the
/// blocks that a repetition leaves out, and a field that follows the repetition starts anew with it.
#[test]
fn durations_shift_what_comes_later() {
    let mut seq = diffusion_seq(RfUse::Refocusing);
    seq.blocks.insert(0, Block { duration: 5.3e-3, rf: None, gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 3.4e-3, rf: None, gradients: [None; 3], adc: None });
    let phantom = ImagePhantom {
        coil_maps: vec![
            vec![[1.0, 0.1], [0.8, -0.2], [0.6, 0.3], [0.9, 0.0]],
            vec![[0.5, -0.4], [0.9, 0.2], [1.0, -0.1], [0.7, 0.3]],
        ],
        ..diffusing_phantom()
    };
    let drift = DynamicB0Drift {
        base_hz: 8.0,
        grad_hz_per_m: [60.0, -40.0, 0.0],
        freq_hz: 3.0,
        phase_rad: 0.4,
        ..DynamicB0Drift::default()
    };
    let shim = NonlinearFields {
        dynamic_b0: vec![DynamicB0Channel {
            name: "shim".into(),
            terms: vec![PolyTerm { px: 1, py: 0, pz: 0, coeff: 900.0 }],
            waveform: vec![(0.0, 0.2), (1.1e-2, 1.0), (4e-2, -0.5)],
        }],
        ..NonlinearFields::default()
    };
    let motion =
        MotionModel::Linear { velocity_m_s: [0.2, -0.1, 0.0], accel_m_s2: [0.5, 0.0, 0.0] };
    let still = ImageSettings { one_pool: true, dummies: 3, ..ImageSettings::default() };
    let with_shim = ImageSettings { nonlinear: Some(shim), ..still.clone() };
    let with_drift = ImageSettings { b0_drift: Some(drift), ..still.clone() };
    let moving = ImageSettings { motion: Some(motion), ..with_drift.clone() };
    for once in [false, true] {
        if once {
            seq.block_labels = vec![BlockLabels::default(); seq.blocks.len()];
            seq.block_labels[0].once = 1;
            seq.block_labels.last_mut().unwrap().once = 2;
        }
        let controls = controls_for(&seq, true);
        for (name, settings) in
            [("still", &still), ("shim", &with_shim), ("drift", &with_drift), ("moving", &moving)]
        {
            let name = format!("{name}, with blocks for one repetition: {once}");
            check_all(&name, &seq, &phantom, settings, None, &controls);
        }
    }
}

/// The maps between the voxels: a spin that moves or lies off the centre of its voxel takes the
/// field from several voxels. The derivative gave everything to the voxel where the spin started.
#[test]
fn map_derivatives_follow_the_place_of_the_spin() {
    let seq = diffusion_seq(RfUse::Refocusing);
    let phantom = diffusing_phantom();
    let controls = controls_for(&seq, false);
    let points =
        ImageSettings { one_pool: true, sub_voxels: [3, 2, 1], ..ImageSettings::default() };
    check_all("sub-voxels", &seq, &phantom, &points, None, &controls);
    let motion = MotionModel::Linear { velocity_m_s: [1.0, -0.8, 0.0], accel_m_s2: [0.0; 3] };
    let moving = ImageSettings { sub_voxels: [1; 3], motion: Some(motion), ..points };
    check_all("moving", &seq, &phantom, &moving, None, &controls);
}

#[test]
fn a_component_beside_the_water_keeps_out_of_the_derivative_to_m0() {
    let seq = diffusion_seq(RfUse::Refocusing);
    let mut phantom = diffusing_phantom();
    phantom.spectral_components.push(vlab_image::SpectralComponent {
        name: "fat".into(),
        freq_offset_hz: -440.0,
        m0: vec![0.4, 0.2, 0.6, 0.0],
        tissue: Tissue::water(1.0, 0.37, 0.06, 0.06),
        diffusion_um2_ms: 0.01,
    });
    let settings = ImageSettings { one_pool: true, ..ImageSettings::default() };
    check_all("fat", &seq, &phantom, &settings, None, &controls_for(&seq, true));
}

/// A gradient model mixes the axes, adds a field of its own and drifts. Two gradients of the same
/// shape in different pulses stay two controls.
#[test]
fn gradient_model_counts_in_the_derivatives() {
    let mut seq = diffusion_seq(RfUse::Refocusing);
    seq.gradients.push(seq.gradients[0].clone());
    seq.blocks[2].duration = 1.2e-3;
    seq.blocks[2].gradients[2] = Some(5);
    let phantom = diffusing_phantom();
    let eddy = |amplitude| LinearEddy { from_axis: 0, to_axis: 1, amplitude, tau_s: 4e-3 };
    let model = GradientModel {
        name: "test".into(),
        source: "test".into(),
        raster_s: None,
        steady_state: false,
        thermal_drift: Some(ThermalDrift {
            start_time_s: 1.0,
            b0_offset_hz: 3.0,
            b0_hz_per_s: 2.0,
            grad_gain_per_s: [0.01, 0.0, -0.02],
            grad_offset_t_per_m_per_s: [1e-5, 0.0, 2e-5],
        }),
        kind: GradientModelKind::Parametric {
            scale: [1.0, 0.99, 1.01],
            delay_s: [2e-6, 0.0, 1e-6],
            lowpass_hz: [Some(20_000.0), None, None],
            eddy_linear: vec![eddy(0.02)],
            eddy_b0: vec![B0Eddy { from_axis: 0, hz_per_t_per_m: 300.0, tau_s: 5e-3 }],
        },
    };
    let mut controls = controls_for(&seq, false);
    controls.grad_scale[5] = controls.grad_scale[0];
    let settings = ImageSettings { one_pool: true, dummies: 1, ..ImageSettings::default() };
    check_all("gradient model", &seq, &phantom, &settings, Some(&model), &controls);
    let motion = MotionModel::Linear { velocity_m_s: [0.1, -0.1, 0.05], accel_m_s2: [0.0; 3] };
    let moving = ImageSettings { motion: Some(motion), ..settings };
    check_all("gradient model and motion", &seq, &phantom, &moving, Some(&model), &controls);
}

/// Under a gradient the engine cuts long RF samples into steps, and a block pulse off resonance
/// turns within them. The derivative to the samples was all zeros then.
#[test]
fn samples_of_a_pulse_in_a_gradient_have_a_derivative() {
    let phantom = diffusing_phantom();
    let settings = ImageSettings { one_pool: true, ..ImageSettings::default() };
    let mut block_pulse = diffusion_seq(RfUse::Refocusing);
    block_pulse.rf[0].rf = Rf { dt: 1e-3, b1: vec![(4e-6, 1e-6)] };
    block_pulse.rf[0].freq = 230.0;
    for seq in [diffusion_seq(RfUse::Refocusing), block_pulse] {
        let controls = controls_for(&seq, false);
        let bar = vec![vec![[0.8, -0.6]]; 4];
        let options = ImageBlochVjpOptions { want_rf_wave: true, want_phantom_grad: false };
        let ev = image_bloch_forward_vjp_with_options(
            &seq, &phantom, &settings, None, &controls, &bar, options,
        )
        .unwrap();
        for (i, wave) in ev.grad_rf_wave.iter().enumerate() {
            for (j, slope) in wave.iter().enumerate() {
                let h = 1e-10;
                let at = |x: f64, y: f64| {
                    let mut seq = seq.clone();
                    seq.rf[i].rf.b1[j].0 += x;
                    seq.rf[i].rf.b1[j].1 += y;
                    eval_projected_fd(&seq, &phantom, &settings, None, &controls, &bar)
                };
                let fd = [
                    (at(h, 0.0) - at(-h, 0.0)) / (2.0 * h),
                    (at(0.0, h) - at(0.0, -h)) / (2.0 * h),
                ];
                let size = fd[0].hypot(fd[1]);
                assert!(size > 100.0, "nothing to compare: {fd:?}");
                let apart = (slope[0] - fd[0]).hypot(slope[1] - fd[1]);
                assert!(apart < 1e-4 * size, "rf {i} sample {j}: {slope:?} instead of {fd:?}");
            }
        }
    }
}

/// What the way back does not follow, it refuses.
#[test]
fn derivatives_refuse_what_they_leave_out() {
    let seq = diffusion_seq(RfUse::Refocusing);
    let phantom = diffusing_phantom();
    let controls = controls_for(&seq, true);
    let model = GradientModel {
        name: String::new(),
        source: String::new(),
        raster_s: None,
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0; 3],
            delay_s: [0.0; 3],
            lowpass_hz: [None; 3],
            eddy_linear: Vec::new(),
            eddy_b0: Vec::new(),
        },
    };
    let ask = |settings: &ImageSettings, girf: Option<&GradientModel>| {
        image_bloch_forward_vjp(&seq, &phantom, settings, girf, &controls, &[])
            .unwrap_err()
            .to_string()
    };
    let plain = ImageSettings::default();
    assert!(ask(&plain, Some(&model)).contains("block_dt_s together with a gradient model"));
    let compressed = ImageSettings { rf_compression_ut: Some(20.0), ..plain.clone() };
    assert!(ask(&compressed, None).contains("rf_compression_ut"));
    let channels = [(0, vec![vec![[1e-6, 0.0]; 8]])].into();
    let channels = ImageSettings { dynamic_ptx_waves: channels, ..plain };
    assert!(ask(&channels, None).contains("dynamic_ptx_waves"));
}

/// The least-squares problem keeps the block durations and gradient scales that it is given.
#[test]
fn problem_keeps_the_other_controls() {
    let seq = diffusion_seq(RfUse::Refocusing);
    let phantom = diffusing_phantom();
    let settings = ImageSettings { one_pool: true, ..ImageSettings::default() };
    let controls = controls_for(&seq, true);
    let zeros = vec![vec![[0.0; 2]]; 4];
    let target = image_bloch_forward_vjp(&seq, &phantom, &settings, None, &controls, &zeros);
    let problem = ImageBlochProblem {
        seq: &seq,
        phantom: &phantom,
        settings,
        girf: None,
        fixed: controls.clone(),
        target_kspace: target.unwrap().kspace,
        lower: vec![-4.0; 4],
        upper: vec![4.0; 4],
    };
    let loss = problem.evaluate(controls.rf.as_flattened()).unwrap().loss;
    assert!(loss < 1e-25, "{loss}");
}
