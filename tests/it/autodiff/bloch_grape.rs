use super::*;

#[test]
fn rotation_forward_and_vjp_match_bloch_and_finite_differences() {
    // Test across q = 0, small (Taylor branch), boundary q ~ 0.25, and large rotation angles.
    let cases = [
        ((0.0, 0.0), 0.0, 1e-4),
        ((1e-7, -2e-7), 5.0, 1e-5),
        ((8e-6, -5e-6), 120.0, 2e-4),   // near Taylor / general boundary
        ((25e-6, 15e-6), -750.0, 2e-3), // multiple radians
    ];
    let m_in = [0.35, -0.52, 0.78];
    let adj_out = [-0.61, 0.44, 0.29];

    for &(b1, off, dt) in &cases {
        // 1. Forward matches `vlab::bloch::rotate` to machine precision.
        let m_out = rotate_forward(m_in, b1, off, dt);
        let m_ref = bloch::rotate(m_in, b1, off, dt);
        for k in 0..3 {
            assert!(
                (m_out[k] - m_ref[k]).abs() < 1e-14,
                "forward mismatch at {:?}: {} vs {}",
                (b1, off, dt),
                m_out[k],
                m_ref[k]
            );
        }

        // 2. Reverse-mode VJP matches central finite differences on every input.
        let (adj_m, adj_b1, adj_off, adj_dt) = rotation_vjp(b1, off, dt, m_in, adj_out);
        let eval = |m: [f64; 3], b: (f64, f64), o: f64, t: f64| -> f64 {
            let r = rotate_forward(m, b, o, t);
            r[0] * adj_out[0] + r[1] * adj_out[1] + r[2] * adj_out[2]
        };

        let eps = 1e-7;
        for k in 0..3 {
            let mut mp = m_in;
            let mut mm = m_in;
            mp[k] += eps;
            mm[k] -= eps;
            let fd = (eval(mp, b1, off, dt) - eval(mm, b1, off, dt)) / (2.0 * eps);
            assert!((adj_m[k] - fd).abs() < 1e-8, "adj_m[{k}]: {} vs {fd}", adj_m[k]);
        }
        let h_b1 = 1e-11;
        let fd_bx = (eval(m_in, (b1.0 + h_b1, b1.1), off, dt)
            - eval(m_in, (b1.0 - h_b1, b1.1), off, dt))
            / (2.0 * h_b1);
        let fd_by = (eval(m_in, (b1.0, b1.1 + h_b1), off, dt)
            - eval(m_in, (b1.0, b1.1 - h_b1), off, dt))
            / (2.0 * h_b1);
        assert!(
            (adj_b1.0 - fd_bx).abs() < 1e-6 * (1.0 + fd_bx.abs()),
            "adj_bx: {} vs {fd_bx}",
            adj_b1.0
        );
        assert!(
            (adj_b1.1 - fd_by).abs() < 1e-6 * (1.0 + fd_by.abs()),
            "adj_by: {} vs {fd_by}",
            adj_b1.1
        );

        let h_off = 1e-5;
        let fd_off =
            (eval(m_in, b1, off + h_off, dt) - eval(m_in, b1, off - h_off, dt)) / (2.0 * h_off);
        assert!(
            (adj_off - fd_off).abs() < 1e-8 * (1.0 + fd_off.abs()),
            "adj_off: {adj_off} vs {fd_off}"
        );

        let h_dt = 1e-9;
        let fd_dt =
            (eval(m_in, b1, off, dt + h_dt) - eval(m_in, b1, off, dt - h_dt)) / (2.0 * h_dt);
        assert!((adj_dt - fd_dt).abs() < 1e-7 * (1.0 + fd_dt.abs()), "adj_dt: {adj_dt} vs {fd_dt}");
    }
}

#[test]
fn relax_op_vjp_matches_finite_differences_for_dt_and_r1_r2() {
    for tissue in [csf_water(), wm_two_pool()] {
        let s_in = [0.42, -0.31, -0.65, 0.08, -0.05, 0.25];
        let adj_out = [0.7, -0.3, 0.9, 0.15, -0.22, 0.55];
        let dt = 0.035;

        let op = RelaxOp::new(&tissue.pools, dt);
        let s_out = op.apply(s_in);
        let (adj_s, adj_dt) = op.vjp(s_out, adj_out);
        let (adj_r1, adj_r2) = op.vjp_r1_r2_water(s_in, s_out, adj_out);

        let dot6 = |a: [f64; 6], b: [f64; 6]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

        // Check dt derivative.
        let h = 1e-7;
        let fp = dot6(RelaxOp::new(&tissue.pools, dt + h).apply(s_in), adj_out);
        let fm = dot6(RelaxOp::new(&tissue.pools, dt - h).apply(s_in), adj_out);
        let fd_dt = (fp - fm) / (2.0 * h);
        assert!((adj_dt - fd_dt).abs() < 1e-8 * (1.0 + fd_dt.abs()), "adj_dt: {adj_dt} vs {fd_dt}");

        // Check state derivative.
        for k in 0..6 {
            let mut sp = s_in;
            let mut sm = s_in;
            sp[k] += h;
            sm[k] -= h;
            let fd = (dot6(op.apply(sp), adj_out) - dot6(op.apply(sm), adj_out)) / (2.0 * h);
            assert!((adj_s[k] - fd).abs() < 1e-8, "adj_s[{k}]: {} vs {fd}", adj_s[k]);
        }

        // Check R1_water and R2_water derivatives.
        let mut p_plus = tissue.pools;
        let mut p_minus = tissue.pools;
        p_plus.r1_water += h;
        p_minus.r1_water -= h;
        let fd_r1 = (dot6(RelaxOp::new(&p_plus, dt).apply(s_in), adj_out)
            - dot6(RelaxOp::new(&p_minus, dt).apply(s_in), adj_out))
            / (2.0 * h);
        assert!((adj_r1 - fd_r1).abs() < 1e-8 * (1.0 + fd_r1.abs()), "adj_r1: {adj_r1} vs {fd_r1}");

        let mut p2_plus = tissue.pools;
        let mut p2_minus = tissue.pools;
        let r2 = 1.0 / tissue.pools.t2_water;
        p2_plus.t2_water = 1.0 / (r2 + h);
        p2_minus.t2_water = 1.0 / (r2 - h);
        let fd_r2 = (dot6(RelaxOp::new(&p2_plus, dt).apply(s_in), adj_out)
            - dot6(RelaxOp::new(&p2_minus, dt).apply(s_in), adj_out))
            / (2.0 * h);
        assert!((adj_r2 - fd_r2).abs() < 1e-8 * (1.0 + fd_r2.abs()), "adj_r2: {adj_r2} vs {fd_r2}");
    }
}

#[test]
fn pulse_forward_and_vjp_match_vlab_mt_lorentz_and_super_lorentz() {
    let wm = wm_two_pool();
    let rf = hs1(2e-3, 1500.0, 3.0, 10e-6, 100e-6); // 20 samples
    let scale = 0.85;
    let offset = -180.0; // +180 Hz spin in bloch sign
    let initial = [0.1, -0.2, 0.9, 0.0, 0.0, 0.85];
    let adj_out = [0.4, -0.7, 0.5, 0.0, 0.0, 0.8];

    // 1. Lorentzian 2-pool forward matches `vlab::mt::TwoPool::pulse_along`.
    let s_ad = pulse_forward(&wm.pools, Lineshape::Lorentz, initial, &rf, scale, |_| offset, None);
    let s_ref = wm.pools.pulse_along(mt::unpack(&initial), &rf, scale, |_| offset);
    let s_ref6 = mt::pack(&s_ref);
    for k in 0..6 {
        assert!(
            (s_ad[k] - s_ref6[k]).abs() < 1e-13,
            "Lorentz forward mismatch[{k}]: {} vs {}",
            s_ad[k],
            s_ref6[k]
        );
    }

    // 2. Super-Lorentzian 2-pool forward (off-resonance block pulse) matches `vlab::mt::TwoPool::pulse_super_lorentz`.
    let mt_block = Rf { dt: 195e-6, b1: vec![(8e-6, 2e-6); 5] };
    let off_mt = -2200.0;
    let s_sl_ad = pulse_forward(
        &wm.pools,
        Lineshape::SuperLorentz,
        REST6,
        &mt_block,
        scale,
        |_| off_mt,
        None,
    );
    // Each works out the mean of the line over the spectrum in its own way. That the equations are
    // the same to rounding is tested in `src/autodiff/absorption.rs`.
    let s_sl_ref = mt::pack(&wm.pools.pulse_super_lorentz(mt::REST, &mt_block, scale, off_mt));
    for k in 0..6 {
        assert!(
            (s_sl_ad[k] - s_sl_ref[k]).abs() < 1e-4 * (1.0 - s_sl_ref[5]),
            "Super-Lorentz forward mismatch[{k}]: {} vs {}",
            s_sl_ad[k],
            s_sl_ref[k]
        );
    }

    // 3. Exact VJP check for BOTH Lorentzian and Super-Lorentzian w.r.t. every RF sample, scale, offset, dt.
    for (lineshape, test_rf, off) in
        [(Lineshape::Lorentz, &rf, offset), (Lineshape::SuperLorentz, &mt_block, off_mt)]
    {
        let (sf, pg) = pulse_vjp(
            &wm.pools,
            initial,
            test_rf,
            PulseVjpConfig {
                lineshape,
                scale,
                absorbed: None,
                want_b1: true,
                want_offset_vec: true,
                want_r1_r2: true,
            },
            |_| off,
            adj_out,
        );
        let loss = |r: &Rf, sc: f64, o: f64| -> f64 {
            let s = pulse_forward(&wm.pools, lineshape, initial, r, sc, |_| o, None);
            s.iter().zip(adj_out).map(|(a, b)| a * b).sum()
        };
        assert!(
            (sf[2]
                - pulse_forward(&wm.pools, lineshape, initial, test_rf, scale, |_| off, None)[2])
                .abs()
                < 1e-15
        );

        // Check scale derivative.
        let h = 1e-7;
        let fd_sc = (loss(test_rf, scale + h, off) - loss(test_rf, scale - h, off)) / (2.0 * h);
        assert!(
            (pg.adj_scale - fd_sc).abs() < 1e-7 * (1.0 + fd_sc.abs()),
            "{lineshape:?} adj_scale: {} vs {fd_sc}",
            pg.adj_scale
        );

        // Check offset derivative.
        let h_off = 1e-4;
        let fd_off =
            (loss(test_rf, scale, off + h_off) - loss(test_rf, scale, off - h_off)) / (2.0 * h_off);
        let an_off: f64 = pg.adj_offset_per_sample.iter().sum();
        assert!(
            (an_off - fd_off).abs() < 1e-6 * (1.0 + fd_off.abs()),
            "{lineshape:?} adj_offset: {an_off} vs {fd_off}"
        );

        // Check sample duration dt derivative.
        let h_dt = 1e-9;
        let mut rf_p = test_rf.clone();
        let mut rf_m = test_rf.clone();
        rf_p.dt += h_dt;
        rf_m.dt -= h_dt;
        let fd_dt = (loss(&rf_p, scale, off) - loss(&rf_m, scale, off)) / (2.0 * h_dt);
        assert!(
            (pg.adj_dt - fd_dt).abs() < 1e-6 * (1.0 + fd_dt.abs()),
            "{lineshape:?} adj_dt: {} vs {fd_dt}",
            pg.adj_dt
        );

        // Check per-sample complex B1 gradient on first, middle, last sample.
        let h_b1 = 1e-10;
        for &idx in &[0, test_rf.b1.len() / 2, test_rf.b1.len() - 1] {
            let mut rp = test_rf.clone();
            let mut rm = test_rf.clone();
            rp.b1[idx].0 += h_b1;
            rm.b1[idx].0 -= h_b1;
            let fdx = (loss(&rp, scale, off) - loss(&rm, scale, off)) / (2.0 * h_b1);
            assert!(
                (pg.adj_b1[idx].0 - fdx).abs() < 1e-6 * (1.0 + fdx.abs()),
                "{lineshape:?} adj_b1[{idx}].x: {} vs {fdx}",
                pg.adj_b1[idx].0
            );

            let mut rp = test_rf.clone();
            let mut rm = test_rf.clone();
            rp.b1[idx].1 += h_b1;
            rm.b1[idx].1 -= h_b1;
            let fdy = (loss(&rp, scale, off) - loss(&rm, scale, off)) / (2.0 * h_b1);
            assert!(
                (pg.adj_b1[idx].1 - fdy).abs() < 1e-6 * (1.0 + fdy.abs()),
                "{lineshape:?} adj_b1[{idx}].y: {} vs {fdy}",
                pg.adj_b1[idx].1
            );
        }
    }
}

#[test]
fn steady_state_implicit_adjoint_matches_finite_differences_and_unrolled_cycles() {
    // 2-pool MT steady-state sequence with finite-duration RF, off-resonance carrier, spoilers,
    // and multiple spins — test EVERY parameter type simultaneously!
    let wm = wm_two_pool();
    let gm = gm_two_pool();
    let seq = DiffSequence::new(vec![
        DiffEvent::Rf(RfEventDiff {
            rf: Rf { dt: 250e-6, b1: vec![(4e-6, 1e-6), (7e-6, -2e-6), (5e-6, 1.5e-6)] },
            scale: 1.0,
            phase_rad: 0.35,
            freq_hz: 150.0,
            grad_hz_per_m: [0.0, 0.0, 500.0],
            use_: RfUse::Excitation,
        }),
        DiffEvent::Free(FreeEvent { duration_s: 0.008, moment_cycles_per_m: [400.0, -200.0, 0.0] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.2, demod_k: [400.0, -200.0, 0.0] }),
        DiffEvent::Free(FreeEvent {
            duration_s: 0.032,
            moment_cycles_per_m: [2500.0, 1200.0, 0.0],
        }),
    ]);

    let params = vec![
        ParamSpec {
            name: "scale".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 0.1,
            upper: 2.0,
        },
        ParamSpec {
            name: "phase".into(),
            kind: ParamKind::RfPhase { event: 0 },
            lower: -PI,
            upper: PI,
        },
        ParamSpec {
            name: "freq".into(),
            kind: ParamKind::RfFreq { event: 0 },
            lower: -500.0,
            upper: 500.0,
        },
        ParamSpec {
            name: "b1_1_x".into(),
            kind: ParamKind::RfB1Sample { event: 0, sample: 1, axis: 0 },
            lower: -20e-6,
            upper: 20e-6,
        },
        ParamSpec {
            name: "b1_1_y".into(),
            kind: ParamKind::RfB1Sample { event: 0, sample: 1, axis: 1 },
            lower: -20e-6,
            upper: 20e-6,
        },
        ParamSpec {
            name: "te".into(),
            kind: ParamKind::FreeDuration { event: 1 },
            lower: 0.002,
            upper: 0.02,
        },
        ParamSpec {
            name: "tr_tail".into(),
            kind: ParamKind::FreeDuration { event: 3 },
            lower: 0.01,
            upper: 0.1,
        },
        ParamSpec {
            name: "spoiler_x".into(),
            kind: ParamKind::FreeMoment { event: 3, axis: 0 },
            lower: 0.0,
            upper: 5000.0,
        },
        ParamSpec {
            name: "ro_phase".into(),
            kind: ParamKind::ReadoutPhase { event: 2 },
            lower: -PI,
            upper: PI,
        },
    ];

    let sim_ss = SimConfig {
        spins: 16,
        t2star_points: 5,
        cycles: None, // exact steady-state implicit adjoint!
        lineshape: Lineshape::Lorentz,
        b1_scale: 1.0,
        b0_hz: 0.0,
    };

    let prob = SequenceProblem::new(
        seq.clone(),
        params.clone(),
        vec![("GM".into(), gm), ("WM".into(), wm)],
        vec![
            FieldPoint { b1: 0.8, b0_hz: -60.0, weight: 0.5 },
            FieldPoint { b1: 1.1, b0_hz: 45.0, weight: 0.5 },
        ],
        sim_ss,
        SequenceObjective::Contrast {
            tissue_a: 0,
            tissue_b: 1,
            readout: 0,
            suppress: vec![],
            softmin_beta: 5.0,
        },
        PenaltyConfig {
            rf_energy_weight: 0.02,
            smoothness_weight: 0.005,
            duration_weight: 0.1,
            sar_limit_w_per_kg: Some(0.001), // active hinge so SAR gradient is tested too!
            sar_factor: 2.5,
            sar_weight: 0.5,
            duty_tr_s: 1.0,
        },
    );

    let x0 = prob.initial_x().unwrap();
    let ev = prob.evaluate(&x0).unwrap();

    // Cross-check EVERY gradient component against central finite differences!
    let eps = 1e-6;
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        let h = eps * (1.0 + x0[i].abs());
        xp[i] += h;
        xm[i] -= h;
        let fp = prob.evaluate(&xp).unwrap().loss;
        let fm = prob.evaluate(&xm).unwrap().loss;
        let fd = (fp - fm) / (2.0 * h);
        let rel = (ev.grad[i] - fd).abs() / (1.0 + fd.abs());
        assert!(
            rel < 1e-7,
            "steady-state param '{}' ({i}): analytical={} vs fd={} (rel={rel:.2e})",
            params[i].name,
            ev.grad[i],
            fd
        );
    }

    // Cross-check steady-state implicit adjoint against unrolled 250 transient cycles!
    let cfg_ss = SimConfig { spins: 8, t2star_points: 1, cycles: None, ..sim_ss };
    let cfg_tr = SimConfig { spins: 8, t2star_points: 1, cycles: Some(250), ..sim_ss };
    let want_b1 = vec![false; seq.events.len()];
    let seed = [(0.8, -0.5)];
    let seeds = ReadoutAdjoints { signals: &seed, mz: &[0.0], bz: &[0.0] };
    let opts = BackwardOptions { want_r1_r2: true, want_rf_grad: None };
    let (ev_ss, g_ss) = evaluate_and_vjp(&seq, &wm, &cfg_ss, &want_b1, seeds, opts).unwrap();
    let (ev_tr, g_tr) = evaluate_and_vjp(&seq, &wm, &cfg_tr, &want_b1, seeds, opts).unwrap();
    assert!((ev_ss.signals[0].0 - ev_tr.signals[0].0).abs() < 1e-6);
    assert!((g_ss.rf_scale[0] - g_tr.rf_scale[0]).abs() < 1e-5 * (1.0 + g_ss.rf_scale[0].abs()));
    assert!(
        (g_ss.free_duration[3] - g_tr.free_duration[3]).abs()
            < 1e-5 * (1.0 + g_ss.free_duration[3].abs())
    );
    assert!((g_ss.r1_water - g_tr.r1_water).abs() < 1e-4 * (1.0 + g_ss.r1_water.abs()));
    assert!((g_ss.r2_water - g_tr.r2_water).abs() < 1e-4 * (1.0 + g_ss.r2_water.abs()));
}

#[test]
fn lbfgs_b_recovers_exact_ernst_and_fisp_optimal_angles_in_steady_state() {
    // 1. Short-T2 spoiled GRE (E2 = exp(-20/2) = 4.5e-5 ~ 0): exact SPGR Ernst angle
    //    alpha_E = acos(exp(-TR / T1)) = 9.3356 deg.
    let t1 = 1.5;
    let t2_spgr = 0.002;
    let tr = 0.020;
    let te = 0.001;
    let pulse_dur = 10e-6; // 10 us pulse so finite-pulse T2 relaxation is < 0.5%
    let spgr_tissue = Tissue::water(1.0, t1, t2_spgr, t2_spgr);

    let start_deg = 65.0;
    let make_seq = |te_s: f64| {
        DiffSequence::new(vec![
            DiffEvent::Rf(RfEventDiff::block(pulse_dur, start_deg, 0.0, RfUse::Excitation)),
            DiffEvent::Free(FreeEvent {
                duration_s: te_s - 0.5 * pulse_dur,
                moment_cycles_per_m: [0.0; 3],
            }),
            DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
            DiffEvent::Free(FreeEvent {
                duration_s: tr - te_s - 0.5 * pulse_dur,
                moment_cycles_per_m: [4000.0, 0.0, 0.0],
            }),
        ])
    };

    let params = vec![ParamSpec {
        name: "flip_scale".into(),
        kind: ParamKind::RfScale { event: 0 },
        lower: 0.01,
        upper: 2.0,
    }];
    let sim = SimConfig {
        spins: 32,
        t2star_points: 1,
        cycles: None,
        lineshape: Lineshape::Lorentz,
        b1_scale: 1.0,
        b0_hz: 0.0,
    };

    let prob_spgr = SequenceProblem::new(
        make_seq(te),
        params.clone(),
        vec![("water".into(), spgr_tissue)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        sim,
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    );

    let x0 = prob_spgr.initial_x().unwrap();
    let res = optimize(
        &prob_spgr,
        &x0,
        &OptimConfig { max_iters: 40, grad_tol: 1e-9, ..Default::default() },
    )
    .unwrap();
    let opt_deg = start_deg * prob_spgr.theta_from_x(&res.x)[0];
    let expected_ernst = (-tr / t1).exp().acos().to_degrees();
    assert!(
        (opt_deg - expected_ernst).abs() < 0.05,
        "SPGR Ernst angle {opt_deg:.3} deg vs analytical {expected_ernst:.3} deg (iters={})",
        res.iterations
    );

    let opt_seq = prob_spgr.sequence_at(&res.x).unwrap();
    let ev = evaluate_forward(&opt_seq, &spgr_tissue, &sim).unwrap();
    let mag = ev.signals[0].0.hypot(ev.signals[0].1);
    let e1 = (-tr / t1).exp();
    let a = expected_ernst.to_radians();
    let expected_sig = ((1.0 - e1) * a.sin() / (1.0 - e1 * a.cos())) * (-te / t2_spgr).exp();
    assert!((mag - expected_sig).abs() < 5e-4, "signal {mag:.5} vs Ernst {expected_sig:.5}");

    // 2. Long-T2 gradient-spoiled FISP (T2 = 50 ms, no RF spoiling): transverse coherence shifts
    //    the true optimal flip angle up to the Freeman-Hill FISP optimum (~14.07 deg)!
    let t2_fisp = 0.050;
    let fisp_tissue = Tissue::water(1.0, t1, t2_fisp, t2_fisp);
    let prob_fisp = SequenceProblem::new(
        make_seq(0.004),
        params,
        vec![("fisp".into(), fisp_tissue)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        sim,
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    );
    let res_fisp = optimize(
        &prob_fisp,
        &x0,
        &OptimConfig { max_iters: 40, grad_tol: 1e-9, ..Default::default() },
    )
    .unwrap();
    let fisp_deg = start_deg * prob_fisp.theta_from_x(&res_fisp.x)[0];
    // Analytical Freeman-Hill / Zur FISP maximum for T1=1.5s, T2=50ms, TR=20ms is 14.066 deg.
    assert!(
        (fisp_deg - 14.066).abs() < 0.06,
        "FISP optimal angle {fisp_deg:.3} deg vs Freeman-Hill 14.066 deg"
    );
}

#[test]
fn grape_designs_b1_b0_robust_two_pool_mt_inversion_pulse() {
    // Showcase what MRzero CANNOT do: GRAPE optimisation of a finite-duration 4 ms shaped RF pulse
    // on two-pool MT white matter across B1+ in [0.7, 1.3] and B0 in [-150, +150] Hz!
    let wm = wm_two_pool();
    let n = 40;
    let dt_s = 100e-6; // 4.0 ms total

    let mut points = Vec::new();
    for &b1 in &[0.7, 1.0, 1.3] {
        for &b0 in &[-150.0, 0.0, 150.0] {
            points.push(PulsePoint {
                b1_scale: b1,
                b0_hz: b0,
                pos_m: 0.0,
                weight: 1.0 / 9.0,
                target: PulseObjective::Mz { water_z: -1.0, bound_z: None, bound_weight: 0.0 },
            });
        }
    }

    let prob = PulseProblem {
        tissue: wm,
        lineshape: Lineshape::Lorentz,
        initial: REST6,
        dt_s,
        n_samples: n,
        freq_hz: 0.0,
        grad_hz_per_m: 0.0,
        b1_max_ut: 15.0,
        points,
        penalties: PenaltyConfig {
            rf_energy_weight: 1e-3,
            smoothness_weight: 2e-4,
            ..Default::default()
        },
    };

    // Start from a naive constant-amplitude 3 uT chirp-like seed.
    let mut x0 = Vec::with_capacity(2 * n);
    for i in 0..n {
        let tau = 2.0 * (i as f64 + 0.5) / n as f64 - 1.0;
        let ph = 3.0 * tau * tau;
        x0.push(4.0 * ph.cos());
        x0.push(4.0 * ph.sin());
    }

    let res = optimize(
        &prob,
        &x0,
        &OptimConfig {
            method: Method::LbfgsB,
            max_iters: 80,
            grad_tol: 1e-6,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        res.final_objective < 0.02,
        "expected strong robust inversion, got obj={}",
        res.final_objective
    );
    assert!(res.final_loss < res.initial_loss * 0.05);

    // Every sample must strictly respect the peak B1 cap of 15 uT!
    let rf_opt = prob.rf_from_x(&res.x);
    assert!(rf_opt.peak() * 1e6 <= 15.0 + 1e-9);

    // Cross-check EVERY grid point independently with `vlab::mt::TwoPool::pulse_along`!
    for pt in &prob.points {
        let s = wm.pools.pulse_along(mt::REST, &rf_opt, pt.b1_scale, |_| -pt.b0_hz);
        assert!(
            s.water[2] < -0.75,
            "poor inversion at B1={}, B0={}: Mz={:.3}",
            pt.b1_scale,
            pt.b0_hz,
            s.water[2]
        );
    }
}

#[test]
fn optimized_sequence_exports_valid_pulseq_and_passes_vlab_check() {
    // Optimise an inversion-recovery GRE sequence for GM-WM contrast with CSF suppression
    // and SAR <= 2.0 W/kg, export to Pulseq 1.5.0, parse with `vlab::seq::parse`, and screen with `vlab check`!
    let gm = gm_two_pool();
    let wm = wm_two_pool();
    let csf = csf_water();

    let seq = DiffSequence::new(vec![
        DiffEvent::Rf(RfEventDiff::block(1e-3, 180.0, 0.0, RfUse::Inversion)),
        DiffEvent::Free(FreeEvent { duration_s: 0.5, moment_cycles_per_m: [2000.0, 0.0, 0.0] }),
        DiffEvent::Rf(RfEventDiff::block(0.5e-3, 45.0, 0.0, RfUse::Excitation)),
        DiffEvent::Free(FreeEvent { duration_s: 0.005, moment_cycles_per_m: [0.0; 3] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
        DiffEvent::Free(FreeEvent { duration_s: 2.0, moment_cycles_per_m: [4000.0, 0.0, 0.0] }),
    ]);

    let params = vec![
        ParamSpec {
            name: "ti".into(),
            kind: ParamKind::FreeDuration { event: 1 },
            lower: 0.1,
            upper: 2.5,
        },
        ParamSpec {
            name: "exc_scale".into(),
            kind: ParamKind::RfScale { event: 2 },
            lower: 0.1,
            upper: 2.5,
        },
        ParamSpec {
            name: "td".into(),
            kind: ParamKind::FreeDuration { event: 5 },
            lower: 0.5,
            upper: 4.0,
        },
    ];

    let prob = SequenceProblem::new(
        seq,
        params,
        vec![("GM".into(), gm), ("WM".into(), wm), ("CSF".into(), csf)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        SimConfig {
            spins: 16,
            t2star_points: 1,
            cycles: None,
            lineshape: Lineshape::Lorentz,
            b1_scale: 1.0,
            b0_hz: 0.0,
        },
        SequenceObjective::Contrast {
            tissue_a: 0,
            tissue_b: 1,
            readout: 0,
            suppress: vec![(2, 1.5)], // suppress CSF!
            softmin_beta: 0.0,
        },
        PenaltyConfig {
            sar_limit_w_per_kg: Some(2.0),
            sar_factor: 2.5,
            sar_weight: 5.0,
            duration_weight: 0.002,
            ..Default::default()
        },
    );

    let x0 = prob.initial_x().unwrap();
    let res_lbfgs = optimize(
        &prob,
        &x0,
        &OptimConfig { method: Method::LbfgsB, max_iters: 40, ..Default::default() },
    )
    .unwrap();
    assert!(res_lbfgs.final_loss < res_lbfgs.initial_loss);

    // Also verify Adam descends cleanly on the same problem.
    let res_adam = optimize(
        &prob,
        &x0,
        &OptimConfig {
            method: Method::Adam,
            max_iters: 40,
            learning_rate: 0.05,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res_adam.final_loss < res_adam.initial_loss);

    // Export optimised sequence to Pulseq 1.5.0 and verify round-trip through `seq::parse` and `safety::check`!
    let seq_opt = prob.sequence_at(&res_lbfgs.x).unwrap();
    let pulseq_text = seq_opt.to_pulseq_text().unwrap();
    let parsed = seq::parse(&pulseq_text, 7.0).unwrap();
    assert!(parsed.signed, "exported Pulseq file must have a valid MD5 signature");
    assert_eq!(parsed.adc.len(), 1);
    assert_eq!(parsed.rf.len(), 2);

    let coil = Coil {
        name: "Nova 7T".into(),
        source: "test".into(),
        sar_factor: Some(2.5),
        sar_local_10g_factor: None,
        transmit_channels: Some(1),
        ..Coil::default()
    };
    let screening = safety::check(&parsed, &coil);
    assert_eq!(
        screening.verdict,
        Verdict::NotRejected,
        "optimised sequence failed safety check: {:?}",
        screening.reasons
    );

    // Also verify `DiffSequence::from_pulseq` re-imports the exported file cleanly.
    let reimported = DiffSequence::from_pulseq(&parsed).unwrap();
    assert_eq!(reimported.readout_count(), 1);
    let _ = block(1e-3, 90.0);
}

#[test]
fn super_lorentz_mt_grape_saturates_bound_pool_while_preserving_water() {
    // Showcase MT-specific pulse optimisation under Super-Lorentzian absorption:
    // design a 4 ms off-resonance (+2 kHz) pulse that strongly saturates the bound pool (Bz -> 0)
    // while keeping on-resonance water unperturbed (Wz -> +1), under peak B1 <= 15 uT.
    let wm = wm_two_pool();
    let n = 20;
    let dt_s = 200e-6;
    let prob = PulseProblem {
        tissue: wm,
        lineshape: Lineshape::SuperLorentz,
        initial: REST6,
        dt_s,
        n_samples: n,
        freq_hz: 2000.0,
        grad_hz_per_m: 0.0,
        b1_max_ut: 15.0,
        points: vec![PulsePoint {
            b1_scale: 1.0,
            b0_hz: 0.0,
            pos_m: 0.0,
            weight: 1.0,
            target: PulseObjective::Mz { water_z: 1.0, bound_z: Some(0.0), bound_weight: 2.0 },
        }],
        penalties: PenaltyConfig { smoothness_weight: 1e-4, ..Default::default() },
    };
    let x0 = vec![1.0; 2 * n]; // weak 1.4 uT initial pulse -> almost no saturation
    let before = prob.states_at(&x0)[0];
    let res = optimize(
        &prob,
        &x0,
        &OptimConfig {
            method: Method::LbfgsB,
            max_iters: 50,
            grad_tol: 1e-7,
            ..Default::default()
        },
    )
    .unwrap();
    let after = prob.states_at(&res.x)[0];
    assert!(res.final_loss < res.initial_loss * 0.25);
    assert!(
        after[5] < before[5] - 0.5,
        "expected strong bound-pool saturation: before Bz={:.3}, after Bz={:.3}",
        before[5],
        after[5]
    );
    assert!(
        after[2] > 0.90,
        "expected water longitudinal magnetisation preserved: Wz={:.3}",
        after[2]
    );
}

#[test]
fn pulse_affine_matches_pulse_forward_across_all_regimes_including_binary_powering() {
    use vlab::autodiff::bloch::pulse_affine;
    let water = Tissue::water(1.0, 1.2, 0.04, 0.04).pools;
    let wm = wm_two_pool().pools;
    let start = [0.31, -0.47, 0.62, 0.09, -0.13, 0.54];

    // Test small `parts` (< threshold) AND large `parts` (binary matrix exponentiation: 2 ms block -> parts=858!).
    let short_rf = Rf { dt: 20e-6, b1: vec![(8e-6, -3e-6), (5e-6, 7e-6)] };
    let long_block = block(2e-3, 180.0); // parts = 200 (1-pool) or 858 (2-pool Lorentz) or 200 (Super-Lorentz)

    for (pools, lineshape, rf, off) in [
        (&water, Lineshape::Lorentz, &short_rf, -120.0),
        (&water, Lineshape::Lorentz, &long_block, 85.0),
        (&wm, Lineshape::Lorentz, &short_rf, -140.0),
        (&wm, Lineshape::Lorentz, &long_block, 110.0),
        (&wm, Lineshape::SuperLorentz, &short_rf, -2200.0),
        (&wm, Lineshape::SuperLorentz, &long_block, -1800.0),
    ] {
        let (a, b) = pulse_affine(pools, lineshape, rf, 0.9, |_| off, None);
        let mut from_aff = b;
        for i in 0..6 {
            for j in 0..6 {
                from_aff[i] += a[i][j] * start[j];
            }
        }
        let from_fwd = pulse_forward(pools, lineshape, start, rf, 0.9, |_| off, None);
        for k in 0..6 {
            assert!(
                (from_aff[k] - from_fwd[k]).abs() < 1e-12,
                "pulse_affine mismatch ({lineshape:?}, len={}, k={k}): {} vs {}",
                rf.b1.len(),
                from_aff[k],
                from_fwd[k]
            );
        }
    }
}

#[test]
fn super_lorentz_multisample_rf_b1_in_sequence_matches_finite_differences() {
    // Adversarial check: multi-sample RF pulse under Super-Lorentzian MT inside a steady-state
    // sequence when differentiating per-sample `RfB1Sample` — must match finite differences!
    let wm = wm_two_pool();
    let seq = DiffSequence::new(vec![
        DiffEvent::Rf(RfEventDiff {
            rf: Rf { dt: 200e-6, b1: vec![(6e-6, 1e-6), (8e-6, -2e-6), (5e-6, 2e-6)] },
            scale: 1.0,
            phase_rad: 0.25,
            freq_hz: 2000.0,
            grad_hz_per_m: [0.0; 3],
            use_: RfUse::Saturation,
        }),
        DiffEvent::Free(FreeEvent { duration_s: 0.010, moment_cycles_per_m: [2000.0, 0.0, 0.0] }),
        DiffEvent::Rf(RfEventDiff::block(0.5e-3, 30.0, 0.0, RfUse::Excitation)),
        DiffEvent::Free(FreeEvent { duration_s: 0.005, moment_cycles_per_m: [0.0; 3] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
        DiffEvent::Free(FreeEvent { duration_s: 0.050, moment_cycles_per_m: [3000.0, 0.0, 0.0] }),
    ]);

    let params = vec![
        ParamSpec {
            name: "b1_0x".into(),
            kind: ParamKind::RfB1Sample { event: 0, sample: 0, axis: 0 },
            lower: -20e-6,
            upper: 20e-6,
        },
        ParamSpec {
            name: "b1_1y".into(),
            kind: ParamKind::RfB1Sample { event: 0, sample: 1, axis: 1 },
            lower: -20e-6,
            upper: 20e-6,
        },
        ParamSpec {
            name: "mt_freq".into(),
            kind: ParamKind::RfFreq { event: 0 },
            lower: 1200.0,
            upper: 5000.0,
        },
        ParamSpec {
            name: "td".into(),
            kind: ParamKind::FreeDuration { event: 5 },
            lower: 0.01,
            upper: 0.2,
        },
    ];
    let prob = SequenceProblem::new(
        seq,
        params.clone(),
        vec![("WM".into(), wm)],
        vec![FieldPoint { b1: 1.0, b0_hz: 50.0, weight: 1.0 }],
        SimConfig {
            spins: 8,
            t2star_points: 1,
            cycles: None,
            lineshape: Lineshape::SuperLorentz,
            b1_scale: 1.0,
            b0_hz: 0.0,
        },
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    );
    let x0 = prob.initial_x().unwrap();
    let ev = prob.evaluate(&x0).unwrap();
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        let h = 1e-6 * (1.0 + x0[i].abs());
        xp[i] += h;
        xm[i] -= h;
        let fd = (prob.evaluate(&xp).unwrap().loss - prob.evaluate(&xm).unwrap().loss) / (2.0 * h);
        let rel = (ev.grad[i] - fd).abs() / (1.0 + fd.abs());
        assert!(
            rel < 1e-7,
            "SuperLorentz seq param '{}': an={} vs fd={} (rel={rel:.2e})",
            params[i].name,
            ev.grad[i],
            fd
        );
    }
}

#[test]
fn adversarial_inputs_return_clean_errors_and_circular_cap_converges() {
    let wm = wm_two_pool();
    let base_seq = DiffSequence::new(vec![
        DiffEvent::Rf(RfEventDiff::block(0.5e-3, 90.0, 0.0, RfUse::Excitation)),
        DiffEvent::Free(FreeEvent { duration_s: 0.010, moment_cycles_per_m: [0.0; 3] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
    ]);

    // 1. Out-of-bounds readout index -> clean Err (no panic).
    let bad_ro = SequenceProblem::new(
        base_seq.clone(),
        vec![ParamSpec {
            name: "s".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 0.1,
            upper: 2.0,
        }],
        vec![("WM".into(), wm)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        SimConfig::default(),
        SequenceObjective::SignalMax { tissue: 0, readout: 5 },
        PenaltyConfig::default(),
    );
    assert!(bad_ro.validate().is_err());

    // 2. Out-of-bounds tissue index -> clean Err.
    let bad_t = SequenceProblem::new(
        base_seq.clone(),
        vec![ParamSpec {
            name: "s".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 0.1,
            upper: 2.0,
        }],
        vec![("WM".into(), wm)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        SimConfig::default(),
        SequenceObjective::Contrast {
            tissue_a: 0,
            tissue_b: 9,
            readout: 0,
            suppress: vec![],
            softmin_beta: 0.0,
        },
        PenaltyConfig::default(),
    );
    assert!(bad_t.validate().is_err());

    // 3. cycles: Some(0) -> clean Err.
    let bad_cyc = SequenceProblem::new(
        base_seq.clone(),
        vec![ParamSpec {
            name: "s".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 0.1,
            upper: 2.0,
        }],
        vec![("WM".into(), wm)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        SimConfig { cycles: Some(0), ..Default::default() },
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    );
    assert!(bad_cyc.validate().is_err());

    // 4. Inverted bounds lower > upper -> clean Err.
    let bad_b = SequenceProblem::new(
        base_seq.clone(),
        vec![ParamSpec {
            name: "s".into(),
            kind: ParamKind::RfScale { event: 0 },
            lower: 2.0,
            upper: 1.0,
        }],
        vec![("WM".into(), wm)],
        vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
        SimConfig::default(),
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    );
    assert!(bad_b.validate().is_err());

    // 5. Negative Free duration -> clean Err.
    let neg_seq = DiffSequence::new(vec![
        DiffEvent::Free(FreeEvent { duration_s: -0.01, moment_cycles_per_m: [0.0; 3] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
    ]);
    assert!(neg_seq.validate().is_err());

    // 6. Negative RfScale exports cleanly to valid signed Pulseq 1.5.0.
    let mut neg_scale_seq = base_seq;
    if let DiffEvent::Rf(ref mut r) = neg_scale_seq.events[0] {
        r.scale = -0.8;
        r.grad_hz_per_m = [0.0, 0.0, 5000.0];
    }
    // The slice gradient needs room to rise before the pulse of the next TR.
    neg_scale_seq
        .events
        .push(DiffEvent::Free(FreeEvent { duration_s: 5e-3, moment_cycles_per_m: [0.0; 3] }));
    let txt = neg_scale_seq.to_pulseq_text().unwrap();
    let parsed = seq::parse(&txt, 7.0).unwrap();
    assert!(parsed.signed);

    // 7. Tight circular peak-B1 cap (3 uT on 1 ms inversion -> hits cap cleanly with no NaN).
    let tight = PulseProblem {
        tissue: Tissue::water(1.0, 1.5, 0.05, 0.05),
        lineshape: Lineshape::Lorentz,
        initial: REST6,
        dt_s: 100e-6,
        n_samples: 10,
        freq_hz: 0.0,
        grad_hz_per_m: 0.0,
        b1_max_ut: 3.0,
        points: vec![PulsePoint {
            b1_scale: 1.0,
            b0_hz: 0.0,
            pos_m: 0.0,
            weight: 1.0,
            target: PulseObjective::Mz { water_z: -1.0, bound_z: None, bound_weight: 0.0 },
        }],
        penalties: PenaltyConfig::default(),
    };
    let x0 = vec![1.0; 20];
    let res = optimize(&tight, &x0, &OptimConfig { max_iters: 30, ..Default::default() }).unwrap();
    assert!(res.final_loss < res.initial_loss);
    assert!(tight.rf_from_x(&res.x).peak() * 1e6 <= 3.0 + 1e-9);
    // NaN x0 rejected cleanly.
    let mut nan_x = x0;
    nan_x[0] = f64::NAN;
    assert!(optimize(&tight, &nan_x, &OptimConfig::default()).is_err());
}
