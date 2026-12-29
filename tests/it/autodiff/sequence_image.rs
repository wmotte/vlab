use super::*;

/// Many cycles take another route than one: pulses become maps, their sensitivities are summed over
/// spins and cycles, and states are recomputed from checkpoints. Finite differences know nothing of
/// that. The pulses are one that all spins share and one whose gradient makes it differ per spin.
#[test]
fn many_transient_cycles_match_finite_differences_with_shared_and_selective_pulses() {
    let shape = |n: usize| -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let u = (i as f64 + 0.5) / n as f64;
                (6e-6 * (PI * u).sin(), 1e-6 * (2.0 * PI * u).sin())
            })
            .collect()
    };
    let pulse = |freq_hz: f64, grad: [f64; 3]| {
        DiffEvent::Rf(RfEventDiff {
            rf: Rf { dt: 5e-5, b1: shape(12) },
            scale: 1.1,
            phase_rad: 0.3,
            freq_hz,
            grad_hz_per_m: grad,
            use_: RfUse::Excitation,
        })
    };
    let seq = DiffSequence::new(vec![
        pulse(90.0, [0.0; 3]),
        DiffEvent::Free(FreeEvent { duration_s: 0.004, moment_cycles_per_m: [0.0; 3] }),
        DiffEvent::Readout(ReadoutEvent { phase_rad: 0.2, demod_k: [150.0, 0.0, 0.0] }),
        pulse(-40.0, [0.0, 0.0, 3e5]),
        DiffEvent::Free(FreeEvent { duration_s: 0.012, moment_cycles_per_m: [900.0, 300.0, 0.0] }),
    ]);
    let spec = |name: &str, kind: ParamKind| ParamSpec {
        name: name.into(),
        kind,
        lower: -1e4,
        upper: 1e4,
    };
    let mut params = vec![
        spec("te", ParamKind::FreeDuration { event: 1 }),
        spec("moment", ParamKind::FreeMoment { event: 4, axis: 0 }),
        spec("readout phase", ParamKind::ReadoutPhase { event: 2 }),
    ];
    params[0].lower = 0.0;
    for event in [0, 3] {
        params.extend([
            spec("scale", ParamKind::RfScale { event }),
            spec("phase", ParamKind::RfPhase { event }),
            spec("freq", ParamKind::RfFreq { event }),
            spec("b1", ParamKind::RfB1Sample { event, sample: 4, axis: 1 }),
        ]);
    }
    // Steps in the unit of each parameter, small against the scale on which the signal changes.
    let step = |kind: ParamKind| match kind {
        ParamKind::FreeDuration { .. } => 1e-7,
        ParamKind::FreeMoment { .. } => 1e-2,
        ParamKind::RfFreq { .. } => 1e-3,
        ParamKind::RfB1Sample { .. } => 1e-10,
        _ => 1e-5,
    };

    let one_pool = Tissue::water(0.8, 1.6, 0.05, 0.03);
    let two_pool = wm_two_pool();
    for (tissue, lineshape) in [
        (one_pool, Lineshape::Lorentz),
        (two_pool, Lineshape::Lorentz),
        (two_pool, Lineshape::SuperLorentz),
    ] {
        // 8 cycles keep every state, 9 and 23 recompute them from checkpoints.
        for n in [8, 9, 23] {
            let cfg = SimConfig {
                spins: 5,
                t2star_points: 2,
                cycles: Some(n),
                lineshape,
                b1_scale: 0.95,
                b0_hz: 12.0,
            };
            let want_b1: Vec<bool> =
                seq.events.iter().map(|e| matches!(e, DiffEvent::Rf(_))).collect();
            let loss = |s: &DiffSequence, t: &Tissue, c: &SimConfig| {
                let e = evaluate_forward(s, t, c).unwrap();
                0.8 * e.signals[0].0 - 0.5 * e.signals[0].1 + 0.3 * e.mz[0]
            };
            let seeds = ReadoutAdjoints { signals: &[(0.8, -0.5)], mz: &[0.3], bz: &[0.0] };
            let opts = BackwardOptions { want_r1_r2: true, want_rf_grad: None };
            let (_, grad) = evaluate_and_vjp(&seq, &tissue, &cfg, &want_b1, seeds, opts).unwrap();
            let check = |name: &str, exact: f64, plus: f64, minus: f64, h: f64| {
                // In the change per step, so that every unit is judged alike.
                let (fd, exact) = ((plus - minus) / 2.0, exact * h);
                assert!(
                    (fd - exact).abs() < 1e-5 * exact.abs() + 1e-14,
                    "{name}, {n} cycles, {lineshape:?}: {exact:e} against {fd:e}"
                );
            };
            let theta = seq.get_params(&params).unwrap();
            for (i, exact) in seq.extract_grad(&params, &grad).into_iter().enumerate() {
                let h = step(params[i].kind);
                let at = |d: f64| {
                    let mut moved = theta.clone();
                    moved[i] += d;
                    loss(&seq.with_params(&params, &moved).unwrap(), &tissue, &cfg)
                };
                check(&params[i].name, exact, at(h), at(-h), h);
            }
            let at = |d: f64| loss(&seq, &tissue, &SimConfig { b1_scale: 0.95 + d, ..cfg });
            check("b1_scale", grad.b1_scale, at(1e-5), at(-1e-5), 1e-5);
            let at = |d: f64| loss(&seq, &tissue, &SimConfig { b0_hz: 12.0 + d, ..cfg });
            check("b0", grad.b0_hz, at(1e-3), at(-1e-3), 1e-3);
            let at = |d: f64| {
                let r1_water = tissue.pools.r1_water + d;
                loss(&seq, &Tissue { pools: TwoPool { r1_water, ..tissue.pools }, ..tissue }, &cfg)
            };
            check("R1", grad.r1_water, at(1e-5), at(-1e-5), 1e-5);
            let at = |d: f64| {
                let t2_water = 1.0 / (1.0 / tissue.pools.t2_water + d);
                loss(&seq, &Tissue { pools: TwoPool { t2_water, ..tissue.pools }, ..tissue }, &cfg)
            };
            check("R2", grad.r2_water, at(1e-4), at(-1e-4), 1e-4);
        }
    }
}

#[test]
fn smex_compartment_autodiff_matches_fd_and_optimizes_exchange_contrast() {
    use vlab::autodiff::{
        GirfFilter, Objective, OptimConfig, PnsConstraint, SmexDiffProblem, SmexTissue, optimize,
        smex_forward_and_grad,
    };

    let tissue = SmexTissue {
        f_intra: 0.38,
        d_intra_m2_s: 2.5e-9,
        d_extra_m2_s: 0.92e-9,
        t_ex_s: 0.030,
        t2_s: Some(0.055),
    };
    let dt = 2e-3;
    // Asymmetric bipolar waveform (16 steps = 32 ms)
    let g: Vec<f64> = (0..16)
        .map(|k| {
            if k < 5 {
                0.045 * ((k + 1) as f64 / 5.0)
            } else if k < 10 {
                0.0
            } else {
                -0.035 * ((16 - k) as f64 / 6.0)
            }
        })
        .collect();
    let got = smex_forward_and_grad(tissue, &g, dt, true).expect("SMEX grad");
    let eps = 1e-6;
    for k in 0..g.len() {
        let mut gp = g.clone();
        let mut gm = g.clone();
        gp[k] += eps;
        gm[k] -= eps;
        let sp = smex_forward_and_grad(tissue, &gp, dt, true).unwrap().signal;
        let sm = smex_forward_and_grad(tissue, &gm, dt, true).unwrap().signal;
        let fd = (sp - sm) / (2.0 * eps);
        assert!(
            (fd - got.grad_g[k]).abs() < 1e-7 * (1.0 + fd.abs()),
            "SMEX grad_g[{k}]: exact={} vs fd={}",
            got.grad_g[k],
            fd
        );
    }
    // Check tissue parameter sensitivities (t_ex, f_intra, d_intra, d_extra)
    let fd_tex = (smex_forward_and_grad(
        SmexTissue { t_ex_s: tissue.t_ex_s + 1e-7, ..tissue },
        &g,
        dt,
        true,
    )
    .unwrap()
    .signal
        - smex_forward_and_grad(
            SmexTissue { t_ex_s: tissue.t_ex_s - 1e-7, ..tissue },
            &g,
            dt,
            true,
        )
        .unwrap()
        .signal)
        / 2e-7;
    assert!((fd_tex - got.grad_t_ex).abs() < 1e-7 * (1.0 + fd_tex.abs()));

    let fd_f = (smex_forward_and_grad(
        SmexTissue { f_intra: tissue.f_intra + 1e-7, ..tissue },
        &g,
        dt,
        true,
    )
    .unwrap()
    .signal
        - smex_forward_and_grad(
            SmexTissue { f_intra: tissue.f_intra - 1e-7, ..tissue },
            &g,
            dt,
            true,
        )
        .unwrap()
        .signal)
        / 2e-7;
    assert!((fd_f - got.grad_f_intra).abs() < 1e-7 * (1.0 + fd_f.abs()));

    let fd_di = (smex_forward_and_grad(
        SmexTissue { d_intra_m2_s: tissue.d_intra_m2_s + 1e-14, ..tissue },
        &g,
        dt,
        true,
    )
    .unwrap()
    .signal
        - smex_forward_and_grad(
            SmexTissue { d_intra_m2_s: tissue.d_intra_m2_s - 1e-14, ..tissue },
            &g,
            dt,
            true,
        )
        .unwrap()
        .signal)
        / 2e-14;
    assert!((fd_di - got.grad_d_intra).abs() < 1e-6 * (1.0 + fd_di.abs()));

    let fd_de = (smex_forward_and_grad(
        SmexTissue { d_extra_m2_s: tissue.d_extra_m2_s + 1e-14, ..tissue },
        &g,
        dt,
        true,
    )
    .unwrap()
    .signal
        - smex_forward_and_grad(
            SmexTissue { d_extra_m2_s: tissue.d_extra_m2_s - 1e-14, ..tissue },
            &g,
            dt,
            true,
        )
        .unwrap()
        .signal)
        / 2e-14;
    assert!((fd_de - got.grad_d_extra).abs() < 1e-6 * (1.0 + fd_de.abs()));

    // Full SmexDiffProblem (with GIRF + IEC PNS + moment balance) FD check + L-BFGS-B optimisation!
    let prob = SmexDiffProblem {
        tissue_a: SmexTissue { t_ex_s: 0.015, ..tissue },
        tissue_b: SmexTissue { t_ex_s: 0.080, ..tissue },
        n_steps: 16,
        dt_s: dt,
        powder_avg: true,
        g_max_t_m: 0.08,
        slew_weight: 1e-7,
        moment_weight: 1e4,
        pns: Some(PnsConstraint {
            chronaxie_s: 0.36e-3,
            s_min_t_m_s: 20.0,
            limit_fraction: 0.5,
            weight: 10.0,
        }),
        girf: Some(GirfFilter { modes: vec![(0.08, 5e-3), (-0.03, 20e-3)] }),
    };
    let ev0 = prob.evaluate(&g).unwrap();
    for k in 0..g.len() {
        let mut gp = g.clone();
        let mut gm = g.clone();
        gp[k] += eps;
        gm[k] -= eps;
        let fd =
            (prob.evaluate(&gp).unwrap().loss - prob.evaluate(&gm).unwrap().loss) / (2.0 * eps);
        assert!(
            (fd - ev0.grad[k]).abs() < 1e-6 * (1.0 + fd.abs()),
            "SmexDiffProblem grad[{k}]: exact={} vs fd={}",
            ev0.grad[k],
            fd
        );
    }
    let opt = optimize(&prob, &g, &OptimConfig { max_iters: 30, ..Default::default() }).unwrap();
    assert!(
        opt.final_loss < ev0.loss,
        "SMEX optimiser did not reduce loss: {} -> {}",
        ev0.loss,
        opt.final_loss
    );
}

#[test]
fn gradient_pns_girf_autodiff_matches_fd_and_designs_compensated_waveform() {
    use vlab::autodiff::{
        GirfFilter, GradientDesignProblem, MomentTarget, Objective, OptimConfig, PnsConstraint,
        optimize,
    };

    let dt = 0.5e-3;
    let n = 20;
    let prob = GradientDesignProblem {
        n_steps: n,
        dt_s: dt,
        g_max_t_m: 0.08,
        target: MomentTarget { m0: 0.0, m1: 0.0, m2: Some(2.0e-9), w0: 1e8, w1: 1e12, w2: 1e18 },
        slew_weight: 1e-7,
        energy_weight: 1e-2,
        pns: Some(PnsConstraint {
            chronaxie_s: 0.36e-3,
            s_min_t_m_s: 20.0,
            limit_fraction: 0.2,
            weight: 1e2,
        }),
        girf: Some(GirfFilter { modes: vec![(0.10, 4e-3)] }),
    };
    let x0: Vec<f64> =
        (0..n).map(|k| 0.04 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).sin()).collect();
    let ev0 = prob.evaluate(&x0).unwrap();
    let eps = 1e-6;
    for k in 0..n {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[k] += eps;
        xm[k] -= eps;
        let fd =
            (prob.evaluate(&xp).unwrap().loss - prob.evaluate(&xm).unwrap().loss) / (2.0 * eps);
        assert!(
            (fd - ev0.grad[k]).abs() < 1e-6 * (1.0 + fd.abs()),
            "GradientDesignProblem grad[{k}]: exact={} vs fd={}",
            ev0.grad[k],
            fd
        );
    }
    let opt = optimize(&prob, &x0, &OptimConfig { max_iters: 60, ..Default::default() }).unwrap();
    assert!(
        opt.final_loss < 0.05 * ev0.loss,
        "GIRF+PNS gradient design should reduce loss >20x: {} -> {}",
        ev0.loss,
        opt.final_loss
    );
}

#[test]
fn diff_image_mrzero_autodiff_matches_fd_and_optimizes_flip_and_trajectory() {
    use vlab::{
        autodiff::{
            DiffImageArgs, DiffImageProblem, Objective, OptimConfig, diff_image_forward_vjp,
            optimize,
        },
        image::{birdcage_coil_maps, shepp_logan},
    };

    let dims = [8, 8, 1];
    let fov = [0.20, 0.20, 0.005];
    let mut ph = shepp_logan(dims, fov).unwrap();
    ph.coil_maps = birdcage_coil_maps(dims, fov, 2).unwrap();
    ph.b0_hz = (0..64).map(|i| -15.0 + 0.5 * i as f64).collect();
    ph.b1_rel = (0..64).map(|i| 0.85 + 0.004 * i as f64).collect();

    let n_tr = 4usize;
    let spt = 4usize;
    let n_samples = n_tr * spt;
    let tr_s = 0.030;
    let te_s = 0.005;
    let alpha_true = vec![0.35, 0.45, 0.55, 0.40];
    let phi = vec![0.0, 0.4, -0.3, 0.7];
    let kx_true: Vec<f64> = (0..n_samples).map(|i| -15.0 + 2.0 * (i % spt) as f64 * 5.0).collect();
    let ky_true: Vec<f64> = (0..n_samples).map(|i| -10.0 + (i / spt) as f64 * 7.0).collect();

    // 1. Exact FD check on all four derivative vectors (alpha, phi, kx, ky) via `diff_image_forward_vjp`.
    let bar_k: Vec<Vec<[f64; 2]>> = (0..n_samples)
        .map(|s| {
            vec![
                [((s * 3 + 1) as f64).sin(), ((s * 5 + 2) as f64).cos()],
                [((s * 7 + 3) as f64).cos(), ((s * 2 + 1) as f64).sin()],
            ]
        })
        .collect();
    let base_args = DiffImageArgs {
        phantom: &ph,
        tr_s,
        te_s,
        samples_per_tr: spt,
        alpha: &alpha_true,
        phi: &phi,
        kx: &kx_true,
        ky: &ky_true,
    };
    let eval = diff_image_forward_vjp(&base_args, &bar_k).expect("diff image VJP");
    let scalar_obj = |a: &[f64], p: &[f64], kx: &[f64], ky: &[f64]| -> f64 {
        let ev = diff_image_forward_vjp(
            &DiffImageArgs {
                phantom: &ph,
                tr_s,
                te_s,
                samples_per_tr: spt,
                alpha: a,
                phi: p,
                kx,
                ky,
            },
            &bar_k,
        )
        .unwrap();
        let mut s = 0.0;
        for (row, brow) in ev.kspace.iter().zip(&bar_k) {
            for (v, b) in row.iter().zip(brow) {
                s += v[0] * b[0] + v[1] * b[1];
            }
        }
        s
    };
    let eps = 1e-6;
    for i in 0..n_tr {
        let mut ap = alpha_true.clone();
        let mut am = alpha_true.clone();
        ap[i] += eps;
        am[i] -= eps;
        let fd_a = (scalar_obj(&ap, &phi, &kx_true, &ky_true)
            - scalar_obj(&am, &phi, &kx_true, &ky_true))
            / (2.0 * eps);
        assert!((fd_a - eval.grad_alpha[i]).abs() < 1e-7 * (1.0 + fd_a.abs()));

        let mut pp = phi.clone();
        let mut pm = phi.clone();
        pp[i] += eps;
        pm[i] -= eps;
        let fd_p = (scalar_obj(&alpha_true, &pp, &kx_true, &ky_true)
            - scalar_obj(&alpha_true, &pm, &kx_true, &ky_true))
            / (2.0 * eps);
        assert!((fd_p - eval.grad_phi[i]).abs() < 1e-7 * (1.0 + fd_p.abs()));
    }
    for s in 0..n_samples {
        let mut kxp = kx_true.clone();
        let mut kxm = kx_true.clone();
        kxp[s] += eps;
        kxm[s] -= eps;
        let fd_kx = (scalar_obj(&alpha_true, &phi, &kxp, &ky_true)
            - scalar_obj(&alpha_true, &phi, &kxm, &ky_true))
            / (2.0 * eps);
        assert!((fd_kx - eval.grad_kx[s]).abs() < 1e-7 * (1.0 + fd_kx.abs()));

        let mut kyp = ky_true.clone();
        let mut kym = ky_true.clone();
        kyp[s] += eps;
        kym[s] -= eps;
        let fd_ky = (scalar_obj(&alpha_true, &phi, &kx_true, &kyp)
            - scalar_obj(&alpha_true, &phi, &kx_true, &kym))
            / (2.0 * eps);
        assert!((fd_ky - eval.grad_ky[s]).abs() < 1e-7 * (1.0 + fd_ky.abs()));
    }

    // 2. End-to-end joint flip-angle + k-space trajectory recovery with L-BFGS-B!
    let prob = DiffImageProblem {
        phantom: ph,
        tr_s,
        te_s,
        n_tr,
        samples_per_tr: spt,
        phi,
        base_kx: kx_true.clone(),
        base_ky: ky_true.clone(),
        optimize_trajectory: true,
        target_kspace: eval.kspace,
        max_flip_rad: std::f64::consts::FRAC_PI_2,
        max_k_per_m: 40.0,
        flip_smooth_weight: 0.0,
    };
    let mut x0 = vec![0.20; n_tr];
    x0.extend(kx_true.iter().map(|&k| k + 1.5));
    x0.extend(ky_true.iter().map(|&k| k - 1.5));
    let loss0 = prob.evaluate(&x0).unwrap().loss;
    let res = optimize(&prob, &x0, &OptimConfig { max_iters: 60, ..Default::default() }).unwrap();
    assert!(
        res.final_loss < 1e-2 * loss0,
        "DiffImageProblem should drop k-space MSE >100x: {loss0:.5} -> {:.5}",
        res.final_loss
    );
}

fn one_param(kind: ParamKind, lower: f64, upper: f64) -> Vec<ParamSpec> {
    vec![ParamSpec { name: "p".into(), kind, lower, upper }]
}

/// Spoiled steady state of one tissue; the objective is its signal in the first readout.
fn signal_problem(
    events: Vec<DiffEvent>,
    params: Vec<ParamSpec>,
    tissue: Tissue,
    sim: SimConfig,
) -> SequenceProblem {
    SequenceProblem::new(
        DiffSequence::new(events),
        params,
        vec![("t".into(), tissue)],
        vec![FieldPoint { b1: 1.0, b0_hz: 35.0, weight: 1.0 }],
        sim,
        SequenceObjective::SignalMax { tissue: 0, readout: 0 },
        PenaltyConfig::default(),
    )
}

fn free(duration_s: f64, moment_cycles_per_m: [f64; 3]) -> DiffEvent {
    DiffEvent::Free(FreeEvent { duration_s, moment_cycles_per_m })
}

fn readout() -> DiffEvent {
    DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] })
}

/// A second pulse makes the signal depend on the phase that the first gathers in its carrier frame.
#[test]
fn carrier_frequency_gradient_holds_at_zero_offset() {
    let events = |f: f64| {
        let mut second = RfEventDiff::block(1e-3, 40.0, 0.6, RfUse::Other);
        second.freq_hz = f;
        vec![
            DiffEvent::Rf(RfEventDiff::block(1e-3, 35.0, 0.0, RfUse::Excitation)),
            free(0.004, [0.0; 3]),
            DiffEvent::Rf(second),
            free(0.003, [0.0; 3]),
            readout(),
            free(0.02, [0.0; 3]),
        ]
    };
    for tissue in [Tissue::water(1.0, 1.2, 0.05, 0.05), wm_two_pool()] {
        for cycles in [None, Some(1), Some(40)] {
            let sim = SimConfig { cycles, ..Default::default() };
            let loss = |f: f64| {
                let kind = ParamKind::RfFreq { event: 2 };
                let p = signal_problem(events(f), one_param(kind, -500.0, 500.0), tissue, sim);
                p.evaluate_physical(&[f]).unwrap().0
            };
            let h = 0.05;
            let fd = (8.0 * (loss(h).loss - loss(-h).loss)
                - (loss(2.0 * h).loss - loss(-2.0 * h).loss))
                / (12.0 * h);
            let exact = loss(0.0).grad[0];
            assert!(fd.abs() > 1e-7, "insensitive case");
            assert!((exact - fd).abs() < 1e-6 * fd.abs().max(1e-3), "{cycles:?}: {exact} {fd}");
        }
    }
}

#[test]
fn penalty_defaults_are_the_same_in_code_and_json() {
    let code = serde_json::to_value(PenaltyConfig::default()).unwrap();
    let json: PenaltyConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(code, serde_json::to_value(json).unwrap());
    assert_eq!(code["sar_factor"], 2.5);
}

/// A parabola around 3 that yields NaN where the test wants it.
struct Holey {
    nan_from: f64,
    nan_grad: bool,
}

impl Objective for Holey {
    fn dim(&self) -> usize {
        1
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(-10.0, 10.0)]
    }
    fn evaluate(&self, x: &[f64]) -> Result<vlab::autodiff::ObjectiveEval, vlab::error::Error> {
        let d = x[0] - 3.0;
        let hole = x[0] >= self.nan_from;
        let loss = if hole && !self.nan_grad { f64::NAN } else { d * d };
        let grad = if hole { f64::NAN } else { 2.0 * d };
        Ok(vlab::autodiff::ObjectiveEval { loss, objective: loss, penalty: 0.0, grad: vec![grad] })
    }
}

#[test]
fn optimisers_refuse_a_start_that_is_not_a_number_and_step_around_one_later() {
    for method in [Method::LbfgsB, Method::Adam] {
        let cfg = OptimConfig { method, learning_rate: 0.5, max_iters: 300, ..Default::default() };
        for nan_grad in [false, true] {
            assert!(optimize(&Holey { nan_from: -20.0, nan_grad }, &[0.0], &cfg).is_err());
            let res = optimize(&Holey { nan_from: 3.4, nan_grad }, &[-6.0], &cfg);
            if method == Method::LbfgsB {
                let res = res.unwrap();
                assert!((res.x[0] - 3.0).abs() < 1e-5, "{} {}", res.x[0], res.stop_reason);
                assert!(res.grad[0].is_finite());
            } else if let Ok(res) = res {
                assert!(res.final_loss.is_finite() && res.grad[0].is_finite());
            }
        }
        let huge = OptimConfig { history: usize::MAX, ..cfg };
        assert!(optimize(&Holey { nan_from: 20.0, nan_grad: false }, &[0.0], &huge).is_ok());
    }
}

fn two_channel_ptx(
    vops: Option<&vlab::hardware::vop::VopModel>,
    penalties: vlab::autodiff::PtxPenalties,
) -> Result<vlab::autodiff::PtxPulseProblem, vlab::error::Error> {
    use vlab::autodiff::{PtxConfig, PtxObjective, PtxPulseProblem, PtxVoxel};
    PtxPulseProblem::new(PtxConfig {
        tissue: Tissue::water(1.0, 1.2, 0.05, 0.05).pools,
        lineshape: Lineshape::Lorentz,
        initial: REST6,
        channels: 2,
        samples: 4,
        dt_s: 1e-4,
        voxels: vec![PtxVoxel {
            xyz_m: [0.0; 3],
            b0_hz: 0.0,
            hz_per_volt: vec![[5.0, 0.0], [4.0, 1.0]],
            weight: 1.0,
            target_flip_deg: 90.0,
            target_state: [0.0, 1.0, 0.0],
        }],
        objective: PtxObjective::MagnitudeFlip,
        penalties,
        fixed_gradient_t_m: None,
        optimize_gradient: false,
        vop_model: vops,
    })
}

#[test]
fn ptx_design_obeys_the_voltage_limit_of_the_coil_and_needs_vops_for_sar() {
    use vlab::autodiff::PtxPenalties;
    let q = vec![vec![[1e-4, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1e-4, 0.0]]];
    let coil = vlab::hardware::vop::VopModel {
        name: String::new(),
        source: String::new(),
        channels: 2,
        safety_factor: 1.4,
        volts_per_hz: None,
        max_channel_volts: Some(25.0),
        max_ut_per_volt: None,
        q_head: q.clone(),
        vops: vec![q],
        ..vlab::hardware::vop::VopModel::default()
    };
    for own in [None, Some(60.0), Some(10.0)] {
        let set = PtxPenalties { max_channel_volts: own, ..Default::default() };
        let prob = two_channel_ptx(Some(&coil), set).unwrap();
        let res = optimize(&prob, &[20.0; 16], &OptimConfig::default()).unwrap();
        let peak = prob.sar_summary(&res.x).peak_channel_volts;
        let limit = own.unwrap_or(25.0).min(25.0);
        assert!(peak <= limit * (1.0 + 1e-12), "{own:?}: {peak} V");
        assert!(peak > 0.99 * limit, "{own:?}: {peak} V, the limit should be the obstacle");
    }
    let head = PtxPenalties { head_sar_weight: 1.0, ..Default::default() };
    let local = PtxPenalties { vop_sar_weight: 1.0, ..Default::default() };
    assert!(two_channel_ptx(None, head).is_err());
    assert!(two_channel_ptx(None, local).is_err());
}

/// The file has ramps, blocks on a raster and a readout that takes time; the kernel that reads it
/// back should not notice.
#[test]
fn export_keeps_the_repetition_time_and_the_gradient_moments() {
    let g = 425_770.0;
    let mut slice = RfEventDiff::block(1e-3, 30.0, 0.0, RfUse::Excitation);
    slice.grad_hz_per_m = [0.0, 0.0, g];
    let events = vec![
        DiffEvent::Rf(slice),
        free(2.003e-3, [0.0, 0.0, -0.5e-3 * g]),
        readout(),
        free(0.0200041, [4000.0, 0.0, 0.0]),
    ];
    let seq = DiffSequence { events, voxel_m: [1e-3, 1e-3, 2e-3], span: [1.0; 3] };
    let mut file = seq::parse(&seq.to_pulseq_text().unwrap(), 7.0).unwrap();
    // The slab is thicker than the one voxel of this test.
    file.object = seq::given::Object::Voxel;
    let back = DiffSequence::from_pulseq(&file).unwrap();
    assert!((back.duration_s() - seq.duration_s()).abs() < 6e-6, "{}", back.duration_s());
    let water = Tissue::water(1.0, 1.2, 0.05, 0.05);
    let cfg = SimConfig { spins: 1024, ..Default::default() };
    let a = evaluate_forward(&seq, &water, &cfg).unwrap().signals[0];
    let b = evaluate_forward(&back, &water, &cfg).unwrap().signals[0];
    assert!(a.0.hypot(a.1) > 0.08, "{a:?}");
    assert!((a.0 - b.0).hypot(a.1 - b.1) < 2e-5, "{a:?} {b:?}");

    // 10000 cycles/m in 1 ms take 240 mT/m; and a readout at once after a pulse has no room.
    let block = || DiffEvent::Rf(RfEventDiff::block(1e-3, 30.0, 0.0, RfUse::Excitation));
    for events in [
        vec![block(), free(4e-3, [0.0; 3]), readout(), free(1e-3, [10_000.0, 0.0, 0.0])],
        vec![block(), free(4e-3, [0.0; 3]), readout(), free(1e-4, [1500.0, 0.0, 0.0])],
        vec![block(), readout(), free(1e-2, [0.0; 3])],
    ] {
        assert!(DiffSequence::new(events).to_pulseq_text().is_err());
    }
}

/// One cycle of a pulse with a trapezoid on z that starts with it, and a readout.
fn small_file(rise_us: usize, adc_freq: f64) -> String {
    format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\nAdcRasterTime 1e-07\n\
         BlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
         VoxelSize 0.001 0.001 0.001\n\n\
         [BLOCKS]\n1 160 1 0 0 1 0 0\n2 10 0 0 0 0 1 0\n\n\
         [RF]\n1 80 1 2 3 500 200 0 0 0 0 e\n\n[TRAP]\n1 1e5 {rise_us} {} 200 0\n\n\
         [ADC]\n1 1 10000 5 0 0 {adc_freq} 0 0\n\n[SHAPES]\n\nshape_id 1\nnum_samples 2\n1\n1\n\n\
         shape_id 2\nnum_samples 2\n0\n0\n\nshape_id 3\nnum_samples 2\n0\n1000\n",
        1400 - rise_us
    )
}

#[test]
fn import_refuses_what_an_event_cannot_hold() {
    let import =
        |rise, f| DiffSequence::from_pulseq(&seq::parse(&small_file(rise, f), 7.0).unwrap());
    assert!(import(200, 0.0).is_ok());
    assert!(import(700, 0.0).is_err(), "a ramp under the pulse");
    assert!(import(200, 2500.0).is_err(), "a readout with a frequency offset");
}

/// A field without weight should not matter, however poor its contrast.
#[test]
fn worst_case_contrast_ignores_fields_without_weight() {
    let make = |fields| {
        SequenceProblem::new(
            DiffSequence::new(vec![
                DiffEvent::Rf(RfEventDiff::block(5e-4, 60.0, 0.0, RfUse::Excitation)),
                free(0.004, [0.0; 3]),
                readout(),
                free(0.05, [0.0; 3]),
            ]),
            one_param(ParamKind::RfScale { event: 0 }, 0.1, 2.0),
            vec![("a".into(), Tissue::water(1.0, 1.2, 0.05, 0.05)), ("b".into(), csf_water())],
            fields,
            SimConfig::default(),
            SequenceObjective::Contrast {
                tissue_a: 0,
                tissue_b: 1,
                readout: 0,
                suppress: vec![],
                softmin_beta: 1e6,
            },
            PenaltyConfig::default(),
        )
    };
    let on = |b1, weight| FieldPoint { b1, b0_hz: 0.0, weight };
    let one = make(vec![on(1.0, 0.5), on(0.9, 0.5)]).evaluate_physical(&[1.0]).unwrap().0;
    let two =
        make(vec![on(1.0, 0.5), on(0.0, 0.0), on(0.9, 0.5)]).evaluate_physical(&[1.0]).unwrap().0;
    assert!((one.loss - two.loss).abs() < 1e-15, "{} {}", one.loss, two.loss);
    assert!((one.grad[0] - two.grad[0]).abs() < 1e-12);
}

/// Without exchange the sticks have a closed form, `sqrt(pi / 4bD) erf(sqrt(bD))`, and with
/// very fast exchange every direction decays with the mean diffusivity.
#[test]
fn powder_average_follows_closed_forms_at_high_b_and_fast_exchange() {
    use vlab::autodiff::{SmexTissue, smex_forward_and_grad};
    let erf = |x: f64| {
        let n = 20_000;
        let h = x / n as f64;
        let mid = |i: usize| (-((i as f64 + 0.5) * h).powi(2)).exp();
        2.0 / PI.sqrt() * h * (0..n).map(mid).sum::<f64>()
    };
    let (n, dt) = (400, 1e-4);
    // A narrow bipolar pair: two equal lobes with a pause.
    let wave = |g: f64| -> Vec<f64> {
        let lobe =
            |k: usize| f64::from(u8::from(k < 40)) - f64::from(u8::from((200..240).contains(&k)));
        (0..n).map(|k| g * lobe(k)).collect()
    };
    let b_of = |g: &[f64]| {
        let (mut q, mut b) = (0.0, 0.0);
        for &gk in g {
            let next = q + vlab::GAMMA * gk * dt;
            b += (q * q + q * next + next * next) / 3.0 * dt;
            q = next;
        }
        b
    };
    let base = SmexTissue {
        f_intra: 0.6,
        d_intra_m2_s: 2.5e-9,
        d_extra_m2_s: 0.9e-9,
        t_ex_s: 1e9,
        t2_s: None,
    };
    for g in [0.05, 0.15, 0.3, 0.6, 1.2] {
        let w = wave(g);
        let b = b_of(&w);
        let x = b * base.d_intra_m2_s;
        let sticks = (PI / (4.0 * x)).sqrt() * erf(x.sqrt());
        let slow = 0.6 * sticks + 0.4 * (-b * base.d_extra_m2_s).exp();
        let s = smex_forward_and_grad(base, &w, dt, true).unwrap();
        assert!((s.signal - slow).abs() < 1e-8, "b {b:e}: {} {slow}", s.signal);

        let x = 0.6 * x;
        let fast = (PI / (4.0 * x)).sqrt() * erf(x.sqrt()) * (-0.4 * b * base.d_extra_m2_s).exp();
        let s = smex_forward_and_grad(SmexTissue { t_ex_s: 1e-8, ..base }, &w, dt, true).unwrap();
        assert!((s.signal - fast).abs() < 1e-5, "b {b:e}: {} {fast}", s.signal);
        assert!(s.grad_g.iter().all(|v| v.is_finite()) && s.grad_t_ex.is_finite());
    }
}

/// A gradient that is on until the last step has to come back to zero. For one step up and one
/// step down the convolution can be written out.
#[test]
fn nerve_stimulation_counts_the_return_to_zero() {
    use vlab::autodiff::{PnsConstraint, pns_penalty_and_grad};
    let (c, s_min, limit, weight, dt) = (0.36e-3, 20.0, 0.1, 3.0, 1e-5);
    let pns = PnsConstraint { chronaxie_s: c, s_min_t_m_s: s_min, limit_fraction: limit, weight };
    // Along a slow rise only the fall at the end stimulates.
    let n = 60;
    let peak = 0.004;
    let g: Vec<f64> = (0..n).map(|k| peak * (k + 1) as f64 / n as f64).collect();
    let h = |d: usize| dt / s_min * c / (c + (d as f64 + 0.5) * dt).powi(2);
    let up = peak / n as f64 / dt;
    let mut expected = 0.0;
    for k in 0..=n {
        let rise: f64 = (0..=k.min(n - 1)).map(|j| h(k - j) * up).sum();
        let r: f64 = rise - if k == n { h(0) * peak / dt } else { 0.0 };
        expected += weight * (r.abs() - limit).max(0.0).powi(2) * dt;
    }
    let (loss, grad) = pns_penalty_and_grad(&pns, &g, dt).unwrap();
    assert!(expected > 1e-7);
    assert!((loss - expected).abs() < 1e-9 * expected, "{loss} {expected}");
    for k in [0, n / 2, n - 1] {
        let at = |d: f64| {
            let mut x = g.clone();
            x[k] += d;
            pns_penalty_and_grad(&pns, &x, dt).unwrap().0
        };
        let fd = (at(1e-7) - at(-1e-7)) / 2e-7;
        assert!((grad[k] - fd).abs() < 1e-6 * fd.abs().max(1e-3), "{k}: {} {fd}", grad[k]);
    }
}

#[test]
fn image_problem_refuses_shapes_and_settings_that_do_not_fit() {
    use vlab::autodiff::DiffImageProblem;
    let good = || {
        let phantom = vlab::image::shepp_logan([8, 8, 1], [0.2, 0.2, 5e-3]).unwrap();
        DiffImageProblem {
            phantom,
            tr_s: 0.02,
            te_s: 0.004,
            n_tr: 2,
            samples_per_tr: 3,
            phi: vec![0.0; 2],
            base_kx: vec![0.0; 6],
            base_ky: vec![0.0; 6],
            optimize_trajectory: false,
            target_kspace: vec![vec![[0.0; 2]; 1]; 6],
            max_flip_rad: 1.0,
            max_k_per_m: 100.0,
            flip_smooth_weight: 0.0,
        }
    };
    let run = |p: &DiffImageProblem| optimize(p, &[0.2, 0.2], &OptimConfig::default());
    assert!(run(&good()).is_ok());
    type Break = fn(&mut DiffImageProblem);
    let breaks: [Break; 8] = [
        |p| p.target_kspace.truncate(5),
        |p| p.target_kspace[2].clear(),
        |p| p.max_flip_rad = -1.0,
        |p| p.te_s = f64::NAN,
        |p| p.tr_s = 0.0,
        |p| p.phi.truncate(1),
        |p| p.base_ky.truncate(1),
        |p| p.flip_smooth_weight = -1.0,
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut p = good();
        change(&mut p);
        assert!(run(&p).is_err(), "change {i}");
    }
}

#[test]
fn a_two_band_pulse_saturates_the_bound_pool_where_its_power_lies() {
    // Sample by sample a cosine-modulated pulse only changes sign, as if all its power lay on
    // resonance. Pulse and pTx design, their loss and the states they report must agree with `mt`.
    use vlab::autodiff::{PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel};
    let (n, dt_s) = (100, 2e-5);
    let wm = wm_two_pool();
    let wave = |i: usize| (2.0 * PI * 6000.0 * (i as f64 + 0.5) * dt_s).cos();
    let x: Vec<f64> = (0..n).flat_map(|i| [18.0 * wave(i), 0.0]).collect();
    let offset_hz = 150.0;
    let pulse = PulseProblem {
        tissue: wm,
        lineshape: Lineshape::SuperLorentz,
        initial: REST6,
        dt_s,
        n_samples: n,
        freq_hz: 0.0,
        grad_hz_per_m: 0.0,
        b1_max_ut: 25.0,
        points: vec![PulsePoint {
            b1_scale: 1.0,
            b0_hz: offset_hz,
            pos_m: 0.0,
            weight: 1.0,
            target: PulseObjective::Mz { water_z: 0.0, bound_z: Some(0.0), bound_weight: 1.0 },
        }],
        penalties: PenaltyConfig::default(),
    };
    let rf = pulse.rf_from_x(&x);
    let right = mt::pack(&wm.pools.pulse_super_lorentz(mt::REST, &rf, 1.0, -offset_hz));
    let state = pulse.states_at(&x)[0];
    assert!((state[5] - right[5]).abs() < 1e-3 * (1.0 - right[5]), "{} {}", state[5], right[5]);
    let loss = 0.5 * (state[2] * state[2] + state[5] * state[5]);
    assert!((pulse.evaluate(&x).unwrap().loss - loss).abs() < 1e-12);

    // The same pulse from one channel of 1 uT per volt, now with the target on water alone.
    let ptx = PtxPulseProblem::new(PtxConfig {
        tissue: wm.pools,
        lineshape: Lineshape::SuperLorentz,
        initial: REST6,
        channels: 1,
        samples: n,
        dt_s,
        voxels: vec![PtxVoxel {
            xyz_m: [0.0; 3],
            b0_hz: offset_hz,
            hz_per_volt: vec![[vlab::GAMMA_HZ_PER_T * 1e-6, 0.0]],
            weight: 1.0,
            target_flip_deg: 90.0,
            target_state: [0.0; 3],
        }],
        objective: PtxObjective::Inversion,
        penalties: PtxPenalties { duty_tr_s: 1.0, ..Default::default() },
        fixed_gradient_t_m: None,
        optimize_gradient: false,
        vop_model: None,
    })
    .unwrap();
    let same = ptx.states_at(&x)[0];
    for k in 0..6 {
        assert!((same[k] - state[k]).abs() < 1e-12, "[{k}] {} {}", same[k], state[k]);
    }
    let loss = ptx.evaluate(&x).unwrap().objective;
    assert!((loss - same[2] * same[2]).abs() < 1e-12, "{loss} {}", same[2] * same[2]);

    // Exact derivatives, for a waveform without symmetry.
    let x: Vec<f64> = x.iter().enumerate().map(|(i, v)| v + (0.7 * i as f64).sin()).collect();
    let grad = pulse.evaluate(&x).unwrap().grad;
    let top = grad.iter().fold(0.0f64, |a, g| a.max(g.abs()));
    for i in [0, 31, 118, 199] {
        let at = |h: f64| {
            let mut x = x.clone();
            x[i] += h;
            pulse.evaluate(&x).unwrap().loss
        };
        let fd = (at(1e-4) - at(-1e-4)) / 2e-4;
        assert!((grad[i] - fd).abs() < 1e-7 * top.max(1e-3), "[{i}] {} {fd}", grad[i]);
    }
}

/// The import takes the slice and the moment of the readout from the kernel for whole files, and
/// the frequencies of many places together follow the T2* decay.
#[test]
fn an_imported_file_gives_the_signal_of_vlab_signal() {
    use vlab::{
        pulse::Rf,
        seq::{Adc, Block, RfEvent},
        signal::{self, Program, Settings, Spread},
    };
    // A 2 mm slice in voxels 2 mm high, a readout that starts in the middle of k-space, a spoiler.
    let n = 200;
    let sinc = |i: usize| {
        let x = 4.0 * ((i as f64 + 0.5) / n as f64 - 0.5);
        let hann = 0.5 + 0.5 * (PI * x / 2.0).cos();
        hann * if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) }
    };
    let dt = 10e-6;
    let area: f64 = (0..n).map(sinc).sum::<f64>() * dt;
    let peak = 40.0_f64.to_radians() / (vlab::GAMMA * area);
    let rf = Rf { dt, b1: (0..n).map(|i| (peak * sinc(i), 0.0)).collect() };
    let slice = 2000.0 / 2e-3 / vlab::GAMMA_HZ_PER_T;
    let gradient = |t: f64, g: f64| vec![(0.0, g), (t, g)];
    let file = vlab::seq::Sequence {
        version: (1, 5, 0),
        definitions: [("VoxelSize".to_string(), "0.001 0.001 0.002".to_string())].into(),
        rf: vec![RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_: RfUse::Excitation }],
        rf_numbers: vec![1],
        gradients: vec![
            gradient(2e-3, slice),
            gradient(2e-3, -0.5 * slice),
            gradient(8e-3, 0.004),
            gradient(5e-3, 0.03),
        ],
        adc: vec![Adc { samples: 800, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 }],
        blocks: vec![
            Block { duration: 2e-3, rf: Some(0), gradients: [None, None, Some(0)], adc: None },
            Block { duration: 2e-3, rf: None, gradients: [None, None, Some(1)], adc: None },
            Block { duration: 8e-3, rf: None, gradients: [Some(2), None, None], adc: Some(0) },
            Block { duration: 5e-3, rf: None, gradients: [Some(3), None, None], adc: None },
            Block { duration: 33e-3, rf: None, gradients: [None; 3], adc: None },
        ],
        ..vlab::seq::Sequence::default()
    };
    let tissue = Tissue::water(1.0, 1.2, 0.05, 0.03);
    let program = Program::new(&file).unwrap();
    let rate = 1.0 / tissue.t2star - 1.0 / tissue.t2;
    let set = Settings { spins: 1 << 14, spread: Spread::Lorentz(rate), ..Settings::default() };
    let want = signal::simulate(&program, &tissue.pools, &set).unwrap().transverse[0];
    let want = want.0.hypot(want.1);
    let import = DiffSequence::from_pulseq(&file).unwrap();
    assert!(import.span[2] >= 2.0 && import.span[0] == 1.0, "{:?}", import.span);
    for (spins, t2star_points, most) in [(512, 8, 0.02), (4096, 8, 0.005)] {
        let cfg = SimConfig { spins, t2star_points, ..Default::default() };
        let got = evaluate_forward(&import, &tissue, &cfg).unwrap().signals[0];
        let got = got.0.hypot(got.1);
        assert!((got / want - 1.0).abs() < most, "{spins} {t2star_points}: {got} {want}");
    }
    // The export keeps the slab.
    let again = seq::parse(&import.to_pulseq_text().unwrap(), 7.0).unwrap();
    assert_eq!(DiffSequence::from_pulseq(&again).unwrap().span, import.span);
}

#[test]
fn what_the_spins_leave_out_is_reported() {
    let make = |spins, t2star_points| {
        SequenceProblem::new(
            DiffSequence::new(vec![
                DiffEvent::Rf(RfEventDiff::block(5e-4, 60.0, 0.0, RfUse::Excitation)),
                free(0.02, [0.0; 3]),
                readout(),
                free(0.05, [4000.0, 0.0, 0.0]),
            ]),
            one_param(ParamKind::RfScale { event: 0 }, 0.1, 2.0),
            vec![("a".into(), Tissue::water(1.0, 1.2, 0.05, 0.03))],
            vec![FieldPoint { b1: 1.0, b0_hz: 0.0, weight: 1.0 }],
            SimConfig { spins, t2star_points, ..Default::default() },
            SequenceObjective::SignalMax { tissue: 0, readout: 0 },
            PenaltyConfig::default(),
        )
        .warnings()
    };
    let says = |list: &[String], what: &str| list.iter().any(|w| w.contains(what));
    let bare = make(1, 1);
    assert!(says(&bare, "feels no gradient") && says(&bare, "T2 instead of T2*"), "{bare:?}");
    assert!(says(&make(1, 4), "within"));
    assert!(make(512, 8).is_empty(), "{:?}", make(512, 8));
}

#[test]
fn pdg_image_2d_3d_nonspoiled_vjp_matches_fd_and_optimizes() {
    use crate::common::Builder;
    use vlab::autodiff::{
        Method, OptimConfig, PdgImageProblem,
        pdg::{Control, Controls, Variable},
        pdg_image_forward_vjp,
    };
    use vlab::image::ImagePhantom;
    use vlab::pdg::{PdgSettings, Prepared};
    use vlab::pulse::block;

    // Non-spoiled 2-pulse train (unspoiled SSFP / stimulated-echo pathways active!)
    let seq = Builder::new()
        .rf_event(block(200e-6, 40.0), 0.0, RfUse::Excitation)
        .grad_const(1e-3, [0.002, 0.001, 0.0])
        .read()
        .wait(5e-3)
        .rf_event(block(200e-6, 55.0), 0.0, RfUse::Excitation)
        .grad_const(1e-3, [-0.001, 0.002, 0.0])
        .read()
        .wait(5e-3)
        .finish();
    let prepared = Prepared::new(&seq).unwrap();
    let n_rf = prepared.pulse_count();
    let n_free = prepared.intervals().count();

    // 2x2x2 3D phantom with 2 tissues, spatially varying B0, and 2 complex receive coils
    let phantom = ImagePhantom {
        dims: [2, 2, 2],
        fov_m: [0.02, 0.02, 0.02],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.05), Tissue::water(0.8, 0.6, 0.05, 0.03)],
        m0: vec![1.0, 0.9, 0.8, 1.0, 0.7, 0.85, 0.95, 0.6],
        tissue_idx: vec![0, 1, 0, 1, 0, 1, 1, 0],
        b0_hz: vec![0.0, 15.0, -10.0, 20.0, 0.0, 15.0, -10.0, 20.0],
        coil_maps: vec![
            vec![
                [1.0, 0.0],
                [0.9, 0.1],
                [0.8, -0.1],
                [0.7, 0.2],
                [1.0, 0.05],
                [0.85, -0.15],
                [0.75, 0.1],
                [0.9, 0.0],
            ],
            vec![
                [0.4, 0.3],
                [0.8, -0.2],
                [0.6, 0.4],
                [1.0, 0.0],
                [0.5, -0.3],
                [0.9, 0.1],
                [0.7, -0.2],
                [0.8, 0.25],
            ],
        ],
        ..Default::default()
    };

    let set = PdgSettings { cycles: Some(3), ..Default::default() };
    let rf = vec![[1.0, 0.1], [0.9, -0.2]];
    let free = vec![[0.0; 4]; n_free];
    let bar = vec![vec![[0.7, -0.3], [-0.4, 0.6]], vec![[-0.2, 0.8], [0.5, 0.25]]];

    let eval = pdg_image_forward_vjp(&prepared, &phantom, &set, &rf, &free, &bar).unwrap();
    // 8 voxels collapse to 6 unique (tissue, b1, b0) PDG cells!
    assert_eq!(eval.unique_cells, 6);

    let scalar_loss = |rf_in: &[[f64; 2]], free_in: &[[f64; 4]]| {
        let e = pdg_image_forward_vjp(&prepared, &phantom, &set, rf_in, free_in, &bar).unwrap();
        let mut s = 0.0;
        for r in 0..2 {
            for c in 0..2 {
                s += bar[r][c][0] * e.kspace[r][c][0] + bar[r][c][1] * e.kspace[r][c][1];
            }
        }
        s
    };

    // Finite-difference verification < 1e-6 across all RF controls and free-interval controls
    let eps = 1e-6;
    for i in 0..n_rf {
        for j in 0..2 {
            let mut rp = rf.clone();
            let mut rm = rf.clone();
            rp[i][j] += eps;
            rm[i][j] -= eps;
            let fd = (scalar_loss(&rp, &free) - scalar_loss(&rm, &free)) / (2.0 * eps);
            let err = (eval.grad_rf[i][j] - fd).abs();
            assert!(
                err < 1e-6 * fd.abs().max(1.0),
                "RF grad[{i}][{j}]={} vs fd={fd} (err={err:.3e})",
                eval.grad_rf[i][j]
            );
        }
    }
    let iv_durs: Vec<f64> = prepared.intervals().map(|iv| iv.duration_s).collect();
    for i in 0..n_free {
        for j in 0..4 {
            let mut fp = free.clone();
            let mut fm = free.clone();
            let h = if j == 0 { (0.1 * iv_durs[i]).min(1e-7) } else { 1e-4 };
            fp[i][j] += h;
            fm[i][j] -= h;
            let fd = (scalar_loss(&rf, &fp) - scalar_loss(&rf, &fm)) / (2.0 * h);
            let err = (eval.grad_free[i][j] - fd).abs();
            assert!(
                err < 1e-5 * fd.abs().max(1.0),
                "Free grad[{i}][{j}]={} vs fd={fd} (err={err:.3e})",
                eval.grad_free[i][j]
            );
        }
    }

    // End-to-end 3D PDG image optimisation: recover known RF scale & k-space shift from target k-space!
    let true_rf = vec![[1.25, 0.3], [0.85, -0.1]];
    let mut true_free = vec![[0.0; 4]; n_free];
    true_free[0][1] = 12.0; // shift kx on first encoding interval
    let target = pdg_image_forward_vjp(&prepared, &phantom, &set, &true_rf, &true_free, &bar)
        .unwrap()
        .kspace;
    let problem = PdgImageProblem {
        prepared: &prepared,
        phantom: &phantom,
        settings: set,
        target_kspace: &target,
        variables: &[
            Variable { control: Control::Scale, index: 0, lower: 0.5, upper: 2.0 },
            Variable { control: Control::Kx, index: 0, lower: -30.0, upper: 30.0 },
        ],
        start: Controls { rf: vec![[0.8, 0.3], [0.85, -0.1]], free: vec![[0.0; 4]; n_free] },
    };
    let (opt_ctrl, res) = problem
        .solve(&OptimConfig { method: Method::LbfgsB, max_iters: 40, ..Default::default() })
        .unwrap();
    assert!(res.final_loss < 1e-8, "PDG image opt did not converge: loss={:.3e}", res.final_loss);
    assert!((opt_ctrl.rf[0][0] - 1.25).abs() < 1e-3, "recovered scale = {}", opt_ctrl.rf[0][0]);
    assert!((opt_ctrl.free[0][1] - 12.0).abs() < 1e-2, "recovered kx = {}", opt_ctrl.free[0][1]);
}
