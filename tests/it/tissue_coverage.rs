//! Integration tests for Milestone 5: asymmetric MT (`bound_freq_offset_hz`) across
//! `mt`/`signal`/`compartment`/`autodiff`, 3T tissue table, expanded 3T/7T MRS presets,
//! CEST pH scaling & per-solute T1, pulsatile BBB, and Pulseq `.seq` input for `vlab ihmt`.

use crate::common;

use std::{f64::consts::TAU, path::Path};
use vlab::{
    GAMMA_HZ_PER_T,
    autodiff::{
        DiffEvent, DiffSequence, FreeEvent, Lineshape, ReadoutEvent, RfEventDiff, SimConfig,
        bloch::{PulseVjpConfig, REST6, pulse_forward, pulse_vjp},
        sequence::{BackwardOptions, ReadoutAdjoints, evaluate_and_vjp},
    },
    compartment::{
        self, PresetOptions, VoxelModel,
        ihmt::{Experiment as IhmtExperiment, Model as IhmtModel},
        load_preset, load_preset_rows, preset_from_rows,
    },
    mrs::{self, MrsSequence, MrsSettings, preset as mrs_preset, preset_t2_s},
    mt::TwoPool,
    pulse::Rf,
    seq::RfUse,
    signal::{Program, Settings as SignalSettings, simulate as sim_signal},
    tissue::{Tissue, load as load_tissues},
};

#[test]
fn asymmetric_mt_matches_compartment_and_produces_z_spectrum_asymmetry() {
    // Bound pool shifted -700 Hz (-2.34 ppm at 7T) below water.
    let pools = TwoPool {
        bound_fraction: 0.14,
        k_bound_to_water: 25.0,
        r1_water: 0.6,
        r1_bound: 1.5,
        t2_water: 0.055,
        t2_bound: 12e-6,
        bound_freq_offset_hz: -700.0,
    };
    pools.validate().unwrap();
    let bad = TwoPool { bound_freq_offset_hz: f64::NAN, ..pools };
    assert!(bad.validate().is_err());

    // Off-resonance CW saturation pulse at +/- 1500 Hz (50 ms, 6 uT) followed by 90 deg readout.
    // Using a 1-sample carrier-frame block matches Pulseq CW saturation with zero staircasing.
    let make_seq = |sat_freq_hz: f64| {
        let sat = Rf { dt: 50e-3, b1: vec![(6e-6, 0.0)] };
        let mut b = common::Builder::new().rf_event(sat, sat_freq_hz, RfUse::Saturation);
        b = b.wait(1e-3).pulse(90.0, 0.0, RfUse::Excitation).read().wait(0.05);
        b.finish()
    };

    let seq_pos = make_seq(1500.0);
    let seq_neg = make_seq(-1500.0);

    for (ls, t2b) in [(Lineshape::Lorentz, 70e-6), (Lineshape::SuperLorentz, 12e-6)] {
        let p = TwoPool { t2_bound: t2b, ..pools };
        let sig_set = SignalSettings { cycles: Some(1), lineshape: ls, ..Default::default() };
        let s_pos = sim_signal(&Program::new(&seq_pos).unwrap(), &p, &sig_set).unwrap();
        let s_neg = sim_signal(&Program::new(&seq_neg).unwrap(), &p, &sig_set).unwrap();
        let m_pos = s_pos.transverse[0].0.hypot(s_pos.transverse[0].1);
        let m_neg = s_neg.transverse[0].0.hypot(s_neg.transverse[0].1);

        // Because the bound pool is centred at -700 Hz, saturating at -1500 Hz (800 Hz away)
        // must saturate water MORE strongly than +1500 Hz (2200 Hz away).
        assert!(
            m_neg < m_pos - 1e-2,
            "{ls:?}: expected strong asymmetric saturation (m_neg={m_neg} < m_pos={m_pos})"
        );

        // Cross-check against `compartment::simulate` with `VoxelModel::from_two_pool`.
        let vm = VoxelModel::from_two_pool("asym", 1.0, p.t2_water, &p, ls);
        let comp_set = compartment::Settings { cycles: Some(1), ..Default::default() };
        for (seq, expected) in [(&seq_pos, m_pos), (&seq_neg, m_neg)] {
            let out = compartment::simulate(seq, &vm, &comp_set).unwrap();
            let got = out.total[0].0.hypot(out.total[0].1);
            assert!(
                (got - expected).abs() < 1e-4,
                "{ls:?}: signal ({expected}) vs compartment ({got}) mismatch"
            );
        }
    }
}

#[test]
fn asymmetric_mt_autodiff_matches_central_finite_differences() {
    let pools = TwoPool {
        bound_fraction: 0.15,
        k_bound_to_water: 25.0,
        r1_water: 0.7,
        r1_bound: 1.5,
        t2_water: 0.055,
        t2_bound: 12e-6,
        bound_freq_offset_hz: -700.0,
    };
    let tissue = Tissue { m0: 1.0, t1: pools.t1_slow(), t2: 0.055, t2star: 0.055, pools };
    let rf = Rf { dt: 100e-6, b1: vec![(4e-6, 1e-6), (6e-6, -2e-6), (5e-6, 3e-6), (3e-6, -1e-6)] };
    let adj_out = [0.3, -0.4, 0.7, 0.0, 0.0, 0.25];
    let dot6 = |a: [f64; 6], b: [f64; 6]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    // 1. Pulse-level VJP for both Lorentz and Super-Lorentz with bound_freq_offset_hz = -700 Hz.
    for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        let base_off = -1200.0;
        let (_, grad) = pulse_vjp(
            &pools,
            REST6,
            &rf,
            PulseVjpConfig {
                lineshape: ls,
                scale: 1.0,
                absorbed: None,
                want_b1: true,
                want_offset_vec: false,
                want_r1_r2: false,
            },
            |_| base_off,
            adj_out,
        );
        // Check dL/d(offset)
        let h_off = 1e-3;
        let f_plus =
            dot6(pulse_forward(&pools, ls, REST6, &rf, 1.0, |_| base_off + h_off, None), adj_out);
        let f_minus =
            dot6(pulse_forward(&pools, ls, REST6, &rf, 1.0, |_| base_off - h_off, None), adj_out);
        let fd_off = (f_plus - f_minus) / (2.0 * h_off);
        let err_off = (grad.adj_offset_sum - fd_off).abs() / fd_off.abs().max(1e-12);
        assert!(
            err_off < 1e-7,
            "{ls:?}: offset err={err_off} ({} vs {fd_off})",
            grad.adj_offset_sum
        );

        // Check dL/d(bx[1])
        let h_b = 1e-10;
        let mut rf_p = rf.clone();
        let mut rf_m = rf.clone();
        rf_p.b1[1].0 += h_b;
        rf_m.b1[1].0 -= h_b;
        let fd_b =
            (dot6(pulse_forward(&pools, ls, REST6, &rf_p, 1.0, |_| base_off, None), adj_out)
                - dot6(pulse_forward(&pools, ls, REST6, &rf_m, 1.0, |_| base_off, None), adj_out))
                / (2.0 * h_b);
        let err_b = (grad.adj_b1[1].0 - fd_b).abs() / fd_b.abs().max(1e-12);
        assert!(err_b < 1e-7, "{ls:?}: b1 err={err_b} ({} vs {fd_b})", grad.adj_b1[1].0);
    }

    // 2. Sequence-level autodiff (includes FreeEvent bound_extra_turn VJP!).
    let seq = DiffSequence {
        voxel_m: [1e-3; 3],
        span: [1.0; 3],
        events: vec![
            DiffEvent::Rf(RfEventDiff {
                rf: rf.clone(),
                scale: 1.0,
                phase_rad: 0.2,
                freq_hz: -1200.0,
                grad_hz_per_m: [0.0; 3],
                use_: RfUse::Saturation,
            }),
            // Short free interval (20 us ~ 1.7 * T2b) so bound transverse survives and exercises
            // bound_extra_turn during FreeEvent!
            DiffEvent::Free(FreeEvent { duration_s: 20e-6, moment_cycles_per_m: [0.0; 3] }),
            DiffEvent::Readout(ReadoutEvent { phase_rad: 0.0, demod_k: [0.0; 3] }),
            DiffEvent::Free(FreeEvent { duration_s: 5e-3, moment_cycles_per_m: [0.0; 3] }),
        ],
    };
    let want_b1 = vec![false; seq.events.len()];
    for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        let cfg = SimConfig { cycles: Some(2), b0_hz: 30.0, lineshape: ls, ..Default::default() };
        let adj_sig = [(1.0, 0.5)];
        let adj_mz = [0.2];
        let adj_bz = [0.0];
        let seeds = ReadoutAdjoints { signals: &adj_sig, mz: &adj_mz, bz: &adj_bz };
        let eval_loss = |s: &DiffSequence, c: &SimConfig| {
            let (ev, _) =
                evaluate_and_vjp(s, &tissue, c, &want_b1, seeds, BackwardOptions::default())
                    .unwrap();
            let (rx, ry) = ev.signals[0];
            rx + 0.5 * ry + 0.2 * ev.mz[0]
        };
        let (_, g) =
            evaluate_and_vjp(&seq, &tissue, &cfg, &want_b1, seeds, BackwardOptions::default())
                .unwrap();

        // Check free_duration[1] (the 20 us interval where bound transverse rotates at -700 Hz!).
        let h_dt = 1e-9;
        let mut s_p = seq.clone();
        let mut s_m = seq.clone();
        if let DiffEvent::Free(f) = &mut s_p.events[1] {
            f.duration_s += h_dt;
        }
        if let DiffEvent::Free(f) = &mut s_m.events[1] {
            f.duration_s -= h_dt;
        }
        let fd_dt = (eval_loss(&s_p, &cfg) - eval_loss(&s_m, &cfg)) / (2.0 * h_dt);
        let err_dt = (g.free_duration[1] - fd_dt).abs() / fd_dt.abs().max(1e-12);
        assert!(
            err_dt < 1e-7,
            "{ls:?}: free_duration err={err_dt} ({} vs {fd_dt})",
            g.free_duration[1]
        );

        // Check rf_freq[0]
        let h_f = 1e-3;
        let mut s_p = seq.clone();
        let mut s_m = seq.clone();
        if let DiffEvent::Rf(r) = &mut s_p.events[0] {
            r.freq_hz += h_f;
        }
        if let DiffEvent::Rf(r) = &mut s_m.events[0] {
            r.freq_hz -= h_f;
        }
        let fd_f = (eval_loss(&s_p, &cfg) - eval_loss(&s_m, &cfg)) / (2.0 * h_f);
        let err_f = (g.rf_freq[0] - fd_f).abs() / fd_f.abs().max(1e-12);
        assert!(err_f < 1e-7, "{ls:?}: rf_freq err={err_f} ({} vs {fd_f})", g.rf_freq[0]);
    }
}

#[test]
fn three_tesla_tissue_table_and_expanded_mrs_presets_are_valid() {
    let t3 = load_tissues(Path::new("data/brain_3t.csv")).unwrap();
    let t7 = load_tissues(Path::new("data/brain_7t.csv")).unwrap();
    for name in ["GM", "WM", "CSF"] {
        assert!(t3.contains_key(name), "missing {name} in 3T table");
    }
    // Physical field trends: 3T has shorter T1 and longer T2/T2* than 7T in GM and WM.
    assert!(t3["GM"].t1 < t7["GM"].t1 && t3["WM"].t1 < t7["WM"].t1);
    assert!(t3["GM"].t2 > t7["GM"].t2 && t3["WM"].t2 > t7["WM"].t2);
    assert!(t3["GM"].t2star > t7["GM"].t2star && t3["WM"].t2star > t7["WM"].t2star);

    // New MRS presets: myo_inositol, glutamine, taurine, glutathione + 3T/7T T2 values.
    for (name, expected_spins) in [
        ("myo_inositol", 6),
        ("mi", 6),
        ("glutamine", 5),
        ("gln", 5),
        ("taurine", 4),
        ("tau", 4),
        ("glutathione", 3),
        ("gsh", 3),
    ] {
        let sys = mrs_preset(name).unwrap();
        assert_eq!(sys.shifts_ppm.len(), expected_spins, "{name}");
        let t2_3t = preset_t2_s(name, 3.0).expect("3T T2 present");
        let t2_7t = preset_t2_s(name, 7.0).expect("7T T2 present");
        assert!(t2_3t > t2_7t, "{name}: expected 3T T2 ({t2_3t}) > 7T T2 ({t2_7t})");
        assert!(preset_t2_s(name, 1.5).is_none());
        // Verify quantum simulation succeeds on a short spin echo.
        let res = mrs::simulate(
            &sys,
            &MrsSequence::SpinEcho { te_s: 0.030 },
            MrsSettings { field_t: 3.0, samples: 16, bandwidth_hz: 1000.0, ..Default::default() },
        )
        .unwrap();
        assert_eq!(res.fid.len(), 16);
    }
}

#[test]
fn cest_ph_scaling_per_solute_t1_and_pulsatile_bbb_work_as_specified() {
    let csv = Path::new("data/compartments.csv");
    let rows = load_preset_rows(csv).unwrap();

    // 1. CEST pH scaling: k(pH) = k0 * 10^(pH - 7) on labile pools, untouched on rNOE.
    let m70 = load_preset(csv, "cest_7t_gm", PresetOptions { ph: Some(7.0), ..Default::default() })
        .unwrap();
    let m75 = load_preset(csv, "cest_7t_gm", PresetOptions { ph: Some(7.5), ..Default::default() })
        .unwrap();
    let factor = 10.0_f64.powf(0.5);
    for (ex70, ex75) in m70.water_exchange.iter().zip(&m75.water_exchange) {
        let name = &m70.water[ex70.from].name;
        if name == "noe" {
            assert!((ex75.rate - ex70.rate).abs() < 1e-12, "rNOE must stay pH-independent");
        } else {
            assert!(
                (ex75.rate / ex70.rate - factor).abs() < 1e-12,
                "{name}: expected 10^0.5 scaling, got {}",
                ex75.rate / ex70.rate
            );
        }
    }
    // Invalid pH or --ph on non-CEST must fail.
    assert!(
        load_preset(csv, "cest_7t_gm", PresetOptions { ph: Some(3.5), ..Default::default() })
            .is_err()
    );
    assert!(
        load_preset(csv, "cest_7t_gm", PresetOptions { ph: Some(9.5), ..Default::default() })
            .is_err()
    );
    assert!(
        load_preset(csv, "bbb_gm", PresetOptions { ph: Some(7.2), ..Default::default() }).is_err()
    );

    // 2. Optional per-solute T1 overrides water T1 for that solute only.
    let mut custom_rows = rows;
    let mut amide_t1 = custom_rows
        .iter()
        .find(|r| r.preset == "cest_7t_gm" && r.compartment == "amide" && r.parameter == "t2")
        .unwrap()
        .clone();
    amide_t1.parameter = "t1".into();
    amide_t1.value = 1100.0;
    custom_rows.push(amide_t1);
    let m_custom = preset_from_rows(&custom_rows, "cest_7t_gm", PresetOptions::default()).unwrap();
    let amide = m_custom.water.iter().find(|w| w.name == "amide").unwrap();
    let glut = m_custom.water.iter().find(|w| w.name == "glutamate").unwrap();
    assert!((amide.t1 - 1.1).abs() < 1e-12);
    assert!((glut.t1 - m_custom.water[0].t1).abs() < 1e-12);

    // 3. Pulsatile BBB: cardiac_phase modulates blood velocity, resp_phase still rejected.
    let sys = load_preset(
        csv,
        "bbb_gm",
        PresetOptions { cardiac_phase: Some(0.0), ..Default::default() },
    )
    .unwrap();
    let dia = load_preset(
        csv,
        "bbb_gm",
        PresetOptions { cardiac_phase: Some(0.5), ..Default::default() },
    )
    .unwrap();
    let v_sys = sys.water[1].velocity[2];
    let v_dia = dia.water[1].velocity[2];
    assert!((v_sys / v_dia - 1.14 / 0.86).abs() < 1e-12, "v_sys={v_sys}, v_dia={v_dia}");
    assert!(
        load_preset(csv, "bbb_gm", PresetOptions { resp_phase: Some(0.0), ..Default::default() })
            .is_err()
    );
}

#[test]
fn ihmt_from_pulseq_distinguishes_single_vs_dual_band_saturation_and_works_via_cli() {
    // Construct two Pulseq `.seq` files with identical RMS B1+ (5 uT) over 10 ms:
    // - single-band: +7 kHz CW saturation
    // - dual-band: cosine-modulated +/- 7 kHz saturation (same total power!)
    let n = 400usize;
    let dt = 25e-6; // 10 ms total, Nyquist = 20 kHz > 7 kHz
    let f0 = 7000.0;
    let amp_hz_single = 5e-6 * GAMMA_HZ_PER_T;
    let amp_hz_dual = amp_hz_single * 2.0_f64.sqrt(); // cos(wt) has RMS = peak / sqrt(2)

    let build_seq = |dual: bool| -> String {
        let mut mag = Vec::with_capacity(n);
        let mut ph = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64 + 0.5) * dt;
            if dual {
                let v = (TAU * f0 * t).cos();
                mag.push(v.abs());
                ph.push(if v >= 0.0 { 0.0 } else { 0.5 }); // Pulseq phase shape is in cycles [0,1)
            } else {
                mag.push(1.0);
                ph.push((f0 * t).rem_euclid(1.0));
            }
        }
        let amp = if dual { amp_hz_dual } else { amp_hz_single };
        let fmt_shape = |id: usize, vals: &[f64]| -> String {
            let mut s = format!("shape_id {id}\nnum_samples {}\n", vals.len());
            for v in vals {
                s.push_str(&format!("{v:.8}\n"));
            }
            s
        };
        format!(
            "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\
             [DEFINITIONS]\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 2.5e-5\n\
             [BLOCKS]\n1 1000 1 0 0 0 0 0\n\
             [RF]\n1 {amp:.6} 1 2 0 0 0 0\n\
             [SHAPES]\n{}{}",
            fmt_shape(1, &mag),
            fmt_shape(2, &ph),
        )
    };

    let base_exp = || IhmtExperiment {
        model: IhmtModel {
            ratio: 0.2,
            delta: 0.65,
            water_r1: 1.0,
            bound_r1: 2.0,
            dipolar_r1: 100.0,
            exchange: 40.0,
            local_hz: 6000.0,
        },
        water_t2: 0.05,
        bound_t2: 12e-6,
        b0_hz: 0.0,
        steps: Vec::new(),
        spgr: false,
        dummy_cycles: None,
        gaussian: false,
        resolve_sidebands: false,
    };

    let seq_single = build_seq(false);
    let seq_dual = build_seq(true);
    let exp_single = base_exp().with_pulseq_steps(&seq_single, 7.0).unwrap();
    let exp_dual = base_exp().with_pulseq_steps(&seq_dual, 7.0).unwrap();

    let st_single = exp_single.run().unwrap();
    let st_dual = exp_dual.run().unwrap();
    let last_single = st_single.last().unwrap();
    let last_dual = st_dual.last().unwrap();

    // Single-band builds dipolar order (index 5) and saturates water LESS than dual-band (ihMT!).
    assert!(last_single[5].abs() > 1e-3, "single-band dipolar = {}", last_single[5]);
    assert!(last_dual[5].abs() < 1e-4, "dual-band dipolar should cancel: {}", last_dual[5]);
    assert!(
        last_single[2] > last_dual[2] + 1e-4,
        "expected ihMT contrast Mz_single ({}) > Mz_dual ({})",
        last_single[2],
        last_dual[2]
    );
}
