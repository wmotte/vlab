use crate::common;
#[allow(unused_imports)]
use common::Builder;
#[allow(unused_imports)]
use std::{collections::BTreeMap, f64::consts::PI, path::Path};
#[allow(unused_imports)]
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, PresetOptions},
    hardware::{
        motion::MotionModel,
        nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm},
    },
    pdg::{self, PdgSettings},
    pulse::block,
    seq::{Adc, Block, RfUse, Sequence},
    signal::{self, Program, Settings, Spread},
    tissue::Tissue,
    trajectory,
};

// =========================================================================
// Feature 3: Nonlinear gradients & higher-order B0 shims
// =========================================================================

#[test]
fn nonlinear_jacobian_and_gradient_match_finite_differences() {
    let text = std::fs::read_to_string("data/hardware/head_insert_nonlinear_assumed.json")
        .expect("head-insert nonlinearity preset");
    let nl: NonlinearFields = serde_json::from_str(&text).expect("parse nonlinear preset");
    nl.validate().expect("valid preset");
    assert!(!nl.is_ideal());

    let h = 1e-6;
    for r in [[0.0, 0.0, 0.0], [0.06, -0.04, 0.05], [-0.08, 0.07, -0.03]] {
        let j = nl.jacobian(r);
        let disp = nl.displacement(r);
        let phi = nl.phi(r);
        for a in 0..3 {
            assert!((disp[a] - (phi[a] - r[a])).abs() < 1e-14);
        }
        // Central finite differences: J[a][b] = d Phi_a / d r_b.
        for b in 0..3 {
            let mut rp = r;
            let mut rm = r;
            rp[b] += h;
            rm[b] -= h;
            let fp = nl.phi(rp);
            let fm = nl.phi(rm);
            for a in 0..3 {
                let fd = (fp[a] - fm[a]) / (2.0 * h);
                assert!(
                    (j[a][b] - fd).abs() < 1e-9,
                    "J[{a}][{b}] mismatch at {r:?}: analytic={} fd={fd}",
                    j[a][b]
                );
            }
        }
        // Verify effective_gradient(g, r) == grad_r (sum_a g_a Phi_a(r)).
        let g = [0.025, -0.018, 0.031];
        let geff = nl.effective_gradient(g, r);
        for b in 0..3 {
            let mut rp = r;
            let mut rm = r;
            rp[b] += h;
            rm[b] -= h;
            let fp = nl.phi(rp);
            let fm = nl.phi(rm);
            let vp: f64 = (0..3).map(|a| g[a] * fp[a]).sum();
            let vm: f64 = (0..3).map(|a| g[a] * fm[a]).sum();
            let fd = (vp - vm) / (2.0 * h);
            assert!(
                (geff[b] - fd).abs() < 1e-10,
                "geff[{b}] mismatch: analytic={} fd={fd}",
                geff[b]
            );
        }
    }
}

#[test]
fn nonlinear_effective_b_matrix_matches_bammer_lt_b_l() {
    let text = std::fs::read_to_string("data/hardware/head_insert_nonlinear_assumed.json")
        .expect("head-insert preset");
    let nl: NonlinearFields = serde_json::from_str(&text).expect("parse");
    let r = [0.07, -0.05, 0.06];
    let l = nl.jacobian(r);
    // Anisotropic symmetric b-matrix [xx, yy, zz, xy, xz, yz].
    let b_voigt = [1200.0, 850.0, 950.0, 140.0, -90.0, 210.0];
    let b_full = [
        [b_voigt[0], b_voigt[3], b_voigt[4]],
        [b_voigt[3], b_voigt[1], b_voigt[5]],
        [b_voigt[4], b_voigt[5], b_voigt[2]],
    ];
    let got = nl.effective_b_matrix(b_voigt, r);
    // Explicit L^T * B * L
    let mut bl = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                bl[i][j] += b_full[i][k] * l[k][j];
            }
        }
    }
    let mut lt_b_l = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                lt_b_l[i][j] += l[k][i] * bl[k][j];
            }
        }
    }
    let expected =
        [lt_b_l[0][0], lt_b_l[1][1], lt_b_l[2][2], lt_b_l[0][1], lt_b_l[0][2], lt_b_l[1][2]];
    for (i, (a, b)) in got.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-9, "b_eff[{i}]: got {a}, expected {b}");
    }
}

#[test]
fn nonlinear_trajectory_and_apply_at_voxel_match_exact_phase() {
    // Cubic gradient nonlinearity + static 2nd-order B0 + linear-ramp dynamic B0 shim.
    let nl = NonlinearFields {
        name: "test_nl".into(),
        source: "unit_test".into(),
        gradient_axes: [
            vec![PolyTerm { coeff: -2.0, px: 3, py: 0, pz: 0 }],
            vec![PolyTerm { coeff: 1.5, px: 0, py: 1, pz: 2 }],
            vec![PolyTerm { coeff: -1.0, px: 2, py: 0, pz: 1 }],
        ],
        static_b0_hz: vec![PolyTerm { coeff: 5000.0, px: 1, py: 1, pz: 0 }],
        dynamic_b0: vec![DynamicB0Channel {
            name: "z2_shim".into(),
            terms: vec![PolyTerm { coeff: 2000.0, px: 0, py: 0, pz: 2 }],
            waveform: vec![(0.0, 0.0), (0.01, 2.0)],
        }],
    };
    nl.validate().expect("valid");

    let gx = 0.01;
    let gy = -0.008;
    let gz = 0.012;
    let dur = 0.01;
    let mut seq = Builder::new().finish();
    seq.gradients =
        vec![vec![(0.0, gx), (dur, gx)], vec![(0.0, gy), (dur, gy)], vec![(0.0, gz), (dur, gz)]];
    seq.adc = vec![Adc { samples: 1, dwell: dur, delay: 0.0, freq: 0.0, phase: 0.0 }];
    seq.blocks = vec![Block {
        duration: dur,
        rf: None,
        gradients: [Some(0), Some(1), Some(2)],
        adc: Some(0),
    }];

    let r = [0.05, -0.04, 0.06];
    let t_adc = 0.5 * dur;
    let phi = nl.phi(r);
    let m0 =
        [GAMMA_HZ_PER_T * gx * t_adc, GAMMA_HZ_PER_T * gy * t_adc, GAMMA_HZ_PER_T * gz * t_adc];
    let static_hz = nl.static_b0(r);
    let b0_cycles = nl.b0_integral_cycles(r, 0.0, t_adc);
    let expected_b0 = static_hz * t_adc + 2000.0 * r[2] * r[2] * 0.5 * 1.0 * t_adc;
    assert!((b0_cycles - expected_b0).abs() < 1e-12);

    // Check `trajectory::Acquisition` with explicit k_per_m, times_s, and nonlinear field model!
    let json_in = serde_json::json!({
        "xyz_m": [r],
        "receive": [[[1.0, 0.0]]],
        "b0_hz": [0.0],
        "r2star_per_s": [0.0],
        "image": [[1.0, 0.0]],
        "k_per_m": [m0],
        "times_s": [t_adc],
    });
    let mut acq: trajectory::Acquisition = serde_json::from_value(json_in).expect("acq");
    acq.set_nonlinear(Some(nl.clone())).expect("set_nonlinear");
    let enc = acq.sample(&BTreeMap::new(), false).expect("encode with nonlinear fields");
    let expected_cycles = phi[0] * m0[0] + phi[1] * m0[1] + phi[2] * m0[2] + b0_cycles;
    let ang = -2.0 * PI * expected_cycles;
    let (re, im) = (enc.samples[0][0][0], enc.samples[0][0][1]);
    assert!(
        (re - ang.cos()).hypot(im - ang.sin()) < 1e-8,
        "nonlinear trajectory phase mismatch: got ({re}, {im}), expected ({}, {})",
        ang.cos(),
        ang.sin()
    );

    // Verify `apply_at_voxel` preserves exact total field at voxel centre `r` without Euler
    // double-counting: `b0_offset_integral + modified_grad_moment . r == phi . m0 + b0_cycles`!
    let at_seq = nl.apply_at_voxel(&seq, r, true).expect("apply_at_voxel");
    let b0_w = at_seq.b0_offset(0).expect("b0 offset attached");
    let trapz = |w: &[(f64, f64)]| -> f64 {
        let mut s = 0.0;
        for p in w.windows(2) {
            let a = p[0].0.max(0.0);
            let b = p[1].0.min(t_adc);
            if b > a {
                let slope = (p[1].1 - p[0].1) / (p[1].0 - p[0].0);
                let va = p[0].1 + slope * (a - p[0].0);
                let vb = p[0].1 + slope * (b - p[0].0);
                s += 0.5 * (va + vb) * (b - a);
            }
        }
        s
    };
    let b0_part = trapz(b0_w);
    let grad_part: f64 = (0..3)
        .map(|ax| {
            let gi = at_seq.blocks[0].gradients[ax].expect("grad axis");
            GAMMA_HZ_PER_T * trapz(&at_seq.gradients[gi]) * r[ax]
        })
        .sum();
    let total_at_r = b0_part + grad_part;
    assert!(
        (total_at_r - expected_cycles).abs() < 1e-8,
        "apply_at_voxel total field at r mismatch: got {total_at_r}, expected {expected_cycles}"
    );
    // And with `include_voxel_gradient = false`, b0_offset carries exactly `(phi - r).m0 + b0_cycles`.
    let at_centre_only = nl.apply_at_voxel(&seq, r, false).expect("apply_at_voxel centre-only");
    let got_centre_only = trapz(at_centre_only.b0_offset(0).expect("b0 offset"));
    let disp = nl.displacement(r);
    let expected_centre_only = disp[0] * m0[0] + disp[1] * m0[1] + disp[2] * m0[2] + b0_cycles;
    assert!(
        (got_centre_only - expected_centre_only).abs() < 1e-8,
        "apply_at_voxel centre-only mismatch: got {got_centre_only}, expected {expected_centre_only}"
    );
}

// =========================================================================
// Feature 4: Phase Distribution Graphs (PDG) vs Isochromats (`signal::simulate`)
// =========================================================================

fn make_gre_seq(flip_deg: f64, te_s: f64, tr_s: f64, spoiler_cycles_per_voxel: f64) -> Sequence {
    let rf_dur = 2e-4;
    let sp_dur = 2e-3;
    let sp_amp = spoiler_cycles_per_voxel / (common::VOXEL * GAMMA_HZ_PER_T * sp_dur);
    let wait_te = te_s - 0.5 * rf_dur;
    let wait_post = (tr_s - te_s - sp_dur).max(1e-4);
    Builder::new()
        .rf_event(block(rf_dur, flip_deg), 0.0, RfUse::Excitation)
        .wait(wait_te)
        .read()
        .grad_const(sp_dur, [0.0, 0.0, sp_amp])
        .wait(wait_post)
        .finish()
}

fn r2_prime(t: &Tissue) -> f64 {
    (1.0 / t.t2star - 1.0 / t.t2).max(0.0)
}

#[test]
fn pdg_matches_isochromats_on_spoiled_gre_1pool_and_2pool_mt() {
    let seq = make_gre_seq(15.0, 5e-3, 25e-3, 8.0);
    let prog = Program::new(&seq).expect("program");

    // 1. 1-pool water with T2* < T2 and nonzero B0
    let t1pool = Tissue::water(1.0, 1.4, 0.06, 0.03);
    let pdg_1 = pdg::simulate(
        &seq,
        &t1pool.pools,
        r2_prime(&t1pool),
        &PdgSettings { b0_hz: 17.5, cycles: Some(40), ..PdgSettings::default() },
    )
    .expect("pdg 1-pool");
    assert!(pdg_1.within_tolerance);
    let iso_1 = signal::simulate(
        &prog,
        &t1pool.pools,
        &Settings {
            b0: 17.5,
            cycles: Some(40),
            spins: 4096,
            spread: Spread::Lorentz(r2_prime(&t1pool)),
            ..Settings::default()
        },
    )
    .expect("iso 1-pool");
    let d1 = (pdg_1.transverse[0][0] - iso_1.transverse[0].0)
        .hypot(pdg_1.transverse[0][1] - iso_1.transverse[0].1);
    assert!(
        d1 < 2e-3,
        "PDG vs iso 1-pool GRE mismatch {d1:.5}: pdg={:?}, iso={:?}",
        pdg_1.transverse[0],
        iso_1.transverse[0]
    );
    assert!(
        (pdg_1.longitudinal[0] - iso_1.longitudinal[0]).abs() < 2e-3,
        "longitudinal mismatch: pdg={}, iso={}",
        pdg_1.longitudinal[0],
        iso_1.longitudinal[0]
    );

    // 2. 2-pool MT white matter (steady state!)
    let mut wm = Tissue::water(0.71, 1.15, 0.045, 0.025);
    wm.pools.bound_fraction = 0.14;
    wm.pools.k_bound_to_water = 23.0;
    wm.pools.r1_bound = 2.0;
    wm.pools.t2_bound = 12e-6;
    let pdg_mt = pdg::simulate(
        &seq,
        &wm.pools,
        r2_prime(&wm),
        &PdgSettings { b0_hz: -12.0, ..PdgSettings::default() },
    )
    .expect("pdg 2-pool MT");
    assert!(pdg_mt.converged && pdg_mt.within_tolerance);
    let iso_mt = signal::simulate(
        &prog,
        &wm.pools,
        &Settings {
            b0: -12.0,
            spins: 4096,
            spread: Spread::Lorentz(r2_prime(&wm)),
            ..Settings::default()
        },
    )
    .expect("iso 2-pool MT");
    let d_mt = (pdg_mt.transverse[0][0] - iso_mt.transverse[0].0)
        .hypot(pdg_mt.transverse[0][1] - iso_mt.transverse[0].1);
    assert!(
        d_mt < 2e-3,
        "PDG vs iso 2-pool MT GRE mismatch {d_mt:.5}: pdg={:?}, iso={:?}",
        pdg_mt.transverse[0],
        iso_mt.transverse[0]
    );
}

#[test]
fn pdg_matches_isochromats_on_spin_echo_and_refocuses_t2prime() {
    let te = 40e-3;
    let half = te / 2.0;
    let crush_dur = 2e-3;
    let crush_amp = 6.0 / (common::VOXEL * GAMMA_HZ_PER_T * crush_dur);
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(half - crush_dur)
        .grad_const(crush_dur, [crush_amp, 0.0, 0.0])
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .grad_const(crush_dur, [crush_amp, 0.0, 0.0])
        .wait(half - crush_dur)
        .read()
        .finish();

    let t_short_t2s = Tissue::water(1.0, 1.5, 0.050, 0.010); // huge R2' = 80/s!
    let t_no_t2p = Tissue::water(1.0, 1.5, 0.050, 0.050);
    let res_short = pdg::simulate(
        &seq,
        &t_short_t2s.pools,
        r2_prime(&t_short_t2s),
        &PdgSettings { b0_hz: 35.0, cycles: Some(1), ..PdgSettings::default() },
    )
    .expect("pdg SE");
    let res_no_t2p = pdg::simulate(
        &seq,
        &t_no_t2p.pools,
        r2_prime(&t_no_t2p),
        &PdgSettings { b0_hz: 35.0, cycles: Some(1), ..PdgSettings::default() },
    )
    .expect("pdg SE no T2'");

    let mag_short = res_short.transverse[0][0].hypot(res_short.transverse[0][1]);
    let mag_no_t2p = res_no_t2p.transverse[0][0].hypot(res_no_t2p.transverse[0][1]);
    let expected = (-te / 0.050).exp();
    assert!(
        (mag_short - mag_no_t2p).abs() < 2e-3,
        "T2' not refocused: {mag_short} vs {mag_no_t2p}"
    );
    assert!(
        (mag_short - expected).abs() < 5e-3,
        "SE amplitude {mag_short} vs exp(-TE/T2) {expected}"
    );

    let prog = Program::new(&seq).expect("program");
    let iso = signal::simulate(
        &prog,
        &t_short_t2s.pools,
        &Settings {
            b0: 35.0,
            cycles: Some(1),
            spins: 4096,
            spread: Spread::Lorentz(r2_prime(&t_short_t2s)),
            ..Settings::default()
        },
    )
    .expect("iso SE");
    let diff = (res_short.transverse[0][0] - iso.transverse[0].0)
        .hypot(res_short.transverse[0][1] - iso.transverse[0].1);
    assert!(
        diff < 5e-3,
        "SE PDG vs iso mismatch {diff:.5}: pdg={:?}, iso={:?}",
        res_short.transverse[0],
        iso.transverse[0]
    );
}

#[test]
fn pdg_matches_isochromats_on_stimulated_echo_steam() {
    let te_half = 10e-3;
    let tm = 50e-3;
    let g_dur = 2e-3;
    let g_deph = 8.0 / (common::VOXEL * GAMMA_HZ_PER_T * g_dur);
    let g_tm = 13.0 / (common::VOXEL * GAMMA_HZ_PER_T * g_dur);
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(g_dur, [g_deph, 0.0, 0.0])
        .wait(te_half - g_dur)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(g_dur, [0.0, g_tm, 0.0])
        .wait(tm - g_dur)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(g_dur, [g_deph, 0.0, 0.0])
        .wait(te_half - g_dur)
        .read()
        .finish();

    let tissue = Tissue::water(1.0, 0.8, 0.06, 0.02);
    let res = pdg::simulate(
        &seq,
        &tissue.pools,
        r2_prime(&tissue),
        &PdgSettings { b0_hz: 10.0, cycles: Some(1), ..PdgSettings::default() },
    )
    .expect("pdg STEAM");
    let mag = res.transverse[0][0].hypot(res.transverse[0][1]);
    let expected = 0.5 * (-2.0 * te_half / 0.06).exp() * (-tm / 0.8).exp();
    assert!(
        (mag - expected).abs() < 3e-3,
        "STEAM amplitude {mag:.5} vs analytical 0.5*exp(-TE/T2)*exp(-TM/T1) = {expected:.5}"
    );

    let prog = Program::new(&seq).expect("program");
    let iso = signal::simulate(
        &prog,
        &tissue.pools,
        &Settings {
            b0: 10.0,
            cycles: Some(1),
            spins: 4096,
            spread: Spread::Lorentz(r2_prime(&tissue)),
            ..Settings::default()
        },
    )
    .expect("iso STEAM");
    let diff = (res.transverse[0][0] - iso.transverse[0].0)
        .hypot(res.transverse[0][1] - iso.transverse[0].1);
    assert!(diff < 3e-3, "STEAM PDG vs iso mismatch {diff:.5}");
}

#[test]
fn pdg_matches_isochromats_on_bssfp_banding_profile() {
    let tr = 10e-3;
    let te = 5e-3;
    let mut seq = Builder::new()
        .pulse(35.0, 0.0, RfUse::Excitation)
        .wait(te)
        .read()
        .wait(tr - te)
        .pulse(35.0, PI, RfUse::Excitation)
        .wait(te)
        .read()
        .wait(tr - te)
        .finish();
    seq.adc[1].phase = PI;

    let prog = Program::new(&seq).expect("program");
    let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
    for b0 in [0.0, 20.0, 45.0, 50.0] {
        let p = pdg::simulate(
            &seq,
            &tissue.pools,
            r2_prime(&tissue),
            &PdgSettings { b0_hz: b0, max_cycles: 400, steady_tol: 1e-6, ..PdgSettings::default() },
        )
        .expect("pdg bSSFP");
        let iso = signal::simulate(
            &prog,
            &tissue.pools,
            &Settings { b0, spins: 64, ..Settings::default() },
        )
        .expect("iso bSSFP");
        for i in 0..2 {
            let d = (p.transverse[i][0] - iso.transverse[i].0)
                .hypot(p.transverse[i][1] - iso.transverse[i].1);
            assert!(
                d < 1e-3,
                "bSSFP b0={b0} readout {i} mismatch {d:.6}: pdg={:?}, iso={:?}",
                p.transverse[i],
                iso.transverse[i]
            );
        }
    }
}

#[test]
fn pdg_matches_stejskal_tanner_diffusion_and_handles_extreme_spoiler() {
    let delta = 10e-3;
    let big_delta = 25e-3;
    let g_amp = 0.030;
    let gap = big_delta - delta;
    let seq_diff = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [g_amp, 0.0, 0.0])
        .wait(gap / 2.0)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(gap / 2.0)
        .grad_const(delta, [g_amp, 0.0, 0.0])
        .read()
        .finish();
    let tissue = Tissue::water(1.0, 2.0, 0.08, 0.08);
    let d_coeff = 2.0e-9;
    let s0 = pdg::simulate(
        &seq_diff,
        &tissue.pools,
        0.0,
        &PdgSettings { cycles: Some(1), diffusion_m2_s: 0.0, ..PdgSettings::default() },
    )
    .expect("b=0");
    let sd = pdg::simulate(
        &seq_diff,
        &tissue.pools,
        0.0,
        &PdgSettings { cycles: Some(1), diffusion_m2_s: d_coeff, ..PdgSettings::default() },
    )
    .expect("b>0");
    let ratio = sd.transverse[0][0].hypot(sd.transverse[0][1])
        / s0.transverse[0][0].hypot(s0.transverse[0][1]);
    let q = 2.0 * PI * GAMMA_HZ_PER_T * g_amp * delta;
    let b_exact = q * q * (big_delta - delta / 3.0);
    let expected_ratio = (-b_exact * d_coeff).exp();
    assert!(
        (ratio - expected_ratio).abs() < 1e-4,
        "PGSE diffusion ratio {ratio:.6} vs exp(-bD) {expected_ratio:.6}"
    );

    // Extreme 4096-cycle spoiler in FLASH: zero aliasing and compact state graph!
    let seq_4096 = make_gre_seq(20.0, 5e-3, 25e-3, 4096.0);
    let res_4096 = pdg::simulate(
        &seq_4096,
        &tissue.pools,
        0.0,
        &PdgSettings { max_cycles: 500, ..PdgSettings::default() },
    )
    .expect("4096 spoiler");
    assert!(res_4096.converged && res_4096.within_tolerance);
    assert!(res_4096.peak_states < 400, "unexpectedly many states: {}", res_4096.peak_states);

    // Artificially low max_states must honestly report nonzero pruned_bound.
    let res_pruned = pdg::simulate(
        &seq_4096,
        &tissue.pools,
        0.0,
        &PdgSettings { cycles: Some(30), max_states: 16, prune_tol: 0.0, ..PdgSettings::default() },
    )
    .expect("pruned");
    assert!(res_pruned.pruned_bound > 1e-6, "pruned_bound should be > 0 when capped at 16 states");
}

// =========================================================================
// Feature 5: General time-dependent 3D spin motion
// =========================================================================

#[test]
fn motion_linear_velocity_matches_signal_velocity_and_m1() {
    let g_dur = 4e-3;
    let g_amp = 0.015;
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(g_dur, [g_amp, 0.0, 0.0])
        .grad_const(g_dur, [-g_amp, 0.0, 0.0])
        .read()
        .finish();

    let vx = 0.08;
    let motion = MotionModel::Linear { velocity_m_s: [vx, 0.0, 0.0], accel_m_s2: [0.0; 3] };
    let moved_seq = motion.apply_to_sequence(&seq, [0.0; 3], 1).expect("apply linear motion");

    let tissue = Tissue::water(1.0, 1.5, 0.1, 0.1);
    let sig_motion = signal::simulate(
        &Program::new(&moved_seq).expect("prog moved"),
        &tissue.pools,
        &Settings { cycles: Some(1), spins: 64, ..Settings::default() },
    )
    .expect("sim motion");
    let sig_vel = signal::simulate(
        &Program::new(&seq).expect("prog base"),
        &tissue.pools,
        &Settings { cycles: Some(1), spins: 64, velocity: [vx, 0.0, 0.0], ..Settings::default() },
    )
    .expect("sim velocity");

    let d = (sig_motion.transverse[0].0 - sig_vel.transverse[0].0)
        .hypot(sig_motion.transverse[0].1 - sig_vel.transverse[0].1);
    assert!(
        d < 1e-4,
        "MotionModel::Linear vs Settings::velocity mismatch {d:.6}: motion={:?}, vel={:?}",
        sig_motion.transverse[0],
        sig_vel.transverse[0]
    );
}

#[test]
fn motion_models_phase_quadrature_matches_fine_midpoint_integration() {
    let models = vec![
        MotionModel::Linear { velocity_m_s: [0.05, -0.02, 0.01], accel_m_s2: [0.8, -0.4, 0.3] },
        MotionModel::Harmonic { amplitude_m: [0.002, 0.001, 0.003], freq_hz: 1.2, phase_rad: 0.4 },
        MotionModel::Table {
            times_s: vec![0.0, 0.004, 0.010],
            displacements_m: vec![
                [0.0, 0.0, 0.0],
                [0.001, -0.0005, 0.002],
                [0.0025, 0.001, -0.001],
            ],
            periodic: false,
        },
        MotionModel::Rigid {
            pivot_m: [0.01, -0.02, 0.0],
            times_s: vec![0.0, 0.010],
            rotations_deg: vec![[0.0, 0.0, 0.0], [1.5, -2.0, 3.0]],
            translations_m: vec![[0.0, 0.0, 0.0], [0.001, -0.002, 0.0015]],
            periodic: false,
        },
        MotionModel::Sum {
            models: vec![
                MotionModel::Linear { velocity_m_s: [0.03, 0.0, 0.0], accel_m_s2: [0.0; 3] },
                MotionModel::Harmonic {
                    amplitude_m: [0.0, 0.0015, 0.0],
                    freq_hz: 2.0,
                    phase_rad: 1.1,
                },
            ],
        },
    ];

    let r0 = [0.04, -0.03, 0.02];
    let g_amp = [0.012, -0.009, 0.015];
    let t_a = 0.001;
    let t_b = 0.009;
    let mut seq = Builder::new().finish();
    seq.gradients = vec![
        vec![(0.0, 0.0), (0.004, g_amp[0]), (0.010, -g_amp[0])],
        vec![(0.0, g_amp[1]), (0.010, g_amp[1])],
        vec![(0.0, 0.0), (0.005, g_amp[2]), (0.010, 0.0)],
    ];
    let blk =
        Block { duration: 0.010, rf: None, gradients: [Some(0), Some(1), Some(2)], adc: None };
    seq.blocks.push(blk.clone());

    let eval_g = |w: &[(f64, f64)], t: f64| -> f64 {
        for pair in w.windows(2) {
            if t >= pair[0].0 && t <= pair[1].0 {
                let u = (t - pair[0].0) / (pair[1].0 - pair[0].0);
                return pair[0].1 + u * (pair[1].1 - pair[0].1);
            }
        }
        0.0
    };

    for m in &models {
        m.validate().expect("valid motion model");
        let got = m.gradient_phase_cycles(&seq, &blk, 0.0, (t_a, t_b), r0, None);
        let n = 4096usize;
        let dt = (t_b - t_a) / n as f64;
        let mut exact = 0.0;
        for i in 0..n {
            let t = t_a + (i as f64 + 0.5) * dt;
            let pos = m.position(r0, t);
            let mut dot_gr = 0.0;
            for ax in 0..3 {
                dot_gr += eval_g(&seq.gradients[ax], t) * pos[ax];
            }
            exact += GAMMA_HZ_PER_T * dot_gr * dt;
        }
        assert!(
            (got - exact).abs() < 1e-6,
            "motion phase mismatch: got {got:.9}, exact {exact:.9} for {m:?}"
        );
    }
}

// =========================================================================
// Feature 6a: Multi-peak human fat spectrum (`fat_6peak` & `water_fat`)
// =========================================================================

#[test]
fn fat_6peak_scales_with_field_and_water_fat_in_opposed_phase() {
    let csv = Path::new("data/compartments.csv");
    let fat7 = compartment::load_preset(
        csv,
        "fat_6peak",
        PresetOptions { field_t: 7.0, ..PresetOptions::default() },
    )
    .expect("fat_6peak 7T");
    let fat3 = compartment::load_preset(
        csv,
        "fat_6peak",
        PresetOptions { field_t: 3.0, ..PresetOptions::default() },
    )
    .expect("fat_6peak 3T");
    assert_eq!(fat7.water.len(), 6);
    let weight_sum: f64 = fat7.water.iter().map(|p| p.fraction).sum();
    assert!((weight_sum - 1.0).abs() < 1e-6, "fat weights sum to {weight_sum}");
    for (p7, p3) in fat7.water.iter().zip(&fat3.water) {
        assert_eq!(p7.name, p3.name);
        assert!(
            (p7.freq_offset_hz - p3.freq_offset_hz * (7.0 / 3.0)).abs() < 1e-9,
            "chemical shift must scale linearly with B0"
        );
    }

    // 50/50 water-fat voxel at 7T (default fraction 0.2 * target_scale 2.5 = 0.5).
    // Main methylene peak at -3.40 ppm -> -1013 Hz at 7T -> opposed-phase TE ~ 0.493 ms,
    // in-phase TE ~ 0.987 ms.
    let wf = compartment::load_preset(
        csv,
        "water_fat",
        PresetOptions { field_t: 7.0, target_scale: 2.5, ..PresetOptions::default() },
    )
    .expect("water_fat 7T");
    assert_eq!(wf.water.len(), 7);

    let eval_gre_mag = |te_s: f64| -> f64 {
        let seq = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).wait(te_s).read().finish();
        let out = compartment::simulate(
            &seq,
            &wf,
            &compartment::Settings { cycles: Some(1), ..compartment::Settings::default() },
        )
        .expect("run");
        out.total[0].0.hypot(out.total[0].1)
    };

    let mag_opposed = eval_gre_mag(0.493e-3);
    let mag_inphase = eval_gre_mag(0.987e-3);
    assert!(
        mag_inphase > 3.0 * mag_opposed,
        "water-fat 7T modulation missing: in-phase={mag_inphase:.4}, opposed-phase={mag_opposed:.4}"
    );
}

#[test]
fn adversarial_guards_for_pdg_motion_and_nonlinear() {
    let seq = make_gre_seq(15.0, 5e-3, 25e-3, 4.0);
    let tissue = Tissue::water(1.0, 1.2, 0.05, 0.03);
    // PDG rejects cycles=0, max_cycles=0, negative steady_tol
    assert!(
        pdg::simulate(
            &seq,
            &tissue.pools,
            0.0,
            &PdgSettings { cycles: Some(0), ..PdgSettings::default() }
        )
        .is_err()
    );
    assert!(
        pdg::simulate(
            &seq,
            &tissue.pools,
            0.0,
            &PdgSettings { cycles: None, max_cycles: 0, ..PdgSettings::default() }
        )
        .is_err()
    );
    assert!(
        pdg::simulate(
            &seq,
            &tissue.pools,
            0.0,
            &PdgSettings { steady_tol: -1e-5, ..PdgSettings::default() }
        )
        .is_err()
    );

    // MotionModel rejects tiny periodic period (< 0.1 ms) and deep Sum nesting (> 8)
    let bad_periodic = MotionModel::Table {
        times_s: vec![0.0, 1e-8],
        displacements_m: vec![[0.0; 3], [0.001, 0.0, 0.0]],
        periodic: true,
    };
    assert!(bad_periodic.validate().is_err());

    let mut nested = MotionModel::Static;
    for _ in 0..10 {
        nested = MotionModel::Sum { models: vec![nested] };
    }
    assert!(nested.validate().is_err());

    // NonlinearFields rejects degree > 8 and > 1024 terms, and handles non-monotonic times_s
    let bad_deg = NonlinearFields {
        static_b0_hz: vec![PolyTerm { px: 5, py: 4, pz: 0, coeff: 1.0 }],
        ..NonlinearFields::default()
    };
    assert!(bad_deg.validate().is_err());

    let nl_dyn = NonlinearFields {
        dynamic_b0: vec![DynamicB0Channel {
            name: "z2".into(),
            terms: vec![PolyTerm { px: 0, py: 0, pz: 2, coeff: 1000.0 }],
            waveform: vec![(0.0, 0.0), (0.01, 2.0)],
        }],
        ..NonlinearFields::default()
    };
    let times = [0.008, 0.002, 0.006];
    let pre = nl_dyn.precompute_dynamic_integrals(&times);
    for (idx, &t) in times.iter().enumerate() {
        let direct = nl_dyn.b0_integral_cycles([0.0, 0.0, 1.0], 0.0, t) / 1000.0;
        assert!((pre[0][idx] - direct).abs() < 1e-12);
    }
}

// =========================================================================
// Feature 1 (round 2): 8-channel pTx autodiff with VOP-SAR & gradient opt
// =========================================================================

fn make_test_vop_model(channels: usize) -> vlab::hardware::vop::VopModel {
    use vlab::hardware::vop::VopModel;
    // Construct valid Hermitian PSD matrices Q = A^H A so every eigenvalue is >= 0.
    let make_psd = |seed: usize, scale: f64| -> Vec<Vec<[f64; 2]>> {
        let mut q = vec![vec![[0.0; 2]; channels]; channels];
        for r in 0..2 {
            // Rank-2 PSD + small diagonal identity
            let v: Vec<[f64; 2]> = (0..channels)
                .map(|c| {
                    let ang = 0.7 * (c + 1 + seed * 3 + r * 5) as f64;
                    [ang.cos(), ang.sin()]
                })
                .collect();
            for i in 0..channels {
                for j in 0..channels {
                    // v_i * conj(v_j)
                    q[i][j][0] += scale * (v[i][0] * v[j][0] + v[i][1] * v[j][1]);
                    q[i][j][1] += scale * (v[i][1] * v[j][0] - v[i][0] * v[j][1]);
                }
            }
        }
        for (i, row) in q.iter_mut().enumerate() {
            row[i][0] += 0.25 * scale;
        }
        q
    };
    VopModel {
        name: "test_8ch_vop".into(),
        source: "unit_test".into(),
        channels,
        safety_factor: 1.4,
        volts_per_hz: None,
        max_channel_volts: Some(150.0),
        max_ut_per_volt: None,
        q_head: make_psd(0, 0.002),
        vops: (1..=4).map(|k| make_psd(k, 0.012)).collect(),
        ..VopModel::default()
    }
}

#[test]
fn ptx_autodiff_matches_finite_differences_with_vops_and_gradients() {
    use vlab::autodiff::{
        Lineshape, Objective, PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel,
        bloch::REST6,
    };

    let channels = 8usize;
    let samples = 6usize;
    let dt_s = 100e-6;
    let mut wm = Tissue::water(0.71, 1.15, 0.045, 0.025);
    wm.pools.bound_fraction = 0.14;
    wm.pools.k_bound_to_water = 23.0;
    wm.pools.r1_bound = 2.0;
    wm.pools.t2_bound = 12e-6;

    let voxels: Vec<PtxVoxel> = (0..5)
        .map(|i| {
            let x = -0.06 + 0.03 * i as f64;
            let y = 0.02 * ((i as f64) - 2.0);
            let z = -0.01 * (i as f64);
            let sens: Vec<[f64; 2]> = (0..channels)
                .map(|c| {
                    let ang = 0.4 * c as f64 + 8.0 * x - 5.0 * y;
                    let amp = 8.0 + 3.0 * ((c as f64 * 0.9 + i as f64).cos());
                    [amp * ang.cos(), amp * ang.sin()]
                })
                .collect();
            PtxVoxel {
                xyz_m: [x, y, z],
                b0_hz: -40.0 + 25.0 * i as f64,
                hz_per_volt: sens,
                weight: 1.0 + 0.2 * i as f64,
                target_flip_deg: 35.0,
                target_state: [0.0, 0.5, 0.8],
            }
        })
        .collect();

    let vops = make_test_vop_model(channels);
    // Low SAR limits so BOTH whole-head SAR and local 10g VOP hinges are strictly active!
    let penalties = PtxPenalties {
        rf_power_weight: 1e-4,
        smoothness_weight: 1e-3,
        head_sar_weight: 0.5,
        head_sar_limit_w_per_kg: 0.01,
        vop_sar_weight: 0.25,
        local_sar_limit_w_per_kg: 0.05,
        duty_tr_s: 0.02,
        max_channel_volts: Some(120.0),
        mz_weight: 0.7,
        max_grad_t_per_m: 0.035,
        grad_smoothness_weight: 0.05,
        ..Default::default()
    };

    for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        let prob = PtxPulseProblem::new(PtxConfig {
            tissue: wm.pools,
            lineshape: ls,
            initial: REST6,
            channels,
            samples,
            dt_s,
            voxels: voxels.clone(),
            objective: PtxObjective::MagnitudeFlip,
            penalties: penalties.clone(),
            fixed_gradient_t_m: None,
            optimize_gradient: true,
            vop_model: Some(&vops),
        })
        .expect("build ptx problem");

        let d = prob.dim();
        let x: Vec<f64> = (0..d)
            .map(|k| {
                if k < prob.rf_dim() {
                    18.0 * ((k as f64 * 0.37).sin())
                } else {
                    4.0 * ((k as f64 * 0.53).cos())
                }
            })
            .collect();
        let ev = prob.evaluate(&x).expect("eval");
        assert!(ev.penalty > 0.0, "SAR/VOP penalties should be active");

        let mut max_rel = 0.0_f64;
        let mut worst_info = String::new();
        for k in 0..d {
            let h = 1e-4;
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += h;
            xm[k] -= h;
            let fd =
                (prob.evaluate(&xp).unwrap().loss - prob.evaluate(&xm).unwrap().loss) / (2.0 * h);
            let denom = ev.grad[k].abs().max(fd.abs()).max(1e-6);
            let rel = (ev.grad[k] - fd).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
                worst_info = format!(
                    "k={k} (rf_dim={}): analytic={:.12e} fd={:.12e} loss={:.6e}",
                    prob.rf_dim(),
                    ev.grad[k],
                    fd,
                    ev.loss
                );
            }
        }
        assert!(
            max_rel < 1e-7,
            "8-ch pTx ({ls:?}) gradient mismatch vs finite diff: max_rel = {max_rel:.3e} ({worst_info})"
        );
    }

    // Adversarial validation checks
    assert!(
        PtxPulseProblem::new(PtxConfig {
            tissue: wm.pools,
            lineshape: Lineshape::Lorentz,
            initial: REST6,
            channels: 0,
            samples,
            dt_s,
            voxels: voxels.clone(),
            objective: PtxObjective::MagnitudeFlip,
            penalties: penalties.clone(),
            fixed_gradient_t_m: None,
            optimize_gradient: false,
            vop_model: None,
        })
        .is_err()
    );
    let mut bad_vop = vops.clone();
    bad_vop.q_head[0][1][0] += 10.0; // break Hermiticity
    assert!(
        PtxPulseProblem::new(PtxConfig {
            tissue: wm.pools,
            lineshape: Lineshape::Lorentz,
            initial: REST6,
            channels,
            samples,
            dt_s,
            voxels,
            objective: PtxObjective::MagnitudeFlip,
            penalties,
            fixed_gradient_t_m: None,
            optimize_gradient: false,
            vop_model: Some(&bad_vop),
        })
        .is_err()
    );
}

#[test]
fn ptx_lbfgsb_homogenizes_7t_b1_under_vop_sar_limit() {
    use vlab::autodiff::{
        Lineshape, Method, Objective, OptimConfig, PtxConfig, PtxObjective, PtxPenalties,
        PtxPulseProblem, PtxVoxel, bloch::REST6, optimize,
    };

    let channels = 8usize;
    let samples = 12usize;
    let dt_s = 100e-6;
    let water = Tissue::water(1.0, 1.4, 0.05, 0.03);
    // 16 3D voxels with severe 7T B1+ inhomogeneity (~3x variation in circularly polarized mode)
    let voxels: Vec<PtxVoxel> = (0..16)
        .map(|i| {
            let ix = (i % 4) as f64 - 1.5;
            let iy = (i / 4) as f64 - 1.5;
            let x = ix * 0.04;
            let y = iy * 0.04;
            let sens: Vec<[f64; 2]> = (0..channels)
                .map(|c| {
                    let phi_c = 2.0 * PI * c as f64 / channels as f64;
                    let cx = 0.11 * phi_c.cos();
                    let cy = 0.11 * phi_c.sin();
                    let dist = (x - cx).hypot(y - cy);
                    let amp = 3.5 / (0.04 + dist * dist * 12.0);
                    let phase = phi_c + 18.0 * (x * phi_c.cos() + y * phi_c.sin());
                    [amp * phase.cos(), amp * phase.sin()]
                })
                .collect();
            PtxVoxel {
                xyz_m: [x, y, 0.0],
                b0_hz: 60.0 * (x / 0.08) - 40.0 * (y / 0.08),
                hz_per_volt: sens,
                weight: 1.0,
                target_flip_deg: 30.0,
                target_state: [0.0, 0.5, 0.866],
            }
        })
        .collect();

    let vops = make_test_vop_model(channels);
    let penalties = PtxPenalties {
        rf_power_weight: 1e-6,
        smoothness_weight: 1e-5,
        head_sar_weight: 2.0,
        head_sar_limit_w_per_kg: 1.5,
        vop_sar_weight: 2.0,
        local_sar_limit_w_per_kg: 6.0,
        duty_tr_s: 0.03,
        max_channel_volts: Some(80.0),
        mz_weight: 0.5,
        ..PtxPenalties::default()
    };

    let prob = PtxPulseProblem::new(PtxConfig {
        tissue: water.pools,
        lineshape: Lineshape::Lorentz,
        initial: REST6,
        channels,
        samples,
        dt_s,
        voxels,
        objective: PtxObjective::MagnitudeFlip,
        penalties,
        fixed_gradient_t_m: None,
        optimize_gradient: true,
        vop_model: Some(&vops),
    })
    .expect("ptx problem");

    // Start from uniform CP-like low-amplitude drive
    let mut x0 = vec![0.0_f64; prob.dim()];
    for j in 0..samples {
        for c in 0..channels {
            let phi = -2.0 * PI * c as f64 / channels as f64;
            x0[2 * (j * channels + c)] = 5.0 * phi.cos();
            x0[2 * (j * channels + c) + 1] = 5.0 * phi.sin();
        }
    }
    let res = optimize(
        &prob,
        &x0,
        &OptimConfig { method: Method::LbfgsB, max_iters: 60, ..OptimConfig::default() },
    )
    .expect("optimize 8ch ptx");
    let sar = prob.sar_summary(&res.x);
    assert!(
        res.final_objective < 0.05 * res.initial_loss,
        "pTx failed to homogenize 7T B1+: init={:.4}, final_obj={:.4}",
        res.initial_loss,
        res.final_objective
    );
    assert!(
        sar.peak_channel_volts <= 80.0 + 1e-6,
        "voltage limit violated: {}",
        sar.peak_channel_volts
    );
    let local = sar.max_local_10g_sar_w_per_kg.expect("there is a VOP model");
    assert!(local <= 6.5, "VOP SAR too high: {}", local);

    // Export to Pulseq 1.5.1 dynamic 8-ch pTx `.seq` and verify exact round-trip via `seq::ptx::cycle_drives`!
    let seq_text = prob.to_pulseq_15(&res.x, 1.0).expect("export pulseq 1.5.1 pTx");
    let (parsed_seq, drives) =
        vlab::seq::ptx::cycle_drives(&seq_text, 7.0, 8).expect("parse exported pTx seq");
    assert_eq!(drives.len(), 1);
    assert_eq!(drives[0].channels, 8);
    assert_eq!(drives[0].hz.len(), samples * 8);
    assert!((parsed_seq.duration() - 0.03).abs() < 1e-4);
    let expected_v = prob.volts_from_x(&res.x);
    let mut max_rt_err = 0.0_f64;
    for (&a, &b) in expected_v.iter().zip(&drives[0].hz) {
        max_rt_err = max_rt_err.max((a[0] - b[0]).hypot(a[1] - b[1]));
    }
    assert!(
        max_rt_err < 1e-4,
        "Pulseq 1.5.1 pTx round-trip drive error too large: {max_rt_err:.3e}"
    );
    // Adversarial export guards: mismatched length & NaN must return Err cleanly.
    assert!(prob.to_pulseq_15(&res.x[..res.x.len() - 1], 1.0).is_err());
    let mut bad_x = res.x.clone();
    bad_x[0] = f64::NAN;
    assert!(prob.to_pulseq_15(&bad_x, 1.0).is_err());
}

// =========================================================================
// Feature 4a: 1D Slice-Selective PDG vs Isochromats (`signal::simulate`)
// =========================================================================

#[test]
fn pdg_slice_selective_sinc_matches_isochromats_with_spoiler() {
    // 1D slice-selective windowed sinc pulse (TBW=4, 1 ms) along z with slice thickness 1 mm
    // inside VoxelSpan = 1 1 3 (3 mm span so slice profile edges are fully captured!),
    // followed by slice-refocusing lobe (-0.5 * area), readout, and 8-cycle slice crusher!
    let rf_dur = 1.0e-3;
    let n_rf = 100usize;
    let dt = rf_dur / n_rf as f64;
    let bw_hz = 4.0 / rf_dur; // 4 kHz
    let sl_thick = 1.0e-3; // 1 mm
    let g_sl = bw_hz / (GAMMA_HZ_PER_T * sl_thick); // T/m
    let flip_rad = 30.0_f64.to_radians();

    let mut raw_env = Vec::with_capacity(n_rf);
    for i in 0..n_rf {
        let u = (i as f64 + 0.5) / n_rf as f64 - 0.5; // [-0.5, 0.5]
        let x = 4.0 * PI * u;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
        let hann = 0.54 + 0.46 * (2.0 * PI * u).cos();
        raw_env.push(sinc * hann);
    }
    let area: f64 = raw_env.iter().sum::<f64>() * dt;
    let scale = flip_rad / (2.0 * PI * GAMMA_HZ_PER_T * area);
    let rf = vlab::pulse::Rf { dt, b1: raw_env.into_iter().map(|v| (v * scale, 0.0)).collect() };

    let mut seq = Builder::new().finish();
    seq.definitions.insert("VoxelSpan".into(), "1 1 3".into());
    seq.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf,
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.gradients.push(vec![(0.0, g_sl), (rf_dur, g_sl)]); // 0: slice select
    let refoc_dur = 0.5e-3;
    seq.gradients.push(vec![(0.0, -g_sl), (refoc_dur, -g_sl)]); // 1: refocusing (-0.5 * area)
    let sp_dur = 2.0e-3;
    let sp_amp = 8.0 / (common::VOXEL * GAMMA_HZ_PER_T * sp_dur);
    seq.gradients.push(vec![(0.0, sp_amp), (sp_dur, sp_amp)]); // 2: 8-cycle/voxel spoiler
    seq.adc.push(Adc { samples: 1, dwell: 1e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![
        Block { duration: rf_dur, rf: Some(0), gradients: [None, None, Some(0)], adc: None },
        Block { duration: refoc_dur, rf: None, gradients: [None, None, Some(1)], adc: None },
        Block { duration: 3.5e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) },
        Block { duration: sp_dur, rf: None, gradients: [None, None, Some(2)], adc: None },
        Block { duration: 12.9e-3, rf: None, gradients: [None; 3], adc: None },
    ];

    let mut wm = Tissue::water(0.71, 1.15, 0.045, 0.025);
    wm.pools.bound_fraction = 0.14;
    wm.pools.k_bound_to_water = 23.0;
    wm.pools.r1_bound = 2.0;
    wm.pools.t2_bound = 12e-6;

    let pdg_res = pdg::simulate(
        &seq,
        &wm.pools,
        r2_prime(&wm),
        &PdgSettings {
            b0_hz: 20.0,
            cycles: Some(15),
            slice_samples: Some(64),
            ..PdgSettings::default()
        },
    )
    .expect("slice-selective PDG");
    assert!(pdg_res.within_tolerance);

    let prog = Program::new(&seq).expect("program");
    let iso_res = signal::simulate(
        &prog,
        &wm.pools,
        &Settings {
            b0: 20.0,
            cycles: Some(15),
            spins: 4096,
            spread: Spread::Lorentz(r2_prime(&wm)),
            ..Settings::default()
        },
    )
    .expect("slice-selective iso");

    let diff = (pdg_res.transverse[0][0] - iso_res.transverse[0].0)
        .hypot(pdg_res.transverse[0][1] - iso_res.transverse[0].1);
    assert!(
        diff < 6e-3,
        "Slice-selective PDG vs isochromats mismatch {diff:.5}: pdg={:?}, iso={:?}",
        pdg_res.transverse[0],
        iso_res.transverse[0]
    );
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_extended_encode_matches_cpu_with_nonlinear_and_dynamic_b0() {
    let nl = NonlinearFields {
        name: "metal_nl".into(),
        source: "unit_test".into(),
        gradient_axes: [
            vec![PolyTerm { coeff: -1.8, px: 3, py: 0, pz: 0 }],
            vec![PolyTerm { coeff: 1.2, px: 0, py: 1, pz: 2 }],
            vec![PolyTerm { coeff: -0.9, px: 2, py: 0, pz: 1 }],
        ],
        static_b0_hz: vec![PolyTerm { coeff: 3000.0, px: 1, py: 1, pz: 0 }],
        dynamic_b0: vec![DynamicB0Channel {
            name: "z2".into(),
            terms: vec![PolyTerm { coeff: 1500.0, px: 0, py: 0, pz: 2 }],
            waveform: vec![(0.0, 0.0), (0.01, 1.5)],
        }],
    };
    let n = 64usize;
    let m = 32usize;
    let xyz: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            [
                -0.06 + 0.002 * i as f64,
                -0.03 + 0.001 * (i % 16) as f64,
                0.04 - 0.0015 * (i % 12) as f64,
            ]
        })
        .collect();
    let recv: Vec<Vec<[f64; 2]>> = (0..n)
        .map(|i| {
            (0..4)
                .map(|c| {
                    let a = 0.3 * (i + c) as f64;
                    [a.cos(), a.sin()]
                })
                .collect()
        })
        .collect();
    let k: Vec<[f64; 3]> =
        (0..m).map(|j| [5.0 * j as f64, -3.0 * j as f64, 2.0 * j as f64]).collect();
    let times: Vec<f64> = (0..m).map(|j| 0.0003 * j as f64).collect();
    let json_in = serde_json::json!({
        "xyz_m": xyz,
        "receive": recv,
        "b0_hz": vec![15.0; n],
        "r2star_per_s": vec![20.0; n],
        "image": vec![[1.0, 0.25]; n],
        "k_per_m": k,
        "times_s": times,
    });
    let mut acq: trajectory::Acquisition = serde_json::from_value(json_in).expect("acq");
    acq.set_nonlinear(Some(nl)).expect("nl");
    let cpu = acq.sample(&BTreeMap::new(), false).expect("cpu");
    let gpu = acq.sample(&BTreeMap::new(), true).expect("metal gpu");
    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (rc, rg) in cpu.samples.iter().zip(&gpu.samples) {
        for (a, b) in rc.iter().zip(rg) {
            max_err = max_err.max((a[0] - b[0]).hypot(a[1] - b[1]));
            max_ref = max_ref.max(a[0].hypot(a[1]));
        }
    }
    assert!(
        max_err / max_ref < 1e-4,
        "Metal extended encode mismatch vs CPU f64: rel = {:.3e}",
        max_err / max_ref
    );
}

/// Phase in cycles that a spin at `r` collects from the gradients and field offsets of a sequence.
fn collected_cycles(seq: &Sequence, r: [f64; 3]) -> f64 {
    let area = |w: &[(f64, f64)]| {
        w.windows(2).map(|p| 0.5 * (p[0].1 + p[1].1) * (p[1].0 - p[0].0)).sum::<f64>()
    };
    let mut sum = 0.0;
    for (i, b) in seq.blocks.iter().enumerate() {
        for (g, x) in b.gradients.iter().zip(r) {
            sum += GAMMA_HZ_PER_T * x * g.map_or(0.0, |g| area(&seq.gradients[g]));
        }
        sum += seq.b0_offset(i).map_or(0.0, |w| area(w));
    }
    sum
}

/// The same for constant gradients per block, from the path of the spin in small steps.
fn path_cycles(seq: &Sequence, m: &MotionModel, r: [f64; 3], cycles: usize) -> f64 {
    let (mut sum, mut start) = (0.0, 0.0);
    for _ in 0..cycles {
        for b in &seq.blocks {
            let g = b.gradients.map(|g| g.map_or(0.0, |g| seq.gradients[g][0].1));
            let n = 200_000;
            let dt = b.duration / n as f64;
            for i in 0..n {
                let x = m.position(r, start + (i as f64 + 0.5) * dt);
                sum += GAMMA_HZ_PER_T * dt * (0..3).map(|a| g[a] * x[a]).sum::<f64>();
            }
            start += b.duration;
        }
    }
    sum
}

#[test]
fn rewritten_gradients_follow_fast_stepping_and_deforming_spins() {
    let seq = Builder::new()
        .grad_const(4e-3, [0.02, 0.0, 0.0])
        .grad_const(3.1e-3, [-0.02, 0.01, 0.0])
        .finish();
    let strain = [[0.02, 0.0, 0.01], [0.0, -0.01, 0.0], [0.03, 0.0, 0.0]];
    let deform = |freq_hz, times_s, amplitudes| MotionModel::Deformable {
        pivot_m: [0.01, 0.0, 0.0],
        strain,
        freq_hz,
        phase_rad: 0.3,
        times_s,
        amplitudes,
        periodic: false,
    };
    let fast =
        |freq_hz| MotionModel::Harmonic { amplitude_m: [1e-3, 0.0, 0.0], freq_hz, phase_rad: 0.4 };
    let step = MotionModel::Table {
        times_s: vec![0.0, 0.0011, 0.0011, 0.0040, 0.0040, 0.01],
        displacements_m: [0.0, 0.0, 2e-3, 2e-3, 5e-3, 5e-3].map(|x| [x, 0.0, 0.0]).to_vec(),
        periodic: false,
    };
    let models = [
        fast(1000.0),
        fast(3200.0),
        fast(6400.0),
        step.clone(),
        deform(0.0, vec![0.0, 0.01], vec![0.0, 1.0]),
        deform(700.0, vec![], vec![]),
        MotionModel::Sum {
            models: vec![deform(0.0, vec![0.0, 0.01], vec![0.0, 1.0]), fast(900.0)],
        },
    ];
    for m in &models {
        for (r0, r) in
            [([0.0; 3], [0.0; 3]), ([0.0; 3], [0.05, -0.03, 0.02]), ([0.04; 3], [0.0; 3])]
        {
            let out = m.apply_to_sequence(&seq, r0, 2).expect("apply");
            // The rewritten gradients act on the place itself, not on its distance from `r0`.
            let at = [0, 1, 2].map(|a| r0[a] + r[a]);
            let expected = path_cycles(&seq, m, at, 2);
            let got = collected_cycles(&out, at);
            assert!((got - expected).abs() < 2e-3, "{got} vs {expected} at {r0:?} {r:?} {m:?}");
        }
        let block = &seq.blocks[0];
        let got = m.gradient_phase_cycles(&seq, block, 0.0, (0.0, 4e-3), [0.05, 0.0, 0.0], None);
        let one = Sequence { blocks: vec![block.clone()], ..seq.clone() };
        let expected = path_cycles(&one, m, [0.05, 0.0, 0.0], 1);
        assert!((got - expected).abs() < 1e-5, "{got} vs {expected} for {m:?}");
    }
    // The motion itself is there, not only its mean.
    let out = fast(3200.0).apply_to_sequence(&seq, [0.0; 3], 1).unwrap();
    let wave = out.b0_offset(0).unwrap().iter().map(|p| p.1);
    let (low, high) = wave.fold((f64::MAX, f64::MIN), |(l, h), f| (l.min(f), h.max(f)));
    let swing = 2.0 * GAMMA_HZ_PER_T * 0.02 * 1e-3;
    assert!(((high - low) / swing - 1.0).abs() < 2e-3, "{} vs {swing}", high - low);

    // A step stays a step when the sequence already has a field offset.
    let mut offset = seq.clone();
    offset.b0_offsets = vec![Some(vec![(0.0, 5.0), (4e-3, 9.0)]), None];
    let extra = 0.5 * (5.0 + 9.0) * 4e-3;
    let got = collected_cycles(&step.apply_to_sequence(&offset, [0.0; 3], 1).unwrap(), [0.0; 3]);
    let expected = path_cycles(&seq, &step, [0.0; 3], 1) + extra;
    assert!((got - expected).abs() < 1e-6, "{got} vs {expected}");

    // Too fast, or too many points: an error, not a coarser answer.
    assert!(fast(1e6).apply_to_sequence(&seq, [0.0; 3], 1).is_err());
    let long = Builder::new().grad_const(10.0, [0.02, 0.0, 0.0]).finish();
    assert!(fast(15e3).apply_to_sequence(&long, [0.0; 3], 1).is_err());
}

#[test]
fn motion_unrolls_everything_that_belongs_to_a_block() {
    use vlab::seq::{BlockLabels, SoftDelay, TriggerEvent};
    let mut seq = make_gre_seq(20.0, 5e-3, 25e-3, 4.0);
    let n = seq.blocks.len();
    seq.nominal_gradients =
        Some((seq.gradients.clone(), seq.blocks.iter().map(|b| b.gradients).collect()));
    seq.block_labels =
        (0..n).map(|i| BlockLabels { lin: i as i32, ..Default::default() }).collect();
    let trigger = TriggerEvent { trigger_type: 1, channel: 1, delay_s: 0.0, duration_s: 1e-3 };
    seq.triggers = (0..n).map(|i| (i == 0).then_some(trigger)).collect();
    let delay = SoftDelay { num: 0, offset_s: 0.0, factor: 1.0, hint: "TE".into() };
    seq.soft_delays = (0..n).map(|i| (i == 1).then(|| delay.clone())).collect();

    let slow = MotionModel::Linear { velocity_m_s: [1e-12, 0.0, 0.0], accel_m_s2: [0.0; 3] };
    let still = MotionModel::Linear { velocity_m_s: [0.0; 3], accel_m_s2: [0.0; 3] };
    let tissue = Tissue::water(1.0, 1.5, 0.05, 0.05);
    let run = |seq: &Sequence, cycles| {
        let program = Program::new(seq).expect("program");
        let set = Settings { cycles: Some(cycles), spins: 256, ..Settings::default() };
        signal::simulate(&program, &tissue.pools, &set).expect("signal").transverse
    };
    let reference = run(&seq, 3);
    for m in [slow, still, MotionModel::Static] {
        let out = m.apply_to_sequence(&seq, [0.0; 3], 3).unwrap();
        assert_eq!(out.blocks.len(), 3 * n);
        assert_eq!(out.nominal_gradients.as_ref().unwrap().1.len(), 3 * n);
        assert_eq!(out.block_labels.len(), 3 * n);
        assert_eq!(out.block_labels[2 * n + 1], seq.block_labels[1]);
        assert_eq!(out.triggers.len(), 3 * n);
        assert_eq!(out.soft_delays[n + 1], seq.soft_delays[1]);
        let all = run(&out, 1);
        assert_eq!(all.len(), 3 * reference.len());
        for (a, b) in all[2 * reference.len()..].iter().zip(&reference) {
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-9, "{a:?} vs {b:?}");
        }
    }
}

#[test]
fn field_drift_from_a_table_is_integrated_exactly() {
    use vlab::hardware::motion::DynamicB0Drift;
    let drift = |times_s: Vec<f64>, amplitudes: Vec<f64>, periodic| DynamicB0Drift {
        base_hz: 10.0,
        grad_hz_per_m: [0.0; 3],
        freq_hz: 0.0,
        phase_rad: 0.0,
        times_s,
        amplitudes,
        periodic,
        ..Default::default()
    };
    let at = |d: &DynamicB0Drift, a, b| d.integral_cycles([0.0; 3], a, b);
    // A triangle of base 0.2 s and height 1 inside the interval.
    let pulse = drift(vec![0.0, 0.1, 0.2, 0.3, 1.0], vec![0.0, 0.0, 1.0, 0.0, 0.0], false);
    assert!((at(&pulse, 0.0, 1.0) - 1.0).abs() < 1e-12);
    assert!((at(&pulse, 0.0, 0.2) - 0.5).abs() < 1e-12);
    assert!((at(&pulse, 1.0, 0.0) + 1.0).abs() < 1e-12);
    // Constant before and after the table, with a step inside.
    let step = drift(vec![1.0, 2.0, 2.0, 3.0], vec![1.0, 1.0, 3.0, 5.0], false);
    assert!((at(&step, 0.0, 5.0) - 10.0 * (1.0 + 1.0 + 4.0 + 10.0)).abs() < 1e-12);
    assert!((at(&step, -2.0, -1.0) - 10.0).abs() < 1e-12);
    assert!((at(&step, 6.0, 7.0) - 50.0).abs() < 1e-12);
    // Many periods, starting halfway and before the table.
    let wave = drift(vec![0.0, 0.5, 1.0], vec![0.0, 2.0, 0.0], true);
    assert!((at(&wave, 0.0, 1.0) - 10.0).abs() < 1e-12);
    assert!((at(&wave, 0.5, 1000.5) - 1e4).abs() < 1e-8);
    assert!((at(&wave, -0.25, 0.25) - 10.0 * 0.25).abs() < 1e-12);
    assert!(serde_json::from_str::<DynamicB0Drift>(r#"{"base_hz": 1, "freq": 2}"#).is_err());
}

/// Sinc pulse of 1 ms with a slab of 1 mm in a span of 3 mm along `axis`.
fn slab_sequence(axis: usize, spin_echo: bool, selective: bool) -> vlab::seq::Sequence {
    let shape: Vec<f64> = (0..100)
        .map(|i| {
            let u = (i as f64 + 0.5) / 100.0 - 0.5;
            let x = 4.0 * PI * u;
            x.sin() / x * (0.54 + 0.46 * (2.0 * PI * u).cos())
        })
        .collect();
    let area = shape.iter().sum::<f64>() * 1e-5;
    let pulse = |deg: f64, use_| {
        let scale = deg.to_radians() / (2.0 * PI * GAMMA_HZ_PER_T * area);
        vlab::seq::RfEvent {
            delay: 0.0,
            rf: vlab::pulse::Rf { dt: 1e-5, b1: shape.iter().map(|v| (v * scale, 0.0)).collect() },
            center: None,
            freq: 0.0,
            use_,
        }
    };
    let mut seq = Builder::new().finish();
    let mut span = ["1"; 3];
    if selective {
        span[axis] = "3";
    }
    seq.definitions.insert("VoxelSpan".into(), span.join(" "));
    seq.rf.push(pulse(if spin_echo { 90.0 } else { 30.0 }, RfUse::Excitation));
    seq.rf.push(pulse(180.0, RfUse::Refocusing));
    let slab = 4e3 / (GAMMA_HZ_PER_T * 1e-3);
    let spoil = 8.0 / (common::VOXEL * GAMMA_HZ_PER_T * 2e-3);
    seq.gradients = vec![
        vec![(0.0, slab), (1e-3, slab)],
        vec![(0.0, -slab), (5e-4, -slab)],
        vec![(0.0, spoil), (2e-3, spoil)],
    ];
    seq.adc.push(Adc { samples: 1, dwell: 1e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
    let block = |duration, rf, gradient: Option<usize>, adc| {
        let mut gradients = [None; 3];
        gradients[axis] = gradient.filter(|&g| selective || g == 2);
        Block { duration, rf, gradients, adc }
    };
    seq.blocks = vec![block(1e-3, Some(0), Some(0), None), block(5e-4, None, Some(1), None)];
    if spin_echo {
        seq.blocks.extend([
            block(2e-3, None, Some(2), None),
            block(1e-3, Some(1), Some(0), None),
            block(2e-3, None, Some(2), None),
            block(9.5e-4, None, None, None),
            block(1e-4, None, None, Some(0)),
            block(0.5, None, None, None),
        ]);
    } else {
        seq.blocks.extend([
            block(3.5e-3, None, None, None),
            block(1e-4, None, None, Some(0)),
            block(2e-3, None, Some(2), None),
            block(12.9e-3, None, None, None),
        ]);
    }
    seq
}

#[test]
fn pdg_follows_the_line_during_long_pulses() {
    // Without relaxation each frequency only turns about its own axis; the line is summed here.
    use std::f64::consts::{PI, TAU};
    let (d, wait) = (8e-3, 6e-3);
    let seq = Builder::new()
        .rf_event(vlab::pulse::block(d, 90.0), 0.0, RfUse::Excitation)
        .read()
        .wait(wait)
        .rf_event(vlab::pulse::block(d, 180.0), 0.0, RfUse::Refocusing)
        .wait(wait)
        .read()
        .finish();
    for r2_prime in [10.0, 30.0, 80.0] {
        // Turn about (w1, 0, w) for a time t; the sense only mirrors the signal.
        let turn = |m: [f64; 3], w1: f64, w: f64, t: f64| {
            let size = w1.hypot(w);
            if size == 0.0 {
                return m;
            }
            let (n, (s, c)) = ([w1 / size, 0.0, w / size], (size * t).sin_cos());
            let along = (n[0] * m[0] + n[2] * m[2]) * (1.0 - c);
            let cross = [-n[2] * m[1], n[2] * m[0] - n[0] * m[2], n[0] * m[1]];
            [0, 1, 2].map(|a| c * m[a] + s * cross[a] + along * n[a])
        };
        let mut want = [[0.0_f64; 2]; 2];
        let step = 1e-3;
        for i in -12_000..=12_000 {
            let x = step * f64::from(i);
            let (w, share) = (r2_prime * x.sinh(), step / PI / x.cosh());
            let first = turn([0.0, 0.0, 1.0], 0.25 * TAU / d, w, d);
            let second = turn(turn(first, 0.0, w, wait), 0.5 * TAU / d, w, d);
            for (sum, m) in want.iter_mut().zip([first, turn(second, 0.0, w, wait)]) {
                sum[0] += share * m[0];
                sum[1] += share * m[1];
            }
        }
        let pools = Tissue::water(1.0, 1e5, 1e5, 1e5).pools;
        let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
        let got = pdg::simulate(&seq, &pools, r2_prime, &set).unwrap().transverse;
        for (got, want) in got.iter().zip(want) {
            let (got, want) = (got[0].hypot(got[1]), want[0].hypot(want[1]));
            assert!((got - want).abs() < 1e-3, "{r2_prime}: {got} against {want}");
        }
    }
}

#[test]
fn pdg_cuts_a_long_inversion_but_no_train() {
    use std::f64::consts::PI;
    let (d, r2_prime) = (4e-3, 40.0);
    let pools = Tissue::water(1.0, 1e5, 1e5, 1e5).pools;
    let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
    // Mz of a frequency w after a block pulse of 180 degrees, over the line.
    let w1 = PI / d;
    let step = 1e-3;
    let want: f64 = (-12_000..=12_000)
        .map(|i| {
            let x = step * f64::from(i);
            let w = r2_prime * x.sinh();
            let size = w1.hypot(w);
            step / PI / x.cosh() * (w * w + w1 * w1 * (size * d).cos()) / (size * size)
        })
        .sum();
    let inversion = Builder::new()
        .rf_event(vlab::pulse::block(d, 180.0), 0.0, RfUse::Excitation)
        .read()
        .finish();
    let one = pdg::simulate(&inversion, &pools, r2_prime, &set).unwrap();
    assert!(want > -0.92 && (one.longitudinal[0] - want).abs() < 2e-3, "{one:?} against {want}");
    assert!(one.line_error < 1e-3);

    let mut train = Builder::new().rf_event(vlab::pulse::block(d, 90.0), 0.0, RfUse::Excitation);
    for _ in 0..12 {
        train = train
            .wait(4e-3)
            .rf_event(vlab::pulse::block(d, 150.0), 0.0, RfUse::Refocusing)
            .wait(4e-3)
            .read();
    }
    let train = pdg::simulate(&train.finish(), &pools, r2_prime, &set).unwrap();
    assert!(train.peak_states < 100, "{}", train.peak_states);
    assert!(train.line_error > 1e-2);
}

#[test]
fn pdg_pathways_diffuse_during_the_pulses() {
    // Every pathway that refocuses has wavenumber K all through the long pulses, transverse or
    // longitudinal, so they add K^2 times their length to the b-value of the two lobes.
    let (d, lobe, cycles, diffusion) = (5e-3, 1e-3, 20.0, 2e-9);
    let tissue = Tissue::water(1.0, 1.2, 0.05, 0.05);
    for flips in [&[180.0][..], &[90.0, 90.0]] {
        let mut b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).spoil(lobe, cycles);
        for &flip in flips {
            b = b.rf_event(vlab::pulse::block(d, flip), 0.0, RfUse::Refocusing);
        }
        let seq = b.spoil(lobe, cycles).read().finish();
        let run = |diffusion_m2_s| {
            let set = PdgSettings { diffusion_m2_s, cycles: Some(1), ..PdgSettings::default() };
            let s = pdg::simulate(&seq, &tissue.pools, 0.0, &set).unwrap().transverse[0];
            s[0].hypot(s[1])
        };
        let k = std::f64::consts::TAU * cycles / common::VOXEL;
        let b_value = k * k * (flips.len() as f64 * d + 2.0 * lobe / 3.0);
        let (got, want) = (run(diffusion) / run(0.0), (-b_value * diffusion).exp());
        assert!((got / want - 1.0).abs() < 1e-6, "{flips:?}: {got} against {want}");
    }
}

#[test]
fn pdg_counts_dephasing_during_the_pulse_like_isochromats() {
    // (axis, spin echo, selective, cycles, T2*, sub-slabs, tolerance)
    for (axis, echo, selective, cycles, star, slabs, tol) in [
        (2, false, true, 1, 0.08, 32, 1e-5),
        (0, true, true, 1, 0.08, 64, 2e-3),
        (1, false, true, 15, 0.08, 128, 5e-4),
        (2, false, false, 1, 0.01, 1, 5e-4),
        (2, false, false, 15, 0.01, 1, 5e-4),
    ] {
        let seq = slab_sequence(axis, echo, selective);
        let tissue = Tissue::water(1.0, 1.0, 0.08, star);
        let r2_prime = r2_prime(&tissue);
        let spread =
            if r2_prime > 1e-9 { Spread::Lorentz(r2_prime) } else { Settings::default().spread };
        let iso = signal::simulate(
            &Program::new(&seq).unwrap(),
            &tissue.pools,
            &Settings { cycles: Some(cycles), spins: 8192, spread, ..Settings::default() },
        )
        .unwrap();
        let set = PdgSettings {
            slice_samples: Some(slabs),
            cycles: Some(cycles),
            ..PdgSettings::default()
        };
        let got = pdg::simulate(&seq, &tissue.pools, r2_prime, &set).unwrap();
        let (a, b) = (got.transverse[0], iso.transverse[0]);
        let error = (a[0] - b.0).hypot(a[1] - b.1);
        assert!(
            error < tol,
            "axis {axis} echo {echo} selective {selective} cycles {cycles}: {error:.2e}"
        );
    }
}

#[test]
fn pdg_steady_state_is_within_its_tolerance() {
    for (tr, flip) in [(0.02, 5.0), (0.05, 8.0), (0.03, 10.0), (0.1, 5.0)] {
        let tissue = Tissue::water(1.0, 2.0, 0.05, 0.05);
        let spoil = 8.0 / (common::VOXEL * GAMMA_HZ_PER_T * 2e-3);
        let seq = Builder::new()
            .pulse(flip, 0.0, RfUse::Excitation)
            .wait(1e-3)
            .read()
            .grad_const(2e-3, [spoil, 0.0, 0.0])
            .wait(tr - 3e-3)
            .finish();
        let run = |set| pdg::simulate(&seq, &tissue.pools, 0.0, &set).unwrap();
        let set = PdgSettings::default();
        let got = run(set);
        // Forty T1 from rest.
        let cycles = (40.0 * 2.0 / tr) as usize;
        let limit = run(PdgSettings { cycles: Some(cycles), ..set });
        let (a, b) = (got.transverse[0], limit.transverse[0]);
        let error = (a[0] - b[0]).hypot(a[1] - b[1]);
        assert!(got.converged, "TR {tr}: {} cycles", got.cycles_run);
        assert!(error < 1.1 * set.steady_tol, "TR {tr}: {error:.2e}");
        // Too few cycles is not a steady state.
        assert!(!run(PdgSettings { max_cycles: 20, ..set }).converged);
    }
}

#[test]
fn pdg_bounds_its_slabs_and_reads_at_the_rounded_end_of_a_pulse() {
    let water = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let seq = slab_sequence(2, false, true);
    let set = PdgSettings { slice_samples: Some(usize::MAX), ..PdgSettings::default() };
    assert!(pdg::simulate(&seq, &water.pools, 0.0, &set).is_err());

    // 1e-4 + 2e-4 rounds to just above the 3e-4 of the block.
    let mut seq = Builder::new().finish();
    seq.rf.push(vlab::seq::RfEvent {
        delay: 1e-4,
        rf: vlab::pulse::Rf { dt: 2e-4, b1: vec![(1e-6, 0.0)] },
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.adc.push(Adc { samples: 1, dwell: 2e-12, delay: 3e-4 - 1e-12, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![
        Block { duration: 3e-4, rf: Some(0), gradients: [None; 3], adc: Some(0) },
        Block { duration: 1e-2, rf: None, gradients: [None; 3], adc: None },
    ];
    let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
    let got = pdg::simulate(&seq, &water.pools, 0.0, &set).unwrap();
    assert!(got.transverse[0][0].hypot(got.transverse[0][1]) > 0.0);
}

#[test]
fn pdg_reports_the_error_of_its_slabs() {
    let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
    for (echo, cycles, coarse) in [(true, 1, 32), (false, 60, 32), (false, 15, 16)] {
        let seq = slab_sequence(2, echo, true);
        let iso = signal::simulate(
            &Program::new(&seq).unwrap(),
            &tissue.pools,
            &Settings { cycles: Some(cycles), spins: 8192, ..Settings::default() },
        )
        .unwrap()
        .transverse[0];
        let run = |slice_samples| {
            let set = PdgSettings { cycles: Some(cycles), slice_samples, ..PdgSettings::default() };
            pdg::simulate(&seq, &tissue.pools, 0.0, &set).unwrap()
        };
        let error =
            |r: &pdg::PdgResult| (r.transverse[0][0] - iso.0).hypot(r.transverse[0][1] - iso.1);
        let size = iso.0.hypot(iso.1);

        let refined = run(None);
        assert!(refined.within_tolerance, "echo {echo}: {:.2e}", refined.slice_error);
        assert!(refined.slice_error <= 5e-3 * 1.01 * size);
        assert!(
            error(&refined) <= refined.slice_error,
            "echo {echo}: {:.2e} against {:.2e}",
            error(&refined),
            refined.slice_error
        );

        let fixed = run(Some(coarse));
        assert_eq!(fixed.slice_samples, coarse);
        assert!(error(&fixed) > 5e-3 * size);
        assert!(!fixed.slices_resolved && !fixed.within_tolerance);
        // Against twice the sub-slabs the estimate counts 4/3 of the difference: exact for an
        // error that falls with the square, a third too large if the finer grid is exact.
        let ratio = fixed.slice_error / error(&fixed);
        assert!((0.95..1.4).contains(&ratio), "echo {echo}: {ratio}");
    }

    let seq = slab_sequence(2, false, false);
    let whole = pdg::simulate(&seq, &tissue.pools, 0.0, &PdgSettings::default()).unwrap();
    assert!(whole.within_tolerance && whole.slice_samples == 1 && whole.slice_error == 0.0);
}

#[test]
fn pdg_covers_the_same_region_as_signal() {
    let water = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let set = PdgSettings { cycles: Some(1), ..PdgSettings::default() };
    let mut seq = slab_sequence(2, false, true);

    // A region of one voxel cuts off the slice: the same refusal from both.
    seq.definitions.insert("VoxelSpan".into(), "1 1 1".into());
    let signal = Program::new(&seq).err().expect("signal refuses").to_string();
    let pdg = pdg::simulate(&seq, &water.pools, 0.0, &set).expect_err("pdg refuses").to_string();
    assert!(signal.contains("VoxelSpan must be larger"), "{signal}");
    assert_eq!(signal, pdg);

    // Without the definition both widen it to the slice; for a single voxel both stay inside it.
    seq.definitions.remove("VoxelSpan");
    for object in [vlab::seq::given::Object::File, vlab::seq::given::Object::Voxel] {
        seq.object = object;
        if object == vlab::seq::given::Object::Voxel {
            seq.definitions.insert("VoxelSpan".into(), "1 1 3".into());
        }
        let program = Program::new(&seq).unwrap();
        let settings = Settings { cycles: Some(1), spins: 8192, ..Settings::default() };
        let iso = signal::simulate(&program, &water.pools, &settings).unwrap().transverse[0];
        let got = pdg::simulate(&seq, &water.pools, 0.0, &set).unwrap();
        let error = (got.transverse[0][0] - iso.0).hypot(got.transverse[0][1] - iso.1);
        assert!(error < 1e-3, "{:?}: {error:.2e}", program.voxel_span());
    }
}

#[test]
fn pdg_trapezoid_diffusion_and_prepared_match_stejskal_tanner() {
    use vlab::{
        GAMMA,
        pdg::{PdgSettings, Prepared, simulate as pdg_simulate},
        pulse::block,
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
        tissue::Tissue,
    };

    // Bipolar trapezoid diffusion gradient (exact zero net moment) between 90° excitation and ADC.
    let g_amp = 0.04; // T/m
    let tr = 2e-3; // ramp s
    let tf = 4e-3; // flat s
    let lobe = tr + tf + tr; // 8 ms per lobe
    let g_wave = vec![
        (0.0, 0.0),
        (tr, g_amp),
        (tr + tf, g_amp),
        (lobe, 0.0),
        (lobe + tr, -g_amp),
        (lobe + tr + tf, -g_amp),
        (2.0 * lobe, 0.0),
    ];
    let mut seq = Sequence {
        version: (1, 5, 0),
        definitions: std::collections::BTreeMap::from([(
            "VoxelSize".into(),
            "0.001 0.001 0.001".into(),
        )]),
        blocks: Vec::new(),
        rf: vec![RfEvent {
            delay: 0.0,
            rf: block(100e-6, 90.0),
            center: Some(50e-6),
            freq: 0.0,
            use_: RfUse::Excitation,
        }],
        rf_numbers: vec![1],
        gradients: vec![g_wave],
        adc: vec![Adc { samples: 1, dwell: 10e-6, delay: 0.0, freq: 0.0, phase: 0.0 }],
        ..Sequence::default()
    };
    seq.blocks.push(Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: 2.0 * lobe,
        rf: None,
        gradients: [Some(0), None, None],
        adc: None,
    });
    seq.blocks.push(Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) });

    let t = Tissue::water(1.0, 2.0, 1.0, 1.0);
    let d = 2.0e-9; // m^2/s
    let prep = Prepared::new(&seq).expect("prepared pdg");
    let s0 = prep
        .simulate(&t.pools, 0.0, &PdgSettings { cycles: Some(1), ..Default::default() })
        .unwrap();
    let sd = prep
        .simulate(
            &t.pools,
            0.0,
            &PdgSettings { cycles: Some(1), diffusion_m2_s: d, ..Default::default() },
        )
        .unwrap();
    let sd_direct = pdg_simulate(
        &seq,
        &t.pools,
        0.0,
        &PdgSettings { cycles: Some(1), diffusion_m2_s: d, ..Default::default() },
    )
    .unwrap();
    assert!((sd.transverse[0][0] - sd_direct.transverse[0][0]).abs() < 1e-15);
    assert!((sd.transverse[0][1] - sd_direct.transverse[0][1]).abs() < 1e-15);

    // Exact analytical b-value for contiguous opposite-sign trapezoids (delta = tr + tf, Delta = lobe):
    // b = (gamma G)^2 * [ delta^2 * (Delta - delta/3) + tr^3/30 - delta * tr^2 / 6 ]
    let delta = tr + tf;
    let big_delta = lobe;
    let b_exact = (GAMMA * g_amp).powi(2)
        * (delta * delta * (big_delta - delta / 3.0) + tr.powi(3) / 30.0 - delta * tr * tr / 6.0);
    let want_ratio = (-b_exact * d).exp();
    let got_ratio = sd.transverse[0][0].hypot(sd.transverse[0][1])
        / s0.transverse[0][0].hypot(s0.transverse[0][1]);
    assert!(
        (got_ratio - want_ratio).abs() < 1e-4,
        "PDG trapezoid diffusion attenuation {got_ratio:.6} vs exact Stejskal-Tanner {want_ratio:.6}"
    );
}

#[test]
fn pdg_vjp_at_zero_flip_and_quarter_turn() {
    let seq = Builder::new().pulse(60., 0., RfUse::Excitation).wait(0.01).read().finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let set = PdgSettings { cycles: Some(1), b0_hz: 25., ..Default::default() };
    let run = |s| prep.rf_vjp(&pools, 0., &set, &[[s, 0.]], &[[0.4, -0.7]]).unwrap();
    for s in [0., 1.] {
        let r = run(s);
        let theta = PI / 3.;
        let e = (-0.01_f64 / 0.08).exp();
        let a = e * (s * theta).sin();
        assert!(r.signal.transverse[0][0].abs() < 2e-7);
        assert!((r.signal.transverse[0][1] - a).abs() < 2e-7);
        assert!((r.gradient[0][0] + 0.7 * e * theta * (s * theta).cos()).abs() < 2e-7);
        assert!((r.gradient[0][1] + 0.4 * a).abs() < 2e-7);
    }
    assert!(prep.rf_vjp(&pools, 0., &set, &[], &[]).is_err());
    assert!(prep.rf_vjp(&pools, 0., &set, &[], &[[f64::NAN, 0.]]).is_err());
    assert!(prep.rf_vjp(&pools, 0., &set, &[[1., f64::INFINITY]], &[[1., 0.]]).is_err());
    for cycles in [None, Some(0)] {
        assert!(
            prep.rf_vjp(
                &pools,
                0.,
                &PdgSettings { cycles, max_cycles: 1, ..set },
                &[],
                &[[1., 0.]]
            )
            .is_err()
        );
    }
}

#[test]
fn pdg_vjp_matches_unpruned_forward_and_finite_differences() {
    let seq = Builder::new()
        .rf_event(block(0.00032, 43.), 0., RfUse::Excitation)
        .wait(0.002)
        .read()
        .spoil(0.001, 1.35)
        .rf_event(block(0.00018, 133.), 0., RfUse::Refocusing)
        .spoil(0.001, 1.35)
        .wait(0.002)
        .read()
        .spoil(0.002, -0.3)
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let mut pools = Tissue::water(1., 1.4, 0.06, 0.06).pools;
    let weights = [[0.4, -0.3], [-0.8, 0.6]];
    for (mt, r2, cycles) in [(false, 0., 3), (true, 8., 2)] {
        if mt {
            pools.bound_fraction = 0.12;
            pools.k_bound_to_water = 23.;
            pools.t2_bound = 12e-6;
        }
        let set = PdgSettings {
            cycles: Some(cycles),
            b0_hz: -34.5,
            b1: 0.87,
            diffusion_m2_s: 1.2e-9,
            prune_tol: 0.,
            ..Default::default()
        };
        let normal = prep.simulate(&pools, r2, &set).unwrap();
        let eval =
            |controls: &[[f64; 2]]| prep.rf_vjp(&pools, r2, &set, controls, &weights).unwrap();
        let v = eval(&[]);
        for (x, y) in v.signal.transverse.iter().flatten().zip(normal.transverse.iter().flatten()) {
            assert!((x - y).abs() < 1e-11, "{x} vs {y}");
        }
        let controls = [[0.94, 0.17], [1.2, -0.61]];
        let r = eval(&controls);
        for i in 0..2 {
            for j in 0..2 {
                let loss = |h: f64| {
                    let mut c = controls;
                    c[i][j] += h;
                    eval(&c)
                        .signal
                        .transverse
                        .iter()
                        .flatten()
                        .zip(weights.iter().flatten())
                        .map(|(x, w)| x * w)
                        .sum::<f64>()
                };
                let h = 1e-5;
                let fd = (loss(h) - loss(-h)) / (2. * h);
                let grad = r.gradient[i][j];
                assert!((fd - grad).abs() < 1e-7, "{mt} [{i}][{j}] {fd} vs {grad}");
            }
        }
    }
}

#[test]
fn pdg_vjp_relaxation_during_block_at_signal_maximum() {
    // Frechet derivative of the full affine Bloch exponential (validation/pdg_rf.py,
    // first pulse alone at scale 1). The old 30 steps gave 5.8304866644e-5.
    let seq = Builder::new()
        .rf_event(block(200e-6, 90.), 0., RfUse::Excitation)
        .wait(2.9e-3 - 0.5e-9)
        .read()
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let tissue = Tissue::water(1., 1.2, 0.075, 0.075);
    let set = PdgSettings { cycles: Some(1), ..Default::default() };
    let got = prep.rf_vjp(&tissue.pools, 0., &set, &[], &[[1., 0.]]).unwrap().gradient[0][0];
    assert!((got - 5.83654596539875e-5).abs() < 2e-9, "{got}");
}

#[test]
fn pdg_vjp_refuses_truncation_and_invalid_free_controls() {
    let seq = make_gre_seq(30., 5e-3, 25e-3, 2.);
    let prep = pdg::Prepared::new(&seq).unwrap();
    let mut pools = Tissue::water(1., 1.2, 0.05, 0.05).pools;
    let set = PdgSettings { cycles: Some(18), max_states: 16, ..Default::default() };
    assert!(
        prep.rf_vjp(&pools, 0., &set, &[], &[[1., 0.]])
            .unwrap_err()
            .to_string()
            .contains("max_states")
    );
    pools.bound_fraction = 0.1;
    let sl = PdgSettings { cycles: Some(1), lineshape: vlab::mt::Lineshape::SuperLorentz, ..set };
    let weights = [[1., 0.]];
    assert!(prep.rf_vjp(&pools, 0., &sl, &[], &weights).is_ok());
    let mut free = vec![[0.; 4]; prep.intervals().count()];
    for bad in [f64::NAN, -1., f64::INFINITY] {
        free[0][0] = bad;
        assert!(prep.vjp(&pools, 0., &sl, &[], &free, &weights).is_err());
    }
    assert!(prep.vjp(&pools, 0., &sl, &[], &free[1..], &weights).is_err());
}

#[test]
fn pdg_vjp_interval_time_and_moments_through_coincident_paths() {
    // The pair of equal lobes refocuses at zero. The third RF pulse
    // separates the derivatives of pathways that passed through that key.
    let seq = Builder::new()
        .rf_event(block(0.0001, 67.), 0., RfUse::Excitation)
        .spoil(0.002, 1.3)
        .rf_event(block(0.0002, 133.), 0., RfUse::Refocusing)
        .spoil(0.003, 1.3)
        .pulse(53., 0.31, RfUse::Excitation)
        .grad_wave(0.004, 1, vec![(0., 0.), (0.001, 0.008), (0.004, 0.)])
        .read()
        .wait(0.015)
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let mut pools = Tissue::water(1., 1.4, 0.07, 0.07).pools;
    let weights = [[0.46, -0.73]];
    let mut free = vec![[0.; 4]; prep.intervals().count()];
    free[2] = [0.00013, 386., -20., -255.];
    for (r2, cycles) in [(0., 2), (12., 1)] {
        if r2 > 0. {
            pools.bound_fraction = 0.12;
            pools.k_bound_to_water = 21.;
            pools.t2_bound = 13e-6;
        }
        let set = PdgSettings {
            cycles: Some(cycles),
            diffusion_m2_s: 1.9e-9,
            b0_hz: 17.,
            demodulate: false,
            ..Default::default()
        };
        let eval = |f: &[[f64; 4]]| prep.vjp(&pools, r2, &set, &[], f, &weights).unwrap();
        let base = eval(&free);
        for i in [0, 1, 2, free.len() - 1] {
            for j in 0..4 {
                let loss = |delta| {
                    let mut trial = free.clone();
                    trial[i][j] += delta;
                    eval(&trial).signal.transverse[0]
                        .iter()
                        .zip(weights[0])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                };
                let h = if j == 0 { 1e-8 } else { 0.003 };
                let fd = (loss(h) - loss(-h)) / (2. * h);
                let grad = base.free_gradient[i][j];
                assert!((grad - fd).abs() < 1e-7, "{r2} {i} {j} {grad} vs {fd}");
            }
        }
    }
}

#[test]
fn pdg_vjp_slice_super_lorentz_and_receiver() {
    let mut seq = slab_sequence(2, false, true);
    seq.gradients[1][0].1 *= 0.999;
    seq.gradients[1][1].1 *= 0.999;
    let prep = pdg::Prepared::new(&seq).unwrap();
    let mut pools = Tissue::water(1., 1.4, 0.07, 0.07).pools;
    pools.bound_fraction = 0.14;
    pools.k_bound_to_water = 25.;
    pools.t2_bound = 12e-6;
    let weights = [[0.61, -0.32]];
    let set = PdgSettings {
        cycles: Some(1),
        lineshape: vlab::mt::Lineshape::SuperLorentz,
        b0_hz: 37.,
        slice_samples: Some(128),
        ..Default::default()
    };
    let forward = prep.simulate(&pools, 0., &set).unwrap();
    let run = |s, p, k| {
        let mut f = vec![[0.; 4]; prep.intervals().count()];
        f[0][3] = k;
        prep.vjp(&pools, 0., &set, &[[s, p]], &f, &weights).unwrap()
    };
    let v = run(1., 0., 0.);
    for (a, b) in v.signal.transverse[0].iter().zip(forward.transverse[0]) {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }
    let loss = |s, p, k| {
        run(s, p, k).signal.transverse[0].iter().zip(weights[0]).map(|(a, b)| a * b).sum::<f64>()
    };
    let h = 1e-5;
    let da = (loss(1. + h, 0., 0.) - loss(1. - h, 0., 0.)) / (2. * h);
    let dp = (loss(1., h, 0.) - loss(1., -h, 0.)) / (2. * h);
    let dk = (loss(1., 0., 0.01) - loss(1., 0., -0.01)) / 0.02;
    assert!((v.gradient[0][0] - da).abs() < 1e-7);
    assert!((v.gradient[0][1] - dp).abs() < 1e-7);
    assert!((v.free_gradient[0][3] - dk).abs() < 1e-7);
    assert!(
        prep.rf_vjp(&pools, 0., &PdgSettings { slice_samples: Some(1), ..set }, &[], &weights)
            .is_err()
    );
}

#[test]
fn pdg_vjp_steady_state_matches_analytic_spoiled_limit() {
    let seq = Builder::new().pulse(37., 0., RfUse::Excitation).read().wait(0.2).finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 0.7, 0.003, 0.003).pools;
    let angle = 37_f64.to_radians();
    let e = (-0.2_f64 / 0.7).exp();
    let d = 1. - e * angle.cos();
    let v = prep.vjp(&pools, 0., &PdgSettings::default(), &[], &[], &[[1., 0.]]).unwrap();
    let factor = (-1e-9_f64 / 0.003).exp();
    let ds = angle * (1. - e) * (angle.cos() - e) / d.powi(2) * factor;
    let dt = angle.sin() * e * (1. - angle.cos()) / 0.7 / d.powi(2) * factor;
    assert!((v.gradient[0][0] - ds).abs() < 1e-7, "{} vs {ds}", v.gradient[0][0]);
    assert!((v.free_gradient.last().unwrap()[0] - dt).abs() < 1e-7);
}

#[test]
fn pdg_vjp_fixed_point_agrees_with_startup_for_all_controls() {
    let seq = Builder::new()
        .rf_event(block(0.0001, 43.), 0., RfUse::Excitation)
        .spoil(0.001, 0.65)
        .rf_event(block(0.0001, 111.), 0., RfUse::Refocusing)
        .spoil(0.001, 0.65)
        .read()
        .wait(0.36)
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 0.38, 0.072, 0.072).pools;
    let set = PdgSettings { b0_hz: 17., prune_vjp: true, prune_tol: 1e-10, ..Default::default() };
    let run = |cycles| {
        prep.vjp(&pools, 0., &PdgSettings { cycles, ..set }, &[], &[], &[[0.8, 0.35]]).unwrap()
    };
    let auto = run(None);
    let fixed = run(Some(auto.signal.cycles_run + 2));
    for (a, b) in auto
        .free_gradient
        .iter()
        .flatten()
        .zip(fixed.free_gradient.iter().flatten())
        .chain(auto.gradient.iter().flatten().zip(fixed.gradient.iter().flatten()))
    {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }
    assert!(auto.signal.warnings.iter().any(|w| w.contains("retained graph")));
}

#[test]
fn pdg_vjp_optimizer_projects_and_restarts() {
    use vlab::autodiff::{
        OptimConfig,
        pdg::{Case, Control, Controls, Problem, Variable},
    };
    let seq = Builder::new().pulse(45., 0., RfUse::Excitation).wait(0.01).read().finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let case = Case {
        tissue: Tissue::water(1., 1., 0.07, 0.07),
        settings: PdgSettings { cycles: Some(1), ..Default::default() },
        coefficient: 1.,
    };
    let variables = [
        Variable { control: Control::Scale, index: 0, lower: 0.1, upper: 1.6 },
        Variable { control: Control::PhaseRad, index: 0, lower: -1., upper: 1. },
        Variable { control: Control::Seconds, index: 0, lower: -0.005, upper: 0.005 },
        Variable { control: Control::Kx, index: 0, lower: -200., upper: 200. },
    ];
    let mut free = vec![[0.; 4]; prep.intervals().count()];
    free[0][1] = 100.;
    let mut problem = Problem {
        prepared: &prep,
        cases: &[case],
        weights: &[[1., 0.]],
        variables: &variables,
        start: Controls { rf: vec![[1., 0.2]], free },
    };
    let cfg = OptimConfig { verify_gradient: true, ..Default::default() };
    let (best, r) = problem.solve(&cfg).unwrap();
    assert!(r.final_loss < r.initial_loss && r.warnings.is_empty(), "{r:?}");
    assert_eq!(best.rf[0][0], 1.6);
    assert_eq!(best.free[0][0], -0.005);
    assert!(best.rf[0][1].abs() < 1e-6 && best.free[0][1].abs() < 1e-3);
    problem.start = best;
    let (_, resumed) = problem.solve(&OptimConfig::default()).unwrap();
    assert!((resumed.initial_loss - r.final_loss).abs() < 1e-12);
    let duplicate = [variables[0], variables[0]];
    problem.variables = &duplicate;
    assert!(problem.solve(&cfg).is_err());
    let invalid = [Variable { index: 999, ..variables[0] }];
    problem.variables = &invalid;
    assert!(problem.solve(&cfg).is_err());
    let extra = [Variable { index: problem.start.free.len(), ..variables[2] }];
    problem.start.free.push([0.; 4]);
    problem.variables = &extra;
    assert!(problem.solve(&cfg).is_err());
}

#[test]
#[ignore = "requires the five generated Pulseq reference files in results/seq"]
fn pdg_vjp_reference_trains_converge() {
    for name in ["flair", "mprage", "mp2rage", "edge", "t2star"] {
        let text = std::fs::read_to_string(format!("results/seq/{name}.seq")).unwrap();
        let prep = pdg::Prepared::new(&vlab::seq::parse(&text, 7.).unwrap()).unwrap();
        let pools = Tissue::water(1., 1., 0.075, 0.03).pools;
        let set = PdgSettings { max_cycles: 32, prune_vjp: true, ..Default::default() };
        let weights = vec![[1., 0.]; prep.program().readouts.len()];
        let r = prep.rf_vjp(&pools, 20., &set, &[], &weights);
        let result = r.unwrap_or_else(|e| panic!("{name} {e}"));
        if matches!(name, "mprage" | "mp2rage" | "edge") {
            assert!(result.signal.warnings.iter().any(|w| w.contains("kept RF pulses whole")));
        }
        eprintln!("{name} {} cycles", result.signal.cycles_run);
        assert!(result.gradient.iter().flatten().all(|v| v.is_finite()));
        assert!(result.gradient.iter().flatten().any(|v| v.abs() > 1e-8));
    }
}

#[test]
fn pdg_vjp_voigt_timing_on_both_sides_of_the_echo() {
    // The old slope at 3 ms was +2.403646 instead of -7.345542 per second.
    // At a spin echo tau changes sign. A Gaussian component contributes
    // -sigma^2 * tau to the logarithmic slope on either side.
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let set = PdgSettings { cycles: Some(1), r2_prime_gauss_per_s: 130., ..Default::default() };
    let weights = [[0.52, -0.37]];
    for delay in [0.003, 0.006, 0.009] {
        let seq = Builder::new()
            .pulse(90., 0.41, RfUse::Excitation)
            .wait(0.006)
            .pulse(180., 0.7, RfUse::Refocusing)
            .wait(delay)
            .read()
            .finish();
        let prep = pdg::Prepared::new(&seq).unwrap();
        for r2 in [0., 11.] {
            let eval =
                |deltas: &[[f64; 4]]| prep.vjp(&pools, r2, &set, &[], deltas, &weights).unwrap();
            let base = eval(&[]);
            let loss = |s: [f64; 2]| s[0] * weights[0][0] + s[1] * weights[0][1];
            let tau: f64 = delay - 0.006;
            if delay == 0.003 && r2 == 0. {
                assert!((base.free_gradient[1][0] + 7.34554213487).abs() < 1e-7);
            }
            // The Lorentzian cusp has no classical derivative.
            if tau == 0. && r2 > 0. {
                continue;
            }
            for i in [0, 1] {
                let mut deltas = vec![[0.; 4]; prep.intervals().count()];
                let h = 1e-8;
                deltas[i][0] = h;
                let plus = loss(eval(&deltas).signal.transverse[0]);
                deltas[i][0] = -h;
                let minus = loss(eval(&deltas).signal.transverse[0]);
                let fd = (plus - minus) / (2. * h);
                let got = base.free_gradient[i][0];
                assert!((got - fd).abs() < 1e-7, "{delay} {i} {got} vs {fd}");
            }
        }
    }
}

#[test]
fn pdg_vjp_voigt_free_induction_matches_characteristic_function() {
    let seq = Builder::new().pulse(61., 0.4, RfUse::Excitation).wait(0.01).read().finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let settings = PdgSettings { cycles: Some(1), ..Default::default() };
    let raw = prep.simulate(&pools, 0., &settings).unwrap().transverse[0];
    let tau = 0.01 + common::INSTANT / 2. + 0.5e-9;
    for sigma in [0., 83., 190.] {
        let set = PdgSettings { r2_prime_gauss_per_s: sigma, ..settings };
        for r2 in [0., 14.] {
            let envelope = (-r2 * tau.abs() - 0.5 * (sigma * tau).powi(2)).exp();
            for (axis, w) in [[1., 0.], [0., 1.]].into_iter().enumerate() {
                let v = prep.vjp(&pools, r2, &set, &[], &[], &[w]).unwrap();
                let s = raw[axis] * envelope;
                let ds = s * (-1. / 0.08 - r2 - sigma * sigma * tau);
                assert!((v.signal.transverse[0][axis] - s).abs() < 1e-11);
                assert!((v.free_gradient[0][0] - ds).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn pdg_vjp_reuse_complex_signal_without_replaying() {
    let seq = Builder::new()
        .pulse(35., 0.3, RfUse::Excitation)
        .wait(0.004)
        .read()
        .spoil(0.002, 0.7)
        .pulse(71., 1.1, RfUse::Excitation)
        .wait(0.007)
        .read()
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.066, 0.066).pools;
    let set = PdgSettings {
        cycles: Some(2),
        r2_prime_gauss_per_s: 72.,
        b0_hz: 11.,
        ..Default::default()
    };
    let rf = [[1.1, 0.4], [0.83, -0.2]];
    let mut free = vec![[0.; 4]; prep.intervals().count()];
    free[0] = [0.0007, -12., 33., 1.];
    for deltas in [Some(free.as_slice()), None] {
        let (y, mut pb) = prep.linearize(&pools, 10., &set, &rf, deltas).unwrap();
        assert!(pb.backward(&[[1., 0.]]).is_err());
        assert!(pb.backward(&[[f64::NAN, 0.]; 2]).is_err());
        for w in
            [[[0., 0.], [1., 0.]], [[0., 1.], [0., 0.]], [[0.4, -0.3], [0.5, -0.2]], [[0.; 2]; 2]]
        {
            let expected = if let Some(d) = deltas {
                prep.vjp(&pools, 10., &set, &rf, d, &w)
            } else {
                prep.rf_vjp(&pools, 10., &set, &rf, &w)
            }
            .unwrap();
            assert_eq!(y.transverse, expected.signal.transverse);
            let grad = pb.backward(&w).unwrap();
            assert_eq!(grad.free.len(), expected.free_gradient.len());
            assert_eq!(grad.rf.len(), rf.len());
            for (x, z) in grad
                .rf
                .iter()
                .flatten()
                .zip(expected.gradient.iter().flatten())
                .chain(grad.free.iter().flatten().zip(expected.free_gradient.iter().flatten()))
            {
                assert!((x - z).abs() < 1e-11, "{x} vs {z}");
            }
        }
    }
    assert!(prep.linearize(&pools, 0., &PdgSettings::default(), &[], None).is_err());
    let slice = pdg::Prepared::new(&slab_sequence(2, false, true)).unwrap();
    assert!(slice.linearize(&pools, 0., &set, &[], None).is_err());
}

#[test]
fn pdg_vjp_budgets_subdivisions_across_a_train() {
    // One long inversion used to be counted as one pulse even with 48 parts.
    let mut train = Builder::new().rf_event(block(0.004, 180.), 0., RfUse::Excitation);
    for _ in 0..6 {
        train = train.wait(0.005).pulse(5., 0., RfUse::Excitation).read();
    }
    let seq = train.finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let set =
        PdgSettings { max_states: 32, cycles: Some(1), prune_vjp: true, ..Default::default() };
    let raw = prep.simulate(&pools, 40., &set).unwrap();
    let result = prep.rf_vjp(&pools, 40., &set, &[], &[[1., 0.]; 6]).unwrap();
    assert!(result.signal.warnings.iter().any(|w| w.contains("kept RF pulses whole")));
    assert_eq!(raw.line_error, result.signal.line_error);
    assert!(raw.line_error > 1e-2);
    let exact = prep.simulate(&pools, 40., &PdgSettings { max_states: 16384, ..set }).unwrap();
    assert!(exact.line_error < 1e-3);
}

#[test]
fn pdg_vjp_line_trials_follow_b1_and_width() {
    let seq = Builder::new()
        .rf_event(block(0.004, 180.), 0., RfUse::Excitation)
        .wait(0.003)
        .read()
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let mut errors = Vec::new();
    for (b1, width) in [(1., 40.), (0.8, 40.), (0.8, 0.), (1., 40.)] {
        let set = PdgSettings { b1, cycles: Some(1), ..Default::default() };
        let eval = |p: &pdg::Prepared| p.rf_vjp(&pools, width, &set, &[], &[[0.4, -0.7]]).unwrap();
        let reused = eval(&prep);
        let fresh = eval(&pdg::Prepared::new(&seq).unwrap());
        assert_eq!(reused.signal.line_error, fresh.signal.line_error);
        assert_eq!(reused.signal.transverse, fresh.signal.transverse);
        assert_eq!(reused.gradient, fresh.gradient);
        errors.push(reused.signal.line_error);
    }
    assert_ne!(errors[0], errors[1]);
    assert_ne!(errors[1], errors[2]);
    assert_eq!(errors[0], errors[3]);
}

#[test]
fn pdg_vjp_readouts_before_and_between_rotations() {
    // Reused local IDs must never carry a later seed into an earlier readout.
    let seq = Builder::new()
        .read()
        .pulse(43., 0.3, RfUse::Excitation)
        .wait(0.004)
        .read()
        .pulse(78., 0.1, RfUse::Excitation)
        .wait(0.003)
        .read()
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.08, 0.08).pools;
    let set = PdgSettings { cycles: Some(1), b0_hz: 17., ..Default::default() };
    let (_, mut pb) = prep.linearize(&pools, 0., &set, &[], None).unwrap();
    let w = [0.6, -0.2];
    let zero = [0.; 2];
    let last = pb.backward(&[zero, zero, w]).unwrap().rf.to_vec();
    assert!(last[1][0].abs() > 1e-3);
    assert_eq!(pb.backward(&[w, zero, zero]).unwrap().rf, &[zero, zero]);
    let first = pb.backward(&[zero, w, zero]).unwrap().rf.to_vec();
    assert!(first[0][0].abs() > 1e-3);
    assert_eq!(first[1], zero);
    let all = pb.backward(&[w, w, w]).unwrap();
    for ((a, b), c) in
        first.iter().flatten().zip(last.iter().flatten()).zip(all.rf.iter().flatten())
    {
        assert!((a + b - c).abs() < 1e-13);
    }
}

#[test]
fn pdg_vjp_gaussian_pulse_and_full_loss() {
    let seq = Builder::new()
        .rf_event(block(0.0002, 75.), 0., RfUse::Excitation)
        .wait(0.004)
        .read()
        .spoil(0.002, 0.8)
        .pulse(83., 0.3, RfUse::Excitation)
        .wait(0.002)
        .read()
        .finish();
    let prep = pdg::Prepared::new(&seq).unwrap();
    let pools = Tissue::water(1., 1., 0.07, 0.07).pools;
    let set = PdgSettings {
        cycles: Some(2),
        r2_prime_gauss_per_s: 87.,
        b0_hz: 17.,
        ..Default::default()
    };
    let run = |x: f64, t: f64| {
        let mut d = vec![[0.; 4]; prep.intervals().count()];
        d[0][0] = t;
        prep.linearize_gaussian(&pools, 0., &set, &[[1. + x, 0.1], [0.8, -0.5]], Some(&d)).unwrap()
    };
    let (s, mut tape) = run(0., 0.);
    let weights = s.transverse.iter().map(|&[a, b]| [2. * a, 2. * b]).collect::<Vec<_>>();
    let g = tape.backward(&weights).unwrap();
    let loss = |x, t| run(x, t).0.transverse.iter().flatten().map(|v| v * v).sum::<f64>();
    let h = 1e-7;
    let rf = (loss(h, 0.) - loss(-h, 0.)) / (2. * h);
    let time = (loss(0., h) - loss(0., -h)) / (2. * h);
    assert!((g.rf[0][0] - rf).abs() < 1e-7);
    assert!((g.free[0][0] - time).abs() < 1e-7);
    for sigma in [f64::NAN, -1., 1e12] {
        assert!(
            prep.linearize_gaussian(
                &pools,
                0.,
                &PdgSettings { r2_prime_gauss_per_s: sigma, ..set },
                &[],
                None
            )
            .is_err()
        );
    }
}
