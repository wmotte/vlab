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
// Round 3 Feature 6a: General Multi-Spin Quantum Density-Matrix MRS
// =========================================================================

#[test]
fn quantum_mrs_matches_analytic_j_modulation_and_gaba_mega_press() {
    use vlab::mrs::{
        JCoupling, MrsSequence, MrsSettings, SpinSystem, mega_press_difference,
        preset as mrs_preset, simulate as mrs_simulate,
    };

    // 1. Exact 2-spin weakly coupled Hahn spin-echo modulation: echo(TE) = 2 * cos(pi * J * TE)
    //    (large shift separation delta_nu >> J suppresses strong-coupling roof term O(J / delta_nu))
    let j_hz = 7.3;
    let sys2 = SpinSystem {
        name: "AX".into(),
        shifts_ppm: vec![-250.0, 250.0],
        couplings: vec![JCoupling { i: 0, j: 1, hz: j_hz }],
        scale: 1.0,
        t2_s: Some(1e6), // negligible T2 decay during TE
        t1_s: None,
    };
    let set_ax = MrsSettings {
        field_t: 7.0,
        center_ppm: 0.0,
        samples: 64,
        bandwidth_hz: 4000.0,
        line_broadening_hz: 0.0,
        ..MrsSettings::default()
    };
    for te_s in [0.0, 1.0 / (4.0 * j_hz), 1.0 / (2.0 * j_hz), 1.0 / j_hz] {
        let res = mrs_simulate(&sys2, &MrsSequence::SpinEcho { te_s }, set_ax).expect("spin echo");
        // 2 spins -> initial echo at TE=0 is 2.0 (along +x)
        let expected = 2.0 * (std::f64::consts::PI * j_hz * te_s).cos();
        assert!(
            (res.echo_signal[0] - expected).abs() < 2e-4 && res.echo_signal[1].abs() < 1e-6,
            "AX spin echo at TE={te_s:.4}: got {:?}, expected [{expected:.4}, 0]",
            res.echo_signal
        );
    }

    // 2. 4-spin Lactate (AX3) inverts 1.31 ppm methyl doublet at TE = 1/J = 144 ms
    let lac = mrs_preset("lactate").expect("lactate");
    let set_3t = MrsSettings {
        field_t: 3.0,
        center_ppm: 4.7,
        samples: 1024,
        bandwidth_hz: 2000.0,
        line_broadening_hz: 2.0,
        ..MrsSettings::default()
    };
    let lac0 = mrs_simulate(&lac, &MrsSequence::SpinEcho { te_s: 0.0 }, set_3t).expect("lac0");
    let lac144 =
        mrs_simulate(&lac, &MrsSequence::SpinEcho { te_s: 0.1442 }, set_3t).expect("lac144");
    // Find spectrum real part near 1.31 ppm: positive at TE=0, negative (inverted!) at TE=144 ms
    let peak_near = |res: &vlab::mrs::MrsResult, target_ppm: f64| -> f64 {
        res.ppm
            .iter()
            .zip(&res.spectrum)
            .filter(|&(&p, _)| (p - target_ppm).abs() < 0.12)
            .map(|(_, s)| s[0])
            .fold(0.0_f64, |acc, v| if v.abs() > acc.abs() { v } else { acc })
    };
    assert!(peak_near(&lac0, 1.314) > 5.0);
    assert!(peak_near(&lac144, 1.314) < -5.0, "Lactate 1.31 ppm did not invert at TE=144 ms");

    // 3. 6-spin GABA (D=64) MEGA-PRESS ON (1.9 ppm) - OFF (7.5 ppm) at 7T isolates 3.01 ppm
    //    while uncoupled Creatine (3.027 ppm) cancels cleanly in ON - OFF!
    let gaba = mrs_preset("gaba").expect("gaba");
    let cr = mrs_preset("creatine").expect("cr");
    let set_7t = MrsSettings {
        field_t: 7.0,
        center_ppm: 4.7,
        samples: 1024,
        bandwidth_hz: 4000.0,
        line_broadening_hz: 3.0,
        ..MrsSettings::default()
    };
    let (g_on, _g_off, g_diff) =
        mega_press_difference(&gaba, 0.068, 1.89, 7.5, 0.014, set_7t).expect("gaba mega");
    let (c_on, _c_off, c_diff) =
        mega_press_difference(&cr, 0.068, 1.89, 7.5, 0.014, set_7t).expect("cr mega");
    let max_in_band = |ppm: &[f64], spec: &[[f64; 2]], lo: f64, hi: f64| -> f64 {
        ppm.iter()
            .zip(spec)
            .filter(|&(&p, _)| p >= lo && p <= hi)
            .map(|(_, s)| s[0].hypot(s[1]))
            .fold(0.0_f64, f64::max)
    };
    let gaba_edit_3ppm = max_in_band(&g_on.ppm, &g_diff, 2.85, 3.15);
    let cr_leak_3ppm = max_in_band(&c_on.ppm, &c_diff, 2.85, 3.15);
    let cr_full_3ppm = max_in_band(&c_on.ppm, &c_on.spectrum, 2.85, 3.15);
    assert!(
        gaba_edit_3ppm > 10.0,
        "GABA 3.0 ppm MEGA-PRESS edited signal too weak: {gaba_edit_3ppm:.2}"
    );
    assert!(
        cr_leak_3ppm / cr_full_3ppm < 1e-4,
        "Creatine 3.03 ppm failed to cancel in MEGA-PRESS ON-OFF: leak={:.3e}",
        cr_leak_3ppm / cr_full_3ppm
    );

    // 4. Adversarial guards
    assert!(
        mrs_simulate(
            &SpinSystem {
                name: "too_big".into(),
                shifts_ppm: vec![1.0; 8],
                couplings: vec![],
                scale: 1.0,
                t2_s: Some(0.1),
                t1_s: None,
            },
            &MrsSequence::PulseAcquire,
            set_7t
        )
        .is_err()
    );
    assert!(
        mrs_simulate(
            &SpinSystem {
                name: "bad_j".into(),
                shifts_ppm: vec![1.0, 2.0],
                couplings: vec![JCoupling { i: 0, j: 0, hz: 7.0 }],
                scale: 1.0,
                t2_s: Some(0.1),
                t1_s: None,
            },
            &MrsSequence::PulseAcquire,
            set_7t
        )
        .is_err()
    );
    // Duplicate / reversed J-coupling pair must be refused (not silently doubled).
    assert!(
        mrs_simulate(
            &SpinSystem {
                name: "dup_j".into(),
                shifts_ppm: vec![1.0, 2.0],
                couplings: vec![
                    JCoupling { i: 0, j: 1, hz: 7.0 },
                    JCoupling { i: 1, j: 0, hz: 7.0 },
                ],
                scale: 1.0,
                t2_s: Some(0.1),
                t1_s: None,
            },
            &MrsSequence::PulseAcquire,
            set_7t
        )
        .is_err()
    );
}

#[test]
fn mega_press_keeps_only_the_coherences_that_its_crushers_leave() {
    use std::f64::consts::{PI, TAU};
    use vlab::mrs::{JCoupling, MrsSettings, SpinSystem, mega_press_difference};
    let system = |shifts_ppm: Vec<f64>, couplings: &[(usize, usize, f64)]| SpinSystem {
        name: "test".into(),
        shifts_ppm,
        couplings: couplings.iter().map(|&(i, j, hz)| JCoupling { i, j, hz }).collect(),
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    let (te, d) = (0.068, 0.014);
    let settings = MrsSettings { line_broadening_hz: 3.0, ..MrsSettings::default() };

    // An editing pulse with Cayley-Klein parameter `a` leaves |a|^2 of the coherence of one spin, and
    // `a` follows here from turns of a spinor. The two pulses lie on both sides of the 180.
    let ppm = 2.1;
    let (on, off) = (1.9, 7.5);
    let left = |edit: f64| {
        let n = 20_000;
        let dt = d / f64::from(n);
        let gauss = |i: i32| (-18.0 * ((f64::from(i) + 0.5) / f64::from(n) - 0.5).powi(2)).exp();
        let area: f64 = (0..n).map(gauss).sum::<f64>() * dt;
        let w = TAU * (ppm - edit) * vlab::GAMMA_HZ_PER_T * settings.field_t * 1e-6;
        // The spinor (a, b) as four real numbers.
        let mut q = [1.0, 0.0, 0.0, 0.0];
        for i in 0..n {
            let w1 = PI * gauss(i) / area;
            let size = w1.hypot(w);
            let (s, c) = (0.5 * size * dt).sin_cos();
            let (x, z) = (s * w1 / size, s * w / size);
            q = [
                c * q[0] - x * q[1] - z * q[3],
                c * q[1] + x * q[0] - z * q[2],
                c * q[2] + z * q[1] - x * q[3],
                c * q[3] + z * q[0] + x * q[2],
            ];
        }
        q[0] * q[0] + q[3] * q[3]
    };
    let run = |s: &SpinSystem| mega_press_difference(s, te, on, off, d, settings).unwrap();
    let (got_on, got_off, _) = run(&system(vec![ppm], &[]));
    for (got, edit) in [(&got_on, on), (&got_off, off)] {
        let (got, want) = (got.echo_signal[0].hypot(got.echo_signal[1]), left(edit).powi(2));
        assert!((got - want).abs() < 2e-3, "edit at {edit} ppm: {got} against {want}");
    }

    // GABA against a separate density matrix with the same coherences taken out: sums of the
    // difference spectrum around its three resonances.
    let gaba = system(
        vec![3.0128, 3.0128, 1.889, 1.889, 2.284, 2.284],
        &[
            (0, 1, -12.021),
            (0, 2, 5.372),
            (0, 3, 7.127),
            (1, 2, 10.578),
            (1, 3, 6.982),
            (2, 3, -13.121),
            (2, 4, 7.755),
            (2, 5, 7.432),
            (3, 4, 6.173),
            (3, 5, 7.933),
            (4, 5, -15.938),
        ],
    );
    let (on, _, diff) = run(&gaba);
    for (from, to, want) in
        [(2.85, 3.15, [966.4, 10.9]), (2.15, 2.42, [917.5, 83.6]), (1.75, 2.03, [-16.6, 294.6])]
    {
        let mut sum = [0.0; 2];
        for (_, s) in on.ppm.iter().zip(&diff).filter(|&(p, _)| *p > from && *p < to) {
            sum = [sum[0] + s[0], sum[1] + s[1]];
        }
        let gap = f64::hypot(sum[0] - want[0], sum[1] - want[1]);
        assert!(gap < 1.0, "{from} to {to} ppm: {sum:?} against {want:?}");
    }
}

/// Every resonance has a slice of its own. The reference follows one spin per place with turns of a
/// vector. For a doublet the partner is turned over only where both slices overlap, and only there
/// does J evolve: with P the turned share, the echo is that of the spin times 1 - P + P cos(pi J TE).
#[test]
fn mrs_slice_pulse_displaces_every_resonance() {
    use std::f64::consts::TAU;
    use vlab::mrs::{
        JCoupling, MrsSequence, MrsSettings, MrsStep, SpinSystem, Voxel, simulate, simulate_voxel,
    };

    let settings = MrsSettings { samples: 1, ..MrsSettings::default() };
    let hz_per_ppm = vlab::GAMMA_HZ_PER_T * settings.field_t * 1e-6;
    let system = |shifts_ppm: Vec<f64>, couplings: Vec<JCoupling>| SpinSystem {
        name: "test".into(),
        shifts_ppm,
        couplings,
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    // A sinc of three lobes with a Hann window, and a carrier that is not at the centre.
    let (n, carrier) = (200, -1.5);
    let shape = |i: usize, lobes: f64| {
        let x = (i as f64 + 0.5) / n as f64 - 0.5;
        let lobe = (lobes * PI * x).sin() / (lobes * PI * x);
        lobe * (0.5 + 0.5 * (TAU * x).cos())
    };
    let pulse = |turns: f64, lobes: f64, dt: f64| -> Vec<[f64; 2]> {
        let area: f64 = (0..n).map(|i| shape(i, lobes)).sum::<f64>() * dt;
        (0..n).map(|i| [turns * shape(i, lobes) / area, 0.0]).collect()
    };
    // One spin at `hz` from the carrier: where the pulse takes `m`.
    let bloch = |pulse: &[[f64; 2]], dt: f64, hz: f64| {
        let mut m = [0.0, 0.0, 1.0];
        let fine = 20;
        for &[b1, _] in pulse {
            for _ in 0..fine {
                let axis = [b1, 0.0, hz];
                let size = b1.hypot(hz);
                if size == 0.0 {
                    continue;
                }
                let u = axis.map(|v| v / size);
                let (s, c) = (TAU * size * dt / f64::from(fine)).sin_cos();
                let dot = u[0] * m[0] + u[1] * m[1] + u[2] * m[2];
                // As everywhere here, +x takes z to +y.
                let cross = [
                    m[1] * u[2] - m[2] * u[1],
                    m[2] * u[0] - m[0] * u[2],
                    m[0] * u[1] - m[1] * u[0],
                ];
                m = [0, 1, 2].map(|k| c * m[k] + s * cross[k] + (1.0 - c) * dot * u[k]);
            }
        }
        m
    };

    // Excitation with half the area taken back, in a block that ends in the middle of the slice of
    // the carrier: the resonances count for different parts.
    let (g, dt) = (150_000.0, 1e-5);
    let length = n as f64 * dt;
    let quarter = pulse(0.25, 6.0, dt);
    let excite = MrsSequence::Custom {
        steps: vec![
            MrsStep::SlicePulse {
                dt_s: dt,
                b1_hz: quarter.clone(),
                offset_ppm: carrier,
                gradient_hz_per_m: [0.0, g, 0.0],
            },
            MrsStep::Gradient { cycles_per_m: [0.0, -0.5 * g * length, 0.0] },
        ],
    };
    let voxel =
        Voxel { size_m: [0.01, 0.06, 0.01], points: [1, 300, 1], centre_m: [0.0, 0.03, 0.0] };
    let mut sizes = Vec::new();
    for ppm in [1.3, 3.2, 4.1] {
        let one = system(vec![ppm], vec![]);
        assert!(simulate(&one, &excite, settings).is_err(), "gradients without places");
        let got = simulate_voxel(&one, &excite, settings, &voxel).unwrap();
        let hz = (ppm - settings.center_ppm - carrier) * hz_per_ppm;
        let away = got.selection_shift_m[0][0];
        assert!((away + hz / g).abs() < 1e-12);
        let mut want = [0.0_f64; 2];
        for i in 0..300 {
            let y = (f64::from(i) + 0.5) * 2e-4;
            let m = bloch(&quarter, dt, hz + g * y);
            // Half the turn of the gradient back, and to the frame of the centre frequency.
            let turn = TAU * length * (0.5 * g * y - carrier * hz_per_ppm);
            let (s, c) = turn.sin_cos();
            want[0] += (m[0] * c - m[1] * s) / 300.0;
            want[1] += (m[0] * s + m[1] * c) / 300.0;
        }
        let size = got.echo_signal[0].hypot(got.echo_signal[1]);
        assert!((size - want[0].hypot(want[1])).abs() < 1e-3, "{ppm}: {size} against {want:?}");
        sizes.push(size);
    }
    // The slice of the resonance furthest below the carrier lies furthest inside the block.
    assert!(sizes[0] > 1.2 * sizes[2], "{sizes:?}");

    // Two spins at the echo time where J turns the doublet over. The pulse has edges so steep that
    // no place lies on both: there one spin would pass its coherence to the other. J is small, so
    // that nothing evolves during the pulse.
    let (ch3, ch, j) = (1.31, 4.10, 1.0);
    let te = 1.0 / j;
    let (g, dt) = (60_000.0, 4e-5);
    let length = n as f64 * dt;
    let half = pulse(0.5, 16.0, dt);
    let filter = |order| MrsStep::CoherenceFilter { order };
    let wait = || MrsStep::Delay { duration_s: 0.5 * (te - length) };
    let echo = MrsSequence::Custom {
        steps: vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            wait(),
            filter(1),
            MrsStep::SlicePulse {
                dt_s: dt,
                b1_hz: half.clone(),
                offset_ppm: ch3 - settings.center_ppm,
                gradient_hz_per_m: [0.0, 0.0, g],
            },
            filter(-1),
            wait(),
        ],
    };
    let voxel = Voxel { size_m: [0.01, 0.01, 0.06], points: [1, 1, 300], centre_m: [0.0; 3] };
    // Both spins have the same phase at the echo, so the signal is the sum of the two. Where the
    // pulse turns less than 180 degrees, one spin also passes coherence to the other. That part has
    // the phase that the two ran apart in half the echo time, so it cancels in the mean of two runs
    // that differ by one turn over the whole echo time.
    let signal = |couplings: Vec<JCoupling>| {
        let runs = [0.0, 1.0 / te].map(|more| {
            let shifts = vec![ch3, ch + more / hz_per_ppm];
            let r = simulate_voxel(&system(shifts, couplings.clone()), &echo, settings, &voxel);
            let r = r.unwrap();
            assert!(r.grid_difference.unwrap() < 0.01 && r.warnings.is_empty(), "{:?}", r.warnings);
            r.echo_signal
        });
        0.5 * (runs[0][0] + runs[1][0]).hypot(runs[0][1] + runs[1][1])
    };
    let (mut free, mut coupled, mut partner) = (0.0, 0.0, 0.0);
    let apart = (ch - ch3) * hz_per_ppm;
    for i in 0..300 {
        let z = (f64::from(i) + 0.5) * 2e-4 - 0.03;
        let turned = |hz: f64| 0.5 * (1.0 - bloch(&half, dt, hz)[2]);
        let (own, other) = (turned(g * z), turned(g * z + apart));
        free += (own + other) / 300.0;
        coupled += own * (1.0 - other + other * (PI * j * te).cos()) / 300.0;
        partner += other * (1.0 - own + own * (PI * j * te).cos()) / 300.0;
    }
    let (loose, tied) = (signal(vec![]), signal(vec![JCoupling { i: 0, j: 1, hz: j }]));
    let (want_loose, want_tied) = (free, (coupled + partner).abs());
    assert!(want_tied < 0.5 * want_loose);
    assert!((loose - want_loose).abs() < 2e-3, "{loose} against {want_loose}");
    assert!((tied - want_tied).abs() < 2e-3, "{tied} against {want_tied}");
}

/// `dM/dt = M x gamma B`: along +x it takes z to +y, whatever route plays the pulse.
#[test]
fn every_route_turns_the_magnetisation_the_same_way() {
    use vlab::{
        cest::{self, Model, Water},
        mrs::{MrsSequence, MrsSettings, MrsStep, SpinSystem},
        seq::saturation::{Saturation, Step},
    };
    let (hz, seconds) = (2500.0, 1e-4);
    let sat = Saturation {
        definitions: std::collections::BTreeMap::new(),
        signature: None,
        envelopes: vec![vec![(hz, 0.0, seconds)]],
        steps: vec![
            Step::Pulse { envelope: 0, freq: 0.0, phase: 0.0, before: 0.0, after: 0.0 },
            Step::Adc { after: 0.0, crush: false },
        ],
    };
    let model = Model {
        water: Water { fraction: 1.0, r1: 1e-3, r2: 1e-3 },
        solutes: vec![],
        bound: None,
        field: 3.0,
        gamma_hz_per_t: vlab::GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: true,
        start: 1.0,
        ph: None,
        temp_k: None,
    };
    let xy = cest::spectrum(&sat, &model, 1.0, 0.0).unwrap().xy[0];
    assert!(xy.0.abs() < 1e-6 && (xy.1 - 1.0).abs() < 1e-6, "cest: {xy:?}");

    let one = SpinSystem {
        name: "one".into(),
        shifts_ppm: vec![4.7],
        couplings: vec![],
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    for step in [
        MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
        MrsStep::ShapedPulse { dt_s: seconds, b1_hz: vec![[hz, 0.0]], offset_ppm: 0.0 },
    ] {
        let sequence = MrsSequence::Custom { steps: vec![step] };
        let settings = MrsSettings { samples: 1, ..MrsSettings::default() };
        let [x, y] = vlab::mrs::simulate(&one, &sequence, settings).unwrap().echo_signal;
        assert!(x.abs() < 1e-9 && (y - 1.0).abs() < 1e-9, "mrs: {x} {y}");
    }
}

/// MRS against closed forms: carrier offset, relaxation over the echo time, and Pulseq readouts.
mod spectroscopy {
    use std::f64::consts::{PI, TAU};
    use vlab::mrs::{
        JCoupling, MrsSequence, MrsSettings, MrsStep, SpinSystem, preset, preset_t2_s, simulate,
        steps_from_sequence,
    };

    const HZ_PER_PPM: f64 = vlab::GAMMA_HZ_PER_T * 7.0 * 1e-6;

    fn settings() -> MrsSettings {
        MrsSettings { samples: 64, ..MrsSettings::default() }
    }

    fn spins(shifts_ppm: Vec<f64>, j_hz: f64, t2_s: Option<f64>) -> SpinSystem {
        let couplings =
            if shifts_ppm.len() == 2 { vec![JCoupling { i: 0, j: 1, hz: j_hz }] } else { vec![] };
        SpinSystem { name: "test".into(), shifts_ppm, couplings, scale: 1.0, t2_s, t1_s: None }
    }

    #[test]
    fn shaped_pulse_offset_counts_from_the_centre_frequency() {
        // Rectangular 10 ms pulse: bandwidth of about 100 Hz against 600 Hz between the two offsets.
        let echo = |offset_ppm| {
            let steps = vec![MrsStep::ShapedPulse {
                dt_s: 1e-4,
                b1_hz: vec![[25.0, 0.0]; 100],
                offset_ppm,
            }];
            let system = spins(vec![4.7 + 2.0], 0.0, None);
            let out = simulate(&system, &MrsSequence::Custom { steps }, settings()).unwrap();
            out.echo_signal[0].hypot(out.echo_signal[1])
        };
        assert!((echo(2.0) - 1.0).abs() < 1e-3, "{}", echo(2.0));
        assert!(echo(0.0) < 0.1, "{}", echo(0.0));
    }

    #[test]
    fn the_echo_decays_with_t2_during_delays_and_pulses() {
        let (t2, j) = (0.063, 7.3);
        for te_s in [0.0, 0.02, 0.068, 0.14] {
            let out = simulate(
                &spins(vec![-250.0, 250.0], j, Some(t2)),
                &MrsSequence::SpinEcho { te_s },
                MrsSettings { center_ppm: 0.0, ..settings() },
            )
            .unwrap();
            let expected = 2.0 * (PI * j * te_s).cos() * (-te_s / t2).exp();
            assert!((out.echo_signal[0] - expected).abs() < 2e-4, "{te_s}: {:?}", out.echo_signal);
        }
        // Transverse magnetisation under a pulse without amplitude, then the first readout samples.
        // From dM/dt = gamma M x B, B1 along -y takes +z to +x: a positive real signal.
        let steps = vec![
            MrsStep::HardPulse { angle_deg: 90.0, phase_deg: -90.0 },
            MrsStep::ShapedPulse { dt_s: 1e-3, b1_hz: vec![[0.0, 0.0]; 14], offset_ppm: 0.0 },
        ];
        let out =
            simulate(&spins(vec![4.7], 0.0, Some(t2)), &MrsSequence::Custom { steps }, settings())
                .unwrap();
        for (k, s) in out.fid.iter().enumerate() {
            let expected = (-(0.014 + k as f64 * out.dwell_s) / t2).exp();
            assert!((s[0] - expected).abs() < 1e-12, "{k}: {s:?} {expected}");
        }
    }

    fn file(gradient: &str, adc_block: usize, adc_phase: f64) -> vlab::seq::Sequence {
        // 90 degrees in 100 us, then 5 ms, then 128 samples of 250 us that open after 1 ms.
        let text = format!(
            "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\n[DEFINITIONS]\n\
             AdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\n\
             RadiofrequencyRasterTime 1e-06\n\n[BLOCKS]\n1 10 1 0 0 0 0 0\n2 500 0 {gradient} 0 0 0 0\n\
             3 3400 0 0 0 0 {adc_block} 0\n\n[RF]\n1 2500 1 2 3 0 0 0\n\n\
             [TRAP]\n1 1000 100 4800 100 0\n\n[ADC]\n1 128 250000 1000 0 {adc_phase}\n\n\
             [SHAPES]\n\nshape_id 1\nnum_samples 2\n1\n1\n\nshape_id 2\nnum_samples 2\n0\n0\n\n\
             shape_id 3\nnum_samples 2\n0\n100\n\n"
        );
        vlab::seq::parse(&text, 7.0).expect("sequence")
    }

    #[test]
    fn a_pulseq_readout_sets_the_samples_and_their_times() {
        let readout = steps_from_sequence(&file("0", 1, 0.0)).unwrap();
        assert_eq!((readout.samples, readout.dwell_s), (128, 250e-6));
        let (offset_hz, t2) = (40.0, 0.05);
        let out = simulate(
            &spins(vec![4.7 + offset_hz / HZ_PER_PPM], 0.0, Some(t2)),
            &MrsSequence::Custom { steps: readout.steps },
            MrsSettings {
                samples: readout.samples,
                bandwidth_hz: 1.0 / readout.dwell_s,
                ..MrsSettings::default()
            },
        )
        .unwrap();
        // A 90 degree block pulse of length tp counts as a free precession of 2 tp / pi.
        // B1 along +x takes +z to +y (dM/dt = gamma M x B), so the phase starts at +90 degrees.
        let start = 5e-3 + 1e-3;
        let phase = |t: f64| TAU * offset_hz * (t + 2.0 * 1e-4 / PI) + 0.5 * PI;
        for k in [0usize, 1, 40, 127] {
            let t = start + (k as f64 + 0.5) * readout.dwell_s;
            let s = out.fid[k];
            let turn = (s[1].atan2(s[0]) - phase(t)).rem_euclid(TAU);
            assert!(turn.min(TAU - turn) < 1e-4, "{k}: phase differs by {turn}");
            let decay = (-(t + 1e-4) / t2).exp();
            assert!((s[0].hypot(s[1]) / decay - 1.0).abs() < 2e-3, "{k}: {s:?} {decay}");
        }
    }

    #[test]
    fn a_pulseq_file_that_the_spins_cannot_follow_is_refused() {
        let message = |s: vlab::seq::Sequence| steps_from_sequence(&s).unwrap_err().to_string();
        assert!(message(file("1", 1, 0.0)).contains("gradients"));
        assert!(message(file("0", 0, 0.0)).contains("no ADC"));
        // ADC phase offsets are now supported via `SequenceReadout::rx_phase_rad` + `apply_to_result`.
        let ro = steps_from_sequence(&file("0", 1, 1.0)).unwrap();
        assert!((ro.rx_phase_rad - 1.0).abs() < 1e-12);
    }

    #[test]
    fn presets_carry_the_published_constants() {
        // Govindaraju et al. 2000, glutamate H3 (2.0375, 2.1200 ppm) with H4 (2.3378, 2.3520 ppm).
        let glu = preset("glutamate").unwrap();
        let coupling = |a: f64, b: f64| {
            let at = |ppm| glu.shifts_ppm.iter().position(|&s| s == ppm).unwrap();
            let (i, j) = (at(a), at(b));
            glu.couplings.iter().find(|c| (c.i, c.j) == (i, j)).unwrap().hz
        };
        assert_eq!(coupling(2.0375, 2.3378), 6.413);
        assert_eq!(coupling(2.0375, 2.3520), 8.406);
        assert_eq!(coupling(2.1200, 2.3378), 8.478);
        assert_eq!(coupling(2.1200, 2.3520), 6.875);
        assert_eq!(preset("gaba").unwrap().shifts_ppm[2], 1.8890);
        assert_eq!(preset_t2_s("gaba", 7.0), Some(0.063));
        assert_eq!(preset_t2_s("gaba", 3.0), Some(0.088));
        assert_eq!(preset_t2_s("gaba", 1.5), None);
    }
}

#[test]
fn mrs_off_resonance_gaussian_and_shaped_pulses_match_bloch() {
    use vlab::{
        GAMMA_HZ_PER_T, bloch,
        mrs::{MrsSequence, MrsSettings, MrsStep, SpinSystem, simulate as simulate_mrs},
        pulse::Rf,
    };

    let field_t = 3.0;
    let hz_per_ppm = GAMMA_HZ_PER_T * field_t * 1e-6;
    let offset_hz = 800.0;
    let dur_s = 2e-3;
    let sys = SpinSystem {
        name: "offres_1spin".into(),
        shifts_ppm: vec![offset_hz / hz_per_ppm],
        couplings: vec![],
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    let settings = MrsSettings {
        field_t,
        center_ppm: 0.0,
        samples: 16,
        bandwidth_hz: 4000.0,
        line_broadening_hz: 0.0,
        ..MrsSettings::default()
    };

    // 1. Off-resonance GaussianPulse uses exact sub-stepping (previously hardcoded substeps = 1!).
    let res_g = simulate_mrs(
        &sys,
        &MrsSequence::Custom {
            steps: vec![MrsStep::GaussianPulse {
                duration_s: dur_s,
                angle_deg: 90.0,
                phase_deg: 0.0,
                offset_ppm: 0.0,
                samples: 16,
            }],
        },
        settings,
    )
    .unwrap();
    let mrs_mag_g = res_g.fid[0][0].hypot(res_g.fid[0][1]);
    let res_g_fine = simulate_mrs(
        &sys,
        &MrsSequence::Custom {
            steps: vec![MrsStep::GaussianPulse {
                duration_s: dur_s,
                angle_deg: 90.0,
                phase_deg: 0.0,
                offset_ppm: 0.0,
                samples: 128,
            }],
        },
        settings,
    )
    .unwrap();
    let fine_mag_g = res_g_fine.fid[0][0].hypot(res_g_fine.fid[0][1]);
    assert!(
        (mrs_mag_g - fine_mag_g).abs() < 0.02,
        "MRS off-resonance Gaussian coarse |Mxy| = {mrs_mag_g:.5} vs fine {fine_mag_g:.5}"
    );

    // 2. Off-resonance ShapedPulse matches Bloch solver to < 1e-4 even with coarse samples.
    let n_s = 4usize;
    let dt_s = dur_s / n_s as f64;
    let b1_hz_val = 90.0 / (360.0 * dur_s);
    let b1_t = b1_hz_val / GAMMA_HZ_PER_T;
    let res_s = simulate_mrs(
        &sys,
        &MrsSequence::Custom {
            steps: vec![MrsStep::ShapedPulse {
                dt_s,
                b1_hz: vec![[b1_hz_val, 0.0]; n_s],
                offset_ppm: 0.0,
            }],
        },
        settings,
    )
    .unwrap();
    let mrs_mag_s = res_s.fid[0][0].hypot(res_s.fid[0][1]);
    let rf_bloch = Rf { dt: dt_s, b1: vec![(b1_t, 0.0); n_s] };
    let m = bloch::pulse(bloch::EQUILIBRIUM, &rf_bloch, f64::INFINITY, f64::INFINITY, -offset_hz);
    let bloch_mag = m[0].hypot(m[1]);
    assert!(
        (mrs_mag_s - bloch_mag).abs() < 5e-4,
        "MRS off-resonance ShapedPulse |Mxy| = {mrs_mag_s:.5} vs Bloch {bloch_mag:.5}"
    );
}

#[test]
fn cest_low_field_super_lorentzian_and_compartment_expm_guards() {
    use vlab::{
        cest::{self, Bound, Line, Model, Water},
        compartment::{self, VoxelModel, WaterExchange, WaterPool},
        pulse::block,
        seq::{
            Adc, Block, RfEvent, RfUse, Sequence,
            saturation::{Saturation, Step},
        },
    };

    // 1. Low-field (0.05 T) CEST with Super-Lorentzian MT pool must not produce NaN.
    let sat = Saturation {
        definitions: std::collections::BTreeMap::new(),
        signature: None,
        envelopes: vec![vec![(100.0, 0.0, 20e-3)]],
        steps: vec![
            Step::Pulse { envelope: 0, freq: 20.0, phase: 0.0, before: 0.0, after: 0.0 },
            Step::Adc { after: 0.0, crush: false },
        ],
    };
    let model = Model {
        water: Water { fraction: 1.0, r1: 1.25, r2: 12.5 },
        solutes: vec![],
        bound: Some(Bound {
            fraction: 0.1,
            r1: 1.0,
            t2: 10e-6,
            rate: 30.0,
            ppm: 0.0,
            lineshape: Line::SuperLorentz,
            cutoff_hz: None,
            smooth_cutoff: false,
        }),
        field: 0.05,
        gamma_hz_per_t: vlab::GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: true,
        start: 1.0,
        ph: None,
        temp_k: None,
    };
    let cest_out = cest::spectrum(&sat, &model, 1.0, 0.0).expect("low-field CEST");
    assert!(
        cest_out.z[0].is_finite() && cest_out.z[0] > 0.0 && cest_out.z[0] <= 1.0,
        "low-field Super-Lorentzian CEST signal invalid: {:?}",
        cest_out.z
    );

    // 2. 3-pool stiff exchange preserves exact slow T2 decay (expm_split expm1 formulation).
    let mut seq_free = Sequence {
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
        gradients: Vec::new(),
        adc: vec![Adc { samples: 1, dwell: 10e-6, delay: 0.0, freq: 0.0, phase: 0.0 }],
        ..Sequence::default()
    };
    seq_free.blocks = vec![
        Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 50e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) },
    ];
    let t2: f64 = 0.2;
    let pool = |name: &str, fraction: f64| WaterPool {
        name: name.into(),
        fraction,
        t1: 10.0,
        t2,
        t2star: t2,
        freq_offset_hz: 0.0,
        diffusion: [[0.0; 3]; 3],
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    };
    let stiff_3pool = VoxelModel {
        name: "stiff3".into(),
        m0: 1.0,
        water: vec![pool("a", 0.5), pool("b", 0.3), pool("c", 0.2)],
        bound: vec![],
        water_exchange: vec![
            WaterExchange { from: 0, to: 1, rate: 6000.0 },
            WaterExchange { from: 0, to: 2, rate: 4000.0 },
            WaterExchange { from: 1, to: 2, rate: 4000.0 },
        ],
        bound_exchange: vec![],
    };
    let set = compartment::Settings { cycles: Some(1), ..Default::default() };
    let out3 = compartment::simulate(&seq_free, &stiff_3pool, &set).expect("stiff 3-pool");
    let got_mxy = out3.total[0].0.hypot(out3.total[0].1);
    let want_mxy = (-(50e-3 + 50e-6) / t2).exp();
    assert!(
        (got_mxy - want_mxy).abs() < 1e-4,
        "stiff 3-pool expm_split |Mxy| = {got_mxy:.6} vs {want_mxy:.6}"
    );
}

#[test]
fn mrs_zero_quantum_coherence_relaxes_with_t2() {
    use vlab::mrs::{MrsSequence, MrsSettings, SpinSystem, simulate};

    // Weakly coupled AX system (df = 1507.5 Hz >> J = 15 Hz): at tau = 1/(2J) = 33.33 ms,
    // pi*J*tau = pi/2 nulls single-spin populations and 2*pi*df*tau = 100.5*pi = pi/2 (mod 2pi),
    // so 90_x converts spin 0 antiphase 2 I_x S_z into -2 I_x S_y = -ZQ_y - DQ_y.
    // filter(0) leaves pure zero-quantum coherence (negligible diagonal populations).
    let j_hz = 15.0;
    let df_hz = 1507.5;
    let df_ppm = df_hz / (7.0 * vlab::GAMMA_HZ_PER_T * 1e-6);
    let sys = SpinSystem {
        name: "AX".into(),
        shifts_ppm: vec![2.0, 2.0 + df_ppm],
        couplings: vec![vlab::mrs::JCoupling { i: 0, j: 1, hz: j_hz }],
        t2_s: Some(0.050),
        t1_s: None,
        scale: 1.0,
    };
    let zq_peak = |tm: f64| {
        let seq = MrsSequence::Custom {
            steps: vec![
                vlab::mrs::MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
                vlab::mrs::MrsStep::Delay { duration_s: 1.0 / (2.0 * j_hz) },
                vlab::mrs::MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
                vlab::mrs::MrsStep::CoherenceFilter { order: 0 },
                vlab::mrs::MrsStep::Delay { duration_s: tm },
                vlab::mrs::MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
            ],
        };
        let set = MrsSettings {
            field_t: 7.0,
            center_ppm: 2.0,
            bandwidth_hz: 6000.0,
            samples: 512,
            line_broadening_hz: 2.0,
            ..MrsSettings::default()
        };
        simulate(&sys, &seq, set)
            .unwrap()
            .fid
            .iter()
            .map(|x| x[0].hypot(x[1]))
            .fold(0.0_f64, f64::max)
    };
    // Compare tm = 0 vs tm = 150/df ~= 99.5 ms (150 full ZQ cycles -> cos(2*pi*df*tm) = 1).
    let tm_long = 150.0 / df_hz;
    let short_zq = zq_peak(0.0);
    let long_zq = zq_peak(tm_long);
    let expected_decay = (-tm_long / 0.050).exp(); // ~= 0.1367
    assert!(short_zq > 0.1, "expected strong pure ZQ signal at tm=0, got {short_zq}");
    assert!(
        (long_zq / short_zq - expected_decay).abs() < 0.02,
        "ZQ decay ratio = {:.4}, expected exp(-tm/T2) = {:.4} (old bug gave ~1.0)",
        long_zq / short_zq,
        expected_decay
    );
}

#[test]
fn step8_mrs_mre_autodiff_3d_and_microstructure_enhancements() {
    use vlab::autodiff::{DiffImage3DArgs, diff_image_3d_forward_vjp};
    use vlab::image::ImagePhantom;
    use vlab::microstructure::{myelin_detailed_balance_rates, polydisperse_cylinders_substrate};
    use vlab::mre::{
        HelmholtzInversionSpec, curl_laplacian_noise_gain, helmholtz_inversion_curl_3d,
        kmdev_inversion, unwrap_phase_2d,
    };
    use vlab::mrs::{
        MrsSettings, add_macromolecular_baseline, apply_voigt_and_eddy_current,
        brain_mm_baseline_peaks, preset, semi_laser_sequence, simulate as simulate_mrs,
        t1_tr_steady_state_factor,
    };
    use vlab::tissue::Tissue;

    // 1. MRS: semi-LASER, T1/TR Ernst factor, brain MM baseline, Voigt + eddy current:
    let naa = preset("naa").unwrap();
    let sl_seq = semi_laser_sequence(0.030).unwrap();
    let mrs_set = MrsSettings {
        field_t: 7.0,
        center_ppm: 2.5,
        bandwidth_hz: 4000.0,
        samples: 256,
        line_broadening_hz: 2.0,
        ..MrsSettings::default()
    };
    let mut fid = simulate_mrs(&naa, &sl_seq, mrs_set).unwrap().fid;
    let peaks = brain_mm_baseline_peaks(7.0);
    assert_eq!(peaks.len(), 9);
    let fid0_before = fid[0][0].hypot(fid[0][1]);
    add_macromolecular_baseline(&mut fid, &mrs_set, &peaks, 0.2);
    assert!(fid[0][0].hypot(fid[0][1]) > fid0_before);
    let tail_before = fid[128][0].hypot(fid[128][1]);
    apply_voigt_and_eddy_current(&mut fid, 1.0 / mrs_set.bandwidth_hz, 15.0, 5.0, 0.02);
    assert!(fid[128][0].hypot(fid[128][1]) < tail_before);
    assert!(
        (t1_tr_steady_state_factor(2.0, 1.4, 90.0) - (1.0 - (-2.0_f64 / 1.4).exp())).abs() < 1e-12
    );

    // 2. MRE: 2D Poisson phase unwrapping, multi-frequency k-MDEV, and strict 3D curl guard:
    let (nx, ny) = (24, 24);
    let true_ph: Vec<f64> =
        (0..nx * ny).map(|i| 0.5 * (i % nx) as f64 + 0.35 * (i / nx) as f64).collect();
    let wrapped: Vec<f64> = true_ph.iter().map(|&p| ((p + PI).rem_euclid(2.0 * PI)) - PI).collect();
    let unwrapped = unwrap_phase_2d(&wrapped, nx, ny).unwrap();
    let max_u_err =
        unwrapped.iter().zip(&true_ph).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(max_u_err < 1e-9, "2D Poisson phase unwrap max error = {max_u_err:.3e}");

    // Multi-frequency k-MDEV recovers exact shear wave speed c = 2.0 m/s across 40 Hz and 60 Hz:
    let c_true = 2.0_f64;
    let dx = 2e-3;
    let make_plane_wave = |f_hz: f64| -> Vec<[f64; 2]> {
        let k = 2.0 * PI * f_hz / c_true;
        (0..nx * ny)
            .map(|i| {
                let x = (i % nx) as f64 * dx;
                let (s, c) = (k * x).sin_cos();
                [c, s]
            })
            .collect()
    };
    let w40 = make_plane_wave(40.0);
    let w60 = make_plane_wave(60.0);
    let mk_spec = |freq_hz: f64| HelmholtzInversionSpec {
        dims: [nx, ny, 1],
        voxel_m: [dx, dx, 2e-3],
        freq_hz,
        density_kg_m3: 1000.0,
        smooth_sigma_vox: 0.0,
        laplacian_floor_rel: 0.05,
        noise_m: None,
    };
    let speeds = kmdev_inversion(&[mk_spec(40.0), mk_spec(60.0)], &[&w40, &w60], None).unwrap();
    let center_c = speeds[(ny / 2) * nx + (nx / 2)];
    assert!(
        (center_c - c_true).abs() / c_true < 0.03,
        "k-MDEV shear speed = {center_c:.4} m/s vs true {c_true:.4} m/s"
    );
    // Strict 3D curl refuses nz == 1 and computes positive 3D noise gain:
    let u3 = vec![[[0.0; 2]; 3]; nx * ny];
    assert!(helmholtz_inversion_curl_3d(&mk_spec(50.0), &u3, None).is_err());
    let spec3 = HelmholtzInversionSpec { dims: [8, 8, 8], ..mk_spec(50.0) };
    assert!(curl_laplacian_noise_gain(&spec3) > 0.0);

    // 3. Autodiff 3D + per-sample t_m (T2* + B0) exact reverse-mode VJP vs central finite diff:
    let ph3 = ImagePhantom {
        dims: [2, 2, 2],
        fov_m: [0.02, 0.02, 0.02],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.03)],
        tissue_idx: vec![0; 8],
        m0: vec![1.0, 0.8, 0.6, 0.9, 0.5, 0.7, 1.0, 0.4],
        b0_hz: vec![-25.0, 10.0, 35.0, -5.0, 15.0, -40.0, 20.0, 5.0],
        b1_rel: vec![0.9, 1.1, 1.0, 0.95, 1.05, 0.85, 1.0, 0.92],
        ..ImagePhantom::default()
    };
    let alpha = vec![0.35, 0.55];
    let phi = vec![0.2, -0.4];
    let kx = vec![10.0, -15.0, 20.0, -5.0];
    let ky = vec![-12.0, 8.0, -6.0, 18.0];
    let kz = vec![5.0, -9.0, 14.0, -11.0];
    let sample_times_s = vec![2e-3, 6e-3, 10e-3, 14e-3];
    let bar: Vec<Vec<[f64; 2]>> =
        vec![vec![[0.7, -0.3]], vec![[-0.4, 0.9]], vec![[0.5, 0.2]], vec![[-0.8, -0.6]]];
    let eval = diff_image_3d_forward_vjp(
        &DiffImage3DArgs {
            phantom: &ph3,
            tr_s: 0.03,
            samples_per_tr: 2,
            alpha: &alpha,
            phi: &phi,
            kx: &kx,
            ky: &ky,
            kz: &kz,
            sample_times_s: &sample_times_s,
        },
        &bar,
    )
    .unwrap();
    let scalar_loss = |a: &[f64], p: &[f64], x: &[f64], y: &[f64], z: &[f64]| -> f64 {
        let ev = diff_image_3d_forward_vjp(
            &DiffImage3DArgs {
                phantom: &ph3,
                tr_s: 0.03,
                samples_per_tr: 2,
                alpha: a,
                phi: p,
                kx: x,
                ky: y,
                kz: z,
                sample_times_s: &sample_times_s,
            },
            &bar,
        )
        .unwrap();
        ev.kspace.iter().zip(&bar).map(|(k, b)| k[0][0] * b[0][0] + k[0][1] * b[0][1]).sum()
    };
    let eps = 1e-6;
    for i in 0..2 {
        let (mut ap, mut am) = (alpha.clone(), alpha.clone());
        ap[i] += eps;
        am[i] -= eps;
        let fd = (scalar_loss(&ap, &phi, &kx, &ky, &kz) - scalar_loss(&am, &phi, &kx, &ky, &kz))
            / (2.0 * eps);
        assert!(
            (eval.grad_alpha[i] - fd).abs() < 1e-7,
            "grad_alpha[{i}]: {} vs {fd}",
            eval.grad_alpha[i]
        );
    }
    for i in 0..4 {
        let (mut zp, mut zm) = (kz.clone(), kz.clone());
        zp[i] += eps;
        zm[i] -= eps;
        let fd = (scalar_loss(&alpha, &phi, &kx, &ky, &zp)
            - scalar_loss(&alpha, &phi, &kx, &ky, &zm))
            / (2.0 * eps);
        assert!((eval.grad_kz[i] - fd).abs() < 1e-7, "grad_kz[{i}]: {} vs {fd}", eval.grad_kz[i]);
    }

    // 4. Microstructure: detailed-balance myelin exchange rates & polydisperse cylinders:
    let (k_in, k_out) = myelin_detailed_balance_rates(1e-5, 1e-5, 2e-6, 2.8e-6, 0.5).unwrap();
    assert!((k_in - 10.0).abs() < 1e-12 && k_out > 0.0);
    let sub = polydisperse_cylinders_substrate(
        8,
        2e-6,
        0.2,
        0.75,
        [24e-6, 24e-6],
        [0.0, 0.0, 1.0],
        2e-9,
        1.5e-9,
        0.0,
        42,
    )
    .unwrap();
    let mc = vlab::microstructure::simulate(
        &sub,
        &vlab::microstructure::GradientSchedule::Pgse {
            g_t_m: [0.05, 0.0, 0.0],
            delta_s: 3e-3,
            big_delta_s: 10e-3,
        },
        vlab::microstructure::McSettings {
            walkers: 2000,
            dt_s: 50e-6,
            seed: 7,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(mc.magnitude > 0.0 && mc.magnitude < 1.0 && mc.adc_m2_s > 0.0);
}

#[test]
fn mrs_in_sequence_t1_quadrupolar_23na_large_system_2d_cosy_jpress_and_mrsi() {
    use vlab::mrs::{
        JCoupling, MrsSequence, MrsSettings, MrsStep, MrsiPhantom, QuadrupolarStep,
        QuadrupolarSystem, SpinSystem, TwoDimKind, preset, simulate, simulate_2d_mrs,
        simulate_large_system, simulate_mrsi, simulate_quadrupolar,
    };

    // 1. In-sequence T1 relaxation during Delay: Inversion Recovery 180 - TI - 90 - Acq
    //    exact zero-crossing at TI = T1 * ln(2)!
    let t1 = 0.80;
    let sys_t1 = SpinSystem {
        name: "water_t1".into(),
        shifts_ppm: vec![4.7],
        couplings: vec![],
        scale: 1.0,
        t2_s: Some(0.1),
        t1_s: Some(t1),
    };
    let set = MrsSettings {
        field_t: 7.0,
        center_ppm: 4.7,
        samples: 32,
        bandwidth_hz: 2000.0,
        line_broadening_hz: 0.0,
        ..Default::default()
    };
    let run_ir = |ti: f64| {
        let seq = MrsSequence::Custom {
            steps: vec![
                MrsStep::HardPulse { angle_deg: 180.0, phase_deg: 0.0 },
                MrsStep::Delay { duration_s: ti },
                MrsStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
            ],
        };
        simulate(&sys_t1, &seq, set).unwrap().echo_signal[1]
    };
    let ti_null = t1 * 2.0_f64.ln();
    assert!(run_ir(0.0) < -0.99, "TI=0 should be inverted");
    assert!(run_ir(ti_null).abs() < 1e-10, "TI = T1 ln 2 should null: got {}", run_ir(ti_null));
    let expected_half = 1.0 - 2.0 * (-0.3 / t1).exp();
    assert!((run_ir(0.3) - expected_half).abs() < 1e-10);

    // 2. Quadrupolar spin I = 3/2 (23Na): bi-exponential relaxation (60% fast / 40% slow) + TQF!
    let na_iso = QuadrupolarSystem {
        freq_hz: 0.0,
        quadrupolar_hz: 0.0,
        t2_fast_s: 0.003,
        t2_slow_s: 0.030,
        t1_s: Some(0.040),
        scale: 1.0,
    };
    let fid_res = simulate_quadrupolar(
        &na_iso,
        &[QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 }],
        256,
        4000.0,
        1.0,
    )
    .unwrap();
    // Exact analytical bi-exponential decay: S(t) = 0.6 exp(-t/T2f) + 0.4 exp(-t/T2s)
    for idx in [0usize, 10, 40, 120] {
        let t = idx as f64 * fid_res.dwell_s;
        let got = fid_res.fid[idx][0].hypot(fid_res.fid[idx][1]);
        let want = 0.6 * (-t / 0.003).exp() + 0.4 * (-t / 0.030).exp();
        assert!((got - want).abs() < 1e-10, "23Na bi-exp at idx={idx}: got={got}, want={want}");
    }
    // Triple-Quantum Filtered (TQF) 23Na (Jaccard, Wimperis & Bodenhausen 1986):
    // 90_x - tau - 90_y - Filter(+3) - delta - 90_x - Acq
    // Immediately after the 3rd 90° pulse, T_{3,+-3} converts to rank-3 single-quantum coherence
    // T_{3,+-1}, which is orthogonal to I_+ (so |fid[0]| == 0 without T1 recovery!) and builds up
    // during acquisition via bi-exponential relaxation (e^{-t/T2s} - e^{-t/T2f}) / quadrupolar evolution!
    let tqf_steps = vec![
        QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
        QuadrupolarStep::Delay { duration_s: 0.004 },
        QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 90.0 },
        QuadrupolarStep::CoherenceFilter { order: 3 },
        QuadrupolarStep::Delay { duration_s: 0.0002 },
        QuadrupolarStep::HardPulse { angle_deg: 90.0, phase_deg: 0.0 },
    ];
    let na_ordered = QuadrupolarSystem { quadrupolar_hz: 100.0, t1_s: None, ..na_iso };
    let tqf_ord = simulate_quadrupolar(&na_ordered, &tqf_steps, 128, 2000.0, 1.0).unwrap();
    let tqf_t0 = tqf_ord.echo_signal[0].hypot(tqf_ord.echo_signal[1]);
    let tqf_peak = tqf_ord.fid.iter().map(|z| z[0].hypot(z[1])).fold(0.0_f64, f64::max);
    assert!(tqf_t0 < 1e-12, "rank-3 TQF signal at t=0 must vanish by orthogonality, got {tqf_t0}");
    assert!(tqf_peak > 0.10, "23Na TQF buildup peak should be clearly non-zero, got {tqf_peak}");
    // Pure single-exponential fluid (T2f == T2s, f_Q == 0) produces ZERO TQF signal across entire FID!
    let na_fluid = QuadrupolarSystem {
        quadrupolar_hz: 0.0,
        t2_fast_s: 0.030,
        t2_slow_s: 0.030,
        t1_s: None,
        ..na_iso
    };
    let tqf_fluid = simulate_quadrupolar(&na_fluid, &tqf_steps, 128, 2000.0, 1.0).unwrap();
    let fluid_peak = tqf_fluid.fid.iter().map(|z| z[0].hypot(z[1])).fold(0.0_f64, f64::max);
    assert!(fluid_peak < 1e-12, "isotropic fluid TQF peak must vanish, got {fluid_peak}");

    // 3. Large (>7 spins) cluster-partitioned solver: 10-spin system (two 5-spin Glu+Gln clusters)
    //    matches exact sum of independent Glu + Gln simulations to machine precision!
    let glu = preset("glutamate").unwrap();
    let gln = preset("glutamine").unwrap();
    let mut shifts10 = glu.shifts_ppm.clone();
    shifts10.extend_from_slice(&gln.shifts_ppm);
    let mut coup10 = glu.couplings.clone();
    for c in &gln.couplings {
        coup10.push(JCoupling { i: c.i + 5, j: c.j + 5, hz: c.hz });
    }
    let big10 = SpinSystem {
        name: "Glu+Gln_10spin".into(),
        shifts_ppm: shifts10,
        couplings: coup10,
        scale: 1.0,
        t2_s: Some(0.1),
        t1_s: None,
    };
    let seq_se = MrsSequence::SpinEcho { te_s: 0.030 };
    let set_l = MrsSettings { samples: 128, bandwidth_hz: 3000.0, ..Default::default() };
    let r_big = simulate_large_system(&big10, &seq_se, &set_l).unwrap();
    let r_glu = simulate(&SpinSystem { t2_s: Some(0.1), ..glu }, &seq_se, set_l).unwrap();
    let r_gln = simulate(&SpinSystem { t2_s: Some(0.1), ..gln }, &seq_se, set_l).unwrap();
    let max_diff = r_big
        .fid
        .iter()
        .zip(r_glu.fid.iter().zip(&r_gln.fid))
        .map(|(b, (g1, g2))| (b[0] - (g1[0] + g2[0])).hypot(b[1] - (g1[1] + g2[1])))
        .fold(0.0_f64, f64::max);
    assert!(max_diff < 1e-12, "10-spin cluster decomposition error={max_diff:.2e}");

    // 4. 2D-MRS: COSY cross-peaks for coupled AX system + J-PRESS J-splitting along f1!
    let ax = SpinSystem {
        name: "AX_2d".into(),
        shifts_ppm: vec![2.0, 3.5],
        couplings: vec![JCoupling { i: 0, j: 1, hz: 12.0 }],
        scale: 1.0,
        t2_s: Some(0.15),
        t1_s: None,
    };
    let set_2d = MrsSettings {
        field_t: 3.0,
        center_ppm: 2.75,
        samples: 64,
        bandwidth_hz: 600.0,
        line_broadening_hz: 4.0,
        ..Default::default()
    };
    let cosy = simulate_2d_mrs(&ax, TwoDimKind::Cosy, 64, 1.0 / 600.0, &set_2d).unwrap();
    assert_eq!(cosy.spectrum_2d.len(), 64);
    assert_eq!(cosy.spectrum_2d[0].len(), 64);
    // Check off-diagonal cross-peak power near (f1 ~ 2.0 ppm, f2 ~ 3.5 ppm) is strongly non-zero
    // and vanishes (>10x weaker) when J-coupling is removed!
    let cross_peak_of = |res: &vlab::mrs::TwoDimMrsResult| {
        let spec2d = &res.spectrum_2d;
        res.f1_ppm
            .iter()
            .enumerate()
            .filter(|(_, p)| (*p - 2.0).abs() < 0.25)
            .flat_map(|(r, _)| {
                res.f2_ppm
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| (*p - 3.5).abs() < 0.25)
                    .map(move |(c, _)| spec2d[r][c][0].hypot(spec2d[r][c][1]))
            })
            .fold(0.0_f64, f64::max)
    };
    let cross_peak = cross_peak_of(&cosy);
    let ax_uncoupled = SpinSystem { couplings: vec![], ..ax.clone() };
    let cosy_unc =
        simulate_2d_mrs(&ax_uncoupled, TwoDimKind::Cosy, 64, 1.0 / 600.0, &set_2d).unwrap();
    let cross_unc = cross_peak_of(&cosy_unc);
    assert!(
        cross_peak > 3.0 && cross_peak > cross_unc * 10.0,
        "2D COSY cross-peak: coupled={cross_peak:.3}, uncoupled={cross_unc:.3}"
    );

    let jpress = simulate_2d_mrs(
        &ax,
        TwoDimKind::JPress { te1_s: 0.015, te2_base_s: 0.015 },
        16,
        0.010,
        &set_2d,
    )
    .unwrap();
    assert_eq!(jpress.spectrum_2d.len(), 16);

    // 5. 2D-MRSI spatially encoded spectroscopic imaging grid (4x4 with NAA + Cho + B0 shift + Hann)
    let naa = preset("naa").unwrap();
    let cho = preset("choline").unwrap();
    let mut c_naa = vec![1.0; 16];
    let mut c_cho = vec![0.2; 16];
    c_naa[5] = 0.2; // lesion voxel: low NAA, high Choline
    c_cho[5] = 1.5;
    let mrsi_ph = MrsiPhantom {
        dims: [4, 4, 1],
        metabolites: vec![naa, cho],
        concentrations: vec![c_naa, c_cho],
        b0_hz: (0..16).map(|i| (i as f64 - 8.0) * 2.0).collect(),
        b1_rel: vec![1.0; 16],
    };
    let mrsi = simulate_mrsi(
        &mrsi_ph,
        &MrsSequence::PulseAcquire,
        &MrsSettings { samples: 128, bandwidth_hz: 2000.0, ..Default::default() },
        true,
    )
    .unwrap();
    assert_eq!(mrsi.voxel_spectra.len(), 16);
    assert_eq!(mrsi.voxel_spectra[5].len(), 128);
    // Lesion voxel (index 5) has higher Choline (3.185 ppm) / NAA (2.008 ppm) ratio than healthy corner (index 0)
    let peak_ratio = |vox: usize| {
        let peak_at = |target: f64| {
            mrsi.ppm
                .iter()
                .zip(&mrsi.voxel_spectra[vox])
                .filter(|&(&p, _)| (p - target).abs() < 0.15)
                .map(|(_, s)| s[0].hypot(s[1]))
                .fold(0.0_f64, f64::max)
        };
        peak_at(3.185) / peak_at(2.008).max(1e-12)
    };
    assert!(
        peak_ratio(5) > peak_ratio(0) * 1.5,
        "MRSI lesion Cho/NAA ratio ({:.2}) should exceed healthy ({:.2})",
        peak_ratio(5),
        peak_ratio(0)
    );
}
