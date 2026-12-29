//! Test group B: the safety module. The sequences are built in memory; the reader has its own
//! tests in `tests/it/seq.rs` and were compared with PyPulseq.

use proptest::prelude::*;
use vlab::{
    pulse::{self, Rf},
    safety::{
        self, Coil, Energy, Scanner, Verdict,
        nerves::{Axis, GradientSystem, stimulation},
    },
    seq::{Block, RfEvent, RfUse, Sequence, Waveform},
};

const UT: f64 = 1e-6;

/// One cycle from (block duration, optional B1 of a block pulse that fills the block).
fn sequence(parts: &[(f64, Option<f64>)]) -> Sequence {
    let mut rf = Vec::new();
    let blocks = parts
        .iter()
        .map(|&(duration, b1)| Block {
            duration,
            rf: b1.map(|b| {
                let rf_event = Rf { dt: duration, b1: vec![(b, 0.0)] };
                rf.push(RfEvent {
                    delay: 0.0,
                    rf: rf_event,
                    center: None,
                    freq: 0.0,
                    use_: RfUse::Other,
                });
                rf.len() - 1
            }),
            gradients: [None; 3],
            adc: None,
        })
        .collect();
    Sequence {
        version: (1, 5, 0),
        blocks,
        rf_numbers: (1..=rf.len()).collect(),
        rf,
        ..Sequence::default()
    }
}

fn with_gradient(wave: Waveform, duration: f64) -> Sequence {
    let mut s = sequence(&[(duration, None)]);
    s.gradients.push(wave);
    s.blocks[0].gradients[1] = Some(0);
    s
}

fn coil() -> Coil {
    Coil { sar_factor: Some(2.5), transmit_channels: Some(1), ..Coil::default() }
}

fn verdict(s: &Sequence) -> Verdict {
    safety::check(s, &coil()).verdict
}

#[test]
fn double_b1_gives_four_times_the_energy() {
    for p in pulse::NAMED {
        let one = p.pulse(p.nominal_peak).energy();
        assert_eq!(p.pulse(p.nominal_peak).scaled(2.0).energy(), 4.0 * one, "{}", p.name);
    }
}

#[test]
fn two_energy_sums_agree() {
    let s = sequence(&[(0.01, Some(7.0 * UT)), (0.3, None), (0.002, Some(19.0 * UT)), (1.0, None)]);
    let (a, b) = (Energy::new(&s).per_cycle(), safety::energy_per_event(&s));
    assert!((a / b - 1.0).abs() < 1e-12);
    assert!((b - (0.01 * 49.0 + 0.002 * 361.0) * UT * UT).abs() < 1e-24);
}

/// The outcome flips at the limit itself. 2.0 and 4.0 W/kg at 2.5 W/kg per uT^2 are B1+rms
/// values of 0.894 and 1.265 uT.
#[test]
fn outcome_flips_at_each_sar_limit() {
    let long = (2.0_f64 / 2.5).sqrt() * UT;
    assert_eq!(verdict(&sequence(&[(1.0, Some(0.999 * long))])), Verdict::NotRejected);
    assert_eq!(verdict(&sequence(&[(1.0, Some(1.001 * long))])), Verdict::Rejected);

    // Ten seconds of RF per 400 s: only the short window can be too high.
    let short = (4.0_f64 / 2.5).sqrt() * UT;
    let burst = |b1| sequence(&[(10.0, Some(b1)), (390.0, None)]);
    assert_eq!(verdict(&burst(0.999 * short)), Verdict::NotRejected);
    let report = safety::check(&burst(1.001 * short), &coil());
    assert_eq!(report.verdict, Verdict::Rejected);
    assert_eq!(report.reasons.len(), 1);
    assert!(report.reasons[0].contains("window of 10 s"));
    assert!(report.windows[1].sar_head_w_per_kg.unwrap() < 0.2);
}

#[test]
fn a_window_may_cross_the_cycle_boundary() {
    // Five seconds at the end and five at the start: too much only when taken together.
    let b1 = Some(1.5 * UT);
    let split = sequence(&[(5.0, b1), (390.0, None), (5.0, b1)]);
    let apart = sequence(&[(5.0, b1), (195.0, None), (5.0, b1), (195.0, None)]);
    assert_eq!(verdict(&split), Verdict::Rejected);
    assert_eq!(verdict(&apart), Verdict::NotRejected);
}

#[test]
fn window_longer_than_the_cycle() {
    // A cycle of 7 s with 1 s of RF: a window of 10 s holds at most 2 s of RF.
    let e = Energy::new(&sequence(&[(1.0, Some(UT)), (6.0, None)]));
    assert!((e.max_window(10.0) / (UT * UT) - 2.0).abs() < 1e-9);
    assert!((e.max_window(7.0) / (UT * UT) - 1.0).abs() < 1e-9);
    assert!((e.max_window(0.5) / (UT * UT) - 0.5).abs() < 1e-9);
}

#[test]
fn peak_limit() {
    let s = |b1| sequence(&[(0.001, Some(b1)), (5.0, None)]);
    assert_eq!(verdict(&s(20.0 * UT)), Verdict::NotRejected);
    assert_eq!(verdict(&s(20.01 * UT)), Verdict::Rejected);
}

#[test]
fn gradient_limits() {
    let trapezoid = |g: f64, rise: f64| vec![(0.0, 0.0), (rise, g), (0.01, g), (0.01 + rise, 0.0)];
    let v = |g, rise| verdict(&with_gradient(trapezoid(g, rise), 0.02));
    assert_eq!(v(0.040, 1e-3), Verdict::NotRejected);
    assert_eq!(v(0.0401, 1e-3), Verdict::Rejected);
    assert_eq!(v(0.020, 0.020 / 199.0), Verdict::NotRejected);
    assert_eq!(v(0.020, 0.020 / 201.0), Verdict::Rejected);
}

#[test]
fn a_gradient_jump_is_rejected() {
    // Stops at 10 mT/m when the block ends, and the next block is empty.
    let mut s = with_gradient(vec![(0.0, 0.0), (0.001, 0.01)], 0.001);
    s.blocks.push(Block { duration: 0.01, rf: None, gradients: [None; 3], adc: None });
    let report = safety::check(&s, &coil());
    assert_eq!(report.verdict, Verdict::Rejected);
    assert!(report.slew_max_t_per_m_per_s.is_infinite());
    // The same at the boundary between two cycles.
    assert_eq!(verdict(&with_gradient(vec![(0.0, 0.0), (0.001, 0.01)], 0.001)), Verdict::Rejected);
    // The same after a delay.
    assert_eq!(verdict(&with_gradient(vec![(0.001, 0.01), (0.002, 0.0)], 0.01)), Verdict::Rejected);
}

#[test]
fn a_short_cycle_in_a_long_window() {
    // A cycle of 5 ms with 1 ms of RF: 360 s hold exactly 72000 of them.
    let e = Energy::new(&sequence(&[(0.001, Some(UT)), (0.004, None)]));
    let whole = 72_000.0 * e.per_cycle();
    assert!((e.max_window(360.0) / whole - 1.0).abs() < 1e-12);
    // Half a millisecond more holds that much more RF.
    let more = e.max_window(360.0005) / whole - 1.0;
    assert!((more * 72_000.0 - 0.5).abs() < 1e-6, "{more}");
}

#[test]
fn energy_that_is_no_number_is_never_cleared() {
    // `f64::max` passes over a NaN, so this used to count as no RF at all.
    for s in [sequence(&[(0.001, Some(f64::NAN)), (1.0, None)]), sequence(&[(0.0, None)])] {
        let report = safety::check(&s, &coil());
        assert_eq!(report.verdict, Verdict::NotAssessed);
        assert!(report.reasons[0].contains("not a valid number"), "{:?}", report.reasons);
    }
    let broken = with_gradient(vec![(0.0, 0.0), (0.001, f64::NAN), (0.002, 0.0)], 0.01);
    assert_eq!(verdict(&broken), Verdict::Rejected);
}

#[test]
fn margins_tell_how_far_each_limit_is() {
    let ratio = |r: &safety::Report, name: &str| {
        r.margins.iter().find(|m| m.limit == name).expect("a margin").ratio
    };
    // 10 uT all the time: 100 uT^2 times 2.5 is 250 W/kg.
    let r = safety::check(&sequence(&[(1.0, Some(10.0 * UT))]), &coil());
    assert!((ratio(&r, "b1_peak").unwrap() - 0.5).abs() < 1e-12);
    assert!((ratio(&r, "sar_head_10s").unwrap() - 62.5).abs() < 1e-9);
    assert!((ratio(&r, "sar_head_360s").unwrap() - 125.0).abs() < 1e-9);
    let r = safety::check(&sequence(&[(1.0, Some(UT))]), &Coil::default());
    assert_eq!(ratio(&r, "sar_head_10s"), None);

    let r = safety::check(
        &with_gradient(vec![(0.0, 0.0), (1e-4, 0.03), (0.01, 0.03), (0.02, 0.0)], 0.02),
        &coil(),
    );
    assert!((ratio(&r, "gradient").unwrap() - 0.75).abs() < 1e-12 && !r.gradient_jump);
    assert!((ratio(&r, "slew").unwrap() - 1.5).abs() < 1e-12);
    let r = safety::check(&with_gradient(vec![(0.0, 0.01), (0.01, 0.01)], 0.01), &coil());
    assert!(r.gradient_jump && ratio(&r, "slew") == Some(f64::INFINITY));
}

#[test]
fn three_gradients_together() {
    // x and y rise at different times; z turns around while the others stand still.
    let mut s = sequence(&[(0.01, None)]);
    s.gradients = vec![
        vec![(0.0, 0.0), (0.001, 0.03), (0.009, 0.03), (0.01, 0.0)],
        vec![(0.001, 0.0), (0.002, 0.04), (0.005, 0.04), (0.006, 0.0)],
        vec![(0.0, 0.0), (0.0005, 0.02), (0.001, 0.0), (0.0035, 0.0), (0.004, 0.012)],
    ];
    s.gradients[2].push((0.01, 0.0));
    s.blocks[0].gradients = [Some(0), Some(1), Some(2)];
    let r = safety::check(&s, &coil());
    let norm = (0.03_f64.powi(2) + 0.04_f64.powi(2) + 0.012_f64.powi(2)).sqrt() * 1e3;
    assert!((r.gradient_norm_max_mt_per_m - norm).abs() < 1e-9, "{r:?}");
    // 30 T/m/s along x with 40 along z.
    assert!((r.slew_norm_max_t_per_m_per_s - 50.0).abs() < 1e-9, "{r:?}");
    assert!((r.gradient_max_mt_per_m - 40.0).abs() < 1e-9);
    assert!((r.slew_max_t_per_m_per_s - 40.0).abs() < 1e-9);
}

#[test]
fn joint_screen_checks_coincident_vectors_and_never_relaxes_the_base_verdict() {
    let triangle =
        |a: f64, start: f64, dt: f64| vec![(start, 0.0), (start + dt, a), (start + 2.0 * dt, 0.0)];
    let mut s = sequence(&[(0.01, None)]);
    s.blocks[0].gradients = [Some(0), Some(1), Some(2)];
    for (a, dt, ratio, expected) in [
        (0.03, 0.001, "gradient_norm", 0.03 * 3.0_f64.sqrt() / 0.04),
        (0.02, 0.0001, "slew_norm", 3.0_f64.sqrt()),
    ] {
        s.gradients = vec![triangle(a, 0.0, dt), triangle(-a, 0.0, dt), triangle(a, 0.0, dt)];
        assert_eq!(verdict(&s), Verdict::NotRejected);
        let report = safety::check_joint(&s, &coil());
        assert_eq!(report.verdict, Verdict::Rejected);
        let value = report.margins.iter().find(|m| m.limit == ratio).unwrap().ratio.unwrap();
        assert!((value - expected).abs() < 1e-12);
        s.gradients = (0..3).map(|i| triangle(a, i as f64 * 0.003, dt)).collect();
        assert_eq!(safety::check_joint(&s, &coil()).verdict, Verdict::NotRejected);
        assert_eq!(safety::check_joint(&s, &Coil::default()).verdict, Verdict::NotAssessed);
    }
    let jump = with_gradient(vec![(0.0, 0.02), (0.01, 0.0)], 0.01);
    let report = safety::check_joint(&jump, &coil());
    assert!(report.gradient_jump);
    assert_eq!(report.verdict, Verdict::Rejected);
    assert!(report.slew_norm_max_t_per_m_per_s.is_infinite());
}

#[test]
fn unknown_is_never_cleared() {
    let s = sequence(&[(0.001, Some(UT)), (1.0, None)]);
    assert_eq!(verdict(&s), Verdict::NotRejected);
    let cases = [
        Coil { sar_factor: None, ..coil() },
        Coil { sar_factor: Some(0.09), ..coil() },
        Coil { sar_factor: Some(f64::NAN), ..coil() },
        Coil { transmit_channels: None, ..coil() },
        Coil { transmit_channels: Some(8), ..coil() },
    ];
    for c in cases {
        let report = safety::check(&s, &c);
        assert_eq!(report.verdict, Verdict::NotAssessed, "{c:?}");
        assert!(!report.reasons.is_empty());
    }
    let mut shims = s;
    shims.parallel_transmit = true;
    assert_eq!(verdict(&shims), Verdict::NotAssessed);
}

/// Higher is less favourable.
fn severity(v: Verdict) -> u8 {
    match v {
        Verdict::NotRejected => 0,
        Verdict::NotAssessed => 1,
        Verdict::Rejected => 2,
    }
}

proptest! {
    #[test]
    fn a_stronger_pulse_is_never_judged_more_favourably(
        parts in prop::collection::vec((0.001..3.0_f64, prop::option::of(0.0..4.0_f64)), 1..30),
        which in 0..30_usize,
        gain in 1.0..3.0_f64,
        factor in prop::option::of(2.0..4.0_f64),
    ) {
        let parts: Vec<_> = parts.iter().map(|&(d, b)| (d, b.map(|b| b * UT))).collect();
        let mut stronger = parts.clone();
        let i = which % parts.len();
        stronger[i].1 = stronger[i].1.map(|b| b * gain);
        let c = Coil { sar_factor: factor, ..coil() };
        let (a, b) = (sequence(&parts), sequence(&stronger));
        let (ra, rb) = (safety::check(&a, &c), safety::check(&b, &c));
        prop_assert!(severity(rb.verdict) >= severity(ra.verdict));
        for (x, y) in ra.windows.iter().zip(&rb.windows) {
            prop_assert!(y.b1_rms_ut >= x.b1_rms_ut * (1.0 - 1e-9));
        }
    }

    /// The exact window search against a brute-force search on a grid.
    #[test]
    fn window_search_is_exact(
        parts in prop::collection::vec((1..20_u32, prop::option::of(0.1..4.0_f64)), 1..12),
        length in 1..60_u32,
    ) {
        // Everything lies on a grid of 0.1 s, so the best window starts on that grid too.
        let on_grid: Vec<_> = parts.iter().map(|&(d, b)| (f64::from(d) / 10.0, b)).collect();
        let power: Vec<f64> = parts
            .iter()
            .flat_map(|&(d, b)| vec![b.map_or(0.0, |b| b * b); d as usize])
            .collect();
        let brute = (0..power.len())
            .map(|s| (0..length as usize).map(|j| power[(s + j) % power.len()]).sum::<f64>() * 0.1)
            .fold(0.0, f64::max);
        let exact = Energy::new(&sequence(&on_grid)).max_window(f64::from(length) / 10.0);
        prop_assert!((exact - brute).abs() <= 1e-9 * brute.max(1e-9), "{exact} {brute}");
    }
}

// --- nerve stimulation ---

fn axis(slew_min: Option<f64>, chronaxie: Option<f64>) -> Axis {
    Axis { slew_min_t_per_m_per_s: slew_min, chronaxie_us: chronaxie, ..Axis::default() }
}

const SLEW_MIN: f64 = 60.0;
const CHRONAXIE: f64 = 360e-6;

fn system() -> GradientSystem {
    let a = axis(Some(SLEW_MIN), Some(CHRONAXIE * 1e6));
    GradientSystem {
        name: "test".into(),
        source: "test".into(),
        x: a,
        y: a,
        z: a,
        ..GradientSystem::default()
    }
}

/// The kernel of Schulte & Noeske, integrated over one ramp that ran from a to b.
fn ramp(t: f64, a: f64, b: f64, slew: f64) -> f64 {
    let c = CHRONAXIE;
    if t <= a {
        return 0.0;
    }
    slew / SLEW_MIN * (c / (c + t - b.min(t)) - c / (c + t - a))
}

/// A ramp of duration d reaches the threshold at G = SRmin (d + c), the linear law of the
/// measurements, whatever its sign.
#[test]
fn a_ramp_follows_the_linear_threshold_law() {
    for d in [25e-6, 200e-6, 1e-3, 20e-3] {
        let g = SLEW_MIN * (d + CHRONAXIE);
        for sign in [1.0, -1.0] {
            // The other end lies far away, so that the first ramp is alone.
            let s = with_gradient(vec![(0.0, 0.0), (d, sign * g), (2.0, 0.0)], 1000.0);
            let p = stimulation(&s, &system());
            assert!((p.axes[1].unwrap() - 1.0).abs() < 1e-4, "{d}: {p:?}");
            assert_eq!(p.axes[0], Some(0.0));
            assert!((p.time_s - d).abs() < 1e-9);
        }
    }
}

/// A trapezoid against the closed form at its corners, and twice as strong gives twice as much.
#[test]
fn a_trapezoid_follows_the_closed_form() {
    let (r, f, g) = (150e-6, 300e-6, 20e-3);
    let wave = |k: f64| vec![(0.0, 0.0), (r, k * g), (r + f, k * g), (2.0 * r + f, 0.0)];
    let at = |t: f64| ramp(t, 0.0, r, g / r) + ramp(t, r + f, 2.0 * r + f, -g / r);
    let highest = at(r).abs().max(at(2.0 * r + f).abs());
    let one = stimulation(&with_gradient(wave(1.0), 1000.0), &system()).combined.unwrap();
    assert!((one / highest - 1.0).abs() < 1e-4, "{one} against {highest}");
    let two = stimulation(&with_gradient(wave(-2.0), 1000.0), &system()).combined.unwrap();
    assert!((two / one - 2.0).abs() < 1e-12);
}

/// Repetition without end against a direct sum over many earlier cycles.
#[test]
fn a_repeated_cycle_adds_the_memory_of_the_cycles_before() {
    let (r, f, g) = (100e-6, 200e-6, 15e-3);
    let cycle = 2.0 * (2.0 * r + f);
    // Bipolar, so that each lobe is stimulated by the end of the one before.
    let corners = [0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0];
    let mut t = 0.0;
    let mut wave = vec![(0.0, 0.0)];
    for (step, level) in [r, f, r, r, f, r].into_iter().zip(&corners[1..]) {
        t += step;
        wave.push((t, level * g));
    }
    let direct = |time: f64| -> f64 {
        (0..4000)
            .map(|n| {
                let now = time + n as f64 * cycle;
                wave.windows(2)
                    .map(|w| ramp(now, w[0].0, w[1].0, (w[1].1 - w[0].1) / (w[1].0 - w[0].0)))
                    .sum::<f64>()
            })
            .sum()
    };
    let highest = wave.iter().map(|p| direct(p.0).abs()).fold(0.0, f64::max);
    let once: f64 = {
        let s = with_gradient(wave.clone(), 1000.0);
        stimulation(&s, &system()).combined.unwrap()
    };
    let repeated = stimulation(&with_gradient(wave, cycle), &system()).combined.unwrap();
    assert!((repeated / highest.max(once) - 1.0).abs() < 1e-3, "{repeated}, {highest}, {once}");
}

/// A gradient that stays on over the boundary of the cycle stimulates only when it first comes on.
#[test]
fn a_constant_gradient_does_not_stimulate_again() {
    let s = with_gradient(vec![(0.0, 10e-3), (1e-3, 10e-3)], 1e-3);
    let p = stimulation(&s, &system()).combined.unwrap();
    assert!((p - 10e-3 / (CHRONAXIE * SLEW_MIN)).abs() < 1e-4, "{p}");
}

/// Equal ramps on three axes add up as the root of three.
#[test]
fn axes_add_up_as_squares() {
    let mut s = with_gradient(vec![(0.0, 0.0), (2e-4, 20e-3), (4e-4, 0.0)], 1.0);
    let one = stimulation(&s, &system()).combined.unwrap();
    s.blocks[0].gradients = [Some(0); 3];
    let three = stimulation(&s, &system()).combined.unwrap();
    assert!((three / one - 3.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn an_unknown_threshold_is_not_assessed_and_a_high_one_rejected() {
    let s = with_gradient(vec![(0.0, 0.0), (2e-3, 5e-3), (4e-3, 0.0)], 1.0);
    let screen = |system: &GradientSystem, s: &Sequence| {
        let scanner = Scanner { gradients: Some(system), fields: None, ..Scanner::default() };
        safety::check_with(s, &coil(), &scanner).unwrap()
    };
    assert_eq!(screen(&system(), &s).verdict, Verdict::NotRejected);
    let mut partly = system();
    partly.x = axis(None, None); // not used by this sequence
    assert_eq!(screen(&partly, &s).verdict, Verdict::NotRejected);
    partly.y = axis(Some(60.0), None);
    let report = screen(&partly, &s);
    assert_eq!(report.verdict, Verdict::NotAssessed);
    assert_eq!(report.nerves.unwrap().combined, None);
    // Within 40 mT/m and 200 T/m/s, and yet above the threshold of the nerves.
    let steep = with_gradient(vec![(0.0, 0.0), (2e-4, 39e-3), (4e-4, 0.0)], 1.0);
    assert_eq!(verdict(&steep), Verdict::NotRejected);
    assert_eq!(screen(&system(), &steep).verdict, Verdict::Rejected);
}

/// The hardware limits of a system count per axis, in both directions.
#[test]
fn hardware_limits_come_per_axis() {
    let s = with_gradient(vec![(0.0, 0.0), (1e-3, 60e-3), (2e-3, 0.0)], 1.0);
    let mut strong = system();
    strong.y = axis(Some(1e4), Some(360.0));
    let screen = |system: &GradientSystem| {
        let scanner = Scanner { gradients: Some(system), fields: None, ..Scanner::default() };
        safety::check_with(&s, &coil(), &scanner).unwrap().verdict
    };
    assert_eq!(screen(&strong), Verdict::Rejected);
    strong.x.gradient_mt_per_m = Some(200.0);
    assert_eq!(screen(&strong), Verdict::Rejected);
    strong.y.gradient_mt_per_m = Some(200.0);
    assert_eq!(screen(&strong), Verdict::NotRejected);
}

#[test]
fn preclinical_coil_and_gradient_duty_cycle_and_rms_match_exact_formulas() {
    // 7T Bruker-style preclinical gradient (660 mT/m, 4570 T/m/s, RMS limit 200 mT/m, duty <= 0.5)
    // and volume RF coil (150 uT peak, 10 uT rms, 10% duty cycle).
    let pre_coil = Coil {
        name: "7T preclinical 72 mm volume".into(),
        source: "test".into(),
        transmit_channels: Some(1),
        preclinical: true,
        b1_peak_max_ut: Some(150.0),
        b1_rms_max_ut: Some(10.0),
        rf_duty_cycle_max: Some(0.10),
        ..Coil::default()
    };
    let ax = Axis {
        gradient_mt_per_m: Some(660.0),
        slew_t_per_m_per_s: Some(4570.0),
        gradient_rms_mt_per_m: Some(200.0),
        gradient_duty_cycle_max: Some(0.50),
        ..Axis::default()
    };
    let pre_grad = GradientSystem {
        name: "BGA-12S HP".into(),
        source: "test".into(),
        preclinical: true,
        x: ax,
        y: ax,
        z: ax,
        ..GradientSystem::default()
    };

    // Trapezoid: ramp r = 0.2 ms, flat f = 4.0 ms, ramp r = 0.2 ms at G = 500 mT/m in TR = 50 ms.
    // Exact RMS = G * sqrt((f + 2r/3) / TR).
    let (r, f, g, tr) = (2e-4, 4e-3, 0.5, 50e-3);
    let mut s = with_gradient(vec![(0.0, 0.0), (r, g), (r + f, g), (2.0 * r + f, 0.0)], tr);
    // Add an 80 uT, 0.5 ms hard RF pulse (above human 20 uT limit, well inside 150 uT preclinical).
    s.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt: 1e-5, b1: vec![(80e-6, 0.0); 50] },
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    s.blocks[0].rf = Some(0);

    // Human Nova screen rejects this preclinical sequence on both B1+ peak and gradient amplitude.
    assert_eq!(safety::check(&s, &coil()).verdict, Verdict::Rejected);

    let scanner = Scanner { gradients: Some(&pre_grad), fields: None, ..Scanner::default() };
    let rep = safety::check_with(&s, &pre_coil, &scanner).unwrap();
    assert_eq!(rep.verdict, Verdict::NotRejected, "reasons: {:?}", rep.reasons);
    assert!(rep.nerves.is_none());

    let duty = rep.duty.as_ref().expect("preclinical duty report present");
    let expected_rms_mt = g * 1e3 * ((f + 2.0 * r / 3.0) / tr).sqrt();
    assert!((duty.gradient_rms_mt_per_m[1] - expected_rms_mt).abs() < 1e-10);
    assert!((duty.gradient_duty_cycle[1] - (2.0 * r + f) / tr).abs() < 1e-12);
    assert!((duty.rf_duty_cycle - 5e-4 / tr).abs() < 1e-12);
    assert!((duty.b1_rms_cycle_ut - 80.0 * (5e-4 / tr).sqrt()).abs() < 1e-10);

    // Tightening RMS limit just below exact RMS must reject.
    let mut tight_grad = pre_grad.clone();
    tight_grad.y.gradient_rms_mt_per_m = Some(expected_rms_mt * 0.99);
    let rep_rms = safety::check_with(
        &s,
        &pre_coil,
        &Scanner { gradients: Some(&tight_grad), fields: None, ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_rms.verdict, Verdict::Rejected);
    assert!(rep_rms.reasons.iter().any(|m| m.contains("RMS gradient")));

    // Tightening RF duty cycle just below 1% must reject.
    let tight_coil = Coil { rf_duty_cycle_max: Some(0.005), ..pre_coil.clone() };
    let rep_rf = safety::check_with(&s, &tight_coil, &scanner).unwrap();
    assert_eq!(rep_rf.verdict, Verdict::Rejected);
    assert!(rep_rf.reasons.iter().any(|m| m.contains("RF duty cycle")));

    // Pulseq 6-digit rounding (1e-6 T/m step on a 660 mT/m gradient) must NOT trigger a false jump.
    let rounded =
        with_gradient(vec![(0.0, 1e-6), (r, 0.65), (r + f, 0.65), (2.0 * r + f, 1e-6)], tr);
    let rep_round = safety::check_with(&rounded, &pre_coil, &scanner).unwrap();
    assert!(!rep_round.gradient_jump, "rounding at 660 mT/m must not trigger gradient_jump");
}

#[test]
fn preclinical_limits_never_weaken_human_screen_and_reject_invalid_inputs() {
    // Low-energy 0.5 uT pulse (well below the 2 W/kg human SAR limit) so invalid coil overrides
    // yield NotAssessed rather than being masked by a SAR rejection.
    let s = sequence(&[(1.0, Some(0.5 * UT))]);

    // Human coil attempting to raise peak B1+ above 20 uT or SAR limit above 2 W/kg must never pass.
    let bad_human_b1 = Coil { b1_peak_max_ut: Some(100.0), ..coil() };
    assert_eq!(safety::check(&s, &bad_human_b1).verdict, Verdict::NotAssessed);
    let bad_human_sar = Coil { sar_head_limit_w_per_kg: Some(4.0), ..coil() };
    assert_eq!(safety::check(&s, &bad_human_sar).verdict, Verdict::NotAssessed);

    // Preclinical coil with NO RF/SAR bound at all must still be NotAssessed.
    let empty_pre = Coil { transmit_channels: Some(1), preclinical: true, ..Coil::default() };
    assert_eq!(safety::check(&s, &empty_pre).verdict, Verdict::NotAssessed);

    // NaN / non-positive / out-of-range limits must yield NotAssessed without panicking.
    for bad_coil in [
        Coil { b1_peak_max_ut: Some(f64::NAN), ..empty_pre.clone() },
        Coil { b1_peak_max_ut: Some(-10.0), b1_rms_max_ut: Some(10.0), ..empty_pre.clone() },
        Coil { b1_rms_max_ut: Some(0.0), ..empty_pre.clone() },
        Coil { rf_duty_cycle_max: Some(1.5), ..empty_pre.clone() },
        Coil { rf_duty_cycle_max: Some(f64::INFINITY), ..empty_pre.clone() },
    ] {
        assert_ne!(safety::check(&s, &bad_coil).verdict, Verdict::NotRejected);
    }

    // Concomitant reference scaling: 1.5 cm vs 8 cm radius scales peak Maxwell frequency by (1.5/8)^2.
    let gseq = with_gradient(vec![(0.0, 0.0), (1e-3, 0.3), (2e-3, 0.0)], 50e-3);
    let conc = vlab::hardware::concomitant::Concomitant::new(7.0, 0.5).unwrap();
    let base = safety::check(&gseq, &coil());
    let human_c = safety::extend_with_ref(
        base.clone(),
        &gseq,
        &coil(),
        None,
        None,
        Some((conc, safety::ConcomitantRef { radius_m: 0.08, voxel_m: 2e-3 })),
    )
    .unwrap();
    let rat_c = safety::extend_with_ref(
        base.clone(),
        &gseq,
        &coil(),
        None,
        None,
        Some((conc, safety::ConcomitantRef { radius_m: 0.015, voxel_m: 2e-4 })),
    )
    .unwrap();
    let ratio = rat_c.concomitant.unwrap().peak_freq_hz / human_c.concomitant.unwrap().peak_freq_hz;
    assert!((ratio - (0.015_f64 / 0.08).powi(2)).abs() < 1e-12);

    // Invalid concomitant reference returns Usage error without panicking.
    assert!(
        safety::extend_with_ref(
            base,
            &gseq,
            &coil(),
            None,
            None,
            Some((conc, safety::ConcomitantRef { radius_m: -0.01, voxel_m: 2e-4 })),
        )
        .is_err()
    );
}

/// Migrated from `test_check.py`: explicit joint 3-axis gradient/slew norm envelope.
#[test]
fn joint_gradient_envelope_checks_all_three_axes() {
    // 20 mT/m, 0.15 ms rise (133.3 T/m/s per axis -> sqrt(3) * 133.3 = 230.9 T/m/s > 200 T/m/s).
    let (r, f, g) = (1.5e-4, 1.0e-4, 0.02);
    let wave = vec![(0.0, 0.0), (r, g), (r + f, g), (2.0 * r + f, 0.0)];
    let mut s = sequence(&[(2.0 * r + f, None)]);
    s.gradients.push(wave);
    s.blocks[0].gradients = [Some(0), Some(0), Some(0)];

    let base = safety::check(&s, &coil());
    assert_eq!(base.verdict, Verdict::NotRejected);
    assert!(!base.margins.iter().any(|m| m.limit == "slew_norm"));

    let joint = safety::check_joint(&s, &coil());
    assert_eq!(joint.verdict, Verdict::Rejected);
    let margin =
        |name: &str| joint.margins.iter().find(|m| m.limit == name).and_then(|m| m.ratio).unwrap();
    assert!(margin("slew") < 1.0 && margin("slew_norm") > 1.0);
    assert!((margin("gradient_norm") - 3.0_f64.sqrt() / 2.0).abs() < 1e-6);
    assert!((margin("slew_norm") - 3.0_f64.sqrt() * 0.02 / (0.00015 * 200.0)).abs() < 1e-6);
}

/// Migrated from `test_local_sar.py`: short-window burst local SAR, 1-ch RMS agreement,
/// missing-input refusal, synthetic model never clears, invalid matrices refused,
/// both nerve models agree (`--gradients` vs `--pns`), and head insert vs body coil.
#[test]
fn migrated_local_sar_and_nerve_model_checks() {
    use vlab::{hardware::pns::PnsModel, safety::local::FieldModel, seq::parse};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let nova: Coil =
        serde_json::from_str(&std::fs::read_to_string(root.join("data/coil_nova.json")).unwrap())
            .unwrap();

    // 1. Short window finds burst: 100 x 1 ms pulses (pi/4 -> 125 Hz) in 2 s out of a 40 s cycle.
    let mut burst_blocks = String::new();
    for i in 0..100 {
        burst_blocks.push_str(&format!("{} 100 1 0 0 0 0 0\n", 2 * i + 1));
        burst_blocks.push_str(&format!("{} 1900 0 0 0 0 0 0\n", 2 * i + 2));
    }
    burst_blocks.push_str("201 3800000 0 0 0 0 0 0\n");
    let burst_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n{burst_blocks}\
         [RF]\n1 125 1 0 2 500 0 0 0 0 0 e\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\n"
    );
    let q_val = 2.75_f64;
    let model_1ch: FieldModel = serde_json::from_value(serde_json::json!({
        "name": "test",
        "source": "test",
        "evidence": "field_model",
        "volts_per_hz": 0.02,
        "local": [[[[q_val, 0.0]]]]
    }))
    .unwrap();
    let (burst_seq, drive_burst) = model_1ch.drive(&burst_text, 7.0).unwrap();
    let rep_burst = safety::check_with(
        &burst_seq,
        &nova,
        &Scanner { fields: Some((&model_1ch, &drive_burst)), ..Scanner::default() },
    )
    .unwrap();
    let local_burst = rep_burst.local_sar.as_ref().unwrap();
    let energy = 100.0 * (0.02_f64 * 125.0).powi(2) * 1e-3 * q_val;
    assert!((local_burst.windows[0].sar_10g_w_per_kg / (energy / 10.0) - 1.0).abs() < 1e-5);
    assert!((local_burst.windows[1].sar_10g_w_per_kg / (9.0 * energy / 360.0) - 1.0).abs() < 1e-5);

    // 2. Single-channel local SAR agrees with 3.3 * b1_rms_ut^2.
    let v_per_hz = 1e6 / vlab::GAMMA_HZ_PER_T;
    let model_rms: FieldModel = serde_json::from_value(serde_json::json!({
        "name": "rms",
        "source": "test",
        "evidence": "field_model",
        "volts_per_hz": v_per_hz,
        "local": [[[[3.3, 0.0]]]]
    }))
    .unwrap();
    let (rms_seq, drive_rms) = model_rms.drive(&burst_text, 7.0).unwrap();
    let rep_rms = safety::check_with(
        &rms_seq,
        &nova,
        &Scanner { fields: Some((&model_rms, &drive_rms)), ..Scanner::default() },
    )
    .unwrap();
    for (lw, hw) in rep_rms.local_sar.as_ref().unwrap().windows.iter().zip(&rep_rms.windows) {
        let want = 3.3 * hw.b1_rms_ut * hw.b1_rms_ut;
        assert!((lw.sar_10g_w_per_kg / want - 1.0).abs() < 1e-9);
    }

    // 3. Missing input on 8-channel pTx sequence is named and never cleared.
    let weights_str = (0..8)
        .map(|i| format!("{} {}", (i + 1) as f64 / 8.0, i as f64 * 0.5))
        .collect::<Vec<_>>()
        .join(" ");
    let ptx_static_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 4 1 0 0 0 0 7\n2 2 0 0 0 0 0 0\n3 4 1 0 0 0 0 0\n4 2 0 0 0 0 0 0\n\
         [RF]\n1 100 1 2 3 10 10 0 0 6 0.4 e\n\
         [EXTENSIONS]\n7 1 4 9\n9 6 3 0\nextension LABELSET 1\n4 1 LIN\nextension RF_SHIMS 6\n3 8 {weights_str}\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n0.5\n1\nshape_id 2\nnum_samples 2\n0.1\n0.2\nshape_id 3\nnum_samples 2\n0.5\n1.5\n"
    );
    let ptx_seq = parse(&ptx_static_text, 7.0).unwrap();
    let eight_coil = Coil { transmit_channels: Some(8), ..Coil::default() };
    let rep_none = safety::check(&ptx_seq, &eight_coil);
    assert_eq!(rep_none.verdict, Verdict::NotAssessed);
    assert!(rep_none.local_sar.is_none() && rep_none.nerves.is_none());

    let small_q = (0..8)
        .map(|r| (0..8).map(|c| if r == c { [1e-6, 0.0] } else { [0.0, 0.0] }).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let ones_w = vec![[1.0, 0.0]; 8];
    let fm_partial: FieldModel = serde_json::from_value(serde_json::json!({
        "name": "a", "source": "t", "evidence": "field_model", "volts_per_hz": 0.02,
        "local": [&small_q], "default_weights": &ones_w
    }))
    .unwrap();
    let (s_partial, d_partial) = fm_partial.drive(&ptx_static_text, 7.0).unwrap();
    let rep_partial = safety::check_with(
        &s_partial,
        &eight_coil,
        &Scanner { fields: Some((&fm_partial, &d_partial)), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_partial.verdict, Verdict::NotAssessed);
    assert_eq!(rep_partial.reasons.len(), 2);

    let max_ut8 = vec![0.01_f64; 8];
    let fm_full: FieldModel = serde_json::from_value(serde_json::json!({
        "name": "b", "source": "t", "evidence": "field_model", "volts_per_hz": 0.02,
        "local": [&small_q], "head": &small_q, "default_weights": &ones_w, "max_ut_per_volt": &max_ut8
    }))
    .unwrap();
    let (s_full, d_full) = fm_full.drive(&ptx_static_text, 7.0).unwrap();
    let rep_full = safety::check_with(
        &s_full,
        &eight_coil,
        &Scanner { fields: Some((&fm_full, &d_full)), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_full.verdict, Verdict::NotRejected, "reasons: {:?}", rep_full.reasons);

    // Pulse without shim + field model without default_weights must error.
    let fm_no_def: FieldModel = serde_json::from_value(serde_json::json!({
        "name": "c", "source": "t", "evidence": "field_model", "volts_per_hz": 0.02,
        "local": [&small_q], "head": &small_q, "max_ut_per_volt": &max_ut8
    }))
    .unwrap();
    assert!(fm_no_def.drive(&ptx_static_text, 7.0).is_err());

    // 4. Synthetic field model never clears a low-SAR sequence.
    let synth: FieldModel = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/field_model_synthetic.json")).unwrap(),
    )
    .unwrap();
    let (low_sar_seq, d_synth) = synth.drive(&burst_text, 7.0).unwrap();
    let rep_synth = safety::check_with(
        &low_sar_seq,
        &nova,
        &Scanner { fields: Some((&synth, &d_synth)), ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep_synth.verdict, Verdict::NotAssessed);
    assert!(rep_synth.reasons.iter().any(|r| r.contains("synthetic")));
    assert!(rep_synth.local_sar.as_ref().unwrap().windows.iter().all(|w| w.sar_10g_w_per_kg < 7.0));

    // 5. Impossible matrices (non-Hermitian, negative eigenvalue, jagged size) are refused.
    let mut non_herm = small_q.clone();
    non_herm[0][1] = [0.01, 0.0];
    non_herm[1][0] = [-0.01, 0.0];
    let mut neg_eig = small_q.clone();
    neg_eig[0][0] = [-0.1, 0.0];
    let mut bad_size = small_q.clone();
    bad_size[1].pop();
    for bad_q in [non_herm, neg_eig, bad_size] {
        let fm_bad: FieldModel = serde_json::from_value(serde_json::json!({
            "name": "bad", "source": "t", "evidence": "field_model", "volts_per_hz": 0.02,
            "local": [&bad_q], "default_weights": &ones_w
        }))
        .unwrap();
        assert!(fm_bad.validate().is_err());
    }

    // 6. Both nerve models (--gradients and --pns) agree to 1e-6 when given equal thresholds.
    let g_sys: GradientSystem = serde_json::from_value(serde_json::json!({
        "name": "test", "source": "test",
        "x": {"slew_min_t_per_m_per_s": 99.0, "chronaxie_us": 360.0, "gradient_mt_per_m": 40.0, "slew_t_per_m_per_s": 200.0},
        "y": {"slew_min_t_per_m_per_s": 59.5, "chronaxie_us": 360.0, "gradient_mt_per_m": 40.0, "slew_t_per_m_per_s": 200.0},
        "z": {"slew_min_t_per_m_per_s": 94.0, "chronaxie_us": 360.0, "gradient_mt_per_m": 40.0, "slew_t_per_m_per_s": 200.0}
    }))
    .unwrap();
    let pns_model: PnsModel = serde_json::from_value(serde_json::json!({
        "name": "test", "source": "test", "limit_percent": 80.0,
        "model": "iec_hyperbolic", "rheobase_t_per_s": 20.0, "chronaxie_s": 360e-6,
        "axis_scale_m": [20.0 / 99.0, 20.0 / 59.5, 20.0 / 94.0]
    }))
    .unwrap();
    let myelin_seq =
        parse(&std::fs::read_to_string(root.join("tests/seq/myelin_multi_echo.seq")).unwrap(), 7.0)
            .unwrap();
    let rep_g = safety::check_with(
        &myelin_seq,
        &nova,
        &Scanner { gradients: Some(&g_sys), ..Scanner::default() },
    )
    .unwrap();
    let rep_p = safety::extend(
        safety::check(&myelin_seq, &nova),
        &myelin_seq,
        &nova,
        Some(&pns_model),
        None,
        None,
    )
    .unwrap();
    let a = 100.0 * rep_g.nerves.as_ref().unwrap().combined.unwrap();
    let b = rep_p.pns.as_ref().unwrap().peak_percent;
    assert!((a / b - 1.0).abs() < 1e-6, "nerves={a} vs pns={b}");

    // 7. Head insert allows a 60 mT/m z-trapezoid that body coil & default limits reject.
    let body: GradientSystem = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/gradients_7t.json")).unwrap(),
    )
    .unwrap();
    let insert: GradientSystem = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/gradients_head_insert.json")).unwrap(),
    )
    .unwrap();
    let mut z_seq = sequence(&[(6e-4, None), (1.0, None)]);
    z_seq.gradients.push(vec![(0.0, 0.0), (2e-4, 0.06), (4e-4, 0.06), (6e-4, 0.0)]);
    z_seq.blocks[0].gradients[2] = Some(0);
    assert_eq!(safety::check(&z_seq, &nova).verdict, Verdict::Rejected);
    assert_eq!(
        safety::check_with(
            &z_seq,
            &nova,
            &Scanner { gradients: Some(&body), ..Scanner::default() }
        )
        .unwrap()
        .verdict,
        Verdict::Rejected
    );
    assert_eq!(
        safety::check_with(
            &z_seq,
            &nova,
            &Scanner { gradients: Some(&insert), ..Scanner::default() }
        )
        .unwrap()
        .verdict,
        Verdict::NotRejected
    );
}

/// Migrated from `test_hardware.py`: tight PNS rejection, head-insert unknown x-axis vs valid z-axis,
/// 8-channel RF_SHIMS & dynamic pTx VOP SAR screening, missing `max_ut_per_volt`, non-PSD/zero VOP
/// refusal, and channel-5-only peak voltage enforcement.
#[test]
fn migrated_hardware_pns_vop_and_adversarial_guards() {
    use vlab::{
        hardware::{pns::PnsModel, vop::VopModel},
        seq::parse,
    };

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let nova: Coil =
        serde_json::from_str(&std::fs::read_to_string(root.join("data/coil_nova.json")).unwrap())
            .unwrap();
    let pns_body: PnsModel = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/hardware/pns_iec_7t_body.json")).unwrap(),
    )
    .unwrap();
    let pns_insert: PnsModel = serde_json::from_str(
        &std::fs::read_to_string(root.join("data/hardware/pns_head_insert_assumed.json")).unwrap(),
    )
    .unwrap();

    // 1. Tight PNS limit rejects 20 mT/m / 0.20 ms trapezoid; head insert marks x as unknown and accepts z.
    let trap = vec![(0.0, 0.0), (2e-4, 0.02), (5.2e-3, 0.02), (5.4e-3, 0.0)];
    let mut seq_x = sequence(&[(1.0, None)]);
    seq_x.gradients.push(trap.clone());
    seq_x.blocks[0].gradients[0] = Some(0);
    let mut seq_z = sequence(&[(1.0, None)]);
    seq_z.gradients.push(trap);
    seq_z.blocks[0].gradients[2] = Some(0);

    let mut tight_pns = pns_body.clone();
    tight_pns.limit_percent = 20.0;
    let rep_tight =
        safety::extend(safety::check(&seq_x, &nova), &seq_x, &nova, Some(&tight_pns), None, None)
            .unwrap();
    assert_eq!(rep_tight.verdict, Verdict::Rejected);
    assert!(rep_tight.pns.as_ref().unwrap().exceeded);

    let rep_ins_x =
        safety::extend(safety::check(&seq_x, &nova), &seq_x, &nova, Some(&pns_insert), None, None)
            .unwrap();
    assert_eq!(rep_ins_x.verdict, Verdict::NotAssessed);
    assert_eq!(rep_ins_x.pns.as_ref().unwrap().unknown_axes, vec!["x"]);

    let rep_ins_z =
        safety::extend(safety::check(&seq_z, &nova), &seq_z, &nova, Some(&pns_insert), None, None)
            .unwrap();
    assert_eq!(rep_ins_z.verdict, Verdict::NotRejected);
    let expected_z = 100.0 * (0.12 * 0.02) / (20.0 * (0.00036 + 0.0002));
    assert!((rep_ins_z.pns.as_ref().unwrap().peak_percent - expected_z).abs() < 1e-3);

    // 2. 8-channel Pulseq 1.5.1 RF_SHIMS VOP screening (reject -> scaled pass -> blind NotAssessed -> bad VOP err).
    let weights: [[f64; 2]; 8] = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ];
    let shim_str = weights
        .iter()
        .map(|&[re, im]| format!("{:.6} {:.12}", re.hypot(im), im.atan2(re)))
        .collect::<Vec<_>>()
        .join(" ");
    let ptx_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 100 1 0 0 0 0 1\n2 9900 0 0 0 0 0 0\n\
         [RF]\n1 250 1 0 2 500 0 0 0 0 0 e\n\
         [EXTENSIONS]\n1 1 1 0\nextension RF_SHIMS 1\n1 8 {shim_str}\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\n"
    );
    let ptx_seq = parse(&ptx_text, 7.0).unwrap();
    assert_eq!(safety::check(&ptx_seq, &nova).verdict, Verdict::NotAssessed);

    let mut q_local = vec![vec![[0.0_f64; 2]; 8]; 8];
    for r in 0..8 {
        for c in 0..8 {
            let [wr, wi] = weights[r];
            let [cr, ci] = weights[c];
            q_local[r][c] = [1.5 * (wr * cr + wi * ci), 1.5 * (wi * cr - wr * ci)];
        }
    }
    let diag = |v: f64| -> Vec<Vec<[f64; 2]>> {
        (0..8)
            .map(|r| (0..8).map(|c| if r == c { [v, 0.0] } else { [0.0, 0.0] }).collect())
            .collect()
    };
    let max_ut_ones = vec![1.0_f64; 8];
    let vop_json = serde_json::json!({
        "name": "8ch synthetic VOP",
        "source": "test",
        "channels": 8,
        "safety_factor": 1.4,
        "volts_per_hz": 0.02,
        "max_ut_per_volt": &max_ut_ones,
        "q_head": diag(0.25),
        "vops": [diag(0.1), &q_local]
    });
    let vop: VopModel = serde_json::from_value(vop_json.clone()).unwrap();
    let (ptx_s, ptx_drives) = vlab::seq::ptx::cycle_drives_with_defaults_for_nucleus(
        &ptx_text,
        7.0,
        vlab::Nucleus::H1,
        vop.channels,
        vop.default_weights.as_deref(),
    )
    .unwrap();
    let default_coil = Coil::default();
    let rep_vop = safety::extend(
        safety::check(&ptx_s, &default_coil),
        &ptx_s,
        &default_coil,
        None,
        Some((&vop, ptx_drives.as_slice(), None)),
        None,
    )
    .unwrap();
    assert_eq!(rep_vop.verdict, Verdict::Rejected);
    let ptx_sar = rep_vop.ptx_sar.as_ref().unwrap();
    assert!((ptx_sar.head_windows[1].sar_w_per_kg / 0.7 - 1.0).abs() < 1e-4);
    assert!((ptx_sar.local_10g_windows[1].sar_w_per_kg / 33.6 - 1.0).abs() < 1e-4);
    assert_eq!(ptx_sar.local_10g_windows[1].worst_vop, Some(1));

    let rep_ok = safety::extend(
        safety::check(&ptx_s, &default_coil),
        &ptx_s,
        &default_coil,
        None,
        Some((&vop, ptx_drives.as_slice(), Some(0.02 / 2.5))),
        None,
    )
    .unwrap();
    assert_eq!(rep_ok.verdict, Verdict::NotRejected, "reasons: {:?}", rep_ok.reasons);
    assert!(
        (rep_ok.ptx_sar.as_ref().unwrap().local_10g_windows[1].sar_w_per_kg / (33.6 / 6.25) - 1.0)
            .abs()
            < 1e-4
    );
    assert!((rep_ok.b1_peak_ut - 16.0).abs() < 1e-4);

    let mut blind_val = vop_json.clone();
    blind_val.as_object_mut().unwrap().remove("max_ut_per_volt");
    let blind_vop: VopModel = serde_json::from_value(blind_val).unwrap();
    let rep_blind = safety::extend(
        safety::check(&ptx_s, &default_coil),
        &ptx_s,
        &default_coil,
        None,
        Some((&blind_vop, ptx_drives.as_slice(), Some(0.02 / 2.5))),
        None,
    )
    .unwrap();
    assert_eq!(rep_blind.verdict, Verdict::NotAssessed);
    assert!(rep_blind.reasons.iter().any(|r| r.contains("max_ut_per_volt")));

    for bad_q in [diag(-1.0), diag(0.0)] {
        let mut bad = vop_json.clone();
        bad["vops"] = serde_json::json!([bad_q]);
        let bad_vop: VopModel = serde_json::from_value(bad).unwrap();
        assert!(bad_vop.validate().is_err());
    }

    // 3. Dynamic 8-channel pTx + channel-5-only peak voltage enforcement.
    let ch_amps = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let m_flat = ch_amps.iter().map(|a| format!("{a}\n{a}")).collect::<Vec<_>>().join("\n");
    let t_flat = (0..8).map(|_| "0.5\n1.5").collect::<Vec<_>>().join("\n");
    let dyn_ch5 = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nAdcRasterTime 1e-07\n\
         [BLOCKS]\n1 2 1 0 0 0 0 0\n2 998 0 0 0 0 0 0\n\
         [RF]\n1 500 1 0 2 10 0 0 0 0 0 e\n\
         [SHAPES]\nshape_id 1\nnum_samples 16\n{m_flat}\nshape_id 2\nnum_samples 16\n{t_flat}\n"
    );
    let vop_peak: VopModel = serde_json::from_value(serde_json::json!({
        "name": "peak limit", "source": "test", "channels": 8, "safety_factor": 1.4,
        "volts_per_hz": 0.1, "max_channel_volts": 40.0,
        "q_head": diag(0.1), "vops": [diag(0.1)]
    }))
    .unwrap();
    let (dyn_s, dyn_drives) = vlab::seq::ptx::cycle_drives_with_defaults_for_nucleus(
        &dyn_ch5,
        7.0,
        vlab::Nucleus::H1,
        vop_peak.channels,
        vop_peak.default_weights.as_deref(),
    )
    .unwrap();
    let rep_peak = safety::extend(
        safety::check(&dyn_s, &default_coil),
        &dyn_s,
        &default_coil,
        None,
        Some((&vop_peak, dyn_drives.as_slice(), None)),
        None,
    )
    .unwrap();
    assert_eq!(rep_peak.verdict, Verdict::Rejected);
    let ps = rep_peak.ptx_sar.as_ref().unwrap();
    assert!((ps.peak_channel_volts - 50.0).abs() < 1e-4 && ps.exceeded);
}
