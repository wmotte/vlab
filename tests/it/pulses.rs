//! Test group A: pulses and magnetisation transfer.
//!
//! Inversion efficiency e always means M -> -e M.
//! `regression_`: the outcome was known while building. `prediction_`: it was not.

use vlab::{
    bloch::{self, EQUILIBRIUM},
    mt::{self, TwoPool},
    pulse::{self, Rf},
};

const INF: f64 = f64::INFINITY;
const UT: f64 = 1e-6;

fn close(got: f64, want: f64, rel: f64) {
    assert!((got / want - 1.0).abs() <= rel, "got {got}, want {want} within {rel}");
}

fn white_matter() -> TwoPool {
    TwoPool {
        bound_fraction: 0.268,
        k_bound_to_water: 5.58,
        r1_water: 0.406,
        r1_bound: 2.0,
        t2_water: 0.046,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    }
}

/// Wang 2020: the exchange constant is quoted per total pool, k = 0.71 / f.
fn cortex() -> TwoPool {
    TwoPool {
        bound_fraction: 0.096,
        k_bound_to_water: 0.71 / 0.096,
        r1_water: 0.37,
        r1_bound: 1.85,
        t2_water: 0.055,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    }
}

fn mz(rf: &Rf, offset: f64) -> f64 {
    bloch::pulse(EQUILIBRIUM, rf, INF, INF, offset)[2]
}

#[test]
fn regression_block_180_amplitude_and_flip() {
    let rf = pulse::block(1e-3, 180.0);
    close(rf.peak(), 11.743 * UT, 1e-3);
    assert!((mz(&rf, 0.0) + 1.0).abs() < 1e-12);
}

#[test]
fn regression_utrecht_hs1_energy() {
    let rf = pulse::named("hs1-utrecht").unwrap().pulse(20.0 * UT);
    close(rf.energy(), 1.52 * UT * UT, 5e-3);
    close(rf.scaled(2.0).energy(), 4.0 * rf.energy(), 1e-12);
}

#[test]
fn regression_utrecht_hs1_inversion_at_6_5_ut() {
    let rf = pulse::named("hs1-utrecht").unwrap().pulse(6.5 * UT);
    let efficiency = -mz(&rf, 0.0);
    println!("HS1 Utrecht at 6.5 uT: efficiency {efficiency:.4}");
    assert!((efficiency - 0.80).abs() <= 0.05, "{efficiency}");
}

#[test]
fn regression_utrecht_hs1_bandwidth() {
    // Width over which at least 90% of the magnetisation is inverted.
    let rf = pulse::named("hs1-utrecht").unwrap().pulse(20.0 * UT);
    let edge = (0..1000).map(f64::from).take_while(|&f| -mz(&rf, f) >= 0.90).last().unwrap();
    println!("HS1 Utrecht: bandwidth {} Hz", 2.0 * edge);
    assert!((2.0 * edge - 1200.0).abs() <= 100.0, "{edge}");
}

/// Lowest peak, in kHz, from which Mz at the band centre reaches -0.98.
fn threshold_khz(rf: impl Fn(f64) -> Rf) -> f64 {
    let to_tesla = 1e3 / vlab::GAMMA_HZ_PER_T;
    let unit = rf(to_tesla);
    let below = |k: f64| mz(&unit.scaled(k), 0.0) > -0.98;
    let mut k = 0.5;
    while below(k) {
        k += 0.05;
        assert!(k < 30.0, "no threshold");
    }
    let (mut lo, mut hi) = (k - 0.05, k);
    for _ in 0..20 {
        let mid = (lo + hi) / 2.0;
        if below(mid) { lo = mid } else { hi = mid }
    }
    hi
}

#[test]
fn regression_garwood_delabarre_thresholds() {
    // Table 1: half sweep 25 kHz, 2 ms, all shapes truncated at 1%.
    let (tp, a, dt) = (2e-3, 25e3, 2e-7);
    let lorentz = 99.0;
    let gauss = 2.0 * 100.0_f64.ln();
    let cases: [(&str, f64, f64); 5] = [
        (
            "Lorentz",
            11.49,
            threshold_khz(|p| {
                pulse::offset_independent(tp, a, p, dt, |t| 1.0 / (1.0 + lorentz * t * t))
            }),
        ),
        ("HS1", 7.56, threshold_khz(|p| pulse::hsn(1, tp, a, p, dt))),
        (
            "Gauss",
            6.13,
            threshold_khz(|p| {
                pulse::offset_independent(tp, a, p, dt, |t| (-gauss * t * t / 2.0).exp())
            }),
        ),
        ("HS8", 3.71, threshold_khz(|p| pulse::hsn(8, tp, a, p, dt))),
        ("chirp", 3.38, threshold_khz(|p| pulse::wurst(1e9, tp, a, p, dt))),
    ];
    for (name, want, got) in cases {
        println!("{name}: {got:.3} kHz, published {want}, {:+.1}%", 100.0 * (got / want - 1.0));
    }
    for (_, want, got) in cases {
        close(got, want, 0.05);
    }
}

#[test]
fn formula_free_precession_and_relaxation() {
    let (t1, t2, f, t) = (1.2, 0.05, 37.0, 0.021);
    let m = bloch::free([0.6, 0.0, -0.8], t1, t2, f, t);
    let (s, c) = (-2.0 * std::f64::consts::PI * f * t).sin_cos();
    let e2 = (-t / t2).exp();
    close(m[0], 0.6 * e2 * c, 1e-5);
    close(m[1], 0.6 * e2 * s, 1e-5);
    close(m[2], 1.0 - 1.8 * (-t / t1).exp(), 1e-5);
}

#[test]
fn regression_white_matter_exchange_rate() {
    close(white_matter().k_water_to_bound(), 2.04, 0.01);
}

#[test]
fn regression_cortex_slow_t1() {
    close(cortex().t1_slow(), 2.023, 0.02);
}

#[test]
fn two_pool_without_bound_pool_is_one_pool() {
    let t = TwoPool { bound_fraction: 0.0, ..cortex() };
    let rf = pulse::named("hs1-utrecht").unwrap().pulse(8.0 * UT);
    let two = t.pulse(mt::REST, &rf, 120.0).water;
    let one = bloch::pulse(EQUILIBRIUM, &rf, 1.0 / t.r1_water, t.t2_water, 120.0);
    for i in 0..3 {
        assert!((two[i] - one[i]).abs() < 1e-6, "{two:?} {one:?}");
    }
}

#[test]
fn apparent_efficiency_without_bound_protons() {
    // With equal rates this was 0 / 0, and with unequal ones always -1.
    let state = |z| mt::State { water: [0.0, 0.0, z], bound: [0.0, 0.0, 1.0] };
    for r1_bound in [cortex().r1_water, cortex().r1_bound, 0.1] {
        let t = TwoPool { bound_fraction: 0.0, k_bound_to_water: 0.0, r1_bound, ..cortex() };
        for z in [-1.0, -0.8, 0.0, 1.0] {
            assert_eq!(t.apparent_efficiency(&state(z)), -z);
        }
    }
}

#[test]
fn exchange_conserves_magnetisation_without_relaxation() {
    let t = TwoPool { r1_water: 0.0, r1_bound: 0.0, ..white_matter() };
    let mut s = mt::REST;
    s.water = [0.0, 0.0, -1.0];
    let f = t.bound_fraction;
    let total = |s: &mt::State| (1.0 - f) * s.water[2] + f * s.bound[2];
    let after = t.free(s, 0.0, 0.3);
    assert!((total(&after) - total(&s)).abs() < 1e-12);
}

#[test]
fn bounds_of_the_apparent_efficiency_in_white_matter() {
    // Water fully inverted; bound protons saturated or untouched.
    let state = |bound| mt::State { water: [0.0, 0.0, -1.0], bound: [0.0, 0.0, bound] };
    let t = white_matter();
    assert!((t.apparent_efficiency(&state(0.0)) - 0.85).abs() < 0.01);
    assert!((t.apparent_efficiency(&state(1.0)) - 0.61).abs() < 0.01);
}

#[test]
fn regression_hs6_in_white_matter_with_mt() {
    for peak in [10.0, 14.0, 20.0] {
        let rf = pulse::named("hs6-pracht").unwrap().pulse(peak * UT);
        let t = white_matter();
        let e = t.apparent_efficiency(&t.pulse(mt::REST, &rf, 0.0));
        println!("HS6 at {peak} uT: {e:.4} (measured 0.76)");
        assert!((e - 0.76).abs() <= 0.03, "{e}");
    }
}

/// Reports, never fails: the measured line of Olsson 2025 is a prediction for this model.
#[test]
fn prediction_tr_foci_against_olsson_2025() {
    let rf = pulse::named("tr-foci").unwrap().pulse(13.0 * UT);
    for (name, t, want) in [("cortex", cortex(), 0.837), ("white matter", white_matter(), 0.723)] {
        let e = t.apparent_efficiency(&t.pulse(mt::REST, &rf, 0.0));
        let verdict = if (e - want).abs() <= 0.03 { "within" } else { "OUTSIDE" };
        println!("TR-FOCI in {name}: {e:.4}, measured line {want}, {verdict} 0.03");
    }
}

#[test]
fn apparent_efficiency_without_bound_pool_is_finite() {
    let csf = TwoPool {
        bound_fraction: 0.0,
        k_bound_to_water: 0.0,
        r1_water: 0.226,
        r1_bound: 0.226,
        t2_water: 0.141,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    };
    let rf = pulse::named("hs1-utrecht").unwrap().pulse(20.0 * UT);
    let s = csf.pulse(mt::REST, &rf, 0.0);
    let e = csf.apparent_efficiency(&s);
    assert!(e.is_finite() && (e + s.water[2]).abs() < 1e-12, "got {e}, mz {}", s.water[2]);
}

#[test]
fn block_pulse_squaring_matches_stepped_samples() {
    let one_sample = pulse::block(1e-3, 155.0);
    for t in [white_matter(), TwoPool { bound_fraction: 0.0, ..white_matter() }] {
        let parts = t.parts(&one_sample);
        assert!(parts >= 12);
        let stepped = Rf { dt: one_sample.dt / parts as f64, b1: vec![one_sample.b1[0]; parts] };
        let a = t.pulse_map(&one_sample, 1.0, |_| 173.0);
        let b = t.pulse_map(&stepped, 1.0, |_| 173.0);
        for i in 0..6 {
            for j in 0..7 {
                assert!((a[i][j] - b[i][j]).abs() < 1e-11, "({i},{j}): {} vs {}", a[i][j], b[i][j]);
            }
        }
    }
}

#[test]
fn parse_json_pulse_and_validation() {
    let json = r#"{
        "name": "mt-offres",
        "note": "test pulse",
        "dt_us": 2000.0,
        "b1_ut": [[10.0, 0.0]],
        "freq_hz": 2500.0
    }"#;
    let loaded = pulse::parse_json(json).unwrap();
    assert_eq!(loaded.name.as_deref(), Some("mt-offres"));
    close(loaded.rf.duration(), 2e-3, 1e-12);
    close(loaded.rf.rms(), 10e-6, 1e-12);
    assert!((loaded.rf.mean_freq() - 2500.0).abs() < 5.0, "{}", loaded.rf.mean_freq());
    assert!(pulse::named("tr-foci").unwrap().pulse(13e-6).mean_freq().abs() < 50.0);

    // Invalid inputs are refused.
    for bad in [
        r#"{"dt_us": 0.0, "b1_ut": [[1.0, 0.0]]}"#,
        r#"{"dt_us": 2.0, "b1_ut": []}"#,
        r#"{"dt_us": 2.0, "b1_ut": [[1.0, 0.0]], "extra": 1}"#,
    ] {
        assert!(pulse::parse_json(bad).is_err(), "{bad}");
    }
}

/// A pulse 2 kHz above the centre frequency saturates the bound pool most in tissue that lies
/// 2 kHz above it as well, where the water is on resonance too. In `mt` that is an offset of
/// -2000. The Super-Lorentzian line once sat on the other side, 4 kHz from the water.
#[test]
fn super_lorentz_saturates_on_the_side_of_the_pulse() {
    let rf = pulse::parse_json(r#"{"dt_us": 10000.0, "b1_ut": [[8.0, 0.0]], "freq_hz": 2000.0}"#)
        .unwrap()
        .rf;
    close(rf.mean_freq(), 2000.0, 1e-9);
    let wm = TwoPool { t2_bound: 12e-6, ..white_matter() };
    let with = wm.pulse_super_lorentz(mt::REST, &rf, 1.0, -2000.0);
    let against = wm.pulse_super_lorentz(mt::REST, &rf, 1.0, 2000.0);
    assert!(with.water[2] < 0.0 && against.water[2] > 0.9, "{with:?} {against:?}");
    assert!(with.bound[2] < against.bound[2] - 0.1, "{with:?} {against:?}");
    // The Lorentzian line of the Bloch equations agrees about the side.
    let (with, against) = (wm.pulse(mt::REST, &rf, -2000.0), wm.pulse(mt::REST, &rf, 2000.0));
    assert!(with.water[2] < 0.0 && with.bound[2] < against.bound[2], "{with:?} {against:?}");
}

/// The lobes of a sinc change sign. That is not a frequency.
#[test]
fn a_change_of_sign_is_not_a_frequency() {
    let b1 = (0..200)
        .map(|i| {
            let x = std::f64::consts::PI * (i as f64 - 99.5) / 25.0;
            (UT * x.sin() / x, 0.0)
        })
        .collect();
    let rf = Rf { dt: 10e-6, b1 };
    assert!(rf.b1.iter().any(|b| b.0 < 0.0));
    assert!(rf.instantaneous_freq().iter().all(|f| *f == 0.0));
    assert_eq!(rf.mean_freq(), 0.0);
}

/// A coarse pulse with a frequency offset is split until the steps of its phase are small. With
/// steps of a twentieth of a turn the pulse lost 0.4 % of its strength; ten samples of 1 ms at
/// 600 Hz stood for a pulse at -400 Hz.
#[test]
fn a_coarse_pulse_keeps_its_frequency_offset() {
    let coarse = pulse::parse_json(
        r#"{"dt_us": 1000.0, "b1_ut": [[1,0],[1,0],[1,0],[1,0],[1,0],[1,0],[1,0],[1,0],[1,0],[1,0]],
            "freq_hz": 600.0}"#,
    )
    .unwrap()
    .rf;
    let one =
        pulse::parse_json(r#"{"dt_us": 10000.0, "b1_ut": [[1, 0]], "freq_hz": 600.0}"#).unwrap().rf;
    assert_eq!(coarse.b1.len(), 3000);
    assert_eq!(coarse.b1, one.b1);
    close(coarse.mean_freq(), 600.0, 1e-9);
    // On resonance with the offset the pulse turns as far as the same pulse without offset.
    let plain = pulse::block(10e-3, 360.0 * 42.577e6 * 1e-6 * 10e-3);
    let turned = bloch::pulse(EQUILIBRIUM, &coarse, INF, INF, -600.0);
    let straight = bloch::pulse(EQUILIBRIUM, &plain, INF, INF, 0.0);
    assert!((turned[2] - straight[2]).abs() < 2e-5, "{} vs {}", turned[2], straight[2]);
}

#[test]
fn super_lorentzian_normalisation_and_off_resonance_mt() {
    use std::f64::consts::PI;
    let t2b = 12e-6;
    assert_eq!(mt::super_lorentzian(2500.0, t2b), mt::super_lorentzian(-2500.0, t2b));

    // Integrate g_SL(2 pi f) d(2 pi f) = 2 * integral_{0}^{inf} g_SL(2 pi f) * 2 pi df ≈ 1.
    // Using a short T2b (1 us) keeps the 1 kHz on-resonance cap below 1% of the total area.
    let mut integral = 0.0;
    let t2b_norm = 1e-6;
    let bands = [(0.0, 2e4, 400), (2e4, 2e5, 800), (2e5, 2e6, 800), (2e6, 1e7, 400)];
    for (a, b, n) in bands {
        let df = (b - a) / n as f64;
        for i in 0..n {
            let f = a + (i as f64 + 0.5) * df;
            integral += mt::super_lorentzian(f, t2b_norm) * (2.0 * PI * df);
        }
    }
    let total = 2.0 * integral;
    assert!((total - 1.0).abs() < 0.02, "normalisation integral = {total}");

    // At 5 kHz off resonance, a Super-Lorentzian (12 us) saturates bound protons more strongly
    // than the narrow Lorentzian (70 us) calibrated for on-resonance inversion.
    let rf = pulse::parse_json(r#"{"dt_us": 10000.0, "b1_ut": [[8.0, 0.0]], "freq_hz": 5000.0}"#)
        .unwrap()
        .rf;
    let wm_lorentz = white_matter();
    let wm_sl = TwoPool { t2_bound: t2b, ..wm_lorentz };
    let s_l = wm_lorentz.pulse(mt::REST, &rf, 0.0);
    let s_sl = wm_sl.pulse_super_lorentz(mt::REST, &rf, 1.0, 0.0);
    assert!(s_sl.bound[2] < s_l.bound[2] - 0.1, "sl={} vs lorentz={}", s_sl.bound[2], s_l.bound[2]);

    // Without a bound pool, Super-Lorentzian matches the one-pool water trajectory.
    let water = TwoPool { bound_fraction: 0.0, ..wm_sl };
    let a = water.pulse_super_lorentz(mt::REST, &rf, 1.0, 120.0).water;
    let b = water.pulse(mt::REST, &rf, 120.0).water;
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() < 1e-12, "{a:?} vs {b:?}");
    }
}

/// A block pulse with a frequency offset, cut into samples as `seq` does, with a few odd samples
/// in front and a stretch without field. `jitter` turns each sample by a tiny, irregular phase,
/// which breaks every run of equal steps, so that `mt` steps through the samples one by one.
fn chopped(jitter: f64) -> Rf {
    let (dt, freq, n) = (1.2e-6, 226.0, 9000);
    let amplitude = 0.5 / (vlab::GAMMA_HZ_PER_T * n as f64 * dt);
    let mut b1: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let wobble = jitter * ((i * 7919) % 13) as f64;
            let angle = 0.3 + 2.0 * std::f64::consts::PI * freq * (i as f64 + 0.5) * dt + wobble;
            let size = if i < 5 { amplitude * (1.0 + 0.1 * i as f64) } else { amplitude };
            (size * angle.cos(), size * angle.sin())
        })
        .collect();
    b1.extend(std::iter::repeat_n((0.0, 0.0), 200));
    Rf { dt, b1 }
}

#[test]
fn regression_runs_of_turned_samples_step_as_one_by_one() {
    let (fast, slow) = (chopped(0.0), chopped(1e-11));
    let water = TwoPool { bound_fraction: 0.0, ..cortex() };
    // An offset that changes halfway, as on the ramp of a gradient.
    let offset = |i: usize| if i < 4000 { 37.0 } else { 37.0 + (i / 1000) as f64 };
    for tissue in [water, white_matter()] {
        let (a, b) = (tissue.pulse_map(&fast, 0.9, offset), tissue.pulse_map(&slow, 0.9, offset));
        for (ra, rb) in a.iter().zip(&b) {
            for (x, y) in ra.iter().zip(rb) {
                assert!((x - y).abs() < 1e-8, "{x} against {y}");
            }
        }
        let s = mt::State { water: [0.3, -0.2, 0.5], bound: [0.0, 0.0, 0.9] };
        let (u, v) =
            (tissue.pulse_along(s, &fast, 0.9, offset), tissue.pulse_along(s, &slow, 0.9, offset));
        for (x, y) in u.water.iter().chain(&u.bound).zip(v.water.iter().chain(&v.bound)) {
            assert!((x - y).abs() < 1e-8, "{x} against {y}");
        }
    }
}

/// Migrated from `test_mt.py`: unknown pulse, incomplete CSV, shifted pulse sign (both lineshapes),
/// Super-Lorentzian grid equivalence, and negative B1 refusal.
#[test]
fn migrated_pulse_and_mt_invariants() {
    assert!(pulse::named("does-not-exist").is_none());

    // Incomplete tissue CSV (missing WM t2) must be refused with clear message.
    let csv_path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/data/brain_7t.csv"));
    let csv = std::fs::read_to_string(csv_path).expect("read brain_7t.csv");
    let broken_csv: String =
        csv.lines().filter(|l| !l.starts_with("WM,t2,")).map(|l| format!("{l}\n")).collect();
    let err = vlab::tissue::from_reader(csv_path, broken_csv.as_bytes()).unwrap_err();
    assert!(err.message.contains("WM: t2 is missing"), "unexpected error: {err}");

    let tissues = vlab::tissue::load(csv_path).unwrap();
    let wm = &tissues["WM"];

    // Shifted pulse (`freq_hz: +2000`) meets Pulseq `b0 = +2000` (Bloch offset `-2000`):
    // water is inverted and bound pool more saturated than at `b0 = -2000` (Bloch offset `+2000`).
    let shifted =
        pulse::parse_json(r#"{"dt_us": 10000.0, "b1_ut": [[8.0, 0.0]], "freq_hz": 2000.0}"#)
            .unwrap()
            .rf;
    let l_below = wm.pools.pulse(mt::REST, &shifted, 2000.0);
    let l_above = wm.pools.pulse(mt::REST, &shifted, -2000.0);
    assert!(l_above.water[2] < 0.0 && l_below.water[2] > 0.9);
    assert!(l_above.bound[2] < l_below.bound[2]);

    let sl_below = wm.pools.pulse_super_lorentz(mt::REST, &shifted, 1.0, 2000.0);
    let sl_above = wm.pools.pulse_super_lorentz(mt::REST, &shifted, 1.0, -2000.0);
    assert!(sl_above.water[2] < 0.0 && sl_below.water[2] > 0.9);
    assert!(sl_above.bound[2] < sl_below.bound[2]);

    // Super-Lorentzian scaling by parameter equals scaling the RF waveform directly across offsets.
    let hs6 = pulse::named("hs6-pracht").unwrap();
    let base_rf = hs6.pulse(hs6.nominal_peak);
    for scale in [0.5, 1.0] {
        let scaled_rf = base_rf.scaled(scale);
        for b0 in [-2000.0, 0.0, 2000.0] {
            let direct = wm.pools.pulse_super_lorentz(mt::REST, &base_rf, scale, b0);
            let prescaled = wm.pools.pulse_super_lorentz(mt::REST, &scaled_rf, 1.0, b0);
            for i in 0..3 {
                assert!((direct.water[i] - prescaled.water[i]).abs() < 1e-12);
                assert!((direct.bound[i] - prescaled.bound[i]).abs() < 1e-12);
            }
        }
    }

    // Invalid negative dt_us in custom JSON pulse is rejected.
    assert!(pulse::parse_json(r#"{"dt_us": -1.0, "b1_ut": [[1.0, 0.0]]}"#).is_err());
}
