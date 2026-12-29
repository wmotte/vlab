//! One line of frequencies for all offsets, against the integral over the Lorentz line of the steady
//! state of single spins, and the cases that a line must leave to `measure`.

use crate::common;
use common::Builder;
use std::f64::consts::TAU;
use vlab::{
    line::measure_line,
    measure::{Measured, measure},
    seq::RfUse,
    signal::{Prepared, Program, Settings},
    tissue::Tissue,
};

fn train(tr: f64, te: f64) -> Program {
    let b = Builder::new().pulse(50.0, 0.0, RfUse::Excitation).wait(te).read().wait(tr - te);
    Program::new(&b.0).unwrap()
}

fn line(p: &Program, t: &Tissue, set: &Settings, b0: &[f64]) -> Vec<Option<Measured>> {
    measure_line(&Prepared::new(p, &t.pools), p, t, set, b0)
}

fn off(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

#[test]
fn an_unspoiled_train_at_every_offset() {
    let (t1, t2, t2star, tr, te) = (1.9, 0.047, 0.015, 0.01, 0.002);
    let (sin, cos) = 50.0_f64.to_radians().sin_cos();
    let free = |m: [f64; 3], f: f64, t: f64| {
        let ((s, c), e) = ((TAU * f * t).sin_cos(), (-t / t2).exp());
        [e * (m[0] * c - m[1] * s), e * (m[0] * s + m[1] * c), 1.0 + (m[2] - 1.0) * (-t / t1).exp()]
    };
    let expected = |b0: f64| {
        let (gamma, n, mut sum) = ((1.0 / t2star - 1.0 / t2) / TAU, 20_001, (0.0, 0.0));
        for k in 0..n {
            let f = b0 + gamma * (TAU / 2.0 * ((k as f64 + 0.5) / n as f64 - 0.5)).tan();
            let (mut m, mut echo) = ([0.0, 0.0, 1.0], [0.0; 3]);
            for _ in 0..600 {
                let turned = [m[0], m[1] * cos - m[2] * sin, m[1] * sin + m[2] * cos];
                echo = free(turned, f, te);
                m = free(turned, f, tr);
            }
            sum = (sum.0 + echo[0] / n as f64, sum.1 + echo[1] / n as f64);
        }
        // The echo is given in the phase of its excitation, a quarter turn from the axis used here.
        (-sum.1, sum.0)
    };
    let p = train(tr, te);
    let t = Tissue::water(1.0, t1, t2, t2star);
    // Not in order and not evenly spaced; the answers come back in the order asked for.
    let b0 = [31.0, -40.0, 0.0, 7.3];
    for (&f, m) in b0.iter().zip(line(&p, &t, &Settings::default(), &b0)) {
        let m = m.expect("a train of 10 ms is smooth enough");
        assert!(m.line && m.difference.unwrap() <= 0.01);
        let (got, right) = (m.signal.transverse[0], expected(f));
        assert!(off(got, right) < 0.003 * right.0.hypot(right.1), "{f}: {got:?}, not {right:?}");
        let usual = measure(&p, &t, &Settings { b0: f, ..Settings::default() }, None).unwrap();
        assert!(off(got, usual.signal.transverse[0]) < 0.01 * right.0.hypot(right.1));
        assert!((m.signal.longitudinal[0] - usual.signal.longitudinal[0]).abs() < 0.005);
    }
}

#[test]
fn a_signal_that_repeats_within_a_step_is_left_to_measure() {
    // Without spoilers and with a long T2 the signal goes up and down every 1 / TR = 0.5 Hz. The
    // steps of the line are far wider, and the spread of 0.03 Hz does not smooth it.
    let (p, t) = (train(2.0, 0.002), Tissue::water(1.0, 4.0, 3.0, 1.9));
    assert!(line(&p, &t, &Settings::default(), &[0.0, 40.0]).iter().all(Option::is_none));
}

#[test]
fn a_voxel_without_spread_or_in_motion_is_left_to_measure() {
    let p = train(0.01, 0.002);
    let still = Tissue::water(1.0, 1.0, 0.05, 0.05);
    assert!(line(&p, &still, &Settings::default(), &[0.0]).iter().all(Option::is_none));
    let moving = Settings { cycles: Some(1), velocity: [0.01, 0.0, 0.0], ..Settings::default() };
    let t = Tissue::water(1.0, 1.0, 0.05, 0.03);
    assert!(line(&p, &t, &moving, &[0.0]).iter().all(Option::is_none));
}
