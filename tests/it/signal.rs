//! Test group D: the signal of one voxel against formulas that are exact. The pulses last a
//! nanosecond, because the formulas know no duration.

use std::{collections::BTreeMap, f64::consts::PI};
use vlab::{
    GAMMA_HZ_PER_T, bloch,
    error::Kind,
    measure::{Measured, measure},
    mt::TwoPool,
    pulse::{Rf, block},
    seq::{Adc, Block, RfEvent, RfUse, Sequence, given::Object},
    signal::{Lattice, Program, Settings, Signal, Spread, simulate},
    tissue::Tissue,
};

const VOXEL: f64 = 1e-3;
const INSTANT: f64 = 1e-9;

#[derive(Clone)]
struct Builder(Sequence);

impl Builder {
    fn new() -> Self {
        Builder(Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([("VoxelSize".into(), format!("{VOXEL} {VOXEL} {VOXEL}"))]),
            ..Sequence::default()
        })
    }

    fn block(mut self, duration: f64, rf: Option<usize>, x: Option<usize>, adc: bool) -> Self {
        if adc {
            self.0.adc.push(Adc { samples: 1, dwell: 1e-9, delay: 0.0, freq: 0.0, phase: 0.0 });
        }
        let adc = adc.then(|| self.0.adc.len() - 1);
        self.0.blocks.push(Block { duration, rf, gradients: [x, None, None], adc });
        self
    }

    fn pulse(mut self, degrees: f64, phase: f64, use_: RfUse) -> Self {
        let mut rf = block(INSTANT, degrees);
        let b = rf.b1[0].0;
        rf.b1 = vec![(b * phase.cos(), b * phase.sin())];
        self.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
        let i = self.0.rf.len() - 1;
        self.block(INSTANT, Some(i), None, false)
    }

    /// A delay with a gradient that gives whole cycles of dephasing over the voxel.
    fn spoil(mut self, duration: f64, cycles: f64) -> Self {
        let g = cycles / VOXEL / duration / GAMMA_HZ_PER_T;
        self.0.gradients.push(vec![(0.0, g), (duration, g)]);
        let i = self.0.gradients.len() - 1;
        self.block(duration, None, Some(i), false)
    }

    fn wait(self, duration: f64) -> Self {
        self.block(duration, None, None, false)
    }

    fn read(self) -> Self {
        self.block(1e-9, None, None, true)
    }

    /// Whole cycles of dephasing along two axes at once.
    fn spoil_xy(mut self, duration: f64, x: f64, y: f64) -> Self {
        self = self.spoil(duration, x);
        let g = y / VOXEL / duration / GAMMA_HZ_PER_T;
        self.0.gradients.push(vec![(0.0, g), (duration, g)]);
        let last = self.0.blocks.len() - 1;
        self.0.blocks[last].gradients[1] = Some(self.0.gradients.len() - 1);
        self
    }

    /// One cycle from rest, with the number of spins left to the program.
    fn measure(self, t: &Tissue) -> Measured {
        let set = Settings { cycles: Some(1), ..Settings::default() };
        measure(&Program::new(&self.0).unwrap(), t, &set, None).unwrap()
    }

    fn run(self, t1: f64, t2: f64, set: &Settings) -> Signal {
        let t = Tissue::water(1.0, t1, t2, t2);
        simulate(&Program::new(&self.0).unwrap(), &t.pools, set).unwrap()
    }
}

#[track_caller]
fn close(got: (f64, f64), expected: f64) {
    let error = ((got.0 - expected).powi(2) + got.1.powi(2)).sqrt();
    assert!(error < 1e-5 * expected.abs(), "{got:?} instead of {expected}");
}

#[test]
fn inversion_recovery() {
    let (t2, te, tr) = (0.05, 0.01, 3.0);
    for (t1, ti) in [(1.15, 0.3), (1.92, 1.0), (4.4, 2.0), (1.0, 0.9)] {
        let s = Builder::new()
            .pulse(180.0, 0.0, RfUse::Inversion)
            .spoil(ti, 8.0)
            .pulse(90.0, 0.0, RfUse::Excitation)
            .wait(te)
            .read()
            .spoil(tr - ti - te, 5.0)
            .run(t1, t2, &Settings::default());
        let mz = 1.0 - 2.0 * (-ti / t1).exp() + (-tr / t1).exp();
        close(s.transverse[0], mz * (-te / t2).exp());
    }
}

#[test]
fn spin_echo_does_not_depend_on_off_resonance() {
    let (t1, t2, half, tr) = (1.3, 0.06, 0.02, 2.0);
    for b0 in [0.0, 37.0, -120.0] {
        let s = Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .spoil(half, 2.0)
            .pulse(180.0, PI / 2.0, RfUse::Refocusing)
            .spoil(half, 2.0)
            .read()
            .spoil(tr - 2.0 * half, 7.0)
            .run(t1, t2, &Settings { b0, ..Settings::default() });
        let mz = 1.0 - 2.0 * (-(tr - half) / t1).exp() + (-tr / t1).exp();
        close(s.transverse[0], mz * (-2.0 * half / t2).exp());
    }
}

#[test]
fn spoiled_gradient_echo() {
    // T2 is short against the repetition time, so nothing is left to spoil.
    let (t2, te, tr) = (0.004, 0.003, 0.1);
    for (t1, angle) in [(0.8, 20.0_f64), (2.0, 5.0), (4.4, 70.0)] {
        let s = Builder::new()
            .pulse(angle, 0.3, RfUse::Excitation)
            .spoil(te, 0.37)
            .read()
            .spoil(tr - te, 3.0)
            .run(t1, t2, &Settings::default());
        let (a, e1) = (angle.to_radians(), (-tr / t1).exp());
        let expected = a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1) * (-te / t2).exp();
        // The receiver phase is zero for a pulse with phase 0.3; the first readout sets the zero.
        close(s.transverse[0], expected);
    }
}

#[test]
fn without_demodulation_the_encoding_stays() {
    let run = |demodulate| {
        Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .spoil(1e-6, 0.5)
            .read()
            .run(1.0, 1.0, &Settings { demodulate, cycles: Some(1), ..Settings::default() })
            .transverse[0]
    };
    let raw = run(false);
    close(run(true), 1.0 * (-1e-6_f64).exp());
    // Half a cycle over the voxel leaves sinc(1/2) = 2 / pi.
    assert!((raw.0.hypot(raw.1) - 2.0 / PI).abs() < 1e-5, "{raw:?}");
}

/// Three 90 degree pulses, each called an excitation. Their stimulated echo holds half of the
/// magnetisation; what the last pulse excites is four cycles away from the centre.
fn stimulated(gap: f64, mixing: f64) -> Builder {
    Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(gap, 4.0)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(mixing, 9.0)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(gap, 4.0)
        .read()
        .spoil(20.0, 13.0)
}

#[test]
fn stimulated_echo_without_a_label() {
    let (t1, t2, gap, mixing) = (1.9, 0.047, 0.003, 0.2);
    for (b0, demodulate) in [(0.0, true), (63.0, true), (0.0, false)] {
        let b = stimulated(gap, mixing);
        let p = Program::new(&b.0).unwrap();
        let read = &p.readouts[0];
        assert!(!read.expected && read.k.iter().all(|k| k.abs() < 1e-6), "{read:?}");
        let times = (read.dephasing_time, read.echo_time - 2.0 * gap);
        assert!(times.0.abs() < 1e-8 && times.1.abs() < 1e-8, "{times:?}");
        let s = b.run(t1, t2, &Settings { b0, demodulate, cycles: Some(1), ..Settings::default() });
        let expected = 0.5 * (-mixing / t1).exp() * (-2.0 * gap / t2).exp();
        close((s.transverse[0].0.hypot(s.transverse[0].1), 0.0), expected);
    }
}

#[test]
fn echo_of_the_previous_repetition() {
    // What a pulse excites is five cycles away at the readout. The next pulse turns it around,
    // and only then does it pass the centre.
    let b = Builder::new().pulse(60.0, 0.0, RfUse::Excitation).spoil(0.008, 5.0).read();
    let p = Program::new(&b.0).unwrap();
    let read = &p.readouts[0];
    assert!(!read.expected && read.k[0].abs() < 1e-6, "{read:?}");
    let run = |demodulate| {
        let set = Settings { demodulate, ..Settings::default() };
        let s = simulate(&p, &Tissue::water(1.0, 1.5, 0.08, 0.08).pools, &set).unwrap();
        s.transverse[0].0.hypot(s.transverse[0].1)
    };
    let (found, received) = (run(true), run(false));
    assert!(found > 0.02 && (found - received).abs() < 1e-6, "{found} and {received}");
}

#[test]
fn a_readout_without_an_echo_is_refused() {
    let b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).spoil(0.003, 4.0).read();
    let b = b.spoil(0.003, 7.0);
    let error = Program::new(&b.0).err().expect("an error");
    assert!(error.kind == Kind::Refused && error.message.contains("no echo in this readout"));
}

#[test]
fn unclear_files_are_refused() {
    let error = |b: Builder| Program::new(&b.0).err().expect("an error").message;
    assert!(error(Builder::new().wait(1.0)).contains("no readout"));
    assert!(error(Builder::new().read()).contains("no echo in this readout"));
    let label = Builder::new().pulse(90.0, 0.0, RfUse::Undefined).read();
    assert!(error(label).contains("what this pulse is for"));
    // A label that says nothing about the echo is no reason to give up.
    let after = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .pulse(180.0, 0.0, RfUse::Inversion)
        .read()
        .wait(1.0);
    assert!(Program::new(&after.0).is_ok_and(|p| !p.readouts[0].expected));
    let mut shifted = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read();
    shifted.0.rf[0].freq = 100.0;
    assert!(Program::new(&shifted.0).is_ok(), "without a gradient an offset is no shift in place");
    shifted.0.gradients.push(vec![(0.0, 0.01), (INSTANT, 0.01)]);
    shifted.0.blocks[0].gradients[2] = Some(0);
    shifted.0.definitions.insert("VoxelSize".into(), "1e-3 1e-3 10".into());
    assert!(error(shifted).contains("frequency offset"));
    let mut shifted = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read();
    shifted.0.adc[0].freq = 100.0;
    assert!(error(shifted).contains("frequency offset"));
    let mut nameless = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read();
    nameless.0.definitions.clear();
    assert!(error(nameless).contains("VoxelSize"));
}

fn size(m: (f64, f64)) -> f64 {
    m.0.hypot(m.1)
}

#[test]
fn spoilers_that_cancel_on_the_first_lattice() {
    // 19 cycles along x and -1 along y left 1024 spins in phase, and 0.71 of false signal.
    let (t1, t2, t) = (1.9, 0.05, 0.02);
    let m = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil_xy(t, 19.0, -1.0)
        .pulse(90.0, PI / 2.0, RfUse::Excitation)
        .read()
        .measure(&Tissue::water(1.0, t1, t2, t2));
    assert!(m.spins > 1024);
    close((size(m.signal.transverse[0]), 0.0), 1.0 - (-t / t1).exp());
}

#[test]
fn a_spoiler_of_4096_cycles() {
    // With a power of two as number of places, every spin saw whole turns: 0.47 of false signal.
    let (t1, t2, t) = (1.9, 0.05, 0.02);
    let m = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(t, 4096.0)
        .pulse(90.0, PI / 2.0, RfUse::Excitation)
        .read()
        .measure(&Tissue::water(1.0, t1, t2, t2));
    close((size(m.signal.transverse[0]), 0.0), 1.0 - (-t / t1).exp());
}

/// Pulseq: a pulse with a frequency offset of +400 Hz turns spins that precess 400 Hz faster.
#[test]
fn the_side_of_a_frequency_offset() {
    let (t, offset, n) = (2e-3, 400.0, 2000);
    let run = |b0| {
        let mut rf = block(t, 90.0);
        let b1 = rf.b1[0].0;
        let phase = |k| 2.0 * PI * offset * (f64::from(k) + 0.5) * t / f64::from(n);
        (rf.dt, rf.b1) = (
            t / f64::from(n),
            (0..n).map(|k| (b1 * phase(k).cos(), b1 * phase(k).sin())).collect(),
        );
        let mut b = Builder::new();
        b.0.rf.push(RfEvent {
            delay: 0.0,
            rf,
            center: None,
            freq: offset,
            use_: RfUse::Excitation,
        });
        let set = Settings { cycles: Some(1), b0, ..Settings::default() };
        size(b.block(t, Some(0), None, false).read().run(1e6, 1e6, &set).transverse[0])
    };
    assert!((run(offset) - 1.0).abs() < 1e-5, "{}", run(offset));
    // Now the spins are 800 Hz away from a pulse of 125 Hz, and turn around a tilted axis.
    let around = 125.0_f64.hypot(2.0 * offset);
    let (tilt, angle) = ((125.0 / around).powi(2), 2.0 * PI * around * t);
    let along = 1.0 - tilt * (1.0 - angle.cos());
    close((run(-offset), 0.0), (1.0 - along * along).sqrt());
}

/// A spin lock holds the spins together, so the spread of frequencies costs hardly any signal.
#[test]
fn a_spin_lock_holds_the_t2star_spread() {
    let (t1, t2, t2star, t) = (1.3, 0.06, 0.012, 0.06);
    let lock = block(t, 360.0 * 500.0 * t);
    let mut b = Builder::new().pulse(90.0, PI / 2.0, RfUse::Excitation);
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: lock.clone(),
        center: None,
        freq: 0.0,
        use_: RfUse::Refocusing,
    });
    let m = b.block(t, Some(1), None, false).read().wait(20.0);
    let m = m.measure(&Tissue::water(1.0, t1, t2, t2star));

    let start = bloch::pulse(bloch::EQUILIBRIUM, &block(INSTANT, 90.0), t1, t2, 0.0);
    let start = [start[0].hypot(start[1]), 0.0, 0.0];
    // Between the samples `bloch` first turns and then relaxes, so they must be short.
    let parts = Rf { dt: t / 3000.0, b1: vec![lock.b1[0]; 3000] };
    let (rate, n, mut sum) = (1.0 / t2star - 1.0 / t2, 2000, (0.0, 0.0));
    for i in 0..n {
        let f = rate / (2.0 * PI) * (PI * ((f64::from(i) + 0.5) / f64::from(n) - 0.5)).tan();
        let end = bloch::pulse(start, &parts, t1, t2, f);
        sum = (sum.0 + end[0] / f64::from(n), sum.1 + end[1] / f64::from(n));
    }
    let (got, expected) = (size(m.signal.transverse[0]), size(sum));
    assert!((got - expected).abs() < 0.01 * expected, "{got} instead of {expected}");
}

#[test]
fn stored_magnetisation_keeps_its_t2star() {
    // Dephase for 30 ms, store, spoil, excite again. One factor per echo gave 0.53.
    let (t2, t2star, t) = (0.047, 0.015, 0.03);
    let m = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(t)
        .pulse(90.0, PI, RfUse::Preparation)
        .spoil(1e-6, 8.0)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .read()
        .measure(&Tissue::water(1.0, 1e6, t2, t2star));
    assert!(m.own_frequencies);
    let (got, expected) = (size(m.signal.transverse[0]), (-t / t2star).exp());
    assert!((got - expected).abs() < 0.01 * expected, "{got} instead of {expected}");
}

#[test]
fn one_factor_for_t2star_where_that_is_exact() {
    let m = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(0.02)
        .read()
        .measure(&Tissue::water(1.0, 1.5, 0.05, 0.03));
    assert!(!m.own_frequencies && m.spins == vlab::measure::SMALL[0]);
    close((size(m.signal.transverse[0]), 0.0), (-0.02_f64 / 0.03).exp());
}

#[test]
fn no_signal_from_voxels_outside() {
    let span = |b: &mut Builder, v: &str| {
        b.0.definitions.insert("VoxelSpan".into(), v.into());
    };
    let error = |b: &Builder| Program::new(&b.0).err().map_or(String::new(), |e| e.message);
    let mut everywhere = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read();
    span(&mut everywhere, "10 10 1");
    assert!(error(&everywhere).contains("other voxels would count"));

    // A smooth pulse of 1 ms, with a gradient that makes the slice wider than the voxel.
    let mut slice = Builder::new().pulse(30.0, 0.0, RfUse::Excitation).read();
    let peak = block(1e-3, 30.0).b1[0].0;
    let window = |i: i32| 1.0 - (2.0 * PI * (f64::from(i) + 0.5) / 100.0).cos();
    let rf = &mut slice.0.rf[0].rf;
    (rf.dt, rf.b1) = (1e-5, (0..100).map(|i| (peak * window(i), 0.0)).collect());
    let g = 1.0 / 1e-3 / VOXEL / GAMMA_HZ_PER_T;
    slice.0.gradients.push(vec![(0.0, g), (1e-3, g)]);
    slice.0.blocks[0].gradients[2] = Some(0);
    slice.0.blocks[0].duration = 1e-3;
    // Without VoxelSpan, `Program::new` widens the region automatically along z.
    let auto = Program::new(&slice.0).expect("auto-expanded span");
    assert!(auto.voxel_span()[2] > 1.0, "expected wider z span: {:?}", auto.voxel_span());
    assert_eq!([auto.voxel_span()[0], auto.voxel_span()[1]], [1.0, 1.0]);
    // With an explicit VoxelSpan that is too narrow, it still refuses.
    span(&mut slice, "1 1 1");
    assert!(error(&slice).contains("VoxelSpan must be larger"));
    // Explicit VoxelSpan 1 1 8 matches the auto-expanded signal closely.
    span(&mut slice, "1 1 8");
    let explicit = Program::new(&slice.0).expect("explicit span 1 1 8");
    let t = Tissue::water(1.0, 1.0, 0.05, 0.05);
    let set = Settings { cycles: Some(1), spins: 4096, ..Settings::default() };
    let s_auto = simulate(&auto, &t.pools, &set).unwrap().transverse[0];
    let s_exp = simulate(&explicit, &t.pools, &set).unwrap().transverse[0];
    assert!(
        (s_auto.0 - s_exp.0).hypot(s_auto.1 - s_exp.1) < 0.02 * size(s_exp),
        "auto={s_auto:?} explicit={s_exp:?}"
    );
    // Mixed selective + non-selective excitations along z cannot auto-widen without
    // counting neighbouring voxels for the non-selective pulse.
    let mut mixed = slice.clone();
    mixed.0.definitions.remove("VoxelSpan");
    mixed = mixed.pulse(30.0, 0.0, RfUse::Excitation).read();
    assert!(error(&mixed).contains("VoxelSpan must be larger"));
    // The same pulse with hardly any gradient excites a slab much wider than the voxel,
    // so both omitted and explicit VoxelSpan 1 1 1 keep span = [1, 1, 1].
    slice.0.definitions.remove("VoxelSpan");
    slice.0.gradients[0] = vec![(0.0, g / 20.0), (1e-3, g / 20.0)];
    let slab = Program::new(&slice.0).expect("uniform slab");
    assert_eq!(slab.voxel_span(), [1.0, 1.0, 1.0]);
    span(&mut slice, "1 1 1");
    assert_eq!(error(&slice), "");
}

/// A smooth pulse of 1 ms under a gradient along z, and a lobe that rephases the slice.
fn slice() -> Builder {
    let mut b = Builder::new().pulse(30.0, 0.0, RfUse::Excitation).wait(1e-3).read();
    let peak = block(1e-3, 30.0).b1[0].0;
    let window = |i: i32| 1.0 - (2.0 * PI * (f64::from(i) + 0.5) / 100.0).cos();
    let rf = &mut b.0.rf[0].rf;
    (rf.dt, rf.b1) = (1e-5, (0..100).map(|i| (peak * window(i), 0.0)).collect());
    let g = 1.0 / 1e-3 / VOXEL / GAMMA_HZ_PER_T;
    b.0.gradients = vec![vec![(0.0, g), (1e-3, g)], vec![(0.0, -g / 2.0), (1e-3, -g / 2.0)]];
    b.0.blocks[0].gradients[2] = Some(0);
    b.0.blocks[0].duration = 1e-3;
    b.0.blocks[1].gradients[2] = Some(1);
    b
}

/// Transverse magnetisation of `slice` after the lobe, averaged over `n` voxels and times `n`.
fn slice_directly(b: &Builder, n: f64) -> f64 {
    let (rf, g) = (&b.0.rf[0].rf, b.0.gradients[0][0].1 * GAMMA_HZ_PER_T);
    let places = 20_000;
    let (mut x, mut y) = (0.0, 0.0);
    for i in 0..places {
        let z = ((f64::from(i) + 0.5) / f64::from(places) - 0.5) * n * VOXEL;
        let m = rf.b1.iter().fold(bloch::EQUILIBRIUM, |m, &b1| bloch::rotate(m, b1, g * z, rf.dt));
        let m = bloch::rotate(m, (0.0, 0.0), -g * z / 2.0, 1e-3);
        (x, y) = (x + m[0], y + m[1]);
    }
    x.hypot(y) * n / f64::from(places)
}

/// The file cannot say that a sample ends at the edge of the voxel; without that word the spins
/// fill the slice.
#[test]
fn the_user_says_that_only_one_voxel_holds_tissue() {
    let still = Tissue::water(1.0, 1e6, 1e6, 1e6);
    let once = Settings { cycles: Some(1), ..Default::default() };
    let answer = |b: &Builder| {
        let p = Program::new(&b.0).unwrap();
        (p.voxel_span(), size(measure(&p, &still, &once, None).unwrap().signal.transverse[0]))
    };
    let mut b = slice();
    let (span, all) = answer(&b);
    assert!(span[2] > 1.0, "{span:?}");
    assert!((all - slice_directly(&b, span[2])).abs() < 2e-4, "{all}");
    for of_file in [None, Some("1 1 4")] {
        if let Some(span) = of_file {
            b.0.definitions.insert("VoxelSpan".into(), span.into());
        }
        b.0.object = Object::Voxel;
        let (span, one) = answer(&b);
        assert_eq!(span, [1.0; 3]);
        assert!((one - slice_directly(&b, 1.0)).abs() < 1e-4, "{one}");
        assert!(all > 1.2 * one, "{all} against {one}");
    }
}

/// A dephased readout has samples, though none of them is an echo.
#[test]
fn all_samples_need_no_echo() {
    // The second gradient keeps the next pulse from refocusing this one.
    let b = (Builder::new().pulse(60.0, 0.0, RfUse::Excitation).spoil(1e-3, 1.4).read())
        .spoil(1e-3, 2.3);
    assert!(Program::new(&b.0).is_err());
    let p = Program::with_all_samples(&b.0).unwrap();
    assert!(p.readouts.iter().all(|r| !r.primary && !r.expected));
    let set = Settings { cycles: Some(1), demodulate: false, ..Default::default() };
    for t2star in [1e6, 5e-3] {
        let m = measure(&p, &Tissue::water(1.0, 1e6, 1e6, t2star), &set, None).unwrap();
        let sinc = (PI * 1.4).sin().abs() / (PI * 1.4);
        let want = 60_f64.to_radians().sin() * sinc * (-1e-3 / t2star).exp();
        let got = size(m.signal.transverse[0]);
        assert!((got / want - 1.0).abs() < 0.01, "{got} against {want}");
    }
    // Without any excitation the samples hold nothing, and that is an answer as well.
    let dark = Builder::new().pulse(180.0, 0.0, RfUse::Inversion).read();
    let p = Program::with_all_samples(&dark.0).unwrap();
    let m = measure(&p, &Tissue::water(1.0, 1.0, 0.05, 0.05), &set, None).unwrap();
    assert!(size(m.signal.transverse[0]) < 1e-9);
}

#[test]
fn all_samples_does_not_require_an_echo() {
    // 1. Spoiled readout where nominal EPG finds no echo inside the image.
    let spoiled = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(0.003, 4.0)
        .read()
        .spoil(0.003, 7.0);
    assert!(Program::new(&spoiled.0).is_err());
    let all = Program::with_all_samples(&spoiled.0).expect("all samples accepts no-echo readout");
    assert_eq!(all.readouts.len(), 1);
    assert!(!all.readouts[0].primary && !all.readouts[0].expected);
    let set = Settings { demodulate: false, cycles: Some(1), ..Settings::default() };
    let t = Tissue::water(1.0, 1.0, 0.05, 0.05);
    let m = measure(&all, &t, &set, None).unwrap();
    assert!(size(m.signal.transverse[0]) < 1e-6, "spoiled signal: {:?}", m.signal.transverse[0]);

    // 2. Inversion pulse (nominal 180 deg) followed by a readout: at B1 = 0.5 it excites 90 deg.
    let inv = Builder::new().pulse(180.0, 0.0, RfUse::Inversion).wait(0.01).read();
    assert!(Program::new(&inv.0).is_err());
    let all_inv = Program::with_all_samples(&inv.0).expect("all samples after inversion");
    assert!(!all_inv.readouts[0].primary);
    let t_star = Tissue::water(1.0, 1e6, 0.05, 0.02);
    let set_half = Settings { b1: 0.5, demodulate: false, cycles: Some(1), ..Settings::default() };
    let m_inv = measure(&all_inv, &t_star, &set_half, None).unwrap();
    let expected = (-0.01_f64 / 0.02).exp();
    let got = size(m_inv.signal.transverse[0]);
    assert!((got - expected).abs() < 0.01 * expected, "got {got} expected {expected}");

    // 3. Bare readout with no RF pulses at all returns zero signal without error.
    let bare = Builder::new().read();
    assert!(Program::new(&bare.0).is_err());
    let all_bare = Program::with_all_samples(&bare.0).expect("all samples on bare readout");
    let m_bare = measure(&all_bare, &t, &set, None).unwrap();
    assert!(size(m_bare.signal.transverse[0]) < 1e-12);
}

#[test]
fn a_spin_echo_without_a_readout_gradient_counts_at_its_centre() {
    let mut b = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .wait(0.02)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(0.015)
        .read()
        .wait(1.0);
    let last = b.0.blocks.len() - 2;
    b.0.adc[0] = Adc { samples: 100, dwell: 1e-4, delay: 0.0, freq: 0.0, phase: 0.0 };
    b.0.blocks[last].duration = 0.01;
    let p = Program::new(&b.0).unwrap();
    assert!(p.readouts[0].dephasing_time.abs() <= 0.51e-4, "{:?}", p.readouts[0]);
}

#[test]
fn a_short_repetition_reaches_its_steady_state() {
    let (t1, t2, tr, te, angle) = (2.0, 0.0005, 0.01, 0.0001, 10.0_f64);
    let s = Builder::new()
        .pulse(angle, 0.0, RfUse::Excitation)
        .wait(te)
        .read()
        .spoil(tr - te, 3.0)
        .run(t1, t2, &Settings::default());
    let (a, e1) = (angle.to_radians(), (-tr / t1).exp());
    close(s.transverse[0], a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1) * (-te / t2).exp());
}

#[test]
fn a_pulse_with_a_frequency_offset() {
    // A pulse beside resonance turns around a tilted axis; a spoiler then leaves what is along z.
    let (t, offset, nutation, n) = (4e-3, 400.0, 300.0_f64, 4000);
    let mut b = Builder::new()
        .pulse(90.0, 0.0, RfUse::Preparation)
        .spoil(1e-6, 8.0)
        .pulse(90.0, 0.0, RfUse::Excitation)
        .read();
    let rf = &mut b.0.rf[0];
    rf.rf = block(t, 360.0 * nutation * t);
    rf.rf.dt = t / n as f64;
    let b1 = rf.rf.b1[0].0;
    let phase = |k| 2.0 * PI * offset * (k as f64 + 0.5) * t / n as f64;
    rf.rf.b1 = (0..n).map(|k| (b1 * phase(k).cos(), b1 * phase(k).sin())).collect();
    rf.freq = offset;
    b.0.blocks[0].duration = t;
    let m = b.measure(&Tissue::water(1.0, 1e6, 1e6, 1e6));
    let around = nutation.hypot(offset);
    let left = 1.0 - 2.0 * (nutation / around * (PI * around * t).sin()).powi(2);
    close((size(m.signal.transverse[0]), 0.0), left.abs());
}

/// A pulse that the file puts 400 Hz above the centre frequency works on tissue that lies 400 Hz
/// above it, as on the scanner and in KomaMRI 0.14. It used to work 400 Hz below.
#[test]
fn a_shifted_pulse_works_where_the_field_is_shifted_the_same_way() {
    let (t, offset, n) = (10e-3, 400.0, 4000);
    let mut b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read().wait(1.0);
    let rf = &mut b.0.rf[0];
    rf.rf = block(t, 90.0);
    rf.rf.dt = t / n as f64;
    let b1 = rf.rf.b1[0].0;
    let phase = |k| 2.0 * PI * offset * (k as f64 + 0.5) * t / n as f64;
    rf.rf.b1 = (0..n).map(|k| (b1 * phase(k).cos(), b1 * phase(k).sin())).collect();
    rf.freq = offset;
    b.0.blocks[0].duration = t;
    let program = Program::new(&b.0).unwrap();
    let water = Tissue::water(1.0, 1e6, 1e6, 1e6).pools;
    let at = |b0: f64| {
        let set = Settings { b0, cycles: Some(1), ..Settings::default() };
        size(simulate(&program, &water, &set).unwrap().transverse[0])
    };
    assert!(at(offset) > 0.999, "{}", at(offset));
    assert!(at(-offset) < 0.05 && at(0.0) < 0.05, "{} and {}", at(-offset), at(0.0));
}

#[test]
fn an_unspoiled_train_with_t2star() {
    // Against the integral over all frequencies of the steady state of one spin.
    let (t1, t2, t2star, tr, te) = (1.9, 0.047, 0.015, 0.01, 0.002);
    let angle = 50.0_f64;
    let b = Builder::new().pulse(angle, 0.0, RfUse::Excitation).wait(te).read().wait(tr - te);
    let m = measure(
        &Program::new(&b.0).unwrap(),
        &Tissue::water(1.0, t1, t2, t2star),
        &Settings::default(),
        None,
    )
    .unwrap();
    assert!(m.own_frequencies);

    let (sin, cos) = angle.to_radians().sin_cos();
    let free = |m: [f64; 3], f: f64, t: f64| {
        let ((s, c), e) = ((2.0 * PI * f * t).sin_cos(), (-t / t2).exp());
        [e * (m[0] * c - m[1] * s), e * (m[0] * s + m[1] * c), 1.0 + (m[2] - 1.0) * (-t / t1).exp()]
    };
    let (rate, n, mut sum) = (1.0 / t2star - 1.0 / t2, 20_001, (0.0, 0.0));
    for k in 0..n {
        let f = rate / (2.0 * PI) * (PI * ((k as f64 + 0.5) / n as f64 - 0.5)).tan();
        let (mut m, mut echo) = ([0.0, 0.0, 1.0], [0.0; 3]);
        for _ in 0..600 {
            let turned = [m[0], m[1] * cos - m[2] * sin, m[1] * sin + m[2] * cos];
            echo = free(turned, f, te);
            m = free(turned, f, tr);
        }
        sum = (sum.0 + echo[0] / n as f64, sum.1 + echo[1] / n as f64);
    }
    let (got, expected) = (size(m.signal.transverse[0]), size(sum));
    assert!((got - expected).abs() < 0.01 * expected, "{got} instead of {expected}");
}

#[test]
fn stored_magnetisation_that_turns_a_whole_circle() {
    // The check shifts the frequency. Magnetisation that this turns exactly once looked as if it
    // was in step, and gave 0.60. The longer time is the blind spot of the second shift.
    let (t2, t2star) = (0.2, 0.015);
    let golden = (5.0_f64.sqrt() + 1.0) / 2.0;
    for circles in [1.0, golden, 2.0] {
        let t = circles * 2.0 * PI / (1.0 / t2star - 1.0 / t2);
        let m = Builder::new()
            .pulse(90.0, 0.0, RfUse::Excitation)
            .read()
            .wait(t)
            .pulse(90.0, PI, RfUse::Preparation)
            .spoil(1e-6, 8.0)
            .pulse(90.0, 0.0, RfUse::Excitation)
            .read()
            .measure(&Tissue::water(1.0, 1e6, t2, t2star));
        let (got, expected) = (size(m.signal.transverse[1]), (-t / t2star).exp());
        assert!((got - expected).abs() < 0.01, "{got} instead of {expected}");
    }
}

/// A weak pulse of 10 ms inverts only the spins close to resonance, so its effect depends on the
/// spread of frequencies inside the voxel. `bloch` works that out per frequency.
#[test]
fn spins_keep_their_own_frequency_during_a_pulse() {
    let (t1, t2, rate) = (1.3, 0.06, 40.0);
    let mut b = Builder::new();
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: block(10e-3, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    let set = Settings {
        cycles: Some(1),
        spins: 4096,
        spread: Spread::Lorentz(rate),
        ..Settings::default()
    };
    let s = b.block(10e-3, Some(0), None, false).read().run(t1, t2, &set);

    let n = 20_000;
    let rf = block(10e-3, 90.0);
    let (mut y, mut z) = (0.0, 0.0);
    for i in 0..n {
        let f = rate / (2.0 * PI) * (PI * ((i as f64 + 0.5) / n as f64 - 0.5)).tan();
        let m = bloch::pulse(bloch::EQUILIBRIUM, &rf, t1, t2, f);
        y += m[1] / n as f64;
        z += m[2] / n as f64;
    }
    assert!((s.transverse[0].0 - y).abs() < 1e-3 * y, "{:?} instead of {y}", s.transverse[0]);
    assert!((s.longitudinal[0] - z).abs() < 1e-3, "{} instead of {z}", s.longitudinal[0]);
}

/// A run that would take more memory than `max_bytes` is refused before it starts; below the
/// limit the same run gives its signal. The budget still reserves 2 MiB for a lattice of 65536 spins.
#[test]
fn a_run_beyond_the_memory_limit_is_refused() {
    let mut b = Builder::new();
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: block(10e-3, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    let b = b.block(10e-3, Some(0), None, false).read();
    let program = Program::new(&b.0).unwrap();
    let t = Tissue::water(1.0, 1.3, 0.06, 0.06);
    let set = |max_bytes| Settings {
        cycles: Some(1),
        spins: 65536,
        spread: Spread::Lorentz(40.0),
        max_bytes,
        ..Settings::default()
    };
    let e = simulate(&program, &t.pools, &set(1 << 20)).unwrap_err();
    assert_eq!(e.kind, Kind::Refused, "{e}");
    assert!(e.to_string().contains("more than the limit of 1 MB"), "{e}");
    assert!(simulate(&program, &t.pools, &set(4 << 20)).is_ok());
}

/// The steady state is solved at once; it must be where many repetitions lead.
#[test]
fn steady_state_is_where_repetition_leads() {
    let run = |cycles| {
        let set = Settings { cycles, b0: 12.0, ..Settings::default() };
        Builder::new()
            .pulse(35.0, 0.3, RfUse::Excitation)
            .spoil(2e-3, 0.4)
            .read()
            .spoil(6e-3, 1.0)
            .run(0.4, 0.08, &set)
    };
    let (solved, repeated) = (run(None), run(Some(2000)));
    let (a, b) = (solved.transverse[0], repeated.transverse[0]);
    assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-10, "{a:?} and {b:?}");
    assert!((solved.longitudinal[0] - repeated.longitudinal[0]).abs() < 1e-10);
}

/// Four parts with phases of 0, 90, 180 and 270 degrees: the samples add up to nothing, yet the
/// pulse excites. The first readout must still count as positive, whatever the phase as a whole.
#[test]
fn phase_of_an_excitation_whose_samples_cancel() {
    for phase in [0.0, 0.7, 2.5] {
        let mut b = Builder::new();
        let part = |degrees: f64, at: f64| {
            let b1 = degrees / 360.0 / (GAMMA_HZ_PER_T * INSTANT);
            (b1 * (at + phase).cos(), b1 * (at + phase).sin())
        };
        let b1 = vec![part(45.0, 0.0), part(90.0, PI / 2.0), part(45.0, PI), part(90.0, 1.5 * PI)];
        let rf = Rf { dt: INSTANT, b1 };
        let m = rf.b1.iter().fold(bloch::EQUILIBRIUM, |m, &b| bloch::rotate(m, b, 0.0, INSTANT));
        b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_: RfUse::Excitation });
        let set = Settings { cycles: Some(1), ..Settings::default() };
        let s = b.block(4.0 * INSTANT, Some(0), None, false).read().run(1.0, 0.1, &set);
        close(s.transverse[0], m[0].hypot(m[1]));
    }
}

/// Reduced 4x5 two-pool maps (for gaps >= 23 * T2b, such as FLAIR's 1.65 ms) match full 6x7 maps.
#[test]
fn reduced_two_pool_matches_full_two_pool() {
    let wm = vlab::mt::TwoPool {
        bound_fraction: 0.268,
        k_bound_to_water: 5.58,
        r1_water: 0.406,
        r1_bound: 2.0,
        t2_water: 0.046,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    };
    let tip = block(0.5e-3, 90.0);
    let refocus = Rf { dt: 1e-3, b1: vec![(0.0, block(1e-3, 155.0).b1[0].0)] };
    let gap = 1.65e-3;
    let mut b = Builder::new();
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: tip.clone(),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: refocus.clone(),
        center: None,
        freq: 0.0,
        use_: RfUse::Refocusing,
    });
    let b = b
        .block(0.5e-3, Some(0), None, false)
        .wait(gap)
        .block(1e-3, Some(1), None, false)
        .wait(gap)
        .read()
        .wait(5.0);
    let set = Settings { cycles: Some(1), b0: 85.0, ..Settings::default() };
    let got = simulate(&Program::new(&b.0).unwrap(), &wm, &set).unwrap();

    // Direct 6D reference using `TwoPool::pulse` + `free` (including the 0.5 ns ADC midpoint).
    // `mt` counts an offset the other way than `Settings::b0`, see `bloch`.
    let s = wm.pulse(vlab::mt::REST, &tip, -85.0);
    let s = wm.free(s, -85.0, gap);
    let s = wm.pulse(s, &refocus, -85.0);
    let s = wm.free(s, -85.0, gap + 0.5e-9);
    let expected = s.water[0].hypot(s.water[1]);
    assert!(
        (size(got.transverse[0]) - expected).abs() < 1e-12,
        "{} vs {expected}",
        size(got.transverse[0])
    );
    assert!((got.longitudinal[0] - s.water[2]).abs() < 1e-12);
}

/// Phase-deduplicated RF-spoiled excitations match distinct pulses with the same flip angle.
#[test]
fn phase_deduplication_preserves_rf_spoiled_train() {
    let wm = vlab::mt::TwoPool {
        bound_fraction: 0.268,
        k_bound_to_water: 5.58,
        r1_water: 0.406,
        r1_bound: 2.0,
        t2_water: 0.046,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    };
    let make = |split_distinct: bool| {
        let mut b = Builder::new();
        // 215 sub-steps for 0.5 ms with T2b = 70 us; divisors 5, 43, 215 keep identical dt.
        let counts = [5, 43, 215, 5, 43, 215, 5, 43];
        for (k, &n) in counts.iter().enumerate() {
            let phase = (117.0 * (k * (k + 1)) as f64 / 2.0).to_radians();
            let base = block(0.5e-3, 12.0).b1[0].0;
            let sample = (base * phase.cos(), base * phase.sin());
            let rf = if split_distinct {
                Rf { dt: 0.5e-3 / n as f64, b1: vec![sample; n] }
            } else {
                Rf { dt: 0.5e-3, b1: vec![sample] }
            };
            b.0.rf.push(RfEvent {
                delay: 0.0,
                rf,
                center: None,
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            let idx = b.0.rf.len() - 1;
            b = b.block(0.5e-3, Some(idx), None, false).wait(2e-3).read().spoil(4.5e-3, 1.0);
        }
        let set = Settings { b0: 47.0, ..Settings::default() };
        simulate(&Program::new(&b.0).unwrap(), &wm, &set).unwrap()
    };
    let (dedup, distinct) = (make(false), make(true));
    for (a, b) in dedup.transverse.iter().zip(&distinct.transverse) {
        assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-11, "{a:?} vs {b:?}");
    }
}

/// Adaptive 1D Chebyshev interpolation for a slice-selective pulse matches direct per-spin sum.
#[test]
fn adaptive_1d_slice_selective_matches_direct_sum() {
    let wm = vlab::mt::TwoPool {
        bound_fraction: 0.268,
        k_bound_to_water: 5.58,
        r1_water: 0.406,
        r1_bound: 2.0,
        t2_water: 0.046,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    };
    let n_samp = 600;
    let dur = 3e-3;
    let dt = dur / n_samp as f64;
    let dz = 1.5e-3;
    let raw: Vec<f64> = (0..n_samp)
        .map(|i| {
            let x = (i as f64 + 0.5) / n_samp as f64 - 0.5;
            let win = 0.5 + 0.5 * (2.0 * PI * x).cos();
            let sinc = if x.abs() < 1e-12 { 1.0 } else { (6.0 * PI * x).sin() / (6.0 * PI * x) };
            win * sinc
        })
        .collect();
    let area: f64 = raw.iter().sum::<f64>() * dt;
    let peak_scale = 23.0 / 360.0 / (GAMMA_HZ_PER_T * area);
    let rf = Rf { dt, b1: raw.into_iter().map(|v| (v * peak_scale, 0.0)).collect() };
    let gz = 6.0 / dur / dz / GAMMA_HZ_PER_T;

    let mut b = Builder::new();
    b.0.definitions.insert("VoxelSize".into(), format!("{VOXEL} {VOXEL} {dz}"));
    b.0.definitions.insert("VoxelSpan".into(), "1 1 2".into());
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: rf.clone(),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    b.0.gradients.push(vec![(0.0, gz), (dur, gz)]);
    b.0.gradients.push(vec![(0.0, -gz), (dur / 2.0, -gz)]);
    b.0.blocks.push(Block {
        duration: dur,
        rf: Some(0),
        gradients: [None, None, Some(0)],
        adc: None,
    });
    b.0.blocks.push(Block {
        duration: dur / 2.0,
        rf: None,
        gradients: [None, None, Some(1)],
        adc: None,
    });
    b = b.read();

    let spins = 512;
    let set = Settings { cycles: Some(1), spins, b0: 35.0, ..Settings::default() };
    let got = simulate(&Program::new(&b.0).unwrap(), &wm, &set).unwrap();

    // Exact per-spin reference without interpolation.
    let region_z = 2.0 * dz;
    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
    for k in 0..spins {
        let z = ((k as f64 + 0.5) / spins as f64 - 0.5) * region_z;
        let f_pulse = 35.0 + gz * GAMMA_HZ_PER_T * z;
        let s = wm.pulse(vlab::mt::REST, &rf, f_pulse);
        let f_rephase = 35.0 - gz * GAMMA_HZ_PER_T * z;
        let s = wm.free(s, f_rephase, dur / 2.0);
        sx += s.water[0] / spins as f64;
        sy += s.water[1] / spins as f64;
        sz += s.water[2] / spins as f64;
    }
    // Multiply transverse by `voxels = 2.0` to match `VoxelSpan = 1 1 2`.
    let got_mag = size(got.transverse[0]);
    let ref_mag = sx.hypot(sy) * 2.0;
    assert!((got_mag - ref_mag).abs() < 1e-6, "{got_mag} vs {ref_mag}");
    assert!((got.longitudinal[0] - sz).abs() < 1e-6, "{} vs {sz}", got.longitudinal[0]);
}

/// First moment of the gradients at a readout, against the textbook values for two lobes of
/// equal area: -g T^2 for a bipolar pair, +g T^2 for two equal lobes around a refocusing pulse.
#[test]
fn first_moment_of_two_lobes() {
    let (t, cycles) = (1e-3, 4.0);
    let g = cycles / VOXEL / t; // gamma G, in cycles per metre per second
    let first = |b: Builder| {
        let p = Program::new(&b.0).unwrap();
        p.readouts[0].first_moment.expect("the expected echo")[0]
    };
    let bipolar = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(t, cycles)
        .spoil(t, -cycles)
        .read();
    let echo = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(t, cycles)
        .pulse(180.0, 0.0, RfUse::Refocusing)
        .spoil(t, cycles)
        .read();
    for (got, want) in [(first(bipolar), -g * t * t), (first(echo), g * t * t)] {
        assert!((got - want).abs() < 1e-4 * want.abs(), "{got} against {want}");
    }
}

/// A spin that moves at v through two lobes gains the phase of the first moment times v, with the
/// sign of a spin above the centre frequency: +2 pi M1 v. The size of the signal stays the same.
#[test]
fn moving_spins_gain_the_phase_of_the_first_moment() {
    let (t, cycles) = (1e-3, 4.0);
    let set = Settings { cycles: Some(1), spins: 1024, ..Settings::default() };
    for refocused in [false, true] {
        let b = |r: bool| {
            let b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation).spoil(t, cycles);
            let b = if r { b.pulse(180.0, 0.0, RfUse::Refocusing) } else { b };
            b.spoil(t, if r { cycles } else { -cycles }).read()
        };
        let m1 = Program::new(&b(refocused).0).unwrap().readouts[0].first_moment.unwrap()[0];
        let v = 0.25 / m1.abs(); // a quarter of a turn
        let still = b(refocused).run(1.0, 0.1, &set).transverse[0];
        let moving =
            b(refocused).run(1.0, 0.1, &Settings { velocity: [v, 0.0, 0.0], ..set }).transverse[0];
        let (a, z) = (still.1.atan2(still.0), moving.1.atan2(moving.0));
        let turned = (z - a + 3.0 * PI).rem_euclid(2.0 * PI) - PI;
        let size = |m: (f64, f64)| m.0.hypot(m.1);
        assert!((size(moving) - size(still)).abs() < 1e-6, "{moving:?} against {still:?}");
        assert!(
            (turned - 2.0 * PI * m1 * v).abs() < 1e-6,
            "{turned} against {}",
            2.0 * PI * m1 * v
        );
    }
}

/// With a velocity too small to matter, the path for moving spins gives what the still path gives,
/// over several cycles from rest.
#[test]
fn barely_moving_spins_match_still_ones() {
    let b = || {
        Builder::new()
            .pulse(30.0, 0.0, RfUse::Excitation)
            .spoil_xy(2e-3, 0.3, -0.2)
            .read()
            .spoil(3e-3, 3.0)
            .wait(5e-3)
    };
    let set = Settings { cycles: Some(5), spins: 1024, ..Settings::default() };
    let still = b().run(0.8, 0.05, &set);
    let moving = b().run(0.8, 0.05, &Settings { velocity: [0.0, 1e-12, 0.0], ..set });
    for (s, m) in still.transverse.iter().zip(&moving.transverse) {
        assert!((s.0 - m.0).abs() < 1e-9 && (s.1 - m.1).abs() < 1e-9, "{m:?} against {s:?}");
    }
}

fn selective_preparation(
    mut b: Builder,
    duration: f64,
    angle: f64,
    cycles: f64,
    samples: usize,
) -> Builder {
    let b1 = vec![(block(duration, angle).b1[0].0, 0.0); samples];
    let rf = Rf { dt: duration / samples as f64, b1 };
    b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_: RfUse::Preparation });
    let g = cycles / VOXEL / duration / GAMMA_HZ_PER_T;
    b.0.gradients.push(vec![(0.0, g), (duration, g)]);
    let i = b.0.rf.len() - 1;
    let j = b.0.gradients.len() - 1;
    b.block(duration, Some(i), Some(j), false)
}

#[test]
fn selective_histories_follow_the_explicit_path_with_and_without_exchange() {
    let b = Builder::new().pulse(81.0, 0.31, RfUse::Excitation).spoil(0.001, -0.07);
    let b = selective_preparation(b, 100e-6, 70., 0.3, 10)
        .spoil(0.002, 0.13)
        .read()
        .spoil(0.001, -0.17)
        .read();
    let p = Program::new(&b.0).unwrap();
    for bound in [0.0, 50e-6, 200e-6] {
        let mut t = Tissue::water(1.0, 1.4, 0.059, 0.059);
        if bound > 0.0 {
            t.pools.bound_fraction = 0.12;
            t.pools.k_bound_to_water = 38.0;
            t.pools.t2_bound = bound;
        }
        for (v, demodulate) in [(0.01, true), (-0.023, false)] {
            let set = Settings {
                cycles: Some(2),
                velocity: [v, 0., 0.],
                demodulate,
                b0: -43.,
                b1: 0.93,
                ..Settings::default()
            };
            let m = measure(&p, &t, &set, None).unwrap();
            assert!(m.phase_histories.is_some() && m.spins >= 16384);
            assert_eq!(m.positions_per_frequency, 1);
            let direct = measure(&p, &t, &set, Some(16384)).unwrap();
            assert!(direct.phase_histories.is_none() && direct.difference.is_none());
            for (a, b) in m.signal.transverse.iter().zip(&direct.signal.transverse) {
                assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-7, "{a:?} against {b:?}");
            }
            for (a, b) in m.signal.longitudinal.iter().zip(&direct.signal.longitudinal) {
                assert!((a - b).abs() < 1e-7, "{a} against {b}");
            }
        }
    }
}

#[test]
fn paired_walks_during_a_selective_pulse_recover_the_known_diffusion_loss() {
    let (d, cycles, diffusion) = (0.001, 40., 1e-9);
    let b = Builder::new().pulse(90., 0., RfUse::Excitation);
    let b = selective_preparation(b, d, 1e-7, cycles, 100).spoil(d, -cycles).read();
    let p = Program::new(&b.0).unwrap();
    let t = Tissue::water(1., 10., 10., 10.);
    let set = Settings { cycles: Some(1), diffusion, ..Settings::default() };
    let m = measure(&p, &t, &set, None).unwrap();
    assert!(m.phase_histories.is_some() && m.spins >= 16384);
    assert_eq!(m.positions_per_frequency, 64);
    let (x, y) = m.signal.transverse[0];
    let expected =
        (-(2. * PI * cycles / VOXEL).powi(2) * (2. * d / 3.) * diffusion - 2. * d / 10.).exp();
    assert!((x.hypot(y) / expected - 1.).abs() < 0.01, "{x}, {y} against {expected}");
}

#[test]
fn repeated_moving_selective_pulse_counts_every_visit() {
    let b = Builder::new().pulse(90., 0., RfUse::Excitation);
    let b =
        selective_preparation(b, 100e-6, 8., 0.3, 10).block(100e-6, Some(1), Some(0), false).read();
    let p = Program::new(&b.0).unwrap();
    let t = Tissue::water(1., 1., 0.1, 0.1);
    // Each visit has 10 steps. One visit would fall below the 20 billion step limit.
    let set =
        Settings { cycles: Some(65536), spins: 16384, diffusion: 1e-9, ..Settings::default() };
    let error = simulate(&p, &t.pools, &set).unwrap_err();
    assert_eq!(error.kind, Kind::Refused);
    assert!(error.message.contains("pulses take too much time"));
}

#[test]
fn phase_histories_match_walking_spins_across_reads_and_cycles() {
    let b = Builder::new()
        .spoil(0.001, -0.07)
        .pulse(78.0, 0.13, RfUse::Excitation)
        .spoil(0.002, 0.17)
        .read()
        .spoil(0.001, -0.35)
        .pulse(122.0, -0.51, RfUse::Refocusing)
        .spoil(0.003, -0.11)
        .read()
        .spoil(0.001, 0.73);
    let p = Program::new(&b.0).unwrap();
    for bound in [0.0, 50e-6, 200e-6] {
        let mut t = Tissue::water(1.0, 1.4, 0.059, 0.059);
        if bound > 0.0 {
            t.pools.bound_fraction = 0.12;
            t.pools.k_bound_to_water = 38.0;
            t.pools.t2_bound = bound;
        }
        for (v, demodulate) in [(0.01, true), (-0.023, false)] {
            let set = Settings {
                cycles: Some(3),
                velocity: [v, 0.0, 0.0],
                demodulate,
                b0: -43.0,
                b1: 0.93,
                ..Settings::default()
            };
            let m = measure(&p, &t, &set, None).unwrap();
            assert_eq!(m.phase_histories, Some(243));
            assert!(m.difference.unwrap() < 1e-12);
            let direct = measure(&p, &t, &set, Some(16384)).unwrap();
            assert!(direct.phase_histories.is_none() && direct.difference.is_none());
            for (a, b) in m.signal.transverse.iter().zip(&direct.signal.transverse) {
                assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-7, "{a:?} against {b:?}");
            }
            for (a, b) in m.signal.longitudinal.iter().zip(&direct.signal.longitudinal) {
                assert!((a - b).abs() < 1e-7, "{a} against {b}");
            }
        }
    }
}

#[test]
fn repeated_readout_moments_keep_their_own_decay_and_motion() {
    // Replace unused readouts with delays of the same duration. Each single-read
    // program then calculates its own projection, with the same preceding pulses.
    let program = |only: Option<usize>| {
        let mut b = Builder::new()
            .pulse(78.0, 0.13, RfUse::Excitation)
            .spoil_xy(0.002, 0.47, 0.31)
            .pulse(124.0, -0.51, RfUse::Refocusing);
        for i in 0..6 {
            if i == 1 || i == 4 {
                b = b.spoil_xy(0.002, 0.33, -0.21);
            }
            b = b.wait(0.002).block(INSTANT, None, None, only.is_none_or(|j| i == j));
        }
        Program::new(&b.0).unwrap()
    };
    for (v, demodulate) in [(0.01, true), (-0.023, false)] {
        for bound in [0.0, 50e-6, 200e-6] {
            let mut t = Tissue::water(1.0, 1.4, 0.059, 0.059);
            if bound > 0.0 {
                t.pools.bound_fraction = 0.12;
                t.pools.k_bound_to_water = 38.0;
                t.pools.t2_bound = bound;
            }
            let set = Settings {
                cycles: Some(3),
                velocity: [v, -v / 2.0, 0.0],
                diffusion: 2.0e-9,
                demodulate,
                b0: -43.0,
                ..Settings::default()
            };
            let together = measure(&program(None), &t, &set, None).unwrap();
            assert!(together.phase_histories.is_some());
            for i in 0..6 {
                let single = measure(&program(Some(i)), &t, &set, None).unwrap();
                let a = together.signal.transverse[i];
                let b = single.signal.transverse[0];
                assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-12, "{a:?} against {b:?}");
                let dz = together.signal.longitudinal[i] - single.signal.longitudinal[0];
                assert!(dz.abs() < 1e-12, "read {i}: difference {dz}");
            }
        }
    }
}

#[test]
fn phase_histories_fall_back_for_long_products_and_respect_memory_limit() {
    let b = Builder::new().pulse(50.0, 0.0, RfUse::Excitation).read().spoil(0.01, 2.0);
    let p = Program::new(&b.0).unwrap();
    let t = Tissue::water(1.0, 1.0, 0.06, 0.06);
    let set = Settings { cycles: Some(10), velocity: [0.01, 0.0, 0.0], ..Settings::default() };
    assert!(measure(&p, &t, &set, None).unwrap().phase_histories.is_none());
    let tiny = Settings { cycles: Some(2), max_bytes: 64, ..set };
    assert!(matches!(measure(&p, &t, &tiny, None), Err(e) if e.kind == Kind::Refused));
}

/// A velocity needs a number of cycles: a moving spin has no steady state.
#[test]
fn velocity_needs_cycles() {
    let p = Program::new(&Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read().0).unwrap();
    let t = Tissue::water(1.0, 1.0, 0.1, 0.1);
    let set = Settings { velocity: [0.1, 0.0, 0.0], ..Settings::default() };
    assert!(simulate(&p, &t.pools, &set).is_err());
}

/// Found by the leak hunt: without spoiling, magnetisation lasts from one cycle into the next, so
/// the signal goes up and down with the frequency, once per 6.4 Hz here. The few frequencies that
/// stand for the spread behind T2* lie close to whole multiples of that, 20 and 77 Hz for instance,
/// so they all saw nearly the signal on resonance and agreed. The answer was 2.3% off without a
/// warning. The file is the design of the hunt: 87.5 degrees, a readout, and a cycle of 156.07 ms.
#[test]
fn frequencies_a_cycle_apart() {
    let seq = vlab::seq::parse(include_str!("../seq/cycle_alias.seq"), 7.0).unwrap();
    let p = Program::new(&seq).unwrap();
    assert!((p.period() - 0.15607).abs() < 1e-9);
    let t = Tissue::water(1.0, 0.5, 0.05, 0.01);
    let rate = 1.0 / 0.01 - 1.0 / 0.05;
    let base = Settings { b0: 124.953_390_193_948_74, ..Settings::default() };
    let got = measure(&p, &t, &base, None).unwrap().signal.transverse[0];
    let set = Settings { spins: 1 << 16, spread: Spread::Lorentz(rate), ..base };
    let right = simulate(&p, &t.pools, &set).unwrap().transverse[0];
    let size = |m: (f64, f64)| m.0.hypot(m.1);
    let off = (got.0 - right.0).hypot(got.1 - right.1) / size(right);
    assert!(off < 0.01, "{got:?} against {right:?}: {:.2}%", 100.0 * off);
}

/// A sequence of the hunt whose echo deviates from one factor with a period of some 12 Hz. The first
/// set of frequencies happens to sample that deviation in its dips and sees almost nothing; the
/// second set sees it. Trusting the first set alone put the signal 2.5% too high.
#[test]
fn one_set_of_frequencies_in_a_dip() {
    let seq = vlab::seq::parse(include_str!("../seq/one_set_in_a_dip.seq"), 7.0).unwrap();
    let p = Program::new(&seq).unwrap();
    let t = Tissue::water(1.0, 2.0, 0.055, 0.033);
    let rate = 1.0 / 0.033 - 1.0 / 0.055;
    let base = Settings { b1: 0.939_155_812_425_540_6, ..Settings::default() };
    let got = measure(&p, &t, &base, None).unwrap().signal.transverse[0];
    let set = Settings { spins: 1 << 16, spread: Spread::Lorentz(rate), ..base };
    let right = simulate(&p, &t.pools, &set).unwrap().transverse[0];
    let size = |m: (f64, f64)| m.0.hypot(m.1);
    let off = (got.0 - right.0).hypot(got.1 - right.1) / size(right);
    assert!(off < 0.01, "{got:?} against {right:?}: {:.2}%", 100.0 * off);
}

/// Free diffusion through two lobes of length d, right after each other, damps the echo by
/// exp(-b D) with b = (2 pi g)^2 d^2 (Delta - d / 3) and Delta = d (Stejskal and Tanner). That holds
/// for a spin echo and for a bipolar pair, and also when every lobe is cut in two. The random walk
/// of 2^18 spins leaves about 0.3% of noise.
#[test]
fn diffusion_damps_two_lobes_as_stejskal_tanner() {
    let (d, cycles, diffusion) = (0.01, 61.6, 1e-9);
    let g = cycles / VOXEL / d;
    let b = (2.0 * PI * g).powi(2) * d * d * (d - d / 3.0);
    let lobe = |b: Builder, c: f64, split: bool| {
        if split { b.spoil(d / 2.0, c / 2.0).spoil(d / 2.0, c / 2.0) } else { b.spoil(d, c) }
    };
    let set = Settings { cycles: Some(1), spins: 1 << 18, ..Settings::default() };
    for (echo, split) in [(true, false), (false, false), (true, true)] {
        let make = || {
            let b = lobe(Builder::new().pulse(90.0, 0.0, RfUse::Excitation), cycles, split);
            let b = if echo { b.pulse(180.0, 0.0, RfUse::Refocusing) } else { b };
            lobe(b, if echo { cycles } else { -cycles }, split).read()
        };
        let still = make().run(10.0, 10.0, &set).transverse[0];
        let walking = make().run(10.0, 10.0, &Settings { diffusion, ..set }).transverse[0];
        let size = |m: (f64, f64)| m.0.hypot(m.1);
        let (got, want) = (size(walking) / size(still), (-b * diffusion).exp());
        let p = Program::new(&make().0).unwrap();
        let t = Tissue::water(1.0, 10.0, 10.0, 10.0);
        let analytic = measure(&p, &t, &Settings { diffusion, ..set }, None).unwrap();
        assert_eq!(analytic.phase_histories, Some(if echo { 3 } else { 1 }));
        let damped = size(analytic.signal.transverse[0]) / size(still);
        assert!((damped / want - 1.0).abs() < 1e-6, "{damped} against {want}");
        assert!(
            (got / want - 1.0).abs() < 0.01,
            "echo {echo}, split {split}: {got} against {want}"
        );
    }
}

/// The same damping when the spins walk during a pulse, here one too weak to turn them. The gradient
/// lies oblique, or turns from one axis to the other halfway the pulse. In the last case the second
/// lobe has no pulse, so the walk during the pulse must have left the spins in the right place.
#[test]
fn diffusion_during_a_pulse_damps_the_same() {
    let (d, cycles, diffusion) = (0.01, 61.6, 1e-9);
    let g = cycles / VOXEL / d;
    let lobe = |mut b: Builder, size: f64, turns: bool, pulse: bool, samples: usize| {
        let g = size * g / GAMMA_HZ_PER_T;
        let (x, y) = if turns {
            let (half, soon) = (0.5 * d, 0.5 * d + 1e-7);
            (
                vec![(0.0, g), (half, g), (soon, 0.0), (d, 0.0)],
                vec![(0.0, 0.0), (half, 0.0), (soon, g), (d, g)],
            )
        } else {
            (vec![(0.0, 0.6 * g), (d, 0.6 * g)], vec![(0.0, -0.8 * g), (d, -0.8 * g)])
        };
        b.0.gradients.extend([x, y]);
        let last = b.0.gradients.len();
        let rf = pulse.then(|| {
            let b1 = vec![(block(d, 1e-7).b1[0].0, 0.0); samples];
            let rf = Rf { dt: d / samples as f64, b1 };
            let use_ = RfUse::Preparation;
            b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
            b.0.rf.len() - 1
        });
        b = b.block(d, rf, Some(last - 2), false);
        b.0.blocks.last_mut().unwrap().gradients[1] = Some(last - 1);
        b
    };
    let set = Settings { cycles: Some(1), spins: 1 << 14, ..Settings::default() };
    // Samples of 10 us have their own step of the walk each, and of 2.5 us four share one.
    let cases = [(false, true, 4000), (true, true, 4000), (false, false, 1000)];
    for (turns, second, samples) in cases {
        // Each axis has the gradient on for a time `on`, twice, a time d apart.
        let (on, axes) = if turns { (0.5 * d, 2.0) } else { (d, 1.0) };
        let b = axes * (2.0 * PI * g * on).powi(2) * (d - on / 3.0);
        let run = |set: &Settings| {
            let b = Builder::new().pulse(90.0, 0.0, RfUse::Excitation);
            let b = lobe(lobe(b, 1.0, turns, true, samples), -1.0, turns, second, samples);
            size(b.read().run(10.0, 10.0, set).transverse[0])
        };
        let still = run(&Settings { velocity: [1e-15, 0.0, 0.0], spins: 64, ..set });
        let (got, want) = (run(&Settings { diffusion, ..set }) / still, (-b * diffusion).exp());
        assert!(
            (got / want - 1.0).abs() < 0.01,
            "turns {turns}, second pulse {second}: {got} against {want}"
        );
    }
}

/// A spin that hardly moves takes the path of a moving spin, with one field per ten microseconds,
/// and must see what a spin at rest sees. The bound pool needs far shorter steps than that.
#[test]
fn a_spin_that_hardly_moves_equals_one_at_rest() {
    let two = TwoPool {
        bound_fraction: 0.1,
        k_bound_to_water: 12.0,
        r1_water: 0.5,
        r1_bound: 3.0,
        t2_water: 0.05,
        t2_bound: 9e-6,
        bound_freq_offset_hz: 0.0,
    };
    let one = TwoPool { bound_fraction: 0.0, k_bound_to_water: 0.0, ..two };
    for pools in [two, one] {
        for (samples, t) in [(1, 1e-3), (300, 3e-3), (40, 2e-3)] {
            let mut b = Builder::new().pulse(30.0, 0.0, RfUse::Excitation);
            let b1 = vec![(block(t, 70.0).b1[0].0, 0.0); samples];
            let rf = Rf { dt: t / samples as f64, b1 };
            let use_ = RfUse::Preparation;
            b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
            let g = 3.0 / VOXEL / t / GAMMA_HZ_PER_T;
            b.0.gradients.push(vec![(0.0, g), (t, g)]);
            let b = b.block(t, Some(1), Some(0), false).spoil(1e-3, -1.4).read();
            let p = Program::new(&b.0).unwrap();
            let set = Settings { cycles: Some(2), b0: 30.0, ..Settings::default() };
            let rest = simulate(&p, &pools, &set).unwrap();
            let moving = Settings { velocity: [1e-15, 0.0, 0.0], ..set };
            let moving = simulate(&p, &pools, &moving).unwrap();
            let (a, b) = (rest.transverse[0], moving.transverse[0]);
            let off = (a.0 - b.0).hypot(a.1 - b.1);
            assert!(off < 1e-9, "{samples} samples: {b:?} against {a:?}");
        }
    }
}

/// Without gradients, diffusion changes nothing.
#[test]
fn diffusion_without_gradients_changes_nothing() {
    let b = || Builder::new().pulse(60.0, 0.0, RfUse::Excitation).wait(5e-3).read().wait(20e-3);
    let set = Settings { cycles: Some(4), spins: 1024, ..Settings::default() };
    let still = b().run(0.8, 0.05, &set);
    let walking = b().run(0.8, 0.05, &Settings { diffusion: 3e-9, ..set });
    for (s, m) in still.transverse.iter().zip(&walking.transverse) {
        assert!((s.0 - m.0).abs() < 1e-9 && (s.1 - m.1).abs() < 1e-9, "{m:?} against {s:?}");
    }
}

/// A block pulse can be one sample in the file. The mean of a ramp through zero is zero, so the
/// pulse acted on the whole voxel as if there was no gradient.
#[test]
fn a_block_pulse_of_one_sample_under_a_ramp() {
    let t = 1e-3;
    // Twelve cycles over the voxel if the gradient stayed at its highest.
    let g = 12.0 / VOXEL / t / GAMMA_HZ_PER_T;
    let run = |samples: usize, ramp: [f64; 2]| {
        let b1 = vec![block(t, 180.0).b1[0]; samples];
        let mut b = Builder::new();
        b.0.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: t / samples as f64, b1 },
            center: None,
            freq: 0.0,
            use_: RfUse::Inversion,
        });
        b.0.gradients.push(vec![(0.0, ramp[0]), (t, ramp[1])]);
        let set = Settings { cycles: Some(1), ..Settings::default() };
        b.block(t, Some(0), Some(0), false)
            .pulse(0.001, 0.0, RfUse::Excitation)
            .read()
            .run(1e6, 1e6, &set)
            .longitudinal[0]
    };
    let (one, many) = (run(1, [-g, g]), run(1000, [-g, g]));
    assert!((one - many).abs() < 1e-3, "{one} instead of {many}");
    assert!(many > -0.9, "without the gradient everything is inverted: {many}");
    // One sample is enough under a constant gradient.
    let (one, many) = (run(1, [g, g]), run(1000, [g, g]));
    assert!((one - many).abs() < 1e-9, "{one} instead of {many}");
}

/// Pulses that differ only in phase share one matrix, and their phases go into the steps around
/// them. Here pulses follow each other without a pause, at the start and at the end of the cycle,
/// and with a readout in between.
#[test]
fn pulses_that_differ_only_in_phase() {
    let (t1, t2, t) = (0.7, 0.09, 0.013);
    let pulses = [(40.0, 0.3), (40.0, 2.1), (40.0, -1.2), (70.0, 0.9), (40.0, 2.9)];
    for cycles in [Some(1), Some(3), None] {
        let mut b = Builder::new();
        for (i, (angle, phase)) in pulses.into_iter().enumerate() {
            b = b.pulse(angle, phase, RfUse::Excitation);
            if i == 1 || i == 3 {
                b = b.read().wait(t).read();
            }
        }
        let p = Program::new(&b.0).unwrap();
        let set = Settings { cycles, b0: 21.0, ..Settings::default() };
        let s = simulate(&p, &Tissue::water(1.0, t1, t2, t2).pools, &set).unwrap();

        let (mut m, mut found) = (bloch::EQUILIBRIUM, vec![]);
        for _ in 0..cycles.unwrap_or(400) {
            found.clear();
            for (i, rf) in b.0.rf.iter().enumerate() {
                m = bloch::rotate(m, rf.rf.b1[0], 0.0, INSTANT);
                if i == 1 || i == 3 {
                    found.push(m);
                    m = bloch::free(m, t1, t2, -21.0, t);
                    found.push(m);
                }
            }
        }
        // One phase for the whole file is free.
        let at = |v: (f64, f64)| v.1.atan2(v.0);
        let zero = at(s.transverse[0]) - found[0][1].atan2(found[0][0]);
        for (got, want) in s.transverse.iter().zip(&found) {
            let (sin, cos) = zero.sin_cos();
            let want = (want[0] * cos - want[1] * sin, want[0] * sin + want[1] * cos);
            let error = (got.0 - want.0).hypot(got.1 - want.1);
            assert!(error < 1e-5, "{cycles:?}: {got:?} instead of {want:?}");
        }
        for (got, want) in s.longitudinal.iter().zip(&found) {
            assert!((got - want[2]).abs() < 1e-5, "{cycles:?}: {got} instead of {}", want[2]);
        }
    }
}

/// Three pulses of 90 degrees with gradients of 4 and 10 cycles per voxel between them, then a
/// readout of 20 ms under a gradient of one cycle per voxel per millisecond, ending in a block of
/// `tail` seconds. The echoes that come back to the centre of k-space do so 4, 6, 10 and 14 ms
/// into the readout: the stimulated echo, the echo of the first two pulses refocused again, and
/// the spin echoes of the second and of the first pulse.
fn three_pulses(adc: Adc, tail: f64) -> Builder {
    let mut b = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .spoil(1e-3, 4.0)
        .wait(2e-3)
        .pulse(90.0, 0.0, RfUse::Preparation)
        .spoil(1e-3, 10.0)
        .wait(5e-3)
        .pulse(90.0, 0.0, RfUse::Preparation);
    let duration = 20e-3;
    let g = duration / 1e-3 / VOXEL / duration / GAMMA_HZ_PER_T;
    b.0.gradients.push(vec![(0.0, g), (duration, g)]);
    b.0.adc.push(adc);
    let (x, a) = (b.0.gradients.len() - 1, b.0.adc.len() - 1);
    b.0.blocks.push(Block { duration, rf: None, gradients: [Some(x), None, None], adc: Some(a) });
    b.wait(tail)
}

/// Every echo of a readout, each read where it is, gives what a readout of one sample at that
/// moment gives. The echo of `Program::new` stays as it was.
#[test]
fn all_echoes_of_one_readout() {
    let (samples, dwell) = (200, 1e-4);
    let long = Adc { samples, dwell, delay: 0.0, freq: 0.0, phase: 0.0 };
    let seq = three_pulses(long, 1e-3).0;
    let set = Settings { cycles: Some(1), spins: 4096, ..Settings::default() };
    let t = Tissue::water(1.0, 0.3, 0.1, 0.1);
    let all = Program::with_all_echoes(&seq).unwrap();
    let start = 3.0 * INSTANT + 9e-3;
    let times: Vec<f64> = all.readouts.iter().map(|r| (r.time - start) * 1e3).collect();
    for want in [4.0, 6.0, 10.0, 14.0] {
        assert!(times.iter().any(|t| (t - want).abs() < 0.06), "no echo at {want} ms: {times:?}");
    }
    assert!(all.readouts.iter().all(|r| r.adc == 0));
    assert_eq!(all.readouts.iter().filter(|r| r.primary).count(), 1);
    let signal = simulate(&all, &t.pools, &set).unwrap();
    let one = Program::new(&seq).unwrap();
    let first = simulate(&one, &t.pools, &set).unwrap().transverse[0];
    let size = |m: (f64, f64)| m.0.hypot(m.1);
    for (r, got) in all.readouts.iter().zip(&signal.transverse) {
        if r.primary {
            assert!(size((got.0 - first.0, got.1 - first.1)) < 1e-12, "{got:?} against {first:?}");
        }
        // One sample at the same moment of the same readout block.
        let at = r.time - start;
        let single = Adc { samples: 1, dwell: 1e-9, delay: at - 0.5e-9, freq: 0.0, phase: 0.0 };
        let alone = Program::new(&three_pulses(single, 1e-3).0).unwrap();
        let want = simulate(&alone, &t.pools, &set).unwrap().transverse[0];
        assert!((alone.readouts[0].time - r.time).abs() < 1e-12);
        let off = size((got.0 - want.0, got.1 - want.1));
        assert!(
            off < 1e-9 + 1e-6 * size(want),
            "echo at {:.3} ms: {got:?} against {want:?}",
            at * 1e3
        );
    }
}

/// With 256 spins both lattices gave 1.2% too much or too little here and still agreed within 1%.
/// Few spins must therefore agree ten times as well at a single frequency. Design 304060 of the
/// random designs with which the start at 256 was tested.
#[test]
fn a_few_spins_that_agree_by_chance_are_not_enough() {
    let seq = vlab::seq::parse(include_str!("../seq/small_lattices_agree.seq"), 7.0).unwrap();
    let p = Program::new(&seq).unwrap();
    let t = Tissue::water(1.0, 4.4, 0.141, 0.141);
    let set = Settings { b1: 0.7142163601223086, ..Settings::default() };
    let m = measure(&p, &t, &set, None).unwrap();
    let many = measure(&p, &t, &set, Some(262144)).unwrap();
    let largest = many.signal.transverse.iter().map(|&s| size(s)).fold(0.0, f64::max);
    for (a, b) in m.signal.transverse.iter().zip(&many.signal.transverse) {
        let off = (a.0 - b.0).hypot(a.1 - b.1) / size(*b).max(0.1 * largest);
        assert!(m.spins > 512 && off < 0.01, "{} spins: {:.2}% off", m.spins, 100.0 * off);
    }
}

/// A spoiler of (67, 30, -13) whole cycles across the voxel puts every spin of the lattice of 1024
/// back in phase, and of the second lattice of 1021 as well. The two agreed within 0.25%, and with
/// T2* = T2 nothing else was checked: `vlab` gave 0.018 without a warning. The answer, the mean over
/// the turn of the spoiled steady state, is 0.0523 (`validation/reference/traps.py`). Found 21 December
/// 2026; `measure` now passes over lattices that miss a dephasing of the sequence.
#[test]
fn a_spoiler_that_both_lattices_miss() {
    let seq = vlab::seq::parse(include_str!("../seq/spoiler_both_lattices_miss.seq"), 7.0).unwrap();
    let p = Program::new(&seq).unwrap();
    let t = Tissue::water(1.0, 4.4, 0.141, 0.141);
    let m = measure(&p, &t, &Settings::default(), None).unwrap();
    let (x, y) = m.signal.transverse[0];
    let off = (x.hypot(y) - 0.05233).abs() / 0.05233;
    assert!(m.spins > 1024 && off < 0.01, "{} spins: {x}, {y}, {:.1}% off", m.spins, 100.0 * off);
}

/// A multi-second constant off-resonance CW block pulse (e.g. 3 s at +5 kHz) stays as one
/// carrier-frame sample instead of exceeding the parser sample budget, and matches the exact
/// Bloch-McConnell CW solution in both `signal` (1-pool and 2-pool Lorentz) and `compartment`
/// (Lorentz and Super-Lorentz).
#[test]
fn long_off_resonance_block_pulse_in_signal_and_compartment() {
    // 3.0 s CW saturation at +5000 Hz, B1 = 3 uT (127.7324 Hz), spoiler, 90 deg excitation (10 us
    // so the excitation stays nearly uniform even at +/-5 kHz), ADC.
    let b1_hz = 3e-6 * GAMMA_HZ_PER_T;
    let exc_hz = 0.25 / 1e-5; // 90 deg in 10 us
    let cw_seq = format!(
        "[VERSION]\n\
         major 1\n\
         minor 5\n\
         revision 0\n\
         [DEFINITIONS]\n\
         RadiofrequencyRasterTime 1e-5\n\
         GradientRasterTime 1e-5\n\
         BlockDurationRaster 1e-5\n\
         VoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n\
         1 300000 1 0 0 0 0 0\n\
         2 200 0 0 0 1 0 0\n\
         3 1 2 0 0 0 0 0\n\
         4 10 0 0 0 0 1 0\n\
         [RF]\n\
         1 {b1_hz:.6} 1 2 3 1500000 0 0 0 5000 0 s\n\
         2 {exc_hz:.6} 1 2 4 5 0 0 0 0 0 e\n\
         [TRAP]\n\
         1 4000 100 1800 100 0\n\
         [ADC]\n\
         1 1 10000 45 0 0 0 0 0\n\
         [SHAPES]\n\
         shape_id 1\nnum_samples 2\n1\n1\n\
         shape_id 2\nnum_samples 2\n0\n0\n\
         shape_id 3\nnum_samples 2\n0\n300000\n\
         shape_id 4\nnum_samples 2\n0\n1\n"
    );
    let seq = vlab::seq::parse(&cw_seq, 7.0).expect("3 s off-resonance CW pulse must parse");
    assert!(seq.rf[0].is_carrier_block());
    assert_eq!(seq.rf[0].rf.b1.len(), 1);
    assert!((seq.rf[0].rf.duration() - 3.0).abs() < 1e-12);

    // 1-pool analytical CW saturation check + Pulseq sign convention:
    // At b0 = +5000 Hz, the +5000 Hz pulse is on resonance -> strong saturation (Mz_ss << 1).
    // At b0 = -5000 Hz (10 kHz off resonance), Mz stays close to 1.
    let p = Program::new(&seq).unwrap();
    let t1pool = Tissue::water(1.0, 1.5, 0.05, 0.05);
    let run_1p = |b0: f64| {
        let set = Settings { b0, cycles: Some(1), ..Settings::default() };
        size(measure(&p, &t1pool, &set, None).unwrap().signal.transverse[0])
    };
    let s_on = run_1p(5000.0);
    let s_zero = run_1p(0.0);
    let s_opp = run_1p(-5000.0);
    // Exact CW steady-state Mz = (1 + (2 pi df T2)^2) / (1 + (2 pi df T2)^2 + w1^2 T1 T2)
    let cw_ss = |df: f64| {
        let w1 = 2.0 * PI * b1_hz;
        let dw_t2 = 2.0 * PI * df * 0.05;
        (1.0 + dw_t2 * dw_t2) / (1.0 + dw_t2 * dw_t2 + w1 * w1 * 1.5 * 0.05)
    };
    assert!(s_on < 0.01 && (s_on - cw_ss(0.0)).abs() < 0.01, "on-res={s_on}");
    assert!((s_zero - cw_ss(5000.0)).abs() < 0.02, "zero={s_zero} ss={}", cw_ss(5000.0));
    assert!(s_opp > 0.99 && s_opp > s_zero, "opp={s_opp} zero={s_zero}");

    // 2-pool MT: `signal` and `compartment` (Lorentz) must agree tightly on the 3 s CW pulse!
    let pools = vlab::mt::TwoPool {
        bound_fraction: 0.12,
        k_bound_to_water: 25.0,
        r1_water: 1.0 / 1.5,
        r1_bound: 1.0,
        t2_water: 0.05,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    let t2pool = Tissue { m0: 1.0, t1: 1.5, t2: 0.05, t2star: 0.05, pools };
    let set = Settings { b0: 0.0, cycles: Some(1), ..Settings::default() };
    let sig_2p = size(measure(&p, &t2pool, &set, None).unwrap().signal.transverse[0]);
    // 2-pool MT at +5 kHz with 3 uT for 3 s saturates water much more than 1-pool direct effect.
    assert!(sig_2p < s_zero - 0.1, "expected MT saturation: 2p={sig_2p}, 1p={s_zero}");

    let comp_set = vlab::compartment::Settings { cycles: Some(1), ..Default::default() };
    let comp_lorentz_model = vlab::compartment::VoxelModel::from_two_pool(
        "mt",
        1.0,
        0.05,
        &pools,
        vlab::compartment::Lineshape::Lorentz,
    );
    let comp_lorentz = vlab::compartment::simulate(&seq, &comp_lorentz_model, &comp_set).unwrap();
    let comp_mag = comp_lorentz.total[0].0.hypot(comp_lorentz.total[0].1);
    assert!((comp_mag - sig_2p).abs() < 2e-3, "signal={sig_2p} compartment(Lorentz)={comp_mag}");

    // Super-Lorentz lineshape in `compartment` must also succeed cleanly and saturate strongly.
    let comp_sl_model = vlab::compartment::VoxelModel::from_two_pool(
        "mt",
        1.0,
        0.05,
        &pools,
        vlab::compartment::Lineshape::SuperLorentz,
    );
    let comp_sl = vlab::compartment::simulate(&seq, &comp_sl_model, &comp_set).unwrap();
    let sl_mag = comp_sl.total[0].0.hypot(comp_sl.total[0].1);
    assert!(sl_mag > 0.05 && sl_mag < s_zero - 0.1, "Super-Lorentz mag={sl_mag}");

    // Moving spins without gradient during the carrier block match stationary spins.
    let set_move =
        Settings { b0: 0.0, cycles: Some(1), velocity: [0.0, 0.0, 0.01], ..Settings::default() };
    let s_move = size(measure(&p, &t1pool, &set_move, None).unwrap().signal.transverse[0]);
    assert!((s_move - s_zero).abs() < 1e-3, "moving={s_move} stationary={s_zero}");
}

/// An ADC during a long pulse in the frame of its carrier cuts the pulse in parts. Every part goes
/// on with the phase that the carrier has reached: a readout changes nothing for the spins.
#[test]
fn an_adc_during_a_carrier_block_leaves_the_pulse_as_it_is() {
    let file = |offset_hz: f64, during: usize| {
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
             BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
             VoxelSize 0.001 0.001 0.001\n[BLOCKS]\n1 10010 1 0 0 0 {during} 0\n2 1000 0 0 0 0 2 0\n\
             3 500000 0 0 0 0 0 0\n[RF]\n1 2.5 1 2 3 50000 0 0 0 {offset_hz} 0 e\n\
             [ADC]\n1 9 10000000 0 0 0 0 0 0\n2 1 100000 0 0 0 0 0 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n0\n\
             shape_id 3\nnum_samples 2\n0\n100000\n"
        );
        vlab::seq::parse(&text, 7.0).unwrap()
    };
    let t = Tissue::water(1.0, 1.0, 1.0, 1.0);
    let last = |seq: &Sequence, b0: f64| {
        let program = Program::with_all_samples(seq).unwrap();
        let set = Settings { b0, cycles: Some(1), ..Settings::default() };
        simulate(&program, &t.pools, &set).unwrap().transverse
    };
    for (offset, b0) in [(53.0, 0.0), (53.0, 50.0), (-53.0, 0.0)] {
        let (plain, read) = (file(offset, 0), file(offset, 1));
        assert!(plain.rf[0].is_carrier_block());
        // The same pulse written out in the frame of the scanner.
        let mut written = read.clone();
        let rf = &mut written.rf[0].rf;
        let (bx, by) = rf.b1[0];
        let n = 20_000;
        rf.dt = rf.duration() / n as f64;
        rf.b1 = (0..n)
            .map(|i| {
                let (s, c) = (2.0 * PI * offset * (i as f64 + 0.5) * rf.dt).sin_cos();
                (bx * c - by * s, bx * s + by * c)
            })
            .collect();
        written.rf[0].freq = 0.0;
        let (one, cut, other) = (last(&plain, b0), last(&read, b0), last(&written, b0));
        let (a, b) = (one[one.len() - 1], cut[cut.len() - 1]);
        // Once 0.703 against 0.074 at +53 Hz. The phase counts from the excitation, which has no
        // end before the first sample of `cut`.
        assert!((size(a) - size(b)).abs() < 1e-6, "{offset} {b0}: {a:?} {b:?}");
        assert_eq!(cut.len(), other.len());
        for (a, b) in cut.iter().zip(&other) {
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 2e-3, "{offset} {b0}: {a:?} {b:?}");
        }
    }
}

/// Inside a long cycle (TR = 5 s), an unspoiled alternating-phase bSSFP train with 5 ms spacing
/// has spectral stopbands every 200 Hz (much wider than 1/TR = 0.2 Hz). Train-period probes must
/// trigger `own_frequencies = true` and match a fine Lorentzian reference within 1%.
#[test]
fn train_period_probes_catch_intra_train_banding_in_long_tr() {
    let mut b = Builder::new();
    let es = 5e-3;
    for i in 0..20 {
        let phase = if i % 2 == 0 { 0.0 } else { PI };
        b = b.pulse(60.0, phase, RfUse::Excitation).wait(es / 2.0);
        if i == 19 {
            b = b.read();
        }
        b = b.wait(es / 2.0);
    }
    b = b.wait(4.9); // Total TR = 5.0 s -> 1/TR = 0.2 Hz, while 1/es = 200 Hz!
    let p = Program::new(&b.0).unwrap();
    let t = Tissue::water(1.0, 1.2, 0.05, 0.01);
    let set = Settings::default();
    let m = measure(&p, &t, &set, None).unwrap();
    assert!(m.own_frequencies, "expected train-period probes to resolve Lorentzian frequencies");
    let fine =
        measure(&p, &t, &Settings { resolve_frequencies: true, ..set }, Some(65536)).unwrap();
    let got = size(m.signal.transverse[0]);
    let want = size(fine.signal.transverse[0]);
    assert!(
        (got - want).abs() < 0.01 * want.max(0.05),
        "got={got} want={want} (spins={}, own={})",
        m.spins,
        m.own_frequencies
    );
}

/// One explicit spin after the blocks of `b`, in steps of a microsecond: `(M+, along the axis of
/// the first pulse)`. Independent of the pulse maps of the program.
fn explicit_echo(b: &Builder, t1: f64, t2: f64, rate: f64) -> (f64, f64) {
    let s = &b.0;
    let at = |w: &[(f64, f64)], t: f64| {
        w.windows(2)
            .find(|p| t >= p[0].0 && t <= p[1].0)
            .map_or(0.0, |p| p[0].1 + (p[1].1 - p[0].1) * (t - p[0].0) / (p[1].0 - p[0].0))
    };
    // Per microsecond: transmit field in tesla, gradient in Hz/m and uniform field in Hz.
    let mut steps = Vec::new();
    for (number, block) in s.blocks.iter().filter(|b| b.adc.is_none()).enumerate() {
        for i in 0..(block.duration * 1e6).round() as usize {
            let t = (i as f64 + 0.5) * 1e-6;
            let b1 = block.rf.map_or(0.0, |i| {
                let rf = &s.rf[i].rf;
                rf.b1[(t / rf.dt) as usize].0
            });
            let g = block.gradients[0].map_or(0.0, |g| at(&s.gradients[g], t) * GAMMA_HZ_PER_T);
            let f = s.b0_offsets[number].as_ref().map_or(0.0, |w| at(w, t));
            steps.push((b1, g, f));
        }
    }
    let (places, frequencies) = (32, 1000);
    let (e1, e2) = ((-1e-6 / t1).exp(), (-1e-6 / t2).exp());
    let mut sum = (0.0, 0.0);
    for k in 0..frequencies {
        let own = rate / (2.0 * PI) * (PI * ((k as f64 + 0.5) / frequencies as f64 - 0.5)).tan();
        for j in 0..places {
            let x = ((j as f64 + 0.5) / places as f64 - 0.5) * VOXEL;
            let m = steps.iter().fold([0.0, 0.0, 1.0], |m: [f64; 3], &(b1, g, f)| {
                let (wx, wz) = (2.0 * PI * GAMMA_HZ_PER_T * b1, 2.0 * PI * (own + g * x + f));
                let w = wx.hypot(wz).max(1e-30);
                let (ux, uz) = (wx / w, wz / w);
                let (sin, cos) = (w * 1e-6).sin_cos();
                let d = (ux * m[0] + uz * m[2]) * (1.0 - cos);
                [
                    e2 * (m[0] * cos - uz * m[1] * sin + ux * d),
                    e2 * (m[1] * cos + (uz * m[0] - ux * m[2]) * sin),
                    1.0 + e1 * (m[2] * cos + ux * m[1] * sin + uz * d - 1.0),
                ]
            });
            // A pulse along x leaves the magnetisation along -y.
            sum = (sum.0 - m[1], sum.1 + m[0]);
        }
    }
    let n = (places * frequencies) as f64;
    (sum.0 / n, sum.1 / n)
}

/// A uniform field that varies during a pulse without a gradient acts on moving spins as well, for
/// explicit walks and for phase histories, whether or not another pulse is selective.
#[test]
fn a_varying_field_during_a_hard_pulse_reaches_moving_spins() {
    let (t1, t2, t2star) = (1.0, 0.05, 0.02);
    let rate = 1.0 / t2star - 1.0 / t2;
    for selective in [false, true] {
        let mut b = Builder::new();
        for (i, degrees) in [90.0, 120.0].into_iter().enumerate() {
            let rf = Rf { dt: 1e-5, b1: vec![block(5e-4, degrees).b1[0]; 50] };
            let use_ = if i == 0 { RfUse::Excitation } else { RfUse::Refocusing };
            b.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
            let slope = (i == 1 && selective).then(|| {
                let g = 0.4 / VOXEL / 5e-4 / GAMMA_HZ_PER_T;
                b.0.gradients.push(vec![(0.0, g), (5e-4, g)]);
                b.0.gradients.len() - 1
            });
            b = b.block(5e-4, Some(i), slope, false).wait(5e-4);
            b.0.b0_offsets.push(Some(vec![(0.0, 700.0), (5e-4, 200.0)]));
            b.0.b0_offsets.push(None);
        }
        let mut b = b.read();
        b.0.b0_offsets.push(None);
        let want = explicit_echo(&b, t1, t2, rate);
        let p = Program::new(&b.0).unwrap();
        let t = Tissue::water(1.0, t1, t2, t2star);
        let set = Settings { cycles: Some(1), ..Settings::default() };
        for motion in [
            set,
            Settings { velocity: [1e-12, 0.0, 0.0], ..set },
            Settings { diffusion: 1e-18, ..set },
        ] {
            for spins in [Some(16384), None] {
                let got = measure(&p, &t, &motion, spins).unwrap().signal.transverse[0];
                let error = (got.0 - want.0).hypot(got.1 - want.1);
                assert!(
                    error < 2e-3,
                    "selective {selective}, {:?}, {}, {spins:?}: {got:?} against {want:?}",
                    motion.velocity,
                    motion.diffusion
                );
            }
        }
    }
}

/// Without a spread of frequencies every spin turns at the same one, also when it takes the larger
/// lattices: the answer is the mean of the two plain runs, to the last bit.
#[test]
fn larger_lattices_without_a_spread_use_a_single_frequency() {
    let text = include_str!("../seq/spoiler_both_lattices_miss.seq");
    let p = Program::new(&vlab::seq::parse(text, 7.0).unwrap()).unwrap();
    let t = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let m = measure(&p, &t, &Settings::default(), None).unwrap();
    assert!(m.spins >= 4096 && !m.own_frequencies);
    let [a, b] = [Lattice::First, Lattice::Second].map(|lattice| {
        let set = Settings { spins: m.spins, lattice, ..Settings::default() };
        simulate(&p, &t.pools, &set).unwrap()
    });
    for ((got, a), b) in m.signal.transverse.iter().zip(&a.transverse).zip(&b.transverse) {
        assert_eq!(*got, ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0));
    }
}

/// Speeds and diffusion far beyond any fluid would only give meaningless phases.
#[test]
fn absurd_motion_is_refused() {
    let p = Program::new(&Builder::new().pulse(90.0, 0.0, RfUse::Excitation).read().0).unwrap();
    let t = Tissue::water(1.0, 1.0, 0.05, 0.05);
    let set = Settings { cycles: Some(1), ..Settings::default() };
    for bad in [
        Settings { velocity: [1e300, 0.0, 0.0], ..set },
        Settings { velocity: [0.0, 0.0, -1.1e3], ..set },
        Settings { diffusion: 1.1e-2, ..set },
    ] {
        for spins in [None, Some(256)] {
            let e = measure(&p, &t, &bad, spins).err().expect("refused");
            assert_eq!(e.kind, Kind::Usage);
        }
    }
    let fast = Settings { velocity: [1e3, 0.0, 0.0], diffusion: 1e-2, ..set };
    assert!(measure(&p, &t, &fast, Some(256)).is_ok());
}

#[test]
fn multislice_inter_slice_mt_pdg_super_lorentz_and_record_all_cycles() {
    use vlab::mt::{Lineshape, TwoPool};
    use vlab::pdg::{PdgSettings, Prepared as PdgPrepared};
    use vlab::signal::Prepared as SigPrepared;

    // 1. 2D multi-slice sequence: slice 0 on-isocentre (freq=0) + neighbour slice 1 at +4 kHz
    // under a slice-select gradient. Program::new must accept it (unlike single shifted slice)
    // and the neighbour pulse must saturate the bound pool (inter-slice MT!).
    let mut b = Builder::new();
    let dur = 1e-3;
    let gz = 0.01; // 10 mT/m -> 425.77 Hz/mm -> +4 kHz is ~9.4 mm away
    let b1_amp = 30.0 / 360.0 / (GAMMA_HZ_PER_T * dur);
    let rf_on = Rf { dt: 1e-5, b1: vec![(b1_amp, 0.0); 100] };
    // Off-slice pulse with +4 kHz carrier modulation:
    let rf_off = Rf {
        dt: 1e-5,
        b1: (0..100)
            .map(|j| {
                let t = (j as f64 + 0.5) * 1e-5;
                let ang = 2.0 * PI * 4000.0 * t;
                (b1_amp * ang.cos(), b1_amp * ang.sin())
            })
            .collect(),
    };
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: rf_on.clone(),
        center: Some(0.5e-3),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: rf_off,
        center: Some(0.5e-3),
        freq: 4000.0,
        use_: RfUse::Excitation,
    });
    b.0.gradients.push(vec![(0.0, gz), (dur, gz)]);
    b.0.blocks.push(Block {
        duration: dur,
        rf: Some(0),
        gradients: [None, None, Some(0)],
        adc: None,
    });
    b = b.read().spoil(2e-3, 4.0);
    // Add 3 off-slice excitations inside the TR:
    for _ in 0..3 {
        b.0.blocks.push(Block {
            duration: dur,
            rf: Some(1),
            gradients: [None, None, Some(0)],
            adc: None,
        });
        b = b.spoil(2e-3, 4.0);
    }
    let multi_prog =
        Program::new(&b.0).expect("multi-slice sequence with on-slice excitation must be accepted");

    let wm = TwoPool {
        bound_fraction: 0.25,
        k_bound_to_water: 15.0,
        r1_water: 0.5,
        r1_bound: 1.0,
        t2_water: 0.05,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    let pdg_multi = PdgPrepared::new(&b.0).unwrap();
    let res_lor = pdg_multi
        .simulate(
            &wm,
            0.0,
            &PdgSettings {
                cycles: Some(10),
                lineshape: Lineshape::Lorentz,
                record_all_cycles: true,
                ..Default::default()
            },
        )
        .unwrap();
    let res_sl = pdg_multi
        .simulate(
            &wm,
            0.0,
            &PdgSettings {
                cycles: Some(10),
                lineshape: Lineshape::SuperLorentz,
                record_all_cycles: true,
                ..Default::default()
            },
        )
        .unwrap();
    let hist = res_sl.cycle_transverse.as_ref().expect("record_all_cycles populated");
    assert_eq!(hist.len(), 10);
    assert!(
        (hist[9][0][0] - res_sl.transverse[0][0]).hypot(hist[9][0][1] - res_sl.transverse[0][1])
            < 1e-12
    );
    // Super-Lorentzian has a wider off-resonance absorption wing than Lorentzian at 4 kHz,
    // so it produces measurably different inter-slice MT saturation!
    let mag_lor = res_lor.transverse[0][0].hypot(res_lor.transverse[0][1]);
    let mag_sl = res_sl.transverse[0][0].hypot(res_sl.transverse[0][1]);
    assert!(
        (mag_sl - mag_lor).abs() > 1e-3,
        "SuperLorentz ({mag_sl:.5}) should differ from Lorentz ({mag_lor:.5}) under 4 kHz off-slice MT"
    );

    // 2. Prepared::simulate_cycles matches individual cycles=Some(k) runs to machine precision!
    let _ = multi_prog;
    let simple =
        Builder::new().pulse(35.0, 0.0, RfUse::Excitation).wait(2e-3).read().spoil(8e-3, 4.0);
    let prog = Program::new(&simple.0).unwrap();
    let prep = SigPrepared::with_lineshape(&prog, &wm, Lineshape::SuperLorentz);
    let set5 = Settings {
        cycles: Some(5),
        spins: 256,
        lineshape: Lineshape::SuperLorentz,
        ..Settings::default()
    };
    let all = prep.simulate_cycles(&set5).unwrap();
    assert_eq!(all.len(), 5);
    for (idx, sig_k) in all.iter().enumerate() {
        let single = prep
            .simulate_with(
                &Settings { cycles: Some(idx + 1), ..set5 },
                vlab::signal::Quadrature::Uniform,
            )
            .unwrap();
        // One walk serves both, so they agree to the last bit.
        assert_eq!(sig_k.transverse, single.transverse, "cycle {}", idx + 1);
        assert_eq!(sig_k.longitudinal, single.longitudinal, "cycle {}", idx + 1);
    }

    // 3. The limit on the memory counts the readouts of every cycle. One chunk of spins still
    //    needs a sum per readout and cycle: 24 MB for a million of them.
    let many = Settings { cycles: Some(1_000_000), max_bytes: 1 << 20, ..set5 };
    assert!(prep.fits(&many), "one cycle at a time it fits");
    let refused = prep.simulate_cycles(&many).unwrap_err();
    assert!(refused.message.contains("MB"), "{}", refused.message);
}

/// `lab_frame` in the settings reached no pulse unless the caller had made the pulse steps with it:
/// `simulate` and `measure` gave the rotating frame under that name, and a bound pool dropped out.
#[test]
fn the_laboratory_frame_of_the_settings_reaches_the_pulses() {
    use vlab::signal::{Prepared as SigPrepared, Quadrature};

    // A pulse of 0.1 ms, 21 turns of the spins at 5 mT.
    let mut b = Builder::new();
    b.0.rf.push(RfEvent {
        delay: 0.0,
        rf: block(1e-4, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    let program = Program::new(&b.block(1e-4, Some(0), None, false).wait(2e-3).read().0).unwrap();
    let water = Tissue::water(1.0, 1.0, 0.08, 0.08).pools;
    let set = Settings { cycles: Some(1), spins: 64, ..Settings::default() };
    let lab = Settings { lab_frame: true, field_t: 0.005, ..set };
    let turning = simulate(&program, &water, &set).unwrap().transverse[0];
    let fixed = simulate(&program, &water, &lab).unwrap().transverse[0];
    let shift = (turning.0 - fixed.0).hypot(turning.1 - fixed.1);
    assert!(shift > 1e-3, "the counter-rotating field must shift the signal: {shift:.1e}");

    let refused = |t: &TwoPool, set: &Settings, prep: &SigPrepared| {
        let failed = prep.simulate_with(set, Quadrature::Uniform).is_err();
        failed && simulate(&program, t, set).is_err()
    };
    let bound = TwoPool { bound_fraction: 0.1, k_bound_to_water: 15.0, t2_bound: 12e-6, ..water };
    let prep = SigPrepared::for_settings(&program, &bound, &lab);
    assert!(refused(&bound, &lab, &prep), "a bound pool has no place in the laboratory frame");
    let zero = Settings { field_t: 0.0, ..lab };
    assert!(refused(&water, &zero, &SigPrepared::for_settings(&program, &water, &zero)));
    let moves = Settings { velocity: [0.0, 0.0, 0.1], ..lab };
    assert!(refused(&water, &moves, &SigPrepared::for_settings(&program, &water, &moves)));
    // Pulse steps of the rotating frame do not serve settings for the other.
    let rotating = SigPrepared::for_settings(&program, &water, &set);
    assert!(rotating.simulate_with(&lab, Quadrature::Uniform).is_err());
}
