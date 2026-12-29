//! What the density-matrix routes share when they read a Pulseq file: the pulse in Hz, its transmit
//! channels, the gradient while it plays and the receiver.

use crate::MAX_RF_SAMPLES;
use std::f64::consts::TAU;
use std::ops::Range;
use vlab_hardware::girf::b0_integral_cycles;
use vlab_pulseq::echo;
use vlab_pulseq::seq::{Block, RfEvent, Sequence, Waveform};

/// Largest phase, in cycles, by which a gradient may stray from its mean within one part of a pulse
/// at [`PART_REACH_M`] from the isocentre.
const PART_CYCLES: f64 = 1e-3;
const PART_REACH_M: f64 = 0.1;
/// Longest step in which a gradient that changes during a pulse is sampled.
const PART_RASTER_S: f64 = 10e-6;

/// Bring a FID `Mx + i My`, in which a spin at `+f` Hz turns as `exp(+2 pi i f t)`, into the frame
/// of the receiver: a factor `exp(-i phase)`, so that a spin at the frequency of the ADC stands
/// still and a pulse and an ADC with the same phase leave the signal as it was. The image routes
/// detect the conjugate `Mx - i My` and therefore use `exp(+i phase)`.
pub(crate) fn demodulate(
    fid: &mut [[f64; 2]],
    dwell_s: f64,
    freq_hz: f64,
    phase_rad: f64,
    phase_mod: Option<&[f64]>,
) {
    for (k, slot) in fid.iter_mut().enumerate() {
        let t = (k as f64 + 0.5) * dwell_s;
        let own = phase_mod.and_then(|m| m.get(k)).copied().unwrap_or(0.0);
        let (s, c) = (phase_rad + TAU * freq_hz * t + own).sin_cos();
        let [re, im] = *slot;
        *slot = [re * c + im * s, im * c - re * s];
    }
}

/// Step and samples of a pulse in Hz. A block pulse in the frame of its carrier is written out.
pub(crate) fn rf_waveform(ev: &RfEvent, gamma_hz_t: f64) -> (f64, Vec<[f64; 2]>) {
    if !ev.is_carrier_block() {
        let b1 = ev.rf.b1.iter().map(|&(bx, by)| [bx * gamma_hz_t, by * gamma_hz_t]).collect();
        return (ev.rf.dt, b1);
    }
    let duration = ev.rf.duration();
    let n = ((ev.freq.abs() * duration / 0.05).ceil() as usize).clamp(1, MAX_RF_SAMPLES);
    let dt = duration / n as f64;
    let (bx, by) = ev.rf.b1[0];
    let b1 = (0..n)
        .map(|k| {
            let (s, c) = (TAU * ev.freq * (k as f64 + 0.5) * dt).sin_cos();
            [(bx * c - by * s) * gamma_hz_t, (bx * s + by * c) * gamma_hz_t]
        })
        .collect();
    (dt, b1)
}

/// The complex sum of shim weights and transmit fields; without fields, of the weights alone.
pub(crate) fn shim_sum(
    weights: &[[f64; 2]],
    fields: Option<impl Iterator<Item = [f64; 2]>>,
) -> (f64, f64) {
    match fields {
        Some(fields) => weights.iter().zip(fields).fold((0.0, 0.0), |(re, im), (w, m)| {
            (re + w[0] * m[0] - w[1] * m[1], im + w[0] * m[1] + w[1] * m[0])
        }),
        None => weights.iter().fold((0.0, 0.0), |(re, im), w| (re + w[0], im + w[1])),
    }
}

/// Successive samples of a pulse that see one gradient and one field offset.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RfPart {
    pub samples: Range<usize>,
    pub gradient_hz_per_m: [f64; 3],
    pub b0_hz: f64,
}

/// Cut a pulse of `n` samples where its gradient or field offset changes. The first number tells
/// in how many equal pieces every sample must be split first; the ranges count those pieces. A
/// pulse on a constant gradient stays whole.
pub(crate) fn rf_parts(
    seq: &Sequence,
    block: &Block,
    ev: &RfEvent,
    b0_wave: Option<&Waveform>,
    (dt_s, n): (f64, usize),
    gamma_ratio: f64,
) -> (usize, Vec<RfPart>) {
    let mean = |a: f64, time: f64| {
        let gradient = echo::moments(seq, block, a, a + time).map(|v| v * gamma_ratio / time);
        let b0 = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, a, a + time) * gamma_ratio / time);
        (gradient, b0)
    };
    let duration = ev.rf.duration();
    let whole = |samples: usize| {
        let (gradient_hz_per_m, b0_hz) =
            if duration > 0.0 { mean(ev.delay, duration) } else { ([0.0; 3], 0.0) };
        vec![RfPart { samples: 0..samples, gradient_hz_per_m, b0_hz }]
    };
    if n == 0 || (b0_wave.is_none() && block.gradients.iter().all(Option::is_none)) {
        return (1, whole(n));
    }
    let split = ((dt_s / PART_RASTER_S - 1e-9).ceil() as usize).max(1);
    let (dt, total) = (dt_s / split as f64, n * split);
    let mut starts = vec![0];
    let (mut low, mut high) = ([f64::INFINITY; 4], [f64::NEG_INFINITY; 4]);
    for j in 0..total {
        let a = ev.delay + j as f64 * dt;
        let ([x, y, z], b0) = mean(a, dt);
        let now = [x * PART_REACH_M, y * PART_REACH_M, z * PART_REACH_M, b0];
        for i in 0..4 {
            low[i] = low[i].min(now[i]);
            high[i] = high[i].max(now[i]);
        }
        let first = *starts.last().expect("a part");
        let time = (j + 1 - first) as f64 * dt;
        if (0..4).any(|i| (high[i] - low[i]) * time > PART_CYCLES) && j > first {
            starts.push(j);
            (low, high) = (now, now);
        }
    }
    if starts.len() == 1 {
        return (1, whole(n));
    }
    starts.push(total);
    let parts = starts
        .windows(2)
        .map(|w| {
            let time = (w[1] - w[0]) as f64 * dt;
            let (gradient_hz_per_m, b0_hz) = mean(ev.delay + w[0] as f64 * dt, time);
            RfPart { samples: w[0]..w[1], gradient_hz_per_m, b0_hz }
        })
        .collect();
    (split, parts)
}

/// Every sample `split` times in a row.
pub(crate) fn split_samples(b1: Vec<[f64; 2]>, split: usize) -> Vec<[f64; 2]> {
    if split == 1 {
        return b1;
    }
    b1.iter().flat_map(|b| std::iter::repeat_n(*b, split)).collect()
}

#[cfg(test)]
mod tests {
    use crate::*;
    use std::f64::consts::TAU;
    use vlab_pulseq::seq;

    /// Hard 90-degree pulse of 0.1 ms, then an ADC of 256 samples of 1 ms.
    fn fid_file(rf_phase: f64, adc_freq: f64, adc_phase: f64) -> Sequence {
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
             BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
             [BLOCKS]\n1 10 1 0 0 0 0 0\n2 25600 0 0 0 0 1 0\n\
             [RF]\n1 2500 1 2 3 50 0 0 0 0 {rf_phase} e\n\
             [ADC]\n1 256 1000000 0 0 0 {adc_freq} {adc_phase} 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\n\nshape_id 2\nnum_samples 2\n0\n0\n\n\
             shape_id 3\nnum_samples 2\n0\n100\n"
        );
        seq::parse(&text, 7.0).unwrap()
    }

    fn singlet(hz: f64, field_t: f64) -> SpinSystem {
        SpinSystem {
            name: "singlet".into(),
            shifts_ppm: vec![hz / (vlab_primitives::GAMMA_HZ_PER_T * field_t * 1e-6)],
            couplings: Vec::new(),
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }
    }

    fn sodium(freq_hz: f64) -> GeneralQuadrupolarSystem {
        GeneralQuadrupolarSystem {
            spin_twice: 3,
            freq_hz,
            quadrupolar_hz: 0.0,
            redfield: None,
            t2_fast_s: 1e6,
            t2_slow_s: 1e6,
            t1_s: None,
            scale: 1.0,
        }
    }

    fn at_zero_ppm() -> MrsSettings {
        MrsSettings { center_ppm: 0.0, samples: 256, bandwidth_hz: 1000.0, ..Default::default() }
    }

    /// The FID of one spin at `hz` behind the receiver of the file, by all three routes.
    fn received(seq: &Sequence, hz: f64) -> [Vec<[f64; 2]>; 3] {
        let ro = steps_from_sequence(seq).unwrap();
        let (sys, set) = (singlet(hz, 7.0), at_zero_ppm());
        let mut hilbert =
            simulate(&sys, &MrsSequence::Custom { steps: ro.steps.clone() }, set).unwrap();
        ro.apply_to_result(&mut hilbert);
        let mut liouville = simulate_liouville(
            &sys,
            &ro.steps,
            &RedfieldModel::default(),
            LiouvilleConfig::default(),
            set,
        )
        .unwrap();
        ro.apply_to_liouville(&mut liouville);
        let quad = quadrupolar_steps_from_sequence(seq, false).unwrap();
        let mut sodium =
            simulate_quadrupolar_general(&sodium(hz), &quad.steps, 256, 1000.0, 1.0).unwrap();
        quad.apply_to_result(&mut sodium);
        [hilbert.fid, liouville.fid, sodium.fid]
    }

    /// Mean turn per sample in Hz, for samples of 1 ms.
    fn turn_hz(fid: &[[f64; 2]]) -> f64 {
        let sum = fid.windows(2).fold([0.0; 2], |s, w| {
            let ([a, b], [c, d]) = (w[0], w[1]);
            [s[0] + a * c + b * d, s[1] + a * d - b * c]
        });
        sum[1].atan2(sum[0]) / TAU * 1e3
    }

    #[test]
    fn the_receiver_stands_still_with_a_spin_at_its_frequency() {
        for fid in received(&fid_file(0.0, 100.0, 0.0), 100.0) {
            // The receiver once turned the other way: 200 Hz.
            assert!(turn_hz(&fid).abs() < 1e-3, "{} Hz", turn_hz(&fid));
        }
        for fid in received(&fid_file(0.0, 0.0, 0.0), 100.0) {
            assert!((turn_hz(&fid) - 100.0).abs() < 1e-3);
        }
    }

    #[test]
    fn a_pulse_and_a_receiver_with_one_phase_leave_the_signal_as_it_was() {
        let plain = received(&fid_file(0.0, 0.0, 0.0), 20.0);
        let turned = received(&fid_file(0.7, 0.0, 0.7), 20.0);
        for (a, b) in plain.iter().zip(&turned) {
            for (p, q) in a.iter().zip(b) {
                assert!((p[0] - q[0]).hypot(p[1] - q[1]) < 1e-6, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn the_steady_state_follows_the_pulses_of_the_sequence() {
        let sys = singlet(0.0, 7.0);
        let factor = |sequence: &MrsSequence, tr: f64, t1: f64| {
            let full = simulate(&sys, sequence, at_zero_ppm()).unwrap().fid[0];
            let set = MrsSettings { tr_s: Some(tr), t1_s: Some(t1), ..at_zero_ppm() };
            let less = simulate(&sys, sequence, set).unwrap().fid[0];
            less[0].hypot(less[1]) / full[0].hypot(full[1])
        };
        let (tr, t1, te) = (2.0_f64, 1.4_f64, 0.068_f64);
        let e1 = (-tr / t1).exp();
        assert!((factor(&MrsSequence::PulseAcquire, tr, t1) - (1.0 - e1)).abs() < 1e-9);
        // The refocusing pulse turns what has recovered since the excitation: 0.7486, not 0.7603.
        let echo = 1.0 - 2.0 * (-(tr - 0.5 * te) / t1).exp() + e1;
        let got = factor(&MrsSequence::SpinEcho { te_s: te }, tr, t1);
        assert!((got - echo).abs() < 1e-9 && (got - 0.7486).abs() < 1e-3, "{got} {echo}");
        let ernst = MrsSequence::Custom {
            steps: vec![MrsStep::HardPulse { angle_deg: 30.0, phase_deg: 0.0 }],
        };
        let expected = (1.0 - e1) / (1.0 - 30.0_f64.to_radians().cos() * e1);
        assert!((factor(&ernst, tr, t1) - expected).abs() < 1e-9);
        // Inversion recovery: what comes back after the inversion does not scale with the steady state.
        let (sys, ti) = (SpinSystem { t1_s: Some(t1), ..sys.clone() }, 0.5);
        let pulse = |angle_deg: f64| MrsStep::HardPulse { angle_deg, phase_deg: 0.0 };
        let sequence = MrsSequence::Custom {
            steps: vec![pulse(180.0), MrsStep::Delay { duration_s: ti }, pulse(90.0)],
        };
        let set = MrsSettings { tr_s: Some(tr), t1_s: Some(t1), ..at_zero_ppm() };
        let got = simulate(&sys, &sequence, set).unwrap().fid[0][1];
        let expected = 1.0 - 2.0 * (-ti / t1).exp() + e1;
        assert!((got - expected).abs() < 1e-9, "{got} {expected}");
        // A sequence that is longer than TR, or TR without T1, has no steady state.
        for (tr_s, t1_s) in [(Some(0.01), Some(1.4)), (Some(2.0), None)] {
            let set = MrsSettings { tr_s, t1_s, ..at_zero_ppm() };
            assert!(simulate(&sys, &MrsSequence::SpinEcho { te_s: te }, set).is_err());
        }
    }

    #[test]
    fn a_gradient_that_changes_during_the_pulse_is_followed() {
        // A pulse of 2 ms and 90 degrees starts together with a gradient that needs 1 ms to rise.
        let text = "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
             BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\
             [BLOCKS]\n1 300 1 0 0 1 0 0\n2 400 0 0 0 0 1 0\n\
             [RF]\n1 125 1 2 3 1000 0 0 0 0 0 e\n\
             [TRAP]\n1 100000 1000 1000 1000 0\n\
             [ADC]\n1 4 1000000 0 0 0 0 0 0\n\
             [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\n\nshape_id 2\nnum_samples 2\n0\n0\n\n\
             shape_id 3\nnum_samples 2\n0\n2000\n";
        let seq = seq::parse(text, 7.0).unwrap();
        let ro = steps_from_sequence_localized(&seq).unwrap();
        let sys = singlet(0.0, 7.0);
        let sequence = MrsSequence::Custom { steps: ro.steps };
        for z in [-0.004, 0.002, 0.005] {
            let voxel = Voxel { size_m: [1e-3; 3], points: [1; 3], centre_m: [0.0, 0.0, z] };
            let set = MrsSettings { samples: 4, ..at_zero_ppm() };
            let s = simulate_voxel(&sys, &sequence, set, &voxel).unwrap().fid[0];
            // A second route: the Bloch equation in steps of 0.1 us.
            let (dt, w1) = (1e-7, TAU * 125.0);
            let mut m = [0.0, 0.0, 1.0_f64];
            for k in 0..20_000 {
                let gradient = 1e5 * ((k as f64 + 0.5) * dt / 1e-3).min(1.0);
                let wz = TAU * gradient * z;
                let w = w1.hypot(wz);
                let ((sin, cos), n) = ((w * dt).sin_cos(), [w1 / w, 0.0, wz / w]);
                let dot = n[0] * m[0] + n[2] * m[2];
                // `vlab` turns z towards +y about +x, and precession is from x towards y.
                let cross = [-n[2] * m[1], n[2] * m[0] + n[0] * m[2], -n[0] * m[1]];
                m = [0, 1, 2].map(|i| m[i] * cos + cross[i] * sin + n[i] * dot * (1.0 - cos));
            }
            let expected = m[0].hypot(m[1]);
            let got = s[0].hypot(s[1]);
            assert!((got - expected).abs() < 2e-3, "z = {z}: {got} against {expected}");
        }
    }

    #[test]
    fn a_quadrupolar_pulse_far_from_the_carrier_does_not_depend_on_its_samples() {
        // One sample of 1 ms, once cut into 13 steps for its amplitude alone. A spin at 13 kHz made
        // one full turn in each, and the pulse excited it as if on resonance.
        let run = |n: usize, offset_hz: f64, freq_hz: f64| {
            let pulse = QuadrupolarStep::ShapedPulse {
                dt_s: 1e-3 / n as f64,
                b1_hz: vec![[250.0, 0.0]; n],
                offset_hz,
            };
            let s = simulate_quadrupolar_general(&sodium(freq_hz), &[pulse], 1, 1000.0, 1.0)
                .unwrap()
                .fid[0];
            s[0].hypot(s[1])
        };
        let on_resonance = run(1, 0.0, 0.0);
        for (offset, freq) in [(0.0, 13_000.0), (13_000.0, 0.0)] {
            let (one, many) = (run(1, offset, freq), run(1000, offset, freq));
            assert!((one - many).abs() < 2e-3 * on_resonance, "{one} against {many}");
            assert!(one < 0.05 * on_resonance, "{one} of {on_resonance}");
        }
    }
}
