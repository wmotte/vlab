use super::*;
use serde_json::{Value, json};
use vlab_hardware::nonlinear::{DynamicB0Channel, PolyTerm};
use vlab_pulseq::seq::{Adc, Block, RfEvent};

/// Pulses of 0.1 ms, each with a bipolar gradient of 2 x 2 ms along x and three samples of 1 ms.
fn bipolar(shots: usize, g: f64) -> Sequence {
    let mut seq = Sequence {
        version: (1, 5, 0),
        definitions: BTreeMap::from([("GradientRasterTime".into(), "1e-5".into())]),
        blocks: Vec::new(),
        rf: vec![RfEvent {
            delay: 0.0,
            rf: Rf { b1: vec![(1e-6, 0.0)], dt: 1e-4 },
            center: Some(5e-5),
            freq: 0.0,
            use_: RfUse::Excitation,
        }],
        rf_numbers: vec![1],
        gradients: vec![vec![(0.0, g), (2e-3, g), (2e-3, -g), (4e-3, -g)]],
        adc: vec![Adc { samples: 3, dwell: 1e-3, delay: 0.0, freq: 0.0, phase: 0.0 }],
        ..Sequence::default()
    };
    let block = |duration, rf, gradient, adc| Block {
        duration,
        rf,
        gradients: [gradient, None, None],
        adc,
    };
    for _ in 0..shots {
        seq.blocks.push(block(1e-4, Some(0), None, None));
        seq.blocks.push(block(4e-3, None, Some(0), None));
        seq.blocks.push(block(3e-3, None, None, Some(0)));
    }
    seq
}

fn request(x: f64, more: Value) -> Acquisition {
    let mut all = json!({
        "xyz_m": [[x, 0.0, 0.0]], "receive": [[[1.0, 0.0]]], "b0_hz": [0.0], "r2star_per_s": [0.0],
    });
    all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    serde_json::from_value(all).unwrap()
}

fn one_field(channel: bool, waveform: Vec<(f64, f64)>, px: u8, coeff: f64) -> NonlinearFields {
    let terms = vec![PolyTerm { px, py: 0, pz: 0, coeff }];
    if channel {
        let dynamic_b0 = vec![DynamicB0Channel { name: String::new(), terms, waveform }];
        NonlinearFields { dynamic_b0, ..Default::default() }
    } else {
        NonlinearFields { static_b0_hz: terms, ..Default::default() }
    }
}

/// The signal of one point is `exp(-i 2 pi cycles)`.
fn assert_cycles(samples: &[Vec<Complex>], want: &[f64]) {
    assert_eq!(samples.len(), want.len());
    for (j, (row, cycles)) in samples.iter().zip(want).enumerate() {
        let (s, c) = (-TAU * cycles).sin_cos();
        let off = (row[0][0] - c).hypot(row[0][1] - s);
        assert!(off < 1e-9, "sample {j}: {:?} instead of {:?}", row[0], [c, s]);
    }
}

#[test]
fn a_moving_point_keeps_the_phase_of_a_bipolar_gradient() {
    let (g, v, x) = (0.02, 0.3, 0.013);
    let mut scan = request(
        x,
        json!({"image": [[1.0, 0.0]], "motion": {"kind": "linear", "velocity_m_s": [v, 0.0, 0.0]}}),
    );
    scan.use_sequence(&bipolar(1, g)).unwrap();
    let got = scan.sample(&BTreeMap::new(), false).unwrap();
    // The area is zero and the first moment is -g (2 ms)^2, wherever time starts.
    assert!(got.k_per_m.iter().flatten().all(|k| k.abs() < 1e-9));
    assert_cycles(&got.samples, &[-GAMMA_HZ_PER_T * g * v * 4e-6; 3]);
}

#[test]
fn a_moving_point_feels_the_field_along_its_path() {
    // 4000 Hz/m, and k from sample to sample in straight lines.
    let (v, x) = (0.3, 0.013);
    let k = [0.0, 20.0, 60.0, 60.0];
    let t = [1e-3, 3e-3, 4e-3, 9e-3];
    let motion = json!({"kind": "linear", "velocity_m_s": [v, 0.0, 0.0]});
    let k_per_m: Vec<_> = k.iter().map(|&k| [k, 0.0, 0.0]).collect();
    let spec = |k: &[[f64; 3]]| json!({"image": [[1.0, 0.0]], "motion": motion, "k_per_m": k, "times_s": t});
    let mut scan = request(x, spec(&k_per_m));
    scan.set_nonlinear(Some(one_field(false, vec![], 1, 4000.0))).unwrap();
    let got = scan.sample(&BTreeMap::new(), false).unwrap();
    let mut cycles = 0.0;
    let want: Vec<f64> = (0..4)
        .map(|j| {
            if j > 0 {
                cycles += (k[j] - k[j - 1]) * (x + 0.5 * v * (t[j] + t[j - 1]));
            }
            cycles + 4000.0 * (x * t[j] + 0.5 * v * t[j] * t[j])
        })
        .collect();
    assert_cycles(&got.samples, &want);

    // How k came to a first sample outside the centre is not known.
    let late: Vec<[f64; 3]> = k_per_m[1..].to_vec();
    let mut unknown = request(x, spec(&k_per_m));
    (unknown.k_per_m, unknown.times_s) = (Some(late), Some(t[1..].to_vec()));
    let error = unknown.sample(&BTreeMap::new(), false).err().expect("unknown start");
    assert!(error.to_string().contains("k = 0"), "{error}");
}

#[test]
fn a_moving_point_follows_deviations_of_k() {
    let (g, v, x) = (0.02, 0.3, 0.013);
    let dk = [0.0, 5.0, 2.0];
    let spec = |dk: [f64; 3]| {
        json!({"image": [[1.0, 0.0]], "delta_k_per_m": dk.map(|k| [k, 0.0, 0.0]),
               "motion": {"kind": "linear", "velocity_m_s": [v, 0.0, 0.0]}})
    };
    let mut scan = request(x, spec(dk));
    scan.use_sequence(&bipolar(1, g)).unwrap();
    let got = scan.sample(&BTreeMap::new(), false).unwrap();
    let still = -GAMMA_HZ_PER_T * g * v * 4e-6;
    // Samples at 4.55, 5.55 and 6.55 ms after the middle of the pulse.
    let first = dk[1] * (x + v * 5.05e-3);
    let second = first + (dk[2] - dk[1]) * (x + v * 6.05e-3);
    assert_cycles(&got.samples, &[still, still + first, still + second]);
    let mut unknown = request(x, spec([1.0, 5.0, 2.0]));
    unknown.use_sequence(&bipolar(1, g)).unwrap();
    assert!(unknown.sample(&BTreeMap::new(), false).is_err());
}

#[test]
fn dynamic_b0_runs_on_the_clock_of_the_file() {
    // 100 Hz during the second repetition of 7.1 ms only.
    let wave = vec![(7.1e-3, 0.0), (7.1e-3, 1.0), (14.2e-3, 1.0), (14.2e-3, 0.0)];
    let want: Vec<f64> =
        [0.0, 0.0, 0.0, 4.55e-3, 5.55e-3, 6.55e-3].map(|t: f64| 100.0 * t).to_vec();
    for motion in [Value::Null, json!({"kind": "linear", "velocity_m_s": [0.0, 0.1, 0.0]})] {
        let mut scan =
            request(0.0, json!({"shot_images": [[[1.0, 0.0]], [[1.0, 0.0]]], "motion": motion}));
        scan.set_nonlinear(Some(one_field(true, wave.clone(), 0, 100.0))).unwrap();
        scan.use_sequence(&bipolar(2, 0.0)).unwrap();
        let got = scan.sample(&BTreeMap::new(), false).unwrap();
        assert_cycles(&got.samples, &want);
    }
}

fn excitation() -> Value {
    let row = |v: f64| {
        let mut row = vec![[0.0, 0.0]; 8];
        row[0][0] = v;
        row
    };
    json!({"tissue": "W", "hz_per_volt": [row(1.0)], "volts": vec![row(200.0); 100], "dt_s": 1e-5})
}

#[test]
fn the_field_model_also_works_during_a_given_pulse() {
    let tissues = BTreeMap::from([("W".to_string(), Tissue::water(1.0, 1.0, 0.1, 0.1))]);
    let spec = json!({"ptx": excitation(), "k_per_m": [[0.0, 0.0, 0.0]], "times_s": [2e-3]});
    let mut by_model = request(0.0, spec.clone());
    by_model.set_nonlinear(Some(one_field(false, vec![], 0, 150.0))).unwrap();
    let mut direct = request(0.0, spec.clone());
    direct.b0_hz = vec![150.0];
    let [a, b] = [&by_model, &direct].map(|s| s.sample(&tissues, false).unwrap());
    assert!((a.states.unwrap()[0][2] - b.states.unwrap()[0][2]).abs() < 1e-12);
    assert!((a.samples[0][0][0] - b.samples[0][0][0]).abs() < 1e-12);
    // A wave that is on during the pulse of 1 ms and the 2 ms after it is the same constant field.
    let mut waved = request(0.0, spec);
    let wave = vec![(0.0, 1.0), (3e-3, 1.0)];
    waved.set_nonlinear(Some(one_field(true, wave, 0, 150.0))).unwrap();
    let c = waved.sample(&tissues, false).unwrap();
    assert!((c.samples[0][0][0] - b.samples[0][0][0]).abs() < 1e-12);
    assert!((c.samples[0][0][1] - b.samples[0][0][1]).abs() < 1e-12);
}

#[test]
fn a_pulse_needs_an_eddy_offset_for_every_step() {
    let tissues = BTreeMap::from([("W".to_string(), Tissue::water(1.0, 1.0, 0.1, 0.1))]);
    for steps in [3, 101] {
        let mut pulse = excitation();
        pulse["b0_eddy_hz"] = json!(vec![0.0; steps]);
        let scan =
            request(0.0, json!({"ptx": pulse, "k_per_m": [[0.0, 0.0, 0.0]], "times_s": [2e-3]}));
        assert!(scan.sample(&tissues, false).is_err());
    }
}

#[test]
fn dynamic_ptx_trajectory_supports_non_h1_nucleus() {
    // 2-channel dynamic Pulseq 1.5.1 excitation (100 us, ch0 = 2500 Hz -> 90 deg for ANY nucleus!)
    let text = "\
[VERSION]
major 1
minor 5
revision 1

[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6

[BLOCKS]
1 10 1 0 0 0 0 0
2 10 0 0 0 0 1 0

[RF]
1 2500 1 2 3 50.0 0 0 0 0 0 e

[ADC]
1 1 10000 0 0 0 0 0 0

[SHAPES]
shape_id 1
num_samples 4
1.0
1.0
0.0
0.0

shape_id 2
num_samples 4
0.0
0.0
0.0
0.0

shape_id 3
num_samples 4
25.0
75.0
25.0
75.0
";
    let tissues = BTreeMap::from([("Na".to_string(), Tissue::water(1.0, 10.0, 10.0, 10.0))]);
    let mut scan = request(
        0.0,
        json!({
            "sequence_ptx": {
                "tissue": "Na",
                "hz_per_volt": [[[1.0, 0.0], [0.0, 0.0]]],
                "volts_per_hz": 1.0,
                "block": 1
            }
        }),
    );
    scan.use_pulseq_for_nucleus(text, 7.0, vlab_primitives::Nucleus::Na23, None, None, None)
        .expect("23Na dynamic pTx trajectory must succeed");
    let out = scan.sample(&tissues, false).unwrap();
    let mag = out.samples[0][0][0].hypot(out.samples[0][0][1]);
    assert!((mag - 1.0).abs() < 1e-2, "23Na 90-deg dynamic pTx excitation magnitude {mag} != 1.0");
}
