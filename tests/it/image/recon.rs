use super::*;

#[test]
fn cartesian_grid_is_found_for_either_direction_and_half_sample_offsets() {
    use vlab::image::reconstruct;
    for fov in [0.192, 0.20, 0.21, 0.22] {
        for offset in [-0.5, 0.0, 0.3, 0.5] {
            for reversed in [false, true] {
                for n in [15usize, 16] {
                    let ph = disk(n, fov);
                    let axis =
                        |i: usize, o: f64| (i as f64 - (n / 2) as f64 + o) / fov * (1.0 + 1e-14);
                    let k: Vec<[f64; 3]> = (0..n * n)
                        .map(|j| {
                            let x = if reversed { n - 1 - j % n } else { j % n };
                            [axis(x, offset), axis(j / n, 0.0), 0.0]
                        })
                        .collect();
                    let y = direct_kspace(&ph, &k, &[]);
                    let what = format!("fov {fov} offset {offset} reversed {reversed} n {n}");
                    let r = reconstruct(&ph, &k, &y, ReconMethod::CartesianFft)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let (_, rmse) = against_truth(&ph, &r.magnitude);
                    assert!(rmse < 1e-9, "{what}: rmse {rmse:.2e}");
                }
            }
        }
    }
}

#[test]
fn adjoint_density_weights_hold_for_any_sampling_pattern_and_size() {
    use vlab::image::reconstruct;
    let fov = 0.2;
    let run = |ph: &ImagePhantom, k: &[[f64; 3]], what: &str, limit: f64| {
        let y = direct_kspace(ph, k, &[]);
        for method in [ReconMethod::Adjoint, ReconMethod::Nufft] {
            let r = reconstruct(ph, k, &y, method).unwrap();
            let (mean, rmse) = against_truth(ph, &r.magnitude);
            println!("{what} ({} samples) {}: mean {mean:.4} rmse {rmse:.4}", k.len(), r.method);
            if method == ReconMethod::Adjoint {
                assert!((mean - 1.0).abs() < limit && rmse < limit, "{what}: {mean:.4} {rmse:.4}");
            }
        }
    };
    // Twice oversampled readout, 1800 to 4608 samples: the box of k-space is uniform.
    for n in [30usize, 32, 34, 48] {
        let k: Vec<[f64; 3]> = (0..2 * n * n)
            .map(|j| {
                let (x, y) = (j % (2 * n), j / (2 * n));
                [(x as f64 / 2.0 - (n / 2) as f64) / fov, (y as f64 - (n / 2) as f64) / fov, 0.0]
            })
            .collect();
        run(&disk(n, fov), &k, &format!("oversampled n={n}"), 0.02);
    }
    // Sampling on the ramps of the readout: dense at both ends, wide in the middle.
    let n = 32usize;
    let m = 96usize;
    let k: Vec<[f64; 3]> = (0..m * n)
        .map(|j| {
            let x = (j % m) as f64 / (m - 1) as f64 * 2.0 - 1.0;
            let x = if (j / m).is_multiple_of(2) { x } else { -x };
            [16.0 * (0.5 * PI * x).sin() / fov, ((j / m) as f64 - 16.0) / fov, 0.0]
        })
        .collect();
    run(&disk(n, fov), &k, "ramp-sampled", 0.05);
}

#[test]
fn adjoint_weights_keep_their_scale_when_a_radial_or_spiral_scan_grows() {
    use vlab::image::reconstruct;
    let (n, fov) = (32usize, 0.2);
    let ph = disk(n, fov);
    let radial = |spokes: usize, read: usize| -> Vec<[f64; 3]> {
        (0..spokes * read)
            .map(|j| {
                let (s, c) = (PI * (j / read) as f64 / spokes as f64).sin_cos();
                let q = ((j % read) as f64 / read as f64 - 0.5) * n as f64 / fov;
                [q * c, q * s, 0.0]
            })
            .collect()
    };
    let spiral = |m: usize| -> Vec<[f64; 3]> {
        (0..m)
            .map(|j| {
                let q = 16.0 * (j as f64 / m as f64).sqrt();
                let (s, c) = (2.0 * PI * q).sin_cos();
                [q * c / fov, q * s / fov, 0.0]
            })
            .collect()
    };
    for (what, small, large) in
        [("radial", radial(48, 40), radial(64, 64)), ("spiral", spiral(1900), spiral(4000))]
    {
        let mut seen = Vec::new();
        for k in [small, large] {
            let y = direct_kspace(&ph, &k, &[]);
            let r = reconstruct(&ph, &k, &y, ReconMethod::Adjoint).unwrap();
            let (mean, rmse) = against_truth(&ph, &r.magnitude);
            println!("{what} {} samples: mean {mean:.4} rmse {rmse:.4}", k.len());
            assert!((mean - 1.0).abs() < 0.06, "{what}: mean {mean:.4}");
            seen.push((mean, rmse));
        }
        assert!(seen[1].1 < 1.1 * seen[0].1, "{what}: {seen:?}");
    }
}

#[test]
fn nufft_image_has_the_amplitude_of_the_object() {
    use vlab::image::nufft_reconstruct;
    let (n, fov) = (32usize, 0.2);
    let ph = disk(n, fov);
    let k: Vec<[f64; 3]> = (0..n * n)
        .map(|j| [((j % n) as f64 - 16.0) / fov, ((j / n) as f64 - 16.0) / fov, 0.0])
        .collect();
    let r = nufft_reconstruct(&ph, &k, &direct_kspace(&ph, &k, &[])).unwrap();
    let (mean, rmse) = against_truth(&ph, &r.magnitude);
    assert!((mean - 1.0).abs() < 0.02 && rmse < 0.02, "mean {mean} rmse {rmse}");
}

/// Every line in its own shot: gradient echo, or a spin echo with the pulse of 180 degrees between
/// the prephaser and the readout, followed by `echoes - 1` further refocused readouts.
fn shots(n: usize, fov: f64, spin_echo: bool, echoes: usize) -> Sequence {
    let mut seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 3.2e-3, 1e-3, 5.0, None);
    if !spin_echo {
        return seq;
    }
    seq.rf.push(hard_pulse(180.0, 10e-6, RfUse::Refocusing));
    let mut blocks = Vec::new();
    for line in seq.blocks.chunks(5) {
        let mut pre = line[1].clone();
        // The refocusing pulse turns k around, so the prephaser has the opposite sign.
        for g in pre.gradients.iter_mut().flatten() {
            let turned = seq.gradients[*g].iter().map(|&(t, v)| (t, -v)).collect();
            seq.gradients.push(turned);
            *g = seq.gradients.len() - 1;
        }
        blocks.extend([line[0].clone(), pre, block(4e-3, None, None)]);
        blocks.push(block(10e-6, Some(1), None));
        blocks.push(line[2].clone());
        for _ in 1..echoes {
            // k returns to its start, is mirrored twice and read again.
            let back = seq.gradients[line[2].gradients[0].unwrap()]
                .iter()
                .map(|&(t, v)| (t, -v))
                .collect();
            seq.gradients.push(back);
            let back = Block {
                gradients: [Some(seq.gradients.len() - 1), None, None],
                ..block(3.2e-3, None, None)
            };
            blocks.extend([back, block(10e-6, Some(1), None), block(2e-3, None, None)]);
            blocks.push(block(10e-6, Some(1), None));
            blocks.push(line[2].clone());
        }
        blocks.extend([line[3].clone(), line[4].clone()]);
    }
    seq.blocks = blocks;
    seq
}

#[test]
fn b0_correction_follows_the_phase_since_the_excitation() {
    let (n, fov) = (16usize, 0.2);
    let mut ph = disk(n, fov);
    for (what, spin_echo, echoes) in
        [("gradient echo", false, 1), ("spin echo", true, 1), ("two spin echoes", true, 2)]
    {
        let seq = shots(n, fov, spin_echo, echoes);
        ph.b0_hz.clear();
        let reference = simulate_image(&seq, &ph, &one_pool(ReconMethod::Auto)).unwrap();
        assert_eq!(reference.recon_method, "cartesian-fft", "{what}");
        ph.b0_hz = (0..n * n).map(|i| 60.0 * ((i % n) as f64 / 8.0 - 1.0) + 35.0).collect();
        let r = simulate_image(&seq, &ph, &one_pool(ReconMethod::B0Corrected)).unwrap();
        let (a, b) = (r.magnitude.unwrap(), reference.magnitude.unwrap());
        let worst = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 0.03, "{what}: largest difference {worst:.4}");
    }
}

/// A window of ones changes nothing, so asking for one gives the image without a window. It used to
/// take another road, with the time since the start of the scan and without the noise covariance.
#[test]
fn a_reconstruction_with_options_gets_the_same_input_as_without() {
    use vlab::image::{Apodization, ReconOptions, reconstruct_with_options};
    let ones = ReconOptions {
        apodization: Apodization::Fermi { radius: 1e6, width: 0.05 },
        ..Default::default()
    };
    let far =
        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    let (n, fov) = (16usize, 0.2);
    let mut ph = disk(n, fov);
    let seq = shots(n, fov, true, 1);
    ph.b0_hz = (0..n * n).map(|i| 60.0 * ((i % n) as f64 / 8.0 - 1.0) + 35.0).collect();
    let plain = one_pool(ReconMethod::B0Corrected);
    let with = ImageSettings { recon_options: ones.clone(), ..plain.clone() };
    let a = simulate_image(&seq, &ph, &plain).unwrap();
    let b = simulate_image(&seq, &ph, &with).unwrap();
    let truth = a.magnitude.unwrap();
    assert!(far(&truth, &b.magnitude.unwrap()) < 2e-3);
    let old = reconstruct_with_options(
        &ph,
        &b.k_per_m,
        &b.times_s,
        &b.kspace.unwrap(),
        ReconMethod::B0Corrected,
        &ones,
    );
    // Seconds instead of milliseconds: far off, or more time segments than allowed.
    assert!(old.is_err() || far(&truth, &old.unwrap().magnitude) > 0.1);

    // Two coils of which one is noisier.
    ph.b0_hz.clear();
    let ramp = |up: bool| {
        let place = move |i: usize| if up { i / n } else { n - 1 - i / n } as f64;
        (0..n * n).map(|i| [0.5 + place(i) / n as f64, 0.0]).collect::<Vec<_>>()
    };
    ph.coil_maps = vec![ramp(true), ramp(false)];
    let mut half = shots(n, fov, false, 1);
    half.blocks = half.blocks.chunks(5).step_by(2).flatten().cloned().collect();
    let plain = ImageSettings {
        noise_sigma: 0.02,
        noise_covariance: vec![vec![[1.0, 0.0], [0.0; 2]], vec![[0.0; 2], [9.0, 0.0]]],
        ..one_pool(ReconMethod::Sense)
    };
    let with = ImageSettings { recon_options: ones.clone(), ..plain.clone() };
    let a = simulate_image(&half, &ph, &plain).unwrap();
    let b = simulate_image(&half, &ph, &with).unwrap();
    assert_eq!(a.magnitude, b.magnitude);
    assert_eq!(a.g_factor, b.g_factor);
    let ks = b.kspace.unwrap();
    let old = reconstruct_with_options(&ph, &b.k_per_m, &b.times_s, &ks, ReconMethod::Sense, &ones)
        .unwrap();
    assert!(far(&a.g_factor.unwrap(), &old.g_factor.unwrap()) > 0.01);

    // The size of the image is that of the voxels in it.
    ph.coil_maps.clear();
    let cropped = ImageSettings {
        recon_options: ReconOptions { crop_readout_os: 2, ..Default::default() },
        ..one_pool(ReconMethod::Auto)
    };
    let r = simulate_image(&shots(n, fov, false, 1), &ph, &cropped).unwrap();
    assert_eq!(r.dims, [n / 2, n, 1]);
    assert_eq!(r.fov_m[0], fov / 2.0);
    assert_eq!(r.magnitude.unwrap().len(), n * n / 2);
}

#[test]
fn b0_correction_resolves_the_field_or_refuses() {
    use vlab::image::b0_corrected_reconstruct;
    let (n, fov, span) = (24usize, 0.2, 40e-3);
    let k: Vec<[f64; 3]> = (0..n * n)
        .map(|j| {
            let x = if j / n % 2 == 1 { n - 1 - j % n } else { j % n };
            [(x as f64 - 12.0) / fov, ((j / n) as f64 - 12.0) / fov, 0.0]
        })
        .collect();
    let times: Vec<f64> = (0..n * n).map(|j| 2e-3 + span * j as f64 / (n * n) as f64).collect();
    for (half, centre) in [(20.0, 0.0), (50.0, 300.0), (100.0, -40.0)] {
        let mut ph = disk(n, fov);
        ph.b0_hz = (0..n * n).map(|i| half * ((i % n) as f64 / 12.0 - 1.0) + centre).collect();
        let y = direct_kspace(&ph, &k, &times);
        let r = b0_corrected_reconstruct(&ph, &k, &times, &y, 1e-6, 200).unwrap();
        let (mean, rmse) = against_truth(&ph, &r.magnitude);
        assert!(rmse < 5e-3, "+-{half} Hz around {centre}: {} {mean:.4} {rmse:.4}", r.method);
    }
    let mut ph = disk(n, fov);
    ph.b0_hz = (0..n * n).map(|i| if i == 0 { -1e5 } else { 1e5 }).collect();
    let y = vec![vec![[1.0, 0.0]]; n * n];
    let e = b0_corrected_reconstruct(&ph, &k, &times, &y, 1e-4, 1).err().expect("refusal");
    assert!(e.to_string().contains("segments"), "{e}");
}

fn trigger() -> vlab::seq::TriggerEvent {
    vlab::seq::TriggerEvent { trigger_type: 1, channel: 1, delay_s: 0.0, duration_s: 0.0 }
}

#[test]
fn trigger_waits_hit_every_period_also_after_dummies() {
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    for _ in 0..3 {
        for j in 0..10 {
            seq.blocks.push(block(0.1, (j == 0).then_some(0), (j == 1).then_some(0)));
            seq.triggers.push((j == 0).then(trigger));
        }
    }
    let ph = one_voxel(Tissue::water(1.0, 1.0, 10.0, 10.0));
    let mut set = one_pool(ReconMethod::None);
    set.trigger_period_s = Some(1.0);
    let r = simulate_image(&seq, &ph, &set).unwrap();
    for (t, want) in r.times_s.iter().zip([0.1, 1.1, 2.1]) {
        assert!((t - want).abs() < 1e-4, "{:?}", r.times_s);
    }
    // One pulse per cycle of 0.6 s on a trigger of 1 s: from the second pulse on, the time between
    // the pulses is 1 s, so Mz before the pulse is 1 - exp(-1 / T1).
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![block(1e-3, Some(0), None), block(0.599, None, Some(0))];
    seq.triggers = vec![Some(trigger()), None];
    set.dummies = 3;
    let ph = one_voxel(Tissue::water(1.0, 1.0, 0.02, 0.02));
    let y = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    let want = (1.0 - (-1.0_f64).exp()) * (-1e-3_f64 / 0.02).exp();
    assert!((y[0].hypot(y[1]) - want).abs() < 1e-3, "{y:?}, expected {want}");
}

#[test]
fn trigger_wait_keeps_field_phase_when_the_spin_moves() {
    use vlab::hardware::{
        motion::MotionModel,
        nonlinear::{NonlinearFields, PolyTerm},
    };
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    // The gated block has a gradient; it does not act during the wait.
    seq.gradients.push(flat_grad(0.01, 1e-3));
    let mut read = block(1e-3, None, Some(0));
    read.gradients[0] = Some(0);
    seq.blocks = vec![block(1e-3, Some(0), None), read];
    seq.triggers = vec![None, Some(trigger())];
    let field = PolyTerm { px: 0, py: 0, pz: 0, coeff: 12.5 };
    let mut set = one_pool(ReconMethod::None);
    set.trigger_period_s = Some(0.021);
    set.nonlinear = Some(NonlinearFields { static_b0_hz: vec![field], ..Default::default() });
    let ph = one_voxel(Tissue::water(1.0, 1.0, 10.0, 10.0));
    let still = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    set.motion = Some(MotionModel::Linear { velocity_m_s: [1e-9, 0.0, 0.0], accel_m_s2: [0.0; 3] });
    let moving = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    let apart = (still[0] - moving[0]).hypot(still[1] - moving[1]);
    assert!(apart < 1e-5, "{still:?} against {moving:?}");
}

#[test]
fn dynamic_field_in_a_pulse_repeats_every_cycle() {
    use vlab::hardware::nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm};
    let mut seq = empty_seq();
    let b1 = 0.25 / (GAMMA_HZ_PER_T * 1e-3);
    seq.rf.push(hard_pulse(90.0, 1e-3, RfUse::Excitation));
    seq.rf[0].rf = vlab::pulse::Rf { dt: 1e-5, b1: vec![(b1, 0.0); 100] };
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks =
        vec![block(1e-3, Some(0), None), block(1e-3, None, Some(0)), block(20.0, None, None)];
    let mut set = one_pool(ReconMethod::None);
    set.nonlinear = Some(NonlinearFields {
        dynamic_b0: vec![DynamicB0Channel {
            name: String::new(),
            terms: vec![PolyTerm { px: 0, py: 0, pz: 0, coeff: 1000.0 }],
            waveform: vec![(0.0, 1.0), (1e-3, 1.0), (1e-3, 0.0), (20.002, 0.0)],
        }],
        ..Default::default()
    });
    let ph = one_voxel(Tissue::water(1.0, 1.0, 0.5, 0.5));
    let first = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    set.dummies = 1;
    let second = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    // Twenty T1 between the pulses: the cycles are equal.
    let apart = (first[0] - second[0]).hypot(first[1] - second[1]);
    assert!(apart < 1e-6, "{first:?} against {second:?}");
}

#[test]
fn long_rf_samples_follow_a_drifting_field() {
    use vlab::hardware::motion::DynamicB0Drift;
    let run = |dt: f64, bound: f64| {
        let steps = (0.04 / dt).round() as usize;
        let mut seq = empty_seq();
        seq.rf.push(hard_pulse(90.0, 0.04, RfUse::Excitation));
        seq.rf[0].rf = vlab::pulse::Rf { dt, b1: vec![(0.05e-6, 0.0); steps] };
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks = vec![block(0.04, Some(0), None), block(1e-3, None, Some(0))];
        let mut tissue = Tissue::water(1.0, 1.0, 1.0, 1.0);
        tissue.pools.bound_fraction = bound;
        let set = ImageSettings {
            recon: ReconMethod::None,
            b0_drift: Some(DynamicB0Drift {
                base_hz: 100.0,
                grad_hz_per_m: [0.0; 3],
                freq_hz: 0.0,
                phase_rad: 0.0,
                times_s: vec![0.0, 0.04, 0.05],
                amplitudes: vec![0.0, 1.0, 1.0],
                ..Default::default()
            }),
            ..Default::default()
        };
        let y = simulate_image(&seq, &one_voxel(tissue), &set).unwrap().kspace.unwrap()[0][0];
        y[0].hypot(y[1])
    };
    let (coarse, fine, two_pool) = (run(1e-3, 0.0), run(1e-4, 0.0), run(1e-3, 1e-9));
    assert!((coarse - fine).abs() < 1e-3, "{coarse} against {fine}");
    assert!((coarse - two_pool).abs() < 1e-3, "{coarse} against {two_pool}");
}

#[test]
fn reused_pulse_maps_equal_the_step_by_step_field() {
    use vlab::hardware::motion::DynamicB0Drift;
    let (n, fov) = (8usize, 0.2);
    let mut seq = cartesian_2d_gre([n, n], [fov, fov], 30.0, 0.8e-3, 1e-3, 0.02, None);
    let b1 = (0..100).map(|j| (1e-6 * (PI * j as f64 / 100.0).sin(), 2e-7)).collect();
    seq.rf[0].rf = vlab::pulse::Rf { dt: 1e-5, b1 };
    for b in seq.blocks.iter_mut().filter(|b| b.rf.is_some()) {
        b.duration = 1e-3;
    }
    for one in [true, false] {
        let mut ph = brain_slice([n, n, 1], [fov, fov, 5e-3], None, false, false).unwrap();
        let mut set = ImageSettings { one_pool: one, dummies: 1, ..one_pool(ReconMethod::None) };
        set.b0_drift =
            Some(DynamicB0Drift { base_hz: 5.0, phase_rad: 0.5 * PI, ..Default::default() });
        let stepped = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap();
        set.b0_drift = None;
        ph.b0_hz = vec![5.0; n * n];
        let reused = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap();
        for (a, b) in stepped.iter().flatten().zip(reused.iter().flatten()) {
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-11, "{a:?} against {b:?}");
        }
    }
}

/// Varying gradients during RF are now integrated step-by-step in both Generalized Bloch and
/// laboratory-frame Bloch (instead of collapsing to the first sample); laboratory-frame still
/// refuses a two-pool bound compartment.
#[test]
fn models_with_one_field_per_pulse_refuse_a_gradient_that_changes() {
    use vlab::mt::Lineshape;
    let (n, fov) = (8usize, 0.2);
    let mut seq = cartesian_2d_gre([n, n], [fov, fov], 30.0, 0.8e-3, 1e-3, 0.02, None);
    seq.rf[0].rf = vlab::pulse::Rf { dt: 1e-5, b1: vec![(1e-6, 0.0); 100] };
    let ph = brain_slice([n, n, 1], [fov, fov, 5e-3], None, false, false).unwrap();
    let general = ImageSettings {
        one_pool: false,
        lineshape: Lineshape::GeneralizedBloch,
        ..one_pool(ReconMethod::None)
    };
    let lab = ImageSettings { lab_frame: true, field_t: 0.01, ..one_pool(ReconMethod::None) };
    let shapes = [vec![(0.0, 2e-3), (1e-3, 2e-3)], vec![(0.0, 0.0), (5e-4, 2e-3), (1e-3, 0.0)]];
    for shape in shapes {
        seq.gradients.push(shape);
        let last = seq.gradients.len() - 1;
        for b in seq.blocks.iter_mut().filter(|b| b.rf.is_some()) {
            b.duration = 1e-3;
            b.gradients = [Some(last), None, None];
        }
        for set in [&general, &lab] {
            assert!(simulate_image(&seq, &ph, set).is_ok());
        }
    }
    let both = ImageSettings { one_pool: false, ..lab };
    assert!(simulate_image(&seq, &ph, &both).is_err(), "no bound pool in the laboratory frame");
}

/// Eight coils with a different course along z, and k-space with every `ry`-th and `rz`-th line.
pub(super) fn undersampled_3d(ry: usize, rz: usize) -> (ImagePhantom, Vec<[f64; 3]>) {
    let dims = [8usize, 16, 8];
    let fov = [0.2, 0.2, 0.1];
    let mut ph = sphere_phantom(dims, fov, 0.04, Tissue::water(1.0, 0.5, 0.5, 0.5)).unwrap();
    ph.coil_maps = birdcage_coil_maps(dims, fov, 8).unwrap();
    for (c, map) in ph.coil_maps.iter_mut().enumerate() {
        for (i, v) in map.iter_mut().enumerate() {
            let z = (i / 128) as f64 / 4.0 - 1.0;
            let f = if c % 2 == 0 { 1.0 + 0.9 * z } else { 1.0 - 0.9 * z };
            *v = [v[0] * f, v[1] * f];
        }
    }
    let mut k = Vec::new();
    for z in (0..8).step_by(rz) {
        for y in (0..16).step_by(ry) {
            k.extend(
                (0..8).map(|x| {
                    [(x as f64 - 4.0) / 0.2, (y as f64 - 8.0) / 0.2, (z as f64 - 4.0) / 0.1]
                }),
            );
        }
    }
    (ph, k)
}

#[test]
fn sense_unfolds_both_phase_encodings() {
    use vlab::image::sense_reconstruct;
    for (ry, rz, name) in [(2, 1, "sense-r2"), (1, 2, "sense-r1x2"), (2, 2, "sense-r2x2")] {
        let (ph, k) = undersampled_3d(ry, rz);
        let r = sense_reconstruct(&ph, &k, &direct_kspace(&ph, &k, &[]), 1e-8).unwrap();
        let (mean, rmse) = against_truth(&ph, &r.magnitude);
        assert!(rmse < 1e-3, "ky/{ry} kz/{rz} {}: {mean:.4} {rmse:.4}", r.method);
        assert_eq!(r.method, name);
        assert!(r.g_factor.unwrap().iter().all(|g| *g >= 1.0));
    }
}

#[test]
fn parallel_imaging_does_not_depend_on_the_unit_of_the_coil_maps() {
    use vlab::image::{cg_sense_reconstruct, sense_reconstruct};
    let (mut ph, k) = undersampled_3d(2, 1);
    let y = direct_kspace(&ph, &k, &[]);
    let sense = sense_reconstruct(&ph, &k, &y, 1e-4).unwrap().magnitude;
    let cg = cg_sense_reconstruct(&ph, &k, &y, 1e-4, 25).unwrap().magnitude;
    for unit in [1e-9, 1e-2, 1e6] {
        for v in ph.coil_maps.iter_mut().flatten().flatten() {
            *v *= unit;
        }
        let y = direct_kspace(&ph, &k, &[]);
        for (what, a, b) in [
            ("sense", sense_reconstruct(&ph, &k, &y, 1e-4).unwrap().magnitude, &sense),
            ("cg", cg_sense_reconstruct(&ph, &k, &y, 1e-4, 25).unwrap().magnitude, &cg),
        ] {
            let worst = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-6, "{what}, maps times {unit}: {worst:.2e}");
        }
        for v in ph.coil_maps.iter_mut().flatten().flatten() {
            *v /= unit;
        }
    }
}

#[test]
fn grappa_fills_the_outer_line_and_refuses_uneven_partitions() {
    use vlab::image::grappa_reconstruct;
    let n = 32usize;
    let fov = 0.2;
    let mut ph = shepp_logan([n, n, 1], [fov, fov, 5e-3]).unwrap();
    ph.coil_maps = birdcage_coil_maps(ph.dims, ph.fov_m, 8).unwrap();
    let k_at = |x: usize, y: usize, z: f64| [(x as f64 - 16.0) / fov, (y as f64 - 16.0) / fov, z];
    let full: Vec<[f64; 3]> = (0..n * n).map(|j| k_at(j % n, j / n, 0.0)).collect();
    let truth = direct_kspace(&ph, &full, &[]);
    let keep: Vec<usize> =
        (0..n * n).filter(|j| (j / n).is_multiple_of(2) || (8..24).contains(&(j / n))).collect();
    let k: Vec<_> = keep.iter().map(|&j| full[j]).collect();
    let y: Vec<_> = keep.iter().map(|&j| truth[j].clone()).collect();
    let r = grappa_reconstruct(&ph, &k, &y, 1e-6).unwrap();
    // Back to k-space of the combined image: line 31, the last one, was not measured.
    let mut combined = ph.clone();
    combined.coil_maps.clear();
    let line: Vec<[f64; 3]> = (0..n).map(|x| k_at(x, 31, 0.0)).collect();
    let want = direct_kspace(&combined, &line, &[]);
    let (mut off, mut size) = (0.0, 0.0);
    for (q, w) in line.iter().zip(&want) {
        let mut s = [0.0; 2];
        for (i, v) in r.complex_image.iter().enumerate() {
            let p = ph.voxel_center_m(i % n, i / n, 0);
            let (si, c) = (-2.0 * PI * (q[0] * p[0] + q[1] * p[1])).sin_cos();
            s[0] += v[0] * c - v[1] * si;
            s[1] += v[0] * si + v[1] * c;
        }
        off += (s[0] - w[0][0]).powi(2) + (s[1] - w[0][1]).powi(2);
        size += w[0][0].powi(2) + w[0][1].powi(2);
    }
    let error = (off / size).sqrt();
    println!("GRAPPA, last line: relative error {error:.3}");
    assert!(error < 0.2, "last line is off by {error:.3} of its size");

    // Partition 0 complete, the others with half the lines: the weights cannot come from one mask.
    let (ph, all) = undersampled_3d(1, 1);
    let y = direct_kspace(&ph, &all, &[]);
    let keep: Vec<usize> = (0..all.len()).filter(|j| j / 128 == 0 || (j / 8) % 2 == 0).collect();
    let k: Vec<_> = keep.iter().map(|&j| all[j]).collect();
    let y: Vec<_> = keep.iter().map(|&j| y[j].clone()).collect();
    assert!(grappa_reconstruct(&ph, &k, &y, 1e-6).is_err());
}

#[test]
fn image_refuses_pulses_without_a_use_and_impossible_phantoms() {
    let (n, fov) = (8usize, 0.2);
    let mut seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.8e-3, 1e-3, 1.0, None);
    let ph = disk(n, fov);
    for use_ in [RfUse::Undefined, RfUse::Other] {
        seq.rf[0].use_ = use_;
        assert!(simulate_image(&seq, &ph, &one_pool(ReconMethod::Auto)).is_err(), "{use_:?}");
    }
    seq.rf[0].use_ = RfUse::Excitation;
    let water = Tissue::water(1.0, 1.0, 0.1, 0.1);
    let wrong: [fn(&mut Tissue); 9] = [
        |t| t.t2 = -0.001,
        |t| t.t2 = 0.0,
        |t| t.t1 = -1.0,
        |t| t.t1 = f64::NAN,
        |t| t.t2star = 0.0,
        |t| t.pools.bound_fraction = 1.0,
        |t| t.pools.k_bound_to_water = -1.0,
        |t| t.pools.t2_water = 0.0,
        |t| t.pools.r1_water = f64::INFINITY,
    ];
    for (i, change) in wrong.iter().enumerate() {
        let mut ph = disk(n, fov);
        change(&mut ph.tissues[0]);
        assert!(simulate_image(&seq, &ph, &one_pool(ReconMethod::Auto)).is_err(), "tissue {i}");
        let mut ph = disk(n, fov);
        let mut tissue = water;
        change(&mut tissue);
        ph.spectral_components.push(vlab::image::SpectralComponent {
            name: "fat".into(),
            m0: vec![1.0; n * n],
            tissue,
            freq_offset_hz: 0.0,
            diffusion_um2_ms: 0.0,
        });
        assert!(simulate_image(&seq, &ph, &one_pool(ReconMethod::Auto)).is_err(), "species {i}");
    }
    let mut set = one_pool(ReconMethod::Auto);
    set.sub_voxels = [usize::MAX, 2, 2];
    assert!(simulate_image(&seq, &ph, &set).is_err());
    let f = [fov, fov, 5e-3];
    for dims in [[1 << 32, 1 << 32, 1], [20_000_000, 20_000_000, 1], [1 << 14, 1 << 14, 1]] {
        assert!(shepp_logan(dims, f).is_err());
        assert!(brain_slice(dims, f, None, false, false).is_err());
        assert!(sphere_phantom(dims, f, 0.05, water).is_err());
        assert!(birdcage_coil_maps(dims, f, 1).is_err());
    }
    assert!(birdcage_coil_maps([4096, 4096, 1], f, 64).is_err());
}

#[test]
fn image_says_when_t2star_or_metal_cannot_be_used() {
    use vlab::hardware::motion::{MotionModel, ShearWaveSpec};
    let (n, fov) = (8usize, 0.2);
    let seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.8e-3, 1e-3, 1.0, None);
    let mut ph = disk(n, fov);
    let mut set = one_pool(ReconMethod::Auto);
    let warned = |ph: &ImagePhantom, set: &ImageSettings| {
        let r = serde_json::to_value(simulate_image(&seq, ph, set).unwrap()).unwrap();
        r.get("warnings").is_some_and(|w| w.to_string().contains("T2*"))
    };
    assert!(!warned(&ph, &set));
    ph.tissues[0].t2star = 5e-3;
    assert!(warned(&ph, &set));
    // With one frequency each, four points gave 0.81 instead of 0.69 of the signal at 1.9 ms.
    set.sub_voxels = [4, 1, 1];
    assert!(!warned(&ph, &set));
    set.sub_voxels = [8, 8, 8];
    assert!(!warned(&ph, &set));
    set.use_metal = true;
    let wave = ShearWaveSpec {
        amplitude_m: [0.0, 1e-5, 0.0],
        freq_hz: 50.0,
        phase_rad: 0.0,
        propagation_dir: [1.0, 0.0, 0.0],
        origin_m: [0.0; 3],
        density_kg_m3: 1000.0,
        storage_modulus_pa: 3000.0,
        loss_modulus_pa: 0.0,
    };
    set.motion = Some(MotionModel::viscoelastic_shear_wave(wave).unwrap());
    assert!(simulate_image(&seq, &ph, &set).is_err(), "a wave runs in double precision only");
}

/// Every substrate that the GPU accepts gives the answer of the CPU; everything else is refused.
#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_monte_carlo_equals_the_cpu_or_refuses() {
    use vlab::microstructure::{CylinderSpec, GradientSchedule, McSettings, Substrate, simulate};
    let schedule =
        GradientSchedule::Pgse { g_t_m: [0.2, 0.0, 0.1], delta_s: 5e-3, big_delta_s: 15e-3 };
    let settings = |use_metal| McSettings {
        walkers: 60_000,
        dt_s: 25e-6,
        seed: 5,
        t2_intra_s: Some(0.05),
        use_metal,
        ..Default::default()
    };
    let cylinder = |permeability_m_s, outer_radius_m, box_size_m| Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0, 0.0], radius_m: 4e-6, outer_radius_m }],
        axis: [0.0, 1.0, 0.0],
        box_size_m,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s,
    };
    let plates = |permeability_m_s| Substrate::ParallelPlates {
        spacing_m: 6e-6,
        normal: [1.0, 0.0, 0.0],
        diffusivity_m2_s: 2e-9,
        permeability_m_s,
    };
    let sphere = Substrate::Sphere {
        radius_m: 5e-6,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let free = Substrate::Free { diffusivity_m2_s: 1e-9 };
    for substrate in [&free, &plates(0.0), &sphere, &cylinder(0.0, 0.0, None)] {
        let cpu = simulate(substrate, &schedule, settings(false)).unwrap();
        let gpu = simulate(substrate, &schedule, settings(true)).unwrap();
        let noise = 4.0 * cpu.stderr.hypot(gpu.stderr);
        assert!(
            (cpu.magnitude - gpu.magnitude).abs() < noise,
            "{substrate:?}: {} {} {noise}",
            cpu.magnitude,
            gpu.magnitude
        );
        assert!((cpu.adc_m2_s / gpu.adc_m2_s - 1.0).abs() < 0.03, "{substrate:?}");
    }
    let refused = |substrate: &Substrate, settings: McSettings| {
        let error = simulate(substrate, &schedule, settings).unwrap_err().to_string();
        assert!(error.contains("leave out use_metal"), "{error}");
    };
    refused(&plates(1e-5), settings(true));
    // Periodic cylinders run on the GPU; metal_walkers.rs compares them with the CPU.
    refused(&cylinder(0.0, 5e-6, None), McSettings { myelin_chi_iso_ppm: -0.1, ..settings(true) });
    refused(&cylinder(0.0, 5e-6, None), McSettings { myelin_water_density: 0.4, ..settings(true) });
    refused(&free, McSettings { echo_times_s: vec![0.01], ..settings(true) });
}

#[test]
fn end_to_end_2d_mre_acquisition_and_helmholtz_inversion_recovers_viscoelastic_moduli() {
    use vlab::{
        Nucleus,
        hardware::motion::{MotionModel, ShearWaveSpec},
        mre::{
            EncodingWindow, HelmholtzInversionSpec, PhaseSign, extract_wave_field,
            helmholtz_inversion, meg_encoding_efficiency,
        },
    };

    // 2D Cartesian GRE-MRE sequence synchronized to f_mre = 50 Hz (T_mech = 20 ms, TR = 40 ms):
    // every PE line experiences the exact same mechanical trigger phase offset `theta_m`.
    let (nx, ny) = (24usize, 24usize);
    let fov = [0.060, 0.060]; // dx = dy = 2.5 mm
    let dx = fov[0] / nx as f64;
    let dy = fov[1] / ny as f64;
    let freq_hz = 50.0;
    let period = 1.0 / freq_hz; // 20 ms
    let g_meg = 0.015; // 15 mT/m bipolar square MEG along z -> |xi| ~ 51,093 rad/m

    let mut seq = empty_seq();
    seq.definitions.insert("GradientRasterTime".into(), "1e-5".into());
    seq.definitions.insert("RadiofrequencyRasterTime".into(), "1e-5".into());

    let exc_dur = 10e-6;
    let exc_idx = seq.rf.len();
    seq.rf.push(hard_pulse(90.0, exc_dur, RfUse::Excitation));

    let meg_pos = seq.gradients.len();
    seq.gradients.push(flat_grad(g_meg, 0.5 * period));
    let meg_neg = seq.gradients.len();
    seq.gradients.push(flat_grad(-g_meg, 0.5 * period));

    let pre_dur = 0.5e-3;
    let read_dur = 1.0e-3;
    let dwell = read_dur / nx as f64;
    let gx_read = 1.0 / (GAMMA_HZ_PER_T * fov[0] * dwell);
    let gx_read_idx = seq.gradients.len();
    seq.gradients.push(flat_grad(gx_read, read_dur));

    let target_kx0 = -((nx / 2) as f64) / fov[0] - 0.5 / fov[0];
    let gx_pre = target_kx0 / (GAMMA_HZ_PER_T * pre_dur);
    let gx_pre_idx = seq.gradients.len();
    seq.gradients.push(flat_grad(gx_pre, pre_dur));

    let adc_idx = seq.adc.len();
    seq.adc.push(Adc { samples: nx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });

    // Exact remainder delay so each TR = 8 * T_mech = 160 ms (synchronized mechanical phase,
    // > 8 * T2 transverse decay so consecutive PE lines are completely uncoupled).
    let tr_s = 8.0 * period;
    let wait_dur = tr_s - (exc_dur + period + pre_dur + read_dur);
    assert!(wait_dur > 0.10);

    for iy in 0..ny {
        let ky = (iy as f64 - (ny / 2) as f64) / fov[1];
        let gy_pre = ky / (GAMMA_HZ_PER_T * pre_dur);
        let gy_pre_idx = seq.gradients.len();
        seq.gradients.push(flat_grad(gy_pre, pre_dur));

        seq.blocks.push(Block {
            duration: exc_dur,
            rf: Some(exc_idx),
            gradients: [None; 3],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: 0.5 * period,
            rf: None,
            gradients: [None, None, Some(meg_pos)],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: 0.5 * period,
            rf: None,
            gradients: [None, None, Some(meg_neg)],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: pre_dur,
            rf: None,
            gradients: [Some(gx_pre_idx), Some(gy_pre_idx), None],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: read_dur,
            rf: None,
            gradients: [Some(gx_read_idx), None, None],
            adc: Some(adc_idx),
        });
        seq.blocks.push(Block { duration: wait_dur, rf: None, gradients: [None; 3], adc: None });
    }

    // Exact MEG sensitivity of the first TR; the file has several, so the window is given.
    let window =
        EncodingWindow::of(&seq, Some(0.5 * exc_dur), Some(exc_dur + period + pre_dur), &[]);
    let xi = meg_encoding_efficiency(&seq, 2, freq_hz, &window.unwrap(), Nucleus::H1).unwrap();

    // Uniform viscoelastic slab phantom with strong static B0 gradient (+15 Hz across FOV)
    // to prove static B0 phase cancels cleanly across the 4 MRE phase offsets!
    let tissue = Tissue::water(1.0, 0.05, 0.02, 0.02);
    let mut b0_hz = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            b0_hz[iy * nx + ix] = -7.5 + 15.0 * (ix as f64 / (nx - 1) as f64);
        }
    }
    let phantom = ImagePhantom {
        dims: [nx, ny, 1],
        fov_m: [fov[0], fov[1], 5e-3],
        tissues: vec![tissue],
        m0: vec![1.0; nx * ny],
        tissue_idx: vec![0; nx * ny],
        b0_hz,
        b1_rel: vec![1.0; nx * ny],
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };

    let true_gp = 3000.0;
    let true_gpp = 800.0;
    let rho = 1000.0;
    let offsets = [0.0, 0.5 * PI, PI, 1.5 * PI];
    let mut recon_images: Vec<Vec<[f64; 2]>> = Vec::with_capacity(offsets.len());

    for &theta in &offsets {
        let motion = MotionModel::viscoelastic_shear_wave(ShearWaveSpec {
            amplitude_m: [0.0, 0.0, 20e-6],
            freq_hz,
            phase_rad: theta,
            propagation_dir: [1.0, 0.35, 0.0],
            origin_m: [0.0; 3],
            density_kg_m3: rho,
            storage_modulus_pa: true_gp,
            loss_modulus_pa: true_gpp,
        })
        .unwrap();
        let out = simulate_image(
            &seq,
            &phantom,
            &ImageSettings {
                recon: ReconMethod::CartesianFft,
                one_pool: true,
                include_complex_image: true,
                motion: Some(motion),
                ..ImageSettings::default()
            },
        )
        .unwrap();
        recon_images.push(out.complex_image.unwrap());
    }

    let refs: Vec<&[[f64; 2]]> = recon_images.iter().map(Vec::as_slice).collect();
    let extracted = extract_wave_field(&refs, &offsets, xi, PhaseSign::Image).unwrap();
    assert!(extracted.valid.iter().all(|v| *v));
    let wave = extracted.wave_re_im;

    // The displacement itself, with its sign: G* is the same for U and -U. The motion model moves by
    // A exp(-alpha s) cos(w t - k s + theta), so U = A exp(-(alpha + i k) s) with s along (1, 0.35, 0).
    let (k, alpha) = vlab::mre::viscoelastic_wavenumber(freq_hz, rho, true_gp, true_gpp).unwrap();
    for iy in 6..(ny - 6) {
        for ix in 6..(nx - 6) {
            let (x, y) = ((ix as f64 - (nx / 2) as f64) * dx, (iy as f64 - (ny / 2) as f64) * dy);
            let s = (x + 0.35 * y) / 1.0_f64.hypot(0.35);
            let size = 20e-6 * (-alpha * s).exp();
            let (want, got) = ([size * (k * s).cos(), -size * (k * s).sin()], wave[iy * nx + ix]);
            let off = (got[0] - want[0]).hypot(got[1] - want[1]) / size;
            assert!(off < 0.01, "U at ({ix}, {iy}): {got:?} against {want:?}");
        }
    }
    let elasto = helmholtz_inversion(
        &HelmholtzInversionSpec {
            dims: [nx, ny, 1],
            voxel_m: [dx, dy, 5e-3],
            freq_hz,
            density_kg_m3: rho,
            smooth_sigma_vox: 0.0,
            laplacian_floor_rel: 0.05,
            noise_m: None,
        },
        &wave,
        None,
    )
    .unwrap();

    // Check interior 12x12 region away from FOV wrap edges: recovered G' and G'' must match
    // ground truth (3.0 kPa and 0.8 kPa) within 3% (central-difference discretization is ~1.7%).
    let (mut gp_sum, mut gpp_sum, mut count) = (0.0, 0.0, 0usize);
    for iy in 6..(ny - 6) {
        for ix in 6..(nx - 6) {
            let idx = iy * nx + ix;
            assert!(elasto.valid[idx], "interior voxel ({ix}, {iy}) unexpectedly masked");
            gp_sum += elasto.storage_modulus_pa[idx];
            gpp_sum += elasto.loss_modulus_pa[idx];
            count += 1;
        }
    }
    let gp_mean = gp_sum / count as f64;
    let gpp_mean = gpp_sum / count as f64;
    assert!(
        (gp_mean - true_gp).abs() / true_gp < 0.03,
        "2D MRE storage modulus G' = {gp_mean:.1} Pa vs true {true_gp:.1} Pa"
    );
    assert!(
        (gpp_mean - true_gpp).abs() / true_gpp < 0.03,
        "2D MRE loss modulus G'' = {gpp_mean:.1} Pa vs true {true_gpp:.1} Pa"
    );
}

#[test]
fn sense_half_sample_shift_and_recon_validation_guards() {
    use vlab::image::{reconstruct, sense_reconstruct};

    let dims = [16, 16, 1];
    let fov = [0.20, 0.20, 0.005];
    let mut ph = brain_slice(dims, fov, None, true, true).unwrap();
    ph.coil_maps = birdcage_coil_maps(dims, fov, 4).unwrap();
    let seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 30.0, 0.64e-3, 0.1e-3, 0.5, None);
    let full = simulate_image(
        &seq,
        &ph,
        &ImageSettings { one_pool: true, recon: ReconMethod::CartesianFft, ..Default::default() },
    )
    .unwrap();
    let full_k = full.kspace.as_ref().unwrap();
    let ref_mag = full.magnitude.as_ref().unwrap();

    // Undersample R=2 along ky AND apply a sub-sample half-grid shift in ky with exact phase ramp.
    let dky_half = 0.5 / fov[1];
    let mut r2_k_pos = Vec::new();
    let mut r2_ks = Vec::new();
    for line in (0..16).step_by(2) {
        for col in 0..16 {
            let idx = line * 16 + col;
            let [kx, ky, kz] = full.k_per_m[idx];
            r2_k_pos.push([kx, ky + dky_half, kz]);
            // Shifting ky -> ky + dky_half multiplies each voxel by exp(-i 2pi dky_half y).
            // Re-synthesise exact shifted k-space directly from the reference image + coil maps.
            let mut row = vec![[0.0; 2]; 4];
            for iy in 0..16 {
                for ix in 0..16 {
                    let [x, y, _] = ph.voxel_center_m(ix, iy, 0);
                    let v = iy * 16 + ix;
                    let m = ph.m0[v];
                    if m == 0.0 {
                        continue;
                    }
                    let phs = -2.0 * PI * (kx * x + (ky + dky_half) * y);
                    let (s, c) = phs.sin_cos();
                    for (ci, cmap) in ph.coil_maps.iter().enumerate() {
                        let sc = cmap[v];
                        let mr = m * (sc[0] * c - sc[1] * s);
                        let mi = m * (sc[0] * s + sc[1] * c);
                        row[ci][0] += mr;
                        row[ci][1] += mi;
                    }
                }
            }
            r2_ks.push(row);
        }
    }
    let sense = sense_reconstruct(&ph, &r2_k_pos, &r2_ks, 1e-6).expect("shifted SENSE");
    let peak_sense = sense.magnitude.iter().copied().fold(0.0_f64, f64::max);
    let peak_m0 = ph.m0.iter().copied().fold(0.0_f64, f64::max);
    let mut err2 = 0.0;
    for (s, &m) in sense.magnitude.iter().zip(&ph.m0) {
        let d = s / peak_sense - m / peak_m0;
        err2 += d * d;
    }
    let nrmse = (err2 / ph.m0.len() as f64).sqrt();
    assert!(nrmse < 0.05 && ref_mag.len() == 256, "half-sample shifted SENSE NRMSE = {nrmse:.4}");

    // Adversarial: non-finite kspace sample must return clean Err.
    let mut bad_ks = full_k.clone();
    bad_ks[0][0][0] = f64::NAN;
    assert!(reconstruct(&ph, &full.k_per_m, &bad_ks, ReconMethod::CartesianFft).is_err());
}

/// One voxel away from the centre comes back in its own place with its own value, on grids of odd
/// and even size, with every reconstruction. The data are a direct sum over the voxel.
#[test]
fn every_reconstruction_puts_a_voxel_back_in_its_place() {
    use vlab::image::reconstruct_with_times;
    for dims in [[16usize, 16, 1], [15, 13, 1], [16, 13, 1], [15, 14, 1], [8, 7, 6], [7, 8, 5]] {
        let [nx, ny, nz] = dims;
        let fov = dims.map(|n| 4e-3 * n as f64);
        let n = nx * ny * nz;
        let at = (nz / 3 * ny + 3) * nx + 2;
        let mut ph = ImagePhantom {
            dims,
            fov_m: fov,
            tissues: vec![Tissue::water(1.0, 1.0, 1.0, 1.0)],
            m0: (0..n).map(|i| f64::from(i == at)).collect(),
            tissue_idx: vec![0; n],
            b0_hz: vec![40.0; n],
            b1_rel: Vec::new(),
            coil_maps: Vec::new(),
            tx_maps: Vec::new(),
            diffusion_um2_ms: Vec::new(),
            spectral_components: Vec::new(),
            ..ImagePhantom::default()
        };
        let step = |i: usize, n: usize, fov: f64| (i as f64 - (n / 2) as f64) / fov;
        let k: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                [
                    step(i % nx, nx, fov[0]),
                    step(i / nx % ny, ny, fov[1]),
                    step(i / (nx * ny), nz, fov[2]),
                ]
            })
            .collect();
        let times: Vec<f64> = (0..n).map(|i| 1e-3 + 10e-3 * i as f64 / n as f64).collect();
        for method in [
            ReconMethod::Auto,
            ReconMethod::CartesianFft,
            ReconMethod::Adjoint,
            ReconMethod::Nufft,
            ReconMethod::Sense,
            ReconMethod::CgSense,
            ReconMethod::Grappa,
            ReconMethod::B0Corrected,
        ] {
            let coils =
                matches!(method, ReconMethod::Sense | ReconMethod::CgSense | ReconMethod::Grappa);
            ph.coil_maps =
                if coils { birdcage_coil_maps(dims, fov, 4).unwrap() } else { Vec::new() };
            // Without times the direct sum has no turn by B0 either.
            let t = if method == ReconMethod::B0Corrected { &times[..] } else { &[] };
            let r = reconstruct_with_times(&ph, &k, t, &direct_kspace(&ph, &k, t), method)
                .unwrap_or_else(|e| panic!("{dims:?} {method:?}: {e}"));
            for (i, m) in r.magnitude.iter().enumerate() {
                assert!(
                    (m - ph.m0[i]).abs() < 0.03,
                    "{dims:?} {method:?} voxel {i} (object in {at}): {m:.3}"
                );
            }
        }
    }
}

/// A file holds Hz/m, Hz and ppm of the nucleus it images: k, flip angle and offset are those of
/// the file for every nucleus.
#[test]
fn a_file_is_read_with_the_gyromagnetic_ratio_of_its_nucleus() {
    use vlab::{Nucleus, seq::parse_for_nucleus};
    let text = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06

[BLOCKS]
1 10 1 0 0 0 0 0
2 110 0 1 0 0 0 0
3 30 0 0 0 0 1 0

[RF]
1 2500 1 2 0 50 0 0 0 0 0 e

[TRAP]
1 50000 100 900 100 0

[ADC]
1 3 100000 0 -10 0 0 0 0

[SHAPES]
shape_id 1
num_samples 100
1
0
0
97

shape_id 2
num_samples 100
0
0
98
";
    let ph = one_voxel(Tissue::water(1.0, 10.0, 10.0, 10.0));
    for nucleus in [Nucleus::H1, Nucleus::F19, Nucleus::P31, Nucleus::Na23, Nucleus::C13] {
        let seq = parse_for_nucleus(text, 7.0, nucleus).unwrap();
        let set = ImageSettings { nucleus, ..one_pool(ReconMethod::None) };
        let r = simulate_image(&seq, &ph, &set).unwrap();
        assert!((r.k_per_m[0][0] - 50.0).abs() < 1e-6, "{nucleus:?}: k {}", r.k_per_m[0][0]);
        let y = r.kspace.unwrap();
        let (a, b) = (y[0][0], y[1][0]);
        assert!((a[0].hypot(a[1]) - 1.0).abs() < 1e-3, "{nucleus:?}: |S| {}", a[0].hypot(a[1]));
        let turn = (b[1] * a[0] - b[0] * a[1]).atan2(b[0] * a[0] + b[1] * a[1]) / (2.0 * PI);
        let want = -10e-6 * nucleus.gamma_hz_per_t().unwrap() * 7.0 * 1e-4;
        assert!((turn - want).abs() < 1e-6, "{nucleus:?}: {turn} instead of {want} turns");
    }
}
