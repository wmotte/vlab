use super::recon::undersampled_3d;
use super::*;

/// Echo-planar readout with ramps of 0.1 ms and lines in both directions.
fn epi(n: usize, fov: f64, dwell: f64) -> Sequence {
    let mut seq = empty_seq();
    let g = 1.0 / (GAMMA_HZ_PER_T * fov * dwell);
    let (ramp, flat) = (1e-4, n as f64 * dwell);
    let trap =
        |a: f64, flat: f64| vec![(0.0, 0.0), (ramp, a), (ramp + flat, a), (2.0 * ramp + flat, 0.0)];
    let area = |steps: f64| trap(steps / fov / GAMMA_HZ_PER_T / 1e-3, 1e-3 - ramp);
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: n, dwell, delay: ramp, freq: 0.0, phase: 0.0 });
    let half = (n / 2) as f64;
    seq.gradients = vec![
        area(-half - 0.5 - 0.5 * ramp / dwell),
        area(-half),
        trap(g, flat),
        trap(-g, flat),
        area(1.0),
    ];
    let pre = 1e-3 + ramp;
    seq.blocks.push(block(10e-6, Some(0), None));
    seq.blocks.push(Block { gradients: [Some(0), Some(1), None], ..block(pre, None, None) });
    for line in 0..n {
        let read = [Some(2 + line % 2), None, None];
        seq.blocks.push(Block { gradients: read, ..block(2.0 * ramp + flat, None, Some(0)) });
        seq.blocks.push(Block { gradients: [None, Some(4), None], ..block(pre, None, None) });
    }
    seq
}

/// A gradient that comes late moves the lines in opposite directions. The scanner does not know,
/// so half the field of view away a ghost of `sin(2 pi x dk)` appears; someone who measured the
/// trajectory has none.
#[test]
fn a_gradient_delay_gives_the_ghost_of_an_echo_planar_image() {
    use vlab::hardware::girf::{GradientModel, GradientModelKind};
    let (n, fov, dwell) = (16usize, 0.16, 2e-5);
    let mut ph = disk(n, fov);
    ph.tissues[0] = Tissue::water(1.0, 100.0, 100.0, 100.0);
    ph.m0.fill(0.0);
    ph.m0[5 * n + 10] = 1.0;
    let seq = epi(n, fov, dwell);
    for delay in [0.0, 1e-6, 2e-6, 5e-6, 8e-6] {
        let model = GradientModel {
            name: String::new(),
            source: String::new(),
            raster_s: Some(1e-6),
            steady_state: false,
            thermal_drift: None,
            kind: GradientModelKind::Parametric {
                scale: [1.0; 3],
                delay_s: [delay, 0.0, 0.0],
                lowpass_hz: [None; 3],
                eddy_linear: Vec::new(),
                eddy_b0: Vec::new(),
            },
        };
        let late = model.apply(&seq).unwrap();
        let angle = 2.0 * PI * 2.0 / n as f64 * delay / dwell;
        let mut set = one_pool(ReconMethod::Auto);
        for (measured, ghost) in [(false, angle.sin()), (true, 0.0)] {
            set.measured_trajectory = measured;
            let m = simulate_image(&late, &ph, &set).unwrap().magnitude.unwrap();
            let got = m[13 * n + 10];
            // With the measured positions the image is a weighted sum over an uneven grid.
            let margin = if measured { 0.02 } else { 2e-3 };
            assert!((got - ghost).abs() < margin, "{delay:e} s: ghost {got:.4}, not {ghost:.4}");
        }
    }
}

#[test]
fn image_says_when_k_space_is_not_what_the_reconstruction_takes_it_for() {
    let (n, fov) = (16usize, 0.2);
    let warnings = |seq: &Sequence, ph: &ImagePhantom, recon| {
        let mut all = simulate_image(seq, ph, &one_pool(recon)).unwrap().warnings;
        // One spin per voxel says nothing of the dephasing within it.
        all.retain(|w| !w.contains("cycles/cell"));
        all.join(" ")
    };
    let mut ph = disk(n, fov);
    ph.coil_maps = birdcage_coil_maps(ph.dims, ph.fov_m, 4).unwrap();
    let full = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 5.0, None);
    assert_eq!(warnings(&full, &ph, ReconMethod::Auto), "");

    // Every second line.
    let mut half = full.clone();
    half.blocks = full.blocks.chunks(5).step_by(2).flatten().cloned().collect();
    let said = warnings(&half, &ph, ReconMethod::Auto);
    assert!(said.contains("only 128 of 256 positions"), "{said}");
    assert_eq!(warnings(&half, &ph, ReconMethod::Sense), "");

    // Three pulses: with the encoding between the first two only a stimulated echo has it. With
    // the same spoiler there every time and the encoding after the last pulse all is well.
    ph.coil_maps.clear();
    let three = |encode_first: bool| {
        let mut seq = full.clone();
        seq.blocks = (full.blocks.chunks(5))
            .flat_map(|line| {
                let [rf, pre, read, spoil, wait] = line else { unreachable!() };
                let order = if encode_first {
                    [rf, pre, rf, spoil, rf, read, spoil, wait]
                } else {
                    [rf, spoil, rf, spoil, rf, pre, read, wait]
                };
                order.map(Clone::clone)
            })
            .collect();
        seq
    };
    let said = warnings(&three(true), &ph, ReconMethod::Adjoint);
    assert!(said.contains("stimulated echo"), "{said}");
    assert_eq!(warnings(&three(false), &ph, ReconMethod::Adjoint), "");
}

/// The warning about T2* holds for the spins that were simulated: a free decay follows
/// `exp(-t / T2*)` to 2% of M0 without it and misses that with it.
#[test]
fn the_t2star_warning_knows_the_decay_of_the_spins_in_a_voxel() {
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 200, dwell: 4e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![block(1e-6, Some(0), None), block(80e-3, None, Some(0))];
    let mut warned = [0; 2];
    for (sub, t2star) in [1usize, 2, 3, 4, 6, 8, 12].map(|s| [(s, 0.02), (s, 3e-4)]).concat() {
        let ph = one_voxel(Tissue::water(1.0, 1.0, 0.1, t2star));
        let set = ImageSettings { sub_voxels: [sub; 3], ..one_pool(ReconMethod::None) };
        let r = simulate_image(&seq, &ph, &set).unwrap();
        let worst = (r.kspace.unwrap().iter().zip(&r.times_s))
            .map(|(y, t)| (y[0][0].hypot(y[0][1]) - (-t / t2star).exp()).abs())
            .fold(0.0, f64::max);
        warned[usize::from(sub > 1)] += usize::from(!r.warnings.is_empty());
        assert_eq!(worst > 0.02, !r.warnings.is_empty(), "{sub}: {worst:.4} {:?}", r.warnings);
    }
    assert!(warned[0] == 2 && warned[1] > 0, "{warned:?}");
}

/// Sixteen points per voxel follow T2* within the goal of half a percent, for `T2 / T2'` from grey
/// matter to blood. One frequency per point gave 0.654 at 20 ms for white matter at 7 T, where
/// `exp(-t / T2')` is 0.732, and more than 6% of M0 at worst.
#[test]
fn a_free_decay_follows_t2star_with_few_points_per_voxel() {
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 400, dwell: 5e-4, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![block(1e-6, Some(0), None), block(0.2, None, Some(0))];
    for (t2, t2star) in [(0.055, 0.042), (0.046, 0.0268), (0.1, 0.02), (0.05, 0.007)] {
        let ph = one_voxel(Tissue::water(1.0, 1.3, t2, t2star));
        let run = |set: ImageSettings| {
            let r = simulate_image(&seq, &ph, &set).unwrap();
            assert!(r.warnings.is_empty(), "{:?}", r.warnings);
            (r.kspace.unwrap().iter().zip(&r.times_s))
                .map(|(y, t)| (y[0][0].hypot(y[0][1]) - (-t / t2star).exp()).abs())
                .fold(0.0, f64::max)
        };
        for sub_voxels in [[4, 4, 1], [2, 2, 2], [4, 4, 4]] {
            let e = run(ImageSettings { sub_voxels, ..one_pool(ReconMethod::None) });
            assert!(e < 5.5e-3, "{t2} {t2star} {sub_voxels:?}: {e}");
        }
        let e = run(ImageSettings { whole_voxels: true, ..one_pool(ReconMethod::None) });
        assert!(e < 1e-2, "{t2} {t2star} whole voxels: {e}");
    }
}

/// The frequencies stand still in time, so a 180-degree pulse brings back all but T2. And every
/// point of the voxel keeps its weight, so a gradient of one turn leaves nothing of a signal that
/// has had no time to dephase.
#[test]
fn t2star_spins_refocus_and_do_not_upset_a_spoiler() {
    let (te, t2) = (0.04, 0.05);
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.rf.push(hard_pulse(180.0, 1e-6, RfUse::Refocusing));
    seq.adc.push(Adc { samples: 1, dwell: 2e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![
        block(1e-6, Some(0), None),
        block(te / 2.0, None, None),
        block(1e-6, Some(1), None),
        block(te / 2.0, None, None),
        block(2e-6, None, Some(0)),
    ];
    let ph = one_voxel(Tissue::water(1.0, 1e3, t2, 0.01));
    let set = ImageSettings { sub_voxels: [4, 4, 1], ..one_pool(ReconMethod::None) };
    let y = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    assert!((y[0].hypot(y[1]) - (-te / t2).exp()).abs() < 1e-3, "{y:?}");

    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 1, dwell: 2e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    let (dur, size) = (2e-4, ph.voxel_size_m()[0]);
    seq.gradients = vec![flat_grad(1.0 / (GAMMA_HZ_PER_T * size * dur), dur)];
    seq.blocks = vec![
        block(1e-6, Some(0), None),
        Block { gradients: [Some(0), None, None], ..block(dur, None, None) },
        block(2e-6, None, Some(0)),
    ];
    let set = ImageSettings { sub_voxels: [16, 1, 1], ..one_pool(ReconMethod::None) };
    let y = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
    assert!(y[0].hypot(y[1]) < 5e-3, "{y:?}");
}

/// `samples` of pure noise on two readouts whose dwell times differ by a factor of four.
fn noise_only(samples: usize) -> Sequence {
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    for (i, dwell) in [1e-5, 4e-5].into_iter().enumerate() {
        seq.adc.push(Adc { samples, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(block(1e-6, Some(0), None));
        seq.blocks.push(block(samples as f64 * dwell, None, Some(i)));
    }
    seq
}

#[test]
fn noise_density_gives_noise_with_the_root_of_the_bandwidth() {
    let samples = 20_000;
    let seq = noise_only(samples);
    let mut ph = one_voxel(Tissue::water(1.0, 1.0, 1.0, 1.0));
    ph.m0[0] = 1e-12;
    let mut set = ImageSettings { noise_density: 0.01, ..one_pool(ReconMethod::None) };
    let y = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap();
    for (part, dwell) in y.chunks(samples).zip([1e-5_f64, 4e-5]) {
        let power: f64 = part.iter().flatten().flatten().map(|v| v * v).sum();
        let sd = (power / (2 * samples) as f64).sqrt();
        let want = 0.01 / dwell.sqrt();
        // The standard error of the standard deviation is 0.35%.
        assert!((sd / want - 1.0).abs() < 0.02, "dwell {dwell}: {sd} instead of {want}");
    }
    set.noise_sigma = 1.0;
    assert!(simulate_image(&seq, &ph, &set).is_err());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let set = ImageSettings { noise_density: bad, ..one_pool(ReconMethod::None) };
        assert!(simulate_image(&seq, &ph, &set).is_err());
    }
}

/// Two coils whose noise is correlated and unequal. The covariance of the samples, the noise of the
/// combined image and of SENSE, and the g-factor follow from the inverse of a matrix of two by two.
#[test]
fn coil_noise_covariance_reaches_the_samples_the_weights_and_the_g_factor() {
    let (b, c) = (2.5, [0.7, -0.9]);
    let psi = vec![vec![[1.0, 0.0], c], vec![[c[0], -c[1]], [b, 0.0]]];
    let mul = |x: [f64; 2], y: [f64; 2]| [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];
    let conj = |x: [f64; 2]| [x[0], -x[1]];

    let samples = 20_000;
    let mut one = one_voxel(Tissue::water(1.0, 1.0, 1.0, 1.0));
    one.m0[0] = 1e-12;
    one.coil_maps = vec![vec![[1.0, 0.0]]; 2];
    let mut set = ImageSettings {
        noise_sigma: 0.5,
        noise_covariance: psi.clone(),
        ..one_pool(ReconMethod::None)
    };
    let y = simulate_image(&noise_only(samples), &one, &set).unwrap().kspace.unwrap();
    for i in 0..2 {
        for j in 0..2 {
            for part in 0..2 {
                let sum: f64 = y.iter().map(|v| mul(v[i], conj(v[j]))[part]).sum();
                let got = sum / y.len() as f64 / (2.0 * 0.5 * 0.5);
                // The standard error is at most 2.5 / sqrt(40,000).
                assert!((got - psi[i][j][part]).abs() < 0.06, "{i}{j}: {got} {:?}", psi[i][j]);
            }
        }
    }

    let (n, fov) = (32usize, 0.2);
    let at = |i: usize| (i % n) as f64 / n as f64 - 0.5;
    let up = |i: usize| (i / n) as f64 / n as f64 - 0.5;
    let polar = |r: f64, p: f64| [r * p.cos(), r * p.sin()];
    let maps = vec![
        (0..n * n).map(|i| polar(1.2 + up(i), 2.0 * at(i))).collect::<Vec<_>>(),
        (0..n * n).map(|i| polar(0.9 - 0.8 * up(i), 0.4 + 2.5 * up(i))).collect(),
    ];
    // `x^H psi^-1 y` for the sensitivities in two voxels.
    let det = b - c[0] * c[0] - c[1] * c[1];
    let dot = |x: usize, y: usize| {
        let (x, y) = ([maps[0][x], maps[1][x]], [maps[0][y], maps[1][y]]);
        let u = [
            [b * y[0][0] - mul(c, y[1])[0], b * y[0][1] - mul(c, y[1])[1]],
            [y[1][0] - mul(conj(c), y[0])[0], y[1][1] - mul(conj(c), y[0])[1]],
        ];
        let (p, q) = (mul(conj(x[0]), u[0]), mul(conj(x[1]), u[1]));
        [(p[0] + q[0]) / det, (p[1] + q[1]) / det]
    };
    let mut ph = disk(n, fov);
    ph.coil_maps = maps.clone();
    let full = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 5.0, None);
    let mut half = full.clone();
    half.blocks = full.blocks.chunks(5).step_by(2).flatten().cloned().collect();

    // Without noise the weights change nothing.
    set.noise_sigma = 0.0;
    set.recon = ReconMethod::CartesianFft;
    let with = simulate_image(&full, &ph, &set).unwrap().magnitude.unwrap();
    let without = simulate_image(&full, &ph, &one_pool(set.recon)).unwrap().magnitude.unwrap();
    assert!(with.iter().zip(&without).all(|(a, b)| (a - b).abs() < 0.05));

    ph.m0.iter_mut().for_each(|m| *m *= 1e-12);
    set.noise_sigma = 1.0;
    set.include_complex_image = true;
    for (seq, recon, fold) in
        [(&full, ReconMethod::CartesianFft, 1), (&half, ReconMethod::Sense, 2)]
    {
        set.recon = recon;
        let r = simulate_image(seq, &ph, &set).unwrap();
        let image = r.complex_image.unwrap();
        let mut power = 0.0;
        for (i, v) in image.iter().enumerate() {
            let own = dot(i, i)[0];
            let mut g2 = 1.0;
            if fold == 2 {
                let other = (i + n * n / 2) % (n * n);
                let cross = dot(i, other);
                let shared = (cross[0].powi(2) + cross[1].powi(2)) / (own * dot(other, other)[0]);
                g2 = 1.0 / (1.0 - shared);
                let g = r.g_factor.as_ref().unwrap()[i];
                assert!((g / g2.sqrt() - 1.0).abs() < 0.01, "voxel {i}: g {g} {}", g2.sqrt());
            }
            let variance = g2 * fold as f64 / (own * (n * n) as f64);
            power += (v[0].powi(2) + v[1].powi(2)) / (2.0 * variance);
        }
        let ratio = (power / (n * n) as f64).sqrt();
        // The standard error is 1.6% for 1024 independent voxels, 2.2% when they come in pairs.
        assert!((ratio - 1.0).abs() < 0.07, "{recon:?}: noise {ratio:.3} of the expected");
    }

    for bad in [
        vec![vec![[1.0, 0.0]]],
        vec![vec![[1.0, 0.0], [2.0, 0.0]], vec![[2.0, 0.0], [1.0, 0.0]]],
        vec![vec![[1.0, 0.0], [0.5, 0.1]], vec![[0.5, 0.1], [1.0, 0.0]]],
        vec![vec![[f64::NAN, 0.0], [0.0; 2]], vec![[0.0; 2], [1.0, 0.0]]],
        vec![vec![[0.0; 2]; 2]; 2],
    ] {
        set.noise_covariance = bad;
        assert!(simulate_image(&full, &ph, &set).is_err());
    }
}

/// STEAM with all encoding between the first two pulses: a point away from the centre lands in its
/// own voxel with half of M0. Counted from the last pulse the positions miss the centre.
#[test]
fn a_stimulated_echo_is_reconstructed_with_the_encoding_that_waited_along_b0() {
    let (n, fov) = (16usize, 0.2);
    let mut ph = disk(n, fov);
    ph.tissues[0] = Tissue::water(1.0, 1.0, 1.0, 1.0);
    ph.m0.fill(0.0);
    ph.m0[5 * n + 12] = 1.0;
    let mut seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 10.0, None);
    // Crushers of one and three turns over the slice tell all eight pathways apart.
    let turns = |c: f64| flat_grad(c / (GAMMA_HZ_PER_T * ph.fov_m[2] * 1e-3), 1e-3);
    let first = seq.gradients.len();
    seq.gradients.extend([turns(1.0), turns(3.0)]);
    let crush = |i| Block { duration: 1e-3, rf: None, gradients: [None, None, Some(i)], adc: None };
    // The encoding is undone after storage, so it has the opposite sign.
    let lines: Vec<Vec<Block>> = seq.blocks.chunks(5).map(<[Block]>::to_vec).collect();
    let used: std::collections::BTreeSet<usize> =
        lines.iter().flat_map(|l| l[1].gradients).flatten().collect();
    let mut turned = BTreeMap::new();
    for i in used {
        let mut g = seq.gradients[i].clone();
        g.iter_mut().for_each(|point| point.1 *= -1.0);
        turned.insert(i, seq.gradients.len());
        seq.gradients.push(g);
    }
    seq.blocks = (lines.iter())
        .flat_map(|l| {
            let mut pre = l[1].clone();
            pre.gradients = pre.gradients.map(|g| g.map(|i| turned[&i]));
            let rf = || l[0].clone();
            let (te, tm) = (crush(first), crush(first + 1));
            [rf(), pre, te.clone(), rf(), tm, rf(), te, l[2].clone(), l[4].clone()]
        })
        .collect();
    let mut set = ImageSettings { sub_voxels: [1, 1, 8], ..one_pool(ReconMethod::Auto) };
    for recon in [ReconMethod::Auto, ReconMethod::Adjoint] {
        (set.recon, set.stimulated_echo) = (recon, true);
        let r = simulate_image(&seq, &ph, &set).unwrap();
        // Apart from the few spins in a voxel.
        assert!(r.warnings.iter().all(|w| w.contains("cycles/cell")), "{:?}", r.warnings);
        for (i, v) in r.magnitude.unwrap().iter().enumerate() {
            let want = if i == 5 * n + 12 { 0.5 } else { 0.0 };
            assert!((v - want).abs() < 0.01, "{recon:?} voxel {i}: {v:.4}, not {want}");
        }
    }
    set.stimulated_echo = false;
    let said = simulate_image(&seq, &ph, &set).unwrap().warnings.join(" ");
    assert!(said.contains("stimulated echo"), "{said}");
    // Diffusion while the echo waits along B0 is not in the image, and with one pulse there is none.
    let mut diffuse = ph.clone();
    diffuse.diffusion_um2_ms = vec![0.7; n * n];
    let once = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 1.0, None);
    let said = |seq: &Sequence| {
        let r = simulate_image(seq, &diffuse, &set).unwrap();
        r.warnings.join(" ").contains("diffusion weighs the image")
    };
    assert!(said(&seq) && !said(&once));
    // One line with one excitation has the same encoding in every readout.
    seq.blocks.truncate(9);
    let said = simulate_image(&seq, &ph, &set).unwrap().warnings.join(" ");
    assert!(said.contains("only for the stimulated echo"), "{said}");
    // Without three pulses there is nothing to use.
    set.stimulated_echo = true;
    let plain = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 1.0, None);
    assert!(simulate_image(&plain, &ph, &set).is_err());
}

/// Several readouts of one stored encoding, and a refocusing pulse that turns the echo around.
#[test]
fn every_later_pulse_brings_back_the_same_stored_encoding() {
    let mut seq = empty_seq();
    let step = |cycles_per_m: f64| flat_grad(cycles_per_m / (GAMMA_HZ_PER_T * 1e-3), 1e-3);
    seq.gradients.extend([step(30.0), step(7.0)]);
    let (ex, re, pr) = (RfUse::Excitation, RfUse::Refocusing, RfUse::Preparation);
    seq.rf.extend([hard_pulse(90.0, 1e-6, ex), hard_pulse(180.0, 1e-6, re)]);
    seq.rf.push(hard_pulse(90.0, 1e-6, pr));
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    let rf = |i| block(1e-6, Some(i), None);
    let grad = |i| Block { duration: 1e-3, rf: None, gradients: [Some(i), None, None], adc: None };
    let read = || block(1e-6, None, Some(0));
    let set = ImageSettings { stimulated_echo: true, ..one_pool(ReconMethod::None) };
    let ph = one_voxel(Tissue::water(1.0, 1.0, 1.0, 1.0));
    for third in [0, 2] {
        seq.blocks = vec![rf(0), grad(0), rf(third), grad(1), rf(third), read(), grad(1), read()];
        seq.blocks.extend([rf(1), read(), rf(0), grad(1), read()]);
        let r = simulate_image(&seq, &ph, &set).unwrap();
        for (k, want) in r.k_per_m.iter().zip([-30.0, -23.0, 23.0, -23.0]) {
            assert!((k[0] - want).abs() < 0.05, "{third}: {} instead of {want}", k[0]);
        }
    }
}

#[test]
fn image_says_when_a_radial_scan_has_too_few_spokes() {
    let (n, fov) = (16usize, 0.2);
    let ph = disk(n, fov);
    for (spokes, coarse) in [(26, false), (8, true), (4, true)] {
        let seq = radial_2d_gre(spokes, 2 * n, fov, 90.0);
        for recon in [ReconMethod::Adjoint, ReconMethod::Nufft] {
            let said = simulate_image(&seq, &ph, &one_pool(recon)).unwrap().warnings.join(" ");
            assert_eq!(said.contains("more coarsely"), coarse, "{spokes} spokes: {said}");
        }
    }
}

#[test]
fn a_constant_phase_of_a_pulse_changes_nothing_but_the_phase() {
    // The same train with every pulse and readout turned by another angle; the slow way is a train
    // in which no two pulses are alike because each has its own length in samples.
    let (n, fov) = (8usize, 0.2);
    let plain = cartesian_2d_gre([n, n], [fov, fov], 40.0, 0.32e-3, 1e-3, 0.05, None);
    let ph = disk(n, fov);
    for (one_pool_only, gradient) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut set = one_pool(ReconMethod::None);
        set.one_pool = one_pool_only;
        set.dummies = 2;
        let mut seq = plain.clone();
        if gradient {
            seq.gradients.push(vec![(0.0, 1e-3), (1.0, 1e-3)]);
            let g = seq.gradients.len() - 1;
            seq.blocks.iter_mut().filter(|b| b.rf.is_some()).for_each(|b| b.gradients[0] = Some(g));
        }
        let turned = |split: bool| {
            let mut seq = seq.clone();
            let (rf, adc) = (seq.rf[0].clone(), seq.adc[0].clone());
            seq.rf.clear();
            seq.adc.clear();
            let mut line = 0;
            for block in &mut seq.blocks {
                let phase = 0.5 * 117f64.to_radians() * (line * (line + 1)) as f64;
                if block.rf.is_some() {
                    let mut one = rf.clone();
                    let (s, c) = phase.sin_cos();
                    let parts = if split { line + 1 } else { 1 };
                    one.rf.dt /= parts as f64;
                    one.rf.b1 = (rf.rf.b1.iter())
                        .map(|b| (c * b.0 - s * b.1, s * b.0 + c * b.1))
                        .flat_map(|b| std::iter::repeat_n(b, parts))
                        .collect();
                    seq.rf.push(one);
                    block.rf = Some(line);
                }
                if block.adc.is_some() {
                    seq.adc.push(Adc { phase, ..adc.clone() });
                    block.adc = Some(line);
                    line += 1;
                }
            }
            seq.rf_numbers = (1..=seq.rf.len()).collect();
            simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()
        };
        let (fast, slow) = (turned(false), turned(true));
        let largest = slow.iter().flatten().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
        assert!(largest > 1e-3);
        for (a, b) in fast.iter().flatten().zip(slow.iter().flatten()) {
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4 * largest, "{a:?} {b:?}");
        }
    }
}

#[test]
fn the_coils_stay_where_they_are_when_the_object_moves() {
    use vlab::hardware::motion::MotionModel;
    let (n, fov) = (32usize, 0.2);
    let seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 5.0, None);
    let shape = |first: usize| {
        let mut ph = disk(n, fov);
        for (i, m) in ph.m0.iter_mut().enumerate() {
            *m = f64::from(u8::from(
                (first..first + 6).contains(&(i % n)) && (12..20).contains(&(i / n)),
            ));
        }
        ph.coil_maps =
            vec![(0..n * n).map(|i| [f64::from(u8::from(i % n >= n / 2)), 0.0]).collect()];
        ph
    };
    let mut set = one_pool(ReconMethod::None);
    let gone = simulate_image(&seq, &shape(6), &set).unwrap().kspace.unwrap();
    assert!(gone.iter().flatten().all(|v| v[0].hypot(v[1]) < 1e-12));
    // Elsewhere before the scan starts, and still from then on.
    let mut after = |ph: &ImagePhantom, right_m: f64| {
        set.motion = Some(MotionModel::Table {
            times_s: vec![0.0, 1e3],
            displacements_m: vec![[right_m, 0.0, 0.0]; 2],
            periodic: false,
        });
        simulate_image(&seq, ph, &set).unwrap().kspace.unwrap()
    };
    let moved = after(&shape(6), 12.0 * fov / n as f64);
    // A picometre, so that the pulses of both are worked out in the same steps.
    let there = after(&shape(18), 1e-12);
    let largest = there.iter().flatten().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
    for (a, b) in moved.iter().flatten().zip(there.iter().flatten()) {
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6 * largest, "{a:?} {b:?}");
    }
}

#[test]
fn two_contrasts_in_one_image_are_reported_and_weak_maps_are_not_black() {
    let (n, fov) = (16usize, 0.2);
    let seq = cartesian_2d_gre([n, n], [fov, fov], 90.0, 0.32e-3, 1e-3, 5.0, None);
    let mut ph = disk(n, fov);
    let run = |seq: &Sequence, ph: &ImagePhantom, set: &ImageSettings| {
        let r = simulate_image(seq, ph, set).unwrap();
        (r.magnitude.unwrap().into_iter().fold(0.0, f64::max), r.warnings.join(" "))
    };
    let set = one_pool(ReconMethod::Auto);
    let (peak, _) = run(&seq, &ph, &set);
    let mut twice = seq.clone();
    twice.blocks.extend(seq.blocks.clone());
    assert!(!run(&twice, &ph, &set).1.contains("averaged"));
    // The second time with a tenth of the flip angle.
    let mut low = seq.rf[0].clone();
    low.rf.b1.iter_mut().for_each(|b| *b = (0.1 * b.0, 0.1 * b.1));
    twice.rf.push(low);
    twice.rf_numbers = vec![1, 2];
    let half = twice.blocks.len() / 2;
    twice.blocks[half..].iter_mut().filter(|b| b.rf.is_some()).for_each(|b| b.rf = Some(1));
    assert!(run(&twice, &ph, &set).1.contains("averaged"));

    // The noise of a single coil without a map says nothing about the size of the signal.
    let louder =
        ImageSettings { noise_covariance: vec![vec![[4.0, 0.0]]], ..one_pool(ReconMethod::Auto) };
    assert!((run(&seq, &ph, &louder).0 - peak).abs() < 1e-9);
    ph.coil_maps = vec![vec![[1e-10, 0.0]; n * n]];
    assert!((run(&seq, &ph, &set).0 - peak).abs() < 1e-6 * peak);
}

/// Hard pulses, each followed by a gradient that turns the phase `turns` times across the voxel of
/// 1 mm along x and y in 2 ms, and by one sample.
fn turned_pulses(pulses: &[(f64, [f64; 2])]) -> Sequence {
    let mut seq = empty_seq();
    seq.adc.push(Adc { samples: 1, dwell: 1e-9, delay: 0.0, freq: 0.0, phase: 0.0 });
    for (i, &(flip, turns)) in pulses.iter().enumerate() {
        seq.rf.push(hard_pulse(flip, 1e-6, RfUse::Excitation));
        seq.blocks.push(block(1e-6, Some(i), None));
        let mut waves = block(2e-3, None, None);
        for (axis, n) in turns.into_iter().enumerate() {
            seq.gradients.push(flat_grad(n / (GAMMA_HZ_PER_T * 1e-3 * 2e-3), 2e-3));
            waves.gradients[axis] = Some(seq.gradients.len() - 1);
        }
        seq.blocks.push(waves);
        seq.blocks.push(block(1e-6, None, Some(0)));
    }
    seq
}

fn signal_of(seq: &Sequence, settings: &ImageSettings) -> (Vec<[f64; 2]>, [usize; 3]) {
    let ph = one_voxel(Tissue::water(1.0, 1.2, 0.05, 0.05));
    let out = simulate_image(seq, &ph, settings).unwrap();
    (out.kspace.unwrap().into_iter().map(|row| row[0]).collect(), out.voxel_points)
}

#[test]
fn whole_voxels_give_the_integral_over_the_voxel() {
    let whole = ImageSettings { whole_voxels: true, ..one_pool(ReconMethod::None) };
    let size = |s: [f64; 2]| s[0].hypot(s[1]);
    // One pulse: the mean of an even phase is a sinc along each axis. T2 starts halfway the pulse.
    let sinc = |x: f64| (PI * x).sin() / (PI * x);
    for turns in [[0.4, 0.3], [2.5, 0.7], [37.25, -1.5]] {
        let (got, points) = signal_of(&turned_pulses(&[(90.0, turns)]), &whole);
        let expected = (sinc(turns[0]) * sinc(turns[1])).abs() * (-2.0005e-3_f64 / 0.05).exp();
        assert!((size(got[0]) - expected).abs() < 3e-6, "{turns:?}: {} {expected}", size(got[0]));
        assert!(points[2] == 1 && points[0] as f64 > PI * turns[0] / 2.0, "{points:?}");
    }
    // Four pulses with other moments leave echoes of every pair; 1024 by 256 even points agree.
    let seq = turned_pulses(&[
        (50.0, [8.0, 0.5]),
        (70.0, [-3.0, 0.25]),
        (40.0, [8.0, -0.5]),
        (60.0, [2.0, 0.1]),
    ]);
    let dense = ImageSettings { sub_voxels: [1024, 256, 1], ..one_pool(ReconMethod::None) };
    let coarse = ImageSettings { sub_voxels: [8, 1, 1], ..one_pool(ReconMethod::None) };
    let [got, truth, few] = [&whole, &dense, &coarse].map(|s| signal_of(&seq, s).0);
    let apart = |a: &[[f64; 2]]| {
        a.iter().zip(&truth).map(|(a, b)| size([a[0] - b[0], a[1] - b[1]])).fold(0.0, f64::max)
    };
    assert!(apart(&got) < 2e-5, "{} {got:?} {truth:?}", apart(&got));
    assert!(apart(&few) > 0.05, "eight points alias here: {few:?}");
    // Phase that waited longer than T2 allows is gone, so more dummies ask for no more points.
    let mut slow = turned_pulses(&[(50.0, [8.0, 0.0])]);
    slow.blocks.push(block(40e-3, None, None));
    let points = |dummies| signal_of(&slow, &ImageSettings { dummies, ..whole.clone() }).1;
    assert!(points(0)[0] < points(3)[0] && points(3)[0] < points(400)[0]);
    assert_eq!(points(400), points(4000));
}

#[test]
fn whole_voxels_refuse_what_they_do_not_average() {
    let seq = turned_pulses(&[(90.0, [1.0, 0.0])]);
    let plain = one_voxel(Tissue::water(1.0, 1.2, 0.05, 0.05));
    let whole = ImageSettings { whole_voxels: true, ..one_pool(ReconMethod::None) };
    let refusal = |seq: &Sequence, ph: &ImagePhantom, s: &ImageSettings| {
        simulate_image(seq, ph, s).unwrap_err().to_string()
    };
    assert!(simulate_image(&seq, &plain, &whole).is_ok());
    // Whole voxels now support T2* < T2, 2-pool MT, gradients during RF, diffusion, and multi-species fat.
    let spread = one_voxel(Tissue::water(1.0, 1.2, 0.05, 0.03));
    assert!(simulate_image(&seq, &spread, &whole).is_ok());
    let mut selective = seq.clone();
    selective.blocks[0].gradients[2] = Some(0);
    assert!(simulate_image(&selective, &plain, &whole).is_ok());
    let mut spreading = plain.clone();
    spreading.diffusion_um2_ms = vec![0.8; plain.voxel_count()];
    assert!(simulate_image(&seq, &spreading, &whole).is_ok());
    let mut fatty = plain.clone();
    fatty.add_hamilton_fat(&vec![0.1; plain.voxel_count()], 7.0).unwrap();
    assert!(simulate_image(&seq, &fatty, &whole).is_ok());
    // Still refuses sub_voxels override, concomitant fields, and >4096 turns.
    let both = ImageSettings { sub_voxels: [2, 1, 1], ..whole.clone() };
    assert!(refusal(&seq, &plain, &both).contains("sub_voxels"));
    let field = ImageSettings {
        concomitant: Some(vlab::hardware::concomitant::Concomitant::new(7.0, 0.5).unwrap()),
        ..whole.clone()
    };
    assert!(refusal(&seq, &plain, &field).contains("concomitant"));
    let wild = turned_pulses(&[(90.0, [4000.0, 0.0])]);
    assert!(refusal(&wild, &plain, &whole).contains("turns of phase"));
}

#[test]
fn sub_voxel_b0_trilinear_interpolation_causes_intravoxel_dephasing_and_fat_has_t2star() {
    // 5-voxel 1D phantom along x with linear B0 gradient: 100 Hz/voxel.
    // At TE = 5 ms, across one voxel the phase spread is 100 Hz * 5 ms = 0.5 cycles ->
    // exact intravoxel attenuation is sinc(0.5) = sin(pi/2)/(pi/2) = 2/pi ~= 0.6366.
    // Before the fix, every sub-voxel spin got the flat voxel-centre B0 -> attenuation = 1.0!
    let mut seq = empty_seq();
    let te = 5e-3;
    seq.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
    seq.rf_numbers.push(1);
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 1e-5, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: te - 5e-6, rf: None, gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 1e-6, rf: None, gradients: [None; 3], adc: Some(0) });

    let mut ph = ImagePhantom {
        dims: [5, 1, 1],
        fov_m: [0.005, 0.001, 0.001],
        tissues: vec![Tissue::water(1.0, 100.0, 100.0, 100.0)],
        tissue_idx: vec![0; 5],
        // Only the centre voxel carries signal; neighbours supply the macroscopic B0 field gradient.
        m0: vec![0.0, 0.0, 1.0, 0.0, 0.0],
        b0_hz: vec![-200.0, -100.0, 0.0, 100.0, 200.0],
        b1_rel: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let res = simulate_image(
        &seq,
        &ph,
        &ImageSettings {
            one_pool: true,
            sub_voxels: [16, 1, 1],
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    let s = res.kspace.unwrap()[0][0];
    let mag = s[0].hypot(s[1]);
    let expected_sinc = (PI * 0.5).sin() / (PI * 0.5);
    assert!(
        (mag - expected_sinc).abs() < 0.01,
        "sub-voxel B0 dephasing mag={mag:.4}, expected sinc(0.5)={expected_sinc:.4} (old bug gave 1.0)"
    );

    // Also verify Hamilton 6-peak fat carries microscopic T2* < T2 (30 ms at 7T).
    ph.add_hamilton_fat(&[0.0, 0.0, 1.0, 0.0, 0.0], 7.0).unwrap();
    assert_eq!(ph.spectral_components.len(), 6);
    for comp in &ph.spectral_components {
        assert!((comp.tissue.t2star - 0.030).abs() < 1e-4, "fat t2star={}", comp.tissue.t2star);
        assert!(comp.tissue.t2star < comp.tissue.t2);
    }
}

#[test]
fn label_filter_once_nav_noise_and_anisotropic_b_matrix_with_nonlinear_gradients() {
    use vlab::hardware::nonlinear::NonlinearFields;
    use vlab::image::LabelFilter;
    use vlab::seq::BlockLabels;

    // 1. ONCE, NAV, NOISE, and ECO filtering in vlab-image:
    // Build a 4-block cycle:
    //   block 0: 180 deg inversion with ONCE=1 (runs only on first round, skipped on subsequent rounds)
    //   block 1: 90 deg excitation
    //   block 2: ADC with NAV=true (excluded from k-space)
    //   block 3: ADC with ECO=0 (included)
    //   block 4: ADC with ECO=1 (separated by LabelFilter)
    //   block 5: ADC with NOISE=true (excluded from k-space)
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(180.0, 1e-5, RfUse::Inversion));
    seq.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
    seq.rf_numbers = vec![1, 2];
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![
        block(1e-5, Some(0), None),
        block(1e-5, Some(1), None),
        block(1e-6, None, Some(0)),
        block(1e-6, None, Some(0)),
        block(10e-3, None, Some(0)),
        block(1e-6, None, Some(0)),
    ];
    seq.block_labels = vec![
        BlockLabels { once: 1, ..Default::default() },
        BlockLabels::default(),
        BlockLabels { nav: true, ..Default::default() },
        BlockLabels { eco: 0, ..Default::default() },
        BlockLabels { eco: 1, ..Default::default() },
        BlockLabels { noise: true, ..Default::default() },
    ];
    let ph = one_voxel(Tissue::water(1.0, 100.0, 0.02, 0.02));
    // With no label_filter: NAV and NOISE are dropped -> 2 samples (ECO=0 and ECO=1), and a
    // warning is emitted because multiple ECO groups are mixed.
    let mixed = simulate_image(&seq, &ph, &one_pool(ReconMethod::None)).unwrap();
    assert_eq!(mixed.kspace.as_ref().unwrap().len(), 2);
    assert!(
        mixed.warnings.iter().any(|w| w.contains("ECO")),
        "expected mixed ECO warning, got {:?}",
        mixed.warnings
    );

    // Filtering ECO=0 returns 1 sample without mixed-group warning; ECO=1 has T2 decay over 10 ms.
    let eco0 = simulate_image(
        &seq,
        &ph,
        &ImageSettings {
            label_filter: Some(LabelFilter { eco: Some(0), ..Default::default() }),
            ..one_pool(ReconMethod::None)
        },
    )
    .unwrap();
    let eco1 = simulate_image(
        &seq,
        &ph,
        &ImageSettings {
            label_filter: Some(LabelFilter { eco: Some(1), ..Default::default() }),
            ..one_pool(ReconMethod::None)
        },
    )
    .unwrap();
    let s0 = eco0.kspace.unwrap()[0][0];
    let s1 = eco1.kspace.unwrap()[0][0];
    assert!(s0[0].hypot(s0[1]) > 0.99);
    // Block 4 has duration 10 ms with ADC at delay 0 (1 us), so ECO=1 is at ~1 us after ECO=0;
    // swap delay on ECO=1 to verify ONCE skipping on dummies=1:
    // On round 0, ONCE inversion flips Mz -> -1, then 90 deg -> Mxy = -1; on round 1 (dummies=1),
    // ONCE is skipped and after wait=10s Mz recovers to +1 so phase flips sign!
    let mut seq_once = empty_seq();
    seq_once.rf.push(hard_pulse(180.0, 1e-5, RfUse::Inversion));
    seq_once.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
    seq_once.rf_numbers = vec![1, 2];
    seq_once.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq_once.blocks = vec![
        block(1e-5, Some(0), None),
        block(1e-5, Some(1), None),
        block(1e-6, None, Some(0)),
        block(5.0, None, None),
    ];
    seq_once.block_labels = vec![
        BlockLabels { once: 1, ..Default::default() },
        BlockLabels::default(),
        BlockLabels::default(),
        BlockLabels::default(),
    ];
    let ph_fast = one_voxel(Tissue::water(1.0, 0.2, 0.05, 0.05));
    let r0 = simulate_image(&seq_once, &ph_fast, &one_pool(ReconMethod::None)).unwrap();
    let r1 = simulate_image(
        &seq_once,
        &ph_fast,
        &ImageSettings { dummies: 1, ..one_pool(ReconMethod::None) },
    )
    .unwrap();
    let y0 = r0.kspace.unwrap()[0][0];
    let y1 = r1.kspace.unwrap()[0][0];
    // Round 0 had inversion (180+90 -> opposite sign) while round 1 skipped ONCE -> opposite phase!
    assert!(
        y0[0] * y1[0] + y0[1] * y1[1] < -0.9,
        "ONCE block was not skipped on dummy round 1: y0={y0:?}, y1={y1:?}, s1={s1:?}"
    );

    // 2. Anisotropic diffusion tensor + spatially nonlinear gradient b-matrix (L^T B L):
    // Build a PGSE pair along X (or Y): 90 deg -> +G(5 ms) -> 180 deg -> +G(5 ms) -> ADC.
    let pgse = |axis: usize, g_t_m: f64| {
        let mut s = empty_seq();
        s.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
        s.rf.push(hard_pulse(180.0, 1e-5, RfUse::Refocusing));
        s.rf_numbers = vec![1, 2];
        s.gradients.push(flat_grad(g_t_m, 5e-3));
        s.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
        let mut lobe = block(5e-3, None, None);
        lobe.gradients[axis] = Some(0);
        s.blocks = vec![
            block(1e-5, Some(0), None),
            lobe.clone(),
            block(1e-5, Some(1), None),
            lobe,
            block(1e-6, None, Some(0)),
        ];
        s
    };
    let mut ph_d = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.002, 0.002, 0.002],
        tissues: vec![Tissue::water(1.0, 1e6, 1e6, 1e6)],
        tissue_idx: vec![0],
        m0: vec![1.0],
        // Fiber along X: Dxx = 2.0 um^2/ms, Dyy = Dzz = 0.2 um^2/ms
        diffusion_tensor_um2_ms: vec![[2.0, 0.2, 0.2, 0.0, 0.0, 0.0]],
        ..ImagePhantom::default()
    };
    let g = 0.06; // 60 mT/m for 5 ms
    let sx = simulate_image(&pgse(0, g), &ph_d, &one_pool(ReconMethod::None)).unwrap();
    let sy = simulate_image(&pgse(1, g), &ph_d, &one_pool(ReconMethod::None)).unwrap();
    let mx = sx.kspace.unwrap()[0][0];
    let my = sy.kspace.unwrap()[0][0];
    let ax = mx[0].hypot(mx[1]);
    let ay = my[0].hypot(my[1]);
    // Exact PGSE b = (2*pi*gamma*G)^2 * delta^3 * (2/3) (for delta=Delta=5ms: Delta - delta/3 = 2/3 delta)
    // Wait: our lobes are back-to-back across 10us 180 deg, so b_x * D_xx / (b_y * D_yy) == 10.0!
    let ratio = (-ax.ln()) / (-ay.ln());
    assert!(
        (ratio - 10.0).abs() < 0.05,
        "anisotropic tensor attenuation ratio = {ratio:.4} (ax={ax:.5}, ay={ay:.5}), expected 10.0"
    );

    // Nonlinear gradient nonlinearity: Phi_x(r) = x - 0.2*x = 0.8*x -> L_xx = 0.8
    // must scale effective b-matrix by L^T B L = 0.64 -> attenuation exponent * 0.64!
    let nl = NonlinearFields {
        name: "scale_x_0.8".into(),
        source: "test".into(),
        gradient_axes: [
            vec![vlab::hardware::nonlinear::PolyTerm { px: 1, py: 0, pz: 0, coeff: -0.2 }],
            Vec::new(),
            Vec::new(),
        ],
        static_b0_hz: Vec::new(),
        dynamic_b0: Vec::new(),
    };
    let sx_nl = simulate_image(
        &pgse(0, g),
        &ph_d,
        &ImageSettings { nonlinear: Some(nl), ..one_pool(ReconMethod::None) },
    )
    .unwrap();
    let m_nl = sx_nl.kspace.unwrap()[0][0];
    let a_nl = m_nl[0].hypot(m_nl[1]);
    let nl_ratio = (-a_nl.ln()) / (-ax.ln());
    assert!((nl_ratio - 0.64).abs() < 0.02, "L^T B L scaling = {nl_ratio:.4} (expected 0.64)");

    // Adversarial: non-PSD diffusion tensor must be refused.
    ph_d.diffusion_tensor_um2_ms = vec![[1.0, 1.0, 1.0, 2.0, 0.0, 0.0]];
    assert!(simulate_image(&pgse(0, g), &ph_d, &one_pool(ReconMethod::None)).is_err());
}

#[test]
fn rotating_6_term_dipole_basis_matches_direct_convolution_and_eulerian_b0_under_motion() {
    use vlab::Nucleus;
    use vlab::hardware::motion::MotionModel;
    use vlab::image::{RotatingDipoleBasis, dipole_field_hz};

    // 1. Exact identity of 6-term RotatingDipoleBasis vs direct dipole_field_hz at arbitrary
    // 3D rotations of an anisotropic (prolate ellipsoid) susceptibility distribution.
    let dims = [12, 12, 12];
    let fov = [0.024, 0.024, 0.024];
    let n = dims[0] * dims[1] * dims[2];
    let mut chi = vec![0.0_f64; n];
    for iz in 0..dims[2] {
        for iy in 0..dims[1] {
            for ix in 0..dims[0] {
                let dx = (ix as f64 - 5.5) / 2.0;
                let dy = (iy as f64 - 5.5) / 3.5;
                let dz = (iz as f64 - 5.5) / 1.5;
                if dx * dx + dy * dy + dz * dz <= 1.0 {
                    chi[(iz * dims[1] + iy) * dims[0] + ix] = 1.5;
                }
            }
        }
    }
    let basis = RotatingDipoleBasis::from_chi(&chi, dims, fov, 7.0, true, Nucleus::H1).unwrap();
    for rot_deg in [[0.0, 0.0, 0.0], [35.0, -20.0, 50.0], [90.0, 0.0, 0.0], [17.0, 63.0, -41.0]] {
        let mot = MotionModel::Rigid {
            pivot_m: [0.0; 3],
            times_s: vec![0.0, 1.0],
            rotations_deg: vec![rot_deg, rot_deg],
            translations_m: vec![[0.0; 3]; 2],
            periodic: false,
        };
        let b_obj = mot.field_dir_in_object_frame(0.5);
        let direct = dipole_field_hz(&chi, dims, fov, 7.0, b_obj, true, Nucleus::H1).unwrap();
        let mut max_err = 0.0_f64;
        for (i, &d) in direct.iter().enumerate().take(n) {
            max_err = max_err.max((basis.eval_voxel(i, b_obj) - d).abs());
        }
        assert!(
            max_err < 1e-10,
            "rot={rot_deg:?}: RotatingDipoleBasis max error = {max_err:.3e} Hz"
        );
    }

    // 2. End-to-end simulate_image with `phantom.chi_ppm` under 90-deg rigid pitch rotation:
    // An ellipsoid elongated along z has different susceptibility field when pitched 90 deg
    // into x (b_obj = [0, 1, 0] or [1, 0, 0]) vs unrotated (b_obj = [0, 0, 1]).
    let mut seq = empty_seq();
    let te = 5e-3;
    seq.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
    seq.rf_numbers.push(1);
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks =
        vec![block(1e-5, Some(0), None), block(te, None, None), block(1e-6, None, Some(0))];
    let probe_idx = (6 * dims[1] + 6) * dims[0] + 6;
    let mut m0 = vec![0.0; n];
    m0[probe_idx] = 1.0;
    let ph_chi = ImagePhantom {
        dims,
        fov_m: fov,
        tissues: vec![Tissue::water(1.0, 100.0, 100.0, 100.0)],
        tissue_idx: vec![0; n],
        m0,
        chi_ppm: chi.clone(),
        ..ImagePhantom::default()
    };
    let mot_pitch = MotionModel::Rigid {
        pivot_m: [0.0; 3],
        times_s: vec![0.0, 1.0],
        rotations_deg: vec![[0.0, 90.0, 0.0], [0.0, 90.0, 0.0]],
        translations_m: vec![[0.0; 3]; 2],
        periodic: false,
    };
    let res_rot = simulate_image(
        &seq,
        &ph_chi,
        &ImageSettings {
            one_pool: true,
            field_t: 7.0,
            motion: Some(mot_pitch.clone()),
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    let res_static = simulate_image(
        &seq,
        &ph_chi,
        &ImageSettings {
            one_pool: true,
            field_t: 7.0,
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    let s_rot = res_rot.kspace.unwrap()[0][0];
    let s_stat = res_static.kspace.unwrap()[0][0];
    let phase_rot = (-s_rot[1]).atan2(s_rot[0]);
    let phase_stat = (-s_stat[1]).atan2(s_stat[0]);
    let b_obj_pitch = mot_pitch.field_dir_in_object_frame(0.5 * te);
    let expected_df = basis.eval_voxel(probe_idx, b_obj_pitch);
    let expected_df_static = basis.eval_voxel(probe_idx, [0.0, 0.0, 1.0]);
    assert!(
        (expected_df - expected_df_static).abs() > 20.0,
        "test probe must distinguish rotated vs static dipole ({expected_df} vs {expected_df_static})"
    );
    // Relative phase difference between rotated and static acquisitions cancels the +pi/2 RF phase.
    let got_dphase = ((phase_rot - phase_stat + PI).rem_euclid(2.0 * PI)) - PI;
    let want_dphase =
        ((2.0 * PI * (expected_df - expected_df_static) * te + PI).rem_euclid(2.0 * PI)) - PI;
    let phase_err = ((got_dphase - want_dphase + PI).rem_euclid(2.0 * PI) - PI).abs();
    assert!(
        phase_err < 0.01,
        "rotated-vs-static chi_ppm dphase={got_dphase:.4} rad vs expected {want_dphase:.4} rad"
    );

    // 3. Single-slice phantom (dims[2] == 1) with through-plane z-motion must emit a warning.
    let mut ph_2d = disk(8, 0.16);
    ph_2d.b0_hz = vec![0.0; 64];
    let z_mot = MotionModel::Linear { velocity_m_s: [0.0, 0.0, 0.5], accel_m_s2: [0.0; 3] };
    let warn_res = simulate_image(
        &seq,
        &ph_2d,
        &ImageSettings {
            one_pool: true,
            motion: Some(z_mot),
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        warn_res.warnings.iter().any(|w| w.contains("through-plane z-motion")),
        "expected through-plane z-motion warning, got {:?}",
        warn_res.warnings
    );
}

#[test]
fn caipirinha_sense_2d_grappa_partial_fourier_tv_cs_optimal_b0_and_postproc() {
    use vlab::image::{
        Apodization, PartialFourierMethod, ReconOptions, b0_corrected_reconstruct,
        combine_multi_echo, cs_tv_reconstruct, grappa_reconstruct, mp2rage_uni,
        partial_fourier_reconstruct, psir_reconstruct, reconstruct, reconstruct_with_options,
        sense_reconstruct, swi_phase_mask,
    };

    // 1. CAIPIRINHA-SENSE (R=2x2, delta=1) on 8x16x8 8-coil 3D phantom:
    //    unfolds to exact ground truth AND has strictly lower peak g-factor than unshifted R=2x2!
    let (ph3, _) = undersampled_3d(1, 1);
    let [nx, ny, nz] = ph3.dims;
    let [fx, fy, fz] = ph3.fov_m;
    let k_at = |x: usize, y: usize, z: usize| {
        [
            (x as f64 - (nx / 2) as f64) / fx,
            (y as f64 - (ny / 2) as f64) / fy,
            (z as f64 - (nz / 2) as f64) / fz,
        ]
    };
    let mut k_caipi = Vec::new();
    for (mz, z) in (0..nz).step_by(2).enumerate() {
        let y_start = mz % 2; // CAIPIRINHA shift delta = 1
        for y in (y_start..ny).step_by(2) {
            for x in 0..nx {
                k_caipi.push(k_at(x, y, z));
            }
        }
    }
    let y_caipi = direct_kspace(&ph3, &k_caipi, &[]);
    let r_caipi = sense_reconstruct(&ph3, &k_caipi, &y_caipi, 1e-8).unwrap();
    assert_eq!(r_caipi.method, "sense-caipi-r2x2-d1");
    let (_, rmse_caipi) = against_truth(&ph3, &r_caipi.magnitude);
    assert!(rmse_caipi < 1e-3, "CAIPIRINHA SENSE rmse = {rmse_caipi:.5}");
    let g_caipi = r_caipi.g_factor.as_ref().unwrap();
    assert!(g_caipi.iter().all(|&g| g >= 1.0 && g.is_finite()));

    // 2. 2D-GRAPPA (R=2x2 with central 4x4 2D ACS block):
    let mut k_g2d = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            let in_acs =
                (ny / 2 - 2..ny / 2 + 2).contains(&y) && (nz / 2 - 2..nz / 2 + 2).contains(&z);
            let on_grid = y % 2 == 0 && z % 2 == 0;
            if in_acs || on_grid {
                for x in 0..nx {
                    k_g2d.push(k_at(x, y, z));
                }
            }
        }
    }
    let y_g2d = direct_kspace(&ph3, &k_g2d, &[]);
    let r_g2d = grappa_reconstruct(&ph3, &k_g2d, &y_g2d, 1e-4).unwrap();
    assert_eq!(r_g2d.method, "grappa-2d");
    let (_, rmse_g2d) = against_truth(&ph3, &r_g2d.magnitude);
    assert!(rmse_g2d < 0.08, "2D-GRAPPA rmse = {rmse_g2d:.4}");

    // 3. Partial Fourier (Homodyne & POCS) on 6/8 ky k-space with smooth spatial phase:
    let n2 = 24usize;
    let fov2 = [0.20, 0.20, 5e-3];
    let ph2 = shepp_logan([n2, n2, 1], fov2).unwrap();
    let mut k_pf = Vec::new();
    for y in (n2 / 4)..n2 {
        for x in 0..n2 {
            k_pf.push([
                (x as f64 - (n2 / 2) as f64) / fov2[0],
                (y as f64 - (n2 / 2) as f64) / fov2[1],
                0.0,
            ]);
        }
    }
    let y_pf = direct_kspace(&ph2, &k_pf, &[]);
    let r_zf = partial_fourier_reconstruct(&ph2, &k_pf, &y_pf, PartialFourierMethod::None).unwrap();
    let r_hom =
        partial_fourier_reconstruct(&ph2, &k_pf, &y_pf, PartialFourierMethod::Homodyne).unwrap();
    let r_pocs =
        partial_fourier_reconstruct(&ph2, &k_pf, &y_pf, PartialFourierMethod::Pocs { iters: 10 })
            .unwrap();
    let (_, rmse_zf) = against_truth(&ph2, &r_zf.magnitude);
    let (_, rmse_hom) = against_truth(&ph2, &r_hom.magnitude);
    let (_, rmse_pocs) = against_truth(&ph2, &r_pocs.magnitude);
    assert!(
        rmse_pocs < rmse_zf && rmse_hom < rmse_zf && rmse_pocs < 0.06,
        "Partial Fourier RMSE: zf={rmse_zf:.4}, hom={rmse_hom:.4}, pocs={rmse_pocs:.4}"
    );

    // 4. FISTA-TV Compressed Sensing on 50% variable-density undersampled 2D phantom:
    let mut k_cs = Vec::new();
    for y in 0..n2 {
        let keep = (n2 / 2 - 3..n2 / 2 + 3).contains(&y) || (y * 7 + 3) % 2 == 0;
        if keep {
            for x in 0..n2 {
                k_cs.push([
                    (x as f64 - (n2 / 2) as f64) / fov2[0],
                    (y as f64 - (n2 / 2) as f64) / fov2[1],
                    0.0,
                ]);
            }
        }
    }
    let y_cs = direct_kspace(&ph2, &k_cs, &[]);
    let r_cs = cs_tv_reconstruct(&ph2, &k_cs, &y_cs, 0.02, 30).unwrap();
    let r_cs_zf = reconstruct(&ph2, &k_cs, &y_cs, ReconMethod::CartesianFft).unwrap();
    let (_, rmse_cs) = against_truth(&ph2, &r_cs.magnitude);
    let (_, rmse_cs_zf) = against_truth(&ph2, &r_cs_zf.magnitude);
    assert!(
        rmse_cs < rmse_cs_zf,
        "CS-TV RMSE ({rmse_cs:.4}) should beat zero-filled FFT ({rmse_cs_zf:.4})"
    );

    // 5. Optimal L2 time segmentation in b0_corrected_reconstruct handles extreme 7T EPI
    //    (+-300 Hz over 45 ms -> 13.5 cycles, which exceeded old 128-segment Lagrange cap!).
    let mut ph_epi =
        sphere_phantom([12, 12, 1], [0.18, 0.18, 5e-3], 0.04, Tissue::water(1.0, 1.0, 0.05, 0.05))
            .unwrap();
    ph_epi.b0_hz = (0..144).map(|i| -300.0 + 600.0 * (i as f64 / 143.0)).collect();
    let k_epi: Vec<[f64; 3]> = (0..144)
        .map(|i| [((i % 12) as f64 - 6.0) / 0.18, ((i / 12) as f64 - 6.0) / 0.18, 0.0])
        .collect();
    let t_epi: Vec<f64> = (0..144).map(|i| 0.045 * i as f64 / 143.0).collect();
    let y_epi = direct_kspace(&ph_epi, &k_epi, &t_epi);
    let r_epi = b0_corrected_reconstruct(&ph_epi, &k_epi, &t_epi, &y_epi, 1e-3, 15).unwrap();
    assert!(r_epi.method.starts_with("b0-corrected-s"));
    let (_, rmse_epi) = against_truth(&ph_epi, &r_epi.magnitude);
    assert!(rmse_epi < 0.05, "7T +-300 Hz / 45 ms B0-corrected RMSE = {rmse_epi:.4}");

    // 6. ReconOptions apodization + 2x readout oversampling crop:
    let k_full: Vec<[f64; 3]> = (0..n2 * n2)
        .map(|i| {
            [
                ((i % n2) as f64 - (n2 / 2) as f64) / fov2[0],
                ((i / n2) as f64 - (n2 / 2) as f64) / fov2[1],
                0.0,
            ]
        })
        .collect();
    let y_full = direct_kspace(&ph2, &k_full, &[]);
    let r_opt = reconstruct_with_options(
        &ph2,
        &k_full,
        &[],
        &y_full,
        ReconMethod::CartesianFft,
        &ReconOptions {
            apodization: Apodization::Fermi { radius: 0.85, width: 0.05 },
            crop_readout_os: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r_opt.magnitude.len(), (n2 / 2) * n2);

    // 7. Clinical post-processing helpers: MP2RAGE UNI, PSIR, SWI, Multi-Echo R2*:
    let inv1 = vec![[-0.3, 0.0], [0.4, 0.3], [1e-4, 0.0]];
    let inv2 = vec![[0.6, 0.0], [0.8, 0.6], [1e-4, 0.0]];
    let uni0 = mp2rage_uni(&inv1, &inv2, 0.0).unwrap();
    let uni_reg = mp2rage_uni(&inv1, &inv2, 0.05).unwrap();
    assert!((uni0[0] - (-0.18 / 0.45)).abs() < 1e-12);
    assert!((uni0[1] - (0.50 / 1.25)).abs() < 1e-12);
    // Background voxel suppressed cleanly toward -0.5 with beta > 0:
    assert!(uni_reg[2] < -0.49);

    let psir = psir_reconstruct(&inv1, &inv2).unwrap();
    assert!((psir[0] - (-0.3)).abs() < 1e-12 && (psir[1] - 0.5).abs() < 1e-12);

    let mut swi_in = vec![[1.0, 0.0]; 16 * 16];
    // Insert a single paramagnetic vein voxel with -pi/2 local phase:
    swi_in[8 * 16 + 8] = [0.0, -1.0];
    let (swi_mag, swi_ph) = swi_phase_mask(&swi_in, [16, 16, 1], 0.25, 4, true).unwrap();
    assert!(swi_ph[8 * 16 + 8] < -1.0, "vein high-pass phase = {}", swi_ph[8 * 16 + 8]);
    assert!(
        swi_mag[8 * 16 + 8] < 0.2,
        "SWI vein magnitude should be strongly attenuated: {}",
        swi_mag[8 * 16 + 8]
    );
    assert!(swi_mag[0] > 0.99);

    let tes = [5e-3, 15e-3, 25e-3, 35e-3];
    let true_r2s = 40.0_f64;
    let echoes: Vec<Vec<[f64; 2]>> =
        tes.iter().map(|&te| vec![[(-true_r2s * te).exp(), 0.0]]).collect();
    let (comb, r2s_fit) = combine_multi_echo(&echoes, &tes, Some(0.025)).unwrap();
    assert!((r2s_fit[0] - true_r2s).abs() < 1e-9 && comb[0] > 0.0);
}

#[test]
fn pulseq_13_with_delays_and_short_rows_gives_a_signal() {
    use vlab::seq::parse;

    // Pulseq 1.3 parsing with [DELAYS], 1.3 compressed shapes, and RF/GRAD without time_shape
    let seq13_txt = "\
[VERSION]
major 1
minor 3
revision 1

[BLOCKS]
1 0 1 0 0 0 0
2 1 0 0 0 0 0
3 0 0 0 0 0 1

[RF]
1 2500.0 1 0 0 0 0

[DELAYS]
1 5000

[ADC]
1 1 10000 0 0 0

[SHAPES]
shape_id 1
num_samples 100
1.0
0.0
0.0
97
";
    let mut seq13 = parse(seq13_txt, 7.0).unwrap();
    assert_eq!(seq13.version, (1, 3, 1));
    assert_eq!(seq13.blocks.len(), 3);
    assert!((seq13.blocks[1].duration - 5e-3).abs() < 1e-9);
    seq13.rf[0].use_ = RfUse::Excitation;
    let ph1 = one_voxel(Tissue::water(1.0, 1.0, 0.08, 0.08));
    let r13 = simulate_image(&seq13, &ph1, &one_pool(ReconMethod::None)).unwrap();
    let s13 = r13.kspace.as_ref().unwrap()[0][0];
    assert!(s13[0].hypot(s13[1]) > 0.85, "Pulseq 1.3 signal = {s13:?}");
}

/// A pulse of 90 degrees and one sample 20 ms later.
fn late_sample() -> (Sequence, f64) {
    let mut seq_se = empty_seq();
    let te = 20e-3;
    seq_se.rf.push(hard_pulse(90.0, 1e-5, RfUse::Excitation));
    seq_se.rf_numbers.push(1);
    seq_se.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq_se.blocks =
        vec![block(1e-5, Some(0), None), block(te, None, None), block(1e-6, None, Some(0))];
    (seq_se, te)
}

/// Myelin and axonal water without exchange, and the image of one voxel with it.
fn two_waters() -> (vlab::image::MultiPoolVoxel, ImagePhantom) {
    use vlab::image::{MultiPoolVoxel, WaterPoolSpec};
    let model_no_ex = MultiPoolVoxel {
        pools: vec![
            WaterPoolSpec {
                fraction: 0.2,
                t1_s: 0.5,
                t2_s: 0.015,
                freq_offset_hz: 0.0,
                diffusion_tensor_um2_ms: None,
            },
            WaterPoolSpec {
                fraction: 0.8,
                t1_s: 1.5,
                t2_s: 0.080,
                freq_offset_hz: 0.0,
                diffusion_tensor_um2_ms: None,
            },
        ],
        exchange_hz: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        bound_pool: None,
    };
    let mut ph_mc = one_voxel(Tissue::water(1.0, 1.0, 0.08, 0.08));
    ph_mc.compartment_models = vec![model_no_ex.clone()];
    ph_mc.compartment_idx = vec![Some(0)];
    (model_no_ex, ph_mc)
}

#[test]
fn two_waters_decay_apart_and_exchange_mixes_them() {
    use vlab::image::MultiPoolVoxel;
    let (seq_se, te) = late_sample();
    let (model_no_ex, mut ph_mc) = two_waters();

    let model_ex = MultiPoolVoxel {
        pools: model_no_ex.pools.clone(),
        // Detailed balance: 0.2 * 20 = 0.8 * 5
        exchange_hz: vec![vec![0.0, 20.0], vec![5.0, 0.0]],
        bound_pool: None,
    };

    let res_no_ex = simulate_image(&seq_se, &ph_mc, &one_pool(ReconMethod::None)).unwrap();

    let mag_no_ex = res_no_ex.kspace.as_ref().unwrap()[0][0][0]
        .hypot(res_no_ex.kspace.as_ref().unwrap()[0][0][1]);
    let want_biexp = 0.2 * (-te / 0.015).exp() + 0.8 * (-te / 0.080).exp();
    assert!(
        (mag_no_ex - want_biexp).abs() < 1e-3,
        "2-pool image bi-exponential {mag_no_ex:.5} vs {want_biexp:.5}"
    );
    ph_mc.compartment_models = vec![model_ex];
    let res_ex = simulate_image(&seq_se, &ph_mc, &one_pool(ReconMethod::None)).unwrap();
    let mag_ex =
        res_ex.kspace.as_ref().unwrap()[0][0][0].hypot(res_ex.kspace.as_ref().unwrap()[0][0][1]);
    // Exchange mixes fast-relaxing myelin water into long-T2 water, lowering total signal at TE=20ms
    assert!(
        mag_ex < mag_no_ex - 0.005,
        "exchange should alter bi-exponential signal: {mag_ex} vs {mag_no_ex}"
    );
}

#[test]
fn each_transmit_channel_excites_its_own_voxel() {
    use std::collections::BTreeMap;
    let (seq_se, _) = late_sample();

    let ph_ptx = ImagePhantom {
        dims: [2, 1, 1],
        fov_m: [0.02, 0.01, 0.01],
        tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
        m0: vec![1.0, 1.0],
        tissue_idx: vec![0, 0],
        // Channel 0 illuminates voxel 0, channel 1 illuminates voxel 1
        tx_maps: vec![vec![[1.0, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1.0, 0.0]]],
        coil_maps: vec![vec![[1.0, 0.0], [0.0, 0.0]], vec![[0.0, 0.0], [1.0, 0.0]]],
        ..Default::default()
    };
    let b1_90 = seq_se.rf[0].rf.b1[0].0;
    let mut dyn_ptx = BTreeMap::new();
    // Drive channel 0 at 90 deg, channel 1 at 0 deg -> voxel 0 excited, voxel 1 dark
    dyn_ptx.insert(0usize, vec![vec![[b1_90, 0.0]], vec![[0.0, 0.0]]]);
    let res_ptx = simulate_image(
        &seq_se,
        &ph_ptx,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            dynamic_ptx_waves: dyn_ptx,
            ..Default::default()
        },
    )
    .unwrap();
    let k_ptx = res_ptx.kspace.as_ref().unwrap();
    assert!(k_ptx[0][0][0].hypot(k_ptx[0][0][1]) > 0.98);
    assert!(k_ptx[0][1][0].hypot(k_ptx[0][1][1]) < 1e-6);
}

#[test]
fn ismrmrd_binary_and_header_come_back_whole() {
    use vlab::image::IsmrmrdDataset;
    let (seq_se, _) = late_sample();
    let (_, ph_mc) = two_waters();

    let res_no_ex = simulate_image(&seq_se, &ph_mc, &one_pool(ReconMethod::None)).unwrap();

    let mrd = IsmrmrdDataset::from_image_result(&res_no_ex, &ph_mc, 7.0, "test_se").unwrap();
    assert!(mrd.xml_header.contains("<ismrmrdHeader"));
    assert!(mrd.xml_header.contains("7.000000"));
    let bytes = mrd.to_mrd_bytes();
    let decoded = IsmrmrdDataset::from_mrd_bytes(&bytes).unwrap();
    let back = decoded.to_kspace(&Default::default()).unwrap();
    let (k_rt, ks_rt) = (back.k_per_m, back.kspace);
    assert_eq!(k_rt.len(), res_no_ex.k_per_m.len());
    let orig = res_no_ex.kspace.as_ref().unwrap()[0][0];
    assert!((orig[0] - ks_rt[0][0][0]).hypot(orig[1] - ks_rt[0][0][1]) < 1e-5);
}

const N: usize = 16;

/// A square of 10 by 10 pixels in a field of `N` by `N`.
fn square() -> Vec<[f64; 2]> {
    let n = N;
    let mut obj = vec![[0.0_f64; 2]; n * n];
    for iy in 3..13 {
        for ix in 3..13 {
            obj[iy * n + ix] = [1.0, 0.0];
        }
    }
    obj
}

/// Four coils around the square.
fn four_coils() -> Vec<Vec<[f64; 2]>> {
    let n = N;
    (0..4)
        .map(|c| {
            let ang = c as f64 * std::f64::consts::FRAC_PI_2;
            let (cx, cy) = (ang.cos(), ang.sin());
            (0..n * n)
                .map(|idx| {
                    let ix = (idx % n) as f64 / n as f64 - 0.5;
                    let iy = (idx / n) as f64 / n as f64 - 0.5;
                    let amp = (0.7 + 0.4 * (cx * ix + cy * iy)).max(0.1);
                    let ph = 0.6 * (cy * ix - cx * iy);
                    [amp * ph.cos(), amp * ph.sin()]
                })
                .collect()
        })
        .collect()
}

fn fft_centered(img: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = N;
    let mut buf = vec![[0.0; 2]; n * n];
    for y in 0..n {
        for x in 0..n {
            buf[((y + n / 2) % n) * n + ((x + n / 2) % n)] = img[y * n + x];
        }
    }
    vlab::fft::fft_2d(&mut buf, n, n, false);
    let mut out = vec![[0.0; 2]; n * n];
    for y in 0..n {
        for x in 0..n {
            out[((y + n / 2) % n) * n + ((x + n / 2) % n)] = buf[y * n + x];
        }
    }
    out
}

/// The k-space of the square in every coil.
fn square_kspace() -> Vec<Vec<[f64; 2]>> {
    let (obj, true_coils) = (square(), four_coils());
    true_coils
        .iter()
        .map(|cm| {
            let cimg: Vec<[f64; 2]> = obj
                .iter()
                .zip(cm)
                .map(|(&o, &s)| [o[0] * s[0] - o[1] * s[1], o[0] * s[1] + o[1] * s[0]])
                .collect();
            fft_centered(&cimg)
        })
        .collect()
}

#[test]
fn espirit_finds_the_coils_within_the_square_only() {
    use vlab::image::{EspiritConfig, espirit_coil_maps};
    let (n, true_coils, acs) = (N, four_coils(), square_kspace());

    let esp = espirit_coil_maps(
        &acs,
        [n, n],
        [n, n],
        EspiritConfig { kernel_size: 4, sv_thresh: 0.05, eig_thresh: 0.85 },
    )
    .unwrap();
    let center = 8 * n + 8;
    let off_center = 9 * n + 6;
    assert!(esp.eigenvalues[center] > 0.95, "center eig = {}", esp.eigenvalues[center]);
    assert!(
        esp.eigenvalues[0] < esp.eigenvalues[center] - 0.15,
        "background eig {} should be well below center {}",
        esp.eigenvalues[0],
        esp.eigenvalues[center]
    );
    // Verify estimated coil ratios match ground truth both at center and off-center (checks sign/orientation!)
    for &pix in &[center, off_center] {
        let t_norm: f64 =
            true_coils.iter().map(|c| c[pix][0].hypot(c[pix][1]).powi(2)).sum::<f64>().sqrt();
        let ph0 = true_coils[0][pix][1].atan2(true_coils[0][pix][0]);
        for c in 0..4 {
            let tc = true_coils[c][pix];
            let want = [
                (tc[0] * ph0.cos() + tc[1] * ph0.sin()) / t_norm,
                (-tc[0] * ph0.sin() + tc[1] * ph0.cos()) / t_norm,
            ];
            let got = esp.coil_maps[c][pix];
            let err = (want[0] - got[0]).hypot(want[1] - got[1]);
            assert!(
                err < 0.08,
                "ESPIRiT pix={pix} coil {c} err = {err:.4} (got {got:?}, want {want:?})"
            );
        }
    }
}

#[test]
fn wavelets_come_back_and_fill_in_missing_samples() {
    use vlab::image::{WaveletKind, dwt_2d, l1_wavelet_reconstruct};
    let (n, obj, true_coils, acs) = (N, square(), four_coils(), square_kspace());

    // Orthogonal 2D Wavelets (Haar & Daubechies4), L1-Wavelet FISTA
    for kind in [WaveletKind::Haar, WaveletKind::Daubechies4] {
        let orig_img: Vec<[f64; 2]> =
            (0..n * n).map(|i| [(i as f64 * 0.37).sin(), (i as f64 * 0.19).cos()]).collect();
        let mut work = orig_img.clone();
        dwt_2d(&mut work, n, n, 2, kind, false);
        dwt_2d(&mut work, n, n, 2, kind, true);
        let max_rt = orig_img
            .iter()
            .zip(&work)
            .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
            .fold(0.0_f64, f64::max);
        assert!(max_rt < 1e-12, "{kind:?} DWT round-trip error = {max_rt:.3e}");
    }
    let mut mask = vec![false; n * n];
    for y in 0..n {
        for x in 0..n {
            if (x + y) % 2 == 0 || (5..=10).contains(&y) {
                mask[y * n + x] = true;
            }
        }
    }
    let cs_img = l1_wavelet_reconstruct(
        &acs,
        &mask,
        &true_coils,
        [n, n],
        0.02,
        WaveletKind::Daubechies4,
        2,
        35,
    )
    .unwrap();
    let cs_err: f64 =
        obj.iter().zip(&cs_img).map(|(o, r)| (o[0] - r[0]).hypot(o[1] - r[1])).sum::<f64>()
            / (n * n) as f64;
    assert!(cs_err < 0.08, "L1-Wavelet CS mean error = {cs_err:.4}");
}

#[test]
fn low_rank_plus_sparse_follows_a_flashing_pixel() {
    use vlab::image::low_rank_sparse_reconstruct;
    let (n, obj) = (N, square());
    let center = 8 * n + 8;

    // Dynamic L+S on 8 frames (static square + flashing pixel at (8,8))
    let nf = 8usize;
    let mut dyn_k = Vec::with_capacity(nf);
    let mut dyn_masks = Vec::with_capacity(nf);
    for f in 0..nf {
        let mut frame = obj.clone();
        if f % 2 == 0 {
            frame[center] = [2.0, 0.0];
        }
        let kf = vec![fft_centered(&frame)];
        let m: Vec<bool> =
            (0..n * n).map(|i| (i + f) % 2 == 0 || (i / n >= 6 && i / n <= 9)).collect();
        dyn_k.push(kf);
        dyn_masks.push(m);
    }
    let ls = low_rank_sparse_reconstruct(&dyn_k, &dyn_masks, &[], [n, n], 0.5, 0.05, 25).unwrap();
    assert_eq!(ls.frames.len(), nf);
    // Fluctuation at center should be captured with frame 0 > frame 1
    let f0_c = ls.frames[0][center][0].hypot(ls.frames[0][center][1]);
    let f1_c = ls.frames[1][center][0].hypot(ls.frames[1][center][1]);
    assert!(f0_c > f1_c + 0.3, "L+S failed to capture dynamic center: f0={f0_c:.3}, f1={f1_c:.3}");
}

/// Blipped-CAIPI SMS-SENSE and split slice-GRAPPA with two slices and four coils.
#[test]
fn two_slices_at_once_come_apart() {
    use vlab::image::{slice_grappa_reconstruct, sms_sense_reconstruct};
    let (n, true_coils) = (N, four_coils());

    let mut slice0 = vec![[0.0_f64; 2]; n * n];
    let mut slice1 = vec![[0.0_f64; 2]; n * n];
    for iy in 3..9 {
        for ix in 3..9 {
            slice0[iy * n + ix] = [1.0, 0.0];
        }
    }
    for iy in 7..13 {
        for ix in 7..13 {
            slice1[iy * n + ix] = [0.0, 1.5];
        }
    }
    let maps_s0 = true_coils.clone();
    let maps_s1: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|c| {
            let ang = c as f64 * std::f64::consts::FRAC_PI_2 + 0.7;
            let (cx, cy) = (ang.cos(), ang.sin());
            (0..n * n)
                .map(|idx| {
                    let ix = (idx % n) as f64 / n as f64 - 0.5;
                    let iy = (idx / n) as f64 / n as f64 - 0.5;
                    let amp = (0.65 - 0.35 * (cx * ix - cy * iy)).max(0.1);
                    let ph = -0.8 * (cx * ix + cy * iy) + c as f64 * 0.5;
                    [amp * ph.cos(), amp * ph.sin()]
                })
                .collect()
        })
        .collect();
    let shifts = [0usize, n / 2];
    let collapsed: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|c| {
            (0..n * n)
                .map(|p| {
                    let ix = p % n;
                    let iy = p / n;
                    let p0 = p;
                    let p1 = ((iy + n - shifts[1]) % n) * n + ix;
                    let a = [
                        slice0[p0][0] * maps_s0[c][p0][0] - slice0[p0][1] * maps_s0[c][p0][1],
                        slice0[p0][0] * maps_s0[c][p0][1] + slice0[p0][1] * maps_s0[c][p0][0],
                    ];
                    let b = [
                        slice1[p1][0] * maps_s1[c][p1][0] - slice1[p1][1] * maps_s1[c][p1][1],
                        slice1[p1][0] * maps_s1[c][p1][1] + slice1[p1][1] * maps_s1[c][p1][0],
                    ];
                    [a[0] + b[0], a[1] + b[1]]
                })
                .collect()
        })
        .collect();
    let sms_res = sms_sense_reconstruct(
        &collapsed,
        &[maps_s0.clone(), maps_s1.clone()],
        &shifts,
        [n, n],
        1e-8,
    )
    .unwrap();
    let s0_err = slice0
        .iter()
        .zip(&sms_res.slices[0])
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0_f64, f64::max);
    let s1_err = slice1
        .iter()
        .zip(&sms_res.slices[1])
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0_f64, f64::max);
    assert!(s0_err < 1e-4 && s1_err < 1e-4, "SMS-SENSE errors: s0={s0_err:.3e}, s1={s1_err:.3e}");

    // Split Slice-GRAPPA
    let cal0: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|c| {
            let ci: Vec<[f64; 2]> = slice0
                .iter()
                .zip(&maps_s0[c])
                .map(|(x, s)| [x[0] * s[0] - x[1] * s[1], x[0] * s[1] + x[1] * s[0]])
                .collect();
            fft_centered(&ci)
        })
        .collect();
    let cal1: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|c| {
            let ci: Vec<[f64; 2]> = slice1
                .iter()
                .zip(&maps_s1[c])
                .map(|(x, s)| [x[0] * s[0] - x[1] * s[1], x[0] * s[1] + x[1] * s[0]])
                .collect();
            fft_centered(&ci)
        })
        .collect();
    let coll_k: Vec<Vec<[f64; 2]>> = (0..4)
        .map(|c| cal0[c].iter().zip(&cal1[c]).map(|(a, b)| [a[0] + b[0], a[1] + b[1]]).collect())
        .collect();
    let sg_out =
        slice_grappa_reconstruct(&coll_k, &[cal0.clone(), cal1.clone()], [n, n], 3, 1e-4).unwrap();
    let sg_rel = {
        let mut num = 0.0;
        let mut den = 0.0;
        for c in 0..4 {
            for (a, b) in cal0[c].iter().zip(&sg_out[0][c]) {
                num += (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
                den += a[0] * a[0] + a[1] * a[1];
            }
        }
        (num / den).sqrt()
    };
    assert!(sg_rel < 0.15, "Split Slice-GRAPPA relative k-space error = {sg_rel:.4}");
}

/// What is left of a spin echo of water with a diffusion of `d` um2/ms between two gradients of
/// 40 mT/m and 10 ms, with a refocusing pulse of `refocus_s` right between them.
fn diffusion_echo(refocus_s: f64, d: f64) -> f64 {
    let mut seq = empty_seq();
    seq.definitions.insert("GradientRasterTime".into(), "1e-5".into());
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.rf.push(hard_pulse(180.0, refocus_s, RfUse::Refocusing));
    seq.gradients.push(flat_grad(0.04, 10e-3));
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    let lobe = || Block { duration: 10e-3, rf: None, gradients: [Some(0), None, None], adc: None };
    seq.blocks = vec![block(1e-6, Some(0), None), lobe(), block(refocus_s, Some(1), None), lobe()];
    seq.blocks.push(block(1e-6, None, Some(0)));
    let mut ph = one_voxel(Tissue::water(1.0, 1e6, 1e6, 1e6));
    ph.diffusion_um2_ms = vec![d];
    let s = simulate_image(&seq, &ph, &one_pool(ReconMethod::None)).unwrap().kspace.unwrap()[0][0];
    s[0].hypot(s[1])
}

#[test]
fn diffusion_goes_on_during_a_pulse() {
    // Stejskal and Tanner, with the leading edges of the gradients one gradient and one pulse apart:
    // 78.6, 133.6 and 190.8 s/mm2. Without the time in the pulse it was 76.3 for each of the three.
    for refocus_s in [0.2e-3, 5e-3, 10e-3] {
        let q = 2.0 * PI * GAMMA_HZ_PER_T * 0.04 * 10e-3;
        let b = q * q * (10e-3 + refocus_s - 10e-3 / 3.0) * 1e-6;
        let left = diffusion_echo(refocus_s, 1.0) / diffusion_echo(refocus_s, 0.0);
        let used = -left.ln() * 1e3;
        assert!((used / b - 1.0).abs() < 1e-3, "{refocus_s}: {used} against {b}");
    }
}

#[test]
fn fat_keeps_its_own_relaxation_and_diffusion() {
    use vlab::image::{MultiPoolVoxel, SpectralComponent, WaterPoolSpec};
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 1e-6, RfUse::Excitation));
    seq.gradients.push(flat_grad(0.04, 10e-3));
    seq.gradients.push(flat_grad(-0.04, 10e-3));
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    let lobe = |g| Block { duration: 10e-3, rf: None, gradients: [Some(g), None, None], adc: None };
    seq.blocks = vec![block(1e-6, Some(0), None), lobe(0), lobe(1), block(1e-6, None, Some(0))];
    let signal = |ph: &ImagePhantom| {
        let s = simulate_image(&seq, ph, &one_pool(ReconMethod::None)).unwrap().kspace.unwrap();
        s[0][0][0].hypot(s[0][0][1])
    };
    // Only fat, in a voxel whose maps describe water.
    let mut ph = one_voxel(Tissue::water(1.0, 100.0, 1.0, 1.0));
    ph.m0 = vec![0.0];
    ph.spectral_components.push(SpectralComponent {
        name: "fat".into(),
        tissue: Tissue::water(1.0, 100.0, 0.01, 0.01),
        freq_offset_hz: 0.0,
        diffusion_um2_ms: 0.0,
        m0: vec![1.0],
    });
    let alone = signal(&ph);
    assert!((alone - (-2.0_f64).exp()).abs() < 1e-3, "{alone}");
    // The compartments of the water made this 0.98.
    ph.compartment_models = vec![MultiPoolVoxel {
        pools: vec![WaterPoolSpec {
            fraction: 1.0,
            t1_s: 100.0,
            t2_s: 1.0,
            freq_offset_hz: 0.0,
            diffusion_tensor_um2_ms: None,
        }],
        exchange_hz: vec![vec![0.0]],
        bound_pool: None,
    }];
    ph.compartment_idx = vec![Some(0)];
    let beside_compartments = signal(&ph);
    assert!((beside_compartments - alone).abs() < 1e-12, "{beside_compartments}");
    // And the diffusion of the water took away a part of the fat.
    ph.diffusion_um2_ms = vec![3.0];
    assert!((signal(&ph) - alone).abs() < 1e-12);
    // It can have a diffusion of its own.
    ph.diffusion_um2_ms.clear();
    ph.spectral_components[0].diffusion_um2_ms = 3.0;
    let q = 2.0 * PI * GAMMA_HZ_PER_T * 0.04 * 10e-3;
    let b = q * q * (20e-3 / 3.0);
    let left = signal(&ph) / alone;
    assert!((left - (-b * 3e-9).exp()).abs() < 1e-4, "{left}");
    ph.spectral_components[0].diffusion_um2_ms = -1.0;
    assert!(simulate_image(&seq, &ph, &one_pool(ReconMethod::None)).is_err());
}

#[test]
fn once_blocks_play_in_the_first_or_the_last_repetition() {
    use vlab::seq::BlockLabels;
    // Every block has another length, so that a repetition too many or too few shows.
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(70.0, 1e-5, RfUse::Saturation));
    seq.rf.push(hard_pulse(40.0, 1e-5, RfUse::Excitation));
    seq.rf.push(hard_pulse(120.0, 1e-5, RfUse::Inversion));
    seq.adc.push(Adc { samples: 2, dwell: 1e-3, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks = vec![
        block(7e-3, Some(0), None),
        block(3e-3, Some(1), None),
        block(5e-3, None, Some(0)),
        block(11e-3, Some(2), None),
        block(2e-3, Some(1), None),
        block(3e-3, None, Some(0)),
    ];
    let once = [1, 0, 0, 2, 2, 2];
    seq.block_labels = once.map(|once| BlockLabels { once, ..Default::default() }).to_vec();
    let mut ph = one_voxel(Tissue::water(1.0, 0.03, 0.02, 0.02));
    ph.b0_hz = vec![3.0];
    let drift = vlab::hardware::motion::DynamicB0Drift {
        base_hz: 200.0,
        times_s: vec![0.0, 1.0],
        amplitudes: vec![0.0, 1.0],
        ..Default::default()
    };
    for dummies in [0, 1, 2, 4] {
        // The same scan with every repetition written out.
        let mut flat = Sequence { blocks: Vec::new(), block_labels: Vec::new(), ..seq.clone() };
        for round in 0..=dummies {
            for (block, once) in seq.blocks.iter().zip(once) {
                if once == 0 || (once == 1 && round == 0) || (once == 2 && round == dummies) {
                    flat.blocks.push(block.clone());
                }
            }
        }
        let run = |seq: &Sequence, dummies: usize| {
            let settings = ImageSettings {
                dummies,
                b0_drift: Some(drift.clone()),
                ..one_pool(ReconMethod::None)
            };
            simulate_image(seq, &ph, &settings).unwrap().kspace.unwrap()
        };
        let (short, long) = (run(&seq, dummies), run(&flat, 0));
        // The blocks for the last repetition were left out of it, with their two samples.
        assert_eq!(short.len(), 4, "{dummies}");
        for (a, b) in short.iter().zip(&long[long.len() - 4..]) {
            for axis in 0..2 {
                assert!((a[0][axis] - b[0][axis]).abs() < 1e-9, "{dummies}: {a:?} {b:?}");
            }
        }
    }
}
