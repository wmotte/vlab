use super::*;
use states::FREE_BATCH;

#[test]
fn discarded_paths_decay_only_until_the_readout() {
    let mut model = preset("myelin_mt");
    for w in &mut model.water {
        w.t1 = 1.0;
        w.t2 = 0.1;
    }
    model.bound[0].r1 = 0.5;
    let mut loss = Omitted::new(&model);
    let step = GradSeg { dt: 1.0, g0: [0.0; 3], g1: [0.0; 3], b0: (0.0, 0.0) };
    loss.current = 1.0;
    loss.free(&[step, step]);
    loss.sample();
    loss.free(&[step]);
    loss.sample();
    loss.current += 1.0;
    assert!((loss.at_read - (-1.0_f64).exp()).abs() < 1e-14);
    loss.at_read = 0.0;
    loss.sample();
    assert!((loss.at_read - (1.0 + (-1.5_f64).exp())).abs() < 1e-14);

    model.bound[0].r1 = 0.0;
    let mut loss = Omitted::new(&model);
    loss.current = 1.0;
    loss.free(&[step]);
    assert_eq!(loss.current, 1.0);

    model.bound[0].r1 = 2.0;
    model.water[0].t2 = 4.0;
    assert_eq!(Omitted::new(&model).rate, 0.25);
}

#[test]
fn a_tensor_with_a_negative_direction_is_refused() {
    let mut model = preset("myelin_mt");
    for axis in [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.3, -0.5, 0.8]] {
        model.water[0].diffusion = WaterPool::aniso_diffusion(1.7, 0.0, axis);
        model.validate().unwrap();
    }
    model.water[0].diffusion = [[1e-9, 2e-9, 0.0], [2e-9, 1e-9, 0.0], [0.0, 0.0, 1e-9]];
    assert!(model.validate().unwrap_err().contains("semidefinite"));
    // Every pair of directions is fine here, but the three together are not.
    let (d, off) = (1e-9, -0.6e-9);
    model.water[0].diffusion = [[d, off, off], [off, d, off], [off, off, d]];
    assert!(model.validate().unwrap_err().contains("semidefinite"));
}

#[test]
fn a_fine_rf_grid_respects_peak_angle_and_actual_piece_count() {
    let pulse = vlab_primitives::pulse::block(1e-3, 1440.0);
    let (pieces, enough) = Stretch::whole(&pulse, 0.0).cut_strong(1.25);
    assert!(enough);
    let mut total = 0.0;
    for piece in pieces {
        let t = piece.rf.duration();
        let (x, y) = piece.rf.b1[0];
        assert!(t <= STRONG_TIME && 1.25 * GAMMA * x.hypot(y) * t <= STRONG_ANGLE);
        total += t;
    }
    assert!((total - pulse.duration()).abs() < 1e-14);
    // 2048 requested pieces round to 2049 if only one sample fits in each.
    let odd = Rf { b1: vec![(1e-6, 0.0); MOST_PARTS + 1], dt: 1e-6 };
    let (pieces, enough) = Stretch::whole(&odd, 0.0).split(MOST_PARTS as f64);
    assert!(!enough && pieces.len() == 1);
}

/// For any length of the pulse each part has its middle on the shared raster, no sample is lost,
/// and an adiabatic pulse stays off this coarse grid.
#[test]
fn parts_for_t2_prime_lie_on_the_shared_raster() {
    let step = 1e-3;
    for ms in [2.1, 3.0, 4.7, 5.0, 11.3, 20.0] {
        let rf = vlab_primitives::pulse::block(ms * 1e-3, 90.0);
        let parts = cut_for_t2_prime(&Stretch::whole(&rf, 0.0), 1.0, 50.0, step).unwrap();
        let mut begin = -rf.duration() / 2.0;
        for (place, part) in &parts {
            let middle = begin + part.rf.duration() / 2.0;
            assert!((place / step - (place / step).round()).abs() < 1e-9);
            assert!((middle - place).abs() < step / 8.0, "{ms} ms: {middle} {place}");
            begin += part.rf.duration();
        }
        assert!((begin - rf.duration() / 2.0).abs() < 1e-9);
    }
    let strong = Rf { dt: 1e-5, b1: vec![(15e-6, 0.0); 1000] };
    assert!(cut_for_t2_prime(&Stretch::whole(&strong, 0.0), 1.0, 50.0, step).is_none());
}

#[test]
fn cut_lorentz_pulse_accounts_for_the_bound_magnetisation_it_uses() {
    let mut model = preset("myelin_mt");
    model.bound_exchange.clear();
    model.bound[0].r1 = 0.0;
    model.bound[0].t2 = 70e-6;
    model.bound[0].lineshape = Lineshape::Lorentz;
    let mut worst = 0.0_f64;
    for sweep in [0.0, 1.0] {
        let b1 = (0..100)
            .map(|j| {
                let phase = sweep * 1.3 * (2.0 * PI * (j as f64 + 0.5) / 100.0).sin();
                (15e-6 * phase.cos(), 15e-6 * phase.sin())
            })
            .collect();
        let rf = Rf { dt: 10e-6, b1 };
        for hz in [-200.0, 0.0, 200.0] {
            let single = || Stretch::whole(&rf, 0.0).for_bound(&model, &mut Default::default());
            let remaining = |part: &Stretch| {
                let op = build_rf_op(&model, part, 1.0, hz).unwrap();
                assert_eq!(op.offset.last().unwrap().re, 0.0);
                op.columns.last().unwrap().re
            };
            let expected = remaining(&single());
            for width in [2, 5, 10, 25] {
                let (pieces, resolved) = single().split_every(1, width);
                assert!(resolved);
                let actual: f64 = pieces.iter().map(remaining).product();
                let error = (actual - expected).abs();
                println!(
                    "sweep={sweep} Hz={hz} us={} whole={expected:.16e} cut={actual:.16e} error={error:.12e}",
                    width * 10
                );
                worst = worst.max(error);
            }
        }
    }
    assert!(worst <= 0.0005, "largest Mz discrepancy: {worst}");
}

#[test]
fn losing_the_longitudinal_reference_stops_a_cut_lorentz_pulse() {
    let mut model = preset("myelin_mt");
    model.bound[0].t2 = 1e-3;
    model.bound[0].lineshape = Lineshape::Lorentz;
    let rf = Rf { dt: 10e-6, b1: vec![(20e-6, 0.0); 100] };
    let single = Stretch::whole(&rf, 0.0).for_bound(&model, &mut Default::default());
    assert!(build_rf_op(&model, &single, 1.0, 0.0).is_ok());
    let (pieces, _) = single.split_every(1, 50);
    let err = build_rf_op(&model, &pieces[1], 1.0, 0.0).err().unwrap();
    assert_eq!(err.kind, Kind::Unsettled);
}

/// Cut into single samples, a pulse no longer shows its own frequency. The bound pool has to
/// absorb it at that frequency all the same, so all parts together do what the pulse did.
#[test]
fn the_parts_of_a_pulse_keep_its_frequency() {
    let water = WaterPool {
        name: "water".into(),
        fraction: 1.0,
        t1: 1.0,
        t2: 0.08,
        t2star: 0.08,
        freq_offset_hz: 0.0,
        diffusion: [[0.0; 3]; 3],
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    };
    let model = VoxelModel {
        name: "bound".into(),
        m0: 1.0,
        water: vec![water],
        bound: vec![BoundPool {
            name: "bound".into(),
            pool_ratio: 0.1,
            r1: 1.0,
            t2: 1e-5,
            lineshape: Lineshape::SuperLorentz,
            freq_offset_hz: 0.0,
            ..BoundPool::default()
        }],
        water_exchange: vec![],
        bound_exchange: vec![],
    };
    let shape: Vec<_> = (0..500)
        .map(|i| {
            let turn = 2.0 * PI * 3000.0 * i as f64 * 1e-5;
            (8e-6 * turn.cos(), 8e-6 * turn.sin())
        })
        .collect();
    let rf = Rf { dt: 1e-5, b1: shape };
    let pulse = Stretch::whole(&rf, 0.0);
    let bound_z =
        |part: &Stretch| build_rf_op(&model, part, 1.0, 0.0).unwrap().columns.last().unwrap().re;
    let whole = bound_z(&pulse);
    let (parts, resolved) = cut_pulse(pulse, 1.0, 3e3, 1.0);
    assert!(resolved && parts.len() > 100, "{}", parts.len());
    let cut: f64 = parts.iter().map(bound_z).product();
    assert!(whole < 0.9 && (cut - whole).abs() < 1e-9, "{cut} {whole}");
}

/// The series against the sums that define the exponential, far below and above the norm
/// where squaring starts, for each size with its own code and one without.
#[test]
fn exponential_equals_a_long_series() {
    for n in 2..=8 {
        for size in [1e-9, 0.01, 0.24, 0.26, 3.0] {
            let at = |i: usize| ((i * 7919 + 13 * n) % 101) as f64 / 101.0 - 0.5;
            let a: Vec<C64> =
                (0..n * n).map(|i| C64::new(at(i), at(i + 50)).scale(size / n as f64)).collect();
            let mut term: Vec<C64> =
                (0..n * n).map(|i| if i % (n + 1) == 0 { C64::ONE } else { C64::ZERO }).collect();
            let mut sum = term.clone();
            for k in 1..60 {
                term = matmul_complex(&term, &a, n);
                term.iter_mut().for_each(|t| *t = t.scale(1.0 / k as f64));
                sum.iter_mut().zip(&term).for_each(|(s, t)| *s = s.add(*t));
            }
            let worst = expm_complex(&a, n)
                .iter()
                .zip(&sum)
                .map(|(x, y)| x.sub(*y).norm())
                .fold(0.0, f64::max);
            assert!(worst < 1e-14, "n = {n}, size {size}: {worst:e}");
        }
    }
}

/// The closed form for two pools against scaling and squaring: in the series, in both ranges
/// beyond it, with equal eigenvalues, and where the plain exponential would overflow.
#[test]
fn two_pools_match_scaling_and_squaring() {
    let mut worst = 0.0_f64;
    for turn in [0.0, 1e-7, 0.02, 0.3, 4.0, 40.0] {
        for apart in [-30.0, -1.0, -0.9, -0.03, -1e-4, 0.0, 1e-9, 0.01, 0.5, 6.0] {
            for exchange in [0.0, 1e-6, 0.02, 0.4, 5.0] {
                let (up, down) = (C64::new(exchange, 0.0), C64::new(0.2 * exchange, 0.0));
                let a = C64::new(-0.3 - up.re - f64::max(apart, 0.0), turn);
                let d = C64::new(-0.3 - down.re + f64::min(apart, 0.0), -0.4 * turn);
                let m = [a, down, up, d];
                let mut plain = [C64::ZERO; 4];
                expm_small::<2, 2>(&m, &mut plain);
                // Squaring doubles the rounding of `plain` once for each factor two in size.
                let size: f64 = 1.0 + m.iter().map(|v| v.norm()).sum::<f64>();
                for (x, y) in expm_complex(&m, 2).iter().zip(&plain) {
                    worst = worst.max(x.sub(*y).norm() / size);
                }
            }
        }
    }
    assert!(worst < 1e-15, "{worst:e}");
    let fast = expm_complex(
        &[C64::new(-2000.0, 0.0), C64::new(1.0, 0.0), C64::new(1.0, 0.0), C64::ZERO],
        2,
    );
    assert!((fast[3].re - (0.0005_f64).exp()).abs() < 1e-6 && fast[0].norm() < 1e-6);
}

#[test]
fn exp_cache_gives_the_same_bits_and_lets_go_when_little_comes_back() {
    let matrix = |x: f64| {
        let mut a = vec![C64::new(0.1, 0.0); 9];
        (a[0], a[4], a[8]) = (C64::new(-x, 0.3), C64::new(-0.5, -x), C64::new(-0.2, 0.0));
        a[1] = C64::new(0.2, 0.0);
        a
    };
    let bits = |m: &[C64]| m.iter().map(|v| (v.re.to_bits(), v.im.to_bits())).collect::<Vec<_>>();
    let check = |cache: &mut ExpCache, a: &[C64]| {
        let value = cache.expm(&[a[0], a[4], a[8]], 1.0, Evolution::Transverse, |m| {
            m.copy_from_slice(a);
        });
        let e = expm_complex(a, 3);
        let columns: Vec<C64> = (0..9).map(|i| e[i % 3 * 3 + i / 3]).collect();
        assert_eq!(bits(&value), bits(&columns));
    };
    let mut cache = ExpCache::new();
    for _ in 0..3 {
        for i in 0..10 {
            let a = matrix(0.01 * i as f64);
            check(&mut cache, &a);
        }
    }
    assert_eq!((cache.asked, cache.found, cache.values.len()), (30, 20, 10));
    // Every matrix new: after the trial the cache holds nothing and still answers right.
    let mut cache = ExpCache::new();
    for i in 0..EXP_CACHE_TRIAL + 10 {
        let a = matrix(1e-6 * i as f64);
        check(&mut cache, &a);
    }
    assert!(cache.off && cache.values.is_empty() && cache.known.is_empty());
}

#[test]
fn equal_diagonals_can_have_different_exchange() {
    let diag = [C64::new(-1.0, 0.0); 3];
    let mut cache = ExpCache::new();
    for _ in 0..2 {
        for (kind, dt, x) in [
            (Evolution::Transverse, 0.1, 0.2),
            (Evolution::Transverse, 0.2, 0.4),
            (Evolution::Longitudinal, 0.1, 0.3),
        ] {
            let mut m = [C64::ZERO; 9];
            (m[0], m[1], m[4], m[8]) = (diag[0], C64::new(x, 0.0), diag[1], diag[2]);
            let got = cache.expm(&diag, dt, kind, |a| a[1] = m[1]);
            let e = expm_complex(&m, 3);
            assert_eq!(&*got, &(0..9).map(|i| e[i % 3 * 3 + i / 3]).collect::<Vec<_>>()[..]);
        }
    }
    assert_eq!(cache.found, 3);
}

pub(super) fn preset(name: &str) -> VoxelModel {
    load_preset(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/compartments.csv")),
        name,
        PresetOptions::default(),
    )
    .unwrap()
}

#[test]
fn only_restricted_pools_get_room_for_a_second_pass() {
    assert_eq!(refined_limit(&preset("myelin_mt")), MAX_STATES);
    let mut model = preset("micro_gm");
    assert_eq!(refined_limit(&model), 4 * MAX_STATES);
    let wall = model.water.iter().find_map(|p| p.restriction).unwrap();
    for w in &mut model.water {
        w.restriction = Some(wall);
    }
    assert!(refined_limit(&model) < 4 * MAX_STATES);
    model.water.extend_from_within(..);
    assert_eq!(refined_limit(&model), MAX_STATES);
}

#[test]
fn a_restart_solves_the_whole_equilibrium_again() {
    let text = include_str!("../../../tests/seq/one_set_in_a_dip.seq");
    let seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
    let model = preset("micro_gm");
    let experiment = Experiment::new(&seq).unwrap();
    let p = experiment.prepare(&model, 0.93).unwrap();
    let set = Settings { b1: 0.93, ..Settings::default() };
    assert!(p.integrate(set, 1, true).unwrap().is_none());
    let full = p.with_limits(set, MAX_STATES, MAX_STATES).unwrap();
    let restarted = p.with_limits(set, 1, MAX_STATES).unwrap();
    assert_eq!(full.cycles_run, restarted.cycles_run);
    assert_eq!(full.compartments, restarted.compartments);
    assert_eq!(full.longitudinal, restarted.longitudinal);
    assert_eq!(full.wall_reach, restarted.wall_reach);
    assert_eq!(full.warnings, restarted.warnings);
    // A bad fixed-cycle estimate must stay flagged, even if the second pass is accurate.
    let fixed = Settings { cycles: Some(1), ..set };
    let bad = p.with_limits(fixed, 1, MAX_STATES).unwrap();
    assert!(bad.warnings.iter().any(|w| w.contains("state limit")));
}

#[test]
fn a_reference_must_account_for_every_pool_and_its_own_residual() {
    let text = include_str!("../../../tests/seq/one_set_in_a_dip.seq");
    let seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
    let model = preset("myelin_mt");
    let set = Settings { cycles: Some(1), ..Settings::default() };
    let out = simulate(&seq, &model, &set).unwrap();
    let peak = out.total[0].0.hypot(out.total[0].1);
    assert!(peak > 0.0);
    let budget = MOST_LOST * peak;
    let check = |reference: &Estimate| {
        let mut first = Estimate { output: out.clone(), missing: 2.0 * budget };
        first.compare(reference, model.m0);
        first
    };
    let mut fine = Estimate { output: out.clone(), missing: 0.75 * budget };
    fine.output.wall_reach = 3.0;
    let accepted = check(&fine);
    assert!(!accepted.uncertain());
    assert_eq!(accepted.output.wall_reach, 3.0);
    fine.output.compartments[0][0].0 += 0.15 * budget;
    fine.output.compartments[1][0].0 -= 0.15 * budget;
    assert!(check(&fine).uncertain());
    fine.output = out.clone();
    fine.output.bound_mz[0][0] += 0.3 * budget / model.m0;
    assert!(check(&fine).uncertain());
    fine.output = out.clone();
    fine.output.longitudinal[0][0] += 0.3 * budget / model.m0;
    assert!(check(&fine).uncertain());
}

#[test]
fn short_trains_reuse_only_their_own_free_steps() {
    let text = include_str!("../../../tests/seq/one_set_in_a_dip.seq");
    let seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
    let experiment = Experiment::new(&seq).unwrap();
    for name in ["bbb_gm", "myelin_mt", "glymphatic"] {
        let model = preset(name);
        let mut prepared = experiment.prepare(&model, 0.93).unwrap();
        let empty = Walls::default();
        let plan = repeated_steps(&prepared.single().timeline, &model, &empty, 31.25);
        assert!(plan.iter().any(Option::is_some));
        let run = |p: &Prepared<'_>| [-31.25, 77.0].map(|b0| p.at(b0, Some(4), true).unwrap());
        let cached = run(&prepared);
        // Empty delays need no work, but take this train past the storage limit.
        prepared.single_mut().timeline.ops.resize_with(129, || StepOp::Free(vec![]));
        assert!(repeated_steps(&prepared.single().timeline, &model, &empty, 31.25).is_empty());
        for (fast, full) in cached.into_iter().zip(run(&prepared)) {
            assert_eq!(fast.total, full.total);
            assert_eq!(fast.compartments, full.compartments);
            assert_eq!(fast.longitudinal, full.longitudinal);
            assert_eq!(fast.bound_mz, full.bound_mz);
            assert_eq!(fast.warnings, full.warnings);
        }
    }
}

/// Dephasing so slow that no strong pulse needs the line followed frequency by frequency.
fn slow_t2_prime(model: &mut VoxelModel) {
    for w in &mut model.water {
        w.t2star = 1.0 / (1.0 / w.t2 + 0.2);
    }
}

#[test]
fn dropping_unused_axes_preserves_every_pool() {
    let mut model = preset("micro_gm");
    slow_t2_prime(&mut model);
    let text = include_str!("../../../tests/seq/one_set_in_a_dip.seq");
    let mut seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
    for axes in [[true; 3], [true, false, true], [false, true, false], [false; 3]] {
        let original = seq.blocks.clone();
        for block in &mut seq.blocks {
            for (g, active) in block.gradients.iter_mut().zip(axes) {
                if !active {
                    *g = None;
                }
            }
        }
        let experiment = Experiment::new(&seq).unwrap();
        let mut prepared = experiment.prepare(&model, 0.93).unwrap();
        if axes == [true, false, true] {
            assert_eq!(prepared.single().groups.as_ref().unwrap().model.water.len(), 12);
        }
        let got = prepared.at(-31.25, Some(3), false).unwrap();
        prepared.single_mut().groups = None;
        prepared.single_mut().gradient_axes = [true; 3];
        let full = prepared.at(-31.25, Some(3), false).unwrap();
        assert_eq!(got.compartments, full.compartments);
        assert_eq!(got.longitudinal, full.longitudinal);
        assert_eq!(got.total, full.total);
        assert_eq!(got.wall_reach, full.wall_reach);
        assert_eq!(got.warnings, full.warnings);
        seq.blocks = original;
    }
}

#[test]
fn compact_sphere_and_tilted_cylinder_keep_the_original_memory_keys() {
    let mut model = preset("micro_gm");
    let sphere = model.water.iter().find_map(|w| w.restriction).unwrap();
    model.water[0].restriction = Some(sphere);
    model.water[1].restriction =
        Some(Restriction { shape: Shape::Cylinder, axis: [1.0, -2.0, 3.0], ..sphere });
    let run = |mut walls: Walls| {
        let dt = 0.003;
        walls.prepare(&[dt]);
        let mut aux = vec![0.0; walls.len];
        let mut loss = vec![0.0; model.water.len()];
        let mut hashes = Vec::new();
        for rate in [[9e6, 0.0, -4e6], [0.0; 3], [-3e6, 0.0, 6e6]] {
            let step = walls.step(rate, [0.0; 3], dt);
            walls.advance(&step, &mut aux, &mut loss);
            hashes.push(walls.hash(&aux));
        }
        assert_ne!(hashes[0], 0);
        (hashes, loss)
    };
    let compact = Walls::with_axes(&model, [true, false, true]);
    let full = Walls::new(&model);
    assert!(compact.len < full.len);
    assert_eq!(run(compact), run(full));
}

#[test]
fn joined_wall_steps_do_what_the_steps_do_one_by_one() {
    let mut model = preset("micro_gm");
    let sphere = model.water.iter().find_map(|w| w.restriction).unwrap();
    model.water[0].restriction =
        Some(Restriction { shape: Shape::Cylinder, axis: [1.0, -2.0, 3.0], ..sphere });
    let times = [0.003, 0.0002, 0.02, 0.001];
    let slopes = [[0.0; 3], [2e10, 0.0, -1e10], [0.0; 3], [-3e9, 1e9, 0.0]];
    let rates = [[9e6, 0.0, -4e6], [1e6, 2e6, 0.0], [0.0; 3], [-3e6, 0.0, 6e6]];
    let mut walls = Walls::new(&model);
    walls.prepare(&times);
    let steps = || (0..4).map(|i| walls.step(rates[i], slopes[i], times[i]));
    let start: Vec<f64> = (0..walls.len).map(|i| 3e3 * (i as f64).sin()).collect();
    let (mut one, mut all) = (start.clone(), start);
    let mut losses = [vec![0.0; model.water.len()], vec![0.0; model.water.len()]];
    steps().for_each(|step| {
        walls.advance(&step, &mut one, &mut losses[0]);
    });
    assert!(walls.advance(&Walls::chain(steps()), &mut all, &mut losses[1]));
    let [apart, joined] = losses;
    assert!(apart.iter().any(|v| *v > 1e-3));
    for (a, b) in apart.iter().zip(&joined).chain(one.iter().zip(&all)) {
        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} {b}");
    }
}

#[test]
fn diffusion_must_be_nonnegative_in_oblique_directions() {
    let mut model = preset("myelin_mt");
    // Rank-one diffusion is valid, including roundoff in the zero eigenvalues.
    model.water[0].diffusion = WaterPool::aniso_diffusion(2.0, 0.0, [1.0, -2.0, 3.0]);
    model.validate().unwrap();
    // All 2x2 principal minors are positive, but the determinant is negative.
    model.water[0].diffusion = [[1e-9, 9e-10, 9e-10], [9e-10, 1e-9, -9e-10], [9e-10, -9e-10, 1e-9]];
    assert!(model.validate().unwrap_err().contains("positive semidefinite"));
}

fn same_rows(a: &States, b: &States) {
    assert_eq!(a.keys, b.keys);
    assert_eq!((&a.q, &a.tau_d), (&b.q, &b.tau_d));
    for i in 0..a.len() {
        assert_eq!(a.f(i), b.f(i));
        assert_eq!(a.z(i), b.z(i));
        assert_eq!(a.aux(i), b.aux(i));
    }
}

#[test]
fn split_paths_store_only_the_component_they_carry() {
    for name in ["myelin_mt", "micro_gm"] {
        check_split_paths(preset(name));
    }
}

fn check_split_paths(model: VoxelModel) {
    let mut walls = Walls::new(&model);
    let voxel = [1e-3; 3];
    let c = model.water.len();
    let n = c + model.bound.len();
    let (ones, stored_ones) = (vec![C64::ONE; c], vec![C64::ONE; n]);
    let uniform = (Key::ZERO, [0.0; 3], 0.0);
    let still = [GradSeg { dt: 1e-3, g0: [0.0; 3], g1: [0.0; 3], b0: (0.0, 0.0) }];
    let mut free = |states: &mut States| {
        let (cache, scratch) = (&mut ExpCache::new(), &mut Scratch::new(states));
        apply_free(
            states,
            &still,
            FreeEnv { model: &model, b0: 0.0, voxel: &voxel, relaxes: true },
            &mut walls,
            cache,
            scratch,
        );
    };
    let empty = States::new(&model, &Walls::new(&model));
    let mut states = empty.clone();
    states.push(uniform, &[], Some(&ones), Some(&stored_ones));
    free(&mut states);
    assert_eq!(states.len(), 2);
    assert!(states.keys[0] == Key::ZERO && states.has_z(0) && !states.has_f(0));
    assert!(states.has_f(1) && !states.has_z(1));

    // A later pulse must see the same inputs as with explicit zeros.
    let mut full = empty.clone();
    for i in 0..2 {
        let row = (states.keys[i], states.q[i], states.tau_d[i]);
        full.push(row, states.aux(i), Some(states.f(i)), Some(states.z(i)));
    }
    let op = build_rf_op(
        &model,
        &Stretch::whole(&vlab_primitives::pulse::block(1e-3, 70.0), 0.0),
        0.9,
        17.0,
    )
    .unwrap();
    let mut sparse = states.clone();
    apply_rf(&mut sparse, &op, 0.4, &mut Scratch::new(&states));
    apply_rf(&mut full, &op, 0.4, &mut Scratch::new(&states));
    same_rows(&sparse, &full);

    // If pathways meet, neither may lose a component. This one comes back to where the
    // stored magnetisation waits.
    let mut meeting = empty.clone();
    meeting.push((Key([0, 0, 0, -1000, 0]), [0.0; 3], -1e-3), &[], Some(&ones), None);
    meeting.push(uniform, &[], None, Some(&stored_ones));
    free(&mut meeting);
    assert_eq!(meeting.keys, [Key::ZERO]);
    assert_eq!(meeting.f(0), states.f(1));
    assert_eq!(meeting.z(0), states.z(0));

    // A nearly refocused path sorts before uniform Z. Both land in the zero bin,
    // but the residual wavevector and dephasing time must not move the origin.
    let mut near = empty.clone();
    let q = [0.01, 0.0, 0.0];
    let tau = -1e-3 + 0.2e-6;
    near.push((Key::from_state(q, tau, 0, &voxel), q, tau), &[], Some(&ones), None);
    near.push(uniform, &[], None, Some(&stored_ones));
    free(&mut near);
    assert_eq!(near.keys, [Key::ZERO]);
    assert_eq!(near.q, [[0.0; 3]]);
    assert_eq!(near.tau_d, [0.0]);
    assert!(near.f(0).iter().any(|v| v.norm() > 0.0));
    assert_eq!(near.z(0), states.z(0));
}

/// The file samples a block pulse away from the centre frequency thousands of times. In its own
/// frame it is one sample, which must saturate both lines as the separate samples do.
#[test]
fn a_shifted_block_pulse_is_one_sample() {
    let (carrier, dt, n) = (3000.0, 5e-6, 2000);
    let turn = |i: usize| (2.0 * PI * carrier * (i as f64 + 0.5) * dt).sin_cos();
    let b1 = (0..n).map(turn).map(|(s, c)| (6e-6 * c, 6e-6 * s)).collect();
    let rf = Rf { dt, b1 };
    let short = Stretch::whole(&rf, carrier);
    assert_eq!((short.rf.b1.len(), short.freq.as_slice()), (1, [carrier].as_slice()));
    let block = Rf { dt, b1: vec![short.rf.b1[0]; n] };
    let long = Stretch::alone(block, rf.instantaneous_freq(), carrier);
    for lineshape in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        let mut model = preset("myelin_mt");
        model.bound[0].lineshape = lineshape;
        let (a, b) = (
            rf::dense_rf(&model, &short, 0.9, 40.0).unwrap(),
            rf::dense_rf(&model, &long, 0.9, 40.0).unwrap(),
        );
        for (x, y) in a.columns.iter().chain(&a.offset).zip(b.columns.iter().chain(&b.offset)) {
            assert!((x.re - y.re).hypot(x.im - y.im) < 2e-5, "{lineshape:?}: {x:?} {y:?}");
        }
    }
}

#[test]
fn large_rf_step_is_independent_of_thread_count() {
    for name in ["micro_gm", "myelin_mt", "bbb_gm"] {
        let model = preset(name);
        let walls = Walls::new(&model);
        let pulse = Stretch::whole(&vlab_primitives::pulse::block(1e-3, 70.0), 0.0);
        let op = build_rf_op(&model, &pulse, 0.9, 17.0).unwrap();
        let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
        let voxel = [1e-3; 3];
        let mut states = States::new(&model, &walls);
        // Including the partners gives more than one share of output rows.
        for i in 0..600 {
            let q = [i as f64 * 7.0, 0.0, 0.0];
            let (mut f, mut z) = (vec![C64::ZERO; c], vec![C64::ZERO; n]);
            if i % 2 == 0 {
                f[i % c] = C64::new(0.5, 0.25);
            } else {
                z[i % c] = C64::ONE;
            }
            states.push((Key::from_state(q, 0.0, 0, &voxel), q, 0.0), &[], Some(&f), Some(&z));
        }
        let run = |threads, op: &RfOp| {
            let mut states = states.clone();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut scratch = Scratch::new(&states);
            pool.install(|| apply_rf(&mut states, op, 0.4, &mut scratch));
            states
        };
        let single = run(1, &op);
        assert!(single.len() >= 600);
        same_rows(&single, &run(4, &op));
        // The short way for pools that turn by themselves gives the same bits.
        assert_eq!(op.alone.is_some(), name == "micro_gm");
        let mut full = rf::dense_rf(&model, &pulse, 0.9, 17.0).unwrap();
        full.alone = None;
        same_rows(&single, &run(4, &full));
    }
}

/// One thread asks the cache of exponentials itself. Several threads take the pathways in
/// batches and only read it. Both must give the same pathways to the last bit, and leave a
/// cache that knows the same exponentials.
#[test]
fn large_free_step_is_independent_of_thread_count() {
    let mut model = preset("micro_gm");
    for exchanges in [false, true] {
        if exchanges {
            model.water_exchange = vec![WaterExchange { from: 0, to: 1, rate: 5.0 }];
        }
        let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
        let voxel = [1e-3; 3];
        let segs = [
            GradSeg { dt: 2e-3, g0: [0.0; 3], g1: [0.0; 3], b0: (0.0, 0.0) },
            GradSeg { dt: 3.5e-3, g0: [0.0, 0.0, 4e-3], g1: [2e-3, 0.0, 4e-3], b0: (0.0, 0.0) },
        ];
        let run = |threads| {
            let mut walls = Walls::new(&model);
            let mut cache = ExpCache::new();
            let mut rows = BTreeMap::new();
            // More than one batch, and a last one too small to share out. Eight pathways have
            // each wavevector, so they ask for the same exponentials within a batch.
            for i in 0..FREE_BATCH + 300 {
                let q = [(i / 8 % 23) as f64 * 40.0, 0.0, (i / 184) as f64 * 25.0];
                let tau_d = (i % 8) as f64 * 1e-3;
                let (mut f, mut z) = (vec![C64::ZERO; c], vec![C64::ZERO; n]);
                if i % 3 != 1 {
                    f[i % c] = C64::new(0.5, 0.25);
                }
                if i % 3 != 0 {
                    z[i % c] = C64::ONE;
                }
                rows.insert(Key::from_state(q, tau_d, 0, &voxel), (q, tau_d, f, z));
            }
            assert_eq!(rows.len(), FREE_BATCH + 300);
            let mut states = States::new(&model, &walls);
            for (key, (q, tau_d, f, z)) in rows {
                states.push((key, q, tau_d), &[], Some(&f), Some(&z));
            }
            let mut scratch = Scratch::new(&states);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                for relaxes in [true, false] {
                    let (cache, scratch) = (&mut cache, &mut scratch);
                    apply_free(
                        &mut states,
                        &segs,
                        FreeEnv { model: &model, b0: 30.0, voxel: &voxel, relaxes },
                        &mut walls,
                        cache,
                        scratch,
                    );
                }
            });
            (states, cache.asked, cache.known.len())
        };
        let (single, asked, known) = run(1);
        let (parallel, asked_by_four, known_by_four) = run(4);
        assert!(single.len() > FREE_BATCH && (known > 500) == exchanges);
        assert_eq!((asked, known), (asked_by_four, known_by_four));
        same_rows(&single, &parallel);
    }
}

#[test]
fn sphere_axes_average_like_the_whole_sphere() {
    // The mean of cos^(2k) over a sphere is 1 / (2k + 1). Sixteen weighted axes must give
    // that for every direction up to the eighth power, and no longer at the tenth.
    let axes = sphere_axes();
    let total: f64 = axes.iter().map(|a| a.1).sum();
    assert!((total - 1.0).abs() < 1e-14);
    let mut worst_tenth = 0.0_f64;
    for n in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.3, -0.5, 0.81], [0.7, 0.7, 0.14]] {
        let norm = dot3(n, n).sqrt();
        for k in 1..=5 {
            let mean: f64 = axes.iter().map(|(u, w)| w * (dot3(*u, n) / norm).powi(2 * k)).sum();
            let exact = 1.0 / (2 * k + 1) as f64;
            if k <= 4 {
                assert!((mean - exact).abs() < 1e-14, "power {}: {mean} vs {exact}", 2 * k);
            } else {
                worst_tenth = worst_tenth.max((mean - exact).abs());
            }
        }
    }
    assert!(worst_tenth > 1e-6, "sixteen axes cannot be exact at the tenth power");
}

#[test]
fn wall_modes_start_at_the_known_zeros() {
    // First zeros of the derivative of j1 (sphere) and of J1 (cylinder), from tables.
    let (sphere, weight) = wall_modes(Shape::Sphere);
    assert!((sphere[0].sqrt() - 2.081_575_978).abs() < 1e-8);
    assert!((sphere[1].sqrt() - 5.940_369_990).abs() < 1e-8);
    let (cylinder, disc) = wall_modes(Shape::Cylinder);
    assert!((cylinder[0].sqrt() - 1.841_183_781).abs() < 1e-8);
    assert!((cylinder[1].sqrt() - 5.331_442_774).abs() < 1e-8);
    assert!(bessel_j(0, 2.404_825_557_695_773).abs() < 1e-14);
    assert!((bessel_j(1, 1.0) - 0.440_050_585_744_933_5).abs() < 1e-14);
    // The term that stands for all the others is small, and faster than the ones kept.
    for (rate, share) in [(sphere, weight), (cylinder, disc)] {
        assert!(share[WALL_OWN] > 0.0 && share[WALL_OWN] < 1e-4);
        assert!(rate[WALL_OWN] > rate[WALL_OWN - 1]);
        assert!(share[0] / share.iter().sum::<f64>() > 0.98);
    }
}

#[test]
fn fading_matches_plain_integration() {
    // One wall term over one straight piece of gradient, against 200 000 midpoint steps.
    let (kappa, t) = (130.0, 7e-3);
    let (a0, u0, u1) = (0.4, -1.3, 950.0);
    for scale in [1e-3, 0.3, 1.0, 40.0] {
        let kappa = kappa * scale;
        let steps = 200_000;
        let h = t / steps as f64;
        let (mut a, mut integral) = (a0, 0.0);
        for i in 0..steps {
            let u = u0 + u1 * (i as f64 + 0.5) * h;
            // Exact step of a' = u - kappa a for constant u, then the midpoint of u * a.
            let decay = (-kappa * h).exp();
            let next = a * decay + u * (1.0 - decay) / kappa;
            integral += u * 0.5 * (a + next) * h;
            a = next;
        }
        let k = Fading::new(kappa * t);
        let end = a0 * k.decay + u0 * t * k.f1 + u1 * t * t * k.f2;
        let closed = a0 * u0 * t * k.f1
            + a0 * u1 * t * t * k.m1
            + u0 * u0 * t * t * k.f2
            + u0 * u1 * t.powi(3) * (k.h1 + k.f3)
            + u1 * u1 * t.powi(4) * k.h2;
        assert!((end - a).abs() < 1e-9 * a.abs().max(1.0), "x={}: {end} vs {a}", kappa * t);
        assert!(
            (closed - integral).abs() < 1e-8 * integral.abs().max(1e-3),
            "x={}: {closed} vs {integral}",
            kappa * t
        );
    }
    // Series and closed form meet where the code switches.
    let (below, above) = (Fading::new(0.5 - 1e-9), Fading::new(0.5 + 1e-9));
    for (x, y) in [
        (below.f1, above.f1),
        (below.f2, above.f2),
        (below.f3, above.f3),
        (below.m1, above.m1),
        (below.h1, above.h1),
        (below.h2, above.h2),
    ] {
        assert!((x - y).abs() < 1e-8, "{x} vs {y}");
    }
}

/// Two pathways that each hold too little to count do count if they share their wavevector.
#[test]
fn reach_does_not_depend_on_how_pathways_are_split() {
    let model = preset("micro_gm");
    let walls = Walls::new(&model);
    let pool = model.water.iter().position(|w| w.restriction.is_some()).unwrap();
    let radius = model.water[pool].restriction.unwrap().radius;
    let reach = |rows: &[(i64, i64, f64)]| {
        let mut states = States::new(&model, &walls);
        for &(wave, memory, share) in rows {
            let f = vec![C64::new(0.0, share * model.water[pool].fraction); model.water.len()];
            let row = (Key([wave, 0, 0, 0, memory]), [wave as f64 / radius, 0.0, 0.0], 0.0);
            states.push(row, &[], Some(&f), None);
        }
        walls.reach(&states, &model)
    };
    assert_eq!(reach(&[(1, 0, 1.2e-3), (2, 0, 0.6e-3)]), 1.0);
    assert_eq!(reach(&[(1, 0, 1.2e-3), (2, 0, 0.6e-3), (2, 5, 0.6e-3)]), 2.0);
    assert_eq!(reach(&[(1, 0, 1.2e-3), (2, 0, 0.6e-3), (2, 5, -0.6e-3)]), 1.0);
}

/// Pathways that count as one lose nearly the same signal, whatever gradient follows.
#[test]
fn memories_with_one_key_give_nearly_the_same_loss() {
    for shape in [Shape::Sphere, Shape::Cylinder] {
        let mut model = preset("micro_gm");
        let wall = model.water.iter_mut().find_map(|w| w.restriction.as_mut()).unwrap();
        (wall.shape, wall.axis) = (shape, [1.0, -2.0, 3.0]);
        let mut walls = Walls::new(&model);
        walls.prepare(&[2e-3]);
        let radius = model.water.iter().find_map(|w| w.restriction.as_ref()).unwrap().radius;
        let slope = [2e8, -1e8, 1.5e8];
        let step = walls.step(slope, [0.0; 3], 2e-3);
        let reach = dot3(slope, slope).sqrt() * 2e-3 * radius;
        let loss = |aux: &[f64]| {
            let mut lost = vec![0.0; model.water.len()];
            walls.advance(&step, &mut aux.to_vec(), &mut lost);
            lost.iter().sum::<f64>()
        };
        let start = vec![0.0; walls.len];
        for slot in 0..walls.len {
            // The largest shift that still gives the same key.
            let (mut same, mut other) = (0.0, 1.0 / radius * 1e6);
            for _ in 0..80 {
                let half = 0.5 * (same + other);
                let mut aux = start.clone();
                aux[slot] = half;
                if walls.hash(&aux) == 0 { same = half } else { other = half }
            }
            let mut aux = start.clone();
            aux[slot] = same;
            let change = (loss(&aux) - loss(&start)).abs();
            assert!(same > 0.0 && change < 1.3e-3 * reach, "{shape:?} {slot}: {change:e}");
        }
    }
}

#[test]
fn memory_of_the_partner_pathway_gets_the_opposite_key() {
    let pool = WaterPool {
        name: "cell".into(),
        fraction: 1.0,
        t1: 1.0,
        t2: 0.1,
        t2star: 0.1,
        freq_offset_hz: 0.0,
        diffusion: [[0.0; 3]; 3],
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: Some(Restriction {
            shape: Shape::Sphere,
            radius: 8e-6,
            diffusivity: 3e-9,
            axis: z_axis(),
        }),
    };
    let model = VoxelModel {
        name: "cell".into(),
        m0: 1.0,
        water: vec![pool],
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };
    let mut walls = Walls::new(&model);
    let mut aux = vec![0.0; walls.len];
    assert_eq!(walls.hash(&aux), 0);
    let mut lost = [0.0];
    walls.prepare(&[4e-3]);
    let step = walls.step([3e7, -1e7, 2e6], [0.0, 4e9, 0.0], 4e-3);
    assert!(walls.advance(&step, &mut aux, &mut lost));
    assert!(lost[0] > 0.0);
    let key = Key::from_state([1e3, 0.0, -2e3], 4e-3, walls.hash(&aux), &[1e-3; 3]);
    let flipped: Vec<f64> = aux.iter().map(|a| -a).collect();
    let partner = Key::from_state([-1e3, 0.0, 2e3], -4e-3, walls.hash(&flipped), &[1e-3; 3]);
    assert_ne!(key.0[4], 0);
    assert_eq!(key.neg(), partner);
}

/// Independent reference scaling-and-squaring complex matrix exponential (degree 24).
fn expm_complex_ref(a: &[C64], n: usize) -> Vec<C64> {
    let nn = n * n;
    let mut norm = 0.0_f64;
    for i in 0..n {
        let row: f64 = (0..n).map(|j| a[i * n + j].norm()).sum();
        norm = norm.max(row);
    }
    let s = if norm > 0.25 { (norm / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    let inv = 0.5_f64.powi((s / 2) as i32);
    let rest = 0.5_f64.powi((s - s / 2) as i32);
    let scaled: Vec<C64> = a.iter().map(|v| v.scale(inv).scale(rest)).collect();
    let mut acc = scaled.clone();
    let mut term = scaled.clone();
    for k in 2..=24 {
        term = matmul_complex(&term, &scaled, n);
        let f = 1.0 / k as f64;
        for (d, t) in acc.iter_mut().zip(&mut term) {
            *t = t.scale(f);
            *d = d.add(*t);
        }
    }
    for _ in 0..s {
        let sq = matmul_complex(&acc, &acc, n);
        for (d, q) in acc.iter_mut().zip(&sq) {
            *d = d.scale(2.0).add(*q);
        }
    }
    for i in 0..n {
        acc[i * n + i].re += 1.0;
    }
    assert_eq!(acc.len(), nn);
    acc
}

#[test]
fn expm_large_matches_reference_on_real_uniform_phase_and_general_complex() {
    let n = 17;
    // Star-graph generator mimicking `nexi_gm` with both fast (-80) and very slow (-1e-5) rates.
    let mut real_a = vec![0.0; n * n];
    let last = n - 1;
    for i in 0..last {
        let diag = if i == 0 { -1e-5 } else { -0.5 - 5.0 * (i as f64) };
        real_a[i * n + i] = diag - 1.2;
        real_a[last * n + i] = 1.2;
        real_a[i * n + last] = 0.08;
        real_a[last * n + last] -= 0.08;
    }
    real_a[last * n + last] -= 2.5;

    // 1. Purely real (phi0 == 0) via uniform-phase fast path.
    let c_real: Vec<C64> = real_a.iter().map(|&re| C64::new(re, 0.0)).collect();
    let got_real = expm_complex(&c_real, n);
    let ref_real = expm_complex_ref(&c_real, n);
    let err_real =
        got_real.iter().zip(&ref_real).map(|(x, y)| x.sub(*y).norm()).fold(0.0_f64, f64::max);
    assert!(err_real < 1e-13, "real n=17 error {err_real:e}");

    // 2. Uniform-phase `R + i * phi0 * I` (e.g. `nexi_gm` at non-zero B0).
    let phi0 = 1.73;
    let mut c_uni = c_real.clone();
    for i in 0..n {
        c_uni[i * n + i].im = phi0;
    }
    let got_uni = expm_complex(&c_uni, n);
    let ref_uni = expm_complex_ref(&c_uni, n);
    let err_uni =
        got_uni.iter().zip(&ref_uni).map(|(x, y)| x.sub(*y).norm()).fold(0.0_f64, f64::max);
    assert!(err_uni < 1e-13, "uniform-phase n=17 error {err_uni:e}");

    // 3. General non-uniform complex matrix (distinct frequency offsets per pool).
    let mut c_gen = c_real;
    for i in 0..n {
        c_gen[i * n + i].im = -3.0 + 0.4 * (i as f64);
    }
    let got_gen = expm_complex(&c_gen, n);
    let ref_gen = expm_complex_ref(&c_gen, n);
    let err_gen =
        got_gen.iter().zip(&ref_gen).map(|(x, y)| x.sub(*y).norm()).fold(0.0_f64, f64::max);
    assert!(err_gen < 1e-12, "general complex n=17 error {err_gen:e}");
}

#[test]
fn independent_component_split_matches_monolithic_exact() {
    let nexi = preset("nexi_gm");
    let sandix = preset("sandix_gm");
    let micro = preset("micro_gm");
    let glymph = preset("glymphatic");

    assert_eq!(split_independent(&nexi).unwrap().len(), 192);
    assert_eq!(split_independent(&sandix).unwrap().len(), 193);
    assert!(split_independent(&micro).is_none());
    assert!(split_independent(&glymph).is_none());

    // Compact multi-component model (2 local exchanging pairs + 1 impermeable spherical soma)
    // to cross-check split + deduplicated `Prepared` against monolithic `SinglePrepared`.
    let mut small = VoxelModel {
        name: "small_sandix".into(),
        m0: 0.81,
        water: vec![
            nexi.water[0].clone(),
            nexi.water[1].clone(),
            nexi.water[2].clone(),
            nexi.water[3].clone(),
            sandix.water.last().unwrap().clone(),
        ],
        bound: vec![],
        water_exchange: vec![
            WaterExchange { from: 0, to: 1, rate: nexi.water_exchange[0].rate },
            WaterExchange { from: 2, to: 3, rate: nexi.water_exchange[0].rate },
        ],
        bound_exchange: vec![],
    };
    let sum_f: f64 = small.water.iter().map(|w| w.fraction).sum();
    for w in &mut small.water {
        w.fraction /= sum_f;
    }
    slow_t2_prime(&mut small);

    let text = include_str!("../../../tests/seq/one_set_in_a_dip.seq");
    let seq = vlab_pulseq::seq::parse(text, 7.0).unwrap();
    let program = Program::new(&seq).unwrap();
    let axes = std::array::from_fn(|i| seq.blocks.iter().any(|b| b.gradients[i].is_some()));

    let split_out = Experiment::new(&seq)
        .unwrap()
        .prepare(&small, 0.93)
        .unwrap()
        .at(18.0, Some(2), true)
        .unwrap();
    let mono_out = SinglePrepared::new(&seq, &program, &small, 0.93, &[], axes)
        .unwrap()
        .at(&small, 18.0, Some(2), true)
        .unwrap();
    for (a, b) in split_out.total.iter().zip(&mono_out.total) {
        assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-10, "total: {a:?} vs {b:?}");
    }
    for (ca, cb) in split_out.compartments.iter().zip(&mono_out.compartments) {
        for (a, b) in ca.iter().zip(cb) {
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-10, "comp: {a:?} vs {b:?}");
        }
    }
    for (la, lb) in split_out.longitudinal.iter().zip(&mono_out.longitudinal) {
        for (a, b) in la.iter().zip(lb) {
            assert!((a - b).abs() < 1e-10, "mz: {a} vs {b}");
        }
    }
    assert!((split_out.wall_reach - mono_out.wall_reach).abs() < 1e-12);
}

#[test]
fn the_fibre_field_is_the_mean_of_the_hollow_cylinder() {
    // Average Table 1 of Wharton & Bowtell over the sheath, point by point.
    let (g, iso, aniso, shift) = (0.8_f64, -17.9, -35.8, 3.0);
    for along in [0.0, 0.3, 1.0_f64] {
        let across = 1.0 - along;
        let (mut sum, mut area) = (0.0, 0.0);
        for i in 0..2000 {
            let r = g + (1.0 - g) * (i as f64 + 0.5) / 2000.0;
            for j in 0..16 {
                let h = (std::f64::consts::TAU * j as f64 / 16.0).cos();
                let u = (g / r).powi(2);
                let f = shift
                    + iso * 0.5 * (along - 1.0 / 3.0 - across * h * u)
                    + aniso
                        * (across * (-5.0 / 12.0 - h * (1.0 + u) / 8.0 - 0.75 * r.ln())
                            - along / 6.0);
                sum += f * r;
                area += r;
            }
        }
        let [sheath, axon] = fibre_frequencies(g, along, iso, aniso, shift);
        assert!((sheath - sum / area).abs() < 1e-5, "{sheath} {}", sum / area);
        assert!((axon - aniso * 0.75 * across * (1.0 / g).ln()).abs() < 1e-12);
    }
}

#[test]
fn a_fibre_across_the_field_shifts_its_myelin_water_most() {
    let rows = load_preset_rows(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/compartments.csv"
    )))
    .unwrap();
    let build = |axis| {
        let opts = PresetOptions { axis, ..PresetOptions::default() };
        preset_from_rows(&rows, "myelin_fibre", opts).unwrap()
    };
    let gap = |m: &VoxelModel| m.water[0].freq_offset_hz - m.water[1].freq_offset_hz;
    let (along, across) = (build([0.0, 0.0, 1.0]), build([1.0, 0.0, 0.0]));
    along.validate().unwrap();
    assert!((gap(&along) - 2.98).abs() < 0.05, "{}", gap(&along));
    assert!((gap(&across) - 24.1).abs() < 0.1, "{}", gap(&across));
    assert_eq!(gap(&across), gap(&build([0.0, -2.0, 0.0])));
    // The water and the exchange add up to those of `myelin_mt`.
    let whole = preset("myelin_mt");
    let total = |m: &VoxelModel| m.water.iter().map(|w| w.fraction).sum::<f64>();
    let rate = |m: &VoxelModel| m.water_exchange.iter().map(|e| e.rate).sum::<f64>();
    assert!((total(&along) - total(&whole)).abs() < 1e-12);
    assert!((rate(&along) - rate(&whole)).abs() < 1e-12);
    // An impossible sheath is refused.
    let mut bad = rows.clone();
    bad.iter_mut()
        .find(|r| r.preset == "myelin_fibre" && r.parameter == "g_ratio")
        .unwrap()
        .value = 1.0;
    assert!(preset_from_rows(&bad, "myelin_fibre", PresetOptions::default()).is_err());
}

/// Equal stick directions share one trajectory while the gradients cannot tell them apart. The
/// average over the T2' line gave the shared pools room for all of them: `micro_gm` panicked on every
/// sequence with a long inversion ('source slice length (12) does not match ... (18)').
#[test]
fn equal_directions_and_a_long_inversion_give_the_average_over_every_pool_and_offset() {
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse};
    let mut seq =
        vlab_pulseq::seq::parse(include_str!("../../../tests/seq/one_set_in_a_dip.seq"), 7.0)
            .unwrap();
    (seq.blocks, seq.rf, seq.gradients, seq.adc) = (vec![], vec![], vec![], vec![]);
    seq.block_labels.clear();
    seq.b0_offsets.clear();
    // One and a half turns in 10 ms, as strong as an adiabatic inversion and long next to T2'.
    for (samples, degrees) in [(500, 540.0), (10, 30.0)] {
        let b1 = f64::to_radians(degrees) / (GAMMA * samples as f64 * 20e-6);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: 20e-6, b1: vec![(b1, 0.0); samples] },
            center: None,
            freq: 0.0,
            use_: if samples == 500 { RfUse::Inversion } else { RfUse::Excitation },
        });
    }
    // Spoilers along one axis, strong enough for the sticks along it to lose signal.
    seq.gradients = vec![vec![(0.0, 0.03), (8e-3, 0.03)], vec![(0.0, -0.02), (2e-3, -0.02)]];
    seq.adc = vec![Adc { samples: 1, dwell: 1e-6, delay: 1.5e-3, freq: 0.0, phase: 0.0 }];
    let block = |duration, rf, z, adc| Block { duration, rf, gradients: [None, None, z], adc };
    seq.blocks = vec![
        block(10e-3, Some(0), None, None),
        block(8e-3, None, Some(0), None),
        block(0.6, None, None, None),
        block(0.2e-3, Some(1), None, None),
        block(2e-3, None, None, Some(0)),
        block(2e-3, None, Some(1), None),
        block(0.1, None, None, None),
    ];
    let model = preset("micro_gm");
    let experiment = Experiment::new(&seq).unwrap();
    let ready = experiment.prepare(&model, 1.0).unwrap();
    assert!(ready.single().spread.is_some(), "the inversion must follow the T2' line");
    assert!(
        PoolGroups::new([false, false, true], &model).is_some(),
        "the gradients must leave equal directions"
    );
    let got = ready.at(5.0, Some(2), true).unwrap();

    // Every pool alone, so without groups. All of them add up to the voxel.
    let alone = |water: &WaterPool, t2star: f64| {
        let mut one = model.clone();
        one.m0 = model.m0 * water.fraction;
        one.water = vec![WaterPool { fraction: 1.0, t2star, ..water.clone() }];
        one
    };
    let mut total = (0.0, 0.0);
    for (water, there) in model.water.iter().zip(&got.compartments) {
        let one = alone(water, water.t2star);
        let own = experiment.prepare(&one, 1.0).unwrap().at(5.0, Some(2), true).unwrap().total[0];
        let off = (there[0].0 - own.0).hypot(there[0].1 - own.1);
        assert!(off < 1e-9, "{}: {there:?} and {own:?}", water.name);
        total = (total.0 + own.0, total.1 + own.1);
    }
    let off = (got.total[0].0 - total.0).hypot(got.total[0].1 - total.1);
    assert!(off < 1e-9 && total.0.hypot(total.1) > 0.05 * model.m0, "{total:?}");

    // The average itself against a plain sum over single offsets, for the free water around the
    // sticks. With q = v - sin(2 pi v) / 2 pi the tails get enough places.
    let i = model.water.iter().position(|w| w.name.contains("extracellular")).unwrap();
    let water = &model.water[i];
    let one = alone(water, water.t2);
    let prepared = experiment.prepare(&one, 1.0).unwrap();
    assert!(prepared.single().spread.is_none() && prepared.single().groups.is_none());
    let mut own = (0.0, 0.0);
    let count = 500;
    for k in 0..count {
        let turn = 2.0 * PI * (f64::from(k) + 0.5) / f64::from(count);
        let place = (0.5 * (turn - turn.sin()) - 0.5 * PI).tan();
        let hz = water.r2_prime() / (2.0 * PI) * place;
        let share = (1.0 - turn.cos()) / f64::from(count);
        let (re, im) = prepared.at(5.0 + hz, Some(2), true).unwrap().total[0];
        own = (own.0 + share * re, own.1 + share * im);
    }
    let there = got.compartments[i][0];
    let off = (there.0 - own.0).hypot(there.1 - own.1);
    assert!(off < 5e-5, "{there:?} and {own:?}");
}
