use super::free::*;
use super::*;

#[test]
fn factor_cache_checks_colliding_wavevectors() {
    let mut cache = FactorCache::default();
    let mut out = [C64::ZERO; 2];
    // Swapping the weights of x and y gives two different bit keys with the same hash.
    let bits = 1.0_f64.to_bits();
    let a = [f64::from_bits(bits + 17), 1.0, 0.0];
    let b = [1.0, f64::from_bits(bits + 1), 0.0];
    for q in [a, b, a, a] {
        cache.factors(q, &mut out, |row| row.fill(C64::new(q[0], q[1])));
        assert_eq!(out, [C64::new(q[0], q[1]); 2]);
    }
    cache.factors(a, &mut out, |_| panic!("expected a cache hit"));
}

#[test]
fn groups_keep_the_exponential_lanes_when_one_pool_underflows() {
    let mut model = load_preset(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/compartments.csv")),
        "micro_gm",
        PresetOptions::default(),
    )
    .unwrap();
    let mut a = model.water[0].clone();
    a.diffusion = WaterPool::iso_diffusion(0.001);
    let b = WaterPool { diffusion: WaterPool::iso_diffusion(2.0), ..a.clone() };
    model.water = vec![a.clone(), b.clone(), b, a.clone(), a.clone(), a];
    let groups = PoolGroups::new([true; 3], &model).unwrap();
    assert_eq!(groups.original, [0, 1, 1, 0, 2, 2]);
    let seg = GradSeg { dt: 0.005, g0: [0.0; 3], g1: [0.0; 3], b0: (0.0, 0.0) };
    let run = |model: &VoxelModel, groups| {
        let mut walls = Walls::new(model);
        walls.prepare(&[seg.dt]);
        let voxel = [1e-3; 3];
        let mut step =
            FreeStep::new(std::slice::from_ref(&seg), model, &walls, 7.0, &voxel, (true, false));
        step.groups = groups;
        let q = [1e7, 0.0, 0.0];
        let mut factors = vec![C64::ZERO; model.water.len()];
        step.stationary_factors::<true>(q, &products(q), &mut factors);
        factors
    };
    let full = run(&model, None);
    assert!(full[0].norm() > 0.0 && full[1].norm() == 0.0);
    assert_eq!(groups.expand(&run(&groups.model, Some(&groups))), full);
}

#[test]
fn stationary_pools_match_the_general_free_step() {
    let mut model = load_preset(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/compartments.csv")),
        "micro_gm",
        PresetOptions::default(),
    )
    .unwrap();
    // One nonzero phase among zeros exercises the change back to resonance.
    model.water[1].freq_offset_hz = -23.0;
    model.water[2].inflow_rate = 0.1;
    let seg =
        GradSeg { dt: 0.003, g0: [0.002, -0.001, 0.0], g1: [-0.001, 0.0, 0.004], b0: (0.0, 0.0) };
    let voxel = [1e-3; 3];
    for _ in 0..2 {
        let mut walls = Walls::new(&model);
        walls.prepare(&[seg.dt]);
        for relaxes in [false, true] {
            let mut step = FreeStep::new(
                std::slice::from_ref(&seg),
                &model,
                &walls,
                0.0,
                &voxel,
                (relaxes, true),
            );
            assert_eq!(step.stationary.len(), model.water.len());
            let run = |step: &FreeStep| {
                let mut memo = Memo::new(step, SMALLEST);
                let mut cache = ExpCache::new();
                let mut aux = vec![0.0; walls.len];
                let mut f = vec![C64::new(0.25, -0.5); model.water.len()];
                let mut z = f.clone();
                for q in [[0.0; 3], [3.2e4, -1.5e4, 2.4e4], [3.2e4, -1.5e4, 2.4e4]] {
                    step.move_f(q, &mut f, &mut aux, &mut cache, &mut memo);
                    step.move_z(q, q == [0.0; 3], &mut z, &mut cache, &mut memo);
                }
                f.iter().chain(&z).map(|v| (v.re.to_bits(), v.im.to_bits())).collect::<Vec<_>>()
            };
            let expected = run(&step);
            step.stationary.clear();
            assert_eq!(expected, run(&step));
        }
        // Also exercise a final pool without a partner for the vector exponential.
        model.water.pop();
    }
}

fn model(name: &str) -> VoxelModel {
    load_preset(
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/compartments.csv")),
        name,
        PresetOptions::default(),
    )
    .unwrap()
}

/// Takes `rows` pathways, eight for each wavevector, through one free step. With `shuffled`
/// wavevectors the new keys come in no order at all.
fn after_step(model: &VoxelModel, threads: usize, recurs: bool, shuffled: bool) -> States {
    let (voxel, rows) = ([1e-3; 3], 6000);
    let mut walls = Walls::new(model);
    let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
    let mut states = States::new(model, &walls);
    for i in 0..rows {
        let wave = i / 8;
        let q = [wave as f64 * 40.0, 0.0, 25.0];
        let key = Key::from_state(q, (i % 8) as f64 * 1e-3, 0, &voxel);
        let q = if shuffled { [(wave * 389 % 750) as f64 * 40.0, 0.0, 25.0] } else { q };
        let value = C64::new(0.5, 0.01 * (i % 7) as f64);
        let (f, z) = (vec![value; c], vec![value.conj(); n]);
        states.push(
            (key, q, (i % 8) as f64 * 1e-3),
            &[],
            (i % 3 != 1).then_some(&f[..]),
            (i % 3 != 0).then_some(&z[..]),
        );
    }
    let mut scratch = Scratch::new(&states);
    scratch.recurs = recurs;
    let segs = [
        GradSeg { dt: 1e-3, g0: [0.0; 3], g1: [4e-3, 0.0, 1e-3], b0: (0.0, 0.0) },
        GradSeg { dt: 2e-3, g0: [4e-3, 0.0, 1e-3], g1: [1e-3, 0.0, -2e-3], b0: (0.0, 0.0) },
    ];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let cache = &mut ExpCache::new();
        apply_free(
            &mut states,
            &segs,
            FreeEnv { model, b0: 30.0, voxel: &voxel, relaxes: true },
            &mut walls,
            cache,
            &mut scratch,
        );
    });
    assert!(scratch.recurs, "eight pathways share each wavevector");
    states
}

#[test]
fn still_water_matches_individual_pathways() {
    let mut water = model("myelin_mt");
    water.water.truncate(1);
    water.bound.clear();
    water.water_exchange.clear();
    water.bound_exchange.clear();
    let pool = &mut water.water[0];
    pool.fraction = 1.0;
    pool.velocity = [0.0; 3];
    pool.diffusion = [[0.0; 3]; 3];
    pool.freq_offset_hz = -31.125;
    pool.inflow_rate = 0.1;
    water.validate().unwrap();
    for recurs in [true, false] {
        // At 6000 rows the parallel run goes through the general FreeStep.
        let fast = after_step(&water, 1, recurs, false);
        let full = after_step(&water, 4, recurs, false);
        assert_eq!(fast.keys, full.keys);
        assert_eq!(fast.q, full.q);
        assert_eq!(fast.tau_d, full.tau_d);
        assert_eq!(fast.has, full.has);
        for i in 0..full.len() {
            assert_eq!(fast.f(i), full.f(i));
            assert_eq!(fast.z(i), full.z(i));
        }
    }
}

/// A mirrored key takes its stored part from its partner. Turning every wavevector round makes
/// it the key that holds that part itself, so both have to give the same transverse part.
#[test]
fn mirrored_pathways_turn_like_the_ones_they_mirror() {
    for name in ["micro_gm", "bbb_gm", "myelin_mt"] {
        let model = model(name);
        let walls = Walls::new(&model);
        let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
        let number =
            |i: i64, j: usize| C64::new(0.3 + 0.1 * j as f64, 0.07 * i as f64 - 0.02 * j as f64);
        // Transverse, stored or both, with and without a partner. `turn` is 1 or -1.
        let start = |turn: i64| {
            let mut states = States::new(&model, &walls);
            for at in -4_i64..=4 {
                let i = at * turn;
                let f: Vec<C64> = (0..c).map(|j| number(i, j)).collect();
                let z: Vec<C64> = (0..n)
                    .map(|j| number(i.abs(), j))
                    .map(|v| if i == 0 { C64::new(v.re, 0.0) } else { v })
                    .map(|v| if turn < 0 { v.conj() } else { v })
                    .collect();
                let has_f = [-4, -3, -1, 0, 1, 3].contains(&i);
                let has_z = at >= 0 && i.abs() != 3;
                if has_f || has_z {
                    let row = (Key([at, 0, 0, 0, 0]), [at as f64, 0.0, 0.0], 0.0);
                    states.push(row, &[], has_f.then_some(&f[..]), has_z.then_some(&z[..]));
                }
            }
            states
        };
        let op = build_rf_op(
            &model,
            &Stretch::whole(&vlab_primitives::pulse::block(1e-3, 70.0), 0.0),
            0.9,
            17.0,
        )
        .unwrap();
        let [one, other] = [1, -1].map(|turn| {
            let mut states = start(turn);
            let scratch = &mut Scratch::new(&states);
            apply_rf(&mut states, &op, 0.4, scratch);
            states
        });
        assert_eq!(one.len(), 9);
        for i in 0..9 {
            let j = 8 - i;
            assert_eq!(one.keys[i], other.keys[j].neg());
            assert_eq!(one.has_z(i), i >= 4);
            for (a, b) in one.f(i).iter().zip(other.f(j)) {
                assert!(a.norm() > 1e-3 && a.sub(*b).norm() < 1e-14, "{name} {i}: {a:?} {b:?}");
            }
        }
    }
}

/// A faint pathway must not hand on what its gradients left over, whichever half it is in.
/// Otherwise that adds up in every cycle, and there is no steady state.
#[test]
fn the_strongest_of_a_pair_gives_both_their_wavevector() {
    let model = model("bbb_gm");
    let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
    let op = build_rf_op(
        &model,
        &Stretch::whole(&vlab_primitives::pulse::block(1e-3, 70.0), 0.0),
        1.0,
        0.0,
    )
    .unwrap();
    for (below, above, expected) in [(1.0, 1e-6, 2.01), (1e-6, 1.0, 2.02)] {
        let mut states = States::new(&model, &Walls::new(&model));
        let f = |size: f64| vec![C64::new(size, 0.0); c];
        states.push((Key([-2, 0, 0, 0, 0]), [-2.01, 0.0, 0.0], 0.0), &[], Some(&f(below)), None);
        states.push((Key::ZERO, [0.0; 3], 0.0), &[], None, Some(&vec![C64::ONE; n]));
        states.push((Key([2, 0, 0, 0, 0]), [2.02, 0.0, 0.0], 0.0), &[], Some(&f(above)), None);
        let scratch = &mut Scratch::new(&states);
        apply_rf(&mut states, &op, 0.0, scratch);
        assert_eq!(states.q, [[-expected, 0.0, 0.0], [0.0; 3], [expected, 0.0, 0.0]]);
    }
}

/// The bound on what was left out counts both pathways that a stored part stands for.
#[test]
fn a_stored_pathway_that_is_left_out_counts_twice() {
    let model = model("bbb_gm");
    let mut states = States::new(&model, &Walls::new(&model));
    let (c, n) = (model.water.len(), model.water.len() + model.bound.len());
    let rows = MAX_STATES as i64 + 2;
    for i in 0..rows {
        // The last one holds stored and the one before it transverse magnetisation.
        let size = if i < rows - 2 { 1.0 } else { 1e-3 };
        let (f, z) = (vec![C64::new(size, 0.0); c], vec![C64::new(size, 0.0); n]);
        let row = (Key([i, 0, 0, 0, 0]), [i as f64, 0.0, 0.0], 0.0);
        let stored = i == 0 || i == rows - 1;
        states.push(row, &[], (!stored).then_some(&f[..]), stored.then_some(&z[..]));
    }
    let lost = states.limit(None, MAX_STATES);
    assert_eq!(states.len(), MAX_STATES);
    assert!((lost - 1e-3 * (c + 2 * n) as f64).abs() < 1e-12, "{lost}");
}

/// Cuts between keys only work while the keys are in order. Otherwise all have to be sorted
/// together, and the outcome is still that of one thread.
#[test]
fn stretches_out_of_order_give_the_outcome_of_one_thread() {
    let model = model("micro_gm");
    for shuffled in [false, true] {
        let one = after_step(&model, 1, false, shuffled);
        let four = after_step(&model, 4, false, shuffled);
        assert!(one.len() > 6000 && one.keys.is_sorted());
        assert_eq!((&one.keys, &one.q, &one.tau_d), (&four.keys, &four.q, &four.tau_d));
        for i in 0..one.len() {
            assert_eq!((one.f(i), one.z(i), one.aux(i)), (four.f(i), four.z(i), four.aux(i)));
        }
    }
}

/// Sharing what pathways with one wavevector have in common only changes the rounding.
#[test]
fn shared_wavevectors_give_the_same_magnetisation() {
    for name in ["micro_gm", "myelin_mt", "cest_gm"] {
        let model = model(name);
        let own = after_step(&model, 1, false, false);
        let shared = after_step(&model, 1, true, false);
        assert_eq!(own.keys, shared.keys);
        for i in 0..own.len() {
            let pairs = own.f(i).iter().zip(shared.f(i)).chain(own.z(i).iter().zip(shared.z(i)));
            for (a, b) in pairs {
                assert!(a.sub(*b).norm() < 1e-12, "{name}: {a:?} {b:?}");
            }
        }
    }
}

#[test]
fn wavevectors_on_the_raster_add_up_in_any_order() {
    let voxel = [8e-4, 1e-3, 5e-3];
    let cycles = |q: Vec3| [0, 1, 2].map(|i| q[i] * voxel[i] / (2.0 * PI));
    let moves = [[812.3, -77.7, 1.1e4], [-3.3e4, 0.1, 5.5], [9.9e3, 123.456, -7e3]];
    let [a, b, c] = moves.map(|m| on_raster(m, &voxel));
    for (exact, near) in moves.iter().zip([a, b, c]) {
        let miss = cycles([0, 1, 2].map(|i| exact[i] - near[i]));
        assert!(miss.iter().all(|m| m.abs() <= 0.5e-13));
    }
    for i in 0..3 {
        let sum = a[i] + b[i] + c[i];
        assert_eq!(sum.to_bits(), (c[i] + a[i] + b[i]).to_bits());
        assert_eq!((sum - c[i] - b[i] - a[i]).to_bits(), 0);
    }
    assert_eq!(on_raster([-0.0; 3], &voxel).map(f64::to_bits), [0; 3]);
}

/// While a gradient changes the diffusion weighting, decay and exchange do not commute. Two pools
/// take that along up to the fourth order in the length of a step.
#[test]
fn exchange_within_a_gradient_matches_a_finely_cut_one() {
    let mut model = model("myelin_mt");
    assert_eq!(model.water.len(), 2);
    model.water[0].diffusion = WaterPool::iso_diffusion(0.2);
    model.water[0].velocity = [2e-3, 0.0, 0.0];
    model.water[1].diffusion = WaterPool::iso_diffusion(2.0);
    model.water_exchange[0].rate = 100.0;
    let walls = Walls::default();
    let voxel = [1e-3; 3];
    let run = |dt: f64, cuts: usize| {
        let g = |s: f64| [0.1 + 150.0 * s * dt, -50.0 * s * dt, 0.0];
        let segs: Vec<GradSeg> = (0..cuts)
            .map(|i| [i, i + 1].map(|k| k as f64 / cuts as f64))
            .map(|[a, b]| GradSeg { dt: dt / cuts as f64, g0: g(a), g1: g(b), b0: (0.0, 0.0) })
            .collect();
        let step = FreeStep::new(&segs, &model, &walls, 5.0, &voxel, (true, false));
        let mut f = [C64::new(0.25, -0.5), C64::new(0.5, 0.1)];
        let mut memo = Memo::new(&step, SMALLEST);
        step.move_f([3e5, 2e4, 0.0], &mut f, &mut [], &mut ExpCache::new(), &mut memo);
        f
    };
    let miss = |dt: f64| {
        let (whole, fine) = (run(dt, 1), run(dt, 100));
        whole.iter().zip(&fine).map(|(a, b)| a.sub(*b).norm()).fold(0.0, f64::max)
    };
    let (half, one) = (miss(0.5e-3), miss(1e-3));
    assert!(one < 1e-5, "{one:e}");
    // One step leaves the fifth power; without the correction it would be the third.
    assert!(one / half > 24.0, "{one:e} {half:e}");
}
