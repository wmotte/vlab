use super::*;
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::tissue::Tissue;

#[test]
fn pulse_budget_distinguishes_shared_maps_from_moving_spins_under_rf_gradients() {
    let t = Tissue::water(1.0, 1.2, 0.05, 0.03).pools;
    let rf = Rf { dt: 0.01, b1: vec![(3e-6, 0.0)] };
    let set = Settings { cycles: Some(3), diffusion: 1e-9, ..Settings::default() };
    assert_eq!(pulse_work(&t, &rf, false, &set), 0);
    let set = Settings { spread: Spread::Lorentz(5.0), ..set };
    assert_eq!(pulse_work(&t, &rf, false, &set), t.pulse_cost(&rf));
    assert!(pulse_work(&t, &rf, true, &set) >= 3 * t.parts(&rf));
    let set = Settings { cycles: Some(usize::MAX), ..set };
    assert_eq!(pulse_work(&t, &rf, true, &set), usize::MAX);
    assert_eq!(pulse_work(&t, &rf, false, &set), t.pulse_cost(&rf));
}

#[test]
fn walks_do_not_reuse_each_others_draws() {
    let mut states = std::collections::HashSet::new();
    for lattice in [Lattice::First, Lattice::Second, Lattice::Cross] {
        for spin in (0..64).step_by(LANES) {
            let mut walk = Walk::new(std::array::from_fn(|l| spin + l), lattice);
            for _ in 0..64 {
                assert!(walk.state.iter().all(|&state| states.insert(state)));
                walk.uniform();
            }
        }
    }
}

#[test]
fn partial_sums_keep_chunk_order_across_batches_and_threads() {
    let reads = 320;
    let chunks = batch(reads) + 7;
    let spins = chunks * CHUNK - 3;
    let run = |threads| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            sum_chunks(
                spins,
                reads,
                || (),
                |(), first, row| {
                    let i = first / CHUNK;
                    let x = [1e16, -1e16, 1.0][i % 3];
                    for sum in row {
                        sum[0] += x;
                        sum[1] += 1.0;
                    }
                    Ok(())
                },
            )
            .unwrap()
        })
    };
    let single = run(1);
    assert_eq!(single, run(4));
    assert!(single.iter().all(|v| v[1] == chunks as f64));
}

/// `run_model` takes `LANES` spins through every step side by side. Each lane must come out
/// as that spin does alone, to the last bit, in all three models.
#[test]
fn spins_side_by_side_equal_spins_alone() {
    fn check<M: Model>() {
        let pools = TwoPool {
            bound_fraction: 0.12,
            k_bound_to_water: 23.0,
            r1_water: 0.9,
            r1_bound: 1.0,
            t2_water: 0.07,
            t2_bound: 1.1e-5,
            bound_freq_offset_hz: 0.0,
        };
        let step = pools.stepper(3.7e-3);
        // Numbers without a pattern, the same on every run.
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut number = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut dense = || {
            let mut m = M::zero_map();
            M::as_mut_slice(&mut m).iter_mut().for_each(|v| *v = number());
            m
        };
        let first: [M::Map<f64>; LANES] = std::array::from_fn(|_| dense());
        let then: [M::Map<f64>; LANES] = std::array::from_fn(|_| dense());
        let angle: [f64; LANES] = std::array::from_fn(|_| 40.0 * number());

        let mut maps = M::spread_map(&M::IDENTITY);
        let mut after = M::spread_map(&M::IDENTITY);
        for l in 0..LANES {
            M::set_lane_map(&mut maps, l, &first[l]);
            M::set_lane_map(&mut after, l, &then[l]);
        }
        let turn_by = Lanes(angle).sin_cos_turns();
        M::turn_rows(&mut maps, turn_by);
        M::relax_rows(&step, &mut maps);
        M::put_after(&after, &mut maps);
        let mut state = M::apply(&maps, &M::spread_state(&M::REST));
        state = M::turn_state(state, turn_by);
        state = M::relax_state(&step, state);
        let water = M::water(M::apply(&after, &state));

        let bits = |m: &M::Map<f64>| M::as_slice(m).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for l in 0..LANES {
            let mut map = first[l];
            let turn_by = angle[l].sin_cos_turns();
            M::turn_rows(&mut map, turn_by);
            M::relax_rows(&step, &mut map);
            M::put_after(&then[l], &mut map);
            let mut alone = M::apply(&map, &M::REST);
            alone = M::turn_state(alone, turn_by);
            alone = M::relax_state(&step, alone);
            let alone = M::water(M::apply(&then[l], &alone));
            assert_eq!(bits(&M::lane_map(&maps, l)), bits(&map));
            assert_eq!(water.map(|v| v.0[l].to_bits()), alone.map(f64::to_bits));
        }
    }
    check::<OnePool>();
    check::<ReducedTwoPool>();
    check::<FullTwoPool>();
}

/// The largest lattices are only used where the smaller ones disagree, so they must not share
/// a blind spot with them or with each other: each alone leaves no spoiler of up to 40 cycles
/// along x, y and z in phase, nor any of up to 14 with the frequency axis.
#[test]
fn the_large_lattices_miss_no_spoiler() {
    let missed = |n: usize, step: [usize; 4], axes: usize, most: i64| {
        let range = || -most..=most;
        let mut k = vec![vec![]];
        for _ in 0..axes {
            k = k
                .into_iter()
                .flat_map(|v| range().map(move |c| [v.clone(), vec![c]].concat()))
                .collect();
        }
        k.into_iter().find(|v| {
            let sum: i64 = v.iter().zip(step).map(|(c, s)| c * s as i64).sum();
            v.iter().any(|&c| c != 0) && sum.rem_euclid(n as i64) == 0
        })
    };
    for spins in [131_072, 262_144, 1_048_576, 2_097_152, 4_194_304] {
        for lattice in [Lattice::First, Lattice::Second] {
            let n = places(spins, lattice);
            let step = steps(n, lattice);
            assert!(step.iter().all(|&s| (1..n).contains(&s)));
            assert_eq!(missed(n, step, 3, 40), None, "{n} places, x, y and z");
            assert_eq!(missed(n, step, 4, 14), None, "{n} places, with the frequency axis");
        }
    }
}

/// A Gaussian pulse of 12 ms and 0.2 degrees under a gradient that makes its slice 0.1 mm
/// thick (one standard deviation) in a region of 64 mm, placed between two nodes of the first
/// panels. Outside the slice such a weak pulse does nothing to one part in a million, so all
/// nodes agreed and the table left the slice out. It must equal the map worked out per spin.
#[test]
fn a_thin_slice_between_the_nodes_is_not_skipped() {
    const FLIP: f64 = 0.2; // degrees
    let (n, size, dt, samples) = (4096_usize, 0.064, 20e-6, 600_usize);
    let dur = samples as f64 * dt;
    let peak = FLIP / 360.0 / (GAMMA_HZ_PER_T * 1e-3 * (2.0 * PI).sqrt());
    let b1 = (0..samples)
        .map(|i| {
            let t = (i as f64 + 0.5) * dt - dur / 2.0;
            (peak * (-0.5 * (t / 1e-3).powi(2)).exp(), 0.0)
        })
        .collect();
    let rf = Rf { dt, b1 };
    let gradient = 1.0 / (2.0 * PI * 1e-3) / 1e-4; // Hz per metre
    // The first panels are 4 mm wide with nodes at 0, 0.59, 2, 3.41 and 4 mm.
    let centre = -size / 2.0 + 4.0e-3 * 8.0 + 1.29e-3;
    let offset = |u: f64| gradient * ((u - 0.5) * size - centre);
    let t = Tissue::water(1.0, 1.2, 0.05, 0.03).pools;
    let steps = PulseSteps::new(&t, &rf, &|_| 0.0);
    let map = |u: Lanes| OnePool::prepared_map(&steps, &rf, 1.0, |_| Lanes(u.0.map(offset)));
    let table = eval_1d::<OnePool>(
        tables::Grid { n, shift: 0.5, edge_bytes: 0 },
        t.pulse_cost(&rf),
        |u| 0.5 * offset(u) * dur,
        |u| offset(u) * dur,
        |_| 1.0,
        map,
    );
    let mut worst = 0.0_f64;
    let mut tipped = 0.0_f64;
    for k in 0..n {
        let got = &table.at(k);
        let exact = OnePool::lane_map(&map(Lanes::splat((k as f64 + 0.5) / n as f64)), 0);
        for (a, b) in OnePool::as_slice(got).iter().zip(OnePool::as_slice(&exact)) {
            worst = worst.max((a - b).abs());
        }
        tipped = tipped.max(exact[0][2].hypot(exact[1][2]));
    }
    assert!(tipped > 0.8 * FLIP.to_radians().sin(), "the slice is there: {tipped}");
    assert!(worst < 1e-5, "largest error of the table: {worst}");
}

/// The same thin slice, and a sinc as in a slab, from kept tables that serve both lattices
/// and four frequencies, two of them far enough to move the slice out of the voxel. Every
/// map must equal the one worked out for its own spin.
#[test]
fn kept_tables_equal_the_map_of_every_spin() {
    let (size, dt, samples) = (0.064, 20e-6, 600_usize);
    let dur = samples as f64 * dt;
    let peak = 0.2 / 360.0 / (GAMMA_HZ_PER_T * 1e-3 * (2.0 * PI).sqrt());
    let thin = (0..samples)
        .map(|i| {
            let t = (i as f64 + 0.5) * dt - dur / 2.0;
            (peak * (-0.5 * (t / 1e-3).powi(2)).exp(), 0.0)
        })
        .collect();
    let sinc = (0..3000)
        .map(|i| {
            let x = 6.0 * PI * ((i as f64 + 0.5) / 3000.0 - 0.5);
            (2e-6 * if x == 0.0 { 1.0 } else { x.sin() / x }, 0.0)
        })
        .collect();
    let pulses = [
        (Rf { dt, b1: thin }, 1.0 / (2.0 * PI * 1e-3) / 1e-4, -size / 2.0 + 0.03329),
        (Rf { dt: 1e-6, b1: sinc }, 1.3e6 * 64.0, 0.0),
    ];
    for tissue in [Tissue::water(1.0, 1.2, 0.05, 0.03).pools] {
        for (index, (rf, gradient, centre)) in pulses.iter().enumerate() {
            let kept = Kept::new();
            let steps = PulseSteps::new(&tissue, rf, &|_| 0.0);
            for (lattice, n) in [(Lattice::First, 4096_usize), (Lattice::Second, 4093)] {
                for shift in [0.0, 3.0, -2.0e3, 2.5e4] {
                    let off0 = -gradient * centre + shift;
                    let set = Settings { lattice, ..Settings::default() };
                    let table = kept_table::<OnePool>(
                        &steps,
                        &kept,
                        &set,
                        rf,
                        KeptAxis { pulse: index, g: *gradient, off0, carrier: 0.0, size, n },
                    );
                    let worst = (0..n)
                        .into_par_iter()
                        .map(|k| {
                            let got = &table.at(k);
                            let pos = ((k as f64 + 0.5) / n as f64 - 0.5) * size;
                            let exact =
                                OnePool::prepared_map(&steps, rf, 1.0, |_| off0 + gradient * pos);
                            OnePool::as_slice(got)
                                .iter()
                                .zip(OnePool::as_slice(&exact))
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max)
                        })
                        .reduce(|| 0.0_f64, f64::max);
                    assert!(worst < 1e-5, "pulse {index}, {lattice:?}, {shift} Hz: {worst}");
                }
            }
        }
    }
}

/// Many frequencies ask for the same cells at once. A thread that builds a cell holds its
/// lock; if it then waited for other threads, it would take up another frequency meanwhile
/// and could wait for its own lock for ever. In `vlab` that happened in one run out of ten, here in most.
#[test]
fn kept_tables_never_wait_for_themselves() {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // A sinc under the gradient of a slab, as in the test above but shorter.
        let b1 = (0..300)
            .map(|i| {
                let x = 6.0 * PI * ((i as f64 + 0.5) / 300.0 - 0.5);
                (2e-5 * x.sin() / x, 0.0)
            })
            .collect();
        let (rf, g, size) = (Rf { dt: 1e-6, b1 }, 1.3e7 * 64.0, 0.064);
        let steps = PulseSteps::new(&Tissue::water(1.0, 1.2, 0.05, 0.03).pools, &rf, &|_| 0.0);
        let set = Settings::default();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        pool.install(|| {
            for _ in 0..2000 {
                let kept = Kept::new();
                (0..32).into_par_iter().for_each(|i| {
                    let off0 = 10.0 * i as f64;
                    kept_table::<OnePool>(
                        &steps,
                        &kept,
                        &set,
                        &rf,
                        KeptAxis { pulse: 0, g, off0, carrier: 0.0, size, n: 4096 },
                    );
                });
            }
        });
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(std::time::Duration::from_secs(120))
        .expect("the threads wait for each other");
}
