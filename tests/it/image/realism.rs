//! Fibres, prescan, breathing and drift against closed forms and plain numerical integrals.
use super::*;
use vlab::{
    hardware::motion::DynamicB0Drift,
    image::{
        Breathing, Bundle, ContinuousFmriSpec, Fibres, FmriSpec, PhysioNoise, Prescan, Realism,
        SliceOrder, dipole_field_hz, simulate_4d_fmri, simulate_4d_fmri_continuous,
    },
};

const FOV: f64 = 0.2;

fn block(dims: [usize; 3], tissue: Tissue) -> ImagePhantom {
    let n = dims.iter().product();
    ImagePhantom {
        dims,
        fov_m: [FOV; 3],
        tissues: vec![tissue],
        m0: vec![1.0; n],
        tissue_idx: vec![0; n],
        ..Default::default()
    }
}

/// A pulse, then one sample `te` later, without gradients.
fn fid(te: f64) -> Sequence {
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: te - 5e-6, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 10e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: te + 1e-3, rf: None, gradients: [None; 3], adc: Some(0) });
    seq
}

fn sample(seq: &Sequence, p: &ImagePhantom, s: &ImageSettings) -> [f64; 2] {
    let s = ImageSettings { recon: ReconMethod::None, one_pool: true, ..s.clone() };
    simulate_image(seq, p, &s).unwrap().kspace.unwrap()[0][0]
}

fn size([a, b]: [f64; 2]) -> f64 {
    a.hypot(b)
}

/// Turns that a positive field added to `a` since `b`. The received phase runs the other way, which
/// `the_sign_is_that_of_a_static_field` ties to `b0_hz`.
fn turns(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]) / (2.0 * PI)
}

/// Phase counts from here (s): a square pulse of 90 degrees and duration `d` leaves the phase of
/// `2 d / pi` of free precession.
const START: f64 = 10e-6 * (1.0 - 2.0 / PI);

#[test]
fn the_sign_is_that_of_a_static_field() {
    let mut p = block([1, 1, 1], Tissue::water(1.0, 5.0, 3.0, 3.0));
    let still = sample(&fid(0.1), &p, &ImageSettings::default());
    p.b0_hz = vec![2.0];
    let turn = turns(sample(&fid(0.1), &p, &ImageSettings::default()), still);
    assert!((turn - 2.0 * (0.10001 - START)).abs() < 1e-7, "{turn}");
}

fn place(p: &ImagePhantom, i: usize) -> [f64; 3] {
    let [nx, ny, _] = p.dims;
    p.voxel_center_m(i % nx, i / nx % ny, i / (nx * ny))
}

#[test]
fn defaults_are_the_measured_values_in_the_table() {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/data/living_tissue.csv"))
            .unwrap();
    let value = |name: &str| -> f64 {
        let row = text.lines().find(|l| l.starts_with(&format!("{name},"))).unwrap();
        row.split(',').nth(2).unwrap().parse().unwrap()
    };
    let f: Fibres = serde_json::from_str(r#"{"direction": []}"#).unwrap();
    assert_eq!(f.r2_hz, value("white_matter,r2_orientation"));
    assert_eq!(f.r2star_hz, value("white_matter,r2star_orientation"));
    let b = Breathing::default();
    assert_eq!(b.field_swing_hz, value("breathing,field_swing"));
    assert_eq!(b.rate_per_min, value("breathing,rate"));
    assert_eq!(b.field_slope, value("breathing,field_slope"));
}

#[test]
fn fibres_across_the_field_decay_faster_and_the_mean_stays() {
    let mut white = Tissue::water(0.7, 1.2, 0.046, 0.0268);
    white.pools.t2_water = 0.046;
    let mut p = block([4, 1, 1], white);
    // Along, across, at 45 degrees (sin^4 = 1/4), and no fibres.
    let direction = vec![[0.0, 0.0, -2.0], [3.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0; 3]];
    let fibres = Some(Fibres { direction, r2_hz: 1.1, r2star_hz: 7.2, ..Default::default() });
    let mut s = ImageSettings::default();
    let report = Realism { fibres, ..Default::default() }.apply(&mut p, &mut s).unwrap();
    assert_eq!(report.fibre_voxels, 3);
    let mean = 1.25 / 3.0;
    assert!((report.fibre_mean_sin4.unwrap() - mean).abs() < 1e-15);
    for (i, sin4) in [(0, 0.0), (1, 1.0), (2, 0.25), (3, mean)] {
        let t = p.tissues[p.tissue_idx[i]];
        assert!((1.0 / t.t2 - 1.0 / 0.046 - 1.1 * (sin4 - mean)).abs() < 1e-9, "voxel {i}");
        assert!((1.0 / t.t2star - 1.0 / 0.0268 - 7.2 * (sin4 - mean)).abs() < 1e-9);
        assert!((t.t2 - t.pools.t2_water).abs() < 1e-15);
    }
    assert!(s.b0_drift.is_none());
}

#[test]
fn fibre_angle_reaches_the_simulated_signal() {
    let te = 0.03;
    let signal = |d: [f64; 3]| {
        let mut p = block([2, 1, 1], Tissue::water(1.0, 1.2, 0.05, 0.05));
        let fibres = Some(Fibres {
            direction: vec![d, [0.0, 0.0, 1.0]],
            r2_hz: 5.0,
            r2star_hz: 5.0,
            ..Default::default()
        });
        let mut s = ImageSettings::default();
        Realism { fibres, ..Default::default() }.apply(&mut p, &mut s).unwrap();
        p.m0[1] = 0.0;
        size(sample(&fid(te), &p, &s))
    };
    // The mean of both voxels stays: across the field R2 is 2.5 above it, along the field at it.
    // The echo time counts from the middle of the pulse of 10 us.
    let got = (signal([1.0, 0.0, 0.0]) / signal([0.0, 0.0, 1.0])).ln();
    assert!((got + 2.5 * (te + 5e-6)).abs() < 3e-5, "{got}");
}

#[test]
fn free_decay_across_the_field_follows_r2star() {
    let te = 0.02;
    let white = Tissue::water(1.0, 1.3, 0.046, 0.0268);
    let signal = |d: [f64; 3]| {
        let mut p = block([2, 1, 1], white);
        let fibres = Some(Fibres {
            direction: vec![d, [0.0, 0.0, 1.0]],
            r2_hz: 1.1,
            r2star_hz: 7.2,
            ..Default::default()
        });
        let mut s = ImageSettings { sub_voxels: [4, 4, 4], ..Default::default() };
        Realism { fibres, ..Default::default() }.apply(&mut p, &mut s).unwrap();
        p.m0[1] = 0.0;
        size(sample(&fid(te), &p, &s))
    };
    let got = (signal([1.0, 0.0, 0.0]) / signal([0.0, 0.0, 1.0])).ln();
    // Across the field R2* is 3.6 above the table; along it (twice the same fibre) it is that of
    // the table.
    let time = 10e-6 + te - START;
    assert!((got + 3.6 * time).abs() < 3e-3, "{got}");
}

/// Bundles that cross in a voxel count by their share, as in the white matter of the brain.
#[test]
fn crossing_fibres_decay_with_the_mean_over_their_shares() {
    let (along, across, none) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0; 3]);
    let run = |share: Vec<f64>, crossing| {
        let mut p = block([4, 1, 1], Tissue::water(0.7, 1.2, 0.046, 0.0268));
        // Along only; along and across by shares; the main bundle missing; no fibres.
        let direction = vec![along, along, none, none];
        let fibres = Some(Fibres { direction, share, crossing, ..Default::default() });
        let report =
            Realism { fibres, ..Default::default() }.apply(&mut p, &mut ImageSettings::default());
        report.map(|r| (r, p))
    };
    let second = vec![none, across, [0.0, 1.0, 1.0], none];
    let bundle = |share| vec![Bundle { direction: second.clone(), share }];
    for (one, two, mixed) in [
        (vec![1.0, 0.7, 0.0, 0.0], vec![0.0, 0.3, 0.2, 0.0], 0.3),
        (vec![2.0, 1.4, 0.0, 0.0], vec![0.0, 0.6, 0.4, 0.0], 0.3),
        (vec![], vec![], 0.5),
    ] {
        let (report, p) = run(one, bundle(two)).unwrap();
        assert_eq!(report.fibre_voxels, 3);
        let mean = (mixed + 0.25) / 3.0;
        assert!((report.fibre_mean_sin4.unwrap() - mean).abs() < 1e-12);
        for (i, sin4) in [(0, 0.0), (1, mixed), (2, 0.25), (3, mean)] {
            let t = p.tissues[p.tissue_idx[i]];
            // Voxels share a tissue in steps of 1/128.
            let got = 1.0 / t.t2star - 1.0 / 0.0268;
            assert!((got - 7.2 * (sin4 - mean)).abs() <= 7.2 / 256.0 + 1e-9, "voxel {i}: {got}");
        }
    }
    assert!(run(vec![1.0; 3], bundle(vec![])).is_err(), "three shares for four voxels");
    assert!(run(vec![-1.0; 4], bundle(vec![])).is_err());
    assert!(run(vec![0.0; 4], bundle(vec![0.0; 4])).is_err(), "no fibres at all");
    let short = vec![Bundle { direction: vec![across; 2], share: vec![] }];
    assert!(run(vec![], short).is_err());
}

#[test]
fn fibres_refuse_what_they_cannot_do() {
    let run = |direction: Vec<[f64; 3]>, r2_hz, r2star_hz| {
        let mut p = block([2, 1, 1], Tissue::water(1.0, 1.2, 0.05, 0.05));
        let fibres = Some(Fibres { direction, r2_hz, r2star_hz, ..Default::default() });
        Realism { fibres, ..Default::default() }.apply(&mut p, &mut ImageSettings::default())
    };
    let both = vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(run(both.clone(), 1.0, 1.0).is_ok());
    assert!(run(both[..1].to_vec(), 1.0, 1.0).is_err(), "one vector for two voxels");
    assert!(run(vec![[0.0; 3]; 2], 1.0, 1.0).is_err(), "no fibres at all");
    assert!(run(vec![[f64::NAN, 0.0, 0.0]; 2], 1.0, 1.0).is_err());
    assert!(run(both.clone(), -1.0, 1.0).is_err());
    // T2* equals T2, so along the field R2* would fall below R2.
    assert!(run(both.clone(), 1.0, 7.0).is_err());
    assert!(run(both, 60.0, 60.0).is_err(), "R2 below zero");
}

#[test]
fn shim_takes_away_exactly_the_shapes_it_has() {
    let made = |p: &ImagePhantom, i: usize| {
        let [x, y, z] = place(p, i);
        let first = 12.0 + 300.0 * x - 150.0 * y + 80.0 * z;
        let second = 900.0 * x * y - 500.0 * (2.0 * z * z - x * x - y * y);
        (first, second)
    };
    let run = |order: u8, dims| {
        let mut p = block(dims, Tissue::water(1.0, 1.0, 0.1, 0.1));
        // Off centre, so that the shapes are not orthogonal, with wild values where nothing is.
        p.m0 = (0..p.m0.len())
            .map(|i| place(&p, i))
            .map(|[x, y, z]| f64::from(x > -0.05 && y < 0.06 && z > -0.07))
            .collect();
        p.b0_hz = (0..p.m0.len())
            .map(|i| if p.m0[i] > 0.0 { made(&p, i).0 + made(&p, i).1 } else { 1e4 })
            .collect();
        let prescan = Some(Prescan { shim_order: Some(order), transmit_reference: false });
        let r = Realism { prescan, ..Default::default() }
            .apply(&mut p, &mut ImageSettings::default())
            .unwrap();
        (p, r)
    };
    let (p, r) = run(2, [8, 9, 7]);
    let left = (0..p.m0.len()).filter(|&i| p.m0[i] > 0.0).map(|i| p.b0_hz[i].abs());
    assert!(left.fold(0.0, f64::max) < 1e-8);
    let want = [12.0, 300.0, -150.0, 80.0, 900.0, 0.0, 0.0, 0.0, -500.0];
    for (got, want) in r.shim.unwrap().iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} {want}");
    }
    assert!(r.b0_sd_hz.unwrap()[0] > 10.0 && r.b0_sd_hz.unwrap()[1] < 1e-8);

    // Lower orders leave a rest that is orthogonal to every shape they do have.
    for (order, count) in [(0, 1), (1, 4)] {
        let (p, r) = run(order, [8, 9, 7]);
        assert_eq!(r.shim.unwrap().len(), count);
        for a in 0..count {
            let sum: f64 = (0..p.m0.len())
                .filter(|&i| p.m0[i] > 0.0)
                .map(|i| p.b0_hz[i] * [1.0, place(&p, i)[0], place(&p, i)[1], place(&p, i)[2]][a])
                .sum();
            assert!(sum.abs() < 1e-7, "order {order}, shape {a}: {sum}");
        }
    }
    // One slice cannot tell z from nothing.
    let (p, r) = run(2, [8, 9, 1]);
    assert_eq!(r.shim.unwrap()[3], 0.0);
    assert!(p.b0_hz.iter().zip(&p.m0).all(|(b, m)| *m == 0.0 || b.abs() < 1e-8));
    assert_eq!(r.warnings.len(), 1);
}

#[test]
fn shim_answers_the_field_of_the_head_itself() {
    let mut p = block([12, 12, 12], Tissue::water(1.0, 1.0, 0.1, 0.1));
    p.chi_ppm = vec![0.0; p.m0.len()];
    for i in 0..p.m0.len() {
        let [x, y, z] = place(&p, i);
        // A cavity of air low in the head.
        if x * x + y * y + (z + 0.06).powi(2) < 0.03_f64.powi(2) {
            p.chi_ppm[i] = 9.4;
            p.m0[i] = 0.0;
        }
    }
    let own =
        dipole_field_hz(&p.chi_ppm, p.dims, p.fov_m, 7.0, [0.0, 0.0, 1.0], true, vlab::Nucleus::H1)
            .unwrap();
    let prescan = Some(Prescan { shim_order: Some(2), transmit_reference: false });
    let r = Realism { prescan, ..Default::default() }
        .apply(&mut p, &mut ImageSettings::default())
        .unwrap();
    let rest: Vec<f64> =
        (0..p.m0.len()).filter(|&i| p.m0[i] > 0.0).map(|i| own[i] + p.b0_hz[i]).collect();
    let mean = rest.iter().sum::<f64>() / rest.len() as f64;
    let sd = (rest.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / rest.len() as f64).sqrt();
    let [before, after] = r.b0_sd_hz.unwrap();
    assert!(mean.abs() < 1e-8 && (sd - after).abs() < 1e-8);
    assert!(after < before && after > 0.3 * before, "{before} {after}");
}

#[test]
fn transmit_reference_gives_the_nominal_mean() {
    let mut p = block([4, 1, 1], Tissue::water(1.0, 1.0, 0.1, 0.1));
    p.m0 = vec![1.0, 3.0, 0.0, 0.0];
    p.b1_rel = vec![0.4, 0.8, 9.0, 0.0];
    let transmit = Realism {
        prescan: Some(Prescan { shim_order: None, transmit_reference: true }),
        ..Default::default()
    };
    let r = transmit.apply(&mut p, &mut ImageSettings::default()).unwrap();
    assert!((r.transmit_scale.unwrap() - 1.0 / 0.7).abs() < 1e-14);
    assert!((0.25 * p.b1_rel[0] + 0.75 * p.b1_rel[1] - 1.0).abs() < 1e-14);
    assert!(p.b0_hz.is_empty() && r.shim.is_none());
    p.tx_maps = vec![vec![[1.0, 0.0]; 4]];
    assert!(transmit.apply(&mut p, &mut ImageSettings::default()).is_err());
}

#[test]
fn breathing_and_drift_add_up_in_the_signal() {
    let te = 0.4;
    let mut p = block([1, 1, 4], Tissue::water(1.0, 5.0, 3.0, 3.0));
    let still = |p: &ImagePhantom| sample(&fid(te), p, &ImageSettings::default());
    let (low, high) = (place(&p, 0)[2], place(&p, 3)[2]);
    let given = DynamicB0Drift { base_hz: 0.4, freq_hz: 1.1, phase_rad: 0.3, ..Default::default() };
    let mut s = ImageSettings { b0_drift: Some(given), ..Default::default() };
    let breathing =
        Breathing { field_swing_hz: 3.0, rate_per_min: 24.0, field_slope: 0.5, phase_rad: 0.7 };
    Realism { breathing: Some(breathing), drift_hz_per_min: 30.0, ..Default::default() }
        .apply(&mut p, &mut s)
        .unwrap();
    assert_eq!(s.b0_drift.as_ref().unwrap().also.len(), 2);
    for i in 0..4 {
        let mut one = p.clone();
        one.m0 = (0..4).map(|k| f64::from(k == i)).collect();
        let z = place(&p, i)[2];
        let height = 1.0 + 0.5 * (1.0 - 2.0 * (z - low) / (high - low));
        // Midpoint rule from the pulse to the sample.
        let (from, to, n) = (START, 10e-6 + te, 20_000);
        let h = (to - from) / n as f64;
        let phase: f64 = (0..n)
            .map(|k| {
                let t = from + (k as f64 + 0.5) * h;
                1.5 * height * (2.0 * PI * 0.4 * t + 0.7).sin()
                    + 0.5 * t
                    + 0.4 * (2.0 * PI * 1.1 * t + 0.3).sin()
            })
            .sum::<f64>()
            * h;
        let got = turns(sample(&fid(te), &one, &s), still(&one));
        let off = got - phase;
        assert!((off - off.round()).abs() < 1e-6, "voxel {i}: {got} against {phase}");
        assert!(phase.abs() > 0.05);
    }
}

#[test]
fn whole_voxels_take_an_even_drift_and_refuse_a_slope() {
    let p = block([1, 1, 1], Tissue::water(1.0, 5.0, 3.0, 3.0));
    let run = |drift: DynamicB0Drift| {
        let s = ImageSettings {
            whole_voxels: true,
            recon: ReconMethod::None,
            b0_drift: DynamicB0Drift::sum([DynamicB0Drift::default(), drift]),
            ..Default::default()
        };
        simulate_image(&fid(0.1), &p, &s).map(|r| r.kspace.unwrap()[0][0])
    };
    let even = |hz| DynamicB0Drift { base_hz: hz, phase_rad: 0.5 * PI, ..Default::default() };
    let turn = turns(run(even(2.0)).unwrap(), run(even(0.0)).unwrap());
    assert!((turn - 2.0 * (0.10001 - START)).abs() < 1e-7, "{turn}");
    assert!(run(DynamicB0Drift { grad_hz_per_m: [0.0, 0.0, 1.0], ..even(0.0) }).is_err());
}

#[test]
fn breathing_goes_on_within_an_fmri_volume() {
    let seq = cartesian_2d_gre([8, 8], [FOV, FOV], 20.0, 2e-3, 1e-3, 0.12, None);
    // Every line starts from rest, so that only the field can tell the lines apart.
    let mut p = block([8, 8, 1], Tissue::water(1.0, 0.008, 0.007, 0.007));
    let inside = |i: usize| (2..6).contains(&(i % 8)) && (2..6).contains(&(i / 8));
    p.m0 = (0..64).map(|i| f64::from(inside(i))).collect();
    let base = ImageSettings { one_pool: true, ..Default::default() };
    let spec = |hz| FmriSpec {
        volume_tr_s: 1.3,
        n_volumes: 3,
        te_s: 0.02,
        stimulus: vec![0.0; 3],
        activation_map: vec![0.0; 64],
        balloon: Default::default(),
        physio: PhysioNoise { resp_hz: 0.9, resp_b0_hz: hz, ..Default::default() },
        head_motion_per_vol: vec![],
        image_settings: base.clone(),
    };
    let got = simulate_4d_fmri(&seq, &p, &spec(30.0)).unwrap().volumes_mag;
    let gap = |a: &[f64], b: &[f64]| {
        let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        (d / b.iter().map(|y| y * y).sum::<f64>()).sqrt()
    };
    // Signal beside the object along the phase encoding, as a part of all signal.
    let ghost = |m: &[f64]| {
        let beside = (0..64).filter(|i| !(2..6).contains(&(i / 8))).map(|i| m[i] * m[i]);
        (beside.sum::<f64>() / m.iter().map(|v| v * v).sum::<f64>()).sqrt()
    };
    assert_eq!(got.len(), 3);
    for (vol, got) in got.iter().enumerate() {
        let start = vol as f64 * 1.3;
        let s = ImageSettings {
            b0_drift: Some(DynamicB0Drift {
                base_hz: 30.0,
                freq_hz: 0.9,
                phase_rad: 2.0 * PI * 0.9 * start,
                ..Default::default()
            }),
            ..base.clone()
        };
        let want = simulate_image(&seq, &p, &s).unwrap().magnitude.unwrap();
        assert!(gap(got, &want) < 1e-12);
        // One field per volume, as it was before, gives the same phase to every line: no ghost.
        let mut held = p.clone();
        held.b0_hz = vec![30.0 * (2.0 * PI * 0.9 * (start + 0.1)).sin(); 64];
        let frozen = simulate_image(&seq, &held, &base).unwrap().magnitude.unwrap();
        assert!(ghost(&frozen) < 1e-6, "{}", ghost(&frozen));
        assert!(ghost(got) > 0.05, "{}", ghost(got));
    }
    // One slice of the continuous simulation breathes in the same way; its spin history only
    // scales the image.
    let still = ContinuousFmriSpec {
        base: spec(30.0),
        slice_order: SliceOrder::Ascending,
        flip_angle_deg: 20.0,
        dummy_volumes: 4,
        sub_slices: 1,
        motion_times_s: vec![],
        motion_poses: vec![],
        intra_volume_motion_knots: 2,
    };
    let slice = simulate_4d_fmri_continuous(&seq, &p, &still).unwrap().fmri.volumes_mag;
    for (a, b) in slice.iter().zip(&got) {
        let size = |m: &[f64]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
        let same: Vec<f64> = a.iter().map(|v| v * size(b) / size(a)).collect();
        assert!(gap(&same, b) < 1e-9, "{}", gap(&same, b));
    }
}

#[test]
fn multislice_continuous_fmri_breathes_during_long_epi_readout() {
    // 3-slice interleaved phantom with a true single-shot 64 ms EPI readout (> 50 ms):
    // one excitation followed by 8 echoes spaced 8 ms apart, so respiratory B0 integrates
    // continuously across the full 64 ms echo train at each slice's interleaved acquisition phase.
    let [nx, ny] = [8usize, 8];
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(70.0, 100e-6, RfUse::Excitation));
    let dwell = 25e-6;
    let ro_dur = nx as f64 * dwell;
    let gx_amp = (1.0 / (FOV * dwell)) / vlab::GAMMA_HZ_PER_T;
    let pre_dur = 1e-3;
    let gx_pre = -0.5 * gx_amp * ro_dur / pre_dur;
    let gy_pre = -((ny / 2) as f64 / FOV) / (vlab::GAMMA_HZ_PER_T * pre_dur);
    let rew_dur = 200e-6;
    let gx_rew = -gx_amp * ro_dur / rew_dur;
    let gy_blip = (1.0 / FOV) / (vlab::GAMMA_HZ_PER_T * rew_dur);
    seq.gradients.push(flat_grad(gx_pre, pre_dur));
    seq.gradients.push(flat_grad(gy_pre, pre_dur));
    seq.gradients.push(flat_grad(gx_amp, ro_dur));
    seq.gradients.push(flat_grad(gx_rew, rew_dur));
    seq.gradients.push(flat_grad(gy_blip, rew_dur));
    seq.adc.push(Adc { samples: nx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: pre_dur,
        rf: None,
        gradients: [Some(0), Some(1), None],
        adc: None,
    });
    for ky in 0..ny {
        seq.blocks.push(Block {
            duration: ro_dur,
            rf: None,
            gradients: [Some(2), None, None],
            adc: Some(0),
        });
        if ky + 1 < ny {
            seq.blocks.push(Block {
                duration: rew_dur,
                rf: None,
                gradients: [Some(3), Some(4), None],
                adc: None,
            });
            // 7.6 ms gap between lines -> total echo-train readout > 60 ms (> 50 ms EPI).
            seq.blocks.push(Block { duration: 7.6e-3, rf: None, gradients: [None; 3], adc: None });
        }
    }
    let seq_dur: f64 = seq.blocks.iter().map(|b| b.duration).sum();
    assert!(seq_dur > 0.055, "expected > 55 ms EPI readout, got {seq_dur:.4} s");

    let mut p = block([nx, ny, 3], Tissue::water(1.0, 1.5, 0.06, 0.06));
    let n_xy = nx * ny;
    for iz in 0..3 {
        for i in 0..n_xy {
            let inside = (2..6).contains(&(i % nx)) && (2..6).contains(&(i / nx));
            p.m0[iz * n_xy + i] = f64::from(inside);
        }
    }
    let base = ImageSettings { one_pool: true, ..Default::default() };
    let volume_tr_s = 1.5;
    let resp_hz = 1.0;
    let resp_b0_hz = 12.0;
    let spec = ContinuousFmriSpec {
        base: FmriSpec {
            volume_tr_s,
            n_volumes: 2,
            te_s: 0.032,
            stimulus: vec![0.0; 2],
            activation_map: vec![0.0; n_xy * 3],
            balloon: Default::default(),
            physio: PhysioNoise { resp_hz, resp_b0_hz, ..Default::default() },
            head_motion_per_vol: vec![],
            image_settings: base.clone(),
        },
        slice_order: SliceOrder::Interleaved,
        flip_angle_deg: 70.0,
        dummy_volumes: 20,
        sub_slices: 1,
        motion_times_s: vec![],
        motion_poses: vec![],
        intra_volume_motion_knots: 2,
    };

    let res = simulate_4d_fmri_continuous(&seq, &p, &spec).unwrap();
    // Interleaved order for nz=3 is [0, 2, 1], so ranks are slice 0 -> 0, slice 1 -> 2, slice 2 -> 1.
    assert_eq!(res.slice_sequence, vec![0, 2, 1]);
    let slice_tr = volume_tr_s / 3.0;
    let ranks = [0usize, 2, 1];
    let gap = |a: &[f64], b: &[f64]| {
        let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        (d / b.iter().map(|y| y * y).sum::<f64>()).sqrt()
    };

    let mut p1 = block([nx, ny, 1], Tissue::water(1.0, 1.5, 0.06, 0.06));
    p1.m0 = p.m0[..n_xy].to_vec();
    let mut max_frozen_err = 0.0_f64;

    for (vol, vol_mag) in res.fmri.volumes_mag.iter().enumerate().take(2) {
        for (iz, &rank) in ranks.iter().enumerate() {
            let t_slice = vol as f64 * volume_tr_s + rank as f64 * slice_tr;
            let got = &vol_mag[iz * n_xy..(iz + 1) * n_xy];
            let s_cont = ImageSettings {
                b0_drift: Some(DynamicB0Drift {
                    base_hz: resp_b0_hz,
                    freq_hz: resp_hz,
                    phase_rad: 2.0 * PI * resp_hz * t_slice,
                    ..Default::default()
                }),
                ..base.clone()
            };
            let want = simulate_image(&seq, &p1, &s_cont).unwrap().magnitude.unwrap();
            let err = gap(got, &want);
            assert!(err < 1e-11, "vol {vol} slice {iz}: continuous mismatch {err:.3e}");

            // Compare against old frozen-per-slice approximation (static B0 at t_slice):
            let mut p_frozen = p1.clone();
            p_frozen.b0_hz = vec![resp_b0_hz * (2.0 * PI * resp_hz * t_slice).sin(); n_xy];
            let frozen = simulate_image(&seq, &p_frozen, &base).unwrap().magnitude.unwrap();
            max_frozen_err = max_frozen_err.max(gap(got, &frozen));
        }
    }
    // Quantifies that freezing per-slice B0 on a > 55 ms EPI readout creates substantial error (~9.1%).
    assert!(max_frozen_err > 0.08, "expected frozen-slice error > 8%, got {max_frozen_err:.4}");

    // Zero breathing amplitude remains identical to no breathing.
    let mut spec0 = spec.clone();
    spec0.base.physio.resp_b0_hz = 0.0;
    let res0 = simulate_4d_fmri_continuous(&seq, &p, &spec0).unwrap();
    let mut spec_none = spec;
    spec_none.base.physio.resp_hz = 0.0;
    spec_none.base.physio.resp_b0_hz = 0.0;
    let res_none = simulate_4d_fmri_continuous(&seq, &p, &spec_none).unwrap();
    assert_eq!(res0.fmri.volumes_mag, res_none.fmri.volumes_mag);

    // Invalid SlicePhase is rejected cleanly without panic.
    let bad = DynamicB0Drift {
        base_hz: 1.0,
        freq_hz: 0.25,
        slice_phase: Some(vlab::hardware::motion::SlicePhase {
            z_origin_m: -0.1,
            dz_m: 0.0,
            phases_rad: vec![0.0],
        }),
        ..Default::default()
    };
    assert!(bad.validate().is_err());
}

/// Every voxel its own magnetisation and one of two activations; `quiet` breathing of a picohertz
/// keeps the volumes apart, so that each is simulated by itself.
fn series(volumes: usize, noise: f64) -> (Sequence, ImagePhantom, FmriSpec) {
    let seq = cartesian_2d_gre([8, 8], [FOV, FOV], 20.0, 2e-4, 1e-3, 0.2, None);
    // Every line starts from rest, so that a voxel stays in its own column.
    let mut p = block([8, 8, 1], Tissue::water(1.0, 0.02, 0.02, 0.015));
    let inside = |i: usize| (2..6).contains(&(i % 8)) && (2..6).contains(&(i / 8));
    p.m0 = (0..64).map(|i| if inside(i) { 0.5 + i as f64 / 64.0 } else { 0.0 }).collect();
    let spec = FmriSpec {
        volume_tr_s: 1.3,
        n_volumes: volumes,
        te_s: 0.02,
        stimulus: (0..volumes).map(|v| f64::from((2..9).contains(&v))).collect(),
        activation_map: (0..64).map(|i| if i == 27 || i == 28 { 1.0 } else { 0.0 }).collect(),
        balloon: Default::default(),
        physio: PhysioNoise {
            cardiac_hz: 1.1,
            cardiac_sig_amp: 0.01,
            thermal_noise_std: noise,
            ..Default::default()
        },
        head_motion_per_vol: vec![],
        image_settings: ImageSettings {
            one_pool: true,
            sub_voxels: [2, 1, 1],
            ..Default::default()
        },
    };
    (seq, p, spec)
}

/// Volumes that differ in M0 alone come from one simulation per activation.
#[test]
fn fmri_volumes_from_parts_equal_those_simulated_one_by_one() {
    let (seq, mut p, mut spec) = series(12, 0.01);
    let up = |i: usize| (i / 8) as f64 / 8.0;
    p.coil_maps = vec![
        (0..64).map(|i| [0.6 + up(i), 0.2]).collect(),
        (0..64).map(|i| [1.4 - up(i), -0.3 * up(i)]).collect(),
    ];
    p.b0_hz = (0..64).map(|i| 5.0 * up(i)).collect();
    spec.head_motion_per_vol = vec![[2e-3, 1e-3, 0.0, 0.0, 0.0, 3.0]; 12];
    let parts = simulate_4d_fmri(&seq, &p, &spec).unwrap().volumes_mag;
    (spec.physio.resp_hz, spec.physio.resp_b0_hz) = (0.3, 1e-12);
    let own = simulate_4d_fmri(&seq, &p, &spec).unwrap().volumes_mag;
    let top = own.iter().flatten().fold(0.0_f64, |m, v| m.max(*v));
    for (a, b) in parts.iter().flatten().zip(own.iter().flatten()) {
        assert!((a - b).abs() < 1e-9 * top, "{a} {b}");
    }
}

/// The signal of an active voxel follows `exp(-TE dR2*)`, one volume after the stimulus starts.
#[test]
fn bold_has_the_size_and_the_moment_of_its_regressor() {
    let (seq, p, mut spec) = series(12, 0.0);
    spec.physio.cardiac_sig_amp = 0.0;
    // Points beside the centre of a voxel reach into the next ones.
    spec.image_settings.sub_voxels = [1; 3];
    let r = simulate_4d_fmri(&seq, &p, &spec).unwrap();
    // At the start of the third volume the stimulus has just begun.
    assert_eq!(r.bold_regressor[..3], [0.0; 3]);
    assert!(r.bold_regressor[3] > 1e-4 && r.bold_regressor[5] > 0.01);
    for (vol, image) in r.volumes_mag.iter().enumerate() {
        let gain = (0.02 * 12.0 * r.bold_regressor[vol]).exp();
        for v in 0..64 {
            let active = v == 27 || v == 28;
            let want = if active { (gain - 1.0) * r.volumes_mag[0][v] } else { 0.0 };
            // The decay during the readout spreads a voxel over its neighbours in the line.
            let blur = 0.01 * (gain - 1.0).abs() * r.volumes_mag[0][27] + 1e-12;
            let change = image[v] - r.volumes_mag[0][v];
            assert!((change - want).abs() < blur, "volume {vol}, voxel {v}: {change} {want}");
        }
    }
    let largest = r.bold_regressor.iter().fold(0.0_f64, |m, v| m.max(*v));
    assert!((0.03..0.08).contains(&largest), "{largest}");
}

/// Under a constant stimulus `u` the inflow settles at `1 + u / gamma`, the volume at its power
/// `alpha`, and the deoxyhaemoglobin at `v E(f) / E0`.
#[test]
fn balloon_settles_at_its_closed_form() {
    use vlab::image::{BalloonWindkesselParams, integrate_balloon_windkessel};
    let defaults = BalloonWindkesselParams::default();
    let fast = BalloonWindkesselParams { tau_s: 0.05, alpha: 0.2, ..defaults };
    for (p, u) in [(defaults, 0.1), (defaults, 0.5), (fast, 0.3), (defaults, -0.1)] {
        let f: f64 = 1.0 + u / p.gamma_s;
        let v = f.powf(p.alpha);
        let q = v * (1.0 - (1.0 - p.e0).powf(1.0 / f)) / p.e0;
        let want =
            p.v0 * (7.0 * p.e0 * (1.0 - q) + 2.0 * (1.0 - q / v) + (2.0 * p.e0 - 0.2) * (1.0 - v));
        let (bold, dr2s) = integrate_balloon_windkessel(&[u; 60], 2.0, p).unwrap();
        assert!((bold[59] - want).abs() < 1e-9, "u {u}: {} {want}", bold[59]);
        assert_eq!(dr2s[59], -12.0 * bold[59]);
    }
    // The answer of the first volume does not depend on where the volumes are cut.
    let (coarse, _) = integrate_balloon_windkessel(&[1.0, 0.0, 0.0], 2.0, defaults).unwrap();
    let (fine, _) =
        integrate_balloon_windkessel(&[1.0, 1.0, 0.0, 0.0, 0.0], 1.0, defaults).unwrap();
    assert!((coarse[1] - fine[2]).abs() < 1e-6 && (coarse[2] - fine[4]).abs() < 1e-6);
    type Change = fn(&mut BalloonWindkesselParams);
    let wrong: [Change; 9] = [
        |p| p.tau_s = -1.0,
        |p| p.tau_s = 0.0,
        |p| p.kappa_s = f64::NAN,
        |p| p.gamma_s = 0.0,
        |p| p.alpha = 0.0,
        |p| p.e0 = 1.0,
        |p| p.e0 = 0.0,
        |p| p.v0 = -0.02,
        |p| p.delta_r2star_scale_hz = f64::INFINITY,
    ];
    for (i, change) in wrong.into_iter().enumerate() {
        let mut p = defaults;
        change(&mut p);
        assert!(integrate_balloon_windkessel(&[1.0; 4], 2.0, p).is_err(), "case {i}");
    }
}

/// The noise is a part of the largest sample, so ten times the magnetisation gives ten times the
/// image. It used to be an absolute number, and then the noise was ten times too small.
#[test]
fn fmri_noise_grows_with_the_signal() {
    let (seq, p, spec) = series(3, 0.02);
    let mut large = p.clone();
    large.m0.iter_mut().for_each(|m| *m *= 10.0);
    let continuous = |base: &FmriSpec| ContinuousFmriSpec {
        base: base.clone(),
        slice_order: SliceOrder::Ascending,
        flip_angle_deg: 20.0,
        dummy_volumes: 4,
        sub_slices: 1,
        motion_times_s: vec![],
        motion_poses: vec![],
        intra_volume_motion_knots: 2,
    };
    type Volumes<'a> = &'a dyn Fn(&ImagePhantom) -> Vec<Vec<f64>>;
    let runs: [Volumes<'_>; 2] =
        [&|p| simulate_4d_fmri(&seq, p, &spec).unwrap().volumes_mag, &|p| {
            simulate_4d_fmri_continuous(&seq, p, &continuous(&spec)).unwrap().fmri.volumes_mag
        }];
    for run in runs {
        let (a, b) = (run(&p), run(&large));
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((10.0 * x - y).abs() < 1e-9 * y.max(1.0), "{x} {y}");
        }
        assert_ne!(a[0], a[1]);
    }
    // Beside the object only noise is left: `sqrt(2) sigma / sqrt(64)` for each voxel.
    let samples = simulate_image(
        &seq,
        &p,
        &ImageSettings { recon: ReconMethod::None, ..spec.image_settings.clone() },
    )
    .unwrap();
    let top = samples.kspace.unwrap().iter().flatten().map(|v| size(*v)).fold(0.0, f64::max);
    let mut quiet = spec.clone();
    quiet.physio.thermal_noise_std = 0.0;
    let empty = simulate_4d_fmri(&seq, &p, &quiet).unwrap().volumes_mag;
    let noisy = simulate_4d_fmri(&seq, &p, &spec).unwrap().volumes_mag;
    let beside: Vec<f64> = (0..3)
        .flat_map(|vol| (0..64).map(move |v| (vol, v)))
        .filter(|&(vol, v)| empty[vol][v] < 1e-4)
        .map(|(vol, v)| noisy[vol][v].powi(2))
        .collect();
    assert_eq!(beside.len(), 3 * 32);
    let rms = (beside.iter().sum::<f64>() / beside.len() as f64).sqrt();
    let want = 0.02 * top * (2.0_f64 / 64.0).sqrt();
    // The standard error is 5% for 96 voxels.
    assert!((rms / want - 1.0).abs() < 0.15, "{rms} {want}");
}
