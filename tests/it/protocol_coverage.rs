//! Integration tests for Milestone 6: X-nuclei (`Nucleus`) across `seq::parse` and CLI solvers,
//! multi-channel static pTx (`RF_SHIMS` + complex `tx_maps`), correlated receive noise covariance
//! (`noise_cov`), RF-chain imperfections (`rf_compression_ut`, `rf_grad_delay_s`), and per-voxel
//! Stejskal-Tanner diffusion weighting (`diffusion_um2_ms`) in `vlab image`.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use vlab::{
    GAMMA_HZ_PER_T, Nucleus,
    hardware::{HardwareContext, apply_rf_compression, vop::cholesky_hermitian_factor},
    image::{ImagePhantom, ImageSettings, ReconMethod, simulate_image},
    pulse::{Rf, block},
    seq::{self, Adc, Block, RfEvent, RfUse, Sequence},
    tissue::Tissue,
};

fn base_seq() -> Sequence {
    Sequence {
        version: (1, 5, 1),
        definitions: std::collections::BTreeMap::from([
            ("GradientRasterTime".into(), "1e-5".into()),
            ("RadiofrequencyRasterTime".into(), "1e-5".into()),
            ("BlockDurationRaster".into(), "1e-5".into()),
        ]),
        ..Sequence::default()
    }
}

#[test]
fn nucleus_seq_parse_and_cli_check_and_signal_scale_physically() {
    // Pulseq 1.5 file: 1 ms 250 Hz block RF (= 90 deg tip for whichever nucleus it targets!)
    // with +2.0 ppm frequency offset, followed by a 1-sample ADC.
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.001 0.001 0.001
[BLOCKS]
1 100 1 0 0 0 0 0
2 10 0 0 0 0 1 0
3 5000 0 0 0 0 0 0
[RF]
1 250 1 2 0 500 0 2.0 0 0 0 e
[ADC]
1 1 10000 0 0 0 0 0 0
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
    let s_h1 = seq::parse_for_nucleus(seq_text, 7.0, Nucleus::H1).unwrap();
    let s_na = seq::parse_for_nucleus(seq_text, 7.0, Nucleus::Na23).unwrap();
    let ratio = Nucleus::Na23.relative_to_h1().unwrap();

    // 1. ppm conversion uses gamma_X * B0 * 1e-6:
    let expected_h1_hz = 2.0 * GAMMA_HZ_PER_T * 7.0 * 1e-6;
    let expected_na_hz = expected_h1_hz * ratio;
    assert!((s_h1.rf[0].freq - expected_h1_hz).abs() < 1e-6);
    assert!((s_na.rf[0].freq - expected_na_hz).abs() < 1e-6);

    // 2. Physical B1+ in tesla is 1/ratio larger for Na23 (22.19 uT > 20 uT vs 5.87 uT for H1):
    let b1_h1 = s_h1.rf[0].rf.peak();
    let b1_na = s_na.rf[0].rf.peak();
    assert!((b1_na / b1_h1 - 1.0 / ratio).abs() < 1e-12);
    assert!(b1_h1 < 20e-6 && b1_na > 20e-6);
}

#[test]
fn ptx_static_rf_shims_and_complex_tx_maps_match_exact_superposition() {
    // Pulseq 1.5.1 with 2-channel RF_SHIMS: ch0 = (1.0, phase 0), ch1 = (1.0, phase pi/2).
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 1
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
[BLOCKS]
1 10 1 0 0 0 0 1
2 10 0 0 0 0 1 0
[RF]
1 2500 1 2 0 50 0 0 0 0 0 e
[ADC]
1 1 10000 0 0 0 0 0 0
[EXTENSIONS]
1 1 1 0
extension RF_SHIMS 1
1 2 1.0 0.0 1.0 1.5707963267948966
[SHAPES]
shape_id 1
num_samples 10
1
0
0
7
shape_id 2
num_samples 10
0
0
8
";
    let seq = seq::parse(seq_text, 7.0).unwrap();
    assert!(seq.parallel_transmit);
    assert_eq!(seq.rf_shims.len(), 2);
    assert_eq!(seq.rf_shims[0].as_ref().unwrap().len(), 2);

    // 2 voxels:
    // - voxel 0: tx_maps = [(0, 0.5), (0.5, 0)] -> B1_eff = 1*(0+0.5i) + i*(0.5) = +1.0i (mag 1, phase +pi/2)
    // - voxel 1: tx_maps = [(0, 1.0), (-1.0, 0)] -> B1_eff = 1*(i) + i*(-1) = 0 (complete cancellation!)
    let tissue = Tissue::water(1.0, 100.0, 100.0, 100.0);
    let make_phantom = |v0_m0: f64, v1_m0: f64| ImagePhantom {
        dims: [2, 1, 1],
        fov_m: [0.02, 0.01, 0.01],
        tissues: vec![tissue],
        m0: vec![v0_m0, v1_m0],
        tissue_idx: vec![0, 0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: vec![vec![[0.0, 0.5], [0.0, 1.0]], vec![[0.5, 0.0], [-1.0, 0.0]]],
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };

    // Voxel 1 alone: destructive interference -> zero signal!
    let res_cancel = simulate_image(
        &seq,
        &make_phantom(0.0, 1.0),
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap();
    let k_cancel = res_cancel.kspace.unwrap()[0][0];
    assert!(k_cancel[0].hypot(k_cancel[1]) < 1e-12, "expected zero signal, got {k_cancel:?}");

    // Voxel 0 alone: B1_eff = +i rotates 90 deg x-pulse into 90 deg y-pulse (exact phase check!).
    let res_v0 = simulate_image(
        &seq,
        &make_phantom(1.0, 0.0),
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap();
    let k_v0 = res_v0.kspace.unwrap()[0][0];
    // Compare against a 1-channel sequence whose RF is explicitly multiplied by +i!
    let mut seq_ref = seq.clone();
    seq_ref.parallel_transmit = false;
    seq_ref.rf_shims.clear();
    for (bx, by) in &mut seq_ref.rf[0].rf.b1 {
        (*bx, *by) = (-*by, *bx);
    }
    let mut ph_ref = make_phantom(1.0, 0.0);
    ph_ref.tx_maps.clear();
    let res_ref = simulate_image(
        &seq_ref,
        &ph_ref,
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap();
    let k_ref = res_ref.kspace.unwrap()[0][0];
    assert!(
        (k_v0[0] - k_ref[0]).hypot(k_v0[1] - k_ref[1]) < 1e-12,
        "pTx complex phase mismatch: got {k_v0:?} vs ref {k_ref:?}"
    );

    // Mismatched tx_maps channel count must fail cleanly.
    let mut bad_ph = make_phantom(1.0, 0.0);
    bad_ph.tx_maps.pop();
    assert!(simulate_image(&seq, &bad_ph, &ImageSettings::default()).is_err());
}

#[test]
fn correlated_receive_noise_covariance_matches_target_psi() {
    // 3x3 Hermitian PSD covariance matrix with complex off-diagonal correlations.
    let psi = vec![
        vec![[1.0, 0.0], [0.4, 0.25], [-0.2, 0.15]],
        vec![[0.4, -0.25], [1.2, 0.0], [0.3, -0.1]],
        vec![[-0.2, -0.15], [0.3, 0.1], [0.8, 0.0]],
    ];
    let chol = cholesky_hermitian_factor(&psi, "psi").unwrap();
    // Verify L L^H == Psi to machine precision.
    for i in 0..3 {
        for j in 0..3 {
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..3 {
                let [ar, ai] = chol[i][k];
                let [br, bi] = chol[j][k];
                re += ar * br + ai * bi;
                im += ai * br - ar * bi;
            }
            assert!((re - psi[i][j][0]).abs() < 1e-14 && (im - psi[i][j][1]).abs() < 1e-14);
        }
    }

    // 8192 ADC samples with 0 flip angle (pure noise) across 3 coils.
    let mut seq = base_seq();
    seq.adc.push(Adc { samples: 8192, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 0.09, rf: None, gradients: [None; 3], adc: Some(0) });
    let ph = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01; 3],
        tissues: vec![Tissue::water(1.0, 1.0, 0.1, 0.1)],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: vec![vec![[1.0, 0.0]]; 3],
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let res = simulate_image(
        &seq,
        &ph,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            noise_cov: Some(psi.clone()),
            seed: 12345,
            ..Default::default()
        },
    )
    .unwrap();
    let ks = res.kspace.unwrap();
    let n = ks.len() as f64;
    for i in 0..3 {
        for j in 0..3 {
            let (mut re, mut im) = (0.0, 0.0);
            for row in &ks {
                let [ar, ai] = row[i];
                let [br, bi] = row[j];
                re += ar * br + ai * bi;
                im += ai * br - ar * bi;
            }
            re /= n;
            im /= n;
            assert!(
                (re - psi[i][j][0]).abs() < 0.05 && (im - psi[i][j][1]).abs() < 0.05,
                "empirical cov({i},{j}) = ({re:.3}, {im:.3}) vs target {:?}",
                psi[i][j]
            );
        }
    }

    // Combining noise_sigma > 0 with noise_cov must fail cleanly.
    assert!(
        simulate_image(
            &seq,
            &ph,
            &ImageSettings { noise_sigma: 0.1, noise_cov: Some(psi), ..Default::default() },
        )
        .is_err()
    );
}

#[test]
fn rf_chain_compression_and_grad_delay_match_physics() {
    // 90 deg hard pulse of duration 1 ms -> B1_0 = 1 / (4 * gamma * 1 ms).
    let rf90 = block(1e-3, 90.0);
    let b1_0_ut = rf90.peak() * 1e6;
    let mut seq = base_seq();
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: rf90,
        center: Some(5e-4),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 1e-3, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });

    let ph = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01; 3],
        tissues: vec![Tissue::water(1.0, 100.0, 100.0, 100.0)],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    // With saturation knee B1_sat = B1_0, B1_out = B1_0 / sqrt(2) -> flip = 90 / sqrt(2) deg!
    let res = simulate_image(
        &seq,
        &ph,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            rf_compression_ut: Some(b1_0_ut),
            ..Default::default()
        },
    )
    .unwrap();
    let s = res.kspace.unwrap()[0][0];
    let got = s[0].hypot(s[1]);
    let want = (FRAC_PI_2 / 2.0_f64.sqrt()).sin();
    assert!((got - want).abs() < 1e-5, "compressed flip: got {got} vs want {want}");

    // HardwareContext::apply_global applies the exact same compression.
    let mut seq_copy = seq.clone();
    apply_rf_compression(&mut seq_copy, b1_0_ut).unwrap();
    let hw = HardwareContext { rf_compression_ut: Some(b1_0_ut), ..Default::default() };
    let seq_hw = hw.apply_global(&seq).unwrap();
    assert!((seq_copy.rf[0].rf.peak() - seq_hw.rf[0].rf.peak()).abs() < 1e-18);

    // Slice-selective pulse with rf_grad_delay_s shifts slice excitation profile cleanly.
    let mut slice_seq = base_seq();
    let n = 100;
    let dt = 10e-6;
    let sinc: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) / n as f64 - 0.5;
            let t = 4.0 * x;
            let s = if t.abs() < 1e-12 { 1.0 } else { (PI * t).sin() / (PI * t) };
            (4e-6 * s, 0.0)
        })
        .collect();
    slice_seq.rf.push(RfEvent {
        delay: 0.5e-3,
        rf: Rf { dt, b1: sinc },
        center: Some(0.5e-3),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    // Trapezoid rising during [0, 0.5 ms], flat on [0.5 ms, 1.5 ms], falling on [1.5 ms, 2.0 ms].
    slice_seq.gradients.push(vec![(0.0, 0.0), (0.5e-3, 0.020), (1.5e-3, 0.020), (2.0e-3, 0.0)]);
    slice_seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    slice_seq.blocks.push(Block {
        duration: 2.0e-3,
        rf: Some(0),
        gradients: [None, None, Some(0)],
        adc: None,
    });
    slice_seq.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
    let ph_z = ImagePhantom {
        dims: [1, 1, 3],
        fov_m: [0.01, 0.01, 0.006],
        tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
        m0: vec![1.0, 1.0, 1.0],
        tissue_idx: vec![0, 0, 0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let s0 = simulate_image(
        &slice_seq,
        &ph_z,
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap()
    .kspace
    .unwrap()[0][0];
    let sd = simulate_image(
        &slice_seq,
        &ph_z,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            rf_grad_delay_s: 300e-6,
            ..Default::default()
        },
    )
    .unwrap()
    .kspace
    .unwrap()[0][0];
    assert!(
        (s0[0] - sd[0]).hypot(s0[1] - sd[1]) > 1e-3,
        "rf_grad_delay_s should alter slice-selective signal: s0={s0:?}, sd={sd:?}"
    );

    // The sign: an RF pulse that comes later on a flat gradient G leaves less gradient after it, so
    // a spin at z ends 2 pi gamma G z delay less far around.
    let mut flat = slice_seq.clone();
    flat.gradients[0] = vec![(0.0, 0.0), (0.2e-3, 0.020), (2.2e-3, 0.020), (2.4e-3, 0.0)];
    flat.blocks[0].duration = 2.4e-3;
    let above = ImagePhantom { m0: vec![0.0, 0.0, 1.0], ..ph_z.clone() };
    let set = ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() };
    let signal = |seq: &Sequence| simulate_image(seq, &above, &set).unwrap().kspace.unwrap()[0][0];
    let plain = signal(&flat);
    for delay in [150e-6, -150e-6] {
        let mut late = flat.clone();
        vlab::hardware::apply_rf_grad_delay(&mut late, delay).unwrap();
        let got = signal(&late);
        let turn =
            (got[1] * plain[0] - got[0] * plain[1]).atan2(got[0] * plain[0] + got[1] * plain[1]);
        // The image routes detect Mx - i My, in which a spin turns by minus gamma G z.
        let expected = 2.0 * PI * GAMMA_HZ_PER_T * 0.020 * 0.002 * delay;
        assert!((turn - expected).abs() < 0.02, "{delay}: {turn} against {expected}");
    }
}

/// A later pulse on the flat part of a gradient leaves a spin beside the centre less time to turn:
/// `2 pi gamma G z delay`. The image engine only read the gradient at a later time during the
/// pulse, which on a flat gradient changed nothing.
#[test]
fn rf_gradient_delay_on_a_flat_gradient_turns_the_signal() {
    const G: f64 = 0.010;
    const DELAY: f64 = 50e-6;
    let mut seq = base_seq();
    seq.rf.push(RfEvent {
        delay: 0.5e-3,
        rf: Rf { dt: 1e-6, b1: vec![(0.25 / (GAMMA_HZ_PER_T * 1e-6), 0.0)] },
        center: Some(0.5e-6),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.gradients.push(vec![(0.0, G), (1e-3, G)]);
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block {
        duration: 1e-3,
        rf: Some(0),
        gradients: [None, None, Some(0)],
        adc: None,
    });
    seq.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
    let ph = ImagePhantom {
        dims: [1, 1, 3],
        fov_m: [0.01, 0.01, 0.006],
        tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
        m0: vec![0.0, 0.0, 1.0],
        tissue_idx: vec![0; 3],
        ..ImagePhantom::default()
    };
    let phase = |rf_grad_delay_s: f64| {
        let set = ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            rf_grad_delay_s,
            ..Default::default()
        };
        let s = simulate_image(&seq, &ph, &set).unwrap().kspace.unwrap()[0][0];
        s[1].atan2(s[0])
    };
    let z = 0.002;
    let want = 2.0 * PI * GAMMA_HZ_PER_T * G * z * DELAY;
    let turn = |delay: f64| {
        let d = phase(delay) - phase(0.0);
        d - 2.0 * PI * (d / (2.0 * PI)).round()
    };
    let (later, sooner) = (turn(DELAY), turn(-DELAY));
    assert!((later.abs() - want).abs() < 1e-3, "{later} against {want}");
    assert!((later + sooner).abs() < 1e-3, "{later} and {sooner}");
}

#[test]
fn image_phantom_diffusion_matches_exact_stejskal_tanner_attenuation() {
    // PGSE spin echo with two identical trapezoidal diffusion lobes on z:
    // rise r = 1 ms, flat f = 8 ms, fall r = 1 ms (delta = r + f = 9 ms),
    // amplitude G = 0.030 T/m, separation Delta = 20 ms.
    // Exact analytical b-value for symmetric trapezoids:
    //   b = (2*pi*gamma*G)^2 * (delta^2 * (Delta - delta/3) + r^3/30 - delta*r^2/6).
    let r = 1e-3;
    let f = 8e-3;
    let delta = r + f;
    let big_delta = 20e-3;
    let g = 0.030;
    let lobe_dur = 2.0 * r + f; // 10 ms
    let gap_mid = big_delta - lobe_dur; // 10 ms between lobes, 180 deg pulse in middle
    let half_gap = 0.5 * gap_mid;

    let mut seq = base_seq();
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: block(1e-6, 90.0),
        center: Some(0.5e-6),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: block(1e-6, 180.0),
        center: Some(0.5e-6),
        freq: 0.0,
        use_: RfUse::Refocusing,
    });
    seq.gradients.push(vec![(0.0, 0.0), (r, g), (r + f, g), (lobe_dur, 0.0)]);
    seq.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });

    seq.blocks.push(Block { duration: 1e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: lobe_dur,
        rf: None,
        gradients: [None, None, Some(0)],
        adc: None,
    });
    seq.blocks.push(Block { duration: half_gap, rf: None, gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 1e-6, rf: Some(1), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: half_gap, rf: None, gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: lobe_dur,
        rf: None,
        gradients: [None, None, Some(0)],
        adc: None,
    });
    seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

    let omega_g = TAU * GAMMA_HZ_PER_T * g;
    let b_exact = omega_g
        * omega_g
        * (delta * delta * (big_delta - delta / 3.0) + r.powi(3) / 30.0 - delta * r * r / 6.0);

    let d_um2_ms = 1.5;
    let tissue = Tissue::water(1.0, 10.0, 10.0, 10.0);
    let make_ph = |d: f64| ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01; 3],
        tissues: vec![tissue],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: vec![d],
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };

    let s0 = simulate_image(
        &seq,
        &make_ph(0.0),
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap()
    .kspace
    .unwrap()[0][0];
    let sd = simulate_image(
        &seq,
        &make_ph(d_um2_ms),
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap()
    .kspace
    .unwrap()[0][0];
    let ratio = sd[0].hypot(sd[1]) / s0[0].hypot(s0[1]);
    let expected = (-b_exact * d_um2_ms * 1e-9).exp();
    assert!(
        (ratio - expected).abs() < 1e-5,
        "Stejskal-Tanner ratio={ratio:.8} vs expected={expected:.8} (b={:.1} s/mm^2)",
        b_exact * 1e-6
    );

    // Negative diffusivity must be rejected cleanly by ImagePhantom::validate.
    assert!(make_ph(-0.5).validate().is_err());
}

#[test]
fn transmit_weights_belong_to_a_block_and_the_transmit_coils_stay_in_place() {
    use vlab::hardware::motion::MotionModel;
    let mut seq = base_seq();
    let event = |[re, im]: [f64; 2]| {
        let mut rf = block(1e-4, 90.0);
        rf.b1.iter_mut().for_each(|b| *b = (re * b.0 - im * b.1, re * b.1 + im * b.0));
        RfEvent { delay: 0.0, rf, center: Some(5e-5), freq: 0.0, use_: RfUse::Excitation }
    };
    seq.rf = vec![event([1.0, 0.0])];
    seq.adc = vec![Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 }];
    let play = |rf| Block { duration: 1e-4, rf: Some(rf), gradients: [None; 3], adc: None };
    let read = Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) };
    seq.blocks = vec![play(0), read.clone(), play(0), read.clone()];
    seq.parallel_transmit = true;
    let (one, two) = ([[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]);
    seq.rf_shims = vec![Some(one.to_vec()), None, Some(two.to_vec()), None];
    let phantom = |m0: [f64; 2]| ImagePhantom {
        dims: [2, 1, 1],
        fov_m: [0.02, 0.01, 0.01],
        tissues: vec![Tissue::water(1.0, 100.0, 100.0, 100.0)],
        m0: m0.to_vec(),
        tissue_idx: vec![0, 0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: vec![vec![[1.0, 0.0], [0.3, 0.1]], vec![[0.0, 0.5], [0.2, 0.0]]],
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let set = ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() };
    let samples = |seq: &Sequence, ph: &ImagePhantom, set: &ImageSettings| {
        let k = simulate_image(seq, ph, set).unwrap().kspace.unwrap();
        [k[0][0], k[1][0]]
    };
    let close = |a: [[f64; 2]; 2], b: [[f64; 2]; 2], margin: f64| {
        for (a, b) in a.iter().zip(&b) {
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < margin, "{a:?} {b:?}");
        }
    };

    // One channel after the other is the same as two pulses with the field of that channel.
    let mut single = seq.clone();
    (single.parallel_transmit, single.rf_shims) = (false, Vec::new());
    single.rf.push(event([0.0, 0.5]));
    single.rf_numbers = vec![1, 2];
    single.blocks[2] = play(1);
    let mut plain = phantom([1.0, 0.0]);
    plain.tx_maps.clear();
    let left = samples(&seq, &phantom([1.0, 0.0]), &set);
    // Without weights the pulse goes by its exact map, with them step by step.
    close(left, samples(&single, &plain, &set), 1e-9);

    // Tissue that moved one voxel before the scan gets the field of its new place.
    let moved = |m0, right_m: f64| {
        let motion = Some(MotionModel::Table {
            times_s: vec![0.0, 1e3],
            displacements_m: vec![[right_m, 0.0, 0.0]; 2],
            periodic: false,
        });
        samples(&seq, &phantom(m0), &ImageSettings { motion, ..set.clone() })
    };
    let there = moved([0.0, 1.0], 1e-12);
    close(moved([1.0, 0.0], 0.01), there, 1e-9);
    assert!((there[0][0] - left[0][0]).hypot(there[0][1] - left[0][1]) > 0.1);
}

#[test]
fn an_absolute_covariance_is_the_relative_one_with_its_size() {
    let mut seq = base_seq();
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: block(1e-4, 90.0),
        center: Some(5e-5),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 1e-4, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 1e-4, rf: None, gradients: [None; 3], adc: Some(0) });
    let ph = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01; 3],
        tissues: vec![Tissue::water(1.0, 100.0, 100.0, 100.0)],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: vec![vec![[1.0, 0.0]], vec![[0.2, 0.7]]],
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let sigma = 0.03;
    let psi = vec![vec![[1.0, 0.0], [0.4, 0.3]], vec![[0.4, -0.3], [2.0, 0.0]]];
    // Real and imaginary part each have the variance sigma^2.
    let whole: Vec<Vec<[f64; 2]>> = (psi.iter())
        .map(|row| row.iter().map(|v| v.map(|x| 2.0 * sigma * sigma * x)).collect())
        .collect();
    let base = ImageSettings { one_pool: true, seed: 3, ..Default::default() };
    let absolute = ImageSettings { noise_cov: Some(whole), ..base.clone() };
    let relative = ImageSettings { noise_sigma: sigma, noise_covariance: psi.clone(), ..base };
    let [a, b] = [&absolute, &relative].map(|set| simulate_image(&seq, &ph, set).unwrap());
    let (ka, kb) = (a.kspace.unwrap(), b.kspace.unwrap());
    for (a, b) in ka.iter().flatten().zip(kb.iter().flatten()) {
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-13);
    }
    // Both are whitened before the coils are combined.
    assert!((a.magnitude.unwrap()[0] - b.magnitude.unwrap()[0]).abs() < 1e-12);
    for twice in [
        ImageSettings { noise_density: 1e-4, ..absolute.clone() },
        ImageSettings { noise_covariance: psi, ..absolute },
    ] {
        assert!(simulate_image(&seq, &ph, &twice).is_err());
    }
}

#[test]
fn ptx_rf_compression_and_ampm_apply_per_channel_after_rf_shims() {
    // 2-channel pTx with unequal shim weights w = [2.0, 0.5] and unit tx_maps = [1, 1].
    // Channel 0 drives 20 uT (heavily compressed at sat = 10 uT), channel 1 drives 5 uT (mildly compressed).
    // Pre-shim compression (old bug) compressed 10 uT uniformly -> 10/sqrt(2) * 2.5 = 17.68 uT;
    // Physical per-channel RFPA compression gives 20/sqrt(5) + 5/sqrt(1.25) = 13.4164 uT!
    let mut seq = base_seq();
    let dur = 1e-4;
    let b1_base = 10e-6;
    seq.rf.push(RfEvent {
        delay: 0.0,
        rf: Rf { dt: dur, b1: vec![(b1_base, 0.0)] },
        center: Some(0.5 * dur),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    seq.rf_numbers.push(1);
    seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: dur, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
    seq.rf_shims = vec![Some(vec![[2.0, 0.0], [0.5, 0.0]]), None];

    let mut ph = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01, 0.01, 0.01],
        tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
        tissue_idx: vec![0],
        m0: vec![1.0],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: vec![vec![[1.0, 0.0]], vec![[1.0, 0.0]]],
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let set = ImageSettings {
        one_pool: true,
        rf_compression_ut: Some(10.0),
        rf_am_pm_deg: 20.0,
        recon: ReconMethod::None,
        ..Default::default()
    };
    let res = simulate_image(&seq, &ph, &set).unwrap();
    let sig_ptx = res.kspace.unwrap()[0][0];

    // Exact analytical 1-channel equivalent with manually compressed + AM-PM summed drive.
    let c0 = vlab::hardware::compress_sample_ampm(2.0 * b1_base, 0.0, 10e-6, 20.0_f64.to_radians());
    let c1 = vlab::hardware::compress_sample_ampm(0.5 * b1_base, 0.0, 10e-6, 20.0_f64.to_radians());
    let mut seq_ref = seq.clone();
    seq_ref.rf_shims.clear();
    seq_ref.rf[0].rf.b1 = vec![(c0.0 + c1.0, c0.1 + c1.1)];
    ph.tx_maps.clear();
    let res_ref = simulate_image(
        &seq_ref,
        &ph,
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .unwrap();
    let sig_ref = res_ref.kspace.unwrap()[0][0];
    assert!(
        (sig_ptx[0] - sig_ref[0]).hypot(sig_ptx[1] - sig_ref[1]) < 1e-12,
        "pTx per-channel compression+AM-PM {:?} != exact ref {:?}",
        sig_ptx,
        sig_ref
    );
}
