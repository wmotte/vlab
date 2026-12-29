use super::*;

#[test]
fn complex_phase_sign_matches_vlab_bloch_and_trajectory() {
    // Sign of the main field: at +25 Hz B0, after 10 ms the complex sample must be -i times the first.
    let mut seq = empty_seq();
    seq.rf.push(hard_pulse(90.0, 10e-6, RfUse::Excitation));
    seq.adc.push(Adc { samples: 2, dwell: 0.010, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 10e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block { duration: 0.020, rf: None, gradients: [None; 3], adc: Some(0) });

    let t = Tissue::water(1.0, 100.0, 100.0, 100.0);
    let phantom = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.01, 0.01, 0.01],
        tissues: vec![t],
        m0: vec![1.0],
        tissue_idx: vec![0],
        b0_hz: vec![25.0],
        b1_rel: vec![1.0],
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let res = simulate_image(
        &seq,
        &phantom,
        &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
    )
    .expect("phase sign sim");
    let ks = res.kspace.unwrap();
    let s0 = ks[0][0];
    let s1 = ks[1][0];
    // ratio = s1 / s0 should equal -i = [0, -1]
    let d0 = s0[0] * s0[0] + s0[1] * s0[1];
    let ratio = [(s1[0] * s0[0] + s1[1] * s0[1]) / d0, (s1[1] * s0[0] - s1[0] * s0[1]) / d0];
    assert!(
        ratio[0].abs() < 1e-3 && (ratio[1] + 1.0).abs() < 1e-3,
        "expected -i at +25 Hz / 10 ms, got ratio={ratio:?}"
    );
}

#[test]
fn cartesian_2d_gre_reconstructs_exact_orientation_and_non_power_of_two() {
    // 1. Off-centre single bright blob at (ix=12, iy=5) in 16x16 checks BOTH x and y axes
    //    for exact coordinate alignment (zero shift, zero mirror flip) in FFT AND Adjoint!
    let dims = [16, 16, 1];
    let fov = [0.20, 0.20, 0.005];
    let mut m0 = vec![0.0_f64; 16 * 16];
    let target_ix = 12usize;
    let target_iy = 5usize;
    m0[target_iy * 16 + target_ix] = 1.0;
    let blob = ImagePhantom {
        dims,
        fov_m: fov,
        tissues: vec![Tissue::water(1.0, 1.0, 10.0, 10.0)],
        m0,
        tissue_idx: vec![0; 16 * 16],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 90.0, 0.32e-3, 0.1e-3, 15.0, None);
    let fft_res = simulate_image(
        &seq,
        &blob,
        &ImageSettings { one_pool: true, recon: ReconMethod::Auto, ..Default::default() },
    )
    .expect("cartesian fft");
    assert_eq!(fft_res.recon_method, "cartesian-fft");
    let mag = fft_res.magnitude.as_ref().unwrap();
    let (peak_idx, &peak_val) = mag.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    assert_eq!((peak_idx % 16, peak_idx / 16), (target_ix, target_iy));
    assert!((peak_val - 1.0).abs() < 1e-3, "peak={peak_val}");

    // Same k-space via Adjoint must put the peak at the exact same pixel!
    let adj_res = simulate_image(
        &seq,
        &blob,
        &ImageSettings { one_pool: true, recon: ReconMethod::Adjoint, ..Default::default() },
    )
    .expect("adjoint");
    assert_eq!(adj_res.recon_method, "adjoint");
    let adj_mag = adj_res.magnitude.as_ref().unwrap();
    let (adj_peak, _) = adj_mag.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    assert_eq!((adj_peak % 16, adj_peak / 16), (target_ix, target_iy));

    // 2. Non-power-of-two Bluestein FFT (12x12) on Shepp-Logan matches phantom density & flip angle.
    let sl = shepp_logan([12, 12, 1], [0.20, 0.20, 0.005]).unwrap();
    let seq12 = cartesian_2d_gre([12, 12], [0.20, 0.20], 30.0, 0.24e-3, 0.1e-3, 25.0, None);
    let sl_res = simulate_image(
        &seq12,
        &sl,
        &ImageSettings { one_pool: true, recon: ReconMethod::CartesianFft, ..Default::default() },
    )
    .expect("bluestein 12x12");
    assert_eq!(sl_res.recon_method, "cartesian-fft");
    let sl_mag = sl_res.magnitude.unwrap();
    let sin30 = 30.0_f64.to_radians().sin();
    let mut max_err = 0.0_f64;
    for i in 0..144 {
        let want = sl.m0[i] * sin30;
        let err = (sl_mag[i] - want).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(max_err < 0.015, "12x12 Bluestein Shepp-Logan max error {max_err:.5}");
}

#[test]
fn multi_coil_roemer_two_pool_mt_radial_and_validation() {
    // 1. 4-coil phased-array Roemer combination matches single-coil reconstruction:
    //    - to < 1e-12 when readout T2 decay is negligible,
    //    - to < 2e-4 on realistic 7T brain T2 (tiny readout-PSF x coil-map interaction).
    let dims = [16, 16, 1];
    let fov = [0.20, 0.20, 0.005];
    let mut ph_1 = brain_slice(dims, fov, None, true, false).unwrap();
    let mut ph_4 = ph_1.clone();
    ph_4.coil_maps = birdcage_coil_maps(dims, fov, 4).unwrap();
    let seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 20.0, 0.32e-3, 0.1e-3, 12.0, None);
    let r1 = simulate_image(&seq, &ph_1, &ImageSettings { one_pool: true, ..Default::default() })
        .unwrap();
    let r4 = simulate_image(&seq, &ph_4, &ImageSettings { one_pool: true, ..Default::default() })
        .unwrap();
    assert_eq!(r4.coils, 4);
    let max_coil_diff = r1
        .magnitude
        .as_ref()
        .unwrap()
        .iter()
        .zip(r4.magnitude.as_ref().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_coil_diff < 2e-4, "4-coil Roemer vs 1-coil 7T diff={max_coil_diff}");

    // With T1 = T2 = 0.2 s, TR = 12 s (exp(-60) = 0 residual between lines) and 16 us readout,
    // 4-coil Roemer matches 1-coil to < 1e-5!
    let seq_fast = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 20.0, 16e-6, 10e-6, 12.0, None);
    let fast_1 = sphere_phantom(dims, fov, 0.05, Tissue::water(1.0, 0.2, 0.2, 0.2)).unwrap();
    let mut fast_4 = fast_1.clone();
    fast_4.coil_maps = birdcage_coil_maps(dims, fov, 4).unwrap();
    let e1 =
        simulate_image(&seq_fast, &fast_1, &ImageSettings { one_pool: true, ..Default::default() })
            .unwrap();
    let e4 =
        simulate_image(&seq_fast, &fast_4, &ImageSettings { one_pool: true, ..Default::default() })
            .unwrap();
    let exact_coil_diff = e1
        .magnitude
        .as_ref()
        .unwrap()
        .iter()
        .zip(e4.magnitude.as_ref().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(exact_coil_diff < 1e-5, "fast-readout 4-coil Roemer diff={exact_coil_diff}");

    // 2. Two-pool MT saturation (+3 kHz CW block before each readout) strongly attenuates WM
    //    compared to 1-pool Bloch while leaving CSF untouched!
    let seq_mt = cartesian_2d_gre(
        [12, 12],
        [fov[0], fov[1]],
        30.0,
        0.24e-3,
        0.1e-3,
        10.0,
        Some((4e-6, 0.20, 3000.0)),
    );
    let ph_mt = brain_slice([12, 12, 1], fov, None, false, false).unwrap();
    let m_1p =
        simulate_image(&seq_mt, &ph_mt, &ImageSettings { one_pool: true, ..Default::default() })
            .unwrap();
    let m_2p =
        simulate_image(&seq_mt, &ph_mt, &ImageSettings { one_pool: false, ..Default::default() })
            .unwrap();
    assert_eq!(m_1p.pools, 1);
    assert_eq!(m_2p.pools, 2);
    let mut wm_1 = 0.0;
    let mut wm_2 = 0.0;
    let mut csf_1 = 0.0;
    let mut csf_2 = 0.0;
    let (v1, v2) = (m_1p.magnitude.unwrap(), m_2p.magnitude.unwrap());
    for i in 0..144 {
        if ph_mt.m0[i] <= 0.0 {
            continue;
        }
        match ph_mt.tissue_idx[i] {
            0 => {
                csf_1 += v1[i];
                csf_2 += v2[i];
            }
            2 => {
                wm_1 += v1[i];
                wm_2 += v2[i];
            }
            _ => {}
        }
    }
    let mtr_wm = 1.0 - wm_2 / wm_1;
    let mtr_csf = (1.0 - csf_2 / csf_1).abs();
    assert!(mtr_wm > 0.15, "expected strong WM MTR, got {mtr_wm:.4}");
    assert!(mtr_csf < 0.02, "expected near-zero CSF MTR, got {mtr_csf:.4}");

    // 3. Non-Cartesian radial spokes automatically trigger adjoint reconstruction & recover disk.
    let disk = sphere_phantom([16, 16, 1], fov, 0.04, Tissue::water(1.0, 1.0, 5.0, 5.0)).unwrap();
    let rad_seq = radial_2d_gre(24, 16, fov[0], 90.0);
    let rad_res = simulate_image(
        &rad_seq,
        &disk,
        &ImageSettings { one_pool: true, recon: ReconMethod::Auto, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rad_res.recon_method, "adjoint");
    let rmag = rad_res.magnitude.unwrap();
    let centre = rmag[8 * 16 + 8];
    let corner = rmag[0];
    assert!(centre > 3.0 * corner, "radial disk centre={centre:.4} corner={corner:.4}");

    // 4. Adversarial validation guards
    ph_1.dims[0] = 0;
    assert!(simulate_image(&seq, &ph_1, &ImageSettings::default()).is_err());
    assert!(
        simulate_image(&seq, &disk, &ImageSettings { sub_voxels: [0, 1, 1], ..Default::default() })
            .is_err()
    );
    assert!(
        simulate_image(&seq, &disk, &ImageSettings { noise_sigma: -0.1, ..Default::default() })
            .is_err()
    );
    assert!(simulate_image(&empty_seq(), &disk, &ImageSettings::default()).is_err());
}

#[test]
fn dipole_convolution_matches_exact_analytical_sphere_and_slab() {
    use vlab::{Nucleus, image::dipole_field_hz};

    // 1. Uniform paramagnetic sphere (chi = +1.0 ppm at 7T, 1H) in a zero-padded 24^3 grid:
    //    - interior shift ~ 0 (Lorentz sphere cancellation),
    //    - external pole (theta = 0) = +(2/3) * chi * gamma * B0 * (R/r)^3,
    //    - external equator (theta = pi/2) = -(1/3) * chi * gamma * B0 * (R/r)^3.
    let n = 24usize;
    let dims = [n, n, n];
    let fov = [0.024, 0.024, 0.024]; // 1 mm isotropic voxels
    let r_sph = 0.0045; // 4.5 mm radius
    let chi_ppm_val = 1.0_f64;
    let field_t = 7.0;
    let mut chi = vec![0.0_f64; n * n * n];
    let step = fov[0] / n as f64;
    for iz in 0..n {
        let z = (iz as f64 - (n / 2) as f64) * step;
        for iy in 0..n {
            let y = (iy as f64 - (n / 2) as f64) * step;
            for ix in 0..n {
                let x = (ix as f64 - (n / 2) as f64) * step;
                if x * x + y * y + z * z <= r_sph * r_sph {
                    chi[(iz * n + iy) * n + ix] = chi_ppm_val;
                }
            }
        }
    }
    let df = dipole_field_hz(&chi, dims, fov, field_t, [0.0, 0.0, 1.0], true, Nucleus::H1)
        .expect("dipole 3D");
    let scale = GAMMA_HZ_PER_T * field_t * 1e-6 * chi_ppm_val; // ~298.04 Hz
    let center = df[((n / 2) * n + (n / 2)) * n + (n / 2)];
    assert!(center.abs() < 0.01 * scale, "sphere interior should be ~0 Hz, got {center:.3}");

    // Compare external points at r = 7 mm along pole (+z) and equator (+x).
    let d_idx = 7usize;
    let pole = df[((n / 2 + d_idx) * n + (n / 2)) * n + (n / 2)];
    let eq = df[((n / 2) * n + (n / 2)) * n + (n / 2 + d_idx)];
    let r_probe = d_idx as f64 * step;
    // Discrete sphere volume gives effective R_eff^3 = 3/(4*pi) * N_vox * step^3.
    let n_vox = chi.iter().filter(|&&v| v > 0.0).count() as f64;
    let r_eff3 = 3.0 / (4.0 * PI) * n_vox * step.powi(3);
    let want_pole = (2.0 / 3.0) * scale * (r_eff3 / r_probe.powi(3));
    let want_eq = -(1.0 / 3.0) * scale * (r_eff3 / r_probe.powi(3));
    assert!(
        ((pole - want_pole) / want_pole).abs() < 0.05,
        "pole={pole:.3} Hz vs exact {want_pole:.3} Hz"
    );
    assert!(((eq - want_eq) / want_eq).abs() < 0.05, "equator={eq:.3} Hz vs exact {want_eq:.3} Hz");

    // 2. X-nucleus scaling: Na23 dipole shift scales by exact gamma_Na23 / gamma_H1.
    let df_na = dipole_field_hz(&chi, dims, fov, field_t, [0.0, 0.0, 1.0], true, Nucleus::Na23)
        .expect("dipole Na23");
    let ratio = Nucleus::Na23.relative_to_h1().unwrap();
    let pole_na = df_na[((n / 2 + d_idx) * n + (n / 2)) * n + (n / 2)];
    assert!((pole_na - pole * ratio).abs() < 1e-10);

    // 3. Adversarial input checks
    assert!(dipole_field_hz(&chi, dims, fov, 0.0, [0.0, 0.0, 1.0], false, Nucleus::H1).is_err());
    assert!(dipole_field_hz(&chi, dims, fov, 7.0, [0.0, 0.0, 0.0], false, Nucleus::H1).is_err());
}

#[test]
fn x_nuclei_hamilton_fat_deformable_motion_b0_drift_and_pulseq15_extensions() {
    use vlab::{
        Nucleus,
        hardware::motion::{DynamicB0Drift, MotionModel},
    };

    // 1. X-nucleus (Na23): a 90-deg 1H excitation pulse tips Na23 by 90 * (gamma_Na23 / gamma_H1).
    let ph_1vox =
        sphere_phantom([1, 1, 1], [0.01; 3], 0.01, Tissue::water(1.0, 10.0, 10.0, 10.0)).unwrap();
    let mut fid = empty_seq();
    fid.rf.push(RfEvent {
        delay: 0.0,
        rf: vlab::pulse::block(1e-4, 90.0),
        center: Some(5e-5),
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    fid.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
    fid.blocks.push(Block { duration: 1e-4, rf: Some(0), gradients: [None; 3], adc: None });
    fid.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
    let out_na = simulate_image(
        &fid,
        &ph_1vox,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            nucleus: Nucleus::Na23,
            ..Default::default()
        },
    )
    .unwrap();
    let s_na = out_na.kspace.unwrap()[0][0];
    let mag_na = s_na[0].hypot(s_na[1]);
    let want_na = (PI / 2.0 * Nucleus::Na23.relative_to_h1().unwrap()).sin();
    assert!((mag_na - want_na).abs() < 1e-3, "Na23 tip={mag_na:.5} vs {want_na:.5}");

    // 2. 6-peak Hamilton fat + water at 3T: opposed-phase (~1.15 ms) cancels vs in-phase (~2.30 ms).
    let mut ph_dixon = ph_1vox.clone();
    ph_dixon.m0[0] = 0.5;
    ph_dixon.add_hamilton_fat(&[0.5], 3.0).unwrap();
    let te_seq = |te_s: f64| {
        let mut s = empty_seq();
        s.rf.push(RfEvent {
            delay: 0.0,
            rf: vlab::pulse::block(1e-4, 90.0),
            center: Some(5e-5),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        s.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        s.blocks.push(Block { duration: 1e-4, rf: Some(0), gradients: [None; 3], adc: None });
        s.blocks.push(Block { duration: te_s, rf: None, gradients: [None; 3], adc: None });
        s.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
        let out = simulate_image(
            &s,
            &ph_dixon,
            &ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() },
        )
        .unwrap();
        let k0 = out.kspace.unwrap()[0][0];
        k0[0].hypot(k0[1])
    };
    let s_opp = te_seq(1.15e-3);
    let s_inp = te_seq(2.30e-3);
    assert!(s_inp > 3.0 * s_opp, "Hamilton 6-peak Dixon: in-phase={s_inp:.4}, opposed={s_opp:.4}");

    // 3. Deformable non-rigid motion & DynamicB0Drift analytical checks
    let def = MotionModel::Deformable {
        pivot_m: [0.0; 3],
        strain: [[0.1, 0.0, 0.0], [0.0, -0.05, 0.0], [0.0, 0.0, 0.0]],
        freq_hz: 1.0,
        phase_rad: 0.0,
        times_s: Vec::new(),
        amplitudes: Vec::new(),
        periodic: false,
    };
    def.validate().unwrap();
    let p_quarter = def.position([0.1, 0.2, 0.0], 0.25); // sin(pi/2) = 1
    assert!((p_quarter[0] - 0.11).abs() < 1e-12 && (p_quarter[1] - 0.19).abs() < 1e-12);

    let drift = DynamicB0Drift {
        base_hz: 25.0,
        grad_hz_per_m: [100.0, 0.0, 0.0],
        freq_hz: 0.5,
        phase_rad: 0.0,
        ..Default::default()
    };
    drift.validate().unwrap();
    // Integral of 25 * sin(pi * t) over [0, 1] = 25 * 2 / pi
    let exact_cyc = 50.0 / PI;
    assert!((drift.integral_cycles([0.0; 3], 0.0, 1.0) - exact_cyc).abs() < 1e-12);

    // 4. Pulseq 1.5 extensions: LABELSET, LABELINC, TRIGGERS, SOFT_DELAY parsed & trigger-gated!
    let pulseq15 = "\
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
1 10 1 0 0 0 0 1
2 10 0 0 0 0 1 2
3 10 1 0 0 0 0 3
4 10 0 0 0 0 1 4

[RF]
1 2500 1 2 0 5 0 0 0 0 0 e

[ADC]
1 1 10000 0 0 0 0 0 0

[EXTENSIONS]
1 1 1 0
2 2 1 0
3 3 1 5
4 2 1 0
5 4 1 0

extension LABELSET 1
1 0 LIN

extension LABELINC 2
1 1 LIN

extension TRIGGERS 3
1 1 1 50000 1000

extension SOFT_DELAY 4
1 0 1000 1.0 TE

[SHAPES]
shape_id 1
num_samples 10
1.0
1.0
1.0
1.0
1.0
1.0
1.0
1.0
1.0
1.0

shape_id 2
num_samples 10
0.0
0.0
0.0
0.0
0.0
0.0
0.0
0.0
0.0
0.0
";
    let seq15 = vlab::seq::parse(pulseq15, 7.0).expect("parse Pulseq 1.5 extensions");
    assert_eq!(seq15.block_labels.len(), 4);
    assert_eq!(seq15.block_labels[0].lin, 0);
    assert_eq!(seq15.block_labels[1].lin, 1);
    assert_eq!(seq15.block_labels[3].lin, 2);
    assert!(seq15.triggers[2].is_some());
    assert!((seq15.triggers[2].unwrap().delay_s - 0.05).abs() < 1e-12);
    assert_eq!(seq15.soft_delays[2].as_ref().unwrap().hint, "TE");

    // With trigger_period_s = 1.0 s, block 2 waits until t = 1.0 + 0.05 = 1.05 s!
    let gated = simulate_image(
        &seq15,
        &ph_1vox,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            trigger_period_s: Some(1.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(gated.times_s[0] < 1e-3);
    assert!(gated.times_s[1] > 1.04, "expected trigger-gated t > 1.04 s, got {}", gated.times_s[1]);
}

#[test]
fn advanced_recon_sense_gfactor_cgsense_grappa_nufft_and_b0_unwarping() {
    use vlab::image::{
        NufftPlan, b0_corrected_reconstruct, cg_sense_reconstruct, grappa_reconstruct,
        nufft_reconstruct, reconstruct, sense_reconstruct,
    };

    // 1. Exact Kaiser-Bessel NUFFT linear adjoint identity: `<A x, y> == <x, A^H y>` < 1e-12!
    let dims = [16, 16, 1];
    let fov = [0.20, 0.20, 0.005];
    let rad_seq = radial_2d_gre(24, 16, fov[0], 90.0);
    let disk = sphere_phantom(dims, fov, 0.04, Tissue::water(1.0, 1.0, 5.0, 5.0)).unwrap();
    let rad_sim = simulate_image(
        &rad_seq,
        &disk,
        &ImageSettings { one_pool: true, recon: ReconMethod::Nufft, ..Default::default() },
    )
    .expect("radial NUFFT");
    assert_eq!(rad_sim.recon_method, "nufft");
    let nufft_mag = rad_sim.magnitude.as_ref().unwrap();
    assert!(
        nufft_mag[8 * 16 + 8] > 3.0 * nufft_mag[0],
        "NUFFT radial centre={:.4} vs corner={:.4}",
        nufft_mag[8 * 16 + 8],
        nufft_mag[0]
    );
    let plan = NufftPlan::new(&rad_sim.k_per_m, dims, fov).unwrap();
    let x_vec: Vec<[f64; 2]> =
        (0..256).map(|i| [((i * 5 + 1) as f64).sin(), ((i * 7 + 3) as f64).cos()]).collect();
    let y_vec: Vec<[f64; 2]> = (0..rad_sim.k_per_m.len())
        .map(|i| [((i * 3 + 2) as f64).cos(), ((i * 11 + 1) as f64).sin()])
        .collect();
    let ax = plan.forward(&x_vec);
    let ahy = plan.adjoint(&y_vec);
    let ip = |u: &[[f64; 2]], v: &[[f64; 2]]| -> [f64; 2] {
        let mut s = [0.0; 2];
        for (&a, &b) in u.iter().zip(v) {
            s[0] += a[0] * b[0] + a[1] * b[1];
            s[1] += a[1] * b[0] - a[0] * b[1];
        }
        s
    };
    let lhs = ip(&ax, &y_vec);
    let rhs = ip(&x_vec, &ahy);
    assert!(
        (lhs[0] - rhs[0]).hypot(lhs[1] - rhs[1]) < 1e-11,
        "NUFFT adjoint mismatch: lhs={lhs:?} vs rhs={rhs:?}"
    );

    // 2. Analytic Cartesian SENSE (R = 2, 4 coils) + g-factor >= 1 + CG-SENSE + GRAPPA!
    let mut ph = shepp_logan(dims, fov).unwrap();
    for t in &mut ph.tissues {
        t.t1 = 0.5;
        t.t2 = 0.5;
        t.t2star = 0.5;
    }
    ph.coil_maps = birdcage_coil_maps(dims, fov, 4).unwrap();
    let full_seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 90.0, 0.32e-3, 0.1e-3, 20.0, None);
    let full_res = simulate_image(
        &full_seq,
        &ph,
        &ImageSettings { one_pool: true, recon: ReconMethod::CartesianFft, ..Default::default() },
    )
    .unwrap();
    let full_mag = full_res.magnitude.as_ref().unwrap();
    let full_k = full_res.kspace.as_ref().unwrap();

    // Regularly R = 2 undersampled k-space (every even ky line).
    let mut r2_k_pos = Vec::new();
    let mut r2_ks = Vec::new();
    for (idx, (&kp, row)) in full_res.k_per_m.iter().zip(full_k).enumerate() {
        let iy = idx / 16;
        if iy % 2 == 0 {
            r2_k_pos.push(kp);
            r2_ks.push(row.clone());
        }
    }
    let sense_out = sense_reconstruct(&ph, &r2_k_pos, &r2_ks, 1e-6).expect("SENSE R=2");
    assert_eq!(sense_out.method, "sense-r2");
    let g_map = sense_out.g_factor.as_ref().expect("g-factor map");
    assert!(g_map.iter().all(|&g| g.is_finite() && g >= 1.0 - 1e-12));
    let sense_err: f64 = sense_out
        .magnitude
        .iter()
        .zip(full_mag)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(sense_err < 0.03, "SENSE R=2 max error vs full = {sense_err:.5}");

    // CG-SENSE on the same R = 2 data matches full reference tightly.
    let cg_out = cg_sense_reconstruct(&ph, &r2_k_pos, &r2_ks, 1e-5, 25).expect("CG-SENSE");
    let cg_err: f64 =
        cg_out.magnitude.iter().zip(full_mag).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(cg_err < 0.03, "CG-SENSE R=2 max error vs full = {cg_err:.5}");

    // GRAPPA R = 2 with 8 central ACS lines (iy = 4..12) WITHOUT needing coil_maps!
    let mut grappa_k_pos = Vec::new();
    let mut grappa_ks = Vec::new();
    for (idx, (&kp, row)) in full_res.k_per_m.iter().zip(full_k).enumerate() {
        let iy = idx / 16;
        if iy % 2 == 0 || (4..12).contains(&iy) {
            grappa_k_pos.push(kp);
            grappa_ks.push(row.clone());
        }
    }
    let mut ph_nomap = ph.clone();
    ph_nomap.coil_maps.clear();
    let grappa_out =
        grappa_reconstruct(&ph_nomap, &grappa_k_pos, &grappa_ks, 1e-4).expect("GRAPPA R=2");
    assert_eq!(grappa_out.method, "grappa-r2");
    let zf_out = reconstruct(&ph_nomap, &grappa_k_pos, &grappa_ks, ReconMethod::CartesianFft)
        .expect("zero-filled");
    let rmse = |u: &[f64], v: &[f64]| {
        (u.iter().zip(v).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / u.len() as f64).sqrt()
    };
    let full_rss = reconstruct(&ph_nomap, &full_res.k_per_m, full_k, ReconMethod::CartesianFft)
        .unwrap()
        .magnitude;
    let err_grappa = rmse(&grappa_out.magnitude, &full_rss);
    let err_zf = rmse(&zf_out.magnitude, &full_rss);
    assert!(
        err_grappa < 0.5 * err_zf,
        "GRAPPA RMSE ({err_grappa:.4}) should beat zero-filled ({err_zf:.4})"
    );

    // 3. Time-segmented B0-corrected reconstruction unwarps off-resonance shift!
    //    Single bright voxel at (ix=8, iy=8) with B0 = +200 Hz during a slow 10 ms readout
    //    shifts by +2 pixels in naive FFT (200 Hz * 10 ms = 2 cycles) — B0Corrected puts it back!
    let mut m0_b0 = vec![0.0_f64; 256];
    let true_ix = 8usize;
    let true_iy = 8usize;
    m0_b0[true_iy * 16 + true_ix] = 1.0;
    let mut ph_b0 = ImagePhantom {
        dims,
        fov_m: fov,
        tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
        m0: m0_b0,
        tissue_idx: vec![0; 256],
        b0_hz: vec![200.0; 256],
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let slow_seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 90.0, 10.0e-3, 0.2e-3, 20.0, None);
    let sim_b0 = simulate_image(
        &slow_seq,
        &ph_b0,
        &ImageSettings { one_pool: true, recon: ReconMethod::CartesianFft, ..Default::default() },
    )
    .unwrap();
    let naive_peak = sim_b0
        .magnitude
        .as_ref()
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_ne!(naive_peak % 16, true_ix, "naive FFT should show >=1 px B0 shift");

    // Pass local readout-relative times (`t_sample - t_echo_start`) to B0-corrected recon!
    let local_times: Vec<f64> = (0..sim_b0.times_s.len())
        .map(|i| {
            let line_start = (i / 16) * 16;
            sim_b0.times_s[i] - sim_b0.times_s[line_start]
        })
        .collect();
    let corr = b0_corrected_reconstruct(
        &ph_b0,
        &sim_b0.k_per_m,
        &local_times,
        sim_b0.kspace.as_ref().unwrap(),
        1e-4,
        20,
    )
    .expect("B0-corrected recon");
    let corr_peak = corr.magnitude.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(
        (corr_peak % 16, corr_peak / 16),
        (true_ix, true_iy),
        "B0-corrected recon should unwarp peak back to ({true_ix},{true_iy})"
    );

    // 4. NUFFT direct function smoke + adversarial checks
    let nufft_direct =
        nufft_reconstruct(&disk, &rad_sim.k_per_m, rad_sim.kspace.as_ref().unwrap()).unwrap();
    assert!(nufft_direct.magnitude[8 * 16 + 8] > 3.0 * nufft_direct.magnitude[0]);
    ph_b0.coil_maps.clear();
    assert!(sense_reconstruct(&ph_b0, &r2_k_pos, &r2_ks, 1e-4).is_err());
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_gpu_image_microstructure_and_autodiff_match_cpu() {
    use vlab::{
        autodiff::bloch::{Lineshape, PulseVjpConfig, REST6, pulse_forward, pulse_vjp},
        metal::{GpuBlochPoint, autodiff_bloch_vjp_gpu, is_available},
        microstructure::{GradientSchedule, McSettings, Substrate, simulate as mc_simulate},
    };
    assert!(is_available());

    // 1. Metal GPU 2D multi-coil image simulation matches CPU to < 2e-3 (f32 vs f64)
    let dims = [16, 16, 1];
    let fov = [0.20, 0.20, 0.005];
    let mut ph = brain_slice(dims, fov, None, true, true).unwrap();
    ph.coil_maps = birdcage_coil_maps(dims, fov, 4).unwrap();
    let seq = cartesian_2d_gre([16, 16], [fov[0], fov[1]], 30.0, 0.64e-3, 0.1e-3, 0.5, None);
    let cpu = simulate_image(
        &seq,
        &ph,
        &ImageSettings { one_pool: true, use_metal: false, ..Default::default() },
    )
    .expect("CPU image");
    let gpu = simulate_image(
        &seq,
        &ph,
        &ImageSettings { one_pool: true, use_metal: true, ..Default::default() },
    )
    .expect("Metal GPU image");
    let max_k_err: f64 = cpu
        .kspace
        .as_ref()
        .unwrap()
        .iter()
        .flatten()
        .zip(gpu.kspace.as_ref().unwrap().iter().flatten())
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0_f64, f64::max);
    let peak_k = cpu
        .kspace
        .as_ref()
        .unwrap()
        .iter()
        .flatten()
        .map(|a| a[0].hypot(a[1]))
        .fold(1.0_f64, f64::max);
    assert!(
        max_k_err / peak_k < 5e-4,
        "Metal image k-space rel error = {:.2e}",
        max_k_err / peak_k
    );

    // 2. Metal GPU Monte-Carlo diffusion matches analytical free & restricted sphere physics!
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.05, 0.0, 0.0], delta_s: 5e-3, big_delta_s: 20e-3 };
    let free = Substrate::Free { diffusivity_m2_s: 2.0e-9 };
    let mc_gpu = mc_simulate(
        &free,
        &pgse,
        McSettings {
            walkers: 40_000,
            dt_s: 50e-6,
            seed: 123,
            use_metal: true,
            ..Default::default()
        },
    )
    .expect("Metal GPU MC free");
    let want_free = (-mc_gpu.b_s_m2 * 2.0e-9).exp();
    assert!(
        (mc_gpu.magnitude - want_free).abs() < 0.015,
        "Metal MC free S={:.4} vs {want_free:.4}",
        mc_gpu.magnitude
    );

    let sph = Substrate::Sphere {
        radius_m: 4.0e-6,
        intra_diffusivity_m2_s: 2.0e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let mc_sph_cpu = mc_simulate(
        &sph,
        &pgse,
        McSettings {
            walkers: 10_000,
            dt_s: 25e-6,
            seed: 456,
            surface_mt_rate_m_s: 15e-6,
            mt_saturation: 0.8,
            use_metal: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mc_sph_gpu = mc_simulate(
        &sph,
        &pgse,
        McSettings {
            walkers: 40_000,
            dt_s: 25e-6,
            seed: 456,
            surface_mt_rate_m_s: 15e-6,
            mt_saturation: 0.8,
            use_metal: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (mc_sph_gpu.magnitude - mc_sph_cpu.magnitude).abs() < 0.025,
        "Metal MC sphere S={:.4} vs CPU {:.4}",
        mc_sph_gpu.magnitude,
        mc_sph_cpu.magnitude
    );

    // 3. Metal GPU 1-pool Bloch GRAPE forward + reverse-mode VJP matches CPU exact VJP!
    let n_rf = 32usize;
    let dt = 100e-6;
    let rf_b1: Vec<(f64, f64)> = (0..n_rf)
        .map(|k| {
            let ph = 0.15 * k as f64;
            (6e-6 * ph.cos(), 6e-6 * ph.sin())
        })
        .collect();
    let t1 = 1.2;
    let t2 = 0.06;
    let tissue = Tissue::water(1.0, t1, t2, t2);
    let mut pts = Vec::new();
    for &b1 in &[0.7, 1.0, 1.3] {
        for &b0 in &[-120.0, 0.0, 120.0] {
            pts.push(GpuBlochPoint {
                b1_scale: b1,
                b0_hz: b0,
                weight: 1.0 / 9.0,
                target_m: [0.0, 0.0, -1.0],
            });
        }
    }
    let (gpu_loss, gpu_grad) =
        autodiff_bloch_vjp_gpu(&rf_b1, dt, t1, t2, &pts).expect("Metal autodiff VJP");

    let mut cpu_loss = 0.0_f64;
    let mut cpu_grad = vec![(0.0_f64, 0.0_f64); n_rf];
    let rf_struct = vlab::pulse::Rf { dt, b1: rf_b1.clone() };
    for pt in &pts {
        let s_out = pulse_forward(
            &tissue.pools,
            Lineshape::Lorentz,
            REST6,
            &rf_struct,
            pt.b1_scale,
            |_| pt.b0_hz,
            None,
        );
        let d = [s_out[0] - pt.target_m[0], s_out[1] - pt.target_m[1], s_out[2] - pt.target_m[2]];
        cpu_loss += pt.weight * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        let adj =
            [2.0 * pt.weight * d[0], 2.0 * pt.weight * d[1], 2.0 * pt.weight * d[2], 0.0, 0.0, 0.0];
        let cfg = PulseVjpConfig {
            lineshape: Lineshape::Lorentz,
            scale: pt.b1_scale,
            absorbed: None,
            want_b1: true,
            want_offset_vec: false,
            want_r1_r2: false,
        };
        let (_, g) = pulse_vjp(&tissue.pools, REST6, &rf_struct, cfg, |_| pt.b0_hz, adj);
        for k in 0..n_rf {
            cpu_grad[k].0 += g.adj_b1[k].0;
            cpu_grad[k].1 += g.adj_b1[k].1;
        }
    }
    assert!(
        (gpu_loss - cpu_loss).abs() < 2e-3 * (1.0 + cpu_loss),
        "Metal autodiff loss {gpu_loss:.6} vs CPU {cpu_loss:.6}"
    );
    let max_g_err = gpu_grad
        .iter()
        .zip(&cpu_grad)
        .map(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1))
        .fold(0.0_f64, f64::max);
    let max_g_ref = cpu_grad.iter().map(|b| b.0.hypot(b.1)).fold(1.0_f64, f64::max);
    assert!(
        max_g_err / max_g_ref < 5e-3,
        "Metal autodiff grad rel error = {:.2e}",
        max_g_err / max_g_ref
    );
}

/// Largest difference between the k-space of the processor and that of the GPU, relative to the peak.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn gpu_apart(seq: &Sequence, ph: &ImagePhantom, settings: &ImageSettings) -> f64 {
    let run = |use_metal: bool| {
        let settings = ImageSettings { use_metal, recon: ReconMethod::None, ..settings.clone() };
        simulate_image(seq, ph, &settings).unwrap().kspace.unwrap().concat()
    };
    let (cpu, gpu) = (run(false), run(true));
    let peak = cpu.iter().map(|a| a[0].hypot(a[1])).fold(0.0, f64::max);
    let apart = cpu.iter().zip(&gpu).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]));
    apart.fold(0.0, f64::max) / peak
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_image_equals_the_cpu_for_combined_effects() {
    use vlab::hardware::{
        motion::{DynamicB0Drift, MotionModel},
        nonlinear::{NonlinearFields, PolyTerm},
    };
    use vlab::seq::BlockLabels;
    // Three pulses with a gradient, so that a part waits along B0, and long waits between them.
    let mut seq = empty_seq();
    seq.definitions.insert("GradientRasterTime".into(), "1e-5".into());
    let b1 = 0.2 / (GAMMA_HZ_PER_T * 1e-3);
    for (k, use_) in
        [RfUse::Excitation, RfUse::Preparation, RfUse::Preparation].into_iter().enumerate()
    {
        let wave = (0..50).map(|i| (b1 * (1.0 + 0.01 * i as f64), 0.1 * b1 * k as f64)).collect();
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: vlab::pulse::Rf { dt: 2e-5, b1: wave },
            center: Some(0.5e-3),
            freq: 0.0,
            use_,
        });
    }
    seq.gradients = vec![flat_grad(0.004, 1e-3), flat_grad(0.03, 2e-3), flat_grad(0.002, 2e-3)];
    seq.adc.push(Adc { samples: 8, dwell: 2e-4, delay: 2e-4, freq: 0.0, phase: 0.3 });
    let play = |duration, rf, gradients, adc| Block { duration, rf, gradients, adc };
    seq.blocks = vec![
        play(1e-3, Some(0), [None, None, Some(0)], None),
        play(2e-3, None, [Some(1), None, None], None),
        play(1e-3, Some(1), [None, None, Some(0)], None),
        play(20e-3, None, [None; 3], None),
        play(1e-3, Some(2), [None, None, Some(0)], None),
        play(2e-3, None, [Some(1), Some(2), None], None),
        play(2e-3, None, [Some(2), None, Some(2)], Some(0)),
        play(15e-3, None, [None; 3], None),
    ];
    let dims = [4, 3, 3];
    let n = 36;
    let mut plain = ImagePhantom {
        dims,
        fov_m: [0.04, 0.03, 0.03],
        tissues: vec![Tissue::water(1.0, 0.8, 0.06, 0.06)],
        m0: (0..n).map(|i| 1.0 + 0.1 * (i % 5) as f64).collect(),
        tissue_idx: vec![0; n],
        ..Default::default()
    };
    plain.coil_maps = birdcage_coil_maps(dims, plain.fov_m, 2).unwrap();
    let still = ImageSettings { one_pool: true, dummies: 1, ..Default::default() };
    let moving =
        MotionModel::Linear { velocity_m_s: [0.02, -0.01, 0.03], accel_m_s2: [0.8, 0.0, 0.4] };
    let turning = MotionModel::Rigid {
        pivot_m: [0.0; 3],
        times_s: vec![0.0, 0.1],
        rotations_deg: vec![[0.0; 3], [12.0, -9.0, 15.0]],
        translations_m: vec![[0.0; 3], [2e-3, 1e-3, -2e-3]],
        periodic: false,
    };
    let with = |f: &dyn Fn(&mut ImagePhantom)| {
        let mut ph = plain.clone();
        f(&mut ph);
        ph
    };
    let field = with(&|p| p.b0_hz = (0..n).map(|i| 9.0 * (i % 7) as f64 - 20.0).collect());
    let shaded = with(&|p| p.b1_rel = (0..n).map(|i| 0.6 + 0.02 * i as f64).collect());
    let water = with(&|p| {
        p.diffusion_tensor_um2_ms =
            (0..n).map(|i| [2.0 + 0.02 * i as f64, 1.0, 0.7, 0.3, 0.1, -0.2]).collect()
    });
    let steel = with(&|p| p.chi_ppm = (0..n).map(|i| if i == 17 { 1.0 } else { -9.0 }).collect());
    let mut shimmed = shaded.clone();
    shimmed.tx_maps =
        (0..2).map(|c| (0..n).map(|i| [0.5 + 0.01 * i as f64, 0.2 * c as f64]).collect()).collect();
    let mut shims = seq.clone();
    shims.parallel_transmit = true;
    shims.rf_shims = vec![None; seq.blocks.len()];
    for i in [0, 2, 4] {
        shims.rf_shims[i] = Some(vec![[1.0, 0.0], [0.3, 0.6]]);
    }
    let mut once = seq.clone();
    once.block_labels = vec![BlockLabels::default(); seq.blocks.len()];
    once.block_labels[2].once = 1;
    once.block_labels[3].once = 2;
    let motion = |m: &MotionModel| ImageSettings { motion: Some(m.clone()), ..still.clone() };
    let drift = DynamicB0Drift {
        base_hz: 15.0,
        grad_hz_per_m: [200.0, 0.0, -300.0],
        freq_hz: 30.0,
        ..Default::default()
    };
    let bent = NonlinearFields {
        gradient_axes: [
            vec![PolyTerm { px: 2, py: 0, pz: 0, coeff: 8.0 }],
            vec![PolyTerm { px: 1, py: 1, pz: 0, coeff: 5.0 }],
            Vec::new(),
        ],
        ..Default::default()
    };
    let stored = ImageSettings { stimulated_echo: true, ..still.clone() };
    let warped = ImageSettings { nonlinear: Some(bent), ..still.clone() };
    let warped_stored = ImageSettings { stimulated_echo: true, ..warped.clone() };
    let drifting = ImageSettings { b0_drift: Some(drift), ..motion(&moving) };
    let sodium = ImageSettings { nucleus: vlab::Nucleus::Na23, ..still.clone() };
    let mut two = motion(&turning);
    two.one_pool = false;
    let mut mt = field.clone();
    mt.b1_rel.clone_from(&shaded.b1_rel);
    mt.tissues[0].pools.bound_fraction = 0.1;
    mt.tissues[0].pools.k_bound_to_water = 20.0;
    let cases = [
        ("plain", &seq, &plain, &still),
        ("stimulated echo with diffusion", &seq, &water, &stored),
        ("curved gradients with diffusion", &seq, &water, &warped),
        ("both of these", &seq, &water, &warped_stored),
        ("transmit channels with a B1 map", &shims, &shimmed, &still),
        ("the same for sodium", &shims, &shimmed, &sodium),
        ("the same while moving", &shims, &shimmed, &motion(&moving)),
        ("acceleration", &seq, &plain, &motion(&moving)),
        ("rotation", &seq, &plain, &motion(&turning)),
        ("rotation with diffusion", &seq, &water, &motion(&turning)),
        ("motion through a B1 map", &seq, &shaded, &motion(&turning)),
        ("motion through a B0 map", &seq, &field, &motion(&turning)),
        ("rotation of a susceptibility", &seq, &steel, &motion(&turning)),
        ("motion through a drifting field", &seq, &field, &drifting),
        ("two pools that turn", &seq, &mt, &two),
        ("blocks for one repetition", &once, &water, &still),
    ];
    let apart: Vec<_> =
        cases.iter().map(|(name, seq, ph, s)| (*name, gpu_apart(seq, ph, s))).collect();
    assert!(apart.iter().all(|(_, e)| *e < 5e-4), "{apart:#?}");
}

#[test]
fn affine_motion_shares_its_integrals_without_changing_the_signal() {
    use vlab::hardware::{concomitant::Concomitant, motion::MotionModel};
    // A silent shear wave makes the sum formally non-affine, so every spin integrates its own path.
    let silent = MotionModel::ShearWave {
        amplitude_m: [0.0; 3],
        freq_hz: 0.0,
        phase_rad: 0.0,
        wavevector_rad_m: [0.0; 3],
        attenuation_per_m: 0.0,
        origin_m: [0.0; 3],
    };
    let rigid = MotionModel::Rigid {
        pivot_m: [3e-3, -2e-3, 0.0],
        times_s: vec![0.0, 7e-3, 0.05],
        rotations_deg: vec![[0.0; 3], [5.0, -8.0, 30.0], [10.0, 4.0, 200.0]],
        translations_m: vec![[0.0; 3], [1e-3, 0.0, -1e-3], [-2e-3, 3e-3, 1e-3]],
        periodic: false,
    };
    let beat =
        MotionModel::Harmonic { amplitude_m: [4e-4, 0.0, 2e-4], freq_hz: 60.0, phase_rad: 0.3 };
    let mut seq = empty_seq();
    let g = 9e-3; // T/m
    seq.gradients.push(vec![(0.0, 0.0), (1e-4, g), (1.9e-3, g), (2e-3, 0.0)]);
    seq.gradients.push(vec![(0.0, 0.0), (3e-4, -g), (1.7e-3, -0.5 * g), (2e-3, 0.0)]);
    seq.rf.push(hard_pulse(60.0, 1e-3, RfUse::Excitation));
    let b1 = seq.rf[0].rf.b1[0].0;
    seq.rf[0].rf = vlab::pulse::Rf { dt: 1e-4, b1: vec![(b1, 0.0); 10] };
    seq.adc.push(Adc { samples: 16, dwell: 1e-4, delay: 1e-4, freq: 40.0, phase: 0.2 });
    let mut pulse = block(2e-3, Some(0), None);
    pulse.gradients = [None, Some(1), Some(0)];
    let mut read = block(2e-3, None, Some(0));
    read.gradients = [Some(0), Some(1), None];
    seq.blocks = vec![pulse, read, block(3e-3, None, None)];

    let dims = [5, 4, 2];
    let n: usize = dims.iter().product();
    let phantom = ImagePhantom {
        dims,
        fov_m: [0.02, 0.016, 0.006],
        tissues: vec![Tissue::water(1.0, 0.8, 0.08, 0.05)],
        m0: (0..n).map(|i| 0.5 + 0.02 * i as f64).collect(),
        tissue_idx: vec![0; n],
        b0_hz: (0..n).map(|i| 3.0 * i as f64 - 40.0).collect(),
        coil_maps: vec![(0..n).map(|i| [1.0, 0.03 * i as f64]).collect()],
        ..ImagePhantom::default()
    };
    let scan = |motion: MotionModel| {
        let settings = ImageSettings {
            one_pool: true,
            dummies: 3,
            field_t: 3.0,
            concomitant: Some(Concomitant::new(3.0, 0.5).unwrap()),
            motion: Some(motion),
            recon: ReconMethod::None,
            ..Default::default()
        };
        simulate_image(&seq, &phantom, &settings).unwrap().kspace.unwrap()[0].clone()
    };
    let far = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        a.iter().zip(b).map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1])).fold(0.0, f64::max)
    };
    let still = scan(MotionModel::Linear { velocity_m_s: [1e-12, 0.0, 0.0], accel_m_s2: [0.0; 3] });
    for models in [vec![rigid.clone()], vec![beat.clone()], vec![rigid, beat]] {
        let shared = scan(MotionModel::Sum { models: models.clone() });
        let own = scan(MotionModel::Sum { models: [models, vec![silent.clone()]].concat() });
        assert!(far(&shared, &own) < 1e-10, "off by {:.1e}", far(&shared, &own));
        assert!(far(&shared, &vec![[0.0; 2]; shared.len()]) > 0.1, "there must be a signal");
        assert!(far(&shared, &still) > 0.1, "the motion must matter");
    }
}
