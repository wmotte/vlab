//! Monte Carlo walkers on the GPU against the CPU and against a uniform filling.

use vlab::microstructure::{CylinderSpec, GradientSchedule, McSettings, Substrate, simulate};

/// Walkers on the GPU stay uniform inside a sphere or cylinder and meet the wall as often as on the
/// CPU, also with steps that are not small against the radius.
#[test]
fn metal_walkers_reflect_as_on_the_cpu() {
    let pgse = GradientSchedule::Pgse { g_t_m: [0.3, 0.0, 0.0], delta_s: 5e-3, big_delta_s: 20e-3 };
    let set = McSettings { walkers: 100_000, dt_s: 25e-6, seed: 5, ..Default::default() };
    let run = |s: &Substrate, set: &McSettings, use_metal| {
        simulate(s, &pgse, McSettings { use_metal, ..set.clone() }).unwrap()
    };
    let sphere = |radius_m| Substrate::Sphere {
        radius_m,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let cylinder = |radius_m| Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0; 2], radius_m, outer_radius_m: 0.0 }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: None,
    };
    // Two independent uniform places in a ball are 6/5 R^2 apart in the mean square.
    for radius in [2e-6, 0.5e-6_f64] {
        let msd = run(&sphere(radius), &set, true).msd_m2;
        let want = 1.2 * radius * radius;
        assert!((msd / want - 1.0).abs() < 0.01, "R={radius}: {msd} instead of {want}");
    }
    // Relaxation and exchange at the wall add up, also without saturation: 3 (rho + rho_mt) / R.
    let both =
        McSettings { surface_mt_rate_m_s: 1e-5, surface_relaxivity_m_s: 1e-5, ..set.clone() };
    let still = GradientSchedule::Pgse { g_t_m: [0.0; 3], delta_s: 5e-3, big_delta_s: 20e-3 };
    let got = simulate(&sphere(1e-6), &still, McSettings { use_metal: true, ..both }).unwrap();
    let want = (-3.0 * 2e-5 / 1e-6 * 25e-3_f64).exp();
    assert!((got.magnitude - want).abs() < 0.01, "{} instead of {want}", got.magnitude);
    let wall = McSettings { surface_relaxivity_m_s: 1e-5, ..set.clone() };
    for (name, substrate) in
        [("sphere", sphere(2e-6)), ("small sphere", sphere(0.5e-6)), ("cylinder", cylinder(1e-6))]
    {
        let (cpu, gpu) = (run(&substrate, &wall, false), run(&substrate, &wall, true));
        let error = cpu.stderr.hypot(gpu.stderr);
        assert!(
            (cpu.magnitude - gpu.magnitude).abs() < 5.0 * error,
            "{name}: {} on the GPU, {} on the CPU, standard error {error}",
            gpu.magnitude,
            cpu.magnitude
        );
        let hits = [cpu, gpu].map(|r| r.membrane_reflections as f64);
        assert!((hits[1] / hits[0] - 1.0).abs() < 0.01, "{name}: {hits:?} reflections");
    }
}

/// Runs of 1e10 free steps, far beyond 2^32 random numbers, scatter over seeds as independent
/// walkers do. A squared displacement in three dimensions has a relative variance of 2/3, so the
/// mean over `n` walkers has one of 2/(3n); walkers that share a stretch of numbers scatter more.
#[test]
fn many_metal_walkers_stay_independent() {
    const STEPS: usize = 5000;
    const SEEDS: u64 = 24;
    let (walkers, dt_s, d) = (2_000_000, 1e-5, 1e-9);
    let schedule = GradientSchedule::Waveform { dt_s, g_t_m: vec![[0.0; 3]; STEPS] };
    let want = 6.0 * d * dt_s * STEPS as f64;
    let sd = (2.0 / (3.0 * walkers as f64)).sqrt();
    let z: Vec<f64> = (0..SEEDS)
        .map(|seed| {
            let set = McSettings { walkers, dt_s, seed, use_metal: true, ..Default::default() };
            let free = Substrate::Free { diffusivity_m2_s: d };
            (simulate(&free, &schedule, set).unwrap().msd_m2 / want - 1.0) / sd
        })
        .collect();
    let n = SEEDS as f64;
    let mean = z.iter().sum::<f64>() / n;
    let square = z.iter().map(|z| z * z).sum::<f64>() / n;
    println!("mean {mean:.3}, mean square {square:.3}");
    // Chi-squared with 24 degrees of freedom: the mean square is 1 with a spread of 0.29.
    assert!(mean.abs() * n.sqrt() < 4.0, "{z:?}");
    assert!((0.25..2.0).contains(&square), "{square}: {z:?}");
}

/// Extended Metal image kernel matches CPU across 2-pool MT (Lorentz & Super-Lorentz),
/// per-voxel diffusion, concomitant Maxwell fields, B0 drift, affine motion, and whole-voxels.
#[test]
fn metal_image_ext_matches_cpu_all_modes() {
    use crate::common::Builder;
    use vlab::{
        GAMMA_HZ_PER_T,
        hardware::{
            concomitant::Concomitant,
            motion::{DynamicB0Drift, MotionModel},
        },
        image::{ImagePhantom, ImageSettings, simulate_image},
        mt::{Lineshape, TwoPool},
        pulse::block,
        seq::{Adc, Block, RfUse},
        tissue::Tissue,
    };

    // Simple 8x8 2D GRE sequence (8 TRs, 8 readout samples per TR)
    let n = 8usize;
    let fov = 0.08_f64;
    let dk = 1.0 / fov;
    let t_pe = 1.0e-3;
    let t_ro = 1.6e-3;
    let g_ro = (n as f64 * dk) / t_ro / GAMMA_HZ_PER_T;
    let g_pre = -0.5 * g_ro * t_ro / t_pe;
    let mut b = Builder::new();
    let rf_wave = block(200e-6, 30.0);
    for iy in 0..n {
        let ky = (iy as f64 - (n as f64) * 0.5) * dk;
        let g_pe = ky / t_pe / GAMMA_HZ_PER_T;
        b = b.rf_event(rf_wave.clone(), 0.0, RfUse::Excitation);
        b = b.grad_const(t_pe, [g_pre, g_pe, 0.0]);
        let g_ro_idx = b.0.gradients.len();
        b.0.gradients.push(vec![(0.0, g_ro), (t_ro, g_ro)]);
        let adc_idx = b.0.adc.len();
        b.0.adc.push(Adc { samples: n, dwell: t_ro / n as f64, delay: 0.0, freq: 0.0, phase: 0.0 });
        b.0.blocks.push(Block {
            duration: t_ro,
            rf: None,
            gradients: [Some(g_ro_idx), None, None],
            adc: Some(adc_idx),
        });
        b = b.wait(15e-3);
    }
    let seq = b.finish();

    let mt_tissue = Tissue {
        m0: 1.0,
        t1: 1.2,
        t2: 0.05,
        t2star: 0.05,
        pools: TwoPool {
            bound_fraction: 0.12,
            k_bound_to_water: 25.0,
            r1_water: 0.85,
            r1_bound: 1.0,
            t2_water: 0.05,
            t2_bound: 12e-6,
            bound_freq_offset_hz: -300.0,
        },
    };
    let mut phantom = ImagePhantom {
        dims: [n, n, 1],
        fov_m: [fov, fov, 0.01],
        tissues: vec![mt_tissue],
        m0: vec![0.0; n * n],
        tissue_idx: vec![0; n * n],
        b0_hz: vec![0.0; n * n],
        b1_rel: vec![1.0; n * n],
        diffusion_um2_ms: vec![1.2; n * n],
        ..Default::default()
    };
    for iy in 2..6 {
        for ix in 2..6 {
            let idx = iy * n + ix;
            phantom.m0[idx] = 1.0;
            phantom.b0_hz[idx] = (ix as f64 - 3.5) * 15.0;
            phantom.b1_rel[idx] = 0.85 + 0.05 * (iy as f64 - 2.0);
        }
    }

    let check_pair = |label: &str, ph: &ImagePhantom, mut set: ImageSettings, tol: f64| {
        set.use_metal = false;
        let cpu = simulate_image(&seq, ph, &set).unwrap();
        set.use_metal = true;
        let gpu = simulate_image(&seq, ph, &set).unwrap();
        let kc = cpu.kspace.as_ref().unwrap();
        let kg = gpu.kspace.as_ref().unwrap();
        let mut max_err = 0.0_f64;
        let mut peak = 0.0_f64;
        for (rc, rg) in kc.iter().zip(kg) {
            for (cc, cg) in rc.iter().zip(rg) {
                peak = peak.max(cc[0].hypot(cc[1]));
                max_err = max_err.max((cc[0] - cg[0]).hypot(cc[1] - cg[1]));
            }
        }
        let rel = max_err / peak.max(1e-12);
        assert!(rel < tol, "{label}: Metal vs CPU rel err = {rel:.3e} (limit {tol:.3e})");
    };

    // 1. 2-pool Lorentz MT + per-voxel diffusion + concomitant + B0 drift
    let set_mt_lor = ImageSettings {
        one_pool: false,
        lineshape: Lineshape::Lorentz,
        concomitant: Some(Concomitant { b0_t: 7.0, alpha: 0.5, z0_m: [0.0; 2] }),
        b0_drift: Some(DynamicB0Drift {
            base_hz: 12.0,
            grad_hz_per_m: [80.0, -40.0, 0.0],
            freq_hz: 0.5,
            phase_rad: 0.2,
            times_s: Vec::new(),
            amplitudes: Vec::new(),
            also: vec![],
            periodic: false,
            slice_phase: None,
        }),
        ..Default::default()
    };
    check_pair("2pool-Lorentz+diff+mw+drift", &phantom, set_mt_lor, 5e-3);

    // 2. 2-pool Super-Lorentz MT
    let set_mt_sl =
        ImageSettings { one_pool: false, lineshape: Lineshape::SuperLorentz, ..Default::default() };
    check_pair("2pool-SuperLorentz", &phantom, set_mt_sl, 8e-3);

    // 3. Affine rigid motion + static susceptibility chi_ppm (1-pool)
    let mut ph_mot = phantom.clone();
    ph_mot.diffusion_um2_ms.clear();
    ph_mot.b0_hz.clear();
    ph_mot.chi_ppm = vec![0.0; n * n];
    for iy in 3..5 {
        for ix in 3..5 {
            ph_mot.chi_ppm[iy * n + ix] = 2.0;
        }
    }
    let set_mot = ImageSettings {
        one_pool: true,
        motion: Some(MotionModel::Linear {
            velocity_m_s: [0.005, -0.003, 0.0],
            accel_m_s2: [0.0; 3],
        }),
        ..Default::default()
    };
    check_pair("motion+chi_ppm", &ph_mot, set_mot, 5e-3);

    // 4. Whole-voxel Gauss-Legendre quadrature on Metal GPU
    let mut ph_wv = phantom.clone();
    ph_wv.diffusion_um2_ms.clear();
    let set_wv = ImageSettings { one_pool: true, whole_voxels: true, ..Default::default() };
    check_pair("whole-voxels", &ph_wv, set_wv, 2e-3);
}

/// BVH triangle-mesh Monte-Carlo and full 3D Bloch-MC Pulseq on Metal GPU match CPU.
#[test]
fn metal_mc_mesh_and_bloch_seq_match_cpu() {
    use crate::common::Builder;
    use vlab::microstructure::{SpawnRegion, simulate_sequence};

    // Closed unit cube mesh of side 4 um centered at origin
    let h = 2e-6;
    let vertices = vec![
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let mesh = Substrate::TriangleMesh {
        vertices,
        triangles,
        diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 1e-4,
        spawn_bounds_m: Some([[-h, -h, -h], [h, h, h]]),
        spawn_region: SpawnRegion::Intra,
        periodic_box_m: None,
    };
    let pgse = GradientSchedule::Pgse { g_t_m: [0.15, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 6e-3 };
    let base = McSettings { walkers: 10_000, dt_s: 20e-6, seed: 77, ..Default::default() };
    let cpu = simulate(&mesh, &pgse, McSettings { use_metal: false, ..base.clone() }).unwrap();
    let gpu = simulate(&mesh, &pgse, McSettings { use_metal: true, ..base.clone() }).unwrap();
    let se = cpu.stderr.hypot(gpu.stderr).max(0.01);
    assert!(
        (cpu.magnitude - gpu.magnitude).abs() < 5.0 * se,
        "Mesh MC: GPU={} vs CPU={} (se={})",
        gpu.magnitude,
        cpu.magnitude,
        se
    );

    // Full 3D Bloch-MC Pulseq (90° excitation + readout) on closed sphere
    let seq = Builder::new()
        .rf_event(vlab::pulse::block(100e-6, 90.0), 0.0, vlab::seq::RfUse::Excitation)
        .wait(2e-3)
        .read()
        .finish();
    let sphere = Substrate::Sphere {
        radius_m: 3e-6,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let bset = McSettings {
        walkers: 2_000,
        dt_s: 20e-6,
        seed: 11,
        t1_intra_s: Some(1.0),
        t2_intra_s: Some(0.08),
        voxel_m: Some([1e-3, 1e-3, 1e-3]),
        ..Default::default()
    };
    let b_cpu = simulate_sequence(
        &sphere,
        &seq,
        McSettings { use_metal: false, ..bset.clone() },
        1,
        25.0,
        1.0,
    )
    .unwrap();
    let b_gpu =
        simulate_sequence(&sphere, &seq, McSettings { use_metal: true, ..bset }, 1, 25.0, 1.0)
            .unwrap();
    let r_cpu = &b_cpu.readouts[0];
    let r_gpu = &b_gpu.readouts[0];
    let err = (r_cpu.signal[0] - r_gpu.signal[0]).hypot(r_cpu.signal[1] - r_gpu.signal[1]);
    assert!(
        err < 0.02,
        "Bloch-MC Metal vs CPU err = {err:.4} (gpu={:?}, cpu={:?})",
        r_gpu.signal,
        r_cpu.signal
    );
}

/// 2-pool MT GRAPE and 3D differentiable spoiled-GRE VJP on Metal GPU match CPU & finite differences.
#[test]
fn metal_autodiff_mt2_and_img3d_match_cpu() {
    use vlab::autodiff::{
        DiffImage3DArgs, GpuBlochPoint, autodiff_mt2_vjp_gpu, diff_image_3d_forward_vjp,
        diff_image_3d_forward_vjp_gpu,
    };
    use vlab::image::ImagePhantom;
    use vlab::mt::{Lineshape, TwoPool};
    use vlab::tissue::Tissue;

    // 1. 2-pool MT GRAPE VJP finite-difference check on Metal GPU (both Lorentz and Super-Lorentz)
    let pools = TwoPool {
        bound_fraction: 0.15,
        k_bound_to_water: 30.0,
        r1_water: 0.9,
        r1_bound: 1.0,
        t2_water: 0.06,
        t2_bound: 12e-6,
        bound_freq_offset_hz: -500.0,
    };
    let rf: Vec<(f64, f64)> = (0..24)
        .map(|k| {
            let t = k as f64 / 24.0;
            (8e-6 * (std::f64::consts::PI * t).sin(), 2e-6 * (2.0 * std::f64::consts::PI * t).sin())
        })
        .collect();
    let dt_s = 20e-6;
    let pts = vec![
        GpuBlochPoint { b1_scale: 1.0, b0_hz: 0.0, weight: 0.5, target_m: [0.0, 0.0, -1.0] },
        GpuBlochPoint { b1_scale: 0.8, b0_hz: 80.0, weight: 0.5, target_m: [0.0, 0.0, -1.0] },
    ];
    for ls in [Lineshape::Lorentz, Lineshape::SuperLorentz] {
        let (_loss0, grad) = autodiff_mt2_vjp_gpu(&rf, dt_s, &pools, ls, &pts).unwrap();
        // Use eps=2e-7 so f32 loss differences avoid catastrophic cancellation.
        let eps = 2e-7;
        for &idx in &[3usize, 12, 20] {
            let mut rp = rf.clone();
            let mut rm = rf.clone();
            rp[idx].0 += eps;
            rm[idx].0 -= eps;
            let (lp, _) = autodiff_mt2_vjp_gpu(&rp, dt_s, &pools, ls, &pts).unwrap();
            let (lm, _) = autodiff_mt2_vjp_gpu(&rm, dt_s, &pools, ls, &pts).unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (grad[idx].0 - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 5e-3,
                "{ls:?} idx={idx}: gpu grad={} vs fd={fd} (rel={rel:.3e})",
                grad[idx].0
            );
        }
    }

    // The shader knows two line shapes. The third one used to run as a super-Lorentzian.
    let refused =
        autodiff_mt2_vjp_gpu(&rf, dt_s, &pools, Lineshape::GeneralizedBloch, &pts).unwrap_err();
    assert_eq!(refused.kind, vlab::error::Kind::Refused, "{refused}");

    // 2. 3D differentiable spoiled-GRE VJP: Metal GPU vs CPU
    let phantom = ImagePhantom {
        dims: [4, 4, 2],
        fov_m: [0.04, 0.04, 0.02],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.04)],
        m0: vec![1.0; 32],
        tissue_idx: vec![0; 32],
        b0_hz: (0..32).map(|i| (i as f64 - 16.0) * 5.0).collect(),
        b1_rel: (0..32).map(|i| 0.8 + 0.01 * i as f64).collect(),
        ..Default::default()
    };
    let n_tr = 4;
    let spt = 4;
    let n_s = n_tr * spt;
    let alpha = vec![0.3, 0.4, 0.25, 0.35];
    let phi = vec![0.0, 0.5, 1.0, 1.5];
    let kx: Vec<f64> = (0..n_s).map(|i| (i as f64 - 8.0) * 10.0).collect();
    let ky: Vec<f64> = (0..n_s).map(|i| ((i / spt) as f64 - 2.0) * 15.0).collect();
    let kz: Vec<f64> = (0..n_s).map(|i| ((i % 2) as f64 - 0.5) * 20.0).collect();
    let sample_times_s = vec![3e-3; n_s];
    let bar_kspace: Vec<Vec<[f64; 2]>> =
        (0..n_s).map(|i| vec![[(i as f64 + 1.0) * 0.1, -(i as f64) * 0.05]]).collect();
    let args = DiffImage3DArgs {
        phantom: &phantom,
        tr_s: 15e-3,
        samples_per_tr: spt,
        alpha: &alpha,
        phi: &phi,
        kx: &kx,
        ky: &ky,
        kz: &kz,
        sample_times_s: &sample_times_s,
    };
    let cpu = diff_image_3d_forward_vjp(&args, &bar_kspace).unwrap();
    let gpu = diff_image_3d_forward_vjp_gpu(&args, &bar_kspace).unwrap();
    for (rc, rg) in cpu.kspace.iter().zip(&gpu.kspace) {
        assert!((rc[0][0] - rg[0][0]).hypot(rc[0][1] - rg[0][1]) < 1e-3);
    }
    for i in 0..n_tr {
        assert!((cpu.grad_alpha[i] - gpu.grad_alpha[i]).abs() < 1e-3);
        assert!((cpu.grad_phi[i] - gpu.grad_phi[i]).abs() < 1e-3);
    }
    for i in 0..n_s {
        assert!((cpu.grad_kx[i] - gpu.grad_kx[i]).abs() < 1e-3);
        assert!((cpu.grad_ky[i] - gpu.grad_ky[i]).abs() < 1e-3);
        assert!((cpu.grad_kz[i] - gpu.grad_kz[i]).abs() < 1e-3);
    }
}

#[test]
fn metal_fdtd_3d_pdg_batch_and_periodic_cylinders_myelin_match_cpu() {
    use vlab::autodiff::{pdg_image_forward_gpu, pdg_image_forward_vjp};
    use vlab::hardware::em_fdtd::{CurrentSource, EmGrid, FdtdConfig, simulate_em_fdtd};
    use vlab::image::ImagePhantom;
    use vlab::microstructure::{CylinderSpec, GradientSchedule, McSettings, Substrate, simulate};
    use vlab::pdg::{PdgSettings, Prepared};
    use vlab::pulse::block;
    use vlab::seq::RfUse;
    use vlab::tissue::Tissue;

    // -------------------------------------------------------------------------
    // 1. Metal GPU 3D Heterogeneous Maxwell FDTD vs CPU
    // -------------------------------------------------------------------------
    let grid = EmGrid::dielectric_sphere([16, 16, 16], 0.010, 0.055, 52.0, 0.55, 1045.0);
    let srcs =
        vec![CurrentSource { cell: [3, 8, 8], axis: 2, amplitude_a_m2: 1.0e4, phase_rad: 0.0 }];
    let cfg_cpu = FdtdConfig {
        freq_hz: 297.2e6,
        n_steps: 90,
        courant: 0.90,
        pml_cells: 3,
        sar_mass_kg: 0.010,
        use_metal: false,
    };
    let cfg_gpu = FdtdConfig { use_metal: true, ..cfg_cpu };
    let r_cpu = simulate_em_fdtd(&grid, &srcs, cfg_cpu).unwrap();
    let r_gpu = simulate_em_fdtd(&grid, &srcs, cfg_gpu).unwrap();
    let rel_sar = (r_gpu.whole_body_sar_w_kg - r_cpu.whole_body_sar_w_kg).abs()
        / r_cpu.whole_body_sar_w_kg.max(1e-12);
    let rel_10g = (r_gpu.peak_sar_10g_w_kg - r_cpu.peak_sar_10g_w_kg).abs()
        / r_cpu.peak_sar_10g_w_kg.max(1e-12);
    assert!(
        rel_sar < 5e-4 && rel_10g < 5e-4,
        "Metal 3D FDTD SAR mismatch: whole_rel={rel_sar:.3e}, 10g_rel={rel_10g:.3e}"
    );
    let max_b1_ref =
        r_cpu.b1_plus_t.iter().map(|b| b[0].hypot(b[1])).fold(0.0_f64, f64::max).max(1e-15);
    let max_b1_err = r_cpu
        .b1_plus_t
        .iter()
        .zip(&r_gpu.b1_plus_t)
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0_f64, f64::max);
    assert!(
        max_b1_err / max_b1_ref < 5e-4,
        "Metal 3D FDTD B1+ mismatch: rel={:.3e}",
        max_b1_err / max_b1_ref
    );

    // -------------------------------------------------------------------------
    // 2. Metal GPU Batched 3D PDG Imaging vs CPU Prepared::vjp (non-spoiled bSSFP + spoiled GRE)
    // -------------------------------------------------------------------------
    let seq_bssfp = crate::common::Builder::new()
        .rf_event(block(200e-6, 40.0), 0.0, RfUse::Excitation)
        .wait(2.5e-3)
        .read()
        .wait(2.5e-3)
        .finish();
    let prep = Prepared::new(&seq_bssfp).unwrap();
    let phantom = ImagePhantom {
        dims: [4, 4, 1],
        fov_m: [0.04, 0.04, 0.01],
        tissues: vec![Tissue::water(1.0, 1.2, 0.08, 0.04), Tissue::water(1.0, 0.8, 0.05, 0.03)],
        m0: vec![1.0; 16],
        tissue_idx: (0..16).map(|i| i % 2).collect(),
        b0_hz: (0..16).map(|i| (i as f64 - 8.0) * 12.0).collect(),
        b1_rel: (0..16).map(|i| 0.75 + 0.03 * i as f64).collect(),
        ..Default::default()
    };
    let pdg_set = PdgSettings { cycles: Some(40), ..Default::default() };
    let n_rf = prep.pulse_count();
    let zero_bar = vec![vec![[0.0; 2]; 1]; 1];
    let cpu_pdg =
        pdg_image_forward_vjp(&prep, &phantom, &pdg_set, &vec![[1.0, 0.0]; n_rf], &[], &zero_bar)
            .unwrap();
    let (gpu_k, unique_cells) = pdg_image_forward_gpu(&prep, &phantom, &pdg_set).unwrap();
    assert_eq!(unique_cells, 16);
    let k_cpu = cpu_pdg.kspace[0][0];
    let k_gpu = gpu_k[0][0];
    let k_err = (k_cpu[0] - k_gpu[0]).hypot(k_cpu[1] - k_gpu[1]);
    let k_ref = k_cpu[0].hypot(k_cpu[1]).max(1e-6);
    assert!(
        k_err / k_ref < 2e-3,
        "Metal PDG batch k-space mismatch: cpu={k_cpu:?} vs gpu={k_gpu:?} (rel={:.3e})",
        k_err / k_ref
    );

    // -------------------------------------------------------------------------
    // 3. Metal GPU 2D-Periodic Cylinders + Hollow Myelin Sheaths + Wharton-Bowtell Dipoles
    // -------------------------------------------------------------------------
    // 3a. Permeable unmyelinated periodic cylinders (D_in != D_ex)
    let perm_cyls = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2.0e-6, 2.0e-6], radius_m: 1.2e-6, outer_radius_m: 0.0 },
            CylinderSpec { center: [6.0e-6, 6.0e-6], radius_m: 1.1e-6, outer_radius_m: 0.0 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(2.5e-9),
        permeability_m_s: 2.0e-4,
        box_size_m: Some([8.0e-6, 8.0e-6]),
    };
    let pgse = GradientSchedule::Pgse { g_t_m: [0.12, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 8e-3 };
    let base_mc = McSettings { walkers: 12_000, dt_s: 25e-6, seed: 501, ..Default::default() };
    let c_perm =
        simulate(&perm_cyls, &pgse, McSettings { use_metal: false, ..base_mc.clone() }).unwrap();
    let g_perm =
        simulate(&perm_cyls, &pgse, McSettings { use_metal: true, ..base_mc.clone() }).unwrap();
    let se_p = c_perm.stderr.hypot(g_perm.stderr).max(0.01);
    assert!(
        (c_perm.magnitude - g_perm.magnitude).abs() < 5.0 * se_p,
        "Metal permeable PeriodicCylinders: gpu={:.4} vs cpu={:.4} (se={se_p:.4})",
        g_perm.magnitude,
        c_perm.magnitude
    );
    assert!(g_perm.membrane_crossings > 100);
    let tex_cpu = c_perm.apparent_exchange_time_s.expect("CPU exchange time");
    let tex_gpu = g_perm.apparent_exchange_time_s.expect("Metal exchange time");
    assert!(
        (tex_gpu - tex_cpu).abs() / tex_cpu < 0.15,
        "Metal PeriodicCylinders exchange time mismatch: gpu={tex_gpu:.4}s vs cpu={tex_cpu:.4}s"
    );

    // 3b. Myelinated hollow-sheath periodic cylinders with Wharton-Bowtell dipole phase + myelin water
    let myelin_cyls = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2.5e-6, 2.5e-6], radius_m: 1.0e-6, outer_radius_m: 1.5e-6 },
            CylinderSpec { center: [7.5e-6, 7.5e-6], radius_m: 1.0e-6, outer_radius_m: 1.5e-6 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([10.0e-6, 10.0e-6]),
    };
    let gre = GradientSchedule::Waveform { dt_s: 50e-6, g_t_m: vec![[0.0; 3]; 200] }; // 10 ms GRE
    let my_set = McSettings {
        walkers: 12_000,
        dt_s: 50e-6,
        seed: 502,
        field_t: 7.0,
        b0_dir: [1.0, 0.0, 0.0],
        myelin_chi_iso_ppm: -0.1,
        myelin_chi_aniso_ppm: -0.1,
        myelin_shift_ppm: 0.02,
        myelin_water_density: 0.5,
        myelin_diffusivity_m2_s: Some(0.2e-9),
        t2_intra_s: Some(0.05),
        t2_myelin_s: Some(0.015),
        t2_extra_s: Some(0.04),
        ..Default::default()
    };
    let c_my =
        simulate(&myelin_cyls, &gre, McSettings { use_metal: false, ..my_set.clone() }).unwrap();
    let g_my =
        simulate(&myelin_cyls, &gre, McSettings { use_metal: true, ..my_set.clone() }).unwrap();
    let se_m = c_my.stderr.hypot(g_my.stderr).max(0.01);
    assert!(
        (c_my.signal[0] - g_my.signal[0]).hypot(c_my.signal[1] - g_my.signal[1]) < 5.0 * se_m,
        "Metal myelin PeriodicCylinders GRE signal: gpu={:?} vs cpu={:?} (se={se_m:.4})",
        g_my.signal,
        c_my.signal
    );
    let cc = c_my.compartments.as_ref().unwrap();
    let gc = g_my.compartments.as_ref().unwrap();
    for (name, a, b) in [
        ("intra", cc.intra.as_ref().unwrap(), gc.intra.as_ref().unwrap()),
        ("myelin", cc.myelin.as_ref().unwrap(), gc.myelin.as_ref().unwrap()),
        ("extra", cc.extra.as_ref().unwrap(), gc.extra.as_ref().unwrap()),
    ] {
        assert!(
            (a.mean_freq_hz - b.mean_freq_hz).abs() < 0.6,
            "Metal myelin {name} freq mismatch: gpu={:.3} Hz vs cpu={:.3} Hz",
            b.mean_freq_hz,
            a.mean_freq_hz
        );
    }
}

/// Surface relaxivity takes transverse magnetisation only; exchange with the membrane moves Mz too.
/// The kernel once took the whole wall loss from Mz: -0.635 where the CPU gives -0.832.
#[test]
fn metal_bloch_walls_leave_mz_to_the_membrane_exchange() {
    use crate::common::Builder;
    use vlab::microstructure::simulate_sequence;
    let seq = Builder::new()
        .rf_event(vlab::pulse::block(100e-6, 150.0), 0.0, vlab::seq::RfUse::Excitation)
        .wait(10e-3)
        .read()
        .finish();
    let sphere = Substrate::Sphere {
        radius_m: 4e-6,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let base = McSettings {
        walkers: 4_000,
        dt_s: 20e-6,
        seed: 3,
        t1_intra_s: Some(1.5),
        t2_intra_s: Some(0.05),
        voxel_m: Some([1e-3; 3]),
        ..Default::default()
    };
    let walls = [(0.0, 0.0, 0.0), (2e-5, 0.0, 0.0), (0.0, 2e-5, 0.5), (2e-5, 2e-5, 0.5)];
    for (surface_relaxivity_m_s, surface_mt_rate_m_s, mt_saturation) in walls {
        let run = |use_metal| {
            let set = McSettings {
                surface_relaxivity_m_s,
                surface_mt_rate_m_s,
                mt_saturation,
                use_metal,
                ..base.clone()
            };
            simulate_sequence(&sphere, &seq, set, 1, 0.0, 1.0).unwrap().readouts.remove(0)
        };
        let (cpu, gpu) = (run(false), run(true));
        let what = format!("rho {surface_relaxivity_m_s}, rho_mt {surface_mt_rate_m_s}");
        assert!((cpu.mz - gpu.mz).abs() < 0.01, "{what}: Mz {} and {}", cpu.mz, gpu.mz);
        let err = (cpu.signal[0] - gpu.signal[0]).hypot(cpu.signal[1] - gpu.signal[1]);
        assert!(err < 0.01, "{what}: {:?} and {:?}", cpu.signal, gpu.signal);
    }
}

/// The mesh kernels know one T1 and T2. They once used those outside the cell as well, without a
/// word: 0.626 of the signal where the CPU gives 0.072.
#[test]
fn metal_mesh_refuses_other_relaxation_outside() {
    use crate::common::Builder;
    use vlab::microstructure::{SpawnRegion, simulate_sequence};
    let h = 2e-6;
    let mesh = Substrate::TriangleMesh {
        vertices: vec![[h, h, h], [h, -h, -h], [-h, h, -h], [-h, -h, h]],
        triangles: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
        diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 5e-5,
        spawn_bounds_m: Some([[-2.0 * h; 3], [2.0 * h; 3]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    let pgse = GradientSchedule::Pgse { g_t_m: [0.04, 0.0, 0.0], delta_s: 1e-3, big_delta_s: 2e-3 };
    let seq = Builder::new()
        .rf_event(vlab::pulse::block(100e-6, 90.0), 0.0, vlab::seq::RfUse::Excitation)
        .wait(1e-3)
        .read()
        .finish();
    let base = McSettings {
        walkers: 200,
        dt_s: 20e-6,
        t1_intra_s: Some(1.5),
        t2_intra_s: Some(0.05),
        voxel_m: Some([1e-3; 3]),
        use_metal: true,
        ..Default::default()
    };
    let walk = |set: &McSettings| simulate(&mesh, &pgse, set.clone()).map(|_| ());
    let bloch =
        |set: &McSettings| simulate_sequence(&mesh, &seq, set.clone(), 1, 0.0, 1.0).map(|_| ());
    let t2 = McSettings { t2_extra_s: Some(0.005), ..base.clone() };
    let t1 = McSettings { t1_extra_s: Some(0.5), ..base.clone() };
    for refused in [walk(&t2), bloch(&t2), bloch(&t1)] {
        let error = refused.unwrap_err().to_string();
        assert!(error.contains("T1 or T2 outside"), "{error}");
    }
    // The walk has no T1, and the same value outside is no other value.
    let same = McSettings { t1_extra_s: Some(1.5), t2_extra_s: Some(0.05), ..base };
    walk(&t1).unwrap();
    walk(&same).unwrap();
    bloch(&same).unwrap();
}
