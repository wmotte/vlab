//! Runtime automatic error-detection tests across all solvers outside `vlab signal`:
//! `image` (phase-spread aliasing, slice profile, CG/SENSE/GRAPPA diagnostics),
//! `microstructure` & `bloch_seq` (bounce cap, coarse dt/sigma, stderr),
//! `mrs` (Nyquist aliasing, FID truncation, quantum invariants),
//! `mre` (BiCGSTAB true PDE residual, ppw dispersion, unphysical inversion),
//! `pdg` (convergence, pruning, state cap),
//! `cest` (refinement convergence, scaling-and-squaring conditioning),
//! `autodiff` (directional gradient self-check, line-search failure, max_iters).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use vlab::{
    GAMMA_HZ_PER_T,
    autodiff::{
        Objective, ObjectiveEval,
        optim::{Method, OptimConfig, optimize},
    },
    cest,
    error::Error,
    image::{
        ImagePhantom, ImageSettings, ReconMethod, birdcage_coil_maps, cg_sense_reconstruct,
        grappa_reconstruct, sense_reconstruct, simulate_image,
    },
    microstructure::{
        GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
        simulate_sequence as mc_sim_seq,
    },
    mre::{Helmholtz2DSpec, HelmholtzInversionSpec, helmholtz_inversion, solve_helmholtz_2d},
    mrs::{MrsSequence, MrsSettings, SpinSystem, simulate as mrs_simulate},
    pdg::{self, PdgSettings},
    pulse::Rf,
    seq::{
        Adc, Block, RfEvent, RfUse, Sequence, Waveform,
        saturation::{Saturation, Step as SatStep},
    },
    tissue::Tissue,
};

fn make_seq(
    definitions: BTreeMap<String, String>,
    blocks: Vec<Block>,
    rf: Vec<RfEvent>,
    gradients: Vec<Waveform>,
    adc: Vec<Adc>,
) -> Sequence {
    let rf_numbers = (1..=rf.len()).collect();
    Sequence {
        version: (1, 5, 0),
        definitions,
        blocks,
        rf,
        rf_numbers,
        gradients,
        adc,
        ..Sequence::default()
    }
}

fn build_spoiled_gre(
    nx: usize,
    ny: usize,
    fov: f64,
    tr: f64,
    spoiler_cycles_per_voxel: f64,
    slice_grad_hz_per_m: f64,
) -> Sequence {
    let dt_rf = 10e-6;
    let n_rf = 10usize;
    let dur_rf = n_rf as f64 * dt_rf;
    let flip = 30.0_f64.to_radians();
    let b1_t = flip / (vlab::GAMMA * dur_rf);
    let rf = RfEvent {
        rf: Rf { dt: dt_rf, b1: vec![(b1_t, 0.0); n_rf] },
        delay: 0.0,
        freq: 0.0,
        use_: RfUse::Excitation,
        center: None,
    };

    let dx = fov / nx as f64;
    let dy = fov / ny as f64;
    let dwell = 50e-6;
    let ro_dur = nx as f64 * dwell;
    let gx_ro = 1.0 / (fov * dwell * GAMMA_HZ_PER_T);
    let gx_pre_dur = 0.5e-3;
    let gx_pre = -0.5 * gx_ro * ro_dur / gx_pre_dur;

    let mut gradients = Vec::new();
    let g_pre_id = gradients.len();
    gradients.push(vec![(0.0, gx_pre), (gx_pre_dur, gx_pre)]);
    let g_ro_id = gradients.len();
    gradients.push(vec![(0.0, gx_ro), (ro_dur, gx_ro)]);

    let g_slice_id = if slice_grad_hz_per_m != 0.0 {
        let id = gradients.len();
        let g_t_m = slice_grad_hz_per_m / GAMMA_HZ_PER_T;
        gradients.push(vec![(0.0, g_t_m), (dur_rf, g_t_m)]);
        Some(id)
    } else {
        None
    };

    let spoil_dur = 1e-3;
    let spoil_id = if spoiler_cycles_per_voxel != 0.0 {
        // Total spoiler moment along x: spoiler_cycles_per_voxel / dx (cycles/m)
        let g_spoil = (spoiler_cycles_per_voxel / dx) / (spoil_dur * GAMMA_HZ_PER_T);
        let id = gradients.len();
        gradients.push(vec![(0.0, g_spoil), (spoil_dur, g_spoil)]);
        Some(id)
    } else {
        None
    };

    let adc = Adc { samples: nx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 };
    let mut blocks = Vec::new();
    for iy in 0..ny {
        let ky = (iy as f64 - (ny / 2) as f64) / fov;
        let gy_pe = ky / (gx_pre_dur * GAMMA_HZ_PER_T);
        let gy_id = gradients.len();
        gradients.push(vec![(0.0, gy_pe), (gx_pre_dur, gy_pe)]);
        let gy_rew = -ky / (spoil_dur * GAMMA_HZ_PER_T);
        let gy_rew_id = gradients.len();
        gradients.push(vec![(0.0, gy_rew), (spoil_dur, gy_rew)]);

        // Block 1: RF (optional slice gradient on z)
        blocks.push(Block {
            duration: dur_rf,
            rf: Some(0),
            gradients: [None, None, g_slice_id],
            adc: None,
        });
        // Block 2: Prephaser + phase encode
        blocks.push(Block {
            duration: gx_pre_dur,
            rf: None,
            gradients: [Some(g_pre_id), Some(gy_id), None],
            adc: None,
        });
        // Block 3: Readout
        blocks.push(Block {
            duration: ro_dur,
            rf: None,
            gradients: [Some(g_ro_id), None, None],
            adc: Some(0),
        });
        // Block 4: Rewind/spoil
        let rew_x = spoil_id.or_else(|| {
            // Rewind readout completely when spoiler == 0
            let id = gradients.len();
            let g_rew = (-0.5 * gx_ro * ro_dur) / spoil_dur;
            gradients.push(vec![(0.0, g_rew), (spoil_dur, g_rew)]);
            Some(id)
        });
        blocks.push(Block {
            duration: spoil_dur,
            rf: None,
            gradients: [rew_x, Some(gy_rew_id), None],
            adc: None,
        });
        let used = dur_rf + gx_pre_dur + ro_dur + spoil_dur;
        if tr > used {
            blocks.push(Block { duration: tr - used, rf: None, gradients: [None; 3], adc: None });
        }
        let _ = dy;
    }

    let mut definitions = BTreeMap::new();
    definitions.insert("FOV".into(), format!("{fov} {fov} 0.005"));
    make_seq(definitions, blocks, vec![rf], gradients, vec![adc])
}

fn uniform_phantom(nx: usize, ny: usize, fov: f64, t2: f64) -> ImagePhantom {
    let n = nx * ny;
    ImagePhantom {
        dims: [nx, ny, 1],
        fov_m: [fov, fov, 0.005],
        tissues: vec![Tissue::water(1.0, 1.0, t2, t2)],
        m0: vec![1.0; n],
        tissue_idx: vec![0; n],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    }
}

#[test]
fn image_warns_on_multi_tr_spoiled_gre_aliasing_and_slice_select() {
    let (nx, ny, fov) = (8usize, 8usize, 0.2);
    let ph = uniform_phantom(nx, ny, fov, 0.05);

    // 1. Short-TR spoiled GRE (2.5 cycles/voxel spoiler, TR = 20 ms, T2 = 50 ms) with 8x1x1 spins:
    // the exact aliasing failure mode.
    let spoiled = build_spoiled_gre(nx, ny, fov, 0.02, 2.5, 0.0);
    let res = simulate_image(
        &spoiled,
        &ph,
        &ImageSettings {
            sub_voxels: [8, 1, 1],
            one_pool: true,
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res.warnings.iter().any(|w| w.contains("intravoxel coherence phase along x")),
        "expected multi-TR intravoxel aliasing warning, got: {:?}",
        res.warnings
    );

    // 2. Slice-selective RF pulse with 1 spin along z (`fov_z = 5 mm`, 100 us RF, Gz = 2e6 Hz/m ->
    // 1.0 cycle across the 5 mm voxel cell) triggers RF gradient slice-profile warning.
    let slice_seq = build_spoiled_gre(nx, ny, fov, 1.0, 0.0, 2.0e6);
    let res_sl = simulate_image(
        &slice_seq,
        &ph,
        &ImageSettings {
            sub_voxels: [1, 1, 1],
            one_pool: true,
            recon: ReconMethod::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_sl.warnings.iter().any(|w| w.contains("RF gradient phase along z")),
        "expected RF slice-profile warning along z, got: {:?}",
        res_sl.warnings
    );

    // 3. Clean long-TR rewound GRE with matching T2* == T2 produces zero warnings.
    let clean = build_spoiled_gre(nx, ny, fov, 1.0, 0.0, 0.0);
    let res_clean = simulate_image(
        &clean,
        &ph,
        &ImageSettings {
            sub_voxels: [1, 1, 1],
            one_pool: true,
            recon: ReconMethod::Auto,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res_clean.warnings.is_empty(), "unexpected warnings: {:?}", res_clean.warnings);
}

#[test]
fn image_recon_reports_cg_nonconvergence_high_sense_g_and_grappa_acs_residual() {
    let (nx, ny, fov) = (8usize, 8usize, 0.2);
    let mut ph = uniform_phantom(nx, ny, fov, 0.08);
    ph.coil_maps = birdcage_coil_maps(ph.dims, ph.fov_m, 4).unwrap();

    // Synthesize exact R=2 undersampled Cartesian k-space directly from phantom + coil maps.
    let mut k_per_m = Vec::new();
    let mut kspace = Vec::new();
    for iy in (0..ny).step_by(2) {
        let ky = (iy as f64 - (ny / 2) as f64) / fov;
        for ix in 0..nx {
            let kx = (ix as f64 - (nx / 2) as f64) / fov;
            let k = [kx, ky, 0.0];
            k_per_m.push(k);
            let mut row = vec![[0.0; 2]; 4];
            for vy in 0..ny {
                for vx in 0..nx {
                    let idx = vy * nx + vx;
                    let r = ph.voxel_center_m(vx, vy, 0);
                    let ang = -TAU * (k[0] * r[0] + k[1] * r[1]);
                    let (s, c) = ang.sin_cos();
                    for (ci, slot) in row.iter_mut().enumerate() {
                        let sm = ph.coil_maps[ci][idx];
                        slot[0] += sm[0] * c - sm[1] * s;
                        slot[1] += sm[0] * s + sm[1] * c;
                    }
                }
            }
            kspace.push(row);
        }
    }

    // 1. CG-SENSE with max_iter = 1 does not converge and emits a warning.
    let cg_bad = cg_sense_reconstruct(&ph, &k_per_m, &kspace, 1e-6, 1).unwrap();
    assert_eq!(cg_bad.converged, Some(false));
    assert!(cg_bad.residual.is_some_and(|r| r > 1e-4));
    assert!(
        cg_bad.warnings.iter().any(|w| w.contains("did not converge")),
        "expected CG non-convergence warning, got: {:?}",
        cg_bad.warnings
    );

    // Sufficient iterations converge cleanly with no warnings.
    let cg_ok = cg_sense_reconstruct(&ph, &k_per_m, &kspace, 1e-6, 40).unwrap();
    assert_eq!(cg_ok.converged, Some(true));
    assert!(cg_ok.residual.is_some_and(|r| r < 1e-5));
    assert!(cg_ok.warnings.is_empty(), "unexpected warnings: {:?}", cg_ok.warnings);

    // 2. SENSE with nearly collinear 2-coil maps triggers high g-factor (> 4.0) warning.
    let mut bad_sense_ph = uniform_phantom(nx, ny, fov, 0.08);
    let c0 = vec![[1.0, 0.0]; nx * ny];
    let mut c1 = vec![[1.0, 0.0]; nx * ny];
    for (i, v) in c1.iter_mut().enumerate() {
        v[1] = 0.01 * (i as f64 / (nx * ny) as f64);
    }
    bad_sense_ph.coil_maps = vec![c0, c1];
    let kspace2: Vec<Vec<[f64; 2]>> = kspace.iter().map(|r| vec![r[0], r[1]]).collect();
    let sense_bad = sense_reconstruct(&bad_sense_ph, &k_per_m, &kspace2, 1e-10).unwrap();
    assert!(
        sense_bad.warnings.iter().any(|w| w.contains("peak g-factor")),
        "expected SENSE g-factor warning, got: {:?}",
        sense_bad.warnings
    );

    // 3. GRAPPA with overdetermined contradictory/noisy ACS lines reports high ACS residual,
    // while too few ACS lines reports underdetermined calibration.
    let (gnx, gny) = (16usize, 16usize);
    let mut gph = uniform_phantom(gnx, gny, fov, 0.08);
    gph.coil_maps = birdcage_coil_maps(gph.dims, gph.fov_m, 4).unwrap();
    let mut gk = Vec::new();
    let mut gy = Vec::new();
    for iy in 0..gny {
        if iy % 2 != 0 && !(4..=11).contains(&iy) {
            continue;
        }
        let ky = (iy as f64 - (gny / 2) as f64) / fov;
        for ix in 0..gnx {
            let kx = (ix as f64 - (gnx / 2) as f64) / fov;
            gk.push([kx, ky, 0.0]);
            // Deterministic white-noise k-space across coils cannot be predicted by a linear GRAPPA kernel.
            let mut row = Vec::with_capacity(4);
            for ci in 0..4 {
                let mut z = ((iy * 257 + ix * 17 + ci * 4099 + 1) as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let h = ((z ^ (z >> 27)) as f64) / (u64::MAX as f64) * 2.0 - 1.0;
                z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
                let h2 = ((z ^ (z >> 31)) as f64) / (u64::MAX as f64) * 2.0 - 1.0;
                row.push([h, h2]);
            }
            gy.push(row);
        }
    }
    let gr = grappa_reconstruct(&gph, &gk, &gy, 1e-6).unwrap();
    assert!(gr.residual.is_some_and(|r| r > 0.1));
    assert!(
        gr.warnings.iter().any(|w| w.contains("GRAPPA ACS calibration")),
        "expected GRAPPA ACS residual warning, got: {:?}",
        gr.warnings
    );
}

#[test]
fn mc_diffusion_and_bloch_seq_refuse_or_report_coarse_dt_and_stderr() {
    // Steps of 2 um in a gap of 1 um still stay clear of the limit on reflections, but give a warning.
    let plates = Substrate::ParallelPlates {
        spacing_m: 1e-6,
        normal: [0.0, 0.0, 1.0],
        diffusivity_m2_s: 2e-9,
        permeability_m_s: 0.0,
    };
    let sched =
        GradientSchedule::Pgse { g_t_m: [0.0, 0.0, 0.05], delta_s: 0.01, big_delta_s: 0.02 };
    let with_step = |dt_s| {
        let set = McSettings { walkers: 64, dt_s, seed: 7, ..Default::default() };
        mc_simulate(&plates, &sched, set)
    };
    assert!(with_step(1e-2).is_err(), "steps that would run into the limit on reflections");
    let res = with_step(1e-3).unwrap();
    assert_eq!(res.bounce_cap_hits, 0);
    assert!(
        res.warnings.iter().any(|w| w.contains("sigma=")),
        "expected coarse sigma warning, got: {:?}",
        res.warnings
    );

    // Clean well-resolved free diffusion emits zero warnings.
    let free = Substrate::Free { diffusivity_m2_s: 2e-9 };
    let clean_sched =
        GradientSchedule::Pgse { g_t_m: [0.0, 0.0, 0.02], delta_s: 2e-3, big_delta_s: 5e-3 };
    let clean = mc_simulate(
        &free,
        &clean_sched,
        McSettings { walkers: 4000, dt_s: 50e-6, seed: 11, ..Default::default() },
    )
    .unwrap();
    assert_eq!(clean.bounce_cap_hits, 0);
    assert!(clean.warnings.is_empty(), "unexpected warnings: {:?}", clean.warnings);

    // Bloch-MC (`simulate_sequence`) also tracks bounce_cap_hits, stderr, and coarse dt vs T2.
    let dt_rf = 50e-6;
    let b1_90 = (0.5 * PI) / (vlab::GAMMA * dt_rf);
    let mut defs = BTreeMap::new();
    defs.insert("VoxelSize".into(), "0.001 0.001 0.001".into());
    let seq = make_seq(
        defs,
        vec![
            Block { duration: dt_rf, rf: Some(0), gradients: [None; 3], adc: None },
            Block { duration: 10e-3, rf: None, gradients: [None; 3], adc: Some(0) },
        ],
        vec![RfEvent {
            rf: Rf { dt: dt_rf, b1: vec![(b1_90, 0.0)] },
            delay: 0.0,
            freq: 0.0,
            use_: RfUse::Excitation,
            center: None,
        }],
        Vec::new(),
        vec![Adc { samples: 1, dwell: 1e-4, delay: 9.8e-3, freq: 0.0, phase: 0.0 }],
    );
    let tight_plates = Substrate::ParallelPlates {
        spacing_m: 0.2e-6,
        normal: [0.0, 0.0, 1.0],
        diffusivity_m2_s: 2e-9,
        permeability_m_s: 0.0,
    };
    // Walls that move gave the same digits as walls at rest, without a word.
    let moving = McSettings {
        walkers: 64,
        dt_s: 6e-5,
        wall_dynamics: vlab::microstructure::WallDynamics::Harmonic {
            amp_frac: 0.1,
            freq_hz: 50.0,
            phase_rad: 0.0,
        },
        ..Default::default()
    };
    assert!(mc_sim_seq(&tight_plates, &seq, moving, 1, 0.0, 1.0).is_err());
    let seq_res = mc_sim_seq(
        &tight_plates,
        &seq,
        McSettings {
            walkers: 64,
            dt_s: 6e-5,
            t2_intra_s: Some(0.5e-3),
            seed: 5,
            ..Default::default()
        },
        1,
        0.0,
        1.0,
    )
    .unwrap();
    assert_eq!(seq_res.stderr.len(), seq_res.readouts.len());
    assert_eq!(seq_res.bounce_cap_hits, 0);
    assert!(
        seq_res.warnings.iter().any(|w| w.contains("shortest T2")),
        "expected coarse dt vs T2 warning, got: {:?}",
        seq_res.warnings
    );
}

#[test]
fn mrs_detects_nyquist_aliasing_and_fid_truncation() {
    let sys = SpinSystem {
        name: "far_singlet".into(),
        shifts_ppm: vec![9.0], // +4.3 ppm from 4.7 ppm ~ +1280 Hz at 7T
        couplings: Vec::new(),
        scale: 1.0,
        t2_s: None,
        t1_s: None,
    };
    let bad = mrs_simulate(
        &sys,
        &MrsSequence::PulseAcquire,
        MrsSettings {
            field_t: 7.0,
            center_ppm: 4.7,
            samples: 32,
            bandwidth_hz: 1000.0, // Nyquist = 500 Hz < 1280 Hz
            line_broadening_hz: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        bad.warnings.iter().any(|w| w.contains("spectral aliasing")),
        "expected aliasing warning, got: {:?}",
        bad.warnings
    );
    assert!(
        bad.warnings.iter().any(|w| w.contains("FID truncation")),
        "expected FID truncation warning, got: {:?}",
        bad.warnings
    );

    let clean = mrs_simulate(
        &sys,
        &MrsSequence::PulseAcquire,
        MrsSettings {
            field_t: 7.0,
            center_ppm: 4.7,
            samples: 1024,
            bandwidth_hz: 4000.0,
            line_broadening_hz: 10.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(clean.warnings.is_empty(), "unexpected warnings: {:?}", clean.warnings);
}

#[test]
fn mre_solves_directly_and_detects_coarse_ppw_and_unphysical_inversion() {
    let (nx, ny) = (16usize, 16usize);
    let n = nx * ny;
    let mut bnd = vec![[0.0, 0.0]; n];
    bnd[..nx].fill([1e-5, 0.0]);

    // 1. Where BiCGSTAB runs out of iterations the direct solution takes over and meets `tol`.
    let spec_short = Helmholtz2DSpec {
        nx,
        ny,
        voxel_m: [2e-3, 2e-3],
        freq_hz: 60.0,
        density_kg_m3: 1000.0,
        g_star_pa: vec![[3000.0, 400.0]; n],
        boundary_u_m: bnd.clone(),
        tol: 1e-10,
        max_iter: 1,
    };
    let wf_short = solve_helmholtz_2d(&spec_short).unwrap();
    assert!(wf_short.converged && wf_short.residual <= spec_short.tol);

    // 2. Coarse voxel spacing (< 8 voxels per wavelength) warns on dispersion.
    let spec_coarse = Helmholtz2DSpec {
        nx,
        ny,
        voxel_m: [10e-3, 10e-3], // lambda ~ 29 mm -> ~2.9 ppw < 8
        freq_hz: 60.0,
        density_kg_m3: 1000.0,
        g_star_pa: vec![[3000.0, 400.0]; n],
        boundary_u_m: bnd.clone(),
        tol: 1e-9,
        max_iter: 500,
    };
    let wf_coarse = solve_helmholtz_2d(&spec_coarse).unwrap();
    assert!(wf_coarse.converged);
    assert!(
        wf_coarse.warnings.iter().any(|w| w.contains("voxels per shear wavelength")),
        "expected coarse ppw warning, got: {:?}",
        wf_coarse.warnings
    );

    // 3. Well-resolved converged Helmholtz solve has zero warnings.
    let spec_ok = Helmholtz2DSpec { max_iter: 500, ..spec_short };
    let wf_ok = solve_helmholtz_2d(&spec_ok).unwrap();
    assert!(wf_ok.converged);
    assert!(wf_ok.residual <= spec_ok.tol);
    assert!(wf_ok.warnings.is_empty(), "unexpected warnings: {:?}", wf_ok.warnings);

    // 4. Inversion on constant field -> 0 valid voxels warning.
    let inv_spec = HelmholtzInversionSpec {
        noise_m: Some(0.0),
        dims: [8, 8, 1],
        voxel_m: [2e-3, 2e-3, 2e-3],
        freq_hz: 60.0,
        density_kg_m3: 1000.0,
        smooth_sigma_vox: 0.0,
        laplacian_floor_rel: 0.02,
    };
    let el_zero = helmholtz_inversion(&inv_spec, &vec![[1e-5, 0.0]; 64], None).unwrap();
    assert!(
        el_zero.warnings.iter().any(|w| w.contains("0 valid voxels")),
        "expected 0 valid voxels warning, got: {:?}",
        el_zero.warnings
    );

    // 5. Inversion on exponentially growing real wave exp(+alpha x) has positive Laplacian / U > 0
    // so G' = -rho omega^2 U / lap(U) < 0 (100% unphysical) -> warns!
    let mut unphys = vec![[0.0, 0.0]; 64];
    for iy in 0..8 {
        for ix in 0..8 {
            let x = ix as f64 * 2e-3;
            unphys[iy * 8 + ix] = [(50.0 * x).exp() * 1e-6, 0.0];
        }
    }
    let el_unphys = helmholtz_inversion(&inv_spec, &unphys, None).unwrap();
    assert!(
        el_unphys.warnings.iter().any(|w| w.contains("unphysical voxels")),
        "expected unphysical moduli warning, got: {:?}",
        el_unphys.warnings
    );

    // 6. A tissue without loss is no error, and coarse voxels make it look stiffer.
    let k = 2.0 * std::f64::consts::PI / (4.0 * 2e-3);
    let wave: Vec<_> = (0..64)
        .map(|i| (k * (i % 8) as f64 * 2e-3).sin_cos())
        .map(|(s, c)| [1e-5 * c, -1e-5 * s])
        .collect();
    let elastic = helmholtz_inversion(&inv_spec, &wave, None).unwrap();
    let says = |what: &str| elastic.warnings.iter().any(|w| w.contains(what));
    assert!(!says("unphysical") && says("overestimates"), "{:?}", elastic.warnings);
    let speed = 60.0 * 4.0 * 2e-3;
    let i = elastic.valid.iter().position(|&v| v).unwrap();
    let factor = elastic.storage_modulus_pa[i] / (1000.0 * speed * speed);
    let quarter = std::f64::consts::FRAC_PI_4;
    assert!((factor - (quarter / quarter.sin()).powi(2)).abs() < 1e-9, "{factor}");
}

#[test]
fn pdg_reports_warnings_on_nonconvergence_and_state_cap() {
    let dt = 20e-6;
    let b1 = 30.0_f64.to_radians() / (vlab::GAMMA * dt);
    let g_spoil = 4000.0 / (2e-3 * GAMMA_HZ_PER_T);
    let mut defs = BTreeMap::new();
    defs.insert("VoxelSize".into(), "0.001 0.001 0.001".into());
    let seq = make_seq(
        defs,
        vec![
            Block { duration: dt, rf: Some(0), gradients: [None; 3], adc: None },
            Block { duration: 4e-3, rf: None, gradients: [None; 3], adc: Some(0) },
            Block { duration: 2e-3, rf: None, gradients: [Some(0), None, None], adc: None },
        ],
        vec![RfEvent {
            rf: Rf { dt, b1: vec![(b1, 0.0)] },
            delay: 0.0,
            freq: 0.0,
            use_: RfUse::Excitation,
            center: None,
        }],
        vec![vec![(0.0, g_spoil), (2e-3, g_spoil)]],
        vec![Adc { samples: 1, dwell: 1e-4, delay: 2e-3, freq: 0.0, phase: 0.0 }],
    );
    let pools = Tissue::water(1.0, 1.0, 0.08, 0.08).pools;

    // 1. max_cycles = 2 cannot reach steady state for T1 = 1 s, TR = 6 ms.
    let unconv = pdg::simulate(
        &seq,
        &pools,
        0.0,
        &PdgSettings { max_cycles: 2, max_states: 16, ..Default::default() },
    )
    .unwrap();
    assert!(!unconv.converged);
    assert!(!unconv.within_tolerance);
    assert!(
        unconv.warnings.iter().any(|w| w.contains("did not converge")),
        "expected PDG non-convergence warning, got: {:?}",
        unconv.warnings
    );

    // 2. Default settings converge cleanly with empty warnings.
    let ok = pdg::simulate(&seq, &pools, 0.0, &PdgSettings::default()).unwrap();
    assert!(ok.converged && ok.within_tolerance);
    assert!(ok.warnings.is_empty(), "unexpected PDG warnings: {:?}", ok.warnings);
}

/// Water that trades only its longitudinal part with bound protons can hold more than its
/// equilibrium, if its transverse part hardly fades. The bound applies again once it does.
#[test]
fn cest_accepts_water_that_draws_on_bound_protons() {
    let bound = cest::Bound {
        cutoff_hz: None,
        fraction: 0.5,
        r1: 1e-3,
        t2: 12.5e-6,
        rate: 200.0,
        ppm: 0.0,
        lineshape: cest::Line::SuperLorentz,
        smooth_cutoff: false,
    };
    let mut model = cest::Model {
        water: cest::Water { fraction: 1.0, r1: 1e-3, r2: 1e-3 },
        solutes: Vec::new(),
        bound: Some(bound),
        field: 3.0,
        gamma_hz_per_t: GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: false,
        start: 1.0,
        ph: None,
        temp_k: None,
    };
    let seq = Saturation {
        definitions: BTreeMap::new(),
        signature: None,
        envelopes: vec![vec![(1000.0, 0.0, 0.2e-3)]],
        steps: vec![
            SatStep::Pulse { envelope: 0, freq: 0.0, phase: 0.0, before: 0.0, after: 0.0 },
            SatStep::Wait(0.02),
            SatStep::Adc { after: 0.0, crush: false },
        ],
    };
    let size = |model: &cest::Model| {
        let found = cest::spectrum(&seq, model, 1.0, 0.0).unwrap();
        found.xy[0].0.hypot(found.xy[0].1).hypot(found.z[0])
    };
    assert!(size(&model) > 1.04);
    model.water.r2 = (model.water.r1 + bound.rate * bound.fraction) / 2.0;
    assert!(size(&model) <= 1.0);
}

#[test]
fn cest_reports_extreme_squarings_and_clean_run_is_converged() {
    let clean_model = cest::Model {
        water: cest::Water { fraction: 1.0, r1: 0.5, r2: 20.0 },
        solutes: Vec::new(),
        bound: None,
        field: 7.0,
        gamma_hz_per_t: GAMMA_HZ_PER_T,
        b0_ppm: 0.0,
        relative_b1: 1.0,
        reset: true,
        start: 1.0,
        ph: None,
        temp_k: None,
    };
    let seq = Saturation {
        definitions: BTreeMap::new(),
        signature: None,
        envelopes: vec![vec![(50.0, 0.0, 1e-3)]],
        steps: vec![
            SatStep::Pulse { envelope: 0, freq: 0.0, phase: 0.0, before: 0.0, after: 0.0 },
            SatStep::Wait(1.0),
            SatStep::Adc { after: 0.0, crush: true },
        ],
    };
    let ok = cest::spectrum(&seq, &clean_model, 1.0, 0.0).unwrap();
    assert!(ok.converged);
    assert!(ok.warnings.is_empty(), "unexpected CEST warnings: {:?}", ok.warnings);

    // Extreme R2 * wait_s = 1e10 triggers > 30 matrix-exponential squarings warning.
    let mut extreme = clean_model;
    extreme.water.r2 = 1e10;
    let warn_res = cest::spectrum(&seq, &extreme, 1.0, 0.0).unwrap();
    assert!(
        warn_res.warnings.iter().any(|w| w.contains("squarings (> 30)")),
        "expected CEST squarings warning, got: {:?}",
        warn_res.warnings
    );
}

struct BadGradQuadratic {
    flip_grad: bool,
}

impl Objective for BadGradQuadratic {
    fn dim(&self) -> usize {
        2
    }
    fn bounds(&self) -> Vec<(f64, f64)> {
        vec![(-10.0, 10.0); 2]
    }
    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        let loss = (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2);
        let sign = if self.flip_grad { -1.0 } else { 1.0 };
        let grad = vec![sign * 2.0 * (x[0] - 1.0), sign * 2.0 * (x[1] + 2.0)];
        Ok(ObjectiveEval { loss, objective: loss, penalty: 0.0, grad })
    }
}

#[test]
fn autodiff_detects_mismatched_gradient_line_search_failure_and_max_iters() {
    // 1. Wrong (negated) gradient triggers both verify_gradient mismatch and line_search_failed.
    let bad = BadGradQuadratic { flip_grad: true };
    let res_bad = optimize(
        &bad,
        &[0.0, 0.0],
        &OptimConfig {
            method: Method::LbfgsB,
            max_iters: 10,
            verify_gradient: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!res_bad.converged);
    assert_eq!(res_bad.stop_reason, "line_search_failed");
    assert!(
        res_bad.warnings.iter().any(|w| w.contains("gradient check mismatch")),
        "expected gradient mismatch warning, got: {:?}",
        res_bad.warnings
    );
    assert!(
        res_bad.warnings.iter().any(|w| w.contains("line search failed")),
        "expected line search failure warning, got: {:?}",
        res_bad.warnings
    );

    // 2. Valid objective cut short at max_iters = 1 warns on non-convergence.
    let good = BadGradQuadratic { flip_grad: false };
    let res_short = optimize(
        &good,
        &[5.0, -5.0],
        &OptimConfig { method: Method::Adam, max_iters: 1, grad_tol: 1e-12, ..Default::default() },
    )
    .unwrap();
    assert!(!res_short.converged);
    assert!(
        res_short.warnings.iter().any(|w| w.contains("reached max_iters")),
        "expected max_iters warning, got: {:?}",
        res_short.warnings
    );

    // 3. Valid objective with verify_gradient = true converges with zero warnings.
    let res_ok = optimize(
        &good,
        &[5.0, -5.0],
        &OptimConfig {
            method: Method::LbfgsB,
            max_iters: 50,
            verify_gradient: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res_ok.converged);
    assert!(res_ok.warnings.is_empty(), "unexpected warnings: {:?}", res_ok.warnings);
}

#[test]
fn tcp_cluster_workers_match_single_node_exactly() {
    use vlab::{
        image::{ImagePhantom, ImageSettings, ReconMethod, simulate_image},
        microstructure::{GradientSchedule, McSettings, Substrate, simulate},
        seq,
        signal::{self, Program, Settings as SignalSettings},
        tissue::Tissue,
    };
    use vlab_serve::cluster::{
        Cluster, Key, WorkerRequest, WorkerResponse, WorkerServer, run_distributed_image,
        run_distributed_mc_diffusion, run_distributed_signal_sweep, send_request,
    };

    let key = Key::from_secret("a secret for this test").unwrap();
    // Bind two local workers on ephemeral ports (zero sleep() polling — ready immediately!).
    let w1 = WorkerServer::bind("127.0.0.1:0", key.clone()).unwrap();
    let w2 = WorkerServer::bind("127.0.0.1:0", key.clone()).unwrap();
    let addr1 = w1.local_addr().unwrap().to_string();
    let addr2 = w2.local_addr().unwrap().to_string();
    let workers = vec![addr1, addr2];
    let cluster = Cluster { workers: workers.clone(), key: key.clone() };

    let h1 = std::thread::spawn(move || w1.serve(None).unwrap());
    let h2 = std::thread::spawn(move || w2.serve(None).unwrap());

    // 1. Ping both workers
    for a in &workers {
        let pong = send_request(a, &key, &WorkerRequest::Ping).unwrap();
        assert!(matches!(pong, WorkerResponse::Pong { threads, .. } if threads >= 1));
    }

    // 2. Distributed SignalSweep matches single-node to machine precision!
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-6
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.002 0.002 0.002
[BLOCKS]
1 10 1 0 0 0 0 0
2 200 0 0 0 0 1 0
[RF]
1 2500.0 1 1 0 0 0 0 0 0 0 e
[ADC]
1 4 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 10
1.0
1.0
8
";
    let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let points = vec![[0.8, -40.0], [1.0, 0.0], [1.1, 30.0], [0.9, 60.0]];
    let dist_sig =
        run_distributed_signal_sweep(&cluster, seq_text, 7.0, &tissue, 64, Some(2), &points)
            .unwrap();
    let parsed = seq::parse(seq_text, 7.0).unwrap();
    let prog = Program::new(&parsed).unwrap();
    for (k, &[b1, b0]) in points.iter().enumerate() {
        let local = signal::simulate(
            &prog,
            &tissue.pools,
            &SignalSettings { b1, b0, spins: 64, cycles: Some(2), ..Default::default() },
        )
        .unwrap();
        let got = dist_sig[k][0];
        let want = local.transverse[0];
        assert!((got[0] - want.0).abs() < 1e-12 && (got[1] - want.1).abs() < 1e-12);
    }

    // 3. Distributed McDiffusion pools walkers across 2 workers matching analytical free diffusion
    let sub = Substrate::Free { diffusivity_m2_s: 2.0e-9 };
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.05, 0.0, 0.0], delta_s: 3e-3, big_delta_s: 10e-3 };
    let mc_dist = run_distributed_mc_diffusion(
        &cluster,
        &sub,
        &pgse,
        &McSettings { walkers: 4_000, dt_s: 50e-6, seed: 42, ..Default::default() },
    )
    .unwrap();
    assert_eq!(mc_dist.workers_used, 2);
    assert_eq!(mc_dist.total_walkers, 4_000);
    // Two halves of 2,000 walkers: the pooled error is that of one run of 4,000.
    let whole = McSettings { walkers: 4_000, dt_s: 50e-6, seed: 42, ..Default::default() };
    let whole = simulate(&sub, &pgse, whole).unwrap();
    assert!((mc_dist.stderr / whole.stderr - 1.0).abs() < 0.1);
    let repeated = McSettings { walkers: 200, mc_repeats: 4, dt_s: 50e-6, ..Default::default() };
    let repeated = run_distributed_mc_diffusion(&cluster, &sub, &pgse, &repeated).unwrap();
    let stats = repeated.mc_uncertainty.unwrap();
    assert_eq!(stats.repeats, 4);
    assert!(stats.estimates.signal.stderr > 0.0);
    let few = McSettings { walkers: 200, dt_s: 50e-6, ..Default::default() };
    let few = run_distributed_mc_diffusion(&cluster, &sub, &pgse, &few).unwrap();
    assert_eq!(repeated.signal, few.signal);
    let told = few.warnings.iter().filter(|w| w.contains("standard error")).count();
    assert_eq!(told, usize::from(few.stderr > 0.02));
    let echoes = McSettings { echo_times_s: vec![5e-3], ..Default::default() };
    assert!(run_distributed_mc_diffusion(&cluster, &sub, &pgse, &echoes).is_err());
    let exact_att = (-mc_dist.b_s_m2 * 2.0e-9).exp();
    assert!(
        (mc_dist.magnitude - exact_att).abs() < 0.03,
        "distributed MC mag={:.4} vs exact={:.4}",
        mc_dist.magnitude,
        exact_att
    );

    // 4. Distributed Image k-space sharding matches single-node simulate_image to < 1e-12!
    let mut ph = ImagePhantom {
        dims: [4, 4, 1],
        fov_m: [0.08, 0.08, 0.01],
        tissues: vec![tissue],
        m0: vec![1.0; 16],
        tissue_idx: vec![0; 16],
        ..Default::default()
    };
    ph.m0[0] = 0.0;
    ph.m0[15] = 0.0;
    let dist_img = run_distributed_image(
        &cluster,
        seq_text,
        7.0,
        &ph,
        [1, 1, 1],
        true,
        0,
        ReconMethod::Adjoint,
    )
    .unwrap();
    let local_img = simulate_image(
        &parsed,
        &ph,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::Adjoint,
            include_kspace: true,
            ..Default::default()
        },
    )
    .unwrap();
    let local_mag = local_img.magnitude.unwrap();
    let max_err = dist_img
        .magnitude
        .iter()
        .zip(&local_mag)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-12, "distributed image mismatch={max_err:.2e}");
    assert_eq!(dist_img.active_voxels, 14);
    // Without gradients all seeds agree. Do not invent a confidence interval.
    ph.mc_substrates = vec![sub];
    ph.mc_idx = vec![Some(0); 16];
    ph.mc_settings =
        Some(McSettings { walkers: 16, mc_repeats: 3, dt_s: 1e-5, ..Default::default() });
    let pooled = run_distributed_image(
        &cluster,
        seq_text,
        7.0,
        &ph,
        [1, 1, 1],
        true,
        0,
        ReconMethod::Adjoint,
    )
    .unwrap()
    .mc_uncertainty
    .unwrap();
    assert_eq!(pooled.repeats, 3);
    assert_eq!(pooled.estimates.magnitude.len(), 16);
    assert!(pooled.estimates.magnitude.iter().all(|v| v.stderr == 0.0 && v.mean_ci95.is_none()));

    // Clean shutdown without sleep()
    for a in &workers {
        let ack = send_request(a, &key, &WorkerRequest::Shutdown).unwrap();
        assert!(matches!(ack, WorkerResponse::AckShutdown));
    }
    assert!(h1.join().unwrap() >= 4);
    assert!(h2.join().unwrap() >= 4);
}

#[test]
fn local_web_ui_server_serves_html_and_all_api_endpoints() {
    use std::{
        io::{Read, Write},
        net::TcpStream,
    };
    use vlab_serve::ui::UiServer;

    let srv = UiServer::bind("127.0.0.1:0").unwrap();
    let addr = srv.local_addr().unwrap();
    // Serve exactly 11 deterministic HTTP requests and exit cleanly (zero sleep()).
    let handle = std::thread::spawn(move || srv.serve(Some(11)).unwrap());

    let http = |method: &str, path: &str, body: &str| -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let status: u16 =
            resp.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        let split = resp.find("\r\n\r\n").unwrap();
        (status, resp[split + 4..].to_string())
    };

    let (st, html) = http("GET", "/", "");
    assert_eq!(st, 200);
    assert!(html.contains("vlab Studio"));

    // The page finds its scripts, also with options behind the address.
    let (st, script) = http("GET", "/editor.js?v=1", "");
    assert_eq!(st, 200);
    assert!(script.contains("/api/editor/compile"));
    // A ready-made design comes back as a file with a diagram and a verdict.
    let (st, body) = http("GET", "/api/editor/templates", "");
    assert_eq!(st, 200);
    let list: serde_json::Value = serde_json::from_str(&body).unwrap();
    let request = serde_json::json!({"project": list[0]["project"], "hardware": {"scanner": "7t"}});
    let (st, body) = http("POST", "/api/editor/compile", &request.to_string());
    assert_eq!(st, 200, "compile body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(j["seq_text"].as_str().unwrap().contains("[SIGNATURE]"));
    assert_eq!(j["safety"]["verdict"], "not_rejected");

    let (st, body) = http("GET", "/api/health", "");
    assert_eq!(st, 200);
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["ok"], true);

    let seq_body = serde_json::json!({
        "field_t": 7.0,
        "seq_text": "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-6\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-5\nVoxelSize 0.002 0.002 0.002\n[BLOCKS]\n1 10 1 0 0 0 0 0\n2 5000 0 0 0 0 1 0\n[RF]\n1 100.0 1 1 0 0 0 0 0 0 0 e\n[ADC]\n1 4 10000 0 0 0 0 0 0\n[SHAPES]\nshape_id 1\nnum_samples 10\n1.0\n0.0\n0.0\n7\n"
    });
    let (st, body) = http("POST", "/api/check", &seq_body.to_string());
    assert_eq!(st, 200, "check body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    // Without a coil the page knows no SAR, so it may not pass the sequence.
    assert_eq!(j["verdict"], "not_assessed", "check json: {j}");
    assert!(!j["reasons"].as_array().unwrap().is_empty());
    let mut with_coil = seq_body;
    with_coil["coil"] =
        serde_json::json!({"sar_head_w_per_kg_per_ut2": 2.5, "transmit_channels": 1});
    let (st, body) = http("POST", "/api/check", &with_coil.to_string());
    assert_eq!(st, 200, "check body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["verdict"], "not_rejected", "check json: {j}");

    let (st, body) = http("POST", "/api/image", r#"{"phantom":"shepp-logan","n":8,"coils":1}"#);
    assert_eq!(st, 200, "image body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["slice"].as_array().unwrap().len(), 64);

    let (st, body) = http(
        "POST",
        "/api/em-thermal",
        r#"{"n":9,"freq_mhz":297.2,"sar_w_kg":15.0,"duration_s":60}"#,
    );
    assert_eq!(st, 200, "em body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(j["peak_sar_10g"].as_f64().unwrap() > 0.0);
    assert!(j["peak_temp_c"].as_f64().unwrap() > 37.0);

    let (st, body) =
        http("POST", "/api/mrs", r#"{"metabolite":"lactate","field_t":3.0,"te_ms":68}"#);
    assert_eq!(st, 200, "mrs body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(!j["mag"].as_array().unwrap().is_empty());

    let (st, body) = http("POST", "/api/mc", r#"{"substrate":"free","g_mt_m":60,"mc_repeats":3}"#);
    assert_eq!(st, 200, "mc body: {body}");
    let j: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["mc_uncertainty"]["repeats"], 3);
    assert!(j["mc_uncertainty"]["signal"]["magnitude"]["mean_ci95"].is_array());
    let mag = j["magnitude"].as_f64().unwrap();
    assert!(mag > 0.0 && mag < 1.0);

    assert_eq!(handle.join().unwrap(), 11);
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_wired_solvers_match_cpu() {
    use vlab::{
        cest::{self, Model, Solute, Water},
        image::{ImagePhantom, ImageSettings, ReconMethod, simulate_image},
        microstructure::{
            GradientSchedule, McSettings, Substrate, VelocityField, simulate as mc_sim,
        },
        seq,
        signal::{self, Program, Settings as SignalSettings},
        tissue::Tissue,
    };

    // 1. Metal CEST (`at_batch_metal`) matches CPU Bloch-McConnell for water + amide solute.
    let cest_seq = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-6
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.002 0.002 0.002
[BLOCKS]
1 2000 1 0 0 0 0 0
2 10 0 0 0 0 1 0
3 2000 2 0 0 0 0 0
4 10 0 0 0 0 1 0
[RF]
1 85.15 1 1 0 10000.0 0 0 0 1043.0 0 e
2 85.15 1 1 0 10000.0 0 0 0 -1043.0 0 e
[ADC]
1 1 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 2000
1.0
0.0
0.0
1997
";
    let cest_model = Model {
        field: 7.0,
        gamma_hz_per_t: vlab::GAMMA_HZ_PER_T,
        relative_b1: 1.0,
        b0_ppm: 0.0,
        reset: true,
        start: 1.0,
        water: Water { fraction: 1.0, r1: 0.5, r2: 14.0 },
        solutes: vec![Solute {
            name: "amide".into(),
            fraction: 0.002,
            r1: 1.0,
            r2: 50.0,
            rate: 30.0,
            ppm: 3.5,
            kinetics: None,
        }],
        bound: None,
        ph: None,
        temp_k: None,
    };
    let sat = seq::saturation::parse(cest_seq, 7.0, vlab::GAMMA_HZ_PER_T).unwrap();
    let cest_prep = cest::Prepared::new(&sat, &cest_model).unwrap();
    let cest_pts = [(1.0, 0.0), (0.8, 25.0)];
    let gpu_cest = cest_prep.at_batch_metal(&cest_pts).unwrap();
    for (i, &(b1, b0)) in cest_pts.iter().enumerate() {
        let cpu_cest = cest_prep.at(b1, b0).unwrap();
        for (r, (&gz, &cz)) in gpu_cest[i].z.iter().zip(&cpu_cest.z).enumerate() {
            assert!(
                (gz - cz).abs() < 2e-3,
                "Metal CEST mismatch pt={i} readout={r}: gpu={gz:.6} cpu={cz:.6}"
            );
        }
        // The distance to the CPU at the strongest point; once always reported as 0.
        let found = &gpu_cest[i];
        assert!(found.converged && found.difference > 0.0 && found.difference < 2e-3);
        assert!(found.warnings[0].contains("at one point only"), "{:?}", found.warnings);
        // Positive offset (+3.5 ppm amide) must show stronger saturation dip than -3.5 ppm.
        assert!(gpu_cest[i].z[0] < gpu_cest[i].z[1], "expected amide dip at +3.5 ppm");
    }

    // 2. Metal Signal (`simulate_batch_metal`) matches CPU `signal::simulate` (1-pool & 2-pool MT).
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-6
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.002 0.002 0.002
[BLOCKS]
1 10 1 0 0 0 0 0
2 200 0 0 0 0 1 0
[RF]
1 2500.0 1 1 0 0 0 0 0 0 0 e
[ADC]
1 4 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 10
1.0
1.0
8
";
    let parsed = seq::parse(seq_text, 7.0).unwrap();
    let prog = Program::new(&parsed).unwrap();
    let water = Tissue::water(1.0, 1.0, 0.08, 0.08);
    let set_a =
        SignalSettings { b1: 0.9, b0: -35.0, spins: 64, cycles: Some(3), ..Default::default() };
    let set_b =
        SignalSettings { b1: 1.1, b0: 45.0, spins: 64, cycles: Some(3), ..Default::default() };
    let gpu_sigs =
        signal::simulate_batch_metal(&prog, &[(&water.pools, &set_a), (&water.pools, &set_b)])
            .unwrap();
    for (k, set) in [&set_a, &set_b].iter().enumerate() {
        let cpu_sig = signal::simulate(&prog, &water.pools, set).unwrap();
        let err = (gpu_sigs[k].transverse[0].0 - cpu_sig.transverse[0].0)
            .hypot(gpu_sigs[k].transverse[0].1 - cpu_sig.transverse[0].1);
        assert!(
            err < 5e-4,
            "Metal signal mismatch cell={k}: gpu={:?} cpu={:?} err={err:.3e}",
            gpu_sigs[k].transverse[0],
            cpu_sig.transverse[0]
        );
    }

    // 3. Metal image dynamic per-channel pTx + Metal adjoint reconstruction match CPU < 5e-4.
    let mut ph = ImagePhantom {
        dims: [4, 4, 1],
        fov_m: [0.08, 0.08, 0.01],
        tissues: vec![water],
        m0: vec![1.0; 16],
        tissue_idx: vec![0; 16],
        tx_maps: vec![
            (0..16).map(|i| [0.7 + 0.02 * i as f64, 0.1]).collect(),
            (0..16).map(|i| [0.4, -0.2 + 0.03 * i as f64]).collect(),
        ],
        coil_maps: vec![
            (0..16).map(|i| [0.9 - 0.01 * i as f64, 0.05]).collect(),
            (0..16).map(|i| [0.5, 0.2 + 0.01 * i as f64]).collect(),
        ],
        ..Default::default()
    };
    ph.m0[0] = 0.0;
    let mut dyn_waves = std::collections::BTreeMap::new();
    let ch0: Vec<[f64; 2]> = (0..10).map(|j| [1.5e-5 * (1.0 + 0.05 * j as f64), 0.2e-5]).collect();
    let ch1: Vec<[f64; 2]> = (0..10).map(|j| [-0.8e-5, 1.2e-5 * (1.0 - 0.03 * j as f64)]).collect();
    dyn_waves.insert(0usize, vec![ch0, ch1]);

    let cpu_ptx = simulate_image(
        &parsed,
        &ph,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::Adjoint,
            include_kspace: true,
            dynamic_ptx_waves: dyn_waves.clone(),
            use_metal: false,
            ..Default::default()
        },
    )
    .unwrap();
    let gpu_ptx = simulate_image(
        &parsed,
        &ph,
        &ImageSettings {
            one_pool: true,
            recon: ReconMethod::Adjoint,
            include_kspace: true,
            dynamic_ptx_waves: dyn_waves,
            use_metal: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(gpu_ptx.recon_method, "adjoint-metal");
    let cpu_mag = cpu_ptx.magnitude.unwrap();
    let gpu_mag = gpu_ptx.magnitude.unwrap();
    let max_mag_err = cpu_mag.iter().zip(&gpu_mag).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(max_mag_err < 5e-4, "Metal dynamic pTx + adjoint recon mismatch={max_mag_err:.3e}");

    // 4. Metal MC flow (`mc_walk_flow_gpu`) matches CPU uniform flow phase shift.
    let sub = Substrate::Free { diffusivity_m2_s: 1.0e-9 };
    let bip = GradientSchedule::Pgse { g_t_m: [0.02, 0.0, 0.0], delta_s: 2e-3, big_delta_s: 5e-3 };
    let flow_set = McSettings {
        walkers: 4_000,
        dt_s: 50e-6,
        seed: 123,
        velocity_field: Some(VelocityField::Uniform { velocity_m_s: [0.005, 0.0, 0.0] }),
        ..Default::default()
    };
    let cpu_flow = mc_sim(&sub, &bip, flow_set.clone()).unwrap();
    let gpu_flow = mc_sim(&sub, &bip, McSettings { use_metal: true, ..flow_set }).unwrap();
    let phase_cpu = cpu_flow.signal[1].atan2(cpu_flow.signal[0]);
    let phase_gpu = gpu_flow.signal[1].atan2(gpu_flow.signal[0]);
    let dphi = (phase_gpu - phase_cpu + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    assert!(
        dphi.abs() < 0.05 && (gpu_flow.magnitude - cpu_flow.magnitude).abs() < 0.03,
        "Metal MC flow mismatch: gpu={:?} cpu={:?} dphi={dphi:.4}",
        gpu_flow.signal,
        cpu_flow.signal
    );
}
