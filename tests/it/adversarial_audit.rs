//! Targeted regression tests for bugs discovered and fixed during the full-repo adversarial audit.

use std::f64::consts::TAU;
use vlab::{
    Nucleus, acquisition,
    autodiff::{
        bloch::REST6,
        gradient::{GradientDesignProblem, MomentTarget},
        image::{DiffImageArgs, diff_image_forward_vjp},
        objectives::{Objective, ObjectiveEval},
        optim::{Method, OptimConfig, optimize},
        ptx::{PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxVoxel},
        sequence::DiffSequence,
    },
    compartment::{
        BoundPool, Experiment, Lineshape, Restriction, Shape, VoxelModel, WaterExchange, WaterPool,
        ihmt::{Model as IhmtModel, Step as IhmtStep},
    },
    error::Error,
    hardware::{
        girf::{B0Eddy, GradientModel, GradientModelKind, LinearEddy},
        motion::MotionModel,
        vop::validate_hermitian_psd,
    },
    image::{
        ImagePhantom, ImageSettings, NufftPlan, ReconMethod, b0_corrected_reconstruct,
        cg_sense_reconstruct, dipole_field_hz, grappa_reconstruct, nufft_reconstruct, reconstruct,
        sense_reconstruct, simulate_image,
    },
    microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
    },
    mre::{
        Helmholtz2DSpec, HelmholtzInversionSpec, PhaseSign, extract_wave_field,
        helmholtz_inversion, solve_helmholtz_2d,
    },
    mrs::{MrsSequence, MrsSettings, SpinSystem, simulate as mrs_simulate},
    mt::{State, TwoPool},
    pdg::{PdgSettings, simulate as pdg_simulate},
    pulse,
    reduced::Model as ReducedModel,
    safety::{
        self, Coil, Scanner, Verdict,
        nerves::{Axis, GradientSystem},
    },
    seq::{self, saturation},
    tissue::Tissue,
};

#[test]
fn mt_jordan_degenerate_and_large_rate_modes() {
    let pools = TwoPool {
        bound_fraction: 0.0,
        k_bound_to_water: 10.0,
        r1_water: 11.0,
        r1_bound: 1.0,
        t2_water: 0.08,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    let t = 0.05;
    let s = pools.free(State { water: [0.0, 0.0, 0.0], bound: [0.0, 0.0, 1.0] }, 0.0, t);
    let expected_zb = 1.0 - 10.0 * t * (-11.0 * t).exp();
    assert!(
        (s.bound[2] - expected_zb).abs() < 1e-12,
        "Jordan term dropped: got {} vs expected {expected_zb}",
        s.bound[2]
    );

    let huge = TwoPool {
        bound_fraction: 0.1,
        k_bound_to_water: 1e160,
        r1_water: 1.0,
        r1_bound: 1.0,
        t2_water: 0.08,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    assert!(huge.t1_slow().is_finite() && huge.t1_slow() > 0.0);
    assert!(huge.t1_fast().is_finite() && huge.t1_fast() > 0.0);
}

#[test]
fn pulse_zero_amplitude_and_reduced_validation() {
    let w = pulse::wurst(0.0, 1e-3, 1000.0, 10e-6, 10e-6);
    assert!(w.b1.iter().all(|&(x, y)| x.is_finite() && y.is_finite() && x == 0.0 && y == 0.0));

    let oi = pulse::offset_independent(1e-3, 1000.0, 10e-6, 10e-6, |_| 0.0);
    assert!(oi.b1.iter().all(|&(x, y)| x.is_finite() && y.is_finite() && x == 0.0 && y == 0.0));

    let m = ReducedModel {
        start: vec![1.0],
        a: vec![-1.0],
        b: vec![0.0],
        c: vec![0.0],
        dt: 1e-3,
        dx: 1e-6,
    };
    assert!(m.echoes(&[0.0, 0.0, 0.0], 2).is_err());
    let bad_m = ReducedModel { start: vec![f64::NAN], ..m };
    assert!(bad_m.echoes(&[0.0, 0.0], 2).is_err());
}

#[test]
fn seq_signature_whitespace_and_label_overflow_and_saturation_validation() {
    let bad_sig = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 10 0 0 0 0 0 0
  [SIGNATURE]
Type md5
Hash 00000000000000000000000000000000
";
    assert!(seq::parse(bad_sig, 7.0).is_err());

    let minimal = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 10 0 0 0 0 0 0
";
    assert!(seq::parse(minimal, 0.0).is_err());
    assert!(seq::parse(minimal, -3.0).is_err());
    assert!(seq::parse(minimal, f64::NAN).is_err());

    let label_ovf = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 10 0 0 0 0 0 1
[EXTENSIONS]
1 1 1 2
2 2 1 0
extension LABELSET 1
1 1 REV
extension LABELINC 2
1 2147483647 REV
";
    let parsed = seq::parse(label_ovf, 7.0).expect("saturating label inc should succeed");
    assert!(parsed.block_labels[0].rev);

    let dangling_adc = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 10 0 0 0 0 99 0
";
    assert!(saturation::parse(dangling_adc, 7.0, vlab::GAMMA_HZ_PER_T).is_err());
    assert!(saturation::parse(dangling_adc, f64::NAN, vlab::GAMMA_HZ_PER_T).is_err());
}

#[test]
fn acquisition_constant_periodic_gradient_has_zero_steady_state_eddy() {
    let text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
VoxelSize 0.001 0.001 0.001
[BLOCKS]
1 100 1 1 0 0 0 0
2 100 0 1 0 0 1 0
[RF]
1 2500.0 1 0 0 50 0 0 0 0 0 e
[GRADIENTS]
1 100.0 100.0 100.0 2 0 0
[ADC]
1 2 10000 500 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 100
1
0
0
97
shape_id 2
num_samples 100
1
0
0
97
";
    let s = seq::parse(text, 7.0).expect("valid constant-gradient seq");
    let sys = acquisition::System {
        name: "test".into(),
        source: "test".into(),
        linear: [vec![acquisition::Decay { amplitude: -0.05, tau_s: 0.01 }], vec![], vec![]],
        b0: [vec![acquisition::Decay { amplitude: 500.0, tau_s: 0.01 }], vec![], vec![]],
    };
    let acq = acquisition::acquisition(&s, Some(&sys)).expect("acquisition");
    let h = acq.lines[0].history.as_ref().expect("history");
    let dk = h.delta_k_per_m.expect("delta_k");
    let dp = h.delta_phase_cycles.expect("delta_phase");
    assert!(dk[0].abs() < 1e-9, "constant periodic gradient had phantom eddy dk={dk:?}");
    assert!(dp.abs() < 1e-9, "constant periodic gradient had phantom eddy dphase={dp}");
}

#[test]
fn compartment_pool_groups_preserves_places_and_validates_bounds() {
    let text = include_str!("../seq/cycle_alias.seq");
    let s = seq::parse(text, 7.0).unwrap();
    let base = WaterPool {
        name: "p0".into(),
        fraction: 0.25,
        t1: 1.0,
        t2: 0.08,
        t2star: 0.08,
        freq_offset_hz: 0.0,
        diffusion: WaterPool::iso_diffusion(1.0),
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    };
    let mut pools = Vec::new();
    for i in 0..4 {
        let mut w = base.clone();
        w.name = format!("p{i}");
        pools.push(w);
    }
    let model = VoxelModel {
        name: "four_same".into(),
        m0: 1.0,
        water: pools,
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    };
    let exp = Experiment::at_places(&s, vec![[0.0, 0.0, 0.0]]).unwrap();
    let prep = exp.prepare(&model, 1.0).unwrap();
    let out = prep.at(0.0, Some(3), true).unwrap();
    let tot = out.total[0];
    let at0 = out.places[0][0];
    assert!(
        (tot.0 - at0.0).abs() < 1e-12 && (tot.1 - at0.1).abs() < 1e-12,
        "PoolGroups dropped multiplicity in Output::places: total={tot:?}, places[0]={at0:?}"
    );

    let mut bad_ex = model.clone();
    bad_ex.water[0].fraction = 1.0 - 3e-12;
    bad_ex.water[1].fraction = 1e-12;
    bad_ex.water[2].fraction = 1e-12;
    bad_ex.water[3].fraction = 1e-12;
    bad_ex.water_exchange.push(WaterExchange { from: 0, to: 1, rate: 1e6 });
    assert!(bad_ex.validate().is_err());

    let mut bad_bound = model.clone();
    bad_bound.bound.push(BoundPool {
        name: "b".into(),
        pool_ratio: 0.1,
        r1: 1.0,
        t2: 1e-15,
        lineshape: Lineshape::Lorentz,
        freq_offset_hz: 0.0,
        ..BoundPool::default()
    });
    assert!(bad_bound.validate().is_err());

    let mut bad_res = model.clone();
    bad_res.water[0].restriction = Some(Restriction {
        shape: Shape::Sphere,
        radius: 1e-200,
        diffusivity: 1e-9,
        axis: [0.0, 0.0, 1.0],
    });
    assert!(bad_res.validate().is_err());

    let d_mat = WaterPool::aniso_diffusion(2.0, 0.5, [0.0, 0.0, 1e200]);
    assert!((d_mat[2][2] - 2e-9).abs() < 1e-15 && (d_mat[0][0] - 0.5e-9).abs() < 1e-15);

    let ih = IhmtModel {
        ratio: 0.1,
        delta: 0.5,
        water_r1: 1.0,
        bound_r1: 1.0,
        dipolar_r1: 100.0,
        exchange: 20.0,
        local_hz: 1000.0,
    };
    let step = IhmtStep { seconds: 1e-3, bands: &[(1e160, 0.0)] };
    assert!(ih.prepare(&[step]).is_ok());
}

#[test]
fn pdg_validation_and_bound_pool_immobile_under_diffusion() {
    let text = include_str!("../seq/cycle_alias.seq");
    let s = seq::parse(text, 7.0).unwrap();
    let pools = Tissue::water(1.0, 1.0, 0.08, 0.08).pools;
    let bad = PdgSettings { cycles: Some(usize::MAX), ..Default::default() };
    assert!(pdg_simulate(&s, &pools, 0.0, &bad).is_err());

    let decoupled_mt = TwoPool {
        bound_fraction: 0.2,
        k_bound_to_water: 0.0,
        r1_water: 1.0,
        r1_bound: 1.0,
        t2_water: 0.08,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    let res = pdg_simulate(
        &s,
        &decoupled_mt,
        0.0,
        &PdgSettings { cycles: Some(4), diffusion_m2_s: 2e-9, ..Default::default() },
    )
    .unwrap();
    assert!(res.transverse.iter().all(|t| t[0].is_finite() && t[1].is_finite()));
}

#[test]
fn autodiff_lbfgs_infinite_bounds_and_validation_and_ptx_export() {
    struct Quad1D;
    impl Objective for Quad1D {
        fn dim(&self) -> usize {
            1
        }
        fn bounds(&self) -> Vec<(f64, f64)> {
            vec![(0.0, f64::INFINITY)]
        }
        fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
            let d = x[0] - 2.0;
            Ok(ObjectiveEval { loss: d * d, objective: d * d, penalty: 0.0, grad: vec![2.0 * d] })
        }
    }
    let cfg = OptimConfig { method: Method::LbfgsB, max_iters: 30, ..Default::default() };
    let res = optimize(&Quad1D, &[10.0], &cfg).expect("L-BFGS-B with +inf bound");
    assert!(
        (res.x[0] - 2.0).abs() < 1e-6,
        "L-BFGS-B prematurely stopped on [0, +inf): x={}",
        res.x[0]
    );

    struct BadBounds;
    impl Objective for BadBounds {
        fn dim(&self) -> usize {
            1
        }
        fn bounds(&self) -> Vec<(f64, f64)> {
            vec![(5.0, 1.0)]
        }
        fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
            Ok(ObjectiveEval { loss: x[0], objective: x[0], penalty: 0.0, grad: vec![1.0] })
        }
    }
    assert!(optimize(&BadBounds, &[2.0], &cfg).is_err());

    let gprob = GradientDesignProblem {
        n_steps: 4,
        dt_s: 1e-4,
        g_max_t_m: 0.04,
        slew_weight: 1.0,
        energy_weight: 0.0,
        target: MomentTarget { m0: f64::NAN, w0: 0.0, m1: 0.0, w1: 0.0, m2: None, w2: 0.0 },
        girf: None,
        pns: None,
    };
    assert!(gprob.check().is_err());
    let mut gprob_ok = gprob;
    gprob_ok.target.m0 = 0.0;
    assert!(gprob_ok.evaluate(&[0.0, f64::NAN, 0.0, 0.0]).is_err());

    let empty_seq = DiffSequence { events: vec![], voxel_m: [1e-3; 3], span: [1.0; 3] };
    assert!(empty_seq.to_pulseq_text().is_err());

    let vox = PtxVoxel {
        xyz_m: [0.0, 0.0, 0.0],
        b0_hz: 0.0,
        hz_per_volt: vec![[100.0, 0.0]; 8],
        weight: 1.0,
        target_flip_deg: 30.0,
        target_state: [0.0, -0.5, 0.8660254],
    };
    let bad_pen = PtxPenalties { duty_tr_s: 1e-5, ..Default::default() };
    assert!(
        PtxPulseProblem::new(PtxConfig {
            tissue: Tissue::water(1.0, 1.0, 0.08, 0.08).pools,
            lineshape: vlab::autodiff::Lineshape::Lorentz,
            initial: REST6,
            channels: 8,
            samples: 10,
            dt_s: 1e-4,
            voxels: vec![vox.clone()],
            objective: PtxObjective::MagnitudeFlip,
            penalties: bad_pen,
            fixed_gradient_t_m: None,
            optimize_gradient: false,
            vop_model: None,
        })
        .is_err()
    );
    let pen =
        PtxPenalties { duty_tr_s: 1e-2, max_channel_volts: Some(100.0), ..Default::default() };
    let prob = PtxPulseProblem::new(PtxConfig {
        tissue: Tissue::water(1.0, 1.0, 0.08, 0.08).pools,
        lineshape: vlab::autodiff::Lineshape::Lorentz,
        initial: REST6,
        channels: 8,
        samples: 1,
        dt_s: 1e-4,
        voxels: vec![vox],
        objective: PtxObjective::MagnitudeFlip,
        penalties: pen,
        fixed_gradient_t_m: Some(vec![[0.0, 0.0, 0.01]]),
        optimize_gradient: false,
        vop_model: None,
    })
    .unwrap();
    let mut big_x = vec![0.0; prob.dim()];
    big_x[0] = 1e200;
    prob.project(&mut big_x);
    assert!((big_x[0] - 100.0).abs() < 1e-9 && big_x[1].abs() < 1e-9);
    let seq_txt = prob.to_pulseq_15(&big_x, 100.0).unwrap();
    let (reparsed, _) =
        seq::ptx::cycle_drives(&seq_txt, 7.0, 8).expect("exported n=1 pTx sequence must parse");
    // The gradient of the pulse, the ramp towards it and the way back to zero.
    assert_eq!(reparsed.gradients.len(), 3);
    // The file as a whole starts and ends at zero, without a jump, and keeps the moment that the
    // pulse had at its end.
    let (mut last, mut moment, mut at_end_of_pulse) = (0.0_f64, 0.0_f64, 0.0_f64);
    for block in &reparsed.blocks {
        let wave = block.gradients[2].map_or(&[][..], |g| &reparsed.gradients[g]);
        if let Some(&(_, first)) = wave.first() {
            assert!((first - last).abs() < 1e-6, "jump from {last} to {first}");
            last = wave[wave.len() - 1].1;
        }
        for w in wave.windows(2) {
            let ((t0, g0), (t1, g1)) = (w[0], w[1]);
            assert!((g1 - g0).abs() <= 200.0 * (t1 - t0) * (1.0 + 1e-6), "{wave:?}");
            moment += 0.5 * (g0 + g1) * (t1 - t0);
        }
        if block.rf.is_some() {
            at_end_of_pulse = moment;
        }
    }
    assert!(last.abs() < 1e-9 && at_end_of_pulse > 0.9e-6, "{last} {at_end_of_pulse}");
    assert!((moment - at_end_of_pulse).abs() < 1e-3 * at_end_of_pulse, "{moment}");
}

#[test]
fn image_nufft_odd_dims_and_recon_validation_and_dipole_nyquist() {
    let dims = [5, 5, 1];
    let fov = [0.2, 0.2, 0.01];
    let k: Vec<[f64; 3]> = (-2..=2)
        .flat_map(|ky| (-2..=2).map(move |kx| [kx as f64 / fov[0], ky as f64 / fov[1], 0.0]))
        .collect();
    let plan = NufftPlan::new(&k, dims, fov).unwrap();
    let mut img = vec![[0.0, 0.0]; 25];
    img[2 * 5 + 2] = [1.0, 0.0];
    let ks = plan.forward(&img);
    for (i, &val) in ks.iter().enumerate() {
        assert!(
            val[0] > 0.9 && val[1].abs() < 1e-3,
            "odd-dim NUFFT shifted center voxel at k[{i}]: got {val:?}"
        );
    }

    assert!(NufftPlan::new(&[[1e308, 0.0, 0.0]], dims, [1.0, 1.0, 1.0]).is_err());

    let mut phantom = ImagePhantom {
        dims: [4, 4, 1],
        fov_m: [0.2, 0.2, 0.01],
        tissues: vec![Tissue::water(1e-16, 1.0, 0.08, 0.08)],
        tissue_idx: vec![0; 16],
        m0: vec![1e-16; 16],
        b0_hz: vec![],
        b1_rel: vec![],
        coil_maps: vec![],
        tx_maps: vec![],
        diffusion_um2_ms: vec![],
        spectral_components: vec![],
        ..ImagePhantom::default()
    };
    let k4: Vec<[f64; 3]> = (-2..2)
        .flat_map(|ky| (-2..2).map(move |kx| [kx as f64 / 0.2, ky as f64 / 0.2, 0.0]))
        .collect();
    let ks4: Vec<Vec<[f64; 2]>> = vec![vec![[1e-16, 0.0]]; 16];
    assert!(reconstruct(&phantom, &k4, &ks4, ReconMethod::None).is_err());

    let cg = cg_sense_reconstruct(&phantom, &k4, &ks4, 0.0, 10).unwrap();
    let peak = cg.magnitude.iter().copied().fold(0.0_f64, f64::max);
    assert!(peak > 1e-17, "CG zeroed out small-amplitude signal: peak={peak}");

    let ks_2c: Vec<Vec<[f64; 2]>> = vec![vec![[1.0, 0.0], [0.0, 1.0]]; 16];
    assert!(cg_sense_reconstruct(&phantom, &k4, &ks_2c, 1e-4, 5).is_err());
    assert!(b0_corrected_reconstruct(&phantom, &k4, &[0.0; 16], &ks_2c, 1e-4, 5).is_err());

    phantom.b0_hz = vec![0.0; 2];
    assert!(nufft_reconstruct(&phantom, &k4, &ks4).is_err());
    assert!(sense_reconstruct(&phantom, &k4, &ks_2c, 1e-4).is_err());
    assert!(cg_sense_reconstruct(&phantom, &k4, &ks4, 1e-4, 5).is_err());
    assert!(grappa_reconstruct(&phantom, &k4, &ks_2c, 1e-4).is_err());
    assert!(b0_corrected_reconstruct(&phantom, &k4, &[0.0; 16], &ks4, 1e-4, 5).is_err());

    phantom.b0_hz.clear();
    let bad_bar = vec![vec![[f64::NAN, 0.0]]];
    assert!(
        diff_image_forward_vjp(
            &DiffImageArgs {
                phantom: &phantom,
                tr_s: 0.02,
                te_s: 0.005,
                samples_per_tr: 1,
                alpha: &[0.2],
                phi: &[0.0],
                kx: &[0.0],
                ky: &[0.0],
            },
            &bad_bar,
        )
        .is_err()
    );

    let mut chi = vec![0.0; 16];
    chi[2 * 4 + 2] = 1.0;
    let f = dipole_field_hz(
        &chi,
        [4, 4, 1],
        [0.04, 0.04, 0.01],
        7.0,
        [1.0, 1.0, 0.0],
        false,
        Nucleus::H1,
    )
    .unwrap();
    assert!((f[4 + 3] - f[3 * 4 + 1]).abs() < 1e-10, "Nyquist asymmetry broke dipole symmetry");
}

#[test]
fn image_short_t2_pulse_is_continuous_at_b0_threshold() {
    let text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 2e-4
[BLOCKS]
1 20 1 0 0 0 0 0
2 20 0 0 0 0 1 0
[RF]
1 1250.0 1 0 0 100 0 0 0 0 0 e
[ADC]
1 1 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 1
1
";
    let s = seq::parse(text, 7.0).unwrap();
    let p0 = ImagePhantom {
        dims: [1, 1, 1],
        fov_m: [0.02, 0.02, 0.01],
        tissues: vec![Tissue::water(1.0, 1.0, 50e-6, 50e-6)],
        tissue_idx: vec![0],
        m0: vec![1.0],
        b0_hz: vec![0.0],
        b1_rel: vec![1.0],
        coil_maps: vec![],
        tx_maps: vec![],
        diffusion_um2_ms: vec![],
        spectral_components: vec![],
        ..ImagePhantom::default()
    };
    let p1 = ImagePhantom { b0_hz: vec![1e-10], ..p0.clone() };
    let set = ImageSettings { one_pool: true, recon: ReconMethod::None, ..Default::default() };
    let r0 = simulate_image(&s, &p0, &set).unwrap();
    let r1 = simulate_image(&s, &p1, &set).unwrap();
    let k0 = r0.kspace.as_ref().unwrap()[0][0];
    let k1 = r1.kspace.as_ref().unwrap()[0][0];
    let m0 = k0[0].hypot(k0[1]);
    let m1 = k1[0].hypot(k1[1]);
    assert!(
        (m0 - m1).abs() < 1e-6,
        "17x Lie-Trotter discontinuity across b0 = 1e-12 Hz: m0={m0}, m1={m1}"
    );
}

#[test]
fn microstructure_kurtosis_central_moments_and_mre_and_mrs_fixes() {
    let sub = Substrate::Cylinders {
        cylinders: vec![CylinderSpec {
            center: [0.0, 0.0],
            radius_m: 3e-6,
            outer_radius_m: 4.5e-6,
        }],
        axis: [0.0, 0.0, 1.0],
        box_size_m: None,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: Some(2e-9),
        permeability_m_s: 0.0,
    };
    let sched =
        GradientSchedule::Pgse { g_t_m: [1e-4, 0.0, 0.0], delta_s: 0.005, big_delta_s: 0.01 };
    let set = McSettings {
        walkers: 2000,
        dt_s: 1e-4,
        seed: 7,
        refocus_b0: false,
        field_t: 7.0,
        b0_dir: [1.0, 0.0, 0.0],
        myelin_chi_iso_ppm: -0.1,
        myelin_chi_aniso_ppm: -0.1,
        myelin_water_density: 0.0,
        ..Default::default()
    };
    let res = mc_simulate(&sub, &sched, set.clone()).unwrap();
    // The constant field of the wall gives the water a common phase, which has no share in the
    // kurtosis. Two independent places in a disc differ by a displacement of excess kurtosis -1/2.
    let no_chi = McSettings { myelin_chi_iso_ppm: 0.0, myelin_chi_aniso_ppm: 0.0, ..set };
    let plain = mc_simulate(&sub, &sched, no_chi).unwrap();
    assert!(
        (res.kurtosis_app - plain.kurtosis_app).abs() < 1e-6,
        "{} {}",
        res.kurtosis_app,
        plain.kurtosis_app
    );
    assert!((-0.5..-0.3).contains(&res.kurtosis_app), "{}", res.kurtosis_app);

    let n_off = 8usize;
    let offsets: Vec<f64> = (0..n_off).map(|m| TAU * m as f64 / n_off as f64).collect();
    let amp = 2.6;
    let phi0 = 0.7;
    let imgs: Vec<Vec<[f64; 2]>> = offsets
        .iter()
        .map(|&th| {
            let ph = phi0 + amp * th.cos();
            vec![[ph.cos(), ph.sin()]]
        })
        .collect();
    let refs: Vec<&[[f64; 2]]> = imgs.iter().map(Vec::as_slice).collect();
    let extracted =
        extract_wave_field(&refs, &offsets, [1.0, 0.0], PhaseSign::Signal).unwrap().wave_re_im;
    assert!(
        (extracted[0][0] - amp).abs() < 1e-10 && extracted[0][1].abs() < 1e-10,
        "Bessel J0 sign flip in extract_wave_field: got {:?}",
        extracted[0]
    );

    let (nx, ny) = (9usize, 9usize);
    let mut bnd = vec![[0.0, 0.0]; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 {
                bnd[iy * nx + ix] = [1e-16, 0.0];
            }
        }
    }
    let wf = solve_helmholtz_2d(&Helmholtz2DSpec {
        nx,
        ny,
        voxel_m: [2e-3, 2e-3],
        freq_hz: 50.0,
        density_kg_m3: 1000.0,
        g_star_pa: vec![[3000.0, 500.0]; nx * ny],
        boundary_u_m: bnd,
        tol: 1e-9,
        max_iter: 400,
    })
    .unwrap();
    assert!(wf.residual < 1e-8 && wf.u_m[4 * nx + 4][0].abs() > 1e-17);

    assert!(
        helmholtz_inversion(
            &HelmholtzInversionSpec {
                dims: [5, 5, 1],
                voxel_m: [1e-200, 1e-3, 1e-3],
                freq_hz: 60.0,
                density_kg_m3: 1000.0,
                smooth_sigma_vox: 0.0,
                laplacian_floor_rel: 1e-6,
                noise_m: None,
            },
            &vec![[1e-6, 0.0]; 25],
            None,
        )
        .is_err()
    );

    let omega = TAU * 60.0;
    let g_loss = 500.0;
    let kappa = (1000.0 * omega * omega / (2.0 * g_loss)).sqrt();
    let dx = 1e-3;
    let mut wave = vec![[0.0, 0.0]; 7];
    for (ix, slot) in wave.iter_mut().enumerate() {
        let x = ix as f64 * dx;
        let e = (kappa * x).exp();
        *slot = [e * (kappa * x).cos(), e * (kappa * x).sin()];
    }
    let el = helmholtz_inversion(
        &HelmholtzInversionSpec {
            dims: [7, 1, 1],
            voxel_m: [dx, dx, dx],
            freq_hz: 60.0,
            density_kg_m3: 1000.0,
            smooth_sigma_vox: 0.0,
            laplacian_floor_rel: 1e-6,
            noise_m: None,
        },
        &wave,
        None,
    )
    .unwrap();
    assert!(el.valid[3] && el.wave_speed_m_s[3] > 0.0, "viscous fluid got wave_speed=0");

    let sys = SpinSystem {
        name: "one".into(),
        shifts_ppm: vec![2.0],
        couplings: vec![],
        t2_s: Some(0.2),
        t1_s: None,
        scale: 1.0,
    };
    let bad_bw = MrsSettings { bandwidth_hz: 1e-320, ..Default::default() };
    assert!(mrs_simulate(&sys, &MrsSequence::PulseAcquire, bad_bw).is_err());
    let bad_field = MrsSettings { field_t: 1e308, ..Default::default() };
    assert!(mrs_simulate(&sys, &MrsSequence::PulseAcquire, bad_field).is_err());
}

#[test]
fn hardware_girf_area_and_periodic_eddy_and_vop_and_motion_and_safety() {
    let flat_seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 100 0 1 0 0 0 0
2 100 0 0 0 0 0 0
[GRADIENTS]
1 425774.78518 425774.78518 425774.78518 1 0 0
[SHAPES]
shape_id 1
num_samples 100
1
1
98
";
    let seq_flat = seq::parse(flat_seq_text, 7.0).unwrap();
    let id_girf = GradientModel {
        name: "identity".into(),
        source: "test".into(),
        raster_s: Some(1e-5),
        steady_state: false,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [0.0, 0.0, 0.0],
            lowpass_hz: [None, None, None],
            eddy_linear: vec![],
            eddy_b0: vec![],
        },
    };
    let out = id_girf.apply(&seq_flat).unwrap();
    let gid = out.blocks[0].gradients[0].expect("block 0 gradient kept");
    let area: f64 =
        out.gradients[gid].windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
    let orig_area: f64 =
        seq_flat.gradients[0].windows(2).map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0)).sum();
    assert!(
        (area - orig_area).abs() <= 1e-9 * orig_area,
        "identity GIRF lost gradient area: got {area} vs orig {orig_area}"
    );

    let ramp_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 2 0 1 0 0 0 0
[GRADIENTS]
1 425774.78518 0.0 425774.78518 1 0 0
[SHAPES]
shape_id 1
num_samples 2
0
1
";
    let seq_ramp = seq::parse(ramp_text, 7.0).unwrap();
    let eddy_girf = GradientModel {
        name: "eddy".into(),
        source: "test".into(),
        raster_s: Some(1e-5),
        steady_state: true,
        thermal_drift: None,
        kind: GradientModelKind::Parametric {
            scale: [1.0, 1.0, 1.0],
            delay_s: [0.0, 0.0, 0.0],
            lowpass_hz: [None, None, None],
            eddy_linear: vec![LinearEddy {
                from_axis: 0,
                to_axis: 0,
                amplitude: 0.1,
                tau_s: 0.005,
            }],
            eddy_b0: vec![B0Eddy { from_axis: 0, hz_per_t_per_m: 100.0, tau_s: 0.005 }],
        },
    };
    let out_ramp = eddy_girf.apply(&seq_ramp).unwrap();
    let b0_w = out_ramp.b0_offset(0).expect("B0 eddy present");
    assert!(b0_w[0].1 < -0.1, "periodic wrap-around eddy jump was dropped: b0(0+) = {}", b0_w[0].1);

    let bad_vop = vec![vec![[-1e308, 1e308]]];
    assert!(validate_hermitian_psd(&bad_vop, 1, "bad").is_err());

    let mot = MotionModel::WaveField {
        dims: [2, 2, 2],
        origin_m: [0.0, 0.0, 0.0],
        voxel_m: [0.01, 0.01, 0.01],
        freq_hz: 60.0,
        phase_rad: 0.0,
        re_m: (0..8).map(|i| [i as f64 * 1e-4, 0.0, 0.0]).collect(),
        im_m: vec![[0.0; 3]; 8],
    };
    let jac_out = mot.local_jacobian_at([-0.5, -0.5, -0.5], 0.0);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (jac_out[i][j] - expected).abs() < 1e-12,
                "nonzero strain outside WaveField grid: jac={jac_out:?}"
            );
        }
    }

    // Sequence with no gradient on axis x: negative x gradient limit must yield NotAssessed.
    let idle_seq = seq::parse(
        "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
[BLOCKS]
1 100 0 0 0 0 0 0
",
        7.0,
    )
    .unwrap();
    let grad_sys = GradientSystem {
        name: "bad".into(),
        source: "test".into(),
        preclinical: true,
        x: Axis { gradient_mt_per_m: Some(-10.0), ..Default::default() },
        y: Axis::default(),
        z: Axis::default(),
        ..GradientSystem::default()
    };
    let coil = Coil {
        name: "test".into(),
        source: "test".into(),
        transmit_channels: Some(1),
        b1_peak_max_ut: Some(25.0),
        sar_factor: Some(0.1),
        ..Default::default()
    };
    let rep = safety::check_with(
        &idle_seq,
        &coil,
        &Scanner { gradients: Some(&grad_sys), fields: None, ..Scanner::default() },
    )
    .unwrap();
    assert_eq!(rep.verdict, Verdict::NotAssessed);
}
