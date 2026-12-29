use crate::common;
#[allow(unused_imports)]
use common::Builder;
#[allow(unused_imports)]
use std::{collections::BTreeMap, f64::consts::PI, path::Path};
#[allow(unused_imports)]
use vlab::{
    GAMMA_HZ_PER_T,
    compartment::{self, PresetOptions},
    hardware::{
        motion::MotionModel,
        nonlinear::{DynamicB0Channel, NonlinearFields, PolyTerm},
    },
    pdg::{self, PdgSettings},
    pulse::block,
    seq::{Adc, Block, RfUse, Sequence},
    signal::{self, Program, Settings, Spread},
    tissue::Tissue,
    trajectory,
};

// =========================================================================
// Round 3 Feature 5a: 3D Microstructural Monte-Carlo Diffusion (beyond GPA)
// =========================================================================

#[test]
fn free_diffusion_follows_stejskal_tanner() {
    use vlab::microstructure::{GradientSchedule, McSettings, Substrate, simulate as mc_simulate};

    let d0 = 2.0e-9; // 2.0 um^2/ms
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.06, 0.0, 0.0], delta_s: 0.010, big_delta_s: 0.025 };
    let free = mc_simulate(
        &Substrate::Free { diffusivity_m2_s: d0 },
        &pgse,
        McSettings { walkers: 40_000, dt_s: 20e-6, seed: 101, ..McSettings::default() },
    )
    .expect("free mc");
    let exact_free = (-free.b_s_m2 * d0).exp();
    assert!(
        (free.magnitude - exact_free).abs() < 4.0 * free.stderr + 0.005,
        "free MC {:.4} vs exact {:.4} (stderr {:.4})",
        free.magnitude,
        exact_free,
        free.stderr
    );
}

/// Short-pulse PGSE between impermeable plates a = 10 um apart, beyond the Gaussian phase
/// approximation: in the long-Delta limit S(q) = sinc^2(q a), zero at q a = 1 and back to 0.047 at
/// q a = 1.43.
#[test]
fn walls_give_the_diffraction_minimum_and_its_rebound() {
    use vlab::microstructure::{GradientSchedule, McSettings, Substrate, simulate as mc_simulate};

    let a = 10e-6;
    let delta = 0.0005;
    let big_delta = 0.040; // D*Delta/a^2 = 2e-9 * 0.04 / 1e-10 = 0.8 -> deep diffusion diffraction
    let g_for_qa = |qa: f64| qa / (vlab::GAMMA_HZ_PER_T * delta * a);
    let plates = Substrate::ParallelPlates {
        spacing_m: a,
        normal: [1.0, 0.0, 0.0],
        diffusivity_m2_s: 2.5e-9,
        permeability_m_s: 0.0,
    };
    let s_dip = mc_simulate(
        &plates,
        &GradientSchedule::Pgse {
            g_t_m: [g_for_qa(1.0), 0.0, 0.0],
            delta_s: delta,
            big_delta_s: big_delta,
        },
        McSettings { walkers: 30_000, dt_s: 20e-6, seed: 202, ..McSettings::default() },
    )
    .expect("dip");
    let s_rebound = mc_simulate(
        &plates,
        &GradientSchedule::Pgse {
            g_t_m: [g_for_qa(1.43), 0.0, 0.0],
            delta_s: delta,
            big_delta_s: big_delta,
        },
        McSettings { walkers: 30_000, dt_s: 20e-6, seed: 203, ..McSettings::default() },
    )
    .expect("rebound");
    assert!(
        s_dip.magnitude < 0.025 && s_rebound.magnitude > s_dip.magnitude + 0.015,
        "Callaghan diffraction failed: S(qa=1.0)={:.4}, S(qa=1.43)={:.4}",
        s_dip.magnitude,
        s_rebound.magnitude
    );
}

/// Reference: MCMRSimulator 1.2.0, with D = 1.7 um^2/ms, Delta = 45 ms, delta = 20 ms and
/// G = 36 mT/m along x.
#[test]
fn a_closed_cylinder_and_sphere_agree_with_mcmrsimulator() {
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
    };

    let mcmr_sched =
        GradientSchedule::Pgse { g_t_m: [0.036, 0.0, 0.0], delta_s: 0.020, big_delta_s: 0.045 };
    let cyl8 = mc_simulate(
        &Substrate::Cylinders {
            cylinders: vec![CylinderSpec {
                center: [0.0, 0.0],
                radius_m: 8e-6,
                outer_radius_m: 0.0,
            }],
            axis: [0.0, 0.0, 1.0],
            intra_diffusivity_m2_s: 1.7e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            box_size_m: None,
        },
        &mcmr_sched,
        McSettings { walkers: 25_000, dt_s: 25e-6, seed: 303, ..McSettings::default() },
    )
    .expect("cyl8");
    // MCMRSimulator.jl reference for cylinder R=8 um: 0.70243 +/- 0.00507
    assert!(
        (cyl8.magnitude - 0.70243).abs() < 0.02,
        "cylinder R=8um MC {:.4} vs MCMRSimulator.jl 0.70243",
        cyl8.magnitude
    );

    let sph9 = mc_simulate(
        &Substrate::Sphere {
            radius_m: 9e-6,
            intra_diffusivity_m2_s: 1.7e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            spacing_m: None,
        },
        &mcmr_sched,
        McSettings { walkers: 25_000, dt_s: 25e-6, seed: 304, ..McSettings::default() },
    )
    .expect("sph9");
    // MCMRSimulator.jl reference for sphere R=9 um: 0.69992 +/- 0.00650
    assert!(
        (sph9.magnitude - 0.69992).abs() < 0.02,
        "sphere R=9um MC {:.4} vs MCMRSimulator.jl 0.69992",
        sph9.magnitude
    );
}

#[test]
fn a_mesh_of_two_walls_agrees_with_plates_and_permeable_plates_leak() {
    use vlab::microstructure::{
        GradientSchedule, McSettings, SpawnRegion, Substrate, simulate as mc_simulate,
    };

    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.06, 0.0, 0.0], delta_s: 0.010, big_delta_s: 0.025 };

    // Arbitrary 3D BVH triangle mesh (two parallel walls at x=0 and x=12 um) matches ParallelPlates
    let w = 12e-6;
    let big = 2e-3;
    let verts = vec![
        [0.0, -big, -big],
        [0.0, big, -big],
        [0.0, big, big],
        [0.0, -big, big],
        [w, -big, -big],
        [w, big, -big],
        [w, big, big],
        [w, -big, big],
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
    let mesh_res = mc_simulate(
        &Substrate::TriangleMesh {
            vertices: verts,
            triangles: tris,
            diffusivity_m2_s: 2.0e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            spawn_bounds_m: Some([[0.0, 0.0, 0.0], [w, 0.0, 0.0]]),
            spawn_region: SpawnRegion::All,
            periodic_box_m: None,
        },
        &pgse,
        McSettings { walkers: 10_000, dt_s: 25e-6, seed: 404, ..McSettings::default() },
    )
    .expect("mesh");
    let plates_ref = mc_simulate(
        &Substrate::ParallelPlates {
            spacing_m: w,
            normal: [1.0, 0.0, 0.0],
            diffusivity_m2_s: 2.0e-9,
            permeability_m_s: 0.0,
        },
        &pgse,
        McSettings { walkers: 10_000, dt_s: 25e-6, seed: 405, ..McSettings::default() },
    )
    .expect("plates ref");
    assert!(
        (mesh_res.magnitude - plates_ref.magnitude).abs() < 0.025,
        "BVH mesh {:.4} vs analytic plates {:.4}",
        mesh_res.magnitude,
        plates_ref.magnitude
    );

    // Flux-matched permeable membranes increase crossings & diffusivity monotonically
    let perm_0 = mc_simulate(
        &Substrate::ParallelPlates {
            spacing_m: 10e-6,
            normal: [1.0, 0.0, 0.0],
            diffusivity_m2_s: 2.0e-9,
            permeability_m_s: 0.0,
        },
        &pgse,
        McSettings { walkers: 8_000, dt_s: 25e-6, seed: 501, ..McSettings::default() },
    )
    .expect("perm0");
    let perm_hi = mc_simulate(
        &Substrate::ParallelPlates {
            spacing_m: 10e-6,
            normal: [1.0, 0.0, 0.0],
            diffusivity_m2_s: 2.0e-9,
            permeability_m_s: 5e-4, // high membrane permeability (500 um/s)
        },
        &pgse,
        McSettings { walkers: 8_000, dt_s: 25e-6, seed: 502, ..McSettings::default() },
    )
    .expect("perm_hi");
    assert_eq!(perm_0.membrane_crossings, 0);
    assert!(perm_hi.membrane_crossings > 1000);
    assert!(perm_hi.adc_m2_s > perm_0.adc_m2_s * 1.5);
}

#[test]
fn four_hundred_myelinated_axons_dephase_only_across_the_field() {
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
    };

    // Dense 400-axon packing (CellGrid2D + elastic bounce) + T2 / surface relaxation
    //    + Wharton-Bowtell myelin susceptibility orientation dependence (theta=0 vs theta=90 deg)!
    let grid_n = 20usize;
    let pitch = 4e-6;
    let mut dense_cyls = Vec::with_capacity(grid_n * grid_n);
    for iy in 0..grid_n {
        for ix in 0..grid_n {
            dense_cyls.push(CylinderSpec {
                center: [(ix as f64 + 0.5) * pitch, (iy as f64 + 0.5) * pitch],
                radius_m: 1.0e-6,
                outer_radius_m: 1.45e-6, // g-ratio ~ 0.69 myelin sheath
            });
        }
    }
    let dense_sub = Substrate::Cylinders {
        cylinders: dense_cyls,
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.7e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([grid_n as f64 * pitch, grid_n as f64 * pitch]),
    };
    let zero_grad = GradientSchedule::Waveform { dt_s: 50e-6, g_t_m: vec![[0.0; 3]; 400] }; // TE = 20 ms
    // Parallel to B0 (theta = 0): zero susceptibility dephasing; exact T2 = 40 ms -> exp(-0.02/0.04)
    let par_res = mc_simulate(
        &dense_sub,
        &zero_grad,
        McSettings {
            walkers: 4_000,
            dt_s: 50e-6,
            seed: 601,
            t2_intra_s: Some(0.040),
            t2_extra_s: Some(0.040),
            field_t: 7.0,
            b0_dir: [0.0, 0.0, 1.0],
            myelin_chi_iso_ppm: -0.10,
            myelin_chi_aniso_ppm: -0.10,
            ..McSettings::default()
        },
    )
    .expect("dense par");
    let exact_t2 = (-0.020_f64 / 0.040_f64).exp();
    assert!(
        (par_res.magnitude - exact_t2).abs() < 1e-4,
        "theta=0 T2 decay {:.5} vs exact {:.5}",
        par_res.magnitude,
        exact_t2
    );
    assert!(par_res.membrane_reflections > 50_000, "elastic reflections should occur");

    // Perpendicular to B0 (theta = 90 deg): Wharton-Bowtell dipole causes clear T2* dephasing & phase shift!
    let perp_res = mc_simulate(
        &dense_sub,
        &zero_grad,
        McSettings {
            walkers: 4_000,
            dt_s: 50e-6,
            seed: 602,
            t2_intra_s: Some(0.040),
            t2_extra_s: Some(0.040),
            field_t: 7.0,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: -0.10,
            myelin_chi_aniso_ppm: -0.10,
            ..McSettings::default()
        },
    )
    .expect("dense perp");
    assert!(
        perp_res.magnitude < par_res.magnitude - 0.005,
        "perpendicular myelinated axons should show T2* dephasing: perp={:.5} vs par={:.5}",
        perp_res.magnitude,
        par_res.magnitude
    );
}

#[test]
fn myelin_shifts_the_water_within_and_a_relaxing_wall_takes_signal() {
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
    };

    let zero_grad = GradientSchedule::Waveform { dt_s: 50e-6, g_t_m: vec![[0.0; 3]; 400] }; // TE = 20 ms

    // Exact closed-cylinder anisotropic intra-axonal frequency shift: dw = 3/4 * chi_a * ln(ro/ri)
    let r_in = 1.0e-6;
    let r_out = 1.5e-6;
    let chi_a = -0.12_f64;
    let single_myelin = Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0, 0.0], radius_m: r_in, outer_radius_m: r_out }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: None,
    };
    let shift_res = mc_simulate(
        &single_myelin,
        &zero_grad,
        McSettings {
            walkers: 500,
            dt_s: 50e-6,
            seed: 603,
            field_t: 7.0,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_aniso_ppm: chi_a,
            ..McSettings::default()
        },
    )
    .expect("myelin shift");
    let expected_phase =
        2.0 * PI * vlab::GAMMA_HZ_PER_T * 7.0 * 1e-6 * (0.75 * chi_a * (r_out / r_in).ln()) * 0.020;
    let got_phase = shift_res.signal[1].atan2(shift_res.signal[0]);
    assert!(
        (got_phase - expected_phase).abs() < 1e-6,
        "Wharton-Bowtell intra-axonal phase {got_phase:.6} vs exact {expected_phase:.6}"
    );
    // Surface relaxation strictly reduces magnitude
    let surf_res = mc_simulate(
        &single_myelin,
        &zero_grad,
        McSettings {
            walkers: 2_000,
            dt_s: 50e-6,
            seed: 604,
            surface_relaxivity_m_s: 5e-5,
            ..McSettings::default()
        },
    )
    .expect("surf relax");
    assert!(surf_res.magnitude < 0.75 && surf_res.magnitude > 0.05);
}

#[test]
fn impossible_walks_and_walls_are_refused() {
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, SpawnRegion, Substrate, simulate as mc_simulate,
    };

    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.06, 0.0, 0.0], delta_s: 0.010, big_delta_s: 0.025 };
    let plates = Substrate::ParallelPlates {
        spacing_m: 10e-6,
        normal: [1.0, 0.0, 0.0],
        diffusivity_m2_s: 2.5e-9,
        permeability_m_s: 0.0,
    };

    assert!(
        mc_simulate(
            &plates,
            &pgse,
            McSettings { walkers: 0, dt_s: 1e-5, seed: 1, ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &plates,
            &pgse,
            McSettings { walkers: 10, dt_s: -1e-5, seed: 1, ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &plates,
            &pgse,
            McSettings { t2_intra_s: Some(-0.01), ..McSettings::default() }
        )
        .is_err()
    );
    // Adversarial DoS / infinite-loop guard: oversized outer radius or negative sheath rejected
    assert!(
        mc_simulate(
            &Substrate::Cylinders {
                cylinders: vec![CylinderSpec {
                    center: [5e-6, 5e-6],
                    radius_m: 1e-6,
                    outer_radius_m: 6e-6, // >= half of 10 um box!
                }],
                axis: [0.0, 0.0, 1.0],
                intra_diffusivity_m2_s: 1.5e-9,
                extra_diffusivity_m2_s: Some(2.0e-9),
                permeability_m_s: 0.0,
                box_size_m: Some([10e-6, 10e-6]),
            },
            &pgse,
            McSettings { walkers: 100, dt_s: 50e-6, seed: 1, ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &Substrate::Cylinders {
                cylinders: vec![CylinderSpec {
                    center: [0.0, 0.0],
                    radius_m: 1e-6,
                    outer_radius_m: -1e-6,
                }],
                axis: [0.0, 0.0, 1.0],
                intra_diffusivity_m2_s: 1.5e-9,
                extra_diffusivity_m2_s: None,
                permeability_m_s: 0.0,
                box_size_m: None,
            },
            &pgse,
            McSettings::default()
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &Substrate::TriangleMesh {
                vertices: vec![[0.0; 3]],
                triangles: vec![[0, 1, 2]],
                diffusivity_m2_s: 1e-9,
                extra_diffusivity_m2_s: None,
                permeability_m_s: 0.0,
                spawn_bounds_m: None,
                spawn_region: SpawnRegion::All,
                periodic_box_m: None,
            },
            &pgse,
            McSettings::default()
        )
        .is_err()
    );
}

#[test]
fn myelin_three_compartment_fields_lorentz_multiecho_and_spheres() {
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, sample_field_hz,
        simulate as mc_simulate,
    };

    // 1. Exact Wharton & Bowtell (2012) Table 1 field probe across intra / myelin / extra
    //    at tilt angles theta = 0, 45, 90 deg and multiple azimuths/radii.
    let (r_in, r_out) = (1.0e-6, 1.5e-6);
    let (chi_i, chi_a, shift) = (-0.10, -0.10, 0.02);
    let field_t = 7.0;
    let larmor_ppm = vlab::GAMMA_HZ_PER_T * field_t * 1e-6;
    let single_cyl = Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0, 0.0], radius_m: r_in, outer_radius_m: r_out }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 0.0,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: None,
    };
    for theta_deg in [0.0_f64, 45.0, 90.0] {
        let th = theta_deg.to_radians();
        let (s, c) = (th.sin().powi(2), th.cos().powi(2));
        let set = McSettings {
            field_t,
            b0_dir: [th.sin(), 0.0, th.cos()],
            myelin_chi_iso_ppm: chi_i,
            myelin_chi_aniso_ppm: chi_a,
            myelin_shift_ppm: shift,
            ..McSettings::default()
        };
        let pts = [
            [0.3e-6, 0.2e-6, 0.0], // intra
            [1.25e-6, 0.0, 0.0],   // myelin phi = 0
            [0.0, 1.25e-6, 0.0],   // myelin phi = 90 deg
            [2.5e-6, 0.0, 0.0],    // extra phi = 0
            [0.0, 2.5e-6, 0.0],    // extra phi = 90 deg
            [2.0e-6, 2.0e-6, 0.0], // extra phi = 45 deg (cos 2phi = 0!)
        ];
        let got = sample_field_hz(&single_cyl, &set, &pts).expect("sample field");
        // Intra
        let want_in = larmor_ppm * 0.75 * chi_a * s * (r_out / r_in).ln();
        assert_eq!(got[0].1, 0);
        assert!((got[0].0 - want_in).abs() < 1e-10, "theta={theta_deg} intra");
        // Myelin at phi = 0 (h = +1) and phi = 90 deg (h = -1)
        for (idx, h) in [(1, 1.0_f64), (2, -1.0_f64)] {
            let r = 1.25e-6;
            let u = (r_in / r).powi(2);
            let want_m = larmor_ppm
                * (shift
                    + chi_i * 0.5 * (c - 1.0 / 3.0 - s * h * u)
                    + chi_a
                        * (s * (-5.0 / 12.0 - h * (1.0 + u) / 8.0 + 0.75 * (r_out / r).ln())
                            - c / 6.0));
            assert_eq!(got[idx].1, 1);
            assert!(
                (got[idx].0 - want_m).abs() < 1e-10,
                "theta={theta_deg} myelin[{idx}]: got={} want={want_m}",
                got[idx].0
            );
        }
        // Extra at phi = 0, 90, 45 deg
        for (idx, r, h) in [(3, 2.5e-6, 1.0), (4, 2.5e-6, -1.0), (5, (8.0e-12_f64).sqrt(), 0.0)] {
            let want_ex =
                larmor_ppm * (0.5 * chi_i + 0.125 * chi_a) * s * h * (r_out * r_out - r_in * r_in)
                    / (r * r);
            assert_eq!(got[idx].1, 2);
            assert!(
                (got[idx].0 - want_ex).abs() < 1e-10,
                "theta={theta_deg} extra[{idx}]: got={} want={want_ex}",
                got[idx].0
            );
        }
    }

    // 2. Three-compartment multi-echo GRE + myelin water compartment + CPMG spin-echo refocusing
    let pitch = 4.5e-6;
    let periodic_axon = Substrate::Cylinders {
        cylinders: vec![CylinderSpec {
            center: [0.5 * pitch, 0.5 * pitch],
            radius_m: r_in,
            outer_radius_m: r_out,
        }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 0.0,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: Some([pitch, pitch]),
    };
    let zero_30ms = GradientSchedule::Waveform { dt_s: 100e-6, g_t_m: vec![[0.0; 3]; 300] };
    let gre = mc_simulate(
        &periodic_axon,
        &zero_30ms,
        McSettings {
            walkers: 12_000,
            dt_s: 100e-6,
            seed: 701,
            t2_intra_s: Some(0.064),
            t2_myelin_s: Some(0.015),
            t2_extra_s: Some(0.048),
            field_t,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: chi_i,
            myelin_chi_aniso_ppm: chi_a,
            myelin_shift_ppm: shift,
            myelin_water_density: 0.5,
            lorentz_radius_m: Some(3.0 * pitch),
            echo_times_s: vec![0.005, 0.010, 0.020, 0.030],
            ..McSettings::default()
        },
    )
    .expect("3-comp GRE");
    assert_eq!(gre.echoes.len(), 4);
    assert!((gre.echoes[3].magnitude - gre.magnitude).abs() < 1e-12);
    let comps = gre.compartments.as_ref().expect("compartments");
    let c_in = comps.intra.as_ref().expect("intra");
    let c_my = comps.myelin.as_ref().expect("myelin");
    let c_ex = comps.extra.as_ref().expect("extra");
    assert!((c_in.fraction + c_my.fraction + c_ex.fraction - 1.0).abs() < 1e-12);
    // Wharton-Bowtell 2012 signature at theta=90 deg, chi_i=chi_a=-0.1, E=+0.02:
    // intra-axonal shifts NEGATIVE, myelin shifts POSITIVE!
    assert!(c_in.mean_freq_hz < -5.0, "intra freq={}", c_in.mean_freq_hz);
    assert!(c_my.mean_freq_hz > 15.0, "myelin freq={}", c_my.mean_freq_hz);
    // Myelin water decays much faster than intra-axonal water due to T2=15ms + intra-sheath gradient
    assert!(c_my.magnitude < c_in.magnitude * 0.4);

    // 3. Spin-echo refocusing (`refocus_times_s = [0.015]`) completely cancels static susceptibility
    //    dephasing at TE = 30 ms, leaving exact pure-T2 decay per compartment!
    let se_static = mc_simulate(
        &periodic_axon,
        &zero_30ms,
        McSettings {
            walkers: 6_000,
            dt_s: 100e-6,
            seed: 702,
            t2_intra_s: Some(0.064),
            t2_myelin_s: Some(0.015),
            t2_extra_s: Some(0.048),
            field_t,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: chi_i,
            myelin_chi_aniso_ppm: chi_a,
            myelin_shift_ppm: shift,
            myelin_water_density: 0.5,
            lorentz_radius_m: Some(3.0 * pitch),
            refocus_times_s: vec![0.015],
            ..McSettings::default()
        },
    )
    .expect("SE static");
    let se_c = se_static.compartments.as_ref().unwrap();
    assert!((se_c.intra.as_ref().unwrap().magnitude - (-0.030_f64 / 0.064).exp()).abs() < 1e-10);
    assert!((se_c.myelin.as_ref().unwrap().magnitude - (-0.030_f64 / 0.015).exp()).abs() < 1e-10);
    assert!((se_c.extra.as_ref().unwrap().magnitude - (-0.030_f64 / 0.048).exp()).abs() < 1e-10);

    // 4. Annular diffusion inside myelin sheath: causes reflections + irreversible SE dephasing vs static
    let periodic_diff = Substrate::Cylinders {
        cylinders: vec![CylinderSpec {
            center: [0.5 * pitch, 0.5 * pitch],
            radius_m: r_in,
            outer_radius_m: r_out,
        }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([pitch, pitch]),
    };
    let se_diff = mc_simulate(
        &periodic_diff,
        &zero_30ms,
        McSettings {
            walkers: 6_000,
            dt_s: 100e-6,
            seed: 702,
            t2_intra_s: Some(0.064),
            t2_myelin_s: Some(0.015),
            t2_extra_s: Some(0.048),
            field_t,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: chi_i,
            myelin_chi_aniso_ppm: chi_a,
            myelin_shift_ppm: shift,
            myelin_water_density: 0.5,
            myelin_diffusivity_m2_s: Some(0.5e-9),
            lorentz_radius_m: Some(3.0 * pitch),
            refocus_times_s: vec![0.015],
            ..McSettings::default()
        },
    )
    .expect("SE diff");
    assert!(se_diff.membrane_reflections > 10_000);
    assert!(
        se_diff.compartments.as_ref().unwrap().extra.as_ref().unwrap().magnitude
            < se_c.extra.as_ref().unwrap().magnitude - 1e-4,
        "diffusion in myelin dipole field must cause irreversible SE attenuation"
    );

    // 5. Spherical susceptibility dipole (iron/RBC): exact 0 inside, (chi/3)*(R/r)^3*(3 cos^2 th - 1) outside
    let sph = Substrate::Sphere {
        radius_m: 2.0e-6,
        intra_diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let sph_set = McSettings {
        field_t,
        b0_dir: [0.0, 0.0, 1.0],
        sphere_chi_ppm: 0.6,
        ..McSettings::default()
    };
    let sph_pts = [[0.5e-6, 0.0, 0.0], [0.0, 0.0, 4.0e-6], [4.0e-6, 0.0, 0.0]];
    let sph_f = sample_field_hz(&sph, &sph_set, &sph_pts).expect("sphere field");
    assert_eq!(sph_f[0], (0.0, 0));
    let pole = larmor_ppm * (0.6 / 3.0) * (2.0_f64 / 4.0).powi(3) * 2.0;
    let eq = -(larmor_ppm * (0.6 / 3.0) * (2.0_f64 / 4.0).powi(3));
    assert!((sph_f[1].0 - pole).abs() < 1e-10);
    assert!((sph_f[2].0 - eq).abs() < 1e-10);

    // Periodic sphere susceptibility causes GRE T2* decay
    let sph_per = Substrate::Sphere {
        radius_m: 2.0e-6,
        intra_diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(2.0e-9),
        permeability_m_s: 0.0,
        spacing_m: Some(8.0e-6),
    };
    let sph_gre = mc_simulate(
        &sph_per,
        &zero_30ms,
        McSettings {
            walkers: 4_000,
            dt_s: 100e-6,
            seed: 705,
            field_t,
            b0_dir: [0.0, 0.0, 1.0],
            sphere_chi_ppm: 0.6,
            ..McSettings::default()
        },
    )
    .expect("periodic sphere GRE");
    assert!(sph_gre.magnitude < 0.90, "expected sphere dipole dephasing: {}", sph_gre.magnitude);

    // 6. Adversarial validation guards
    assert!(
        mc_simulate(
            &periodic_axon,
            &zero_30ms,
            McSettings { myelin_water_density: -0.1, ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &periodic_axon,
            &zero_30ms,
            McSettings { lorentz_radius_m: Some(0.0), ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &periodic_axon,
            &zero_30ms,
            McSettings { echo_times_s: vec![0.050], ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &periodic_axon,
            &zero_30ms,
            McSettings { refocus_times_s: vec![0.0], ..McSettings::default() }
        )
        .is_err()
    );
}

#[test]
fn microstructure_membrane_mt_exchange_time_karger_crosscheck_and_xnuclei() {
    use vlab::{
        Nucleus,
        compartment::{Settings as CSettings, VoxelModel, WaterExchange, WaterPool},
        microstructure::{
            CylinderSpec, GradientSchedule, McSettings, Substrate, simulate as mc_simulate,
        },
    };

    // 1. Membrane Magnetisation Transfer (Brownstein-Tarr fast-diffusion limit in closed sphere):
    //    every exchange with the membrane costs the transverse magnetisation, saturated or not:
    //    R_surf = (3 / R) * (rho_2 + rho_mt) -> S(T) = exp(-R_surf * T).
    let r_sph = 4.0e-6;
    let d_in = 2.0e-9;
    let rho_mt = 20e-6; // 20 um/s -> rho * R / D = 0.04 << 1 (fast diffusion regime)
    let s_bound = 0.75;
    let total_t = 0.040;
    let zero_40ms =
        GradientSchedule::Pgse { g_t_m: [0.0; 3], delta_s: 0.005, big_delta_s: total_t - 0.005 };
    let closed_sph = Substrate::Sphere {
        radius_m: r_sph,
        intra_diffusivity_m2_s: d_in,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    let mt_off = mc_simulate(
        &closed_sph,
        &zero_40ms,
        McSettings {
            walkers: 6_000,
            dt_s: 20e-6,
            seed: 901,
            surface_mt_rate_m_s: rho_mt,
            mt_saturation: 0.0,
            ..McSettings::default()
        },
    )
    .expect("mt off");

    let mt_on = mc_simulate(
        &closed_sph,
        &zero_40ms,
        McSettings {
            walkers: 6_000,
            dt_s: 20e-6,
            seed: 901,
            surface_mt_rate_m_s: rho_mt,
            mt_saturation: s_bound,
            ..McSettings::default()
        },
    )
    .expect("mt on");
    assert_eq!(mt_on.magnitude, mt_off.magnitude);
    let expected_mt = (-(3.0 / r_sph) * rho_mt * total_t).exp();
    assert!(
        (mt_on.magnitude - expected_mt).abs() < 0.025,
        "membrane MT S={:.4} vs analytical Brownstein-Tarr {expected_mt:.4}",
        mt_on.magnitude
    );

    // 2. Permeable 3D cylinder packing: verify empirical `apparent_exchange_time_s` against
    //    exact geometric `t_ex = (1 - f_in) * R / (2 * kappa)` AND cross-check PGSE signal
    //    against `vlab::compartment::simulate` (2-pool Kärger/SMEX) along the cylinder axis!
    let r_cyl = 1.5e-6;
    let l_box = 4.5e-6;
    let f_in = PI * r_cyl * r_cyl / (l_box * l_box); // ~0.349
    let kappa = 30e-6; // 30 um/s -> t_ex = (1 - f_in) * R / (2 * kappa) ~ 16.3 ms
    let t_ex_exact = (1.0 - f_in) * r_cyl / (2.0 * kappa);
    let d_intra = 2.0e-9;
    let d_extra = 0.8e-9;
    let perm_cyls = Substrate::Cylinders {
        cylinders: vec![CylinderSpec {
            center: [0.5 * l_box, 0.5 * l_box],
            radius_m: r_cyl,
            outer_radius_m: 0.0,
        }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: d_intra,
        extra_diffusivity_m2_s: Some(d_extra),
        permeability_m_s: kappa,
        box_size_m: Some([l_box, l_box]),
    };
    // Gradient along cylinder axis (z): exact 1D diffusion along z with radial membrane exchange
    // (free along z in both compartments -> exact Kärger/SMEX ground truth!).
    let delta = 5e-3;
    let big_delta = 30e-3;
    let g_z = 0.055; // b ~ 1.5 ms/um^2
    let pgse =
        GradientSchedule::Pgse { g_t_m: [0.0, 0.0, g_z], delta_s: delta, big_delta_s: big_delta };
    let mc_ex = mc_simulate(
        &perm_cyls,
        &pgse,
        McSettings { walkers: 12_000, dt_s: 15e-6, seed: 902, ..McSettings::default() },
    )
    .expect("permeable cylinders MC");
    let tex_mc = mc_ex.apparent_exchange_time_s.expect("empirical t_ex");
    assert!(
        ((tex_mc - t_ex_exact) / t_ex_exact).abs() < 0.12,
        "MC t_ex={:.4}s vs exact geometric {:.4}s",
        tex_mc,
        t_ex_exact
    );

    // Build matching 2-pool SMEX/Kärger VoxelModel in `vlab::compartment` and compare!
    let r_ie = (1.0 - f_in) / t_ex_exact;
    let karger_model = VoxelModel {
        name: "mc_karger_check".into(),
        m0: 1.0,
        water: vec![
            WaterPool {
                name: "intra".into(),
                fraction: f_in,
                t1: 100.0,
                t2: 100.0,
                t2star: 100.0,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(d_intra * 1e9),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
            WaterPool {
                name: "extra".into(),
                fraction: 1.0 - f_in,
                t1: 100.0,
                t2: 100.0,
                t2star: 100.0,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(d_extra * 1e9),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
        ],
        bound: vec![],
        water_exchange: vec![WaterExchange { from: 0, to: 1, rate: r_ie }],
        bound_exchange: vec![],
    };
    let gap = big_delta - delta;
    let seq = Builder::new()
        .pulse(90.0, 0.0, RfUse::Excitation)
        .grad_const(delta, [0.0, 0.0, g_z])
        .wait(gap / 2.0)
        .pulse(180.0, PI / 2.0, RfUse::Refocusing)
        .wait(gap / 2.0)
        .grad_const(delta, [0.0, 0.0, g_z])
        .read()
        .finish();
    let comp_out = vlab::compartment::simulate(
        &seq,
        &karger_model,
        &CSettings { cycles: Some(1), ..CSettings::default() },
    )
    .expect("compartment SMEX");
    let comp_mag = comp_out.total[0].0.hypot(comp_out.total[0].1);
    assert!(
        (mc_ex.magnitude - comp_mag).abs() < 0.025,
        "3D permeable MC ({:.4}) vs vlab compartment SMEX ({:.4})",
        mc_ex.magnitude,
        comp_mag
    );

    // 3. X-nucleus (Na23) free-diffusion scaling: b scales by (gamma_Na23 / gamma_H1)^2
    let free = Substrate::Free { diffusivity_m2_s: 2.0e-9 };
    let h1_res = mc_simulate(
        &free,
        &pgse,
        McSettings { walkers: 4_000, dt_s: 50e-6, seed: 903, ..McSettings::default() },
    )
    .unwrap();
    let na_res = mc_simulate(
        &free,
        &pgse,
        McSettings {
            walkers: 4_000,
            dt_s: 50e-6,
            seed: 903,
            nucleus: Nucleus::Na23,
            ..McSettings::default()
        },
    )
    .unwrap();
    let ratio = Nucleus::Na23.relative_to_h1().unwrap();
    assert!((na_res.b_s_m2 - h1_res.b_s_m2 * ratio * ratio).abs() < 1e-6 * h1_res.b_s_m2);
    let want_na = (-na_res.b_s_m2 * 2.0e-9).exp();
    assert!((na_res.magnitude - want_na).abs() < 0.02);

    // 4. Adversarial guards
    assert!(
        mc_simulate(
            &closed_sph,
            &zero_40ms,
            McSettings { surface_mt_rate_m_s: -1.0, ..McSettings::default() }
        )
        .is_err()
    );
    assert!(
        mc_simulate(
            &closed_sph,
            &zero_40ms,
            McSettings { mt_saturation: 1.5, ..McSettings::default() }
        )
        .is_err()
    );
}

#[test]
fn mesh_myelin_dipole_matches_wharton_bowtell_hollow_cylinder() {
    use vlab::microstructure::{
        GradientSchedule, McSettings, SpawnRegion, Substrate, sample_field_hz,
        simulate as mc_simulate,
    };
    // Triangulate a long hollow cylinder (R = 2.0 um, thin myelin wall h = 0.05 um, axis along z,
    // B0 along x so theta = 90 deg) and verify that `TriangleMesh` 3D myelin dipole summation
    // reproduces exact Wharton & Bowtell (2012) Table 1 shifts both INSIDE (center and near wall)
    // and OUTSIDE for both isotropic (`chi_i`) and radial-anisotropic (`chi_a`) susceptibility!
    let r = 2.0e-6;
    let h = 0.05e-6;
    let l_half = 80.0e-6;
    let n_phi = 64usize;
    let n_z = 240usize;
    let mut verts = Vec::with_capacity((n_z + 1) * n_phi);
    for iz in 0..=n_z {
        let z = -l_half + (2.0 * l_half) * (iz as f64 / n_z as f64);
        for ip in 0..n_phi {
            let phi = 2.0 * PI * (ip as f64 / n_phi as f64);
            verts.push([r * phi.cos(), r * phi.sin(), z]);
        }
    }
    let mut tris = Vec::with_capacity(2 * n_z * n_phi);
    for iz in 0..n_z {
        for ip in 0..n_phi {
            let ip1 = (ip + 1) % n_phi;
            let a = iz * n_phi + ip;
            let b = iz * n_phi + ip1;
            let c = (iz + 1) * n_phi + ip;
            let d = (iz + 1) * n_phi + ip1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let mesh = Substrate::TriangleMesh {
        vertices: verts,
        triangles: tris,
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: Some([[-0.8e-6, -0.8e-6, -2.0e-6], [0.8e-6, 0.8e-6, 2.0e-6]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    let field_t = 7.0;
    let f0_ppm = GAMMA_HZ_PER_T * field_t * 1e-6;
    let r_in = r - 0.5 * h;
    let r_out = r + 0.5 * h;
    let probes = [[0.0, 0.0, 0.0], [1.85e-6, 0.0, 0.0], [5.0e-6, 0.0, 0.0], [0.0, 5.0e-6, 0.0]];

    for &(chi_i, chi_a) in &[(-0.1, 0.0), (0.0, -0.1), (-0.1, -0.1)] {
        let set = McSettings {
            field_t,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: chi_i,
            myelin_chi_aniso_ppm: chi_a,
            mesh_myelin_thickness_m: Some(h),
            ..McSettings::default()
        };
        let got = sample_field_hz(&mesh, &set, &probes).unwrap();
        let wb_in = f0_ppm * 0.75 * chi_a * (r_out / r_in).ln();
        let wb_out_x = f0_ppm * (0.5 * chi_i + 0.125 * chi_a) * (r_out * r_out - r_in * r_in)
            / (5.0e-6_f64.powi(2));
        let wb_out_y = -wb_out_x;
        assert!(
            (got[0].0 - wb_in).abs() < 0.03 * wb_in.abs().max(0.05),
            "inside center (chi_i={chi_i}, chi_a={chi_a}): got={:.5} Hz vs WB={wb_in:.5} Hz",
            got[0].0
        );
        assert!(
            (got[1].0 - wb_in).abs() < 0.03 * wb_in.abs().max(0.05),
            "inside near-wall (chi_i={chi_i}, chi_a={chi_a}): got={:.5} Hz vs WB={wb_in:.5} Hz",
            got[1].0
        );
        assert!(
            (got[2].0 - wb_out_x).abs() < 0.03 * wb_out_x.abs().max(0.02),
            "outside x (chi_i={chi_i}, chi_a={chi_a}): got={:.5} Hz vs WB={wb_out_x:.5} Hz",
            got[2].0
        );
        assert!(
            (got[3].0 - wb_out_y).abs() < 0.03 * wb_out_y.abs().max(0.02),
            "outside y (chi_i={chi_i}, chi_a={chi_a}): got={:.5} Hz vs WB={wb_out_y:.5} Hz",
            got[3].0
        );
    }

    // Adversarial guard: negative myelin thickness must be rejected cleanly.
    let bad = McSettings {
        myelin_chi_iso_ppm: -0.1,
        mesh_myelin_thickness_m: Some(-1e-8),
        ..McSettings::default()
    };
    assert!(sample_field_hz(&mesh, &bad, &probes).is_err());

    // End-to-end 3D random-walk GRE inside the 30,720-triangle hollow cylinder mesh (accelerated by
    // the Barnes-Hut multipole BVH): verify interior mean frequency shift matches Wharton-Bowtell!
    let zero_10ms = GradientSchedule::Waveform { dt_s: 100e-6, g_t_m: vec![[0.0; 3]; 100] };
    let mesh_walk = mc_simulate(
        &mesh,
        &zero_10ms,
        McSettings {
            walkers: 200,
            dt_s: 100e-6,
            seed: 911,
            field_t,
            b0_dir: [1.0, 0.0, 0.0],
            myelin_chi_iso_ppm: -0.1,
            myelin_chi_aniso_ppm: -0.1,
            mesh_myelin_thickness_m: Some(h),
            ..McSettings::default()
        },
    )
    .unwrap();
    let wb_in_both = f0_ppm * 0.75 * (-0.1) * (r_out / r_in).ln();
    let got_f = mesh_walk.compartments.unwrap().intra.unwrap().mean_freq_hz;
    assert!(
        (got_f - wb_in_both).abs() < 0.08 * wb_in_both.abs(),
        "3D mesh random-walk mean freq {got_f:.4} Hz vs Wharton-Bowtell {wb_in_both:.4} Hz"
    );
}

#[test]
fn bloch_mc_sequence_myelin_gre_se_and_bssfp_asymmetry() {
    use vlab::microstructure::{CylinderSpec, McSettings, Substrate, simulate_sequence};

    // Periodic packing of myelinated axons (g-ratio = 0.7, r_in = 1.4 um, r_out = 2.0 um).
    let axons = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2.5e-6, 2.5e-6], radius_m: 1.4e-6, outer_radius_m: 2.0e-6 },
            CylinderSpec { center: [7.5e-6, 7.5e-6], radius_m: 1.4e-6, outer_radius_m: 2.0e-6 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: Some(1.5e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([10.0e-6, 10.0e-6]),
    };

    // 1. Multi-echo GRE (90-deg excitation, 2 readouts at TE = 10 ms and 25 ms) vs Spin Echo
    //    (90-deg, 12.5 ms, 180-deg, 12.5 ms, readout at TE = 25 ms).
    let mut gre = Builder::new().finish();
    gre.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(100e-6, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    gre.adc.push(Adc { samples: 1, dwell: 50e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    gre.blocks = vec![
        Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 9.9e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 50e-6, rf: None, gradients: [None; 3], adc: Some(0) },
        Block { duration: 14.95e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 50e-6, rf: None, gradients: [None; 3], adc: Some(0) },
    ];

    let mut se = Builder::new().finish();
    se.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(100e-6, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    // 180-deg refocusing pulse along +y (phase pi/2)
    let rf180_x = block(100e-6, 180.0);
    let rf180_y = vlab::pulse::Rf {
        dt: rf180_x.dt,
        b1: rf180_x.b1.into_iter().map(|(x, y)| (-y, x)).collect(),
    };
    se.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: rf180_y,
        center: None,
        freq: 0.0,
        use_: RfUse::Refocusing,
    });
    se.adc.push(Adc { samples: 1, dwell: 50e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    se.blocks = vec![
        Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 12.4e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 100e-6, rf: Some(1), gradients: [None; 3], adc: None },
        Block { duration: 12.4e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 50e-6, rf: None, gradients: [None; 3], adc: Some(0) },
    ];

    let base_set = McSettings {
        walkers: 2_000,
        dt_s: 50e-6,
        seed: 77,
        field_t: 7.0,
        b0_dir: [1.0, 0.0, 0.0], // perpendicular to axons
        t1_intra_s: Some(1.3),
        t1_myelin_s: Some(0.5),
        t1_extra_s: Some(1.3),
        t2_intra_s: Some(0.060),
        t2_myelin_s: Some(0.012),
        t2_extra_s: Some(0.060),
        myelin_chi_iso_ppm: -0.1,
        myelin_chi_aniso_ppm: -0.1,
        myelin_shift_ppm: 0.02,
        myelin_water_density: 0.5,
        ..McSettings::default()
    };
    let gre_perp = simulate_sequence(&axons, &gre, base_set.clone(), 1, 0.0, 1.0).unwrap();
    let mut par_set = base_set.clone();
    par_set.b0_dir = [0.0, 0.0, 1.0]; // parallel to axons
    let gre_par = simulate_sequence(&axons, &gre, par_set, 1, 0.0, 1.0).unwrap();
    let se_perp = simulate_sequence(&axons, &se, base_set.clone(), 1, 0.0, 1.0).unwrap();

    // Orientation dependence: perpendicular myelin dipoles cause much faster GRE decay at TE=25ms
    // than parallel axons, while Spin Echo refocuses the static dipole dephasing!
    assert_eq!(gre_perp.readouts.len(), 2);
    assert!(
        gre_perp.readouts[1].magnitude < gre_par.readouts[1].magnitude - 0.03,
        "perpendicular myelin GRE should decay faster than parallel: perp={:.4}, par={:.4}",
        gre_perp.readouts[1].magnitude,
        gre_par.readouts[1].magnitude
    );
    assert!(
        se_perp.readouts[0].magnitude > gre_perp.readouts[1].magnitude + 0.03,
        "spin echo must refocus myelin dipole dephasing: se={:.4}, gre={:.4}",
        se_perp.readouts[0].magnitude,
        gre_perp.readouts[1].magnitude
    );

    // 2. Phase-cycled bSSFP (TR = 5 ms, alpha = 25 deg, 12 phase steps, 60 cycles):
    //    myelin susceptibility produces a clear profile asymmetry |psi| > 2 deg,
    //    whereas zero susceptibility produces a symmetric profile |psi| < 1 deg!
    let tr = 5.0e-3;
    let mut bssfp = Builder::new().finish();
    bssfp.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(100e-6, 25.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    bssfp.adc.push(Adc { samples: 1, dwell: 50e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    bssfp.blocks = vec![
        Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 2.4e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 50e-6, rf: None, gradients: [None; 3], adc: Some(0) },
        Block { duration: 2.45e-3, rf: None, gradients: [None; 3], adc: None },
    ];
    let dense_axons = Substrate::Cylinders {
        cylinders: vec![
            CylinderSpec { center: [2.0e-6, 2.0e-6], radius_m: 1.2e-6, outer_radius_m: 1.9e-6 },
            CylinderSpec { center: [6.0e-6, 6.0e-6], radius_m: 1.2e-6, outer_radius_m: 1.9e-6 },
        ],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1.5e-9,
        extra_diffusivity_m2_s: Some(1.5e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([8.0e-6, 8.0e-6]),
    };
    let n_pc = 12usize;
    let measure_psi_deg = |set: &McSettings| -> f64 {
        let mut prof = Vec::with_capacity(n_pc);
        for k in 0..n_pc {
            let b0 = (k as f64) / (n_pc as f64 * tr);
            let res = simulate_sequence(&dense_axons, &bssfp, set.clone(), 60, b0, 1.0).unwrap();
            let [re, im] = res.readouts[0].signal;
            // Undo TE = TR/2 off-resonance phase advance `pi * k / n_pc`
            let ang = -PI * (k as f64) / (n_pc as f64);
            let (s, c) = ang.sin_cos();
            prof.push((re * c - im * s, re * s + im * c));
        }
        let dft = |m: isize| -> (f64, f64) {
            let mut sr = 0.0;
            let mut si = 0.0;
            for (k, &(pr, pi)) in prof.iter().enumerate() {
                let a = -2.0 * PI * (m as f64) * (k as f64) / (n_pc as f64);
                let (s, c) = a.sin_cos();
                sr += pr * c - pi * s;
                si += pr * s + pi * c;
            }
            (sr / n_pc as f64, si / n_pc as f64)
        };
        let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let cdiv = |a: (f64, f64), b: (f64, f64)| {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        };
        let c0 = dft(0);
        let c1 = dft(1);
        let cm1 = dft(-1);
        let ratio = cdiv(cmul(c1, cm1), cmul(c0, c0));
        let raw = ratio.1.atan2(ratio.0);
        let wrapped = (raw + PI / 2.0).rem_euclid(PI) - PI / 2.0;
        wrapped.to_degrees().abs()
    };
    let mut bssfp_myelin = base_set.clone();
    bssfp_myelin.walkers = 1_000;
    bssfp_myelin.dt_s = 100e-6;
    bssfp_myelin.myelin_chi_iso_ppm = -0.12;
    bssfp_myelin.myelin_chi_aniso_ppm = -0.12;
    bssfp_myelin.myelin_shift_ppm = 0.04;
    let psi_myelin = measure_psi_deg(&bssfp_myelin);

    let mut bssfp_plain = bssfp_myelin.clone();
    bssfp_plain.myelin_chi_iso_ppm = 0.0;
    bssfp_plain.myelin_chi_aniso_ppm = 0.0;
    bssfp_plain.myelin_shift_ppm = 0.0;
    let psi_plain = measure_psi_deg(&bssfp_plain);

    assert!(
        psi_myelin > 2.0 && psi_plain < 1.0,
        "myelin fields must produce bSSFP profile asymmetry: myelin={psi_myelin:.2} deg, plain={psi_plain:.2} deg"
    );

    // Adversarial guards:
    // 1. cycles = 0, excessive cycles * steps, and NaN b0 rejected cleanly.
    assert!(simulate_sequence(&axons, &gre, base_set.clone(), 0, 0.0, 1.0).is_err());
    assert!(simulate_sequence(&axons, &gre, base_set.clone(), 1_000_000, 0.0, 1.0).is_err());
    assert!(simulate_sequence(&axons, &gre, base_set.clone(), 1, f64::NAN, 1.0).is_err());

    // 2. Degenerate 100%-myelin box with `myelin_density == 0` must fail cleanly (not silently spawn at 0).
    let all_myelin = Substrate::Cylinders {
        cylinders: vec![CylinderSpec {
            center: [1e-6, 1e-6],
            radius_m: 1e-9,
            outer_radius_m: 5e-6,
        }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: Some(1e-9),
        permeability_m_s: 0.0,
        box_size_m: Some([2e-6, 2e-6]),
    };
    let mut zero_my_set = base_set.clone();
    zero_my_set.myelin_water_density = 0.0;
    zero_my_set.walkers = 16;
    assert!(simulate_sequence(&all_myelin, &gre, zero_my_set, 1, 0.0, 1.0).is_err());

    // 3. Two ADC readouts falling within the same dt_s step must BOTH be recorded (no overwrite),
    //    and a short 20 us 90-deg RF pulse on dt_s = 100 us preserves exact flip via Strang splitting!
    let mut dual_adc = Builder::new().finish();
    dual_adc.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(20e-6, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    dual_adc.adc.push(Adc { samples: 1, dwell: 10e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
    dual_adc.blocks = vec![
        Block { duration: 20e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 500e-6, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) },
        Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) },
    ];
    let free_sub = Substrate::Free { diffusivity_m2_s: 1e-9 };
    let dual_res = simulate_sequence(
        &free_sub,
        &dual_adc,
        McSettings { walkers: 32, dt_s: 100e-6, seed: 5, ..McSettings::default() },
        1,
        200.0,
        1.0,
    )
    .unwrap();
    assert_eq!(dual_res.readouts.len(), 2, "both closely spaced ADCs must be preserved");
    assert!(
        (dual_res.readouts[0].magnitude - 1.0).abs() < 1e-3,
        "Strang splitting must keep short 90-deg pulse exact: |S|={:.5}",
        dual_res.readouts[0].magnitude
    );
}

#[test]
fn microstructure_ogse_zero_moment_mesh_bounds_and_autodiff_dt_vjp() {
    use vlab::{
        autodiff::bloch::{Lineshape, PulseVjpConfig, REST6, pulse_forward, pulse_vjp},
        microstructure::{
            GradientSchedule, McSettings, SpawnRegion, Substrate, sample_field_hz,
            simulate as mc_simulate, simulate_sequence,
        },
        mt::TwoPool,
        pulse::{Rf, block},
        seq::{Adc, Block, RfEvent, RfUse, Sequence},
    };

    // 1. OGSE discrete waveform has exact zero net gradient area (q(T) = 0) even at coarse dt.
    let ogse = GradientSchedule::Ogse {
        g_t_m: [0.04, 0.0, 0.0],
        delta_s: 20e-3,
        big_delta_s: 25e-3,
        frequency_hz: 150.0,
        cosine: true,
    };
    let res = mc_simulate(
        &Substrate::Free { diffusivity_m2_s: 0.0 },
        &ogse,
        McSettings { walkers: 100, dt_s: 1e-3, seed: 7, ..Default::default() },
    )
    .unwrap();
    assert!(
        (res.magnitude - 1.0).abs() < 1e-10,
        "OGSE with D=0 must refocus completely (q(T)=0), got |S|={:.12}",
        res.magnitude
    );

    // 2. MeshDipoleField (via sample_field_hz) rejects out-of-bounds triangle vertex indices cleanly.
    let bad_mesh = Substrate::TriangleMesh {
        vertices: vec![[0.0; 3], [1e-6, 0.0, 0.0]],
        triangles: vec![[0, 1, 99]],
        diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: None,
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    assert!(
        sample_field_hz(
            &bad_mesh,
            &McSettings {
                myelin_chi_iso_ppm: -0.1,
                mesh_myelin_thickness_m: Some(1e-7),
                ..Default::default()
            },
            &[[0.0; 3]],
        )
        .is_err()
    );

    // 3. Bloch-MC guards RF carrier aliasing and preserves equilibrium Mz under pure surface_relaxivity.
    let mut alias_seq = Sequence {
        version: (1, 5, 0),
        definitions: std::collections::BTreeMap::new(),
        blocks: vec![
            Block { duration: 1e-3, rf: Some(0), gradients: [None; 3], adc: None },
            Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) },
        ],
        rf: vec![RfEvent {
            delay: 0.0,
            rf: block(1e-3, 90.0),
            center: Some(500e-6),
            freq: 5000.0, // 5000 Hz * 100 us = 0.5 cycles/step > 0.05 guard!
            use_: RfUse::Excitation,
        }],
        rf_numbers: vec![1],
        gradients: Vec::new(),
        adc: vec![Adc { samples: 1, dwell: 10e-6, delay: 0.0, freq: 0.0, phase: 0.0 }],
        ..Sequence::default()
    };
    let sph = Substrate::Sphere {
        radius_m: 3e-6,
        intra_diffusivity_m2_s: 2e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spacing_m: None,
    };
    assert!(
        simulate_sequence(
            &sph,
            &alias_seq,
            McSettings { walkers: 64, dt_s: 100e-6, seed: 1, ..Default::default() },
            1,
            0.0,
            1.0,
        )
        .is_err()
    );
    // Zero-RF wait followed by 90° excitation with pure surface_relaxivity: Mz must stay 1.0 during wait!
    alias_seq.rf = vec![RfEvent {
        delay: 0.0,
        rf: block(100e-6, 90.0),
        center: Some(50e-6),
        freq: 0.0,
        use_: RfUse::Excitation,
    }];
    alias_seq.blocks = vec![
        Block { duration: 10e-3, rf: None, gradients: [None; 3], adc: None },
        Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None },
        Block { duration: 10e-6, rf: None, gradients: [None; 3], adc: Some(0) },
    ];
    let wait_res = simulate_sequence(
        &sph,
        &alias_seq,
        McSettings {
            walkers: 500,
            dt_s: 100e-6,
            seed: 42,
            surface_relaxivity_m_s: 1e-4,
            surface_mt_rate_m_s: 0.0,
            ..Default::default()
        },
        1,
        0.0,
        1.0,
    )
    .unwrap();
    assert!(
        wait_res.readouts[0].magnitude > 0.98,
        "pure surface_relaxivity should not drain equilibrium Mz before excitation: got {:.4}",
        wait_res.readouts[0].magnitude
    );

    // 4. Super-Lorentzian pulse_vjp adj_dt matches finite differences even when
    //    want_b1 = false && want_offset_vec = false!
    let pools = TwoPool {
        bound_fraction: 0.15,
        k_bound_to_water: 25.0,
        r1_water: 1.0,
        t2_water: 0.05,
        r1_bound: 1.0,
        t2_bound: 12e-6,
        bound_freq_offset_hz: 0.0,
    };
    let rf = Rf { dt: 205e-6, b1: vec![(4e-6, 1e-6), (7e-6, -2e-6), (5e-6, 3e-6), (3e-6, -1e-6)] };
    let off = [250.0, 600.0, -150.0, 400.0];
    let bar = [0.3, -0.4, 0.7, 0.0, 0.0, 0.25];
    let (_, grad) = pulse_vjp(
        &pools,
        REST6,
        &rf,
        PulseVjpConfig {
            lineshape: Lineshape::SuperLorentz,
            scale: 1.0,
            absorbed: None,
            want_b1: false,
            want_offset_vec: false,
            want_r1_r2: false,
        },
        |i| off[i],
        bar,
    );
    let eps = 1e-8;
    let eval_dt = |dt: f64| {
        let rf_p = Rf { dt, b1: rf.b1.clone() };
        let s = pulse_forward(&pools, Lineshape::SuperLorentz, REST6, &rf_p, 1.0, |i| off[i], None);
        s.iter().zip(&bar).map(|(a, b)| a * b).sum::<f64>()
    };
    let fd_dt = (eval_dt(rf.dt + eps) - eval_dt(rf.dt - eps)) / (2.0 * eps);
    assert!(
        (grad.adj_dt - fd_dt).abs() / fd_dt.abs().max(1.0) < 1e-6,
        "SuperLorentz PulseGrad adj_dt (want_b1=false, want_offset=false) = {:.8e} vs FD {:.8e}",
        grad.adj_dt,
        fd_dt
    );
}

#[test]
fn periodic_undulating_branching_mesh_flow_gen_bloch_ihmt_ulf_and_4d_fmri() {
    use vlab::{
        GAMMA, GAMMA_HZ_PER_T,
        bloch::{EQUILIBRIUM, simulate_lab_frame},
        compartment::ihmt::Model as IhmtModel,
        image::{
            BalloonWindkesselParams, FmriSpec, ImagePhantom, ImageSettings, PhysioNoise,
            simulate_4d_fmri,
        },
        microstructure::{
            GradientSchedule, McSettings, branching_axon_mesh, simulate as mc_simulate,
            undulating_axon_mesh,
        },
        mt::{
            TwoPool,
            gen_bloch::{effective_rate_rect, graham_super_lorentz_rate, pulse_generalized_bloch},
        },
        pulse::{Rf, block},
        tissue::Tissue,
    };

    // --- 1. Periodic undulating & branching 3D axon meshes + mesh step-size warning ---
    let undul_periodic =
        undulating_axon_mesh(1.5e-6, 0.8e-6, 12e-6, 12e-6, 12, 12, 2.0e-9, 0.0, Some([8e-6, 8e-6]))
            .unwrap();
    let pgse_x =
        GradientSchedule::Pgse { g_t_m: [0.08, 0.0, 0.0], delta_s: 3e-3, big_delta_s: 10e-3 };
    let r_undul = mc_simulate(
        &undul_periodic,
        &pgse_x,
        McSettings { walkers: 500, dt_s: 50e-6, seed: 11, ..Default::default() },
    )
    .unwrap();
    assert!(r_undul.magnitude > 0.0 && r_undul.magnitude < 1.0);
    assert!(r_undul.membrane_reflections > 0);
    // Coarse dt relative to mesh edge triggers the automatic narrow-passage / triangle-proximity warning:
    let r_coarse = mc_simulate(
        &undul_periodic,
        &pgse_x,
        McSettings { walkers: 100, dt_s: 200e-6, seed: 11, ..Default::default() },
    )
    .unwrap();
    assert!(
        r_coarse.warnings.iter().any(|w| w.contains("triangle-mesh feature size")),
        "expected mesh proximity warning, got {:?}",
        r_coarse.warnings
    );

    let branch = branching_axon_mesh(1.5e-6, 6e-6, 6e-6, 30.0, 10, 4, 2.0e-9, 0.0).unwrap();
    let r_br = mc_simulate(
        &branch,
        &pgse_x,
        McSettings { walkers: 400, dt_s: 50e-6, seed: 12, ..Default::default() },
    )
    .unwrap();
    assert!(r_br.magnitude > 0.0 && r_br.magnitude < 1.0);

    // --- 2. Bulk tissue flow / velocity drift in MC: exact phase-contrast phi = gamma * G * v * delta * Delta ---
    let v_x = 0.005; // 5 mm/s
    let g_flow = 0.015; // 15 mT/m
    let delta = 2e-3;
    let big_delta = 5e-3;
    let pgse_flow = GradientSchedule::Pgse {
        g_t_m: [g_flow, 0.0, 0.0],
        delta_s: delta,
        big_delta_s: big_delta,
    };
    let r_flow = mc_simulate(
        &vlab::microstructure::Substrate::Free { diffusivity_m2_s: 0.0 },
        &pgse_flow,
        McSettings {
            walkers: 64,
            dt_s: 50e-6,
            seed: 9,
            velocity_m_s: [v_x, 0.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    // PGSE effective gradient is +G on [0, delta] and -G on [Delta, Delta + delta],
    // so int g_eff(t) * (v t) dt = -G * v * delta * Delta.
    let expected_phi = -GAMMA * g_flow * v_x * delta * big_delta;
    let got_phi = r_flow.signal[1].atan2(r_flow.signal[0]);
    let mut err_phi = (got_phi - expected_phi).rem_euclid(2.0 * PI);
    if err_phi > PI {
        err_phi -= 2.0 * PI;
    }
    assert!(
        err_phi.abs() < 1e-3,
        "MC bulk flow phase mismatch: got={got_phi:.5}, expected={expected_phi:.5}"
    );

    // --- 3. Generalized Bloch MT (Assländer 2022): converges to Graham for long pulses,
    //        predicts LESS saturation than Graham for ultra-short pulses (T_RF ~ 20 us)! ---
    let t2b = 12e-6;
    let w1 = 2.0 * PI * 1000.0; // 1 kHz nutation
    let off = 2000.0; // 2 kHz off-resonance
    let r_graham = graham_super_lorentz_rate(w1, off, t2b);
    let r_long = effective_rate_rect(w1, 10e-3, off, t2b);
    let r_short = effective_rate_rect(w1, 20e-6, off, t2b);
    assert!(
        (r_long - r_graham).abs() / r_graham < 0.05,
        "long-pulse Generalized Bloch ({r_long:.3}) should match Graham ({r_graham:.3})"
    );
    assert!(
        r_short < r_graham * 0.7,
        "short-pulse (20 us) Generalized Bloch ({r_short:.3}) must saturate less than Graham ({r_graham:.3})"
    );
    let pools = TwoPool {
        bound_fraction: 0.15,
        k_bound_to_water: 25.0,
        r1_water: 1.0,
        r1_bound: 1.0,
        t2_water: 0.05,
        t2_bound: t2b,
        bound_freq_offset_hz: 0.0,
    };
    let rf_short = block(40e-6, 90.0);
    let (w_gb, zb_gb) = pulse_generalized_bloch(&pools, EQUILIBRIUM, 1.0, &rf_short, 0.0);
    assert!(w_gb[1].abs() > 0.99 && zb_gb > 0.0 && zb_gb < 1.0);

    // --- 4. Upgraded ihMT (Malik 2020 realistic physical presets yield ~10-15% ihMTR!) ---
    let hc = IhmtModel::hair_conditioner_malik_2020();
    let (ihmtr_hc, s_pos, s_neg, s_dual) =
        hc.pulsed_ihmtr(0.06, 12e-6, 7000.0, 250.0, 1e-3, 2e-3, 200, false).unwrap();
    assert!((s_pos - s_neg).abs() < 1e-12);
    assert!(s_pos > s_dual);
    assert!(
        ihmtr_hc > 0.07 && ihmtr_hc < 0.20,
        "Malik 2020 hair-conditioner ihMTR should be ~10-15%, got {:.4}",
        ihmtr_hc
    );
    let wm = IhmtModel::white_matter_malik_2020();
    let (ihmtr_wm, _, _, _) =
        wm.pulsed_ihmtr(0.05, 12e-6, 7000.0, 400.0, 2e-3, 1e-3, 200, false).unwrap();
    assert!(ihmtr_wm > 0.05, "WM Malik 2020 ihMTR too small: {ihmtr_wm:.4}");

    // --- 5. Ultra-Low-Field Lab-Frame Bloch solver: exact non-RWA Bloch-Siegert shift! ---
    // Apply an off-resonance linearly polarized Hann pulse (f0 = 5 kHz, f_rf = 7 kHz, f1_peak = 400 Hz)
    // to a transverse spin M = [1, 0, 0]. Compare exact lab-frame phase against rotating-wave
    // approximation (RWA): the counter-rotating field at -(f0 + f_rf) = -12 kHz adds the exact
    // non-RWA Bloch-Siegert phase shift:
    //   delta_phi_BS = -2*pi * int f1(t)^2 dt / (2 * (f0 + f_rf))!
    let f0_ulf = 5_000.0;
    let b0_ulf = f0_ulf / GAMMA_HZ_PER_T;
    let f_rf_ulf = 7_000.0; // +2 kHz off-resonance
    let n_rf = 200usize;
    let dur_ulf = 10.0e-3; // 10 ms = 50 Larmor cycles
    let dt_ulf = dur_ulf / n_rf as f64;
    let f1_peak = 400.0; // Hz
    let b1_hann: Vec<(f64, f64)> = (0..n_rf)
        .map(|i| {
            let s = (i as f64 + 0.5) / n_rf as f64;
            let w = 0.5 * (1.0 - (2.0 * PI * s).cos());
            (w * f1_peak / GAMMA_HZ_PER_T, 0.0)
        })
        .collect();
    let int_f1_sq: f64 = b1_hann.iter().map(|&(b, _)| (b * GAMMA_HZ_PER_T).powi(2) * dt_ulf).sum();
    let rf_ulf = Rf { dt: dt_ulf, b1: b1_hann };
    let m_lab = simulate_lab_frame(
        [1.0, 0.0, 0.0],
        b0_ulf,
        f_rf_ulf,
        &rf_ulf,
        f64::INFINITY,
        f64::INFINITY,
        64,
    );
    let m_rwa = vlab::bloch::pulse(
        [1.0, 0.0, 0.0],
        &rf_ulf,
        f64::INFINITY,
        f64::INFINITY,
        f0_ulf - f_rf_ulf,
    );
    let mut dphi_non_rwa = m_lab[1].atan2(m_lab[0]) - m_rwa[1].atan2(m_rwa[0]);
    while dphi_non_rwa > PI {
        dphi_non_rwa -= 2.0 * PI;
    }
    while dphi_non_rwa < -PI {
        dphi_non_rwa += 2.0 * PI;
    }
    // Exact analytical counter-rotating Bloch-Siegert phase shift (rad):
    let expected_bs_phi = -2.0 * PI * int_f1_sq / (2.0 * (f0_ulf + f_rf_ulf));
    assert!(
        (dphi_non_rwa - expected_bs_phi).abs() < 0.03 * expected_bs_phi.abs(),
        "ULF non-RWA Bloch-Siegert phase: got={dphi_non_rwa:.5} rad, expected={expected_bs_phi:.5} rad"
    );

    // --- 6. Full 4D-fMRI Simulator (Balloon-Windkessel + physio noise + rigid motion + GLM) ---
    let nx = 8usize;
    let ny = 8usize;
    let fov = 0.16;
    let tissue = Tissue::water(1.0, 1.0, 0.06, 0.03);
    let mut m0 = vec![0.0; nx * ny];
    let mut act = vec![0.0; nx * ny];
    for iy in 2..6 {
        for ix in 2..6 {
            m0[iy * nx + ix] = 1.0;
        }
    }
    // Activate a 2x2 patch at (3..5, 3..5)
    for iy in 3..5 {
        for ix in 3..5 {
            act[iy * nx + ix] = 1.0;
        }
    }
    let ph = ImagePhantom {
        dims: [nx, ny, 1],
        fov_m: [fov, fov, 0.01],
        tissues: vec![tissue],
        m0,
        tissue_idx: vec![0; nx * ny],
        ..Default::default()
    };
    // 8x8 2D Cartesian GRE-EPI sequence (single 90° excitation + 8 readout lines -> genuine fMRI EPI!)
    let mut seq = Builder::new().finish();
    seq.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(100e-6, 90.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    let dwell = 20e-6;
    let ro_dur = nx as f64 * dwell;
    let gx_amp = (1.0 / (fov * dwell)) / GAMMA_HZ_PER_T;
    let pre_dur = 1e-3;
    let gx_pre_amp = -0.5 * gx_amp * ro_dur / pre_dur;
    let gy_pre_amp = -((ny / 2) as f64 / fov) / (GAMMA_HZ_PER_T * pre_dur);
    let blip_dur = 100e-6;
    let gy_blip_amp = (1.0 / fov) / (GAMMA_HZ_PER_T * blip_dur);
    let rew_dur = 200e-6;
    let gx_rew_amp = -gx_amp * ro_dur / rew_dur;
    seq.gradients.push(vec![(0.0, gx_pre_amp), (pre_dur, gx_pre_amp)]); // 0: gx pre
    seq.gradients.push(vec![(0.0, gy_pre_amp), (pre_dur, gy_pre_amp)]); // 1: gy pre
    seq.gradients.push(vec![(0.0, gx_amp), (ro_dur, gx_amp)]); // 2: gx ro
    seq.gradients.push(vec![(0.0, gx_rew_amp), (rew_dur, gx_rew_amp)]); // 3: gx rewind
    seq.gradients.push(vec![(0.0, gy_blip_amp), (blip_dur, gy_blip_amp)]); // 4: gy blip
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
        }
    }

    let n_vols = 16usize;
    let stimulus: Vec<f64> =
        (0..n_vols).map(|v| if (4..10).contains(&v) { 1.0 } else { 0.0 }).collect();
    let fmri = simulate_4d_fmri(
        &seq,
        &ph,
        &FmriSpec {
            volume_tr_s: 1.5,
            n_volumes: n_vols,
            te_s: 0.028,
            stimulus,
            activation_map: act,
            balloon: BalloonWindkesselParams { delta_r2star_scale_hz: 35.0, ..Default::default() },
            physio: PhysioNoise {
                cardiac_hz: 1.1,
                cardiac_sig_amp: 0.002,
                resp_hz: 0.25,
                resp_b0_hz: 1.5,
                thermal_noise_std: 0.0,
            },
            head_motion_per_vol: vec![[0.0; 6]; n_vols],
            image_settings: ImageSettings { one_pool: true, ..Default::default() },
        },
    )
    .unwrap();
    assert_eq!(fmri.volumes_mag.len(), n_vols);
    let r_active = fmri.correlation_map[3 * nx + 3];
    let r_control = fmri.correlation_map[2 * nx + 2];
    assert!(
        r_active > 0.90 && r_active > r_control + 0.3,
        "4D-fMRI BOLD correlation: active={r_active:.3}, control={r_control:.3}"
    );
}

/// A closed cube with corners at plus and minus `a`.
fn cube(a: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let verts: Vec<[f64; 3]> =
        (0..8).map(|i| [0, 1, 2].map(|k| if (i >> k) & 1 == 1 { a } else { -a })).collect();
    let tris = CUBE_SIDES.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
    (verts, tris)
}

const CUBE_SIDES: [[usize; 4]; 6] =
    [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];

const SHORT_PGSE: vlab::microstructure::GradientSchedule =
    vlab::microstructure::GradientSchedule::Pgse {
        g_t_m: [0.08, 0.0, 0.0],
        delta_s: 1.0e-3,
        big_delta_s: 4.0e-3,
    };

/// A wall at x = 0.05 L in a periodic box: walkers start between 0.15 L and 0.85 L and take steps
/// that cross x = 0 and x = L, so they must meet the copy of the wall.
#[test]
fn a_periodic_wall_reflects_like_plates_at_its_period() {
    use vlab::microstructure::{
        GradientSchedule, McSettings, SpawnRegion, Substrate, simulate as mc_simulate,
    };

    let l = 6.0e-6;
    let wx = 0.05 * l;
    let wall_verts =
        vec![[wx, -l, -l], [wx, 2.0 * l, -l], [wx, 2.0 * l, 2.0 * l], [wx, -l, 2.0 * l]];
    let wall_tris = vec![[0, 1, 2], [0, 2, 3]];
    let pgse_x =
        GradientSchedule::Pgse { g_t_m: [0.18, 0.0, 0.0], delta_s: 2.0e-3, big_delta_s: 12.0e-3 };
    let periodic_wall = Substrate::TriangleMesh {
        vertices: wall_verts,
        triangles: wall_tris,
        diffusivity_m2_s: 2.0e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: Some([[0.0, 0.0, 0.0], [l, l, l]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: Some([l, l, l]),
    };
    let res_pwall = mc_simulate(
        &periodic_wall,
        &pgse_x,
        McSettings { walkers: 6_000, dt_s: 50e-6, seed: 301, ..Default::default() },
    )
    .unwrap();
    let res_plates = mc_simulate(
        &Substrate::ParallelPlates {
            spacing_m: l,
            normal: [1.0, 0.0, 0.0],
            diffusivity_m2_s: 2.0e-9,
            permeability_m_s: 0.0,
        },
        &pgse_x,
        McSettings { walkers: 6_000, dt_s: 50e-6, seed: 302, ..Default::default() },
    )
    .unwrap();
    assert!(
        (res_pwall.magnitude - res_plates.magnitude).abs() < 0.025,
        "periodic mesh wall must match parallel plates of spacing L: mesh={:.4} vs plates={:.4}",
        res_pwall.magnitude,
        res_plates.magnitude
    );
    assert!(res_pwall.membrane_reflections > 50_000);
}

#[test]
fn a_closed_mesh_keeps_two_diffusivities_apart() {
    use vlab::microstructure::{
        GradientSchedule, McSettings, SpawnRegion, Substrate, simulate as mc_simulate,
    };

    let (cube_v, cube_t) = cube(3.0e-6); // 6 um cube inside 10 um periodic cell
    let cell = 10.0e-6;
    let split_mesh = |region: SpawnRegion, kappa: f64| Substrate::TriangleMesh {
        vertices: cube_v.clone(),
        triangles: cube_t.clone(),
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(3.0e-9),
        permeability_m_s: kappa,
        spawn_bounds_m: Some([[-0.5 * cell; 3], [0.5 * cell; 3]]),
        spawn_region: region,
        periodic_box_m: Some([cell; 3]),
    };
    let r_in = mc_simulate(
        &split_mesh(SpawnRegion::Intra, 0.0),
        &SHORT_PGSE,
        McSettings { walkers: 4_000, dt_s: 25e-6, seed: 303, ..Default::default() },
    )
    .unwrap();
    let r_ex = mc_simulate(
        &split_mesh(SpawnRegion::Extra, 0.0),
        &SHORT_PGSE,
        McSettings { walkers: 4_000, dt_s: 25e-6, seed: 304, ..Default::default() },
    )
    .unwrap();
    assert!(
        r_ex.adc_m2_s > 2.0 * r_in.adc_m2_s && r_ex.adc_m2_s > 1.8e-9,
        "extra mesh ADC ({:.3e}) must reflect D_ex=3e-9 >> intra ADC ({:.3e})",
        r_ex.adc_m2_s,
        r_in.adc_m2_s
    );
    // Detailed balance under permeable exchange preserves equilibrium intra fraction (6/10)^3 = 0.216
    let r_perm = mc_simulate(
        &split_mesh(SpawnRegion::All, 2.5e-4),
        &GradientSchedule::Waveform { dt_s: 50e-6, g_t_m: vec![[0.0; 3]; 120] },
        McSettings { walkers: 6_000, dt_s: 50e-6, seed: 305, ..Default::default() },
    )
    .unwrap();
    let f_in = r_perm.compartments.as_ref().unwrap().intra.as_ref().unwrap().fraction;
    let f_want = (6.0_f64 / 10.0).powi(3);
    assert!(
        r_perm.membrane_crossings > 500 && (f_in - f_want).abs() < 0.025,
        "detailed balance broken: f_in={f_in:.4}, want={f_want:.4}, crossings={}",
        r_perm.membrane_crossings
    );
    // Adversarial: open mesh with separate extra_diffusivity_m2_s must be refused cleanly.
    let open_split = Substrate::TriangleMesh {
        vertices: cube_v.clone(),
        triangles: cube_t[..cube_t.len() - 1].to_vec(),
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: Some(3.0e-9),
        permeability_m_s: 0.0,
        spawn_bounds_m: None,
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    assert!(mc_simulate(&open_split, &SHORT_PGSE, McSettings::default()).is_err());
}

/// ASCII and binary STL and PLY, and OBJ.
#[test]
fn one_cube_reads_the_same_from_every_mesh_format() {
    use vlab::microstructure::{
        McSettings, SpawnRegion, Substrate, load_mesh_file, simulate as mc_simulate,
    };

    let tmp_dir = std::env::temp_dir().join(format!("vlab_mesh_io_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let (cv, ct) = cube(2.0e-6);

    // ASCII STL (stored in um, loaded with scale_m = 1e-6)
    let mut stl_ascii = String::from("solid cube\n");
    for &[a, b, c] in &ct {
        stl_ascii.push_str("  facet normal 0 0 0\n    outer loop\n");
        for idx in [a, b, c] {
            let v = cv[idx];
            stl_ascii.push_str(&format!(
                "      vertex {:.6} {:.6} {:.6}\n",
                v[0] * 1e6,
                v[1] * 1e6,
                v[2] * 1e6
            ));
        }
        stl_ascii.push_str("    endloop\n  endfacet\n");
    }
    stl_ascii.push_str("endsolid cube\n");
    let p_stl_a = tmp_dir.join("cube_ascii.stl");
    std::fs::write(&p_stl_a, stl_ascii).unwrap();

    // Binary STL (in metres)
    let mut stl_bin = vec![0u8; 84 + ct.len() * 50];
    stl_bin[80..84].copy_from_slice(&(ct.len() as u32).to_le_bytes());
    for (ti, &[a, b, c]) in ct.iter().enumerate() {
        let base = 84 + ti * 50;
        for (vi, idx) in [a, b, c].iter().enumerate() {
            for (k, &coord) in cv[*idx].iter().enumerate() {
                let off = base + 12 + vi * 12 + k * 4;
                stl_bin[off..off + 4].copy_from_slice(&(coord as f32).to_le_bytes());
            }
        }
    }
    let p_stl_b = tmp_dir.join("cube_bin.stl");
    std::fs::write(&p_stl_b, stl_bin).unwrap();

    // Wavefront OBJ with quad faces and negative indices
    let mut obj = String::from("# cube\n");
    for v in &cv {
        obj.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
    }
    for (qi, q) in CUBE_SIDES.iter().enumerate() {
        if qi == 0 {
            // Exercise negative OBJ indexing + vertex/tex/norm slashes
            obj.push_str(&format!(
                "f {}/1/1 {}/1/1 {}/1/1 {}/1/1\n",
                q[0] as isize - 8,
                q[1] as isize - 8,
                q[2] as isize - 8,
                q[3] as isize - 8
            ));
        } else {
            obj.push_str(&format!("f {} {} {} {}\n", q[0] + 1, q[1] + 1, q[2] + 1, q[3] + 1));
        }
    }
    let p_obj = tmp_dir.join("cube.obj");
    std::fs::write(&p_obj, obj).unwrap();

    // ASCII PLY
    let mut ply_a = format!(
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        cv.len(),
        ct.len()
    );
    for v in &cv {
        ply_a.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
    }
    for &[a, b, c] in &ct {
        ply_a.push_str(&format!("3 {a} {b} {c}\n"));
    }
    let p_ply_a = tmp_dir.join("cube_ascii.ply");
    std::fs::write(&p_ply_a, ply_a).unwrap();

    // Binary little-endian PLY
    let hdr = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        cv.len(),
        ct.len()
    );
    let mut ply_b = hdr.into_bytes();
    for v in &cv {
        for &c in v {
            ply_b.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &[a, b, c] in &ct {
        ply_b.push(3u8);
        ply_b.extend_from_slice(&(a as i32).to_le_bytes());
        ply_b.extend_from_slice(&(b as i32).to_le_bytes());
        ply_b.extend_from_slice(&(c as i32).to_le_bytes());
    }
    let p_ply_b = tmp_dir.join("cube_bin.ply");
    std::fs::write(&p_ply_b, ply_b).unwrap();

    let mut ref_mag: Option<f64> = None;
    for (path, scale) in
        [(&p_stl_a, 1.0e-6), (&p_stl_b, 1.0), (&p_obj, 1.0), (&p_ply_a, 1.0), (&p_ply_b, 1.0)]
    {
        let (vs, ts) = load_mesh_file(path, scale).unwrap();
        assert_eq!(vs.len(), 8, "vertex deduplication/count failed for {}", path.display());
        assert_eq!(ts.len(), 12, "triangle count failed for {}", path.display());
        let sub = Substrate::TriangleMesh {
            vertices: vs,
            triangles: ts,
            diffusivity_m2_s: 2.0e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            spawn_bounds_m: None,
            spawn_region: SpawnRegion::Intra, // Succeeds only if closed manifold!
            periodic_box_m: None,
        };
        let r = mc_simulate(
            &sub,
            &SHORT_PGSE,
            McSettings { walkers: 1_500, dt_s: 25e-6, seed: 306, ..Default::default() },
        )
        .unwrap();
        if let Some(m0) = ref_mag {
            assert!(
                (r.magnitude - m0).abs() < 5e-3,
                "mesh IO format {} diverged: {:.5} vs {:.5}",
                path.display(),
                r.magnitude,
                m0
            );
        } else {
            ref_mag = Some(r.magnitude);
        }
    }
    // Adversarial: unsupported extension & truncated binary STL
    let p_bad = tmp_dir.join("bad.xyz");
    std::fs::write(&p_bad, "hello").unwrap();
    assert!(load_mesh_file(&p_bad, 1.0).is_err());
    let p_trunc = tmp_dir.join("trunc.stl");
    std::fs::write(&p_trunc, vec![0u8; 84]).unwrap();
    assert!(load_mesh_file(&p_trunc, 1.0).is_err());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn poiseuille_and_pulsatile_flow_have_their_exact_phase() {
    use std::f64::consts::TAU;
    use vlab::microstructure::{
        CylinderSpec, GradientSchedule, McSettings, Substrate, VelocityField,
        simulate as mc_simulate,
    };

    // Exact closed-form Poiseuille flow in ClosedCylinder (D = 0):
    //     S = exp(i * phi_max / 2) * sin(phi_max / 2) / (phi_max / 2)
    let r_tube = 1.0e-3;
    let v_max = 0.04; // 4 cm/s
    let gz = 0.005; // 5 mT/m
    let delta = 2.0e-3;
    let big_delta = 5.0e-3;
    let phi_max = -vlab::GAMMA * gz * delta * big_delta * v_max;
    let half = 0.5 * phi_max;
    let want_re = half.cos() * (half.sin() / half);
    let want_im = half.sin() * (half.sin() / half);
    let cyl_tube = Substrate::Cylinders {
        cylinders: vec![CylinderSpec { center: [0.0, 0.0], radius_m: r_tube, outer_radius_m: 0.0 }],
        axis: [0.0, 0.0, 1.0],
        intra_diffusivity_m2_s: 0.0,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        box_size_m: None,
    };
    let pgse_z =
        GradientSchedule::Pgse { g_t_m: [0.0, 0.0, gz], delta_s: delta, big_delta_s: big_delta };
    let r_pois = mc_simulate(
        &cyl_tube,
        &pgse_z,
        McSettings {
            walkers: 12_000,
            dt_s: 50e-6,
            seed: 307,
            velocity_field: Some(VelocityField::PoiseuilleTube {
                origin_m: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                radius_m: r_tube,
                v_max_m_s: v_max,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (r_pois.signal[0] - want_re).abs() < 0.015 && (r_pois.signal[1] - want_im).abs() < 0.015,
        "Poiseuille exact sinc formula: got [{:.4}, {:.4}], want [{want_re:.4}, {want_im:.4}]",
        r_pois.signal[0],
        r_pois.signal[1]
    );

    // Exact analytical Pulsatile flow in Free (D = 0):
    //     v(t) = v0 + va * sin(w t + p0) => x(t) = v0 t - (va / w) * (cos(w t + p0) - cos(p0))
    let v0 = 0.015;
    let va = 0.010;
    let freq = 25.0; // 25 Hz (clear variation across 7 ms PGSE)
    let p0 = 0.4;
    let w = TAU * freq;
    // Integrate x(t) analytically over [0, delta] (g = +gz) and [big_delta, big_delta + delta] (g = -gz)
    let int_x = |a: f64, b: f64| {
        0.5 * v0 * (b * b - a * a) - (va / (w * w)) * ((w * b + p0).sin() - (w * a + p0).sin())
            + (va / w) * p0.cos() * (b - a)
    };
    let phi_puls_exact =
        vlab::GAMMA * gz * (int_x(0.0, delta) - int_x(big_delta, big_delta + delta));
    let r_puls = mc_simulate(
        &Substrate::Free { diffusivity_m2_s: 0.0 },
        &pgse_z,
        McSettings {
            walkers: 8,
            dt_s: 20e-6,
            seed: 308,
            velocity_field: Some(VelocityField::Pulsatile {
                base_m_s: [0.0, 0.0, v0],
                amp_m_s: [0.0, 0.0, va],
                freq_hz: freq,
                phase_rad: p0,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let phi_puls_got = r_puls.signal[1].atan2(r_puls.signal[0]);
    let dphi = ((phi_puls_got - phi_puls_exact + PI).rem_euclid(TAU) - PI).abs();
    assert!(
        dphi < 2e-3 && (r_puls.magnitude - 1.0).abs() < 1e-12,
        "Pulsatile phase mismatch: got={phi_puls_got:.6}, exact={phi_puls_exact:.6}, diff={dphi:.3e}"
    );
}

#[test]
fn a_velocity_grid_and_shear_carry_the_walkers() {
    use std::f64::consts::TAU;
    use vlab::microstructure::{
        GradientSchedule, McSettings, Substrate, VelocityField, simulate as mc_simulate,
    };

    let gz = 0.005; // 5 mT/m
    let delta = 2.0e-3;
    let big_delta = 5.0e-3;
    let pgse_z =
        GradientSchedule::Pgse { g_t_m: [0.0, 0.0, gz], delta_s: delta, big_delta_s: big_delta };

    // Grid3D trilinear interpolation on Free (exact midpoint interpolation) and PeriodicSpheres
    //     Grid spans [-1 mm, +1 mm]^3 (3x3x3); set v_z(x,y,z) = 0.01 + 10.0 * (x + 1e-3),
    //     so at origin (0, 0, 0) exact trilinear value is 0.02 m/s.
    let v_grid = 0.02;
    let mut vecs = Vec::with_capacity(27);
    for _iz in 0..3 {
        for _iy in 0..3 {
            for ix in 0..3 {
                let x = -1e-3 + ix as f64 * 1e-3;
                vecs.push([0.0, 0.0, 0.01 + 10.0 * (x + 1e-3)]);
            }
        }
    }
    let grid_field = VelocityField::Grid3D {
        origin_m: [-1e-3, -1e-3, -1e-3],
        spacing_m: [1e-3, 1e-3, 1e-3],
        dims: [3, 3, 3],
        vectors_m_s: vecs,
    };
    let r_grid_free = mc_simulate(
        &Substrate::Free { diffusivity_m2_s: 0.0 },
        &pgse_z,
        McSettings {
            walkers: 16,
            dt_s: 50e-6,
            seed: 309,
            velocity_field: Some(grid_field.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let phi_grid_exact = -vlab::GAMMA * gz * delta * big_delta * v_grid;
    let phi_grid_got = r_grid_free.signal[1].atan2(r_grid_free.signal[0]);
    let dphi_g = ((phi_grid_got - phi_grid_exact + PI).rem_euclid(TAU) - PI).abs();
    assert!(
        dphi_g < 2e-3,
        "Grid3D trilinear phase mismatch: got={phi_grid_got:.6}, want={phi_grid_exact:.6}"
    );
    // And on PeriodicSpheres, constant Grid3D must match Uniform identically
    let psph = Substrate::Sphere {
        radius_m: 1.5e-6,
        intra_diffusivity_m2_s: 1e-9,
        extra_diffusivity_m2_s: Some(2e-9),
        permeability_m_s: 0.0,
        spacing_m: Some(5.0e-6),
    };
    let r_psph_grid = mc_simulate(
        &psph,
        &pgse_z,
        McSettings {
            walkers: 500,
            dt_s: 50e-6,
            seed: 309,
            velocity_field: Some(VelocityField::Grid3D {
                origin_m: [-1e-3, -1e-3, -1e-3],
                spacing_m: [1e-3, 1e-3, 1e-3],
                dims: [3, 3, 3],
                vectors_m_s: vec![[0.0, 0.0, v_grid]; 27],
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let r_psph_unif = mc_simulate(
        &psph,
        &pgse_z,
        McSettings {
            walkers: 500,
            dt_s: 50e-6,
            seed: 309,
            velocity_m_s: [0.0, 0.0, v_grid],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (r_psph_grid.signal[0] - r_psph_unif.signal[0]).abs() < 1e-12
            && (r_psph_grid.signal[1] - r_psph_unif.signal[1]).abs() < 1e-12,
        "PeriodicSpheres Grid3D vs Uniform mismatch: {:?} vs {:?}",
        r_psph_grid.signal,
        r_psph_unif.signal
    );

    // Shear in ParallelPlates (z-normal plates, linear shear along x)
    let r_shear = mc_simulate(
        &Substrate::ParallelPlates {
            spacing_m: 4.0e-6,
            normal: [0.0, 0.0, 1.0],
            diffusivity_m2_s: 0.0,
            permeability_m_s: 0.0,
        },
        &GradientSchedule::Pgse { g_t_m: [0.05, 0.0, 0.0], delta_s: delta, big_delta_s: big_delta },
        McSettings {
            walkers: 2_000,
            dt_s: 50e-6,
            seed: 310,
            velocity_field: Some(VelocityField::Shear {
                origin_m: [0.0; 3],
                flow_dir: [1.0, 0.0, 0.0],
                grad_dir: [0.0, 0.0, 1.0],
                shear_rate_s: 5.0e3, // 0..2 cm/s across 4 um gap
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        r_shear.magnitude < 0.99 && r_shear.signal[1].abs() > 0.05,
        "Shear flow in ParallelPlates should induce phase dispersion: S={:?}",
        r_shear.signal
    );
    // Adversarial invalid velocity fields
    assert!(
        mc_simulate(
            &Substrate::Free { diffusivity_m2_s: 1e-9 },
            &pgse_z,
            McSettings {
                velocity_field: Some(VelocityField::PoiseuilleTube {
                    origin_m: [0.0; 3],
                    axis: [0.0, 0.0, 1.0],
                    radius_m: -1.0,
                    v_max_m_s: 0.01,
                }),
                ..Default::default()
            },
        )
        .is_err()
    );
}

#[test]
fn the_field_of_a_periodic_myelin_mesh_repeats() {
    use vlab::microstructure::{McSettings, SpawnRegion, Substrate, sample_field_hz};

    let (cv, ct) = cube(2.0e-6);
    let p_cell = 8.0e-6;
    let mesh_periodic = Substrate::TriangleMesh {
        vertices: cv.clone(),
        triangles: ct.clone(),
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: Some([[-0.5 * p_cell; 3], [0.5 * p_cell; 3]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: Some([p_cell; 3]),
    };
    let mesh_isolated = Substrate::TriangleMesh {
        vertices: cv.clone(),
        triangles: ct.clone(),
        diffusivity_m2_s: 1.0e-9,
        extra_diffusivity_m2_s: None,
        permeability_m_s: 0.0,
        spawn_bounds_m: Some([[-0.5 * p_cell; 3], [0.5 * p_cell; 3]]),
        spawn_region: SpawnRegion::All,
        periodic_box_m: None,
    };
    let dip_set = McSettings {
        field_t: 7.0,
        b0_dir: [1.0, 0.0, 0.0],
        myelin_chi_iso_ppm: -0.1,
        myelin_chi_aniso_ppm: -0.1,
        mesh_myelin_thickness_m: Some(0.3e-6),
        ..Default::default()
    };
    let p0_pt = [3.2e-6, 0.4e-6, -0.5e-6];
    let pts = [
        p0_pt,
        [p0_pt[0] + p_cell, p0_pt[1], p0_pt[2]],
        [p0_pt[0], p0_pt[1] - p_cell, p0_pt[2]],
        [p0_pt[0], p0_pt[1], p0_pt[2] + 2.0 * p_cell],
    ];
    let f_per = sample_field_hz(&mesh_periodic, &dip_set, &pts).unwrap();
    let f_iso = sample_field_hz(&mesh_isolated, &dip_set, &[p0_pt]).unwrap();
    for k in 1..pts.len() {
        assert!(
            (f_per[k].0 - f_per[0].0).abs() < 1e-11,
            "Periodic mesh dipole must be translationally periodic: {} vs {}",
            f_per[k].0,
            f_per[0].0
        );
    }
    assert!(
        (f_per[0].0 - f_iso[0].0).abs() > 0.1,
        "Neighbor periodic images must contribute near box face: periodic={:.3} Hz vs isolated={:.3} Hz",
        f_per[0].0,
        f_iso[0].0
    );
}

#[test]
fn continuous_4d_fmri_intra_volume_motion_and_multislice_spin_history() {
    use vlab::GAMMA_HZ_PER_T;
    use vlab::image::{
        BalloonWindkesselParams, ContinuousFmriSpec, FmriSpec, ImagePhantom, ImageSettings,
        PhysioNoise, SliceOrder, compute_multislice_spin_history, simulate_4d_fmri_continuous,
    };
    use vlab::pulse::block;
    use vlab::seq::{Adc, Block, RfUse};
    use vlab::tissue::Tissue;

    // 1. Multi-slice interleaved spin-history physics:
    //    6 slices of 3 mm thickness (FOV_z = 18 mm), TR = 1.2 s, flip = 80 deg, T1 = 1.4 s.
    let [nx, ny, nz] = [4usize, 4, 6];
    let dz = 0.003;
    let tr = 1.2;
    let flip = 80.0_f64;
    let t1 = 1.4;
    let tissue = Tissue::water(1.0, t1, 0.05, 0.03);
    let ph3 = ImagePhantom {
        dims: [nx, ny, nz],
        fov_m: [0.08, 0.08, nz as f64 * dz],
        tissues: vec![tissue],
        m0: vec![1.0; nx * ny * nz],
        tissue_idx: vec![0; nx * ny * nz],
        ..Default::default()
    };

    // 1a. Stationary subject reaches exact analytical steady state Mz_ss = (1 - E1) / (1 - E1 cos a)
    let e1 = (-tr / t1).exp();
    let mz_ss_exact = (1.0 - e1) / (1.0 - e1 * flip.to_radians().cos());
    let sh_stat = compute_multislice_spin_history(
        &ph3,
        tr,
        4,
        SliceOrder::Interleaved,
        flip,
        15,
        5,
        &[],
        &[],
    )
    .unwrap();
    for &mz in &sh_stat[0] {
        assert!(
            (mz - mz_ss_exact).abs() < 1e-4,
            "stationary spin history Mz={mz:.6} must equal analytical steady state {mz_ss_exact:.6}"
        );
    }

    // 1b. Sudden through-plane step motion of +1 slice thickness (+3 mm) during volume 1:
    //     In interleaved order (0, 2, 4, 1, 3, 5), slice 0 is excited at t = 1.2 s, then moves
    //     +3 mm into slice 1 which is excited only ~0.6 s later -> dark saturation band!
    //     And after motion stops, spin-history perturbation persists into volume 2 and decays!
    let times = vec![0.0, tr + 0.05, tr + 0.15, 6.0 * tr];
    let poses =
        vec![[0.0; 6], [0.0; 6], [0.0, 0.0, dz, 0.0, 0.0, 0.0], [0.0, 0.0, dz, 0.0, 0.0, 0.0]];
    let sh_move = compute_multislice_spin_history(
        &ph3,
        tr,
        6,
        SliceOrder::Interleaved,
        flip,
        15,
        5,
        &times,
        &poses,
    )
    .unwrap();
    let slice_mean = |vol: &[f64], iz: usize| -> f64 {
        let off = iz * nx * ny;
        vol[off..off + nx * ny].iter().sum::<f64>() / (nx * ny) as f64
    };
    let s1_v0 = slice_mean(&sh_move[0], 1);
    let s1_v1 = slice_mean(&sh_move[1], 1);
    let s1_v2 = slice_mean(&sh_move[2], 1);
    let s1_v5 = slice_mean(&sh_move[5], 1);
    assert!(
        (s1_v0 - mz_ss_exact).abs() < 1e-4,
        "pre-motion vol 0 must be at steady state: {s1_v0:.5}"
    );
    assert!(
        s1_v1 < 0.80 * mz_ss_exact,
        "interleaved through-plane jump must cause strong dark spin-history drop in slice 1: \
         vol1={s1_v1:.4} vs ss={mz_ss_exact:.4}"
    );
    // Spin-history persists on vol 2 (still visibly perturbed) and recovers toward steady state by vol 5!
    assert!(
        (s1_v2 - mz_ss_exact).abs() > 0.01
            && (s1_v5 - mz_ss_exact).abs() < (s1_v2 - mz_ss_exact).abs(),
        "spin-history must persist and relax over T1 cycles: v2={s1_v2:.4}, v5={s1_v5:.4}, ss={mz_ss_exact:.4}"
    );

    // 2. End-to-end simulate_4d_fmri_continuous (8x8 GRE-EPI):
    //    Stationary yields strong BOLD correlation; continuous intra-volume motion alters k-space!
    let [mx, my] = [8usize, 8];
    let fov = 0.08;
    let mut m0 = vec![0.0; mx * my];
    let mut act = vec![0.0; mx * my];
    for iy in 2..6 {
        for ix in 2..6 {
            m0[iy * mx + ix] = 1.0;
        }
    }
    act[3 * mx + 3] = 1.0;
    let ph2 = ImagePhantom {
        dims: [mx, my, 1],
        fov_m: [fov, fov, 0.01],
        tissues: vec![tissue],
        m0,
        tissue_idx: vec![0; mx * my],
        ..Default::default()
    };
    let mut seq = Builder::new().finish();
    seq.rf.push(vlab::seq::RfEvent {
        delay: 0.0,
        rf: block(100e-6, 75.0),
        center: None,
        freq: 0.0,
        use_: RfUse::Excitation,
    });
    let dwell = 20e-6;
    let ro_dur = mx as f64 * dwell;
    let gx_amp = (1.0 / (fov * dwell)) / GAMMA_HZ_PER_T;
    let pre_dur = 1e-3;
    let gx_pre_amp = -0.5 * gx_amp * ro_dur / pre_dur;
    let gy_pre_amp = -((my / 2) as f64 / fov) / (GAMMA_HZ_PER_T * pre_dur);
    let blip_dur = 100e-6;
    let gy_blip_amp = (1.0 / fov) / (GAMMA_HZ_PER_T * blip_dur);
    let rew_dur = 200e-6;
    let gx_rew_amp = -gx_amp * ro_dur / rew_dur;
    seq.gradients.push(vec![(0.0, gx_pre_amp), (pre_dur, gx_pre_amp)]);
    seq.gradients.push(vec![(0.0, gy_pre_amp), (pre_dur, gy_pre_amp)]);
    seq.gradients.push(vec![(0.0, gx_amp), (ro_dur, gx_amp)]);
    seq.gradients.push(vec![(0.0, gx_rew_amp), (rew_dur, gx_rew_amp)]);
    seq.gradients.push(vec![(0.0, gy_blip_amp), (blip_dur, gy_blip_amp)]);
    seq.adc.push(Adc { samples: mx, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
    seq.blocks.push(Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None });
    seq.blocks.push(Block {
        duration: pre_dur,
        rf: None,
        gradients: [Some(0), Some(1), None],
        adc: None,
    });
    for ky in 0..my {
        seq.blocks.push(Block {
            duration: ro_dur,
            rf: None,
            gradients: [Some(2), None, None],
            adc: Some(0),
        });
        if ky + 1 < my {
            seq.blocks.push(Block {
                duration: rew_dur,
                rf: None,
                gradients: [Some(3), Some(4), None],
                adc: None,
            });
        }
    }

    let n_vols = 10usize;
    let stimulus: Vec<f64> =
        (0..n_vols).map(|v| if (3..7).contains(&v) { 1.0 } else { 0.0 }).collect();
    let base_fmri = FmriSpec {
        volume_tr_s: 1.5,
        n_volumes: n_vols,
        te_s: 0.028,
        stimulus,
        activation_map: act,
        balloon: BalloonWindkesselParams { delta_r2star_scale_hz: 35.0, ..Default::default() },
        physio: PhysioNoise::default(),
        head_motion_per_vol: Vec::new(),
        image_settings: ImageSettings { one_pool: true, ..Default::default() },
    };
    let res_stat = simulate_4d_fmri_continuous(
        &seq,
        &ph2,
        &ContinuousFmriSpec {
            base: base_fmri.clone(),
            slice_order: SliceOrder::Interleaved,
            flip_angle_deg: 75.0,
            dummy_volumes: 8,
            sub_slices: 3,
            motion_times_s: Vec::new(),
            motion_poses: Vec::new(),
            intra_volume_motion_knots: 8,
        },
    )
    .unwrap();
    assert!(
        res_stat.fmri.correlation_map[3 * mx + 3] > 0.90,
        "stationary continuous 4D-fMRI BOLD correlation: {:.3}",
        res_stat.fmri.correlation_map[3 * mx + 3]
    );
    // Intra-volume continuous yaw/translation sweep modifies reconstructed EPI volume!
    let res_mov = simulate_4d_fmri_continuous(
        &seq,
        &ph2,
        &ContinuousFmriSpec {
            base: base_fmri,
            slice_order: SliceOrder::Interleaved,
            flip_angle_deg: 75.0,
            dummy_volumes: 8,
            sub_slices: 3,
            motion_times_s: vec![0.0, 15.0],
            motion_poses: vec![[0.0; 6], [0.008, 0.0, 0.0, 0.0, 0.0, 12.0]],
            intra_volume_motion_knots: 12,
        },
    )
    .unwrap();
    let diff_mag: f64 = res_stat.fmri.volumes_mag[5]
        .iter()
        .zip(&res_mov.fmri.volumes_mag[5])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        diff_mag > 0.05,
        "intra-volume rigid motion must visibly perturb EPI image (diff={diff_mag:.4})"
    );
    // Adversarial: non-monotonic motion_times_s must be refused cleanly.
    assert!(
        compute_multislice_spin_history(
            &ph3,
            tr,
            4,
            SliceOrder::Interleaved,
            flip,
            2,
            3,
            &[0.0, 2.0, 1.0],
            &[[0.0; 6]; 3],
        )
        .is_err()
    );
}
