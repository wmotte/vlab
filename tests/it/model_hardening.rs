//! Regression and adversarial tests for Milestone 1:
//! - ImagePhantom validation parity with TwoPool & t2star <= t2
//! - Uniform target_scale & t2b_s validation across all compartment presets + 6-peak fat parity
//! - Unified Lineshape enum between `mt` and `autodiff`
//! - Pulseq 1.5 SOFT_DELAY override & warnings, TRIGGERS warning, and pTx refusal in `image`

use std::path::Path;
use vlab::{
    autodiff::Lineshape as AutodiffLineshape,
    compartment::{self, PresetOptions, list_presets, load_preset, preset_reference_field_t},
    image::{ImagePhantom, ImageSettings, simulate_image},
    mt::{DEFAULT_SUPER_LORENTZ_T2B_S, Lineshape as MtLineshape, TwoPool},
    seq::{
        self,
        given::{Given, parse_given},
    },
    tissue::Tissue,
};

#[test]
fn lineshape_is_unified_across_mt_and_autodiff() {
    let mt_sl: MtLineshape = MtLineshape::SuperLorentz;
    let ad_sl: AutodiffLineshape = mt_sl;
    assert_eq!(ad_sl, AutodiffLineshape::SuperLorentz);
    assert!((DEFAULT_SUPER_LORENTZ_T2B_S - 12e-6).abs() < 1e-18);
}

#[test]
fn image_phantom_rejects_unphysical_t2star_and_t2b() {
    let mut bad_t2star = Tissue::water(1.0, 1.0, 0.05, 0.08);
    bad_t2star.t2star = 0.08; // longer than T2 = 0.05
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.1, 0.1, 0.005],
        tissues: vec![bad_t2star],
        m0: vec![1.0; 4],
        tissue_idx: vec![0; 4],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    assert!(ph.validate().is_err(), "T2* > T2 must be rejected by ImagePhantom::validate");

    let bad_t2b = Tissue {
        m0: 0.8,
        t1: 1.5,
        t2: 0.05,
        t2star: 0.03,
        pools: TwoPool {
            bound_fraction: 0.1,
            k_bound_to_water: 10.0,
            r1_water: 1.0 / 1.5,
            r1_bound: 1.0,
            t2_water: 0.05,
            t2_bound: 1e-8, // below SHORTEST_T2_BOUND (1 us)
            bound_freq_offset_hz: 0.0,
        },
    };
    let ph2 = ImagePhantom { tissues: vec![bad_t2b], ..ph };
    assert!(ph2.validate().is_err(), "t2_bound < 1 us must be rejected by ImagePhantom::validate");
}

#[test]
fn all_compartment_presets_validate_target_scale_and_t2b() {
    let csv = Path::new("data/compartments.csv");
    let presets = list_presets(csv).unwrap();
    assert!(!presets.is_empty());
    for name in &presets {
        assert_eq!(preset_reference_field_t(name), Some(7.0), "preset {name}");
        for bad_scale in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let opts = PresetOptions { target_scale: bad_scale, ..Default::default() };
            assert!(
                load_preset(csv, name, opts).is_err(),
                "preset {name} should reject target_scale={bad_scale}"
            );
        }
        let bad_t2b = PresetOptions { t2b_s: Some(1e-8), ..Default::default() };
        assert!(
            load_preset(csv, name, bad_t2b).is_err(),
            "preset {name} should reject t2b_s < 1 us"
        );
    }
    // Verify custom t2b_s override works on a bound-pool preset.
    let opts = PresetOptions {
        lineshape: compartment::Lineshape::SuperLorentz,
        t2b_s: Some(15e-6),
        ..Default::default()
    };
    let m = load_preset(csv, "gm_mt", opts).unwrap();
    assert!((m.bound[0].t2 - 15e-6).abs() < 1e-18);
}

#[test]
fn fat_hamilton_6peak_matches_compartment_csv_weights_and_shifts() {
    let csv = Path::new("data/compartments.csv");
    let field_t = 7.0;
    let fat =
        load_preset(csv, "fat_6peak", PresetOptions { field_t, ..Default::default() }).unwrap();
    let peaks = Tissue::fat_hamilton_6peak(field_t);
    assert_eq!(fat.water.len(), peaks.len());
    for (wp, pk) in fat.water.iter().zip(&peaks) {
        assert!((wp.fraction - pk.weight).abs() < 1e-12, "weight mismatch for {}", wp.name);
        assert!(
            (wp.freq_offset_hz - pk.freq_hz(field_t)).abs() < 1e-6,
            "shift mismatch for {}",
            wp.name
        );
        // The image had T2 = 60 ms and the voxel 45 ms: 24% less signal at an echo time of 50 ms.
        assert!((wp.t1 - pk.t1).abs() < 1e-9, "T1 of {}: {} and {}", wp.name, wp.t1, pk.t1);
        assert!((wp.t2 - pk.t2).abs() < 1e-9, "T2 of {}: {} and {}", wp.name, wp.t2, pk.t2);
    }
    // Jordan et al. 2013, tables 3 and 4, at 3T.
    let low = &Tissue::fat_hamilton_6peak(3.0)[1];
    assert!((low.t1 - 0.4038).abs() < 1e-12 && (low.t2 - 0.0483).abs() < 1e-12);
}

/// Near et al. 2013, table 1. Two of the three values had no source.
#[test]
fn gaba_couplings_within_each_ch2_group_are_one_published_set() {
    let gaba = vlab::mrs::preset("gaba").unwrap();
    let pairs: Vec<_> =
        gaba.couplings.iter().filter(|c| c.hz < 0.0).map(|c| (c.i, c.j, c.hz)).collect();
    assert_eq!(pairs, [(0, 1, -14.062), (2, 3, -15.000), (4, 5, -15.938)]);
}

#[test]
fn soft_delay_override_and_warnings_and_ptx_refusal_in_image() {
    let seq_text = r#"
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
AdcRasterTime 1e-07
VoxelSize 0.002 0.002 0.005

[BLOCKS]
1 100 1 0 0 0 0 0
2 500 0 0 0 0 0 2
3 100 0 0 0 0 1 1

[RF]
1 2500 1 2 0 50 0 0 0 0 0 e

[ADC]
1 4 10000 0 0 0 0 0 0

[EXTENSIONS]
1 1 1 0
2 2 1 0

extension TRIGGERS 1
1 1 1 0 1000

extension SOFT_DELAY 2
1 1 0 1 TE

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
"#;

    let raw = seq::parse(seq_text, 7.0).unwrap();
    assert_eq!(raw.soft_delay_hints(), vec!["TE".to_string()]);
    assert!(raw.has_triggers());
    assert!((raw.blocks[1].duration - 5e-3).abs() < 1e-12);

    // Without --soft-delay or --trigger-period-ms, simulate_image warns explicitly.
    let ph = ImagePhantom {
        dims: [2, 2, 1],
        fov_m: [0.1, 0.1, 0.005],
        tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
        m0: vec![1.0; 4],
        tissue_idx: vec![0; 4],
        b0_hz: Vec::new(),
        b1_rel: Vec::new(),
        coil_maps: Vec::new(),
        tx_maps: Vec::new(),
        diffusion_um2_ms: Vec::new(),
        spectral_components: Vec::new(),
        ..ImagePhantom::default()
    };
    let res = simulate_image(&raw, &ph, &ImageSettings::default()).unwrap();
    assert!(res.warnings.iter().any(|w| w.contains("SOFT_DELAY")));
    assert!(res.warnings.iter().any(|w| w.contains("TRIGGERS")));

    // Applying a soft-delay override updates block duration and clears the SOFT_DELAY warning.
    let given = Given { soft_delays: vec![("TE".into(), 12e-3)], ..Default::default() };
    let updated = parse_given(seq_text, 7.0, &given).unwrap();
    assert!((updated.blocks[1].duration - 12e-3).abs() < 1e-12);
    assert!(updated.soft_delay_hints().is_empty());

    // Negative / unknown soft-delay must fail cleanly.
    let bad = Given { soft_delays: vec![("TE".into(), -1e-3)], ..Default::default() };
    assert!(parse_given(seq_text, 7.0, &bad).is_err());
    let missing = Given { soft_delays: vec![("UNKNOWN".into(), 5e-3)], ..Default::default() };
    assert!(parse_given(seq_text, 7.0, &missing).is_err());

    // pTx sequence must be explicitly refused by simulate_image (not silently ignored).
    let mut ptx_seq = updated.clone();
    ptx_seq.parallel_transmit = true;
    assert!(simulate_image(&ptx_seq, &ph, &ImageSettings::default()).is_err());
}
