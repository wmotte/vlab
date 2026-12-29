use vlab_primitives::error::{Error, Kind};

use super::{JCoupling, SpinSystem};

/// Built-in brain metabolite presets with shifts and couplings of Govindaraju et al. 2000
/// (doi 10.1002/1099-1492(200005)13:3<129::AID-NBM619>3.0.CO;2-V). They carry no `T2`, because
/// that depends on the field: see `preset_t2_s`.
///
/// That set has no couplings within the CH2 groups of GABA. Those three (-14.062, -15.000 and
/// -15.938 Hz) are from Near et al. 2013 (doi 10.1002/mrm.24572), table 1. The protons of
/// each pair share one shift, so these values move the MEGA-PRESS difference by at most about 1.5%.
pub fn preset(name: &str) -> Result<SpinSystem, Error> {
    match name.to_ascii_lowercase().as_str() {
        // 6-spin GABA (3 CH2 groups: 4CH2 @ 3.013, 3CH2 @ 1.889, 2CH2 @ 2.284 ppm)
        "gaba" => Ok(SpinSystem {
            name: "GABA".into(),
            shifts_ppm: vec![3.0128, 3.0128, 1.8890, 1.8890, 2.2840, 2.2840],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: -14.062 },
                JCoupling { i: 0, j: 2, hz: 5.372 },
                JCoupling { i: 0, j: 3, hz: 7.127 },
                JCoupling { i: 1, j: 2, hz: 10.578 },
                JCoupling { i: 1, j: 3, hz: 6.982 },
                JCoupling { i: 2, j: 3, hz: -15.000 },
                JCoupling { i: 2, j: 4, hz: 7.755 },
                JCoupling { i: 2, j: 5, hz: 7.432 },
                JCoupling { i: 3, j: 4, hz: 6.173 },
                JCoupling { i: 3, j: 5, hz: 7.933 },
                JCoupling { i: 4, j: 5, hz: -15.938 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 4-spin Lactate (AX3: CH @ 4.0974 ppm, CH3 @ 1.3142 ppm, J = 6.933 Hz)
        "lactate" | "lac" => Ok(SpinSystem {
            name: "Lactate".into(),
            shifts_ppm: vec![4.0974, 1.3142, 1.3142, 1.3142],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 6.933 },
                JCoupling { i: 0, j: 2, hz: 6.933 },
                JCoupling { i: 0, j: 3, hz: 6.933 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 5-spin Glutamate (AMNPQ: 2CH @ 3.743, 3CH2 @ 2.038/2.120, 4CH2 @ 2.338/2.352 ppm)
        "glutamate" | "glu" => Ok(SpinSystem {
            name: "Glutamate".into(),
            shifts_ppm: vec![3.7433, 2.0375, 2.1200, 2.3378, 2.3520],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 7.331 },
                JCoupling { i: 0, j: 2, hz: 4.651 },
                JCoupling { i: 1, j: 2, hz: -14.849 },
                JCoupling { i: 1, j: 3, hz: 6.413 },
                JCoupling { i: 1, j: 4, hz: 8.406 },
                JCoupling { i: 2, j: 3, hz: 8.478 },
                JCoupling { i: 2, j: 4, hz: 6.875 },
                JCoupling { i: 3, j: 4, hz: -15.915 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 3-spin NAA aspartyl ABX group (CH @ 4.3817, CH2 @ 2.6727 / 2.4863 ppm)
        "naa_aspartyl" => Ok(SpinSystem {
            name: "NAA-aspartyl".into(),
            shifts_ppm: vec![4.3817, 2.6727, 2.4863],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 3.861 },
                JCoupling { i: 0, j: 2, hz: 9.821 },
                JCoupling { i: 1, j: 2, hz: -15.592 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 1-spin NAA acetyl CH3 singlet (3 equivalent protons at 2.008 ppm)
        "naa" => Ok(SpinSystem {
            name: "NAA".into(),
            shifts_ppm: vec![2.008],
            couplings: vec![],
            scale: 3.0,
            t2_s: None,
            t1_s: None,
        }),
        // Creatine methyl singlet (3.027 ppm, 3 protons)
        "creatine" | "cr" => Ok(SpinSystem {
            name: "Creatine".into(),
            shifts_ppm: vec![3.027],
            couplings: vec![],
            scale: 3.0,
            t2_s: None,
            t1_s: None,
        }),
        // Choline trimethyl singlet (3.185 ppm, 9 protons)
        "choline" | "cho" => Ok(SpinSystem {
            name: "Choline".into(),
            shifts_ppm: vec![3.185],
            couplings: vec![],
            scale: 9.0,
            t2_s: None,
            t1_s: None,
        }),
        // 6-spin myo-Inositol ring (Govindaraju et al. 2000, Table 2: H1-H6)
        "myo_inositol" | "mi" | "ins" => Ok(SpinSystem {
            name: "myo-Inositol".into(),
            shifts_ppm: vec![3.5217, 4.0538, 3.5217, 3.6144, 3.2690, 3.6144],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 2.889 },
                JCoupling { i: 0, j: 5, hz: 9.998 },
                JCoupling { i: 1, j: 2, hz: 3.006 },
                JCoupling { i: 2, j: 3, hz: 9.997 },
                JCoupling { i: 3, j: 4, hz: 9.485 },
                JCoupling { i: 4, j: 5, hz: 9.482 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 5-spin Glutamine (AMNPQ: 2CH @ 3.753, 3CH2 @ 2.129/2.109, 4CH2 @ 2.432/2.454 ppm)
        "glutamine" | "gln" => Ok(SpinSystem {
            name: "Glutamine".into(),
            shifts_ppm: vec![3.7530, 2.1290, 2.1090, 2.4320, 2.4540],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 5.847 },
                JCoupling { i: 0, j: 2, hz: 6.500 },
                JCoupling { i: 1, j: 2, hz: -14.504 },
                JCoupling { i: 1, j: 3, hz: 9.165 },
                JCoupling { i: 1, j: 4, hz: 6.347 },
                JCoupling { i: 2, j: 3, hz: 6.324 },
                JCoupling { i: 2, j: 4, hz: 9.209 },
                JCoupling { i: 3, j: 4, hz: -15.371 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 4-spin Taurine (A2B2: 1CH2 @ 3.4206, 2CH2 @ 3.2459 ppm)
        "taurine" | "tau" => Ok(SpinSystem {
            name: "Taurine".into(),
            shifts_ppm: vec![3.4206, 3.4206, 3.2459, 3.2459],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: -12.438 },
                JCoupling { i: 0, j: 2, hz: 6.742 },
                JCoupling { i: 0, j: 3, hz: 6.403 },
                JCoupling { i: 1, j: 2, hz: 6.403 },
                JCoupling { i: 1, j: 3, hz: 6.742 },
                JCoupling { i: 2, j: 3, hz: -12.928 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        // 3-spin Glutathione cysteine AMX moiety (CH @ 4.5608, CH2 @ 2.9264 / 2.9747 ppm)
        "glutathione" | "gsh" => Ok(SpinSystem {
            name: "Glutathione-Cys".into(),
            shifts_ppm: vec![4.5608, 2.9264, 2.9747],
            couplings: vec![
                JCoupling { i: 0, j: 1, hz: 7.090 },
                JCoupling { i: 0, j: 2, hz: 4.710 },
                JCoupling { i: 1, j: 2, hz: -14.060 },
            ],
            scale: 1.0,
            t2_s: None,
            t1_s: None,
        }),
        other => Err(Kind::Usage.error(format!(
            "unknown MRS metabolite preset '{other}' (expected gaba, lactate, glutamate, glutamine, myo_inositol, taurine, glutathione, naa, naa_aspartyl, creatine, choline)"
        ))),
    }
}

/// Apparent `T2` in seconds of a preset in the human brain at 3 T or 7 T, or `None` at another field.
///
/// 7 T: occipital lobe, Marjanska et al. 2012 (doi 10.1002/nbm.1754, table 1) for NAA, creatine CH3,
/// choline, glutamate, glutamine, myo-inositol and taurine; GABA: Intrapiromkul et al. 2013
/// (doi 10.1002/jmri.23979); lactate: Dehghani et al. 2020 (doi 10.1002/mrm.28066); GSH: Choi et al.
/// 2011 (doi 10.1002/mrm.22792).
/// 3 T: Mlynarik et al. 2001 (doi 10.1002/nbm.713), Ganji et al. 2012 (doi 10.1002/nbm.1767),
/// Edden et al. 2012 (doi 10.1002/mrm.23232).
pub fn preset_t2_s(name: &str, field_t: f64) -> Option<f64> {
    if (field_t - 7.0).abs() <= 0.1 {
        return match name.to_ascii_lowercase().as_str() {
            "gaba" => Some(0.063),
            "lactate" | "lac" => Some(0.094),
            "glutamate" | "glu" => Some(0.093),
            "glutamine" | "gln" => Some(0.093),
            "myo_inositol" | "mi" | "ins" => Some(0.111),
            "taurine" | "tau" => Some(0.120),
            "glutathione" | "gsh" => Some(0.085),
            "naa_aspartyl" => Some(0.090),
            "naa" => Some(0.132),
            "creatine" | "cr" => Some(0.095),
            "choline" | "cho" => Some(0.152),
            _ => None,
        };
    }
    if (field_t - 3.0).abs() <= 0.1 {
        return match name.to_ascii_lowercase().as_str() {
            "gaba" => Some(0.088),
            "lactate" | "lac" => Some(0.240),
            "glutamate" | "glu" => Some(0.181),
            "glutamine" | "gln" => Some(0.168),
            "myo_inositol" | "mi" | "ins" => Some(0.197),
            "taurine" | "tau" => Some(0.180),
            "glutathione" | "gsh" => Some(0.140),
            "naa_aspartyl" => Some(0.150),
            "naa" => Some(0.295),
            "creatine" | "cr" => Some(0.156),
            "choline" | "cho" => Some(0.207),
            _ => None,
        };
    }
    None
}
