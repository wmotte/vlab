//! Reads the simulator input (`data/brain_7t.csv`) and refuses an incomplete set.

use crate::{
    error::{Error, Kind},
    mt::TwoPool,
};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

/// One tissue class. Times in seconds, rates in 1/s.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Tissue {
    /// Water content relative to cerebrospinal fluid.
    pub m0: f64,
    /// T1 that a one-pool model uses; equal to the slow component of the two pools.
    pub t1: f64,
    pub t2: f64,
    /// Decay in a voxel where the main field is even on average: T2 and the spread of frequencies that
    /// the tissue itself causes. A slope of the field across the voxel is not in it. The image model
    /// adds that one, so that nothing counts twice.
    pub t2star: f64,
    pub pools: TwoPool,
}

/// One chemical-shift spectral peak (e.g. a component of the 6-peak Hamilton fat model).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct SpectralPeak {
    pub name: &'static str,
    /// Relative spectral weight (all peaks in a species sum to 1.0).
    pub weight: f64,
    /// Chemical shift relative to water (4.7 ppm), in ppm (negative = upfield, e.g. `-3.40` ppm).
    pub shift_ppm: f64,
    /// Longitudinal relaxation time T1, in seconds.
    pub t1: f64,
    /// Transverse relaxation time T2, in seconds.
    pub t2: f64,
    /// Microscopic effective transverse relaxation time T2*, in seconds (`<= t2`).
    pub t2star: f64,
}

impl SpectralPeak {
    /// Chemical-shift offset in Hz at main field `field_t` (tesla) for proton (`1H`) MRI.
    #[inline]
    pub fn freq_hz(&self, field_t: f64) -> f64 {
        self.shift_ppm * 1e-6 * crate::GAMMA_HZ_PER_T * field_t
    }
}

/// Built-in triglyceride fat spectrum presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FatSpectrumPreset {
    /// 6-peak human adipose triglyceride spectrum (Hamilton et al., NMR Biomed. 2011; 24:784-790).
    #[default]
    HumanAdiposeHamilton6,
    /// 6-peak human liver triglyceride spectrum (Hamilton et al., NMR Biomed. 2011; 24:784-790).
    HumanLiverHamilton6,
    /// 6-peak peanut-oil PDFF phantom spectrum (Yu et al., MRM 2008; 60:1122-1134, Table 1),
    /// with higher unsaturated diallylic/olefinic fractions than human adipose tissue.
    PeanutOilPhantom6,
    /// Single methylene peak (`-3.40 ppm` at 37 C) for ablation comparisons against multi-peak models.
    SinglePeak,
}

/// User-defined spectral peak for custom multi-peak fat/metabolite models.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomFatPeak {
    pub name: String,
    /// Relative weight (all peaks in the model are required to sum to 1.0 within 1e-3).
    pub weight: f64,
    /// Chemical shift relative to water at 37 C, in ppm (negative = upfield).
    pub shift_ppm_at_37c: f64,
    /// Optional peak-specific T1 in seconds (falls back to model default when `None`).
    pub t1: Option<f64>,
    /// Optional peak-specific T2 in seconds (falls back to model default when `None`).
    pub t2: Option<f64>,
    /// Optional peak-specific T2* in seconds (falls back to model default when `None`).
    pub t2star: Option<f64>,
}

/// Temperature- and species-configurable multi-peak fat model specification.
///
/// Pure water proton chemical shift varies with temperature by `-0.01 ppm/C` (Hindman 1966;
/// Peters et al. 1998), while fat resonance shifts are temperature-invariant. Cooling a phantom
/// from 37 C to 23 C therefore shifts fat peaks by `-0.14 ppm` relative to water (e.g. methylene
/// from `-3.40` to `-3.54 ppm`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FatModelSpec {
    #[serde(default)]
    pub preset: FatSpectrumPreset,
    /// Main field strength in tesla (`> 0`).
    pub field_t: f64,
    /// Sample temperature in degrees Celsius (default `37.0` C; e.g. `23.0` C for room-temp phantoms).
    #[serde(default = "default_temp_c")]
    pub temperature_c: f64,
    /// Optional override for baseline fat T1 (seconds).
    pub t1_s: Option<f64>,
    /// Optional override for baseline fat T2 (seconds).
    pub t2_s: Option<f64>,
    /// Optional override for baseline fat T2* (seconds, must be `<= t2`).
    pub t2star_s: Option<f64>,
    /// Apply literature per-peak relative T1/T2 relaxation ratios (Hamilton et al. 2011;
    /// longer methyl/olefinic T1 and shorter glycerol T2 relative to main methylene peak).
    #[serde(default)]
    pub per_peak_relaxation: bool,
    /// Optional explicit custom peaks; when non-empty, replaces `preset`.
    #[serde(default)]
    pub custom_peaks: Vec<CustomFatPeak>,
}

fn default_temp_c() -> f64 {
    37.0
}

/// Evaluated spectral peak with owned name (supports both built-in presets and custom spectra).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OwnedSpectralPeak {
    pub name: String,
    pub weight: f64,
    pub shift_ppm: f64,
    pub t1: f64,
    pub t2: f64,
    pub t2star: f64,
}

impl OwnedSpectralPeak {
    #[inline]
    pub fn freq_hz(&self, field_t: f64) -> f64 {
        self.shift_ppm * 1e-6 * crate::GAMMA_HZ_PER_T * field_t
    }
}

/// Water-referenced temperature shift of fat peaks in ppm relative to 37 C:
/// `+0.01 * (temperature_c - 37.0)` (at 23 C: `-0.14 ppm`, further upfield from water).
#[inline]
pub fn fat_temperature_shift_ppm(temperature_c: f64) -> f64 {
    0.01 * (temperature_c - 37.0)
}

impl FatModelSpec {
    /// Construct a default specification for `preset` at `field_t` and `temperature_c`.
    pub fn new(preset: FatSpectrumPreset, field_t: f64, temperature_c: f64) -> Self {
        Self {
            preset,
            field_t,
            temperature_c,
            t1_s: None,
            t2_s: None,
            t2star_s: None,
            per_peak_relaxation: false,
            custom_peaks: Vec::new(),
        }
    }

    /// Validate parameters and build the evaluated multi-peak fat spectrum.
    pub fn build_peaks(&self) -> Result<Vec<OwnedSpectralPeak>, Error> {
        if !self.field_t.is_finite() || self.field_t <= 0.0 {
            return Err(Kind::Usage.error("FatModelSpec field_t must be finite and > 0"));
        }
        if !self.temperature_c.is_finite() || !(-20.0..=80.0).contains(&self.temperature_c) {
            return Err(Kind::Usage.error("FatModelSpec temperature_c must be in [-20, 80] C"));
        }
        let at = |low: f64, high: f64| {
            let share = (self.field_t.max(0.5) / 3.0).ln() / (7.0_f64 / 3.0).ln();
            low * (high / low).powf(share)
        };
        let (def_t1, def_t2) = (at(0.4038, 0.5831), at(0.0483, 0.0461));
        let base_t1 = self.t1_s.unwrap_or(def_t1);
        let base_t2 = self.t2_s.unwrap_or(def_t2);
        let r2p_7t = 1.0 / 0.030 - 1.0 / 0.0461;
        let def_t2star = 1.0 / (1.0 / base_t2 + r2p_7t * (self.field_t.max(0.5) / 7.0));
        let base_t2star = self.t2star_s.unwrap_or(def_t2star);
        let valid_times = |t1: f64, t2: f64, t2s: f64| {
            t1.is_finite()
                && t1 > 0.0
                && t2.is_finite()
                && t2 > 0.0
                && t2s.is_finite()
                && t2s > 0.0
                && t2s <= t2 * (1.0 + 1e-9)
        };
        if !valid_times(base_t1, base_t2, base_t2star) {
            return Err(Kind::Usage
                .error("FatModelSpec requires positive finite T1, T2, T2* with T2* <= T2"));
        }
        let temp_shift = fat_temperature_shift_ppm(self.temperature_c);

        if !self.custom_peaks.is_empty() {
            let mut sum_w = 0.0;
            let mut out = Vec::with_capacity(self.custom_peaks.len());
            for p in &self.custom_peaks {
                if p.name.trim().is_empty()
                    || !p.weight.is_finite()
                    || p.weight <= 0.0
                    || !p.shift_ppm_at_37c.is_finite()
                {
                    return Err(Kind::Usage.error(
                        "custom fat peak requires non-empty name, weight > 0 and finite shift",
                    ));
                }
                let t1 = p.t1.unwrap_or(base_t1);
                let t2 = p.t2.unwrap_or(base_t2);
                let t2star = p.t2star.unwrap_or_else(|| base_t2star.min(t2));
                if !valid_times(t1, t2, t2star) {
                    return Err(Kind::Usage.error(
                        "custom fat peak requires positive finite T1, T2, T2* with T2* <= T2",
                    ));
                }
                sum_w += p.weight;
                out.push(OwnedSpectralPeak {
                    name: p.name.clone(),
                    weight: p.weight,
                    shift_ppm: p.shift_ppm_at_37c + temp_shift,
                    t1,
                    t2,
                    t2star,
                });
            }
            if (sum_w - 1.0).abs() > 1e-3 {
                return Err(Kind::Usage
                    .error(format!("custom fat peak weights must sum to 1.0 (got {sum_w:.6})")));
            }
            return Ok(out);
        }

        // Per-peak relative T1/T2 ratios (Hamilton et al. 2011; Bydder et al. 2008) relative to
        // methylene: [methyl, methylene, allylic, diallylic, glycerol, olefinic].
        const T1_RATIOS: [f64; 6] = [1.45, 1.00, 0.90, 1.05, 0.80, 1.15];
        const T2_RATIOS: [f64; 6] = [1.20, 1.00, 0.90, 0.85, 0.60, 0.95];

        let table: &[(&str, f64, f64, usize)] = match self.preset {
            FatSpectrumPreset::HumanAdiposeHamilton6 => &[
                ("methyl", 0.087, -3.80, 0),
                ("methylene", 0.693, -3.40, 1),
                ("allylic", 0.128, -2.60, 2),
                ("diallylic", 0.004, -1.94, 3),
                ("glycerol", 0.039, -0.39, 4),
                ("olefinic", 0.049, 0.60, 5),
            ],
            FatSpectrumPreset::HumanLiverHamilton6 => &[
                ("methyl", 0.088, -3.80, 0),
                ("methylene", 0.700, -3.40, 1),
                ("allylic", 0.120, -2.60, 2),
                ("diallylic", 0.006, -1.94, 3),
                ("glycerol", 0.039, -0.39, 4),
                ("olefinic", 0.047, 0.60, 5),
            ],
            FatSpectrumPreset::PeanutOilPhantom6 => &[
                ("methyl", 0.087, -3.80, 0),
                ("methylene", 0.620, -3.40, 1),
                ("allylic", 0.140, -2.60, 2),
                ("diallylic", 0.056, -1.95, 3),
                ("glycerol", 0.040, -0.50, 4),
                ("olefinic", 0.057, 0.60, 5),
            ],
            FatSpectrumPreset::SinglePeak => &[("methylene", 1.0, -3.40, 1)],
        };

        let r2p_base = (1.0 / base_t2star - 1.0 / base_t2).max(0.0);
        let out = table
            .iter()
            .map(|&(name, weight, shift_37, ridx)| {
                let (t1, t2) = if self.per_peak_relaxation {
                    (base_t1 * T1_RATIOS[ridx], base_t2 * T2_RATIOS[ridx])
                } else {
                    (base_t1, base_t2)
                };
                let t2star = 1.0 / (1.0 / t2 + r2p_base);
                OwnedSpectralPeak {
                    name: name.to_string(),
                    weight,
                    shift_ppm: shift_37 + temp_shift,
                    t1,
                    t2,
                    t2star,
                }
            })
            .collect();
        Ok(out)
    }
}

impl Tissue {
    /// Water without protons bound to tissue. The bound pool stays empty.
    pub fn water(m0: f64, t1: f64, t2: f64, t2star: f64) -> Self {
        let pools = TwoPool {
            bound_fraction: 0.0,
            k_bound_to_water: 0.0,
            r1_water: 1.0 / t1,
            r1_bound: 1.0 / t1,
            t2_water: t2,
            t2_bound: 70e-6,
            bound_freq_offset_hz: 0.0,
        };
        Tissue { m0, t1, t2, t2star, pools }
    }

    /// 6-peak human adipose/liver triglyceride fat spectrum relative to water (4.7 ppm),
    /// from Hamilton et al., *NMR Biomed.* 24(7):784–790 (2011), DOI `10.1002/nbm.1622`.
    /// Weights sum to exactly `1.0`. All peaks share the T1 and T2 of subcutaneous fat, measured by
    /// Jordan et al., *Eur. J. Radiol.* 82(5):734–739 (2013), DOI `10.1016/j.ejrad.2011.09.021`:
    /// 403.8 and 48.3 ms at 3T, 583.1 and 46.1 ms at 7T. A power law through both fields gives the
    /// rest. `data/compartments.csv` has the same 7T values.
    pub fn fat_hamilton_6peak(field_t: f64) -> [SpectralPeak; 6] {
        let at = |low: f64, high: f64| {
            let share = (field_t.max(0.5) / 3.0).ln() / (7.0_f64 / 3.0).ln();
            low * (high / low).powf(share)
        };
        let (t1, t2) = (at(0.4038, 0.5831), at(0.0483, 0.0461));
        // Microscopic T2* of adipose tissue: 30 ms at 7T (matching data/compartments.csv),
        // scaled conservatively so R2' scales linearly with B0 and t2star <= t2.
        let r2p_7t = 1.0 / 0.030 - 1.0 / 0.0461;
        let t2star = 1.0 / (1.0 / t2 + r2p_7t * (field_t.max(0.5) / 7.0));
        [
            SpectralPeak { name: "methyl", weight: 0.087, shift_ppm: -3.80, t1, t2, t2star },
            SpectralPeak { name: "methylene", weight: 0.693, shift_ppm: -3.40, t1, t2, t2star },
            SpectralPeak { name: "allylic", weight: 0.128, shift_ppm: -2.60, t1, t2, t2star },
            SpectralPeak { name: "diallylic", weight: 0.004, shift_ppm: -1.94, t1, t2, t2star },
            SpectralPeak { name: "glycerol", weight: 0.039, shift_ppm: -0.39, t1, t2, t2star },
            SpectralPeak { name: "olefinic", weight: 0.049, shift_ppm: 0.60, t1, t2, t2star },
        ]
    }
}

#[derive(Deserialize)]
struct Row {
    tissue: String,
    parameter: String,
    value: f64,
    unit: String,
    evidence: String,
    source: String,
}

pub fn load(path: &Path) -> Result<BTreeMap<String, Tissue>, Error> {
    let file = std::fs::File::open(path)
        .map_err(|e| Kind::File.error(format!("{}: {e}", path.display())))?;
    from_reader(path, file)
}

/// Read from the same buffer as the input digest when a report includes one.
pub fn from_reader(
    path: &Path,
    data: impl std::io::Read,
) -> Result<BTreeMap<String, Tissue>, Error> {
    let fail = |e: String| Kind::File.error(format!("{}: {e}", path.display()));
    let schema: BTreeMap<_, _> = include_str!("../../../data/tissue_schema.csv")
        .lines()
        .skip(1)
        .map(|row| {
            let (field, rest) = row.split_once(',').unwrap();
            (field, rest.split_once(',').unwrap())
        })
        .collect();
    let mut reader = csv::Reader::from_reader(data);
    let mut sets: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for row in reader.deserialize::<Row>() {
        let r = row.map_err(|e| fail(e.to_string()))?;
        let label = format!("{} {}", r.tissue, r.parameter);
        if !["measured", "derived", "assumed"].contains(&r.evidence.as_str()) {
            return Err(fail(format!("{label}: evidence '{}' is not usable", r.evidence)));
        }
        if r.source.trim().is_empty() || r.tissue.trim().is_empty() {
            return Err(fail(format!("{label}: no source")));
        }
        let Some(&(unit, domain)) = schema.get(r.parameter.as_str()) else {
            return Err(fail(format!("{label}: unknown parameter")));
        };
        if unit != r.unit {
            return Err(fail(format!("{label}: expected {unit}, got {}", r.unit)));
        }
        let scale = match r.unit.as_str() {
            "ms" => 1e-3,
            "1/s" | "fraction" => 1.0,
            u => return Err(fail(format!("{label}: unknown unit '{u}'"))),
        };
        let value = r.value * scale;
        if !value.is_finite()
            || !(match domain {
                "positive" => value > 0.0,
                "nonnegative" => value >= 0.0,
                "share" => (0.0..1.0).contains(&value),
                _ => false,
            })
        {
            return Err(fail(format!("{label}: value {} is out of range", r.value)));
        }
        if sets.entry(r.tissue).or_default().insert(r.parameter, r.value * scale).is_some() {
            return Err(fail(format!("{label}: given twice")));
        }
    }
    if sets.is_empty() {
        return Err(fail("empty tissue table".into()));
    }
    sets.into_iter()
        .map(|(name, mut v)| {
            let mut take =
                |p: &str| v.remove(p).ok_or_else(|| fail(format!("{name}: {p} is missing")));
            let t2 = take("t2")?;
            let tissue = Tissue {
                m0: take("m0")?,
                t1: take("t1")?,
                t2,
                t2star: take("t2star")?,
                pools: TwoPool {
                    bound_fraction: take("bound_fraction")?,
                    k_bound_to_water: take("k_bound_to_water")?,
                    r1_water: take("r1_water")?,
                    r1_bound: take("r1_bound")?,
                    t2_water: t2,
                    t2_bound: take("t2_bound")?,
                    bound_freq_offset_hz: 0.0,
                },
            };
            if let Some(extra) = v.keys().next() {
                return Err(fail(format!("{name}: unknown parameter '{extra}'")));
            }
            let slow = tissue.pools.t1_slow();
            if tissue.t2star > tissue.t2 {
                return Err(fail(format!("{name}: T2* must not be longer than T2")));
            }
            if !slow.is_finite() || (slow / tissue.t1 - 1.0).abs() > 0.01 {
                return Err(fail(format!(
                    "{name}: t1 of {:.0} ms does not match the two-pool values ({:.0} ms)",
                    tissue.t1 * 1e3,
                    slow * 1e3
                )));
            }
            Ok((name, tissue))
        })
        .collect()
}

#[cfg(test)]
mod fat_tests {
    use super::*;

    #[test]
    fn temperature_shift_and_presets_match_physical_expectations() {
        // At 37 C, HumanAdiposeHamilton6 must match Tissue::fat_hamilton_6peak exactly.
        let legacy = Tissue::fat_hamilton_6peak(3.0);
        let spec_37 = FatModelSpec::new(FatSpectrumPreset::HumanAdiposeHamilton6, 3.0, 37.0);
        let peaks_37 = spec_37.build_peaks().unwrap();
        assert_eq!(peaks_37.len(), 6);
        for (a, b) in legacy.iter().zip(&peaks_37) {
            assert_eq!(a.name, b.name);
            assert!((a.weight - b.weight).abs() < 1e-15);
            assert!((a.shift_ppm - b.shift_ppm).abs() < 1e-15);
            assert!((a.t1 - b.t1).abs() < 1e-15);
            assert!((a.t2 - b.t2).abs() < 1e-15);
            assert!((a.t2star - b.t2star).abs() < 1e-15);
        }

        // Cooling from 37 C to 23 C (open_vet2 room-temp phantom) shifts fat -0.14 ppm further upfield.
        assert!((fat_temperature_shift_ppm(23.0) - (-0.14)).abs() < 1e-12);
        let spec_23 = FatModelSpec::new(FatSpectrumPreset::PeanutOilPhantom6, 3.0, 23.0);
        let peaks_23 = spec_23.build_peaks().unwrap();
        let sum_w: f64 = peaks_23.iter().map(|p| p.weight).sum();
        assert!((sum_w - 1.0).abs() < 1e-12);
        let methylene = peaks_23.iter().find(|p| p.name == "methylene").unwrap();
        assert!((methylene.shift_ppm - (-3.54)).abs() < 1e-12);
        // Peanut oil has >10x stronger diallylic peak than human adipose (0.056 vs 0.004).
        let diallylic_oil = peaks_23.iter().find(|p| p.name == "diallylic").unwrap().weight;
        let diallylic_hum = peaks_37.iter().find(|p| p.name == "diallylic").unwrap().weight;
        assert!(diallylic_oil > 10.0 * diallylic_hum);

        // Per-peak relaxation preserves T2* <= T2 and differentiates methyl vs glycerol.
        let mut spec_rel = FatModelSpec::new(FatSpectrumPreset::HumanLiverHamilton6, 7.0, 37.0);
        spec_rel.per_peak_relaxation = true;
        let peaks_rel = spec_rel.build_peaks().unwrap();
        assert!(peaks_rel.iter().all(|p| p.t2star <= p.t2 + 1e-12 && p.t1 > 0.0));
        let methyl_t1 = peaks_rel.iter().find(|p| p.name == "methyl").unwrap().t1;
        let glyc_t2 = peaks_rel.iter().find(|p| p.name == "glycerol").unwrap().t2;
        let meth_t1 = peaks_rel.iter().find(|p| p.name == "methylene").unwrap().t1;
        let meth_t2 = peaks_rel.iter().find(|p| p.name == "methylene").unwrap().t2;
        assert!(methyl_t1 > 1.3 * meth_t1);
        assert!(glyc_t2 < 0.7 * meth_t2);
    }

    #[test]
    fn fat_model_rejects_adversarial_inputs() {
        let mut bad_temp = FatModelSpec::new(FatSpectrumPreset::SinglePeak, 3.0, 200.0);
        assert!(bad_temp.build_peaks().is_err());
        bad_temp.temperature_c = 37.0;
        bad_temp.field_t = 0.0;
        assert!(bad_temp.build_peaks().is_err());

        let mut bad_t2s = FatModelSpec::new(FatSpectrumPreset::SinglePeak, 3.0, 37.0);
        bad_t2s.t2_s = Some(0.03);
        bad_t2s.t2star_s = Some(0.05);
        assert!(bad_t2s.build_peaks().is_err());

        let mut bad_custom = FatModelSpec::new(FatSpectrumPreset::SinglePeak, 3.0, 37.0);
        bad_custom.custom_peaks = vec![CustomFatPeak {
            name: "a".into(),
            weight: 0.6,
            shift_ppm_at_37c: -3.4,
            t1: None,
            t2: None,
            t2star: None,
        }];
        assert!(bad_custom.build_peaks().is_err());
    }
}
