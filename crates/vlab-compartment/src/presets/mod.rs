mod biophysics;
mod microstructure;
mod myelin;
mod physiology;

pub use biophysics::{
    asl_blood_magnetization, blood_pool, fcd_iib_lesion_model, ivim_ballistic_model,
    myelin_fibre_anisotropic, watson_axes,
};

use super::*;

/// Metadata row from `data/compartments.csv`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetRow {
    pub preset: String,
    pub compartment: String,
    pub kind: String,
    pub parameter: String,
    pub value: f64,
    pub low: Option<f64>,
    pub high: Option<f64>,
    pub unit: String,
    pub evidence: String,
    pub source: String,
    pub note: String,
}

/// Options that instantiate a preset from `data/compartments.csv`.
#[derive(Clone, Copy, Debug)]
pub struct PresetOptions {
    pub lineshape: Lineshape,
    /// Preferred vessel or fibre axis for anisotropic compartments (e.g. perivascular space).
    pub axis: Vec3,
    /// Optional cardiac phase in `[0, 1)` (`0.0` = systole peak, `0.5` = diastole trough).
    pub cardiac_phase: Option<f64>,
    /// Optional respiratory phase in `[0, 1)` (`0.0` = peak, `0.5` = trough).
    pub resp_phase: Option<f64>,
    /// Optional scale factor on the primary biological target parameter (e.g. 1.5 for +50% kw
    /// in BBB, +50% mobility in glymphatics, +50% myelin exchange in myelin_mt and myelin_fibre, +50% glutamate in
    /// cest_gm and cest_wm, a 1.5 times wider cell body in micro_gm, a 1.5 times larger share
    /// of the crossing bundle in micro_wm, or fat fraction scaling in water_fat).
    pub target_scale: f64,
    /// Main magnetic field B0 in tesla (default 7.0 T). Every frequency offset of the table grows
    /// with it, whether given in ppm or in Hz at 7 T. Relaxation keeps its values of 7 T.
    pub field_t: f64,
    /// Optional explicit override for bound-pool T2b in seconds (must be >= 1 us).
    pub t2b_s: Option<f64>,
    /// Optional intracellular/tissue pH in `[4.0, 9.0]` for CEST presets: scales base-catalyzed
    /// labile proton exchange rates (amide, glutamate, amine/creatine) by `10^(pH - 7.0)`.
    /// Aliphatic rNOE cross-relaxation is pH-independent and untouched.
    pub ph: Option<f64>,
    /// Optional tissue temperature in Celsius (default `None` = 37 C) for Arrhenius CEST exchange
    /// kinetics scaling (`Ea ~ 50 kJ/mol`).
    pub temperature_c: Option<f64>,
}

impl Default for PresetOptions {
    fn default() -> Self {
        PresetOptions {
            lineshape: Lineshape::Lorentz,
            axis: [0.0, 0.0, 1.0],
            cardiac_phase: None,
            resp_phase: None,
            target_scale: 1.0,
            field_t: TABLE_FIELD_T,
            t2b_s: None,
            ph: None,
            temperature_c: None,
        }
    }
}

/// Field in tesla at which the values of the table were measured.
pub const TABLE_FIELD_T: f64 = 7.0;

/// Reference field strength (tesla) at which a built-in compartment preset's relaxation times
/// were calibrated, or `None` if unknown.
pub fn preset_reference_field_t(preset_name: &str) -> Option<f64> {
    match preset_name {
        "glymphatic" | "bbb_gm" | "bbb_wm" | "myelin_mt" | "myelin_fibre" | "myelin_fibre_asym"
        | "gm_myelin" | "gm_mt" | "cest_gm" | "cest_wm" | "cest_7t_gm" | "cest_7t_wm"
        | "micro_gm" | "micro_wm" | "nexi_gm" | "nexi_hetero_gm" | "nexi_lognormal_gm"
        | "sandix_gm" | "sandix_ex_gm" | "fat_6peak" | "water_fat" => Some(TABLE_FIELD_T),
        _ => None,
    }
}

/// Optional validation/regime warning for legacy presets superseded in broader B1 regimes.
pub fn preset_regime_warning(preset_name: &str) -> Option<&'static str> {
    match preset_name {
        "cest_gm" | "cest_wm" => Some(
            "legacy low-B1 (<= 1.4 uT) Lorentzian CEST preset; yields inverted GluCEST asymmetry \
             at 3.6 uT — prefer cest_7t_gm / cest_7t_wm with --lineshape super-lorentz for \
             multi-B1 or high-power saturation",
        ),
        _ => None,
    }
}

/// Frequency of one part per million at the field of this laboratory, 7 T.
pub const HZ_PER_PPM: f64 = vlab_primitives::GAMMA_HZ_PER_T * 7.0 * 1e-6;

/// Sixteen axes with weights that stand in for every direction at once: the six axes through the
/// corners of an icosahedron and the ten through the centres of its faces. A sum over them equals
/// the average over the sphere for every polynomial up to degree nine, so a signal that falls as
/// `exp(-b D cos^2)` is averaged exactly up to the fourth power of `b D`.
pub fn sphere_axes() -> Vec<(Vec3, f64)> {
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let corners = [
        [0.0, 1.0, phi],
        [0.0, 1.0, -phi],
        [1.0, phi, 0.0],
        [1.0, -phi, 0.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, 1.0],
    ];
    let inv = 1.0 / phi;
    let faces = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [inv, 0.0, phi],
        [inv, 0.0, -phi],
        [phi, inv, 0.0],
        [phi, -inv, 0.0],
        [0.0, phi, inv],
        [0.0, phi, -inv],
    ];
    let unit = |v: Vec3| {
        let n = dot3(v, v).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let mut out = Vec::with_capacity(16);
    out.extend(corners.into_iter().map(|v| (unit(v), 5.0 / 84.0)));
    out.extend(faces.into_iter().map(|v| (unit(v), 9.0 / 140.0)));
    out
}

/// 192 antipodal-hemisphere quadrature axes (`8` positive 16-point Gauss-Legendre elevation
/// nodes × `24` equispaced azimuths in `[0, 2*pi)`). Exact to degree 31 along `z` (and within
/// `< 0.0003` RMS in any 3D gradient direction for cortical `nexi_gm` even at `b = 12.5 ms/um^2`),
/// while collapsing to just 8 unique `2 x 2` components on 1D `z`-gradients via part deduplication.
pub fn sphere_axes_fine() -> Vec<(Vec3, f64)> {
    const GL8_Z_W: [(f64, f64); 8] = [
        (0.095_012_509_837_637_44, 0.189_450_610_455_068_6),
        (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
        (0.458_016_777_657_227_37, 0.169_156_519_395_002_62),
        (0.617_876_244_402_643_8, 0.149_595_988_816_576_65),
        (0.755_404_408_355_003_1, 0.124_628_971_255_533_95),
        (0.865_631_202_387_831_6, 0.095_158_511_682_493),
        (0.944_575_023_073_232_6, 0.062_253_523_938_647_61),
        (0.989_400_934_991_649_9, 0.027_152_459_411_754_05),
    ];
    const N_PHI: usize = 24;
    let dphi = std::f64::consts::TAU / N_PHI as f64;
    let mut out = Vec::with_capacity(GL8_Z_W.len() * N_PHI);
    for (z, wz) in GL8_Z_W {
        let r = (1.0 - z * z).max(0.0).sqrt();
        let w = wz / N_PHI as f64;
        for j in 0..N_PHI {
            let phi = (j as f64 + 0.5) * dphi;
            let (s, c) = phi.sin_cos();
            out.push(([r * c, r * s, z], w));
        }
    }
    out
}

pub fn load_preset_rows(csv_path: &Path) -> Result<Vec<PresetRow>, String> {
    let fail = |e: String| format!("{}: {e}", csv_path.display());
    let mut reader = csv::Reader::from_path(csv_path).map_err(|e| fail(e.to_string()))?;
    let mut rows = Vec::new();
    for row in reader.deserialize::<PresetRow>() {
        let r = row.map_err(|e| fail(e.to_string()))?;
        if !["measured", "derived", "assumed"].contains(&r.evidence.as_str()) {
            return Err(fail(format!(
                "{} {} {}: invalid evidence '{}'",
                r.preset, r.compartment, r.parameter, r.evidence
            )));
        }
        if r.source.is_empty() {
            return Err(fail(format!(
                "{} {} {}: missing source",
                r.preset, r.compartment, r.parameter
            )));
        }
        if !r.value.is_finite() {
            return Err(fail(format!(
                "{} {} {}: value is not finite",
                r.preset, r.compartment, r.parameter
            )));
        }
        rows.push(r);
    }
    Ok(rows)
}

pub fn list_presets(csv_path: &Path) -> Result<Vec<String>, String> {
    let rows = load_preset_rows(csv_path)?;
    let mut names = BTreeSet::new();
    for r in rows {
        names.insert(r.preset);
    }
    Ok(names.into_iter().collect())
}

/// Mean frequency of the water in the myelin sheath and in the axon of a hollow cylinder, against
/// the water far outside it (Wharton & Bowtell 2012, Table 1, averaged over each cross section).
/// `along` is the squared cosine of the angle between fibre and main field. The susceptibilities
/// and the shift are in Hz, so already multiplied by the resonance frequency. Around the cylinder
/// the field averages to zero.
pub fn fibre_frequencies(g: f64, along: f64, iso: f64, aniso: f64, shift: f64) -> [f64; 2] {
    let across = 1.0 - along;
    let wall = -g.ln(); // ln(outer / inner)
    let mean_log = 0.5 - g * g * wall / (1.0 - g * g); // mean of ln(outer / r) over the sheath
    let sheath = shift
        + 0.5 * iso * (along - 1.0 / 3.0)
        + aniso * (across * (0.75 * mean_log - 5.0 / 12.0) - along / 6.0);
    // The terms with cos(2 phi) vanish around the circle.
    [sheath, 0.75 * aniso * across * wall]
}

/// Three-point Chebyshev-Gauss azimuthal frequency distribution inside the myelin sheath of a
/// hollow cylinder (Wharton & Bowtell 2012, Table 1), plus the uniform intra-axonal shift.
///
/// The `cos(2 phi)` dipolar term inside `r in [g, 1]` has area-weighted amplitude
/// `across * (-0.5 * iso * mean_u - 0.125 * aniso * (1 + mean_u))`, where
/// `mean_u = 2 * g^2 * ln(1/g) / (1 - g^2)`. Evaluating `cos(2 phi)` at `{-sqrt(3)/2, 0, +sqrt(3)/2}`
/// with equal weights `1/3` integrates all moments of `cos(2 phi)` exactly up to degree 5, and
/// its arithmetic mean equals `fibre_frequencies(...)[0]`.
pub fn fibre_sheath_bins(g: f64, along: f64, iso: f64, aniso: f64, shift: f64) -> ([f64; 3], f64) {
    let [sheath, axon] = fibre_frequencies(g, along, iso, aniso, shift);
    let across = 1.0 - along;
    let wall = -g.ln();
    let mean_u = 2.0 * g * g * wall / (1.0 - g * g);
    let az_amp = across * (-0.5 * iso * mean_u - 0.125 * aniso * (1.0 + mean_u));
    let spread = 0.5 * 3.0_f64.sqrt() * az_amp;
    ([sheath - spread, sheath, sheath + spread], axon)
}

/// Builds a `VoxelModel` for a named preset from `data/compartments.csv`.
pub fn load_preset(
    csv_path: &Path,
    preset_name: &str,
    opts: PresetOptions,
) -> Result<VoxelModel, String> {
    let rows = load_preset_rows(csv_path)?;
    if !rows.iter().any(|r| r.preset == preset_name) {
        return Err(format!("unknown preset '{preset_name}' in {}", csv_path.display()));
    }
    preset_from_rows(&rows, preset_name, opts)
}

/// Build a model from a draw of the preset parameters, in the original table units.
pub fn preset_from_rows(
    rows: &[PresetRow],
    preset_name: &str,
    opts: PresetOptions,
) -> Result<VoxelModel, String> {
    if !(opts.field_t.is_finite() && opts.field_t > 0.0) {
        return Err("the field must be a positive number of tesla".into());
    }
    if !(opts.target_scale.is_finite() && opts.target_scale >= 0.0) {
        return Err(format!("preset '{preset_name}': target_scale must be finite and >= 0"));
    }
    if preset_name == "fat_6peak" && opts.target_scale != 1.0 {
        return Err("preset 'fat_6peak' has nothing to scale; use 'water_fat'".into());
    }
    if let Some(t2b) = opts.t2b_s
        && !(t2b.is_finite() && t2b >= vlab_primitives::mt::SHORTEST_T2_BOUND)
    {
        return Err("bound-pool T2b override must be finite and >= 1 us".into());
    }
    let phases = [opts.cardiac_phase, opts.resp_phase];
    if phases.iter().flatten().any(|p| !(0.0..1.0).contains(p)) {
        return Err("a cardiac or respiratory phase lies in [0, 1)".into());
    }
    let has_cardiac = matches!(preset_name, "glymphatic" | "bbb_gm" | "bbb_wm");
    if opts.cardiac_phase.is_some() && !has_cardiac {
        return Err(format!("preset '{preset_name}' has no cardiac phase"));
    }
    if opts.resp_phase.is_some() && preset_name != "glymphatic" {
        return Err(format!("preset '{preset_name}' has no respiratory phase"));
    }
    let is_cest = matches!(preset_name, "cest_gm" | "cest_wm" | "cest_7t_gm" | "cest_7t_wm");
    let ph_scale = match opts.ph {
        Some(ph) => {
            if !is_cest {
                return Err(format!("preset '{preset_name}' does not support --ph"));
            }
            if !(ph.is_finite() && (4.0..=9.0).contains(&ph)) {
                return Err(format!("pH ({ph}) must be finite and within [4.0, 9.0]"));
            }
            10.0_f64.powf(ph - 7.0)
        }
        None => 1.0,
    };
    let is_fat = matches!(preset_name, "fat_6peak" | "water_fat");
    let temp_scale = match opts.temperature_c {
        Some(tc) => {
            if !is_cest && !is_fat {
                return Err(format!("preset '{preset_name}' does not support temperature_c"));
            }
            if !(tc.is_finite() && (0.0..=50.0).contains(&tc)) {
                return Err(format!("temperature_c ({tc}) must be finite and within [0, 50] C"));
            }
            if is_cest {
                const EA_KJ_MOL: f64 = 50.0;
                const R_KJ_MOL_K: f64 = 8.314_462_618e-3;
                const T0_K: f64 = 310.15;
                let t_k = tc + 273.15;
                ((EA_KJ_MOL / R_KJ_MOL_K) * (1.0 / T0_K - 1.0 / t_k)).exp()
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    let mut map = BTreeMap::new();
    for r in rows.iter().filter(|r| r.preset == preset_name) {
        map.insert((r.compartment.as_str(), r.parameter.as_str()), (r.value, r.unit.as_str()));
    }
    let axis = {
        if !opts.axis.iter().all(|v| v.is_finite()) {
            return Err("the axis components must be finite".into());
        }
        let m = opts.axis[0].abs().max(opts.axis[1].abs()).max(opts.axis[2].abs());
        if m > 0.0 {
            let s = [opts.axis[0] / m, opts.axis[1] / m, opts.axis[2] / m];
            let n = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            [s[0] / n, s[1] / n, s[2] / n]
        } else {
            [0.0, 0.0, 1.0]
        }
    };
    let ctx = PresetCtx { preset_name, opts, ph_scale, temp_scale, axis, rows, map };
    let model = match preset_name {
        "glymphatic" => physiology::glymphatic(&ctx)?,
        "bbb_gm" | "bbb_wm" => physiology::blood_brain_barrier(&ctx)?,
        "cest_gm" | "cest_wm" | "cest_7t_gm" | "cest_7t_wm" => physiology::cest(&ctx)?,
        "fat_6peak" | "water_fat" => physiology::fat(&ctx)?,
        "myelin_mt" => myelin::myelin_mt(&ctx)?,
        "myelin_fibre" => myelin::myelin_fibre(&ctx)?,
        "myelin_fibre_asym" => myelin::myelin_fibre_asym(&ctx)?,
        "gm_myelin" => myelin::gm_myelin(&ctx)?,
        "gm_mt" => myelin::gm_mt(&ctx)?,
        "micro_gm" => microstructure::micro_gm(&ctx)?,
        "nexi_gm" | "sandix_gm" => microstructure::exchange_gm(&ctx)?,
        "sandix_ex_gm" => microstructure::permeable_soma_gm(&ctx)?,
        "nexi_hetero_gm" => microstructure::nexi_hetero_gm(&ctx)?,
        "nexi_lognormal_gm" => microstructure::nexi_lognormal_gm(&ctx)?,
        "micro_wm" => microstructure::micro_wm(&ctx)?,
        other => return Err(format!("preset '{other}' has no builder")),
    };
    model.validate()?;
    Ok(model)
}

pub(super) struct PresetCtx<'a> {
    pub(super) preset_name: &'a str,
    pub(super) opts: PresetOptions,
    pub(super) ph_scale: f64,
    pub(super) temp_scale: f64,
    pub(super) axis: Vec3,
    pub(super) rows: &'a [PresetRow],
    pub(super) map: BTreeMap<(&'a str, &'a str), (f64, &'a str)>,
}

/// Relaxation times that several pools share, in seconds.
#[derive(Clone, Copy)]
pub(super) struct Relaxation {
    t1: f64,
    t2: f64,
    t2star: f64,
}

impl Relaxation {
    /// Water at rest on resonance.
    pub(super) fn pool(
        self,
        name: String,
        fraction: f64,
        diffusion: [[f64; 3]; 3],
        restriction: Option<Restriction>,
    ) -> WaterPool {
        let Self { t1, t2, t2star } = self;
        WaterPool {
            name,
            fraction,
            t1,
            t2,
            t2star,
            freq_offset_hz: 0.0,
            diffusion,
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction,
        }
    }
}

/// Exchange of the only bound pool with one of the waters.
fn bound_link(water: usize, rate_bound_to_water: f64) -> BoundExchange {
    BoundExchange { bound: 0, water, rate_bound_to_water }
}

impl PresetCtx<'_> {
    pub(super) fn get(&self, comp: &str, param: &str) -> Result<f64, String> {
        let (v, u) = self
            .map
            .get(&(comp, param))
            .ok_or_else(|| format!("preset '{}': missing {comp}.{param}", self.preset_name))?;
        let scale = match *u {
            "ms" => 1e-3,
            "mm/s" => 1e-3,
            "1/s" | "fraction" | "um2/ms" | "deg" | "dimensionless" => 1.0,
            // A shift by susceptibility, measured at the field of the table.
            "Hz" => self.opts.field_t / TABLE_FIELD_T,
            "um" => 1e-6,
            "ppm" => vlab_primitives::GAMMA_HZ_PER_T * self.opts.field_t * 1e-6,
            other => return Err(format!("unknown unit '{other}' for {comp}.{param}")),
        };
        Ok(*v * scale)
    }

    /// Relaxation times of one row of the table.
    pub(super) fn relaxation(&self, comp: &str) -> Result<Relaxation, String> {
        let [t1, t2, t2star] = ["t1", "t2", "t2star"].map(|p| self.get(comp, p));
        Ok(Relaxation { t1: t1?, t2: t2?, t2star: t2star? })
    }

    /// Water that moves freely, with the values that the table has for `from`.
    pub(super) fn water(
        &self,
        name: &str,
        from: &str,
        fraction: f64,
        freq_offset_hz: f64,
    ) -> Result<WaterPool, String> {
        let diffusion = WaterPool::iso_diffusion(self.get(from, "d_iso")?);
        let pool = self.relaxation(from)?.pool(name.into(), fraction, diffusion, None);
        Ok(WaterPool { freq_offset_hz, ..pool })
    }

    pub(super) fn macromolecules(
        &self,
        pool_ratio: f64,
        freq_offset_hz: f64,
    ) -> Result<BoundPool, String> {
        Ok(BoundPool {
            name: "macromolecules".into(),
            pool_ratio,
            r1: self.get("macromolecules", "r1_bound")?,
            t2: self.t2b_for(self.get("macromolecules", "t2_bound")?),
            lineshape: self.opts.lineshape,
            freq_offset_hz,
            ..BoundPool::default()
        })
    }

    pub(super) fn t2b_for(&self, raw_lorentz: f64) -> f64 {
        if let Some(t2b) = self.opts.t2b_s {
            return t2b;
        }
        match self.opts.lineshape {
            Lineshape::Lorentz => raw_lorentz,
            Lineshape::SuperLorentz | Lineshape::GeneralizedBloch => {
                vlab_primitives::mt::DEFAULT_SUPER_LORENTZ_T2B_S
            }
        }
    }
}

#[cfg(test)]
mod preset_upgrade_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn nexi_lognormal_and_room_temp_fat_and_cest_regime_warnings_work() {
        let csv = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/compartments.csv");

        // 1. nexi_lognormal_gm loads cleanly, normalizes fractions to 1.0, and scales exchange
        //    with target_scale (0 = closed walls).
        let open = load_preset(&csv, "nexi_lognormal_gm", PresetOptions::default()).unwrap();
        let closed = load_preset(
            &csv,
            "nexi_lognormal_gm",
            PresetOptions { target_scale: 0.0, ..PresetOptions::default() },
        )
        .unwrap();
        let sum_f: f64 = open.water.iter().map(|w| w.fraction).sum();
        assert!((sum_f - 1.0).abs() < 1e-12, "water fractions sum {sum_f}");
        assert_eq!(open.water.len(), 192 * 5 * 2);
        assert_eq!(open.water_exchange.len(), 192 * 5);
        assert!(closed.water_exchange.is_empty());
        assert_eq!(preset_reference_field_t("nexi_lognormal_gm"), Some(TABLE_FIELD_T));

        // 2. Room-temperature (23 C) water_fat shifts methylene peak by -0.14 ppm relative to 37 C.
        let wf_37 = load_preset(
            &csv,
            "water_fat",
            PresetOptions { field_t: 3.0, temperature_c: Some(37.0), ..PresetOptions::default() },
        )
        .unwrap();
        let wf_23 = load_preset(
            &csv,
            "water_fat",
            PresetOptions { field_t: 3.0, temperature_c: Some(23.0), ..PresetOptions::default() },
        )
        .unwrap();
        let f37 = wf_37.water.iter().find(|w| w.name == "fat_methylene").unwrap().freq_offset_hz;
        let f23 = wf_23.water.iter().find(|w| w.name == "fat_methylene").unwrap().freq_offset_hz;
        let expected_df = -0.14 * 1e-6 * vlab_primitives::GAMMA_HZ_PER_T * 3.0;
        assert!((f23 - f37 - expected_df).abs() < 1e-6, "df = {} vs {expected_df}", f23 - f37);

        // 3. Legacy low-B1 CEST presets expose regime warning; new multi-B1 presets do not.
        assert!(preset_regime_warning("cest_gm").is_some());
        assert!(preset_regime_warning("cest_wm").is_some());
        assert!(preset_regime_warning("cest_7t_gm").is_none());
        assert!(preset_regime_warning("cest_7t_wm").is_none());
    }
}
