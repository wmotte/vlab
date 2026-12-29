use super::{PresetOptions, PresetRow, TABLE_FIELD_T, preset_from_rows, sphere_axes};
use crate::{Lineshape, VoxelModel, WaterPool};
use std::f64::consts::PI;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::linalg::dot3;

/// Watson orientation-dispersion quadrature over the unit hemisphere (`kappa >= 0`),
/// reweighting [`sphere_axes`] by `exp(kappa * (u . mean_axis)^2)`.
///
/// - `kappa == 0.0`: uniform isotropic sphere (`ODI = 1`).
/// - Large `kappa`: tightly aligned bundle around `mean_axis` (`ODI -> 0`).
pub fn watson_axes(mean_axis: Vec3, kappa: f64) -> Vec<(Vec3, f64)> {
    let m = mean_axis[0].abs().max(mean_axis[1].abs()).max(mean_axis[2].abs());
    let mu = if m > 0.0 && mean_axis.iter().all(|v| v.is_finite()) {
        let s = [mean_axis[0] / m, mean_axis[1] / m, mean_axis[2] / m];
        let n = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        [s[0] / n, s[1] / n, s[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    };
    let k = kappa.max(0.0);
    if k > 80.0 {
        return vec![(mu, 1.0)];
    }
    let axes = sphere_axes();
    let max_e =
        axes.iter().map(|&(u, _)| k * dot3(u, mu).powi(2)).fold(f64::NEG_INFINITY, f64::max);
    let mut out: Vec<(Vec3, f64)> =
        axes.into_iter().map(|(u, w)| (u, w * (k * dot3(u, mu).powi(2) - max_e).exp())).collect();
    let sum: f64 = out.iter().map(|&(_, w)| w).sum();
    for (_, w) in &mut out {
        *w /= sum.max(1e-30);
    }
    out
}

/// Biophysical blood water pool parameterized by haematocrit `hct in (0, 0.8]`, blood oxygenation
/// `y_oxy in [0, 1]` (e.g. `0.98` arterial, `0.65` venous), field strength `field_t` (T), and
/// CPMG refocusing interval `tau_cpmg_s` (s; e.g. `10e-3`).
///
/// Combines:
/// - Field- and Hct-dependent `T1` (Lu et al. 2004 / Rooney et al. 2007),
/// - Luz-Meiboom deoxyhaemoglobin exchange `R2(Hct, Y, B0, tau_cpmg)` (Silvennoinen 2003 / Uludag 2009),
/// - Susceptibility frequency shift `dchi = Hct * 0.27 ppm * (1 - Y)` (Spees et al. 2001) and
///   intravascular `R2*` broadening.
pub fn blood_pool(
    hct: f64,
    y_oxy: f64,
    field_t: f64,
    tau_cpmg_s: f64,
) -> Result<WaterPool, String> {
    if !(hct.is_finite() && hct > 0.0 && hct <= 0.8) {
        return Err("blood_pool: hct must be in (0, 0.8]".into());
    }
    if !(y_oxy.is_finite() && (0.0..=1.0).contains(&y_oxy)) {
        return Err("blood_pool: y_oxy must be in [0, 1]".into());
    }
    if !(field_t.is_finite() && field_t > 0.0 && tau_cpmg_s.is_finite() && tau_cpmg_s > 0.0) {
        return Err("blood_pool: field_t and tau_cpmg_s must be finite and > 0".into());
    }
    // T1_blood(B0, Hct): ~1.65 s at 3T, ~2.15 s at 7T for Hct=0.44 (Rooney 2007 / Grgac 2013).
    let r1_plasma = 0.26 / (field_t / 3.0).powf(0.25);
    let r1_rbc = 0.96 / (field_t / 3.0).powf(0.30);
    let r1 = (1.0 - hct) * r1_plasma + hct * r1_rbc;
    // Luz-Meiboom R2_blood = R2_0 + Hct*(1-Hct)*(Delta omega)^2 * tau_ex * (1 - 2*tau_ex/tau_cpmg * tanh(tau_cpmg/(2*tau_ex)))
    // Spees et al. (2001): Delta chi_do = 0.264 ppm (cgs) = 4*pi*0.264 = 3.3175 ppm (SI).
    // With spherical Lorentz factor 1/3 for RBC-plasma shift: (1/3)*Delta chi_do,SI = 1.106 ppm.
    const CHI_DO_SI_PPM: f64 = 4.0 * PI * 0.264;
    const TAU_EX_S: f64 = 3.0e-3; // RBC-plasma water exchange time ~ 3 ms
    let r2_0 = 4.0 + 12.0 * hct * (field_t / 3.0).powf(0.35);
    let d_omega = (1.0 / 3.0)
        * 2.0
        * PI
        * vlab_primitives::GAMMA_HZ_PER_T
        * field_t
        * 1e-6
        * CHI_DO_SI_PPM
        * (1.0 - y_oxy);
    let u = tau_cpmg_s / (2.0 * TAU_EX_S);
    let lm_factor = 1.0 - u.tanh() / u;
    let r2_ex = hct * (1.0 - hct) * d_omega * d_omega * TAU_EX_S * lm_factor;
    let r2 = r2_0 + r2_ex;
    let r2_prime = (2.0 / 3.0) * hct * (1.0 - hct) * d_omega.abs();
    let r2star = r2 + r2_prime;
    // Bulk susceptibility shift relative to fully oxygenated blood (Hz).
    let freq_offset_hz = (1.0 / 3.0)
        * vlab_primitives::GAMMA_HZ_PER_T
        * field_t
        * 1e-6
        * hct
        * CHI_DO_SI_PPM
        * (1.0 - y_oxy);
    Ok(WaterPool {
        name: "blood".into(),
        fraction: 1.0,
        t1: 1.0 / r1,
        t2: 1.0 / r2,
        t2star: 1.0 / r2star,
        freq_offset_hz,
        diffusion: WaterPool::iso_diffusion(1.7),
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    })
}

/// Ballistic sphere-distributed capillary IVIM model (16 icosahedral directions via
/// [`sphere_axes`]): distinguishes bipolar (uncompensated, `M1 != 0 -> sinc(2 pi |M1| v)` decay)
/// from flow-compensated (`M1 == 0 -> no ballistic perfusion loss`) diffusion waveforms!
pub fn ivim_ballistic_model(
    f_perf: f64,
    v_cap_m_s: f64,
    d_tissue_um2_ms: f64,
    t1: f64,
    t2: f64,
) -> Result<VoxelModel, String> {
    if !(f_perf.is_finite() && f_perf > 0.0 && f_perf < 0.5) {
        return Err("ivim_ballistic_model: f_perf must lie in (0, 0.5)".into());
    }
    if !(v_cap_m_s.is_finite()
        && v_cap_m_s >= 0.0
        && d_tissue_um2_ms.is_finite()
        && d_tissue_um2_ms >= 0.0)
    {
        return Err(
            "ivim_ballistic_model: v_cap_m_s and d_tissue_um2_ms must be finite and >= 0".into()
        );
    }
    let axes = sphere_axes();
    let mut water = Vec::with_capacity(1 + axes.len());
    water.push(WaterPool {
        name: "tissue".into(),
        fraction: 1.0 - f_perf,
        t1,
        t2,
        t2star: t2,
        freq_offset_hz: 0.0,
        diffusion: WaterPool::iso_diffusion(d_tissue_um2_ms),
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    });
    for (k, (u, w)) in axes.into_iter().enumerate() {
        water.push(WaterPool {
            name: format!("cap_{k}"),
            fraction: f_perf * w,
            t1,
            t2,
            t2star: t2,
            freq_offset_hz: 0.0,
            diffusion: WaterPool::iso_diffusion(1.7),
            velocity: [u[0] * v_cap_m_s, u[1] * v_cap_m_s, u[2] * v_cap_m_s],
            inflow_rate: 0.0,
            restriction: None,
        });
    }
    let model = VoxelModel {
        name: "ivim_ballistic".into(),
        m0: 1.0,
        water,
        bound: Vec::new(),
        water_exchange: Vec::new(),
        bound_exchange: Vec::new(),
    };
    model.validate()?;
    Ok(model)
}

/// Buxton (1998) standard kinetic ASL arterial blood longitudinal magnetization `M_z,art(t) / M0`
/// for a label bolus of duration `bolus_s`, arterial transit time `att_s`, blood `T1_blood` (s),
/// and labeling efficiency `alpha in [0, 1]` (e.g. `0.85` for pCASL).
pub fn asl_blood_magnetization(
    t_s: f64,
    bolus_s: f64,
    att_s: f64,
    t1_blood_s: f64,
    alpha: f64,
) -> f64 {
    if t_s < att_s || t_s > att_s + bolus_s || t1_blood_s <= 0.0 {
        return 1.0;
    }
    1.0 - 2.0 * alpha * (-t_s / t1_blood_s).exp()
}

/// Anisotropic white-matter myelin fibre model upgrading `myelin_fibre` with:
/// - axisymmetric anisotropic intra-axonal (`D_par = 1.7`, `D_perp = 0.05 um^2/ms`) and
///   extracellular (`D_par = 1.5`, `D_perp = 0.55 um^2/ms`) diffusion tensors along `opts.axis`,
/// - orientation-dependent extracellular dipolar `R2*(theta) = R2*_0 + 8.0 * sin^4(theta) s^-1`
///   at 7 T (Bender & Klose 2010 / Lee et al. 2011),
/// - cylindrical myelin-bilayer Super-Lorentzian bound pool (`fiber_axis: Some(opts.axis)`)
///   and optional dipolar order reservoir (`dipolar`) for ihMT.
pub fn myelin_fibre_anisotropic(
    rows: &[PresetRow],
    opts: PresetOptions,
    dipolar: Option<vlab_primitives::mt::DipolarOrder>,
) -> Result<VoxelModel, String> {
    let mut model = preset_from_rows(rows, "myelin_fibre", opts)?;
    model.name = "myelin_fibre_anisotropic".into();
    let ax = opts.axis;
    let n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let u = if n > 0.0 { [ax[0] / n, ax[1] / n, ax[2] / n] } else { [0.0, 0.0, 1.0] };
    let sin2 = (1.0 - u[2] * u[2]).max(0.0);
    let extra_r2p = 8.0 * (opts.field_t / TABLE_FIELD_T).powi(2) * sin2 * sin2;
    for wp in &mut model.water {
        if wp.name == "axon_water" {
            wp.diffusion = WaterPool::aniso_diffusion(1.7, 0.05, u);
        } else if wp.name == "outer_water" {
            wp.diffusion = WaterPool::aniso_diffusion(1.5, 0.55, u);
            let r2s = 1.0 / wp.t2star + extra_r2p;
            wp.t2star = (1.0 / r2s).min(wp.t2);
        }
    }
    if let Some(bp) = model.bound.first_mut() {
        bp.fiber_axis = Some(u);
        bp.dipolar = dipolar;
    }
    model.validate()?;
    Ok(model)
}

/// FCD IIb cortical lesion multi-compartment model coupling measured histopathological
/// signatures:
/// 1. Iron depletion (`19 vs 30.1 mg/kg`, Lorio et al. 2021 `10.1016/j.neuroimage.2021.118102`)
///    reducing `R2*` by `0.319 s^-1 / (mg/kg)` at 7 T (Yao 2009),
/// 2. Intracortical myelin loss (`myelin_scale in [0, 1]`, Reeves 2016 `10.1111/bpa.12298`),
///    coupled to both myelin water and the macromolecular MT bound pool (`pool_ratio`).
pub fn fcd_iib_lesion_model(
    rows: &[PresetRow],
    field_t: f64,
    iron_ratio: f64,
    myelin_scale: f64,
) -> Result<VoxelModel, String> {
    fcd_iib_lesion_model_full(rows, field_t, iron_ratio, myelin_scale, 1.0)
}

/// Full FCD IIb cortical lesion model coupling iron depletion, myelin loss (water + MT bound
/// pool), and optional dysmorphic / balloon-cell soma enlargement (`soma_scale >= 1.0`, e.g.
/// `1.5-2.0` -> adds a restricted spherical soma compartment with radius `6 um * soma_scale`).
pub fn fcd_iib_lesion_model_full(
    rows: &[PresetRow],
    field_t: f64,
    iron_ratio: f64,
    myelin_scale: f64,
    soma_scale: f64,
) -> Result<VoxelModel, String> {
    if !(iron_ratio.is_finite() && (0.0..=2.0).contains(&iron_ratio)) {
        return Err("fcd_iib_lesion_model: iron_ratio must lie in [0, 2]".into());
    }
    if !(myelin_scale.is_finite() && (0.0..=2.0).contains(&myelin_scale)) {
        return Err("fcd_iib_lesion_model: myelin_scale must lie in [0, 2]".into());
    }
    if !(soma_scale.is_finite() && (0.5..=4.0).contains(&soma_scale)) {
        return Err("fcd_iib_lesion_model: soma_scale must lie in [0.5, 4.0]".into());
    }
    let mut model = preset_from_rows(
        rows,
        "gm_myelin",
        PresetOptions {
            field_t,
            target_scale: myelin_scale,
            lineshape: Lineshape::SuperLorentz,
            ..Default::default()
        },
    )?;
    model.name = "fcd_iib_cortex".into();
    // Couple intracortical myelin loss directly to the macromolecular MT bound pool:
    // ~50% of cortical MT pool tracks myelin lipids while ~50% is non-myelin cellular protein.
    let bound_scale = (0.5 + 0.5 * myelin_scale).clamp(0.1, 2.0);
    for bp in &mut model.bound {
        bp.pool_ratio *= bound_scale;
    }
    // Cortex baseline iron 30.1 mg/kg; FCD IIb iron depletion delta_Fe = (iron_ratio - 1) * 30.1.
    let delta_iron_mg_kg = (iron_ratio - 1.0) * 30.1;
    let delta_r2star = 0.319 * (field_t / 7.0) * delta_iron_mg_kg;
    for wp in &mut model.water {
        let r2s_new = (1.0 / wp.t2star + delta_r2star).max(1.0 / wp.t2);
        wp.t2star = (1.0 / r2s_new).min(wp.t2);
    }
    // When soma_scale != 1.0, carve out a restricted spherical soma compartment (dysmorphic /
    // balloon cells, radius 6 um * soma_scale) from the dominant tissue water pool.
    if (soma_scale - 1.0).abs() > 1e-9
        && let Some(dom_idx) = model
            .water
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.fraction.total_cmp(&b.1.fraction))
            .map(|(i, _)| i)
    {
        let f_soma = (0.12 * soma_scale.sqrt()).min(0.45 * model.water[dom_idx].fraction);
        if f_soma > 1e-4 {
            let mut soma = model.water[dom_idx].clone();
            model.water[dom_idx].fraction -= f_soma;
            soma.name = "dysmorphic_soma".into();
            soma.fraction = f_soma;
            soma.diffusion = WaterPool::iso_diffusion(2.0);
            soma.restriction = Some(crate::Restriction {
                shape: crate::Shape::Sphere,
                radius: 6.0e-6 * soma_scale,
                diffusivity: 2.0e-9,
                axis: [0.0, 0.0, 1.0],
            });
            model.water.push(soma);
        }
    }
    model.validate()?;
    Ok(model)
}
