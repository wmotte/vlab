use super::*;

/// Cortex as three kinds of space: thin neurites that point every way, round cell
/// bodies with walls, and the space between the cells.
pub(super) fn micro_gm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let tissue = ctx.relaxation("tissue")?;
    let f_neurite = get("neurites", "fraction")?;
    let d_neurite = get("neurites", "d_par")?;
    let mut water = Vec::new();
    for (i, (u, weight)) in sphere_axes().into_iter().enumerate() {
        water.push(tissue.pool(
            format!("neurite_{:02}", i + 1),
            f_neurite * weight,
            WaterPool::aniso_diffusion(d_neurite, 0.0, u),
            None,
        ));
    }
    water.push(tissue.pool(
        "soma".into(),
        get("soma", "fraction")?,
        [[0.0; 3]; 3],
        Some(Restriction {
            shape: Shape::Sphere,
            radius: get("soma", "radius")? * opts.target_scale,
            diffusivity: get("soma", "d_in")? * 1e-9,
            axis: z_axis(),
        }),
    ));
    water.push(tissue.pool(
        "extracellular".into(),
        get("extracellular", "fraction")?,
        WaterPool::iso_diffusion(get("extracellular", "d_iso")?),
        None,
    ));
    Ok(VoxelModel {
        name: "micro_gm".into(),
        m0: 0.81,
        water,
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    })
}

/// Isotropic cortical grey matter with neurite <-> extracellular membrane exchange:
/// - `nexi_gm` (Jelescu 2022 / Uhl 2024): sticks + extracellular space + exchange `t_ex`,
///   integrated over finite gradient pulses (SMEX, Olesen 2022).
/// - `sandix_gm` (Olesen 2022): adds an impermeable spherical soma compartment.
///
/// `--target-scale` scales the exchange rate `1 / t_ex` (0 disables exchange).
pub(super) fn exchange_gm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { preset_name, opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let tissue = ctx.relaxation("tissue")?;
    let f_neurite = get("neurites", "fraction")?;
    let d_neurite = get("neurites", "d_par")?;
    let f_extra = get("extracellular", "fraction")?;
    let d_extra = get("extracellular", "d_iso")?;
    let t_ex = get("neurite_to_extra", "t_ex")?;
    if !(t_ex.is_finite() && t_ex > 0.0 && f_neurite + f_extra > 0.0) {
        return Err(format!("preset '{preset_name}': t_ex and fractions must be positive"));
    }
    // Local 2-pool pairs per orientation (exact NEXI / SMEX micro-domain model:
    // Jelescu 2022, Olesen 2022, Uhl 2024/2026) on a 192-axis high-order hemisphere rule.
    // Detailed balance: `r_ie + r_ei = 1 / t_ex` and `f_n * r_ie = f_e * r_ei`,
    // so `r_ie = f_e / ((f_n + f_e) * t_ex)`.
    let r_ie = (f_extra / ((f_neurite + f_extra) * t_ex)) * opts.target_scale;
    let axes = sphere_axes_fine();
    let mut water = Vec::with_capacity(axes.len() * 2 + 1);
    let mut water_exchange = Vec::with_capacity(if r_ie > 0.0 { axes.len() } else { 0 });
    let extra_diff = WaterPool::iso_diffusion(d_extra);
    for (i, (u, weight)) in axes.into_iter().enumerate() {
        let n_idx = water.len();
        water.push(tissue.pool(
            format!("neurite_{:03}", i + 1),
            f_neurite * weight,
            WaterPool::aniso_diffusion(d_neurite, 0.0, u),
            None,
        ));
        let e_idx = water.len();
        water.push(tissue.pool(format!("extra_{:03}", i + 1), f_extra * weight, extra_diff, None));
        if r_ie > 0.0 {
            water_exchange.push(WaterExchange { from: n_idx, to: e_idx, rate: r_ie });
        }
    }
    if preset_name == "sandix_gm" {
        water.push(tissue.pool(
            "soma".into(),
            get("soma", "fraction")?,
            [[0.0; 3]; 3],
            Some(Restriction {
                shape: Shape::Sphere,
                radius: get("soma", "radius")?,
                diffusivity: get("soma", "d_in")? * 1e-9,
                axis: z_axis(),
            }),
        ));
    }
    Ok(VoxelModel {
        name: preset_name.into(),
        m0: 0.81,
        water,
        bound: vec![],
        water_exchange,
        bound_exchange: vec![],
    })
}

/// Three-compartment permeable cortical grey matter: local 3-pool micro-domains
/// `(neurite, extracellular, permeable spherical soma)` per Gauss-Legendre direction,
/// with fast neurite <-> ECS exchange and slower soma <-> ECS exchange.
///
/// `--target-scale` scales both membrane exchange rates proportionally (0 = closed walls).
pub(super) fn permeable_soma_gm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let tissue = ctx.relaxation("tissue")?;
    let f_neurite = get("neurites", "fraction")?;
    let d_neurite = get("neurites", "d_par")?;
    let f_soma = get("soma", "fraction")?;
    let r_soma = get("soma", "radius")?;
    let d_soma = get("soma", "d_in")? * 1e-9;
    let f_extra = get("extracellular", "fraction")?;
    let d_extra = get("extracellular", "d_iso")?;
    let t_ex_n = get("neurite_to_extra", "t_ex")?;
    let t_ex_s = get("soma_to_extra", "t_ex")?;
    if !(t_ex_n.is_finite()
        && t_ex_n > 0.0
        && t_ex_s.is_finite()
        && t_ex_s > 0.0
        && f_neurite > 0.0
        && f_soma > 0.0
        && f_extra > 0.0)
    {
        return Err("preset 'sandix_ex_gm': fractions and exchange times must be positive".into());
    }
    let r_ne = (f_extra / ((f_neurite + f_extra) * t_ex_n)) * opts.target_scale;
    let r_se = (f_extra / ((f_soma + f_extra) * t_ex_s)) * opts.target_scale;
    let axes = sphere_axes_fine();
    let mut water = Vec::with_capacity(axes.len() * 3);
    let mut water_exchange =
        Vec::with_capacity(if opts.target_scale > 0.0 { axes.len() * 2 } else { 0 });
    let extra_diff = WaterPool::iso_diffusion(d_extra);
    let soma_rest = Some(Restriction {
        shape: Shape::Sphere,
        radius: r_soma,
        diffusivity: d_soma,
        axis: z_axis(),
    });
    for (i, (u, weight)) in axes.into_iter().enumerate() {
        let n_idx = water.len();
        water.push(tissue.pool(
            format!("neurite_{:03}", i + 1),
            f_neurite * weight,
            WaterPool::aniso_diffusion(d_neurite, 0.0, u),
            None,
        ));
        let e_idx = water.len();
        water.push(tissue.pool(format!("extra_{:03}", i + 1), f_extra * weight, extra_diff, None));
        let s_idx = water.len();
        water.push(tissue.pool(
            format!("soma_{:03}", i + 1),
            f_soma * weight,
            [[0.0; 3]; 3],
            soma_rest,
        ));
        if r_ne > 0.0 {
            water_exchange.push(WaterExchange { from: n_idx, to: e_idx, rate: r_ne });
        }
        if r_se > 0.0 {
            water_exchange.push(WaterExchange { from: s_idx, to: e_idx, rate: r_se });
        }
    }
    Ok(VoxelModel {
        name: "sandix_ex_gm".into(),
        m0: 0.81,
        water,
        bound: vec![],
        water_exchange,
        bound_exchange: vec![],
    })
}

/// Heterogeneous cortical exchange: mixture of fast-exchanging (weight w_fast, t_ex_fast)
/// and slow-exchanging (weight 1 - w_fast, t_ex_slow) local 2-pool neurite/ECS domains
/// across 192 Gauss-Legendre directions. `--target-scale` scales both exchange rates
/// proportionally (0 = closed walls).
pub(super) fn nexi_hetero_gm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let f_neurite = get("neurites", "fraction")?;
    let d_neurite = get("neurites", "d_par")?;
    let d_extra = get("extracellular", "d_iso")?;
    let w_fast = get("exchange_fast", "weight")?;
    let t_ex_fast = get("exchange_fast", "t_ex")?;
    let t_ex_slow = get("exchange_slow", "t_ex")?;
    if !(f_neurite > 0.0
        && f_neurite < 1.0
        && w_fast > 0.0
        && w_fast < 1.0
        && t_ex_fast > 0.0
        && t_ex_slow > 0.0)
    {
        return Err("preset 'nexi_hetero_gm': invalid fractions or exchange times".into());
    }
    let f_extra = 1.0 - f_neurite;
    let axes = sphere_axes_fine();
    let extra_diff = WaterPool::iso_diffusion(d_extra);
    let mut water = Vec::with_capacity(axes.len() * 4);
    let mut water_exchange =
        Vec::with_capacity(if opts.target_scale > 0.0 { axes.len() * 2 } else { 0 });
    let tissue = ctx.relaxation("tissue")?;
    for (tag, pop_w, tex) in [("fast", w_fast, t_ex_fast), ("slow", 1.0 - w_fast, t_ex_slow)] {
        let r_out = (f_extra / tex) * opts.target_scale;
        for (i, &(u, w_dir)) in axes.iter().enumerate() {
            let n_idx = water.len();
            water.push(tissue.pool(
                format!("neurite_{tag}_{:03}", i + 1),
                pop_w * f_neurite * w_dir,
                WaterPool::aniso_diffusion(d_neurite, 0.0, u),
                None,
            ));
            let e_idx = water.len();
            water.push(tissue.pool(
                format!("extra_{tag}_{:03}", i + 1),
                pop_w * f_extra * w_dir,
                extra_diff,
                None,
            ));
            if r_out > 0.0 {
                water_exchange.push(WaterExchange { from: n_idx, to: e_idx, rate: r_out });
            }
        }
    }
    Ok(VoxelModel {
        name: "nexi_hetero_gm".into(),
        m0: 0.81,
        water,
        bound: vec![],
        water_exchange,
        bound_exchange: vec![],
    })
}

/// Continuous log-normal cortical exchange distribution:
/// ln(t_ex) ~ N(ln(t_ex_med), sigma_ln^2), integrated via exact 5-point Gauss-Hermite
/// quadrature across 192 Gauss-Legendre hemisphere axes. Component deduplication
/// collapses azimuthal symmetry on 1D gradients so evaluation stays fast.
///
/// `--target-scale` scales all membrane exchange rates proportionally (0 = closed walls).
pub(super) fn nexi_lognormal_gm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    const GH5_Z_W: [(f64, f64); 5] = [
        (-2.856_970_013_872_805_6, 0.011_257_411_327_720_69),
        (-1.355_626_179_974_266, 0.222_075_922_005_612_64),
        (0.0, 0.533_333_333_333_333_3),
        (1.355_626_179_974_266, 0.222_075_922_005_612_64),
        (2.856_970_013_872_805_6, 0.011_257_411_327_720_69),
    ];
    let f_neurite = get("neurites", "fraction")?;
    let d_neurite = get("neurites", "d_par")?;
    let d_extra = get("extracellular", "d_iso")?;
    let t_ex_med = get("exchange_lognormal", "t_ex_med")?;
    let sigma_ln = get("exchange_lognormal", "sigma_ln")?;
    if !(f_neurite > 0.0
        && f_neurite < 1.0
        && t_ex_med > 0.0
        && sigma_ln.is_finite()
        && sigma_ln >= 0.0)
    {
        return Err("preset 'nexi_lognormal_gm': invalid fractions, median t_ex or sigma_ln".into());
    }
    let f_extra = 1.0 - f_neurite;
    let axes = sphere_axes_fine();
    let extra_diff = WaterPool::iso_diffusion(d_extra);
    let mut water = Vec::with_capacity(axes.len() * GH5_Z_W.len() * 2);
    let mut water_exchange =
        Vec::with_capacity(if opts.target_scale > 0.0 { axes.len() * GH5_Z_W.len() } else { 0 });
    let tissue = ctx.relaxation("tissue")?;
    for (k, (zk, wk)) in GH5_Z_W.into_iter().enumerate() {
        let tex = t_ex_med * (sigma_ln * zk).exp();
        let r_out = (f_extra / tex) * opts.target_scale;
        for (i, &(u, w_dir)) in axes.iter().enumerate() {
            let n_idx = water.len();
            water.push(tissue.pool(
                format!("neurite_gh{k}_{:03}", i + 1),
                wk * f_neurite * w_dir,
                WaterPool::aniso_diffusion(d_neurite, 0.0, u),
                None,
            ));
            let e_idx = water.len();
            water.push(tissue.pool(
                format!("extra_gh{k}_{:03}", i + 1),
                wk * f_extra * w_dir,
                extra_diff,
                None,
            ));
            if r_out > 0.0 {
                water_exchange.push(WaterExchange { from: n_idx, to: e_idx, rate: r_out });
            }
        }
    }
    Ok(VoxelModel {
        name: "nexi_lognormal_gm".into(),
        m0: 0.81,
        water,
        bound: vec![],
        water_exchange,
        bound_exchange: vec![],
    })
}

/// Two bundles that cross inside the voxel. Each holds water inside the axons, which
/// only moves along them, and water around them.
pub(super) fn micro_wm(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, axis, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let (t1, t2, t2star) = (get("tissue", "t1")?, get("tissue", "t2")?, get("tissue", "t2star")?);
    let share_b = get("crossing", "fraction")? * opts.target_scale;
    if !(0.0..1.0).contains(&share_b) {
        return Err(format!(
            "preset 'micro_wm': the crossing bundle would hold {share_b:.3} of the water; \
             that share must stay below 1"
        ));
    }
    let angle = get("crossing", "angle")?.to_radians();
    // Any direction across the first bundle will do to turn towards.
    let least = (0..3).min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs())).unwrap_or(0);
    let mut across = [0.0; 3];
    across[least] = 1.0;
    let along = dot3(across, axis);
    let across = [0, 1, 2].map(|i| across[i] - along * axis[i]);
    let norm = dot3(across, across).sqrt();
    let second = [0, 1, 2].map(|i| angle.cos() * axis[i] + angle.sin() * across[i] / norm);
    let f_intra = get("axons", "fraction")?;
    let mut water = Vec::new();
    for (label, share, u) in [("a", 1.0 - share_b, axis), ("b", share_b, second)] {
        if share <= 0.0 {
            continue;
        }
        for (kind, fraction, diffusion) in [
            ("intra", share * f_intra, WaterPool::aniso_diffusion(get("axons", "d_par")?, 0.0, u)),
            (
                "extra",
                share * (1.0 - f_intra),
                WaterPool::aniso_diffusion(
                    get("extra_axonal", "d_par")?,
                    get("extra_axonal", "d_perp")?,
                    u,
                ),
            ),
        ] {
            water.push(WaterPool {
                name: format!("bundle_{label}_{kind}"),
                fraction,
                t1,
                t2,
                t2star,
                freq_offset_hz: 0.0,
                diffusion,
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            });
        }
    }
    Ok(VoxelModel {
        name: "micro_wm".into(),
        m0: 0.71,
        water,
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    })
}
