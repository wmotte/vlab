use super::*;

pub(super) fn myelin_mt(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let f_mw = get("myelin_water", "fraction")?;
    let f_ie = get("ie_water", "fraction")?;
    let k_mw_ie = get("myelin_to_ie", "k_exchange")? * opts.target_scale;
    Ok(VoxelModel {
        name: "myelin_mt".into(),
        m0: 0.71,
        water: vec![
            ctx.water("myelin_water", "myelin_water", f_mw, get("myelin_water", "freq_offset")?)?,
            ctx.water("ie_water", "ie_water", f_ie, get("ie_water", "freq_offset")?)?,
        ],
        bound: vec![ctx.macromolecules(get("macromolecules", "pool_ratio")?, 0.0)?],
        water_exchange: vec![WaterExchange { from: 0, to: 1, rate: k_mw_ie }],
        bound_exchange: vec![
            bound_link(0, get("bound_to_myelin", "k_bound_to_water")?),
            bound_link(1, get("bound_to_ie", "k_bound_to_water")?),
        ],
    })
}

pub(super) fn myelin_fibre(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, axis, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let g = get("fibre", "g_ratio")?;
    let packing = get("fibre", "fibre_fraction")?;
    if !(g > 0.0 && g < 1.0 && packing > 0.0 && packing < 1.0) {
        return Err("preset 'myelin_fibre': g_ratio and fibre_fraction lie in (0, 1)".into());
    }
    let along = axis[2] * axis[2]; // the main field points along z
    let [sheath, axon] = fibre_frequencies(
        g,
        along,
        get("fibre", "chi_iso")?,
        get("fibre", "chi_aniso")?,
        get("fibre", "myelin_shift")?,
    );
    let core = packing * g * g;
    let inside = core / (core + 1.0 - packing); // share of the water outside the sheath
    let f_ie = get("ie_water", "fraction")?;
    let exchange = get("myelin_to_ie", "k_exchange")? * opts.target_scale;
    let to_ie = get("bound_to_ie", "k_bound_to_water")?;
    Ok(VoxelModel {
        name: "myelin_fibre".into(),
        m0: 0.71,
        water: vec![
            ctx.water("myelin_water", "myelin_water", get("myelin_water", "fraction")?, sheath)?,
            ctx.water("axon_water", "ie_water", f_ie * inside, axon)?,
            ctx.water("outer_water", "ie_water", f_ie * (1.0 - inside), 0.0)?,
        ],
        bound: vec![ctx.macromolecules(get("macromolecules", "pool_ratio")?, 0.0)?],
        water_exchange: vec![
            WaterExchange { from: 0, to: 1, rate: exchange * inside },
            WaterExchange { from: 0, to: 2, rate: exchange * (1.0 - inside) },
        ],
        bound_exchange: vec![
            bound_link(0, get("bound_to_myelin", "k_bound_to_water")?),
            bound_link(1, to_ie * inside),
            bound_link(2, to_ie * (1.0 - inside)),
        ],
    })
}

pub(super) fn myelin_fibre_asym(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, axis, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let g = get("fibre", "g_ratio")?;
    let packing = get("fibre", "fibre_fraction")?;
    if !(g > 0.0 && g < 1.0 && packing > 0.0 && packing < 1.0) {
        return Err("preset 'myelin_fibre_asym': g_ratio and fibre_fraction lie in (0, 1)".into());
    }
    let along = axis[2] * axis[2];
    let (sheath_bins, axon) = fibre_sheath_bins(
        g,
        along,
        get("fibre", "chi_iso")?,
        get("fibre", "chi_aniso")?,
        get("fibre", "myelin_shift")?,
    );
    let core = packing * g * g;
    let inside = core / (core + 1.0 - packing);
    let f_mw = get("myelin_water", "fraction")?;
    let f_ie = get("ie_water", "fraction")?;
    let exchange = get("myelin_to_ie", "k_exchange")? * opts.target_scale;
    let to_mw = get("bound_to_myelin", "k_bound_to_water")?;
    let to_ie = get("bound_to_ie", "k_bound_to_water")?;
    let mut water = Vec::with_capacity(5);
    for (k, &f_hz) in sheath_bins.iter().enumerate() {
        water.push(ctx.water(&format!("myelin_water_{k}"), "myelin_water", f_mw / 3.0, f_hz)?);
    }
    water.push(ctx.water("axon_water", "ie_water", f_ie * inside, axon)?);
    water.push(ctx.water("outer_water", "ie_water", f_ie * (1.0 - inside), 0.0)?);
    let mut water_exchange = Vec::new();
    if exchange > 0.0 {
        for k in 0..3 {
            water_exchange.push(WaterExchange { from: k, to: 3, rate: exchange * inside });
            water_exchange.push(WaterExchange { from: k, to: 4, rate: exchange * (1.0 - inside) });
        }
    }
    let bound_exchange = vec![
        bound_link(0, to_mw / 3.0),
        bound_link(1, to_mw / 3.0),
        bound_link(2, to_mw / 3.0),
        bound_link(3, to_ie * inside),
        bound_link(4, to_ie * (1.0 - inside)),
    ];
    Ok(VoxelModel {
        name: "myelin_fibre_asym".into(),
        m0: 0.71,
        water,
        bound: vec![ctx.macromolecules(
            get("macromolecules", "pool_ratio")?,
            get("macromolecules", "freq_offset")?,
        )?],
        water_exchange,
        bound_exchange,
    })
}

pub(super) fn gm_myelin(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let f_mw = get("myelin_water", "fraction")? * opts.target_scale;
    if !(0.0..0.5).contains(&f_mw) {
        return Err(format!(
            "preset 'gm_myelin': scaled myelin_water fraction {f_mw:.4} must lie in [0, 0.5)"
        ));
    }
    let f_ie = 1.0 - f_mw;
    let k_mw_ie = get("myelin_to_ie", "k_exchange")?;
    let (water, water_exchange, bound_exchange) = if f_mw > 0.0 {
        (
            vec![
                ctx.water(
                    "myelin_water",
                    "myelin_water",
                    f_mw,
                    get("myelin_water", "freq_offset")?,
                )?,
                ctx.water("ie_water", "ie_water", f_ie, get("ie_water", "freq_offset")?)?,
            ],
            vec![WaterExchange { from: 0, to: 1, rate: k_mw_ie }],
            vec![
                bound_link(0, get("bound_to_myelin", "k_bound_to_water")?),
                bound_link(1, get("bound_to_ie", "k_bound_to_water")?),
            ],
        )
    } else {
        (
            vec![ctx.water("ie_water", "ie_water", 1.0, get("ie_water", "freq_offset")?)?],
            vec![],
            vec![bound_link(0, get("bound_to_ie", "k_bound_to_water")?)],
        )
    };
    Ok(VoxelModel {
        name: "gm_myelin".into(),
        m0: 0.81,
        water,
        bound: vec![ctx.macromolecules(
            get("macromolecules", "pool_ratio")?,
            get("macromolecules", "freq_offset")?,
        )?],
        water_exchange,
        bound_exchange,
    })
}

pub(super) fn gm_mt(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let pool_ratio = get("macromolecules", "pool_ratio")? * opts.target_scale;
    let (bound, bound_exchange) = if pool_ratio > 0.0 {
        (
            vec![ctx.macromolecules(pool_ratio, 0.0)?],
            vec![bound_link(0, get("bound_to_water", "k_bound_to_water")?)],
        )
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(VoxelModel {
        name: "gm_mt".into(),
        m0: 0.81,
        water: vec![ctx.water("water", "water", 1.0, 0.0)?],
        bound,
        water_exchange: vec![],
        bound_exchange,
    })
}
