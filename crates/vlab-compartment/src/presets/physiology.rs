use super::*;

pub(super) fn glymphatic(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { opts, axis, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let f_par = get("parenchyma", "fraction")?;
    let f_pvs = get("perivascular", "fraction")?;
    let f_bld = get("blood", "fraction")?;
    let fb_par = get("parenchyma", "bound_fraction")?;
    let r1w_par = get("parenchyma", "r1_water")?;
    let c_mod = opts
        .cardiac_phase
        .map_or(0.0, |p| get("perivascular", "cardiac_mod").unwrap_or(0.0) * (2.0 * PI * p).cos());
    let r_mod = opts
        .resp_phase
        .map_or(0.0, |p| get("perivascular", "resp_mod").unwrap_or(0.0) * (2.0 * PI * p).cos());
    let pvs_scale = (1.0 + c_mod + r_mod) * opts.target_scale;
    if !(pvs_scale.is_finite() && pvs_scale >= 0.0) {
        return Err(format!(
            "preset 'glymphatic': effective perivascular mobility scale ({pvs_scale}) must be >= 0"
        ));
    }
    let bld_c_mod = get("blood", "cardiac_mod").unwrap_or(0.14);
    let bld_v_scale = opts.cardiac_phase.map_or(1.0, |p| 1.0 + bld_c_mod * (2.0 * PI * p).cos());
    let v_bld = get("blood", "velocity")? * bld_v_scale;
    Ok(VoxelModel {
        name: "glymphatic".into(),
        m0: 0.72,
        water: vec![
            WaterPool {
                name: "parenchyma".into(),
                fraction: f_par,
                t1: 1.0 / r1w_par,
                t2: get("parenchyma", "t2")?,
                t2star: get("parenchyma", "t2star")?,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::aniso_diffusion(
                    get("parenchyma", "d_par")?,
                    get("parenchyma", "d_perp")?,
                    axis,
                ),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
            WaterPool {
                name: "perivascular".into(),
                fraction: f_pvs,
                t1: get("perivascular", "t1")?,
                t2: get("perivascular", "t2")?,
                t2star: get("perivascular", "t2star")?,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::aniso_diffusion(
                    get("perivascular", "d_par")? * pvs_scale,
                    get("perivascular", "d_perp")? * pvs_scale,
                    axis,
                ),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
            WaterPool {
                name: "blood".into(),
                fraction: f_bld,
                t1: get("blood", "t1")?,
                t2: get("blood", "t2")?,
                t2star: get("blood", "t2star")?,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(get("blood", "d_iso")?),
                velocity: [v_bld * axis[0], v_bld * axis[1], v_bld * axis[2]],
                inflow_rate: 0.0,
                restriction: None,
            },
        ],
        bound: vec![BoundPool {
            name: "parenchyma_bound".into(),
            pool_ratio: f_par * fb_par / (1.0 - fb_par),
            r1: get("parenchyma", "r1_bound")?,
            t2: ctx.t2b_for(get("parenchyma", "t2_bound")?),
            lineshape: opts.lineshape,
            freq_offset_hz: 0.0,
            ..BoundPool::default()
        }],
        water_exchange: vec![],
        bound_exchange: vec![bound_link(0, get("parenchyma", "k_bound_to_water")?)],
    })
}

pub(super) fn blood_brain_barrier(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { preset_name, opts, axis, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let f_tis = get("tissue", "fraction")?;
    let f_bld = get("blood", "fraction")?;
    let fb_tis = get("tissue", "bound_fraction")?;
    let r1w_tis = get("tissue", "r1_water")?;
    let bld_c_mod = get("blood", "cardiac_mod").unwrap_or(0.14);
    let bld_v_scale = opts.cardiac_phase.map_or(1.0, |p| 1.0 + bld_c_mod * (2.0 * PI * p).cos());
    let v_bld = get("blood", "velocity")? * bld_v_scale;
    let kw = get("blood_to_tissue", "k_exchange")? * opts.target_scale;
    let m0 = if preset_name == "bbb_gm" { 0.81 } else { 0.71 };
    Ok(VoxelModel {
        name: preset_name.into(),
        m0,
        water: vec![
            WaterPool {
                name: "tissue".into(),
                fraction: f_tis,
                t1: 1.0 / r1w_tis,
                t2: get("tissue", "t2")?,
                t2star: get("tissue", "t2star")?,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(get("tissue", "d_iso")?),
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            },
            WaterPool {
                name: "blood".into(),
                fraction: f_bld,
                t1: get("blood", "t1")?,
                t2: get("blood", "t2")?,
                t2star: get("blood", "t2star")?,
                freq_offset_hz: 0.0,
                diffusion: WaterPool::iso_diffusion(get("blood", "d_iso")?),
                velocity: [v_bld * axis[0], v_bld * axis[1], v_bld * axis[2]],
                inflow_rate: 0.0,
                restriction: None,
            },
        ],
        bound: vec![BoundPool {
            name: "tissue_bound".into(),
            pool_ratio: f_tis * fb_tis / (1.0 - fb_tis),
            r1: get("tissue", "r1_bound")?,
            t2: ctx.t2b_for(get("tissue", "t2_bound")?),
            lineshape: opts.lineshape,
            freq_offset_hz: 0.0,
            ..BoundPool::default()
        }],
        water_exchange: vec![WaterExchange { from: 1, to: 0, rate: kw }],
        bound_exchange: vec![bound_link(0, get("tissue", "k_bound_to_water")?)],
    })
}

/// Pool sizes count against the bulk water, as in the fits they come from. In
/// `cest_gm` and `cest_wm` glutamate comes on top of the four pools of that fit.
pub(super) fn cest(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { preset_name, opts, ph_scale, temp_scale, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let solutes: &[&str] = if preset_name.starts_with("cest_7t") {
        &["amide", "glutamate", "amine_creatine", "noe"]
    } else {
        &["amide", "noe", "glutamate"]
    };
    let mut ratios = Vec::with_capacity(solutes.len());
    for &name in solutes {
        let scale = if name == "glutamate" { opts.target_scale } else { 1.0 };
        ratios.push(get(name, "pool_ratio")? * scale);
    }
    let total = 1.0 + ratios.iter().sum::<f64>();
    let t1 = get("water", "t1")?;
    let diffusion = WaterPool::iso_diffusion(get("water", "d_iso")?);
    let mut water = vec![WaterPool {
        name: "water".into(),
        fraction: 1.0 / total,
        t1,
        t2: get("water", "t2")?,
        t2star: get("water", "t2star")?,
        freq_offset_hz: 0.0,
        diffusion,
        velocity: [0.0; 3],
        inflow_rate: 0.0,
        restriction: None,
    }];
    let mut water_exchange = Vec::new();
    for (&name, &ratio) in solutes.iter().zip(&ratios) {
        if ratio == 0.0 {
            continue; // a scale of zero leaves the pool out
        }
        let t2 = get(name, "t2")?;
        let solute_t1 = get(name, "t1").unwrap_or(t1);
        let idx = water.len();
        water.push(WaterPool {
            name: name.into(),
            fraction: ratio / total,
            t1: solute_t1,
            t2,
            t2star: t2,
            freq_offset_hz: get(name, "freq_offset")?,
            diffusion,
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        });
        let k_scale = if name == "noe" { 1.0 } else { ph_scale * temp_scale };
        water_exchange.push(WaterExchange {
            from: idx,
            to: 0,
            rate: get(name, "k_exchange")? * k_scale,
        });
    }
    let m0_water = if preset_name.ends_with("_gm") { 0.81 } else { 0.71 };
    Ok(VoxelModel {
        name: preset_name.into(),
        m0: m0_water * total,
        water,
        bound: vec![ctx.macromolecules(get("macromolecules", "pool_ratio")? / total, 0.0)?],
        water_exchange,
        bound_exchange: vec![bound_link(0, get("macromolecules", "k_bound_to_water")?)],
    })
}

pub(super) fn fat(ctx: &PresetCtx<'_>) -> Result<VoxelModel, String> {
    let &PresetCtx { preset_name, opts, rows, .. } = ctx;
    let get = |comp: &str, param: &str| ctx.get(comp, param);
    let hz_per_ppm = vlab_primitives::GAMMA_HZ_PER_T * opts.field_t * 1e-6;
    let fat_rows: Vec<&PresetRow> = rows.iter().filter(|r| r.preset == "fat_6peak").collect();
    let get_fat = |comp: &str, param: &str| -> Result<f64, String> {
        fat_rows
            .iter()
            .find(|r| r.compartment == comp && r.parameter == param)
            .map(|r| match r.unit.as_str() {
                "ms" => r.value * 1e-3,
                _ => r.value,
            })
            .ok_or_else(|| format!("preset 'fat_6peak' misses ({comp}, {param})"))
    };
    let (fat_t1, fat_t2, fat_t2star) =
        (get_fat("fat", "t1")?, get_fat("fat", "t2")?, get_fat("fat", "t2star")?);
    let fat_share = if preset_name == "fat_6peak" {
        1.0
    } else {
        let s = get("fat", "fraction")? * opts.target_scale;
        if !(0.0..=1.0).contains(&s) {
            return Err(format!("preset 'water_fat': fat fraction {s:.3} must lie in [0, 1]"));
        }
        s
    };
    let mut water = Vec::new();
    if preset_name == "water_fat" && fat_share < 1.0 {
        water.push(WaterPool {
            name: "water".into(),
            fraction: 1.0 - fat_share,
            t1: get("water", "t1")?,
            t2: get("water", "t2")?,
            t2star: get("water", "t2star")?,
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        });
    }
    if fat_share > 0.0 {
        let temp_shift_ppm =
            opts.temperature_c.map_or(0.0, vlab_primitives::tissue::fat_temperature_shift_ppm);
        for peak in ["methyl", "methylene", "allylic", "diallylic", "glycerol", "olefinic"] {
            let frac = get_fat(peak, "fraction")? * fat_share;
            let shift_ppm = get_fat(peak, "shift")? + temp_shift_ppm;
            water.push(WaterPool {
                name: format!("fat_{peak}"),
                fraction: frac,
                t1: fat_t1,
                t2: fat_t2,
                t2star: fat_t2star,
                freq_offset_hz: shift_ppm * hz_per_ppm,
                diffusion: [[0.0; 3]; 3],
                velocity: [0.0; 3],
                inflow_rate: 0.0,
                restriction: None,
            });
        }
    }
    Ok(VoxelModel {
        name: preset_name.into(),
        m0: 1.0,
        water,
        bound: vec![],
        water_exchange: vec![],
        bound_exchange: vec![],
    })
}
