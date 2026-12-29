use crate::common::{GivenArgs, LineshapeArg, RfChainArgs, fields, in_file, json_file, read};
use clap::Args;
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use vlab::{
    autodiff::{
        OptimConfig,
        pdg::{Case, Control, Controls, Problem, Variable},
    },
    error::{Error, Kind},
    hardware::girf::GradientModel,
    pdg, tissue,
};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RfRequest {
    #[serde(default)]
    controls: Vec<[f64; 2]>,
    #[serde(default)]
    weights: Vec<[f64; 2]>,
    #[serde(default)]
    image_weights: Vec<[f64; 2]>,
    free: Option<Vec<[f64; 4]>>,
    optimize: Option<Design>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Design {
    variables: Vec<Variable>,
    #[serde(default)]
    config: OptimConfig,
    #[serde(default)]
    contrast: std::collections::BTreeMap<String, f64>,
}

#[derive(Args)]
pub(crate) struct PdgArgs {
    /// Pulseq `.seq` file.
    pub(crate) file: PathBuf,
    /// Tissue table CSV (ignored when --t1-ms and --t2-ms are set).
    #[arg(long, default_value = "data/brain_7t.csv")]
    pub(crate) input: PathBuf,
    /// One or more tissue names from the table; default is every tissue.
    #[arg(long, value_delimiter = ',')]
    pub(crate) tissue: Vec<String>,
    /// Single water pool without bound protons.
    #[arg(long)]
    pub(crate) one_pool: bool,
    /// Bound-pool lineshape (Lorentz or Super-Lorentz).
    #[arg(long, value_enum)]
    pub(crate) lineshape: Option<LineshapeArg>,
    /// Override bound-pool T2b in microseconds (must be >= 1 us; refused with --one-pool).
    #[arg(long)]
    pub(crate) t2b_us: Option<f64>,
    /// Custom water T1 in ms (pairs with --t2-ms).
    #[arg(long, requires = "t2_ms", conflicts_with = "tissue")]
    pub(crate) t1_ms: Option<f64>,
    /// Custom water T2 in ms (pairs with --t1-ms).
    #[arg(long, requires = "t1_ms")]
    pub(crate) t2_ms: Option<f64>,
    /// Custom water T2* in ms (defaults to T2).
    #[arg(long, requires = "t1_ms")]
    pub(crate) t2star_ms: Option<f64>,
    /// Relative B1+: one value or start:stop:step.
    #[arg(long, default_value = "1")]
    pub(crate) b1: String,
    /// Off-resonance B0 in Hz: one value or start:stop:step.
    #[arg(long, default_value = "0", allow_hyphen_values = true)]
    pub(crate) b0: String,
    /// Run this many cycles from rest instead of iterating to steady state.
    #[arg(long)]
    pub(crate) cycles: Option<usize>,
    /// Evaluate batched PDG grid on Apple Silicon Metal GPU (`--features metal`).
    #[arg(long)]
    pub(crate) metal: bool,
    /// Isotropic free diffusion coefficient in um^2/ms.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) diffusion_um2_ms: f64,
    /// Additional Gaussian intravoxel frequency spread (standard deviation in rad/s).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) r2_prime_gauss_per_s: f64,
    /// Keep raw spatial encoding phase instead of demodulating at k-space centre.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Pathway norm threshold. The forward default is 1e-7. Derivatives only prune on explicit request.
    #[arg(long)]
    pub(crate) prune_tol: Option<f64>,
    /// Maximum number of active phase distributions (default 16384).
    #[arg(long, default_value_t = 16_384)]
    pub(crate) max_states: usize,
    /// Number of slice-profile sub-slabs for 1D slice-selective RF pulses; by default refined
    /// until the estimated error is at most 0.5% of the largest readout.
    #[arg(long)]
    pub(crate) slice_samples: Option<usize>,
    /// Optional GIRF / eddy-current model JSON applied to gradients before PDG simulation.
    #[arg(long)]
    pub(crate) gradient_model: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) rf_chain: RfChainArgs,
    /// Record complex transverse signal of every cycle (for startup transients / MRF).
    #[arg(long)]
    pub(crate) record_all_cycles: bool,
    /// JSON with weights or image_weights and optional controls, free and optimize.
    /// Return weighted RF and optional interval derivatives at a fixed receiver.
    #[arg(long)]
    pub(crate) rf_vjp: Option<PathBuf>,
    /// Main field strength in tesla, for ppm offsets.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    #[command(flatten)]
    pub(crate) given: GivenArgs,
}

pub(crate) fn run(a: &PdgArgs) -> Result<Value, Error> {
    let text = read(&a.file)?;
    let mut sequence = a.given.sequence(&a.file, &text, a.field)?;
    let girf = json_file::<GradientModel>(&a.gradient_model)?;
    sequence = a.rf_chain.apply(&sequence, girf.as_ref())?;
    let t2b_s = match a.t2b_us {
        Some(us) if us.is_finite() && us * 1e-6 >= vlab::mt::SHORTEST_T2_BOUND => Some(us * 1e-6),
        Some(_) => return Err(Kind::Usage.error("--t2b-us must be finite and at least 1 us")),
        None => None,
    };
    let tissues: Vec<(String, tissue::Tissue)> = if let (Some(t1), Some(t2)) = (a.t1_ms, a.t2_ms) {
        if a.t2b_us.is_some() || a.lineshape.is_some() {
            return Err(Kind::Usage.error(
                "--lineshape and --t2b-us require a two-pool tissue (cannot be used with custom 1-pool --t1-ms/--t2-ms)",
            ));
        }
        let star = a.t2star_ms.unwrap_or(t2);
        if ![t1, t2, star].iter().all(|t| t.is_finite() && *t > 0.0) || star > t2 {
            return Err(
                Kind::Usage.error("T1, T2 and T2* must be positive, and T2* not longer than T2")
            );
        }
        vec![("custom".into(), tissue::Tissue::water(1.0, t1 * 1e-3, t2 * 1e-3, star * 1e-3))]
    } else {
        if a.one_pool && (a.t2b_us.is_some() || a.lineshape.is_some()) {
            return Err(
                Kind::Usage.error("--lineshape and --t2b-us cannot be used with --one-pool")
            );
        }
        let all = tissue::load(&a.input)?;
        let names: Vec<String> =
            if a.tissue.is_empty() { all.keys().cloned().collect() } else { a.tissue.clone() };
        names
            .into_iter()
            .map(|n| {
                let t = *all
                    .get(&n)
                    .ok_or_else(|| Kind::Usage.error(format!("unknown tissue '{n}'")))?;
                let mut t =
                    if a.one_pool { tissue::Tissue::water(t.m0, t.t1, t.t2, t.t2star) } else { t };
                if t.pools.has_bound()
                    && let Some(t2b) = t2b_s
                {
                    t.pools.t2_bound = t2b;
                }
                Ok((n, t))
            })
            .collect::<Result<Vec<_>, Error>>()?
    };
    let lineshape = a.lineshape.map_or(vlab::mt::Lineshape::Lorentz, LineshapeArg::into_mt);
    let mut request = json_file::<RfRequest>(&a.rf_vjp)?;
    let field_grid = fields(&a.b1, &a.b0)?;
    let prepared = pdg::Prepared::new(&sequence).map_err(|e| in_file(&a.file, e))?;
    let program = prepared.program();
    let settings = |b1, b0| pdg::PdgSettings {
        b1,
        b0_hz: b0,
        cycles: a.cycles,
        diffusion_m2_s: a.diffusion_um2_ms * 1e-9,
        r2_prime_gauss_per_s: a.r2_prime_gauss_per_s,
        demodulate: !a.raw,
        prune_tol: a.prune_tol.unwrap_or(1e-7),
        prune_vjp: a.prune_tol.is_some(),
        max_states: a.max_states,
        slice_samples: a.slice_samples,
        lineshape,
        record_all_cycles: a.record_all_cycles,
        ..Default::default()
    };
    let mut design = None;
    if let Some(spec) = &mut request {
        if !spec.image_weights.is_empty() {
            if !spec.weights.is_empty() || spec.image_weights.len() != program.images.len() {
                return Err(
                    Kind::Usage.error("supply weights per readout or image_weights per image")
                );
            }
            spec.weights = vec![[0.; 2]; program.readouts.len()];
            for (&i, w) in program.images.iter().zip(&spec.image_weights) {
                for (sum, val) in spec.weights[i].iter_mut().zip(w) {
                    *sum += val;
                }
            }
        }
        if let Some(opt) = &spec.optimize {
            if opt.contrast.keys().any(|key| !tissues.iter().any(|(name, _)| name == key)) {
                return Err(Kind::Usage.error("contrast contains a tissue outside the selection"));
            }
            let mut cases = Vec::new();
            for &(b1, b0) in &field_grid {
                for (name, t) in &tissues {
                    let w = if opt.contrast.is_empty() {
                        1.
                    } else {
                        *opt.contrast.get(name).unwrap_or(&0.)
                    };
                    if w != 0. {
                        cases.push(Case {
                            settings: settings(b1, b0),
                            tissue: *t,
                            coefficient: w / field_grid.len() as f64,
                        });
                    }
                }
            }
            if spec.controls.is_empty() {
                spec.controls = vec![[1., 0.]; prepared.pulse_count()];
            }
            let joint = spec.free.is_some()
                || opt
                    .variables
                    .iter()
                    .any(|v| !matches!(v.control, Control::Scale | Control::PhaseRad));
            let mut free = spec.free.take().unwrap_or_default();
            if joint && free.is_empty() {
                free.resize(prepared.intervals().count(), [0.; 4]);
            }
            let problem = Problem {
                prepared: &prepared,
                cases: &cases,
                weights: &spec.weights,
                variables: &opt.variables,
                start: Controls { rf: std::mem::take(&mut spec.controls), free },
            };
            let (best, r) = problem.solve(&opt.config)?;
            spec.controls = best.rf;
            spec.free = joint.then_some(best.free);
            design = Some(json!({"controls":spec.controls,"free":spec.free,
                "initial_score":-r.initial_loss,"score":-r.final_loss,"iterations":r.iterations,"evaluations":r.evaluations,
                "converged":r.converged,"stop_reason":r.stop_reason,"warnings":r.warnings,"history":r.history}));
        }
    }
    let mut rows: Vec<Value> = if a.metal {
        if request.is_some() || a.record_all_cycles {
            return Err(Kind::Refused.error(
                "Metal PDG batch supports forward `(b1, b0)` grid sweeps without `--rf-vjp` or `--record-all-cycles`; omit --metal",
            ));
        }
        // The kernel knows water alone. It once took the water of two pools and called that two.
        if tissues.iter().any(|(_, t)| t.pools.bound_fraction > 0.0) {
            return Err(Kind::Refused
                .error("Metal PDG batch computes one pool; add --one-pool or omit --metal"));
        }
        let base_set = settings(1.0, 0.0);
        let mut batch_cells = Vec::with_capacity(field_grid.len() * tissues.len());
        for &(b1, b0) in &field_grid {
            for (_, t) in &tissues {
                let r2_prime = (1.0 / t.t2star - 1.0 / t.t2).max(0.0);
                batch_cells.push(pdg::PdgBatchCell {
                    b1_rel: b1,
                    b0_hz: b0,
                    t1_s: 1.0 / t.pools.r1_water,
                    t2_s: t.pools.t2_water,
                    r2_prime_per_s: r2_prime,
                });
            }
        }
        let sigs = prepared.eval_batch_metal(&batch_cells, &base_set)?;
        let mut out_rows = Vec::with_capacity(field_grid.len());
        for (fi, &(b1, b0)) in field_grid.iter().enumerate() {
            let mut tmap = serde_json::Map::new();
            for (ti, (name, t)) in tissues.iter().enumerate() {
                let scaled: Vec<[f64; 2]> = sigs[fi * tissues.len() + ti]
                    .iter()
                    .map(|&[x, y]| [x * t.m0, y * t.m0])
                    .collect();
                let images: Vec<[f64; 2]> = program.images.iter().map(|&i| scaled[i]).collect();
                tmap.insert(
                    name.clone(),
                    json!({
                        "m0": t.m0,
                        "signal": scaled,
                        "images": images,
                        "backend": "metal_f32",
                    }),
                );
            }
            out_rows.push(json!({"b1": b1, "b0_hz": b0, "tissues": Value::Object(tmap)}));
        }
        out_rows
    } else {
        field_grid
            .par_iter()
            .map(|&(b1, b0)| -> Result<Value, Error> {
                let mut tmap = serde_json::Map::new();
                for (name, t) in &tissues {
                    let r2_prime = (1.0 / t.t2star - 1.0 / t.t2).max(0.0);
                    let set = settings(b1, b0);
                    let (res, gradient) = if let Some(spec) = &request {
                        let result = if let Some(f) = &spec.free {
                            prepared.vjp(
                                &t.pools,
                                r2_prime,
                                &set,
                                &spec.controls,
                                f,
                                &spec.weights,
                            )?
                        } else {
                            prepared.rf_vjp(
                                &t.pools,
                                r2_prime,
                                &set,
                                &spec.controls,
                                &spec.weights,
                            )?
                        };
                        (result.signal, Some((result.gradient, result.free_gradient)))
                    } else {
                        (prepared.simulate(&t.pools, r2_prime, &set)?, None)
                    };
                    let scaled: Vec<[f64; 2]> =
                        res.transverse.iter().map(|&[x, y]| [x * t.m0, y * t.m0]).collect();
                    let images: Vec<[f64; 2]> = program.images.iter().map(|&i| scaled[i]).collect();
                    let mut entry = json!({
                        "m0": t.m0,
                        "signal": scaled,
                        "images": images,
                        "longitudinal": res.longitudinal,
                        "cycles_run": res.cycles_run,
                        "converged": res.converged,
                        "peak_states": res.peak_states,
                        "final_states": res.final_states,
                        "pruned_bound": res.pruned_bound,
                        "slice_samples": res.slice_samples,
                        "slice_error": res.slice_error * t.m0,
                        "slices_resolved": res.slices_resolved,
                        "line_error": res.line_error,
                        "within_tolerance": res.within_tolerance,
                        "warnings": res.warnings,
                    });
                    if let Some((mut grad, mut free)) = gradient {
                        if !free.is_empty() {
                            for value in free.iter_mut().flatten() {
                                *value *= t.m0;
                            }
                            entry["free_vjp"] = json!(free);
                        }
                        for g in grad.iter_mut().flatten() {
                            *g *= t.m0;
                        }
                        entry["rf_vjp"] = json!(grad);
                    }
                    if let Some(hist) = res.cycle_transverse {
                        let scaled_hist: Vec<Vec<[f64; 2]>> = hist
                            .into_iter()
                            .map(|row| row.into_iter().map(|[x, y]| [x * t.m0, y * t.m0]).collect())
                            .collect();
                        entry["cycle_transverse"] = json!(scaled_hist);
                    }
                    tmap.insert(name.clone(), entry);
                }
                Ok(json!({"b1": b1, "b0_hz": b0, "tissues": Value::Object(tmap)}))
            })
            .collect::<Result<Vec<_>, Error>>()?
    };

    let mut out = json!({
        "file": a.file,
        "sha256": format!("{:x}", Sha256::digest(&text)),
        "vlab": env!("CARGO_PKG_VERSION"),
        "solver": "pdg",
        "pools": if a.one_pool || a.t1_ms.is_some() { 1 } else { 2 },
        "image_readouts": program.images,
        "readouts": program.readouts.iter().map(|r| json!({
            "time_ms": r.time * 1e3,
            "echo_time_ms": r.echo_time * 1e3,
            "dephasing_time_ms": r.dephasing_time * 1e3,
            "k_per_m": r.k,
            "expected_echo": r.expected,
        })).collect::<Vec<_>>(),
    });
    if a.r2_prime_gauss_per_s > 0. {
        out["r2_prime_gauss_per_s"] = json!(a.r2_prime_gauss_per_s);
    }
    if let Some(result) = design {
        out["design"] = result;
    }
    if request.is_some() {
        out["intervals"] = json!(prepared.intervals().collect::<Vec<_>>());
        out["rf_blocks"] = json!(prepared.pulse_count());
    }
    if let Some(given) = a.given.report() {
        out["given"] = given;
    }
    if rows.len() == 1 {
        out.as_object_mut().unwrap().append(rows[0].as_object_mut().unwrap());
    } else {
        out["table"] = Value::Array(rows);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Pdg {
        #[command(flatten)]
        args: PdgArgs,
    }

    #[test]
    fn metal_does_not_pass_one_pool_off_as_two() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/seq/cycle_alias.seq");
        let pdg = |more: &[&str]| {
            let table = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/brain_7t.csv");
            let args =
                ["pdg", file, "--input", table, "--tissue", "WM", "--cycles", "1", "--metal"];
            run(&Pdg::try_parse_from(args.iter().chain(more)).unwrap().args)
        };
        assert!(pdg(&[]).unwrap_err().to_string().contains("--one-pool"));
        // With one pool the answer stands, or the GPU is missing.
        match pdg(&["--one-pool"]) {
            Ok(out) => assert_eq!(out["pools"], 1),
            Err(e) => assert!(!e.to_string().contains("--one-pool"), "{e}"),
        }
    }
}
