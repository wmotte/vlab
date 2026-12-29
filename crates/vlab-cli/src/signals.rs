use crate::{
    common::{GivenArgs, LineshapeArg, fields, in_file, json_file, read},
    compartments,
};
use clap::{Args, ValueEnum};
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
};
use vlab::{
    error::{Error, Kind},
    hardware::{
        HardwareContext, concomitant::Concomitant, girf::GradientModel, motion::MotionModel,
        nonlinear::NonlinearFields,
    },
    line, measure, seq, signal, summary, tissue,
};

mod cells;
mod confidence;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
pub(crate) enum LineArg {
    Always,
    Auto,
}

#[derive(Args)]
pub(crate) struct SignalArgs {
    /// One cycle of the sequence; the outcome is the signal after endless repetition.
    pub(crate) file: PathBuf,
    /// Report magnitudes and paired contrasts across field and tissue scenarios.
    #[arg(long, conflicts_with = "at")]
    pub(crate) confidence: bool,
    /// Report per-tissue and pairwise-contrast min/nominal/max sensitivity envelopes across the
    /// requested `--b1` and `--b0` grid in one batched Rayon pass.
    #[arg(long, conflicts_with_all = ["at", "confidence", "summary", "frequency_line", "images_only", "partial",
          "lab_frame"])]
    pub(crate) sensitivity: bool,
    /// Optional Bayesian update per reported tissue, supplied as a JSON map.
    #[arg(long, requires="confidence",conflicts_with_all=["spins","partial"])]
    pub(crate) bayes: Option<PathBuf>,
    /// Additional tissue CSVs for confidence, in the same tissue order as --input.
    #[arg(long, requires = "confidence", conflicts_with = "t1_ms")]
    pub(crate) confidence_input: Vec<PathBuf>,
    /// Fraction of each comparison tissue in a complex mixture with the first tissue.
    #[arg(long, requires = "confidence", value_delimiter = ',')]
    pub(crate) fractions: Vec<f64>,
    /// Tissue classes from the input file, separated by commas; all of them if omitted.
    #[arg(long, value_delimiter = ',')]
    pub(crate) tissue: Vec<String>,
    #[arg(long, default_value = "data/brain_7t.csv", conflicts_with = "t1_ms")]
    pub(crate) input: PathBuf,
    /// Ignore the protons bound to tissue and use T1 and T2 only.
    #[arg(long)]
    pub(crate) one_pool: bool,
    /// Bound-pool absorption lineshape: lorentz (default, Bloch-McConnell), super-lorentz or
    /// generalized-bloch.
    #[arg(long, value_enum, default_value_t = LineshapeArg::Lorentz, conflicts_with_all = ["one_pool", "t1_ms"])]
    pub(crate) lineshape: LineshapeArg,
    /// Override bound-pool T2b in microseconds (default from input table, or 12 us for super-lorentz).
    #[arg(long, conflicts_with_all = ["one_pool", "t1_ms"])]
    pub(crate) t2b_us: Option<f64>,
    /// Optional chemical-shift offset of the bound macromolecular pool in ppm (e.g. -2.34 for
    /// asymmetric brain MT; default 0).
    #[arg(long, allow_hyphen_values = true, conflicts_with_all = ["one_pool", "t1_ms"])]
    pub(crate) bound_offset_ppm: Option<f64>,
    /// Target NMR nucleus (h1, f19, p31, na23, c13).
    #[arg(long, default_value = "h1")]
    pub(crate) nucleus: String,
    /// One water pool with this T1 instead of the tissues of the input file. Needs --t2-ms.
    #[arg(long, requires = "t2_ms", conflicts_with = "tissue")]
    pub(crate) t1_ms: Option<f64>,
    #[arg(long, requires = "t1_ms")]
    pub(crate) t2_ms: Option<f64>,
    /// T2* for --t1-ms; equal to T2 if omitted.
    #[arg(long, requires = "t1_ms")]
    pub(crate) t2star_ms: Option<f64>,
    /// Transmit field relative to nominal: one value or start:stop:step.
    #[arg(long, default_value = "1")]
    pub(crate) b1: String,
    /// Hz that the tissue lies above the centre frequency: one value, start:stop:step, or several of those with commas. With a range for either of the two, the
    /// outcome is a table with one row per combination.
    #[arg(long, default_value = "0", allow_hyphen_values = true)]
    pub(crate) b0: String,
    /// Profile of stationary water at x,y,z in mm from isocentre. Repeat for more voxels.
    /// Requires --t1-ms, --t2-ms and --cycles 1, with at most one common gradient axis during RF.
    #[arg(long, requires_all = ["t1_ms", "t2_ms", "cycles"], allow_hyphen_values=true,
          conflicts_with_all = ["tissue","one_pool","t2star_ms","spins","resolve_frequencies","frequency_line",
            "refine","velocity","diffusion_um2_ms","summary","images_only","all_echoes","all_samples","partial"])]
    pub(crate) at: Vec<String>,
    /// Number of spins in the voxel, a power of two. Without it the number starts at 256 and
    /// grows until two runs agree; with it nothing is checked.
    #[arg(long)]
    pub(crate) spins: Option<usize>,
    /// For T2* shorter than T2, use a frequency per spin. Checked runs start
    /// at 65536 spins. With --spins the requested size is still unchecked.
    #[arg(long)]
    pub(crate) resolve_frequencies: bool,
    /// Work all offsets of B0 out together for T2* shorter than T2, from one line of frequencies per
    /// transmit field. Pays off from some tens of offsets. The result is checked for the step of the
    /// line and the places of the spins; an offset that the line cannot settle takes the usual way.
    /// With =auto five offsets of a row first get a quick look, and per tissue and transmit field the
    /// line is only used where it should be the cheaper of the two.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, value_name = "WHEN",
          default_missing_value = "always", conflicts_with_all = ["spins", "all_samples"])]
    pub(crate) frequency_line: Option<LineArg>,
    /// For difficult nulls, try up to 4194304 spins or four finer steps on the frequency line.
    #[arg(long, conflicts_with = "spins")]
    pub(crate) refine: bool,
    /// Run this many cycles from rest instead of going on to the steady state.
    #[arg(long)]
    pub(crate) cycles: Option<usize>,
    /// Velocity of every spin in m/s along x,y,z, from its place at the start. Needs --cycles.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true, requires = "cycles")]
    pub(crate) velocity: Vec<f64>,
    /// Free diffusion of every spin in um^2/ms (10^-9 m^2/s), as a random walk. Needs --cycles.
    #[arg(long, requires = "cycles")]
    pub(crate) diffusion_um2_ms: Option<f64>,
    /// A few numbers per image instead of every readout, with warnings. Needs the definitions
    /// TrainLength and CenterEcho.
    #[arg(long, conflicts_with = "raw")]
    pub(crate) summary: bool,
    /// Return full precision at the image centres only. All readouts still
    /// take part in the convergence checks and retain their metadata.
    #[arg(long, conflicts_with = "summary")]
    pub(crate) images_only: bool,
    /// Keep the phase of spatial encoding: the sum over the spins as a coil receives it.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Field strength in tesla, for frequency offsets given in ppm.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Integrate RF pulses in the full laboratory frame without the Rotating-Wave Approximation
    /// (captures Bloch-Siegert counter-rotating shift at ultra-low field B0 <= 0.1 T).
    #[arg(long)]
    pub(crate) lab_frame: bool,
    /// Include additional echo paths found at nominal and requested B1/B0 fields.
    /// Each has its own readout with the event number (`adc`) and whether it is the echo
    /// returned without this option (`primary`). This does not sample the whole ADC.
    #[arg(long)]
    pub(crate) all_echoes: bool,
    /// Return every ADC sample once, in acquisition order, with its event number
    /// and the primary sample marked. Requires --raw to retain the spatial phase.
    #[arg(long, requires = "raw", conflicts_with_all = ["all_echoes", "images_only", "summary"])]
    pub(crate) all_samples: bool,
    #[command(flatten)]
    pub(crate) given: GivenArgs,
    /// Go on when a tissue at some field has no settled answer: it is left out of that row and
    /// named under `unsettled`, so that only that one needs another run.
    #[arg(long)]
    pub(crate) partial: bool,
    /// Memory budget in MiB per run for the lattice and partial sums. Counts 32 bytes per spin
    /// even when generated on demand. Several runs can overlap, with additional workspace and caches.
    #[arg(long, default_value_t = signal::MAX_BYTES >> 20)]
    pub(crate) max_memory_mb: usize,
    /// Optional GIRF / eddy-current model JSON applied to the Pulseq gradients before simulation.
    #[arg(long)]
    pub(crate) gradient_model: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) rf_chain: crate::common::RfChainArgs,
    /// Optional nonlinear gradient / higher-order B0 field model JSON applied at each --at position.
    #[arg(long, requires = "at")]
    pub(crate) field_model: Option<PathBuf>,
    /// Optional time-dependent 3D motion model JSON applied during RF and gradients (needs --cycles).
    /// With --at each place moves as the model says there; without it the voxel lies at the isocentre.
    /// The receiver follows the place at time zero, whereas with --velocity it follows the spin: the
    /// two differ by the phase of the readout gradient over the displacement, and agree with --raw.
    #[arg(long, requires = "cycles", conflicts_with = "velocity")]
    pub(crate) motion: Option<PathBuf>,
    /// Include concomitant (Maxwell) fields at each requested --at position.
    #[arg(long, requires = "at")]
    pub(crate) concomitant: bool,
    /// Coil symmetry factor alpha in [0, 1] for --concomitant (0.5 = symmetric coil).
    #[arg(long, default_value_t = 0.5, requires = "concomitant")]
    pub(crate) concomitant_alpha: f64,
    /// Evaluate batched `(b1, b0)` spin ensembles on Apple Silicon Metal GPU (`--features metal`).
    /// Every spin of a tissue has one frequency there, so it takes no tissue with T2* shorter than T2.
    #[arg(long, requires = "cycles", conflicts_with_all = ["at", "confidence", "sensitivity", "motion", "summary",
          "images_only", "partial", "refine", "frequency_line", "resolve_frequencies", "velocity",
          "diffusion_um2_ms", "lab_frame", "max_memory_mb"])]
    pub(crate) metal: bool,
}

fn signal_tissues(
    a: &SignalArgs,
    input: &std::path::Path,
) -> Result<Vec<(String, tissue::Tissue)>, Error> {
    if let (Some(t1), Some(t2)) = (a.t1_ms, a.t2_ms) {
        let star = a.t2star_ms.unwrap_or(t2);
        if ![t1, t2, star].iter().all(|t| t.is_finite() && *t > 0.0) || star > t2 {
            return Err(
                Kind::Usage.error("T1, T2 and T2* must be positive, and T2* not longer than T2")
            );
        }
        let water = tissue::Tissue::water(1.0, t1 * 1e-3, t2 * 1e-3, star * 1e-3);
        return Ok(vec![("custom".into(), water)]);
    }
    let all = tissue::load(input)?;
    let names: Vec<String> =
        if a.tissue.is_empty() { all.keys().cloned().collect() } else { a.tissue.clone() };
    if let Some(t2b) = a.t2b_us
        && !(t2b.is_finite() && t2b * 1e-6 >= vlab::mt::SHORTEST_T2_BOUND)
    {
        return Err(Kind::Usage.error("t2b-us must be finite and at least 1 us"));
    }
    let gamma = vlab::Nucleus::from_name(&a.nucleus)?.gamma_hz_per_t()?;
    let bound_offset_hz = match a.bound_offset_ppm {
        Some(ppm) => {
            if !ppm.is_finite() {
                return Err(Kind::Usage.error("bound-offset-ppm must be finite"));
            }
            ppm * 1e-6 * gamma * a.field
        }
        None => 0.0,
    };
    names
        .into_iter()
        .map(|n| {
            let t =
                *all.get(&n).ok_or_else(|| Kind::Usage.error(format!("unknown tissue '{n}'")))?;
            let mut t =
                if a.one_pool { tissue::Tissue::water(t.m0, t.t1, t.t2, t.t2star) } else { t };
            if t.pools.has_bound() {
                if let Some(t2b) = a.t2b_us {
                    t.pools.t2_bound = t2b * 1e-6;
                } else if a.lineshape == LineshapeArg::SuperLorentz {
                    t.pools.t2_bound = vlab::mt::DEFAULT_SUPER_LORENTZ_T2B_S;
                }
                t.pools.bound_freq_offset_hz = bound_offset_hz;
            }
            Ok((n, t))
        })
        .collect()
}

/// One value of the transmit field and of the off-resonance, with the outcome per tissue.
struct Row {
    b1: f64,
    b0: f64,
    tissues: Vec<Outcome>,
}

/// Aliases share the computed signal. Each outcome keeps its own name,
/// water content and context for any error in a partial row.
type Measurement = Result<Arc<measure::Measured>, Error>;
type Outcome = (String, f64, Measurement);

fn keep_centres(m: &mut measure::Measured, program: &signal::Program) {
    m.signal.transverse = program.images.iter().map(|&i| m.signal.transverse[i]).collect();
    m.signal.longitudinal = Vec::new();
    if let Some(gap) = &mut m.gap {
        *gap = program.images.iter().map(|&i| gap[i]).collect();
    }
}

/// Tissue labels and proton density enter only when reporting the results.
/// Keep the exact bits of every model parameter for scheduling and reuse.
fn tissue_key(t: &tissue::Tissue) -> [u64; 10] {
    let p = t.pools;
    [
        t.t1,
        t.t2,
        t.t2star,
        p.bound_fraction,
        p.k_bound_to_water,
        p.r1_water,
        p.r1_bound,
        p.t2_water,
        p.t2_bound,
        p.bound_freq_offset_hz + 0.0,
    ]
    .map(f64::to_bits)
}

fn unique_tissues(tissues: &[(String, tissue::Tissue)]) -> (Vec<tissue::Tissue>, Vec<usize>) {
    let mut keys = HashMap::new();
    let mut unique = Vec::new();
    let indices = tissues
        .iter()
        .map(|(_, t)| {
            *keys.entry(tissue_key(t)).or_insert_with(|| {
                unique.push(*t);
                unique.len() - 1
            })
        })
        .collect();
    (unique, indices)
}

fn pair(v: (f64, f64), scale: f64) -> [f64; 2] {
    [v.0 * scale, v.1 * scale]
}

/// Everything there is to know about one row.
fn full(program: &signal::Program, row: &Row, images_only: bool) -> Value {
    let tissue = |(name, m0, m): &Outcome| {
        let m = m.as_ref().ok()?;
        let samples = &m.signal.transverse;
        let images: Vec<_> = if images_only {
            samples.iter().map(|&v| pair(v, *m0)).collect()
        } else {
            program.images.iter().map(|&i| pair(samples[i], *m0)).collect()
        };
        let mut value = json!({
            "m0": m0,
            "spins": m.spins,
            "own_frequencies": m.own_frequencies,
            "difference_between_runs": m.difference,
            "status": if m.difference.is_some() { "converged" } else { "estimated" },
            "images": images,
        });
        if m.line {
            value["frequency_line"] = true.into();
        }
        if m.positions_per_frequency > 1 {
            value["positions_per_frequency"] = m.positions_per_frequency.into();
        }
        if m.folded {
            value["folded"] = true.into();
        }
        if let Some(count) = m.phase_histories {
            value["phase_histories"] = count.into();
            if m.positions_per_frequency > 1 {
                value["paired_walks"] = true.into();
                value["frequencies_first_grid"] =
                    (m.spins / (m.positions_per_frequency / 2)).into();
            }
        }
        if let Some(gap) = &m.gap {
            let gaps: Vec<_> = if images_only {
                gap.iter().map(|&v| pair(v, *m0)).collect()
            } else {
                program.images.iter().map(|&i| pair(gap[i], *m0)).collect()
            };
            value["images_between_runs"] = json!(gaps);
        }
        if !images_only {
            value["signal"] = m.signal.transverse.iter().map(|&v| json!(pair(v, *m0))).collect();
            value["longitudinal"] = json!(m.signal.longitudinal);
        }
        Some((name.clone(), value))
    };
    let tissues: serde_json::Map<_, _> = row.tissues.iter().filter_map(tissue).collect();
    let mut value = json!({"b1": row.b1, "b0_hz": row.b0});
    value["tissues"] = Value::Object(tissues);
    value
}

/// Four digits are enough to judge a design, and take little room.
fn short(v: f64) -> f64 {
    format!("{v:.3e}").parse::<f64>().expect("a number that was just written") + 0.0
}

/// A few numbers per image. `nominal` is the row without any disturbance, if there is one.
fn brief(program: &signal::Program, row: &Row, nominal: Option<&Row>) -> Value {
    let tissues: serde_json::Map<_, _> = (row.tissues.iter().enumerate())
        .map(|(i, (name, m0, m))| {
            let Ok(m) = m else { return (name.clone(), Value::Null) };
            let images = summary::images(program, &m.signal);
            let list =
                |f: &dyn Fn(&summary::Image) -> Value| images.iter().map(f).collect::<Value>();
            // Anything below a millionth is rounding and would only take room.
            let rounded = |v| pair(v, *m0).map(|v| short((v * 1e6).round() / 1e6));
            let mut value = json!({
                "status": if m.difference.is_some() { "converged" } else { "estimated" },
                "signal": list(&|m| json!(rounded(m.center))),
                "first": list(&|m| json!(rounded(m.first))),
                "last": list(&|m| json!(rounded(m.last))),
                "width_mm": list(&|m| json!(m.width.map(|w| short(w * 1e3)))),
                "widening": list(&|m| json!(m.widening.map(short))),
            });
            if let Some(Ok(nominal)) = nominal.map(|n| &n.tissues[i].2) {
                // Sizes only: an offset turns every image by some phase, which costs no signal.
                let was = &nominal.signal.transverse;
                let kept = images.iter().zip(&program.images).map(|(now, &i)| {
                    let (a, b) = (now.center, was[i]);
                    let size = b.0.hypot(b.1);
                    (size > 1e-6).then(|| short(a.0.hypot(a.1) / size))
                });
                value["of_nominal"] = kept.collect::<Vec<_>>().into();
            }
            (name.clone(), value)
        })
        .collect();
    let mut value = json!({"b1": row.b1, "b0_hz": row.b0});
    value["tissues"] = Value::Object(tissues);
    value
}

/// Signs that an outcome rests on something other than what the design intends.
fn warnings(program: &signal::Program, rows: &[Row]) -> Vec<String> {
    let mut out = vec![];
    let odd: Vec<usize> =
        (0..program.readouts.len()).filter(|&i| !program.readouts[i].expected).collect();
    if let Some(first) = odd.first() {
        out.push(format!(
            "{} of {} readouts measure another echo than the uses of the pulses predict; the first is \
             number {first}, counted from 0",
            odd.len(),
            program.readouts.len()
        ));
    }
    let every = || rows.iter().flat_map(|r| r.tissues.iter().map(move |t| (r, &t.0, &t.2)));
    let mut failed = every().filter_map(|(_, _, m)| m.as_ref().err());
    if let Some(first) = failed.next() {
        out.push(format!(
            "{} outcomes are null: no trustworthy answer. {first}",
            1 + failed.count()
        ));
    }
    let all = || every().filter_map(|(r, name, m)| Some((r, name, m.as_ref().ok()?)));
    if all().any(|(_, _, m)| m.difference.is_none()) {
        out.push("the number of spins is fixed, so nothing was checked".into());
    }
    let worst = all()
        .filter_map(|(r, name, m)| Some((m.difference?, r, name)))
        .max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((d, r, name)) = worst.filter(|w| w.0 > measure::AGREEMENT / 2.0) {
        out.push(format!(
            "two runs differ by {:.2}% for {name} at B1 {} and B0 {} Hz; above {}% there is no answer",
            d * 100.0,
            r.b1,
            r.b0,
            measure::AGREEMENT * 100.0
        ));
    }
    let own = all().filter(|(_, _, m)| m.own_frequencies).count();
    if own > 0 {
        out.push(format!(
            "in {own} of {} outcomes the spread of frequencies behind T2* does more than damp the \
             echo: stored, unspoiled or long driven magnetisation counts",
            all().count()
        ));
    }
    out
}

fn readout(a: &SignalArgs, r: &signal::Readout) -> Value {
    let mut v = json!({
        "time_ms": r.time * 1e3,
        "echo_time_ms": r.echo_time * 1e3,
        "dephasing_time_ms": r.dephasing_time * 1e3,
        "k_per_m": r.k,
        "first_moment_cycles_s_per_m": r.first_moment,
        "expected_echo": r.expected,
    });
    if a.all_echoes || a.all_samples {
        v["adc"] = r.adc.into();
        v["primary"] = r.primary.into();
    }
    v
}

fn water_profile(
    a: &SignalArgs,
    seq: &seq::Sequence,
    nucleus: vlab::Nucleus,
    text: &str,
    fields: &[(f64, f64)],
    motion: Option<&MotionModel>,
) -> Result<Value, Error> {
    let (Some(t1), Some(t2), Some(1)) = (a.t1_ms, a.t2_ms, a.cycles) else {
        return Err(Kind::Usage.error("a profile with --at needs --t1-ms, --t2-ms and --cycles 1"));
    };
    let mm = a.at.iter().map(|p| compartments::triple(p)).collect::<Result<Vec<_>, _>>()?;
    let nonlinear: Option<NonlinearFields> = json_file(&a.field_model)?;
    if let Some(nl) = &nonlinear {
        nl.validate()?;
    }
    if a.concomitant || nonlinear.is_some() || motion.is_some() {
        let conc = if a.concomitant {
            Some(Concomitant::new(a.field, a.concomitant_alpha)?)
        } else {
            None
        };
        let hardware = HardwareContext {
            girf: None,
            nonlinear: nonlinear.as_ref(),
            motion,
            concomitant: conc,
            ..Default::default()
        };
        let limit_bytes = a.max_memory_mb.saturating_mul(1 << 20);
        if a.lab_frame {
            return Err(Kind::Refused.error(
                "--lab-frame is not supported with --at; omit --at to run lab-frame Bloch in vlab signal",
            ));
        }
        let parallel = fields.len().min(rayon::current_num_threads());
        let mut profiles = Vec::with_capacity(mm.len());
        let mut working_bytes = 0usize;
        let mut max_field_bytes = 0usize;
        for &point in &mm {
            let r_m = point.map(|x| x * 1e-3);
            let local_seq =
                hardware.apply_at_voxel(seq, r_m, true, Some(1))?.scaled_for_nucleus(nucleus)?;
            let prof = signal::profile::Profile::new(&local_seq, t1 * 1e-3, t2 * 1e-3, !a.raw)
                .map_err(|e| in_file(&a.file, e))?;
            working_bytes = working_bytes.saturating_add(prof.working_bytes());
            max_field_bytes = max_field_bytes.max(prof.field_bytes());
            let table_bytes = mm.len().saturating_mul(fields.len()).saturating_mul(
                512_usize.saturating_add(prof.program().readouts.len().saturating_mul(128)),
            );
            let total_bytes = working_bytes
                .saturating_add(max_field_bytes.saturating_mul(parallel))
                .saturating_add(table_bytes);
            if total_bytes > limit_bytes {
                return Err(Kind::Refused.error("water profile exceeds --max-memory-mb"));
            }
            profiles.push((point, r_m, prof));
        }
        let ref_prof = &profiles[0].2;
        let program = ref_prof.program();
        let calculate = |&(b1, b0): &(f64, f64)| -> Result<Value, Error> {
            let mut places = Vec::with_capacity(profiles.len());
            for (point, r_m, prof) in &profiles {
                let v = prof.field(b1, b0)?.at(*r_m)?;
                places.push(
                    json!({"at_mm": point, "signal": v.signal, "max_spatial_change": v.error}),
                );
            }
            Ok(json!({"b1": b1, "b0_hz": b0, "places": places}))
        };
        let table = fields.par_iter().map(calculate).collect::<Result<Vec<_>, _>>()?;
        let mut out = json!({
            "file": a.file, "sha256": format!("{:x}", Sha256::digest(text)),
            "vlab": env!("CARGO_PKG_VERSION"), "pools": 1, "cycles_run": 1,
            "unit": "signal per voxel relative to equilibrium, [real, imaginary]",
            "spins_per_voxel": ref_prof.spins(), "image_readouts": program.images,
            "readouts": program.readouts.iter().map(|r| readout(a, r)).collect::<Vec<_>>(),
        });
        if a.concomitant {
            out["concomitant"] = json!({"b0_t": a.field, "alpha": a.concomitant_alpha});
        }
        if let Some(nl) = &nonlinear {
            out["field_model"] = json!({"name": nl.name, "source": nl.source});
        }
        write_rows(&mut out, table);
        return Ok(out);
    }
    if a.lab_frame {
        return Err(Kind::Refused.error(
            "--lab-frame is not supported with --at; omit --at to run lab-frame Bloch in vlab signal",
        ));
    }
    let scaled_seq = seq.scaled_for_nucleus(nucleus)?;
    let profile = signal::profile::Profile::new(&scaled_seq, t1 * 1e-3, t2 * 1e-3, !a.raw)
        .map_err(|e| in_file(&a.file, e))?;
    let program = profile.program();
    // Bound the quadratures and result table before expanding the field grid.
    let parallel = fields.len().min(rayon::current_num_threads());
    let bytes =
        profile
            .working_bytes()
            .saturating_add(profile.field_bytes().saturating_mul(parallel))
            .saturating_add(mm.len().saturating_mul(fields.len()).saturating_mul(
                512_usize.saturating_add(program.readouts.len().saturating_mul(128)),
            ));
    if bytes > a.max_memory_mb.saturating_mul(1 << 20) {
        return Err(Kind::Refused.error("water profile exceeds --max-memory-mb"));
    }
    let calculate = |&(b1, b0): &(f64, f64)| -> Result<Value, Error> {
        let mut places = Vec::with_capacity(mm.len());
        let field = profile.field(b1, b0)?;
        for &point in &mm {
            let v = field.at(point.map(|x| x * 1e-3))?;
            places.push(json!({"at_mm": point, "signal": v.signal, "max_spatial_change": v.error}));
        }
        Ok(json!({"b1":b1,"b0_hz":b0,"places":places}))
    };
    let table = fields.par_iter().map(calculate).collect::<Result<Vec<_>, _>>()?;
    let mut out = json!({
        "file": a.file, "sha256": format!("{:x}", Sha256::digest(text)),
        "vlab": env!("CARGO_PKG_VERSION"), "pools": 1, "cycles_run":1,
        "unit": "signal per voxel relative to equilibrium, [real, imaginary]",
        "spins_per_voxel":profile.spins(), "image_readouts":program.images,
        "readouts":program.readouts.iter().map(|r| readout(a,r)).collect::<Vec<_>>(),
    });
    write_rows(&mut out, table);
    Ok(out)
}

fn write_rows(out: &mut Value, mut table: Vec<Value>) {
    let fields = out.as_object_mut().expect("just made as an object");
    match table.len() {
        1 => fields.append(table[0].as_object_mut().expect("just made as an object")),
        _ => _ = fields.insert("table".into(), table.into()),
    }
}

/// The sequence as the scanner plays it, and what the outcome has to say about it.
struct Loaded {
    sequence: seq::Sequence,
    nucleus: vlab::Nucleus,
    /// Of the text of the file.
    hash: String,
    girf_hash: Option<String>,
    motion: Option<MotionModel>,
    /// What the file asks for that this command does not do.
    notes: Vec<String>,
    /// The models that changed the sequence.
    models: serde_json::Map<String, Value>,
}

fn load(a: &SignalArgs, text: &str) -> Result<Loaded, Error> {
    let nucleus = vlab::Nucleus::from_name(&a.nucleus)?;
    let mut sequence = a.given.sequence_for_nucleus(&a.file, text, a.field, nucleus)?;
    let mut notes: Vec<String> = Vec::new();
    let unapplied_sd = sequence.soft_delay_hints();
    if !unapplied_sd.is_empty() {
        notes.push(format!(
            "sequence contains Pulseq SOFT_DELAY extensions ({}) evaluated at nominal block durations; pass --soft-delay HINT=MS to override",
            unapplied_sd.join(", ")
        ));
    }
    if sequence.has_triggers() {
        notes.push(
            "sequence contains Pulseq TRIGGERS extensions that are not gated in vlab signal".into(),
        );
    }
    let mut models = serde_json::Map::new();
    let mut girf_hash = None;
    if let Some(p) = &a.gradient_model {
        let raw = read(p)?;
        let model: GradientModel =
            serde_json::from_str(&raw).map_err(|e| in_file(p, Kind::File.error(e.to_string())))?;
        sequence = model.apply(&sequence)?;
        let hash = format!("{:x}", Sha256::digest(&raw));
        let entry = json!({"name": model.name, "source": model.source, "sha256": hash});
        models.insert("gradient_model".into(), entry);
        girf_hash = Some(hash);
    }
    if a.rf_chain.is_active() {
        notes.extend(a.rf_chain.delay_note(&sequence));
        sequence = a.rf_chain.apply(&sequence, None)?;
    }
    if let Some(chain) = a.rf_chain.report() {
        models.insert("rf_chain".into(), chain);
    }
    let mut motion = None;
    if let Some(mp) = &a.motion {
        let raw = read(mp)?;
        let mot: MotionModel =
            serde_json::from_str(&raw).map_err(|e| in_file(mp, Kind::File.error(e.to_string())))?;
        mot.validate()?;
        let entry = json!({"file": mp, "sha256": format!("{:x}", Sha256::digest(&raw))});
        models.insert("motion".into(), entry);
        motion = Some(mot);
    }
    let hash = format!("{:x}", Sha256::digest(text));
    Ok(Loaded { sequence, nucleus, hash, girf_hash, motion, notes, models })
}

impl Loaded {
    /// The choices that make this outcome another one than that of the file with the defaults.
    /// Every way of working it out reports them.
    fn label(&self, a: &SignalArgs, out: &mut Value) {
        if a.lineshape != LineshapeArg::Lorentz {
            out["lineshape"] = a.lineshape.label().into();
        }
        if a.lab_frame {
            out["lab_frame"] = true.into();
        }
        if let Some(t2b) = a.t2b_us {
            out["t2b_us"] = t2b.into();
        }
        if self.nucleus != vlab::Nucleus::H1 {
            out["nucleus"] = a.nucleus.as_str().into();
        }
        if let Some(ppm) = a.bound_offset_ppm {
            out["bound_offset_ppm"] = ppm.into();
        }
        if let Some(given) = a.given.report() {
            out["given"] = given;
        }
        if !self.notes.is_empty() {
            out["sequence_notes"] = json!(self.notes);
        }
        out.as_object_mut().expect("just made as an object").extend(self.models.clone());
    }

    /// Names everything that sets the sequence, for measurements kept between runs.
    fn cache_key(&self, a: &SignalArgs) -> Result<String, Error> {
        let mut key = match &self.girf_hash {
            Some(gh) => format!("{:x}", Sha256::digest(format!("{}:{gh}", self.hash))),
            None => self.hash.clone(),
        };
        if let Some(given) = a.given.report() {
            key = format!("{:x}", Sha256::digest(format!("{key}:{given}")));
        }
        if self.nucleus != vlab::Nucleus::H1 {
            let g = self.nucleus.gamma_hz_per_t()?;
            key = format!("{:x}", Sha256::digest(format!("{key}:nuc={}", g.to_bits())));
        }
        if a.rf_chain.is_active() {
            let rc = &a.rf_chain;
            let chain = format!(
                "{key}:rfc={}:{}:{}:{}:{}",
                rc.rf_grad_delay_us.to_bits(),
                rc.rf_compression_ut.map_or(0, f64::to_bits),
                rc.rf_am_pm_deg.to_bits(),
                rc.rf_droop_frac.to_bits(),
                rc.rf_droop_tau_ms.to_bits()
            );
            key = format!("{:x}", Sha256::digest(chain));
        }
        Ok(key)
    }
}

fn program(
    a: &SignalArgs,
    sequence: &seq::Sequence,
    fields: &[(f64, f64)],
) -> Result<signal::Program, Error> {
    let program = if a.all_samples {
        signal::Program::with_all_samples(sequence)
    } else if a.all_echoes {
        signal::Program::with_echoes_at(sequence, fields)
    } else {
        signal::Program::new(sequence)
    }
    .map_err(|e| in_file(&a.file, e))?;
    if (a.summary || a.images_only) && program.images.is_empty() {
        let flag = if a.summary { "--summary" } else { "--images-only" };
        let why = format!("{flag} needs the definitions TrainLength and CenterEcho");
        return Err(in_file(&a.file, Kind::Refused.error(why)));
    }
    Ok(program)
}

/// The tissues to work out, with those of --confidence-input behind those of --input, and how many
/// one input holds.
fn all_tissues(a: &SignalArgs) -> Result<(Vec<(String, tissue::Tissue)>, usize), Error> {
    let mut tissues = signal_tissues(a, &a.input)?;
    let width = tissues.len();
    if a.confidence
        && (width == 0
            || (!a.fractions.is_empty() && width < 2)
            || a.fractions.iter().any(|f| !(0.0..=1.0).contains(f)))
    {
        return Err(Kind::Usage.error("fractions need two tissues and values in [0,1]"));
    }
    for (i, path) in a.confidence_input.iter().enumerate() {
        let more = signal_tissues(a, path)?;
        if more.len() != width || more.iter().zip(&tissues).any(|(x, y)| x.0 != y.0) {
            return Err(Kind::Usage.error("confidence CSVs need matching tissue labels"));
        }
        tissues.extend(more.into_iter().map(|(name, t)| (format!("{}@{}", name, i + 1), t)));
    }
    if a.confidence
        && tissues.iter().map(|t| &t.0).collect::<std::collections::HashSet<_>>().len()
            != tissues.len()
    {
        return Err(Kind::Usage.error("duplicate tissue labels in confidence scenarios"));
    }
    let bound = tissues.iter().any(|(_, t)| t.pools.has_bound());
    for (given, flag) in [
        (a.t2b_us.is_some(), "--t2b-us"),
        (a.bound_offset_ppm.is_some(), "--bound-offset-ppm"),
        (a.lineshape != LineshapeArg::Lorentz, "--lineshape"),
    ] {
        if given && !bound {
            return Err(Kind::Usage.error(format!(
                "{flag} changes nothing here: none of these tissues has a pool of bound protons"
            )));
        }
    }
    if a.lab_frame && bound {
        return Err(Kind::Refused
            .error("the laboratory frame has no pool of bound protons; pass --one-pool as well"));
    }
    Ok((tissues, width))
}

/// What every field and tissue have in common.
fn common_settings(a: &SignalArgs, cycles: Option<usize>) -> Result<signal::Settings, Error> {
    let velocity = match a.velocity[..] {
        [] => [0.0; 3],
        [x, y, z] => [x, y, z],
        _ => return Err(Kind::Usage.error("--velocity takes three numbers: vx,vy,vz in m/s")),
    };
    Ok(signal::Settings {
        cycles,
        velocity,
        diffusion: a.diffusion_um2_ms.unwrap_or(0.0) * 1e-9,
        demodulate: !a.raw,
        max_bytes: a.max_memory_mb.saturating_mul(1 << 20),
        refine: a.refine,
        resolve_frequencies: a.resolve_frequencies,
        lineshape: a.lineshape.into_mt(),
        lab_frame: a.lab_frame,
        field_t: a.field,
        ..Default::default()
    })
}

pub(super) fn run_signal(a: &SignalArgs) -> Result<Value, Error> {
    let text = read(&a.file)?;
    let mut loaded = load(a, &text)?;
    let fields = fields(&a.b1, &a.b0)?;
    if !a.at.is_empty() {
        let motion = loaded.motion.as_ref();
        let mut out = water_profile(a, &loaded.sequence, loaded.nucleus, &text, &fields, motion)?;
        loaded.label(a, &mut out);
        return Ok(out);
    }
    let mut cycles = a.cycles;
    if let Some(mot) = &loaded.motion {
        loaded.sequence =
            mot.apply_to_sequence(&loaded.sequence, [0.0; 3], a.cycles.unwrap_or(1))?;
        cycles = Some(1);
    }
    let program = program(a, &loaded.sequence.scaled_for_nucleus(loaded.nucleus)?, &fields)?;
    let (tissues, width) = all_tissues(a)?;
    let base = common_settings(a, cycles)?;
    let mut out = if a.metal {
        on_metal(a, &program, &tissues, &fields, &base)?
    } else if a.sensitivity {
        sensitivity(a, &program, &tissues, &base)?
    } else {
        let cache = cells::Cache::for_table(a, &loaded.cache_key(a)?);
        let rows = every_cell(a, &program, &tissues, &fields, &base, cache)?;
        return report(a, &loaded, &program, rows, width);
    };
    out["vlab"] = env!("CARGO_PKG_VERSION").into();
    out["file"] = json!(a.file);
    out["sha256"] = json!(loaded.hash);
    loaded.label(a, &mut out);
    Ok(out)
}

fn on_metal(
    a: &SignalArgs,
    program: &signal::Program,
    tissues: &[(String, tissue::Tissue)],
    fields: &[(f64, f64)],
    base: &signal::Settings,
) -> Result<Value, Error> {
    if let Some((name, _)) = tissues.iter().find(|(_, t)| t.t2star < t.t2) {
        return Err(Kind::Refused.error(format!(
            "{name}: --metal has no spread of frequencies, so it cannot use a T2* shorter than T2; omit --metal"
        )));
    }
    let spins = a.spins.unwrap_or(128);
    let settings: Vec<_> =
        fields.iter().map(|&(b1, b0)| signal::Settings { b1, b0, spins, ..*base }).collect();
    let cells: Vec<(&vlab::mt::TwoPool, &signal::Settings)> =
        settings.iter().flat_map(|set| tissues.iter().map(move |(_, t)| (&t.pools, set))).collect();
    let signals = signal::simulate_batch_metal(program, &cells)?;
    let table = fields.iter().zip(signals.chunks_exact(tissues.len())).map(|(&(b1, b0), row)| {
        let one = |((name, t), s): (&(String, tissue::Tissue), &signal::Signal)| {
            let scaled: Vec<[f64; 2]> = s.transverse.iter().map(|&v| pair(v, t.m0)).collect();
            let images: Vec<[f64; 2]> = program.images.iter().map(|&i| scaled[i]).collect();
            let value = json!({
                "m0": t.m0,
                "signal": scaled,
                "images": images,
                "longitudinal": s.longitudinal,
                "spins": spins,
                "backend": "metal_f32",
            });
            (name.clone(), value)
        };
        let tissues: serde_json::Map<_, _> = tissues.iter().zip(row).map(one).collect();
        json!({"b1": b1, "b0_hz": b0, "tissues": tissues})
    });
    let mut out = json!({"solver": "signal-metal", "image_readouts": program.images});
    write_rows(&mut out, table.collect());
    Ok(out)
}

fn sensitivity(
    a: &SignalArgs,
    program: &signal::Program,
    tissues: &[(String, tissue::Tissue)],
    base: &signal::Settings,
) -> Result<Value, Error> {
    let (b1_scales, b0_offsets_hz) = super::common::field_axes(&a.b1, &a.b0)?;
    let spec = vlab::sensitivity::ProtocolSensitivitySpec {
        b1_scales,
        b0_offsets_hz,
        nominal_b1_index: None,
        nominal_b0_index: None,
    };
    let rep =
        vlab::sensitivity::evaluate_protocol_sensitivity(program, tissues, base, &spec, a.spins)?;
    Ok(json!(rep))
}

/// Works out every tissue at every field.
fn every_cell(
    a: &SignalArgs,
    program: &signal::Program,
    tissues: &[(String, tissue::Tissue)],
    fields: &[(f64, f64)],
    base: &signal::Settings,
    cache: Option<cells::Cache>,
) -> Result<Vec<Row>, Error> {
    let (unique, indices) = unique_tissues(tissues);
    let preps: Vec<_> = unique.iter().map(|_| OnceLock::new()).collect();
    let lineshape = base.lineshape;
    // Parallelise over the outer `(field, tissue)` grid; Rayon work-stealing also fills all cores
    // when there is only one combination. In a table each tissue first goes through the middle
    // field; the others start at the number of spins it needed there, instead of climbing again.
    let middle = fields.len() / 2;
    let settings = |(b1, b0): (f64, f64), from: usize| signal::Settings { b1, b0, from, ..*base };
    let cells = fields.len() * unique.len();
    let slots = || -> Vec<OnceLock<Measurement>> { (0..cells).map(|_| OnceLock::new()).collect() };
    let lined = slots();
    let draw_line = |row: &[usize], ti: usize| {
        let t = &unique[ti];
        let offsets: Vec<f64> = row.iter().map(|&fi| fields[fi].1).collect();
        let prep = preps[ti].get_or_init(|| {
            signal::Prepared::with_options(program, &t.pools, lineshape, a.lab_frame, a.field)
        });
        let found = line::measure_line(prep, program, t, &settings(fields[row[0]], 0), &offsets);
        for (&fi, m) in row.iter().zip(found) {
            let Some(mut m) = m else { continue };
            if a.images_only {
                keep_centres(&mut m, program);
            }
            _ = lined[fi * unique.len() + ti].set(Ok(Arc::new(m)));
        }
    };
    let mut start = 0;
    let rows: Vec<Vec<usize>> = fields
        .chunk_by(|x, y| x.0.to_bits() == y.0.to_bits())
        .map(|part| {
            start += part.len();
            (start - part.len()..start).collect()
        })
        .collect();
    // One tissue and transmit field after another: a line keeps the threads busy by itself.
    let pairs: Vec<(usize, usize)> =
        (0..rows.len()).flat_map(|r| (0..unique.len()).map(move |ti| (r, ti))).collect();
    if a.frequency_line == Some(LineArg::Always) {
        pairs.iter().for_each(|&(r, ti)| draw_line(&rows[r], ti));
    }
    let looked = slots();
    if a.frequency_line == Some(LineArg::Auto) {
        // The middle of a row alone says too little: its ends can need 64 times as many spins.
        let looks: Vec<Vec<usize>> = (rows.iter())
            .map(|row| {
                let mut sorted = row.clone();
                sorted.sort_by(|&x, &y| fields[x].1.total_cmp(&fields[y].1));
                let count = row.len().min(line::LOOKS);
                (0..count).map(|i| sorted[i * (row.len() - 1) / (count - 1).max(1)]).collect()
            })
            .collect();
        let served = |ti: usize| line::width(&unique[ti], &settings(fields[0], 0)).is_some();
        let cells: Vec<(usize, usize)> = (pairs.iter())
            .filter(|&&(_, ti)| served(ti))
            .flat_map(|&(r, ti)| looks[r].iter().map(move |&fi| (fi, ti)))
            .collect();
        cells.par_iter().for_each(|&(fi, ti)| {
            let t = &unique[ti];
            let prep = preps[ti].get_or_init(|| {
                signal::Prepared::with_options(program, &t.pools, lineshape, a.lab_frame, a.field)
            });
            // A refusal comes back from the usual way, with its reason.
            if let Ok(Some(mut m)) = measure::first_look(prep, program, t, &settings(fields[fi], 0))
            {
                if a.images_only {
                    keep_centres(&mut m, program);
                }
                _ = looked[fi * unique.len() + ti].set(Ok(Arc::new(m)));
            }
        });
        for &(r, ti) in pairs.iter().filter(|&&(_, ti)| served(ti)) {
            let seen: Vec<usize> = (looks[r].iter())
                .filter_map(|&fi| looked[fi * unique.len() + ti].get()?.as_ref().ok())
                .map(|m| m.spins)
                .collect();
            let (open, spent) = (looks[r].len() - seen.len(), seen.iter().sum());
            let offsets: Vec<f64> = rows[r].iter().map(|&fi| fields[fi].1).collect();
            let set = settings(fields[rows[r][0]], 0);
            // Then the whole row comes from the line, so that its steps are those of one method.
            if line::pays_off(program, &unique[ti], &set, &offsets, looks[r].len(), open, spent) {
                draw_line(&rows[r], ti);
            }
        }
    }
    let job = |fi: usize, ti: usize, from: usize| -> Measurement {
        let index = fi * unique.len() + ti;
        if let Some(m) = lined[index].get().or_else(|| looked[index].get()) {
            return m.clone();
        }
        let t = &unique[ti];
        let set = settings(fields[fi], from);
        let cell = cache.as_ref().map(|c| c.cell(t, &set));
        if let Some(m) = cell.as_ref().and_then(|c| c.load(program, a.images_only)) {
            return Ok(Arc::new(m));
        }
        let prep = preps[ti].get_or_init(|| {
            signal::Prepared::with_options(program, &t.pools, lineshape, a.lab_frame, a.field)
        });
        let mut m = measure::measure_prepared(prep, program, t, &set, a.spins)?;
        if a.images_only {
            // Release the train as soon as the two grids have been compared.
            // Only the centres need to survive until the last field finishes.
            keep_centres(&mut m, program);
        }
        if let Some(cell) = cell {
            // A full or read-only cache must not invalidate a successful simulation.
            let _ = cell.save(&m, a.images_only);
        }
        Ok(Arc::new(m))
    };
    let first: Vec<_> = (0..unique.len()).into_par_iter().map(|ti| job(middle, ti, 0)).collect();
    let done: Vec<_> = (0..cells)
        .into_par_iter()
        .map(|index| {
            let (fi, ti) = (index / unique.len(), index % unique.len());
            if fi == middle {
                return first[ti].clone();
            }
            let from = match &first[ti] {
                Ok(m) if a.spins.is_none() => m.spins,
                _ => 0,
            };
            job(fi, ti, from)
        })
        .collect();
    drop(first);
    drop(preps);
    // Expand aliases and report errors in the requested field and tissue order.
    let mut rows = Vec::with_capacity(fields.len());
    for (&(b1, b0), results) in fields.iter().zip(done.chunks_exact(unique.len())) {
        let mut outcomes = Vec::with_capacity(tissues.len());
        for ((name, t), &i) in tissues.iter().zip(&indices) {
            let result = results[i]
                .clone()
                .map_err(|e| e.kind.error(format!("{name}, B1 {b1} and B0 {b0} Hz: {e}")));
            match result {
                Err(e) if !((a.summary || a.partial) && e.kind == Kind::Unsettled) => {
                    return Err(e);
                }
                m => outcomes.push((name.clone(), t.m0, m)),
            }
        }
        rows.push(Row { b1, b0, tissues: outcomes });
    }
    drop(done);
    // Nothing at all is an error, also for a summary.
    let outcomes = || rows.iter().flat_map(|r| &r.tissues);
    if outcomes().all(|t| t.2.is_err()) {
        let first = rows.iter_mut().flat_map(|r| r.tissues.drain(..)).find_map(|t| t.2.err());
        return Err(
            first.unwrap_or_else(|| Kind::Usage.error("no tissue and no field to work out"))
        );
    }
    Ok(rows)
}

fn report(
    a: &SignalArgs,
    loaded: &Loaded,
    program: &signal::Program,
    rows: Vec<Row>,
    width: usize,
) -> Result<Value, Error> {
    let mut out = json!({
        "file": a.file,
        "sha256": loaded.hash,
        "vlab": env!("CARGO_PKG_VERSION"),
        "pools": if a.one_pool || a.t1_ms.is_some() { 1 } else { 2 },
        "unit": "signal per voxel relative to cerebrospinal fluid at full magnetisation, [real, imaginary]",
    });
    loaded.label(a, &mut out);
    let voxel_span = program.voxel_span();
    if voxel_span != [1.0; 3] {
        out["voxel_span"] = json!(voxel_span.map(|s| s as u64));
    }
    if a.confidence {
        out["confidence"] = confidence::report(a, &rows, width, program)?;
    }
    let table: Vec<Value> = if a.summary {
        let image = |&i: &usize| {
            let r = &program.readouts[i];
            json!({
                "readout": i,
                "time_ms": short(r.time * 1e3),
                "echo_time_ms": short(r.echo_time * 1e3),
                "expected_echo": r.expected,
            })
        };
        out["images"] = program.images.iter().map(image).collect();
        out["train_length"] = program.trains[0].len().into();
        out["warnings"] = warnings(program, &rows).into();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let nominal = rows.iter().find(|r| rows.len() > 1 && near(r.b1, 1.0) && near(r.b0, 0.0));
        rows.iter().map(|r| brief(program, r, nominal)).collect()
    } else {
        out["image_readouts"] = json!(program.images);
        if !program.images.is_empty() && !a.all_echoes && !a.all_samples {
            out["trains"] = program
                .trains
                .iter()
                .zip(&program.images)
                .map(|(train, &center)| {
                    let start = train[0];
                    let stop = train[train.len() - 1] + 1;
                    let mut row = json!({"start":start,"stop":stop,"center":center});
                    if stop - start != train.len() {
                        row["stride"] = (train[1] - start).into();
                    }
                    row
                })
                .collect();
        }
        if a.partial {
            let open: Vec<Value> = (rows.iter())
                .flat_map(|r| r.tissues.iter().map(move |o| (r, o)))
                .filter_map(|(r, (name, _, m))| {
                    let e = m.as_ref().err()?;
                    Some(json!({"b1": r.b1, "b0_hz": r.b0, "tissue": name, "message": e.to_string()}))
                })
                .collect();
            out["unsettled"] = open.into();
        }
        out["readouts"] = program.readouts.iter().map(|r| readout(a, r)).collect();
        rows.into_iter().map(|r| full(program, &r, a.images_only)).collect()
    };
    // One combination stands on its own; more of them form a table.
    write_rows(&mut out, table);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_density_and_label_can_differ_for_shared_measurement() {
        let water = tissue::Tissue::water(1.0, 1.0, 0.06, 0.04);
        let mut other = water;
        other.t2star = water.t2star.next_up();
        let mut exchange = water;
        exchange.pools.k_bound_to_water = 1.0;
        let tissues = [
            ("a".into(), water),
            ("b".into(), other),
            ("c".into(), tissue::Tissue { m0: 0.4, ..water }),
            ("d".into(), exchange),
        ];
        let (unique, indices) = unique_tissues(&tissues);
        assert_eq!(unique.len(), 3);
        assert_eq!(indices, [0, 1, 0, 2]);
    }
}
