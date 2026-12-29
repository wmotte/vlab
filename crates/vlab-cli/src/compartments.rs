use crate::common::{GivenArgs, LineshapeArg, in_file, json_file, range, read, used_models};
use clap::Args;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{
    Value, json,
    ser::{Formatter, PrettyFormatter},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufWriter, Seek, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
};
use vlab::{
    compartment,
    error::{Error, Kind},
    hardware::{
        concomitant::Concomitant, girf::GradientModel, motion::MotionModel,
        nonlinear::NonlinearFields,
    },
    seq,
};

#[derive(Args)]
pub(crate) struct CompartmentArgs {
    /// Pulseq `.seq` file, or 'list' to show all presets from the parameter table.
    pub(crate) file: String,
    /// Named preset from the compartment table (e.g. glymphatic, bbb_gm, myelin_mt, cest_gm,
    /// micro_gm); 'list' shows them all.
    #[arg(long, conflicts_with = "model")]
    pub(crate) preset: Option<String>,
    /// Custom multi-compartment voxel model JSON file.
    #[arg(long, conflicts_with = "preset")]
    pub(crate) model: Option<PathBuf>,
    /// Compartment parameter table CSV.
    #[arg(long, default_value = "data/compartments.csv")]
    pub(crate) input: PathBuf,
    /// Transmit field relative to nominal: one value or start:stop:step.
    #[arg(long, default_value = "1")]
    pub(crate) b1: String,
    /// Off-resonance in Hz: one value or start:stop:step.
    #[arg(long, default_value = "0", allow_hyphen_values = true)]
    pub(crate) b0: String,
    /// Run this many cycles from rest instead of iterating to steady state.
    #[arg(long)]
    pub(crate) cycles: Option<usize>,
    /// Bound-pool absorption lineshape of a preset: lorentz (default) or super-lorentz.
    #[arg(long, value_enum, conflicts_with = "model")]
    pub(crate) lineshape: Option<LineshapeArg>,
    /// Override bound-pool T2b in microseconds (must be >= 1 us; defaults to table or 12 us for super-lorentz).
    #[arg(long, conflicts_with = "model")]
    pub(crate) t2b_us: Option<f64>,
    /// Optional tissue pH in [4.0, 9.0] for CEST presets (scales base-catalyzed exchange by 10^(pH-7)).
    #[arg(long, conflicts_with = "model")]
    pub(crate) ph: Option<f64>,
    /// Optional tissue temperature in degrees Celsius (default 37.0 C; scales Arrhenius CEST kinetics).
    #[arg(long, conflicts_with = "model")]
    pub(crate) temperature_c: Option<f64>,
    /// Preferred vessel or fibre axis `x,y,z` for anisotropic presets (default 0,0,1).
    #[arg(long, allow_hyphen_values = true, conflicts_with = "model")]
    pub(crate) axis: Option<String>,
    /// Cardiac phase in [0, 1) for pulsatile presets (0 = systole peak, 0.5 = diastole trough).
    #[arg(long, conflicts_with = "model")]
    pub(crate) cardiac_phase: Option<f64>,
    /// Respiratory phase in [0, 1) for pulsatile presets (0 = peak, 0.5 = trough).
    #[arg(long, conflicts_with = "model")]
    pub(crate) resp_phase: Option<f64>,
    /// Scale factor on the primary biological target parameter (default 1.0): exchange or
    /// mobility in the first presets, glutamate in cest_*, the width of the cell bodies in
    /// micro_gm, the share of the crossing bundle in micro_wm.
    #[arg(long, conflicts_with = "model")]
    pub(crate) target_scale: Option<f64>,
    /// Also compute contrast against a perturbed preset with this target_scale (e.g. 1.5).
    #[arg(long, conflicts_with_all = ["model", "concomitant", "field_model"])]
    pub(crate) contrast: Option<f64>,
    /// Also give the signal of the voxel at `x,y,z` in mm from the isocentre. Repeat it for more
    /// voxels. Then a pulse may select any slice.
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) at: Vec<String>,
    /// Keep the phase of spatial encoding instead of demodulating at k-space centre.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Field strength in tesla, for the frequency offsets of the file and of the preset. The
    /// relaxation times of a preset stay those of 7 T.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Target NMR nucleus (h1, f19, p31, na23, c13).
    #[arg(long, default_value = "h1")]
    pub(crate) nucleus: String,
    /// Optional GIRF / eddy-current model JSON applied to the Pulseq gradients before simulation.
    #[arg(long)]
    pub(crate) gradient_model: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) rf_chain: crate::common::RfChainArgs,
    /// Optional nonlinear gradient / higher-order B0 field model JSON applied at each --at position.
    #[arg(long, requires = "at")]
    pub(crate) field_model: Option<PathBuf>,
    /// Optional time-dependent 3D motion model JSON applied during RF and gradients (needs --cycles).
    #[arg(long, requires = "cycles")]
    pub(crate) motion: Option<PathBuf>,
    /// Include concomitant (Maxwell) fields at each requested --at position.
    #[arg(long, requires = "at")]
    pub(crate) concomitant: bool,
    /// Coil symmetry factor alpha in [0, 1] for --concomitant (0.5 = symmetric coil).
    #[arg(long, default_value_t = 0.5, requires = "concomitant")]
    pub(crate) concomitant_alpha: f64,
    /// Return unconverged compartment signals instead of refusing when state pruning exceeds 0.1%.
    #[arg(long)]
    pub(crate) allow_uncertain: bool,
    #[command(flatten)]
    pub(crate) given: GivenArgs,
}

// Match the ordinary pretty printer inside a surrounding object or array.
fn nested(out: &mut impl Write, value: &Value, depth: usize) -> io::Result<()> {
    let mut fmt = PrettyFormatter::new();
    for _ in 0..depth {
        fmt.begin_array(&mut io::sink())?;
    }
    value.serialize(&mut serde_json::Serializer::with_formatter(out, fmt))?;
    Ok(())
}

pub(super) fn write_table(
    out: &mut impl Write,
    meta: &Value,
    mut rows: fs::File,
) -> io::Result<()> {
    writeln!(out, "{{")?;
    for (i, (name, value)) in meta.as_object().expect("metadata").iter().enumerate() {
        if i > 0 {
            writeln!(out, ",")?;
        }
        write!(out, "  \"{name}\": ")?;
        if name == "table" {
            writeln!(out, "[")?;
            io::copy(&mut rows, out)?;
            write!(out, "\n  ]")?;
        } else {
            nested(out, value, 1)?;
        }
    }
    writeln!(out, "\n}}")
}

pub(super) fn triple(text: &str) -> Result<[f64; 3], Error> {
    let wrong = || Kind::Usage.error(format!("'{text}' is not a valid x,y,z triple"));
    let parts: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect::<Option<_>>()
        .ok_or_else(wrong)?;
    parts.try_into().map_err(|_| wrong())
}

fn parse_axis(text: &str) -> Result<[f64; 3], Error> {
    let v = crate::common::parse_vec3(text, "axis")?;
    if v == [0.0; 3] {
        return Err(Kind::Usage.error(format!("'{text}' is not a valid x,y,z axis")));
    }
    Ok(v)
}

/// Threads for `run_compartment`; 0 leaves it to rayon. Fields run side by side, but within one the
/// threads meet after every step. From about four threads they wait and wake more than they work:
/// EDGE with `micro_gm` took 1.8 s on 4 threads and 3.2 s on all 14 cores, for six times the CPU.
pub(super) fn threads(a: &CompartmentArgs) -> usize {
    if std::env::var_os("RAYON_NUM_THREADS").is_some_and(|v| !v.is_empty()) {
        return 0;
    }
    let count = |text: &str| range(text).map_or(1, |v| v.len());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    threads_for(count(&a.b1).saturating_mul(count(&a.b0)), cores)
}

fn threads_for(fields: usize, cores: usize) -> usize {
    fields.saturating_mul(2).saturating_add(2).min(cores)
}

/// Largest `q * radius` at which water between walls is still trusted.
const REACH: f64 = 2.0;
const FAR_REACH: &str = "restricted diffusion beyond q*radius = 2: the fast approximation does not \
                         hold; use an exact calculation for this geometry";

/// What was asked of a preset beyond its defaults, so that the output tells how to repeat it.
fn chosen(a: &CompartmentArgs) -> Option<Value> {
    let mut out = serde_json::Map::new();
    if let Some(line) = a.lineshape {
        out.insert("lineshape".into(), line.label().into());
    }
    if let Some(axis) = &a.axis {
        out.insert("axis".into(), axis.as_str().into());
    }
    let numbers = [
        ("cardiac_phase", a.cardiac_phase),
        ("resp_phase", a.resp_phase),
        ("target_scale", a.target_scale),
        ("t2b_us", a.t2b_us),
        ("ph", a.ph),
        ("field_t", (a.field != compartment::TABLE_FIELD_T).then_some(a.field)),
    ];
    for (name, value) in numbers {
        if let Some(v) = value {
            out.insert(name.into(), v.into());
        }
    }
    (a.preset.is_some() && !out.is_empty()).then_some(Value::Object(out))
}

/// The model for water between walls is a low-q expansion; see `compartment::Output`.
fn restricted(reach: f64) -> Value {
    json!({
        "q_radius_max": reach,
        "within_validity": reach <= REACH,
        "note": "Gaussian phase approximation: 0.3% off at q*radius = 1, \
                 5% at 2, no diffraction minima",
    })
}

fn experiment(
    sequence: &seq::Sequence,
    places: Vec<[f64; 3]>,
) -> Result<compartment::Experiment<'_>, Error> {
    match places.is_empty() {
        true => compartment::Experiment::new(sequence),
        false => compartment::Experiment::at_places(sequence, places),
    }
}

pub(super) fn run_compartment(
    a: &CompartmentArgs,
    spool: &mut Option<fs::File>,
) -> Result<Value, Error> {
    if a.file == "list" {
        return list(&a.input);
    }
    let mut scan = Scan::read(a)?;
    // When concomitant, nonlinear fields, or spatially varying motion are enabled with `--at`,
    // each requested position receives its own exact spatially dependent frequency and gradient.
    let own_field = a.concomitant
        || scan.nonlinear.is_some()
        || (scan.motion.is_some() && !scan.places.is_empty());
    let (mut out, rows) = if own_field {
        let sequences = scan.sequence_per_place()?;
        let experiments: Vec<compartment::Experiment<'_>> = sequences
            .iter()
            .zip(&scan.places)
            .map(|(s, &r)| compartment::Experiment::at_places(s, vec![r]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| in_file(&scan.path, e))?;
        let rows = scan.rows_per_place(&experiments)?;
        (scan.header(experiments[0].program()), rows)
    } else {
        let experiment =
            experiment(&scan.sequence, scan.places.clone()).map_err(|e| in_file(&scan.path, e))?;
        let rows = scan.rows(&experiment, spool)?;
        (scan.header(experiment.program()), rows)
    };
    let object = out.as_object_mut().expect("just made as an object");
    object.append(&mut scan.models);
    match <[Value; 1]>::try_from(rows) {
        _ if spool.is_some() => _ = object.insert("table".into(), Value::Null),
        Ok([mut row]) => object.append(row.as_object_mut().expect("a row is an object")),
        Err(rows) => _ = object.insert("table".into(), rows.into()),
    }
    Ok(out)
}

/// All presets with their parameters.
fn list(input: &Path) -> Result<Value, Error> {
    let rows = compartment::load_preset_rows(input)
        .map_err(|e| in_file(input, Kind::File.error(e.to_string())))?;
    let presets = compartment::list_presets(input)
        .map_err(|e| in_file(input, Kind::File.error(e.to_string())))?;
    let list: Vec<Value> = presets
        .into_iter()
        .map(|name| {
            let params: Vec<&compartment::PresetRow> =
                rows.iter().filter(|r| r.preset == name).collect();
            json!({
                "preset": name,
                "parameters": params,
            })
        })
        .collect();
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "input": input,
        "presets": list,
    }))
}

/// The sequence and the voxel, as the command line asks for them.
struct Scan<'a> {
    a: &'a CompartmentArgs,
    path: PathBuf,
    text: String,
    nucleus: vlab::Nucleus,
    sequence: seq::Sequence,
    motion: Option<MotionModel>,
    nonlinear: Option<NonlinearFields>,
    /// The model files that were used, for the output.
    models: serde_json::Map<String, Value>,
    /// Cycles from rest, or `None` for the steady state.
    cycles: Option<usize>,
    notes: Vec<String>,
    model: compartment::VoxelModel,
    /// The preset with another target, for `--contrast`.
    changed: Option<compartment::VoxelModel>,
    gains: Vec<f64>,
    offsets: Vec<f64>,
    millimetres: Vec<[f64; 3]>,
    places: Vec<[f64; 3]>,
}

impl<'a> Scan<'a> {
    fn read(a: &'a CompartmentArgs) -> Result<Self, Error> {
        let path = PathBuf::from(&a.file);
        let text = read(&path)?;
        if !(a.field.is_finite() && a.field > 0.0) {
            return Err(Kind::Usage.error("--field must be a positive number of tesla"));
        }
        let nucleus = vlab::Nucleus::from_name(&a.nucleus)?;
        let mut sequence = a.given.sequence_for_nucleus(&path, &text, a.field, nucleus)?;
        if let Some(gp) = &a.gradient_model {
            let raw = read(gp)?;
            let girf: GradientModel = serde_json::from_str(&raw)
                .map_err(|e| in_file(gp, Kind::File.error(e.to_string())))?;
            sequence = girf.apply(&sequence)?;
        }
        if a.rf_chain.is_active() {
            sequence = a.rf_chain.apply(&sequence, None)?;
        }
        if a.contrast.is_some() && a.motion.is_some() && !a.at.is_empty() {
            return Err(Kind::Usage.error("--contrast does not go together with --motion and --at"));
        }
        let motion: Option<MotionModel> = match &a.motion {
            None => None,
            Some(mp) => {
                let raw = read(mp)?;
                let mot: MotionModel = serde_json::from_str(&raw)
                    .map_err(|e| in_file(mp, Kind::File.error(e.to_string())))?;
                mot.validate()?;
                Some(mot)
            }
        };
        let models = used_models(&[
            ("gradient_model", &a.gradient_model),
            ("field_model", &a.field_model),
            ("motion", &a.motion),
        ])?;
        let mut cycles = a.cycles;
        if let Some(motion) = &motion {
            if a.at.is_empty() {
                sequence = motion.apply_to_sequence(&sequence, [0.0; 3], a.cycles.unwrap_or(1))?;
            }
            cycles = Some(1);
        }
        if a.at.is_empty() {
            sequence = sequence.scaled_for_nucleus(nucleus)?;
        }
        let nonlinear: Option<NonlinearFields> = json_file(&a.field_model)?;
        if let Some(nl) = &nonlinear {
            nl.validate()?;
        }
        let options = preset_options(a)?;
        let notes = notes(a, &sequence);
        let (model, changed) = voxel_models(a, options)?;
        let (gains, offsets) = super::common::field_axes(&a.b1, &a.b0)?;
        let millimetres = a.at.iter().map(|t| triple(t)).collect::<Result<Vec<_>, _>>()?;
        let places = millimetres.iter().map(|p| p.map(|x| x * 1e-3)).collect();
        Ok(Scan {
            a,
            path,
            text,
            nucleus,
            sequence,
            motion,
            nonlinear,
            models,
            cycles,
            notes,
            model,
            changed,
            gains,
            offsets,
            millimetres,
            places,
        })
    }

    /// The sequence as every place feels it, with its own field and motion.
    fn sequence_per_place(&self) -> Result<Vec<seq::Sequence>, Error> {
        let a = self.a;
        let concomitant = match a.concomitant {
            true => Some(Concomitant::new(a.field, a.concomitant_alpha)?),
            false => None,
        };
        let motion_cycles = self.motion.as_ref().map(|_| a.cycles.unwrap_or(1));
        let hw = vlab::hardware::HardwareContext {
            girf: None,
            nonlinear: self.nonlinear.as_ref(),
            motion: self.motion.as_ref(),
            concomitant,
            ..Default::default()
        };
        let at = |&r: &[f64; 3]| {
            hw.apply_at_voxel(&self.sequence, r, true, motion_cycles)?
                .scaled_for_nucleus(self.nucleus)
        };
        self.places.iter().map(at).collect()
    }

    fn rows_per_place(
        &self,
        experiments: &[compartment::Experiment<'_>],
    ) -> Result<Vec<Value>, Error> {
        let mut rows = Vec::with_capacity(self.gains.len() * self.offsets.len());
        for &b1 in &self.gains {
            let prepared: Vec<_> = experiments
                .par_iter()
                .map(|e| e.prepare(&self.model, b1))
                .collect::<Result<_, _>>()?;
            let some = self.offsets.par_iter().map(|&b0| self.row_per_place(&prepared, b1, b0));
            rows.extend(some.collect::<Result<Vec<_>, Error>>()?);
        }
        Ok(rows)
    }

    /// One field, with an experiment of its own for every place.
    fn row_per_place(
        &self,
        prepared: &[compartment::Prepared],
        b1: f64,
        b0: f64,
    ) -> Result<Value, Error> {
        let mut place_vals = Vec::with_capacity(self.places.len());
        let mut warnings = Vec::new();
        let mut notes = Vec::new();
        let mut reach = 0.0_f64;
        let mut converged = true;
        let mut missing_envelope = 0.0_f64;
        for (i, prep) in prepared.iter().enumerate() {
            let out = prep.at(b0, self.cycles, !self.a.raw)?;
            self.settled(&out, "compartment")?;
            reach = reach.max(out.wall_reach);
            converged &= out.converged;
            missing_envelope = missing_envelope.max(out.missing_envelope);
            compartment::add_new(&mut warnings, out.warnings);
            compartment::add_new(&mut notes, out.notes);
            place_vals.push(json!({"at_mm": self.millimetres[i], "signal": out.places[0]}));
        }
        let mut row = json!({
            "b1": b1,
            "b0_hz": b0,
            "converged": converged,
            "missing_envelope": missing_envelope,
            "places": place_vals,
        });
        if self.model.water.iter().any(|w| w.restriction.is_some()) {
            row["restricted"] = restricted(reach);
            if reach > REACH {
                warnings.push(FAR_REACH);
            }
        }
        row["warnings"] = json!(warnings);
        row["notes"] = json!(notes);
        Ok(row)
    }

    fn settled(&self, out: &compartment::Output, what: &str) -> Result<(), Error> {
        if out.converged || self.a.allow_uncertain {
            return Ok(());
        }
        Err(Kind::Unsettled.error(format!(
            "{what} state limit reached: weaker pathways exceed 0.1% of peak signal (pass \
             --allow-uncertain to inspect)"
        )))
    }

    /// One field for the voxel, and the change by `--contrast`.
    fn row(
        &self,
        b1: f64,
        b0: f64,
        base: &compartment::Prepared,
        changed: Option<&compartment::Prepared>,
    ) -> Result<Value, Error> {
        let out = base.at(b0, self.cycles, !self.a.raw)?;
        self.settled(&out, "compartment")?;
        let total: Vec<[f64; 2]> = out.total.iter().map(|&(r, i)| [r, i]).collect();
        let images: Vec<[f64; 2]> = out.images.iter().map(|&i| total[i]).collect();
        let mut comps = serde_json::Map::new();
        for (ci, wp) in self.model.water.iter().enumerate() {
            let sig: Vec<[f64; 2]> = out.compartments[ci].iter().map(|&(r, i)| [r, i]).collect();
            comps.insert(
                wp.name.clone(),
                json!({
                    "fraction": wp.fraction,
                    "freq_offset_hz": wp.freq_offset_hz,
                    "signal": sig,
                    "longitudinal": out.longitudinal[ci],
                }),
            );
        }
        let mut bound = serde_json::Map::new();
        for (bi, bp) in self.model.bound.iter().enumerate() {
            bound.insert(
                bp.name.clone(),
                json!({
                    "pool_ratio": bp.pool_ratio,
                    "longitudinal": out.bound_mz[bi],
                }),
            );
        }
        let mut entry = json!({
            "b1": b1,
            "b0_hz": b0,
            "cycles_run": out.cycles_run,
            "converged": out.converged,
            "missing_envelope": out.missing_envelope,
            "images": images,
            "total_signal": total,
        });
        if !self.millimetres.is_empty() {
            let voxels = self.millimetres.iter().zip(&out.places);
            entry["places"] = voxels.map(|(p, s)| json!({"at_mm": p, "signal": s})).collect();
        }
        entry["compartments"] = Value::Object(comps);
        entry["bound"] = Value::Object(bound);
        if self.model.water.iter().any(|w| w.restriction.is_some()) {
            entry["restricted"] = restricted(out.wall_reach);
        }
        let mut warnings = out.warnings;
        let mut notes = out.notes;
        if out.wall_reach > REACH && !warnings.iter().any(|w| w.contains("q*R")) {
            warnings.push(FAR_REACH);
        }
        if let Some(pm) = changed {
            let p_out = pm.at(b0, self.cycles, !self.a.raw)?;
            self.settled(&p_out, "perturbed compartment")?;
            compartment::add_new(&mut warnings, p_out.warnings);
            compartment::add_new(&mut notes, p_out.notes);
            let diff: Vec<[f64; 2]> =
                out.total.iter().zip(&p_out.total).map(|(a, b)| [b.0 - a.0, b.1 - a.1]).collect();
            let diff_mag: Vec<f64> = diff.iter().map(|d| d[0].hypot(d[1])).collect();
            let rel: Vec<f64> = diff_mag
                .iter()
                .zip(&out.total)
                .map(|(&dm, &(r, i))| dm / r.hypot(i).max(1e-12))
                .collect();
            entry.as_object_mut().expect("object").insert(
                "contrast".into(),
                json!({
                    "target_scale": self.a.contrast,
                    "delta_signal": diff,
                    "delta_magnitude": diff_mag,
                    "relative_change": rel,
                }),
            );
        }
        entry["warnings"] = json!(warnings);
        entry["notes"] = json!(notes);
        Ok(entry)
    }

    /// All fields. A large table goes to `spool` instead of the memory.
    fn rows(
        &self,
        experiment: &compartment::Experiment<'_>,
        spool: &mut Option<fs::File>,
    ) -> Result<Vec<Value>, Error> {
        // Finish the simulation before emitting JSON. A later field can still fail.
        // A worker can build its next row once the previous group is on disk.
        // Small tables stay in memory; do not idle available cores on large grids.
        let (gains, offsets) = (&self.gains, &self.offsets);
        let group_size = rayon::current_num_threads();
        let io_error = |e: io::Error| Kind::File.error(format!("temporary field table: {e}"));
        let large = gains.len().saturating_mul(offsets.len()) > 4;
        let mut file = if large {
            Some(BufWriter::new(tempfile::tempfile().map_err(io_error)?))
        } else {
            None
        };
        let mut results = Vec::new();
        let mut first = true;
        for group in gains.chunks(group_size.div_ceil(offsets.len())) {
            let preps: Vec<_> = group.iter().map(|_| OnceLock::new()).collect();
            let count = group.len() * offsets.len();
            let calculate = |i: usize| {
                let g = i / offsets.len();
                let b1 = group[g];
                let pair = preps[g]
                    .get_or_init(|| -> Result<_, Error> {
                        Ok((
                            experiment.prepare(&self.model, b1)?,
                            self.changed.as_ref().map(|m| experiment.prepare(m, b1)).transpose()?,
                        ))
                    })
                    .as_ref()
                    .map_err(Clone::clone)?;
                self.row(b1, offsets[i % offsets.len()], &pair.0, pair.1.as_ref())
            };
            for start in (0..count).step_by(group_size) {
                let fields = (start..(start + group_size).min(count)).into_par_iter();
                if let Some(w) = file.as_mut() {
                    let batch: Vec<_> = fields
                        .map(|i| -> Result<_, Error> {
                            let mut bytes = Vec::new();
                            nested(&mut bytes, &calculate(i)?, 2).map_err(io_error)?;
                            Ok(bytes)
                        })
                        .collect::<Result<_, _>>()?;
                    for bytes in batch {
                        if !first {
                            writeln!(w, ",").map_err(io_error)?;
                        }
                        first = false;
                        w.write_all(b"    ").map_err(io_error)?;
                        w.write_all(&bytes).map_err(io_error)?;
                    }
                } else {
                    results.extend(fields.map(calculate).collect::<Result<Vec<_>, _>>()?);
                }
            }
        }
        if let Some(w) = file {
            let mut f = w.into_inner().map_err(|e| io_error(e.into_error()))?;
            f.rewind().map_err(io_error)?;
            *spool = Some(f);
        }

        Ok(results)
    }

    fn header(&self, program: &vlab::signal::Program) -> Value {
        let a = self.a;
        let readouts = program.readouts.iter().map(|r| {
            json!({
                "time_ms": r.time * 1e3,
                "echo_time_ms": r.echo_time * 1e3,
                "dephasing_time_ms": r.dephasing_time * 1e3,
                "k_per_m": r.k,
                "expected_echo": r.expected,
            })
        });
        let mut out = json!({
            "file": a.file,
            "sha256": format!("{:x}", Sha256::digest(&self.text)),
            "vlab": env!("CARGO_PKG_VERSION"),
            "model": self.model.name,
            "m0": self.model.m0,
            "unit": "signal per voxel relative to cerebrospinal fluid at full magnetisation, [real, imaginary]",
            "image_readouts": program.images,
            "readouts": readouts.collect::<Vec<_>>(),
        });
        if let Some(given) = a.given.report() {
            out["given"] = given;
        }
        if let Some(chosen) = chosen(a) {
            out["preset_options"] = chosen;
        }
        if a.concomitant {
            out["concomitant"] = json!({"b0_t": a.field, "alpha": a.concomitant_alpha});
        }
        if !self.notes.is_empty() {
            out["sequence_notes"] = json!(self.notes);
        }
        if self.nucleus != vlab::Nucleus::H1 {
            out["nucleus"] = a.nucleus.as_str().into();
        }
        out
    }
}

fn preset_options(a: &CompartmentArgs) -> Result<compartment::PresetOptions, Error> {
    let lineshape = match a.lineshape {
        None | Some(LineshapeArg::Lorentz) => compartment::Lineshape::Lorentz,
        Some(LineshapeArg::SuperLorentz) => compartment::Lineshape::SuperLorentz,
        Some(LineshapeArg::GeneralizedBloch) => {
            return Err(Kind::Refused.error(
                "vlab compartment has no generalized-bloch line; use super-lorentz, or \
                 vlab signal --lineshape generalized-bloch",
            ));
        }
    };
    let t2b_s = match a.t2b_us {
        Some(us) if us.is_finite() && us * 1e-6 >= vlab::mt::SHORTEST_T2_BOUND => Some(us * 1e-6),
        Some(_) => return Err(Kind::Usage.error("--t2b-us must be finite and at least 1 us")),
        None => None,
    };
    let axis = parse_axis(a.axis.as_deref().unwrap_or("0,0,1"))?;
    Ok(compartment::PresetOptions {
        lineshape,
        axis,
        cardiac_phase: a.cardiac_phase,
        resp_phase: a.resp_phase,
        target_scale: a.target_scale.unwrap_or(1.0),
        field_t: a.field,
        t2b_s,
        ph: a.ph,
        temperature_c: a.temperature_c,
    })
}

/// What the preset and the file leave out, and the user has to know.
fn notes(a: &CompartmentArgs, sequence: &seq::Sequence) -> Vec<String> {
    let mut notes: Vec<String> = Vec::new();
    if let Some(preset) = a.preset.as_deref() {
        if let Some(ref_t) = compartment::preset_reference_field_t(preset)
            && (a.field - ref_t).abs() > 0.25
        {
            notes.push(format!(
                "preset '{preset}' keeps its relaxation times of {ref_t:.1} T; only its frequency offsets are scaled to {:.2} T",
                a.field
            ));
        }
        if let Some(warn) = compartment::preset_regime_warning(preset) {
            notes.push(warn.into());
        }
    }
    let unapplied_sd = sequence.soft_delay_hints();
    if !unapplied_sd.is_empty() {
        notes.push(format!(
            "sequence contains Pulseq SOFT_DELAY extensions ({}) evaluated at nominal block durations; pass --soft-delay HINT=MS to override",
            unapplied_sd.join(", ")
        ));
    }
    if sequence.has_triggers() {
        notes.push(
            "sequence contains Pulseq TRIGGERS extensions that are not gated in vlab compartment"
                .into(),
        );
    }
    notes
}

/// The voxel, and the same preset with another target for `--contrast`.
fn voxel_models(
    a: &CompartmentArgs,
    opts: compartment::PresetOptions,
) -> Result<(compartment::VoxelModel, Option<compartment::VoxelModel>), Error> {
    let model = if let Some(model_path) = &a.model {
        let raw = read(model_path)?;
        serde_json::from_str::<compartment::VoxelModel>(&raw)
            .map_err(|e| in_file(model_path, Kind::File.error(e.to_string())))?
    } else {
        let preset = a.preset.as_deref().ok_or_else(|| {
            Kind::Usage
                .error("give --preset <name> or --model <file.json>; try 'vlab compartment list'")
        })?;
        compartment::load_preset(&a.input, preset, opts).map_err(|e| Kind::Usage.error(e))?
    };

    let perturbed_model = if let Some(scale) = a.contrast {
        let preset = a
            .preset
            .as_deref()
            .ok_or_else(|| Kind::Usage.error("--contrast requires --preset <name>"))?;
        let p_opts = compartment::PresetOptions { target_scale: scale, ..opts };
        Some(compartment::load_preset(&a.input, preset, p_opts).map_err(|e| Kind::Usage.error(e))?)
    } else {
        None
    };

    Ok((model, perturbed_model))
}

// Keep the decimal strings from the single-run command line and CSV. Parsing
// those numbers as JSON floats instead can change a last bit of the signal.
#[derive(serde::Deserialize)]
struct Draw {
    b1: String,
    b0: String,
    axis: String,
    scale: String,
    changed: String,
    values: std::collections::BTreeMap<String, String>,
}

#[derive(serde::Deserialize)]
struct Panel {
    preset: String,
    lineshape: Option<compartment::Lineshape>,
    /// Voxels in metres from the isocentre; without them one voxel stands for all.
    #[serde(default)]
    places: Vec<[f64; 3]>,
    fluid: compartment::VoxelModel,
    draws: Vec<Draw>,
}

/// One bounded group per process. Only total complex signals cross the boundary.
pub(super) fn panel(file: &Path, input: &Path, draws: &Path) -> Result<Value, Error> {
    let batch: Panel = serde_json::from_str(&read(draws)?)
        .map_err(|e| in_file(draws, Kind::File.error(e.to_string())))?;
    if !(1..=1024).contains(&batch.draws.len()) {
        return Err(Kind::Usage.error("expected 1 to 1024 backgrounds"));
    }
    let sequence = seq::parse(&read(file)?, 7.0).map_err(|e| in_file(file, e))?;
    let mut rows = compartment::load_preset_rows(input).map_err(|e| Kind::Usage.error(e))?;
    rows.retain(|r| r.preset == batch.preset);
    let names: Vec<_> = rows.iter().map(|r| format!("{}.{}", r.compartment, r.parameter)).collect();
    let number = |s: &str| {
        s.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| Kind::Usage.error("expected a finite number in the panel"))
    };
    // Bound the number of simultaneous state maps. Long trains already
    // distribute their pathways across workers inside simulate().
    let short = sequence.blocks.len() <= 64
        && sequence.blocks.iter().filter(|b| b.rf.is_some()).count() <= 6;
    let group = if short { 1 } else { batch.draws.len() };
    if batch.places.len() > 64 {
        return Err(Kind::Usage.error("expected at most 64 places"));
    }
    let experiment = experiment(&sequence, batch.places.clone())?;
    let simulate = |d: &Draw| {
        let mut sample = rows.clone();
        for (row, name) in sample.iter_mut().zip(&names) {
            let value =
                d.values.get(name).ok_or_else(|| Kind::Usage.error(format!("missing {name}")))?;
            row.value = number(value)?;
        }
        let set =
            compartment::Settings { b1: number(&d.b1)?, b0: number(&d.b0)?, ..Default::default() };
        let axis = parse_axis(&d.axis)?;
        let run = |model: &compartment::VoxelModel| {
            let out = experiment.prepare(model, set.b1)?.at(set.b0, set.cycles, set.demodulate)?;
            if let Some(&warning) = out.warnings.first() {
                return Err(Kind::Unsettled.error(warning));
            }
            if out.wall_reach > 2.0 {
                return Err(
                    Kind::Unsettled.error("restricted diffusion outside the approximation's range")
                );
            }
            // One row per voxel.
            let signal = if batch.places.is_empty() { vec![out.total] } else { out.places };
            Ok((signal, out.notes))
        };
        let at = |target_scale| {
            let opts = compartment::PresetOptions {
                lineshape: batch.lineshape.unwrap_or(compartment::Lineshape::Lorentz),
                axis,
                target_scale,
                ..Default::default()
            };
            let model = compartment::preset_from_rows(&sample, &batch.preset, opts)
                .map_err(|e| Kind::Usage.error(e))?;
            run(&model)
        };
        let scale = number(&d.scale)?;
        let changed = number(&d.changed)?;
        let base = at(scale)?;
        let other = if changed == scale { base.clone() } else { at(changed)? };
        let fluid = run(&batch.fluid)?;
        let mut notes = base.1;
        compartment::add_new(&mut notes, other.1);
        Ok(((base.0, other.0, fluid.0), notes))
    };
    // Report the first failing background in draw order, even in parallel.
    let results: Vec<_> = batch.draws.par_iter().with_min_len(group).map(simulate).collect();
    let mut signals = Vec::with_capacity(results.len());
    // How many backgrounds each note concerns.
    let mut notes = std::collections::BTreeMap::<&str, usize>::new();
    for result in results {
        let (signal, found) = result?;
        signals.push(signal);
        for note in found {
            *notes.entry(note).or_default() += 1;
        }
    }
    Ok(json!({"signals": signals, "notes": notes}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_field_leaves_most_cores_alone_and_a_table_uses_all() {
        assert_eq!([1, 2, 5, 6, 400].map(|fields| threads_for(fields, 14)), [4, 6, 12, 14, 14]);
        assert_eq!(threads_for(usize::MAX, 2), 2);
        assert_eq!(threads_for(1, 1), 1);
    }

    #[test]
    fn a_line_that_compartment_does_not_have_is_refused() {
        use clap::Parser;
        #[derive(Parser)]
        struct One {
            #[command(flatten)]
            args: CompartmentArgs,
        }
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/seq/cycle_alias.seq");
        let with = |line: &str| {
            let table = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/compartments.csv");
            let args = ["compartment", file, "--input", table, "--preset", "myelin_mt"];
            let args = args.into_iter().chain(["--cycles", "1", "--lineshape", line]);
            run_compartment(&One::try_parse_from(args).unwrap().args, &mut None)
        };
        assert!(with("super-lorentz").is_ok());
        // Once the outcome of super-lorentz under this name.
        let e = with("generalized-bloch").unwrap_err().to_string();
        assert!(e.contains("vlab signal"), "{e}");
    }
}
