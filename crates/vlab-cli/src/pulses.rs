use crate::common::{LineshapeArg, StartAxis, in_file, read};
use clap::Args;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    error::{Error, Kind},
    pulse, seq, tissue,
};

#[derive(Args)]
pub(crate) struct PulseArgs {
    /// Pulse name; use 'list' for all names and sources. Omit when using --file.
    #[arg(conflicts_with = "file")]
    pub(crate) name: Option<String>,
    /// Custom pulse from a JSON file (`dt_us`, `b1_ut`) or a Pulseq `.seq` file.
    #[arg(long)]
    pub(crate) file: Option<PathBuf>,
    /// RF event index (0-based) when reading a Pulseq `.seq` file with --file.
    #[arg(long, default_value_t = 0, requires = "file")]
    pub(crate) index: usize,
    /// Initial water magnetisation axis: z (inversion/excitation) or x/y (refocusing).
    #[arg(long, value_enum, default_value_t = StartAxis::Z)]
    pub(crate) start: StartAxis,
    /// Tissue class from the input file.
    #[arg(long, default_value = "GM")]
    pub(crate) tissue: String,
    #[arg(long, default_value = "data/brain_7t.csv")]
    pub(crate) input: PathBuf,
    /// Ignore the protons bound to tissue and use T1 and T2 only.
    #[arg(long)]
    pub(crate) one_pool: bool,
    /// Peak B1+ in microtesla; the published or file peak if omitted.
    #[arg(long)]
    pub(crate) peak_ut: Option<f64>,
    /// Transmit field relative to nominal: one value or start:stop:step.
    #[arg(long, default_value = "0.2:1.4:0.1")]
    pub(crate) b1: String,
    /// Hz that the tissue lies above the centre frequency: one value or start:stop:step.
    #[arg(long, default_value = "-500:500:100", allow_hyphen_values = true)]
    pub(crate) b0: String,
    /// Bound-pool absorption lineshape: lorentz (default, Bloch-McConnell) or super-lorentz.
    #[arg(long, value_enum, default_value_t = LineshapeArg::Lorentz)]
    pub(crate) lineshape: LineshapeArg,
    /// Bound-pool T2 in microseconds (overrides the input table; defaults to 12 us for super-lorentz).
    #[arg(long, conflicts_with = "one_pool")]
    pub(crate) t2b_us: Option<f64>,
    /// Optional chemical-shift offset of the bound macromolecular pool in ppm (e.g. -2.34 for
    /// asymmetric brain MT; default 0).
    #[arg(long, allow_hyphen_values = true, conflicts_with = "one_pool")]
    pub(crate) bound_offset_ppm: Option<f64>,
    /// Field strength in tesla, for ppm offsets when reading a `.seq` file.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) field: f64,
    /// Target NMR nucleus (h1, f19, p31, na23, c13).
    #[arg(long, default_value = "h1")]
    pub(crate) nucleus: String,
}

fn load_pulse(a: &PulseArgs, nucleus: vlab::Nucleus) -> Result<(String, String, pulse::Rf), Error> {
    let wrong = |text: String| Kind::Usage.error(text);
    let ratio = nucleus.relative_to_h1()?;
    if let Some(path) = &a.file {
        let text = read(path)?;
        let is_seq = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("seq"));
        let (label, source, mut rf) = if is_seq {
            let sequence = seq::parse_for_nucleus(&text, a.field, nucleus)
                .map_err(|e| in_file(path, e))?
                .scaled_for_nucleus(nucleus)?;
            if sequence.parallel_transmit {
                return Err(
                    Kind::Refused.error("a single RF pulse cannot represent parallel transmit")
                );
            }
            let event = sequence.rf.get(a.index).ok_or_else(|| {
                wrong(format!(
                    "{}: RF index {} out of range ({} RF events)",
                    path.display(),
                    a.index,
                    sequence.rf.len()
                ))
            })?;
            if event.is_carrier_block() {
                return Err(Kind::Refused.error(
                    "carrier-frame off-resonance CW block pulses are evaluated in signal or compartment, not vlab pulse",
                ));
            }
            (
                format!("{}#{}", path.display(), a.index),
                format!("Pulseq file {}, RF event {}", path.display(), a.index),
                event.rf.clone(),
            )
        } else {
            let loaded = pulse::parse_json(&text).map_err(|e| in_file(path, e))?;
            let label = loaded.name.unwrap_or_else(|| path.display().to_string());
            let source = loaded.note.unwrap_or_else(|| format!("custom JSON {}", path.display()));
            (label, source, loaded.rf)
        };
        if let Some(p) = a.peak_ut {
            let peak = p * 1e-6 * ratio;
            if !(peak.is_finite() && peak > 0.0) {
                return Err(wrong("the peak must be positive".into()));
            }
            let current = rf.peak();
            if current <= 0.0 {
                return Err(wrong("cannot scale a zero-amplitude pulse".into()));
            }
            rf = rf.scaled(peak / current);
        } else if !is_seq && (ratio - 1.0).abs() > 1e-15 {
            rf = rf.scaled(ratio);
        }
        return Ok((label, source, rf));
    }
    let name = a.name.as_deref().ok_or_else(|| wrong("give a pulse name or --file".into()))?;
    let named = pulse::named(name)
        .ok_or_else(|| wrong(format!("unknown pulse '{name}'; try 'vlab pulse list'")))?;
    let peak = a.peak_ut.map_or(named.nominal_peak, |p| p * 1e-6) * ratio;
    if !(peak.is_finite() && peak > 0.0) {
        return Err(wrong("the peak must be positive".into()));
    }
    Ok((named.name.into(), named.source.into(), named.pulse(peak)))
}

pub(super) fn run_pulse(a: &PulseArgs) -> Result<Value, Error> {
    if a.name.as_deref() == Some("list") {
        return Ok(pulse::NAMED
            .iter()
            .map(|n| {
                json!({"name": n.name, "source": n.source, "nominal_peak_ut": n.nominal_peak * 1e6})
            })
            .collect());
    }
    let wrong = |text: String| Kind::Usage.error(text);
    let nucleus = vlab::Nucleus::from_name(&a.nucleus)?;
    let (pulse_name, source, rf) = load_pulse(a, nucleus)?;
    let tissues = tissue::load(&a.input)?;
    let t =
        (tissues.get(&a.tissue)).ok_or_else(|| wrong(format!("unknown tissue '{}'", a.tissue)))?;
    let mut pools =
        if a.one_pool { tissue::Tissue::water(t.m0, t.t1, t.t2, t.t2star).pools } else { t.pools };
    let mut warnings = Vec::new();
    if let Some(t2b) = a.t2b_us {
        if !(t2b.is_finite() && t2b * 1e-6 >= vlab::mt::SHORTEST_T2_BOUND) {
            return Err(wrong("t2b-us must be finite and at least 1 us".into()));
        }
        pools.t2_bound = t2b * 1e-6;
    } else if a.lineshape == LineshapeArg::SuperLorentz && pools.has_bound() {
        pools.t2_bound = vlab::mt::DEFAULT_SUPER_LORENTZ_T2B_S;
        warnings.push(
            "super-lorentz uses default T2b = 12 us (assumed, not from the input table)".into(),
        );
    }
    if let Some(ppm) = a.bound_offset_ppm {
        if !ppm.is_finite() {
            return Err(wrong("bound-offset-ppm must be finite".into()));
        }
        if pools.has_bound() {
            pools.bound_freq_offset_hz = ppm * 1e-6 * nucleus.gamma_hz_per_t()? * a.field;
        }
    }
    let mean_freq = rf.mean_freq().abs();
    if pools.has_bound() && a.lineshape == LineshapeArg::Lorentz && mean_freq > 500.0 {
        warnings.push(format!(
            "pulse is centred {mean_freq:.0} Hz off resonance; the default Lorentzian line \
             (T2b = {:.0} us) is calibrated for on-resonance inversion; compare with \
             --lineshape super-lorentz for off-resonance MT",
            pools.t2_bound * 1e6
        ));
    }
    let (b1, b0) = super::common::field_axes(&a.b1, &a.b0)?;
    if b1.iter().any(|&s| s < 0.0) {
        return Err(wrong("B1 must be zero or positive".into()));
    }
    let start_state = a.start.state();
    // Work by B0 column so only the active offsets need an absorption table.
    // The CLI counts off-resonance with the opposite sign from mt.
    let super_lorentz =
        (a.lineshape == LineshapeArg::SuperLorentz).then(|| pools.super_lorentz(&rf));
    let mut columns: Vec<Vec<Value>> = b0
        .par_iter()
        .map(|&offset| {
            let prepared = super_lorentz.as_ref().map(|pulse| pulse.at(-offset));
            b1.par_iter()
                .map(|&scale| {
                    let s = match &prepared {
                        Some(run) => run([start_state], scale)[0],
                        None => pools.pulse_along(start_state, &rf, scale, |_| -offset),
                    };
                    let mxy = s.water[0].hypot(s.water[1]);
                    let phase = s.water[1].atan2(s.water[0]);
                    json!({
                        "b1": scale,
                        "b0_hz": offset,
                        "m_water": s.water,
                        "mxy_water": mxy,
                        "phase_rad": phase,
                        "mz_water": s.water[2],
                        "mz_bound": pools.has_bound().then_some(s.bound[2]),
                        "apparent_efficiency": (a.start == StartAxis::Z)
                            .then(|| pools.apparent_efficiency(&s)),
                    })
                })
                .collect()
        })
        .collect();
    // Preserve the public row order (B1 first, B0 within each row).
    let mut table = Vec::with_capacity(b1.len() * b0.len());
    for i in 0..b1.len() {
        table.extend(columns.iter_mut().map(|col| col[i].take()));
    }
    let ratio = nucleus.relative_to_h1()?;
    let mut out = json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "pulse": pulse_name,
        "source": source,
        "tissue": a.tissue,
        "pools": if pools.has_bound() { 2 } else { 1 },
        "start": a.start.label(),
        "lineshape": pools.has_bound().then_some(a.lineshape.label()),
        "t2_bound_us": pools.has_bound().then_some(pools.t2_bound * 1e6),
        "peak_ut": rf.peak() / ratio * 1e6,
        "b1_rms_ut": rf.rms() / ratio * 1e6,
        "duration_ms": rf.duration() * 1e3,
        "energy_ut2_s": rf.energy() / (ratio * ratio) * 1e12,
        "warnings": warnings,
    });
    if nucleus != vlab::Nucleus::H1 {
        out["nucleus"] = json!(a.nucleus);
    }
    out["table"] = Value::Array(table);
    Ok(out)
}
