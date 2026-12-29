use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};
use vlab::{
    error::{Error, Kind},
    mt,
    seq::{
        self, RfUse,
        given::{Given, Object},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum StartAxis {
    Z,
    X,
    Y,
}

impl StartAxis {
    pub(crate) fn label(self) -> &'static str {
        match self {
            StartAxis::Z => "z",
            StartAxis::X => "x",
            StartAxis::Y => "y",
        }
    }

    pub(crate) fn state(self) -> mt::State {
        let water = match self {
            StartAxis::Z => [0.0, 0.0, 1.0],
            StartAxis::X => [1.0, 0.0, 0.0],
            StartAxis::Y => [0.0, 1.0, 0.0],
        };
        mt::State { water, bound: [0.0, 0.0, 1.0] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum LineshapeArg {
    Lorentz,
    SuperLorentz,
    GeneralizedBloch,
}

impl LineshapeArg {
    pub(crate) fn label(self) -> &'static str {
        match self {
            LineshapeArg::Lorentz => "lorentz",
            LineshapeArg::SuperLorentz => "super-lorentz",
            LineshapeArg::GeneralizedBloch => "generalized-bloch",
        }
    }

    pub(crate) fn into_mt(self) -> mt::Lineshape {
        match self {
            LineshapeArg::Lorentz => mt::Lineshape::Lorentz,
            LineshapeArg::SuperLorentz => mt::Lineshape::SuperLorentz,
            LineshapeArg::GeneralizedBloch => mt::Lineshape::GeneralizedBloch,
        }
    }
}

/// Most combinations of B1 and B0 in one table; a row with one readout takes some kilobytes.
const MAX_FIELDS: usize = 200_000;

fn too_many() -> Error {
    Kind::Refused.error(format!("more than {MAX_FIELDS} combinations of B1 and B0 in one table"))
}

/// Parses "a" or "start:stop:step" (stop included).
pub(crate) fn range(text: &str) -> Result<Vec<f64>, Error> {
    if text.contains(',') {
        let mut all = Vec::new();
        for part in text.split(',') {
            all.extend(range(part)?);
            if all.len() > MAX_FIELDS {
                return Err(too_many());
            }
        }
        return Ok(all);
    }
    let wrong = || {
        Kind::Usage.error(format!(
            "'{text}' is not a number, start:stop:step or a list of those with commas"
        ))
    };
    let parts: Vec<f64> = text
        .split(':')
        .map(|s| s.parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect::<Option<_>>()
        .ok_or_else(wrong)?;
    match parts[..] {
        [v] => Ok(vec![v]),
        [a, b, step] if step > 0.0 && b >= a && (b - a) / step < 1e5 => {
            Ok((0..=((b - a) / step + 1e-9) as usize).map(|i| a + i as f64 * step).collect())
        }
        _ => Err(wrong()),
    }
}

/// Validated `(b1, b0)` axes whose Cartesian product stays within `MAX_FIELDS`.
pub(crate) fn field_axes(b1: &str, b0: &str) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let (b1, b0) = (range(b1)?, range(b0)?);
    if b1.len().saturating_mul(b0.len()) > MAX_FIELDS {
        return Err(too_many());
    }
    Ok((b1, b0))
}

/// Every combination of the two fields.
pub(crate) fn fields(b1: &str, b0: &str) -> Result<Vec<(f64, f64)>, Error> {
    let (b1, b0) = field_axes(b1, b0)?;
    Ok(b1.iter().flat_map(|&s| b0.iter().map(move |&f| (s, f))).collect())
}

pub(crate) fn read(path: &Path) -> Result<String, Error> {
    fs::read_to_string(path).map_err(|e| in_file(path, Kind::File.error(e.to_string())))
}

pub(crate) fn in_file(path: &Path, e: Error) -> Error {
    e.kind.error(format!("{}: {e}", path.display()))
}

/// Which model files changed the sequence or the field, so that an outcome with them differs from
/// one without: the file, its hash, and its name and source if it gives them.
pub(crate) fn used_models(
    files: &[(&str, &Option<PathBuf>)],
) -> Result<serde_json::Map<String, Value>, Error> {
    let mut out = serde_json::Map::new();
    for &(label, path) in files {
        let Some(path) = path else { continue };
        let raw = read(path)?;
        let model: Value = serde_json::from_str(&raw)
            .map_err(|e| in_file(path, Kind::File.error(e.to_string())))?;
        let mut entry = json!({"file": path, "sha256": format!("{:x}", Sha256::digest(&raw))});
        for key in ["name", "source"] {
            if let Some(text) = model.get(key).filter(|v| v.is_string()) {
                entry[key] = text.clone();
            }
        }
        out.insert(label.into(), entry);
    }
    Ok(out)
}

/// The contents of an optional JSON file.
pub(crate) fn json_file<T: serde::de::DeserializeOwned>(
    path: &Option<PathBuf>,
) -> Result<Option<T>, Error> {
    let Some(p) = path else { return Ok(None) };
    serde_json::from_str(&read(p)?)
        .map(Some)
        .map_err(|e| in_file(p, Kind::File.error(e.to_string())))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum ObjectArg {
    /// What the file says with VoxelSpan, and otherwise the slice that the excitations select.
    #[default]
    File,
    /// One voxel with nothing around it, whatever a pulse does elsewhere.
    Voxel,
}

/// What the user adds to a file that leaves it out. The outcome repeats it under `given`.
#[derive(Args, Clone, Debug)]
pub(crate) struct GivenArgs {
    /// Size of a voxel in mm, as x,y,z or one number. Replaces the definition VoxelSize.
    #[arg(long, value_name = "MM")]
    voxel_mm: Option<String>,
    /// How much tissue the spins stand for.
    #[arg(long, value_enum, default_value_t = ObjectArg::File)]
    object: ObjectArg,
    /// What a pulse is for if the file does not say: a use for all of those pulses, or NUMBER=USE
    /// for one, with its number in the [RF] section. The uses are excitation, refocusing,
    /// inversion, saturation, preparation and other, or their first letter. Separate several with
    /// commas.
    #[arg(long, value_delimiter = ',', value_name = "USE")]
    pulse_use: Vec<String>,
    /// Read a file that was changed after it was signed.
    #[arg(long)]
    accept_changed: bool,
    /// Override a Pulseq 1.5 SOFT_DELAY extension as `HINT=MS` or `#NUM=MS` (comma-separated or repeatable).
    #[arg(long, value_delimiter = ',', value_name = "HINT=MS")]
    soft_delay: Vec<String>,
}

/// Parses one `HINT=MS` (or `#NUM=MS`) soft-delay override into `(hint, seconds)`.
pub(crate) fn parse_soft_delay(text: &str) -> Result<(String, f64), Error> {
    let wrong =
        || Kind::Usage.error(format!("'{text}' is not a valid HINT=MS soft-delay override"));
    let (hint, ms_str) = text.split_once('=').ok_or_else(wrong)?;
    let hint = hint.trim();
    if hint.is_empty() {
        return Err(wrong());
    }
    let ms: f64 = ms_str.trim().parse().ok().filter(|v: &f64| v.is_finite()).ok_or_else(wrong)?;
    Ok((hint.to_string(), ms * 1e-3))
}

impl GivenArgs {
    pub(crate) fn sequence(
        &self,
        path: &Path,
        text: &str,
        field: f64,
    ) -> Result<seq::Sequence, Error> {
        self.sequence_for_nucleus(path, text, field, vlab::Nucleus::H1)
    }

    pub(crate) fn sequence_for_nucleus(
        &self,
        path: &Path,
        text: &str,
        field: f64,
        nucleus: vlab::Nucleus,
    ) -> Result<seq::Sequence, Error> {
        vlab::seq::given::parse_given_for_nucleus(text, field, nucleus, &self.given()?)
            .map_err(|e| in_file(path, e))
    }

    /// Like [`Self::sequence_for_nucleus`], also accepting dynamic multi-channel repeated-time pTx
    /// Pulseq files (`2..=64` channels) for pTx-aware solvers (`vlab image`).
    pub(crate) fn sequence_ptx_for_nucleus(
        &self,
        path: &Path,
        text: &str,
        field: f64,
        nucleus: vlab::Nucleus,
    ) -> Result<seq::Sequence, Error> {
        vlab::seq::given::parse_given_ptx_for_nucleus(text, field, nucleus, &self.given()?)
            .map_err(|e| in_file(path, e))
    }

    /// The options as the reader takes them, the same for every command.
    fn given(&self) -> Result<Given, Error> {
        let voxel = self.voxel_mm.as_deref().map(|text| {
            let wrong = || Kind::Usage.error(format!("'{text}' is not a voxel size in mm"));
            let v = (text.split(',').map(|s| s.trim().parse::<f64>().ok()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(wrong)?;
            match v[..] {
                [a] => Ok([a * 1e-3; 3]),
                [x, y, z] => Ok([x, y, z].map(|v| v * 1e-3)),
                _ => Err(wrong()),
            }
        });
        let use_ = |text: &String| {
            let wrong = || Kind::Usage.error(format!("'{text}' is not USE or NUMBER=USE"));
            let (number, name) = match text.split_once('=') {
                Some((n, name)) => {
                    let n = n.trim().parse::<usize>().ok().filter(|&n| n > 0);
                    (Some(n.ok_or_else(wrong)?), name)
                }
                None => (None, text.as_str()),
            };
            let use_ = match name.trim().to_ascii_lowercase().as_str() {
                "e" | "excitation" => RfUse::Excitation,
                "r" | "refocusing" => RfUse::Refocusing,
                "i" | "inversion" => RfUse::Inversion,
                "s" | "saturation" => RfUse::Saturation,
                "p" | "preparation" => RfUse::Preparation,
                "o" | "other" => RfUse::Other,
                _ => return Err(wrong()),
            };
            Ok((number, use_))
        };
        let soft_delays =
            self.soft_delay.iter().map(|s| parse_soft_delay(s)).collect::<Result<Vec<_>, _>>()?;
        Ok(Given {
            voxel: voxel.transpose()?,
            object: match self.object {
                ObjectArg::File => Object::File,
                ObjectArg::Voxel => Object::Voxel,
            },
            uses: self.pulse_use.iter().map(use_).collect::<Result<_, _>>()?,
            changed: self.accept_changed,
            soft_delays,
        })
    }

    /// Part of the outcome, so that nobody mistakes an answer for that of the file alone.
    pub(crate) fn report(&self) -> Option<Value> {
        let object = match self.object {
            ObjectArg::File => None,
            ObjectArg::Voxel => Some("voxel"),
        };
        if self.voxel_mm.is_none()
            && object.is_none()
            && self.pulse_use.is_empty()
            && !self.accept_changed
            && self.soft_delay.is_empty()
        {
            return None;
        }
        let mut v = json!({
            "voxel_mm": self.voxel_mm,
            "object": object,
            "pulse_use": self.pulse_use,
            "accept_changed": self.accept_changed,
        });
        if !self.soft_delay.is_empty() {
            v["soft_delay"] = json!(self.soft_delay);
        }
        Some(v)
    }
}

/// Parse three finite comma-separated `f64` values (`x,y,z`) with a contextual name on error.
pub(crate) fn parse_vec3(s: &str, name: &str) -> Result<[f64; 3], Error> {
    let vals: Vec<f64> = s
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| Kind::Usage.error(format!("invalid {name} coordinate '{p}'")))
        })
        .collect::<Result<_, _>>()?;
    vals.try_into()
        .map_err(|_| Kind::Usage.error(format!("{name} must have 3 finite comma-separated values")))
}

/// Parse a Cartesian axis label (`x`/`0`, `y`/`1`, `z`/`2`) into `0..3`.
pub(crate) fn parse_axis_index(s: &str) -> Result<usize, Error> {
    match s.trim().to_ascii_lowercase().as_str() {
        "x" | "0" => Ok(0),
        "y" | "1" => Ok(1),
        "z" | "2" => Ok(2),
        _ => Err(Kind::Usage.error(format!("invalid axis '{s}'; expected x, y, or z"))),
    }
}

#[derive(Clone, Debug, Default, Args)]
pub(crate) struct RfChainArgs {
    /// Optional RF power-amplifier soft compression saturation amplitude in uT.
    #[arg(long)]
    pub(crate) rf_compression_ut: Option<f64>,
    /// Optional RF power-amplifier AM-PM phase distortion in degrees (used with --rf-compression-ut).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true, requires = "rf_compression_ut")]
    pub(crate) rf_am_pm_deg: f64,
    /// Optional RF-to-gradient timing mismatch in microseconds (positive = RF delayed relative to gradients).
    /// The receiver goes on with the k-space positions of the file, so the error stays in the signal.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub(crate) rf_grad_delay_us: f64,
    /// Optional RFPA capacitor droop fraction in [0, 1) during each RF pulse.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) rf_droop_frac: f64,
    /// Optional RFPA capacitor droop time constant in ms (used with --rf-droop-frac > 0).
    #[arg(long, default_value_t = 10.0, requires = "rf_droop_frac")]
    pub(crate) rf_droop_tau_ms: f64,
}

impl RfChainArgs {
    /// True if any RF chain imperfection flag is non-default.
    pub(crate) fn is_active(&self) -> bool {
        self.rf_compression_ut.is_some()
            || self.rf_grad_delay_us != 0.0
            || self.rf_droop_frac != 0.0
    }

    /// Apply GIRF (if provided) and RF chain imperfections (compression/AM-PM, droop, RF-grad delay).
    pub(crate) fn apply(
        &self,
        seq: &seq::Sequence,
        girf: Option<&vlab::hardware::girf::GradientModel>,
    ) -> Result<seq::Sequence, Error> {
        let hw = vlab::hardware::HardwareContext {
            girf,
            rf_compression_ut: self.rf_compression_ut,
            rf_am_pm_deg: self.rf_am_pm_deg,
            rf_grad_delay_s: self.rf_grad_delay_us * 1e-6,
            ..Default::default()
        };
        let mut out = hw.apply_global(seq)?;
        if self.rf_droop_frac != 0.0 {
            vlab::hardware::apply_rf_droop(
                &mut out,
                self.rf_droop_frac,
                self.rf_droop_tau_ms * 1e-3,
            )?;
        }
        if self.rf_grad_delay_us != 0.0 {
            keep_nominal_trajectory(seq, &mut out);
            if let Some(note) = self.delay_note(seq) {
                eprintln!("vlab: {note}");
            }
        }
        Ok(out)
    }

    /// What to tell when no pulse plays during a gradient, so that a delay between the two cannot
    /// put an error in k-space.
    pub(crate) fn delay_note(&self, seq: &seq::Sequence) -> Option<String> {
        let selective = seq.blocks.iter().any(|b| {
            let Some(pulse) = b.rf.map(|i| &seq.rf[i]) else { return false };
            let (from, to) = (pulse.delay, pulse.delay + pulse.rf.duration());
            b.gradients.iter().flatten().any(|&g| {
                seq.gradients[g]
                    .windows(2)
                    .any(|w| w[1].0 > from && w[0].0 < to && (w[0].1 != 0.0 || w[1].1 != 0.0))
            })
        });
        (self.rf_grad_delay_us != 0.0 && !selective).then(|| {
            "no pulse plays during a gradient, so --rf-grad-delay-us changes at most the timing of the pulses".into()
        })
    }

    /// The imperfections that were applied, for the outcome.
    pub(crate) fn report(&self) -> Option<Value> {
        let mut v = serde_json::Map::new();
        if let Some(ut) = self.rf_compression_ut {
            v.insert("compression_ut".into(), json!(ut));
            v.insert("am_pm_deg".into(), json!(self.rf_am_pm_deg));
        }
        if self.rf_grad_delay_us != 0.0 {
            v.insert("rf_grad_delay_us".into(), json!(self.rf_grad_delay_us));
        }
        if self.rf_droop_frac != 0.0 {
            v.insert("droop_frac".into(), json!(self.rf_droop_frac));
            v.insert("droop_tau_ms".into(), json!(self.rf_droop_tau_ms));
        }
        (!v.is_empty()).then_some(Value::Object(v))
    }
}

/// The scanner does not know that its pulses come late: it demodulates, and names the centre of
/// k-space, by the gradients of the file counted from the pulse. In `moved` every pulse has shifted,
/// so the nominal gradients of its block shift along: the area before and after its centre stays
/// that of `file`. The gradients that play keep the error.
fn keep_nominal_trajectory(file: &seq::Sequence, moved: &mut seq::Sequence) {
    let (mut waves, mut rows) = moved.nominal_gradients.take().unwrap_or_else(|| {
        (file.gradients.clone(), file.blocks.iter().map(|b| b.gradients).collect())
    });
    for ((was, now), row) in file.blocks.iter().zip(&moved.blocks).zip(&mut rows) {
        let (Some(i), Some(j)) = (was.rf, now.rf) else { continue };
        let centre = file.rf[i].delay + file.rf[i].center_time();
        let shift = moved.rf[j].delay - file.rf[i].delay;
        if shift == 0.0 || centre <= 0.0 || centre >= was.duration {
            continue;
        }
        for slot in row.iter_mut() {
            let Some(g) = *slot else { continue };
            waves.push(moved_along(&waves[g], centre, shift, was.duration));
            *slot = Some(waves.len() - 1);
        }
    }
    moved.nominal_gradients = Some((waves, rows));
}

/// `wave` with the moment `centre` moved by `shift` within a block of `length` seconds. Both sides
/// stretch or shrink in time and change in strength the other way, so each keeps its area.
fn moved_along(wave: &[(f64, f64)], centre: f64, shift: f64, length: f64) -> Vec<(f64, f64)> {
    let to = centre + shift;
    let (before, after) = (to / centre, (length - to) / (length - centre));
    let left = |t: f64, v: f64| (t * before, v / before);
    let right = |t: f64, v: f64| (to + (t - centre) * after, v / after);
    let mut out = Vec::with_capacity(wave.len() + 2);
    for (n, &(t, v)) in wave.iter().enumerate() {
        if n > 0 && wave[n - 1].0 < centre && t > centre {
            let (t0, v0) = wave[n - 1];
            let middle = v0 + (v - v0) * (centre - t0) / (t - t0);
            out.extend([left(centre, middle), right(centre, middle)]);
        }
        if t == centre {
            // Also here the strength differs between the two sides.
            out.extend([left(t, v), right(t, v)]);
        } else {
            out.push(if t < centre { left(t, v) } else { right(t, v) });
        }
    }
    out
}

/// JSON with one line per field, and one per row of a table.
pub(crate) fn lines(out: &mut impl Write, value: &Value) -> io::Result<()> {
    writeln!(out, "{{")?;
    for (i, (name, v)) in value.as_object().into_iter().flatten().enumerate() {
        if i > 0 {
            writeln!(out, ",")?;
        }
        write!(out, "  \"{name}\": ")?;
        if let Value::Array(rows) = v
            && rows.iter().any(Value::is_object)
        {
            writeln!(out, "[")?;
            for (j, row) in rows.iter().enumerate() {
                if j > 0 {
                    writeln!(out, ",")?;
                }
                out.write_all(b"    ")?;
                serde_json::to_writer(&mut *out, row)?;
            }
            write!(out, "\n  ]")?;
        } else {
            serde_json::to_writer(&mut *out, v)?;
        }
    }
    writeln!(out, "\n}}")
}

pub(crate) fn output(
    code: u8,
    print: impl FnOnce(&mut BufWriter<io::StdoutLock<'_>>) -> io::Result<()>,
) -> ExitCode {
    let mut out = BufWriter::new(io::stdout().lock());
    let write = print(&mut out).and_then(|()| out.flush());
    if let Err(e) = write
        && e.kind() != io::ErrorKind::BrokenPipe
    {
        eprintln!("vlab: {e}");
        return ExitCode::from(1);
    }
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nominal_gradient_keeps_its_area_on_both_sides_of_a_late_pulse() {
        let area = |w: &[(f64, f64)], a: f64, b: f64| -> f64 {
            w.windows(2)
                .map(|p| {
                    let ((t0, v0), (t1, v1)) = (p[0], p[1]);
                    let (lo, hi) = (t0.max(a), t1.min(b));
                    if hi <= lo {
                        return 0.0;
                    }
                    let at = |t: f64| v0 + (v1 - v0) * (t - t0) / (t1 - t0);
                    (at(lo) + at(hi)) / 2.0 * (hi - lo)
                })
                .sum()
        };
        // On from the previous block at 3 mT/m, and one point exactly at the centre of the pulse.
        for wave in [
            vec![(0.0, 0.003), (2e-4, 0.01), (2.2e-3, 0.01), (2.4e-3, 0.0)],
            vec![(0.0, 0.0), (1.2e-3, 0.01), (2.4e-3, 0.004)],
        ] {
            for shift in [5e-6, -5e-6, 5e-5] {
                let new = moved_along(&wave, 1.2e-3, shift, 2.4e-3);
                let middle = 1.2e-3 + shift;
                assert!((area(&new, 0.0, middle) - area(&wave, 0.0, 1.2e-3)).abs() < 1e-18);
                assert!((area(&new, middle, 2.4e-3) - area(&wave, 1.2e-3, 2.4e-3)).abs() < 1e-18);
                assert!(new.windows(2).all(|p| p[1].0 >= p[0].0));
            }
        }
    }

    #[test]
    fn every_command_reads_the_given_options_alike() {
        #[derive(clap::Parser)]
        struct Only {
            #[command(flatten)]
            given: GivenArgs,
        }
        let parse = |args: &[&str]| {
            let args = std::iter::once("x").chain(args.iter().copied());
            <Only as clap::Parser>::parse_from(args).given.given()
        };
        // One number was refused by `vlab image` alone, short names by all the others.
        assert_eq!(parse(&["--voxel-mm", "1"]).unwrap().voxel, Some([1e-3; 3]));
        assert_eq!(parse(&["--voxel-mm", "1,2,3"]).unwrap().voxel, Some([1e-3, 2e-3, 3e-3]));
        let uses = parse(&["--pulse-use", "e,2=refocusing"]).unwrap().uses;
        assert_eq!(uses, [(None, RfUse::Excitation), (Some(2), RfUse::Refocusing)]);
        for bad in [["--voxel-mm", "1,2"], ["--voxel-mm", "a"], ["--pulse-use", "0=e"]] {
            assert_eq!(parse(&bad).unwrap_err().kind, Kind::Usage);
        }
    }

    #[test]
    fn a_table_of_fields_has_a_limit() {
        assert_eq!(fields("0.8:1.2:0.2", "-10,10").unwrap().len(), 6);
        assert_eq!(fields("1", "0:99999:1").unwrap().len(), 100_000);
        let long = ["0:99999:1"; 3].join(",");
        for (b1, b0) in [("0:1:0.001", "0:999:1"), ("1", &long), (&long, "0")] {
            assert_eq!(fields(b1, b0).unwrap_err().kind, Kind::Refused);
        }
    }
}
