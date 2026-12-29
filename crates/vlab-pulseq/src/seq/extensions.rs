use super::{SoftDelay, TriggerEvent, Waveform, rotations::parse_rotation_matrix};
use std::{cell::Cell, collections::BTreeMap, str::SplitWhitespace};

pub(super) type Rows<'a> = Vec<(usize, &'a str)>;

/// The fields of one line, with errors that name the line.
pub(super) struct Fields<'a> {
    pub(super) line: usize,
    pub(super) it: SplitWhitespace<'a>,
}

impl<'a> Fields<'a> {
    pub(super) fn new((line, text): (usize, &'a str)) -> Self {
        Fields { line, it: text.split_whitespace() }
    }

    pub(super) fn text(&mut self) -> Result<&'a str, String> {
        self.it.next().ok_or_else(|| format!("line {}: too few fields", self.line))
    }

    pub(super) fn num(&mut self) -> Result<f64, String> {
        let s = self.text()?;
        s.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("line {}: '{s}' is not a number", self.line))
    }

    /// A whole number of zero or more.
    pub(super) fn id(&mut self) -> Result<usize, String> {
        let s = self.text()?;
        s.parse().map_err(|_| format!("line {}: '{s}' is not a valid id or count", self.line))
    }

    /// The same for a last column that may be absent, which counts as 0.
    pub(super) fn id_or_zero(&mut self) -> Result<usize, String> {
        if self.it.clone().next().is_none() { Ok(0) } else { self.id() }
    }

    /// A time of zero or more, scaled to seconds.
    pub(super) fn time(&mut self, unit: f64) -> Result<f64, String> {
        let v = self.num()?;
        if v < 0.0 {
            return Err(format!("line {}: negative time {v}", self.line));
        }
        Ok(v * unit)
    }

    /// Time shape: 0 is the default raster, -1 is twice the raster density.
    pub(super) fn time_shape(&mut self) -> Result<TimeShape, String> {
        match self.text()? {
            "0" => Ok(TimeShape::Raster),
            "-1" => Ok(TimeShape::HalfRaster),
            s => s
                .parse()
                .map(TimeShape::Id)
                .map_err(|_| format!("line {}: '{s}' is not a time shape", self.line)),
        }
    }

    pub(super) fn end(mut self) -> Result<(), String> {
        match self.it.next() {
            Some(s) => Err(format!("line {}: unexpected field '{s}'", self.line)),
            None => Ok(()),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum TimeShape {
    Raster,
    HalfRaster,
    Id(usize),
}

/// Splits the file into sections and drops comments and empty lines.
pub(super) fn sections(text: &str) -> Result<Vec<(String, Rows<'_>)>, String> {
    let mut out: Vec<(String, Rows)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') || line.starts_with("extension ") {
            if out.iter().any(|(name, _)| name == line) {
                return Err(format!("line {}: section {line} occurs twice", i + 1));
            }
            out.push((line.to_string(), Vec::new()));
        } else {
            let (_, rows) = out
                .last_mut()
                .ok_or_else(|| format!("line {}: text before the first section", i + 1))?;
            rows.push((i + 1, line));
        }
    }
    Ok(out)
}

/// Pulseq compression: run lengths on the derivative. From version 1.4 a shape that holds as many
/// numbers as samples is not compressed; in 1.3 (`always`) every shape is.
pub(super) fn decompress(packed: &[f64], n: usize, always: bool) -> Result<Vec<f64>, String> {
    if packed.len() == n && !always {
        return Ok(packed.to_vec());
    }
    let mut out = Vec::with_capacity(n);
    let mut sum = 0.0;
    let mut i = 0;
    while i < packed.len() {
        let mut repeat = 1;
        let step = packed[i];
        if i + 2 < packed.len() && packed[i + 1] == step {
            let extra = packed[i + 2];
            if extra < 0.0 || extra.fract().abs() > 1e-6 || extra > n as f64 {
                return Err(format!("invalid repeat count {extra}"));
            }
            repeat = extra.round() as usize + 2;
            i += 2;
        }
        i += 1;
        if out.len() + repeat > n {
            return Err("more samples than announced".into());
        }
        for _ in 0..repeat {
            sum += step;
            if !sum.is_finite() {
                return Err("shape sample is not finite".into());
            }
            out.push(sum);
        }
    }
    if out.len() != n {
        return Err(format!("{} samples instead of {n}", out.len()));
    }
    Ok(out)
}

/// Samples that all shapes, pulses, gradients and readouts of one file may hold together. They take
/// at most about half a gigabyte. Compression and shared shapes let a file of a few lines ask for
/// far more than that.
pub(super) const MAX_SAMPLES: usize = 20_000_000;

pub(super) struct Budget(pub(super) Cell<usize>);

impl Budget {
    /// Call this before the memory is claimed.
    pub(super) fn take(&self, samples: usize) -> Result<(), String> {
        let left = self.0.get().checked_sub(samples);
        self.0.set(left.ok_or_else(|| {
            format!("{samples} more samples; a file may hold {MAX_SAMPLES} in total")
        })?);
        Ok(())
    }
}

pub(super) fn shapes(
    rows: &Rows,
    budget: &Budget,
    always_packed: bool,
) -> Result<BTreeMap<usize, Vec<f64>>, String> {
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < rows.len() {
        let mut keyword = |name: &str| -> Result<usize, String> {
            let row = *rows.get(i).ok_or("incomplete shape at the end of the file")?;
            i += 1;
            let mut f = Fields::new(row);
            if !f.text()?.eq_ignore_ascii_case(name) {
                return Err(format!("line {}: expected {name}", row.0));
            }
            let v = f.id()?;
            f.end()?;
            Ok(v)
        };
        let id = keyword("shape_id")?;
        let n = keyword("num_samples")?;
        if n == 0 {
            return Err(format!("shape {id}: no samples"));
        }
        budget.take(n).map_err(|e| format!("shape {id}: {e}"))?;
        let mut packed = Vec::new();
        while i < rows.len() && !rows[i].1.to_ascii_lowercase().starts_with("shape_id") {
            let mut f = Fields::new(rows[i]);
            packed.push(f.num()?);
            f.end()?;
            i += 1;
        }
        let samples =
            decompress(&packed, n, always_packed).map_err(|e| format!("shape {id}: {e}"))?;
        if out.insert(id, samples).is_some() {
            return Err(format!("shape {id} occurs twice"));
        }
    }
    Ok(out)
}

/// Reads a table whose first column is an id, and returns the rows in order with an index.
pub(super) fn events<T>(
    rows: &Rows,
    what: &str,
    start: usize,
    index: &mut BTreeMap<usize, usize>,
    mut read: impl FnMut(&mut Fields) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let mut out = Vec::with_capacity(rows.len());
    for &row in rows {
        let mut f = Fields::new(row);
        let id = f.id()?;
        if id == 0 || index.insert(id, start + out.len()).is_some() {
            return Err(format!("line {}: {what} id {id} is zero or occurs twice", row.0));
        }
        out.push(read(&mut f).map_err(|e| format!("{e} ({what} {id})"))?);
        f.end()?;
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ExtensionKind {
    Label { inc: bool },
    Trigger,
    SoftDelay,
    Shim,
    Rotation,
}

/// The tables behind `[EXTENSIONS]`. After `check` every row of a chain has its table row and its
/// successor.
#[derive(Default)]
pub(super) struct Payloads<'a> {
    /// Per type id in the file.
    pub(super) kinds: BTreeMap<usize, ExtensionKind>,
    /// Per type and row.
    pub(super) labels: BTreeMap<(usize, usize), (i32, String)>,
    pub(super) triggers: BTreeMap<usize, TriggerEvent>,
    pub(super) soft_delays: BTreeMap<usize, SoftDelay>,
    /// Unread rows of RF_SHIMS: only the reader of parallel transmission uses them.
    pub(super) shims: BTreeMap<usize, (usize, &'a str)>,
    /// 3x3 orthogonal rotation matrices (logical -> physical) from Pulseq 1.5.1 `ROTATIONS`.
    pub(super) rotations: BTreeMap<usize, [[f64; 3]; 3]>,
}

impl<'a> Payloads<'a> {
    pub(super) fn read(sections: &[(String, Rows<'a>)]) -> Result<Self, String> {
        let mut out = Self::default();
        for (header, rows) in sections {
            let Some(fields) = header.strip_prefix("extension ") else { continue };
            let wrong = |e: &str| format!("section '{header}': {e}");
            let mut f = Fields { line: 0, it: fields.split_whitespace() };
            let kind = match f.it.next() {
                Some("LABELSET") => ExtensionKind::Label { inc: false },
                Some("LABELINC") => ExtensionKind::Label { inc: true },
                Some("TRIGGERS") => ExtensionKind::Trigger,
                Some("SOFT_DELAY") => ExtensionKind::SoftDelay,
                Some("RF_SHIMS") => ExtensionKind::Shim,
                Some("ROTATIONS") => ExtensionKind::Rotation,
                _ => return Err(format!("unknown section '{header}'")),
            };
            let ty = (f.it.next().and_then(|s| s.parse::<usize>().ok()))
                .filter(|&ty| ty > 0 && f.it.next().is_none())
                .ok_or_else(|| wrong("expected one type number above zero"))?;
            if out.kinds.values().any(|&k| k == kind) || out.kinds.insert(ty, kind).is_some() {
                return Err(wrong("extension or type number occurs twice"));
            }
            for &row in rows {
                let mut f = Fields::new(row);
                let id = f.id()?;
                let new = match kind {
                    ExtensionKind::Label { .. } => {
                        let value = f.num()?;
                        if value.fract() != 0.0 || i32::try_from(value as i64).is_err() {
                            return Err(format!("line {}: invalid label value {value}", row.0));
                        }
                        let label = f.text()?.to_ascii_uppercase();
                        out.labels.insert((ty, id), (value as i32, label)).is_none()
                    }
                    ExtensionKind::Trigger => {
                        let (trigger_type, channel) = (f.id()?, f.id()?);
                        let (delay_s, duration_s) = (f.time(1e-6)?, f.time(1e-6)?);
                        let event = TriggerEvent { trigger_type, channel, delay_s, duration_s };
                        out.triggers.insert(id, event).is_none()
                    }
                    ExtensionKind::SoftDelay => {
                        let (num, offset_s, factor) = (f.id()?, f.num()? * 1e-6, f.num()?);
                        if factor == 0.0 {
                            return Err(format!("line {}: soft delay with factor 0", row.0));
                        }
                        let hint = f.text()?.to_string();
                        let delay = SoftDelay { num, offset_s, factor, hint };
                        out.soft_delays.insert(id, delay).is_none()
                    }
                    ExtensionKind::Shim => {
                        // Read by `ptx`, which also checks the number of channels.
                        let first = out.shims.insert(id, row).is_none();
                        if id == 0 || !first {
                            return Err(format!(
                                "line {}: extension row {id} is zero or occurs twice",
                                row.0
                            ));
                        }
                        continue;
                    }
                    ExtensionKind::Rotation => {
                        let mut vals = Vec::with_capacity(9);
                        for tok in f.it.by_ref() {
                            let v = tok.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(
                                || format!("line {}: '{tok}' is not a valid rotation entry", row.0),
                            )?;
                            vals.push(v);
                        }
                        let mat = parse_rotation_matrix(&vals, row.0)?;
                        out.rotations.insert(id, mat).is_none()
                    }
                };
                if id == 0 || !new {
                    return Err(format!(
                        "line {}: extension row {id} is zero or occurs twice",
                        row.0
                    ));
                }
                f.end()?;
            }
        }
        Ok(out)
    }

    /// Checks that every row of the chain from `id` leads somewhere. Rows that no block uses cannot
    /// change anything. `checked` holds the rows that passed before.
    pub(super) fn check(
        &self,
        mut id: usize,
        extensions: &[(usize, usize, usize)],
        index: &BTreeMap<usize, usize>,
        checked: &mut [bool],
    ) -> Result<(), String> {
        while id != 0 {
            let Some(&i) = index.get(&id) else {
                return Err(format!("extension {id} does not exist"));
            };
            if std::mem::replace(&mut checked[i], true) {
                break;
            }
            let (ty, row, next) = extensions[i];
            let found = match self.kinds.get(&ty) {
                Some(ExtensionKind::Label { .. }) => self.labels.contains_key(&(ty, row)),
                Some(ExtensionKind::Trigger) => self.triggers.contains_key(&row),
                Some(ExtensionKind::SoftDelay) => self.soft_delays.contains_key(&row),
                Some(ExtensionKind::Shim) => self.shims.contains_key(&row),
                Some(ExtensionKind::Rotation) => self.rotations.contains_key(&row),
                None => return Err(format!("extension {id}: type {ty} does not exist")),
            };
            if !found {
                return Err(format!("extension {id}: row {row} of type {ty} does not exist"));
            }
            if next != 0 && !index.contains_key(&next) {
                return Err(format!("extension {id}: next extension {next} does not exist"));
            }
            id = next;
        }
        Ok(())
    }
}

/// The rest of a line of `[GRADIENTS]` after its id.
pub(super) fn free_gradient(
    f: &mut Fields,
    gamma: f64,
    v15: bool,
    dt: f64,
    shapes: &BTreeMap<usize, Vec<f64>>,
    budget: &Budget,
) -> Result<Waveform, String> {
    let shape = |id: usize| shapes.get(&id).ok_or_else(|| format!("shape {id} does not exist"));
    let amplitude = f.num()? / gamma;
    let edges = if v15 { Some((f.num()?, f.num()?)) } else { None };
    let values = shape(f.id()?)?;
    let time = f.time_shape()?;
    let delay = f.time(1e-6)?;
    let n = values.len();
    budget.take(n)?;
    if !v15 && matches!(time, TimeShape::HalfRaster) {
        return Err("gradients at half the raster exist from Pulseq 1.5".into());
    }
    let mut w: Waveform = match time {
        TimeShape::Raster => values
            .iter()
            .enumerate()
            .map(|(i, v)| (delay + (i as f64 + 0.5) * dt, v * amplitude))
            .collect(),
        TimeShape::HalfRaster => values
            .iter()
            .enumerate()
            .map(|(i, v)| (delay + (i as f64 + 1.0) * dt / 2.0, v * amplitude))
            .collect(),
        TimeShape::Id(id) => {
            let t = shape(id)?;
            if n < 2 || t.len() != n || t.windows(2).any(|w| w[1] <= w[0]) || t[0] < 0.0 {
                return Err("time shape does not increase or has the wrong length".into());
            }
            t.iter().zip(values).map(|(t, v)| (delay + t * dt, v * amplitude)).collect()
        }
    };
    // Samples on the raster lie between its edges, so the edges need their own values.
    if !matches!(time, TimeShape::Id(_)) {
        let end = match time {
            TimeShape::Raster => n as f64 * dt,
            _ => (n as f64 + 1.0) * dt / 2.0,
        };
        let (first, last) = match edges {
            Some((a, b)) => (a / gamma, b / gamma),
            // Version 1.4 leaves the edges out: extrapolate, as the Pulseq toolbox does.
            None if n > 1 => ((3.0 * w[0].1 - w[1].1) / 2.0, (3.0 * w[n - 1].1 - w[n - 2].1) / 2.0),
            None => (w[0].1, w[0].1),
        };
        w.insert(0, (delay, first));
        w.push((delay + end, last));
    }
    if !w.iter().all(|p| p.0.is_finite() && p.1.is_finite()) {
        return Err("amplitude or time is out of range".into());
    }
    Ok(w)
}

/// The rest of a line of `[TRAP]` after its id.
pub(super) fn trapezoid(f: &mut Fields, gamma: f64) -> Result<Waveform, String> {
    let a = f.num()? / gamma;
    let (rise, flat, fall) = (f.time(1e-6)?, f.time(1e-6)?, f.time(1e-6)?);
    let t = f.time(1e-6)?;
    Ok(vec![(t, 0.0), (t + rise, a), (t + rise + flat, a), (t + rise + flat + fall, 0.0)])
}

pub(super) struct Raster {
    pub(super) rf: f64,
    pub(super) gradient: f64,
    pub(super) block: f64,
}
