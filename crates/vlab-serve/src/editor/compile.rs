//! From a project to a signed Pulseq 1.5 file.

use super::{
    expr::{Expr, Formula, Scope, valid_name},
    project::{Adc, Block, Gradient, ImportedRf, Loop, Node, Project, Pulse, Rf, Size},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    f64::consts::{PI, TAU},
    fmt::Write,
};
use vlab_core::GAMMA_HZ_PER_T;

/// A file of this size still opens and redraws smoothly in the browser.
pub const MAX_BLOCKS: usize = 200_000;
/// Samples of all formula waveforms together.
const MAX_SAMPLES: usize = 4_000_000;
/// A pulse of at least this many µs is stored in steps of 10 µs if its length allows.
const COARSE_FROM_US: f64 = 1_000.0;

/// What is wrong, and where: the block or loop, and its field.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Problem {
    pub node: Option<u32>,
    pub field: String,
    pub message: String,
}

impl Problem {
    pub fn general(field: &str, message: impl Into<String>) -> Self {
        Problem { node: None, field: field.into(), message: message.into() }
    }
}

/// First, lowest and highest value of a field over all repetitions.
pub type Span = [f64; 3];

#[derive(Debug, Default)]
pub struct Compiled {
    pub text: String,
    /// The node that made each block of the file.
    pub nodes: Vec<u32>,
    pub warnings: Vec<Problem>,
    pub values: BTreeMap<u32, BTreeMap<String, Span>>,
    pub params: Vec<f64>,
    pub fov_mm: [f64; 3],
    pub matrix: [usize; 2],
}

/// Numbered events; equal ones share a number.
#[derive(Default)]
struct Library {
    seen: HashMap<String, usize>,
    rows: String,
}

impl Library {
    fn add(&mut self, next: &mut usize, body: String) -> usize {
        if let Some(&id) = self.seen.get(&body) {
            return id;
        }
        *next += 1;
        let _ = writeln!(self.rows, "{next} {body}");
        self.seen.insert(body, *next);
        *next
    }
}

struct Builder<'a> {
    project: &'a Project,
    scope: Scope,
    rf: Library,
    free: Library,
    trap: Library,
    adc: Library,
    shapes: HashMap<Vec<u64>, usize>,
    shape_text: String,
    next_rf: usize,
    /// Free gradients and trapezoids share one series of numbers.
    next_gradient: usize,
    next_adc: usize,
    next_shape: usize,
    samples: usize,
    blocks: String,
    warned: BTreeSet<(u32, String)>,
    out: Compiled,
}

/// Ten digits: far below what any scanner resolves, and equal events stay equal.
fn number(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".into();
    }
    let short: f64 = format!("{v:.9e}").parse().unwrap_or(v);
    format!("{short}")
}

/// Everything a field needs to report a problem.
#[derive(Clone, Copy)]
struct At<'s> {
    node: u32,
    event: &'s str,
}

impl At<'_> {
    fn field(&self, name: &str) -> String {
        if self.event.is_empty() { name.into() } else { format!("{}.{name}", self.event) }
    }
    fn problem(&self, name: &str, message: impl Into<String>) -> Problem {
        Problem { node: Some(self.node), field: self.field(name), message: message.into() }
    }
}

pub fn compile(project: &Project) -> Result<Compiled, Problem> {
    if project.format != 1 {
        return Err(Problem::general(
            "format",
            format!("this version reads project format 1, not {}", project.format),
        ));
    }
    let r = project.raster;
    for (name, v) in [("rf", r.rf), ("gradient", r.gradient), ("block", r.block), ("adc", r.adc)] {
        if !(1e-9..=1e-3).contains(&v) {
            return Err(Problem::general(
                "raster",
                format!("the {name} raster of {v} s is invalid"),
            ));
        }
    }
    let mut b = Builder {
        project,
        scope: Scope::new(),
        rf: Library::default(),
        free: Library::default(),
        trap: Library::default(),
        adc: Library::default(),
        shapes: HashMap::new(),
        shape_text: String::new(),
        next_rf: 0,
        next_gradient: 0,
        next_adc: 0,
        next_shape: project.shapes.keys().next_back().copied().unwrap_or(0),
        samples: 0,
        blocks: String::new(),
        warned: BTreeSet::new(),
        out: Compiled::default(),
    };
    for p in &project.params {
        let field = format!("params.{}", p.name);
        let fail = |m: String| Problem::general(&field, m);
        valid_name(&p.name).map_err(fail)?;
        let v = p.value.eval(&b.scope).map_err(fail)?;
        if b.scope.insert(p.name.clone(), v).is_some() {
            return Err(fail(format!("parameter ‘{}’ exists twice", p.name)));
        }
        b.out.params.push(v);
    }
    for (i, e) in project.fov_mm.iter().enumerate() {
        let v = e.eval(&b.scope).map_err(|m| Problem::general("fov_mm", m))?;
        if !(0.01..=5_000.0).contains(&v) {
            return Err(Problem::general("fov_mm", "the field of view runs from 0.01 to 5000 mm"));
        }
        b.out.fov_mm[i] = v;
    }
    for (i, e) in project.matrix.iter().enumerate() {
        let v = e.eval(&b.scope).map_err(|m| Problem::general("matrix", m))?;
        if v.fract() != 0.0 || !(1.0..=4096.0).contains(&v) {
            return Err(Problem::general("matrix", "the matrix is a whole number from 1 to 4096"));
        }
        b.out.matrix[i] = v as usize;
    }
    b.nodes(&project.items, 0)?;
    if b.out.nodes.is_empty() {
        return Err(Problem::general("items", "the sequence holds no blocks yet"));
    }
    Ok(b.finish())
}

/// Amplitude and phase (radians) of a pulse at `x`, from -1 at its start to 1 at its end.
type Envelope<'a> = Box<dyn Fn(f64) -> Result<(f64, f64), String> + 'a>;

impl Builder<'_> {
    fn nodes(&mut self, items: &[Node], depth: usize) -> Result<(), Problem> {
        for item in items {
            match item {
                Node::Block(block) => self.block(block)?,
                Node::Loop(l) => self.repeat(l, depth)?,
            }
        }
        Ok(())
    }

    fn repeat(&mut self, l: &Loop, depth: usize) -> Result<(), Problem> {
        let at = At { node: l.id, event: "" };
        if depth >= 16 {
            return Err(at.problem("items", "loops go 16 levels deep at most"));
        }
        valid_name(&l.var).map_err(|m| at.problem("var", m))?;
        if self.scope.contains_key(&l.var) {
            return Err(at.problem("var", format!("the name ‘{}’ is already in use", l.var)));
        }
        let count = l.count.eval(&self.scope).map_err(|m| at.problem("count", m))?;
        if count.fract() != 0.0 || !(0.0..=1e6).contains(&count) {
            return Err(at.problem("count", format!("{count} is no whole number of repetitions")));
        }
        self.note(at, "count", count);
        if l.items.is_empty() {
            return Ok(());
        }
        for i in 0..count as usize {
            self.scope.insert(l.var.clone(), i as f64);
            self.nodes(&l.items, depth + 1)?;
        }
        self.scope.remove(&l.var);
        Ok(())
    }

    fn note(&mut self, at: At, name: &str, v: f64) {
        self.out
            .values
            .entry(at.node)
            .or_default()
            .entry(at.field(name))
            .and_modify(|s| *s = [s[0], s[1].min(v), s[2].max(v)])
            .or_insert([v; 3]);
    }

    fn warn(&mut self, at: At, name: &str, message: String) {
        if self.warned.insert((at.node, at.field(name))) {
            self.out.warnings.push(at.problem(name, message));
        }
    }

    fn get(&self, at: At, name: &str, e: &Expr, lo: f64, hi: f64) -> Result<f64, Problem> {
        let v = e.eval(&self.scope).map_err(|m| at.problem(name, m))?;
        if v < lo || v > hi {
            return Err(at.problem(name, format!("{} is outside {lo} to {hi}", number(v))));
        }
        Ok(v)
    }

    /// A time in µs on a raster (µs). Moving it is allowed, but never without a warning.
    fn time(&mut self, at: At, name: &str, e: &Expr, raster: f64, hi: f64) -> Result<f64, Problem> {
        let v = self.get(at, name, e, 0.0, hi)?;
        let on = (v / raster).round() * raster;
        if (on - v).abs() > 1e-6 * raster.max(1.0) {
            let (from, to, step) = (number(v), number(on), number(raster));
            self.warn(at, name, format!("{from} µs moved to {to} µs, on the raster of {step} µs"));
        }
        Ok(on)
    }

    fn shape(&mut self, values: &[f64]) -> usize {
        let key: Vec<u64> = values.iter().map(|v| (v * 1e9).round() as i64 as u64).collect();
        if let Some(&id) = self.shapes.get(&key) {
            return id;
        }
        self.next_shape += 1;
        write_shape(&mut self.shape_text, self.next_shape, &rounded(values));
        self.shapes.insert(key, self.next_shape);
        self.next_shape
    }

    fn sampled(&mut self, at: At, n: usize) -> Result<(), Problem> {
        self.samples += n;
        if self.samples > MAX_SAMPLES {
            return Err(at.problem("duration", "the waveforms hold too many samples together"));
        }
        Ok(())
    }

    fn block(&mut self, block: &Block) -> Result<(), Problem> {
        let at = At { node: block.id, event: "" };
        if self.out.nodes.len() >= MAX_BLOCKS {
            return Err(at.problem("", format!("the sequence has more than {MAX_BLOCKS} blocks")));
        }
        let mut end = 0.0_f64;
        let mut ids = [0usize; 5];
        if let Some(rf) = &block.rf {
            let (id, stop) = self.pulse(At { event: "rf", ..at }, rf)?;
            ids[0] = id;
            end = end.max(stop);
        }
        for (i, (g, event)) in
            [(&block.gx, "gx"), (&block.gy, "gy"), (&block.gz, "gz")].into_iter().enumerate()
        {
            if let Some(g) = g {
                let (id, stop) = self.gradient(At { event, ..at }, g)?;
                ids[i + 1] = id;
                end = end.max(stop);
            }
        }
        if let Some(adc) = &block.adc {
            let (id, stop) = self.readout(At { event: "adc", ..at }, adc)?;
            ids[4] = id;
            end = end.max(stop);
        }
        let raster = self.project.raster.block * 1e6;
        let mut steps = (end / raster - 1e-6).ceil().max(0.0);
        if let Some(e) = &block.duration {
            let ms = self.get(at, "duration", e, 0.0, 1e6)?;
            let wanted = (ms * 1e3 / raster).round();
            if (wanted * raster - ms * 1e3).abs() > 1e-6 * raster.max(1.0) {
                let (from, to) = (number(ms), number(wanted * raster * 1e-3));
                self.warn(at, "duration", format!("{from} ms moved to {to} ms, on the raster"));
            }
            if wanted < steps {
                return Err(at.problem(
                    "duration",
                    format!(
                        "{} ms is too short: the events last {} ms",
                        number(ms),
                        number(end * 1e-3)
                    ),
                ));
            }
            steps = wanted;
        }
        self.note(at, "duration_ms", steps * raster * 1e-3);
        self.note(at, "events_ms", end * 1e-3);
        let [rf, gx, gy, gz, adc] = ids;
        let nr = self.out.nodes.len() + 1;
        let _ = writeln!(self.blocks, "{nr} {steps} {rf} {gx} {gy} {gz} {adc} {}", block.ext);
        self.out.nodes.push(block.id);
        Ok(())
    }

    fn pulse(&mut self, at: At, rf: &Rf) -> Result<(usize, f64), Problem> {
        let (pulse, wave): (&Pulse, Envelope) = match rf {
            Rf::Imported(e) => return self.imported_pulse(at, e),
            Rf::Block(p) => (p, Box::new(|_| Ok((1.0, 0.0)))),
            Rf::Sinc { pulse, tbw, window } => {
                let tbw = self.get(at, "tbw", tbw, 0.1, 200.0)?;
                let window = self.get(at, "window", window, 0.0, 0.5)?;
                let f = move |x: f64| {
                    let a = PI * tbw * x / 2.0;
                    let sinc = if a.abs() < 1e-9 { 1.0 } else { a.sin() / a };
                    Ok((sinc * (1.0 - window + window * (PI * x).cos()), 0.0))
                };
                (pulse, Box::new(f))
            }
            Rf::Gauss { pulse, tbw } => {
                let tbw = self.get(at, "tbw", tbw, 0.1, 200.0)?;
                // Full width at half maximum in frequency = tbw / duration.
                let sigma = 2.0 * (2.0 * 2f64.ln()).sqrt() / (PI * tbw);
                (pulse, Box::new(move |x| Ok(((-0.5 * (x / sigma).powi(2)).exp(), 0.0))))
            }
            Rf::Sech { pulse, beta, mu } => {
                if pulse.b1_ut.is_none() {
                    return Err(at.problem("b1_ut", "an adiabatic pulse needs its peak B1"));
                }
                let beta = self.get(at, "beta", beta, 0.0, 50.0)?;
                let mu = self.get(at, "mu", mu, -100.0, 100.0)?;
                let f = move |x: f64| {
                    let sech = 1.0 / (beta * x).cosh();
                    Ok((sech, mu * sech.ln()))
                };
                (pulse, Box::new(f))
            }
            Rf::Formula { pulse, amplitude, phase_curve } => {
                let a = amplitude.formula().map_err(|m| at.problem("amplitude", m))?;
                let p = phase_curve.formula().map_err(|m| at.problem("phase_curve", m))?;
                let scope = self.scope.clone();
                let f = move |x| {
                    Ok((a.eval_at(&scope, "x", x)?, p.eval_at(&scope, "x", x)?.to_radians()))
                };
                (pulse, Box::new(f))
            }
        };
        let raster = self.project.raster.rf * 1e6;
        let ms = self.get(at, "duration", &pulse.duration, 1e-3, 1e4)?;
        let duration = self.time(at, "duration", &(ms * 1e3).into(), raster, 1e7)?;
        let delay = self.time(at, "delay", &pulse.delay, raster, 1e7)?;
        let phase = self.get(at, "phase", &pulse.phase, -1e9, 1e9)?.rem_euclid(360.0).to_radians();
        let freq = self.get(at, "freq", &pulse.freq, -1e6, 1e6)?;
        let when = self.get(at, "when", &pulse.when, -1e9, 1e9)?;
        if !matches!(pulse.use_.as_str(), "e" | "r" | "i" | "s" | "p" | "o" | "u") {
            return Err(at.problem("use", format!("Pulseq has no use ‘{}’", pulse.use_)));
        }
        let steps = (duration / raster).round();
        if steps < 1.0 {
            return Err(at.problem("duration", "the pulse is shorter than one step of the raster"));
        }

        let flat = matches!(rf, Rf::Block(_));
        let coarse = duration >= COARSE_FROM_US
            && raster < 10.0
            && (duration / 10.0).fract().abs() < 1e-9
            && (10.0 / raster).fract().abs() < 1e-9;
        let step = if flat {
            duration
        } else if coarse {
            10.0
        } else {
            raster
        };
        let n = (duration / step).round() as usize;
        self.sampled(at, n)?;
        let mut samples = Vec::with_capacity(n);
        for k in 0..n {
            let x = 2.0 * (k as f64 + 0.5) / n as f64 - 1.0;
            samples.push(wave(x).map_err(|m| at.problem("amplitude", m))?);
        }
        let peak = samples.iter().fold(0.0_f64, |m, s| m.max(s.0.abs()));
        if peak <= 0.0 {
            return Err(at.problem("amplitude", "the pulse is zero everywhere"));
        }
        let (re, im) = samples
            .iter()
            .fold((0.0, 0.0), |(r, i), (a, p)| (r + a * p.cos() / peak, i + a * p.sin() / peak));
        let area = re.hypot(im) * step * 1e-6;
        let amplitude = match &pulse.b1_ut {
            Some(b1) => self.get(at, "b1_ut", b1, 0.0, 1e4)? * 1e-6 * GAMMA_HZ_PER_T,
            None => {
                let flip = self.get(at, "flip", &pulse.flip, 0.0, 3_600.0)?;
                if area < 1e-3 * duration * 1e-6 {
                    return Err(at.problem(
                        "flip",
                        "the lobes of this pulse cancel, so give its peak B1 instead of a flip angle",
                    ));
                }
                flip / 360.0 / area
            }
        };
        self.note(at, "b1_ut", amplitude / GAMMA_HZ_PER_T * 1e6);
        self.note(at, "flip", amplitude * area * 360.0);
        self.note(at, "duration_us", duration);
        self.note(at, "delay_us", delay);
        self.note(at, "phase", phase.to_degrees());
        let end = delay + duration;
        if when == 0.0 || amplitude == 0.0 {
            return Ok((0, end));
        }

        // Pulseq keeps magnitudes positive; a negative lobe is half a turn of phase.
        let magnitude: Vec<f64> = samples.iter().map(|s| s.0.abs() / peak).collect();
        let turns: Vec<f64> = samples
            .iter()
            .map(|&(a, p)| {
                let t = (p / TAU + if a < 0.0 { 0.5 } else { 0.0 }).rem_euclid(1.0);
                if (t * 1e9).round() >= 1e9 { 0.0 } else { t }
            })
            .collect();
        let (m, p, t) = if flat {
            // Two equal samples at the edges: how Pulseq writes a block pulse.
            (self.shape(&[1.0, 1.0]), 0, self.shape(&[0.0, steps]))
        } else {
            let phase_id = if turns.iter().all(|t| *t == 0.0) { 0 } else { self.shape(&turns) };
            let ratio = step / raster;
            let time = if coarse {
                let at: Vec<f64> = (0..n).map(|k| (k as f64 + 0.5) * ratio).collect();
                self.shape(&at)
            } else {
                0
            };
            (self.shape(&magnitude), phase_id, time)
        };
        let row = format!(
            "{} {m} {p} {t} {} {} 0 0 {} {} {}",
            number(amplitude),
            number(duration / 2.0),
            number(delay),
            number(freq),
            number(phase),
            pulse.use_
        );
        Ok((self.rf.add(&mut self.next_rf, row), end))
    }

    fn imported_pulse(&mut self, at: At, e: &ImportedRf) -> Result<(usize, f64), Problem> {
        let amplitude = self.get(at, "amplitude_hz", &e.amplitude_hz, -1e7, 1e7)?;
        let freq = self.get(at, "freq_hz", &e.freq_hz, -1e7, 1e7)?;
        let phase = self.get(at, "phase_rad", &e.phase_rad, -1e9, 1e9)?;
        let end =
            e.delay_us + self.imported_end(at, e.magnitude, e.time, self.project.raster.rf)?;
        self.note(at, "b1_ut", amplitude / GAMMA_HZ_PER_T * 1e6);
        self.note(at, "duration_us", end - e.delay_us);
        self.note(at, "delay_us", e.delay_us);
        let row = format!(
            "{amplitude} {} {} {} {} {} {} {} {freq} {phase} {}",
            e.magnitude,
            e.phase_shape,
            e.time,
            e.center_us,
            e.delay_us,
            e.freq_ppm,
            e.phase_ppm,
            e.use_
        );
        Ok((self.rf.add(&mut self.next_rf, row), end))
    }

    /// Length in µs of an imported waveform. The reader checks the rest.
    fn imported_end(&self, at: At, wave: usize, time: i64, raster: f64) -> Result<f64, Problem> {
        let find = |id: usize| {
            self.project
                .shapes
                .get(&id)
                .ok_or_else(|| at.problem("shape", format!("waveform {id} does not exist")))
        };
        let n = find(wave)?.samples as f64;
        let steps = match time {
            0 => n,
            -1 => (n + 1.0) / 2.0,
            id => {
                let id = usize::try_from(id)
                    .map_err(|_| at.problem("shape", format!("waveform {id} does not exist")))?;
                let t = unpacked(find(id)?).map_err(|m| at.problem("shape", m))?;
                let last = t.last().copied().unwrap_or(0.0);
                // Midpoints of a coarser raster end half a step later; edges do not.
                match t[..] {
                    [a, b, ..] if (a - (b - a) / 2.0).abs() < 1e-3 * (b - a) => {
                        last + (b - a) / 2.0
                    }
                    _ => last,
                }
            }
        };
        Ok(steps * raster * 1e6)
    }

    fn gradient(&mut self, at: At, g: &Gradient) -> Result<(usize, f64), Problem> {
        let raster = self.project.raster.gradient * 1e6;
        let to_mt = 1e3 / GAMMA_HZ_PER_T;
        match g {
            Gradient::Trapezoid { size, rise, flat, fall, delay, when } => {
                let rise = self.time(at, "rise", rise, raster, 1e7)?;
                let flat = self.time(at, "flat", flat, raster, 1e8)?;
                let fall = self.time(at, "fall", fall, raster, 1e7)?;
                let delay = self.time(at, "delay", delay, raster, 1e8)?;
                let when = self.get(at, "when", when, -1e9, 1e9)?;
                let whole = (rise / 2.0 + flat + fall / 2.0) * 1e-6;
                let per = |area: f64, time: f64, name: &str| {
                    if time > 0.0 {
                        Ok(area / time)
                    } else {
                        Err(at.problem(name, "an area needs a gradient that lasts some time"))
                    }
                };
                let amplitude = match size {
                    Size::Amplitude(e) => self.get(at, "amplitude", e, -1e4, 1e4)? / to_mt,
                    Size::Area(e) => per(self.get(at, "area", e, -1e8, 1e8)?, whole, "area")?,
                    Size::FlatArea(e) => {
                        let area = self.get(at, "flat_area", e, -1e8, 1e8)?;
                        per(area, flat * 1e-6, "flat_area")?
                    }
                };
                if amplitude != 0.0 && (rise <= 0.0 || fall <= 0.0) {
                    return Err(at.problem("rise", "the gradient needs time to ramp up and down"));
                }
                self.note(at, "amplitude", amplitude * to_mt);
                self.note(at, "area", amplitude * whole);
                for (name, v) in
                    [("rise_us", rise), ("flat_us", flat), ("fall_us", fall), ("delay_us", delay)]
                {
                    self.note(at, name, v);
                }
                let end = delay + rise + flat + fall;
                if when == 0.0 || amplitude == 0.0 {
                    return Ok((0, end));
                }
                let [r, f, l, d] = [rise, flat, fall, delay].map(number);
                let row = format!("{} {r} {f} {l} {d}", number(amplitude));
                Ok((self.trap.add(&mut self.next_gradient, row), end))
            }
            Gradient::Formula { amplitude, duration, delay, when } => {
                let ms = self.get(at, "duration", duration, 1e-3, 1e5)?;
                let length = self.time(at, "duration", &(ms * 1e3).into(), raster, 1e8)?;
                let delay = self.time(at, "delay", delay, raster, 1e8)?;
                let when = self.get(at, "when", when, -1e9, 1e9)?;
                let f = amplitude.formula().map_err(|m| at.problem("amplitude", m))?;
                let n = (length / raster).round() as usize;
                if n == 0 {
                    return Err(at.problem("duration", "the gradient is shorter than its raster"));
                }
                self.sampled(at, n)?;
                let value = |f: &Formula, us: f64| {
                    let v = f.eval_at(&self.scope, "t", us * 1e-3);
                    v.map(|v| v / to_mt).map_err(|m| at.problem("amplitude", m))
                };
                let samples = (0..n)
                    .map(|k| value(&f, (k as f64 + 0.5) * raster))
                    .collect::<Result<Vec<_>, _>>()?;
                let (first, last) = (value(&f, 0.0)?, value(&f, length)?);
                let peak = samples.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                self.note(at, "amplitude", peak * to_mt);
                self.note(at, "duration_us", length);
                self.note(at, "delay_us", delay);
                let end = delay + length;
                if when == 0.0 || peak == 0.0 {
                    return Ok((0, end));
                }
                let shape = self.shape(&samples.iter().map(|v| v / peak).collect::<Vec<_>>());
                let row = format!(
                    "{} {} {} {shape} 0 {}",
                    number(peak),
                    number(first),
                    number(last),
                    number(delay)
                );
                Ok((self.free.add(&mut self.next_gradient, row), end))
            }
            Gradient::Imported {
                amplitude_hz_per_m,
                first_hz_per_m,
                last_hz_per_m,
                waveform,
                time,
                delay_us,
            } => {
                let amplitude =
                    self.get(at, "amplitude_hz_per_m", amplitude_hz_per_m, -1e9, 1e9)?;
                let length =
                    self.imported_end(at, *waveform, *time, self.project.raster.gradient)?;
                self.note(at, "amplitude", amplitude * to_mt);
                self.note(at, "duration_us", length);
                let row = format!(
                    "{amplitude} {first_hz_per_m} {last_hz_per_m} {waveform} {time} {delay_us}"
                );
                Ok((self.free.add(&mut self.next_gradient, row), delay_us + length))
            }
        }
    }

    fn readout(&mut self, at: At, a: &Adc) -> Result<(usize, f64), Problem> {
        let samples = self.get(at, "samples", &a.samples, 1.0, 1e6)?;
        if samples.fract() != 0.0 {
            return Err(at.problem("samples", format!("{samples} is no whole number of samples")));
        }
        let dwell = self.time(at, "dwell", &a.dwell, self.project.raster.adc * 1e6, 1e6)?;
        if dwell <= 0.0 {
            return Err(at.problem("dwell", "the dwell time is shorter than the raster"));
        }
        let delay = self.time(at, "delay", &a.delay, self.project.raster.rf * 1e6, 1e8)?;
        // Imported phases keep their value; the angle only wraps where a formula grows.
        let phase = self.get(at, "phase", &a.phase, -1e9, 1e9)?;
        let phase = if a.imported.is_some() { phase } else { phase.rem_euclid(360.0) };
        let freq = self.get(at, "freq", &a.freq, -1e7, 1e7)?;
        let when = self.get(at, "when", &a.when, -1e9, 1e9)?;
        let length = samples * dwell;
        self.note(at, "samples", samples);
        self.note(at, "duration_us", length);
        self.note(at, "delay_us", delay);
        self.note(at, "phase", phase);
        let end = delay + length;
        if when == 0.0 {
            return Ok((0, end));
        }
        let (ppm, phase_ppm, shape) =
            a.imported.map_or((0.0, 0.0, 0), |i| (i.freq_ppm, i.phase_ppm, i.phase_shape));
        let row = format!(
            "{samples} {} {} {ppm} {phase_ppm} {} {} {shape}",
            number(dwell * 1e3),
            number(delay),
            number(freq),
            number(phase.to_radians())
        );
        Ok((self.adc.add(&mut self.next_adc, row), end))
    }

    fn finish(mut self) -> Compiled {
        let p = self.project;
        let mut own: BTreeMap<String, String> = BTreeMap::from([
            ("AdcRasterTime".into(), p.raster.adc.to_string()),
            ("BlockDurationRaster".into(), p.raster.block.to_string()),
            ("GradientRasterTime".into(), p.raster.gradient.to_string()),
            ("RadiofrequencyRasterTime".into(), p.raster.rf.to_string()),
            ("FOV".into(), self.out.fov_mm.map(|v| number(v * 1e-3)).join(" ")),
        ]);
        let [nx, ny] = self.out.matrix.map(|n| n as f64);
        let [fx, fy, fz] = self.out.fov_mm;
        own.insert("VoxelSize".into(), [fx / nx, fy / ny, fz].map(|v| number(v * 1e-3)).join(" "));
        let name = p.name.split_whitespace().collect::<Vec<_>>().join("_");
        if !name.is_empty() {
            own.insert("Name".into(), name);
        }
        for (key, value) in &p.definitions {
            let line = value.split_whitespace().collect::<Vec<_>>().join(" ");
            // The rasters and the duration belong to what was just written. The voxel of an
            // imported file stays as its maker gave it.
            if key == "VoxelSize" || !own.contains_key(key) {
                own.insert(key.split_whitespace().collect(), line);
            }
        }
        own.remove("TotalDuration");

        let mut text =
            String::from("# Pulseq sequence file\n# Written by the vlab sequence editor\n\n");
        text.push_str("[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\n");
        for (key, value) in &own {
            if !key.is_empty() {
                let _ = writeln!(text, "{key} {value}");
            }
        }
        let mut shapes = String::new();
        for (&id, s) in &p.shapes {
            let _ = writeln!(shapes, "shape_id {id}\nnum_samples {}", s.samples);
            for v in &s.data {
                let _ = writeln!(shapes, "{v}");
            }
            shapes.push('\n');
        }
        shapes.push_str(&self.shape_text);
        for (header, body) in [
            ("[BLOCKS]", &self.blocks),
            ("[RF]", &self.rf.rows),
            ("[GRADIENTS]", &self.free.rows),
            ("[TRAP]", &self.trap.rows),
            ("[ADC]", &self.adc.rows),
            ("", &p.extensions),
            ("[SHAPES]", &shapes),
        ] {
            if !body.trim().is_empty() {
                text.push('\n');
                if !header.is_empty() {
                    let _ = writeln!(text, "{header}");
                }
                text.push_str(body.trim_end());
                text.push('\n');
            }
        }
        sign(&mut text);
        self.out.text = text;
        self.out
    }
}

fn rounded(values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| (v * 1e9).round() / 1e9).collect()
}

fn write_shape(out: &mut String, id: usize, values: &[f64]) {
    let _ = writeln!(out, "shape_id {id}\nnum_samples {}", values.len());
    for v in values {
        let _ = writeln!(out, "{v}");
    }
    out.push('\n');
}

/// The samples of a stored shape: run lengths on the derivative unless it is as long as it says.
pub fn unpacked(shape: &super::project::Shape) -> Result<Vec<f64>, String> {
    if shape.data.len() == shape.samples {
        return Ok(shape.data.clone());
    }
    let (mut out, mut sum, mut i) = (Vec::new(), 0.0, 0);
    while i < shape.data.len() {
        let step = shape.data[i];
        let mut repeat = 1.0;
        i += 1;
        if i + 1 < shape.data.len() && shape.data[i] == step {
            repeat = 2.0 + shape.data[i + 1];
            i += 2;
        }
        if !(repeat >= 1.0 && out.len() as f64 + repeat <= shape.samples as f64) {
            return Err("a compressed waveform is longer than it says".into());
        }
        for _ in 0..repeat as usize {
            sum += step;
            out.push(sum);
        }
    }
    if out.len() == shape.samples { Ok(out) } else { Err("a waveform is incomplete".into()) }
}

fn sign(text: &mut String) {
    use md5::{Digest, Md5};
    let hash: String = Md5::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let _ = write!(text, "\n[SIGNATURE]\nType md5\nHash {hash}\n");
}
