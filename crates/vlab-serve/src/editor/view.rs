//! What the diagram draws. Each waveform goes to the browser once and each block only refers to
//! it, so that every zoom level shows the exact corners of the file.

use serde::Serialize;
use vlab_core::seq::{Block, RfUse, Sequence, Waveform};

const MAX_WAVE_POINTS: usize = 2_000;
const MAX_READ_POINTS: usize = 60_000;
/// Blocks of which the whole path through k-space is drawn, readout or not.
const MAX_PATH_BLOCKS: usize = 1_500;
const PATH_STEPS: usize = 12;
/// Without a stated use, a stronger pulse refocuses.
const REFOCUS_FROM_DEG: f64 = 120.0;

#[derive(Debug, Default, Serialize)]
pub struct View {
    pub duration_ms: f64,
    /// Start and length of each block in ms.
    pub start: Vec<f64>,
    pub length: Vec<f64>,
    /// Index of the event in the lists below, or -1.
    pub rf: Vec<i32>,
    pub gx: Vec<i32>,
    pub gy: Vec<i32>,
    pub gz: Vec<i32>,
    pub adc: Vec<i32>,
    /// Times in ms from the start of the block, µT and degrees.
    pub pulses: Vec<Pulse>,
    /// Corners in ms and mT/m.
    pub gradients: Vec<Curve>,
    /// Start and length in ms.
    pub readouts: Vec<[f64; 2]>,
    pub kspace: KSpace,
    pub timing: Timing,
}

#[derive(Debug, Serialize)]
pub struct Pulse {
    pub t: Vec<f64>,
    pub b1: Vec<f64>,
    pub phase: Vec<f64>,
    pub center: f64,
}

#[derive(Debug, Serialize)]
pub struct Curve {
    pub t: Vec<f64>,
    pub g: Vec<f64>,
}

/// Positions in cycles per metre, counted from the last excitation.
#[derive(Debug, Default, Serialize)]
pub struct KSpace {
    pub k: [Vec<f64>; 3],
    /// Block of each sample.
    pub block: Vec<u32>,
    /// Only every so many samples are listed.
    pub stride: usize,
    pub path: Vec<Vec<[f64; 3]>>,
}

#[derive(Debug, Default, Serialize)]
pub struct Timing {
    /// Excitation to the readout sample nearest the centre of k-space.
    pub te_ms: Option<f64>,
    /// Between successive excitations: the shortest and longest.
    pub tr_ms: Option<[f64; 2]>,
    /// Inversion to the next excitation.
    pub ti_ms: Option<f64>,
    pub excitations: usize,
    pub readouts: usize,
    pub samples: usize,
}

/// Integral of a piecewise linear waveform from its start, at any time.
struct Area<'a> {
    wave: &'a Waveform,
    sum: Vec<f64>,
}

impl<'a> Area<'a> {
    fn new(wave: &'a Waveform) -> Self {
        let mut sum = vec![0.0; wave.len()];
        for i in 1..wave.len() {
            let ((a, ga), (b, gb)) = (wave[i - 1], wave[i]);
            sum[i] = sum[i - 1] + 0.5 * (ga + gb) * (b - a);
        }
        Self { wave, sum }
    }

    fn until(&self, t: f64) -> f64 {
        let i = self.wave.partition_point(|p| p.0 <= t);
        if i == 0 {
            return 0.0;
        }
        if i == self.wave.len() {
            return self.sum[i - 1];
        }
        let ((a, ga), (b, gb)) = (self.wave[i - 1], self.wave[i]);
        let g = ga + (gb - ga) * (t - a) / (b - a);
        self.sum[i - 1] + 0.5 * (ga + g) * (t - a)
    }
}

/// Where the spins are in k-space, and for how long they have dephased in a field offset.
#[derive(Clone, Copy, Default)]
struct Position {
    k: [f64; 3],
    offset: f64,
}

fn role(seq: &Sequence, rf: usize) -> RfUse {
    let e = &seq.rf[rf];
    if e.use_ != RfUse::Undefined {
        return e.use_;
    }
    let (x, y) = e.rf.b1.iter().fold((0.0, 0.0), |(x, y), b| (x + b.0, y + b.1));
    let flip = f64::hypot(x, y) * e.rf.dt * seq.nucleus.gamma_hz_per_t().unwrap_or(0.0) * 360.0;
    if flip < REFOCUS_FROM_DEG { RfUse::Excitation } else { RfUse::Refocusing }
}

fn stride(n: usize, limit: usize) -> usize {
    n.div_ceil(limit).max(1)
}

fn indices(seq: &Sequence, f: impl Fn(&Block) -> Option<usize>) -> Vec<i32> {
    seq.blocks.iter().map(|b| f(b).map_or(-1, |i| i as i32)).collect()
}

pub fn view(seq: &Sequence) -> View {
    let mut out = View {
        length: seq.blocks.iter().map(|b| b.duration * 1e3).collect(),
        rf: indices(seq, |b| b.rf),
        gx: indices(seq, |b| b.gradients[0]),
        gy: indices(seq, |b| b.gradients[1]),
        gz: indices(seq, |b| b.gradients[2]),
        adc: indices(seq, |b| b.adc),
        readouts: seq
            .adc
            .iter()
            .map(|a| [a.delay * 1e3, a.samples as f64 * a.dwell * 1e3])
            .collect(),
        ..View::default()
    };
    out.pulses = seq
        .rf
        .iter()
        .map(|e| {
            let step = stride(e.rf.b1.len(), MAX_WAVE_POINTS);
            let picked = e.rf.b1.iter().enumerate().step_by(step);
            let (mut t, mut b1, mut phase) = (Vec::new(), Vec::new(), Vec::new());
            for (i, &(x, y)) in picked {
                t.push((e.delay + i as f64 * e.rf.dt) * 1e3);
                b1.push(x.hypot(y) * 1e6);
                phase.push(y.atan2(x).to_degrees());
            }
            t.push((e.delay + e.rf.duration()) * 1e3);
            Pulse { t, b1, phase, center: (e.delay + e.center_time()) * 1e3 }
        })
        .collect();
    out.gradients = seq
        .gradients
        .iter()
        .map(|w| {
            let step = stride(w.len(), MAX_WAVE_POINTS);
            let picked = || {
                let last = (w.len() - 1) % step != 0;
                w.iter().step_by(step).chain(last.then(|| &w[w.len() - 1]))
            };
            Curve {
                t: picked().map(|p| p.0 * 1e3).collect(),
                g: picked().map(|p| p.1 * 1e3).collect(),
            }
        })
        .collect();
    trajectory(seq, &mut out);
    out
}

fn trajectory(seq: &Sequence, out: &mut View) {
    let gamma = seq.nucleus.gamma_hz_per_t().unwrap_or(vlab_core::GAMMA_HZ_PER_T);
    let areas: Vec<Area> = seq.gradients.iter().map(Area::new).collect();
    let samples: usize = seq.blocks.iter().filter_map(|b| b.adc).map(|a| seq.adc[a].samples).sum();
    let every = stride(samples, MAX_READ_POINTS);
    out.kspace.stride = every;
    out.timing.samples = samples;

    let mut now = Position::default();
    let mut line: Vec<[f64; 3]> = Vec::new();
    let (mut start, mut seen) = (0.0, 0usize);
    let (mut excited, mut inverted): (Option<f64>, Option<f64>) = (None, None);
    let mut best = (f64::INFINITY, f64::INFINITY);
    for (nr, block) in seq.blocks.iter().enumerate() {
        out.start.push(start * 1e3);
        let at = |from: &Position, a: f64, b: f64| Position {
            k: std::array::from_fn(|i| {
                from.k[i]
                    + block.gradients[i]
                        .map_or(0.0, |g| gamma * (areas[g].until(b) - areas[g].until(a)))
            }),
            offset: from.offset + b - a,
        };
        let mut from = 0.0;
        let drawn = nr < MAX_PATH_BLOCKS;
        if let Some(rf) = block.rf {
            let e = &seq.rf[rf];
            let center = e.delay + e.center_time();
            match role(seq, rf) {
                RfUse::Excitation => {
                    if let Some(last) = excited {
                        let tr = (start + center - last) * 1e3;
                        let [lo, hi] = out.timing.tr_ms.unwrap_or([tr; 2]);
                        out.timing.tr_ms = Some([lo.min(tr), hi.max(tr)]);
                    }
                    if let Some(t) = inverted.take() {
                        out.timing.ti_ms.get_or_insert((start + center - t) * 1e3);
                    }
                    excited = Some(start + center);
                    out.timing.excitations += 1;
                    now = Position::default();
                    from = center;
                }
                RfUse::Refocusing => {
                    now = at(&now, 0.0, center);
                    if drawn {
                        line.push(now.k);
                    }
                    now = Position { k: now.k.map(|k| -k), offset: -now.offset };
                    from = center;
                }
                RfUse::Inversion => inverted = Some(start + center),
                _ => {}
            }
            // The path jumps at these pulses, so a new line starts.
            if from > 0.0 && !line.is_empty() {
                out.kspace.path.push(std::mem::take(&mut line));
            }
        }
        if let Some(adc) = block.adc {
            let a = &seq.adc[adc];
            out.timing.readouts += 1;
            for j in 0..a.samples {
                let t = a.delay + (j as f64 + 0.5) * a.dwell;
                let p = at(&now, from, t);
                if seen % every == 0 {
                    for (list, k) in out.kspace.k.iter_mut().zip(p.k) {
                        list.push(k);
                    }
                    out.kspace.block.push(nr as u32);
                }
                seen += 1;
                if let Some(t0) = excited {
                    let distance = p.k.iter().map(|k| k * k).sum::<f64>().sqrt();
                    let nearer = distance < best.0 - 1e-6;
                    if nearer || (distance < best.0 + 1e-6 && p.offset.abs() < best.1 - 1e-9) {
                        best = (distance, p.offset.abs());
                        out.timing.te_ms = Some((start + t - t0) * 1e3);
                    }
                }
            }
        }
        if drawn && excited.is_some() {
            let moves = block.gradients.iter().any(Option::is_some);
            let steps = if moves { PATH_STEPS } else { 1 };
            for s in usize::from(!line.is_empty())..=steps {
                let t = from + (block.duration - from) * s as f64 / steps as f64;
                line.push(at(&now, from, t).k);
            }
        }
        now = at(&now, from, block.duration);
        start += block.duration;
    }
    if line.len() > 1 {
        out.kspace.path.push(line);
    }
    out.duration_ms = start * 1e3;
}
