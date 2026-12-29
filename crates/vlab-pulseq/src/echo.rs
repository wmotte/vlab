//! Which echoes a sequence makes, whatever its pulses are called.
//!
//! Every pulse splits the magnetisation into parts that each have their own place in k-space:
//! transverse parts, which gradients move, and stored parts, which wait along the main field
//! until a later pulse brings them back. This is the extended phase graph, with a place in three
//! directions in place of a whole number. It only says where echoes are and which is strongest.
//! The signal itself comes from the spins in `signal`.

use crate::{
    GAMMA_HZ_PER_T,
    bloch::{self, Vec3},
    seq::{Adc, Block, RfEvent, Sequence, Waveform},
};

/// Integral of a piecewise linear gradient from `a` to `b`, in cycles per metre.
pub fn moment(w: &Waveform, a: f64, b: f64) -> f64 {
    let mut sum = 0.0;
    // Straight pieces that end before `a` add nothing.
    let first = w.partition_point(|p| p.0 < a).saturating_sub(1);
    for p in w[first..].windows(2).take_while(|p| p[0].0 < b) {
        let ((t0, g0), (t1, g1)) = (p[0], p[1]);
        let (from, to) = (a.max(t0), b.min(t1));
        if to > from {
            let at = |t: f64| g0 + (g1 - g0) * (t - t0) / (t1 - t0);
            sum += (at(from) + at(to)) / 2.0 * (to - from);
        }
    }
    sum * GAMMA_HZ_PER_T
}

/// Transverse magnetisation since the last excitation: its place in k-space and its age.
#[derive(Clone, Copy, Default)]
pub struct Coherence {
    pub k: Vec3,
    /// First moment about the start of the cycle, kept only by `Program`; see `Readout`.
    pub q: Vec3,
    pub dephasing: f64,
    pub age: f64,
}

impl Coherence {
    pub fn advance(&mut self, t: f64, moment: Vec3) {
        for (k, m) in self.k.iter_mut().zip(moment) {
            *k += m;
        }
        self.dephasing += t;
        self.age += t;
    }

    /// What a refocusing pulse makes of it.
    pub fn mirror(&self) -> Self {
        Coherence {
            k: self.k.map(|k| -k),
            q: self.q.map(|q| -q),
            dephasing: -self.dephasing,
            age: self.age,
        }
    }
}
use std::collections::BTreeMap;

/// Relaxation times in seconds, about those of cortex at 7T. They only rank the echoes.
const T1: f64 = 2.0;
const T2: f64 = 0.05;
/// Parts below this fraction of the equilibrium magnetisation are dropped.
const SMALLEST: f64 = 1e-4;
/// At most this many parts are followed; the strongest stay.
const MOST: usize = 4000;

/// An image of this voxel size holds half a cycle per voxel to either side; the margin is for
/// rounding in the file.
const EDGE: f64 = 0.5 + 1e-3;

pub fn in_image(k: &Vec3, voxel: &Vec3) -> bool {
    k.iter().zip(voxel).all(|(k, size)| (k * size).abs() <= EDGE)
}

/// Moment of the three gradients of a block from `a` to `b`, in cycles per metre.
pub fn moments(seq: &Sequence, block: &Block, a: f64, b: f64) -> Vec3 {
    block.gradients.map(|g| g.map_or(0.0, |g| moment(&seq.gradients[g], a, b)))
}

/// Time in the block of every sample, and the gradient moment since `from`.
pub fn samples(seq: &Sequence, block: &Block, adc: &Adc, from: f64) -> Vec<(f64, Vec3)> {
    let (mut t, mut sum) = (from, [0.0; 3]);
    (0..adc.samples)
        .map(|j| {
            let next = adc.delay + (j as f64 + 0.5) * adc.dwell;
            for (s, m) in sum.iter_mut().zip(moments(seq, block, t, next)) {
                *s += m;
            }
            t = next;
            (t, sum)
        })
        .collect()
}

/// The sample closest to the centre of k-space, for magnetisation that is `at` at time `from`.
/// Without a gradient all samples are equally close; then the least dephased one counts.
pub fn nearest(at: &Coherence, from: f64, samples: &[(f64, Vec3)]) -> (f64, Coherence) {
    let mut best = (f64::INFINITY, from, *at);
    for (t, moment) in samples {
        let mut c = *at;
        c.advance(t - from, *moment);
        let distance = c.k.iter().map(|k| k * k).sum::<f64>();
        let closer = distance < best.0 * (1.0 - 1e-9);
        let equal = distance <= best.0 * (1.0 + 1e-9);
        if closer || equal && c.dephasing.abs() < best.2.dephasing.abs() {
            best = (distance, *t, c);
        }
    }
    (best.1, best.2)
}

type Complex = (f64, f64);

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn conj(a: Complex) -> Complex {
    (a.0, -a.1)
}

#[derive(Clone, Copy)]
struct Part {
    size: Complex,
    at: Coherence,
}

/// What a pulse does with transverse (`f`) and stored (`z`) parts.
struct Split {
    f_to_f: Complex,
    f_to_mirror: Complex,
    f_to_z: Complex,
    z_to_f: Complex,
    z_to_z: f64,
}

impl Split {
    fn new(event: &RfEvent, (scale, offset): (f64, f64)) -> Self {
        let rf = &event.rf;
        let mut basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // The graph already advances coherence time up to and from the
        // centre. Strip those free phases from the finite pulse operator.
        let undo = |basis: &mut [Vec3; 3], dt| {
            if offset != 0.0 {
                for v in basis {
                    *v = bloch::rotate(*v, (0.0, 0.0), offset, dt);
                }
            }
        };
        let carrier = if event.is_carrier_block() { event.freq } else { 0.0 };
        undo(&mut basis, event.center_time());
        for &(x, y) in &rf.b1 {
            let r = bloch::rotation((scale * x, scale * y), -offset + carrier, rf.dt);
            for v in &mut basis {
                let m = *v;
                *v = r.map(|row| row[0] * m[0] + row[1] * m[1] + row[2] * m[2]);
            }
        }
        if carrier != 0.0 {
            let (s, c) = (2.0 * std::f64::consts::PI * carrier * rf.duration()).sin_cos();
            for v in &mut basis {
                let (x, y) = (v[0], v[1]);
                v[0] = x * c - y * s;
                v[1] = x * s + y * c;
            }
        }
        undo(&mut basis, rf.duration() - event.center_time());
        let [x, y, z] = basis;
        Split {
            f_to_f: ((x[0] + y[1]) / 2.0, (x[1] - y[0]) / 2.0),
            f_to_mirror: ((x[0] - y[1]) / 2.0, (x[1] + y[0]) / 2.0),
            f_to_z: (x[2] / 2.0, -y[2] / 2.0),
            z_to_f: (z[0], z[1]),
            z_to_z: z[2],
        }
    }
}

/// Parts at the same place with the same dephasing add up.
#[derive(Default)]
struct Sum(BTreeMap<[i64; 4], Part>);

impl Sum {
    fn add(&mut self, size: Complex, at: Coherence, voxel: &Vec3) {
        let place = |i: usize| (at.k[i] * voxel[i] * 1e4).round() as i64;
        let key = [place(0), place(1), place(2), (at.dephasing * 1e6).round() as i64];
        let part = self.0.entry(key).or_insert(Part { size: (0.0, 0.0), at });
        if size.0.hypot(size.1) > part.size.0.hypot(part.size.1) {
            part.at = at;
        }
        part.size = (part.size.0 + size.0, part.size.1 + size.1);
    }

    fn strongest(self) -> Vec<Part> {
        let size = |p: &Part| p.size.0.hypot(p.size.1);
        let mut parts: Vec<Part> = self.0.into_values().filter(|p| size(p) > SMALLEST).collect();
        if parts.len() > MOST {
            parts.sort_by(|a, b| size(b).total_cmp(&size(a)));
            parts.truncate(MOST);
        }
        parts
    }
}

struct Graph {
    transverse: Vec<Part>,
    stored: Vec<Part>,
    voxel: Vec3,
}

impl Graph {
    fn free(&mut self, t: f64, moment: Vec3) {
        let (e1, e2) = ((-t / T1).exp(), (-t / T2).exp());
        for p in &mut self.transverse {
            p.at.advance(t, moment);
            p.size = (p.size.0 * e2, p.size.1 * e2);
        }
        for p in &mut self.stored {
            p.size = (p.size.0 * e1, p.size.1 * e1);
        }
        self.stored.push(Part { size: (1.0 - e1, 0.0), at: Coherence::default() });
    }

    fn pulse(&mut self, s: &Split) {
        let (mut f, mut z) = (Sum::default(), Sum::default());
        for p in &self.transverse {
            let stored = mul(s.f_to_z, p.size);
            f.add(mul(s.f_to_f, p.size), p.at, &self.voxel);
            f.add(mul(s.f_to_mirror, conj(p.size)), p.at.mirror(), &self.voxel);
            z.add(stored, p.at, &self.voxel);
            z.add(conj(stored), p.at.mirror(), &self.voxel);
        }
        for p in &self.stored {
            f.add(mul(s.z_to_f, p.size), p.at, &self.voxel);
            z.add((p.size.0 * s.z_to_z, p.size.1 * s.z_to_z), p.at, &self.voxel);
        }
        (self.transverse, self.stored) = (f.strongest(), z.strongest());
    }

    /// Every part that is inside the image at its nearest sample, with its size.
    fn echoes(&self, from: f64, samples: &[(f64, Vec3)]) -> Vec<Echo> {
        self.transverse
            .iter()
            .map(|p| {
                let (time, at) = nearest(&p.at, from, samples);
                Echo { time, at, size: p.size.0.hypot(p.size.1), start: p.at.k }
            })
            .filter(|e| in_image(&e.at.k, &self.voxel))
            .collect()
    }
}

/// An echo in a readout: the time in the block, its state then, and its size in the graph, which
/// only ranks it.
#[derive(Clone, Copy)]
pub struct Echo {
    pub time: f64,
    pub at: Coherence,
    pub size: f64,
    /// Place in k-space at the start of the readout. Parts that share it follow the same path.
    start: Vec3,
}

/// For every block with a readout: the strongest echo inside the image, as the time in the block
/// and the state of that echo.
pub fn strongest(seq: &Sequence, voxel: &Vec3) -> Vec<Option<(f64, Coherence)>> {
    let strongest = |e: &Vec<Echo>| e.iter().copied().max_by(|a, b| a.size.total_cmp(&b.size));
    every(seq, voxel, (1.0, 0.0)).iter().map(|e| strongest(e).map(|e| (e.time, e.at))).collect()
}

/// Parts this much weaker than the strongest echo of their readout are left out of `all`.
const WEAKER: f64 = 0.01;
/// Maximum number of selected trajectory/sample pairs per readout.
const ECHOES: usize = 32;

/// One shared readout list for the field table. A pathway need only be
/// appreciable in one field. In particular a nominal 180-degree pulse can
/// itself excite water at reduced B1. Retain the nominal paths as well.
pub fn all(seq: &Sequence, voxel: &Vec3, fields: &[(f64, f64)]) -> Result<Vec<Vec<Echo>>, String> {
    let key = |e: &Echo| [0, 1, 2].map(|i| (e.start[i] * voxel[i] * 1e4).round() as i64);
    let mut paths = vec![BTreeMap::new(); seq.blocks.len()];
    let nominal = (1.0, 0.0);
    for field in std::iter::once(nominal).chain(fields.iter().copied().filter(|&f| f != nominal)) {
        for (one, found) in paths.iter_mut().zip(every(seq, voxel, field)) {
            // Choose one sample per trajectory *within* a field. In a flat
            // readout different fields can favour different ADC samples on
            // the same trajectory. Adding a field must preserve both times.
            let mut selected = BTreeMap::new();
            let most = found.iter().map(|e| e.size).fold(0.0, f64::max);
            for e in found.into_iter().filter(|e| e.size >= WEAKER * most) {
                let kept = selected.entry(key(&e)).or_insert(e);
                if e.size > kept.size {
                    *kept = e;
                }
            }
            for (trajectory, e) in selected {
                let kept = one.entry((trajectory, e.time.to_bits())).or_insert(e);
                if e.size > kept.size {
                    *kept = e;
                }
                if one.len() > ECHOES {
                    return Err(format!(
                        "more than {ECHOES} echo paths in a readout across the field grid"
                    ));
                }
            }
        }
    }
    Ok(paths
        .into_iter()
        .map(|one| {
            let mut echoes: Vec<_> = one.into_values().collect();
            echoes.sort_by(|a, b| b.size.total_cmp(&a.size));
            echoes.sort_by(|a, b| a.time.total_cmp(&b.time));
            echoes
        })
        .collect())
}

/// For every block: every part inside the image at its readout. The file is played twice, because
/// an echo may stem from a pulse in the previous repetition.
fn every(seq: &Sequence, voxel: &Vec3, field: (f64, f64)) -> Vec<Vec<Echo>> {
    let splits: Vec<Split> = seq.rf.iter().map(|e| Split::new(e, field)).collect();
    let rest = Part { size: (1.0, 0.0), at: Coherence::default() };
    let mut graph = Graph { transverse: vec![], stored: vec![rest], voxel: *voxel };
    let mut echoes = Vec::new();
    for _ in 0..2 {
        echoes.clear();
        for block in &seq.blocks {
            let (mut now, mut echo) = (0.0, Vec::new());
            let adc = block.adc.map(|i| &seq.adc[i]);
            let pulse = block.rf.map(|i| (i, seq.rf[i].delay + seq.rf[i].center_time()));
            if let Some(adc) = adc.filter(|a| pulse.is_none_or(|(_, t)| a.delay < t)) {
                echo = graph.echoes(0.0, &samples(seq, block, adc, 0.0));
            }
            if let Some((i, center)) = pulse {
                graph.free(center, moments(seq, block, 0.0, center));
                graph.pulse(&splits[i]);
                now = center;
                if let Some(adc) = adc.filter(|a| a.delay >= center) {
                    echo = graph.echoes(center, &samples(seq, block, adc, center));
                }
            }
            graph.free(block.duration - now, moments(seq, block, now, block.duration));
            echoes.push(echo);
        }
    }
    echoes
}
