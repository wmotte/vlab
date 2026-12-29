//! Phase of a moving point: the integral of `G(t) . r(t)` and of B0 along its own path.
//!
//! The product of k at the sample and the position at the sample is that integral only for a point
//! that stands still.

use rayon::prelude::*;
use std::ops::Range;
use vlab_hardware::{
    concomitant::{Concomitant, MaxwellMoments},
    motion::{MotionModel, PhaseQuery, PhaseScratch},
    nonlinear::NonlinearFields,
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::{Block, Sequence};

/// Phases of all points in one batch.
const MAX_PHASES: usize = 1 << 22;
/// Points times segments: about ten minutes on one thread.
const MAX_STEPS: usize = 1 << 31;
/// Longest step in which the B0 of the place halfway stands for the whole step.
const B0_STEP_S: f64 = 1e-3;

/// Part of a block between two samples.
#[derive(Clone, Copy)]
pub(super) struct Segment {
    pub block: usize,
    /// Start of the block, from time zero of the shot.
    pub t_block: f64,
    pub from: f64,
    pub to: f64,
    pub maxwell: MaxwellMoments,
}

/// The gradients between time zero of every shot and its last sample.
#[derive(Clone)]
pub struct Path {
    seq: Sequence,
    segments: Vec<Segment>,
    /// For every sample the number of segments that lie before it.
    ends: Vec<usize>,
}

/// What a point feels besides the gradients.
#[derive(Clone, Copy)]
pub struct Fields<'a> {
    pub nonlinear: Option<&'a NonlinearFields>,
    pub concomitant: Option<Concomitant>,
    /// Time zero of the shot on the clock of the dynamic B0 waveforms.
    pub origin_s: f64,
}

pub(super) fn since(next: MaxwellMoments, before: MaxwellMoments) -> MaxwellMoments {
    MaxwellMoments {
        xx: next.xx - before.xx,
        yy: next.yy - before.yy,
        zz: next.zz - before.zz,
        xy: next.xy - before.xy,
        xz: next.xz - before.xz,
        yz: next.yz - before.yz,
    }
}

impl Path {
    pub(super) fn new(seq: &Sequence) -> Self {
        Self { seq: seq.clone(), segments: Vec::new(), ends: Vec::new() }
    }

    pub(super) fn push(&mut self, segment: Segment) {
        self.segments.push(segment);
    }

    pub(super) fn sample(&mut self) {
        self.ends.push(self.segments.len());
    }

    /// Scale all stored Maxwell moments by `factor` (used to restore `gamma_X * B_c(G_phys)`
    /// after `use_sequence` integrated gradients already scaled by `gamma_ratio`).
    pub(super) fn scale_maxwell(&mut self, factor: f64) {
        for s in &mut self.segments {
            s.maxwell.xx *= factor;
            s.maxwell.yy *= factor;
            s.maxwell.zz *= factor;
            s.maxwell.xy *= factor;
            s.maxwell.xz *= factor;
            s.maxwell.yz *= factor;
        }
    }

    /// Straight lines in k from sample to sample. `shots` holds the first sample of every shot and
    /// the number of samples. How k came to a first sample outside the centre is not known, so
    /// that is refused.
    pub fn through(k: &[Vec3], times: &[f64], shots: &[usize]) -> Result<Self, Error> {
        let mut path = Self {
            seq: Sequence { version: (1, 5, 0), ..Sequence::default() },
            segments: Vec::with_capacity(k.len()),
            ends: Vec::with_capacity(k.len()),
        };
        for shot in shots.windows(2) {
            let rows = shot[0]..shot[1];
            if rows.is_empty() {
                continue;
            }
            if k[rows.start] != [0.0; 3] {
                return Err(Kind::Usage.error(
                    "a moving point needs the whole path through k-space: start with a sample at k = 0 or use a Pulseq sequence",
                ));
            }
            let block = path.seq.blocks.len();
            let mut waves: [Vec<(f64, f64)>; 3] = Default::default();
            let mut at = 0.0;
            for j in rows.clone() {
                let dt = times[j] - at;
                let step = if j == rows.start {
                    [0.0; 3]
                } else {
                    [0, 1, 2].map(|a| k[j][a] - k[j - 1][a])
                };
                let g = step.map(|v| if v == 0.0 { 0.0 } else { v / (GAMMA_HZ_PER_T * dt) });
                if !dt.is_finite() || dt < 0.0 || !g.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error(
                        "a moving point needs samples in order of time, and time between two places in k-space",
                    ));
                }
                if dt > 0.0 {
                    for (wave, v) in waves.iter_mut().zip(g) {
                        wave.extend([(at, v), (times[j], v)]);
                    }
                    let maxwell = MaxwellMoments::default();
                    path.push(Segment { block, t_block: 0.0, from: at, to: times[j], maxwell });
                    at = times[j];
                }
                path.sample();
            }
            let first = path.seq.gradients.len();
            path.seq.gradients.extend(waves);
            path.seq.blocks.push(Block {
                duration: at,
                rf: None,
                gradients: [0, 1, 2].map(|a| Some(first + a)),
                adc: None,
            });
        }
        Ok(path)
    }

    fn segments_of(&self, rows: &Range<usize>) -> Range<usize> {
        if rows.is_empty() {
            return 0..0;
        }
        let first = if rows.start == 0 { 0 } else { self.ends[rows.start - 1] };
        first..self.ends[rows.end - 1]
    }

    /// Adds the cycles since time zero at every sample of one shot to `out`. Only the first path
    /// of a point brings B0 along.
    fn add_cycles(
        &self,
        mover: (&MotionModel, Vec3),
        fields: &Fields<'_>,
        rows: &Range<usize>,
        out: &mut [f64],
        b0: bool,
        scratch: &mut PhaseScratch,
    ) {
        let (motion, x0) = mover;
        let mut next = self.segments_of(rows).start;
        let mut sum = 0.0;
        for (j, out) in rows.clone().zip(out) {
            for s in &self.segments[next..self.ends[j]] {
                let query = PhaseQuery {
                    seq: &self.seq,
                    block: &self.seq.blocks[s.block],
                    t_block: s.t_block,
                    interval: (s.from, s.to),
                    x0,
                    nonlinear: fields.nonlinear,
                };
                sum += motion.gradient_phase_cycles_with_scratch(&query, scratch);
                if !b0 {
                    continue;
                }
                let (a, b) = (s.t_block + s.from, s.t_block + s.to);
                if let Some(field) = fields.nonlinear {
                    let steps = ((b - a) / B0_STEP_S).ceil().clamp(1.0, 4096.0);
                    let dt = (b - a) / steps;
                    for i in 0..steps as usize {
                        let t = a + i as f64 * dt;
                        let place = motion.position(x0, t + 0.5 * dt);
                        let clock = fields.origin_s + t;
                        sum += field.b0_integral_cycles(place, clock, clock + dt);
                    }
                }
                if let Some(c) = fields.concomitant {
                    sum += c.phase_cycles(&s.maxwell, motion.position(x0, 0.5 * (a + b)));
                }
            }
            next = self.ends[j];
            *out += sum;
        }
    }
}

/// Cycles since time zero of every moving point at the `samples` samples of one shot, along the sum
/// of `paths`, each with the place of the shot in it. `use_phases` gets the points in order, in
/// batches, with the phases of a point after each other.
pub fn each_batch<'a>(
    points: usize,
    samples: usize,
    paths: &[(&Path, Range<usize>)],
    fields: &Fields<'_>,
    point: impl Fn(usize) -> (&'a MotionModel, Vec3) + Sync,
    mut use_phases: impl FnMut(Range<usize>, &[f64]),
) -> Result<(), Error> {
    if samples == 0 || points == 0 {
        return Ok(());
    }
    let steps: usize = paths.iter().map(|(p, rows)| p.segments_of(rows).len()).sum();
    if points.saturating_mul(steps) > MAX_STEPS {
        return Err(Kind::Refused.error("too many moving points and samples"));
    }
    let batch = (MAX_PHASES / samples).max(8).min(points);
    let mut phases = vec![0.0; batch * samples];
    for first in (0..points).step_by(batch) {
        let some = first..(first + batch).min(points);
        let phases = &mut phases[..some.len() * samples];
        phases.fill(0.0);
        phases.par_chunks_exact_mut(samples).enumerate().for_each_init(
            PhaseScratch::default,
            |scratch, (i, out)| {
                let mover = point(first + i);
                for (n, (path, rows)) in paths.iter().enumerate() {
                    path.add_cycles(mover, fields, rows, out, n == 0, scratch);
                }
            },
        );
        use_phases(some, phases);
    }
    Ok(())
}
