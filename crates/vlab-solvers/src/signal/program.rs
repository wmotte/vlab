//! Pulseq sequence compilation into an executable `Program` of free steps, canonicalised RF
//! pulses, and demodulated readouts.

use rayon::prelude::*;
use std::f64::consts::TAU;
use std::{collections::HashMap, f64::consts::PI, sync::Mutex};
use vlab_hardware::girf::b0_integral_cycles;
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::pulse::Rf;
use vlab_pulseq::echo;
use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse, Sequence, Waveform, given::Object};

use super::{Lattice, Quadrature};

/// Where and when one readout is taken.
#[derive(Clone, Debug)]
pub struct Readout {
    /// Seconds from the start of the cycle.
    pub time: f64,
    /// Seconds since the excitation; a refocusing pulse turns its sign around. Zero at a spin echo.
    pub dephasing_time: f64,
    /// Seconds in the transverse plane since the excitation.
    pub echo_time: f64,
    /// False if the purposes of the pulses did not predict this echo.
    pub expected: bool,
    /// Point in k-space, in cycles per metre.
    pub k: Vec3,
    /// Step in k-space between two samples of this readout, per axis, in cycles per metre.
    step: Vec3,
    /// First moment of the gradients along the followed echo, about the time of this readout, in
    /// cycles s/m: a spin moving at v gains a phase of 2 pi times its dot product with v, with the
    /// sign of an offset above the centre frequency. `None` if the echo was not the expected one.
    pub first_moment: Option<Vec3>,
    /// Phase that the receiver takes off, in rad.
    pub(super) phase: f64,
    /// Which readout event of the file, counted from 0.
    pub adc: usize,
    /// The echo that the file asks for, or else the strongest; the others come only from
    /// `Program::with_all_echoes`.
    pub primary: bool,
}

impl Readout {
    pub fn receiver_phase(&self) -> f64 {
        self.phase
    }
}

pub(super) enum Op {
    /// Free precession during `t`, with the gradient moment in cycles per metre and its first
    /// moment about the start, in cycles s/m, which only moving spins feel.
    Free {
        t: f64,
        moment: Vec3,
        first: Vec3,
        /// `second_moment` over the interval, which only diffusing spins feel.
        second: Vec3,
        /// Integral of time-varying zeroth-order B0 offsets (Hz) over the interval, in cycles
        /// (Pulseq +B0 sign: positive turns the spin faster).
        b0_phase: f64,
    },
    Pulse {
        index: usize,
        sin: f64,
        cos: f64,
        rotated: bool,
    },
    Read,
}

/// A canonical (phase-0) pulse together with the gradient under it, in Hz per metre per sample.
pub(super) struct Pulse {
    pub(super) rf: usize,
    pub(super) delay: f64,
    gradients: [Option<usize>; 3],
    pub(super) offset: Option<Vec<Vec3>>,
    /// Optional uniform time-varying B0 offset per sample (Hz, Pulseq +B0 sign), from
    /// B0 eddy currents or concomitant fields.
    pub(super) b0_eddy: Option<Vec<f64>>,
    /// Non-zero carrier frequency (Hz) when `rf` is stored in the carrier's rotating frame
    /// (constant-envelope off-resonance block pulse). Zero for file-frame pulses.
    pub(super) carrier: f64,
    /// If `offset` is non-zero along one axis only, that axis index (0, 1 or 2).
    pub(super) single_axis: Option<usize>,
    /// Reused maps are evaluated afresh at each moving selective pulse.
    pub(super) visits: usize,
}

/// Longest sample of a pulse under a gradient that changes, in seconds.
const FINE: f64 = 10e-6;
/// Most samples that a pulse may be divided into for that.
const MAX_SAMPLES: f64 = 1e7;

/// Part of the excited magnetisation that may lie outside the region with spins.
const OUTSIDE: f64 = 0.05;
/// Whole-number region spans tried automatically along a selective axis when `VoxelSpan` is omitted.
const AUTO_SPANS: &[f64] = &[2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0];

/// A sequence translated into steps that are the same for every spin and tissue.
pub struct Program {
    pub(super) ops: Vec<Op>,
    pub(super) pulses: Vec<Pulse>,
    pub(super) rf: Vec<Rf>,
    /// Size of the region with spins in metres, and how many voxels it holds.
    pub(super) region: Vec3,
    pub span: Vec3,
    pub(super) voxels: f64,
    /// The simulator places its voxels itself, so the slice may lie elsewhere.
    anywhere: bool,
    /// Phase of the excitation that the first readout follows, see `excitation_phase`.
    pub(super) excitation: f64,
    /// Shortest total free time between any two consecutive pulses (including across the cycle boundary).
    pub(super) min_pulse_gap: f64,
    pub readouts: Vec<Readout>,
    /// Readouts at the centre of k-space for the image as a whole, if the file names them.
    pub images: Vec<usize>,
    /// Primary readout indices of each image, in acquisition order. Echoes from
    /// one excitation may belong to different, interleaved image trains.
    pub trains: Vec<Vec<usize>>,
    /// Reuse the lattice verdict across fields for the same T2.
    pub(super) blind: Mutex<HashMap<(u64, usize, Lattice, Quadrature), bool>>,
}

pub use vlab_pulseq::echo::moment;

/// Whether a gradient keeps one value from `a` to `b`, apart from rounding.
pub fn constant(w: &Waveform, a: f64, b: f64) -> bool {
    let third = (b - a) / 3.0;
    let mean = moment(w, a, b) / (b - a);
    let near = |g: f64| (g - mean).abs() <= 1e-6 * mean.abs() + 1e-3;
    let inside = w.iter().filter(|p| p.0 > a && p.0 < b);
    inside.map(|p| p.1 * GAMMA_HZ_PER_T).all(near)
        && near(moment(w, a, a + third) / third)
        && near(moment(w, b - third, b) / third)
}

/// Integral of a piecewise linear gradient times the time `t0 + t`, from `a` to `b`, in cycles s/m.
/// The integrand is quadratic on each piece, so Simpson's rule is exact.
pub fn first_moment(w: &Waveform, a: f64, b: f64, t0: f64) -> f64 {
    let mut sum = 0.0;
    let first = w.partition_point(|p| p.0 < a).saturating_sub(1);
    for p in w[first..].windows(2).take_while(|p| p[0].0 < b) {
        let ((t1, g1), (t2, g2)) = (p[0], p[1]);
        let (from, to) = (a.max(t1), b.min(t2));
        if to > from {
            let at = |t: f64| (g1 + (g2 - g1) * (t - t1) / (t2 - t1)) * (t0 + t);
            sum += (at(from) + 4.0 * at((from + to) / 2.0) + at(to)) / 6.0 * (to - from);
        }
    }
    sum * GAMMA_HZ_PER_T
}

/// Integral from `a` to `b` of the square of the moment still to come, (M(b) - M(t))^2, in
/// cycles^2 s/m^2. A spin that diffuses with D gains a phase whose variance is 2 D times this, in
/// cycles^2. The integrand is of degree four on each piece, so three Gauss points are exact.
pub fn second_moment(w: &Waveform, a: f64, b: f64) -> f64 {
    if w.len() < 2 || b <= a {
        return 0.0;
    }
    let g = |t: f64| {
        // Find the first segment ending at or after t. A linear search from
        // the start at both quadrature points made long waveforms quadratic.
        let first = w.partition_point(|p| p.0 < t).saturating_sub(1);
        w[first..]
            .windows(2)
            .take_while(|p| p[0].0 <= t)
            .find(|p| t <= p[1].0 && p[1].0 > p[0].0)
            .map_or(0.0, |p| p[0].1 + (p[1].1 - p[0].1) * (t - p[0].0) / (p[1].0 - p[0].0))
    };
    let inside = &w[w.partition_point(|p| p.0 <= a)..];
    let mut edges: Vec<f64> = inside.iter().map(|p| p.0).take_while(|&t| t < b).collect();
    edges.extend([a, b]);
    edges.sort_by(f64::total_cmp);
    let (x, weights) = ((0.6f64).sqrt(), [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0]);
    // Moment from the end of the piece to `b`, going backwards.
    let (mut sum, mut rest) = (0.0, 0.0);
    for p in edges.windows(2).rev() {
        let (u, v) = (p[0], p[1]);
        if v <= u {
            continue;
        }
        // The gradient is linear inside the piece; two points inside give it, also at the edges.
        let (q1, q3) = (g(u + 0.25 * (v - u)), g(u + 0.75 * (v - u)));
        let line = |t: f64| q1 + (q3 - q1) * ((t - u) / (v - u) - 0.25) * 2.0;
        let after = |t: f64| rest + (v - t) * (line(t) + line(v)) / 2.0;
        for (k, c) in [-x, 0.0, x].iter().zip(weights) {
            let r = after((u + v) / 2.0 + k * (v - u) / 2.0);
            sum += c * r * r * (v - u);
        }
        rest = after(u);
    }
    sum * GAMMA_HZ_PER_T * GAMMA_HZ_PER_T
}

/// Mean gradient (Hz/m) over each uniform sample `[t0 + i*dt, t0 + (i+1)*dt]` in linear time.
pub(super) fn sample_gradients(w: &Waveform, t0: f64, dt: f64, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    if w.len() < 2 || n == 0 {
        return out;
    }
    let scale = GAMMA_HZ_PER_T / dt;
    let mut seg = 0;
    for (i, slot) in out.iter_mut().enumerate() {
        let a = t0 + i as f64 * dt;
        let b = a + dt;
        while seg + 1 < w.len() && w[seg + 1].0 <= a {
            seg += 1;
        }
        let mut s = seg;
        let mut sum = 0.0;
        while s + 1 < w.len() && w[s].0 < b {
            let ((x0, g0), (x1, g1)) = (w[s], w[s + 1]);
            let (from, to) = (a.max(x0), b.min(x1));
            if to > from {
                let slope = (g1 - g0) / (x1 - x0);
                let ga = g0 + slope * (from - x0);
                let gb = g0 + slope * (to - x0);
                sum += 0.5 * (ga + gb) * (to - from);
            }
            if x1 <= b {
                s += 1;
            } else {
                break;
            }
        }
        *slot = sum * scale;
    }
    out
}

pub use vlab_pulseq::echo::Coherence;

/// The echo that the purposes of the pulses predict, and the echoes there really are. Those
/// take longer to find and are worked out only when needed.
struct Echoes {
    expected: Option<Coherence>,
    strongest: Option<Vec<Option<(f64, Coherence)>>>,
    /// All echoes of every readout, if they are asked for.
    all: Option<Vec<Vec<echo::Echo>>>,
    sample_all: bool,
    voxel: Vec3,
}

const OFFSET_READOUT: &str = "readouts with a frequency offset are not supported: the voxel lies at \
                              the isocentre";

/// When a readout is taken, the echo it sees then, and whether that is the primary one.
type Read = (f64, Coherence, bool);

impl Echoes {
    /// The moments at which `adc` is read, and whether the pulses predict its echo.
    fn reads(&mut self, walk: &Walk<'_>, adc: &Adc) -> Result<(bool, Vec<Read>), String> {
        let samples = echo::samples(walk.nom_seq, walk.nom_block, adc, walk.now);
        let found = self.expected.as_ref().map(|c| echo::nearest(c, walk.now, &samples));
        let expected = found.as_ref().is_some_and(|(_, at)| echo::in_image(&at.k, &self.voxel));
        let primary = if expected {
            found
        } else {
            let voxel = &self.voxel;
            self.strongest.get_or_insert_with(|| echo::strongest(walk.nom_seq, voxel))[walk.number]
        };
        if self.sample_all {
            return Ok((expected, every_sample(walk.now, &samples, primary, found)?));
        }
        let (t, at) = primary.ok_or(
            "no echo in this readout: at the intended pulse angles no transverse magnetisation is \
             within half a cycle per voxel of the centre of k-space. If a pulse error makes the \
             signal, mark the pulse it starts from as an excitation",
        )?;
        let mut reads = vec![(t, at, true)];
        if let Some(all) = &self.all {
            let same = |e: &echo::Echo| {
                (e.time - t).abs() < 1e-9
                    && (0..3).all(|i| ((e.at.k[i] - at.k[i]) * self.voxel[i]).abs() < 1e-4)
            };
            let others = all[walk.number].iter().filter(|e| !same(e));
            reads.extend(others.map(|e| (e.time, e.at, false)));
            reads.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Ok((expected, reads))
    }
}

/// Every ADC sample of a readout that starts to count at `now`.
fn every_sample(
    now: f64,
    samples: &[(f64, Vec3)],
    primary: Option<(f64, Coherence)>,
    found: Option<(f64, Coherence)>,
) -> Result<Vec<Read>, String> {
    // Follow the primary coherence backwards and forwards within the ADC. The net gradient can
    // change during the readout. Without an echo inside the image at nominal angles, follow the
    // excitation coherence if there is one, and then no sample is the primary echo.
    let Some((t, at)) = primary.or(found) else {
        // No excitation coherence at all; sample every ADC point directly.
        let direct = samples.iter().map(|&(time, moment)| {
            let mut point = Coherence::default();
            point.advance(time - now, moment);
            (time, point, false)
        });
        return Ok(direct.collect());
    };
    let (_, centre) = samples.iter().find(|(time, _)| *time == t).ok_or(match primary {
        Some(_) => "primary echo outside the ADC samples",
        None => "coherence reference outside the ADC samples",
    })?;
    let along = samples.iter().map(|&(time, moment)| {
        let mut point = at;
        point.advance(time - t, [0, 1, 2].map(|i| moment[i] - centre[i]));
        (time, point, primary.is_some() && time == t)
    });
    Ok(along.collect())
}

/// The way through one block.
struct Walk<'a> {
    seq: &'a Sequence,
    /// The same file with the gradients that were asked for.
    nom_seq: &'a Sequence,
    number: usize,
    block: &'a Block,
    nom_block: &'a Block,
    /// Start of the block within the cycle, in seconds.
    start: f64,
    /// Seconds from the start of the block.
    now: f64,
}

impl<'a> Walk<'a> {
    fn new(seq: &'a Sequence, nom_seq: &'a Sequence, number: usize, start: f64) -> Self {
        let (block, nom_block) = (&seq.blocks[number], &nom_seq.blocks[number]);
        Walk { seq, nom_seq, number, block, nom_block, start, now: 0.0 }
    }

    fn between(&self, a: f64, b: f64) -> Vec3 {
        echo::moments(self.seq, self.block, a, b)
    }

    /// First moment from `a` to `b` about `a`.
    fn about(&self, a: f64, b: f64) -> Vec3 {
        let first = |g: usize| first_moment(&self.seq.gradients[g], a, b, -a);
        self.block.gradients.map(|g| g.map_or(0.0, first))
    }

    fn square(&self, a: f64, b: f64) -> Vec3 {
        let second = |g: usize| second_moment(&self.seq.gradients[g], a, b);
        self.block.gradients.map(|g| g.map_or(0.0, second))
    }

    fn b0_cycles(&self, a: f64, b: f64) -> f64 {
        self.seq.b0_offset(self.number).map_or(0.0, |w| b0_integral_cycles(w, a, b))
    }

    /// Step in k-space during the sample around `t`.
    fn step(&self, adc: &Adc, t: f64) -> Vec3 {
        self.between(t - adc.dwell / 2.0, t + adc.dwell / 2.0).map(f64::abs)
    }

    /// Moves the followed echo along the nominal trajectory (so receiver demodulation matches
    /// nominal k-space rather than cancelling hardware/concomitant errors).
    fn follow(&self, c: &mut Coherence, a: f64, b: f64) {
        let first = |g: usize| first_moment(&self.nom_seq.gradients[g], a, b, self.start);
        for (q, g) in c.q.iter_mut().zip(self.nom_block.gradients) {
            *q += g.map_or(0.0, first);
        }
        c.advance(b - a, echo::moments(self.nom_seq, self.nom_block, a, b));
    }

    /// What the pulse from `from` to `to` does to the followed echo.
    fn turn(
        &mut self,
        coherence: &mut Option<Coherence>,
        e: &RfEvent,
        from: f64,
        to: f64,
    ) -> Result<(), String> {
        let centre = from + e.center_time();
        match e.use_ {
            RfUse::Excitation => {
                let mut c = Coherence::default();
                self.follow(&mut c, centre, to);
                *coherence = Some(c);
            }
            RfUse::Refocusing => {
                if let Some(c) = coherence {
                    self.follow(c, from, centre);
                    *c = c.mirror();
                    self.follow(c, centre, to);
                }
            }
            RfUse::Inversion | RfUse::Saturation | RfUse::Preparation => *coherence = None,
            RfUse::Other | RfUse::Undefined => {
                return Err("the file does not say what this pulse is for; that needs Pulseq 1.5 \
                            with a use for every pulse"
                    .into());
            }
        }
        self.now = to;
        Ok(())
    }
}

impl Program {
    /// Start of every step within a cycle, and the length of a cycle, in seconds.
    pub(super) fn starts(&self) -> (Vec<f64>, f64) {
        let mut starts = Vec::with_capacity(self.ops.len());
        let mut now = 0.0;
        for op in &self.ops {
            starts.push(now);
            now += match *op {
                Op::Free { t, .. } => t,
                Op::Pulse { index, .. } => self.rf[self.pulses[index].rf].duration(),
                Op::Read => 0.0,
            };
        }
        (starts, now)
    }

    /// Number of voxels spanned by the spin region along `(x, y, z)`.
    pub fn voxel_span(&self) -> Vec3 {
        self.span
    }

    /// Length of one cycle in seconds.
    pub fn period(&self) -> f64 {
        self.starts().1
    }

    /// Characteristic pulse-to-pulse spacing within an internal echo train, if the cycle has
    /// multiple pulses spaced much closer than the full cycle period.
    pub fn train_period(&self) -> Option<f64> {
        let mut centers = Vec::new();
        let mut now = 0.0;
        for op in &self.ops {
            match *op {
                Op::Free { t, .. } => now += t,
                Op::Pulse { index, .. } => {
                    let dur = self.rf[self.pulses[index].rf].duration();
                    centers.push(now + 0.5 * dur);
                    now += dur;
                }
                Op::Read => {}
            }
        }
        if centers.len() < 2 || now <= 0.0 {
            return None;
        }
        let &last_center = centers.last()?;
        let mut gaps: Vec<f64> = centers
            .windows(2)
            .map(|w| w[1] - w[0])
            .chain(std::iter::once(now - last_center + centers[0]))
            .filter(|&g| g > 1e-9)
            .collect();
        if gaps.len() < 2 {
            return None;
        }
        gaps.sort_by(f64::total_cmp);
        let tp = if gaps.len() >= 3 { gaps[gaps.len() / 2] } else { gaps[0] };
        (tp < 0.5 * now).then_some(tp)
    }

    /// One echo per readout: the one the file asks for, or else the strongest. Refuses a
    /// sequence that the simulator does not cover.
    pub fn new(seq: &Sequence) -> Result<Self, Error> {
        Self::build(seq, None, false, false).map_err(|e| Kind::Refused.error(e))
    }

    /// Like `new`, for a simulator that computes the voxels at their own places. Then a pulse may
    /// select a slice that leaves out some of them, or that lies beside the isocentre.
    pub fn anywhere(seq: &Sequence) -> Result<Self, Error> {
        Self::build(seq, None, false, true).map_err(|e| Kind::Refused.error(e))
    }

    /// Every echo inside the image that a readout holds, each as a readout of its own. Those of
    /// one readout event share `adc`, and one of them is `primary`, the echo of `new`.
    pub fn with_all_echoes(seq: &Sequence) -> Result<Self, Error> {
        Self::with_echoes_at(seq, &[])
    }

    /// The nominal readout stays primary. Include additional paths from
    /// the specified (relative B1, offset in Hz) pairs in every table row.
    pub fn with_echoes_at(seq: &Sequence, fields: &[(f64, f64)]) -> Result<Self, Error> {
        Self::build(seq, Some(fields), false, false).map_err(|e| Kind::Refused.error(e))
    }

    /// Every sample exactly once, including weak signals between selected echoes.
    /// Use with demodulation off. The primary path only supplies timing and k metadata.
    pub fn with_all_samples(seq: &Sequence) -> Result<Self, Error> {
        Self::build(seq, None, true, false).map_err(|e| Kind::Refused.error(e))
    }

    fn build(
        seq: &Sequence,
        fields: Option<&[(f64, f64)]>,
        sample_all: bool,
        anywhere: bool,
    ) -> Result<Self, String> {
        if seq.parallel_transmit {
            return Err("sequences for several transmit channels are not supported".into());
        }
        let voxel = seq
            .definition_vec3("VoxelSize")
            .map_err(|e| e.message)?
            .ok_or("definition VoxelSize is missing: the size of a voxel in metres")?;
        let explicit_span = seq.definition_vec3("VoxelSpan").map_err(|e| e.message)?;
        let span = match seq.object {
            Object::File => explicit_span.unwrap_or([1.0; 3]),
            Object::Voxel => [1.0; 3],
        };
        if span.iter().any(|s| s.fract() != 0.0) {
            return Err("definition VoxelSpan must hold whole numbers".into());
        }
        let mut p = Program {
            ops: Vec::new(),
            pulses: Vec::new(),
            rf: Vec::new(),
            region: [0, 1, 2].map(|i| voxel[i] * span[i]),
            span,
            voxels: span.iter().product(),
            anywhere,
            excitation: 0.0,
            min_pulse_gap: f64::INFINITY,
            readouts: Vec::new(),
            images: Vec::new(),
            trains: Vec::new(),
            blind: Mutex::new(HashMap::new()),
        };
        let nominal_owned = seq.with_nominal_gradients();
        let nom_seq = nominal_owned.as_ref().unwrap_or(seq);
        let all = fields.map(|grid| echo::all(nom_seq, &voxel, grid)).transpose()?;
        let mut echoes = Echoes { expected: None, strongest: None, all, sample_all, voxel };
        let mut excitations: Vec<(usize, usize)> = Vec::new();
        let mut start = 0.0;
        let has_on_slice_excitation = seq.blocks.iter().any(|b| {
            b.rf.is_some_and(|i| {
                let ev = &seq.rf[i];
                ev.use_ == RfUse::Excitation && ev.freq == 0.0
            })
        });
        for number in 0..seq.blocks.len() {
            let walk = Walk::new(seq, nom_seq, number, start);
            p.block(walk, &mut echoes, &mut excitations, has_on_slice_excitation)
                .map_err(|e| format!("block {}: {e}", number + 1))?;
            start += seq.blocks[number].duration;
        }
        p.resolve_span(&voxel, &excitations, explicit_span.is_some())?;
        if p.readouts.is_empty() {
            return Err("the file contains no readout".into());
        }
        p.min_pulse_gap = compute_min_pulse_gap(&p.ops);
        let primary: Vec<usize> =
            (0..p.readouts.len()).filter(|&i| p.readouts[i].primary).collect();
        if let Some((length, centre, counts)) = image_layout(seq, primary.len())? {
            let mut start = 0;
            for count in counts {
                for echo in 0..count {
                    let train: Vec<_> =
                        (0..length).map(|i| primary[start + i * count + echo]).collect();
                    p.images.push(train[centre]);
                    p.trains.push(train);
                }
                start += length * count;
            }
        }
        p.check_centres(&voxel)?;
        Ok(p)
    }

    /// The gradients must bear out `CenterEcho`: the file cannot name another echo as the centre of
    /// k-space, as that echo would then set the contrast of an image that it does not set.
    fn check_centres(&self, voxel: &Vec3) -> Result<(), String> {
        for (train, &centre) in self.trains.iter().zip(&self.images) {
            let k = self.readouts[centre].k;
            let from = |r: usize, k: Vec3| {
                let q = self.readouts[r].k;
                (0..3).map(|a| (q[a] - k[a]).abs()).fold(0.0, f64::max)
            };
            let readout = self.readouts[centre].adc;
            let room = |a: usize| {
                let half = self.readouts[centre].step[a] / 2.0;
                CENTRE.max(half.min(1.0 / (32.0 * voxel[a])) * (1.0 + 1e-6))
            };
            if (0..3).any(|a| k[a].abs() > room(a)) {
                return Err(format!(
                    "CenterEcho names readout {readout} as the centre of k-space, but the gradients \
                     put it at ({:.1}, {:.1}, {:.1}) per metre; at most {CENTRE}, or half a sample, is allowed",
                    k[0], k[1], k[2]
                ));
            }
            if let Some(&other) = train.iter().find(|&&r| r != centre && from(r, k) < SAME_LINE) {
                return Err(format!(
                    "readouts {readout} and {} of one train measure the same point in k-space, so \
                     CenterEcho does not follow from the gradients; encode the train, or leave out \
                     TrainLength and CenterEcho",
                    self.readouts[other].adc
                ));
            }
        }
        Ok(())
    }

    pub fn excitation_phase(&self) -> f64 {
        self.excitation
    }

    fn free(&mut self, t: f64, moment: Vec3, first: Vec3, second: Vec3, b0_phase: f64) {
        if let Some(Op::Free { t: t0, moment: m0, first: f0, second: s0, b0_phase: p0 }) =
            self.ops.last_mut()
        {
            // The moment of the new part still comes after all of the old part, and the first
            // moment of the old part is the integral of the moment it still had to come.
            for a in 0..3 {
                s0[a] += second[a] + 2.0 * moment[a] * f0[a] + moment[a] * moment[a] * *t0;
            }
            // About the start of the joined interval, the new part lies `t0` later.
            for ((f0, f), m) in f0.iter_mut().zip(first).zip(moment) {
                *f0 += f + m * *t0;
            }
            *t0 += t;
            *p0 += b0_phase;
            for (a, b) in m0.iter_mut().zip(moment) {
                *a += b;
            }
        } else if t > 0.0 || b0_phase != 0.0 {
            self.ops.push(Op::Free { t, moment, first, second, b0_phase });
        }
    }

    /// Free precession up to `to`, for the spins and for the echo that is followed.
    fn advance(&mut self, walk: &mut Walk<'_>, coherence: &mut Option<Coherence>, to: f64) {
        let now = walk.now;
        if let Some(c) = coherence {
            walk.follow(c, now, to);
        }
        self.free(
            to - now,
            walk.between(now, to),
            walk.about(now, to),
            walk.square(now, to),
            walk.b0_cycles(now, to),
        );
        walk.now = to;
    }

    fn block(
        &mut self,
        mut walk: Walk<'_>,
        echoes: &mut Echoes,
        excitations: &mut Vec<(usize, usize)>,
        has_on_slice_excitation: bool,
    ) -> Result<(), String> {
        let (seq, block) = (walk.seq, walk.block);
        let pulse = block.rf.map(|i| {
            let from = seq.rf[i].delay;
            (i, from, from + seq.rf[i].rf.duration())
        });
        let adc = block.adc.map(|i| (i, &seq.adc[i]));
        if let (Some(pulse), Some((adc_idx, _)), true) =
            (pulse, adc, block.readout_during_pulse(seq))
        {
            self.pulse_during_readout(&mut walk, &mut echoes.expected, pulse, adc_idx)?;
        } else {
            // A readout before the pulse, the pulse, a readout after it.
            let before = adc.filter(|(_, adc)| {
                let end = adc.delay + adc.samples as f64 * adc.dwell;
                pulse.is_some_and(|(_, from, _)| end <= from + 1e-9)
            });
            if let Some((adc_idx, _)) = before {
                self.readout(&mut walk, echoes, adc_idx)?;
            }
            if let Some((event, from, to)) = pulse {
                self.advance(&mut walk, &mut echoes.expected, from);
                let index = self.pulse(seq, walk.number, block.gradients, event)?;
                let e = &seq.rf[event];
                if e.freq != 0.0
                    && self.pulses[index].offset.is_some()
                    && !self.anywhere
                    && !has_on_slice_excitation
                {
                    return Err("a frequency offset under a gradient is not supported: it moves \
                                the slice, and the voxel lies at the isocentre; vlab compartment \
                                --at gives the signal of a voxel elsewhere"
                        .into());
                }
                if e.use_ == RfUse::Excitation
                    && e.freq == 0.0
                    && !self.anywhere
                    && seq.object != Object::Voxel
                    && !excitations.iter().any(|&(_, idx)| idx == index)
                {
                    excitations.push((walk.number, index));
                }
                self.note_excitation(e);
                walk.turn(&mut echoes.expected, e, from, to)?;
            }
            if let (Some((adc_idx, _)), None) = (adc, before) {
                self.readout(&mut walk, echoes, adc_idx)?;
            }
        }
        self.advance(&mut walk, &mut echoes.expected, block.duration);
        Ok(())
    }

    /// Keep the phase of the excitation that the first readout follows.
    fn note_excitation(&mut self, e: &RfEvent) {
        if e.use_ == RfUse::Excitation && self.readouts.is_empty() {
            let carrier = if e.is_carrier_block() { e.freq } else { 0.0 };
            self.excitation = excitation_phase(&e.rf, carrier);
        }
    }

    /// Simultaneous / overlapping RF + ADC in one block (e.g. SWIFT/ZTE): the pulse is cut at every
    /// ADC sample that falls inside it.
    fn pulse_during_readout(
        &mut self,
        walk: &mut Walk<'_>,
        coherence: &mut Option<Coherence>,
        (rf_idx, from, to): (usize, f64, f64),
        adc_idx: usize,
    ) -> Result<(), String> {
        let (seq, block, adc) = (walk.seq, walk.block, &walk.seq.adc[adc_idx]);
        if adc.freq != 0.0 {
            return Err(OFFSET_READOUT.into());
        }
        let samples = echo::samples(walk.nom_seq, walk.nom_block, adc, 0.0);
        let adc_number = self.readouts.last().map_or(0, |r| r.adc + 1);
        let read = |walk: &Walk<'_>, number: usize, t: f64, at: Coherence| Readout {
            time: walk.start + t,
            dephasing_time: at.dephasing,
            echo_time: at.age,
            expected: false,
            k: at.k,
            step: walk.step(adc, t),
            first_moment: None,
            phase: seq.adc_sample_phase(adc_idx, number, t),
            adc: adc_number,
            primary: number == samples.len() / 2,
        };
        let mut number = 0;
        while number < samples.len() && samples[number].0 <= from + 1e-12 {
            let t = samples[number].0;
            self.advance(walk, coherence, t);
            self.ops.push(Op::Read);
            self.readouts.push(read(walk, number, t, coherence.unwrap_or_default()));
            number += 1;
        }
        if from > walk.now + 1e-12 {
            self.advance(walk, coherence, from);
        }
        self.note_excitation(&seq.rf[rf_idx]);
        while walk.now < to - 1e-12 {
            let sample = samples.get(number).map(|s| s.0).filter(|&t| t <= to + 1e-12);
            let target = sample.map_or(to, |t| t.min(to));
            if target > walk.now + 1e-12 {
                let (t0, t1) = (walk.now - from, target - from);
                self.push_rf_slice(seq, walk.number, block.gradients, rf_idx, t0, t1)?;
                walk.now = target;
            }
            if let Some(t) = sample {
                let mut at = Coherence { k: walk.between(from, t), ..Default::default() };
                at.age = t - from;
                self.ops.push(Op::Read);
                self.readouts.push(read(walk, number, t, at));
                number += 1;
            }
        }
        let now = walk.now;
        walk.turn(coherence, &seq.rf[rf_idx], from, to)?;
        walk.now = now;
        for (number, &(t, _)) in samples.iter().enumerate().skip(number) {
            self.advance(walk, coherence, t);
            self.ops.push(Op::Read);
            self.readouts.push(read(walk, number, t, coherence.unwrap_or_default()));
        }
        Ok(())
    }

    /// The readout `adc_idx`, which no pulse overlaps.
    fn readout(
        &mut self,
        walk: &mut Walk<'_>,
        echoes: &mut Echoes,
        adc_idx: usize,
    ) -> Result<(), String> {
        let adc = &walk.seq.adc[adc_idx];
        if adc.freq != 0.0 {
            return Err(OFFSET_READOUT.into());
        }
        let (expected, reads) = echoes.reads(walk, adc)?;
        let adc_number = self.readouts.last().map_or(0, |r| r.adc + 1);
        for (t, at, primary) in reads {
            self.advance(walk, &mut echoes.expected, t);
            let first_moment = echoes
                .expected
                .as_ref()
                .filter(|_| expected && primary)
                .map(|c| [0, 1, 2].map(|a| c.q[a] - c.k[a] * (walk.start + t)));
            self.ops.push(Op::Read);
            let sample = (((t - adc.delay) / adc.dwell).floor() as isize)
                .clamp(0, adc.samples.saturating_sub(1) as isize) as usize;
            self.readouts.push(Readout {
                time: walk.start + t,
                dephasing_time: at.dephasing,
                echo_time: at.age,
                expected: expected && primary,
                k: at.k,
                step: walk.step(adc, t),
                first_moment,
                phase: walk.seq.adc_sample_phase(adc_idx, sample, t),
                adc: adc_number,
                primary,
            });
        }
        Ok(())
    }

    fn pulse(
        &mut self,
        seq: &Sequence,
        block_number: usize,
        gradients: [Option<usize>; 3],
        event: usize,
    ) -> Result<usize, String> {
        let e = &seq.rf[event];
        self.push_rf(seq, block_number, gradients, event, e.rf.canonicalize(), e.delay)
    }

    /// Push the part `[t0, t1]` (from the start of the pulse) of RF event `event`, used when an
    /// ADC overlaps an RF pulse (simultaneous TX+RX such as SWIFT/ZTE).
    fn push_rf_slice(
        &mut self,
        seq: &Sequence,
        block_number: usize,
        gradients: [Option<usize>; 3],
        event: usize,
        t0: f64,
        t1: f64,
    ) -> Result<usize, String> {
        let e = &seq.rf[event];
        let dt_orig = e.rf.dt;
        let n_orig = e.rf.b1.len();
        let dur = t1 - t0;
        let steps = ((dur / dt_orig).ceil() as usize).max(1);
        let dt = dur / steps as f64;
        let b1: Vec<(f64, f64)> = (0..steps)
            .map(|s| {
                let t_mid = t0 + (s as f64 + 0.5) * dt;
                let j = ((t_mid / dt_orig).floor() as isize).clamp(0, n_orig as isize - 1) as usize;
                e.rf.b1[j]
            })
            .collect();
        let (canonical, mut phase, peak) = Rf { dt, b1 }.canonicalize();
        // A pulse in the frame of its carrier has turned by the time that this part starts.
        if e.is_carrier_block() {
            phase += TAU * (e.freq * t0).fract();
        }
        self.push_rf(seq, block_number, gradients, event, (canonical, phase, peak), e.delay + t0)
    }

    /// Push a canonical pulse with its phase and peak that starts `delay` after its block.
    fn push_rf(
        &mut self,
        seq: &Sequence,
        block_number: usize,
        gradients: [Option<usize>; 3],
        event: usize,
        (mut canonical, phase, peak): (Rf, f64, f64),
        delay: f64,
    ) -> Result<usize, String> {
        let e = &seq.rf[event];
        let carrier = if e.is_carrier_block() { e.freq } else { 0.0 };
        let has_grad = gradients.iter().any(Option::is_some);
        let b0_wave = seq.b0_offset(block_number);
        // A block pulse can be one long sample. Its mean gradient is all that counts only if the
        // gradient keeps still; a ramp through zero would otherwise vanish.
        let end = delay + canonical.duration();
        let still = |g: &usize| constant(&seq.gradients[*g], delay, end);
        let b0_varies = b0_wave.is_some();
        if canonical.dt > FINE && (b0_varies || !gradients.iter().flatten().all(still)) {
            let parts = (canonical.dt / FINE).ceil();
            if parts * canonical.b1.len() as f64 > MAX_SAMPLES {
                return Err("this pulse is too long for a gradient that changes".into());
            }
            let parts = parts as usize;
            canonical = Rf {
                dt: canonical.dt / parts as f64,
                b1: canonical.b1.iter().flat_map(|b| std::iter::repeat_n(*b, parts)).collect(),
            };
        }
        let b0_eddy = b0_wave.and_then(|w| {
            let n = canonical.b1.len();
            let dt = canonical.dt;
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    let a = delay + i as f64 * dt;
                    b0_integral_cycles(w, a, a + dt) / dt
                })
                .collect();
            vals.iter().any(|v| v.abs() > 1e-12).then_some(vals)
        });
        let same_eddy = |a: &Option<Vec<f64>>, b: &Option<Vec<f64>>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.len() == y.len() && x.iter().zip(y).all(|(u, v)| (u - v).abs() <= 1e-9)
            }
            _ => false,
        };
        let known = self.pulses.iter().position(|p| {
            p.gradients == gradients
                && (p.carrier - carrier).abs() <= 1e-12
                && (!has_grad || (p.delay - delay).abs() <= 1e-12)
                && same_eddy(&p.b0_eddy, &b0_eddy)
                && self.rf[p.rf].approx_eq(&canonical, peak)
        });
        let index = known.unwrap_or_else(|| {
            let n = canonical.b1.len();
            let dt = canonical.dt;
            let mut active = [false; 3];
            let mut per_axis: [Option<Vec<f64>>; 3] = [None, None, None];
            for axis in 0..3 {
                if let Some(g) = gradients[axis] {
                    let vals = sample_gradients(&seq.gradients[g], delay, dt, n);
                    let max_g = vals.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                    if max_g * self.region[axis] > 1e-6 {
                        active[axis] = true;
                        per_axis[axis] = Some(vals);
                    }
                }
            }
            let active_axes: Vec<usize> = (0..3).filter(|&a| active[a]).collect();
            let offset = if active_axes.is_empty() {
                None
            } else {
                Some(
                    (0..n)
                        .map(|i| {
                            [0, 1, 2].map(|a| per_axis[a].as_ref().map_or(0.0, |vals| vals[i]))
                        })
                        .collect(),
                )
            };
            let single_axis = (active_axes.len() == 1).then(|| active_axes[0]);
            let rf_idx = self.rf.len();
            self.rf.push(canonical);
            self.pulses.push(Pulse {
                rf: rf_idx,
                delay,
                gradients,
                offset,
                b0_eddy,
                carrier,
                single_axis,
                visits: 0,
            });
            self.pulses.len() - 1
        });
        let rotated = phase.abs() > 1e-12;
        let (sin, cos) = if rotated { phase.sin_cos() } else { (0.0, 1.0) };
        self.pulses[index].visits += 1;
        self.ops.push(Op::Pulse { index, sin, cos, rotated });
        Ok(index)
    }

    /// Evaluate the slice profile of one excitation pulse along `axis` over `[-region_axis, region_axis]`.
    /// Returns `(outside_fraction, lowest_inside, highest_inside)`.
    fn span_profile(&self, index: usize, axis: usize, region_axis: f64) -> (f64, f64, f64) {
        let rf = &self.rf[self.pulses[index].rf];
        let offset = self.pulses[index].offset.as_deref();
        let carrier = self.pulses[index].carrier;
        // Two points per turn that the gradient gives across the region during the pulse, so
        // that a slice much thinner than the region does not fall between the points.
        let turns = offset
            .iter()
            .copied()
            .flatten()
            .map(|o| (o[axis] * region_axis).abs() * rf.dt)
            .sum::<f64>();
        let side = (((2.0 * turns).ceil() as usize).clamp(64, 2048)).next_multiple_of(2);
        // From half a region outside one edge to half a region outside the other.
        let profile: Vec<f64> = (0..2 * side)
            .into_par_iter()
            .map(|k| {
                let x = ((k as f64 + 0.5) / side as f64 - 1.0) * region_axis;
                let mut m = bloch::EQUILIBRIUM;
                for (i, &b1) in rf.b1.iter().enumerate() {
                    let f = offset.map_or(0.0, |o| o[i][axis] * x) + carrier;
                    m = bloch::rotate(m, b1, f, rf.dt);
                }
                m[0].hypot(m[1])
            })
            .collect();
        let inside = &profile[side / 2..side * 3 / 2];
        let all: f64 = profile.iter().sum();
        if all <= 1e-12 {
            return (0.0, 0.0, 0.0);
        }
        let outside = 1.0 - inside.iter().sum::<f64>() / all;
        let lowest = inside.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = inside.iter().copied().fold(0.0, f64::max);
        (outside, lowest, highest)
    }

    /// The spins must hold everything that an excitation brings into the voxel, and nothing that
    /// belongs to its neighbours. A slab that excites the whole region evenly is fine as well:
    /// then the encoding separates the voxels. When `VoxelSpan` is omitted from the file and every
    /// excitation is selective along an axis, automatically widen that axis until the slice fits.
    fn resolve_span(
        &mut self,
        voxel: &Vec3,
        excitations: &[(usize, usize)],
        explicit_span: bool,
    ) -> Result<(), String> {
        if self.anywhere || excitations.is_empty() {
            return Ok(());
        }
        let is_selective = |index: usize, axis: usize, region_axis: f64| {
            self.pulses[index]
                .offset
                .as_deref()
                .iter()
                .copied()
                .flatten()
                .any(|o| (o[axis] * region_axis).abs() > 1e-6)
        };
        for (axis, name) in ["x", "y", "z"].into_iter().enumerate() {
            let mut widen_from: Option<usize> = None;
            for &(block_num, index) in excitations {
                if !is_selective(index, axis, self.region[axis]) {
                    if self.span[axis] > 1.0 {
                        return Err(format!(
                            "block {}: VoxelSpan is {} along {name}, but this excitation is not \
                             selective there: the signal of other voxels would count",
                            block_num + 1,
                            self.span[axis]
                        ));
                    }
                    continue;
                }
                let (outside, lowest, highest) = self.span_profile(index, axis, self.region[axis]);
                if outside > OUTSIDE && (self.span[axis] > 1.0 || lowest < 0.9 * highest) {
                    if explicit_span {
                        return Err(format!(
                            "block {}: this excitation also works outside the region with spins \
                             along {name}: definition VoxelSpan must be larger",
                            block_num + 1
                        ));
                    }
                    widen_from.get_or_insert(block_num);
                }
            }
            if let Some(fail_block) = widen_from {
                // Widening the spin region along `axis` is only valid when every excitation
                // is selective along `axis`; otherwise a non-selective excitation would count
                // magnetisation from neighbouring voxels.
                if let Some(&(other_block, _)) =
                    excitations.iter().find(|&&(_, idx)| !is_selective(idx, axis, voxel[axis]))
                {
                    return Err(format!(
                        "block {}: this excitation also works outside the region with spins along \
                         {name}: definition VoxelSpan must be larger (block {} is not selective \
                         along {name})",
                        fail_block + 1,
                        other_block + 1
                    ));
                }
                let chosen = AUTO_SPANS.iter().copied().find(|&s| {
                    let region_axis = voxel[axis] * s;
                    excitations
                        .iter()
                        .all(|&(_, idx)| self.span_profile(idx, axis, region_axis).0 <= OUTSIDE)
                });
                let Some(span_axis) = chosen else {
                    return Err(format!(
                        "block {}: this excitation also works outside the region with spins along \
                         {name}: definition VoxelSpan must be larger",
                        fail_block + 1
                    ));
                };
                self.span[axis] = span_axis;
                self.region[axis] = voxel[axis] * span_axis;
            }
        }
        self.voxels = self.span.iter().product();
        Ok(())
    }
}

/// Shortest total free duration between any two consecutive pulses (wrapping around the cycle).
fn compute_min_pulse_gap(ops: &[Op]) -> f64 {
    let mut first_free = 0.0;
    let mut since_pulse = 0.0;
    let mut seen_pulse = false;
    let mut min_gap = f64::INFINITY;
    for op in ops {
        match op {
            Op::Free { t, .. } => {
                if seen_pulse {
                    since_pulse += *t;
                } else {
                    first_free += *t;
                }
            }
            Op::Pulse { .. } => {
                if seen_pulse {
                    min_gap = min_gap.min(since_pulse);
                }
                seen_pulse = true;
                since_pulse = 0.0;
            }
            Op::Read => {}
        }
    }
    if seen_pulse {
        min_gap = min_gap.min(since_pulse + first_free);
    }
    min_gap
}

/// Phase of the field that would turn upright magnetisation to the same side as this pulse does.
/// The sum of the samples does not say that for an adiabatic or composite pulse, whose samples can
/// cancel. A pulse that leaves nothing in the transverse plane falls back on the sum.
fn excitation_phase(rf: &Rf, carrier: f64) -> f64 {
    let mut m =
        (rf.b1.iter()).fold(bloch::EQUILIBRIUM, |m, &b| bloch::rotate(m, b, carrier, rf.dt));
    if carrier != 0.0 {
        let (s, c) = (2.0 * PI * carrier * rf.duration()).sin_cos();
        m = [m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]];
    }
    if m[0].hypot(m[1]) > 1e-3 {
        return m[1].atan2(m[0]) - PI / 2.0;
    }
    let sum = rf.b1.iter().fold((0.0, 0.0), |s, b| (s.0 + b.0, s.1 + b.1));
    sum.1.atan2(sum.0)
}

/// Farthest that the central readout may lie from the centre of k-space along any axis, in cycles
/// per metre: one cycle over 200 mm, about the size of a head. Half a step between lines fits in it for
/// a field of view from 100 mm. Along the readout half a sample may be more, up to 1/32 of a cycle
/// per voxel: the echo then falls between two samples.
const CENTRE: f64 = 5.0;
/// Readouts closer together than this, in cycles per metre, measure the same line: a tenth of the
/// step between lines at a field of view of 400 mm.
const SAME_LINE: f64 = 0.25;

/// The central readout of every train, from the definitions TrainLength and CenterEcho.
type ImageLayout = (usize, usize, Vec<usize>);

fn image_layout(seq: &Sequence, readouts: usize) -> Result<Option<ImageLayout>, String> {
    let number = |key: &str| -> Result<Option<usize>, String> {
        if !seq.definitions.contains_key(key) {
            return Ok(None);
        }
        match seq.definition_numbers(key).as_deref() {
            Some([v]) if *v >= 0.0 && v.fract() == 0.0 => Ok(Some(*v as usize)),
            _ => Err(format!("definition {key} must be a whole number")),
        }
    };
    match (number("TrainLength")?, number("CenterEcho")?) {
        (None, None) if !seq.definitions.contains_key("EchoesPerTrain") => Ok(None),
        (Some(n), Some(c)) if n > 0 && c < n && readouts.is_multiple_of(n) => {
            let images = readouts / n;
            let counts = if seq.definitions.contains_key("EchoesPerTrain") {
                let error = "EchoesPerTrain must list positive counts matching the readouts";
                let list = seq.definition_numbers("EchoesPerTrain").ok_or(error)?;
                let mut left = images;
                let mut counts = Vec::new();
                for v in list {
                    if !(v >= 1.0 && v <= left as f64 && v.fract() == 0.0) {
                        return Err(error.into());
                    }
                    left -= v as usize;
                    counts.push(v as usize);
                }
                if left != 0 {
                    return Err(error.into());
                }
                counts
            } else {
                vec![1; images]
            };
            Ok(Some((n, c, counts)))
        }
        _ => Err("definitions TrainLength and CenterEcho do not match the readouts".into()),
    }
}
