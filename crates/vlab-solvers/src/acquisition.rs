//! What a Pulseq file says about its own readouts, for an image model that works per voxel.
//!
//! `signal` gives the size of every echo. This module follows the same expected echo and reports
//! what a voxel model needs besides that: when and how long each line is sampled, the phase of
//! moving spins, the weighting by diffusion, the products of the gradients that make the
//! concomitant (Maxwell) field, and the k-space error of a gradient system with eddy currents.
//!
//! Signs follow `signal::Readout`: a positive phase belongs to a spin above the centre frequency.

use crate::signal::{Coherence, Program, first_moment, moment};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::{RfUse, Sequence, Waveform, ptx};

type Matrix = [[f64; 3]; 3];
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
/// Eddy currents: at most this many decays per axis.
const MOST_DECAYS: usize = 16;

/// One decaying response to a change of the gradient on one axis. A step of the asked gradient by
/// 1 T/m leaves `amplitude` (T/m, or Hz for `b0`) that fades with `tau_s`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decay {
    pub amplitude: f64,
    pub tau_s: f64,
}

/// A linear gradient system: what it adds to the asked gradient. Positive amplitudes add field in
/// the direction of the step, so an uncompensated eddy current has a negative one.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct System {
    #[serde(default)]
    pub name: String,
    /// Where the numbers come from.
    #[serde(default)]
    pub source: String,
    /// Field gradient on the axis itself, for x, y and z.
    #[serde(default)]
    pub linear: [Vec<Decay>; 3],
    /// Field that is equal everywhere, in Hz per T/m of step, for x, y and z.
    #[serde(default)]
    pub b0: [Vec<Decay>; 3],
}

impl System {
    /// Converts a parametric [`vlab_hardware::girf::GradientModel`] (diagonal linear eddy terms
    /// and zeroth-order B0 eddy terms) into an [`acquisition::System`], mapping the Lenz-law
    /// opposition sign of `LinearEddy` (`-amplitude`) cleanly onto `Decay::amplitude`.
    pub fn from_girf(model: &vlab_hardware::girf::GradientModel) -> Result<Self, Error> {
        model.validate()?;
        let vlab_hardware::girf::GradientModelKind::Parametric { eddy_linear, eddy_b0, .. } =
            &model.kind
        else {
            return Err(Kind::Usage
                .error("acquisition::System::from_girf requires a parametric GradientModel"));
        };
        let mut linear: [Vec<Decay>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for e in eddy_linear {
            if e.from_axis != e.to_axis {
                return Err(Kind::Usage.error(
                    "acquisition::System::from_girf does not support cross-axis eddy terms",
                ));
            }
            linear[e.to_axis].push(Decay { amplitude: -e.amplitude, tau_s: e.tau_s });
        }
        let mut b0: [Vec<Decay>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for e in eddy_b0 {
            b0[e.from_axis].push(Decay { amplitude: e.hz_per_t_per_m, tau_s: e.tau_s });
        }
        let sys = System { name: model.name.clone(), source: model.source.clone(), linear, b0 };
        sys.check()?;
        Ok(sys)
    }

    fn check(&self) -> Result<(), Error> {
        let all = self.linear.iter().chain(&self.b0);
        if all.clone().any(|d| d.len() > MOST_DECAYS)
            || all
                .flatten()
                .any(|d| !d.amplitude.is_finite() || !d.tau_s.is_finite() || d.tau_s <= 0.0)
        {
            return Err(Kind::Usage
                .error("a gradient system needs finite amplitudes and positive decay times"));
        }
        Ok(())
    }
}

/// One readout of the file, in the order of `signal::Program::readouts`.
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub adc: usize,
    /// Seconds from the start of the cycle to the sample at the echo.
    pub time_s: f64,
    /// First sample to last sample, seconds: number of samples times the dwell time.
    pub duration_s: f64,
    pub samples: usize,
    /// Full receiver bandwidth and the part of one sample, Hz.
    pub bandwidth_hz: f64,
    pub bandwidth_per_sample_hz: f64,
    pub k_per_m: Vec3,
    /// Position of the first and the last sample along the followed echo, cycles per metre.
    pub k_first_per_m: Vec3,
    pub k_last_per_m: Vec3,
    /// Null if the purposes of the pulses do not predict this echo; nothing is guessed then.
    #[serde(flatten)]
    pub history: Option<History>,
}

/// What the gradients did to the followed echo between its excitation and its sample.
#[derive(Clone, Debug, Serialize)]
pub struct History {
    /// First moment about the time of the echo, cycles s/m.
    pub first_moment_cycles_s_per_m: Vec3,
    /// The b-matrix, s/m^2: xx, yy, zz, xy, xz, yz.
    pub b_s_per_m2: [f64; 6],
    /// Integral of the products of two gradients, with the sign that refocusing pulses give the
    /// phase, T^2 s/m^2: xx, yy, zz, xy, xz, yz. See `maxwell_cycles`.
    pub gradient_products_t2_s_per_m2: [f64; 6],
    /// Errors of the gradient system, if one is given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_k_per_m: Option<Vec3>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_phase_cycles: Option<f64>,
}

/// One RF pulse of the file, at its effective centre.
#[derive(Clone, Debug, Serialize)]
pub struct Pulse {
    pub time_s: f64,
    /// Name of the purpose that the file gives, in lower case.
    #[serde(rename = "use")]
    pub use_: String,
    /// Size of the summed pulse on resonance, degrees. Not the angle of an adiabatic pulse.
    pub area_degrees: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Acquisition {
    pub cycle_s: f64,
    pub lines: Vec<Line>,
    /// Readouts of each image, and the one at its centre.
    pub trains: Vec<Vec<usize>>,
    pub images: Vec<usize>,
    pub pulses: Vec<Pulse>,
    /// Sampling time within one cycle, per image. Times the number of cycles this is the readout
    /// time that sets the noise.
    pub readout_s_per_cycle: Vec<f64>,
}

/// Phase in cycles of the concomitant field of a symmetric cylindrical magnet at `r` (m),
/// from the products in `History`, with z along the main field `b0` (T).
/// Bernstein 1998, 10.1002/mrm.1910390218.
pub fn maxwell_cycles(products: &[f64; 6], r: Vec3, b0: f64) -> f64 {
    let conc = vlab_hardware::concomitant::Concomitant { b0_t: b0, alpha: 0.5, z0_m: [0.0; 2] };
    maxwell_cycles_with(products, r, conc)
}

/// Phase in cycles of the concomitant field for an arbitrary [`Concomitant`] coil model
/// (including custom symmetry `alpha` and asymmetric head-insert offsets `z0_m`).
pub fn maxwell_cycles_with(
    products: &[f64; 6],
    r: Vec3,
    concomitant: vlab_hardware::concomitant::Concomitant,
) -> f64 {
    let m = vlab_hardware::concomitant::MaxwellMoments {
        xx: products[0],
        yy: products[1],
        zz: products[2],
        xy: products[3],
        xz: products[4],
        yz: products[5],
    };
    concomitant.phase_cycles(&m, r)
}

/// Value of a piecewise linear waveform, with zero outside it. At a jump: the mean of both sides
/// never matters, since only pieces between edges are asked for.
fn value(w: &Waveform, t: f64) -> f64 {
    let i = w.partition_point(|p| p.0 <= t);
    if i == 0 || i == w.len() {
        return 0.0;
    }
    let ((a, u), (b, v)) = (w[i - 1], w[i]);
    if b > a { u + (v - u) * (t - a) / (b - a) } else { v }
}

/// State of the extra field: one number per decay.
#[derive(Clone)]
struct Extra<'a> {
    system: &'a System,
    linear: [Vec<f64>; 3],
    b0: [Vec<f64>; 3],
}

/// Field of a decay over a piece of length `t` with slope `s`: the new state, and its integral.
fn decay(d: &Decay, state: f64, slope: f64, t: f64) -> (f64, f64) {
    let lost = -(-t / d.tau_s).exp_m1();
    let level = d.amplitude * slope * d.tau_s;
    (state + (level - state) * lost, level * t + (state - level) * d.tau_s * lost)
}

impl<'a> Extra<'a> {
    fn new(system: &'a System) -> Self {
        let zero = |x: &[Vec<Decay>; 3]| [0, 1, 2].map(|i| vec![0.0; x[i].len()]);
        Extra { system, linear: zero(&system.linear), b0: zero(&system.b0) }
    }

    /// Advance; `jump` is the step at the start of the piece. Gives the extra moment (cycles/m) and
    /// the extra phase (cycles).
    fn advance(&mut self, jump: Vec3, slope: Vec3, t: f64) -> (Vec3, f64) {
        let (mut k, mut phase) = ([0.0; 3], 0.0);
        for axis in 0..3 {
            for (d, s) in self.system.linear[axis].iter().zip(&mut self.linear[axis]) {
                let (after, sum) = decay(d, *s + d.amplitude * jump[axis], slope[axis], t);
                *s = after;
                k[axis] += sum * GAMMA_HZ_PER_T;
            }
            for (d, s) in self.system.b0[axis].iter().zip(&mut self.b0[axis]) {
                let (after, sum) = decay(d, *s + d.amplitude * jump[axis], slope[axis], t);
                *s = after;
                phase += sum;
            }
        }
        (k, phase)
    }

    /// The state after one cycle from rest, turned into the state that repeats without end.
    fn endless(&mut self, cycle: f64) {
        for axis in 0..3 {
            for (d, s) in self.system.linear[axis].iter().zip(&mut self.linear[axis]) {
                *s /= -(-cycle / d.tau_s).exp_m1();
            }
            for (d, s) in self.system.b0[axis].iter().zip(&mut self.b0[axis]) {
                *s /= -(-cycle / d.tau_s).exp_m1();
            }
        }
    }
}

/// The followed echo with everything it has gathered since its excitation.
#[derive(Clone, Default)]
struct Path {
    at: Coherence,
    b: Matrix,
    products: [f64; 6],
    delta_k: Vec3,
    delta_phase: f64,
}

impl Path {
    /// A refocusing pulse turns every phase around; the b-matrix is a square and stays.
    fn mirror(&mut self) {
        self.at = self.at.mirror();
        self.products = self.products.map(|v| -v);
        self.delta_k = self.delta_k.map(|v| -v);
        self.delta_phase = -self.delta_phase;
    }
}

struct Walk<'a> {
    seq: &'a Sequence,
    extra: Extra<'a>,
    /// Gradient at the end of the piece before, to find jumps.
    last: Vec3,
}

impl Walk<'_> {
    /// From `a` to `b` within a block that starts at `start`, piece by linear piece.
    fn go(&mut self, number: usize, start: f64, a: f64, b: f64, mut path: Option<&mut Path>) {
        if b <= a {
            return;
        }
        let block = &self.seq.blocks[number];
        let waves = block.gradients.map(|g| g.map(|i| &self.seq.gradients[i]));
        let mut edges = vec![a, b];
        for w in waves.iter().flatten() {
            edges.extend(w.iter().map(|p| p.0).filter(|&t| t > a && t < b));
        }
        edges.sort_by(f64::total_cmp);
        for p in edges.windows(2) {
            let (u, v) = (p[0], p[1]);
            if v - u < 1e-12 {
                continue;
            }
            // Two points inside the piece give the line, also where an edge holds a jump.
            let at = |f: f64| waves.map(|w| w.map_or(0.0, |w| value(w, u + f * (v - u))));
            let (q1, q3) = (at(0.25), at(0.75));
            let from = [0, 1, 2].map(|i| 1.5 * q1[i] - 0.5 * q3[i]);
            let to = [0, 1, 2].map(|i| 1.5 * q3[i] - 0.5 * q1[i]);
            let slope = [0, 1, 2].map(|i| (to[i] - from[i]) / (v - u));
            let jump = [0, 1, 2].map(|i| from[i] - self.last[i]);
            self.last = to;
            let (dk, dphase) = self.extra.advance(jump, slope, v - u);
            let Some(path) = path.as_deref_mut() else { continue };
            for (x, d) in path.delta_k.iter_mut().zip(dk) {
                *x += d;
            }
            path.delta_phase += dphase;
            let t = v - u;
            for (sum, (i, j)) in path.products.iter_mut().zip(PAIRS) {
                *sum += t
                    * (from[i] * from[j] / 3.0
                        + to[i] * to[j] / 3.0
                        + (from[i] * to[j] + to[i] * from[j]) / 6.0);
            }
            // k is quadratic on the piece, so its square is of degree four: three Gauss points.
            let k = |s: f64| -> Vec3 {
                [0, 1, 2]
                    .map(|i| path.at.k[i] + GAMMA_HZ_PER_T * s * (from[i] + slope[i] * s / 2.0))
            };
            for (x, w) in
                [(-0.6f64.sqrt(), 5.0 / 18.0), (0.0, 8.0 / 18.0), (0.6f64.sqrt(), 5.0 / 18.0)]
            {
                let k = k(t * (1.0 + x) / 2.0);
                for i in 0..3 {
                    for j in 0..3 {
                        path.b[i][j] += w * t * k[i] * k[j];
                    }
                }
            }
            let end = k(t);
            let moments = [0, 1, 2].map(|i| end[i] - path.at.k[i]);
            for i in 0..3 {
                path.at.q[i] += waves[i].map_or(0.0, |w| first_moment(w, u, v, start));
            }
            path.at.advance(t, moments);
        }
    }
}

/// How the pulses of a file drive eight transmit channels.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "transmit", content = "shim", rename_all = "lowercase")]
pub enum Transmit {
    /// One waveform for a coil that is driven as a whole.
    Single,
    /// The same complex weights for every pulse: one map of the transmit field serves the scan.
    Shim(Vec<[f64; 2]>),
    /// Channels that change from pulse to pulse or within one. Only `trajectory` follows those.
    Varies,
}

pub fn transmit(text: &str, field: f64) -> Result<Transmit, Error> {
    let drives = ptx::drives(text, field)?;
    if !drives.sequence.parallel_transmit {
        return Ok(Transmit::Single);
    }
    if !drives.dynamic.is_empty() {
        return Ok(Transmit::Varies);
    }
    let mut of_pulses =
        drives.sequence.blocks.iter().zip(&drives.weights).filter(|(b, _)| b.rf.is_some());
    let first = of_pulses.next().and_then(|(_, w)| w.as_ref());
    match first {
        Some(w) if of_pulses.all(|(_, other)| other.as_ref() == Some(w)) => {
            Ok(Transmit::Shim(w.clone()))
        }
        _ => Ok(Transmit::Varies),
    }
}

/// Complex channel weights `[re, im]` for one static RF shim (`N` channels).
pub type Shim = Vec<[f64; 2]>;

/// Deduplicated per-pulse static `RF_SHIMS` table of a Pulseq file.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PulseShims {
    pub shims: Vec<Shim>,
    pub pulse_shim_index: Vec<usize>,
}

/// Distinct multi-channel complex shims and per-pulse shim index for a Pulseq file that uses
/// static `RF_SHIMS` (possibly varying from pulse to pulse, with no dynamic waveforms).
/// Returns `Ok(None)` for single-channel files or files with dynamic multi-channel waveforms.
pub fn pulse_shims(text: &str, field: f64) -> Result<Option<PulseShims>, Error> {
    let drives = ptx::drives(text, field)?;
    if !drives.sequence.parallel_transmit || !drives.dynamic.is_empty() {
        return Ok(None);
    }
    let ch = drives.channels.max(1);
    let even: Shim = vec![[1.0, 0.0]; ch];
    let mut shims: Vec<Shim> = Vec::new();
    let mut pulse_shim_index = Vec::new();
    for (block, weight) in drives.sequence.blocks.iter().zip(&drives.weights) {
        if block.rf.is_none() {
            continue;
        }
        let w = weight.clone().unwrap_or_else(|| even.clone());
        let idx = shims
            .iter()
            .position(|other| {
                other.len() == w.len()
                    && other
                        .iter()
                        .zip(&w)
                        .all(|(a, b)| (a[0] - b[0]).abs() <= 1e-12 && (a[1] - b[1]).abs() <= 1e-12)
            })
            .unwrap_or_else(|| {
                shims.push(w);
                shims.len() - 1
            });
        pulse_shim_index.push(idx);
    }
    Ok(Some(PulseShims { shims, pulse_shim_index }))
}

/// Gradient value at the very end of the last non-empty block of `seq`, for periodic eddy-current
/// steady-state wrap-around.
fn end_gradient(seq: &Sequence) -> Vec3 {
    let Some(block) = seq.blocks.iter().rev().find(|b| b.duration > 1e-12) else {
        return [0.0; 3];
    };
    let waves = block.gradients.map(|g| g.map(|i| &seq.gradients[i]));
    let mut edges = vec![0.0, block.duration];
    for w in waves.iter().flatten() {
        edges.extend(w.iter().map(|p| p.0).filter(|&t| t > 0.0 && t < block.duration));
    }
    edges.sort_by(f64::total_cmp);
    for p in edges.windows(2).rev() {
        let (u, v) = (p[0], p[1]);
        if v - u < 1e-12 {
            continue;
        }
        let at = |f: f64| waves.map(|w| w.map_or(0.0, |w| value(w, u + f * (v - u))));
        let (q1, q3) = (at(0.25), at(0.75));
        return [0, 1, 2].map(|i| 1.5 * q3[i] - 0.5 * q1[i]);
    }
    [0.0; 3]
}

/// The readouts of one cycle that repeats without end.
pub fn acquisition(seq: &Sequence, system: Option<&System>) -> Result<Acquisition, Error> {
    if let Some(system) = system {
        system.check()?;
    }
    // Times and gradients do not depend on what each transmit channel does; see `transmit`.
    let seq = &Sequence { parallel_transmit: false, ..seq.clone() };
    let program = Program::new(seq)?;
    let none = System::default();
    let end_grad = end_gradient(seq);
    let mut walk = Walk { seq, extra: Extra::new(system.unwrap_or(&none)), last: end_grad };
    let cycle = seq.duration();
    if system.is_some() {
        // Eddy currents outlast a cycle. The system is linear, so starting with the gradient at
        // the end of the cycle gives the exact periodic wrap-around jump at t = 0 and the state
        // that comes back every cycle.
        let mut start = 0.0;
        for (number, block) in seq.blocks.iter().enumerate() {
            walk.go(number, start, 0.0, block.duration, None);
            start += block.duration;
        }
        walk.extra.endless(cycle);
    }
    let (mut start, mut path, mut lines) = (0.0, None::<Path>, Vec::new());
    let mut pulses = Vec::new();
    for (number, block) in seq.blocks.iter().enumerate() {
        let mut now = 0.0;
        let read = |walk: &mut Walk,
                    path: &mut Option<Path>,
                    now: &mut f64|
         -> Result<Option<Line>, Error> {
            let Some(adc) = block.adc.map(|i| &seq.adc[i]) else { return Ok(None) };
            let wrong = || Kind::Refused.error("the readouts do not match those of the signal");
            let readout =
                program.readouts.get(within(&program, start, block.duration)?).ok_or_else(wrong)?;
            let t = readout.time - start;
            if t < *now {
                return Ok(None);
            }
            let between = |a: f64, b: f64| -> Vec3 {
                [0, 1, 2].map(|i| {
                    block.gradients[i].map_or(0.0, |g| {
                        if b >= a {
                            moment(&seq.gradients[g], a, b)
                        } else {
                            -moment(&seq.gradients[g], b, a)
                        }
                    })
                })
            };
            walk.go(number, start, *now, t, path.as_mut());
            *now = t;
            let side = |to: f64| {
                let m = between(t, to);
                [0, 1, 2].map(|i| readout.k[i] + m[i])
            };
            let history = path.as_ref().filter(|_| readout.expected).map(|p| History {
                first_moment_cycles_s_per_m: [0, 1, 2].map(|i| p.at.q[i] - p.at.k[i] * (start + t)),
                b_s_per_m2: PAIRS.map(|(i, j)| 4.0 * PI * PI * p.b[i][j]),
                gradient_products_t2_s_per_m2: p.products,
                delta_k_per_m: system.map(|_| p.delta_k),
                delta_phase_cycles: system.map(|_| p.delta_phase),
            });
            Ok(Some(Line {
                adc: readout.adc,
                time_s: readout.time,
                duration_s: adc.samples as f64 * adc.dwell,
                samples: adc.samples,
                bandwidth_hz: 1.0 / adc.dwell,
                bandwidth_per_sample_hz: 1.0 / (adc.samples as f64 * adc.dwell),
                k_per_m: readout.k,
                k_first_per_m: side(adc.delay + adc.dwell / 2.0),
                k_last_per_m: side(adc.delay + (adc.samples as f64 - 0.5) * adc.dwell),
                history,
            }))
        };
        let pulse = block.rf.map(|i| &seq.rf[i]);
        let before = pulse.is_some_and(|e| block.adc.is_some_and(|i| seq.adc[i].delay < e.delay));
        if before {
            lines.extend(read(&mut walk, &mut path, &mut now)?);
        }
        if let Some(e) = pulse {
            let centre = e.delay + e.center_time();
            walk.go(number, start, now, centre, path.as_mut());
            now = centre;
            let (x, y) = e.rf.b1.iter().fold((0.0, 0.0), |s, b| (s.0 + b.0, s.1 + b.1));
            let sinc = if e.is_carrier_block() {
                let a = PI * e.freq * e.rf.duration();
                (a.sin() / a).abs()
            } else {
                1.0
            };
            pulses.push(Pulse {
                time_s: start + centre,
                use_: format!("{:?}", e.use_).to_lowercase(),
                area_degrees: 360.0 * GAMMA_HZ_PER_T * e.rf.dt * f64::hypot(x, y) * sinc,
            });
            match e.use_ {
                RfUse::Excitation => path = Some(Path::default()),
                RfUse::Refocusing => path.iter_mut().for_each(Path::mirror),
                _ => path = None,
            }
        }
        if !before {
            lines.extend(read(&mut walk, &mut path, &mut now)?);
        }
        walk.go(number, start, now, block.duration, path.as_mut());
        start += block.duration;
    }
    if lines.len() != program.readouts.len() {
        return Err(Kind::Refused.error("the readouts do not match those of the signal"));
    }
    let seconds = |train: &Vec<usize>| train.iter().map(|&i| lines[i].duration_s).sum();
    Ok(Acquisition {
        cycle_s: cycle,
        readout_s_per_cycle: program.trains.iter().map(seconds).collect(),
        trains: program.trains.clone(),
        images: program.images.clone(),
        pulses,
        lines,
    })
}

/// Number of the readout that lies within the block from `start`.
fn within(program: &Program, start: f64, duration: f64) -> Result<usize, Error> {
    let i = program.readouts.partition_point(|r| r.time < start);
    match program.readouts.get(i) {
        Some(r) if r.time <= start + duration => Ok(i),
        _ => Err(Kind::Refused.error("a readout without an echo")),
    }
}
