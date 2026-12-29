//! Sequence timeline compilation, gradient segmentation, and finite-RF pulse splitting.

use std::{collections::HashMap, f64::consts::PI, sync::Arc};
use vlab_primitives::GAMMA;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::C64;
use vlab_primitives::mt;
use vlab_primitives::pulse::Rf;
use vlab_pulseq::seq::{Sequence, Waveform, eval_waveform};
use vlab_solvers::signal::Program;

use super::{EXCHANGE_STEP, Lineshape, VoxelModel, WaterPool, sinc, train};

// ---------------------------------------------------------------------------
// Gradient segments and sequence timeline
// ---------------------------------------------------------------------------

/// One linear gradient segment on `[0, dt]`, amplitudes in T/m, with optional
/// linear time-varying zeroth-order B0 offset `(b0_start_hz, b0_end_hz)` in Pulseq +B0 sign.
#[derive(Clone, Copy, Debug)]
pub(super) struct GradSeg {
    pub(super) dt: f64,
    pub(super) g0: Vec3,
    pub(super) g1: Vec3,
    pub(super) b0: (f64, f64),
}

impl GradSeg {
    pub(super) fn is_zero(&self) -> bool {
        self.g0 == [0.0; 3] && self.g1 == [0.0; 3]
    }
}

/// Extracts exact piecewise-linear gradient (and optional B0 offset) segments on `[a, b]` inside a block.
fn grad_segments(
    seq: &Sequence,
    block_idx: usize,
    grads: [Option<usize>; 3],
    a: f64,
    b: f64,
) -> Vec<GradSeg> {
    if b <= a + 1e-15 {
        return Vec::new();
    }
    let b0_wave = seq.b0_offset(block_idx);
    let mut knots = vec![a, b];
    for g in grads.into_iter().flatten() {
        for &(t, _) in &seq.gradients[g] {
            if t > a + 1e-12 && t < b - 1e-12 {
                knots.push(t);
            }
        }
    }
    if let Some(w) = b0_wave {
        for &(t, _) in w {
            if t > a + 1e-12 && t < b - 1e-12 {
                knots.push(t);
            }
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|x, y| (*x - *y).abs() < 1e-12);

    let mut segs = Vec::with_capacity(knots.len().saturating_sub(1));
    for w in knots.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let dt = t1 - t0;
        if dt <= 1e-15 {
            continue;
        }
        // Sample just inside the endpoints to handle step discontinuities cleanly.
        let eps = (dt * 1e-9).min(1e-12);
        let sample = |t: f64| -> Vec3 {
            [0, 1, 2].map(|axis| grads[axis].map_or(0.0, |g| eval_waveform(&seq.gradients[g], t)))
        };
        let g0 = sample(t0 + eps);
        let g1 = sample(t1 - eps);
        let b0 = match b0_wave {
            None => (0.0, 0.0),
            Some(bw) => (eval_waveform(bw, t0 + eps), eval_waveform(bw, t1 - eps)),
        };
        segs.push(GradSeg { dt, g0, g1, b0 });
    }
    segs
}

pub(super) enum StepOp {
    /// Free evolution with relaxation, exchange, diffusion, flow, and gradient.
    Free(Vec<GradSeg>),
    /// Gradient shift, diffusion, and flow only (used for the gradient under an RF pulse so
    /// relaxation and exchange inside `T_RF` are not counted twice).
    GradOnly(Vec<GradSeg>),
    /// Canonical RF pulse `index`, rotated by `phase` (rad).
    Pulse { index: usize, phase: f64 },
    /// Readout index into `Program::readouts`.
    Read(usize),
}

pub(super) struct Timeline {
    pub(super) ops: Vec<StepOp>,
    /// Parts of a pulse that can go together.
    pub(super) trains: Vec<train::Train>,
    pub(super) rf: Vec<Stretch>,
    pub(super) voxel: Vec3,
    /// Every pulse under a gradient was cut finely enough to follow its slice profile.
    pub(super) resolved: bool,
    /// Strong pulses in stationary water fit the finer T2' time grid.
    pub(super) resolved_t2_prime: bool,
    /// Largest error of a strong pulse that stays whole, see `Stretch::whole_error`.
    pub(super) whole_error: f64,
}

/// This approximation applies the spatial and T2' evolution on either side of
/// a single effective rotation. Derive its time from the sampled envelope:
/// a centre supplied for echo selection must never tune relaxation. The
/// centroid of |B1| is the midpoint for blocks and symmetric envelopes.
pub(super) fn envelope_center(rf: &Rf) -> f64 {
    let mid = rf.duration() / 2.0;
    let (mut moment, mut weight) = (0.0, 0.0);
    for (i, &(x, y)) in rf.b1.iter().enumerate() {
        let w = x.hypot(y);
        weight += w;
        moment += w * ((i as f64 + 0.5) * rf.dt - mid);
    }
    if weight > 0.0 { mid + moment / weight } else { mid }
}

/// Largest angle, in radians, by which cutting a pulse under a gradient may turn a spin wrongly.
const CUT_ERROR: f64 = 1e-3;
/// The same for `cut_selective`, which works the error out instead of bounding it. Above one radian
/// it is a share of the flip angle.
const SELECTIVE_ERROR: f64 = 2e-4;
/// Largest phase in radians at the farthest place, as if the gradient lasted a little longer or
/// shorter during the pulse. For a refocusing pulse of 4 ms and a slice of 0.8 mm it is 0.5 us.
const GRADIENT_ERROR: f64 = 0.01;
/// Largest decay by T2', as an exponent, between two neighbouring parts of a pulse.
const FADE: f64 = 0.025;
/// A pulse during which T2' decays less than this, as an exponent, stays whole.
const SHORT: f64 = 0.01;
/// Above this angle in radians the coarse grid can be worse than leaving the pulse whole.
const MOST_TURN: f64 = 1.5 * PI;
/// Limits for the finer grid, set with strong pulses.
pub(super) const STRONG_TIME: f64 = 20e-6;
pub(super) const STRONG_ANGLE: f64 = 0.15;
/// A pulse that needs more parts than this is not resolved, and the outcome carries a warning.
pub(super) const MOST_PARTS: usize = 2048;

/// The spectra of the pulses of a sequence so far, with their envelope and carrier.
#[derive(Default)]
pub(super) struct KnownBands(Vec<(Rf, f64, Arc<mt::Bands>, DipolarSpectra)>);

/// Per bound pool with dipolar order the power spectrum of a pulse, as (Hz, share of the energy).
pub(super) type DipolarSpectra = Arc<Vec<Option<Vec<(f64, f64)>>>>;

/// A stretch of a pulse with the frequency of each sample. That comes from the whole pulse,
/// because a stretch of one sample no longer shows how its phase ran.
pub(super) struct Stretch {
    /// RF envelope in the frame rotating at the event's carrier.
    pub(super) rf: Rf,
    /// Instantaneous frequencies in the frame of the file, for Super-Lorentz absorption.
    pub(super) freq: Vec<f64>,
    pub(super) carrier: f64,
    /// The carrier turns the water between the parts of a cut pulse and not during them, like the
    /// gradient. In the slice the two then cancel, wherever it lies. See `cut_selective`.
    pub(super) between: bool,
    /// How long before a cut the pulse still shapes the transverse magnetisation of bound pools
    /// that follow the Bloch equations, in seconds. Zero without such a pool.
    pub(super) memory: f64,
    /// What the pulse did during that time, in the same frame. Empty at the start of the pulse.
    pub(super) lead: Rf,
    /// The power spectrum of the whole pulse, for a Super-Lorentz pool.
    pub(super) bands: Option<Arc<mt::Bands>>,
    /// The spectrum of the whole pulse for the dipolar order: a piece of ten microseconds covers
    /// 100 kHz by itself and says nothing about the side on which the pulse irradiates.
    pub(super) dipolar: Option<DipolarSpectra>,
    /// Optional per-sample extra uniform B0 offset (Hz, Pulseq +B0 sign) from B0 eddy currents
    /// or concomitant fields.
    pub(super) b0_eddy: Option<Vec<f64>>,
}

impl Stretch {
    pub(super) fn whole(rf: &Rf, carrier: f64) -> Self {
        if carrier != 0.0 && rf.b1.len() == 1 {
            // Single-sample off-resonance block pulse already stored in its carrier frame.
            return Self::alone(rf.clone(), vec![carrier], carrier);
        }
        let freq = rf.instantaneous_freq();
        let mut envelope = rf.clone();
        if carrier != 0.0 {
            for (i, sample) in envelope.b1.iter_mut().enumerate() {
                let t = (i as f64 + 0.5) * rf.dt;
                let (s, c) = (2.0 * PI * carrier * t).sin_cos();
                let (x, y) = *sample;
                *sample = (x * c + y * s, y * c - x * s);
            }
        }
        // A block pulse away from the centre frequency stands still in its own frame. The file
        // samples it for the carrier only, so one long sample is the same pulse.
        if carrier != 0.0
            && let Some(&first) = envelope.b1.first()
            && envelope
                .b1
                .iter()
                .all(|b| (b.0 - first.0).hypot(b.1 - first.1) <= 1e-9 * first.0.hypot(first.1))
        {
            let block = Rf { dt: rf.duration(), b1: vec![first] };
            return Self::alone(block, vec![carrier], carrier);
        }
        Self::alone(envelope, freq, carrier)
    }

    pub(super) fn alone(rf: Rf, freq: Vec<f64>, carrier: f64) -> Self {
        let lead = Rf { dt: rf.dt, b1: vec![] };
        Self {
            rf,
            freq,
            carrier,
            between: false,
            memory: 0.0,
            lead,
            bands: None,
            dipolar: None,
            b0_eddy: None,
        }
    }

    /// Attaches a block-local time-varying B0 offset waveform (Hz, Pulseq +B0 sign) to the pulse,
    /// subdividing long constant samples if needed so rapid B0 transients are resolved.
    fn with_b0_offset(mut self, b0_wave: Option<&Waveform>, delay: f64) -> Self {
        let Some(w) = b0_wave else { return self };
        const FINE_B0_DT: f64 = 10e-6;
        if self.rf.dt > FINE_B0_DT && !self.rf.b1.is_empty() {
            let parts = (self.rf.dt / FINE_B0_DT).ceil().min(2048.0) as usize;
            if parts > 1 {
                let new_dt = self.rf.dt / parts as f64;
                self.rf = Rf {
                    dt: new_dt,
                    b1: self.rf.b1.iter().flat_map(|&b| std::iter::repeat_n(b, parts)).collect(),
                };
                self.freq = self.freq.iter().flat_map(|&f| std::iter::repeat_n(f, parts)).collect();
            }
        }
        let n = self.rf.b1.len();
        let dt = self.rf.dt;
        let vals: Vec<f64> = (0..n)
            .map(|i| {
                let a = delay + i as f64 * dt;
                vlab_hardware::girf::b0_integral_cycles(w, a, a + dt) / dt
            })
            .collect();
        if vals.iter().any(|v| v.abs() > 1e-12) {
            self.b0_eddy = Some(vals);
        }
        self
    }

    /// Prepares the pulse for the bound pools of a model, before it is cut. Equal pulses share
    /// what is in `known`.
    pub(super) fn for_bound(mut self, model: &VoxelModel, known: &mut KnownBands) -> Self {
        let mut shortest = f64::INFINITY;
        for pool in &model.bound {
            match pool.lineshape {
                Lineshape::Lorentz => self.memory = self.memory.max(8.0 * pool.t2),
                Lineshape::SuperLorentz | Lineshape::GeneralizedBloch => {
                    shortest = shortest.min(pool.t2)
                }
            }
        }
        if shortest.is_finite() && !self.rf.b1.is_empty() {
            // The spectrum does not depend on the phase of the pulse as a whole.
            let (rf, _, peak) = self.rf.canonicalize();
            let found = (known.0.iter()).find(|(other, carrier, ..)| {
                *carrier == self.carrier && other.approx_eq(&rf, peak)
            });
            let (bands, dipolar) = match found {
                Some((_, _, bands, dipolar)) => (bands.clone(), dipolar.clone()),
                None => {
                    let bands =
                        Arc::new(mt::Bands::new(&self.rf, self.carrier, &self.freq, shortest));
                    let pulse: Vec<_> =
                        self.rf.b1.iter().map(|&(x, y)| (x, y, self.rf.dt)).collect();
                    let spectra = model.bound.iter().map(|pool| {
                        let follows =
                            pool.dipolar.is_some() && pool.lineshape != Lineshape::Lorentz;
                        follows.then(|| mt::power_spectrum(&pulse, pool.t2))
                    });
                    let dipolar: DipolarSpectra = Arc::new(spectra.collect());
                    known.0.push((rf, self.carrier, bands.clone(), dipolar.clone()));
                    (bands, dipolar)
                }
            };
            (self.bands, self.dipolar) = (Some(bands), Some(dipolar));
        }
        self
    }

    /// The samples just before `start`, counted in steps of `dt`, each sample `divide` steps long.
    fn lead(&self, start: usize, divide: usize, dt: f64) -> Rf {
        let first = start.saturating_sub((self.memory / dt).ceil() as usize);
        Rf { dt, b1: (first..start).map(|i| self.rf.b1[i / divide]).collect() }
    }

    pub(super) fn same(&self, other: &Stretch, peak: f64) -> bool {
        let same_eddy = match (&self.b0_eddy, &other.b0_eddy) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-9)
            }
            _ => false,
        };
        // A piece saturates bound pools by the spectrum of the pulse that it was cut from.
        let same_bands = match (&self.bands, &other.bands) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        same_eddy
            && same_bands
            && self.carrier == other.carrier
            && self.between == other.between
            && self.rf.approx_eq(&other.rf, peak)
            && self.lead.approx_eq(&other.lead, peak)
            && self.freq.iter().zip(&other.freq).all(|(a, b)| (a - b).abs() <= 1e-6)
    }

    fn strong(&self, scale: f64) -> bool {
        let sum = self.rf.b1.iter().map(|&(x, y)| x.hypot(y)).sum::<f64>();
        GAMMA * scale * self.rf.dt * sum > MOST_TURN
    }

    /// Error of `M / M0`, averaged over the T2' line, if the pulse turns the whole line as it turns
    /// its centre, with the dephasing before and after the middle of its envelope. It is that of a
    /// pulse on equilibrium, without relaxation.
    fn whole_error(&self, scale: f64, r2_prime: f64) -> f64 {
        /// Steps in which to play the pulse for this estimate.
        const STEPS: usize = 512;
        let size = self.rf.b1.len().div_ceil(STEPS);
        let turned = |mut m: Vec3, line: f64| {
            for samples in self.rf.b1.chunks(size) {
                let share = scale / samples.len() as f64;
                let b1 = samples.iter().fold((0.0, 0.0), |s, b| (s.0 + b.0, s.1 + b.1));
                let rate = 2.0 * PI * self.carrier + line;
                let dt = samples.len() as f64 * self.rf.dt;
                m = vlab_primitives::bloch::rotate(m, (share * b1.0, share * b1.1), rate, dt);
            }
            m
        };
        let middle = envelope_center(&self.rf);
        let wait = |m, line, t| vlab_primitives::bloch::rotate(m, (0.0, 0.0), line, t);
        let columns = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|m| turned(m, 0.0));
        let mut gap = [0.0; 3];
        for (u, weight) in vlab_solvers::pdg::line_nodes() {
            let line = u * r2_prime;
            let up = [0.0, 0.0, 1.0];
            let exact = turned(up, line);
            let m = wait(up, line, middle);
            let m = [0, 1, 2].map(|a| (0..3).map(|c| columns[c][a] * m[c]).sum::<f64>());
            let whole = wait(m, line, self.rf.duration() - middle);
            for a in 0..3 {
                gap[a] += weight * (whole[a] - exact[a]);
            }
        }
        gap.iter().map(|g| g * g).sum::<f64>().sqrt()
    }

    /// Keep each piece short in both time and angle, even at peak amplitude.
    /// Only split samples when a single sample itself exceeds a limit.
    pub(super) fn cut_strong(self, scale: f64) -> (Vec<Self>, bool) {
        let peak = self.rf.b1.iter().map(|&(x, y)| x.hypot(y)).fold(0.0, f64::max);
        let rate = (1.0 / STRONG_TIME).max(GAMMA * scale * peak / STRONG_ANGLE);
        let parts = (self.rf.duration() * rate).ceil().max(1.0);
        self.split(parts)
    }

    pub(super) fn split(self, parts: f64) -> (Vec<Self>, bool) {
        if parts == 1.0 || parts > MOST_PARTS as f64 {
            return (vec![self], parts == 1.0);
        }
        let rf = &self.rf;
        let divide = (parts / rf.b1.len() as f64).ceil().max(1.0) as usize;
        let count = rf.b1.len() * divide;
        self.split_every(divide, (count / parts as usize).max(1))
    }

    /// Parts of `size` steps, with every sample `divide` steps long.
    pub(super) fn split_every(self, divide: usize, size: usize) -> (Vec<Self>, bool) {
        let rf = &self.rf;
        let count = rf.b1.len() * divide;
        // Rounding down to whole samples can require more parts than requested.
        if count.div_ceil(size) > MOST_PARTS {
            return (vec![self], false);
        }
        let dt = rf.dt / divide as f64;
        let mut pieces = Vec::with_capacity(count.div_ceil(size));
        for start in (0..count).step_by(size) {
            let samples = start..(start + size).min(count);
            let b1 = samples.clone().map(|i| rf.b1[i / divide]).collect();
            let freq = samples.clone().map(|i| self.freq[i / divide]).collect();
            let b0_eddy = self.b0_eddy.as_ref().map(|e| samples.map(|i| e[i / divide]).collect());
            let lead = self.lead(start, divide, dt);
            let (bands, dipolar) = (self.bands.clone(), self.dipolar.clone());
            let rf = Rf { dt, b1 };
            let (carrier, between, memory) = (self.carrier, self.between, self.memory);
            pieces.push(Self { rf, freq, carrier, between, memory, lead, bands, dipolar, b0_eddy });
        }
        (pieces, true)
    }
}

/// The parts of a pulse under a gradient. Between them the gradient moves the pathways, so that
/// together they follow the slice profile. A spin at the edge of the voxel turns by `gradient`
/// and by the pulse, each at its own rate, and halves of the gradient step on both sides of each
/// part leave an error of the third order in the step. Keep the whole pulse and flag it if the
/// gradient would require too many parts.
pub(super) fn cut_pulse(
    whole: Stretch,
    scale: f64,
    gradient: f64,
    min_parts: f64,
) -> (Vec<Stretch>, bool) {
    let rf = &whole.rf;
    let peak = rf.b1.iter().map(|&(x, y)| x.hypot(y)).fold(0.0, f64::max);
    let (nutation, time) = (GAMMA * peak * scale, rf.duration());
    let rate_max = gradient + 2.0 * PI * whole.carrier.abs();
    let bend = time * nutation * gradient * nutation.max(rate_max);
    let parts = (time * (bend / (24.0 * CUT_ERROR)).sqrt()).ceil().max(min_parts);
    whole.split(parts)
}

/// Rotation of one spin, as the two numbers of a unitary 2 x 2 matrix. It stays exact for any angle.
#[derive(Clone, Copy)]
struct Turn(C64, C64);

impl Turn {
    const NONE: Self = Turn(C64::ONE, C64::ZERO);

    /// Turns by these angles about the three axes at once.
    fn about(x: f64, y: f64, z: f64) -> Self {
        let angle = (x * x + y * y + z * z).sqrt();
        let half = 0.5 * sinc(angle / (2.0 * PI));
        Turn(C64::new((angle / 2.0).cos(), -z * half), C64::new(y * half, -x * half))
    }

    fn then(self, next: Self) -> Self {
        let conj = |v: C64| C64::new(v.re, -v.im);
        Turn(
            next.0.mul(self.0).sub(conj(next.1).mul(self.1)),
            next.1.mul(self.0).add(conj(next.0).mul(self.1)),
        )
    }

    /// Whether the other lies closer than its opposite, which stands for the same rotation.
    fn nearer(self, other: Self) -> bool {
        let along = |a: C64, b: C64| a.re * b.re + a.im * b.im;
        along(self.0, other.0) + along(self.1, other.1) >= 0.0
    }

    /// Angle in radians between two rotations that lie close together.
    fn gap(self, other: Self) -> f64 {
        let (a, b) = (self.0.sub(other.0), self.1.sub(other.1));
        2.0 * a.re.hypot(a.im).hypot(b.re.hypot(b.im))
    }
}

/// Smallest `p * q` with `a / b = p / q`, or a large number if there is no such simple ratio.
fn unlike(a: f64, b: f64) -> u64 {
    const MOST: u64 = 12;
    (1..=MOST)
        .flat_map(|p| (1..=MOST).map(move |q| (p, q)))
        .filter(|&(p, q)| (a * q as f64 - b * p as f64).abs() < 1e-9 * a * q as f64)
        .map(|(p, q)| p * q)
        .min()
        .unwrap_or(2 * MOST * MOST)
}

/// As `cut_pulse`, for the voxels at a row of places, with a constant gradient along that row. The
/// bound there takes the full pulse at the farthest place, while a pulse that selects a slice has
/// hardly any power at that frequency. Here the turn of a spin is worked out at places all along
/// the row: with pulse and gradient together, and with the parts between steps of the gradient.
/// The carrier can turn the water during the parts or between them, whichever needs fewer parts.
/// Between them a slice needs as many parts away from the isocentre as in it.
///
/// Part of the difference is a phase that grows in proportion to the place, as if the gradient
/// had been on for a slightly different time. At a large flip angle it is by far the largest part,
/// and it hardly touches the signal. It has its own limit, `GRADIENT_ERROR`.
///
/// `earlier` are the different steps of the gradient in the pulses so far, at the farthest place.
pub(super) fn cut_selective(
    mut whole: Stretch,
    scale: f64,
    gradient: f64,
    min_parts: f64,
    earlier: &mut Vec<f64>,
) -> (Vec<Stretch>, bool) {
    let (n, dt) = (whole.rf.b1.len(), whole.rf.dt);
    if !(2..=1 << 14).contains(&n) {
        return cut_pulse(whole, scale, gradient, min_parts);
    }
    let turns: Vec<(f64, f64)> = {
        let unit = GAMMA * scale * dt;
        whole.rf.b1.iter().map(|&(x, y)| (unit * x, unit * y)).collect()
    };
    let (x, y) = turns.iter().fold((0.0, 0.0), |sum, b| (sum.0 + b.0, sum.1 + b.1));
    let most = SELECTIVE_ERROR * x.hypot(y).max(1.0);
    let wc = 2.0 * PI * whole.carrier;
    // Half a radian over the pulse between two places: the turn is smooth on that scale.
    let steps = (2.0 * gradient * whole.rf.duration()).ceil().max(8.0) as i64;
    let exact: Vec<(f64, Turn)> = (-steps..=steps)
        .map(|i| {
            let rate = gradient * i as f64 / steps as f64;
            let turn = turns
                .iter()
                .fold(Turn::NONE, |turn, &(x, y)| turn.then(Turn::about(x, y, (rate + wc) * dt)));
            (rate, turn)
        })
        .collect();
    let fits = |size: usize, between: bool| {
        let (during, apart) = if between { (0.0, wc) } else { (wc, 0.0) };
        let parts: Vec<(f64, Turn)> = turns
            .chunks(size)
            .map(|part| {
                let turn = part
                    .iter()
                    .fold(Turn::NONE, |t, &(x, y)| t.then(Turn::about(x, y, during * dt)));
                (part.len() as f64 * dt / 2.0, turn)
            })
            .collect();
        let cut: Vec<Turn> = exact
            .iter()
            .map(|&(rate, exact)| {
                let turn = parts.iter().fold(Turn::NONE, |turn, &(half, part)| {
                    let free = Turn::about(0.0, 0.0, (rate + apart) * half);
                    turn.then(free).then(part).then(free)
                });
                if turn.nearer(exact) { turn } else { Turn(turn.0.scale(-1.0), turn.1.scale(-1.0)) }
            })
            .collect();
        // Time that the gradient seems to have been on too briefly, by least squares. With the
        // carrier between the parts that goes for both.
        let (mut late, mut weight) = (0.0, 0.0);
        for (&(rate, Turn(a, _)), Turn(b, _)) in exact.iter().zip(&cut) {
            let rate = rate + apart;
            late -= 2.0 * rate * (a.im * b.re - a.re * b.im);
            weight += rate * rate * (b.re * b.re + b.im * b.im);
        }
        let late = if weight > 0.0 { late / weight } else { 0.0 };
        n.div_ceil(size) as f64 >= min_parts
            && (late * (gradient + apart.abs())).abs() <= GRADIENT_ERROR
            && exact.iter().zip(&cut).all(|(&(rate, exact), cut)| {
                let edge = Turn::about(0.0, 0.0, (rate + apart) * late / 2.0);
                edge.then(*cut).then(edge).gap(exact) <= most
            })
    };
    // From fine to coarse, so that a chance agreement of a few long parts does not count.
    let largest = |between: bool| {
        let mut size = 1;
        if !fits(size, between) {
            return 0;
        }
        while size < n {
            let next = (size + size.div_ceil(4)).min(n);
            if !fits(next, between) {
                break;
            }
            size = next;
        }
        size
    };
    let (during, between) = (largest(false), if wc == 0.0 { 0 } else { largest(true) });
    whole.between = between > during;
    let size = during.max(between);
    if size == 0 {
        return cut_pulse(whole, scale, gradient, min_parts);
    }
    // Parts of equal length keep the pathways on one raster. Samples may be divided for that. If the
    // steps of two pulses have a simple ratio, the pathways of the one meet those of the other.
    let least = n.div_ceil(size);
    let equal = |k: usize| (1..=4).find(|d| n * d % k == 0).map(|d| (k, d, n * d / k));
    let step = |k: usize| gradient * whole.rf.duration() / k as f64;
    let best = (least..=least + least / 4)
        .filter_map(equal)
        .min_by_key(|&(k, ..)| earlier.iter().map(|&other| unlike(step(k), other)).sum::<u64>());
    let (divide, size) = best.map_or((1, size), |(k, divide, size)| {
        if !earlier.iter().any(|&other| unlike(step(k), other) == 1) {
            earlier.push(step(k));
        }
        (divide, size)
    });
    whole.split_every(divide, size)
}

/// The parts of a pulse during which T2' matters, each with its time from the middle of the pulse.
/// Those times are whole multiples of `step`. All pulses share the step, so the dephasing times
/// that they add coincide again and the number of pathways stays limited. At every frequency the
/// parts together remain a proper rotation. `None` if the pulse can stay whole.
pub(super) fn cut_for_t2_prime(
    whole: &Stretch,
    scale: f64,
    r2_prime: f64,
    step: f64,
) -> Option<Vec<(f64, Stretch)>> {
    let rf = &whole.rf;
    let half = rf.duration() / 2.0;
    let most = (half / step - 1e-9).floor();
    // Wide and narrow parts alternate, so that the middle of each one falls on a multiple of the
    // step and the outer ones end with the pulse. The middle part is this wide.
    let odd = most % 2.0 == 1.0;
    let middle = 2.0 * if odd { (most + 1.0) * step - half } else { half - most * step };
    if rf.duration() * r2_prime < SHORT
        || most < 1.0
        || whole.strong(scale)
        || 2.0 * most > MOST_PARTS as f64
    {
        return None;
    }
    // A sample goes to the nearest part as a whole, so a long one is divided first.
    let divide = (16.0 * rf.dt / step).ceil().max(1.0) as usize;
    let dt = rf.dt / divide as f64;
    let mut parts: Vec<(f64, Stretch)> = Vec::new();
    for i in 0..rf.b1.len() * divide {
        let time = (i as f64 + 0.5) * dt - half;
        // Parts at even multiples are as wide as the middle one, the others fill the gaps.
        let even = (time / (2.0 * step)).round() * 2.0;
        let place = if (time - even * step).abs() <= middle / 2.0 {
            even
        } else {
            even + (time - even * step).signum()
        };
        let place = place.clamp(-most, most) * step;
        if parts.last().is_none_or(|(last, _)| *last != place) {
            parts.push((
                place,
                Stretch {
                    lead: whole.lead(i, divide, dt),
                    memory: whole.memory,
                    bands: whole.bands.clone(),
                    dipolar: whole.dipolar.clone(),
                    b0_eddy: whole.b0_eddy.as_ref().map(|_| Vec::new()),
                    ..Stretch::alone(Rf { dt, b1: vec![] }, vec![], whole.carrier)
                },
            ));
        }
        let (_, part) = parts.last_mut().expect("just added");
        part.rf.b1.push(rf.b1[i / divide]);
        part.freq.push(whole.freq[i / divide]);
        if let (Some(dst), Some(src)) = (&mut part.b0_eddy, &whole.b0_eddy) {
            dst.push(src[i / divide]);
        }
    }
    Some(parts)
}

/// Makes one free step of those that follow each other. Every block adds its own, while the pathways
/// only have to be put in order before the next pulse or readout.
fn join(ops: Vec<StepOp>) -> Vec<StepOp> {
    let mut out: Vec<StepOp> = Vec::with_capacity(ops.len());
    for op in ops {
        match (out.last_mut(), op) {
            (Some(StepOp::Free(before)), StepOp::Free(more)) => before.extend(more),
            (_, op) => out.push(op),
        }
    }
    out
}

impl Timeline {
    pub(super) fn new(
        seq: &Sequence,
        program: &Program,
        scale: f64,
        model: &VoxelModel,
        places: &[Vec3],
    ) -> Result<Self, Error> {
        let voxel = seq.definition_vec3("VoxelSize")?.ok_or_else(|| {
            Kind::Refused.error("definition VoxelSize is missing: the size of a voxel in metres")
        })?;

        // Farthest that a spin of any voxel lies from the isocentre along each axis.
        let far = |a: usize| places.iter().map(|p| p[a].abs()).fold(0.0, f64::max);
        let reach = [0, 1, 2].map(|a| voxel[a] / 2.0 + far(a));

        let mut ops = Vec::new();
        let mut rf_bank: Vec<Stretch> = Vec::new();
        let mut known_bands = KnownBands::default();
        let mut read_idx = 0usize;
        let mut start = 0.0;
        let mut resolved = true;
        let mut resolved_t2_prime = true;
        let mut whole_error = 0.0_f64;
        let mut known_errors: HashMap<usize, f64> = HashMap::new();
        let mut cut_steps = Vec::new();
        let mut after_strong = false;
        let r2_prime = model.water.iter().map(WaterPool::r2_prime).fold(0.0, f64::max);
        let diffusive_rf = !seq.gradients.is_empty() && model.refine_diffusive_rf();
        // All waters share the same static frequency shift even as they exchange.
        // Unused entries in the Pulseq gradient library do not affect the fields.
        let refine_strong = r2_prime > 0.0
            && model.water.len() > 1
            && model.bound.is_empty()
            && model.water.iter().all(|w| {
                w.inflow_rate == 0.0 && (w.r2_prime() - r2_prime).abs() <= 1e-12 * r2_prime
            })
            && seq.blocks.iter().all(|b| b.gradients == [None; 3]);
        // In whole microseconds, as the keys of the pathways count time.
        let step = (FADE / r2_prime * 1e6).floor().max(1.0) * 1e-6;

        for (block_idx, block) in seq.blocks.iter().enumerate() {
            let pulse = block.rf.map(|i| {
                let from = seq.rf[i].delay;
                (i, from, from + seq.rf[i].rf.duration())
            });
            let mut now = 0.0;

            for pass in 0..2 {
                if let Some(adc) = block.adc.map(|i| &seq.adc[i]) {
                    let end = adc.delay + adc.samples as f64 * adc.dwell;
                    let before = pulse.is_some_and(|(_, from, _)| end <= from + 1e-9);
                    if before == (pass == 0) {
                        let t =
                            (program.readouts[read_idx].time - start).clamp(now, block.duration);
                        let segs = grad_segments(seq, block_idx, block.gradients, now, t);
                        if !segs.is_empty() {
                            ops.push(StepOp::Free(segs));
                        }
                        now = t;
                        ops.push(StepOp::Read(read_idx));
                        read_idx += 1;
                    }
                }
                let Some((event, from, to)) = pulse.filter(|_| pass == 0) else { continue };
                let pre = grad_segments(seq, block_idx, block.gradients, now, from);
                if !pre.is_empty() {
                    ops.push(StepOp::Free(pre));
                }
                let e = &seq.rf[event];
                let under = grad_segments(seq, block_idx, block.gradients, from, to);
                let edge = |g: &Vec3| GAMMA * (0..3).map(|a| g[a].abs() * reach[a]).sum::<f64>();
                let gradient =
                    under.iter().map(|g| edge(&g.g0).max(edge(&g.g1))).fold(0.0, f64::max);
                // A gradient before a pulse can leave a nonzero wavevector.
                // Diffusion at that wavevector and exchange do not commute,
                // even if the gradient itself is off throughout the pulse.
                let min_parts = if diffusive_rf {
                    (e.rf.duration() / EXCHANGE_STEP).ceil().max(1.0)
                } else {
                    1.0
                };
                if min_parts > MOST_PARTS as f64 {
                    return Err(
                        Kind::Refused.error("too many RF steps for diffusion with exchange")
                    );
                }
                let whole = Stretch::whole(&e.rf, e.freq)
                    .with_b0_offset(seq.b0_offset(block_idx), from)
                    .for_bound(model, &mut known_bands);
                // A short probe can convert stored magnetisation from the
                // strong pulse back into a transverse signal. Resolve that
                // rotation too, even if the probe alone has little T2' loss.
                let short = whole.rf.duration() * r2_prime < SHORT;
                let fine = refine_strong && if short { after_strong } else { whole.strong(scale) };
                let (faded, parts) = if fine {
                    let (parts, enough) = whole.cut_strong(scale);
                    after_strong |= enough;
                    resolved_t2_prime &= enough;
                    (None, parts)
                } else {
                    let faded = cut_for_t2_prime(&whole, scale, r2_prime, step);
                    let steady = under.iter().all(|g| g.g0 == g.g1 && g.g0 == under[0].g0)
                        && (0..3).filter(|&a| under.iter().any(|g| g.g0[a] != 0.0)).count() == 1;
                    let selects = !places.is_empty() && steady;
                    let error = if whole.strong(scale) && !short {
                        *known_errors
                            .entry(event)
                            .or_insert_with(|| whole.whole_error(scale, r2_prime))
                    } else {
                        0.0
                    };
                    let (parts, enough) = if selects {
                        cut_selective(whole, scale, gradient, min_parts, &mut cut_steps)
                    } else {
                        cut_pulse(whole, scale, gradient, min_parts)
                    };
                    if parts.len() == 1 {
                        whole_error = whole_error.max(error);
                    }
                    resolved &= enough;
                    (faded, parts)
                };
                let parts = match faded {
                    Some(faded) if faded.len() > parts.len() => {
                        let middle = (from + to) / 2.0;
                        faded.into_iter().map(|(place, part)| (middle + place, part)).collect()
                    }
                    _ => {
                        let alone = parts.len() == 1;
                        let mut begin = from;
                        let place = |part: Stretch| {
                            let time = part.rf.duration();
                            let own = if alone { envelope_center(&part.rf) } else { time / 2.0 };
                            begin += time;
                            (begin - time + own, part)
                        };
                        parts.into_iter().map(place).collect::<Vec<_>>()
                    }
                };
                // The gradient acts, and T2' passes, from one part to the next.
                let mut at = from;
                let mut elapsed = 0.0;
                for (middle, part) in parts {
                    let before = grad_segments(seq, block_idx, block.gradients, at, middle);
                    if !before.is_empty() {
                        ops.push(StepOp::GradOnly(before));
                    }
                    let (canonical, phase, peak) = part.rf.canonicalize();
                    let (s, c) = phase.sin_cos();
                    // Start each part in its own carrier frame. Use elapsed RF time,
                    // since the effective rotation can lie off the temporal midpoint.
                    let own = if part.between { part.rf.duration() / 2.0 } else { 0.0 };
                    let phase = phase + 2.0 * PI * part.carrier * (elapsed + own);
                    elapsed += part.rf.duration();
                    let turn = |&(x, y): &(f64, f64)| (x * c + y * s, y * c - x * s);
                    let lead = Rf { dt: part.lead.dt, b1: part.lead.b1.iter().map(turn).collect() };
                    let part = Stretch { rf: canonical, lead, ..part };
                    let known = rf_bank.iter().position(|r| r.same(&part, peak));
                    let index = known.unwrap_or_else(|| {
                        rf_bank.push(part);
                        rf_bank.len() - 1
                    });
                    ops.push(StepOp::Pulse { index, phase });
                    at = middle;
                }
                let after = grad_segments(seq, block_idx, block.gradients, at, to);
                if !after.is_empty() {
                    ops.push(StepOp::GradOnly(after));
                }
                now = to;
            }
            let tail = grad_segments(seq, block_idx, block.gradients, now, block.duration);
            if !tail.is_empty() {
                ops.push(StepOp::Free(tail));
            }
            start += block.duration;
        }
        // Walls take note of the wavevector after each step, for `Output::wall_reach`.
        let walls = model.water.iter().any(|w| w.restriction.is_some());
        let ops = if walls { ops } else { join(ops) };
        let trains = train::find(&ops, &voxel);
        Ok(Timeline { ops, trains, rf: rf_bank, voxel, resolved, resolved_t2_prime, whole_error })
    }
}
