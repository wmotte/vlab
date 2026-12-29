//! Every pulse of a Pulseq file in order, each with its own drive of the eight channels, on points
//! that keep their magnetisation. Single-channel files drive all channels alike.
//!
//! One point is one place with one frequency. The spread within a voxel (spoilers, T2') comes from
//! several points per voxel, so `r2star_per_s` must be zero: T2 is already in the tissue.

use super::{
    Acquisition, Complex, MAX_CHANNEL_SAMPLES, MAX_PRODUCTS, Samples, dot, finite, path::since,
    product,
};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use vlab_hardware::{
    concomitant::{Concomitant, MaxwellMoments},
    girf::{GradientModel, b0_integral_cycles},
    motion::{MotionModel, PhaseScratch},
    nonlinear::NonlinearFields,
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::{self, State};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::echo;
use vlab_pulseq::seq::{Block, Sequence, ptx};

type Channels = Vec<Complex>;
/// Pulse samples times points times integration steps, over the distinct pulses.
const MAX_WORK: usize = 1 << 33;
/// Signals of single points in one batch.
const MAX_SIGNALS: usize = 1 << 22;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Chain {
    /// One name for all points, or one per point.
    tissues: Vec<String>,
    /// Share of the voxel that every point stands for; one if left out.
    weights: Option<Vec<f64>>,
    hz_per_volt: Vec<Channels>,
    volts_per_hz: f64,
    /// Repetitions of the file before the one that is recorded.
    #[serde(default)]
    dummies: usize,
    /// Bound-pool MT absorption lineshape: `"lorentz"` (default) or `"super_lorentz"`.
    #[serde(default)]
    lineshape: Option<String>,
}

/// A pulse as it is played: the drive per step, the gradient and optional B0 eddy offset.
struct Pulse {
    drive: Vec<Channels>,
    dt: f64,
    gradient: Option<Vec<[f64; 3]>>,
    b0_eddy_hz: Option<Vec<f64>>,
}

type Key = (usize, Option<Vec<u64>>, [Option<usize>; 3], Option<usize>);

enum Event {
    /// Free precession during a time, with linear gradient moment (cycles/m),
    /// zeroth-order B0 eddy phase (cycles), quadratic Maxwell gradient integrals,
    /// and `(block_idx, t_block_start, local_a, local_b)` for exact motion/dynamic-B0 quadrature.
    Wait(f64, [f64; 3], f64, MaxwellMoments, usize, f64, f64, f64),
    /// `(pulse_index, global_pulse_start_in_cycle)`.
    Pulse(usize, f64),
    /// Phase of the receiver in radians.
    Sample(f64),
}

fn pulse(
    seq: &Sequence,
    block_idx: usize,
    block: &Block,
    drive: Vec<Channels>,
) -> Result<Pulse, Error> {
    let event = &seq.rf[block.rf.expect("block with a pulse")];
    let has_grad = block.gradients.iter().any(Option::is_some);
    let b0_wave = seq.b0_offset(block_idx);
    if !has_grad && b0_wave.is_none() {
        return Ok(Pulse { drive, dt: event.rf.dt, gradient: None, b0_eddy_hz: None });
    }
    // As for a single excitation: a long RF sample must not hide a ramp of the gradient or eddy tail.
    let raster = seq
        .definitions
        .get("GradientRasterTime")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v > 0.0)
        .ok_or_else(|| Kind::File.error("missing or invalid GradientRasterTime definition"))?;
    let parts = ((event.rf.dt / raster - 1e-10).ceil() as usize).max(1);
    let steps = drive.len().saturating_mul(parts);
    if steps > ptx::MAX_STEPS {
        return Err(Kind::Refused.error("too many gradient steps in a pTx pulse"));
    }
    let dt = event.rf.dt / parts as f64;
    let gradient = has_grad.then(|| {
        (0..steps)
            .map(|j| {
                let a = event.delay + j as f64 * dt;
                echo::moments(seq, block, a, a + dt).map(|m| m / dt)
            })
            .collect()
    });
    let b0_eddy_hz = b0_wave.and_then(|w| {
        let vals: Vec<f64> = (0..steps)
            .map(|j| {
                let a = event.delay + j as f64 * dt;
                b0_integral_cycles(w, a, a + dt) / dt
            })
            .collect();
        vals.iter().any(|v| v.abs() > 1e-12).then_some(vals)
    });
    let drive = drive.into_iter().flat_map(|d| std::iter::repeat_n(d, parts)).collect();
    Ok(Pulse { drive, dt, gradient, b0_eddy_hz })
}

/// Events in order, the distinct pulses, the moment of every sample, and nominal k-space trajectory.
type Program = (Vec<Event>, Vec<Pulse>, Vec<f64>, Vec<[f64; 3]>);

/// The file as a row of events, with every distinct pulse once.
fn events(d: &ptx::Drives, use_concomitant: bool, gamma_ratio: f64) -> Result<Program, Error> {
    let seq = &d.sequence;
    let (mut row, mut pulses, mut times, mut k_per_m) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut known: HashMap<Key, usize> = HashMap::new();
    let mut start = 0.0;
    let mut k_cur = [0.0_f64; 3];
    for (n, block) in seq.blocks.iter().enumerate() {
        let mut at = 0.0;
        let b0_wave = seq.b0_offset(n);
        let mut mw_integ = use_concomitant
            .then(|| Concomitant::block_integrator(seq, block, MaxwellMoments::default()));
        let mut prev_mw = MaxwellMoments::default();
        let mut take_mw = |target: f64| -> MaxwellMoments {
            let Some(integ) = mw_integ.as_mut() else {
                return MaxwellMoments::default();
            };
            let next = integ.advance_to(target);
            let delta = since(next, prev_mw);
            prev_mw = next;
            delta
        };
        if let Some(i) = block.rf {
            if block.adc.is_some() {
                return Err(Kind::Refused.error("a pulse during a readout"));
            }
            let event = &seq.rf[i];
            let bits = d.weights[n].as_ref().map(|w| {
                w.iter().flat_map(|c| [c[0].to_bits(), c[1].to_bits()]).collect::<Vec<u64>>()
            });
            let key = (i, bits, block.gradients, b0_wave.is_some().then_some(n));
            let index = match known.get(&key) {
                Some(&index) => index,
                None => {
                    let drive = match (d.dynamic.get(&i), d.weights[n].as_ref()) {
                        (Some(own), None) => own.clone(),
                        (None, weights) => {
                            let gamma_x = GAMMA_HZ_PER_T * gamma_ratio;
                            let default_w = vec![[1.0, 0.0]; d.channels.max(1)];
                            let w = weights.map_or(default_w.as_slice(), Vec::as_slice);
                            let one = |&(x, y): &(f64, f64)| -> Channels {
                                w.iter().map(|&w| product([x * gamma_x, y * gamma_x], w)).collect()
                            };
                            event.rf.b1.iter().map(one).collect()
                        }
                        _ => return Err(Kind::File.error("both waveforms and a shim")),
                    };
                    pulses.push(pulse(seq, n, block, drive)?);
                    known.insert(key, pulses.len() - 1);
                    pulses.len() - 1
                }
            };
            let length = pulses[index].drive.len() as f64 * pulses[index].dt;
            let b0_c = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, 0.0, event.delay));
            let mw = take_mw(event.delay);
            let m_pre = echo::moments(seq, block, 0.0, event.delay).map(|v| v * gamma_ratio);
            for a in 0..3 {
                k_cur[a] += m_pre[a];
            }
            row.push(Event::Wait(event.delay, m_pre, b0_c, mw, n, start, 0.0, event.delay));
            row.push(Event::Pulse(index, start + event.delay));
            match event.use_ {
                vlab_pulseq::seq::RfUse::Excitation => k_cur = [0.0; 3],
                vlab_pulseq::seq::RfUse::Refocusing => k_cur = k_cur.map(|v| -v),
                _ => {}
            }
            at = event.delay + length;
            let _ = take_mw(at);
        }
        if let Some(i) = block.adc {
            let adc = &seq.adc[i];
            if adc.samples > MAX_CHANNEL_SAMPLES - times.len() {
                return Err(Kind::Refused.error("too many samples"));
            }
            let mut before = [0.0; 3];
            for (sample_k, (time, moment)) in
                echo::samples(seq, block, adc, 0.0).into_iter().enumerate()
            {
                let step = std::array::from_fn(|j| (moment[j] - before[j]) * gamma_ratio);
                for a in 0..3 {
                    k_cur[a] += step[a];
                }
                let b0_c = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, at, time));
                let mw = take_mw(time);
                row.push(Event::Wait(time - at, step, b0_c, mw, n, start, at, time));
                row.push(Event::Sample(seq.adc_sample_phase(i, sample_k, time)));
                times.push(start + time);
                k_per_m.push(k_cur);
                (at, before) = (time, moment);
            }
        }
        let b0_c = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, at, block.duration));
        let mw = take_mw(block.duration);
        let m_tail = echo::moments(seq, block, at, block.duration).map(|v| v * gamma_ratio);
        for a in 0..3 {
            k_cur[a] += m_tail[a];
        }
        row.push(Event::Wait(block.duration - at, m_tail, b0_c, mw, n, start, at, block.duration));
        start += block.duration;
    }
    if times.is_empty() || pulses.is_empty() {
        return Err(Kind::Refused.error("expected pulses and ADC samples"));
    }
    Ok((row, pulses, times, k_per_m))
}

struct PulseFieldCtx<'a> {
    concomitant: Option<Concomitant>,
    nonlinear: Option<&'a NonlinearFields>,
    motion: Option<&'a MotionModel>,
    t_pulse_global: f64,
    /// Start of the pulse within its repetition, the clock of the dynamic B0 waveforms.
    t_pulse_cycle: f64,
    gamma_ratio: f64,
    lineshape: mt::Lineshape,
}

impl Chain {
    /// Single-channel files drive all channels of the chain alike.
    fn set_channels(&self, drives: &mut ptx::Drives) -> Result<(), Error> {
        if drives.channels <= 1 {
            drives.channels = self.hz_per_volt.first().map_or(0, Vec::len);
            if drives.channels == 0 {
                return Err(Kind::Usage
                    .error("sequence_chain hz_per_volt requires at least one transmit channel"));
            }
        }
        let channels = drives.channels;
        if self.hz_per_volt.iter().any(|row| row.len() != channels) {
            return Err(Kind::Usage.error(format!(
                "sequence_chain hz_per_volt channel count does not match sequence ({channels} channels)"
            )));
        }
        Ok(())
    }
}

/// The samples of every channel and the last state of every point.
type Received = (Vec<Vec<Complex>>, Vec<[f64; 6]>);

/// The gradient phase `(c, k)` per round and event for a motion that all points share, so that a
/// point at `x` gets `c + k . x`. It saves the integration for every single point.
type SharedGradient = Vec<Vec<Option<(f64, [f64; 3])>>>;

/// A whole file, ready to be played on every point.
struct Play<'a> {
    acquisition: &'a Acquisition,
    chain: &'a Chain,
    sequence: &'a Sequence,
    row: Vec<Event>,
    pulses: Vec<Pulse>,
    /// One for all points, or one per point.
    tissue: Vec<&'a Tissue>,
    concomitant: Option<Concomitant>,
    nonlinear: Option<&'a NonlinearFields>,
    gamma_ratio: f64,
    lineshape: mt::Lineshape,
    work: usize,
    rounds: usize,
    cycle_s: f64,
    /// Whether the same pulse acts differently in every repetition.
    pulses_vary: bool,
    shared_gradient: Option<SharedGradient>,
}

/// One point and what the fields are there, as far as it stays in place.
struct Point<'a> {
    i: usize,
    tissue: &'a Tissue,
    motion: Option<&'a MotionModel>,
    mapped: [f64; 3],
    static_b0: f64,
    dynamic_b0: Vec<f64>,
}

impl Play<'_> {
    fn affine_gradient(&self) -> Option<SharedGradient> {
        let mot = self.acquisition.motion.as_ref().filter(|m| !m.is_static())?;
        if self.acquisition.point_motion.is_some()
            || self.nonlinear.is_some()
            || self.rounds.saturating_mul(self.row.len()) > 1_000_000
        {
            return None;
        }
        let mut per_round = Vec::with_capacity(self.rounds);
        let mut scratch = PhaseScratch::default();
        for round in 0..self.rounds {
            let round_t = round as f64 * self.cycle_s;
            let mut phases = Vec::with_capacity(self.row.len());
            for event in &self.row {
                if let Event::Wait(dt, _, _, _, bi, t_blk, la, lb) = *event
                    && dt > 0.0
                {
                    let query = vlab_hardware::motion::PhaseQuery {
                        seq: self.sequence,
                        block: &self.sequence.blocks[bi],
                        t_block: round_t + t_blk,
                        interval: (la, lb),
                        x0: [0.0; 3],
                        nonlinear: None,
                    };
                    phases.push(Some(mot.affine_gradient_phase(&query, &mut scratch)?));
                } else {
                    phases.push(None);
                }
            }
            per_round.push(phases);
        }
        Some(per_round)
    }

    fn point(&self, i: usize) -> Point<'_> {
        let x = self.acquisition.xyz_m[i];
        let motion = (self.acquisition.point_motion.as_ref().map(|pm| &pm[i]))
            .or(self.acquisition.motion.as_ref())
            .filter(|m| !m.is_static());
        let at_rest = self.nonlinear.filter(|_| motion.is_none());
        Point {
            i,
            tissue: self.tissue[if self.tissue.len() == 1 { 0 } else { i }],
            motion,
            mapped: self.nonlinear.map_or(x, |nl| nl.phi(x)),
            static_b0: at_rest.map_or(0.0, |nl| nl.static_b0(x)),
            dynamic_b0: at_rest.map_or_else(Vec::new, |nl| nl.dynamic_b0_sensitivities(x)),
        }
    }

    /// Turns during a wait: B0, gradients, eddy currents and concomitant fields together.
    #[inline(always)]
    fn turns(
        &self,
        point: &Point<'_>,
        event: &Event,
        round_t: f64,
        shared: Option<(f64, [f64; 3])>,
        scratch: &mut PhaseScratch,
    ) -> f64 {
        let Event::Wait(dt, moment, b0_eddy_c, mw, bi, t_blk, la, lb) = *event else {
            return 0.0;
        };
        let x0 = self.acquisition.xyz_m[point.i];
        let grad_c = if let Some((c0, k0)) = shared {
            (c0 + dot(k0, x0)) * self.gamma_ratio
        } else if let Some(mot) = point.motion {
            mot.gradient_phase_cycles_with_scratch(
                &vlab_hardware::motion::PhaseQuery {
                    seq: self.sequence,
                    block: &self.sequence.blocks[bi],
                    t_block: round_t + t_blk,
                    interval: (la, lb),
                    x0,
                    nonlinear: self.nonlinear,
                },
                scratch,
            ) * self.gamma_ratio
        } else {
            dot(moment, point.mapped)
        };
        let t_mid = round_t + t_blk + 0.5 * (la + lb);
        let pos_mid = point.motion.map_or(x0, |mot| mot.position(x0, t_mid));
        let nl_b0_c = match self.nonlinear {
            None => 0.0,
            Some(nl) if point.motion.is_none() => {
                let mut acc = point.static_b0 * dt;
                for (ci, ch) in nl.dynamic_b0.iter().enumerate() {
                    if point.dynamic_b0[ci] != 0.0 {
                        acc += point.dynamic_b0[ci]
                            * b0_integral_cycles(&ch.waveform, t_blk + la, t_blk + lb);
                    }
                }
                acc
            }
            Some(nl) => nl.b0_integral_cycles(pos_mid, t_blk + la, t_blk + lb),
        };
        let mw_c =
            self.concomitant.map_or(0.0, |c| c.phase_cycles(&mw, pos_mid) * self.gamma_ratio);
        self.acquisition.b0_hz[point.i] * dt
            + grad_c
            + b0_eddy_c * self.gamma_ratio
            + nl_b0_c
            + mw_c
    }

    /// The fields during a pulse that starts at `t_pulse` in a repetition that starts at `round_t`.
    fn fields<'b>(
        &'b self,
        motion: Option<&'b MotionModel>,
        round_t: f64,
        t_pulse: f64,
    ) -> PulseFieldCtx<'b> {
        PulseFieldCtx {
            concomitant: self.concomitant,
            nonlinear: self.nonlinear,
            motion,
            t_pulse_global: round_t + t_pulse,
            t_pulse_cycle: t_pulse,
            gamma_ratio: self.gamma_ratio,
            lineshape: self.lineshape,
        }
    }

    /// The signal of one point at every sample, and the state in which it ends.
    fn follow(&self, i: usize, seen: &mut [Complex]) -> Result<[f64; 6], Error> {
        let (acquisition, chain, work) = (self.acquisition, self.chain, self.work);
        let point = self.point(i);
        let t = point.tissue;
        let maps: Option<Vec<mt::Map>> = if self.pulses_vary {
            None
        } else {
            let map = |p| acquisition.map(chain, i, t, p, work, self.fields(None, 0.0, 0.0));
            Some(self.pulses.iter().map(map).collect::<Result<_, _>>()?)
        };
        let mut s = mt::REST;
        let mut slots = seen.iter_mut();
        let mut scratch = PhaseScratch::default();
        // The relaxation per duration, which many samples share.
        let mut steps: HashMap<u64, mt::Step> = HashMap::new();
        for round in 0..self.rounds {
            let round_t = round as f64 * self.cycle_s;
            let shared = self.shared_gradient.as_ref().map(|g| &g[round]);
            for (n, event) in self.row.iter().enumerate() {
                match *event {
                    Event::Wait(dt, ..) if dt <= 0.0 => {}
                    Event::Wait(dt, ..) => {
                        let shared = shared.and_then(|r| r[n]);
                        let turns = self.turns(&point, event, round_t, shared, &mut scratch);
                        let step =
                            *steps.entry(dt.to_bits()).or_insert_with(|| t.pools.stepper(dt));
                        s = wait(&s, &step, turns);
                    }
                    Event::Pulse(j, t_pulse) => {
                        s = if let Some(maps) = &maps {
                            apply(&maps[j], &s)
                        } else {
                            let fields = self.fields(point.motion, round_t, t_pulse);
                            acquisition.propagate_state(
                                chain,
                                i,
                                t,
                                &self.pulses[j],
                                s,
                                work,
                                fields,
                            )?
                        };
                    }
                    Event::Sample(phase) if round + 1 == self.rounds => {
                        // The receiver turns with the pulses; the signal is Mx - i My.
                        let (sin, cos) = phase.sin_cos();
                        let slot = slots.next().expect("one slot per sample");
                        *slot = product([s.water[0], -s.water[1]], [cos, sin]);
                    }
                    Event::Sample(_) => {}
                }
            }
        }
        let size = t.m0 * chain.weights.as_ref().map_or(1.0, |w| w[i]);
        seen.iter_mut().flatten().for_each(|v| *v *= size);
        Ok(mt::pack(&s))
    }

    /// The `m` samples of every channel and the last state of every point.
    fn receive(&self, channels: usize, m: usize) -> Result<Received, Error> {
        let n = self.acquisition.xyz_m.len();
        // Points in batches, so that the memory does not grow with their number. They are added in
        // order, whatever the size of a batch.
        let batch = (MAX_SIGNALS / m).max(8).min(n);
        let mut signals = vec![[0.0; 2]; batch * m];
        let mut states = vec![[0.0; 6]; n];
        let mut samples = vec![vec![[0.0; 2]; channels]; m];
        for (some, first) in states.chunks_mut(batch).zip((0..n).step_by(batch)) {
            let coils = &self.acquisition.receive[first..first + some.len()];
            let signals = &mut signals[..some.len() * m];
            (some.par_iter_mut().zip(signals.par_chunks_exact_mut(m)).enumerate()).try_for_each(
                |(l, (state, seen))| {
                    *state = self.follow(first + l, seen)?;
                    Ok::<_, Error>(())
                },
            )?;
            samples.par_iter_mut().enumerate().for_each(|(j, out)| {
                for (seen, coils) in signals.chunks_exact(m).zip(coils) {
                    for (o, &c) in out.iter_mut().zip(coils) {
                        let [x, y] = product(seen[j], c);
                        o[0] += x;
                        o[1] += y;
                    }
                }
            });
        }
        if !samples.iter().flatten().all(finite) {
            return Err(Kind::Unsettled.error("nonfinite receiver signal"));
        }
        Ok((samples, states))
    }
}

/// Precession over a number of turns, with relaxation.
#[inline(always)]
fn wait(s: &State, step: &mt::Step, turns: f64) -> State {
    let (sin, cos) = (std::f64::consts::TAU * turns).sin_cos();
    let turn = |[x, y, z]: [f64; 3], sin: f64, cos: f64| [x * cos - y * sin, x * sin + y * cos, z];
    let water = turn(s.water, sin, cos);
    let mut bound = turn(s.bound, sin, cos);
    let (bs, bc) = step.bound_extra_turn;
    if bs != 0.0 || bc != 1.0 {
        bound = turn(bound, bs, bc);
    }
    step.apply(State { water, bound })
}

impl Acquisition {
    pub fn has_chain(&self) -> bool {
        self.sequence_chain.is_some()
    }

    /// Seconds from the start of the file and the signal of every ADC sample in the last
    /// repetition, with the state it ends with.
    pub fn run_chain(
        &self,
        text: &str,
        field: f64,
        tissues: &BTreeMap<String, Tissue>,
    ) -> Result<(Vec<f64>, Samples), Error> {
        self.run_chain_with_hardware(text, field, tissues, None, None)
    }

    /// Like `run_chain`, optionally applying a GIRF/eddy-current model, concomitant
    /// Maxwell magnetic fields, nonlinear gradient/B0 fields, and/or time-dependent 3D motion
    /// throughout every pulse and free-precession interval.
    pub fn run_chain_with_hardware(
        &self,
        text: &str,
        field: f64,
        tissues: &BTreeMap<String, Tissue>,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
    ) -> Result<(Vec<f64>, Samples), Error> {
        self.run_chain_with_fields(text, field, tissues, girf, concomitant, None)
    }

    pub fn run_chain_with_fields(
        &self,
        text: &str,
        field: f64,
        tissues: &BTreeMap<String, Tissue>,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
        nonlinear: Option<&NonlinearFields>,
    ) -> Result<(Vec<f64>, Samples), Error> {
        self.run_chain_for_nucleus(
            text,
            field,
            vlab_primitives::Nucleus::H1,
            tissues,
            girf,
            concomitant,
            nonlinear,
        )
    }

    /// Like `run_chain_with_fields`, for an arbitrary [`vlab_primitives::Nucleus`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_chain_for_nucleus(
        &self,
        text: &str,
        field: f64,
        nucleus: vlab_primitives::Nucleus,
        tissues: &BTreeMap<String, Tissue>,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
        nonlinear: Option<&NonlinearFields>,
    ) -> Result<(Vec<f64>, Samples), Error> {
        let chain = self.sequence_chain.as_ref().expect("a chain");
        let lineshape = match chain.lineshape.as_deref() {
            None | Some("lorentz") => mt::Lineshape::Lorentz,
            Some("super_lorentz") => mt::Lineshape::SuperLorentz,
            Some(other) => {
                return Err(Kind::Usage.error(format!(
                    "unknown sequence_chain lineshape '{other}' (expected 'lorentz' or 'super_lorentz')"
                )));
            }
        };
        let gamma_ratio = nucleus.relative_to_h1()?;
        let n = self.xyz_m.len();
        if let Some(nl) = nonlinear {
            nl.validate()?;
        }
        let channels = self.check_chain(chain)?;
        let tissue: Vec<&Tissue> = chain
            .tissues
            .iter()
            .map(|t| tissues.get(t).ok_or_else(|| Kind::Usage.error(format!("unknown tissue {t}"))))
            .collect::<Result<_, _>>()?;
        let mut drives = ptx::drives_for_nucleus(text, field, nucleus)?;
        chain.set_channels(&mut drives)?;
        if let Some(model) = girf {
            drives.sequence = model.apply(&drives.sequence)?;
        }
        let (row, pulses, times, k_per_m) = events(&drives, concomitant.is_some(), gamma_ratio)?;
        let m = times.len();
        let rounds = chain.dummies.saturating_add(1);
        if n.saturating_mul(channels) > MAX_CHANNEL_SAMPLES
            || m.saturating_mul(channels) > MAX_CHANNEL_SAMPLES
            || n.saturating_mul(m * channels) > MAX_PRODUCTS
            || n.saturating_mul(row.len()).saturating_mul(rounds) > MAX_PRODUCTS
        {
            return Err(
                Kind::Refused.error("too many point, sample, channel and event combinations")
            );
        }
        let has_motion = self.motion.as_ref().is_some_and(|m| !m.is_static())
            || self.point_motion.as_ref().is_some_and(|pm| pm.iter().any(|m| !m.is_static()));
        let steps: usize = pulses.iter().map(|p| p.drive.len()).sum();
        let mut play = Play {
            acquisition: self,
            chain,
            sequence: &drives.sequence,
            row,
            pulses,
            tissue,
            concomitant,
            nonlinear,
            gamma_ratio,
            lineshape,
            work: steps.saturating_mul(n),
            rounds,
            cycle_s: drives.sequence.duration(),
            pulses_vary: has_motion || nonlinear.is_some_and(|nl| !nl.dynamic_b0.is_empty()),
            shared_gradient: None,
        };
        play.shared_gradient = play.affine_gradient();
        let (samples, states) = play.receive(channels, m)?;
        Ok((
            times,
            Samples {
                k_per_m,
                samples,
                states: Some(states),
                shot_offsets: None,
                b0_eddy_phase_rad: None,
            },
        ))
    }

    /// Check what the file does not hold and return the number of receive channels.
    fn check_chain(&self, chain: &Chain) -> Result<usize, Error> {
        let n = self.xyz_m.len();
        if self.motion.is_some() && self.point_motion.is_some() {
            return Err(Kind::Usage.error("specify either motion or point_motion, not both"));
        }
        if let Some(m) = &self.motion {
            m.validate()?;
        }
        if let Some(pm) = &self.point_motion {
            if pm.len() != n {
                return Err(Kind::Usage.error("point_motion length must match xyz_m"));
            }
            for m in pm {
                m.validate()?;
            }
        }
        let channels = self.receive.first().map_or(0, Vec::len);
        if self.image.is_some()
            || self.shot_images.is_some()
            || self.ptx.is_some()
            || self.sequence_ptx.is_some()
            || self.k_per_m.is_some()
            || self.times_s.is_some()
            || self.delta_k_per_m.is_some()
        {
            return Err(Kind::Usage.error("sequence_chain takes everything else from the file"));
        }
        let one_each = |len| len == 1 || len == n;
        if n == 0
            || channels == 0
            || self.receive.iter().any(|r| r.len() != channels || !r.iter().all(finite))
            || self.receive.len() != n
            || self.b0_hz.len() != n
            || self.r2star_per_s.len() != n
            || chain.hz_per_volt.len() != n
            || !one_each(chain.tissues.len())
            || chain
                .weights
                .as_ref()
                .is_some_and(|w| w.len() != n || !w.iter().all(|v| v.is_finite()))
            || !self.xyz_m.iter().all(finite)
            || !self.b0_hz.iter().all(|v| v.is_finite())
            || !chain.hz_per_volt.iter().flatten().all(finite)
            || !chain.volts_per_hz.is_finite()
            || chain.volts_per_hz <= 0.0
        {
            return Err(Kind::Usage.error(
                "expected finite position, B0, tissue, eight transmit and the receive sensitivities per point",
            ));
        }
        if self.r2star_per_s.iter().any(|&v| v != 0.0) {
            return Err(Kind::Usage.error(
                "a chain has T2 from the tissue; use several points per voxel for the spread, and r2star 0",
            ));
        }
        Ok(channels)
    }

    /// The pulse at spin `i`: its B1 from all channels, the offset per sample and the number of
    /// integration steps.
    fn pulse_field<'a>(
        &'a self,
        chain: &Chain,
        i: usize,
        t: &Tissue,
        p: &'a Pulse,
        work: usize,
        fields: PulseFieldCtx<'a>,
    ) -> Result<(Rf, impl Fn(usize) -> f64 + 'a, usize), Error> {
        let PulseFieldCtx {
            concomitant,
            nonlinear,
            motion,
            t_pulse_global,
            t_pulse_cycle,
            gamma_ratio,
            lineshape: _,
        } = fields;
        let b1 = p
            .drive
            .iter()
            .map(|drive| {
                let (mut x, mut y) = (0.0, 0.0);
                for (&v, &map) in drive.iter().zip(&chain.hz_per_volt[i]) {
                    let [u, w] = product(v, map);
                    x += u * chain.volts_per_hz;
                    y += w * chain.volts_per_hz;
                }
                (x / GAMMA_HZ_PER_T, y / GAMMA_HZ_PER_T)
            })
            .collect();
        let rf = Rf { b1, dt: p.dt };
        let offset = move |j: usize| {
            let into = (j as f64 + 0.5) * p.dt;
            let tg = t_pulse_global + into;
            let pos = motion.map_or(self.xyz_m[i], |m| m.position(self.xyz_m[i], tg));
            let mapped = nonlinear.map_or(pos, |nl| nl.phi(pos));
            let shift = p.gradient.as_ref().map_or(0.0, |g| dot(g[j], mapped) * gamma_ratio);
            let eddy = p.b0_eddy_hz.as_ref().map_or(0.0, |e| e[j] * gamma_ratio);
            let nl_b0 = nonlinear
                .map_or(0.0, |nl| nl.static_b0(pos) + nl.dynamic_b0_at(pos, t_pulse_cycle + into));
            let mw = match (concomitant, &p.gradient) {
                (Some(c), Some(g)) => {
                    c.freq_hz(g[j].map(|v| v / GAMMA_HZ_PER_T), pos) * gamma_ratio
                }
                _ => 0.0,
            };
            -self.b0_hz[i] - shift - eddy - nl_b0 - mw
        };
        // Twice the usual number of steps, as for a single pTx excitation.
        let parts = t.pools.parts(&rf).saturating_mul(2);
        if !rf.b1.iter().all(|(x, y)| x.is_finite() && y.is_finite())
            || parts > MAX_WORK / work.max(1)
        {
            return Err(Kind::Refused.error("invalid fields or too many pTx integration steps"));
        }
        // `rf.b1` already encodes target-nucleus Hz divided by `GAMMA_HZ_PER_T`,
        // so `scale = 1.0` produces exact rotation `gamma_1H * (drive_Hz / gamma_1H) = drive_Hz`.
        Ok((rf, offset, parts))
    }

    fn map(
        &self,
        chain: &Chain,
        i: usize,
        t: &Tissue,
        p: &Pulse,
        work: usize,
        fields: PulseFieldCtx<'_>,
    ) -> Result<mt::Map, Error> {
        let lineshape = fields.lineshape;
        let (rf, offset, parts) = self.pulse_field(chain, i, t, p, work, fields)?;
        let offset = &offset;
        if lineshape == mt::Lineshape::SuperLorentz && t.pools.has_bound() {
            let steps = mt::PulseSteps::new_with_lineshape(&t.pools, &rf, offset, lineshape);
            Ok(steps.pulse_map6_super_lorentz(&rf, 1.0, offset))
        } else {
            Ok(t.pools.pulse_map_with_parts(&rf, 1.0, offset, parts))
        }
    }

    /// Direct 1-state pulse propagation for time-varying pulses (avoids building a 6x7 affine map
    /// only to apply it once — ~5-7x fewer FLOPs).
    #[allow(clippy::too_many_arguments)]
    fn propagate_state(
        &self,
        chain: &Chain,
        i: usize,
        t: &Tissue,
        p: &Pulse,
        s: State,
        work: usize,
        fields: PulseFieldCtx<'_>,
    ) -> Result<State, Error> {
        let lineshape = fields.lineshape;
        let (rf, offset, parts) = self.pulse_field(chain, i, t, p, work, fields)?;
        let offset = &offset;
        if lineshape == mt::Lineshape::SuperLorentz && t.pools.has_bound() {
            let steps = mt::PulseSteps::new_with_lineshape(&t.pools, &rf, offset, lineshape);
            let m = steps.pulse_map6_super_lorentz(&rf, 1.0, offset);
            Ok(apply(&m, &s))
        } else {
            Ok(t.pools.pulse_with_parts(s, &rf, 1.0, offset, parts))
        }
    }
}

fn apply(m: &mt::Map, s: &State) -> State {
    let v = mt::pack(s);
    mt::unpack(&m.map(|r| r[6] + (0..6).map(|k| r[k] * v[k]).sum::<f64>()))
}
