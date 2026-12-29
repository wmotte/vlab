//! The signal of one spin, with what the way back needs of it.

use vlab_hardware::motion::{MotionModel, PhaseQuery, PhaseScratch};
use vlab_image::engine::{Event, tensor_b_contraction, trilinear_around};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::cmul;
use vlab_primitives::pulse::Rf;

use super::plan::{Core, Transmit, View, complex_at, turned};
use crate::bloch::{REST6, State6, pulse_forward, z_turn_forward};

/// The states between the steps of a wait: diffusion of what lies along B0, turn, relaxation and
/// diffusion of the transverse part.
#[derive(Clone, Copy, Default)]
pub(super) struct WaitMark {
    pub(super) stored: State6,
    pub(super) turned: State6,
    pub(super) relaxed: State6,
    pub(super) turn: (f64, f64),
    pub(super) bound_turn: (f64, f64),
    pub(super) atten: f64,
    pub(super) stored_atten: f64,
    /// Turn in cycles by each gradient axis.
    pub(super) axes: Vec3,
    /// Fresh blood came in: nothing before it matters.
    pub(super) reset: bool,
}

/// The states around a pulse, in the frame of the transmit field.
pub(super) struct PulseMark {
    pub(super) before: State6,
    pub(super) after: State6,
    pub(super) carrier: (f64, f64),
    pub(super) tx: Transmit,
}

/// What one spin leaves behind in the order of the events.
#[derive(Default)]
pub(super) struct Marks {
    pub(super) waits: Vec<WaitMark>,
    pub(super) pulses: Vec<PulseMark>,
    /// Signal without the receive coils, of the recorded repetition.
    pub(super) samples: Vec<[f64; 2]>,
}

impl Marks {
    fn clear(&mut self) {
        self.waits.clear();
        self.pulses.clear();
        self.samples.clear();
    }
}

/// Buffers that the spins of one thread share.
pub(super) struct Scratch {
    pub(super) phase: PhaseScratch,
    /// Sum of the transmit channels at the spin.
    pub(super) channels: Rf,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch { phase: PhaseScratch::default(), channels: Rf { dt: 0.0, b1: Vec::new() } }
    }
}

/// Turn both pools about z.
pub(super) fn turn_z(s: State6, by: (f64, f64), two: bool) -> State6 {
    let w = z_turn_forward([s[0], s[1], s[2]], by);
    let b = if two { z_turn_forward([s[3], s[4], s[5]], by) } else { [s[3], s[4], s[5]] };
    [w[0], w[1], w[2], b[0], b[1], b[2]]
}

/// Counts how often a spin that flows has been replaced by fresh blood.
struct Inflow<'a> {
    motion: Option<&'a MotionModel>,
    wraps: i64,
}

impl<'a> Inflow<'a> {
    fn new(v: &View<'a>) -> Self {
        let motion = v.motion.filter(|m| m.has_inflow_reset());
        let wraps = motion.map_or(0, |m| m.inflow_wrap_count(v.spin.pos, 0.0));
        Inflow { motion, wraps }
    }

    /// Whether the spin was replaced since the last call.
    fn replaced(&mut self, place: Vec3, until: f64) -> bool {
        let Some(motion) = self.motion else { return false };
        let wraps = motion.inflow_wrap_count(place, until);
        std::mem::replace(&mut self.wraps, wraps) != wraps
    }
}

impl Core<'_> {
    /// Add the signal of one spin to `kspace` (`[sample * coils + coil]`). With `marks` the states
    /// on the way are kept.
    pub(super) fn forward(
        &self,
        v: &View<'_>,
        scratch: &mut Scratch,
        mut marks: Option<&mut Marks>,
        kspace: &mut [[f64; 2]],
    ) {
        if let Some(marks) = &mut marks {
            marks.clear();
        }
        let mut inflow = Inflow::new(v);
        let mut s = REST6;
        for round in &self.rounds {
            let tape = &self.plan.tapes[round.which];
            for (i, event) in tape.events.iter().enumerate() {
                match *event {
                    Event::Wait { dt, t_block, local_a, .. } => {
                        let at = round.start_s + t_block + local_a;
                        let mark = if inflow.replaced(v.spin.pos, at + dt) {
                            s = REST6;
                            WaitMark { reset: true, ..WaitMark::default() }
                        } else {
                            let mark = self.wait(v, (round.which, i), at, s, scratch);
                            s = mark.relaxed;
                            s[0] *= mark.atten;
                            s[1] *= mark.atten;
                            mark
                        };
                        if let Some(marks) = &mut marks {
                            marks.waits.push(mark);
                        }
                    }
                    Event::Pulse { pulse_idx, rf_idx, t_start, .. } => {
                        let times = [round.start_s + t_start, t_start];
                        let mark = self.pulse(v, (pulse_idx, rf_idx), times, s, scratch);
                        s = turn_z(mark.after, mark.tx.turn, self.plan.use_two_pool);
                        if let Some(marks) = &mut marks {
                            marks.pulses.push(mark);
                        }
                    }
                    Event::Sample { sample_idx, cos_rx, sin_rx, .. } if round.recorded => {
                        let signal =
                            cmul([s[0], -s[1]], [cos_rx, sin_rx]).map(|part| part * v.spin.weight);
                        let row = sample_idx * self.plan.coils;
                        let at = round.start_s + tape.times_s[sample_idx];
                        self.each_coil(v, at, |c, coil| {
                            let part = cmul(signal, coil);
                            kspace[row + c][0] += part[0];
                            kspace[row + c][1] += part[1];
                        });
                        if let Some(marks) = &mut marks {
                            marks.samples.push(signal);
                        }
                    }
                    Event::Sample { .. } => {}
                }
            }
        }
    }

    /// The sensitivity of every receive coil for a spin at time `at`.
    pub(super) fn each_coil(&self, v: &View<'_>, at: f64, mut f: impl FnMut(usize, [f64; 2])) {
        let maps = &self.phantom.coil_maps;
        if maps.is_empty() {
            f(0, [1.0, 0.0]);
        } else if let Some(motion) = v.motion {
            let around = trilinear_around(self.phantom, motion.position(v.spin.pos, at));
            maps.iter().enumerate().for_each(|(c, map)| f(c, complex_at(&around, map)));
        } else {
            maps.iter().enumerate().for_each(|(c, map)| f(c, map[v.spin.voxel_idx]));
        }
    }

    /// Turn in cycles by each gradient axis during a wait.
    fn gradient_cycles(
        &self,
        v: &View<'_>,
        event: &Event,
        block_at: f64,
        scratch: &mut PhaseScratch,
    ) -> Vec3 {
        let Event::Wait { moment, block_idx, local_a, local_b, .. } = *event else {
            unreachable!("only waits have a moment");
        };
        match (v.motion, block_idx) {
            (None, _) => std::array::from_fn(|a| moment[a] * v.mapped[a]),
            (Some(_), None) => [0.0; 3],
            (Some(motion), Some(b)) => {
                let query = PhaseQuery {
                    seq: &self.played,
                    block: &self.played.blocks[b],
                    t_block: block_at,
                    interval: (local_a, local_b),
                    x0: v.spin.pos,
                    nonlinear: self.nonlinear,
                };
                let axes = motion.gradient_phase_axes_with_scratch(&query, scratch);
                axes.map(|cycles| cycles * self.plan.gamma_ratio)
            }
        }
    }

    /// The order is that of the image engine: diffusion along B0, turn, relaxation, transverse
    /// diffusion.
    fn wait(
        &self,
        v: &View<'_>,
        (which, i): (usize, usize),
        at: f64,
        mut s: State6,
        scratch: &mut Scratch,
    ) -> WaitMark {
        let tape = &self.plan.tapes[which];
        let event = &tape.events[i];
        let Event::Wait {
            dt,
            b0_eddy_c,
            maxwell,
            b_matrix_inc,
            b_matrix_stored_mz,
            b_matrix_ste_xy,
            t_block,
            local_a,
            ..
        } = *event
        else {
            unreachable!("called for waits only");
        };
        let axes = self.gradient_cycles(v, event, at - local_a, &mut scratch.phase);
        let cycles = v.base_hz * dt
            + self.field_cycles(v, [at, t_block + local_a], dt, &maxwell)
            + (axes[0] + axes[1] + axes[2])
            + b0_eddy_c * self.plan.gamma_ratio;
        let stimulated = self.settings.stimulated_echo;
        let atten = |b: [f64; 6]| {
            if !v.spin.has_diffusion || b[..3].iter().all(|&x| x <= 0.0) {
                return 1.0;
            }
            let b = self.nonlinear.map_or(b, |nl| nl.effective_b_matrix(b, v.place(at + 0.5 * dt)));
            (-tensor_b_contraction(v.spin.diffusion_tensor_m2_s, b).max(0.0)).exp()
        };
        let mut mark = WaitMark {
            turn: turned(cycles),
            bound_turn: (0.0, 1.0),
            atten: atten(if stimulated { b_matrix_ste_xy } else { b_matrix_inc }),
            stored_atten: if stimulated { atten(b_matrix_stored_mz) } else { 1.0 },
            axes,
            ..WaitMark::default()
        };
        s[2] *= mark.stored_atten;
        mark.stored = s;
        let relax = match tape.wait_dt_idx[i] {
            usize::MAX => None,
            dt_idx => Some(self.relaxation(which, dt_idx, v.spin)),
        };
        let two = self.plan.use_two_pool && relax.is_some();
        s = turn_z(s, mark.turn, two);
        if two && let Some(relax) = relax {
            mark.bound_turn = relax.bound_extra_turn;
            if mark.bound_turn != (0.0, 1.0) {
                let b = z_turn_forward([s[3], s[4], s[5]], mark.bound_turn);
                (s[3], s[4]) = (b[0], b[1]);
            }
        }
        mark.turned = s;
        mark.relaxed = relax.map_or(s, |relax| relax.apply(s));
        mark
    }

    fn pulse(
        &self,
        v: &View<'_>,
        (pulse_idx, rf_idx): (usize, usize),
        times: [f64; 2],
        s: State6,
        scratch: &mut Scratch,
    ) -> PulseMark {
        let pulse = &self.plan.pulses[pulse_idx];
        let two = self.plan.use_two_pool;
        let middle = times[0] + 0.5 * pulse.rf.duration();
        let tx = self.transmit(v, pulse, middle, &mut scratch.channels);
        let rf = if pulse.ptx_channels.is_some() { &scratch.channels } else { &pulse.rf };
        let before = turn_z(s, (-tx.turn.0, tx.turn.1), two);
        let scale = self.controls.rf[rf_idx][0] * self.rf_factor(&tx);
        let offset = |j| self.offset_hz(v, pulse, j, times);
        let after = pulse_forward(&v.pools, self.lineshape(), before, rf, scale, offset, None);
        let carrier = turned(pulse.carrier_hz * rf.duration());
        PulseMark { before, after: turn_z(after, carrier, two), carrier, tx }
    }
}
