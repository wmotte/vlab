//! What the passes over the spins share: the compiled scan, the relaxation of every wait and the
//! field that a spin meets.

use std::f64::consts::TAU;
use vlab_hardware::{
    concomitant::{Concomitant, MaxwellMoments},
    girf::GradientModel,
    motion::{DynamicB0Drift, MotionModel},
    nonlinear::NonlinearFields,
};
use vlab_image::{
    ImagePhantom, ImageSettings,
    engine::{
        CompiledImagePlan, CompiledPulse, CompiledSeq, Event, Spin, compile_image_plan,
        compile_repetitions, repetition, trilinear_around,
    },
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::cmul;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::dot3;
use vlab_primitives::mt::{Lineshape, TwoPool};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::Sequence;

use super::{ImageBlochControls, ImageBlochVjpOptions, apply_image_bloch_controls};
use crate::bloch::RelaxOp;

/// The tapes of a sequence, one per distinct repetition, with the pulses they refer to.
pub(super) type Compiled = (Vec<CompiledSeq>, Vec<CompiledPulse>);

/// The voxels around a place, and how much each of them counts there.
pub(super) type Corners = [(usize, f64); 8];

pub(super) fn scalar_at(corners: &Corners, map: &[f64]) -> f64 {
    corners.iter().filter(|(_, w)| *w != 0.0).fold(0.0, |s, &(i, w)| s + w * map[i])
}

pub(super) fn complex_at(corners: &Corners, map: &[[f64; 2]]) -> [f64; 2] {
    corners.iter().filter(|(_, w)| *w != 0.0).fold([0.0; 2], |s, &(i, w)| {
        let v = map[i];
        [s[0] + w * v[0], s[1] + w * v[1]]
    })
}

/// Divide the derivative with respect to an interpolated value over the voxels it came from.
pub(super) fn credit(corners: &Corners, map: &mut [f64], value: f64) {
    for &(i, w) in corners.iter().filter(|(_, w)| *w != 0.0) {
        map[i] += w * value;
    }
}

/// Longest wait for which the field in one place stands for that along the way of a moving spin.
const MOVING_STEP_S: f64 = 1e-3;
/// Shift in time for the derivatives of what changes with it. A map has a kink at the centre of a
/// voxel, where the spins start, so this stays well below the time to the first RF sample.
pub(super) const TIME_STEP_S: f64 = 1e-6;

/// One repetition: its tape and when it starts.
#[derive(Clone, Copy)]
pub(super) struct Round {
    pub(super) which: usize,
    pub(super) start_s: f64,
    pub(super) recorded: bool,
}

pub(super) struct Core<'a> {
    pub(super) seq: &'a Sequence,
    pub(super) phantom: &'a ImagePhantom,
    pub(super) settings: &'a ImageSettings,
    pub(super) girf: Option<&'a GradientModel>,
    pub(super) controls: &'a ImageBlochControls,
    pub(super) options: ImageBlochVjpOptions,
    /// The sequence with the controls and the gradient model, but with RF pulses at scale 1: the
    /// scale is a factor of its own, so that a pulse of scale 0 has a derivative too.
    pub(super) played: Sequence,
    pub(super) plan: CompiledImagePlan,
    pub(super) rounds: Vec<Round>,
    /// Per tape: relaxation for every wait duration and tissue.
    pub(super) relax: Vec<Vec<RelaxOp>>,
    pub(super) motion: Option<&'a MotionModel>,
    pub(super) nonlinear: Option<&'a NonlinearFields>,
    pub(super) concomitant: Option<Concomitant>,
    pub(super) drift: Option<&'a DynamicB0Drift>,
    pub(super) n_samples: usize,
    pub(super) want_block_dt: bool,
    pub(super) want_grad_scale: bool,
    /// Under motion with a gradient model: the played gradients with the scale of each gradient one
    /// higher and one lower. The field is linear in the scale, so half the difference is exact.
    pub(super) moving_bases: Vec<[Sequence; 2]>,
}

/// One spin with what stays the same for it during the scan.
pub(super) struct View<'a> {
    pub(super) spin: &'a Spin,
    /// `None` for a spin that stays in its place, also when others move.
    pub(super) motion: Option<&'a MotionModel>,
    pub(super) pools: TwoPool,
    pub(super) mapped: Vec3,
    pub(super) corners: Corners,
    pub(super) base_hz: f64,
    nonlinear_hz: f64,
}

/// How the transmit field of the coils acts on a spin.
pub(super) struct Transmit {
    pub(super) size: f64,
    /// Sine and cosine of its phase.
    pub(super) turn: (f64, f64),
    pub(super) b1_rel: f64,
}

fn refuse(what: &str) -> Error {
    Kind::Refused.error(format!("image_bloch gradients do not support {what}"))
}

fn check_scope(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
    options: ImageBlochVjpOptions,
) -> Result<(), Error> {
    let moving = settings.motion.as_ref().is_some_and(|m| !m.is_static());
    let diffuses = !phantom.diffusion_um2_ms.is_empty()
        || !phantom.diffusion_tensor_um2_ms.is_empty()
        || phantom.spectral_components.iter().any(|c| c.diffusion_um2_ms > 0.0);
    let block_dt = !controls.block_dt_s.is_empty();
    let gated = settings.trigger_period_s.is_some() && seq.triggers.iter().any(Option::is_some);
    let channels = !seq.ptx_rf_waves.is_empty();
    let obstacles = [
        (settings.lab_frame, "the lab frame of ultra-low field (lab_frame)"),
        (
            settings.lineshape == Lineshape::GeneralizedBloch,
            "the generalized Bloch lineshape; use Lorentz or Super-Lorentz",
        ),
        (!phantom.compartment_models.is_empty(), "compartment models"),
        (phantom.mc_idx.iter().any(Option::is_some), "voxels with random walkers"),
        (phantom.mrs_concentrations.iter().flatten().any(|&c| c > 0.0), "voxels with metabolites"),
        (settings.mre.is_some(), "mechanical waves (mre)"),
        (
            settings.rf_compression_ut.is_some(),
            "compression in the RF amplifier (rf_compression_ut): the scale of a pulse is no longer a factor",
        ),
        (
            !settings.dynamic_ptx_waves.is_empty(),
            "dynamic_ptx_waves, which replace the RF pulses that the controls scale",
        ),
        (
            options.want_rf_wave && channels,
            "want_rf_wave with a waveform for each transmit channel",
        ),
        (
            block_dt && girf.is_some(),
            "block_dt_s together with a gradient model, whose eddy currents outlast a block; leave block_dt_s empty",
        ),
        (block_dt && gated, "block_dt_s together with triggers"),
        (
            block_dt && moving && !phantom.tx_maps.is_empty(),
            "block_dt_s with motion through transmit maps",
        ),
        (
            block_dt && moving && diffuses && settings.nonlinear.is_some(),
            "block_dt_s with diffusion and motion through nonlinear gradients",
        ),
    ];
    match obstacles.iter().find(|(hit, _)| *hit) {
        Some((_, what)) => Err(refuse(what)),
        None => Ok(()),
    }
}

/// The sequence as the spins meet it, with the scale of every RF pulse left at 1.
fn played(
    seq: &Sequence,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
) -> Result<Sequence, Error> {
    let mut unit = controls.clone();
    for rf in &mut unit.rf {
        rf[0] = 1.0;
    }
    let seq = apply_image_bloch_controls(seq, &unit)?;
    match girf {
        Some(model) => model.apply(&seq),
        None => Ok(seq),
    }
}

impl<'a> Core<'a> {
    pub(super) fn new(
        seq: &'a Sequence,
        phantom: &'a ImagePhantom,
        settings: &'a ImageSettings,
        girf: Option<&'a GradientModel>,
        controls: &'a ImageBlochControls,
        options: ImageBlochVjpOptions,
    ) -> Result<Self, Error> {
        check_scope(seq, phantom, settings, girf, controls, options)?;
        if controls.rf.iter().any(|c| !c[0].is_finite()) {
            return Err(Kind::Usage.error("non-finite RF control in ImageBlochControls"));
        }
        let played = played(seq, girf, controls)?;
        let plan = compile_image_plan(&played, phantom, settings)?;
        let rounds: Vec<Round> = (0..plan.rounds)
            .map(|round| {
                let (which, start_s) = repetition(&plan.tapes, plan.rounds, round);
                Round { which, start_s, recorded: round + 1 == plan.rounds }
            })
            .collect();
        let relax = (plan.tapes.iter())
            .map(|tape| {
                (tape.unique_dts.iter())
                    .flat_map(|&dt| {
                        plan.all_tissues
                            .iter()
                            .map(move |t| RelaxOp::new(&pools_of(t, plan.use_two_pool), dt))
                    })
                    .collect()
            })
            .collect();
        let mut core = Core {
            seq,
            phantom,
            settings,
            girf,
            controls,
            options,
            n_samples: plan.tapes.last().expect("at least one tape").times_s.len(),
            played,
            plan,
            rounds,
            relax,
            motion: settings.motion.as_ref().filter(|m| !m.is_static()),
            nonlinear: settings.nonlinear.as_ref(),
            concomitant: settings.concomitant,
            drift: settings.b0_drift.as_ref(),
            want_block_dt: !controls.block_dt_s.is_empty(),
            want_grad_scale: !controls.grad_scale.is_empty(),
            moving_bases: Vec::new(),
        };
        if options.want_rf_wave {
            core.refuse_sliced_pulses()?;
        }
        if core.want_grad_scale && core.motion.is_some() && girf.is_some() {
            core.moving_bases = (0..seq.gradients.len())
                .map(|g| Ok([core.with_scale(g, 1.0)?, core.with_scale(g, -1.0)?]))
                .collect::<Result<_, Error>>()?;
        }
        Ok(core)
    }

    /// The played sequence with the scale of gradient `g` changed by `by`.
    fn with_scale(&self, g: usize, by: f64) -> Result<Sequence, Error> {
        let mut controls = self.controls.clone();
        controls.grad_scale[g] += by;
        played(self.seq, self.girf, &controls)
    }

    /// The tapes with the scale of gradient `g` one higher and one lower. They have the same events
    /// as the plan. Everything in them is linear or quadratic in the scale, so that half their
    /// difference is the exact derivative.
    pub(super) fn around_scale(&self, g: usize) -> Result<[Compiled; 2], Error> {
        let compile = |by: f64| {
            let seq = self.with_scale(g, by)?;
            compile_repetitions(&seq, self.settings, self.has_diffusion(), true, true)
        };
        Ok([compile(1.0)?, compile(-1.0)?])
    }

    pub(super) fn has_diffusion(&self) -> bool {
        self.plan.spins.iter().any(|s| s.has_diffusion)
    }

    /// Whether the time of an event matters, apart from how long it takes.
    pub(super) fn field_depends_on_time(&self) -> bool {
        self.motion.is_some() || self.drift.is_some() || self.dynamic_in_cycle()
    }

    /// Whether a field follows the time since the start of the repetition.
    fn dynamic_in_cycle(&self) -> bool {
        self.nonlinear.is_some_and(|nl| !nl.dynamic_b0.is_empty())
    }

    /// Without a slice for every sample during a pulse, each step belongs to one sample of the RF
    /// event.
    fn refuse_sliced_pulses(&self) -> Result<(), Error> {
        for ev in self.plan.tapes.iter().flat_map(|t| &t.events) {
            if let Event::Pulse { pulse_idx, rf_idx, .. } = *ev {
                let (part, whole) = (&self.plan.pulses[pulse_idx].rf, &self.seq.rf[rf_idx].rf);
                if (part.duration() - whole.duration()).abs() > 1e-12 {
                    return Err(refuse("want_rf_wave with a readout during the pulse"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn relaxation(&self, tape: usize, dt_idx: usize, spin: &Spin) -> &RelaxOp {
        &self.relax[tape][dt_idx * self.plan.all_tissues.len() + spin.tissue_idx]
    }

    pub(super) fn lineshape(&self) -> Lineshape {
        if self.plan.use_two_pool { self.settings.lineshape } else { Lineshape::Lorentz }
    }

    pub(super) fn view<'s>(&'s self, spin: &'s Spin) -> View<'s> {
        let motion = self.motion.filter(|m| !m.is_stationary_at(spin.pos));
        let corners = trilinear_around(self.phantom, spin.pos);
        let still_hz = if motion.is_some() { spin.b0_intrinsic_hz } else { spin.b0_hz };
        let chi_hz = self.plan.static_dipole_hz.as_deref().map_or(0.0, |d| scalar_at(&corners, d));
        View {
            spin,
            motion,
            pools: pools_of(&self.plan.all_tissues[spin.tissue_idx], self.plan.use_two_pool),
            mapped: self.nonlinear.map_or(spin.pos, |nl| nl.phi(spin.pos)),
            corners,
            base_hz: still_hz + chi_hz,
            nonlinear_hz: match motion {
                None => self.nonlinear.map_or(0.0, |nl| nl.static_b0(spin.pos)),
                Some(_) => 0.0,
            },
        }
    }

    /// Turn in cycles over a wait by the fields that depend on the place or on the time, without
    /// the gradients. `at` holds the time in the scan and `cycle` that in the repetition. A spin
    /// that moves takes the field in the middle of every one of `steps`.
    fn field_cycles_in(
        &self,
        v: &View<'_>,
        [at, cycle]: [f64; 2],
        (dt, steps): (f64, usize),
        maxwell: &MaxwellMoments,
    ) -> f64 {
        let b0_map = &self.phantom.b0_hz;
        let rotating = self.plan.rotating_dipole.as_ref();
        let middle = v.place(at + 0.5 * dt);
        let (mut map, mut chi, mut nonlinear, mut drift) = (0.0, 0.0, 0.0, 0.0);
        let h = dt / steps as f64;
        for k in 0..steps {
            let from = at + k as f64 * h;
            let pos = if steps == 1 { middle } else { v.place(from + 0.5 * h) };
            if let Some(motion) = v.motion {
                if !b0_map.is_empty() {
                    map += scalar_at(&trilinear_around(self.phantom, pos), b0_map) * h;
                }
                if let Some(basis) = rotating {
                    let axis = motion.field_dir_in_object_frame(from + 0.5 * h);
                    chi += basis.eval_corners(&v.corners, axis) * h;
                }
            }
            if let Some(nl) = self.nonlinear {
                nonlinear += if v.motion.is_none() && nl.dynamic_b0.is_empty() {
                    v.nonlinear_hz * h
                } else {
                    let from = cycle + k as f64 * h;
                    nl.b0_integral_cycles(pos, from, from + h)
                };
            }
            if let Some(d) = self.drift {
                drift += d.integral_cycles(pos, from, from + h);
            }
        }
        let maxwell = self
            .concomitant
            .map_or(0.0, |c| c.phase_cycles(maxwell, middle) * self.plan.gamma_ratio);
        map + chi + nonlinear + drift + maxwell
    }

    pub(super) fn field_cycles(
        &self,
        v: &View<'_>,
        times: [f64; 2],
        dt: f64,
        maxwell: &MaxwellMoments,
    ) -> f64 {
        self.field_cycles_in(v, times, (dt, self.steps(v, dt)), maxwell)
    }

    fn steps(&self, v: &View<'_>, dt: f64) -> usize {
        let varies = !self.phantom.b0_hz.is_empty()
            || self.plan.rotating_dipole.is_some()
            || self.nonlinear.is_some()
            || self.drift.is_some();
        if v.motion.is_some() && varies { moving_steps(dt) } else { 1 }
    }

    /// Frequency in Hz by which the turn grows if the wait lasts longer, without gradients. Also the
    /// steps become longer then, as in the engine.
    pub(super) fn field_growth_hz(
        &self,
        v: &View<'_>,
        times: [f64; 2],
        dt: f64,
        maxwell: &MaxwellMoments,
    ) -> f64 {
        let (h, steps) = (TIME_STEP_S, self.steps(v, dt));
        let after = |by: f64| self.field_cycles_in(v, times, (dt + by, steps), maxwell);
        v.base_hz + (4.0 * after(h) - after(2.0 * h) - 3.0 * after(0.0)) / (2.0 * h)
    }

    /// Derivative of [`Core::field_cycles`] with respect to the time in the scan and to that in the
    /// repetition.
    pub(super) fn field_cycles_shift(
        &self,
        v: &View<'_>,
        [at, cycle]: [f64; 2],
        dt: f64,
        maxwell: &MaxwellMoments,
    ) -> [f64; 2] {
        let h = TIME_STEP_S;
        let slope = |a: [f64; 2], b: [f64; 2]| {
            (self.field_cycles(v, a, dt, maxwell) - self.field_cycles(v, b, dt, maxwell))
                / (2.0 * h)
        };
        let scan = if v.motion.is_some() || self.drift.is_some() {
            slope([at + h, cycle], [at - h, cycle])
        } else {
            0.0
        };
        let in_cycle =
            if self.dynamic_in_cycle() { slope([at, cycle + h], [at, cycle - h]) } else { 0.0 };
        [scan, in_cycle]
    }

    /// Offset in Hz during step `j` of a pulse that starts at time `at` in the scan and `cycle` in
    /// the repetition, with the sign of the Bloch solver.
    pub(super) fn offset_hz(
        &self,
        v: &View<'_>,
        pulse: &CompiledPulse,
        j: usize,
        [at, cycle]: [f64; 2],
    ) -> f64 {
        let into = (j as f64 + 0.5) * pulse.rf.dt;
        let gamma = self.plan.gamma_ratio;
        let mut hz = v.base_hz;
        let t = at + into;
        let (pos, mapped) = match v.motion {
            Some(motion) => {
                let pos = motion.position(v.spin.pos, t);
                if !self.phantom.b0_hz.is_empty() {
                    hz += scalar_at(&trilinear_around(self.phantom, pos), &self.phantom.b0_hz);
                }
                if let Some(basis) = &self.plan.rotating_dipole {
                    hz += basis.eval_corners(&v.corners, motion.field_dir_in_object_frame(t));
                }
                (pos, self.nonlinear.map_or(pos, |nl| nl.phi(pos)))
            }
            None => (v.spin.pos, v.mapped),
        };
        if let Some(g) = &pulse.grad_hz_per_m {
            hz += dot3(g[j], mapped) * gamma;
            if let Some(c) = self.concomitant {
                let g_t = g[j].map(|v| v / GAMMA_HZ_PER_T);
                hz += c.field_t(g_t, pos) * GAMMA_HZ_PER_T * gamma;
            }
        }
        if let Some(e) = &pulse.b0_eddy_hz {
            hz += e[j] * gamma;
        }
        if let Some(nl) = self.nonlinear {
            hz += if v.motion.is_some() { nl.static_b0(pos) } else { v.nonlinear_hz };
            if !nl.dynamic_b0.is_empty() {
                hz += nl.dynamic_b0_at(pos, cycle + into);
            }
        }
        if let Some(d) = self.drift {
            hz += d.field_hz(pos, t);
        }
        -hz + pulse.carrier_hz
    }

    /// Derivative of [`Core::offset_hz`] with respect to the time in the scan and to that in the
    /// repetition.
    pub(super) fn offset_shift(
        &self,
        v: &View<'_>,
        pulse: &CompiledPulse,
        j: usize,
        [at, cycle]: [f64; 2],
    ) -> [f64; 2] {
        let h = TIME_STEP_S;
        let slope = |a: [f64; 2], b: [f64; 2]| {
            (self.offset_hz(v, pulse, j, a) - self.offset_hz(v, pulse, j, b)) / (2.0 * h)
        };
        let scan = if v.motion.is_some() || self.drift.is_some() {
            slope([at + h, cycle], [at - h, cycle])
        } else {
            0.0
        };
        let in_cycle =
            if self.dynamic_in_cycle() { slope([at, cycle + h], [at, cycle - h]) } else { 0.0 };
        [scan, in_cycle]
    }

    /// What the transmit coils make of a pulse for this spin. With a waveform for each channel their
    /// sum is written to `sum`.
    pub(super) fn transmit(
        &self,
        v: &View<'_>,
        pulse: &CompiledPulse,
        middle_s: f64,
        sum: &mut Rf,
    ) -> Transmit {
        let around = match v.motion {
            Some(motion) => trilinear_around(self.phantom, motion.position(v.spin.pos, middle_s)),
            None => v.corners,
        };
        let map_at = |map: &[[f64; 2]]| match v.motion {
            Some(_) => complex_at(&around, map),
            None => map[v.spin.voxel_idx],
        };
        let b1_rel = match v.motion {
            Some(_) if !self.phantom.b1_rel.is_empty() => scalar_at(&around, &self.phantom.b1_rel),
            _ => v.spin.b1_rel,
        };
        let plain = Transmit { size: 1.0, turn: (0.0, 1.0), b1_rel };
        if let Some(channels) = &pulse.ptx_channels {
            sum.dt = pulse.rf.dt;
            sum.b1.clear();
            sum.b1.resize(pulse.rf.b1.len(), (0.0, 0.0));
            for (wave, map) in channels.iter().zip(&self.phantom.tx_maps) {
                let [re, im] = map_at(map);
                for (dst, &(bx, by)) in sum.b1.iter_mut().zip(wave) {
                    dst.0 += re * bx - im * by;
                    dst.1 += re * by + im * bx;
                }
            }
            plain
        } else if let Some(weights) = &pulse.rf_shims {
            let field = |voxel: usize| {
                weights.iter().zip(&self.phantom.tx_maps).fold([0.0; 2], |sum, (&w, map)| {
                    let b = cmul(w, map[voxel]);
                    [sum[0] + b[0], sum[1] + b[1]]
                })
            };
            let [re, im] = match v.motion {
                Some(_) => around.iter().filter(|(_, w)| *w != 0.0).fold(
                    [0.0; 2],
                    |s: [f64; 2], &(i, w)| {
                        let b = field(i);
                        [s[0] + w * b[0], s[1] + w * b[1]]
                    },
                ),
                None => field(v.spin.voxel_idx),
            };
            let size = re.hypot(im);
            let turn = if size > 0.0 { (im / size, re / size) } else { (0.0, 1.0) };
            Transmit { size, turn, b1_rel }
        } else {
            plain
        }
    }

    /// Factor that turns the RF at scale 1 into that at the spin, without the scale of the control.
    pub(super) fn rf_factor(&self, tx: &Transmit) -> f64 {
        tx.size * tx.b1_rel * self.plan.gamma_ratio
    }

    /// Divide `turn`, the derivative with respect to the turn over a wait, over the voxels of the B0
    /// map that the spin passed.
    pub(super) fn credit_b0(&self, v: &View<'_>, at: f64, dt: f64, turn: f64, map: &mut [f64]) {
        let Some(motion) = v.motion else {
            return credit(&v.corners, map, turn * dt);
        };
        let steps = moving_steps(dt);
        let h = dt / steps as f64;
        for k in 0..steps {
            let pos = motion.position(v.spin.pos, at + (k as f64 + 0.5) * h);
            credit(&trilinear_around(self.phantom, pos), map, turn * h);
        }
    }
}

impl View<'_> {
    pub(super) fn place(&self, at: f64) -> Vec3 {
        self.motion.map_or(self.spin.pos, |m| m.position(self.spin.pos, at))
    }
}

fn moving_steps(dt: f64) -> usize {
    if dt > MOVING_STEP_S { ((dt / MOVING_STEP_S).ceil() as usize).clamp(1, 2048) } else { 1 }
}

fn pools_of(tissue: &Tissue, two: bool) -> TwoPool {
    if two { tissue.pools } else { Tissue::water(1.0, tissue.t1, tissue.t2, tissue.t2).pools }
}

/// Sine and cosine of a turn in cycles.
pub(super) fn turned(cycles: f64) -> (f64, f64) {
    (TAU * cycles).sin_cos()
}

/// Exact partial derivatives of the concomitant frequency `Concomitant::field_t(g, pos)` in Hz with
/// respect to the gradient `g` in T/m.
pub(super) fn concomitant_slope(c: Concomitant, [gx, gy, gz]: Vec3, [x, y, z]: Vec3) -> Vec3 {
    let (zx, zy) = (z - c.z0_m[0], z - c.z0_m[1]);
    let (a, b) = (c.alpha, 1.0 - c.alpha);
    let per_b0 = GAMMA_HZ_PER_T / c.b0_t;
    let along = [gx * zx - a * gz * x, gy * zy - b * gz * y];
    [zx * along[0], zy * along[1], -a * x * along[0] - b * y * along[1]].map(|v| v * per_b0)
}
