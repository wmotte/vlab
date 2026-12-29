//! Derivatives of the simulated k-space with respect to the sequence and the phantom, for the general
//! Bloch and two-pool image engine of [`vlab_image`].
//!
//! Every spin goes once through the scan and once back (reverse mode), so the cost does not grow with
//! the number of controls:
//! - scale and phase of every RF event, and if asked for every sample of its waveform,
//! - scale of every gradient, also through a gradient model with eddy currents, concomitant fields,
//!   curved gradients and the b-matrix of the diffusion,
//! - duration of every block, with what it changes later on under motion and drift,
//! - maps of M0, B0 and B1 if asked for.
//!
//! `plan` holds what the spins share, `forward` the signal and `backward` the derivatives. What
//! the way back does not follow is refused when the plan is made.

mod backward;
mod forward;
mod plan;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_hardware::girf::GradientModel;
use vlab_image::{ImagePhantom, ImageSettings};
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use self::{
    backward::{Buffers, Grads, Layout},
    forward::Scratch,
    plan::Core,
};
use crate::{Objective, ObjectiveEval};

/// Continuous sequence controls applied to an arbitrary Pulseq [`Sequence`] prior to GIRF
/// filtering and general Bloch isochromat image simulation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageBlochControls {
    /// Per-RF-event `[amplitude_scale, phase_rad]` (`len == seq.rf.len()`).
    pub rf: Vec<[f64; 2]>,
    /// Optional per-block duration delta in seconds (`len == 0` or `seq.blocks.len()`).
    #[serde(default)]
    pub block_dt_s: Vec<f64>,
    /// Optional per-gradient-event amplitude scale (`len == 0` or `seq.gradients.len()`).
    #[serde(default)]
    pub grad_scale: Vec<f64>,
}

impl ImageBlochControls {
    /// Nominal identity controls (scale `1.0`, phase `0.0`, zero deltas) for `seq`.
    pub fn nominal(seq: &Sequence) -> Self {
        Self {
            rf: vec![[1.0, 0.0]; seq.rf.len()],
            block_dt_s: vec![0.0; seq.blocks.len()],
            grad_scale: vec![1.0; seq.gradients.len()],
        }
    }
}

/// Optional extra gradient outputs computed during the same $O(1)$ reverse-mode pass.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ImageBlochVjpOptions {
    /// Also compute per-sample RF waveform gradients `dL/d(bx_j, by_j)` in `T^-1` for every RF event.
    #[serde(default)]
    pub want_rf_wave: bool,
    /// Also compute per-voxel phantom sensitivities `dL/dM0`, `dL/dB0_hz`, and `dL/dB1_rel`.
    #[serde(default)]
    pub want_phantom_grad: bool,
}

/// Output of end-to-end forward + analytical reverse-mode sensitivity evaluation through the
/// general `vlab_image` Bloch / 2-pool MT isochromat simulator.
#[derive(Clone, Debug)]
pub struct ImageBlochEval {
    /// Forward simulated complex multi-coil k-space `[readout][coil]`.
    pub kspace: Vec<Vec<[f64; 2]>>,
    /// Exact sensitivities `dL/d(rf[i]) = [dL/dscale, dL/dphase_rad]`.
    pub grad_rf: Vec<[f64; 2]>,
    /// Exact sensitivities `dL/d(block_dt_s[b])` (empty when `controls.block_dt_s` is empty).
    pub grad_block_dt_s: Vec<f64>,
    /// Exact sensitivities `dL/d(grad_scale[g])` (empty when `controls.grad_scale` is empty).
    pub grad_grad_scale: Vec<f64>,
    /// Optional per-sample RF waveform sensitivities `dL/d(bx_j, by_j)` (`T^-1`), populated when
    /// `options.want_rf_wave` is true.
    pub grad_rf_wave: Vec<Vec<[f64; 2]>>,
    /// Optional per-voxel `dL/dM0` (populated when `options.want_phantom_grad` is true).
    pub grad_m0: Vec<f64>,
    /// Optional per-voxel `dL/dB0_hz` (populated when `options.want_phantom_grad` is true).
    pub grad_b0_hz: Vec<f64>,
    /// Optional per-voxel `dL/dB1_rel` (populated when `options.want_phantom_grad` is true).
    pub grad_b1_rel: Vec<f64>,
}

/// Apply continuous [`ImageBlochControls`] to a Pulseq [`Sequence`], returning the perturbed
/// sequence ready for optional GIRF filtering and `simulate_image`.
pub fn apply_image_bloch_controls(
    seq: &Sequence,
    controls: &ImageBlochControls,
) -> Result<Sequence, Error> {
    if controls.rf.len() != seq.rf.len() {
        return Err(Kind::Usage.error(format!(
            "ImageBlochControls::rf length ({}) must match seq.rf.len() ({})",
            controls.rf.len(),
            seq.rf.len()
        )));
    }
    if !controls.block_dt_s.is_empty() && controls.block_dt_s.len() != seq.blocks.len() {
        return Err(Kind::Usage.error("block_dt_s length must be 0 or match seq.blocks.len()"));
    }
    if !controls.grad_scale.is_empty() && controls.grad_scale.len() != seq.gradients.len() {
        return Err(Kind::Usage.error("grad_scale length must be 0 or match seq.gradients.len()"));
    }
    let mut out = seq.clone();
    for (ri, (ev, &[scale, phase])) in out.rf.iter_mut().zip(&controls.rf).enumerate() {
        if !scale.is_finite() || !phase.is_finite() {
            return Err(Kind::Usage.error("non-finite RF control in ImageBlochControls"));
        }
        let (sp, cp) = phase.sin_cos();
        for b1 in &mut ev.rf.b1 {
            let (x, y) = (b1.0 * scale, b1.1 * scale);
            *b1 = (x * cp - y * sp, x * sp + y * cp);
        }
        if let Some(channels) = out.ptx_rf_waves.get_mut(&ri) {
            for wave in channels {
                for b1 in wave {
                    let (x, y) = (b1.0 * scale, b1.1 * scale);
                    *b1 = (x * cp - y * sp, x * sp + y * cp);
                }
            }
        }
    }
    for (blk, &dt) in out.blocks.iter_mut().zip(&controls.block_dt_s) {
        if !dt.is_finite() {
            return Err(Kind::Usage.error("non-finite block_dt_s control"));
        }
        let new_dur = blk.duration + dt;
        if new_dur <= 0.0 {
            return Err(Kind::Usage.error("block duration became <= 0 after block_dt_s delta"));
        }
        blk.duration = new_dur;
    }
    for (grad, &sc) in out.gradients.iter_mut().zip(&controls.grad_scale) {
        if !sc.is_finite() {
            return Err(Kind::Usage.error("non-finite grad_scale control"));
        }
        for (_, amp) in grad.iter_mut() {
            *amp *= sc;
        }
    }
    Ok(out)
}

/// Evaluate forward multi-coil k-space and exact analytical $O(1)$ reverse-mode sensitivities
/// through the complete general [`vlab_image`] Bloch / 2-pool MT isochromat simulator —
/// supporting 3D motion & flow, measured/parametric GIRF & B0 eddy currents, nonlinear fields,
/// concomitant Maxwell fields, diffusion, susceptibility dipoles, and multi-coil maps.
///
/// `bar_kspace[readout][coil]` holds `[dL/d(Re y), dL/d(Im y)]` of any real scalar loss `L(kspace)`.
pub fn image_bloch_forward_vjp(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
    bar_kspace: &[Vec<[f64; 2]>],
) -> Result<ImageBlochEval, Error> {
    image_bloch_forward_vjp_with_options(
        seq,
        phantom,
        settings,
        girf,
        controls,
        bar_kspace,
        ImageBlochVjpOptions::default(),
    )
}

/// Extended entry point for analytical $O(1)$ reverse-mode Bloch image differentiation with
/// optional per-sample RF waveform gradients (`want_rf_wave`) and per-voxel phantom sensitivities
/// (`want_phantom_grad`).
pub fn image_bloch_forward_vjp_with_options(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
    bar_kspace: &[Vec<[f64; 2]>],
    options: ImageBlochVjpOptions,
) -> Result<ImageBlochEval, Error> {
    let (ev, _) = image_bloch_core(
        seq,
        phantom,
        settings,
        girf,
        controls,
        AdjointSource::Direct(bar_kspace),
        options,
    )?;
    Ok(ev)
}

enum AdjointSource<'a> {
    Direct(&'a [Vec<[f64; 2]>]),
    MseTarget(&'a [Vec<[f64; 2]>]),
}

fn image_bloch_core(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    girf: Option<&GradientModel>,
    controls: &ImageBlochControls,
    source: AdjointSource<'_>,
    options: ImageBlochVjpOptions,
) -> Result<(ImageBlochEval, f64), Error> {
    let core = Core::new(seq, phantom, settings, girf, controls, options)?;
    let (bar, loss) = match source {
        AdjointSource::Direct(bar) => (flat(&core, bar, "bar_kspace")?, 0.0),
        AdjointSource::MseTarget(target) => {
            let target = flat(&core, target, "target_kspace")?;
            let mut bar = signal(&core);
            for (s, t) in bar.as_flattened_mut().iter_mut().zip(target.as_flattened()) {
                *s -= t;
            }
            let loss = bar.as_flattened().iter().fold(0.0, |sum, d| sum + 0.5 * d * d);
            (bar, loss)
        }
    };
    let layout = Layout::new(&core);
    let fresh = || (Grads::new(&core, &layout), Buffers::default());
    let mut grads = (core.plan.spins.par_iter())
        .fold(fresh, |(mut grads, mut buffers), spin| {
            let view = core.view(spin);
            let Buffers { scratch, marks, .. } = &mut buffers;
            core.forward(&view, scratch, Some(marks), &mut grads.kspace);
            core.backward(&view, &layout, &bar, &mut buffers, &mut grads);
            (grads, buffers)
        })
        .map(|(grads, _)| grads)
        .reduce_with(Grads::merge)
        .expect("the phantom has spins");
    grads.finish_grad_scale(&core, &layout)?;
    Ok((
        ImageBlochEval {
            kspace: grads.kspace.chunks(core.plan.coils).map(<[_]>::to_vec).collect(),
            grad_rf: grads.rf,
            grad_block_dt_s: grads.block_dt,
            grad_grad_scale: grads.grad_scale,
            grad_rf_wave: grads.rf_wave,
            grad_m0: grads.m0,
            grad_b0_hz: grads.b0_hz,
            grad_b1_rel: grads.b1_rel,
        },
        loss,
    ))
}

/// Check the shape of k-space data and put the coils of all samples behind each other.
fn flat(core: &Core<'_>, rows: &[Vec<[f64; 2]>], label: &str) -> Result<Vec<[f64; 2]>, Error> {
    if rows.len() != core.n_samples {
        return Err(Kind::Usage.error(format!(
            "{label} readout count ({}) != simulated kspace ({})",
            rows.len(),
            core.n_samples
        )));
    }
    if rows.iter().any(|row| row.len() != core.plan.coils) {
        return Err(Kind::Usage.error(format!("{label} coil count mismatch")));
    }
    let all = rows.concat();
    if all.as_flattened().iter().any(|v| !v.is_finite()) {
        return Err(Kind::Usage.error(format!("{label} contains non-finite values")));
    }
    Ok(all)
}

/// The signal alone: `[sample * coils + coil]`.
fn signal(core: &Core<'_>) -> Vec<[f64; 2]> {
    let zeros = || vec![[0.0; 2]; core.n_samples * core.plan.coils];
    (core.plan.spins.par_iter())
        .fold(
            || (zeros(), Scratch::default()),
            |(mut kspace, mut scratch), spin| {
                core.forward(&core.view(spin), &mut scratch, None, &mut kspace);
                (kspace, scratch)
            },
        )
        .map(|(kspace, _)| kspace)
        .reduce(zeros, |mut a, b| {
            for (a, b) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
                *a += b;
            }
            a
        })
}

/// Ready-to-optimize [`Objective`] minimizing k-space MSE `0.5 * ||y(x) - target_kspace||^2`
/// through the general Bloch / 2-pool MT isochromat image simulator in a single $O(1)$ forward +
/// reverse-mode pass per evaluation (with motion, flow, GIRF, and nonlinear fields).
pub struct ImageBlochProblem<'a> {
    pub seq: &'a Sequence,
    pub phantom: &'a ImagePhantom,
    pub settings: ImageSettings,
    pub girf: Option<&'a GradientModel>,
    /// Block durations and gradient scales to keep; the RF controls are those that vary.
    pub fixed: ImageBlochControls,
    pub target_kspace: Vec<Vec<[f64; 2]>>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl ImageBlochProblem<'_> {
    fn unpack_rf(&self, x: &[f64]) -> ImageBlochControls {
        let n_rf = self.seq.rf.len();
        let rf = (0..n_rf).map(|i| [x[2 * i], x[2 * i + 1]]).collect();
        ImageBlochControls { rf, ..self.fixed.clone() }
    }
}

impl Objective for ImageBlochProblem<'_> {
    fn dim(&self) -> usize {
        2 * self.seq.rf.len()
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        self.lower.iter().copied().zip(self.upper.iter().copied()).collect()
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        let ctrl = self.unpack_rf(x);
        // Compiles the sequence, GIRF, spins, and relaxation operators ONCE and runs forward +
        // exact O(1) reverse-mode VJP over the shared compiled plan.
        let (ev, loss) = image_bloch_core(
            self.seq,
            self.phantom,
            &self.settings,
            self.girf,
            &ctrl,
            AdjointSource::MseTarget(&self.target_kspace),
            ImageBlochVjpOptions::default(),
        )?;
        let mut grad = Vec::with_capacity(self.dim());
        for &[gs, gp] in &ev.grad_rf {
            grad.push(gs);
            grad.push(gp);
        }
        Ok(ObjectiveEval { loss, objective: loss, penalty: 0.0, grad })
    }
}

#[cfg(test)]
mod tests;
