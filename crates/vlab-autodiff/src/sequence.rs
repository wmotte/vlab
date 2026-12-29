//! Differentiable MRI sequence types, parameterisation, spin ensembles, and submodule wiring.
//!
//! Submodules:
//! - `pulseq`: Pulseq `.seq` import (`from_pulseq`) and MD5-signed 1.5.0 export (`to_pulseq_text`).
//! - `affine`: Exact 6x6+6 affine event propagators and steady-state / implicit-adjoint solvers.
//! - `engine`: Cached two-phase forward & reverse-mode adjoint engine (`forward_cached`,
//!   `backward_from_cache`, `evaluate_forward`, `evaluate_and_vjp`).

mod affine;
mod engine;
mod pulseq;

pub(crate) use engine::KEEP_ALL_CYCLES;

pub use engine::{
    BackwardOptions, ForwardCache, ReadoutAdjoints, backward_from_cache, evaluate_and_vjp,
    evaluate_forward, forward_cached,
};

use super::bloch::Lineshape;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::RfUse;

/// One finite-duration RF pulse event in a differentiable sequence.
#[derive(Clone, Debug)]
pub struct RfEventDiff {
    /// Base complex waveform `(Bx, By)` in tesla and sample duration `dt` in seconds.
    pub rf: Rf,
    /// Dimensionless amplitude multiplier (scales flip angle linearly).
    pub scale: f64,
    /// Additional RF phase offset in radians.
    pub phase_rad: f64,
    /// Carrier frequency offset in Hz (Pulseq `+f` sign: `+f` excites spins `+f` Hz above centre).
    pub freq_hz: f64,
    /// Optional constant gradient during the pulse, in Hz/m along `(x, y, z)`.
    pub grad_hz_per_m: [f64; 3],
    /// Purpose of the pulse (used when exporting to Pulseq).
    pub use_: RfUse,
}

impl RfEventDiff {
    pub fn block(duration_s: f64, flip_deg: f64, phase_rad: f64, use_: RfUse) -> Self {
        let rf = vlab_primitives::pulse::block(duration_s, flip_deg);
        RfEventDiff { rf, scale: 1.0, phase_rad, freq_hz: 0.0, grad_hz_per_m: [0.0; 3], use_ }
    }

    /// Total duration of this pulse in seconds.
    pub fn duration(&self) -> f64 {
        self.rf.duration()
    }

    /// RF energy integral `int |B1(t)|^2 dt` in T^2 s, including `scale`.
    pub fn energy(&self) -> f64 {
        self.rf.energy() * self.scale * self.scale
    }

    /// True if the pulse has a non-zero constant gradient during RF.
    #[inline]
    pub fn is_selective(&self) -> bool {
        self.grad_hz_per_m.iter().any(|&g| g != 0.0)
    }

    /// Returns the base waveform rotated by `phase_rad`.
    pub(super) fn rotated_rf(&self) -> Rf {
        if self.phase_rad == 0.0 {
            return self.rf.clone();
        }
        let (s, c) = self.phase_rad.sin_cos();
        Rf {
            dt: self.rf.dt,
            b1: self.rf.b1.iter().map(|&(x, y)| (x * c - y * s, x * s + y * c)).collect(),
        }
    }
}

/// Free-evolution interval with duration and gradient moment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FreeEvent {
    /// Duration in seconds (must be >= 0).
    pub duration_s: f64,
    /// Integrated gradient moment in cycles/m along `(x, y, z)`.
    #[serde(default)]
    pub moment_cycles_per_m: [f64; 3],
}

/// Signal readout event (records complex transverse magnetisation and longitudinal Mz).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadoutEvent {
    /// Receiver demodulation phase in radians.
    #[serde(default)]
    pub phase_rad: f64,
    /// k-space position demodulated out of spatial phase, in cycles/m.
    #[serde(default)]
    pub demod_k: [f64; 3],
}

/// One event in a differentiable MRI sequence.
#[derive(Clone, Debug)]
pub enum DiffEvent {
    Rf(RfEventDiff),
    Free(FreeEvent),
    Readout(ReadoutEvent),
}

/// A differentiable MRI sequence (one TR / cycle).
#[derive(Clone, Debug)]
pub struct DiffSequence {
    pub events: Vec<DiffEvent>,
    /// Voxel size `(dx, dy, dz)` in metres.
    pub voxel_m: [f64; 3],
    /// Voxels along each axis over which the spins spread: 1, or as many as an excited slice needs.
    /// The signal is in units of one voxel, as in `vlab signal`.
    pub span: [f64; 3],
}

impl DiffSequence {
    pub fn new(events: Vec<DiffEvent>) -> Self {
        DiffSequence { events, voxel_m: [1e-3, 1e-3, 1e-3], span: [1.0; 3] }
    }

    /// Size in metres of the region with spins.
    pub fn region_m(&self) -> [f64; 3] {
        std::array::from_fn(|a| self.voxel_m[a] * self.span[a])
    }

    /// Validate that all event parameters are finite and physically well-formed.
    pub fn validate(&self) -> Result<(), Error> {
        if self.voxel_m.iter().chain(&self.span).any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(Kind::Usage.error("voxel dimensions and spans must be positive and finite"));
        }
        for (i, ev) in self.events.iter().enumerate() {
            match ev {
                DiffEvent::Rf(r) => {
                    if !r.rf.dt.is_finite()
                        || r.rf.dt <= 0.0
                        || !r.scale.is_finite()
                        || !r.phase_rad.is_finite()
                        || !r.freq_hz.is_finite()
                        || r.grad_hz_per_m.iter().any(|v| !v.is_finite())
                        || r.rf.b1.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite())
                    {
                        return Err(Kind::Usage.error(format!("RF event {i} has invalid values")));
                    }
                }
                DiffEvent::Free(f) => {
                    if !f.duration_s.is_finite()
                        || f.duration_s < 0.0
                        || f.moment_cycles_per_m.iter().any(|v| !v.is_finite())
                    {
                        return Err(Kind::Usage.error(format!(
                            "Free event {i} must have non-negative finite duration and finite moments"
                        )));
                    }
                }
                DiffEvent::Readout(ro) => {
                    if !ro.phase_rad.is_finite() || ro.demod_k.iter().any(|v| !v.is_finite()) {
                        return Err(
                            Kind::Usage.error(format!("Readout event {i} has non-finite values"))
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Longest time from a pulse to a readout before the next pulse, also across the cycle border.
    pub(crate) fn longest_wait_s(&self) -> f64 {
        let (mut since, mut longest) = (0.0_f64, 0.0_f64);
        for event in self.events.iter().chain(&self.events) {
            match event {
                DiffEvent::Rf(_) => since = 0.0,
                DiffEvent::Free(f) => since += f.duration_s,
                DiffEvent::Readout(_) => longest = longest.max(since),
            }
        }
        longest
    }

    /// Whether spins at different places behave differently.
    pub fn depends_on_place(&self) -> bool {
        self.events.iter().any(|event| match event {
            DiffEvent::Rf(r) => r.is_selective(),
            DiffEvent::Free(f) => f.moment_cycles_per_m.iter().any(|&m| m != 0.0),
            DiffEvent::Readout(_) => false,
        })
    }

    pub fn readout_count(&self) -> usize {
        self.events.iter().filter(|e| matches!(e, DiffEvent::Readout(_))).count()
    }

    /// Total cycle duration (TR) in seconds.
    pub fn duration_s(&self) -> f64 {
        self.events
            .iter()
            .map(|e| match e {
                DiffEvent::Rf(r) => r.duration(),
                DiffEvent::Free(f) => f.duration_s,
                DiffEvent::Readout(_) => 0.0,
            })
            .sum()
    }

    /// Total RF energy `sum_p int |B1_p(t)|^2 dt` over one cycle, in T^2 s.
    pub fn rf_energy_t2_s(&self) -> f64 {
        self.events
            .iter()
            .map(|e| match e {
                DiffEvent::Rf(r) => r.energy(),
                _ => 0.0,
            })
            .sum()
    }

    /// Mean head SAR in W/kg for a coil with `sar_factor` in W/kg/uT^2.
    pub fn mean_sar_w_per_kg(&self, sar_factor: f64) -> f64 {
        let tr = self.duration_s();
        if tr <= 0.0 {
            return 0.0;
        }
        let b1_rms_sq_ut2 = (self.rf_energy_t2_s() / tr) * 1e12;
        sar_factor * b1_rms_sq_ut2
    }
}

/// Which scalar parameter in a `DiffSequence` is exposed for differentiation / optimisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ParamKind {
    RfScale { event: usize },
    RfPhase { event: usize },
    RfFreq { event: usize },
    RfB1Sample { event: usize, sample: usize, axis: usize },
    FreeDuration { event: usize },
    FreeMoment { event: usize, axis: usize },
    ReadoutPhase { event: usize },
}

/// A named, bounded optimisation parameter in a `DiffSequence`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "ParamFields")]
pub struct ParamSpec {
    pub name: String,
    #[serde(flatten)]
    pub kind: ParamKind,
    pub lower: f64,
    pub upper: f64,
}

/// `ParamSpec` as it stands in a file. What is not of the parameter itself goes to its kind, which
/// refuses a name it does not know.
#[derive(Deserialize)]
struct ParamFields {
    name: String,
    lower: f64,
    upper: f64,
    #[serde(flatten)]
    kind: serde_json::Map<String, serde_json::Value>,
}

impl TryFrom<ParamFields> for ParamSpec {
    type Error = String;

    fn try_from(f: ParamFields) -> Result<Self, String> {
        let kind = serde_json::from_value(f.kind.into())
            .map_err(|e| format!("parameter '{}': {e}", f.name))?;
        Ok(ParamSpec { name: f.name, kind, lower: f.lower, upper: f.upper })
    }
}

impl DiffSequence {
    /// Validate that all parameter specs refer to existing events with finite `lower <= upper`.
    pub fn validate_params(&self, specs: &[ParamSpec]) -> Result<(), Error> {
        let mut seen = std::collections::HashSet::new();
        for s in specs {
            if !seen.insert(s.kind) {
                return Err(Kind::Usage
                    .error(format!("parameter '{}' sets the same value as another one", s.name)));
            }
            if !s.lower.is_finite() || !s.upper.is_finite() || s.lower > s.upper {
                return Err(Kind::Usage.error(format!(
                    "parameter '{}' has invalid bounds [{}, {}]",
                    s.name, s.lower, s.upper
                )));
            }
            if matches!(s.kind, ParamKind::FreeDuration { .. }) && s.lower < 0.0 {
                return Err(Kind::Usage.error(format!(
                    "duration parameter '{}' lower bound must be non-negative",
                    s.name
                )));
            }
        }
        let _ = self.get_params(specs)?;
        Ok(())
    }

    /// Extract the current flat parameter vector `theta` matching `specs`.
    pub fn get_params(&self, specs: &[ParamSpec]) -> Result<Vec<f64>, Error> {
        specs
            .iter()
            .map(|s| match s.kind {
                ParamKind::RfScale { event } => match self.events.get(event) {
                    Some(DiffEvent::Rf(r)) => Ok(r.scale),
                    _ => Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfPhase { event } => match self.events.get(event) {
                    Some(DiffEvent::Rf(r)) => Ok(r.phase_rad),
                    _ => Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfFreq { event } => match self.events.get(event) {
                    Some(DiffEvent::Rf(r)) => Ok(r.freq_hz),
                    _ => Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfB1Sample { event, sample, axis } => match self.events.get(event) {
                    Some(DiffEvent::Rf(r)) if sample < r.rf.b1.len() && axis < 2 => {
                        Ok(if axis == 0 { r.rf.b1[sample].0 } else { r.rf.b1[sample].1 })
                    }
                    _ => Err(Kind::Usage.error(format!(
                        "invalid RfB1Sample(event={event}, sample={sample}, axis={axis})"
                    ))),
                },
                ParamKind::FreeDuration { event } => match self.events.get(event) {
                    Some(DiffEvent::Free(f)) => Ok(f.duration_s),
                    _ => Err(Kind::Usage.error(format!("event {event} is not a Free event"))),
                },
                ParamKind::FreeMoment { event, axis } => match self.events.get(event) {
                    Some(DiffEvent::Free(f)) if axis < 3 => Ok(f.moment_cycles_per_m[axis]),
                    _ => Err(Kind::Usage
                        .error(format!("invalid FreeMoment(event={event}, axis={axis})"))),
                },
                ParamKind::ReadoutPhase { event } => match self.events.get(event) {
                    Some(DiffEvent::Readout(r)) => Ok(r.phase_rad),
                    _ => Err(Kind::Usage.error(format!("event {event} is not a Readout event"))),
                },
            })
            .collect()
    }

    /// Return a copy of this sequence with `theta` written into the specified parameters.
    pub fn with_params(&self, specs: &[ParamSpec], theta: &[f64]) -> Result<Self, Error> {
        if specs.len() != theta.len() {
            return Err(Kind::Usage.error(format!(
                "parameter vector length {} does not match {} specs",
                theta.len(),
                specs.len()
            )));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(Kind::Usage.error("parameter vector contains non-finite values"));
        }
        let mut out = self.clone();
        for (spec, &val) in specs.iter().zip(theta) {
            match spec.kind {
                ParamKind::RfScale { event } => match out.events.get_mut(event) {
                    Some(DiffEvent::Rf(r)) => r.scale = val,
                    _ => return Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfPhase { event } => match out.events.get_mut(event) {
                    Some(DiffEvent::Rf(r)) => r.phase_rad = val,
                    _ => return Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfFreq { event } => match out.events.get_mut(event) {
                    Some(DiffEvent::Rf(r)) => r.freq_hz = val,
                    _ => return Err(Kind::Usage.error(format!("event {event} is not an RF event"))),
                },
                ParamKind::RfB1Sample { event, sample, axis } => match out.events.get_mut(event) {
                    Some(DiffEvent::Rf(r)) if sample < r.rf.b1.len() && axis < 2 => {
                        if axis == 0 {
                            r.rf.b1[sample].0 = val;
                        } else {
                            r.rf.b1[sample].1 = val;
                        }
                    }
                    _ => {
                        return Err(Kind::Usage.error(format!(
                            "invalid RfB1Sample(event={event}, sample={sample}, axis={axis})"
                        )));
                    }
                },
                ParamKind::FreeDuration { event } => match out.events.get_mut(event) {
                    Some(DiffEvent::Free(f)) => f.duration_s = val.max(0.0),
                    _ => {
                        return Err(Kind::Usage.error(format!("event {event} is not a Free event")));
                    }
                },
                ParamKind::FreeMoment { event, axis } => match out.events.get_mut(event) {
                    Some(DiffEvent::Free(f)) if axis < 3 => f.moment_cycles_per_m[axis] = val,
                    _ => {
                        return Err(Kind::Usage
                            .error(format!("invalid FreeMoment(event={event}, axis={axis})")));
                    }
                },
                ParamKind::ReadoutPhase { event } => match out.events.get_mut(event) {
                    Some(DiffEvent::Readout(r)) => r.phase_rad = val,
                    _ => {
                        return Err(
                            Kind::Usage.error(format!("event {event} is not a Readout event"))
                        );
                    }
                },
            }
        }
        Ok(out)
    }

    /// Extract flat gradient vector matching `specs` from a `SequenceGrad`.
    pub fn extract_grad(&self, specs: &[ParamSpec], grad: &SequenceGrad) -> Vec<f64> {
        specs
            .iter()
            .map(|s| match s.kind {
                ParamKind::RfScale { event } => grad.rf_scale[event],
                ParamKind::RfPhase { event } => grad.rf_phase[event],
                ParamKind::RfFreq { event } => grad.rf_freq[event],
                ParamKind::RfB1Sample { event, sample, axis } => {
                    let g = grad.rf_b1[event][sample];
                    if axis == 0 { g.0 } else { g.1 }
                }
                ParamKind::FreeDuration { event } => grad.free_duration[event],
                ParamKind::FreeMoment { event, axis } => grad.free_moment[event][axis],
                ParamKind::ReadoutPhase { event } => grad.readout_phase[event],
            })
            .collect()
    }
}

/// One spin isochromat in a voxel ensemble.
#[derive(Clone, Copy, Debug)]
pub struct Spin {
    /// Position `(x, y, z)` in metres relative to voxel centre.
    pub pos_m: [f64; 3],
    /// Intrinsic frequency offset in Hz (Pulseq `+B0` sign; added to global `b0_hz`).
    pub df_hz: f64,
    /// Index into the unique frequency list (`0..n_freqs`), for sharing non-selective RF maps.
    pub freq_idx: usize,
    /// Quadrature weight (weights over the ensemble sum to 1).
    pub weight: f64,
}

/// Simulation settings for differentiable sequence evaluation.
#[derive(Clone, Copy, Debug)]
pub struct SimConfig {
    /// Number of spatial spins in the voxel (1 = single on-axis spin; e.g. 64 or 256 for spoilers).
    pub spins: usize,
    /// Frequencies per place for the Lorentzian spread of T2* (1 = ignore it). Up to `SHIFTS` places
    /// each take them a little further on, and fill in what the others leave out.
    pub t2star_points: usize,
    /// `None` = exact steady state (implicit function theorem); `Some(n)` = `n` cycles from rest (`n >= 1`).
    pub cycles: Option<usize>,
    /// Bound-pool MT lineshape (`Lorentz` or `SuperLorentz`).
    pub lineshape: Lineshape,
    /// Transmit field multiplier B1+.
    pub b1_scale: f64,
    /// Main field offset in Hz (Pulseq `+B0` sign).
    pub b0_hz: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            spins: 1,
            t2star_points: 1,
            cycles: None,
            lineshape: Lineshape::Lorentz,
            b1_scale: 1.0,
            b0_hz: 0.0,
        }
    }
}

impl SimConfig {
    pub fn validate(&self) -> Result<(), Error> {
        if self.cycles == Some(0) {
            return Err(Kind::Usage.error("cycles must be >= 1 (or null for steady state)"));
        }
        if self.spins == 0 || self.t2star_points == 0 {
            return Err(Kind::Usage.error("spins and t2star_points must be >= 1"));
        }
        if !self.b1_scale.is_finite() || !self.b0_hz.is_finite() {
            return Err(Kind::Usage.error("b1_scale and b0_hz must be finite"));
        }
        Ok(())
    }
}

/// Build deterministic spatial + optional Lorentzian T2* isochromat ensemble,
/// returning `(spins, unique_df_hz)`.
pub fn build_spins_with_freqs(
    voxel_m: [f64; 3],
    tissue: &Tissue,
    cfg: &SimConfig,
) -> (Vec<Spin>, Vec<f64>) {
    let n_pos = cfg.spins.max(1);
    let positions: Vec<[f64; 3]> = if n_pos == 1 {
        vec![[0.0, 0.0, 0.0]]
    } else {
        const G3: f64 = 1.220_744_084_605_759_6;
        let a = [1.0 / G3, 1.0 / (G3 * G3)];
        (0..n_pos)
            .map(|i| {
                let f = i as f64 + 0.5;
                let ux = f / n_pos as f64 - 0.5;
                let uy = (0.5 + a[0] * i as f64).fract() - 0.5;
                let uz = (0.5 + a[1] * i as f64).fract() - 0.5;
                [ux * voxel_m[0], uy * voxel_m[1], uz * voxel_m[2]]
            })
            .collect()
    };

    let freqs = t2star_nodes(tissue, cfg);
    let unique_df: Vec<f64> = freqs.iter().map(|&(df, _)| df).collect();
    let per_place = if freqs.len() == 1 { 1 } else { cfg.t2star_points };
    let shifts = freqs.len() / per_place;
    // The nodes of one place in all shifts have the weights of a whole.
    let mut out = Vec::with_capacity(n_pos * per_place);
    for (i, &pos_m) in positions.iter().enumerate() {
        for k in 0..per_place {
            let freq_idx = i % shifts * per_place + k;
            let (df_hz, weight) = freqs[freq_idx];
            out.push(Spin { pos_m, df_hz, freq_idx, weight });
        }
    }
    let total: f64 = out.iter().map(|s| s.weight).sum();
    for spin in &mut out {
        spin.weight /= total;
    }
    (out, unique_df)
}

/// Most shifted copies of the frequencies of one place.
const SHIFTS: usize = 32;

/// The frequencies in Hz of the T2* spread with their weights, copy after copy.
///
/// With `f = hwhm sinh(u)` the Lorentzian becomes `1 / cosh(u)`, for which equal steps in `u` are
/// the best rule, and the copies lie at equal parts of a step.
fn t2star_nodes(tissue: &Tissue, cfg: &SimConfig) -> Vec<(f64, f64)> {
    let r2_prime = r2_prime(tissue);
    if cfg.t2star_points <= 1 || r2_prime <= 1e-9 {
        return vec![(0.0, 1.0)];
    }
    let hwhm = r2_prime / (2.0 * PI);
    let shifts = cfg.spins.clamp(1, SHIFTS);
    let all = shifts * cfg.t2star_points;
    // Far enough for the tails, near enough for steps that still resolve the echo.
    let reach = 1.15 * (all as f64).ln();
    let step = 2.0 * reach / all as f64;
    (0..shifts)
        .flat_map(|s| (0..cfg.t2star_points).map(move |k| k * shifts + s))
        .map(|i| {
            let u = (i as f64 + 0.5) * step - reach;
            (hwhm * u.sinh(), 1.0 / u.cosh())
        })
        .collect()
}

fn r2_prime(tissue: &Tissue) -> f64 {
    (1.0 / tissue.t2star - 1.0 / tissue.t2).max(0.0)
}

/// Largest error of the T2* decay `exp(-t / T2')` up to `longest_s` with these settings.
pub(super) fn t2star_error(tissue: &Tissue, cfg: &SimConfig, longest_s: f64) -> f64 {
    let nodes = t2star_nodes(tissue, cfg);
    let total: f64 = nodes.iter().map(|n| n.1).sum();
    const TIMES: usize = 64;
    (1..=TIMES)
        .map(|i| {
            let t = longest_s * i as f64 / TIMES as f64;
            let sum: f64 = nodes.iter().map(|&(f, w)| w * (2.0 * PI * f * t).cos()).sum();
            (sum / total - (-r2_prime(tissue) * t).exp()).abs()
        })
        .fold(0.0, f64::max)
}

/// Build deterministic spatial + optional Lorentzian T2* isochromat ensemble.
pub fn build_spins(voxel_m: [f64; 3], tissue: &Tissue, cfg: &SimConfig) -> Vec<Spin> {
    build_spins_with_freqs(voxel_m, tissue, cfg).0
}

/// Forward evaluation output for one `(DiffSequence, Tissue, SimConfig)`.
#[derive(Clone, Debug)]
pub struct SequenceEval {
    /// Complex transverse signal `(re, im)` at each readout, scaled by `tissue.m0`.
    pub signals: Vec<(f64, f64)>,
    /// Mean longitudinal water magnetisation `Mz` at each readout (normalised, before `m0`).
    pub mz: Vec<f64>,
    /// Mean longitudinal bound-pool magnetisation `Bz` at each readout (1.0 if 1-pool).
    pub bz: Vec<f64>,
}

/// Reverse-mode gradients for every event and global parameter of a `DiffSequence`.
#[derive(Clone, Debug)]
pub struct SequenceGrad {
    pub rf_scale: Vec<f64>,
    pub rf_phase: Vec<f64>,
    pub rf_freq: Vec<f64>,
    /// Populated for RF events when `want_b1[event]` is true.
    pub rf_b1: Vec<Vec<(f64, f64)>>,
    pub free_duration: Vec<f64>,
    pub free_moment: Vec<[f64; 3]>,
    pub readout_phase: Vec<f64>,
    /// Sensitivity w.r.t. global `b1_scale`.
    pub b1_scale: f64,
    /// Sensitivity w.r.t. global `b0_hz` (Pulseq `+B0` sign).
    pub b0_hz: f64,
    /// Sensitivity w.r.t. water relaxation rates `(R1_water, R2_water)` in s.
    pub r1_water: f64,
    pub r2_water: f64,
}

impl SequenceGrad {
    pub fn zeros(seq: &DiffSequence, want_b1: &[bool]) -> Self {
        let n = seq.events.len();
        let rf_b1 = seq
            .events
            .iter()
            .enumerate()
            .map(|(i, e)| match e {
                DiffEvent::Rf(r) if want_b1.get(i).copied().unwrap_or(false) => {
                    vec![(0.0, 0.0); r.rf.b1.len()]
                }
                _ => Vec::new(),
            })
            .collect();
        SequenceGrad {
            rf_scale: vec![0.0; n],
            rf_phase: vec![0.0; n],
            rf_freq: vec![0.0; n],
            rf_b1,
            free_duration: vec![0.0; n],
            free_moment: vec![[0.0; 3]; n],
            readout_phase: vec![0.0; n],
            b1_scale: 0.0,
            b0_hz: 0.0,
            r1_water: 0.0,
            r2_water: 0.0,
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.rf_scale.iter_mut().zip(&other.rf_scale) {
            *a += *b;
        }
        for (a, b) in self.rf_phase.iter_mut().zip(&other.rf_phase) {
            *a += *b;
        }
        for (a, b) in self.rf_freq.iter_mut().zip(&other.rf_freq) {
            *a += *b;
        }
        for (a, b) in self.rf_b1.iter_mut().zip(&other.rf_b1) {
            for (x, y) in a.iter_mut().zip(b) {
                x.0 += y.0;
                x.1 += y.1;
            }
        }
        for (a, b) in self.free_duration.iter_mut().zip(&other.free_duration) {
            *a += *b;
        }
        for (a, b) in self.free_moment.iter_mut().zip(&other.free_moment) {
            for k in 0..3 {
                a[k] += b[k];
            }
        }
        for (a, b) in self.readout_phase.iter_mut().zip(&other.readout_phase) {
            *a += *b;
        }
        self.b1_scale += other.b1_scale;
        self.b0_hz += other.b0_hz;
        self.r1_water += other.r1_water;
        self.r2_water += other.r2_water;
    }
}
