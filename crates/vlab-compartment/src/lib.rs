//! Multi-compartment Bloch-Torrey-McConnell simulator in continuous 3D-q EPG-X.
//!
//! One unified physical engine that covers:
//! - anisotropic diffusion and pseudo-diffusion (Bloch-Torrey) under arbitrary Pulseq gradients,
//! - coherent flow and first gradient moments (m1) across spin echoes and stimulated echoes,
//! - water-water exchange (both longitudinal and transverse, e.g. blood-brain barrier and myelin),
//! - magnetisation transfer between arbitrary water compartments and bound pools (Lorentz or
//!   Super-Lorentz absorption lineshapes) during finite-duration RF pulses,
//! - compartment-specific chemical/susceptibility frequency offsets and T2* dephasing,
//! - chemical exchange saturation transfer (CEST) and spin-lock (T1rho): a solute is a small water
//!   compartment with its own frequency that exchanges with the bulk water, also during a pulse,
//! - restricted diffusion in spheres and cylinders (cell bodies, wide axons) in the Gaussian phase
//!   approximation, with the memory of earlier gradients carried along every pathway,
//! - coherent summation of all echoes arriving inside the voxel readout window.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    f64::consts::PI,
    path::Path,
};
use vlab_primitives::GAMMA;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::lanes::Num;
use vlab_primitives::linalg::{C64, dot3};
use vlab_primitives::mt;
#[cfg(test)]
use vlab_primitives::pulse::Rf;
use vlab_pulseq::seq::Sequence;
use vlab_solvers::signal::Program;

mod accuracy;
mod expm;
mod groups;
pub mod ihmt;
pub mod kinetics;
mod matrix;
mod model;
mod presets;
mod rf;
mod spread;
mod states;
#[cfg(test)]
mod tests;
mod timeline;
mod train;
mod walls;

use accuracy::{Estimate, refined_limit};
use expm::{Asking, Evolution, ExpAsk, ExpCache, Exponentials, any_exceeds, exp_pair, expm_real};
#[cfg(test)]
use expm::{EXP_CACHE_TRIAL, expm_complex, expm_small, matmul_complex};
use groups::{IndependentPart, PoolGroups, parts_equivalent, split_independent};
use matrix::Split;
use model::z_axis;
pub use model::{
    BoundExchange, BoundPool, Lineshape, Restriction, Shape, VoxelModel, WaterExchange, WaterPool,
};
pub use presets::*;
use rf::{RfOp, RfPlan, build_rf_op};
use states::{FreeEnv, FreeStep, Scratch, States, apply_free, apply_rf};
use timeline::{GradSeg, StepOp, Stretch, Timeline};
#[cfg(test)]
use timeline::{MOST_PARTS, STRONG_ANGLE, STRONG_TIME, cut_for_t2_prime, cut_pulse};
#[cfg(test)]
use walls::{Fading, WALL_OWN, bessel_j, wall_modes};
use walls::{WallStep, Walls};

// ---------------------------------------------------------------------------
// Continuous 3D-q EPG-X state & evolution
// ---------------------------------------------------------------------------

/// Quantised coherence key `(kx, ky, kz, tau_d, memory)`. The last number stands for the memory
/// of earlier gradients that restricted water carries, see `Walls::hash`; it is zero without
/// restricted compartments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key([i64; 5]);

impl Key {
    const ZERO: Key = Key([0; 5]);

    fn from_state(q: Vec3, tau_d: f64, memory: i64, voxel: &Vec3) -> Self {
        let inv_2pi = 1.0 / (2.0 * PI);
        Key([
            (q[0] * inv_2pi * voxel[0] * 1e4).round() as i64,
            (q[1] * inv_2pi * voxel[1] * 1e4).round() as i64,
            (q[2] * inv_2pi * voxel[2] * 1e4).round() as i64,
            (tau_d * 1e6).round() as i64,
            memory,
        ])
    }

    fn with_memory(self, memory: i64) -> Self {
        Key([self.0[0], self.0[1], self.0[2], self.0[3], memory])
    }

    /// True for every key without a wavevector or dephasing time, whatever its memory.
    fn is_uniform(&self) -> bool {
        self.0[..4] == [0; 4]
    }

    fn neg(self) -> Self {
        Key(self.0.map(i64::wrapping_neg))
    }

    /// Longitudinal magnetisation is a real number everywhere in the voxel, so what is stored under
    /// one key is the conjugate of what is stored under the opposite key. Only the half where the
    /// wavevector and time come after zero is kept, and this is the other half.
    fn is_mirrored(&self) -> bool {
        self.0[..4] < [0; 4][..]
    }

    /// The stored part of this key also stands for that of the opposite key. Without a wavevector
    /// or time both are kept: there the memory alone tells them apart, and it changes as it fades.
    fn stands_for_two(&self) -> bool {
        self.0[..4] > [0; 4][..]
    }
}

/// A nonnegative diagonal alone does not exclude negative diffusion along
/// an oblique axis. Pivot on the largest diagonal and check the remaining
/// two eigenvalues by way of the normalised 2x2 Schur complement.
fn positive_semidefinite(d: &[[f64; 3]; 3]) -> bool {
    let scale = d.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return true;
    }
    let k = (0..3).max_by(|&i, &j| d[i][i].total_cmp(&d[j][j])).unwrap();
    let pivot = d[k][k] / scale;
    let tol = 32.0 * f64::EPSILON;
    if pivot < 1.0 - tol {
        return false;
    }
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let schur =
        |a: usize, b: usize| d[a][b] / scale - (d[a][k] / scale) * (d[b][k] / scale) / pivot;
    let (x, y, z) = (schur(i, i), schur(j, j), schur(i, j));
    x + y + 2.0 * tol >= (x - y).hypot(2.0 * z)
}

#[inline]
fn quad_form(q: Vec3, d: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            sum += q[i] * d[i][j] * q[j];
        }
    }
    sum.max(0.0)
}

/// Exact 3-point Gauss-Legendre nodes and weights on `[0, 1]` (exact for degree <= 5).
const GL3_X: [f64; 3] =
    [0.5 * (1.0 - 0.774_596_669_241_483_4), 0.5, 0.5 * (1.0 + 0.774_596_669_241_483_4)];
const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

fn add_exchange(a: &mut [C64], model: &VoxelModel, n: usize, dt: f64) {
    for ex in &model.water_exchange {
        let k_ft = ex.rate * dt;
        let k_tf = k_ft * model.water[ex.from].fraction / model.water[ex.to].fraction;
        a[ex.from * n + ex.from].re -= k_ft;
        a[ex.to * n + ex.from].re += k_ft;
        a[ex.to * n + ex.to].re -= k_tf;
        a[ex.from * n + ex.to].re += k_tf;
    }
}

/// Exchange of the bound pools, which come after the water in `a`.
fn add_bound_exchange(a: &mut [C64], model: &VoxelModel, n: usize, dt: f64) {
    let c = model.water.len();
    for ex in &model.bound_exchange {
        let k_bw = ex.rate_bound_to_water * dt;
        let k_wb = k_bw * model.bound[ex.bound].pool_ratio / model.water[ex.water].fraction;
        let bi = c + ex.bound;
        let wi = ex.water;
        a[bi * n + bi].re -= k_bw;
        a[wi * n + bi].re += k_bw;
        a[wi * n + wi].re -= k_wb;
        a[bi * n + wi].re += k_wb;
    }
}

const EXCHANGE_STEP: f64 = 125e-6;

/// Diffusion weighting varies during a gradient. Its diagonal generator
/// need not commute with exchange, even when its integral is exact.
/// The tighter step is checked against continuous integration in test_physics.py. Two pools
/// without walls do without it: `FreeStep::prepare_pair` corrects for the change within a step.
fn substeps(seg: &GradSeg, model: &VoxelModel) -> usize {
    if seg.is_zero() {
        return 1;
    }
    let pair = model.water.len() == 2 && model.water.iter().all(|w| w.restriction.is_none());
    let limit = if !model.exchanges_different_tensors() {
        1e-3
    } else if pair {
        // Fast exchange asks for shorter parts: the error grows with rate times length.
        let rate: f64 = (model.water_exchange.iter())
            .map(|ex| ex.rate * (1.0 + model.water[ex.from].fraction / model.water[ex.to].fraction))
            .sum();
        (0.5 / rate).min(1e-3)
    } else {
        EXCHANGE_STEP
    };
    (seg.dt / limit).ceil().max(1.0) as usize
}

/// Refuses exchange so fast that the steps under the gradients would fill the memory.
fn check_substeps(tl: &Timeline, model: &VoxelModel) -> Result<(), Error> {
    const MOST_SUBSTEPS: usize = 1 << 18;
    let mut count = 0usize;
    for op in &tl.ops {
        if let StepOp::Free(segs) = op
            && !model.water_exchange.is_empty()
        {
            count = segs.iter().fold(count, |n, seg| n.saturating_add(substeps(seg, model)));
        }
    }
    if count > MOST_SUBSTEPS {
        return Err(Kind::Refused.error(format!(
            "exchange this fast between pools that diffuse differently takes {count} steps under \
             the gradients, at most {MOST_SUBSTEPS}; merge the pools into one"
        )));
    }
    Ok(())
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0 - (PI * x).powi(2) / 6.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Simulation settings for `compartment::simulate`.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub b1: f64,
    /// Off-resonance in Hz, counted as in `signal::Settings::b0` and in Pulseq: how far the Larmor
    /// frequency lies above the centre frequency. `bloch` counts the other way, so `simulate`
    /// turns the sign once.
    pub b0: f64,
    /// Number of cycles from rest; `None` iterates until steady state converges.
    pub cycles: Option<usize>,
    /// Remove the k-space point phase at readout (true = tissue signal at echo centre).
    pub demodulate: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { b1: 1.0, b0: 0.0, cycles: None, demodulate: true }
    }
}

/// Output of `compartment::simulate`: total signal and per-compartment breakdown.
#[derive(Clone, Debug)]
pub struct Output {
    /// Total voxel transverse signal `[real, imag]` per readout (scaled by `model.m0`).
    pub total: Vec<(f64, f64)>,
    /// The same for the voxel at each place of `Experiment::at_places`, per readout.
    pub places: Vec<Vec<(f64, f64)>>,
    /// Per-water-compartment transverse signal `[real, imag]` per readout (scaled by `model.m0`).
    pub compartments: Vec<Vec<(f64, f64)>>,
    /// Per-water-compartment longitudinal magnetisation, averaged over the voxel, at each readout.
    pub longitudinal: Vec<Vec<f64>>,
    /// Per-bound-pool longitudinal magnetisation, averaged over the voxel, at each readout.
    pub bound_mz: Vec<Vec<f64>>,
    /// Largest `q * radius` that the transverse magnetisation of a restricted compartment
    /// reached; zero without such compartments. The Gaussian phase approximation behind
    /// `Restriction` is a low-`q` expansion: for a sphere long after narrow pulses it is 0.3% off
    /// at `q * radius = 1` and 5% at 2, and it misses the diffraction minimum near 4.5.
    pub wall_reach: f64,
    /// Approximations that preclude using this signal in a design score.
    pub warnings: Vec<&'static str>,
    /// Approximations of a measured size. The outcome stands; whoever uses it should mention them.
    pub notes: Vec<&'static str>,
    /// Whether discarded EPG pathways stayed within `MOST_LOST` (0.1%) of peak signal.
    pub converged: bool,
    /// Upper bound on transverse signal lost to state-limit pruning (same units as `total`).
    pub missing_envelope: f64,
    /// Number of cycles executed to reach output (or steady state).
    pub cycles_run: usize,
    /// Indices of image-centre readouts (if specified in `.seq`).
    pub images: Vec<usize>,
    /// Readout timing and echo metadata.
    pub readouts: Vec<vlab_solvers::signal::Readout>,
}

/// Append what is not in the list yet.
pub fn add_new(list: &mut Vec<&'static str>, more: Vec<&'static str>) {
    for text in more {
        if !list.contains(&text) {
            list.push(text);
        }
    }
}

const SMALLEST: f64 = 1e-10;
/// The same with `Experiment::at_places`. A pulse that selects a slice is cut into tens of pieces,
/// and each piece splits every pathway. `train` leaves out none of those on the way, and then the signal
/// changes by less than 1e-5. Where the pieces go one by one it can be 3e-4.
const SMALLEST_AT_PLACES: f64 = 1e-7;
/// Largest change of the signal, and of any pathway, from one cycle to the next in a steady state.
const STEADY_AT_PLACES: f64 = 3e-6;
/// On the way there the limit for faint pathways starts here and follows the change per cycle, down
/// to `SMALLEST_AT_PLACES`. A faint pathway can come and go, after a refocusing pulse every other
/// cycle, and then the signal never settles. So once the change no longer shrinks the limit goes
/// down further.
const COARSE_AT_PLACES: f64 = 1e-5;
const MAX_STATES: usize = 65536;
/// The same two limits for one frequency of the average over a line. That average is known to about
/// 1e-4, so a single frequency may leave out a little more.
const SMALLEST_AT_NODE: f64 = 1e-6;
const STEADY_AT_NODE: f64 = 1e-5;

/// One frequency of that average.
#[derive(Clone, Copy)]
struct Node<'a> {
    pulses: &'a [RfPlan<'a>],
    /// How much wider the two limits above and `train::DIFFUSION_ERROR` are here than for the
    /// frequency that counts most.
    ease: f64,
}

/// Largest share of the strongest readout that all pathways left out may add up to.
const MOST_LOST: f64 = 1e-3;

/// Envelope of the missing magnetisation at the readouts of the returned cycle.
/// Exchange redistributes the error between pools. Every component decays
/// at least at the slowest rate. Ignore relaxation inside RF for this bound.
struct Omitted {
    rate: f64,
    current: f64,
    at_read: f64,
}

impl Omitted {
    fn new(model: &VoxelModel) -> Self {
        let rate = model
            .water
            .iter()
            .map(|w| 1.0 / w.t1.max(w.t2))
            .chain(model.bound.iter().map(|b| b.r1))
            .fold(f64::INFINITY, f64::min);
        Self { rate, current: 0.0, at_read: 0.0 }
    }

    fn free(&mut self, segments: &[GradSeg]) {
        if self.current > 0.0 {
            self.current *= (-self.rate * segments.iter().map(|s| s.dt).sum::<f64>()).exp();
        }
    }

    fn sample(&mut self) {
        self.at_read = self.at_read.max(self.current);
    }
}

const STEADY_TOL: f64 = 1e-6;
const MAX_STEADY_CYCLES: usize = 400;

/// Short panels revisit the same gradient segments in every cycle. Keep their
/// integrals local to this run (model, B0 and B1). The ordinary path takes over
/// if the wavevector raster changes or the number of substeps would be large.
fn repeated_steps<'a>(
    tl: &'a Timeline,
    model: &'a VoxelModel,
    empty: &'a Walls,
    b0: f64,
) -> Vec<Option<FreeStep<'a>>> {
    if tl.ops.len() > 128 || model.water.len() > 8 {
        return Vec::new();
    }
    let mut budget = 1024usize;
    let mut steps = Vec::with_capacity(tl.ops.len());
    for op in &tl.ops {
        let step = match op {
            StepOp::Free(segs) | StepOp::GradOnly(segs)
                if segs.iter().map(|s| s.dt).sum::<f64>() > 1e-15 =>
            {
                let relaxes = matches!(op, StepOp::Free(_));
                for seg in segs {
                    let count = if relaxes && !model.water_exchange.is_empty() {
                        substeps(seg, model)
                    } else {
                        1
                    };
                    let Some(left) = budget.checked_sub(count) else { return Vec::new() };
                    budget = left;
                }
                Some(FreeStep::new(segs, model, empty, b0, &tl.voxel, (relaxes, false)))
            }
            _ => None,
        };
        steps.push(step);
    }
    steps
}

/// Sums all coherent pathways, weighted by the voxel's sinc filter and the T2' of each pool.
/// `there` gets the total for the voxels at `places`: a pathway turns with the place.
/// Neighbouring pathways often share a coordinate or a dephasing time, and pools a T2'.
struct ReadPlaces<'a> {
    places: &'a [Vec3],
    weights: Option<&'a [f64]>,
    there: &'a mut [C64],
}

fn read(
    states: &States,
    model: &VoxelModel,
    k: Vec3,
    demodulate: bool,
    voxel: &Vec3,
    out_places: ReadPlaces<'_>,
) -> Vec<C64> {
    let ReadPlaces { places, weights: place_weights, there } = out_places;
    let mut sum = vec![C64::ZERO; model.water.len()];
    let rates: Vec<f64> = model.water.iter().map(WaterPool::r2_prime).collect();
    let mut known = [(f64::NAN, 0.0); 3];
    let mut faded = vec![0.0; rates.len()];
    let mut faded_at = f64::NAN;
    for i in (0..states.len()).filter(|&i| states.has_f(i)) {
        let q = states.q[i];
        for a in 0..3 {
            let dq = if demodulate { q[a] + 2.0 * PI * k[a] } else { q[a] };
            if dq != known[a].0 {
                known[a] = (dq, sinc(dq * voxel[a] / (2.0 * PI)));
            }
        }
        let w_vox = known[0].1 * known[1].1 * known[2].1;
        if w_vox.abs() < 1e-12 {
            continue;
        }
        let time = states.tau_d[i].abs();
        if time != faded_at {
            faded_at = time;
            for p in 0..rates.len() {
                let same = p > 0 && rates[p] == rates[p - 1];
                faded[p] = if same { faded[p - 1] } else { (-rates[p] * time).exp() };
            }
        }
        let mut all = C64::ZERO;
        for (p, ((sum, f), t2p)) in sum.iter_mut().zip(states.f(i)).zip(&faded).enumerate() {
            let part = f.scale(w_vox * t2p);
            *sum = sum.add(part);
            let weight = place_weights.map_or(1.0, |w| w[p]);
            all = all.add(part.scale(weight));
        }
        for (there, p) in there.iter_mut().zip(places) {
            let turn = -dot3([known[0].0, known[1].0, known[2].0], *p);
            *there = there.add(all.mul(C64::from_polar(1.0, turn)));
        }
    }
    sum
}

/// In homogeneous, stationary water the frequency-resolved solver also gives
/// the uniform longitudinal component. It follows the frequency offset during
/// RF, where placing all T2' decay around the envelope centre can fail badly.
fn resolved_water(
    program: &Program,
    water: &WaterPool,
    m0: f64,
    set: &Settings,
    cycles: usize,
) -> Result<Output, Error> {
    let tissue = vlab_primitives::tissue::Tissue::water(m0, water.t1, water.t2, water.t2star);
    let settings = vlab_solvers::signal::Settings {
        b1: set.b1,
        b0: set.b0 + water.freq_offset_hz,
        cycles: Some(cycles),
        demodulate: set.demodulate,
        resolve_frequencies: true,
        ..Default::default()
    };
    let mut signal = vlab_solvers::measure::measure(program, &tissue, &settings, None)?.signal;
    for (x, y) in &mut signal.transverse {
        *x *= m0;
        *y *= m0;
    }
    Ok(Output {
        total: signal.transverse.clone(),
        compartments: vec![signal.transverse],
        places: Vec::new(),
        longitudinal: vec![signal.longitudinal],
        bound_mz: Vec::new(),
        wall_reach: 0.0,
        warnings: Vec::new(),
        notes: Vec::new(),
        converged: true,
        missing_envelope: 0.0,
        cycles_run: cycles,
        images: program.images.clone(),
        readouts: program.readouts.clone(),
    })
}

/// Runs a Pulseq `Sequence` on a multi-compartment `VoxelModel`.
pub fn simulate(seq: &Sequence, model: &VoxelModel, set: &Settings) -> Result<Output, Error> {
    model.validate().map_err(|e| Kind::Usage.error(e))?;
    if !(set.b1.is_finite() && set.b1 >= 0.0 && set.b0.is_finite()) || set.cycles == Some(0) {
        return Err(
            Kind::Usage.error("B1 and the number of cycles must be positive, and B0 a number")
        );
    }
    Experiment::new(seq)?.prepare(model, set.b1)?.at(set.b0, set.cycles, set.demodulate)
}

/// Readout selection is independent of model, transmit gain and offset.
pub struct Experiment<'a> {
    seq: &'a Sequence,
    program: Program,
    places: Vec<Vec3>,
}

impl<'a> Experiment<'a> {
    pub fn new(seq: &'a Sequence) -> Result<Self, Error> {
        seq.refuse_readout_during_pulse()?;
        let program = Program::new(seq).map_err(|e| Kind::Refused.error(e.message))?;
        Ok(Self { seq, program, places: Vec::new() })
    }

    /// Also gives the signal of the voxels at these places, in metres from the isocentre. The
    /// pathways describe the magnetisation everywhere, so one run serves all of them.
    pub fn at_places(seq: &'a Sequence, places: Vec<Vec3>) -> Result<Self, Error> {
        if places.is_empty() || places.iter().flatten().any(|x| !x.is_finite() || x.abs() > 0.25) {
            return Err(Kind::Usage.error("a voxel must lie within 0.25 m of the isocentre"));
        }
        seq.refuse_readout_during_pulse()?;
        let program = Program::anywhere(seq).map_err(|e| Kind::Refused.error(e.message))?;
        Ok(Self { seq, program, places })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    pub fn prepare<'b>(&'b self, model: &'b VoxelModel, b1: f64) -> Result<Prepared<'b>, Error> {
        Prepared::new(self.seq, &self.program, model, b1, &self.places)
    }
}

/// One sequence and single-component voxel model at fixed transmit gain, shared by all offsets.
struct SinglePrepared<'a> {
    timeline: Timeline,
    groups: Option<PoolGroups>,
    spread: Option<spread::SpreadData>,
    program: &'a Program,
    b1: f64,
    places: &'a [Vec3],
    gradient_axes: [bool; 3],
}

struct PartGroup<'a> {
    rep_model: VoxelModel,
    rep_fraction_sum: f64,
    prepared: SinglePrepared<'a>,
    members: Vec<IndependentPart>,
}

enum PreparedKind<'a> {
    Single(Box<SinglePrepared<'a>>),
    Parts(Vec<PartGroup<'a>>),
}

/// One sequence and voxel model at fixed transmit gain, shared by all offsets.
pub struct Prepared<'a> {
    kind: PreparedKind<'a>,
    program: &'a Program,
    model: &'a VoxelModel,
    places: &'a [Vec3],
}

impl<'a> Prepared<'a> {
    fn new(
        seq: &Sequence,
        program: &'a Program,
        model: &'a VoxelModel,
        b1: f64,
        places: &'a [Vec3],
    ) -> Result<Self, Error> {
        model.validate().map_err(|e| Kind::Usage.error(e))?;
        if !b1.is_finite() || b1 < 0.0 {
            return Err(Kind::Usage.error("expected a nonnegative finite transmit field"));
        }
        let gradient_axes =
            std::array::from_fn(|i| seq.blocks.iter().any(|b| b.gradients[i].is_some()));
        let kind = if let Some(parts) = split_independent(model) {
            let mut grouped: Vec<Vec<IndependentPart>> = Vec::new();
            for part in parts {
                if let Some(bucket) =
                    grouped.iter_mut().find(|g| parts_equivalent(&g[0], &part, gradient_axes))
                {
                    bucket.push(part);
                } else {
                    grouped.push(vec![part]);
                }
            }
            let mut prepared_groups = Vec::with_capacity(grouped.len());
            for members in grouped {
                let rep_model = members[0].model.clone();
                let rep_fraction_sum = members[0].fraction_sum;
                let prepared =
                    SinglePrepared::new(seq, program, &rep_model, b1, places, gradient_axes)?;
                prepared_groups.push(PartGroup { rep_model, rep_fraction_sum, prepared, members });
            }
            PreparedKind::Parts(prepared_groups)
        } else {
            PreparedKind::Single(Box::new(SinglePrepared::new(
                seq,
                program,
                model,
                b1,
                places,
                gradient_axes,
            )?))
        };
        Ok(Self { kind, program, model, places })
    }

    #[cfg(test)]
    fn single(&self) -> &SinglePrepared<'a> {
        match &self.kind {
            PreparedKind::Single(s) => s,
            PreparedKind::Parts(_) => panic!("expected single-component Prepared"),
        }
    }

    #[cfg(test)]
    fn single_mut(&mut self) -> &mut SinglePrepared<'a> {
        match &mut self.kind {
            PreparedKind::Single(s) => s,
            PreparedKind::Parts(_) => panic!("expected single-component Prepared"),
        }
    }

    #[cfg(test)]
    fn integrate(
        &self,
        set: Settings,
        limit: usize,
        retry: bool,
    ) -> Result<Option<Estimate>, Error> {
        self.single().integrate(self.model, set, limit, retry)
    }

    #[cfg(test)]
    fn with_limits(&self, set: Settings, first: usize, second: usize) -> Result<Output, Error> {
        self.single().with_limits(self.model, set, first, second)
    }

    pub fn at(&self, b0: f64, cycles: Option<usize>, demodulate: bool) -> Result<Output, Error> {
        if !b0.is_finite() || cycles == Some(0) {
            return Err(Kind::Usage.error("expected a finite offset and a positive cycle count"));
        }
        match &self.kind {
            PreparedKind::Single(single) => single.at(self.model, b0, cycles, demodulate),
            PreparedKind::Parts(parts) => {
                let n_read = self.program.readouts.len();
                let n_places = self.places.len();
                let n_water = self.model.water.len();
                let n_bound = self.model.bound.len();
                let mut total = vec![(0.0, 0.0); n_read];
                let mut places = vec![vec![(0.0, 0.0); n_read]; n_places];
                let mut compartments = vec![vec![(0.0, 0.0); n_read]; n_water];
                let mut longitudinal = vec![vec![0.0; n_read]; n_water];
                let mut bound_mz = vec![vec![0.0; n_read]; n_bound];
                let mut wall_reach = 0.0_f64;
                let mut cycles_run = 0usize;
                let mut warnings: Vec<&'static str> = Vec::new();
                let mut notes: Vec<&'static str> = Vec::new();
                let mut converged = true;
                let mut missing_envelope = 0.0_f64;

                for group in parts {
                    let sub = group.prepared.at(&group.rep_model, b0, cycles, demodulate)?;
                    let inv_rep = 1.0 / group.rep_fraction_sum;
                    for member in &group.members {
                        let scale = member.fraction_sum * inv_rep;
                        for (dst, &(re, im)) in total.iter_mut().zip(&sub.total) {
                            dst.0 += re * scale;
                            dst.1 += im * scale;
                        }
                        for (dst_p, src_p) in places.iter_mut().zip(&sub.places) {
                            for (dst, &(re, im)) in dst_p.iter_mut().zip(src_p) {
                                dst.0 += re * scale;
                                dst.1 += im * scale;
                            }
                        }
                        for (local, &orig) in member.water_indices.iter().enumerate() {
                            compartments[orig] = sub.compartments[local]
                                .iter()
                                .map(|&(re, im)| (re * scale, im * scale))
                                .collect();
                            for (dst, &src) in
                                longitudinal[orig].iter_mut().zip(&sub.longitudinal[local])
                            {
                                *dst = src * member.fraction_sum;
                            }
                        }
                        for (local, &orig) in member.bound_indices.iter().enumerate() {
                            for (dst, &src) in bound_mz[orig].iter_mut().zip(&sub.bound_mz[local]) {
                                *dst = src * member.fraction_sum;
                            }
                        }
                    }
                    wall_reach = wall_reach.max(sub.wall_reach);
                    cycles_run = cycles_run.max(sub.cycles_run);
                    converged &= sub.converged;
                    missing_envelope += sub.missing_envelope;
                    add_new(&mut warnings, sub.warnings);
                    add_new(&mut notes, sub.notes);
                }
                Ok(Output {
                    total,
                    places,
                    compartments,
                    longitudinal,
                    bound_mz,
                    wall_reach,
                    warnings,
                    notes,
                    converged,
                    missing_envelope,
                    cycles_run,
                    images: self.program.images.clone(),
                    readouts: self.program.readouts.clone(),
                })
            }
        }
    }
}

struct Workspace<'a> {
    states: States,
    scratch: Scratch<'a>,
    cache: ExpCache,
}

impl<'a> Workspace<'a> {
    fn with_capacity(c: usize, n: usize, a: usize, rows: usize) -> Self {
        let states = States::with_capacity(c, n, a, rows);
        let scratch = Scratch::with_capacity(&states, rows);
        Self { states, scratch, cache: ExpCache::new() }
    }
}

impl<'a> SinglePrepared<'a> {
    fn new(
        seq: &Sequence,
        program: &'a Program,
        model: &VoxelModel,
        b1: f64,
        places: &'a [Vec3],
        gradient_axes: [bool; 3],
    ) -> Result<Self, Error> {
        model.validate().map_err(|e| Kind::Usage.error(e))?;
        let mut spread_base = spread::base_for(model);
        let tl_model = spread_base.as_ref().map_or(model, |b| &b.0);
        let mut timeline = Timeline::new(seq, program, b1, tl_model, places)?;
        if spread_base.is_none() && timeline.whole_error > spread::MOST_WHOLE_ERROR {
            // One moment for all dephasing during a strong pulse is too rough: follow the line.
            spread_base = Some(spread::base_from(model));
            timeline =
                Timeline::new(seq, program, b1, &spread_base.as_ref().expect("set").0, places)?;
        }
        let tl_model = spread_base.as_ref().map_or(model, |b| &b.0);
        check_substeps(&timeline, tl_model)?;
        // The average over the T2' line gives every pool its own frequency at each offset, so there
        // no pool stands for another.
        let groups = match spread_base {
            Some(_) => None,
            None => PoolGroups::new(gradient_axes, model),
        };
        let spread = spread_base.map(|(base_model, rates_hz)| {
            spread::SpreadData::from_timeline(base_model, rates_hz, &timeline, model)
        });
        Ok(Self { timeline, program, b1, places, groups, spread, gradient_axes })
    }

    fn at(
        &self,
        model: &VoxelModel,
        b0: f64,
        cycles: Option<usize>,
        demodulate: bool,
    ) -> Result<Output, Error> {
        let set = Settings { b1: self.b1, b0, cycles, demodulate };
        if let Some(spread) = &self.spread {
            return spread.integrate(self, set);
        }
        if let ([water], Some(cycles)) = (model.water.as_slice(), cycles)
            && model.bound.is_empty()
            && water.fraction == 1.0
            && water.r2_prime() > 0.0
            && water.inflow_rate == 0.0
            && water.velocity == [0.0; 3]
            && water.diffusion == [[0.0; 3]; 3]
            && water.restriction.is_none()
            && self.gradient_axes == [false; 3]
            && self.places.is_empty()
        {
            return resolved_water(self.program, water, model.m0, &set, cycles);
        }
        self.with_limits(model, set, MAX_STATES, refined_limit(model))
    }

    fn with_limits(
        &self,
        model: &VoxelModel,
        set: Settings,
        first: usize,
        second: usize,
    ) -> Result<Output, Error> {
        let initial = self.integrate(model, set, first, first < second)?;
        if let Some(estimate) = initial {
            if first == second || !estimate.uncertain() {
                return Ok(estimate.finish());
            }
            // Only fixed cycle counts can be compared at the same instant.
            if set.cycles.is_some() {
                let mut fixed = estimate;
                let reference = self.integrate(model, set, second, false)?.expect("final pass");
                fixed.compare(&reference, model.m0);
                return Ok(fixed.finish());
            }
        }
        Ok(self.integrate(model, set, second, false)?.expect("final pass").finish())
    }

    fn with_limits_using<'b>(
        &'b self,
        model: &VoxelModel,
        set: Settings,
        limits: (usize, usize),
        node: Node<'_>,
        work: &mut Workspace<'b>,
    ) -> Result<Output, Error> {
        let (first, second) = limits;
        let initial = self.integrate_using(model, set, first, first < second, Some(node), work)?;
        if let Some(estimate) = initial {
            if first == second || !estimate.uncertain() {
                return Ok(estimate.finish());
            }
            if set.cycles.is_some() {
                let mut fixed = estimate;
                let reference = self
                    .integrate_using(model, set, second, false, Some(node), work)?
                    .expect("final pass");
                fixed.compare(&reference, model.m0);
                return Ok(fixed.finish());
            }
        }
        Ok(self
            .integrate_using(model, set, second, false, Some(node), work)?
            .expect("final pass")
            .finish())
    }

    /// None asks for a restart. Dropping this frame releases the path buffers
    /// before the larger calculation starts.
    fn integrate(
        &self,
        orig_model: &VoxelModel,
        set: Settings,
        limit: usize,
        retry: bool,
    ) -> Result<Option<Estimate>, Error> {
        let model = self.groups.as_ref().map_or(orig_model, |g| &g.model);
        let walls = Walls::with_axes(model, self.gradient_axes);
        let states = States::new(model, &walls);
        let scratch = Scratch::new(&states);
        let mut work = Workspace { states, scratch, cache: ExpCache::new() };
        self.integrate_using(orig_model, set, limit, retry, None, &mut work)
    }

    /// Play all steps of one cycle and read out.
    fn play_cycle<'b>(
        &'b self,
        cycle: &mut Cycle<'_>,
        work: &mut Workspace<'b>,
        limit: usize,
    ) -> CycleReadouts {
        let Workspace { states, scratch, cache } = work;
        let Cycle {
            set,
            node,
            model,
            rf_ops,
            steps,
            stored_rates,
            weights,
            walls,
            kernels,
            omitted,
            wall_reach,
        } = cycle;
        let (set, node, model) = (*set, *node, *model);
        let b0 = -set.b0;
        let (tl, groups, places) = (&self.timeline, self.groups.as_ref(), self.places.len());
        let mut out = CycleReadouts::new(model, self.program.readouts.len(), places);
        let mut skip = 0;
        for (index, op) in tl.ops.iter().enumerate() {
            if index < skip {
                continue;
            }
            if model.dipolar_count() == 0
                && let Ok(at) = tl.trains.binary_search_by_key(&index, |t| t.start)
            {
                let train = &tl.trains[at];
                let env = train::Env {
                    cycles: set.cycles,
                    ease: node.map_or(1.0, |n| n.ease),
                    model,
                    ops: rf_ops,
                    voxel: &tl.voxel,
                };
                if kernels.apply(train, states, scratch, &env) {
                    omitted.current += states.limit(groups, limit);
                    skip = train.end;
                    continue;
                }
            }
            match op {
                StepOp::Free(segs) | StepOp::GradOnly(segs) => {
                    let relaxes = matches!(op, StepOp::Free(_));
                    if relaxes {
                        omitted.free(segs);
                    }
                    if !scratch.recurs
                        && let Some(Some(step)) = steps.get(index)
                    {
                        step.apply(states, cache, scratch);
                    } else {
                        apply_free(
                            states,
                            segs,
                            FreeEnv { model, b0, voxel: &tl.voxel, relaxes },
                            walls,
                            cache,
                            scratch,
                        );
                    }
                    *wall_reach = wall_reach.max(walls.reach(states, model));
                }
                StepOp::Pulse { index, phase } => {
                    apply_rf(states, &rf_ops[*index], *phase, scratch);
                }
                StepOp::Read(r_idx) => {
                    omitted.sample();
                    let readout = &self.program.readouts[*r_idx];
                    let there = &mut out.there[*r_idx * places..][..places];
                    let k = readout.k;
                    let sum_c = read(
                        states,
                        model,
                        k,
                        set.demodulate,
                        &tl.voxel,
                        ReadPlaces { places: self.places, weights: *weights, there },
                    );
                    for (ci, &signal) in sum_c.iter().enumerate() {
                        out.water[ci][*r_idx] = signal;
                    }
                    out.read_stored(states, &tl.voxel, stored_rates, *r_idx);
                    continue;
                }
            }
            omitted.current += states.limit(groups, limit);
        }
        out
    }

    fn integrate_using<'b>(
        &'b self,
        orig_model: &VoxelModel,
        set: Settings,
        limit: usize,
        retry: bool,
        node: Option<Node<'_>>,
        work: &mut Workspace<'b>,
    ) -> Result<Option<Estimate>, Error> {
        let Workspace { states, scratch, .. } = &mut *work;
        let fine = self.places.is_empty() && node.is_none();
        let (faintest, steady) = match node {
            Some(Node { ease, .. }) => (ease * SMALLEST_AT_NODE, ease * STEADY_AT_NODE),
            None => (SMALLEST_AT_PLACES, STEADY_AT_PLACES),
        };
        let tl = &self.timeline;
        let program = self.program;
        let groups = self.groups.as_ref();
        let model = groups.map_or(orig_model, |g| &g.model);

        // From here on the offset is counted as `bloch` counts it.
        let b0 = -set.b0;
        let rf_ops: Vec<RfOp> = match node {
            Some(node) => node.pulses.iter().map(|pulse| pulse.op(model)).collect(),
            None => (tl.rf.iter())
                .map(|part| build_rf_op(model, part, set.b1, b0))
                .collect::<Result<_, _>>()?,
        };
        let walls = Walls::with_axes(model, self.gradient_axes);

        states.clear();
        states.faint = if !fine {
            if set.cycles.is_none() { COARSE_AT_PLACES.max(faintest) } else { faintest }
        } else {
            SMALLEST
        };
        states.push((Key::ZERO, [0.0; 3], 0.0), &[], None, Some(&at_rest(model)));
        scratch.lower_faint(states, states.faint);
        scratch.recurs = !tl.trains.is_empty();
        scratch.groups = groups;

        let max_cycles = set.cycles.unwrap_or(MAX_STEADY_CYCLES);
        let empty = Walls::default();
        let steps = if max_cycles > 1 && walls.is_empty() && groups.is_none() {
            repeated_steps(tl, model, &empty, b0)
        } else {
            Vec::new()
        };
        let n_read = program.readouts.len();
        let stored_rates = stored_dephasing(model);
        let mut prev_total: Option<Vec<C64>> = None;
        let mut warnings = Vec::new();
        if !tl.resolved {
            warnings.push(
                "gradient during RF: the compartment model does not resolve the slice profile",
            );
        }
        if !tl.resolved_t2_prime {
            warnings.push("strong RF: too many pieces to resolve T2' during the pulse");
        }
        let notes = Vec::new();
        let places = self.places.len();
        let mut last = CycleReadouts::new(model, 0, 0);
        let mut cycles_run = 0usize;
        let mut settling = Settling { fine, steady, faintest, changes: [f64::INFINITY; 2] };
        let place_weights: Option<Vec<f64>> = groups.map(|g| {
            let mut weights = vec![0.0; g.model.water.len()];
            for &rep in &g.original {
                weights[rep] += 1.0;
            }
            weights
        });

        let mut cycle = Cycle {
            set,
            node,
            model,
            rf_ops: &rf_ops,
            steps: &steps,
            stored_rates: &stored_rates,
            weights: place_weights.as_deref(),
            walls,
            kernels: train::Kernels::default(),
            omitted: Omitted::new(model),
            wall_reach: 0.0,
        };
        for number in 1..=max_cycles {
            cycles_run = number;
            // Keep the remaining error from prior cycles, but only report this cycle.
            cycle.omitted.at_read = 0.0;
            let before = prev_total.as_ref().map(|_| work.states.clone());
            let mut read = self.play_cycle(&mut cycle, work, limit);
            if let Some(g) = groups {
                read.water = g.expand(&read.water);
                read.water_z = g.expand(&read.water_z);
            }
            // The voxels elsewhere must settle as well.
            let mut cur_total: Vec<C64> = (0..n_read)
                .map(|r| read.water.iter().fold(C64::ZERO, |acc, pool| acc.add(pool[r])))
                .collect();
            cur_total.extend(&read.there);
            last = read;

            if cur_total.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) || !last.is_finite()
            {
                return Err(Kind::Unsettled.error("nonfinite compartment signal"));
            }
            if set.cycles.is_none() {
                // Pruning can make two successive readouts oscillate even
                // after the stored magnetisation has settled. Do not spend
                // hundreds of cycles on an already uncertain signal.
                if retry && cycle.omitted.at_read > 0.0 {
                    let peak = cur_total.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
                    if cycle.omitted.at_read > MOST_LOST * peak {
                        return Ok(None);
                    }
                }
                if let (Some(prev), Some(before)) = (&prev_total, &before)
                    && settling.is_done(
                        (&cur_total, prev),
                        (&mut work.states, before),
                        cycle.omitted.at_read,
                        &mut work.scratch,
                    )
                {
                    break;
                }
                prev_total = Some(cur_total);
                if number == max_cycles {
                    return Err(Kind::Unsettled.error(format!(
                        "steady state did not converge within {max_cycles} cycles"
                    )));
                }
            }
        }

        let turned = last.finish(program, model.m0, places);
        check_conservation(orig_model, &turned, &last)?;

        if cycle.wall_reach > 2.0 {
            add_new(
                &mut warnings,
                vec![
                    "restricted diffusion outside the Gaussian phase approximation (q*R exceeds 2)",
                ],
            );
        }

        let output = Output {
            warnings,
            notes,
            converged: true,
            missing_envelope: cycle.omitted.at_read * model.m0,
            total: turned.total,
            places: turned.there,
            compartments: turned.compartments,
            longitudinal: last.water_z,
            bound_mz: last.bound_z,
            wall_reach: cycle.wall_reach,
            cycles_run,
            images: program.images.clone(),
            readouts: program.readouts.clone(),
        };
        Ok(Some(Estimate { output, missing: cycle.omitted.at_read * model.m0 }))
    }
}

/// Equilibrium at rest: water, bound protons and no dipolar order.
fn at_rest(model: &VoxelModel) -> Vec<C64> {
    let mut rest_z = Vec::with_capacity(model.z_len());
    for wp in &model.water {
        rest_z.push(C64::new(wp.fraction, 0.0));
    }
    for bp in &model.bound {
        rest_z.push(C64::new(bp.pool_ratio, 0.0));
    }
    for _ in 0..model.dipolar_count() {
        rest_z.push(C64::ZERO);
    }
    rest_z
}

/// How fast the stored magnetisation of every pool loses its phase, in 1/s.
fn stored_dephasing(model: &VoxelModel) -> Vec<f64> {
    let b = model.bound.len();
    // Stored magnetisation keeps the frequency of the water that it came from.
    let of_bound = |bound: usize| {
        let link = model.bound_exchange.iter().find(|ex| ex.bound == bound);
        link.map_or(0.0, |ex| model.water[ex.water].r2_prime())
    };
    let dipolar_rates = model
        .bound
        .iter()
        .enumerate()
        .filter(|(_, bp)| bp.lineshape != Lineshape::Lorentz && bp.dipolar.is_some())
        .map(|(bi, _)| of_bound(bi));
    model
        .water
        .iter()
        .map(WaterPool::r2_prime)
        .chain((0..b).map(of_bound))
        .chain(dipolar_rates)
        .collect()
}

/// Signal and stored magnetisation at the readouts of one cycle, per pool.
struct CycleReadouts {
    water: Vec<Vec<C64>>,
    /// `[readout * places]`
    there: Vec<C64>,
    water_z: Vec<Vec<f64>>,
    bound_z: Vec<Vec<f64>>,
}

impl CycleReadouts {
    fn new(model: &VoxelModel, n_read: usize, places: usize) -> Self {
        let (c, b) = (model.water.len(), model.bound.len());
        Self {
            water: vec![vec![C64::ZERO; n_read]; c],
            there: vec![C64::ZERO; n_read * places],
            water_z: vec![vec![0.0; n_read]; c],
            bound_z: vec![vec![0.0; n_read]; b],
        }
    }

    fn read_stored(&mut self, states: &States, voxel: &Vec3, rates: &[f64], readout: usize) {
        let (c, b) = (self.water_z.len(), self.bound_z.len());
        let uniform = states.uniform();
        for i in (0..states.len()).filter(|&i| states.has_z(i)) {
            // A harmonic and its mirror image add up to twice the real part.
            let weight = if uniform.contains(&i) {
                1.0
            } else {
                let q = states.q[i];
                2.0 * (0..3).map(|a| sinc(q[a] * voxel[a] / (2.0 * PI))).product::<f64>()
            };
            if weight.abs() < 1e-12 {
                continue;
            }
            let z = states.z(i);
            let time = states.tau_d[i].abs();
            for (pool, z) in z.iter().enumerate() {
                let part = weight * (-rates[pool] * time).exp() * z.re;
                if pool < c {
                    self.water_z[pool][readout] += part;
                } else if pool < c + b {
                    self.bound_z[pool - c][readout] += part;
                }
            }
        }
    }

    /// The signal of every pool and of the voxel, turned by the receiver and scaled by `m0`.
    fn finish(&self, program: &Program, m0: f64, places: usize) -> Turned {
        // Apply the exact same receiver phase convention as `signal::finish`.
        let first_phase = program.readouts[0].receiver_phase();
        let first_exc = program.excitation_phase();
        let reference = first_phase - first_exc - PI / 2.0;
        let n_read = program.readouts.len();
        let c = self.water.len();
        let mut compartments = vec![vec![(0.0, 0.0); n_read]; c];
        let mut total = vec![(0.0, 0.0); n_read];
        let mut there = vec![vec![(0.0, 0.0); n_read]; places];
        for r in 0..n_read {
            let rot = C64::from_polar(m0, reference - program.readouts[r].receiver_phase());
            let mut tot = C64::ZERO;
            for ci in 0..c {
                let v = self.water[ci][r].mul(rot);
                compartments[ci][r] = (v.re, v.im);
                tot = tot.add(v);
            }
            total[r] = (tot.re, tot.im);
            for (p, voxel) in there.iter_mut().enumerate() {
                let v = self.there[r * places + p].mul(rot);
                voxel[r] = (v.re, v.im);
            }
        }
        Turned { compartments, total, there }
    }

    fn is_finite(&self) -> bool {
        self.water_z.iter().chain(&self.bound_z).flatten().all(|v| v.is_finite())
    }
}

/// Signal as the scanner gives it, `(real, imaginary)`.
struct Turned {
    compartments: Vec<Vec<(f64, f64)>>,
    total: Vec<(f64, f64)>,
    there: Vec<Vec<(f64, f64)>>,
}

/// Verify conservation laws: compartment-sum identity and (without inflow) physical
/// magnetization bounds on total transverse signal, water Mz, and bound Mz.
fn check_conservation(
    orig_model: &VoxelModel,
    turned: &Turned,
    read: &CycleReadouts,
) -> Result<(), Error> {
    let Turned { compartments, total, .. } = turned;
    let has_inflow = orig_model.water.iter().any(|w| w.inflow_rate > 0.0);
    let bounded = orig_model.water.iter().enumerate().all(|(i, w)| {
        let stored = (orig_model.bound_exchange.iter())
            .filter(|ex| ex.water == i)
            .map(|ex| ex.rate_bound_to_water * orig_model.bound[ex.bound].pool_ratio)
            .sum::<f64>()
            / w.fraction;
        bloch::stays_in_sphere(1.0 / w.t1, 1.0 / w.t2, stored)
    });
    let total_frac: f64 = orig_model.water.iter().map(|w| w.fraction).sum();
    let total_limit = orig_model.m0 * total_frac.max(1.0) * (1.0 + 1e-3) + 1e-9;
    let sum_tol = 1e-9 * orig_model.m0.max(1.0);
    for r in 0..total.len() {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;
        for pool in compartments {
            sum_re += pool[r].0;
            sum_im += pool[r].1;
        }
        let sum_err = (sum_re - total[r].0).hypot(sum_im - total[r].1);
        if !sum_err.is_finite() || sum_err > sum_tol {
            return Err(Kind::Unsettled.error(format!(
                "compartment signal sum diverges from total at readout {r} (err={sum_err:.2e})"
            )));
        }
        if !has_inflow && bounded {
            let amp = total[r].0.hypot(total[r].1);
            if !amp.is_finite() || amp > total_limit {
                return Err(Kind::Unsettled.error(format!(
                    "compartment total signal violates physical bound at readout {r} (|S|={amp:.6} > {total_limit:.6})"
                )));
            }
            for (ci, wp) in orig_model.water.iter().enumerate() {
                let mz = read.water_z[ci][r];
                let mz_lim = wp.fraction * (1.0 + 1e-3) + 1e-9;
                if !mz.is_finite() || mz.abs() > mz_lim {
                    return Err(Kind::Unsettled.error(format!(
                        "water compartment {ci} Mz violates physical bound at readout {r} ({mz:.6} vs +/-{mz_lim:.6})"
                    )));
                }
            }
            for (bi, bp) in orig_model.bound.iter().enumerate() {
                let bmz = read.bound_z[bi][r];
                let bmz_lim = bp.pool_ratio * (1.0 + 1e-3) + 1e-9;
                if !bmz.is_finite() || bmz.abs() > bmz_lim {
                    return Err(Kind::Unsettled.error(format!(
                        "bound compartment {bi} Mz violates physical bound at readout {r} ({bmz:.6} vs +/-{bmz_lim:.6})"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Follows the signal from cycle to cycle until it no longer changes.
struct Settling {
    /// Without places the pathways are followed as faithfully as they can be.
    fine: bool,
    steady: f64,
    faintest: f64,
    /// How much the signal changed in the last two cycles.
    changes: [f64; 2],
}

impl Settling {
    /// Whether to stop after this cycle. If not, weaker pathways may count from now on.
    fn is_done(
        &mut self,
        (total, prev): (&[C64], &[C64]),
        (states, before): (&mut States, &States),
        at_read: f64,
        scratch: &mut Scratch,
    ) -> bool {
        let Self { fine, steady, faintest, .. } = *self;
        let peak = total.iter().map(|v| v.norm()).fold(1e-6_f64, f64::max);
        let (floor, tolerance) = if fine { (0.0, STEADY_TOL) } else { (steady, steady) };
        let close = total
            .iter()
            .zip(prev)
            .all(|(a, b)| a.sub(*b).norm() < floor.max(STEADY_TOL * a.norm().max(0.1 * peak)));
        let change = total.iter().zip(prev).map(|(a, b)| a.sub(*b).norm());
        let change = change.fold(0.0_f64, f64::max);
        // A change that shrinks by `ratio` each cycle leaves `ratio / (1 - ratio)` times
        // itself to go. The larger of two ratios covers a change that oscillates.
        let ratio = (change / self.changes[1]).max(self.changes[1] / self.changes[0]);
        let settled = fine
            || change <= 0.01 * steady
            || ratio < 1.0 && change * ratio <= steady * (1.0 - ratio);
        let done = close && settled && before.agrees(states, tolerance);
        if done && (fine || states.faint <= faintest) {
            return true;
        }
        // More cycles do not bring back what the cap on the pathways takes from every one.
        if at_read > MOST_LOST * peak && change <= at_read {
            return true;
        }
        if !fine {
            let stuck = self.changes[0] <= 1.01 * change;
            self.changes = [self.changes[1], change];
            if states.faint > faintest {
                let faint = (0.002 * change).max(faintest);
                scratch.lower_faint(states, faint);
            } else if stuck {
                let faint = (0.3 * states.faint).max(SMALLEST);
                scratch.lower_faint(states, faint);
                self.changes = [f64::INFINITY; 2];
            }
        }
        false
    }
}

/// What stays the same from cycle to cycle, and what is counted along the way.
struct Cycle<'s> {
    set: Settings,
    node: Option<Node<'s>>,
    model: &'s VoxelModel,
    rf_ops: &'s [RfOp],
    steps: &'s [Option<FreeStep<'s>>],
    stored_rates: &'s [f64],
    weights: Option<&'s [f64]>,
    walls: Walls,
    kernels: train::Kernels,
    omitted: Omitted,
    wall_reach: f64,
}
