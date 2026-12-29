//! Multi-channel parallel-transmit (pTx) reverse-mode automatic differentiation and
//! VOP-SAR-constrained GRAPE / spokes / kT-points pulse optimisation.
//!
//! Optimises complex per-channel RF drive waveforms `v[j, c]` (volts, `j in 0..samples`,
//! `c in 0..channels`) and optional 3D gradient waveforms `g[j]` (T/m) over an arbitrary
//! 3D set of voxels with complex per-channel B1+ maps `hz_per_volt`, B0 off-resonance,
//! and 1-pool or 2-pool MT (Lorentzian or Super-Lorentzian) Bloch dynamics.
//!
//! VOP-SAR performance:
//! All `K` local 10g VOP matrices + whole-head Q-matrix are evaluated in O(K C^2) via the
//! drive Gram matrix `Gamma = (dt / TR) sum_j v_j v_j^H`, and their active hinge adjoints
//! are folded into a single Hermitian matrix `Q_comb` applied once per time sample (O(N_t C^2)
//! instead of O(K N_t C^2)).

use super::{
    bloch::{Lineshape, PulseScratch, PulseVjpConfig, State6, pulse_forward_and_vjp_with},
    objectives::{Objective, ObjectiveEval},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use vlab_hardware::limits::{MAX_GRADIENT, MAX_SLEW};
use vlab_hardware::vop::{Complex, VopModel, validate_hermitian_psd};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::TwoPool;
use vlab_primitives::pulse::Rf;

const MAX_PTX_CHANNELS: usize = 16;
const CHUNK: usize = 32;
const BATCH_CHUNKS: usize = 32;

#[derive(Clone, Copy)]
enum GradView<'a> {
    Fixed(&'a [Vec3]),
    Opt(&'a [[f64; 3]]),
    None,
}

impl GradView<'_> {
    #[inline]
    fn shift_hz(self, j: usize, xyz: Vec3) -> f64 {
        match self {
            GradView::Fixed(gs) => {
                let g = gs[j];
                (g[0] * xyz[0] + g[1] * xyz[1] + g[2] * xyz[2]) * GAMMA_HZ_PER_T
            }
            GradView::Opt(gs) => {
                let g = gs[j];
                (g[0] * xyz[0] + g[1] * xyz[1] + g[2] * xyz[2]) * (1e-3 * GAMMA_HZ_PER_T)
            }
            GradView::None => 0.0,
        }
    }
}

/// Compact Hermitian `C x C` matrix packed in upper-triangular order for fast O(C^2)
/// Gram-matrix SAR evaluation and Hermitian matrix-vector adjoints.
#[derive(Clone, Debug)]
struct PackedHermitian {
    n: usize,
    diag: Vec<f64>,
    /// Upper triangle `(i < j)` in row-major order: `q[i][j] = [re, im]`.
    off: Vec<Complex>,
}

impl PackedHermitian {
    fn from_matrix(q: &[Vec<Complex>], n: usize, label: &str) -> Result<Self, Error> {
        validate_hermitian_psd(q, n, label)?;
        let mut diag = Vec::with_capacity(n);
        let mut off = Vec::with_capacity(n * (n - 1) / 2);
        for (i, row) in q.iter().enumerate() {
            diag.push(row[i][0]);
            for j in (i + 1)..n {
                // Symmetrize numerically to exact Hermitian conjugate.
                off.push([0.5 * (row[j][0] + q[j][i][0]), 0.5 * (row[j][1] - q[j][i][1])]);
            }
        }
        Ok(Self { n, diag, off })
    }

    fn zeros(n: usize) -> Self {
        Self { n, diag: vec![0.0; n], off: vec![[0.0; 2]; n * (n - 1) / 2] }
    }

    /// Exact Frobenius inner product `Tr(Q * Gamma)` where `Gamma` is the Hermitian drive Gram
    /// matrix `sum_j v_j v_j^H * (dt / TR)`, giving exact mean SAR in W/kg.
    #[inline]
    fn trace_with_gram(&self, gram: &Self) -> f64 {
        let mut sum = 0.0;
        for i in 0..self.n {
            sum += self.diag[i] * gram.diag[i];
        }
        for (&[qre, qim], &[gre, gim]) in self.off.iter().zip(&gram.off) {
            // Re(Q_ij * Gamma_ji) = Re((qre + i qim)(gre - i gim)) = qre*gre + qim*gim.
            sum += 2.0 * (qre * gre + qim * gim);
        }
        sum.max(0.0)
    }

    #[inline]
    fn add_scaled(&mut self, other: &Self, scale: f64) {
        if scale == 0.0 {
            return;
        }
        for (d, &od) in self.diag.iter_mut().zip(&other.diag) {
            *d += scale * od;
        }
        for (o, &oo) in self.off.iter_mut().zip(&other.off) {
            o[0] += scale * oo[0];
            o[1] += scale * oo[1];
        }
    }

    /// Adds `scale * (Q * v)` into `out` (`v` and `out` have length `self.n` complex entries).
    #[inline]
    fn matvec_add(&self, v: &[Complex], scale: f64, out: &mut [Complex]) {
        let n = self.n;
        let mut k = 0;
        for i in 0..n {
            let di = scale * self.diag[i];
            out[i][0] += di * v[i][0];
            out[i][1] += di * v[i][1];
            let [vi_r, vi_i] = v[i];
            for j in (i + 1)..n {
                let [qre, qim] = self.off[k];
                let sr = scale * qre;
                let si = scale * qim;
                let [vj_r, vj_i] = v[j];
                // Row i: += Q_ij * v_j
                out[i][0] += sr * vj_r - si * vj_i;
                out[i][1] += sr * vj_i + si * vj_r;
                // Row j: += conj(Q_ij) * v_i
                out[j][0] += sr * vi_r + si * vi_i;
                out[j][1] += sr * vi_i - si * vi_r;
                k += 1;
            }
        }
    }
}

/// Computes the exact Hermitian drive Gram matrix `Gamma = (dt / TR) sum_j v_j v_j^H`.
fn drive_gram(
    volts: &[Complex],
    samples: usize,
    channels: usize,
    duty_scale: f64,
) -> PackedHermitian {
    let mut g = PackedHermitian::zeros(channels);
    for j in 0..samples {
        let row = &volts[j * channels..(j + 1) * channels];
        let mut k = 0;
        for a in 0..channels {
            let [ar, ai] = row[a];
            g.diag[a] += ar * ar + ai * ai;
            for &[br, bi] in &row[(a + 1)..channels] {
                // Gamma_{a,b} = v_a * conj(v_b) = (ar + i ai)(br - i bi)
                g.off[k][0] += ar * br + ai * bi;
                g.off[k][1] += ai * br - ar * bi;
                k += 1;
            }
        }
    }
    for d in &mut g.diag {
        *d *= duty_scale;
    }
    for o in &mut g.off {
        o[0] *= duty_scale;
        o[1] *= duty_scale;
    }
    g
}

/// One 3D spatial voxel for pTx pulse optimisation.
#[derive(Clone, Debug)]
pub struct PtxVoxel {
    pub xyz_m: Vec3,
    pub b0_hz: f64,
    /// Per-channel complex B1+ sensitivity `hz_per_volt[c]` (Hz/V), length `channels`.
    pub hz_per_volt: Vec<Complex>,
    pub weight: f64,
    /// Target flip angle in degrees (used by `MagnitudeFlip`), or target Mz (used by `Inversion`).
    pub target_flip_deg: f64,
    /// Target water Bloch vector `[Wx, Wy, Wz]` (used by `TargetState`).
    pub target_state: Vec3,
}

/// Spatial contrast/excitation loss for pTx pulse optimisation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PtxObjective {
    /// Magnitude Least Squares (MLS): matches `|M_xy| -> sin(alpha)` and optionally `Mz -> cos(alpha)`
    /// with free transverse phase, giving much lower NRMSE and SAR at 7T than fixed-phase targets.
    #[default]
    MagnitudeFlip,
    /// Exact complex Bloch target `[Wx, Wy, Wz]` (fixed phase).
    TargetState,
    /// Longitudinal inversion target `Mz -> cos(target_flip_deg)` (e.g. `180 deg -> -1`).
    Inversion,
}

/// SAR, voltage, power, and smoothness constraints for pTx pulse optimisation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PtxPenalties {
    /// Mean RF power regulariser `w * (dt/TR) * sum |v|^2` in `V^-2`.
    #[serde(default)]
    pub rf_power_weight: f64,
    /// Temporal smoothness regulariser `w * mean(|v[j+1] - v[j]|^2)` in `V^-2`.
    #[serde(default)]
    pub smoothness_weight: f64,
    /// Weight on whole-head SAR quadratic hinge `max(0, P_head - head_limit)^2`.
    #[serde(default)]
    pub head_sar_weight: f64,
    /// Whole-head SAR limit in W/kg (default 2.0 W/kg, IEC normal mode / project design limit).
    #[serde(default = "default_head_limit")]
    pub head_sar_limit_w_per_kg: f64,
    /// Weight on per-VOP local 10g SAR quadratic hinge `sum_k max(0, P_k * sf - local_limit)^2`.
    #[serde(default)]
    pub vop_sar_weight: f64,
    /// Local 10g SAR limit in W/kg (default 10.0 W/kg before `safety_factor`, i.e. 10/sf effective).
    #[serde(default = "default_local_limit")]
    pub local_sar_limit_w_per_kg: f64,
    /// Repetition time TR in seconds used for mean SAR duty cycle (`dt / duty_tr_s`).
    #[serde(default = "default_duty_tr")]
    pub duty_tr_s: f64,
    /// Optional per-channel peak voltage amplitude limit (V), enforced via exact disk projection.
    /// A lower limit in the VOP model takes its place.
    #[serde(default)]
    pub max_channel_volts: Option<f64>,
    /// Weight on `Mz` term inside `MagnitudeFlip` (`0.0` = pure transverse MLS, `1.0` = transverse + Mz).
    #[serde(default = "default_mz_weight")]
    pub mz_weight: f64,
    /// Optional gradient amplitude bound in T/m when `optimize_gradient = true`.
    #[serde(default = "default_max_grad")]
    pub max_grad_t_per_m: f64,
    /// Optional gradient smoothness regulariser in `(T/m)^-2`.
    #[serde(default)]
    pub grad_smoothness_weight: f64,
    /// Optional smooth quadratic hinge weight on per-axis gradient slew rate exceeding
    /// `max_slew_t_per_m_per_s` when `optimize_gradient = true`.
    #[serde(default)]
    pub grad_slew_weight: f64,
    /// Gradient slew-rate hinge threshold in T/(m*s) (default `190.0`).
    #[serde(default = "default_max_slew")]
    pub max_slew_t_per_m_per_s: f64,
    /// Optional differentiable IEC 60601-2-33 PNS constraint applied to each optimised gradient
    /// axis when `optimize_gradient = true`.
    #[serde(default)]
    pub pns: Option<super::gradient::PnsConstraint>,
}

fn default_head_limit() -> f64 {
    2.0
}
fn default_local_limit() -> f64 {
    10.0
}
fn default_duty_tr() -> f64 {
    0.05
}
fn default_mz_weight() -> f64 {
    1.0
}
fn default_max_grad() -> f64 {
    0.038
}
fn default_max_slew() -> f64 {
    190.0
}

impl Default for PtxPenalties {
    fn default() -> Self {
        Self {
            rf_power_weight: 0.0,
            smoothness_weight: 0.0,
            head_sar_weight: 0.0,
            head_sar_limit_w_per_kg: default_head_limit(),
            vop_sar_weight: 0.0,
            local_sar_limit_w_per_kg: default_local_limit(),
            duty_tr_s: default_duty_tr(),
            max_channel_volts: None,
            mz_weight: default_mz_weight(),
            max_grad_t_per_m: default_max_grad(),
            grad_smoothness_weight: 0.0,
            grad_slew_weight: 0.0,
            max_slew_t_per_m_per_s: default_max_slew(),
            pns: None,
        }
    }
}

/// Summary of SAR and voltage metrics for a pTx drive waveform.
#[derive(Clone, Debug, Serialize)]
pub struct PtxSarSummary {
    /// Absent without a VOP model.
    pub head_sar_w_per_kg: Option<f64>,
    pub max_local_10g_sar_w_per_kg: Option<f64>,
    pub worst_vop: Option<usize>,
    pub peak_channel_volts: f64,
    pub rf_power_v2: f64,
}

/// Differentiable multi-channel pTx pulse optimisation problem (GRAPE / spokes / kT-points)
/// with exact VOP-SAR constraints and 2-pool MT Bloch-McConnell dynamics.
///
/// Parameter layout `x`:
/// - RF drives: `2 * samples * channels` floats (`[re, im]` for `sample * channels + ch`) in volts.
/// - If `optimize_gradient` is true, followed by `3 * samples` floats (`[gx, gy, gz]` in mT/m,
///   scaled by `1e-3` to T/m for well-conditioned L-BFGS-B scaling alongside volts).
#[derive(Clone, Debug)]
pub struct PtxPulseProblem {
    pub tissue: TwoPool,
    pub lineshape: Lineshape,
    pub initial: State6,
    pub channels: usize,
    pub samples: usize,
    pub dt_s: f64,
    pub voxels: Vec<PtxVoxel>,
    pub objective: PtxObjective,
    pub penalties: PtxPenalties,
    /// Optional fixed 3D gradient waveform (T/m per sample) when `optimize_gradient == false`.
    pub fixed_gradient_t_m: Option<Vec<Vec3>>,
    /// When true, also optimise the 3D gradient waveform `[gx, gy, gz]` (stored in mT/m in `x`).
    pub optimize_gradient: bool,
    q_head: Option<PackedHermitian>,
    vops: Vec<PackedHermitian>,
    safety_factor: f64,
    total_weight: f64,
}

/// Configuration for constructing a `PtxPulseProblem`.
pub struct PtxConfig<'a> {
    pub tissue: TwoPool,
    pub lineshape: Lineshape,
    pub initial: State6,
    pub channels: usize,
    pub samples: usize,
    pub dt_s: f64,
    pub voxels: Vec<PtxVoxel>,
    pub objective: PtxObjective,
    pub penalties: PtxPenalties,
    pub fixed_gradient_t_m: Option<Vec<Vec3>>,
    pub optimize_gradient: bool,
    pub vop_model: Option<&'a VopModel>,
}

impl PtxPulseProblem {
    pub fn new(cfg: PtxConfig<'_>) -> Result<Self, Error> {
        let PtxConfig {
            tissue,
            lineshape,
            initial,
            channels,
            samples,
            dt_s,
            voxels,
            objective,
            mut penalties,
            fixed_gradient_t_m,
            optimize_gradient,
            vop_model,
        } = cfg;
        tissue.validate()?;
        if channels == 0 || channels > MAX_PTX_CHANNELS {
            return Err(Kind::Usage.error("pTx channels must be in 1..=16"));
        }
        if samples == 0 || !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(Kind::Usage.error("pTx pulse requires samples >= 1 and dt_s > 0"));
        }
        if voxels.is_empty() {
            return Err(Kind::Usage.error("pTx problem requires at least one voxel"));
        }
        if !initial.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("pTx initial state must be finite"));
        }
        let mut total_weight = 0.0;
        for (i, v) in voxels.iter().enumerate() {
            if !v.xyz_m.iter().all(|x| x.is_finite())
                || !v.b0_hz.is_finite()
                || !v.weight.is_finite()
                || v.weight < 0.0
                || !v.target_flip_deg.is_finite()
                || !v.target_state.iter().all(|x| x.is_finite())
                || v.hz_per_volt.len() != channels
                || !v.hz_per_volt.iter().flatten().all(|x| x.is_finite())
            {
                return Err(Kind::Usage.error(format!("invalid pTx voxel {i}")));
            }
            total_weight += v.weight;
        }
        if total_weight <= 0.0 {
            return Err(Kind::Usage.error("pTx voxel weights must sum to a positive number"));
        }
        if !penalties.duty_tr_s.is_finite()
            || penalties.duty_tr_s < samples as f64 * dt_s * (1.0 - 1e-12)
            || penalties.duty_tr_s <= 0.0
            || !penalties.rf_power_weight.is_finite()
            || penalties.rf_power_weight < 0.0
            || !penalties.smoothness_weight.is_finite()
            || penalties.smoothness_weight < 0.0
            || !penalties.head_sar_weight.is_finite()
            || penalties.head_sar_weight < 0.0
            || !penalties.head_sar_limit_w_per_kg.is_finite()
            || penalties.head_sar_limit_w_per_kg < 0.0
            || !penalties.vop_sar_weight.is_finite()
            || penalties.vop_sar_weight < 0.0
            || !penalties.local_sar_limit_w_per_kg.is_finite()
            || penalties.local_sar_limit_w_per_kg < 0.0
            || !penalties.mz_weight.is_finite()
            || penalties.mz_weight < 0.0
            || !penalties.max_grad_t_per_m.is_finite()
            || penalties.max_grad_t_per_m < 0.0
            || !penalties.grad_smoothness_weight.is_finite()
            || penalties.grad_smoothness_weight < 0.0
            || !penalties.grad_slew_weight.is_finite()
            || penalties.grad_slew_weight < 0.0
            || !penalties.max_slew_t_per_m_per_s.is_finite()
            || penalties.max_slew_t_per_m_per_s <= 0.0
            || penalties.max_channel_volts.is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(Kind::Usage.error("invalid pTx penalty configuration"));
        }
        if let Some(pns) = &penalties.pns {
            pns.validate()?;
        }
        if let Some(g) = &fixed_gradient_t_m
            && (g.len() != samples || !g.iter().flatten().all(|x| x.is_finite()))
        {
            return Err(
                Kind::Usage.error("fixed_gradient_t_m must have `samples` finite 3D entries")
            );
        }

        let (q_head, vops, safety_factor) = if let Some(vm) = vop_model {
            if vm.channels != channels {
                return Err(Kind::Usage.error(format!(
                    "VOP model has {} channels, expected {channels}",
                    vm.channels
                )));
            }
            if !vm.safety_factor.is_finite() || vm.safety_factor < 1.0 {
                return Err(Kind::Usage.error("VOP safety_factor must be >= 1.0"));
            }
            if let Some(limit) = vm.max_channel_volts {
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(
                        Kind::Usage.error("VOP max_channel_volts must be positive and finite")
                    );
                }
                let own = penalties.max_channel_volts.unwrap_or(f64::INFINITY);
                penalties.max_channel_volts = Some(own.min(limit));
            }
            let qh = PackedHermitian::from_matrix(&vm.q_head, channels, "q_head")?;
            let mut packed_vops = Vec::with_capacity(vm.vops.len());
            for (k, v) in vm.vops.iter().enumerate() {
                packed_vops.push(PackedHermitian::from_matrix(v, channels, &format!("vops[{k}]"))?);
            }
            (Some(qh), packed_vops, vm.safety_factor)
        } else {
            if penalties.head_sar_weight > 0.0 || penalties.vop_sar_weight > 0.0 {
                return Err(Kind::Usage.error(
                    "head_sar_weight and vop_sar_weight need a VOP model (vops or vops_file)",
                ));
            }
            (None, Vec::new(), 1.0)
        };
        if penalties.vop_sar_weight > 0.0 && vops.is_empty() {
            return Err(Kind::Usage.error("vop_sar_weight needs a VOP model with local matrices"));
        }

        Ok(Self {
            tissue,
            lineshape,
            initial,
            channels,
            samples,
            dt_s,
            voxels,
            objective,
            penalties,
            fixed_gradient_t_m,
            optimize_gradient,
            q_head,
            vops,
            safety_factor,
            total_weight,
        })
    }

    pub fn rf_dim(&self) -> usize {
        2 * self.samples * self.channels
    }

    #[inline]
    fn volts_slice<'a>(&self, x: &'a [f64]) -> &'a [Complex] {
        x[..self.rf_dim()].as_chunks::<2>().0
    }

    #[inline]
    fn grad_view<'a>(&'a self, x: &'a [f64]) -> GradView<'a> {
        if self.optimize_gradient {
            GradView::Opt(x[self.rf_dim()..].as_chunks::<3>().0)
        } else if let Some(gs) = self.fixed_gradient_t_m.as_deref() {
            GradView::Fixed(gs)
        } else {
            GradView::None
        }
    }

    pub fn volts_from_x(&self, x: &[f64]) -> Vec<Complex> {
        self.volts_slice(x).to_vec()
    }

    pub fn gradient_from_x(&self, x: &[f64]) -> Option<Vec<Vec3>> {
        if self.optimize_gradient {
            Some(
                x[self.rf_dim()..]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[gx, gy, gz]| [gx * 1e-3, gy * 1e-3, gz * 1e-3])
                    .collect(),
            )
        } else {
            self.fixed_gradient_t_m.clone()
        }
    }

    /// Evaluates exact whole-head SAR, worst local 10g VOP SAR (including `safety_factor`),
    /// peak channel voltage, and mean RF power for parameter vector `x`.
    pub fn sar_summary(&self, x: &[f64]) -> PtxSarSummary {
        let volts = self.volts_slice(x);
        let duty_scale = self.dt_s / self.penalties.duty_tr_s;
        let gram = drive_gram(volts, self.samples, self.channels, duty_scale);
        let rf_power_v2: f64 = gram.diag.iter().sum();
        let peak_channel_volts = volts.iter().map(|&[r, i]| r.hypot(i)).fold(0.0_f64, f64::max);
        let head_sar = self.q_head.as_ref().map(|q| q.trace_with_gram(&gram) * self.safety_factor);
        let mut max_local = 0.0_f64;
        let mut worst_vop = None;
        for (k, vop) in self.vops.iter().enumerate() {
            let s = vop.trace_with_gram(&gram) * self.safety_factor;
            if s > max_local {
                max_local = s;
                worst_vop = Some(k);
            }
        }
        PtxSarSummary {
            head_sar_w_per_kg: head_sar,
            max_local_10g_sar_w_per_kg: (!self.vops.is_empty()).then_some(max_local),
            worst_vop,
            peak_channel_volts,
            rf_power_v2,
        }
    }

    /// Evaluates final 6-component Bloch-McConnell states at all voxels for `x`.
    pub fn states_at(&self, x: &[f64]) -> Vec<State6> {
        let volts = self.volts_slice(x);
        let grads = self.grad_view(x);
        let inv_gamma = 1.0 / GAMMA_HZ_PER_T;
        self.voxels
            .par_iter()
            .map_init(
                || vec![(0.0, 0.0); self.samples],
                |b1_buf, vox| {
                    for j in 0..self.samples {
                        let row = &volts[j * self.channels..(j + 1) * self.channels];
                        let (mut bx, mut by) = (0.0, 0.0);
                        for (&[vr, vi], &[sr, si]) in row.iter().zip(&vox.hz_per_volt) {
                            bx += sr * vr - si * vi;
                            by += sr * vi + si * vr;
                        }
                        b1_buf[j] = (bx * inv_gamma, by * inv_gamma);
                    }
                    let rf = Rf { dt: self.dt_s, b1: std::mem::take(b1_buf) };
                    let off = |j: usize| -vox.b0_hz - grads.shift_hz(j, vox.xyz_m);
                    let st = super::bloch::pulse_forward(
                        &self.tissue,
                        self.lineshape,
                        self.initial,
                        &rf,
                        1.0,
                        off,
                        None,
                    );
                    *b1_buf = rf.b1;
                    st
                },
            )
            .collect()
    }
}

impl Objective for PtxPulseProblem {
    fn dim(&self) -> usize {
        self.rf_dim() + if self.optimize_gradient { 3 * self.samples } else { 0 }
    }

    fn check(&self) -> Result<(), Error> {
        if self.samples == 0
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.0
            || !self.penalties.duty_tr_s.is_finite()
            || self.penalties.duty_tr_s < self.samples as f64 * self.dt_s * (1.0 - 1e-12)
            || self.penalties.max_channel_volts.is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(Kind::Usage.error("invalid PtxPulseProblem configuration"));
        }
        Ok(())
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        let mut b = Vec::with_capacity(self.dim());
        let v_lim = self.penalties.max_channel_volts.unwrap_or(f64::INFINITY);
        b.resize(self.rf_dim(), (-v_lim, v_lim));
        if self.optimize_gradient {
            let g_lim_mt = self.penalties.max_grad_t_per_m * 1e3;
            b.resize(self.dim(), (-g_lim_mt, g_lim_mt));
        }
        b
    }

    fn project(&self, x: &mut [f64]) {
        if let Some(vmax) = self.penalties.max_channel_volts {
            for pair in x[..self.rf_dim()].as_chunks_mut::<2>().0 {
                let r = pair[0].hypot(pair[1]);
                if r > vmax {
                    if r.is_finite() {
                        let s = vmax / r;
                        pair[0] *= s;
                        pair[1] *= s;
                    } else {
                        let ax = pair[0].abs();
                        let ay = pair[1].abs();
                        if ax >= ay {
                            pair[0] = vmax.copysign(pair[0]);
                            pair[1] = 0.0;
                        } else {
                            pair[0] = 0.0;
                            pair[1] = vmax.copysign(pair[1]);
                        }
                    }
                }
            }
        }
        if self.optimize_gradient {
            let g_lim_mt = self.penalties.max_grad_t_per_m * 1e3;
            for v in &mut x[self.rf_dim()..] {
                *v = v.clamp(-g_lim_mt, g_lim_mt);
            }
        }
    }

    fn evaluate(&self, x: &[f64]) -> Result<ObjectiveEval, Error> {
        let d = self.dim();
        if x.len() != d || !x.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("pTx parameter vector must be finite with matching dim"));
        }
        let rf_d = self.rf_dim();
        let volts = self.volts_slice(x);
        let grads = self.grad_view(x);
        let inv_gamma = 1.0 / GAMMA_HZ_PER_T;
        let inv_w = 1.0 / self.total_weight;

        // Reduce voxel objectives & gradients in bounded batches of CHUNK voxels so peak memory
        // stays O(BATCH_CHUNKS * d) even for huge 3D voxel grids while keeping deterministic order.
        let mut objective = 0.0;
        let mut grad = vec![0.0_f64; d];
        for batch in self.voxels.chunks(CHUNK * BATCH_CHUNKS) {
            let partials: Vec<(f64, Vec<f64>)> = batch
                .par_chunks(CHUNK)
                .map_init(
                    || (PulseScratch::default(), vec![(0.0, 0.0); self.samples]),
                    |(scratch, b1_buf), chunk| {
                        let mut obj_sum = 0.0;
                        let mut grad_local = vec![0.0_f64; d];
                        for vox in chunk {
                            for j in 0..self.samples {
                                let row = &volts[j * self.channels..(j + 1) * self.channels];
                                let (mut bx, mut by) = (0.0, 0.0);
                                for (&[vr, vi], &[sr, si]) in row.iter().zip(&vox.hz_per_volt) {
                                    bx += sr * vr - si * vi;
                                    by += sr * vi + si * vr;
                                }
                                b1_buf[j] = (bx * inv_gamma, by * inv_gamma);
                            }
                            let rf = Rf { dt: self.dt_s, b1: std::mem::take(b1_buf) };
                            let off = |j: usize| -vox.b0_hz - grads.shift_hz(j, vox.xyz_m);
                            let w = vox.weight * inv_w;
                            let (_, local_obj, pgrad) = pulse_forward_and_vjp_with(
                                &self.tissue,
                                self.initial,
                                &rf,
                                PulseVjpConfig {
                                    lineshape: self.lineshape,
                                    scale: 1.0,
                                    absorbed: None,
                                    want_b1: true,
                                    want_offset_vec: self.optimize_gradient,
                                    want_r1_r2: false,
                                },
                                off,
                                scratch,
                                |st| {
                                    let mut seed = [0.0_f64; 6];
                                    let loss_i = match self.objective {
                                        PtxObjective::MagnitudeFlip => {
                                            let rad = vox.target_flip_deg.to_radians();
                                            let s_tgt = rad.sin().abs();
                                            let c_tgt = rad.cos();
                                            const EPS2: f64 = 1e-24;
                                            let mag = (st[0] * st[0] + st[1] * st[1] + EPS2).sqrt();
                                            let dm = mag - s_tgt;
                                            let dz = st[2] - c_tgt;
                                            let mz_w = self.penalties.mz_weight;
                                            seed[0] = 2.0 * w * dm * st[0] / mag;
                                            seed[1] = 2.0 * w * dm * st[1] / mag;
                                            seed[2] = 2.0 * w * mz_w * dz;
                                            w * (dm * dm + mz_w * dz * dz)
                                        }
                                        PtxObjective::TargetState => {
                                            let mut sq = 0.0;
                                            for k in 0..3 {
                                                let diff = st[k] - vox.target_state[k];
                                                seed[k] = 2.0 * w * diff;
                                                sq += diff * diff;
                                            }
                                            w * sq
                                        }
                                        PtxObjective::Inversion => {
                                            let tgt_z = vox.target_flip_deg.to_radians().cos();
                                            let dz = st[2] - tgt_z;
                                            seed[2] = 2.0 * w * dz;
                                            w * dz * dz
                                        }
                                    };
                                    (loss_i, seed)
                                },
                            );
                            *b1_buf = rf.b1;
                            obj_sum += local_obj;

                            // Chain rule: dL/d(vr, vi) = conj(S_{i,c}) * adj_b1 / gamma.
                            for (j, &(gbx, gby)) in pgrad.adj_b1.iter().enumerate() {
                                let gx = gbx * inv_gamma;
                                let gy = gby * inv_gamma;
                                let base = 2 * j * self.channels;
                                for (c, &[sr, si]) in vox.hz_per_volt.iter().enumerate() {
                                    grad_local[base + 2 * c] += sr * gx + si * gy;
                                    grad_local[base + 2 * c + 1] += -si * gx + sr * gy;
                                }
                            }
                            // Chain rule for 3D gradients (in mT/m = 1e-3 T/m):
                            // offset = -b0 - gamma * (G . xyz), so d(offset)/d(g_mT) = -1e-3 * gamma * xyz.
                            if self.optimize_gradient {
                                let scale = -1e-3 * GAMMA_HZ_PER_T;
                                for (j, &goff) in pgrad.adj_offset_per_sample.iter().enumerate() {
                                    let base = rf_d + 3 * j;
                                    let s = scale * goff;
                                    grad_local[base] += s * vox.xyz_m[0];
                                    grad_local[base + 1] += s * vox.xyz_m[1];
                                    grad_local[base + 2] += s * vox.xyz_m[2];
                                }
                            }
                        }
                        (obj_sum, grad_local)
                    },
                )
                .collect();

            for (o, g) in partials {
                objective += o;
                for (dst, src) in grad.iter_mut().zip(g) {
                    *dst += src;
                }
            }
        }

        // Physical penalties: RF power, smoothness, whole-head SAR, and VOP local 10g SAR.
        let mut penalty = 0.0;
        let duty_scale = self.dt_s / self.penalties.duty_tr_s;

        // 1. RF power penalty: w * (dt / TR) * sum_{j,c} |v_{j,c}|^2
        if self.penalties.rf_power_weight > 0.0 {
            let s = self.penalties.rf_power_weight * duty_scale;
            let mut sum_sq = 0.0;
            for (k, &xk) in x[..rf_d].iter().enumerate() {
                sum_sq += xk * xk;
                grad[k] += 2.0 * s * xk;
            }
            penalty += s * sum_sq;
        }

        // 2. RF smoothness penalty: w / ((N_t - 1) * C) * sum_{j,c} |v[j+1,c] - v[j,c]|^2
        if self.penalties.smoothness_weight > 0.0 && self.samples > 1 {
            let scale =
                self.penalties.smoothness_weight / ((self.samples - 1) * self.channels) as f64;
            let mut sum_sq = 0.0;
            let stride = 2 * self.channels;
            for j in 0..(self.samples - 1) {
                let a0 = j * stride;
                let b0 = (j + 1) * stride;
                for k in 0..stride {
                    let diff = x[b0 + k] - x[a0 + k];
                    sum_sq += diff * diff;
                    let g = 2.0 * scale * diff;
                    grad[a0 + k] -= g;
                    grad[b0 + k] += g;
                }
            }
            penalty += scale * sum_sq;
        }

        // 3. Whole-head SAR & local 10g VOP SAR via O(K C^2) Gram matrix + single combined Q_comb.
        let need_head = self.penalties.head_sar_weight > 0.0 && self.q_head.is_some();
        let need_vops = self.penalties.vop_sar_weight > 0.0 && !self.vops.is_empty();
        if need_head || need_vops {
            let gram = drive_gram(volts, self.samples, self.channels, duty_scale);
            let mut q_comb = PackedHermitian::zeros(self.channels);
            let mut any_active = false;

            if need_head && let Some(qh) = &self.q_head {
                let sf = self.safety_factor;
                let p_head = qh.trace_with_gram(&gram) * sf;
                let excess = p_head - self.penalties.head_sar_limit_w_per_kg;
                if excess > 0.0 {
                    penalty += self.penalties.head_sar_weight * excess * excess;
                    q_comb.add_scaled(qh, 2.0 * self.penalties.head_sar_weight * excess * sf);
                    any_active = true;
                }
            }
            if need_vops {
                let lim = self.penalties.local_sar_limit_w_per_kg;
                let sf = self.safety_factor;
                for vop in &self.vops {
                    let p_loc = vop.trace_with_gram(&gram) * sf;
                    let excess = p_loc - lim;
                    if excess > 0.0 {
                        penalty += self.penalties.vop_sar_weight * excess * excess;
                        // d(w * (sf * P - lim)^2)/dP = 2 * w * excess * sf
                        q_comb.add_scaled(vop, 2.0 * self.penalties.vop_sar_weight * excess * sf);
                        any_active = true;
                    }
                }
            }
            if any_active {
                // d(Tr(Q_comb * Gamma))/d(v_j) = 2 * duty_scale * Q_comb * v_j.
                let mut tmp_buf = [[0.0; 2]; MAX_PTX_CHANNELS];
                let tmp = &mut tmp_buf[..self.channels];
                let factor = 2.0 * duty_scale;
                for j in 0..self.samples {
                    tmp.fill([0.0; 2]);
                    let row = &volts[j * self.channels..(j + 1) * self.channels];
                    q_comb.matvec_add(row, factor, tmp);
                    let base = 2 * j * self.channels;
                    for (c, &[gr, gi]) in tmp.iter().enumerate() {
                        grad[base + 2 * c] += gr;
                        grad[base + 2 * c + 1] += gi;
                    }
                }
            }
        }

        // 4. Optional gradient smoothness penalty (in (T/m)^-2, x stores mT/m -> factor 1e-6).
        if self.optimize_gradient && self.penalties.grad_smoothness_weight > 0.0 && self.samples > 1
        {
            let scale = self.penalties.grad_smoothness_weight * 1e-6 / (self.samples - 1) as f64;
            let mut sum_sq = 0.0;
            for j in 0..(self.samples - 1) {
                let a0 = rf_d + 3 * j;
                let b0 = rf_d + 3 * (j + 1);
                for k in 0..3 {
                    let diff = x[b0 + k] - x[a0 + k];
                    sum_sq += diff * diff;
                    let g = 2.0 * scale * diff;
                    grad[a0 + k] -= g;
                    grad[b0 + k] += g;
                }
            }
            penalty += scale * sum_sq;
        }

        // 5. Optional per-axis gradient slew-rate hinge penalty (T/m/s).
        if self.optimize_gradient && self.penalties.grad_slew_weight > 0.0 {
            let w_slew = self.penalties.grad_slew_weight;
            let s_max = self.penalties.max_slew_t_per_m_per_s;
            let inv_dt = 1.0 / self.dt_s;
            for axis in 0..3 {
                for j in 0..=self.samples {
                    let g_prev = if j == 0 { 0.0 } else { x[rf_d + 3 * (j - 1) + axis] * 1e-3 };
                    let g_curr = if j < self.samples { x[rf_d + 3 * j + axis] * 1e-3 } else { 0.0 };
                    let slew = (g_curr - g_prev) * inv_dt;
                    let excess = slew.abs() - s_max;
                    if excess > 0.0 {
                        penalty += w_slew * excess * excess * self.dt_s;
                        let d_slew = 2.0 * w_slew * excess * slew.signum() * self.dt_s;
                        // d(slew)/d(x_mT) = +/- 1e-3 * inv_dt -> dL/d(x_mT) = +/- d_slew * 1e-3 * inv_dt
                        let dg_mt = d_slew * 1e-3 * inv_dt;
                        if j < self.samples {
                            grad[rf_d + 3 * j + axis] += dg_mt;
                        }
                        if j > 0 {
                            grad[rf_d + 3 * (j - 1) + axis] -= dg_mt;
                        }
                    }
                }
            }
        }

        // 6. Optional exact IEC 60601-2-33 PNS adjoint on each optimised gradient axis.
        if self.optimize_gradient
            && let Some(pns) = &self.penalties.pns
            && pns.weight > 0.0
        {
            let mut g_axis = vec![0.0_f64; self.samples];
            for axis in 0..3 {
                for j in 0..self.samples {
                    g_axis[j] = x[rf_d + 3 * j + axis] * 1e-3;
                }
                let (p_loss, p_grad) =
                    super::gradient::pns_penalty_and_grad(pns, &g_axis, self.dt_s)?;
                penalty += p_loss;
                for (j, &dg_t_m) in p_grad.iter().enumerate() {
                    grad[rf_d + 3 * j + axis] += dg_t_m * 1e-3;
                }
            }
        }

        Ok(ObjectiveEval { loss: objective + penalty, objective, penalty, grad })
    }
}

/// Time in blocks for a gradient to rise from zero to the ends of this waveform. Refuses a waveform
/// that the gradient system cannot play. `left_s` is what the pulse leaves of its last block.
fn ramp_ticks(
    g_t_m: &[[f64; 3]],
    dt_s: f64,
    block_raster_s: f64,
    left_s: f64,
) -> Result<usize, Error> {
    let largest =
        |values: &mut dyn Iterator<Item = f64>| values.fold(0.0_f64, |m, v| m.max(v.abs()));
    let peak = largest(&mut g_t_m.iter().flatten().copied());
    if peak == 0.0 {
        return Ok(0);
    }
    let slew = largest(
        &mut g_t_m.windows(2).flat_map(|w| (0..3).map(move |a| (w[1][a] - w[0][a]) / dt_s)),
    );
    if peak > MAX_GRADIENT || slew > MAX_SLEW {
        return Err(Kind::Refused.error(format!(
            "the gradient reaches {:.0} mT/m and {slew:.0} T/m/s, above {:.0} mT/m or \
             {MAX_SLEW:.0} T/m/s; raise grad_smoothness_weight or lower the start",
            1e3 * peak,
            1e3 * MAX_GRADIENT
        )));
    }
    if left_s > 1e-9 {
        return Err(Kind::Refused.error(
            "a pulse with a gradient must last a whole number of blocks of 10 us, or the gradient \
             would stop at once",
        ));
    }
    let ends = largest(&mut g_t_m[0].iter().chain(&g_t_m[g_t_m.len() - 1]).copied());
    if ends == 0.0 {
        return Ok(0);
    }
    let least = (ends / (MAX_SLEW * 0.99) / block_raster_s).ceil().max(1.0) as usize;
    // The corners lie on the raster of the samples too.
    let on_raster = |ticks: &usize| {
        let samples = *ticks as f64 * block_raster_s / dt_s;
        samples > 0.5 && (samples - samples.round()).abs() < 1e-6
    };
    (least..least + 100_000).find(on_raster).ok_or_else(|| {
        Kind::Refused.error("no ramp fits both the raster of the samples and that of the blocks")
    })
}

impl PtxPulseProblem {
    /// Export an optimised 8-channel dynamic pTx pulse (plus optional 3D gradient waveform and
    /// TR recovery delay) to a Pulseq 1.5.1 `.seq` file following Roos et al. (2025,
    /// `doi:10.1002/mrm.30601`), directly readable by `vlab::seq::ptx::cycle_drives` and
    /// `vlab check --vops`.
    ///
    /// Note: Pulseq `[RF]` amplitude stores the peak channel drive in Hz (or V if `hz_per_volt`
    /// is normalized to 1 Hz/V); `volts` are scaled by `scale_hz_per_volt` (default `1.0` for
    /// voltage-calibrated VOP files where `VopModel` expects volts directly, or `1.0` when
    /// drives are already in Hz).
    pub fn to_pulseq_15(&self, x: &[f64], scale_hz_per_volt: f64) -> Result<String, Error> {
        use std::fmt::Write;
        if self.channels != 8 {
            return Err(Kind::Usage.error(format!(
                "Pulseq 1.5.1 dynamic pTx export requires 8 channels (got {})",
                self.channels
            )));
        }
        if x.len() != self.dim() || !x.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("pTx parameter vector must be finite with matching dim"));
        }
        if !scale_hz_per_volt.is_finite() || scale_hz_per_volt <= 0.0 {
            return Err(Kind::Usage.error("scale_hz_per_volt must be finite and positive"));
        }
        let volts = self.volts_from_x(x);
        let grads = self.gradient_from_x(x);
        let n = self.samples;
        let pulse_dur_s = self.dt_s * n as f64;
        let block_raster = 1e-5_f64;
        let rf_raster = self.dt_s;
        let grad_raster = self.dt_s;
        let pulse_blocks = (pulse_dur_s / block_raster).ceil().max(1.0) as usize;
        let actual_pulse_dur = pulse_blocks as f64 * block_raster;
        let ramp = match &grads {
            Some(g) => ramp_ticks(g, self.dt_s, block_raster, actual_pulse_dur - pulse_dur_s)?,
            None => 0,
        };
        // One ramp before the pulse, and three times as long after it.
        let ramps_s = 4.0 * ramp as f64 * block_raster;
        let delay_s = (self.penalties.duty_tr_s - actual_pulse_dur - ramps_s).max(0.0);
        let delay_blocks = (delay_s / block_raster).round() as usize;

        // Peak drive across all 8 channels & samples (in Hz units stored in Pulseq [RF]).
        let mut peak = 0.0_f64;
        for &[vr, vi] in &volts {
            peak = peak.max(vr.hypot(vi) * scale_hz_per_volt);
        }
        let peak_out = peak.max(1e-12);
        let inv_peak = 1.0 / peak_out;
        let tau = std::f64::consts::TAU;

        // Concatenate 8 channels in channel-major order (c = 0..8, j = 0..n), matching `seq::ptx`.
        let mut mag = Vec::with_capacity(8 * n);
        let mut phase = Vec::with_capacity(8 * n);
        let mut time_s = Vec::with_capacity(8 * n);
        for c in 0..8 {
            for j in 0..n {
                let [vr, vi] = volts[j * 8 + c];
                let amp = vr.hypot(vi) * scale_hz_per_volt;
                let ph = vi.atan2(vr).rem_euclid(tau) / tau;
                mag.push((amp * inv_peak).clamp(0.0, 1.0));
                phase.push(ph);
                time_s.push(j as f64 + 0.5);
            }
        }

        // Optional 3D gradients (in Hz/m for Pulseq [GRADIENTS], on GradientRasterTime).
        let mut grad_ids = [0usize; 3];
        let mut ramp_ids = [[0usize; 3]; 2];
        let mut grad_defs = String::new();
        let mut extra_shapes = String::new();
        let mut next_shape_id = 4usize;
        if let Some(gs) = &grads {
            for ax in 0..3 {
                let peak_g = gs.iter().map(|g| g[ax].abs()).fold(0.0_f64, f64::max);
                if peak_g < 1e-12 {
                    continue;
                }
                let sid = next_shape_id;
                next_shape_id += 1;
                let gid = ax + 1;
                grad_ids[ax] = gid;
                let peak_hz_m = peak_g * GAMMA_HZ_PER_T;
                let first_hz_m = gs[0][ax] * GAMMA_HZ_PER_T;
                let last_hz_m = gs[n - 1][ax] * GAMMA_HZ_PER_T;
                let _ = writeln!(
                    grad_defs,
                    "{gid} {peak_hz_m:.6} {first_hz_m:.6} {last_hz_m:.6} {sid} 0 0"
                );
                let _ = writeln!(extra_shapes, "\nshape_id {sid}");
                let _ = writeln!(extra_shapes, "num_samples {n}");
                for g in gs {
                    let _ = writeln!(extra_shapes, "{:.9}", (g[ax] / peak_g).clamp(-1.0, 1.0));
                }
                // Up to the first sample; and after the last one down, with a lobe the other way that
                // takes back the moment of that ramp, so that the phase at the end of the pulse stays.
                let sides = [(first_hz_m, &[0.0, 1.0][..]), (last_hz_m, &[1.0, 0.0, -0.5, 0.0])];
                for (side, (edge, points)) in sides.into_iter().enumerate() {
                    if edge == 0.0 || ramp == 0 {
                        continue;
                    }
                    let gid = 3 * (side + 1) + ax + 1;
                    ramp_ids[side][ax] = gid;
                    let (from, to) = (edge * points[0], edge * points[points.len() - 1]);
                    let sid = next_shape_id;
                    next_shape_id += 2;
                    let _ = writeln!(
                        grad_defs,
                        "{gid} {edge:.6} {from:.6} {to:.6} {sid} {} 0",
                        sid + 1
                    );
                    let _ =
                        writeln!(extra_shapes, "\nshape_id {sid}\nnum_samples {}", points.len());
                    for p in points {
                        let _ = writeln!(extra_shapes, "{p}");
                    }
                    let _ = writeln!(
                        extra_shapes,
                        "\nshape_id {}\nnum_samples {}",
                        sid + 1,
                        points.len()
                    );
                    let step = (ramp as f64 * block_raster / grad_raster).round();
                    for k in 0..points.len() {
                        let _ = writeln!(extra_shapes, "{}", k as f64 * step);
                    }
                }
            }
        }

        let mut out = String::new();
        let _ = writeln!(out, "# Pulseq 1.5.1 dynamic 8-channel pTx sequence exported by vlab");
        let _ = writeln!(out, "[VERSION]\nmajor 1\nminor 5\nrevision 1\n");
        let _ = writeln!(
            out,
            "[DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster {block_raster:.6e}\n\
             GradientRasterTime {grad_raster:.6e}\nRadiofrequencyRasterTime {rf_raster:.6e}\n\
             Name vlab_ptx_optimized\n"
        );
        let _ = writeln!(out, "[BLOCKS]");
        let mut number = 0;
        let mut add_block = |ticks: usize, rf: usize, [x, y, z]: [usize; 3]| {
            if ticks > 0 {
                number += 1;
                let _ = writeln!(out, "{number} {ticks} {rf} {x} {y} {z} 0 0");
            }
        };
        add_block(ramp, 0, ramp_ids[0]);
        add_block(pulse_blocks, 1, grad_ids);
        add_block(3 * ramp, 0, ramp_ids[1]);
        add_block(delay_blocks, 0, [0; 3]);
        let center_us = 0.5 * pulse_dur_s * 1e6;
        let _ = writeln!(out, "\n[RF]\n1 {peak_out:.9} 1 2 3 {center_us:.3} 0 0 0 0 0 e");
        if !grad_defs.is_empty() {
            let _ = write!(out, "\n[GRADIENTS]\n{grad_defs}");
        }
        let _ = writeln!(out, "\n[SHAPES]");
        let _ = writeln!(out, "\nshape_id 1\nnum_samples {}", 8 * n);
        for v in &mag {
            let _ = writeln!(out, "{v:.9}");
        }
        let _ = writeln!(out, "\nshape_id 2\nnum_samples {}", 8 * n);
        for v in &phase {
            let _ = writeln!(out, "{v:.9}");
        }
        let _ = writeln!(out, "\nshape_id 3\nnum_samples {}", 8 * n);
        for v in &time_s {
            let _ = writeln!(out, "{v:.6}");
        }
        out.push_str(&extra_shapes);
        Ok(out)
    }
}
