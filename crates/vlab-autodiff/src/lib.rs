//! Reverse-mode automatic differentiation (adjoint sensitivities) and direct gradient-based
//! optimisation for `vlab`.
//!
//! Brings MRzero-style differentiable Bloch simulation and direct sequence/pulse optimisation
//! into `vlab`, while retaining `vlab`'s finite-duration arbitrary RF pulses, two-pool
//! magnetisation transfer (Lorentzian Bloch-McConnell and Super-Lorentzian absorption),
//! multi-spin voxel dephasing, and exact steady-state fixed points via the implicit function
//! theorem.

#![forbid(unsafe_code)]

pub mod absorption;
pub mod bloch;
pub mod compartment;
pub mod gradient;
pub mod image;
pub mod image_bloch;
pub mod objectives;
pub mod optim;
pub mod pdg;
pub mod pdg_image;
pub mod ptx;
pub mod sequence;

pub use bloch::{Lineshape, PulseGrad, pulse_forward, pulse_vjp, rotation_vjp};
pub use compartment::{
    SmexDiffProblem, SmexGrad, SmexTissue, expm2x2_forward_vjp, smex_forward_and_grad,
};
pub use gradient::{
    GirfFilter, GradientDesignProblem, MomentTarget, PnsConstraint, concomitant_penalty_and_grad,
    girf_forward_vjp, pns_penalty_and_grad, safe_pns_penalty_and_grad, vector_pns_penalty_and_grad,
};
pub use image::{
    DiffImage3DArgs, DiffImage3DEval, DiffImageArgs, DiffImageEval, DiffImageProblem,
    diff_image_3d_forward_vjp, diff_image_3d_forward_vjp_gpu, diff_image_forward_vjp,
};
pub use image_bloch::{
    ImageBlochControls, ImageBlochEval, ImageBlochProblem, ImageBlochVjpOptions,
    apply_image_bloch_controls, image_bloch_forward_vjp, image_bloch_forward_vjp_with_options,
};
pub use objectives::{
    Objective, ObjectiveEval, PenaltyConfig, PulseObjective, PulseProblem, SequenceObjective,
    SequenceProblem,
};
pub use optim::{Method, OptimConfig, OptimResult, optimize};
pub use pdg::{
    HardwareIntervalLimits, PdgHvp, ProjectedIntervals, max_trapezoid_moment,
    min_trapezoid_duration, pdg_hvp, project_pdg_intervals,
};
pub use pdg_image::{PdgImageEval, PdgImageProblem, pdg_image_forward_gpu, pdg_image_forward_vjp};
pub use ptx::{PtxConfig, PtxObjective, PtxPenalties, PtxPulseProblem, PtxSarSummary, PtxVoxel};
pub use sequence::{
    DiffEvent, DiffSequence, FreeEvent, ParamKind, ParamSpec, ReadoutEvent, RfEventDiff,
    SequenceEval, SequenceGrad, SimConfig, Spin,
};
pub use vlab_metal::{GpuBlochPoint, autodiff_bloch_vjp_gpu, autodiff_mt2_vjp_gpu};
