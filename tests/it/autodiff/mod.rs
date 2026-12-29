//! Verification tests for reverse-mode automatic differentiation (`vlab::autodiff`) and
//! direct gradient-based optimisation of RF pulses (GRAPE with MT) and MRI sequences
//! (MRzero-style with finite pulses, two-pool MT, and exact steady-state implicit adjoints).
#![allow(unused_imports)]

use std::f64::consts::PI;
use vlab::{
    autodiff::{
        DiffEvent, DiffSequence, FreeEvent, Lineshape, Method, Objective, OptimConfig, ParamKind,
        ParamSpec, PenaltyConfig, PulseObjective, PulseProblem, ReadoutEvent, RfEventDiff,
        SequenceObjective, SequenceProblem, SimConfig,
        bloch::{
            PulseVjpConfig, REST6, RelaxOp, pulse_forward, pulse_vjp, rotate_forward, rotation_vjp,
        },
        objectives::{FieldPoint, PulsePoint},
        optim::optimize,
        sequence::{BackwardOptions, ReadoutAdjoints, evaluate_and_vjp, evaluate_forward},
    },
    bloch,
    mt::{self, TwoPool},
    pulse::{Rf, block, hs1},
    safety::{self, Coil, Verdict},
    seq::{self, RfUse},
    tissue::Tissue,
};

pub(super) fn wm_two_pool() -> Tissue {
    let pools = TwoPool {
        bound_fraction: 0.14,
        k_bound_to_water: 25.0,
        r1_water: 0.82,
        r1_bound: 1.0,
        t2_water: 0.045,
        t2_bound: 70e-6,
        bound_freq_offset_hz: 0.0,
    };
    Tissue { m0: 0.72, t1: pools.t1_slow(), t2: 0.045, t2star: 0.028, pools }
}

pub(super) fn gm_two_pool() -> Tissue {
    let pools = TwoPool {
        bound_fraction: 0.06,
        k_bound_to_water: 25.0,
        r1_water: 0.48,
        r1_bound: 1.0,
        t2_water: 0.055,
        t2_bound: 0.035,
        bound_freq_offset_hz: 0.0,
    };
    Tissue { m0: 0.83, t1: pools.t1_slow(), t2: 0.055, t2star: 0.035, pools }
}

pub(super) fn csf_water() -> Tissue {
    Tissue::water(1.0, 4.4, 1.5, 1.5)
}

mod bloch_grape;
mod sequence_image;
