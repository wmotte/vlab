//! The parts that every simulator builds on, under one name.
//!
//! Each part is a crate of its own and may only use those before it: `vlab-primitives`,
//! `vlab-pulseq` and `vlab-metal`, `vlab-hardware`, `vlab-em` and `vlab-safety`. This crate holds
//! no code of its own.

#![forbid(unsafe_code)]

pub use vlab_metal as metal;
pub use vlab_primitives::{
    GAMMA, GAMMA_HZ_PER_T, Nucleus, bloch, complex, error, fft, lanes, linalg, mt, pulse, tissue,
    window,
};
#[doc(hidden)]
pub use vlab_pulseq::echo;
pub use vlab_pulseq::seq;
pub use vlab_safety as safety;

/// Models of the scanner and of the fields it makes in the body.
pub mod hardware {
    pub use vlab_em::{em_advanced, em_fdtd, thermal};
    pub use vlab_hardware::*;
}
