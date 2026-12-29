//! Pulseq files: the parser, the sequence it gives, and the moments of its echoes.

#![forbid(unsafe_code)]

use vlab_primitives::{GAMMA_HZ_PER_T, Nucleus, bloch, error, pulse};

#[doc(hidden)]
pub mod echo;
pub mod seq;
