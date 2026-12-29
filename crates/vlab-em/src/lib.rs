//! Fields of transmit coils in the body, and the heat they leave there.

#![forbid(unsafe_code)]

use vlab_hardware::vop;
use vlab_metal as metal;
use vlab_primitives::{complex, error};

mod cpml;
pub mod em_advanced;
pub mod em_fdtd;
pub mod thermal;
