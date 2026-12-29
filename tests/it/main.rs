//! Single consolidated integration test harness for `vlab`.
//!
//! Consolidating all integration test modules under one binary eliminates 20+ redundant
//! Cargo link steps and lets `libtest` schedule tests across all CPU cores concurrently.

mod advanced_physics;
mod adversarial_audit;
mod atlas;
mod autodiff;
mod common;
mod compartment;
mod contrast;
mod hardware;
mod hardware_optimizations;
mod image;
mod line;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal_walkers;
mod model_hardening;
mod model_improvements;
mod protocol_coverage;
mod pulses;
mod runtime_checks;
mod safety;
mod safety_unification;
mod seq;
mod signal;
mod tissue_coverage;
mod wave_b_regressions;
