//! Visual sequence editor behind `vlab ui`.
//!
//! A [`project::Project`] holds named parameters and a tree of blocks and loops, in which every
//! number may be an expression. [`compile::compile`] turns it into a signed Pulseq 1.5 file and
//! reads that file back with the ordinary reader, so the diagram, the safety screen and the
//! simulation all see what a scanner would get. [`import::import`] goes the other way.

pub mod api;
pub mod compile;
pub mod expr;
pub mod import;
pub mod project;
pub mod view;

#[cfg(test)]
mod tests;
