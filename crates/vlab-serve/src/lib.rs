//! Network front ends of `vlab`: the local web page (`vlab ui`) with its
//! sequence editor, TCP/HPC cluster workers
//! (`vlab worker`, `vlab cluster`), and native C `libmpi` SPMD execution (`--features mpi`).
//! The simulation crates know nothing about them.

pub mod cluster;
pub mod editor;
pub mod mpi;
pub mod ui;
