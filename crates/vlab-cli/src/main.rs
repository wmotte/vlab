#![forbid(unsafe_code)]

use clap::{CommandFactory, Parser, Subcommand};
use serde_json::json;
use std::{io::Write, path::PathBuf, process::ExitCode};
use vlab::error::Kind;

mod acquisition;
mod autodiff;
mod cest;
mod check;
mod cluster;
mod coil;
mod common;
mod compartments;
mod components;
mod em_thermal;
mod ensemble;
mod fmri;
mod ihmt;
mod image;
mod kinetics;
mod microstructure;
#[cfg(test)]
mod migrated_tests;
mod mre;
mod mrf;
mod mrs;
mod pdg;
mod pulses;
mod qsm;
mod readouts;
mod reduced;
mod seq_gen;
mod signals;
mod trajectory;
mod ui;

/// Virtual MR laboratory. Every command prints JSON. Without an answer the exit code is 1, and the
/// JSON holds an error with a code: usage, file, refused or unsettled.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evaluate matched scenarios using existing solver options and JSON output paths.
    Ensemble { input: PathBuf },
    /// Compare pulsatile flow curves or integrate phase-encoded cross sections.
    Flow { input: PathBuf },
    /// Scenario ranges and optional split conformal prediction intervals for paired endpoints.
    Confidence { input: PathBuf },
    /// Design screening of a Pulseq file. Exit code 0: not rejected, 2: rejected,
    /// 3: not assessed, 1: error. No outcome means that the file may be used on a person.
    Check(check::CheckArgs),
    /// Inversion by an RF pulse in a tissue, over a range of B1+ and off-resonance.
    Pulse(pulses::PulseArgs),
    /// Signal of every readout of a Pulseq file, for one voxel per tissue.
    Signal(signals::SignalArgs),
    /// Direct encoding at every ADC sample of a small virtual volume. No safety assessment.
    Trajectory(trajectory::TrajectoryArgs),
    /// Complete 2D/3D spatially encoded MRI image simulation (Bloch or two-pool MT) from any
    /// Pulseq `.seq` file with built-in FFT / non-Cartesian adjoint reconstruction.
    Image(Box<image::ImageArgs>),
    /// 4D functional MRI (fMRI) simulation with Balloon-Windkessel BOLD, physiological noise,
    /// head motion, and optional continuous intra-volume multi-slice spin history.
    Fmri(fmri::FmriArgs),
    /// Phase Distribution Graph (PDG) echo-pathway simulation of a Pulseq sequence (MRzero style).
    Pdg(pdg::PdgArgs),
    /// Multi-compartment Bloch-Torrey-McConnell signal (diffusion, flow, BBB, glymphatics, T2-MT).
    Compartment(compartments::CompartmentArgs),
    /// Saturation spectrum (CEST) of a Pulseq file that holds only a preparation and one readout
    /// per offset, as in the Pulseq-CEST library, with any number of exchanging pools.
    Cest(cest::CestArgs),
    /// 3D microstructural Monte-Carlo random-walk diffusion simulator (beyond GPA, arbitrary
    /// permeable geometries & BVH triangle meshes, PGSE/OGSE/Pulseq waveforms).
    McDiffusion(microstructure::McDiffusionArgs),
    /// 3D Biot-Savart magnetic field and transmit/receive RF coil sensitivity (B1+, B1-) solver.
    BiotSavart(coil::CoilArgs),
    /// 3D heterogeneous Maxwell FDTD electromagnetic solver and Pennes bio-heat thermal SAR solver.
    EmThermal(em_thermal::EmThermalArgs),
    /// General multi-spin-1/2 quantum density-matrix MRS simulator (J-coupling, PRESS, MEGA-PRESS).
    Mrs(mrs::MrsArgs),
    /// Magnetic Resonance Elastography: MEG sensitivity, 2D Helmholtz solver, wave extraction & inversion.
    Mre(mre::MreArgs),
    /// Reverse-mode automatic differentiation (adjoint gradients) of an RF pulse or MRI sequence.
    Grad(autodiff::GradArgs),
    /// Direct gradient-based optimisation (L-BFGS-B or Adam) of an RF pulse or MRI sequence,
    /// with finite-duration pulses, two-pool MT (Lorentz or Super-Lorentz), and exact steady state.
    Optimize(autodiff::OptimizeArgs),
    /// What the file says about its readouts: sampling time and bandwidth, phase of moving spins,
    /// b-matrix, concomitant field, and the k-space error of a gradient system.
    Acquisition(acquisition::AcquisitionArgs),
    /// Experimental local ihMT blocks in JSON. No gradient encoding or score.
    Ihmt(ihmt::IhmtArgs),
    /// Start a pure-Rust TCP compute worker node for multi-node distributed simulation.
    Worker(cluster::WorkerArgs),
    /// Coordinate a distributed simulation over TCP workers, Slurm/HPC SPMD, or native C libmpi.
    Cluster(cluster::ClusterArgs),
    /// Launch the zero-dependency local interactive web GUI (`vlab Studio`).
    Ui(ui::UiArgs),
    /// Generate a signed Pulseq 1.5.0 template sequence (GRE, SE, TSE, bSSFP, EPI, MP2RAGE, FLAIR, CEST, PRESS).
    SeqGen(seq_gen::SeqGenArgs),
    /// MR Fingerprinting (MRF) SVD dictionary matching and low-rank temporal subspace reconstruction.
    Mrf(mrf::MrfArgs),
    /// Multi-echo R2*/B0 fitting, homodyne SWI, and 3D QSM dipole inversion (TKD & regularized CG).
    Qsm(qsm::QsmArgs),
    /// Perfusion kinetics (DCE-MRI Tofts/Extended Tofts, DSC-MRI bolus) and hyperpolarized 13C exchange.
    Kinetics(kinetics::KineticsArgs),
    /// Every command with its options, as the lab around `vlab` and the Python interface are checked against.
    #[command(hide = true)]
    Options,
    /// Internal transport for discovery. The host supplies the sampled tissue and fields.
    #[command(hide = true)]
    Panel { file: PathBuf, input: PathBuf, draws: PathBuf },
    /// Internal transport for the gradient atlas: echoes of a reduced tissue model.
    #[command(hide = true)]
    Reduced {
        /// Run independent 3D Monte-Carlo walkers between smooth permeable spheres.
        #[arg(long)]
        walkers: bool,
        /// Run independent 3D Monte-Carlo walkers for a permeable sphere in a reflecting cube/shell.
        #[arg(long, conflicts_with = "walkers")]
        membrane_walkers: bool,
    },
}

/// The options of every command: whether each takes a value, and whether that names a file or folder.
fn options() -> serde_json::Value {
    let describe = |arg: &clap::Arg| {
        let takes_value = arg.get_action().takes_values();
        let is_path = arg.get_value_parser().type_id() == std::any::TypeId::of::<PathBuf>();
        json!({
            "id": arg.get_id().as_str(),
            "option": arg.get_long().map(|name| format!("--{name}")),
            "takes_value": takes_value,
            "path": takes_value && is_path,
        })
    };
    let mut root = Cli::command();
    root.build();
    let commands: serde_json::Map<_, _> = root
        .get_subcommands()
        .filter(|c| !c.is_hide_set() && c.get_name() != "help")
        .map(|c| {
            let own =
                c.get_arguments().filter(|a| !["help", "version"].contains(&a.get_id().as_str()));
            (c.get_name().to_string(), own.map(describe).collect())
        })
        .collect();
    json!({"commands": commands})
}

enum CommandOutput {
    Pretty(serde_json::Value, u8),
    Brief(serde_json::Value),
    Compact(Box<trajectory::TrajectoryReport>),
    Table(serde_json::Value, std::fs::File),
    Binary(Vec<f64>),
    Silent,
}

fn dispatch(command: Command) -> Result<CommandOutput, vlab::error::Error> {
    match command {
        Command::Options => Ok(CommandOutput::Pretty(options(), 0)),
        Command::Ensemble { input } => {
            let out = ensemble::run(input)?;
            let code = out["screening_exit_code"].as_u64().unwrap_or(0) as u8;
            Ok(CommandOutput::Pretty(out, code))
        }
        Command::Flow { input } => {
            let batch: vlab::flow::Batch = common::json_file(&Some(input))?
                .ok_or_else(|| Kind::Usage.error("missing flow input"))?;
            if batch.rotation.is_empty() && batch.cycles.is_empty() && batch.sections.is_empty() {
                return Err(Kind::Usage.error("empty flow batch"));
            }
            let cycles =
                batch.cycles.iter().map(vlab::flow::compare).collect::<Result<Vec<_>, _>>()?;
            let sections =
                batch.sections.iter().map(vlab::flow::integrate).collect::<Result<Vec<_>, _>>()?;
            let rotation =
                batch.rotation.iter().map(vlab::flow::timing).collect::<Result<Vec<_>, _>>()?;
            Ok(CommandOutput::Pretty(
                json!({"rotation":rotation,"cycles":cycles,"sections":sections}),
                0,
            ))
        }
        Command::Confidence { input } => {
            let study = common::json_file(&Some(input))?
                .ok_or_else(|| Kind::Usage.error("missing scenarios"))?;
            Ok(CommandOutput::Pretty(json!({"confidence":vlab::confidence::assess(study)?}), 0))
        }
        Command::Check(a) => check::run(&a).map(|(v, code)| CommandOutput::Pretty(v, code)),
        Command::Pulse(a) => pulses::run_pulse(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Trajectory(a) => trajectory::run(&a).map(Box::new).map(CommandOutput::Compact),
        Command::Image(a) => image::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Fmri(a) => fmri::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Pdg(a) => pdg::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Signal(a) => signals::run_signal(&a)
            .map(|v| if a.summary { CommandOutput::Brief(v) } else { CommandOutput::Pretty(v, 0) }),
        Command::Panel { file, input, draws } => {
            compartments::panel(&file, &input, &draws).map(CommandOutput::Brief)
        }
        Command::Reduced { walkers, membrane_walkers } => {
            if walkers {
                reduced::run_walkers().map(CommandOutput::Binary)
            } else if membrane_walkers {
                reduced::run_membrane_walkers().map(CommandOutput::Binary)
            } else {
                reduced::run().map(CommandOutput::Binary)
            }
        }
        Command::Acquisition(a) => acquisition::run(&a).map(CommandOutput::Brief),
        Command::Ihmt(a) => ihmt::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Compartment(a) => {
            let mut spool = None;
            let value = compartments::run_compartment(&a, &mut spool)?;
            Ok(match spool {
                Some(rows) => CommandOutput::Table(value, rows),
                None => CommandOutput::Pretty(value, 0),
            })
        }
        Command::Cest(a) => cest::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::McDiffusion(a) => microstructure::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::BiotSavart(a) => coil::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::EmThermal(a) => em_thermal::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Mrs(a) => mrs::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Mre(a) => mre::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Grad(a) => autodiff::run_grad(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Optimize(a) => autodiff::run_optimize(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Worker(a) => cluster::run_worker(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Cluster(a) => cluster::run_cluster(&a).map(|opt| match opt {
            Some(v) => CommandOutput::Pretty(v, 0),
            None => CommandOutput::Silent,
        }),
        Command::Ui(a) => ui::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::SeqGen(a) => seq_gen::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Mrf(a) => mrf::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Qsm(a) => qsm::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
        Command::Kinetics(a) => kinetics::run(&a).map(|v| CommandOutput::Pretty(v, 0)),
    }
}

fn main() -> ExitCode {
    // The main thread is one of the workers. Otherwise it hands every parallel loop to another
    // thread and sleeps until it is done: with one thread, as in the hunt for leaks, those hand-overs
    // took more time than the work.
    let cli = Cli::try_parse();
    let threads = match &cli {
        Ok(Cli { command: Command::Compartment(a) }) => compartments::threads(a),
        _ => 0, // as many as there are cores, or RAYON_NUM_THREADS
    };
    let _ =
        rayon::ThreadPoolBuilder::new().use_current_thread().num_threads(threads).build_global();
    let outcome = match cli {
        // Help and the version are no errors. Without this, clap would leave with code 2 for a
        // mistyped option, which means 'rejected' here.
        Err(e) if !e.use_stderr() => e.exit(),
        Err(e) => Err(Kind::Usage.error(e.to_string())),
        Ok(cli) => {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dispatch(cli.command))) {
                Ok(res) => res,
                Err(payload) => {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("unexpected internal panic");
                    Err(Kind::Refused.error(format!("internal error: {msg}")))
                }
            }
        }
    };
    match outcome {
        Ok(CommandOutput::Pretty(value, code)) => common::output(code, |out| {
            serde_json::to_writer_pretty(&mut *out, &value)?;
            writeln!(out)
        }),
        Ok(CommandOutput::Brief(value)) => common::output(0, |out| common::lines(out, &value)),
        Ok(CommandOutput::Compact(report)) => common::output(0, |out| {
            serde_json::to_writer(&mut *out, &report)?;
            writeln!(out)
        }),
        Ok(CommandOutput::Table(value, rows)) => {
            common::output(0, |out| compartments::write_table(out, &value, rows))
        }
        Ok(CommandOutput::Binary(echoes)) => {
            common::output(0, |out| echoes.iter().try_for_each(|x| out.write_all(&x.to_le_bytes())))
        }
        Ok(CommandOutput::Silent) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vlab: {e}");
            let error = json!({"code": e.kind.code(), "message": e.message});
            let value = json!({"vlab": env!("CARGO_PKG_VERSION"), "error": error});
            common::output(1, |out| {
                serde_json::to_writer_pretty(&mut *out, &value)?;
                writeln!(out)
            })
        }
    }
}
