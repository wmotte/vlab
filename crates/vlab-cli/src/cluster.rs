//! CLI subcommands `vlab worker` and `vlab cluster` for TCP, Slurm/HPC SPMD, and native C `libmpi`
//! multi-node execution.

use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;
use vlab::{
    cest::Model as CestModel,
    error::{Error, Kind},
    hardware::em_fdtd::{CurrentSource, EmGrid, FdtdConfig},
    image::{ImagePhantom, ReconMethod},
    microstructure::{GradientSchedule, McSettings, Substrate},
    mrs::{MrsSequence, MrsSettings, SpinSystem},
    tissue::Tissue,
};
use vlab_serve::cluster::{
    Cluster, DistributedImageOptions, HpcRankEnv, HpcSpmdConfig, Key, ShardExecutor, WorkerRequest,
    WorkerServer, distributed_pdg_sweep, run_distributed_cest_sweep,
    run_distributed_em_fdtd_channels, run_distributed_image_with, run_distributed_mc_diffusion,
    run_distributed_mrs_grid, run_distributed_signal_sweep, send_request,
};
use vlab_serve::mpi::{self, MpiWorld};

#[derive(Args)]
pub struct WorkerArgs {
    /// TCP listen address (e.g. `0.0.0.0:9100`, `127.0.0.1:9100`, or `0.0.0.0:0`).
    #[arg(long, default_value = "127.0.0.1:9100")]
    pub listen: String,
    /// Optional cap on requests before exiting cleanly (omit to run until shutdown request).
    #[arg(long)]
    pub max_requests: Option<usize>,
    /// Optional shared directory in which to atomically publish `rank_<r>.addr` for HPC discovery.
    #[arg(long)]
    pub publish_rank_dir: Option<PathBuf>,
    /// Optional reachable hostname or IP to advertise when `--publish-rank-dir` binds `0.0.0.0`.
    #[arg(long, requires = "publish_rank_dir")]
    pub advertise_host: Option<String>,
    #[command(flatten)]
    pub key: KeyArgs,
}

#[derive(Args)]
pub struct KeyArgs {
    /// File with the secret that coordinator and workers share (at least 16 characters); by default
    /// the environment variable VLAB_CLUSTER_KEY. Required when `--listen` is open to other machines.
    #[arg(long)]
    pub key_file: Option<PathBuf>,
}

impl KeyArgs {
    fn read(&self) -> Result<Key, Error> {
        if let Some(path) = &self.key_file {
            return Key::from_secret(&crate::common::read(path)?);
        }
        match std::env::var("VLAB_CLUSTER_KEY") {
            Ok(secret) => Key::from_secret(&secret),
            Err(std::env::VarError::NotPresent) => Ok(Key::none()),
            Err(e) => Err(Kind::Usage.error(format!("VLAB_CLUSTER_KEY: {e}"))),
        }
    }
}

#[derive(Args)]
pub struct ClusterArgs {
    /// Comma-separated list of TCP worker addresses (`host1:port,host2:port`).
    #[arg(long, conflicts_with_all = ["mpi", "hpc"])]
    pub workers: Option<String>,
    /// Run in SPMD mode over native C `libmpi` (`MPI_COMM_WORLD`; requires `--features mpi`).
    /// Launch under `mpirun -n N vlab cluster --mpi <spec.json>` or `srun vlab cluster --mpi ...`.
    #[arg(long, conflicts_with_all = ["workers", "hpc"])]
    pub mpi: bool,
    /// Run in SPMD mode under Slurm/OpenMPI/PMI/PMIx/`VLAB_RANK` over TCP + filesystem rendezvous
    /// (works without `libmpi`).
    #[arg(long, conflicts_with_all = ["workers", "mpi"])]
    pub hpc: bool,
    /// Shared directory for `--hpc` rank discovery (defaults to `VLAB_RENDEZVOUS_DIR` or a
    /// job-scoped path under `$TMPDIR`).
    #[arg(long, conflicts_with_all = ["workers", "mpi"])]
    pub rendezvous_dir: Option<PathBuf>,
    /// Bind address for `--hpc` worker ranks (default `127.0.0.1`; set `0.0.0.0` across nodes).
    #[arg(long, conflicts_with_all = ["workers", "mpi"])]
    pub bind_host: Option<String>,
    /// Reachable host/IP advertised by `--hpc` worker ranks when `--bind-host` is `0.0.0.0`.
    #[arg(long, conflicts_with_all = ["workers", "mpi"])]
    pub advertise_host: Option<String>,
    /// Seconds rank 0 waits for worker ranks to publish their addresses in `--hpc` mode.
    #[arg(long, default_value_t = 120, conflicts_with_all = ["workers", "mpi"])]
    pub rendezvous_timeout_s: u64,
    /// Path to JSON job specification (`signal-sweep`, `pdg-sweep`, `mc-diffusion`, or `image`),
    /// or omit with `--ping` to query worker/rank capabilities.
    pub spec: Option<PathBuf>,
    /// Ping all workers/ranks and report version, thread count, host, and Apple Metal availability.
    #[arg(long, conflicts_with = "spec")]
    pub ping: bool,
    #[command(flatten)]
    pub key: KeyArgs,
}

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case", deny_unknown_fields)]
enum ClusterJobSpec {
    SignalSweep {
        seq_file: PathBuf,
        #[serde(default = "default_field")]
        field_t: f64,
        tissue: Tissue,
        #[serde(default = "default_spins")]
        spins: usize,
        #[serde(default)]
        cycles: Option<usize>,
        points: Vec<[f64; 2]>,
    },
    PdgSweep {
        seq_file: PathBuf,
        #[serde(default = "default_field")]
        field_t: f64,
        tissue: Tissue,
        #[serde(default)]
        cycles: Option<usize>,
        points: Vec<[f64; 2]>,
    },
    McDiffusion {
        substrate: Substrate,
        schedule: GradientSchedule,
        #[serde(default)]
        settings: Box<McSettings>,
    },
    Image(Box<ImageJob>),
    CestSweep {
        seq_file: PathBuf,
        model: Box<CestModel>,
        points: Vec<[f64; 2]>,
        #[serde(default)]
        use_metal: bool,
    },
    EmFdtdChannels {
        grid: Box<EmGrid>,
        channels: Vec<Vec<CurrentSource>>,
        #[serde(default)]
        config: FdtdConfig,
    },
    MrsGrid {
        system: Box<SpinSystem>,
        sequence: Box<MrsSequence>,
        #[serde(default)]
        settings: MrsSettings,
        points: Vec<[f64; 2]>,
    },
}

#[derive(Deserialize)]
struct ImageJob {
    seq_file: PathBuf,
    #[serde(default = "default_field")]
    field_t: f64,
    phantom: ImagePhantom,
    #[serde(default = "default_sub")]
    sub_voxels: [usize; 3],
    #[serde(default)]
    one_pool: bool,
    #[serde(default)]
    dummies: usize,
    #[serde(default)]
    recon: ReconMethod,
    #[serde(flatten, default)]
    options: DistributedImageOptions,
}

/// Serde cannot refuse unknown fields next to flattened ones, so the image job names its own.
fn refuse_unknown_image_fields(job: &Value) -> Result<(), Error> {
    const OWN: [&str; 8] =
        ["mode", "seq_file", "field_t", "phantom", "sub_voxels", "one_pool", "dummies", "recon"];
    let options = json!(DistributedImageOptions::default());
    let known = |key: &str| OWN.contains(&key) || options.get(key).is_some();
    match job.as_object().and_then(|o| o.keys().find(|k| !known(k))) {
        Some(key) => {
            Err(Kind::Usage.error(format!("invalid cluster job JSON: unknown field `{key}`")))
        }
        None => Ok(()),
    }
}

fn default_field() -> f64 {
    7.0
}
fn default_spins() -> usize {
    128
}
fn default_sub() -> [usize; 3] {
    [1, 1, 1]
}

pub fn run_worker(args: &WorkerArgs) -> Result<Value, Error> {
    let srv = WorkerServer::bind(&args.listen, args.key.read()?)?;
    let addr = srv.local_addr()?;
    if let Some(dir) = &args.publish_rank_dir {
        let rank = HpcRankEnv::detect().map_or(1, |e| e.rank);
        let advertised = if let Some(host) = &args.advertise_host {
            format!("{host}:{}", addr.port())
        } else {
            addr.to_string()
        };
        HpcRankEnv::publish_worker_addr(dir, rank, &advertised)?;
    }
    eprintln!("vlab worker listening on {addr} ({} threads)", rayon::current_num_threads());
    let served = srv.serve(args.max_requests)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "address": addr.to_string(),
        "requests_served": served,
    }))
}

pub fn run_cluster(args: &ClusterArgs) -> Result<Option<Value>, Error> {
    if args.mpi {
        return run_cluster_mpi(args);
    }
    if args.hpc {
        return run_cluster_hpc(args);
    }
    if let Some(raw_workers) = &args.workers {
        return run_cluster_tcp(raw_workers, args).map(Some);
    }
    // Auto-select MPI or HPC SPMD when launched directly under `mpirun` / `srun` without flags.
    if let Some(env) = HpcRankEnv::detect() {
        if mpi::is_available() && args.rendezvous_dir.is_none() {
            return run_cluster_mpi(args);
        }
        if args.rendezvous_dir.is_some() || std::env::var_os("VLAB_RENDEZVOUS_DIR").is_some() {
            return run_cluster_hpc_with_env(args, env);
        }
    }
    Err(Kind::Usage.error(
        "specify `--workers host1:port,host2:port`, `--mpi` (with `--features mpi` under mpirun/srun), \
         or `--hpc` (under Slurm/OpenMPI/PMI/PMIx with `--rendezvous-dir`)",
    ))
}

fn run_cluster_mpi(args: &ClusterArgs) -> Result<Option<Value>, Error> {
    for (option, given) in [
        ("--key-file", args.key.key_file.is_some()),
        ("--bind-host", args.bind_host.is_some()),
        ("--advertise-host", args.advertise_host.is_some()),
    ] {
        if given {
            return Err(Kind::Usage.error(format!("{option} has no effect over MPI")));
        }
    }
    MpiWorld::run_spmd(|world| {
        if args.ping || args.spec.is_none() {
            let ranks = world.ping_all()?;
            return Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "backend": "mpi",
                "mpi_library": world.library_version(),
                "world_size": world.size(),
                "ranks": ranks,
            }));
        }
        let mut out = execute_spec(world, args.spec.as_ref().expect("checked above"))?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("backend".into(), json!("mpi"));
            obj.insert("mpi_library".into(), json!(world.library_version()));
            obj.insert("world_size".into(), json!(world.size()));
        }
        Ok(out)
    })
}

fn resolve_rendezvous_dir(args: &ClusterArgs, env: &HpcRankEnv) -> PathBuf {
    if let Some(dir) = &args.rendezvous_dir {
        return dir.clone();
    }
    if let Ok(raw) = std::env::var("VLAB_RENDEZVOUS_DIR")
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    let job_tag = std::env::var("SLURM_JOB_ID")
        .or_else(|_| std::env::var("SLURM_STEP_ID"))
        .or_else(|_| std::env::var("PMIX_NAMESPACE"))
        .or_else(|_| std::env::var("OMPI_MCA_orte_ess_jobid"))
        .unwrap_or_else(|_| format!("{}_n{}", env.backend, env.world_size));
    let sanitized: String = job_tag
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    std::env::temp_dir().join(format!("vlab_hpc_{sanitized}"))
}

fn run_cluster_hpc(args: &ClusterArgs) -> Result<Option<Value>, Error> {
    let env = HpcRankEnv::detect().ok_or_else(|| {
        Kind::Usage.error(
            "`--hpc` requires Slurm (`SLURM_PROCID`/`SLURM_NTASKS`), OpenMPI \
             (`OMPI_COMM_WORLD_RANK`/`SIZE`), PMI/PMIx, or `VLAB_RANK`/`VLAB_WORLD_SIZE`",
        )
    })?;
    run_cluster_hpc_with_env(args, env)
}

fn run_cluster_hpc_with_env(args: &ClusterArgs, env: HpcRankEnv) -> Result<Option<Value>, Error> {
    let cfg = HpcSpmdConfig {
        rendezvous_dir: resolve_rendezvous_dir(args, &env),
        bind_host: args.bind_host.clone(),
        advertise_host: args.advertise_host.clone(),
        key: args.key.read()?,
        timeout: Duration::from_secs(args.rendezvous_timeout_s.max(1)),
    };
    env.run_spmd(&cfg, |hpc| {
        if args.ping || args.spec.is_none() {
            let mut status = Vec::with_capacity(hpc.worker_count());
            status.push(json!({
                "rank": 0,
                "worker": "local",
                "response": {
                    "kind": "pong",
                    "version": env!("CARGO_PKG_VERSION"),
                    "threads": rayon::current_num_threads(),
                    "metal_available": vlab::metal::is_available(),
                }
            }));
            for (i, w) in hpc.remote.workers.iter().enumerate() {
                let resp = send_request(w, &hpc.remote.key, &WorkerRequest::Ping)?;
                status.push(json!({"rank": i + 1, "worker": w, "response": resp}));
            }
            return Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "backend": format!("hpc-{}", env.backend),
                "world_size": env.world_size,
                "workers": status,
            }));
        }
        let mut out = execute_spec(hpc, args.spec.as_ref().expect("checked above"))?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("backend".into(), json!(format!("hpc-{}", env.backend)));
            obj.insert("world_size".into(), json!(env.world_size));
        }
        Ok(out)
    })
}

fn run_cluster_tcp(raw_workers: &str, args: &ClusterArgs) -> Result<Value, Error> {
    let workers: Vec<String> = raw_workers
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if workers.is_empty() {
        return Err(Kind::Usage.error("--workers requires at least one host:port"));
    }
    let cluster = Cluster { workers, key: args.key.read()? };
    if args.ping || args.spec.is_none() {
        let mut status = Vec::with_capacity(cluster.workers.len());
        for w in &cluster.workers {
            let resp = send_request(w, &cluster.key, &WorkerRequest::Ping)?;
            status.push(json!({"worker": w, "response": resp}));
        }
        return Ok(json!({
            "vlab": env!("CARGO_PKG_VERSION"),
            "backend": "tcp",
            "workers": status,
        }));
    }
    let mut out = execute_spec(&cluster, args.spec.as_ref().expect("checked above"))?;
    if let Some(obj) = out.as_object_mut() {
        obj.insert("backend".into(), json!("tcp"));
    }
    Ok(out)
}

fn execute_spec<E: ShardExecutor + ?Sized>(executor: &E, path: &PathBuf) -> Result<Value, Error> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Kind::File.error(format!("failed to read {}: {e}", path.display())))?;
    let wrong = |e: serde_json::Error| Kind::Usage.error(format!("invalid cluster job JSON: {e}"));
    let spec: ClusterJobSpec = serde_json::from_str(&text).map_err(wrong)?;
    if matches!(spec, ClusterJobSpec::Image(_)) {
        refuse_unknown_image_fields(&serde_json::from_str(&text).map_err(wrong)?)?;
    }

    match spec {
        ClusterJobSpec::SignalSweep { seq_file, field_t, tissue, spins, cycles, points } => {
            let seq_text = std::fs::read_to_string(&seq_file).map_err(|e| {
                Kind::File.error(format!("failed to read {}: {e}", seq_file.display()))
            })?;
            let signals = run_distributed_signal_sweep(
                executor, &seq_text, field_t, &tissue, spins, cycles, &points,
            )?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "signal-sweep",
                "workers_used": executor.worker_count().min(points.len()),
                "points": points.len(),
                "signals": signals,
            }))
        }
        ClusterJobSpec::PdgSweep { seq_file, field_t, tissue, cycles, points } => {
            let seq_text = std::fs::read_to_string(&seq_file).map_err(|e| {
                Kind::File.error(format!("failed to read {}: {e}", seq_file.display()))
            })?;
            let res = distributed_pdg_sweep(executor, &seq_text, field_t, tissue, cycles, &points)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "pdg-sweep",
                "result": res,
            }))
        }
        ClusterJobSpec::McDiffusion { substrate, schedule, settings } => {
            let res = run_distributed_mc_diffusion(executor, &substrate, &schedule, &settings)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "mc-diffusion",
                "result": res,
            }))
        }
        ClusterJobSpec::Image(job) => {
            let ImageJob {
                seq_file,
                field_t,
                phantom,
                sub_voxels,
                one_pool,
                dummies,
                recon,
                options,
            } = *job;
            let seq_text = std::fs::read_to_string(&seq_file).map_err(|e| {
                Kind::File.error(format!("failed to read {}: {e}", seq_file.display()))
            })?;
            let res = run_distributed_image_with(
                executor, &seq_text, field_t, &phantom, sub_voxels, one_pool, dummies, recon,
                &options,
            )?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "image",
                "result": res,
            }))
        }
        ClusterJobSpec::CestSweep { seq_file, model, points, use_metal } => {
            let seq_text = std::fs::read_to_string(&seq_file).map_err(|e| {
                Kind::File.error(format!("failed to read {}: {e}", seq_file.display()))
            })?;
            let res = run_distributed_cest_sweep(executor, &seq_text, &model, &points, use_metal)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "cest-sweep",
                "result": res,
            }))
        }
        ClusterJobSpec::EmFdtdChannels { grid, channels, config } => {
            let res = run_distributed_em_fdtd_channels(executor, &grid, &channels, config)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "em-fdtd-channels",
                "result": res,
            }))
        }
        ClusterJobSpec::MrsGrid { system, sequence, settings, points } => {
            let res = run_distributed_mrs_grid(executor, &system, &sequence, settings, &points)?;
            Ok(json!({
                "vlab": env!("CARGO_PKG_VERSION"),
                "mode": "mrs-grid",
                "result": res,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_usage_and_feature_errors_are_clear() {
        let empty = ClusterArgs {
            workers: None,
            mpi: false,
            hpc: false,
            rendezvous_dir: None,
            bind_host: None,
            advertise_host: None,
            rendezvous_timeout_s: 5,
            spec: None,
            ping: true,
            key: KeyArgs { key_file: None },
        };
        if HpcRankEnv::detect().is_none() {
            let err = run_cluster(&empty).unwrap_err();
            assert!(err.message.contains("--mpi") && err.message.contains("--hpc"));
        }

        #[cfg(not(feature = "mpi"))]
        {
            let mpi_args = ClusterArgs { mpi: true, ..empty };
            let err = run_cluster(&mpi_args).unwrap_err();
            assert!(err.message.contains("--features mpi"), "got: {}", err.message);
        }
    }

    /// The same work under `mpirun` and in one process.
    #[cfg(feature = "mpi")]
    mod mpirun {
        use super::*;
        use std::process::{Command, Output};
        use vlab::{
            image::{ImageSettings, simulate_image},
            pdg::{PdgSettings, simulate as pdg_simulate},
            seq,
            signal::{self, Program, Settings as SignalSettings},
        };

        const POINTS: [[f64; 2]; 4] = [[0.8, -40.0], [1.0, 0.0], [1.1, 30.0], [0.9, 60.0]];

        struct Lab {
            mpirun: String,
            bin: PathBuf,
            dir: tempfile::TempDir,
            seq: PathBuf,
            parsed: seq::Sequence,
            tissue: Tissue,
        }

        /// `VLAB_MPI_BIN`, or the program next to this test executable (`target/<profile>/`).
        fn binary() -> PathBuf {
            if let Some(path) = std::env::var_os("VLAB_MPI_BIN") {
                return path.into();
            }
            let exe = std::env::current_exe().expect("current_exe");
            let profile_dir = exe.parent().and_then(|p| p.parent()).expect("target/<profile>");
            let cand = profile_dir.join("vlab");
            if cand.exists() {
                return cand;
            }
            let target_dir = profile_dir.parent().expect("target");
            for prof in ["quick", "release", "debug"] {
                let p = target_dir.join(prof).join("vlab");
                if p.exists() {
                    return p;
                }
            }
            panic!(
                "MPI vlab binary not found; build with `cargo build --profile quick -p vlab-cli \
                 --bin vlab --features mpi` or set VLAB_MPI_BIN"
            );
        }

        impl Lab {
            fn new() -> Self {
                let mpirun = std::env::var("MPIRUN").unwrap_or_else(|_| "mpirun".into());
                if Command::new(&mpirun).arg("--version").output().is_err() {
                    panic!("`mpirun` not found while running `--features mpi` test");
                }
                let bin = binary();
                let dir = tempfile::tempdir().expect("tempdir");
                let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-6
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.002 0.002 0.002
[BLOCKS]
1 10 1 0 0 0 0 0
2 200 0 0 0 0 1 0
[RF]
1 2500.0 1 1 0 0 0 0 0 0 0 e
[ADC]
1 4 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 10
1.0
1.0
8
";
                let seq = dir.path().join("mini.seq");
                std::fs::write(&seq, seq_text).unwrap();
                let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
                let parsed = seq::parse(seq_text, 7.0).unwrap();
                Lab { mpirun, bin, dir, seq, parsed, tissue }
            }

            fn run(&self, n: &str, extra: &[&str]) -> Output {
                let mut cmd = Command::new(&self.mpirun);
                cmd.args(["--oversubscribe", "-n", n]).arg(&self.bin).arg("cluster").args(extra);
                cmd.env("RAYON_NUM_THREADS", "1");
                cmd.output().expect("mpirun spawn")
            }

            /// Four points, more than there are ranks.
            fn signal_spec(&self) -> PathBuf {
                let sig_spec_path = self.dir.path().join("signal.json");
                std::fs::write(
                    &sig_spec_path,
                    serde_json::to_vec(&json!({
                        "mode": "signal-sweep",
                        "seq_file": self.seq,
                        "field_t": 7.0,
                        "tissue": self.tissue,
                        "spins": 64,
                        "cycles": 2,
                        "points": POINTS,
                    }))
                    .unwrap(),
                )
                .unwrap();
                sig_spec_path
            }
        }

        #[test]
        fn ping_names_every_rank() {
            let lab = Lab::new();

            // Native MPI ping across 3 ranks: clean single JSON document + real hostnames.
            let out = lab.run("3", &["--mpi", "--ping"]);
            assert!(
                out.status.success(),
                "mpi ping failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let ping: Value = serde_json::from_slice(&out.stdout).expect("valid ping JSON");
            assert_eq!(ping["backend"], "mpi");
            assert_eq!(ping["world_size"], 3);
            let ranks = ping["ranks"].as_array().expect("ranks array");
            assert_eq!(ranks.len(), 3);
            for (idx, r) in ranks.iter().enumerate() {
                assert_eq!(r["rank"], idx);
                assert!(
                    r["host"].as_str().is_some_and(|h| !h.is_empty() && !h.starts_with("rank-"))
                );
            }
        }

        #[test]
        fn a_signal_sweep_matches_one_process() {
            let lab = Lab::new();
            let sig_spec_path = lab.signal_spec();

            let prog = Program::new(&lab.parsed).unwrap();
            let out = lab.run("3", &["--mpi", sig_spec_path.to_str().unwrap()]);
            assert!(
                out.status.success(),
                "mpi signal failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let sig_json: Value = serde_json::from_slice(&out.stdout).expect("signal JSON");
            assert_eq!(sig_json["backend"], "mpi");
            assert_eq!(sig_json["world_size"], 3);
            assert_eq!(sig_json["workers_used"], 3);
            let points = POINTS;
            let sigs = sig_json["signals"].as_array().unwrap();
            assert_eq!(sigs.len(), points.len());
            for (i, &[b1, b0]) in points.iter().enumerate() {
                let want = signal::simulate(
                    &prog,
                    &lab.tissue.pools,
                    &SignalSettings { b1, b0, spins: 64, cycles: Some(2), ..Default::default() },
                )
                .unwrap();
                let got = &sigs[i][0];
                let err = (got[0].as_f64().unwrap() - want.transverse[0].0)
                    .hypot(got[1].as_f64().unwrap() - want.transverse[0].1);
                assert!(err < 1e-12, "MPI signal point {i} mismatch err={err:.3e}");
            }
        }

        #[test]
        fn one_rank_and_hpc_mode_give_the_same_signals() {
            let lab = Lab::new();
            let sig_spec_path = lab.signal_spec();
            let out = lab.run("3", &["--mpi", sig_spec_path.to_str().unwrap()]);
            let sig_json: Value = serde_json::from_slice(&out.stdout).expect("signal JSON");

            // Single-rank MPI (-n 1) runs locally without deadlock and matches < 1e-12.
            let out1 = lab.run("1", &["--mpi", sig_spec_path.to_str().unwrap()]);
            assert!(
                out1.status.success(),
                "mpi -n 1 failed: {}",
                String::from_utf8_lossy(&out1.stderr)
            );
            let sig1: Value = serde_json::from_slice(&out1.stdout).expect("single-rank JSON");
            assert_eq!(sig1["world_size"], 1);
            assert_eq!(sig1["signals"], sig_json["signals"]);

            // `--hpc` TCP SPMD mode launched directly under `mpirun -n 3` (no libmpi calls!) matches < 1e-12.
            let rdv_dir = lab.dir.path().join("rdv");
            let out_hpc = lab.run(
                "3",
                &[
                    "--hpc",
                    "--rendezvous-dir",
                    rdv_dir.to_str().unwrap(),
                    sig_spec_path.to_str().unwrap(),
                ],
            );
            assert!(
                out_hpc.status.success(),
                "mpirun --hpc failed: {}",
                String::from_utf8_lossy(&out_hpc.stderr)
            );
            let hpc_json: Value = serde_json::from_slice(&out_hpc.stdout).expect("hpc JSON");
            assert_eq!(hpc_json["backend"], "hpc-openmpi");
            assert_eq!(hpc_json["world_size"], 3);
            assert_eq!(hpc_json["signals"], sig_json["signals"]);
        }

        #[test]
        fn a_pdg_sweep_matches_one_process() {
            let lab = Lab::new();

            // Native MPI pdg-sweep (5 points across 3 ranks) matches single-node < 1e-12.
            let pdg_pts = [[0.7, -20.0], [0.9, 0.0], [1.0, 15.0], [1.1, 35.0], [1.2, -10.0]];
            let pdg_spec_path = lab.dir.path().join("pdg.json");
            std::fs::write(
                &pdg_spec_path,
                serde_json::to_vec(&json!({
                    "mode": "pdg-sweep",
                    "seq_file": lab.seq,
                    "field_t": 7.0,
                    "tissue": lab.tissue,
                    "cycles": 2,
                    "points": pdg_pts,
                }))
                .unwrap(),
            )
            .unwrap();
            let out = lab.run("3", &["--mpi", pdg_spec_path.to_str().unwrap()]);
            assert!(
                out.status.success(),
                "mpi pdg failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let pdg_json: Value = serde_json::from_slice(&out.stdout).expect("pdg JSON");
            assert_eq!(pdg_json["result"]["workers_used"], 3);
            let got_pdg = pdg_json["result"]["signals"].as_array().unwrap();
            for (i, &[b1, b0]) in pdg_pts.iter().enumerate() {
                let want = pdg_simulate(
                    &lab.parsed,
                    &lab.tissue.pools,
                    lab.tissue.t2star,
                    &PdgSettings { b1, b0_hz: b0, cycles: Some(2), ..Default::default() },
                )
                .unwrap();
                let g = &got_pdg[i][0];
                let err = (g[0].as_f64().unwrap() - want.transverse[0][0])
                    .hypot(g[1].as_f64().unwrap() - want.transverse[0][1]);
                assert!(err < 1e-12, "MPI PDG point {i} mismatch err={err:.3e}");
            }
        }

        #[test]
        fn a_divided_image_matches_one_process() {
            let lab = Lab::new();

            // Native MPI image sharding (14 active voxels across 3 ranks, Adjoint recon) matches < 1e-12.
            let mut ph = ImagePhantom {
                dims: [4, 4, 1],
                fov_m: [0.08, 0.08, 0.01],
                tissues: vec![lab.tissue],
                m0: vec![1.0; 16],
                tissue_idx: vec![0; 16],
                ..Default::default()
            };
            ph.m0[0] = 0.0;
            ph.m0[15] = 0.0;
            let img_spec_path = lab.dir.path().join("image.json");
            std::fs::write(
                &img_spec_path,
                serde_json::to_vec(&json!({
                    "mode": "image",
                    "seq_file": lab.seq,
                    "field_t": 7.0,
                    "phantom": ph,
                    "sub_voxels": [1, 1, 1],
                    "one_pool": true,
                    "dummies": 0,
                    "recon": "adjoint",
                }))
                .unwrap(),
            )
            .unwrap();
            let out = lab.run("3", &["--mpi", img_spec_path.to_str().unwrap()]);
            assert!(
                out.status.success(),
                "mpi image failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let img_json: Value = serde_json::from_slice(&out.stdout).expect("image JSON");
            assert_eq!(img_json["result"]["workers_used"], 3);
            assert_eq!(img_json["result"]["active_voxels"], 14);
            let local_img = simulate_image(
                &lab.parsed,
                &ph,
                &ImageSettings {
                    one_pool: true,
                    recon: ReconMethod::Adjoint,
                    include_kspace: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let local_mag = local_img.magnitude.unwrap();
            let got_mag: Vec<f64> = img_json["result"]["magnitude"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let max_err =
                got_mag.iter().zip(&local_mag).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(max_err < 1e-12, "MPI image magnitude mismatch={max_err:.3e}");
        }

        #[test]
        fn walkers_over_the_ranks_give_the_exact_attenuation() {
            let lab = Lab::new();

            // Native MPI mc-diffusion pools 3,000 walkers across 3 ranks matching exact attenuation.
            let mc_spec_path = lab.dir.path().join("mc.json");
            std::fs::write(
            &mc_spec_path,
            serde_json::to_vec(&json!({
                "mode": "mc-diffusion",
                "substrate": Substrate::Free { diffusivity_m2_s: 2.0e-9 },
                "schedule": GradientSchedule::Pgse {
                    g_t_m: [0.05, 0.0, 0.0],
                    delta_s: 3e-3,
                    big_delta_s: 10e-3,
                },
                "settings": McSettings { walkers: 3_000, dt_s: 50e-6, seed: 7, ..Default::default() },
            }))
            .unwrap(),
        )
        .unwrap();
            let out = lab.run("3", &["--mpi", mc_spec_path.to_str().unwrap()]);
            assert!(
                out.status.success(),
                "mpi mc failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let mc_json: Value = serde_json::from_slice(&out.stdout).expect("mc JSON");
            assert_eq!(mc_json["result"]["workers_used"], 3);
            assert_eq!(mc_json["result"]["total_walkers"], 3_000);
            let b = mc_json["result"]["b_s_m2"].as_f64().unwrap();
            let mag = mc_json["result"]["magnitude"].as_f64().unwrap();
            let exact_att = (-b * 2.0e-9).exp();
            assert!(
                (mag - exact_att).abs() < 0.03,
                "MPI MC mag={mag:.4} vs analytical={exact_att:.4}"
            );
        }

        #[test]
        fn broken_input_stops_every_rank() {
            let lab = Lab::new();

            // Adversarial: invalid JSON on rank 0 exits non-zero cleanly without hanging workers.
            let bad_json = lab.dir.path().join("bad.json");
            std::fs::write(&bad_json, "{not valid json").unwrap();
            let out_bad = lab.run("3", &["--mpi", bad_json.to_str().unwrap()]);
            assert!(!out_bad.status.success(), "invalid JSON should fail");

            // Adversarial: invalid Pulseq inside shard fails cleanly across ranks without hanging.
            let bad_seq = lab.dir.path().join("bad.seq");
            std::fs::write(&bad_seq, "NOT A PULSEQ FILE").unwrap();
            let bad_seq_spec = lab.dir.path().join("bad_seq.json");
            std::fs::write(
                &bad_seq_spec,
                serde_json::to_vec(&json!({
                    "mode": "signal-sweep",
                    "seq_file": bad_seq,
                    "field_t": 7.0,
                    "tissue": lab.tissue,
                    "spins": 64,
                    "cycles": 1,
                    "points": POINTS,
                }))
                .unwrap(),
            )
            .unwrap();
            let out_bad_seq = lab.run("3", &["--mpi", bad_seq_spec.to_str().unwrap()]);
            assert!(!out_bad_seq.status.success(), "invalid .seq inside MPI shard should fail");
        }
    }
}
