//! Pure-Rust TCP multi-node cluster coordinator and worker (`std::net`, zero MPI / zero crates).
//!
//! Enables distributing heavy MRI simulations across multiple Macs or Linux nodes over LAN/TCP:
//! - Sharded `SignalSweep` across `(b1_rel, b0_hz)` field grids,
//! - Sharded `McDiffusion` Monte-Carlo random walks with exact sufficient-statistic reduction,
//! - Sharded `ImageKspace` 2D/3D phantom voxel partitions summed linearly in k-space and
//!   reconstructed identically to single-node execution.
//!
//! Framing: `MAGIC ("VLB2", 4B) | payload_len (u32 LE) | HMAC-SHA-256 (32B) | JSON payload`. Both
//! ends hold the same [`Key`]; without one the code only guards against damage. A worker that other
//! machines can reach must have a key. The payload itself is not encrypted, and someone who records
//! a frame can send it again, so use this within a network you trust.
//!
//! While a worker computes it sends [`WorkerResponse::Working`] at intervals. The time limit of the
//! coordinator therefore says that a worker is gone, not that its work takes long.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::mpsc::{RecvTimeoutError, channel},
    time::Duration,
};
use vlab_cest::{Model as CestModel, Prepared as CestPrepared, Spectrum as CestSpectrum};
use vlab_core::{
    GAMMA_HZ_PER_T,
    error::{Error, Kind},
    hardware::{motion::MotionModel, nonlinear::NonlinearFields},
    mt::Lineshape,
    seq,
    tissue::Tissue,
};
use vlab_em::em_fdtd::{CurrentSource, EmGrid, FdtdConfig, FdtdResult, simulate_em_fdtd};
use vlab_image::{ImagePhantom, ImageSettings, ReconMethod, reconstruct, simulate_image};
use vlab_microstructure::uncertainty::{Complex, Sampling, Scalar, repeat};
use vlab_microstructure::{
    GradientSchedule, McSettings, Substrate, high_error_warning, simulate as mc_simulate,
};
use vlab_mrs::{MrsResult, MrsSequence, MrsSettings, SpinSystem, simulate as mrs_simulate};
use vlab_solvers::signal::{self, Program, Settings as SignalSettings};

const MAGIC: &[u8; 4] = b"VLB2";
const MAGIC_CHUNK: &[u8; 4] = b"VLC2";
const HEADER_BYTES: usize = 40;
const CHUNK_BYTES: usize = 16 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const MAX_STREAM_BYTES: usize = 1024 * 1024 * 1024;
/// Without a word for this long the other side is gone.
const SILENCE: Duration = Duration::from_secs(120);
/// Workers answer one at a time, so a client that says nothing may not hold the line.
const REQUEST_SILENCE: Duration = Duration::from_secs(10);
const HEARTBEAT: Duration = Duration::from_secs(10);

/// Secret that coordinator and workers share.
#[derive(Clone, Default)]
pub struct Key(Option<[u8; 32]>);

impl Key {
    /// No secret: the code of a frame shows damage, not who sent it.
    pub fn none() -> Self {
        Self(None)
    }

    pub fn from_secret(secret: &str) -> Result<Self, Error> {
        if secret.trim().len() < 16 {
            return Err(Kind::Usage.error("the cluster key must have at least 16 characters"));
        }
        Ok(Self(Some(Sha256::digest(secret.trim().as_bytes()).into())))
    }

    /// HMAC-SHA-256 (RFC 2104) of the parts after each other.
    fn code(&self, parts: &[&[u8]]) -> [u8; 32] {
        let key = self.0.unwrap_or_default();
        let pad = |with: u8| {
            let mut block = [with; 64];
            for (b, k) in block.iter_mut().zip(key) {
                *b ^= k;
            }
            block
        };
        let mut inner = Sha256::new().chain_update(pad(0x36));
        for part in parts {
            inner.update(part);
        }
        Sha256::new().chain_update(pad(0x5c)).chain_update(inner.finalize()).finalize().into()
    }
}

fn write_frame<T: Serialize>(stream: &mut TcpStream, key: &Key, msg: &T) -> Result<(), Error> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| Kind::Refused.error(format!("cluster serialize failed: {e}")))?;
    if payload.len() <= MAX_FRAME_BYTES {
        let len = (payload.len() as u32).to_le_bytes();
        let mut header = [0u8; HEADER_BYTES];
        header[..4].copy_from_slice(MAGIC);
        header[4..8].copy_from_slice(&len);
        header[8..].copy_from_slice(&key.code(&[&len, &payload]));
        return stream
            .write_all(&header)
            .and_then(|()| stream.write_all(&payload))
            .and_then(|()| stream.flush())
            .map_err(|e| Kind::File.error(format!("cluster TCP write failed: {e}")));
    }
    if payload.len() > MAX_STREAM_BYTES {
        return Err(Kind::Refused.error("cluster payload exceeds 1 GiB streaming limit"));
    }
    // Chunked authenticated streaming (`VLC2`) for payloads larger than 128 MiB.
    let n_chunks = payload.len().div_ceil(CHUNK_BYTES) as u32;
    let total_len = (payload.len() as u64).to_le_bytes();
    let n_bytes = n_chunks.to_le_bytes();
    let mut head = [0u8; HEADER_BYTES];
    head[..4].copy_from_slice(MAGIC_CHUNK);
    head[4..8].copy_from_slice(&n_bytes);
    head[8..].copy_from_slice(&key.code(&[MAGIC_CHUNK, &n_bytes, &total_len]));
    stream
        .write_all(&head)
        .and_then(|()| stream.write_all(&total_len))
        .map_err(|e| Kind::File.error(format!("cluster chunk header write failed: {e}")))?;
    for (ci, chunk) in payload.chunks(CHUNK_BYTES).enumerate() {
        let idx_b = (ci as u32).to_le_bytes();
        let clen = (chunk.len() as u32).to_le_bytes();
        let mac = key.code(&[&idx_b, &clen, chunk]);
        stream
            .write_all(&clen)
            .and_then(|()| stream.write_all(&mac))
            .and_then(|()| stream.write_all(chunk))
            .map_err(|e| Kind::File.error(format!("cluster chunk write failed: {e}")))?;
    }
    stream.flush().map_err(|e| Kind::File.error(format!("cluster flush failed: {e}")))
}

fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream, key: &Key) -> Result<T, Error> {
    let mut header = [0u8; HEADER_BYTES];
    stream
        .read_exact(&mut header)
        .map_err(|e| Kind::File.error(format!("cluster TCP read header failed: {e}")))?;
    if &header[..4] == MAGIC_CHUNK {
        let n_bytes = [header[4], header[5], header[6], header[7]];
        let n_chunks = u32::from_le_bytes(n_bytes) as usize;
        let mut total_b = [0u8; 8];
        stream
            .read_exact(&mut total_b)
            .map_err(|e| Kind::File.error(format!("cluster chunk total read failed: {e}")))?;
        let total = u64::from_le_bytes(total_b) as usize;
        if total > MAX_STREAM_BYTES || n_chunks == 0 || n_chunks > 1024 {
            return Err(Kind::Refused.error("invalid cluster chunked stream header"));
        }
        let want = key.code(&[MAGIC_CHUNK, &n_bytes, &total_b]);
        if want.iter().zip(&header[8..]).fold(0, |d, (a, b)| d | (a ^ b)) != 0 {
            return Err(Kind::Refused.error("cluster frame damaged, or sent with another key"));
        }
        // Memory follows what arrives per verified chunk, never what the header alone promises.
        let mut payload = Vec::new();
        for ci in 0..n_chunks {
            let mut clen_b = [0u8; 4];
            let mut mac = [0u8; 32];
            stream
                .read_exact(&mut clen_b)
                .and_then(|()| stream.read_exact(&mut mac))
                .map_err(|e| Kind::File.error(format!("cluster chunk meta read failed: {e}")))?;
            let clen = u32::from_le_bytes(clen_b) as usize;
            if clen > CHUNK_BYTES || payload.len().saturating_add(clen) > total {
                return Err(Kind::Refused.error("cluster chunk length out of bounds"));
            }
            let start = payload.len();
            payload.resize(start + clen, 0);
            stream
                .read_exact(&mut payload[start..])
                .map_err(|e| Kind::File.error(format!("cluster chunk body read failed: {e}")))?;
            let idx_b = (ci as u32).to_le_bytes();
            let want_c = key.code(&[&idx_b, &clen_b, &payload[start..]]);
            if want_c.iter().zip(&mac).fold(0, |d, (a, b)| d | (a ^ b)) != 0 {
                return Err(Kind::Refused.error("cluster frame damaged, or sent with another key"));
            }
        }
        if payload.len() != total {
            return Err(Kind::Refused.error("cluster chunked stream length mismatch"));
        }
        return serde_json::from_slice(&payload)
            .map_err(|e| Kind::Usage.error(format!("cluster deserialize failed: {e}")));
    }
    if &header[..4] != MAGIC {
        return Err(Kind::Refused.error("invalid cluster frame magic"));
    }
    let len_bytes = [header[4], header[5], header[6], header[7]];
    let len = u32::from_le_bytes(len_bytes) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(Kind::Refused.error("cluster frame length exceeds 128 MiB limit"));
    }
    // Memory follows what arrives, not what the header promises.
    let mut payload = Vec::new();
    let got = stream
        .take(len as u64)
        .read_to_end(&mut payload)
        .map_err(|e| Kind::File.error(format!("cluster TCP read payload failed: {e}")))?;
    if got != len {
        return Err(Kind::File.error("cluster frame ended early"));
    }
    let want = key.code(&[&len_bytes, &payload]);
    // Look at every byte, so that the time taken says nothing about where they differ.
    if want.iter().zip(&header[8..]).fold(0, |d, (a, b)| d | (a ^ b)) != 0 {
        return Err(Kind::Refused.error("cluster frame damaged, or sent with another key"));
    }
    serde_json::from_slice(&payload)
        .map_err(|e| Kind::Usage.error(format!("cluster deserialize failed: {e}")))
}

/// Optional physics and hardware settings forwarded to every distributed image shard.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DistributedImageOptions {
    #[serde(default)]
    pub whole_voxels: bool,
    #[serde(default)]
    pub lineshape: Lineshape,
    #[serde(default)]
    pub lab_frame: bool,
    #[serde(default)]
    pub use_metal: bool,
    #[serde(default)]
    pub rf_grad_delay_s: f64,
    #[serde(default)]
    pub rf_compression_ut: Option<f64>,
    #[serde(default)]
    pub rf_am_pm_deg: f64,
    #[serde(default)]
    pub measured_trajectory: bool,
    #[serde(default)]
    pub stimulated_echo: bool,
    #[serde(default)]
    pub nonlinear: Option<NonlinearFields>,
    #[serde(default)]
    pub motion: Option<MotionModel>,
}

/// Request sent from coordinator to a TCP or MPI worker node.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum WorkerRequest {
    Ping,
    Shutdown,
    SignalSweepShard {
        seq_text: String,
        field_t: f64,
        tissue: Tissue,
        spins: usize,
        cycles: Option<usize>,
        /// List of `(b1_rel, b0_hz)` grid points assigned to this worker.
        points: Vec<[f64; 2]>,
    },
    McDiffusionShard {
        substrate: Substrate,
        schedule: GradientSchedule,
        settings: Box<McSettings>,
    },
    ImageKspaceShard {
        seq_text: String,
        field_t: f64,
        phantom: Box<ImagePhantom>,
        sub_voxels: [usize; 3],
        one_pool: bool,
        dummies: usize,
        #[serde(default)]
        options: Box<DistributedImageOptions>,
    },
    PdgSweepShard {
        seq_text: String,
        field_t: f64,
        tissue: Tissue,
        cycles: Option<usize>,
        points: Vec<[f64; 2]>,
    },
    CestSweepShard {
        seq_text: String,
        model: Box<CestModel>,
        points: Vec<[f64; 2]>,
        #[serde(default)]
        use_metal: bool,
    },
    EmFdtdChannelsShard {
        grid: Box<EmGrid>,
        channels: Vec<Vec<CurrentSource>>,
        config: FdtdConfig,
    },
    MrsGridShard {
        system: Box<SpinSystem>,
        sequence: Box<MrsSequence>,
        settings: MrsSettings,
        /// Per-voxel `[b1_rel, b0_hz]` shifts evaluated on this shard.
        points: Vec<[f64; 2]>,
    },
}

/// Response returned from a TCP or MPI worker node.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum WorkerResponse {
    Pong {
        version: String,
        threads: usize,
        metal_available: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        host: Option<String>,
    },
    AckShutdown,
    /// Still computing; the answer follows on the same connection.
    Working,
    SignalSweepOut {
        /// Per-point readout complex signal `[point][readout] = [re, im]`.
        signals: Vec<Vec<[f64; 2]>>,
    },
    McDiffusionOut {
        walkers: usize,
        signal: [f64; 2],
        stderr: f64,
        warnings: Vec<String>,
        msd_m2: f64,
        b_s_m2: f64,
        q_peak_per_m: f64,
        steps: usize,
        membrane_crossings: u64,
        membrane_reflections: u64,
        bounce_cap_hits: u64,
    },
    ImageKspaceOut {
        dims: [usize; 3],
        coils: usize,
        active_voxels: usize,
        k_per_m: Vec<[f64; 3]>,
        kspace: Vec<Vec<[f64; 2]>>,
        warnings: Vec<String>,
    },
    PdgSweepOut {
        signals: Vec<Vec<[f64; 2]>>,
        longitudinal: Vec<Vec<f64>>,
        warnings: Vec<String>,
    },
    CestSweepOut {
        spectra: Vec<CestSpectrum>,
    },
    EmFdtdChannelsOut {
        results: Vec<FdtdResult>,
    },
    MrsGridOut {
        results: Vec<MrsResult>,
    },
    Error {
        message: String,
    },
}

/// Pure-Rust TCP worker server (`vlab worker --listen <addr>`).
pub struct WorkerServer {
    listener: TcpListener,
    key: Key,
}

impl WorkerServer {
    /// Listen on `addr`. Anywhere but on this machine alone, a key is required.
    pub fn bind(addr: &str, key: Key) -> Result<Self, Error> {
        let failed = |e| Kind::File.error(format!("failed to bind worker on {addr}: {e}"));
        let listener = TcpListener::bind(addr).map_err(failed)?;
        if key.0.is_none() && !listener.local_addr().map_err(failed)?.ip().is_loopback() {
            return Err(Kind::Refused.error(format!(
                "a worker on {addr} can be reached from other machines; give it a cluster key"
            )));
        }
        Ok(Self { listener, key })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, Error> {
        self.listener
            .local_addr()
            .map_err(|e| Kind::File.error(format!("worker local_addr failed: {e}")))
    }

    /// Serve incoming coordinator requests sequentially until a `Shutdown` request arrives
    /// (or `max_requests` have been served when `Some(n)`).
    pub fn serve(&self, max_requests: Option<usize>) -> Result<usize, Error> {
        let mut handled = 0usize;
        for incoming in self.listener.incoming() {
            // A connection that breaks off is no reason to stop serving the others.
            let Ok(mut stream) = incoming else { continue };
            let _ = stream.set_read_timeout(Some(REQUEST_SILENCE));
            let _ = stream.set_write_timeout(Some(SILENCE));

            let req: WorkerRequest = match read_frame(&mut stream, &self.key) {
                Ok(r) => r,
                Err(e) => {
                    let sorry = WorkerResponse::Error { message: e.message };
                    let _ = write_frame(&mut stream, &self.key, &sorry);
                    continue;
                }
            };
            let stop = matches!(req, WorkerRequest::Shutdown);
            answer(&mut stream, &self.key, HEARTBEAT, move || handle_request(req));
            handled += 1;
            if stop || max_requests.is_some_and(|lim| handled >= lim) {
                break;
            }
        }
        Ok(handled)
    }
}

/// Work out the answer and send it, with a sign of life every `beat` until it is there.
fn answer(
    stream: &mut TcpStream,
    key: &Key,
    beat: Duration,
    work: impl FnOnce() -> WorkerResponse + Send,
) {
    std::thread::scope(|scope| {
        let (done, wait) = channel();
        scope.spawn(move || {
            let resp = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
                Ok(r) => r,
                Err(_) => WorkerResponse::Error { message: "the worker crashed".into() },
            };
            let _ = done.send(resp);
        });
        let resp = loop {
            match wait.recv_timeout(beat) {
                Ok(resp) => break resp,
                Err(RecvTimeoutError::Timeout) => {
                    let _ = write_frame(stream, key, &WorkerResponse::Working);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    break WorkerResponse::Error { message: "the worker crashed".into() };
                }
            }
        };
        let _ = write_frame(stream, key, &resp);
    });
}

/// Execute a request while catching panics so neither TCP nor MPI workers hang their coordinator.
pub(crate) fn handle_request_safe(req: WorkerRequest) -> WorkerResponse {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle_request(req))) {
        Ok(r) => r,
        Err(_) => WorkerResponse::Error { message: "the worker crashed".into() },
    }
}

fn current_host_name() -> Option<String> {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::env::var("SLURMD_NODENAME").ok())
        .or_else(|| std::env::var("PMIX_HOSTNAME").ok())
        .filter(|s| !s.trim().is_empty())
}

fn handle_request(req: WorkerRequest) -> WorkerResponse {
    match req {
        WorkerRequest::Ping => WorkerResponse::Pong {
            version: env!("CARGO_PKG_VERSION").into(),
            threads: rayon::current_num_threads(),
            metal_available: vlab_core::metal::is_available(),
            host: current_host_name(),
        },
        WorkerRequest::Shutdown => WorkerResponse::AckShutdown,
        WorkerRequest::SignalSweepShard { seq_text, field_t, tissue, spins, cycles, points } => {
            let parsed = match seq::parse(&seq_text, field_t) {
                Ok(s) => s,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            let prog = match Program::new(&parsed) {
                Ok(p) => p,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            let mut out = Vec::with_capacity(points.len());
            for [b1, b0] in points {
                let set = SignalSettings { b1, b0, spins, cycles, ..SignalSettings::default() };
                match signal::simulate(&prog, &tissue.pools, &set) {
                    Ok(res) => {
                        out.push(res.transverse.into_iter().map(|(r, i)| [r, i]).collect());
                    }
                    Err(e) => return WorkerResponse::Error { message: e.message },
                }
            }
            WorkerResponse::SignalSweepOut { signals: out }
        }
        WorkerRequest::McDiffusionShard { substrate, schedule, settings } => {
            match mc_simulate(&substrate, &schedule, *settings) {
                Ok(r) => WorkerResponse::McDiffusionOut {
                    walkers: r.walkers,
                    signal: r.signal,
                    stderr: r.stderr,
                    warnings: r.warnings,
                    msd_m2: r.msd_m2,
                    b_s_m2: r.b_s_m2,
                    q_peak_per_m: r.q_peak_per_m,
                    steps: r.steps,
                    membrane_crossings: r.membrane_crossings,
                    membrane_reflections: r.membrane_reflections,
                    bounce_cap_hits: r.bounce_cap_hits,
                },
                Err(e) => WorkerResponse::Error { message: e.message },
            }
        }
        WorkerRequest::ImageKspaceShard {
            seq_text,
            field_t,
            phantom,
            sub_voxels,
            one_pool,
            dummies,
            options,
        } => {
            let parsed = match seq::parse(&seq_text, field_t) {
                Ok(s) => s,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            let set = ImageSettings {
                sub_voxels,
                whole_voxels: options.whole_voxels,
                one_pool,
                lineshape: options.lineshape,
                dummies,
                recon: ReconMethod::None,
                include_kspace: true,
                field_t,
                rf_grad_delay_s: options.rf_grad_delay_s,
                rf_compression_ut: options.rf_compression_ut,
                rf_am_pm_deg: options.rf_am_pm_deg,
                measured_trajectory: options.measured_trajectory,
                stimulated_echo: options.stimulated_echo,
                nonlinear: options.nonlinear,
                motion: options.motion,
                lab_frame: options.lab_frame,
                use_metal: options.use_metal,
                ..ImageSettings::default()
            };
            match simulate_image(&parsed, &phantom, &set) {
                Ok(r) => WorkerResponse::ImageKspaceOut {
                    dims: r.dims,
                    coils: r.coils,
                    active_voxels: r.active_voxels,
                    k_per_m: r.k_per_m,
                    kspace: r.kspace.unwrap_or_default(),
                    warnings: r.warnings,
                },
                Err(e) => WorkerResponse::Error { message: e.message },
            }
        }
        WorkerRequest::PdgSweepShard { seq_text, field_t, tissue, cycles, points } => {
            let parsed = match seq::parse(&seq_text, field_t) {
                Ok(s) => s,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            let mut signals = Vec::with_capacity(points.len());
            let mut longitudinal = Vec::with_capacity(points.len());
            let mut warnings = Vec::new();
            for &[b1, b0] in &points {
                let set =
                    vlab_solvers::pdg::PdgSettings { b1, b0_hz: b0, cycles, ..Default::default() };
                match vlab_solvers::pdg::simulate(&parsed, &tissue.pools, tissue.t2star, &set) {
                    Ok(res) => {
                        signals.push(res.transverse);
                        longitudinal.push(res.longitudinal);
                        merge_warnings(&mut warnings, res.warnings);
                    }
                    Err(e) => return WorkerResponse::Error { message: e.message },
                }
            }
            WorkerResponse::PdgSweepOut { signals, longitudinal, warnings }
        }
        WorkerRequest::CestSweepShard { seq_text, model, points, use_metal } => {
            let sat = match seq::saturation::parse(&seq_text, model.field, model.gamma_hz_per_t) {
                Ok(s) => s,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            let prep = match CestPrepared::new(&sat, &model) {
                Ok(p) => p,
                Err(e) => return WorkerResponse::Error { message: e.message },
            };
            if use_metal {
                let pts: Vec<(f64, f64)> = points.iter().map(|&[b1, b0]| (b1, b0)).collect();
                match prep.at_batch_metal(&pts) {
                    Ok(spectra) => WorkerResponse::CestSweepOut { spectra },
                    Err(e) => WorkerResponse::Error { message: e.message },
                }
            } else {
                let spectra: Result<Vec<_>, _> =
                    points.par_iter().map(|&[b1, b0]| prep.at(b1, b0)).collect();
                match spectra {
                    Ok(spectra) => WorkerResponse::CestSweepOut { spectra },
                    Err(e) => WorkerResponse::Error { message: e.message },
                }
            }
        }
        WorkerRequest::EmFdtdChannelsShard { grid, channels, config } => {
            let mut results = Vec::with_capacity(channels.len());
            for srcs in &channels {
                match simulate_em_fdtd(&grid, srcs, config) {
                    Ok(r) => results.push(r),
                    Err(e) => return WorkerResponse::Error { message: e.message },
                }
            }
            WorkerResponse::EmFdtdChannelsOut { results }
        }
        WorkerRequest::MrsGridShard { system, sequence, settings, points } => {
            let hz_per_ppm = GAMMA_HZ_PER_T * settings.field_t * 1e-6;
            if !(hz_per_ppm.is_finite() && hz_per_ppm > 0.0) {
                return WorkerResponse::Error {
                    message: "MRS field_t must be finite and positive".into(),
                };
            }
            let results: Result<Vec<_>, _> = points
                .par_iter()
                .map(|&[b1_rel, b0_hz]| {
                    if !(b1_rel.is_finite() && b1_rel > 0.0 && b0_hz.is_finite()) {
                        return Err(Kind::Usage.error(
                            "MRS grid points require finite positive b1_rel and finite b0_hz",
                        ));
                    }
                    let mut sys = (*system).clone();
                    let shift_ppm = b0_hz / hz_per_ppm;
                    for s in &mut sys.shifts_ppm {
                        *s += shift_ppm;
                    }
                    let mut cfg = settings;
                    cfg.b1_scale *= b1_rel;
                    mrs_simulate(&sys, &sequence, cfg)
                })
                .collect();
            match results {
                Ok(results) => WorkerResponse::MrsGridOut { results },
                Err(e) => WorkerResponse::Error { message: e.message },
            }
        }
    }
}

/// Send one request to a worker and wait for its answer, however long it keeps working.
pub fn send_request(addr: &str, key: &Key, req: &WorkerRequest) -> Result<WorkerResponse, Error> {
    let mut stream = TcpStream::connect(addr)
        .map_err(|e| Kind::File.error(format!("cluster connect to {addr} failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(SILENCE));
    let _ = stream.set_write_timeout(Some(SILENCE));
    write_frame(&mut stream, key, req)?;
    loop {
        match read_frame(&mut stream, key)? {
            WorkerResponse::Working => {}
            WorkerResponse::Error { message } => {
                return Err(Kind::Refused.error(format!("worker {addr} error: {message}")));
            }
            resp => return Ok(resp),
        }
    }
}

/// Add the warnings of one shard that no other shard gave.
fn merge_warnings(all: &mut Vec<String>, more: Vec<String>) {
    for w in more {
        if !all.contains(&w) {
            all.push(w);
        }
    }
}

/// Transport-agnostic shard executor implemented by TCP [`Cluster`], HPC SPMD [`HpcCluster`],
/// and native C `libmpi` [`crate::mpi::MpiWorld`].
pub trait ShardExecutor {
    /// Number of parallel worker slots available to shard work across.
    fn worker_count(&self) -> usize;

    /// Dispatch a batch of requests in parallel and return replies in the exact same order.
    fn dispatch(&self, requests: Vec<WorkerRequest>) -> Result<Vec<WorkerResponse>, Error>;
}

/// The workers of one coordinator and the key that they share with it.
#[derive(Clone)]
pub struct Cluster {
    pub workers: Vec<String>,
    pub key: Key,
}

impl Cluster {
    /// Send a clean `Shutdown` request to every worker in this cluster.
    pub fn shutdown_all(&self) -> Result<(), Error> {
        let mut first_err = None;
        for addr in &self.workers {
            if let Err(e) = send_request(addr, &self.key, &WorkerRequest::Shutdown)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl ShardExecutor for Cluster {
    fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Send every request to a worker at the same time; the answers keep the order of the requests.
    fn dispatch(&self, requests: Vec<WorkerRequest>) -> Result<Vec<WorkerResponse>, Error> {
        if self.workers.is_empty() {
            return Err(
                Kind::Usage.error("cluster coordinator requires at least one worker address")
            );
        }
        std::thread::scope(|scope| {
            let running: Vec<_> = requests
                .into_iter()
                .zip(self.workers.iter().cycle())
                .map(|(req, addr)| scope.spawn(move || send_request(addr, &self.key, &req)))
                .collect();
            running
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| Kind::Refused.error("cluster dispatch thread panicked"))?
                })
                .collect()
        })
    }
}

/// SPMD HPC cluster executor where rank 0 computes shard 0 locally in parallel with remote worker
/// ranks `1..world_size` connected over TCP (achieving 100% rank utilization, including single-rank
/// runs).
#[derive(Clone)]
pub struct HpcCluster {
    pub remote: Cluster,
}

impl ShardExecutor for HpcCluster {
    fn worker_count(&self) -> usize {
        1 + self.remote.workers.len()
    }

    fn dispatch(&self, requests: Vec<WorkerRequest>) -> Result<Vec<WorkerResponse>, Error> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if self.remote.workers.is_empty() {
            let mut out = Vec::with_capacity(requests.len());
            for req in requests {
                let resp = handle_request_safe(req);
                if let WorkerResponse::Error { message } = resp {
                    return Err(Kind::Refused.error(format!("rank 0 error: {message}")));
                }
                out.push(resp);
            }
            return Ok(out);
        }
        let mut iter = requests.into_iter();
        let local_req = iter.next().expect("non-empty requests");
        let remote_reqs: Vec<WorkerRequest> = iter.collect();
        if remote_reqs.is_empty() {
            let local_resp = handle_request_safe(local_req);
            if let WorkerResponse::Error { message } = local_resp {
                return Err(Kind::Refused.error(format!("rank 0 error: {message}")));
            }
            return Ok(vec![local_resp]);
        }
        std::thread::scope(|scope| {
            let remote_handle = scope.spawn(|| self.remote.dispatch(remote_reqs));
            let local_resp = handle_request_safe(local_req);
            let remote_res = remote_handle
                .join()
                .map_err(|_| Kind::Refused.error("HPC cluster dispatch thread panicked"))??;
            if let WorkerResponse::Error { message } = local_resp {
                return Err(Kind::Refused.error(format!("rank 0 error: {message}")));
            }
            let mut all = Vec::with_capacity(1 + remote_res.len());
            all.push(local_resp);
            all.extend(remote_res);
            Ok(all)
        })
    }
}

/// Coordinate a distributed `(b1_rel, b0_hz)` signal sweep across `cluster`, preserving exact point order.
pub fn run_distributed_signal_sweep<E: ShardExecutor + ?Sized>(
    cluster: &E,
    seq_text: &str,
    field_t: f64,
    tissue: &Tissue,
    spins: usize,
    cycles: Option<usize>,
    points: &[[f64; 2]],
) -> Result<Vec<Vec<[f64; 2]>>, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || points.is_empty() {
        return Err(Kind::Usage.error("distributed signal sweep requires workers and points"));
    }
    let n_shards = workers.min(points.len());
    let chunk = points.len().div_ceil(n_shards);
    let mut reqs = Vec::with_capacity(n_shards);
    for slice in points.chunks(chunk) {
        reqs.push(WorkerRequest::SignalSweepShard {
            seq_text: seq_text.to_string(),
            field_t,
            tissue: *tissue,
            spins,
            cycles,
            points: slice.to_vec(),
        });
    }
    let resps = cluster.dispatch(reqs)?;
    let mut all = Vec::with_capacity(points.len());
    for resp in resps {
        match resp {
            WorkerResponse::SignalSweepOut { signals } => all.extend(signals),
            _ => return Err(Kind::Refused.error("unexpected worker response for signal sweep")),
        }
    }
    Ok(all)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DistributedMcSampling {
    pub signal: Complex,
    pub adc_m2_s: Scalar,
    pub msd_m2: Scalar,
}

/// Combined summary of a distributed Monte-Carlo diffusion simulation across multiple nodes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedMcResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc_uncertainty: Option<Sampling<DistributedMcSampling>>,
    pub workers_used: usize,
    pub total_walkers: usize,
    pub signal: [f64; 2],
    pub magnitude: f64,
    /// Standard error of the pooled signal.
    pub stderr: f64,
    pub warnings: Vec<String>,
    pub b_s_m2: f64,
    pub q_peak_per_m: f64,
    pub adc_m2_s: f64,
    pub msd_m2: f64,
    pub steps: usize,
    pub membrane_crossings: u64,
    pub membrane_reflections: u64,
    pub bounce_cap_hits: u64,
}

/// Coordinate a distributed Monte-Carlo diffusion run across `cluster` with another seed per shard.
/// The signals are averaged by number of walkers.
pub fn run_distributed_mc_diffusion<E: ShardExecutor + ?Sized>(
    cluster: &E,
    substrate: &Substrate,
    schedule: &GradientSchedule,
    settings: &McSettings,
) -> Result<DistributedMcResult, Error> {
    let (mut first, report) = repeat(
        settings,
        |batch| distributed_mc_once(cluster, substrate, schedule, batch),
        |step, s: &mut DistributedMcSampling, r| {
            step.complex(&mut s.signal, r.signal)?;
            step.scalar(&mut s.adc_m2_s, r.adc_m2_s)?;
            step.scalar(&mut s.msd_m2, r.msd_m2)
        },
        |r| &mut r.warnings,
    )?;
    first.mc_uncertainty = report;
    Ok(first)
}

fn distributed_mc_once<E: ShardExecutor + ?Sized>(
    cluster: &E,
    substrate: &Substrate,
    schedule: &GradientSchedule,
    settings: &McSettings,
) -> Result<DistributedMcResult, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || settings.walkers == 0 {
        return Err(Kind::Usage.error("distributed MC requires >= 1 worker and walkers > 0"));
    }
    if !settings.echo_times_s.is_empty() {
        return Err(Kind::Refused.error("distributed MC returns no echoes; leave out echo_times_s"));
    }
    let n_shards = workers.min(settings.walkers);
    let base = settings.walkers / n_shards;
    let rem = settings.walkers % n_shards;
    let mut reqs = Vec::with_capacity(n_shards);
    for s in 0..n_shards {
        let w = base + usize::from(s < rem);
        let mut sub_set = settings.clone();
        sub_set.walkers = w;
        sub_set.seed = settings.seed.wrapping_add((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        reqs.push(WorkerRequest::McDiffusionShard {
            substrate: substrate.clone(),
            schedule: schedule.clone(),
            settings: Box::new(sub_set),
        });
    }
    let resps = cluster.dispatch(reqs)?;

    let mut total_w = 0usize;
    let (mut sum_re, mut sum_im, mut sum_msd, mut sum_var) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut warnings = Vec::new();
    let (mut crossings, mut reflections, mut bounce_cap_hits) = (0u64, 0u64, 0u64);
    let (mut b_s_m2, mut q_peak_per_m, mut steps) = (0.0, 0.0, 0usize);

    for resp in resps {
        match resp {
            WorkerResponse::McDiffusionOut {
                walkers,
                signal,
                stderr,
                warnings: mut told,
                msd_m2,
                b_s_m2: b,
                q_peak_per_m: q,
                steps: st,
                membrane_crossings,
                membrane_reflections,
                bounce_cap_hits: cap,
            } => {
                let wf = walkers as f64;
                total_w += walkers;
                sum_re += wf * signal[0];
                sum_im += wf * signal[1];
                sum_msd += wf * msd_m2;
                sum_var += (wf * stderr).powi(2);
                // Whether there are enough walkers shows in the pooled error.
                let own = high_error_warning(stderr);
                told.retain(|w| Some(w) != own.as_ref());
                merge_warnings(&mut warnings, told);
                b_s_m2 = b;
                q_peak_per_m = q;
                steps = st;
                crossings += membrane_crossings;
                reflections += membrane_reflections;
                bounce_cap_hits += cap;
            }
            _ => return Err(Kind::Refused.error("unexpected worker response for MC diffusion")),
        }
    }
    let inv = 1.0 / (total_w as f64).max(1.0);
    let signal = [sum_re * inv, sum_im * inv];
    let magnitude = signal[0].hypot(signal[1]);
    let stderr = sum_var.sqrt() * inv;
    warnings.extend(high_error_warning(stderr));
    let adc_m2_s =
        if b_s_m2 > 0.0 && magnitude > 1e-15 { -(magnitude.min(1.0)).ln() / b_s_m2 } else { 0.0 };
    Ok(DistributedMcResult {
        mc_uncertainty: None,
        workers_used: n_shards,
        total_walkers: total_w,
        signal,
        magnitude,
        stderr,
        warnings,
        b_s_m2,
        q_peak_per_m,
        adc_m2_s,
        msd_m2: sum_msd * inv,
        steps,
        membrane_crossings: crossings,
        membrane_reflections: reflections,
        bounce_cap_hits,
    })
}

/// Output of a distributed 2D/3D phantom image simulation across multiple worker nodes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedImageResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc_uncertainty: Option<Sampling<vlab_image::ImageSampling>>,
    pub workers_used: usize,
    pub dims: [usize; 3],
    pub coils: usize,
    pub active_voxels: usize,
    pub kspace: Vec<Vec<[f64; 2]>>,
    pub magnitude: Vec<f64>,
    pub peak_magnitude: f64,
    pub warnings: Vec<String>,
}

/// Coordinate a distributed 2D/3D MRI image simulation by partitioning active phantom voxels across
/// `cluster`, summing their exact complex k-space contributions linearly, and reconstructing once.
#[allow(clippy::too_many_arguments)]
pub fn run_distributed_image<E: ShardExecutor + ?Sized>(
    cluster: &E,
    seq_text: &str,
    field_t: f64,
    phantom: &ImagePhantom,
    sub_voxels: [usize; 3],
    one_pool: bool,
    dummies: usize,
    recon_method: ReconMethod,
) -> Result<DistributedImageResult, Error> {
    run_distributed_image_with(
        cluster,
        seq_text,
        field_t,
        phantom,
        sub_voxels,
        one_pool,
        dummies,
        recon_method,
        &DistributedImageOptions::default(),
    )
}

/// Like [`run_distributed_image`], forwarding additional physics/hardware options to every shard.
#[allow(clippy::too_many_arguments)]
pub fn run_distributed_image_with<E: ShardExecutor + ?Sized>(
    cluster: &E,
    seq_text: &str,
    field_t: f64,
    phantom: &ImagePhantom,
    sub_voxels: [usize; 3],
    one_pool: bool,
    dummies: usize,
    recon_method: ReconMethod,
    options: &DistributedImageOptions,
) -> Result<DistributedImageResult, Error> {
    phantom.validate()?;
    let mc = phantom.mc_settings.as_ref().cloned().unwrap_or_default();
    if mc.mc_repeats > 1
        && !phantom.mc_idx.iter().zip(&phantom.m0).any(|(i, &m)| i.is_some() && m > 0.0)
    {
        return Err(Kind::Usage.error("mc_repeats requires active MC voxels"));
    }
    let (mut first, report) = repeat(
        &mc,
        |batch| {
            let active_indices: Vec<usize> = phantom
                .m0
                .iter()
                .enumerate()
                .filter_map(|(i, &m)| (m > 0.0).then_some(i))
                .collect();
            let workers = cluster.worker_count();
            if workers == 0 || active_indices.is_empty() {
                return Err(
                    Kind::Usage.error("distributed image requires workers and active voxels")
                );
            }
            let n_shards = workers.min(active_indices.len());
            let chunk = active_indices.len().div_ceil(n_shards);
            let mut reqs = Vec::with_capacity(n_shards);
            for slice in active_indices.chunks(chunk) {
                let mut sub_ph = phantom.clone();
                if let Some(settings) = &mut sub_ph.mc_settings {
                    settings.mc_repeats = 1;
                    settings.seed = batch.seed;
                }
                sub_ph.m0.fill(0.0);
                for &idx in slice {
                    sub_ph.m0[idx] = phantom.m0[idx];
                }
                reqs.push(WorkerRequest::ImageKspaceShard {
                    seq_text: seq_text.to_string(),
                    field_t,
                    phantom: Box::new(sub_ph),
                    sub_voxels,
                    one_pool,
                    dummies,
                    options: Box::new(options.clone()),
                });
            }
            let resps = cluster.dispatch(reqs)?;

            let mut total_kspace: Vec<Vec<[f64; 2]>> = Vec::new();
            let mut k_per_m: Vec<[f64; 3]> = Vec::new();
            let mut coils = 0usize;
            let mut total_active = 0usize;
            let mut warnings = Vec::new();

            for resp in resps {
                match resp {
                    WorkerResponse::ImageKspaceOut {
                        coils: c,
                        active_voxels,
                        k_per_m: kp,
                        kspace,
                        warnings: told,
                        ..
                    } => {
                        total_active += active_voxels;
                        merge_warnings(&mut warnings, told);
                        if total_kspace.is_empty() {
                            coils = c;
                            k_per_m = kp;
                            total_kspace = kspace;
                        } else {
                            for (dst_c, src_c) in total_kspace.iter_mut().zip(&kspace) {
                                for (d, s) in dst_c.iter_mut().zip(src_c) {
                                    d[0] += s[0];
                                    d[1] += s[1];
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(
                            Kind::Refused.error("unexpected worker response for image shard")
                        );
                    }
                }
            }

            let rec = reconstruct(phantom, &k_per_m, &total_kspace, recon_method)?;
            merge_warnings(&mut warnings, rec.warnings);
            let peak = rec.magnitude.iter().copied().fold(0.0_f64, f64::max);
            Ok(DistributedImageResult {
                mc_uncertainty: None,
                workers_used: n_shards,
                dims: phantom.dims,
                coils,
                active_voxels: total_active,
                kspace: total_kspace,
                magnitude: rec.magnitude,
                peak_magnitude: peak,
                warnings,
            })
        },
        |step, stats: &mut vlab_image::ImageSampling, r| {
            stats.observe(step, &r.kspace, &[], &r.magnitude, r.peak_magnitude)
        },
        |r| &mut r.warnings,
    )?;
    first.mc_uncertainty = report;
    Ok(first)
}

/// Distributed PDG `(B1, B0)` sweep across all workers in `cluster`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedPdgResult {
    pub workers_used: usize,
    pub points: Vec<[f64; 2]>,
    pub signals: Vec<Vec<[f64; 2]>>,
    pub longitudinal: Vec<Vec<f64>>,
    pub warnings: Vec<String>,
}

pub fn distributed_pdg_sweep<E: ShardExecutor + ?Sized>(
    cluster: &E,
    seq_text: &str,
    field_t: f64,
    tissue: Tissue,
    cycles: Option<usize>,
    points: &[[f64; 2]],
) -> Result<DistributedPdgResult, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || points.is_empty() {
        return Err(Kind::Usage.error("PDG sweep requires at least one worker and (b1, b0) point"));
    }
    let n_shards = workers.min(points.len());
    let chunk = points.len().div_ceil(n_shards);
    let reqs: Vec<WorkerRequest> = points
        .chunks(chunk)
        .map(|pts| WorkerRequest::PdgSweepShard {
            seq_text: seq_text.to_string(),
            field_t,
            tissue,
            cycles,
            points: pts.to_vec(),
        })
        .collect();
    let resps = cluster.dispatch(reqs)?;
    let mut all_sig = Vec::with_capacity(points.len());
    let mut all_mz = Vec::with_capacity(points.len());
    let mut warnings = Vec::new();
    for resp in resps {
        match resp {
            WorkerResponse::PdgSweepOut { signals, longitudinal, warnings: w } => {
                all_sig.extend(signals);
                all_mz.extend(longitudinal);
                merge_warnings(&mut warnings, w);
            }
            _ => return Err(Kind::Refused.error("unexpected worker response for PDG shard")),
        }
    }
    Ok(DistributedPdgResult {
        workers_used: n_shards,
        points: points.to_vec(),
        signals: all_sig,
        longitudinal: all_mz,
        warnings,
    })
}

/// Distributed multi-pool CEST `(B1, B0)` saturation sweep across all workers in `cluster`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedCestResult {
    pub workers_used: usize,
    pub points: Vec<[f64; 2]>,
    pub spectra: Vec<CestSpectrum>,
}

pub fn run_distributed_cest_sweep<E: ShardExecutor + ?Sized>(
    cluster: &E,
    seq_text: &str,
    model: &CestModel,
    points: &[[f64; 2]],
    use_metal: bool,
) -> Result<DistributedCestResult, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || points.is_empty() {
        return Err(Kind::Usage.error("CEST sweep requires at least one worker and (b1, b0) point"));
    }
    let n_shards = workers.min(points.len());
    let chunk = points.len().div_ceil(n_shards);
    let reqs: Vec<WorkerRequest> = points
        .chunks(chunk)
        .map(|pts| WorkerRequest::CestSweepShard {
            seq_text: seq_text.to_string(),
            model: Box::new(model.clone()),
            points: pts.to_vec(),
            use_metal,
        })
        .collect();
    let resps = cluster.dispatch(reqs)?;
    let mut spectra = Vec::with_capacity(points.len());
    for resp in resps {
        match resp {
            WorkerResponse::CestSweepOut { spectra: s } => spectra.extend(s),
            _ => return Err(Kind::Refused.error("unexpected worker response for CEST shard")),
        }
    }
    Ok(DistributedCestResult { workers_used: n_shards, points: points.to_vec(), spectra })
}

/// Distributed multi-channel 3D FDTD Maxwell coil simulation across workers/ranks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedEmFdtdResult {
    pub workers_used: usize,
    pub channels: Vec<FdtdResult>,
    pub peak_sar_10g_per_channel: Vec<f64>,
}

pub fn run_distributed_em_fdtd_channels<E: ShardExecutor + ?Sized>(
    cluster: &E,
    grid: &EmGrid,
    channels: &[Vec<CurrentSource>],
    config: FdtdConfig,
) -> Result<DistributedEmFdtdResult, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || channels.is_empty() {
        return Err(
            Kind::Usage.error("distributed EM FDTD requires at least one worker and coil channel")
        );
    }
    grid.validate()?;
    let n_shards = workers.min(channels.len());
    let chunk = channels.len().div_ceil(n_shards);
    let reqs: Vec<WorkerRequest> = channels
        .chunks(chunk)
        .map(|chs| WorkerRequest::EmFdtdChannelsShard {
            grid: Box::new(grid.clone()),
            channels: chs.to_vec(),
            config,
        })
        .collect();
    let resps = cluster.dispatch(reqs)?;
    let mut out = Vec::with_capacity(channels.len());
    for resp in resps {
        match resp {
            WorkerResponse::EmFdtdChannelsOut { results } => out.extend(results),
            _ => return Err(Kind::Refused.error("unexpected worker response for EM FDTD shard")),
        }
    }
    let peak_sar_10g_per_channel = out.iter().map(|r| r.peak_sar_10g_w_kg).collect();
    Ok(DistributedEmFdtdResult { workers_used: n_shards, channels: out, peak_sar_10g_per_channel })
}

/// Distributed quantum density-matrix MRS `(B1, B0)` voxel/MRSI grid across workers/ranks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedMrsResult {
    pub workers_used: usize,
    pub points: Vec<[f64; 2]>,
    pub results: Vec<MrsResult>,
}

pub fn run_distributed_mrs_grid<E: ShardExecutor + ?Sized>(
    cluster: &E,
    system: &SpinSystem,
    sequence: &MrsSequence,
    settings: MrsSettings,
    points: &[[f64; 2]],
) -> Result<DistributedMrsResult, Error> {
    let workers = cluster.worker_count();
    if workers == 0 || points.is_empty() {
        return Err(Kind::Usage.error("MRS grid requires at least one worker and (b1, b0) point"));
    }
    let n_shards = workers.min(points.len());
    let chunk = points.len().div_ceil(n_shards);
    let reqs: Vec<WorkerRequest> = points
        .chunks(chunk)
        .map(|pts| WorkerRequest::MrsGridShard {
            system: Box::new(system.clone()),
            sequence: Box::new(sequence.clone()),
            settings,
            points: pts.to_vec(),
        })
        .collect();
    let resps = cluster.dispatch(reqs)?;
    let mut results = Vec::with_capacity(points.len());
    for resp in resps {
        match resp {
            WorkerResponse::MrsGridOut { results: r } => results.extend(r),
            _ => return Err(Kind::Refused.error("unexpected worker response for MRS grid shard")),
        }
    }
    Ok(DistributedMrsResult { workers_used: n_shards, points: points.to_vec(), results })
}

/// Automatic HPC / MPI job environment rank discovery (Slurm, OpenMPI, MPICH/PMI, PMIx, or
/// explicit `VLAB_RANK` / `VLAB_WORLD_SIZE`). Enables running `vlab` seamlessly under `srun` or
/// `mpirun` without linking a C `libmpi` library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HpcRankEnv {
    pub rank: usize,
    pub world_size: usize,
    pub backend: &'static str,
}

impl HpcRankEnv {
    /// Detect rank & world size from standard HPC/MPI environment variables (or `None` when
    /// running standalone).
    pub fn detect() -> Option<Self> {
        Self::detect_from(|k| std::env::var(k).ok())
    }

    pub fn detect_from(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let pairs: [(&str, &str, &str); 5] = [
            ("SLURM_PROCID", "SLURM_NTASKS", "slurm"),
            ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "openmpi"),
            ("PMI_RANK", "PMI_SIZE", "pmi"),
            ("PMIX_RANK", "PMIX_SIZE", "pmix"),
            ("VLAB_RANK", "VLAB_WORLD_SIZE", "vlab"),
        ];
        for (rk, sz, backend) in pairs {
            if let (Some(r), Some(s)) = (get(rk), get(sz))
                && let (Ok(rank), Ok(world_size)) =
                    (r.trim().parse::<usize>(), s.trim().parse::<usize>())
                && world_size >= 1
                && rank < world_size
            {
                return Some(Self { rank, world_size, backend });
            }
        }
        None
    }

    /// Shared-filesystem rendezvous for MPI/Slurm jobs: worker ranks `1..world_size` write their
    /// bound `host:port` to `dir/rank_<r>.addr` atomically; rank 0 waits up to `timeout` to gather
    /// all worker addresses into a ready [`Cluster`].
    pub fn publish_worker_addr(
        dir: &std::path::Path,
        rank: usize,
        addr: &str,
    ) -> Result<(), Error> {
        std::fs::create_dir_all(dir)
            .map_err(|e| Kind::File.error(format!("rendezvous mkdir failed: {e}")))?;
        let tmp = dir.join(format!("rank_{rank}.tmp"));
        let dst = dir.join(format!("rank_{rank}.addr"));
        std::fs::write(&tmp, addr.as_bytes())
            .and_then(|()| std::fs::rename(&tmp, &dst))
            .map_err(|e| Kind::File.error(format!("rendezvous publish failed: {e}")))
    }

    pub fn collect_workers(
        &self,
        dir: &std::path::Path,
        key: Key,
        timeout: Duration,
    ) -> Result<Cluster, Error> {
        if self.rank != 0 {
            return Err(Kind::Usage.error("only rank 0 may collect HPC workers"));
        }
        let deadline = std::time::Instant::now() + timeout;
        let n_workers = self.world_size.saturating_sub(1);
        let mut found: Vec<Option<String>> = vec![None; n_workers];
        let mut remaining = n_workers;
        let gate = (std::sync::Mutex::new(()), std::sync::Condvar::new());
        while remaining > 0 {
            for (slot, r) in found.iter_mut().zip(1..self.world_size) {
                if slot.is_some() {
                    continue;
                }
                let p = dir.join(format!("rank_{r}.addr"));
                if let Ok(raw) = std::fs::read_to_string(&p) {
                    let s = raw.trim().to_string();
                    if !s.is_empty() {
                        *slot = Some(s);
                        remaining -= 1;
                    }
                }
            }
            if remaining == 0 {
                break;
            }
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                let missing: Vec<usize> = found
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.is_none().then_some(i + 1))
                    .collect();
                return Err(Kind::File.error(format!(
                    "HPC rendezvous timed out waiting for ranks {missing:?} in {}",
                    dir.display()
                )));
            }
            let guard = gate.0.lock().unwrap_or_else(|e| e.into_inner());
            let _ = gate.1.wait_timeout(guard, rem.min(Duration::from_millis(20)));
        }
        Ok(Cluster { workers: found.into_iter().flatten().collect(), key })
    }

    /// Run a complete SPMD HPC job over TCP + shared-filesystem rendezvous without `libmpi`.
    ///
    /// - When `world_size == 1`, rank 0 runs locally without opening any sockets.
    /// - When `world_size > 1`, ranks `1..world_size` bind ephemeral ports, publish their
    ///   addresses into `cfg.rendezvous_dir`, and serve shards until rank 0 sends `Shutdown`.
    /// - Rank 0 collects all workers, runs `coordinator` using rank 0 + all worker ranks, and
    ///   always shuts down worker ranks even if `coordinator` fails.
    pub fn run_spmd<T>(
        &self,
        cfg: &HpcSpmdConfig,
        coordinator: impl FnOnce(&HpcCluster) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        if self.world_size <= 1 {
            let local =
                HpcCluster { remote: Cluster { workers: Vec::new(), key: cfg.key.clone() } };
            return coordinator(&local).map(Some);
        }
        let dir = &cfg.rendezvous_dir;
        let bind_host = cfg.bind_host.as_deref().unwrap_or("127.0.0.1");
        let needs_key = bind_host != "127.0.0.1" && bind_host != "::1" && bind_host != "localhost";
        let key = resolve_spmd_key(self.rank, dir, &cfg.key, needs_key, cfg.timeout)?;

        if self.rank == 0 {
            let remote = self.collect_workers(dir, key, cfg.timeout)?;
            let hpc = HpcCluster { remote };
            let res = coordinator(&hpc);
            let stop_res = hpc.remote.shutdown_all();
            let _ = std::fs::remove_file(dir.join("job.key"));
            for r in 1..self.world_size {
                let _ = std::fs::remove_file(dir.join(format!("rank_{r}.addr")));
            }
            match res {
                Ok(v) => {
                    stop_res?;
                    Ok(Some(v))
                }
                Err(e) => Err(e),
            }
        } else {
            let server = WorkerServer::bind(&format!("{bind_host}:0"), key)?;
            let bound = server.local_addr()?;
            let adv_host = cfg
                .advertise_host
                .clone()
                .or_else(|| {
                    if bind_host == "0.0.0.0" || bind_host == "::" {
                        current_host_name()
                    } else {
                        Some(bind_host.to_string())
                    }
                })
                .unwrap_or_else(|| "127.0.0.1".into());
            let adv_addr = format!("{adv_host}:{}", bound.port());
            Self::publish_worker_addr(dir, self.rank, &adv_addr)?;
            let serve_res = server.serve(None);
            let _ = std::fs::remove_file(dir.join(format!("rank_{}.addr", self.rank)));
            serve_res?;
            Ok(None)
        }
    }
}

/// Configuration for [`HpcRankEnv::run_spmd`].
#[derive(Clone)]
pub struct HpcSpmdConfig {
    pub rendezvous_dir: std::path::PathBuf,
    pub bind_host: Option<String>,
    pub advertise_host: Option<String>,
    pub key: Key,
    pub timeout: Duration,
}

fn resolve_spmd_key(
    rank: usize,
    dir: &std::path::Path,
    explicit: &Key,
    needs_key: bool,
    timeout: Duration,
) -> Result<Key, Error> {
    if explicit.0.is_some() || !needs_key {
        return Ok(explicit.clone());
    }
    let key_path = dir.join("job.key");
    if rank == 0 {
        std::fs::create_dir_all(dir)
            .map_err(|e| Kind::File.error(format!("rendezvous mkdir failed: {e}")))?;
        let mut h = Sha256::new();
        h.update(std::process::id().to_le_bytes());
        let now =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        h.update(now.as_nanos().to_le_bytes());
        let mut os_rand = [0u8; 32];
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = f.read_exact(&mut os_rand);
        }
        h.update(os_rand);
        let secret: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let tmp = dir.join("job.key.tmp");
        std::fs::write(&tmp, secret.as_bytes())
            .map_err(|e| Kind::File.error(format!("failed to write rendezvous key: {e}")))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &key_path)
            .map_err(|e| Kind::File.error(format!("failed to publish rendezvous key: {e}")))?;
        Key::from_secret(&secret)
    } else {
        let deadline = std::time::Instant::now() + timeout;
        let gate = (std::sync::Mutex::new(()), std::sync::Condvar::new());
        loop {
            if let Ok(raw) = std::fs::read_to_string(&key_path) {
                let s = raw.trim();
                if s.len() >= 16 {
                    return Key::from_secret(s);
                }
            }
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                return Err(Kind::File.error(format!(
                    "HPC rendezvous timed out waiting for {}",
                    key_path.display()
                )));
            }
            let guard = gate.0.lock().unwrap_or_else(|e| e.into_inner());
            let _ = gate.1.wait_timeout(guard, rem.min(Duration::from_millis(20)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let near = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (near, listener.accept().unwrap().0)
    }

    /// RFC 4231, test case 2, with the key as it stands instead of its digest.
    #[test]
    fn code_is_hmac_sha_256() {
        let mut key = [0u8; 32];
        key[..4].copy_from_slice(b"Jefe");
        let code = Key(Some(key)).code(&[b"what do ya want ", b"for nothing?"]);
        let hex: String = code.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }

    #[test]
    fn another_key_or_damage_is_refused() {
        let key = |s: &str| Key::from_secret(s).unwrap();
        let (mut near, mut far) = pair();
        write_frame(&mut near, &key("sixteen letters!"), &WorkerRequest::Shutdown).unwrap();
        let read: Result<WorkerRequest, Error> = read_frame(&mut far, &key("sixteen letters?"));
        assert!(read.unwrap_err().message.contains("another key"));
        write_frame(&mut near, &Key::none(), &WorkerRequest::Shutdown).unwrap();
        let read: Result<WorkerRequest, Error> = read_frame(&mut far, &key("sixteen letters!"));
        assert!(read.is_err());
        assert!(Key::from_secret("short").is_err());
    }

    #[test]
    fn a_worker_in_reach_of_others_needs_a_key() {
        assert!(WorkerServer::bind("0.0.0.0:0", Key::none()).is_err());
        assert!(WorkerServer::bind("127.0.0.1:0", Key::none()).is_ok());
    }

    /// The work ends only after a sign of life has arrived, so this needs no waiting by the clock.
    #[test]
    fn long_work_keeps_the_line_open() {
        let (mut near, mut far) = pair();
        let (heard, go) = channel::<()>();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                answer(&mut far, &Key::none(), Duration::from_millis(1), move || {
                    go.recv().unwrap();
                    WorkerResponse::AckShutdown
                });
            });
            let first: WorkerResponse = read_frame(&mut near, &Key::none()).unwrap();
            assert!(matches!(first, WorkerResponse::Working));
            heard.send(()).unwrap();
            loop {
                match read_frame(&mut near, &Key::none()).unwrap() {
                    WorkerResponse::Working => {}
                    last => break assert!(matches!(last, WorkerResponse::AckShutdown)),
                }
            }
        });
    }

    #[test]
    fn worker_panic_returns_error_without_killing_server() {
        let (mut near, mut far) = pair();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                answer(&mut far, &Key::none(), Duration::from_secs(5), || {
                    panic!("simulated worker crash");
                });
            });
            let got: WorkerResponse = read_frame(&mut near, &Key::none()).unwrap();
            assert!(matches!(got, WorkerResponse::Error { .. }));
        });
    }

    #[test]
    fn vlc2_chunked_stream_rejects_length_mismatch_and_tampering() {
        let key = Key::from_secret("sixteen letters!").unwrap();
        let body = serde_json::to_vec(&WorkerRequest::Ping).unwrap();
        // 1. Valid 1-chunk VLC2 frame succeeds
        let (mut near, mut far) = pair();
        let n_bytes = 1u32.to_le_bytes();
        let total_bytes = (body.len() as u64).to_le_bytes();
        let mut head = [0u8; HEADER_BYTES];
        head[..4].copy_from_slice(MAGIC_CHUNK);
        head[4..8].copy_from_slice(&n_bytes);
        head[8..].copy_from_slice(&key.code(&[MAGIC_CHUNK, &n_bytes, &total_bytes]));
        let idx_b = 0u32.to_le_bytes();
        let clen_b = (body.len() as u32).to_le_bytes();
        let cmac = key.code(&[&idx_b, &clen_b, &body]);
        near.write_all(&head).unwrap();
        near.write_all(&total_bytes).unwrap();
        near.write_all(&clen_b).unwrap();
        near.write_all(&cmac).unwrap();
        near.write_all(&body).unwrap();
        let got: WorkerRequest = read_frame(&mut far, &key).unwrap();
        assert!(matches!(got, WorkerRequest::Ping));

        // 2. Claimed total > actual chunk bytes must be rejected
        let (mut near, mut far) = pair();
        let inflated = ((body.len() + 10) as u64).to_le_bytes();
        head[8..].copy_from_slice(&key.code(&[MAGIC_CHUNK, &n_bytes, &inflated]));
        near.write_all(&head).unwrap();
        near.write_all(&inflated).unwrap();
        near.write_all(&clen_b).unwrap();
        near.write_all(&cmac).unwrap();
        near.write_all(&body).unwrap();
        let err = read_frame::<WorkerRequest>(&mut far, &key).unwrap_err();
        assert!(err.message.contains("length mismatch"), "unexpected: {}", err.message);
    }

    #[test]
    fn hpc_rank_env_and_distributed_pdg_sweep_work() {
        let env = HpcRankEnv::detect_from(|k| match k {
            "SLURM_PROCID" => Some("0".into()),
            "SLURM_NTASKS" => Some("2".into()),
            _ => None,
        })
        .expect("slurm env");
        assert_eq!(env, HpcRankEnv { rank: 0, world_size: 2, backend: "slurm" });

        let dir = std::env::temp_dir().join(format!("vlab_hpc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let server = WorkerServer::bind("127.0.0.1:0", Key::none()).unwrap();
        let addr = server.local_addr().unwrap().to_string();
        HpcRankEnv::publish_worker_addr(&dir, 1, &addr).unwrap();
        let cluster = env.collect_workers(&dir, Key::none(), Duration::from_secs(2)).unwrap();
        assert_eq!(cluster.workers, vec![addr]);

        let seq_text = "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-6\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-5\nVoxelSize 0.002 0.002 0.002\n[BLOCKS]\n1 10 1 0 0 0 0 0\n2 500 0 0 0 0 1 0\n[RF]\n1 2500.0 1 2 0 50.0 0 0 0 0 0 e\n[ADC]\n1 16 10000 0 0 0 0 0 0\n[SHAPES]\nshape_id 1\nnum_samples 10\n1.0\n0.0\n0.0\n7\nshape_id 2\nnum_samples 10\n0.0\n0.0\n8\n";
        let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
        let handle = std::thread::spawn(move || server.serve(Some(1)).unwrap());
        let res = distributed_pdg_sweep(
            &cluster,
            seq_text,
            7.0,
            tissue,
            Some(2),
            &[[1.0, 0.0], [0.5, 25.0]],
        )
        .unwrap();
        handle.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(res.signals.len(), 2);
        // Verify exact bit-level agreement with local single-node PDG simulation!
        let parsed = seq::parse(seq_text, 7.0).unwrap();
        for (i, &[b1, b0]) in [[1.0, 0.0], [0.5, 25.0]].iter().enumerate() {
            let local = vlab_solvers::pdg::simulate(
                &parsed,
                &tissue.pools,
                tissue.t2star,
                &vlab_solvers::pdg::PdgSettings {
                    b1,
                    b0_hz: b0,
                    cycles: Some(2),
                    ..Default::default()
                },
            )
            .unwrap();
            let err = (res.signals[i][0][0] - local.transverse[0][0])
                .hypot(res.signals[i][0][1] - local.transverse[0][1]);
            assert!(err < 1e-12, "distributed PDG shard {i} mismatch err={err:.3e}");
        }
    }

    #[test]
    fn hpc_spmd_multirank_matches_single_node_and_handles_errors() {
        let seq_text = "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-6\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-5\nVoxelSize 0.002 0.002 0.002\n[BLOCKS]\n1 10 1 0 0 0 0 0\n2 200 0 0 0 0 1 0\n[RF]\n1 2500.0 1 2 0 50.0 0 0 0 0 0 e\n[ADC]\n1 4 10000 0 0 0 0 0 0\n[SHAPES]\nshape_id 1\nnum_samples 10\n1.0\n0.0\n0.0\n7\nshape_id 2\nnum_samples 10\n0.0\n0.0\n8\n";
        let tissue = Tissue::water(1.0, 1.0, 0.08, 0.08);
        let parsed = seq::parse(seq_text, 7.0).unwrap();
        let prog = Program::new(&parsed).unwrap();
        let points = [[0.7, -30.0], [1.0, 0.0], [1.15, 25.0], [0.85, 50.0]];

        // 1. Single-rank SPMD runs locally without sockets or rendezvous dir.
        let env1 = HpcRankEnv { rank: 0, world_size: 1, backend: "slurm" };
        let cfg1 = HpcSpmdConfig {
            rendezvous_dir: std::path::PathBuf::from("/nonexistent_vlab_single_rank"),
            bind_host: None,
            advertise_host: None,
            key: Key::none(),
            timeout: Duration::from_secs(2),
        };
        let local_sig = env1
            .run_spmd(&cfg1, |hpc| {
                assert_eq!(hpc.worker_count(), 1);
                run_distributed_signal_sweep(hpc, seq_text, 7.0, &tissue, 64, Some(2), &points)
            })
            .unwrap()
            .expect("rank 0 result");

        // 2. Three-rank SPMD (rank 0 local + ranks 1, 2 TCP workers) matches single-node < 1e-12.
        let dir = std::env::temp_dir().join(format!("vlab_spmd_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg3 = HpcSpmdConfig {
            rendezvous_dir: dir.clone(),
            bind_host: Some("127.0.0.1".into()),
            advertise_host: None,
            key: Key::from_secret("hpc-spmd-test-secret-key").unwrap(),
            timeout: Duration::from_secs(5),
        };
        let spmd_out = std::thread::scope(|scope| {
            let w1 = scope.spawn(|| {
                let env = HpcRankEnv { rank: 1, world_size: 3, backend: "slurm" };
                env.run_spmd::<()>(&cfg3, |_| unreachable!())
            });
            let w2 = scope.spawn(|| {
                let env = HpcRankEnv { rank: 2, world_size: 3, backend: "slurm" };
                env.run_spmd::<()>(&cfg3, |_| unreachable!())
            });
            let env0 = HpcRankEnv { rank: 0, world_size: 3, backend: "slurm" };
            let r0 = env0.run_spmd(&cfg3, |hpc| {
                assert_eq!(hpc.worker_count(), 3);
                let sig = run_distributed_signal_sweep(
                    hpc,
                    seq_text,
                    7.0,
                    &tissue,
                    64,
                    Some(2),
                    &points,
                )?;
                let pdg = distributed_pdg_sweep(hpc, seq_text, 7.0, tissue, Some(2), &points)?;
                Ok((sig, pdg))
            });
            assert!(w1.join().unwrap().unwrap().is_none());
            assert!(w2.join().unwrap().unwrap().is_none());
            r0.unwrap().expect("rank 0 result")
        });
        let _ = std::fs::remove_dir_all(&dir);

        for (i, &[b1, b0]) in points.iter().enumerate() {
            let want = signal::simulate(
                &prog,
                &tissue.pools,
                &SignalSettings { b1, b0, spins: 64, cycles: Some(2), ..Default::default() },
            )
            .unwrap();
            let err1 = (local_sig[i][0][0] - want.transverse[0].0)
                .hypot(local_sig[i][0][1] - want.transverse[0].1);
            let err3 = (spmd_out.0[i][0][0] - want.transverse[0].0)
                .hypot(spmd_out.0[i][0][1] - want.transverse[0].1);
            assert!(err1 < 1e-12 && err3 < 1e-12, "point {i} err1={err1:.2e} err3={err3:.2e}");
        }
        assert_eq!(spmd_out.1.workers_used, 3);
        assert_eq!(spmd_out.1.signals.len(), points.len());

        // 3. Coordinator error must still shut down worker ranks cleanly without deadlock.
        let err_dir = std::env::temp_dir().join(format!("vlab_spmd_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&err_dir);
        let cfg_err = HpcSpmdConfig {
            rendezvous_dir: err_dir.clone(),
            bind_host: Some("127.0.0.1".into()),
            advertise_host: None,
            key: Key::none(),
            timeout: Duration::from_secs(5),
        };
        std::thread::scope(|scope| {
            let w1 = scope.spawn(|| {
                let env = HpcRankEnv { rank: 1, world_size: 2, backend: "openmpi" };
                env.run_spmd::<()>(&cfg_err, |_| unreachable!())
            });
            let env0 = HpcRankEnv { rank: 0, world_size: 2, backend: "openmpi" };
            let r0: Result<Option<()>, Error> =
                env0.run_spmd(&cfg_err, |_| Err(Kind::Usage.error("intentional failure")));
            assert!(r0.is_err());
            assert!(w1.join().unwrap().unwrap().is_none());
        });
        let _ = std::fs::remove_dir_all(&err_dir);
    }

    #[test]
    fn distributed_cest_em_fdtd_and_mrs_match_single_node() {
        // Test all three new cluster modes over a 2-rank HPC SPMD executor and verify exact match
        // (< 1e-12) against local single-node execution.
        let dir = std::env::temp_dir().join(format!("vlab_spmd_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = HpcSpmdConfig {
            rendezvous_dir: dir.clone(),
            bind_host: Some("127.0.0.1".into()),
            advertise_host: None,
            key: Key::none(),
            timeout: Duration::from_secs(5),
        };

        // 1. Minimal 2-offset Pulseq CEST sequence
        let cest_seq = "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-6\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-5\nVoxelSize 0.002 0.002 0.002\n[BLOCKS]\n1 1000 1 0 0 0 0 0\n2 10 0 0 0 0 1 0\n3 1000 2 0 0 0 0 0\n4 10 0 0 0 0 1 0\n[RF]\n1 100.0 1 2 0 5000.0 0 1000.0 0 0 0 p\n2 100.0 1 2 0 5000.0 0 0.0 0 0 0 p\n[ADC]\n1 1 10000 0 0 0 0 0 0\n[SHAPES]\nshape_id 1\nnum_samples 1000\n1.0\n0.0\n0.0\n997\nshape_id 2\nnum_samples 1000\n0.0\n0.0\n998\n";
        let cest_model = CestModel {
            water: vlab_cest::Water { fraction: 1.0, r1: 0.7, r2: 15.0 },
            solutes: vec![vlab_cest::Solute {
                name: "amide".into(),
                fraction: 0.002,
                r1: 1.0,
                r2: 50.0,
                rate: 30.0,
                ppm: 3.5,
                kinetics: None,
            }],
            bound: None,
            field: 7.0,
            gamma_hz_per_t: GAMMA_HZ_PER_T,
            b0_ppm: 0.0,
            relative_b1: 1.0,
            reset: true,
            start: 1.0,
            ph: None,
            temp_k: None,
        };
        let cest_pts = [[0.8, -10.0], [1.0, 0.0], [1.2, 15.0]];

        // 2. Small 2-channel 3D FDTD grid
        let em_grid = EmGrid::dielectric_sphere([7, 7, 7], 0.03, 0.05, 40.0, 0.6, 1040.0);
        let em_channels = vec![
            vec![CurrentSource { cell: [1, 3, 3], axis: 2, amplitude_a_m2: 1.0, phase_rad: 0.0 }],
            vec![CurrentSource { cell: [5, 3, 3], axis: 2, amplitude_a_m2: 1.0, phase_rad: 0.5 }],
        ];
        let em_cfg = FdtdConfig {
            freq_hz: 297.2e6,
            n_steps: 24,
            courant: 0.9,
            pml_cells: 1,
            sar_mass_kg: 0.010,
            use_metal: false,
        };

        // 3. MRS 2-spin grid
        let mrs_sys = vlab_mrs::preset("lactate").unwrap();
        let mrs_seq = MrsSequence::Press { te1_s: 0.015, te2_s: 0.015 };
        let mrs_set = MrsSettings {
            field_t: 7.0,
            center_ppm: 4.7,
            samples: 64,
            bandwidth_hz: 2000.0,
            ..MrsSettings::default()
        };
        let mrs_pts = [[0.85, -15.0], [1.0, 0.0], [1.1, 20.0]];

        let (cest_dist, em_dist, mrs_dist) = std::thread::scope(|scope| {
            let w1 = scope.spawn(|| {
                let env = HpcRankEnv { rank: 1, world_size: 2, backend: "slurm" };
                env.run_spmd::<()>(&cfg, |_| unreachable!())
            });
            let env0 = HpcRankEnv { rank: 0, world_size: 2, backend: "slurm" };
            let r0 = env0.run_spmd(&cfg, |hpc| {
                let c = run_distributed_cest_sweep(hpc, cest_seq, &cest_model, &cest_pts, false)?;
                let e = run_distributed_em_fdtd_channels(hpc, &em_grid, &em_channels, em_cfg)?;
                let m = run_distributed_mrs_grid(hpc, &mrs_sys, &mrs_seq, mrs_set, &mrs_pts)?;
                Ok((c, e, m))
            });
            assert!(w1.join().unwrap().unwrap().is_none());
            r0.unwrap().expect("rank 0 result")
        });
        let _ = std::fs::remove_dir_all(&dir);

        // Verify CEST exact match
        let sat =
            seq::saturation::parse(cest_seq, cest_model.field, cest_model.gamma_hz_per_t).unwrap();
        let prep = CestPrepared::new(&sat, &cest_model).unwrap();
        assert_eq!(cest_dist.workers_used, 2);
        for (i, &[b1, b0]) in cest_pts.iter().enumerate() {
            let want = prep.at(b1, b0).unwrap();
            for (a, b) in cest_dist.spectra[i].z.iter().zip(&want.z) {
                assert!((a - b).abs() < 1e-12, "CEST pt {i} mismatch {a} vs {b}");
            }
        }

        // Verify EM FDTD exact match
        assert_eq!(em_dist.workers_used, 2);
        assert_eq!(em_dist.channels.len(), 2);
        for (ch, srcs) in em_channels.iter().enumerate() {
            let want = simulate_em_fdtd(&em_grid, srcs, em_cfg).unwrap();
            assert!(
                (em_dist.channels[ch].peak_sar_10g_w_kg - want.peak_sar_10g_w_kg).abs() < 1e-12
            );
            assert!((em_dist.peak_sar_10g_per_channel[ch] - want.peak_sar_10g_w_kg).abs() < 1e-12);
        }

        // Verify MRS grid exact match
        assert_eq!(mrs_dist.workers_used, 2);
        assert_eq!(mrs_dist.results.len(), mrs_pts.len());
        let hz_per_ppm = GAMMA_HZ_PER_T * mrs_set.field_t * 1e-6;
        for (i, &[b1_rel, b0_hz]) in mrs_pts.iter().enumerate() {
            let mut sys = mrs_sys.clone();
            for s in &mut sys.shifts_ppm {
                *s += b0_hz / hz_per_ppm;
            }
            let mut s = mrs_set;
            s.b1_scale *= b1_rel;
            let want = mrs_simulate(&sys, &mrs_seq, s).unwrap();
            let err = (mrs_dist.results[i].echo_signal[0] - want.echo_signal[0])
                .hypot(mrs_dist.results[i].echo_signal[1] - want.echo_signal[1]);
            assert!(err < 1e-12, "MRS pt {i} mismatch err={err:.3e}");
        }
    }
}
