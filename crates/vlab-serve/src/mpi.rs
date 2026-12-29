//! Native C `libmpi` multi-node SPMD transport (`--features mpi`).
//!
//! Uses a portable C11 shim (`src/mpi_shim.c`) compiled by `mpicc`, supporting OpenMPI, MPICH,
//! Intel MPI and Cray MPICH across macOS and Linux HPC clusters. Rank 0 coordinates and also
//! computes its own shard locally (100% rank utilization, including `world_size == 1`), while
//! ranks `1..world_size` serve shards until rank 0 sends `WorkerRequest::Shutdown` on exit.

#[cfg(feature = "mpi")]
use crate::cluster::{MAX_STREAM_BYTES, handle_request_safe};
use crate::cluster::{ShardExecutor, WorkerRequest, WorkerResponse};
use serde::{Deserialize, Serialize};
use vlab_core::error::{Error, Kind};

#[cfg(feature = "mpi")]
use std::ffi::{CStr, c_char, c_int};
#[cfg(feature = "mpi")]
use std::sync::atomic::{AtomicU8, Ordering};

/// Whether this binary was compiled with native C `libmpi` support (`--features mpi`).
pub const fn is_available() -> bool {
    cfg!(feature = "mpi")
}

#[cfg(feature = "mpi")]
const TAG_REQ: i32 = 100;
#[cfg(feature = "mpi")]
const TAG_RESP: i32 = 200;

/// Lifecycle state of the process-wide MPI universe (0 = uninitialized, 1 = active, 2 = finalized).
#[cfg(feature = "mpi")]
static MPI_STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(feature = "mpi")]
unsafe extern "C" {
    fn vlab_mpi_init(
        rank_out: *mut c_int,
        size_out: *mut c_int,
        provided_out: *mut c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    fn vlab_mpi_finalize(err_buf: *mut c_char, err_cap: usize) -> c_int;
    fn vlab_mpi_barrier(err_buf: *mut c_char, err_cap: usize) -> c_int;
    fn vlab_mpi_bcast_u64(
        root: c_int,
        val: *mut u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    fn vlab_mpi_send_bytes(
        dest: c_int,
        tag: c_int,
        buf: *const u8,
        len: u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    fn vlab_mpi_recv_len(
        src: c_int,
        tag: c_int,
        actual_src_out: *mut c_int,
        len_out: *mut u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    fn vlab_mpi_recv_body(
        src: c_int,
        tag: c_int,
        buf: *mut u8,
        len: u64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    fn vlab_mpi_library_version(buf: *mut c_char, cap: usize) -> c_int;
    fn vlab_mpi_processor_name(buf: *mut c_char, cap: usize) -> c_int;
}

#[cfg(feature = "mpi")]
fn c_err(buf: &[c_char]) -> String {
    // SAFETY: `buf` is always NUL-terminated by our C shim (`snprintf` / initialized to 0).
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

/// Capabilities of one MPI rank returned by [`MpiWorld::ping_all`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MpiRankInfo {
    pub rank: usize,
    pub host: String,
    pub version: String,
    pub threads: usize,
    pub metal_available: bool,
}

/// Active `MPI_COMM_WORLD` session with guaranteed deadlock-free shutdown and `MPI_Finalize`.
pub struct MpiWorld {
    rank: usize,
    size: usize,
    #[cfg(feature = "mpi")]
    workers_stopped: bool,
}

impl MpiWorld {
    /// Initialize `MPI_COMM_WORLD` (`MPI_Init_thread` with `MPI_THREAD_FUNNELED`).
    #[cfg(feature = "mpi")]
    pub fn init() -> Result<Self, Error> {
        let prev = MPI_STATE.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);
        match prev {
            Ok(_) => {}
            Err(1) => return Err(Kind::Usage.error("MPI is already initialized in this process")),
            Err(_) => {
                return Err(Kind::Refused.error(
                    "MPI was already finalized in this process and cannot be re-initialized",
                ));
            }
        }
        let mut rank: c_int = 0;
        let mut size: c_int = 1;
        let mut provided: c_int = 0;
        let mut err = [0 as c_char; 512];
        // SAFETY: all pointers are valid writable stack locations with matching sizes.
        let rc = unsafe {
            vlab_mpi_init(&mut rank, &mut size, &mut provided, err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            MPI_STATE.store(0, Ordering::SeqCst);
            return Err(Kind::File.error(c_err(&err)));
        }
        if rank < 0 || size < 1 {
            MPI_STATE.store(2, Ordering::SeqCst);
            return Err(
                Kind::Refused.error(format!("invalid MPI rank/size: rank={rank}, size={size}"))
            );
        }
        Ok(Self { rank: rank as usize, size: size as usize, workers_stopped: size <= 1 })
    }

    #[cfg(not(feature = "mpi"))]
    pub fn init() -> Result<Self, Error> {
        Err(Kind::Usage.error(
            "this vlab binary was built without native MPI support; rebuild with `--features mpi` \
             (requires `mpicc`, e.g. OpenMPI or MPICH), or use `--hpc` / `--workers`",
        ))
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// MPI implementation version string reported by `MPI_Get_library_version`.
    #[cfg(feature = "mpi")]
    pub fn library_version(&self) -> String {
        let mut buf = [0 as c_char; 512];
        // SAFETY: `buf` is a valid writable buffer of length 512.
        let rc = unsafe { vlab_mpi_library_version(buf.as_mut_ptr(), buf.len()) };
        if rc == 0 { c_err(&buf) } else { "unknown".into() }
    }

    #[cfg(not(feature = "mpi"))]
    pub fn library_version(&self) -> String {
        "unavailable".into()
    }

    /// Node hostname reported by `MPI_Get_processor_name`.
    #[cfg(feature = "mpi")]
    pub fn processor_name(&self) -> String {
        let mut buf = [0 as c_char; 512];
        // SAFETY: `buf` is a valid writable buffer of length 512.
        let rc = unsafe { vlab_mpi_processor_name(buf.as_mut_ptr(), buf.len()) };
        if rc == 0 { c_err(&buf) } else { "unknown".into() }
    }

    #[cfg(not(feature = "mpi"))]
    pub fn processor_name(&self) -> String {
        "unknown".into()
    }

    /// Collective `MPI_Barrier` across `MPI_COMM_WORLD`.
    #[cfg(feature = "mpi")]
    pub fn barrier(&self) -> Result<(), Error> {
        let mut err = [0 as c_char; 512];
        // SAFETY: `err` is valid writable memory.
        let rc = unsafe { vlab_mpi_barrier(err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(Kind::File.error(c_err(&err))) } else { Ok(()) }
    }

    #[cfg(not(feature = "mpi"))]
    pub fn barrier(&self) -> Result<(), Error> {
        Err(Kind::Usage.error("MPI support is not compiled in"))
    }

    /// Broadcast a `u64` from `root` to all ranks (`MPI_Bcast`).
    #[cfg(feature = "mpi")]
    pub fn bcast_u64(&self, root: usize, mut val: u64) -> Result<u64, Error> {
        if root >= self.size {
            return Err(Kind::Usage.error(format!("invalid MPI root rank {root}")));
        }
        let mut err = [0 as c_char; 512];
        // SAFETY: `val` and `err` are valid stack pointers.
        let rc =
            unsafe { vlab_mpi_bcast_u64(root as c_int, &mut val, err.as_mut_ptr(), err.len()) };
        if rc != 0 { Err(Kind::File.error(c_err(&err))) } else { Ok(val) }
    }

    #[cfg(not(feature = "mpi"))]
    pub fn bcast_u64(&self, _root: usize, _val: u64) -> Result<u64, Error> {
        Err(Kind::Usage.error("MPI support is not compiled in"))
    }

    /// Serialize `msg` and send it to `dest` via chunked `MPI_Send`.
    #[cfg(feature = "mpi")]
    pub fn send_msg<T: Serialize>(&self, dest: usize, tag: i32, msg: &T) -> Result<(), Error> {
        if dest >= self.size {
            return Err(Kind::Usage.error(format!("invalid MPI destination rank {dest}")));
        }
        let payload = serde_json::to_vec(msg)
            .map_err(|e| Kind::Refused.error(format!("MPI serialize failed: {e}")))?;
        if payload.len() > MAX_STREAM_BYTES {
            return Err(Kind::Refused.error("MPI message exceeds 1 GiB limit"));
        }
        let mut err = [0 as c_char; 512];
        // SAFETY: `payload` is valid for `payload.len()` bytes; `err` is valid for `err.len()`.
        let rc = unsafe {
            vlab_mpi_send_bytes(
                dest as c_int,
                tag as c_int,
                payload.as_ptr(),
                payload.len() as u64,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 { Err(Kind::File.error(c_err(&err))) } else { Ok(()) }
    }

    /// Receive a chunked message from `src` (or any rank when `src` is `None`) and deserialize it.
    #[cfg(feature = "mpi")]
    pub fn recv_msg<T: for<'de> Deserialize<'de>>(
        &self,
        src: Option<usize>,
        tag: i32,
    ) -> Result<(usize, T), Error> {
        let src_c: c_int = match src {
            Some(r) if r < self.size => r as c_int,
            Some(r) => return Err(Kind::Usage.error(format!("invalid MPI source rank {r}"))),
            None => -1,
        };
        let mut actual_src: c_int = 0;
        let mut len: u64 = 0;
        let mut err = [0 as c_char; 512];
        // SAFETY: all out-pointers are valid writable stack storage.
        let rc = unsafe {
            vlab_mpi_recv_len(
                src_c,
                tag as c_int,
                &mut actual_src,
                &mut len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(Kind::File.error(c_err(&err)));
        }
        if len as usize > MAX_STREAM_BYTES {
            return Err(Kind::Refused.error(format!(
                "MPI message from rank {actual_src} exceeds 1 GiB limit ({len} bytes)"
            )));
        }
        let mut payload = vec![0u8; len as usize];
        if len > 0 {
            // SAFETY: `payload` has exact capacity `len` bytes.
            let rc = unsafe {
                vlab_mpi_recv_body(
                    actual_src,
                    tag as c_int,
                    payload.as_mut_ptr(),
                    len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                return Err(Kind::File.error(c_err(&err)));
            }
        }
        let msg = serde_json::from_slice(&payload)
            .map_err(|e| Kind::Usage.error(format!("MPI deserialize failed: {e}")))?;
        Ok((actual_src as usize, msg))
    }

    /// Worker event loop run on ranks `1..world_size`: serves shards from rank 0 until `Shutdown`.
    #[cfg(feature = "mpi")]
    pub fn serve_worker_loop(&self) -> Result<usize, Error> {
        if self.rank == 0 {
            return Err(Kind::Usage.error("rank 0 is the MPI coordinator, not a worker loop"));
        }
        let mut served = 0usize;
        loop {
            let (_, req): (usize, WorkerRequest) = self.recv_msg(Some(0), TAG_REQ)?;
            let stop = matches!(req, WorkerRequest::Shutdown);
            let mut resp = handle_request_safe(req);
            if let WorkerResponse::Pong { host, .. } = &mut resp {
                *host = Some(self.processor_name());
            }
            self.send_msg(0, TAG_RESP, &resp)?;
            served += 1;
            if stop {
                break;
            }
        }
        Ok(served)
    }

    #[cfg(not(feature = "mpi"))]
    pub fn serve_worker_loop(&self) -> Result<usize, Error> {
        Err(Kind::Usage.error("MPI support is not compiled in"))
    }

    /// Query every MPI rank (`0..world_size`) for version, hostname, thread count and Metal status.
    #[cfg(feature = "mpi")]
    pub fn ping_all(&self) -> Result<Vec<MpiRankInfo>, Error> {
        if self.rank != 0 {
            return Err(Kind::Usage.error("only rank 0 may call ping_all"));
        }
        let mut out = Vec::with_capacity(self.size);
        out.push(MpiRankInfo {
            rank: 0,
            host: self.processor_name(),
            version: env!("CARGO_PKG_VERSION").into(),
            threads: rayon::current_num_threads(),
            metal_available: vlab_core::metal::is_available(),
        });
        for r in 1..self.size {
            self.send_msg(r, TAG_REQ, &WorkerRequest::Ping)?;
        }
        for r in 1..self.size {
            let (_, resp): (usize, WorkerResponse) = self.recv_msg(Some(r), TAG_RESP)?;
            match resp {
                WorkerResponse::Pong { version, threads, metal_available, host } => {
                    out.push(MpiRankInfo {
                        rank: r,
                        host: host.unwrap_or_else(|| format!("rank-{r}")),
                        version,
                        threads,
                        metal_available,
                    });
                }
                WorkerResponse::Error { message } => {
                    return Err(Kind::Refused.error(format!("MPI rank {r} ping error: {message}")));
                }
                _ => {
                    return Err(Kind::Refused.error(format!("unexpected ping reply from rank {r}")));
                }
            }
        }
        Ok(out)
    }

    #[cfg(not(feature = "mpi"))]
    pub fn ping_all(&self) -> Result<Vec<MpiRankInfo>, Error> {
        Err(Kind::Usage.error("MPI support is not compiled in"))
    }

    /// Gracefully shut down worker ranks `1..world_size`. Safe to call more than once.
    #[cfg(feature = "mpi")]
    pub fn shutdown_workers(&mut self) -> Result<(), Error> {
        if self.rank != 0 || self.workers_stopped {
            return Ok(());
        }
        self.workers_stopped = true;
        let mut first_err = None;
        for r in 1..self.size {
            if let Err(e) = self.send_msg(r, TAG_REQ, &WorkerRequest::Shutdown)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        for r in 1..self.size {
            if let Err(e) = self.recv_msg::<WorkerResponse>(Some(r), TAG_RESP)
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

    #[cfg(not(feature = "mpi"))]
    pub fn shutdown_workers(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Run a complete SPMD session over `MPI_COMM_WORLD`:
    /// - Rank 0 runs `coordinator(&world)`, always stops worker ranks even on error, and returns
    ///   `Ok(Some(value))`.
    /// - Ranks `1..world_size` serve shards until shutdown and return `Ok(None)`.
    pub fn run_spmd<T>(
        coordinator: impl FnOnce(&MpiWorld) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        let mut world = Self::init()?;
        if world.rank() == 0 {
            let res = coordinator(&world);
            let stop_res = world.shutdown_workers();
            let _ = world.barrier();
            match res {
                Ok(v) => {
                    stop_res?;
                    Ok(Some(v))
                }
                Err(e) => Err(e),
            }
        } else {
            let res = world.serve_worker_loop();
            let _ = world.barrier();
            res?;
            Ok(None)
        }
    }
}

#[cfg(feature = "mpi")]
impl ShardExecutor for MpiWorld {
    fn worker_count(&self) -> usize {
        self.size
    }

    fn dispatch(&self, requests: Vec<WorkerRequest>) -> Result<Vec<WorkerResponse>, Error> {
        if self.rank != 0 {
            return Err(Kind::Usage.error("only MPI rank 0 may dispatch shards"));
        }
        let mut results = Vec::with_capacity(requests.len());
        let mut iter = requests.into_iter();
        // Process in waves of `self.size`: send remote shards to ranks `1..k`, execute shard 0
        // locally on rank 0 in parallel, then collect all remote replies before surfacing errors
        // so no worker rank is ever left blocked in `MPI_Send`.
        loop {
            let mut wave: Vec<WorkerRequest> = Vec::with_capacity(self.size);
            for _ in 0..self.size {
                if let Some(req) = iter.next() {
                    wave.push(req);
                } else {
                    break;
                }
            }
            if wave.is_empty() {
                break;
            }
            let mut wave_iter = wave.into_iter();
            let local_req = wave_iter.next().expect("non-empty wave");
            let remote_reqs: Vec<WorkerRequest> = wave_iter.collect();

            for (offset, req) in remote_reqs.iter().enumerate() {
                let dest = offset + 1;
                self.send_msg(dest, TAG_REQ, req)?;
            }

            let local_resp = handle_request_safe(local_req);
            let mut first_err: Option<Error> = match &local_resp {
                WorkerResponse::Error { message } => {
                    Some(Kind::Refused.error(format!("MPI rank 0 error: {message}")))
                }
                _ => None,
            };
            results.push(local_resp);

            for offset in 0..remote_reqs.len() {
                let src = offset + 1;
                let (_, resp): (usize, WorkerResponse) = self.recv_msg(Some(src), TAG_RESP)?;
                if let WorkerResponse::Error { message } = &resp
                    && first_err.is_none()
                {
                    first_err =
                        Some(Kind::Refused.error(format!("MPI rank {src} error: {message}")));
                }
                results.push(resp);
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(results)
    }
}

#[cfg(not(feature = "mpi"))]
impl ShardExecutor for MpiWorld {
    fn worker_count(&self) -> usize {
        self.size
    }

    fn dispatch(&self, _requests: Vec<WorkerRequest>) -> Result<Vec<WorkerResponse>, Error> {
        Err(Kind::Usage.error("MPI support is not compiled in"))
    }
}

impl Drop for MpiWorld {
    fn drop(&mut self) {
        #[cfg(feature = "mpi")]
        {
            if self.rank == 0 && !self.workers_stopped {
                let _ = self.shutdown_workers();
            }
            let mut err = [0 as c_char; 512];
            // SAFETY: `err` is valid writable memory.
            let _ = unsafe { vlab_mpi_finalize(err.as_mut_ptr(), err.len()) };
            MPI_STATE.store(2, Ordering::SeqCst);
        }
    }
}
