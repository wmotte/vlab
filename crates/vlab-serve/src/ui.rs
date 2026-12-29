//! Pure-Rust local HTTP/1.1 Web GUI server (`vlab ui`, zero external HTTP crates).
//!
//! Serves an interactive browser-based MRI workbench (`GET /`) and lightweight JSON REST API
//! endpoints (`GET /api/health`, `POST /api/check`, `POST /api/image`, `POST /api/em-thermal`,
//! `POST /api/mrs`, `POST /api/mc`, and `/api/editor/…` for the sequence editor) using only `std::net::TcpListener`.

use crate::editor::api;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    time::Duration,
};
use vlab_core::{
    GAMMA_HZ_PER_T,
    error::{Error, Kind},
    hardware::{
        em_fdtd::{CurrentSource, EmGrid, FdtdConfig, simulate_em_fdtd},
        thermal::{MultiScanSegment, ThermalGrid, simulate_multi_scan_thermal},
    },
    pulse::block,
    safety::{self, Coil},
    seq::{self, Adc, Block, RfEvent, RfUse, Sequence},
};
use vlab_image::{
    ImageSettings, birdcage_coil_maps, brain_slice, shepp_logan, simulate_image, sphere_phantom,
};
use vlab_microstructure::{
    GradientSchedule, McSettings, Substrate, simulate as mc_simulate, undulating_axon_mesh,
};
use vlab_mrs::{MrsSequence, MrsSettings, preset as mrs_preset, simulate as mrs_simulate};

const APP_HTML: &str = include_str!("ui/app.html");
const APP_CSS: &str = include_str!("ui/app.css");
const EDITOR_JS: &str = include_str!("ui/editor.js");
const DIAGRAM_JS: &str = include_str!("ui/diagram.js");
const TOOLS_JS: &str = include_str!("ui/tools.js");
/// Room for a project made from the largest file that the editor opens.
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_MC_REPEATS: usize = 64;
const MAX_CONCURRENT_REQUESTS: usize = 8;

/// Pure-Rust local HTTP/1.1 GUI & API server.
pub struct UiServer {
    listener: TcpListener,
    /// The name it was bound to, which a browser may use besides `localhost` and plain addresses.
    name: String,
}

impl UiServer {
    pub fn bind(addr: &str) -> Result<Self, Error> {
        let listener = TcpListener::bind(addr)
            .map_err(|e| Kind::File.error(format!("failed to bind vlab ui on {addr}: {e}")))?;
        Ok(Self { listener, name: host_name(addr).to_ascii_lowercase() })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, Error> {
        self.listener
            .local_addr()
            .map_err(|e| Kind::File.error(format!("ui local_addr failed: {e}")))
    }

    /// Serve HTTP/1.1 connections until `max_requests` have been served (or forever if `None`).
    pub fn serve(&self, max_requests: Option<usize>) -> Result<usize, Error> {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let mut handled = 0usize;
        let active = Arc::new(AtomicUsize::new(0));
        let name: Arc<str> = self.name.as_str().into();
        for incoming in self.listener.incoming() {
            let stream = match incoming {
                Ok(s) => s,
                Err(_) => continue,
            };
            if max_requests.is_some() {
                run_http_guarded(stream, &name);
            } else if active.fetch_add(1, Ordering::AcqRel) < MAX_CONCURRENT_REQUESTS {
                let (active_c, name) = (Arc::clone(&active), Arc::clone(&name));
                std::thread::spawn(move || {
                    run_http_guarded(stream, &name);
                    active_c.fetch_sub(1, Ordering::AcqRel);
                });
            } else {
                active.fetch_sub(1, Ordering::AcqRel);
                let mut s = stream;
                let _ = write_json(
                    &mut s,
                    503,
                    &json!({"error": "server busy; too many concurrent requests", "code": "refused"}),
                );
            }
            handled += 1;
            if max_requests.is_some_and(|lim| handled >= lim) {
                break;
            }
        }
        Ok(handled)
    }
}

/// `localhost:8765` or `[::1]:8765` without the port.
fn host_name(authority: &str) -> &str {
    match authority.strip_prefix('[').and_then(|rest| rest.split_once(']')) {
        Some((address, _)) => address,
        None => authority.rsplit_once(':').map_or(authority, |(name, _)| name),
    }
}

/// The request headers that tell which page is asking, and what it sends.
#[derive(Default)]
struct Asker {
    host: Option<String>,
    origin: Option<String>,
    content_type: Option<String>,
    /// One of these came more than once, so that none of them can be trusted.
    twice: bool,
}

impl Asker {
    /// Any web page may send requests to this computer. The browser says from where, and that has to
    /// be the page of this server. A foreign name for this address counts as foreign too: that is how
    /// a page gets around the check on the origin. A plain address cannot be misused in that way.
    fn refusal(&self, method: &str, name: &str) -> Option<(u16, &'static str)> {
        if self.twice {
            return Some((400, "Host, Origin and Content-Type may be given once"));
        }
        let Some(host) = self.host.as_deref() else {
            return Some((400, "missing Host header"));
        };
        let asked = host_name(host);
        let known = asked.eq_ignore_ascii_case("localhost")
            || asked.eq_ignore_ascii_case(name)
            || asked.parse::<std::net::IpAddr>().is_ok();
        if !known {
            return Some((403, "this server does not answer to that host name"));
        }
        if let Some(origin) = &self.origin
            && !origin.strip_prefix("http://").is_some_and(|o| o.eq_ignore_ascii_case(host))
        {
            return Some((403, "requests from another web page are refused"));
        }
        // A page elsewhere can send a form or plain text without asking the browser first, but not JSON.
        let json = self.content_type.as_deref().is_some_and(|t| {
            t.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json")
        });
        (method == "POST" && !json).then_some((415, "send the body as application/json"))
    }
}

fn run_http_guarded(stream: TcpStream, name: &str) {
    let outcome =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle_http(stream, name)));
    match outcome {
        Ok(Ok(())) => {}
        Ok(Err(e)) => eprintln!("vlab ui: request error: {e}"),
        Err(_) => eprintln!("vlab ui: internal panic while handling HTTP request"),
    }
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> Result<Option<String>, Error> {
    let mut buf = Vec::new();
    let n = reader
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| Kind::File.error(format!("http read failed: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    if n > max_bytes && !buf.ends_with(b"\n") {
        return Err(Kind::Usage.error("HTTP header line exceeds limit"));
    }
    String::from_utf8(buf).map(Some).map_err(|_| Kind::Usage.error("invalid UTF-8 in HTTP header"))
}

fn api_error_status(kind: Kind) -> u16 {
    match kind {
        Kind::Usage => 400,
        Kind::File | Kind::Refused | Kind::Unsettled => 422,
    }
}

fn write_api_result(stream: &mut TcpStream, res: Result<Value, Error>) -> Result<(), Error> {
    match res {
        Ok(v) => write_json(stream, 200, &v),
        Err(e) => write_json(
            stream,
            api_error_status(e.kind),
            &json!({"error": e.message, "code": e.kind.code()}),
        ),
    }
}

fn handle_http(mut stream: TcpStream, name: &str) -> Result<(), Error> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| Kind::File.error(format!("http stream clone failed: {e}")))?,
    );

    let Some(request_line) = (match read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) {
        Ok(line) => line,
        Err(e) => {
            return write_json(
                &mut stream,
                431,
                &json!({"error": e.message, "code": e.kind.code()}),
            );
        }
    }) else {
        return Ok(());
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    // The page reads its own options from the query, such as `?theme=light`.
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/");

    let mut content_len = 0usize;
    let mut header_count = 0usize;
    let mut asker = Asker::default();
    loop {
        let line = match read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(e) => {
                return write_json(
                    &mut stream,
                    431,
                    &json!({"error": e.message, "code": e.kind.code()}),
                );
            }
        };
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            return write_json(
                &mut stream,
                431,
                &json!({"error": "too many HTTP headers", "code": "usage"}),
            );
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        let slot = match k.trim().to_ascii_lowercase().as_str() {
            "host" => Some(&mut asker.host),
            "origin" => Some(&mut asker.origin),
            "content-type" => Some(&mut asker.content_type),
            _ => None,
        };
        if let Some(slot) = slot {
            asker.twice |= slot.replace(v.trim().to_string()).is_some();
        } else if k.trim().eq_ignore_ascii_case("content-length") {
            match v.trim().parse::<usize>() {
                Ok(n) => content_len = n,
                Err(_) => {
                    return write_json(
                        &mut stream,
                        400,
                        &json!({"error": "invalid Content-Length header", "code": "usage"}),
                    );
                }
            }
        }
    }
    if content_len > MAX_BODY_BYTES {
        return write_json(
            &mut stream,
            413,
            &json!({"error": "request body exceeds 32 MiB", "code": "usage"}),
        );
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return write_json(
            &mut stream,
            400,
            &json!({"error": "incomplete request body", "code": "usage"}),
        );
    }
    // After the body: closing with unread data would cut off the answer.
    if let Some((status, why)) = asker.refusal(method, name) {
        return write_json(&mut stream, status, &json!({"error": why, "code": "refused"}));
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&mut stream, 200, "text/html; charset=utf-8", APP_HTML.as_bytes())
        }
        ("GET", "/app.css") => {
            write_response(&mut stream, 200, "text/css; charset=utf-8", APP_CSS.as_bytes())
        }
        ("GET", "/editor.js") => write_script(&mut stream, EDITOR_JS),
        ("GET", "/diagram.js") => write_script(&mut stream, DIAGRAM_JS),
        ("GET", "/tools.js") => write_script(&mut stream, TOOLS_JS),
        ("GET", "/api/health") => write_json(
            &mut stream,
            200,
            &json!({
                "ok": true,
                "version": env!("CARGO_PKG_VERSION"),
                "threads": rayon::current_num_threads(),
                "metal_available": vlab_core::metal::is_available(),
            }),
        ),
        ("POST", "/api/check") => write_api_result(&mut stream, api_check(&body)),
        ("GET", "/api/editor/templates") => write_api_result(&mut stream, api::templates()),
        ("POST", "/api/editor/compile") => write_api_result(&mut stream, api::compile(&body)),
        ("POST", "/api/editor/import") => write_api_result(&mut stream, api::import(&body)),
        ("POST", "/api/editor/scan") => write_api_result(&mut stream, api::scan(&body)),
        ("POST", "/api/pdg") => write_api_result(&mut stream, api_pdg(&body)),
        ("POST", "/api/image") => write_api_result(&mut stream, api_image(&body)),
        ("POST", "/api/em-thermal") => write_api_result(&mut stream, api_em_thermal(&body)),
        ("POST", "/api/mrs") => write_api_result(&mut stream, api_mrs(&body)),
        ("POST", "/api/mc") => write_api_result(&mut stream, api_mc(&body)),
        _ => write_json(
            &mut stream,
            404,
            &json!({"error": format!("unknown route {method} {path}"), "code": "usage"}),
        ),
    }
}

fn write_json(stream: &mut TcpStream, status: u16, val: &Value) -> Result<(), Error> {
    let bytes = serde_json::to_vec(val)
        .map_err(|e| Kind::Refused.error(format!("json encode failed: {e}")))?;
    write_response(stream, status, "application/json; charset=utf-8", &bytes)
}

fn write_script(stream: &mut TcpStream, text: &str) -> Result<(), Error> {
    write_response(stream, 200, "text/javascript; charset=utf-8", text.as_bytes())
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> Result<(), Error> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(body))
        .and_then(|()| stream.flush())
        .map_err(|e| Kind::File.error(format!("http write failed: {e}")))
}

#[derive(Deserialize)]
struct CheckReq {
    seq_text: String,
    #[serde(default = "default_b0")]
    field_t: f64,
    /// Without a coil file nothing is known about SAR, and the verdict says so.
    #[serde(default)]
    coil: Coil,
}
fn default_b0() -> f64 {
    7.0
}

fn finite_clamp(v: f64, lo: f64, hi: f64, name: &str) -> Result<f64, Error> {
    if !v.is_finite() {
        return Err(Kind::Usage.error(format!("{name} must be finite")));
    }
    Ok(v.clamp(lo, hi))
}

fn api_check(body: &[u8]) -> Result<Value, Error> {
    let req: CheckReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/check JSON: {e}")))?;
    let field_t = finite_clamp(req.field_t, 0.01, 30.0, "field_t")?;
    let parsed = seq::parse(&req.seq_text, field_t)?;
    let rep = safety::check(&parsed, &req.coil);
    let mut timeline_t = Vec::new();
    let mut timeline_b1_ut = Vec::new();
    let mut t = 0.0_f64;
    for blk in &parsed.blocks {
        if let Some(rf_i) = blk.rf {
            let ev = &parsed.rf[rf_i];
            let step = (ev.rf.b1.len() / 64).max(1);
            for (k, &(bx, by)) in ev.rf.b1.iter().enumerate().step_by(step) {
                timeline_t.push(t + ev.delay + k as f64 * ev.rf.dt);
                timeline_b1_ut.push(bx.hypot(by) * 1e6);
            }
        } else {
            timeline_t.push(t);
            timeline_b1_ut.push(0.0);
        }
        t += blk.duration;
    }
    let verdict = match rep.verdict {
        safety::Verdict::NotRejected => "not_rejected",
        safety::Verdict::Rejected => "rejected",
        safety::Verdict::NotAssessed => "not_assessed",
    };
    Ok(json!({
        "verdict": verdict,
        "reasons": rep.reasons,
        "blocks": parsed.blocks.len(),
        "duration_s": t,
        "peak_b1_ut": rep.b1_peak_ut,
        "peak_grad_mt_m": rep.gradient_max_mt_per_m,
        "peak_slew_t_m_s": rep.slew_max_t_per_m_per_s,
        "timeline_t": timeline_t,
        "timeline_b1_ut": timeline_b1_ut,
    }))
}

#[derive(Deserialize)]
struct ImageReq {
    #[serde(default = "default_phantom_name")]
    phantom: String,
    #[serde(default = "default_n")]
    n: usize,
    #[serde(default = "default_one_usize")]
    coils: usize,
    #[serde(default = "default_flip")]
    flip_deg: f64,
    #[serde(default = "default_te_ms")]
    te_ms: f64,
    #[serde(default)]
    seq_text: Option<String>,
    #[serde(default = "default_b0")]
    field_t: f64,
}
fn default_phantom_name() -> String {
    "shepp-logan".into()
}
fn default_n() -> usize {
    16
}
fn default_one_usize() -> usize {
    1
}
fn default_flip() -> f64 {
    30.0
}
fn default_te_ms() -> f64 {
    5.0
}

fn api_image(body: &[u8]) -> Result<Value, Error> {
    let req: ImageReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/image JSON: {e}")))?;
    let n = req.n.clamp(4, 64);
    let fov = 0.22;
    let dims = [n, n, 1];
    let fov3 = [fov, fov, 0.01];
    let mut ph = match req.phantom.as_str() {
        "brain-slice" => brain_slice(dims, fov3, None, false, false)?,
        "sphere" => sphere_phantom(
            dims,
            fov3,
            0.35 * fov,
            vlab_core::tissue::Tissue::water(1.0, 1.0, 0.08, 0.04),
        )?,
        _ => shepp_logan(dims, fov3)?,
    };
    if req.coils > 1 {
        ph.coil_maps = birdcage_coil_maps(dims, fov3, req.coils.min(8))?;
    }
    let flip_deg = finite_clamp(req.flip_deg, 1.0, 180.0, "flip_deg")?;
    let te_ms = finite_clamp(req.te_ms, 0.0, 500.0, "te_ms")?;
    let seq = if let Some(txt) = req.seq_text.as_deref().filter(|s| !s.trim().is_empty()) {
        let field_t = finite_clamp(req.field_t, 0.01, 30.0, "field_t")?;
        seq::parse(txt, field_t)?
    } else {
        let mut s = Sequence {
            version: (1, 5, 0),
            rf: vec![RfEvent {
                delay: 0.0,
                rf: block(100e-6, flip_deg),
                center: None,
                freq: 0.0,
                use_: RfUse::Excitation,
            }],
            ..Sequence::default()
        };
        let dwell = 20e-6;
        let ro_dur = n as f64 * dwell;
        let gx_amp = (1.0 / (fov * dwell)) / GAMMA_HZ_PER_T;
        let pre_dur = 1e-3;
        let gx_pre = -0.5 * gx_amp * ro_dur / pre_dur;
        s.gradients.push(vec![(0.0, gx_pre), (pre_dur, gx_pre)]);
        s.gradients.push(vec![(0.0, gx_amp), (ro_dur, gx_amp)]);
        s.adc.push(Adc { samples: n, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
        let te_wait = (te_ms * 1e-3 - pre_dur - 0.5 * ro_dur).max(0.0);
        for ky in 0..n {
            let k_y = (ky as f64 - (n / 2) as f64) / fov;
            let gy_amp = k_y / (GAMMA_HZ_PER_T * pre_dur);
            let gy_id = s.gradients.len();
            s.gradients.push(vec![(0.0, gy_amp), (pre_dur, gy_amp)]);
            s.blocks.push(Block { duration: 100e-6, rf: Some(0), gradients: [None; 3], adc: None });
            if te_wait > 1e-6 {
                s.blocks.push(Block {
                    duration: te_wait,
                    rf: None,
                    gradients: [None; 3],
                    adc: None,
                });
            }
            s.blocks.push(Block {
                duration: pre_dur,
                rf: None,
                gradients: [Some(0), Some(gy_id), None],
                adc: None,
            });
            s.blocks.push(Block {
                duration: ro_dur,
                rf: None,
                gradients: [Some(1), None, None],
                adc: Some(0),
            });
            s.blocks.push(Block { duration: 0.03, rf: None, gradients: [None; 3], adc: None });
        }
        s
    };
    let res = simulate_image(
        &seq,
        &ph,
        &ImageSettings { one_pool: true, include_kspace: false, ..Default::default() },
    )?;
    let slice = res.magnitude.unwrap_or_default();
    Ok(json!({
        "phantom": req.phantom,
        "nx": n,
        "ny": n,
        "active_voxels": res.active_voxels,
        "peak_magnitude": res.peak_magnitude,
        "slice": slice,
    }))
}

#[derive(Deserialize)]
struct EmThermalReq {
    #[serde(default = "default_em_n")]
    n: usize,
    #[serde(default = "default_freq_mhz")]
    freq_mhz: f64,
    #[serde(default = "default_sar")]
    sar_w_kg: f64,
    #[serde(default = "default_dur")]
    duration_s: f64,
}
fn default_em_n() -> usize {
    13
}
fn default_freq_mhz() -> f64 {
    297.2
}
fn default_sar() -> f64 {
    20.0
}
fn default_dur() -> f64 {
    180.0
}

fn api_em_thermal(body: &[u8]) -> Result<Value, Error> {
    let req: EmThermalReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/em-thermal JSON: {e}")))?;
    let freq_mhz = finite_clamp(req.freq_mhz, 1.0, 1500.0, "freq_mhz")?;
    let duration_s = finite_clamp(req.duration_s, 1.0, 3600.0, "duration_s")?;
    let sar_w_kg = finite_clamp(req.sar_w_kg, 0.0, 200.0, "sar_w_kg")?;
    let n = req.n.clamp(7, 25);
    let dx = 0.22 / n as f64;
    let grid = EmGrid::dielectric_sphere([n, n, n], dx, 0.06, 52.0, 0.55, 1045.0);
    let src = vec![CurrentSource {
        cell: [2.min(n - 2), n / 2, n / 2],
        axis: 2,
        amplitude_a_m2: 1.0e4,
        phase_rad: 0.0,
    }];
    let fdtd = simulate_em_fdtd(
        &grid,
        &src,
        FdtdConfig {
            freq_hz: freq_mhz * 1e6,
            n_steps: 0,
            courant: 0.90,
            pml_cells: 2,
            sar_mass_kg: 0.010,
            use_metal: false,
        },
    )?;

    let th_grid = ThermalGrid::brain_sphere([n, n, n], dx, 0.06);
    let th = simulate_multi_scan_thermal(
        &th_grid,
        &[MultiScanSegment {
            name: "scan".into(),
            duration_s,
            sar_map_w_kg: vec![],
            scalar_sar_w_kg: sar_w_kg,
            pause_after_s: 0.0,
        }],
        None,
        Some(1.0),
    )?;

    let cz = n / 2;
    let slice_start = cz * n * n;
    let slice_end = slice_start + n * n;
    let b1_plus_slice_ut: Vec<f64> =
        fdtd.b1_plus_t[slice_start..slice_end].iter().map(|b| b[0].hypot(b[1]) * 1e6).collect();
    let temp_slice_c = th.temperature_c[slice_start..slice_end].to_vec();

    Ok(json!({
        "n": n,
        "peak_sar_10g": fdtd.peak_sar_10g_w_kg,
        "whole_body_sar": fdtd.whole_body_sar_w_kg,
        "peak_temp_c": th.peak_temp_c,
        "peak_cem43_min": th.peak_cem43_min,
        "within_iec_normal": th.within_iec_normal,
        "within_iec_first_level": th.within_iec_first_level,
        "b1_plus_slice_ut": b1_plus_slice_ut,
        "temp_slice_c": temp_slice_c,
    }))
}

#[derive(Deserialize)]
struct MrsReq {
    #[serde(default = "default_met")]
    metabolite: String,
    #[serde(default = "default_b0")]
    field_t: f64,
    #[serde(default = "default_mrs_te")]
    te_ms: f64,
}
fn default_met() -> String {
    "lactate".into()
}
fn default_mrs_te() -> f64 {
    68.0
}

fn api_mrs(body: &[u8]) -> Result<Value, Error> {
    let req: MrsReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/mrs JSON: {e}")))?;
    let field_t = finite_clamp(req.field_t, 0.05, 21.0, "field_t")?;
    let te_ms = finite_clamp(req.te_ms, 0.0, 1000.0, "te_ms")?;
    let sys = mrs_preset(&req.metabolite)?;
    let set = MrsSettings {
        field_t,
        center_ppm: 4.7,
        samples: 512,
        bandwidth_hz: 3000.0,
        line_broadening_hz: 3.0,
        ..Default::default()
    };
    let res = mrs_simulate(&sys, &MrsSequence::SpinEcho { te_s: te_ms * 1e-3 }, set)?;
    let mut ppm = Vec::new();
    let mut mag = Vec::new();
    for (&p, &s) in res.ppm.iter().zip(&res.spectrum) {
        if (0.5..=4.5).contains(&p) {
            ppm.push(p);
            mag.push(s[0].hypot(s[1]));
        }
    }
    Ok(json!({
        "metabolite": res.metabolite,
        "field_t": res.field_t,
        "active_transitions": res.active_transitions,
        "echo_signal": res.echo_signal,
        "ppm": ppm,
        "mag": mag,
    }))
}

#[derive(Deserialize)]
struct McReq {
    #[serde(default)]
    mc_repeats: Option<usize>,
    #[serde(default = "default_mc_sub")]
    substrate: String,
    #[serde(default = "default_mc_g")]
    g_mt_m: f64,
}
fn default_mc_sub() -> String {
    "free".into()
}
fn default_mc_g() -> f64 {
    80.0
}

fn api_mc(body: &[u8]) -> Result<Value, Error> {
    let req: McReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/mc JSON: {e}")))?;
    let sub = match req.substrate.as_str() {
        "sphere" => Substrate::Sphere {
            radius_m: 3.0e-6,
            intra_diffusivity_m2_s: 2.0e-9,
            extra_diffusivity_m2_s: None,
            permeability_m_s: 0.0,
            spacing_m: None,
        },
        "undulating" => {
            undulating_axon_mesh(1.5e-6, 0.8e-6, 12e-6, 12e-6, 10, 8, 2.0e-9, 0.0, None)?
        }
        _ => Substrate::Free { diffusivity_m2_s: 2.0e-9 },
    };
    let g_mt_m = finite_clamp(req.g_mt_m, -1000.0, 1000.0, "g_mt_m")?;
    let sched = GradientSchedule::Pgse {
        g_t_m: [g_mt_m * 1e-3, 0.0, 0.0],
        delta_s: 3e-3,
        big_delta_s: 10e-3,
    };
    let res = mc_simulate(
        &sub,
        &sched,
        McSettings {
            mc_repeats: req.mc_repeats.unwrap_or(1).clamp(1, MAX_MC_REPEATS),
            walkers: 1_000,
            dt_s: 50e-6,
            seed: 42,
            ..Default::default()
        },
    )?;
    Ok(json!({
        "substrate": req.substrate,
        "stderr": res.stderr,
        "mc_uncertainty":res.mc_uncertainty,
        "warnings":res.warnings,
        "b_s_m2": res.b_s_m2,
        "magnitude": res.magnitude,
        "adc_m2_s": res.adc_m2_s,
        "kurtosis_app": res.kurtosis_app,
        "msd_m2": res.msd_m2,
        "membrane_reflections": res.membrane_reflections,
    }))
}

#[derive(Deserialize)]
struct PdgReq {
    seq_text: String,
    #[serde(default = "default_b0")]
    field_t: f64,
    #[serde(default = "default_pdg_cycles")]
    cycles: usize,
    #[serde(default = "default_t1_ms")]
    t1_ms: f64,
    #[serde(default = "default_t2_ms")]
    t2_ms: f64,
}
fn default_pdg_cycles() -> usize {
    10
}
fn default_t1_ms() -> f64 {
    1200.0
}
fn default_t2_ms() -> f64 {
    80.0
}

fn api_pdg(body: &[u8]) -> Result<Value, Error> {
    let req: PdgReq = serde_json::from_slice(body)
        .map_err(|e| Kind::Usage.error(format!("invalid /api/pdg JSON: {e}")))?;
    let field_t = finite_clamp(req.field_t, 0.01, 30.0, "field_t")?;
    let t1_s = finite_clamp(req.t1_ms, 5.0, 10_000.0, "t1_ms")? * 1e-3;
    let t2_s = finite_clamp(req.t2_ms, 1.0, 5_000.0, "t2_ms")? * 1e-3;
    let cycles = req.cycles.clamp(1, 200);
    let parsed = seq::parse(&req.seq_text, field_t)?;
    let tissue = vlab_core::tissue::Tissue::water(1.0, t1_s, t2_s, t2_s);
    let set = vlab_solvers::pdg::PdgSettings { cycles: Some(cycles), ..Default::default() };
    let out = vlab_solvers::pdg::simulate(&parsed, &tissue.pools, tissue.t2star, &set)?;
    let mag: Vec<f64> = out.transverse.iter().map(|&[r, i]| r.hypot(i)).collect();
    let phase_deg: Vec<f64> =
        out.transverse.iter().map(|&[r, i]| i.atan2(r).to_degrees()).collect();
    Ok(json!({
        "cycles": out.cycles_run,
        "readouts": out.transverse.len(),
        "magnitude": mag,
        "phase_deg": phase_deg,
        "mz": out.longitudinal,
        "line_error": out.line_error,
        "warnings": out.warnings,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_rejects_oversized_headers_and_clamps_mc_repeats() {
        let srv = UiServer::bind("127.0.0.1:0").expect("bind");
        let addr = srv.local_addr().expect("addr");
        let t = std::thread::spawn(move || srv.serve(Some(2)));

        // 1. Oversized request line -> 431
        let mut s = TcpStream::connect(addr).expect("connect");
        let huge = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_HEADER_LINE_BYTES + 64));
        s.write_all(huge.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 431 "), "unexpected response: {resp}");

        // 2. Too many headers -> 431
        let mut s2 = TcpStream::connect(addr).expect("connect");
        let mut req = String::from("GET /api/health HTTP/1.1\r\n");
        for i in 0..=MAX_HEADERS + 2 {
            req.push_str(&format!("X-H-{i}: v\r\n"));
        }
        req.push_str("\r\n");
        s2.write_all(req.as_bytes()).unwrap();
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 431 "), "unexpected response: {resp2}");

        assert_eq!(t.join().unwrap().unwrap(), 2);
    }

    #[test]
    fn only_its_own_page_may_ask_for_a_calculation() {
        let srv = UiServer::bind("127.0.0.1:0").expect("bind");
        let addr = srv.local_addr().expect("addr");
        let body = r#"{"seq_text":""}"#;
        let ask = |head: &str, headers: &[&str]| {
            let mut s = TcpStream::connect(addr).expect("connect");
            let headers = headers.join("\r\n");
            let size = body.len();
            let sent =
                format!("{head} HTTP/1.1\r\n{headers}\r\nContent-Length: {size}\r\n\r\n{body}");
            s.write_all(sent.as_bytes()).expect("write");
            let mut answer = String::new();
            let _ = s.read_to_string(&mut answer);
            answer.split_whitespace().nth(1).unwrap_or("none").parse::<u16>().unwrap_or(0)
        };
        let here = format!("Host: {addr}");
        let own = format!("Origin: http://{addr}");
        let near = format!("Host: localhost:{}", addr.port());
        let json = "Content-Type: application/json";
        let check = "POST /api/check";
        // 422 comes from the calculation itself: the file is empty.
        let cases: [(&str, &[&str], u16); 11] = [
            (check, &[&here, &own, json], 422),
            (check, &[&near, "content-type: application/json; charset=utf-8"], 422),
            // Each of these used to reach the calculation.
            (check, &[&here, "Origin: http://evil.example", json], 403),
            (check, &[&here, "Origin: null", json], 403),
            (check, &["Host: evil.example", "Origin: http://evil.example", json], 403),
            (check, &[&here, "Content-Type: text/plain"], 415),
            (check, &[&here], 415),
            (check, &[json], 400),
            (check, &[&here, "Host: localhost", json], 400),
            ("GET /api/health", &["Host: evil.example"], 403),
            ("GET /api/health", &[&here], 200),
        ];
        let count = cases.len();
        let handle = std::thread::spawn(move || srv.serve(Some(count)).expect("serve"));
        for (head, headers, status) in cases {
            assert_eq!(ask(head, headers), status, "{head} {headers:?}");
        }
        handle.join().expect("join");
    }

    #[test]
    fn a_host_name_comes_without_its_port() {
        for (given, name) in [("localhost:80", "localhost"), ("[::1]:80", "::1"), ("lab", "lab")] {
            assert_eq!(host_name(given), name);
        }
    }
}
