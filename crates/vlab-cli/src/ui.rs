//! CLI subcommand `vlab ui` launching the zero-dependency local web GUI server.

use clap::Args;
use serde_json::{Value, json};
use vlab::error::Error;
use vlab_serve::ui::UiServer;

#[derive(Args)]
pub struct UiArgs {
    /// TCP bind host (default `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// TCP port (default `8765`; use `0` for an ephemeral port).
    #[arg(long, default_value_t = 8765)]
    pub port: u16,
    /// Automatically open the browser URL on macOS/Linux.
    #[arg(long)]
    pub open: bool,
    /// Optional cap on HTTP requests served before exiting cleanly.
    #[arg(long)]
    pub max_requests: Option<usize>,
}

pub fn run(args: &UiArgs) -> Result<Value, Error> {
    let bind = format!("{}:{}", args.host, args.port);
    let srv = UiServer::bind(&bind)?;
    let addr = srv.local_addr()?;
    let url = format!("http://{addr}/");
    eprintln!("vlab ui listening on {url}");
    if args.open {
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(&url).spawn();
        #[cfg(target_os = "linux")]
        let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
    }
    let served = srv.serve(args.max_requests)?;
    Ok(json!({
        "vlab": env!("CARGO_PKG_VERSION"),
        "url": url,
        "requests_served": served,
    }))
}
