//! How long the signal calculation takes, without the start of a process and without JSON.
//!
//!     uv run python -m sequences results/seq
//!     cargo run --release --example bench -- results/seq
//!
//! Every line gives the shortest of a few runs, which other work on the machine disturbs least.
//! Set RAYON_NUM_THREADS=1 to compare two versions of the code.

use std::{env, error::Error, fs, hint::black_box, path::Path, time::Instant};
use vlab::{
    measure::measure,
    mt::TwoPool,
    seq,
    signal::{Program, Settings, Spread, simulate},
    tissue,
};

const FILES: [&str; 6] = ["mprage", "mp2rage", "edge", "t2star", "flair", "flair_prep"];

fn shortest<T>(runs: usize, mut f: impl FnMut() -> T) -> f64 {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = env::args().nth(1).unwrap_or("results/seq".into());
    let tissues = tissue::load(Path::new("data/brain_7t.csv"))?;
    let (white, fluid) = (&tissues["WM"], &tissues["CSF"]);
    println!(
        "{:<11}{:>10}{:>10}{:>12}{:>12}{:>12}   ms",
        "", "read", "WM", "CSF", "WM checked", "WM own f"
    );
    for name in FILES {
        let path = Path::new(&folder).join(name).with_extension("seq");
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let load = || seq::parse(&text, 7.0).and_then(|s| Program::new(&s));
        let program = load()?;
        let run = |t: &TwoPool, set: &Settings| simulate(&program, t, set).map(|_| ());
        let one = Settings::default();
        let spread = Settings { spins: 4096, spread: Spread::Lorentz(20.0), ..one };
        run(&white.pools, &one)?;
        println!(
            "{name:<11}{:>10.2}{:>10.2}{:>12.2}{:>12.2}{:>12.1}",
            shortest(5, load),
            shortest(9, || run(&white.pools, &one)),
            shortest(9, || run(&fluid.pools, &one)),
            shortest(3, || measure(&program, white, &one, None).map(|m| m.spins)),
            shortest(1, || run(&white.pools, &spread)),
        );
    }
    Ok(())
}
