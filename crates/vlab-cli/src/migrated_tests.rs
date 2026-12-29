//! In-process CLI tests migrated from heavy Python test suites (`test_signal.py`,
//! `test_preclinical_7t.py`, `test_advanced_physics.py`).
//!
//! Calling `Cli::try_parse_from` + `dispatch` directly tests exact CLI flag parsing, conflict
//! rules, JSON output schema, warnings, and solver physics in parallel without subprocess spawns.

use super::{Cli, CommandOutput, dispatch};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
};
use vlab::{
    GAMMA_HZ_PER_T,
    error::{Error, Kind},
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn run_cli<S: AsRef<str>>(args: &[S]) -> Result<(Value, u8), Error> {
    let cli = Cli::try_parse_from(std::iter::once("vlab").chain(args.iter().map(|s| s.as_ref())))
        .map_err(|e| Kind::Usage.error(e.to_string()))?;
    match dispatch(cli.command)? {
        CommandOutput::Pretty(v, code) => Ok((v, code)),
        CommandOutput::Brief(v) => Ok((v, 0)),
        CommandOutput::Compact(report) => {
            Ok((serde_json::to_value(report).expect("serialize TrajectoryReport"), 0))
        }
        CommandOutput::Table(v, _) => Ok((v, 0)),
        CommandOutput::Binary(vals) => Ok((json!({"binary_len": vals.len()}), 0)),
        CommandOutput::Silent => Ok((Value::Null, 0)),
    }
}

fn run_ok<S: AsRef<str>>(args: &[S]) -> Value {
    let (v, code) = run_cli(args).unwrap_or_else(|e| {
        panic!("vlab {:?} failed: {e}", args.iter().map(|s| s.as_ref()).collect::<Vec<_>>())
    });
    assert_eq!(code, 0, "expected exit code 0, got {code}: {v}");
    v
}

fn cplx(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

fn c_abs(z: (f64, f64)) -> f64 {
    z.0.hypot(z.1)
}

fn c_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}

fn c_angle_ratio(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.1 * b.0 - a.0 * b.1).atan2(a.0 * b.0 + a.1 * b.1)
}

fn write_text(dir: &Path, name: &str, text: &str) -> String {
    let p = dir.join(name);
    fs::write(&p, text).unwrap();
    p.to_string_lossy().into_owned()
}

fn write_json(dir: &Path, name: &str, val: &Value) -> String {
    write_text(dir, name, &serde_json::to_string(val).unwrap())
}

/// Non-selective spoiled GRE `.seq` (block RF, TE delay, 1-sample ADC, 2 cycles/mm z-spoiler, TR delay).
fn nonselective_gre_seq(te_s: f64, tr_s: f64, flip_deg: f64) -> String {
    let rf_hz = flip_deg / 360.0 / 2e-4;
    let te_wait = ((te_s - 2e-4) / 1e-5).round().max(1.0) as u64;
    let used = 20 + te_wait + 10 + 300;
    let rem = ((tr_s / 1e-5).round() as u64).saturating_sub(used).max(1);
    // 2000 cycles/m over 3 ms trapezoid (rise 0.2 ms, flat 2.6 ms, fall 0.2 ms -> eff dur 2.8 ms)
    let g_spoil = 2000.0 / 2.8e-3;
    format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n1 20 1 0 0 0 0 0\n2 {te_wait} 0 0 0 0 0 0\n3 10 0 0 0 0 1 0\n4 300 0 0 0 1 0 0\n5 {rem} 0 0 0 0 0 0\n\
         [RF]\n1 {rf_hz:.9} 1 0 2 100 0 0 0 0 0 e\n\
         [TRAP]\n1 {g_spoil:.6} 200 2600 200 0\n\
         [ADC]\n1 1 100000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n200\n"
    )
}

/// Bipolar x-gradient flow/wave encoding `.seq` (90° block RF, +G trap, -G trap, ADC).
fn bipolar_flow_seq(g_hz_per_m: f64, flat_us: u64) -> String {
    let rf_hz = 90.0 / 360.0 / 1e-4;
    let blk_ticks = (flat_us + 400) / 10;
    format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 {blk_ticks} 0 1 0 0 0 0\n3 {blk_ticks} 0 2 0 0 0 0\n4 10 0 0 0 0 1 0\n\
         [RF]\n1 {rf_hz:.9} 1 0 2 50 0 0 0 0 0 e\n\
         [TRAP]\n1 {g_hz_per_m:.6} 200 {flat_us} 200 0\n2 -{g_hz_per_m:.6} 200 {flat_us} 200 0\n\
         [ADC]\n1 1 100000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\n"
    )
}

/// Smoothly ramped 2D Archimedean spiral Pulseq 1.5 `.seq`.
fn spiral_seq(n_samples: usize, k_max: f64, turns: f64) -> String {
    let dt = 1e-5_f64;
    let mut kx = vec![0.0; n_samples];
    let mut ky = vec![0.0; n_samples];
    for i in 0..n_samples {
        let tau = i as f64 / (n_samples - 1) as f64;
        let s = 10.0 * tau.powi(3) - 15.0 * tau.powi(4) + 6.0 * tau.powi(5);
        let kr = k_max * s;
        let th = 2.0 * PI * turns * s;
        kx[i] = kr * th.cos();
        ky[i] = kr * th.sin();
    }
    let mut gx = vec![0.0; n_samples];
    let mut gy = vec![0.0; n_samples];
    for i in 1..n_samples - 1 {
        gx[i] = (kx[i + 1] - kx[i - 1]) / (2.0 * dt);
        gy[i] = (ky[i + 1] - ky[i - 1]) / (2.0 * dt);
    }
    let max_gx = gx.iter().map(|v| v.abs()).fold(1e-9_f64, f64::max);
    let max_gy = gy.iter().map(|v| v.abs()).fold(1e-9_f64, f64::max);
    let rf_hz = 90.0 / 360.0 / 1e-4;
    let mut out = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 {n_samples} 0 1 2 0 1 0\n\
         [RF]\n1 {rf_hz:.9} 1 0 2 50 0 0 0 0 0 e\n\
         [GRADIENTS]\n1 {max_gx:.6} 0 0 3 0 0\n2 {max_gy:.6} 0 0 4 0 0\n\
         [ADC]\n1 {n_samples} 10000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\n"
    );
    out.push_str(&format!("shape_id 3\nnum_samples {n_samples}\n"));
    for v in &gx {
        out.push_str(&format!("{:.8}\n", v / max_gx));
    }
    out.push_str(&format!("shape_id 4\nnum_samples {n_samples}\n"));
    for v in &gy {
        out.push_str(&format!("{:.8}\n", v / max_gy));
    }
    out
}

/// Inversion + 64-echo low-flip-angle GRE train where a tissue passes zero during the train.
fn passing_zero_seq(ti_s: f64) -> String {
    let inv_hz = 180.0 / 360.0 / 1e-3;
    let exc_hz = 5.0 / 360.0 / 1e-3;
    let mut blocks = String::new();
    let mut bid = 1_usize;
    // Block 1: 1 ms inversion
    blocks.push_str(&format!("{bid} 100 1 0 0 0 0 0\n"));
    bid += 1;
    // Block 2: 2 ms z-spoiler (8000 cycles/m)
    blocks.push_str(&format!("{bid} 200 0 0 0 1 0 0\n"));
    bid += 1;
    // Block 3: wait until TI
    let ti_ticks = ((ti_s - 3e-3) / 1e-5).round() as u64;
    blocks.push_str(&format!("{bid} {ti_ticks} 0 0 0 0 0 0\n"));
    bid += 1;
    // 64-echo train with phase encoding on y (`y` steps from -32 to +31) and spoiler on z
    let mut traps = String::from("1 4444444.444 200 1600 200 0\n"); // 8000 / 1.8e-3
    traps.push_str("2 2222222.222 200 1600 200 0\n"); // 4000 cycles/m spoiler
    let mut tid = 3_usize;
    for i in 0..64_i64 {
        let pe_area = (i - 32) as f64 * 10.0; // cycles/m (FOV 100 mm, step > CENTRE=5, passes 0 uniquely at i == 32)
        let (pe_id, rew_id) = if pe_area != 0.0 {
            let amp = pe_area / 8e-4;
            traps.push_str(&format!("{tid} {amp:.6} 200 600 200 0\n"));
            let p = tid;
            tid += 1;
            traps.push_str(&format!("{tid} {:.6} 200 600 200 0\n", -amp));
            let r = tid;
            tid += 1;
            (p, r)
        } else {
            (0, 0)
        };
        blocks.push_str(&format!("{bid} 100 2 0 0 0 0 0\n"));
        bid += 1;
        blocks.push_str(&format!("{bid} 100 0 0 {pe_id} 0 0 0\n"));
        bid += 1;
        blocks.push_str(&format!("{bid} 10 0 0 0 0 1 0\n"));
        bid += 1;
        blocks.push_str(&format!("{bid} 100 0 0 {rew_id} 0 0 0\n"));
        bid += 1;
        blocks.push_str(&format!("{bid} 200 0 0 0 2 0 0\n"));
        bid += 1;
        blocks.push_str(&format!("{bid} 190 0 0 0 0 0 0\n"));
        bid += 1;
    }
    let train_s = 64.0 * 7e-3;
    let tail_ticks = ((4.0 - ti_s - train_s) / 1e-5).round().max(1.0) as u64;
    blocks.push_str(&format!("{bid} {tail_ticks} 0 0 0 0 0 0\n"));
    format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
         VoxelSize 0.001 0.001 0.001\nTrainLength 64\nCenterEcho 32\n\
         [BLOCKS]\n{blocks}[RF]\n\
         1 {inv_hz:.9} 1 0 2 500 0 0 0 0 0 i\n\
         2 {exc_hz:.9} 1 0 2 500 0 0 0 0 0 e\n\
         [TRAP]\n{traps}[ADC]\n1 1 10000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n1000\n"
    )
}

// =========================================================================
// 1. Migrated from the Python tests
// =========================================================================

#[test]
fn migrated_signal_refusals_grid_summary_and_external_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let root = repo_root();
    let input_csv = root.join("data/brain_7t.csv").to_string_lossy().into_owned();
    let base_seq = passing_zero_seq(0.9);
    let seq_path = write_text(dir.path(), "train.seq", &base_seq);

    // 1. Calculation refuses missing VoxelSize, undefined pulse use, wrong TrainLength, bad spins/tissue, negative B1.
    for (needle, bad_text) in [
        ("VoxelSize", base_seq.replace("VoxelSize", "Voxel")),
        ("1.5", base_seq.replace(" e\n", " u\n")),
        ("TrainLength", base_seq.replace("TrainLength 64", "TrainLength 65")),
    ] {
        let p = write_text(dir.path(), "bad.seq", &bad_text);
        let err = run_cli(&["signal", &p, "--input", &input_csv]).unwrap_err();
        assert!(err.message.contains(needle), "expected '{needle}' in {err}");
    }
    assert!(run_cli(&["signal", &seq_path, "--input", &input_csv, "--spins", "1000"]).is_err());
    assert!(run_cli(&["signal", &seq_path, "--input", &input_csv, "--tissue", "bone"]).is_err());
    for cmd in [
        vec!["pulse", "block180", "--input", &input_csv, "--b1=-1"],
        vec!["signal", &seq_path, "--input", &input_csv, "--b1=-1"],
    ] {
        let err = run_cli(&cmd).unwrap_err();
        assert!(err.message.contains("B1"), "expected B1 in {err}");
    }

    // 2. Table holds the exact same values as separate runs.
    let gre = write_text(dir.path(), "gre_tab.seq", &nonselective_gre_seq(5e-3, 30e-3, 20.0));
    let tab = run_ok(&[
        "signal",
        &gre,
        "--input",
        &input_csv,
        "--tissue",
        "GM",
        "--b1",
        "0.6:1.0:0.4",
        "--b0",
        "-50:50:100",
    ]);
    let rows = tab["table"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for row in rows {
        let b1 = row["b1"].as_f64().unwrap().to_string();
        let b0 = row["b0_hz"].as_f64().unwrap().to_string();
        let one = run_ok(&[
            "signal", &gre, "--input", &input_csv, "--tissue", "GM", "--b1", &b1, "--b0", &b0,
        ]);
        assert_eq!(one["tissues"], row["tissues"]);
    }

    // 3. Summary says the same in much less JSON, warns on fixed spins, and refuses missing TrainLength.
    let full = run_ok(&[
        "signal",
        &seq_path,
        "--input",
        &input_csv,
        "--b1",
        "0.5:1:0.5",
        "--b0",
        "0:100:100",
        "--tissue",
        "GM,WM",
        "--cycles",
        "1",
    ]);
    let brief = run_ok(&[
        "signal",
        &seq_path,
        "--input",
        &input_csv,
        "--b1",
        "0.5:1:0.5",
        "--b0",
        "0:100:100",
        "--tissue",
        "GM,WM",
        "--cycles",
        "1",
        "--summary",
    ]);
    assert_eq!(brief["train_length"], 64);
    assert!(
        serde_json::to_string(&brief).unwrap().len()
            < serde_json::to_string(&full).unwrap().len() / 5
    );
    let warn_gre = write_text(
        dir.path(),
        "gre_sum.seq",
        &nonselective_gre_seq(5e-3, 30e-3, 20.0).replace(
            "VoxelSize 0.001 0.001 0.001\n",
            "VoxelSize 0.001 0.001 0.001\nTrainLength 1\nCenterEcho 0\n",
        ),
    );
    let warn_out = run_ok(&[
        "signal",
        &warn_gre,
        "--input",
        &input_csv,
        "--summary",
        "--spins",
        "1024",
        "--tissue",
        "GM",
    ]);
    assert!(warn_out["warnings"][0].as_str().unwrap().contains("nothing was checked"));
    assert!(warn_out["tissues"]["GM"]["widening"][0].is_null());

    let bare_text = base_seq
        .lines()
        .filter(|l| !l.starts_with("TrainLength ") && !l.starts_with("CenterEcho "))
        .map(|l| format!("{l}\n"))
        .collect::<String>();
    let bare = write_text(dir.path(), "bare.seq", &bare_text);
    assert!(
        run_cli(&["signal", &bare, "--input", &input_csv, "--tissue", "GM", "--cycles", "1"])
            .is_ok()
    );
    let err_sum = run_cli(&["signal", &bare, "--input", &input_csv, "--summary"]).unwrap_err();
    assert!(err_sum.message.contains("TrainLength"));

    // 4. Refinement succeeds; `--spins` + `--refine` refused.
    let ref_out = run_ok(&["signal", &gre, "--input", &input_csv, "--refine", "--tissue", "GM"]);
    assert_eq!(ref_out["tissues"]["GM"]["status"], "converged");
    assert!(ref_out["tissues"]["GM"]["difference_between_runs"].as_f64().unwrap() <= 0.01);
    assert!(
        run_cli(&["signal", &gre, "--input", &input_csv, "--spins", "1024", "--refine"]).is_err()
    );

    // 5. External Pulseq 1.4 overrides work across all 4 subcommands + 3 s CW off-resonance pulse works.
    let v14 = "\
[VERSION]\nmajor 1\nminor 4\nrevision 1\n\
[DEFINITIONS]\nRadiofrequencyRasterTime 1e-5\nGradientRasterTime 1e-5\nBlockDurationRaster 1e-5\n\
[BLOCKS]\n1 10 1 0 0 0 0 0\n2 10 0 0 0 0 1 0\n\
[RF]\n1 2500 1 2 3 0 0 0\n\
[ADC]\n1 1 10000 45 0 0\n\
[SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n0\nshape_id 3\nnum_samples 2\n0\n10\n";
    let v14_p = write_text(dir.path(), "ext_v14.seq", v14);
    assert!(
        run_cli(&["signal", &v14_p, "--t1-ms", "1000", "--t2-ms", "50", "--cycles", "1"]).is_err()
    );
    let comp_csv = root.join("data/compartments.csv").to_string_lossy().into_owned();
    for args in [
        vec![
            "signal",
            &v14_p,
            "--t1-ms",
            "1000",
            "--t2-ms",
            "50",
            "--cycles",
            "1",
            "--voxel-mm",
            "1",
            "--pulse-use",
            "excitation",
        ],
        vec![
            "compartment",
            &v14_p,
            "--input",
            &comp_csv,
            "--preset",
            "myelin_mt",
            "--cycles",
            "1",
            "--voxel-mm",
            "1,1,1",
            "--pulse-use",
            "1=excitation",
        ],
        vec!["acquisition", &v14_p, "--voxel-mm", "1", "--pulse-use", "excitation"],
        vec![
            "pdg",
            &v14_p,
            "--t1-ms",
            "1000",
            "--t2-ms",
            "50",
            "--cycles",
            "1",
            "--voxel-mm",
            "1",
            "--pulse-use",
            "excitation",
        ],
    ] {
        let out = run_ok(&args);
        assert!(out.get("given").is_some(), "missing `given` for {args:?}");
    }

    // 3-second CW off-resonance pulse (+4 kHz, 3 uT) in signal and compartment.
    let b1_hz = 3e-6 * GAMMA_HZ_PER_T;
    let cw_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nVoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n1 300000 1 0 0 0 0 0\n2 200 0 0 0 1 0 0\n3 10 2 0 0 0 0 0\n4 10 0 0 0 0 1 0\n\
         [RF]\n1 {b1_hz:.6} 1 0 2 1500000 0 0 0 4000 0 s\n2 2500 1 0 3 50 0 0 0 0 0 e\n\
         [TRAP]\n1 2222222.222 200 1600 200 0\n\
         [ADC]\n1 1 10000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n300000\nshape_id 3\nnum_samples 2\n0\n10\n"
    );
    let cw_p = write_text(dir.path(), "cw3s.seq", &cw_text);
    let s1 = run_ok(&["signal", &cw_p, "--input", &input_csv, "--tissue", "WM", "--cycles", "1"]);
    let m1 = c_abs(cplx(&s1["tissues"]["WM"]["signal"][0]));
    assert!(0.1 < m1 && m1 < 0.9, "m1={m1}");
    let s2 = run_ok(&[
        "compartment",
        &cw_p,
        "--input",
        &comp_csv,
        "--preset",
        "myelin_mt",
        "--lineshape",
        "super-lorentz",
        "--cycles",
        "1",
    ]);
    let m2 = c_abs(cplx(&s2["total_signal"][0]));
    assert!(0.05 < m2 && m2 < 0.95, "m2={m2}");
}

#[test]
fn migrated_signal_zero_crossing_centre_echo_and_partial_summary() {
    let dir = tempfile::tempdir().unwrap();
    let root = repo_root();
    let input_csv = root.join("data/brain_7t.csv").to_string_lossy().into_owned();
    let comp_csv = root.join("data/compartments.csv").to_string_lossy().into_owned();

    // 1. Gradients settle the centre of an image across signal and compartment.
    let base = passing_zero_seq(0.9);
    for (centre, count, ok) in
        [(32, 64, true), (31, 64, false), (0, 64, false), (0, 1, false), (8, 16, false)]
    {
        let mut txt = base.replace("CenterEcho 32", &format!("CenterEcho {centre}"));
        txt = txt.replace("TrainLength 64", &format!("TrainLength {count}"));
        let p = write_text(dir.path(), "centre.seq", &txt);
        for cmd in [
            vec!["signal", &p, "--input", &input_csv, "--tissue", "GM", "--cycles", "1"],
            vec!["compartment", &p, "--input", &comp_csv, "--preset", "myelin_mt", "--cycles", "1"],
        ] {
            let res = run_cli(&cmd);
            assert_eq!(res.is_ok(), ok, "centre={centre}, count={count}, cmd={:?}", cmd[0]);
            if !ok {
                let err = res.unwrap_err();
                assert!(
                    err.message.contains("centre of k-space"),
                    "centre={centre}, count={count}: {err}"
                );
            }
        }
    }

    // 2. Train without encoding has no centre.
    let no_enc = "\
[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
[DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
VoxelSize 0.001 0.001 0.001\nTrainLength 3\nCenterEcho 0\n\
[BLOCKS]\n\
1 100 1 0 0 0 0 0\n2 100 0 0 0 0 1 0\n3 200 0 0 0 1 0 0\n\
4 100 1 0 0 0 0 0\n5 100 0 0 0 0 1 0\n6 200 0 0 0 1 0 0\n\
7 100 1 0 0 0 0 0\n8 100 0 0 0 0 1 0\n9 200 0 0 0 1 0 0\n\
[RF]\n1 55.555556 1 0 2 500 0 0 0 0 0 e\n\
[TRAP]\n1 2222222.222 200 1600 200 0\n\
[ADC]\n1 1 10000 0 0 0 0 0 0\n\
[SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n1000\n";
    let no_enc_p = write_text(dir.path(), "no_enc.seq", no_enc);
    let err = run_cli(&["signal", &no_enc_p, "--input", &input_csv, "--tissue", "GM"]).unwrap_err();
    assert!(err.message.contains("same point in k-space"), "got: {err}");

    // 3. Tissue passing zero converges and matches dense reference, and memory cap handles partial summary.
    let gm_path = write_text(dir.path(), "zero_gm.seq", &passing_zero_seq(0.9));
    let gm_out = run_ok(&["signal", &gm_path, "--input", &input_csv, "--tissue", "GM"]);
    let gm_row = &gm_out["tissues"]["GM"];
    assert!(gm_row["spins"].as_u64().unwrap() <= 65536);
    assert!(gm_row["difference_between_runs"].as_f64().unwrap() <= 0.01);
    let sig: Vec<(f64, f64)> = gm_row["signal"].as_array().unwrap().iter().map(cplx).collect();
    assert!(sig.first().unwrap().0 < 0.0 && sig.last().unwrap().0 > 0.0);

    let dense =
        run_ok(&["signal", &gm_path, "--input", &input_csv, "--tissue", "GM", "--spins", "131072"]);
    let sure: Vec<(f64, f64)> =
        dense["tissues"]["GM"]["signal"].as_array().unwrap().iter().map(cplx).collect();
    let max_sure = sure.iter().copied().map(c_abs).fold(0.0_f64, f64::max);
    for (a, b) in sig.iter().zip(&sure) {
        let scale = c_abs(*b).max(0.1 * max_sure);
        assert!(c_abs(c_sub(*a, *b)) / scale < 0.02);
    }

    let csf_path = write_text(dir.path(), "zero_csf.seq", &passing_zero_seq(1.4));
    assert!(
        run_cli(&[
            "signal",
            &csf_path,
            "--input",
            &input_csv,
            "--max-memory-mb",
            "1",
            "--tissue",
            "CSF,WM"
        ])
        .is_err()
    );
    assert!(
        run_cli(&[
            "signal",
            &csf_path,
            "--input",
            &input_csv,
            "--max-memory-mb",
            "1",
            "--tissue",
            "CSF",
            "--summary"
        ])
        .is_err()
    );
    let partial = run_ok(&[
        "signal",
        &csf_path,
        "--input",
        &input_csv,
        "--max-memory-mb",
        "1",
        "--tissue",
        "CSF,WM",
        "--summary",
    ]);
    assert!(partial["tissues"]["CSF"].is_null());
    assert!(partial["tissues"]["WM"]["signal"].is_array());
    assert!(partial["warnings"][0].as_str().unwrap().starts_with("1 outcomes are null"));
}

// =========================================================================
// 2. Migrated from the Python tests
// =========================================================================

#[test]
fn migrated_preclinical_7t_hardware_screening_and_stejskal_tanner() {
    let dir = tempfile::tempdir().unwrap();
    let root = repo_root();
    let nova = root.join("data/coil_nova.json").to_string_lossy().into_owned();
    let pre_vol =
        root.join("data/hardware/coil_preclinical_7t_volume.json").to_string_lossy().into_owned();
    let pre_ex =
        root.join("data/hardware/coil_preclinical_7t_exvivo.json").to_string_lossy().into_owned();
    let bga12s = root.join("data/hardware/bruker_7t_bga12s_hp.json").to_string_lossy().into_owned();
    let bga20s = root.join("data/hardware/bruker_7t_bga20s.json").to_string_lossy().into_owned();
    let girf_pre =
        root.join("data/hardware/girf_preclinical_7t_assumed.json").to_string_lossy().into_owned();
    let rat_ex = root.join("data/rat_7t_exvivo.csv").to_string_lossy().into_owned();

    // 450 mT/m PGSE diffusion spin-echo: 90°, +450 mT/m (4 ms), 180°, +450 mT/m (4 ms), ADC.
    let g_diff_hz = 0.450 * GAMMA_HZ_PER_T;
    let dwi_text = format!(
        "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.0002 0.0002 0.0002\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 420 0 1 0 0 0 0\n3 220 0 0 0 0 0 0\n4 20 2 0 0 0 0 0\n5 220 0 0 0 0 0 0\n6 420 0 1 0 0 0 0\n7 10 0 0 0 0 1 0\n8 20000 0 0 0 0 0 0\n\
         [RF]\n1 2500 1 0 2 50 0 0 0 0 0 e\n2 2500 1 0 3 100 0 0 0 0 1.57079632679 r\n\
         [TRAP]\n1 {g_diff_hz:.6} 200 3800 200 0\n\
         [ADC]\n1 1 10000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\nshape_id 3\nnum_samples 2\n0\n200\n"
    );
    let dwi = write_text(dir.path(), "dwi_pgse.seq", &dwi_text);

    // Passes on BGA-12S HP + 72 mm volume coil and ex-vivo coil; rejected on human Nova and BGA-20S (300 mT/m).
    let (ok_12s, code_12s) = run_cli(&[
        "check",
        &dwi,
        "--coil",
        &pre_vol,
        "--gradients",
        &bga12s,
        "--concomitant",
        "--concomitant-radius-m",
        "0.015",
        "--concomitant-voxel-m",
        "0.0002",
    ])
    .unwrap();
    assert_eq!(code_12s, 0, "reasons: {}", ok_12s["report"]["reasons"]);
    assert_eq!(ok_12s["not_assessed"].as_array().unwrap().len(), 0);
    assert!(ok_12s["note"].as_str().unwrap().contains("preclinical"));
    assert!(ok_12s["report"].get("duty").is_some());

    let (_, code_ex) =
        run_cli(&["check", &dwi, "--coil", &pre_ex, "--gradients", &bga12s]).unwrap();
    assert_eq!(code_ex, 0);
    assert_eq!(run_cli(&["check", &dwi, "--coil", &nova]).unwrap().1, 2);
    assert_eq!(run_cli(&["check", &dwi, "--coil", &pre_vol, "--gradients", &bga20s]).unwrap().1, 2);

    // Concomitant peak frequency scales as (r_rat / r_human)^2; negative radius refused.
    let (c_human, _) =
        run_cli(&["check", &dwi, "--coil", &pre_vol, "--gradients", &bga12s, "--concomitant"])
            .unwrap();
    let ratio = ok_12s["report"]["concomitant"]["peak_freq_hz"].as_f64().unwrap()
        / c_human["report"]["concomitant"]["peak_freq_hz"].as_f64().unwrap();
    assert!((ratio - (0.015_f64 / 0.08).powi(2)).abs() < 1e-9);
    assert!(
        run_cli(&[
            "check",
            &dwi,
            "--coil",
            &pre_vol,
            "--gradients",
            &bga12s,
            "--concomitant",
            "--concomitant-radius-m",
            "-0.01",
        ])
        .is_err()
    );

    // Ex-vivo GRE T2* with preclinical GIRF gives GM > WM > 0.
    let gre = write_text(dir.path(), "gre_pre.seq", &nonselective_gre_seq(6e-3, 30e-3, 20.0));
    let s_gre = run_ok(&[
        "signal",
        &gre,
        "--input",
        &rat_ex,
        "--tissue",
        "GM,WM,DGM",
        "--gradient-model",
        &girf_pre,
    ]);
    assert!(
        c_abs(cplx(&s_gre["tissues"]["GM"]["signal"][0]))
            > c_abs(cplx(&s_gre["tissues"]["WM"]["signal"][0]))
    );

    // Exact Stejskal-Tanner cross-check: `vlab acquisition` b-value vs `vlab signal --diffusion-um2-ms`.
    let acq = run_ok(&["acquisition", &dwi]);
    let b_mat = acq["lines"][0]["b_s_per_m2"].as_array().unwrap();
    let b_mm2 =
        (b_mat[0].as_f64().unwrap() + b_mat[1].as_f64().unwrap() + b_mat[2].as_f64().unwrap())
            * 1e-6;
    assert!(1000.0 < b_mm2 && b_mm2 < 3500.0, "b={b_mm2}");
    let d_um2_ms = 0.7_f64;
    let s0 = run_ok(&["signal", &dwi, "--t1-ms", "1750", "--t2-ms", "42", "--cycles", "1"]);
    let sd = run_ok(&[
        "signal",
        &dwi,
        "--t1-ms",
        "1750",
        "--t2-ms",
        "42",
        "--cycles",
        "1",
        "--diffusion-um2-ms",
        "0.7",
    ]);
    let got_ratio = c_abs(cplx(&sd["tissues"]["custom"]["signal"][0]))
        / c_abs(cplx(&s0["tissues"]["custom"]["signal"][0]));
    let expected = (-b_mm2 * d_um2_ms * 1e-3).exp();
    assert!((got_ratio / expected - 1.0).abs() < 0.05, "got {got_ratio} vs {expected}");
}

// =========================================================================
// 3. Migrated from the Python tests
// =========================================================================

#[test]
fn migrated_cli_nonlinear_pdg_motion_and_fat_presets() {
    let dir = tempfile::tempdir().unwrap();
    let root = repo_root();
    let input_csv = root.join("data/brain_7t.csv").to_string_lossy().into_owned();
    let nonlinear = root
        .join("data/hardware/head_insert_nonlinear_assumed.json")
        .to_string_lossy()
        .into_owned();
    let girf = root.join("data/hardware/girf_7t_assumed.json").to_string_lossy().into_owned();

    // 1. Nonlinear acquisition, trajectory (differs at (80,0,50) mm, identical at origin), and signal.
    let bip = write_text(dir.path(), "bipolar.seq", &bipolar_flow_seq(5e5, 4000));
    let acq = run_ok(&["acquisition", &bip, "--field-model", &nonlinear, "--at", "80,0,50"]);
    let disp = acq["nonlinear"]["displacement_mm"].as_array().unwrap();
    let disp_norm = disp.iter().map(|v| v.as_f64().unwrap().powi(2)).sum::<f64>().sqrt();
    assert!(disp_norm > 0.5);

    let spir = write_text(dir.path(), "spiral.seq", &spiral_seq(128, 40.0, 1.5));
    let req_off = write_json(
        dir.path(),
        "req_off.json",
        &json!({
            "xyz_m": [[0.08, 0.0, 0.05]], "receive": [[[1.0, 0.0]]],
            "b0_hz": [0.0], "r2star_per_s": [0.0], "image": [[1.0, 0.0]]
        }),
    );
    let req_org = write_json(
        dir.path(),
        "req_org.json",
        &json!({
            "xyz_m": [[0.0, 0.0, 0.0]], "receive": [[[1.0, 0.0]]],
            "b0_hz": [0.0], "r2star_per_s": [0.0], "image": [[1.0, 0.0]]
        }),
    );
    let t_lin = run_ok(&["trajectory", &req_off, "--sequence", &spir]);
    let t_nl = run_ok(&["trajectory", &req_off, "--sequence", &spir, "--field-model", &nonlinear]);
    let max_diff = t_lin["samples"]
        .as_array()
        .unwrap()
        .iter()
        .zip(t_nl["samples"].as_array().unwrap())
        .map(|(a, b)| c_abs(c_sub(cplx(&a[0]), cplx(&b[0]))))
        .fold(0.0_f64, f64::max);
    assert!(max_diff > 0.1);
    let o_lin = run_ok(&["trajectory", &req_org, "--sequence", &spir]);
    let o_nl = run_ok(&["trajectory", &req_org, "--sequence", &spir, "--field-model", &nonlinear]);
    for (a, b) in
        o_lin["samples"].as_array().unwrap().iter().zip(o_nl["samples"].as_array().unwrap())
    {
        assert!(c_abs(c_sub(cplx(&a[0]), cplx(&b[0]))) < 1e-10);
    }
    let sig_nl = run_ok(&[
        "signal",
        &bip,
        "--t1-ms",
        "1000",
        "--t2-ms",
        "80",
        "--cycles",
        "1",
        "--at",
        "80,0,50",
        "--field-model",
        &nonlinear,
    ]);
    assert_eq!(sig_nl["places"][0]["signal"].as_array().unwrap().len(), 1);

    // 2. PDG matches `vlab signal` and accepts `--gradient-model`.
    let gre = write_text(dir.path(), "gre.seq", &nonselective_gre_seq(5e-3, 25e-3, 15.0));
    let pdg_out = run_ok(&[
        "pdg", &gre, "--input", &input_csv, "--tissue", "WM", "--b0", "15", "--cycles", "30",
    ]);
    let sig_out = run_ok(&[
        "signal", &gre, "--input", &input_csv, "--tissue", "WM", "--b0", "15", "--cycles", "30",
        "--spins", "2048",
    ]);
    let wm_pdg = &pdg_out["tissues"]["WM"];
    assert_eq!(wm_pdg["within_tolerance"], true);
    assert_eq!(wm_pdg["converged"], true);
    assert!(
        c_abs(c_sub(cplx(&wm_pdg["signal"][0]), cplx(&sig_out["tissues"]["WM"]["signal"][0])))
            < 3e-3
    );
    let pdg_g = run_ok(&[
        "pdg",
        &gre,
        "--input",
        &input_csv,
        "--tissue",
        "GM",
        "--cycles",
        "10",
        "--gradient-model",
        &girf,
    ]);
    assert_eq!(pdg_g["tissues"]["GM"]["within_tolerance"], true);

    // 3. Shear wave moves each place as expected by `vlab mre meg`; linear motion matches `--velocity`.
    let (f, k, phase, size) = (60.0_f64, 300.0_f64, 0.4_f64, 4e-6_f64);
    let wave_f = write_json(
        dir.path(),
        "wave.json",
        &json!({
            "kind": "shear_wave", "amplitude_m": [size, 0.0, 0.0], "freq_hz": f,
            "phase_rad": phase, "wavevector_rad_m": [0.0, k, 0.0], "attenuation_per_m": 20.0
        }),
    );
    let still_f = write_json(dir.path(), "still.json", &json!({"kind": "static"}));
    let moving = run_ok(&[
        "signal", &bip, "--t1-ms", "1000", "--t2-ms", "100", "--cycles", "1", "--at", "0,0,0",
        "--at", "0,4,0", "--at", "0,20,0", "--motion", &wave_f,
    ]);
    let still = run_ok(&[
        "signal", &bip, "--t1-ms", "1000", "--t2-ms", "100", "--cycles", "1", "--at", "0,0,0",
        "--at", "0,4,0", "--at", "0,20,0", "--motion", &still_f,
    ]);
    let meg = run_ok(&["mre", "meg", &bip, "--axis", "x", "--freq-hz", "60"]);
    let xi = cplx(&meg["encoding_eff_rad_per_m"]);
    assert!(c_abs(xi) * size > 0.05);
    for (i, y) in [0.0_f64, 4e-3, 20e-3].into_iter().enumerate() {
        let a = cplx(&moving["places"][i]["signal"][0]);
        let b = cplx(&still["places"][i]["signal"][0]);
        let mag_u = size * (-20.0 * y).exp();
        let ang_u = phase - k * y;
        let expected = xi.0 * (mag_u * ang_u.cos()) - xi.1 * (mag_u * ang_u.sin());
        assert!((c_angle_ratio(a, b) - expected).abs() < 2e-3 * c_abs(xi) * size);
    }

    let lin_f = write_json(
        dir.path(),
        "lin.json",
        &json!({"kind": "linear", "velocity_m_s": [0.06, 0.0, 0.0]}),
    );
    let sm = run_ok(&[
        "signal", &bip, "--t1-ms", "1500", "--t2-ms", "100", "--cycles", "1", "--spins", "64",
        "--motion", &lin_f,
    ]);
    let sv = run_ok(&[
        "signal",
        &bip,
        "--t1-ms",
        "1500",
        "--t2-ms",
        "100",
        "--cycles",
        "1",
        "--spins",
        "64",
        "--velocity",
        "0.06,0,0",
    ]);
    assert!(
        c_abs(c_sub(
            cplx(&sm["tissues"]["custom"]["signal"][0]),
            cplx(&sv["tissues"]["custom"]["signal"][0])
        )) < 2e-4
    );

    // 4. Multi-peak fat presets differ strongly between 7T and 3T at TE = 1 ms.
    let comp_csv = root.join("data/compartments.csv").to_string_lossy().into_owned();
    let gre_fat = write_text(dir.path(), "gre_fat.seq", &nonselective_gre_seq(1e-3, 20e-3, 30.0));
    let f7 = run_ok(&[
        "compartment",
        &gre_fat,
        "--input",
        &comp_csv,
        "--preset",
        "fat_6peak",
        "--field",
        "7.0",
        "--cycles",
        "1",
    ]);
    let f3 = run_ok(&[
        "compartment",
        &gre_fat,
        "--input",
        &comp_csv,
        "--preset",
        "fat_6peak",
        "--field",
        "3.0",
        "--cycles",
        "1",
    ]);
    assert!(c_abs(c_sub(cplx(&f7["total_signal"][0]), cplx(&f3["total_signal"][0]))) > 0.1);
    let wf = run_ok(&[
        "compartment",
        &gre_fat,
        "--input",
        &comp_csv,
        "--preset",
        "water_fat",
        "--field",
        "7.0",
        "--target-scale",
        "2.5",
        "--cycles",
        "1",
    ]);
    assert_eq!(wf["total_signal"].as_array().unwrap().len(), 1);
}

#[test]
fn migrated_cli_ptx_autodiff_with_vop_sar() {
    let dir = tempfile::tempdir().unwrap();
    let input_csv = repo_root().join("data/brain_7t.csv").to_string_lossy().into_owned();

    // 8-channel pTx autodiff CLI (`grad --check-grad` + `optimize --out-pulse`) with VOP SAR.
    let diag = |scale: f64| -> Vec<Vec<[f64; 2]>> {
        (0..8)
            .map(|r| (0..8).map(|c| if r == c { [scale, 0.0] } else { [0.0, 0.0] }).collect())
            .collect()
    };
    let mut voxels = Vec::new();
    for ix in [-0.04_f64, 0.0, 0.04] {
        for iy in [-0.04_f64, 0.04] {
            let sens: Vec<[f64; 2]> = (0..8)
                .map(|c| {
                    let phi = 2.0 * PI * c as f64 / 8.0;
                    let amp = 10.0 / (0.5 + (ix - 0.08 * phi.cos()).hypot(iy - 0.08 * phi.sin()));
                    let ph = phi + 12.0 * (ix * phi.cos() + iy * phi.sin());
                    [amp * ph.cos(), amp * ph.sin()]
                })
                .collect();
            voxels.push(json!({"xyz_m": [ix, iy, 0.0], "b0_hz": 30.0 * ix / 0.04, "hz_per_volt": sens, "target_flip_deg": 30.0}));
        }
    }
    let init_v: Vec<Vec<[f64; 2]>> =
        vec![(0..8).map(|c| [12.0 * (c as f64).cos(), 12.0 * (c as f64).sin()]).collect(); 8];
    let ptx_path = write_json(
        dir.path(),
        "ptx_spec.json",
        &json!({
            "mode": "ptx", "tissue": "WM", "lineshape": "super-lorentz", "channels": 8, "dt_us": 100.0,
            "initial_volts": init_v, "voxels": voxels, "objective": "magnitude-flip",
            "penalties": {
                "rf_power_weight": 1e-5, "smoothness_weight": 1e-4, "head_sar_weight": 1.0,
                "head_sar_limit_w_per_kg": 0.02, "vop_sar_weight": 1.0, "local_sar_limit_w_per_kg": 0.1,
                "duty_tr_s": 0.02, "max_channel_volts": 60.0
            },
            "vops": {"name": "8ch", "source": "t", "channels": 8, "safety_factor": 1.4, "q_head": diag(0.002), "vops": [diag(0.01), diag(0.012)]},
            "optimizer": {"method": "lbfgs-b", "max_iters": 40}
        }),
    );
    let g_ptx = run_ok(&["grad", &ptx_path, "--input", &input_csv, "--check-grad"]);
    assert!(g_ptx["grad_check"]["max_rel_err"].as_f64().unwrap() < 1e-7);
    let out_p = dir.path().join("ptx_opt.json").to_string_lossy().into_owned();
    let o_ptx = run_ok(&["optimize", &ptx_path, "--input", &input_csv, "--out-pulse", &out_p]);
    assert!(o_ptx["final_loss"].as_f64().unwrap() < 0.2 * o_ptx["initial_loss"].as_f64().unwrap());
    assert!(o_ptx["sar"]["peak_channel_volts"].as_f64().unwrap() <= 60.0 + 1e-6);
}

#[test]
fn migrated_cli_image_guards_and_warnings() {
    let dir = tempfile::tempdir().unwrap();
    let input_csv = repo_root().join("data/brain_7t.csv").to_string_lossy().into_owned();

    // `vlab image` guards, warnings, and Cartesian 16x16 GRE (1-pool & 2-pool MT).
    let spir = write_text(dir.path(), "spir_img.seq", &spiral_seq(128, 40.0, 1.5));
    let missing = dir.path().join("missing.csv").to_string_lossy().into_owned();
    for (extra, needle) in [
        (vec!["--phantom", "brain", "--input", &missing], "missing.csv"),
        (vec!["--coils", "0"], "--coils"),
        (vec!["--fields-7t"], "--fields-7t"),
    ] {
        let mut args = vec!["image", &spir, "--size", "8,8", "--recon", "none"];
        args.extend(extra);
        let err = run_cli(&args).unwrap_err();
        assert!(err.message.contains(needle), "expected {needle} in {err}");
    }
    let warn_img = run_ok(&[
        "image",
        &spir,
        "--input",
        &input_csv,
        "--size",
        "8,8",
        "--recon",
        "none",
        "--phantom",
        "brain",
        "--one-pool",
    ]);
    assert!(
        warn_img["result"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap().contains("T2*"))
    );
    let warn_y = run_ok(&[
        "image",
        &spir,
        "--input",
        &input_csv,
        "--size",
        "8,8",
        "--recon",
        "none",
        "--phantom",
        "brain",
        "--one-pool",
        "--sub-voxels",
        "4,1,1",
    ]);
    assert_eq!(
        warn_y["result"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w.as_str().unwrap().contains("along y"))
            .count(),
        1
    );
    let clean_img = run_ok(&[
        "image",
        &spir,
        "--input",
        &input_csv,
        "--size",
        "8,8",
        "--recon",
        "none",
        "--phantom",
        "brain",
        "--one-pool",
        "--sub-voxels",
        "8,8,8",
    ]);
    assert!(clean_img["result"].get("warnings").is_none());
}

#[test]
fn migrated_cli_mrs_overrides_warnings_and_conflicts() {
    let dir = tempfile::tempdir().unwrap();

    // `vlab mrs` options, overrides, warnings (missing T2, FID truncation, aliasing) and 7 conflict guards.
    let sys1 = json!({"name": "one", "shifts_ppm": [4.7]});
    let mrs_spec = write_json(
        dir.path(),
        "mrs.json",
        &json!({"system": sys1, "settings": {"field_t": 3.0, "samples": 32}}),
    );
    let m1 = run_ok(&["mrs", "--spec", &mrs_spec]);
    assert_eq!(m1["result"]["field_t"], 3.0);
    assert!(m1["warnings"][0].as_str().unwrap().contains("no T2 known"));
    let m2 = run_ok(&["mrs", "--spec", &mrs_spec, "--field", "7", "--no-t2"]);
    assert_eq!(m2["result"]["field_t"], 7.0);
    assert!(m2["warnings"][0].as_str().unwrap().contains("FID truncation"));
    let m3 = run_ok(&["mrs", "--spec", &mrs_spec, "--no-t2", "--line-broadening-hz", "130"]);
    assert_eq!(m3["warnings"].as_array().unwrap().len(), 0);
    let naa = run_ok(&["mrs", "--metabolite", "naa", "--sequence", "spin-echo", "--te-ms", "68"]);
    assert!(
        (naa["result"]["echo_signal"][0].as_f64().unwrap().abs() - 3.0 * (-68.0_f64 / 132.0).exp())
            .abs()
            < 1e-8
    );
    let no_alias = run_ok(&["mrs", "--metabolite", "naa", "--bandwidth-hz", "1700"]);
    assert_eq!(no_alias["warnings"].as_array().unwrap().len(), 0);
    let alias = run_ok(&["mrs", "--metabolite", "naa", "--bandwidth-hz", "1200"]);
    assert!(
        alias["warnings"][0]
            .as_str()
            .unwrap()
            .starts_with("spectral aliasing: 1 active transitions")
    );
    let with_seq = write_json(
        dir.path(),
        "mrs_seq.json",
        &json!({"system": sys1, "sequence": {"kind": "spin-echo", "te_s": 0.03}}),
    );
    let misspelt = write_json(
        dir.path(),
        "mrs_bad.json",
        &json!({"system": {"name": "one", "shifts_ppm": [4.7], "t2_ms": 80}}),
    );
    for bad in [
        vec!["mrs", "--spec", &mrs_spec, "--metabolite", "naa"],
        vec!["mrs", "--spec", &with_seq, "--sequence", "press"],
        vec!["mrs", "--spec", &with_seq, "--te-ms", "30"],
        vec!["mrs", "--spec", &misspelt],
        vec!["mrs", "--metabolite", "naa", "--te-ms", "30"],
        vec!["mrs", "--metabolite", "naa", "--sequence", "press", "--edit-on-ppm", "1.9"],
        vec!["mrs", "--metabolite", "naa", "--t2-ms", "80", "--no-t2"],
    ] {
        assert!(run_cli(&bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn migrated_cli_weak_refocusing_warns_and_bloch_gives_its_signal() {
    let dir = tempfile::tempdir().unwrap();

    // `vlab mc-diffusion` weak refocusing warning vs `--bloch` sin^2(60)=0.75.
    let crusher_hz = 8000.0 / 3.8e-3;
    let rf90 = 90.0 / 360.0 / 1e-4;
    let rf120 = 120.0 / 360.0 / 1e-4;
    let echo120 = write_text(
        dir.path(),
        "echo120.seq",
        &format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\nVoxelSize 0.001 0.001 0.001\n\
         [BLOCKS]\n1 10 1 0 0 0 0 0\n2 400 0 1 0 0 0 0\n3 10 2 0 0 0 0 0\n4 400 0 1 0 0 0 0\n5 10 0 0 0 0 1 0\n\
         [RF]\n1 {rf90:.6} 1 0 2 50 0 0 0 0 0 e\n2 {rf120:.6} 1 0 2 50 0 0 0 0 0 r\n\
         [TRAP]\n1 {crusher_hz:.6} 200 3600 200 0\n\
         [ADC]\n1 1 10000 0 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n100\n"
        ),
    );
    let mc_free = write_json(
        dir.path(),
        "mc_free.json",
        &json!({"substrate": {"kind": "free", "diffusivity_m2_s": 0.0}}),
    );
    let mc_warn = run_ok(&[
        "mc-diffusion",
        &mc_free,
        "--seq-file",
        &echo120,
        "--walkers",
        "2000",
        "--dt-us",
        "50",
    ]);
    assert!(mc_warn["warnings"][0].as_str().unwrap().contains("120 degrees"));
    let mc_bloch = run_ok(&[
        "mc-diffusion",
        &mc_free,
        "--seq-file",
        &echo120,
        "--walkers",
        "2000",
        "--dt-us",
        "50",
        "--bloch",
    ]);
    assert!(
        (mc_bloch["result"]["readouts"][0]["magnitude"].as_f64().unwrap() - 0.75).abs() < 0.008
    );
}

#[test]
fn migrated_cli_narrow_spaces_ask_for_a_shorter_step() {
    let dir = tempfile::tempdir().unwrap();

    // Narrow-passage dt advice matches analytical formula and is invariant under 3x3 lattice tiling.
    let (radius, spacing, water) = (1e-6_f64, 2.4e-6_f64, 2e-9_f64);
    let expected_advised = 0.1 * radius * (spacing - 2.0 * radius) / (2.0 * water);
    let run_cyl = |step: f64, box_n: usize| {
        let mut cyls = Vec::new();
        for i in 0..box_n {
            for j in 0..box_n {
                cyls.push(
                    json!({"center": [i as f64 * spacing, j as f64 * spacing], "radius_m": radius}),
                );
            }
        }
        let sp = write_json(
            dir.path(),
            "cyl.json",
            &json!({
                "substrate": {
                    "kind": "cylinders", "cylinders": cyls, "axis": [0, 0, 1],
                    "intra_diffusivity_m2_s": water, "box_size_m": [box_n as f64 * spacing, box_n as f64 * spacing]
                },
                "schedule": {"kind": "pgse", "g_t_m": [0.38, 0.0, 0.0], "delta_s": 1e-3, "big_delta_s": 8e-3},
                "settings": {"walkers": 8000, "dt_s": step, "seed": 5}
            }),
        );
        run_ok(&["mc-diffusion", &sp])
    };
    let coarse = run_cyl(9e-5, 1);
    let narrow_msg = coarse["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|w| w.as_str().filter(|s| s.contains("narrow spaces")))
        .expect("narrow spaces warning");
    let advised: f64 = narrow_msg.rsplit(' ').next().unwrap().parse().unwrap();
    assert!((advised / expected_advised - 1.0).abs() < 1e-3);
    let fine = run_cyl(advised * 0.99, 1);
    assert!(fine["warnings"].as_array().is_none_or(Vec::is_empty));
    let tiled = run_cyl(9e-5, 3);
    let tiled_advised: f64 = tiled["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|w| w.as_str().filter(|s| s.contains("narrow spaces")))
        .unwrap()
        .rsplit(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(tiled_advised, advised);
}

#[test]
fn migrated_cli_b_value_does_not_depend_on_the_nucleus() {
    let dir = tempfile::tempdir().unwrap();

    // Nucleus invariance: Pulseq stores Hz/m so b-value and MEG encoding match across H1 and Na23.
    let bip_nuc = write_text(dir.path(), "bip_nuc.seq", &bipolar_flow_seq(2000.0 / 4.8e-3, 4600));
    let mut b_vals = Vec::new();
    let mut encs = Vec::new();
    for nuc in ["h1", "na23"] {
        let sp = write_json(
            dir.path(),
            &format!("{nuc}.json"),
            &json!({
                "substrate": {"kind": "free", "diffusivity_m2_s": 1e-9},
                "settings": {"nucleus": {"nucleus": nuc}, "walkers": 100, "dt_s": 1e-5, "seed": 1}
            }),
        );
        b_vals.push(
            run_ok(&["mc-diffusion", &sp, "--seq-file", &bip_nuc])["result"]["b_s_m2"]
                .as_f64()
                .unwrap(),
        );
        encs.push(
            run_ok(&["mre", "meg", &bip_nuc, "--axis", "x", "--freq-hz", "100", "--nucleus", nuc])
                ["encoding_eff_abs_rad_per_m"]
                .as_f64()
                .unwrap(),
        );
    }
    assert!(b_vals[0] > 1e5 && encs[0] > 1e3);
    assert!((b_vals[1] / b_vals[0] - 1.0).abs() < 1e-6);
    assert!((encs[1] / encs[0] - 1.0).abs() < 1e-6);
}
