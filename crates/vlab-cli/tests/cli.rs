//! Integration tests for the `vlab` CLI binary (`crates/vlab-cli`).
//! Kept in `vlab-cli` so library integration tests (`tests/it`) never depend on `clap` or
//! wait for linking the CLI binary.

use std::path::{Path, PathBuf};
use std::process::Command;
use vlab::{
    GAMMA_HZ_PER_T, Nucleus,
    compartment::ihmt::{Experiment as IhmtExperiment, Model as IhmtModel},
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/vlab-cli sits two levels below repo root")
        .to_path_buf()
}

fn vlab_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vlab"));
    cmd.current_dir(repo_root());
    cmd
}

#[test]
fn pulse_cli_reports_physical_ut_and_energy_for_x_nucleus() {
    let out = vlab_cmd()
        .args([
            "pulse",
            "hs6-pracht",
            "--peak-ut",
            "20",
            "--nucleus",
            "na23",
            "--b1",
            "1",
            "--b0",
            "0",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let peak_ut = j["peak_ut"].as_f64().unwrap();
    assert!((peak_ut - 20.0).abs() < 1e-6, "expected physical 20 uT, got {peak_ut}");
    assert_eq!(j["nucleus"], "na23");
}

#[test]
fn cli_check_accepts_3t_profiles_combined_gradients_pns_and_gradient_model() {
    let seq_text = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
[BLOCKS]
1 5000 1 1 0 0 0 0
[RF]
1 100 1 2 0 0 0 0
[TRAP]
1 425775 500 2000 500 0
[SHAPES]
shape_id 1
num_samples 10
1
0
0
7
shape_id 2
num_samples 10
0
0
8
";
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().join("vlab_m4_cli_check_3t.seq");
    std::fs::write(&tmp, seq_text).unwrap();
    let out = vlab_cmd()
        .args([
            "check",
            tmp.to_str().unwrap(),
            "--field",
            "3.0",
            "--coil",
            "data/hardware/coil_3t_head.json",
            "--gradients",
            "data/hardware/gradients_3t_clinical.json",
            "--pns",
            "data/hardware/pns_iec_7t_body.json",
            "--gradient-model",
            "data/hardware/girf_7t_assumed.json",
        ])
        .output()
        .expect("run vlab check");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "vlab check failed (code {:?}): stdout={stdout} stderr={stderr}",
        out.status.code()
    );
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(json["report"]["verdict"], "not_rejected", "unexpected verdict: {json}");
    assert!(json["report"].get("pns").is_some());
    assert!(json["report"].get("acoustic_bands").is_some());
    assert!(json.get("gradient_model").is_some());
}

#[test]
fn cli_check_and_signal_scale_by_x_nucleus() {
    let seq_text = "\
[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-5
VoxelSize 0.001 0.001 0.001
[BLOCKS]
1 100 1 0 0 0 0 0
2 10 0 0 0 0 1 0
3 5000 0 0 0 0 0 0
[RF]
1 250 1 2 0 500 0 2.0 0 0 0 e
[ADC]
1 1 10000 0 0 0 0 0 0
[SHAPES]
shape_id 1
num_samples 100
1
0
0
97
shape_id 2
num_samples 100
0
0
98
";
    let ratio = Nucleus::Na23.relative_to_h1().unwrap();
    let expected_na_hz = 2.0 * GAMMA_HZ_PER_T * 7.0 * 1e-6 * ratio;

    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().join("vlab_m6_nucleus_test.seq");
    std::fs::write(&tmp, seq_text).unwrap();

    let chk_h1 = vlab_cmd()
        .args([
            "check",
            tmp.to_str().unwrap(),
            "--coil",
            "data/hardware/coil_nova_local.json",
            "--nucleus",
            "h1",
        ])
        .output()
        .unwrap();
    let chk_na = vlab_cmd()
        .args([
            "check",
            tmp.to_str().unwrap(),
            "--coil",
            "data/hardware/coil_nova_local.json",
            "--nucleus",
            "na23",
        ])
        .output()
        .unwrap();
    assert!(
        chk_h1.status.success(),
        "H1 check failed: {}",
        String::from_utf8_lossy(&chk_h1.stdout)
    );
    assert_eq!(chk_na.status.code(), Some(2), "Na23 check should reject >20 uT peak B1+");

    let sig_na = vlab_cmd()
        .args([
            "signal",
            tmp.to_str().unwrap(),
            "--t1-ms",
            "50",
            "--t2-ms",
            "20",
            "--cycles",
            "1",
            "--b0",
            &format!("{expected_na_hz:.4}"),
            "--nucleus",
            "na23",
        ])
        .output()
        .unwrap();
    assert!(
        sig_na.status.success(),
        "signal na23 failed: {}",
        String::from_utf8_lossy(&sig_na.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&sig_na.stdout).unwrap();
    let pair = j["tissues"]["custom"]["signal"][0].as_array().expect("complex signal pair");
    let mag = pair[0].as_f64().unwrap().hypot(pair[1].as_f64().unwrap());
    assert!(mag > 0.95, "expected near-90 deg Na23 tip on resonance, got {mag} (json={j})");
}

#[test]
fn cli_ihmt_matches_library_experiment() {
    let dt = 25e-6;
    let n = 400;
    let f0 = 7000.0;
    let amp_hz_dual = 300.0 * std::f64::consts::SQRT_2;
    let mut mag = Vec::with_capacity(n);
    let mut ph = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64 + 0.5) * dt;
        let c = (std::f64::consts::TAU * f0 * t).cos();
        mag.push(c.abs());
        ph.push(if c >= 0.0 { 0.0 } else { 0.5 });
    }
    let fmt_shape = |id: usize, vals: &[f64]| -> String {
        let mut s = format!("shape_id {id}\nnum_samples {}\n", vals.len());
        for v in vals {
            s.push_str(&format!("{v:.8}\n"));
        }
        s
    };
    let seq_dual = format!(
        "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\
         [DEFINITIONS]\nBlockDurationRaster 1e-5\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 2.5e-5\n\
         [BLOCKS]\n1 1000 1 0 0 0 0 0\n\
         [RF]\n1 {amp_hz_dual:.6} 1 2 0 0 0 0\n\
         [SHAPES]\n{}{}",
        fmt_shape(1, &mag),
        fmt_shape(2, &ph),
    );
    let exp_dual = IhmtExperiment {
        model: IhmtModel {
            ratio: 0.2,
            delta: 0.65,
            water_r1: 1.0,
            bound_r1: 2.0,
            dipolar_r1: 100.0,
            exchange: 40.0,
            local_hz: 6000.0,
        },
        water_t2: 0.05,
        bound_t2: 12e-6,
        b0_hz: 0.0,
        steps: Vec::new(),
        spgr: false,
        dummy_cycles: None,
        gaussian: false,
        resolve_sidebands: false,
    }
    .with_pulseq_steps(&seq_dual, 7.0)
    .unwrap();
    let last_dual = exp_dual.run().unwrap().pop().unwrap();

    let dir = tempfile::tempdir().unwrap();
    let tmp_cfg = dir.path().join("vlab_m5_ihmt_cfg.json");
    let tmp_seq = dir.path().join("vlab_m5_ihmt_dual.seq");
    std::fs::write(
        &tmp_cfg,
        r#"{"model":{"ratio":0.2,"delta":0.65,"water_r1":1.0,"bound_r1":2.0,"dipolar_r1":100.0,"exchange":40.0,"local_hz":6000.0},"water_t2":0.05,"bound_t2":12e-6,"b0_hz":0.0}"#,
    )
    .unwrap();
    std::fs::write(&tmp_seq, &seq_dual).unwrap();
    let out = vlab_cmd()
        .args(["ihmt", tmp_cfg.to_str().unwrap(), "--seq", tmp_seq.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let cli_mz = json["states"][0][2].as_f64().unwrap();
    assert!((cli_mz - last_dual[2]).abs() < 1e-12);
}

#[test]
fn cli_exposes_cardiac_pns_bioheat_semi_laser_mm_and_mre_unwrap2d() {
    let dir = tempfile::tempdir().unwrap();
    let seq_path = dir.path().join("simple.seq");
    std::fs::write(
        &seq_path,
        "[VERSION]\nmajor 1\nminor 4\nrevision 0\n\
         [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
         [BLOCKS]\n1 1000 1 0 0 0 0 0\n\
         [RF]\n1 100 1 0 0 0 0 0\n\
         [SHAPES]\nshape_id 1\nnum_samples 200\n1\n0\n0\n197\n",
    )
    .unwrap();

    let coil_path = dir.path().join("coil.json");
    std::fs::write(
        &coil_path,
        r#"{"name":"test-coil","source":"test","sar_head_w_per_kg_per_ut2":3.0,"transmit_channels":1}"#,
    )
    .unwrap();

    // 1. check --cardiac-pns --bioheat-duration-min
    let chk = vlab_cmd()
        .args([
            "check",
            seq_path.to_str().unwrap(),
            "--coil",
            coil_path.to_str().unwrap(),
            "--cardiac-pns",
            "--bioheat-duration-min",
            "6",
        ])
        .output()
        .unwrap();
    assert!(
        matches!(chk.status.code(), Some(0 | 2 | 3)),
        "code={:?} stderr={}",
        chk.status.code(),
        String::from_utf8_lossy(&chk.stderr)
    );
    let cj: serde_json::Value = serde_json::from_slice(&chk.stdout).unwrap();
    assert!(cj["cardiac_pns"]["peak_percent"].is_f64());
    assert!(cj["pennes_bioheat"]["peak_temp_rise_c"].as_f64().unwrap() > 0.0);

    // 2. mrs --sequence semi-laser --mm-baseline --gaussian-hz 3.0
    let mrs = vlab_cmd()
        .args([
            "mrs",
            "--metabolite",
            "naa",
            "--sequence",
            "semi-laser",
            "--te-ms",
            "30",
            "--samples",
            "128",
            "--mm-baseline",
            "--gaussian-hz",
            "3.0",
        ])
        .output()
        .unwrap();
    assert!(mrs.status.success(), "stderr={}", String::from_utf8_lossy(&mrs.stderr));
    let mj: serde_json::Value = serde_json::from_slice(&mrs.stdout).unwrap();
    assert_eq!(mj["result"]["fid"].as_array().unwrap().len(), 128);

    // 3. mre unwrap2d
    let unw_path = dir.path().join("wrapped.json");
    let wrapped: Vec<f64> = (0..16)
        .map(|i| {
            let x = (i % 4) as f64;
            let raw = 2.0 * x;
            ((raw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)) - std::f64::consts::PI
        })
        .collect();
    std::fs::write(
        &unw_path,
        serde_json::json!({"nx": 4, "ny": 4, "wrapped_rad": wrapped}).to_string(),
    )
    .unwrap();
    let mre = vlab_cmd().args(["mre", "unwrap2d", unw_path.to_str().unwrap()]).output().unwrap();
    assert!(mre.status.success(), "stderr={}", String::from_utf8_lossy(&mre.stderr));
    let uj: serde_json::Value = serde_json::from_slice(&mre.stdout).unwrap();
    let arr = uj["unwrapped_rad"].as_array().unwrap();
    assert_eq!(arr.len(), 16);
    let step = arr[1].as_f64().unwrap() - arr[0].as_f64().unwrap();
    assert!((step - 2.0).abs() < 1e-6, "expected unwrapped step ~2.0 rad, got {step}");
}

/// A slice-selective pulse whose rephased centre of k-space lies at the readout.
const SELECTIVE: &str = "\
[VERSION]
major 1
minor 4
revision 0
[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
VoxelSize 0.001 0.001 0.002
[BLOCKS]
1 300 1 0 0 1 0 0
2 175 0 0 0 2 0 0
3 100 0 0 0 0 1 0
[RF]
1 2500 1 2 0 1450 0 0
[TRAP]
1 425775 500 2000 500 0
2 -425775 500 750 500 0
[ADC]
1 4 100000 0 0 0
[SHAPES]
shape_id 1
num_samples 100
1
0
0
97
shape_id 2
num_samples 100
0
0
98
";

#[test]
fn a_late_pulse_leaves_its_phase_error_in_the_signal() {
    let dir = tempfile::tempdir().unwrap();
    let run = |text: &str, args: &[&str]| {
        let path = dir.path().join("late.seq");
        std::fs::write(&path, text).unwrap();
        let out = vlab_cmd()
            .arg("signal")
            .arg(&path)
            .args(["--t1-ms", "1500", "--t2-ms", "50", "--pulse-use", "excitation"])
            .args(args)
            .output()
            .unwrap();
        let note = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{note}");
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let s = &v["tissues"]["custom"]["signal"][0];
        (s[0].as_f64().unwrap().hypot(s[1].as_f64().unwrap()), note)
    };
    let (ideal, _) = run(SELECTIVE, &[]);
    let (late, note) = run(SELECTIVE, &["--rf-grad-delay-us", "5"]);
    // By the file the readout sits at the centre of k-space, so the receiver has nothing to undo.
    let (heard, _) = run(SELECTIVE, &["--rf-grad-delay-us", "5", "--raw"]);
    assert!((late - heard).abs() < 1e-12 * heard, "{late} against {heard}");
    // The receiver used to follow the late pulse, and found 0.018369.
    assert!((late - 0.018426).abs() < 1e-6 && late - ideal > 5e-5, "{late}, {ideal}");
    assert!(!note.contains("--rf-grad-delay-us"), "{note}");
    // Without a gradient during the pulse there is no such error, and the command says so.
    let hard = SELECTIVE.replace("300 1 0 0 1 0 0", "300 1 0 0 0 0 0");
    assert!(run(&hard, &["--rf-grad-delay-us", "5", "--raw"]).1.contains("changes at most"));
}

#[path = "cli/options.rs"]
mod options;
