//! Every option of a command changes the outcome, or the command refuses it. The list of options
//! comes from the program itself, so a new option without a line here fails.

use super::{SELECTIVE, vlab_cmd};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

/// What an option does. The arguments come after the ones that every line of the command shares.
enum Does {
    /// The first answers, and the second answers something else.
    Change(&'static str, &'static str),
    /// The first is refused, the second answers.
    Allow(&'static str, &'static str),
    /// Refused, with these words.
    Refuse(&'static str, &'static str),
    /// Where else it is tested, or why there is nothing to compare.
    Elsewhere(&'static str),
}
use Does::*;

/// The settings that an outcome merely repeats: these may not count as an effect.
const LABELS: [&str; 14] = [
    "given",
    "rf_chain",
    "lineshape",
    "t2b_us",
    "bound_offset_ppm",
    "nucleus",
    "lab_frame",
    "sequence_notes",
    "gradient_model",
    "motion",
    "field_model",
    "concomitant",
    "input_sha256",
    "gradient_system",
];

fn run(folder: &Path, command: &str, args: &str) -> Result<Value, String> {
    let folder = folder.to_str().unwrap();
    let out = vlab_cmd()
        .arg(command)
        .args(args.split_whitespace().map(|a| a.replace("{d}", folder)))
        .env_remove("VLAB_RANK")
        .output()
        .unwrap();
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let mut value: Value = serde_json::from_slice(&out.stdout).unwrap();
    for label in LABELS {
        value.as_object_mut().unwrap().remove(label);
    }
    Ok(value)
}

fn options(command: &str) -> BTreeSet<String> {
    let out = vlab_cmd().arg("options").output().unwrap();
    let all: Value = serde_json::from_slice(&out.stdout).unwrap();
    let own = all["commands"][command].as_array().unwrap();
    own.iter().filter_map(|a| Some(a["option"].as_str()?.to_string())).collect()
}

fn every_option_counts(folder: &Path, command: &str, shared: &str, lines: &[(&str, Does)]) {
    let named: BTreeSet<String> = lines.iter().map(|(o, _)| o.to_string()).collect();
    assert_eq!(options(command), named, "the options of {command} and the lines of this test");
    let ask = |args: &str| run(folder, command, &format!("{shared} {args}"));
    let mut wrong = vec![];
    for (option, does) in lines {
        let last = match does {
            Change(_, b) | Allow(_, b) | Refuse(b, _) => b,
            Elsewhere(why) => {
                assert!(!why.is_empty());
                continue;
            }
        };
        assert!(last.contains(option), "{command} {option}: not among '{last}'");
        let verdict = match does {
            Change(a, b) => match (ask(a), ask(b)) {
                (Ok(a), Ok(b)) if a != b => None,
                (Ok(_), Ok(_)) => Some("no effect".into()),
                (Err(e), _) | (_, Err(e)) => Some(e),
            },
            Allow(a, b) => match (ask(a), ask(b)) {
                (Err(_), Ok(_)) => None,
                (Ok(_), _) => Some("also works without".into()),
                (_, Err(e)) => Some(e),
            },
            Refuse(a, why) => match ask(a) {
                Err(e) if e.contains(why) => None,
                Err(e) => Some(format!("refused for another reason: {e}")),
                Ok(_) => Some("accepted".into()),
            },
            Elsewhere(_) => None,
        };
        wrong.extend(verdict.map(|v| format!("{command} {last}: {v}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn write(folder: &Path, name: &str, value: Value) {
    fs::write(folder.join(name), value.to_string()).unwrap();
}

/// The file of [`SELECTIVE`] with every kind of thing that an option acts upon.
fn sequences(folder: &Path) {
    let used = SELECTIVE.replace("1450 0 0\n", "1450 0 0 e\n").replace("minor 4", "minor 5");
    let used = used.replace("1 2500 1 2 0 1450", "1 2500 1 2 0 50 1450 0 0");
    let used = used.replace("1 4 100000 0 0 0", "1 4 100000 0 0 0 0 0 0");
    fs::write(folder.join("bare.seq"), SELECTIVE).unwrap();
    // A readout along x with its centre of k-space in the middle.
    let read = used
        .replace("2 175 0 0 0 2 0 0", "2 175 0 4 0 2 0 0")
        .replace("3 100 0 0 0 0 1 0", "3 300 0 3 0 0 1 0")
        .replace(
            "[ADC]\n1 4 100000 0",
            "3 40000 500 2000 500 0\n4 -40000 500 750 500 0\n[ADC]\n1 8 200000 700",
        );
    // The same without its first half: over two cycles the outcome depends on the places of the spins.
    let unsettled = read.replace("2 175 0 4 0 2 0 0", "2 175 0 0 0 2 0 0");
    // A pulse without a gradient.
    let hard = read.replace("1 300 1 0 0 1 0 0", "1 300 1 0 0 0 0 0");
    let hard = hard.replace("2 175 0 4 0 2 0 0", "2 175 0 4 0 0 0 0");
    // And one that dephases along z too, for the fields that go with both gradients.
    let tilted = hard.replace("2 175 0 4 0 0 0 0", "2 175 0 4 0 2 0 0");
    // The pulse selects more than the eight voxels that the file names.
    let span = used.replace("[BLOCKS]", "VoxelSpan 1 1 8\n[BLOCKS]");
    let train = read.replace("[BLOCKS]", "TrainLength 1\nCenterEcho 0\n[BLOCKS]");
    let ppm = hard.replace("1450 0 0 0 0 e", "1450 -1 0 0 0 e");
    let signature = "\n[SIGNATURE]\nType md5\nHash 00000000000000000000000000000000\n";
    // An empty block that may last longer.
    let delay = used
        .replace("\n3 100 0 0 0 0 1 0", "\n3 100 0 0 0 0 0 1\n4 100 0 0 0 0 1 0")
        .replace("[SHAPES]", "[EXTENSIONS]\n1 1 1 0\nextension SOFT_DELAY 1\n1 1 0 1 TE\n[SHAPES]");
    for (name, text) in [
        ("used.seq", &used),
        ("read.seq", &read),
        ("unsettled.seq", &unsettled),
        ("hard.seq", &hard),
        ("tilted.seq", &tilted),
        ("train.seq", &train),
        ("span.seq", &span),
        ("ppm.seq", &ppm),
        ("delay.seq", &delay),
        ("changed.seq", &format!("{used}{signature}")),
    ] {
        assert!(name == "used.seq" || *text != used, "{name}");
        fs::write(folder.join(name), text).unwrap();
    }
}

#[test]
fn every_option_of_seq_gen_counts() {
    let folder = tempfile::tempdir().unwrap();
    let lines = [
        ("--kind", Change("--kind gre", "--kind se")),
        ("--out", Change("--kind gre", "--kind gre --out {d}/new.seq")),
        ("--tr-ms", Change("--kind gre", "--kind gre --tr-ms 30")),
        // These three took any value and wrote the same file.
        ("--tr-ms", Refuse("--kind epi --tr-ms 30", "no effect on --kind epi")),
        ("--te-ms", Refuse("--kind mp2rage --te-ms 9", "no effect on --kind mp2rage")),
        ("--ti-ms", Refuse("--kind gre --ti-ms 500", "no effect on --kind gre")),
        ("--te-ms", Change("--kind gre", "--kind gre --te-ms 9")),
        ("--ti-ms", Change("--kind flair", "--kind flair --ti-ms 500")),
        // These two came out longer than asked, without a word.
        ("--te-ms", Refuse("--kind gre --te-ms 0.5", "echo time is too short")),
        ("--tr-ms", Refuse("--kind tse --tr-ms 20", "repetition time is too short")),
        ("--flip-deg", Change("--kind gre", "--kind gre --flip-deg 20")),
        ("--flip-deg", Change("--kind mp2rage", "--kind mp2rage --flip-deg 5")),
        // This one played 10 degrees.
        ("--flip-deg", Refuse("--kind mp2rage --flip-deg 15", "at most 10")),
        ("--flip-deg", Refuse("--kind se --flip-deg 20", "no effect on --kind se")),
        ("--matrix", Change("--kind gre", "--kind gre --matrix 8")),
        ("--fov-mm", Change("--kind gre", "--kind gre --fov-mm 100")),
        ("--echo-train", Change("--kind tse", "--kind tse --echo-train 8")),
        ("--echo-train", Refuse("--kind tse --echo-train 17", "between 1 and --matrix")),
        ("--echo-train", Refuse("--kind se --echo-train 8", "no effect on --kind se")),
        ("--no-rf-spoiling", Change("--kind gre", "--kind gre --no-rf-spoiling")),
        ("--no-rf-spoiling", Refuse("--kind bssfp --no-rf-spoiling", "no effect")),
        ("--field", Change("--kind cest", "--kind cest --field 3")),
        ("--field", Refuse("--kind gre --field 3", "no effect on --kind gre")),
    ];
    every_option_counts(folder.path(), "seq-gen", "", &lines);
}

#[test]
fn every_option_of_acquisition_counts() {
    let folder = tempfile::tempdir().unwrap();
    sequences(folder.path());
    let decay = json!([{"amplitude": 0.004, "tau_s": 0.3}]);
    write(folder.path(), "system.json", json!({"linear": [decay, [], decay], "b0": [[], [], []]}));
    let used = "{d}/used.seq";
    let lines = [
        ("--gradients", Change(used, "{d}/used.seq --gradients {d}/system.json")),
        (
            "--field-model",
            Change(
                used,
                "{d}/used.seq --at 10,20,30 --field-model data/hardware/head_insert_nonlinear_assumed.json",
            ),
        ),
        (
            "--at",
            Change(
                "{d}/used.seq --at 10,20,30 --field-model data/hardware/head_insert_nonlinear_assumed.json",
                "{d}/used.seq --at 10,20,60 --field-model data/hardware/head_insert_nonlinear_assumed.json",
            ),
        ),
        ("--at", Refuse("{d}/used.seq --at 0,0,1", "--field-model")),
        ("--field", Elsewhere("only offsets in ppm depend on it; see `signal`")),
        (
            "--voxel-mm",
            Elsewhere("the size of the object does not enter the encoding; see `signal`"),
        ),
        ("--object", Elsewhere("as for --voxel-mm")),
        ("--pulse-use", Allow("{d}/bare.seq", "{d}/bare.seq --pulse-use e")),
        ("--accept-changed", Elsewhere("the same reader as `signal`")),
        ("--soft-delay", Change("{d}/delay.seq", "{d}/delay.seq --soft-delay TE=3")),
    ];
    every_option_counts(folder.path(), "acquisition", "", &lines);
}

#[test]
fn every_option_of_trajectory_counts() {
    let folder = tempfile::tempdir().unwrap();
    sequences(folder.path());
    let xyz = json!([[0.01, 0.0, 0.0], [0.0, 0.02, 0.001]]);
    let object = json!({"xyz_m": xyz, "receive": [[[1, 0]], [[0, 1]]], "b0_hz": [20.0, -30.0],
        "r2star_per_s": [10.0, 40.0], "image": [[1, 0], [0.5, 0.2]]});
    write(folder.path(), "sequence.json", object.clone());
    let mut points = object;
    points["times_s"] = json!([0.0, 0.002]);
    points["k_per_m"] = json!([[0, 0, 0], [30, 10, 0]]);
    write(folder.path(), "points.json", points);
    let file = "{d}/sequence.json --sequence {d}/hard.seq";
    let lines = [
        ("--sequence", Allow("{d}/sequence.json", file)),
        // It was read by nobody.
        ("--input", Refuse("{d}/points.json --input data/brain_3t.csv", "no effect")),
        ("--input", Elsewhere("the parallel-transmit studies")),
        ("--metal", Elsewhere("needs a build with Metal")),
        (
            "--gradient-model",
            Change(
                file,
                "{d}/sequence.json --sequence {d}/hard.seq --gradient-model data/hardware/girf_7t_assumed.json",
            ),
        ),
        ("--gradient-model", Refuse("{d}/points.json --gradient-model x", "--sequence")),
        (
            "--field-model",
            Change(
                "{d}/points.json",
                "{d}/points.json --field-model data/hardware/head_insert_nonlinear_assumed.json",
            ),
        ),
        (
            "--concomitant",
            Change(file, "{d}/sequence.json --sequence {d}/tilted.seq --concomitant"),
        ),
        ("--concomitant", Refuse("{d}/points.json --concomitant", "--sequence")),
        (
            "--field",
            Change(
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant",
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant --field 1.5",
            ),
        ),
        ("--field", Refuse("{d}/points.json --field 3", "--sequence")),
        (
            "--nucleus",
            Change(
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant",
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant --nucleus na23",
            ),
        ),
        ("--nucleus", Refuse("{d}/points.json --nucleus na23", "--sequence")),
        (
            "--concomitant-alpha",
            Change(
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant",
                "{d}/sequence.json --sequence {d}/tilted.seq --concomitant --concomitant-alpha 0.2",
            ),
        ),
    ];
    every_option_counts(folder.path(), "trajectory", "", &lines);
}

#[test]
fn every_option_of_signal_counts() {
    let folder = tempfile::tempdir().unwrap();
    sequences(folder.path());
    write(folder.path(), "motion.json", json!({"kind": "linear", "velocity_m_s": [0, 0, 0.2]}));
    let lines = signal_lines();
    every_option_counts(folder.path(), "signal", "", &lines);
}

fn signal_lines() -> Vec<(&'static str, Does)> {
    // GM and WM have a bound pool; the third set of arguments describes water alone.
    vec![
        (
            "--confidence",
            Change("{d}/used.seq --tissue GM", "{d}/used.seq --tissue GM --confidence"),
        ),
        (
            "--sensitivity",
            Change("{d}/used.seq --tissue GM,WM", "{d}/used.seq --tissue GM,WM --sensitivity"),
        ),
        ("--sensitivity", Refuse("{d}/used.seq --sensitivity --partial", "cannot be used with")),
        ("--bayes", Elsewhere("examples/python/04_confidence.py")),
        ("--bayes", Refuse("{d}/used.seq --bayes x", "--confidence")),
        (
            "--confidence-input",
            Change(
                "{d}/used.seq --tissue GM --confidence",
                "{d}/used.seq --tissue GM --confidence --confidence-input data/brain_3t.csv",
            ),
        ),
        ("--confidence-input", Refuse("{d}/used.seq --confidence-input x", "--confidence")),
        (
            "--fractions",
            Change(
                "{d}/used.seq --tissue GM,WM --confidence",
                "{d}/used.seq --tissue GM,WM --confidence --fractions 0.2",
            ),
        ),
        ("--fractions", Refuse("{d}/used.seq --fractions 0.2", "--confidence")),
        ("--tissue", Change("{d}/used.seq --tissue GM", "{d}/used.seq --tissue WM")),
        (
            "--input",
            Change(
                "{d}/used.seq --tissue GM",
                "{d}/used.seq --tissue GM --input data/brain_3t.csv",
            ),
        ),
        (
            "--input",
            Refuse("{d}/used.seq --t1-ms 1000 --t2-ms 50 --input x", "cannot be used with"),
        ),
        ("--one-pool", Change("{d}/used.seq --tissue GM", "{d}/used.seq --tissue GM --one-pool")),
        (
            "--lineshape",
            Change(
                "{d}/used.seq --tissue GM",
                "{d}/used.seq --tissue GM --lineshape super-lorentz",
            ),
        ),
        // Without a bound pool these three were left unused.
        (
            "--lineshape",
            Refuse(
                "{d}/used.seq --tissue GM --one-pool --lineshape super-lorentz",
                "cannot be used with",
            ),
        ),
        (
            "--lineshape",
            Refuse("{d}/used.seq --tissue CSF --lineshape super-lorentz", "pool of bound protons"),
        ),
        ("--t2b-us", Change("{d}/used.seq --tissue GM", "{d}/used.seq --tissue GM --t2b-us 20")),
        ("--t2b-us", Refuse("{d}/used.seq --tissue CSF --t2b-us 20", "pool of bound protons")),
        (
            "--t2b-us",
            Refuse("{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2b-us 20", "cannot be used with"),
        ),
        (
            "--bound-offset-ppm",
            Change("{d}/used.seq --tissue GM", "{d}/used.seq --tissue GM --bound-offset-ppm -200"),
        ),
        (
            "--bound-offset-ppm",
            Refuse("{d}/used.seq --tissue CSF --bound-offset-ppm -3", "pool of bound protons"),
        ),
        (
            "--nucleus",
            Change(
                "{d}/ppm.seq --t1-ms 1000 --t2-ms 50",
                "{d}/ppm.seq --t1-ms 1000 --t2-ms 50 --nucleus na23",
            ),
        ),
        ("--t1-ms", Change(W, "{d}/used.seq --t2-ms 50 --t1-ms 500")),
        ("--t2-ms", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 20")),
        ("--t2star-ms", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2star-ms 20")),
        ("--t2star-ms", Refuse("{d}/used.seq --t2star-ms 20", "--t1-ms")),
        ("--b1", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --b1 0.8")),
        ("--b0", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --b0 200")),
        ("--at", Change(R, "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 0,0,1")),
        ("--spins", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --spins 64")),
        (
            "--resolve-frequencies",
            Change(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2star-ms 20",
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2star-ms 20 --resolve-frequencies",
            ),
        ),
        (
            "--frequency-line",
            Change(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2star-ms 20 --b0=-40:40:4",
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --t2star-ms 20 --b0=-40:40:4 --frequency-line",
            ),
        ),
        ("--refine", Elsewhere("crates/vlab-cli/src/migrated_tests.rs, on a null that needs it")),
        ("--cycles", Change(W, C)),
        (
            "--velocity",
            Change(C, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --velocity 0,0,0.1"),
        ),
        ("--velocity", Refuse("{d}/used.seq --velocity 1", "--cycles")),
        (
            "--diffusion-um2-ms",
            Change(C, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --diffusion-um2-ms 3"),
        ),
        ("--diffusion-um2-ms", Refuse("{d}/used.seq --diffusion-um2-ms 1", "--cycles")),
        (
            "--summary",
            Change(
                "{d}/train.seq --t1-ms 1000 --t2-ms 50 --cycles 1",
                "{d}/train.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --summary",
            ),
        ),
        (
            "--images-only",
            Change(
                "{d}/train.seq --t1-ms 1000 --t2-ms 50 --cycles 1",
                "{d}/train.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --images-only",
            ),
        ),
        ("--raw", Change(R, "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --raw")),
        (
            "--field",
            Change(
                "{d}/ppm.seq --t1-ms 1000 --t2-ms 50",
                "{d}/ppm.seq --t1-ms 1000 --t2-ms 50 --field 3",
            ),
        ),
        (
            "--lab-frame",
            Change(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --field 0.05",
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --field 0.05 --lab-frame",
            ),
        ),
        ("--all-echoes", Change(R, "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --all-echoes")),
        (
            "--all-samples",
            Change(
                "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --raw",
                "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --raw --all-samples",
            ),
        ),
        ("--all-samples", Refuse("{d}/used.seq --all-samples", "--raw")),
        ("--voxel-mm", Change(R, "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --voxel-mm 3")),
        (
            "--object",
            Allow(
                "{d}/span.seq --t1-ms 1000 --t2-ms 50",
                "{d}/span.seq --t1-ms 1000 --t2-ms 50 --object voxel",
            ),
        ),
        (
            "--pulse-use",
            Allow(
                "{d}/bare.seq --t1-ms 1000 --t2-ms 50",
                "{d}/bare.seq --t1-ms 1000 --t2-ms 50 --pulse-use 1=e",
            ),
        ),
        (
            "--accept-changed",
            Allow(
                "{d}/changed.seq --t1-ms 1000 --t2-ms 50",
                "{d}/changed.seq --t1-ms 1000 --t2-ms 50 --accept-changed",
            ),
        ),
        (
            "--soft-delay",
            Change(
                "{d}/delay.seq --t1-ms 1000 --t2-ms 50",
                "{d}/delay.seq --t1-ms 1000 --t2-ms 50 --soft-delay TE=3",
            ),
        ),
        (
            "--partial",
            Allow(
                "{d}/unsettled.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --b1 0,1",
                "{d}/unsettled.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --b1 0,1 --partial",
            ),
        ),
        (
            "--max-memory-mb",
            Refuse(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --max-memory-mb 0",
                "more than the limit of 0 MB",
            ),
        ),
        (
            "--gradient-model",
            Change(
                R,
                "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --gradient-model data/hardware/girf_7t_assumed.json",
            ),
        ),
        (
            "--rf-compression-ut",
            Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-compression-ut 60"),
        ),
        (
            "--rf-am-pm-deg",
            Change(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-compression-ut 60",
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-compression-ut 60 --rf-am-pm-deg 20",
            ),
        ),
        ("--rf-am-pm-deg", Refuse("{d}/used.seq --rf-am-pm-deg 20", "--rf-compression-ut")),
        (
            "--rf-grad-delay-us",
            Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-grad-delay-us 5"),
        ),
        ("--rf-droop-frac", Change(W, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-droop-frac 0.3")),
        (
            "--rf-droop-tau-ms",
            Change(
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-droop-frac 0.3",
                "{d}/used.seq --t1-ms 1000 --t2-ms 50 --rf-droop-frac 0.3 --rf-droop-tau-ms 0.1",
            ),
        ),
        ("--rf-droop-tau-ms", Refuse("{d}/used.seq --rf-droop-tau-ms 2", "--rf-droop-frac")),
        (
            "--field-model",
            Change(
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40",
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40 --field-model data/hardware/head_insert_nonlinear_assumed.json",
            ),
        ),
        ("--field-model", Refuse("{d}/used.seq --field-model x", "--at")),
        (
            "--motion",
            Change(C, "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2 --motion {d}/motion.json"),
        ),
        ("--motion", Refuse("{d}/used.seq --motion x", "--cycles")),
        (
            "--concomitant",
            Change(
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40",
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40 --concomitant",
            ),
        ),
        ("--concomitant", Refuse("{d}/used.seq --concomitant", "--at")),
        (
            "--concomitant-alpha",
            Change(
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40 --concomitant",
                "{d}/tilted.seq --t1-ms 1000 --t2-ms 50 --cycles 1 --at 30,0,40 --concomitant --concomitant-alpha 0.1",
            ),
        ),
        ("--concomitant-alpha", Refuse("{d}/used.seq --concomitant-alpha 0.1", "--concomitant")),
        ("--metal", Elsewhere("tests/it/metal*.rs, on a build with Metal")),
        // Each of these ran on the processor without saying so.
        ("--metal", Refuse("{d}/used.seq --cycles 2 --metal --velocity 1", "cannot be used with")),
        ("--metal", Refuse("{d}/used.seq --cycles 2 --metal --lab-frame", "cannot be used with")),
        ("--metal", Refuse("{d}/used.seq --cycles 2 --metal --refine", "cannot be used with")),
    ]
}

const W: &str = "{d}/used.seq --t1-ms 1000 --t2-ms 50";
const C: &str = "{d}/used.seq --t1-ms 1000 --t2-ms 50 --cycles 2";
const R: &str = "{d}/read.seq --t1-ms 1000 --t2-ms 50 --cycles 1";

#[test]
fn qsm_refuses_what_an_inversion_leaves_unused() {
    let folder = tempfile::tempdir().unwrap();
    let n = 8usize;
    let field: Vec<f64> = (0..n * n * n).map(|i| ((i * 37) % 11) as f64 - 5.0).collect();
    let base = json!({"b0_hz": field, "dims": [n, n, n], "fov_m": [0.016, 0.016, 0.016]});
    let ask = |mode: &str, key: &str, value: Value| {
        let mut spec = base.clone();
        if !key.is_empty() {
            spec[key] = value;
        }
        write(folder.path(), "qsm.json", spec);
        run(folder.path(), "qsm", &format!("--mode {mode} {{d}}/qsm.json"))
    };
    let weights: Vec<f64> = (0..n * n * n).map(|i| 0.5 + (i % 3) as f64).collect();
    for (key, value, mode, other) in [
        ("threshold", json!(0.3), "tkd", "cg"),
        ("lambda", json!(0.1), "cg", "tkd"),
        ("max_iter", json!(2), "cg", "tkd"),
        ("weights", json!(weights), "cg", "tkd"),
    ] {
        let plain = ask(mode, "", Value::Null).unwrap();
        assert_ne!(plain, ask(mode, key, value.clone()).unwrap(), "{mode} {key}");
        // This used to give the outcome without it.
        assert!(ask(other, key, value).unwrap_err().contains("no effect"), "{other} {key}");
    }
    for (mode, spec) in [
        ("tkd", base.clone()),
        ("cg", base.clone()),
        ("fit", json!({"echoes": [[[1, 0]], [[0.5, 0]]], "te_s": [0.001, 0.002]})),
        ("swi", json!({"complex_img": vec![[1.0, 0.0]; 64], "dims": [8, 8, 1]})),
    ] {
        write(folder.path(), "qsm.json", spec.clone());
        let args = format!("--mode {mode} {{d}}/qsm.json");
        run(folder.path(), "qsm", &args).unwrap();
        let mut misspelt = spec;
        misspelt["lambda_"] = json!(1);
        write(folder.path(), "qsm.json", misspelt);
        assert!(run(folder.path(), "qsm", &args).unwrap_err().contains("unknown field"), "{mode}");
    }
    assert_eq!(options("qsm"), BTreeSet::from(["--mode".to_string()]));
}

/// Starts a server that prints its address, and hands over that address.
fn serve(args: &[&str], folder: &Path) -> (std::process::Child, String) {
    let mut child = vlab_cmd()
        .args(args.iter().map(|a| a.replace("{d}", folder.to_str().unwrap())))
        .env_remove("VLAB_CLUSTER_KEY")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stderr.take().unwrap()).read_line(&mut line).unwrap();
    let from = line.find("127.0.0.1:").unwrap_or_else(|| panic!("no address in '{line}'"));
    let address = line[from..].split(['/', ' ']).next().unwrap().trim().to_string();
    (child, address)
}

#[test]
fn every_option_of_ui_counts() {
    let folder = tempfile::tempdir().unwrap();
    let (child, address) =
        serve(&["ui", "--host", "127.0.0.1", "--port", "0", "--max-requests", "1"], folder.path());
    let mut stream = std::net::TcpStream::connect(&address).unwrap();
    write!(stream, "GET /api/health HTTP/1.1\r\nHost: {address}\r\n\r\n").unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    let out: Value = serde_json::from_slice(&child.wait_with_output().unwrap().stdout).unwrap();
    assert_eq!(out["requests_served"], 1);
    let lines = [
        ("--host", Elsewhere("above")),
        ("--port", Elsewhere("above")),
        ("--max-requests", Elsewhere("above")),
        ("--open", Elsewhere("opens a browser")),
    ];
    every_option_counts(folder.path(), "ui", "", &lines);
}

#[test]
fn every_option_of_worker_and_cluster_counts() {
    let folder = tempfile::tempdir().unwrap();
    let d = folder.path();
    fs::write(d.join("key"), "a secret of more than sixteen characters").unwrap();
    fs::write(d.join("other"), "another secret of more than sixteen characters").unwrap();
    sequences(d);
    let args = "worker --listen 127.0.0.1:0 --max-requests 2 --publish-rank-dir {d}/ranks \
                --advertise-host lab --key-file {d}/key";
    fs::create_dir(d.join("ranks")).unwrap();
    let (child, address) = serve(&args.split_whitespace().collect::<Vec<_>>(), d);
    let published = fs::read_to_string(d.join("ranks/rank_1.addr")).unwrap();
    assert_eq!(published.trim(), address.replace("127.0.0.1", "lab"));
    let ping = |key: &str| {
        run(d, "cluster", &format!("--workers {address} --ping --key-file {{d}}/{key}"))
    };
    assert!(ping("other").is_err());
    for _ in 0..2 {
        assert_eq!(ping("key").unwrap()["workers"][0]["response"]["kind"], "pong");
    }
    let out: Value = serde_json::from_slice(&child.wait_with_output().unwrap().stdout).unwrap();
    assert_eq!(out["requests_served"], 2);
    let above = || Elsewhere("above");
    let lines = [
        ("--listen", above()),
        ("--max-requests", above()),
        ("--publish-rank-dir", above()),
        ("--advertise-host", above()),
        ("--advertise-host", Refuse("--advertise-host lab", "--publish-rank-dir")),
        ("--key-file", above()),
    ];
    every_option_counts(d, "worker", "", &lines);

    // Two ranks: the first asks, the second publishes the address under which it can be reached.
    let rank = |n: &str, more: &str| -> Command {
        let mut command = vlab_cmd();
        let args = format!("cluster --hpc --ping --rendezvous-dir {{d}}/meet {more}");
        command
            .args(args.split_whitespace().map(|a| a.replace("{d}", d.to_str().unwrap())))
            .env("VLAB_RANK", n)
            .env("VLAB_WORLD_SIZE", "2")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    };
    let alone = rank("0", "--rendezvous-timeout-s 1").output().unwrap();
    assert!(!alone.status.success());
    let second = rank("1", "--bind-host 127.0.0.1 --advertise-host localhost").spawn().unwrap();
    let first = rank("0", "--rendezvous-timeout-s 60").output().unwrap();
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    assert!(second.wait_with_output().unwrap().status.success());
    let out: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert!(out["workers"][1]["worker"].as_str().unwrap().starts_with("localhost:"), "{out}");

    let lines = [
        ("--workers", above()),
        ("--mpi", Refuse("--mpi --hpc --ping", "--hpc")),
        ("--hpc", above()),
        ("--ping", above()),
        ("--key-file", above()),
        // Over TCP or MPI these did nothing, and with --ping the job was left alone.
        ("--ping", Refuse("--workers 127.0.0.1:1 {d}/used.seq --ping", "cannot be used with")),
        ("--rendezvous-dir", Refuse("--workers 127.0.0.1:1 --rendezvous-dir x", "cannot be used")),
        ("--bind-host", Refuse("--workers 127.0.0.1:1 --bind-host x", "cannot be used")),
        ("--advertise-host", Refuse("--mpi --advertise-host x", "cannot be used")),
        ("--rendezvous-timeout-s", Refuse("--mpi --rendezvous-timeout-s 1", "cannot be used")),
        ("--key-file", Refuse("--mpi --key-file {d}/key", "no effect over MPI")),
    ];
    every_option_counts(d, "cluster", "", &lines);

    // A misspelt field of a job used to disappear.
    let sweep = json!({"mode": "pdg-sweep", "seq_file": d.join("used.seq"), "tissue": {},
        "points": [[1, 0]], "feild_t": 3});
    let image = json!({"mode": "image", "seq_file": d.join("used.seq"), "phantom": {
        "nx": 1, "ny": 1, "nz": 1}, "rf_droop_frac": 0.3});
    for job in [sweep, image] {
        write(d, "job.json", job.clone());
        let e = run(d, "cluster", "--workers 127.0.0.1:1 {d}/job.json").unwrap_err();
        assert!(e.contains("invalid cluster job JSON"), "{job}: {e}");
    }
}

#[test]
fn the_extra_screens_of_check_agree_with_the_library_and_with_a_calculation_by_hand() {
    use vlab::{
        Nucleus,
        hardware::vop::VopModel,
        safety::acoustic::{AcousticThermalModel, screen_acoustic_thermal},
        seq,
    };
    let folder = tempfile::tempdir().unwrap();
    let d = folder.path();
    sequences(d);
    let text = fs::read_to_string(d.join("used.seq")).unwrap();
    let ask = |args: &str| {
        let args = format!("{{d}}/used.seq {args}");
        let out = vlab_cmd()
            .arg("check")
            .args(args.split_whitespace().map(|a| a.replace("{d}", d.to_str().unwrap())))
            .output()
            .unwrap();
        assert_ne!(out.status.code(), Some(1), "{}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let near = |a: &Value, b: f64| {
        let a = a.as_f64().unwrap();
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1e-12), "{a} against {b}");
    };

    // 10 mT/m in 0.5 ms through 0.1 mT/m/A: 100 A, and 0.5 mH * 200 A/ms + 0.15 ohm * 100 A.
    let amplifier = json!({"inductance_h": [5e-4, 5e-4, 5e-4], "resistance_ohm": [0.15, 0.15, 0.15],
        "sensitivity_t_m_per_a": [1e-4, 1e-4, 1e-4], "v_max_v": [2000, 2000, 2000],
        "i_max_a": [900, 900, 900]});
    write(d, "amp.json", amplifier.clone());
    let found = ask("--grad-amp {d}/amp.json");
    let hz_per_mt = vlab::GAMMA_HZ_PER_T * 1e-3;
    let amps = 425_775.0 / hz_per_mt / 0.1;
    let load = &found["gradient_amplifier"];
    assert!((load["peak_current_a"][2].as_f64().unwrap() - amps).abs() < 1e-6, "{load}");
    let volts = 5e-4 * amps / 5e-4 + 0.15 * amps;
    assert!((load["peak_voltage_v"][2].as_f64().unwrap() - volts).abs() < 1e-6, "{load}");
    assert_eq!((&load["peak_current_a"][0], &load["exceeded"]), (&json!(0.0), &json!(false)));
    let mut weak = amplifier;
    weak["v_max_v"] = json!([2000, 2000, 110]);
    write(d, "amp.json", weak);
    let found = ask("--grad-amp {d}/amp.json");
    assert_eq!(found["outcome"], "rejected");
    assert_eq!(found["gradient_amplifier"]["exceeded"], true);

    let sequence = seq::parse(&text, 3.0).unwrap();
    let model = AcousticThermalModel { field_t: 3.0, ..Default::default() };
    let own = json!(screen_acoustic_thermal(&sequence, model).unwrap());
    let found = ask("--acoustic --field 3");
    for (key, value) in own.as_object().unwrap() {
        if let Some(v) = value.as_f64() {
            near(&found["acoustic_thermal"][key], v);
        }
    }
    // The root mean square of both trapezoids over the 5.75 ms, in mT/m.
    let square: f64 = 100.0 * (2.0 + 1.0 / 3.0 + 0.75 + 1.0 / 3.0) / 5.75;
    let rms = found["acoustic_thermal"]["g_rms_mt_m"][2].as_f64().unwrap();
    assert!((rms - square.sqrt()).abs() < 0.02 * square.sqrt(), "{rms} against {}", square.sqrt());

    let file = "data/hardware/vops_7t_head_8ch_em.json";
    let vops: VopModel =
        serde_json::from_str(&fs::read_to_string(super::repo_root().join(file)).unwrap()).unwrap();
    let weights = vops.default_weights.as_deref();
    let (s, drives) =
        seq::ptx::cycle_drives_with_defaults_for_nucleus(&text, 7.0, Nucleus::H1, 8, weights)
            .unwrap();
    let ask_vops = |more: &str| ask(&format!("--vops {file} {more}"))["report"]["ptx_sar"].clone();
    let sar = |v: &Value| v["local_10g_windows"][0]["sar_w_per_kg"].as_f64().unwrap();
    let own = |scale| json!(vops.evaluate_cycle(s.duration(), &drives, scale).unwrap());
    let (nominal, given) = (ask_vops(""), ask_vops("--volts-per-hz 0.9394638"));
    for (found, own) in [(&nominal, own(None)), (&given, own(Some(0.9394638)))] {
        assert_eq!(found["reasons"], own["reasons"]);
        for key in ["volts_per_hz", "peak_channel_volts", "peak_channel_b1_ut"] {
            near(&found[key], own[key].as_f64().unwrap());
        }
        for part in ["head_windows", "local_10g_windows"] {
            let windows = own[part].as_array().unwrap();
            assert!(!windows.is_empty());
            for (i, w) in windows.iter().enumerate() {
                near(&found[part][i]["sar_w_per_kg"], w["sar_w_per_kg"].as_f64().unwrap());
            }
        }
    }
    // Twice the voltage deposits four times the power.
    assert!(sar(&nominal) > 0.0);
    near(&json!(sar(&given)), 4.0 * sar(&nominal));
}
