//! Run paired sensitivity studies in process. No shell, worker or output-file commands.
use super::{Cli, Command, CommandOutput, dispatch};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use vlab::{
    confidence::{Bayes, Calibration, Scenario, Study, assess},
    error::{Error, Kind},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    args: Vec<String>,
    baseline: Option<Vec<String>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    unit: String,
    endpoints: Vec<String>,
    cases: Vec<Case>,
    bayes: Option<Bayes>,
    calibration: Option<Calibration>,
}
fn measure(args: &[String], paths: &[String]) -> Result<(Vec<Option<f64>>, Value), Error> {
    let cmd = Cli::try_parse_from(std::iter::once("vlab").chain(args.iter().map(String::as_str)))
        .map_err(|e| Kind::Usage.error(e.to_string()))?
        .command;
    if !matches!(
        cmd,
        Command::Pulse(_)
            | Command::Signal(_)
            | Command::Compartment(_)
            | Command::Check(_)
            | Command::Acquisition(_)
            | Command::McDiffusion(_)
            | Command::Flow { .. }
    ) {
        return Err(Kind::Usage
            .error("ensemble supports signal, pulse, compartment, acquisition, check, mc-diffusion and flow"));
    }
    let (out, code) = match dispatch(cmd)? {
        CommandOutput::Pretty(out, code) => (out, code),
        CommandOutput::Brief(out) => (out, 0),
        _ => return Err(Kind::Usage.error("use one field per compartment case")),
    };
    let values = paths
        .iter()
        .map(|p| {
            let v = out
                .pointer(p.strip_prefix("abs:").unwrap_or(p))
                .ok_or_else(|| Kind::Usage.error(format!("unknown endpoint {p}")))?;
            if v.is_null() {
                return Ok(None);
            }
            if !p.starts_with("abs:")
                && let Some(x) = v.as_f64()
            {
                return Ok(Some(x));
            }
            if p.starts_with("abs:")
                && let Some(pair) = v.as_array()
                && let [x, y] = pair.as_slice()
                && let (Some(x), Some(y)) = (x.as_f64(), y.as_f64())
            {
                return Ok(Some(x.hypot(y)));
            }
            Err(Kind::Usage.error(format!("{p} requires a scalar or complex pair")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut meta = json!({"exit_code":code});
    for field in [
        "sha256",
        "warnings",
        "sequence_notes",
        "unsettled",
        "notes",
        "not_assessed",
        "outcome",
        "pns_model",
        "report",
        "models",
    ] {
        if let Some(v) = out.get(field) {
            meta[field] = v.clone()
        }
    }
    if let Some(report) = out.pointer("/result/mc_uncertainty") {
        meta["mc_uncertainty"] = report.clone();
    }
    Ok((values, meta))
}

pub(super) fn run(input: PathBuf) -> Result<Value, Error> {
    let batch: Batch = crate::common::json_file(&Some(input))?
        .ok_or_else(|| Kind::Usage.error("missing ensemble"))?;
    let paired = batch.cases.first().is_some_and(|c| c.baseline.is_some());
    let mut diagnostics = Vec::new();
    let mut scenarios = Vec::new();
    let mut exit_code = 0;
    for case in batch.cases {
        if case.baseline.is_some() != paired {
            return Err(Kind::Usage.error("supply a baseline for all cases or none"));
        }
        let (mut values, mut meta) = measure(&case.args, &batch.endpoints)?;
        let mut status = meta["exit_code"].as_u64().unwrap_or(0);
        if let Some(base) = case.baseline {
            let (other, details) = measure(&base, &batch.endpoints)?;
            for (v, b) in values.iter_mut().zip(other) {
                *v = v.zip(b).map(|(x, y)| x - y)
            }
            status = combine(status, details["exit_code"].as_u64().unwrap_or(0));
            meta["baseline"] = details;
        }
        exit_code = combine(exit_code, status);
        meta["values"] = json!(values);
        diagnostics.push(meta);
        scenarios.push(Scenario { name: case.name, values, repeats: vec![] });
    }
    let confidence = assess(Study {
        unit: batch.unit,
        scenarios,
        bayes: batch.bayes,
        calibration: batch.calibration,
    })?;
    Ok(json!({"confidence":confidence,"paired":paired,"endpoints":batch.endpoints,
        "diagnostics":diagnostics,"screening_exit_code":exit_code}))
}
fn combine(a: u64, b: u64) -> u64 {
    if a == 2 || b == 2 { 2 } else { a.max(b) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_recursive_and_writing_commands() {
        assert!(measure(&["ensemble".into(), "missing".into()], &[]).is_err());
        assert!(measure(&["worker".into()], &[]).is_err());
        assert_eq!(combine(3, 2), 2);
    }
}
