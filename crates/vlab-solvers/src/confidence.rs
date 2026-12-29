//! Paired scenario envelopes. Each column represents the same endpoint in every
//! scenario. A grid repeat is a numerical diagnostic, never a proof of accuracy.
mod bayes;
pub use bayes::{Bayes, Estimate, Evidence, Posterior};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use vlab_primitives::error::{Error, Kind};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    /// Use null for an unsettled or masked observation. Subtract the matched
    /// comparator before passing a contrast to this module.
    pub values: Vec<Option<f64>>,
    #[serde(default)]
    pub repeats: Vec<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Identifier of the held-out cohort and measurement protocol.
    pub source: String,
    pub coverage: f64,
    /// One score per independent case, the maximum distance outside the
    /// prediction envelope over all endpoints. Zero for a covered case.
    pub max_errors: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub unit: String,
    pub scenarios: Vec<Scenario>,
    pub calibration: Option<Calibration>,
    pub bayes: Option<Bayes>,
}

#[derive(Serialize, Debug)]
pub struct Endpoint {
    pub available: usize,
    pub range: Option<[f64; 2]>,
    pub min_scenario: Option<usize>,
    pub max_scenario: Option<usize>,
    pub grid_max_abs_change: Option<f64>,
    pub including_grid_repeat: Option<[f64; 2]>,
    pub prediction_interval: Option<[f64; 2]>,
    pub direction: &'static str,
}

#[derive(Serialize, Debug)]
pub struct Confidence {
    pub unit: String,
    pub scenarios: Vec<String>,
    pub calibration_source: Option<String>,
    pub calibration_cases: usize,
    pub requested_coverage: Option<f64>,
    pub calibration_status: &'static str,
    pub endpoints: Vec<Endpoint>,
    pub bayes: Option<Posterior>,
}

pub fn assess(mut study: Study) -> Result<Confidence, Error> {
    let bad = |msg: &str| Kind::Usage.error(msg);
    let count = study.scenarios.len();
    let n = study.scenarios.first().map_or(0, |row| row.values.len());
    let mut names = HashSet::new();
    if n == 0 || study.unit.trim().is_empty() {
        return Err(bad("supply a unit and at least one nonempty scenario"));
    }
    for row in &study.scenarios {
        if row.name.trim().is_empty() || !names.insert(row.name.trim()) {
            return Err(bad("scenario names must be nonempty and unique"));
        }
        for v in std::iter::once(&row.values).chain(&row.repeats) {
            if v.len() != n || v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(bad("expected matching finite vectors with null for missing values"));
            }
        }
    }
    let mut radius = None;
    let mut status = "not_assessed";
    if let Some(c) = &mut study.calibration {
        if c.source.trim().is_empty()
            || !(c.coverage > 0. && c.coverage < 1.)
            || c.max_errors.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(bad(
                "calibration needs a source, coverage in (0,1) and nonnegative errors",
            ));
        }
        // Split conformal order statistic, without interpolation or clipping.
        let k = ((c.max_errors.len() + 1) as f64 * c.coverage).ceil() as usize;
        if k <= c.max_errors.len() {
            radius = Some(*c.max_errors.select_nth_unstable_by(k - 1, f64::total_cmp).1);
            status = "conditional_on_exchangeable_cases";
        } else {
            status = "insufficient_cases";
        }
    }
    let mut endpoints = Vec::with_capacity(n);
    for j in 0..n {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min, mut max) = (None, None);
        let (mut a, mut b) = (lo, hi);
        let mut change = 0.0_f64;
        let (mut available, mut checked) = (0, 0);
        for (i, row) in study.scenarios.iter().enumerate() {
            let Some(v) = row.values[j] else { continue };
            available += 1;
            if v < lo {
                lo = v;
                min = Some(i)
            }
            if v > hi {
                hi = v;
                max = Some(i)
            }
            if !row.repeats.is_empty() && row.repeats.iter().all(|r| r[j].is_some()) {
                checked += 1;
            }
            for u in row.repeats.iter().filter_map(|r| r[j]) {
                change = change.max((u - v).abs());
                a = a.min(u);
                b = b.max(u);
            }
        }
        if !change.is_finite() {
            return Err(bad("grid difference overflow"));
        }
        let complete = available == count;
        let range = complete.then_some([lo, hi]);
        let both = (checked == count).then_some([lo.min(a), hi.max(b)]);
        let interval = range.zip(radius).map(|([l, h], r)| [l - r, h + r]);
        if interval.is_some_and(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(bad("interval overflow"));
        }
        // No assertion of stable direction from one scenario, a missing grid
        // repeat or a calibration request with too few independent cases.
        let direction = if !complete || count < 2 {
            "not_assessed"
        } else if lo <= 0. && hi >= 0. {
            "includes_zero"
        } else if let Some([l, h]) = both {
            let [cl, ch] = interval.unwrap_or([l, h]);
            if l.min(cl) <= 0. && h.max(ch) >= 0. {
                "includes_zero"
            } else if study.calibration.is_some() && interval.is_none() {
                "not_assessed"
            } else if l > 0. {
                "positive"
            } else {
                "negative"
            }
        } else {
            "not_assessed"
        };
        endpoints.push(Endpoint {
            available,
            range,
            min_scenario: min.filter(|_| complete),
            max_scenario: max.filter(|_| complete),
            grid_max_abs_change: both.map(|_| change),
            including_grid_repeat: both,
            prediction_interval: interval,
            direction,
        });
    }
    let bayes = study.bayes.map(|b| bayes::update(&study.scenarios, b)).transpose()?;
    Ok(Confidence {
        bayes,
        unit: study.unit,
        scenarios: study.scenarios.into_iter().map(|s| s.name).collect(),
        calibration_cases: study.calibration.as_ref().map_or(0, |c| c.max_errors.len()),
        requested_coverage: study.calibration.as_ref().map(|c| c.coverage),
        calibration_source: study.calibration.map(|c| c.source),
        calibration_status: status,
        endpoints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Study {
        let row = |name: &str, x, y| Scenario {
            name: name.into(),
            values: vec![Some(x), Some(-x)],
            repeats: vec![vec![Some(y), Some(-x)]],
        };
        Study {
            unit: "a.u.".into(),
            scenarios: vec![row("a", 1., -0.1), row("b", 2., 2.)],
            bayes: None,
            calibration: None,
        }
    }
    #[test]
    fn confidence_keeps_grid_sign_and_missing_cases() {
        let r = assess(sample()).unwrap();
        assert_eq!(r.endpoints[0].range, Some([1., 2.]));
        assert_eq!(r.endpoints[0].direction, "includes_zero");
        assert_eq!(r.endpoints[1].direction, "negative");
        assert_eq!(r.endpoints[1].min_scenario, Some(1));
        let mut s = sample();
        s.scenarios[0].values[0] = None;
        s.scenarios[0].repeats.clear();
        let r = assess(s).unwrap();
        assert!(r.endpoints[0].range.is_none());
        assert_eq!(r.endpoints[1].direction, "not_assessed");
    }
    #[test]
    fn confidence_requires_finite_sample_rank() {
        for n in [18, 19, 39] {
            let mut s = sample();
            s.calibration = Some(Calibration {
                source: "held out".into(),
                coverage: 0.95,
                max_errors: (1..=n).rev().map(f64::from).collect(),
            });
            let r = assess(s).unwrap();
            assert_eq!(
                r.endpoints[1].prediction_interval,
                match n {
                    18 => None,
                    19 => Some([-21., 18.]),
                    _ => Some([-40., 37.]),
                }
            );
        }
    }
    #[test]
    fn confidence_rejects_bad_rows() {
        let mut s = sample();
        s.scenarios[0].values[0] = Some(f64::NAN);
        assert!(assess(s).is_err());
        let mut s = sample();
        s.scenarios[0].name = "b".into();
        assert!(assess(s).is_err());
        let mut s = sample();
        s.scenarios[0].values.pop();
        assert!(assess(s).is_err());
    }
}
