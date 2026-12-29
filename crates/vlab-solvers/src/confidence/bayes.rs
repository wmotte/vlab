//! Exact discrete Bayes update under independent scalar Gaussian observations.
//! Priors are probability masses, including any quadrature cell widths.
use super::Scenario;
use serde::{Deserialize, Serialize};
use vlab_primitives::error::{Error, Kind};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub endpoint: usize,
    pub observed: f64,
    pub sigma: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bayes {
    pub source: String,
    pub prior_mass: Vec<f64>,
    pub observations: Vec<Evidence>,
    pub credible_mass: f64,
    #[serde(default)]
    pub threshold: f64,
}

#[derive(Serialize, Debug)]
pub struct Posterior {
    pub source: String,
    pub prior: Vec<f64>,
    pub posterior: Vec<f64>,
    pub effective_scenarios: f64,
    pub closest_residual_sigma: Vec<f64>,
    pub credible_mass: f64,
    pub threshold: f64,
    pub endpoints: Vec<Estimate>,
}

#[derive(Serialize, Debug)]
pub struct Estimate {
    pub prior_mean: f64,
    pub posterior_mean: f64,
    pub credible_interval: [f64; 2],
    pub prior_probability_above: f64,
    pub posterior_probability_above: f64,
}

pub(super) fn update(rows: &[Scenario], b: Bayes) -> Result<Posterior, Error> {
    let bad = |msg: &str| Kind::Usage.error(msg);
    let n = rows.len();
    let m = rows[0].values.len();
    if b.source.trim().is_empty()
        || b.prior_mass.len() != n
        || n < 2
        || !b.threshold.is_finite()
        || b.prior_mass.iter().any(|&v| !v.is_finite() || v < 0.)
        || b.prior_mass.iter().filter(|&&w| w > 0.).count() < 2
        || !(b.credible_mass > 0. && b.credible_mass < 1.)
        || b.observations.is_empty()
        || b.observations.iter().any(|e| {
            e.endpoint >= m || !e.observed.is_finite() || !e.sigma.is_finite() || e.sigma <= 0.
        })
    {
        return Err(bad(
            "supply prior masses for all scenarios, a source, credible mass in (0,1) and independent measurements with positive sigma",
        ));
    }
    if rows.iter().any(|r| r.values.iter().any(Option::is_none)) {
        return Err(Kind::Unsettled.error("Bayesian update requires complete scenarios"));
    }
    let normalize = |mut log: Vec<f64>| -> Result<Vec<f64>, Error> {
        let hi = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !hi.is_finite() {
            return Err(bad("likelihood outside numerical range"));
        }
        for v in &mut log {
            *v = (*v - hi).exp()
        }
        let sum = log.iter().sum::<f64>();
        for v in &mut log {
            *v /= sum
        }
        Ok(log)
    };
    let lp: Vec<_> = b.prior_mass.iter().map(|p| p.ln()).collect();
    let mut scores = lp.clone();
    let mut closest_residual_sigma = Vec::with_capacity(b.observations.len());
    for e in b.observations {
        let residual = |row: &Scenario| (row.values[e.endpoint].unwrap() - e.observed) / e.sigma;
        // Centre each observation before adding to avoid erasing the prior
        // when all models have the same large offset from the observation.
        let min = rows
            .iter()
            .zip(&lp)
            .filter(|(_, p)| p.is_finite())
            .map(|(r, _)| residual(r).abs())
            .fold(f64::INFINITY, f64::min);
        if !min.is_finite() {
            return Err(bad("standardized residual overflow"));
        }
        closest_residual_sigma.push(min);
        for (row, w) in rows.iter().zip(&mut scores) {
            let z = residual(row).abs();
            if z != min {
                *w -= (z - min) * (0.5 * z + 0.5 * min)
            }
        }
    }
    let prior = normalize(lp)?;
    let posterior = normalize(scores)?;
    let effective_scenarios = 1. / posterior.iter().map(|p| p * p).sum::<f64>();
    let mut order: Vec<_> = (0..n).filter(|&i| posterior[i] > 0.).collect();
    let mut endpoints = Vec::with_capacity(m);
    for (j, _) in rows[0].values.iter().enumerate() {
        let x = |i: usize| rows[i].values[j].unwrap();
        order.sort_unstable_by(|&a, &b| x(a).total_cmp(&x(b)));
        let quantile = |p: f64| {
            let mut cumul = 0.;
            for &i in &order {
                cumul += posterior[i];
                if cumul >= p {
                    return x(i);
                }
            }
            x(*order.last().unwrap())
        };
        let mean = |w: &[f64]| w.iter().enumerate().map(|(i, p)| p * x(i)).sum::<f64>();
        let above = |w: &[f64]| {
            w.iter()
                .enumerate()
                .filter(|(i, _)| x(*i) > b.threshold)
                .map(|(_, p)| p)
                .sum::<f64>()
                .min(1.)
        };
        let tail = (1. - b.credible_mass) / 2.;
        let (prior_mean, posterior_mean) = (mean(&prior), mean(&posterior));
        if !prior_mean.is_finite() || !posterior_mean.is_finite() {
            return Err(bad("weighted mean overflow"));
        }
        endpoints.push(Estimate {
            prior_mean,
            posterior_mean,
            credible_interval: [quantile(tail), quantile(1. - tail)],
            prior_probability_above: above(&prior),
            posterior_probability_above: above(&posterior),
        });
    }
    Ok(Posterior {
        source: b.source,
        prior,
        posterior,
        effective_scenarios,
        closest_residual_sigma,
        credible_mass: b.credible_mass,
        threshold: b.threshold,
        endpoints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_odds_propagate_to_unobserved_contrast() {
        let row = |x| Scenario {
            name: format!("{x}"),
            values: vec![Some(x), Some(x - 1.)],
            repeats: vec![],
        };
        let spec = |sigma| Bayes {
            source: "synthetic".into(),
            prior_mass: vec![3., 1.],
            credible_mass: 0.95,
            threshold: 0.,
            observations: vec![Evidence { endpoint: 0, observed: 2., sigma }],
        };
        let rows = [row(0.), row(2.)];
        let got = update(&rows, spec(1.)).unwrap();
        let p = 1. / (1. + 3. * (-2_f64).exp());
        assert!((got.endpoints[1].posterior_probability_above - p).abs() < 1e-14);
        assert!((got.endpoints[1].posterior_mean - (2. * p - 1.)).abs() < 1e-14);
        assert_eq!(got.endpoints[1].credible_interval, [-1., 1.]);
        assert_eq!(update(&rows, spec(1e-10)).unwrap().posterior, [0., 1.]);
        assert!(update(&rows, spec(0.)).is_err());
        let mut bad = spec(1.);
        bad.prior_mass[1] = 0.;
        assert!(update(&rows, bad).is_err());
    }
}
