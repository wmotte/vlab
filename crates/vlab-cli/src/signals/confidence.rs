use super::*;
use vlab::confidence::{Scenario, Study, assess};

fn sample(t: &Outcome, i: usize, grid: f64) -> Option<(f64, f64)> {
    let m = t.2.as_ref().ok()?;
    let (x, y) = m.signal.transverse[i];
    // The reported complex signal is the mean of the two grids.
    let (dx, dy) = if grid == 0. { (0., 0.) } else { m.gap.as_ref()?[i] };
    Some(((x + grid * dx) * t.1, (y + grid * dy) * t.1))
}

fn contrast(reference: (f64, f64), other: (f64, f64), fraction: f64) -> f64 {
    let (x, y) = reference;
    ((1. - fraction) * x + fraction * other.0).hypot((1. - fraction) * y + fraction * other.1)
        - x.hypot(y)
}

pub(super) fn report(
    a: &SignalArgs,
    rows: &[Row],
    width: usize,
    program: &signal::Program,
) -> Result<Value, Error> {
    let centres = !program.images.is_empty();
    let indices: Vec<_> =
        if centres { program.images.clone() } else { (0..program.readouts.len()).collect() };
    let names: Vec<_> = rows[0].tissues[..width].iter().map(|t| &t.0).collect();
    let fractions = if a.fractions.is_empty() { &[1.][..] } else { &a.fractions };
    let mut reports = Vec::new();
    let mut priors: HashMap<String, vlab::confidence::Bayes> =
        json_file(&a.bayes)?.unwrap_or_default();
    if a.bayes.is_some() && priors.is_empty() {
        return Err(Kind::Usage.error("empty Bayesian specification"));
    }
    for t in 0..width {
        let mut scenarios = Vec::new();
        for r in rows {
            for (p, group) in r.tissues.chunks_exact(width).enumerate() {
                for &f in if t == 0 { &[1.][..] } else { fractions } {
                    let values = |grid| {
                        indices
                            .iter()
                            .enumerate()
                            .map(|(k, &i)| {
                                let j = if a.images_only { k } else { i };
                                let v = sample(&group[t], j, grid)?;
                                if t == 0 {
                                    Some(v.0.hypot(v.1))
                                } else {
                                    Some(contrast(sample(&group[0], j, grid)?, v, f))
                                }
                            })
                            .collect()
                    };
                    scenarios.push(Scenario {
                        name: format!("B1={} B0_Hz={} input={p} fraction={f}", r.b1, r.b0),
                        values: values(0.),
                        repeats: vec![values(-0.5), values(0.5)],
                    });
                }
            }
        }
        let mut result = json!(assess(Study {
            unit: "relative signal".into(),
            scenarios,
            calibration: None,
            bayes: priors.remove(names[t])
        })?);
        result["tissue"] = json!(names[t]);
        if t != 0 {
            result["subtract_magnitude_of"] = json!(names[0]);
        }
        reports.push(result);
    }
    if !priors.is_empty() {
        return Err(Kind::Usage.error("unknown Bayesian tissue label"));
    }
    Ok(json!({"scope":"sampled fields, tissue inputs and fractions only",
        "inputs":std::iter::once(&a.input).chain(&a.confidence_input).collect::<Vec<_>>(),
        "readouts":indices,"reports":reports}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confidence_mixes_complex_signals_before_magnitude() {
        assert_eq!(contrast((1., 0.), (-1., 0.), 0.5), -1.);
        assert_eq!(contrast((1., 0.), (0., 2.), 1.), 1.);
    }
}
