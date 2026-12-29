//! Sampling error from independent repeats of the *whole* estimator. The first
//! run remains the primary result. Storage is independent of the repeat count.
use crate::{Error, Kind, McSettings, walker::split_mix};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sampling<T> {
    pub repeats: usize,
    pub walkers_per_repeat: usize,
    pub seed: u64,
    /// Multiply a scalar stderr by this factor for the approximate 95% half-width
    /// about its repeat mean, assuming independent, normal replicate estimates.
    pub mean_ci95_factor: f64,
    #[serde(flatten)]
    pub estimates: T,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Scalar {
    pub mean: f64,
    /// Standard error of one run, estimated by the sample SD across runs.
    pub stderr: f64,
    /// Pointwise Student interval for the repeat mean. No interval if the
    /// repeats have no measurable spread.
    pub mean_ci95: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Complex {
    pub re: Scalar,
    pub im: Scalar,
    pub cov_re_im: f64,
    /// RMS complex error of one run. Distinct from magnitude.stderr.
    pub stderr: f64,
    pub magnitude: Scalar,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Diffusion {
    pub signal: Complex,
    pub echoes: Vec<Complex>,
    pub adc_m2_s: Scalar,
    pub msd_m2: Scalar,
    pub kurtosis_app: Scalar,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Bloch {
    pub readouts: Vec<Complex>,
    pub mz: Vec<Scalar>,
}

/// Welford update. Until the last observation stderr and cov_re_im store
/// unnormalised central sums, avoiding another image-sized working buffer.
#[derive(Clone, Copy)]
pub struct Observation {
    n: usize,
    ci_factor: Option<f64>,
}

impl Observation {
    pub fn scalar(self, out: &mut Scalar, x: f64) -> Result<(), Error> {
        let d = x - out.mean;
        out.mean += d / self.n as f64;
        out.stderr += d * (x - out.mean);
        if !out.mean.is_finite() || !out.stderr.is_finite() {
            return Err(Kind::Unsettled.error("non-finite MC repeat statistic"));
        }
        if let Some(factor) = self.ci_factor {
            out.stderr = (out.stderr / (self.n - 1) as f64).sqrt();
            let half = out.stderr * factor;
            if half > 0.0 {
                out.mean_ci95 = Some([out.mean - half, out.mean + half]);
            }
        }
        Ok(())
    }

    pub fn complex(self, out: &mut Complex, [re, im]: [f64; 2]) -> Result<(), Error> {
        let dx = re - out.re.mean;
        self.scalar(&mut out.re, re)?;
        self.scalar(&mut out.im, im)?;
        self.scalar(&mut out.magnitude, re.hypot(im))?;
        out.cov_re_im += dx * (im - out.im.mean);
        if self.ci_factor.is_some() {
            out.cov_re_im /= (self.n - 1) as f64;
            out.stderr = out.re.stderr.hypot(out.im.stderr);
        }
        Ok(())
    }

    pub fn series<T: Default, V>(
        self,
        out: &mut Vec<T>,
        values: impl ExactSizeIterator<Item = V>,
        mut add: impl FnMut(&mut T, V) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.n == 1 {
            out.resize_with(values.len(), T::default);
        }
        if out.len() != values.len() {
            return Err(Kind::Unsettled.error("MC repeat changed output dimensions"));
        }
        for (slot, x) in out.iter_mut().zip(values) {
            add(slot, x)?;
        }
        Ok(())
    }
}

/// Keep seeds paired within a run (cells, coils, echoes and reference signals).
/// Change only the walker seed between runs. Never repeat again inside a cell.
pub fn repeat<R, T: Default>(
    settings: &McSettings,
    mut run: impl FnMut(&McSettings) -> Result<R, Error>,
    mut observe: impl FnMut(Observation, &mut T, &R) -> Result<(), Error>,
    warnings: impl Fn(&mut R) -> &mut Vec<String>,
) -> Result<(R, Option<Sampling<T>>), Error> {
    let count = settings.mc_repeats;
    if !(1..=1024).contains(&count) {
        return Err(Kind::Usage.error("mc_repeats must be in 1..=1024"));
    }
    if count == 1 {
        return Ok((run(settings)?, None));
    }
    let mut batch = settings.clone();
    batch.mc_repeats = 1;
    let mut first = run(&batch)?;
    let mut estimates = T::default();
    observe(Observation { n: 1, ci_factor: None }, &mut estimates, &first)?;
    let mean_ci95_factor = t95(count - 1) / (count as f64).sqrt();
    let mut state = settings.seed;
    for n in 2..=count {
        batch.seed = split_mix(&mut state);
        if batch.seed == settings.seed {
            batch.seed = split_mix(&mut state);
        }
        let mut next = run(&batch)?;
        observe(
            Observation { n, ci_factor: (n == count).then_some(mean_ci95_factor) },
            &mut estimates,
            &next,
        )?;
        for w in warnings(&mut next).drain(..) {
            if !warnings(&mut first).contains(&w) {
                warnings(&mut first).push(w);
            }
        }
    }
    Ok((
        first,
        Some(Sampling {
            repeats: count,
            walkers_per_repeat: settings.walkers,
            seed: settings.seed,
            mean_ci95_factor,
            estimates,
        }),
    ))
}

// t = sqrt(df) tan(theta) turns the Student density into cos(theta)^(df-1).
// Integrate by parts for the central probability, then invert once per report.
fn t95(df: usize) -> f64 {
    use std::f64::consts::FRAC_PI_2;
    let (mut lo, mut hi) = (0.0, FRAC_PI_2);
    for _ in 0..54 {
        let angle = (lo + hi) * 0.5;
        let (s, c) = angle.sin_cos();
        let (mut p, mut term, start) = if df % 2 == 1 {
            (angle / FRAC_PI_2, s * c / FRAC_PI_2, 3)
        } else {
            (s, s * c * c / 2.0, 4)
        };
        for k in (start..=df).step_by(2) {
            p += term;
            term *= c * c * (k - 1) as f64 / k as f64;
        }
        if p < 0.95 {
            lo = angle;
        } else {
            hi = angle;
        }
    }
    (df as f64).sqrt() * hi.tan()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradientSchedule, Substrate, simulate};

    #[test]
    fn student_quantiles_and_signed_covariance() {
        for (df, reference) in [
            (1, 12.7062047364),
            (2, 4.3026527297),
            (7, 2.3646242516),
            (30, 2.0422724563),
            (100, 1.9839715184),
        ] {
            assert!((t95(df) - reference).abs() < 1e-9);
        }
        let mut z = Complex::default();
        for (i, x) in [-1., 0., 1.].into_iter().enumerate() {
            Observation { n: i + 1, ci_factor: (i == 2).then_some(t95(2) / 3f64.sqrt()) }
                .complex(&mut z, [x, -2. * x])
                .unwrap();
        }
        assert_eq!(z.cov_re_im, -2.);
        assert_eq!(z.stderr, 5f64.sqrt());
        assert!((z.magnitude.stderr - (5f64 / 3.).sqrt()).abs() < 1e-14);
        assert!((z.re.mean_ci95.unwrap()[0] + 2.4841377117).abs() < 1e-9);
    }

    fn pgse() -> GradientSchedule {
        GradientSchedule::Pgse { g_t_m: [0.18, 0., 0.], delta_s: 0.003, big_delta_s: 0.010 }
    }

    #[test]
    fn independent_repeats_recover_free_diffusion_variance_and_echo() {
        let d = 2e-9;
        let sub = Substrate::Free { diffusivity_m2_s: d };
        let mut settings = McSettings {
            walkers: 128,
            dt_s: 1e-4,
            echo_times_s: vec![0.005, 0.013],
            ..Default::default()
        };
        let single = simulate(&sub, &pgse(), settings.clone()).unwrap();
        assert!(single.mc_uncertainty.is_none());
        assert!((single.echoes[1].stderr.unwrap() - single.stderr).abs() < 1e-13);
        assert!(single.echoes[0].stderr.unwrap() > 0.);
        settings.mc_repeats = 128;
        let got = simulate(&sub, &pgse(), settings).unwrap();
        assert_eq!(got.signal, single.signal);
        let report = got.mc_uncertainty.unwrap();
        let stats = report.estimates;
        let z = stats.signal;
        // For a unit phasor the complex variance is 1 - |E S|^2.
        let expected = (-got.b_s_m2 * d).exp();
        let rms = ((1. - expected * expected) / 128.).sqrt();
        assert!((z.re.mean - expected).abs() < 4. * rms / 128f64.sqrt());
        assert!((z.stderr / rms - 1.).abs() < 0.18, "{} vs {rms}", z.stderr);
        assert_eq!(z.stderr, stats.echoes[1].stderr);
        assert!(stats.adc_m2_s.stderr > 0. && stats.msd_m2.stderr > 0.);
    }

    #[test]
    fn invalid_counts_and_unestimable_error_are_distinct_from_zero_spread() {
        let sub = Substrate::Free { diffusivity_m2_s: 0. };
        let mut settings =
            McSettings { walkers: 1, dt_s: 1e-4, echo_times_s: vec![0.005], ..Default::default() };
        for n in [0, 1025] {
            settings.mc_repeats = n;
            assert!(simulate(&sub, &pgse(), settings.clone()).is_err());
        }
        settings.mc_repeats = 3;
        let r = simulate(&sub, &pgse(), settings).unwrap();
        assert!(r.echoes[0].stderr.is_none());
        assert!(r.warnings.iter().any(|w| w.contains("unavailable")));
        let z = r.mc_uncertainty.unwrap().estimates.signal;
        assert_eq!(z.stderr, 0.);
        assert!(z.re.mean_ci95.is_none());
        let step = Observation { n: 2, ci_factor: Some(1.) };
        assert!(step.scalar(&mut Scalar::default(), f64::NAN).is_err());
        assert!(step.series(&mut Vec::<Scalar>::new(), [0.].into_iter(), |_, _| Ok(())).is_err());
    }
}
