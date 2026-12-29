//! Phase-contrast diagnostics on velocity samples and periodic flow measurements.
//! Velocities use the positive phase of vlab signal. Complex values are summed
//! before measuring phase, with no background phase or relaxation assumed.
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use vlab_primitives::error::{Error, Kind};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cycle {
    pub times_s: Vec<f64>,
    pub flow_ml_s: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub name: String,
    pub source: Cycle,
    pub target: Cycle,
}
#[derive(Serialize, Debug)]
pub struct Comparison {
    pub name: String,
    pub rms_sinusoid_ml_s: f64,
    pub rms_linear_ml_s: f64,
    /// Reference, sinusoid and linear interpolation, all on the target times.
    pub means_ml_s: [f64; 3],
    pub peaks_ml_s: [f64; 3],
}
impl Cycle {
    fn period(&self) -> Result<f64, Error> {
        let n = self.times_s.len();
        if n < 3
            || self.flow_ml_s.len() != n
            || !self.times_s.iter().chain(&self.flow_ml_s).all(|x| x.is_finite())
            || self.times_s.windows(2).any(|p| p[1] <= p[0])
        {
            return Err(Kind::Usage
                .error("a cycle needs at least three increasing times and matched finite flows"));
        }
        let period = (self.times_s[n - 1] - self.times_s[0]) * (n as f64 / (n - 1) as f64);
        if !period.is_finite() || period <= 0. {
            return Err(Kind::Usage.error("invalid period"));
        }
        Ok(period)
    }
}

pub fn compare(t: &Transfer) -> Result<Comparison, Error> {
    let s = &t.source;
    let period = s.period()?;
    let target_period = t.target.period()?;
    let n = s.times_s.len();
    let mut c = [0.; 3];
    for (&time, &q) in s.times_s.iter().zip(&s.flow_ml_s) {
        let (sin, cos) = (TAU * ((time - s.times_s[0]) / period)).sin_cos();
        c[0] += q;
        c[1] += 2. * q * cos;
        c[2] += 2. * q * sin;
    }
    let [mean, a, b] = c.map(|x| x / n as f64);
    let mut means = [0.; 3];
    let mut peaks = [f64::NEG_INFINITY; 3];
    let mut err = [0.; 2];
    for (&time, &q) in t.target.times_s.iter().zip(&t.target.flow_ml_s) {
        let phase = (time / target_period - s.times_s[0] / period).rem_euclid(1.);
        let at = s.times_s[0] + phase * period;
        let i = s.times_s.partition_point(|&x| x <= at).saturating_sub(1);
        let next = if i + 1 == n { s.times_s[0] + period } else { s.times_s[i + 1] };
        let w = (at - s.times_s[i]) / (next - s.times_s[i]);
        let linear = (1. - w) * s.flow_ml_s[i] + w * s.flow_ml_s[(i + 1) % n];
        let (sin, cos) = (TAU * phase).sin_cos();
        let data = [q, mean + a * cos + b * sin, linear];
        for (j, &v) in data.iter().enumerate() {
            means[j] += v;
            peaks[j] = peaks[j].max(v);
        }
        for j in 0..2 {
            err[j] += (data[j + 1] - q).powi(2);
        }
    }
    let m = t.target.times_s.len() as f64;
    if !means.iter().chain(&err).all(|x| x.is_finite()) {
        return Err(Kind::Usage.error("cycle arithmetic overflow"));
    }
    Ok(Comparison {
        name: t.name.clone(),
        rms_sinusoid_ml_s: (err[0] / m).sqrt(),
        rms_linear_ml_s: (err[1] / m).sqrt(),
        means_ml_s: means.map(|x| x / m),
        peaks_ml_s: peaks,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    pub name: String,
    /// Signed normal velocities from CFD or subvoxel sampling.
    pub velocity_m_s: Vec<f64>,
    pub area_mm2: Vec<f64>,
    pub venc_m_s: f64,
    /// Optional signal per unit area, e.g. from a prior inflow simulation.
    pub signal_weights: Option<Vec<f64>>,
    pub measured_ml_s: Option<f64>,
}

#[derive(Serialize, Debug)]
pub struct Flux {
    pub name: String,
    pub flow_ml_s: f64,
    pub error_ml_s: Option<f64>,
    pub signal_re_im: [f64; 2],
    pub coherence: f64,
    pub apparent_velocity_m_s: Option<f64>,
    pub reaches_venc: bool,
}

pub fn integrate(s: &Section) -> Result<Flux, Error> {
    let n = s.area_mm2.len();
    if n == 0
        || s.velocity_m_s.len() != n
        || !s.venc_m_s.is_finite()
        || s.venc_m_s <= 0.
        || s.measured_ml_s.is_some_and(|x| !x.is_finite())
        || s.area_mm2.iter().any(|&a| !a.is_finite() || a <= 0.)
        || s.signal_weights
            .as_ref()
            .is_some_and(|w| w.len() != n || w.iter().any(|&x| !x.is_finite() || x < 0.))
    {
        return Err(Kind::Usage.error("need matching areas, velocities and nonnegative signal weights with positive VENC and areas"));
    }
    let (mut q, mut w, mut re, mut im) = (0., 0., 0., 0.);
    let mut alias = false;
    for (i, (&v, &a)) in s.velocity_m_s.iter().zip(&s.area_mm2).enumerate() {
        let weight = a * s.signal_weights.as_ref().map_or(1., |x| x[i]);
        let (sin, cos) = (PI * (v / s.venc_m_s)).sin_cos();
        q += v * a;
        w += weight;
        re += weight * cos;
        im += weight * sin;
        alias |= v.abs() >= s.venc_m_s;
    }
    let error = s.measured_ml_s.map(|m| q - m);
    if w <= 0. || ![w, q, re, im, error.unwrap_or(0.)].iter().all(|v| v.is_finite()) {
        return Err(Kind::Usage.error("no signal or nonfinite flow"));
    }
    let coh = (re / w).hypot(im / w);
    Ok(Flux {
        name: s.name.clone(),
        flow_ml_s: q,
        error_ml_s: error,
        signal_re_im: [re / w, im / w],
        coherence: coh,
        apparent_velocity_m_s: (coh > 64. * f64::EPSILON).then(|| im.atan2(re) / PI * s.venc_m_s),
        reaches_venc: alias,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    #[serde(default)]
    pub rotation: Vec<Rotation>,
    #[serde(default)]
    pub cycles: Vec<Transfer>,
    #[serde(default)]
    pub sections: Vec<Section>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rotation {
    pub name: String,
    pub rpm: f64,
    pub ratio: f64,
    pub tilt_deg: f64,
}
#[derive(Serialize)]
pub struct Timing {
    pub name: String,
    pub rpm: f64,
    pub stretch: f64,
    pub shear_ms: f64,
    pub tilt_ms: f64,
}
/// Equivalent delay under simple shear from the singular values of [[1,s],[0,1]].
pub fn timing(r: &Rotation) -> Result<Timing, Error> {
    let w = r.rpm.abs() * (TAU / 60.);
    let shear_ms = (r.ratio - 1.) / r.ratio.sqrt() / w * 1000.;
    let tilt_ms = r.tilt_deg.abs().to_radians() / w * 1000.;
    if !r.rpm.is_finite() || r.ratio < 1. || !shear_ms.is_finite() || !tilt_ms.is_finite() {
        return Err(
            Kind::Usage.error("rotation needs a nonzero speed, axis ratio >=1 and finite tilt")
        );
    }
    Ok(Timing { name: r.name.clone(), rpm: r.rpm, stretch: r.ratio - 1., shear_ms, tilt_ms })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_hardware::motion::MotionModel;
    #[test]
    fn timing_preserves_units() {
        let mut r = Rotation { name: "test".into(), rpm: 60., ratio: 4., tilt_deg: 90. };
        let m = timing(&r).unwrap();
        assert!((m.shear_ms - 1500. / TAU).abs() < 1e-12 && (m.tilt_ms - 250.).abs() < 1e-12);
        r.rpm = 0.;
        assert!(timing(&r).is_err());
    }
    #[test]
    fn conservation_and_dephasing() {
        let mut s = Section {
            name: "inlet".into(),
            area_mm2: vec![2., 2.],
            velocity_m_s: vec![0.25, 0.75],
            venc_m_s: 1.,
            signal_weights: None,
            measured_ml_s: Some(2.),
        };
        let r = integrate(&s).unwrap();
        assert_eq!(r.error_ml_s, Some(0.));
        assert!((r.coherence - 0.5_f64.sqrt()).abs() < 1e-14);
        assert!((r.apparent_velocity_m_s.unwrap() - 0.5).abs() < 1e-14);
        s.area_mm2 = vec![1., 1.];
        s.velocity_m_s = vec![0.5, 1.5];
        let narrow = integrate(&s).unwrap();
        assert_eq!(narrow.flow_ml_s, r.flow_ml_s);
        assert!(narrow.reaches_venc && narrow.apparent_velocity_m_s.is_none());
        s.signal_weights = Some(vec![0., 1.]);
        let weighted = integrate(&s).unwrap();
        assert_eq!(weighted.flow_ml_s, 2.);
        assert!((weighted.apparent_velocity_m_s.unwrap() + 0.5).abs() < 1e-14);
        s.velocity_m_s[0] = f64::NAN;
        assert!(integrate(&s).is_err());
    }
    #[test]
    fn pulsatile_bifurcation_conserves_flux_and_tracks_fresh_spins() {
        let flux = |r: f64, v: f64, t: f64| {
            let model = MotionModel::PoiseuilleFlow {
                origin_m: [0.; 3],
                axis: [0., 0., 1.],
                radius_m: r,
                v_max_m_s: v,
                profile_exponent: 2.,
                pulsatile_amp: 0.5,
                freq_hz: 1.,
                phase_rad: 0.,
                periodic_length_m: Some(0.04),
                reset_on_wrap: true,
            };
            model.validate().unwrap();
            assert!(model.has_inflow_reset());
            if t == 0.25 {
                assert!(model.inflow_wrap_count([0.; 3], t) > 0)
            }
            let velocity_m_s =
                [0.25_f64, 0.75].map(|x| model.velocity_at([r * x.sqrt(), 0., 0.], t)[2]);
            integrate(&Section {
                name: "pipe".into(),
                velocity_m_s: velocity_m_s.to_vec(),
                area_mm2: vec![PI * (r * 1000.).powi(2) / 2.; 2],
                signal_weights: None,
                venc_m_s: 2.,
                measured_ml_s: None,
            })
            .unwrap()
            .flow_ml_s
        };
        for (time, scale) in [(0., 1.), (0.25, 1.5), (0.75, 0.5)] {
            let inlet = flux(0.004, 0.5, time);
            assert!((inlet - 4. * PI * scale).abs() < 1e-12);
            assert!((inlet - flux(0.002, 1., time) * 2.).abs() < 1e-12);
        }
    }
    #[test]
    fn periodic_linear_preserves_knots_and_crosses_seam() {
        let s = Cycle { times_s: vec![0., 1., 2., 3.], flow_ml_s: vec![1., 0., 1., 0.] };
        let target = Cycle { times_s: vec![0.5, 1.5, 2.5, 3.5], flow_ml_s: vec![0.5; 4] };
        let mut t = Transfer { name: "test".into(), source: s, target };
        assert_eq!(compare(&t).unwrap().rms_linear_ml_s, 0.);
        t.target.times_s[0] = 1.5;
        assert!(compare(&t).is_err());
    }
}
