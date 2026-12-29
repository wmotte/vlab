use serde::Serialize;
use std::f64::consts::TAU;
use vlab_primitives::Nucleus;
use vlab_primitives::complex::{cadd as c_add, csub as c_sub};
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::{RfUse, Sequence};

/// Exact analytical integral of `(g0 + slope * (t - a)) * exp(i * omega * t)` over `[a, b]`.
#[inline]
fn integrate_linear_exp(a: f64, b: f64, g0: f64, g1: f64, omega: f64) -> [f64; 2] {
    let dt = b - a;
    if dt <= 1e-18 {
        return [0.0, 0.0];
    }
    if (omega * dt).abs() < 1e-4 {
        // 3-point Gauss-Legendre avoids 0/0 cancellation near omega -> 0.
        let gl_x = [-0.6_f64.sqrt(), 0.0, 0.6_f64.sqrt()];
        let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
        let mid = 0.5 * (a + b);
        let half = 0.5 * dt;
        let mut re = 0.0;
        let mut im = 0.0;
        for (&xi, &wi) in gl_x.iter().zip(&gl_w) {
            let t = mid + half * xi;
            let u = 0.5 * (1.0 + xi);
            let g = g0 + u * (g1 - g0);
            let (s, c) = (omega * t).sin_cos();
            let w = wi * dt * g;
            re += w * c;
            im += w * s;
        }
        return [re, im];
    }
    let (sa, ca) = (omega * a).sin_cos();
    let (sb, cb) = (omega * b).sin_cos();
    let slope = (g1 - g0) / dt;
    // (g1*e^{i w b} - g0*e^{i w a}) / (i w) + slope * (e^{i w b} - e^{i w a}) / w^2
    let inv_w = 1.0 / omega;
    let inv_w2 = inv_w * inv_w;
    let num_re = g1 * cb - g0 * ca;
    let num_im = g1 * sb - g0 * sa;
    // (num_re + i num_im) / (i w) = (num_im - i num_re) / w
    let re = num_im * inv_w + slope * (cb - ca) * inv_w2;
    let im = -num_re * inv_w + slope * (sb - sa) * inv_w2;
    [re, im]
}

/// The part of a sequence that encodes motion: from the excitation to the echo.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EncodingWindow {
    pub from_s: f64,
    pub to_s: f64,
    /// Centres of the refocusing pulses in between; each one turns the phase gathered before it.
    pub refocus_s: Vec<f64>,
}

impl EncodingWindow {
    /// Reads the window from the pulses and readouts of `seq`: from the centre of the excitation to
    /// the centre of the readout, or the given `from_s` and `to_s`. A file without an excitation
    /// starts at zero, one without a readout ends with the file. Given `refocus_s` replace the
    /// refocusing pulses of the file.
    pub fn of(
        seq: &Sequence,
        from_s: Option<f64>,
        to_s: Option<f64>,
        refocus_s: &[f64],
    ) -> Result<Self, Error> {
        let usage = |m: &str| Err(Kind::Usage.error(m));
        if from_s.iter().chain(&to_s).chain(refocus_s).any(|t| !t.is_finite()) {
            return usage("the times of the encoding window must be finite");
        }
        let (mut excitations, mut unnamed, mut refocusing, mut readouts) =
            (Vec::new(), 0usize, Vec::new(), Vec::new());
        let mut t = 0.0;
        for block in &seq.blocks {
            if let Some(e) = block.rf.map(|i| &seq.rf[i]) {
                let centre = t + e.delay + e.center_time();
                match e.use_ {
                    RfUse::Excitation => excitations.push(centre),
                    RfUse::Refocusing => refocusing.push(centre),
                    RfUse::Undefined | RfUse::Other => unnamed += 1,
                    RfUse::Inversion | RfUse::Saturation | RfUse::Preparation => {}
                }
            }
            if let Some(a) = block.adc.map(|i| &seq.adc[i]) {
                readouts.push(t + a.delay + 0.5 * a.samples as f64 * a.dwell);
            }
            t += block.duration;
        }
        let from_s = match (from_s, &excitations[..]) {
            (Some(t), _) => t,
            (None, _) if unnamed > 0 => {
                return usage(
                    "the file does not say what every pulse is for: give the start of the encoding",
                );
            }
            (None, []) => 0.0,
            (None, [one]) => *one,
            (None, _) => {
                return usage("the file has several excitations: give the encoding window");
            }
        };
        readouts.retain(|&r| r > from_s);
        let to_s = match (to_s, &readouts[..]) {
            (Some(t), _) => t,
            (None, []) => t,
            (None, [one]) => *one,
            (None, _) => {
                return usage("the file has several readouts: give the end of the encoding window");
            }
        };
        if from_s < 0.0 || to_s <= from_s {
            return usage("the encoding window must start at or after zero and end later");
        }
        let mut refocus_s = if refocus_s.is_empty() { refocusing } else { refocus_s.to_vec() };
        refocus_s.retain(|&r| r > from_s && r < to_s);
        refocus_s.sort_by(f64::total_cmp);
        Ok(EncodingWindow { from_s, to_s, refocus_s })
    }
}

/// Exact complex MRE motion-encoding gradient (MEG) sensitivity
/// `xi = gamma * int s(t) * G_axis(t) * exp(i * 2 pi * freq_hz * t) dt` in rad/m over `window`,
/// where `s(t)` is `+1` after the last refocusing pulse and changes sign at each one before it.
/// Time counts from the start of the file, also for the phase of the vibration.
///
/// For a harmonic displacement `u(x, t) = Re[U(x) * exp(i * (2 pi * freq_hz * t + theta))]`,
/// the phase `+2 pi int gamma G . u dt` of `vlab signal` is `dphi(x) = Re[xi * U(x) * exp(i * theta)]`.
/// Images of `vlab image` carry minus that phase; see [`PhaseSign`].
pub fn meg_encoding_efficiency(
    seq: &Sequence,
    axis: usize,
    freq_hz: f64,
    window: &EncodingWindow,
    nucleus: Nucleus,
) -> Result<[f64; 2], Error> {
    if axis >= 3 {
        return Err(Kind::Usage.error("MEG gradient axis must be 0, 1, or 2"));
    }
    if !freq_hz.is_finite() || freq_hz < 0.0 {
        return Err(Kind::Usage.error("MEG frequency must be finite and >= 0"));
    }
    let gamma = nucleus.gamma_rad_per_s_t()?;
    let omega = TAU * freq_hz;
    if !omega.is_finite() {
        return Err(Kind::Usage.error("MEG angular frequency overflows f64"));
    }
    let mut sum = [0.0, 0.0];
    let mut t_block = 0.0;

    for block in &seq.blocks {
        if let Some(gid) = block.gradients[axis] {
            for seg in seq.gradients[gid].windows(2) {
                let (t0, g0) = seg[0];
                let (t1, g1) = seg[1];
                if t1 <= t0 {
                    continue;
                }
                let (start, end) = (t_block + t0, t_block + t1);
                let at = |t: f64| g0 + (t - start) / (end - start) * (g1 - g0);
                let stop = end.min(window.to_s);
                let mut a = start.max(window.from_s);
                while a < stop {
                    let passed = window.refocus_s.partition_point(|&r| r <= a);
                    let b = window.refocus_s.get(passed).map_or(stop, |&r| r.min(stop));
                    let v = integrate_linear_exp(a, b, at(a), at(b), omega);
                    let even = (window.refocus_s.len() - passed).is_multiple_of(2);
                    sum = if even { c_add(sum, v) } else { c_sub(sum, v) };
                    a = b;
                }
            }
        }
        t_block += block.duration;
    }
    Ok([sum[0] * gamma, sum[1] * gamma])
}
