//! Replay the excitation history of the public 0.55 T variable-flip-angle
//! phantom protocol.
//! Each excitation starts with zero transverse magnetisation. This assumption
//! makes the RF phase irrelevant to the local magnitude and reduces the
//! history to affine maps of Mz. This example does not reconstruct an image.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, fs, io};
use vlab::{
    GAMMA_HZ_PER_T,
    autodiff::bloch::{Lineshape, pulse_affine},
    pulse::Rf,
    seq::{self, Sequence},
    tissue::Tissue,
};

const SOURCE: &str = "65316ace69c58cd825dbfafc672e0d34571a60b8a1f5867cf4e4683d571bcead";
const LINES: usize = 128 * 56;
const WARMUP: usize = 100;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Vial {
    t1_s: f64,
    t2_s: f64,
    transmit: f64,
    position_m: f64,
}

#[derive(Serialize)]
struct Train {
    angle_deg: f64,
    #[serde(skip)]
    rf: Rf,
    #[serde(skip)]
    runs: Vec<Run>,
    centre_rf: usize,
    centre_ky_kz_per_m: [f64; 2],
    te_s: f64,
    min_tr_us: u32,
    max_tr_us: u32,
    gradient_hz_m: f64,
    adc_blocks: usize,
}

struct Run {
    tr_us: u32,
    count: usize,
    read_first: bool,
}

impl Train {
    fn from_blocks(seq: &Sequence, starts: &[usize], expected: f64) -> Result<Self> {
        let n = starts.len() - 1;
        if n != LINES + WARMUP {
            return Err("unexpected number of RF blocks".into());
        }
        let block = &seq.blocks[starts[0]];
        let event = &seq.rf[block.rf.ok_or("missing RF")?];
        let rf = &event.rf;
        let (x, y) = rf.b1.iter().fold((0., 0.), |(x, y), b| (x + b.0, y + b.1));
        let angle = x.hypot(y) * rf.dt * GAMMA_HZ_PER_T * 360.;
        if (angle - expected).abs() > 1e-4 {
            return Err("RF area and stated angle differ".into());
        }
        let g = seq.gradient_moment(starts[0], event.delay, event.delay + rf.duration())?;
        let gradient_hz_m = g[2] / rf.duration();
        let mut trs = Vec::with_capacity(n);
        let mut closest = f64::INFINITY;
        let mut centre_rf = 0;
        let mut centre = [0.; 2];
        let mut te_s = 0.;
        let mut adc_blocks = 0;
        for (i, pair) in starts.windows(2).enumerate() {
            let from = pair[0];
            let mut duration = 0.;
            let mut moment = [0.; 3];
            let mut acquired = false;
            for j in from..pair[1] {
                let b = &seq.blocks[j];
                let begin = if j == from { event.delay + event.center_time() } else { 0. };
                if let Some(idx) = b.adc {
                    if acquired {
                        return Err("two ADC blocks per excitation".into());
                    }
                    acquired = true;
                    let adc = &seq.adc[idx];
                    let mid = adc.delay + adc.dwell * (adc.samples as f64 / 2.);
                    let here = seq.gradient_moment(j, begin, mid)?;
                    let ky = moment[1] + here[1];
                    let kz = moment[2] + here[2];
                    let dist = ky.hypot(kz);
                    if dist < closest {
                        closest = dist;
                        centre_rf = i;
                        centre = [ky, kz];
                        te_s = duration + mid - event.delay - event.center_time();
                    }
                }
                if !acquired {
                    let part = seq.gradient_moment(j, begin, b.duration)?;
                    for d in 0..3 {
                        moment[d] += part[d];
                    }
                }
                duration += b.duration;
            }
            if acquired != (i >= WARMUP) {
                return Err("wrong dummy readout count".into());
            }
            adc_blocks += usize::from(acquired);
            let us = duration * 1e6;
            if (us - us.round()).abs() > 1e-6 || duration < rf.duration() {
                return Err("bad repetition interval".into());
            }
            trs.push(us.round() as u32);
        }
        if closest > 1e-3 || te_s < rf.duration() / 2. {
            return Err(format!("no central line, closest ky,kz = {centre:?}").into());
        }
        // Split at the readout as well as at changes in TR.
        let mut runs: Vec<Run> = Vec::new();
        for (i, &tr_us) in trs.iter().enumerate() {
            if i != centre_rf
                && let Some(last) = runs.last_mut()
                && last.tr_us == tr_us
            {
                last.count += 1;
            } else {
                runs.push(Run { tr_us, count: 1, read_first: i == centre_rf });
            }
        }
        Ok(Self {
            angle_deg: expected,
            rf: rf.clone(),
            runs,
            centre_rf,
            centre_ky_kz_per_m: centre,
            te_s,
            min_tr_us: *trs.iter().min().ok_or("no RF")?,
            max_tr_us: *trs.iter().max().ok_or("no RF")?,
            gradient_hz_m,
            adc_blocks,
        })
    }

    fn play(&self, vial: Vial, mut z: f64) -> (f64, f64) {
        let Vial { t1_s: t1, t2_s: t2, transmit, position_m } = vial;
        // A flat slice gradient covers the whole RF waveform in this file.
        // In the low-level Bloch API the sign of the physical offset is reversed.
        let off = -self.gradient_hz_m * position_m;
        let rf = &self.rf;
        // Only column z and the translation act on a spoiled initial state.
        let water = Tissue::water(1., t1, t2, t2);
        let (a, b) = pulse_affine(&water.pools, Lineshape::Lorentz, rf, transmit, |_| off, None);
        let mut signal = 0.;
        for r in &self.runs {
            if r.read_first {
                let x = b[0] + z * a[0][2];
                let y = b[1] + z * a[1][2];
                signal = x.hypot(y) * (-(self.te_s - rf.duration() / 2.) / t2).exp();
            }
            let decay = (-(f64::from(r.tr_us) * 1e-6 - rf.duration()) / t1).exp();
            z = advance(z, decay * a[2][2], 1. + decay * (b[2] - 1.), r.count);
        }
        (signal, z)
    }
}

/// Apply z -> a z + b repeatedly without dividing by 1 - a near zero angle.
fn advance(mut z: f64, mut a: f64, mut b: f64, mut count: usize) -> f64 {
    while count > 0 {
        if count & 1 == 1 {
            z = a.mul_add(z, b);
        }
        b = a.mul_add(b, b);
        a *= a;
        count >>= 1;
    }
    z
}

fn run(trains: &[Train], vial: Vial) -> Result<Vec<f64>> {
    if ![vial.t1_s, vial.t2_s, vial.transmit].into_iter().all(|x| x.is_finite() && x > 0.)
        || !vial.position_m.is_finite()
    {
        return Err("invalid relaxation, transmit or position".into());
    }
    Tissue::water(1., vial.t1_s, vial.t2_s, vial.t2_s).pools.validate()?;
    let mut z = 1.;
    let mut curve = Vec::with_capacity(trains.len());
    for train in trains {
        let (m, next) = train.play(vial, z);
        if !m.is_finite() || !next.is_finite() {
            return Err("non-finite magnetisation".into());
        }
        z = next;
        curve.push(m);
    }
    Ok(curve)
}

fn main() -> Result<()> {
    let path = env::args_os().nth(1).ok_or("expected VFAT1Mapping_TR23.seq")?;
    let text = fs::read_to_string(path)?;
    if format!("{:x}", Sha256::digest(text.as_bytes())) != SOURCE {
        return Err("this replay is specific to the released VFAT1Mapping_TR23.seq".into());
    }
    let seq = seq::parse(&text, 0.55)?;
    let angles = seq.definition_numbers("FA").ok_or("missing flip angles")?;
    let mut starts: Vec<_> =
        seq.blocks.iter().enumerate().filter_map(|(i, b)| b.rf.map(|_| i)).collect();
    let size = LINES + WARMUP;
    if !seq.signed || angles.len() != 7 || starts.len() != angles.len() * size {
        return Err("unexpected file or excitation count".into());
    }
    starts.push(seq.blocks.len());
    let trains = angles
        .iter()
        .enumerate()
        .map(|(i, &a)| Train::from_blocks(&seq, &starts[i * size..=(i + 1) * size], a))
        .collect::<Result<Vec<_>>>()?;
    let cases: Vec<Vial> = serde_json::from_reader(io::stdin().lock())?;
    if cases.is_empty() {
        return Err("empty set of vials".into());
    }
    let curves = cases.into_iter().map(|v| run(&trains, v)).collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(
        io::stdout().lock(),
        &serde_json::json!({"trains":trains,"signals":curves}),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab::pulse;

    fn periodic(angle: f64) -> Train {
        Train {
            angle_deg: angle,
            rf: pulse::block(1e-10, angle),
            runs: vec![
                Run { tr_us: 23000, count: 4000, read_first: false },
                Run { tr_us: 23000, count: 1, read_first: true },
            ],
            te_s: 0.004,
            centre_rf: 4000,
            centre_ky_kz_per_m: [0.; 2],
            min_tr_us: 23000,
            max_tr_us: 23000,
            gradient_hz_m: 0.,
            adc_blocks: 1,
        }
    }

    #[test]
    fn short_pulses_converge_to_ernst() {
        let vial = Vial { t1_s: 0.87, t2_s: 0.07, transmit: 0.92, position_m: 0. };
        let e = (-0.023 / vial.t1_s).exp();
        for angle in [0., 1., 30., 90., 180.] {
            let train = periodic(angle);
            let a = angle.to_radians() * vial.transmit;
            let ideal = a.sin() * (1. - e) / (1. - e * a.cos()) * (-0.004 / vial.t2_s).exp();
            let (m, _) = train.play(vial, 1.);
            assert!((m - ideal).abs() < 1e-9, "{m} vs {ideal}");
        }
    }

    #[test]
    fn finite_rf_and_relaxation_match_explicit_bloch_steps() {
        let vial = Vial { t1_s: 0.71, t2_s: 0.05, transmit: 1.04, position_m: 0.02 };
        let mut train = periodic(16.);
        train.rf =
            Rf { dt: 1e-6, b1: (0..200).map(|k| ((k as f64 * 0.02).sin() * 1e-5, 3e-6)).collect() };
        train.gradient_hz_m = 49000.;
        train.runs[0].count = 17;
        train.runs[1].count = 4;
        train.runs[1].tr_us = 23530;
        let (signal, end) = train.play(vial, 0.2);
        let rf = train.rf.scaled(vial.transmit);
        let mut z = 0.2;
        for i in 0..21 {
            let m = vlab::bloch::pulse([0., 0., z], &rf, vial.t1_s, vial.t2_s, -980.);
            if i == 17 {
                let read = m[0].hypot(m[1]) * (-0.0039 / vial.t2_s).exp();
                assert!((signal - read).abs() < 1e-12);
            }
            let tr = if i < 17 { 0.023 } else { 0.02353 };
            z = 1. + (m[2] - 1.) * (-(tr - rf.duration()) / vial.t1_s).exp();
        }
        assert!((z - end).abs() < 1e-12);
    }

    #[test]
    fn repeated_maps_preserve_zero_and_long_runs() {
        for n in [0usize, 1, 2, 7, 128, 4001] {
            for (a, b) in [(-0.027, 0.98), (0., 1.), (0.998, 0.001), (1., 0.00001)] {
                let direct = (0..n).fold(0.2, |x, _| x * a + b);
                assert!((direct - advance(0.2, a, b, n)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn reject_invalid_inputs() {
        let trains = [periodic(12.)];
        let good = Vial { t1_s: 0.7, t2_s: 0.04, transmit: 1., position_m: 0. };
        for bad in [
            Vial { t1_s: 0., ..good },
            Vial { t2_s: -0.1, ..good },
            Vial { transmit: f64::NAN, ..good },
            Vial { t1_s: f64::from_bits(1), ..good },
            Vial { t2_s: f64::from_bits(1), ..good },
            Vial { transmit: f64::MAX, ..good },
            Vial { position_m: f64::INFINITY, ..good },
        ] {
            assert!(run(&trains, bad).is_err());
        }
    }
}
