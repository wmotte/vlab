//! The signal of a sequence in a few numbers per image, for whoever cannot read every echo.

use crate::signal::{Program, Signal};
use std::f64::consts::PI;

/// Points per voxel at which the image of a point is worked out; between them it runs straight.
const FINE: usize = 16;

/// One image: what the train of readouts gives that the definition TrainLength marks.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    /// Signal of the central, the first and the last readout of the train.
    pub center: (f64, f64),
    pub first: (f64, f64),
    pub last: (f64, f64),
    /// Width at half height of the image of a point, in metres, along the axis that the train
    /// encodes. `None` if the readouts do not lie evenly on one line of k-space.
    pub width: Option<f64>,
    /// The same, relative to a train with equal signal everywhere. Above 1 the image is blurred.
    pub widening: Option<f64>,
}

/// Empty if the file does not say which readouts form an image.
/// Only the echo of each readout that comes without `Program::with_all_echoes` counts.
pub fn images(p: &Program, s: &Signal) -> Vec<Image> {
    let one = |(train, &center): (&Vec<usize>, &usize)| {
        let length = train.len();
        let k: Vec<[f64; 3]> = train.iter().map(|&j| p.readouts[j].k).collect();
        let signal: Vec<(f64, f64)> = train.iter().map(|&j| s.transverse[j]).collect();
        let line = line(&k);
        let width = line.as_ref().and_then(|k| width(k, &signal));
        let even = line.as_ref().and_then(|k| width_of_even(k));
        Image {
            center: s.transverse[center],
            first: signal[0],
            last: signal[length - 1],
            width,
            widening: width.zip(even).map(|(a, b)| a / b),
        }
    };
    p.trains.iter().zip(&p.images).map(one).collect()
}

fn width_of_even(k: &[f64]) -> Option<f64> {
    width(k, &vec![(1.0, 0.0); k.len()])
}

/// The places along the axis that the readouts encode, if they are even there in some order and the
/// other axes stand still.
fn line(k: &[[f64; 3]]) -> Option<Vec<f64>> {
    let range = |axis: usize| {
        let (low, high) = k
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), k| (l.min(k[axis]), h.max(k[axis])));
        high - low
    };
    let axis = (0..3).max_by(|&a, &b| range(a).total_cmp(&range(b)))?;
    if k.len() < 3 {
        return None;
    }
    let step = range(axis) / (k.len() - 1) as f64;
    let mut sorted: Vec<f64> = k.iter().map(|k| k[axis]).collect();
    sorted.sort_by(f64::total_cmp);
    let even = sorted.windows(2).all(|w| (w[1] - w[0] - step).abs() < 0.01 * step);
    let still = (0..3).all(|a| a == axis || range(a) < 0.01 * step);
    (step > 0.0 && even && still).then(|| k.iter().map(|k| k[axis]).collect())
}

/// Full width at half height of the image of a point. `k` in cycles per metre, evenly spread.
fn width(k: &[f64], signal: &[(f64, f64)]) -> Option<f64> {
    let (low, high) =
        k.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), k| (l.min(*k), h.max(*k)));
    // Beyond one over the step the image repeats itself.
    let step = (high - low) / (k.len() - 1) as f64;
    let field = 1.0 / step;
    let n = k.len() * FINE;
    // Map each evenly spaced k sample to its exact integer bin index `0..k.len()` and compute
    // the zero-padded O(N log N) inverse DFT `sum_j s_j * exp(+i 2 pi j * i / n)`.
    let mut buf = vec![[0.0_f64; 2]; n];
    let mut exact_bins = true;
    for (&kj, &(sr, si)) in k.iter().zip(signal) {
        let pos = (kj - low) / step;
        let idx = pos.round() as isize;
        if idx < 0 || idx as usize >= n || (pos - idx as f64).abs() > 1e-6 {
            exact_bins = false;
            break;
        }
        buf[idx as usize][0] += sr;
        buf[idx as usize][1] += si;
    }
    let height: Vec<f64> = if exact_bins {
        vlab_primitives::fft::fft_1d(&mut buf, true);
        // `fft_1d(..., true)` divides by `n`; scale cancels in FWHM ratio `half = height[top] / 2`.
        buf.iter().map(|v| v[0].hypot(v[1])).collect()
    } else {
        (0..n)
            .map(|i| {
                let x = field * i as f64 / n as f64;
                let sum = k.iter().zip(signal).fold((0.0, 0.0), |sum, (k, s)| {
                    let (sin, cos) = (2.0 * PI * (k - low) * x).sin_cos();
                    (sum.0 + s.0 * cos - s.1 * sin, sum.1 + s.0 * sin + s.1 * cos)
                });
                sum.0.hypot(sum.1)
            })
            .collect()
    };
    let top = (0..n).max_by(|&a, &b| height[a].total_cmp(&height[b]))?;
    let half = height[top] / 2.0;
    // Steps from the top to half of it, in one direction.
    let side = |step: usize| {
        (1..n).find_map(|i| {
            let (before, after) =
                (height[(top + (i - 1) * step) % n], height[(top + i * step) % n]);
            (after < half).then(|| (i - 1) as f64 + (before - half) / (before - after))
        })
    };
    Some((side(1)? + side(n - 1)?) * field / n as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 200 lines for voxels of 1 mm.
    fn lines() -> Vec<f64> {
        (0..200).map(|i| f64::from(i - 100) / 0.2).collect()
    }

    #[test]
    fn width_of_known_shapes() {
        // Equal signal gives a sinc, which is at half its height 1.2067 voxels wide.
        let k = lines();
        let sinc = width_of_even(&k).unwrap();
        assert!((sinc / 1.2067e-3 - 1.0).abs() < 1e-3, "{sinc}");
        // A Gaussian exp(-k^2 / 2 s^2) gives a Gaussian of width sqrt(2 ln 2) / (pi s).
        let s = 100.0;
        let signal: Vec<_> = k.iter().map(|k| ((-k * k / (2.0 * s * s)).exp(), 0.0)).collect();
        let right = (2.0 * 2f64.ln()).sqrt() / (PI * s);
        let found = width(&k, &signal).unwrap();
        assert!((found / right - 1.0).abs() < 2e-3, "{found} instead of {right}");
    }

    #[test]
    fn neither_the_order_nor_a_common_phase_changes_the_width() {
        let k = lines();
        let decay = |k: &f64| ((-(k + 500.0) / 300.0).exp(), 0.0);
        let signal: Vec<_> = k.iter().map(decay).collect();
        let right = width(&k, &signal).unwrap();
        let (k2, s2): (Vec<_>, Vec<_>) =
            (0..200).map(|i| (k[i * 77 % 200], (0.0, -signal[i * 77 % 200].0))).unzip();
        assert!((width(&k2, &s2).unwrap() / right - 1.0).abs() < 1e-9);
    }

    #[test]
    fn only_an_even_line_has_a_width() {
        let on =
            |f: &dyn Fn(f64) -> [f64; 3]| line(&lines().iter().map(|k| f(*k)).collect::<Vec<_>>());
        assert!(on(&|k| [-2.5, 0.0, k]).is_some());
        assert!(on(&|k| [k, 0.0, k]).is_none(), "oblique");
        assert!(on(&|k| [0.0, 0.0, k * k.abs()]).is_none(), "uneven");
        assert!(on(&|_| [0.0; 3]).is_none(), "no encoding");
        assert!(line(&[[0.0; 3]]).is_none());
    }
}
