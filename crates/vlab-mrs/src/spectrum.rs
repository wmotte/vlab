use vlab_primitives::fft::fft_1d;

/// FFT-shifted spectrum `S(f) = sum_k fid[k] exp(-i 2pi f k dt)` (peak at `+nu` for `e^{+i 2pi nu t}`).
pub(super) fn compute_spectrum(fid: &[[f64; 2]], bandwidth_hz: f64) -> (Vec<[f64; 2]>, Vec<f64>) {
    let n = fid.len();
    let mut raw: Vec<[f64; 2]> = fid.to_vec();
    // Apply half-weight to t=0 point (standard MRS baseline phase correction, removes DC pedestal).
    if let Some(first) = raw.first_mut() {
        first[0] *= 0.5;
        first[1] *= 0.5;
    }
    fft_1d(&mut raw, false);
    let half = n / 2;
    let df = bandwidth_hz / n as f64;
    let mut spec = Vec::with_capacity(n);
    let mut freq = Vec::with_capacity(n);
    for idx in 0..n {
        let shifted = (idx + n - half) % n;
        let k_signed = idx as isize - half as isize;
        spec.push(raw[shifted]);
        freq.push(k_signed as f64 * df);
    }
    (spec, freq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;
    use vlab_primitives::linalg::C64;

    fn dft_direct(input: &[C64]) -> Vec<C64> {
        let n = input.len();
        let mut out = vec![C64::ZERO; n];
        for (k, slot) in out.iter_mut().enumerate() {
            let step = C64::from_angle(-TAU * k as f64 / n as f64);
            let mut w = C64::ONE;
            let mut sum = C64::ZERO;
            for &x in input {
                sum = sum.add(x.mul(w));
                w = w.mul(step);
            }
            *slot = sum;
        }
        out
    }

    #[test]
    fn any_length_matches_the_direct_sum() {
        for n in [1usize, 2, 3, 5, 12, 97, 250, 1000, 1023] {
            let x: Vec<C64> = (0..n)
                .map(|k| C64::new((0.7 * k as f64).sin() + 0.1, (1.3 * k as f64).cos()))
                .collect();
            let mut fast: Vec<[f64; 2]> = x.iter().map(|c| [c.re, c.im]).collect();
            fft_1d(&mut fast, false);
            for (k, (a, b)) in fast.iter().zip(dft_direct(&x)).enumerate() {
                assert!((a[0] - b.re).hypot(a[1] - b.im) < 1e-11 * n as f64, "n={n} k={k}");
            }
        }
    }
}
