//! Mean super-Lorentzian absorption of a pulse over its power spectrum, with exact derivatives.
//!
//! The model of `mt::power_spectrum`: a pulse saturates the bound pool wherever its power lies, so
//! `sum_k P(f_k) g(f_k + offset)` replaces the line at the carrier. An optimiser needs that sum for
//! every place and every step, and its derivative to every sample. Hence the FFT, a table of the
//! line, and no joining of neighbouring frequencies: the sum stays smooth in all its inputs.

use std::{
    f64::consts::PI,
    sync::{Arc, Mutex, PoisonError},
};
use vlab_primitives::fft::fft_1d;
use vlab_primitives::mt::tabled_val_and_deriv;
use vlab_primitives::pulse::Rf;

/// Largest distance between the lines of the spectrum, in Hz.
const STEP: f64 = 100.0;
/// Below this frequency the line is flat, so the table starts here.
const FLAT_HZ: f64 = 1000.0;
/// Distance between the nodes of the table; cubic interpolation is then good to about 1e-8.
const NODE_HZ: f64 = 25.0;
/// Turn in cycles over one cell that a varying offset may add before cells are cut finer.
const TURN: f64 = 0.01;
const MOST_CUTS: f64 = 256.0;

/// The line of one bound pool: value and slope per node.
struct LineTable {
    nodes: Vec<(f64, f64)>,
}

impl LineTable {
    fn new(t2_bound: f64) -> Self {
        let count = ((1.2 / t2_bound - FLAT_HZ) / NODE_HZ).ceil().max(1.0) as usize + 1;
        let nodes = (0..count)
            .map(|i| {
                // Just above the edge, where the slope is that of the falling side.
                let f = FLAT_HZ * (1.0 + 1e-12) + i as f64 * NODE_HZ;
                tabled_val_and_deriv(f, t2_bound)
            })
            .collect();
        LineTable { nodes }
    }

    /// The frequency where the line has ended.
    fn end(&self) -> f64 {
        FLAT_HZ + (self.nodes.len() - 1) as f64 * NODE_HZ
    }

    /// The table for this pool; the last few stay in memory.
    fn of(t2_bound: f64) -> Arc<LineTable> {
        const MOST: usize = 16;
        static KNOWN: Mutex<Vec<(u64, Arc<LineTable>)>> = Mutex::new(Vec::new());
        let key = t2_bound.to_bits();
        let open = || KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = open().iter().find(|v| v.0 == key) {
            return found.1.clone();
        }
        let table = Arc::new(LineTable::new(t2_bound));
        let mut known = open();
        if known.len() >= MOST {
            known.remove(0);
        }
        known.push((key, table.clone()));
        table
    }

    #[inline]
    fn at(&self, f: f64) -> (f64, f64) {
        let u = (f.abs() - FLAT_HZ) / NODE_HZ;
        if u <= 0.0 {
            return (self.nodes[0].0, 0.0);
        }
        if !u.is_finite() || u >= (self.nodes.len().saturating_sub(1)) as f64 {
            return (0.0, 0.0);
        }
        let i = u as usize;
        let Some(&[(a, da), (b, db)]) = self.nodes.get(i..i + 2) else { return (0.0, 0.0) };
        let t = u - i as f64;
        let (da, db, rise) = (da * NODE_HZ, db * NODE_HZ, b - a);
        let (c2, c3) = (3.0 * rise - 2.0 * da - db, da + db - 2.0 * rise);
        let value = a + t * (da + t * (c2 + t * c3));
        let slope = (da + t * (2.0 * c2 + 3.0 * t * c3)) / NODE_HZ;
        (value, if f < 0.0 { -slope } else { slope })
    }
}

/// Mean of the line over the spectrum of one pulse, in s, with its derivatives.
#[derive(Clone, Debug, Default)]
pub struct Absorption {
    pub(crate) line: f64,
    /// To an offset that all samples share, in s/Hz.
    pub(crate) by_offset: f64,
    /// To the duration of a sample.
    pub(crate) by_dt: f64,
    /// To each sample of B1, and to the offset during each sample; empty unless asked for.
    pub(crate) by_b1: Vec<(f64, f64)>,
    pub(crate) by_sample_offset: Vec<f64>,
}

/// The spectrum of a pulse, for as many offsets as needed.
pub(crate) struct Spectrum {
    dt: f64,
    table: Arc<LineTable>,
    b1: Vec<(f64, f64)>,
    /// `sum |b1|^2`.
    size: f64,
    wave: Vec<[f64; 2]>,
}

impl Spectrum {
    pub(crate) fn new(rf: &Rf, t2_bound: f64) -> Self {
        Self::of(rf.b1.clone(), rf.dt, t2_bound)
    }

    fn of(b1: Vec<(f64, f64)>, dt: f64, t2_bound: f64) -> Self {
        let size = (2 * b1.len()).max((1.0 / (STEP * dt)).ceil() as usize).next_power_of_two();
        let mut wave = vec![[0.0; 2]; size];
        for (w, &(x, y)) in wave.iter_mut().zip(&b1) {
            *w = [x, y];
        }
        fft_1d(&mut wave, false);
        let size = b1.iter().map(|&(x, y)| x * x + y * y).sum();
        Spectrum { dt, table: LineTable::of(t2_bound), b1, size, wave }
    }

    /// The absorption of a pool at `offset` Hz in the `bloch` sign.
    pub(crate) fn at(&self, offset: f64, want_b1: bool) -> Absorption {
        let n = self.b1.len();
        if self.size <= 0.0 || !self.size.is_finite() {
            let by_b1 = if want_b1 { vec![(0.0, 0.0); n] } else { vec![] };
            return Absorption { by_b1, ..Default::default() };
        }
        let bins = self.wave.len();
        let step = 1.0 / (bins as f64 * self.dt);
        // Each bin holds the frequencies that differ by a multiple of the sampling rate.
        let mut weights = vec![0.0; if want_b1 { bins } else { 0 }];
        let (mut line, mut by_offset, mut by_dt) = (0.0, 0.0, 0.0);
        let per_bin = PI / bins as f64;
        let rate = bins as f64 * step;
        let end = self.table.end();
        for (bin, &[re, im]) in self.wave.iter().enumerate() {
            let power = re * re + im * im;
            if power == 0.0 && !want_b1 {
                continue;
            }
            let first = bin as f64 * step;
            let sin = (bin as f64 * per_bin).sin();
            let from = ((-end - offset - first) / rate).ceil() as i64;
            let to = ((end - offset - first) / rate).floor() as i64;
            let (mut value, mut slope, mut stretch) = (0.0, 0.0, 0.0);
            for turn in from..=to {
                let k = bin as f64 + turn as f64 * bins as f64;
                let share = if k == 0.0 { 1.0 } else { (sin / (k * per_bin)).powi(2) };
                let f = k * step;
                let (g, dg) = self.table.at(f + offset);
                value += share * g;
                slope += share * dg;
                stretch += share * dg * f;
            }
            line += power * value;
            by_offset += power * slope;
            by_dt -= power * stretch;
            if want_b1 {
                weights[bin] = value;
            }
        }
        let norm = 1.0 / (self.size * bins as f64);
        line *= norm;
        let mut by_b1 = vec![];
        if want_b1 {
            let mut back: Vec<[f64; 2]> =
                self.wave.iter().zip(&weights).map(|(c, w)| [c[0] * w, c[1] * w]).collect();
            fft_1d(&mut back, true);
            let scale = 2.0 / self.size;
            by_b1 = (self.b1.iter().zip(&back))
                .map(|(b, v)| (scale * (v[0] - line * b.0), scale * (v[1] - line * b.1)))
                .collect();
        }
        Absorption {
            line,
            by_offset: by_offset * norm,
            by_dt: by_dt * norm / self.dt,
            by_b1,
            by_sample_offset: vec![],
        }
    }
}

impl Absorption {
    /// The absorption of a pool whose offset, in Hz and the `bloch` sign, may differ per sample.
    pub(crate) fn new(
        rf: &Rf,
        t2_bound: f64,
        offset: impl Fn(usize) -> f64,
        want_b1: bool,
        want_sample_offset: bool,
    ) -> Self {
        let n = rf.b1.len();
        let mean = (0..n).map(&offset).sum::<f64>() / n.max(1) as f64;
        let largest = (0..n).map(|i| (offset(i) - mean).abs()).fold(0.0, f64::max);
        // What rounding leaves of a constant offset does not count.
        let varies = largest > 1e-9 * (1.0 + mean.abs());
        if !varies && !want_sample_offset {
            return Spectrum::new(rf, t2_bound).at(mean, want_b1);
        }
        // Turn the pulse along with the spin, so that only the mean offset remains.
        let raw_cuts = (largest * rf.dt / TURN).ceil();
        let cuts =
            if raw_cuts.is_finite() { raw_cuts.clamp(1.0, MOST_CUTS) as usize } else { 1 }.max(1);
        let dt = rf.dt / cuts as f64;
        let mut b1 = Vec::with_capacity(n * cuts);
        let mut turns = Vec::with_capacity(n * cuts);
        let mut phase = 0.0;
        for (i, &(x, y)) in rf.b1.iter().enumerate() {
            let rate = 2.0 * PI * (offset(i) - mean) * dt;
            for _ in 0..cuts {
                let angle = phase + 0.5 * rate;
                let (s, c) = angle.sin_cos();
                b1.push((x * c - y * s, x * s + y * c));
                turns.push((angle, s, c));
                phase += rate;
            }
        }
        let spectrum = Spectrum::of(b1, dt, t2_bound);
        let mut out = spectrum.at(mean, varies || want_b1 || want_sample_offset);
        out.by_dt /= cuts as f64;
        let cells = std::mem::take(&mut out.by_b1);
        let twist = |k: usize| {
            let ((x, y), (gx, gy)) = (spectrum.b1[k], cells[k]);
            gy * x - gx * y
        };
        if varies {
            // A longer sample also turns further.
            out.by_dt += (0..cells.len()).map(|k| twist(k) * turns[k].0).sum::<f64>() / rf.dt;
        }
        if want_b1 {
            out.by_b1 = (cells.chunks(cuts).zip(turns.chunks(cuts)))
                .map(|(cells, turns)| {
                    (cells.iter().zip(turns)).fold((0.0, 0.0), |sum, (g, &(_, s, c))| {
                        (sum.0 + g.0 * c + g.1 * s, sum.1 - g.0 * s + g.1 * c)
                    })
                })
                .collect();
        }
        if want_sample_offset {
            let mut own = vec![0.0; n];
            let mut later = 0.0;
            for i in (0..n).rev() {
                let mut sum = cuts as f64 * later;
                for j in (0..cuts).rev() {
                    let t = twist(i * cuts + j);
                    sum += (j as f64 + 0.5) * t;
                    later += t;
                }
                own[i] = 2.0 * PI * dt * sum;
            }
            let shared = (out.by_offset - own.iter().sum::<f64>()) / n as f64;
            own.iter_mut().for_each(|v| *v += shared);
            out.by_sample_offset = own;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_primitives::mt::{power_spectrum, super_lorentzian, super_lorentzian_val_and_deriv};

    fn wave(n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let t = (i as f64 + 0.5) / n as f64;
                let size = 1e-5 * (PI * t).sin();
                (size * (9.0 * t).cos(), size * (14.0 * t * t).sin())
            })
            .collect()
    }

    #[test]
    fn the_table_follows_the_line() {
        for t2 in [6e-6, 12e-6, 40e-6] {
            let table = LineTable::new(t2);
            for f in [0.0, 700.0, -1000.0, 1003.0, 1012.5, -1520.0, 4321.0, 20011.0, 75000.0] {
                let (g, dg) = super_lorentzian_val_and_deriv(f, t2);
                let (h, dh) = table.at(f);
                assert!((g - h).abs() < 1e-7 * table.nodes[0].0, "{t2} {f}: {g} {h}");
                assert!((dg - dh).abs() < 1e-5 * table.nodes[0].1.abs(), "{t2} {f}: {dg} {dh}");
            }
        }
    }

    #[test]
    fn the_mean_is_that_of_the_power_spectrum() {
        for (n, dt) in [(1, 1e-3), (1, 2e-4), (20, 5e-5), (100, 1e-5), (300, 1e-5), (400, 1e-4)] {
            for b1 in [vec![(1e-5, 0.0); n], wave(n)] {
                for (t2, offset) in [(12e-6, 0.0), (12e-6, -2200.0), (7e-6, 6000.0)] {
                    // A long silence behind the pulse brings the lines closer together.
                    let mut pulse: Vec<_> = b1.iter().map(|&(x, y)| (x, y, dt)).collect();
                    if n <= 60 {
                        pulse.push((0.0, 0.0, 40.0 * n as f64 * dt));
                    } else {
                        pulse.resize(8 * n, (0.0, 0.0, dt));
                    }
                    let right: f64 = (power_spectrum(&pulse, t2).iter())
                        .map(|&(f, p)| p * super_lorentzian(f + offset, t2))
                        .sum();
                    let rf = Rf { dt, b1: b1.clone() };
                    let got = Absorption::new(&rf, t2, |_| offset, false, false).line;
                    let label = format!("{n} x {dt} s, {offset} Hz: {got} against {right}");
                    assert!((got / right - 1.0).abs() < 1e-3, "{label}");
                }
            }
        }
    }

    #[test]
    fn a_pulse_with_a_known_absorption_follows_the_equations_of_the_two_pools() {
        use crate::bloch::{Lineshape, REST6, pulse_forward};
        use vlab_primitives::mt::{Bands, REST, TwoPool, pack};
        let pools = TwoPool {
            bound_fraction: 0.14,
            k_bound_to_water: 25.0,
            r1_water: 0.8,
            r1_bound: 1.0,
            t2_water: 0.05,
            t2_bound: 12e-6,
            bound_freq_offset_hz: 0.0,
        };
        let rf = Rf { dt: 195e-6, b1: vec![(8e-6, 2e-6); 5] };
        let offset = -2200.0;
        let line = Bands::new(&rf, 0.0, &[0.0; 5], 12e-6).ratio(offset, 12e-6)
            * super_lorentzian(offset, 12e-6);
        let known = Absorption { line, ..Default::default() };
        let got = pulse_forward(
            &pools,
            Lineshape::SuperLorentz,
            REST6,
            &rf,
            0.9,
            |_| offset,
            Some(&known),
        );
        let right = pack(&pools.pulse_super_lorentz(REST, &rf, 0.9, offset));
        for k in 0..6 {
            assert!((got[k] - right[k]).abs() < 1e-13, "[{k}] {} {}", got[k], right[k]);
        }
    }

    #[test]
    fn an_offset_that_varies_is_a_frequency_of_the_pulse() {
        // A sweep of the pulse and the opposite sweep of the spins cancel, but the pulse keeps its
        // phase during a sample, which costs `sinc^2` of the power there.
        let (n, dt) = (200, 1e-5);
        let sweep = |i: usize| 40.0 * (i as f64 - 99.5);
        let mut phase = 0.0;
        let mut b1 = vec![];
        for i in 0..n {
            let turn = 2.0 * PI * sweep(i) * dt;
            let (s, c) = (phase + 0.5 * turn).sin_cos();
            b1.push((1e-5 * c, 1e-5 * s));
            phase += turn;
        }
        let swept = Absorption::new(&Rf { dt, b1 }, 12e-6, |i| 3000.0 - sweep(i), false, false);
        let block = Rf { dt, b1: vec![(1e-5, 0.0); n] };
        let plain = Absorption::new(&block, 12e-6, |_| 3000.0, false, false);
        let sinc = |i: usize| (PI * sweep(i) * dt).sin() / (PI * sweep(i) * dt);
        let right = plain.line * (0..n).map(|i| sinc(i).powi(2)).sum::<f64>() / n as f64;
        assert!((swept.line / right - 1.0).abs() < 1e-3, "{} {right}", swept.line);
        assert!(right < 0.999 * plain.line);
    }

    #[test]
    fn every_derivative_follows_finite_differences() {
        let (n, dt, t2) = (24, 4e-5, 12e-6);
        for swing in [0.0, 60.0, 900.0] {
            let offset: Vec<f64> =
                (0..n).map(|i| 1700.0 + swing * (0.5 * i as f64).sin()).collect();
            let rf = Rf { dt, b1: wave(n) };
            let run = |rf: &Rf, o: &[f64]| Absorption::new(rf, t2, |i| o[i], false, false).line;
            let all = Absorption::new(&rf, t2, |i| offset[i], true, true);
            let close = |label: &str, got: f64, right: f64, scale: f64| {
                assert!((got - right).abs() < 1e-5 * scale, "{swing} {label}: {got} {right}");
            };
            let largest = |v: f64, w: &f64| v.max(w.abs());
            let top_b1 = all.by_b1.iter().map(|v| v.0.hypot(v.1)).fold(0.0, f64::max);
            let top_offset = all.by_sample_offset.iter().fold(0.0, largest);
            for i in [0, 7, 23] {
                let part = |axis: usize| {
                    let at = |h: f64| {
                        let mut rf = rf.clone();
                        if axis == 0 {
                            rf.b1[i].0 += h
                        } else {
                            rf.b1[i].1 += h
                        }
                        run(&rf, &offset)
                    };
                    (at(1e-10) - at(-1e-10)) / 2e-10
                };
                close("x", all.by_b1[i].0, part(0), top_b1);
                close("y", all.by_b1[i].1, part(1), top_b1);
                let at = |h: f64| {
                    let mut offset = offset.clone();
                    offset[i] += h;
                    run(&rf, &offset)
                };
                let right = (at(0.01) - at(-0.01)) / 0.02;
                close("offset", all.by_sample_offset[i], right, top_offset);
            }
            let at = |h: f64| run(&Rf { dt: dt + h, b1: rf.b1.clone() }, &offset);
            close("dt", all.by_dt, (at(1e-9) - at(-1e-9)) / 2e-9, all.by_dt.abs());
            let at = |h: f64| run(&rf, &offset.iter().map(|o| o + h).collect::<Vec<_>>());
            let right = (at(0.01) - at(-0.01)) / 0.02;
            close("shared", all.by_offset, right, all.by_offset.abs());
        }
    }
}
