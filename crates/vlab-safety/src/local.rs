//! Local SAR over 10 g from virtual observation points: SAR = v^H Q v, with v the complex
//! voltages of the channels and Q a Hermitian matrix in W/kg per V^2 (Eichfelder & Gebhardt 2011,
//! 10.1002/mrm.22927). The matrices come from a field model; this module does not judge that model.

use super::{Energy, IEC_LOCAL_10G_LIMIT, SAR_WINDOWS};
use crate::{
    error::{Error, Kind},
    seq::{Sequence, ptx},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

type Complex = [f64; 2];
type Matrix = Vec<Vec<Complex>>;

/// Limit over six minutes in W/kg: the 10 W/kg of the standard over the design margin of
/// 1.4. Ten seconds may hold twice as much, as for the head.
pub const MAX_LOCAL_SAR: f64 = IEC_LOCAL_10G_LIMIT / 1.4;
/// Products of time samples, matrices and entries that one check may ask for.
const MAX_WORK: usize = 1 << 34;

pub use vlab_hardware::vop::Evidence;
use vlab_hardware::vop::coarse_window_upper_bound;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldModel {
    pub name: String,
    pub source: String,
    pub evidence: Evidence,
    /// Optional nominal field strength in tesla (e.g. 7.0) for frequency-match screening.
    #[serde(default)]
    pub field_t: Option<f64>,
    /// Optional target NMR nucleus (default `h1`).
    #[serde(default)]
    pub nucleus: Option<String>,
    /// Volts at the coil per Hz of B1 amplitude in the file.
    volts_per_hz: f64,
    /// Matrices for 10 g of tissue, W/kg per V^2; entry [row][column] is [real, imaginary].
    local: Vec<Matrix>,
    /// The same for the mean over the head. Without it the head SAR of a pTx file is unknown.
    #[serde(default)]
    head: Option<Matrix>,
    /// Channel weights for pulses that do not give their own, such as the circular mode.
    #[serde(default)]
    default_weights: Option<Vec<Complex>>,
    /// Highest |B1+| in the head per volt on each channel, in uT. Their sum bounds the peak.
    #[serde(default)]
    max_ut_per_volt: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LocalWindow {
    pub seconds: f64,
    pub sar_10g_w_per_kg: f64,
    /// Index of the matrix with this value.
    pub matrix: usize,
    pub limit_w_per_kg: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct LocalSar {
    pub model: String,
    pub source: String,
    pub evidence: Evidence,
    pub channels: usize,
    pub matrices: usize,
    pub windows: Vec<LocalWindow>,
    /// Mean over the head per window of `SAR_WINDOWS`, from the matrices.
    pub head_w_per_kg: Option<Vec<f64>>,
    /// Upper bound of the peak of B1+, from the highest field of each channel by itself.
    pub b1_peak_bound_ut: Option<f64>,
}

/// The voltages of every pulse of one cycle.
pub struct Drive {
    /// Per different pulse: delay in the block, dwell, and all channels of each time sample.
    pulses: Vec<(f64, f64, Vec<Vec<Complex>>)>,
    /// Pulse of every block.
    blocks: Vec<Option<usize>>,
}

fn product([a, b]: Complex, [x, y]: Complex) -> Complex {
    [a * x - b * y, a * y + b * x]
}

impl FieldModel {
    /// Target nucleus this field model is calibrated for (defaults to `Nucleus::H1`).
    pub fn target_nucleus(&self) -> Result<crate::Nucleus, Error> {
        crate::Nucleus::from_optional_name(self.nucleus.as_deref())
    }

    fn channels(&self) -> usize {
        self.local.first().map_or(0, Vec::len)
    }

    /// Every matrix must be Hermitian and give no negative SAR.
    pub fn validate(&self) -> Result<(), Error> {
        let n = self.channels();
        let wrong = |what: &str| Err(Kind::File.error(format!("field model: {what}")));
        if n == 0 || !self.volts_per_hz.is_finite() || self.volts_per_hz <= 0.0 {
            return wrong("expected matrices and a positive volts_per_hz");
        }
        if let Some(f) = self.field_t
            && (!f.is_finite() || f <= 0.0)
        {
            return wrong("field_t must be positive and finite");
        }
        self.target_nucleus()?;
        for q in self.local.iter().chain(&self.head) {
            if q.len() != n || q.iter().any(|row| row.len() != n) {
                return wrong("matrices of different size");
            }
            if !q.iter().flatten().flatten().all(|v| v.is_finite()) {
                return wrong("a matrix holds a value that is no number");
            }
            let trace: f64 = (0..n).map(|i| q[i][i][0]).sum();
            let near = 1e-6 * trace.abs();
            if (0..n).any(|i| {
                (0..n).any(|j| {
                    (q[i][j][0] - q[j][i][0]).abs() > near || (q[i][j][1] + q[j][i][1]).abs() > near
                })
            }) {
                return wrong("a matrix is not Hermitian");
            }
            if !positive(q, near.max(f64::MIN_POSITIVE)) {
                return wrong("a matrix gives a negative SAR for some drive");
            }
        }
        let max_local_trace = self
            .local
            .iter()
            .map(|q| (0..n).map(|i| q[i][i][0]).sum::<f64>())
            .fold(0.0_f64, f64::max);
        if max_local_trace <= 0.0 {
            return wrong("all local SAR matrices are identically zero");
        }
        if let Some(h) = &self.head
            && (0..n).map(|i| h[i][i][0]).sum::<f64>() <= 0.0
        {
            return wrong("head SAR matrix is identically zero");
        }
        if self
            .default_weights
            .as_ref()
            .is_some_and(|w| w.len() != n || !w.iter().flatten().all(|v| v.is_finite()))
            || self
                .max_ut_per_volt
                .as_ref()
                .is_some_and(|w| w.len() != n || !w.iter().all(|v| v.is_finite() && *v > 0.0))
        {
            return wrong("weights or fields do not fit the number of channels");
        }
        Ok(())
    }

    /// Reads a file with one or eight channels and works out what every channel does.
    pub fn drive(&self, text: &str, field: f64) -> Result<(Sequence, Drive), Error> {
        self.drive_for_nucleus(text, field, crate::Nucleus::H1)
    }

    /// Like [`FieldModel::drive`], parsing physical RF and gradients for `nucleus`.
    pub fn drive_for_nucleus(
        &self,
        text: &str,
        field: f64,
        nucleus: crate::Nucleus,
    ) -> Result<(Sequence, Drive), Error> {
        let gamma = nucleus.gamma_hz_per_t()?;
        let n = self.channels();
        let ptx::Drives { sequence, dynamic, weights, .. } =
            ptx::drives_for_nucleus(text, field, nucleus)?;
        let (mut pulses, mut blocks) = (Vec::new(), Vec::new());
        let mut known: Vec<(usize, Option<Vec<Complex>>, usize)> = Vec::new();
        for (block, shim) in sequence.blocks.iter().zip(&weights) {
            let Some(i) = block.rf else {
                blocks.push(None);
                continue;
            };
            // Most blocks repeat a recent pulse.
            if let Some(k) = known.iter().rev().take(4096).find(|k| k.0 == i && k.1 == *shim) {
                blocks.push(Some(k.2));
                continue;
            }
            let event = &sequence.rf[i];
            let volts = |hz: Complex| hz.map(|v| v * self.volts_per_hz);
            let common = |w: &[Complex]| -> Vec<Vec<Complex>> {
                let one = |&(x, y): &(f64, f64)| {
                    let v = volts([x * gamma, y * gamma]);
                    w.iter().map(|&w| product(w, v)).collect()
                };
                event.rf.b1.iter().map(one).collect()
            };
            let samples: Vec<Vec<Complex>> = match (dynamic.get(&i), shim, &self.default_weights) {
                (Some(d), _, _) => {
                    d.iter().map(|c| c.iter().map(|&v| volts(v)).collect()).collect()
                }
                (None, Some(w), _) => common(w),
                (None, None, Some(w)) => common(w),
                (None, None, None) if n == 1 => common(&[[1.0, 0.0]]),
                _ => {
                    return Err(Kind::Refused.error(
                        "a pulse does not say what each channel does, and the field model has no \
                         default_weights",
                    ));
                }
            };
            if samples.first().is_some_and(|s| s.len() != n) {
                return Err(Kind::Refused.error(format!(
                    "the field model has {n} channels, the pulse {}",
                    samples[0].len()
                )));
            }
            known.push((i, shim.clone(), pulses.len()));
            blocks.push(Some(pulses.len()));
            pulses.push((event.delay, event.rf.dt, samples));
        }
        Ok((sequence, Drive { pulses, blocks }))
    }

    pub(super) fn assess(&self, seq: &Sequence, drive: &Drive) -> Result<LocalSar, Error> {
        let n = self.channels();
        let samples: usize = drive.pulses.iter().map(|p| p.2.len()).sum();
        let played: usize = drive.blocks.iter().flatten().map(|&i| drive.pulses[i].2.len()).sum();
        let work = samples.saturating_mul(n * n).saturating_add(played.saturating_mul(4));
        if work.saturating_mul(self.local.len() + 1) > MAX_WORK {
            return Err(Kind::Refused.error("too many samples and matrices for the local SAR"));
        }
        // Precompute exact per-pulse Hermitian Gram matrices G_p = sum_t (v_t v_t^H) * dt ONCE
        // across all VOP matrices, turning O(M_vop * N_samples * C^2) into O(N_samples * C^2 + M_vop * C^2).
        // Using the coarse upper bound (all energy of every pulse a window touches), we prune
        // every VOP matrix that cannot beat the current exact winner, evaluating sample-level
        // sliding windows only on the surviving contenders (typically 1-2 of 136 VOPs).
        let pulse_grams: Vec<(f64, f64, Vec<Complex>)> = drive
            .pulses
            .iter()
            .map(|(delay, dt, samples_v)| {
                let mut g = vec![[0.0_f64; 2]; n * n];
                for v in samples_v {
                    for i in 0..n {
                        let [vi_r, vi_i] = v[i];
                        for j in 0..n {
                            let [vj_r, vj_i] = v[j];
                            // v[i] * conj(v[j]) * dt
                            g[i * n + j][0] += (vi_r * vj_r + vi_i * vj_i) * *dt;
                            g[i * n + j][1] += (vi_i * vj_r - vi_r * vj_i) * *dt;
                        }
                    }
                }
                (*delay, *dt * samples_v.len() as f64, g)
            })
            .collect();
        let gram_energy = |q: &Matrix, g: &[Complex]| -> f64 {
            let mut sum = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    // Re(Q_{ij} * G_{ji}) = Re(Q_{ij} * conj(G_{ij}))
                    let qij = q[i][j];
                    let gji = g[j * n + i];
                    sum += qij[0] * gji[0] - qij[1] * gji[1];
                }
            }
            sum
        };
        // The pulses as played: which one, and from when to when.
        let mut spans = Vec::new();
        let mut played = Vec::new();
        let mut cycle = 0.0;
        for (block, pulse) in seq.blocks.iter().zip(&drive.blocks) {
            if let Some(i) = *pulse {
                let start = cycle + pulse_grams[i].0;
                spans.push((start, start + pulse_grams[i].1));
                played.push(i);
            }
            cycle += block.duration;
        }
        let coarse_windows = |q: &Matrix| -> [f64; 2] {
            let pe: Vec<f64> = pulse_grams.iter().map(|(_, _, g)| gram_energy(q, g)).collect();
            let energies: Vec<f64> = played.iter().map(|&i| pe[i]).collect();
            let per_cycle = energies.iter().sum();
            SAR_WINDOWS.map(|(seconds, _)| {
                coarse_window_upper_bound(cycle, &spans, &energies, per_cycle, seconds)
            })
        };
        let exact_windows = |q: &Matrix| -> [f64; 2] {
            let power: Vec<(f64, f64, Vec<f64>)> = drive
                .pulses
                .iter()
                .map(|(delay, dt, v)| (*delay, *dt, v.iter().map(|v| power(q, v)).collect()))
                .collect();
            let energy = Energy::of(seq, |b| {
                let (delay, dt, p) = &power[drive.blocks[b]?];
                Some((*delay, *dt, p.iter().copied()))
            });
            [
                energy.max_window(SAR_WINDOWS[0].0) / SAR_WINDOWS[0].0,
                energy.max_window(SAR_WINDOWS[1].0) / SAR_WINDOWS[1].0,
            ]
        };
        let coarse_all: Vec<[f64; 2]> = self.local.par_iter().map(coarse_windows).collect();
        let key = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
        // Evaluate exact windows starting from highest coarse bound per window, pruning matrices
        // whose coarse upper bound is strictly below the best exact value already found.
        let mut exact_cache: Vec<Option<[f64; 2]>> = vec![None; self.local.len()];
        let mut local = Vec::with_capacity(SAR_WINDOWS.len());
        for (w, &(seconds, head)) in SAR_WINDOWS.iter().enumerate() {
            let mut order: Vec<usize> = (0..self.local.len()).collect();
            order.sort_by(|&a, &b| key(coarse_all[b][w]).total_cmp(&key(coarse_all[a][w])));
            let mut best_idx = order[0];
            let mut best_val = f64::NEG_INFINITY;
            for idx in order {
                if !coarse_all[idx][w].is_nan() && coarse_all[idx][w] < best_val * (1.0 - 1e-12) {
                    break;
                }
                let val = match exact_cache[idx] {
                    Some(v) => v[w],
                    None => {
                        let v = exact_windows(&self.local[idx]);
                        exact_cache[idx] = Some(v);
                        v[w]
                    }
                };
                if key(val) > best_val || (key(val) == best_val && idx < best_idx) {
                    best_val = key(val);
                    best_idx = idx;
                }
            }
            let reported = exact_cache[best_idx].expect("winner evaluated")[w];
            local.push(LocalWindow {
                seconds,
                sar_10g_w_per_kg: reported,
                matrix: best_idx,
                limit_w_per_kg: MAX_LOCAL_SAR * head / SAR_WINDOWS[1].1,
            });
        }
        Ok(LocalSar {
            model: self.name.clone(),
            source: self.source.clone(),
            evidence: self.evidence,
            channels: n,
            matrices: self.local.len(),
            windows: local,
            head_w_per_kg: self.head.as_ref().map(|q| exact_windows(q).to_vec()),
            b1_peak_bound_ut: self.max_ut_per_volt.as_ref().map(|most| {
                let bound =
                    |v: &Vec<Complex>| v.iter().zip(most).map(|(v, m)| v[0].hypot(v[1]) * m).sum();
                drive.pulses.iter().flat_map(|p| &p.2).map(bound).fold(0.0, f64::max)
            }),
        })
    }
}

/// v^H Q v, which is real for a Hermitian Q.
fn power(q: &Matrix, v: &[Complex]) -> f64 {
    q.iter()
        .zip(v)
        .map(|(row, &[a, b])| {
            let [x, y] = row.iter().zip(v).fold([0.0; 2], |s, (&q, &v)| {
                let p = product(q, v);
                [s[0] + p[0], s[1] + p[1]]
            });
            a * x + b * y
        })
        .sum()
}

/// Cholesky with a small shift: whether no drive gives less than minus `near`.
fn positive(q: &Matrix, near: f64) -> bool {
    let n = q.len();
    let mut l = vec![vec![[0.0; 2]; n]; n];
    for j in 0..n {
        let d =
            q[j][j][0] + near - l[j][..j].iter().map(|v| v[0] * v[0] + v[1] * v[1]).sum::<f64>();
        if d <= 0.0 {
            return false;
        }
        let root = d.sqrt();
        l[j][j] = [root, 0.0];
        for i in j + 1..n {
            let mut s = q[i][j];
            for (&a, &[x, y]) in l[i][..j].iter().zip(&l[j][..j]) {
                let p = product(a, [x, -y]);
                s = [s[0] - p[0], s[1] - p[1]];
            }
            l[i][j] = s.map(|v| v / root);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::Block;

    /// Channel 1 plays four pulses of 10 J/kg; the first has its energy at the end, the last at the
    /// start, so one window of 10 s holds all four: 4.0 W/kg. The old bound was 3.1 W/kg, which
    /// dropped this matrix behind one with 3.5 W/kg.
    #[test]
    fn pruning_keeps_the_worst_matrix_when_two_pulses_touch_the_window() {
        let one = |k: usize| {
            let mut q = vec![vec![[0.0; 2]; 2]; 2];
            q[k][k] = [1.0, 0.0];
            q
        };
        let model = FieldModel {
            name: String::new(),
            source: String::new(),
            evidence: Evidence::Synthetic,
            field_t: None,
            nucleus: None,
            volts_per_hz: 1.0,
            local: vec![one(0), one(1)],
            head: None,
            default_weights: None,
            max_ut_per_volt: None,
        };
        let (n, dt) = (20, 0.1);
        let shape = |power: &dyn Fn(usize) -> f64, second: f64| {
            let v = (0..n).map(|j| vec![[power(j).sqrt(), 0.0], [second.sqrt(), 0.0]]).collect();
            (0.0, dt, v)
        };
        let drive = Drive {
            pulses: vec![
                shape(&|j| if j == n - 1 { 100.0 } else { 0.0 }, 0.0),
                shape(&|_| 5.0, 17.5),
                shape(&|_| 5.0, 0.0),
                shape(&|j| if j == 0 { 100.0 } else { 0.0 }, 0.0),
            ],
            blocks: vec![Some(0), Some(1), None, Some(2), Some(3), None],
        };
        let blocks = [2.0, 2.0, 5.8, 2.0, 2.0, 20.0].map(|duration| Block {
            duration,
            rf: None,
            gradients: [None; 3],
            adc: None,
        });
        let seq = Sequence { blocks: blocks.to_vec(), ..Default::default() };
        let w = &model.assess(&seq, &drive).unwrap().windows[0];
        assert_eq!(w.matrix, 0, "{w:?}");
        assert!((w.sar_10g_w_per_kg - 4.0).abs() < 1e-9, "{w:?}");
    }
}
