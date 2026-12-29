use super::{B0Eddy, LinearEddy};
use crate::seq::{Sequence, Waveform};

pub(super) struct SequenceTimeline<'a> {
    pub(super) seq: &'a Sequence,
    pub(super) block_starts: &'a [f64],
    pub(super) cycle: f64,
    pub(super) dt: f64,
    pub(super) steady_state: bool,
}

pub(super) struct AxisSample<'a> {
    pub(super) seq: &'a Sequence,
    pub(super) block_starts: &'a [f64],
    pub(super) axis: usize,
    pub(super) shift: f64,
    pub(super) scale: f64,
    pub(super) periodic: bool,
}

pub(super) struct ParametricSpec<'a> {
    pub(super) scale: [f64; 3],
    pub(super) delay_s: [f64; 3],
    pub(super) lowpass_hz: [Option<f64>; 3],
    pub(super) eddy_linear: &'a [LinearEddy],
    pub(super) eddy_b0: &'a [B0Eddy],
}

pub(super) struct TabulatedSpec<'a> {
    pub(super) frequencies_hz: &'a [f64],
    pub(super) linear: &'a [Vec<Vec<[f64; 2]>>],
    pub(super) b0_resp: Option<&'a [Vec<[f64; 2]>]>,
}

/// Evaluates the left-hand (`left_limit = true`) or right-hand (`left_limit = false`) limit of
/// `seq`'s gradient on `axis` at global time `t` in `[0, cycle]`.
fn eval_sequence_axis_limit(
    seq: &Sequence,
    block_starts: &[f64],
    axis: usize,
    t: f64,
    left_limit: bool,
) -> f64 {
    let n_blocks = seq.blocks.len();
    if n_blocks == 0 {
        return 0.0;
    }
    let bi = if left_limit {
        let idx = block_starts.partition_point(|&s| s < t);
        if idx == 0 {
            return 0.0;
        }
        (idx - 1).min(n_blocks - 1)
    } else {
        let idx = block_starts.partition_point(|&s| s <= t);
        if idx == 0 || idx > n_blocks {
            return 0.0;
        }
        (idx - 1).min(n_blocks - 1)
    };
    let Some(gid) = seq.blocks[bi].gradients[axis] else {
        return 0.0;
    };
    let w = &seq.gradients[gid];
    if w.len() < 2 {
        return 0.0;
    }
    let tl = t - block_starts[bi];
    let mut at = w.partition_point(|p| p.0 < tl - 1e-12).saturating_sub(1);
    let (left, right) = limits(w, &mut at, tl);
    if left_limit { left } else { right }
}

/// Samples `seq` on `axis` at `(times[i], sides[i])` shifted by `-shift` (i.e. `g(t - shift)`),
/// preserving exact left/right limits across block-boundary and waveform step discontinuities.
pub(super) fn sample_sequence_axis(
    spec: AxisSample<'_>,
    times: &[f64],
    sides: &[bool],
    out: &mut [f64],
) {
    let AxisSample { seq, block_starts, axis, shift, scale, periodic } = spec;
    let cycle = *block_starts.last().unwrap_or(&0.0);
    let n_blocks = seq.blocks.len();
    if cycle <= 0.0 || n_blocks == 0 || scale == 0.0 {
        out.fill(0.0);
        return;
    }
    for ((&t_raw, &left_limit), dst) in times.iter().zip(sides.iter()).zip(out.iter_mut()) {
        let t_shifted = t_raw - shift;
        let t = if periodic {
            let mut wrapped = t_shifted.rem_euclid(cycle);
            if left_limit && wrapped <= 1e-13 {
                wrapped = cycle;
            }
            wrapped
        } else if left_limit {
            if t_shifted <= 0.0 || t_shifted > cycle {
                *dst = 0.0;
                continue;
            }
            t_shifted
        } else {
            if t_shifted < 0.0 || t_shifted >= cycle {
                *dst = 0.0;
                continue;
            }
            t_shifted
        };
        *dst = scale * eval_sequence_axis_limit(seq, block_starts, axis, t, left_limit);
    }
}

/// Extracts a block-local piecewise-linear waveform on `[0, t1 - t0]` from global `(times, vals)`,
/// collapsing interior points of exact constant runs (e.g. idle zeros) with zero approximation error.
pub(super) fn slice_global_waveform(times: &[f64], vals: &[f64], t0: f64, t1: f64) -> Waveform {
    if times.is_empty() || vals.is_empty() {
        return Vec::new();
    }
    if times.len() < 2 {
        return vec![(0.0, vals[0]), ((t1 - t0).max(0.0), vals[0])];
    }
    let interp = |t: f64| -> f64 {
        let idx = times.partition_point(|&x| x <= t).saturating_sub(1).min(times.len() - 2);
        let (x0, x1) = (times[idx], times[idx + 1]);
        if x1 <= x0 {
            return vals[idx];
        }
        let u = ((t - x0) / (x1 - x0)).clamp(0.0, 1.0);
        vals[idx] + u * (vals[idx + 1] - vals[idx])
    };
    let interp_right = |t: f64| -> f64 {
        let k = times.partition_point(|&x| x <= t + 1e-11);
        if k > 0 && (times[k - 1] - t).abs() <= 1e-11 {
            return vals[k - 1];
        }
        interp(t)
    };
    let interp_left = |t: f64| -> f64 {
        let k = times.partition_point(|&x| x < t - 1e-11);
        if k < times.len() && (times[k] - t).abs() <= 1e-11 {
            return vals[k];
        }
        interp(t)
    };
    let push_pruned = |w: &mut Waveform, pt: (f64, f64)| {
        let n = w.len();
        if n >= 1 && (w[n - 1].0 - pt.0).abs() <= 1e-11 && (w[n - 1].1 - pt.1).abs() <= 1e-12 {
            return;
        }
        if n >= 2
            && w[n - 2].0 < w[n - 1].0 - 1e-11
            && w[n - 1].0 < pt.0 - 1e-11
            && (w[n - 2].1 - w[n - 1].1).abs() <= 1e-12
            && (w[n - 1].1 - pt.1).abs() <= 1e-12
        {
            w[n - 1] = pt;
        } else {
            w.push(pt);
        }
    };
    let start = times.partition_point(|&x| x <= t0 + 1e-11);
    let end = start + times[start..].partition_point(|&x| x < t1 - 1e-11);
    let mut w = Vec::with_capacity((end - start).saturating_add(2));
    w.push((0.0, interp_right(t0)));
    for (&t, &v) in times[start..end].iter().zip(&vals[start..end]) {
        push_pruned(&mut w, (t - t0, v));
    }
    push_pruned(&mut w, (t1 - t0, interp_left(t1)));
    w
}

/// Samples one cycle of `seq` on `axis` at uniform midpoints `(i + 0.5) * dt_eff` in `O(n_cycle)`
/// without allocating a separate `times: Vec<f64>` vector.
pub(super) fn sample_sequence_axis_uniform(
    seq: &Sequence,
    block_starts: &[f64],
    axis: usize,
    dt_eff: f64,
    out: &mut [f64],
) {
    let n_blocks = seq.blocks.len();
    if n_blocks == 0 {
        out.fill(0.0);
        return;
    }
    let mut bi = 0usize;
    let mut wi = 0usize;
    for (i, dst) in out.iter_mut().enumerate() {
        let t = (i as f64 + 0.5) * dt_eff;
        while bi + 1 < n_blocks && block_starts[bi + 1] <= t {
            bi += 1;
            wi = 0;
        }
        let Some(gid) = seq.blocks[bi].gradients[axis] else {
            *dst = 0.0;
            continue;
        };
        let w = &seq.gradients[gid];
        if w.len() < 2 {
            *dst = 0.0;
            continue;
        }
        let tl = t - block_starts[bi];
        if tl < w[0].0 || tl > w[w.len() - 1].0 {
            *dst = 0.0;
            continue;
        }
        while wi + 1 < w.len() - 1 && w[wi + 1].0 <= tl {
            wi += 1;
        }
        if wi > 0 && w[wi].0 > tl {
            wi = w.partition_point(|p| p.0 <= tl).saturating_sub(1).min(w.len() - 2);
        }
        let (t0, g0) = w[wi];
        let (t1, g1) = w[wi + 1];
        *dst = if t1 <= t0 {
            g0
        } else {
            let u = ((tl - t0) / (t1 - t0)).clamp(0.0, 1.0);
            g0 + (g1 - g0) * u
        };
    }
}

/// Values just before and just after `t` of a waveform that is zero outside its knots. `at` is the
/// first knot that is not before `t`; it moves along when `t` only increases.
fn limits(w: &Waveform, at: &mut usize, t: f64) -> (f64, f64) {
    while *at < w.len() && w[*at].0 < t - KNOT {
        *at += 1;
    }
    let first = *at;
    let mut next = first;
    while next < w.len() && w[next].0 <= t + KNOT {
        next += 1;
    }
    if next > first {
        let left = if first > 0 { w[first].1 } else { 0.0 };
        let right = if next < w.len() { w[next - 1].1 } else { 0.0 };
        (left, right)
    } else if first == 0 || first == w.len() {
        (0.0, 0.0)
    } else {
        let ((t0, g0), (t1, g1)) = (w[first - 1], w[first]);
        let v = g0 + (g1 - g0) * ((t - t0) / (t1 - t0));
        (v, v)
    }
}

/// Knots closer than this many seconds are one.
const KNOT: f64 = 1e-11;

/// Sums two optional block-local piecewise-linear waveforms on the union of their knots. A step in
/// either of them stays a step: two points at the same time.
pub fn combine_waveforms(a: Option<&Waveform>, b: Option<&Waveform>) -> Option<Waveform> {
    match (a, b) {
        (None, None) => None,
        (Some(w), None) | (None, Some(w)) => Some(w.clone()),
        (Some(wa), Some(wb)) => {
            let mut knots: Vec<f64> = wa.iter().chain(wb.iter()).map(|p| p.0).collect();
            knots.sort_by(f64::total_cmp);
            knots.dedup_by(|x, y| (*x - *y).abs() <= KNOT);
            let last = knots.len().saturating_sub(1);
            let mut out = Vec::with_capacity(knots.len() + 4);
            let (mut ia, mut ib) = (0, 0);
            for (i, t) in knots.into_iter().enumerate() {
                let (a, b) = (limits(wa, &mut ia, t), limits(wb, &mut ib, t));
                let (left, right) = (a.0 + b.0, a.1 + b.1);
                if i > 0 {
                    out.push((t, left));
                }
                if i == 0 || (i < last && right != left) {
                    out.push((t, right));
                }
            }
            Some(out)
        }
    }
}
