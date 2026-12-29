use super::{
    DistortedTimeline, MAX_RASTER_SAMPLES,
    waveform::{AxisSample, ParametricSpec, SequenceTimeline, sample_sequence_axis},
};
use crate::error::{Error, Kind};
use std::f64::consts::TAU;

/// Exact causal time-domain parametric GIRF + eddy-current evaluation.
/// Uses adaptive geometric knot placement after every structural corner so idle delays
/// take O(log(gap / dt)) knots while keeping ODE states exact and piecewise-linear chord
/// error below 1e-4 for every exponential time constant.
pub(super) fn apply_parametric(
    tl: &SequenceTimeline<'_>,
    spec: &ParametricSpec<'_>,
) -> Result<DistortedTimeline, Error> {
    let SequenceTimeline { seq, block_starts, cycle, dt, steady_state } = *tl;
    let ParametricSpec { scale, delay_s, lowpass_hz, eddy_linear, eddy_b0 } = *spec;
    // Collect all structural knots: block boundaries and nominal/delayed gradient corners.
    let mut base_times = Vec::with_capacity(block_starts.len() + 256);
    base_times.extend_from_slice(block_starts);
    for (bi, block) in seq.blocks.iter().enumerate() {
        let t0 = block_starts[bi];
        for axis in 0..3 {
            if let Some(gid) = block.gradients[axis] {
                for &(t, _) in &seq.gradients[gid] {
                    base_times.push((t0 + t).clamp(0.0, cycle));
                    if delay_s[axis] != 0.0 {
                        let shifted = t0 + t + delay_s[axis];
                        if steady_state {
                            base_times.push(shifted.rem_euclid(cycle));
                        } else if shifted >= 0.0 && shifted <= cycle {
                            base_times.push(shifted);
                        }
                    }
                }
            }
        }
    }
    base_times.sort_by(f64::total_cmp);
    base_times.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);

    let needs_raster =
        lowpass_hz.iter().any(Option::is_some) || !eddy_linear.is_empty() || !eddy_b0.is_empty();
    let h0 = if needs_raster {
        let min_tau = lowpass_hz
            .iter()
            .flatten()
            .map(|&fc| 1.0 / (TAU * fc))
            .chain(eddy_linear.iter().map(|e| e.tau_s))
            .chain(eddy_b0.iter().map(|e| e.tau_s))
            .fold(f64::INFINITY, f64::min);
        dt.min(0.5 * min_tau).max(1e-7)
    } else {
        f64::INFINITY
    };
    let mut times = Vec::with_capacity(base_times.len() * if needs_raster { 8 } else { 2 });
    let mut sides = Vec::with_capacity(times.capacity());
    let n_base = base_times.len();
    for (idx, w) in base_times.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        times.push(a);
        sides.push(false); // right-hand limit a^+
        let span = b - a;
        if needs_raster && span > h0 * 1.01 {
            let mut t = a;
            let mut h = h0;
            let guard = (b - dt).max(a);
            while t + h < guard - 1e-11 {
                t += h;
                times.push(t);
                sides.push(false);
                h *= 1.04;
            }
            if guard > t + 1e-11 && b - guard > 1e-11 {
                times.push(guard);
                sides.push(false);
            }
        }
        times.push(b);
        sides.push(true); // left-hand limit b^-
        if idx + 2 == n_base {
            // Final knot `cycle` keeps only its left-hand limit so periodic wrap sees g(cycle^-).
            break;
        }
    }
    if times.len() > MAX_RASTER_SAMPLES + block_starts.len() * 2 + 1024 {
        return Err(Kind::Refused.error("too many time knots in GIRF evaluation"));
    }

    let n = times.len();
    let mut need_nom = [false; 3];
    for e in eddy_linear {
        need_nom[e.from_axis] = true;
    }
    for e in eddy_b0 {
        need_nom[e.from_axis] = true;
    }

    // Sample nominal gradients only for axes referenced by eddy terms.
    let mut g_nom: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut g_act: [Vec<f64>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for axis in 0..3 {
        if need_nom[axis] {
            g_nom[axis] = vec![0.0; n];
            sample_sequence_axis(
                AxisSample {
                    seq,
                    block_starts,
                    axis,
                    shift: 0.0,
                    scale: 1.0,
                    periodic: steady_state,
                },
                &times,
                &sides,
                &mut g_nom[axis],
            );
            if delay_s[axis] == 0.0 {
                let s = scale[axis];
                for (dst, &src) in g_act[axis].iter_mut().zip(&g_nom[axis]) {
                    *dst = s * src;
                }
            } else {
                sample_sequence_axis(
                    AxisSample {
                        seq,
                        block_starts,
                        axis,
                        shift: delay_s[axis],
                        scale: scale[axis],
                        periodic: steady_state,
                    },
                    &times,
                    &sides,
                    &mut g_act[axis],
                );
            }
        } else {
            sample_sequence_axis(
                AxisSample {
                    seq,
                    block_starts,
                    axis,
                    shift: delay_s[axis],
                    scale: scale[axis],
                    periodic: steady_state,
                },
                &times,
                &sides,
                &mut g_act[axis],
            );
        }
    }

    // Step 1: Apply per-axis first-order low-pass filter in-place.
    for (axis, fc) in lowpass_hz.iter().enumerate() {
        if let Some(fc) = fc {
            let tau = 1.0 / (TAU * fc);
            first_order_lowpass_in_place(&times, &mut g_act[axis], tau, cycle, steady_state);
        }
    }

    // Step 2: Subtract multi-exponential linear eddy currents directly into `g_act` (zero alloc).
    for e in eddy_linear {
        exponential_eddy_add(
            &times,
            &g_nom[e.from_axis],
            e.tau_s,
            cycle,
            steady_state,
            -e.amplitude,
            &mut g_act[e.to_axis],
        );
    }

    // Step 3: Accumulate zeroth-order B0 eddy currents directly into `b0_eddy` (zero alloc).
    let mut b0_eddy = if eddy_b0.is_empty() { Vec::new() } else { vec![0.0; n] };
    for e in eddy_b0 {
        exponential_eddy_add(
            &times,
            &g_nom[e.from_axis],
            e.tau_s,
            cycle,
            steady_state,
            e.hz_per_t_per_m,
            &mut b0_eddy,
        );
    }

    Ok((times, g_act, b0_eddy))
}

/// Exact analytical first-order low-pass response `tau * y' + y = u(t)` for piecewise-linear `u`,
/// computed in-place with `-expm1` for full precision at small `dt / tau`.
fn first_order_lowpass_in_place(
    times: &[f64],
    u: &mut [f64],
    tau: f64,
    cycle: f64,
    steady_state: bool,
) {
    let n = times.len();
    if n < 2 {
        return;
    }
    let step = |y0: f64, u0: f64, u1: f64, dt: f64| -> f64 {
        if dt <= 0.0 {
            return y0;
        }
        let x = dt / tau;
        let one_minus_e = -(-x).exp_m1();
        let e = 1.0 - one_minus_e;
        let m = (u1 - u0) / dt;
        // Exact solution of tau y' + y = u0 + m t on [0, dt]:
        y0 * e + u1 - u0 * e - m * tau * one_minus_e
    };
    let y0 = if steady_state {
        let mut y = 0.0;
        for i in 0..(n - 1) {
            y = step(y, u[i], u[i + 1], times[i + 1] - times[i]);
        }
        let denom = -(-cycle / tau).exp_m1();
        if denom > 1e-15 { y / denom } else { 0.0 }
    } else {
        0.0
    };
    let mut prev_u = u[0];
    let mut y = y0;
    u[0] = y;
    for i in 0..(n - 1) {
        let next_u = u[i + 1];
        y = step(y, prev_u, next_u, times[i + 1] - times[i]);
        prev_u = next_u;
        u[i + 1] = y;
    }
}

/// Exact analytical eddy-current response `e' + e / tau = u'(t)` for piecewise-linear `u`,
/// accumulating `weight * e(t)` directly into `dst` with zero scratch allocations.
fn exponential_eddy_add(
    times: &[f64],
    u: &[f64],
    tau: f64,
    cycle: f64,
    steady_state: bool,
    weight: f64,
    dst: &mut [f64],
) {
    let n = times.len();
    if n == 0 || weight == 0.0 {
        return;
    }
    let step = |e0: f64, u0: f64, u1: f64, dt: f64| -> f64 {
        if dt <= 1e-14 {
            return e0 + (u1 - u0);
        }
        let one_minus_e = -(-dt / tau).exp_m1();
        let ex = 1.0 - one_minus_e;
        let m = (u1 - u0) / dt;
        e0 * ex + m * tau * one_minus_e
    };
    let jump0 = if steady_state { u[0] - u[n - 1] } else { u[0] };
    let e_init = if steady_state {
        let mut e = jump0;
        for i in 0..(n - 1) {
            e = step(e, u[i], u[i + 1], times[i + 1] - times[i]);
        }
        let denom = -(-cycle / tau).exp_m1();
        if denom > 1e-15 { e / denom + jump0 } else { jump0 }
    } else {
        jump0
    };
    let mut e = e_init;
    dst[0] += weight * e;
    for i in 0..(n - 1) {
        e = step(e, u[i], u[i + 1], times[i + 1] - times[i]);
        dst[i + 1] += weight * e;
    }
}
