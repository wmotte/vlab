use super::{
    DistortedTimeline, MAX_RASTER_SAMPLES,
    waveform::{SequenceTimeline, TabulatedSpec, sample_sequence_axis_uniform},
};
use crate::{
    error::{Error, Kind},
    pns::Radix2Plan,
};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Complex frequency-domain GIRF convolution via radix-2 FFT.
pub(super) fn apply_tabulated(
    tl: &SequenceTimeline<'_>,
    spec: &TabulatedSpec<'_>,
) -> Result<DistortedTimeline, Error> {
    let SequenceTimeline { seq, block_starts, cycle, dt, steady_state } = *tl;
    let TabulatedSpec { frequencies_hz, linear, b0_resp } = *spec;
    // Automatically refine a coarse gradient raster (e.g. 10 us) to match fast ramp-sampled
    // ADCs (e.g. 2 us EPI dwell), bounded so the FFT stays compact (<= 1M samples).
    const AUTO_REFINE_MAX_FFT: usize = 1 << 20;
    let min_adc_dwell = seq
        .blocks
        .iter()
        .filter_map(|b| b.adc.map(|id| seq.adc[id].dwell))
        .filter(|d| d.is_finite() && *d > 0.0)
        .fold(f64::INFINITY, f64::min);
    let mut dt_use = dt;
    if min_adc_dwell < dt {
        let desired = min_adc_dwell.max(2e-6);
        let pad_s = if steady_state { 0.30 } else { 0.05 };
        // Keep `cycle + pad_s` within `AUTO_REFINE_MAX_FFT` (and at least 3x short cycles).
        let min_dt_for_cap = (cycle + pad_s) / (AUTO_REFINE_MAX_FFT as f64 * 0.9);
        let candidate = desired.max(min_dt_for_cap);
        if candidate < dt {
            dt_use = candidate;
        }
    }
    let n_cycle = ((cycle / dt_use).round() as usize).max(1);
    if n_cycle > MAX_RASTER_SAMPLES {
        return Err(Kind::Refused.error("sequence too long for tabulated GIRF"));
    }
    let max_fft = MAX_RASTER_SAMPLES << 1;
    let dt_eff = cycle / n_cycle as f64;
    let (n_fft, offset) = if steady_state {
        // Lead-in adapts to the tabulated frequency resolution (long eddy decays need fine df),
        // bounded to [0.25 s, 1.0 s] so FFT memory stays well within `max_fft`.
        let df_tbl =
            frequencies_hz.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min).max(1.0);
        let lead_s = (1.0 / df_tbl).clamp(0.25, 1.0);
        let min_lead =
            ((lead_s / dt_eff).ceil() as usize).min(max_fft / 2).max(3 * n_cycle.min(1 << 15));
        let tail_pad = ((0.05 / dt_eff).ceil() as usize).min(MAX_RASTER_SAMPLES / 4);
        let needed = min_lead
            .checked_add(n_cycle)
            .and_then(|v| v.checked_add(tail_pad))
            .ok_or_else(|| Kind::Refused.error("FFT buffer exceeds tabulated GIRF limit"))?;
        let n_fft = needed
            .checked_next_power_of_two()
            .filter(|&n| n <= max_fft)
            .ok_or_else(|| Kind::Refused.error("FFT buffer exceeds tabulated GIRF limit"))?;
        (n_fft, n_fft - n_cycle - tail_pad)
    } else {
        let min_pad = ((0.05 / dt_eff).ceil() as usize).min(max_fft).max(n_cycle);
        let needed = n_cycle
            .checked_add(min_pad)
            .ok_or_else(|| Kind::Refused.error("FFT buffer exceeds tabulated GIRF limit"))?;
        let n_fft = needed
            .checked_next_power_of_two()
            .filter(|&n| n <= max_fft)
            .ok_or_else(|| Kind::Refused.error("FFT buffer exceeds tabulated GIRF limit"))?;
        (n_fft, 0)
    };

    // Sample only axes that actually carry gradient events at uniform midpoints `(i + 0.5) * dt_eff`
    // without allocating a separate `mid_times: Vec<f64>` buffer.
    let mut nom_fft: [Option<Vec<[f64; 2]>>; 3] = [None, None, None];
    let mut active_in = [false; 3];
    let mut scratch_cycle: Vec<f64> = Vec::new();
    for axis in 0..3 {
        if !seq.blocks.iter().any(|b| b.gradients[axis].is_some()) {
            continue;
        }
        scratch_cycle.resize(n_cycle, 0.0);
        sample_sequence_axis_uniform(seq, block_starts, axis, dt_eff, &mut scratch_cycle);
        if !scratch_cycle.iter().any(|&v| v.abs() > 1e-15) {
            continue;
        }
        active_in[axis] = true;
        let mut buf = vec![[0.0; 2]; n_fft];
        if steady_state {
            let shift = n_cycle - (offset % n_cycle);
            for (dst, slot) in buf.iter_mut().enumerate() {
                slot[0] = scratch_cycle[(dst + shift) % n_cycle];
            }
        } else {
            for (slot, &v) in buf.iter_mut().zip(&scratch_cycle) {
                slot[0] = v;
            }
        }
        nom_fft[axis] = Some(buf);
    }
    drop(scratch_cycle);
    // Run forward FFTs across active axes in parallel.
    // One shared FFT twiddle table serves all forward and inverse axis transforms.
    let fft_plan = Radix2Plan::new(n_fft);
    nom_fft.par_iter_mut().for_each(|slot| {
        if let Some(buf) = slot.as_mut() {
            fft_plan.run(buf, false);
        }
    });

    let nonzero_tbl =
        |tbl: &[[f64; 2]]| tbl.iter().any(|c| c[0].abs() > 1e-15 || c[1].abs() > 1e-15);
    let has_cross_terms = (0..3).any(|to| {
        (0..3).any(|from| to != from && active_in[from] && nonzero_tbl(&linear[to][from]))
    });
    let active_out: [bool; 3] = std::array::from_fn(|to| {
        (0..3).any(|from| active_in[from] && nonzero_tbl(&linear[to][from]))
    });
    let active_b0 =
        b0_resp.is_some_and(|tbl| (0..3).any(|from| active_in[from] && nonzero_tbl(&tbl[from])));

    // When the GIRF has no active cross-axis terms (e.g. Würzburg 7T), transform `nom_fft`
    // in-place after accumulating `b0_fft` — halving peak FFT memory on fine 2 us EPI rasters!
    let mut act_fft: [Option<Vec<[f64; 2]>>; 3] = if has_cross_terms {
        std::array::from_fn(|to| active_out[to].then(|| vec![[0.0; 2]; n_fft]))
    } else {
        [None, None, None]
    };
    let mut b0_fft = active_b0.then(|| vec![[0.0; 2]; n_fft]);

    let df = 1.0 / (n_fft as f64 * dt_eff);
    let f_min = frequencies_hz[0];
    let f_max = *frequencies_hz.last().expect("validated non-empty frequency table");
    // Smooth raised-cosine roll-off above `f_max` avoids brick-wall Gibbs ringing on fine EPI
    // ramps while keeping every frequency inside `[0, f_max]` bit-identical.
    let f_rolloff = f_max * 1.15;
    let mut freq_hi = 1usize;
    let half = n_fft / 2;

    // Sweep positive frequencies `0..=half` with a monotonic cursor and mirror conjugates
    // for real-valued time-domain outputs. Precompute the bin interpolation descriptor once
    // per `k` instead of repeating bounds checks and `cos()` up to 12 times per bin.
    #[derive(Clone, Copy)]
    enum BinKind {
        BelowMin,
        Zero,
        Rolloff(f64),
        AtMax,
        Linear(usize, usize, f64),
    }
    for k in 0..=half {
        let f_abs = k as f64 * df;
        while freq_hi + 1 < frequencies_hz.len() && frequencies_hz[freq_hi] < f_abs {
            freq_hi += 1;
        }
        let kind = if f_abs <= f_min {
            BinKind::BelowMin
        } else if f_abs >= f_rolloff {
            BinKind::Zero
        } else if f_abs > f_max {
            let u = (f_abs - f_max) / (f_rolloff - f_max);
            BinKind::Rolloff(0.5 * (1.0 + (PI * u).cos()))
        } else if f_abs >= f_max {
            BinKind::AtMax
        } else {
            let lo = freq_hi - 1;
            let u = (f_abs - frequencies_hz[lo]) / (frequencies_hz[freq_hi] - frequencies_hz[lo]);
            BinKind::Linear(lo, freq_hi, u)
        };
        let is_nyquist = k == half;
        let interp = |table: &[[f64; 2]]| -> [f64; 2] {
            match kind {
                BinKind::BelowMin => [table[0][0], 0.0],
                BinKind::Zero => [0.0, 0.0],
                BinKind::Rolloff(w) => {
                    let last = *table.last().expect("validated non-empty GIRF table");
                    if is_nyquist { [last[0] * w, 0.0] } else { [last[0] * w, last[1] * w] }
                }
                BinKind::AtMax => {
                    let last = *table.last().expect("validated non-empty GIRF table");
                    if is_nyquist { [last[0], 0.0] } else { last }
                }
                BinKind::Linear(lo, hi, u) => {
                    let v = [
                        table[lo][0] + u * (table[hi][0] - table[lo][0]),
                        table[lo][1] + u * (table[hi][1] - table[lo][1]),
                    ];
                    if is_nyquist { [v[0], 0.0] } else { v }
                }
            }
        };
        let mirror = k > 0 && k < half;
        // Compute B0 eddy contribution BEFORE any in-place overwrite of `nom_fft`.
        if let (Some(b0_tbl), Some(out_b0)) = (b0_resp, b0_fft.as_mut()) {
            let mut sum = [0.0; 2];
            for from in 0..3 {
                let Some(in_buf) = nom_fft[from].as_ref() else { continue };
                let h = interp(&b0_tbl[from]);
                let g = in_buf[k];
                sum[0] += h[0] * g[0] - h[1] * g[1];
                sum[1] += h[0] * g[1] + h[1] * g[0];
            }
            out_b0[k] = sum;
            if mirror {
                out_b0[n_fft - k] = [sum[0], -sum[1]];
            }
        }
        if has_cross_terms {
            for to in 0..3 {
                let Some(out_buf) = act_fft[to].as_mut() else { continue };
                let mut sum = [0.0; 2];
                for from in 0..3 {
                    let Some(in_buf) = nom_fft[from].as_ref() else { continue };
                    let h = interp(&linear[to][from]);
                    let g = in_buf[k];
                    sum[0] += h[0] * g[0] - h[1] * g[1];
                    sum[1] += h[0] * g[1] + h[1] * g[0];
                }
                out_buf[k] = sum;
                if mirror {
                    out_buf[n_fft - k] = [sum[0], -sum[1]];
                }
            }
        } else {
            for axis in 0..3 {
                if !active_out[axis] {
                    continue;
                }
                let Some(buf) = nom_fft[axis].as_mut() else { continue };
                let h = interp(&linear[axis][axis]);
                let g = buf[k];
                let prod = [h[0] * g[0] - h[1] * g[1], h[0] * g[1] + h[1] * g[0]];
                buf[k] = prod;
                if mirror {
                    buf[n_fft - k] = [prod[0], -prod[1]];
                }
            }
        }
    }
    if !has_cross_terms {
        for axis in 0..3 {
            act_fft[axis] = if active_out[axis] { nom_fft[axis].take() } else { None };
        }
    }
    drop(nom_fft);

    // Run inverse FFTs across active output axes and B0 eddy channel in parallel.
    let mut inv_bufs: Vec<&mut Vec<[f64; 2]>> = act_fft.iter_mut().flatten().collect();
    if let Some(buf) = b0_fft.as_mut() {
        inv_bufs.push(buf);
    }
    inv_bufs.into_par_iter().for_each(|buf| fft_plan.run(buf, true));

    // Reconstruct knot times at edges [0, 0.5*dt, ..., cycle] for clean block slicing.
    let mut times = Vec::with_capacity(n_cycle + 2);
    times.push(0.0);
    for i in 0..n_cycle {
        times.push((i as f64 + 0.5) * dt_eff);
    }
    times.push(cycle);

    let extract = |buf: Option<Vec<[f64; 2]>>| -> Vec<f64> {
        let Some(buf) = buf else {
            return vec![0.0; n_cycle + 2];
        };
        let mut v = Vec::with_capacity(n_cycle + 2);
        let first = if steady_state && offset > 0 {
            0.5 * (buf[offset - 1][0] + buf[offset][0])
        } else {
            buf[offset][0]
        };
        let last = if steady_state && offset + n_cycle < n_fft {
            0.5 * (buf[offset + n_cycle - 1][0] + buf[offset + n_cycle][0])
        } else {
            buf[offset + n_cycle - 1][0]
        };
        v.push(first);
        for i in 0..n_cycle {
            v.push(buf[offset + i][0]);
        }
        v.push(last);
        v
    };
    let [a0, a1, a2] = act_fft;
    let g_act = [extract(a0), extract(a1), extract(a2)];
    let b0_eddy = if active_b0 { extract(b0_fft) } else { Vec::new() };

    Ok((times, g_act, b0_eddy))
}
