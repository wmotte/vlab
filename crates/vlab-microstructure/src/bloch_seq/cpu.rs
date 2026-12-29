//! The Bloch walkers on the CPU.

use rayon::prelude::*;
use std::f64::consts::TAU;
use vlab_primitives::error::Error;
use vlab_primitives::linalg::dot3;

use super::{
    Precision, ReadAcc, Run, Totals,
    motion::{StepOut, WalkerState, spawn_walker, step_walker_geometry, voxel_place},
    timeline::{AdcPoint, SeqStep},
};
use crate::{CHUNK, CHUNKS_PER_ROUND, walker::Rng};

/// A readout with the cosine and sine that take out the phase of the receiver.
type Demodulated = (AdcPoint, f64, f64);

pub(super) fn run(run: &Run<'_>) -> Result<(Totals, Precision), Error> {
    let adcs: Vec<Demodulated> = run
        .seq
        .adcs
        .iter()
        .map(|&p| {
            let (sd, cd) = (run.seq.ref_phase - p.phase).sin_cos();
            (p, cd, sd)
        })
        .collect();
    let n_chunks = run.settings.walkers.div_ceil(CHUNK);
    let mut total = Totals::new(run.seq.readout_times.len());
    // Added up in the order of the chunks: the sum does not depend on the number of threads.
    for first in (0..n_chunks).step_by(CHUNKS_PER_ROUND) {
        let last = (first + CHUNKS_PER_ROUND).min(n_chunks);
        let round = (first..last)
            .into_par_iter()
            .map(|chunk| run_chunk(run, &adcs, chunk))
            .collect::<Result<Vec<_>, Error>>()?;
        round.iter().for_each(|t| total.merge(t));
    }
    Ok((total, Precision { slack: 1e-4, regions_known: true }))
}

fn run_chunk(run: &Run<'_>, adcs: &[Demodulated], chunk: usize) -> Result<Totals, Error> {
    let start = chunk * CHUNK;
    let end = (start + CHUNK).min(run.settings.walkers);
    let mut totals = Totals::new(run.seq.readout_times.len());
    for id in start..end {
        let mut rng = Rng::for_walker(run.settings.seed, id);
        let mut st = spawn_walker(&run.compiled, &mut rng)?;
        let place = run.voxel.map_or([0.0; 3], |v| voxel_place(v, id, run.settings));
        totals.w += st.init_weight;
        totals.w2 += st.init_weight * st.init_weight;
        totals.comp_w[st.region as usize] += st.init_weight;

        follow(run, adcs, place, &mut st, &mut rng, &mut totals);

        let norm2 = dot3(st.m, st.m);
        if !norm2.is_finite() {
            totals.nonfinite = true;
        } else {
            totals.max_m_norm2 = totals.max_m_norm2.max(norm2);
        }
        for r in 0..3 {
            totals.om_sum[r] += st.omega_sum[r];
            totals.om_cnt[r] += st.omega_cnt[r];
        }
        totals.walls.add(&st.walls);
    }
    Ok(totals)
}

/// Take one walker through all cycles. The last one is recorded.
fn follow(
    run: &Run<'_>,
    adcs: &[Demodulated],
    place: [f64; 3],
    st: &mut WalkerState,
    rng: &mut Rng,
    totals: &mut Totals,
) {
    let (dt, cycles) = (run.seq.dt_s, run.cycles);
    let (gamma_rad, surf_mt_frac) = (run.gamma_rad, run.surf_mt_frac);
    let mz_wall = 1.0 - run.settings.mt_saturation;
    let local_waves = run.local_waves();
    // Turn about z since the last pulse or readout, still to be done.
    let mut turn = 0.0_f64;
    for cyc in 0..cycles {
        let record = cyc + 1 == cycles;
        let mut next_adc = 0usize;
        for (si, step) in run.seq.steps.iter().enumerate() {
            let t_s = ((cyc * run.seq.steps.len() + si) as f64 + 0.5) * dt;
            let so = step_walker_geometry(&run.compiled, st, &run.vel, t_s, dt, rng);
            if so.surf < 1.0 {
                st.m[0] *= so.surf;
                st.m[1] *= so.surf;
                // Surface relaxivity leaves Mz alone; exchange with the membrane pulls it
                // towards the Mz there.
                if surf_mt_frac > 0.0 {
                    let kept = so.surf.powf(surf_mt_frac);
                    st.m[2] = mz_wall + (st.m[2] - mz_wall) * kept;
                }
            }
            let g = local_waves[si];
            let om_tot = so.om_local
                + run.b0_rad_s
                + step.b0_eddy_rad_s
                + gamma_rad * (dot3(g, so.mid) + dot3(step.g_t_m, place));
            if record {
                let ri = (st.region as usize).min(2);
                st.omega_sum[ri] += so.om_local;
                st.omega_cnt[ri] += 1;
            }

            let has_adc = record && adcs.get(next_adc).is_some_and(|(p, _, _)| p.step == si);
            if step.rf.is_none() && !has_adc {
                // Turns about z add up, and decay does not mind them.
                turn += om_tot * dt;
                st.m[0] *= so.e2;
                st.m[1] *= so.e2;
                st.m[2] = 1.0 + (st.m[2] - 1.0) * so.e1;
                continue;
            }
            turn_about_z(&mut st.m, std::mem::take(&mut turn));
            if !has_adc {
                if let Some(([bx_int, by_int], [rf_start, rf_end])) = step.rf {
                    // Strang splitting: half relaxation (+ free precession
                    // if RF occupies only part of `dt`), exact Rodrigues RF rotation,
                    // then the second half. Uses precomputed half-step T1/T2 (zero sqrt).
                    relax_step(&mut st.m, so.h1, so.h2);
                    let rf_dur = (rf_end - rf_start).max(0.0);
                    let rest = dt - rf_end;
                    if rf_start > 1e-12 {
                        turn_about_z(&mut st.m, om_tot * rf_start);
                    }
                    rotate_bloch(
                        &mut st.m,
                        -gamma_rad * bx_int,
                        -gamma_rad * by_int,
                        om_tot * rf_dur,
                    );
                    if rest > 1e-12 {
                        turn_about_z(&mut st.m, om_tot * rest);
                    }
                    relax_step(&mut st.m, so.h1, so.h2);
                }
            } else {
                split_at_readouts(
                    &Split { step, si, so: &so, om_tot, dt, gamma_rad, place },
                    adcs,
                    &mut next_adc,
                    st,
                    &mut totals.acc,
                );
            }
        }
    }
}

/// One step that holds a readout.
struct Split<'a> {
    step: &'a SeqStep,
    si: usize,
    so: &'a StepOut,
    /// Turn about z in rad/s.
    om_tot: f64,
    dt: f64,
    gamma_rad: f64,
    place: [f64; 3],
}

/// Chronologically split the step at every ADC and RF boundary so pre-RF ADCs see pre-RF
/// magnetisation, Mz is recorded at exact ADC time, and T2 decay is always propagated forward
/// (never 0 * INF).
fn split_at_readouts(
    at: &Split<'_>,
    adcs: &[Demodulated],
    next_adc: &mut usize,
    st: &mut WalkerState,
    acc: &mut [ReadAcc],
) {
    let Split { step, si, so, om_tot, dt, gamma_rad, place } = *at;
    let pow_decay = |base: f64, frac: f64| -> f64 {
        if frac <= 0.0 {
            1.0
        } else if base > 0.0 {
            base.powf(frac)
        } else {
            0.0
        }
    };
    let advance_free = |m: &mut [f64; 3], dur: f64| {
        if dur <= 1e-15 {
            return;
        }
        let frac = (dur / dt).clamp(0.0, 1.0);
        let e1 = pow_decay(so.e1, frac);
        let e2 = pow_decay(so.e2, frac);
        let (s, c) = (om_tot * dur).sin_cos();
        let mx = m[0] * c - m[1] * s;
        let my = m[0] * s + m[1] * c;
        m[0] = mx * e2;
        m[1] = my * e2;
        m[2] = 1.0 + (m[2] - 1.0) * e1;
    };
    let mut cursor = 0.0_f64;
    let mut sample_adcs_up_to =
        |m: &mut [f64; 3], cursor: &mut f64, limit: f64, acc: &mut [ReadAcc]| {
            while let Some(&(p, cd, sd)) = adcs.get(*next_adc).filter(|(p, _, _)| p.step == si) {
                let t_adc = (dt - p.early_s).clamp(0.0, dt);
                if t_adc > limit + 1e-12 {
                    break;
                }
                let t_target = t_adc.max(*cursor);
                advance_free(m, t_target - *cursor);
                *cursor = t_target;
                let (s, c) = (-TAU * dot3(p.k, place)).sin_cos();
                let (sx, sy) = (m[0] * c - m[1] * s, m[0] * s + m[1] * c);
                let re = (sx * cd - sy * sd) * st.init_weight;
                let im = (sx * sd + sy * cd) * st.init_weight;
                let slot = &mut acc[p.readout];
                slot.re += re;
                slot.im += im;
                slot.re2 += re * re;
                slot.im2 += im * im;
                slot.wre += re * st.init_weight;
                slot.wim += im * st.init_weight;
                slot.mz += m[2] * st.init_weight;
                let ri = (st.region as usize).min(2);
                slot.comp_re[ri] += re;
                slot.comp_im[ri] += im;
                *next_adc += 1;
            }
        };
    if let Some(([bx_int, by_int], [rf_start, rf_end])) = step.rf {
        sample_adcs_up_to(&mut st.m, &mut cursor, rf_start, acc);
        if rf_start > cursor {
            advance_free(&mut st.m, rf_start - cursor);
            cursor = rf_start;
        }
        let rf_dur = (rf_end - rf_start).max(0.0);
        let h_frac = (0.5 * rf_dur / dt).clamp(0.0, 0.5);
        let h1 = pow_decay(so.e1, h_frac);
        let h2 = pow_decay(so.e2, h_frac);
        relax_step(&mut st.m, h1, h2);
        rotate_bloch(&mut st.m, -gamma_rad * bx_int, -gamma_rad * by_int, om_tot * rf_dur);
        relax_step(&mut st.m, h1, h2);
        cursor = rf_end.max(cursor);
    }
    sample_adcs_up_to(&mut st.m, &mut cursor, dt, acc);
    if dt > cursor {
        advance_free(&mut st.m, dt - cursor);
    }
}

#[inline(always)]
fn turn_about_z(m: &mut [f64; 3], angle: f64) {
    if angle != 0.0 {
        let (s, c) = angle.sin_cos();
        (m[0], m[1]) = (m[0] * c - m[1] * s, m[0] * s + m[1] * c);
    }
}

/// Exact Rodrigues rotation matching `vlab::bloch` (`dM/dt = M x (gamma B) = (-gamma B) x M`).
#[inline(always)]
fn rotate_bloch(m: &mut [f64; 3], wx: f64, wy: f64, wz: f64) {
    let angle = (wx * wx + wy * wy + wz * wz).sqrt();
    if angle < 1e-15 {
        return;
    }
    let inv = 1.0 / angle;
    let (ux, uy, uz) = (wx * inv, wy * inv, wz * inv);
    let (s, c) = angle.sin_cos();
    let one_c = 1.0 - c;
    let dot = ux * m[0] + uy * m[1] + uz * m[2];
    let cx = uy * m[2] - uz * m[1];
    let cy = uz * m[0] - ux * m[2];
    let cz = ux * m[1] - uy * m[0];
    m[0] = m[0] * c + cx * s + ux * dot * one_c;
    m[1] = m[1] * c + cy * s + uy * dot * one_c;
    m[2] = m[2] * c + cz * s + uz * dot * one_c;
}

#[inline(always)]
fn relax_step(m: &mut [f64; 3], e1: f64, e2: f64) {
    m[0] *= e2;
    m[1] *= e2;
    m[2] = 1.0 + (m[2] - 1.0) * e1;
}
