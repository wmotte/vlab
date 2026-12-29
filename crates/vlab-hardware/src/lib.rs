//! Scanner hardware physics: PNS, pTx local SAR (VOPs), GIRF/eddy currents,
//! nonlinear gradients/shims, rigid/non-rigid motion, Biot-Savart coils,
//! and concomitant (Maxwell) magnetic fields.
//!
//! All units are SI unless a field name explicitly states otherwise.

#![forbid(unsafe_code)]

use vlab_primitives::{GAMMA_HZ_PER_T, Nucleus, bloch, complex, error, linalg, window};
use vlab_pulseq::seq;

use crate::{
    bloch::Vec3,
    error::{Error, Kind},
    seq::Sequence,
};

pub mod coil;
pub mod concomitant;
pub mod girf;
pub mod limits;
pub mod motion;
pub mod nonlinear;
pub mod pns;
pub mod vop;

/// Compress one complex RF sample `(bx, by)` in tesla with soft RFPA saturation
/// `B1_out = B1 / sqrt(1 + (|B1| / B1_sat)^2)` and optional AM-PM phase distortion
/// `phi_out = phi_in + am_pm_rad * (|B1|^2 / (|B1|^2 + B1_sat^2))`.
#[inline]
pub fn compress_sample_ampm(bx: f64, by: f64, sat_t: f64, am_pm_rad: f64) -> (f64, f64) {
    let b2 = bx * bx + by * by;
    if b2 == 0.0 {
        return (0.0, 0.0);
    }
    let ratio2 = b2 / (sat_t * sat_t);
    let scale = 1.0 / (1.0 + ratio2).sqrt();
    let (sx, sy) = (bx * scale, by * scale);
    if am_pm_rad == 0.0 {
        return (sx, sy);
    }
    let dphi = am_pm_rad * (ratio2 / (1.0 + ratio2));
    let (s, c) = dphi.sin_cos();
    (sx * c - sy * s, sx * s + sy * c)
}

/// Apply soft RF power-amplifier compression `B1_out = B1 / sqrt(1 + (|B1| / B1_sat)^2)`
/// (preserving RF phase) to every RF event in `seq`.
pub fn apply_rf_compression(seq: &mut Sequence, sat_ut: f64) -> Result<(), Error> {
    apply_rf_compression_ampm(seq, sat_ut, 0.0)
}

/// Apply soft RF power-amplifier AM-AM compression and AM-PM phase distortion
/// (`am_pm_deg` is the asymptotic phase shift in degrees at strong overdrive; half at `|B1| = sat_ut`)
/// to every RF event in `seq`.
pub fn apply_rf_compression_ampm(
    seq: &mut Sequence,
    sat_ut: f64,
    am_pm_deg: f64,
) -> Result<(), Error> {
    if !sat_ut.is_finite() || sat_ut <= 0.0 {
        return Err(Kind::Usage.error("rf_compression_ut must be finite and > 0"));
    }
    if !am_pm_deg.is_finite() {
        return Err(Kind::Usage.error("rf_am_pm_deg must be finite"));
    }
    let sat_t = sat_ut * 1e-6;
    let am_pm_rad = am_pm_deg.to_radians();
    for ev in &mut seq.rf {
        for (bx, by) in &mut ev.rf.b1 {
            (*bx, *by) = compress_sample_ampm(*bx, *by, sat_t, am_pm_rad);
        }
    }
    for channels in seq.ptx_rf_waves.values_mut() {
        for wave in channels {
            for (bx, by) in wave {
                (*bx, *by) = compress_sample_ampm(*bx, *by, sat_t, am_pm_rad);
            }
        }
    }
    Ok(())
}

/// Apply exponential RFPA RC-capacitor droop across the sequence cycle:
/// - During an RF pulse, capacitor discharge state `s in [0, 1]` evolves via
///   `ds/dt = (1 - s) / droop_tau_s` and scales `B1(t) *= 1 - droop_frac * s(t)`.
/// - Between pulses, the capacitor recharges over gap `dt_gap` with recovery constant
///   `5 * droop_tau_s` (`s *= exp(-dt_gap / (5 * droop_tau_s))`).
///
/// For a single isolated pulse starting from rest (`s = 0`), this reduces identically to
/// `B1(t) *= 1 - droop_frac * (1 - exp(-t / droop_tau_s))`.
pub fn apply_rf_droop(seq: &mut Sequence, droop_frac: f64, droop_tau_s: f64) -> Result<(), Error> {
    if !droop_frac.is_finite() || !(0.0..1.0).contains(&droop_frac) {
        return Err(Kind::Usage.error("rf_droop_frac must lie in [0, 1)"));
    }
    if !droop_tau_s.is_finite() || droop_tau_s <= 0.0 {
        return Err(Kind::Usage.error("rf_droop_tau_s must be finite and > 0"));
    }
    if droop_frac == 0.0 {
        return Ok(());
    }
    let rf_blocks = seq.blocks.iter().filter(|b| b.rf.is_some()).count();
    if rf_blocks <= 1 {
        for (ri, ev) in seq.rf.iter_mut().enumerate() {
            let dt = ev.rf.dt;
            for (j, (bx, by)) in ev.rf.b1.iter_mut().enumerate() {
                let t = (j as f64 + 0.5) * dt;
                let scale = 1.0 - droop_frac * (1.0 - (-t / droop_tau_s).exp());
                *bx *= scale;
                *by *= scale;
            }
            if let Some(channels) = seq.ptx_rf_waves.get_mut(&ri) {
                for wave in channels {
                    for (j, (bx, by)) in wave.iter_mut().enumerate() {
                        let t = (j as f64 + 0.5) * dt;
                        let scale = 1.0 - droop_frac * (1.0 - (-t / droop_tau_s).exp());
                        *bx *= scale;
                        *by *= scale;
                    }
                }
            }
        }
        return Ok(());
    }
    // Multi-pulse sequence: track cumulative RC discharge/recharge across blocks, cloning shared
    // RF entries so earlier and later echoes receive their true droop state.
    let recharge_tau = 5.0 * droop_tau_s;
    let mut s = 0.0_f64;
    let mut last_rf_end: Option<f64> = None;
    let mut t_block = 0.0_f64;
    let mut used = vec![false; seq.rf.len()];
    // Every use starts from the pulse as designed, not from the copy an earlier use has drooped.
    let designed = seq.rf.clone();
    let designed_ptx = seq.ptx_rf_waves.clone();
    for blk in &mut seq.blocks {
        if let Some(ri) = blk.rf {
            let rf_start = t_block + seq.rf[ri].delay;
            if let Some(prev_end) = last_rf_end {
                let gap = (rf_start - prev_end).max(0.0);
                s *= (-gap / recharge_tau).exp();
            }
            let target_ri = if used[ri] {
                let num = seq.rf_numbers.get(ri).copied().unwrap_or(ri + 1);
                seq.rf.push(designed[ri].clone());
                if !seq.rf_numbers.is_empty() {
                    seq.rf_numbers.push(num);
                }
                let idx = seq.rf.len() - 1;
                if let Some(ptx_ch) = designed_ptx.get(&ri) {
                    seq.ptx_rf_waves.insert(idx, ptx_ch.clone());
                }
                blk.rf = Some(idx);
                idx
            } else {
                used[ri] = true;
                ri
            };
            let ev = &mut seq.rf[target_ri];
            let dt = ev.rf.dt;
            let decay_half = (-0.5 * dt / droop_tau_s).exp();
            let mut scales = seq
                .ptx_rf_waves
                .contains_key(&target_ri)
                .then(|| Vec::with_capacity(ev.rf.b1.len()));
            for (bx, by) in &mut ev.rf.b1 {
                // Mid-sample discharge state (exact for step dt).
                let s_mid = 1.0 - (1.0 - s) * decay_half;
                let scale = 1.0 - droop_frac * s_mid;
                *bx *= scale;
                *by *= scale;
                if let Some(ref mut sc) = scales {
                    sc.push(scale);
                }
                s = 1.0 - (1.0 - s_mid) * decay_half;
            }
            if let (Some(scales), Some(channels)) = (scales, seq.ptx_rf_waves.get_mut(&target_ri)) {
                for wave in channels {
                    for ((bx, by), &sc) in wave.iter_mut().zip(&scales) {
                        *bx *= sc;
                        *by *= sc;
                    }
                }
            }
            last_rf_end = Some(rf_start + ev.rf.duration());
        }
        t_block += blk.duration;
    }
    Ok(())
}

/// Shift every RF event's timing relative to simultaneous gradients by `delay_s` seconds
/// (positive delays RF relative to gradients). When shifting `rf.delay` directly would clip
/// against `[0, block.duration - rf.duration()]`, the residual timing offset is applied to the
/// simultaneous block gradients in the opposite direction so the relative RF-to-gradient delay is
/// preserved instead of silently clamped away.
pub fn apply_rf_grad_delay(seq: &mut Sequence, delay_s: f64) -> Result<(), Error> {
    if !delay_s.is_finite() {
        return Err(Kind::Usage.error("rf_grad_delay_s must be finite"));
    }
    if delay_s == 0.0 {
        return Ok(());
    }
    let mut max_delay = vec![f64::INFINITY; seq.rf.len()];
    for blk in &seq.blocks {
        if let Some(ri) = blk.rf {
            let slack = (blk.duration - seq.rf[ri].rf.duration()).max(0.0);
            max_delay[ri] = max_delay[ri].min(slack);
        }
    }
    let mut rf_residual = vec![0.0_f64; seq.rf.len()];
    for (ri, ev) in seq.rf.iter_mut().enumerate() {
        let hi = if max_delay[ri].is_finite() { max_delay[ri] } else { f64::INFINITY };
        let wanted = ev.delay + delay_s;
        let clamped = wanted.clamp(0.0, hi);
        rf_residual[ri] = wanted - clamped;
        ev.delay = clamped;
    }
    // If any RF event hit block boundaries, shift simultaneous gradients on those blocks by
    // `-residual` (clamped inside `[0, blk.duration]`) so the relative RF-grad timing stays true.
    // The designed gradient stays as it is: blocks without this pulse may play it too. Blocks that
    // need the same shift within the same duration share one shifted copy.
    let mut shifted_copy = std::collections::HashMap::<(usize, u64, u64), usize>::new();
    for blk in &mut seq.blocks {
        let Some(ri) = blk.rf else { continue };
        let rem = rf_residual[ri];
        if rem.abs() <= 1e-12 {
            continue;
        }
        let g_shift = -rem;
        let dur = blk.duration;
        for g_slot in &mut blk.gradients {
            let Some(gi) = *g_slot else { continue };
            let key = (gi, g_shift.to_bits(), dur.to_bits());
            if let Some(&known) = shifted_copy.get(&key) {
                *g_slot = Some(known);
                continue;
            }
            let w = &seq.gradients[gi];
            let mut shifted: Vec<(f64, f64)> = Vec::with_capacity(w.len() + 2);
            if g_shift > 0.0 {
                shifted.push((0.0, 0.0));
            }
            for &(t, v) in w.iter() {
                let tn = (t + g_shift).clamp(0.0, dur);
                if shifted.last().is_none_or(|p| (p.0 - tn).abs() > 1e-15 || (p.1 - v).abs() > 0.0)
                {
                    shifted.push((tn, v));
                }
            }
            if shifted.last().is_some_and(|p| p.0 < dur - 1e-12) {
                shifted.push((dur, 0.0));
            }
            shifted_copy.insert(key, seq.gradients.len());
            *g_slot = Some(seq.gradients.len());
            seq.gradients.push(shifted);
        }
    }
    Ok(())
}

/// Shared hardware imperfection pipeline that applies GIRF/eddy currents, RF chain imperfections,
/// spatial gradient nonlinearity + higher-order B0 shims, rigid/deformable motion, and
/// concomitant Maxwell fields in a consistent physical order onto a Pulseq [`Sequence`].
#[derive(Clone, Copy, Default)]
pub struct HardwareContext<'a> {
    pub girf: Option<&'a girf::GradientModel>,
    pub nonlinear: Option<&'a nonlinear::NonlinearFields>,
    pub motion: Option<&'a motion::MotionModel>,
    pub concomitant: Option<concomitant::Concomitant>,
    /// Optional RF-to-gradient timing offset in seconds (positive delays RF relative to gradients).
    pub rf_grad_delay_s: f64,
    /// Optional RF power-amplifier soft compression knee in microtesla (`> 0`).
    pub rf_compression_ut: Option<f64>,
    /// Optional RF power-amplifier AM-PM phase distortion in degrees (used with `rf_compression_ut`).
    pub rf_am_pm_deg: f64,
    /// Optional RFPA droop `(droop_frac in [0, 1), droop_tau_s > 0)`.
    pub rf_droop: Option<(f64, f64)>,
}

impl HardwareContext<'_> {
    /// Applies sequence-global hardware distortions (GIRF / B0 eddy currents and RF-chain effects).
    pub fn apply_global(&self, seq: &Sequence) -> Result<Sequence, Error> {
        let mut out = match self.girf {
            Some(g) => g.apply(seq)?,
            None => seq.clone(),
        };
        if let Some(sat_ut) = self.rf_compression_ut {
            apply_rf_compression_ampm(&mut out, sat_ut, self.rf_am_pm_deg)?;
        }
        if let Some((frac, tau)) = self.rf_droop {
            apply_rf_droop(&mut out, frac, tau)?;
        }
        if self.rf_grad_delay_s != 0.0 {
            apply_rf_grad_delay(&mut out, self.rf_grad_delay_s)?;
        }
        Ok(out)
    }

    /// Applies voxel-local hardware effects (nonlinearity, concomitant Maxwell field, and
    /// optional multi-cycle motion) onto a sequence at voxel position `pos_m` (metres).
    pub fn apply_at_voxel(
        &self,
        seq: &Sequence,
        pos_m: Vec3,
        include_voxel_gradient: bool,
        motion_cycles: Option<usize>,
    ) -> Result<Sequence, Error> {
        let mut out = seq.clone();
        // Concomitant Maxwell fields arise from the linear gradient coils before higher-order
        // B0-shim gradients are added by `nonlinear`.
        if let Some(c) = self.concomitant {
            out = c.apply_at_voxel(&out, pos_m, include_voxel_gradient)?;
        }
        if let Some(nl) = self.nonlinear {
            out = nl.apply_at_voxel(&out, pos_m, include_voxel_gradient)?;
        }
        if let (Some(mot), Some(cycles)) = (self.motion, motion_cycles) {
            out = mot.apply_to_sequence(&out, pos_m, cycles)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::{Block, RfEvent, RfUse};
    use vlab_primitives::pulse::Rf;

    fn pulse(samples: usize, dt: f64) -> RfEvent {
        RfEvent {
            rf: Rf { dt, b1: vec![(2e-6, 0.0); samples] },
            delay: 0.0,
            freq: 0.0,
            center: None,
            use_: RfUse::Excitation,
        }
    }

    fn block(duration: f64, rf: Option<usize>, gz: Option<usize>) -> Block {
        Block { duration, rf, gradients: [None, None, gz], adc: None }
    }

    /// Ten seconds apart the amplifier has recovered, so both uses of one pulse droop alike. The
    /// second one used to start from the drooped first: mean scale 0.6937 instead of 0.8297.
    #[test]
    fn droop_of_a_shared_pulse_starts_from_the_designed_pulse() {
        let shared = Sequence {
            rf: vec![pulse(100, 1e-5)],
            blocks: vec![block(10.0, Some(0), None), block(10.0, Some(0), None)],
            ptx_rf_waves: [(0, vec![vec![(2e-6, 0.0); 100]])].into_iter().collect(),
            ..Default::default()
        };
        let mut drooped = shared;
        apply_rf_droop(&mut drooped, 0.3, 0.5e-3).unwrap();
        let mean = |b: usize| {
            let e = &drooped.rf[drooped.blocks[b].rf.unwrap()].rf.b1;
            e.iter().map(|s| s.0).sum::<f64>() / (2e-6 * e.len() as f64)
        };
        // 1 - f (1 - tau/T (1 - exp(-T/tau))) with T = 1 ms
        let expected = 1.0 - 0.3 * (1.0 - 0.5 * (1.0 - (-2.0_f64).exp()));
        for b in 0..2 {
            assert!((mean(b) - expected).abs() < 1e-5, "block {b}: {} vs {expected}", mean(b));
            let ri = drooped.blocks[b].rf.unwrap();
            assert_eq!(drooped.ptx_rf_waves[&ri][0], drooped.rf[ri].rf.b1);
        }
    }

    /// The pulse fills its block, so the gradient moves by the full delay, once. The second block
    /// used to move twice (100 us), and the block without a pulse moved along.
    #[test]
    fn rf_grad_delay_moves_a_shared_gradient_once_and_only_beside_the_pulse() {
        let ramp = vec![(0.0, 0.0), (2e-4, 0.01), (8e-4, 0.01), (1e-3, 0.0)];
        let mut s = Sequence {
            rf: vec![pulse(100, 1e-5)],
            gradients: vec![ramp.clone()],
            blocks: vec![
                block(1e-3, Some(0), Some(0)),
                block(1e-3, Some(0), Some(0)),
                block(1e-3, None, Some(0)),
            ],
            ..Default::default()
        };
        apply_rf_grad_delay(&mut s, 50e-6).unwrap();
        let top = |b: usize| {
            let w = &s.gradients[s.blocks[b].gradients[2].unwrap()];
            w.iter().find(|p| p.1 == 0.01).unwrap().0
        };
        assert!((top(0) - 1.5e-4).abs() < 1e-12);
        assert!((top(1) - 1.5e-4).abs() < 1e-12, "second use: {}", top(1));
        assert_eq!(s.gradients[s.blocks[2].gradients[2].unwrap()], ramp);
    }

    /// A step from rest to 30 mT/m used to read 45 V, the voltage of the plateau alone.
    #[test]
    fn amplifier_check_sees_steps_between_blocks() {
        let spec = girf::GradAmpSpec {
            inductance_h: [0.5e-3; 3],
            resistance_ohm: [0.15; 3],
            sensitivity_t_m_per_a: [1e-4; 3],
            v_max_v: [2000.0; 3],
            i_max_a: [900.0; 3],
        };
        let flat = vec![(0.0, 0.03), (1e-3, 0.03)];
        let up = vec![(0.0, 0.0), (1e-3, 0.03)];
        let down = vec![(0.0, 0.03), (1e-3, 0.0)];
        let run = |gradients: Vec<seq::Waveform>, order: &[Option<usize>]| {
            let blocks = order.iter().map(|&g| block(1e-3, None, g)).collect();
            let s = Sequence { gradients, blocks, ..Default::default() };
            girf::check_gradient_amplifier(&s, &spec).unwrap()
        };
        let step = run(vec![flat.clone()], &[None, Some(0)]);
        assert!(step.exceeded && step.peak_voltage_v[2].is_infinite(), "{step:?}");
        // The same plateau with ramps on both sides: L dI/dt + R I = 0.5 mH x 300 kA/s + 45 V.
        let ramped = run(vec![up.clone(), flat, down], &[Some(0), Some(1), Some(2)]);
        assert!(!ramped.exceeded, "{ramped:?}");
        assert!((ramped.peak_voltage_v[2] - 195.0).abs() < 1e-9, "{ramped:?}");
        // The cycle repeats, so a last block that ends high jumps back to rest.
        assert!(run(vec![up], &[None, Some(0)]).exceeded);
    }
}
