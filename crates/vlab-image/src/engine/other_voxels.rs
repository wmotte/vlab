//! Voxels with a simulator of their own: Monte Carlo walkers in a microstructure, and J-coupled
//! spin systems. They follow the same sequence and are added to the same multi-coil k-space.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use rayon::prelude::*;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use super::compile::CompiledSeq;
use super::cpu::CpuSimCtx;
use crate::{ImagePhantom, ImageSettings};

/// What these voxels add besides their signal.
#[derive(Default)]
pub(super) struct OtherVoxels {
    pub(super) spins: usize,
    /// Magnetization at most, for the bound on the received signal.
    pub(super) weight: f64,
    pub(super) mc_cells: Vec<crate::McCell>,
}

/// Voxels with the same key get the same Monte Carlo run.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct McCellKey {
    sub_idx: usize,
    b0_bits: u64,
    b1_bits: u64,
    tx_bits: Vec<[u64; 2]>,
}

/// A voxel: its index, its centre in metres and its `m0`.
type McVoxel = (usize, Vec3, f64);

/// `+0` and `-0` are the same field.
fn bits(v: f64) -> u64 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

fn b0_b1_at(phantom: &ImagePhantom, dipole_hz: Option<&[f64]>, v: usize) -> (f64, f64) {
    let b0 = phantom.b0_hz.get(v).copied().unwrap_or(0.0) + dipole_hz.map_or(0.0, |d| d[v]);
    (b0, phantom.b1_rel.get(v).copied().unwrap_or(1.0))
}

/// The voxels per Monte Carlo run, in the order of the keys, and their magnetization.
fn monte_carlo_cells(ctx: &CpuSimCtx<'_>) -> (Vec<(McCellKey, Vec<McVoxel>)>, f64) {
    let &CpuSimCtx { seq, phantom, settings, static_dipole_hz, .. } = ctx;
    let mut weight = 0.0_f64;
    let has_dyn_ptx = !seq.ptx_rf_waves.is_empty() || !settings.dynamic_ptx_waves.is_empty();
    let has_tx_maps =
        !phantom.tx_maps.is_empty() && (has_dyn_ptx || seq.rf_shims.iter().any(Option::is_some));
    let [nx, ny, nz] = phantom.dims;
    let mut groups: BTreeMap<McCellKey, Vec<McVoxel>> = BTreeMap::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v = (iz * ny + iy) * nx + ix;
                let m0 = phantom.m0[v];
                if m0 <= 0.0 {
                    continue;
                }
                let Some(si) = phantom.mc_idx.get(v).copied().flatten() else {
                    continue;
                };
                let (b0, b1) = b0_b1_at(phantom, static_dipole_hz, v);
                let tx_bits = if has_tx_maps {
                    phantom
                        .tx_maps
                        .iter()
                        .map(|ch| {
                            let [re, im] = ch[v];
                            [bits(re), bits(im)]
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let key = McCellKey { sub_idx: si, b0_bits: bits(b0), b1_bits: bits(b1), tx_bits };
                groups.entry(key).or_default().push((v, phantom.voxel_center_m(ix, iy, iz), m0));
                weight += m0;
            }
        }
    }
    (groups.into_iter().collect(), weight)
}

/// The place of each recorded sample among all samples of `seq`, and how many `seq` has.
fn recorded_samples(
    seq: &Sequence,
    settings: &ImageSettings,
    recorded: &CompiledSeq,
) -> Result<(Vec<usize>, usize), Error> {
    let n_samples = recorded.times_s.len();
    let mut sample_of = Vec::with_capacity(n_samples);
    let mut first = 0usize;
    let filter = settings.label_filter.unwrap_or_default();
    for (bi, blk) in seq.blocks.iter().enumerate() {
        let Some(aid) = blk.adc else { continue };
        let next = first + seq.adc[aid].samples;
        if seq.block_labels.get(bi).is_none_or(|label| filter.accepts(label)) {
            sample_of.extend(first..next);
        }
        first = next;
    }
    if sample_of.len() != n_samples {
        return Err(Kind::Unsettled.error("MC sample count does not match recorded ADC blocks"));
    }
    Ok((sample_of, first))
}

/// `sum_c S_c(v) b_c(t)` over the transmit channels; `kind` names the waveforms in an error.
fn superpose<P: Copy>(
    kind: &str,
    channels: &[Vec<P>],
    tx_w: &[[f64; 2]],
    xy: impl Fn(P) -> [f64; 2],
) -> Result<Vec<(f64, f64)>, Error> {
    if channels.is_empty() || channels.len() > tx_w.len() {
        return Err(
            Kind::Usage.error(format!("{kind} pTx channel count does not match phantom tx_maps"))
        );
    }
    let n_s = channels[0].len();
    if channels.iter().any(|w| w.len() != n_s) {
        return Err(
            Kind::Usage.error(format!("{kind} pTx channels have mismatched waveform lengths"))
        );
    }
    let mut combined = vec![(0.0_f64, 0.0_f64); n_s];
    for (wave, &[sr, si]) in channels.iter().zip(tx_w) {
        for (sum, &sample) in combined.iter_mut().zip(wave) {
            let [bx, by] = xy(sample);
            sum.0 += sr * bx - si * by;
            sum.1 += sr * by + si * bx;
        }
    }
    Ok(combined)
}

/// The sequence as a voxel with transmit sensitivities `tx_w` feels it:
/// `B1_eff(t) = sum_c S_c(v) b_c(t)`. `base` is `seq` without its channel waveforms.
fn sequence_at(
    seq: &Sequence,
    base: &Sequence,
    settings: &ImageSettings,
    tx_w: &[[f64; 2]],
) -> Result<Sequence, Error> {
    let mut local = base.clone();
    for (bi, blk) in seq.blocks.iter().enumerate() {
        let Some(rf_idx) = blk.rf else { continue };
        let b1 = if let Some(channels) = settings.dynamic_ptx_waves.get(&bi) {
            superpose("dynamic", channels, tx_w, |b| b)?
        } else if let Some(channels) = seq.ptx_rf_waves.get(&rf_idx) {
            superpose("Pulseq", channels, tx_w, |(x, y)| [x, y])?
        } else if let Some(Some(shims)) = seq.rf_shims.get(bi) {
            if shims.len() > tx_w.len() {
                return Err(Kind::Usage.error("RF_SHIMS channel count exceeds phantom tx_maps"));
            }
            let mut w_re = 0.0;
            let mut w_im = 0.0;
            for (c, &[wr, wi]) in shims.iter().enumerate() {
                let [sr, si] = tx_w[c];
                w_re += sr * wr - si * wi;
                w_im += sr * wi + si * wr;
            }
            let turned = |&(x, y): &(f64, f64)| (w_re * x - w_im * y, w_re * y + w_im * x);
            seq.rf[rf_idx].rf.b1.iter().map(turned).collect()
        } else {
            continue;
        };
        let new_id = local.rf.len();
        let mut ev = seq.rf[rf_idx].clone();
        ev.rf.b1 = b1;
        local.rf.push(ev);
        local.blocks[bi].rf = Some(new_id);
    }
    Ok(local)
}

impl OtherVoxels {
    /// 3D microstructure Monte Carlo voxels (`phantom.mc_substrates` + `mc_idx`).
    pub(super) fn add_monte_carlo(
        &mut self,
        ctx: &CpuSimCtx<'_>,
        mc: &vlab_microstructure::McSettings,
        flat: &mut [[f64; 2]],
        warnings: &mut Vec<String>,
    ) -> Result<(), Error> {
        let &CpuSimCtx { seq, tapes, phantom, settings, rounds, .. } = ctx;
        let (entries, weight) = monte_carlo_cells(ctx);
        if entries.is_empty() {
            return Ok(());
        }
        self.weight += weight;
        let recorded = tapes.last().expect("at least one repetition");
        let coils = phantom.coil_maps.len().max(1);
        let mut base_mc = mc.clone();
        if base_mc.voxel_m.is_none() {
            base_mc.voxel_m = Some(phantom.voxel_size_m());
        }
        base_mc.field_t = settings.field_t;
        base_mc.nucleus = settings.nucleus;
        let (sample_of, played) = recorded_samples(seq, settings, recorded)?;
        // Strip pTx channel waveforms once outside the parallel loop so per-cell clones are small.
        let ptx_base_seq = entries.iter().any(|(k, _)| !k.tx_bits.is_empty()).then(|| {
            let mut s = seq.clone();
            s.ptx_rf_waves.clear();
            s.parallel_transmit = false;
            s
        });
        type McOutput = (vlab_microstructure::McSeqResult, Vec<[f64; 2]>);
        let mut cell_results: Vec<McOutput> = entries
            .par_iter()
            .map(|(key, _)| {
                let local = if key.tx_bits.is_empty() {
                    None
                } else {
                    let tx_w: Vec<[f64; 2]> =
                        key.tx_bits.iter().map(|c| c.map(f64::from_bits)).collect();
                    let base = ptx_base_seq.as_ref().expect("built above");
                    Some(sequence_at(seq, base, settings, &tx_w)?)
                };
                vlab_microstructure::simulate_sequence_samples(
                    &phantom.mc_substrates[key.sub_idx],
                    local.as_ref().unwrap_or(seq),
                    &base_mc,
                    rounds,
                    f64::from_bits(key.b0_bits),
                    f64::from_bits(key.b1_bits),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (ci, (_, voxels)) in entries.iter().enumerate() {
            self.spins = self.spins.saturating_add(voxels.len().saturating_mul(base_mc.walkers));
            let (result, signal) = &mut cell_results[ci];
            if signal.len() != played {
                return Err(Kind::Unsettled.error("MC readouts do not match ADC samples"));
            }
            self.mc_cells.push(crate::McCell::take(result, voxels.iter().map(|v| v.0)));
            for w in &result.warnings {
                if !warnings.contains(w) {
                    warnings.push(w.clone());
                }
            }
        }
        flat.par_chunks_exact_mut(coils).enumerate().for_each(|(s_idx, row)| {
            let k = recorded.k_per_m[s_idx];
            for (ci, (_, voxels)) in entries.iter().enumerate() {
                // The receiver takes the signal with a negative phase, as for the other spins.
                let [re, im] = cell_results[ci].1[sample_of[s_idx]];
                let sig = [re, -im];
                if sig[0] == 0.0 && sig[1] == 0.0 {
                    continue;
                }
                for &(v, pos, m0) in voxels {
                    let ph = -TAU * (k[0] * pos[0] + k[1] * pos[1] + k[2] * pos[2]);
                    let (sp, cp) = ph.sin_cos();
                    let re = m0 * (sig[0] * cp - sig[1] * sp);
                    let im = m0 * (sig[0] * sp + sig[1] * cp);
                    if phantom.coil_maps.is_empty() {
                        row[0][0] += re;
                        row[0][1] += im;
                    } else {
                        for c in 0..coils {
                            let [sr, si] = phantom.coil_maps[c][v];
                            row[c][0] += re * sr - im * si;
                            row[c][1] += re * si + im * sr;
                        }
                    }
                }
            }
        });
        Ok(())
    }

    /// J-coupled quantum MRS voxels (`phantom.mrs_systems` + `mrs_concentrations`).
    pub(super) fn add_coupled_spins(
        &mut self,
        ctx: &CpuSimCtx<'_>,
        flat: &mut [[f64; 2]],
    ) -> Result<(), Error> {
        let &CpuSimCtx { seq, phantom, settings, static_dipole_hz, .. } = ctx;
        let [nx, ny, nz] = phantom.dims;
        let mut mrs_set = phantom.mrs_settings.unwrap_or_default();
        mrs_set.field_t = settings.field_t;
        for (sys_idx, sys) in phantom.mrs_systems.iter().enumerate() {
            let mut queries = Vec::new();
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let v = (iz * ny + iy) * nx + ix;
                        let conc = phantom
                            .mrs_concentrations
                            .get(v)
                            .and_then(|r| r.get(sys_idx))
                            .copied()
                            .unwrap_or(0.0);
                        if conc <= 0.0 {
                            continue;
                        }
                        let (b0_hz, b1_rel) = b0_b1_at(phantom, static_dipole_hz, v);
                        queries.push(vlab_mrs::MrsVoxelQuery {
                            voxel_idx: v,
                            pos_m: phantom.voxel_center_m(ix, iy, iz),
                            b0_hz,
                            b1_rel,
                            weight: conc,
                        });
                        self.weight += conc * sys.scale * sys.shifts_ppm.len() as f64;
                    }
                }
            }
            if queries.is_empty() {
                continue;
            }
            self.spins = self.spins.saturating_add(queries.len());
            let k_mrs = vlab_mrs::simulate_sequence_kspace(
                sys,
                seq,
                mrs_set,
                &queries,
                &phantom.tx_maps,
                &phantom.coil_maps,
                settings.dummies,
            )?;
            if k_mrs.len() != flat.len() {
                return Err(Kind::Refused.error(
                    "J-coupled MRS voxels in simulate_image require unfiltered ADC readouts (omit label_filter)",
                ));
            }
            for (dst, src) in flat.iter_mut().zip(k_mrs) {
                dst[0] += src[0];
                dst[1] += src[1];
            }
        }
        Ok(())
    }
}
