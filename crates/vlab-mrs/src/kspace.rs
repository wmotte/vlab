//! The k-space signal of a J-coupled spin system over a whole Pulseq file, voxel by voxel.

use crate::quantum::SectorEigen;
use crate::{
    MAX_RF_STEPS, MAX_RF_TURN, MrsSettings, SpinSystem, diagonalize_h0_sectors, pulseq,
    validate_settings, validate_system,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{C64, dot3};
use vlab_pulseq::seq::Sequence;

/// One voxel's spatial/field/weighting entry for unified multi-readout quantum J-coupled
/// imaging (`simulate_sequence_kspace`).
#[derive(Clone, Debug)]
pub struct MrsVoxelQuery {
    pub voxel_idx: usize,
    pub pos_m: [f64; 3],
    pub b0_hz: f64,
    pub b1_rel: f64,
    pub weight: f64,
}

/// Evolve a J-coupled quantum [`SpinSystem`] across an entire multi-readout Pulseq [`Sequence`]
/// (including dummy preparation cycles, static `RF_SHIMS`, dynamic `ptx_rf_waves`, slice-select
/// and encoding gradients, `b0_offsets`, ADC `phase_mod`, and `T1`/`T2` relaxation) over a list
/// of active voxels, returning multi-coil k-space `[sample * coils + coil]` matching
/// `vlab-image`'s exact sign convention `y(k) = sum_v weight_v * (Mx - i My) * exp(i rx_phase) * S_c(v)`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_sequence_kspace(
    system: &SpinSystem,
    seq: &Sequence,
    settings: MrsSettings,
    voxels: &[MrsVoxelQuery],
    tx_maps: &[Vec<[f64; 2]>],
    coil_maps: &[Vec<[f64; 2]>],
    dummies: usize,
) -> Result<Vec<[f64; 2]>, Error> {
    validate_system(system)?;
    validate_settings(&settings)?;
    if settings.tr_s.is_some() {
        return Err(Kind::Usage.error(
            "tr_s does not apply here: the repetition time follows from the sequence and its dummy \
             cycles",
        ));
    }
    let n_samples: usize =
        seq.blocks.iter().filter_map(|b| b.adc.map(|aid| seq.adc[aid].samples)).sum();
    let coils = coil_maps.len().max(1);
    if n_samples == 0 || voxels.is_empty() {
        return Ok(vec![[0.0; 2]; n_samples * coils]);
    }
    for (i, block) in seq.blocks.iter().enumerate() {
        if let (Some(rf), Some(adc)) = (block.rf, block.adc)
            && seq.adc[adc].delay < seq.rf[rf].delay + seq.rf[rf].rf.duration() - 1e-9
        {
            return Err(Kind::Refused.error(format!(
                "block {}: a readout before or during the pulse of its block is not supported for \
                 coupled spins",
                i + 1
            )));
        }
    }
    let gamma_hz_t = seq.nucleus.gamma_hz_per_t()?;
    let gamma_ratio = seq.nucleus.relative_to_h1()?;
    let hz_per_ppm = settings.field_t * gamma_hz_t * 1e-6;
    let n = system.shifts_ppm.len();
    let d = 1usize << n;
    let freqs_hz: Vec<f64> =
        system.shifts_ppm.iter().map(|&p| (p - settings.center_ppm) * hz_per_ppm).collect();
    let r2 = system.t2_s.map_or(0.0, |t2| 1.0 / t2) + PI * settings.line_broadening_hz;
    let t1_s = system.t1_s.or(settings.t1_s);
    let (states, evals, vecs) = diagonalize_h0_sectors(n, &freqs_hz, &system.couplings)?;
    let sec = SectorEigen { n, d, states: &states, evals: &evals, vecs: &vecs, r2 };
    let (blocks, durations) = compile(seq, gamma_hz_t, gamma_ratio);
    let run = Run {
        seq,
        tx_maps,
        coil_maps,
        coils,
        rounds: dummies.saturating_add(1),
        b1_scale: settings.b1_scale,
        gamma_hz_t,
        start: equilibrium(n, d),
        detect_pairs: detection_pairs(n, d),
        // Normalization so a single 1-spin system with scale=1 gives |Mxy| == 1.0 after 90°
        // excitation (exact match with single-pool Bloch water!).
        norm_fac: system.scale / ((d as f64) * 0.25),
        waits: durations.iter().map(|&dt| Wait::new(&sec, dt, t1_s)).collect(),
        max_h0_freq: freqs_hz
            .iter()
            .map(|f| f.abs())
            .chain(system.couplings.iter().map(|c| c.hz.abs()))
            .fold(0.0_f64, f64::max),
        blocks,
        sec,
    };

    let chunk_size = voxels.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let partials: Vec<Vec<[f64; 2]>> = voxels
        .par_chunks(chunk_size)
        .map(|chunk| -> Result<Vec<[f64; 2]>, Error> {
            let mut worker = Worker::new(&run, n_samples);
            for voxel in chunk.iter().filter(|v| v.weight != 0.0) {
                worker.voxel(voxel)?;
            }
            Ok(worker.ks)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut flat = vec![[0.0_f64; 2]; n_samples * coils];
    for p in partials {
        for (dst, src) in flat.iter_mut().zip(p) {
            dst[0] += src[0];
            dst[1] += src[1];
        }
    }
    Ok(flat)
}

/// Thermal equilibrium density matrix rho_0 = sum_i I_{i,z} (diagonal).
fn equilibrium(n: usize, d: usize) -> Vec<C64> {
    let mut start = vec![C64::ZERO; d * d];
    for state in 0..d {
        let mut mz = 0.0;
        for i in 0..n {
            mz += if (state >> i) & 1 == 0 { 0.5 } else { -0.5 };
        }
        start[state * d + state] = C64::new(mz, 0.0);
    }
    start
}

/// Detection pairs `(row, col)` where F_+ = sum_i I_{i,+} has entry 1 at `[raised, state]`,
/// so `Tr(F_+ * rho) = sum_{(raised, state)} rho[state * d + raised]`.
fn detection_pairs(n: usize, d: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(n * (d / 2));
    for state in 0..d {
        pairs.extend((0..n).filter(|i| (state >> i) & 1 == 1).map(|i| (state, state ^ (1 << i))));
    }
    pairs
}

/// Free precession between two events, the same for every voxel but for its place and field.
struct Free {
    dt_s: f64,
    /// Index into the table of durations; `None` if it takes no time.
    wait: Option<usize>,
    moment: [f64; 3],
    b0_cyc: f64,
}

struct Sample {
    free: Free,
    /// Sine and cosine of the receiver phase.
    rx_sc: (f64, f64),
}

struct Pulse {
    rf_idx: usize,
    block_idx: usize,
    /// Stretches with one gradient and field offset, in samples of `base_dt_s`.
    parts: Vec<pulseq::RfPart>,
    /// Pieces into which every sample of the file is cut.
    split: usize,
    has_ptx_waves: bool,
    base_dt_s: f64,
    base_b1_hz: Vec<[f64; 2]>,
}

struct Block {
    pre_rf: Option<Free>,
    rf: Option<Pulse>,
    samples: Vec<Sample>,
    tail: Option<Free>,
}

/// The whole file compiled once, with the distinct durations of its waits. This saves every voxel
/// the gradient moments, the B0 eddy integrals and the receiver phases.
fn compile(seq: &Sequence, gamma_hz_t: f64, gamma_ratio: f64) -> (Vec<Block>, Vec<f64>) {
    let mut durations: Vec<f64> = Vec::new();
    let mut blocks = Vec::with_capacity(seq.blocks.len());
    for (bi, blk) in seq.blocks.iter().enumerate() {
        let b0_wave = seq.b0_offset(bi);
        let mut from = 0.0_f64;
        let mut make_free = |a: f64, b: f64| -> Option<Free> {
            let dt_s = (b - a).max(0.0);
            if dt_s <= 1e-15 {
                return None;
            }
            let moment = vlab_pulseq::echo::moments(seq, blk, a, b).map(|v| v * gamma_ratio);
            let b0_cyc = b0_wave
                .map_or(0.0, |w| vlab_hardware::girf::b0_integral_cycles(w, a, b) * gamma_ratio);
            Some(Free { dt_s, wait: Some(duration_index(&mut durations, dt_s)), moment, b0_cyc })
        };

        let mut pre_rf = None;
        let mut rf = None;
        if let Some(rf_idx) = blk.rf {
            let ev = &seq.rf[rf_idx];
            pre_rf = make_free(0.0, ev.delay);
            let ptx_waves = seq.ptx_rf_waves.get(&rf_idx);
            let (base_dt_s, base_b1_hz) = match ptx_waves {
                Some(_) => (ev.rf.dt, Vec::new()),
                None => pulseq::rf_waveform(ev, gamma_hz_t),
            };
            let n_rf = ptx_waves.map_or(base_b1_hz.len(), |w| w[0].len());
            let (split, parts) =
                pulseq::rf_parts(seq, blk, ev, b0_wave, (base_dt_s, n_rf), gamma_ratio);
            rf = Some(Pulse {
                rf_idx,
                block_idx: bi,
                parts,
                split,
                has_ptx_waves: ptx_waves.is_some(),
                base_dt_s: base_dt_s / split as f64,
                base_b1_hz: pulseq::split_samples(base_b1_hz, split),
            });
            from = ev.delay + ev.rf.duration();
        }

        let mut samples = Vec::new();
        if let Some(aid) = blk.adc {
            let adc = &seq.adc[aid];
            samples.reserve(adc.samples);
            for k in 0..adc.samples {
                let t_s = adc.delay + (k as f64 + 0.5) * adc.dwell;
                let none = Free { dt_s: 0.0, wait: None, moment: [0.0; 3], b0_cyc: 0.0 };
                let free = make_free(from, t_s).unwrap_or(none);
                let rx_sc = seq.adc_sample_phase(aid, k, t_s).sin_cos();
                samples.push(Sample { free, rx_sc });
                from = t_s;
            }
        }
        let tail = make_free(from, blk.duration);
        blocks.push(Block { pre_rf, rf, samples, tail });
    }
    (blocks, durations)
}

/// Place of `dt` in the list of distinct durations, which grows if it is new.
fn duration_index(durations: &mut Vec<f64>, dt: f64) -> usize {
    let known = durations.iter().position(|&u| (u - dt).abs() <= 1e-15 * dt.max(1.0));
    known.unwrap_or_else(|| {
        durations.push(dt);
        durations.len() - 1
    })
}

type SectorPropagators = Vec<Vec<C64>>;

/// Free evolution over one duration.
struct Wait {
    propagator: SectorPropagators,
    decay: f64,
    e1: f64,
}

impl Wait {
    fn new(sec: &SectorEigen<'_>, dt: f64, t1_s: Option<f64>) -> Self {
        Wait {
            propagator: sec.build_propagator(dt),
            decay: (-sec.r2 * dt).exp(),
            e1: t1_s.map_or(1.0, |t1| (-dt / t1).exp()),
        }
    }
}

/// All that the voxels share.
struct Run<'a> {
    seq: &'a Sequence,
    tx_maps: &'a [Vec<[f64; 2]>],
    coil_maps: &'a [Vec<[f64; 2]>],
    coils: usize,
    /// Dummy cycles and the one that is recorded.
    rounds: usize,
    b1_scale: f64,
    gamma_hz_t: f64,
    start: Vec<C64>,
    detect_pairs: Vec<(usize, usize)>,
    norm_fac: f64,
    waits: Vec<Wait>,
    max_h0_freq: f64,
    blocks: Vec<Block>,
    sec: SectorEigen<'a>,
}

impl Run<'_> {
    /// Sum of the static shim weights at this voxel.
    fn shim(&self, pulse: &Pulse, voxel: &MrsVoxelQuery) -> (f64, f64) {
        if pulse.has_ptx_waves {
            return (0.0, 0.0);
        }
        let Some(Some(weights)) = self.seq.rf_shims.get(pulse.block_idx) else {
            return (1.0, 0.0);
        };
        let fields =
            (!self.tx_maps.is_empty()).then(|| self.tx_maps.iter().map(|m| m[voxel.voxel_idx]));
        pulseq::shim_sum(weights, fields)
    }
}

/// Pulse, split, part, B1, shift and shim: all that the effect of a part of a pulse depends on.
type SuperKey = (usize, usize, usize, usize, u64, u64, u64, u64);

/// One thread: its share of the signal, the density matrix, and pulses that it has met before.
struct Worker<'a> {
    run: &'a Run<'a>,
    ks: Vec<[f64; 2]>,
    rho: Vec<C64>,
    tmp: Vec<C64>,
    rho_out: Vec<C64>,
    rf_buf: Vec<[f64; 2]>,
    /// Half a step and a whole step of free evolution between the samples of a pulse.
    half_and_full: HashMap<u64, (SectorPropagators, Option<SectorPropagators>)>,
    super_seen: HashMap<SuperKey, usize>,
    super_cache: HashMap<SuperKey, Vec<C64>>,
}

impl<'a> Worker<'a> {
    fn new(run: &'a Run<'a>, n_samples: usize) -> Self {
        let dd = run.start.len();
        Worker {
            run,
            ks: vec![[0.0; 2]; n_samples * run.coils],
            rho: vec![C64::ZERO; dd],
            tmp: vec![C64::ZERO; dd],
            rho_out: vec![C64::ZERO; dd],
            rf_buf: Vec::new(),
            half_and_full: HashMap::new(),
            super_seen: HashMap::new(),
            super_cache: HashMap::new(),
        }
    }

    /// Add the signal of one voxel over the whole file.
    fn voxel(&mut self, voxel: &MrsVoxelQuery) -> Result<(), Error> {
        let run = self.run;
        self.rho.copy_from_slice(&run.start);
        for round in 0..run.rounds {
            let record = round + 1 == run.rounds;
            let mut sample = 0;
            for block in &run.blocks {
                if let Some(free) = &block.pre_rf {
                    self.wait(voxel, free);
                }
                if let Some(pulse) = &block.rf {
                    let shim = run.shim(pulse, voxel);
                    for part in &pulse.parts {
                        self.play(voxel, pulse, part, shim)?;
                    }
                }
                for s in &block.samples {
                    self.wait(voxel, &s.free);
                    if record {
                        self.sample(voxel, sample, s.rx_sc);
                    }
                    sample += 1;
                }
                if let Some(free) = &block.tail {
                    self.wait(voxel, free);
                }
            }
        }
        Ok(())
    }

    fn wait(&mut self, voxel: &MrsVoxelQuery, f: &Free) {
        let (run, rho) = (self.run, &mut self.rho);
        let total_cyc = dot3(f.moment, voxel.pos_m) + f.b0_cyc + voxel.b0_hz * f.dt_s;
        if let Some(index) = f.wait {
            let Wait { propagator, decay, e1 } = &run.waits[index];
            run.sec.conjugate(rho, propagator, &mut self.tmp);
            run.sec.relax_and_turn(rho, *decay, total_cyc);
            if *e1 < 1.0 {
                let d = run.sec.d;
                for i in 0..d {
                    let p = i * d + i;
                    let eq = run.start[p].re;
                    rho[p] = C64::new(eq + (rho[p].re - eq) * e1, rho[p].im * e1);
                }
            }
        } else if total_cyc != 0.0 {
            run.sec.turn(rho, total_cyc);
        }
    }

    /// The part of a pulse during which the gradient stands still.
    fn play(
        &mut self,
        voxel: &MrsVoxelQuery,
        pulse: &Pulse,
        part: &pulseq::RfPart,
        shim: (f64, f64),
    ) -> Result<(), Error> {
        let run = self.run;
        let b1 = voxel.b1_rel * run.b1_scale;
        let shift_hz = voxel.b0_hz + dot3(part.gradient_hz_per_m, voxel.pos_m) + part.b0_hz;
        // Exact Liouville RF superoperator cache for 1- and 2-spin systems (`d <= 4`): avoids
        // repeating multi-substep RF propagation across TRs and voxels sharing identical
        // `(rf_idx, B1, shift, shim)`.
        let key = (!pulse.has_ptx_waves && run.sec.d <= 4).then_some((
            pulse.rf_idx,
            pulse.split,
            part.samples.start,
            part.samples.end,
            b1.to_bits(),
            shift_hz.to_bits(),
            shim.0.to_bits(),
            shim.1.to_bits(),
        ));
        if let Some(map) = key.and_then(|k| self.super_cache.get(&k)) {
            apply_superoperator(map, &mut self.rho, &mut self.rho_out);
            return Ok(());
        }
        self.waveform(voxel, pulse, part, shim, b1);
        let peak_b1 = self.rf_buf.iter().map(|b| b[0].hypot(b[1])).fold(0.0_f64, f64::max);
        let fastest =
            run.max_h0_freq.max(shift_hz.abs()).max(run.max_h0_freq + shift_hz.abs()).max(peak_b1);
        let substeps = (fastest * pulse.base_dt_s / MAX_RF_TURN).ceil().max(1.0);
        if substeps * self.rf_buf.len() as f64 > MAX_RF_STEPS {
            return Err(
                Kind::Refused.error("J-coupled MRS RF pulse exceeds step limit in unified image")
            );
        }
        let substeps = substeps as usize;
        let step_dt = pulse.base_dt_s / substeps as f64;
        let total_steps = self.rf_buf.len() * substeps;
        let sec = &run.sec;
        let (half, full) = self
            .half_and_full
            .entry(step_dt.to_bits() ^ u64::from(total_steps > 1))
            .or_insert_with(|| {
                (
                    sec.build_propagator(0.5 * step_dt),
                    (total_steps > 1).then(|| sec.build_propagator(step_dt)),
                )
            });
        let part_s = part.samples.len() as f64 * pulse.base_dt_s;
        let (rf, tmp) = (&self.rf_buf, &mut self.tmp);
        let mut propagate = |rho: &mut [C64]| {
            let full = full.as_deref();
            sec.propagate_shaped_pulse_with(rho, step_dt, rf, substeps, -shift_hz, half, full, tmp);
            if shift_hz != 0.0 {
                sec.turn(rho, shift_hz * part_s);
            }
        };
        // Building the superoperator pays off once the same pulse keeps coming back.
        let again = key.filter(|&k| {
            total_steps >= 4 && {
                let count = self.super_seen.entry(k).or_insert(0);
                *count += 1;
                *count >= 4
            }
        });
        let Some(key) = again else {
            propagate(&mut self.rho);
            return Ok(());
        };
        let dd = self.rho.len();
        let mut map = vec![C64::ZERO; dd * dd];
        for (col, basis) in map.chunks_exact_mut(dd).enumerate() {
            basis[col] = C64::ONE;
            propagate(basis);
        }
        apply_superoperator(&map, &mut self.rho, &mut self.rho_out);
        self.super_cache.insert(key, map);
        Ok(())
    }

    /// Fill `rf_buf` with the pulse in hertz as this voxel feels it.
    fn waveform(
        &mut self,
        voxel: &MrsVoxelQuery,
        pulse: &Pulse,
        part: &pulseq::RfPart,
        shim: (f64, f64),
        b1: f64,
    ) {
        let run = self.run;
        let samples = part.samples.clone();
        self.rf_buf.clear();
        if !pulse.has_ptx_waves {
            let (sx, sy) = (shim.0 * b1, shim.1 * b1);
            let turned = |&[gx, gy]: &[f64; 2]| [gx * sx - gy * sy, gx * sy + gy * sx];
            self.rf_buf.extend(pulse.base_b1_hz[samples].iter().map(turned));
            return;
        }
        self.rf_buf.resize(samples.len(), [0.0, 0.0]);
        let scale = run.gamma_hz_t * b1;
        for (c, wave) in run.seq.ptx_rf_waves[&pulse.rf_idx].iter().enumerate() {
            let [sr, si] = run.tx_maps.get(c).map_or([1.0, 0.0], |m| m[voxel.voxel_idx]);
            for (dst, j) in self.rf_buf.iter_mut().zip(samples.clone()) {
                let (bx, by) = wave[j / pulse.split];
                dst[0] += (sr * bx - si * by) * scale;
                dst[1] += (sr * by + si * bx) * scale;
            }
        }
    }

    /// Add the signal of this moment to every coil.
    fn sample(&mut self, voxel: &MrsVoxelQuery, sample: usize, (sr, cr): (f64, f64)) {
        let run = self.run;
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        for &(state, raised) in &run.detect_pairs {
            let v = self.rho[state * run.sec.d + raised];
            mx += v.re;
            my += v.im;
        }
        mx *= run.norm_fac * voxel.weight;
        my *= run.norm_fac * voxel.weight;
        let re = mx * cr + my * sr;
        let im = mx * sr - my * cr;
        let base = sample * run.coils;
        if run.coil_maps.is_empty() {
            self.ks[base][0] += re;
            self.ks[base][1] += im;
        }
        for (dst, map) in self.ks[base..].iter_mut().zip(run.coil_maps) {
            let [cr_m, ci_m] = map[voxel.voxel_idx];
            dst[0] += re * cr_m - im * ci_m;
            dst[1] += re * ci_m + im * cr_m;
        }
    }
}

/// Apply a map stored column by column: `map[col * dd + row]`.
fn apply_superoperator(map: &[C64], rho: &mut [C64], out: &mut [C64]) {
    out.fill(C64::ZERO);
    for (column, &rc) in map.chunks_exact(rho.len()).zip(rho.iter()) {
        if rc.re == 0.0 && rc.im == 0.0 {
            continue;
        }
        for (dst, &m) in out.iter_mut().zip(column) {
            *dst = dst.add(m.mul(rc));
        }
    }
    rho.copy_from_slice(out);
}
