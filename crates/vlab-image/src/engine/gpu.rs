use super::{
    compile::{CompiledPulse, CompiledSeq, Event, tensor_b_contraction},
    cpu::Around,
    spins::Spin,
};
use crate::{ImagePhantom, ImageSettings};
use vlab_hardware::{
    concomitant::Concomitant,
    motion::{DynamicB0Drift, MotionModel, PhaseQuery, PhaseScratch},
    nonlinear::NonlinearFields,
};
use vlab_metal::{
    GpuEventAuxC, GpuEventExtC, GpuSpinExtC, ImageExtBuffers, ImageExtParamsC, image_sim_ext_gpu,
};
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt::Lineshape;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::Sequence;

pub(super) struct ExtGpuCtx<'a> {
    pub(super) seq: &'a Sequence,
    pub(super) tapes: &'a [CompiledSeq],
    pub(super) pulses: &'a [CompiledPulse],
    pub(super) spins: &'a [Spin],
    pub(super) all_tissues: &'a [Tissue],
    pub(super) phantom: &'a ImagePhantom,
    pub(super) settings: &'a ImageSettings,
    pub(super) use_two_pool: bool,
    pub(super) rounds: usize,
    pub(super) gamma_ratio: f64,
    pub(super) static_dipole_hz: Option<&'a [f64]>,
    pub(super) rotating_dipole: Option<&'a crate::dipole::RotatingDipoleBasis>,
    pub(super) motion: Option<&'a MotionModel>,
    pub(super) nonlinear: Option<&'a NonlinearFields>,
    pub(super) concomitant: Option<Concomitant>,
    pub(super) b0_drift: Option<&'a DynamicB0Drift>,
}

/// Rows of the affine motion at one time.
type MotionRows = ([f32; 4], [f32; 4], [f32; 4]);
/// Offset and length in `rf_b1`, offset + 1 in `rf_grad_eddy`, `dt`, carrier, and which shim.
type PulseMeta = (u32, u32, u32, f32, f32, u32);

/// The waveforms of all pulses, one after the other.
struct PulseTables {
    rf_b1: Vec<[f32; 2]>,
    rf_grad_eddy: Vec<[f32; 4]>,
    ptx_shims: Vec<[f32; 2]>,
    meta: Vec<PulseMeta>,
}

fn pulse_tables(ctx: &ExtGpuCtx<'_>) -> PulseTables {
    let n_tx = ctx.phantom.tx_maps.len();
    let mut rf_b1: Vec<[f32; 2]> = Vec::new();
    let mut rf_grad_eddy: Vec<[f32; 4]> = Vec::new();
    let mut ptx_shims: Vec<[f32; 2]> = Vec::new();
    let mut meta: Vec<PulseMeta> = Vec::with_capacity(ctx.pulses.len());
    for p in ctx.pulses {
        let rf_off = rf_b1.len() as u32;
        let channels = p.ptx_channels.as_ref().filter(|ch| n_tx > 0 && ch.len() == n_tx);
        let is_dyn_ptx = channels.is_some();
        let waves = channels.map_or(std::slice::from_ref(&p.rf.b1), Vec::as_slice);
        rf_b1.extend(waves.iter().flatten().map(|&(bx, by)| [bx as f32, by as f32]));
        let rf_len = waves[0].len() as u32;
        let grad_off1 = if p.grad_hz_per_m.is_some() || p.b0_eddy_hz.is_some() {
            let off1 = (rf_grad_eddy.len() + 1) as u32;
            for j in 0..(rf_len as usize) {
                let g = p.grad_hz_per_m.as_ref().map_or([0.0; 3], |gv| gv[j]);
                let e = p.b0_eddy_hz.as_ref().map_or(0.0, |ev| ev[j]);
                rf_grad_eddy.push([
                    (g[0] * ctx.gamma_ratio) as f32,
                    (g[1] * ctx.gamma_ratio) as f32,
                    (g[2] * ctx.gamma_ratio) as f32,
                    (e * ctx.gamma_ratio) as f32,
                ]);
            }
            off1
        } else {
            0u32
        };
        let shim_off1 = if is_dyn_ptx {
            u32::MAX
        } else if let Some(weights) = &p.rf_shims {
            if n_tx > 0 && weights.len() == n_tx {
                let off1 = (ptx_shims.len() / n_tx + 1) as u32;
                for &w in weights {
                    ptx_shims.push([w[0] as f32, w[1] as f32]);
                }
                off1
            } else {
                0u32
            }
        } else {
            0u32
        };
        meta.push((rf_off, rf_len, grad_off1, p.rf.dt as f32, p.carrier_hz as f32, shim_off1));
    }
    PulseTables { rf_b1, rf_grad_eddy, ptx_shims, meta }
}

fn not_affine() -> Error {
    Kind::Refused.error("Metal image solver requires an affine motion model; omit --metal")
}

/// Writes the event tapes in the form that the kernel reads.
struct EventWriter<'a> {
    ctx: &'a ExtGpuCtx<'a>,
    has_motion: bool,
    has_concomitant: bool,
    moving_field: bool,
    max_sub_dt: f32,
    /// End of the last event so far.
    last_t: f64,
    phase_scratch: PhaseScratch,
    events: Vec<GpuEventExtC>,
    aux: Vec<GpuEventAuxC>,
}

impl EventWriter<'_> {
    fn motion_rows(&self, t_s: f64) -> Result<MotionRows, Error> {
        let ctx = self.ctx;
        if let Some(mot) = ctx.motion {
            let (a, b) = mot.affine_at(t_s).ok_or_else(not_affine)?;
            Ok((
                [a[0][0] as f32, a[0][1] as f32, a[0][2] as f32, b[0] as f32],
                [a[1][0] as f32, a[1][1] as f32, a[1][2] as f32, b[1] as f32],
                [a[2][0] as f32, a[2][1] as f32, a[2][2] as f32, b[2] as f32],
            ))
        } else {
            Ok(([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]))
        }
    }

    fn wait(&mut self, ev: &Event, round_t: f64) -> Result<(), Error> {
        let ctx = self.ctx;
        let &Event::Wait {
            dt,
            moment,
            b0_eddy_c,
            maxwell,
            b_matrix_inc,
            b_matrix_stored_mz,
            b_matrix_ste_xy,
            block_idx,
            t_block,
            local_a,
            local_b,
        } = ev
        else {
            unreachable!("only for a wait")
        };
        let t_a = round_t + t_block + local_a;
        let t_b = round_t + t_block + local_b;
        let t_mid = 0.5 * (t_a + t_b);
        self.last_t = t_b;
        let (b_xy, b_mz) = if ctx.settings.stimulated_echo {
            (b_matrix_ste_xy, b_matrix_stored_mz)
        } else {
            (b_matrix_inc, [0.0; 6])
        };
        let has_b = b_xy.iter().chain(&b_mz).any(|&v| v != 0.0);
        let has_mw = self.has_concomitant
            && (maxwell.xx != 0.0
                || maxwell.yy != 0.0
                || maxwell.zz != 0.0
                || maxwell.xz != 0.0
                || maxwell.yz != 0.0);
        let drift = |t_a: f64, t_b: f64| {
            let Some(d) = ctx.b0_drift else { return (0.0, [0.0; 3]) };
            let at = |place| d.integral_cycles(place, t_a, t_b);
            let base = at([0.0; 3]);
            let [gx, gy, gz] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(at);
            (base, [gx - base, gy - base, gz - base])
        };
        // As on the CPU, a moving spin takes steps of at most 1 ms through a field that
        // varies with the place or the angle. They follow a first event that takes no
        // time and carries all the rest.
        let steps = if self.moving_field && dt > 1e-3 {
            ((dt / 1e-3).ceil() as usize).clamp(1, 2048)
        } else {
            1
        };
        let (drift_base_c, drift_grad_c) =
            if steps > 1 { (0.0, [0.0; 3]) } else { drift(t_a, t_b) };
        // The phase of the gradient along the path of a spin that begins at `x0` is
        // `along + moment . x0`.
        let (along_c, moment) = match (ctx.motion, block_idx) {
            (Some(mot), Some(i)) => {
                let query = PhaseQuery {
                    seq: ctx.seq,
                    block: &ctx.seq.blocks[i],
                    t_block: round_t + t_block,
                    interval: (local_a, local_b),
                    x0: [0.0; 3],
                    nonlinear: None,
                };
                let (c, k) = mot
                    .affine_gradient_phase(&query, &mut self.phase_scratch)
                    .ok_or_else(not_affine)?;
                (c * ctx.gamma_ratio, k.map(|v| v * ctx.gamma_ratio))
            }
            _ => (0.0, moment),
        };
        let need_aux = has_b || has_mw || self.has_motion || drift_grad_c.iter().any(|&v| v != 0.0);
        let aux_idx = if need_aux {
            let (mot_r0, mot_r1, mot_r2) = self.motion_rows(t_mid)?;
            let idx = self.aux.len() as u32;
            self.aux.push(GpuEventAuxC {
                b_inc0: [b_xy[0] as f32, b_xy[1] as f32, b_xy[2] as f32, (2.0 * b_xy[3]) as f32],
                b_inc1: [
                    (2.0 * b_xy[4]) as f32,
                    (2.0 * b_xy[5]) as f32,
                    maxwell.xx as f32,
                    maxwell.yy as f32,
                ],
                mw1: [maxwell.zz as f32, maxwell.xy as f32, maxwell.xz as f32, maxwell.yz as f32],
                drift_grad: [
                    drift_grad_c[0] as f32,
                    drift_grad_c[1] as f32,
                    drift_grad_c[2] as f32,
                    t_mid as f32,
                ],
                mot_r0,
                mot_r1,
                mot_r2,
                b_mz0: [b_mz[0] as f32, b_mz[1] as f32, b_mz[2] as f32, (2.0 * b_mz[3]) as f32],
                b_mz1: [(2.0 * b_mz[4]) as f32, (2.0 * b_mz[5]) as f32, 0.0, 0.0],
            });
            idx
        } else {
            u32::MAX
        };
        let now = if steps > 1 { 0.0 } else { dt };
        self.events.push(GpuEventExtC {
            u: [0, aux_idx, 0, 0],
            a: [moment[0] as f32, moment[1] as f32, moment[2] as f32, now as f32],
            b: [(along_c + b0_eddy_c * ctx.gamma_ratio) as f32, drift_base_c as f32, 0.0, 0.0],
        });
        if steps > 1 {
            let h = dt / steps as f64;
            for k in 0..steps {
                let from = t_a + k as f64 * h;
                let (base, grad) = drift(from, from + h);
                let (mot_r0, mot_r1, mot_r2) = self.motion_rows(from + 0.5 * h)?;
                self.events.push(GpuEventExtC {
                    u: [0, self.aux.len() as u32, 0, 0],
                    a: [0.0, 0.0, 0.0, h as f32],
                    b: [0.0, base as f32, 0.0, 0.0],
                });
                self.aux.push(GpuEventAuxC {
                    drift_grad: [grad[0] as f32, grad[1] as f32, grad[2] as f32, 0.0],
                    mot_r0,
                    mot_r1,
                    mot_r2,
                    ..Default::default()
                });
            }
        }
        Ok(())
    }

    fn pulse(
        &mut self,
        meta: &[PulseMeta],
        pulse_idx: usize,
        start: f64,
        ahead: Option<[f64; 2]>,
    ) -> Result<(), Error> {
        let ctx = self.ctx;
        let (rf_off, rf_len, grad_off1, dt, carrier, shim_off1) = meta[pulse_idx];
        let dur = ctx.pulses[pulse_idx].rf.duration();
        self.last_t = start + dur;
        // Centre, start and end of the pulse.
        let aux_idx = if self.has_motion || ctx.b0_drift.is_some() {
            let idx = self.aux.len() as u32;
            for time in [start + 0.5 * dur, start, start + dur] {
                let hz = |place| ctx.b0_drift.map_or(0.0, |d| d.field_hz(place, time));
                let base = hz([0.0; 3]);
                let (mot_r0, mot_r1, mot_r2) = self.motion_rows(time)?;
                self.aux.push(GpuEventAuxC {
                    drift_grad: [
                        (hz([1.0, 0.0, 0.0]) - base) as f32,
                        (hz([0.0, 1.0, 0.0]) - base) as f32,
                        (hz([0.0, 0.0, 1.0]) - base) as f32,
                        base as f32,
                    ],
                    mot_r0,
                    mot_r1,
                    mot_r2,
                    ..Default::default()
                });
            }
            idx
        } else {
            u32::MAX
        };
        let [ac, as_] = ahead.unwrap_or([1.0, 0.0]);
        self.events.push(GpuEventExtC {
            u: [1, rf_off, rf_len, grad_off1],
            a: [dt, carrier, self.max_sub_dt, f32::from_bits(aux_idx)],
            b: [ac as f32, as_ as f32, 0.0, f32::from_bits(shim_off1)],
        });
        Ok(())
    }

    /// `t_s` is the time of the sample if it is known, and `record` whether it is kept.
    fn sample(
        &mut self,
        sample_idx: usize,
        [cos_rx, sin_rx]: [f64; 2],
        t_s: Option<f64>,
        record: bool,
    ) -> Result<(), Error> {
        let aux_idx = if self.has_motion && record {
            let t_s = t_s.unwrap_or(self.last_t);
            let (mot_r0, mot_r1, mot_r2) = self.motion_rows(t_s)?;
            let idx = self.aux.len() as u32;
            self.aux.push(GpuEventAuxC { mot_r0, mot_r1, mot_r2, ..Default::default() });
            idx
        } else {
            u32::MAX
        };
        self.events.push(GpuEventExtC {
            u: [2, sample_idx as u32, u32::from(record), aux_idx],
            a: [cos_rx as f32, sin_rx as f32, 0.0, 0.0],
            b: [0.0; 4],
        });
        Ok(())
    }
}

fn gpu_spin(ctx: &ExtGpuCtx<'_>, sp: &Spin, rest_around: &Around) -> GpuSpinExtC {
    let has_motion = ctx.motion.is_some();
    let t = &ctx.all_tissues[sp.tissue_idx];
    let pos_map = ctx.nonlinear.map_or(sp.pos, |nl| nl.phi(sp.pos));
    let static_chi_hz = ctx.static_dipole_hz.map_or(0.0, |d| rest_around.scalar(d));
    let static_nl_b0 =
        if !has_motion { ctx.nonlinear.map_or(0.0, |nl| nl.static_b0(sp.pos)) } else { 0.0 };
    let base_b0 = if has_motion {
        sp.b0_intrinsic_hz + static_chi_hz
    } else {
        sp.b0_hz + static_chi_hz + static_nl_b0
    };
    let spin_two_pool = ctx.use_two_pool && t.pools.bound_fraction > 0.0;
    let mut sflags = 0u32;
    if spin_two_pool {
        sflags |= 1;
        if ctx.settings.lineshape == Lineshape::SuperLorentz {
            sflags |= 2;
        }
    }
    if sp.has_diffusion {
        sflags |= 4;
    }
    let r1w = if spin_two_pool { t.pools.r1_water } else { 1.0 / t.t1 };
    let r2w = if spin_two_pool { 1.0 / t.pools.t2_water } else { 1.0 / t.t2 };
    let d = sp.diffusion_tensor_m2_s;
    // The b-matrix that a nonlinear gradient makes here is linear in the nominal one, so
    // the tensor can take the change.
    let d = ctx.nonlinear.map_or(d, |nl| {
        std::array::from_fn(|i| {
            let mut unit = [0.0; 6];
            unit[i] = if i < 3 { 1.0 } else { 0.5 };
            tensor_b_contraction(d, nl.effective_b_matrix(unit, sp.pos))
        })
    });
    GpuSpinExtC {
        pos_weight: [pos_map[0] as f32, pos_map[1] as f32, pos_map[2] as f32, sp.weight as f32],
        pos_raw_b0: [sp.pos[0] as f32, sp.pos[1] as f32, sp.pos[2] as f32, base_b0 as f32],
        b1_relax: [
            (sp.b1_rel * ctx.gamma_ratio) as f32,
            r1w as f32,
            r2w as f32,
            if spin_two_pool { t.pools.bound_fraction as f32 } else { 0.0 },
        ],
        mt_params: [
            if spin_two_pool { t.pools.k_bound_to_water as f32 } else { 0.0 },
            if spin_two_pool { t.pools.r1_bound as f32 } else { 0.0 },
            if spin_two_pool { t.pools.t2_bound as f32 } else { 1.0e-5 },
            if spin_two_pool { t.pools.bound_freq_offset_hz as f32 } else { 0.0 },
        ],
        diff0: [d[0] as f32, d[1] as f32, d[2] as f32, d[3] as f32],
        diff1_meta: [
            d[4] as f32,
            d[5] as f32,
            f32::from_bits(sp.voxel_idx as u32),
            f32::from_bits(sflags),
        ],
    }
}

pub(super) fn run_image_ext_gpu(ctx: &ExtGpuCtx<'_>) -> Result<Vec<[f64; 2]>, Error> {
    let recorded = ctx.tapes.last().expect("at least one repetition");
    let n_samples = recorded.times_s.len();
    let coils = ctx.phantom.coil_maps.len().max(1);
    let n_tx = ctx.phantom.tx_maps.len();
    let n_groups = ctx.spins.len().div_ceil(128);
    let has_motion = ctx.motion.is_some();
    let has_concomitant = ctx.concomitant.is_some();
    let has_ptx =
        n_tx > 0 && ctx.pulses.iter().any(|p| p.rf_shims.is_some() || p.ptx_channels.is_some());
    let has_b0_map = has_motion && !ctx.phantom.b0_hz.is_empty();
    let has_b1_map = has_motion && !ctx.phantom.b1_rel.is_empty();
    let has_rot_dip = has_motion && ctx.rotating_dipole.is_some();
    let moving_field = has_b0_map || has_rot_dip || (has_motion && ctx.b0_drift.is_some());
    let flatten_rounds = ctx.tapes.len() > 1 || has_motion || ctx.b0_drift.is_some();

    let min_t1 = ctx.all_tissues.iter().map(|t| t.t1).fold(f64::INFINITY, f64::min);
    let min_t2 = ctx.all_tissues.iter().map(|t| t.t2).fold(f64::INFINITY, f64::min);
    let max_sub_dt = (10e-6_f64).min(0.01 * min_t1).min(0.01 * min_t2).max(1e-7) as f32;

    let PulseTables { rf_b1, rf_grad_eddy, ptx_shims, meta } = pulse_tables(ctx);
    let iter_rounds = if flatten_rounds { ctx.rounds } else { 1 };
    let gpu_rounds = if flatten_rounds { 1 } else { ctx.rounds };

    let mut writer = EventWriter {
        ctx,
        has_motion,
        has_concomitant,
        moving_field,
        max_sub_dt,
        last_t: 0.0,
        phase_scratch: PhaseScratch::default(),
        events: Vec::new(),
        aux: Vec::new(),
    };
    for rnd in 0..iter_rounds {
        let (which, round_t) = super::repetition(ctx.tapes, ctx.rounds, rnd);
        let tape = &ctx.tapes[which];
        let record_this = !flatten_rounds || (rnd + 1 == ctx.rounds);
        writer.last_t = round_t;
        for ev in &tape.events {
            match *ev {
                Event::Wait { .. } => writer.wait(ev, round_t)?,
                Event::Pulse { pulse_idx, t_start, ahead, .. } => {
                    writer.pulse(&meta, pulse_idx, round_t + t_start, ahead)?;
                }
                Event::Sample { sample_idx, cos_rx, sin_rx, .. } => {
                    let t_s = tape.times_s.get(sample_idx).map(|t| round_t + t);
                    writer.sample(sample_idx, [cos_rx, sin_rx], t_s, record_this)?;
                }
            }
        }
    }
    let EventWriter { events: gpu_events, aux: aux_buf, .. } = writer;

    let mut rot_dip6: Vec<f32> =
        if has_rot_dip { Vec::with_capacity(ctx.spins.len() * 6) } else { Vec::new() };
    let mut gpu_spins: Vec<GpuSpinExtC> = Vec::with_capacity(ctx.spins.len());
    for sp in ctx.spins {
        let around = Around::new(ctx.phantom, sp.pos);
        if let Some(basis) = ctx.rotating_dipole.filter(|_| has_rot_dip) {
            rot_dip6.extend(basis.basis_at_corners(&around.0).iter().map(|&v| v as f32));
        }
        gpu_spins.push(gpu_spin(ctx, sp, &around));
    }

    let n_voxels_gpu = if ctx.phantom.coil_maps.is_empty() && ctx.phantom.tx_maps.is_empty() {
        0u32
    } else {
        u32::try_from(ctx.phantom.voxel_count())
            .map_err(|_| Kind::Refused.error("phantom voxel count exceeds GPU u32 limit"))?
    };
    let mut coil_flat: Vec<[f32; 2]> = ctx
        .phantom
        .coil_maps
        .iter()
        .flat_map(|cm| cm.iter().map(|&v| [v[0] as f32, v[1] as f32]))
        .collect();
    // With transmit maps alone the kernel still reads a receive map.
    if coil_flat.is_empty() {
        coil_flat.resize(n_voxels_gpu as usize, [1.0, 0.0]);
    }
    let tx_flat: Vec<[f32; 2]> = ctx
        .phantom
        .tx_maps
        .iter()
        .flat_map(|tm| tm.iter().map(|&v| [v[0] as f32, v[1] as f32]))
        .collect();
    let mut b0_f32: Vec<f32> = Vec::new();
    for (used, map) in [(has_b0_map, &ctx.phantom.b0_hz), (has_b1_map, &ctx.phantom.b1_rel)] {
        if used {
            b0_f32.extend(map.iter().map(|&v| v as f32));
        }
    }

    let flags = [has_motion, has_concomitant, has_ptx, has_b0_map, has_rot_dip, has_b1_map]
        .iter()
        .enumerate()
        .fold(0u32, |flags, (bit, &on)| flags | (u32::from(on) << bit));
    let mw = ctx.concomitant.unwrap_or_default();
    let first_c = ctx.phantom.voxel_center_m(0, 0, 0);
    let vox_sz = ctx.phantom.voxel_size_m();
    let to_u32 = |v: usize, name: &str| {
        u32::try_from(v).map_err(|_| Kind::Refused.error(format!("{name} exceeds GPU u32 limit")))
    };
    let params = ImageExtParamsC {
        n_spins: to_u32(ctx.spins.len(), "n_spins")?,
        n_events: to_u32(gpu_events.len(), "n_events")?,
        n_samples: to_u32(n_samples, "n_samples")?,
        n_coils: to_u32(coils, "n_coils")?,
        n_voxels: n_voxels_gpu,
        n_tx: to_u32(n_tx, "n_tx")?,
        rounds: to_u32(gpu_rounds, "rounds")?,
        n_groups: to_u32(n_groups, "n_groups")?,
        dim_x: ctx.phantom.dims[0] as u32,
        dim_y: ctx.phantom.dims[1] as u32,
        dim_z: ctx.phantom.dims[2] as u32,
        flags,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
        b0_t: mw.b0_t as f32,
        mw_alpha: mw.alpha as f32,
        gamma_ratio: ctx.gamma_ratio as f32,
        first_center_m: [first_c[0] as f32, first_c[1] as f32, first_c[2] as f32, 0.0],
        voxel_size_m: [vox_sz[0] as f32, vox_sz[1] as f32, vox_sz[2] as f32, 0.0],
        z0_m: [mw.z0_m[0] as f32, mw.z0_m[1] as f32, 0.0, 0.0],
    };
    let bufs = ImageExtBuffers {
        spins: &gpu_spins,
        events: &gpu_events,
        aux: &aux_buf,
        rf_b1: &rf_b1,
        rf_grad_eddy: &rf_grad_eddy,
        coil_maps: &coil_flat,
        tx_maps: &tx_flat,
        ptx_shims: &ptx_shims,
        b0_map: &b0_f32,
        rot_dip6: &rot_dip6,
    };
    image_sim_ext_gpu(&params, &bufs)
}

pub(super) fn run_image_gpu(
    compiled: &CompiledSeq,
    pulses: &[CompiledPulse],
    spins: &[Spin],
    all_tissues: &[Tissue],
    phantom: &ImagePhantom,
    rounds: usize,
    gamma_ratio: f64,
) -> Result<Vec<[f64; 2]>, Error> {
    use vlab_metal::{GpuEventC, GpuSpinC, ImageGpuParamsC, image_sim_gpu};
    let n_samples = compiled.times_s.len();
    let coils = phantom.coil_maps.len().max(1);
    let n_groups = spins.len().div_ceil(128);
    let mut rf_b1: Vec<[f32; 2]> = Vec::new();
    let mut rf_grad_eddy: Vec<[f32; 4]> = Vec::new();
    let mut pulse_meta: Vec<(u32, u32, u32, f32, f32)> = Vec::with_capacity(pulses.len());
    for p in pulses {
        let rf_off = rf_b1.len() as u32;
        let rf_len = p.rf.b1.len() as u32;
        for &(bx, by) in &p.rf.b1 {
            rf_b1.push([bx as f32, by as f32]);
        }
        let grad_off1 = if p.grad_hz_per_m.is_some() || p.b0_eddy_hz.is_some() {
            let off1 = (rf_grad_eddy.len() + 1) as u32;
            for j in 0..p.rf.b1.len() {
                let g = p.grad_hz_per_m.as_ref().map_or([0.0; 3], |gv| gv[j]);
                let e = p.b0_eddy_hz.as_ref().map_or(0.0, |ev| ev[j]);
                rf_grad_eddy.push([
                    (g[0] * gamma_ratio) as f32,
                    (g[1] * gamma_ratio) as f32,
                    (g[2] * gamma_ratio) as f32,
                    (e * gamma_ratio) as f32,
                ]);
            }
            off1
        } else {
            0u32
        };
        pulse_meta.push((rf_off, rf_len, grad_off1, p.rf.dt as f32, p.carrier_hz as f32));
    }
    let mut gpu_events = Vec::with_capacity(compiled.events.len());
    for ev in &compiled.events {
        match *ev {
            Event::Wait { dt, moment, b0_eddy_c, .. } => {
                gpu_events.push(GpuEventC {
                    kind: 0,
                    u0: 0,
                    u1: 0,
                    u2: 0,
                    a: [moment[0] as f32, moment[1] as f32, moment[2] as f32, dt as f32],
                    b: [(b0_eddy_c * gamma_ratio) as f32, 0.0, 0.0, 0.0],
                });
            }
            Event::Pulse { pulse_idx, .. } => {
                let (rf_off, rf_len, grad_off1, dt, carrier) = pulse_meta[pulse_idx];
                gpu_events.push(GpuEventC {
                    kind: 1,
                    u0: rf_off,
                    u1: rf_len,
                    u2: grad_off1,
                    a: [dt, carrier, 0.0, 0.0],
                    b: [0.0; 4],
                });
            }
            Event::Sample { sample_idx, cos_rx, sin_rx, .. } => {
                gpu_events.push(GpuEventC {
                    kind: 2,
                    u0: sample_idx as u32,
                    u1: 0,
                    u2: 0,
                    a: [cos_rx as f32, sin_rx as f32, 0.0, 0.0],
                    b: [0.0; 4],
                });
            }
        }
    }
    let gpu_spins: Vec<GpuSpinC> = spins
        .iter()
        .map(|sp| {
            let t = &all_tissues[sp.tissue_idx];
            GpuSpinC {
                pos_weight: [
                    sp.pos[0] as f32,
                    sp.pos[1] as f32,
                    sp.pos[2] as f32,
                    sp.weight as f32,
                ],
                b0_b1_t1_t2: [
                    sp.b0_hz as f32,
                    (sp.b1_rel * gamma_ratio) as f32,
                    (1.0 / t.t1) as f32,
                    (1.0 / t.t2) as f32,
                ],
                voxel_idx: sp.voxel_idx as u32,
                _pad: [0; 3],
            }
        })
        .collect();
    let n_voxels_gpu = if phantom.coil_maps.is_empty() {
        0u32
    } else {
        u32::try_from(phantom.voxel_count())
            .map_err(|_| Kind::Refused.error("phantom voxel count exceeds GPU u32 limit"))?
    };
    let coil_flat: Vec<[f32; 2]> = phantom
        .coil_maps
        .iter()
        .flat_map(|cm| cm.iter().map(|&v| [v[0] as f32, v[1] as f32]))
        .collect();
    let to_u32 = |v: usize, name: &str| {
        u32::try_from(v).map_err(|_| Kind::Refused.error(format!("{name} exceeds GPU u32 limit")))
    };
    let params = ImageGpuParamsC {
        n_spins: to_u32(spins.len(), "n_spins")?,
        n_events: to_u32(gpu_events.len(), "n_events")?,
        n_samples: to_u32(n_samples, "n_samples")?,
        n_coils: to_u32(coils, "n_coils")?,
        rounds: to_u32(rounds, "rounds")?,
        n_groups: to_u32(n_groups, "n_groups")?,
        gamma_rad_s_t: vlab_primitives::GAMMA as f32,
    };
    image_sim_gpu(&params, &gpu_spins, &gpu_events, &rf_b1, &rf_grad_eddy, &coil_flat, n_voxels_gpu)
}
