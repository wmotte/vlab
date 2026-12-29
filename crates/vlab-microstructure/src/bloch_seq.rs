//! Full 3D Bloch-Torrey Monte-Carlo simulator for arbitrary Pulseq sequences.
//!
//! Unlike the pure-phase gradient-waveform path in `walker.rs`, every diffusing spin carries a
//! full 3D magnetisation vector `M = (Mx, My, Mz)` evolved across arbitrary Pulseq RF pulses
//! (finite-duration sinc, block, adiabatic, phase-cycled bSSFP, multi-flip GRE, spin echoes),
//! time-varying gradients, compartment-specific T1/T2 relaxation, membrane permeability, surface
//! relaxivity/MT, and local microscopic susceptibility fields (Wharton & Bowtell 2012 hollow
//! myelin sheaths, spherical dipoles, and arbitrary 3D myelinated triangle meshes).
//!
//! The walkers of one voxel lie spread over its full size, each in its own copy of the
//! microstructure: crushers and spoilers dephase them as they do tissue.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};
use vlab_pulseq::seq::Sequence;

use super::{
    MAX_WALKERS, McSettings, Substrate,
    flow::CompiledVelocity,
    geometry::{CompiledSubstrate, compile_substrate},
    step::Walls,
    tally::{mc_runtime_warnings, ratio_error, shortest_t2},
};

mod cpu;
mod metal;
mod motion;
mod timeline;

use timeline::{CompiledSeq, compile_sequence, follow_moments};

const MAX_TOTAL_STEPS: usize = 50_000_000;
/// Gradient moment between two pulses, in cycles per metre, that counts as balanced: a thousandth
/// of a turn over 1 mm.
const BALANCED_PER_M: f64 = 1.0;

/// Complex signal at one Pulseq ADC readout (centre sample of the readout block).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McSeqReadout {
    /// Time of readout centre within the final cycle, in seconds.
    pub time_s: f64,
    /// Demodulated complex transverse signal `[Re, Im]` normalized to equilibrium `M0 = 1`.
    pub signal: [f64; 2],
    /// Magnitude `|S|`.
    pub magnitude: f64,
    /// Phase `atan2(Im, Re)` in radians.
    pub phase_rad: f64,
    /// Mean longitudinal magnetisation `<Mz>` at this readout.
    pub mz: f64,
    /// Optional per-compartment `[Re, Im]` contributions (weighted by equilibrium fraction).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intra: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub myelin: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<[f64; 2]>,
}

/// Output of a full 3D Bloch-walker Pulseq simulation on a microstructural substrate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McSeqResult {
    /// Sampling error across full simulations with independent walker seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc_uncertainty: Option<crate::uncertainty::Sampling<crate::uncertainty::Bloch>>,
    /// Kish effective sample size for the equilibrium weights.
    #[serde(default)]
    pub effective_walkers: f64,
    pub readouts: Vec<McSeqReadout>,
    pub walkers: usize,
    pub cycles: usize,
    pub steps_per_cycle: usize,
    pub membrane_crossings: u64,
    pub membrane_reflections: u64,
    /// Mean local susceptibility frequency shift (Hz) per compartment `[intra, myelin, extra]`.
    pub mean_freq_hz: [f64; 3],
    /// Equilibrium density-weighted walker fractions `[intra, myelin, extra]`.
    pub compartment_fractions: [f64; 3],
    /// Standard error of `S` at each readout, as if the walkers were independent. Spread over a
    /// voxel they cover it evenly, so the real error is smaller where a spoiler dephases them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stderr: Vec<f64>,
    /// Number of steps where the per-step wall-bounce cap was exhausted.
    #[serde(default)]
    pub bounce_cap_hits: u64,
    /// Runtime discretization, statistical precision, and wall-bounce warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// One acquisition, ready to run.
struct Run<'a> {
    substrate: &'a Substrate,
    settings: &'a McSettings,
    cycles: usize,
    b0_rad_s: f64,
    /// Size of the voxel over which the walkers lie spread, if known.
    voxel: Option<[f64; 3]>,
    gamma_rad: f64,
    seq: CompiledSeq,
    /// The gradient of every step, in the frame of the laboratory.
    waves: Vec<[f64; 3]>,
    vel: CompiledVelocity,
    compiled: CompiledSubstrate,
    /// The transverse loss per wall encounter is `exp(-(rho + rho_mt) x)`, the exchange of Mz with
    /// the membrane `exp(-rho_mt x)`: the first to the power of this share.
    surf_mt_frac: f64,
    /// Whether every T2 is at most twice its T1, so that no vector may leave the unit sphere.
    physical_t2: bool,
}

/// Sums over the walkers for one readout.
#[derive(Clone, Default)]
struct ReadAcc {
    re: f64,
    im: f64,
    re2: f64,
    im2: f64,
    /// The same signal times the weight of the walker.
    wre: f64,
    wim: f64,
    mz: f64,
    comp_re: [f64; 3],
    comp_im: [f64; 3],
}

/// Sums over the walkers of the whole acquisition.
#[derive(Default)]
struct Totals {
    acc: Vec<ReadAcc>,
    w: f64,
    w2: f64,
    comp_w: [f64; 3],
    om_sum: [f64; 3],
    om_cnt: [u64; 3],
    walls: Walls,
    max_m_norm2: f64,
    nonfinite: bool,
}

/// How far the sums can be trusted.
struct Precision {
    /// Rounding that a readout of one may carry.
    slack: f64,
    /// Whether the signal is known per compartment.
    regions_known: bool,
}

/// Simulate a full 3D Bloch-walker Monte-Carlo acquisition for an arbitrary Pulseq sequence
/// on any microstructural substrate (including hollow myelin sheaths, spherical dipoles, and
/// arbitrary 3D myelinated triangle meshes).
///
/// The walkers lie spread over the voxel `settings.voxel_m`, or else the definition `VoxelSize`.
/// Every readout gives the signal of that whole voxel, with the phase of its place in k-space since
/// the last excitation taken out if that place lies within the image. A slice-selective pulse acts
/// with its own profile. Without a voxel size, a sequence that leaves gradient moment between two
/// pulses is refused: only a spread of places can dephase the magnetisation.
pub fn simulate_sequence(
    substrate: &Substrate,
    seq: &Sequence,
    settings: McSettings,
    cycles: usize,
    b0_hz: f64,
    b1_scale: f64,
) -> Result<McSeqResult, Error> {
    let (mut first, report) = crate::uncertainty::repeat(
        &settings,
        |settings| Run::prepare(substrate, seq, settings, cycles, [b0_hz, b1_scale], false)?.play(),
        |step, stats: &mut crate::uncertainty::Bloch, value| {
            step.series(&mut stats.readouts, value.readouts.iter(), |out, r| {
                step.complex(out, r.signal)
            })?;
            step.series(&mut stats.mz, value.readouts.iter(), |out, r| step.scalar(out, r.mz))
        },
        |r| &mut r.warnings,
    )?;
    first.mc_uncertainty = report;
    Ok(first)
}

/// One run of [`simulate_sequence`], ignoring `mc_repeats`, with `Mx + i My` at every ADC
/// sample beside the readout centres: a readout may be long against T2 or against the turn that B0
/// gives. The samples count their phase from the receiver of the ADC event alone, the centres also
/// from the first pulse and the first readout.
pub fn simulate_sequence_samples(
    substrate: &Substrate,
    seq: &Sequence,
    settings: &McSettings,
    cycles: usize,
    b0_hz: f64,
    b1_scale: f64,
) -> Result<(McSeqResult, Vec<[f64; 2]>), Error> {
    let mut all =
        Run::prepare(substrate, seq, settings, cycles, [b0_hz, b1_scale], true)?.play()?;
    let centres = seq.blocks.iter().filter(|b| b.adc.is_some()).count();
    let samples = all.readouts.split_off(centres).into_iter().map(|r| r.signal).collect();
    all.stderr.truncate(centres);
    Ok((all, samples))
}

fn validate(settings: &McSettings, cycles: usize, b0_hz: f64, b1_scale: f64) -> Result<(), Error> {
    if settings.walkers == 0 || settings.walkers > MAX_WALKERS {
        return Err(Kind::Usage
            .error(format!("walkers must be in 1..={MAX_WALKERS}, got {}", settings.walkers)));
    }
    if !settings.dt_s.is_finite() || settings.dt_s <= 0.0 {
        return Err(Kind::Usage.error("dt_s must be finite and > 0"));
    }
    if settings.wall_dynamics.is_active() {
        return Err(Kind::Refused
            .error("walls that move (wall_dynamics) are not part of the Bloch walkers"));
    }
    if cycles == 0 {
        return Err(Kind::Usage.error("cycles must be >= 1"));
    }
    if !b0_hz.is_finite() || !b1_scale.is_finite() || b1_scale < 0.0 {
        return Err(Kind::Usage.error("b0_hz must be finite and b1_scale >= 0"));
    }
    if !settings.field_t.is_finite() || settings.field_t <= 0.0 {
        return Err(Kind::Usage.error("field_t must be finite and > 0"));
    }
    Ok(())
}

/// Whether no T2 is longer than twice its T1.
fn has_physical_t2(settings: &McSettings) -> bool {
    let pair_ok = |t1: Option<f64>, t2: Option<f64>| match (t1, t2) {
        (Some(a), Some(b)) => b <= 2.0 * a * (1.0 + 1e-9),
        // Mz recovers and the transverse part never decays.
        (Some(_), None) => false,
        _ => true,
    };
    pair_ok(settings.t1_intra_s, settings.t2_intra_s)
        && pair_ok(settings.t1_myelin_s, settings.t2_myelin_s)
        && pair_ok(
            settings.t1_extra_s.or(settings.t1_intra_s),
            settings.t2_extra_s.or(settings.t2_intra_s),
        )
}

impl<'a> Run<'a> {
    fn prepare(
        substrate: &'a Substrate,
        seq: &Sequence,
        settings: &'a McSettings,
        cycles: usize,
        [b0_hz, b1_scale]: [f64; 2],
        every_sample: bool,
    ) -> Result<Self, Error> {
        validate(settings, cycles, b0_hz, b1_scale)?;
        let voxel = match settings.voxel_m {
            Some(v) if v.iter().all(|l| l.is_finite() && *l > 0.0) => Some(v),
            Some(_) => return Err(Kind::Usage.error("voxel_m must hold three positive numbers")),
            None => seq.definition_vec3("VoxelSize")?,
        };
        let gamma_rad = settings.nucleus.gamma_rad_per_s_t()?;
        let mut cseq = compile_sequence(seq, settings.dt_s, b1_scale, every_sample)?;
        // The receiver follows the nominal gradients; hardware errors stay in the signal.
        let nominal = seq.with_nominal_gradients();
        let nominal = nominal.as_ref().unwrap_or(seq);
        let mut moments = follow_moments(nominal, gamma_rad / TAU, cycles, false);
        if every_sample {
            let samples = follow_moments(nominal, gamma_rad / TAU, cycles, true);
            moments.readouts.extend(samples.readouts);
        }
        if let Some(voxel) = voxel {
            for p in &mut cseq.adcs {
                let k = moments.readouts[p.readout];
                if (0..3).all(|a| (k[a] * voxel[a]).abs() <= 0.5 + 1e-6) {
                    p.k = k;
                }
            }
        } else if moments.between_pulses > BALANCED_PER_M {
            return Err(Kind::Refused.error(format!(
                "the gradients leave {:.0} cycles/m between two pulses; give the voxel size over which \
                 they dephase, as voxel_m in the settings or as definition VoxelSize",
                moments.between_pulses
            )));
        }
        if cycles.saturating_mul(cseq.steps.len()) > MAX_TOTAL_STEPS {
            return Err(Kind::Refused.error(format!(
                "Bloch-MC requires {} total steps per walker (limit {MAX_TOTAL_STEPS}); reduce cycles or increase dt_s",
                cycles.saturating_mul(cseq.steps.len())
            )));
        }
        let waves: Vec<[f64; 3]> = cseq.steps.iter().map(|s| s.g_t_m).collect();
        let vel =
            CompiledVelocity::compile(settings.velocity_field.as_ref(), settings.velocity_m_s)?;
        let compiled = compile_substrate(substrate, &waves, cseq.dt_s, settings)?;
        let rho_mt = settings.surface_mt_rate_m_s;
        let surf_mt_frac =
            if rho_mt > 0.0 { rho_mt / (settings.surface_relaxivity_m_s + rho_mt) } else { 0.0 };
        Ok(Self {
            substrate,
            settings,
            cycles,
            b0_rad_s: TAU * b0_hz,
            voxel,
            gamma_rad,
            seq: cseq,
            waves,
            vel,
            compiled,
            surf_mt_frac,
            physical_t2: has_physical_t2(settings),
        })
    }

    fn play(&self) -> Result<McSeqResult, Error> {
        let (totals, precision) =
            if self.settings.use_metal { metal::run(self)? } else { cpu::run(self)? };
        totals.finish(self, &precision)
    }

    /// The gradients in the frame of the substrate.
    fn local_waves(&self) -> &[[f64; 3]] {
        match &self.compiled {
            CompiledSubstrate::ParallelPlates(d) => &d.waves_local,
            CompiledSubstrate::ClosedCylinder(d) => &d.waves_local,
            CompiledSubstrate::PeriodicCylinders(d) => &d.waves_local,
            _ => &self.waves,
        }
    }
}

impl Totals {
    fn new(readouts: usize) -> Self {
        Self { acc: vec![ReadAcc::default(); readouts], ..Self::default() }
    }

    fn merge(&mut self, o: &Self) {
        // Without `..`, so that no new sum is forgotten here.
        let Self { acc, w, w2, comp_w, om_sum, om_cnt, walls, max_m_norm2, nonfinite } = o;
        self.w += w;
        self.w2 += w2;
        self.walls.add(walls);
        self.max_m_norm2 = self.max_m_norm2.max(*max_m_norm2);
        self.nonfinite |= nonfinite;
        for r in 0..3 {
            self.comp_w[r] += comp_w[r];
            self.om_sum[r] += om_sum[r];
            self.om_cnt[r] += om_cnt[r];
        }
        for (dst, src) in self.acc.iter_mut().zip(acc) {
            dst.re += src.re;
            dst.im += src.im;
            dst.re2 += src.re2;
            dst.im2 += src.im2;
            dst.wre += src.wre;
            dst.wim += src.wim;
            dst.mz += src.mz;
            for r in 0..3 {
                dst.comp_re[r] += src.comp_re[r];
                dst.comp_im[r] += src.comp_im[r];
            }
        }
    }

    fn finish(self, run: &Run<'_>, precision: &Precision) -> Result<McSeqResult, Error> {
        let norm_limit = (1.0 + 1e-4) * (1.0 + 1e-4);
        if self.nonfinite || (run.physical_t2 && self.max_m_norm2 > norm_limit) {
            return Err(Kind::Unsettled.error(format!(
                "Bloch-MC magnetization violated physical unit-sphere bound (max |M| = {:.6})",
                self.max_m_norm2.sqrt()
            )));
        }
        let inv_w = if self.w > 0.0 { 1.0 / self.w } else { 0.0 };
        let mut stderr = Vec::with_capacity(self.acc.len());
        let mut readouts = Vec::with_capacity(self.acc.len());
        for (a, &time_s) in self.acc.iter().zip(&run.seq.readout_times) {
            let (re, im, mz) = (a.re * inv_w, a.im * inv_w, a.mz * inv_w);
            check_readout([re, im], mz, run.physical_t2, precision.slack)?;
            stderr.push(ratio_error([re, im], a.re2 + a.im2, [a.wre, a.wim], self.w, self.w2));
            let own = |r: usize| {
                (precision.regions_known && self.comp_w[r] > 0.0)
                    .then_some([a.comp_re[r] * inv_w, a.comp_im[r] * inv_w])
            };
            readouts.push(McSeqReadout {
                time_s,
                signal: [re, im],
                magnitude: re.hypot(im),
                phase_rad: im.atan2(re),
                mz,
                intra: own(0),
                myelin: own(1),
                extra: own(2),
            });
        }
        let (walkers, steps_per_cycle) = (run.settings.walkers, run.seq.steps.len());
        let mut warnings = mc_runtime_warnings(
            run.substrate,
            &run.waves,
            run.seq.dt_s,
            run.gamma_rad,
            stderr.iter().copied().fold(0.0, f64::max),
            self.walls.bounce_cap_hits as f64 / (walkers * run.cycles * steps_per_cycle) as f64,
            shortest_t2(run.settings, self.comp_w),
        );
        warnings.extend(run.compiled.throat_warning(run.seq.dt_s));
        if self.w * self.w <= self.w2 {
            warnings
                .push("MC walker stderr unavailable with fewer than two positive weights".into());
        }
        Ok(McSeqResult {
            mc_uncertainty: None,
            effective_walkers: if self.w2 > 0.0 { self.w * self.w / self.w2 } else { 0.0 },
            readouts,
            walkers,
            cycles: run.cycles,
            steps_per_cycle,
            membrane_crossings: self.walls.crossings,
            membrane_reflections: self.walls.reflections,
            mean_freq_hz: std::array::from_fn(|r| match self.om_cnt[r] {
                0 => 0.0,
                n => self.om_sum[r] / (n as f64 * TAU),
            }),
            compartment_fractions: self.comp_w.map(|w| w * inv_w),
            stderr,
            bounce_cap_hits: self.walls.bounce_cap_hits,
            warnings,
        })
    }
}

/// Refuse a readout that is no number or, when T2 is at most twice T1, lies outside the unit sphere.
fn check_readout([re, im]: [f64; 2], mz: f64, bounded: bool, slack: f64) -> Result<(), Error> {
    let mag = re.hypot(im);
    if mag.is_finite()
        && mz.is_finite()
        && (!bounded || (mag <= 1.0 + slack && mz.abs() <= 1.0 + slack))
    {
        return Ok(());
    }
    Err(Kind::Unsettled
        .error(format!("Bloch-MC readout violated physical bounds (|S|={mag:.6}, Mz={mz:.6})")))
}
