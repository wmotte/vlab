//! Small-volume forward model for an arbitrary receive trajectory.
//! The input image uses the negative Fourier phase.
//! Receiver phase is already removed. Positions are in metres; a moving point collects the phase
//! along its own path (see `path`).

use rayon::prelude::*;
use serde::Deserialize;
use std::{collections::BTreeMap, f64::consts::TAU};
use vlab_hardware::{
    concomitant::{Concomitant, MaxwellMoments},
    girf::{GradientModel, b0_integral_cycles},
    motion::MotionModel,
    nonlinear::NonlinearFields,
};
use vlab_primitives::GAMMA_HZ_PER_T;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::mt;
use vlab_primitives::pulse::Rf;
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::echo;
use vlab_pulseq::seq::{self, RfUse, Sequence, ptx};

mod chain;
pub mod path;
#[cfg(test)]
mod tests;

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal;

type Complex = [f64; 2];
const MAX_CHANNEL_SAMPLES: usize = 1 << 20;
const MAX_PRODUCTS: usize = 1 << 30;
const MAX_PULSE_STEPS: usize = 1 << 26;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Excitation {
    tissue: String,
    hz_per_volt: Vec<Vec<Complex>>,
    volts: Vec<Vec<Complex>>,
    dt_s: f64,
    gradient_t_m: Option<Vec<Vec3>>,
    /// Optional per-step zeroth-order B0 eddy-current offset in Hz (Pulseq +B0 sign).
    #[serde(default)]
    b0_eddy_hz: Option<Vec<f64>>,
    /// Optional concomitant Maxwell field model during pTx RF excitation.
    #[serde(skip)]
    concomitant: Option<Concomitant>,
    /// Optional nonlinear gradient / higher-order B0 model during pTx RF excitation.
    #[serde(skip)]
    nonlinear: Option<NonlinearFields>,
    /// Start of the pulse on the clock of the dynamic B0 waveforms.
    #[serde(skip)]
    start_s: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileExcitation {
    tissue: String,
    hz_per_volt: Vec<Vec<Complex>>,
    volts_per_hz: f64,
    block: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acquisition {
    xyz_m: Vec<Vec3>,
    receive: Vec<Vec<Complex>>,
    b0_hz: Vec<f64>,
    r2star_per_s: Vec<f64>,
    image: Option<Vec<Complex>>,
    shot_images: Option<Vec<Vec<Complex>>>,
    #[serde(skip)]
    shot_offsets: Option<Vec<usize>>,
    pub ptx: Option<Excitation>,
    sequence_ptx: Option<FileExcitation>,
    /// Every pulse of the file in order, see `chain`.
    sequence_chain: Option<chain::Chain>,
    pub times_s: Option<Vec<f64>>,
    k_per_m: Option<Vec<Vec3>>,
    delta_k_per_m: Option<Vec<Vec3>>,
    /// Accumulated zeroth-order B0 eddy-current phase per ADC sample (cycles, Pulseq +B0 sign),
    /// populated when a GIRF/eddy-current model is applied to a Pulseq sequence.
    #[serde(skip)]
    b0_eddy_cycles: Option<Vec<f64>>,
    /// Accumulated quadratic gradient integrals per ADC sample, populated when concomitant
    /// Maxwell fields are enabled with a Pulseq sequence.
    #[serde(skip)]
    maxwell_moments: Option<Vec<MaxwellMoments>>,
    /// Active concomitant field parameters when enabled.
    #[serde(skip)]
    concomitant: Option<Concomitant>,
    /// Optional nonlinear gradient and higher-order B0 field model.
    #[serde(skip)]
    nonlinear: Option<NonlinearFields>,
    /// Optional time-dependent 3D motion model applied to all points (e.g. harmonic, rigid, drift).
    #[serde(default)]
    motion: Option<MotionModel>,
    /// Optional per-point 3D motion models for non-rigid deformation or curved vessels.
    #[serde(default)]
    point_motion: Option<Vec<MotionModel>>,
    /// The gradients up to every sample, kept for moving points.
    #[serde(skip)]
    path: Option<path::Path>,
    /// Time zero of every shot on the clock of the dynamic B0 waveforms.
    #[serde(skip)]
    origins_s: Vec<f64>,
}

#[derive(serde::Serialize)]
pub struct Samples {
    pub k_per_m: Vec<Vec3>,
    pub samples: Vec<Vec<Complex>>,
    /// Water and bound magnetisation after the pulse, each relative to equilibrium.
    pub states: Option<Vec<[f64; 6]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shot_offsets: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b0_eddy_phase_rad: Option<Vec<f64>>,
}

fn product([x, y]: Complex, [u, v]: Complex) -> Complex {
    [x * u - y * v, x * v + y * u]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn finite<const N: usize>(v: &[f64; N]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl Acquisition {
    /// With sequence_ptx, explicitly select one excitation from rest and
    /// stop before the next RF event. No magnetisation history is inferred.
    pub fn use_pulseq(&mut self, text: &str, field: f64) -> Result<(), Error> {
        self.use_pulseq_with_hardware(text, field, None, None)
    }

    /// Like `use_pulseq`, optionally applying a GIRF/eddy-current model to the
    /// Pulseq gradients (plus zeroth-order B0 eddy currents), concomitant Maxwell fields,
    /// and/or nonlinear gradient / higher-order B0 fields during excitation and readout.
    pub fn use_pulseq_with_hardware(
        &mut self,
        text: &str,
        field: f64,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
    ) -> Result<(), Error> {
        self.use_pulseq_with_fields(text, field, girf, concomitant, None)
    }

    pub fn use_pulseq_with_fields(
        &mut self,
        text: &str,
        field: f64,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
        nonlinear: Option<NonlinearFields>,
    ) -> Result<(), Error> {
        self.use_pulseq_for_nucleus(
            text,
            field,
            vlab_primitives::Nucleus::H1,
            girf,
            concomitant,
            nonlinear,
        )
    }

    pub fn use_pulseq_for_nucleus(
        &mut self,
        text: &str,
        field: f64,
        nucleus: vlab_primitives::Nucleus,
        girf: Option<&GradientModel>,
        concomitant: Option<Concomitant>,
        nonlinear: Option<NonlinearFields>,
    ) -> Result<(), Error> {
        if self.sequence_chain.is_some() {
            return Err(Kind::Usage.error("a chain is run with run_chain"));
        }
        if let Some(nl) = &nonlinear {
            nl.validate()?;
        }
        self.concomitant = concomitant;
        self.nonlinear = nonlinear;
        let Some(input) = self.sequence_ptx.take() else {
            let mut parsed = seq::parse_for_nucleus(text, field, nucleus)?;
            if let Some(model) = girf {
                parsed = model.apply(&parsed)?;
            }
            let ratio = nucleus.relative_to_h1()?;
            parsed = parsed.scaled_for_nucleus(nucleus)?;
            self.use_sequence(&parsed)?;
            // `use_sequence` integrated `MaxwellMoments` on gradients already scaled by `ratio`
            // (so `G^2` carried `ratio^2`); dividing by `ratio` restores exact `gamma_X * B_c(G_phys)`.
            if (ratio - 1.0).abs() > 1e-15 {
                let inv = 1.0 / ratio;
                if let Some(mws) = &mut self.maxwell_moments {
                    for m in mws {
                        m.xx *= inv;
                        m.yy *= inv;
                        m.zz *= inv;
                        m.xy *= inv;
                        m.xz *= inv;
                        m.yz *= inv;
                    }
                }
                if let Some(path) = &mut self.path {
                    path.scale_maxwell(inv);
                }
            }
            return Ok(());
        };
        if self.image.is_some()
            || self.shot_images.is_some()
            || self.ptx.is_some()
            || self.k_per_m.is_some()
            || self.times_s.is_some()
            || !input.volts_per_hz.is_finite()
            || input.volts_per_hz <= 0.0
        {
            return Err(Kind::Usage.error("sequence_ptx requires a positive V/Hz scale and no separate image, pTx or trajectory"));
        }
        let ratio = nucleus.relative_to_h1()?;
        let ptx::Shot { sequence: mut seq, block, hz, .. } =
            ptx::shot_for_nucleus(text, field, input.block, nucleus)?;
        if let Some(model) = girf {
            seq = model.apply(&seq)?;
        }
        if (ratio - 1.0).abs() > 1e-15 {
            seq = seq.scaled_for_nucleus(nucleus)?;
        }
        let excitation = &seq.blocks[block];
        let before: f64 = seq.blocks[..block].iter().map(|b| b.duration).sum();
        let rf = &seq.rf[excitation.rf.expect("transmit block")];
        let end = rf.delay + rf.rf.duration();
        let gradient = excitation.gradients.iter().any(Option::is_some);
        let b0_wave = seq.b0_offset(block);
        // A constant RF event can span many gradient samples. Split it
        // before integrating the gradient so its mean cannot hide a ramp.
        let parts = if gradient || b0_wave.is_some() {
            let raster = seq
                .definitions
                .get("GradientRasterTime")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|&v| v.is_finite() && v > 0.0)
                .ok_or_else(|| {
                    Kind::File.error("missing or invalid GradientRasterTime definition")
                })?;
            let r = rf.rf.dt / raster;
            ((r - 1e-10).ceil() as usize).max(1)
        } else {
            1
        };
        let steps = hz.len().saturating_mul(parts);
        if steps > ptx::MAX_STEPS {
            return Err(Kind::Refused.error("too many gradient steps in selected pTx pulse"));
        }
        let dt_s = rf.rf.dt / parts as f64;
        let gradient_t_m = gradient.then(|| {
            (0..steps)
                .map(|j| {
                    let a = rf.delay + j as f64 * dt_s;
                    echo::moments(&seq, excitation, a, a + dt_s)
                        .map(|m| m / (GAMMA_HZ_PER_T * dt_s))
                })
                .collect()
        });
        let b0_eddy_hz = b0_wave.and_then(|w| {
            let vals: Vec<f64> = (0..steps)
                .map(|j| {
                    let a = rf.delay + j as f64 * dt_s;
                    b0_integral_cycles(w, a, a + dt_s) / dt_s
                })
                .collect();
            vals.iter().any(|v| v.abs() > 1e-12).then_some(vals)
        });
        let volts = hz
            .into_iter()
            .flat_map(|channels| {
                let drive: Vec<Complex> =
                    channels.into_iter().map(|z| z.map(|v| v * input.volts_per_hz)).collect();
                std::iter::repeat_n(drive, parts)
            })
            .collect();
        self.ptx = Some(Excitation {
            tissue: input.tissue,
            hz_per_volt: input.hz_per_volt,
            volts,
            dt_s,
            gradient_t_m,
            b0_eddy_hz,
            concomitant,
            nonlinear: self.nonlinear.clone(),
            start_s: before + rf.delay,
        });
        self.origins_s = vec![before + end];
        let k = echo::moments(&seq, excitation, end, excitation.duration);
        let b0_c = b0_wave.map_or(0.0, |w| b0_integral_cycles(w, end, excitation.duration));
        let maxwell = if concomitant.is_some() {
            Concomitant::block_moments(&seq, excitation, end, excitation.duration)
        } else {
            MaxwellMoments::default()
        };
        self.readout(&seq, block + 1, excitation.duration - end, k, b0_c, maxwell)?;
        if (ratio - 1.0).abs() > 1e-15 {
            let inv = 1.0 / ratio;
            if let Some(mws) = &mut self.maxwell_moments {
                for m in mws {
                    m.xx *= inv;
                    m.yy *= inv;
                    m.zz *= inv;
                    m.xy *= inv;
                    m.xz *= inv;
                    m.yz *= inv;
                }
            }
            if let Some(path) = &mut self.path {
                path.scale_maxwell(inv);
            }
        }
        Ok(())
    }

    /// Use the same gradient integrals as the signal simulator, without a
    /// nearest-echo selection. A free trajectory need never visit the origin.
    fn use_sequence(&mut self, seq: &Sequence) -> Result<(), Error> {
        if self.k_per_m.is_some() || self.times_s.is_some() || self.ptx.is_some() {
            return Err(Kind::Usage
                .error("a sequence requires an image at RF centre and no explicit trajectory"));
        }
        if seq.parallel_transmit {
            return Err(Kind::Refused.error("multi-channel RF in a Pulseq file is not supported"));
        }
        let mut offsets = vec![0];
        let mut before = 0.0;
        for (index, block) in seq.blocks.iter().enumerate() {
            if let Some(i) = block.rf {
                let rf = &seq.rf[i];
                if rf.use_ != RfUse::Excitation
                    || block.adc.is_some()
                    || block.gradients.iter().any(Option::is_some)
                {
                    return Err(Kind::Refused.error("expected isolated nonselective excitations"));
                }
                if offsets.len() > self.shot_images.as_ref().map_or(1, Vec::len) {
                    return Err(Kind::Usage.error("expected one shot image per excitation"));
                }
                let center = rf.delay + rf.center_time();
                let start = block.duration - center;
                let b0_c = seq
                    .b0_offset(index)
                    .map_or(0.0, |w| b0_integral_cycles(w, center, block.duration));
                let maxwell = if self.concomitant.is_some() {
                    Concomitant::block_moments(seq, block, center, block.duration)
                } else {
                    MaxwellMoments::default()
                };
                self.readout(seq, index + 1, start, [0.0; 3], b0_c, maxwell)?;
                offsets.push(self.times_s.as_ref().expect("ADC times").len());
                self.origins_s.push(before + center);
            }
            before += block.duration;
            if block.adc.is_some() && offsets.len() == 1 {
                return Err(Kind::Refused.error("ADC before excitation"));
            }
        }
        if offsets.len() == 1 {
            return Err(Kind::Refused.error("expected at least one excitation"));
        }
        if self.shot_images.is_some() {
            self.shot_offsets = Some(offsets);
        }
        Ok(())
    }

    fn readout(
        &mut self,
        seq: &Sequence,
        first: usize,
        mut start: f64,
        mut k: Vec3,
        mut b0_cycles: f64,
        mut maxwell: MaxwellMoments,
    ) -> Result<(), Error> {
        let mut path =
            self.moves().then(|| self.path.take().unwrap_or_else(|| path::Path::new(seq)));
        if let Some(path) = &mut path {
            // The rest of the block with the pulse.
            let to = seq.blocks[first - 1].duration;
            let (t_block, from) = (start - to, to - start);
            path.push(path::Segment { block: first - 1, t_block, from, to, maxwell });
        }
        // Blocks without samples only count when a sample follows.
        let mut waiting = Vec::new();
        let has_b0 = !seq.b0_offsets.is_empty();
        let has_maxwell = self.concomitant.is_some();
        let positions = self.k_per_m.get_or_insert_with(Vec::new);
        let times = self.times_s.get_or_insert_with(Vec::new);
        let b0_out = has_b0.then(|| self.b0_eddy_cycles.get_or_insert_with(Vec::new));
        let maxwell_out = has_maxwell.then(|| self.maxwell_moments.get_or_insert_with(Vec::new));
        let previous = times.len();
        let mut b0_buf = b0_out.map(std::mem::take).unwrap_or_default();
        let mut mw_buf = maxwell_out.map(std::mem::take).unwrap_or_default();
        for (bi, block) in seq.blocks.iter().enumerate().skip(first) {
            if block.rf.is_some() {
                break;
            }
            let b0_wave = seq.b0_offset(bi);
            let mut seen = (0.0, maxwell);
            let mut mw_integ =
                has_maxwell.then(|| Concomitant::block_integrator(seq, block, maxwell));
            if let Some(i) = block.adc {
                let adc = &seq.adc[i];
                if adc.freq != 0.0 || adc.samples > MAX_CHANNEL_SAMPLES - times.len() {
                    return Err(Kind::Refused.error("frequency-offset ADC or too many samples"));
                }
                let mut prev_t = 0.0;
                let mut cur_b0 = b0_cycles;
                let mut cur_mw = maxwell;
                waiting.drain(..).for_each(|s| path.iter_mut().for_each(|p| p.push(s)));
                for (time, moment) in echo::samples(seq, block, adc, 0.0) {
                    times.push(start + time);
                    positions.push(std::array::from_fn(|j| k[j] + moment[j]));
                    if has_b0 {
                        if let Some(w) = b0_wave {
                            cur_b0 += b0_integral_cycles(w, prev_t, time);
                        }
                        b0_buf.push(cur_b0);
                    }
                    let before = cur_mw;
                    if let Some(integ) = mw_integ.as_mut() {
                        cur_mw = integ.advance_to(time);
                        mw_buf.push(cur_mw);
                    }
                    if let Some(path) = &mut path {
                        let maxwell = path::since(cur_mw, before);
                        path.push(path::Segment {
                            block: bi,
                            t_block: start,
                            from: prev_t,
                            to: time,
                            maxwell,
                        });
                        path.sample();
                    }
                    prev_t = time;
                }
                seen = (prev_t, cur_mw);
            }
            for (q, m) in k.iter_mut().zip(echo::moments(seq, block, 0.0, block.duration)) {
                *q += m;
            }
            if let Some(w) = b0_wave {
                b0_cycles += b0_integral_cycles(w, 0.0, block.duration);
            }
            if let Some(mut integ) = mw_integ {
                maxwell = integ.advance_to(block.duration);
            }
            if path.is_some() && block.duration > seen.0 {
                waiting.push(path::Segment {
                    block: bi,
                    t_block: start,
                    from: seen.0,
                    to: block.duration,
                    maxwell: path::since(maxwell, seen.1),
                });
            }
            start += block.duration;
        }
        self.path = path;
        if has_b0 {
            self.b0_eddy_cycles = Some(b0_buf);
        }
        if has_maxwell {
            self.maxwell_moments = Some(mw_buf);
        }
        if times.len() == previous {
            return Err(Kind::Refused.error("expected ADC samples after excitation"));
        }
        Ok(())
    }

    pub fn set_nonlinear(&mut self, nonlinear: Option<NonlinearFields>) -> Result<(), Error> {
        if let Some(nl) = &nonlinear {
            nl.validate()?;
        }
        if let Some(tx) = &mut self.ptx {
            tx.nonlinear = nonlinear.clone();
        }
        self.nonlinear = nonlinear;
        Ok(())
    }

    fn moves(&self) -> bool {
        let moving = |m: &MotionModel| !m.is_static();
        self.motion.as_ref().is_some_and(moving) || self.point_motion.iter().flatten().any(moving)
    }

    /// The caller supplies one complex image at time zero, or one finite
    /// eight-channel excitation. In the latter case time starts at pulse end.
    pub fn sample(
        &self,
        tissues: &BTreeMap<String, Tissue>,
        metal: bool,
    ) -> Result<Samples, Error> {
        if self.sequence_ptx.is_some() || self.sequence_chain.is_some() {
            return Err(Kind::Usage.error("sequence_ptx and sequence_chain require --sequence"));
        }
        if self.motion.is_some() && self.point_motion.is_some() {
            return Err(Kind::Usage.error("specify either motion or point_motion, not both"));
        }
        if let Some(m) = &self.motion {
            m.validate()?;
        }
        if let Some(pm) = &self.point_motion {
            if pm.len() != self.xyz_m.len() {
                return Err(Kind::Usage.error("point_motion length must match xyz_m"));
            }
            for m in pm {
                m.validate()?;
            }
        }
        let n = self.xyz_m.len();
        let channels = self.receive.first().map_or(0, Vec::len);
        if n == 0
            || channels == 0
            || self.receive.len() != n
            || self.b0_hz.len() != n
            || self.r2star_per_s.len() != n
            || !self.xyz_m.iter().all(finite)
            || !self.b0_hz.iter().all(|v| v.is_finite())
            || !self.r2star_per_s.iter().all(|v| v.is_finite() && *v >= 0.0)
            || self.receive.iter().any(|row| {
                row.len() != channels
                    || !row.iter().all(finite)
                    || row.iter().all(|v| *v == [0.0; 2])
            })
        {
            return Err(Kind::Usage.error(
                "expected finite position, B0, nonnegative R2* and receive sensitivities per point",
            ));
        }
        let (Some(k), Some(times)) = (&self.k_per_m, &self.times_s) else {
            return Err(Kind::Usage.error("expected k_per_m and times_s or a Pulseq sequence"));
        };
        let m = times.len();
        if m == 0 || k.len() != m || !times.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(
                Kind::Usage.error("expected a nonnegative time and a position per ADC sample")
            );
        }
        if n.saturating_mul(channels) > MAX_CHANNEL_SAMPLES
            || m.saturating_mul(channels) > MAX_CHANNEL_SAMPLES
            || n.saturating_mul(m * channels) > MAX_PRODUCTS
        {
            return Err(Kind::Refused.error("too many point, sample and channel combinations"));
        }
        let mut k = k.clone();
        if let Some(errors) = &self.delta_k_per_m {
            if errors.len() != m {
                return Err(Kind::Usage.error("trajectory deviations must match all ADC samples"));
            }
            for (v, d) in k.iter_mut().zip(errors) {
                for i in 0..3 {
                    v[i] += d[i];
                }
            }
        }
        if !k.iter().all(finite) {
            return Err(Kind::Usage.error("nonfinite k-space position"));
        }
        if let Some(images) = &self.shot_images {
            let offsets = self
                .shot_offsets
                .as_ref()
                .ok_or_else(|| Kind::Usage.error("shot_images requires --sequence"))?;
            if self.image.is_some()
                || self.ptx.is_some()
                || offsets.len() != images.len() + 1
                || offsets.last() != Some(&m)
                || images.iter().any(|x| x.len() != n || !x.iter().all(finite))
            {
                return Err(Kind::Usage
                    .error("expected one finite image per excitation and no other source"));
            }
            let mut samples = Vec::with_capacity(m);
            for (shot, (image, pair)) in images.iter().zip(offsets.windows(2)).enumerate() {
                let rows = pair[0]..pair[1];
                samples.extend(self.encode_image(
                    &k[rows.clone()],
                    &times[rows.clone()],
                    image,
                    metal,
                    (rows.start, self.origins_s[shot]),
                )?);
            }
            let b0_eddy_phase_rad =
                self.b0_eddy_cycles.as_ref().map(|c| c.iter().map(|&v| -TAU * v).collect());
            return Ok(Samples {
                k_per_m: k,
                samples,
                states: None,
                shot_offsets: Some(offsets.clone()),
                b0_eddy_phase_rad,
            });
        }
        let (image, states) = match (&self.image, &self.ptx) {
            (Some(x), None) if x.len() == n && x.iter().all(finite) => (x.clone(), None),
            (None, Some(tx)) => {
                let tissue = tissues
                    .get(&tx.tissue)
                    .ok_or_else(|| Kind::Usage.error("unknown pTx tissue"))?;
                let states = tx.excite_with_motion(
                    tissue,
                    &self.xyz_m,
                    &self.b0_hz,
                    self.motion.as_ref(),
                    self.point_motion.as_deref(),
                )?;
                // Under positive B0, Bloch's Mx+iMy turns in the positive
                // direction. The receive operator uses exp(-i 2 pi B0 t).
                let x = states.iter().map(|s| [tissue.m0 * s[0], -tissue.m0 * s[1]]).collect();
                (x, Some(states))
            }
            _ => {
                return Err(Kind::Usage
                    .error("supply either one complex image value per point or a pTx excitation"));
            }
        };
        let origin = match (self.origins_s.first(), &self.ptx) {
            (Some(&origin), _) => origin,
            (None, Some(tx)) => tx.volts.len() as f64 * tx.dt_s,
            (None, None) => 0.0,
        };
        let samples = self.encode_image(&k, times, &image, metal, (0, origin))?;
        let b0_eddy_phase_rad =
            self.b0_eddy_cycles.as_ref().map(|c| c.iter().map(|&v| -TAU * v).collect());
        Ok(Samples { k_per_m: k, samples, states, shot_offsets: None, b0_eddy_phase_rad })
    }

    /// The first sample of the shot, and its time zero on the clock of the dynamic B0 waveforms.
    fn encode_image(
        &self,
        k: &[Vec3],
        times: &[f64],
        image: &[Complex],
        metal: bool,
        (sample_offset, origin_s): (usize, f64),
    ) -> Result<Vec<Vec<Complex>>, Error> {
        if metal {
            if self.motion.is_some() || self.point_motion.is_some() {
                return Err(Kind::Refused.error(
                    "time-dependent motion encoding requires double-precision CPU; omit --metal",
                ));
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                let needs_extended = self.concomitant.is_some()
                    || self.b0_eddy_cycles.is_some()
                    || self.nonlinear.is_some();
                if needs_extended {
                    metal::encode_extended(self, k, times, image, (sample_offset, origin_s))
                } else {
                    metal::encode(self, k, times, image)
                }
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                let _ = (sample_offset, origin_s);
                Err(Kind::Refused.error("use a macOS build with --features metal"))
            }
        } else {
            self.encode(k, times, image, (sample_offset, origin_s))
        }
    }

    fn encode(
        &self,
        k: &[Vec3],
        times: &[f64],
        image: &[Complex],
        (sample_offset, origin_s): (usize, f64),
    ) -> Result<Vec<Vec<Complex>>, Error> {
        let channels = self.receive[0].len();
        let b0_cycles = self.b0_eddy_cycles.as_deref();
        let maxwell = self.maxwell_moments.as_deref();
        let conc = self.concomitant;
        let nl = self.nonlinear.as_ref();
        // Precompute dynamic B0 drive integrals once in O(C_dyn * (M + W)) instead of
        // walking each waveform per point per sample (was O(M * N * W)).
        let dyn_ints: Vec<Vec<f64>> =
            nl.map_or_else(Vec::new, |f| dynamic_integrals(f, times, origin_s));

        if !self.moves() {
            // Static points: hoist nonlinear phi(r), static_b0(r), and dynamic B0 sensitivities
            // out of the O(M * N) inner loop into O(N).
            let mapped_pts: Vec<Vec3> = match nl {
                Some(f) => self.xyz_m.iter().map(|&r| f.phi(r)).collect(),
                None => Vec::new(),
            };
            let b0_eff: Vec<f64> = match nl {
                Some(f) => self
                    .xyz_m
                    .iter()
                    .zip(&self.b0_hz)
                    .map(|(&r, &b0)| b0 + f.static_b0(r))
                    .collect(),
                None => Vec::new(),
            };
            let dyn_sens: Vec<Vec<f64>> = match nl {
                Some(f) if !f.dynamic_b0.is_empty() => f
                    .dynamic_b0
                    .iter()
                    .map(|ch| {
                        self.xyz_m
                            .iter()
                            .map(|&r| ch.terms.iter().map(|p| p.eval(r)).sum())
                            .collect()
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let pts_ref: &[Vec3] = if nl.is_some() { &mapped_pts } else { &self.xyz_m };
            let b0_ref: &[f64] = if nl.is_some() { &b0_eff } else { &self.b0_hz };

            return k
                .par_iter()
                .zip(times)
                .enumerate()
                .map(|(idx, (&q, &t))| {
                    let s_idx = sample_offset + idx;
                    let b0_eddy = b0_cycles.map_or(0.0, |c| c[s_idx]);
                    let mw = maxwell.map(|m| m[s_idx]);
                    let mut row = vec![[0.0; 2]; channels];
                    for (i, &source) in image.iter().enumerate() {
                        let mut dyn_c = 0.0;
                        for (ci, sens_c) in dyn_sens.iter().enumerate() {
                            dyn_c += sens_c[i] * dyn_ints[ci][idx];
                        }
                        let mw_cycles = match (conc, mw) {
                            (Some(c), Some(m)) => c.phase_cycles(&m, self.xyz_m[i]),
                            _ => 0.0,
                        };
                        let phase = -TAU
                            * (dot(q, pts_ref[i]) + t * b0_ref[i] + b0_eddy + dyn_c + mw_cycles);
                        let (s, c) = phase.sin_cos();
                        let gain = (-t * self.r2star_per_s[i]).exp();
                        let z = product(source, [gain * c, gain * s]);
                        for (sample, &sensitivity) in row.iter_mut().zip(&self.receive[i]) {
                            let [x, y] = product(z, sensitivity);
                            sample[0] += x;
                            sample[1] += y;
                        }
                    }
                    if !row.iter().all(finite) {
                        return Err(Kind::Unsettled.error("nonfinite receiver signal"));
                    }
                    Ok(row)
                })
                .collect();
        }

        let m = k.len();
        let rows = sample_offset..sample_offset + m;
        let mut paths = Vec::with_capacity(2);
        let (own, deviation);
        if let Some(path) = &self.path {
            paths.push((path, rows.clone()));
            if let Some(errors) = &self.delta_k_per_m {
                deviation = path::Path::through(&errors[rows], times, &[0, m])?;
                paths.push((&deviation, 0..m));
            }
        } else {
            own = path::Path::through(k, times, &[0, m])?;
            paths.push((&own, 0..m));
        }
        let fields = path::Fields { nonlinear: nl, concomitant: conc, origin_s };
        let still = MotionModel::Static;
        let point = |i: usize| {
            let own = self.point_motion.as_ref().map(|p| &p[i]);
            (own.or(self.motion.as_ref()).unwrap_or(&still), self.xyz_m[i])
        };
        let mut out = vec![vec![[0.0; 2]; channels]; m];
        path::each_batch(image.len(), m, &paths, &fields, point, |points, phases| {
            out.par_iter_mut().zip(times).enumerate().for_each(|(j, (row, &t))| {
                let common = b0_cycles.map_or(0.0, |c| c[sample_offset + j]);
                for (own, i) in phases.chunks_exact(m).zip(points.clone()) {
                    let (s, c) = (-TAU * (own[j] + t * self.b0_hz[i] + common)).sin_cos();
                    let gain = (-t * self.r2star_per_s[i]).exp();
                    let z = product(image[i], [gain * c, gain * s]);
                    for (sample, &sensitivity) in row.iter_mut().zip(&self.receive[i]) {
                        let [x, y] = product(z, sensitivity);
                        sample[0] += x;
                        sample[1] += y;
                    }
                }
            });
        })?;
        if !out.iter().flatten().all(finite) {
            return Err(Kind::Unsettled.error("nonfinite receiver signal"));
        }
        Ok(out)
    }
}

/// Integral of every dynamic B0 waveform from time zero of a shot, `origin_s` on their clock, up to
/// each sample.
pub fn dynamic_integrals(fields: &NonlinearFields, times: &[f64], origin_s: f64) -> Vec<Vec<f64>> {
    if fields.dynamic_b0.is_empty() {
        return Vec::new();
    }
    let clock: Vec<f64> =
        std::iter::once(origin_s).chain(times.iter().map(|t| origin_s + t)).collect();
    let mut out = fields.precompute_dynamic_integrals(&clock);
    for row in &mut out {
        let before = row.remove(0);
        row.iter_mut().for_each(|v| *v -= before);
    }
    out
}

impl Excitation {
    fn excite_with_motion(
        &self,
        tissue: &Tissue,
        xyz: &[Vec3],
        b0: &[f64],
        motion: Option<&MotionModel>,
        point_motion: Option<&[MotionModel]>,
    ) -> Result<Vec<[f64; 6]>, Error> {
        let samples = self.volts.len();
        let n_ch = self.volts.first().map_or(0, Vec::len);
        if samples == 0
            || n_ch == 0
            || self.hz_per_volt.len() != xyz.len()
            || self.volts.iter().any(|r| r.len() != n_ch)
            || self.hz_per_volt.iter().any(|r| r.len() != n_ch)
            || !self.dt_s.is_finite()
            || self.dt_s <= 0.0
            || !self.volts.iter().chain(&self.hz_per_volt).flatten().all(finite)
            || self
                .gradient_t_m
                .as_ref()
                .is_some_and(|g| g.len() != samples || !g.iter().all(finite))
            || self
                .b0_eddy_hz
                .as_ref()
                .is_some_and(|e| e.len() != samples || !e.iter().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error(
                "expected matching finite pTx channels, a positive dwell and one gradient and B0 offset per step",
            ));
        }
        let work = xyz.len().saturating_mul(samples);
        if work > MAX_PULSE_STEPS {
            return Err(Kind::Refused.error("too many pTx steps"));
        }
        self.hz_per_volt
            .par_iter()
            .enumerate()
            .map(|(i, maps)| {
                let mot_i = point_motion.map(|pm| &pm[i]).or(motion).filter(|m| !m.is_static());
                let b1 = self
                    .volts
                    .iter()
                    .map(|drive| {
                        let (mut x, mut y) = (0.0, 0.0);
                        for (&v, &map) in drive.iter().zip(maps) {
                            let [u, w] = product(v, map);
                            x += u;
                            y += w;
                        }
                        (x / GAMMA_HZ_PER_T, y / GAMMA_HZ_PER_T)
                    })
                    .collect();
                let rf = Rf { b1, dt: self.dt_s };
                let offset = |j| {
                    let t_mid = self.start_s + (j as f64 + 0.5) * self.dt_s;
                    let raw = mot_i.map_or(xyz[i], |m| m.position(xyz[i], t_mid));
                    let pos = self.nonlinear.as_ref().map_or(raw, |f| f.phi(raw));
                    let shift =
                        self.gradient_t_m.as_ref().map_or(0.0, |g| dot(pos, g[j]) * GAMMA_HZ_PER_T);
                    let eddy = self.b0_eddy_hz.as_ref().map_or(0.0, |e| e[j]);
                    let nl_b0 = self
                        .nonlinear
                        .as_ref()
                        .map_or(0.0, |f| f.static_b0(raw) + f.dynamic_b0_at(raw, t_mid));
                    let mw = match (self.concomitant, &self.gradient_t_m) {
                        (Some(c), Some(g)) => c.freq_hz(g[j], raw),
                        _ => 0.0,
                    };
                    -b0[i] - shift - eddy - nl_b0 - mw
                };
                // Weak pTx signals exposed splitting error even when the
                // absolute magnetisation agreed.
                let parts = tissue.pools.parts(&rf).saturating_mul(2);
                if !rf.b1.iter().all(|(x, y)| x.is_finite() && y.is_finite())
                    || !(0..samples).all(|j| offset(j).is_finite())
                    || parts > MAX_PULSE_STEPS / work
                {
                    return Err(
                        Kind::Refused.error("invalid fields or too many pTx integration steps")
                    );
                }
                let state =
                    mt::pack(&tissue.pools.pulse_with_parts(mt::REST, &rf, 1.0, offset, parts));
                if !finite(&state) {
                    return Err(Kind::Unsettled.error("nonfinite pTx state"));
                }
                Ok(state)
            })
            .collect()
    }
}
