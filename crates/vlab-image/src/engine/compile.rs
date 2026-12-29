use std::{collections::HashMap, f64::consts::TAU};
use vlab_hardware::{
    concomitant::{Concomitant, MaxwellMoments},
    girf::b0_integral_cycles,
};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::sub3;
use vlab_primitives::pulse::Rf;
use vlab_pulseq::echo;
use vlab_pulseq::seq::{Block, RfUse, Sequence};

pub struct CompiledPulse {
    pub rf: Rf,
    pub carrier_hz: f64,
    /// Per-step gradient in Hz/m (`gamma * G`), present iff any gradient is active during RF.
    pub grad_hz_per_m: Option<Vec<Vec3>>,
    /// Per-step zeroth-order B0 eddy current in Hz, if active.
    pub b0_eddy_hz: Option<Vec<f64>>,
    /// Optional per-channel static pTx `RF_SHIMS` weights `[re, im]` for this pulse.
    pub rf_shims: Option<Vec<[f64; 2]>>,
    /// Optional per-channel complex RF waveforms `[ch][sample] = (bx, by)` in tesla
    /// (used for per-channel RFPA compression after `RF_SHIMS` and dynamic pTx).
    pub ptx_channels: Option<Vec<Vec<(f64, f64)>>>,
}

pub enum Event {
    Wait {
        dt: f64,
        moment: Vec3,
        b0_eddy_c: f64,
        maxwell: MaxwellMoments,
        /// Exact symmetric 3x3 diffusion b-matrix increment `(2*pi)^2 * int k(t) k(t)^T dt`
        /// in `[bxx, byy, bzz, bxy, bxz, byz]` order (`s/m^2`) over this wait.
        /// The diffusion during a pulse has waits of zero length of its own, before and after it.
        b_matrix_inc: [f64; 6],
        /// Diffusion b-matrix increment for the longitudinal stimulated-echo store during TM
        /// (`(2*pi)^2 * k_stored * k_stored^T * dt`), applied to `Mz` when `stimulated_echo` is on.
        b_matrix_stored_mz: [f64; 6],
        /// Diffusion b-matrix increment for the recalled stimulated-echo transverse pathway
        /// (`k_ste(t) = k_cur(t) + stored.offset`), applied to `(Mx, My)` when `stimulated_echo` is on.
        b_matrix_ste_xy: [f64; 6],
        /// `None` while waiting for a trigger: no gradient is on.
        block_idx: Option<usize>,
        t_block: f64,
        local_a: f64,
        local_b: f64,
    },
    Pulse {
        pulse_idx: usize,
        /// Original index in `seq.rf` (preserved even when `PulseBook` deduplicates phase-shifted pulses).
        rf_idx: usize,
        /// Original index in `seq.blocks`.
        block_idx: usize,
        t_start: f64,
        /// Cosine and sine of the phase by which this pulse is ahead of the one with `pulse_idx`.
        ahead: Option<[f64; 2]>,
        /// Gradient moments up to and from the centre.
        halves: [Vec3; 2],
    },
    Sample {
        sample_idx: usize,
        block_idx: usize,
        cos_rx: f64,
        sin_rx: f64,
    },
}

pub struct CompiledSeq {
    /// Start of this repetition after that of the first.
    pub start_s: f64,
    pub cycle_s: f64,
    pub events: Vec<Event>,
    /// Deduplicated positive wait durations `dt` referenced by `Wait` events.
    pub unique_dts: Vec<f64>,
    /// Index into `unique_dts` for each `Event` (`usize::MAX` if non-wait or `dt <= 0`).
    pub wait_dt_idx: Vec<usize>,
    pub k_per_m: Vec<Vec3>,
    pub times_s: Vec<f64>,
    pub phase_times_s: Vec<f64>,
    /// Position and phase time of each sample for the stimulated echo; `None` without one.
    pub stimulated: Vec<Option<Encoding>>,
    pub dwell_s: Vec<f64>,
    /// End of every block that was played, if asked for.
    pub block_ends: Vec<BlockEnd>,
    /// How much the encoding between the first two of three pulses without a readout in between
    /// differs from one readout to another, in 1/m. A stimulated echo keeps that encoding, while
    /// `k_per_m` starts again at the last pulse.
    pub stored_k_range: Vec3,
    /// Optional warnings generated during sequence compilation (e.g. Pulseq NAV/SLC/ECO/SET labels).
    pub compile_warnings: Vec<String>,
}

/// The wait that would last longer if a block did.
pub struct BlockEnd {
    /// Index in `events`.
    pub event: usize,
    pub block_idx: usize,
    /// b-matrix per second at the end: transverse, stored along B0, stimulated echo.
    pub b_rates: [[f64; 6]; 3],
}

/// Encoding in 1/m along the three axes and the time over which B0 has turned the signal.
pub type Encoding = [f64; 4];

fn encoding(k: Vec3, phase_time: f64) -> Encoding {
    [k[0], k[1], k[2], phase_time]
}

/// Encoding that a pulse may have stored along B0 and that a later pulse may bring back.
#[derive(Default)]
struct StoredK {
    /// Encoding just after the last pulse that is no refocusing, inversion or saturation pulse.
    from: Option<Encoding>,
    read: bool,
    /// Encoding of the last two intervals between such pulses, `None` with a readout inside.
    intervals: [Option<Encoding>; 2],
    bounds: Option<(Vec3, Vec3)>,
    /// Encoding that lies along B0. Every later pulse brings back a part of it, until two other
    /// pulses have stored a new one.
    held: Option<Encoding>,
    /// What to add to the encoding since the last pulse to get that of its stimulated echo.
    offset: Option<Encoding>,
}

impl StoredK {
    fn pulse(&mut self, before: Encoding, after: Encoding) {
        let encoded = (self.from.filter(|_| !self.read))
            .map(|from| std::array::from_fn(|a| before[a] - from[a]));
        self.intervals = [self.intervals[1], encoded];
        (self.from, self.read) = (Some(after), false);
        if let [Some(stored), Some(_)] = self.intervals {
            self.held = Some(stored);
        }
        // The echo forms where the later encoding undoes the stored one.
        self.offset = self.held.map(|held| std::array::from_fn(|a| -held[a] - after[a]));
    }

    fn refocus(&mut self) {
        for e in [&mut self.from, &mut self.offset].into_iter().flatten() {
            *e = e.map(|v| -v);
        }
    }

    fn readout(&mut self) {
        self.read = true;
        if let [Some(k), Some(_)] = self.intervals {
            let k = [k[0], k[1], k[2]];
            let (low, high) = self.bounds.get_or_insert((k, k));
            for a in 0..3 {
                (low[a], high[a]) = (low[a].min(k[a]), high[a].max(k[a]));
            }
        }
    }

    fn tm_k(&self) -> Option<Vec3> {
        if self.offset.is_none() { self.intervals[1].map(|k| [k[0], k[1], k[2]]) } else { None }
    }
}

/// Pulse, gradients, block with an eddy current and transmit weights.
type PulseKey = (usize, [Option<usize>; 3], Option<usize>, Option<usize>);

/// The distinct pulses of all repetitions.
#[derive(Default)]
pub(super) struct PulseBook {
    pub(super) pulses: Vec<CompiledPulse>,
    known: HashMap<PulseKey, (usize, Option<[f64; 2]>)>,
    /// Pulses with the same gradient, eddy current, start and number of samples.
    alike: HashMap<(PulseKey, u64, usize), Vec<usize>>,
    /// Deduplicated sub-slices of pulses used by simultaneous RF+ADC (SWIFT/ZTE) blocks.
    sliced: HashMap<(usize, u64, u64), usize>,
    /// The distinct weights of the transmit channels.
    shims: Vec<Vec<[f64; 2]>>,
    /// Keep a pulse of its own for every phase.
    every_phase: bool,
    pub(super) rf_compression_ut: Option<f64>,
    pub(super) rf_am_pm_deg: f64,
    pub(super) dynamic_ptx_waves: std::collections::BTreeMap<usize, Vec<Vec<[f64; 2]>>>,
}

impl PulseBook {
    pub(super) fn new(
        every_phase: bool,
        rf_compression_ut: Option<f64>,
        rf_am_pm_deg: f64,
        dynamic_ptx_waves: std::collections::BTreeMap<usize, Vec<Vec<[f64; 2]>>>,
    ) -> Self {
        Self { every_phase, rf_compression_ut, rf_am_pm_deg, dynamic_ptx_waves, ..Self::default() }
    }

    /// Number of the pulse of this block, and the phase by which it is ahead. A constant phase only
    /// turns a pulse about z, so an RF-spoiled train needs one pulse instead of one for each phase.
    fn enter(
        &mut self,
        seq: &Sequence,
        block_idx: usize,
        block: &Block,
    ) -> Result<(usize, Option<[f64; 2]>), Error> {
        let rf_idx = block.rf.expect("pulse block");
        let has_dyn_ptx = self.dynamic_ptx_waves.contains_key(&block_idx);
        let eddy = (seq.b0_offset(block_idx).is_some() || has_dyn_ptx).then_some(block_idx);
        let shim = seq.rf_shims.get(block_idx).and_then(Option::as_ref).map(|weights| {
            self.shims.iter().position(|w| w == weights).unwrap_or_else(|| {
                self.shims.push(weights.clone());
                self.shims.len() - 1
            })
        });
        let key: PulseKey = (rf_idx, block.gradients, eddy, shim);
        if let Some(&found) = self.known.get(&key) {
            return Ok(found);
        }
        let mut new =
            compile_pulse(seq, block_idx, block, self.rf_compression_ut, self.rf_am_pm_deg)?;
        if let Some(dyn_ch) = self.dynamic_ptx_waves.get(&block_idx) {
            let n_steps = new.rf.b1.len();
            let orig_len = seq.rf[rf_idx].rf.b1.len().max(1);
            let parts = (n_steps / orig_len).max(1);
            let sat_t = self.rf_compression_ut.map(|u| u * 1e-6);
            let am_pm_rad = self.rf_am_pm_deg.to_radians();
            let mut ch_waves = Vec::with_capacity(dyn_ch.len());
            for w in dyn_ch {
                let mut wave: Vec<(f64, f64)> = if w.len() == n_steps {
                    w.iter().map(|&[x, y]| (x, y)).collect()
                } else if w.len() == orig_len {
                    w.iter().flat_map(|&[x, y]| std::iter::repeat_n((x, y), parts)).collect()
                } else {
                    return Err(Kind::Usage.error(format!(
                        "dynamic_ptx_waves for block {block_idx} has {} samples, expected {orig_len} or {n_steps}",
                        w.len()
                    )));
                };
                if let Some(sat) = sat_t {
                    for (bx, by) in &mut wave {
                        (*bx, *by) = vlab_hardware::compress_sample_ampm(*bx, *by, sat, am_pm_rad);
                    }
                }
                ch_waves.push(wave);
            }
            new.ptx_channels = Some(ch_waves);
        } else if let Some(seq_ptx) = seq.ptx_rf_waves.get(&rf_idx) {
            let n_steps = new.rf.b1.len();
            let orig_len = seq.rf[rf_idx].rf.b1.len().max(1);
            let parts = (n_steps / orig_len).max(1);
            let sat_t = self.rf_compression_ut.map(|u| u * 1e-6);
            let am_pm_rad = self.rf_am_pm_deg.to_radians();
            let mut ch_waves = Vec::with_capacity(seq_ptx.len());
            for w in seq_ptx {
                let mut wave: Vec<(f64, f64)> = if w.len() == n_steps {
                    w.clone()
                } else if w.len() == orig_len {
                    w.iter().flat_map(|&(x, y)| std::iter::repeat_n((x, y), parts)).collect()
                } else {
                    return Err(Kind::Usage.error(format!(
                        "dynamic pTx RF event {} has {} samples, expected {orig_len} or {n_steps}",
                        rf_idx + 1,
                        w.len()
                    )));
                };
                if let Some(sat) = sat_t {
                    for (bx, by) in &mut wave {
                        (*bx, *by) = vlab_hardware::compress_sample_ampm(*bx, *by, sat, am_pm_rad);
                    }
                }
                ch_waves.push(wave);
            }
            new.ptx_channels = Some(ch_waves);
        }
        let shape = (0, block.gradients, eddy, shim);
        let alike =
            self.alike.entry((shape, seq.rf[rf_idx].delay.to_bits(), new.rf.b1.len())).or_default();
        let found = if self.every_phase {
            None
        } else {
            alike.iter().find_map(|&i| Some((i, Some(phase_between(&self.pulses[i], &new)?))))
        };
        let found = found.unwrap_or_else(|| {
            alike.push(self.pulses.len());
            self.pulses.push(new);
            (self.pulses.len() - 1, None)
        });
        self.known.insert(key, found);
        Ok(found)
    }
}

/// Cosine and sine of the constant phase that turns the samples of `a` into those of `b`, if any.
/// Also handles multi-channel dynamic pTx pulses that share a single global RF spoiling phase
/// across all transmit channels.
fn phase_between(a: &CompiledPulse, b: &CompiledPulse) -> Option<[f64; 2]> {
    if a.rf.dt != b.rf.dt || a.carrier_hz != b.carrier_hz {
        return None;
    }
    match (&a.ptx_channels, &b.ptx_channels) {
        (Some(ca), Some(cb)) => {
            if ca.len() != cb.len() {
                return None;
            }
            let (mut re, mut im, mut power, mut n_total) = (0.0, 0.0, 0.0, 0usize);
            for (wa, wb) in ca.iter().zip(cb) {
                if wa.len() != wb.len() {
                    return None;
                }
                for (p, q) in wa.iter().zip(wb) {
                    re += p.0 * q.0 + p.1 * q.1;
                    im += p.0 * q.1 - p.1 * q.0;
                    power += p.0 * p.0 + p.1 * p.1;
                }
                n_total += wa.len();
            }
            let size = re.hypot(im);
            if size == 0.0 || n_total == 0 {
                return None;
            }
            let (c, s) = (re / size, im / size);
            let limit = 1e-20 * power / n_total as f64;
            let all_match = ca.iter().zip(cb).all(|(wa, wb)| {
                wa.iter().zip(wb).all(|(p, q)| {
                    (c * p.0 - s * p.1 - q.0).powi(2) + (s * p.0 + c * p.1 - q.1).powi(2) <= limit
                })
            });
            all_match.then_some([c, s])
        }
        (None, None) => {
            let (mut re, mut im, mut power) = (0.0, 0.0, 0.0);
            for (p, q) in a.rf.b1.iter().zip(&b.rf.b1) {
                re += p.0 * q.0 + p.1 * q.1;
                im += p.0 * q.1 - p.1 * q.0;
                power += p.0 * p.0 + p.1 * p.1;
            }
            let size = re.hypot(im);
            if size == 0.0 {
                return None;
            }
            let (c, s) = (re / size, im / size);
            let limit = 1e-20 * power / a.rf.b1.len() as f64;
            let same = |(p, q): (&(f64, f64), &(f64, f64))| {
                (c * p.0 - s * p.1 - q.0).powi(2) + (s * p.0 + c * p.1 - q.1).powi(2) <= limit
            };
            a.rf.b1.iter().zip(&b.rf.b1).all(same).then_some([c, s])
        }
        _ => None,
    }
}

/// Turns the transverse part about z.
#[inline]
pub(super) fn turned_z([x, y, z]: Vec3, [c, s]: [f64; 2]) -> Vec3 {
    [c * x - s * y, s * x + c * y, z]
}

fn compress_rf_or_ptx(
    rf: &mut Rf,
    rf_shims: Option<&[[f64; 2]]>,
    sat_ut: Option<f64>,
    am_pm_deg: f64,
) -> Option<Vec<Vec<(f64, f64)>>> {
    let sat_ut = sat_ut?;
    let sat_t = sat_ut * 1e-6;
    let am_pm_rad = am_pm_deg.to_radians();
    if let Some(weights) = rf_shims {
        // Physically each transmit channel has its own RFPA: apply shim weight first,
        // then compress (AM-AM + AM-PM) per channel before summing with S_tx,c(r).
        let per_ch = weights
            .iter()
            .map(|&[wr, wi]| {
                rf.b1
                    .iter()
                    .map(|&(bx, by)| {
                        let ch_x = wr * bx - wi * by;
                        let ch_y = wr * by + wi * bx;
                        vlab_hardware::compress_sample_ampm(ch_x, ch_y, sat_t, am_pm_rad)
                    })
                    .collect()
            })
            .collect();
        Some(per_ch)
    } else {
        for (bx, by) in &mut rf.b1 {
            (*bx, *by) = vlab_hardware::compress_sample_ampm(*bx, *by, sat_t, am_pm_rad);
        }
        None
    }
}

/// Exact Stejskal-Tanner / arbitrary piecewise-linear symmetric 3x3 diffusion b-matrix increment
/// `(2*pi)^2 * int_{a}^{b} k(t) k(t)^T dt` in `[xx, yy, zz, xy, xz, yz]` order (`s/m^2`),
/// using 3-point Gauss-Legendre quadrature between gradient waveform breakpoints
/// (exact for degree-4 polynomials `k_p(t) k_q(t)`).
fn diffusion_b_matrix_increment(
    seq: &Sequence,
    block: &Block,
    a: f64,
    b: f64,
    k_start: Vec3,
    gamma_ratio: f64,
) -> [f64; 6] {
    if b <= a {
        return [0.0; 6];
    }
    let mut knots = vec![a, b];
    for g_idx in block.gradients.iter().flatten() {
        for &(t, _) in &seq.gradients[*g_idx] {
            if t > a + 1e-15 && t < b - 1e-15 {
                knots.push(t);
            }
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-15);

    const GL3_X: [f64; 3] = [0.112_701_665_379_258_31, 0.5, 0.887_298_334_620_741_7];
    const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
    let mut k_seg = k_start;
    let mut integral = [0.0_f64; 6];
    for win in knots.windows(2) {
        let (u0, u1) = (win[0], win[1]);
        let h = u1 - u0;
        if h <= 0.0 {
            continue;
        }
        let mut seg = [0.0_f64; 6];
        for (&xi, &wi) in GL3_X.iter().zip(&GL3_W) {
            let t = u0 + xi * h;
            let dm = echo::moments(seq, block, u0, t);
            let k = [
                k_seg[0] + dm[0] * gamma_ratio,
                k_seg[1] + dm[1] * gamma_ratio,
                k_seg[2] + dm[2] * gamma_ratio,
            ];
            seg[0] += wi * k[0] * k[0];
            seg[1] += wi * k[1] * k[1];
            seg[2] += wi * k[2] * k[2];
            seg[3] += wi * k[0] * k[1];
            seg[4] += wi * k[0] * k[2];
            seg[5] += wi * k[1] * k[2];
        }
        for i in 0..6 {
            integral[i] += h * seg[i];
        }
        let dm_full = echo::moments(seq, block, u0, u1);
        for ax in 0..3 {
            k_seg[ax] += dm_full[ax] * gamma_ratio;
        }
    }
    let s = TAU * TAU;
    integral.map(|v| v * s)
}

#[inline]
fn b_matrix_const(k: Vec3, dt: f64) -> [f64; 6] {
    let s = TAU * TAU * dt;
    [
        s * k[0] * k[0],
        s * k[1] * k[1],
        s * k[2] * k[2],
        s * k[0] * k[1],
        s * k[0] * k[2],
        s * k[1] * k[2],
    ]
}

#[inline]
pub fn tensor_b_contraction(d: [f64; 6], b: [f64; 6]) -> f64 {
    d[0] * b[0] + d[1] * b[1] + d[2] * b[2] + 2.0 * (d[3] * b[3] + d[4] * b[4] + d[5] * b[5])
}

fn compile_pulse(
    seq: &Sequence,
    block_idx: usize,
    block: &Block,
    rf_compression_ut: Option<f64>,
    rf_am_pm_deg: f64,
) -> Result<CompiledPulse, Error> {
    let rf_idx = block.rf.expect("pulse block");
    let event = &seq.rf[rf_idx];
    let carrier_hz = if event.is_carrier_block() { event.freq } else { 0.0 };
    let rf_shims = seq.rf_shims.get(block_idx).and_then(|s| s.clone());
    let has_grad = block.gradients.iter().any(Option::is_some);
    let b0_wave = seq.b0_offset(block_idx);
    if !has_grad && b0_wave.is_none() {
        let mut rf = event.rf.clone();
        let ptx_channels =
            compress_rf_or_ptx(&mut rf, rf_shims.as_deref(), rf_compression_ut, rf_am_pm_deg);
        return Ok(CompiledPulse {
            rf,
            carrier_hz,
            grad_hz_per_m: None,
            b0_eddy_hz: None,
            rf_shims,
            ptx_channels,
        });
    }
    let raster = seq
        .definitions
        .get("GradientRasterTime")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(10e-6);
    let raster_parts = ((event.rf.dt / raster - 1e-10).ceil() as usize).max(1);
    let carrier_parts = if carrier_hz != 0.0 {
        let req = (event.rf.dt * carrier_hz.abs() * 64.0).ceil();
        if !req.is_finite() || req > 1_000_000.0 {
            return Err(Kind::Refused.error(
                "off-resonance CW pulse with simultaneous gradient or B0 eddy requires too many steps",
            ));
        }
        (req as usize).max(1)
    } else {
        1
    };
    let parts = raster_parts.max(carrier_parts);
    let steps = event.rf.b1.len().saturating_mul(parts);
    if steps > 1_000_000 {
        return Err(Kind::Refused.error("too many gradient steps during an RF pulse"));
    }
    let dt = event.rf.dt / parts as f64;
    let b1: Vec<(f64, f64)> = if carrier_hz != 0.0 {
        event
            .rf
            .b1
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(i, (bx, by))| {
                let t0 = i as f64 * event.rf.dt;
                (0..parts).map(move |p| {
                    let t_mid = t0 + (p as f64 + 0.5) * dt;
                    let (s, c) = (TAU * carrier_hz * t_mid).sin_cos();
                    (c * bx - s * by, s * bx + c * by)
                })
            })
            .collect()
    } else {
        event.rf.b1.iter().copied().flat_map(|s| std::iter::repeat_n(s, parts)).collect()
    };
    let mut rf = Rf { dt, b1 };
    let ptx_channels =
        compress_rf_or_ptx(&mut rf, rf_shims.as_deref(), rf_compression_ut, rf_am_pm_deg);
    let grad_hz_per_m = has_grad.then(|| {
        (0..steps)
            .map(|j| {
                let a = (event.delay + j as f64 * dt).clamp(0.0, block.duration);
                let b = (a + dt).min(block.duration);
                if b > a { echo::moments(seq, block, a, b).map(|m| m / (b - a)) } else { [0.0; 3] }
            })
            .collect()
    });
    let b0_eddy_hz = b0_wave.and_then(|w| {
        let vals: Vec<f64> = (0..steps)
            .map(|j| {
                let a = (event.delay + j as f64 * dt).clamp(0.0, block.duration);
                let b = (a + dt).min(block.duration);
                if b > a { b0_integral_cycles(w, a, b) / (b - a) } else { 0.0 }
            })
            .collect();
        vals.iter().any(|v| v.abs() > 1e-12).then_some(vals)
    });
    Ok(CompiledPulse { rf, carrier_hz: 0.0, grad_hz_per_m, b0_eddy_hz, rf_shims, ptx_channels })
}

/// Extract an exact time sub-slice `[t0, t1]` (in seconds relative to pulse start) of a
/// [`CompiledPulse`], used for simultaneous RF + ADC (SWIFT/ZTE) blocks where ADC samples fall
/// inside an RF waveform.
fn slice_compiled_pulse(p: &CompiledPulse, t0: f64, t1: f64) -> CompiledPulse {
    let dt = p.rf.dt;
    let n = p.rf.b1.len();
    let dur = t1 - t0;
    debug_assert!(dur > 0.0 && n > 0 && dt > 0.0);
    let f0 = t0 / dt;
    let f1 = t1 / dt;
    let j0 = f0.round() as usize;
    let j1 = f1.round() as usize;
    let aligned =
        (f0 - j0 as f64).abs() <= 1e-9 && (f1 - j1 as f64).abs() <= 1e-9 && j0 < j1 && j1 <= n;
    let (sub_dt, b1, grad_hz_per_m, b0_eddy_hz, ptx_channels) = if aligned {
        (
            dt,
            p.rf.b1[j0..j1].to_vec(),
            p.grad_hz_per_m.as_ref().map(|g| g[j0..j1].to_vec()),
            p.b0_eddy_hz.as_ref().map(|e| e[j0..j1].to_vec()),
            p.ptx_channels.as_ref().map(|chs| chs.iter().map(|w| w[j0..j1].to_vec()).collect()),
        )
    } else {
        let steps = ((dur / dt).ceil() as usize).max(1);
        let sub_dt = dur / steps as f64;
        let sample_idx = |s: usize| -> usize {
            let t_mid = t0 + (s as f64 + 0.5) * sub_dt;
            ((t_mid / dt).floor() as isize).clamp(0, n as isize - 1) as usize
        };
        let b1 = (0..steps).map(|s| p.rf.b1[sample_idx(s)]).collect();
        let grad_hz_per_m =
            p.grad_hz_per_m.as_ref().map(|g| (0..steps).map(|s| g[sample_idx(s)]).collect());
        let b0_eddy_hz =
            p.b0_eddy_hz.as_ref().map(|e| (0..steps).map(|s| e[sample_idx(s)]).collect());
        let ptx_channels = p.ptx_channels.as_ref().map(|chs| {
            chs.iter().map(|w| (0..steps).map(|s| w[sample_idx(s)]).collect()).collect()
        });
        (sub_dt, b1, grad_hz_per_m, b0_eddy_hz, ptx_channels)
    };
    CompiledPulse {
        rf: Rf { dt: sub_dt, b1 },
        carrier_hz: p.carrier_hz,
        grad_hz_per_m,
        b0_eddy_hz,
        rf_shims: p.rf_shims.clone(),
        ptx_channels,
    }
}

#[derive(Clone, Copy)]
pub(super) struct CompileOpts {
    pub(super) use_concomitant: bool,
    pub(super) gamma_ratio: f64,
    pub(super) trigger_period_s: Option<f64>,
    pub(super) track_diffusion: bool,
    pub(super) label_filter: Option<crate::LabelFilter>,
    /// Which blocks with a Pulseq `ONCE` label this repetition plays.
    pub(super) turn: Turn,
    /// End every block with a wait, of zero length if need be, for the derivative with respect to
    /// the duration of the block.
    pub(super) mark_block_ends: bool,
}

/// Place of a repetition in the scan: `ONCE = 1` is for the first and `ONCE = 2` for the last.
#[derive(Clone, Copy, Default)]
pub(super) struct Turn {
    pub(super) first: bool,
    pub(super) last: bool,
}

impl Turn {
    pub(super) fn plays(self, once: i32) -> bool {
        match once {
            1 => self.first,
            2 => self.last,
            _ => true,
        }
    }
}

/// b-matrix increments of one interval, in the order of the fields of [`Event::Wait`].
#[derive(Clone, Copy, Default)]
struct Diffusion {
    transverse: [f64; 6],
    stored: [f64; 6],
    stimulated: [f64; 6],
}

/// The tape under construction, with the encoding since the last excitation (reset on excitation,
/// negated on refocusing, as in the k-space coordinates for reconstruction).
struct Tape<'a> {
    seq: &'a Sequence,
    opts: CompileOpts,
    /// Start of the current block in this repetition.
    start: f64,
    events: Vec<Event>,
    k: Vec3,
    phase_time: f64,
    stored: StoredK,
    k_per_m: Vec<Vec3>,
    times_s: Vec<f64>,
    phase_times_s: Vec<f64>,
    stimulated: Vec<Option<Encoding>>,
    dwell_s: Vec<f64>,
    block_ends: Vec<BlockEnd>,
}

impl Tape<'_> {
    fn moments(&self, block: &Block, a: f64, b: f64) -> Vec3 {
        echo::moments(self.seq, block, a, b).map(|m| m * self.opts.gamma_ratio)
    }

    /// Diffusion weighting from `a` to `b` in a block, or without a gradient while no block plays.
    fn diffusion(&self, block: Option<&Block>, a: f64, b: f64) -> Diffusion {
        if !self.opts.track_diffusion || b <= a {
            return Diffusion::default();
        }
        let from = |k: Vec3| match block {
            Some(block) => {
                diffusion_b_matrix_increment(self.seq, block, a, b, k, self.opts.gamma_ratio)
            }
            None => b_matrix_const(k, b - a),
        };
        let transverse = from(self.k);
        let (stored, stimulated) = match (self.stored.tm_k(), self.stored.offset) {
            (Some(k_tm), None) => (b_matrix_const(k_tm, b - a), transverse),
            (_, Some(o)) => ([0.0; 6], from(std::array::from_fn(|ax| self.k[ax] + o[ax]))),
            _ => ([0.0; 6], transverse),
        };
        Diffusion { transverse, stored, stimulated }
    }

    /// Let `[a, b]` pass in a block (`None` while waiting for a trigger).
    fn wait(
        &mut self,
        block: Option<(usize, &Block)>,
        [a, b]: [f64; 2],
        moment: Vec3,
        b0_eddy_c: f64,
        maxwell: MaxwellMoments,
    ) {
        let dt = (b - a).max(0.0);
        let d = self.diffusion(block.map(|(_, block)| block), a, b);
        self.add_k(moment);
        if dt > 0.0 || moment.iter().any(|&v| v != 0.0) {
            self.events.push(Event::Wait {
                dt,
                moment,
                b0_eddy_c,
                maxwell,
                b_matrix_inc: d.transverse,
                b_matrix_stored_mz: d.stored,
                b_matrix_ste_xy: d.stimulated,
                block_idx: block.map(|(i, _)| i),
                t_block: self.start,
                local_a: a,
                local_b: b,
            });
        }
        self.phase_time += dt;
    }

    fn add_k(&mut self, moment: Vec3) {
        for (k, m) in self.k.iter_mut().zip(moment) {
            *k += m;
        }
    }

    /// The diffusion during a part of a pulse. No time passes: the pulse itself takes care of the
    /// relaxation and the precession. Encoding changes at the centre of a pulse, so the part before
    /// it comes before the pulse and the part after it follows.
    fn diffusion_in_pulse(&mut self, block: &Block, [a, b]: [f64; 2], at: f64) {
        if !self.opts.track_diffusion {
            return;
        }
        let d = self.diffusion(Some(block), a, b);
        self.events.push(Event::Wait {
            dt: 0.0,
            moment: [0.0; 3],
            b0_eddy_c: 0.0,
            maxwell: MaxwellMoments::default(),
            b_matrix_inc: d.transverse,
            b_matrix_stored_mz: d.stored,
            b_matrix_ste_xy: d.stimulated,
            block_idx: None,
            t_block: self.start,
            local_a: at,
            local_b: at,
        });
    }

    /// What a pulse does to the encoding at its centre.
    fn centre_of_pulse(&mut self, use_: RfUse) -> Result<(), Error> {
        let here = encoding(self.k, self.phase_time);
        match use_ {
            RfUse::Excitation => {
                self.stored.pulse(here, [0.0; 4]);
                (self.k, self.phase_time) = ([0.0; 3], 0.0);
            }
            RfUse::Refocusing => {
                (self.k, self.phase_time) = (self.k.map(|v| -v), -self.phase_time);
                self.stored.refocus();
            }
            RfUse::Preparation => self.stored.pulse(here, here),
            RfUse::Inversion | RfUse::Saturation => {}
            RfUse::Other | RfUse::Undefined => {
                return Err(Kind::Refused.error(
                    "the file does not say what a pulse is for; k-space needs Pulseq 1.5 with a use for every pulse",
                ));
            }
        }
        Ok(())
    }

    /// Play a pulse, or a slice of one, from `a` to `b`. `centre` is the time of its centre if that
    /// lies in this slice, with the time that passes before and after it.
    fn pulse(
        &mut self,
        (block_idx, block): (usize, &Block),
        [a, b]: [f64; 2],
        centre: Option<(f64, [f64; 2])>,
        (pulse_idx, ahead): (usize, Option<[f64; 2]>),
        use_: RfUse,
    ) -> Result<(), Error> {
        let (middle, [ahead_s, rest_s]) = centre.unwrap_or((b, [b - a, 0.0]));
        let before = self.moments(block, a, middle);
        self.diffusion_in_pulse(block, [a, middle], a);
        self.add_k(before);
        self.phase_time += ahead_s;
        let after = if centre.is_some() {
            self.centre_of_pulse(use_)?;
            self.moments(block, middle, b)
        } else {
            [0.0; 3]
        };
        self.events.push(Event::Pulse {
            pulse_idx,
            rf_idx: block.rf.expect("pulse block"),
            block_idx,
            t_start: self.start + a,
            ahead,
            halves: [before, after],
        });
        if centre.is_some() {
            self.diffusion_in_pulse(block, [middle, b], b);
            self.add_k(after);
            self.phase_time += rest_s;
        }
        Ok(())
    }

    /// Record sample `k` of an ADC event at `time` in the block.
    fn sample(&mut self, block_idx: usize, adc_idx: usize, k: usize, time: f64) {
        let (sin_rx, cos_rx) = self.seq.adc_sample_phase(adc_idx, k, time).sin_cos();
        let sample_idx = self.times_s.len();
        self.events.push(Event::Sample { sample_idx, block_idx, cos_rx, sin_rx });
        self.k_per_m.push(self.k);
        self.dwell_s.push(self.seq.adc[adc_idx].dwell);
        self.times_s.push(self.start + time);
        self.phase_times_s.push(self.phase_time);
        let here = encoding(self.k, self.phase_time);
        self.stimulated.push(self.stored.offset.map(|o| std::array::from_fn(|a| here[a] + o[a])));
    }

    /// Remember how fast diffusion would go on if the block lasted longer.
    fn end_block(&mut self, block_idx: usize, block: &Block) {
        if !self.opts.mark_block_ends {
            return;
        }
        let ends_with_wait = matches!(
            self.events.last(),
            Some(Event::Wait { dt, block_idx: Some(i), local_b, .. })
                if *dt > 0.0 && *i == block_idx && *local_b == block.duration
        );
        if !ends_with_wait {
            self.events.push(Event::Wait {
                dt: 0.0,
                moment: [0.0; 3],
                b0_eddy_c: 0.0,
                maxwell: MaxwellMoments::default(),
                b_matrix_inc: [0.0; 6],
                b_matrix_stored_mz: [0.0; 6],
                b_matrix_ste_xy: [0.0; 6],
                block_idx: Some(block_idx),
                t_block: self.start,
                local_a: block.duration,
                local_b: block.duration,
            });
        }
        let d = self.diffusion(None, 0.0, 1.0);
        self.block_ends.push(BlockEnd {
            event: self.events.len() - 1,
            block_idx,
            b_rates: [d.transverse, d.stored, d.stimulated],
        });
    }
}

/// Counts of samples left out by their label, and the images that the others belong to.
#[derive(Default)]
struct Labels {
    groups: Vec<(i32, i32, i32)>,
    excluded_nav: usize,
    excluded_noise: usize,
}

impl Labels {
    /// Whether this readout counts for the image.
    fn admit(
        &mut self,
        label: Option<&vlab_pulseq::seq::BlockLabels>,
        filter: Option<crate::LabelFilter>,
        samples: usize,
    ) -> bool {
        let Some(l) = label else { return true };
        let filter = filter.unwrap_or_default();
        if l.nav && !filter.include_nav {
            self.excluded_nav += samples;
        }
        if l.noise && !filter.include_noise {
            self.excluded_noise += samples;
        }
        let admitted = filter.accepts(l);
        let group = (l.slc, l.eco, l.set);
        if admitted && !self.groups.contains(&group) {
            self.groups.push(group);
        }
        admitted
    }

    fn warnings(&self, filtered: bool) -> Vec<String> {
        let mut out = Vec::new();
        if self.excluded_nav > 0 {
            out.push(format!(
                "excluded {} Pulseq NAV navigator ADC samples from image reconstruction",
                self.excluded_nav
            ));
        }
        if self.excluded_noise > 0 {
            out.push(format!(
                "excluded {} Pulseq NOISE ADC samples from image reconstruction",
                self.excluded_noise
            ));
        }
        if self.groups.len() > 1 && !filtered {
            out.push(format!(
                "sequence combines {} distinct Pulseq (SLC, ECO, SET) groups into one k-space; \
                 set label_filter to reconstruct one slice/echo/contrast at a time",
                self.groups.len()
            ));
        }
        out
    }
}

/// One repetition that begins `cycle_start_s` after the first; all times count from its own start.
pub(super) fn compile_sequence(
    seq: &Sequence,
    opts: CompileOpts,
    cycle_start_s: f64,
    book: &mut PulseBook,
) -> Result<CompiledSeq, Error> {
    let mut labels = Labels::default();
    let mut tape = Tape {
        seq,
        opts,
        start: 0.0,
        events: Vec::new(),
        k: [0.0; 3],
        phase_time: 0.0,
        stored: StoredK::default(),
        k_per_m: Vec::new(),
        times_s: Vec::new(),
        phase_times_s: Vec::new(),
        stimulated: Vec::new(),
        dwell_s: Vec::new(),
        block_ends: Vec::new(),
    };

    for (bi, block) in seq.blocks.iter().enumerate() {
        let lbl = seq.block_labels.get(bi);
        if lbl.is_some_and(|l| !opts.turn.plays(l.once)) {
            continue;
        }
        // Optional physiological trigger gating via Pulseq `TRIGGERS` extension: wait until
        // the next `k * trigger_period_s + trigger.delay_s` before executing this block.
        if let Some(period) = opts.trigger_period_s
            && let Some(Some(tr)) = seq.triggers.get(bi)
        {
            // Summed block durations may lie a rounding error past the trigger they end on.
            let now = cycle_start_s + tape.start;
            let target = (now / period - 1e-9).ceil() * period + tr.delay_s;
            let wait_dt = (target - now).max(0.0);
            if wait_dt > 1e-12 {
                tape.wait(None, [0.0, wait_dt], [0.0; 3], 0.0, MaxwellMoments::default());
                tape.start += wait_dt;
            }
        }
        let b0_wave = seq.b0_offset(bi);
        let eddy = |a: f64, b: f64| b0_wave.map_or(0.0, |w| b0_integral_cycles(w, a, b));
        let mut mw_integ = opts
            .use_concomitant
            .then(|| Concomitant::block_integrator(seq, block, MaxwellMoments::default()));
        let mut prev_mw = MaxwellMoments::default();
        let mut take_mw = |target: f64| -> MaxwellMoments {
            let Some(integ) = mw_integ.as_mut() else {
                return MaxwellMoments::default();
            };
            let next = integ.advance_to(target);
            let delta = MaxwellMoments {
                xx: next.xx - prev_mw.xx,
                yy: next.yy - prev_mw.yy,
                zz: next.zz - prev_mw.zz,
                xy: next.xy - prev_mw.xy,
                xz: next.xz - prev_mw.xz,
                yz: next.yz - prev_mw.yz,
            };
            prev_mw = next;
            delta
        };
        let here = (bi, block);
        let mut at = 0.0;

        // The samples that count and those that do not; both take their time.
        let adc = block.adc.map(|i| (i, echo::samples(seq, block, &seq.adc[i], 0.0)));
        let mut admit = |stored: &mut StoredK| {
            let samples = seq.adc[block.adc.expect("readout block")].samples;
            let admitted = labels.admit(lbl, opts.label_filter, samples);
            stored.readout();
            admitted
        };

        // Whether the readout begins before the pulse ends: either before the pulse or during it,
        // as in SWIFT and ZTE.
        let overlap = match (block.rf, block.adc) {
            (Some(rf), Some(adc)) => {
                let ev = &seq.rf[rf];
                seq.adc[adc].delay < ev.delay + ev.rf.duration() - 1e-12
            }
            _ => false,
        };
        if overlap {
            let event = &seq.rf[block.rf.expect("checked")];
            let (adc_idx, samples) = adc.expect("checked");
            let (base_pulse_idx, ahead) = book.enter(seq, bi, block)?;
            let rf_a = event.delay;
            let rf_b = event.delay + book.pulses[base_pulse_idx].rf.duration();
            let centre = rf_a + event.center_time();
            let record = admit(&mut tape.stored);
            let mut before = [0.0; 3];
            // Up to `target`, with the moment as the difference of two sums from the block start.
            let mut pass = |tape: &mut Tape, at: &mut f64, before: &mut Vec3, target: f64| {
                let moment = tape.moments(block, 0.0, target);
                let (b0_c, mw) = (eddy(*at, target), take_mw(target));
                tape.wait(Some(here), [*at, target], sub3(moment, *before), b0_c, mw);
                (*at, *before) = (target, moment);
            };
            let mut next = 0usize;
            // 1. Samples before the pulse, and the rest of the time up to it.
            while next < samples.len() && samples[next].0 <= rf_a + 1e-12 {
                let time = samples[next].0;
                pass(&mut tape, &mut at, &mut before, time);
                if record {
                    tape.sample(bi, adc_idx, next, time);
                }
                next += 1;
            }
            if rf_a > at + 1e-12 {
                pass(&mut tape, &mut at, &mut before, rf_a);
            }
            // 2. The pulse, cut at every sample.
            let mut centre_passed = false;
            while at < rf_b - 1e-12 {
                let sample = samples.get(next).map(|s| s.0).filter(|&t| t <= rf_b + 1e-12);
                let target = sample.map_or(rf_b, |t| t.min(rf_b));
                if target > at + 1e-12 {
                    let key = (
                        base_pulse_idx,
                        ((at - rf_a) * 1e9).round() as u64,
                        ((target - rf_a) * 1e9).round() as u64,
                    );
                    let cut = match book.sliced.get(&key) {
                        Some(&cached) => cached,
                        None => {
                            let whole = &book.pulses[base_pulse_idx];
                            let part = slice_compiled_pulse(whole, at - rf_a, target - rf_a);
                            book.pulses.push(part);
                            book.sliced.insert(key, book.pulses.len() - 1);
                            book.pulses.len() - 1
                        }
                    };
                    let inside = !centre_passed && centre >= at - 1e-12 && centre <= target + 1e-12;
                    centre_passed |= inside;
                    let lapse = [(centre - at).max(0.0), (target - centre).max(0.0)];
                    let centre = inside.then_some((centre, lapse));
                    tape.pulse(here, [at, target], centre, (cut, ahead), event.use_)?;
                    at = target;
                    before = tape.moments(block, 0.0, at);
                }
                if let Some(time) = sample {
                    if record {
                        tape.sample(bi, adc_idx, next, time);
                    }
                    next += 1;
                }
            }
            if !centre_passed {
                tape.centre_of_pulse(event.use_)?;
            }
            // 3. Samples after the pulse. The pulse has played its own Maxwell terms.
            let _ = take_mw(at);
            for (k, &(time, _)) in samples.iter().enumerate().skip(next) {
                let moment = tape.moments(block, 0.0, time);
                let (b0_c, mw) = (eddy(at, time), take_mw(time));
                tape.wait(Some(here), [at, time], sub3(moment, before), b0_c, mw);
                (at, before) = (time, moment);
                if record {
                    tape.sample(bi, adc_idx, k, time);
                }
            }
        } else {
            if let Some(rf_idx) = block.rf {
                let event = &seq.rf[rf_idx];
                let entry = book.enter(seq, bi, block)?;
                if event.delay > 0.0 {
                    let m = tape.moments(block, 0.0, event.delay);
                    let (b0_c, mw) = (eddy(0.0, event.delay), take_mw(event.delay));
                    tape.wait(Some(here), [0.0, event.delay], m, b0_c, mw);
                }
                let (dur, centre) = (book.pulses[entry.0].rf.duration(), event.center_time());
                at = event.delay + dur;
                let centre = (event.delay + centre, [centre, dur - centre]);
                tape.pulse(here, [event.delay, at], Some(centre), entry, event.use_)?;
                let _ = take_mw(at);
            }
            if let Some((adc_idx, samples)) = adc {
                let record = admit(&mut tape.stored);
                let mut before = tape.moments(block, 0.0, at);
                for (k, (time, raw_moment)) in samples.into_iter().enumerate() {
                    let moment = raw_moment.map(|m| m * opts.gamma_ratio);
                    let (b0_c, mw) = (eddy(at, time), take_mw(time));
                    tape.wait(Some(here), [at, time], sub3(moment, before), b0_c, mw);
                    if record {
                        tape.sample(bi, adc_idx, k, time);
                    }
                    (at, before) = (time, moment);
                }
            }
        }

        if block.duration > at {
            let m = tape.moments(block, at, block.duration);
            let (b0_c, mw) = (eddy(at, block.duration), take_mw(block.duration));
            tape.wait(Some(here), [at, block.duration], m, b0_c, mw);
        }
        tape.end_block(bi, block);
        tape.start += block.duration;
    }

    // Only the last repetition is recorded; an earlier one may do without a readout.
    if opts.turn.last && tape.times_s.is_empty() {
        return Err(Kind::Refused.error("the sequence contains no ADC samples"));
    }
    // Deduplicate positive Wait durations so per-tissue exp(-dt/T1), exp(-dt/T2) are hoisted once.
    let mut unique_dts: Vec<f64> = Vec::new();
    let mut dt_map: HashMap<u64, usize> = HashMap::new();
    let mut index_of = |dt: f64| {
        *dt_map.entry(dt.to_bits()).or_insert_with(|| {
            unique_dts.push(dt);
            unique_dts.len() - 1
        })
    };
    let mut wait_dt_idx: Vec<usize> = (tape.events.iter())
        .map(|ev| match *ev {
            Event::Wait { dt, .. } if dt > 0.0 => index_of(dt),
            _ => usize::MAX,
        })
        .collect();
    // The derivative with respect to a duration needs the relaxation of a wait of zero length too.
    for end in &tape.block_ends {
        if let Event::Wait { dt, .. } = tape.events[end.event] {
            wait_dt_idx[end.event] = index_of(dt);
        }
    }
    Ok(CompiledSeq {
        start_s: cycle_start_s,
        cycle_s: tape.start,
        events: tape.events,
        unique_dts,
        wait_dt_idx,
        k_per_m: tape.k_per_m,
        times_s: tape.times_s,
        phase_times_s: tape.phase_times_s,
        stimulated: tape.stimulated,
        dwell_s: tape.dwell_s,
        block_ends: tape.block_ends,
        stored_k_range: tape.stored.bounds.map_or([0.0; 3], |(low, high)| sub3(high, low)),
        compile_warnings: labels.warnings(opts.label_filter.is_some()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImagePhantom, ImageSettings, ReconMethod, simulate_image};
    use vlab_primitives::tissue::Tissue;
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse, Sequence};

    #[test]
    fn carrier_cw_block_pulse_with_simultaneous_gradient_matches_explicit_modulation() {
        // 1 ms CW pulse at +500 Hz under a constant z-gradient: compare single-sample carrier
        // block (`is_carrier_block() == true`) against explicitly modulated 200-sample pulse.
        let dur = 1e-3;
        let freq_hz = 500.0;
        let b1_t = 0.25 / (vlab_primitives::GAMMA_HZ_PER_T * dur); // 90 deg on resonance
        let make_seq = |carrier_block: bool| {
            let rf = if carrier_block {
                Rf { dt: dur, b1: vec![(b1_t, 0.0)] }
            } else {
                let n = 200usize;
                let dt = dur / n as f64;
                let b1 = (0..n)
                    .map(|j| {
                        let (s, c) = (TAU * freq_hz * (j as f64 + 0.5) * dt).sin_cos();
                        (c * b1_t, s * b1_t)
                    })
                    .collect();
                Rf { dt, b1 }
            };
            let mut defs = std::collections::BTreeMap::new();
            defs.insert("GradientRasterTime".into(), "5e-6".into());
            defs.insert("VoxelSize".into(), "0.002 0.002 0.002".into());
            Sequence {
                definitions: defs,
                rf: vec![RfEvent {
                    delay: 0.0,
                    rf,
                    center: Some(0.5 * dur),
                    freq: freq_hz,
                    use_: RfUse::Excitation,
                }],
                gradients: vec![vec![(0.0, 2e-3), (dur, 2e-3)]],
                adc: vec![Adc { delay: 0.0, samples: 1, dwell: 1e-5, freq: 0.0, phase: 0.0 }],
                blocks: vec![
                    Block {
                        duration: dur,
                        rf: Some(0),
                        gradients: [None, None, Some(0)],
                        adc: None,
                    },
                    Block { duration: 1e-4, rf: None, gradients: [None, None, None], adc: Some(0) },
                ],
                ..Sequence::default()
            }
        };

        let seq_carrier = make_seq(true);
        assert!(seq_carrier.rf[0].is_carrier_block());
        let seq_explicit = make_seq(false);
        assert!(!seq_explicit.rf[0].is_carrier_block());

        let ph = ImagePhantom {
            dims: [1, 1, 3],
            fov_m: [0.002, 0.002, 0.015],
            tissues: vec![Tissue::water(1.0, 1.0, 0.08, 0.08)],
            m0: vec![1.0; 3],
            tissue_idx: vec![0; 3],
            ..ImagePhantom::default()
        };
        let set = ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            include_kspace: true,
            ..ImageSettings::default()
        };
        let r_carrier = simulate_image(&seq_carrier, &ph, &set).unwrap();
        let r_explicit = simulate_image(&seq_explicit, &ph, &set).unwrap();
        let k_c = r_carrier.kspace.unwrap()[0][0];
        let k_e = r_explicit.kspace.unwrap()[0][0];
        let diff = (k_c[0] - k_e[0]).hypot(k_c[1] - k_e[1]);
        assert!(
            diff < 1e-5,
            "carrier vs explicit CW+gradient diff={diff:.3e} ({k_c:?} vs {k_e:?})"
        );
    }
}
