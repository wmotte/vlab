//! Design screening of a sequence against its design limits.
//!
//! This module depends on the file and on fixed limits only, never on a score or a simulation.
//! It has three outcomes and none of them means that a sequence may be used on a person.
//! The file is treated as one cycle that repeats without end, so a window may cross the
//! boundary between two repetitions.

#![forbid(unsafe_code)]

use vlab_hardware as hardware;
use vlab_primitives::{Nucleus, error, window};
use vlab_pulseq::seq;

use crate::{
    error::Error,
    hardware::{concomitant::ConcomitantReport, pns::PnsReport, vop::PtxSarReport},
    seq::{Sequence, Waveform},
    window::RunningTotal,
};
use serde::{Deserialize, Serialize};

pub mod acoustic;
mod hardware_checks;
pub mod local;
pub mod nerves;
use hardware_checks::check_tr_dead_times;
pub use hardware_checks::{check_hardware, extend, extend_with_ref};

/// Version of the limits and the method; change it whenever either changes.
pub const MODULE_VERSION: &str = "1.1.0";
/// Separate version for the optional, stricter virtual E2 design envelope.
pub const JOINT_MODULE_VERSION: &str = "1.1.0+joint.1";
/// Version of the additions for a gradient system, a field model, nerve stimulation, VOPs or
/// Maxwell fields. Without any, the limits, the method and the outcome are those of
/// `MODULE_VERSION`.
pub const EXTENDED_MODULE_VERSION: &str = "1.3.0";

pub use vlab_hardware::limits::{
    IEC_LOCAL_10G_LIMIT, JUMP_T_PER_M, MAX_GRADIENT, MAX_SLEW, ROUNDING, SAR_WINDOWS,
};

/// Peak B1+ in tesla.
pub const MAX_B1_PEAK: f64 = 20e-6;
/// Strictest published conversion from B1+rms squared to head SAR, in W/kg per uT^2.
pub const STRICTEST_SAR_FACTOR: f64 = 2.5;
/// Field in tesla of the coil behind `STRICTEST_SAR_FACTOR`.
const STRICTEST_SAR_FIELD_T: f64 = 7.0;
/// Below this field in tesla a coil may state a lower factor than `STRICTEST_SAR_FACTOR`.
const LOWER_FIELD_T: f64 = 5.0;

/// Lowest head SAR factor that this screening believes at a field, in W/kg per uT^2. Below 5 T the
/// strictest factor at 7 T goes down with B0^2, the quasistatic law for a fixed B1+ (SAR ~ f^2).
/// No measured value for a lower field stands behind it, so a smaller factor is not assessed.
fn lowest_sar_factor(field_t: Option<f64>) -> f64 {
    match field_t {
        Some(f) if f.is_finite() && f > 0.0 && f < LOWER_FIELD_T => {
            STRICTEST_SAR_FACTOR * (f / STRICTEST_SAR_FIELD_T).powi(2)
        }
        _ => STRICTEST_SAR_FACTOR,
    }
}

/// (window in s, design limit of local 10g SAR in W/kg: 10 / 1.4 = 7.1 W/kg over 6 min, 2x over 10 s).
pub const LOCAL_SAR_WINDOWS: [(f64, f64); 2] = [(10.0, 14.2), (360.0, 7.1)];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Not rejected in the design screening. This is not an approval.
    NotRejected,
    Rejected,
    NotAssessed,
}

/// What is known about the transmit coil. What is missing leads to `NotAssessed`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coil {
    #[serde(default)]
    pub name: String,
    /// Where the numbers come from.
    #[serde(default)]
    pub source: String,
    /// Head SAR per squared B1+rms, in W/kg per uT^2.
    #[serde(rename = "sar_head_w_per_kg_per_ut2")]
    pub sar_factor: Option<f64>,
    /// Optional local 10g SAR per squared B1+rms, in W/kg per uT^2.
    #[serde(default, rename = "sar_local_10g_w_per_kg_per_ut2")]
    pub sar_local_10g_factor: Option<f64>,
    pub transmit_channels: Option<u32>,
    /// Preclinical small-animal or ex-vivo coil: allows hardware-defined B1+/SAR/duty-cycle limits
    /// rather than the human 7T Nova defaults.
    #[serde(default)]
    pub preclinical: bool,
    /// Optional peak B1+ hardware limit in uT (defaults to 20 uT; only preclinical coils may exceed 20 uT).
    #[serde(default)]
    pub b1_peak_max_ut: Option<f64>,
    /// Optional cycle-averaged B1+rms limit in uT (coil thermal / animal RF load bound).
    #[serde(default)]
    pub b1_rms_max_ut: Option<f64>,
    /// Optional maximum RF duty cycle fraction in (0, 1] over one repeating cycle.
    #[serde(default)]
    pub rf_duty_cycle_max: Option<f64>,
    /// Optional 6-minute average SAR limit in W/kg (10 s window is 2x); human coils cannot exceed 2.0 W/kg.
    #[serde(default)]
    pub sar_head_limit_w_per_kg: Option<f64>,
    /// Optional nominal field strength in tesla (e.g. 3.0 or 7.0). Enables field-appropriate SAR
    /// scaling validation and guards against screening with a coil calibrated for another field.
    #[serde(default)]
    pub field_t: Option<f64>,
    /// Optional target NMR nucleus (default `"h1"`). Guards against screening X-nuclei (e.g. 23Na)
    /// with proton-calibrated SAR factors.
    #[serde(default)]
    pub nucleus: Option<String>,
    /// Optional minimum RF T/R switch dead time before each RF pulse, in microseconds.
    #[serde(default)]
    pub rf_dead_time_us: Option<f64>,
    /// Optional minimum RF ringdown time after each RF pulse before ADC/RF, in microseconds.
    #[serde(default)]
    pub rf_ringdown_time_us: Option<f64>,
    /// Optional minimum ADC dead time before each ADC readout, in microseconds.
    #[serde(default)]
    pub adc_dead_time_us: Option<f64>,
    /// Full-duplex simultaneous transmit/receive hardware (e.g. SWIFT/ZTE with active TX-RX
    /// decoupling). Defaults to `false`, so overlapping RF and ADC in one block are rejected.
    #[serde(default)]
    pub full_duplex: bool,
}

impl Coil {
    /// Target nucleus this coil is calibrated for (defaults to `Nucleus::H1`).
    pub fn target_nucleus(&self) -> Result<crate::Nucleus, Error> {
        crate::Nucleus::from_optional_name(self.nucleus.as_deref())
    }

    pub fn has_extended_limits(&self) -> bool {
        self.preclinical
            || self.b1_peak_max_ut.is_some()
            || self.b1_rms_max_ut.is_some()
            || self.rf_duty_cycle_max.is_some()
            || self.sar_head_limit_w_per_kg.is_some()
            || self.field_t.is_some()
            || self.full_duplex
    }
}

/// RF and gradient duty-cycle / RMS load metrics over one repeating cycle.
#[derive(Clone, Debug, Serialize)]
pub struct DutyReport {
    pub rf_duty_cycle: f64,
    pub b1_rms_cycle_ut: f64,
    pub gradient_rms_mt_per_m: [f64; 3],
    pub gradient_duty_cycle: [f64; 3],
    /// Peak sliding-window gradient RMS (mT/m) when `GradientSystem::rms_window_s` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gradient_rms_window_mt_per_m: Option<[f64; 3]>,
}

/// Reference geometry for concomitant (Maxwell) field diagnostics in `vlab check`.
#[derive(Clone, Copy, Debug)]
pub struct ConcomitantRef {
    pub radius_m: f64,
    pub voxel_m: f64,
}

impl Default for ConcomitantRef {
    fn default() -> Self {
        // Default diagnostic reference: 8 cm off-isocentre, 2 mm voxel (matching gradient_atlas.py).
        Self { radius_m: 0.08, voxel_m: 2e-3 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LocalWindow {
    pub seconds: f64,
    pub b1_rms_ut: f64,
    pub sar_local_10g_w_per_kg: f64,
    pub limit_w_per_kg: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Window {
    pub seconds: f64,
    pub b1_rms_ut: f64,
    pub sar_head_w_per_kg: Option<f64>,
    pub limit_w_per_kg: f64,
}

/// How close the sequence is to one limit.
#[derive(Clone, Debug, Serialize)]
pub struct Margin {
    pub limit: &'static str,
    /// The value over its limit; above 1 the limit is exceeded. `None` if the value is unknown.
    /// Infinite if a gradient jumps; JSON shows both as null, see `Report::gradient_jump`.
    pub ratio: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub verdict: Verdict,
    pub reasons: Vec<String>,
    pub cycle_s: f64,
    pub b1_peak_ut: f64,
    pub energy_per_cycle_ut2_s: f64,
    pub windows: Vec<Window>,
    pub gradient_max_mt_per_m: f64,
    /// Infinite if an amplitude jumps; JSON shows that as null.
    pub slew_max_t_per_m_per_s: f64,
    /// An amplitude changes in no time, so the slew rate has no limit.
    pub gradient_jump: bool,
    /// Euclidean norm of all three axes. Additional limit in the E2 screen.
    pub gradient_norm_max_mt_per_m: f64,
    /// Infinite if an amplitude jumps, as above.
    pub slew_norm_max_t_per_m_per_s: f64,
    pub margins: Vec<Margin>,
    /// Nerve stimulation, only with a gradient system.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nerves: Option<nerves::Stimulation>,
    /// SAR over 10 g, only with a field model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_sar: Option<local::LocalSar>,
    /// Local SAR of one channel, only with its factor in the coil file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_windows: Option<Vec<LocalWindow>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pns: Option<PnsReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ptx_sar: Option<PtxSarReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub concomitant: Option<ConcomitantReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duty: Option<DutyReport>,
    /// Acoustic/mechanical forbidden frequency band screening, when configured on `GradientSystem`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acoustic_bands: Option<Vec<nerves::AcousticBandReport>>,
    /// Field strength of the scan in tesla, if given, for models that are added later.
    #[serde(skip)]
    pub field_t: Option<f64>,
}

/// Optional knowledge of the scanner for the parts that the file alone cannot settle.
#[derive(Default)]
pub struct Scanner<'a> {
    pub gradients: Option<&'a nerves::GradientSystem>,
    pub fields: Option<(&'a local::FieldModel, &'a local::Drive)>,
    /// Nominal main field strength in tesla used to verify `Coil::field_t`.
    pub field_t: Option<f64>,
    /// When true, `check_with` uses `gradients` for hardware/thermal/acoustic limits but skips
    /// `nerves::stimulation` because an external `--pns` model (e.g. SAFE) will be applied.
    pub skip_builtin_nerves: bool,
}

/// B1+ squared over one cycle as steps, with the integral up to each edge.
pub struct Energy {
    cycle: f64,
    /// Edges in seconds, and the energy in T^2 s up to each edge.
    edges: Vec<(f64, f64)>,
}

impl Energy {
    pub fn new(seq: &Sequence) -> Energy {
        Energy::of(seq, |b| {
            let e = &seq.rf[seq.blocks[b].rf?];
            Some((e.delay, e.rf.dt, e.rf.b1.iter().map(|s| s.0 * s.0 + s.1 * s.1)))
        })
    }

    /// The same for any power: per block the delay, the dwell and the power of every sample.
    fn of<I: Iterator<Item = f64>>(
        seq: &Sequence,
        pulse: impl Fn(usize) -> Option<(f64, f64, I)>,
    ) -> Energy {
        let mut edges = vec![(0.0, 0.0)];
        let (mut start, mut sum) = (0.0, 0.0);
        for (i, b) in seq.blocks.iter().enumerate() {
            if let Some((delay, dt, power)) = pulse(i) {
                let t0 = start + delay;
                edges.push((t0, sum));
                for (j, p) in power.enumerate() {
                    sum += p * dt;
                    edges.push((t0 + (j + 1) as f64 * dt, sum));
                }
            }
            start += b.duration;
        }
        edges.push((start, sum));
        Energy { cycle: start, edges }
    }

    /// Cumulative squared-gradient energy (T^2 s / m^2) on one axis for sliding-window RMS.
    fn for_gradient_axis(seq: &Sequence, axis: usize) -> Energy {
        let mut edges = vec![(0.0, 0.0)];
        let (mut start, mut sum) = (0.0, 0.0);
        for block in &seq.blocks {
            let pts = seq.gradient_trace(block, axis);
            for w in pts.windows(2) {
                let (a, b) = (w[0], w[1]);
                let dt = b.0 - a.0;
                if dt > 1e-12 {
                    let e = dt * (a.1 * a.1 + a.1 * b.1 + b.1 * b.1) / 3.0;
                    sum += e;
                    edges.push((start + b.0, sum));
                }
            }
            start += block.duration;
        }
        if edges.last().is_none_or(|&(t, _)| (t - start).abs() > 1e-12) {
            edges.push((start, sum));
        }
        Energy { cycle: start, edges }
    }

    fn total(&self) -> RunningTotal<'_> {
        RunningTotal { cycle: self.cycle, edges: &self.edges }
    }

    pub fn per_cycle(&self) -> f64 {
        self.total().per_cycle()
    }

    /// Highest energy in any window of this length; see [`RunningTotal::max_window`].
    pub fn max_window(&self, length: f64) -> f64 {
        self.total().max_window(length)
    }

    fn known(&self) -> bool {
        self.total().known()
    }
}

/// The same energy added up per event instead of along the time axis.
pub fn energy_per_event(seq: &Sequence) -> f64 {
    let mut uses = vec![0u64; seq.rf.len()];
    for b in &seq.blocks {
        if let Some(i) = b.rf {
            uses[i] += 1;
        }
    }
    seq.rf.iter().zip(uses).map(|(e, n)| e.rf.energy() * n as f64).sum()
}

/// Active RF time in seconds within one cycle (samples with nonzero amplitude).
fn rf_active_seconds(seq: &Sequence) -> f64 {
    let mut active = 0.0;
    for b in &seq.blocks {
        if let Some(i) = b.rf {
            let rf = &seq.rf[i].rf;
            let nonzero = rf.b1.iter().filter(|&&(re, im)| re * re + im * im > 0.0).count();
            active += nonzero as f64 * rf.dt;
        }
    }
    active
}

/// Largest amplitude in T/m, slew rate in T/m/s, and cycle-integrated squared gradient / active time.
#[derive(Default)]
struct Extremes {
    amplitude: f64,
    slew: f64,
    /// Amplitude and slew rate of each axis by itself.
    axes: [(f64, f64); 3],
    /// Integral of G_a(t)^2 dt over one cycle, in T^2 s / m^2.
    energy_axes: [f64; 3],
    /// Active time (|G_a(t)| > 1e-9 T/m) over one cycle, in s.
    active_axes: [f64; 3],
    amplitude_norm: f64,
    slew_norm: f64,
}

impl Extremes {
    /// A straight piece on one axis. A jump counts as an infinite slew rate.
    fn step(
        &mut self,
        axis: usize,
        from: (f64, f64),
        to: (f64, f64),
        jump_t_per_m: f64,
        accumulate_cycle: bool,
    ) {
        let (dt, dg) = (to.0 - from.0, (to.1 - from.1).abs());
        // `max` passes over a NaN, so a value that is no number must count as too high here.
        let top = if dg.is_finite() { to.1.abs().max(from.1.abs()) } else { f64::INFINITY };
        self.amplitude = self.amplitude.max(top);
        let own = &mut self.axes[axis];
        own.0 = own.0.max(top);
        if dt > 1e-12 {
            self.slew = self.slew.max(dg / dt);
            own.1 = own.1.max(dg / dt);
            if accumulate_cycle {
                let (g0, g1) = (from.1, to.1);
                self.energy_axes[axis] += dt * (g0 * g0 + g0 * g1 + g1 * g1) / 3.0;
                if g0.abs() > 1e-9 || g1.abs() > 1e-9 {
                    self.active_axes[axis] += dt;
                }
            }
        } else if dg > jump_t_per_m {
            (self.slew, self.slew_norm) = (f64::INFINITY, f64::INFINITY);
            own.1 = f64::INFINITY;
        }
    }

    /// The three axes together. Between two points of any axis all of them are straight, so the
    /// vector is longest at such a point and its slew rate is constant in between.
    fn together(&mut self, traces: &[Waveform; 3]) {
        let mut times: Vec<f64> = traces.iter().flatten().map(|p| p.0).collect();
        times.sort_by(f64::total_cmp);
        let mut at = [1; 3];
        for (a, b) in times.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| b - a > 1e-12) {
            let (mut start, mut end, mut slope) = (0.0, 0.0, 0.0);
            for (trace, i) in traces.iter().zip(&mut at) {
                while *i < trace.len() - 1 && trace[*i].0 < (a + b) / 2.0 {
                    *i += 1;
                }
                let ((t0, g0), (t1, g1)) = (trace[*i - 1], trace[*i]);
                let rate = if t1 > t0 { (g1 - g0) / (t1 - t0) } else { 0.0 };
                start += (g0 + rate * (a - t0)).powi(2);
                end += (g0 + rate * (b - t0)).powi(2);
                slope += rate * rate;
            }
            let s_amp = if start.is_finite() { start.sqrt() } else { f64::INFINITY };
            let e_amp = if end.is_finite() { end.sqrt() } else { f64::INFINITY };
            let s_rate = if slope.is_finite() { slope.sqrt() } else { f64::INFINITY };
            self.amplitude_norm = self.amplitude_norm.max(s_amp).max(e_amp);
            self.slew_norm = self.slew_norm.max(s_rate);
        }
    }
}

fn gradient_extremes(seq: &Sequence, jump_thresholds: [f64; 3]) -> Extremes {
    let mut out = Extremes::default();
    let mut previous = [0.0; 3];
    let n_blocks = seq.blocks.len();
    // Starts at rest. The first block comes back at the end, for the step between two cycles.
    for (idx, block) in seq.blocks.iter().chain(seq.blocks.iter().take(1)).enumerate() {
        let in_cycle = idx < n_blocks;
        let traces = [0, 1, 2].map(|axis| seq.gradient_trace(block, axis));
        for (axis, (points, previous)) in traces.iter().zip(&mut previous).enumerate() {
            let jump = jump_thresholds[axis];
            out.step(axis, (0.0, *previous), (0.0, points[0].1), jump, false);
            // Coalesce sub-picosecond steps so ultra-fine rasters cannot hide a steep ramp below `jump`.
            let mut anchor = points[0];
            for &pt in &points[1..] {
                let dt = pt.0 - anchor.0;
                if dt > 1e-12 || (pt.1 - anchor.1).abs() > jump {
                    out.step(axis, anchor, pt, jump, in_cycle);
                    anchor = pt;
                }
            }
            if anchor != *points.last().unwrap() {
                out.step(axis, anchor, *points.last().unwrap(), jump, in_cycle);
            }
            *previous = points[points.len() - 1].1;
        }
        out.together(&traces);
    }
    out
}

/// For the virtual E2 design exercise, also impose the existing per-axis
/// limits on the vector norms. This is a modelling choice, not a PNS model
/// or a specification of the hardware. It can only tighten the base screen.
pub fn check_joint(seq: &Sequence, coil: &Coil) -> Report {
    check_joint_with(seq, coil, &Scanner::default()).expect("only a field model can fail")
}

/// Like [`check_joint`], honoring scanner context (such as `field_t`, gradient limits and fields).
pub fn check_joint_with(seq: &Sequence, coil: &Coil, scanner: &Scanner) -> Result<Report, Error> {
    let mut report = check_with(seq, coil, scanner)?;
    for (limit, ratio, reason) in [
        (
            "gradient_norm",
            report.gradient_norm_max_mt_per_m / (MAX_GRADIENT * 1e3),
            "joint gradient exceeds the virtual design limit",
        ),
        (
            "slew_norm",
            report.slew_norm_max_t_per_m_per_s / MAX_SLEW,
            "joint slew rate exceeds the virtual design limit",
        ),
    ] {
        report.margins.push(Margin { limit, ratio: Some(ratio) });
        if !ratio.is_finite() || ratio > 1.0 + ROUNDING {
            report.verdict = Verdict::Rejected;
            report.reasons.push(reason.to_string());
        }
    }
    Ok(report)
}

pub fn check(seq: &Sequence, coil: &Coil) -> Report {
    check_with(seq, coil, &Scanner::default()).expect("only a field model can fail")
}

struct SafetyCheckState {
    rejected: Vec<String>,
    unknown: Vec<String>,
    margins: Vec<Margin>,
}

struct RfSarSummary {
    peak: f64,
    energy_per_cycle: f64,
    windows: Vec<Window>,
    local_windows: Option<Vec<LocalWindow>>,
    rf_duty_cycle: f64,
    b1_rms_cycle_ut: f64,
}

struct GradientSummary {
    extremes: Extremes,
    grad_rms_mt: [f64; 3],
    grad_duty: [f64; 3],
    grad_rms_window_mt: Option<[f64; 3]>,
    acoustic_bands: Option<Vec<nerves::AcousticBandReport>>,
}

fn check_field_and_nucleus(
    seq: &Sequence,
    coil: &Coil,
    scanner: &Scanner,
    unknown: &mut Vec<String>,
) {
    if let Some(cf) = coil.field_t {
        if !cf.is_finite() || cf <= 0.0 {
            unknown.push(format!("field strength of the coil ({cf} T) is invalid"));
        } else if let Some(sf) = scanner.field_t
            && sf.is_finite()
            && (cf - sf).abs() > 0.5
        {
            unknown.push(format!("coil file is for {cf:.1} T, but the check runs at {sf:.1} T"));
        }
    }
    match coil.target_nucleus() {
        Ok(cn) if cn != seq.nucleus => {
            unknown.push(format!(
                "coil file is calibrated for {}, but the check runs for {}",
                cn.label(),
                seq.nucleus.label()
            ));
        }
        Err(_) => {
            unknown.push(format!(
                "nucleus of the coil file ({}) is invalid",
                coil.nucleus.as_deref().unwrap_or("")
            ));
        }
        Ok(_) => {}
    }
    if let Some((fm, _)) = scanner.fields {
        if let Some(ff) = fm.field_t
            && let Some(sf) = scanner.field_t
            && sf.is_finite()
            && (ff - sf).abs() > 0.5
        {
            unknown.push(format!("field model is for {ff:.1} T, but the check runs at {sf:.1} T"));
        }
        if let Ok(fnuc) = fm.target_nucleus()
            && fnuc != seq.nucleus
        {
            unknown.push(format!(
                "field model is calibrated for {}, but the check runs for {}",
                fnuc.label(),
                seq.nucleus.label()
            ));
        }
    }
}

fn assess_rf_and_sar(
    seq: &Sequence,
    coil: &Coil,
    scanner: &Scanner,
    energy: &Energy,
    local_sar: Option<&local::LocalSar>,
    several: bool,
    state: &mut SafetyCheckState,
) -> RfSarSummary {
    let mut peak =
        seq.blocks.iter().filter_map(|b| b.rf).fold(0.0, |m: f64, i| m.max(seq.rf[i].rf.peak()));
    let channels = local_sar.filter(|_| several);
    let (b1_peak_limit, invalid) = b1_peak_limit(coil);
    state.unknown.extend(invalid);
    let mut peak_ratio = (b1_peak_limit > 0.0).then_some(peak / b1_peak_limit);
    if let Some(local) = channels {
        peak = local.b1_peak_bound_ut.map_or(f64::NAN, |b| b * 1e-6);
        peak_ratio = (b1_peak_limit > 0.0 && !peak.is_nan()).then_some(peak / b1_peak_limit);
        if peak.is_nan() {
            state
                .unknown
                .push("peak of B1+ unknown: the field model gives no max_ut_per_volt".into());
        }
    }

    if b1_peak_limit > 0.0 && peak > b1_peak_limit * (1.0 + ROUNDING) {
        state.rejected.push(format!(
            "peak of B1+ is {:.2} uT, at most {:.0} uT allowed",
            peak * 1e6,
            b1_peak_limit * 1e6
        ));
    }

    let (a, b) = (energy.per_cycle(), energy_per_event(seq));
    if !energy.known() {
        state.unknown.push("the energy or the duration of the cycle is not a valid number".into());
    } else if (a - b).abs() > 1e-9 * a.max(b) {
        state.unknown.push("two sums of the energy differ; error in the module".into());
    }

    check_field_and_nucleus(seq, coil, scanner, &mut state.unknown);

    let lowest_factor = lowest_sar_factor(coil.field_t);
    let has_preclinical_rf_bound =
        coil.preclinical && (coil.b1_rms_max_ut.is_some() || coil.rf_duty_cycle_max.is_some());
    let factor = match coil.sar_factor {
        _ if channels.is_some() => None,
        None if has_preclinical_rf_bound => None,
        None => {
            state.unknown.push("no scale factor from B1+ to SAR given".into());
            None
        }
        Some(f) if !f.is_finite() || f <= 0.0 => {
            state.unknown.push(format!("scale factor {f} is invalid"));
            None
        }
        Some(f) if !coil.preclinical && f < lowest_factor => {
            state.unknown.push(if lowest_factor == STRICTEST_SAR_FACTOR {
                format!(
                    "scale factor {f} is below the strictest known value, {STRICTEST_SAR_FACTOR}"
                )
            } else {
                format!(
                    "scale factor {f} is below {lowest_factor:.3}, the strictest known value \
                     at 7 T scaled with B0^2"
                )
            });
            None
        }
        known => known,
    };
    let sar_windows = match coil.sar_head_limit_w_per_kg {
        None => SAR_WINDOWS,
        Some(l) if !l.is_finite() || l <= 0.0 => {
            state.unknown.push(format!("SAR limit {l} W/kg is invalid"));
            SAR_WINDOWS
        }
        Some(l) if !coil.preclinical && l > SAR_WINDOWS[1].1 * (1.0 + ROUNDING) => {
            state.unknown.push(format!(
                "SAR limit {l} W/kg exceeds the human limit of {:.1} W/kg",
                SAR_WINDOWS[1].1
            ));
            SAR_WINDOWS
        }
        Some(l) => [(SAR_WINDOWS[0].0, 2.0 * l), (SAR_WINDOWS[1].0, l)],
    };
    match coil.transmit_channels {
        _ if channels.is_some() => {
            if channels.is_some_and(|c| c.head_w_per_kg.is_none()) {
                state.unknown.push("SAR of the head unknown: the field model has no matrix".into());
            }
            let given = coil.transmit_channels.map(|n| n as usize);
            if channels.is_some_and(|c| given.is_some_and(|n| n != c.channels)) {
                state.unknown.push(CHANNEL_MISMATCH.into());
            }
        }
        Some(1) if !seq.parallel_transmit => {}
        None => state.unknown.push("number of transmit channels not given".into()),
        _ => state.unknown.push("more than one transmit channel with its own drive".into()),
    }

    let mut windows = Vec::new();
    state.margins.push(Margin { limit: "b1_peak", ratio: peak_ratio });
    for (i, ((seconds, limit), name)) in
        sar_windows.into_iter().zip(["sar_head_10s", "sar_head_360s"]).enumerate()
    {
        let mut mean_square = energy.max_window(seconds) / seconds * 1e12;
        let mut sar = factor.map(|f| f * mean_square);
        if let Some(local) = channels {
            mean_square = f64::NAN;
            sar = local.head_w_per_kg.as_ref().map(|h| h[i]);
        }
        windows.push(Window {
            seconds,
            b1_rms_ut: mean_square.sqrt(),
            sar_head_w_per_kg: sar,
            limit_w_per_kg: limit,
        });
        if !has_preclinical_rf_bound || sar.is_some() {
            state.margins.push(Margin { limit: name, ratio: sar.map(|s| s / limit) });
        }
        if let Some(sar) = sar.filter(|s| *s > limit * (1.0 + ROUNDING)) {
            state.rejected.push(format!(
                "SAR of the head is {sar:.2} W/kg in a window of {seconds} s, \
                 at most {limit:.1} W/kg allowed"
            ));
        }
    }

    let rf_duty_cycle_avg =
        if energy.known() { rf_active_seconds(seq) / energy.cycle } else { f64::NAN };
    let rf_duty_window_10s = if energy.known() {
        let active_e = Energy::of(seq, |b| {
            let e = &seq.rf[seq.blocks[b].rf?];
            let n = e.rf.b1.len();
            Some((
                e.delay,
                e.rf.dt,
                e.rf.b1
                    .iter()
                    .take(n)
                    .map(|&(bx, by)| if bx * bx + by * by > 0.0 { 1.0 } else { 0.0 }),
            ))
        });
        active_e.max_window(10.0) / 10.0
    } else {
        f64::NAN
    };
    let rf_duty_cycle = if rf_duty_cycle_avg.is_finite() && rf_duty_window_10s.is_finite() {
        rf_duty_cycle_avg.max(rf_duty_window_10s)
    } else {
        f64::NAN
    };
    let b1_rms_cycle_ut =
        if energy.known() { (energy.per_cycle() / energy.cycle).sqrt() * 1e6 } else { f64::NAN };
    if let Some(limit) = coil.b1_rms_max_ut {
        if !limit.is_finite() || limit <= 0.0 {
            state.unknown.push(format!("B1+rms limit {limit} uT is invalid"));
        } else {
            let ratio = b1_rms_cycle_ut / limit;
            state
                .margins
                .push(Margin { limit: "b1_rms", ratio: ratio.is_finite().then_some(ratio) });
            if !b1_rms_cycle_ut.is_finite() {
                state.unknown.push("B1+rms over the cycle is not a valid number".into());
            } else if b1_rms_cycle_ut > limit * (1.0 + ROUNDING) {
                state.rejected.push(format!(
                    "B1+rms is {b1_rms_cycle_ut:.2} uT, at most {limit:.2} uT allowed"
                ));
            }
        }
    }
    if let Some(limit) = coil.rf_duty_cycle_max {
        if !limit.is_finite() || limit <= 0.0 || limit > 1.0 {
            state.unknown.push(format!("RF duty-cycle limit {limit} is invalid"));
        } else {
            let ratio = rf_duty_cycle / limit;
            state
                .margins
                .push(Margin { limit: "rf_duty_cycle", ratio: ratio.is_finite().then_some(ratio) });
            if !rf_duty_cycle.is_finite() {
                state.unknown.push("RF duty cycle is not a valid number".into());
            } else if rf_duty_cycle > limit * (1.0 + ROUNDING) {
                state.rejected.push(format!(
                    "RF duty cycle is {:.1}%, at most {:.1}% allowed",
                    rf_duty_cycle * 100.0,
                    limit * 100.0
                ));
            }
        }
    }

    let mut local_windows = None;
    if let Some(local_factor) = coil.sar_local_10g_factor
        && !several
    {
        let min_local = factor.unwrap_or(lowest_factor);
        if !local_factor.is_finite() || local_factor < min_local {
            state.unknown.push(format!(
                "local SAR scale factor {local_factor} is invalid or below the head SAR factor ({min_local})"
            ));
        } else {
            let mut lw = Vec::with_capacity(2);
            for ((seconds, limit), name) in
                LOCAL_SAR_WINDOWS.into_iter().zip(["sar_local_10g_10s", "sar_local_10g_360s"])
            {
                let mean_square = energy.max_window(seconds) / seconds * 1e12;
                let sar = local_factor * mean_square;
                lw.push(LocalWindow {
                    seconds,
                    b1_rms_ut: mean_square.sqrt(),
                    sar_local_10g_w_per_kg: sar,
                    limit_w_per_kg: limit,
                });
                state.margins.push(Margin { limit: name, ratio: Some(sar / limit) });
                if sar.is_nan() {
                    state
                        .unknown
                        .push(format!("local SAR (10 g) over {seconds:.0} s cannot be calculated"));
                } else if !sar.is_finite() || sar > limit * (1.0 + ROUNDING) {
                    state.rejected.push(format!(
                        "local SAR (10 g) is {sar:.2} W/kg in a window of {seconds} s, \
                         at most {limit:.1} W/kg allowed"
                    ));
                }
            }
            local_windows = Some(lw);
        }
    }

    RfSarSummary {
        peak,
        energy_per_cycle: if channels.is_some() { f64::NAN } else { a * 1e12 },
        windows,
        local_windows,
        rf_duty_cycle,
        b1_rms_cycle_ut,
    }
}

fn assess_gradients_and_acoustics(
    seq: &Sequence,
    scanner: &Scanner,
    energy: &Energy,
    state: &mut SafetyCheckState,
) -> GradientSummary {
    let jump_thresholds = match scanner.gradients {
        None => [JUMP_T_PER_M; 3],
        Some(system) => system.axes().map(|a| (a.hardware().0 * ROUNDING).max(JUMP_T_PER_M)),
    };
    let extremes = gradient_extremes(seq, jump_thresholds);
    let (amplitude, slew) = (extremes.amplitude, extremes.slew);
    let grad_rms_mt: [f64; 3] = std::array::from_fn(|i| {
        if energy.known() {
            (extremes.energy_axes[i] / energy.cycle).sqrt() * 1e3
        } else {
            f64::NAN
        }
    });
    let grad_duty: [f64; 3] = std::array::from_fn(|i| {
        if energy.known() { extremes.active_axes[i] / energy.cycle } else { f64::NAN }
    });
    let limits = match scanner.gradients {
        None => vec![(String::new(), (amplitude, slew), (MAX_GRADIENT, MAX_SLEW))],
        Some(system) => ["x", "y", "z"]
            .iter()
            .zip(extremes.axes)
            .zip(system.axes())
            .map(|((name, found), axis)| (format!(" along {name}"), found, axis.hardware()))
            .collect(),
    };
    let ratio = |found: f64, limit: f64| if found == 0.0 { 0.0 } else { found / limit };
    let worst = |all: &mut dyn Iterator<Item = f64>| Some(all.fold(0.0, f64::max));
    state.margins.extend([
        Margin {
            limit: "gradient",
            ratio: worst(&mut limits.iter().map(|(_, found, most)| ratio(found.0, most.0))),
        },
        Margin {
            limit: "slew",
            ratio: worst(&mut limits.iter().map(|(_, found, most)| ratio(found.1, most.1))),
        },
    ]);
    for (axis, found, limit) in &limits {
        if found.0 > limit.0 * (1.0 + ROUNDING) {
            state.rejected.push(format!(
                "gradient{axis} is {:.1} mT/m, at most {:.0} mT/m allowed",
                found.0 * 1e3,
                limit.0 * 1e3
            ));
        }
        if found.1 > limit.1 * (1.0 + ROUNDING) {
            state.rejected.push(format!(
                "slew rate of the gradient{axis} is {:.0} T/m/s, at most {:.0} allowed",
                found.1, limit.1
            ));
        }
    }

    let mut grad_rms_window_mt: Option<[f64; 3]> = None;
    let mut acoustic_bands: Option<Vec<nerves::AcousticBandReport>> = None;
    if let Some(system) = scanner.gradients {
        for (name, axis) in ["x", "y", "z"].iter().zip(system.axes()) {
            if let Some(limit) = axis.gradient_mt_per_m
                && (!limit.is_finite() || limit <= 0.0)
            {
                state
                    .unknown
                    .push(format!("gradient limit along {name} ({limit} mT/m) is invalid"));
            }
            if let Some(limit) = axis.slew_t_per_m_per_s
                && (!limit.is_finite() || limit <= 0.0)
            {
                state
                    .unknown
                    .push(format!("slew-rate limit along {name} ({limit} T/m/s) is invalid"));
            }
        }
        if let Some(win_s) = system.rms_window_s {
            if !win_s.is_finite() || win_s <= 0.0 {
                state.unknown.push(format!("thermal gradient window ({win_s} s) is invalid"));
            } else {
                let win_rms: [f64; 3] = std::array::from_fn(|axis| {
                    let e = Energy::for_gradient_axis(seq, axis);
                    let w = e.max_window(win_s);
                    if w.is_finite() && w >= 0.0 { (w / win_s).sqrt() * 1e3 } else { f64::NAN }
                });
                grad_rms_window_mt = Some(win_rms);
            }
        }
        let mut rms_worst: Option<f64> = None;
        let mut duty_worst: Option<f64> = None;
        for (idx, ((name, axis), (rms_cyc, dc))) in ["x", "y", "z"]
            .iter()
            .zip(system.axes())
            .zip(grad_rms_mt.into_iter().zip(grad_duty))
            .enumerate()
        {
            let rms = match grad_rms_window_mt {
                Some(w) => rms_cyc.max(w[idx]),
                None => rms_cyc,
            };
            if let Some(limit) = axis.gradient_rms_mt_per_m {
                if !limit.is_finite() || limit <= 0.0 {
                    state
                        .unknown
                        .push(format!("RMS gradient limit along {name} ({limit} mT/m) is invalid"));
                } else if !rms.is_finite() {
                    state.unknown.push(format!("RMS gradient along {name} is not a valid number"));
                } else {
                    let r = rms / limit;
                    rms_worst = Some(rms_worst.map_or(r, |w| w.max(r)));
                    if rms > limit * (1.0 + ROUNDING) {
                        state.rejected.push(format!(
                            "RMS gradient along {name} is {rms:.1} mT/m, at most {limit:.1} mT/m allowed"
                        ));
                    }
                }
            }
            if let Some(limit) = axis.gradient_duty_cycle_max {
                if !limit.is_finite() || limit <= 0.0 || limit > 1.0 {
                    state.unknown.push(format!(
                        "gradient duty-cycle limit along {name} ({limit}) is invalid"
                    ));
                } else if !dc.is_finite() {
                    state
                        .unknown
                        .push(format!("gradient duty cycle along {name} is not a valid number"));
                } else {
                    let r = dc / limit;
                    duty_worst = Some(duty_worst.map_or(r, |w| w.max(r)));
                    if dc > limit * (1.0 + ROUNDING) {
                        state.rejected.push(format!(
                            "gradient duty cycle along {name} is {:.1}%, at most {:.1}% allowed",
                            dc * 100.0,
                            limit * 100.0
                        ));
                    }
                }
            }
        }
        if let Some(r) = rms_worst {
            state.margins.push(Margin { limit: "gradient_rms", ratio: Some(r) });
        }
        if let Some(r) = duty_worst {
            state.margins.push(Margin { limit: "gradient_duty_cycle", ratio: Some(r) });
        }
        if !system.forbidden_bands.is_empty() {
            match nerves::acoustic_bands(seq, &system.forbidden_bands) {
                Ok(bands) => {
                    let worst_ratio = bands.iter().map(|b| b.ratio).fold(0.0_f64, f64::max);
                    state.margins.push(Margin {
                        limit: "acoustic_band",
                        ratio: worst_ratio.is_finite().then_some(worst_ratio),
                    });
                    for b in &bands {
                        if b.exceeded {
                            state.rejected.push(format!(
                                "acoustic resonance band {:.0}-{:.0} Hz has RMS {:.2} mT/m, at most {:.2} mT/m allowed",
                                b.low_hz, b.high_hz, b.worst_rms_mt_per_m, b.max_rms_mt_per_m
                            ));
                        }
                    }
                    acoustic_bands = Some(bands);
                }
                Err(msg) => state.unknown.push(msg),
            }
        }
    }

    GradientSummary { extremes, grad_rms_mt, grad_duty, grad_rms_window_mt, acoustic_bands }
}

fn assess_nerves_and_local_sar(
    seq: &Sequence,
    scanner: &Scanner,
    local_sar: Option<&local::LocalSar>,
    several: bool,
    state: &mut SafetyCheckState,
) -> Option<nerves::Stimulation> {
    let run_nerves = scanner.gradients.filter(|system| {
        !scanner.skip_builtin_nerves && (!system.preclinical || system.has_any_pns_threshold())
    });
    let nerves = run_nerves.map(|system| nerves::stimulation(seq, system));
    if let Some(nerves) = &nerves {
        state
            .margins
            .push(Margin { limit: "pns", ratio: nerves.combined.map(|p| p / nerves.limit) });
        match nerves.combined {
            Some(p) if p <= nerves.limit * (1.0 + ROUNDING) => {}
            Some(p) if p.is_finite() => state.rejected.push(format!(
                "nerve stimulation is {:.0}% of the mean threshold, at most {:.0}% allowed",
                p * 100.0,
                nerves.limit * 100.0
            )),
            Some(_) => state.unknown.push("nerve stimulation is not a valid number".into()),
            None => {
                state.unknown.push("no threshold for nerve stimulation on an axis in use".into())
            }
        }
    }
    if let Some(local) = local_sar {
        for (w, name) in local.windows.iter().zip(["sar_10g_10s", "sar_10g_360s"]) {
            let ratio = w.sar_10g_w_per_kg / w.limit_w_per_kg;
            state.margins.push(Margin { limit: name, ratio: Some(ratio) });
            if ratio.is_nan() {
                state.unknown.push("local SAR is not a valid number".into());
            } else if ratio > 1.0 + ROUNDING {
                state.rejected.push(format!(
                    "local SAR over 10 g is {:.2} W/kg in a window of {} s, \
                     at most {:.1} W/kg allowed",
                    w.sar_10g_w_per_kg, w.seconds, w.limit_w_per_kg
                ));
            }
        }
        if local.evidence == local::Evidence::Synthetic {
            state
                .unknown
                .push("the field model is synthetic and says nothing about a real coil".into());
        } else if local.evidence == local::Evidence::UniformSphere {
            state.unknown.push(
                "the field model uses a uniform sphere without heterogeneous anatomical hot spots"
                    .into(),
            );
        }
        if !several && local.channels != 1 {
            state.unknown.push(CHANNEL_MISMATCH.into());
        }
    }
    nerves
}

/// The same screen with what is known about the gradients and the fields. A gradient system adds
/// the nerve stimulation and replaces the limits of the design screen by those of its hardware.
/// A field model adds the local SAR, and settles the head SAR of several transmit channels.
pub fn check_with(seq: &Sequence, coil: &Coil, scanner: &Scanner) -> Result<Report, Error> {
    let energy = Energy::new(seq);
    let local_sar = scanner.fields.map(|(model, drive)| model.assess(seq, drive)).transpose()?;
    // With several channels one waveform says nothing about the field in the head.
    let several = seq.parallel_transmit || coil.transmit_channels.is_some_and(|n| n != 1);
    let mut state =
        SafetyCheckState { rejected: Vec::new(), unknown: Vec::new(), margins: Vec::new() };

    let rf =
        assess_rf_and_sar(seq, coil, scanner, &energy, local_sar.as_ref(), several, &mut state);
    let grad = assess_gradients_and_acoustics(seq, scanner, &energy, &mut state);
    let nerves = assess_nerves_and_local_sar(seq, scanner, local_sar.as_ref(), several, &mut state);

    // Optional T/R switch dead-time / ringdown-time screening (from Coil profile and/or Pulseq
    // `[DEFINITIONS]` `RfDeadTime`, `RfRingdownTime`, `AdcDeadTime`).
    check_tr_dead_times(seq, coil, &mut state.rejected, &mut state.unknown, &mut state.margins);

    let show_duty = coil.has_extended_limits()
        || scanner.gradients.is_some_and(|g| g.preclinical || g.has_duty_limits());
    let duty = show_duty.then_some(DutyReport {
        rf_duty_cycle: rf.rf_duty_cycle,
        b1_rms_cycle_ut: rf.b1_rms_cycle_ut,
        gradient_rms_mt_per_m: grad.grad_rms_mt,
        gradient_duty_cycle: grad.grad_duty,
        gradient_rms_window_mt_per_m: grad.grad_rms_window_mt,
    });

    let verdict = if !state.rejected.is_empty() {
        Verdict::Rejected
    } else if !state.unknown.is_empty() {
        Verdict::NotAssessed
    } else {
        Verdict::NotRejected
    };
    state.rejected.append(&mut state.unknown);
    Ok(Report {
        verdict,
        reasons: state.rejected,
        cycle_s: energy.cycle,
        b1_peak_ut: rf.peak * 1e6,
        energy_per_cycle_ut2_s: rf.energy_per_cycle,
        windows: rf.windows,
        gradient_max_mt_per_m: grad.extremes.amplitude * 1e3,
        slew_max_t_per_m_per_s: grad.extremes.slew,
        gradient_jump: grad.extremes.slew.is_infinite(),
        gradient_norm_max_mt_per_m: grad.extremes.amplitude_norm * 1e3,
        slew_norm_max_t_per_m_per_s: grad.extremes.slew_norm,
        margins: state.margins,
        nerves,
        local_sar,
        local_windows: rf.local_windows,
        pns: None,
        ptx_sar: None,
        concomitant: None,
        duty,
        acoustic_bands: grad.acoustic_bands,
        field_t: scanner.field_t,
    })
}

const CHANNEL_MISMATCH: &str = "coil and field model differ in the number of transmit channels";

/// Limit of the peak of B1+ in T, and what is wrong with the value of the coil. A limit that is no
/// positive number gives zero; a human coil never gets more than `MAX_B1_PEAK`.
fn b1_peak_limit(coil: &Coil) -> (f64, Option<String>) {
    match coil.b1_peak_max_ut {
        None => (MAX_B1_PEAK, None),
        Some(u) if !u.is_finite() || u <= 0.0 => {
            (0.0, Some(format!("peak B1+ limit {u} uT is invalid")))
        }
        Some(u) if !coil.preclinical && u > MAX_B1_PEAK * 1e6 * (1.0 + ROUNDING) => (
            MAX_B1_PEAK,
            Some(format!(
                "peak B1+ limit {u} uT exceeds the human limit of {:.0} uT",
                MAX_B1_PEAK * 1e6
            )),
        ),
        Some(u) => (u * 1e-6, None),
    }
}

impl Report {
    /// Adds a reason why something is unknown; an existing rejection stays.
    fn unknown(&mut self, reason: String) {
        self.reasons.push(reason);
        if self.verdict == Verdict::NotRejected {
            self.verdict = Verdict::NotAssessed;
        }
    }

    fn reject(&mut self, reason: String) {
        self.verdict = Verdict::Rejected;
        self.reasons.push(reason);
    }

    /// The peak of B1+ with several transmit channels, from the bound of the VOP model. The
    /// waveform of one channel says nothing about it.
    fn ptx_peak(&mut self, coil: &Coil, bound_ut: Option<f64>) {
        let limit = b1_peak_limit(coil).0 * 1e6;
        let known = bound_ut.filter(|b| b.is_finite());
        let ratio = known.filter(|_| limit > 0.0).map(|b| b / limit);
        for margin in self.margins.iter_mut().filter(|m| m.limit == "b1_peak") {
            // A ratio that already rejected the file stays visible even if VOP peak is absent.
            let before = margin.ratio.filter(|r| *r > 1.0 + ROUNDING);
            margin.ratio = match (before, ratio) {
                (Some(b), Some(r)) => Some(b.max(r)),
                (Some(b), None) => Some(b),
                (None, r) => r,
            };
        }
        self.b1_peak_ut = known.unwrap_or(f64::NAN);
        match known {
            None => {
                self.unknown("peak of B1+ unknown: the VOP model gives no max_ut_per_volt".into())
            }
            Some(b) if limit > 0.0 && b > limit * (1.0 + ROUNDING) => self
                .reject(format!("peak of B1+ can become {b:.2} uT, at most {limit:.0} uT allowed")),
            Some(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_pulseq::seq;

    fn minimal_seq(rf_hz: f64) -> Sequence {
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n\
             [DEFINITIONS]\nAdcRasterTime 1e-07\nBlockDurationRaster 1e-05\n\
             GradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-06\n\
             VoxelSize 0.001 0.001 0.001\n\n\
             [BLOCKS]\n1 100 1 0 0 0 0 0\n2 100000 0 0 0 0 0 0\n\n\
             [RF]\n1 {rf_hz} 1 2 0 500 0 0 0 0 0 e\n\n\
             [SHAPES]\nshape_id 1\nnum_samples 1000\n1\n0\n0\n997\n\
             shape_id 2\nnum_samples 1000\n0\n0\n998\n"
        );
        seq::parse(&text, 7.0).expect("valid minimal Pulseq")
    }

    #[test]
    fn check_screens_peak_b1_and_respects_coil_sar_assessment() {
        let mild = minimal_seq(250.0); // ~5.87 uT peak
        let rep_no_coil = check(&mild, &Coil::default());
        // Without a coil SAR calibration, verdict must never silently claim NotRejected.
        assert_eq!(
            rep_no_coil.verdict,
            Verdict::NotAssessed,
            "unexpected verdict; reasons={:?}",
            rep_no_coil.reasons
        );
        assert!(rep_no_coil.b1_peak_ut > 5.0 && rep_no_coil.b1_peak_ut < 7.0);

        let extreme = minimal_seq(5000.0); // ~117 uT peak > 25 uT design limit
        let rep_bad = check(&extreme, &Coil::default());
        assert_eq!(rep_bad.verdict, Verdict::Rejected);
        assert!(!rep_bad.reasons.is_empty());

        let rep_joint = check_joint(&mild, &Coil::default());
        assert!(rep_joint.margins.iter().any(|m| m.limit == "gradient_norm"));
        assert!(rep_joint.margins.iter().any(|m| m.limit == "slew_norm"));
    }

    /// Any factor used to pass for a coil below 5 T: with 1e-6 a pulse train of 6.7 uT rms gave
    /// 4.5e-5 W/kg and was not rejected.
    #[test]
    fn a_factor_below_the_scaled_floor_is_not_assessed_at_lower_field() {
        let seq = Sequence {
            rf: vec![crate::seq::RfEvent {
                rf: vlab_primitives::pulse::Rf { dt: 1e-3, b1: vec![(6.708e-6, 0.0); 10] },
                delay: 0.0,
                freq: 0.0,
                center: None,
                use_: crate::seq::RfUse::Excitation,
            }],
            blocks: vec![crate::seq::Block {
                duration: 0.01,
                rf: Some(0),
                gradients: [None; 3],
                adc: None,
            }],
            ..Default::default()
        };
        let run = |factor: f64, field: f64| {
            let coil = Coil {
                sar_factor: Some(factor),
                transmit_channels: Some(1),
                field_t: Some(field),
                ..Coil::default()
            };
            let scanner = Scanner { field_t: Some(field), ..Scanner::default() };
            check_with(&seq, &coil, &scanner).unwrap()
        };
        let low = run(1e-6, 3.0);
        assert_eq!(low.verdict, Verdict::NotAssessed, "{:?}", low.reasons);
        assert!(low.reasons.iter().any(|r| r.contains("0.459")), "{:?}", low.reasons);
        assert_eq!(low.windows[0].sar_head_w_per_kg, None);
        // 2.5 x (3/7)^2 = 0.459; just above it the factor counts: 0.46 x 45 uT^2 = 20.7 W/kg.
        let known = run(0.46, 3.0);
        assert_eq!(known.verdict, Verdict::Rejected);
        assert!((known.windows[0].sar_head_w_per_kg.unwrap() - 20.7).abs() < 0.01);
        // From 5 T the strictest known value itself is the floor.
        assert_eq!(run(2.4, 5.0).verdict, Verdict::NotAssessed);
    }
}
