//! Signed Pulseq 1.5.0 `.seq` file builder and built-in MRI sequence template generator.
//!
//! Produces spec-compliant, MD5-signed Pulseq 1.5.0 files directly from Rust (zero Python/PyPulseq
//! dependency) that round-trip cleanly through [`crate::seq::parse`] and `vlab check`.

use md5::{Digest, Md5};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;
use vlab_primitives::error::{Error, Kind};

const RF_RASTER: f64 = 10e-6;

/// Reusable Pulseq 1.5.0 signed sequence builder.
#[derive(Clone, Debug)]
pub struct PulseqBuilder {
    definitions: BTreeMap<String, String>,
    blocks: Vec<[usize; 7]>, // [dur_ticks, rf, gx, gy, gz, adc, ext]
    rfs: Vec<RfEntry>,
    traps: Vec<TrapEntry>,
    adcs: Vec<AdcEntry>,
    shapes: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
struct RfEntry {
    amp_hz: f64,
    mag_shape: usize,
    phase_shape: usize,
    center_us: f64,
    delay_us: usize,
    freq_hz: f64,
    phase_rad: f64,
    use_char: char,
}

#[derive(Clone, Debug)]
struct TrapEntry {
    amp_hz_m: f64,
    rise_us: usize,
    flat_us: usize,
    fall_us: usize,
    delay_us: usize,
}

#[derive(Clone, Debug)]
struct AdcEntry {
    num: usize,
    dwell_ns: usize,
    delay_us: usize,
    freq_hz: f64,
    phase_rad: f64,
}

impl Default for PulseqBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PulseqBuilder {
    pub fn new() -> Self {
        let mut definitions = BTreeMap::new();
        definitions.insert("AdcRasterTime".into(), "1e-6".into());
        definitions.insert("BlockDurationRaster".into(), "1e-5".into());
        definitions.insert("GradientRasterTime".into(), "1e-5".into());
        definitions.insert("RadiofrequencyRasterTime".into(), "1e-5".into());
        definitions.insert("VoxelSize".into(), "0.002 0.002 0.002".into());
        Self {
            definitions,
            blocks: Vec::new(),
            rfs: Vec::new(),
            traps: Vec::new(),
            adcs: Vec::new(),
            shapes: Vec::new(),
        }
    }

    pub fn set_def(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.definitions.insert(key.into(), value.into());
    }

    pub fn add_shape(&mut self, samples: Vec<f64>) -> usize {
        self.shapes.push(samples);
        self.shapes.len()
    }

    /// Add a constant unit shape of `n` samples (efficiently stored uncompressed or compactly).
    pub fn add_rect_shape(&mut self, n: usize) -> usize {
        self.add_shape(vec![1.0; n.max(1)])
    }

    /// Add a zero-phase shape of `n` samples.
    pub fn add_zero_shape(&mut self, n: usize) -> usize {
        self.add_shape(vec![0.0; n.max(1)])
    }

    /// Add a Hamming-windowed sinc shape (normalized to peak 1.0, `time_bw` product).
    pub fn add_sinc_shape(&mut self, n: usize, time_bw: f64) -> usize {
        let n = n.max(4);
        let mut v = Vec::with_capacity(n);
        let mut peak = 0.0_f64;
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64 - 0.5;
            let x = PI * time_bw * u;
            let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
            let win = 0.54 + 0.46 * (2.0 * PI * u).cos();
            let val = sinc * win;
            peak = peak.max(val.abs());
            v.push(val);
        }
        if peak > 0.0 {
            for x in &mut v {
                *x /= peak;
            }
        }
        self.add_shape(v)
    }

    /// Add an RF pulse event and return its 1-based Pulseq ID.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rf(
        &mut self,
        amp_hz: f64,
        mag_shape: usize,
        phase_shape: usize,
        center_us: f64,
        delay_us: usize,
        freq_hz: f64,
        phase_rad: f64,
        use_char: char,
    ) -> usize {
        self.rfs.push(RfEntry {
            amp_hz,
            mag_shape,
            phase_shape,
            center_us,
            delay_us,
            freq_hz,
            phase_rad,
            use_char,
        });
        self.rfs.len()
    }

    /// Add a hard block RF pulse for a given flip angle (degrees) and duration (us, multiple of 10).
    pub fn add_hard_rf(
        &mut self,
        flip_deg: f64,
        dur_us: usize,
        phase_rad: f64,
        freq_hz: f64,
        use_char: char,
    ) -> usize {
        let n = (dur_us / 10).max(1);
        let dur_s = n as f64 * RF_RASTER;
        let amp_hz = (flip_deg / 360.0) / dur_s;
        let mag = self.add_rect_shape(n);
        let ph = self.add_zero_shape(n);
        self.add_rf(amp_hz, mag, ph, 0.5 * (n * 10) as f64, 0, freq_hz, phase_rad, use_char)
    }

    /// Add a trapezoid gradient event (times in us, multiples of 10) and return its 1-based ID.
    pub fn add_trap(
        &mut self,
        amp_hz_m: f64,
        rise_us: usize,
        flat_us: usize,
        fall_us: usize,
        delay_us: usize,
    ) -> usize {
        self.traps.push(TrapEntry { amp_hz_m, rise_us, flat_us, fall_us, delay_us });
        self.traps.len()
    }

    /// Add an ADC readout event and return its 1-based ID.
    pub fn add_adc(
        &mut self,
        num: usize,
        dwell_ns: usize,
        delay_us: usize,
        freq_hz: f64,
        phase_rad: f64,
    ) -> usize {
        self.adcs.push(AdcEntry { num, dwell_ns, delay_us, freq_hz, phase_rad });
        self.adcs.len()
    }

    /// Append a block (`dur_us` rounded up to 10 us ticks; 0 means unused event on that channel).
    pub fn add_block(
        &mut self,
        dur_us: usize,
        rf: usize,
        gx: usize,
        gy: usize,
        gz: usize,
        adc: usize,
    ) {
        let ticks = dur_us.div_ceil(10).max(1);
        self.blocks.push([ticks, rf, gx, gy, gz, adc, 0]);
    }

    /// Append an empty block, or nothing if no time is left.
    fn wait(&mut self, dur_us: usize) {
        if dur_us > 0 {
            self.add_block(dur_us, 0, 0, 0, 0, 0);
        }
    }

    /// Render a complete, MD5-signed Pulseq 1.5.0 `.seq` text document.
    pub fn build_signed(&self) -> String {
        let mut body = String::new();
        body.push_str("# Generated by vlab Pulseq 1.5.0 writer\n\n");
        body.push_str("[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n");
        body.push_str("[DEFINITIONS]\n");
        for (k, v) in &self.definitions {
            let _ = writeln!(body, "{k} {v}");
        }
        body.push_str("\n[BLOCKS]\n");
        for (i, b) in self.blocks.iter().enumerate() {
            let _ = writeln!(
                body,
                "{} {} {} {} {} {} {} {}",
                i + 1,
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                b[6]
            );
        }
        if !self.rfs.is_empty() {
            body.push_str("\n[RF]\n");
            for (i, r) in self.rfs.iter().enumerate() {
                let _ = writeln!(
                    body,
                    "{} {:.6} {} {} 0 {:.3} {} 0 0 {:.6} {:.6} {}",
                    i + 1,
                    r.amp_hz,
                    r.mag_shape,
                    r.phase_shape,
                    r.center_us,
                    r.delay_us,
                    r.freq_hz,
                    r.phase_rad,
                    r.use_char
                );
            }
        }
        if !self.traps.is_empty() {
            body.push_str("\n[TRAP]\n");
            for (i, t) in self.traps.iter().enumerate() {
                let _ = writeln!(
                    body,
                    "{} {:.6} {} {} {} {}",
                    i + 1,
                    t.amp_hz_m,
                    t.rise_us,
                    t.flat_us,
                    t.fall_us,
                    t.delay_us
                );
            }
        }
        if !self.adcs.is_empty() {
            body.push_str("\n[ADC]\n");
            for (i, a) in self.adcs.iter().enumerate() {
                let _ = writeln!(
                    body,
                    "{} {} {} {} 0 0 {:.6} {:.6} 0",
                    i + 1,
                    a.num,
                    a.dwell_ns,
                    a.delay_us,
                    a.freq_hz,
                    a.phase_rad
                );
            }
        }
        if !self.shapes.is_empty() {
            body.push_str("\n[SHAPES]\n");
            for (i, s) in self.shapes.iter().enumerate() {
                let _ = writeln!(body, "\nshape_id {}\nnum_samples {}", i + 1, s.len());
                for &v in s {
                    let _ = writeln!(body, "{v:.8}");
                }
            }
        }
        // Pulseq MD5 signature covers all bytes strictly before `\n[SIGNATURE]`.
        let hash = Md5::digest(body.as_bytes());
        let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        let _ = write!(body, "\n[SIGNATURE]\nType md5\nHash {hex}\n");
        body
    }
}

/// Built-in MRI sequence templates generated directly in Rust as signed Pulseq 1.5.0 files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateKind {
    Gre,
    Se,
    Tse,
    Bssfp,
    Epi,
    Mp2rage,
    Flair,
    Cest,
    Press,
}

/// Parameters controlling a built-in Pulseq template sequence.
#[derive(Clone, Debug)]
pub struct TemplateParams {
    pub kind: TemplateKind,
    pub tr_ms: f64,
    pub te_ms: f64,
    pub ti_ms: f64,
    pub flip_deg: f64,
    pub matrix: usize,
    pub fov_mm: f64,
    pub echo_train: usize,
    pub rf_spoiling: bool,
    pub field_t: f64,
}

impl Default for TemplateParams {
    fn default() -> Self {
        Self {
            kind: TemplateKind::Gre,
            tr_ms: 20.0,
            te_ms: 5.0,
            ti_ms: 900.0,
            flip_deg: 15.0,
            matrix: 16,
            fov_mm: 192.0,
            echo_train: 4,
            rf_spoiling: true,
            field_t: 7.0,
        }
    }
}

impl TemplateParams {
    /// The times and angle that fit this kind.
    pub fn for_kind(kind: TemplateKind) -> Self {
        let tr_ms = match kind {
            TemplateKind::Tse => 100.0,
            TemplateKind::Mp2rage | TemplateKind::Flair => 5000.0,
            _ => 20.0,
        };
        Self { kind, tr_ms, ..Self::default() }
    }
}

/// `ms` in whole microseconds. The template divides this time in parts of `step_us`, which keeps
/// every block on the raster of 10 us.
fn on_raster(name: &str, ms: f64, step_us: usize) -> Result<usize, Error> {
    let us = ms * 1e3;
    let steps = (us / step_us as f64).round();
    if !(us.is_finite() && us > 0.0 && (us - steps * step_us as f64).abs() < 1e-3) {
        let step = step_us as f64 * 1e-3;
        return Err(Kind::Usage.error(format!("{name} must be a positive multiple of {step} ms")));
    }
    Ok(steps as usize * step_us)
}

/// What is left of `asked` after `used`. `share` parts of the named time have this length.
fn left(name: &str, asked: usize, used: usize, share: usize) -> Result<usize, Error> {
    asked.checked_sub(used).ok_or_else(|| {
        let least = (used * share) as f64 * 1e-3;
        Kind::Usage.error(format!("{name} is too short for this template: at least {least} ms"))
    })
}

/// Generate a valid, signed Pulseq 1.5.0 `.seq` string for the requested MRI template.
pub fn generate_template(p: &TemplateParams) -> Result<String, Error> {
    if !(p.flip_deg.is_finite() && p.flip_deg > 0.0 && p.flip_deg <= 180.0) {
        return Err(Kind::Usage.error("flip_deg must lie in (0, 180]"));
    }
    if p.matrix == 0 || p.matrix > 512 || !p.fov_mm.is_finite() || p.fov_mm <= 0.0 {
        return Err(Kind::Usage.error("matrix must be in 1..=512 and fov_mm positive"));
    }
    let mut b = PulseqBuilder::new();
    let fov_m = p.fov_mm * 1e-3;
    let dx_m = fov_m / p.matrix as f64;
    b.set_def("FOV", format!("{fov_m:.6} {fov_m:.6} 0.005"));
    b.set_def("VoxelSize", format!("{dx_m:.6} {dx_m:.6} 0.005"));
    b.set_def("Name", format!("{:?}", p.kind).to_lowercase());

    let n_pe = p.matrix;
    let dk = 1.0 / fov_m; // cycles/m per phase step
    let ro_dur_us = (n_pe * 20).max(320); // 20 us dwell -> 50 kHz BW
    let ro_dwell_ns = (ro_dur_us * 1000) / n_pe;
    let ro_amp = (n_pe as f64 * dk) / (ro_dur_us as f64 * 1e-6);
    let rise = 100usize;
    let pre_flat = 400usize;
    let pre_dur = 2 * rise + pre_flat;
    // The ramp up counts too: without it the echo comes early and bSSFP is not balanced.
    let pre_area = 0.5 * ro_amp * ((ro_dur_us + rise) as f64 * 1e-6);
    let pre_amp = -pre_area / ((rise + pre_flat) as f64 * 1e-6);
    let rf_dur = 200usize;
    let ro_block = 2 * rise + ro_dur_us;
    let ro_center = rise + ro_dur_us / 2;

    match p.kind {
        TemplateKind::Gre | TemplateKind::Bssfp => {
            let gx_ro = b.add_trap(ro_amp, rise, ro_dur_us, rise, 0);
            let gx_pre = b.add_trap(pre_amp, rise, pre_flat, rise, 0);
            let gz_spoil = if p.kind == TemplateKind::Gre {
                Some(b.add_trap(4.0 / (0.005 * 1e-3), rise, 800, rise, 0))
            } else {
                None
            };
            let adc = b.add_adc(n_pe, ro_dwell_ns, rise, 0.0, 0.0);
            let end_dur = if p.kind == TemplateKind::Bssfp { pre_dur } else { 2 * rise + 800 };
            let gap = left(
                "the echo time",
                on_raster("the echo time", p.te_ms, 10)?,
                rf_dur / 2 + pre_dur + ro_center,
                1,
            )?;
            let tr_rem = left(
                "the repetition time",
                on_raster("the repetition time", p.tr_ms, 10)?,
                rf_dur + pre_dur + gap + ro_block + end_dur,
                1,
            )?;
            for pe in 0..n_pe {
                let ky = (pe as f64 - (n_pe as f64 / 2.0)) * dk;
                let gy_amp = ky / ((rise + pre_flat) as f64 * 1e-6);
                let gy_pre = b.add_trap(gy_amp, rise, pre_flat, rise, 0);
                let phase_rad = if p.kind == TemplateKind::Bssfp {
                    if pe % 2 == 1 { PI } else { 0.0 }
                } else if p.rf_spoiling {
                    let n = pe as f64;
                    (117.0_f64.to_radians() * 0.5 * n * (n + 1.0)).rem_euclid(2.0 * PI)
                } else {
                    0.0
                };
                let rf = b.add_hard_rf(p.flip_deg, rf_dur, phase_rad, 0.0, 'e');
                let adc_line = if phase_rad != 0.0 {
                    b.add_adc(n_pe, ro_dwell_ns, rise, 0.0, phase_rad)
                } else {
                    adc
                };
                b.add_block(rf_dur, rf, 0, 0, 0, 0);
                b.add_block(pre_dur, 0, gx_pre, gy_pre, 0, 0);
                b.wait(gap);
                b.add_block(ro_block, 0, gx_ro, 0, 0, adc_line);
                if p.kind == TemplateKind::Bssfp {
                    let gy_rew = b.add_trap(-gy_amp, rise, pre_flat, rise, 0);
                    b.add_block(pre_dur, 0, gx_pre, gy_rew, 0, 0);
                } else if let Some(sp) = gz_spoil {
                    b.add_block(end_dur, 0, 0, 0, sp, 0);
                }
                b.wait(tr_rem);
            }
        }
        TemplateKind::Se | TemplateKind::Tse => {
            let etl = if p.kind == TemplateKind::Tse { p.echo_train.clamp(1, n_pe) } else { 1 };
            let gx_ro = b.add_trap(ro_amp, rise, ro_dur_us, rise, 0);
            let gx_pre = b.add_trap(-pre_amp, rise, pre_flat, rise, 0); // positive prephaser before 180
            let adc = b.add_adc(n_pe, ro_dwell_ns, rise, 0.0, 0.0);
            let half_te = on_raster("the echo time", p.te_ms, 20)? / 2;
            // From a pulse to the next one, and from a refocusing pulse to the middle of the readout.
            let around = left("the echo time", half_te, rf_dur / 2 + pre_dur + ro_center, 2)?;
            let before = left("the echo time", half_te, rf_dur + pre_dur, 2)?;
            let tr_rem = left(
                "the repetition time",
                on_raster("the repetition time", p.tr_ms, 10)?,
                half_te * (1 + 2 * etl),
                1,
            )?;
            let rf90 = b.add_hard_rf(90.0, rf_dur, 0.0, 0.0, 'e');
            let rf180 = b.add_hard_rf(180.0, rf_dur, PI / 2.0, 0.0, 'r');
            let n_shots = n_pe.div_ceil(etl);
            for shot in 0..n_shots {
                b.add_block(rf_dur, rf90, 0, 0, 0, 0);
                b.add_block(pre_dur, 0, gx_pre, 0, 0, 0);
                b.wait(before);
                for echo in 0..etl {
                    let pe = shot * etl + echo;
                    if pe >= n_pe {
                        break;
                    }
                    b.add_block(rf_dur, rf180, 0, 0, 0, 0);
                    let ky = (pe as f64 - (n_pe as f64 / 2.0)) * dk;
                    let gy_amp = ky / ((rise + pre_flat) as f64 * 1e-6);
                    let gy_pre = b.add_trap(gy_amp, rise, pre_flat, rise, 0);
                    let gy_rew = b.add_trap(-gy_amp, rise, pre_flat, rise, 0);
                    b.wait(around);
                    b.add_block(pre_dur, 0, 0, gy_pre, 0, 0);
                    b.add_block(ro_block, 0, gx_ro, 0, 0, adc);
                    b.add_block(pre_dur, 0, 0, gy_rew, 0, 0);
                    b.wait(around);
                }
                b.wait(tr_rem);
            }
        }
        TemplateKind::Epi => {
            let rf = b.add_hard_rf(p.flip_deg, rf_dur, 0.0, 0.0, 'e');
            let gx_pos = b.add_trap(ro_amp, rise, ro_dur_us, rise, 0);
            let gx_neg = b.add_trap(-ro_amp, rise, ro_dur_us, rise, 0);
            let gx_pre = b.add_trap(pre_amp, rise, pre_flat, rise, 0);
            let ky_start = -(n_pe as f64 / 2.0) * dk;
            let gy_pre =
                b.add_trap(ky_start / ((rise + pre_flat) as f64 * 1e-6), rise, pre_flat, rise, 0);
            let blip_dur = 200usize;
            let gy_blip = b.add_trap(dk / (100.0 * 1e-6), 50, 50, 50, 0);
            let adc = b.add_adc(n_pe, ro_dwell_ns, rise, 0.0, 0.0);
            b.add_block(rf_dur, rf, 0, 0, 0, 0);
            b.add_block(pre_dur, 0, gx_pre, gy_pre, 0, 0);
            for pe in 0..n_pe {
                let gx = if pe % 2 == 0 { gx_pos } else { gx_neg };
                b.add_block(ro_block, 0, gx, 0, 0, adc);
                if pe + 1 < n_pe {
                    b.add_block(blip_dur, 0, 0, gy_blip, 0, 0);
                }
            }
        }
        TemplateKind::Mp2rage => {
            let inv = b.add_hard_rf(180.0, 1000, 0.0, 0.0, 'i');
            let exc = b.add_hard_rf(p.flip_deg.min(10.0), rf_dur, 0.0, 0.0, 'e');
            let adc = b.add_adc(4, 10_000, 0, 0.0, 0.0);
            // Both inversion times run from middle to middle; the second is twice the first.
            let ti = on_raster("the inversion time", p.ti_ms, 10)?;
            let first = left("the inversion time", ti, 500 + rf_dur / 2, 1)?;
            let second = left("the inversion time", ti, rf_dur + 2000, 1)?;
            let tr_rem = left(
                "the repetition time",
                on_raster("the repetition time", p.tr_ms, 10)?,
                500 + 2 * ti + rf_dur / 2 + 2000,
                1,
            )?;
            b.add_block(1000, inv, 0, 0, 0, 0);
            for gap in [first, second] {
                b.wait(gap);
                b.add_block(rf_dur, exc, 0, 0, 0, 0);
                b.add_block(2000, 0, 0, 0, 0, adc);
            }
            b.wait(tr_rem);
        }
        TemplateKind::Flair => {
            let inv = b.add_hard_rf(180.0, 1000, 0.0, 0.0, 'i');
            let rf90 = b.add_hard_rf(90.0, rf_dur, 0.0, 0.0, 'e');
            let rf180 = b.add_hard_rf(180.0, rf_dur, PI / 2.0, 0.0, 'r');
            let adc = b.add_adc(4, 10_000, 0, 0.0, 0.0);
            // The four samples last 40 us and the echo falls in their middle.
            let ti = on_raster("the inversion time", p.ti_ms, 10)?;
            let half_te = on_raster("the echo time", p.te_ms, 20)? / 2;
            let first = left("the inversion time", ti, 500 + rf_dur / 2, 1)?;
            let before = left("the echo time", half_te, rf_dur, 2)?;
            let after = left("the echo time", half_te, rf_dur / 2 + 20, 2)?;
            let tr_rem = left(
                "the repetition time",
                on_raster("the repetition time", p.tr_ms, 10)?,
                500 + ti + 2 * half_te - 20 + 1000,
                1,
            )?;
            b.add_block(1000, inv, 0, 0, 0, 0);
            b.wait(first);
            b.add_block(rf_dur, rf90, 0, 0, 0, 0);
            b.wait(before);
            b.add_block(rf_dur, rf180, 0, 0, 0, 0);
            b.wait(after);
            b.add_block(1000, 0, 0, 0, 0, adc);
            b.wait(tr_rem);
        }
        TemplateKind::Cest => {
            // Standard Z-spectrum saturation offsets (-5 to +5 ppm in 1 ppm steps).
            let mhz = p.field_t * vlab_primitives::GAMMA_HZ_PER_T * 1e-6;
            let offsets_ppm = [-5.0, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 5.0];
            b.set_def(
                "offsets_ppm",
                offsets_ppm.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" "),
            );
            let sat_dur = 20_000usize; // 20 ms saturation block
            let sat_n = sat_dur / 10;
            let mag = b.add_rect_shape(sat_n);
            let ph = b.add_zero_shape(sat_n);
            let amp_hz = 2.0e-6 * vlab_primitives::GAMMA_HZ_PER_T; // 2 uT CW saturation
            let adc = b.add_adc(1, 10_000, 0, 0.0, 0.0);
            for &ppm in &offsets_ppm {
                let rf = b.add_rf(amp_hz, mag, ph, 0.5 * sat_dur as f64, 0, ppm * mhz, 0.0, 'e');
                b.add_block(sat_dur, rf, 0, 0, 0, 0);
                b.add_block(100, 0, 0, 0, 0, adc);
            }
        }
        TemplateKind::Press => {
            let rf90 = b.add_hard_rf(90.0, rf_dur, 0.0, 0.0, 'e');
            let rf180 = b.add_hard_rf(180.0, rf_dur, PI / 2.0, 0.0, 'r');
            // Echoes at half and at the whole echo time; the readout starts at the second.
            let quarter = on_raster("the echo time", p.te_ms, 40)? / 4;
            let before = left("the echo time", quarter, rf_dur, 4)?;
            let adc = b.add_adc(64, 500_000, 0, 0.0, 0.0); // 64 pts @ 2 kHz BW
            b.add_block(rf_dur, rf90, 0, 0, 0, 0);
            b.wait(before);
            b.add_block(rf_dur, rf180, 0, 0, 0, 0);
            b.wait(2 * quarter - rf_dur);
            b.add_block(rf_dur, rf180, 0, 0, 0, 0);
            b.wait(quarter - rf_dur / 2);
            b.add_block(64 * 500, 0, 0, 0, 0, adc);
        }
    }
    Ok(b.build_signed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq;

    #[test]
    fn all_templates_generate_signed_parseable_pulseq_1_5() {
        for kind in [
            TemplateKind::Gre,
            TemplateKind::Se,
            TemplateKind::Tse,
            TemplateKind::Bssfp,
            TemplateKind::Epi,
            TemplateKind::Mp2rage,
            TemplateKind::Flair,
            TemplateKind::Cest,
            TemplateKind::Press,
        ] {
            let params = TemplateParams { matrix: 8, ..TemplateParams::for_kind(kind) };
            let text = generate_template(&params).unwrap();
            let parsed = seq::parse(&text, 7.0)
                .unwrap_or_else(|e| panic!("template {kind:?} failed to parse: {e}"));
            assert!(parsed.signed, "template {kind:?} signature did not verify");
            assert!(!parsed.blocks.is_empty());
        }
        // Adversarial invalid parameters refused cleanly
        assert!(
            generate_template(&TemplateParams { flip_deg: 0.0, ..Default::default() }).is_err()
        );
        assert!(generate_template(&TemplateParams { matrix: 0, ..Default::default() }).is_err());
    }

    /// Middle of every pulse and of every readout, in ms, and the duration of the file.
    fn times(p: &TemplateParams) -> (Vec<f64>, Vec<f64>, f64) {
        let s = seq::parse(&generate_template(p).unwrap(), 7.0).unwrap();
        let (mut now, mut pulses, mut reads) = (0.0, vec![], vec![]);
        for b in &s.blocks {
            if let Some(i) = b.rf {
                pulses.push(1e3 * (now + s.rf[i].delay + s.rf[i].center.unwrap()));
            }
            if let Some(i) = b.adc {
                let a = &s.adc[i];
                reads.push(1e3 * (now + a.delay + 0.5 * a.samples as f64 * a.dwell));
            }
            now += b.duration;
        }
        (pulses, reads, 1e3 * now)
    }

    fn close(got: f64, want: f64, what: &str) {
        assert!((got - want).abs() < 1e-6, "{what}: {got} ms instead of {want} ms");
    }

    #[test]
    fn echoes_pulses_and_repetitions_come_at_the_requested_times() {
        let with = |kind, te_ms, tr_ms| TemplateParams {
            te_ms,
            tr_ms,
            ti_ms: 800.0,
            ..TemplateParams::for_kind(kind)
        };
        // The gradient echo with a spoiler lasted 0.4 ms longer than its repetition time.
        for kind in [TemplateKind::Gre, TemplateKind::Bssfp] {
            let (pulses, reads, all) = times(&with(kind, 3.0, 12.0));
            close(reads[0] - pulses[0], 3.0, "echo time");
            close(pulses[1] - pulses[0], 12.0, "repetition time");
            close(all, 16.0 * 12.0, "duration");
        }
        // The readout stood 0.96 ms after the refocusing pulse, whatever the echo time.
        let (pulses, reads, _) = times(&with(TemplateKind::Se, 8.0, 30.0));
        close(pulses[1] - pulses[0], 4.0, "refocusing");
        close(reads[0] - pulses[0], 8.0, "echo time");
        close(pulses[2] - pulses[0], 30.0, "repetition time");
        let (pulses, reads, _) = times(&with(TemplateKind::Tse, 8.0, 60.0));
        for echo in 0..4 {
            close(pulses[1 + echo] - pulses[0], 4.0 + 8.0 * echo as f64, "refocusing");
            close(reads[echo] - pulses[0], 8.0 * (echo + 1) as f64, "echo time");
        }
        close(pulses[5] - pulses[0], 60.0, "repetition time");
        let (pulses, _, all) = times(&with(TemplateKind::Mp2rage, 5.0, 4000.0));
        close(pulses[1] - pulses[0], 800.0, "first inversion time");
        close(pulses[2] - pulses[0], 1600.0, "second inversion time");
        close(all, 4000.0, "repetition time");
        let (pulses, reads, all) = times(&with(TemplateKind::Flair, 90.0, 6000.0));
        close(pulses[1] - pulses[0], 800.0, "inversion time");
        close(pulses[2] - pulses[1], 45.0, "refocusing");
        close(reads[0] - pulses[1], 90.0, "echo time");
        close(all, 6000.0, "repetition time");
        let (pulses, reads, _) = times(&with(TemplateKind::Press, 30.0, 20.0));
        close(pulses[1] - pulses[0], 7.5, "first refocusing");
        close(pulses[2] - pulses[0], 22.5, "second refocusing");
        close(reads[0] - 16.0 - pulses[0], 30.0, "echo time");
    }

    #[test]
    fn balanced_gradients_cancel_and_the_middle_of_the_readout_is_the_middle_of_k_space() {
        let p = TemplateParams::for_kind(TemplateKind::Bssfp);
        let s = seq::parse(&generate_template(&p).unwrap(), 7.0).unwrap();
        let area = |w: &[(f64, f64)]| -> f64 {
            w.windows(2).map(|v| 0.5 * (v[0].1 + v[1].1) * (v[1].0 - v[0].0)).sum()
        };
        let second = s.blocks.iter().enumerate().filter(|(_, b)| b.rf.is_some()).nth(1).unwrap().0;
        for axis in 0..2 {
            let all: Vec<f64> = s.blocks[..second]
                .iter()
                .filter_map(|b| b.gradients[axis])
                .map(|g| area(&s.gradients[g]))
                .collect();
            let size: f64 = all.iter().map(|a| a.abs()).sum();
            let net: f64 = all.iter().sum();
            assert!(net.abs() < 1e-6 * size, "axis {axis}: {net} of {size} is left");
        }
        // The prephaser takes away half the readout, ramps included.
        let x: Vec<f64> = s.blocks[..second]
            .iter()
            .filter_map(|b| b.gradients[0])
            .map(|g| area(&s.gradients[g]))
            .collect();
        assert!((x[0] / x[1] + 0.5).abs() < 1e-6, "{x:?}");
    }

    #[test]
    fn times_that_do_not_fit_are_refused() {
        for (kind, te_ms, tr_ms, ti_ms, word) in [
            (TemplateKind::Gre, 0.5, 20.0, 900.0, "echo time is too short"),
            (TemplateKind::Gre, 5.0, 6.0, 900.0, "repetition time is too short"),
            (TemplateKind::Gre, 5.003, 20.0, 900.0, "multiple of 0.01 ms"),
            (TemplateKind::Se, 1.0, 20.0, 900.0, "at least 1.92 ms"),
            (TemplateKind::Tse, 5.0, 20.0, 900.0, "at least 22.5 ms"),
            (TemplateKind::Mp2rage, 5.0, 20.0, 900.0, "repetition time is too short"),
            (TemplateKind::Mp2rage, 5.0, 5000.0, 1.0, "inversion time is too short"),
            (TemplateKind::Flair, 5.0, 20.0, 900.0, "repetition time is too short"),
            (TemplateKind::Press, 0.4, 20.0, 900.0, "at least 0.8 ms"),
            (TemplateKind::Gre, f64::NAN, 20.0, 900.0, "positive multiple"),
            (TemplateKind::Gre, 5.0, -1.0, 900.0, "positive multiple"),
        ] {
            let p = TemplateParams { te_ms, tr_ms, ti_ms, ..TemplateParams::for_kind(kind) };
            let said = generate_template(&p).unwrap_err().to_string();
            assert!(said.contains(word), "{kind:?}: {said}");
        }
    }
}
