//! Multi-channel parallel transmit (pTx) reader for Pulseq files (2..=64 channels: 2, 4, 8, 16,
//! 32, etc.). Never pass the truncated single-channel timing representation of a dynamic pTx file
//! to an ordinary single-channel signal calculation or safety assessment.
use super::*;
use std::collections::BTreeSet;

/// Complex per-channel RF drive `[re, im]` across all `N` transmit channels at one time step.
pub type Channels = Vec<[f64; 2]>;
/// Maximum pTx transmit channels supported in Pulseq repeated waveforms or `RF_SHIMS`.
pub const MAX_PTX_CHANNELS: usize = 64;
// Each expanded time sample across channels stays bounded in RAM.
pub const MAX_STEPS: usize = 1 << 18;

/// One RF event's multi-channel drive waveform in Hz (gamma * B1_channel).
#[derive(Clone, Debug)]
pub struct BlockDrive {
    pub block_start_s: f64,
    pub delay_s: f64,
    pub dt_s: f64,
    pub channels: usize,
    /// Flattened row-major complex drive `[sample * channels + ch]`, in Hz.
    pub hz: Vec<[f64; 2]>,
}

#[derive(Default)]
pub(super) struct Selection {
    pub(super) block: usize,
    line: usize,
    gamma_hz_per_t: Option<f64>,
    dynamic: Option<Vec<Channels>>,
    weights: Option<Channels>,
    /// Read every pulse instead of one block: for the local SAR, never for a signal.
    every: Option<Every>,
}

#[derive(Default)]
struct Every {
    /// Index of the RF event per line of the file.
    index: BTreeMap<usize, usize>,
    dynamic: BTreeMap<usize, Vec<Channels>>,
    /// The shim of each block with a pulse, if it has one.
    weights: Vec<Option<Channels>>,
}

/// What the channels do in every block.
pub struct Drives {
    pub sequence: Sequence,
    /// Per RF event, in Hz per channel and time sample, for events with repeated per-channel waveforms.
    pub dynamic: BTreeMap<usize, Vec<Channels>>,
    /// Per block, the complex weights of RF_SHIMS on the common waveform.
    pub weights: Vec<Option<Channels>>,
    /// Detected pTx channel count (`1` for single-channel files, `2..=64` for pTx files).
    pub channels: usize,
}

pub struct Shot {
    pub sequence: Sequence,
    pub block: usize,
    pub channels: usize,
    pub hz: Vec<Channels>,
}

/// Roos et al., doi:10.1002/mrm.30601, §2.1.1, generalized to arbitrary `N` (`2..=64`) transmit
/// channels. Detects a common uniform midpoint grid repeated identically `N` times and returns
/// `Some((N, step_in_rf_rasters))`. Strictly increasing grids return `Ok(None)` (single-channel).
pub(super) fn repeated_dwell(t: &[f64], n: usize) -> Result<Option<(usize, f64)>, String> {
    if t.windows(2).all(|p| p[0] < p[1]) {
        return Ok(None);
    }
    if t.len() != n || n < 2 {
        return Err("invalid repeated pTx RF time axis".into());
    }
    let m = t.windows(2).position(|p| p[1] <= p[0]).map_or(n, |i| i + 1);
    if m == 0 || !n.is_multiple_of(m) {
        return Err("expected equally sized repeated pTx RF time axes".into());
    }
    let channels = n / m;
    if !(2..=MAX_PTX_CHANNELS).contains(&channels) {
        return Err(format!(
            "unsupported pTx channel count {channels} (expected 2..={MAX_PTX_CHANNELS})"
        ));
    }
    let step = if m == 1 { 2.0 * t[0] } else { t[1] - t[0] };
    if !step.is_finite()
        || step <= 0.0
        || t.iter()
            .enumerate()
            .any(|(i, &v)| (v - ((i % m) as f64 + 0.5) * step).abs() > 1e-6 * step)
    {
        return Err(format!("expected {channels} identical uniform pTx RF midpoint grids"));
    }
    Ok(Some((channels, step)))
}

impl Selection {
    /// Identify just the selected RF row before decompressing the pulses.
    pub(super) fn select(&mut self, blocks: &Rows, rf: &Rows) -> Result<(), String> {
        if let Some(every) = &mut self.every {
            every.index = rf.iter().enumerate().map(|(i, row)| (row.0, i)).collect();
            return Ok(());
        }
        let row = blocks.get(self.block).ok_or("pTx block outside sequence")?;
        let mut f = Fields::new(*row);
        f.id()?;
        f.id()?;
        let id = f.id()?;
        if id == 0 {
            return Err("no RF in selected pTx block".into());
        }
        for &row in rf {
            if Fields::new(row).id()? == id {
                self.line = row.0;
                return Ok(());
            }
        }
        Err("unknown RF in selected pTx block".into())
    }

    pub(super) fn capture(
        &mut self,
        line: usize,
        b1: &[(f64, f64)],
        channels: usize,
    ) -> Result<(), String> {
        if self.every.is_none() && self.line != line {
            return Ok(());
        }
        if !(2..=MAX_PTX_CHANNELS).contains(&channels) || !b1.len().is_multiple_of(channels) {
            return Err(format!("invalid pTx waveform channel layout ({channels} channels)"));
        }
        let n = b1.len() / channels;
        if n > MAX_STEPS {
            return Err("too many time samples in selected pTx pulse".into());
        }
        let gamma = self.gamma_hz_per_t.unwrap_or(GAMMA_HZ_PER_T);
        let drive: Vec<Channels> = (0..n)
            .map(|j| {
                (0..channels)
                    .map(|c| {
                        let (x, y) = b1[c * n + j];
                        [x * gamma, y * gamma]
                    })
                    .collect()
            })
            .collect();
        match &mut self.every {
            Some(every) => {
                every.dynamic.insert(every.index[&line], drive);
            }
            None => self.dynamic = Some(drive),
        }
        Ok(())
    }

    /// Whether the reader must look at the extensions of this block.
    pub(super) fn wants(&self, block: usize) -> bool {
        self.every.is_some() || self.block == block
    }

    /// Keep the shim of this block and start afresh for the next one.
    pub(super) fn next_block(&mut self, rf: Option<usize>) -> Result<(), String> {
        let Some(every) = &mut self.every else { return Ok(()) };
        let weights = self.weights.take();
        if weights.is_some() && rf.is_some_and(|i| every.dynamic.contains_key(&i)) {
            return Err("multiple or conflicting pTx instructions".into());
        }
        every.weights.push(weights);
        Ok(())
    }

    /// The RF_SHIMS weights in Pulseq 1.5.1 apply only to their own block (1..=64 channels).
    pub(super) fn shims(
        &mut self,
        payloads: &Payloads,
        mut link: Option<usize>,
        index: &BTreeMap<usize, usize>,
        events: &[(usize, usize, usize)],
    ) -> Result<(), String> {
        let mut visited = BTreeSet::new();
        while let Some(i) = link {
            if !visited.insert(i) {
                return Err("cycle in pTx extension chain".into());
            }
            let (kind, reference, next) = events[i];
            if payloads.kinds.get(&kind) == Some(&ExtensionKind::Shim) {
                if self.weights.is_some() || self.dynamic.is_some() {
                    return Err("multiple or conflicting pTx instructions".into());
                }
                let mut f = Fields::new(payloads.shims[&reference]);
                f.id()?;
                let n_ch = f.id()?;
                if !(1..=MAX_PTX_CHANNELS).contains(&n_ch) {
                    return Err(format!(
                        "invalid RF_SHIMS channel count {n_ch} (expected 1..={MAX_PTX_CHANNELS})"
                    ));
                }
                let mut weights = Vec::with_capacity(n_ch);
                for _ in 0..n_ch {
                    let (amplitude, phase) = (f.num()?, f.num()?);
                    if amplitude < 0.0 {
                        return Err("negative RF_SHIMS magnitude".into());
                    }
                    weights.push([amplitude * phase.cos(), amplitude * phase.sin()]);
                }
                f.end()?;
                self.weights = Some(weights);
            }
            link = if next == 0 {
                None
            } else {
                Some(*index.get(&next).ok_or("missing pTx extension link")?)
            };
        }
        Ok(())
    }
}

/// Every pulse of the file with the drive of its channels. For dynamic pTx RF events, the sequence
/// itself stores only the first channel's timeline in `rf[i]` while `dynamic` and
/// `sequence.ptx_rf_waves` hold all `N` channels.
pub fn drives(text: &str, field: f64) -> Result<Drives, Error> {
    drives_for_nucleus(text, field, crate::Nucleus::H1)
}

/// Like [`drives`], converting Pulseq RF/gradient frequencies using `nucleus`'s gyromagnetic ratio.
pub fn drives_for_nucleus(
    text: &str,
    field: f64,
    nucleus: crate::Nucleus,
) -> Result<Drives, Error> {
    drives_for_nucleus_checked(text, field, nucleus, false)
}

/// Internal helper that also supports `accept_changed` for [`crate::seq::given`].
pub(super) fn drives_for_nucleus_checked(
    text: &str,
    field: f64,
    nucleus: crate::Nucleus,
    accept_changed: bool,
) -> Result<Drives, Error> {
    let gamma = nucleus.gamma_hz_per_t()?;
    let mut tx = Selection {
        every: Some(Every::default()),
        gamma_hz_per_t: Some(gamma),
        ..Default::default()
    };
    let mut sequence = read_with_gamma(text, field, gamma, Some(&mut tx), accept_changed)
        .map_err(|e| Kind::File.error(e))?;
    sequence.nucleus = nucleus;
    let Every { dynamic, weights, .. } = tx.every.expect("set above");
    if weights.iter().any(Option::is_some) && sequence.version < (1, 5, 1) {
        return Err(Kind::Refused.error("RF_SHIMS needs Pulseq 1.5.1"));
    }
    let mut detected: Option<usize> = None;
    for (&rf_idx, d) in &dynamic {
        if let Some(first) = d.first() {
            let ch = first.len();
            if let Some(prev) = detected
                && prev != ch
            {
                return Err(Kind::File.error(format!(
                    "inconsistent pTx channel counts across pulses ({prev} vs {ch})"
                )));
            }
            detected = Some(ch);
            // Store per-channel complex B1 waveforms in tesla directly on `sequence.ptx_rf_waves`
            // so pTx-aware solvers (`vlab-image`, `vlab-autodiff`) can consume dynamic pTx natively.
            let inv_g = 1.0 / gamma;
            let mut per_ch = vec![Vec::with_capacity(d.len()); ch];
            for row in d {
                for (c, &[hx, hy]) in row.iter().enumerate() {
                    per_ch[c].push((hx * inv_g, hy * inv_g));
                }
            }
            sequence.ptx_rf_waves.insert(rf_idx, per_ch);
        }
    }
    for w in weights.iter().flatten() {
        let ch = w.len();
        if let Some(prev) = detected
            && prev != ch
        {
            return Err(Kind::File.error(format!(
                "inconsistent pTx channel counts across RF_SHIMS ({prev} vs {ch})"
            )));
        }
        detected = Some(ch);
    }
    let channels = detected.unwrap_or(1);
    Ok(Drives { sequence, dynamic, weights, channels })
}

/// Parse a Pulseq file (single-channel, static `RF_SHIMS`, or dynamic 2..=64-channel repeated-time
/// pTx) for `1H`, populating `Sequence::ptx_rf_waves` for any dynamic pTx RF events.
///
/// Only pass the returned `Sequence` to pTx-aware solvers (`vlab-image`, `vlab-autodiff`).
pub fn parse_ptx(text: &str, field: f64) -> Result<Sequence, Error> {
    parse_ptx_for_nucleus(text, field, crate::Nucleus::H1)
}

/// Like [`parse_ptx`], converting Pulseq RF/gradient frequencies for `nucleus`.
pub fn parse_ptx_for_nucleus(
    text: &str,
    field: f64,
    nucleus: crate::Nucleus,
) -> Result<Sequence, Error> {
    Ok(drives_for_nucleus(text, field, nucleus)?.sequence)
}

pub fn shot(text: &str, field: f64, number: usize) -> Result<Shot, Error> {
    shot_for_nucleus(text, field, number, crate::Nucleus::H1)
}

/// Like [`shot`], converting Pulseq RF/gradient frequencies for any NMR [`crate::Nucleus`].
pub fn shot_for_nucleus(
    text: &str,
    field: f64,
    number: usize,
    nucleus: crate::Nucleus,
) -> Result<Shot, Error> {
    let gamma = nucleus.gamma_hz_per_t()?;
    let block = number.checked_sub(1).ok_or_else(|| Kind::Usage.error("blocks start at 1"))?;
    let mut tx = Selection { block, gamma_hz_per_t: Some(gamma), ..Default::default() };
    let mut sequence = read_with_gamma(text, field, gamma, Some(&mut tx), false)
        .map_err(|e| Kind::File.error(e))?;
    sequence.nucleus = nucleus;
    let event = &sequence.rf[sequence.blocks[block].rf.expect("validated transmit block")];
    if event.rf.b1.len() > MAX_STEPS {
        return Err(Kind::Refused.error("too many time samples in selected pTx pulse"));
    }
    if sequence.blocks[block].adc.is_some()
        || !matches!(event.use_, RfUse::Excitation | RfUse::Undefined)
    {
        return Err(Kind::Refused.error("expected a pTx excitation without simultaneous ADC"));
    }
    let (channels, hz) = match (tx.dynamic, tx.weights) {
        (Some(drive), None) => {
            let ch = drive.first().map_or(0, Vec::len);
            (ch, drive)
        }
        (None, Some(weights)) if sequence.version >= (1, 5, 1) => {
            let ch = weights.len();
            let hz = event
                .rf
                .b1
                .iter()
                .map(|&(x, y)| {
                    weights
                        .iter()
                        .map(|&[a, b]| [(x * a - y * b) * gamma, (x * b + y * a) * gamma])
                        .collect()
                })
                .collect();
            (ch, hz)
        }
        _ => {
            return Err(Kind::Refused.error(
                "expected repeated multi-channel RF waveforms or block-local RF_SHIMS in Pulseq 1.5.1",
            ));
        }
    };
    Ok(Shot { sequence, block, channels, hz })
}

/// Reads a complete Pulseq cycle and extracts multi-channel RF drive waveforms (in Hz)
/// for every RF block, supporting arbitrary N-channel (`2..=64`) dynamic pulses, Pulseq 1.5.1
/// `RF_SHIMS`, and single-channel sequences (when `channels == 1`).
pub fn cycle_drives(
    text: &str,
    field: f64,
    channels: usize,
) -> Result<(Sequence, Vec<BlockDrive>), Error> {
    cycle_drives_with_defaults(text, field, channels, None)
}

/// Like [`cycle_drives`], with optional per-channel default weights (e.g. CP mode) for RF blocks
/// that do not specify dynamic waveforms or `RF_SHIMS`.
pub fn cycle_drives_with_defaults(
    text: &str,
    field: f64,
    channels: usize,
    default_weights: Option<&[[f64; 2]]>,
) -> Result<(Sequence, Vec<BlockDrive>), Error> {
    cycle_drives_with_defaults_for_nucleus(
        text,
        field,
        crate::Nucleus::H1,
        channels,
        default_weights,
    )
}

/// Like [`cycle_drives_with_defaults`], parsing physical RF/gradients for `nucleus`.
pub fn cycle_drives_with_defaults_for_nucleus(
    text: &str,
    field: f64,
    nucleus: crate::Nucleus,
    channels: usize,
    default_weights: Option<&[[f64; 2]]>,
) -> Result<(Sequence, Vec<BlockDrive>), Error> {
    let gamma = nucleus.gamma_hz_per_t()?;
    let Drives { sequence, dynamic, weights, .. } = drives_for_nucleus(text, field, nucleus)?;
    let mut drives = Vec::new();
    let mut t_block = 0.0;
    for (bi, block) in sequence.blocks.iter().enumerate() {
        if let Some(rf_idx) = block.rf {
            let event = &sequence.rf[rf_idx];
            let dynamic = dynamic.get(&rf_idx);
            let weights = weights[bi].as_ref();
            let hz: Vec<[f64; 2]> = match (channels, dynamic, weights, default_weights) {
                (ch, Some(drive), None, _) if drive.first().is_some_and(|row| row.len() == ch) => {
                    let mut flat = Vec::with_capacity(drive.len() * ch);
                    for row in drive {
                        flat.extend_from_slice(row);
                    }
                    flat
                }
                (ch, None, Some(w), _) if w.len() == ch && sequence.version >= (1, 5, 1) => {
                    let mut flat = Vec::with_capacity(event.rf.b1.len() * ch);
                    for &(x, y) in &event.rf.b1 {
                        for &[a, b] in w {
                            flat.push([(x * a - y * b) * gamma, (x * b + y * a) * gamma]);
                        }
                    }
                    flat
                }
                (1, None, None, None) if !sequence.parallel_transmit => {
                    event.rf.b1.iter().map(|&(x, y)| [x * gamma, y * gamma]).collect()
                }
                (ch, None, None, Some(w)) if w.len() == ch => {
                    let mut flat = Vec::with_capacity(event.rf.b1.len() * ch);
                    for &(x, y) in &event.rf.b1 {
                        for &[a, b] in w {
                            flat.push([(x * a - y * b) * gamma, (x * b + y * a) * gamma]);
                        }
                    }
                    flat
                }
                _ => {
                    return Err(Kind::Refused.error(format!(
                        "block {}: RF block does not provide {channels}-channel pTx drive",
                        bi + 1
                    )));
                }
            };
            drives.push(BlockDrive {
                block_start_s: t_block,
                delay_s: event.delay,
                dt_s: event.rf.dt,
                channels,
                hz,
            });
        }
        t_block += block.duration;
    }
    Ok((sequence, drives))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptx_seq_with_channels(n_ch: usize) -> String {
        let mut s = String::from(
            "[VERSION]\nmajor 1\nminor 5\nrevision 1\n\n\
             [DEFINITIONS]\nAdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n\
             GradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n\n\
             [BLOCKS]\n1 10 1 0 0 0 0 0\n\n\
             [RF]\n1 100 1 2 3 0.0 0 0 0 0 0 e\n\n\
             [SHAPES]\n",
        );
        // 4 samples per channel repeated n_ch times
        let per_ch = 4usize;
        let total = per_ch * n_ch;
        s.push_str(&format!("shape_id 1\nnum_samples {total}\n"));
        for c in 0..n_ch {
            let amp = (c + 1) as f64 / n_ch as f64;
            for _ in 0..per_ch {
                s.push_str(&format!("{amp:.6}\n"));
            }
        }
        s.push_str(&format!("\nshape_id 2\nnum_samples {total}\n"));
        for c in 0..n_ch {
            let ph = c as f64 / (n_ch as f64 * 4.0);
            for _ in 0..per_ch {
                s.push_str(&format!("{ph:.6}\n"));
            }
        }
        s.push_str(&format!("\nshape_id 3\nnum_samples {total}\n"));
        for _ in 0..n_ch {
            for k in 0..per_ch {
                s.push_str(&format!("{:.1}\n", k as f64 + 0.5));
            }
        }
        s
    }

    #[test]
    fn dynamic_ptx_supports_arbitrary_channel_counts() {
        for n_ch in [2usize, 4, 8, 16, 32] {
            let text = ptx_seq_with_channels(n_ch);
            let d = drives(&text, 7.0).unwrap_or_else(|e| panic!("drives failed for {n_ch}: {e}"));
            assert_eq!(d.channels, n_ch);
            assert!(d.sequence.parallel_transmit);
            let wave = d.dynamic.get(&0).expect("dynamic pulse present");
            assert_eq!(wave.len(), 4);
            assert_eq!(wave[0].len(), n_ch);
            // Verify channel magnitudes increase linearly 1/N .. 1.0 * 100 Hz
            let mag0 = wave[0][0][0].hypot(wave[0][0][1]);
            let mag_last = wave[0][n_ch - 1][0].hypot(wave[0][n_ch - 1][1]);
            assert!((mag0 - 100.0 / n_ch as f64).abs() < 1e-4, "n_ch={n_ch} mag0={mag0}");
            assert!((mag_last - 100.0).abs() < 1e-4, "n_ch={n_ch} mag_last={mag_last}");

            let (_seq, blk_drives) = cycle_drives(&text, 7.0, n_ch).expect("cycle_drives");
            assert_eq!(blk_drives.len(), 1);
            assert_eq!(blk_drives[0].channels, n_ch);
            assert_eq!(blk_drives[0].hz.len(), 4 * n_ch);

            let sh = shot(&text, 7.0, 1).expect("shot");
            assert_eq!(sh.channels, n_ch);
            assert_eq!(sh.hz[0].len(), n_ch);
        }
    }

    #[test]
    fn uneven_and_edge_sampled_shaped_rf_preserves_area() {
        // Triangular shaped RF sampled on uneven interval edges: t = [0, 2, 10] us, mag = [0, 1, 0].
        // Exact integral of triangle = 0.5 * 10 us * 100 Hz = 5e-4 cycles = pi * 1e-3 rad.
        let text = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6

[BLOCKS]
1 2 1 0 0 0 0 0

[RF]
1 100 1 0 2 5.0 0 0 0 0 0 e

[SHAPES]
shape_id 1
num_samples 3
0.0
1.0
0.0

shape_id 2
num_samples 3
0.0
2.0
10.0
";
        let seq = parse(text, 7.0).expect("uneven RF time shape should parse");
        let rf = &seq.rf[0].rf;
        assert!((rf.duration() - 10e-6).abs() < 1e-12);
        let area_hz_s: f64 = rf.b1.iter().map(|&(x, _)| x * GAMMA_HZ_PER_T * rf.dt).sum();
        let exact = 0.5 * 10e-6 * 100.0;
        assert!((area_hz_s - exact).abs() < 1e-12, "uneven RF area {area_hz_s} != exact {exact}");

        // Regression: asymmetric triangle with sharp peak at t=0.3 (strictly inside a cell of dt=0.25)
        // previously lost peak area under midpoint sampling; cell-averaged integration preserves exact area.
        let text_off_grid = "\
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6

[BLOCKS]
1 1 1 0 0 0 0 0

[RF]
1 200 1 0 2 0.3 0 0 0 0 0 e

[SHAPES]
shape_id 1
num_samples 3
0.0
1.0
0.0

shape_id 2
num_samples 3
0.0
0.3
1.0
";
        let seq2 = parse(text_off_grid, 7.0).expect("off-grid uneven RF should parse");
        let rf2 = &seq2.rf[0].rf;
        let area2: f64 = rf2.b1.iter().map(|&(x, _)| x * GAMMA_HZ_PER_T * rf2.dt).sum();
        let exact2 = 0.5 * 1e-6 * 200.0;
        assert!(
            (area2 - exact2).abs() < 1e-12,
            "off-grid peak area mismatch: got {area2} vs exact {exact2}"
        );
    }
}
