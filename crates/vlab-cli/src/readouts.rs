//! Reuse an already screened file for simple Cartesian acquisitions. All other
//! layouts go through PyPulseq.

use serde_json::{Value, json};
use vlab::{GAMMA_HZ_PER_T, seq::Sequence};

/// Only accept values already on the grid used by PyPulseq's event library.
fn on_grid(value: f64, units: f64) -> Option<f64> {
    let scaled = value * units;
    ((scaled - scaled.round()).abs() < 1e-7).then(|| scaled.round() / units)
}

pub(super) fn layout(seq: &Sequence, text: &str) -> Option<Value> {
    // An arbitrary gradient may have four corners just like a trapezoid.
    // Keep both the transfer size and the supported file dialect small.
    if seq.version != (1, 5, 0)
        || text.contains("[GRADIENTS]")
        || text.contains("[EXTENSIONS]")
        || seq.parallel_transmit
        || seq.blocks.len() > 4096
    {
        return None;
    }
    let mut defs = json!({});
    for (name, n) in [("VoxelSize", 3), ("VoxelSpan", 3), ("TrainLength", 1), ("CenterEcho", 1)] {
        if let Some(raw) = seq.definitions.get(name) {
            if raw.len() > 128 {
                return None;
            }
            let values = seq.definition_numbers(name)?;
            if values.len() != n || !values.iter().all(|v| v.is_finite()) {
                return None;
            }
            defs[name] = if n == 1 { json!(values[0]) } else { json!(values) };
        }
    }
    let mut lines = Vec::new();
    // Axes with a gradient while a pulse plays: these pulses select a slice.
    let mut selective = [false; 3];
    let mut durations = Vec::with_capacity(seq.blocks.len());
    let mut elapsed = 0.0;
    for block in &seq.blocks {
        let start = elapsed;
        elapsed += block.duration;
        durations.push(block.duration);
        if let Some(rf) = block.rf.map(|i| &seq.rf[i]) {
            let (from, to) = (rf.delay, rf.delay + rf.rf.duration());
            for (axis, gradient) in selective.iter_mut().zip(block.gradients) {
                let Some(shape) = gradient.map(|g| &seq.gradients[g]) else { continue };
                let (first, last) = (shape.first()?.0, shape.last()?.0);
                *axis |= to.min(last) - from.max(first) > 1e-9;
            }
        }
        let Some(index) = block.adc else { continue };
        let adc = &seq.adc[index];
        let [Some(x), None, None] = block.gradients else { return None };
        let &[(delay, _), (begin, amplitude), (end, _), _] = seq.gradients[x].as_slice() else {
            return None;
        };
        // Integer Hz/m up to six significant digits, microsecond gradient
        // and ADC delays, nanosecond dwell. Longer precisions need PyPulseq.
        let hz = on_grid(amplitude * GAMMA_HZ_PER_T, 1.0)?;
        if hz.abs() >= 1e6 {
            return None;
        }
        let flat_start = on_grid(delay, 1e6)? + on_grid(begin - delay, 1e6)?;
        let flat_end = flat_start + on_grid(end - begin, 1e6)?;
        lines.push(json!({
            "start": start, "samples": adc.samples, "dwell": on_grid(adc.dwell, 1e9)?,
            "delay": on_grid(adc.delay, 1e6)?, "amplitude": hz,
            "flat_start": flat_start, "flat_end": flat_end,
        }));
    }
    Some(
        json!({"definitions": defs, "durations": durations, "lines": lines, "selective": selective}),
    )
}
