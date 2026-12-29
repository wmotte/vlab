//! Physical waveform IDs for a retrospective comparison with the open catalogue.
//! Always use the same parsed events as the simulator. The ID is independent
//! of the number and order of events in the Pulseq file.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vlab::seq::{RfUse, Sequence};

fn number(x: f64) -> [u8; 8] {
    if x == 0.0 { [0; 8] } else { x.to_le_bytes() }
}

fn digest(kind: &[u8], step: f64, samples: &[(f64, f64)]) -> String {
    let mut hash = Sha256::new();
    hash.update(kind);
    hash.update(number(step));
    for &(x, y) in samples {
        hash.update(number(x));
        hash.update(number(y));
    }
    format!("{:x}", hash.finalize())
}

pub(super) fn components(sequence: &Sequence) -> Value {
    // Limit the optional JSON report, independently of the lab's own limits.
    // Parallel transmission would require the other channels as well.
    if sequence.parallel_transmit
        || sequence.blocks.len() + sequence.rf.len() + sequence.gradients.len() > 100_000
    {
        return Value::Null;
    }
    let rf: Vec<_> = sequence
        .rf
        .iter()
        .map(|event| {
            let sha = if event.is_carrier_block() {
                digest(b"rf-cw", event.rf.dt, &[event.rf.b1[0], (event.freq, 0.0)])
            } else {
                digest(b"rf", event.rf.dt, &event.rf.b1)
            };
            json!({
                "sha": sha,
                "delay_ns": (event.delay * 1e9).round() as u64,
                "refocus": event.use_ == RfUse::Refocusing,
            })
        })
        .collect();
    let gradients: Vec<_> = sequence.gradients.iter().map(|g| digest(b"grad", 0.0, g)).collect();
    let blocks: Vec<_> = sequence
        .blocks
        .iter()
        .map(|b| {
            json!({
                "ns": (b.duration * 1e9).round() as u64,
                "rf": b.rf, "g": b.gradients, "adc": b.adc.is_some(),
            })
        })
        .collect();
    json!({"version": 1, "rf": rf, "gradients": gradients, "blocks": blocks})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_order_dwell_and_physical_units_count_but_negative_zero_does_not() {
        let v = [(0., -1.), (1., 0.)];
        let reference = digest(b"rf", 1e-6, &v);
        assert_eq!(reference, digest(b"rf", 1e-6, &[(-0., -1.), (1., -0.)]));
        assert_ne!(reference, digest(b"rf", 1e-6, &[(0., 1.), (1., 0.)]));
        assert_ne!(reference, digest(b"rf", 1e-6, &[v[1], v[0]]));
        assert_ne!(reference, digest(b"rf", 2e-6, &v));
        assert_ne!(reference, digest(b"grad", 1e-6, &v));
    }
}
