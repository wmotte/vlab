//! What the user adds to a file that leaves it out.
//!
//! Many Pulseq files name no voxel size, do not say what their pulses are for, or were edited
//! after they were signed. The reader never guesses any of that. It takes the answer from the
//! user, who can only fill a gap: a pulse with a declared use keeps it.

use super::{RfUse, Sequence, read_with_gamma};
use crate::{
    Nucleus,
    bloch::Vec3,
    error::{Error, Kind},
};

/// How much tissue the spins stand for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Object {
    /// As many voxels as `VoxelSpan` says. Without it `signal` takes the slice that the
    /// excitations select.
    #[default]
    File,
    /// One voxel with nothing around it, whatever a pulse does elsewhere.
    Voxel,
}

#[derive(Clone, Debug, Default)]
pub struct Given {
    /// Size of a voxel in metres. Replaces the definition in the file.
    pub voxel: Option<Vec3>,
    pub object: Object,
    /// Use of the pulses with these numbers in the `[RF]` section, or of every pulse without a use.
    pub uses: Vec<(Option<usize>, RfUse)>,
    /// Take a file whose signature does not match.
    pub changed: bool,
    /// Pulseq 1.5 `SOFT_DELAY` overrides: `(hint_or_#num, value_s)`.
    pub soft_delays: Vec<(String, f64)>,
}

/// Reads a proton (`1H`) sequence and fills its gaps with what the user gave.
pub fn parse_given(text: &str, b0: f64, given: &Given) -> Result<Sequence, Error> {
    parse_given_for_nucleus(text, b0, Nucleus::H1, given)
}

/// Reads a sequence for `nucleus` and fills its gaps with what the user gave.
pub fn parse_given_for_nucleus(
    text: &str,
    b0: f64,
    nucleus: Nucleus,
    given: &Given,
) -> Result<Sequence, Error> {
    let gamma = nucleus.gamma_hz_per_t()?;
    let mut seq =
        read_with_gamma(text, b0, gamma, None, given.changed).map_err(|e| Kind::File.error(e))?;
    seq.nucleus = nucleus;
    given.fill(&mut seq).map_err(|e| Kind::Usage.error(e))?;
    if !given.soft_delays.is_empty() {
        seq.apply_soft_delays(&given.soft_delays)?;
    }
    Ok(seq)
}

/// Like [`parse_given_for_nucleus`], also accepting dynamic multi-channel repeated-time pTx
/// Pulseq files (2..=64 channels) and storing per-channel waveforms in `Sequence::ptx_rf_waves`.
/// Only for pTx-aware solvers (`vlab-image`, `vlab-autodiff`).
pub fn parse_given_ptx_for_nucleus(
    text: &str,
    b0: f64,
    nucleus: Nucleus,
    given: &Given,
) -> Result<Sequence, Error> {
    let mut seq =
        super::ptx::drives_for_nucleus_checked(text, b0, nucleus, given.changed)?.sequence;
    given.fill(&mut seq).map_err(|e| Kind::Usage.error(e))?;
    if !given.soft_delays.is_empty() {
        seq.apply_soft_delays(&given.soft_delays)?;
    }
    Ok(seq)
}

impl Given {
    fn fill(&self, seq: &mut Sequence) -> Result<(), String> {
        if let Some(voxel) = self.voxel {
            if !voxel.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err("the voxel size needs three positive numbers".into());
            }
            let [x, y, z] = voxel;
            // Rust writes the shortest text that reads back as the same number.
            seq.definitions.insert("VoxelSize".into(), format!("{x} {y} {z}"));
        }
        seq.object = self.object;
        if self.uses.iter().any(|(_, u)| *u == RfUse::Undefined) {
            return Err("undefined is not a use".into());
        }
        let open: Vec<bool> = seq.rf.iter().map(|e| e.use_ == RfUse::Undefined).collect();
        let (named, rest): (Vec<_>, Vec<_>) = self.uses.iter().partition(|(n, _)| n.is_some());
        if rest.len() > 1 {
            return Err("more than one use for the remaining pulses".into());
        }
        // The use for the rest comes first, so that a numbered pulse overrides it.
        if let Some((_, use_)) = rest.first() {
            if !open.contains(&true) {
                return Err("every pulse in the file already has a use".into());
            }
            for (e, _) in seq.rf.iter_mut().zip(&open).filter(|(_, open)| **open) {
                e.use_ = *use_;
            }
        }
        let mut seen = Vec::new();
        for (number, use_) in named {
            let number = number.expect("split on that");
            let i = (seq.rf_numbers.iter().position(|&n| n == number))
                .ok_or_else(|| format!("the file has no pulse number {number}"))?;
            if !open[i] {
                return Err(format!("pulse {number} already has a use in the file"));
            }
            if seen.contains(&number) {
                return Err(format!("pulse {number} is given more than one use"));
            }
            seen.push(number);
            seq.rf[i].use_ = use_;
        }
        Ok(())
    }
}
