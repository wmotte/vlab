//! Monte Carlo precision for the full acquisition, including nonlinear reconstruction.
use super::{Error, ImageResult, Kind};
use serde::{Deserialize, Serialize};
use vlab_microstructure::{
    McSeqResult, McSettings,
    uncertainty::{Complex, Observation, Scalar, repeat},
};

/// Voxels sharing a normalized signal. The walker estimate assumes independent
/// walkers and is indexed by readout block, before coil and spatial encoding.
#[derive(Clone, Debug, Serialize)]
pub struct McCell {
    pub voxels: Vec<usize>,
    pub walkers: usize,
    pub stderr: Option<Vec<f64>>,
}

impl McCell {
    pub(crate) fn take(result: &mut McSeqResult, voxels: impl Iterator<Item = usize>) -> Self {
        Self {
            voxels: voxels.collect(),
            walkers: result.walkers,
            stderr: (result.effective_walkers > 1.0).then(|| std::mem::take(&mut result.stderr)),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageSampling {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kspace: Vec<Vec<Complex>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub complex_image: Vec<Complex>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub magnitude: Vec<Scalar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_magnitude: Option<Scalar>,
}

impl ImageSampling {
    pub fn observe(
        &mut self,
        step: Observation,
        kspace: &[Vec<[f64; 2]>],
        image: &[[f64; 2]],
        magnitude: &[f64],
        peak: f64,
    ) -> Result<(), Error> {
        if kspace.is_empty() && image.is_empty() && magnitude.is_empty() {
            return Err(Kind::Usage.error("MC repeats need k-space or a reconstructed image"));
        }
        step.series(&mut self.kspace, kspace.iter(), |row, samples| {
            step.series(row, samples.iter(), |acc, &x| step.complex(acc, x))
        })?;
        step.series(&mut self.complex_image, image.iter(), |acc, &x| step.complex(acc, x))?;
        step.series(&mut self.magnitude, magnitude.iter(), |acc, &x| step.scalar(acc, x))?;
        if !magnitude.is_empty() {
            step.scalar(self.peak_magnitude.get_or_insert_default(), peak)?;
        }
        Ok(())
    }
}

pub(crate) fn repeat_image(
    settings: &McSettings,
    run: impl FnMut(&McSettings) -> Result<ImageResult, Error>,
) -> Result<ImageResult, Error> {
    let (mut first, report) = repeat(
        settings,
        run,
        |step, stats: &mut ImageSampling, r| {
            if r.mc_cells.is_empty() {
                return Err(Kind::Usage.error("mc_repeats requires active MC voxels"));
            }
            stats.observe(
                step,
                r.kspace.as_deref().unwrap_or_default(),
                r.complex_image.as_deref().unwrap_or_default(),
                r.magnitude.as_deref().unwrap_or_default(),
                r.peak_magnitude,
            )
        },
        |r| &mut r.warnings,
    )?;
    first.mc_uncertainty = report;
    Ok(first)
}
