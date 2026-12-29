//! Advanced 2D/3D MRI image reconstruction:
//! - Analytic Cartesian **SENSE** and **CAIPIRINHA-SENSE** with exact **g-factor** maps (Pruessmann 1999),
//! - Iterative **CG-SENSE** for arbitrary Cartesian undersampling or non-Cartesian trajectories (Pruessmann 2001),
//! - 1D/2D autocalibrating **GRAPPA** k-space synthesis from ACS lines (Griswold 2002),
//! - Fast **Kaiser-Bessel NUFFT** (`O(N log N + M)`, Beatty 2005) with density compensation,
//! - **Time-segmented iterative B0-corrected reconstruction** for EPI/spiral off-resonance unwarping (Sutton 2003),
//! - **Partial Fourier** (`Homodyne` / `POCS`) and **FISTA-TV Compressed Sensing** (Lustig 2007),
//! - **ESPIRiT** autocalibrating coil sensitivity estimation (Uecker 2014),
//! - **L1-Wavelet** (Haar / Daubechies-4 FISTA) and Dynamic **Low-Rank + Sparse (L+S)** (Otazo 2015),
//! - **Simultaneous Multi-Slice (SMS / Multiband)**: Blipped-CAIPI SENSE & Split Slice-GRAPPA.

mod b0;
mod cs_tv;
mod espirit;
mod grappa;
mod nufft;
mod partial_fourier;
mod sense;
mod sms;
mod wavelet_ls;

pub use b0::b0_corrected_reconstruct;
pub use cs_tv::cs_tv_reconstruct;
pub use espirit::{EspiritConfig, EspiritResult, espirit_coil_maps};
pub use grappa::grappa_reconstruct;
pub use nufft::{NufftPlan, NufftScratch, nufft_reconstruct};
pub use partial_fourier::partial_fourier_reconstruct;
pub use sense::{cg_sense_reconstruct, sense_reconstruct};
pub use sms::{SmsSenseResult, slice_grappa_reconstruct, sms_sense_reconstruct};
pub use wavelet_ls::{
    LowRankSparseResult, WaveletKind, dwt_2d, l1_wavelet_reconstruct, low_rank_sparse_reconstruct,
};

use vlab_primitives::complex::cnorm2;
use vlab_primitives::error::{Error, Kind};

/// K-space apodization (windowing) filter applied prior to inverse FFT to trade ringing for resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Apodization {
    #[default]
    None,
    /// Raised-cosine Hamming window `0.54 + 0.46 cos(pi u)`.
    Hamming,
    /// Tapered cosine Tukey window with taper fraction `alpha in (0, 1]` (e.g. `0.25`).
    Tukey(f64),
    /// Clinical Fermi low-pass filter `1 / (1 + exp((|u| - radius) / width))` (e.g. `radius=0.85, width=0.05`).
    Fermi { radius: f64, width: f64 },
}

/// Partial Fourier phase-constrained k-space reconstruction method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartialFourierMethod {
    #[default]
    None,
    /// Noll et al. (1991) single-pass homodyne reconstruction with smooth ramp weighting.
    Homodyne,
    /// Haacke et al. (1991) iterative Projections Onto Convex Sets (POCS).
    Pocs { iters: usize },
}

/// Configurable reconstruction options (regularization, iterations, apodization, Partial Fourier,
/// Total Variation compressed sensing, and readout-oversampling cropping).
#[derive(Clone, Debug)]
pub struct ReconOptions {
    pub reg_lambda: f64,
    pub max_iter: usize,
    pub apodization: Apodization,
    pub partial_fourier: PartialFourierMethod,
    /// Anisotropic Total Variation L1 weight (`> 0` enables FISTA-TV compressed sensing).
    pub tv_lambda: f64,
    /// Readout oversampling factor to crop symmetrically along `x` (`<= 1` disables cropping).
    pub crop_readout_os: usize,
}

impl Default for ReconOptions {
    fn default() -> Self {
        Self {
            reg_lambda: 1e-4,
            max_iter: 25,
            apodization: Apodization::None,
            partial_fourier: PartialFourierMethod::None,
            tv_lambda: 0.0,
            crop_readout_os: 1,
        }
    }
}

impl ReconOptions {
    /// Whether anything but the plain reconstruction of the chosen method is asked for.
    pub fn is_custom(&self) -> bool {
        self.apodization != Apodization::None
            || self.partial_fourier != PartialFourierMethod::None
            || self.tv_lambda > 0.0
            || self.crop_readout_os > 1
    }

    /// Size of the image that remains of a grid after cropping the readout.
    pub fn image_size(&self, dims: [usize; 3], fov_m: [f64; 3]) -> ([usize; 3], [f64; 3]) {
        let os = self.crop_readout_os.max(1);
        ([dims[0] / os, dims[1], dims[2]], [fov_m[0] / os as f64, fov_m[1], fov_m[2]])
    }
}

pub(super) fn check_kspace_inputs(
    k_per_m: &[[f64; 3]],
    kspace: &[Vec<[f64; 2]>],
    reg_lambda: f64,
) -> Result<usize, Error> {
    if k_per_m.is_empty() || k_per_m.len() != kspace.len() {
        return Err(Kind::Usage.error("k_per_m and kspace must be non-empty and equal length"));
    }
    let coils = kspace[0].len();
    if coils == 0 || kspace.iter().any(|r| r.len() != coils) {
        return Err(Kind::Usage.error("kspace must have >= 1 coil with uniform row lengths"));
    }
    if !reg_lambda.is_finite() || reg_lambda < 0.0 {
        return Err(Kind::Usage.error("reg_lambda must be finite and >= 0"));
    }
    if !k_per_m.iter().flatten().all(|v| v.is_finite())
        || !kspace.iter().flat_map(|r| r.iter().flatten()).all(|v| v.is_finite())
    {
        return Err(Kind::Usage.error("k_per_m and kspace must contain only finite values"));
    }
    Ok(coils)
}

/// Mean over the voxels of the summed squared coil sensitivity, where there is any. A
/// regularisation weight relative to this does not depend on the unit of the coil maps.
pub(super) fn map_power(maps: &[Vec<[f64; 2]>], n: usize) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..n {
        let p: f64 = maps.iter().map(|m| cnorm2(m[i])).sum();
        if p > 0.0 {
            sum += p;
            count += 1;
        }
    }
    if count > 0 { sum / count as f64 } else { 1.0 }
}
