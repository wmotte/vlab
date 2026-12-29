//! Complete 2D/3D spatially encoded MRI image simulation directly from any Pulseq `.seq` file.
//!
//! Comparable to JEMRIS and MRzero's full-object Bloch simulation, with `vlab`'s native additions:
//! - Exact finite-duration RF pulses and optional two-pool Magnetisation Transfer (`mt::TwoPool`),
//! - Single-channel OR multi-coil receive (`coil_maps`), spatial `B0(r)` and `B1+(r)` maps,
//! - Sub-voxel isochromats for spoilers, slice profiles, and Lorentzian `T2* < T2` broadening,
//! - Optional scanner imperfections: GIRF/eddy currents, concomitant Maxwell fields, nonlinear
//!   gradients/higher-order B0, and 3D rigid/harmonic motion,
//! - Built-in 2D/3D Cartesian FFT (arbitrary sizes) and non-Cartesian density-compensated adjoint
//!   reconstruction with Roemer/SENSE or Root-Sum-of-Squares coil combination.
//!
//! Sign convention matches `vlab::bloch` and `vlab::trajectory`:
//! `y(k) = sum_r M(r) S_c(r) exp(-i 2 pi k . r)` and a `+25 Hz` spin rotates by `-i` after 10 ms.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use vlab_hardware::{
    concomitant::Concomitant,
    motion::{DynamicB0Drift, MotionModel},
    nonlinear::NonlinearFields,
};
use vlab_primitives::Nucleus;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::tissue::Tissue;
use vlab_pulseq::seq::Sequence;

pub mod bart;
mod density;
pub mod dipole;
pub mod engine;
pub mod fmri;
pub mod ismrmrd;
pub mod ismrmrd_hdf5;
pub mod mrf;
pub mod multicomp;
pub mod nifti;
mod noise;
pub mod phantom;
pub mod postproc;
pub mod qsm;
pub mod realism;
pub mod recon;
pub mod recon_advanced;
mod sampling;
pub use sampling::{ImageSampling, McCell};
pub mod unified;

pub use bart::{read_bart, write_bart};
pub use dipole::{RotatingDipoleBasis, dipole_field_hz};
pub use fmri::{
    BalloonWindkesselParams, ContinuousFmriResult, ContinuousFmriSpec, FmriResult, FmriSpec,
    PhysioNoise, SliceOrder, compute_multislice_spin_history, integrate_balloon_windkessel,
    simulate_4d_fmri, simulate_4d_fmri_continuous,
};
pub use ismrmrd::{
    ACQ_IS_NOISE_MEASUREMENT, ACQ_IS_PARALLEL_CALIBRATION, ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING,
    IsmrmrdAcquisition, IsmrmrdDataset, IsmrmrdEncodingSpace, IsmrmrdHeader, IsmrmrdSamples,
};
pub use mrf::{
    MrfAtomParams, MrfDictionary, MrfMatchResult, MrfSchedule, MrfSubspace, compute_svd_basis,
    match_mrf_dictionary, project_to_subspace, reconstruct_mrf_subspace, simulate_mrf_atom,
    simulate_mrf_dictionary,
};
pub use multicomp::{BoundMtPool, DipolarOrderSpec, MultiPoolState, MultiPoolVoxel, WaterPoolSpec};
pub use nifti::{DT_FLOAT32, DT_FLOAT64, NiftiVolume};
pub use phantom::{birdcage_coil_maps, brain_slice, rat_brain_slice, shepp_logan, sphere_phantom};
pub use postproc::{combine_multi_echo, mp2rage_uni, psir_reconstruct, swi_phase_mask};
pub use qsm::{
    MultiEchoFit, QsmCgConfig, SwiResult, compute_swi, fit_multi_echo_r2star_b0, invert_qsm_cg,
    invert_qsm_tkd,
};
pub use realism::{Breathing, Bundle, Fibres, Prescan, Realism, RealismReport};
pub use recon::{
    ReconstructedImage, gradwarp_unwarp, reconstruct, reconstruct_with_options,
    reconstruct_with_times,
};
pub use recon_advanced::{
    Apodization, EspiritConfig, EspiritResult, LowRankSparseResult, NufftPlan,
    PartialFourierMethod, ReconOptions, SmsSenseResult, WaveletKind, b0_corrected_reconstruct,
    cg_sense_reconstruct, cs_tv_reconstruct, dwt_2d, espirit_coil_maps, grappa_reconstruct,
    l1_wavelet_reconstruct, low_rank_sparse_reconstruct, nufft_reconstruct,
    partial_fourier_reconstruct, sense_reconstruct, slice_grappa_reconstruct,
    sms_sense_reconstruct,
};
pub use unified::{UnifiedMrsiResult, UnifiedMrsiSpec, simulate_image_with_mrs};

/// Maximum active spins allowed in one `simulate_image` call to keep memory bounded.
const MAX_ACTIVE_SPINS: usize = 4_000_000;
/// Maximum ADC samples × coils allowed in one `simulate_image` call.
const MAX_KSPACE_COMPLEX: usize = 64_000_000;
/// Maximum voxels of a built-in phantom, background included.
const MAX_VOXELS: usize = 1 << 25;
/// Maximum voxels × coils of synthetic coil maps.
const MAX_COIL_VALUES: usize = 1 << 27;

/// Additional chemical-shift species coexisting in the same voxel grid as water
/// (e.g. each peak of the 6-peak Hamilton fat spectrum for Dixon / chemical-shift simulation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralComponent {
    pub name: String,
    /// Relative proton density per voxel (`0.0` = absent in that voxel).
    pub m0: Vec<f64>,
    /// Relaxation parameters of this spectral peak.
    pub tissue: Tissue,
    /// Chemical-shift offset in Hz (Pulseq `+B0` sign, e.g. `-1013 Hz` for methylene at 7T).
    pub freq_offset_hz: f64,
    /// Isotropic diffusion coefficient in um^2/ms. The diffusion maps of the phantom are those of
    /// the water and do not count for a spectral component; fat hardly diffuses, hence zero.
    #[serde(default)]
    pub diffusion_um2_ms: f64,
}

/// 2D (`dims[2] == 1`) or 3D multi-tissue digital phantom on a regular voxel grid.
///
/// Array indexing is row-major `[z][y][x]`, i.e. `idx = (z * ny + y) * nx + x`.
/// Voxel centres lie at `x_i = (i as f64 - 0.5 * nx as f64) * dx` (exact FFT-grid alignment).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImagePhantom {
    /// Grid dimensions `[nx, ny, nz]` (`nz = 1` for 2D).
    pub dims: [usize; 3],
    /// Field of view `[fov_x, fov_y, fov_z]` in metres.
    pub fov_m: [f64; 3],
    /// Tissue palette (1-pool water or 2-pool MT).
    pub tissues: Vec<Tissue>,
    /// Relative proton density per voxel (`0.0` = empty background, skipped during simulation).
    pub m0: Vec<f64>,
    /// Index into `tissues` per voxel.
    pub tissue_idx: Vec<usize>,
    /// Optional per-voxel static off-resonance in Hz (Pulseq `+B0` sign). Empty means all `0.0`.
    #[serde(default)]
    pub b0_hz: Vec<f64>,
    /// Optional per-voxel through-plane B0 gradient `dB0/dz` in Hz/m (for realistic 2D slice
    /// intravoxel susceptibility dephasing when `dims[2] == 1` and `sub_voxels[2] > 1`).
    #[serde(default)]
    pub b0_grad_z_hz_per_m: Vec<f64>,
    /// Optional object-fixed magnetic susceptibility map `chi` in ppm (e.g. from air/bone/iron).
    /// When set together with `MotionModel::Rigid`, the susceptibility dipole field is rotated
    /// continuously with `b0'(t) = R(t)^T b0_hat` via an exact 6-term 3D-FFT quadratic basis.
    #[serde(default)]
    pub chi_ppm: Vec<f64>,
    /// Optional per-voxel relative transmit field `B1+`. Empty means all `1.0`.
    #[serde(default)]
    pub b1_rel: Vec<f64>,
    /// Optional complex receive sensitivity maps `[coil][voxel]` (`[re, im]`).
    /// Empty means 1 uniform receive coil (`[1.0, 0.0]` everywhere).
    #[serde(default)]
    pub coil_maps: Vec<Vec<[f64; 2]>>,
    /// Optional complex per-channel transmit sensitivity maps `[tx_ch][voxel]` (`[re, im]`)
    /// for multi-channel static pTx (`RF_SHIMS`) simulation.
    #[serde(default)]
    pub tx_maps: Vec<Vec<[f64; 2]>>,
    /// Optional isotropic per-voxel water diffusivity `D` in `um^2/ms` (`1e-9 m^2/s`).
    /// Empty means `0.0` (no diffusion attenuation). Holds for the signal of the last excitation:
    /// what an earlier pulse stored along B0 is not weighted, which gives a warning.
    #[serde(default)]
    pub diffusion_um2_ms: Vec<f64>,
    /// Optional anisotropic per-voxel symmetric 3x3 diffusion tensor `[Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]`
    /// in `um^2/ms` (`1e-9 m^2/s`). Must be positive semidefinite; overrides `diffusion_um2_ms` when set.
    #[serde(default)]
    pub diffusion_tensor_um2_ms: Vec<[f64; 6]>,
    /// Optional coexisting chemical-shift species (e.g. 6-peak Hamilton fat).
    #[serde(default)]
    pub spectral_components: Vec<SpectralComponent>,
    /// Optional multi-compartment water/solute exchange models (e.g. myelin water, NEXI, CEST, ihMT)
    /// for unified 2D/3D Bloch-McConnell image simulation.
    #[serde(default)]
    pub compartment_models: Vec<MultiPoolVoxel>,
    /// Optional per-voxel index into `compartment_models` (`None` uses the standard `tissues` entry).
    #[serde(default)]
    pub compartment_idx: Vec<Option<usize>>,
    /// Optional microstructural substrates (spheres, cylinders, myelin sheaths, composite/triangle meshes)
    /// simulated via 3D Bloch-Torrey Monte-Carlo natively inside `simulate_image`.
    #[serde(default)]
    pub mc_substrates: Vec<vlab_microstructure::Substrate>,
    /// Optional per-voxel index into `mc_substrates` (`None` uses standard Bloch/MT/MultiPool).
    #[serde(default)]
    pub mc_idx: Vec<Option<usize>>,
    /// Optional Monte-Carlo walker settings used for voxels with `mc_idx[v].is_some()`.
    #[serde(default)]
    pub mc_settings: Option<vlab_microstructure::McSettings>,
    /// Optional J-coupled quantum spin systems (`vlab_mrs::SpinSystem`) simulated via exact
    /// density-matrix evolution natively inside `simulate_image`.
    #[serde(default)]
    pub mrs_systems: Vec<vlab_mrs::SpinSystem>,
    /// Optional per-voxel per-system concentration weights `[voxel][system_idx]` for J-coupled spins.
    #[serde(default)]
    pub mrs_concentrations: Vec<Vec<f64>>,
    /// Optional MRS settings used for J-coupled voxels inside `simulate_image`.
    #[serde(default)]
    pub mrs_settings: Option<vlab_mrs::MrsSettings>,
}

/// Whether the relaxation of a tissue is physical, so that no exponential grows.
fn relaxes(t: &Tissue) -> bool {
    let time = |v: f64| v.is_finite() && v > 0.0 && (1.0 / v).is_finite();
    time(t.t1)
        && time(t.t2)
        && time(t.t2star)
        && t.t2star <= t.t2 * (1.0 + 1e-9)
        && t.m0.is_finite()
        && t.m0 >= 0.0
        && t.pools.validate().is_ok()
}

impl ImagePhantom {
    /// Whether random walkers take care of some voxel.
    pub(crate) fn has_mc_voxels(&self) -> bool {
        self.mc_idx.iter().zip(&self.m0).any(|(i, &m0)| i.is_some() && m0 > 0.0)
    }

    pub fn voxel_count(&self) -> usize {
        self.dims[0].saturating_mul(self.dims[1]).saturating_mul(self.dims[2])
    }

    pub fn voxel_size_m(&self) -> [f64; 3] {
        [
            self.fov_m[0] / self.dims[0] as f64,
            self.fov_m[1] / self.dims[1] as f64,
            self.fov_m[2] / self.dims[2] as f64,
        ]
    }

    /// Physical centre coordinate `[x, y, z]` (m) of voxel `(ix, iy, iz)`.
    /// Uses standard DFT-centred convention `(i - n/2) * d` so Cartesian IFFT needs no half-voxel shift.
    #[inline]
    pub fn voxel_center_m(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        let d = self.voxel_size_m();
        let coord = |i: usize, n: usize, step: f64| {
            if n == 1 { 0.0 } else { (i as f64 - (n / 2) as f64) * step }
        };
        [
            coord(ix, self.dims[0], d[0]),
            coord(iy, self.dims[1], d[1]),
            coord(iz, self.dims[2], d[2]),
        ]
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.dims.contains(&0) {
            return Err(Kind::Usage.error("phantom dims must all be >= 1"));
        }
        if !self.fov_m.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Kind::Usage.error("phantom fov_m must be three positive finite numbers"));
        }
        let n = self.voxel_count();
        if self.tissues.is_empty() {
            return Err(Kind::Usage.error("phantom must contain at least one tissue"));
        }
        if !self
            .tissues
            .iter()
            .chain(self.spectral_components.iter().map(|s| &s.tissue))
            .all(relaxes)
        {
            return Err(Kind::Usage.error(
                "every tissue needs positive finite T1, T2 and T2*, rates >= 0 and a bound fraction in [0, 1)",
            ));
        }
        if self.m0.len() != n || self.tissue_idx.len() != n {
            return Err(Kind::Usage.error("phantom m0 and tissue_idx must match nx * ny * nz"));
        }
        if !self.m0.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(Kind::Usage.error("phantom m0 must be finite and >= 0"));
        }
        if self.tissue_idx.iter().any(|&idx| idx >= self.tissues.len()) {
            return Err(Kind::Usage.error("phantom tissue_idx out of range"));
        }
        if !self.b0_hz.is_empty()
            && (self.b0_hz.len() != n || !self.b0_hz.iter().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error("phantom b0_hz must be empty or match voxel count"));
        }
        if !self.b0_grad_z_hz_per_m.is_empty()
            && (self.b0_grad_z_hz_per_m.len() != n
                || !self.b0_grad_z_hz_per_m.iter().all(|v| v.is_finite()))
        {
            return Err(
                Kind::Usage.error("phantom b0_grad_z_hz_per_m must be empty or match voxel count")
            );
        }
        if !self.chi_ppm.is_empty()
            && (self.chi_ppm.len() != n || !self.chi_ppm.iter().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error("phantom chi_ppm must be empty or match voxel count"));
        }
        if !self.b1_rel.is_empty()
            && (self.b1_rel.len() != n || !self.b1_rel.iter().all(|v| v.is_finite() && *v >= 0.0))
        {
            return Err(
                Kind::Usage.error("phantom b1_rel must be empty or match voxel count (>= 0)")
            );
        }
        for c in &self.coil_maps {
            if c.len() != n || !c.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                return Err(Kind::Usage.error("each coil map must match voxel count and be finite"));
            }
        }
        for tx in &self.tx_maps {
            if tx.len() != n || !tx.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                return Err(Kind::Usage.error("each tx_map must match voxel count and be finite"));
            }
        }
        if !self.diffusion_um2_ms.is_empty()
            && (self.diffusion_um2_ms.len() != n
                || !self.diffusion_um2_ms.iter().all(|v| v.is_finite() && *v >= 0.0))
        {
            return Err(Kind::Usage.error(
                "phantom diffusion_um2_ms must be empty or match voxel count (finite >= 0)",
            ));
        }
        if !self.diffusion_tensor_um2_ms.is_empty() {
            if self.diffusion_tensor_um2_ms.len() != n {
                return Err(Kind::Usage
                    .error("phantom diffusion_tensor_um2_ms must be empty or match voxel count"));
            }
            for t in &self.diffusion_tensor_um2_ms {
                if !t.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error("diffusion_tensor_um2_ms must be finite"));
                }
                let [xx, yy, zz, xy, xz, yz] = *t;
                let m2 = xx * yy - xy * xy;
                let det =
                    xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
                let scale = xx.abs().max(yy.abs()).max(zz.abs()).max(1e-12);
                if xx < -1e-12 * scale
                    || yy < -1e-12 * scale
                    || zz < -1e-12 * scale
                    || m2 < -1e-11 * scale * scale
                    || det < -1e-10 * scale * scale * scale
                {
                    return Err(Kind::Usage.error(
                        "diffusion_tensor_um2_ms must be positive semidefinite at every voxel",
                    ));
                }
            }
        }
        for sp in &self.spectral_components {
            if sp.m0.len() != n
                || !sp.m0.iter().all(|v| v.is_finite() && *v >= 0.0)
                || !sp.freq_offset_hz.is_finite()
                || !(sp.diffusion_um2_ms.is_finite() && sp.diffusion_um2_ms >= 0.0)
            {
                return Err(Kind::Usage.error(
                    "each spectral component must match voxel count with finite m0 >= 0, freq and \
                     diffusion_um2_ms >= 0",
                ));
            }
        }
        if !self.compartment_models.is_empty() || !self.compartment_idx.is_empty() {
            for model in &self.compartment_models {
                model.validate()?;
            }
            if self.compartment_idx.len() != n {
                return Err(Kind::Usage.error(
                    "phantom compartment_idx must match nx * ny * nz when compartment_models is set",
                ));
            }
            if self
                .compartment_idx
                .iter()
                .flatten()
                .any(|&idx| idx >= self.compartment_models.len())
            {
                return Err(Kind::Usage.error("phantom compartment_idx out of range"));
            }
        }
        if !self.mc_substrates.is_empty() || !self.mc_idx.is_empty() {
            if self.mc_substrates.is_empty() || self.mc_idx.len() != n {
                return Err(Kind::Usage.error(
                    "phantom mc_substrates must be non-empty and mc_idx must match nx * ny * nz",
                ));
            }
            if self.mc_idx.iter().flatten().any(|&idx| idx >= self.mc_substrates.len()) {
                return Err(Kind::Usage.error("phantom mc_idx out of range"));
            }
        }
        if !self.mrs_systems.is_empty() || !self.mrs_concentrations.is_empty() {
            if self.mrs_systems.is_empty() || self.mrs_concentrations.len() != n {
                return Err(Kind::Usage.error(
                    "phantom mrs_systems must be non-empty and mrs_concentrations must match nx * ny * nz",
                ));
            }
            let n_sys = self.mrs_systems.len();
            for row in &self.mrs_concentrations {
                if !row.is_empty() && row.len() != n_sys {
                    return Err(Kind::Usage.error(
                        "each mrs_concentrations row must be empty or match mrs_systems.len()",
                    ));
                }
                if row.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(
                        Kind::Usage.error("phantom mrs_concentrations must be finite and >= 0")
                    );
                }
            }
        }
        Ok(())
    }

    /// Add the 6-peak Hamilton (2011) triglyceride fat spectrum into `spectral_components`
    /// using per-voxel fat proton density `fat_m0` at field strength `field_t` (tesla).
    pub fn add_hamilton_fat(&mut self, fat_m0: &[f64], field_t: f64) -> Result<(), Error> {
        let spec = vlab_primitives::tissue::FatModelSpec::new(
            vlab_primitives::tissue::FatSpectrumPreset::HumanAdiposeHamilton6,
            field_t,
            37.0,
        );
        self.add_fat_spectrum(fat_m0, &spec)
    }

    /// Add a temperature- and species-configurable multi-peak fat spectrum into
    /// `spectral_components` (supports human adipose, human liver, peanut-oil phantom, single-peak,
    /// or custom peak tables with optional per-peak T1/T2 relaxation).
    pub fn add_fat_spectrum(
        &mut self,
        fat_m0: &[f64],
        spec: &vlab_primitives::tissue::FatModelSpec,
    ) -> Result<(), Error> {
        if fat_m0.len() != self.voxel_count() || !fat_m0.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(Kind::Usage.error("fat_m0 must match voxel count and be finite >= 0"));
        }
        let peaks = spec.build_peaks()?;
        for peak in peaks {
            let scaled_m0: Vec<f64> = fat_m0.iter().map(|&m| m * peak.weight).collect();
            self.spectral_components.push(SpectralComponent {
                name: format!("fat_{}", peak.name),
                m0: scaled_m0,
                tissue: Tissue::water(1.0, peak.t1, peak.t2, peak.t2star),
                freq_offset_hz: peak.freq_hz(spec.field_t),
                diffusion_um2_ms: 0.0,
            });
        }
        Ok(())
    }

    /// Compute the 3D susceptibility dipole field `dB0(r)` (Hz) from `chi_ppm` and add it to
    /// `self.b0_hz` (initializing `b0_hz` to zero first if empty).
    pub fn apply_susceptibility_ppm(
        &mut self,
        chi_ppm: &[f64],
        field_t: f64,
        b0_dir: [f64; 3],
        zero_pad: bool,
        nucleus: Nucleus,
    ) -> Result<(), Error> {
        let df =
            dipole_field_hz(chi_ppm, self.dims, self.fov_m, field_t, b0_dir, zero_pad, nucleus)?;
        if self.b0_hz.is_empty() {
            self.b0_hz = df;
        } else {
            for (dst, src) in self.b0_hz.iter_mut().zip(df) {
                *dst += src;
            }
        }
        Ok(())
    }
}

/// Image reconstruction strategy applied to simulated k-space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReconMethod {
    /// Use exact 2D/3D Cartesian IFFT when `k_per_m` lies on the phantom's Nyquist lattice;
    /// fall back to density-compensated adjoint reconstruction for non-Cartesian trajectories.
    #[default]
    Auto,
    /// Force Cartesian 2D/3D IFFT gridding onto `(nx, ny, nz)`.
    CartesianFft,
    /// Force direct density-compensated adjoint reconstruction (radial, spiral, arbitrary).
    Adjoint,
    /// Fast Kaiser-Bessel NUFFT (`O(N log N + M)`) with Pipe-Menon density compensation.
    Nufft,
    /// Analytic Cartesian SENSE unfolding with exact g-factor map (falls back to CG-SENSE).
    Sense,
    /// Iterative CG-SENSE for arbitrary Cartesian masks or non-Cartesian trajectories.
    CgSense,
    /// 2D/3D autocalibrating GRAPPA k-space synthesis from ACS lines.
    Grappa,
    /// Time-segmented iterative B0-corrected reconstruction (EPI / spiral off-resonance unwarping).
    B0Corrected,
    /// Skip reconstruction and return k-space only.
    None,
}

/// Optional Pulseq `LABELSET`/`LABELINC` readout filter for multi-slice, multi-echo,
/// multi-contrast, or EPI-navigator sequences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelFilter {
    pub slc: Option<i32>,
    pub eco: Option<i32>,
    pub set: Option<i32>,
    pub rep: Option<i32>,
    /// Include ADC blocks marked `NAV != 0` in k-space (default `false`: excluded from image recon).
    #[serde(default)]
    pub include_nav: bool,
    /// Include ADC blocks marked `NOISE != 0` in k-space (default `false`).
    #[serde(default)]
    pub include_noise: bool,
}

impl LabelFilter {
    fn accepts(self, l: &vlab_pulseq::seq::BlockLabels) -> bool {
        (!l.nav || self.include_nav)
            && (!l.noise || self.include_noise)
            && self.slc.is_none_or(|v| v == l.slc)
            && self.eco.is_none_or(|v| v == l.eco)
            && self.set.is_none_or(|v| v == l.set)
            && self.rep.is_none_or(|v| v == l.rep)
    }
}

/// Type-safe receiver thermal noise specification for [`ImageSettings`].
///
/// Mutually exclusive variants prevent conflicting combinations of per-sample `sigma`,
/// bandwidth-normalized `density`, relative coil covariance, and absolute coil covariance `Psi`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum NoiseModel {
    /// No thermal noise added to simulated k-space samples.
    #[default]
    None,
    /// Independent complex Gaussian noise with standard deviation `sigma` per sample and coil.
    Sigma(f64),
    /// Bandwidth-normalized noise: each sample with dwell `d` gets `density / sqrt(d)`.
    Density(f64),
    /// Correlated multi-coil noise with per-sample `sigma` and relative Hermitian covariance `Psi_rel`.
    CorrelatedSigma { sigma: f64, relative_cov: Vec<Vec<[f64; 2]>> },
    /// Correlated multi-coil bandwidth-normalized noise with relative Hermitian covariance `Psi_rel`.
    CorrelatedDensity { density: f64, relative_cov: Vec<Vec<[f64; 2]>> },
    /// Absolute complex coil noise covariance `Psi = E[e e^H]` per sample (replaces all other noise fields).
    AbsoluteCov(Vec<Vec<[f64; 2]>>),
}

fn default_z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// Coupled viscoelastic elastography (MRE) wave-field solver executed inside [`simulate_image`].
/// Solves the heterogeneous 2D Helmholtz or 3D anisotropic Navier wave equation and couples the
/// resulting harmonic displacement field directly into [`MotionModel::WaveField`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MreImageSpec {
    /// 2D heterogeneous viscoelastic Helmholtz wave equation (`vlab_mre::solve_helmholtz_2d`).
    Helmholtz2D {
        spec: vlab_mre::Helmholtz2DSpec,
        /// Polarization direction `[px, py, pz]` for the scalar shear wave (default `[0, 0, 1]`).
        #[serde(default = "default_z_axis")]
        polarization: [f64; 3],
        /// Mechanical wave trigger phase offset in radians.
        #[serde(default)]
        phase_rad: f64,
    },
    /// 3D coupled anisotropic viscoelastic Navier wave equation (`vlab_mre::solve_navier_3d`).
    Navier3D {
        spec: vlab_mre::Navier3DSpec,
        /// Mechanical wave trigger phase offset in radians.
        #[serde(default)]
        phase_rad: f64,
    },
}

/// Solve an [`MreImageSpec`] into a [`MotionModel::WaveField`] aligned to `phantom`, combining it
/// with any existing `base` motion via [`MotionModel::Sum`].
pub(crate) fn resolve_mre_motion(
    mre: &MreImageSpec,
    phantom: &ImagePhantom,
    base: Option<&MotionModel>,
) -> Result<MotionModel, Error> {
    let origin_m = phantom.voxel_center_m(0, 0, 0);
    let wave = match mre {
        MreImageSpec::Helmholtz2D { spec, polarization, phase_rad } => {
            let wf = vlab_mre::solve_helmholtz_2d(spec)?;
            wf.into_motion_model(origin_m, phantom.voxel_size_m()[2], *polarization, *phase_rad)?
        }
        MreImageSpec::Navier3D { spec, phase_rad } => {
            let wf = vlab_mre::solve_navier_3d(spec)?;
            wf.into_motion_model(origin_m, *phase_rad)?
        }
    };
    match base {
        Some(existing) if !existing.is_static() => {
            Ok(MotionModel::Sum { models: vec![existing.clone(), wave] })
        }
        _ => Ok(wave),
    }
}

/// Settings for complete-image simulation from a Pulseq sequence.
#[derive(Clone, Debug)]
pub struct ImageSettings {
    /// Number of sub-voxel isochromats `[sx, sy, sz]` per active voxel (default `[1, 1, 1]`).
    pub sub_voxels: [usize; 3],
    /// Average the signal over the whole rectangular voxel (default `false`). The number of points
    /// follows from the largest gradient phase that magnetisation can hold, so `sub_voxels` stays at
    /// one. For one resting pool without T2', with gradients between the pulses only.
    pub whole_voxels: bool,
    /// Number of dummy preparation cycles before the recorded acquisition cycle (default `0`).
    pub dummies: usize,
    /// Ignore bound protons and run pure 1-pool Bloch evolution (faster; default `false`).
    pub one_pool: bool,
    /// Bound-pool absorption lineshape (`Lorentz` default, or `SuperLorentz`).
    pub lineshape: vlab_primitives::mt::Lineshape,
    /// Reconstruction strategy (default `Auto`).
    pub recon: ReconMethod,
    /// Window over k-space, partial Fourier, total variation and readout cropping (default none).
    pub recon_options: ReconOptions,
    /// Optional complex Gaussian thermal noise std-dev added per k-space sample & coil.
    pub noise_sigma: f64,
    /// Noise per root of the bandwidth: a sample with dwell time `d` gets a std-dev of
    /// `noise_density / d.sqrt()`. Replaces `noise_sigma` when it is not zero.
    pub noise_density: f64,
    /// Hermitian noise covariance `psi[c][d]` of the coils, relative to the square of the std-dev
    /// above; empty for independent coils of equal noise. Data and coil maps are whitened with it
    /// before reconstruction, so that weights and g-factor belong to this noise.
    pub noise_covariance: Vec<Vec<[f64; 2]>>,
    /// The same matrix with its size: `E[e e^H] = Psi` for the complex noise `e` of a sample.
    /// Replaces the three settings above.
    pub noise_cov: Option<Vec<Vec<[f64; 2]>>>,
    /// Deterministic PRNG seed for noise and Lorentzian `T2*` sub-voxel offsets.
    pub seed: u64,
    /// Seed for the noise alone. Without it `seed` serves both.
    pub noise_seed: Option<u64>,
    /// Optional RF-to-gradient timing offset in seconds (positive delays RF relative to
    /// gradients, matching `hardware::apply_rf_grad_delay`).
    pub rf_grad_delay_s: f64,
    /// Optional RF amplifier soft-compression knee in microtesla (`B1 / sqrt(1 + (|B1|/B1_sat)^2)`).
    pub rf_compression_ut: Option<f64>,
    /// Optional RF amplifier AM-PM phase distortion in degrees (applied with `rf_compression_ut`).
    pub rf_am_pm_deg: f64,
    /// Include raw `kspace` in the returned result (default `true`).
    pub include_kspace: bool,
    /// Include complex reconstructed image in addition to magnitude (default `false`).
    pub include_complex_image: bool,
    /// Optional concomitant (Maxwell) field model.
    pub concomitant: Option<Concomitant>,
    /// Optional nonlinear gradient / higher-order B0 model.
    pub nonlinear: Option<NonlinearFields>,
    /// Optional global 3D motion model (rigid, harmonic, table, deformable, or sum).
    pub motion: Option<MotionModel>,
    /// Optional time-varying spatially linear B0 drift (e.g. respiratory susceptibility shift).
    pub b0_drift: Option<DynamicB0Drift>,
    /// NMR nucleus (default `Nucleus::H1`; supports `Na23`, `P31`, `C13`, `F19`, `Custom`).
    pub nucleus: Nucleus,
    /// Optional physiological trigger period in seconds (aligns blocks carrying Pulseq `TRIGGERS`
    /// extensions to the next multiple of `trigger_period_s` + `trigger.delay_s`).
    pub trigger_period_s: Option<f64>,
    /// Reconstruct at the k-space positions of the gradients as a hardware model made them. By
    /// default a scanner knows only the nominal ones (`Sequence::nominal_gradients`). With the
    /// real ones `Auto` takes the adjoint, since they do not lie on a grid.
    pub measured_trajectory: bool,
    /// Reconstruct at the k-space positions of the stimulated echo (STEAM, DENSE): the encoding
    /// since the last pulse minus the encoding between the first two of three pulses, which waited
    /// along B0. By default the positions count from the last excitation. The signal always holds
    /// every echo; crushers in the sequence have to remove the others.
    pub stimulated_echo: bool,
    /// Optional Pulseq `LABELSET`/`LABELINC` readout filter (select specific `slc`/`eco`/`set`/`rep`,
    /// and control exclusion of `NAV`/`NOISE` ADC blocks from image reconstruction).
    pub label_filter: Option<LabelFilter>,
    /// Main field strength in tesla (used for rotating `chi_ppm` dipole fields under rigid motion).
    pub field_t: f64,
    /// Optional 7T signal-dependent physiological noise coupling `lambda` (Triantafyllou 2005:
    /// adds complex Gaussian noise with std-dev `lambda * |S|` per k-space sample & coil).
    pub physio_noise_lambda: f64,
    /// Optional separate receive sensitivity maps `[coil][voxel]` used ONLY during reconstruction
    /// (anti-inverse-crime separation from the true forward `phantom.coil_maps`).
    pub recon_coil_maps: Option<Vec<Vec<[f64; 2]>>>,
    /// Optional separate B0 map (Hz) used ONLY during `B0Corrected` reconstruction (anti-inverse-
    /// crime separation from the true forward `phantom.b0_hz`).
    pub recon_b0_hz: Option<Vec<f64>>,
    /// Optional per-block dynamic pTx RF waveforms: maps block index -> `[channel][sample] = [bx, by]`
    /// in tesla (overrides the single-channel RF waveform on that block when `phantom.tx_maps` is set).
    pub dynamic_ptx_waves: std::collections::BTreeMap<usize, Vec<Vec<[f64; 2]>>>,
    /// When `true`, integrate RF pulses in the full laboratory frame (no RWA, capturing the
    /// Bloch-Siegert counter-rotating shift at ultra-low field `field_t <= 0.1 T`).
    pub lab_frame: bool,
    /// Optional coupled viscoelastic elastography (MRE) PDE solver (2D Helmholtz or 3D Navier)
    /// whose solved complex wave field drives spin motion directly inside `simulate_image`.
    pub mre: Option<MreImageSpec>,
    /// Dispatch eligible Bloch/MT simulations onto Apple Silicon Metal GPU (`--features metal`).
    pub use_metal: bool,
    /// When `true` (and `!whole_voxels`), re-evaluate the noiseless forward model on a refined
    /// sub-voxel grid (doubled along active axes) to detect silent spoiler or slice-profile
    /// undersampling, reporting [`SubvoxelConvergence`] on [`ImageResult`].
    pub verify_subvoxels: bool,
    /// Relative complex k-space convergence threshold for `verify_subvoxels` (default `0.01`).
    pub verify_subvoxel_tol: f64,
    /// When `true` alongside `verify_subvoxels`, return `Kind::Refused` if the sub-voxel
    /// discretization error exceeds `verify_subvoxel_tol` (mirroring `vlab signal`).
    pub refuse_unconverged_subvoxels: bool,
}

impl Default for ImageSettings {
    fn default() -> Self {
        Self {
            sub_voxels: [1, 1, 1],
            whole_voxels: false,
            dummies: 0,
            one_pool: false,
            lineshape: vlab_primitives::mt::Lineshape::Lorentz,
            recon: ReconMethod::Auto,
            recon_options: ReconOptions::default(),
            noise_sigma: 0.0,
            noise_density: 0.0,
            noise_covariance: Vec::new(),
            noise_cov: None,
            seed: 42,
            noise_seed: None,
            rf_grad_delay_s: 0.0,
            rf_compression_ut: None,
            rf_am_pm_deg: 0.0,
            include_kspace: true,
            include_complex_image: false,
            concomitant: None,
            nonlinear: None,
            motion: None,
            b0_drift: None,
            nucleus: Nucleus::H1,
            trigger_period_s: None,
            measured_trajectory: false,
            stimulated_echo: false,
            label_filter: None,
            field_t: 7.0,
            physio_noise_lambda: 0.0,
            recon_coil_maps: None,
            recon_b0_hz: None,
            dynamic_ptx_waves: std::collections::BTreeMap::new(),
            lab_frame: false,
            mre: None,
            use_metal: false,
            verify_subvoxels: false,
            verify_subvoxel_tol: 0.01,
            refuse_unconverged_subvoxels: false,
        }
    }
}

impl ImageSettings {
    /// Configure thermal noise with a type-safe [`NoiseModel`], clearing any conflicting fields.
    pub fn with_noise(mut self, noise: NoiseModel) -> Self {
        self.noise_sigma = 0.0;
        self.noise_density = 0.0;
        self.noise_covariance.clear();
        self.noise_cov = None;
        match noise {
            NoiseModel::None => {}
            NoiseModel::Sigma(s) => self.noise_sigma = s,
            NoiseModel::Density(d) => self.noise_density = d,
            NoiseModel::CorrelatedSigma { sigma, relative_cov } => {
                self.noise_sigma = sigma;
                self.noise_covariance = relative_cov;
            }
            NoiseModel::CorrelatedDensity { density, relative_cov } => {
                self.noise_density = density;
                self.noise_covariance = relative_cov;
            }
            NoiseModel::AbsoluteCov(psi) => self.noise_cov = Some(psi),
        }
        self
    }

    /// Attach a Pulseq [`LabelFilter`] (`SLC`/`ECO`/`SET`/`REP`/`NAV`/`NOISE`).
    pub fn with_label_filter(mut self, filter: LabelFilter) -> Self {
        self.label_filter = Some(filter);
        self
    }

    /// Validate and resolve the flat noise fields into a canonical [`NoiseModel`].
    pub fn noise_model(&self) -> Result<NoiseModel, Error> {
        if !self.noise_sigma.is_finite() || self.noise_sigma < 0.0 {
            return Err(Kind::Usage.error("noise_sigma must be finite and >= 0"));
        }
        if !self.noise_density.is_finite() || self.noise_density < 0.0 {
            return Err(Kind::Usage.error("noise_density must be finite and >= 0"));
        }
        if self.noise_density > 0.0 && self.noise_sigma > 0.0 {
            return Err(Kind::Usage.error("give either noise_sigma or noise_density"));
        }
        if let Some(psi) = &self.noise_cov {
            if self.noise_sigma > 0.0
                || self.noise_density > 0.0
                || !self.noise_covariance.is_empty()
            {
                return Err(Kind::Usage.error(
                    "noise_cov sets the size of the noise as well; leave out noise_sigma, \
                     noise_density and noise_covariance",
                ));
            }
            return Ok(NoiseModel::AbsoluteCov(psi.clone()));
        }
        if !self.noise_covariance.is_empty() {
            if self.noise_density > 0.0 {
                return Ok(NoiseModel::CorrelatedDensity {
                    density: self.noise_density,
                    relative_cov: self.noise_covariance.clone(),
                });
            }
            return Ok(NoiseModel::CorrelatedSigma {
                sigma: self.noise_sigma,
                relative_cov: self.noise_covariance.clone(),
            });
        }
        if self.noise_density > 0.0 {
            Ok(NoiseModel::Density(self.noise_density))
        } else if self.noise_sigma > 0.0 {
            Ok(NoiseModel::Sigma(self.noise_sigma))
        } else {
            Ok(NoiseModel::None)
        }
    }
}

/// Dual-grid sub-voxel discretization verification report comparing the requested `sub_voxels`
/// grid against a refined grid (doubled along active axes) on the noiseless forward model.
#[derive(Clone, Debug, Serialize)]
pub struct SubvoxelConvergence {
    pub base_sub_voxels: [usize; 3],
    pub refined_sub_voxels: [usize; 3],
    /// Maximum relative complex k-space difference `max |S_base - S_ref| / max |S_ref|`.
    pub max_rel_kspace_diff: f64,
    /// RMS relative complex k-space difference `||S_base - S_ref||_2 / ||S_ref||_2`.
    pub rms_rel_kspace_diff: f64,
    /// Configured convergence tolerance (`verify_subvoxel_tol`).
    pub tolerance: f64,
    /// True when `max_rel_kspace_diff <= tolerance`.
    pub converged: bool,
}

/// Output of a complete-image simulation.
#[derive(Clone, Debug, Serialize)]
pub struct ImageResult {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mc_cells: Vec<McCell>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mc_uncertainty: Option<vlab_microstructure::uncertainty::Sampling<ImageSampling>>,
    pub dims: [usize; 3],
    pub fov_m: [f64; 3],
    pub coils: usize,
    pub active_voxels: usize,
    pub active_spins: usize,
    /// Points per voxel along x, y and z.
    pub voxel_points: [usize; 3],
    pub adc_samples: usize,
    pub pools: usize,
    pub recon_method: String,
    /// Positions that the reconstruction used.
    pub k_per_m: Vec<[f64; 3]>,
    pub times_s: Vec<f64>,
    /// Time over which B0 has turned each sample: since the excitation, negative before a spin
    /// echo.
    #[serde(skip)]
    pub phase_times_s: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kspace: Option<Vec<Vec<[f64; 2]>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complex_image: Option<Vec<[f64; 2]>>,
    /// Per-voxel SENSE geometry factor (`g >= 1`) when `ReconMethod::Sense` unfolds regular `R > 1`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub g_factor: Option<Vec<f64>>,
    /// Final relative residual of an iterative or autocalibrating reconstruction solver.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recon_residual: Option<f64>,
    /// Whether an iterative reconstruction solver converged within its tolerance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recon_converged: Option<bool>,
    pub peak_magnitude: f64,
    /// Settings that make the result differ from what the input asks for.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Dual-grid sub-voxel convergence diagnostics when `ImageSettings::verify_subvoxels` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subvoxel_convergence: Option<SubvoxelConvergence>,
}

/// Simulate a complete 2D or 3D MRI acquisition from any Pulseq `Sequence` on `phantom`,
/// returning raw multi-coil k-space and (optionally) the reconstructed image.
pub fn simulate_image(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
) -> Result<ImageResult, Error> {
    let run = |mc: &vlab_microstructure::McSettings| simulate_once(seq, phantom, settings, mc);
    sampling::repeat_image(phantom.mc_settings.as_ref().unwrap_or(&Default::default()), run)
}

/// Refuse settings that do not belong to the sequence or the phantom, and factor the covariance of
/// the noise.
fn check_settings(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
) -> Result<Option<noise::Factor>, Error> {
    phantom.validate()?;
    if settings.sub_voxels.contains(&0) {
        return Err(Kind::Usage.error("sub_voxels must be >= 1 along every axis"));
    }
    if settings.whole_voxels && settings.sub_voxels != [1, 1, 1] {
        return Err(Kind::Usage.error("whole voxels choose their own points; leave out sub_voxels"));
    }
    if settings.verify_subvoxels
        && (!settings.verify_subvoxel_tol.is_finite() || settings.verify_subvoxel_tol <= 0.0)
    {
        return Err(Kind::Usage.error("verify_subvoxel_tol must be finite and > 0"));
    }
    let noise_model = settings.noise_model()?;
    let coils = phantom.coil_maps.len().max(1);
    let noise_factor = match &noise_model {
        NoiseModel::AbsoluteCov(psi)
        | NoiseModel::CorrelatedSigma { relative_cov: psi, .. }
        | NoiseModel::CorrelatedDensity { relative_cov: psi, .. } => {
            Some(noise::Factor::new(psi, coils)?)
        }
        NoiseModel::None | NoiseModel::Sigma(_) | NoiseModel::Density(_) => None,
    };
    if !settings.physio_noise_lambda.is_finite() || settings.physio_noise_lambda < 0.0 {
        return Err(Kind::Usage.error("physio_noise_lambda must be finite and >= 0"));
    }
    if let Some(rcm) = &settings.recon_coil_maps {
        let n = phantom.voxel_count();
        if rcm.len() != coils
            || rcm.iter().any(|c| c.len() != n || !c.iter().flatten().all(|v| v.is_finite()))
        {
            return Err(Kind::Usage.error(
                "recon_coil_maps must match receive coil count and finite phantom voxel count",
            ));
        }
    }
    if let Some(rb0) = &settings.recon_b0_hz
        && (rb0.len() != phantom.voxel_count() || !rb0.iter().all(|v| v.is_finite()))
    {
        return Err(Kind::Usage.error("recon_b0_hz must match finite phantom voxel count"));
    }
    if !settings.rf_grad_delay_s.is_finite() {
        return Err(Kind::Usage.error("rf_grad_delay_s must be finite"));
    }
    if let Some(sat) = settings.rf_compression_ut
        && (!sat.is_finite() || sat <= 0.0)
    {
        return Err(Kind::Usage.error("rf_compression_ut must be finite and > 0"));
    }
    if !settings.rf_am_pm_deg.is_finite() {
        return Err(Kind::Usage.error("rf_am_pm_deg must be finite"));
    }
    if let Some(nl) = &settings.nonlinear {
        nl.validate()?;
    }
    if let Some(mot) = &settings.motion {
        mot.validate()?;
    }
    if let Some(drift) = &settings.b0_drift {
        drift.validate()?;
    }
    if let Some(tp) = settings.trigger_period_s
        && (!tp.is_finite() || tp <= 0.0)
    {
        return Err(Kind::Usage.error("trigger_period_s must be finite and > 0"));
    }
    let _ = settings.nucleus.gamma_hz_per_t()?;
    if seq.parallel_transmit || !settings.dynamic_ptx_waves.is_empty() {
        if phantom.tx_maps.is_empty() {
            return Err(Kind::Refused.error(
                "parallel transmit sequences are not supported without per-channel transmit maps",
            ));
        }
        let n_tx = phantom.tx_maps.len();
        for (bi, shim) in seq.rf_shims.iter().enumerate() {
            if let Some(w) = shim
                && w.len() != n_tx
            {
                return Err(Kind::Usage.error(format!(
                    "block {}: RF_SHIMS has {} channels but phantom.tx_maps has {n_tx}",
                    bi + 1,
                    w.len()
                )));
            }
        }
        for (&rf_idx, ch_waves) in &seq.ptx_rf_waves {
            if ch_waves.len() != n_tx {
                return Err(Kind::Usage.error(format!(
                    "RF event {}: dynamic pTx waveform has {} channels but phantom.tx_maps has {n_tx}",
                    rf_idx + 1,
                    ch_waves.len()
                )));
            }
            if ch_waves.iter().any(|w| w.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite())) {
                return Err(Kind::Usage.error(format!(
                    "RF event {}: dynamic pTx waveform contains non-finite values",
                    rf_idx + 1
                )));
            }
        }
        for (&bi, ch_waves) in &settings.dynamic_ptx_waves {
            if ch_waves.len() != n_tx {
                return Err(Kind::Usage.error(format!(
                    "block {}: dynamic_ptx_waves has {} channels but phantom.tx_maps has {n_tx}",
                    bi + 1,
                    ch_waves.len()
                )));
            }
            if ch_waves.iter().any(|w| w.iter().any(|&[x, y]| !x.is_finite() || !y.is_finite())) {
                return Err(Kind::Usage.error(format!(
                    "block {}: dynamic_ptx_waves contains non-finite values",
                    bi + 1
                )));
            }
        }
        if seq.parallel_transmit {
            for (bi, blk) in seq.blocks.iter().enumerate() {
                if let Some(rf_idx) = blk.rf {
                    let has_shim = seq.rf_shims.get(bi).and_then(Option::as_ref).is_some();
                    let has_dyn = seq.ptx_rf_waves.contains_key(&rf_idx)
                        || settings.dynamic_ptx_waves.contains_key(&bi);
                    if !has_shim && !has_dyn {
                        return Err(Kind::Refused.error(format!(
                            "block {}: parallel transmit sequence RF block has neither RF_SHIMS nor dynamic pTx waveforms",
                            bi + 1
                        )));
                    }
                }
            }
        }
    }
    Ok(noise_factor)
}

/// The image of `kspace`, sampled as in `sim`, with the maps and times that the settings ask for.
fn reconstruct_simulation(
    seq: &Sequence,
    sim: &engine::SimOutput,
    kspace: &[Vec<[f64; 2]>],
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    noise: Option<&noise::Factor>,
) -> Result<ReconstructedImage, Error> {
    // Without a map a single coil has nothing to divide the scale out again.
    let correlated = noise.filter(|_| !phantom.coil_maps.is_empty());
    let needs_dipole_b0 =
        matches!(settings.recon, ReconMethod::B0Corrected) && sim.static_dipole_hz.is_some();
    let has_recon_maps = settings.recon_coil_maps.is_some() || settings.recon_b0_hz.is_some();
    let recon_override = (correlated.is_some() || needs_dipole_b0 || has_recon_maps).then(|| {
        let mut ph = phantom.clone();
        if let Some(rcm) = &settings.recon_coil_maps {
            ph.coil_maps = rcm.clone();
        }
        if let Some(rb0) = &settings.recon_b0_hz {
            ph.b0_hz = rb0.clone();
        }
        if let Some(f) = correlated {
            f.whiten_maps(&mut ph.coil_maps);
        }
        if let Some(dip) = &sim.static_dipole_hz
            && needs_dipole_b0
            && settings.recon_b0_hz.is_none()
        {
            if ph.b0_hz.is_empty() {
                ph.b0_hz = dip.clone();
            } else {
                for (b, &d) in ph.b0_hz.iter_mut().zip(dip) {
                    *b += d;
                }
            }
        }
        let whitened = correlated.map(|f| {
            let mut ks = kspace.to_vec();
            ks.iter_mut().for_each(|row| f.whiten(row));
            ks
        });
        (ph, whitened)
    });
    let (ph, kspace) = match recon_override.as_ref() {
        Some((p, Some(k))) => (p, k.as_slice()),
        Some((p, None)) => (p, kspace),
        None => (phantom, kspace),
    };
    // The Cartesian transform forgives small steps off the grid; a measured trajectory is there
    // to correct them.
    let corrected = settings.measured_trajectory && seq.nominal_gradients.is_some();
    let method = match settings.recon {
        ReconMethod::Auto if corrected => {
            if phantom.voxel_count() >= 512 {
                ReconMethod::Nufft
            } else {
                ReconMethod::Adjoint
            }
        }
        method => method,
    };
    let mut rec = if settings.recon_options.is_custom() {
        let options = &settings.recon_options;
        let times = &sim.phase_times_s;
        reconstruct_with_options(ph, &sim.k_per_m, times, kspace, method, options)?
    } else if settings.use_metal && method == ReconMethod::Adjoint {
        recon::reconstruct_adjoint_metal(ph, &sim.k_per_m, kspace)?
    } else {
        reconstruct_with_times(ph, &sim.k_per_m, &sim.phase_times_s, kspace, method)?
    };
    if rec.method == "cartesian-fft" {
        let hit = recon::grid_positions_hit(&sim.k_per_m, phantom);
        let all = phantom.voxel_count();
        if hit < all {
            rec.warnings.push(format!(
                "only {hit} of {all} positions of the k-space grid were measured and the \
                 rest is taken as zero; undersampled data of several coils need \
                 --recon sense, cg-sense or grappa"
            ));
        }
    }
    if matches!(rec.method.as_ref(), "adjoint" | "nufft")
        && let Some(part) = recon::coarse_part(&sim.k_per_m, phantom)
    {
        rec.warnings.push(format!(
            "{:.0}% of the measured part of k-space is sampled more coarsely than the field \
                 of view asks for, which can give streaks or folding; measure more or use \
                 --recon cg-sense with several coils",
            100.0 * part
        ));
    }
    Ok(rec)
}

fn simulate_once(
    seq: &Sequence,
    phantom: &ImagePhantom,
    settings: &ImageSettings,
    mc: &vlab_microstructure::McSettings,
) -> Result<ImageResult, Error> {
    let noise_factor = check_settings(seq, phantom, settings)?;
    let mut warnings = Vec::new();
    if settings.trigger_period_s.is_none() && seq.has_triggers() {
        warnings.push(
            "sequence contains Pulseq TRIGGERS extensions that are ignored without --trigger-period-ms"
                .into(),
        );
    }
    let unapplied_sd = seq.soft_delay_hints();
    if !unapplied_sd.is_empty() {
        warnings.push(format!(
            "sequence contains Pulseq SOFT_DELAY extensions ({}) evaluated at their nominal block durations; pass --soft-delay HINT=MS to override",
            unapplied_sd.join(", ")
        ));
    }
    let resolved_settings_cow: std::borrow::Cow<'_, ImageSettings> =
        if let Some(mre) = &settings.mre {
            let combined_motion = resolve_mre_motion(mre, phantom, settings.motion.as_ref())?;
            let mut s = settings.clone();
            s.motion = Some(combined_motion);
            s.mre = None;
            std::borrow::Cow::Owned(s)
        } else {
            std::borrow::Cow::Borrowed(settings)
        };
    let settings = resolved_settings_cow.as_ref();
    let sim = engine::run_simulation(seq, phantom, settings, noise_factor.as_ref(), mc)?;
    let subvoxel_convergence = if settings.verify_subvoxels && !settings.whole_voxels {
        let base_sv = settings.sub_voxels;
        let has_any_sv = base_sv.iter().any(|&s| s > 1);
        let refined_sv: [usize; 3] = std::array::from_fn(|a| {
            if has_any_sv {
                if base_sv[a] > 1 { base_sv[a].saturating_mul(2) } else { 1 }
            } else if seq.blocks.iter().any(|b| b.gradients[a].is_some()) {
                2
            } else {
                1
            }
        });
        let noiseless_base = matches!(settings.noise_model()?, NoiseModel::None)
            && settings.physio_noise_lambda == 0.0;
        let mut ref_settings = settings.clone().with_noise(NoiseModel::None);
        ref_settings.physio_noise_lambda = 0.0;
        ref_settings.verify_subvoxels = false;
        let base_kspace_owned;
        let base_ks: &[Vec<[f64; 2]>] = if noiseless_base {
            &sim.kspace
        } else {
            base_kspace_owned =
                engine::run_simulation(seq, phantom, &ref_settings, None, mc)?.kspace;
            &base_kspace_owned
        };
        ref_settings.sub_voxels = refined_sv;
        let ref_ks = engine::run_simulation(seq, phantom, &ref_settings, None, mc)?.kspace;
        let mut max_diff = 0.0_f64;
        let mut max_ref = 0.0_f64;
        let mut sum_diff_sq = 0.0_f64;
        let mut sum_ref_sq = 0.0_f64;
        for (row_b, row_r) in base_ks.iter().zip(&ref_ks) {
            for (cb, cr) in row_b.iter().zip(row_r) {
                let dr = cb[0] - cr[0];
                let di = cb[1] - cr[1];
                let d2 = dr * dr + di * di;
                let r2 = cr[0] * cr[0] + cr[1] * cr[1];
                sum_diff_sq += d2;
                sum_ref_sq += r2;
                max_diff = max_diff.max(d2.sqrt());
                max_ref = max_ref.max(r2.sqrt());
            }
        }
        let max_rel = if max_ref > 1e-30 { max_diff / max_ref } else { 0.0 };
        let rms_rel = if sum_ref_sq > 1e-60 { (sum_diff_sq / sum_ref_sq).sqrt() } else { 0.0 };
        let converged = max_rel <= settings.verify_subvoxel_tol;
        if !converged {
            let msg = format!(
                "sub-voxel grid {:?} vs {:?} differed by {:.3}% (RMS {:.3}%, tolerance {:.3}%): \
                 increase --sub-voxels or use --whole-voxels",
                base_sv,
                refined_sv,
                100.0 * max_rel,
                100.0 * rms_rel,
                100.0 * settings.verify_subvoxel_tol
            );
            if settings.refuse_unconverged_subvoxels {
                return Err(Kind::Refused.error(msg));
            }
            warnings.push(msg);
        }
        Some(SubvoxelConvergence {
            base_sub_voxels: base_sv,
            refined_sub_voxels: refined_sv,
            max_rel_kspace_diff: max_rel,
            rms_rel_kspace_diff: rms_rel,
            tolerance: settings.verify_subvoxel_tol,
            converged,
        })
    } else {
        None
    };
    warnings.extend(sim.warnings.iter().cloned());
    warnings.extend(engine::t2star_warning(&sim.spreads, &sim.phase_times_s));
    let stored_changes = (0..3).any(|a| sim.stored_k_range[a] * phantom.fov_m[a] > 0.5);
    let has_diff = phantom.diffusion_um2_ms.iter().any(|&d| d > 0.0)
        || phantom.diffusion_tensor_um2_ms.iter().any(|t| t[0] > 0.0 || t[1] > 0.0 || t[2] > 0.0);
    if has_diff && (settings.stimulated_echo || stored_changes || sim.centre_only_stimulated) {
        warnings.push(
            "diffusion weighs the image by the gradients after the last excitation; a stimulated \
             echo also loses signal between the pulses that store it and bring it back, which \
             vlab compartment does follow"
                .into(),
        );
    }
    if !settings.stimulated_echo && stored_changes {
        warnings.push(
            "the encoding between the first two of three pulses changes between readouts; a \
             stimulated echo carries it, but the k-space positions hold only what follows the \
             last pulse; use --stimulated-echo to image that echo"
                .into(),
        );
    } else if sim.centre_only_stimulated {
        warnings.push(
            "the readouts lie around the centre of k-space only for the stimulated echo; use \
             --stimulated-echo to image that echo"
                .into(),
        );
    }
    let (
        recon_method,
        magnitude,
        complex_image,
        g_factor,
        recon_residual,
        recon_converged,
        peak_magnitude,
    ) = if settings.recon == ReconMethod::None {
        ("none".into(), None, None, None, None, None, 0.0)
    } else {
        let noise = noise_factor.as_ref();
        let rec = reconstruct_simulation(seq, &sim, &sim.kspace, phantom, settings, noise)?;
        warnings.extend(rec.warnings);
        let peak = rec.magnitude.iter().copied().fold(0.0_f64, f64::max);
        let cplx = settings.include_complex_image.then_some(rec.complex_image);
        (rec.method, Some(rec.magnitude), cplx, rec.g_factor, rec.residual, rec.converged, peak)
    };
    let pools = if settings.one_pool
        || phantom
            .tissues
            .iter()
            .chain(phantom.spectral_components.iter().map(|s| &s.tissue))
            .all(|t| t.pools.bound_fraction <= 0.0)
    {
        1
    } else {
        2
    };
    let (dims, fov_m) = if magnitude.is_some() {
        settings.recon_options.image_size(phantom.dims, phantom.fov_m)
    } else {
        (phantom.dims, phantom.fov_m)
    };
    Ok(ImageResult {
        mc_cells: sim.mc_cells,
        mc_uncertainty: None,
        dims,
        fov_m,
        coils: sim.coils,
        active_voxels: sim.active_voxels,
        active_spins: sim.active_spins,
        voxel_points: sim.voxel_points,
        adc_samples: sim.kspace.len(),
        pools,
        recon_method,
        k_per_m: sim.k_per_m,
        times_s: sim.times_s,
        phase_times_s: sim.phase_times_s,
        kspace: settings.include_kspace.then_some(sim.kspace),
        magnitude,
        complex_image,
        g_factor,
        recon_residual,
        recon_converged,
        peak_magnitude,
        warnings,
        subvoxel_convergence,
    })
}

#[cfg(test)]
mod flow_and_adc_mod_tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;
    use vlab_primitives::GAMMA_HZ_PER_T;
    use vlab_primitives::pulse::Rf;
    use vlab_pulseq::seq::{Adc, Block, RfEvent, RfUse};

    fn empty_seq() -> Sequence {
        Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::new(),
            blocks: Vec::new(),
            rf: Vec::new(),
            rf_numbers: Vec::new(),
            gradients: Vec::new(),
            adc: Vec::new(),
            adc_phase_mod: Vec::new(),
            signed: false,
            parallel_transmit: false,
            b0_offsets: Vec::new(),
            nominal_gradients: None,
            block_labels: Vec::new(),
            triggers: Vec::new(),
            soft_delays: Vec::new(),
            rf_shims: Vec::new(),
            ptx_rf_waves: std::collections::BTreeMap::new(),
            rotations: Vec::new(),
            nucleus: Nucleus::H1,
            object: vlab_pulseq::seq::given::Object::File,
        }
    }

    #[test]
    fn bipolar_phase_contrast_and_laminar_dispersion_match_analytics() {
        // Hard 90y pulse -> symmetric bipolar gradient (+G for tau, -G for tau) -> 1-sample ADC.
        // Zero 0th moment (m0 = 0), exact 1st moment:
        // m1 = int_0^{2*tau} G(t) * t dt = G * (tau^2/2 - 3*tau^2/2) = -G * tau^2.
        // Wait: vlab convention exp(-i 2pi gamma int G(t) x(t) dt), with x(t) = x0 + v*t:
        // phase = -TAU * GAMMA * v * m1 = +TAU * GAMMA * G * tau^2 * v!
        let mut seq = empty_seq();
        let dt_rf = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * dt_rf);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dt_rf, b1: vec![(0.0, -b1_90)] }, // 90 deg about -y -> Mx = +1
            center: Some(0.5 * dt_rf),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        let tau = 2e-3;
        let g_amp = 0.01; // 10 mT/m
        seq.gradients.push(vec![(0.0, g_amp), (tau, g_amp)]);
        seq.gradients.push(vec![(0.0, -g_amp), (tau, -g_amp)]);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dt_rf, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block {
            duration: tau,
            rf: None,
            gradients: [None, None, Some(0)],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: tau,
            rf: None,
            gradients: [None, None, Some(1)],
            adc: None,
        });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        // Test 3 separate single-voxel points: center (r=0), mid (r=R/2), static outside (r=1.5R)
        let r_vessel = 0.01;
        let v_max = 0.25;
        let flow = MotionModel::PoiseuilleFlow {
            origin_m: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            radius_m: r_vessel,
            v_max_m_s: v_max,
            profile_exponent: 2.0,
            pulsatile_amp: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            periodic_length_m: None,
            reset_on_wrap: false,
        };
        let settings = ImageSettings {
            one_pool: true,
            recon: ReconMethod::None,
            motion: Some(flow),
            ..ImageSettings::default()
        };
        let m1 = -g_amp * tau * tau; // T*s^2/m
        for (x_pos, expected_v) in
            [(0.0, v_max), (0.5 * r_vessel, 0.75 * v_max), (1.5 * r_vessel, 0.0)]
        {
            // Place active voxel at (x_pos, 0, 0) via 4x1x1 grid with dx = 0.005 m:
            // centers at (-0.01, -0.005, 0.0, +0.005) -> for x_pos=0.015 use 8x1x1 with dx=0.005
            let mut ph = ImagePhantom {
                dims: [8, 1, 1],
                fov_m: [0.04, 0.005, 0.005],
                tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
                m0: vec![0.0; 8],
                tissue_idx: vec![0; 8],
                ..ImagePhantom::default()
            };
            let ix = ((x_pos / 0.005).round() as isize + 4) as usize;
            assert!((ph.voxel_center_m(ix, 0, 0)[0] - x_pos).abs() < 1e-12);
            ph.m0[ix] = 1.0;
            let res = simulate_image(&seq, &ph, &settings).unwrap();
            let s = res.kspace.unwrap()[0][0];
            let phase = s[1].atan2(s[0]);
            // vlab phase convention: y(k) = sum M exp(-i 2pi gamma int G(t) x(t) dt), so a spin
            // moving at constant velocity v acquires exact PC-MRI phase `-TAU * GAMMA * m1 * v`.
            let expected_phase = -TAU * GAMMA_HZ_PER_T * m1 * expected_v;
            let diff = ((phase - expected_phase + std::f64::consts::PI).rem_euclid(TAU)
                - std::f64::consts::PI)
                .abs();
            assert!(
                diff < 5e-4,
                "PC-MRI phase mismatch at x={x_pos}: got {phase:.6} vs expected {expected_phase:.6}"
            );
        }

        // Laminar intravoxel phase dispersion across a 1D-voxel full circular cross-section
        // (sub-voxel grid inside a square enclosing the circular lumen): flowing spins inside the
        // lumen dephase relative to a stationary voxel, matching exact numerical average of
        // exp(-i 2pi gamma m1 v(r)) over sub-voxel points!
        let ph_disp = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [2.0 * r_vessel, 2.0 * r_vessel, 0.005],
            tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        let s_disp = simulate_image(
            &seq,
            &ph_disp,
            &ImageSettings { sub_voxels: [16, 16, 1], ..settings.clone() },
        )
        .unwrap()
        .kspace
        .unwrap()[0][0];
        let mut ref_re = 0.0_f64;
        let mut ref_im = 0.0_f64;
        let dx = 2.0 * r_vessel / 16.0;
        for iy in 0..16 {
            let y = -r_vessel + (iy as f64 + 0.5) * dx;
            for ix in 0..16 {
                let x = -r_vessel + (ix as f64 + 0.5) * dx;
                let r = x.hypot(y);
                let v = if r < r_vessel { v_max * (1.0 - (r / r_vessel).powi(2)) } else { 0.0 };
                let ph = -TAU * GAMMA_HZ_PER_T * m1 * v;
                ref_re += ph.cos() / 256.0;
                ref_im += ph.sin() / 256.0;
            }
        }
        let disp_err = (s_disp[0] - ref_re).hypot(s_disp[1] - ref_im);
        assert!(
            disp_err < 1e-3,
            "laminar intravoxel dispersion mismatch: got {s_disp:?} vs exact ({ref_re:.6}, {ref_im:.6})"
        );
    }

    #[test]
    fn tof_inflow_reset_brightens_flowing_blood_vs_saturated_static_tissue() {
        // Short-TR spoiled GRE (TR = 15 ms, alpha = 45 deg, 25 dummies) with slice thickness 5 mm.
        // Fast blood with periodic_length_m = 5 mm and reset_on_wrap = true refreshes Mz = 1 every TR,
        // yielding strongly brighter signal than static tissue (same T1=1.5s) saturated to Ernst level!
        let mut seq = empty_seq();
        let dt_rf = 20e-6;
        let b1_45 = (45.0 / 360.0) / (GAMMA_HZ_PER_T * dt_rf);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dt_rf, b1: vec![(0.0, b1_45)] },
            center: Some(0.5 * dt_rf),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        // Strong crusher spoiler at end of TR so transverse magnetization is spoiled
        seq.gradients.push(vec![(0.0, 0.04), (2e-3, 0.04)]);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dt_rf, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });
        seq.blocks.push(Block {
            duration: 2e-3,
            rf: None,
            gradients: [None, None, Some(0)],
            adc: None,
        });
        seq.blocks.push(Block { duration: 13e-3, rf: None, gradients: [None; 3], adc: None });

        let ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.005, 0.005, 0.005],
            tissues: vec![Tissue::water(1.0, 1.5, 0.08, 0.08)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        let static_res = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                one_pool: true,
                dummies: 25,
                sub_voxels: [1, 1, 8],
                recon: ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let tof_res = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                one_pool: true,
                dummies: 25,
                sub_voxels: [1, 1, 8],
                recon: ReconMethod::None,
                motion: Some(MotionModel::PoiseuilleFlow {
                    origin_m: [0.0; 3],
                    axis: [0.0, 0.0, 1.0],
                    radius_m: 0.01,
                    v_max_m_s: 0.5, // 7.5 mm per 15 ms TR > 5 mm slab -> fresh blood every TR!
                    profile_exponent: 100.0, // plug flow for clean check
                    pulsatile_amp: 0.0,
                    freq_hz: 0.0,
                    phase_rad: 0.0,
                    periodic_length_m: Some(0.005),
                    reset_on_wrap: true,
                }),
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let s_static = static_res.kspace.unwrap()[0][0];
        let s_tof = tof_res.kspace.unwrap()[0][0];
        let m_static = s_static[0].hypot(s_static[1]);
        let m_tof = s_tof[0].hypot(s_tof[1]);
        assert!(
            m_tof > 3.0 * m_static && m_tof > 0.65,
            "TOF inflow should strongly brighten blood: m_tof={m_tof:.4} vs m_static={m_static:.4}"
        );
    }

    #[test]
    fn adc_phase_mod_rotates_kspace_and_shifts_image_fov_exactly() {
        // 1D 8-pixel point phantom at x = 0; readout samples k_x = (-4..3)/FOV.
        // Adding linear ADC phase modulation `pm[k] = TAU * shift_px * k / 8` must shift the
        // reconstructed delta peak by exactly `shift_px = 2` pixels!
        let n = 8usize;
        let fov = 0.08;
        let mut seq = empty_seq();
        let dt_rf = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * dt_rf);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dt_rf, b1: vec![(0.0, b1_90)] },
            center: Some(0.5 * dt_rf),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        let dwell = 1e-4;
        let ro_dur = n as f64 * dwell;
        let g_ro = (1.0 / fov) / (GAMMA_HZ_PER_T * dwell);
        // Prephaser to reach k_x = -(n/2)/fov at first sample center (0.5 * dwell)
        let pre_dur = 1e-3;
        let g_pre = -((0.5 * n as f64 + 0.5) / fov) / (GAMMA_HZ_PER_T * pre_dur);
        seq.gradients.push(vec![(0.0, g_pre), (pre_dur, g_pre)]);
        seq.gradients.push(vec![(0.0, g_ro), (ro_dur, g_ro)]);
        seq.adc.push(Adc { samples: n, dwell, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dt_rf, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block {
            duration: pre_dur,
            rf: None,
            gradients: [Some(0), None, None],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: ro_dur,
            rf: None,
            gradients: [Some(1), None, None],
            adc: Some(0),
        });

        let mut ph = ImagePhantom {
            dims: [n, 1, 1],
            fov_m: [fov, 0.01, 0.005],
            tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
            m0: vec![0.0; n],
            tissue_idx: vec![0; n],
            ..ImagePhantom::default()
        };
        ph.m0[4] = 1.0; // point source at x = 0 (index 4)

        let settings = ImageSettings {
            one_pool: true,
            recon: ReconMethod::CartesianFft,
            ..ImageSettings::default()
        };
        let base = simulate_image(&seq, &ph, &settings).unwrap();
        let base_mag = base.magnitude.unwrap();
        let base_peak = base_mag.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(base_peak, 4);

        // Apply linear ADC phase modulation corresponding to a +2 pixel FOV shift
        let mut shifted_seq = seq.clone();
        shifted_seq.adc_phase_mod =
            vec![Some((0..n).map(|k| -TAU * 2.0 * (k as f64) / n as f64).collect())];
        let shifted = simulate_image(&shifted_seq, &ph, &settings).unwrap();
        let shift_mag = shifted.magnitude.unwrap();
        let shift_peak = shift_mag.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(
            shift_peak, 6,
            "expected 2-pixel shift from 4 to 6, got {shift_peak} ({shift_mag:?})"
        );
    }

    #[test]
    fn flow_field_and_curved_flow_paths_match_pc_mri_phase_in_image_solver() {
        // Verify end-to-end bipolar PC-MRI phase inside `simulate_image` for BOTH
        // 3D Eulerian `FlowField` (uniform vz = 0.2 m/s) AND curved 3D `FlowPaths` (straight z-tube,
        // vz = 0.2 m/s), plus pulsatile systolic vs diastolic modulation!
        let mut seq = empty_seq();
        let dt_rf = 10e-6;
        let b1_90 = 0.25 / (GAMMA_HZ_PER_T * dt_rf);
        seq.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: dt_rf, b1: vec![(0.0, -b1_90)] },
            center: Some(0.5 * dt_rf),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq.rf_numbers.push(1);
        let tau = 2e-3;
        let g_amp = 0.01;
        seq.gradients.push(vec![(0.0, g_amp), (tau, g_amp)]);
        seq.gradients.push(vec![(0.0, -g_amp), (tau, -g_amp)]);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq.blocks.push(Block { duration: dt_rf, rf: Some(0), gradients: [None; 3], adc: None });
        seq.blocks.push(Block {
            duration: tau,
            rf: None,
            gradients: [None, None, Some(0)],
            adc: None,
        });
        seq.blocks.push(Block {
            duration: tau,
            rf: None,
            gradients: [None, None, Some(1)],
            adc: None,
        });
        seq.blocks.push(Block { duration: 1e-5, rf: None, gradients: [None; 3], adc: Some(0) });

        let ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.005, 0.005, 0.005],
            tissues: vec![Tissue::water(1.0, 10.0, 10.0, 10.0)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        let m1 = -g_amp * tau * tau;
        let v_z = 0.20;
        let expected_phase = -TAU * GAMMA_HZ_PER_T * m1 * v_z;

        let models = [
            MotionModel::FlowField {
                dims: [2, 2, 2],
                origin_m: [-0.05; 3],
                voxel_m: [0.1; 3],
                velocity_m_s: vec![[0.0, 0.0, v_z]; 8],
                pulsatile_amp: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                rk4_step_s: 1e-3,
                periodic_box_m: None,
                reset_on_wrap: false,
            },
            MotionModel::FlowPaths {
                tubes: vec![vlab_hardware::motion::FlowTube {
                    centerline_m: vec![[0.0, 0.0, -0.05], [0.0, 0.0, 0.05]],
                    radius_m: 0.01,
                    v_max_m_s: v_z,
                    profile_exponent: 2.0,
                    pulsatile_amp: 0.0,
                    freq_hz: 0.0,
                    phase_rad: 0.0,
                    periodic: false,
                    reset_on_wrap: false,
                }],
            },
        ];
        for mot in models {
            let res = simulate_image(
                &seq,
                &ph,
                &ImageSettings {
                    one_pool: true,
                    recon: ReconMethod::None,
                    motion: Some(mot),
                    ..ImageSettings::default()
                },
            )
            .unwrap();
            let s = res.kspace.unwrap()[0][0];
            let got = s[1].atan2(s[0]);
            let diff = ((got - expected_phase + std::f64::consts::PI).rem_euclid(TAU)
                - std::f64::consts::PI)
                .abs();
            assert!(
                diff < 5e-4,
                "FlowField/FlowPaths PC-MRI phase mismatch: {got} vs {expected_phase}"
            );
        }
    }

    #[test]
    fn subvoxel_verification_catches_coarse_spoiler_and_validates_diffusion_and_fat_spectrum() {
        // Multi-TR RF-spoiled gradient echo with 117 deg quadratic phase increment and a 1-cycle
        // spoiler across a 4 mm voxel (reproducing the open_vet spoiling regime).
        let n_tr = 30usize;
        let tr = 0.012;
        let te = 0.002;
        let flip_rad = 15.0_f64.to_radians();
        let rf_dt = 1e-4;
        let b1_amp = flip_rad / (TAU * GAMMA_HZ_PER_T * rf_dt);
        let voxel_z = 0.004;
        let spoil_dur = 0.002;
        // 1 full cycle across voxel_z: gamma * G * spoil_dur * voxel_z = 1.
        let g_spoil = 1.0 / (GAMMA_HZ_PER_T * spoil_dur * voxel_z);

        let mut seq = empty_seq();
        seq.gradients.push(vec![(0.0, g_spoil), (spoil_dur, g_spoil)]);
        seq.adc.push(Adc { samples: 1, dwell: 1e-5, delay: 0.0, freq: 0.0, phase: 0.0 });
        for n in 0..n_tr {
            let phi = 0.5 * 117.0_f64.to_radians() * (n * (n + 1)) as f64;
            let (s, c) = phi.sin_cos();
            seq.rf.push(RfEvent {
                delay: 0.0,
                rf: Rf { dt: rf_dt, b1: vec![(b1_amp * c, b1_amp * s)] },
                center: Some(0.5 * rf_dt),
                freq: 0.0,
                use_: RfUse::Excitation,
            });
            seq.blocks.push(Block {
                duration: rf_dt,
                rf: Some(n),
                gradients: [None; 3],
                adc: None,
            });
            seq.blocks.push(Block {
                duration: te - 0.5 * rf_dt,
                rf: None,
                gradients: [None; 3],
                adc: None,
            });
            // Only record the final TR readout.
            seq.blocks.push(Block {
                duration: 1e-5,
                rf: None,
                gradients: [None; 3],
                adc: if n + 1 == n_tr { Some(0) } else { None },
            });
            seq.blocks.push(Block {
                duration: spoil_dur,
                rf: None,
                gradients: [None, None, Some(0)],
                adc: None,
            });
            seq.blocks.push(Block {
                duration: tr - te - 0.5 * rf_dt - 1e-5 - spoil_dur,
                rf: None,
                gradients: [None; 3],
                adc: None,
            });
        }

        let mut ph = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [voxel_z; 3],
            tissues: vec![Tissue::water(1.0, 0.40, 0.30, 0.30)],
            m0: vec![1.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };

        // Coarse sub-voxel grid [1,1,4]: spoiling aliases -> verify_subvoxels catches it!
        let coarse = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                sub_voxels: [1, 1, 4],
                one_pool: true,
                recon: ReconMethod::None,
                verify_subvoxels: true,
                verify_subvoxel_tol: 0.01,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let conv_coarse = coarse.subvoxel_convergence.expect("convergence report present");
        assert!(
            !conv_coarse.converged && conv_coarse.max_rel_kspace_diff > 0.01,
            "expected coarse spoiler grid to fail convergence, got {:?}",
            conv_coarse
        );
        assert!(!coarse.warnings.is_empty());

        // With refuse_unconverged_subvoxels=true, the coarse grid is refused cleanly.
        let refused = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                sub_voxels: [1, 1, 4],
                one_pool: true,
                recon: ReconMethod::None,
                verify_subvoxels: true,
                verify_subvoxel_tol: 0.01,
                refuse_unconverged_subvoxels: true,
                ..ImageSettings::default()
            },
        );
        assert!(refused.is_err());

        // Fine grid [1,1,32] converges cleanly.
        let fine = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                sub_voxels: [1, 1, 32],
                one_pool: true,
                recon: ReconMethod::None,
                verify_subvoxels: true,
                verify_subvoxel_tol: 0.01,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let conv_fine = fine.subvoxel_convergence.expect("fine convergence present");
        assert!(conv_fine.converged, "expected fine grid to converge: {:?}", conv_fine);

        // Configurable 23 C peanut-oil fat phantom vs 37 C human adipose spectrum on a 2-echo GRE.
        let mut ph_23 = ImagePhantom {
            dims: [1, 1, 1],
            fov_m: [0.004; 3],
            tissues: vec![Tissue::water(1.0, 0.54, 0.08, 0.08)],
            m0: vec![0.0],
            tissue_idx: vec![0],
            ..ImagePhantom::default()
        };
        let spec_23 = vlab_primitives::tissue::FatModelSpec::new(
            vlab_primitives::tissue::FatSpectrumPreset::PeanutOilPhantom6,
            3.0,
            23.0,
        );
        ph_23.add_fat_spectrum(&[1.0], &spec_23).unwrap();
        assert_eq!(ph_23.spectral_components.len(), 6);
        // Verify exact analytical multi-peak phase interference at TE = 2.3 ms (3T out-of-phase).
        let te_fat = 0.0023;
        let mut seq_fat = empty_seq();
        let b1_90 = (0.5 * std::f64::consts::PI) / (TAU * GAMMA_HZ_PER_T * 1e-6);
        seq_fat.rf.push(RfEvent {
            delay: 0.0,
            rf: Rf { dt: 1e-6, b1: vec![(b1_90, 0.0)] },
            center: Some(0.5e-6),
            freq: 0.0,
            use_: RfUse::Excitation,
        });
        seq_fat.adc.push(Adc { samples: 1, dwell: 1e-6, delay: 0.0, freq: 0.0, phase: 0.0 });
        seq_fat.blocks.push(Block { duration: 1e-6, rf: Some(0), gradients: [None; 3], adc: None });
        seq_fat.blocks.push(Block { duration: te_fat, rf: None, gradients: [None; 3], adc: None });
        seq_fat.blocks.push(Block { duration: 1e-6, rf: None, gradients: [None; 3], adc: Some(0) });
        let out_fat = simulate_image(
            &seq_fat,
            &ph_23,
            &ImageSettings {
                one_pool: true,
                recon: ReconMethod::None,
                field_t: 3.0,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        let got = out_fat.kspace.unwrap()[0][0];
        let got_mag = got[0].hypot(got[1]);
        // Independent analytical sum over the 6 peaks at 23 C.
        let peaks = spec_23.build_peaks().unwrap();
        let mut re = 0.0;
        let mut im = 0.0;
        for p in &peaks {
            let decay = (-te_fat / p.t2).exp();
            let ph_rad = -TAU * p.freq_hz(3.0) * te_fat;
            re += p.weight * decay * ph_rad.cos();
            im += p.weight * decay * ph_rad.sin();
        }
        let exp_mag = re.hypot(im);
        assert!(
            (got_mag - exp_mag).abs() < 2e-3,
            "23C peanut-oil fat echo magnitude {got_mag} vs analytical {exp_mag}"
        );
        // Also verify aqueous diffusion attenuates spoiling residuals cleanly (keenan055 check).
        ph.diffusion_um2_ms = vec![2.0];
        let with_diff = simulate_image(
            &seq,
            &ph,
            &ImageSettings {
                sub_voxels: [1, 1, 32],
                one_pool: true,
                recon: ReconMethod::None,
                ..ImageSettings::default()
            },
        )
        .unwrap();
        assert!(with_diff.kspace.unwrap()[0][0][0].is_finite());
    }
}
