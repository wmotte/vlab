//! 3D microstructural Monte-Carlo random-walk diffusion simulator.
//!
//! Goes beyond the Gaussian Phase Approximation (GPA) in `compartment`:
//! - Exact spin phase accumulation `phi = gamma * int g(t) . r(t) dt` for arbitrary
//!   PGSE (finite gradient lobes), OGSE, DDE, or Pulseq `.seq` gradient waveforms,
//! - Reproduces Callaghan diffraction minima at `q * R > 2` and short-time `sqrt(t)`
//!   surface-to-volume scaling,
//! - Permeable membranes whose net flux is `kappa` times the concentration difference and that
//!   keep equal concentrations equal, also between unequal diffusivities,
//! - Supports free diffusion, parallel plates, spheres, 2D-periodic cylinder packings
//!   (axons with optional myelin sheaths & Wharton-Bowtell dipole phase), and arbitrary
//!   3D triangle meshes accelerated by a flat BVH (zero inner-loop heap allocations).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use vlab_primitives::Nucleus;
use vlab_primitives::error::{Error, Kind};

mod bloch_seq;
mod bvh;
pub mod flow;
pub mod generators;
mod geometry;
pub mod mesh_io;
mod metal_support;
pub mod multicomp;
mod myelin;
mod schedule;
mod sphere_field;
mod step;
mod tally;
pub mod uncertainty;
mod walk;
mod walk_metal;
mod walker;

pub use bloch_seq::{McSeqReadout, McSeqResult, simulate_sequence, simulate_sequence_samples};
pub use flow::VelocityField;
pub use generators::{branching_axon_mesh, undulating_axon_mesh};
pub use geometry::sample_substrate_field_hz as sample_field_hz;
pub use mesh_io::load_mesh_file;
pub use multicomp::{CompositeComponent, MeshCompartment, WallDynamics};
pub use schedule::{SequenceSchedule, gradient_waveform_from_sequence, sequence_schedule};
pub use tally::high_error_warning;
pub use walk::simulate;

const MAX_SPAWN_TRIES: usize = 10_000;
const CHUNK: usize = 256;
const MAX_WALKERS: usize = 2_000_000;
/// Chunks that run between two reductions: bounds the memory of per-chunk totals.
const CHUNKS_PER_ROUND: usize = 256;

/// One cylinder (axon) in the transverse plane `(u, v)` perpendicular to `axis`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CylinderSpec {
    /// Centre `(u, v)` in metres within `[0, box_u) x [0, box_v)`.
    pub center: [f64; 2],
    /// Inner (intra-axonal) radius in metres.
    pub radius_m: f64,
    /// Optional outer radius (with myelin sheath) in metres; if `<= radius_m`, no sheath.
    #[serde(default)]
    pub outer_radius_m: f64,
}

/// Microstructural substrate geometry.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Substrate {
    /// Unrestricted 3D free diffusion.
    Free { diffusivity_m2_s: f64 },
    /// Infinite parallel planes spaced by `spacing_m` along `normal`.
    ParallelPlates {
        spacing_m: f64,
        #[serde(default = "default_z_axis")]
        normal: [f64; 3],
        diffusivity_m2_s: f64,
        #[serde(default)]
        permeability_m_s: f64,
    },
    /// Closed sphere (`permeability_m_s == 0`) or periodic cubic lattice of permeable spheres
    /// (`spacing_m > 2 * radius_m`).
    Sphere {
        radius_m: f64,
        intra_diffusivity_m2_s: f64,
        /// Diffusivity between the cells; the intracellular one when left out, still water at 0.
        #[serde(default)]
        extra_diffusivity_m2_s: Option<f64>,
        #[serde(default)]
        permeability_m_s: f64,
        /// Optional cubic lattice spacing in metres when simulating intra + extra space.
        #[serde(default)]
        spacing_m: Option<f64>,
    },
    /// Single cylinder (when `cylinders.len() == 1 && box_size_m.is_none()`) or 2D-periodic
    /// packing of parallel cylinders along `axis`.
    Cylinders {
        cylinders: Vec<CylinderSpec>,
        #[serde(default = "default_z_axis")]
        axis: [f64; 3],
        intra_diffusivity_m2_s: f64,
        /// Diffusivity between the cells; the intracellular one when left out, still water at 0.
        #[serde(default)]
        extra_diffusivity_m2_s: Option<f64>,
        #[serde(default)]
        permeability_m_s: f64,
        /// Periodic 2D unit-cell size `[Lx, Ly]` in the transverse plane; `None` = single
        /// closed cylinder (`cylinders[0]`, walkers start inside).
        #[serde(default)]
        box_size_m: Option<[f64; 2]>,
    },
    /// Arbitrary 3D triangle mesh in unbounded water. Inside is where a ray to infinity meets the
    /// surface an odd number of times, so closed surfaces must not overlap.
    TriangleMesh {
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[usize; 3]>,
        diffusivity_m2_s: f64,
        /// Optional separate extracellular diffusivity in m^2/s for closed manifold meshes
        /// (`None` uses `diffusivity_m2_s` on both sides).
        #[serde(default)]
        extra_diffusivity_m2_s: Option<f64>,
        #[serde(default)]
        permeability_m_s: f64,
        /// Box `[min, max]` in metres that the walkers fill at the start; by default the bounding
        /// box of the mesh, which also holds water outside a mesh that does not fill it.
        #[serde(default)]
        spawn_bounds_m: Option<[[f64; 3]; 2]>,
        /// Which water of that box to follow. `intra` and `extra` need a closed mesh.
        #[serde(default)]
        spawn_region: SpawnRegion,
        /// Optional 3D periodic unit-cell box `[Lx, Ly, Lz]` in metres for wrapping walkers
        /// across opposite faces of the mesh bounding box while keeping phase/MSD unwrapped.
        #[serde(default)]
        periodic_box_m: Option<[f64; 3]>,
    },
    /// Multi-compartment labeled closed triangle meshes (multiple cell types and nested
    /// intracellular organelles), each with independent `(D, T1, T2, M0, b0_offset_hz, permeability)`
    /// and detailed-balance cross-compartment exchange.
    MultiCompartmentMesh {
        compartments: Vec<MeshCompartment>,
        extra_diffusivity_m2_s: f64,
        #[serde(default)]
        extra_t1_s: Option<f64>,
        #[serde(default)]
        extra_t2_s: Option<f64>,
        #[serde(default = "default_m0_one")]
        extra_m0: f64,
        #[serde(default)]
        spawn_bounds_m: Option<[[f64; 3]; 2]>,
        #[serde(default)]
        periodic_box_m: Option<[f64; 3]>,
    },
    /// Composite mixed substrate combining arbitrary analytical spheres, cylinders, and 3D
    /// triangle meshes (including nested organelles) in a single run.
    Composite {
        components: Vec<CompositeComponent>,
        extra_diffusivity_m2_s: f64,
        #[serde(default)]
        extra_t1_s: Option<f64>,
        #[serde(default)]
        extra_t2_s: Option<f64>,
        #[serde(default = "default_m0_one")]
        extra_m0: f64,
        #[serde(default)]
        spawn_bounds_m: Option<[[f64; 3]; 2]>,
        #[serde(default)]
        periodic_box_m: Option<[f64; 3]>,
    },
}

fn default_m0_one() -> f64 {
    1.0
}

/// Side of a closed triangle mesh on which the walkers start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpawnRegion {
    #[default]
    All,
    Intra,
    Extra,
}

fn default_z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// Effective diffusion gradient waveform (already signed by 180-deg refocusing polarity).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum GradientSchedule {
    /// Pulsed Gradient Spin Echo with finite lobe duration `delta_s` and separation `big_delta_s`.
    Pgse { g_t_m: [f64; 3], delta_s: f64, big_delta_s: f64 },
    /// Oscillating Gradient Spin Echo (cosine or sine modulated lobes).
    Ogse {
        g_t_m: [f64; 3],
        delta_s: f64,
        big_delta_s: f64,
        frequency_hz: f64,
        #[serde(default = "default_true")]
        cosine: bool,
    },
    /// Arbitrary piecewise-constant effective gradient waveform (T/m) sampled every `dt_s`.
    Waveform { dt_s: f64, g_t_m: Vec<[f64; 3]> },
}

fn default_true() -> bool {
    true
}

fn one_repeat() -> usize {
    1
}

/// Settings for a Monte-Carlo diffusion simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McSettings {
    /// Number of independent random walkers (default 20_000).
    pub walkers: usize,
    /// Number of complete simulations including the primary run.
    #[serde(default = "one_repeat")]
    pub mc_repeats: usize,
    /// Largest time step in seconds (default 5e-6 s = 5 us). Fast oscillating gradients and the
    /// samples of a waveform are divided further where needed.
    pub dt_s: f64,
    /// Deterministic PRNG seed (default 42).
    pub seed: u64,
    /// Optional intra-compartment longitudinal relaxation time `T1` in seconds (for Bloch-MC).
    #[serde(default)]
    pub t1_intra_s: Option<f64>,
    /// Optional myelin-sheath water longitudinal relaxation time `T1` in seconds (for Bloch-MC).
    #[serde(default)]
    pub t1_myelin_s: Option<f64>,
    /// Optional extracellular longitudinal relaxation time `T1` in seconds (defaults to `t1_intra_s`).
    #[serde(default)]
    pub t1_extra_s: Option<f64>,
    /// Optional intra-compartment transverse relaxation time `T2` in seconds (`None` = no decay).
    #[serde(default)]
    pub t2_intra_s: Option<f64>,
    /// Optional myelin-sheath water transverse relaxation time `T2` in seconds (`None` = no decay).
    #[serde(default)]
    pub t2_myelin_s: Option<f64>,
    /// Optional extracellular transverse relaxation time `T2` in seconds (defaults to `t2_intra_s`).
    #[serde(default)]
    pub t2_extra_s: Option<f64>,
    /// Surface relaxivity `rho` in m/s of either side of a membrane. Every wall encounter costs
    /// transverse magnetisation, also when the walker crosses.
    #[serde(default)]
    pub surface_relaxivity_m_s: f64,
    /// Rate `rho_mt` in m/s at which water swaps with membrane macromolecules on wall encounter.
    /// Their transverse magnetisation is gone at once, so the water loses its own whatever
    /// `mt_saturation` is.
    #[serde(default)]
    pub surface_mt_rate_m_s: f64,
    /// Fractional saturation `s` in `[0, 1]` of the membrane macromolecules (for Bloch-MC): the
    /// longitudinal magnetisation of the water tends to `1 - s` at the rate `surface_mt_rate_m_s`.
    #[serde(default)]
    pub mt_saturation: f64,
    /// Target NMR nucleus (default `Nucleus::H1`; scales gradient phase, b-value and dipole shifts).
    #[serde(default)]
    pub nucleus: Nucleus,
    /// Main field strength `B0` in tesla for susceptibility dipole phase (default 7.0 T).
    #[serde(default = "default_field_t")]
    pub field_t: f64,
    /// Unit vector of the main field `B0` (default `[0, 0, 1]`).
    #[serde(default = "default_z_axis")]
    pub b0_dir: [f64; 3],
    /// Isotropic myelin susceptibility `chi_i` in ppm (Wharton & Bowtell 2012, e.g. `-0.1`).
    #[serde(default)]
    pub myelin_chi_iso_ppm: f64,
    /// Anisotropic myelin susceptibility `chi_a` in ppm (Wharton & Bowtell 2012, e.g. `-0.1`).
    #[serde(default)]
    pub myelin_chi_aniso_ppm: f64,
    /// Myelin sheath chemical-exchange frequency shift `E` in ppm (Wharton & Bowtell 2012, e.g. `0.02`).
    #[serde(default)]
    pub myelin_shift_ppm: f64,
    /// Relative proton density of myelin sheath water (`0.0` disables myelin-sheath walkers;
    /// e.g. `0.5` matches Wharton & Bowtell 2012 Table 3 relative to `1.0` in intra/extra water).
    #[serde(default)]
    pub myelin_water_density: f64,
    /// Optional diffusivity of water trapped inside the myelin sheath in m^2/s (`None` or `0.0` = static).
    #[serde(default)]
    pub myelin_diffusivity_m2_s: Option<f64>,
    /// Optional radius in metres of a sharp circular (cylinders) or spherical (spheres) cutoff of
    /// the periodic dipole sum, as `lorentz_radius` in MCMRSimulator.jl. By default the sum runs
    /// over the whole lattice within an ever larger circle or sphere.
    #[serde(default)]
    pub lorentz_radius_m: Option<f64>,
    /// Optional magnetic susceptibility `chi` in ppm of the spheres in `Substrate::Sphere`, or of
    /// all spheres in a `Substrate::Composite` that holds nothing else (e.g. iron / RBC).
    #[serde(default)]
    pub sphere_chi_ppm: f64,
    /// Optional thin-shell myelin thickness in metres for `Substrate::TriangleMesh` 3D dipole fields
    /// (uses `myelin_chi_iso_ppm` and `myelin_chi_aniso_ppm` on every triangle normal).
    #[serde(default)]
    pub mesh_myelin_thickness_m: Option<f64>,
    /// Flip local susceptibility phase sign at `T/2` (spin echo) instead of pure GRE accumulation.
    #[serde(default)]
    pub refocus_b0: bool,
    /// Optional explicit 180-deg refocusing times in seconds (e.g. multi-echo CPMG / GESSE / ASE).
    /// Overrides `refocus_b0` when non-empty.
    #[serde(default)]
    pub refocus_times_s: Vec<f64>,
    /// Optional intermediate echo readout times in seconds recorded in one pass (`0 < t <= T`).
    #[serde(default)]
    pub echo_times_s: Vec<f64>,
    /// Size in metres of the voxel over which the walkers of the Bloch-MC lie spread, so that
    /// unbalanced gradients dephase them; the definition `VoxelSize` of the sequence by default.
    #[serde(default)]
    pub voxel_m: Option<[f64; 3]>,
    /// Optional bulk tissue flow / velocity drift `[vx, vy, vz]` in m/s added to every walker step
    /// (`dr_flow = v * dt`), enabling coupled restricted diffusion + phase-contrast flow simulation.
    #[serde(default)]
    pub velocity_m_s: [f64; 3],
    /// Optional spatially and/or temporally varying 3D velocity field (`PoiseuilleTube`, `Shear`,
    /// `Pulsatile`, `Grid3D`, or `Uniform`). When set, overrides `velocity_m_s`.
    #[serde(default)]
    pub velocity_field: Option<VelocityField>,
    /// Optional time-dependent membrane scaling (`Linear` swelling/shrinkage or `Harmonic`
    /// wall pulsation) applied across diffusion encoding.
    #[serde(default)]
    pub wall_dynamics: WallDynamics,
    /// Use Apple Silicon Metal GPU acceleration for supported substrates when compiled with `--features metal`.
    #[serde(default)]
    pub use_metal: bool,
}

fn default_field_t() -> f64 {
    7.0
}

impl Default for McSettings {
    fn default() -> Self {
        Self {
            walkers: 20_000,
            mc_repeats: 1,
            dt_s: 5e-6,
            seed: 42,
            t1_intra_s: None,
            t1_myelin_s: None,
            t1_extra_s: None,
            t2_intra_s: None,
            t2_myelin_s: None,
            t2_extra_s: None,
            surface_relaxivity_m_s: 0.0,
            surface_mt_rate_m_s: 0.0,
            mt_saturation: 0.0,
            nucleus: Nucleus::H1,
            field_t: 7.0,
            b0_dir: [0.0, 0.0, 1.0],
            myelin_chi_iso_ppm: 0.0,
            myelin_chi_aniso_ppm: 0.0,
            myelin_shift_ppm: 0.0,
            myelin_water_density: 0.0,
            myelin_diffusivity_m2_s: None,
            lorentz_radius_m: None,
            sphere_chi_ppm: 0.0,
            mesh_myelin_thickness_m: None,
            refocus_b0: false,
            refocus_times_s: Vec::new(),
            echo_times_s: Vec::new(),
            voxel_m: None,
            velocity_m_s: [0.0; 3],
            velocity_field: None,
            wall_dynamics: WallDynamics::Static,
            use_metal: false,
        }
    }
}

/// Signal summary for a single microstructural compartment (`intra`, `myelin`, or `extra`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompartmentSignal {
    /// Complex mean transverse signal `[Re, Im]` normalized to equilibrium within this compartment.
    pub signal: [f64; 2],
    /// Signal magnitude `|S|`.
    pub magnitude: f64,
    /// Density-weighted equilibrium fraction of walkers in this compartment.
    pub fraction: f64,
    /// Mean local susceptibility frequency shift in Hz experienced by this compartment.
    pub mean_freq_hz: f64,
}

/// Compartment-resolved signals at the end of the sequence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompartmentSignals {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intra: Option<CompartmentSignal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub myelin: Option<CompartmentSignal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<CompartmentSignal>,
}

/// Signal recorded at one requested echo time in `McSettings::echo_times_s`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EchoSample {
    /// Walker-based complex RMS standard error when estimable.
    #[serde(default)]
    pub stderr: Option<f64>,
    pub time_s: f64,
    pub signal: [f64; 2],
    pub magnitude: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intra: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub myelin: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<[f64; 2]>,
}

/// Result of a 3D Monte-Carlo diffusion simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McResult {
    /// Sampling error across full simulations with independent walker seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc_uncertainty: Option<crate::uncertainty::Sampling<crate::uncertainty::Diffusion>>,
    /// Kish effective sample size for the equilibrium weights.
    #[serde(default)]
    pub effective_walkers: f64,
    /// Complex mean transverse signal `[Re(S), Im(S)]` normalized to equilibrium (`[1, 0]` without
    /// gradients, relaxation and local fields).
    pub signal: [f64; 2],
    /// Signal magnitude `|S|`.
    pub magnitude: f64,
    /// Analytical b-value `int_0^T |q(t)|^2 dt` in s/m^2 (where `q(t) = gamma int_0^t g(t') dt'`).
    pub b_s_m2: f64,
    /// Wavevector magnitude `q = gamma * G * delta / (2 pi)` in 1/m (for PGSE) or peak `|q|/(2 pi)`.
    pub q_peak_per_m: f64,
    /// Apparent diffusion coefficient `-ln(|S| / |S_0|) / b` in m^2/s (`0` if `b == 0`), with `S_0`
    /// the signal of the same walks without gradients: relaxation and local fields drop out.
    pub adc_m2_s: f64,
    /// Apparent excess kurtosis of the phase from the gradients alone: its fourth cumulant over
    /// the square of its variance (`0` if `b == 0`).
    pub kurtosis_app: f64,
    /// Mean-squared displacement `<|r(T) - r(0)|^2>` in m^2.
    pub msd_m2: f64,
    /// Number of walkers simulated.
    pub walkers: usize,
    /// Number of time steps simulated.
    pub steps: usize,
    /// Total membrane crossings recorded across all walkers.
    pub membrane_crossings: u64,
    /// Total membrane reflections recorded across all walkers.
    pub membrane_reflections: u64,
    /// Empirical Kärger exchange time `t_ex = 2 f_in f_ex N T / crossings` (s), corrected for the
    /// concentration gradient within one step, when permeable
    /// intra- and extracellular compartments exchange (`None` if no crossings or single compartment).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub apparent_exchange_time_s: Option<f64>,
    /// Asymptotic RMS error of complex `S` across walkers (`sqrt(Var(cos phi) + Var(sin phi)) / sqrt(N)`).
    pub stderr: f64,
    /// Compartment-resolved signals (intra-axonal, myelin sheath, extra-axonal).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compartments: Option<CompartmentSignals>,
    /// Multi-echo readout series when `settings.echo_times_s` is non-empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub echoes: Vec<EchoSample>,
    /// Number of diffusion steps where the per-step wall-bounce cap was exhausted.
    #[serde(default)]
    pub bounce_cap_hits: u64,
    /// Runtime discretization, statistical precision, and wall-bounce warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Detailed-balance myelin sheath exchange rates `(k_in_to_myelin, k_myelin_to_ex)` in `1/s`
/// for a hollow myelinated axon with inner radius `r_in_m`, outer radius `r_out_m`, inner/outer
/// wall permeabilities `kappa_in_m_s` and `kappa_out_m_s` (m/s), and myelin water density ratio
/// `mw_density in (0, 1]` (e.g. `0.5`).
pub fn myelin_detailed_balance_rates(
    kappa_in_m_s: f64,
    kappa_out_m_s: f64,
    r_in_m: f64,
    r_out_m: f64,
    mw_density: f64,
) -> Result<(f64, f64), Error> {
    if !(kappa_in_m_s.is_finite()
        && kappa_in_m_s >= 0.0
        && kappa_out_m_s.is_finite()
        && kappa_out_m_s >= 0.0
        && r_in_m.is_finite()
        && r_in_m > 0.0
        && r_out_m.is_finite()
        && r_out_m > r_in_m
        && mw_density.is_finite()
        && mw_density > 0.0
        && mw_density <= 1.0)
    {
        return Err(
            Kind::Usage.error("invalid geometry or permeability in myelin_detailed_balance_rates")
        );
    }
    let k_in = 2.0 * kappa_in_m_s / r_in_m;
    let sheath_area = r_out_m * r_out_m - r_in_m * r_in_m;
    let k_out = 2.0 * r_out_m * kappa_out_m_s / (sheath_area * mw_density);
    Ok((k_in, k_out))
}

/// Deterministic polydisperse periodic cylinder packing (non-overlapping greedy placement in a
/// 2D periodic box with prescribed mean radius, CV, and myelin g-ratio).
#[allow(clippy::too_many_arguments)]
pub fn polydisperse_cylinders_substrate(
    count: usize,
    mean_radius_m: f64,
    cv: f64,
    g_ratio: f64,
    box_size_m: [f64; 2],
    axis: [f64; 3],
    intra_d: f64,
    extra_d: f64,
    permeability_m_s: f64,
    seed: u64,
) -> Result<Substrate, Error> {
    if count == 0
        || !(mean_radius_m.is_finite()
            && mean_radius_m > 0.0
            && cv.is_finite()
            && (0.0..1.0).contains(&cv)
            && g_ratio.is_finite()
            && g_ratio > 0.0
            && g_ratio <= 1.0
            && box_size_m[0] > 0.0
            && box_size_m[1] > 0.0)
    {
        return Err(Kind::Usage.error("invalid parameters for polydisperse_cylinders_substrate"));
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let mut cylinders: Vec<CylinderSpec> = Vec::with_capacity(count);
    for _ in 0..count {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let r_in =
            (mean_radius_m * (1.0 + cv * z)).clamp(0.25 * mean_radius_m, 2.5 * mean_radius_m);
        let r_out = if g_ratio < 1.0 { r_in / g_ratio } else { 0.0 };
        let eff_r = if r_out > 0.0 { r_out } else { r_in };
        let mut placed = false;
        for _ in 0..500 {
            let cx = (next_u() - 0.5) * box_size_m[0];
            let cy = (next_u() - 0.5) * box_size_m[1];
            let ok = cylinders.iter().all(|c| {
                let cr = if c.outer_radius_m > 0.0 { c.outer_radius_m } else { c.radius_m };
                let mut dx = (cx - c.center[0]).abs();
                let mut dy = (cy - c.center[1]).abs();
                if dx > 0.5 * box_size_m[0] {
                    dx = box_size_m[0] - dx;
                }
                if dy > 0.5 * box_size_m[1] {
                    dy = box_size_m[1] - dy;
                }
                dx * dx + dy * dy > (eff_r + cr + 1e-8).powi(2)
            });
            if ok {
                cylinders.push(CylinderSpec {
                    center: [cx, cy],
                    radius_m: r_in,
                    outer_radius_m: r_out,
                });
                placed = true;
                break;
            }
        }
        if !placed {
            return Err(Kind::Usage.error(format!(
                "could not pack {count} non-overlapping polydisperse cylinders into box {box_size_m:?}"
            )));
        }
    }
    Ok(Substrate::Cylinders {
        cylinders,
        axis,
        box_size_m: Some(box_size_m),
        intra_diffusivity_m2_s: intra_d,
        extra_diffusivity_m2_s: Some(extra_d),
        permeability_m_s,
    })
}

#[cfg(test)]
mod tests {
    use super::tally::ratio_error;

    #[test]
    fn the_error_of_a_ratio_is_that_of_the_residuals() {
        let walkers = [(1.0, 0.9, 0.1), (0.5, 0.2, -0.3), (2.0, 1.1, 0.7), (0.5, 0.5, 0.0)];
        let sum = |f: &dyn Fn(&(f64, f64, f64)) -> f64| walkers.iter().map(f).sum::<f64>();
        let w = sum(&|p| p.0);
        let s = [sum(&|p| p.1) / w, sum(&|p| p.2) / w];
        let want = sum(&|p| (p.1 - s[0] * p.0).powi(2) + (p.2 - s[1] * p.0).powi(2)).sqrt() / w;
        let got = ratio_error(
            s,
            sum(&|p| p.1 * p.1 + p.2 * p.2),
            [sum(&|p| p.0 * p.1), sum(&|p| p.0 * p.2)],
            w,
            sum(&|p| p.0 * p.0),
        );
        assert!((got - want).abs() < 1e-14, "{got} {want}");
        // Walkers that differ only in weight all give the same ratio.
        assert_eq!(ratio_error([0.6, 0.8], 5.25, [3.15, 4.2], 3.5, 5.25), 0.0);
    }
}
