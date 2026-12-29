//! Multi-compartment voxel model definitions and validation.

use serde::{Deserialize, Serialize};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::mt::TwoPool;

use super::positive_semidefinite;

pub use vlab_primitives::mt::Lineshape;

/// Shape of a closed space that holds the water of a compartment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Shape {
    Sphere,
    Cylinder,
}

pub(super) fn z_axis() -> Vec3 {
    [0.0, 0.0, 1.0]
}

/// Restricted diffusion inside a closed space with reflecting walls.
///
/// The signal follows from the Gaussian phase approximation: the phase a spin collects is taken
/// to be normally distributed, which holds while `q * radius` stays moderate (no diffraction
/// minima). Water that exchanges with another compartment takes over the gradient history of the
/// compartment it enters, so exchange has to be slow against `radius^2 / diffusivity`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Restriction {
    pub shape: Shape,
    /// Radius of the sphere or cylinder, in metres.
    pub radius: f64,
    /// Diffusivity of the water inside the space, in m^2/s.
    pub diffusivity: f64,
    /// Axis of a cylinder. Diffusion along it is free and comes from `WaterPool::diffusion`.
    #[serde(default = "z_axis")]
    pub axis: Vec3,
}

/// One mobile water compartment inside a voxel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaterPool {
    pub name: String,
    /// Equilibrium fraction of the total water in the voxel (all water fractions sum to 1).
    pub fraction: f64,
    /// Intrinsic longitudinal relaxation time, in seconds.
    pub t1: f64,
    /// Intrinsic transverse relaxation time, in seconds.
    pub t2: f64,
    /// Intrinsic T2* (must be <= t2), in seconds.
    pub t2star: f64,
    /// Chemical-shift or susceptibility frequency offset, in Hz: how far this water lies above the
    /// centre frequency, counted like `Settings::b0`.
    #[serde(default)]
    pub freq_offset_hz: f64,
    /// Symmetric positive-semidefinite diffusion / mobility tensor, in m^2/s.
    #[serde(default)]
    pub diffusion: [[f64; 3]; 3],
    /// Coherent bulk velocity vector, in m/s.
    #[serde(default)]
    pub velocity: [f64; 3],
    /// Fresh equilibrium water inflow rate (e.g. arterial refresh), in 1/s.
    #[serde(default)]
    pub inflow_rate: f64,
    /// Walls around this water. `diffusion` then holds only the part that stays free.
    #[serde(default)]
    pub restriction: Option<Restriction>,
}

impl WaterPool {
    /// Isotropic diffusion tensor from `d_um2_per_ms` (1 um^2/ms = 1e-9 m^2/s).
    pub fn iso_diffusion(d_um2_per_ms: f64) -> [[f64; 3]; 3] {
        let d = d_um2_per_ms * 1e-9;
        [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]]
    }

    /// Axisymmetric diffusion tensor along unit vector `axis` (in um^2/ms).
    pub fn aniso_diffusion(d_par_um2_ms: f64, d_perp_um2_ms: f64, axis: Vec3) -> [[f64; 3]; 3] {
        let m = axis[0].abs().max(axis[1].abs()).max(axis[2].abs());
        let u = if m.is_finite() && m > 0.0 && axis.iter().all(|v| v.is_finite()) {
            let s = [axis[0] / m, axis[1] / m, axis[2] / m];
            let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            [s[0] / norm, s[1] / norm, s[2] / norm]
        } else {
            [0.0, 0.0, 1.0]
        };
        let dp = d_par_um2_ms * 1e-9;
        let dt = d_perp_um2_ms * 1e-9;
        let diff = dp - dt;
        let mut mat = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                mat[i][j] = diff * u[i] * u[j] + if i == j { dt } else { 0.0 };
            }
        }
        mat
    }

    pub fn r2_prime(&self) -> f64 {
        (1.0 / self.t2star - 1.0 / self.t2).max(0.0)
    }
}

/// One immobile bound macromolecular pool (for magnetisation transfer).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundPool {
    pub name: String,
    /// Equilibrium proton pool size relative to total water in the voxel (`M0b / M0w_total`).
    pub pool_ratio: f64,
    /// Longitudinal relaxation rate R1b, in 1/s.
    pub r1: f64,
    /// Characteristic transverse decay time T2b, in seconds.
    pub t2: f64,
    pub lineshape: Lineshape,
    /// How far the centre of its line lies above the centre frequency, in Hz, as for the water.
    #[serde(default)]
    pub freq_offset_hz: f64,
    /// Optional white-matter fibre axis `[x, y, z]` (with `B0` along `z`). When set together with
    /// `Lineshape::SuperLorentz`, evaluates the anisotropic cylindrical myelin-bilayer lineshape
    /// `mt::super_lorentzian_fiber` (Pampel et al. 2015) instead of the isotropic powder average.
    #[serde(default)]
    pub fiber_axis: Option<Vec3>,
    /// Optional dipolar order reservoir (`T1D`, `local_hz`, `fraction`) for inhomogeneous MT
    /// (ihMT; Varma et al. 2015) via exact 2x2 Provotorov coupling under `SuperLorentz`.
    #[serde(default)]
    pub dipolar: Option<vlab_primitives::mt::DipolarOrder>,
}

impl Default for BoundPool {
    fn default() -> Self {
        Self {
            name: String::new(),
            pool_ratio: 0.0,
            r1: 1.0,
            t2: 12e-6,
            lineshape: Lineshape::Lorentz,
            freq_offset_hz: 0.0,
            fiber_axis: None,
            dipolar: None,
        }
    }
}

/// Exchange between two water compartments (both longitudinal and transverse magnetisation).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WaterExchange {
    pub from: usize,
    pub to: usize,
    /// Forward rate `k_{from -> to}` in 1/s. Reverse rate follows from detailed balance.
    pub rate: f64,
}

/// Longitudinal magnetisation transfer between a bound pool and a water compartment.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BoundExchange {
    pub bound: usize,
    pub water: usize,
    /// Rate `k_{bound -> water}` in 1/s. Reverse rate follows from detailed balance.
    pub rate_bound_to_water: f64,
}

/// Complete multi-compartment physical description of one voxel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoxelModel {
    pub name: String,
    /// Total equilibrium water proton density relative to pure CSF (= 1.0).
    pub m0: f64,
    pub water: Vec<WaterPool>,
    #[serde(default)]
    pub bound: Vec<BoundPool>,
    #[serde(default)]
    pub water_exchange: Vec<WaterExchange>,
    #[serde(default)]
    pub bound_exchange: Vec<BoundExchange>,
}

/// Exchange faster than this, in 1/s, loses digits beside relaxation.
const MOST_RATE: f64 = 1e12;

impl VoxelModel {
    /// Bridge a standard 1-pool or 2-pool [`vlab_primitives::tissue::Tissue`] directly into a
    /// [`VoxelModel`] (preserving relaxation times, `T2*`, bound-pool fraction, exchange rate,
    /// `T2b`, and asymmetric `bound_freq_offset_hz`).
    pub fn from_tissue(
        name: impl Into<String>,
        tissue: &vlab_primitives::tissue::Tissue,
        lineshape: Lineshape,
    ) -> Self {
        let name = name.into();
        let water_t1 = if tissue.pools.has_bound() && tissue.pools.r1_water > 0.0 {
            1.0 / tissue.pools.r1_water
        } else {
            tissue.t1
        };
        let water = vec![WaterPool {
            name: "water".into(),
            fraction: 1.0,
            t1: water_t1,
            t2: tissue.t2,
            t2star: tissue.t2star,
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }];
        let mut bound = Vec::new();
        let mut bound_exchange = Vec::new();
        if tissue.pools.has_bound() {
            let f = tissue.pools.bound_fraction;
            bound.push(BoundPool {
                name: "bound".into(),
                pool_ratio: f / (1.0 - f),
                r1: tissue.pools.r1_bound,
                t2: tissue.pools.t2_bound,
                lineshape,
                freq_offset_hz: tissue.pools.bound_freq_offset_hz,
                fiber_axis: None,
                dipolar: None,
            });
            bound_exchange.push(BoundExchange {
                bound: 0,
                water: 0,
                rate_bound_to_water: tissue.pools.k_bound_to_water,
            });
        }
        Self { name, m0: tissue.m0, water, bound, water_exchange: Vec::new(), bound_exchange }
    }

    pub(super) fn refine_diffusive_rf(&self) -> bool {
        // T2' has its own shared time grid. This refinement is for free
        // diffusion in mobile pools without static broadening.
        self.bound.is_empty()
            && self.exchanges_different_tensors()
            && self.water.iter().all(|w| w.r2_prime() == 0.0 && w.restriction.is_none())
    }

    pub(super) fn exchanges_different_tensors(&self) -> bool {
        self.water_exchange
            .iter()
            .any(|ex| ex.rate > 0.0 && self.water[ex.from].diffusion != self.water[ex.to].diffusion)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.water.is_empty() {
            return Err("voxel model must have at least one water compartment".into());
        }
        if !(self.m0.is_finite() && self.m0 > 0.0) {
            return Err("voxel m0 must be positive".into());
        }
        let mut frac_sum = 0.0;
        for (i, w) in self.water.iter().enumerate() {
            if !(w.fraction.is_finite() && w.fraction > 0.0) {
                return Err(format!("water pool {} ('{}'): fraction must be positive", i, w.name));
            }
            if !(w.t1.is_finite()
                && w.t1 > 0.0
                && (1.0 / w.t1).is_finite()
                && w.t2.is_finite()
                && w.t2 > 0.0
                && (1.0 / w.t2).is_finite())
            {
                return Err(format!("water pool {} ('{}'): T1 and T2 must be positive", i, w.name));
            }
            if !(w.t2star.is_finite()
                && w.t2star > 0.0
                && (1.0 / w.t2star).is_finite()
                && w.t2star <= w.t2 * (1.0 + 1e-9))
            {
                return Err(format!(
                    "water pool {} ('{}'): T2* ({:.4} s) must be positive and <= T2 ({:.4} s)",
                    i, w.name, w.t2star, w.t2
                ));
            }
            if !(w.freq_offset_hz.is_finite() && w.inflow_rate.is_finite() && w.inflow_rate >= 0.0)
            {
                return Err(format!(
                    "water pool {} ('{}'): invalid frequency offset or inflow rate",
                    i, w.name
                ));
            }
            for a in 0..3 {
                if !w.velocity[a].is_finite() {
                    return Err(format!("water pool {} ('{}'): invalid velocity", i, w.name));
                }
                for b in 0..3 {
                    let v = w.diffusion[a][b];
                    if !v.is_finite() || (v - w.diffusion[b][a]).abs() > 1e-18 * v.abs().max(1.0) {
                        return Err(format!(
                            "water pool {} ('{}'): diffusion tensor must be finite and symmetric",
                            i, w.name
                        ));
                    }
                }
                if w.diffusion[a][a] < -1e-18 {
                    return Err(format!(
                        "water pool {} ('{}'): diffusion tensor diagonal must be non-negative",
                        i, w.name
                    ));
                }
            }
            if !positive_semidefinite(&w.diffusion) {
                return Err(format!(
                    "water pool {} ('{}'): diffusion tensor must be positive semidefinite",
                    i, w.name
                ));
            }
            if let Some(r) = &w.restriction {
                let axis_max = r.axis[0].abs().max(r.axis[1].abs()).max(r.axis[2].abs());
                let r2 = r.radius * r.radius;
                if !(r.radius.is_finite()
                    && r.radius > 0.0
                    && r2 > 0.0
                    && r.diffusivity.is_finite()
                    && r.diffusivity > 0.0
                    && (r.diffusivity / r2).is_finite()
                    && r.axis.iter().all(|v| v.is_finite())
                    && axis_max > 0.0)
                {
                    return Err(format!(
                        "water pool {} ('{}'): a restriction needs a positive radius and \
                         diffusivity, and an axis that is not zero",
                        i, w.name
                    ));
                }
            }
            frac_sum += w.fraction;
        }
        if (frac_sum - 1.0).abs() > 1e-3 {
            return Err(format!("water fractions must sum to 1 (got {frac_sum:.6})"));
        }
        for (i, b) in self.bound.iter().enumerate() {
            if !(b.pool_ratio.is_finite()
                && b.pool_ratio > 0.0
                && b.r1.is_finite()
                && b.r1 >= 0.0
                && b.t2.is_finite()
                && b.t2 >= vlab_primitives::mt::SHORTEST_T2_BOUND
                && b.freq_offset_hz.is_finite())
            {
                return Err(format!("bound pool {} ('{}'): invalid parameters", i, b.name));
            }
            if let Some(ax) = b.fiber_axis {
                let n2 = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2];
                if !ax.iter().all(|v| v.is_finite()) || n2 <= 0.0 {
                    return Err(format!("bound pool {} ('{}'): invalid fiber_axis", i, b.name));
                }
            }
            if let Some(dip) = b.dipolar
                && !(dip.t1d.is_finite()
                    && dip.t1d > 0.0
                    && dip.local_hz.is_finite()
                    && dip.local_hz > 0.0
                    && dip.fraction.is_finite()
                    && dip.fraction > 0.0
                    && dip.fraction <= 1.0)
            {
                return Err(format!(
                    "bound pool {} ('{}'): invalid dipolar order parameters",
                    i, b.name
                ));
            }
        }
        let twice = |mut names: Vec<&str>| {
            names.sort_unstable();
            names.windows(2).find(|w| w[0] == w[1]).map(|w| w[0].to_owned())
        };
        if let Some(name) = twice(self.water.iter().map(|w| w.name.as_str()).collect())
            .or_else(|| twice(self.bound.iter().map(|b| b.name.as_str()).collect()))
        {
            return Err(format!("two pools of one kind are called '{name}'"));
        }
        for ex in &self.water_exchange {
            if ex.from >= self.water.len() || ex.to >= self.water.len() || ex.from == ex.to {
                return Err("water exchange refers to invalid compartment indices".into());
            }
            let reverse = ex.rate * self.water[ex.from].fraction / self.water[ex.to].fraction;
            if !((0.0..=MOST_RATE).contains(&ex.rate) && (0.0..=MOST_RATE).contains(&reverse)) {
                return Err(
                    "water exchange rate must be non-negative, at most 1e12 per second".into()
                );
            }
        }
        for ex in &self.bound_exchange {
            if ex.bound >= self.bound.len() || ex.water >= self.water.len() {
                return Err("bound exchange refers to invalid pool indices".into());
            }
            let reverse = ex.rate_bound_to_water * self.bound[ex.bound].pool_ratio
                / self.water[ex.water].fraction;
            if !((0.0..=MOST_RATE).contains(&ex.rate_bound_to_water)
                && (0.0..=MOST_RATE).contains(&reverse))
            {
                return Err(
                    "bound exchange rate must be non-negative, at most 1e12 per second".into()
                );
            }
        }
        Ok(())
    }

    /// Exact equivalent of a single-compartment `TwoPool` tissue (for cross-checks with `signal`).
    pub fn from_two_pool(
        name: &str,
        m0: f64,
        t2star: f64,
        p: &TwoPool,
        lineshape: Lineshape,
    ) -> Self {
        let water = vec![WaterPool {
            name: name.into(),
            fraction: 1.0,
            t1: 1.0 / p.r1_water,
            t2: p.t2_water,
            t2star: t2star.min(p.t2_water),
            freq_offset_hz: 0.0,
            diffusion: [[0.0; 3]; 3],
            velocity: [0.0; 3],
            inflow_rate: 0.0,
            restriction: None,
        }];
        let (bound, bound_exchange) = if p.has_bound() {
            let ratio = p.bound_fraction / (1.0 - p.bound_fraction);
            (
                vec![BoundPool {
                    name: "bound".into(),
                    pool_ratio: ratio,
                    r1: p.r1_bound,
                    t2: p.t2_bound,
                    lineshape,
                    freq_offset_hz: p.bound_freq_offset_hz,
                    ..BoundPool::default()
                }],
                vec![BoundExchange { bound: 0, water: 0, rate_bound_to_water: p.k_bound_to_water }],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        VoxelModel { name: name.into(), m0, water, bound, water_exchange: vec![], bound_exchange }
    }

    /// Number of Super-Lorentzian bound pools that carry an explicit Provotorov dipolar-order
    /// reservoir `beta_D` across pulses and inter-pulse delays (ihMT).
    pub(crate) fn dipolar_count(&self) -> usize {
        self.bound
            .iter()
            .filter(|bp| bp.lineshape != Lineshape::Lorentz && bp.dipolar.is_some())
            .count()
    }

    /// Total number of longitudinal/stored slots per EPG pathway: water + bound + dipolar order.
    pub(crate) fn z_len(&self) -> usize {
        self.water.len() + self.bound.len() + self.dipolar_count()
    }
}
