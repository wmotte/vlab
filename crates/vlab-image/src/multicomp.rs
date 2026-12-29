//! Multi-compartment Bloch-McConnell water/solute exchange inside 2D/3D `vlab image` voxels.
//!
//! Enables unified 2D/3D spatially encoded imaging of myelin water + axonal/extracellular water,
//! cortical NEXI/SANDIX compartments, or multi-pool CEST solutes directly inside `simulate_image`.
//! Supports up to `MAX_POOLS = 6` exchanging pools per voxel (18-component magnetization vector
//! `[Mx_0, My_0, Mz_0, ..., Mx_{P-1}, My_{P-1}, Mz_{P-1}]`), using exact scaling-and-squaring
//! Padé matrix exponentials for coupled longitudinal/transverse relaxation and exchange during
//! both free intervals and finite-duration RF pulses.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::error::{Error, Kind};

pub const MAX_POOLS: usize = 6;

/// One mobile water or solute pool in a multi-compartment voxel.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WaterPoolSpec {
    /// Equilibrium proton fraction `f_p > 0` (fractions across all pools are normalized to sum 1).
    pub fraction: f64,
    /// Longitudinal relaxation time `T1` in seconds.
    pub t1_s: f64,
    /// Transverse relaxation time `T2` in seconds.
    pub t2_s: f64,
    /// Chemical-shift / susceptibility frequency offset relative to water in Hz (Pulseq `+B0` sign).
    #[serde(default)]
    pub freq_offset_hz: f64,
    /// Optional per-compartment symmetric 3x3 diffusion tensor `[Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]`
    /// in `um^2/ms` (`1e-9 m^2/s`). When `None`, falls back to the voxel-level diffusivity.
    #[serde(default)]
    pub diffusion_tensor_um2_ms: Option<[f64; 6]>,
}

/// Optional dipolar-order reservoir (Malik et al. 2020, MRM 83:2002-2016) attached to a
/// [`BoundMtPool`] for inhomogeneous Magnetization Transfer (ihMT) imaging directly inside
/// `vlab-image`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DipolarOrderSpec {
    /// Fraction of semi-solid spins supporting dipolar order (`delta in (0, 1]`, default `1.0`).
    #[serde(default = "default_r1b")]
    pub delta: f64,
    /// Dipolar longitudinal relaxation time `T1D` in seconds (e.g. `6.2e-3` for white matter).
    pub t1d_s: f64,
    /// Local dipolar frequency `f_loc = omega_loc / (2 pi)` in Hz (e.g. `3425.0` for WM).
    pub local_hz: f64,
}

/// Optional semi-solid macromolecular bound proton pool exchanging with mobile water pool 0
/// inside a [`MultiPoolVoxel`], with Lorentzian, Super-Lorentzian, or Generalized Bloch absorption
/// and optional inhomogeneous MT (ihMT) dipolar order reservoir.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BoundMtPool {
    /// Bound proton pool size relative to mobile pool 0 (e.g. `0.15` for white matter).
    pub fraction: f64,
    /// Bound-pool longitudinal relaxation rate `R1_b` in `1/s` (default `1.0`).
    #[serde(default = "default_r1b")]
    pub r1_bound: f64,
    /// Bound-pool transverse decay time `T2_b` in seconds (e.g. `12e-6` for Super-Lorentz).
    pub t2_bound: f64,
    /// Exchange rate from bound pool to mobile pool 0 in `1/s`.
    pub k_bound_to_water: f64,
    /// Chemical-shift offset of the bound pool relative to water in Hz (Pulseq `+B0` sign).
    #[serde(default)]
    pub bound_freq_offset_hz: f64,
    /// Absorption lineshape (`Lorentz`, `SuperLorentz`, or `GeneralizedBloch`).
    #[serde(default)]
    pub lineshape: vlab_primitives::mt::Lineshape,
    /// Optional dipolar-order reservoir enabling inhomogeneous MT (ihMT) contrast.
    #[serde(default)]
    pub dipolar: Option<DipolarOrderSpec>,
}

fn default_r1b() -> f64 {
    1.0
}

/// Multi-compartment exchanging voxel model for unified 2D/3D MRI imaging.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiPoolVoxel {
    /// Exchanging water/solute pools (`1..=6`).
    pub pools: Vec<WaterPoolSpec>,
    /// Directed exchange rate matrix `k[from][to]` in `1/s` (diagonal entries ignored).
    /// Detailed balance `f_i k_{ij} = f_j k_{ji}` is enforced on validation.
    pub exchange_hz: Vec<Vec<f64>>,
    /// Optional semi-solid macromolecular MT pool exchanging longitudinally with mobile pool 0.
    #[serde(default)]
    pub bound_pool: Option<BoundMtPool>,
}

impl MultiPoolVoxel {
    pub fn validate(&self) -> Result<(), Error> {
        let p = self.pools.len();
        if p == 0 || p > MAX_POOLS {
            return Err(Kind::Usage
                .error(format!("MultiPoolVoxel requires 1..={MAX_POOLS} pools, got {p}")));
        }
        let mut f_sum = 0.0_f64;
        for pool in &self.pools {
            if !(pool.fraction.is_finite()
                && pool.fraction > 0.0
                && pool.t1_s.is_finite()
                && pool.t1_s > 0.0
                && pool.t2_s.is_finite()
                && pool.t2_s > 0.0
                && pool.freq_offset_hz.is_finite())
            {
                return Err(Kind::Usage.error("invalid MultiPoolVoxel pool parameters"));
            }
            if let Some(dt) = pool.diffusion_tensor_um2_ms {
                let [dxx, dyy, dzz, dxy, dxz, dyz] = dt;
                let trace = dxx + dyy + dzz;
                let tol = 1e-12 * trace.max(1.0).powi(2);
                let m_xy = dxx * dyy - dxy * dxy;
                let m_xz = dxx * dzz - dxz * dxz;
                let m_yz = dyy * dzz - dyz * dyz;
                let det = dxx * (dyy * dzz - dyz * dyz) - dxy * (dxy * dzz - dyz * dxz)
                    + dxz * (dxy * dyz - dyy * dxz);
                if !dt.iter().all(|v| v.is_finite())
                    || dxx < 0.0
                    || dyy < 0.0
                    || dzz < 0.0
                    || m_xy < -tol
                    || m_xz < -tol
                    || m_yz < -tol
                    || det < -1e-12 * trace.max(1.0).powi(3)
                {
                    return Err(Kind::Usage.error(
                        "per-pool diffusion_tensor_um2_ms must be finite and positive semidefinite",
                    ));
                }
            }
            f_sum += pool.fraction;
        }
        if let Some(bp) = self.bound_pool {
            if !(bp.fraction.is_finite()
                && bp.fraction >= 0.0
                && bp.r1_bound.is_finite()
                && bp.r1_bound > 0.0
                && bp.t2_bound.is_finite()
                && bp.t2_bound > 0.0
                && bp.k_bound_to_water.is_finite()
                && bp.k_bound_to_water >= 0.0
                && bp.bound_freq_offset_hz.is_finite())
            {
                return Err(Kind::Usage.error("invalid MultiPoolVoxel bound_pool parameters"));
            }
            if let Some(dip) = bp.dipolar
                && !(dip.delta.is_finite()
                    && dip.delta > 0.0
                    && dip.delta <= 1.0
                    && dip.t1d_s.is_finite()
                    && dip.t1d_s > 0.0
                    && dip.local_hz.is_finite()
                    && dip.local_hz > 0.0)
            {
                return Err(Kind::Usage
                    .error("invalid DipolarOrderSpec: delta in (0, 1], t1d_s > 0, local_hz > 0"));
            }
        }
        if f_sum <= 0.0 || !f_sum.is_finite() {
            return Err(Kind::Usage.error("MultiPoolVoxel fractions must sum to a positive value"));
        }
        if self.exchange_hz.len() != p || self.exchange_hz.iter().any(|r| r.len() != p) {
            return Err(Kind::Usage.error("MultiPoolVoxel exchange_hz must be P x P"));
        }
        for i in 0..p {
            for j in 0..p {
                let kij = self.exchange_hz[i][j];
                if !kij.is_finite() || kij < 0.0 {
                    return Err(Kind::Usage.error("exchange rates must be finite and >= 0"));
                }
                if i != j {
                    let f_i = self.pools[i].fraction;
                    let f_j = self.pools[j].fraction;
                    let lhs = f_i * kij;
                    let rhs = f_j * self.exchange_hz[j][i];
                    let scale = lhs.max(rhs).max(1e-12);
                    if (lhs - rhs).abs() > 1e-4 * scale {
                        return Err(Kind::Usage.error(format!(
                            "MultiPoolVoxel detailed balance violated between pools {i} and {j}: \
                             f_{i}*k_{i}{j}={lhs:.4e} != f_{j}*k_{j}{i}={rhs:.4e}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn normalized_fractions(&self) -> Vec<f64> {
        let sum: f64 = self.pools.iter().map(|p| p.fraction).sum();
        self.pools.iter().map(|p| p.fraction / sum).collect()
    }

    /// Convert any [`vlab_cest::Model`] (water + up to 5 CEST solute pools with optional
    /// pH/temperature kinetics + optional semi-solid MT bound pool with MT asymmetry) directly
    /// into a [`MultiPoolVoxel`] for unified 2D/3D CEST imaging inside `vlab-image`.
    pub fn from_cest_model(model: &vlab_cest::Model) -> Result<Self, Error> {
        let p = 1 + model.solutes.len();
        if p > MAX_POOLS {
            return Err(Kind::Usage.error(format!(
                "CEST model has {} mobile pools (water + solutes), exceeding MultiPoolVoxel limit {MAX_POOLS}",
                p
            )));
        }
        if !model.field.is_finite()
            || model.field <= 0.0
            || !model.gamma_hz_per_t.is_finite()
            || model.gamma_hz_per_t <= 0.0
        {
            return Err(Kind::Usage.error("CEST model field and gamma_hz_per_t must be positive"));
        }
        let mhz = model.gamma_hz_per_t * model.field * 1e-6;
        let b0_hz = model.b0_ppm * mhz;
        let mut pools = Vec::with_capacity(p);
        pools.push(WaterPoolSpec {
            fraction: model.water.fraction,
            t1_s: 1.0 / model.water.r1,
            t2_s: 1.0 / model.water.r2,
            freq_offset_hz: b0_hz,
            diffusion_tensor_um2_ms: None,
        });
        let mut exchange_hz = vec![vec![0.0; p]; p];
        for (idx, sol) in model.solutes.iter().enumerate() {
            let rate = match (sol.kinetics, model.ph, model.temp_k) {
                (Some(kin), Some(ph), temp) => kin.rate(ph, temp.unwrap_or(310.15)),
                (Some(kin), None, Some(temp)) => kin.rate(7.0, temp),
                _ => sol.rate,
            };
            pools.push(WaterPoolSpec {
                fraction: sol.fraction,
                t1_s: 1.0 / sol.r1,
                t2_s: 1.0 / sol.r2,
                freq_offset_hz: b0_hz + sol.ppm * mhz,
                diffusion_tensor_um2_ms: None,
            });
            let k = idx + 1;
            exchange_hz[k][0] = rate;
            exchange_hz[0][k] = rate * sol.fraction / model.water.fraction;
        }
        let bound_pool = model.bound.map(|b| BoundMtPool {
            fraction: b.fraction / model.water.fraction,
            r1_bound: b.r1,
            t2_bound: b.t2,
            k_bound_to_water: b.rate,
            bound_freq_offset_hz: b0_hz + b.ppm * mhz,
            lineshape: match b.lineshape {
                vlab_cest::Line::SuperLorentz => vlab_primitives::mt::Lineshape::SuperLorentz,
                vlab_cest::Line::Lorentz | vlab_cest::Line::None => {
                    vlab_primitives::mt::Lineshape::Lorentz
                }
            },
            dipolar: None,
        });
        let vox = Self { pools, exchange_hz, bound_pool };
        vox.validate()?;
        Ok(vox)
    }

    /// Built-in physical CEST and inhomogeneous MT (ihMT) voxel presets for unified 2D/3D
    /// imaging: `"amide"`, `"glutamate"`, `"creatine"`, `"gm"`, `"wm"`, `"ihmt_wm"`, `"ihmt_hair"`.
    pub fn cest_preset(name: &str, field_t: f64) -> Result<Self, Error> {
        if !field_t.is_finite() || field_t <= 0.0 {
            return Err(Kind::Usage.error("field_t must be finite and positive"));
        }
        let mhz = vlab_primitives::GAMMA_HZ_PER_T * field_t * 1e-6;
        match name.trim().to_ascii_lowercase().as_str() {
            "amide" | "apt" => Self::from_cest_model(&vlab_cest::Model {
                water: vlab_cest::Water { fraction: 1.0, r1: 0.65, r2: 14.0 },
                solutes: vec![vlab_cest::Solute {
                    name: "amide".into(),
                    fraction: 0.001,
                    r1: 1.0,
                    r2: 67.0,
                    rate: 30.0,
                    ppm: 3.5,
                    kinetics: Some(vlab_cest::ExchangeKinetics::amide()),
                }],
                bound: None,
                field: field_t,
                gamma_hz_per_t: vlab_primitives::GAMMA_HZ_PER_T,
                b0_ppm: 0.0,
                relative_b1: 1.0,
                reset: true,
                start: 1.0,
                ph: None,
                temp_k: None,
            }),
            "glutamate" | "glucest" => Self::from_cest_model(&vlab_cest::Model {
                water: vlab_cest::Water { fraction: 1.0, r1: 0.65, r2: 14.0 },
                solutes: vec![vlab_cest::Solute {
                    name: "glutamate".into(),
                    fraction: 0.002,
                    r1: 1.0,
                    r2: 100.0,
                    rate: 2000.0,
                    ppm: 3.0,
                    kinetics: Some(vlab_cest::ExchangeKinetics::glutamate()),
                }],
                bound: None,
                field: field_t,
                gamma_hz_per_t: vlab_primitives::GAMMA_HZ_PER_T,
                b0_ppm: 0.0,
                relative_b1: 1.0,
                reset: true,
                start: 1.0,
                ph: None,
                temp_k: None,
            }),
            "creatine" | "cr" => Self::from_cest_model(&vlab_cest::Model {
                water: vlab_cest::Water { fraction: 1.0, r1: 0.65, r2: 14.0 },
                solutes: vec![vlab_cest::Solute {
                    name: "creatine".into(),
                    fraction: 0.0015,
                    r1: 1.0,
                    r2: 50.0,
                    rate: 950.0,
                    ppm: 2.0,
                    kinetics: Some(vlab_cest::ExchangeKinetics::creatine()),
                }],
                bound: None,
                field: field_t,
                gamma_hz_per_t: vlab_primitives::GAMMA_HZ_PER_T,
                b0_ppm: 0.0,
                relative_b1: 1.0,
                reset: true,
                start: 1.0,
                ph: None,
                temp_k: None,
            }),
            "gm" | "cest_gm" => Self::from_cest_model(&vlab_cest::Model {
                water: vlab_cest::Water { fraction: 1.0, r1: 0.50, r2: 18.0 },
                solutes: vec![
                    vlab_cest::Solute {
                        name: "amide".into(),
                        fraction: 0.0009,
                        r1: 1.0,
                        r2: 67.0,
                        rate: 30.0,
                        ppm: 3.5,
                        kinetics: None,
                    },
                    vlab_cest::Solute {
                        name: "amine".into(),
                        fraction: 0.0012,
                        r1: 1.0,
                        r2: 100.0,
                        rate: 1500.0,
                        ppm: 3.0,
                        kinetics: None,
                    },
                    vlab_cest::Solute {
                        name: "noe".into(),
                        fraction: 0.0045,
                        r1: 1.0,
                        r2: 200.0,
                        rate: 16.0,
                        ppm: -3.5,
                        kinetics: None,
                    },
                ],
                bound: Some(vlab_cest::Bound {
                    fraction: 0.06,
                    r1: 1.0,
                    t2: 12e-6,
                    rate: 25.0,
                    ppm: vlab_cest::MT_ASYMMETRY_PPM,
                    lineshape: vlab_cest::Line::SuperLorentz,
                    cutoff_hz: None,
                    smooth_cutoff: false,
                }),
                field: field_t,
                gamma_hz_per_t: vlab_primitives::GAMMA_HZ_PER_T,
                b0_ppm: 0.0,
                relative_b1: 1.0,
                reset: true,
                start: 1.0,
                ph: None,
                temp_k: None,
            }),
            "wm" | "cest_wm" => Self::from_cest_model(&vlab_cest::Model {
                water: vlab_cest::Water { fraction: 1.0, r1: 0.80, r2: 22.0 },
                solutes: vec![
                    vlab_cest::Solute {
                        name: "amide".into(),
                        fraction: 0.0007,
                        r1: 1.0,
                        r2: 67.0,
                        rate: 30.0,
                        ppm: 3.5,
                        kinetics: None,
                    },
                    vlab_cest::Solute {
                        name: "noe".into(),
                        fraction: 0.0080,
                        r1: 1.0,
                        r2: 200.0,
                        rate: 16.0,
                        ppm: -3.5,
                        kinetics: None,
                    },
                ],
                bound: Some(vlab_cest::Bound {
                    fraction: 0.14,
                    r1: 1.0,
                    t2: 12e-6,
                    rate: 25.0,
                    ppm: vlab_cest::MT_ASYMMETRY_PPM,
                    lineshape: vlab_cest::Line::SuperLorentz,
                    cutoff_hz: None,
                    smooth_cutoff: false,
                }),
                field: field_t,
                gamma_hz_per_t: vlab_primitives::GAMMA_HZ_PER_T,
                b0_ppm: 0.0,
                relative_b1: 1.0,
                reset: true,
                start: 1.0,
                ph: None,
                temp_k: None,
            }),
            "ihmt_wm" => {
                let vox = Self {
                    pools: vec![WaterPoolSpec {
                        fraction: 1.0,
                        t1_s: 1.0,
                        t2_s: 0.055,
                        freq_offset_hz: 0.0,
                        diffusion_tensor_um2_ms: None,
                    }],
                    exchange_hz: vec![vec![0.0]],
                    bound_pool: Some(BoundMtPool {
                        fraction: 0.15 / 0.85,
                        r1_bound: 1.0,
                        t2_bound: 12e-6,
                        k_bound_to_water: 45.0,
                        bound_freq_offset_hz: vlab_cest::MT_ASYMMETRY_PPM * mhz,
                        lineshape: vlab_primitives::mt::Lineshape::SuperLorentz,
                        dipolar: Some(DipolarOrderSpec {
                            delta: 1.0,
                            t1d_s: 6.2e-3,
                            local_hz: 3_425.0,
                        }),
                    }),
                };
                vox.validate()?;
                Ok(vox)
            }
            "ihmt_hair" => {
                let vox = Self {
                    pools: vec![WaterPoolSpec {
                        fraction: 1.0,
                        t1_s: 2.0,
                        t2_s: 0.080,
                        freq_offset_hz: 0.0,
                        diffusion_tensor_um2_ms: None,
                    }],
                    exchange_hz: vec![vec![0.0]],
                    bound_pool: Some(BoundMtPool {
                        fraction: 0.12,
                        r1_bound: 1.0,
                        t2_bound: 12e-6,
                        k_bound_to_water: 35.0,
                        bound_freq_offset_hz: 0.0,
                        lineshape: vlab_primitives::mt::Lineshape::SuperLorentz,
                        dipolar: Some(DipolarOrderSpec {
                            delta: 1.0,
                            t1d_s: 12e-3,
                            local_hz: 3_200.0,
                        }),
                    }),
                };
                vox.validate()?;
                Ok(vox)
            }
            other => Err(Kind::Usage.error(format!(
                "unknown --cest-preset '{other}' (expected amide, glutamate, creatine, gm, wm, ihmt_wm, ihmt_hair)"
            ))),
        }
    }
}

/// Fixed-size small dense matrix multiplication `out = A * B` for `n <= N` (in-place target,
/// avoiding large stack-array return copies).
#[inline]
fn mat_mul_into<const N: usize>(
    a: &[[f64; N]; N],
    b: &[[f64; N]; N],
    out: &mut [[f64; N]; N],
    n: usize,
) {
    for row in out.iter_mut().take(n) {
        row[..n].fill(0.0);
    }
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
}

/// Exact scaling-and-squaring Taylor(8) matrix exponential `exp(A)` for real `n x n` (`n <= N`),
/// reusing two stack scratch matrices to avoid return-by-value copies.
fn expm_small<const N: usize>(a: &[[f64; N]; N], n: usize) -> [[f64; N]; N] {
    let mut norm1 = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0_f64;
        for row in a.iter().take(n) {
            col_sum += row[j].abs();
        }
        norm1 = norm1.max(col_sum);
    }
    let s = if norm1 > 0.25 { (norm1 * 4.0).log2().ceil().max(0.0) as u32 } else { 0 };
    let scale = 0.5_f64.powi(s as i32);
    let mut m = [[0.0_f64; N]; N];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j] * scale;
        }
    }
    let mut res = [[0.0_f64; N]; N];
    let mut term = [[0.0_f64; N]; N];
    let mut tmp = [[0.0_f64; N]; N];
    for i in 0..n {
        res[i][i] = 1.0;
        term[i][i] = 1.0;
    }
    for k in 1..=8 {
        mat_mul_into(&term, &m, &mut tmp, n);
        let inv_k = 1.0 / k as f64;
        for i in 0..n {
            for j in 0..n {
                let v = tmp[i][j] * inv_k;
                term[i][j] = v;
                res[i][j] += v;
            }
        }
    }
    for _ in 0..s {
        mat_mul_into(&res, &res, &mut tmp, n);
        for i in 0..n {
            res[i][..n].copy_from_slice(&tmp[i][..n]);
        }
    }
    res
}

/// Maximum augmented state dimension for [`MultiPoolPulseMap`]: `3 * MAX_POOLS + 3 + 1`.
pub const MAX_BLOCK_DIM: usize = 3 * MAX_POOLS + 4;

/// Precomputed affine pulse propagator `x_out = M * x_in` for [`MultiPoolState`],
/// cached per `(pulse, compartment)` for nominal spins and per-spin across TRs for non-nominal
/// stationary spins (turns O(dim^3) `expm` into a single O(dim^2) matvec!).
#[derive(Clone, Debug)]
pub struct MultiPoolPulseMap {
    pub n_pools: usize,
    pub has_bound: bool,
    pub has_dipolar: bool,
    pub dim: usize,
    pub mat: [[f64; MAX_BLOCK_DIM]; MAX_BLOCK_DIM],
}

impl MultiPoolPulseMap {
    /// Apply this cached affine pulse map to `state` in `O(dim^2)` with zero allocations.
    #[inline]
    pub fn apply(&self, state: &mut MultiPoolState) {
        let p = self.n_pools;
        let dim = self.dim;
        let aug = dim - 1;
        let mut x = [0.0_f64; MAX_BLOCK_DIM];
        for i in 0..p {
            x[3 * i] = state.m[i][0];
            x[3 * i + 1] = state.m[i][1];
            x[3 * i + 2] = state.m[i][2];
        }
        if self.has_bound {
            x[3 * p] = state.bound_z;
            if self.has_dipolar {
                x[3 * p + 1] = state.bound_dipolar_z;
                x[3 * p + 2] = state.dipolar_beta;
            }
        }
        x[aug] = 1.0;
        let mut y = [0.0_f64; MAX_BLOCK_DIM];
        for i in 0..aug {
            let row = &self.mat[i];
            let mut acc = 0.0;
            for j in 0..dim {
                acc += row[j] * x[j];
            }
            y[i] = acc;
        }
        for i in 0..p {
            state.m[i] = [y[3 * i], y[3 * i + 1], y[3 * i + 2]];
        }
        if self.has_bound {
            state.bound_z = y[3 * p];
            if self.has_dipolar {
                state.bound_dipolar_z = y[3 * p + 1];
                state.dipolar_beta = y[3 * p + 2];
            }
        }
    }

    /// Left-multiply every mobile pool's `(Mx, My)` rows by `Rz(angle)` (`[c, s]`),
    /// used to bake carrier-frame exit (`leave_carrier`) directly into a cached map.
    pub fn post_turn_z(&mut self, [c, s]: [f64; 2]) {
        if s == 0.0 && c == 1.0 {
            return;
        }
        let dim = self.dim;
        for i in 0..self.n_pools {
            let r0 = 3 * i;
            let r1 = 3 * i + 1;
            for col in 0..dim {
                let x = self.mat[r0][col];
                let y = self.mat[r1][col];
                self.mat[r0][col] = c * x - s * y;
                self.mat[r1][col] = s * x + c * y;
            }
        }
    }

    /// Conjugate every mobile pool's `(Mx, My)` block by `Rz(+phi) * M * Rz(-phi)` so static
    /// transmit phase shifts can be baked directly into a cached per-spin map.
    pub fn wrap_phase_z(&mut self, [c, s]: [f64; 2]) {
        if s == 0.0 && c == 1.0 {
            return;
        }
        // Right-multiply by Rz(-phi): [x', y'] = [c x + s y, -s x + c y]
        let dim = self.dim;
        for row in 0..dim - 1 {
            for i in 0..self.n_pools {
                let c0 = 3 * i;
                let c1 = 3 * i + 1;
                let a = self.mat[row][c0];
                let b = self.mat[row][c1];
                self.mat[row][c0] = a * c - b * s;
                self.mat[row][c1] = a * s + b * c;
            }
        }
        // Left-multiply by Rz(+phi)
        self.post_turn_z([c, s]);
    }
}

/// Precomputed normalized power spectrum of a shaped / dual-band RF pulse for ihMT dipolar-order
/// propagation (computed ONCE per `(pulse_idx, compartment_idx)` instead of per spin/TR!).
#[derive(Clone, Debug)]
pub struct IhmtPulseSpec {
    /// Normalized `(freq_hz, power_fraction)` entries with `frac > 1e-4`.
    pub spectrum: Vec<(f64, f64)>,
    /// Unscaled mean RF power `(mean(|B1|^2)) * gamma^2` in `(rad/s)^2` at `scale = 1.0`.
    pub mean_p_rad2_unit: f64,
    /// Unscaled central RF amplitude `(mean_bx, mean_by)` in tesla at `scale = 1.0` (`(0, 0)` when
    /// `> 99%` of power is off-resonance `|f| >= 200 Hz`).
    pub central_t_unit: (f64, f64),
    /// Pulse duration in seconds.
    pub duration_s: f64,
}

impl IhmtPulseSpec {
    pub fn new(rf: &vlab_primitives::pulse::Rf, t2_bound: f64) -> Self {
        let n = rf.b1.len() as f64;
        let (mut sum_x, mut sum_y, mut sum_p) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut samples = Vec::with_capacity(rf.b1.len());
        for &(bx, by) in &rf.b1 {
            sum_x += bx;
            sum_y += by;
            sum_p += bx * bx + by * by;
            samples.push((bx, by, rf.dt));
        }
        let raw_spec = vlab_primitives::mt::power_spectrum(&samples, t2_bound);
        let mut spectrum = Vec::new();
        let mut off_res_frac = 0.0_f64;
        for (f_hz, frac) in raw_spec {
            if frac > 1e-4 {
                spectrum.push((f_hz, frac));
                if f_hz.abs() >= 200.0 {
                    off_res_frac += frac;
                }
            }
        }
        let central_t_unit = if off_res_frac > 0.99 { (0.0, 0.0) } else { (sum_x / n, sum_y / n) };
        Self {
            spectrum,
            mean_p_rad2_unit: (sum_p / n) * vlab_primitives::GAMMA * vlab_primitives::GAMMA,
            central_t_unit,
            duration_s: rf.duration(),
        }
    }
}

/// Precomputed exact longitudinal & transverse Bloch-McConnell propagators for a fixed `(model, dt)`.
/// Caching this across spins eliminates repeated matrix exponentials inside 2D/3D image loops.
/// Longitudinal dimension is `p` mobile pools + optional semi-solid bound pool (`bound_u` +
/// optional dipolar-coupled `bound_v`) + constant recovery column (`MAX_POOLS + 3` max).
#[derive(Clone, Debug)]
pub struct MultiPoolPropagator {
    pub n_pools: usize,
    pub has_bound: bool,
    pub has_dipolar: bool,
    pub dipolar_decay: f64,
    ez: [[f64; MAX_POOLS + 3]; MAX_POOLS + 2],
    /// Compact complex `P x P` transverse propagator `[re, im]` (`exy[i][j]` acts as
    /// `(re * mx - im * my, im * mx + re * my)`), halving memory footprint and loads.
    exy: [[[f64; 2]; MAX_POOLS]; MAX_POOLS],
}

impl MultiPoolVoxel {
    /// What diffusion leaves of the magnetisation of each pool: `exp(-b : D_i)` for a pool with
    /// a tensor of its own and `fallback` for the others.
    #[inline]
    pub(crate) fn attens(&self, b_mat: [f64; 6], fallback: f64) -> [f64; MAX_POOLS] {
        let mut attens = [fallback; MAX_POOLS];
        for (i, pool) in self.pools.iter().enumerate() {
            if let Some(dt) = pool.diffusion_tensor_um2_ms {
                let bd = (b_mat[0] * dt[0]
                    + b_mat[1] * dt[1]
                    + b_mat[2] * dt[2]
                    + 2.0 * (b_mat[3] * dt[3] + b_mat[4] * dt[4] + b_mat[5] * dt[5]))
                    * 1e-9;
                attens[i] = (-bd.max(0.0)).exp();
            }
        }
        attens
    }

    /// Precompute the exact `(ez, exy)` Bloch-McConnell free-interval propagators for duration `dt`,
    /// including optional longitudinal exchange with the semi-solid [`BoundMtPool`].
    pub fn free_propagator(&self, dt: f64) -> MultiPoolPropagator {
        self.build_propagator(dt, true)
    }

    /// Precompute the half-step Strang-split propagator for RF pulses (relaxation + exchange +
    /// bound-pool coupling WITHOUT per-pool chemical-shift precession, since `bloch::rotate`
    /// already applies each pool's exact off-resonance during the RF rotation step).
    pub fn rf_half_propagator(&self, half_dt: f64) -> MultiPoolPropagator {
        self.build_propagator(half_dt, false)
    }

    fn build_propagator(&self, dt: f64, include_freq_shift: bool) -> MultiPoolPropagator {
        let p = self.pools.len();
        let fracs = self.normalized_fractions();
        let has_bound = self.bound_pool.is_some_and(|bp| bp.fraction > 0.0);
        let dipolar = self.bound_pool.filter(|bp| bp.fraction > 0.0).and_then(|bp| bp.dipolar);
        let has_dipolar = dipolar.is_some();
        let dim_z = p + usize::from(has_bound) + usize::from(has_dipolar);
        let aug = dim_z; // constant recovery column index
        let mut az = [[0.0_f64; MAX_POOLS + 3]; MAX_POOLS + 3];
        for i in 0..p {
            let r1 = 1.0 / self.pools[i].t1_s;
            let k_out: f64 = (0..p).filter(|&j| j != i).map(|j| self.exchange_hz[i][j]).sum();
            az[i][i] = -(r1 + k_out) * dt;
            az[i][aug] = r1 * fracs[i] * dt;
            for j in 0..p {
                if j != i {
                    az[i][j] = self.exchange_hz[j][i] * dt;
                }
            }
        }
        if let Some(bp) = self.bound_pool
            && bp.fraction > 0.0
        {
            let k_bw = bp.k_bound_to_water;
            if let Some(dip) = bp.dipolar {
                let u_frac = bp.fraction * (1.0 - dip.delta) * fracs[0];
                let v_frac = bp.fraction * dip.delta * fracs[0];
                let k_wu = bp.fraction * (1.0 - dip.delta) * k_bw;
                let k_wv = bp.fraction * dip.delta * k_bw;
                let u_idx = p;
                let v_idx = p + 1;
                az[0][0] -= (k_wu + k_wv) * dt;
                az[0][u_idx] = k_bw * dt;
                az[0][v_idx] = k_bw * dt;
                az[u_idx][0] = k_wu * dt;
                az[u_idx][u_idx] = -(bp.r1_bound + k_bw) * dt;
                az[u_idx][aug] = bp.r1_bound * u_frac * dt;
                az[v_idx][0] = k_wv * dt;
                az[v_idx][v_idx] = -(bp.r1_bound + k_bw) * dt;
                az[v_idx][aug] = bp.r1_bound * v_frac * dt;
            } else {
                // Bound pool equilibrium relative to total mobile pools: `f_b = bp.fraction * fracs[0]`.
                // Detailed balance: `fracs[0] * k_wb = f_b * k_bw` => `k_wb = bp.fraction * k_bw`.
                let f_b = bp.fraction * fracs[0];
                let k_wb = bp.fraction * k_bw;
                let b_idx = p;
                az[0][0] -= k_wb * dt;
                az[0][b_idx] = k_bw * dt;
                az[b_idx][0] = k_wb * dt;
                az[b_idx][b_idx] = -(bp.r1_bound + k_bw) * dt;
                az[b_idx][aug] = bp.r1_bound * f_b * dt;
            }
        }
        let ez_full = expm_small::<{ MAX_POOLS + 3 }>(&az, dim_z + 1);
        let mut ez = [[0.0_f64; MAX_POOLS + 3]; MAX_POOLS + 2];
        ez[..dim_z].copy_from_slice(&ez_full[..dim_z]);
        let dipolar_decay = dipolar.map_or(1.0, |dip| (-dt / dip.t1d_s).exp());

        let mut axy = [[0.0_f64; 2 * MAX_POOLS]; 2 * MAX_POOLS];
        for i in 0..p {
            let r2 = 1.0 / self.pools[i].t2_s;
            let k_out: f64 = (0..p).filter(|&j| j != i).map(|j| self.exchange_hz[i][j]).sum();
            let om = if include_freq_shift { TAU * self.pools[i].freq_offset_hz } else { 0.0 };
            axy[2 * i][2 * i] = -(r2 + k_out) * dt;
            axy[2 * i + 1][2 * i + 1] = -(r2 + k_out) * dt;
            axy[2 * i][2 * i + 1] = -om * dt;
            axy[2 * i + 1][2 * i] = om * dt;
            for j in 0..p {
                if j != i {
                    let kji = self.exchange_hz[j][i] * dt;
                    axy[2 * i][2 * j] = kji;
                    axy[2 * i + 1][2 * j + 1] = kji;
                }
            }
        }
        let exy_full = expm_small::<{ 2 * MAX_POOLS }>(&axy, 2 * p);
        let mut exy = [[[0.0_f64; 2]; MAX_POOLS]; MAX_POOLS];
        for i in 0..p {
            for j in 0..p {
                exy[i][j] = [exy_full[2 * i][2 * j], exy_full[2 * i + 1][2 * j]];
            }
        }
        MultiPoolPropagator { n_pools: p, has_bound, has_dipolar, dipolar_decay, ez, exy }
    }
}

/// Complex `P x P` propagator encoded as a real `2P x 2P` block matrix for transverse exchange,
/// chemical shift, and `T2` decay, paired with an augmented longitudinal matrix (including
/// optional semi-solid macromolecular MT pool `bound_z`).
#[derive(Clone, Debug)]
pub struct MultiPoolState {
    pub n_pools: usize,
    pub fractions: [f64; MAX_POOLS],
    /// Magnetization of each pool normalized to its own equilibrium (`M_eq = [0, 0, f_p]`).
    pub m: [Vec3; MAX_POOLS],
    /// Longitudinal magnetization of optional semi-solid MT bound pool (`bound_z` when no dipolar
    /// order, or non-dipolar fraction `(1 - delta) * f_b * f_0` when `dipolar` is set).
    pub bound_z: f64,
    /// Dipolar-coupled semi-solid longitudinal magnetization (`delta * f_b * f_0` at rest) for ihMT.
    pub bound_dipolar_z: f64,
    /// Dipolar order reservoir `beta` (`0.0` at rest; Malik 2020) for ihMT.
    pub dipolar_beta: f64,
}

impl MultiPoolState {
    pub fn equilibrium(model: &MultiPoolVoxel) -> Self {
        let fracs = model.normalized_fractions();
        let mut fractions = [0.0; MAX_POOLS];
        let mut m = [[0.0; 3]; MAX_POOLS];
        for (i, &f) in fracs.iter().enumerate() {
            fractions[i] = f;
            m[i] = [0.0, 0.0, f];
        }
        let (bound_z, bound_dipolar_z) = match model.bound_pool {
            Some(bp) if bp.fraction > 0.0 => match bp.dipolar {
                Some(dip) => {
                    (bp.fraction * (1.0 - dip.delta) * fracs[0], bp.fraction * dip.delta * fracs[0])
                }
                None => (bp.fraction * fracs[0], 0.0),
            },
            _ => (0.0, 0.0),
        };
        Self {
            n_pools: model.pools.len(),
            fractions,
            m,
            bound_z,
            bound_dipolar_z,
            dipolar_beta: 0.0,
        }
    }

    /// Total transverse magnetization summed over all pools: `[sum Mx, sum My]`.
    #[inline]
    pub fn total_xy(&self) -> [f64; 2] {
        let mut s = [0.0, 0.0];
        for m in self.m.iter().take(self.n_pools) {
            s[0] += m[0];
            s[1] += m[1];
        }
        s
    }

    /// Apply a precomputed [`MultiPoolPropagator`] plus spatial/B0 phase rotation and uniform
    /// diffusion attenuation in `O(P^2)` without recomputing matrix exponentials.
    #[inline]
    pub fn apply_propagator(
        &mut self,
        prop: &MultiPoolPropagator,
        turn_cycles: f64,
        diff_atten: f64,
    ) {
        self.apply_propagator_per_pool(prop, turn_cycles, [diff_atten; MAX_POOLS]);
    }

    /// Like [`Self::apply_propagator`], applying per-compartment anisotropic diffusion attenuation
    /// `exp(-b : D_i)` when pools carry their own [`WaterPoolSpec::diffusion_tensor_um2_ms`].
    #[inline]
    pub fn apply_propagator_with_b_matrix(
        &mut self,
        prop: &MultiPoolPropagator,
        turn_cycles: f64,
        b_mat: [f64; 6],
        model: &MultiPoolVoxel,
        fallback_atten: f64,
    ) {
        if b_mat[0] == 0.0 && b_mat[1] == 0.0 && b_mat[2] == 0.0 {
            self.apply_propagator_uniform(prop, turn_cycles, fallback_atten);
            return;
        }
        self.apply_propagator_per_pool(prop, turn_cycles, model.attens(b_mat, fallback_atten));
    }

    /// Turn and diffuse without any time for relaxation or exchange.
    pub fn turn_and_diffuse(
        &mut self,
        turn_cycles: f64,
        b_mat: [f64; 6],
        model: &MultiPoolVoxel,
        fallback_atten: f64,
    ) {
        let attens = model.attens(b_mat, fallback_atten);
        let (s, c) = (TAU * turn_cycles).sin_cos();
        for (m, a) in self.m.iter_mut().zip(attens).take(self.n_pools) {
            let (x, y) = (m[0], m[1]);
            (m[0], m[1]) = ((x * c - y * s) * a, (x * s + y * c) * a);
        }
    }

    #[inline]
    fn apply_propagator_uniform(
        &mut self,
        prop: &MultiPoolPropagator,
        turn_cycles: f64,
        atten: f64,
    ) {
        let p = self.n_pools;
        let (s, c) = if turn_cycles != 0.0 { (TAU * turn_cycles).sin_cos() } else { (0.0, 1.0) };
        let (cs, sn) = (c * atten, s * atten);
        let mut xy_in = [[0.0_f64; 2]; MAX_POOLS];
        let mut z_in = [0.0_f64; MAX_POOLS + 2];
        for i in 0..p {
            let [x, y, z] = self.m[i];
            xy_in[i] = [x * cs - y * sn, x * sn + y * cs];
            z_in[i] = z;
        }
        self.apply_propagator_from_buf(prop, &xy_in, &mut z_in);
    }

    #[inline]
    fn apply_propagator_per_pool(
        &mut self,
        prop: &MultiPoolPropagator,
        turn_cycles: f64,
        attens: [f64; MAX_POOLS],
    ) {
        let p = self.n_pools;
        let (s, c) = if turn_cycles != 0.0 { (TAU * turn_cycles).sin_cos() } else { (0.0, 1.0) };
        let mut xy_in = [[0.0_f64; 2]; MAX_POOLS];
        let mut z_in = [0.0_f64; MAX_POOLS + 2];
        for i in 0..p {
            let da = attens[i];
            let [x, y, z] = self.m[i];
            xy_in[i] = [(x * c - y * s) * da, (x * s + y * c) * da];
            z_in[i] = z;
        }
        self.apply_propagator_from_buf(prop, &xy_in, &mut z_in);
    }

    #[inline]
    fn apply_propagator_from_buf(
        &mut self,
        prop: &MultiPoolPropagator,
        xy_in: &[[f64; 2]; MAX_POOLS],
        z_in: &mut [f64; MAX_POOLS + 2],
    ) {
        let p = self.n_pools;
        let dim_z = p + usize::from(prop.has_bound) + usize::from(prop.has_dipolar);
        if prop.has_bound {
            z_in[p] = self.bound_z;
            if prop.has_dipolar {
                z_in[p + 1] = self.bound_dipolar_z;
            }
        }
        for i in 0..p {
            let mut acc_z = prop.ez[i][dim_z];
            for j in 0..dim_z {
                acc_z += prop.ez[i][j] * z_in[j];
            }
            let (mut rx, mut ry) = (0.0, 0.0);
            let row = &prop.exy[i];
            for j in 0..p {
                let [re, im] = row[j];
                let [mx, my] = xy_in[j];
                rx += re * mx - im * my;
                ry += im * mx + re * my;
            }
            self.m[i] = [rx, ry, acc_z];
        }
        if prop.has_bound {
            let mut bz = prop.ez[p][dim_z];
            for j in 0..dim_z {
                bz += prop.ez[p][j] * z_in[j];
            }
            self.bound_z = bz;
            if prop.has_dipolar {
                let mut bdz = prop.ez[p + 1][dim_z];
                for j in 0..dim_z {
                    bdz += prop.ez[p + 1][j] * z_in[j];
                }
                self.bound_dipolar_z = bdz;
                self.dipolar_beta *= prop.dipolar_decay;
            }
        }
    }

    /// Advance free precession, relaxation, chemical shifts, and inter-pool exchange by `dt` s
    /// with common base phase turn `turn_cycles` (from gradients + scanner B0) and transverse
    /// diffusion attenuation `diff_atten`.
    pub fn step_free(
        &mut self,
        model: &MultiPoolVoxel,
        dt: f64,
        turn_cycles: f64,
        diff_atten: f64,
    ) {
        if dt <= 0.0 {
            if turn_cycles != 0.0 || diff_atten != 1.0 {
                let (s, c) = (TAU * turn_cycles).sin_cos();
                for m in self.m.iter_mut().take(self.n_pools) {
                    let (x, y) = (m[0], m[1]);
                    m[0] = (x * c - y * s) * diff_atten;
                    m[1] = (x * s + y * c) * diff_atten;
                }
            }
            return;
        }
        let prop = model.free_propagator(dt);
        self.apply_propagator(&prop, turn_cycles, diff_atten);
    }

    /// Apply one RF sample `(bx, by)` (tesla) of duration `dt` s at base Bloch offset `offset_hz`
    /// using symmetric Strang splitting with a precomputed `half_prop = model.rf_half_propagator(0.5 * dt)`:
    /// half free-relaxation/exchange (no duplicate chemical shift), per-pool Rodrigues RF rotation
    /// (including each pool's exact chemical shift) + bound-pool RF saturation (`Lorentz` /
    /// `SuperLorentz` / `GeneralizedBloch`), half free-relaxation/exchange.
    #[inline]
    pub fn step_rf_sample_with(
        &mut self,
        model: &MultiPoolVoxel,
        half_prop: &MultiPoolPropagator,
        b1: (f64, f64),
        offset_hz: f64,
        dt: f64,
    ) {
        self.apply_propagator(half_prop, 0.0, 1.0);
        for i in 0..self.n_pools {
            // Pool shift in Pulseq +B0 sign -> negated in Bloch offset convention
            let pool_off = offset_hz - model.pools[i].freq_offset_hz;
            self.m[i] = bloch::rotate(self.m[i], b1, pool_off, dt);
        }
        if let Some(bp) = model.bound_pool
            && bp.fraction > 0.0
        {
            let w1_rad_s = vlab_primitives::GAMMA * b1.0.hypot(b1.1);
            if w1_rad_s > 0.0 {
                let df = offset_hz - bp.bound_freq_offset_hz;
                let r_rf = match bp.lineshape {
                    vlab_primitives::mt::Lineshape::Lorentz => {
                        let x = TAU * df * bp.t2_bound;
                        w1_rad_s * w1_rad_s * bp.t2_bound / (1.0 + x * x)
                    }
                    vlab_primitives::mt::Lineshape::SuperLorentz => {
                        std::f64::consts::PI
                            * w1_rad_s
                            * w1_rad_s
                            * vlab_primitives::mt::tabled(df, bp.t2_bound)
                    }
                    vlab_primitives::mt::Lineshape::GeneralizedBloch => {
                        vlab_primitives::mt::gen_bloch::effective_rate_rect(
                            w1_rad_s,
                            dt,
                            df,
                            bp.t2_bound,
                        )
                    }
                };
                if let Some(dip) = bp.dipolar {
                    // Exact Malik 2020 2x2 Provotorov coupling for `(bound_dipolar_z, dipolar_beta)`.
                    let x = df / dip.local_hz;
                    let w = r_rf;
                    let cross = r_rf * x;
                    let loss = r_rf * x * x;
                    let mut m2 = [[0.0_f64; 2]; 2];
                    m2[0][0] = -w * dt;
                    m2[0][1] = cross * dt;
                    m2[1][0] = cross * dt;
                    m2[1][1] = -loss * dt;
                    let e2 = expm_small::<2>(&m2, 2);
                    let vz = self.bound_dipolar_z;
                    let bt = self.dipolar_beta;
                    self.bound_z *= (-w * dt).exp();
                    self.bound_dipolar_z = e2[0][0] * vz + e2[0][1] * bt;
                    self.dipolar_beta = e2[1][0] * vz + e2[1][1] * bt;
                } else {
                    self.bound_z *= (-r_rf * dt).exp();
                }
            }
        }
        self.apply_propagator(half_prop, 0.0, 1.0);
    }

    /// Exact single-step Bloch-McConnell matrix-exponential propagator for a constant-amplitude
    /// CW / block RF pulse `(bx, by)` (tesla) of arbitrary duration `dt` s (e.g. 100 ms–2 s CEST
    /// or ihMT saturation blocks) at base Bloch offset `offset_hz`, avoiding thousands of small
    /// Strang substeps while matching `vlab-cest` and `vlab-compartment::ihmt` to high precision.
    pub fn step_rf_block_exact(
        &mut self,
        model: &MultiPoolVoxel,
        b1: (f64, f64),
        offset_hz: f64,
        dt: f64,
        sidebands_hz_rate: Option<&[(f64, f64)]>,
    ) {
        if dt <= 0.0 {
            return;
        }
        let map = model.rf_block_map(b1, offset_hz, dt, sidebands_hz_rate);
        map.apply(self);
    }
}

impl MultiPoolVoxel {
    /// Build the exact single-step affine pulse map [`MultiPoolPulseMap`] for a constant-amplitude
    /// CW / block RF pulse `(bx, by)` (tesla) of duration `dt` s at base Bloch offset `offset_hz`,
    /// or an ihMT power-spectrum pulse with explicit `sidebands_hz_rate`.
    pub fn rf_block_map(
        &self,
        b1: (f64, f64),
        offset_hz: f64,
        dt: f64,
        sidebands_hz_rate: Option<&[(f64, f64)]>,
    ) -> MultiPoolPulseMap {
        let p = self.pools.len();
        let fracs = self.normalized_fractions();
        let has_bound = self.bound_pool.is_some_and(|bp| bp.fraction > 0.0);
        let dipolar = self.bound_pool.filter(|bp| bp.fraction > 0.0).and_then(|bp| bp.dipolar);
        let has_dip = dipolar.is_some();
        let dim = 3 * p + usize::from(has_bound) + 2 * usize::from(has_dip) + 1;
        let aug = dim - 1;
        let mut a = [[0.0_f64; MAX_BLOCK_DIM]; MAX_BLOCK_DIM];
        if dt <= 0.0 {
            for (i, row) in a.iter_mut().enumerate().take(dim) {
                row[i] = 1.0;
            }
            return MultiPoolPulseMap { n_pools: p, has_bound, has_dipolar: has_dip, dim, mat: a };
        }
        let wx = vlab_primitives::GAMMA * b1.0;
        let wy = vlab_primitives::GAMMA * b1.1;

        for i in 0..p {
            let o = 3 * i;
            let r1 = 1.0 / self.pools[i].t1_s;
            let r2 = 1.0 / self.pools[i].t2_s;
            let k_out: f64 = (0..p).filter(|&j| j != i).map(|j| self.exchange_hz[i][j]).sum();
            let wz = -TAU * (offset_hz - self.pools[i].freq_offset_hz);
            a[o][o] = -(r2 + k_out);
            a[o][o + 1] = wz;
            a[o][o + 2] = -wy;
            a[o + 1][o] = -wz;
            a[o + 1][o + 1] = -(r2 + k_out);
            a[o + 1][o + 2] = wx;
            a[o + 2][o] = wy;
            a[o + 2][o + 1] = -wx;
            a[o + 2][o + 2] = -(r1 + k_out);
            a[o + 2][aug] = r1 * fracs[i];
            for (j, ex_row) in self.exchange_hz.iter().enumerate().take(p) {
                if j != i {
                    let kji = ex_row[i];
                    let oj = 3 * j;
                    a[o][oj] = kji;
                    a[o + 1][oj + 1] = kji;
                    a[o + 2][oj + 2] = kji;
                }
            }
        }
        if let Some(bp) = self.bound_pool
            && bp.fraction > 0.0
        {
            let k_bw = bp.k_bound_to_water;
            let rate_at = |df: f64, w1: f64| -> f64 {
                if w1 <= 0.0 {
                    return 0.0;
                }
                match bp.lineshape {
                    vlab_primitives::mt::Lineshape::Lorentz => {
                        let x = TAU * df * bp.t2_bound;
                        w1 * w1 * bp.t2_bound / (1.0 + x * x)
                    }
                    vlab_primitives::mt::Lineshape::SuperLorentz => {
                        std::f64::consts::PI
                            * w1
                            * w1
                            * vlab_primitives::mt::tabled(df, bp.t2_bound)
                    }
                    vlab_primitives::mt::Lineshape::GeneralizedBloch => {
                        vlab_primitives::mt::gen_bloch::effective_rate_rect(w1, dt, df, bp.t2_bound)
                    }
                }
            };
            let w1 = wx.hypot(wy);
            let df_single = offset_hz - bp.bound_freq_offset_hz;
            if let Some(dip) = bp.dipolar {
                let u_idx = 3 * p;
                let v_idx = 3 * p + 1;
                let bt_idx = 3 * p + 2;
                let u_frac = bp.fraction * (1.0 - dip.delta) * fracs[0];
                let v_frac = bp.fraction * dip.delta * fracs[0];
                let k_wu = bp.fraction * (1.0 - dip.delta) * k_bw;
                let k_wv = bp.fraction * dip.delta * k_bw;
                let (mut w_tot, mut cross, mut loss) = (0.0_f64, 0.0_f64, 0.0_f64);
                if let Some(bands) = sidebands_hz_rate {
                    for &(f_hz, r) in bands {
                        let x = f_hz / dip.local_hz;
                        w_tot += r;
                        cross += r * x;
                        loss += r * x * x;
                    }
                } else {
                    let r = rate_at(df_single, w1);
                    let x = df_single / dip.local_hz;
                    w_tot = r;
                    cross = r * x;
                    loss = r * x * x;
                }
                a[2][2] -= k_wu + k_wv;
                a[2][u_idx] = k_bw;
                a[2][v_idx] = k_bw;
                a[u_idx][2] = k_wu;
                a[u_idx][u_idx] = -(bp.r1_bound + k_bw + w_tot);
                a[u_idx][aug] = bp.r1_bound * u_frac;
                a[v_idx][2] = k_wv;
                a[v_idx][v_idx] = -(bp.r1_bound + k_bw + w_tot);
                a[v_idx][bt_idx] = cross;
                a[v_idx][aug] = bp.r1_bound * v_frac;
                a[bt_idx][v_idx] = cross;
                a[bt_idx][bt_idx] = -(1.0 / dip.t1d_s + loss);
            } else {
                let b_idx = 3 * p;
                let f_b = bp.fraction * fracs[0];
                let k_wb = bp.fraction * k_bw;
                let w_tot = if let Some(bands) = sidebands_hz_rate {
                    bands.iter().map(|&(_, r)| r).sum()
                } else {
                    rate_at(df_single, w1)
                };
                a[2][2] -= k_wb;
                a[2][b_idx] = k_bw;
                a[b_idx][2] = k_wb;
                a[b_idx][b_idx] = -(bp.r1_bound + k_bw + w_tot);
                a[b_idx][aug] = bp.r1_bound * f_b;
            }
        }
        for row in a.iter_mut().take(dim) {
            for val in row.iter_mut().take(dim) {
                *val *= dt;
            }
        }
        // Dispatch to compact 10x10 stack matrix when `dim <= 10` (1-2 mobile pools + bound/dipolar),
        // cutting cache/stack traffic by ~4.8x over the full 22x22 matrix.
        let mat = if dim <= 10 {
            let mut small = [[0.0_f64; 10]; 10];
            for i in 0..dim {
                small[i][..dim].copy_from_slice(&a[i][..dim]);
            }
            let es = expm_small::<10>(&small, dim);
            let mut full = [[0.0_f64; MAX_BLOCK_DIM]; MAX_BLOCK_DIM];
            for i in 0..dim {
                full[i][..dim].copy_from_slice(&es[i][..dim]);
            }
            full
        } else {
            expm_small::<MAX_BLOCK_DIM>(&a, dim)
        };
        MultiPoolPulseMap { n_pools: p, has_bound, has_dipolar: has_dip, dim, mat }
    }

    /// Build the exact [`MultiPoolPulseMap`] for a precomputed [`IhmtPulseSpec`] at field
    /// `(scale, base_off)` without recomputing the FFT power spectrum.
    pub fn ihmt_pulse_map(
        &self,
        spec: &IhmtPulseSpec,
        scale: f64,
        base_off: f64,
    ) -> MultiPoolPulseMap {
        let bp = self.bound_pool.expect("ihmt_pulse_map requires bound_pool");
        let mean_p_rad2 = spec.mean_p_rad2_unit * scale * scale;
        let mut bands = Vec::with_capacity(spec.spectrum.len());
        for &(f_hz, frac) in &spec.spectrum {
            // `power_spectrum` uses `exp(-i 2 pi f t)`, so a carrier `exp(+i 2 pi f0 t)` has peak
            // at `+f0`; its offset from the bound pool (Pulseq `+B0` sign) is `base_off + f_hz - b0_bound`.
            let df = base_off + f_hz - bp.bound_freq_offset_hz;
            let w1_sq = frac * mean_p_rad2;
            let rate = match bp.lineshape {
                vlab_primitives::mt::Lineshape::Lorentz => {
                    let x = TAU * df * bp.t2_bound;
                    w1_sq * bp.t2_bound / (1.0 + x * x)
                }
                vlab_primitives::mt::Lineshape::SuperLorentz => {
                    std::f64::consts::PI * w1_sq * vlab_primitives::mt::tabled(df, bp.t2_bound)
                }
                vlab_primitives::mt::Lineshape::GeneralizedBloch => {
                    vlab_primitives::mt::gen_bloch::effective_rate_rect(
                        w1_sq.sqrt(),
                        spec.duration_s,
                        df,
                        bp.t2_bound,
                    )
                }
            };
            bands.push((df, rate));
        }
        let central = (spec.central_t_unit.0 * scale, spec.central_t_unit.1 * scale);
        self.rf_block_map(central, base_off, spec.duration_s, Some(&bands))
    }
}

impl MultiPoolState {
    /// Convenience single-sample RF step (computes `rf_half_propagator` on the fly).
    /// Prefer [`Self::step_rf_sample_with`] inside loops over RF samples or spins.
    pub fn step_rf_sample(
        &mut self,
        model: &MultiPoolVoxel,
        b1: (f64, f64),
        offset_hz: f64,
        dt: f64,
    ) {
        let half_prop = model.rf_half_propagator(0.5 * dt);
        self.step_rf_sample_with(model, &half_prop, b1, offset_hz, dt);
    }
}
