//! Spatially and temporally varying 3D velocity fields `v(r, t)` for coupled restricted
//! diffusion + flow / phase-contrast / IVIM Monte-Carlo simulation across all substrates.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use vlab_primitives::error::{Error, Kind};
use vlab_primitives::linalg::{dot3, scale3, sub3};

/// 3D velocity field `v(r, t)` (m/s) advecting random walkers by `v(r, t) * dt` on every step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum VelocityField {
    #[default]
    None,
    /// Spatially and temporally uniform bulk velocity `[vx, vy, vz]` in m/s.
    Uniform { velocity_m_s: [f64; 3] },
    /// Laminar parabolic Poiseuille pipe/vessel flow along `axis`:
    /// `v(r) = v_max * (1 - (r_perp / radius_m)^2) * axis_hat` for `r_perp < radius_m`, else `0`.
    PoiseuilleTube {
        #[serde(default)]
        origin_m: [f64; 3],
        axis: [f64; 3],
        radius_m: f64,
        v_max_m_s: f64,
    },
    /// Linear Couette shear flow: `v(r) = shear_rate_s * ((r - origin) . grad_dir_hat) * flow_dir_hat`.
    Shear {
        #[serde(default)]
        origin_m: [f64; 3],
        flow_dir: [f64; 3],
        grad_dir: [f64; 3],
        shear_rate_s: f64,
    },
    /// Spatially uniform pulsatile (cardiac/CSF) flow: `v(t) = base + amp * sin(2 pi f t + phase)`.
    Pulsatile {
        base_m_s: [f64; 3],
        amp_m_s: [f64; 3],
        freq_hz: f64,
        #[serde(default)]
        phase_rad: f64,
    },
    /// Trilinearly interpolated 3D regular CFD velocity grid (`dims = [nx, ny, nz]`, x-fastest).
    Grid3D { origin_m: [f64; 3], spacing_m: [f64; 3], dims: [usize; 3], vectors_m_s: Vec<[f64; 3]> },
}

/// Pre-validated, normalized velocity field ready for zero-allocation hot-loop evaluation.
#[derive(Clone, Debug)]
pub(super) enum CompiledVelocity {
    None,
    Uniform([f64; 3]),
    PoiseuilleTube { origin: [f64; 3], axis_hat: [f64; 3], inv_r2: f64, v_max: f64 },
    Shear { origin: [f64; 3], flow_hat: [f64; 3], grad_hat: [f64; 3], shear_rate: f64 },
    Pulsatile { base: [f64; 3], amp: [f64; 3], omega: f64, phase: f64 },
    Grid3D { origin: [f64; 3], inv_spacing: [f64; 3], dims: [usize; 3], vectors: Vec<[f64; 3]> },
}

fn normalize3(v: [f64; 3], name: &str) -> Result<[f64; 3], Error> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(Kind::Usage.error(format!("{name} must be finite")));
    }
    let n = dot3(v, v).sqrt();
    if n <= 1e-18 {
        return Err(Kind::Usage.error(format!("{name} must be non-zero")));
    }
    Ok(scale3(v, 1.0 / n))
}

impl CompiledVelocity {
    pub(super) fn compile(
        field: Option<&VelocityField>,
        fallback_uniform: [f64; 3],
    ) -> Result<Self, Error> {
        if !fallback_uniform.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("velocity_m_s must be finite"));
        }
        match field {
            None | Some(VelocityField::None) => {
                if fallback_uniform == [0.0; 3] {
                    Ok(Self::None)
                } else {
                    Ok(Self::Uniform(fallback_uniform))
                }
            }
            Some(VelocityField::Uniform { velocity_m_s }) => {
                if !velocity_m_s.iter().all(|v| v.is_finite()) {
                    return Err(Kind::Usage.error("Uniform velocity_m_s must be finite"));
                }
                if *velocity_m_s == [0.0; 3] {
                    Ok(Self::None)
                } else {
                    Ok(Self::Uniform(*velocity_m_s))
                }
            }
            Some(VelocityField::PoiseuilleTube { origin_m, axis, radius_m, v_max_m_s }) => {
                if !origin_m.iter().all(|v| v.is_finite())
                    || !radius_m.is_finite()
                    || *radius_m <= 0.0
                    || !v_max_m_s.is_finite()
                {
                    return Err(Kind::Usage.error("invalid PoiseuilleTube parameters"));
                }
                let axis_hat = normalize3(*axis, "PoiseuilleTube axis")?;
                Ok(Self::PoiseuilleTube {
                    origin: *origin_m,
                    axis_hat,
                    inv_r2: 1.0 / (radius_m * radius_m),
                    v_max: *v_max_m_s,
                })
            }
            Some(VelocityField::Shear { origin_m, flow_dir, grad_dir, shear_rate_s }) => {
                if !origin_m.iter().all(|v| v.is_finite()) || !shear_rate_s.is_finite() {
                    return Err(Kind::Usage.error("invalid Shear velocity parameters"));
                }
                Ok(Self::Shear {
                    origin: *origin_m,
                    flow_hat: normalize3(*flow_dir, "Shear flow_dir")?,
                    grad_hat: normalize3(*grad_dir, "Shear grad_dir")?,
                    shear_rate: *shear_rate_s,
                })
            }
            Some(VelocityField::Pulsatile { base_m_s, amp_m_s, freq_hz, phase_rad }) => {
                if !base_m_s.iter().all(|v| v.is_finite())
                    || !amp_m_s.iter().all(|v| v.is_finite())
                    || !freq_hz.is_finite()
                    || *freq_hz < 0.0
                    || !phase_rad.is_finite()
                {
                    return Err(Kind::Usage.error("invalid Pulsatile velocity parameters"));
                }
                Ok(Self::Pulsatile {
                    base: *base_m_s,
                    amp: *amp_m_s,
                    omega: TAU * freq_hz,
                    phase: *phase_rad,
                })
            }
            Some(VelocityField::Grid3D { origin_m, spacing_m, dims, vectors_m_s }) => {
                let n = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
                if dims.contains(&0)
                    || n != vectors_m_s.len()
                    || !origin_m.iter().all(|v| v.is_finite())
                    || !spacing_m.iter().all(|&v| v.is_finite() && v > 0.0)
                    || !vectors_m_s.iter().all(|v| v.iter().all(|c| c.is_finite()))
                {
                    return Err(Kind::Usage.error("invalid Grid3D velocity field"));
                }
                Ok(Self::Grid3D {
                    origin: *origin_m,
                    inv_spacing: [1.0 / spacing_m[0], 1.0 / spacing_m[1], 1.0 / spacing_m[2]],
                    dims: *dims,
                    vectors: vectors_m_s.clone(),
                })
            }
        }
    }

    #[inline]
    pub(super) fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Evaluate velocity vector `v(pos, t_s)` in m/s (zero allocations).
    #[inline]
    pub(super) fn eval(&self, pos: [f64; 3], t_s: f64) -> [f64; 3] {
        match self {
            Self::None => [0.0; 3],
            Self::Uniform(v) => *v,
            Self::PoiseuilleTube { origin, axis_hat, inv_r2, v_max } => {
                let rel = sub3(pos, *origin);
                let axial = dot3(rel, *axis_hat);
                let perp = sub3(rel, scale3(*axis_hat, axial));
                let r2_norm = dot3(perp, perp) * inv_r2;
                if r2_norm >= 1.0 { [0.0; 3] } else { scale3(*axis_hat, v_max * (1.0 - r2_norm)) }
            }
            Self::Shear { origin, flow_hat, grad_hat, shear_rate } => {
                let rel = sub3(pos, *origin);
                scale3(*flow_hat, shear_rate * dot3(rel, *grad_hat))
            }
            Self::Pulsatile { base, amp, omega, phase } => {
                let s = (omega * t_s + phase).sin();
                [base[0] + amp[0] * s, base[1] + amp[1] * s, base[2] + amp[2] * s]
            }
            Self::Grid3D { origin, inv_spacing, dims, vectors } => {
                let [nx, ny, nz] = *dims;
                let gx = ((pos[0] - origin[0]) * inv_spacing[0]).clamp(0.0, (nx - 1) as f64);
                let gy = ((pos[1] - origin[1]) * inv_spacing[1]).clamp(0.0, (ny - 1) as f64);
                let gz = ((pos[2] - origin[2]) * inv_spacing[2]).clamp(0.0, (nz - 1) as f64);
                let x0 = (gx.floor() as usize).min(nx - 1);
                let y0 = (gy.floor() as usize).min(ny - 1);
                let z0 = (gz.floor() as usize).min(nz - 1);
                let x1 = (x0 + 1).min(nx - 1);
                let y1 = (y0 + 1).min(ny - 1);
                let z1 = (z0 + 1).min(nz - 1);
                let fx = gx - x0 as f64;
                let fy = gy - y0 as f64;
                let fz = gz - z0 as f64;
                let at = |x: usize, y: usize, z: usize| vectors[(z * ny + y) * nx + x];
                let mut out = [0.0; 3];
                for (dz, wz) in [(z0, 1.0 - fz), (z1, fz)] {
                    for (dy, wy) in [(y0, 1.0 - fy), (y1, fy)] {
                        let wzy = wz * wy;
                        let v0 = at(x0, dy, dz);
                        let v1 = at(x1, dy, dz);
                        let w0 = wzy * (1.0 - fx);
                        let w1 = wzy * fx;
                        out[0] += w0 * v0[0] + w1 * v1[0];
                        out[1] += w0 * v0[1] + w1 * v1[1];
                        out[2] += w0 * v0[2] + w1 * v1[2];
                    }
                }
                out
            }
        }
    }
}
