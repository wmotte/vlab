//! Spatially nonlinear gradient fields (solid spherical harmonics / polynomials)
//! and static/dynamic higher-order B0 shim fields (JEMRIS-style spatial field expansion).
//!
//! Each physical gradient coil `a in {x, y, z}` produces a longitudinal field
//! `B_a(r, t) = G_a(t) * Phi_a(r)`, where:
//!
//!   Phi_a(r) = r_a + sum_k c_{a,k} x^{px} y^{py} z^{pz}   (metres).
//!
//! The exact spatial Jacobian `L_{a,b}(r) = dPhi_a / dr_b` gives:
//! - local effective linear gradient `G_eff(r, t) = L(r)^T G(t)`,
//! - local effective diffusion b-matrix `B_eff(r) = L(r)^T B_nom L(r)` (Bammer et al. 2003,
//!   MRM 50:560-569, doi:10.1002/mrm.10545),
//! - geometric image displacement `Phi(r) - r`.

use crate::{
    GAMMA_HZ_PER_T,
    bloch::Vec3,
    error::{Error, Kind},
    girf::{b0_integral_cycles, combine_waveforms, eval_wave},
    seq::{Sequence, Waveform},
};
use serde::{Deserialize, Serialize};

const MAX_DEGREE: u8 = 8;
const MAX_TERMS_PER_LIST: usize = 1024;
const MAX_DYNAMIC_CHANNELS: usize = 128;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PolyTerm {
    pub px: u8,
    pub py: u8,
    pub pz: u8,
    /// Coefficient in m^(1 - degree) for gradient fields, or Hz / m^degree for B0 fields.
    pub coeff: f64,
}

impl PolyTerm {
    #[inline]
    pub fn eval(&self, r: Vec3) -> f64 {
        self.coeff
            * r[0].powi(i32::from(self.px))
            * r[1].powi(i32::from(self.py))
            * r[2].powi(i32::from(self.pz))
    }

    #[inline]
    pub fn grad(&self, r: Vec3) -> Vec3 {
        let gx = if self.px > 0 {
            self.coeff
                * f64::from(self.px)
                * r[0].powi(i32::from(self.px - 1))
                * r[1].powi(i32::from(self.py))
                * r[2].powi(i32::from(self.pz))
        } else {
            0.0
        };
        let gy = if self.py > 0 {
            self.coeff
                * f64::from(self.py)
                * r[0].powi(i32::from(self.px))
                * r[1].powi(i32::from(self.py - 1))
                * r[2].powi(i32::from(self.pz))
        } else {
            0.0
        };
        let gz = if self.pz > 0 {
            self.coeff
                * f64::from(self.pz)
                * r[0].powi(i32::from(self.px))
                * r[1].powi(i32::from(self.py))
                * r[2].powi(i32::from(self.pz - 1))
        } else {
            0.0
        };
        [gx, gy, gz]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicB0Channel {
    #[serde(default)]
    pub name: String,
    /// Spatial sensitivity in Hz per unit drive as a polynomial in metres.
    pub terms: Vec<PolyTerm>,
    /// Piecewise-linear drive waveform `[(time_s, drive)]` over the sequence cycle.
    pub waveform: Waveform,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NonlinearFields {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub source: String,
    /// Nonlinear deviations `Delta_Phi_a(r)` for `[x, y, z]` gradient axes (metres).
    #[serde(default)]
    pub gradient_axes: [Vec<PolyTerm>; 3],
    /// Static higher-order B0 field (Hz) as a polynomial in metres.
    #[serde(default)]
    pub static_b0_hz: Vec<PolyTerm>,
    /// Dynamic multi-coil B0 shim or higher-order eddy channels.
    #[serde(default)]
    pub dynamic_b0: Vec<DynamicB0Channel>,
}

impl NonlinearFields {
    pub fn validate(&self) -> Result<(), Error> {
        let check_term = |t: &PolyTerm| -> Result<(), Error> {
            let deg = t.px.saturating_add(t.py).saturating_add(t.pz);
            if deg > MAX_DEGREE || !t.coeff.is_finite() {
                return Err(Kind::Usage
                    .error("nonlinear field polynomial terms must be finite with degree <= 8"));
            }
            Ok(())
        };
        for terms in &self.gradient_axes {
            if terms.len() > MAX_TERMS_PER_LIST {
                return Err(Kind::Refused.error("too many nonlinear gradient polynomial terms"));
            }
            for t in terms {
                check_term(t)?;
            }
        }
        if self.static_b0_hz.len() > MAX_TERMS_PER_LIST {
            return Err(Kind::Refused.error("too many static B0 polynomial terms"));
        }
        for t in &self.static_b0_hz {
            check_term(t)?;
        }
        if self.dynamic_b0.len() > MAX_DYNAMIC_CHANNELS {
            return Err(Kind::Refused.error("too many dynamic B0 channels"));
        }
        for ch in &self.dynamic_b0 {
            if ch.terms.len() > MAX_TERMS_PER_LIST {
                return Err(Kind::Refused.error("too many polynomial terms in dynamic B0 channel"));
            }
            for t in &ch.terms {
                check_term(t)?;
            }
            if !ch.waveform.is_empty()
                && (ch.waveform.len() < 2
                    || !ch.waveform.iter().all(|(t, v)| t.is_finite() && v.is_finite())
                    || ch.waveform.windows(2).any(|w| w[1].0 < w[0].0))
            {
                return Err(Kind::Usage.error(
                    "dynamic B0 channel waveform must have >= 2 finite non-decreasing samples",
                ));
            }
        }
        Ok(())
    }

    /// True if all nonlinear gradient deviations, static B0 and dynamic B0 terms are empty.
    pub fn is_ideal(&self) -> bool {
        self.gradient_axes.iter().all(Vec::is_empty)
            && self.static_b0_hz.is_empty()
            && self.dynamic_b0.is_empty()
    }

    /// Apparent (nonlinearly mapped) gradient spatial coordinate `Phi(r)` in metres.
    #[inline]
    pub fn phi(&self, r: Vec3) -> Vec3 {
        [0, 1, 2].map(|a| r[a] + self.gradient_axes[a].iter().map(|t| t.eval(r)).sum::<f64>())
    }

    /// Geometric displacement `Phi(r) - r` in metres.
    #[inline]
    pub fn displacement(&self, r: Vec3) -> Vec3 {
        let p = self.phi(r);
        [p[0] - r[0], p[1] - r[1], p[2] - r[2]]
    }

    /// Exact spatial Jacobian `L[a][b] = dPhi_a / dr_b` (dimensionless).
    #[inline]
    pub fn jacobian(&self, r: Vec3) -> [[f64; 3]; 3] {
        let mut l = [[0.0; 3]; 3];
        for a in 0..3 {
            l[a][a] = 1.0;
            for t in &self.gradient_axes[a] {
                let g = t.grad(r);
                l[a][0] += g[0];
                l[a][1] += g[1];
                l[a][2] += g[2];
            }
        }
        l
    }

    /// Local effective gradient `G_eff = L(r)^T G` in T/m (or Hz/m if `g` is in Hz/m).
    #[inline]
    pub fn effective_gradient(&self, g: Vec3, r: Vec3) -> Vec3 {
        let l = self.jacobian(r);
        [0, 1, 2].map(|b| l[0][b] * g[0] + l[1][b] * g[1] + l[2][b] * g[2])
    }

    /// Exact local diffusion b-matrix `B_eff(r) = L(r)^T B_nom L(r)` in symmetric 6-element order
    /// `[xx, yy, zz, xy, xz, yz]` (Bammer et al. 2003).
    pub fn effective_b_matrix(&self, b_nom: [f64; 6], r: Vec3) -> [f64; 6] {
        let b = [
            [b_nom[0], b_nom[3], b_nom[4]],
            [b_nom[3], b_nom[1], b_nom[5]],
            [b_nom[4], b_nom[5], b_nom[2]],
        ];
        let l = self.jacobian(r);
        // First compute tmp = B * L
        let mut tmp = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                tmp[i][j] = b[i][0] * l[0][j] + b[i][1] * l[1][j] + b[i][2] * l[2][j];
            }
        }
        // Then out = L^T * tmp
        let entry = |i: usize, j: usize| -> f64 {
            l[0][i] * tmp[0][j] + l[1][i] * tmp[1][j] + l[2][i] * tmp[2][j]
        };
        [entry(0, 0), entry(1, 1), entry(2, 2), entry(0, 1), entry(0, 2), entry(1, 2)]
    }

    /// Static higher-order B0 frequency offset at `r` in Hz (Pulseq +B0 sign).
    #[inline]
    pub fn static_b0(&self, r: Vec3) -> f64 {
        self.static_b0_hz.iter().map(|t| t.eval(r)).sum()
    }

    /// Spatial gradient of static higher-order B0 at `r` in Hz/m.
    #[inline]
    pub fn static_b0_grad(&self, r: Vec3) -> Vec3 {
        let mut out = [0.0; 3];
        for t in &self.static_b0_hz {
            let g = t.grad(r);
            out[0] += g[0];
            out[1] += g[1];
            out[2] += g[2];
        }
        out
    }

    /// Dynamic B0 shim frequency offset at position `r` and global time `t` (Hz).
    pub fn dynamic_b0_at(&self, r: Vec3, t: f64) -> f64 {
        self.dynamic_b0
            .iter()
            .map(|ch| {
                let sens: f64 = ch.terms.iter().map(|p| p.eval(r)).sum();
                sens * eval_wave(&ch.waveform, t)
            })
            .sum()
    }

    /// Spatial gradient of dynamic B0 shim channels at position `r` and global time `t` (Hz/m).
    pub fn dynamic_b0_grad_at(&self, r: Vec3, t: f64) -> Vec3 {
        let mut out = [0.0; 3];
        for ch in &self.dynamic_b0 {
            let amp = eval_wave(&ch.waveform, t);
            if amp == 0.0 {
                continue;
            }
            for p in &ch.terms {
                let g = p.grad(r);
                out[0] += amp * g[0];
                out[1] += amp * g[1];
                out[2] += amp * g[2];
            }
        }
        out
    }

    /// Spatial sensitivities `[sens_0(r), sens_1(r), ...]` (Hz per unit drive) for all dynamic B0 channels.
    pub fn dynamic_b0_sensitivities(&self, r: Vec3) -> Vec<f64> {
        self.dynamic_b0.iter().map(|ch| ch.terms.iter().map(|p| p.eval(r)).sum()).collect()
    }

    /// Precomputes cumulative drive integrals `int_0^{times[m]} drive_c(u) du` for every dynamic B0
    /// channel in a single O(M + W) sweep when `times` is non-decreasing (fallback O(M * log W)).
    pub fn precompute_dynamic_integrals(&self, times: &[f64]) -> Vec<Vec<f64>> {
        self.dynamic_b0
            .iter()
            .map(|ch| {
                let mut out = Vec::with_capacity(times.len());
                let mut acc = 0.0;
                let mut t_prev = 0.0;
                for &t in times {
                    if t >= t_prev {
                        acc += b0_integral_cycles(&ch.waveform, t_prev, t);
                    } else {
                        acc = b0_integral_cycles(&ch.waveform, 0.0, t);
                    }
                    t_prev = t;
                    out.push(acc);
                }
                out
            })
            .collect()
    }

    /// Exact integrated phase (cycles) of static + dynamic B0 shims at `r` over global `[t0, t1]`.
    pub fn b0_integral_cycles(&self, r: Vec3, t0: f64, t1: f64) -> f64 {
        if t1 <= t0 {
            return 0.0;
        }
        let mut sum = self.static_b0(r) * (t1 - t0);
        for ch in &self.dynamic_b0 {
            let sens: f64 = ch.terms.iter().map(|p| p.eval(r)).sum();
            if sens != 0.0 {
                sum += sens * b0_integral_cycles(&ch.waveform, t0, t1);
            }
        }
        sum
    }

    /// Rewrites a Pulseq sequence for a voxel centred at `r_m` (metres from isocentre) under
    /// nonlinear gradient fields and static/dynamic higher-order B0 fields.
    ///
    /// Preserves `seq.nominal_gradients` so receiver demodulation uses nominal k-space while
    /// spins experience the exact 1st-order Taylor field `B(r_0) + grad B(r_0) . dr` across
    /// the voxel. Existing `seq.b0_offsets` are preserved and summed.
    pub fn apply_at_voxel(
        &self,
        seq: &Sequence,
        r_m: Vec3,
        include_voxel_gradient: bool,
    ) -> Result<Sequence, Error> {
        self.validate()?;
        if !r_m.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("voxel position for field model must be finite"));
        }
        if self.is_ideal() {
            return Ok(seq.clone());
        }
        let mut out = seq.clone();
        if include_voxel_gradient {
            if out.nominal_gradients.is_none() {
                out.nominal_gradients =
                    Some((seq.gradients.clone(), seq.blocks.iter().map(|b| b.gradients).collect()));
            }
            out.gradients.clear();
        }
        let phi = self.phi(r_m);
        let l = self.jacobian(r_m);
        let static_f = self.static_b0(r_m);
        let static_g = self.static_b0_grad(r_m);
        // Residual centre shift after subtracting `grad . r_0`:
        // For gradient axis a: `Phi_a(r_0) - (L_a . r_0)` (when local Jacobian is applied)
        // or `Phi_a(r_0) - r_{0,a}` (when nominal gradients stay unchanged).
        let grad_residual: Vec3 = [0, 1, 2].map(|a| {
            if include_voxel_gradient {
                phi[a] - (l[a][0] * r_m[0] + l[a][1] * r_m[1] + l[a][2] * r_m[2])
            } else {
                phi[a] - r_m[a]
            }
        });
        let static_resid = if include_voxel_gradient {
            static_f - (static_g[0] * r_m[0] + static_g[1] * r_m[1] + static_g[2] * r_m[2])
        } else {
            static_f
        };
        // Precompute dynamic B0 spatial sensitivities & gradients ONCE at `r_m`.
        let dyn_sens: Vec<f64> = self.dynamic_b0_sensitivities(r_m);
        let dyn_grads: Vec<Vec3> = if include_voxel_gradient {
            self.dynamic_b0
                .iter()
                .map(|ch| {
                    let mut g = [0.0; 3];
                    for p in &ch.terms {
                        let pg = p.grad(r_m);
                        g[0] += pg[0];
                        g[1] += pg[1];
                        g[2] += pg[2];
                    }
                    g
                })
                .collect()
        } else {
            Vec::new()
        };
        let dyn_resid_sens: Vec<f64> = if include_voxel_gradient {
            dyn_sens
                .iter()
                .zip(&dyn_grads)
                .map(|(&s, g)| s - (g[0] * r_m[0] + g[1] * r_m[1] + g[2] * r_m[2]))
                .collect()
        } else {
            dyn_sens.clone()
        };

        let mut new_b0: Vec<Option<Waveform>> = Vec::with_capacity(seq.blocks.len());
        let mut t_block = 0.0;

        for (bi, block) in seq.blocks.iter().enumerate() {
            let t_end = t_block + block.duration;
            let mut knots = vec![0.0, block.duration];
            for g in block.gradients.into_iter().flatten() {
                for &(t, _) in &seq.gradients[g] {
                    if t > 1e-12 && t < block.duration - 1e-12 {
                        knots.push(t);
                    }
                }
            }
            for ch in &self.dynamic_b0 {
                let start = ch.waveform.partition_point(|p| p.0 <= t_block + 1e-12);
                for &(tg, _) in &ch.waveform[start..] {
                    let tl = tg - t_block;
                    if tl >= block.duration - 1e-12 {
                        break;
                    }
                    knots.push(tl);
                }
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

            let sample_g = |t: f64| -> Vec3 {
                [0, 1, 2]
                    .map(|a| block.gradients[a].map_or(0.0, |i| eval_wave(&seq.gradients[i], t)))
            };

            let mut b0_wave: Waveform = Vec::with_capacity(knots.len() * 2);
            let mut g_waves: [Waveform; 3] = [Vec::new(), Vec::new(), Vec::new()];

            for w in knots.windows(2) {
                let (t0, t1) = (w[0], w[1]);
                let dt = t1 - t0;
                if dt <= 1e-15 {
                    continue;
                }
                let eps = (dt * 1e-9).min(1e-12);
                for (end_idx, (t_loc, t_probe)) in
                    [(t0, t0 + eps), (t1, t1 - eps)].into_iter().enumerate()
                {
                    let g = sample_g(t_probe);
                    let t_glob = t_block + t_probe;
                    let mut dyn_resid = 0.0;
                    let mut dyn_g = [0.0; 3];
                    for (ci, ch) in self.dynamic_b0.iter().enumerate() {
                        let amp = eval_wave(&ch.waveform, t_glob);
                        if amp != 0.0 {
                            dyn_resid += amp * dyn_resid_sens[ci];
                            if include_voxel_gradient {
                                dyn_g[0] += amp * dyn_grads[ci][0];
                                dyn_g[1] += amp * dyn_grads[ci][1];
                                dyn_g[2] += amp * dyn_grads[ci][2];
                            }
                        }
                    }
                    let freq = GAMMA_HZ_PER_T
                        * (g[0] * grad_residual[0]
                            + g[1] * grad_residual[1]
                            + g[2] * grad_residual[2])
                        + static_resid
                        + dyn_resid;
                    let same_b0 = end_idx == 0
                        && b0_wave.last().is_some_and(|&(lt, lf)| {
                            (lt - t_loc).abs() < 1e-12 && (lf - freq).abs() < 1e-12
                        });
                    if !same_b0 {
                        b0_wave.push((t_loc, freq));
                    }
                    if include_voxel_gradient {
                        let g_eff = [0, 1, 2].map(|b| {
                            l[0][b] * g[0]
                                + l[1][b] * g[1]
                                + l[2][b] * g[2]
                                + (static_g[b] + dyn_g[b]) / GAMMA_HZ_PER_T
                        });
                        for a in 0..3 {
                            let same_g = end_idx == 0
                                && g_waves[a].last().is_some_and(|&(lt, lg)| {
                                    (lt - t_loc).abs() < 1e-12 && (lg - g_eff[a]).abs() < 1e-12
                                });
                            if !same_g {
                                g_waves[a].push((t_loc, g_eff[a]));
                            }
                        }
                    }
                }
            }

            let nl_b0 = b0_wave.iter().any(|p| p.1.abs() > 1e-12).then_some(b0_wave);
            new_b0.push(combine_waveforms(seq.b0_offset(bi), nl_b0.as_ref()));

            if include_voxel_gradient {
                for a in 0..3 {
                    if g_waves[a].iter().any(|p| p.1.abs() > 1e-12) {
                        let id = out.gradients.len();
                        out.gradients.push(std::mem::take(&mut g_waves[a]));
                        out.blocks[bi].gradients[a] = Some(id);
                    } else {
                        out.blocks[bi].gradients[a] = None;
                    }
                }
            }
            t_block = t_end;
        }
        out.b0_offsets = if new_b0.iter().any(Option::is_some) { new_b0 } else { Vec::new() };
        Ok(out)
    }
}
