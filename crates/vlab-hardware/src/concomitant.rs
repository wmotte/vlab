//! Concomitant (Maxwell) magnetic fields induced by linear imaging gradients.
//!
//! Reference: Bernstein et al. (1998), "Concomitant gradient terms in phase
//! contrast MR imaging: analysis and correction", MRM 39:300-308,
//! doi:10.1002/mrm.1910390218.
//!
//! For linear gradients `(G_x, G_y, G_z)` and coil symmetry parameter `alpha`
//! (`0.5` for symmetric cylindrical coils), the lowest-order concomitant field
//! along B0 is:
//!
//!   B_c(r, t) = [ (G_x z - alpha G_z x)^2 + (G_y z - (1 - alpha) G_z y)^2 ] / (2 B_0).
//!
//! Because B_c >= 0 increases the local Larmor frequency by `+gamma * B_c`,
//! its sign matches positive Pulseq/vlab B0 offsets.

use crate::{
    GAMMA_HZ_PER_T,
    bloch::Vec3,
    error::{Error, Kind},
    girf::{combine_waveforms, eval_wave},
    seq::{Block, Sequence, Waveform},
};
use serde::Serialize;

/// Concomitant-field model parameters.
#[derive(Clone, Copy, Debug)]
pub struct Concomitant {
    /// Main magnetic field B0 in tesla (e.g. 7.0 or 3.0).
    pub b0_t: f64,
    /// Coil symmetry factor alpha in [0, 1] (0.5 for symmetric cylindrical gradients).
    pub alpha: f64,
    /// Asymmetric gradient coil z-offset `[z0_x, z0_y]` in metres (Tao 2017 / Meier 2008).
    /// Zero `[0.0, 0.0]` for symmetric whole-body coils; typically ~0.10–0.18 m for asymmetric
    /// head-gradient inserts, introducing 0th-order B0 and 1st-order linear concomitant terms.
    pub z0_m: [f64; 2],
}

impl Default for Concomitant {
    fn default() -> Self {
        Self { b0_t: 7.0, alpha: 0.5, z0_m: [0.0, 0.0] }
    }
}

/// Six symmetric quadratic gradient-moment integrals `M_pq = int G_p(t) G_q(t) dt`
/// in T^2 s / m^2.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaxwellMoments {
    pub xx: f64,
    pub yy: f64,
    pub zz: f64,
    pub xy: f64,
    pub xz: f64,
    pub yz: f64,
}

impl MaxwellMoments {
    pub fn add_assign(&mut self, other: Self) {
        self.xx += other.xx;
        self.yy += other.yy;
        self.zz += other.zz;
        self.xy += other.xy;
        self.xz += other.xz;
        self.yz += other.yz;
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ConcomitantReport {
    pub b0_t: f64,
    pub alpha: f64,
    #[serde(skip_serializing_if = "is_zero_z0")]
    pub z0_m: [f64; 2],
    pub reference_radius_m: f64,
    pub reference_voxel_m: f64,
    /// Peak concomitant frequency offset on the sphere of `reference_radius_m` (Hz).
    pub peak_freq_hz: f64,
    /// Net quadratic gradient integrals over one cycle, in (mT/m)^2 ms.
    pub integrals_mt2_ms_per_m2: [f64; 6],
    /// Worst-case accumulated phase on the sphere of `reference_radius_m` over the cycle (rad).
    pub max_phase_rad: f64,
    /// Worst-case intra-voxel phase spread across `reference_voxel_m` at `reference_radius_m` (rad).
    pub max_voxel_dephasing_rad: f64,
}

/// Streaming O(N) zero-allocation exact integrator of quadratic gradient moments
/// `int G_p(t) G_q(t) dt` across one Pulseq block.
pub struct BlockMaxwell<'a> {
    waves: [Option<&'a Waveform>; 3],
    idx: [usize; 3],
    cur_t: f64,
    moments: MaxwellMoments,
}

impl<'a> BlockMaxwell<'a> {
    pub fn new(seq: &'a Sequence, block: &Block, start_t: f64, initial: MaxwellMoments) -> Self {
        let waves = [0, 1, 2].map(|a| block.gradients[a].map(|g| &seq.gradients[g]));
        let idx = [0, 1, 2].map(|a| {
            let Some(w) = waves[a] else { return 0 };
            if w.len() < 2 {
                return 0;
            }
            // Position at the first segment whose end is > start_t (or past the end).
            let pos = w.partition_point(|p| p.0 <= start_t);
            pos.saturating_sub(1)
        });
        Self { waves, idx, cur_t: start_t, moments: initial }
    }

    /// Advances the integral from `self.cur_t` to `target_t` (>= `self.cur_t`) and returns
    /// the updated cumulative moments.
    pub fn advance_to(&mut self, target_t: f64) -> MaxwellMoments {
        if target_t <= self.cur_t + 1e-15 || self.waves.iter().all(Option::is_none) {
            self.cur_t = self.cur_t.max(target_t);
            return self.moments;
        }
        let mut t0 = self.cur_t;
        while t0 < target_t - 1e-15 {
            let mut t1 = target_t;
            for a in 0..3 {
                let Some(w) = self.waves[a] else { continue };
                if w.len() < 2 {
                    continue;
                }
                let i = &mut self.idx[a];
                if t0 < w[0].0 {
                    t1 = t1.min(w[0].0);
                } else {
                    while *i + 1 < w.len() && w[*i + 1].0 <= t0 + 1e-15 {
                        *i += 1;
                    }
                    if *i + 1 < w.len() {
                        t1 = t1.min(w[*i + 1].0);
                    }
                }
            }
            if t1 <= t0 {
                break;
            }
            let dt = t1 - t0;
            if dt <= 1e-15 {
                t0 = t1;
                continue;
            }
            let mut g0 = [0.0_f64; 3];
            let mut g1 = [0.0_f64; 3];
            for a in 0..3 {
                let Some(w) = self.waves[a] else { continue };
                let i = self.idx[a];
                if w.len() < 2 || t0 < w[0].0 || i + 1 >= w.len() {
                    continue;
                }
                let (xa, ya) = w[i];
                let (xb, yb) = w[i + 1];
                if xb > xa {
                    let slope = (yb - ya) / (xb - xa);
                    g0[a] = ya + slope * (t0 - xa);
                    g1[a] = ya + slope * (t1 - xa);
                }
            }
            // Exact integral of linear product (g0_p + (g1_p - g0_p) u)(g0_q + (g1_q - g0_q) u):
            let s = dt / 6.0;
            let quad = |p: usize, q: usize| -> f64 {
                (2.0 * g0[p] * g0[q] + g0[p] * g1[q] + g1[p] * g0[q] + 2.0 * g1[p] * g1[q]) * s
            };
            self.moments.xx += quad(0, 0);
            self.moments.yy += quad(1, 1);
            self.moments.zz += quad(2, 2);
            self.moments.xy += quad(0, 1);
            self.moments.xz += quad(0, 2);
            self.moments.yz += quad(1, 2);
            t0 = t1;
        }
        self.cur_t = target_t;
        self.moments
    }
}

/// Largest eigenvalue of a symmetric 3x3 matrix, in closed form.
fn largest_eigenvalue(m: [[f64; 3]; 3]) -> f64 {
    let mean = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    let d = [m[0][0] - mean, m[1][1] - mean, m[2][2] - mean];
    let (xy, xz, yz) = (m[0][1], m[0][2], m[1][2]);
    let off = xy * xy + xz * xz + yz * yz;
    let p = ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 2.0 * off) / 6.0).sqrt();
    if p == 0.0 {
        return mean;
    }
    let [a, b, c] = d.map(|v| v / p);
    let (xy, xz, yz) = (xy / p, xz / p, yz / p);
    let det = a * (b * c - yz * yz) - xy * (xy * c - yz * xz) + xz * (xy * yz - b * xz);
    mean + 2.0 * p * ((0.5 * det).clamp(-1.0, 1.0).acos() / 3.0).cos()
}

impl Concomitant {
    /// Matrix q in Hz (or cycles) per m^2 with `r^T q r` the frequency (or phase) at `r` that
    /// belongs to these gradient products (or their integrals).
    fn quadratic_form(&self, m: &MaxwellMoments) -> [[f64; 3]; 3] {
        let (a, b) = (self.alpha, 1.0 - self.alpha);
        let s = GAMMA_HZ_PER_T / (2.0 * self.b0_t);
        let (xz, yz) = (-a * m.xz * s, -b * m.yz * s);
        [[a * a * m.zz * s, 0.0, xz], [0.0, b * b * m.zz * s, yz], [xz, yz, (m.xx + m.yy) * s]]
    }

    pub fn new(b0_t: f64, alpha: f64) -> Result<Self, Error> {
        if !b0_t.is_finite() || b0_t <= 0.0 {
            return Err(Kind::Usage.error("concomitant B0 must be positive and finite"));
        }
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(Kind::Usage.error("concomitant alpha must lie in [0, 1]"));
        }
        Ok(Self { b0_t, alpha, z0_m: [0.0, 0.0] })
    }

    /// Creates an asymmetric-coil concomitant model with z-offsets `z0_m = [z0_x, z0_y]` (m).
    pub fn asymmetric(b0_t: f64, alpha: f64, z0_m: [f64; 2]) -> Result<Self, Error> {
        let mut c = Self::new(b0_t, alpha)?;
        if !z0_m[0].is_finite() || !z0_m[1].is_finite() {
            return Err(Kind::Usage.error("concomitant z0_m must be finite"));
        }
        c.z0_m = z0_m;
        Ok(c)
    }

    /// Concomitant magnetic field `B_c(r, g)` in tesla (always >= 0), including asymmetric
    /// coil shift terms `(z - z0_x)` and `(z - z0_y)`.
    #[inline]
    pub fn field_t(&self, g: Vec3, r: Vec3) -> f64 {
        let a = self.alpha;
        let b = 1.0 - a;
        let bx = g[0] * (r[2] - self.z0_m[0]) - a * g[2] * r[0];
        let by = g[1] * (r[2] - self.z0_m[1]) - b * g[2] * r[1];
        (bx * bx + by * by) / (2.0 * self.b0_t)
    }

    /// Concomitant Larmor frequency shift `gamma * B_c(r, g)` in Hz (Pulseq +B0 sign, 1H).
    #[inline]
    pub fn freq_hz(&self, g: Vec3, r: Vec3) -> f64 {
        self.field_t(g, r) * GAMMA_HZ_PER_T
    }

    /// Spatial gradient `grad B_c(r, g)` in T/m, causing intra-voxel concomitant dephasing.
    #[inline]
    pub fn gradient_t_per_m(&self, g: Vec3, r: Vec3) -> Vec3 {
        let a = self.alpha;
        let b = 1.0 - a;
        let bx = g[0] * (r[2] - self.z0_m[0]) - a * g[2] * r[0];
        let by = g[1] * (r[2] - self.z0_m[1]) - b * g[2] * r[1];
        [
            (-a * g[2] * bx) / self.b0_t,
            (-b * g[2] * by) / self.b0_t,
            (g[0] * bx + g[1] * by) / self.b0_t,
        ]
    }

    /// Accumulated concomitant phase in cycles (`int gamma * B_c dt`) at position `r` (m)
    /// from pre-integrated quadratic gradient moments `m` (1H).
    #[inline]
    pub fn phase_cycles(&self, m: &MaxwellMoments, r: Vec3) -> f64 {
        self.phase_field_s(m, r) * GAMMA_HZ_PER_T
    }

    /// Accumulated concomitant field-time integral `int B_c dt` in T*s at position `r` (m).
    #[inline]
    pub fn phase_field_s(&self, m: &MaxwellMoments, r: Vec3) -> f64 {
        let a = self.alpha;
        let b = 1.0 - a;
        let [x, y, z] = r;
        let zx = z - self.z0_m[0];
        let zy = z - self.z0_m[1];
        (m.xx * zx * zx + m.yy * zy * zy + m.zz * (a * a * x * x + b * b * y * y)
            - 2.0 * a * m.xz * x * zx
            - 2.0 * b * m.yz * y * zy)
            / (2.0 * self.b0_t)
    }

    /// Spatial gradient of `int B_c dt` in T*s/m at position `r` (m).
    #[inline]
    pub fn phase_gradient_t_s_per_m(&self, m: &MaxwellMoments, r: Vec3) -> Vec3 {
        let a = self.alpha;
        let b = 1.0 - a;
        let [x, y, z] = r;
        let zx = z - self.z0_m[0];
        let zy = z - self.z0_m[1];
        [
            (a * a * m.zz * x - a * m.xz * zx) / self.b0_t,
            (b * b * m.zz * y - b * m.yz * zy) / self.b0_t,
            (m.xx * zx + m.yy * zy - a * m.xz * x - b * m.yz * y) / self.b0_t,
        ]
    }

    /// Exact quadratic gradient-moment integral of `G_p(t) G_q(t)` over `[a, b]` inside one
    /// Pulseq block, with zero heap allocations.
    pub fn block_moments(seq: &Sequence, block: &Block, a: f64, b: f64) -> MaxwellMoments {
        if b <= a + 1e-15 || block.gradients.iter().all(Option::is_none) {
            return MaxwellMoments::default();
        }
        let mut integ = BlockMaxwell::new(seq, block, a, MaxwellMoments::default());
        integ.advance_to(b)
    }

    /// Creates a streaming zero-allocation integrator starting at `t = 0.0` of `block`.
    pub fn block_integrator<'a>(
        seq: &'a Sequence,
        block: &Block,
        initial: MaxwellMoments,
    ) -> BlockMaxwell<'a> {
        BlockMaxwell::new(seq, block, 0.0, initial)
    }

    /// Rewrites a sequence for a voxel centred at `r_m` (metres from isocentre) so that:
    /// - `seq.b0_offsets` receives the exact time-varying concomitant frequency `gamma * B_c(r_m, t)`,
    /// - if `include_voxel_gradient` is true, `seq.gradients` also receives the local spatial
    ///   concomitant gradient `grad B_c(r_m, t)` causing intra-voxel dephasing.
    ///
    /// Existing `b0_offsets` (e.g. from a GIRF/eddy-current model) are preserved and summed.
    pub fn apply_at_voxel(
        &self,
        seq: &Sequence,
        r_m: Vec3,
        include_voxel_gradient: bool,
    ) -> Result<Sequence, Error> {
        if !r_m.iter().all(|v| v.is_finite()) {
            return Err(Kind::Usage.error("voxel position for concomitant field must be finite"));
        }
        if r_m == [0.0; 3] && self.z0_m == [0.0; 2] {
            return Ok(seq.clone());
        }
        let mut out = seq.clone();
        if include_voxel_gradient && out.nominal_gradients.is_none() {
            out.nominal_gradients =
                Some((seq.gradients.clone(), seq.blocks.iter().map(|b| b.gradients).collect()));
        }
        let mut new_b0: Vec<Option<Waveform>> = Vec::with_capacity(seq.blocks.len());

        for (bi, block) in seq.blocks.iter().enumerate() {
            if block.gradients.iter().all(Option::is_none) {
                new_b0.push(seq.b0_offset(bi).cloned());
                continue;
            }
            let mut knots = vec![0.0, block.duration];
            for g in block.gradients.into_iter().flatten() {
                for &(t, _) in &seq.gradients[g] {
                    if t > 1e-12 && t < block.duration - 1e-12 {
                        knots.push(t);
                    }
                }
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-12);

            let sample_g = |t: f64| -> Vec3 {
                [0, 1, 2].map(|axis| {
                    block.gradients[axis].map_or(0.0, |g| eval_wave(&seq.gradients[g], t))
                })
            };

            let mut b0_wave: Waveform = Vec::new();
            let mut g_waves: [Waveform; 3] = [Vec::new(), Vec::new(), Vec::new()];

            for w in knots.windows(2) {
                let (t0, t1) = (w[0], w[1]);
                let dt = t1 - t0;
                if dt <= 1e-15 {
                    continue;
                }
                let eps = (dt * 1e-9).min(1e-12);
                let g0 = sample_g(t0 + eps);
                let g1 = sample_g(t1 - eps);
                let flat = (0..3).all(|a| (g1[a] - g0[a]).abs() <= 1e-12);
                // On a ramp the field is quadratic in time. A chord lies above it, on average by
                // the field of the change in gradient over 6 sub^2; taking that off gives every
                // piece its exact integral, at most 0.3 % of the peak away from the curve.
                let sub = if flat { 1 } else { ((dt / 25e-6).ceil() as usize).clamp(8, 64) };
                let change = [0, 1, 2].map(|a| g1[a] - g0[a]);
                let excess = 1.0 / (6 * sub * sub) as f64;
                let freq_excess = self.freq_hz(change, r_m) * excess;
                let grad_excess = self.gradient_t_per_m(change, r_m).map(|v| v * excess);
                let grad_dot_r_excess =
                    (grad_excess[0] * r_m[0] + grad_excess[1] * r_m[1] + grad_excess[2] * r_m[2])
                        * GAMMA_HZ_PER_T;
                for s in 0..=sub {
                    let u = s as f64 / sub as f64;
                    let t = t0 + u * dt;
                    let g = [0, 1, 2].map(|a| g0[a] + u * (g1[a] - g0[a]));
                    // When the local concomitant gradient `grad B_c(r0)` is added to `seq.gradients`,
                    // it evaluates `grad B_c(r0) . (r0 + dr)`. Subtracting `grad B_c(r0) . r0`
                    // from `B_c(r0)` leaves exact `B_c(r0) + grad B_c(r0) . dr` across the voxel
                    // centred at `r0` (for both symmetric z0 = 0 and asymmetric z0 != 0 coils).
                    let field = self.freq_hz(g, r_m) - freq_excess;
                    let gc = if include_voxel_gradient {
                        self.gradient_t_per_m(g, r_m)
                    } else {
                        [0.0; 3]
                    };
                    let freq = if include_voxel_gradient {
                        let grad_dot_r = (gc[0] * r_m[0] + gc[1] * r_m[1] + gc[2] * r_m[2])
                            * GAMMA_HZ_PER_T
                            - grad_dot_r_excess;
                        field - grad_dot_r
                    } else {
                        field
                    };
                    let same_b0 = s == 0
                        && b0_wave.last().is_some_and(|&(lt, lf)| {
                            (lt - t).abs() < 1e-12 && (lf - freq).abs() < 1e-12
                        });
                    if !same_b0 {
                        b0_wave.push((t, freq));
                    }
                    if include_voxel_gradient {
                        for a in 0..3 {
                            let val = g[a] + gc[a] - grad_excess[a];
                            let same_g = s == 0
                                && g_waves[a].last().is_some_and(|&(lt, lg)| {
                                    (lt - t).abs() < 1e-12 && (lg - val).abs() < 1e-12
                                });
                            if !same_g {
                                g_waves[a].push((t, val));
                            }
                        }
                    }
                }
            }

            let c_b0 = b0_wave.iter().any(|p| p.1.abs() > 1e-12).then_some(b0_wave);
            new_b0.push(combine_waveforms(seq.b0_offset(bi), c_b0.as_ref()));

            if include_voxel_gradient {
                for a in 0..3 {
                    if g_waves[a].iter().any(|p| p.1.abs() > 1e-12) {
                        let id = out.gradients.len();
                        out.gradients.push(std::mem::take(&mut g_waves[a]));
                        out.blocks[bi].gradients[a] = Some(id);
                    }
                }
            }
        }
        out.b0_offsets = if new_b0.iter().any(Option::is_some) { new_b0 } else { Vec::new() };
        Ok(out)
    }

    /// Computes cycle-wide Maxwell diagnostics at a given reference radius (m) and voxel size (m),
    /// using the gyromagnetic ratio of `seq.nucleus` and including asymmetric `z0_m` shifts.
    pub fn analyze(&self, seq: &Sequence, radius_m: f64, voxel_m: f64) -> ConcomitantReport {
        let gamma = seq.nucleus.gamma_hz_per_t().unwrap_or(GAMMA_HZ_PER_T);
        let gamma_ratio = gamma / GAMMA_HZ_PER_T;
        let asym = self.z0_m[0] != 0.0 || self.z0_m[1] != 0.0;
        let mut total = MaxwellMoments::default();
        let mut peak_hz = 0.0_f64;
        for block in &seq.blocks {
            total.add_assign(Self::block_moments(seq, block, 0.0, block.duration));
            if block.gradients.iter().all(Option::is_none) {
                continue;
            }
            let mut knots = vec![0.0, block.duration];
            for g in block.gradients.into_iter().flatten() {
                for &(t, _) in &seq.gradients[g] {
                    if t > 1e-12 && t < block.duration - 1e-12 {
                        knots.push(t);
                    }
                }
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            for pair in knots.windows(2) {
                let (t0, t1) = (pair[0], pair[1]);
                let h = t1 - t0;
                if h <= 1e-15 {
                    continue;
                }
                let eps = (h * 1e-9).min(1e-12);
                for t in [t0 + eps, t1 - eps] {
                    let g = [0, 1, 2].map(|a| {
                        block.gradients[a].map_or(0.0, |i| eval_wave(&seq.gradients[i], t))
                    });
                    if !asym {
                        let products = MaxwellMoments {
                            xx: g[0] * g[0],
                            yy: g[1] * g[1],
                            zz: g[2] * g[2],
                            xy: g[0] * g[1],
                            xz: g[0] * g[2],
                            yz: g[1] * g[2],
                        };
                        peak_hz = peak_hz.max(
                            largest_eigenvalue(self.quadratic_form(&products))
                                * gamma_ratio
                                * radius_m
                                * radius_m,
                        );
                    } else {
                        for r in sphere_sample_points(radius_m) {
                            peak_hz = peak_hz.max(self.field_t(g, r) * gamma);
                        }
                    }
                }
            }
        }
        let (max_phase_rad, max_voxel_dephasing_rad) = if !asym {
            let phase = std::f64::consts::TAU
                * largest_eigenvalue(self.quadratic_form(&total))
                * gamma_ratio;
            (phase * radius_m * radius_m, 2.0 * phase * radius_m * voxel_m)
        } else {
            let mut max_p = 0.0_f64;
            let mut max_g = 0.0_f64;
            for r in sphere_sample_points(radius_m) {
                let p = std::f64::consts::TAU * gamma * self.phase_field_s(&total, r);
                let gr = self.phase_gradient_t_s_per_m(&total, r);
                let gnorm = std::f64::consts::TAU
                    * gamma
                    * (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt();
                max_p = max_p.max(p);
                max_g = max_g.max(gnorm * voxel_m);
            }
            (max_p, max_g)
        };
        // Convert T^2 s / m^2 to (mT/m)^2 ms: multiply by 1e6 * 1e3 = 1e9.
        let scale = 1e9;
        ConcomitantReport {
            b0_t: self.b0_t,
            alpha: self.alpha,
            z0_m: self.z0_m,
            reference_radius_m: radius_m,
            reference_voxel_m: voxel_m,
            peak_freq_hz: peak_hz,
            integrals_mt2_ms_per_m2: [
                total.xx * scale,
                total.yy * scale,
                total.zz * scale,
                total.xy * scale,
                total.xz * scale,
                total.yz * scale,
            ],
            max_phase_rad,
            max_voxel_dephasing_rad,
        }
    }
}

fn is_zero_z0(z0: &[f64; 2]) -> bool {
    z0[0] == 0.0 && z0[1] == 0.0
}

/// 27 deterministic sample points covering the origin and the 26 cube-projected directions
/// on the sphere of radius `radius_m` (axes, face diagonals, space diagonals).
fn sphere_sample_points(radius_m: f64) -> [Vec3; 27] {
    let mut pts = [[0.0; 3]; 27];
    let mut k = 0;
    for ix in [-1_i32, 0, 1] {
        for iy in [-1_i32, 0, 1] {
            for iz in [-1_i32, 0, 1] {
                let n = ((ix * ix + iy * iy + iz * iz) as f64).sqrt();
                pts[k] = if n > 0.0 {
                    [ix as f64 / n * radius_m, iy as f64 / n * radius_m, iz as f64 / n * radius_m]
                } else {
                    [0.0; 3]
                };
                k += 1;
            }
        }
    }
    pts
}
