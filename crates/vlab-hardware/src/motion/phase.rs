use super::{MAX_POINTS, MotionModel, PARTS_PER_PERIOD, STEP_PROBE_S, finite3, mat_t_vec};
use crate::{
    GAMMA_HZ_PER_T,
    bloch::Vec3,
    error::{Error, Kind},
    girf::{combine_waveforms, eval_wave},
    nonlinear::NonlinearFields,
    seq::{Block, Sequence, Waveform},
};

/// Inputs to a moving-spin gradient phase integral over a local block sub-interval.
#[derive(Clone, Copy)]
pub struct PhaseQuery<'a> {
    pub seq: &'a Sequence,
    pub block: &'a Block,
    pub t_block: f64,
    pub interval: (f64, f64),
    pub x0: Vec3,
    pub nonlinear: Option<&'a NonlinearFields>,
}

/// Reusable scratch buffers for zero-allocation `gradient_phase_cycles_with_scratch`.
#[derive(Default)]
pub struct PhaseScratch {
    pub knots: Vec<f64>,
    pub motion_knots: Vec<f64>,
}

impl MotionModel {
    /// Exact 3-point Gauss-Legendre integral of `gamma * G(u) . Phi(x(t_block + u)) du` (cycles)
    /// over local interval `[a, b]` of `block`.
    pub fn gradient_phase_cycles(
        &self,
        seq: &Sequence,
        block: &Block,
        t_block: f64,
        interval: (f64, f64),
        x0: Vec3,
        nonlinear: Option<&NonlinearFields>,
    ) -> f64 {
        let mut scratch = PhaseScratch::default();
        self.gradient_phase_cycles_with_scratch(
            &PhaseQuery { seq, block, t_block, interval, x0, nonlinear },
            &mut scratch,
        )
    }

    /// Zero-allocation variant of `gradient_phase_cycles` reusing caller-owned scratch buffers.
    pub fn gradient_phase_cycles_with_scratch(
        &self,
        query: &PhaseQuery<'_>,
        scratch: &mut PhaseScratch,
    ) -> f64 {
        let PhaseQuery { t_block, x0, nonlinear, .. } = *query;
        let mut total = 0.0;
        self.each_phase_node(query, scratch, |u, weight, g| {
            let pos = self.position(x0, t_block + u);
            let mapped = nonlinear.map_or(pos, |nl| nl.phi(pos));
            total += weight * (g[0] * mapped[0] + g[1] * mapped[1] + g[2] * mapped[2]);
        });
        total * GAMMA_HZ_PER_T
    }

    /// Per-axis 3-point Gauss-Legendre integrals `[int G_x Phi_x, int G_y Phi_y, int G_z Phi_z]`
    /// in cycles over local interval `[a, b]` of `block` (reusing caller-owned scratch buffers).
    pub fn gradient_phase_axes_with_scratch(
        &self,
        query: &PhaseQuery<'_>,
        scratch: &mut PhaseScratch,
    ) -> [f64; 3] {
        let PhaseQuery { t_block, x0, nonlinear, .. } = *query;
        let mut total = [0.0; 3];
        self.each_phase_node(query, scratch, |u, weight, g| {
            let pos = self.position(x0, t_block + u);
            let mapped = nonlinear.map_or(pos, |nl| nl.phi(pos));
            total[0] += weight * g[0] * mapped[0];
            total[1] += weight * g[1] * mapped[1];
            total[2] += weight * g[2] * mapped[2];
        });
        [total[0] * GAMMA_HZ_PER_T, total[1] * GAMMA_HZ_PER_T, total[2] * GAMMA_HZ_PER_T]
    }

    /// Time-shift derivative `d/dt_block [gamma * int_a^b G(u) . Phi(x(t_block + u)) du]` in
    /// cycles/s, used by exact reverse-mode autodiff for block-duration sensitivities under motion.
    pub fn gradient_phase_time_deriv_with_scratch(
        &self,
        query: &PhaseQuery<'_>,
        scratch: &mut PhaseScratch,
    ) -> f64 {
        let PhaseQuery { t_block, x0, nonlinear, .. } = *query;
        let mut total = 0.0;
        self.each_phase_node(query, scratch, |u, weight, g| {
            let tg = t_block + u;
            let vel = self.velocity_at(x0, tg);
            let dphi = if let Some(nl) = nonlinear {
                let pos = self.position(x0, tg);
                let jac = nl.jacobian(pos);
                [
                    jac[0][0] * vel[0] + jac[0][1] * vel[1] + jac[0][2] * vel[2],
                    jac[1][0] * vel[0] + jac[1][1] * vel[1] + jac[1][2] * vel[2],
                    jac[2][0] * vel[0] + jac[2][1] * vel[1] + jac[2][2] * vel[2],
                ]
            } else {
                vel
            };
            total += weight * (g[0] * dphi[0] + g[1] * dphi[1] + g[2] * dphi[2]);
        });
        total * GAMMA_HZ_PER_T
    }

    /// The same integral for every rest position at once: `(c, k)` with a phase of `c + k . x0`
    /// cycles. `x0` of the query is not read. `None` when the phase is not affine in `x0`, for a
    /// wave field or nonlinear gradients.
    pub fn affine_gradient_phase(
        &self,
        query: &PhaseQuery<'_>,
        scratch: &mut PhaseScratch,
    ) -> Option<(f64, Vec3)> {
        if query.nonlinear.is_some() || !self.is_affine() {
            return None;
        }
        let (mut c, mut k) = (0.0, [0.0; 3]);
        self.each_phase_node(query, scratch, |u, weight, g| {
            if let Some((a, b)) = self.affine_at(query.t_block + u) {
                c += weight * (g[0] * b[0] + g[1] * b[1] + g[2] * b[2]);
                let turned = mat_t_vec(&a, g);
                for ax in 0..3 {
                    k[ax] += weight * turned[ax];
                }
            }
        });
        Some((c * GAMMA_HZ_PER_T, k.map(|v| v * GAMMA_HZ_PER_T)))
    }

    /// Calls `at(u, weight, G(u))` for every quadrature node of the interval.
    fn each_phase_node(
        &self,
        query: &PhaseQuery<'_>,
        scratch: &mut PhaseScratch,
        mut at: impl FnMut(f64, f64, Vec3),
    ) {
        let PhaseQuery { seq, block, t_block, interval: (a, b), nonlinear, .. } = *query;
        let knots = &mut scratch.knots;
        let m_knots = &mut scratch.motion_knots;
        if b <= a + 1e-15 || block.gradients.iter().all(Option::is_none) {
            return;
        }
        knots.clear();
        knots.push(a);
        knots.push(b);
        for g in block.gradients.into_iter().flatten() {
            let w = &seq.gradients[g];
            let first = w.partition_point(|p| p.0 <= a + 1e-12);
            for &(t, _) in &w[first..] {
                if t >= b - 1e-12 {
                    break;
                }
                knots.push(t);
            }
        }
        m_knots.clear();
        self.knots_in(t_block + a, t_block + b, m_knots);
        for &tg in m_knots.iter() {
            knots.push(tg - t_block);
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-12);

        // 3-point Gauss-Legendre nodes/weights on [-1, 1] (exact through polynomial degree 5).
        let gl_x = [-0.6_f64.sqrt(), 0.0, 0.6_f64.sqrt()];
        let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
        let max_sub = 1e-3; // <= 1 ms sub-step keeps slow harmonic/rigid quadrature < 1e-11
        // Eight steps per period keep a fast harmonic within 1e-6 of its amplitude.
        let per_second = 8.0 * self.highest_frequency();

        let sample_g = |t: f64| -> Vec3 {
            [0, 1, 2].map(|ax| block.gradients[ax].map_or(0.0, |i| eval_wave(&seq.gradients[i], t)))
        };

        for w in knots.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            let span = t1 - t0;
            if span <= 1e-15 {
                continue;
            }
            let n_sub = if nonlinear.is_none()
                && (matches!(self, MotionModel::Linear { .. } | MotionModel::Static)
                    || matches!(
                        self,
                        MotionModel::PoiseuilleFlow {
                            pulsatile_amp,
                            periodic_length_m: None,
                            ..
                        } if *pulsatile_amp == 0.0
                    )) {
                1
            } else {
                let slow = ((span / max_sub).ceil() as usize).clamp(1, 256);
                slow.max((span * per_second).ceil() as usize)
            };
            let h = span / n_sub as f64;
            for s in 0..n_sub {
                let u0 = t0 + s as f64 * h;
                let mid = u0 + 0.5 * h;
                for (&xi, &wi) in gl_x.iter().zip(&gl_w) {
                    let u = mid + 0.5 * h * xi;
                    at(u, wi * h, sample_g(u));
                }
            }
        }
    }

    /// Rewrites a sequence (optionally unrolled over `cycles` repetitions) with the gradients
    /// `F(t)^T G(t)`, `F = dx/dx0`, that a moving voxel feels, and a frequency offset such that a
    /// spin at rest position `r0` has exactly `gamma * G(t) . x(t)` in every RF pulse and interval.
    /// For linear, rigid and deforming motion that holds at every place, not only at `r0`.
    ///
    /// Preserves `nominal_gradients` so receiver demodulation uses nominal k-space.
    pub fn apply_to_sequence(
        &self,
        seq: &Sequence,
        r0: Vec3,
        cycles: usize,
    ) -> Result<Sequence, Error> {
        self.validate()?;
        if !finite3(r0) {
            return Err(Kind::Usage.error("voxel position for motion model must be finite"));
        }
        if cycles == 0 || cycles > 128 {
            return Err(Kind::Usage.error("motion unroll cycles must be between 1 and 128"));
        }
        // Unroll `cycles` repetitions so non-periodic motion (e.g. cardiac pulsation or
        // acceleration across multiple TRs) has exact global time on each repetition.
        let mut out = seq.clone();
        if cycles > 1 {
            out.blocks = Vec::with_capacity(seq.blocks.len() * cycles);
            out.b0_offsets = Vec::with_capacity(seq.blocks.len() * cycles);
            for _ in 0..cycles {
                out.blocks.extend(seq.blocks.iter().cloned());
                for bi in 0..seq.blocks.len() {
                    out.b0_offsets.push(seq.b0_offset(bi).cloned());
                }
            }
            if out.b0_offsets.iter().all(Option::is_none) {
                out.b0_offsets.clear();
            }
            out.block_labels = seq.block_labels.repeat(cycles);
            out.triggers = seq.triggers.repeat(cycles);
            out.soft_delays =
                std::iter::repeat_n(&seq.soft_delays, cycles).flatten().cloned().collect();
            out.rf_shims = std::iter::repeat_n(&seq.rf_shims, cycles).flatten().cloned().collect();
            out.rotations =
                std::iter::repeat_n(&seq.rotations, cycles).flatten().cloned().collect();
            if let Some((_, rows)) = &mut out.nominal_gradients {
                *rows = rows.repeat(cycles);
            }
        }
        if self.is_static() {
            return Ok(out);
        }
        if out.nominal_gradients.is_none() {
            out.nominal_gradients =
                Some((out.gradients.clone(), out.blocks.iter().map(|b| b.gradients).collect()));
        }

        let has_rot = self.has_rotation();
        let mut extra_grads: Vec<Waveform> = Vec::new();
        let is_linear = matches!(self, MotionModel::Linear { .. });
        let parts_per_s = PARTS_PER_PERIOD * self.highest_frequency();
        let mut points = 0usize;
        let mut new_b0: Vec<Option<Waveform>> = Vec::with_capacity(out.blocks.len());
        let mut t_block = 0.0;

        for (bi, block) in out.blocks.iter_mut().enumerate() {
            let t_end = t_block + block.duration;
            if block.gradients.iter().all(Option::is_none) {
                new_b0.push(out.b0_offsets.get(bi).and_then(Clone::clone));
                t_block = t_end;
                continue;
            }
            let mut knots = vec![0.0, block.duration];
            for g in block.gradients.into_iter().flatten() {
                for &(t, _) in &out.gradients[g] {
                    if t > 1e-12 && t < block.duration - 1e-12 {
                        knots.push(t);
                    }
                }
            }
            let mut m_knots = Vec::new();
            self.knots_in(t_block, t_end, &mut m_knots);
            for tg in m_knots {
                knots.push(tg - t_block);
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

            let sample_g = |t: f64| -> Vec3 {
                [0, 1, 2]
                    .map(|a| block.gradients[a].map_or(0.0, |i| eval_wave(&out.gradients[i], t)))
            };

            let mut b0_wave: Waveform = Vec::new();
            let mut g_waves: [Waveform; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut rotated_any = false;

            for w in knots.windows(2) {
                let (t0, t1) = (w[0], w[1]);
                let dt = t1 - t0;
                if dt <= 1e-15 {
                    continue;
                }
                let eps = (dt * 1e-9).min(1e-12);
                let probe = STEP_PROBE_S.min(0.25 * dt);
                let g0 = sample_g(t0 + eps);
                let g1 = sample_g(t1 - eps);
                // Linear/constant motion with linear gradient is at most cubic; smooth
                // harmonic/rigid uses finer subdivision.
                let sub = if is_linear {
                    ((dt / 500e-6).ceil() as usize).clamp(2, 32)
                } else {
                    let slow = ((dt / 250e-6).ceil() as usize).clamp(4, 64);
                    slow.max((dt * parts_per_s).ceil() as usize)
                };
                points = points.saturating_add(sub + 1);
                if points > MAX_POINTS {
                    return Err(Kind::Refused.error(format!(
                        "this motion needs more than {MAX_POINTS} points on the gradient waveforms"
                    )));
                }
                for s in 0..=sub {
                    let u = s as f64 / sub as f64;
                    let tl = t0 + u * dt;
                    // At the ends the motion on this side of the knot counts.
                    let tg = t_block
                        + if s == 0 {
                            tl + probe
                        } else if s == sub {
                            tl - probe
                        } else {
                            tl
                        };
                    let g = [0, 1, 2].map(|a| g0[a] + u * (g1[a] - g0[a]));
                    let pos = self.position(r0, tg);
                    let freq = if has_rot {
                        let rot = self.local_jacobian_at(r0, tg);
                        let g_rot = mat_t_vec(&rot, g);
                        if (0..3).any(|a| (g_rot[a] - g[a]).abs() > 1e-12) {
                            rotated_any = true;
                        }
                        for a in 0..3 {
                            let same_g = s == 0
                                && g_waves[a].last().is_some_and(|&(lt, lg)| {
                                    (lt - tl).abs() < 1e-12 && (lg - g_rot[a]).abs() < 1e-12
                                });
                            if !same_g {
                                g_waves[a].push((tl, g_rot[a]));
                            }
                        }
                        GAMMA_HZ_PER_T
                            * (g[0] * pos[0] + g[1] * pos[1] + g[2] * pos[2]
                                - (g_rot[0] * r0[0] + g_rot[1] * r0[1] + g_rot[2] * r0[2]))
                    } else {
                        GAMMA_HZ_PER_T
                            * (g[0] * (pos[0] - r0[0])
                                + g[1] * (pos[1] - r0[1])
                                + g[2] * (pos[2] - r0[2]))
                    };
                    let same_b0 = s == 0
                        && b0_wave.last().is_some_and(|&(lt, lf)| {
                            (lt - tl).abs() < 1e-12 && (lf - freq).abs() < 1e-12
                        });
                    if !same_b0 {
                        b0_wave.push((tl, freq));
                    }
                }
            }
            let m_b0 = b0_wave.iter().any(|p| p.1.abs() > 1e-12).then_some(b0_wave);
            let existing = out.b0_offsets.get(bi).and_then(Option::as_ref);
            new_b0.push(combine_waveforms(existing, m_b0.as_ref()));

            if rotated_any {
                for a in 0..3 {
                    if g_waves[a].iter().any(|p| p.1.abs() > 1e-12) {
                        let id = out.gradients.len() + extra_grads.len();
                        extra_grads.push(std::mem::take(&mut g_waves[a]));
                        block.gradients[a] = Some(id);
                    } else {
                        block.gradients[a] = None;
                    }
                }
            }
            t_block = t_end;
        }
        out.gradients.extend(extra_grads);
        out.b0_offsets = if new_b0.iter().any(Option::is_some) { new_b0 } else { Vec::new() };
        Ok(out)
    }
}
