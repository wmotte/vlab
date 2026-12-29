//! Sums over the walkers of the phase route, and the result that follows from them.
//!
//! The walks on the CPU and on the GPU fill the same [`Tally`], so what a sum means is decided once.

use super::{
    CompartmentSignal, CompartmentSignals, CompositeComponent, EchoSample, McResult, McSettings,
    Substrate, step::Walls, walk::Walk, walker::EchoAcc,
};
use vlab_primitives::error::{Error, Kind};

/// What one walker leaves behind.
pub(crate) struct Walked {
    /// Weight at the start, and the signal at the end.
    pub(crate) init_weight: f64,
    pub(crate) signal: [f64; 2],
    /// The signal of the same walk without gradients.
    pub(crate) signal_b0: [f64; 2],
    /// Phase from the gradients alone.
    pub(crate) phi_gradient: f64,
    pub(crate) msd: f64,
    pub(crate) region: usize,
    pub(crate) omega_sum: f64,
    pub(crate) walls: Walls,
}

#[derive(Clone, Default)]
pub(crate) struct Tally {
    w0: f64,
    signal: [f64; 2],
    /// Squares of the signal, of the weight, and the signal times the weight.
    signal2: [f64; 2],
    w2: f64,
    wz: [f64; 2],
    /// Weighted powers 1 to 4 of the phase from the gradients.
    phi: [f64; 4],
    msd: f64,
    signal_b0: [f64; 2],
    walls: Walls,
    comp_w0: [f64; 3],
    comp_signal: [[f64; 2]; 3],
    comp_omega: [f64; 3],
    pub(crate) echoes: Vec<EchoAcc>,
}

/// How far the sums can be trusted.
#[derive(Clone, Copy)]
pub(crate) struct Precision {
    /// Rounding that a signal of one may carry.
    pub(crate) slack: f64,
    /// Whether the walkers say in which compartment they ended.
    pub(crate) regions_known: bool,
}

impl Tally {
    pub(crate) fn new(n_echoes: usize) -> Self {
        Self { echoes: vec![EchoAcc::default(); n_echoes], ..Self::default() }
    }

    #[inline]
    pub(crate) fn add(&mut self, w: &Walked) {
        let (w0, [wc, ws]) = (w.init_weight, w.signal);
        self.signal_b0[0] += w.signal_b0[0];
        self.signal_b0[1] += w.signal_b0[1];
        self.w0 += w0;
        self.signal[0] += wc;
        self.signal[1] += ws;
        self.signal2[0] += wc * wc;
        self.signal2[1] += ws * ws;
        self.w2 += w0 * w0;
        self.wz[0] += w0 * wc;
        self.wz[1] += w0 * ws;
        add_powers(&mut self.phi, w.phi_gradient, w0);
        self.msd += w0 * w.msd;
        self.walls.add(&w.walls);
        let r = w.region.min(2);
        self.comp_w0[r] += w0;
        self.comp_signal[r][0] += wc;
        self.comp_signal[r][1] += ws;
        self.comp_omega[r] += w0 * w.omega_sum;
    }

    pub(crate) fn merge(&mut self, o: Self) {
        // Without `..`, so that no new sum is forgotten here.
        let Self {
            w0,
            signal,
            signal2,
            w2,
            wz,
            phi,
            msd,
            signal_b0,
            walls,
            comp_w0,
            comp_signal,
            comp_omega,
            echoes,
        } = o;
        self.w0 += w0;
        add(&mut self.signal, signal);
        add(&mut self.signal2, signal2);
        self.w2 += w2;
        add(&mut self.wz, wz);
        add(&mut self.phi, phi);
        self.msd += msd;
        add(&mut self.signal_b0, signal_b0);
        self.walls.add(&walls);
        add(&mut self.comp_w0, comp_w0);
        for (to, from) in self.comp_signal.iter_mut().zip(comp_signal) {
            add(to, from);
        }
        add(&mut self.comp_omega, comp_omega);
        for (to, from) in self.echoes.iter_mut().zip(echoes) {
            to.re += from.re;
            to.im += from.im;
            to.norm2 += from.norm2;
            add(&mut to.wz, from.wz);
            add(&mut to.comp_w0, from.comp_w0);
            add(&mut to.comp_re, from.comp_re);
            add(&mut to.comp_im, from.comp_im);
        }
    }

    pub(crate) fn finish(self, walk: &Walk<'_>, precision: Precision) -> Result<McResult, Error> {
        let settings = walk.settings;
        let steps = walk.waves.len();
        let inv_w0 = 1.0 / self.w0.max(1e-30);
        let signal = self.signal.map(|s| s * inv_w0);
        let magnitude = signal[0].hypot(signal[1]);
        let stderr =
            ratio_error(signal, self.signal2[0] + self.signal2[1], self.wz, self.w0, self.w2);
        let magnitude_b0 = self.signal_b0[0].hypot(self.signal_b0[1]) * inv_w0;
        let msd_m2 = self.msd * inv_w0;
        check_physical(signal, msd_m2, precision.slack)?;
        let mut warnings = mc_runtime_warnings(
            walk.substrate,
            &walk.waves,
            walk.dt_s,
            // The waves already hold the ratio of the nucleus to a proton.
            vlab_primitives::GAMMA,
            stderr,
            self.walls.bounce_cap_hits as f64 / (settings.walkers as f64 * steps as f64),
            shortest_t2(settings, self.comp_w0),
        );
        warnings.extend(walk.compiled.throat_warning(walk.dt_s));
        if self.w0 * self.w0 <= self.w2 {
            warnings
                .push("MC walker stderr unavailable with fewer than two positive weights".into());
        }
        Ok(McResult {
            mc_uncertainty: None,
            effective_walkers: if self.w2 > 0.0 { self.w0 * self.w0 / self.w2 } else { 0.0 },
            signal,
            magnitude,
            b_s_m2: walk.b_val,
            q_peak_per_m: walk.q_peak,
            adc_m2_s: apparent_diffusivity(magnitude, magnitude_b0, walk.b_val),
            kurtosis_app: excess_kurtosis(self.phi.map(|s| s * inv_w0)),
            msd_m2,
            walkers: settings.walkers,
            steps,
            membrane_crossings: self.walls.crossings,
            membrane_reflections: self.walls.reflections,
            apparent_exchange_time_s: precision
                .regions_known
                .then(|| self.exchange_time(walk, inv_w0))
                .flatten(),
            stderr,
            compartments: precision.regions_known.then(|| CompartmentSignals {
                intra: self.compartment(0, walk, inv_w0),
                myelin: self.compartment(1, walk, inv_w0),
                extra: self.compartment(2, walk, inv_w0),
            }),
            echoes: self.echo_samples(walk, inv_w0),
            bounce_cap_hits: self.walls.bounce_cap_hits,
            warnings,
        })
    }

    fn compartment(&self, r: usize, walk: &Walk<'_>, inv_w0: f64) -> Option<CompartmentSignal> {
        let w = self.comp_w0[r];
        if w <= 0.0 {
            return None;
        }
        let total_t = walk.total_s();
        let signal = self.comp_signal[r].map(|s| s / w);
        Some(CompartmentSignal {
            signal,
            magnitude: signal[0].hypot(signal[1]),
            fraction: w * inv_w0,
            mean_freq_hz: if total_t > 0.0 {
                (self.comp_omega[r] / w) / (std::f64::consts::TAU * total_t)
            } else {
                0.0
            },
        })
    }

    fn echo_samples(&self, walk: &Walk<'_>, inv_w0: f64) -> Vec<EchoSample> {
        let sample = |(&step, e): (&usize, &EchoAcc)| {
            let signal = [e.re * inv_w0, e.im * inv_w0];
            let own = |r: usize| {
                (e.comp_w0[r] > 0.0)
                    .then(|| [e.comp_re[r] / e.comp_w0[r], e.comp_im[r] / e.comp_w0[r]])
            };
            EchoSample {
                stderr: (self.w0 * self.w0 > self.w2)
                    .then(|| ratio_error(signal, e.norm2, e.wz, self.w0, self.w2)),
                time_s: step as f64 * walk.dt_s,
                signal,
                magnitude: signal[0].hypot(signal[1]),
                intra: own(0),
                myelin: own(1),
                extra: own(2),
            }
        };
        walk.plan.echo_steps.iter().zip(&self.echoes).map(sample).collect()
    }

    /// Karger exchange time between the water inside and outside. Water in the sheaths does not
    /// take part.
    fn exchange_time(&self, walk: &Walk<'_>, inv_w0: f64) -> Option<f64> {
        let total_t = walk.total_s();
        let (f_in, f_ex) = (self.comp_w0[0] * inv_w0, self.comp_w0[2] * inv_w0);
        if self.walls.crossings == 0 || f_in <= 0.0 || f_ex <= 0.0 || total_t <= 0.0 {
            return None;
        }
        let f_sum = f_in + f_ex;
        let (p_in, p_ex) = (f_in / f_sum, f_ex / f_sum);
        let n_active = self.comp_w0[0] + self.comp_w0[2];
        let factor = walk.compiled.crossing_factor();
        Some(2.0 * p_in * p_ex * n_active * total_t * factor / self.walls.crossings as f64)
    }
}

fn add<const N: usize>(to: &mut [f64; N], from: [f64; N]) {
    for (t, f) in to.iter_mut().zip(from) {
        *t += f;
    }
}

/// Part of the steps that may end at the cap on wall bounces. The diffusion comes out too low by at
/// most about this part.
const MOST_CUT_STEPS: f64 = 1e-4;

/// The warning that goes with this standard error, if it is large.
pub fn high_error_warning(stderr: f64) -> Option<String> {
    (stderr > 0.02).then(|| {
        format!("MC statistical standard error ({stderr:.4}) exceeds 0.02; increase walkers")
    })
}

/// Shared runtime discretization and statistical precision diagnostics for MC diffusion solvers.
/// `cut_share` is the part of the steps that ended at the cap on wall bounces.
/// The narrow gaps between walls have their own check, `throat_warning`.
pub(crate) fn mc_runtime_warnings(
    substrate: &Substrate,
    waves: &[[f64; 3]],
    dt_s: f64,
    gamma_rad_s_t: f64,
    max_stderr: f64,
    cut_share: f64,
    min_t2_s: Option<f64>,
) -> Vec<String> {
    let (d_max, min_feature) = match substrate {
        Substrate::Free { diffusivity_m2_s } => (*diffusivity_m2_s, None),
        Substrate::ParallelPlates { spacing_m, diffusivity_m2_s, .. } => {
            (*diffusivity_m2_s, Some(*spacing_m))
        }
        Substrate::Sphere { radius_m, intra_diffusivity_m2_s, extra_diffusivity_m2_s, .. } => {
            (intra_diffusivity_m2_s.max(extra_diffusivity_m2_s.unwrap_or(0.0)), Some(*radius_m))
        }
        Substrate::Cylinders {
            cylinders, intra_diffusivity_m2_s, extra_diffusivity_m2_s, ..
        } => {
            let feat = cylinders.iter().map(|c| c.radius_m).fold(f64::INFINITY, f64::min);
            (
                intra_diffusivity_m2_s.max(extra_diffusivity_m2_s.unwrap_or(0.0)),
                feat.is_finite().then_some(feat),
            )
        }
        Substrate::TriangleMesh { diffusivity_m2_s, extra_diffusivity_m2_s, .. } => {
            (diffusivity_m2_s.max(extra_diffusivity_m2_s.unwrap_or(0.0)), None)
        }
        Substrate::MultiCompartmentMesh { compartments, extra_diffusivity_m2_s, .. } => {
            let d = compartments
                .iter()
                .map(|c| c.diffusivity_m2_s)
                .fold(*extra_diffusivity_m2_s, f64::max);
            (d, None)
        }
        Substrate::Composite { components, extra_diffusivity_m2_s, .. } => {
            let mut d = *extra_diffusivity_m2_s;
            let mut min_r = f64::INFINITY;
            for c in components {
                match c {
                    CompositeComponent::Sphere { radius_m, diffusivity_m2_s, .. } => {
                        d = d.max(*diffusivity_m2_s);
                        min_r = min_r.min(*radius_m);
                    }
                    CompositeComponent::Cylinder { radius_m, diffusivity_m2_s, .. } => {
                        d = d.max(*diffusivity_m2_s);
                        min_r = min_r.min(*radius_m);
                    }
                    CompositeComponent::Mesh(m) => {
                        d = d.max(m.diffusivity_m2_s);
                    }
                }
            }
            (d, min_r.is_finite().then_some(min_r))
        }
    };
    let mut warnings = Vec::new();
    let sigma = (2.0 * d_max.max(0.0) * dt_s).sqrt();
    if let Some(feat) = min_feature
        && feat > 0.0
        && sigma > 0.25 * feat
    {
        warnings.push(format!(
            "MC step length sigma={sigma:.2e} m exceeds 25% of smallest geometry feature ({feat:.2e} m); reduce dt_s"
        ));
    }
    let max_g = waves
        .iter()
        .map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
        .fold(0.0_f64, f64::max);
    let max_dphi = gamma_rad_s_t * max_g * sigma * dt_s;
    if max_dphi > 0.25 {
        warnings.push(format!(
            "MC gradient phase step ({max_dphi:.2} rad) exceeds 0.25 rad; reduce dt_s"
        ));
    }
    if let Some(t2) = min_t2_s
        && dt_s > 0.1 * t2
    {
        warnings.push(format!(
            "MC time step dt_s ({dt_s:.2e} s) exceeds 10% of shortest T2 ({t2:.2e} s); reduce dt_s"
        ));
    }
    if cut_share > MOST_CUT_STEPS {
        warnings.push(format!(
            "MC wall-bounce cap (16/step) cuts {:.2}% of the steps short; reduce dt_s",
            100.0 * cut_share
        ));
    }
    warnings.extend(high_error_warning(max_stderr));
    warnings
}

/// Refuse a signal above one or a displacement that is no number. `slack` allows for rounding.
fn check_physical([re, im]: [f64; 2], msd: f64, slack: f64) -> Result<(), Error> {
    let mag = re.hypot(im);
    if mag <= 1.0 + slack && msd.is_finite() && msd >= 0.0 {
        return Ok(());
    }
    Err(Kind::Unsettled.error(format!(
        "Monte-Carlo diffusion produced unphysical signal |S|={mag:.6} or MSD={msd:.4e}"
    )))
}

/// Shortest T2 of the compartments that hold walkers.
pub(crate) fn shortest_t2(settings: &McSettings, weights: [f64; 3]) -> Option<f64> {
    let own =
        [settings.t2_intra_s, settings.t2_myelin_s, settings.t2_extra_s.or(settings.t2_intra_s)];
    own.into_iter().zip(weights).filter(|(_, w)| *w > 0.0).filter_map(|(t2, _)| t2).reduce(f64::min)
}

/// Standard error of `sum(z) / sum(w)` over walkers with signal `z` and weight `w`.
pub(crate) fn ratio_error(s: [f64; 2], z2: f64, wz: [f64; 2], w: f64, w2: f64) -> f64 {
    let left = z2 - 2.0 * (s[0] * wz[0] + s[1] * wz[1]) + (s[0] * s[0] + s[1] * s[1]) * w2;
    // The difference of equal sums leaves some rounding.
    if left > 1e-14 * z2 { left.sqrt() / w } else { 0.0 }
}

fn apparent_diffusivity(mag: f64, mag_b0: f64, b_val: f64) -> f64 {
    if b_val > 1e-12 && mag > 1e-15 && mag_b0 > 1e-15 { -(mag / mag_b0).ln() / b_val } else { 0.0 }
}

fn add_powers(sums: &mut [f64; 4], x: f64, weight: f64) {
    let mut power = weight;
    for s in sums {
        power *= x;
        *s += power;
    }
}

/// Excess kurtosis from the first four moments about zero.
fn excess_kurtosis([m1, m2, m3, m4]: [f64; 4]) -> f64 {
    let var = m2 - m1 * m1;
    if var <= 1e-24 {
        return 0.0;
    }
    let fourth = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    fourth / (var * var) - 3.0
}
