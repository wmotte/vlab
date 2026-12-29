//! Diffusion along an effective gradient waveform: every walker carries a phase and a weight.

use rayon::prelude::*;
use vlab_primitives::error::{Error, Kind};

use super::{
    CHUNK, CHUNKS_PER_ROUND, GradientSchedule, MAX_WALKERS, McResult, McSettings, Substrate,
    flow::CompiledVelocity,
    geometry::{CompiledSubstrate, EventPlan, compile_substrate},
    schedule::{DiscretizedSchedule, discretize_schedule},
    tally::{Precision, Tally, Walked},
    walk_metal,
    walker::{Rng, WalkOut, run_walker},
};

/// One simulation, ready to run.
pub(crate) struct Walk<'a> {
    pub(crate) substrate: &'a Substrate,
    pub(crate) settings: &'a McSettings,
    /// Effective gradient in T/m during each step, times the ratio of the nucleus to a proton.
    pub(crate) waves: Vec<[f64; 3]>,
    pub(crate) dt_s: f64,
    pub(crate) b_val: f64,
    pub(crate) q_peak: f64,
    pub(crate) plan: EventPlan,
    pub(crate) compiled: CompiledSubstrate,
    pub(crate) vel: CompiledVelocity,
}

/// Run a 3D microstructural Monte-Carlo diffusion simulation.
pub fn simulate(
    substrate: &Substrate,
    schedule: &GradientSchedule,
    settings: McSettings,
) -> Result<McResult, Error> {
    let (mut first, report) = crate::uncertainty::repeat(
        &settings,
        |settings| {
            let walk = Walk::prepare(substrate, schedule, settings)?;
            let (tally, precision) =
                if settings.use_metal { walk_metal::run(&walk)? } else { walk.run_cpu()? };
            tally.finish(&walk, precision)
        },
        |step, stats: &mut crate::uncertainty::Diffusion, value| {
            step.complex(&mut stats.signal, value.signal)?;
            step.series(&mut stats.echoes, value.echoes.iter(), |out, e| {
                step.complex(out, e.signal)
            })?;
            step.scalar(&mut stats.adc_m2_s, value.adc_m2_s)?;
            step.scalar(&mut stats.msd_m2, value.msd_m2)?;
            step.scalar(&mut stats.kurtosis_app, value.kurtosis_app)
        },
        |r| &mut r.warnings,
    )?;
    first.mc_uncertainty = report;
    Ok(first)
}

impl<'a> Walk<'a> {
    fn prepare(
        substrate: &'a Substrate,
        schedule: &GradientSchedule,
        settings: &'a McSettings,
    ) -> Result<Self, Error> {
        if settings.walkers == 0 || settings.walkers > MAX_WALKERS {
            return Err(Kind::Usage.error(format!("walkers must be in 1..={MAX_WALKERS}")));
        }
        let vel =
            CompiledVelocity::compile(settings.velocity_field.as_ref(), settings.velocity_m_s)?;
        if settings.use_metal && !vlab_metal::is_available() {
            return Err(Kind::Refused
                .error("build vlab with `--features metal` on macOS for Metal GPU Monte-Carlo"));
        }
        let gamma_ratio = settings.nucleus.relative_to_h1()?;
        let DiscretizedSchedule { dt_s, waves, b_val, q_peak } =
            discretize_schedule(schedule, settings.dt_s, gamma_ratio)?;
        let plan = EventPlan::build(waves.len(), dt_s, settings)?;
        let compiled = compile_substrate(substrate, &waves, dt_s, settings)?;
        Ok(Self { substrate, settings, waves, dt_s, b_val, q_peak, plan, compiled, vel })
    }

    pub(crate) fn total_s(&self) -> f64 {
        self.waves.len() as f64 * self.dt_s
    }

    fn run_cpu(&self) -> Result<(Tally, Precision), Error> {
        let n_chunks = self.settings.walkers.div_ceil(CHUNK);
        let mut total = Tally::new(self.plan.echo_steps.len());
        // Added up in the order of the chunks: the sum does not depend on the number of threads.
        for first in (0..n_chunks).step_by(CHUNKS_PER_ROUND) {
            let last = (first + CHUNKS_PER_ROUND).min(n_chunks);
            let round = (first..last)
                .into_par_iter()
                .map(|chunk| self.walk_chunk(chunk))
                .collect::<Result<Vec<_>, Error>>()?;
            round.into_iter().for_each(|t| total.merge(t));
        }
        Ok((total, Precision { slack: 1e-6, regions_known: true }))
    }

    fn walk_chunk(&self, chunk: usize) -> Result<Tally, Error> {
        let start = chunk * CHUNK;
        let end = (start + CHUNK).min(self.settings.walkers);
        let mut tally = Tally::new(self.plan.echo_steps.len());
        for id in start..end {
            let mut rng = Rng::for_walker(self.settings.seed, id);
            let WalkOut { phi, phi_b0, weight, init_weight, region, omega_sum, msd, walls } =
                run_walker(
                    &self.compiled,
                    &self.waves,
                    self.dt_s,
                    &self.vel,
                    self.settings.wall_dynamics,
                    &self.plan,
                    &mut tally.echoes,
                    &mut rng,
                )?;
            let (s, c) = phi.sin_cos();
            let (s0, c0) = phi_b0.sin_cos();
            tally.add(&Walked {
                init_weight,
                signal: [weight * c, weight * s],
                signal_b0: [weight * c0, weight * s0],
                phi_gradient: phi - phi_b0,
                msd,
                region: region as usize,
                omega_sum,
                walls,
            });
        }
        Ok(tally)
    }
}
