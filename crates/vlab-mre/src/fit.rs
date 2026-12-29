//! Joint full-field Kelvin-Voigt inversion. The measured boundary is prescribed
//! and excluded from the error. No spatial derivatives of the data are needed.
use crate::{Navier3DSpec, solve_navier_3d};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::TAU};
use vlab_primitives::complex::{cnorm2, csub};
use vlab_primitives::error::{Error, Kind};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub freq_hz: f64,
    pub wave_xyz_re_im: Vec<[[f64; 2]; 3]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitSpec {
    pub dims: [usize; 3],
    pub voxel_m: [f64; 3],
    pub density_kg_m3: f64,
    /// Fixed first Lame parameter. Infer only the shear properties.
    pub lambda_pa: f64,
    /// Region indices from zero, x fastest.
    pub labels: Vec<usize>,
    /// Storage modulus in Pa and viscosity in Pa s for each region.
    pub initial: Vec<[f64; 2]>,
    pub steps: [f64; 2],
    pub target_steps: [f64; 2],
    pub observations: Vec<Observation>,
    pub max_sweeps: usize,
    pub max_iterations: usize,
    pub solver_tol: f64,
}

#[derive(Serialize, Debug)]
pub struct Fit {
    pub storage_pa_viscosity_pa_s: Vec<[f64; 2]>,
    pub initial_relative_rms: f64,
    pub relative_rms: f64,
    pub sweeps: usize,
    /// Different sets of parameters whose waves were solved.
    pub evaluations: usize,
    pub final_steps: [f64; 2],
    pub step_target_reached: bool,
    pub calibration_status: &'static str,
}

pub fn fit_fields(s: &FitSpec) -> Result<Fit, Error> {
    let bad = |msg: &str| Kind::Usage.error(msg);
    let [nx, ny, nz] = s.dims;
    let n = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).unwrap_or(0);
    let regions = s.initial.len();
    if nx < 3
        || ny < 3
        || nz < 3
        || n == 0
        || n > crate::navier3d::MAX_NAVIER_3D_VOXELS
        || s.labels.len() != n
        || !(1..=16).contains(&regions)
        || s.labels.iter().any(|&i| i >= regions)
    {
        return Err(bad("supply a 3D volume with 1 to 16 labelled regions"));
    }
    let interior = |i: usize| {
        let p = [i % nx, (i / nx) % ny, i / (nx * ny)];
        (0..3).all(|a| p[a] > 0 && p[a] + 1 < s.dims[a])
    };
    let mut present = [false; 16];
    for (i, &r) in s.labels.iter().enumerate() {
        if interior(i) {
            present[r] = true
        }
    }
    if !present[..regions].iter().all(|&b| b)
        || s.observations.len() < 2
        || s.observations.iter().all(|o| o.freq_hz == s.observations[0].freq_hz)
        || s.observations.iter().any(|o| {
            o.wave_xyz_re_im.len() != n
                || !o.wave_xyz_re_im.iter().flatten().flatten().all(|v| v.is_finite())
        })
        || s.initial.iter().any(|[g, v]| !g.is_finite() || *g <= 0. || !v.is_finite() || *v < 0.)
        || (0..2).any(|i| {
            !(s.steps[i].is_finite() && s.steps[i] >= s.target_steps[i] && s.target_steps[i] > 0.)
        })
        || !(1..=256).contains(&s.max_sweeps)
        || s.max_iterations == 0
        || !(s.solver_tol > 0. && s.solver_tol < 1.)
    {
        return Err(bad(
            "need two distinct frequencies, populated regions, finite fields and valid search settings",
        ));
    }
    if s.observations.iter().any(|o| {
        !o.wave_xyz_re_im
            .iter()
            .enumerate()
            .any(|(i, u)| !interior(i) && u.iter().any(|&v| cnorm2(v) > 0.))
    }) {
        return Err(bad(
            "fitting requires measured, nonzero boundary excitation at every frequency",
        ));
    }
    let mut spec = Navier3DSpec {
        dims: s.dims,
        voxel_m: s.voxel_m,
        density_kg_m3: s.density_kg_m3,
        freq_hz: 0.,
        lambda_star_pa: vec![[s.lambda_pa, 0.]; n],
        mu_star_pa: vec![[0.; 2]; n],
        boundary_u_m: Vec::with_capacity(n),
        fiber_axis: vec![],
        delta_mu_star_pa: vec![],
        delta_e_star_pa: vec![],
        tol: s.solver_tol,
        max_iter: s.max_iterations,
    };
    let mut evaluations = 0;
    // A search along the axes comes back to where it was; the waves there are solved once.
    let mut known: BTreeMap<Vec<[u64; 2]>, f64> = BTreeMap::new();
    let mut cost = |params: &[[f64; 2]]| -> Result<f64, Error> {
        let place: Vec<[u64; 2]> = params.iter().map(|p| p.map(f64::to_bits)).collect();
        if let Some(&cost) = known.get(&place) {
            return Ok(cost);
        }
        evaluations += 1;
        let mut sum = 0.;
        for obs in &s.observations {
            spec.freq_hz = obs.freq_hz;
            spec.boundary_u_m.clone_from(&obs.wave_xyz_re_im);
            for (mu, &label) in spec.mu_star_pa.iter_mut().zip(&s.labels) {
                let [g, eta] = params[label];
                *mu = [g, TAU * obs.freq_hz * eta];
            }
            let pred = solve_navier_3d(&spec)?;
            if !pred.converged {
                return Err(
                    Kind::Unsettled.error("forward solve did not converge during inversion")
                );
            }
            let (mut error, mut power) = (0., 0.);
            for (i, (a, b)) in pred.u_m.iter().zip(&obs.wave_xyz_re_im).enumerate() {
                if interior(i) {
                    for c in 0..3 {
                        error += cnorm2(csub(a[c], b[c]));
                        power += cnorm2(b[c]);
                    }
                }
            }
            if power <= 0. || !power.is_finite() || !error.is_finite() {
                return Err(bad("invalid interior wave power"));
            }
            sum += error / power;
        }
        if !sum.is_finite() {
            return Err(bad("field residual overflow"));
        }
        let cost = (sum / s.observations.len() as f64).sqrt();
        known.insert(place, cost);
        Ok(cost)
    };
    let mut par = s.initial.clone();
    let initial = cost(&par)?;
    let mut best = initial;
    let mut steps = s.steps;
    let mut reached = false;
    let mut sweeps = 0;
    for _ in 0..s.max_sweeps {
        sweeps += 1;
        let old = best;
        for r in 0..regions {
            for (j, &step) in steps.iter().enumerate() {
                let x = par[r][j];
                let mut keep = x;
                for trial in [x - step, x + step] {
                    if trial < 0. || (j == 0 && trial == 0.) {
                        continue;
                    }
                    par[r][j] = trial;
                    let err = cost(&par)?;
                    if err < best {
                        best = err;
                        keep = trial
                    }
                }
                par[r][j] = keep;
            }
        }
        if old == best {
            if steps == s.target_steps {
                reached = true;
                break;
            }
            steps = [0, 1].map(|j| (steps[j] * 0.5).max(s.target_steps[j]));
        }
    }
    Ok(Fit {
        storage_pa_viscosity_pa_s: par,
        initial_relative_rms: initial,
        relative_rms: best,
        sweeps,
        evaluations,
        final_steps: steps,
        step_target_reached: reached,
        calibration_status: "not_assessed",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vlab_primitives::complex::cdiv;
    #[test]
    fn fit_recovers_two_frequency_viscoelastic_shear() {
        // Generate a travelling shear mode by the scalar three-point recurrence,
        // independently of the 3D stress and forward solvers.
        let observation = |f: f64| {
            let omega = TAU * f;
            let q = cdiv([1000. * (omega * 0.002).powi(2), 0.], [3000., omega * 0.5]);
            let mut u = vec![[1., 0.], [0.98, 0.2]];
            for k in 2..5 {
                let v = u[k - 1];
                u.push(csub(
                    [2. * v[0] - q[0] * v[0] + q[1] * v[1], 2. * v[1] - q[1] * v[0] - q[0] * v[1]],
                    u[k - 2],
                ));
            }
            Observation {
                freq_hz: f,
                wave_xyz_re_im: (0..125).map(|i| [u[i / 25], [0.; 2], [0.; 2]]).collect(),
            }
        };
        let mut s = FitSpec {
            dims: [5; 3],
            voxel_m: [0.002; 3],
            density_kg_m3: 1000.,
            lambda_pa: 6000.,
            labels: vec![0; 125],
            initial: vec![[2500., 0.25]],
            steps: [500., 0.25],
            target_steps: [250., 0.125],
            observations: vec![observation(50.), observation(70.)],
            solver_tol: 1e-10,
            max_sweeps: 6,
            max_iterations: 250,
        };
        let fit = fit_fields(&s).unwrap();
        assert!(
            fit.step_target_reached && fit.initial_relative_rms > 1e-4 && fit.relative_rms < 1e-8,
            "{fit:?}"
        );
        assert_eq!(fit.storage_pa_viscosity_pa_s, [[3000., 0.5]]);
        // Each step taken is tried backwards again: without memory the waves were solved 13 times.
        assert_eq!(fit.evaluations, 12);
        s.max_iterations = 1;
        assert_eq!(fit_fields(&s).unwrap_err().kind, Kind::Unsettled);
        s.max_iterations = 250;
        for (i, u) in s.observations[0].wave_xyz_re_im.iter_mut().enumerate() {
            if [i % 5, (i / 5) % 5, i / 25].iter().any(|&v| v == 0 || v == 4) {
                *u = [[0.; 2]; 3]
            }
        }
        assert!(fit_fields(&s).is_err());
        s.labels[1] = 7;
        assert_eq!(fit_fields(&s).unwrap_err().kind, Kind::Usage);
    }
}
