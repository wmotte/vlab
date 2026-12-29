//! A conservative sum over missing pathways can dwarf the actual readout error.
//! For restricted water many rows differ only in their memory of past gradients.
//! Retry those runs once with more rows, always from the same initial state.

use super::*;

/// Bound the payload of one retained set on the second pass. During a step
/// there are also split paths, a destination set and temporary arrays.
pub(super) fn refined_limit(model: &VoxelModel) -> usize {
    let restricted = model.water.iter().filter(|w| w.restriction.is_some()).count();
    if restricted == 0 {
        return MAX_STATES;
    }
    let row = size_of::<Key>()
        + size_of::<Vec3>()
        + size_of::<f64>()
        + size_of::<u8>()
        + (2 * model.water.len() + model.bound.len()) * size_of::<C64>()
        + restricted * 3 * (walls::WALL_OWN + 1) * size_of::<f64>();
    ((256 << 20) / row).clamp(MAX_STATES, 4 * MAX_STATES)
}

pub(super) struct Estimate {
    pub output: Output,
    /// Omitted envelope scaled to the units of the transverse signal.
    pub missing: f64,
}

impl Estimate {
    pub fn uncertain(&self) -> bool {
        // A slice elsewhere leaves nothing at the isocentre.
        let all = self.output.total.iter().chain(self.output.places.iter().flatten());
        let peak = all.map(|v| v.0.hypot(v.1)).fold(0.0, f64::max);
        !self.missing.is_finite() || self.missing > MOST_LOST * peak
    }

    /// At a fixed cycle the difference from a second calculation plus its own
    /// residual is another upper bound by the triangle inequality. Never allow
    /// errors of opposite sign in different pools to hide each other.
    pub fn compare(&mut self, reference: &Self, m0: f64) {
        let a = &self.output;
        let b = &reference.output;
        assert_eq!(a.cycles_run, b.cycles_run);
        assert_eq!(a.total.len(), b.total.len());
        // The pools are only compared at the isocentre. For other voxels keep the first bound.
        if !self.missing.is_finite() || !reference.missing.is_finite() || !a.places.is_empty() {
            return;
        }
        let mut largest = 0.0_f64;
        for r in 0..a.total.len() {
            let mut delta = 0.0;
            for i in 0..a.compartments.len() {
                let (x, y) = a.compartments[i][r];
                let (u, v) = b.compartments[i][r];
                let dz = m0 * (a.longitudinal[i][r] - b.longitudinal[i][r]);
                delta += (x - u).hypot(y - v).hypot(dz);
            }
            for i in 0..a.bound_mz.len() {
                delta += m0 * (a.bound_mz[i][r] - b.bound_mz[i][r]).abs();
            }
            if !delta.is_finite() {
                return;
            }
            largest = largest.max(delta);
        }
        self.output.wall_reach = a.wall_reach.max(b.wall_reach);
        self.missing = self.missing.min(largest + reference.missing);
    }

    pub fn finish(mut self) -> Output {
        let uncertain = self.uncertain();
        self.output.converged = !uncertain;
        self.output.missing_envelope = self.missing;
        if uncertain {
            self.output
                .warnings
                .push("compartment state limit reached: weaker pathways were discarded");
        }
        self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    /// One excitation and `pulses` refocusing pulses, each between two equal gradients of its own.
    /// The echo survives and the other pathways do not meet: the number of them grows threefold with every pulse.
    fn many_pathways(pulses: usize) -> Sequence {
        let mut blocks = String::from("1 100 1 0 0 0 0 0\n");
        let mut traps = String::new();
        for i in 0..pulses {
            let (x, z) = (2 * i + 1, 2 * i + 2);
            for (k, event) in [format!("200 0 {x} 0 {z}"), "100 2 0 0 0".into()].iter().enumerate()
            {
                let _ = writeln!(blocks, "{} {event} 0 0", 3 * i + 2 + k);
            }
            let _ = writeln!(blocks, "{} 200 0 {x} 0 {z} 0 0", 3 * i + 4);
            let _ = writeln!(traps, "{x} {} 100 1800 100 0", 2.0e4 * 1.37_f64.powi(i as i32));
            let _ = writeln!(traps, "{z} {} 100 1800 100 0", 3.1e4 * 1.21_f64.powi(i as i32));
        }
        for i in 0..4 {
            let _ = writeln!(blocks, "{} 200 0 0 0 0 1 0", 3 * pulses + 2 + i);
        }
        // Ten seconds of recovery, so that the next cycle starts from rest.
        let _ = writeln!(blocks, "{} 1000000 0 0 0 0 0 0", 3 * pulses + 6);
        let text = format!(
            "[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\nAdcRasterTime 1e-07\n\
             BlockDurationRaster 1e-05\nGradientRasterTime 1e-05\nRadiofrequencyRasterTime 1e-05\nVoxelSize 0.001 0.001 0.001\n\n\
             [BLOCKS]\n{blocks}\n[RF]\n1 250 1 2 3 500 0 0 0 0 0 e\n2 170 1 2 3 500 0 0 0 0 1.5707963 r\n\n\
             [TRAP]\n{traps}\n[ADC]\n1 8 100000 0 0 0 0 0 0\n\n\
             [SHAPES]\n\nshape_id 1\nnum_samples 2\n1\n1\n\nshape_id 2\nnum_samples 2\n0\n0\n\n\
             shape_id 3\nnum_samples 2\n0\n100\n"
        );
        vlab_pulseq::seq::parse(&text, 7.0).unwrap()
    }

    /// Largest difference between two outputs at any readout, over the sum of the pools.
    fn apart(a: &Output, b: &Output) -> f64 {
        let pools = |r: usize| {
            let pairs = a.compartments.iter().zip(&b.compartments);
            pairs.map(|(a, b)| (a[r].0 - b[r].0).hypot(a[r].1 - b[r].1)).sum::<f64>()
        };
        (0..a.total.len()).map(pools).fold(0.0, f64::max)
    }

    /// Fewer pathways than the sequence makes: what the calculation says it lost must cover what it
    /// really lost, and a second pass with more of them must come within the limit. The reference
    /// keeps every pathway.
    #[test]
    fn what_is_dropped_is_never_more_than_reported() {
        let seq = many_pathways(5);
        let experiment = Experiment::new(&seq).unwrap();
        let mut model = super::super::tests::preset("micro_gm");
        for w in &mut model.water {
            // One offset: averaging over the T2' line is another calculation.
            w.t2star = w.t2;
        }
        for b1 in [0.5, 1.0, 1.5] {
            let p = experiment.prepare(&model, b1).unwrap();
            let set = Settings { b1, cycles: Some(1), ..Settings::default() };
            let all = p.integrate(set, MAX_STATES, false).unwrap().unwrap();
            assert_eq!(all.missing, 0.0);
            let peak = all.output.total.iter().map(|v| v.0.hypot(v.1)).fold(0.0, f64::max);
            let mut lost = 0;
            for limit in [30, 100, 300] {
                let few = p.integrate(set, limit, false).unwrap().unwrap();
                let error = apart(&few.output, &all.output);
                assert!(
                    error > 0.0 && error <= few.missing,
                    "{b1} {limit}: {error} {}",
                    few.missing
                );
                // An error over the limit is always reported, also after a second fixed pass.
                assert!(few.uncertain() || error <= MOST_LOST * peak);
                let twice = p.with_limits(set, limit, 2 * limit).unwrap();
                let error = apart(&twice, &all.output);
                assert!(error <= twice.missing_envelope);
                assert!(!twice.converged || error <= MOST_LOST * peak);
                lost += usize::from(!twice.converged);
            }
            assert!(lost > 0);
            // With room for all of them the first pass counts again, and is right.
            assert_eq!(p.at(0.0, set.cycles, false).unwrap().compartments, all.output.compartments);
            let steady = Settings { cycles: None, ..set };
            let full = p.with_limits(steady, MAX_STATES, MAX_STATES).unwrap();
            let again = p.with_limits(steady, 30, MAX_STATES).unwrap();
            assert!(again.converged && apart(&again, &full) <= MOST_LOST * peak);
        }
    }
}
