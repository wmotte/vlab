//! Direct Bloch profiles for a column of stationary water. Unlike the pathway
//! expansion, this follows the gradient during every RF sample even on a ramp.

mod plane;

use super::*;
use vlab_primitives::mt::Map3;

const TOLERANCE: f64 = 1e-7;
const MAX_PANELS: usize = 4096;

/// Two spatial quadratures over a single voxel, in groups of simultaneous spins.
type Rule = Vec<(Lanes, Lanes)>;

/// Gauss-Legendre on [-1,1], mapped from `vlab_primitives::linalg::gauss_legendre` on `[0,1]`.
fn gauss(n: usize) -> Vec<(f64, f64)> {
    vlab_primitives::linalg::gauss_legendre(n)
        .into_iter()
        .map(|(x01, w01)| (2.0 * x01 - 1.0, 2.0 * w01))
        .collect()
}

fn rule(width: f64, panels: usize, order: usize) -> Rule {
    let nodes = gauss(order);
    let scale = 0.5 / panels as f64;
    let mut out = Vec::with_capacity(order * panels / LANES);
    for panel in 0..panels {
        let centre = (2 * panel + 1) as f64 * scale - 0.5;
        for group in nodes.as_chunks::<LANES>().0 {
            let x = Lanes(std::array::from_fn(|i| width * (centre + group[i].0 * scale)));
            let weight = Lanes(std::array::from_fn(|i| group[i].1 * scale));
            out.push((x, weight));
        }
    }
    out
}

/// One cycle from equilibrium with a single RF gradient axis and T2* equal to T2.
pub struct Profile {
    program: Program,
    axis: usize,
    demodulate: bool,
    steps: Vec<Step>,
    paths: Vec<mt::Path>,
    coarse: Rule,
    fine: Rule,
    plane: Option<plane::Plan>,
}

/// RF transformations shared by all voxel centres at one field setting.
pub struct Field<'a> {
    profile: &'a Profile,
    b1: f64,
    b0: f64,
    fixed: Vec<Option<Map3<Lanes>>>,
}

/// Signal of one voxel and maximum absolute change across its complex readouts.
pub struct Voxel {
    pub signal: Vec<(f64, f64)>,
    pub error: f64,
}

impl Profile {
    /// Relaxation times are in seconds. VoxelSize sets the averaging width,
    /// irrespective of VoxelSpan, since each voxel is requested separately.
    pub fn new(seq: &Sequence, t1: f64, t2: f64, demodulate: bool) -> Result<Self, Error> {
        if ![t1, t2].iter().all(|t| t.is_finite() && *t > 0.0) {
            return Err(Kind::Usage.error("a profile needs positive finite relaxation times"));
        }
        let used: Vec<_> =
            (0..3).filter(|&a| seq.blocks.iter().any(|b| b.gradients[a].is_some())).collect();
        let program = Program::anywhere(seq)?;
        let selective = histories::rf_axis(&program).map_err(|why| Kind::Refused.error(why))?;
        let multi = used.len() > 1;
        let axis = selective.unwrap_or_else(|| {
            if multi {
                (0..3).find(|a| !used.contains(a)).unwrap_or(2)
            } else {
                used.first().copied().unwrap_or(2)
            }
        });
        let width = program.region[axis] / program.span[axis];
        let mut area = 0.0;
        let water = vlab_primitives::tissue::Tissue::water(1., t1, t2, t2).pools;
        let mut work = program.ops.len();
        for op in &program.ops {
            match *op {
                Op::Free { moment, .. } => area += moment[axis].abs(),
                Op::Pulse { index, .. } => {
                    let p = &program.pulses[index];
                    let rf = &program.rf[p.rf];
                    if let Some(g) = &p.offset {
                        area += rf.dt * g.iter().map(|u| u[axis].abs()).sum::<f64>();
                    }
                    work = work.saturating_add(PulseSteps::moving_cost(&water, rf));
                }
                Op::Read => {}
            }
        }
        if demodulate {
            area += program.readouts.iter().map(|r| r.k[axis].abs()).fold(0., f64::max);
        }
        // No coherently added pathway can accrue more turns across the voxel.
        let panels = (area * width).ceil().max(1.0) as usize;
        if !area.is_finite()
            || !(width.is_finite() && width > 0.)
            || panels > MAX_PANELS
            || work.saturating_mul(24 * panels) > MAX_WORK
        {
            return Err(Kind::Refused.error("water profile exceeds the spatial integration budget"));
        }
        let plane = multi.then(|| plane::Plan::new(&program, axis, demodulate)).transpose()?;
        if let Some(plan) = &plane
            && work.saturating_mul(24 * panels).saturating_mul(plan.states) > MAX_WORK
        {
            return Err(Kind::Refused.error("water profile exceeds the spatial integration budget"));
        }
        let steps = program
            .ops
            .iter()
            .map(|op| water.stepper(if let Op::Free { t, .. } = op { *t } else { 0.0 }))
            .collect();
        let paths = program.rf.iter().map(|rf| PulseSteps::moving(&water, rf)).collect();
        Ok(Self {
            program,
            axis,
            demodulate,
            steps,
            paths,
            coarse: rule(width, panels, 8),
            fine: rule(width, panels, 16),
            plane,
        })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    pub fn spins(&self) -> usize {
        self.fine.len() * LANES
    }

    /// Quadrature grids, transverse phase weights and the working state.
    pub fn working_bytes(&self) -> usize {
        self.spins()
            .saturating_mul(32)
            .saturating_add(self.plane.as_ref().map_or(0, plane::Plan::bytes))
    }

    pub fn field_bytes(&self) -> usize {
        if self.plane.is_some() {
            self.program.pulses.len().saturating_mul(size_of::<Option<Map3<Lanes>>>())
        } else {
            0
        }
    }

    /// Build the nonselective transformations once per B1/B0 combination.
    pub fn field(&self, b1: f64, b0: f64) -> Result<Field<'_>, Error> {
        if !(b1.is_finite() && b1 >= 0.0 && b0.is_finite()) {
            return Err(Kind::Usage.error("expected finite fields with B1 >= 0"));
        }
        let mut fixed = Vec::new();
        if self.plane.is_some() {
            fixed.reserve_exact(self.program.pulses.len());
            for pulse in &self.program.pulses {
                fixed.push(pulse.offset.is_none().then(|| {
                    let rf = &self.program.rf[pulse.rf];
                    let mut m = self.paths[pulse.rf].map3(rf, b1, |i, _, _| {
                        let extra = pulse.b0_eddy.as_ref().map_or(0.0, |e| e[i]);
                        -b0 + pulse.carrier - extra
                    });
                    if pulse.carrier != 0.0 {
                        let (cs, cc) = (2.0 * PI * pulse.carrier * rf.duration()).sin_cos();
                        OnePool::turn_rows(&mut m, (cs, cc));
                    }
                    OnePool::spread_map(&m)
                }));
            }
        }
        Ok(Field { profile: self, b1, b0, fixed })
    }

    /// The voxel centre is in metres. The off-resonance is in Hz.
    pub fn at(&self, centre: Vec3, b1: f64, b0: f64) -> Result<Voxel, Error> {
        self.field(b1, b0)?.at(centre)
    }
}

impl Field<'_> {
    pub fn at(&self, centre: Vec3) -> Result<Voxel, Error> {
        if !centre.iter().all(|z| z.is_finite() && z.abs() <= 0.25) {
            return Err(
                Kind::Usage.error("expected a centre within 250 mm and finite fields with B1 >= 0")
            );
        }
        let p = self.profile;
        let solve = |shifted| match &p.plane {
            Some(plan) => plan.integrate(self, centre, shifted),
            None => p.average(
                centre[p.axis],
                self.b1,
                self.b0,
                if shifted { &p.fine } else { &p.coarse },
            ),
        };
        let check = solve(false);
        let signal = solve(true);
        let mut error = 0.0_f64;
        for (&(x, y), (u, v)) in signal.iter().zip(check) {
            let gap = (x - u).hypot(y - v);
            if !gap.is_finite() || gap > TOLERANCE {
                return Err(Kind::Unsettled.error(format!(
                    "water profile at {centre:?} m: spatial quadratures differ by {gap}"
                )));
            }
            error = error.max(gap);
        }
        Ok(Voxel { signal, error })
    }
}

impl Profile {
    fn average(&self, centre: f64, b1: f64, b0: f64, rule: &Rule) -> Vec<(f64, f64)> {
        let p = &self.program;
        let a = self.axis;
        let all = Lanes::splat;
        let mut sums = vec![[0.0; 3]; p.readouts.len()];
        for &(node, weight) in rule {
            // A positive gradient raises the Larmor frequency at a positive physical
            // coordinate, just as a positive B0 does in the CLI. The Bloch kernel
            // takes the opposite offset. Undo the same spatial phase at readout.
            let pos = all(centre) + node;
            let mut s = OnePool::spread_state(&OnePool::REST);
            let mut read = 0;
            for (op, step) in p.ops.iter().zip(&self.steps) {
                match *op {
                    Op::Free { t, moment, b0_phase, .. } => {
                        let angle = all(b0 * t + b0_phase) + all(moment[a]) * pos;
                        s = OnePool::relax_state(step, turn(s, angle.sin_cos_turns()));
                    }
                    Op::Pulse { index, sin, cos, rotated } => {
                        s = self.apply(s, pos, b1, b0, index, rotated.then_some((sin, cos)));
                    }
                    Op::Read => {
                        let m = if self.demodulate {
                            turn(s, (pos * all(-p.readouts[read].k[a])).sin_cos_turns())
                        } else {
                            s
                        };
                        for (sum, component) in sums[read].iter_mut().zip(m) {
                            *sum += (component * weight).0.into_iter().sum::<f64>();
                        }
                        read += 1;
                        if read == sums.len() {
                            break;
                        }
                    }
                }
            }
        }
        self.reference(sums)
    }

    fn apply(
        &self,
        mut s: [Lanes; 3],
        pos: Lanes,
        b1: f64,
        b0: f64,
        index: usize,
        rotation: Option<(f64, f64)>,
    ) -> [Lanes; 3] {
        let all = Lanes::splat;
        let pulse = &self.program.pulses[index];
        if let Some((sin, cos)) = rotation {
            s = turn(s, (all(-sin), all(cos)));
        }
        let rf = &self.program.rf[pulse.rf];
        let offset = |i: usize, _: f64, _: Option<f64>| {
            let base = all(-b0 + pulse.carrier - pulse.b0_eddy.as_ref().map_or(0.0, |e| e[i]));
            match &pulse.offset {
                Some(g) => all(-g[i][self.axis]).mul_add(pos, base),
                None => base,
            }
        };
        s = OnePool::follow(&self.paths[pulse.rf], s, rf, b1, offset);
        if pulse.carrier != 0.0 {
            let (cs, cc) = (2.0 * PI * pulse.carrier * rf.duration()).sin_cos();
            s = turn(s, (all(cs), all(cc)));
        }
        if let Some((sin, cos)) = rotation {
            s = turn(s, (all(sin), all(cos)));
        }
        s
    }

    fn reference(&self, sums: Vec<Vec3>) -> Vec<(f64, f64)> {
        let p = &self.program;
        // A single voxel contributes one unit at equilibrium, whatever the prescribed span.
        let reference = p.readouts[0].phase - p.excitation - PI / 2.0;
        sums.into_iter()
            .zip(&p.readouts)
            .map(|(m, r)| {
                let u = turn(m, (reference - r.phase).sin_cos());
                (u[0], u[1])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spatial_quadrature_is_normalized_and_exact_through_degree_twice_order_minus_one() {
        for order in [8, 16] {
            for panels in [1, 3, 7] {
                let grid = rule(2.0, panels, order);
                for power in 0..2 * order as i32 {
                    let value: f64 = grid
                        .iter()
                        .flat_map(|(x, w)| x.0.into_iter().zip(w.0))
                        .map(|(x, w)| w * x.powi(power))
                        .sum();
                    let expected = if power % 2 == 0 { 1. / (power + 1) as f64 } else { 0.0 };
                    assert!((value - expected).abs() < 2e-14);
                }
            }
        }
    }
}
