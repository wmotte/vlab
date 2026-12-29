//! Integrate both directions perpendicular to the RF selection exactly.
//!
//! At a fixed coordinate on the slice axis, the other spatial coordinates
//! only rotate transverse magnetisation during free evolution. Before each
//! RF pulse, it therefore suffices to branch at three angles. A readout can
//! be between those branches and never changes the history of the spin.

use super::*;
use vlab_primitives::mt::Map3;

use histories::{MAX_PHASES, SIN_120};

const MAX_COEFFICIENTS: usize = 1 << 20;
type State = [Lanes; 3];
type Weights = [Vec<[f64; 2]>; 2];

pub(super) struct Plan {
    pub(super) states: usize,
    branches: Vec<bool>,
    projections: Vec<Weights>,
    terms: usize,
}

fn budget() -> Error {
    Kind::Refused.error("water profile exceeds the transverse integration budget")
}

fn project(gaps: &[Vec3], q: Vec3, width: Vec3, count: usize) -> Weights {
    let components = (0..count)
        .map(|mut h| {
            let mut k = q;
            for g in gaps {
                let order = [0., 1., -1.][h % 3];
                h /= 3;
                for i in 0..3 {
                    k[i] += order * g[i];
                }
            }
            let scale = (0..3).map(|i| lattice::sinc(k[i] * width[i])).product();
            [scale, 0.]
        })
        .collect();
    histories::weights(components)
}

impl Plan {
    pub(super) fn new(p: &Program, axis: usize, demodulate: bool) -> Result<Self, Error> {
        let width = std::array::from_fn(|i| p.region[i] / p.span[i]);
        if !width.iter().all(|d| d.is_finite() && *d > 0.) {
            return Err(Kind::Refused.error("invalid voxel width"));
        }
        let mut branches = Vec::new();
        let mut projections = Vec::new();
        let mut gaps = Vec::new();
        let mut pending = [0.; 3];
        let (mut states, mut terms) = (1, 0);
        for op in &p.ops {
            match *op {
                Op::Free { moment, .. } => {
                    for i in 0..3 {
                        if i != axis {
                            pending[i] += moment[i];
                        }
                    }
                }
                Op::Pulse { .. } => {
                    // The initial state has no transverse component.
                    let branch = !branches.is_empty() && pending != [0.; 3];
                    if branch {
                        states *= 3;
                        if states > MAX_PHASES {
                            return Err(budget());
                        }
                        gaps.push(pending);
                    }
                    branches.push(branch);
                    pending = [0.; 3];
                }
                Op::Read => {
                    let k = p.readouts[projections.len()].k;
                    let mut q = pending;
                    if demodulate {
                        for i in 0..3 {
                            if i != axis {
                                q[i] -= k[i];
                            }
                        }
                    }
                    terms += states;
                    if terms > MAX_COEFFICIENTS {
                        return Err(budget());
                    }
                    projections.push(project(&gaps, q, width, states));
                    if projections.len() == p.readouts.len() {
                        break;
                    }
                }
            }
        }
        Ok(Self { states, branches, projections, terms })
    }

    pub(super) fn bytes(&self) -> usize {
        self.terms * 2 * size_of::<[f64; 2]>()
            + self.projections.len() * size_of::<Weights>()
            + self.states * size_of::<State>()
            + self.branches.len()
    }
}

fn expand(states: &mut [State], count: usize, shifted: bool) {
    let all = Lanes::splat;
    for i in 0..count {
        if shifted {
            let [x, y, z] = states[i];
            states[i] = [all(0.) - x, all(0.) - y, z];
        }
        states[i + count] = turn(states[i], (all(SIN_120), all(-0.5)));
        states[i + 2 * count] = turn(states[i], (all(-SIN_120), all(-0.5)));
    }
}

fn apply(states: &mut [State], map: &Map3<Lanes>, rotation: Option<(f64, f64)>) {
    let all = Lanes::splat;
    for s in states {
        if let Some((sin, cos)) = rotation {
            *s = turn(*s, (all(-sin), all(cos)));
        }
        *s = OnePool::apply(map, s);
        if let Some((sin, cos)) = rotation {
            *s = turn(*s, (all(sin), all(cos)));
        }
    }
}

fn sum(states: &[State], weights: &[[f64; 2]]) -> State {
    let all = Lanes::splat;
    let (mut x, mut y) = (all(0.), all(0.));
    for (state, weight) in states.iter().zip(weights) {
        let [a, b, _] = *state;
        let [re, im] = weight.map(all);
        x = im.neg_mul_add(b, re.mul_add(a, x));
        y = im.mul_add(a, re.mul_add(b, y));
    }
    [x, y, all(0.)]
}

impl Plan {
    pub(super) fn integrate(&self, field: &Field, centre: Vec3, shifted: bool) -> Vec<(f64, f64)> {
        let profile = field.profile;
        let (b1, b0) = (field.b1, field.b0);
        let p = &profile.program;
        let axis = profile.axis;
        let all = Lanes::splat;
        let mut other = centre;
        other[axis] = 0.;
        let mut sums = vec![[0.0; 3]; p.readouts.len()];
        let mut states = vec![OnePool::spread_state(&OnePool::REST); self.states];
        let rule = if shifted { &profile.fine } else { &profile.coarse };
        for &(node, weight) in rule {
            let pos = all(centre[axis]) + node;
            let (mut count, mut pulse, mut read) = (1, 0, 0);
            states[0] = OnePool::spread_state(&OnePool::REST);
            for (op, step) in p.ops.iter().zip(&profile.steps) {
                match *op {
                    Op::Free { t, moment, b0_phase, .. } => {
                        let angle =
                            all(b0 * t + b0_phase + dot(&moment, &other)) + all(moment[axis]) * pos;
                        let rotation = angle.sin_cos_turns();
                        for s in &mut states[..count] {
                            *s = OnePool::relax_state(step, turn(*s, rotation));
                        }
                    }
                    Op::Pulse { index, sin, cos, rotated } => {
                        if self.branches[pulse] {
                            expand(&mut states, count, shifted);
                            count *= 3;
                        }
                        pulse += 1;
                        if let Some(map) = &field.fixed[index] {
                            apply(&mut states[..count], map, rotated.then_some((sin, cos)));
                        } else if count > 1 {
                            // At one position all histories see the same gradient and RF.
                            let r = &p.pulses[index];
                            let rf = &p.rf[r.rf];
                            let g = r.offset.as_ref().unwrap();
                            let mut map = profile.paths[r.rf].map3(rf, b1, |i, _, _| {
                                let base =
                                    all(-b0 + r.carrier - r.b0_eddy.as_ref().map_or(0.0, |e| e[i]));
                                all(-g[i][axis]).mul_add(pos, base)
                            });
                            if r.carrier != 0.0 {
                                let (cs, cc) = (2.0 * PI * r.carrier * rf.duration()).sin_cos();
                                OnePool::turn_rows(&mut map, (all(cs), all(cc)));
                            }
                            apply(&mut states[..count], &map, rotated.then_some((sin, cos)));
                        } else {
                            states[0] = profile.apply(
                                states[0],
                                pos,
                                b1,
                                b0,
                                index,
                                rotated.then_some((sin, cos)),
                            );
                        }
                    }
                    Op::Read => {
                        let weights = &self.projections[read][shifted as usize];
                        debug_assert_eq!(weights.len(), count);
                        let mut m = sum(&states[..count], weights);
                        if profile.demodulate {
                            let k = p.readouts[read].k;
                            let angle = pos * all(-k[axis]) - all(dot(&k, &other));
                            m = turn(m, angle.sin_cos_turns());
                        }
                        for (slot, component) in sums[read].iter_mut().zip(m) {
                            *slot += (component * weight).0.into_iter().sum::<f64>();
                        }
                        read += 1;
                        if read == sums.len() {
                            break;
                        }
                    }
                }
            }
        }
        profile.reference(sums)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_grids_reproduce_all_signed_orders_with_a_residual_moment() {
        let gaps = [[3456., -208., 0.], [170., -750., 0.]];
        let q = [125.0, 40.0, 0.0];
        let width = [0.0008, 0.0006, 0.0012];
        for (shift, coefficients) in project(&gaps, q, width, 9).iter().enumerate() {
            for a in [-1., 0., 1.] {
                for b in [-1., 0., 1.] {
                    let expected: f64 = (0..2)
                        .map(|j| lattice::sinc(width[j] * (q[j] + a * gaps[0][j] + b * gaps[1][j])))
                        .product();
                    let mut z = [0., 0.];
                    for (i, [x, y]) in coefficients.iter().enumerate() {
                        let phase = |j| j as f64 / 3. + shift as f64 / 2.;
                        let (s, c) = (2. * PI * (a * phase(i % 3) + b * phase(i / 3))).sin_cos();
                        z[0] += x * c - y * s;
                        z[1] += x * s + y * c;
                    }
                    assert!((z[0] - expected).hypot(z[1]) < 2e-15);
                }
            }
        }
    }
}
