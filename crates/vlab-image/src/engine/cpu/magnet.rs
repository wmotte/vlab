//! The magnetisation of one spin, in as many pools as its tissue asks for.

use crate::{
    engine::compile::turned_z,
    multicomp::{MultiPoolPropagator, MultiPoolState, MultiPoolVoxel},
};
use std::f64::consts::TAU;
use vlab_primitives::bloch::{self, Vec3};
use vlab_primitives::mt;

/// What a wait does to the magnetisation, relaxation and exchange aside.
pub(super) struct Lapse {
    /// Turn about z in cycles.
    pub(super) turns: f64,
    /// Factor of diffusion on the transverse part.
    pub(super) xy: f64,
    /// The same on the stored longitudinal part, for stimulated echoes.
    pub(super) z: f64,
    /// The b-matrix behind `xy`, for compartments with a diffusion of their own.
    pub(super) b_xy: [f64; 6],
    /// The same behind `z`.
    pub(super) b_z: [f64; 6],
}

pub(super) enum Magnet {
    One(Vec3),
    Two(mt::State),
    Many(MultiPoolState),
}

impl Magnet {
    pub(super) fn at_rest(model: Option<&MultiPoolVoxel>, use_two_pool: bool) -> Self {
        match model {
            Some(model) => Self::Many(MultiPoolState::equilibrium(model)),
            None if use_two_pool => Self::Two(mt::REST),
            None => Self::One(bloch::EQUILIBRIUM),
        }
    }

    /// Turn every pool about z by the angle with this cosine and sine.
    #[inline(always)]
    pub(super) fn turn(&mut self, turn: [f64; 2]) {
        match self {
            Self::One(m) => *m = turned_z(*m, turn),
            Self::Two(s) => {
                s.water = turned_z(s.water, turn);
                s.bound = turned_z(s.bound, turn);
            }
            Self::Many(s) => {
                for m in &mut s.m[..s.n_pools] {
                    *m = turned_z(*m, turn);
                }
            }
        }
    }

    /// Transverse and, where it is one number, longitudinal magnetisation of the water.
    #[inline(always)]
    pub(super) fn water(&self) -> Vec3 {
        match self {
            Self::One(m) => *m,
            Self::Two(s) => s.water,
            Self::Many(s) => {
                let [x, y] = s.total_xy();
                [x, y, 0.0]
            }
        }
    }
}

/// Free precession during a wait with relaxation, for one pool.
#[inline(always)]
pub(super) fn wait_one(m: Vec3, relax: Option<(f64, f64)>, lapse: &Lapse) -> Vec3 {
    let (s, c) = (TAU * lapse.turns).sin_cos();
    let (rx, ry) = ((m[0] * c - m[1] * s) * lapse.xy, (m[0] * s + m[1] * c) * lapse.xy);
    let z = m[2] * lapse.z;
    match relax {
        Some((e1, e2)) => [rx * e2, ry * e2, z * e1 + (1.0 - e1)],
        None => [rx, ry, z],
    }
}

/// The same for water and bound protons. Without a step no time passes.
#[inline(always)]
pub(super) fn wait_two(mut state: mt::State, step: Option<&mt::Step>, lapse: &Lapse) -> mt::State {
    let Some(step) = step else {
        state.water[2] *= lapse.z;
        if lapse.turns != 0.0 || lapse.xy != 1.0 {
            let (s, c) = (TAU * lapse.turns).sin_cos();
            let (x, y) = (state.water[0], state.water[1]);
            state.water[0] = (x * c - y * s) * lapse.xy;
            state.water[1] = (x * s + y * c) * lapse.xy;
        }
        return state;
    };
    // Before the recovery: what T1 brings back carries no encoding and does not decay.
    if lapse.z != 1.0 {
        state.water[2] *= lapse.z;
    }
    let (s, c) = (TAU * lapse.turns).sin_cos();
    let mut bound = turned_z(state.bound, [c, s]);
    let (bs, bc) = step.bound_extra_turn;
    if bs != 0.0 || bc != 1.0 {
        bound = turned_z(bound, [bc, bs]);
    }
    state = step.apply(mt::State { water: turned_z(state.water, [c, s]), bound });
    if lapse.xy != 1.0 {
        state.water[0] *= lapse.xy;
        state.water[1] *= lapse.xy;
    }
    state
}

/// The same for several compartments.
#[inline(always)]
pub(super) fn wait_many(
    state: &mut MultiPoolState,
    model: &MultiPoolVoxel,
    propagator: Option<&MultiPoolPropagator>,
    lapse: &Lapse,
) {
    // Before the recovery: what T1 brings back carries no encoding and does not decay.
    if lapse.b_z.iter().any(|&b| b != 0.0) {
        let left = model.attens(lapse.b_z, lapse.z);
        for (m, left) in state.m.iter_mut().zip(left).take(state.n_pools) {
            m[2] *= left;
        }
    }
    match propagator {
        Some(p) => {
            state.apply_propagator_with_b_matrix(p, lapse.turns, lapse.b_xy, model, lapse.xy)
        }
        None => state.turn_and_diffuse(lapse.turns, lapse.b_xy, model, lapse.xy),
    }
}
