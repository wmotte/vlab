//! What every spin shares while the head moves.

use super::CpuSimCtx;
use crate::engine::compile::{CompiledSeq, Event};
use rayon::prelude::*;
use vlab_hardware::motion::{MotionModel, PhaseQuery, PhaseScratch};
use vlab_primitives::bloch::Vec3;
use vlab_primitives::linalg::dot3;
use vlab_pulseq::seq::Sequence;

/// Most numbers in these tables, over all repetitions (128 MB).
const MAX_SHARED_VALUES: usize = 1 << 24;

/// One repetition of a motion that is affine, `x(t) = A(t) x0 + b(t)`: per event the gradient phase
/// `c + k . x0`, and `A`, `b` halfway a wait where a field depends on the place (otherwise `middle`
/// is empty). One spin then costs a dot product per wait instead of an integral.
pub(super) struct SharedMotion {
    gradient: Vec<(f64, Vec3)>,
    middle: Vec<([[f64; 3]; 3], Vec3)>,
}

impl SharedMotion {
    /// One per repetition, or none when every spin has to integrate its own path. `places` tells
    /// whether the place halfway a wait matters.
    pub(super) fn per_round(
        ctx: &CpuSimCtx<'_>,
        motion: Option<&MotionModel>,
        places: bool,
    ) -> Vec<Self> {
        let CpuSimCtx { seq, tapes, rounds, .. } = *ctx;
        let Some(mot) = motion.filter(|m| m.is_affine() && ctx.settings.nonlinear.is_none()) else {
            return Vec::new();
        };
        let events: usize = tapes.iter().map(|t| t.events.len()).sum();
        let values = (events / tapes.len()).saturating_mul(rounds).saturating_mul(if places {
            16
        } else {
            4
        });
        if values > MAX_SHARED_VALUES {
            return Vec::new();
        }
        let one = |round| {
            let (which, start_s) = ctx.round(round);
            Self::new(mot, seq, &tapes[which], start_s, places)
        };
        (0..rounds).into_par_iter().map(one).collect()
    }

    fn new(
        mot: &MotionModel,
        seq: &Sequence,
        tape: &CompiledSeq,
        start_s: f64,
        places: bool,
    ) -> Self {
        let mut scratch = PhaseScratch::default();
        let mut gradient = Vec::with_capacity(tape.events.len());
        let mut middle = Vec::with_capacity(if places { tape.events.len() } else { 0 });
        for ev in &tape.events {
            let (mut phase, mut halfway) = (None, None);
            if let Event::Wait { dt, block_idx, t_block, local_a, local_b, .. } = *ev {
                phase = block_idx.and_then(|i| {
                    let query = PhaseQuery {
                        seq,
                        block: &seq.blocks[i],
                        t_block: start_s + t_block,
                        interval: (local_a, local_b),
                        x0: [0.0; 3],
                        nonlinear: None,
                    };
                    mot.affine_gradient_phase(&query, &mut scratch)
                });
                if places {
                    let from = start_s + t_block + local_a;
                    halfway = mot.affine_at(0.5 * (from + (from + dt)));
                }
            }
            gradient.push(phase.unwrap_or_default());
            if places {
                middle.push(halfway.unwrap_or_default());
            }
        }
        Self { gradient, middle }
    }

    /// Gradient phase of a spin during event `i`, in cycles.
    #[inline(always)]
    pub(super) fn gradient_cycles(&self, i: usize, x0: Vec3) -> f64 {
        let (c, k) = self.gradient[i];
        c + dot3(k, x0)
    }

    /// Where a spin is halfway event `i`.
    #[inline(always)]
    pub(super) fn place(&self, i: usize, x0: Vec3) -> Vec3 {
        let (a, b) = &self.middle[i];
        [0, 1, 2].map(|r| dot3(a[r], x0) + b[r])
    }
}
