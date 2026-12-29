//! A small builder for Pulseq sequences, shared by the tests of `vlab::compartment`.
#![allow(dead_code)]

use std::collections::BTreeMap;
use vlab::{
    GAMMA_HZ_PER_T,
    pulse::{Rf, block},
    seq::{Adc, Block, RfEvent, RfUse, Sequence, Waveform},
};

pub const VOXEL: f64 = 1e-3;
pub const INSTANT: f64 = 1e-9;

pub struct Builder(pub Sequence);

impl Builder {
    pub fn new() -> Self {
        Builder(Sequence {
            version: (1, 5, 0),
            definitions: BTreeMap::from([("VoxelSize".into(), format!("{VOXEL} {VOXEL} {VOXEL}"))]),
            ..Sequence::default()
        })
    }

    pub fn block(
        mut self,
        duration: f64,
        rf: Option<usize>,
        grads: [Option<usize>; 3],
        adc: bool,
    ) -> Self {
        if adc {
            self.0.adc.push(Adc { samples: 1, dwell: 1e-9, delay: 0.0, freq: 0.0, phase: 0.0 });
        }
        let adc = adc.then(|| self.0.adc.len() - 1);
        self.0.blocks.push(Block { duration, rf, gradients: grads, adc });
        self
    }

    pub fn pulse(mut self, degrees: f64, phase: f64, use_: RfUse) -> Self {
        let mut rf = block(INSTANT, degrees);
        let b = rf.b1[0].0;
        rf.b1 = vec![(b * phase.cos(), b * phase.sin())];
        self.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq: 0.0, use_ });
        let i = self.0.rf.len() - 1;
        self.block(INSTANT, Some(i), [None; 3], false)
    }

    pub fn rf_event(mut self, rf: Rf, freq: f64, use_: RfUse) -> Self {
        let dur = rf.duration();
        self.0.rf.push(RfEvent { delay: 0.0, rf, center: None, freq, use_ });
        let i = self.0.rf.len() - 1;
        self.block(dur, Some(i), [None; 3], false)
    }

    pub fn wait(self, duration: f64) -> Self {
        self.block(duration, None, [None; 3], false)
    }

    pub fn grad_const(mut self, duration: f64, g: [f64; 3]) -> Self {
        let mut idxs = [None; 3];
        for axis in 0..3 {
            if g[axis] != 0.0 {
                self.0.gradients.push(vec![(0.0, g[axis]), (duration, g[axis])]);
                idxs[axis] = Some(self.0.gradients.len() - 1);
            }
        }
        self.block(duration, None, idxs, false)
    }

    pub fn grad_wave(mut self, duration: f64, axis: usize, wave: Waveform) -> Self {
        self.0.gradients.push(wave);
        let mut idxs = [None; 3];
        idxs[axis] = Some(self.0.gradients.len() - 1);
        self.block(duration, None, idxs, false)
    }

    pub fn spoil(self, duration: f64, cycles: f64) -> Self {
        let g = cycles / VOXEL / duration / GAMMA_HZ_PER_T;
        self.grad_const(duration, [g, 0.0, 0.0])
    }

    pub fn read(self) -> Self {
        self.block(1e-9, None, [None; 3], true)
    }

    pub fn finish(self) -> Sequence {
        self.0
    }
}

pub fn mag(v: (f64, f64)) -> f64 {
    v.0.hypot(v.1)
}
