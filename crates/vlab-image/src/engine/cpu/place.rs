//! Maps read between their voxel centres, for spins that have moved.

use crate::ImagePhantom;
use vlab_primitives::bloch::Vec3;
use vlab_primitives::complex::cmul;

/// The voxels around a place and their weights, for a map between its voxel centres. Outside the
/// field of view the edge goes on.
#[derive(Clone, Copy)]
pub(in crate::engine) struct Around(pub(in crate::engine) [(usize, f64); 8]);

impl Around {
    pub(in crate::engine) fn new(phantom: &ImagePhantom, place: Vec3) -> Self {
        let dims = phantom.dims;
        let first = phantom.voxel_center_m(0, 0, 0);
        let size = phantom.voxel_size_m();
        let at: [(usize, f64); 3] = std::array::from_fn(|a| {
            let u = ((place[a] - first[a]) / size[a]).clamp(0.0, (dims[a] - 1) as f64);
            let low = (u as usize).min(dims[a].saturating_sub(2));
            (low, u - low as f64)
        });
        Self(std::array::from_fn(|corner| {
            let (mut index, mut weight) = (0, 1.0);
            for a in [2, 1, 0] {
                let up = corner >> a & 1;
                let (low, part) = at[a];
                index = index * dims[a] + (low + up).min(dims[a] - 1);
                weight *= if up == 1 { part } else { 1.0 - part };
            }
            (index, weight)
        }))
    }

    pub(in crate::engine) fn scalar(&self, map: &[f64]) -> f64 {
        self.0.iter().filter(|(_, w)| *w != 0.0).fold(0.0, |s, &(i, w)| s + w * map[i])
    }

    pub(super) fn sum(&self, map: impl Fn(usize) -> [f64; 2]) -> [f64; 2] {
        self.0.iter().filter(|(_, w)| *w != 0.0).fold([0.0; 2], |s, &(i, w)| {
            let v = map(i);
            [s[0] + w * v[0], s[1] + w * v[1]]
        })
    }
}

/// Transmit field at a place. Kept out of the loop over the events, as `receive_at`.
#[inline(never)]
pub(super) fn b1_at(phantom: &ImagePhantom, place: Vec3) -> f64 {
    Around::new(phantom, place).sum(|i| [phantom.b1_rel[i], 0.0])[0]
}

/// Field of all transmit channels together in a voxel, relative to the nominal one.
#[inline]
pub(super) fn shimmed(phantom: &ImagePhantom, weights: &[[f64; 2]], voxel: usize) -> [f64; 2] {
    weights.iter().zip(&phantom.tx_maps).fold([0.0; 2], |sum, (&w, map)| {
        let b = cmul(w, map[voxel]);
        [sum[0] + b[0], sum[1] + b[1]]
    })
}

/// The same at a place. The transmit coils stay where they are.
#[inline(never)]
pub(super) fn shim_at(phantom: &ImagePhantom, weights: &[[f64; 2]], place: Vec3) -> [f64; 2] {
    Around::new(phantom, place).sum(|i| shimmed(phantom, weights, i))
}

/// Adds the signal of a spin that has moved to `place` to every coil. The coils stay where they are.
#[inline(never)]
pub(super) fn receive_at(
    phantom: &ImagePhantom,
    place: Vec3,
    signal: [f64; 2],
    to: &mut [[f64; 2]],
) {
    let around = Around::new(phantom, place);
    for (to, cmap) in to.iter_mut().zip(&phantom.coil_maps) {
        let p = cmul(signal, around.sum(|i| cmap[i]));
        to[0] += p[0];
        to[1] += p[1];
    }
}
