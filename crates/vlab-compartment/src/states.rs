//! The pathways of the magnetisation, and what a free step and a pulse do to them.
//!
//! The pathways lie in flat rows, in the order of their keys. A step reads one set of rows and
//! writes the next, so no pathway asks the allocator for memory. Wherever pathways meet they are
//! added in a fixed order, so the outcome does not depend on the number of threads.

use super::{train::Piece, *};
use vlab_primitives::lanes;

mod free;
mod gather;
mod rf_apply;
#[cfg(test)]
mod tests;

pub(super) use free::{FreeEnv, FreeStep, apply_free, on_raster};
pub(super) use rf_apply::apply_rf;
use rf_apply::{add_product, copy_few, power};

/// What a row carries. After a free step a pathway usually holds only one of the two.
const HAS_F: u8 = 1;
const HAS_Z: u8 = 2;
/// Stands for a missing partner in a pulse.
const NONE: u32 = u32::MAX;

/// Every pathway can split in two in a step, or meet no partner in a pulse.
/// Reserve for the ordinary pass. A refinement can grow these vectors on demand.
const MOST_ROWS: usize = 2 * MAX_STATES;

/// Pathways that several threads take through a free step together, before the cache learns what
/// they worked out.
pub(super) const FREE_BATCH: usize = 4096;
/// Pathways that one thread takes at a time.
const SHARE: usize = 128;

#[derive(Default)]
pub(super) struct States {
    /// Numbers per row in `f`, `z` and `aux`.
    c: usize,
    n: usize,
    a: usize,
    /// A pathway below this is left out: `SMALLEST`, or `SMALLEST_AT_PLACES`.
    pub(super) faint: f64,
    pub(super) keys: Vec<Key>,
    pub(super) q: Vec<Vec3>,
    pub(super) tau_d: Vec<f64>,
    has: Vec<u8>,
    // After a free step F and Z often occupy disjoint keys. Then each row uses
    // the first buffer for its one component, with a shared zero row for reads.
    disjoint: bool,
    zeros: Vec<C64>,
    /// Transverse magnetisation per water pool; zero in a row without `HAS_F`.
    f: Vec<C64>,
    /// Stored magnetisation per pool, water first; anything in a row without `HAS_Z`. A key for
    /// which `Key::is_mirrored` holds never has any.
    z: Vec<C64>,
    /// Memory of earlier gradients for the restricted compartments, laid out by `Walls`.
    aux: Vec<f64>,
}

impl Clone for States {
    fn clone(&self) -> Self {
        let rows = self.len();
        Self {
            c: self.c,
            n: self.n,
            a: self.a,
            faint: self.faint,
            disjoint: self.disjoint,
            zeros: self.zeros.clone(),
            keys: self.keys.clone(),
            q: self.q.clone(),
            tau_d: self.tau_d.clone(),
            has: self.has.clone(),
            f: self.f[..rows * self.c].to_vec(),
            z: self.z[..rows * self.z_width()].to_vec(),
            aux: self.aux[..rows * self.a].to_vec(),
        }
    }
}

impl States {
    pub(super) fn new(model: &VoxelModel, walls: &Walls) -> Self {
        let c = model.water.len();
        // At least one, because a row of nothing cannot be shared out.
        Self::with_rows(c, model.z_len(), walls.len.max(1))
    }

    /// Room for the most rows that a step can write. Memory counts only once it is used, and
    /// growing row by row would leave a trail of buffers that are just too small.
    fn with_rows(c: usize, n: usize, a: usize) -> Self {
        Self::with_capacity(c, n, a, MOST_ROWS)
    }

    pub(super) fn with_capacity(c: usize, n: usize, a: usize, rows: usize) -> Self {
        States {
            c,
            n,
            a,
            faint: SMALLEST,
            keys: Vec::with_capacity(rows),
            q: Vec::with_capacity(rows),
            tau_d: Vec::with_capacity(rows),
            has: Vec::with_capacity(rows),
            disjoint: false,
            zeros: vec![C64::ZERO; n],
            f: Vec::with_capacity(rows * c),
            z: Vec::with_capacity(rows * n),
            aux: Vec::with_capacity(rows * a),
        }
    }

    pub(super) fn clear(&mut self) {
        self.disjoint = false;
        self.keys.clear();
        self.q.clear();
        self.tau_d.clear();
        self.has.clear();
    }

    pub(super) fn len(&self) -> usize {
        self.keys.len()
    }

    pub(super) fn f(&self, i: usize) -> &[C64] {
        if self.disjoint && !self.has_f(i) {
            return &self.zeros[..self.c];
        }
        &self.f[i * self.c..(i + 1) * self.c]
    }

    pub(super) fn z(&self, i: usize) -> &[C64] {
        if !self.has_z(i) {
            return &self.zeros;
        }
        let from = if self.disjoint { &self.f } else { &self.z };
        &from[i * self.n..(i + 1) * self.n]
    }

    pub(super) fn aux(&self, i: usize) -> &[f64] {
        &self.aux[i * self.a..(i + 1) * self.a]
    }

    pub(super) fn has_f(&self, i: usize) -> bool {
        self.has[i] & HAS_F != 0
    }

    pub(super) fn has_z(&self, i: usize) -> bool {
        self.has[i] & HAS_Z != 0
    }

    /// Adds a row behind the others; its key has to be the largest.
    pub(super) fn push(
        &mut self,
        (key, q, tau_d): (Key, Vec3, f64),
        aux: &[f64],
        f: Option<&[C64]>,
        z: Option<&[C64]>,
    ) {
        debug_assert!(self.keys.last().is_none_or(|last| *last < key));
        debug_assert!(z.is_none() || !key.is_mirrored());
        // Uniform Z always recovers at the exact origin. A nearly refocused path can
        // round to the same key and arrive first. Keep its magnetisation, but never
        // pass its residual gradient, time or wall memory on to the next cycle.
        let (q, tau_d, aux) =
            if key == Key::ZERO { ([0.0; 3], 0.0, &[][..]) } else { (q, tau_d, aux) };
        debug_assert!(!self.disjoint);
        let i = self.len();
        self.resize(i + 1);
        self.keys[i] = key;
        self.q[i] = q;
        self.tau_d[i] = tau_d;
        self.has[i] = if f.is_some() { HAS_F } else { 0 } | if z.is_some() { HAS_Z } else { 0 };
        let row = &mut self.aux[i * self.a..][..self.a];
        row.fill(0.0);
        row[..aux.len()].copy_from_slice(aux);
        for (row, value) in
            [(&mut self.f[i * self.c..][..self.c], f), (&mut self.z[i * self.n..][..self.n], z)]
        {
            if let Some(value) = value {
                row.copy_from_slice(value);
            } else {
                row.fill(C64::ZERO);
            }
        }
    }

    /// Takes over what a train of pulse parts left, see `train`: adds up the pieces with the same key
    /// and leaves out the faint ones.
    pub(super) fn replace(
        &mut self,
        mut pieces: Vec<Piece>,
        numbers: &[C64],
        scratch: &mut Scratch,
    ) {
        let (c, n, a) = (self.c, self.n, self.a);
        // Equal keys stay in the order in which they came.
        pieces.sort_unstable_by_key(|p| (p.key, p.stored, p.at));
        let next = &mut scratch.next;
        next.disjoint = false;
        next.resize(pieces.len());
        let mut to = 0;
        for same in pieces.chunk_by(|x, y| x.key == y.key) {
            let key = same[0].key;
            let (f, z) = (&mut next.f[to * c..][..c], &mut next.z[to * n..][..n]);
            f.fill(C64::ZERO);
            z.fill(C64::ZERO);
            let mut strongest = (-1.0, [0.0; 3], 0.0);
            for piece in same {
                let into = if piece.stored { &mut *z } else { &mut *f };
                let own = &numbers[piece.at..][..into.len()];
                into.iter_mut().zip(own).for_each(|(to, v)| *to = to.add(*v));
                let size = power(own, scratch.groups);
                if size > strongest.0 {
                    strongest = (size, piece.q, piece.tau_d);
                }
            }
            let has_f = any_exceeds(f, self.faint);
            let has_z = key == Key::ZERO || any_exceeds(z, self.faint);
            if !has_f && !has_z {
                continue;
            }
            if !has_f {
                f.fill(C64::ZERO);
            }
            next.keys[to] = key;
            (next.q[to], next.tau_d[to]) =
                if key == Key::ZERO { ([0.0; 3], 0.0) } else { (strongest.1, strongest.2) };
            next.has[to] = (has_f as u8 * HAS_F) | (has_z as u8 * HAS_Z);
            next.aux[to * a..][..a].fill(0.0);
            to += 1;
        }
        next.resize(to);
        std::mem::swap(self, next);
    }

    // One placeholder per disjoint row keeps the parallel mutable slices aligned.
    fn z_width(&self) -> usize {
        if self.disjoint { 1 } else { self.n }
    }

    fn resize(&mut self, rows: usize) {
        self.keys.resize(rows, Key::ZERO);
        self.q.resize(rows, [0.0; 3]);
        self.tau_d.resize(rows, 0.0);
        self.has.resize(rows, 0);
        // A step rewrites every live slot. Keep initialised storage for the
        // next large step instead of zeroing the same tail after each prune.
        self.f.resize(self.f.len().max(rows * self.c), C64::ZERO);
        self.z.resize(self.z.len().max(rows * self.z_width()), C64::ZERO);
        self.aux.resize(self.aux.len().max(rows * self.a), 0.0);
    }

    /// Keeps the rows for which `keep` is true, in the same order. Rows side by side move together.
    fn retain(&mut self, keep: &[bool]) {
        let (mut to, mut from) = (0, 0);
        while from < keep.len() {
            if !keep[from] {
                from += 1;
                continue;
            }
            let rows = keep[from..].iter().take_while(|k| **k).count();
            if to != from {
                let part = |width: usize| (from * width..(from + rows) * width, to * width);
                macro_rules! shift {
                    ($($field:ident $width:expr),*) => {
                        $(let (range, to) = part($width); self.$field.copy_within(range, to);)*
                    };
                }
                let z_width = self.z_width();
                shift!(keys 1, q 1, tau_d 1, has 1, f self.c, z z_width, aux self.a);
            }
            (to, from) = (to + rows, from + rows);
        }
        self.resize(to);
    }

    pub(super) fn max_norm(&self, i: usize) -> f64 {
        let square = |v: &C64| v.re * v.re + v.im * v.im;
        let f = if self.has_f(i) { self.f(i) } else { &[] };
        let z = if self.has_z(i) { self.z(i) } else { &[] };
        f.iter().chain(z).map(square).fold(0.0_f64, f64::max).sqrt()
    }

    /// Leaves out the weakest pathways when there are too many. Returns the sum of their
    /// magnetisation: at no place in the voxel can they together hold more than that.
    pub(super) fn limit(&mut self, groups: Option<&PoolGroups>, limit: usize) -> f64 {
        if self.len() <= limit {
            return 0.0;
        }
        let mut ranked: Vec<(u32, f64)> = (0..self.len())
            .into_par_iter()
            .with_min_len(FREE_BATCH)
            .filter(|&i| self.keys[i] != Key::ZERO)
            .map(|i| (i as u32, self.max_norm(i)))
            .collect();
        // Of two equal ones the smaller key stays.
        ranked.select_nth_unstable_by(limit - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        let mut keep = vec![true; self.len()];
        let mut lost = 0.0;
        for &(i, _) in &ranked[limit - 1..] {
            let i = i as usize;
            keep[i] = false;
            let size = |v: &C64| (v.re * v.re + v.im * v.im).sqrt();
            let sum = |v: &[C64]| match groups {
                Some(groups) => groups.original.iter().map(|&j| size(&v[j])).sum::<f64>(),
                None => v.iter().map(size).sum(),
            };
            let copies = if self.keys[i].stands_for_two() { 2.0 } else { 1.0 };
            lost += sum(self.f(i)) + copies * sum(self.z(i));
        }
        self.retain(&keep);
        lost
    }

    /// The rows without a wavevector or dephasing time. Restricted water may hold uniform
    /// magnetisation under several memories.
    pub(super) fn uniform(&self) -> std::ops::Range<usize> {
        let start = self.keys.partition_point(|k| k.0[..4] < [0; 4][..]);
        start..start + self.keys[start..].partition_point(Key::is_uniform)
    }

    /// Equal readouts can be a transient crossing. Compares the magnetisation carried into the
    /// next cycle, including stored gratings and small pools. A missing pathway counts as zero.
    pub(super) fn agrees(&self, other: &States, tolerance: f64) -> bool {
        let close =
            |x: &[C64], y: &[C64]| x.iter().zip(y).all(|(x, y)| x.sub(*y).norm() < tolerance);
        let (mut i, mut j) = (0, 0);
        while i < self.len() || j < other.len() {
            let order = match (self.keys.get(i), other.keys.get(j)) {
                (Some(a), Some(b)) => a.cmp(b),
                (Some(_), None) => std::cmp::Ordering::Less,
                _ => std::cmp::Ordering::Greater,
            };
            let same = match order {
                std::cmp::Ordering::Less => self.max_norm(i) < tolerance,
                std::cmp::Ordering::Greater => other.max_norm(j) < tolerance,
                std::cmp::Ordering::Equal => {
                    close(self.f(i), other.f(j)) && close(self.z(i), other.z(j))
                }
            };
            if !same {
                return false;
            }
            i += order.is_le() as usize;
            j += order.is_ge() as usize;
        }
        true
    }
}

/// Memory that the steps use again and again.
pub(super) struct Scratch<'a> {
    pub(super) groups: Option<&'a PoolGroups>,
    /// The rows that a step writes; afterwards they change places with the ones it read.
    next: States,
    order: Vec<(Key, u32)>,
    stretches: Vec<gather::Stretch>,
    pairs: Vec<(Key, u32, u32)>,
    /// Where the transverse part of each row goes in a free step, and its own memory.
    moved: Vec<Moved>,
    aux: Vec<f64>,
    asks: Vec<ExpAsk>,
    /// Pathways with one wavevector can differ in their dephasing time or in their memory of walls.
    /// Once there were two or more for each wavevector, it pays to give them the very same bits, see
    /// `on_raster`, and to work out once what they share. Until then the raster would only keep
    /// `ExpCache` from meeting the same matrix again. All threads together decide this.
    pub(super) recurs: bool,
}

impl Scratch<'_> {
    pub(super) fn new(states: &States) -> Self {
        Self::with_capacity(states, MOST_ROWS)
    }

    pub(super) fn with_capacity(states: &States, rows: usize) -> Self {
        let &States { c, n, a, faint, .. } = states;
        Scratch {
            groups: None,
            next: States { faint, ..States::with_capacity(c, n, a, rows) },
            order: Vec::with_capacity(rows),
            stretches: Vec::new(),
            pairs: Vec::with_capacity(rows),
            moved: Vec::with_capacity(rows),
            aux: Vec::with_capacity(rows * a),
            asks: Vec::new(),
            recurs: false,
        }
    }

    /// From now on keeps fainter pathways, in both sets of rows that change places.
    pub(super) fn lower_faint(&mut self, states: &mut States, faint: f64) {
        states.faint = states.faint.min(faint);
        self.next.faint = states.faint;
    }
}

#[derive(Clone, Copy)]
struct Moved {
    q: Vec3,
    f_key: Key,
    z_memory: i64,
    /// Whether each part still holds enough to be kept.
    strong_f: bool,
    strong_z: bool,
}
