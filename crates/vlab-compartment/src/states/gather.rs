//! Puts the pathways in order after a free step and adds up those that meet.
//!
//! The order is cut between wavevectors, so that several threads can each take a stretch of it.
//! Pathways that meet always lie in one stretch, and the outcome is the same for every cut.

use super::*;

/// Rows that make it worth giving a thread its own stretch of the order.
const STRETCH: usize = 1024;

/// Fewest pathways for which it matters whether they share their wavevectors.
const CROWD: usize = 256;

/// Two wavevectors in one step of the keys that differ by less than this part of the step are the
/// same one, reached by sums in another order.
const SAME: f64 = 1e-6;

/// One stretch of the order. An entry is a key with a `row`, a bit for the `stored` part of that
/// row and a bit that says whether it still holds enough to be kept.
#[derive(Default)]
pub(super) struct Stretch {
    order: Vec<(Key, u32)>,
    runs: Vec<(Key, u32)>,
    memories: Vec<(i64, u32)>,
    sum: Vec<C64>,
    /// Pathways that are left once those with the same key are added up, and their wavevectors.
    rows: usize,
    waves: usize,
    /// Transverse and stored magnetisation come together in one row.
    mixed: bool,
}

/// The rows of a stretch that carry transverse and stored magnetisation, and the keys between
/// which it lies.
struct Cut {
    f: std::ops::Range<usize>,
    z: std::ops::Range<usize>,
    from: Key,
    to: Option<Key>,
}

/// The pathways after the step, still in the order of the old keys.
struct Source<'a> {
    old: &'a States,
    moved: &'a [Moved],
    aux_f: &'a [f64],
    groups: Option<&'a PoolGroups>,
    dephasing_dt: f64,
    walled: bool,
    /// Still has to find out whether wavevectors recur, see `Scratch::recurs`.
    counts: bool,
    /// How far apart two equal wavevectors may lie, see `SAME`.
    near: Vec3,
}

/// Rows of the new states that one stretch fills.
struct Target<'a> {
    keys: &'a mut [Key],
    q: &'a mut [Vec3],
    tau_d: &'a mut [f64],
    has: &'a mut [u8],
    f: &'a mut [C64],
    z: &'a mut [C64],
    aux: &'a mut [f64],
}

fn entry(key: Key, row: usize, stored: bool, strong: bool) -> (Key, u32) {
    (key, (row as u32) << 2 | (stored as u32) << 1 | strong as u32)
}

fn row(entry: u32) -> usize {
    entry as usize >> 2
}

fn stored(entry: u32) -> bool {
    entry & 2 != 0
}

fn strong(entry: u32) -> bool {
    entry & 1 != 0
}

/// The lowest key with the wavevector of `key`.
fn floor(key: Key) -> Key {
    let [x, y, z, ..] = key.0;
    Key([x, y, z, i64::MIN, i64::MIN])
}

impl Source<'_> {
    fn f_entry(&self, i: usize) -> (Key, u32) {
        entry(self.moved[i].f_key, i, false, self.moved[i].strong_f)
    }

    fn z_entry(&self, i: usize) -> (Key, u32) {
        let &Moved { z_memory, strong_z, .. } = &self.moved[i];
        entry(self.old.keys[i].with_memory(z_memory), i, true, strong_z)
    }

    fn value(&self, entry: u32) -> &[C64] {
        if stored(entry) { self.old.z(row(entry)) } else { self.old.f(row(entry)) }
    }

    fn power(&self, entry: u32) -> f64 {
        power(self.value(entry), self.groups)
    }

    fn place(&self, entry: u32) -> (Vec3, f64, &[f64]) {
        let (i, a) = (row(entry), self.old.a);
        if stored(entry) {
            return (self.old.q[i], self.old.tau_d[i], self.old.aux(i));
        }
        let aux = if self.old.disjoint { self.old.aux(i) } else { &self.aux_f[i * a..][..a] };
        (self.moved[i].q, self.old.tau_d[i] + self.dephasing_dt, aux)
    }

    /// Small water and exchange models usually have two already ordered streams,
    /// with distinct keys even after the gradient. Write them straight into the
    /// spare buffer. A collision, including one with a weak pathway, needs the full
    /// sum before pruning. The original rows are untouched in that case.
    fn distinct(&self, next: &mut States, recurs: &mut bool) -> bool {
        let old = self.old;
        let f = (0..old.len()).filter(|&i| old.has_f(i)).map(|i| self.f_entry(i));
        let z = (0..old.len()).filter(|&i| old.has_z(i)).map(|i| self.z_entry(i));
        let mut previous = None;
        let mut last = (floor(Key::ZERO), [f64::NAN; 3]);
        let (mut rows, mut waves) = (0, 0);
        next.disjoint = false;
        next.resize(2 * old.len());
        for (key, part) in merged(f, z) {
            if previous.is_some_and(|p| p >= key) {
                return false;
            }
            previous = Some(key);
            if key != Key::ZERO && !strong(part) {
                continue;
            }
            let (q, time, _) = self.place(part);
            let f = &mut next.f[rows * old.c..][..old.c];
            let z = &mut next.z[rows * old.n..][..old.n];
            let (out, zero) = if stored(part) { (z, f) } else { (f, z) };
            copy_few(out, self.value(part));
            zero.fill(C64::ZERO);
            next.has[rows] = if stored(part) { HAS_Z } else { HAS_F };
            next.keys[rows] = key;
            (next.q[rows], next.tau_d[rows]) =
                if key == Key::ZERO { ([0.0; 3], 0.0) } else { (self.shared(&last, key, q), time) };
            waves += (rows == 0 || last.0 != floor(key)) as usize;
            last = (floor(key), next.q[rows]);
            rows += 1;
        }
        next.resize(rows);
        *recurs |= rows >= CROWD.max(2 * waves);
        true
    }

    /// The first of the rows with `has` whose key is not below `key`, if those keys are in order.
    fn first(&self, has: u8, key: Key) -> usize {
        let (mut low, mut high) = (0, self.old.len());
        if has == HAS_Z {
            // Before these there is none to find.
            low = self.old.keys.partition_point(Key::is_mirrored);
        }
        while low < high {
            let middle = (low + high) / 2;
            match (middle..high).find(|&i| self.old.has[i] & has != 0) {
                Some(i) if self.key(has, i) < key => low = i + 1,
                _ => high = middle,
            }
        }
        low
    }

    fn key(&self, has: u8, i: usize) -> Key {
        if has == HAS_F { self.moved[i].f_key } else { self.old.keys[i] }
    }

    /// Cuts the order in at most `count` stretches of about the same length.
    fn cuts(&self, count: usize) -> Vec<Cut> {
        let rows = self.old.len();
        let mut keys = Vec::new();
        if count > 1 {
            let probes = (0..8 * count).map(|j| j * rows / (8 * count));
            let seen = probes.flat_map(|i| [(HAS_F, i), (HAS_Z, i)]);
            let mut seen: Vec<Key> = seen
                .filter(|&(has, i)| self.old.has[i] & has != 0)
                .map(|(has, i)| floor(self.key(has, i)))
                .collect();
            seen.sort_unstable();
            keys.extend((1..count).filter_map(|j| seen.get(j * seen.len() / count).copied()));
            keys.dedup();
        }
        let lowest = Key([i64::MIN; 5]);
        let starts = keys.iter().map(|&k| (k, self.first(HAS_F, k), self.first(HAS_Z, k)));
        let mut starts: Vec<_> = [(lowest, 0, 0)].into_iter().chain(starts).collect();
        starts.push((lowest, rows, rows));
        let last = starts.len() - 2;
        let cut = |(i, w): (usize, &[(Key, usize, usize)])| Cut {
            // Keys out of order can put these backwards. Then a row falls in two stretches, and
            // `Stretch::sort` finds that one of them is not its own.
            f: w[0].1..w[1].1.max(w[0].1),
            z: w[0].2..w[1].2.max(w[0].2),
            from: w[0].0,
            to: (i < last).then_some(w[1].0),
        };
        starts.windows(2).enumerate().map(cut).collect()
    }
}

impl Stretch {
    /// Puts the entries of a stretch in the order of their keys. False if one of them belongs in
    /// another stretch.
    fn sort(&mut self, from: &Source, cut: &Cut) -> bool {
        let order = &mut self.order;
        // Moving hardly disturbs the order, so these are two long sorted runs. Walls can disturb
        // it, because pathways that differ in their memory alone lie in the order of its hash.
        let f = || cut.f.clone().filter(|&i| from.old.has_f(i)).map(|i| from.f_entry(i));
        let z = || cut.z.clone().filter(|&i| from.old.has_z(i)).map(|i| from.z_entry(i));
        order.clear();
        let grouped = from.walled
            && from.old.len() >= 512
            && merge_memories(f(), z(), &mut self.memories, order);
        if !grouped {
            order.clear();
            if f().is_sorted() && z().is_sorted() {
                order.extend(merged(f(), z()));
            } else {
                let runs = &mut self.runs;
                runs.clear();
                runs.extend(f());
                let middle = runs.len();
                runs.extend(z());
                let (f, z) = runs.split_at_mut(middle);
                sort_run(f);
                sort_run(z);
                order.extend(merged(f.iter().copied(), z.iter().copied()));
            }
        }
        order.first().is_none_or(|(k, _)| *k >= cut.from)
            && order.last().is_none_or(|(k, _)| cut.to.is_none_or(|to| *k < to))
    }

    /// Leaves out what has faded away, and counts the rows that the rest needs.
    fn settle(&mut self, from: &Source) {
        let (c, n) = (from.old.c, from.old.n);
        self.sum.resize(c + n, C64::ZERO);
        (self.rows, self.waves, self.mixed) = (0, 0, false);
        let order = &mut self.order;
        let mut last = None;
        let (mut read, mut write) = (0, 0);
        while read < order.len() {
            let (key, first) = order[read];
            let more = order[read + 1..].iter().take_while(|(k, _)| *k == key).count();
            let same = read..read + 1 + more;
            read = same.end;
            // The uniform pathway stays, because there the magnetisation recovers.
            let mut mixed = key == Key::ZERO && !stored(first);
            if more == 0 {
                if key != Key::ZERO && !strong(first) {
                    continue;
                }
            } else {
                let (f, z) = self.sum.split_at_mut(c);
                f.fill(C64::ZERO);
                z.fill(C64::ZERO);
                for &(_, entry) in &order[same.clone()] {
                    mixed |= stored(first) != stored(entry);
                    let to = if stored(entry) { &mut *z } else { &mut *f };
                    to.iter_mut().zip(from.value(entry)).for_each(|(a, b)| *a = a.add(*b));
                }
                if key != Key::ZERO
                    && !any_exceeds(f, from.old.faint)
                    && !any_exceeds(z, from.old.faint)
                {
                    continue;
                }
            }
            self.mixed |= mixed;
            self.rows += 1;
            if from.counts {
                self.waves += (last != Some(floor(key))) as usize;
                last = Some(floor(key));
            }
            let count = same.len();
            if write != same.start {
                order.copy_within(same, write);
            }
            write += count;
        }
        order.truncate(write);
    }

    /// Adds up the pathways with the same key in the order in which they came: by row, and within
    /// a row the transverse part first. The strongest one gives the wavevector, time and memory of
    /// the row. An old faint pathway would otherwise hand on what it did not refocus and add to it
    /// in every cycle.
    fn fill(&self, from: &Source, disjoint: bool, next: Target) {
        let (c, a) = (from.old.c, from.old.a);
        let z_width = if disjoint { 1 } else { from.old.n };
        let mut last = (floor(Key::ZERO), [f64::NAN; 3]);
        let mut entries = self.order.iter().copied().peekable();
        let mut to = 0;
        while let Some((key, first)) = entries.next() {
            let (f, z) = (&mut next.f[to * c..][..c], &mut next.z[to * z_width..][..z_width]);
            let (out, other) = if !disjoint && stored(first) { (z, f) } else { (f, z) };
            copy_few(out, from.value(first));
            if !disjoint {
                other.fill(C64::ZERO);
            }
            let mut has = if stored(first) { HAS_Z } else { HAS_F };
            let mut strongest = first;
            if entries.peek().is_some_and(|&(other, _)| other == key) {
                let mut most = from.power(first);
                while let Some((_, entry)) = entries.next_if(|&(other, _)| other == key) {
                    let own = from.power(entry);
                    if own > most {
                        (most, strongest) = (own, entry);
                    }
                    let to = if stored(first) == stored(entry) {
                        &mut *out
                    } else {
                        has = HAS_Z | HAS_F;
                        &mut *other
                    };
                    to.iter_mut().zip(from.value(entry)).for_each(|(a, b)| *a = a.add(*b));
                }
            }
            next.keys[to] = key;
            next.has[to] = has;
            let aux = &mut next.aux[to * a..][..a];
            if key == Key::ZERO {
                // See `States::push`.
                (next.q[to], next.tau_d[to]) = ([0.0; 3], 0.0);
                aux.fill(0.0);
            } else {
                let (q, tau_d, memory) = from.place(strongest);
                (next.q[to], next.tau_d[to]) = (from.shared(&last, key, q), tau_d);
                if a > 1 {
                    copy_few(aux, memory);
                }
            }
            last = (floor(key), next.q[to]);
            to += 1;
        }
    }
}

impl Source<'_> {
    /// Pathways that differ only in their time or memory have the same wavevector, but each summed
    /// its gradients in its own order. With the very same bits they share their damping.
    fn shared(&self, (floor_before, before): &(Key, Vec3), key: Key, q: Vec3) -> Vec3 {
        let same =
            floor(key) == *floor_before && (0..3).all(|i| (q[i] - before[i]).abs() <= self.near[i]);
        if same { *before } else { q }
    }
}

impl<'a> Target<'a> {
    fn of(next: &'a mut States) -> Self {
        let States { keys, q, tau_d, has, f, z, aux, .. } = next;
        Target { keys, q, tau_d, has, f, z, aux }
    }

    /// Takes off the first `rows`.
    fn split(self, rows: usize, (c, z_width, a): (usize, usize, usize)) -> (Self, Self) {
        let (keys, keys_rest) = self.keys.split_at_mut(rows);
        let (q, q_rest) = self.q.split_at_mut(rows);
        let (tau_d, tau_d_rest) = self.tau_d.split_at_mut(rows);
        let (has, has_rest) = self.has.split_at_mut(rows);
        let (f, f_rest) = self.f.split_at_mut(rows * c);
        let (z, z_rest) = self.z.split_at_mut(rows * z_width);
        let (aux, aux_rest) = self.aux.split_at_mut(rows * a);
        let rest = Target {
            keys: keys_rest,
            q: q_rest,
            tau_d: tau_d_rest,
            has: has_rest,
            f: f_rest,
            z: z_rest,
            aux: aux_rest,
        };
        (Target { keys, q, tau_d, has, f, z, aux }, rest)
    }
}

impl FreeStep<'_> {
    /// Puts the pathways in the order of their new keys and adds up those that meet.
    pub(super) fn gather(&self, states: &mut States, scratch: &mut Scratch) {
        let Scratch { next, stretches, moved, aux: aux_f, recurs, .. } = scratch;
        let counts = !*recurs;
        let from = Source {
            counts,
            old: &*states,
            moved,
            aux_f,
            groups: self.groups,
            dephasing_dt: self.dephasing_dt,
            walled: !self.walls.is_empty(),
            near: if self.recurs {
                self.voxel.map(|v| 2.0 * PI * 1e-4 * SAME / v)
            } else {
                [0.0; 3]
            },
        };
        if !from.walled
            && (states.c == 1 || states.c < states.n)
            && states.len() < 4 * SHARE
            && from.distinct(next, recurs)
        {
            std::mem::swap(states, next);
            return;
        }
        let threads = rayon::current_num_threads();
        let count = if threads == 1 { 1 } else { (from.old.len() / STRETCH).min(4 * threads) };
        let mut cuts = from.cuts(count);
        loop {
            stretches.resize_with(cuts.len().max(stretches.len()), Stretch::default);
            let work = |(stretch, cut): (&mut Stretch, &Cut)| {
                let fits = stretch.sort(&from, cut);
                if fits {
                    stretch.settle(&from);
                }
                fits
            };
            let fits = if let [cut] = &cuts[..] {
                work((&mut stretches[0], cut))
            } else {
                let parts = stretches[..cuts.len()].par_iter_mut().zip(&cuts);
                parts.map(work).reduce(|| true, |a, b| a & b)
            };
            if fits {
                break;
            }
            // The keys are out of order, so no cut separates them. Sort everything together.
            debug_assert!(cuts.len() > 1);
            cuts = from.cuts(1);
        }
        let stretches = &stretches[..cuts.len()];
        let rows = stretches.iter().map(|s| s.rows).sum();
        let waves: usize = stretches.iter().map(|s| s.waves).sum();
        *recurs |= counts && rows >= CROWD.max(2 * waves);
        next.disjoint =
            from.old.c == from.old.n && from.old.c > 1 && !stretches.iter().any(|s| s.mixed);
        next.resize(rows);
        let disjoint = next.disjoint;
        let widths = (next.c, next.z_width(), next.a);
        let mut rest = Target::of(next);
        if let [stretch] = stretches {
            stretch.fill(&from, disjoint, rest);
        } else {
            let mut targets = Vec::with_capacity(stretches.len());
            for stretch in stretches {
                let (own, after) = rest.split(stretch.rows, widths);
                targets.push((stretch, own));
                rest = after;
            }
            targets.into_par_iter().for_each(|(s, target)| s.fill(&from, disjoint, target));
        }
        std::mem::swap(states, next);
    }
}

/// Moving a pathway usually preserves the order of its wavevector and dephasing
/// time. Sort just the memory and original row within each shared prefix.
fn merge_memories(
    one: impl Iterator<Item = (Key, u32)>,
    other: impl Iterator<Item = (Key, u32)>,
    memories: &mut Vec<(i64, u32)>,
    out: &mut Vec<(Key, u32)>,
) -> bool {
    let (mut one, mut other) = (one.peekable(), other.peekable());
    loop {
        let prefix = match (one.peek(), other.peek()) {
            (Some((a, _)), Some((b, _))) => *a.min(b),
            (Some((a, _)), None) | (None, Some((a, _))) => *a,
            (None, None) => return true,
        };
        if out.last().is_some_and(|(k, _)| k.0[..4] >= prefix.0[..4]) {
            return false;
        }
        memories.clear();
        let same = |(k, _): &(Key, u32)| k.0[..4] == prefix.0[..4];
        while let Some((k, i)) = one.next_if(same) {
            memories.push((k.0[4], i));
        }
        while let Some((k, i)) = other.next_if(same) {
            memories.push((k.0[4], i));
        }
        memories.sort_unstable();
        out.extend(memories.iter().map(|&(m, i)| (prefix.with_memory(m), i)));
    }
}

/// Sorts entries that a step has hardly disturbed: only those with the same wavevector and time,
/// which lie side by side, can have changed places.
fn sort_run(run: &mut [(Key, u32)]) {
    for same in run.chunk_by_mut(|a, b| a.0.0[..4] == b.0.0[..4]) {
        same.sort_unstable_by_key(|(key, entry)| (key.0[4], *entry));
    }
    if !run.is_sorted() {
        run.sort_unstable();
    }
}

/// Merge by key, then by original row and component.
fn merged<T: Ord>(
    one: impl Iterator<Item = T>,
    other: impl Iterator<Item = T>,
) -> impl Iterator<Item = T> {
    let (mut one, mut other) = (one.peekable(), other.peekable());
    std::iter::from_fn(move || match (one.peek(), other.peek()) {
        (Some(a), Some(b)) if a < b => one.next(),
        (_, Some(_)) => other.next(),
        _ => one.next(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_merge_preserves_rows_and_falls_back_before_pruning_a_collision() {
        let mut old = States::with_rows(2, 3, 1);
        let mut moved = Vec::new();
        let zero = Key::ZERO;
        // Interleave stored and transverse rows. One weak transverse row should vanish.
        for i in 0..4 {
            let q = [i as f64, 0.0, 0.0];
            let f = [C64::new(0.1 * (i + 1) as f64, 0.2); 2];
            old.push((Key([i, 0, 0, 0, 0]), q, 0.0), &[], Some(&f), Some(&[C64::ONE; 3]));
            moved.push(Moved {
                q,
                f_key: Key([i, 0, 0, 7, 0]),
                z_memory: 0,
                strong_f: i != 2,
                strong_z: i != 0,
            });
        }
        let mut next = States::with_rows(2, 3, 1);
        let mut recurs = false;
        let mut from = Source {
            old: &old,
            moved: &moved,
            aux_f: &[0.0; 4],
            groups: None,
            dephasing_dt: 7e-6,
            walled: false,
            counts: true,
            near: [0.0; 3],
        };
        assert!(from.distinct(&mut next, &mut recurs));
        assert_eq!(next.len(), 7);
        assert_eq!(next.keys[0], zero);
        let mut stretch = Stretch::default();
        assert!(stretch.sort(&from, &from.cuts(1)[0]));
        stretch.settle(&from);
        let mut full = States::with_rows(2, 3, 1);
        full.resize(stretch.rows);
        stretch.fill(&from, false, Target::of(&mut full));
        assert_eq!(next.keys, full.keys);
        assert_eq!(next.q, full.q);
        assert_eq!(next.tau_d, full.tau_d);
        assert_eq!(next.has, full.has);
        for i in 0..next.len() {
            assert_eq!(next.f(i), full.f(i));
            assert_eq!(next.z(i), full.z(i));
        }
        let mut collision = moved.clone();
        collision[2].f_key = old.keys[2];
        from.moved = &collision;
        assert!(!from.distinct(&mut next, &mut recurs));
        let mut unordered = moved.clone();
        unordered.swap(1, 3);
        from.moved = &unordered;
        assert!(!from.distinct(&mut next, &mut recurs));
    }
}
