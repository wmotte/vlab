//! Applying finite-duration RF transition matrices to EPG pathway rows.

use super::*;

/// How strong a part of a pathway is, over all pools of the model.
pub(super) fn power(v: &[C64], groups: Option<&PoolGroups>) -> f64 {
    let square = |v: &C64| v.re * v.re + v.im * v.im;
    match groups {
        Some(g) => g.original.iter().map(|&j| square(&v[j])).sum::<f64>(),
        None => v.iter().map(square).sum(),
    }
}

/// Copies a row of a few numbers without a call to `memmove`.
#[inline(always)]
pub(super) fn copy_few<T: Copy>(to: &mut [T], from: &[T]) {
    #[inline(always)]
    fn sized<T: Copy, const N: usize>(to: &mut [T], from: &[T]) -> bool {
        match (<&mut [T; N]>::try_from(to), <&[T; N]>::try_from(from)) {
            (Ok(to), Ok(from)) => {
                *to = *from;
                true
            }
            _ => false,
        }
    }
    let done = match from.len() {
        1 => sized::<_, 1>(to, from),
        2 => sized::<_, 2>(to, from),
        3 => sized::<_, 3>(to, from),
        4 => sized::<_, 4>(to, from),
        5 => sized::<_, 5>(to, from),
        6 => sized::<_, 6>(to, from),
        7 => sized::<_, 7>(to, from),
        8 => sized::<_, 8>(to, from),
        10 => sized::<_, 10>(to, from),
        12 => sized::<_, 12>(to, from),
        14 => sized::<_, 14>(to, from),
        _ => false,
    };
    if !done {
        to.copy_from_slice(from);
    }
}

/// Two columns of plain numbers for each column of a complex matrix: what the real and what the
/// imaginary part of an input adds. A product is then a sum of columns, without any shuffling.
fn real_columns(columns: &[C64], rows: usize) -> Vec<f64> {
    let column = |c: &[C64]| -> Vec<f64> {
        let real = c.iter().flat_map(|v| [v.re, v.im]);
        real.chain(c.iter().flat_map(|v| [-v.im, v.re])).collect()
    };
    columns.chunks_exact(rows).flat_map(column).collect()
}

/// `out += sum_j columns[j] * v[j]` for the `real_columns` of a matrix.
#[inline(always)]
fn add_real(out: &mut [C64], columns: &[f64], v: &[C64]) {
    #[inline(always)]
    fn sum(out: &mut [C64], columns: &[f64], v: &[C64]) {
        let rows = out.len();
        for (pair, v) in columns.chunks_exact(4 * rows).zip(v) {
            let (real, imaginary) = pair.split_at(2 * rows);
            let (real, imaginary) = (real.as_chunks::<2>().0, imaginary.as_chunks::<2>().0);
            for ((o, a), b) in out.iter_mut().zip(real).zip(imaginary) {
                o.re = Num::mul_add(b[0], v.im, Num::mul_add(a[0], v.re, o.re));
                o.im = Num::mul_add(b[1], v.im, Num::mul_add(a[1], v.re, o.im));
            }
        }
    }
    /// The compiler keeps a sum of a known size in registers.
    fn sized<const R: usize>(out: &mut [C64], columns: &[f64], v: &[C64]) {
        let out: &mut [C64; R] = out.try_into().expect("R rows");
        let mut own = *out;
        sum(&mut own, columns, v);
        *out = own;
    }
    match out.len() {
        2 => sized::<2>(out, columns, v),
        3 => sized::<3>(out, columns, v),
        4 => sized::<4>(out, columns, v),
        5 => sized::<5>(out, columns, v),
        6 => sized::<6>(out, columns, v),
        7 => sized::<7>(out, columns, v),
        8 => sized::<8>(out, columns, v),
        9 => sized::<9>(out, columns, v),
        _ => sum(out, columns, v),
    }
}

/// `out += sum_j columns[j] * v[j]`, for a matrix stored column by column. Each number of `out`
/// takes its terms in the order of the columns, as a product row by row would, but the rows go
/// side by side. Four columns share a pass over `out`.
#[inline]
pub(super) fn add_product(out: &mut [C64], columns: &[C64], v: &[C64], skip_zeros: bool) {
    let rows = out.len();
    let (fours, rest) = v.as_chunks::<4>();
    let mut at = 0;
    for v @ &[v0, v1, v2, v3] in fours {
        let block = &columns[at..at + 4 * rows];
        at += 4 * rows;
        if skip_zeros && v.iter().all(|v| *v == C64::ZERO) {
            continue;
        }
        let (a, b) = block.split_at(2 * rows);
        let ((a0, a1), (a2, a3)) = (a.split_at(rows), b.split_at(rows));
        for ((((o, a0), a1), a2), a3) in out.iter_mut().zip(a0).zip(a1).zip(a2).zip(a3) {
            *o = o.add(a0.mul(v0)).add(a1.mul(v1)).add(a2.mul(v2)).add(a3.mul(v3));
        }
    }
    for (&v, column) in rest.iter().zip(columns[at..].chunks_exact(rows)) {
        if skip_zeros && v == C64::ZERO {
            continue;
        }
        for (o, a) in out.iter_mut().zip(column) {
            *o = o.add(a.mul(v));
        }
    }
}

// ---------------------------------------------------------------------------
// A pulse
// ---------------------------------------------------------------------------

/// Turns every pathway together with its partner of the opposite wavevector. A mirrored key takes
/// its stored part from that partner and only gives transverse magnetisation, see
/// `Key::is_mirrored`.
pub(crate) fn apply_rf(states: &mut States, op: &RfOp, phase: f64, scratch: &mut Scratch) {
    let (c, n, a) = (states.c, states.n, states.a);
    let rot_pre_p = C64::from_polar(1.0, -phase);
    let rot_pre_m = rot_pre_p.conj();
    // The phase of the pulse goes into the matrix once, not into every pathway.
    let turned = |v: C64, column: usize, transverse: bool| {
        let v = match column {
            0 => v.mul(rot_pre_p),
            1 => v.mul(rot_pre_m),
            _ => v,
        };
        if transverse { v.mul(rot_pre_m) } else { v }
    };
    let alone: Option<Vec<[[C64; 3]; 2]>> = op.alone.as_ref().map(|pools| {
        let row = |row: &[C64; 3], f| std::array::from_fn(|j| turned(row[j], j, f));
        pools.iter().map(|[plus, stored]| [row(plus, true), row(stored, false)]).collect()
    });
    let common = alone.as_ref().and_then(|rows| {
        let first = rows.first()?;
        rows.iter().all(|row| row == first).then_some(*first)
    });
    let width = c + n;
    // The matrix, and only its rows for transverse magnetisation.
    let (flat, flat_f) = if alone.is_some() {
        (Vec::new(), Vec::new())
    } else {
        let at = op.columns.iter().enumerate();
        let turned: Vec<C64> =
            at.map(|(i, v)| turned(*v, (i / width / c).min(2), i % width < c)).collect();
        let upper: Vec<C64> = turned.chunks_exact(width).flat_map(|v| &v[..c]).copied().collect();
        (real_columns(&turned, width), real_columns(&upper, c))
    };
    let start: Vec<C64> = op.offset.iter().enumerate().map(|(i, v)| turned(*v, 2, i < c)).collect();
    let old = &*states;

    // Merge the ordered pathways with their partners once. The reverse order
    // normally suffices. Wrapping negation of i64::MIN can disturb that order.
    let partners = &mut scratch.order;
    partners.clear();
    partners.extend(
        (0..old.len())
            .rev()
            .filter(|&i| !op.finite || old.has_f(i) || old.keys[i].stands_for_two())
            .map(|i| (old.keys[i].neg(), i as u32)),
    );
    if !partners.is_sorted() {
        partners.sort_unstable();
    }
    let pairs = &mut scratch.pairs;
    pairs.clear();
    let mut p = 0;
    for (i, &k) in old.keys.iter().enumerate() {
        while p < partners.len() && partners[p].0 < k {
            pairs.push((partners[p].0, NONE, partners[p].1));
            p += 1;
        }
        let met = p < partners.len() && partners[p].0 == k;
        pairs.push((k, i as u32, if met { partners[p].1 } else { NONE }));
        p += met as usize;
    }
    pairs.extend(partners[p..].iter().map(|&(key, i)| (key, NONE, i)));
    debug_assert!(old.keys.binary_search(&Key::ZERO).is_ok());

    let nothing = vec![C64::ZERO; n];
    let rest = vec![C64::ZERO; width];
    let turn = |input: &mut [C64],
                out: &mut [C64],
                (k, one, other): (Key, u32, u32),
                (f, z): (&mut [C64], &mut [C64])| {
        let mirrored = k.is_mirrored();
        let f_of = |i: u32| if i == NONE { &nothing[..c] } else { old.f(i as usize) };
        let (plus, minus) = (f_of(one), f_of(other));
        let holder = if mirrored { other } else { one };
        let stored = if holder == NONE { &nothing[..] } else { old.z(holder as usize) };
        let from_f = one != NONE && old.has_f(one as usize);
        let from_m = other != NONE && old.has_f(other as usize);
        let from_z = holder != NONE && old.has_z(holder as usize);
        // Only the uniform pathway takes part in the recovery.
        let start = if k == Key::ZERO { &start } else { &rest };
        // A disjoint pathway often carries only one RF input. Independent pools
        // with equal pulse response share that column across the whole row.
        if k != Key::ZERO
            && let Some(common) = &common
        {
            let column = match (from_f, from_m, from_z) {
                (true, false, false) => Some((0, plus)),
                (false, true, false) => Some((1, minus)),
                (false, false, true) => Some((2, stored)),
                _ => None,
            };
            if let Some((j, from)) = column {
                let product = |a: C64, v: C64| {
                    let re = Num::mul_add(-a.im, v.im, Num::mul_add(a.re, v.re, 0.0));
                    let im = Num::mul_add(a.re, v.im, Num::mul_add(a.im, v.re, 0.0));
                    C64::new(re, im)
                };
                if mirrored {
                    for (f, &v) in f.iter_mut().zip(from) {
                        *f = product(common[0][j], if j == 0 { v } else { v.conj() });
                    }
                    return;
                }
                for ((f, z), &v) in f.iter_mut().zip(z.iter_mut()).zip(from) {
                    let v = if j == 1 { v.conj() } else { v };
                    *f = product(common[0][j], v);
                    *z = product(common[1][j], v);
                }
                return;
            }
        }
        if let Some(alone) = &alone {
            let (start_f, start_z) = start.split_at(c);
            let pools = alone.iter().zip(plus).zip(minus).zip(stored).zip(start_f).zip(start_z);
            for ((((((rows, plus), minus), stored), sf), sz), (f, z)) in
                pools.zip(f.iter_mut().zip(z))
            {
                let v = [*plus, minus.conj(), if mirrored { stored.conj() } else { *stored }];
                // The operations of `add_real`, so that both ways give the same bits.
                let sum = |start: C64, row: &[C64; 3]| {
                    row.iter().zip(&v).fold(start, |o, (a, v)| {
                        let re = Num::mul_add(-a.im, v.im, Num::mul_add(a.re, v.re, o.re));
                        let im = Num::mul_add(a.re, v.im, Num::mul_add(a.im, v.re, o.im));
                        C64::new(re, im)
                    })
                };
                *f = sum(*sf, &rows[0]);
                if !mirrored {
                    *z = sum(*sz, &rows[1]);
                }
            }
            return;
        }
        let (out, flat) = if mirrored { (&mut out[..c], &flat_f) } else { (out, &flat) };
        out.copy_from_slice(&start[..out.len()]);
        // Most rows hold one of the three parts. A matrix that is not finite takes all of them.
        let all = !op.finite;
        let (of_f, of_z) = flat.split_at(8 * c * out.len());
        let (of_plus, of_minus) = of_f.split_at(4 * c * out.len());
        let conjugate = |input: &mut [C64], v: &[C64]| {
            input.iter_mut().zip(v).for_each(|(to, v)| *to = v.conj());
        };
        if all || from_f {
            add_real(out, of_plus, plus);
        }
        if all || from_m {
            conjugate(input, minus);
            add_real(out, of_minus, &input[..c]);
        }
        if all || from_z {
            if mirrored {
                conjugate(input, stored);
                add_real(out, of_z, input);
            } else {
                add_real(out, of_z, stored);
            }
        }
        copy_few(f, &out[..c]);
        if !mirrored {
            copy_few(z, &out[c..]);
        }
    };
    let next = &mut scratch.next;
    next.disjoint = false;
    next.resize(pairs.len());
    let buffers = || (vec![C64::ZERO; n], vec![C64::ZERO; width]);
    let together = width * pairs.len() >= 48 * SHARE && rayon::current_num_threads() > 1;
    if together {
        (next.f.par_chunks_mut(SHARE * c))
            .zip(next.z.par_chunks_mut(SHARE * n))
            .zip(pairs.par_chunks(SHARE))
            .for_each_init(buffers, |(input, out), ((f, z), pairs)| {
                for ((f, z), &pair) in f.chunks_exact_mut(c).zip(z.chunks_exact_mut(n)).zip(pairs) {
                    turn(input, out, pair, (f, z));
                }
            });
    }
    // The partner pathway saw every gradient with the other sign, and so did its memory. Only
    // rows that still hold something stay, and the uniform one, where the magnetisation recovers.
    let groups = scratch.groups;
    let strength = |i: u32| {
        let i = i as usize;
        let f = if old.has_f(i) { power(old.f(i), groups) } else { 0.0 };
        if old.has_z(i) { f.max(power(old.z(i), groups)) } else { f }
    };
    let (mut input, mut out) = buffers();
    let mut to = 0;
    for (i, &pair) in pairs.iter().enumerate() {
        let (key, one, other) = pair;
        // One thread writes a row where it belongs; the next one takes the place of a faint one.
        let at = if together { i } else { to };
        let (f, z) = (&mut next.f[at * c..][..c], &mut next.z[at * n..][..n]);
        if !together {
            turn(&mut input, &mut out, pair, (f, z));
        }
        let stores = !key.is_mirrored();
        let strong = any_exceeds(f, old.faint) || stores && any_exceeds(z, old.faint);
        if key != Key::ZERO && !strong {
            continue;
        }
        if to != at {
            let (before, row) = next.f.split_at_mut(at * c);
            copy_few(&mut before[to * c..][..c], &row[..c]);
            if stores {
                let (before, row) = next.z.split_at_mut(at * n);
                copy_few(&mut before[to * n..][..n], &row[..n]);
            }
        }
        // As in `Stretch::fill` the strongest part gives the wavevector, time and memory. The pair
        // decides together, because the stored part is kept once and has to fit both.
        let partner = one == NONE || other != NONE && strength(other) > strength(one);
        let (from, sign) = if partner { (other as usize, -1.0) } else { (one as usize, 1.0) };
        next.keys[to] = key;
        // Adding zero turns -0 into 0, so that equal wavevectors have equal bits.
        next.q[to] = old.q[from].map(|q| sign * q + 0.0);
        next.tau_d[to] = sign * old.tau_d[from];
        next.has[to] = if stores { HAS_F | HAS_Z } else { HAS_F };
        // Without walls there is one number per row, and it is always zero.
        if a > 1 {
            for (to, from) in next.aux[to * a..][..a].iter_mut().zip(old.aux(from)) {
                *to = sign * from;
            }
        }
        to += 1;
    }
    next.resize(to);
    std::mem::swap(states, next);
}
