//! Spin-state linear-algebra models for one-pool, reduced two-pool, and full two-pool MT.

use vlab_primitives::bloch::Vec3;
use vlab_primitives::lanes::{Lanes, Num, lane, set_lane, spread};
use vlab_primitives::linalg::{compose_affine_into, solve_fixed_point};
use vlab_primitives::mt::{
    self, IDENTITY, IDENTITY3, IDENTITY4, Map, Map3, Map4, PulseSteps, Step, turn_two_cols,
    turn_two_rows,
};
use vlab_primitives::pulse::Rf;

#[inline(always)]
pub(super) fn turn<T: Num>(v: [T; 3], (s, c): (T, T)) -> [T; 3] {
    [s.neg_mul_add(v[1], v[0] * c), v[0].mul_add(s, v[1] * c), v[2]]
}

/// Evaluates an affine pulse map in `signal`, accounting for a single-sample off-resonance block
/// pulse whose waveform lives in the frame rotating at `carrier` Hz.
#[inline]
pub(super) fn pulse_map<M: Model, T: Num>(
    steps: &PulseSteps,
    rf: &Rf,
    scale: f64,
    carrier: f64,
    offset: impl Fn(usize) -> T,
) -> M::Map<T> {
    if carrier == 0.0 {
        return M::prepared_map(steps, rf, scale, offset);
    }
    let shift = T::splat(carrier);
    let mut map = M::prepared_map(steps, rf, scale, |i| offset(i) + shift);
    let (s, c) = (2.0 * std::f64::consts::PI * carrier * rf.duration()).sin_cos();
    M::turn_rows(&mut map, (T::splat(s), T::splat(c)));
    map
}

/// The turned first two rows of `m` and its other rows as they are, written into `out`. The same
/// operations as `turn_two_rows` on a copy.
#[inline(always)]
fn turn_first_rows_into<T: Num, const D: usize, const W: usize>(
    m: &[[T; W]; D],
    out: &mut [[T; W]; D],
    (s, c): (T, T),
) {
    for j in 0..W {
        let (x, y) = (m[0][j], m[1][j]);
        out[0][j] = s.neg_mul_add(y, x * c);
        out[1][j] = x.mul_add(s, y * c);
    }
    // Entry by entry: as a slice copy this becomes a call, which costs more than the few numbers.
    for i in 2..D {
        for j in 0..W {
            out[i][j] = m[i][j];
        }
    }
}

/// The map applied to a state: the constant first, then one term per entry of the state.
#[inline(always)]
fn apply_map<T: Num, const D: usize, const W: usize>(map: &[[T; W]; D], s: &[T; D]) -> [T; D] {
    let mut out = [T::splat(0.0); D];
    for (out, row) in out.iter_mut().zip(map) {
        let mut sum = row[D];
        for k in 0..D {
            sum = row[k].mul_add(s[k], sum);
        }
        *out = sum;
    }
    out
}

/// Linear-algebra representation of the spin state: 3D (one pool), 4D (two pools with decayed
/// transverse bound magnetisation), or 6D (full two pools). A state or a map holds one number per
/// entry, or `LANES` of them for as many spins side by side; see `lanes`.
pub(super) trait Model: Copy + Send + Sync + 'static {
    type State<T: Num>: Copy + Send + Sync;
    type Map<T: Num>: Copy + Send + Sync;
    const REST: Self::State<f64>;
    const IDENTITY: Self::Map<f64>;

    /// The map of a pulse at one offset, or at `LANES` of them at once.
    fn prepared_map<T: Num>(
        t: &PulseSteps,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) -> Self::Map<T>;
    fn turn_state<T: Num>(s: Self::State<T>, sc: (T, T)) -> Self::State<T>;
    fn turn_rows<T: Num>(m: &mut Self::Map<T>, sc: (T, T));
    fn turn_cols<T: Num>(m: &mut Self::Map<T>, sc: (T, T));
    fn relax_state<T: Num>(step: &Step, s: Self::State<T>) -> Self::State<T>;
    /// The factor to put into the sine and cosine that `free_state` and `free_rows` take: turning
    /// and transverse decay are then one step. Two transverse pools decay apart, so there it is 1.
    fn decay(step: &Step) -> f64;
    /// `relax_state` after `turn_state`, with `decay` inside `sc`.
    fn free_state<T: Num>(step: &Step, s: Self::State<T>, sc: (T, T)) -> Self::State<T>;
    /// The same for the rows of a map.
    fn free_rows<T: Num>(step: &Step, m: &mut Self::Map<T>, sc: (T, T));
    fn relax_rows<T: Num>(step: &Step, m: &mut Self::Map<T>);
    /// `free_rows` on a copy of `m`, written straight into `out`.
    fn link<T: Num>(step: &Step, m: &Self::Map<T>, out: &mut Self::Map<T>, sc: (T, T)) {
        *out = *m;
        Self::free_rows(step, out, sc);
    }
    /// `a` after `m`, written straight into `out`.
    fn pair<T: Num>(a: &Self::Map<T>, m: &Self::Map<T>, out: &mut Self::Map<T>);
    fn apply<T: Num>(map: &Self::Map<T>, s: &Self::State<T>) -> Self::State<T>;
    /// `m` becomes `a` after `m`.
    fn put_after<T: Num>(a: &Self::Map<T>, m: &mut Self::Map<T>);
    fn steady(map: &Self::Map<f64>) -> Option<Self::State<f64>>;
    fn water<T: Num>(s: Self::State<T>) -> [T; 3];
    /// The state after a pulse during which the field changes along the path of the spin.
    fn follow<T: Num>(
        path: &mt::Path,
        s: Self::State<T>,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Self::State<T>;
    /// The same trajectory as an affine map, for several states sharing that path.
    fn moving_map<T: Num>(
        path: &mt::Path,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Self::Map<T>;
    fn as_slice(m: &Self::Map<f64>) -> &[f64];
    fn as_mut_slice(m: &mut Self::Map<f64>) -> &mut [f64];
    fn zero_map() -> Self::Map<f64>;
    /// The same map or state in every lane, the map of one lane, and a map or state put in one.
    fn spread_map(m: &Self::Map<f64>) -> Self::Map<Lanes>;
    fn spread_state(s: &Self::State<f64>) -> Self::State<Lanes>;
    fn lane_map(m: &Self::Map<Lanes>, l: usize) -> Self::Map<f64>;
    fn set_lane_map(m: &mut Self::Map<Lanes>, l: usize, value: &Self::Map<f64>);
    fn set_lane_state(s: &mut Self::State<Lanes>, l: usize, value: &Self::State<f64>);
}

/// What the three models share: maps and states are plain arrays, and differ only in size.
macro_rules! arrays {
    ($d:literal, $w:literal) => {
        #[inline(always)]
        fn apply<T: Num>(map: &Self::Map<T>, s: &Self::State<T>) -> Self::State<T> {
            apply_map(map, s)
        }
        #[inline(always)]
        fn pair<T: Num>(a: &Self::Map<T>, m: &Self::Map<T>, out: &mut Self::Map<T>) {
            compose_affine_into(a, m, out);
        }
        #[inline(always)]
        fn steady(map: &Self::Map<f64>) -> Option<Self::State<f64>> {
            solve_fixed_point::<$d, $w>(map)
        }
        #[inline(always)]
        fn water<T: Num>(s: Self::State<T>) -> [T; 3] {
            [s[0], s[1], s[2]]
        }
        #[inline(always)]
        fn as_slice(m: &Self::Map<f64>) -> &[f64] {
            m.as_flattened()
        }
        #[inline(always)]
        fn as_mut_slice(m: &mut Self::Map<f64>) -> &mut [f64] {
            m.as_flattened_mut()
        }
        #[inline(always)]
        fn zero_map() -> Self::Map<f64> {
            [[0.0; $w]; $d]
        }
        #[inline(always)]
        fn spread_map(m: &Self::Map<f64>) -> Self::Map<Lanes> {
            spread(m)
        }
        #[inline(always)]
        fn spread_state(s: &Self::State<f64>) -> Self::State<Lanes> {
            s.map(Lanes::splat)
        }
        #[inline(always)]
        fn lane_map(m: &Self::Map<Lanes>, l: usize) -> Self::Map<f64> {
            lane(m, l)
        }
        #[inline(always)]
        fn set_lane_map(m: &mut Self::Map<Lanes>, l: usize, value: &Self::Map<f64>) {
            set_lane(m, l, value);
        }
        #[inline(always)]
        fn set_lane_state(s: &mut Self::State<Lanes>, l: usize, value: &Self::State<f64>) {
            for (s, v) in s.iter_mut().zip(value) {
                s.0[l] = *v;
            }
        }
    };
}

#[derive(Clone, Copy)]
pub(super) struct OnePool;

impl Model for OnePool {
    type State<T: Num> = [T; 3];
    type Map<T: Num> = Map3<T>;
    const REST: Vec3 = [0.0, 0.0, 1.0];
    const IDENTITY: Map3 = IDENTITY3;

    #[inline]
    fn moving_map<T: Num>(
        path: &mt::Path,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Self::Map<T> {
        path.map3(rf, scale, offset)
    }
    #[inline(always)]
    fn follow<T: Num>(
        path: &mt::Path,
        s: [T; 3],
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> [T; 3] {
        path.follow(s, rf, scale, offset)
    }
    #[inline(always)]
    fn prepared_map<T: Num>(
        t: &PulseSteps,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) -> Map3<T> {
        t.pulse_map3(rf, scale, &offset as &dyn Fn(usize) -> T)
    }
    #[inline(always)]
    fn turn_state<T: Num>(s: [T; 3], sc: (T, T)) -> [T; 3] {
        turn(s, sc)
    }
    #[inline(always)]
    fn turn_rows<T: Num>(m: &mut Map3<T>, sc: (T, T)) {
        turn_two_rows(m, 0, sc);
    }
    #[inline(always)]
    fn turn_cols<T: Num>(m: &mut Map3<T>, sc: (T, T)) {
        turn_two_cols(m, 0, sc);
    }
    #[inline(always)]
    fn relax_state<T: Num>(step: &Step, s: [T; 3]) -> [T; 3] {
        step.apply3(s)
    }
    #[inline(always)]
    fn decay(step: &Step) -> f64 {
        step.decay()
    }
    #[inline(always)]
    fn free_state<T: Num>(step: &Step, s: [T; 3], sc: (T, T)) -> [T; 3] {
        let mut m = s.map(|v| [v]);
        turn_two_rows(&mut m, 0, sc);
        step.recover3(&mut m);
        m.map(|[v]| v)
    }
    #[inline(always)]
    fn free_rows<T: Num>(step: &Step, m: &mut Map3<T>, sc: (T, T)) {
        turn_two_rows(m, 0, sc);
        step.recover3(m);
    }
    #[inline(always)]
    fn link<T: Num>(step: &Step, m: &Map3<T>, out: &mut Map3<T>, sc: (T, T)) {
        turn_first_rows_into(m, out, sc);
        step.recover3(out);
    }
    #[inline(always)]
    fn relax_rows<T: Num>(step: &Step, m: &mut Map3<T>) {
        step.relax3(m);
    }
    #[inline(always)]
    fn put_after<T: Num>(a: &Map3<T>, m: &mut Map3<T>) {
        mt::apply_cols(a, m);
    }
    arrays!(3, 4);
}

#[derive(Clone, Copy)]
pub(super) struct ReducedTwoPool;

impl Model for ReducedTwoPool {
    type State<T: Num> = [T; 4];
    type Map<T: Num> = Map4<T>;
    const REST: [f64; 4] = [0.0, 0.0, 1.0, 1.0];
    const IDENTITY: Map4 = IDENTITY4;

    #[inline]
    fn moving_map<T: Num>(
        path: &mt::Path,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Self::Map<T> {
        path.map4(rf, scale, offset)
    }
    #[inline(always)]
    fn follow<T: Num>(
        path: &mt::Path,
        s: [T; 4],
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> [T; 4] {
        path.follow4(s, rf, scale, offset)
    }
    #[inline(always)]
    fn prepared_map<T: Num>(
        t: &PulseSteps,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) -> Map4<T> {
        // One copy of the pulse per number type, not one for every closure that calls it.
        t.pulse_map4(rf, scale, &offset as &dyn Fn(usize) -> T)
    }
    #[inline(always)]
    fn turn_state<T: Num>(s: [T; 4], (sin, cos): (T, T)) -> [T; 4] {
        [sin.neg_mul_add(s[1], s[0] * cos), s[0].mul_add(sin, s[1] * cos), s[2], s[3]]
    }
    #[inline(always)]
    fn turn_rows<T: Num>(m: &mut Map4<T>, sc: (T, T)) {
        turn_two_rows(m, 0, sc);
    }
    #[inline(always)]
    fn turn_cols<T: Num>(m: &mut Map4<T>, sc: (T, T)) {
        turn_two_cols(m, 0, sc);
    }
    #[inline(always)]
    fn relax_state<T: Num>(step: &Step, s: [T; 4]) -> [T; 4] {
        step.apply4(s)
    }
    #[inline(always)]
    fn decay(step: &Step) -> f64 {
        step.decay()
    }
    #[inline(always)]
    fn free_state<T: Num>(step: &Step, s: [T; 4], sc: (T, T)) -> [T; 4] {
        let mut m = s.map(|v| [v]);
        turn_two_rows(&mut m, 0, sc);
        step.recover4(&mut m);
        m.map(|[v]| v)
    }
    #[inline(always)]
    fn free_rows<T: Num>(step: &Step, m: &mut Map4<T>, sc: (T, T)) {
        turn_two_rows(m, 0, sc);
        step.recover4(m);
    }
    #[inline(always)]
    fn link<T: Num>(step: &Step, m: &Map4<T>, out: &mut Map4<T>, sc: (T, T)) {
        turn_first_rows_into(m, out, sc);
        step.recover4(out);
    }
    #[inline(always)]
    fn relax_rows<T: Num>(step: &Step, m: &mut Map4<T>) {
        step.relax4(m);
    }
    #[inline(always)]
    fn put_after<T: Num>(a: &Map4<T>, m: &mut Map4<T>) {
        mt::apply_cols(a, m);
    }
    arrays!(4, 5);
}

/// Both pools in full: x, y and z of the water and then of the bound pool.
#[derive(Clone, Copy)]
pub(super) struct FullTwoPool;

impl Model for FullTwoPool {
    type State<T: Num> = [T; 6];
    type Map<T: Num> = Map<T>;
    const REST: [f64; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    const IDENTITY: Map = IDENTITY;

    #[inline]
    fn moving_map<T: Num>(
        path: &mt::Path,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Self::Map<T> {
        path.map6(rf, scale, offset)
    }
    #[inline(always)]
    fn follow<T: Num>(
        path: &mt::Path,
        s: [T; 6],
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> [T; 6] {
        path.follow(s, rf, scale, offset)
    }
    #[inline(always)]
    fn prepared_map<T: Num>(
        t: &PulseSteps,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) -> Map<T> {
        t.pulse_map6(rf, scale, &offset as &dyn Fn(usize) -> T)
    }
    #[inline(always)]
    fn turn_state<T: Num>(s: [T; 6], sc: (T, T)) -> [T; 6] {
        let (w, b) = (turn([s[0], s[1], s[2]], sc), turn([s[3], s[4], s[5]], sc));
        [w[0], w[1], w[2], b[0], b[1], b[2]]
    }
    #[inline(always)]
    fn turn_rows<T: Num>(m: &mut Map<T>, sc: (T, T)) {
        turn_two_rows(m, 0, sc);
        turn_two_rows(m, 3, sc);
    }
    #[inline(always)]
    fn turn_cols<T: Num>(m: &mut Map<T>, sc: (T, T)) {
        turn_two_cols(m, 0, sc);
        turn_two_cols(m, 3, sc);
    }
    #[inline(always)]
    fn relax_state<T: Num>(step: &Step, s: [T; 6]) -> [T; 6] {
        step.apply6(s)
    }
    fn decay(_: &Step) -> f64 {
        1.0
    }
    #[inline(always)]
    fn free_state<T: Num>(step: &Step, s: [T; 6], sc: (T, T)) -> [T; 6] {
        let mut s = Self::turn_state(s, sc);
        let (bs, bc) = step.bound_extra_turn;
        if bs != 0.0 || bc != 1.0 {
            let b = turn([s[3], s[4], s[5]], (T::splat(bs), T::splat(bc)));
            s[3] = b[0];
            s[4] = b[1];
        }
        Self::relax_state(step, s)
    }
    #[inline(always)]
    fn free_rows<T: Num>(step: &Step, m: &mut Map<T>, sc: (T, T)) {
        Self::turn_rows(m, sc);
        let (bs, bc) = step.bound_extra_turn;
        if bs != 0.0 || bc != 1.0 {
            turn_two_rows(m, 3, (T::splat(bs), T::splat(bc)));
        }
        Self::relax_rows(step, m);
    }
    #[inline(always)]
    fn relax_rows<T: Num>(step: &Step, m: &mut Map<T>) {
        step.relax(m);
    }
    #[inline(always)]
    fn put_after<T: Num>(a: &Map<T>, m: &mut Map<T>) {
        mt::apply_cols(a, m);
    }
    arrays!(6, 7);
}
