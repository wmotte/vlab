//! Prepared RF pulse steppers (`PulseSteps`) and moving-spin RF trajectories (`Path`).

use super::step::runs;
use super::*;
use crate::lanes::LANES;

/// Precomputed spectrum and instantaneous frequency of one RF waveform for Super-Lorentzian MT.
pub struct SuperLorentzInfo {
    t2_bound: f64,
    bound_freq_offset_hz: f64,
    bands: Bands,
    freq: Vec<f64>,
}

impl SuperLorentzInfo {
    fn new(t: &TwoPool, rf: &Rf) -> Option<Self> {
        if !t.has_bound() || rf.b1.is_empty() {
            return None;
        }
        let freq = rf.instantaneous_freq();
        let bands = Bands::new(rf, 0.0, &freq, t.t2_bound);
        Some(Self {
            t2_bound: t.t2_bound,
            bound_freq_offset_hz: t.bound_freq_offset_hz,
            bands,
            freq,
        })
    }
}

/// Relaxation and runs of equal phase increments for one RF waveform.
/// When the offset is constant during the pulse, changing its value changes
/// neither the relaxation nor the run boundaries. Reuse them at all frequencies.
pub struct PulseSteps {
    parts: usize,
    dt: f64,
    half: Step,
    whole: Step,
    bound_freq_offset_hz: f64,
    runs: Vec<(usize, usize, f64)>,
    super_lorentz: Option<SuperLorentzInfo>,
    generalized_bloch: Option<TwoPool>,
    /// Optional ultra-low-field lab-frame `(b0_t, t1_s, t2_s)` without RWA.
    lab_frame: Option<(f64, f64, f64)>,
}

/// A spin that moves sees another field all the time. Over this time, in seconds, the mean field
/// stands for it. The turn about the pulse and the turn about the field then change places over a
/// ten-microsecond step, as they already do for water alone in `TwoPool::parts`.
const LEG: f64 = 10e-6;

/// A pulse for spins that move under its gradient: `legs` per sample, `parts` steps per leg, and
/// `shared` samples per step of a random walk. Either `legs` or `shared` is one.
pub struct Path {
    shared: usize,
    legs: usize,
    leg: f64,
    parts: usize,
    dt: f64,
    half: Step,
    whole: Step,
    bound_freq_offset_hz: f64,
    super_lorentz: Option<SuperLorentzInfo>,
}

/// The numbers of a `Step`, ready for as many spins as go side by side.
struct Ready<T> {
    e2w: T,
    e2b: T,
    exchange: [[T; 2]; 2],
    recovery: [T; 2],
}

impl<T: Num> Ready<T> {
    fn new(step: &Step) -> Self {
        Ready {
            e2w: T::splat(step.e2w),
            e2b: T::splat(step.e2b),
            exchange: step.exchange.0.map(|row| row.map(T::splat)),
            recovery: step.recovery.map(T::splat),
        }
    }

    /// Water alone, or water and then the bound pool.
    #[inline(always)]
    fn relax<const D: usize>(&self, s: &mut [T; D]) {
        s[0] = s[0] * self.e2w;
        s[1] = s[1] * self.e2w;
        let [[ww, wb], [bw, bb]] = self.exchange;
        if D == 6 {
            let (u, v) = (s[2], s[5]);
            s[3] = s[3] * self.e2b;
            s[4] = s[4] * self.e2b;
            s[2] = wb.mul_add(v, ww.mul_add(u, self.recovery[0]));
            s[5] = bb.mul_add(v, bw.mul_add(u, self.recovery[1]));
        } else {
            // Without bound protons nothing comes back from that pool, so its share is zero.
            s[2] = ww.mul_add(s[2], self.recovery[0]);
        }
    }
}

/// Turns the three components from `first` on.
#[inline(always)]
fn turned<T: Num, const D: usize>(r: &[[T; 3]; 3], s: &mut [T; D], first: usize) {
    let [x, y, z] = [s[first], s[first + 1], s[first + 2]];
    s[first] = r[0][2].mul_add(z, r[0][1].mul_add(y, r[0][0] * x));
    s[first + 1] = r[1][2].mul_add(z, r[1][1].mul_add(y, r[1][0] * x));
    s[first + 2] = r[2][2].mul_add(z, r[2][1].mul_add(y, r[2][0] * x));
}

impl Path {
    /// Visit each turn once, whether it rotates one spin or a full set of basis columns.
    #[inline(always)]
    fn turns<T: Num>(
        &self,
        rf: &Rf,
        scale: f64,
        mut offset: impl FnMut(usize, f64, Option<f64>) -> T,
        mut visit: impl FnMut(bool, &[[T; 3]; 3], &[[T; 3]; 3]),
    ) {
        let bound_shift = self.bound_freq_offset_hz;
        let bound_shift_v = T::splat(bound_shift);
        for (i, &(x, y)) in rf.b1.iter().enumerate() {
            let b1 = (x * scale, y * scale);
            for j in 0..self.legs {
                let time = i as f64 * rf.dt + (j as f64 + 0.5) * self.leg;
                let samples = self.shared.min(rf.b1.len() - i);
                let walk = i.is_multiple_of(self.shared).then_some(samples as f64 * self.leg);
                let field = offset(i, time, walk);
                let turn = bloch::rotation(b1, field, self.dt);
                let bound_turn = if bound_shift == 0.0 {
                    turn
                } else {
                    bloch::rotation(b1, field - bound_shift_v, self.dt)
                };
                for part in 0..self.parts {
                    visit(i + j + part > 0, &turn, &bound_turn);
                }
            }
        }
    }

    /// Take the water (`D` = 3), or the water and the bound pool (`D` = 6), along a trajectory.
    /// `offset` gets the sample and the time halfway each leg, and gives the mean field over the
    /// leg. It is asked once per leg, in chronological order. Where a step of the random walk
    /// starts, it also gets how long that step lasts.
    #[inline(always)]
    pub fn follow<T: Num, const D: usize>(
        &self,
        mut s: [T; D],
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> [T; D] {
        if rf.b1.is_empty() {
            return s;
        }
        let (half, whole) = (Ready::<T>::new(&self.half), Ready::<T>::new(&self.whole));
        half.relax(&mut s);
        self.turns(rf, scale, offset, |between, turn, bound_turn| {
            // Between two turns half a relaxation follows on another, also between legs.
            if between {
                whole.relax(&mut s);
            }
            turned(turn, &mut s, 0);
            if D == 6 {
                turned(bound_turn, &mut s, 3);
            }
        });
        half.relax(&mut s);
        s
    }

    /// Build one affine map for all phase histories that share a trajectory.
    #[inline]
    pub fn map3<T: Num>(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Map3<T> {
        let mut m = spread(&IDENTITY3);
        if !rf.b1.is_empty() {
            self.half.relax3(&mut m);
            self.turns(rf, scale, offset, |between, turn, _| {
                if between {
                    self.whole.relax3(&mut m);
                }
                rotate_rows(&mut m, 0, turn);
            });
            self.half.relax3(&mut m);
        }
        m
    }

    #[inline]
    fn columns<T: Num, const N: usize>(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
        mut m: [[T; N]; 6],
    ) -> [[T; N]; 6] {
        if !rf.b1.is_empty() {
            self.half.relax(&mut m);
            self.turns(rf, scale, offset, |between, turn, bound_turn| {
                if between {
                    self.whole.relax(&mut m);
                }
                rotate_rows(&mut m, 0, turn);
                rotate_rows(&mut m, 3, bound_turn);
            });
            self.half.relax(&mut m);
        }
        m
    }

    pub fn map4<T: Num>(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Map4<T> {
        if let Some(sl) = &self.super_lorentz {
            return self.map4_super_lorentz(sl, rf, scale, offset);
        }
        let m = self.columns(rf, scale, offset, spread(&SEED5));
        [m[0], m[1], m[2], m[5]]
    }

    pub fn follow4<T: Num>(
        &self,
        s: [T; 4],
        rf: &Rf,
        scale: f64,
        mut offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> [T; 4] {
        if let Some(sl) = &self.super_lorentz {
            if rf.b1.is_empty() {
                return s;
            }
            let mut st = s;
            let mut lines = [Line::default(); LANES];
            let mut ratios = [1.0; LANES];
            let mut have_ratio = false;
            self.half.relax4_state(&mut st);
            let mut between = false;
            for (i, &(x, y)) in rf.b1.iter().enumerate() {
                let b1 = (x * scale, y * scale);
                let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
                for j in 0..self.legs {
                    let time = i as f64 * rf.dt + (j as f64 + 0.5) * self.leg;
                    let samples = self.shared.min(rf.b1.len() - i);
                    let walk = i.is_multiple_of(self.shared).then_some(samples as f64 * self.leg);
                    let field = offset(i, time, walk);
                    if !have_ratio {
                        let _ = field.map_indexed(|l, off| {
                            ratios[l] = sl.bands.ratio(off - sl.bound_freq_offset_hz, sl.t2_bound);
                            off
                        });
                        have_ratio = true;
                    }
                    let turn = bloch::rotation(b1, field, self.dt);
                    let neg_rate_dt = field.map_indexed(|l, off| {
                        -PI * w1_sq
                            * ratios[l]
                            * lines[l].at(sl.freq[i] + off - sl.bound_freq_offset_hz, sl.t2_bound)
                            * self.dt
                    });
                    let sat = neg_rate_dt.exp();
                    for _ in 0..self.parts {
                        if between {
                            self.whole.relax4_state(&mut st);
                        }
                        turned(&turn, &mut st, 0);
                        st[3] = st[3] * sat;
                        between = true;
                    }
                }
            }
            self.half.relax4_state(&mut st);
            return st;
        }
        let zero = T::splat(0.0);
        let full = [s[0], s[1], s[2], zero, zero, s[3]];
        let full = self.follow(full, rf, scale, offset);
        [full[0], full[1], full[2], full[5]]
    }

    fn map4_super_lorentz<T: Num>(
        &self,
        sl: &SuperLorentzInfo,
        rf: &Rf,
        scale: f64,
        mut offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Map4<T> {
        let mut m = spread(&IDENTITY4);
        if rf.b1.is_empty() {
            return m;
        }
        let mut lines = [Line::default(); LANES];
        let mut ratios = [1.0; LANES];
        let mut have_ratio = false;
        self.half.relax4(&mut m);
        let mut between = false;
        for (i, &(x, y)) in rf.b1.iter().enumerate() {
            let b1 = (x * scale, y * scale);
            let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
            for j in 0..self.legs {
                let time = i as f64 * rf.dt + (j as f64 + 0.5) * self.leg;
                let samples = self.shared.min(rf.b1.len() - i);
                let walk = i.is_multiple_of(self.shared).then_some(samples as f64 * self.leg);
                let field = offset(i, time, walk);
                if !have_ratio {
                    let _ = field.map_indexed(|l, off| {
                        ratios[l] = sl.bands.ratio(off - sl.bound_freq_offset_hz, sl.t2_bound);
                        off
                    });
                    have_ratio = true;
                }
                let turn = bloch::rotation(b1, field, self.dt);
                let neg_rate_dt = field.map_indexed(|l, off| {
                    -PI * w1_sq
                        * ratios[l]
                        * lines[l].at(sl.freq[i] + off - sl.bound_freq_offset_hz, sl.t2_bound)
                        * self.dt
                });
                let sat = neg_rate_dt.exp();
                for _ in 0..self.parts {
                    if between {
                        self.whole.relax4(&mut m);
                    }
                    rotate_rows(&mut m, 0, &turn);
                    for col in &mut m[3] {
                        *col = *col * sat;
                    }
                    between = true;
                }
            }
        }
        self.half.relax4(&mut m);
        m
    }

    pub fn map6<T: Num>(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl FnMut(usize, f64, Option<f64>) -> T,
    ) -> Map<T> {
        self.columns(rf, scale, offset, spread(&IDENTITY))
    }
}

/// The offset of every lane in every sample of the pulse.
fn per_sample<T: Num>(rf: &Rf, offset: impl Fn(usize) -> T) -> Vec<[f64; LANES]> {
    let lanes = |j| {
        let mut out = [0.0; LANES];
        let _ = T::map_indexed(offset(j), |l, v| {
            out[l] = v;
            v
        });
        out
    };
    (0..rf.b1.len()).map(lanes).collect()
}

impl PulseSteps {
    fn trajectory_steps(t: &TwoPool, rf: &Rf, lineshape: Lineshape) -> (usize, usize) {
        let legs = (rf.dt / LEG).ceil().max(1.0) as usize;
        (legs, t.parts_for(rf, lineshape).div_ceil(legs))
    }

    pub fn moving_cost(t: &TwoPool, rf: &Rf) -> usize {
        Self::moving_cost_for(t, rf, Lineshape::Lorentz)
    }

    pub fn moving_cost_for(t: &TwoPool, rf: &Rf, lineshape: Lineshape) -> usize {
        let (legs, parts) = Self::trajectory_steps(t, rf, lineshape);
        rf.b1.len().saturating_mul(legs).saturating_mul(parts)
    }

    pub fn new(t: &TwoPool, rf: &Rf, offset: &impl Fn(usize) -> f64) -> Self {
        Self::with_parts(t, rf, offset, t.parts(rf))
    }

    pub fn new_with_lineshape(
        t: &TwoPool,
        rf: &Rf,
        offset: &impl Fn(usize) -> f64,
        lineshape: Lineshape,
    ) -> Self {
        let mut steps = Self::with_parts(t, rf, offset, t.parts_for(rf, lineshape));
        match lineshape {
            Lineshape::Lorentz => {}
            Lineshape::SuperLorentz => steps.super_lorentz = SuperLorentzInfo::new(t, rf),
            Lineshape::GeneralizedBloch => {
                if t.has_bound() {
                    steps.generalized_bloch = Some(*t);
                }
            }
        }
        steps
    }

    /// Enable exact ultra-low-field laboratory-frame Bloch propagation (no RWA, Bloch-Siegert
    /// counter-rotating shift) at main field `b0_t` (tesla) for 1-pool water pulses.
    pub fn with_lab_frame(mut self, b0_t: f64, t1: f64, t2: f64) -> Self {
        self.lab_frame = Some((b0_t, t1, t2));
        self
    }

    /// Finer Strang splitting for derivatives of a rectangular pulse. Matrix
    /// powering costs only three extra squarings. Keep both PDG passes aligned.
    pub fn super_for_design(t: &TwoPool, rf: &Rf, offset: &impl Fn(usize) -> f64) -> Self {
        let n = t.parts_for(rf, Lineshape::SuperLorentz);
        let parts = if rf.b1.len() == 1 { n.saturating_mul(8) } else { n };
        let mut steps = Self::with_parts(t, rf, offset, parts);
        steps.super_lorentz = if rf.b1.len() == 1 && t.has_bound() {
            Some(SuperLorentzInfo {
                t2_bound: t.t2_bound,
                bound_freq_offset_hz: t.bound_freq_offset_hz,
                bands: Bands::rectangular(rf.dt, t.t2_bound),
                freq: vec![0.],
            })
        } else {
            SuperLorentzInfo::new(t, rf)
        };
        steps
    }

    pub(super) fn with_parts(
        t: &TwoPool,
        rf: &Rf,
        offset: &impl Fn(usize) -> f64,
        parts: usize,
    ) -> Self {
        debug_assert!(parts > 0);
        let dt = rf.dt / parts as f64;
        Self {
            parts,
            dt,
            half: t.stepper(dt / 2.0),
            whole: t.stepper(dt),
            bound_freq_offset_hz: t.bound_freq_offset_hz,
            runs: runs(rf, offset),
            super_lorentz: None,
            generalized_bloch: None,
            lab_frame: None,
        }
    }

    /// The same pulse for spins that move. A long sample is cut into legs of at most `LEG`, and
    /// each leg holds as many steps as relaxation asks for. Of short samples, those within `LEG`
    /// share one step of a random walk.
    pub fn moving(t: &TwoPool, rf: &Rf) -> Path {
        Self::moving_with_lineshape(t, rf, Lineshape::Lorentz)
    }

    pub fn moving_with_lineshape(t: &TwoPool, rf: &Rf, lineshape: Lineshape) -> Path {
        let (legs, parts) = Self::trajectory_steps(t, rf, lineshape);
        let leg = rf.dt / legs as f64;
        let dt = leg / parts as f64;
        // A hair more, so that ten samples of a microsecond fit whatever the rounding.
        let shared = ((LEG / rf.dt * (1.0 + 1e-9)) as usize).max(1);
        let super_lorentz =
            (lineshape == Lineshape::SuperLorentz).then(|| SuperLorentzInfo::new(t, rf)).flatten();
        Path {
            shared,
            legs,
            leg,
            parts,
            dt,
            half: t.stepper(dt / 2.0),
            whole: t.stepper(dt),
            bound_freq_offset_hz: t.bound_freq_offset_hz,
            super_lorentz,
        }
    }

    /// The same pulse as a linear map on water only.
    pub fn pulse_map3<T: Num>(&self, rf: &Rf, scale: f64, offset: impl Fn(usize) -> T) -> Map3<T> {
        if let Some((b0_t, t1, t2)) = self.lab_frame {
            let mut m = spread(&IDENTITY3);
            let off0 = T::splat(0.0);
            let offsets = per_sample(rf, offset);
            let mut per_lane = [[[0.0_f64; 4]; 3]; LANES];
            // `offset` counts frequencies the other way round for `bloch`, so the main field turns
            // the other way too: otherwise the counter-rotating component lowers the resonance.
            let _ = off0.map_indexed(|l, z| {
                let off = |j: usize| offsets[j][l];
                per_lane[l] = bloch::map_lab_frame_3_varying(-b0_t, rf, scale, off, t1, t2, 24);
                z
            });
            for r in 0..3 {
                for c in 0..4 {
                    m[r][c] = off0.map_indexed(|l, _| per_lane[l][r][c]);
                }
            }
            return m;
        }
        let mut m = spread(&IDENTITY3);
        self.propagate3(&mut m, rf, scale, offset);
        m
    }

    /// The same pulse as a reduced linear map on `(Wx, Wy, Wz, Bz, 1)`, valid whenever transverse
    /// bound magnetisation has decayed to zero before and after the pulse (or under Super-Lorentz
    /// / Generalized Bloch MT).
    pub fn pulse_map4<T: Num>(&self, rf: &Rf, scale: f64, offset: impl Fn(usize) -> T) -> Map4<T> {
        if let Some(pools) = self.generalized_bloch {
            let mut m = spread(&IDENTITY4);
            let off0 = T::splat(0.0);
            let offsets = per_sample(rf, offset);
            let mut per_lane = [[[0.0_f64; 5]; 4]; LANES];
            let _ = off0.map_indexed(|l, z| {
                let off = |j: usize| offsets[j][l];
                per_lane[l] = gen_bloch::map_generalized_bloch_4_varying(&pools, rf, scale, off);
                z
            });
            for r in 0..4 {
                for c in 0..5 {
                    m[r][c] = off0.map_indexed(|l, _| per_lane[l][r][c]);
                }
            }
            return m;
        }
        if let Some(sl) = &self.super_lorentz {
            let mut m = spread(&IDENTITY4);
            self.propagate4_super_lorentz(sl, &mut m, rf, scale, offset);
            return m;
        }
        let mut m = spread(&SEED5);
        self.propagate6(&mut m, rf, scale, offset);
        [m[0], m[1], m[2], m[5]]
    }

    /// Embed a 4-state Super-Lorentz propagator into a 6-state `mt::Map` (bound transverse = 0).
    pub fn pulse_map6_super_lorentz(
        &self,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> f64,
    ) -> Map {
        let m4 = self.pulse_map4(rf, scale, offset);
        let mut m = [[0.0; 7]; 6];
        let cols = [0, 1, 2, 5, 6];
        for (dst_r, src_r) in [(0, 0), (1, 1), (2, 2), (5, 3)] {
            for (src_c, &dst_c) in cols.iter().enumerate() {
                m[dst_r][dst_c] = m4[src_r][src_c];
            }
        }
        m
    }

    fn propagate4_super_lorentz<T: Num>(
        &self,
        sl: &SuperLorentzInfo,
        m: &mut Map4<T>,
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) {
        if rf.b1.is_empty() {
            return;
        }
        let dt = self.dt;
        let mut lines = [Line::default(); LANES];
        let mut ratios = [1.0; LANES];
        let mid = offset(rf.b1.len() / 2);
        let _ = mid.map_indexed(|l, off| {
            ratios[l] = sl.bands.ratio(off - sl.bound_freq_offset_hz, sl.t2_bound);
            off
        });
        let mut sat_at = |i: usize, off: T| -> T {
            let (x, y) = rf.b1[i];
            let b1 = (x * scale, y * scale);
            let w1_sq = (GAMMA * b1.0).powi(2) + (GAMMA * b1.1).powi(2);
            let fi = sl.freq[i];
            off.map_indexed(|l, o| {
                let rate = PI
                    * w1_sq
                    * ratios[l]
                    * lines[l].at(fi + o - sl.bound_freq_offset_hz, sl.t2_bound);
                (-rate * dt).exp()
            })
        };
        self.absorb(m, rf, |i| {
            let (x, y) = rf.b1[i];
            let off = offset(i);
            (bloch::rotation((x * scale, y * scale), off, dt), sat_at(i, off))
        });
    }

    /// The spectrum and the instantaneous frequency are invariant under a common
    /// complex RF multiplier. Absorption scales with the square of its amplitude.
    pub fn scaled_super_map<T: Num>(
        t: &TwoPool,
        rf: &Rf,
        scale: T,
        offset: impl Fn(usize) -> f64,
    ) -> Map<T> {
        let steps = Self::super_for_design(t, rf, &offset);
        let Some(sl) = steps.super_lorentz.as_ref() else {
            return Self::scaled_map(t, rf, scale, offset, t.parts(rf));
        };
        let mid = offset(rf.b1.len() / 2) - sl.bound_freq_offset_hz;
        let ratio = sl.bands.ratio(mid, sl.t2_bound);
        let mut line = Line::default();
        let mut reduced = spread(&IDENTITY4);
        steps.absorb(&mut reduced, rf, |i| {
            let off = offset(i);
            let (x, y) = rf.b1[i];
            let line = line.at(sl.freq[i] + off - sl.bound_freq_offset_hz, sl.t2_bound);
            let rate = PI * ((GAMMA * x).powi(2) + (GAMMA * y).powi(2)) * ratio * line;
            (
                scaled_rotation((x, y), scale, T::splat(off), steps.dt),
                (T::splat(-rate * steps.dt) * scale * scale).exp(),
            )
        });
        let mut full = [[T::splat(0.); 7]; 6];
        for (row, r) in [0, 1, 2, 5].into_iter().enumerate() {
            for (col, c) in [0, 1, 2, 5, 6].into_iter().enumerate() {
                full[r][c] = reduced[row][col];
            }
        }
        full
    }

    #[inline]
    fn absorb<T: Num>(
        &self,
        m: &mut Map4<T>,
        rf: &Rf,
        mut sample_at: impl FnMut(usize) -> ([[T; 3]; 3], T),
    ) {
        let Self { parts, half, whole, ref runs, .. } = *self;
        let scale_bound = |mat: &mut Map4<T>, sat: T| {
            for col in &mut mat[3] {
                *col = *col * sat;
            }
        };
        if !runs.is_empty() {
            let turned = |angle: f64| {
                let (s, c) = angle.sin_cos();
                (T::splat(s), T::splat(c))
            };
            let mut sample = |i: usize| {
                let (turn, sat) = sample_at(i);
                let mut step: Map4<T> = spread(&IDENTITY4);
                half.relax4(&mut step);
                rotate_rows(&mut step, 0, &turn);
                scale_bound(&mut step, sat);
                half.relax4(&mut step);
                power(step, parts)
            };
            let n = rf.b1.len();
            let mut i = 0;
            for &(start, len, delta) in runs {
                // Edge samples of an embedded run can have a different instantaneous frequency
                // from the interior; step them individually so the power shortcut is exact.
                let inner_start = if start > 0 { start + 1 } else { start };
                let inner_end = if start + len < n { start + len - 1 } else { start + len };
                if inner_end <= inner_start + 1 {
                    continue;
                }
                for j in i..inner_start {
                    let map = sample(j);
                    apply_cols(&map, m);
                }
                let inner_len = inner_end - inner_start;
                let first = sample(inner_start);
                let mut next = first;
                turn_two_cols(&mut next, 0, turned(-delta));
                let mut all = compose(&power(next, inner_len - 1), &first);
                turn_two_rows(&mut all, 0, turned((inner_len - 1) as f64 * delta));
                apply_cols(&all, m);
                i = inner_end;
            }
            for j in i..n {
                let map = sample(j);
                apply_cols(&map, m);
            }
            return;
        }
        if parts >= SQUARE_2POOL {
            for i in 0..rf.b1.len() {
                let (turn, sat) = sample_at(i);
                let mut step: Map4<T> = spread(&IDENTITY4);
                half.relax4(&mut step);
                rotate_rows(&mut step, 0, &turn);
                scale_bound(&mut step, sat);
                half.relax4(&mut step);
                let pow = power(step, parts);
                apply_cols(&pow, m);
            }
            return;
        }
        half.relax4(m);
        for i in 0..rf.b1.len() {
            let (turn, sat) = sample_at(i);
            if i > 0 {
                whole.relax4(m);
            }
            rotate_rows(m, 0, &turn);
            scale_bound(m, sat);
            for _ in 1..parts {
                whole.relax4(m);
                rotate_rows(m, 0, &turn);
                scale_bound(m, sat);
            }
        }
        half.relax4(m);
    }

    pub fn pulse_map6<T: Num>(&self, rf: &Rf, scale: f64, offset: impl Fn(usize) -> T) -> Map<T> {
        let mut m = spread(&IDENTITY);
        self.propagate6(&mut m, rf, scale, offset);
        m
    }

    /// One-pool propagator on `N` columns (the last column recovers towards equilibrium).
    pub(super) fn propagate3<T: Num, const N: usize>(
        &self,
        m: &mut [[T; N]; 3],
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) {
        if rf.b1.is_empty() {
            return;
        }
        let turned = |angle: f64| {
            let (s, c) = angle.sin_cos();
            (T::splat(s), T::splat(c))
        };
        let Self { parts, dt, half, whole, ref runs, .. } = *self;
        if !runs.is_empty() {
            let sample = |i: usize| {
                let (x, y) = rf.b1[i];
                let turn = bloch::rotation((x * scale, y * scale), offset(i), dt);
                let mut step: Map3<T> = spread(&IDENTITY3);
                half.relax3(&mut step);
                rotate_rows(&mut step, 0, &turn);
                half.relax3(&mut step);
                power(step, parts)
            };
            let mut i = 0;
            for &(start, len, delta) in runs {
                for j in i..start {
                    apply_cols(&sample(j), m);
                }
                let first = sample(start);
                let mut next = first;
                turn_two_cols(&mut next, 0, turned(-delta));
                let mut all = compose(&power(next, len - 1), &first);
                turn_two_rows(&mut all, 0, turned((len - 1) as f64 * delta));
                apply_cols(&all, m);
                i = start + len;
            }
            for j in i..rf.b1.len() {
                apply_cols(&sample(j), m);
            }
            return;
        }
        if parts >= SQUARE_1POOL {
            for (i, &(x, y)) in rf.b1.iter().enumerate() {
                let turn = bloch::rotation((x * scale, y * scale), offset(i), dt);
                let mut step: Map3<T> = spread(&IDENTITY3);
                half.relax3(&mut step);
                rotate_rows(&mut step, 0, &turn);
                half.relax3(&mut step);
                let pow = power(step, parts);
                apply_cols(&pow, m);
            }
            return;
        }
        half.relax3(m);
        for (i, &(x, y)) in rf.b1.iter().enumerate() {
            let turn = bloch::rotation((x * scale, y * scale), offset(i), dt);
            if i > 0 {
                whole.relax3(m);
            }
            rotate_rows(m, 0, &turn);
            for _ in 1..parts {
                whole.relax3(m);
                rotate_rows(m, 0, &turn);
            }
        }
        half.relax3(m);
    }

    /// Two-pool propagator on `N` columns. The last column is a magnetisation, which also
    /// recovers towards equilibrium; the others are differences between two magnetisations.
    pub(super) fn propagate6<T: Num, const N: usize>(
        &self,
        m: &mut [[T; N]; 6],
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) {
        self.propagate_states(std::array::from_mut(m), rf, scale, offset);
    }

    #[inline]
    pub(super) fn propagate_states<T: Num, const N: usize, const S: usize>(
        &self,
        states: &mut [[[T; N]; 6]; S],
        rf: &Rf,
        scale: f64,
        offset: impl Fn(usize) -> T,
    ) {
        self.propagate_with(states, rf, offset, |(x, y), off, dt| {
            bloch::rotation((x * scale, y * scale), off, dt)
        });
    }

    /// Lorentzian pulse map allowing a derivative on the RF multiplier.
    pub fn scaled_map<T: Num>(
        t: &TwoPool,
        rf: &Rf,
        scale: T,
        offset: impl Fn(usize) -> f64,
        parts: usize,
    ) -> Map<T> {
        let steps = Self::with_parts(t, rf, &offset, parts.max(1));
        let mut m = spread(&IDENTITY);
        steps.propagate_with(
            std::array::from_mut(&mut m),
            rf,
            |i| T::splat(offset(i)),
            |b, off, dt| scaled_rotation(b, scale, off, dt),
        );
        m
    }

    #[inline]
    fn propagate_with<T: Num, const N: usize, const S: usize>(
        &self,
        states: &mut [[[T; N]; 6]; S],
        rf: &Rf,
        offset: impl Fn(usize) -> T,
        rotation: impl Fn((f64, f64), T, f64) -> [[T; 3]; 3],
    ) {
        if rf.b1.is_empty() {
            return;
        }
        let turned = |angle: f64| {
            let (s, c) = angle.sin_cos();
            (T::splat(s), T::splat(c))
        };
        let Self { parts, dt, half, whole, bound_freq_offset_hz, ref runs, .. } = *self;
        let b_shift = T::splat(bound_freq_offset_hz);
        let turns_for = |b1: (f64, f64), off: T| {
            let turn = rotation(b1, off, dt);
            let b_turn =
                if bound_freq_offset_hz == 0.0 { turn } else { rotation(b1, off - b_shift, dt) };
            (turn, b_turn)
        };
        if !runs.is_empty() {
            let sample = |i: usize| {
                let (x, y) = rf.b1[i];
                let (turn, b_turn) = turns_for((x, y), offset(i));
                let mut step: Map<T> = spread(&IDENTITY);
                half.relax(&mut step);
                rotate_rows(&mut step, 0, &turn);
                rotate_rows(&mut step, 3, &b_turn);
                half.relax(&mut step);
                power(step, parts)
            };
            let mut i = 0;
            for &(start, len, delta) in runs {
                for j in i..start {
                    let map = sample(j);
                    for m in &mut *states {
                        apply_cols(&map, m);
                    }
                }
                let first = sample(start);
                let mut next = first;
                turn_two_cols(&mut next, 0, turned(-delta));
                turn_two_cols(&mut next, 3, turned(-delta));
                let mut all = compose(&power(next, len - 1), &first);
                turn_two_rows(&mut all, 0, turned((len - 1) as f64 * delta));
                turn_two_rows(&mut all, 3, turned((len - 1) as f64 * delta));
                for m in &mut *states {
                    apply_cols(&all, m);
                }
                i = start + len;
            }
            for j in i..rf.b1.len() {
                let map = sample(j);
                for m in &mut *states {
                    apply_cols(&map, m);
                }
            }
            return;
        }
        if parts >= SQUARE_2POOL {
            for (i, &(x, y)) in rf.b1.iter().enumerate() {
                let (turn, b_turn) = turns_for((x, y), offset(i));
                let mut step: Map<T> = spread(&IDENTITY);
                half.relax(&mut step);
                rotate_rows(&mut step, 0, &turn);
                rotate_rows(&mut step, 3, &b_turn);
                half.relax(&mut step);
                let pow = power(step, parts);
                for m in &mut *states {
                    apply_cols(&pow, m);
                }
            }
            return;
        }
        for m in &mut *states {
            half.relax(m);
        }
        for (i, &(x, y)) in rf.b1.iter().enumerate() {
            let (turn, b_turn) = turns_for((x, y), offset(i));
            for m in &mut *states {
                if i > 0 {
                    whole.relax(m);
                }
                rotate_rows(m, 0, &turn);
                rotate_rows(m, 3, &b_turn);
                for _ in 1..parts {
                    whole.relax(m);
                    rotate_rows(m, 0, &turn);
                    rotate_rows(m, 3, &b_turn);
                }
            }
        }
        for m in &mut *states {
            half.relax(m);
        }
    }
}

#[inline]
fn scaled_rotation<T: Num>((x, y): (f64, f64), scale: T, off: T, dt: f64) -> [[T; 3]; 3] {
    let turn = T::splat(-2.0 * PI * dt);
    let field = |v| T::splat(v) * scale * T::splat(crate::GAMMA_HZ_PER_T) * turn;
    let (x, y) = (field(x), field(y));
    bloch::rotation_vector(x, y, off * turn, x * x + y * y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GAMMA_HZ_PER_T, lanes::Lanes};
    use std::f64::consts::TAU;

    const WATER: TwoPool = TwoPool {
        bound_fraction: 0.0,
        r1_water: 0.0,
        r1_bound: 0.0,
        t2_water: 1e6,
        t2_bound: 1e-5,
        k_bound_to_water: 0.0,
        bound_freq_offset_hz: 0.0,
    };

    fn turned<const N: usize>(row: &[[f64; N]]) -> f64 {
        row[1][0].atan2(row[0][0])
    }

    fn wrap(a: f64) -> f64 {
        a - TAU * (a / TAU).round()
    }

    /// `offset` counts frequencies the other way round, so a spin `d` hertz above the pulse gets
    /// `-d`. The counter-rotating component raises its frequency by `f1^2 / 2(2 f0 + d)`; the
    /// laboratory frame of `vlab signal` used to lower it.
    #[test]
    fn the_laboratory_frame_raises_the_resonance() {
        const FIELD_T: f64 = 0.005;
        const F1: f64 = 1000.0;
        const T: f64 = 5e-3;
        let phase = |f1: f64, d: f64| {
            let rf = Rf { dt: T, b1: vec![(f1 / GAMMA_HZ_PER_T, 0.0)] };
            let steps = PulseSteps::new_with_lineshape(&WATER, &rf, &|_| -d, Lineshape::Lorentz)
                .with_lab_frame(FIELD_T, 1e6, 1e6);
            turned(&steps.pulse_map3(&rf, 1.0, |_| -d))
        };
        let per_hz = wrap(phase(0.0, 20.0) - phase(0.0, 0.0)) / 20.0;
        assert!((per_hz.abs() / (TAU * T) - 1.0).abs() < 0.01, "{per_hz}");
        for d in [20_000.0_f64, -20_000.0] {
            let want = d.signum() * (d.hypot(F1) - d.abs())
                + F1 * F1 / (2.0 * (2.0 * GAMMA_HZ_PER_T * FIELD_T + d));
            let got = wrap(phase(F1, d) - phase(0.0, d)) / per_hz;
            assert!((got - want).abs() < 0.2, "{d} Hz: {got} against {want} Hz");
        }
    }

    /// Without RF a pulse only turns the water, by the sum of the offsets. Only the offset of the
    /// first sample used to count, so a gradient during the pulse did nothing.
    #[test]
    fn every_sample_of_the_offset_counts_in_every_lane() {
        let rf = Rf { dt: 1e-4, b1: vec![(0.0, 0.0); 4] };
        let shape = [0.0, 100.0, 400.0, -200.0];
        let want = |lane: usize| TAU * rf.dt * (1.0 + lane as f64) * 300.0;
        let offset = |j: usize| Lanes(std::array::from_fn(|l| (1.0 + l as f64) * shape[j]));
        let bloch = |j: usize| offset(j).0[0];

        let plain = PulseSteps::new_with_lineshape(&WATER, &rf, &bloch, Lineshape::Lorentz);
        let sign = turned(&plain.pulse_map3(&rf, 1.0, bloch)).signum();
        let lab = plain.with_lab_frame(0.05, 1e6, 1e6).pulse_map3(&rf, 1.0, offset);
        let bound = TwoPool { bound_fraction: 0.1, ..WATER };
        let general =
            PulseSteps::new_with_lineshape(&bound, &rf, &bloch, Lineshape::GeneralizedBloch)
                .pulse_map4(&rf, 1.0, offset);
        for l in 0..LANES {
            let one = |m: &[[Lanes; 5]]| turned(&[[m[0][0].0[l]], [m[1][0].0[l]]]);
            let got_lab = turned(&[[lab[0][0].0[l]], [lab[1][0].0[l]]]);
            for (name, got) in [("lab frame", got_lab), ("generalized Bloch", one(&general))] {
                let off = wrap(got - sign * want(l)).abs();
                assert!(off < 1e-6, "{name}, lane {l}: {got} against {}", sign * want(l));
            }
        }
    }
}
