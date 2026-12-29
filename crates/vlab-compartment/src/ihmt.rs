//! Local RF preparation and water readout, Malik et al. (10.1002/mrm.27984),
//! Eqs. 2 and 4. Optional coherent sidebands drive water directly. No gradients.
//! Water equilibrium is one. Bands add as rates in the fast modulation limit.
//! Frequencies count as in Pulseq and `compartment::Settings::b0`: a carrier `f` runs as
//! `exp(+2 pi i f t)`, and water whose Larmor frequency lies `b0_hz` above the centre follows
//! the carrier `f = b0_hz`.

use super::expm_real;

use serde::Deserialize;
use std::f64::consts::{PI, TAU};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    pub model: Model,
    pub water_t2: f64,
    pub bound_t2: f64,
    /// How far the Larmor frequency lies above the centre frequency.
    pub b0_hz: f64,
    #[serde(default)]
    pub steps: Vec<Block>,
    /// Start from the stored state that repeats every cycle with ideal transverse spoiling.
    #[serde(default)]
    pub spgr: bool,
    /// Number of complete spoiled cycles from equilibrium before the acquired cycle.
    /// If omitted, SPGR starts in its repeating state.
    #[serde(default)]
    pub dummy_cycles: Option<u32>,
    /// Gaussian absorption for the Malik phantom fits.
    #[serde(default)]
    pub gaussian: bool,
    /// Sideband carriers start at zero phase at time zero. With this mode the
    /// caller samples their envelopes finely enough to resolve their rotation.
    #[serde(default)]
    pub resolve_sidebands: bool,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub seconds: f64,
    /// Central complex nutation frequency in Hz (x,y).
    pub central_hz: [f64; 2],
    /// Sidebands (carrier Hz relative to centre, nutation Hz).
    pub sidebands: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Total semisolid equilibrium relative to water.
    pub ratio: f64,
    /// Fraction of semisolid spins supporting dipolar order.
    pub delta: f64,
    /// Relaxation rates and bound-to-water exchange in inverse seconds.
    pub water_r1: f64,
    pub bound_r1: f64,
    pub dipolar_r1: f64,
    pub exchange: f64,
    /// Local dipolar frequency in Hz.
    pub local_hz: f64,
}

pub struct Step<'a> {
    pub seconds: f64,
    /// Simultaneous (signed offset from resonance in Hz, absorption rate W in /s).
    /// Empty for recovery. Supply the rate after lineshape weighting.
    pub bands: &'a [(f64, f64)],
}

impl Model {
    /// Physical white-matter ihMT parameters (Malik et al. 2020, MRM 83:2002-2016;
    /// Varma et al. 2015, MRM 73:614-622): `f = 0.15`, `T1D = 6.2 ms`, `delta = 1.0`,
    /// dipolar local frequency `f_loc = omega_loc / (2 pi) ~= 3.4 kHz` (`21.5 krad/s`).
    pub fn white_matter_malik_2020() -> Self {
        Self {
            ratio: 0.15 / 0.85,
            delta: 1.0,
            water_r1: 1.0,
            bound_r1: 1.0,
            dipolar_r1: 1.0 / 0.0062,
            exchange: 45.0,
            local_hz: 3_425.0,
        }
    }

    /// Physical hair-conditioner phantom ihMT parameters (Malik et al. 2020, MRM 83:2002-2016):
    /// strong dipolar reservoir (`T1D = 12 ms`, `delta = 1.0`, `ratio = 0.12`, `f_loc = 3.2 kHz`)
    /// yielding `~10-15%` ihMTR under pulsed dual-vs-single offset saturation at `+-7 kHz`.
    pub fn hair_conditioner_malik_2020() -> Self {
        Self {
            ratio: 0.12,
            delta: 1.0,
            water_r1: 0.5,
            bound_r1: 1.0,
            dipolar_r1: 1.0 / 0.012,
            exchange: 35.0,
            local_hz: 3_200.0,
        }
    }

    /// Compute the quantitative inhomogeneous MT ratio `ihMTR = (S_+ + S_- - 2 S_dual) / (2 S_0)`
    /// for a pulsed saturation train of `n_pulses` pulses (each of duration `pulse_s`, gap `gap_s`,
    /// RMS nutation `b1_rms_hz`, and carrier offset `offset_hz`), comparing single-offset `+f`/`-f`
    /// saturation against simultaneous cosine-modulated dual-band `+-f` saturation (equal total RF power).
    #[allow(clippy::too_many_arguments)]
    pub fn pulsed_ihmtr(
        &self,
        water_t2: f64,
        bound_t2: f64,
        offset_hz: f64,
        b1_rms_hz: f64,
        pulse_s: f64,
        gap_s: f64,
        n_pulses: usize,
        gaussian: bool,
    ) -> Result<(f64, f64, f64, f64), &'static str> {
        let make_train = |sidebands: Vec<(f64, f64)>| -> Vec<Block> {
            let mut steps = Vec::with_capacity(n_pulses * 2);
            for _ in 0..n_pulses {
                steps.push(Block {
                    seconds: pulse_s,
                    central_hz: [0.0, 0.0],
                    sidebands: sidebands.clone(),
                });
                if gap_s > 0.0 {
                    steps.push(Block { seconds: gap_s, central_hz: [0.0, 0.0], sidebands: vec![] });
                }
            }
            steps
        };
        let run_one = |sidebands: Vec<(f64, f64)>| -> Result<f64, &'static str> {
            let exp = Experiment {
                model: Model { ..*self },
                water_t2,
                bound_t2,
                b0_hz: 0.0,
                steps: make_train(sidebands),
                spgr: false,
                dummy_cycles: None,
                gaussian,
                resolve_sidebands: false,
            };
            let out = exp.run()?;
            Ok(out.last().map_or(1.0, |s| s[2]))
        };
        let s_pos = run_one(vec![(offset_hz, b1_rms_hz)])?;
        let s_neg = run_one(vec![(-offset_hz, b1_rms_hz)])?;
        let dual_amp = b1_rms_hz / 2.0_f64.sqrt();
        let s_dual = run_one(vec![(offset_hz, dual_amp), (-offset_hz, dual_amp)])?;
        let ihmtr = 0.5 * (s_pos + s_neg) - s_dual;
        Ok((ihmtr, s_pos, s_neg, s_dual))
    }

    /// From equilibrium to [water Z, ordinary bound Z, dipolar pool Z, dipolar order].
    pub fn prepare(&self, steps: &[Step<'_>]) -> Result<[f64; 4], &'static str> {
        let mut state = self.rest()?;
        for step in steps {
            apply(&mut state, &self.propagator(step, [0.; 2], 0., 0.)?)?;
        }
        Ok([state[2], state[3], state[4], state[5]])
    }

    fn rest(&self) -> Result<[f64; 7], &'static str> {
        let Self { ratio, delta, water_r1: r, bound_r1: b, dipolar_r1: d, exchange: k, local_hz } =
            *self;
        if ![ratio, r, b, d, k, local_hz].iter().all(|v| v.is_finite() && *v >= 0.)
            || local_hz == 0.
            || !(0.0..=1.0).contains(&delta)
        {
            return Err("invalid ihMT model");
        }
        let u = ratio * (1. - delta);
        let v = ratio * delta;
        Ok([0., 0., 1., u, v, 0., 1.])
    }

    fn propagator(
        &self,
        step: &Step<'_>,
        rf: [f64; 2],
        b0: f64,
        r2: f64,
    ) -> Result<Vec<f64>, &'static str> {
        let Self { ratio, delta, water_r1: r, bound_r1: b, dipolar_r1: d, exchange: k, local_hz } =
            *self;
        let u = ratio * (1. - delta);
        let v = ratio * delta;
        let [x, y] = rf.map(|h| TAU * h);
        // `bloch` counts the offset the other way.
        let z = -TAU * b0;
        if !step.seconds.is_finite() || step.seconds < 0. {
            return Err("invalid duration");
        }
        let (mut w, mut cross, mut loss) = (0., 0., 0.);
        for &(hz, rate) in step.bands {
            if !hz.is_finite() || !rate.is_finite() || rate < 0. {
                return Err("invalid band");
            }
            if rate == 0. {
                continue;
            }
            let x = hz / local_hz;
            w += rate;
            cross += rate * x;
            loss += rate * x * x;
        }
        // Last coordinate carries the constant recovery term.
        #[rustfmt::skip]
        let mut a = [
            -r2, z, -y, 0., 0., 0., 0.,
            -z, -r2, x, 0., 0., 0., 0.,
            y, -x, -r-k*ratio, k, k, 0., r,
            0., 0., k*u, -b-k-w, 0., 0., b*u,
            0., 0., k*v, 0., -b-k-w, cross, b*v,
            0., 0., 0., 0., cross, -d-loss, 0.,
            0., 0., 0., 0., 0., 0., 0.,
        ];
        for x in &mut a {
            *x *= step.seconds;
        }
        if !a.iter().map(|x| x.abs()).sum::<f64>().is_finite() {
            return Err("ihMT overflow");
        }
        Ok(expm_real(&a, 7))
    }
}

fn apply(state: &mut [f64; 7], e: &[f64]) -> Result<(), &'static str> {
    let prev = *state;
    for (out, row) in state[..6].iter_mut().zip(e.as_chunks::<7>().0) {
        *out = row.iter().zip(prev).map(|(x, y)| x * y).sum();
        if !out.is_finite() {
            return Err("ihMT propagation failed");
        }
    }
    Ok(())
}

/// The state that `cycle` returns to itself, for a cycle that leaves nothing transverse.
///
/// Solves for the distance from `start` directly: small steps per cycle say little about it.
/// What no cycle changes, such as dipolar order that never relaxes or is never driven, keeps
/// its start value.
fn repeating(start: [f64; 7], cycle: &[f64]) -> Result<[f64; 7], &'static str> {
    const N: usize = 4;
    let mut once = start;
    apply(&mut once, cycle)?;
    // Rows of `(1 - cycle | once - start)` for the four stored numbers.
    let mut rows: [[f64; N + 1]; N] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if j == N {
                once[i + 2] - start[i + 2]
            } else {
                (i == j) as u8 as f64 - cycle[(i + 2) * 7 + j + 2]
            }
        })
    });
    let mut order = [0, 1, 2, 3];
    let mut rank = N;
    for k in 0..N {
        let places = (k..N).flat_map(|i| (k..N).map(move |j| (i, j)));
        let size = |&(i, j): &(usize, usize)| rows[i][j].abs();
        let (i, j) = places.max_by(|a, b| size(a).total_cmp(&size(b))).expect("k < N");
        // Below this a change per cycle is no more than rounding.
        if rows[i][j].abs() < 1e-14 {
            rank = k;
            break;
        }
        rows.swap(k, i);
        rows.iter_mut().for_each(|r| r.swap(k, j));
        order.swap(k, j);
        for i in k + 1..N {
            let f = rows[i][k] / rows[k][k];
            for j in k..=N {
                rows[i][j] -= f * rows[k][j];
            }
        }
    }
    if rows[rank..].iter().any(|r| r[N].abs() > 1e-14) {
        return Err("unsettled ihMT cycle");
    }
    let mut state = start;
    let mut change = [0.; N];
    for k in (0..rank).rev() {
        let known: f64 = (k + 1..rank).map(|j| rows[k][j] * change[j]).sum();
        change[k] = (rows[k][N] - known) / rows[k][k];
        state[order[k] + 2] += change[k];
    }
    (state[0], state[1]) = (0., 0.);
    if state.iter().all(|v| v.is_finite()) { Ok(state) } else { Err("unsettled ihMT cycle") }
}

impl Experiment {
    /// Populate `self.steps` directly from a Pulseq `.seq` text at field strength `field_t` (T).
    ///
    /// - Off-resonance single-sample CW carrier blocks become single-sideband saturation blocks.
    /// - General shaped or cosine-modulated RF pulses (e.g. dual-band ihMT saturation) are
    ///   decomposed via `mt::power_spectrum` into distinct sideband frequencies so dual-band
    ///   pulses cancel dipolar order while single-band pulses build dipolar order.
    /// - On-resonance excitation pulses drive `central_hz` directly. The central band knows no
    ///   offset, so a carrier between 0 and 200 Hz is refused.
    /// - The model has no places. A gradient during a pulse is refused; outside the pulses only
    ///   `spgr`, which spoils ideally, does without them.
    pub fn with_pulseq_steps(
        mut self,
        text: &str,
        field_t: f64,
    ) -> Result<Self, vlab_primitives::error::Error> {
        let seq = vlab_pulseq::seq::parse(text, field_t)?;
        let mut steps = Vec::with_capacity(seq.blocks.len() * 2);
        let push_rest = |out: &mut Vec<Block>, seconds: f64| {
            if seconds > 1e-12 {
                out.push(Block { seconds, central_hz: [0.0, 0.0], sidebands: Vec::new() });
            }
        };
        let refused = |number: usize, what: &str| {
            vlab_primitives::error::Kind::Refused.error(format!("block {number}: {what}"))
        };
        for (index, blk) in seq.blocks.iter().enumerate() {
            let number = index + 1;
            let gradients = blk.gradients.iter().flatten().map(|&g| &seq.gradients[g]);
            if gradients.clone().any(|g| g.iter().any(|p| p.1 != 0.0)) {
                if let Some(ev) = blk.rf.map(|rf| &seq.rf[rf]) {
                    let (from, to) = (ev.delay, ev.delay + ev.rf.duration());
                    let on = |w: &[(f64, f64)]| {
                        (w[0].1 != 0.0 || w[1].1 != 0.0)
                            && w[0].0 < to - 1e-9
                            && w[1].0 > from + 1e-9
                    };
                    if gradients.clone().any(|g| g.windows(2).any(on)) {
                        return Err(refused(
                            number,
                            "a gradient during a pulse selects a slice, and the ihMT model has \
                             no places",
                        ));
                    }
                }
                if !self.spgr {
                    return Err(refused(
                        number,
                        "the ihMT model has no places, so a gradient has no effect; leave the \
                         gradients out, or set `spgr` for ideal spoiling after every cycle",
                    ));
                }
            }
            let Some(rf_idx) = blk.rf else {
                push_rest(&mut steps, blk.duration);
                continue;
            };
            let ev = &seq.rf[rf_idx];
            push_rest(&mut steps, ev.delay);
            let rf_dur = ev.rf.duration();
            if ev.freq != 0.0 && ev.freq.abs() < 200.0 {
                return Err(refused(
                    number,
                    &format!(
                        "a pulse at {} Hz: the ihMT model takes a pulse within 200 Hz as on \
                         resonance and would lose this offset",
                        ev.freq
                    ),
                ));
            }
            if rf_dur > 0.0 && !ev.rf.b1.is_empty() {
                if ev.is_carrier_block() {
                    let amp_hz =
                        ev.rf.b1[0].0.hypot(ev.rf.b1[0].1) * vlab_primitives::GAMMA_HZ_PER_T;
                    steps.push(Block {
                        seconds: rf_dur,
                        central_hz: [0.0, 0.0],
                        sidebands: vec![(ev.freq, amp_hz)],
                    });
                } else {
                    let n = ev.rf.b1.len() as f64;
                    let (mut sum_x, mut sum_y, mut sum_p) = (0.0, 0.0, 0.0);
                    let mut samples = Vec::with_capacity(ev.rf.b1.len());
                    for &(bx, by) in &ev.rf.b1 {
                        sum_x += bx;
                        sum_y += by;
                        sum_p += bx * bx + by * by;
                        samples.push((bx, by, ev.rf.dt));
                    }
                    let mean_x = sum_x / n * vlab_primitives::GAMMA_HZ_PER_T;
                    let mean_y = sum_y / n * vlab_primitives::GAMMA_HZ_PER_T;
                    let mean_p_hz2 = (sum_p / n)
                        * vlab_primitives::GAMMA_HZ_PER_T
                        * vlab_primitives::GAMMA_HZ_PER_T;
                    let spec = vlab_primitives::mt::power_spectrum(&samples, self.bound_t2);
                    // Separate central on-resonance band (|f| < 200 Hz) from off-resonance sidebands.
                    let mut sidebands = Vec::new();
                    let mut off_res_power = 0.0;
                    for &(f_hz, frac) in &spec {
                        if frac > 1e-4 && f_hz.abs() >= 200.0 {
                            let amp = (frac * mean_p_hz2).sqrt();
                            sidebands.push((f_hz, amp));
                            off_res_power += frac;
                        }
                    }
                    let central_hz =
                        if off_res_power > 0.99 { [0.0, 0.0] } else { [mean_x, mean_y] };
                    steps.push(Block { seconds: rf_dur, central_hz, sidebands });
                }
            }
            push_rest(&mut steps, (blk.duration - ev.delay - rf_dur).max(0.0));
        }
        if steps.is_empty() {
            return Err(
                vlab_primitives::error::Kind::Usage.error("Pulseq file has no non-zero blocks")
            );
        }
        self.steps = steps;
        Ok(self)
    }

    /// Absorption line at `hz` from the resonance, in seconds.
    fn absorption(&self, hz: f64) -> f64 {
        if self.gaussian {
            self.bound_t2 / TAU.sqrt() * (-0.5 * (TAU * hz * self.bound_t2).powi(2)).exp()
        } else {
            vlab_primitives::mt::tabled(hz, self.bound_t2)
        }
    }

    /// Water xyz, both bound Z components and dipolar order after every block.
    pub fn run(&self) -> Result<Vec<[f64; 6]>, &'static str> {
        self.prepare()?.after(self.dummy_cycles)
    }

    /// Works out what every block does, which takes most of the time.
    pub fn prepare(&self) -> Result<Prepared, &'static str> {
        if self.dummy_cycles.is_some() && !self.spgr {
            return Err("dummy cycles require SPGR");
        }
        if self.steps.is_empty()
            || !self.b0_hz.is_finite()
            || ![self.water_t2, self.bound_t2].iter().all(|t| t.is_finite() && *t > 0.)
        {
            return Err("invalid ihMT experiment");
        }
        let rest = self.model.rest()?;
        let mut maps: Vec<Vec<f64>> = Vec::with_capacity(self.steps.len());
        let mut order = Vec::with_capacity(self.steps.len());
        // A shaped pulse asks for the same few lines at every sample.
        let mut lines: Vec<(f64, f64)> = Vec::new();
        let mut start = 0.0;
        for (i, block) in self.steps.iter().enumerate() {
            // The two halves of a pulse are often alike. A resolved sideband turns with time.
            if !self.resolve_sidebands
                && let Some(known) = self.steps[..i].iter().position(|b| b == block)
            {
                order.push(order[known]);
                continue;
            }
            let [x, y] = block.central_hz;
            if !(x.is_finite() && y.is_finite()) {
                return Err("expected finite central RF frequency");
            }
            let mut bands = vec![];
            let mut offsets = std::collections::HashSet::new();
            for (offset, amp) in
                std::iter::once((0., x.hypot(y))).chain(block.sidebands.iter().copied())
            {
                if !offset.is_finite()
                    || !amp.is_finite()
                    || amp < 0.
                    || !offsets.insert((offset + 0.).to_bits())
                {
                    return Err("expected distinct band frequencies and nonnegative amplitudes");
                }
                let hz = offset - self.b0_hz;
                let line = match lines.iter().find(|(known, _)| *known == hz) {
                    Some(&(_, line)) => line,
                    None => {
                        let line = self.absorption(hz);
                        if lines.len() < 16 {
                            lines.push((hz, line));
                        }
                        line
                    }
                };
                let rate = PI * (TAU * amp).powi(2) * line;
                bands.push((hz, rate));
            }
            let mut rf = block.central_hz;
            if self.resolve_sidebands {
                for &(hz, amp) in &block.sidebands {
                    if amp == 0.0 {
                        continue;
                    }
                    if hz.abs() * block.seconds > 0.125 {
                        return Err(
                            "resolve the sideband carrier with at least eight samples per turn",
                        );
                    }
                    let (sin, cos) = (TAU * hz * (start + block.seconds / 2.)).sin_cos();
                    rf[0] += amp * cos;
                    rf[1] += amp * sin;
                }
            }
            start += block.seconds;
            order.push(maps.len());
            maps.push(self.model.propagator(
                &Step { seconds: block.seconds, bands: &bands },
                rf,
                self.b0_hz,
                1. / self.water_t2,
            )?);
        }
        let powers = if self.spgr {
            // Assemble the affine cycle only once. Spoil before the next RF.
            let mut cycle = vec![0.; 49];
            for j in 0..7 {
                let mut col = [0.; 7];
                col[j] = 1.;
                for &map in &order {
                    apply(&mut col, &maps[map])?;
                }
                for i in 2..7 {
                    cycle[i * 7 + j] = col[i];
                }
            }
            vec![cycle]
        } else {
            vec![]
        };
        Ok(Prepared { rest, maps, order, powers })
    }
}

/// An experiment of which only the number of cycles before the acquired one is still open.
pub struct Prepared {
    rest: [f64; 7],
    /// What each kind of block does, and the kind of every block.
    maps: Vec<Vec<f64>>,
    order: Vec<usize>,
    /// The spoiled cycle once, twice, four times and so on, as far as needed so far. Empty without
    /// spoiling.
    powers: Vec<Vec<f64>>,
}

impl Prepared {
    /// As `Experiment::run`, with `count` for `Experiment::dummy_cycles`.
    pub fn after(&mut self, count: Option<u32>) -> Result<Vec<[f64; 6]>, &'static str> {
        let mut state = self.rest;
        match count {
            Some(_) if self.powers.is_empty() => return Err("dummy cycles require SPGR"),
            Some(count) => {
                for bit in 0..u32::BITS - count.leading_zeros() {
                    let bit = bit as usize;
                    if bit == self.powers.len() {
                        let last = &self.powers[bit - 1];
                        self.powers.push(super::expm::matmul_real(last, last, 7));
                    }
                    if count >> bit & 1 == 1 {
                        apply(&mut state, &self.powers[bit])?;
                    }
                }
            }
            None => {
                if let Some(cycle) = self.powers.first() {
                    state = repeating(state, cycle)?;
                }
            }
        }
        let mut output = Vec::with_capacity(self.order.len());
        for &map in &self.order {
            apply(&mut state, &self.maps[map])?;
            output.push(std::array::from_fn(|i| state[i]));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Synthetic parameters, not tissue measurements.
    fn model() -> Model {
        Model {
            ratio: 0.2,
            delta: 0.5,
            water_r1: 1.,
            bound_r1: 2.,
            dipolar_r1: 50.,
            exchange: 30.,
            local_hz: 1000.,
        }
    }
    const PLUS: Step = Step { seconds: 0.01, bands: &[(2000., 100.)] };
    const MINUS: Step = Step { seconds: 0.01, bands: &[(-2000., 100.)] };
    const BOTH: Step = Step { seconds: 0.01, bands: &[(-2000., 50.), (2000., 50.)] };
    const REST: Step = Step { seconds: 0.01, bands: &[] };
    fn close(x: f64, y: f64) {
        assert!((x - y).abs() < 1e-12);
    }
    /// One preparation serves every count, and gives what a run of its own gives.
    #[test]
    fn one_preparation_serves_every_count() {
        let block =
            |seconds, central_hz| Block { seconds, central_hz, sidebands: vec![(2e3, 90.)] };
        let mut experiment = Experiment {
            model: model(),
            water_t2: 0.05,
            bound_t2: 1e-5,
            b0_hz: 12.,
            steps: vec![
                block(1e-3, [40., 5.]),
                block(1e-3, [90., 0.]),
                block(1e-3, [40., 5.]),
                Block { seconds: 0.02, central_hz: [0.; 2], sidebands: vec![] },
            ],
            spgr: true,
            dummy_cycles: None,
            gaussian: true,
            resolve_sidebands: false,
        };
        let mut prepared = experiment.prepare().unwrap();
        assert_eq!((prepared.maps.len(), &prepared.order[..]), (3, &[0, 1, 0, 2][..]));
        for count in [Some(9), Some(0), None, Some(1), Some(300)] {
            let seen = prepared.after(count).unwrap();
            // Cycle by cycle from rest. After 3000 cycles it repeats.
            let mut state = prepared.rest;
            for _ in 0..count.unwrap_or(3000) {
                (prepared.order.iter())
                    .for_each(|&i| apply(&mut state, &prepared.maps[i]).unwrap());
                (state[0], state[1]) = (0., 0.);
            }
            for (&i, seen) in prepared.order.iter().zip(&seen) {
                apply(&mut state, &prepared.maps[i]).unwrap();
                state.iter().zip(seen).for_each(|(x, y)| close(*x, *y));
            }
            experiment.dummy_cycles = count;
            assert_eq!(experiment.run().unwrap(), seen);
        }
        // A sideband that is resolved differs between equal blocks.
        experiment.resolve_sidebands = true;
        experiment.steps.iter_mut().take(3).for_each(|b| b.seconds = 5e-5);
        assert_eq!(experiment.prepare().unwrap().maps.len(), 4);
        experiment.spgr = false;
        assert!(experiment.prepare().is_err());
        experiment.dummy_cycles = None;
        assert!(experiment.prepare().unwrap().after(Some(1)).is_err());
    }
    #[test]
    fn history_and_symmetry() {
        let mut m = model();
        let p = m.prepare(&[PLUS]).unwrap();
        let n = m.prepare(&[MINUS]).unwrap();
        close(p[0], n[0]);
        close(p[3], -n[3]);
        assert!(p[3] > 0.);
        close(m.prepare(&[PLUS, REST]).unwrap()[3], p[3] * (-0.5_f64).exp());
        close(m.prepare(&[BOTH]).unwrap()[3], 0.);
        assert!(m.prepare(&[PLUS, PLUS]).unwrap()[0] > m.prepare(&[PLUS, MINUS]).unwrap()[0]);
        m.delta = 0.;
        close(m.prepare(&[PLUS]).unwrap()[0], m.prepare(&[BOTH]).unwrap()[0]);
    }
    #[test]
    fn isolated_rf_exact_solution() {
        let mut m = model();
        m.exchange = 0.;
        m.bound_r1 = 0.;
        m.dipolar_r1 = 0.;
        let [water, z1, z2, d] = m.prepare(&[PLUS]).unwrap();
        // RF block has eigenvalues 0 and -W(1+x²), x=2.
        let decay = (-5_f64).exp();
        close(water, 1.);
        close(z1, 0.1 * (-1_f64).exp());
        close(z2, 0.1 * (4. + decay) / 5.);
        close(d, 0.1 * 2. * (1. - decay) / 5.);
    }
    #[test]
    fn recovery_and_invalid_inputs() {
        let m = model();
        for (x, y) in m.prepare(&[REST]).unwrap().into_iter().zip(m.prepare(&[]).unwrap()) {
            close(x, y);
        }
        assert!(m.prepare(&[Step { seconds: 1., bands: &[(1., -1.)] }]).is_err());
        assert!(Model { local_hz: 0., ..m }.prepare(&[]).is_err());
    }
    #[test]
    fn a_sequence_that_the_model_would_change_is_refused() {
        let file = |freq: f64, blocks: &str| {
            format!(
                "[VERSION]\nmajor 1\nminor 5\nrevision 0\n[DEFINITIONS]\nAdcRasterTime 1e-7\n\
                 BlockDurationRaster 1e-5\nGradientRasterTime 1e-5\n\
                 RadiofrequencyRasterTime 1e-6\n[BLOCKS]\n{blocks}\
                 [RF]\n1 100 1 2 3 50000 0 0 0 {freq} 0 s\n[TRAP]\n1 1000 100 800 100 0\n\
                 [SHAPES]\nshape_id 1\nnum_samples 2\n1\n1\nshape_id 2\nnum_samples 2\n0\n0\n\
                 shape_id 3\nnum_samples 2\n0\n100000\n"
            )
        };
        let read = |spgr: bool, text: &str| {
            let experiment = Experiment {
                model: model(),
                water_t2: 0.05,
                bound_t2: 1e-5,
                b0_hz: 0.0,
                steps: Vec::new(),
                spgr,
                dummy_cycles: None,
                gaussian: true,
                resolve_sidebands: false,
            };
            experiment.with_pulseq_steps(text, 7.0).map(|e| e.steps.len()).map_err(|e| e.message)
        };
        let (alone, after) = ("1 10000 1 0 0 0 0 0\n", "1 10000 1 0 0 0 0 0\n2 200 0 0 0 1 0 0\n");
        let during = "1 10000 1 0 0 1 0 0\n";
        assert!(read(false, &file(7000.0, alone)).is_ok());
        // At 150 Hz this pulse of 100 ms was once worked out as if on resonance.
        assert!(read(false, &file(150.0, alone)).unwrap_err().contains("150 Hz"));
        assert!(read(true, &file(7000.0, after)).is_ok());
        assert!(read(false, &file(7000.0, after)).unwrap_err().contains("gradient"));
        assert!(read(true, &file(7000.0, during)).unwrap_err().contains("slice"));
    }
}
