//! Highest amount in any window of time, for a load that repeats without end.
//!
//! The one implementation behind the limits on SAR and on the gradients (`safety`, `hardware::vop`).

/// Piecewise linear running total over one cycle: times in seconds and the total up to each.
#[derive(Clone, Copy, Debug)]
pub struct RunningTotal<'a> {
    pub cycle: f64,
    /// Starts at `(0, 0)` and ends with the total of the cycle; the times never go down.
    pub edges: &'a [(f64, f64)],
}

impl RunningTotal<'_> {
    pub fn per_cycle(&self) -> f64 {
        self.edges[self.edges.len() - 1].1
    }

    /// Energy from time zero to a time of at most two cycles. The times must go up from one call to
    /// the next, so that all of them together take one pass along the edges.
    fn walk(&self) -> impl FnMut(f64) -> f64 {
        let last = self.edges.len() - 1;
        let (mut i, mut before) = (1, 0.0);
        move |t| {
            if before == 0.0 && t > self.cycle {
                (i, before) = (1, 1.0);
            }
            let x = t - before * self.cycle;
            while i < last && self.edges[i].0 <= x {
                i += 1;
            }
            let (a, b) = (self.edges[i - 1], self.edges[i]);
            let part = if b.0 > a.0 { ((x - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
            before * self.per_cycle() + a.1 + part * (b.1 - a.1)
        }
    }

    /// Highest energy in any window of this length, for a cycle that repeats without end. The
    /// energy is piecewise linear in time, so the maximum lies where the window starts or ends on
    /// an edge. NaN if the energy or the length of the cycle is no proper number.
    pub fn max_window(&self, length: f64) -> f64 {
        if !self.known() {
            return f64::NAN;
        }
        // Whole cycles hold the same energy wherever they start; only the rest has to move.
        let whole = (length / self.cycle).floor();
        let rest = (length - whole * self.cycle).clamp(0.0, self.cycle);
        let (mut after, mut before) = (self.walk(), self.walk());
        let highest = self.edges.iter().fold(0.0, |highest: f64, &(t, e)| {
            let starting = after(t + rest) - e;
            let ending = self.per_cycle() + e - before(t + self.cycle - rest);
            highest.max(starting).max(ending)
        });
        whole * self.per_cycle() + highest
    }

    pub fn known(&self) -> bool {
        self.cycle > 0.0 && self.cycle.is_finite() && self.per_cycle().is_finite()
    }
}
