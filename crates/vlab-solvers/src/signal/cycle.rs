//! One cycle of a sequence in the form in which `run_model` goes through it.
//!
//! Three things make a train cheap. They follow from the sequence and hold exactly, apart from
//! rounding.
//!
//! - **Turns about z are gathered.** The phase of a pulse, free precession and the phase of a readout
//!   in k-space are all turns about z, and relaxation does not change under one. So each pulse is
//!   applied in its own frame, the change of frame joins the free step before it, and a readout takes
//!   its encoding off in the step before it and puts it back in the step after. What remains of
//!   those steps is mostly the same for every echo: the encoding has dropped out.
//! - **Readouts do not count for the steady state.** Between two pulses only the whole gap matters.
//!   A cycle is a chain of links: a pulse and the gap after it.
//! - **Equal stretches of the chain are multiplied once.** Neighbouring links are joined in pairs, the
//!   pairs in pairs, and so on; a pair seen before is not worked out again. An echo train of equal
//!   links takes as many products as its length has binary digits, and one with quadratic spoiling
//!   only as many as the phase steps take to come back.

use super::*;
use std::collections::HashMap;

/// A turn about z: `-2 pi (moment . r + offset * t) + phase`, for a spin at `r`.
#[derive(Clone, Copy, Default)]
struct Turn {
    t: f64,
    moment: Vec3,
    /// In turns.
    phase: f64,
}

/// A free step: the sine and cosine of base `base`, turned further by a fixed angle.
#[derive(Clone, Copy)]
pub(super) struct Angle {
    pub base: usize,
    pub sin: f64,
    pub cos: f64,
    pub step: Step,
}

#[derive(Clone, Copy)]
pub(super) enum Event {
    Free {
        angle: usize,
    },
    Pulse {
        index: usize,
    },
    /// `early`: before the first pulse of the file, where the walk through the cycle starts.
    Read {
        number: usize,
        early: bool,
    },
}

/// One product on the way to the map of the whole cycle. `to` and the others are places in a store.
#[derive(Clone, Copy)]
pub(super) enum Product {
    Link {
        to: usize,
        pulse: usize,
        angle: usize,
    },
    /// `second` after `first`. `to` differs from both.
    Pair {
        to: usize,
        first: usize,
        second: usize,
    },
}

pub(super) struct Cycle {
    /// Time and moment of every distinct free step.
    pub bases: Vec<(f64, Vec3)>,
    pub angles: Vec<Angle>,
    /// The cycle from its first pulse on, in the frame of each pulse.
    pub events: Vec<Event>,
    /// The products that give the map of `events`, the last one that of the cycle.
    pub products: Vec<Product>,
    /// Maps that must be held at the same time for `products`.
    pub places: usize,
    /// Sine and cosine that bring each readout back from the frame of the pulse before it.
    pub frames: Vec<(f64, f64)>,
}

/// Free steps that differ by less than this many turns across the region, or seconds, are the same:
/// their moments are sums of the same numbers in another order. It lies a hundred times above that
/// rounding, and as far below anything that shows in a signal.
const SAME_TURN: f64 = 1.0 / (1_u64 << 40) as f64;
const SAME_TIME: f64 = 1.0 / (1_u64 << 50) as f64;

struct Builder<'a> {
    tissue: &'a TwoPool,
    region: Vec3,
    bases: Vec<(f64, Vec3)>,
    angles: Vec<Angle>,
    known_bases: HashMap<[i64; 4], usize>,
    known_angles: HashMap<(usize, i64), usize>,
}

impl Builder<'_> {
    fn angle(&mut self, turn: &Turn) -> usize {
        let whole = |v: f64, unit: f64| (v / unit).round() as i64;
        let m: [i64; 3] =
            std::array::from_fn(|a| whole(turn.moment[a] * self.region[a], SAME_TURN));
        let bases = &mut self.bases;
        let base = *self
            .known_bases
            .entry([whole(turn.t, SAME_TIME), m[0], m[1], m[2]])
            .or_insert_with(|| {
                bases.push((turn.t, turn.moment));
                bases.len() - 1
            });
        // Phases that differ by whole turns are equal.
        let phase = turn.phase - turn.phase.round();
        let key = whole(phase, SAME_TURN).rem_euclid(1 << 40);
        let (angles, tissue) = (&mut self.angles, self.tissue);
        *self.known_angles.entry((base, key)).or_insert_with(|| {
            let (sin, cos) = phase.sin_cos_turns();
            angles.push(Angle { base, sin, cos, step: tissue.stepper(turn.t) });
            angles.len() - 1
        })
    }
}

impl Cycle {
    pub(super) fn new(p: &Program, tissue: &TwoPool, demodulate: bool) -> Self {
        let mut b = Builder {
            tissue,
            region: p.region,
            bases: Vec::new(),
            angles: Vec::new(),
            known_bases: HashMap::new(),
            known_angles: HashMap::new(),
        };
        let start = p.ops.iter().position(|op| matches!(op, Op::Pulse { .. })).unwrap_or(0);
        let before = p.ops[..start].iter().filter(|op| matches!(op, Op::Read)).count();
        let phase = |sin: f64, cos: f64| sin.atan2(cos) / (2.0 * PI);
        let first = match p.ops.get(start) {
            Some(&Op::Pulse { sin, cos, .. }) => phase(sin, cos),
            _ => 0.0,
        };
        // The turns still to be made: those up to the next event, and those since the last pulse.
        let (mut turn, mut gap) = (Turn::default(), Turn::default());
        let (mut frame, mut number, mut last) = (first, before, None);
        let mut frames = vec![(0.0, 1.0); p.readouts.len()];
        let (mut events, mut links) = (Vec::new(), Vec::new());
        for i in 0..=p.ops.len() {
            // After the last step the first pulse comes again, which closes the last gap.
            let end = i == p.ops.len();
            let at = (start + i) % p.ops.len();
            match p.ops[at] {
                Op::Free { t, moment, b0_phase, .. } if !end => {
                    for turn in [&mut turn, &mut gap] {
                        turn.t += t;
                        turn.phase += b0_phase;
                        (0..3).for_each(|a| turn.moment[a] += moment[a]);
                    }
                }
                Op::Pulse { index, sin, cos, .. } => {
                    let own = phase(sin, cos);
                    for turn in [&mut turn, &mut gap] {
                        turn.phase += frame - own;
                    }
                    frame = own;
                    if let Some(pulse) = last {
                        events.push(Event::Free { angle: b.angle(&turn) });
                        links.push((pulse, b.angle(&gap)));
                    }
                    (turn, gap) = (Turn::default(), Turn::default());
                    if !end {
                        events.push(Event::Pulse { index });
                    }
                    last = Some(index);
                }
                Op::Read if !end => {
                    let early = at < start;
                    let r = if early { number - p.readouts.len() } else { number };
                    let k = if demodulate { p.readouts[r].k } else { [0.0; 3] };
                    (0..3).for_each(|a| turn.moment[a] -= k[a]);
                    events.push(Event::Free { angle: b.angle(&turn) });
                    events.push(Event::Read { number: r, early });
                    turn = Turn { moment: k, ..Turn::default() };
                    frames[r] = frame.sin_cos_turns();
                    number += 1;
                }
                _ => {}
            }
        }
        let (products, places) = join(&links);
        Cycle { bases: b.bases, angles: b.angles, events, products, places, frames }
    }
}

/// The products for a chain of links, each a pulse and the angle of the gap after it, and how many
/// maps they need at once.
fn join(links: &[(usize, usize)]) -> (Vec<Product>, usize) {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Node {
        Link(usize, usize),
        Pair(usize, usize),
    }
    let mut nodes: Vec<Node> = Vec::new();
    let mut known: HashMap<Node, usize> = HashMap::new();
    let mut name = |node: Node| {
        *known.entry(node).or_insert_with(|| {
            nodes.push(node);
            nodes.len() - 1
        })
    };
    let mut chain: Vec<usize> = links.iter().map(|&(p, a)| name(Node::Link(p, a))).collect();
    while chain.len() > 1 {
        chain = (chain.chunks(2))
            .map(|c| if let [a, b] = *c { name(Node::Pair(a, b)) } else { c[0] })
            .collect();
    }
    let Some(&root) = chain.first() else { return (Vec::new(), 0) };
    let mut uses = vec![0; nodes.len()];
    uses[root] = 1;
    for node in &nodes {
        if let Node::Pair(a, b) = *node {
            uses[a] += 1;
            uses[b] += 1;
        }
    }
    // Depth first, so that a map is held no longer than needed.
    let (mut products, mut free, mut places) = (Vec::new(), Vec::new(), 0);
    let mut place = vec![usize::MAX; nodes.len()];
    let mut todo = vec![root];
    while let Some(&i) = todo.last() {
        if place[i] != usize::MAX {
            todo.pop();
            continue;
        }
        if let Node::Pair(a, b) = nodes[i] {
            let open = [b, a].into_iter().filter(|&n| place[n] == usize::MAX);
            let before = todo.len();
            todo.extend(open);
            if todo.len() > before {
                continue;
            }
        }
        todo.pop();
        let to = free.pop().unwrap_or_else(|| {
            places += 1;
            places - 1
        });
        place[i] = to;
        products.push(match nodes[i] {
            Node::Link(pulse, angle) => Product::Link { to, pulse, angle },
            Node::Pair(a, b) => {
                let product = Product::Pair { to, first: place[a], second: place[b] };
                for n in [a, b] {
                    uses[n] -= 1;
                    if uses[n] == 0 {
                        free.push(place[n]);
                    }
                }
                product
            }
        });
    }
    (products, places)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Follows the products with strings of links for maps: the last one must spell the chain.
    fn spelled(links: &[(usize, usize)]) -> (Vec<(usize, usize)>, usize, usize) {
        let (products, places) = join(links);
        let mut store = vec![Vec::new(); places];
        let mut last = 0;
        for product in &products {
            last = match *product {
                Product::Link { to, pulse, angle } => {
                    store[to] = vec![(pulse, angle)];
                    to
                }
                Product::Pair { to, first, second } => {
                    assert!(to != first && to != second);
                    store[to] = [store[first].clone(), store[second].clone()].concat();
                    to
                }
            };
        }
        (store[last].clone(), products.len(), places)
    }

    #[test]
    fn products_give_the_whole_chain_in_order() {
        for n in 1..70 {
            let different: Vec<_> = (0..n).map(|i| (i, 2 * i)).collect();
            assert_eq!(spelled(&different).0, different);
            let mixed: Vec<_> = (0..n).map(|i| (usize::from(i == 3), i % 5)).collect();
            assert_eq!(spelled(&mixed).0, mixed);
        }
    }

    #[test]
    fn a_train_of_equal_links_takes_few_products() {
        let mut links = vec![(1, 1); 127];
        links[0] = (0, 0);
        links[126] = (1, 2);
        let (chain, products, places) = spelled(&links);
        assert_eq!(chain, links);
        assert!(products <= 24 && places <= 10, "{products} products, {places} places");
    }
}
