"""Small helpers shared by the traps: writing a .seq file, exact propagators, coherence pathways.

Times inside a trap are counted from the middle of the first hard pulse. A hard pulse lasts 20 us and
an ordinary readout is one sample of 20 us, so both have their middle on the 10 us raster.
Gradient moments are in cycles per voxel (the box VoxelSize), phases in degrees."""

import numpy as np
import pypulseq as pp
from scipy.linalg import expm

HARD = 20e-6
GAMMA = 42.57747892e6
SYS = pp.Opts(max_grad=38, grad_unit="mT/m", max_slew=180, slew_unit="T/m/s", gamma=GAMMA, B0=7.0,
              rf_raster_time=1e-6, grad_raster_time=1e-5, block_duration_raster=1e-5, adc_raster_time=1e-7)


class Build:
    def __init__(self, voxel=(2e-3, 2e-3, 2e-3), span=None):
        self.seq, self.voxel, self.now, self.uses = pp.Sequence(system=SYS), voxel, 0.0, []
        self.seq.set_definition("VoxelSize", list(voxel))
        if span is not None:
            self.seq.set_definition("VoxelSpan", list(span))

    def add(self, *events, length=None):
        if length is not None:
            events = (*events, pp.make_delay(round(length / 1e-5) * 1e-5))
        self.seq.add_block(*events)
        self.uses += [e.use[0] for e in events if getattr(e, "type", "") == "rf"]
        self.now += pp.calc_duration(*events)

    def to(self, start):
        gap = round((start - self.now) / 1e-5) * 1e-5
        assert gap > -1e-9, f"no room: {gap}"
        if gap > 1e-9:
            self.add(pp.make_delay(gap))

    def event(self, angle, phase=0.0, dur=HARD, use="excitation", **kw):
        # A phase of 1e-7 rad per use keeps PyPulseq from merging equal pulses with different labels.
        tag = 1e-7 * "eri spu".find(use[0])
        return pp.make_block_pulse(np.radians(angle), duration=dur, phase_offset=np.radians(phase) + tag,
                                   use=use, system=SYS, **kw)

    def hard(self, t, angle, phase=0.0, use="excitation", **kw):
        """Hard pulse with its middle at time t."""
        self.to(t)
        self.add(self.event(angle, phase, use=use, **kw))

    def lobe(self, x=0, y=0, z=0, dur=None, at=None):
        if at is not None:
            self.to(at)
        g = []
        for c, n, d in zip("xyz", (x, y, z), self.voxel):
            if n:
                kw = {} if dur is None else {"duration": dur}
                g.append(pp.make_trapezoid(c, area=n / d, system=SYS, **kw))
        self.add(*g)

    def adc(self, t, phase=0.0):
        """One sample of 20 us with its middle at time t."""
        self.to(t)
        self.add(pp.make_adc(1, dwell=20e-6, phase_offset=np.radians(phase), system=SYS))

    def read(self, t, n=65, dwell=20e-6, cycles=1.0, pre=True, offset=0, **kw):
        """Readout gradient over `cycles` cycles per voxel; k = 0 in sample `offset` from the middle
        one, and that sample is taken at time t."""
        flat = round(n * dwell / 1e-5) * 1e-5
        g = pp.make_trapezoid("x", flat_area=cycles / self.voxel[0], flat_time=flat, system=SYS)
        shift = offset * dwell
        if pre:
            area = -g.area / 2 - shift * g.amplitude
            self.add(pp.make_trapezoid("x", area=area, system=SYS))
        # the sample at `t` lies rise + flat/2 + shift after the start of the block
        self.to(t + HARD / 2 - g.rise_time - flat / 2 - shift)
        self.add(g, pp.make_adc(n, dwell=dwell, delay=g.rise_time, system=SYS, **kw))

    def write(self, path, end=None):
        if end is not None:
            self.to(end)
        ok, errors = self.seq.check_timing()
        assert ok, errors[:3]
        used = [self.seq.rf_library.type[b[1]] for b in self.seq.block_events.values() if b[1]]
        assert used == self.uses, "PyPulseq merged pulses with different labels"
        self.seq.write(str(path))


# ---- exact propagators -------------------------------------------------------------------------

def one(t1, t2, t2star=None):
    """One pool; times in ms."""
    r = 0.0 if t2star is None else 1e3 / t2star - 1e3 / t2
    return {"n": 3, "r1": 1e3 / t1, "r2": 1e3 / t2, "r": r}


POOLS = {  # data/brain_7t.csv: m0, t2, t2star, F, kbw, r1w, r1b
    "WM": (0.71, 46, 26.8, 0.268, 5.58, 0.406, 2.0),
    "GM": (0.81, 55, 33.2, 0.096, 7.396, 0.37, 1.85),
}


def two(name):
    m0, t2, t2s, f, kbw, r1w, r1b = POOLS[name]
    return {"n": 6, "m0": m0, "r1": r1w, "r2": 1e3 / t2, "r": 1e3 / t2s - 1e3 / t2, "r1b": r1b,
            "r2b": 1 / 70e-6, "kbw": kbw, "kwb": kbw * f / (1 - f)}


def step(tissue, dur, f1=0.0, phase=0.0, off=0.0, freq=0.0):
    """Affine propagators (len(off), n+1, n+1) for constant fields. The sign of precession is that of Pulseq: a
    spin with offset +f gains phase +2 pi f t, as does a pulse with that frequency offset.
    A pulse with frequency offset `freq` is solved in its own frame and turned back at its end."""
    off = np.atleast_1d(np.asarray(off, float)) - freq
    n = tissue["n"]
    k = np.zeros((len(off), n + 1, n + 1))
    w, p = 2 * np.pi, np.radians(phase)
    bx, by, bz = w * f1 * np.cos(p), w * f1 * np.sin(p), -w * off
    for o in range(0, n, 3):
        k[:, o, o + 1], k[:, o, o + 2] = bz, -by
        k[:, o + 1, o + 2], k[:, o + 1, o] = bx, -bz
        k[:, o + 2, o], k[:, o + 2, o + 1] = by, -bx
    k[:, 0, 0] = k[:, 1, 1] = -tissue["r2"]
    k[:, 2, 2], k[:, 2, n] = -tissue["r1"], tissue["r1"]
    if n == 6:
        k[:, 3, 3] = k[:, 4, 4] = -tissue["r2b"]
        k[:, 5, 5], k[:, 5, 6] = -tissue["r1b"] - tissue["kbw"], tissue["r1b"]
        k[:, 5, 2], k[:, 2, 5] = tissue["kbw"], tissue["kwb"]
        k[:, 2, 2] -= tissue["kwb"]
    return turn(freq * dur, n) @ expm(k * dur)


def turn(cycles, n=3):
    """Precession over `cycles` (array): m -> m exp(2 pi i cycles), both pools."""
    a = -2 * np.pi * np.atleast_1d(np.asarray(cycles, float))
    r = np.tile(np.eye(n + 1), (len(a), 1, 1))
    for o in range(0, n, 3):
        r[:, o, o] = r[:, o + 1, o + 1] = np.cos(a)
        r[:, o, o + 1], r[:, o + 1, o] = np.sin(a), -np.sin(a)
    return r


def chain(*steps):
    """Product of propagators in order of time."""
    out = steps[0]
    for s in steps[1:]:
        out = s @ out
    return out


def rest(tissue):
    v = np.zeros(tissue["n"] + 1)
    v[2::3] = 1
    v[-1] = 1
    return v


def fixed(cycle):
    """Steady state of an affine map."""
    n = cycle.shape[-1] - 1
    m = np.linalg.solve(np.eye(n) - cycle[:, :n, :n], cycle[:, :n, n][..., None])[..., 0]
    return np.concatenate([m, np.ones((len(m), 1))], axis=1)


def plus(m):
    return m[..., 0] + 1j * m[..., 1]


def lorentz(tissue, n=4001):
    """Equal-weight frequencies (Hz) of the Cauchy distribution with free decay exp(-R t)."""
    u = (np.arange(n) + 0.5) / n
    return tissue["r"] / (2 * np.pi) * np.tan(np.pi * (u - 0.5))


def hard(tissue, angle, phase=0.0, off=0.0, b1=1.0, dur=HARD):
    return step(tissue, dur, b1 * angle / 360 / dur, phase, off)


# ---- coherence pathways ------------------------------------------------------------------------

def pathways(tissue, events, b0=0.0):
    """Exact signal after instantaneous pulses, from rest. M+ = sum F[q] exp(-2 pi i q.s) with
    q = (moments along x, y, z in cycles per voxel, time of free dephasing). Events: ("rf", angle,
    phase), ("free", seconds, (x, y, z)), ("adc", (kx, ky, kz)). Box voxel -> sinc, Lorentzian ->
    exp(-R |t|)."""
    f, z, out = {}, {(0, 0, 0, 0): 1.0 + 0j}, []
    neg = lambda q: tuple(-v for v in q)
    for e in events:
        if e[0] == "rf":
            a, p = np.radians(e[1]), np.exp(1j * np.radians(e[2]))
            keys = set(f) | {neg(q) for q in f} | set(z)
            g = lambda q: f.get(q, 0)
            h = lambda q: np.conj(f.get(neg(q), 0))
            f, z = (
                {q: np.cos(a / 2) ** 2 * g(q) + np.sin(a / 2) ** 2 * p**2 * h(q)
                 + 1j * p * np.sin(a) * z.get(q, 0) for q in keys},
                {q: np.cos(a) * z.get(q, 0) - np.sin(a) * (g(q) / p - h(q) * p) / 2j for q in keys},
            )
        elif e[0] == "free":
            dt, m = e[1], e[2] if len(e) > 2 else (0, 0, 0)
            e1, e2 = np.exp(-dt * tissue["r1"]), np.exp(-dt * tissue["r2"])
            move = lambda q: (*(round(v + w, 9) + 0.0 for v, w in zip(q, (*m, dt))),)
            f = {move(q): v * e2 * np.exp(2j * np.pi * b0 * dt) for q, v in f.items()}
            z = {q: v * e1 for q, v in z.items()}
            z[(0, 0, 0, 0)] = z.get((0, 0, 0, 0), 0) + 1 - e1
        else:
            k = e[1] if len(e) > 1 else (0, 0, 0)
            out.append(sum(v * np.prod(np.sinc(np.subtract(q[:3], k))) * np.exp(-tissue["r"] * abs(q[3]))
                           for q, v in f.items()))
    return out
