"""Slow, independent reference for the signal of one voxel in a Pulseq 1.5.0 sequence.

Monte Carlo over spins with a random position and off-resonance. Every spin is followed with the
Bloch equations (one water pool, or water plus bound pool) through one cycle, written as an affine
map; the steady state is the fixed point of that map. Physics and units: see README.md.

    simulate(path, tissue, readouts=[(time_s, (kx, ky, kz)), ...]) -> Result

Signs: dM/dt = -gamma M x B; a pulse has
phase phi + 2 pi f t; phase 0 turns +z to -y; a spin with offset +f gains phase +2 pi f t, so pulse
and spin with the same f are on resonance; the signal at k uses exp(-2 pi i k.r). Evidence: spec 1.5,
fat saturation at -3.35 ppm with +0.0841 rad/MHz, which is 2 pi 3.35 * 4 ms: phase 0 at the centre.

Inside, the code solves dM/dt = M x B with B (and k) reversed, which is the same.
"""
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.stats import qmc

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------- reading the file

def decompress(n, data):
    """Pulseq shape: if compressed, run-length coded derivative."""
    data = np.asarray(data, float)
    if len(data) == n:
        return data
    out, i = [], 0
    while i < len(data):
        out.append(data[i])
        if i + 1 < len(data) and data[i] == data[i + 1]:
            out.extend([data[i]] * (1 + int(data[i + 2])))
            i += 3
        else:
            i += 1
    if len(out) != n:
        raise ValueError("shape does not decompress to its stated length")
    return np.cumsum(out)


def read_raw(path):
    """Sections of the file as {name: [list of words per line]}; shapes decompressed."""
    sections, name = {}, None
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("["):
            name = line.strip("[]")
            sections[name] = []
        elif line:
            sections[name].append(line.split())
    known = {"VERSION", "DEFINITIONS", "BLOCKS", "RF", "TRAP", "GRADIENTS", "ADC", "SHAPES", "SIGNATURE"}
    if set(sections) - known:
        raise NotImplementedError(f"sections {set(sections) - known}")
    shapes, sid = {}, None
    for w in sections.pop("SHAPES", []):
        if w[0].lower() == "shape_id":
            sid = int(w[1])
            shapes[sid] = []
        elif w[0].lower() == "num_samples":
            shapes[sid].append(int(w[1]))
        else:
            shapes[sid].append(float(w[0]))
    shapes = {i: decompress(s[0], s[1:]) for i, s in shapes.items()}
    version = {w[0]: w[1] for w in sections["VERSION"]}
    if (version["major"], version["minor"]) != ("1", "5"):
        raise NotImplementedError(f"Pulseq version {version}")
    defs = {w[0]: w[1:] for w in sections["DEFINITIONS"]}
    return sections, defs, shapes


@dataclass
class Pulse:
    start: float        # s from the start of the cycle
    dt: float           # length of one sample; a block pulse is one sample
    samples: np.ndarray  # complex, Hz, without phase and frequency offset
    freq: float         # Hz
    phase: float        # rad

    @property
    def end(self):
        return self.start + self.dt * len(self.samples)


@dataclass
class Adc:
    times: np.ndarray
    phase: float


class Gradient:
    """Piecewise linear waveform of one axis, with its exact running integral (cycles/m)."""

    def __init__(self):
        self.t, self.g = [0.0], [0.0]

    def add(self, t, g):
        t, g = np.asarray(t, float), np.asarray(g, float)
        if t[0] < self.t[-1] - 1e-10 or np.any(np.diff(t) < -1e-12):
            raise ValueError("gradient events overlap")
        t = np.maximum(t, self.t[-1])                 # rounding only
        self.t += [self.t[-1], t[0], *t]              # zero between events
        self.g += [0.0, 0.0, *g]

    def finish(self, end):
        self.add([end, end], [0.0, 0.0])
        self.t, self.g = np.array(self.t), np.array(self.g)
        steps = np.diff(self.t) * (self.g[1:] + self.g[:-1]) / 2
        self.area = np.concatenate([[0.0], np.cumsum(steps)])
        self.first_area = np.concatenate([[0.0], np.cumsum(self._first(np.arange(len(self.t) - 1),
                                                                         np.diff(self.t)))])

    def _first(self, j, tau):
        """Integral of s g(s) ds over the first `tau` of segment j."""
        width = self.t[j + 1] - self.t[j]
        slope = np.where(width > 1e-12, (self.g[j + 1] - self.g[j]) / np.maximum(width, 1e-12), 0)
        t0, g0 = self.t[j], self.g[j]
        return t0 * g0 * tau + (t0 * slope + g0) * tau**2 / 2 + slope * tau**3 / 3

    def first(self, t):
        """Running integral of t g(t) dt (cycles s/m): the first moment about the cycle start."""
        j = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        return self.first_area[j] + self._first(j, t - self.t[j])

    def moment(self, t):
        j = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        width = self.t[j + 1] - self.t[j]
        slope = np.where(width > 1e-12, (self.g[j + 1] - self.g[j]) / np.maximum(width, 1e-12), 0)
        tau = t - self.t[j]
        return self.area[j] + self.g[j] * tau + slope * tau**2 / 2


class Cycle:
    """Timeline of one cycle. Reads the raw text, and checks every event against PyPulseq."""

    def __init__(self, path, span=None):
        sec, defs, shapes = read_raw(path)
        rf_raster = float(defs["RadiofrequencyRasterTime"][0])
        g_raster = float(defs["GradientRasterTime"][0])
        block_raster = float(defs["BlockDurationRaster"][0])
        size = np.array(defs["VoxelSize"], float)
        span = np.array(defs.get("VoxelSpan", [1, 1, 1]) if span is None else span, float)
        self.box, self.scale = size * span, float(np.prod(span))
        rf = {w[0]: w[1:] for w in sec.get("RF", [])}
        trap = {w[0]: [float(x) for x in w[1:]] for w in sec.get("TRAP", [])}
        grad = {w[0]: [float(x) for x in w[1:]] for w in sec.get("GRADIENTS", [])}
        adc = {w[0]: [float(x) for x in w[1:]] for w in sec.get("ADC", [])}
        self.pulses, self.adcs, axes = [], [], [Gradient() for _ in range(3)]
        t = 0.0
        for w in sec["BLOCKS"]:
            length = int(w[1]) * block_raster
            if w[7] != "0":
                raise NotImplementedError("extensions")
            if w[2] != "0":
                p = self._pulse(rf[w[2]], shapes, rf_raster, t)
                self._inside(p.end, t + length)
                self.pulses.append(p)
            for axis, gid in zip(axes, w[3:6]):
                if gid != "0":
                    tt, g = self._gradient(trap, grad, gid, shapes, g_raster)
                    self._inside(t + tt[-1], t + length)
                    axis.add(t + tt, g)
            if w[6] != "0":
                num, dwell, delay, *offsets = adc[w[6]]
                if any(offsets[i] != 0 for i in (0, 1, 2, 4)):
                    raise NotImplementedError("ADC frequency, ppm or phase shape")
                times = t + delay * 1e-6 + (np.arange(int(num)) + 0.5) * dwell * 1e-9
                self._inside(times[-1], t + length)
                self.adcs.append(Adc(times, offsets[3]))
            t += length
        self.duration = t
        for axis in axes:
            axis.finish(t)
        self.axes = axes
        for a, b in zip(self.pulses, self.pulses[1:]):
            if b.start < a.end - 1e-10:
                raise ValueError("pulses overlap")
        for a in self.adcs:
            if any(p.start < a.times[-1] and p.end > a.times[0] for p in self.pulses):
                raise NotImplementedError("pulse during a readout")
        self._check_against_pypulseq(path)

    @staticmethod
    def _inside(end, block_end):
        if end > block_end + 1e-9:
            raise ValueError("event is longer than its block")

    @staticmethod
    def _pulse(w, shapes, raster, t0):
        amp, (mag, pha, tid) = float(w[0]), (int(x) for x in w[1:4])
        delay, f_ppm, p_ppm, freq, phase = (float(x) for x in w[5:10])
        if f_ppm or p_ppm:
            raise NotImplementedError("pulse offsets in ppm")
        s = amp * shapes[mag] * np.exp(1j * TWO_PI * shapes[pha])
        n = len(s)
        if tid == 0:
            dt = raster
        elif tid < 0:
            raise NotImplementedError("oversampled pulse")
        else:
            tt = shapes[tid] * raster
            if n == 2 and tt[0] == 0 and s[0] == s[1]:
                s, dt = s[:1], tt[1]                       # block pulse
            else:                                          # samples at the centre of equal steps
                dt = 2 * tt[0]
                if dt <= 0 or not np.allclose(tt, (np.arange(n) + 0.5) * dt, atol=1e-9, rtol=0):
                    raise NotImplementedError("pulse with uneven time samples")
        return Pulse(t0 + delay * 1e-6, dt, s, freq, phase)

    @staticmethod
    def _gradient(trap, grad, gid, shapes, raster):
        if gid in trap:
            amp, rise, flat, fall, delay = trap[gid]
            return (delay + np.cumsum([0, rise, flat, fall])) * 1e-6, amp * np.array([0, 1, 1, 0])
        amp, first, last, sid, tid, delay = grad[gid]
        g = amp * shapes[int(sid)]
        if tid > 0:
            return delay * 1e-6 + shapes[int(tid)] * raster, g
        step = raster if tid == 0 else raster / 2
        shift = 0.5 if tid == 0 else 1.0
        tt = (np.arange(len(g)) + shift) * step
        tt = np.concatenate([[0], tt, [tt[-1] + shift * step]])
        return delay * 1e-6 + tt, np.concatenate([[first], g, [last]])

    def _check_against_pypulseq(self, path):
        """Two readers must agree. Known and allowed: PyPulseq gives a pulse with centred samples
        a length (shape_dur) that misses the last half sample; only the samples are compared."""
        import pypulseq as pp
        seq = pp.Sequence()
        seq.read(str(path))
        t, pulses, adcs = 0.0, iter(self.pulses), iter(self.adcs)
        for i in seq.block_events:
            b = seq.get_block(i)
            if b.rf is not None:
                p, r = next(pulses), b.rf
                n = len(p.samples)
                own = np.repeat(p.samples, 2) if n == 1 else p.samples
                tt = np.array([0, p.dt]) if n == 1 else (np.arange(n) + 0.5) * p.dt
                assert np.allclose(r.signal, own, rtol=1e-6, atol=1e-6)
                assert np.allclose(r.t, tt, atol=1e-9) and abs(t + r.delay - p.start) < 1e-9
                assert (r.freq_offset, r.phase_offset) == (p.freq, p.phase)
            for axis, g in zip(self.axes, (b.gx, b.gy, b.gz)):
                if g is not None:
                    end = t + b.block_duration
                    area = axis.moment(end) - axis.moment(t)
                    assert abs(area - g.area) < 1e-6 * max(1, abs(g.area)) + 1e-4
            if b.adc is not None:
                a = next(adcs)
                first = t + b.adc.delay + b.adc.dwell / 2
                assert abs(a.times[0] - first) < 1e-9 and a.phase == b.adc.phase_offset
                assert len(a.times) == b.adc.num_samples
            t += b.block_duration
        assert abs(t - self.duration) < 1e-8
        assert next(pulses, None) is None and next(adcs, None) is None

    def moment(self, t):
        return np.stack([a.moment(np.asarray(t, float)) for a in self.axes], axis=-1)

    def first(self, t):
        return np.stack([a.first(np.asarray(t, float)) for a in self.axes], axis=-1)

    def knots(self, t0, t1):
        """Times strictly between t0 and t1 where a gradient changes its slope."""
        every = np.unique(np.concatenate([a.t for a in self.axes]))
        return every[(every > t0 + 1e-12) & (every < t1 - 1e-12)]


# ---------------------------------------------------------------- tissue and spins

class Tissue:
    """Pool 0 is water, pool 1 (optional) is bound. State: x, y, z per pool, and a constant 1."""

    def __init__(self, t):
        one, two = {"t1", "t2"}, {"r1_water", "r1_bound", "t2_water", "t2_bound",
                                  "k_bound_to_water", "bound_fraction"}
        keys = set(t) - {"t2star"}
        if keys == one:
            self.t2 = np.array([t["t2"]])
            self.rate = np.array([[-1 / t["t1"]]])
        elif keys == two:
            self.t2 = np.array([t["t2_water"], t["t2_bound"]])
            kbw = t["k_bound_to_water"]
            kwb = kbw * t["bound_fraction"] / (1 - t["bound_fraction"])
            self.rate = np.array([[-t["r1_water"] - kwb, kwb], [kbw, -t["r1_bound"] - kbw]])
        else:
            raise ValueError(f"tissue needs exactly {one} or {two}, and t2star")
        self.pools = len(self.t2)
        self.width = 1 / t["t2star"] - 1 / self.t2[0] if t.get("t2star") else 0.0  # rad/s
        if self.width < -1e-9:
            raise ValueError("T2* is longer than T2")

    def relax(self, dt):
        """Transverse factor per pool, and the matrix E in z - 1 -> E (z - 1)."""
        val, vec = np.linalg.eig(self.rate)
        ez = (vec * np.exp(val * dt)) @ np.linalg.inv(vec)
        return np.exp(-dt / self.t2), ez.real


SOBOL_BITS = 52
_SOBOL_PLAIN = qmc.Sobol(4, scramble=False, bits=SOBOL_BITS)._sv.copy()   # direction numbers
_POWERS = np.uint64(1) << np.arange(SOBOL_BITS, dtype=np.uint64)


def sobol(n, rng, d=4):
    """The points of `qmc.Sobol(d, scramble=True, bits=52, rng=rng).random(n)`, bit for bit, for n a
    power of two, in a third of the time: the same random numbers, the linear matrix scramble with
    a parity count per bit, and the points in Gray-code order by reflection."""
    rng = rng.spawn(1)[0]                            # as scipy does
    shift = rng.integers(0, 2, size=(d, SOBOL_BITS), dtype=np.uint64) @ _POWERS
    ltm = np.tril(rng.integers(0, 2, size=(d, SOBOL_BITS, SOBOL_BITS), dtype=np.uint64))
    ltm[:, np.arange(SOBOL_BITS), np.arange(SOBOL_BITS)] = 1
    rows = ltm @ _POWERS[::-1]
    odd = np.bitwise_count(rows[:, :, None] & _SOBOL_PLAIN[:d, None, :]) & np.uint8(1)
    sv = (odd.astype(np.uint64) * _POWERS[::-1, None]).sum(axis=1)
    x = shift[None, :]
    for k in range((n - 1).bit_length()):
        x = np.concatenate([x, x[::-1] ^ sv[:, k]])
    return x[:n] * (1.0 / 2**SOBOL_BITS)


def draw_spins(n, box, width, rng):
    """Scrambled Sobol points -> positions, frequency (Hz) and weight.

    The quantile of the Lorentzian is u = v^2 (3 - 2v) with v uniform, and the weight is du/dv.
    The wings are thus sampled far more often than they occur: with n points the outermost spin has
    a tail probability near 3/n^2 instead of 1/n. Weights stay below 1.5."""
    v = sobol(n, rng)
    r = (v[:, :3] - 0.5) * box
    if width <= 0:
        return r, np.zeros(n), np.ones(n)
    side = np.clip(np.minimum(v[:, 3], 1 - v[:, 3]), 1e-12, 0.5)
    u = side**2 * (3 - 2 * side)                      # probability beyond this frequency
    f = np.where(v[:, 3] < 0.5, -1, 1) * width / TWO_PI / np.tan(np.pi * u)
    return r, f, 6 * side * (1 - side)


# ---------------------------------------------------------------- motion

def free(m, tissue, dt, angle):
    """Free precession: state m (spins, dim, columns) over dt, transverse phase `angle` per spin."""
    e2, ez = tissue.relax(dt)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    out = np.empty_like(m)
    for p in range(tissue.pools):
        x, y = m[:, 3 * p], m[:, 3 * p + 1]
        out[:, 3 * p] = e2[p] * (c * x - s * y)
        out[:, 3 * p + 1] = e2[p] * (s * x + c * y)
        out[:, 3 * p + 2] = (1 - ez[p].sum()) * m[:, -1]
        for q in range(tissue.pools):
            out[:, 3 * p + 2] += ez[p, q] * m[:, 3 * q + 2]
    out[:, -1] = m[:, -1]
    return out


def rotate_z(m, tissue, angle):
    c, s = np.cos(angle), np.sin(angle)
    out = m.copy()
    for p in range(tissue.pools):
        out[:, 3 * p] = c * m[:, 3 * p] - s * m[:, 3 * p + 1]
        out[:, 3 * p + 1] = s * m[:, 3 * p] + c * m[:, 3 * p + 1]
    return out


def constant_pulse(tissue, field, offset, dt):
    """Map of a pulse with constant field: matrix exponential of the Bloch generator."""
    dim = 3 * tissue.pools + 1
    a = np.zeros((len(offset), dim, dim))
    bx, by = TWO_PI * field.real, TWO_PI * field.imag
    bz = TWO_PI * offset
    for p in range(tissue.pools):
        x, y, z = 3 * p, 3 * p + 1, 3 * p + 2
        a[:, x, x] = a[:, y, y] = -1 / tissue.t2[p]
        a[:, x, y], a[:, y, x] = bz, -bz              # dM/dt = M x B
        a[:, y, z], a[:, z, y] = bx, -bx
        a[:, x, z], a[:, z, x] = -by, by
        for q in range(tissue.pools):
            a[:, z, 3 * q + 2] += tissue.rate[p, q]
        a[:, z, -1] = -tissue.rate[p].sum()
    a *= dt
    if dim == 7:
        # Stacked 8 x 8 products are nearly twice as fast as 7 x 7 ones in numpy. A row and column
        # of zeros add an inert coordinate: the exponential of the 7 x 7 block stays the same.
        a = np.pad(a, ((0, 0), (0, 1), (0, 1)))
    # Scaling and squaring, per spin: a spin far in the wing of the line needs many squarings,
    # most need few. Spins are sorted by that number, so each squaring works on a leading block.
    norm = np.abs(a).sum(axis=2).max(axis=1)
    with np.errstate(divide="ignore"):
        squarings = np.maximum(0, np.ceil(np.log2(norm / 0.25))).astype(int)
    order = np.argsort(-squarings, kind="stable")
    a, squarings = a[order], squarings[order]
    a /= (2.0**squarings)[:, None, None]
    out = taylor(a)
    for j in range(1, squarings[0] + 1 if len(squarings) else 1):
        n = np.searchsorted(-squarings, -j, side="right")
        out[:n] = out[:n] @ out[:n]
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return np.ascontiguousarray(out[back, :dim, :dim])


def taylor(a):
    """The Taylor series of exp(a) up to a^10 / 10!, with five products instead of ten
    (Paterson-Stockmeyer): the terms in groups of three, in powers of a^3."""
    eye = np.eye(a.shape[-1])
    a2 = a @ a
    a3 = a2 @ a
    c = [1 / math.factorial(k) for k in range(11)]
    group = [c[k] * eye + c[k + 1] * a + c[k + 2] * a2 for k in (0, 3, 6)]
    out = c[9] * eye + c[10] * a
    for g in reversed(group):
        out = out @ a3 + g
    return out


class Spinor:
    """Product of rotations as a pair of complex numbers (Cayley-Klein) per spin."""

    def __init__(self, n):
        self.a, self.b = np.ones(n, complex), np.zeros(n, complex)

    def turn(self, field, offset, dt):
        """Exact rotation of dM/dt = M x B for a constant field (Hz) during dt."""
        wx, wy, wz = TWO_PI * dt * field.real, TWO_PI * dt * field.imag, TWO_PI * dt * offset
        theta = np.sqrt(wz * wz + (wx * wx + wy * wy + 1e-30))
        half = theta / 2
        s = np.sin(half) / theta
        a = np.empty(len(half), complex)
        a.real, a.imag = np.cos(half), s * wz
        self.then(a, s * (1j * wx - wy))

    def then(self, a, b):
        self.a, self.b = a * self.a - np.conj(b) * self.b, b * self.a + np.conj(a) * self.b

    def matrix(self):
        w, x, y, z = self.a.real, -self.b.imag, self.b.real, -self.a.imag   # quaternion
        xx, yy, zz, xy, xz, yz = x * x, y * y, z * z, x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return ((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)),
                (2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)),
                (2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)))


def product(r, m):
    """3 x 3 matrix (tuple of arrays per spin) times m[component, column, spin]."""
    return np.stack([r[i][0] * m[0] + r[i][1] * m[1] + r[i][2] * m[2] for i in range(3)])


SLOW_STEP = 10e-6     # s; relaxation of water and exchange are split off at this interval
BOUND_STEP = 2e-6     # s; same for the transverse decay of the bound pool


def shaped_pulse(tissue, steps, dt, offsets, n, state=None):
    """Map of a pulse as a product of steps: half relaxation, exact rotation, half relaxation.

    Call offsets(j) once per step, in order, since it can advance a random walk.
    For a moving spin propagate only its current state."""
    pools, dim = tissue.pools, 3 * tissue.pools + 1
    if state is None:
        state = np.broadcast_to(np.eye(dim), (n, dim, dim))
    columns = state.shape[-1]
    m = state[:, :-1].reshape(n, pools, 3, columns).transpose(2, 1, 3, 0).copy()
    inner = max(1, int(BOUND_STEP / dt + 1e-6)) if pools == 2 else len(steps)
    outer = max(1, int(SLOW_STEP / dt + 1e-6))

    def relax(duration):                              # water x, y; z of both pools with exchange
        e2, ez = tissue.relax(duration)
        m[:2, 0] *= e2[0]
        m[2] = np.tensordot(ez, m[2], 1)
        m[2, :, -1] += (1 - ez.sum(axis=1))[:, None]

    for first in range(0, len(steps), outer):
        group = range(first, min(first + outer, len(steps)))
        relax(len(group) * dt / 2)
        water = Spinor(n)
        bound = np.broadcast_to(np.eye(3)[..., None], (3, 3, n)).copy()
        for start in group[::inner]:
            part, some = Spinor(n), range(start, min(start + inner, group[-1] + 1))
            for j in some:
                part.turn(steps[j], offsets(j), dt)
            if pools == 2:                            # x, y of the bound pool decay quickly
                decay = np.exp(-len(some) * dt / 2 / tissue.t2[1])
                bound[:2] *= decay
                bound = product(part.matrix(), bound)
                bound[:2] *= decay
            water.then(part.a, part.b)
        m[:, 0] = product(water.matrix(), m[:, 0])
        if pools == 2:
            m[:, 1] = product(bound, m[:, 1])
        relax(len(group) * dt / 2)
    out = np.empty_like(state)
    out[:, :-1] = m.transpose(3, 1, 0, 2).reshape(n, 3 * pools, columns)
    out[:, -1] = state[:, -1]
    return out


class Voxel:
    """A few replicates (independent sets of `per` spins) that go through the cycle together."""

    def __init__(self, cycle, tissue, b1, b0, max_step, per, rngs, *, points=None):
        self.cyc, self.tis, self.b1, self.max_step = cycle, tissue, -b1, max_step
        if points is None:
            draws = [draw_spins(per, cycle.box, tissue.width, rng) for rng in rngs]
            r, f, self.w = (np.concatenate(x) for x in zip(*draws))
        else:
            # Explicit positions in metres, offsets in Hz and quadrature weights.
            r, f, self.w = points
            if r.shape != (per, 3) or f.shape != (per,) or self.w.shape != (per,):
                raise ValueError("one position, frequency and weight per point required")
        self.r, self.off = -r, -(f + b0)   # B is reversed, here and in b1
        self.maps, self.keys = {}, []
        for p in cycle.pulses:
            self.keys.append(self._build(p))

    def angle(self, t0, t1):
        dk = self.cyc.moment(t1) - self.cyc.moment(t0)
        return -TWO_PI * (self.off * (t1 - t0) + self.r @ dk)

    def _build(self, p):
        """Map of pulse p in the frame that turns with its phase and frequency offset."""
        n = len(p.samples)
        edges = p.start + p.dt * np.arange(n + 1)
        g = np.diff(self.cyc.moment(edges), axis=0) / p.dt
        ends = np.concatenate([[p.start], p.start + p.dt * n * np.array([1 / 3, 2 / 3, 1])])
        thirds = np.diff(self.cyc.moment(ends), axis=0) * 3 / (p.dt * n)
        block = n == 1 and np.ptp(thirds, axis=0).max() < 0.02
        steady = np.ptp(g, axis=0).max() < 0.02       # gradient is constant during the pulse
        fine = not block and not (steady and self.tis.pools == 1)
        sub = int(np.ceil(p.dt / self.max_step - 1e-9)) if fine else 1
        if sub > 1:
            edges = p.start + p.dt / sub * np.arange(n * sub + 1)
            g = np.diff(self.cyc.moment(edges), axis=0) / (p.dt / sub)
        g = np.round(g, 2)                            # Hz/m; below 1e-4 Hz over a voxel
        key = (p.samples.tobytes(), p.dt, p.freq, g.tobytes())
        if key not in self.maps:
            fields = self.b1 * p.samples
            base = self.off + p.freq
            if block:
                q = constant_pulse(self.tis, fields[0], base + self.r @ g[0], p.dt)
            elif steady:
                off = base + self.r @ g[0]
                q = shaped_pulse(self.tis, np.repeat(fields, sub), p.dt / sub, lambda j: off, len(base))
            else:
                q = shaped_pulse(self.tis, np.repeat(fields, sub), p.dt / sub,
                                 lambda j: base + self.r @ g[j], len(base))
            self.maps[key] = q
        return key

    def through_pulse(self, m, i):
        p = self.cyc.pulses[i]
        m = self.maps[self.keys[i]] @ rotate_z(m, self.tis, -p.phase)
        return rotate_z(m, self.tis, p.phase + TWO_PI * p.freq * (p.end - p.start))

    def run(self, m, look=lambda i, t, m: None):
        """One cycle; `look` sees the state after pulse i-1 (at time t), before pulse i."""
        t = 0.0
        for i, p in enumerate(self.cyc.pulses):
            look(i, t, m)
            m = self.through_pulse(free(m, self.tis, p.start - t, self.angle(t, p.start)), i)
            t = p.end
        look(len(self.cyc.pulses), t, m)
        return free(m, self.tis, self.cyc.duration - t, self.angle(t, self.cyc.duration))

    def start_state(self, cycles):
        """State at the start of the last cycle."""
        n, dim = len(self.off), 3 * self.tis.pools + 1
        rest = np.zeros((n, dim, 1))
        rest[:, 2::3] = 1
        rest[:, -1] = 1
        if cycles is not None:
            for _ in range(cycles - 1):
                rest = self.run(rest)
            return rest
        a = self.run(np.broadcast_to(np.eye(dim), (n, dim, dim)).copy())
        rest[:, :-1] = np.linalg.solve(np.eye(dim - 1) - a[:, :-1, :-1], a[:, :-1, -1:])
        return rest

    def transverse(self, m, t0, times):
        """Weighted x + iy per spin at each time (spins, times) after free precession from t0."""
        xy = (m[:, 0, 0] + 1j * m[:, 1, 0]) * self.w
        times = np.asarray(times)
        dk = self.cyc.moment(times) - self.cyc.moment(t0)
        ph = np.outer(self.off, times - t0)
        ph += self.r @ dk.T
        ph *= -TWO_PI
        # cos and sin into one array, and the decay per time only: a third faster than exp of a
        # complex array, and the same to the last bits.
        out = np.empty(ph.shape, complex)
        np.cos(ph, out=out.real)
        np.sin(ph, out=out.imag)
        out *= np.exp(-(times - t0) / self.tis.t2[0])
        out *= xy[:, None]
        return out

    def raw_signal(self, m, t0, times):
        """Plain mean over the spins at many times. Under a constant gradient the time course is a
        power series per spin, and the sum is a matrix product of two short tables."""
        block = 32
        k = self.cyc.moment(times)
        if len(times) < 2 * block or np.abs(np.diff(k, 2, axis=0)).max() > 1e-6:
            return self.transverse(m, t0, times).mean(axis=0)
        coarse = self.transverse(m, t0, times[::block])
        fine = self.transverse(np.array([[1.0], [0.0]])[None] / self.w[:, None, None], times[0],
                               times[:block])
        return (coarse.T @ fine).ravel()[:len(times)] / len(self.w)


class Moving(Voxel):
    """Spins that flow and diffuse, followed through time from rest for a number of cycles.

    The conventions are those of `vlab`: without diffusion a spin is at its drawn
    place when the last cycle starts, and before that it came from upstream at `velocity` (m/s).
    A diffusing spin starts its random walk at the start of the first cycle. A readout takes off the
    phase of the place where the spin is at that moment.

    The route differs from `vlab` on purpose. `vlab` draws the displacement and the phase of every
    free interval at once, as two correlated normal numbers. Here the walk is taken step by step:
    where any gradient is on, in steps of at most `walk_step`, with the place in between taken on a
    straight line. In free intervals the phase from flow follows exactly from the initial position
    times the area plus the velocity times the first moment.

    Under a gradient, integrate the RF field along the trajectory in each cycle. Elsewhere
    the pulse map is independent of position and one displacement for its duration suffices."""

    def __init__(self, cycle, tissue, b1, b0, max_step, per, rngs, velocity, diffusion, walk_step):
        super().__init__(cycle, tissue, b1, b0, max_step, per, rngs)
        self.v = -np.asarray(velocity, float)          # B is reversed, so is every place
        self.d, self.walk_step = float(diffusion), walk_step
        self.walk = np.random.default_rng([int(r.integers(2**32)) for r in rngs])
        self.walked = np.zeros_like(self.r)             # where the walk has taken each spin

    def _build(self, p):
        # Check both halves of each linear segment. Even a zero-area ramp can change the pulse.
        ends = np.r_[p.start, self.cyc.knots(p.start, p.end), p.end]
        times = np.sort(np.r_[ends, (ends[1:] + ends[:-1]) / 2])
        if np.any(np.diff(self.cyc.moment(times), axis=0)):
            return None
        return super()._build(p)

    def moving_pulse(self, m, i, shift):
        p = self.cyc.pulses[i]
        if self.keys[i] is not None:
            if self.d:
                self.walked += np.sqrt(2 * self.d * (p.end - p.start)) * self.walk.standard_normal(
                    self.r.shape)
            return self.through_pulse(m, i)

        limit = min(self.max_step, self.walk_step) if self.d else self.max_step
        sub = max(1, math.ceil(p.dt / limit - 1e-9))
        dt = p.dt / sub
        fields = np.repeat(self.b1 * p.samples, sub)
        edges = p.start + dt * np.arange(len(fields) + 1)
        gradients = np.diff(self.cyc.moment(edges), axis=0) / dt
        base = self.off + p.freq
        sigma = np.sqrt(2 * self.d * dt)

        def offsets(j):
            # Midpoint of this straight segment of the walk, including all earlier cycles.
            here = self.place(shift + edges[j] + dt / 2)
            if self.d:
                step = sigma * self.walk.standard_normal(self.r.shape)
                here += step / 2
                self.walked += step
            return base + here @ gradients[j]

        m = shaped_pulse(self.tis, fields, dt, offsets, len(base), rotate_z(m, self.tis, -p.phase))
        return rotate_z(m, self.tis, p.phase + TWO_PI * p.freq * (p.end - p.start))

    def place(self, since):
        """Place of every spin, `since` seconds after the start of the last cycle."""
        return self.r + since * self.v + self.walked

    def pieces(self, t0, t1):
        """Steps from t0 to t1: at every change of a gradient, and finer where one is on."""
        edges = np.concatenate([[t0], self.cyc.knots(t0, t1), [t1]])
        out = []
        for a, b in pairwise(edges):
            k = self.cyc.moment([a, (a + b) / 2, b])
            on = np.abs(np.diff(k, axis=0)).max() > 0      # a straight piece of g is zero if both
            n = int(np.ceil((b - a) / self.walk_step - 1e-9)) if on and self.d > 0 else 1
            out += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
        return out

    def drift(self, m, shift, t0, t1):
        """Free precession from t0 to t1."""
        for a, b in self.pieces(t0, t1):
            h = b - a
            if h <= 0:
                continue
            dk = self.cyc.moment(b) - self.cyc.moment(a)
            moment1 = self.cyc.first(b) - self.cyc.first(a) - a * dk   # about the start of the piece
            step = np.sqrt(2 * self.d * h) * self.walk.standard_normal(self.r.shape) if self.d else 0
            phase = self.place(shift + a) @ dk + (self.v + step / h) @ moment1
            m = free(m, self.tis, h, -TWO_PI * (self.off * h + phase))
            self.walked = self.walked + step
        return m

    def cycle(self, m, number, cycles, stops=(), look=lambda t, m, place: None):
        """One cycle, number `number` of `cycles`; `stops` are times at which `look` is called."""
        shift = (number - (cycles - 1)) * self.cyc.duration
        stops = np.asarray(stops, float)

        def free_to(m, t0, t1):
            inside = np.unique(stops[(stops > t0) & (stops <= t1)])
            for a, b in zip([t0, *inside], [*inside, t1]):
                m = self.drift(m, shift, a, b)
                if b in inside:
                    look(b, m, self.place(shift + b))
            return m

        t = 0.0
        for i, p in enumerate(self.cyc.pulses):
            m = self.moving_pulse(free_to(m, t, p.start), i, shift)
            t = p.end
        return free_to(m, t, self.cyc.duration)


# ---------------------------------------------------------------- the calculation

@dataclass
class Result:
    signal: np.ndarray     # complex, per readout; multiply by m0 yourself
    se: np.ndarray         # standard error of the complex number (root of both variances)
    peak: np.ndarray       # per ADC event: largest |raw voxel signal| over its samples
    peak_time: np.ndarray  # s
    adc_start: np.ndarray  # s, first sample
    replicates: np.ndarray  # signal per replicate


def simulate(path, tissue, b1=1.0, b0=0.0, readouts=(), cycles=None, spins=32768, seed=0,
             replicates=16, max_step=2e-6, peaks=True, velocity=(0.0, 0.0, 0.0), diffusion=0.0,
             walk_step=1e-5, span=None):
    """See the top of this file. tissue: {t1, t2, t2star} or {r1_water, r1_bound, t2_water, t2_bound,
    k_bound_to_water, bound_fraction, t2star}, in s and 1/s. cycles=None: steady state.
    velocity in m/s and diffusion in m^2/s, as in `Moving`; either needs `cycles`."""
    cyc, tis = Cycle(path, span=span), Tissue(tissue)
    if np.any(velocity) or diffusion:
        if cycles is None:
            raise ValueError("motion needs a number of cycles")
        return _moving(cyc, tis, b1, b0, readouts, cycles, spins, seed, replicates, max_step, peaks,
                       velocity, diffusion, walk_step)
    per = spins // replicates
    if per < 2 or per & (per - 1) or per * replicates != spins:
        raise ValueError("spins / replicates must be a power of two")
    if cycles is not None and cycles < 1:
        raise ValueError("cycles must be at least 1")
    where = []
    for t, _ in readouts:
        hit = [a for a in cyc.adcs if a.times[0] - 1e-6 <= t <= a.times[-1] + 1e-6]
        if len(hit) != 1 or any(p.start < t < p.end for p in cyc.pulses):
            raise ValueError(f"readout at {t} s is not in one ADC event")
        where.append(hit[0])
    starts = np.array([p.start for p in cyc.pulses])
    parts, raw = [], []
    rngs = np.random.default_rng(seed).spawn(replicates)
    together = max(1, 4096 // per)                    # replicates per batch, for the cache
    for batch in (rngs[i:i + together] for i in range(0, replicates, together)):
        vox = Voxel(cyc, tis, b1, b0, max_step, per, batch)
        sig = np.zeros((len(batch), len(readouts)), complex)
        adc_sig = [None] * len(cyc.adcs)

        def look(i, t0, m):
            for j, (t, k) in enumerate(readouts):
                if np.searchsorted(starts, t) == i:
                    back = np.exp(1j * TWO_PI * (vox.r @ np.asarray(k, float)))
                    xy = vox.transverse(m, t0, [t])[:, 0] * back * np.exp(-1j * where[j].phase)
                    sig[:, j] = xy.reshape(len(batch), per).mean(axis=1)
            for j, a in enumerate(cyc.adcs):
                if peaks and np.searchsorted(starts, a.times[0]) == i:
                    adc_sig[j] = vox.raw_signal(m, t0, a.times)

        vox.run(vox.start_state(cycles), look)
        parts.append(sig * cyc.scale)
        raw.append([len(batch) / replicates * a for a in adc_sig] if peaks else [])
    parts = np.concatenate(parts)
    se = np.sqrt(parts.var(axis=0, ddof=1) / replicates)
    peak, when = [], []
    for j, a in enumerate(cyc.adcs if peaks else []):
        mag = np.abs(np.sum([r[j] for r in raw], axis=0)) * cyc.scale
        peak.append(mag.max())
        when.append(a.times[mag.argmax()])
    return Result(parts.mean(axis=0), se, np.array(peak), np.array(when),
                  np.array([a.times[0] for a in cyc.adcs]), parts)


def _readout_events(cyc, readouts, cycles=1):
    where = []
    for t, _ in readouts:
        hit = [a for a in cyc.adcs if a.times[0] - 1e-6 <= t <= a.times[-1] + 1e-6]
        if len(hit) != 1 or any(p.start < t < p.end for p in cyc.pulses):
            raise ValueError(f"readout at {t} s is not in one ADC event")
        where.append(hit[0])
    if cycles < 1:
        raise ValueError("cycles must be at least 1")
    return where


def _moving(cyc, tis, b1, b0, readouts, cycles, spins, seed, replicates, max_step, peaks, velocity,
            diffusion, walk_step):
    """`simulate` for spins that move: each batch of replicates is followed in time."""
    per = spins // replicates
    if per < 2 or per & (per - 1) or per * replicates != spins:
        raise ValueError("spins / replicates must be a power of two")
    where = _readout_events(cyc, readouts, cycles)
    samples = np.concatenate([a.times for a in cyc.adcs]) if peaks and cyc.adcs else np.zeros(0)
    stops = np.concatenate([[t for t, _ in readouts], samples])
    parts, raw = [], np.zeros(len(samples), complex)
    rngs = np.random.default_rng(seed).spawn(replicates)
    together = max(1, 4096 // per)
    for batch in (rngs[i:i + together] for i in range(0, replicates, together)):
        vox = Moving(cyc, tis, b1, b0, max_step, per, batch, velocity, diffusion, walk_step)
        sig = np.zeros((len(batch), len(readouts)), complex)
        samples_in_batch = np.zeros_like(raw)
        dim = 3 * tis.pools + 1
        m = np.zeros((len(vox.off), dim, 1))
        m[:, 2::3] = 1
        m[:, -1] = 1

        def look(t, m, place):
            xy = (m[:, 0, 0] + 1j * m[:, 1, 0]) * vox.w
            for j, (when, k) in enumerate(readouts):
                if abs(when - t) < 1e-12:
                    back = np.exp(1j * TWO_PI * (place @ np.asarray(k, float)) - 1j * where[j].phase)
                    sig[:, j] = (xy * back).reshape(len(batch), per).mean(axis=1)
            # ADC times are in stops verbatim. A requested echo may differ by
            # one rounding step, or a stop may also be the end of an interval.
            # Count the actual ADC sample only once in each batch of spins.
            samples_in_batch[samples == t] = xy.sum() / spins

        for number in range(cycles):
            last = number == cycles - 1
            m = vox.cycle(m, number, cycles, stops if last else (), look)
        raw += samples_in_batch
        parts.append(sig * cyc.scale)
    parts = np.concatenate(parts)
    se = np.sqrt(parts.var(axis=0, ddof=1) / replicates)
    peak, when, start = [], [], 0
    for a in cyc.adcs if peaks else []:
        mag = np.abs(raw[start:start + len(a.times)]) * cyc.scale
        peak.append(mag.max())
        when.append(a.times[mag.argmax()])
        start += len(a.times)
    return Result(parts.mean(axis=0), se, np.array(peak), np.array(when),
                  np.array([a.times[0] for a in cyc.adcs]), parts)
