"""Deterministic single-pool check for the 255 feasible designs.

One isochromat has states (Mx+iMy, Mx-iMy, Mz-1, 1). The last coordinate
carries the source term in the longitudinal recovery. A free interval is
diagonal. Its phase winds forwards, backwards or not at all. In a constant
gradient every symmetric half-step has the same unknown phase. Collecting
equal powers of that phase gives a small matrix of Laurent polynomials
for an entire RF pulse. A path through the intervening gaps picks one
polynomial entry per pulse.

Average each term over *one* static position and frequency for the whole
path. This is important even across repetitions. The box and the Cauchy
characteristic functions are exact. The RF splitting and, in five designs,
an interpolation in one direction require separate convergence checks.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import benchmark_score as score
import numpy as np
from scipy import fft
from scipy.signal import fftconvolve

ORDERS = (1, -1, 0, 0)
ZERO = (-1, 0.0)  # (gradient direction, Hz across the box)
TWO_PI = 2 * np.pi


def rotations(fields, dt):
    """RF alone. Positive real RF sends +z towards -y."""
    theta = TWO_PI * dt * np.abs(fields)
    unit = np.exp(1j * np.angle(fields))
    c, s = np.cos(theta), np.sin(theta)
    m = np.zeros((len(fields), 4, 4), dtype=complex)
    m[:, 0, 0] = (1 + c) / 2
    m[:, 0, 1] = (1 - c) / 2 * unit**2
    m[:, 0, 2] = -1j * s * unit
    m[:, 1, :3] = m[:, 0, [1, 0, 2]].conj()
    m[:, 2, 0] = -0.5j * s * unit.conj()
    m[:, 2, 1] = m[:, 2, 0].conj()
    m[:, 2, 2] = c
    m[:, :3, 3] = m[:, :3, 2]
    m[:, 2, 3] -= 1
    m[:, 3, 3] = 1
    return m


def multiply(later, earlier):
    """Matrix product with linear convolution on the final axis. No wraparound."""
    n = later.shape[-1] + earlier.shape[-1] - 1
    size = fft.next_fast_len(n)
    a = fft.fft(later, size)
    b = a if earlier is later else fft.fft(earlier, size)
    c = np.einsum("...ikq,...kjq->...ijq", a, b)
    return fft.ifft(c, overwrite_x=True)[..., :n]


def repeat(m, count):
    """Equal substeps within a waveform sample, including long hard pulses."""
    if type(count) is not int or count < 1:
        raise ValueError("nonpositive repeat count")
    result = None
    while count:
        if count % 2:
            result = m if result is None else multiply(m, result)
        count //= 2
        if count:
            m = multiply(m, m)
    return result


def rf_matrix(pulse, step, task):
    """All coefficients from -2N to +2N, in units of half a time step."""
    if step < pulse.dt / 65536:
        raise ValueError("too many steps within one RF sample")
    n = round(pulse.dt / step)
    if n < 1 or abs(n * step - pulse.dt) > 1e-12 or n * len(pulse.samples) > 65536:
        raise ValueError("expected an integral number of steps per sample and at most 65536 per RF")
    fields = task["b1"] * np.exp(1j * pulse.phase) * pulse.samples
    m = rotations(fields, step)
    half = np.exp((-step / 2) * np.array([1 / task["t2"], 1 / task["t2"], 1 / task["t1"], 0]))
    m *= np.outer(half, half)
    coeff = np.zeros(m.shape + (5,), dtype=complex)
    i, j = np.indices((4, 4))
    coeff[:, i, j, 2 + np.add.outer(ORDERS, ORDERS)] = m
    level = repeat(coeff, n)
    # Multiply successive pairs. Odd tails are later in time than the next level.
    tail = None
    while len(level) > 1:
        if len(level) % 2:
            tail = level[-1] if tail is None else multiply(tail, level[-1])
            level = level[:-1]
        level = multiply(level[1::2], level[::2])
    full = level[0] if tail is None else multiply(tail, level[0])
    q = np.arange(full.shape[-1]) - full.shape[-1] // 2
    full *= np.exp(1j * np.pi * task["b0"] * step * q)
    return full


def field(cycle, p):
    """Require a constant, at most single-axis gradient throughout this pulse."""
    if not (
        np.isfinite([p.start, p.dt, p.freq, p.phase]).all()
        and p.start >= 0
        and p.dt > 0
        and p.samples.ndim == 1
        and p.samples.size
        and np.isfinite(p.samples).all()
    ):
        raise ValueError("invalid RF timing or samples")
    if p.freq:
        raise NotImplementedError("nonzero carrier frequency")
    result = ZERO
    for j, axis in enumerate(cycle.axes):
        # Check both ends of each overlapping linear segment. Ignore only
        # zero-duration jumps and rounding of event times at the boundary.
        hit = (np.minimum(axis.t[1:], p.end) - np.maximum(axis.t[:-1], p.start)) > 1e-12
        if not hit.any():
            raise ValueError("missing gradient samples")
        values = np.r_[axis.g[:-1][hit], axis.g[1:][hit]] * cycle.box[j]
        if not np.isfinite(values).all():
            raise ValueError("invalid gradient")
        if np.ptp(values) > 1e-9:
            raise NotImplementedError("gradient changes during RF")
        if values[0]:
            if result != ZERO:
                raise NotImplementedError("multiple gradient axes during RF")
            result = (j, float(values[0]))
    return result


@dataclass
class PulseMap:
    start: float
    end: float
    gradient: tuple
    coeff: np.ndarray

    def entry(self, i, j):
        # Every internal state contributes its order twice. The parity of
        # the remaining powers is fixed by the two ends of the path.
        parity = (ORDERS[i] + ORDERS[j]) % 2
        return self.coeff[i, j, parity::2]


def pulse_maps(cycle, task, step):
    maps = []
    for p in cycle.pulses:
        g = field(cycle, p)
        m = rf_matrix(p, step, task)
        start = p.start
        if maps and g == maps[-1].gradient and abs(start - maps[-1].end) < 1e-12:
            prev = maps.pop()
            m = multiply(m, prev.coeff)
            start = prev.start
        maps.append(PulseMap(start, p.end, g, m))
    return maps


def grid(n):
    """Signed delays in whole steps after removing the known parity."""
    return np.arange(n) - (n - 1) / 2


def cauchy(a, shift, rate):
    """Sum a[j] exp(-rate * abs(shift + j - middle)), for any array of shifts.

    The centre may be a half-integer. Split the sum at the cusp, then
    evaluate the two exponentials using left and right running sums.
    """
    if rate == 0:
        return np.full_like(shift, a.sum(), dtype=complex)
    mid = (len(a) - 1) / 2
    if rate * mid > 300:
        raise ValueError("frequency support too large")
    x = rate * grid(len(a))
    left = np.r_[0, np.cumsum(a * np.exp(x))]
    right = np.r_[np.cumsum((a * np.exp(-x))[::-1])[::-1], 0]
    split = np.clip(np.ceil(mid - shift), 0, len(a)).astype(int)
    # Never evaluate a growing exponential belonging to an empty sum.
    return left[split] * np.exp(rate * np.minimum(shift, mid)) + right[split] * np.exp(
        -rate * np.maximum(shift, -mid)
    )


def combine(factors):
    if not factors:
        return np.ones(1, dtype=complex)
    factors = sorted(factors, key=len)
    a = factors[0]
    for b in factors[1:]:
        a = fftconvolve(a, b)
    return a


def interpolate(n, degree):
    """Lagrange basis at the Chebyshev roots evaluated on a uniform grid."""
    angles = np.pi * (np.arange(degree) + 0.5) / degree
    nodes = np.cos(angles)
    w = np.sin(angles) * (-1) ** np.arange(degree)
    dx = np.linspace(-1, 1, n)[None, :] - nodes[:, None]
    exact = dx == 0
    table = w[:, None] / np.where(exact, 1, dx)
    table[:, exact.any(axis=0)] = exact[:, exact.any(axis=0)]
    return nodes, table / table.sum(axis=0)


def shared_direction(a, u, b, v, k, degree, basis, separated):
    """Return the coefficients of the product after box averaging on one axis.

    sinc(k + u[i] + v[j]) couples two different gradients on the same axis.
    Interpolate only the smaller shift. For each interpolation node the
    two factors separate and can be convolved. Work in short batches.
    """
    if abs(u[-1]) > abs(v[-1]):
        a, u, b, v = b, v, a, u
    if abs(u[-1]) > 5:
        raise NotImplementedError("shared-axis shift exceeds five cycles")
    if len(a) * degree > 8_000_000:
        raise ValueError("interpolation basis is too large")
    nodes, coeff = basis(len(a), degree)
    if separated:
        # The Cauchy factor was applied before this contraction.
        first = np.einsum("ni,i->n", coeff, a)
        total = 0j
        for start in range(0, degree, 8):
            rows = slice(start, start + 8)
            weight = np.sinc(k + u[-1] * nodes[rows, None] + v[None, :])
            total += np.einsum("i,ij,j->", first[rows], weight, b)
        return np.array([total])
    n = len(a) + len(b) - 1
    size = fft.next_fast_len(n)
    spec = np.zeros(size, complex)
    for start in range(0, degree, 4):
        rows = slice(start, start + 4)
        weight = np.sinc(k + u[-1] * nodes[rows, None] + v[None, :])
        p = fft.fft(a[None, :] * coeff[rows], size)
        q = fft.fft(b[None, :] * weight, size)
        spec += (p * q).sum(axis=0)
    return fft.ifft(spec)[:n]


def average(groups, delay, k, step, width, degree, basis=interpolate):
    """Integrate one path. Position is a fraction of the box width."""
    # If all possible total delays have the same sign, the exponential
    # factors into a product. In particular this avoids many long FFTs
    # for pathways carrying transverse phase across a recovery interval.
    box = np.ones(len(delay))
    if width:
        radius = (step / 2) * sum(len(a) - 1 for a in groups.values())
        if width * radius > 300:
            raise ValueError("frequency support too large")
        sign = 1 if delay.min() >= radius else -1 if delay.max() <= -radius else 0
        if sign:
            box *= np.exp(-width * np.abs(delay))
            groups = {g: a * np.exp(-sign * width * step * grid(len(a))) for g, a in groups.items()}
            width = 0.0
    static, by_axis, varying = [], {}, None
    if ZERO in groups:
        static.append(groups[ZERO])
    for (axis, g), a in groups.items():
        if axis >= 0:
            by_axis.setdefault(axis, []).append((a, grid(len(a)) * (g * step)))
    for j in range(3):
        directions = by_axis.get(j, [])
        offset = k[:, j]
        if not directions:
            box *= np.sinc(offset)
        elif len(directions) == 1:
            a, u = directions[0]
            if np.ptp(offset) < 1e-12:
                static.append(a * np.sinc(offset[0] + u))
            elif varying is None:
                varying = a, u, offset
            else:
                raise NotImplementedError("multiple sampled gradient axes")
        elif len(directions) == 2 and np.ptp(offset) < 1e-12:
            static.append(
                shared_direction(*directions[0], *directions[1], offset[0], degree, basis, not width)
            )
        else:
            raise NotImplementedError("unsupported combination of RF and readout gradients")
    if not width:
        values = np.prod([a.sum() for a in static], dtype=complex)
        merged = np.array([values])
    else:
        merged = combine(static)
    shift = delay / step
    rate = width * step
    if varying is None:
        return box * cauchy(merged, shift, rate)
    a, u, offset = varying
    # Keep one readout-dependent sinc outside the time convolution.
    total = np.empty(len(delay), complex)
    x = grid(len(a))
    batch = max(1, 262144 // len(a))
    for start in range(0, len(delay), batch):
        rows = slice(start, start + batch)
        weight = np.sinc(offset[rows, None] + u[None, :])
        if rate:
            weight = weight * cauchy(merged, shift[rows, None] + x[None, :], rate)
        else:
            weight = weight * merged[0]
        total[rows] = np.einsum("ij,j->i", weight, a)
    return box * total


def readout(cycle, maps, task, adc, step, degree, path_average=None):
    """Enumerate the affine source and subsequent coherence orders up to the ADC."""
    integrate = average if path_average is None else path_average
    history = [
        (i, r)
        for r in range(task["cycles"])
        for i, p in enumerate(maps)
        if r < task["cycles"] - 1 or p.end <= adc.times[0]
    ]
    out = np.zeros(len(adc.times), complex)
    if not history:
        return out
    width = 1 / task["t2star"] - 1 / task["t2"]

    def event(i, r, edge):
        t = getattr(maps[i], edge)
        return t + r * cycle.duration, (cycle.moment(t) + r * end_moment) * cycle.box

    end_moment = cycle.moment(cycle.duration)
    gaps = []
    end_time, end_k = event(*history[0], "end")
    for pair in history[1:]:
        time, k = event(*pair, "start")
        dt, dk = time - end_time, k - end_k
        if dt < -1e-12:
            raise ValueError("overlapping RF pulses")
        gaps.append([(q * dt, q * dk, np.exp(-dt / task["t2" if q else "t1"])) for q in ORDERS[:3]])
        end_time, end_k = event(*pair, "end")
    r = task["cycles"] - 1
    time = adc.times + r * cycle.duration - end_time
    k = (cycle.moment(adc.times) + r * end_moment) * cycle.box - end_k
    if np.min(time) < -1e-12:
        raise ValueError("readout inside RF")
    receiver = np.exp(-1j * adc.phase - time / task["t2"])
    omega = 1j * TWO_PI * task["b0"]

    # Both local caches are released once this ADC window is complete.
    basis = lru_cache(maxsize=3)(interpolate)

    @lru_cache(maxsize=24)
    def coefficients(items):
        vectors = [maps[i].entry(a, b) for i, a, b in items]
        if not width and maps[items[0][0]].gradient == ZERO:
            return np.array([np.prod([a.sum() for a in vectors])])
        return combine(vectors)

    for start in range(len(history)):
        for path in product(range(3), repeat=len(history) - start - 1):
            scalar, delay, shift = 1.0, 0.0, np.zeros(3)
            entries = {}
            prev = 3
            for j, state in enumerate((*path, 0), start=start):
                i, _ = history[j]
                entries.setdefault(maps[i].gradient, []).append((i, state, prev))
                if j < len(gaps):
                    dt, dk, w = gaps[j][state]
                    delay += dt
                    shift += dk
                    scalar *= w
                prev = state
            groups = {g: coefficients(tuple(sorted(items))) for g, items in entries.items()}
            t = time + delay
            out += scalar * np.exp(omega * t) * integrate(groups, t, k + shift, step, width, degree, basis)
    coefficients.cache_clear()
    basis.cache_clear()
    return receiver * out


def signal(cycle, task, step, degree=48, *, path_average=None):
    """Full complex samples in the final cycle. Units are s, Hz, m and equilibrium M0."""
    score.spin_task(task)
    if not np.isfinite(step) or step <= 0 or type(degree) is not int or degree < 1 or degree > 128:
        raise ValueError("invalid step or interpolation order")
    if (
        not np.isfinite(cycle.box).all()
        or np.any(cycle.box <= 0)
        or cycle.scale != 1
        or not np.isfinite(cycle.duration)
        or cycle.duration <= 0
    ):
        raise ValueError("invalid or unnormalised voxel or duration")
    if not cycle.pulses or not cycle.adcs or len(cycle.pulses) * task["cycles"] > 10:
        raise ValueError("expected an ADC and between one and ten pulses including repeats")
    if any(not np.isfinite(a.phase) or not np.size(a.times) for a in cycle.adcs):
        raise ValueError("invalid or empty ADC")
    if any(p.end > cycle.duration + 1e-12 for p in cycle.pulses):
        raise ValueError("RF exceeds cycle duration")
    times = np.concatenate([a.times for a in cycle.adcs])
    if not score.times_match(times, times) or times[-1] > cycle.duration:
        raise ValueError("invalid readout times")
    maps = pulse_maps(cycle, task, step)
    return score.vector(
        np.concatenate([readout(cycle, maps, task, a, step, degree, path_average) for a in cycle.adcs]),
        "integrated signal",
    )


STEPS = (10e-6, 5e-6, 2.5e-6, 1.25e-6, 0.625e-6)
ABS_TOL = 2e-6
SCALED_TOL = 2e-4
INTERPOLATION_TOL = 1e-10


def converged(a, b):
    change = score.compare(a, b, rotation=1.0)
    return change.absolute <= ABS_TOL and change.scaled <= SCALED_TOL


def uses_interpolation(cycle):
    keys = {field(cycle, p) for p in cycle.pulses} - {ZERO}
    return len(keys) != len({axis for axis, g in keys})


def refine(cycle, task):
    """Stop only after checking both the absolute and scaled complex changes."""
    levels = []
    for step in STEPS:
        levels.append(signal(cycle, task, step))
        if len(levels) >= 3 and converged(levels[-2], levels[-1]):
            break
    result = {"levels": np.asarray(levels)}
    if uses_interpolation(cycle):
        result["doubled"] = signal(cycle, task, step, degree=96)
    return result
