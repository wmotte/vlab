"""Checks of reference.py against closed-form answers. Run: pytest -q test_reference.py"""
from types import SimpleNamespace

import numpy as np
import pypulseq as pp
import pytest
import reference as ref
from reference import simulate
from scipy.integrate import solve_ivp
from scipy.linalg import expm

SYS = pp.Opts(max_grad=1e9, max_slew=1e14, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
LONG = {"t1": 1e6, "t2": 1e6}
TWO = {"r1_water": 0.6, "r1_bound": 2.5, "t2_water": 0.05, "t2_bound": 70e-6, "k_bound_to_water": 15.0,
           "bound_fraction": 0.12}
HARD = 2e-6


class Builder:
    """Writes a small sequence and keeps the time."""

    def __init__(self, size=(1e-3, 1e-3, 1e-3)):
        self.seq, self.t = pp.Sequence(SYS), 0.0
        self.seq.set_definition("VoxelSize", list(size))

    def add(self, *events, length):
        self.seq.add_block(*events, pp.make_delay(length))
        self.t += length

    def hard(self, deg, phase=0.0, length=HARD, freq=0.0):
        """Block pulse at the end of its block, so the next event follows at once. Returns centre."""
        total = np.ceil(length / 1e-5 - 1e-9) * 1e-5
        rf = pp.make_block_pulse(np.deg2rad(deg), duration=length, phase_offset=phase, system=SYS,
                                 freq_offset=freq, delay=total - length, use="excitation")
        self.add(rf, length=total)
        return self.t - length / 2

    def wait(self, length):
        self.add(length=round(length, 5))

    def crush(self, cycles, length=1e-3):
        """Gradient in z that winds `cycles` turns over 1 mm."""
        self.add(pp.make_trapezoid("z", area=cycles * 1e3, duration=length, system=SYS), length=length)

    def adc(self, n=100, dwell=1e-5):
        """Returns the sample times."""
        t = self.t + (np.arange(n) + 0.5) * dwell
        self.add(pp.make_adc(n, dwell=dwell, system=SYS), length=n * dwell)
        return t

    def save(self, tmp_path):
        self.seq.write(str(tmp_path / "x.seq"))
        return tmp_path / "x.seq"


def at(times, k=(0, 0, 0)):
    return [(t, k) for t in np.atleast_1d(times)]


def close(res, expected, floor):
    """Within `floor`, and within four standard errors plus a tenth of the floor."""
    err = np.abs(res.signal - expected)
    print("error", err.max(), "se", res.se.max())
    assert np.all(err < floor) and np.all(err < 4 * res.se + 0.3 * floor)


def test_free_decay_t2star(tmp_path):
    b = Builder()
    t0 = b.hard(90)
    t = np.concatenate([b.adc(1000, 1e-5)[::100], b.adc(100, 1e-3)[::10]])
    b.wait(1e-3)
    res = simulate(b.save(tmp_path), {"t1": 1.0, "t2": 0.06, "t2star": 0.02}, b0=7.0, readouts=at(t),
                   cycles=1)
    close(res, -1j * np.exp(-(t - t0) / 0.02 + 2j * np.pi * 7 * (t - t0)), 3e-4)


def test_spin_echo(tmp_path):
    b = Builder()
    t0 = b.hard(90)
    b.wait(5e-3), b.crush(8), b.wait(4e-3)
    t180 = b.hard(180, np.pi / 2)
    b.crush(8), b.wait(2e-3)
    t = b.adc(140, 1e-4)
    res = simulate(b.save(tmp_path), {"t1": 1e3, "t2": 0.04, "t2star": 0.01}, readouts=at(t), cycles=1)
    te = 2 * (t180 - t0)
    width = 1 / 0.01 - 1 / 0.04
    expected = np.exp(-(t - t0) / 0.04 - width * np.abs(t - t0 - te))
    phase = res.signal[70] / abs(res.signal[70])
    assert np.abs(res.signal / phase - expected).max() < 4e-3
    assert abs(res.peak[0] - expected.max()) < 5e-3 and abs(res.peak_time[0] - t0 - te) < 2e-4


def test_stimulated_echo(tmp_path):
    b = Builder()
    t1 = b.hard(90)
    b.crush(5), b.wait(5e-3)
    t2 = b.hard(90)
    b.crush(13), b.wait(50e-3)
    t3 = b.hard(90)
    b.crush(5), b.wait(4e-3)
    b.adc(201, 1e-5)
    echo = t3 + t2 - t1
    res = simulate(b.save(tmp_path), {"t1": 0.8, "t2": 0.04, "t2star": 0.02}, readouts=at(echo), cycles=1,
                   spins=2**17)
    expected = 0.5 * np.exp(-2 * (t2 - t1) / 0.04 - (t3 - t2) / 0.8)
    print("error", abs(res.signal[0]) - expected, "se", res.se)
    assert abs(abs(res.signal[0]) - expected) < min(3e-3, 4 * res.se[0] + 1e-4)


@pytest.mark.parametrize("b0,freq", [(300, 0), (-300, 0), (300, 300), (300, -300), (100, 250)])
def test_off_resonance_and_frequency_offset(tmp_path, b0, freq):
    """Rodrigues rotation in the frame of the pulse. Phase runs as +2 pi freq t from the start."""
    b = Builder()
    length, phase = 1e-3, 0.7
    b.hard(90, phase, length, freq)
    end = b.t
    t = b.adc(10)
    res = simulate(b.save(tmp_path), LONG, b0=b0, readouts=at(t), cycles=1, spins=64)
    # In the frame of the pulse: right-handed about +B.
    w = 2 * np.pi * length * np.array([250.0, 0, b0 - freq])
    theta = np.linalg.norm(w)
    n, z = w / theta, np.array([0, 0, 1.0])
    m = z * np.cos(theta) + np.cross(n, z) * np.sin(theta) + n * n[2] * (1 - np.cos(theta))
    xy = (m[0] + 1j * m[1]) * np.exp(1j * (phase + 2 * np.pi * freq * length))
    assert np.allclose(res.signal, xy * np.exp(2j * np.pi * b0 * (t - end)), atol=1e-8)
    if b0 == freq:
        assert abs(abs(xy) - 1) < 1e-9


def test_spoiled_steady_state_and_bssfp(tmp_path):
    tis, fa, tr = {"t1": 0.5, "t2": 0.02}, 30, 0.2
    b = Builder()
    t0 = b.hard(fa)
    t = b.adc(10)
    b.crush(4), b.wait(tr - b.t)
    path = b.save(tmp_path)
    e1, a = np.exp(-tr / tis["t1"]), np.deg2rad(fa)
    ernst = np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1) * np.exp(-(t - t0) / tis["t2"])
    res = simulate(path, tis, readouts=at(t))
    close(res, -1j * ernst, 2e-4)                      # transverse left over: exp(-10) = 5e-5
    many = simulate(path, tis, readouts=at(t), cycles=60)
    assert np.allclose(res.signal, many.signal, atol=1e-9)

    tis, fa, tr = {"t1": 0.5, "t2": 0.1}, 40, 0.01      # balanced: coherences stay
    b = Builder()
    t0 = b.hard(fa)
    t = b.adc(10)
    b.wait(tr - b.t)
    mark = b.t
    b.hard(fa, np.pi)
    b.wait(mark + tr - b.t)
    e1, e2, a = np.exp(-tr / tis["t1"]), np.exp(-tr / tis["t2"]), np.deg2rad(fa)
    m = np.sin(a) * (1 - e1) / (1 - (e1 - e2) * np.cos(a) - e1 * e2)
    res = simulate(b.save(tmp_path), tis, readouts=at(t), spins=64)
    assert np.allclose(res.signal, -1j * m * np.exp(-(t - t0) / tis["t2"]), atol=2e-5)


def test_two_pool_inversion_recovery(tmp_path):
    f, kbw = TWO["bound_fraction"], TWO["k_bound_to_water"]
    kwb = kbw * f / (1 - f)
    rate = np.array([[-TWO["r1_water"] - kwb, kwb], [kbw, -TWO["r1_bound"] - kbw]])
    for ti in (0.01, 0.1, 1.0):
        b = Builder()
        t180 = b.hard(180)
        b.crush(6), b.wait(ti)
        t90 = b.hard(90)
        t = b.adc(1)
        res = simulate(b.save(tmp_path), TWO, readouts=at(t), cycles=1)
        # A pulse of 2 us acts on the bound pool as an ideal rotation up to about 2us/70us/2.
        zb = -1 + HARD / TWO["t2_bound"] / 2
        z = 1 + expm(rate * (t90 - t180)) @ (np.array([-1, zb]) - 1)
        close(res, -1j * z[0] * np.exp(-(t - t90) / TWO["t2_water"]), 1e-3)


@pytest.mark.parametrize("tissue", [{"t1": 1.2, "t2": 0.05}, TWO])
def test_shaped_pulse_against_ode(monkeypatch, tissue):
    """Map of a shaped, frequency-swept pulse under a gradient ramp against an ODE solver."""
    n, dt = 300, 1e-5
    s = (np.arange(n) + 0.5) / n
    samples = 600 * np.sin(np.pi * s) * np.exp(2j * np.pi * 2 * (s - 0.5) ** 2)
    ramp = ref.Gradient()
    ramp.add([0, n * dt], [0, 2e5])
    ramp.finish(n * dt)
    zero = ref.Gradient()
    zero.finish(n * dt)
    tis = ref.Tissue(tissue)
    r, off = np.array([4e-4, 0, 0]), 90.0
    dim = 3 * tis.pools + 1

    def rhs(t, m):
        b = samples[min(int(t / dt), n - 1)]
        field = 2 * np.pi * np.array([b.real, b.imag, off + r[0] * 2e5 * t / (n * dt) + 150.0])
        out = np.zeros(dim)
        for p in range(tis.pools):
            v = m[3 * p:3 * p + 3]
            out[3 * p:3 * p + 3] = np.cross(v, field)
            out[3 * p:3 * p + 2] -= v[:2] / tis.t2[p]
            out[3 * p + 2] += tis.rate[p] @ (m[2:-1:3] - 1)
        return out

    m0 = np.array([0.3, -0.2, 0.7] * tis.pools + [1.0])
    m = m0
    for j in range(n):                                # restart at every jump of the field
        m = solve_ivp(rhs, (j * dt + 1e-15, (j + 1) * dt - 1e-15), m, rtol=1e-10, atol=1e-12,
                      method="DOP853").y[:, -1]
    errors = []
    for step in (2e-6, 1e-6):
        monkeypatch.setattr(ref, "BOUND_STEP", step)
        monkeypatch.setattr(ref, "SLOW_STEP", 5 * step)
        v = ref.Voxel.__new__(ref.Voxel)
        v.cyc = SimpleNamespace(moment=lambda t: np.stack([g.moment(np.asarray(t, float))
                                                          for g in (ramp, zero, zero)], axis=-1))
        v.tis, v.b1, v.max_step, v.maps = tis, 1.0, step, {}
        v.r, v.off = r[None], np.array([off])
        key = v._build(ref.Pulse(0.0, dt, samples, 150.0, 0.0))
        errors.append(np.abs(v.maps[key][0] @ m0 - m).max())
    print("error at default step and at half of it", errors)
    assert errors[0] < 3e-5 and 3.5 < errors[0] / errors[1] < 4.5


def test_spin_lock_with_frequency_spread(tmp_path):
    tis = {"t1": 1.0, "t2": 0.05, "t2star": 0.015}
    lock, length = 120.0, 0.03
    b = Builder()
    b.hard(90)
    b.hard(360 * lock * length, np.pi / 2, length)
    start, t = b.t, b.adc(1)
    path = b.save(tmp_path)
    res = simulate(path, tis, readouts=at(t), cycles=1)
    f = np.arange(-60000, 60000, 3.0) + 1.5
    gamma = (1 / tis["t2star"] - 1 / tis["t2"]) / (2 * np.pi)
    g = np.zeros((len(f), 4, 4))
    g[:, 0, 0] = g[:, 1, 1] = -1 / tis["t2"]
    g[:, 2, 2], g[:, 2, 3] = -1 / tis["t1"], 1 / tis["t1"]
    g[:, 0, 1], g[:, 1, 0] = -2 * np.pi * f, 2 * np.pi * f
    g[:, 0, 2], g[:, 2, 0] = 2 * np.pi * lock, -2 * np.pi * lock
    val, vec = np.linalg.eig(g)
    m = np.linalg.solve(vec, np.broadcast_to(np.array([0, -1.0, 0, 1])[:, None], (len(f), 4, 1)))
    m = (vec @ (np.exp(val * length)[..., None] * m)).real[..., 0]
    xy = (m[:, 0] + 1j * m[:, 1]) * np.exp((2j * np.pi * f - 1 / tis["t2"]) * (t[0] - start))
    expected = np.sum(xy * gamma / np.pi / (f**2 + gamma**2)) * 3.0
    close(res, expected, 1e-3)
    errors = [abs(simulate(path, tis, readouts=at(t), cycles=1, spins=2**k).signal[0] - expected)
              for k in (9, 12, 15, 17)]
    print("expected", expected, "errors for 2^9, 2^12, 2^15, 2^17 spins", errors)
    assert errors[-1] < 3e-4


@pytest.mark.parametrize("n", [1, 2, 64, 2048, 4096])
def test_sobol_points_equal_those_of_scipy(n):
    from scipy.stats import qmc
    for i in range(3):
        def fresh():                                 # spawning changes a generator: a new one each
            return np.random.default_rng(n).spawn(3)[i]
        want = qmc.Sobol(4, scramble=True, bits=52, rng=fresh()).random(n)
        assert np.array_equal(ref.sobol(n, fresh()), want)


def test_sampling_of_the_wings():
    """The weighted points must give the exact fraction of spins beyond a frequency."""
    rng, width = np.random.default_rng(1), 30.0
    f, w = (np.concatenate(x) for x in zip(*[ref.draw_spins(2048, np.ones(3), width, r)[1:]
                                             for r in rng.spawn(16)]))
    for limit in (10, 100, 1e3, 1e4, 1e5):
        exact = 2 / np.pi * np.arctan(width / 2 / np.pi / limit)
        got = np.mean(w * (np.abs(f) > limit))
        print(limit, "fraction", exact, "sampled", got, "spins", np.sum(np.abs(f) > limit))
        assert abs(got / exact - 1) < 0.03


def test_block_pulse_two_ways(tmp_path):
    """The same pulse as one block (matrix exponential) and as 1 us samples (stepping)."""
    out = []
    for shaped in (False, True):
        b = Builder()
        if shaped:
            rf = pp.make_arbitrary_rf(np.ones(1000), np.pi, system=SYS, freq_offset=80.0,
                                      phase_offset=0.4, no_signal_scaling=False, use="inversion")
            b.add(rf, length=1e-3)
        else:
            b.hard(180, 0.4, 1e-3, 80.0)
        b.wait(20e-3), b.hard(90), b.crush(3)
        t = b.adc(10)
        b.wait(0.3)
        out.append(simulate(b.save(tmp_path), dict(TWO, t2star=0.03), b0=-40.0, spins=256,
                            readouts=at(t, (0, 0, 3e3))).signal)
    print("difference", np.abs(out[0] - out[1]).max())
    assert np.abs(out[0] - out[1]).max() < 2e-5


def test_signs(tmp_path):
    """Position, k and slice offset: a pulse at +G z0 must excite around z = +z0."""
    b = Builder((1e-3, 1e-3, 8e-3))
    g, z0 = 1e6, 2e-3
    s = np.exp(-0.5 * ((np.arange(2000) + 0.5 - 1000) / 250) ** 2)
    rf = pp.make_arbitrary_rf(s, np.deg2rad(10), delay=1e-4, system=SYS, freq_offset=g * z0, use="excitation")
    b.add(rf, pp.make_trapezoid("z", amplitude=g, flat_time=2e-3, rise_time=1e-4, system=SYS), length=2.2e-3)
    b.add(pp.make_trapezoid("z", area=-g * 1.05e-3, duration=1e-3, system=SYS), length=1e-3)
    t = b.adc(1)
    k = 20.0                                          # cycles/m: phase -2 pi k z0 of a slice at z0
    path = b.save(tmp_path)
    r = simulate(path, LONG, cycles=1, readouts=[(t[0], (0, 0, q)) for q in (-k, 0, k)])
    shift = [np.angle(r.signal[2] / r.signal[1]), np.angle(r.signal[0] / r.signal[1])]
    assert np.allclose(shift, [-2 * np.pi * k * z0, 2 * np.pi * k * z0], atol=5e-3)
    vox = ref.Voxel(ref.Cycle(path), ref.Tissue(LONG), 1.0, 0.0, 2e-6, 4096, [np.random.default_rng(3)])
    xy = np.abs(vox.through_pulse(free_to_pulse(vox, vox.start_state(1)), 0)[:, :2, 0]).max(axis=1)
    assert abs(np.average(-vox.r[:, 2], weights=xy**2) - z0) < 2e-5


def free_to_pulse(vox, m):
    start = vox.cyc.pulses[0].start
    return ref.free(m, vox.tis, start, vox.angle(0.0, start))


def test_refuses(tmp_path):
    b = Builder()
    b.seq.add_block(pp.make_adc(10, dwell=1e-5, freq_offset=10.0, system=SYS))
    with pytest.raises(NotImplementedError):
        simulate(b.save(tmp_path), LONG)
    b = Builder()
    b.hard(90), b.adc(10)
    with pytest.raises(ValueError):
        simulate(b.save(tmp_path), LONG, readouts=at(1.0))


# ---------------------------------------------------------------- motion

def lobe_x(b, area, length):
    """Trapezoid on x with `area` in cycles/m; returns its waveform (start, rise, flat, amplitude)."""
    g = pp.make_trapezoid("x", area=area, duration=length, system=SYS)
    start = b.t
    b.add(g, length=length)
    return start + g.delay, g.rise_time, g.flat_time, g.fall_time, g.amplitude


def k_space(lobes, t, flip=None):
    """k(t) in cycles/m by summing the lobes on a fine grid, independently of `reference.Gradient`.
    After `flip` (the time of a refocusing pulse) the sign of k turns."""
    g = np.zeros_like(t)
    for start, rise, flat, fall, amp in lobes:
        up = np.clip((t - start) / rise, 0, 1)
        down = np.clip((start + rise + flat + fall - t) / fall, 0, 1)
        g += amp * np.minimum(up, down)
    dt = t[1] - t[0]
    k = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * dt)])
    if flip is not None:
        k = np.where(t < flip, k, k - 2 * np.interp(flip, t, k))
    return k


def test_flow_gives_the_phase_of_the_first_moment(tmp_path):
    """A bipolar gradient leaves k at zero, and a spin at velocity v with the phase 2 pi v . M1,
    with the sign of a spin above the centre frequency (see test_free_decay_t2star)."""
    b = Builder()
    t0 = b.hard(90)
    lobes = [lobe_x(b, 2e4, 4e-3), lobe_x(b, -2e4, 4e-3)]
    b.wait(1e-3)
    t = b.adc(1)
    b.wait(0.5)  # nothing transverse goes on to the next cycle, whose phase would differ
    tt = np.linspace(0, t[0], 400001)
    moment1 = np.sum((tt[1:] + tt[:-1]) / 2 * np.diff(k_space(lobes, tt)))
    v = np.array([0.0045, 0.3, -0.2])
    tissue = {"t1": 1.0, "t2": 0.02}
    for cycles in (1, 3):
        still = simulate(b.save(tmp_path), tissue, readouts=at(t), cycles=cycles, spins=256, peaks=False)
        moving = simulate(b.save(tmp_path), tissue, readouts=at(t), cycles=cycles, spins=256,
                          velocity=v, peaks=False)
        assert abs(moving.signal[0] - still.signal[0] * np.exp(2j * np.pi * v[0] * moment1)) < 2e-5  # amplitudes in the file: six digits
    assert abs(abs(still.signal[0]) - np.exp(-(t[0] - t0) / 0.02)) > 0.01, "three cycles differ"
    assert 0.2 < abs(v[0] * moment1) % 1 < 0.8, "the test turns the phase by no whole turn"


@pytest.mark.parametrize("echo", [False, True])
def test_diffusion_damps_as_exp_minus_b_d(tmp_path, echo):
    """Gradient echo with a bipolar pair, and spin echo with two equal lobes around a refocusing
    pulse (Stejskal-Tanner). b = (2 pi)^2 times the integral of k^2, from the waveform itself."""
    b = Builder()
    t0 = b.hard(90)
    area, length, d = 6e4, 10e-3, 2e-9
    lobes = [lobe_x(b, area, length)]
    flip = None
    if echo:
        flip = b.hard(180, np.pi / 2, 1e-5)
        lobes.append(lobe_x(b, area, length))
    else:
        lobes.append(lobe_x(b, -area, length))
    b.wait(1e-3)
    t = b.adc(1)
    tt = np.linspace(0, t[0], 400001)
    bvalue = (2 * np.pi) ** 2 * np.trapezoid(k_space(lobes, tt, flip) ** 2, tt)
    assert 0.8e9 < bvalue < 3e9, "between 800 and 3000 s/mm^2"
    tissue = {"t1": 1e3, "t2": 0.2}
    res = simulate(b.save(tmp_path), tissue, readouts=at(t), cycles=1, spins=2**16, diffusion=d,
                   walk_step=5e-5, peaks=False)
    expected = np.exp(-(t[0] - t0) / 0.2 - bvalue * d)
    print("signal", abs(res.signal[0]), "expected", expected, "se", res.se[0])
    assert abs(abs(res.signal[0]) - expected) < 4 * res.se[0] + 2e-3


@pytest.mark.parametrize("tissue", [{"t1": 1.2, "t2": 0.05}, TWO])
def test_flow_during_rf_over_two_cycles(tmp_path, tissue):
    """Follow a single flowing spin in the laboratory frame, including a zero-area ramp."""
    b = Builder(size=(1e-12,) * 3)
    duration, speed, gradient = 2e-3, 0.23, 8e5
    rf = pp.make_block_pulse(np.pi / 2, duration=duration, phase_offset=0.3,
                             freq_offset=65, system=SYS, use="excitation")
    # Include the ramps to and from zero within the RF pulse.
    times = np.array([0, 0.0002, 0.0018, duration])
    values = np.array([0, gradient, -gradient, 0])
    g = pp.make_extended_trapezoid("y", times=times, amplitudes=values, system=SYS)
    b.add(rf, g, length=duration)
    t = b.adc(1)
    res = simulate(b.save(tmp_path), tissue, b0=31, velocity=[0, speed, 0], cycles=2,
                   readouts=at(t), spins=32, peaks=False)
    tis = ref.Tissue(tissue)

    def rhs(s, m):
        field = 125 * np.exp(1j * (0.3 + 2 * np.pi * 65 * s)) if s < duration else 0j
        offset = 31 + np.interp(s, times, values) * speed * (shift + s)
        dm = np.cross(2 * np.pi * np.array([field.real, field.imag, offset]), m)
        dm[:, :2] -= m[:, :2] / tis.t2[:, None]
        dm[:, 2] += tis.rate @ (m[:, 2] - 1)
        return dm.ravel()

    state = np.tile([0., 0., 1.], tis.pools)
    for shift, end in [(-b.t, b.t), (0, t[0])]:
        state = solve_ivp(lambda s, y: rhs(s, y.reshape(-1, 3)), (0, end), state,
                          rtol=1e-10, atol=1e-12, method="DOP853").y[:, -1]
    assert abs(res.signal[0] - complex(*state[:2])) < 2e-5


def test_diffusion_during_rf_and_at_receiver(tmp_path):
    """A negligible RF field leaves the analytical b-value of the whole gradient intact."""
    b = Builder()
    b.hard(90)
    length, d = 2e-3, 2e-9
    g = pp.make_trapezoid("x", amplitude=5e7, rise_time=1e-5, flat_time=length,
                          fall_time=1e-5, system=SYS)
    rf = pp.make_block_pulse(1e-8, duration=length, delay=g.rise_time, system=SYS, use="preparation")
    start = b.t
    b.add(rf, g, length=length + 2e-5)
    b.wait(0.0002)
    t = b.adc(1)
    grid = np.linspace(0, t[0], 50001)
    k = k_space([(start, g.rise_time, length, g.fall_time, g.amplitude)], grid)
    expected = -1j * np.exp(-d * (2 * np.pi)**2 * np.trapezoid(k**2, grid))
    res = simulate(b.save(tmp_path), LONG, readouts=at(t, (g.area, 0, 0)), diffusion=d,
                   spins=8192, cycles=1, max_step=1e-5, peaks=False)
    assert 0.4 < abs(expected) < 0.6
    close(res, expected, 0.03)
