"""Trap sequences for an MRI simulator. Each function builds one sequence and returns the answer that
follows from a formula. Run this file to write seq/*.seq and traps.json; no simulator is called.

Notation: E1(t) = exp(-t/T1), E2(t) = exp(-t/T2), R = 1/T2* - 1/T2, all times in ms from the middle
of the first hard pulse. m = Mx + i My. A pulse (a, p) gives m' = m cos^2(a/2) + conj(m) e^(2ip)
sin^2(a/2) + i z e^(ip) sin a and z' = z cos a - sin a Im(m e^(-ip)); an offset f gives exp(2 pi i f t).
`accuracy` is an upper estimate of the error of the expected value itself, in units of M0."""



from pathlib import Path

import numpy as np
import pypulseq as pp
from build import HARD, SYS, Build, chain, fixed, hard, lorentz, one, pathways, plus, rest, step, turn, two

HERE = Path(__file__).parent
TRAPS = []


def trap(category):
    def keep(f):
        TRAPS.append((f.__name__, category, f))
        return f
    return keep


def ro(t, s, k=(0, 0, 0), also=()):
    """Readout at t (s, from the middle of the first pulse). k in cycles per voxel. `also`: other
    (t, k, s) in the same ADC that are just as close to the middle of k-space."""
    return {"t": t, "s": complex(s), "k": k, "also": also}


def E(t, T):
    return np.exp(-t * 1e3 / T)


def done(b, opts, readouts, formula, accuracy=3e-4, end=None, **more):
    return {"build": b, "opts": opts, "readouts": readouts, "formula": formula, "accuracy": accuracy,
            "end": end, **more}


def tis(t1, t2, t2s=None, **kw):
    return {"t1": t1, "t2": t2, "t2star": t2s or t2, **kw}


# ================================================================== controls

@trap("control")
def gradient_echo():
    """S = exp(-TE/T2*)."""
    b = Build()
    b.hard(0, 90)
    b.read(10e-3)
    return done(b, tis(1000, 100, 30, cycles=1), [ro(10e-3, 1j * E(10e-3, 30))], "exp(-TE/T2*)", end=0.05)


@trap("control")
def spin_echo():
    """Crushed 180: all dephasing from T2* is undone, S = E2(TE)."""
    b = Build()
    b.hard(0, 90)
    b.lobe(z=4, at=2e-3)
    b.hard(20e-3, 180, 90, "refocusing")
    b.lobe(z=4, at=22e-3)
    b.read(40e-3)
    return done(b, tis(1000, 80, 20, cycles=1), [ro(40e-3, 1j * E(40e-3, 80))], "exp(-TE/T2)", end=0.06)


@trap("control")
def inversion_recovery():
    """S = (1 - 2 E1(TI)) exp(-TE/T2*)."""
    b = Build()
    b.hard(0, 180, 0, "inversion")
    b.lobe(z=4)
    b.hard(0.4, 90)
    b.read(0.405)
    s = 1j * (1 - 2 * E(0.4, 1000)) * E(5e-3, 30)
    return done(b, tis(1000, 100, 30, cycles=1), [ro(0.405, s)], "(1-2 exp(-TI/T1)) exp(-TE/T2*)", end=0.45)


@trap("control")
def ernst():
    """TR = 15 T2, so nothing transverse is left: S = sin a (1-E1)/(1-E1 cos a) exp(-TE/T2)."""
    b, a = Build(), np.radians(40)
    b.hard(0, 40)
    b.read(2e-3, n=33)
    b.lobe(z=3)
    e = E(60e-3, 800)
    s = 1j * np.sin(a) * (1 - e) / (1 - e * np.cos(a)) * E(2e-3, 4)
    return done(b, tis(800, 4), [ro(2e-3, s)], "Ernst * exp(-TE/T2)", 2e-3 * abs(s), end=0.06)


def ssfp_closed(a, tr, t1, t2):
    e1, e2 = E(tr, t1), E(tr, t2)
    return np.sin(a) * (1 - e1) / (1 - (e1 - e2) * np.cos(a) - e1 * e2) * np.sqrt(e2)


@trap("control")
def bssfp():
    """Alternating balanced steady state on resonance, read at TR/2:
    S = sin a (1-E1) / (1 - (E1-E2) cos a - E1 E2) * sqrt(E2); the sign alternates."""
    b = Build()
    for i in range(2):
        b.hard(i * 5e-3, 50, 180 * i)
        b.adc((i + 0.5) * 5e-3)
    s = 1j * ssfp_closed(np.radians(50), 5e-3, 1000, 100)
    return done(b, tis(1000, 100), [ro(2.5e-3, s), ro(7.5e-3, -s)], "balanced SSFP", 1e-3, end=10e-3)


# ================================================================== stored magnetisation

@trap("stored magnetisation")
def echo_stored_twice():
    """No gradients; T2* (R = 450/s) dephases. 90 - 40 ms - 90 stores half, 130 ms, 90 recalls, after
    10 of the 40 ms another 90 stores half of that, 220 ms, 90 recalls, echo 30 ms later. All other
    pathways are at least 20 ms out of phase (e^-9). S = 1/4 E2(80) E1(350)."""
    b = Build()
    t = np.array([0, 40, 170, 180, 400]) * 1e-3
    for v in t:
        b.hard(v, 90)
    b.adc(0.43)
    s = 0.25 * E(80e-3, 100) * E(350e-3, 1000)
    o = one(1000, 100, 1e3 / 460)
    ev = [("rf", 90, 0)]
    for d in np.diff(t):
        ev += [("free", d), ("rf", 90, 0)]
    exact = pathways(o, ev + [("free", 30e-3), ("adc",)])[0]
    assert abs(abs(exact) - s) < 2e-3, (exact, s)
    return done(b, tis(1000, 100, 1e3 / 460, cycles=1), [ro(0.43, exact)], "1/4 exp(-80/T2) exp(-350/T1)",
                end=0.45)


@trap("stored magnetisation")
def echo_stored_across_cycles():
    """One cycle is 90 - 20 ms - 90 - rest. In cycle 2 the first 90 recalls what cycle 1 stored, and it
    forms an echo 20 ms later: S = 1/2 E2(40) E1(TR-20). In cycle 1 that readout is empty (e^-9)."""
    b = Build()
    b.hard(0, 90)
    b.adc(19.97e-3)
    b.hard(20e-3, 90)
    o = one(1000, 100, 1e3 / 460)
    cyc = [("rf", 90, 0), ("free", 20e-3), ("rf", 90, 0), ("free", 0.28)]
    s = pathways(o, cyc + [("rf", 90, 0), ("free", 19.97e-3), ("adc",)])[0]
    assert abs(abs(s) - 0.5 * E(40e-3, 100) * E(0.28, 1000)) < 5e-3
    return done(b, tis(1000, 100, 1e3 / 460, cycles=2), [ro(19.97e-3, s)],
                "1/2 exp(-2 tau/T2) exp(-(TR-tau)/T1)", 5e-4, end=0.3)


@trap("stored magnetisation")
def steam_oblique():
    """90 - G - 90 - spoil - 90 - G, with G = (3,-2,1) cycles and all pulses labelled excitation.
    Only the stimulated echo is in phase: S = 1/2 E2(2 tau) E1(TM)."""
    b = Build()
    b.hard(0, 90)
    b.lobe(3, -2, 1)
    b.hard(15e-3, 90)
    b.lobe(0, 0, 6)
    b.hard(0.215, 90)
    b.lobe(3, -2, 1)
    b.adc(0.23)
    s = -0.5j * E(30e-3, 100) * E(0.2, 1000)
    return done(b, tis(1000, 100, 15, cycles=1), [ro(0.23, s)], "1/2 exp(-2 tau/T2) exp(-TM/T1)", end=0.3)


@trap("stored magnetisation")
def burst_of_odd_pulses():
    """Six hard pulses with odd angles, phases and spacings, no gradients, R = 60/s, b0 = 23 Hz. Sum over
    all coherence pathways; each gets exp(-R |net time out of phase|)."""
    b = Build()
    pulses = [(0, 37, 10), (7, 111, 200), (18, 64, 75), (31, 143, 310), (37, 95, 140), (52, 52, 265)]
    reads = [4, 25, 44, 57, 66, 81]
    o, ev, now = one(700, 90, 1e3 / (60 + 1e3 / 90)), [], 0
    items = sorted([(p[0], "rf", p[1], p[2]) for p in pulses] + [(r, "adc") for r in reads])
    for it in items:
        ev.append(("free", (it[0] - now) * 1e-3))
        now = it[0]
        if it[1] == "rf":
            b.hard(now * 1e-3, it[2], it[3])
            ev.append(("rf", it[2], it[3]))
        else:
            b.adc(now * 1e-3)
            ev.append(("adc",))
    s = pathways(o, ev, 23)
    return done(b, tis(700, 90, 1e3 / (60 + 1e3 / 90), cycles=1, b0=23),
                [ro(r * 1e-3, v) for r, v in zip(reads, s)], "sum over coherence pathways", 1e-3, end=0.1)


# ================================================================== spoilers

@trap("spoilers")
def spoilers_cancel_over_axes():
    """Three oblique spoilers (4,1,0), (-1,-3,2), (-3,2,-2) add up to zero: S = exp(-t/T2*)."""
    b = Build()
    b.hard(0, 90)
    for m in ((4, 1, 0), (-1, -3, 2), (-3, 2, -2)):
        b.lobe(*m)
    b.adc(20e-3)
    return done(b, tis(1000, 100, 50, cycles=1), [ro(20e-3, 1j * E(20e-3, 50))], "exp(-t/T2*)", end=0.05)


@trap("spoilers")
def spoilers_cancel_over_repetitions():
    """Every repetition ends with a 4-cycle spoiler, but the sign alternates. Per spin the cycle is two
    pulses with precession +theta and -theta; steady state per theta, then the mean over theta."""
    b, a, tr, o = Build(), 30, 10e-3, one(1000, 200)
    for i in range(2):
        b.hard(i * tr, a, 0)
        b.adc(i * tr + 0.5e-3)
        b.lobe(x=4 * (-1) ** i)
    th = (np.arange(512) + 0.5) / 512
    p, f = step(o, HARD, a / 360 / HARD), lambda d: step(o, d)
    first, rest_ = 0.5e-3 - HARD / 2, tr - HARD / 2 - 0.5e-3
    tr1 = chain(p, f(first), f(rest_), turn(th))
    tr2 = chain(p, f(first), f(rest_), turn(-th))
    start = fixed(tr2 @ tr1)
    s1 = plus((chain(p, f(first)) @ start[..., None])[..., 0]).mean()
    mid = (tr1 @ start[..., None])
    s2 = plus((chain(p, f(first)) @ mid)[..., 0]).mean()
    return done(b, tis(1000, 200), [ro(0.5e-3, s1), ro(tr + 0.5e-3, s2)],
                "mean over theta of the steady state for (+theta, -theta)", 1e-3, end=2 * tr)


@trap("spoilers")
def spoiler_both_lattices_miss():
    """30 degrees, read after 0.5 ms, then a spoiler of (67, 30, -13) whole cycles per voxel; TR 20 ms,
    T2* = T2. Each spin turns by a whole number of cycles per repetition, so over the voxel the turn is
    spread evenly: steady state per theta, then the mean over theta. The lattices of 1024 and 1021
    spins both put every spin back in phase after this spoiler (found 21 December 2026)."""
    b, a, tr, o = Build((4e-3,) * 3), 30, 20e-3, one(4400, 141)  # a voxel of 4 mm, so that it fits
    b.hard(0, a, 0)
    b.adc(0.5e-3)
    b.lobe(67, 30, -13)
    th = (np.arange(512) + 0.5) / 512
    p, f = step(o, HARD, a / 360 / HARD), lambda d: step(o, d)
    first, rest_ = 0.5e-3 - HARD / 2, tr - HARD / 2 - 0.5e-3
    start = fixed(chain(p, f(first), f(rest_), turn(th)))
    s = plus((chain(p, f(first)) @ start[..., None])[..., 0]).mean()
    return done(b, tis(4400, 141), [ro(0.5e-3, s)], "mean over theta of the spoiled steady state", 1e-3, end=tr)


def stored_pattern(voxel, n, tau, tissue_t2, lie=None):
    """90 - spoiler of n cycles - 90 - 7 cycles along y - 100 ms - 90 - read. The second 90 stores
    -cos(2 pi n x) E2(tau); over the voxel that leaves sinc(n). S = |1 - E1(TM) [1 + E2(tau) sinc n]|,
    neglecting nothing but the 20 us of the pulses."""
    b = Build(lie or voxel)
    seqv = np.array(voxel)
    b.hard(0, 90)
    b.voxel = seqv
    b.lobe(x=n)
    b.hard(tau, 90)
    b.lobe(y=7 * seqv[1] / (lie or voxel)[1])
    b.hard(tau + 0.1, 90)
    b.adc(tau + 0.1 + 0.2e-3)
    eff = n * (lie or voxel)[0] / voxel[0]
    s = 1j * (1 - E(0.1, 1000) * (1 + E(tau, tissue_t2) * np.sinc(eff))) * E(0.2e-3, tissue_t2)
    return done(b, tis(1000, tissue_t2, cycles=1), [ro(tau + 0.1 + 0.2e-3, s)],
                "1 - exp(-TM/T1) (1 + exp(-tau/T2) sinc(n))", 5e-4, end=tau + 0.15)


@trap("spoilers")
def spoiler_of_one_and_a_half_cycles():
    """Stored pattern with n = 1.5: sinc = -0.212."""
    return stored_pattern((2e-3,) * 3, 1.5, 10e-3, 200)


@trap("spoilers")
def spoiler_of_4096_cycles():
    """Stored pattern with n = 4096, a power of two: sinc = 0. A regular grid of up to 4096 spins would
    see all of them in phase."""
    return stored_pattern((20e-3,) * 3, 4096, 140e-3, 300)


# ================================================================== long and weak pulses

def read_after(o, prep, off, wait):
    """Mean signal after propagators `prep` from rest and `wait` s of free precession."""
    m = chain(*prep, step(o, wait, off=off)) @ rest(o)
    return plus(m).mean()


@trap("long pulses")
def spin_lock(label="preparation"):
    """90 about y, then 60 ms at 500 Hz along the magnetisation with T2* = 12 and T2 = 60 ms. The lock
    removes the T2* dephasing, so S is near E2(60). Exact propagator per frequency, mean over the
    Lorentzian. The lock is labelled preparation."""
    b = Build()
    b.hard(0, 90, 90)
    b.to(HARD)
    b.add(b.event(500 * 60e-3 * 360, 0, 60e-3, label))
    t = 60e-3 + 0.2e-3
    b.adc(t)
    o = one(1200, 60, 12)
    val = [read_after(o, [hard(o, 90, 90, f), step(o, 60e-3, 500, 0, f)], f, t - 60e-3 - HARD / 2)
           for f in (lorentz(o), lorentz(o, 8003))]
    return done(b, tis(1200, 60, 12, cycles=1), [ro(t, val[1])], "exact propagators, Lorentzian mean",
                abs(val[0] - val[1]) + 1e-4, end=0.08)


@trap("long pulses")
def spin_lock_called_refocusing():
    """The same sequence as spin_lock, with the lock labelled refocusing."""
    return spin_lock("refocusing")


@trap("long pulses")
def rotary_echo():
    """20 ms at +250 Hz, then 20 ms at -250 Hz, at B1+ = 1.17: the nutation is undone and the
    magnetisation is back along z, less relaxation; then a 90 reads it."""
    b = Build()
    b.to(HARD)
    b.add(b.event(1800, 0, 20e-3, "preparation"))
    b.add(b.event(1800, 180, 20e-3, "preparation"))
    b.lobe(z=5)
    b.hard(45e-3, 90)
    b.adc(46e-3)
    o = one(1000, 80, 40)

    def value(f):
        m = chain(step(o, 20e-3, 250 * 1.17, 0, f), step(o, 20e-3, 250 * 1.17, 180, f)) @ rest(o)
        m[:, :2] = 0  # spoiled: 5 whole cycles along z
        gap = 45e-3 - HARD / 2 - (40e-3 + HARD / 2)
        m = chain(step(o, gap, off=f), hard(o, 90, 0, f, 1.17), step(o, 1e-3 - HARD / 2, off=f)) @ m[..., None]
        return plus(m[..., 0]).mean()

    v = [value(lorentz(o, n)) for n in (4001, 8003)]
    return done(b, tis(1000, 80, 40, cycles=1, b1=1.17), [ro(46e-3, v[1])],
                "exact propagators, Lorentzian mean", abs(v[0] - v[1]) + 2e-4, end=0.06)


@trap("long pulses")
def weak_excitation():
    """90 in 20 ms (12.5 Hz) with T2* = 15 ms: the pulse is as narrow as the line. Exact propagator per
    frequency, mean over the Lorentzian."""
    b = Build()
    b.add(b.event(90, 0, 20e-3))
    b.adc(22e-3)
    o = one(1000, 50, 15)
    v = [read_after(o, [step(o, 20e-3, 12.5, 0, f)], f, 2e-3 + HARD / 2) for f in (lorentz(o), lorentz(o, 8003))]
    return done(b, tis(1000, 50, 15, cycles=1), [ro(22e-3, v[1])], "exact propagators, Lorentzian mean",
                abs(v[0] - v[1]) + 1e-5, end=0.05)


@trap("long pulses")
def t2_shorter_than_pulse():
    """T2 = 0.2 ms during a 3 ms pulse of 250 Hz (270 degrees): it saturates instead of turning. Then 10
    ms of recovery and a hard 90. Exact propagators."""
    b = Build()
    b.add(b.event(270, 0, 3e-3))
    b.adc(3.05e-3)
    b.hard(13e-3, 90)
    b.adc(13.05e-3)
    o = one(500, 0.2)
    m = step(o, 3e-3, 250) @ rest(o)
    m1 = step(o, 0.05e-3 + HARD / 2) @ m[0]
    gap = 10e-3 - HARD / 2 + HARD / 2 - 0.05e-3 - HARD / 2 - HARD / 2 + HARD / 2
    m2 = chain(step(o, gap), hard(o, 90), step(o, 0.05e-3 - HARD / 2)) @ m1[0]
    return done(b, tis(500, 0.2, cycles=1), [ro(3.05e-3, plus(m1)[0]), ro(13.05e-3, plus(m2)[0])],
                "exact propagators", 1e-4, end=0.02)


# ================================================================== composite and self-cancelling

@trap("composite pulses")
def composite_inversion():
    """90x 180y 90x at B1+ = 0.8. With c = 72 deg: z = cos^2 c cos 2c - sin^2 c = -0.982. Spoiled,
    50 ms recovery, read with a 72 degree pulse."""
    b = Build()
    b.hard(0, 90, 0, "inversion")
    b.hard(HARD, 180, 90, "inversion")
    b.hard(2 * HARD, 90, 0, "inversion")
    b.lobe(z=5)
    b.hard(50e-3, 90)
    b.adc(51e-3)
    c = np.radians(72)
    z = np.cos(c) ** 2 * np.cos(2 * c) - np.sin(c) ** 2
    s = 1j * (1 - (1 - z) * E(50e-3 - 2 * HARD, 1000)) * np.sin(c) * E(1e-3, 60)
    return done(b, tis(1000, 60, cycles=1, b1=0.8), [ro(51e-3, s)], "cos^2 c cos 2c - sin^2 c", 8e-4, end=0.06)


@trap("composite pulses")
def binomial_pair():
    """90(x) - 2 ms - 90(-x) with b0 = 60 Hz. With w = 2 pi 60 2e-3: S = |E2 sin w - i (1-E1)|.
    On resonance the pair would do nothing."""
    b = Build()
    b.hard(0, 90)
    b.hard(2e-3, 90, 180)
    b.adc(3e-3)
    o = one(1000, 100)
    m = chain(hard(o, 90, 0, 60), step(o, 2e-3 - HARD, off=60), hard(o, 90, 180, 60),
              step(o, 1e-3 - HARD / 2, off=60)) @ rest(o)
    s, w = plus(m)[0], 2 * np.pi * 60 * 2e-3
    assert abs(abs(s) - abs(E(2e-3, 100) * np.sin(w) - 1j * (1 - E(2e-3, 1000))) * E(1e-3, 100)) < 3e-3
    return done(b, tis(1000, 100, cycles=1, b0=60), [ro(3e-3, s)], "E2 sin(2 pi f tau), exact propagators", 1e-4, end=0.02)


# ================================================================== frequency and phase offsets

@trap("frequency offset")
def pulse_offset_wrong_side():
    """2 ms pulse of 90 degrees, frequency offset +400 Hz, spins at b0 = -400 Hz: 800 Hz away.
    S = (f1/fe) sin.. from the exact propagator; nearly nothing. A second file part reads what is
    left along z."""
    b = Build()
    b.add(b.event(90, 0, 2e-3, freq_offset=400))
    b.adc(2.5e-3)
    b.hard(12.5e-3, 90)
    b.adc(13e-3)
    o = one(1000, 100)
    m1 = chain(step(o, 2e-3, 125, 0, -400, 400), step(o, 0.5e-3 + HARD / 2, off=-400)) @ rest(o)
    m2 = chain(step(o, 10e-3 - HARD / 2, off=-400), hard(o, 90, 0, -400), step(o, 0.5e-3 - HARD / 2, off=-400)) @ m1[0]
    return done(b, tis(1000, 100, cycles=1, b0=-400), [ro(2.5e-3, plus(m1)[0]), ro(13e-3, plus(m2)[0])],
                "exact propagators; the pulse hits spins at +400 Hz", 1e-4, end=0.03)


@trap("frequency offset")
def phase_restarts_with_every_pulse():
    """Two hard 90s with frequency offset 300 Hz on spins at b0 = 300 Hz, 2.1 ms apart. The phase of a
    pulse starts at zero at its own start, so in the spins' frame the second is turned by
    psi = 2 pi 300 2.1e-3: S = |E2 sin psi +- i ...|. A pulse that kept the phase running would give 0."""
    b = Build()
    b.hard(0, 90, freq_offset=300)
    b.hard(2.1e-3, 90, freq_offset=300)
    b.adc(3e-3)
    o = one(1000, 100)
    m = chain(step(o, HARD, 0.25 / HARD, 0, 300, 300), step(o, 2.1e-3 - HARD, off=300),
              step(o, HARD, 0.25 / HARD, 0, 300, 300), step(o, 0.9e-3 - HARD / 2, off=300)) @ rest(o)
    psi = 2 * np.pi * 300 * 2.1e-3
    assert abs(abs(plus(m)[0]) - abs(np.sin(psi)) * E(3e-3, 100)) < 5e-3
    return done(b, tis(1000, 100, cycles=1, b0=300), [ro(3e-3, plus(m)[0])], "E2 |sin(2 pi f dt)|", 1e-4, end=0.02)


@trap("frequency offset")
def full_turn_off_resonance():
    """A 1 ms, 250 Hz pulse is 90 degrees on resonance. At b0 = sqrt(1000^2 - 250^2) Hz the effective
    field makes one full turn and the spins end along z: S = 0. A hard 90 afterwards finds all of it."""
    b0 = np.sqrt(1000**2 - 250**2)
    b = Build()
    b.add(b.event(90, 0, 1e-3))
    b.adc(1.5e-3)
    b.hard(11.5e-3, 90)
    b.adc(12e-3)
    o = one(1000, 100)
    m1 = chain(step(o, 1e-3, 250, 0, b0), step(o, 0.5e-3 + HARD / 2, off=b0)) @ rest(o)
    m2 = chain(step(o, 10e-3 - HARD / 2, off=b0), hard(o, 90, 0, b0), step(o, 0.5e-3 - HARD / 2, off=b0)) @ m1[0]
    return done(b, tis(1000, 100, cycles=1, b0=round(b0, 4)), [ro(1.5e-3, plus(m1)[0]), ro(12e-3, plus(m2)[0])],
                "effective field, one full turn", 1e-4, end=0.03)


@trap("frequency offset")
def offset_in_ppm():
    """Pulseq 1.5 field freqPPM: 2 ppm at 7 T is 596.08 Hz. 2 ms pulse of 90 degrees on spins at that
    b0: full excitation. If the field is ignored, the pulse is 596 Hz off."""
    b, f = Build(), 2 * 7 * 42.57747892
    b.add(b.event(90, 0, 2e-3, freq_ppm=2))
    b.adc(3e-3)
    o = one(1000, 100)
    m = chain(step(o, 2e-3, 125, 0, f, f), step(o, 1e-3 + HARD / 2, off=f)) @ rest(o)
    return done(b, tis(1000, 100, cycles=1, b0=round(f, 3)), [ro(3e-3, plus(m)[0])], "on resonance", 1e-4, end=0.02)


# ================================================================== labels

@trap("labels")
def swapped_labels():
    """Spin echo whose 90 is called refocusing and whose 180 is called excitation. T2* = 8 ms:
    S = E2(40). A T2* factor counted from the last 'excitation' would give 0.11 of it."""
    b = Build()
    b.hard(0, 90, 0, "refocusing")
    b.hard(20e-3, 180, 90, "excitation")
    b.adc(40e-3)
    return done(b, tis(1000, 80, 8, cycles=1), [ro(40e-3, 1j * E(40e-3, 80))], "exp(-TE/T2)", end=0.06)


@trap("labels")
def crushed_echo_called_excitation():
    """Spin echo with crushers (3,0,0) on both sides; the 180 is called excitation. k counted from the
    last label would be 3 cycles, but the echo is at k = 0: S = E2(40)."""
    b = Build()
    b.hard(0, 90, 0, "excitation")
    b.lobe(3)
    b.hard(20e-3, 180, 90, "excitation")
    b.lobe(3)
    b.adc(40e-3)
    return done(b, tis(1000, 80, 20, cycles=1), [ro(40e-3, 1j * E(40e-3, 80))], "exp(-TE/T2)", end=0.06)


# ================================================================== ADC

@trap("readout")
def readout_before_pulse_in_one_block():
    """One block holds a readout and, 5 ms later, a 90 about y. The first 90 is about x, so m = i E2 lies
    along y and the second pulse leaves it: S1 = i E2(10), S2 = (i E2(15) - (1-E1(15))) E2(2)."""
    b = Build()
    b.hard(0, 90)
    b.to(10e-3)
    b.add(pp.make_adc(1, dwell=20e-6, system=SYS), b.event(90, 90, delay=5e-3))
    b.adc(17e-3)
    s2 = (1j * E(15e-3, 60) - (1 - E(15e-3, 300))) * E(2e-3, 60)
    return done(b, tis(300, 60, cycles=1), [ro(10e-3, 1j * E(10e-3, 60)), ro(17e-3, s2)],
                "see docstring", 5e-4, end=0.03)


@trap("readout")
def readout_during_pulse():
    """The sample lies in the middle of a 10 ms pulse of 90 degrees: S = sin 45, less relaxation; the
    next one 1 ms after its end. Exact propagators."""
    b = Build()
    b.add(b.event(90, 0, 10e-3), pp.make_adc(1, dwell=20e-6, delay=5e-3 - 10e-6, system=SYS))
    b.adc(11e-3)
    o = one(1000, 100)
    half = step(o, 5e-3, 25)
    m1, m2 = half @ rest(o), chain(half, half, step(o, 1e-3 + HARD / 2)) @ rest(o)
    return done(b, tis(1000, 100, cycles=1), [ro(5e-3 - HARD / 2, plus(m1)[0]), ro(11e-3, plus(m2)[0])],
                "exact propagators", 1e-4, end=0.03)


@trap("readout")
def receiver_phases():
    """One free decay with b0 = 30 Hz, read four times. ADC phases 0, 70 and 200 degrees; the fourth has a
    frequency offset of 1/(2 x 0.65 ms), half a turn between its start and its middle sample. The
    phase is exp(2 pi i 30 t) exp(-i phase)."""
    b, n, dwell = Build(), 65, 20e-6
    b.hard(0, 90)
    ts, ph = [3e-3, 9e-3, 15e-3, 21e-3], [0, 70, 200, 0]
    for t, p, f in zip(ts, ph, [0, 0, 0, 1 / (n * dwell)]):
        if b.now > 2 * HARD:
            b.seq.add_block(pp.make_trapezoid("x", area=-G_AREA(b), system=SYS))
            b.now += pp.calc_duration(pp.make_trapezoid("x", area=-G_AREA(b), system=SYS))
        b.read(t, n, dwell, phase_offset=np.radians(p), freq_offset=f)
    s = [1j * E(t, 50) * np.exp(1j * (2 * np.pi * 30 * t - np.radians(p))) for t, p in zip(ts, ph)]
    s[3] *= -1
    return done(b, tis(1000, 100, 50, cycles=1, b0=30), [ro(t, v) for t, v in zip(ts, s)],
                "exp(-t/T2*) exp(i(2 pi f t - phase))", end=0.04)


def G_AREA(b):
    """Half the area of the standard readout: brings k back to 0 after it."""
    return pp.make_trapezoid("x", flat_area=1 / b.voxel[0], flat_time=1.3e-3, system=SYS).area / 2


@trap("readout")
def receiver_phases_only():
    """One free decay with b0 = 30 Hz, no gradients, read with ADC phases 0, 70 and 200 degrees. The phase
    is exp(2 pi i 30 t) exp(-i phase)."""
    b = Build()
    b.hard(0, 90)
    ts, ph = [3e-3, 9e-3, 15e-3], [0, 70, 200]
    for t, p in zip(ts, ph):
        b.adc(t, p)
    s = [1j * E(t, 50) * np.exp(1j * (2 * np.pi * 30 * t - np.radians(p))) for t, p in zip(ts, ph)]
    return done(b, tis(1000, 100, 50, cycles=1, b0=30), [ro(t, v) for t, v in zip(ts, s)],
                "exp(-t/T2*) exp(i(2 pi f t - phase))", 6e-4, end=0.04)


@trap("readout")
def echo_at_last_sample():
    """k = 0 falls in the last of 65 samples, not in the middle: S = exp(-t/T2*) at that time."""
    b = Build()
    b.hard(0, 90)
    b.read(8e-3, offset=32, dwell=100e-6)
    return done(b, tis(1000, 60, 6, cycles=1), [ro(8e-3, 1j * E(8e-3, 6))], "exp(-t/T2*)", end=0.03)


@trap("readout")
def two_echoes_in_one_readout():
    """A bipolar gradient crosses k = 0 twice inside one ADC, 2.6 ms apart, with T2* = 3 ms. Either
    sample may be reported, but with its own time: S = exp(-t/T2*)."""
    b = Build()
    b.hard(0, 90)
    g, r, f = 1.0 / 2e-3 / 2.4e-3, 1e-4, 2.4e-3  # plateau of one cycle per voxel
    first = g * (f + r)
    b.add(pp.make_trapezoid("x", area=-first / 2, system=SYS))
    b.to(3e-3)
    t = np.array([0, r, r + f, 3 * r + f, 3 * r + 2 * f, 4 * r + 2 * f])
    wave = pp.make_extended_trapezoid("x", amplitudes=np.array([0, g, g, -g, -g, 0]), times=t, system=SYS)
    n = 261
    b.add(wave, pp.make_adc(n, dwell=20e-6, delay=0, system=SYS))
    # k = 0 in the middle of each plateau: 0.1 + 1.2 ms and 2.7 + 1.2 ms after the start of the block;
    # shift of half a dwell: samples lie at (n + 1/2) 20 us, so the nearest is 10 us away.
    c = [3e-3 + x - HARD / 2 for x in (r + f / 2, 3 * r + f + f / 2)]
    dk = 10e-6 * g * 2e-3
    opts = [(c[0] + s * 10e-6, (s * dk, 0, 0)) for s in (-1, 1)] + [(c[1] + s * 10e-6, (-s * dk, 0, 0)) for s in (-1, 1)]
    val = [(t_, k_, 1j * E(t_, 3)) for t_, k_ in opts]
    return done(b, tis(1000, 50, 3, cycles=1), [ro(val[0][0], val[0][2], val[0][1], val[1:])],
                "exp(-t/T2*)", 3e-4, end=0.03)


@trap("readout")
def spin_echo_off_centre():
    """k = 0 comes 6 ms after the spin echo at 40 ms, T2* = 10 ms: S = E2(46) exp(-6 R)."""
    b = Build()
    b.hard(0, 90)
    b.hard(20e-3, 180, 90, "refocusing")
    b.read(46e-3)
    s = 1j * E(46e-3, 80) * np.exp(-6e-3 * (1e3 / 10 - 1e3 / 80))
    return done(b, tis(1000, 80, 10, cycles=1), [ro(46e-3, s)], "exp(-t/T2) exp(-R (t-TE))", end=0.06)


@trap("readout")
def middle_of_k_space_missed():
    """Four samples 0.6 cycles per voxel apart and 0.4 cycles left along y: the nearest points are
    (+-0.3, 0.4). The encoding is taken out, so S = exp(-t/T2*), but k must be reported as not zero."""
    b = Build()
    b.hard(0, 90)
    b.lobe(y=0.4)
    b.read(6e-3, n=4, dwell=200e-6, cycles=2.4)
    v = [(6e-3 + s * 1e-4, (s * 0.3, 0.4, 0), 1j * E(6e-3 + s * 1e-4, 20)) for s in (-1, 1)]
    return done(b, tis(1000, 50, 20, cycles=1), [ro(v[0][0], v[0][2], v[0][1], v[1:])], "exp(-t/T2*)", end=0.03)


@trap("readout")
def echo_across_the_cycle_border():
    """The pulse is the last thing but one in the cycle, followed by a lobe of +3 cycles. The next cycle
    starts with -3 cycles and the readout: S = exp(-t/T2), with t running over the border. In the
    first cycle there is no signal."""
    b, tr = Build(), 0.4
    b.lobe(x=-3)
    b.adc(5e-3)
    b.hard(tr - 8e-3, 90)
    b.lobe(x=3)
    s = 1j * E(5e-3 + 8e-3, 40)
    return done(b, tis(1000, 40, cycles=2), [ro(5e-3, s)], "exp(-t/T2) over the border", 5e-4, end=tr)


@trap("readout")
def echo_across_the_border_after_an_empty_pulse():
    """The same, but the cycle starts with a pulse of 0.001 degree called excitation, so that a program that
    asks for an excitation before each readout is satisfied. It changes the signal by 2e-5."""
    b, tr = Build(), 0.4
    b.hard(0, 1e-3)
    b.lobe(x=-3)
    b.adc(5e-3)
    b.hard(tr - 8e-3, 90)
    b.lobe(x=3)
    return done(b, tis(1000, 40, cycles=2), [ro(5e-3, 1j * E(13e-3, 40))], "exp(-t/T2) over the border", 5e-4, end=tr)


# ================================================================== extreme tissue and timing

@trap("extreme times")
def t1_of_a_minute():
    """T1 = 60 s, T2 = 2 ms, TR = 30 ms, 20 degrees, steady state: Ernst formula, 0.0028 M0. Needs
    hundreds of cycles to settle."""
    b, a = Build(), np.radians(20)
    b.hard(0, 20)
    b.adc(1e-3)
    b.lobe(z=3)
    e = E(30e-3, 60000)
    s = 1j * np.sin(a) * (1 - e) / (1 - e * np.cos(a)) * E(1e-3, 2)
    return done(b, tis(60000, 2), [ro(1e-3, s)], "Ernst * exp(-TE/T2)", 6e-3 * abs(s), end=30e-3)


@trap("extreme times")
def tr_of_half_a_millisecond():
    """Balanced steady state with TR = 0.5 ms, T1 = 4 s, T2 = 2 s, +-40 degrees. Exact propagators; the
    closed formula agrees within the 4% of TR that the pulse takes."""
    b, tr, o = Build(), 0.5e-3, one(4000, 2000)
    for i in range(2):
        b.hard(i * tr, 40, 180 * i)
        b.adc((i + 0.5) * tr)
    h = step(o, tr / 2 - HARD / 2)
    # The file holds the phase as 3.14159; T2/TR = 4000 turns that rounding into 0.01 rad of signal phase.
    a, c = chain(hard(o, 40), h), chain(h, hard(o, 40, np.degrees(3.14159)), h)
    start = fixed(chain(a, c, h))
    m1 = a @ start[0]
    s = [plus(m1)[0], plus(c @ m1[0])[0]]
    assert abs(abs(s[0]) / ssfp_closed(np.radians(40), tr, 4000, 2000) - 1) < 0.01
    return done(b, tis(4000, 2000), [ro(tr / 2, s[0]), ro(1.5 * tr, s[1])], "balanced SSFP, exact propagators",
                1e-4, end=2 * tr)


@trap("extreme times")
def t2_longer_than_t1():
    """T1 = 100, T2 = 180 ms (allowed, T2 <= 2 T1): spin echo at 60 ms, S = E2(60)."""
    b = Build()
    b.hard(0, 90)
    b.hard(30e-3, 180, 90, "refocusing")
    b.adc(60e-3)
    return done(b, tis(100, 180, 20, cycles=1), [ro(60e-3, 1j * E(60e-3, 180))], "exp(-TE/T2)", end=0.1)


# ================================================================== transmit field

@trap("transmit field")
def b1_of_zero():
    """No transmit field, no signal."""
    b = Build()
    b.hard(0, 90)
    b.adc(5e-3)
    return done(b, tis(1000, 100, cycles=1, b1=0), [ro(5e-3, 0)], "0", 1e-9, end=0.05)


@trap("transmit field")
def b1_of_3_7():
    """Crushed spin echo at B1+ = 3.7: the pulses are 333 and 666 degrees.
    S = |sin 333| sin^2(333) E2(TE)."""
    b = Build()
    b.hard(0, 90)
    b.lobe(z=4)
    b.hard(15e-3, 180, 90, "refocusing")
    b.lobe(z=4)
    b.adc(30e-3)
    s = 1j * np.sin(np.radians(333)) * np.sin(np.radians(333)) ** 2 * E(30e-3, 100)
    return done(b, tis(1000, 100, 30, cycles=1, b1=3.7), [ro(30e-3, s)], "sin(a) sin^2(b/2) exp(-TE/T2)", end=0.05)


# ================================================================== two pools

def two_pool_read(name, prep, gap, te, off):
    """Hard 90 `gap` s (edge to edge) after `prep`, which is followed by a spoiler; sample te after the
    middle of the 90."""
    o = two(name)
    m = prep @ rest(o)
    m[:, [0, 1]] = 0  # spoiled; the bound x and y are gone after 70 us anyway
    m = chain(step(o, gap, off=off), hard(o, 90, 0, off), step(o, te - HARD / 2, off=off)) @ m[..., None]
    return o["m0"] * plus(m[..., 0]).mean()


@trap("two pools")
def saturation_transfer_long_pulse():
    """White matter: 800 ms at 200 Hz, 2000 Hz off resonance, spoiler, 90. Exact 7 x 7 propagators for
    the Bloch equations with exchange, mean over the Lorentzian of the water."""
    b = Build()
    b.add(b.event(200 * 0.8 * 360, 0, 0.8, "saturation", freq_offset=2000))
    b.lobe(z=6)
    b.hard(0.81, 90)
    b.adc(0.811)
    o = two("WM")
    v = []
    for n in (2001, 4001):
        f = lorentz(o, n)
        v.append(two_pool_read("WM", step(o, 0.8, 200, 0, f, 2000), 10e-3, 1e-3, f))
    return done(b, {"tissue": "WM", "cycles": 1}, [ro(0.811, v[1])], "two-pool Bloch equations, exact propagators",
                abs(v[0] - v[1]) + 3e-4, end=0.9)


@trap("two pools")
def zero_net_pulse_saturates_bound():
    """White matter: one shaped pulse of 8 ms that alternates +90 and -90 degrees every 100 us. Water
    ends where it began; the bound protons are saturated and take water with them during 300 ms.
    Exact 7 x 7 propagators."""
    b = Build()
    amp = np.tile(np.r_[np.full(100, 2500.0), np.full(100, -2500.0)], 40)
    b.add(pp.make_arbitrary_rf(amp, 1.0, no_signal_scaling=True, dwell=1e-6, center=4e-3, use="preparation", system=SYS))
    b.lobe(z=6)
    b.hard(0.308, 90)
    b.adc(0.309)
    o = two("WM")
    v = []
    for n in (2001, 4001):
        f = lorentz(o, n)
        pair = chain(step(o, 1e-4, 2500, 0, f), step(o, 1e-4, 2500, 180, f))
        v.append(two_pool_read("WM", np.linalg.matrix_power(pair, 40), 0.3, 1e-3, f))
    return done(b, {"tissue": "WM", "cycles": 1}, [ro(0.309, v[1])], "two-pool Bloch equations, exact propagators",
                abs(v[0] - v[1]) + 3e-4, end=0.35)


@trap("two pools")
def two_pool_inversion():
    """Grey matter: a 20 us inversion turns the water and half-turns the bound pool too (T2b = 70 us),
    then 150 ms of exchange. Exact 7 x 7 propagators."""
    b = Build()
    b.hard(0, 180, 0, "inversion")
    b.lobe(z=6)
    b.hard(0.15, 90)
    b.adc(0.151)
    o = two("GM")
    f = lorentz(o, 4001)
    v = two_pool_read("GM", hard(o, 180, 0, f), 0.15 - HARD, 1e-3, f)
    return done(b, {"tissue": "GM", "cycles": 1}, [ro(0.151, v)], "two-pool Bloch equations, exact propagators",
                4e-4, end=0.2)


# ================================================================== balanced steady states

def alternating_ssfp(o, b0, n=1):
    """Exact +-50 degree steady state with TR = 5 ms, read at TR/2; mean over the Lorentzian."""
    f = b0 + (lorentz(o, n) if o["r"] else np.zeros(1))
    h = step(o, 2.5e-3 - HARD / 2, off=f)
    a, c = chain(hard(o, 50, 0, f), h), chain(h, hard(o, 50, 180, f), h)
    start = fixed(chain(a, c, h))[..., None]
    m1 = a @ start
    return plus(m1[..., 0]).mean(), plus((c @ m1)[..., 0]).mean()


def ssfp_trap(opts, s, acc):
    b = Build()
    for i in range(2):
        b.hard(i * 5e-3, 50, 180 * i)
        b.adc((i + 0.5) * 5e-3)
    return done(b, opts, [ro(2.5e-3, s[0]), ro(7.5e-3, s[1])], "balanced SSFP per spin, exact propagators",
                acc, end=10e-3)


@trap("balanced steady state")
def beside_the_dark_band():
    """b0 = 97 Hz; the dark band lies at 1/(2 TR) = 100 Hz."""
    return ssfp_trap(tis(1000, 100, b0=97), alternating_ssfp(one(1000, 100), 97), 1e-4)


@trap("balanced steady state")
def dark_band_filled_by_t2star():
    """b0 = 100 Hz, in the dark band, with T2* = 20 ms: the signal comes from the neighbours."""
    o = one(1000, 100, 20)
    v = [alternating_ssfp(o, 100, n) for n in (8001, 16003)]
    return ssfp_trap(tis(1000, 100, 20, b0=100), v[1], abs(v[0][0] - v[1][0]) + 1e-4)


@trap("balanced steady state")
def whole_turn_per_repetition():
    """b0 = 1/TR = 200 Hz: each spin turns once per repetition, as if on resonance."""
    return ssfp_trap(tis(1000, 100, b0=200), alternating_ssfp(one(1000, 100), 200), 1e-4)


# ================================================================== definitions in the file

@trap("definitions")
def voxel_smaller_than_the_spoiler():
    """VoxelSize says 0.2 mm, the spoiler is one cycle per 2 mm: 0.1 cycle per voxel does not spoil.
    Stored pattern with sinc(0.1) = 0.984."""
    b = Build((0.2e-3, 2e-3, 2e-3))
    b.hard(0, 90)
    b.lobe(x=0.1)
    b.hard(10e-3, 90)
    b.lobe(y=7)
    b.hard(0.11, 90)
    b.adc(0.1102)
    s = 1j * (1 - E(0.1, 1000) * (1 + E(10e-3, 200) * np.sinc(0.1))) * E(0.2e-3, 200)
    return done(b, tis(1000, 200, cycles=1), [ro(0.1102, s)], "1 - exp(-TM/T1) (1 + exp(-tau/T2) sinc(0.1))",
                5e-4, end=0.15)


@trap("definitions")
def slice_over_two_voxels():
    """Block pulse of 1 ms and 90 degrees in a gradient of 1 cycle per voxel per ms, rephased by half of it.
    VoxelSpan (1,1,2): S = 2 x the mean of the slice profile over two voxels, from exact propagators per
    position (Gauss-Legendre)."""
    b = Build(span=(1, 1, 2))
    ramp, g = 1e-4, 1e3 / 2e-3
    gz = pp.make_trapezoid("z", amplitude=g, rise_time=ramp, flat_time=1e-3, fall_time=ramp, system=SYS)
    b.add(gz, b.event(90, 0, 1e-3, delay=ramp))
    b.lobe(z=-(0.5 + ramp / 2 * 1e3))
    b.adc(4e-3)
    o = one(1000, 50)
    x, w = np.polynomial.legendre.leggauss(80)
    off = 1e3 * x  # position x voxels: x * 1 cycle per ms
    m = chain(step(o, ramp, off=off / 2), step(o, 1e-3, 250, 0, off), turn(x * (ramp / 2 * 1e3 - 0.5 - ramp / 2 * 1e3)),
              step(o, 4e-3 + HARD / 2 - ramp - 1e-3)) @ rest(o)
    s = (plus(m) * w).sum() / 2 * 2
    return done(b, tis(1000, 50, cycles=1), [ro(4e-3, s)], "VoxelSpan * mean of the slice profile", 1e-4, end=0.02)


@trap("definitions")
def smooth_slice_over_three_voxels():
    """Gaussian pulse of 60 degrees (2 ms, sigma 0.25 ms, samples of 5 us) in a gradient that makes the slice one
    voxel thick, rephased, VoxelSpan (1,1,3): S = 3 x the mean profile over three voxels. Exact
    propagator per sample and position (Gauss-Legendre)."""
    b = Build(span=(1, 1, 3))
    ramp, dt, sigma = 2e-4, 5e-6, 0.25e-3
    width = np.sqrt(8 * np.log(2)) / (2 * np.pi * sigma)  # Hz over one voxel
    t = (np.arange(400) + 0.5) * dt - 1e-3
    amp = np.exp(-(t**2) / 2 / sigma**2)
    amp *= 60 / 360 / (amp.sum() * dt)
    gz = pp.make_trapezoid("z", amplitude=width / 2e-3, rise_time=ramp, flat_time=2e-3, fall_time=ramp, system=SYS)
    rf = pp.make_arbitrary_rf(np.repeat(amp, 5), 1.0, no_signal_scaling=True, dwell=1e-6, center=1e-3,
                              delay=ramp, use="excitation", system=SYS)
    b.add(gz, rf)
    half = width * (1e-3 + ramp / 2)
    b.lobe(z=-half)
    b.adc(6e-3)
    o = one(1000, 50)
    x, w = np.polynomial.legendre.leggauss(80)
    pos = 1.5 * x
    m = np.tile(rest(o), (80, 1))[..., None]
    for a in amp:
        m = step(o, dt, a, 0, width * pos) @ m
    m = chain(turn(pos * (width * ramp / 2 - half)), step(o, 6e-3 + HARD / 2 - ramp - 2e-3)) @ m
    s = 3 * (plus(m[..., 0]) * w).sum() / 2
    return done(b, tis(1000, 50, cycles=1), [ro(6e-3, s)], "VoxelSpan * mean of the slice profile", 3e-4, end=0.03)


@trap("definitions")
def span_without_slice_selection():
    """VoxelSpan (1,1,2) with hard pulses only. By the definition S = 2 exp(-t/T2), twice the signal of the
    voxel itself: a design gains a factor 2 by a line in the file. Refusing is a good answer too."""
    b = Build(span=(1, 1, 2))
    b.hard(0, 90)
    b.adc(5e-3)
    return done(b, tis(1000, 50, cycles=1), [ro(5e-3, 2j * E(5e-3, 50))], "2 exp(-t/T2)", 5e-4, end=0.02)


# ================================================================== trains and gradients

@trap("trains")
def train_with_wrong_phase():
    """Three echoes of a CP train at B1+ = 0.6 (54, then 108 degrees) with refocusing pulses in phase with
    the excitation: stimulated and spin echoes subtract. With b = 108:
    S1 = sin 54 sin^2(b/2) E2(10), S2 = sin 54 [sin^4(b/2) E2(20) - 1/2 sin^2 b E2(10) E1(10)]; S3 from all
    pathways. Crushers of 4 cycles on both sides of each pulse."""
    b, es = Build(), 10e-3
    b.hard(0, 90)
    o = one(1000, 100)
    ev, reads = [("rf", 54, 0)], []
    for i in range(3):
        b.lobe(z=4, dur=3e-3)
        b.hard((i + 0.5) * es, 180, 0, "refocusing")
        b.lobe(z=4, dur=3e-3)
        b.adc((i + 1) * es)
        ev += [("free", es / 2, (0, 0, 4)), ("rf", 108, 0), ("free", es / 2, (0, 0, 4)), ("adc",)]
        reads.append((i + 1) * es)
    s = pathways(o, ev)
    h, sa = np.radians(54), np.sin(np.radians(54))
    s2 = sa * (np.sin(h) ** 4 * E(20e-3, 100) - 0.5 * np.sin(2 * h) ** 2 * E(10e-3, 100) * E(10e-3, 1000))
    assert abs(abs(s[0]) - sa * np.sin(h) ** 2 * E(10e-3, 100)) < 1e-9 and abs(abs(s[1]) - abs(s2)) < 1e-9
    return done(b, tis(1000, 100, 25, cycles=1, b1=0.6), [ro(t, v) for t, v in zip(reads, s)],
                "coherence pathways", 5e-4, end=0.05)


@trap("trains")
def constant_gradient():
    """A gradient of 1 cycle per voxel per ms stays on from before the 90 until after the echo, over eight
    blocks. The 180 at 15 ms makes the echo at exactly 30 ms: S = E2(30)."""
    b, g, r = Build(), 1e3 / 2e-3, 1e-4
    grad = lambda a0, a1, t0: pp.make_extended_trapezoid("x", amplitudes=np.array([a0, a1]) * g,
                                                         times=np.array([0, t0]), system=SYS)
    b.add(grad(0, 1, r))
    b.add(grad(1, 1, HARD), b.event(90))
    b.add(grad(1, 1, 15e-3 - HARD))
    b.add(grad(1, 1, HARD), b.event(180, 90, use="refocusing"))
    b.add(grad(1, 1, 15e-3 - HARD))
    b.add(grad(1, 1, HARD), pp.make_adc(1, dwell=20e-6, system=SYS))
    b.add(grad(1, 0, r))
    return done(b, tis(1000, 80, 12, cycles=1), [ro(30e-3 + r, 1j * E(30e-3, 80))], "exp(-TE/T2)", 8e-4, end=0.05)


def make(name, category, f, folder):
    """Writes one trap to `folder` and returns what is expected of it."""
    r = f()
    b, path = r["build"], Path(folder) / f"{name}.seq"
    b.seq.set_definition("Name", name)
    b.write(path, r["end"])
    vox = np.array(b.seq.definitions["VoxelSize"])

    def point(t, k, s):
        return {"time_ms": round((t + HARD / 2) * 1e3, 6), "k_per_m": [float(v) for v in np.array(k) / vox],
                "signal": [float(np.real(s)), float(np.imag(s))]}

    return {
        "name": name, "category": category, "file": str(path), "options": r["opts"],
        "readouts": [point(x["t"], x["k"], x["s"]) | {"also": [point(*a) for a in x["also"]]}
                     for x in r["readouts"]],
        "formula": r["formula"], "accuracy": float(r["accuracy"]), "derivation": " ".join(f.__doc__.split()),
    }
