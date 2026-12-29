"""Searches for sequences on which `vlab` gives a wrong signal without saying so.

A design is a list of blocks: pulses, gradients, bipolar pairs, waits and readouts, with any label
on any pulse. Some designs move: the spins flow and diffuse, for a few cycles from rest.
An evolution strategy changes designs and keeps those on which `vlab` and the reference differ most.
A difference counts only as far as it exceeds three standard errors of the reference.
"""

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pypulseq as pp

ROOT = Path(os.environ.get("VLAB_ROOT", Path(__file__).resolve().parents[2]))
VLAB = os.environ.get("VLAB", ROOT / "target" / "release" / "vlab")  # another version, to test this script
LINE = os.environ.get("VLAB_LINE") == "1"  # hunt in the frequency line; workers inherit it
VOXEL = 1e-3
LIMIT = 0.02  # a larger difference without a warning is a leak
# Below this fraction of the equilibrium, 2% of a signal cannot matter. With all 600 s of a scan read
# out, the noise of a voxel of 0.8 mm is 4.2e-5; over the largest lesion,
# some 5,900 voxels, its mean is 5.5e-7. An error of LIMIT times FLOOR stays below a tenth of that.
FLOOR = 3e-6
SPINS = (2**12, 2**15)  # to screen, and to confirm
SYSTEM = pp.Opts(max_grad=200, grad_unit="mT/m", max_slew=5000, slew_unit="T/m/s", B0=7.0,
                 rf_raster_time=1e-5, grad_raster_time=1e-5, block_duration_raster=1e-5, adc_raster_time=1e-7)
USES = ["excitation", "refocusing", "inversion", "saturation", "preparation"]
TISSUES = [  # in seconds: cortex, white matter and fluid with one pool, a short T2*, two pools, and
    # fluid without a spread of frequencies (T2* = T2), where only the places of the spins dephase
    {"t1": 2.0, "t2": 0.055, "t2star": 0.033}, {"t1": 1.3, "t2": 0.046, "t2star": 0.027},
    {"t1": 4.4, "t2": 0.141, "t2star": 0.1}, {"t1": 0.5, "t2": 0.05, "t2star": 0.01},
    "GM", "WM", {"t1": 4.4, "t2": 0.141, "t2star": 0.141}]


BOTH_MISS = [(67, 30, -13), (23, 31, 92), (90, 61, 79)]  # k . steps a multiple of 1024 and of 1021


def two_pools(name):
    """The reference asks for seconds; the table holds milliseconds. Also the proton density."""
    with open(ROOT / "data" / "brain_7t.csv", newline="") as f:
        v = {r["parameter"]: float(r["value"]) for r in csv.DictReader(f) if r["tissue"] == name}
    keep = {k: v[k] for k in ("bound_fraction", "k_bound_to_water", "r1_water", "r1_bound")}
    return keep | {"t2_water": v["t2"] / 1e3, "t2_bound": v["t2_bound"] / 1e3, "t2star": v["t2star"] / 1e3}, v["m0"]


def raster(t):
    return max(1, round(t / 1e-5)) * 1e-5


def log_uniform(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def new_block(rng, kind=None):
    """Any kind of block. Labels lean towards excitation, or most designs have nothing to read."""
    kind = kind or rng.choice(["pulse", "pulse", "gradient", "gradient", "bipolar", "wait", "read"])
    if kind == "pulse":
        return {"kind": kind, "use": rng.choice([*USES, "excitation", "refocusing", "excitation"]),
                "angle": rng.choice([rng.uniform(5, 360), 90, 180]),
                "duration": log_uniform(rng, 5e-5, 2e-2), "phase": rng.choice([0, 90, 180, 270, rng.uniform(0, 360)]),
                "freq": rng.choice([0, 0, 0, rng.uniform(-300, 300)]),
                # The shape of the pulse, and a gradient under it that selects a slab of this many voxels.
                "shape": rng.choice(["block", "block", "block", "sinc", "gauss", "hypsec"]),
                "tbw": rng.uniform(2, 8), "slice": rng.choice([0, 0, 0, log_uniform(rng, 0.3, 5)]),
                "axis": rng.choice("xyz")}
    if kind == "gradient":  # cycles per voxel along x, y and z
        area = [rng.choice([0, rng.randint(-8, 8), rng.uniform(-20, 20)]) for _ in range(3)]
        if rng.random() < 0.05:  # so strong that a regular grid of spins may seem in phase again
            area[rng.randrange(3)] = rng.choice([256, 1000, 1021, 1024, 2048, 4096])
        elif rng.random() < 0.1:  # whole cycles along every axis: a lattice may miss such a spoiler
            area = [rng.randint(-80, 80) for _ in range(3)]
            if rng.random() < 0.3:  # the only three up to 100 cycles that both lattices of 1024 and 1021 miss
                sign = rng.choice([1, -1])
                area = [sign * v for v in rng.choice(BOTH_MISS)]

        return {"kind": kind, "area": area, "duration": log_uniform(rng, 5e-4, 5e-3)}
    if kind == "bipolar":  # weighs diffusion and flow: two lobes, of opposite sign or (for an echo) the same
        area = [rng.choice([0, 0, rng.uniform(-80, 80)]) for _ in range(3)]
        area[rng.randrange(3)] = rng.choice([1, -1]) * log_uniform(rng, 2, 80)
        return {"kind": kind, "area": area, "duration": log_uniform(rng, 5e-4, 1e-2),
                "gap": rng.choice([0, log_uniform(rng, 1e-4, 3e-2)]), "same": rng.random() < 0.3}
    if kind == "wait":
        return {"kind": kind, "duration": log_uniform(rng, 1e-4, 0.3)}
    return {"kind": kind, "duration": log_uniform(rng, 2e-4, 1e-2), "area": rng.choice([0, 0, rng.uniform(-4, 4)])}


def new_motion(rng):
    """Most designs stand still and reach their steady state. A moving one runs a few cycles from rest,
    as `vlab` asks; blood flows up to about 0.5 m/s, and water diffuses up to about 3 um^2/ms."""
    if rng.random() < 0.6:
        return {"cycles": None, "velocity": [0.0, 0.0, 0.0], "diffusion": 0.0}
    speed = rng.choice([0.0, log_uniform(rng, 1e-3, 0.5)])
    way = np.array([rng.gauss(0, 1) for _ in range(3)])
    return {"cycles": rng.randint(1, 3), "velocity": [float(x) for x in speed * way / np.linalg.norm(way)],
            "diffusion": rng.choice([0.0, rng.uniform(0.1, 3.2)]) if speed else rng.uniform(0.1, 3.2)}


def new_design(rng):
    blocks = [new_block(rng, "pulse"), *(new_block(rng) for _ in range(rng.randint(1, 7))), new_block(rng, "read")]
    blocks[0]["use"] = "excitation"
    return {"blocks": blocks, "recovery": log_uniform(rng, 1e-3, 3), "tissue": rng.randrange(len(TISSUES)),
            "b1": rng.choice([1.0, rng.uniform(0.4, 1.4)]), "b0": rng.choice([0.0, rng.uniform(-200, 200)]),
            **new_motion(rng)}


def motion(design):
    """Cycles, velocity in m/s and diffusion in um^2/ms; designs from before motion stand still."""
    return (design.get("cycles"), design.get("velocity", [0.0, 0.0, 0.0]), design.get("diffusion", 0.0))


def mutate(design, rng):
    d = json.loads(json.dumps(design))
    for _ in range(rng.choice([1, 1, 2, 3])):
        blocks = d["blocks"]
        i = rng.randrange(len(blocks))
        what = rng.random()
        if what < 0.12 and len(blocks) < 14:
            blocks.insert(i + 1, new_block(rng))
        elif what < 0.2 and len(blocks) > 2 and 0 < i < len(blocks) - 1:
            del blocks[i]
        elif what < 0.26 and len(blocks) < 13:
            blocks.insert(i + 1, dict(blocks[i]))
        elif what < 0.4:
            key = rng.choice(["recovery", "tissue", "b1", "b0", "motion"])
            if key == "motion":
                d.update(new_motion(rng))
            else:
                d[key] = new_design(rng)[key]
        else:
            b, fresh = blocks[i], new_block(rng, blocks[i]["kind"])
            key = rng.choice([k for k in b if k != "kind"])
            if rng.random() < 0.3 or isinstance(b[key], (str, bool)):
                b[key] = fresh[key]
            elif isinstance(b[key], list):
                axis = rng.randrange(3)
                b[key][axis] = float(b[key][axis]) + rng.gauss(0, 0.5)
            else:
                b[key] = float(b[key]) * np.exp(rng.gauss(0, 0.2)) if b[key] else fresh[key]
    d["blocks"][0]["use"] = "excitation"
    return d


def lobe(channel, cycles, duration, *, system=None):
    return pp.make_trapezoid(
        channel, area=cycles / VOXEL, duration=duration, system=SYSTEM if system is None else system
    )


def long_enough(t, areas):
    """Gradients may be about 120 mT/m; with a weaker request the lobe is as long as asked for."""
    return raster(max(t, 2e-4, 1e-4 + max(abs(a) for a in areas) / VOXEL / 5e6))


def pulse(b, t, *, system=None):
    """The events of a pulse block: the pulse, and the gradient under it if it selects a slab."""
    system = SYSTEM if system is None else system
    angle = np.radians(min(abs(b["angle"]), 720))
    shape, thick = b.get("shape", "block"), b.get("slice", 0) * VOXEL
    common = {"phase_offset": np.radians(b["phase"]), "freq_offset": b["freq"], "use": b["use"],
              "system": system}
    if shape == "block":
        t = raster(max(t, angle / (2 * np.pi * 4000)))  # at most about 94 uT
        if not thick:
            return [pp.make_block_pulse(angle, duration=t, **common)]
        g = pp.make_trapezoid(b.get("axis", "z"), amplitude=1 / (t * thick), flat_time=t, system=system)
        return [pp.make_block_pulse(angle, duration=t, delay=g.rise_time, **common), g]
    t = raster(min(max(t, 5e-4), 1e-2))
    selective = {"slice_thickness": thick, "return_gz": True} if thick else {}
    if shape == "hypsec":
        made = pp.make_adiabatic_pulse("hypsec", duration=t, **selective, **common)
    else:
        make = pp.make_sinc_pulse if shape == "sinc" else pp.make_gauss_pulse
        made = make(angle, duration=t, time_bw_product=b.get("tbw", 4), **selective, **common)
    if not thick:
        return [made]
    rf, g = made[0], made[1]
    g.channel = b.get("axis", "z")
    return [rf, g]


def write(design, path):
    """Raises ValueError or AssertionError if PyPulseq cannot make the design."""
    seq = pp.Sequence(system=SYSTEM)
    for b in design["blocks"]:
        t = raster(min(b["duration"], 0.5))
        if b["kind"] == "pulse":
            seq.add_block(*pulse(b, t))
        elif b["kind"] == "gradient":
            t = long_enough(t, b["area"])
            lobes = [lobe(c, a, t) for c, a in zip("xyz", b["area"], strict=True) if a]
            if lobes:
                seq.add_block(*lobes)
        elif b["kind"] == "bipolar":
            t = long_enough(t, b["area"])
            second = b["area"] if b.get("same") else [-a for a in b["area"]]
            for areas in (b["area"], second):
                seq.add_block(*[lobe(c, a, t) for c, a in zip("xyz", areas, strict=True) if a])
                if areas is b["area"] and b["gap"] > 0:
                    seq.add_block(pp.make_delay(raster(b["gap"])))
        elif b["kind"] == "wait":
            seq.add_block(pp.make_delay(t))
        else:
            t, samples = long_enough(t, [b["area"]]), 32
            adc = pp.make_adc(samples, dwell=np.floor(t / samples * 1e7) * 1e-7, system=SYSTEM)
            seq.add_block(adc, pp.make_delay(t), *([lobe("x", b["area"], t)] if b["area"] else []))
    seq.add_block(pp.make_delay(raster(design["recovery"])))
    seq.set_definition("VoxelSize", [VOXEL] * 3)
    seq.write(str(path))


def ask_vlab(design, path, *, samples=False, refine=False):
    """The outcome of `vlab`, or the code of its refusal."""
    t = TISSUES[design["tissue"]]
    options = ["--tissue", t] if isinstance(t, str) else [f"--{k}-ms={1e3 * v}" for k, v in t.items()]
    mode = ["--raw", "--all-samples"] if samples else ["--all-echoes"]
    if LINE and not samples:
        mode.append("--frequency-line")
    if refine:
        mode.append("--refine")
    command = [VLAB, "signal", path, *options, *mode, f"--max-memory-mb={VLAB_MB}",
               f"--b1={design['b1']}", f"--b0={design['b0']}"]
    cycles, velocity, diffusion = motion(design)
    if cycles:
        command.append(f"--cycles={cycles}")
    if any(velocity):
        command.append("--velocity=" + ",".join(repr(float(v)) for v in velocity))
    if diffusion:
        command.append(f"--diffusion-um2-ms={diffusion}")
    # Without close_fds the start of the process is about a millisecond faster.
    p = subprocess.run([str(c) for c in command], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "RAYON_NUM_THREADS": "1"}, check=False, close_fds=False)
    out = json.loads(p.stdout)
    return out.get("error", out)


def turn(found, right, error, scale):
    """`found` turned by the one phase per file that is free. It is the least-squares fit with every
    echo weighted by its own noise, so that a noisy echo does not turn a precise one away from the
    reference. An echo counts as known to a tenth of the limit at best, so that precise ones weigh
    alike."""
    sigma = np.maximum(error, 0.1 * LIMIT * scale)
    overlap = np.vdot(found / sigma, right / sigma)
    return found * (overlap / abs(overlap) if abs(overlap) else 1)


def compare(out, design, path, spins, seed, *, samples=False):
    """Largest relative difference, the part of it beyond three standard errors, and details."""
    from reference import simulate

    tissue = TISSUES[design["tissue"]]
    values, m0 = two_pools(tissue) if isinstance(tissue, str) else (tissue, 1.0)
    found = np.array([complex(*s) for s in next(iter(out["tissues"].values()))["signal"]]) / m0
    reads = [(r["time_ms"] / 1e3, tuple(r["k_per_m"])) for r in out["readouts"]]
    if samples:
        from reference import Cycle

        events = Cycle(path).adcs
        expected = [(i, t) for i, adc in enumerate(events) for t in adc.times]
        if len(expected) != len(reads) or any(
            r["adc"] != i or abs(r["time_ms"] / 1e3 - t) > 1e-12
            for (i, t), r in zip(expected, out["readouts"], strict=True)
        ):
            raise ValueError("the ADC events or sample times differ")
        reads = [(t, (0.0, 0.0, 0.0)) for _, t in expected]
    cycles, velocity, diffusion = motion(design)
    ref = simulate(str(path), values, b1=design["b1"], b0=design["b0"], readouts=reads, spins=spins,
                   seed=seed, cycles=cycles, velocity=velocity, diffusion=diffusion * 1e-9,
                   peaks=not samples, span=out.get("voxel_span"))
    right, error, peak = ref.signal, ref.se, ref.peak
    scale = np.maximum(np.abs(right), max(0.1 * np.abs(right).max(), FLOOR))
    turned = turn(found, right, error, scale)
    off = np.abs(turned - right) / scale
    sure = np.maximum(off - 3 * error / scale, 0)
    # A stronger signal at another moment of the same readout than every echo `vlab` gave there.
    adc = np.array([r.get("adc", i) for i, r in enumerate(out["readouts"])])
    if samples:
        # Measure what would be lost if only the primary sample were kept.
        primary = np.array([r["primary"] for r in out["readouts"]])
        peak = np.array([np.abs(right[adc == j]).max() for j in range(len(events))])
        given = np.abs(right[primary])
    else:
        given = np.array([np.abs(right)[adc == j].max(initial=0.0) for j in range(len(peak))])
    missed = np.maximum((peak - given) / np.maximum(given, max(0.1 * np.abs(right).max(), FLOOR)), 0)
    return {"score": float(sure.max()), "off": float(off.max()), "missed": float(missed.max()),
            "vlab": [[z.real, z.imag] for z in turned], "right": [[z.real, z.imag] for z in right],
            "stderr": error.tolist()}


def judge(design, folder, seed):
    path = Path(folder) / f"try_{os.getpid()}.seq"
    try:
        write(design, path)
    except (ValueError, AssertionError) as e:
        return {"outcome": "not made", "why": str(e)[:80], "score": -1.0}
    out = ask_vlab(design, path)
    if "code" in out:
        return {"outcome": out["code"], "why": out["message"].split(": ", 1)[-1][:90], "score": -0.5}
    result = compare(out, design, path, SPINS[0], seed)
    if result["score"] > LIMIT / 2:
        result = compare(out, design, path, SPINS[1], seed + 1)
    if LINE:
        result["line"] = next(iter(out["tissues"].values())).get("frequency_line", False)
    return {"outcome": "leak" if result["score"] > LIMIT else "right", **result}


# Most memory one `vlab` run may take, and the memory that must stay free before another design
# starts. Ten workers with a million spins each once filled the 24 GB of the machine.
VLAB_MB = 1024
RESERVE_MB = 2048


def available_mb():
    """Memory that the system can hand out now, in MB: on macOS free, inactive, speculative and
    purgeable pages (`vm_stat`), elsewhere MemAvailable. None if it cannot be read."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
            page = int(re.search(r"page size of (\d+) bytes", out).group(1))
            kinds = ("free", "inactive", "speculative", "purgeable")
            pages = sum(int(re.search(rf"Pages {k}:\s+(\d+)", out).group(1)) for k in kinds)
            return pages * page / 2**20
        with open("/proc/meminfo") as f:
            return int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) / 2**10
    except (OSError, subprocess.CalledProcessError, AttributeError, ValueError):
        return None


def hunt(tries, seconds, seed, log, workers=1, *, generate=new_design, change=mutate, evaluate=judge):
    """With more than one worker, designs are judged side by side and the order of the log follows
    the order in which they are done; each line still holds its own `n`, so it can be replayed."""
    rng = random.Random(seed)
    start, best = time.time(), []

    def propose():
        fresh = len(best) < 12 or rng.random() < 0.35
        return generate(rng) if fresh else change(rng.choice(best)[1], rng)

    def note(f, n, design, result):
        nonlocal best
        f.write(json.dumps({"seed": seed, "n": n, **result, "design": design}) + "\n")
        f.flush()
        if result["outcome"] == "right":  # a known leak would otherwise draw all attention
            best = sorted([*best, (result["score"], design)], key=lambda b: -b[0])[:24]

    with tempfile.TemporaryDirectory() as folder, open(log, "a") as f:
        if workers == 1:
            for n in range(tries):
                if time.time() - start > seconds:
                    break
                design = propose()
                note(f, n, design, evaluate(design, folder, seed * 1_000_003 + n))
            return
        # One thread each for `vlab` and numpy, so that the workers do not get in each other's way.
        for name in ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[name] = "1"
        running, n, short, looked, free = {}, 0, 0, 0.0, None
        with ProcessPoolExecutor(workers) as pool:
            while running or (n < tries and time.time() - start <= seconds):
                # A new design waits while memory is short, unless nothing else runs. Looking
                # costs a few milliseconds, so at most twice a second.
                if time.time() - looked > 0.5:
                    free, looked = available_mb(), time.time()
                if running and free is not None and free < RESERVE_MB:
                    short += 1
                    if short == 1:
                        print(f"hunter: {free:.0f} MB free, below {RESERVE_MB}: waiting", file=sys.stderr)
                else:
                    short = 0
                while (not short and len(running) < 2 * workers and n < tries
                       and time.time() - start <= seconds):
                    design = propose()
                    running[pool.submit(evaluate, design, folder, seed * 1_000_003 + n)] = (n, design)
                    n += 1
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for job in done:
                    note(f, *running.pop(job), job.result())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--tries", type=int, default=100)
    a.add_argument("--seconds", type=float, default=50)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--log")
    a.add_argument("--compartment", action="store_true", help="hunt in vlab compartment")
    a.add_argument("--workers", type=int, default=os.cpu_count(), help="designs judged side by side")
    o = a.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if o.compartment:
        import compartment_hunter as ch

        hunt(o.tries, o.seconds, o.seed, o.log or "compartment.jsonl", max(1, o.workers),
             generate=ch.new_design, change=ch.mutate, evaluate=ch.judge)
    else:
        hunt(o.tries, o.seconds, o.seed, o.log or "hunt.jsonl", max(1, o.workers))
