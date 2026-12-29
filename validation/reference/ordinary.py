"""Seven common sequences in vlab, KomaMRI, MRzero and JEMRIS, and diffusion and flow against a formula.

    JEMRIS=<program> uv run --locked --group mrzero python validation/reference/ordinary.py --out results/comparisons/ordinary --work <folder>

The times are a separate step, `--times`, for a moment when nothing else runs on the computer. It reads the best
settings of MRzero from the table of errors and writes `times.csv`.
"""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fair
import numpy as np
import pypulseq as pp
from hunter import ROOT, VLAB, VOXEL
from reference import Cycle

TISSUE = {"t1": 1.292, "t2": 0.046, "t2star": 0.030}
B0, B1 = 20.0, 0.9
SYSTEM = fair.SYSTEM
PLAIN = (1, "200 states")
MRZERO = [(parts, states) for parts in (1, 4, 16, 64) for states in fair.STATES]
SPINS = 2**14
D = 0.7  # um^2/ms
SPEEDS = (0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)  # m/s
GAMMA = 42.577478518e6
REPEATS = 3  # of every time


def lobe(axis, cycles, t):
    return pp.make_trapezoid(axis, area=cycles / VOXEL, duration=t, system=SYSTEM)


def block(angle, t=5e-4, phase=0.0, use="excitation"):
    return pp.make_block_pulse(np.radians(angle), duration=t, phase_offset=phase, system=SYSTEM, use=use)


def read(cycles=1, samples=16, sign=1, t=2e-3):
    """A readout over one cycle per voxel, as in an image, with its centre halfway the flat top."""
    g = pp.make_trapezoid("x", flat_area=sign * cycles / VOXEL, flat_time=t, system=SYSTEM)
    return g, pp.make_adc(samples, dwell=t / samples, delay=g.rise_time, system=SYSTEM)


def back(g, share=-0.5, t=1e-3):
    return pp.make_trapezoid("x", area=share * g.area, duration=t, system=SYSTEM)


def gre(seq, count, angle, spoil=True):
    g, adc = read()
    for n in range(count):
        seq.add_block(block(angle, phase=np.radians(117 * n * (n + 1) / 2 % 360) if spoil else 0))
        seq.add_block(back(g))
        seq.add_block(g, adc)
        seq.add_block(lobe("z", 2, 1.5e-3), back(g, t=1.5e-3))
        seq.add_block(pp.make_delay(2e-3))


def bssfp(seq):
    g, adc = read()
    for n in range(64):
        seq.add_block(block(30, phase=np.pi * (n % 2)))
        seq.add_block(back(g))
        seq.add_block(g, adc)
        seq.add_block(back(g))


def selective(angle, use, phase=0.0):
    rf, gz, _ = pp.make_sinc_pulse(np.radians(angle), duration=3e-3, slice_thickness=2 * VOXEL, time_bw_product=4,
                                   apodization=0.5, phase_offset=phase, return_gz=True, system=SYSTEM, use=use)
    return rf, gz


def spin_echo(seq, echoes=1, angle=180, half=10e-3):
    """Echoes every 2 * half, with crushers around every refocusing pulse."""
    g, adc = read()
    rf, gz = selective(90, "excitation")
    seq.add_block(rf, gz)
    rewind = pp.make_trapezoid("z", area=-gz.area / 2, duration=1.5e-3, system=SYSTEM)
    crush = [lobe("z", 2, 1.5e-3), lobe("y", 2, 1.5e-3)]
    pre = back(g, 0.5, 1.5e-3)
    rf2, gz2 = selective(angle, "refocusing", np.pi / 2)
    length = lambda *b: max(pp.calc_duration(x) for x in b)
    seq.add_block(rewind, pre)
    used = length(gz) / 2 + length(rewind) + length(*crush) + length(gz2) / 2
    seq.add_block(pp.make_delay(round((half - used) / 1e-5) * 1e-5))
    wait = round((half - length(gz2) / 2 - length(*crush) - length(g) / 2) / 1e-5) * 1e-5
    for n in range(echoes):
        if n:
            seq.add_block(pp.make_delay(wait))
        seq.add_block(*crush)
        seq.add_block(rf2, gz2)
        seq.add_block(*crush)
        seq.add_block(pp.make_delay(wait))
        seq.add_block(g, adc)


def steam(seq):
    g, adc = read()
    seq.add_block(block(90))
    seq.add_block(back(g, 0.5), lobe("y", 1.5, 1e-3))
    seq.add_block(pp.make_delay(4e-3))
    seq.add_block(block(90, use="preparation"))
    seq.add_block(lobe("z", 4, 2e-3))
    seq.add_block(pp.make_delay(20e-3))
    seq.add_block(block(90, use="excitation"))
    seq.add_block(lobe("y", 1.5, 1e-3))
    seq.add_block(pp.make_delay(3e-3))
    seq.add_block(g, adc)


def epi(seq):
    seq.add_block(block(60))
    g, _ = read(1, 16, t=4.8e-4)
    seq.add_block(back(g))
    for n in range(32):
        seq.add_block(*read(1, 16, 1 if n % 2 == 0 else -1, t=4.8e-4))


def mp2rage(seq):
    rf = pp.make_adiabatic_pulse("hypsec", duration=10e-3, beta=700, mu=5, system=SYSTEM, use="inversion")
    rf.signal = rf.signal / np.abs(rf.signal).max() * 15e-6 * GAMMA
    seq.add_block(rf)
    seq.add_block(lobe("z", 10, 5e-3))
    seq.add_block(pp.make_delay(0.5))
    gre(seq, 32, 5)
    seq.add_block(pp.make_delay(1.0))
    gre(seq, 32, 6)


SEQUENCES = {"spoiled gradient echo": lambda s: gre(s, 64, 12), "balanced SSFP": bssfp, "spin echo": spin_echo,
             "turbo spin echo": lambda s: spin_echo(s, 16, 150, 6.5e-3), "stimulated echo": steam,
             "echo planar": epi, "MP2RAGE": mp2rage}


def save(build, path):
    seq = pp.Sequence(system=SYSTEM)
    build(seq)
    seq.add_block(pp.make_delay(5e-3))
    ok, report = seq.check_timing()
    if not ok:
        raise ValueError(f"{path.stem}: {report[:3]}")
    seq.set_definition("VoxelSize", [VOXEL] * 3)
    seq.write(str(path))


def item(name, build, work):
    path = work / (name.replace(" ", "_") + ".seq")
    save(build, path)
    times = np.concatenate([a.times for a in Cycle(str(path)).adcs])
    task = {"name": name, "file": str(path), **TISSUE, "b0": B0, "b1": B1, "cycles": 1}
    want, error = fair.reference({"task": task, "times": times}, seed=1, spins=2**18)
    fair.check_reference(want, error, times)
    print(f"{name}: {len(times)} samples, reference uncertain by {(error / fair.sized(want)).max():.2%}", flush=True)
    return {"task": task, "times": times, "want": want, "error": error}


def koma(items, flow, work, repeats):
    (work / "ordinary.json").write_text(json.dumps({"tasks": [i["task"] for i in items], "flow": flow, "repeats": repeats,
                                                  "spins": fair.places()["sobol"][0][:SPINS].T.tolist()}))
    subprocess.run(["julia", f"--project={ROOT / 'validation'}", "-t", "4", str(Path(__file__).with_suffix(".jl")),
                    str(work / "ordinary.json"), str(work / "koma.json")], check=True, stdout=subprocess.DEVNULL,
                   stderr=(work / "koma.log").open("w"))
    return json.loads((work / "koma.json").read_text())


def best(ask):
    found = [ask() for _ in range(REPEATS)]
    if "off" in found[0]:
        found[0]["s"] = float(np.median([f["s"] for f in found]))
    return found[0]


def mrzero(i):
    """MRzero as it comes, and the most accurate of all its settings."""
    with ThreadPoolExecutor(2) as pool:
        found = dict(zip(MRZERO, pool.map(lambda s: fair.ask_mrzero(i, s), MRZERO), strict=True))
    good = min((s for s in MRZERO if "off" in found[s]), key=lambda s: found[s]["off"])
    return {"MRzero, default": found[PLAIN], "MRzero, best": {**found[good], "setting": f"{good[0]} parts, {good[1]}"}}


def slow(items, work):
    """JEMRIS takes minutes, so its answers stay in the folder. One thread each, four next to each other."""
    path = work / "jemris.json"
    names = [i["task"]["name"] for i in items]
    identity = {**fair.run_identity(items), "driver": fair.kept.source(Path(__file__))}
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("identity") != identity or set(data["answers"]) != set(names):
            raise ValueError(f"{path}: previous answers are incompatible, use a fresh --work folder")
        for r in data["answers"].values():
            fair.check_row(r)
        return data["answers"]
    place = fair.places()
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda i: fair.ask_jemris(i, "16384 even", place), items))
    for r in found:
        fair.check_row(r)
    answers = dict(zip(names, found, strict=True))
    path.write_text(json.dumps({"identity": identity, "answers": answers}, allow_nan=False))
    return answers


def vlab_signal(file, *options):
    out = json.loads(subprocess.run([str(VLAB), "signal", str(file), "--t1-ms=1292", "--t2-ms=46", "--cycles=1", "--object=voxel",
                                     "--raw", "--all-samples", *options], capture_output=True, text=True, check=False).stdout)
    if "error" in out:
        raise RuntimeError(out["error"])
    return np.array([complex(*s) for s in next(iter(out["tissues"].values()))["signal"]])


def weighted(strength):
    """Spin echo with two gradient pulses of this strength in mT/m along x, and its b-value in s/mm^2."""
    def build(seq):
        parts = [pp.make_delay(24e-3)]
        if strength:
            parts.append(pp.make_trapezoid("x", amplitude=strength * 1e-3 * GAMMA, rise_time=4e-4, flat_time=19.6e-3, system=SYSTEM))
        seq.add_block(block(90))
        seq.add_block(*parts)
        seq.add_block(block(180, use="refocusing", phase=np.pi / 2))
        seq.add_block(*parts)
        seq.add_block(pp.make_adc(4, dwell=1e-5, system=SYSTEM), pp.make_delay(1e-3))
    g, small, large, rise = 2 * np.pi * GAMMA * strength * 1e-3, 20e-3, 24.5e-3, 4e-4
    return build, 1e-6 * g**2 * (small**2 * (large - small / 3) + rise**3 / 30 - small * rise**2 / 6)


def diffusion(work):
    import MRzeroCore as mr0

    rows, zero = [], {}
    for strength in (0, 15, 25, 35, 45, 55, 65):
        build, b = weighted(strength)
        path = work / f"diffusion_{strength}.seq"
        save(build, path)
        train = mr0.Sequence.import_file(str(path))
        data = mr0.CustomVoxelPhantom(pos=[[0.0, 0.0, 0.0]], PD=1.0, T1=1.292, T2=0.046, T2dash=1e9, D=D, B0=0, B1=1,
                                      voxel_size=[VOXEL] * 3, voxel_shape="box").build()
        found = {"vlab": abs(vlab_signal(path, f"--diffusion-um2-ms={D}")[0]),
                 "MRzero": abs(mr0.execute_graph(mr0.compute_graph(train, data), train, data, print_progress=False).numpy().ravel()[0])}
        zero = zero or found
        rows.append({"b_s_mm2": b, "formula": np.exp(-b * D * 1e-3), **{k: found[k] / zero[k] for k in found}})
    return rows


def bipolar(seq):
    g = [pp.make_trapezoid("x", amplitude=a * 20e-3 * GAMMA, rise_time=2e-4, flat_time=1e-3, system=SYSTEM) for a in (1, -1)]
    seq.add_block(block(90, 1e-4))
    seq.add_block(g[0])
    seq.add_block(g[1])
    seq.add_block(pp.make_adc(4, dwell=1e-5, system=SYSTEM), pp.make_delay(1e-3))


def prepare(out, work):
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    fair.CYCLES, fair.OBJECT, fair.SECONDS, fair.MEMORY_GB, fair.JEMRIS_SECONDS = 1, "voxel", 120, 5.0, 1800
    items = [item(name, build, work) for name, build in SEQUENCES.items()]
    path = work / "flow.seq"
    save(bipolar, path)
    return items, path


def times(out, work):
    """Median of three runs each, one program after the other."""
    items, path = prepare(out, work)
    with (out / "sequences.csv").open() as f:
        setting = {r["sequence"]: r["setting"] for r in csv.DictReader(f) if r["program"] == "MRzero, best"}
    answers = koma(items, {"file": str(path), "speeds": SPEEDS}, work, REPEATS)["sequences"]
    place, rows = fair.places(), []
    for i in items:
        name = i["task"]["name"]
        parts, states = setting[name].split(" parts, ")
        found = {"vlab": best(lambda i=i: fair.ask_vlab(i)),
                 "KomaMRI, default": answers[name]["default"], "KomaMRI, fine": answers[name]["fine"],
                 "MRzero, default": best(lambda i=i: fair.ask_mrzero(i, PLAIN)),
                 "MRzero, best": best(lambda i=i, s=(int(parts), states): fair.ask_mrzero(i, s)),
                 "JEMRIS": fair.ask_jemris(i, "16384 even", place)}
        rows += [{"sequence": name, "program": label, "s": f.get("s")} for label, f in found.items()]
        print(rows[-6:], flush=True)
    table(out / "times.csv", rows)


def main(out, work):
    items, path = prepare(out, work)
    answers = koma(items, {"file": str(path), "speeds": SPEEDS}, work, 1)
    jemris = slow(items, work)
    rows = []
    for i in items:
        name = i["task"]["name"]
        found = {"vlab": fair.ask_vlab(i)}
        for label, key in (("KomaMRI, default", "default"), ("KomaMRI, fine", "fine")):
            a = answers["sequences"][name][key]
            found[label] = {"off": fair.judged([complex(*s) for s in a["signal"]], a["times"], i)}
        found |= mrzero(i)
        found["JEMRIS"] = jemris[name]
        rows += [{"sequence": name, "program": label, "off": f.get("off"), "none": f.get("none") or f.get("refused"),
                  "setting": f.get("setting")} for label, f in found.items()]
        print("==", name, {k: f.get("off", f) for k, f in found.items()}, flush=True)
    table(out / "sequences.csv", rows)
    table(out / "diffusion.csv", diffusion(work))
    moment = -20e-3 * 1.2e-3 * 1.4e-3  # T s^2/m: two trapezoids of area G * 1.2 ms, 1.4 ms apart
    still = vlab_signal(path)[0]
    moving = [vlab_signal(path, f"--velocity={v},0,0")[0] / still for v in SPEEDS]
    first = complex(*answers["flow"][0])
    turned = [(complex(*s) / first).conjugate() for s in answers["flow"]]  # KomaMRI turns the spins the other way
    phase = [2 * np.pi * GAMMA * moment * v for v in SPEEDS]
    table(out / "flow.csv", [{"speed_m_s": v, "formula": p, **{k: p + np.angle(s * np.exp(-1j * p)) for k, s in
                                                                    (("vlab", a), ("KomaMRI", b))}}
                                 for v, p, a, b in zip(SPEEDS, phase, moving, turned, strict=True)])


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--times", action="store_true", help="only the times, on a quiet computer")
    a = p.parse_args()
    (times if a.times else main)(a.out.resolve(), a.work.resolve())
