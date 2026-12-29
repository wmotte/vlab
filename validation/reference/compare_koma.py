"""The traps and a sample of strange designs in KomaMRI.jl. Needs Julia; not part of check.sh.

    PYTHONPATH=. ../../.venv/bin/python compare_koma.py --designs 150

Every design runs with the default settings of KomaMRI and 1024 spins, and with fine settings.
The traps are judged by their formula, the designs by `reference.py`.
"""

import argparse
import json
import math
import os
import random
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import kept
import numpy as np
import pypulseq as pp
from benchmark_score import FLOOR, off
from hunter import LIMIT, ROOT, TISSUES, VLAB, VOXEL, new_design, write
from reference import simulate
from traps import TRAPS, make

CYCLES = 2  # of a design, from rest; KomaMRI would take hours to reach a steady state
OUTSIDE = {"receiver_phases": "a readout with a frequency offset", "offset_in_ppm": "an offset in ppm"}


def complexes(pairs):
    return np.array([complex(*p) for p in pairs])


def trap_task(trap, folder):
    """None if the trap has two pools or needs too many cycles."""
    e = make(*trap, folder)
    o = e["options"]
    if "tissue" in o:
        return None
    seq = pp.Sequence()
    seq.read(e["file"])
    cycles = o.get("cycles") or math.ceil(8 * o["t1"] / 1e3 / seq.duration()[0])
    if cycles > 2000:
        return None
    want = complexes(r["signal"] for r in e["readouts"])
    if trap[0] == "middle_of_k_space_missed":  # its formula leaves out the encoding
        want = want * np.sinc(0.3) * np.sinc(0.4)
    if trap[0] == "t2_shorter_than_pulse":  # KomaMRI puts a single sample at the end of its window
        want = want * np.exp(-0.01 / o["t2"])
    task = {"name": trap[0], "file": e["file"], **{k: o[k] / 1e3 for k in ("t1", "t2", "t2star")},
            "b0": float(o.get("b0", 0)), "b1": float(o.get("b1", 1)), "cycles": cycles,
            "times": [r["time_ms"] / 1e3 for r in e["readouts"]]}
    return {"task": task, "want": want, "error": 0.0}


def design_task(n, folder):
    """None if `vlab` refuses, or if the design has something the two programs define differently."""
    design = new_design(random.Random(n))
    blocks = design["blocks"]
    if isinstance(TISSUES[design["tissue"]], str) or any(b.get("freq") or b["kind"] == "read" and b["area"] for b in blocks):
        return None
    path = Path(folder) / f"design_{n}.seq"
    try:
        write(design, path)
    except (ValueError, AssertionError):
        return None
    tissue = TISSUES[design["tissue"]]
    run = subprocess.run([str(VLAB), "signal", str(path), *[f"--{k}-ms={1e3 * v}" for k, v in tissue.items()],
                          f"--b1={design['b1']}", f"--b0={design['b0']}", f"--cycles={CYCLES}"], cwd=ROOT,
                         capture_output=True, text=True, env={**os.environ, "RAYON_NUM_THREADS": "1"}, check=False)
    out = json.loads(run.stdout)
    if "error" in out or max(abs(k) for r in out["readouts"] for k in r["k_per_m"]) * VOXEL > 0.02:
        return None
    reads = [(r["time_ms"] / 1e3, tuple(r["k_per_m"])) for r in out["readouts"]]
    task = {"name": f"design_{n}", "file": str(path), **tissue, "b0": design["b0"], "b1": design["b1"],
            "cycles": CYCLES, "times": [t for t, _ in reads]}
    k = kept.key({**task, "reads": reads}, 2**15, n, kept.source(Path(__file__).parent / "reference.py"))
    ref = kept.get("reference", k)
    if ref is None:
        ref = kept.put("reference", k, simulate(str(path), tissue, b1=design["b1"], b0=design["b0"], cycles=CYCLES,
                                                readouts=reads, spins=2**15, seed=n))
    if np.abs(ref.signal).max() < FLOOR:
        return None
    return {"task": task, "want": ref.signal, "error": ref.se,
            "vlab": complexes(next(iter(out["tissues"].values()))["signal"])}


def koma(items, folder):
    """KomaMRI for every item that `kept` does not hold yet, in one Julia session."""
    program = kept.source(Path(__file__).parent / "koma.jl", ROOT / "validation" / "Manifest.toml")
    keys = [kept.key(i["task"], program) for i in items]
    found = [kept.get("koma", k) for k in keys]
    todo = [i for i, a in zip(items, found, strict=True) if a is None]
    if todo:
        tasks, answers = Path(folder) / "tasks.json", Path(folder) / "answers.json"
        tasks.write_text(json.dumps([i["task"] for i in todo]))
        subprocess.run(["julia", f"--project={ROOT / 'validation'}", "-t", "4", str(Path(__file__).parent / "koma.jl"),
                        str(tasks), str(answers)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new = iter(json.loads(answers.read_text()))
        found = [a if a is not None else kept.put("koma", k, next(new)) for k, a in zip(keys, found, strict=True)]
    for item, a in zip(items, found, strict=True):
        fine = np.array([complexes(x) for x in a["fine"]])
        chance = np.sqrt((np.abs(fine - fine.mean(0)) ** 2).sum(0) / 12)
        item["plain"] = off(complexes(a["plain"][0]), item["want"], item["error"])
        item["fine"] = off(fine.mean(0), item["want"], np.hypot(chance, item["error"]))


def main(designs):
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(4) as pool:
        traps = [t for t in (trap_task(t, folder) for t in TRAPS) if t]
        tries, sample = 0, []
        while len(sample) < designs:
            sample += [d for d in pool.map(design_task, range(tries, tries + 100), [folder] * 100) if d]
            tries += 100
        sample = sample[:designs]
        koma(traps + sample, folder)
    for t in traps:
        if max(t["plain"], t["fine"]) > LIMIT:
            name = t["task"]["name"]
            print(f"{name:32s} default {t['plain']:6.1%}  fine {t['fine']:6.1%}  {OUTSIDE.get(name, '')}")
    for label, group in (("traps", traps), ("designs", sample)):
        wrong = {k: sum(i[k] > LIMIT for i in group) for k in ("plain", "fine")}
        print(f"{label}: {len(group)}, more than 2% off: default {wrong['plain']}, fine {wrong['fine']}")
    print("designs, vlab:", sum(off(i["vlab"], i["want"], i["error"]) > LIMIT for i in sample))
    for i in sample:
        if i["fine"] > LIMIT:
            print(i["task"], i["fine"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--designs", type=int, default=150)
    main(a.parse_args().designs)
