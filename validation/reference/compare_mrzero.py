"""The traps and a sample of strange designs in MRzero Core. Not part of check.sh: it needs torch.

    uv sync --group mrzero
    PYTHONPATH=. ../../.venv/bin/python compare_mrzero.py --designs 150   # an hour or more

The same traps and designs as `compare_koma.py`, with the same seeds, so the two tables can be read
side by side. Every one runs twice in MRzero Core (phase distribution graphs):

- **default**, as a user probably runs it: `Sequence.import_file`, `compute_graph` and
  `execute_graph` with their own settings. A pulse is then one instantaneous rotation.
- **fine**: every pulse cut into 64 instantaneous parts, at most 1,000 states instead of 200, and
  states kept down to 10^-6 and 10^-4 of the magnetisation instead of 10^-4 and 10^-2. With 10,000
  states and 10^-9 a design of two cycles needed more than 3 GB.

MRzero has one voxel here, a box of `VoxelSize` times `VoxelSpan`. We take one response per
setting. Repeated calls can differ even with fixed seeds.
T2* enters as T2', which damps every state with its own dephasing time, and
that equals a Lorentz spread of frequencies, as in `vlab` and the reference. MRzero turns the spins by
exp(-2 pi i B0 t) and the pulses by exp(+i phase), so B0 changes sign here, as it does for KomaMRI.
"""

import argparse
import contextlib
import inspect
import io
import json
import multiprocessing
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import kept
import numpy as np
import pypulseq as pp
from benchmark_score import spin_task, times_match, vector
from compare_koma import OUTSIDE, design_task, trap_task
from compare_koma import off as off_koma
from hunter import LIMIT
from reference import Cycle

SUBPULSES = 64
SECONDS = 120  # per design and setting
MEMORY_GB = 3.0  # per design and setting; four of them filled a machine of 24 GB
WORKERS = 2
SETTINGS = {
    "plain": ({}, {}, {}),
    "fine": (
        {"samples_offres": SUBPULSES, "samples_onres": SUBPULSES, "samples_slicesel": SUBPULSES},
        {"max_state_count": 1_000, "min_state_mag": 1e-6},
        {"min_emitted_signal": 1e-4, "min_latent_signal": 1e-4},
    ),
}


def samples(path, times):
    """Which ADC samples of the file, in the order it plays them, lie at these times. Not by the clock of
    MRzero: that starts at the middle of the first pulse, or of its first part, and jumps at every pulse
    cut into parts. Up to 10 ms of shift gave MRzero the wrong samples until 24 December 2026."""
    windows = Cycle(str(path)).adcs
    if not windows:
        raise ValueError("the file has no ADC samples")
    played = np.concatenate([a.times for a in windows])
    target = vector(times, "requested ADC times", real=True)
    if not times_match(played, played):
        raise ValueError("expected ordered sample times in the file")
    # Avoid a matrix with one row and column per sample of a complete readout.
    right = np.minimum(np.searchsorted(played, target), len(played) - 1)
    left = np.maximum(0, right - 1)
    at = np.where(np.abs(played[left] - target) <= np.abs(played[right] - target), left, right)
    if not times_match(played[at], target):
        raise ValueError("requested times do not identify distinct ADC samples")
    return at, len(played)


def repeated(path, cycles, folder):
    """The file with its cycle written `cycles` times. MRzero drops the wait at the end of a file
    when it reads it, so stringing imported cycles together would leave out the recovery between
    them: in the trap `ernst` a cycle of 60 ms became one of 2.3 ms. Only the lines of [BLOCKS] are
    repeated, with new numbers: writing the file again with PyPulseq gave block pulses a time shape
    that MRzero read as 4.95 ms instead of 0.5 ms."""
    if type(cycles) is not int or cycles < 1:
        raise ValueError("expected a positive cycle count")
    if cycles == 1:
        return path
    text = Path(path).read_text().split("[SIGNATURE]")[0]
    head, rest = text.split("[BLOCKS]\n", 1)
    end = rest.index("\n\n")
    lines = [line.split() for line in rest[:end].splitlines() if line.strip() and not line.startswith("#")]
    # Reformat only the duration token, regardless of the writer's precision.
    duration = re.compile(r"(?m)^([ \t]*TotalDuration[ \t]+)(\S+)")

    def updated(match):
        total = float(match[2]) * cycles
        if not np.isfinite(total) or total <= 0:
            raise ValueError("invalid TotalDuration")
        return f"{match[1]}{total:.17g}"

    head, count = duration.subn(updated, head)
    if count > 1 or not lines:
        raise ValueError("ambiguous sequence duration or empty file")
    blocks = [
        " ".join([str(k * len(lines) + n + 1), *line[1:]])
        for k in range(cycles)
        for n, line in enumerate(lines)
    ]
    name = Path(folder) / f"{Path(path).stem}_x{cycles}.seq"
    name.write_text(head + "[BLOCKS]\n" + "\n".join(blocks) + rest[end:])
    return str(name)


def answer(task, label):
    spin_task(task)
    at, played = samples(task["file"], task["times"])
    import MRzeroCore as mr0

    reading, graph, execution = SETTINGS[label]
    seq = pp.Sequence()
    seq.read(task["file"])
    span = np.array(seq.definitions.get("VoxelSpan", [1, 1, 1]), float)
    size = np.asarray(seq.definitions["VoxelSize"], float)
    if any(v.shape != (3,) or not np.all(np.isfinite(v) & (v > 0)) for v in (span, size)):
        raise ValueError("expected three positive voxel dimensions and spans")
    size = size * span
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as folder:
        train = mr0.Sequence.import_file(repeated(task["file"], task["cycles"], folder), **reading)
        rate = 1 / task["t2star"] - 1 / task["t2"]
        data = mr0.CustomVoxelPhantom(
            pos=[[0.0, 0.0, 0.0]], PD=1.0, T1=task["t1"], T2=task["t2"],
            T2dash=1 / rate if rate > 0 else 1e9, D=0.0, B0=-task["b0"], B1=task["b1"],
            voxel_size=size.tolist(), voxel_shape="box",
        ).build()  # fmt: skip
        g = mr0.compute_graph(train, data, **graph)
        signal = mr0.execute_graph(g, train, data, print_progress=False, **execution)
    signal = vector(signal.numpy().ravel(), "MRzero output") * np.prod(span)
    if len(signal) != played * task["cycles"]:
        raise ValueError(f"{len(signal)} samples instead of {played * task['cycles']}")
    return vector(signal[-played:][at], "MRzero samples")


def _answer(task, label, pipe):
    try:
        pipe.send(answer(task, label))
    except Exception as e:  # noqa: BLE001  a refusal counts, and says why
        pipe.send(f"{type(e).__name__}: {str(e)[:120]}")


def rss_gb(pid):
    """Resident memory of a process in GB, 0 if it is gone."""
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return int(out.stdout.strip() or 0) / 1e6


def run(item):
    """Each setting in a process of its own, stopped after `SECONDS`: a long train of hundreds of
    cycles with thousands of states can take MRzero hours."""
    out = {}
    for label, setting in SETTINGS.items():
        k = kept.key(item["task"], label, setting, SECONDS, MEMORY_GB, version(), CODE)
        found = kept.get("mrzero", k)
        if found is not None:
            out[label] = found if isinstance(found, str) else off_koma(found, item["want"], item["error"])
            continue
        mine, theirs = multiprocessing.Pipe(duplex=False)
        p = multiprocessing.Process(target=_answer, args=(item["task"], label, theirs))
        p.start()
        found = None
        for _ in range(SECONDS):
            if mine.poll(1):
                found = mine.recv()
                break
            if rss_gb(p.pid) > MEMORY_GB:
                found = f"too large: more than {MEMORY_GB} GB"
                break
        found = f"too slow: more than {SECONDS} s" if found is None else found
        p.kill()
        p.join()
        kept.put("mrzero", k, found)
        out[label] = found if isinstance(found, str) else off_koma(found, item["want"], item["error"])
    return out


def version():
    from importlib.metadata import version

    return version("MRzeroCore"), version("torch")


CODE = "".join(inspect.getsource(f) for f in (samples, repeated, answer))  # in the key of an answer


def main(designs, log):
    with tempfile.TemporaryDirectory() as folder:
        traps = [t for t in (trap_task(t, folder) for t in __import__("traps").TRAPS) if t]
        tries, sample = 0, []
        with ProcessPoolExecutor(4) as pool:
            while len(sample) < designs:
                sample += [d for d in pool.map(design_task, range(tries, tries + 100), [folder] * 100) if d]
                tries += 100
        sample = sample[:designs]
        done = {}
        if log.exists():
            done = {r["name"]: r for r in map(json.loads, log.read_text().splitlines())}
        todo = [i for i in traps + sample if i["task"]["name"] not in done]
        with ThreadPoolExecutor(WORKERS) as pool, log.open("a") as f:
            for item, found in zip(todo, pool.map(run, todo), strict=True):
                f.write(json.dumps({"name": item["task"]["name"], **found}) + "\n")
                f.flush()
                done[item["task"]["name"]] = found
        for item in traps + sample:
            item.update({k: v for k, v in done[item["task"]["name"]].items() if k != "name"})
    failed = {}
    for t in traps:
        name = t["task"]["name"]
        if any(isinstance(t[k], str) for k in SETTINGS):
            print(f"{name:32s} refused: {t['plain'] if isinstance(t['plain'], str) else t['fine']}")
        elif max(t["plain"], t["fine"]) > LIMIT:
            print(f"{name:32s} default {t['plain']:6.1%}  fine {t['fine']:6.1%}  {OUTSIDE.get(name, '')}")
    for label, group in (("traps", traps), ("designs", sample)):
        for k in SETTINGS:
            failed[label, k] = sum(isinstance(i[k], str) for i in group)
        wrong = {k: sum(not isinstance(i[k], str) and i[k] > LIMIT for i in group) for k in SETTINGS}
        print(f"{label}: {len(group)}, more than 2% off: default {wrong['plain']}, fine {wrong['fine']}; "
              f"refused: default {failed[label, 'plain']}, fine {failed[label, 'fine']}")  # fmt: skip
    print("designs, vlab:", sum(off_koma(i["vlab"], i["want"], i["error"]) > LIMIT for i in sample))
    for i in sample:
        if not isinstance(i["fine"], str) and i["fine"] > LIMIT:
            print(i["task"]["name"], f"{i['fine']:.1%}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--designs", type=int, default=150)
    a.add_argument(
        "--log", type=Path, default=Path("mrzero.jsonl"), help="outcomes so far; a new run goes on"
    )
    args = a.parse_args()
    main(args.designs, args.log)
