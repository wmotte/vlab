"""vlab, KomaMRI, MRzero and JEMRIS on designs that none of them helped to choose. The second
round includes JEMRIS.

    uv run --locked --group mrzero python validation/reference/fair.py --designs 100 --work <folder> --out <new-output>

    JEMRIS=<program> uv run --locked --group mrzero --group bigbrain python validation/reference/fair.py \
        --first 2000000 --object voxel --out <new-output> --work <folder>

JEMRIS takes part if the variable names its program. A run that stops goes on where it was: answers are kept in the folder of `--work`, by design and setting.
"""

import argparse
import csv
import gzip
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pypulseq as pp
import scipy
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_mrzero as mr
import hunter
import kept
from benchmark_score import FLOOR, off, sized, spin_task, times_match, uncertainty, vector
from hunter import LIMIT, ROOT, TISSUES, VLAB, VOXEL
from reference import Cycle, simulate

FIRST, PILOT = 1_000_000, 900_000
OBJECT = "file"  # what vlab is told about the tissue; the reference and the other programs fill one voxel
CYCLES = 2
PEAK = 25e-6 * 42.577478518e6  # Hz
SYSTEM = pp.Opts(
    max_grad=70,
    grad_unit="mT/m",
    max_slew=200,
    slew_unit="T/m/s",
    B0=7.0,
    rf_raster_time=1e-5,
    grad_raster_time=1e-5,
    block_duration_raster=1e-5,
    adc_raster_time=1e-7,
)
RAMP = 70 / 200 * 1e-3  # s, to the strongest gradient
SPINS = (2**15, 2**18)  # of the reference
WORKERS, RESERVE_MB = 2, 3072  # of MRzero, and the memory that stays free for the rest of the machine
CERTAIN = 0.01 / 3  # largest standard error of the reference, on the scale of the error
SECONDS, MEMORY_GB = 60, 3.0
JEMRIS = {
    "1024 random": ("random", 2**10),
    "16384 random": ("random", 2**14),
    "16384 even": ("sobol", 2**14),
}
KOMA = {
    "default, 1024 random",
    "default, 16384 random",
    "fine, 16384 random",
    "default, 16384 even",
    "fine, 16384 even",
}
JEMRIS_SECONDS = 600  # one thread, and a differential equation for every spin
STATES = {
    "200 states": ({}, {}),
    "1000 states": mr.SETTINGS["fine"][1:],
    "10000 states": (
        {"max_state_count": 10_000, "min_state_mag": 1e-7},
        {"min_emitted_signal": 0, "min_latent_signal": 0},
    ),
}
MRZERO = {f"{n} parts, {states}": (n, states) for n in (1, 16, 64) for states in STATES}


class Impossible(ValueError):
    """The design asks more than the scanner has."""


def new_block(rng, kind=None):
    b = hunter.new_block(rng, kind)
    if b["kind"] == "pulse":
        b["freq"] = 0
    if b["kind"] == "gradient":  # without the spoilers of thousands of cycles made to mislead lattices
        b["area"] = [rng.choice([0, rng.randint(-8, 8), rng.uniform(-20, 20)]) for _ in range(3)]
    if b["kind"] == "bipolar":
        b["area"] = [a / 4 for a in b["area"]]
    return b


def new_design(rng):
    blocks = [
        new_block(rng, "pulse"),
        *(new_block(rng) for _ in range(rng.randint(1, 7))),
        new_block(rng, "read"),
    ]
    blocks[0]["use"] = "excitation"
    return {
        "blocks": blocks,
        "recovery": hunter.log_uniform(rng, 1e-3, 3),
        "tissue": rng.choice([i for i, t in enumerate(TISSUES) if not isinstance(t, str)]),
        "b1": rng.choice([1.0, rng.uniform(0.4, 1.4)]),
        "b0": rng.choice([0.0, rng.uniform(-200, 200)]),
    }


def long_enough(t, areas):
    largest = max(abs(a) for a in areas) / VOXEL
    return hunter.raster(max(t, 2e-4, largest / SYSTEM.max_grad + 2 * RAMP))


def pulse(b, t):
    if b["shape"] == "block":
        t = max(t, np.radians(b["angle"]) / (2 * np.pi * PEAK) + 1e-5)
    return hunter.pulse(b, t, system=SYSTEM)


def write(design, path):
    """Only explicit hardware limit violations are selection exclusions."""
    try:
        _write(design, path)
    except ValueError as exc:
        # PyPulseq 1.5 raises ValueError for both malformed events and exceeded limits.
        if str(exc).startswith(
            ("Refined amplitude (", "Refined slew rate (")
        ) and "is larger than max" in str(exc):
            raise Impossible("gradient limit") from exc
        raise


def _write(design, path):
    seq = pp.Sequence(system=SYSTEM)

    def lobes(areas, t):
        return [hunter.lobe(c, a, t, system=SYSTEM) for c, a in zip("xyz", areas, strict=True) if a]

    for b in design["blocks"]:
        t = hunter.raster(b["duration"])
        if b["kind"] == "pulse":
            events = pulse(b, t)
            if np.abs(events[0].signal).max() > PEAK * (1 + 1e-6):
                raise Impossible("pulse above 25 uT")
            seq.add_block(*events)
        elif b["kind"] == "gradient":
            if any(b["area"]):
                seq.add_block(*lobes(b["area"], long_enough(t, b["area"])))
        elif b["kind"] == "bipolar":
            t = long_enough(t, b["area"])
            seq.add_block(*lobes(b["area"], t))
            if b["gap"] > 0:
                seq.add_block(pp.make_delay(hunter.raster(b["gap"])))
            seq.add_block(*lobes(b["area"] if b["same"] else [-a for a in b["area"]], t))
        elif b["kind"] == "wait":
            seq.add_block(pp.make_delay(t))
        else:
            t = long_enough(t, [b["area"]])
            adc = pp.make_adc(32, dwell=np.floor(t / 32 * 1e7) * 1e-7, system=SYSTEM)
            seq.add_block(
                adc, pp.make_delay(t), *([hunter.lobe("x", b["area"], t, system=SYSTEM)] if b["area"] else [])
            )
    seq.add_block(pp.make_delay(hunter.raster(design["recovery"])))
    seq.set_definition("VoxelSize", [VOXEL] * 3)
    valid, violations = seq.check_timing()
    if not valid:
        raise ValueError(f"{path.name}: bad timing {violations[0]}")
    seq.write(str(path), check_timing=False)


def prepare(n, folder):
    """Build the task without asking any of the programs that will be judged."""
    design = new_design(random.Random(n))
    path = Path(folder) / f"{n}.seq"
    write(design, path)
    times = np.concatenate([a.times for a in Cycle(str(path)).adcs])
    if not times_match(times, times):
        raise ValueError(f"{n}: invalid reference sample times")
    task = {
        "name": str(n),
        "file": str(path),
        **TISSUES[design["tissue"]],
        "b0": design["b0"],
        "b1": design["b1"],
        "cycles": CYCLES,
    }
    return {"task": task, "times": times, "design": design}


def reference(i, seed, spins):
    """Signals for this particular randomized draw. Names alone do not identify a simulation."""
    t = i["task"]
    code = kept.source(HERE / "reference.py")
    versions = (np.__version__, scipy.__version__, pp.__version__)
    key = kept.key(t, ("fair", seed, spins, code, versions, i["times"].tobytes()))
    found = kept.get("reference", key)
    if found is None:
        r = simulate(
            t["file"],
            {k: t[k] for k in ("t1", "t2", "t2star")},
            b1=t["b1"],
            b0=t["b0"],
            cycles=t["cycles"],
            readouts=[(s, (0.0, 0.0, 0.0)) for s in i["times"]],
            spins=spins,
            seed=seed,
            peaks=False,
        )
        found = (r.signal, r.se)
        check_reference(*found, i["times"])
        kept.put("reference", key, found)
    return found


def check_reference(want, error, times):
    scale = sized(want)
    if scale.shape != times.shape or np.shape(error) != times.shape:
        raise ValueError("incomplete reference or standard error")
    se = uncertainty(error, scale.shape)
    if np.abs(want).max() < FLOOR:
        return "too weak"
    return "counted" if (se / scale).max() <= CERTAIN else "reference uncertain"


def evaluate(i, seed):
    """Keep the last reference even for exclusions, for a separate sensitivity analysis."""
    for spins in SPINS:
        want, error = reference(i, seed, spins)
        fate = check_reference(want, error, i["times"])
        if fate != "reference uncertain":
            break
    return fate, {**i, "want": want, "error": error, "spins": spins}


def item(n, folder):
    """The design with its reference, or why it does not count."""
    try:
        i = prepare(n, folder)
    except Impossible:
        return n, "not feasible", None
    fate, result = evaluate(i, n)
    return n, fate, result if fate == "counted" else None


def run_vlab(task, *, program=None, geometry=None, threads=4, resolved_spins=None, refine=False):
    """Run once. A fixed grid returns an unchecked estimate even with explicit offsets."""
    spin_task(task)
    if type(threads) is not int or threads < 1 or type(refine) is not bool:
        raise ValueError("invalid run settings")
    if resolved_spins is not None and (
        refine
        or type(resolved_spins) is not int
        or resolved_spins < 64
        or resolved_spins & (resolved_spins - 1)
    ):
        raise ValueError("specify a fixed power of two or refinement")
    command = [
        str(VLAB if program is None else program),
        "signal",
        task["file"],
        *[f"--{k}-ms={1e3 * task[k]}" for k in ("t1", "t2", "t2star")],
        "--raw",
        "--all-samples",
        f"--object={geometry or OBJECT}",
        f"--b1={task['b1']}",
        f"--b0={task['b0']}",
        f"--cycles={task['cycles']}",
        f"--max-memory-mb={int(1024 * MEMORY_GB)}",
    ]
    if resolved_spins is not None:
        command.extend([f"--spins={resolved_spins}", "--resolve-frequencies"])
    if refine:
        command.append("--refine")
    start = time.monotonic()
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=SECONDS,
            env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
        )
    except subprocess.TimeoutExpired:
        return {"none": "too long"}
    spent = time.monotonic() - start
    try:
        out = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"none": f"invalid JSON, exit {result.returncode}", "s": spent}
    if isinstance(out, dict) and "error" in out:
        return {
            "refused": out["error"]["code"] + ": " + out["error"]["message"].split(".seq: ")[-1],
            "s": spent,
        }
    if result.returncode or not isinstance(out, dict):
        return {"none": f"unexpected output, exit {result.returncode}", "s": spent}
    (tissue,) = out["tissues"].values()
    count, delta = tissue["spins"], tissue["difference_between_runs"]
    if type(count) is not int or count < 64 or count & (count - 1):
        raise ValueError("invalid spin count")
    if resolved_spins is not None:
        if tissue["status"] != "estimated" or count != resolved_spins or delta is not None:
            raise ValueError("expected an unchecked fixed grid")
        if task["t2star"] < task["t2"] and tissue["own_frequencies"] is not True:
            raise ValueError("expected explicit offsets")
    elif tissue["status"] != "converged":
        return {"none": str(tissue["status"]), "s": spent}
    elif type(delta) not in (int, float) or not np.isfinite(delta) or delta < 0:
        raise ValueError("invalid convergence estimate")
    pairs = np.asarray(tissue["signal"])
    times = vector([r["time_ms"] / 1e3 for r in out["readouts"]], "ADC times", real=True)
    if not times_match(times, times) or pairs.shape != (len(times), 2) or pairs.dtype.kind not in "iuf":
        raise ValueError("invalid complex samples or ADC times")
    return {
        "s": spent,
        "difference": delta,
        "spins": count,
        "signal": vector(pairs[:, 0] + 1j * pairs[:, 1], "vlab"),
        "times": times,
    }


def ask_vlab(i):
    answer = run_vlab(i["task"])
    if "signal" not in answer:
        return answer
    return {
        "off": judged(answer["signal"], answer["times"], i),
        "s": answer["s"],
        "difference": answer["difference"],
    }


def judged(signal, times, i):
    if not times_match(times, i["times"]) or np.shape(times) != np.shape(i["want"]):
        raise ValueError(f"{i['task']['name']}: other sample times")
    return off(signal, i["want"], i["error"])


def mrzero(i, label, pipe):
    subpulses, states = MRZERO.get(label, label)  # or such a pair itself
    reading = {k: subpulses for k in mr.SETTINGS["fine"][0]} if subpulses > 1 else {}
    mr.SETTINGS["fair"] = (reading, *STATES[states])
    try:
        import torch

        torch.set_num_threads(2)
        start = time.time()
        signal = mr.answer({**i["task"], "times": list(i["times"])}, "fair")
        pipe.send({"off": off(signal, i["want"], i["error"]), "s": time.time() - start})
    except Exception as e:  # noqa: BLE001  a refusal counts, and says why
        pipe.send({"refused": f"{type(e).__name__}: {str(e)[:120]}"})


def room():
    """Waits until one more MRzero fits: a machine that swaps would make it look slow."""
    while (hunter.available_mb() or np.inf) < 1024 * MEMORY_GB + RESERVE_MB:
        time.sleep(5)


def ask_mrzero(i, label):
    room()
    mine, theirs = multiprocessing.Pipe(duplex=False)
    p = multiprocessing.get_context("spawn").Process(target=mrzero, args=(i, label, theirs))
    p.start()
    theirs.close()
    found, end = {"none": "too long"}, time.time() + SECONDS + 10  # 10 s to load torch
    while time.time() < end:
        try:
            if mine.poll(0.5):
                found = mine.recv()
                break
        except EOFError:
            found = {"none": "gestopt"}
            break
        if mr.rss_gb(p.pid) > MEMORY_GB:
            found = {"none": "too large"}
            break
    p.kill()
    p.join()
    return found


def places():
    """Four draws of spins, each random and evenly spread: position in the voxel and place in the line."""
    rng = np.random.default_rng(20261224)
    return {
        "random": [rng.random((2**14, 4)) for _ in range(4)],
        "sobol": [np.clip(qmc.Sobol(4, rng=r).random(2**14), 1e-9, 1 - 1e-9) for r in rng.spawn(4)],
    }


def ask_jemris(i, label, place):
    import jemris

    kind, spins = JEMRIS[label]
    start = time.time()
    try:
        signal = jemris.answer(i["task"], place[kind][0][:spins], seconds=JEMRIS_SECONDS)
    except subprocess.TimeoutExpired:
        return {"none": "too long"}
    except Exception as e:  # noqa: BLE001  a refusal counts, and says why
        return {"refused": f"{type(e).__name__}: {str(e)[-120:]}"}
    return {"off": off(signal, i["want"], i["error"]), "s": time.time() - start}


def ask_koma(items, work):
    answers, tasks, spins = work / "koma.jsonl", work / "tasks.json", work / "spins.json"
    names = (
        [json.loads(line)["name"] for line in answers.read_text().splitlines()] if answers.exists() else []
    )
    done = set(names)
    if len(done) != len(names) or not done.issubset({i["task"]["name"] for i in items}):
        raise ValueError("unexpected or repeated KomaMRI results")
    todo = [i["task"] for i in items if i["task"]["name"] not in done]
    if todo:
        spins.write_text(
            json.dumps({kind: [u.T.tolist() for u in draws] for kind, draws in places().items()})
        )
        tasks.write_text(json.dumps(todo))
        subprocess.run(
            [
                "julia",
                f"--project={ROOT / 'validation'}",
                "-t",
                "4",
                str(HERE / "fair.jl"),
                str(tasks),
                str(spins),
                str(answers),
            ],
            check=True,
        )
    out = {}
    requested = {i["task"]["name"]: i for i in items}
    seen = set()
    for line in answers.read_text().splitlines():
        a = json.loads(line)
        i = requested[a["name"]]
        labels = {k for k in a if k != "name" and not k.endswith(" s")}
        if labels != KOMA or a["name"] in seen:
            raise ValueError("unexpected or incomplete KomaMRI settings")
        seen.add(a["name"])
        for label in sorted(labels):
            if isinstance(a[label], dict):
                out[a["name"], label] = {"refused": a[label]["error"]}
                continue
            if len(a[label]) != 4 or any(not times_match(d["times"], i["times"]) for d in a[label]):
                raise ValueError(f"{a['name']}: expected four KomaMRI draws on the same ADC samples")
            draws = np.array([[complex(*s) for s in d["signal"]] for d in a[label]])
            chance = np.sqrt(draws.var(axis=0, ddof=1) / len(draws))
            out[a["name"], label] = {
                "off": judged(draws[0], a[label][0]["times"], i),
                "systematic": off(draws.mean(axis=0), i["want"], np.hypot(chance, i["error"])),
                "s": a[label + " s"],
            }
    return out


def run_identity(items):
    """Fingerprint the actual inputs, solver binaries, dependency locks and settings of a run."""
    files = [
        HERE / name
        for name in (
            "fair.py",
            "fair.jl",
            "reference.py",
            "hunter.py",
            "benchmark_score.py",
            "compare_mrzero.py",
            "jemris.py",
            "kept.py",
        )
    ]
    files.extend([ROOT / "uv.lock", ROOT / "validation" / "Manifest.toml"])
    jemris = os.environ.get("JEMRIS")
    return {
        "version": 1,
        "code": kept.source(*files),
        "vlab": kept.source(shutil.which(str(VLAB)) or VLAB),
        "JEMRIS": kept.source(shutil.which(jemris) or jemris) if jemris else None,
        "libraries": [np.__version__, scipy.__version__, pp.__version__, *mr.version()],
        "settings": [OBJECT, SECONDS, MEMORY_GB, JEMRIS_SECONDS],
        "inputs": {
            i["task"]["name"]: kept.key(i["task"], tuple(i[k].tobytes() for k in ("times", "want", "error")))
            for i in items
        },
    }


def pin_run(work, identity):
    """Never silently pool results from two builds or two interpretations of the same file."""
    manifest = work / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) == identity:
            return
    elif not any((work / log).exists() for log in ("answers.jsonl", "koma.jsonl")):
        with manifest.open("x") as f:
            json.dump(identity, f, sort_keys=True, allow_nan=False)
        return
    raise ValueError(
        f"{work}: inputs or programs differ, or old answers lack provenance. Use a fresh --work folder."
    )


def answers_from(log, names):
    rows = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            key = (r["name"], r["label"])
            if key in rows or key[0] not in names:
                raise ValueError(f"{log}: unexpected or duplicate answer {key}")
            check_row(r)
            rows[key] = r
    return rows


def check_row(row):
    if sum(k in row for k in ("off", "none", "refused")) != 1:
        raise ValueError("each answer must have exactly one outcome")
    for field in ("off", "systematic", "difference", "s"):
        if field in row:
            v = row[field]
            if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                raise ValueError(f"invalid {field} in benchmark answer")


def summary(rows, names):
    """Reject partial tables. A missing run is distinct from a recorded timeout or a refusal."""
    table = {}
    for label in sorted({r["label"] for r in rows}):
        own = [r for r in rows if r["label"] == label]
        if len(own) != len(names) or {r["name"] for r in own} != names:
            raise ValueError(f"{label}: missing or duplicate answers")
        for r in own:
            check_row(r)
        offs = np.array([r["off"] for r in own if "off" in r])
        spent = [r["s"] for r in own if "s" in r]
        table[label] = {
            "within 2%": int((offs <= LIMIT).sum()),
            "silent error": int((offs > LIMIT).sum()),
            "refused": sum("refused" in r for r in own),
            "no answer": sum("none" in r for r in own),
            "systematic error": sum(r.get("systematic", 0) > LIMIT for r in own),
            "median error": float(np.median(offs)) if len(offs) else None,
            "largest error": float(offs.max()) if len(offs) else None,
            "median time s": float(np.median(spent)) if spent else None,
        }
    return table


def main(count, first, out, work):
    if count < 1 or first < 0:
        raise ValueError("use a positive count and nonnegative first seed")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    items, fates, n = [], {}, first
    with ProcessPoolExecutor(3) as pool:
        while len(items) < count:
            for number, fate, i in pool.map(item, range(n, n + 60), [work] * 60):
                if len(items) < count:
                    fates[fate] = fates.get(fate, 0) + 1
                    items += [i] if i else []
            n += 60
    print(fates, flush=True)
    log, lock = work / "answers.jsonl", threading.Lock()
    names = {i["task"]["name"] for i in items}
    identity = run_identity(items)
    pin_run(work, identity)
    done = answers_from(log, names)

    def note(i, label, ask):
        if (i["task"]["name"], label) not in done:
            row = {"name": i["task"]["name"], "label": label, **ask()}
            with lock, log.open("a") as f:
                check_row(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
            done[row["name"], label] = row

    for i in items:  # alone, so that its times mean something
        note(i, "vlab", lambda i=i: ask_vlab(i))
    print("vlab done", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(
            pool.map(
                lambda job: note(job[0], "MRzero: " + job[1], lambda: ask_mrzero(*job)),
                [(i, label) for i in items for label in MRZERO],
            )
        )
    print("MRzero done", flush=True)
    if "JEMRIS" in os.environ:
        place = places()
        with ThreadPoolExecutor(6) as pool:
            list(
                pool.map(
                    lambda job: note(job[0], "JEMRIS: " + job[1], lambda: ask_jemris(*job, place)),
                    [(i, label) for i in items for label in JEMRIS],
                )
            )
        print("JEMRIS done", flush=True)
    for (name, label), found in ask_koma(items, work).items():
        done[name, "KomaMRI: " + label] = {"name": name, "label": "KomaMRI: " + label, **found}

    if run_identity(items) != identity:
        raise ValueError("inputs or solvers changed during the comparison, use a fresh --work folder")
    rows = sorted(done.values(), key=lambda r: (r["label"], r["name"]))
    table = {"drawn": fates, "settings": summary(rows, names)}
    expected = {"vlab", *("MRzero: " + k for k in MRZERO), *("KomaMRI: " + k for k in KOMA)}
    if "JEMRIS" in os.environ:
        expected.update("JEMRIS: " + k for k in JEMRIS)
    if set(table["settings"]) != expected:
        raise ValueError("incomplete or unexpected solver settings")
    with (out / "designs.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            ["name", "label", "off", "systematic", "difference", "refused", "none", "s"],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    designs = [{"name": i["task"]["name"], "sha256": kept.key(i["task"]), **i["design"]} for i in items]
    (out / "designs.json.gz").write_bytes(
        gzip.compress(json.dumps(designs, allow_nan=False).encode(), mtime=0)
    )
    (out / "table.json").write_text(json.dumps(table, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(table, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", type=int, default=100)
    p.add_argument("--pilot", action="store_true", help="designs for building the code")
    p.add_argument("--first", type=int, default=FIRST, help="first seed that is drawn")
    p.add_argument(
        "--object", choices=["file", "voxel"], default="file", help="the tissue that vlab is told about"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    OBJECT = a.object
    main(a.designs, PILOT if a.pilot else a.first, a.out.resolve(), a.work.resolve())
