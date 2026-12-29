"""Separate evolution of identical spins from integration over the voxel.

The read-only default rescores the archived complex signals. To simulate
again, use --run /path/to/vlab --out /new/directory with Julia and JEMRIS.
The stored signals and scores are in results/comparisons/grid.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import benchmark_score as score
import check_fair as audit
import fair as e
import numpy as np
import reference as ref
from benchmark_score import times_match

SAVED = e.ROOT / "results/comparisons/grid"
KOMA = {
    "default_1024": "default, 1024 random",
    "default_random": "default, 16384 random",
    "fine_random": "fine, 16384 random",
    "default_sobol": "default, 16384 even",
    "fine_sobol": "fine, 16384 even",
}
JEMRIS = {
    "reduced": "1024 random",
    "random": "16384 random",
    "sobol": "16384 even",
}
EXTRA = (
    "fine_lattice",
    "short_lattice",
    "edges_lattice",
    "edges1_lattice",
    "quarter_lattice",
    "quarter_sobol",
)
ORIGINAL = {
    **{"koma_" + k: "KomaMRI: " + v for k, v in KOMA.items()},
    **{"jemris_" + k: "JEMRIS: " + v for k, v in JEMRIS.items()},
}
SOLVERS = (
    "reference_lattice",
    "reference_sobol",
    "vlab_lattice",
    *ORIGINAL,
    *("koma_" + k for k in EXTRA),
    "jemris_lattice",
    "cartesian_sobol",
)

SIZE = 16384


def lattice():
    return (np.arange(SIZE, dtype=np.int64)[:, None] * np.array([1, 9175, 6501, 10491]) % SIZE + 0.5) / SIZE


def matched(task, points):
    """Same positions and offsets as in the three spin solvers in this experiment."""
    score.spin_task(task)
    points = np.asarray(points)
    if (
        points.dtype.kind not in "iuf"
        or points.shape != (SIZE, 4)
        or not np.isfinite(points).all()
        or np.any((points <= 0) | (points >= 1))
    ):
        raise ValueError("the spin coordinates must be strictly inside the unit cube")
    cycle = ref.Cycle(task["file"])
    tissue = ref.Tissue({k: task[k] for k in ("t1", "t2", "t2star")})
    # Voxel.angle reverses both position and frequency. The external
    # scripts and vlab use the clockwise sense for gradients and line offsets.
    coordinates = (0.5 - points[:, :3]) * cycle.box
    offsets = -np.tan(np.pi * (points[:, 3] - 0.5)) * tissue.width / (2 * np.pi)
    pts = (coordinates, offsets, np.ones(SIZE))
    voxel = ref.Voxel(cycle, tissue, task["b1"], task["b0"], 2e-6, SIZE, [], points=pts)
    starts = [p.start for p in cycle.pulses]
    windows = {}
    for adc in cycle.adcs:
        slot = np.searchsorted(starts, adc.times[0])
        if np.searchsorted(starts, adc.times[-1]) != slot:
            raise ValueError("an RF event interrupts acquisition")
        windows.setdefault(slot, []).append(adc)
    signals = []

    def record(slot, t0, m):
        for adc in windows.get(slot, ()):
            values = voxel.transverse(m, t0, adc.times).mean(0)
            signals.append(values * cycle.scale * np.exp(-1j * adc.phase))

    voxel.run(voxel.start_state(task["cycles"]), record)
    return np.concatenate(signals)


def fixed(task, times, program):
    result = e.run_vlab(task, program=program, geometry="voxel", threads=2, resolved_spins=SIZE)
    if "signal" not in result:
        raise RuntimeError(f"{task['name']}: {result}")
    if not times_match(result["times"], times):
        raise ValueError("wrong vlab ADC times")
    return result["signal"]


def cases(folder=None):
    """The same tasks and the original 16-replicate reference, in order."""
    rows, selected = [], {}
    for n, data, row in audit.records(audit.SAVED / "signals.npz"):
        rows.append(row)
        if row.get("group") != "counted":
            continue
        want, se, _ = audit.estimate(data["base"], data["times"])
        info = {
            "sha": row["task"],
            "times": data["times"],
            "want": want,
            "error": se,
            "phase": data["phase"].item(),
        }
        if folder is not None:
            item = e.prepare(n, folder)
            if e.kept.key(item["task"]) != row["task"] or not np.array_equal(item["times"], data["times"]):
                raise ValueError(f"{n}: changed task or ADC times")
            info["task"] = item["task"]
        selected[n] = info
    audit.published(rows)
    return selected


def grids():
    p = e.places()
    return {
        "lattice": lattice(),
        "sobol": p["sobol"][0],
        "reduced": p["random"][0][:1024],
        "random": p["random"][0],
    }


def digest(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype="<f8").tobytes()).hexdigest()


def read_koma(data, times):
    if "error" in data:
        raise ValueError("solver failure: " + data["error"])
    if not times_match(data["times"], times):
        raise ValueError("wrong KomaMRI ADC times")
    parts = np.asarray(data["signal"])
    if parts.shape != (len(times), 2) or parts.dtype.kind not in "iuf":
        raise ValueError("expected KomaMRI real/imaginary pairs")
    return score.vector(parts[:, 0] + 1j * parts[:, 1], "KomaMRI")


def json_rows(path, items):
    """Julia writes one record per design. Never select by row number alone."""
    rows = {}
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            n = int(record.pop("name"))
            if n not in items or n in rows:
                raise ValueError("unknown or duplicate Julia case")
            rows[n] = record
    if rows.keys() != items.keys():
        raise ValueError("incomplete Julia output")
    return rows


def koma_data(path, items):
    rows = json_rows(path, items)
    out = {}
    for n, row in rows.items():
        if set(row) != {v + suffix for v in KOMA.values() for suffix in ("", " s")}:
            raise ValueError(f"{n}: unexpected KomaMRI settings")
        out[n] = {}
        for key, label in KOMA.items():
            draws = row[label]
            if not isinstance(draws, list) or len(draws) != 4:
                raise ValueError(f"{n}: expected four complete KomaMRI draws, see {path}")
            out[n]["koma_" + key] = np.stack([read_koma(a, items[n]["times"]) for a in draws])
    return out


def variants(path, items, signals):
    rows = json_rows(path, items)
    for n, row in rows.items():
        if set(row) != set(EXTRA):
            raise ValueError(f"{n}: incomplete alternative settings")
        for key, data in row.items():
            signals[n]["koma_" + key] = read_koma(data, items[n]["times"])


def run_julia(items, work):
    tasks, spins, other = (work / f"{key}.json" for key in ("tasks", "spins", "grids"))
    primary, extra = work / "primary.jsonl", work / "variants.jsonl"
    tasks.write_text(json.dumps([i["task"] for i in items.values()]))
    spins.write_text(json.dumps({tag: [u.T.tolist() for u in group] for tag, group in e.places().items()}))
    other.write_text(json.dumps({k: u.T.tolist() for k, u in grids().items() if k in ("lattice", "sobol")}))
    for script, points, answers in (("fair.jl", spins, primary), ("compare_grid.jl", other, extra)):
        if answers.exists():
            raise ValueError("use a new work directory")
        subprocess.run(
            [
                "julia",
                f"--project={e.ROOT / 'validation'}",
                "-t",
                "4" if script == "fair.jl" else "2",
                str(e.HERE / script),
                str(tasks),
                str(points),
                str(answers),
            ],
            check=True,
        )
    signals = koma_data(primary, items)
    variants(extra, items, signals)
    return signals


def validate(n, name, y, times):
    x = np.asarray(y)
    shape = (4, len(times)) if name.startswith("koma_") and name in ORIGINAL else (len(times),)
    if x.shape != shape or x.dtype.kind != "c" or not np.isfinite(x).all():
        raise ValueError(f"{n} {name}: invalid or missing samples")


def write_archive(path, items, data):
    if items.keys() != data.keys():
        raise ValueError("incomplete set of designs")
    arrays = {"grid_" + key: np.array(digest(u)) for key, u in grids().items()}
    for n, case in items.items():
        if set(data[n]) != set(SOLVERS):
            raise ValueError(f"{n}: expected each solver setting exactly once")
        arrays[f"{n}_task"] = np.array(case["sha"])
        arrays[f"{n}_times"] = case["times"]
        for name, y in data[n].items():
            validate(n, name, y, case["times"])
            arrays[f"{n}_{name}"] = y
    np.savez_compressed(path, **arrays)


def run(program, out):
    import jemris

    if not os.environ.get("JEMRIS"):
        raise ValueError("set JEMRIS to the path to the v2.9.2 executable")
    out.mkdir(parents=True, exist_ok=False)
    work = out / "work"
    work.mkdir()
    items = cases(work)
    points = grids()
    results = run_julia(items, work)
    for n, i in items.items():
        task = i["task"]
        data = results[n]
        data["vlab_lattice"] = fixed(task, i["times"], program)
        for tag in ("lattice", "sobol"):
            data["reference_" + tag] = matched(task, points[tag])
        for tag, u in points.items():
            data["jemris_" + tag] = jemris.answer(task, u, seconds=e.JEMRIS_SECONDS)
        data["cartesian_sobol"] = jemris.answer(
            task, points["sobol"], solver="BM_CVODE", seconds=e.JEMRIS_SECONDS
        )
        np.savez(work / f"{n}.npz", **data)
        print(n, flush=True)
    write_archive(out / "signals.npz", items, results)


def original_scores(items):
    with (audit.ORIGINAL / "designs.csv").open() as f:
        records = {}
        for row in csv.DictReader(f):
            if row["label"] not in ORIGINAL.values():
                continue
            key = int(row["name"]), row["label"]
            if key in records or not row["off"]:
                raise ValueError("unexpected duplicate or missing published score")
            records[key] = row
    if records.keys() != {(n, name) for n in items for name in ORIGINAL.values()}:
        raise ValueError("incomplete set of published scores")
    return records


def evaluate(n, case, data, original):
    """First draw against the independent reference, then on identical points."""
    rows = []
    for name in SOLVERS:
        y = data[name]
        validate(n, name, y, case["times"])
        signal = y[0] if y.ndim == 2 else y
        result = score.compare(signal, case["want"], case["error"])
        row = {
            "seed": n,
            "solver": name,
            "adjusted": result.adjusted,
            "scaled": result.scaled,
            "absolute": result.absolute,
        }
        if name in ORIGINAL:
            old = original[n, ORIGINAL[name]]
            row["published"] = float(old["off"])
            row["repeat"] = format(result.adjusted, ".5g") == old["off"]
            if y.ndim == 2:
                # The primary score uses draw 1 only. Repeat the separate four-draw check as well.
                chance = np.sqrt(y.var(axis=0, ddof=1) / len(y))
                four = score.compare(y.mean(0), case["want"], np.hypot(chance, case["error"]))
                row.update(
                    four_draw=four.adjusted, repeat_four=format(four.adjusted, ".5g") == old["systematic"]
                )
        tag = name.rsplit("_", 1)[-1]
        if tag in ("lattice", "sobol") and not name.startswith("reference_"):
            refname = "reference_" + tag
            matched = score.compare(signal, data[refname])
            row.update(grid=tag, matched=matched.scaled, matched_absolute=matched.absolute)
            if name == "vlab_lattice":
                row["matched_fixed"] = score.compare(signal, data[refname], rotation=case["phase"]).scaled
        rows.append(row)
    return rows


def load(path):
    items = cases()
    original = original_scores(items)
    rows = []
    with np.load(path, allow_pickle=False) as src:
        coordinates = grids()
        keys = {f"{n}_{key}" for n in items for key in ("task", "times", *SOLVERS)}
        keys.update("grid_" + key for key in coordinates)
        if len(src.files) != len(keys) or set(src.files) != keys:
            raise ValueError("missing, duplicate or unexpected signal array")
        for key, x in coordinates.items():
            if str(src["grid_" + key]) != digest(x):
                raise ValueError(f"{key}: changed grid")
        for n, i in items.items():
            if str(src[f"{n}_task"]) != i["sha"] or not np.array_equal(src[f"{n}_times"], i["times"]):
                raise ValueError(f"{n}: changed task or ADC times")
            data = {name: src[f"{n}_{name}"] for name in SOLVERS}
            rows.extend(evaluate(n, i, data, original))
    return rows


def summary(rows):
    by_solver = defaultdict(list)
    for row in rows:
        by_solver[row["solver"]].append(row)
    if set(by_solver) != set(SOLVERS):
        raise ValueError("one result per solver required")
    result = {}
    expected = None
    for name, part in by_solver.items():
        labels = [r["seed"] for r in part]
        if (
            len(labels) != 100
            or labels != sorted(set(labels))
            or (expected is not None and labels != expected)
        ):
            raise ValueError("expected the same one hundred designs")
        expected = labels
        entry = {"answers": len(part)}
        for key in (
            "adjusted",
            "scaled",
            "absolute",
            "matched",
            "matched_absolute",
            "matched_fixed",
            "four_draw",
        ):
            if key not in part[0]:
                continue
            values = np.array([r[key] for r in part])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("invalid score")
            stats = {
                "median": float(np.median(values)),
                "maximum": float(values.max()),
                "seed_at_maximum": labels[values.argmax()],
            }
            if "absolute" not in key:
                failed = [r["seed"] for r in part if r[key] > e.LIMIT]
                stats.update(within=len(part) - len(failed), above=failed)
            entry[key] = stats
        for key in ("repeat", "repeat_four"):
            if key in part[0]:
                entry[key + "_differences"] = [r["seed"] for r in part if not r[key]]
        result[name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, metavar="VLAB")
    source.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() == SAVED.resolve():
        parser.error("choose a separate output directory")
    path = args.archive or SAVED / "signals.npz"
    if args.run:
        if not args.out or args.out.exists():
            parser.error("--run requires --out with a new directory")
        run(args.run.resolve(), args.out)
        path = args.out / "signals.npz"
    rows = load(path)
    stats = summary(rows)
    if args.out:
        audit.save(rows, stats, args.out)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
