"""Audit the deterministic voxel integral.

The default recomputes all scores from the complex samples at every
refinement level. Use --verify to regenerate all inputs, or
--run --out /new/directory to repeat the integration.
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import benchmark_score as score
import check_fair as audit
import fair as e
import numpy as np
import voxel_integral as exact

SAVED = e.ROOT / "results/comparisons/voxel_integral"
FIELDS = ("task", "times", "levels")
# In the fixed corpus these five designs require interpolation. Check that
# classification against the gradient waveforms when rebuilding inputs.
SHARED_AXIS = {2000062, 2000072, 2000190, 2000344, 2000435}


def recompute(out):
    out.mkdir(parents=True, exist_ok=False)
    arrays = {}
    with tempfile.TemporaryDirectory() as work:
        for n, data, row in audit.records(audit.SAVED / "signals.npz"):
            if "limit" in data:
                continue
            cycle, task = check_input(n, data, work)
            results = exact.refine(cycle, task)
            check_levels(n, results, data["times"])
            results.update(task=data["task"], times=data["times"])
            arrays.update({f"{n}_{k}": v for k, v in results.items()})
            print(n, len(results["levels"]), flush=True)
    np.savez_compressed(out / "signals.npz", **arrays)


def check_input(n, data, folder):
    item = e.prepare(n, folder)
    task = item["task"]
    if str(data["task"]) != e.kept.key(task) or not np.array_equal(item["times"], data["times"]):
        raise ValueError(f"{n}: changed task or ADC times")
    cycle = e.Cycle(task["file"])
    if exact.uses_interpolation(cycle) != (n in SHARED_AXIS):
        raise ValueError(f"{n}: changed gradient classification")
    return cycle, task


def check_levels(n, results, times, *, shared_axis=None, steps=exact.STEPS):
    if shared_axis is None:
        shared_axis = n in SHARED_AXIS
    levels = results["levels"]
    if (
        levels.ndim != 2
        or levels.dtype.kind != "c"
        or not 3 <= len(levels) <= len(steps)
        or levels.shape[1] != len(times)
        or not np.isfinite(levels).all()
    ):
        raise ValueError(f"{n}: incomplete or invalid complex vectors")
    if any(exact.converged(levels[i - 1], levels[i]) for i in range(2, len(levels) - 1)):
        raise ValueError(f"{n}: continued past the prescribed stopping point")
    if len(levels) < len(steps) and not exact.converged(levels[-2], levels[-1]):
        raise ValueError(f"{n}: early stop")
    if ("doubled" in results) != shared_axis:
        raise ValueError(f"{n}: missing or unexpected interpolation check")
    if "doubled" in results and results["doubled"].dtype.kind != "c":
        raise ValueError(f"{n}: complex samples required")
    interpolation = (
        score.compare(results["doubled"], levels[-1], rotation=1).absolute if "doubled" in results else None
    )
    return interpolation


def records(path, verify=False):
    with np.load(path, allow_pickle=False) as src, tempfile.TemporaryDirectory() as tmp:
        keys = set(src.files)
        if len(src.files) != len(keys):
            raise ValueError("duplicate array")
        for n, data, base in audit.records(audit.SAVED / "signals.npz"):
            if "limit" in data:
                continue
            fields = FIELDS + (("doubled",) if n in SHARED_AXIS else ())
            arrays = {}
            for field in fields:
                key = f"{n}_{field}"
                if key not in keys:
                    raise ValueError(f"{n}: incomplete archive")
                arrays[field] = src[key]
                keys.remove(key)
            if any(not np.array_equal(arrays[key], data[key]) for key in ("task", "times")):
                raise ValueError(f"{n}: mismatched task or clock")
            if verify:
                check_input(n, data, tmp)
            interp = check_levels(n, arrays, data["times"])
            yield n, data, base, arrays["levels"], interp
        if keys:
            raise ValueError("unexpected signals")


def measures(found, want, rotation):
    fixed = score.compare(found, want, rotation=rotation)
    fit = score.compare(found, want)
    return {
        "fixed": fixed.scaled,
        "absolute": fixed.absolute,
        "fit": fit.scaled,
        "fit_absolute": fit.absolute,
    }


def row(n, data, base, levels, interp):
    previous, want = levels[-2:]
    delta = score.compare(previous, want, rotation=1)
    peak = float(np.abs(want).max())
    stable = exact.converged(previous, want) and (interp is None or interp <= exact.INTERPOLATION_TOL)
    report = {
        "seed": n,
        "task": base["task"],
        "group": base["group"],
        "larger_group": base["larger_group"],
        "status": base["status"],
        "samples": base["samples"],
        "peak": peak,
        "weak": peak < score.FLOOR,
        "stable": stable,
        "step_us": exact.STEPS[len(levels) - 1] * 1e6,
        "change": delta.scaled,
        "absolute_change": delta.absolute,
        "interpolation_change": interp,
    }
    for j in range(len(levels) - 1):
        diff = score.compare(levels[j], levels[j + 1], rotation=1)
        report[f"change_{j + 1}"] = diff.scaled
        report[f"absolute_change_{j + 1}"] = diff.absolute
    for name in ("base", "parts"):
        errors = measures(data[name].mean(0), want, 1.0)
        report.update({name + "_" + k: v for k, v in errors.items()})
    if "signal" not in data:
        report["reason"] = base["reason"]
        return report
    phase = data["phase"].item()
    now, before = (measures(data["signal"], a, phase) for a in (want, previous))
    report.update(now)
    for k in ("fit", "fixed"):
        report["previous_" + k] = before[k]
        report["reversal_" + k] = (now[k] > e.LIMIT) != (before[k] > e.LIMIT)
    report["larger_scaled"] = base["larger_scaled"]
    return report


def group(rows):
    result = {"designs": len(rows), "unstable": [r["seed"] for r in rows if not r["stable"]]}
    for status in ("answer", "refused", "failed"):
        result[status] = sum(r["status"] == status for r in rows)
    stable = [r for r in rows if r["stable"]]
    result["assessed"] = sum(r["status"] == "answer" for r in stable)
    for prefix in ("", "base_", "parts_"):
        for key in ("fit", "fixed", "absolute", "fit_absolute"):
            field = prefix + key
            data = [r for r in stable if field in r]
            if not data:
                continue
            worst = max(data, key=lambda r: r[field])
            values = [r[field] for r in data]
            stat = {
                "median": float(np.median(values)),
                "maximum": worst[field],
                "seed_at_maximum": worst["seed"],
            }
            if key in ("fixed", "fit"):
                above = [r["seed"] for r in data if r[field] > e.LIMIT]
                stat.update(within=len(data) - len(above), above=above)
            result[field] = stat
    return result


def summary(rows):
    if len(rows) != 255 or [r["seed"] for r in rows] != sorted({r["seed"] for r in rows}):
        raise ValueError("expected 255 distinct designs in order")
    return {
        "steps_us": dict(Counter(str(r["step_us"]) for r in rows)),
        "largest_change": max(r["change"] for r in rows),
        "largest_absolute_change": max(r["absolute_change"] for r in rows),
        "largest_interpolation_change": max((r["interpolation_change"] or 0) for r in rows),
        "reversals": {key: [r["seed"] for r in rows if r.get("reversal_" + key)] for key in ("fixed", "fit")},
        "all": group(rows),
        "original": group([r for r in rows if r["group"] == "counted"]),
        "others": group([r for r in rows if r["group"] != "counted"]),
        "weak": group([r for r in rows if r["weak"]]),
        "strong": group([r for r in rows if not r["weak"]]),
        "larger_by_group": {
            name: group([r for r in rows if r["larger_group"] == name]) for name in audit.GROUPS
        },
        "uncertain_above": group(
            [
                r
                for r in rows
                if r["larger_group"] == "reference uncertain" and r.get("larger_scaled", 0) > e.LIMIT
            ]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", action="store_true")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() == SAVED.resolve():
        parser.error("choose a separate output directory")
    path = args.archive or SAVED / "signals.npz"
    if args.run:
        if not args.out or args.out.exists():
            parser.error("--run requires --out with a new directory")
        recompute(args.out)
        path = args.out / "signals.npz"
    rows = [row(*items) for items in records(path, args.verify)]
    stats = summary(rows)
    if args.out:
        audit.save(rows, stats, args.out)
    print(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
