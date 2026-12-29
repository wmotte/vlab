"""What does forcing an answer cost?"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import benchmark_score as score
import check_fair as audit
import check_voxel as integral
import compare_grid as common
import fair as e
import numpy as np

SAVED = e.ROOT / "results/comparisons/refusals"
METHODS = ("standard", "fixed", "refine")


def probe(item, program, method):
    """Call the solver exactly once. Keep timeouts and technical failures distinct."""
    if method not in ("fixed", "refine"):
        raise ValueError("unexpected method")
    try:
        result = e.run_vlab(
            item["task"],
            program=program,
            geometry="voxel",
            threads=2,
            resolved_spins=common.SIZE if method == "fixed" else None,
            refine=method == "refine",
        )
        if "none" in result:
            return {"timeout" if result["none"] == "too long" else "failed": np.array(result["none"])}
        if "refused" in result:
            reason = result["refused"]
            return {"refused" if reason.startswith("unsettled: ") else "failed": np.array(reason)}
        if not score.times_match(result["times"], item["times"]):
            raise ValueError("different ADC times")
        fields = {"signal": result["signal"], "spins": np.array(result["spins"])}
        if method == "refine":
            fields["difference"] = np.array(result["difference"])
        return fields
    except (ValueError, TypeError, KeyError, OSError) as ex:
        return {"failed": np.array(f"{type(ex).__name__}: {ex}")}


def extra_runs(program, out):
    """Separate files preserve even failed attempts if the run is interrupted."""
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        for n, data, row in audit.records(audit.SAVED / "signals.npz"):
            if "limit" in data or not tuple(choices(row)):
                continue
            item = e.prepare(n, work)
            if e.kept.key(item["task"]) != row["task"] or not np.array_equal(item["times"], data["times"]):
                raise ValueError("changed input")
            for method in choices(row):
                values = probe(item, program, method)
                np.savez(out / f"{n}_{method}.npz", task=data["task"], **values)
                print(n, method, next(iter(values)), flush=True)


def choices(base):
    if base["group"] != "counted":
        yield "fixed"
    if base["status"] == "refused":
        yield "refine"


def fields(n, method, data, times):
    """Distinguish a missing estimate from a valid answer close to zero."""
    if method not in METHODS:
        raise ValueError(f"{n}: unknown method")
    states = {"signal", "failed", "refused", "timeout"} & data.keys()
    if len(states) != 1:
        raise ValueError(f"{n}: expected one outcome")
    state = next(iter(states))
    if state != "signal":
        if (
            set(data) != {state}
            or data[state].ndim
            or data[state].dtype.kind != "U"
            or not str(data[state]).strip()
        ):
            raise ValueError(f"{n}: invalid reason")
        return {"status": state, "reason": str(data[state])}
    expected = {"spins", "signal"}
    if method != "fixed":
        expected.add("difference")
    if set(data) != expected:
        raise ValueError(f"{n}: incorrect fields for {method}")
    spins = data["spins"]
    if spins.ndim or spins.dtype.kind not in "ui" or spins < 64 or int(spins) & (int(spins) - 1):
        raise ValueError(f"{n}: invalid spin count")
    if method == "fixed" and spins != common.SIZE:
        raise ValueError(f"{n}: grid size changed")
    common.validate(n, method, data["signal"], times)
    answer = {"status": "answer", "spins": int(spins)}
    if "difference" in data:
        delta = data["difference"]
        if delta.ndim or delta.dtype.kind not in "iuf" or not np.isfinite(delta) or delta < 0:
            raise ValueError(f"{n}: invalid convergence estimate")
        answer["difference"] = float(delta)
    return answer


def collect(folder, path):
    """Pack only the new calls. The other signals remain in the two earlier archives."""
    arrays = {}
    remaining = set(folder.glob("*.npz"))
    for n, data, base in audit.records(audit.SAVED / "signals.npz"):
        if "limit" in data:
            continue
        for method in choices(base):
            file = folder / f"{n}_{method}.npz"
            if file not in remaining:
                raise ValueError(f"{n}: missing {method}")
            remaining.remove(file)
            with np.load(file, allow_pickle=False) as src:
                m = {k: src[k] for k in src.files}
                if len(m) != len(src.files) or str(m.pop("task", "")) != base["task"]:
                    raise ValueError(f"{n}: duplicate or mismatched task")
            fields(n, method, m, data["times"])
            arrays[f"{n}_task"] = data["task"]
            arrays.update({f"{n}_{method}_{k}": v for k, v in m.items()})
    if remaining:
        raise ValueError("unexpected files")
    np.savez_compressed(path, **arrays)


def comparison(n, base, data, method, observed, want):
    result = fields(n, method, observed, data["times"])
    row = {
        "seed": n,
        "method": method,
        "standard": base["status"],
        "task": base["task"],
        "weak": bool(np.max(abs(want)) < score.FLOOR),
        **result,
    }
    if result["status"] == "answer":
        errors = integral.measures(observed["signal"], want, data["phase"].item())
        row.update(errors)
        if "difference" in result:
            row.update(excess=errors["fixed"] - result["difference"])
    return row


def load(path):
    rows = []
    with (
        np.load(path, allow_pickle=False) as src,
        np.load(common.SAVED / "signals.npz", allow_pickle=False) as fixed,
    ):
        keys = set(src.files)
        if len(keys) != len(src.files):
            raise ValueError("duplicate array")
        for n, data, base, levels, interp in integral.records(integral.SAVED / "signals.npz"):
            checked = integral.row(n, data, base, levels, interp)
            if not checked["stable"]:
                raise ValueError(f"{n}: unresolved reference")
            default = {
                k: data[k] for k in ("signal", "spins", "difference", "failed", "refused") if k in data
            }
            rows.append(comparison(n, base, data, "standard", default, levels[-1]))
            if base["group"] == "counted":
                if str(fixed[f"{n}_task"]) != base["task"] or not np.array_equal(
                    fixed[f"{n}_times"], data["times"]
                ):
                    raise ValueError(f"{n}: grid task changed")
                grid = {"signal": fixed[f"{n}_vlab_lattice"], "spins": np.array(common.SIZE)}
                rows.append(comparison(n, base, data, "fixed", grid, levels[-1]))
            else:
                key = f"{n}_task"
                if key not in keys or str(src[key]) != base["task"]:
                    raise ValueError(f"{n}: missing or changed task")
                keys.remove(key)
            for method in choices(base):
                prefix = f"{n}_{method}_"
                labels = [
                    k
                    for k in ("signal", "spins", "difference", "failed", "timeout", "refused")
                    if prefix + k in keys
                ]
                measured = {k: src[prefix + k] for k in labels}
                keys.difference_update(prefix + k for k in labels)
                rows.append(comparison(n, base, data, method, measured, levels[-1]))
        if keys:
            raise ValueError("unexpected result")
    return rows


def group(items):
    counts = Counter(r["status"] for r in items)
    result = {k: counts[k] for k in ("answer", "refused", "timeout", "failed")}
    result["designs"] = len(items)
    for k in ("fixed", "fit", "absolute", "fit_absolute", "excess"):
        scored = [r for r in items if k in r]
        if not scored:
            continue
        peak = max(scored, key=lambda r: r[k])
        stats = {
            "maximum": peak[k],
            "seed_at_maximum": peak["seed"],
            "median": float(np.median([r[k] for r in scored])),
        }
        if k in ("fixed", "fit", "excess"):
            limit = 0.0 if k == "excess" else e.LIMIT
            above = [r["seed"] for r in scored if r[k] > limit]
            stats.update(within=len(scored) - len(above), above=above)
        result[k] = stats
    return result


def summary(rows):
    by_method = {k: [r for r in rows if r["method"] == k] for k in METHODS}
    labels = {k: [r["seed"] for r in part] for k, part in by_method.items()}
    standard = by_method["standard"]
    targets = [r["seed"] for r in standard if r["status"] == "refused"]
    if (
        len(standard) != 255
        or labels["standard"] != sorted(set(labels["standard"]))
        or labels["fixed"] != labels["standard"]
        or labels["refine"] != targets
        or len(rows) != sum(map(len, by_method.values()))
    ):
        raise ValueError("designs or refusal set changed")
    by_method["forced_after_refusal"] = [r for r in by_method["fixed"] if r["standard"] == "refused"]
    by_method["with_retry"] = sorted(
        [r for r in standard if r["status"] != "refused"] + by_method["refine"], key=lambda r: r["seed"]
    )
    return {
        k: {
            "all": group(v),
            "strong": group([r for r in v if not r["weak"]]),
            "weak": group([r for r in v if r["weak"]]),
        }
        for k, v in by_method.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, metavar="VLAB", help="repeat the 217 additional calls only")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() == SAVED.resolve():
        parser.error("choose a separate output directory")
    path = args.archive or SAVED / "signals.npz"
    if args.run:
        if not args.out or args.out.exists():
            parser.error("--run requires --out with a new directory")
        extra_runs(args.run.resolve(), args.out / "work")
        path = args.out / "signals.npz"
        collect(args.out / "work", path)
    rows = load(path)
    stats = summary(rows)
    if args.out:
        audit.save(rows, stats, args.out)
    print(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
