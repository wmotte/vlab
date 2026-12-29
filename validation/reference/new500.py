"""Evaluate the prospective series of 500 sequences, keeping the original denominator.

Pass --verify to regenerate all inputs and check their digests, clocks, RF
phases, nominal limits and gradient classifications. No solver is required.
"""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import benchmark_score as score
import check_fair as audit
import check_refusals as retry
import check_voxel as integral
import fair as e
import hunter
import new500_run as run
import numpy as np
import voxel_integral as exact
from scipy.stats import binomtest

SAVED = run.SAVED
META = {"task", "file", "phase", "times"}
# The published archive has these seven additional 96-node calculations.
# --verify checks this classification from the actual Pulseq waveforms.
DOUBLE = {3000025, 3000117, 3000226, 3000407, 3000711, 3000718, 3000774}


def references(n, data, shared):
    """Report unstable values as unresolved. Never score a failed reference as zero."""
    if "unavailable" in data:
        reason = data["unavailable"]
        if (
            set(data) != {"unavailable"} | META
            or reason.ndim
            or reason.dtype.kind != "U"
            or not str(reason).strip()
        ):
            raise ValueError(f"{n}: invalid reference failure")
        if str(reason) in ("stable", "unstable"):
            raise ValueError(f"{n}: invalid failure reason")
        return {"reference": str(reason)}
    if "levels" not in data or data.keys() - (META | {"levels", "doubled"}):
        raise ValueError(f"{n}: unexpected fields or missing reference")
    change = integral.check_levels(n, data, data["times"], shared_axis=shared)
    levels = data["levels"]
    previous, want = levels[-2:]
    delta = score.compare(previous, want, rotation=1)
    small = score.compare(previous, want, rotation=1, floor=hunter.FLOOR)
    stable = exact.converged(previous, want) and (change is None or change <= exact.INTERPOLATION_TOL)
    peak = float(np.max(np.abs(want)))
    return {
        "reference": "stable" if stable else "unstable",
        "step_us": exact.STEPS[len(levels) - 1] * 1e6,
        "change": delta.scaled,
        "absolute_change": delta.absolute,
        "interpolation_change": change,
        "lower_change": small.scaled,
        "lower_stable": stable and small.scaled <= exact.SCALED_TOL,
        "peak": peak,
        "weak": peak < score.FLOOR,
    }


def measurements(n, data, shared):
    if not META <= data.keys():
        raise ValueError(f"{n}: missing metadata")
    audit.validate_metadata(n, data)
    obs = {method: {} for method in retry.METHODS}
    base = {}
    for key, value in data.items():
        name, _, field = key.partition("_")
        if name in obs:
            obs[name][field] = value
        else:
            base[key] = value
    meta = {
        "seed": n,
        "task": str(data["task"]),
        "samples": len(data["times"]),
        **references(n, base, shared),
    }
    if bool(obs["refine"]) != ("refused" in obs["standard"]):
        raise ValueError(f"{n}: incorrect retry set")
    phase = data["phase"].item()
    rows = []
    for method, observed in obs.items():
        if method == "refine" and not observed:
            continue
        row = dict(meta, method=method, **retry.fields(n, method, observed, data["times"]))
        rows.append(row)
        if row["status"] != "answer" or row["reference"] != "stable":
            continue
        prior, want = base["levels"][-2:]
        found = observed["signal"]
        row.update(integral.measures(found, want, phase))
        row["previous"] = score.compare(found, prior, rotation=phase).scaled
        row["reversal"] = (row["fixed"] > e.LIMIT) != (row["previous"] > e.LIMIT)
        if row["lower_stable"]:
            row["lower"] = score.compare(found, want, rotation=phase, floor=hunter.FLOOR).scaled
        if "difference" in row:
            row["excess"] = row["fixed"] - row["difference"]
    return rows


def series(keys):
    """The stopping rule counts feasible tasks, so even skipped seeds need a receipt."""
    ordered = {}
    for key in keys:
        left, _, field = key.partition("_")
        if not re.fullmatch(r"[1-9][0-9]{6}", left) or not field:
            raise ValueError("unexpected archive key")
        fields = ordered.setdefault(int(left), set())
        if field in fields:
            raise ValueError("duplicate array")
        fields.add(field)
    if sorted(ordered) != list(range(run.FIRST, run.FIRST + len(ordered))):
        raise ValueError("non-consecutive seeds")
    if (
        sum("limit" not in fields for fields in ordered.values()) != run.COUNT
        or "limit" in ordered[max(ordered)]
    ):
        raise ValueError("incorrect stopping rule")
    for n in sorted(ordered):
        yield n, sorted(ordered[n])


def load(path=SAVED / "signals.npz", verify=False):
    rows = []
    with np.load(path, allow_pickle=False) as archive, tempfile.TemporaryDirectory() as work:
        for n, fields in series(archive.files):
            data = {field: archive[f"{n}_{field}"] for field in fields}
            if verify:
                audit.verify_seed(n, data, work)
            if "limit" in data:
                audit.validate_record(n, data)
                rows.append({"seed": n, "method": "excluded", "reason": str(data["limit"])})
                continue
            shared = n in DOUBLE
            if verify:
                shared = exact.uses_interpolation(e.Cycle(str(Path(work) / f"{n}.seq")))
            rows.extend(measurements(n, data, shared))
    return rows


def interval(k, total):
    """Two-sided exact binomial interval, with one observation per design."""
    if total == 0:
        return None
    ci = binomtest(k, total).proportion_ci(confidence_level=0.95, method="exact")
    return {"count": k, "n": total, "fraction": k / total, "lower": ci.low, "upper": ci.high}


def distribution(rows, name):
    measured = [r for r in rows if name in r]
    if not measured:
        return {"n": 0}
    worst = max(measured, key=lambda r: r[name])
    stats = {
        "n": len(measured),
        "median": float(np.median([r[name] for r in measured])),
        "maximum": worst[name],
        "worst": worst["seed"],
    }
    if name in ("fixed", "fit", "lower"):
        stats["above"] = [r["seed"] for r in measured if r[name] > e.LIMIT]
    if name == "excess":
        stats["positive"] = [r["seed"] for r in measured if r[name] > 0]
    return stats


def group(items):
    states = Counter(r["status"] for r in items)
    answers = [r for r in items if r["status"] == "answer"]
    assessed = [r for r in answers if "fixed" in r]
    above = sum(r["fixed"] > e.LIMIT for r in assessed)
    return {
        "designs": len(items),
        **{s: states[s] for s in ("answer", "refused", "timeout", "failed")},
        "unassessed_answers": [r["seed"] for r in answers if "fixed" not in r],
        "verified_within": interval(len(assessed) - above, len(items)),
        "above_assessed": interval(above, len(assessed)),
        "reversals": [r["seed"] for r in assessed if r["reversal"]],
        **{key: distribution(assessed, key) for key in ("fixed", "absolute", "fit", "lower", "excess")},
    }


def summary(rows):
    groups = {k: [r for r in rows if r["method"] == k] for k in (*retry.METHODS, "excluded")}
    standard = groups["standard"]
    targets = [r["seed"] for r in standard if r["status"] == "refused"]
    if (
        len(standard) != run.COUNT
        or [r["seed"] for r in groups["fixed"]] != [r["seed"] for r in standard]
        or [r["seed"] for r in groups["refine"]] != targets
        or len(rows) != sum(map(len, groups.values()))
        or [r["seed"] for r in rows if r["method"] in ("standard", "excluded")]
        != list(range(run.FIRST, run.FIRST + run.COUNT + len(groups["excluded"])))
        or rows[-1]["method"] == "excluded"
    ):
        raise ValueError("incomplete or inconsistent attempt set")
    excluded = groups.pop("excluded")
    refs = [r for r in standard if r["reference"] == "stable"]
    groups["with_retry"] = sorted(
        [r for r in standard if r["status"] != "refused"] + groups["refine"], key=lambda r: r["seed"]
    )
    groups["fixed_after_refusal"] = [r for r in groups["fixed"] if r["seed"] in targets]
    return {
        "first": run.FIRST,
        "last": rows[-1]["seed"],
        "limits": dict(Counter(r["reason"] for r in excluded)),
        "references": dict(Counter(r["reference"] for r in standard)),
        "unresolved": [r["seed"] for r in standard if r["reference"] != "stable"],
        "steps_us": dict(Counter(str(r["step_us"]) for r in refs)),
        "lower_unstable": [r["seed"] for r in refs if not r["lower_stable"]],
        **{
            "largest_" + k: max((r[k] for r in refs if r[k] is not None), default=None)
            for k in ("change", "absolute_change", "interpolation_change", "lower_change")
        },
        **{
            name: {
                "all": group(items),
                "weak": group([r for r in items if r["reference"] == "stable" and r["weak"]]),
                "strong": group([r for r in items if r["reference"] == "stable" and not r["weak"]]),
            }
            for name, items in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() == SAVED.resolve():
        parser.error("choose a separate output directory")
    rows = load(args.archive or SAVED / "signals.npz", args.verify or bool(args.archive))
    stats = summary(rows)
    if args.out:
        audit.save(rows, stats, args.out)
    else:
        print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
