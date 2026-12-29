"""Audit the second 100-design benchmark.

Rescore the saved measurements without simulating anything:
    uv run --locked python validation/reference/check_fair.py
Rebuild all sequences and check task digests and phase conventions:
    uv run --locked python validation/reference/check_fair.py --verify
Repeat both signal calculations in a separate directory (hours):
    uv run --locked python validation/reference/check_fair.py --run target/release/vlab --out /tmp/round2
"""

import argparse
import csv
import gzip
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import benchmark_score as score
import fair as e
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from scipy.stats import beta

SAVED = e.ROOT / "results/comparisons/recheck"
ORIGINAL = e.ROOT / "results/comparisons/fair"
SEEDS = range(2_000_000, 2_000_445)
EXTRA = 10_000_000
LARGE = 2**20
REPLICATES = 16
GROUPS = ("counted", "reference uncertain", "too weak")
LIMITS = {"pulse above 25 uT": "RF", "gradient limit": "gradient"}


def phase(cycle, design):
    """Rotation from the vlab convention to the reference, predicted from the RF alone."""
    pulses = [b for b in design["blocks"] if b["kind"] == "pulse"]
    before = [p for p in cycle.pulses if p.start < cycle.adcs[0].times[0]]
    if len(pulses) != len(cycle.pulses):
        raise ValueError("the event list and the RF train do not match")
    labels = [j for j in range(len(before)) if pulses[j]["use"] == "excitation"]
    if not labels:
        raise ValueError("no excitation before the first ADC")
    p = before[labels[-1]]
    if p.freq:
        raise ValueError("the receiver convention check assumes zero carrier offset")
    field = p.samples * np.exp(1j * p.phase)
    axis = np.column_stack((field.real, field.imag, np.zeros(len(field))))
    m = np.array([0.0, 0.0, 1.0])
    for step in Rotation.from_rotvec(-2 * np.pi * p.dt * axis).as_matrix():
        m = step @ m
    xy = complex(*m[:2])
    ref = np.angle(xy) if abs(xy) > 1e-3 else np.angle(field.sum()) + np.pi / 2
    # vlab takes phase-zero z to +y and makes the first readout positive.
    # reference.py takes it to -y and subtracts the receiver phase only.
    return -np.exp(1j * (ref - cycle.adcs[0].phase))


def design(n, folder):
    """Regenerate from a seed, without looking at any computed signal."""
    try:
        item = e.prepare(n, folder)
    except e.Impossible as ex:
        return {"limit": np.array(LIMITS[str(ex)])}, None
    task = item["task"]
    digest = e.kept.key(task)
    ret = {
        "task": np.array(digest),
        "file": np.array(e.kept.source(Path(task["file"]))),
        "times": item["times"],
        "phase": np.array(phase(e.Cycle(task["file"]), item["design"])),
    }
    return ret, item


def observation(item, program):
    """Run on every feasible design, independently of reference precision."""
    result = e.run_vlab(item["task"], program=program, geometry="voxel", threads=2)
    if "none" in result:
        return {"failed": np.array(result["none"])}
    if "refused" in result:
        reason = result["refused"]
        return {"refused" if reason.startswith("unsettled: ") else "failed": np.array(reason)}
    if not score.times_match(result["times"], item["times"]):
        raise ValueError("different ADC times")
    return {k: np.asarray(result[k]) for k in ("signal", "spins", "difference")}


def replicates(item, seed, spins):
    """Run a fresh reference, retaining all sixteen draws for checks of selection and precision."""
    t = item["task"]
    return e.simulate(
        t["file"],
        {k: t[k] for k in ("t1", "t2", "t2star")},
        b1=t["b1"],
        b0=t["b0"],
        cycles=t["cycles"],
        readouts=[(s, (0.0, 0.0, 0.0)) for s in item["times"]],
        spins=spins,
        seed=seed,
        replicates=REPLICATES,
        peaks=False,
    ).replicates


def estimate(parts, times):
    if parts.shape != (REPLICATES, len(times)) or parts.dtype.kind != "c" or not np.isfinite(parts).all():
        raise ValueError("expected sixteen finite complex replicate vectors")
    want, se = parts.mean(0), np.sqrt(parts.var(0, ddof=1) / REPLICATES)
    return want, se, e.check_reference(want, se, times)


def measure(n, folder, program):
    data, item = design(n, folder)
    if item is not None:
        data.update(observation(item, program))
        first = replicates(item, n, e.SPINS[0])
        if estimate(first, item["times"])[2] == "reference uncertain":
            data["initial"] = first
            data["base"] = replicates(item, n, e.SPINS[1])
        else:
            data["base"] = first
        data["parts"] = replicates(item, n + EXTRA, LARGE)
    return data


def filename(out, n):
    return out / f"{n}.npz"


def write_archive(out, files):
    """Keep the per-design arrays separate. No paths, timestamps or pickled Python objects."""
    arrays = {}
    seen = set()
    for n, item in files:
        if n in seen:
            raise ValueError(f"{n}: repeated result")
        seen.add(n)
        row(n, item)
        for name, value in item.items():
            arrays[f"{n}_{name}"] = np.asarray(value)
    if any(v.dtype.hasobject for v in arrays.values()):
        raise ValueError("object arrays are not supported")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "data.npz"
        np.savez_compressed(path, **arrays)
        path.replace(out)


def checkpoint(path, source, values):
    """Keep NPZ keyword names (notably 'file') apart from measured fields."""
    if any(np.asarray(v).dtype.hasobject for v in values.values()):
        raise ValueError("invalid checkpoint data")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "partial.npz"
        np.savez(part, source=source, **{"data_" + k: v for k, v in values.items()})
        # Same-volume link publishes the complete file without replacing a concurrent writer.
        path.hardlink_to(part)


def restore(path, source):
    with np.load(path, allow_pickle=False) as data:
        if (
            len(set(data.files)) != len(data.files)
            or "source" not in data.files
            or data["source"].ndim
            or str(data["source"]) != source
            or any(not k.startswith("data_") or len(k) == 5 for k in data.files if k != "source")
        ):
            raise ValueError("invalid checkpoint or changed computation, choose a new output directory")
        return {k[5:]: data[k] for k in data.files if k != "source"}


def calculate(program, out):
    if out.resolve() == SAVED.resolve():
        raise ValueError("choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    state = out / "work"
    state.mkdir(exist_ok=True)
    source = e.kept.source(
        program,
        e.HERE / "reference.py",
        e.HERE / "hunter.py",
        e.HERE / "fair.py",
        e.HERE / "benchmark_score.py",
        e.HERE / "kept.py",
        Path(__file__),
    ) + repr((np.__version__, scipy.__version__, e.pp.__version__))
    for n in SEEDS:
        path = filename(state, n)
        if path.exists():
            record = restore(path, source)
            verify_seed(n, record, state)
            row(n, record)
            continue
        data = measure(n, state, program)
        checkpoint(path, source, data)
        print(n, flush=True)

    def files():
        for n in SEEDS:
            yield n, restore(filename(state, n), source)

    write_archive(out / "signals.npz", files())


def references(data):
    times = score.vector(data["times"], "ADC times", real=True)
    if not score.times_match(times, times):
        raise ValueError("invalid ADC times")
    if "initial" in data and estimate(data["initial"], times)[2] != "reference uncertain":
        raise ValueError("only an uncertain first draw permits a second reference")
    base = estimate(data["base"], times)
    if "initial" not in data and base[2] == "reference uncertain":
        raise ValueError("missing second draw on uncertain reference")
    return base[:2], estimate(data["parts"], times)[:2]


def validate_metadata(n, data):
    for field in ("file", "task"):
        if data[field].ndim or not re.fullmatch(r"[a-f0-9]{64}", str(data[field])):
            raise ValueError(f"{n}: invalid {field} digest")
    phase = data["phase"]
    if phase.ndim or phase.dtype.kind != "c" or not np.isfinite(phase) or abs(abs(phase) - 1) > 1e-12:
        raise ValueError(f"{n}: invalid convention phase")
    if not score.times_match(data["times"], data["times"]):
        raise ValueError(f"{n}: invalid ADC times")


def validate_record(n, data):
    if "limit" in data:
        if set(data) != {"limit"} or data["limit"].ndim or str(data["limit"]) not in LIMITS.values():
            raise ValueError(f"{n}: invalid exclusion")
        return
    required = {"file", "task", "times", "phase", "base", "parts"}
    allowed = required | {"initial"}
    if "signal" in data:
        required |= {"signal", "spins", "difference"}
    elif "refused" in data or "failed" in data:
        label = "refused" if "refused" in data else "failed"
        if not str(data[label]).strip() or data[label].ndim or data[label].dtype.kind != "U":
            raise ValueError(f"{n}: empty failure reason")
        required.add(label)
    else:
        raise ValueError(f"{n}: missing status")
    if not required <= data.keys() or data.keys() - (required | allowed):
        raise ValueError(f"{n}: incomplete or ambiguous result")
    validate_metadata(n, data)
    if "signal" in data:
        spins, delta = data["spins"], data["difference"]
        if (
            spins.ndim
            or spins.dtype.kind not in "ui"
            or spins <= 0
            or delta.ndim
            or delta.dtype.kind not in "iuf"
            or not np.isfinite(delta)
            or delta < 0
        ):
            raise ValueError(f"{n}: invalid internal estimate")
        if data["signal"].dtype.kind != "c":
            raise ValueError(f"{n}: complex samples required")


def measures(want, se, data):
    category = e.check_reference(want, se, data["times"])
    fields = {
        "group": category,
        "peak": float(np.max(np.abs(want))),
        "max_relative_se": float(np.max(se / score.sized(want))),
    }
    if "signal" not in data:
        return fields
    fit = score.compare(data["signal"], want, se)
    fixed = score.compare(data["signal"], want, rotation=data["phase"].item())
    return {
        **fields,
        "adjusted": fit.adjusted,
        "scaled": fit.scaled,
        "absolute": fit.absolute,
        "fixed": fixed.scaled,
        "fixed_absolute": fixed.absolute,
        "phase_change_rad": float(np.angle(fit.rotation / fixed.rotation)),
    }


def row(n, data):
    result = {"seed": n}
    validate_record(n, data)
    if "limit" in data:
        return {**result, "limit": str(data["limit"])}
    base, larger = references(data)
    result.update(
        task=str(data["task"]),
        file=str(data["file"]),
        samples=len(data["times"]),
        ref_spins=e.SPINS[int("initial" in data)],
    )
    if "signal" in data:
        result.update(status="answer", spins=int(data["spins"]), difference=float(data["difference"]))
    else:
        status = "refused" if "refused" in data else "failed"
        result.update(status=status, reason=str(data[status]))
    for prefix, (want, se) in (("", base), ("larger_", larger)):
        result.update({prefix + k: v for k, v in measures(want, se, data).items()})
    return result


def verify_seed(n, data, folder):
    regenerated, item = design(n, folder)
    for k, v in regenerated.items():
        if k not in data:
            raise ValueError(f"{n}: changed feasibility")
        if k in ("times", "phase"):
            match = data[k].shape == v.shape and np.allclose(data[k], v, rtol=0, atol=1e-12)
        else:
            match = np.array_equal(data[k], v)
        if not match:
            raise ValueError(f"{n}: {k} changed")
    return item


def records(path, verify=False):
    """Read the whole seed range in order. Never silently drop a missing result."""
    with np.load(path, allow_pickle=False) as archive, tempfile.TemporaryDirectory() as tmp:
        keys = {n: [] for n in SEEDS}
        for key in archive.files:
            label, separator, field = key.partition("_")
            if (
                not separator
                or not re.fullmatch(r"[1-9][0-9]{6}", label)
                or int(label) not in keys
                or field in keys[int(label)]
            ):
                raise ValueError("unexpected archive key")
            keys[int(label)].append(field)
        for n, names in keys.items():
            if not names:
                raise ValueError(f"{n}: no record")
            data = {k: archive[f"{n}_{k}"] for k in names}
            if verify:
                verify_seed(n, data, tmp)
            yield n, data, row(n, data)


def load(path, verify=False):
    return [result for _, _, result in records(path, verify)]


def published(rows):
    with gzip.open(ORIGINAL / "designs.json.gz") as f:
        tasks = [(int(d["name"]), d["sha256"]) for d in json.load(f)]
    selected = [r for r in rows if r.get("group") == "counted"]
    if len(tasks) != 100 or tasks != [(r["seed"], r["task"]) for r in selected]:
        raise ValueError("designs, tasks or order differ from the original hundred")
    with (ORIGINAL / "designs.csv").open() as f:
        original = [r for r in csv.DictReader(f) if r["label"] == "vlab"]
    if [int(r["name"]) for r in original] != [n for n, _ in tasks]:
        raise ValueError("archived scores are incomplete or out of order")
    result = {}
    for old, new in (("off", "adjusted"), ("difference", "difference")):
        changed = []
        deltas = []
        for logged, r in zip(original, selected, strict=True):
            if new not in r or logged[old] != format(r[new], ".5g"):
                changed.append(r["seed"])
            if new in r:
                deltas.append(abs(r[new] - float(logged[old])))
        result[old] = {
            "different_at_saved_precision": changed,
            "largest_difference_from_table": max(deltas, default=None),
        }
    return result


def group(rows, prefix):
    """Report the same threshold with and without phase estimation or SE subtraction."""
    result = {"draws": len(rows)}
    for status in ("answer", "refused", "failed"):
        result[status] = sum(r["status"] == status for r in rows)
    for key in ("adjusted", "scaled", "fixed", "absolute", "fixed_absolute", "phase_change_rad"):
        values = [abs(r[prefix + key]) for r in rows if r["status"] == "answer"]
        if not values:
            continue
        peak = max(values)
        result[key] = {
            "median": float(np.median(values)),
            "maximum": peak,
            "seed_at_maximum": next(
                r["seed"] for r in rows if r["status"] == "answer" and abs(r[prefix + key]) == peak
            ),
        }
        if key in ("adjusted", "scaled", "fixed"):
            over = [r["seed"] for r in rows if r["status"] == "answer" and r[prefix + key] > e.LIMIT]
            result[key].update(pass_count=len(values) - len(over), above=len(over), above_seeds=over)
    return result


def summary(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("incomplete or duplicated seeds")
    eligible = [r for r in rows if "limit" not in r]
    selected = [r for r in eligible if r["group"] == "counted"]
    counts = Counter(r.get("limit", "eligible") for r in rows)
    changes = published(rows)
    primary = group(selected, "")
    # Two-sided exact binomial interval conditional on the design generator and selection.
    failed = primary.get("adjusted", {}).get("above", 0)
    total = primary["answer"]
    upper = 1.0 if total == failed else float(beta.ppf(0.975, failed + 1, total - failed))
    breakdown = {}
    for g in GROUPS:
        part = [r for r in eligible if r["group"] == g]
        breakdown[g] = {
            "original": group(part, ""),
            "larger_all": group(part, "larger_"),
            "larger_by_group": {
                name: group([r for r in part if r["larger_group"] == name], "larger_") for name in GROUPS
            },
        }
    return {
        "draws": len(rows),
        "screen": dict(counts),
        "reproduction": changes,
        "selected_samples": sum(r["samples"] for r in selected),
        "selected_reference_spins": dict(Counter(str(r["ref_spins"]) for r in selected)),
        "original_upper_95": upper,
        "groups": breakdown,
        "all_passing_larger_reference_checks": group(
            [r for r in eligible if r["larger_group"] == "counted"], "larger_"
        ),
    }


def save(rows, stats, out):
    out.mkdir(exist_ok=True, parents=True)
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="also regenerate and verify the input files")
    parser.add_argument(
        "--run", type=Path, metavar="PROGRAM", help="recompute all measurements with this vlab executable"
    )
    parser.add_argument("--archive", type=Path, help="read these signal arrays instead of the published ones")
    parser.add_argument("--out", type=Path, help="write summary and scores into a separate directory")
    args = parser.parse_args()
    path = args.archive or SAVED / "signals.npz"
    if args.run:
        if args.archive or not args.out:
            parser.error("--run requires --out and cannot be combined with --archive")
        calculate(args.run.resolve(), args.out)
        path = args.out / "signals.npz"
    if args.out and args.out.resolve() == SAVED.resolve():
        parser.error("choose a separate output directory")
    rows = load(path, args.verify or bool(args.run))
    stats = summary(rows)
    if args.out:
        save(rows, stats, args.out)
    print(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
