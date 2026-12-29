"""Generate and run the prospective series, one design at a time.

Use new500.py for analysis. Each seed has one checkpoint. A reference
timeout or failure stays in the archive and never triggers a replacement.
"""

import argparse
import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

import check_fair as audit
import check_refusals as retry
import fair as e
import numpy as np
import scipy
import voxel_integral as exact

FIRST = 3_000_000
COUNT = 500
SECONDS = 300
SAVED = e.ROOT / "results/comparisons/new500"


def reference_worker(pipe):
    """Reuse the interpreter but never share simulation state between designs."""
    with pipe:
        while (item := pipe.recv()) is not None:
            try:
                cycle = e.Cycle(item["file"])
                data = exact.refine(cycle, item)
            except (ValueError, NotImplementedError, ArithmeticError, MemoryError) as err:
                data = {"unavailable": np.array(f"{type(err).__name__}: {err}")}
            pipe.send(data)


class Reference:
    """A timeout applies to the whole refinement, including interpolation checks."""

    def __init__(self):
        self.worker = self.parent = None

    def close(self):
        if self.worker is None:
            return
        try:
            self.parent.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.parent.close()
        self.worker.join(1)
        if self.worker.is_alive():
            self.worker.kill()
            self.worker.join()
        self.worker.close()
        self.worker = self.parent = None

    def __call__(self, task):
        if self.worker is None:
            ctx = mp.get_context("spawn")
            self.parent, child = ctx.Pipe()
            self.worker = ctx.Process(target=reference_worker, args=(child,))
            self.worker.start()
            child.close()
        try:
            self.parent.send(task)
            if self.parent.poll(SECONDS):
                return self.parent.recv()
            self.worker.kill()
            reason = f"timeout at {SECONDS} s"
        except (EOFError, OSError) as exc:
            reason = f"reference worker failed ({type(exc).__name__})"
        self.close()
        return {"unavailable": np.array(reason)}


def measure(n, folder, program, reference):
    data, item = audit.design(n, folder)
    if item is None:
        return data

    try:
        regular = audit.observation(item, program)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        regular = {"failed": np.array(f"{type(exc).__name__}: {exc}")}
    if str(regular.get("failed", "")) == "too long":
        regular["timeout"] = regular.pop("failed")
    outcomes = {"standard": regular, "fixed": retry.probe(item, program, "fixed")}
    if "refused" in regular:
        outcomes["refine"] = retry.probe(item, program, "refine")
    for mode, fields in outcomes.items():
        data.update({mode + "_" + key: value for key, value in fields.items()})
    data.update(reference(item["task"]))
    return data


def write_once(path, **arrays):
    # Exclusive creation prevents a second experiment from overwriting the first.
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("unsafe array type")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "archive.npz"
        np.savez_compressed(part, **arrays)
        path.hardlink_to(part)


def identity(program):
    paths = [
        "reference",
        "hunter",
        "fair",
        "benchmark_score",
        "kept",
        "check_fair",
        "check_voxel",
        "check_refusals",
        "compare_grid",
        "voxel_integral",
    ]
    return json.dumps(
        {
            "executable": e.kept.source(program),
            "code": e.kept.source(Path(__file__), *(e.HERE / (name + ".py") for name in paths)),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pypulseq": e.pp.__version__,
            "python": sys.version.split()[0],
        },
        sort_keys=True,
    )


def run(program, out):
    state = out / "work"
    dest = out / "signals.npz"
    if out.resolve() == SAVED.resolve() or dest.exists():
        raise ValueError("use a separate output directory")
    state.mkdir(parents=True, exist_ok=True)
    source = identity(program)
    arrays = {}
    n = FIRST
    count = 0
    ref = Reference()
    try:
        with tempfile.TemporaryDirectory() as work:
            while count < COUNT:
                path = state / f"{n}.npz"
                if path.exists():
                    data = audit.restore(path, source)
                    audit.verify_seed(n, data, work)
                else:
                    data = measure(n, work, program, ref)
                    audit.checkpoint(path, source, data)
                arrays.update({f"{n}_{k}": value for k, value in data.items()})
                if "limit" not in data:
                    count += 1
                    print(n, count, flush=True)
                n += 1
    finally:
        ref.close()
    if source != identity(program):
        raise ValueError("changed calculation during run")
    write_once(dest, **arrays)
    print(source, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, metavar="VLAB")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.run.resolve(), args.out)
