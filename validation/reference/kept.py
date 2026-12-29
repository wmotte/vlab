"""Answers of the slow programs on disk, by what they depend on.

A design of the hunter takes the reference seconds, KomaMRI and MRzero up to minutes. Their answer
depends only on the `.seq` file, the task (tissue, fields, cycles, times) and the program with its
settings, so a second run of `compare_koma.py` or `compare_mrzero.py`, for instance after a change
to `vlab`, takes them from here. The key holds the bytes of the file, not its name: a hunter that
draws other designs under the same number gets new answers.

    VFCD_CACHE=/elsewhere   # instead of ~/.cache/vfcd
    VFCD_NO_CACHE=1         # always compute anew
"""

import hashlib
import json
import os
import pickle
from pathlib import Path

CACHE = Path(os.environ.get("VFCD_CACHE", Path.home() / ".cache/vfcd")) / "reference"


def key(task, *program):
    """Hash of the file of `task`, the rest of the task except its name, and `program`: anything
    that names the program, its version and its settings."""
    h = hashlib.sha256(Path(task["file"]).read_bytes())
    rest = {k: v for k, v in task.items() if k not in ("file", "name")}
    h.update(json.dumps(rest, sort_keys=True, default=repr).encode())
    for p in program:
        h.update(repr(p).encode())
    return h.hexdigest()


def source(*paths):
    """Hash of files, for a key that changes with the code that computes."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def get(kind, k):
    """The kept answer, or None."""
    path = CACHE / kind / f"{k}.pkl"
    if os.environ.get("VFCD_NO_CACHE") or not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def put(kind, k, value):
    if os.environ.get("VFCD_NO_CACHE"):
        return value
    path = CACHE / kind / f"{k}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.tmp")
    with open(part, "wb") as f:
        pickle.dump(value, f)
    part.replace(path)
    return value
