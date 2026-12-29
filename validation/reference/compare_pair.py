"""Run KomaMRI and MRzero on the very same hunter designs, with one shared reference.

    python compare_pair.py --designs 150 --out ../../results/comparisons/designs.csv

Scores are fractions, after subtraction of three standard errors as in compare_koma.off.
Refusals stay visible as text. Never resume by design number alone: kept keys the actual file,
model and settings, so a change to the generator cannot silently reuse the wrong design.
"""

import argparse
import csv
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import count as steps
from pathlib import Path

import compare_koma as kom
import compare_mrzero as mr
import kept


def sample(count, folder):
    if count < 1:
        raise ValueError("the number of designs must be positive")
    items = []
    with ProcessPoolExecutor(3) as pool:
        for start in steps(0, 100):
            batch = pool.map(kom.design_task, range(start, start + 100), [folder] * 100)
            items.extend(x for x in batch if x is not None)
            print(f"{len(items)} eligible designs after {start + 100} draws", flush=True)
            if len(items) >= count:
                return items[:count]


def main(count, out):
    with tempfile.TemporaryDirectory() as folder:
        items = sample(count, folder)
        with ThreadPoolExecutor(1) as julia, ThreadPoolExecutor(mr.WORKERS) as torch:
            job = julia.submit(kom.koma, items, folder)
            answers = []
            for i, found in enumerate(torch.map(mr.run, items), 1):
                answers.append(found)
                if i % 10 == 0:
                    print(f"MRzero {i}/{count}", flush=True)
            job.result()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(["name", "input_sha256", "vlab", "koma_plain", "koma_fine", "mrzero_plain", "mrzero_fine"])
            for item, found in zip(items, answers, strict=True):
                task = item["task"]
                own = kom.off(item["vlab"], item["want"], item["error"])
                w.writerow([task["name"], kept.key(task), own, item["plain"], item["fine"],
                            found["plain"], found["fine"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--designs", type=int, default=150)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.designs, args.out)
