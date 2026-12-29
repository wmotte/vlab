"""Small sensitivity studies. These are interface examples, not scanner calibrations.

Run from the repository root with VLAB pointing to the current binary.
"""

import json

import vlab

SEQ = "tests/seq/refocused_slice.seq"


def compare(unit, path, cases):
    result = vlab.ensemble({"unit": unit, "endpoints": [path], "cases": cases})
    print(json.dumps(result, indent=2))
    return result


def compartments():
    # Keep the field and the acquisition identical within each pair.
    pairs = [
        ("nexi_hetero_gm", "nexi_gm"),
        ("sandix_ex_gm", "sandix_gm"),
        ("myelin_fibre_asym", "myelin_fibre"),
        ("gm_myelin", "gm_mt"),
        ("fat_6peak", "water_fat"),
    ]

    def args(model, field):
        return ["compartment", "tests/seq/cycle_alias.seq", "--preset", model, "--b1", field, "--cycles", "1"]

    compare(
        "relative signal",
        "abs:/total_signal/0",
        [
            {"name": f"{model} vs {baseline}, B1={b}", "args": args(model, b), "baseline": args(baseline, b)}
            for model, baseline in pairs
            for b in ("0.8", "1")
        ],
    )


def hardware():
    base = ["signal", SEQ, "--tissue", "WM", "--cycles", "1"]
    compare(
        "relative signal",
        "abs:/tissues/WM/signal/0",
        [
            {
                "name": model,
                "args": [*base, "--gradient-model", f"data/hardware/{model}.json"],
                "baseline": base,
            }
            for model in ("girf_7t_assumed", "girf_wuerzburg_7t")
        ],
    )
    screening = compare(
        "percent",
        "/report/pns/peak_percent",
        [
            {"name": model, "args": ["check", SEQ, "--pns", f"data/hardware/{model}.json"]}
            for model in ("pns_impulse_7t_head", "pns_head_insert_assumed")
        ],
    )
    print("Screening exit code", screening["screening_exit_code"])


if __name__ == "__main__":
    print(
        vlab.signal(
            "tests/seq/cycle_alias.seq",
            tissues=["GM", "WM"],
            cycles=2,
            b1="0.8:1.2:0.2",
            b0="-30,0,30",
            fractions=[0.25, 0.5, 1],
            confidence=True,
        )["confidence"]
    )
    compartments()
    hardware()
