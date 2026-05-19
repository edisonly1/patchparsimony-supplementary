"""Bootstrap 95% CIs over per-instance qualitative ratings.

For each submission, resample with replacement n_boot times and compute
the mean of each dimension + the composite. Returns 2.5/50/97.5 percentiles.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
JUDGE_PATH = ROOT / "results" / "judge_out.jsonl"
RESULTS = ROOT / "results"

N_BOOT = 1000
RNG = np.random.default_rng(0)


def load_judge() -> pd.DataFrame:
    rows = []
    for line in JUDGE_PATH.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r or r.get("defensive_overcoding") is None:
            continue
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    df = load_judge()
    print(f"Loaded {len(df)} successful judge ratings\n")

    out = []
    for sub, g in df.groupby("submission"):
        d1 = g["defensive_overcoding"].to_numpy()
        d2 = g["issue_scope_creep"].to_numpy()
        d3 = g["solution_locality"].to_numpy()
        n = len(d1)
        # composite per-instance, then bootstrap means
        comp_per_instance = (d1 + d2 + d3) / 3.0
        boot_means_comp = np.empty(N_BOOT)
        boot_means_d1 = np.empty(N_BOOT)
        boot_means_d2 = np.empty(N_BOOT)
        boot_means_d3 = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = RNG.integers(0, n, n)
            boot_means_comp[i] = comp_per_instance[idx].mean()
            boot_means_d1[i] = d1[idx].mean()
            boot_means_d2[i] = d2[idx].mean()
            boot_means_d3[i] = d3[idx].mean()

        def ci(arr):
            lo, mid, hi = np.percentile(arr, [2.5, 50, 97.5])
            return lo, mid, hi

        out.append({
            "submission": sub, "n": n,
            "composite_lo": ci(boot_means_comp)[0],
            "composite_med": ci(boot_means_comp)[1],
            "composite_hi": ci(boot_means_comp)[2],
            "d1_lo": ci(boot_means_d1)[0], "d1_med": ci(boot_means_d1)[1], "d1_hi": ci(boot_means_d1)[2],
            "d2_lo": ci(boot_means_d2)[0], "d2_med": ci(boot_means_d2)[1], "d2_hi": ci(boot_means_d2)[2],
            "d3_lo": ci(boot_means_d3)[0], "d3_med": ci(boot_means_d3)[1], "d3_hi": ci(boot_means_d3)[2],
        })

    res = pd.DataFrame(out).sort_values("composite_med")
    print(res[["submission", "n", "composite_lo", "composite_med", "composite_hi"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"
    ))
    res.to_csv(RESULTS / "burden_qualitative_bootstrap.csv", index=False)
    print(f"\nWrote {RESULTS / 'burden_qualitative_bootstrap.csv'}")


if __name__ == "__main__":
    main()
