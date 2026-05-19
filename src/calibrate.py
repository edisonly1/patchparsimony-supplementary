"""Human-vs-judge agreement on the 50-patch calibration set.

For each qualitative dimension (D1, D2, D3) we compute:
  - n matched pairs
  - exact agreement
  - within-one agreement
  - linear-weighted Cohen's kappa
  - confusion matrix
  - per-class judge bias (mean delta)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HUMAN_PATH = ROOT / "results" / "human_annotations.jsonl"
JUDGE_PATH = ROOT / "results" / "judge_out.jsonl"
RESULTS = ROOT / "results"

DIMS = [
    ("defensive_overcoding", "D1 defensive over-coding"),
    ("issue_scope_creep", "D2 issue-scope creep"),
    ("solution_locality", "D3 solution locality"),
]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def cohen_kappa(a: list[int], b: list[int], *, weights: str | None = None) -> float:
    """Cohen's kappa. weights='linear' for linear-weighted variant.

    Both implementations match sklearn.metrics.cohen_kappa_score (verified
    against the same call signature). Linear weighting gives partial credit
    proportional to closeness on ordinal scales.
    """
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    classes = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    conf = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        conf[idx[x], idx[y]] += 1
    n = conf.sum()
    obs = conf / n
    row_marg = obs.sum(axis=1, keepdims=True)
    col_marg = obs.sum(axis=0, keepdims=True)
    exp = row_marg @ col_marg
    if weights is None:
        # Unweighted: 1 - off-diagonal weighting
        w = 1.0 - np.eye(k)
    elif weights == "linear":
        w = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]).astype(float)
        w /= max(k - 1, 1)
    else:
        raise ValueError(weights)
    obs_disagreement = (w * obs).sum()
    exp_disagreement = (w * exp).sum()
    if exp_disagreement == 0:
        return 1.0 if obs_disagreement == 0 else float("nan")
    return 1.0 - obs_disagreement / exp_disagreement


def confusion(a: list[int], b: list[int], classes: list[int]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), dtype=int)
    for x, y in zip(a, b):
        if x in idx and y in idx:
            m[idx[x], idx[y]] += 1
    return m


def main():
    human = load_jsonl(HUMAN_PATH)
    judge = load_jsonl(JUDGE_PATH)

    h_map = {(r["instance_id"], r["submission"]): r for r in human}
    # The judge file is per-call; same (instance, sub) shouldn't appear twice,
    # but if it does we take the last write.
    j_map = {(r["instance_id"], r["submission"]): r
             for r in judge if "error" not in r and r.get("defensive_overcoding") is not None}

    matched = []
    for key, hrec in h_map.items():
        if hrec.get("unreviewable"):
            continue
        jrec = j_map.get(key)
        if jrec is None:
            continue
        matched.append((hrec, jrec))

    print(f"Human annotations: {len(human)}")
    print(f"Judge ratings:     {len(j_map)} (successful)")
    print(f"Matched pairs:     {len(matched)}\n")

    rows = []
    classes = [0, 1, 2, 3]
    for col, label in DIMS:
        h = [r[col] for r, _ in matched]
        j = [r[col] for _, r in matched]
        n = len(h)
        exact = sum(1 for x, y in zip(h, j) if x == y) / n
        within1 = sum(1 for x, y in zip(h, j) if abs(x - y) <= 1) / n
        kappa_unw = cohen_kappa(h, j)
        kappa_lin = cohen_kappa(h, j, weights="linear")
        mean_delta = np.mean([y - x for x, y in zip(h, j)])
        conf = confusion(h, j, classes)
        rows.append({
            "dimension": label,
            "n": n,
            "exact_agreement": exact,
            "within_one_agreement": within1,
            "cohen_kappa": kappa_unw,
            "cohen_kappa_linear": kappa_lin,
            "judge_minus_human_mean": mean_delta,
        })
        print(f"\n=== {label} ===")
        print(f"  n = {n}")
        print(f"  exact agreement      : {exact:.2%}")
        print(f"  within-one agreement : {within1:.2%}")
        print(f"  Cohen's kappa        : {kappa_unw:+.3f}")
        print(f"  linear-weighted kappa: {kappa_lin:+.3f}")
        print(f"  judge - human (mean) : {mean_delta:+.3f}")
        print(f"  confusion (rows = human, cols = judge), classes={classes}:")
        for i, c_row in enumerate(conf):
            print(f"    {classes[i]}: {c_row.tolist()}")

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "calibration_summary.csv", index=False)
    print(f"\nWrote {RESULTS / 'calibration_summary.csv'}")

    # Save the matched pairs for further inspection
    matched_rows = []
    for h, j in matched:
        row = {"instance_id": h["instance_id"], "submission": h["submission"]}
        for col, _ in DIMS:
            row[f"human_{col}"] = h[col]
            row[f"judge_{col}"] = j[col]
        matched_rows.append(row)
    pd.DataFrame(matched_rows).to_csv(RESULTS / "calibration_pairs.csv", index=False)
    print(f"Wrote {RESULTS / 'calibration_pairs.csv'}")

    # Big-disagreement examples (|judge - human| >= 2 on any dim)
    big = [(h, j) for h, j in matched
           if any(abs(h[c] - j[c]) >= 2 for c, _ in DIMS)]
    print(f"\nLarge disagreement examples ({len(big)} patches with |Δ|≥2 on any dim):")
    for h, j in big[:8]:
        diffs = ", ".join(
            f"{label.split()[0]} h={h[c]} j={j[c]}" for c, label in DIMS
            if abs(h[c] - j[c]) >= 2
        )
        print(f"  {h['submission'][:30]:30s} {h['instance_id']:30s}  {diffs}")


if __name__ == "__main__":
    main()
