"""Aggregate LLM-judge ratings and produce a qualitative leaderboard.

Reads results/judge_out.jsonl. For each submission, computes:
  - mean defensive_overcoding, issue_scope_creep, solution_locality (D1/D2/D3)
  - composite burden = mean(D1+D2+D3)/3  (range 0-3)
  - sample size

Then compares to pass-rate, deterministic burden (median_agent_changed), and
prints the rank-shifted leaderboard. Saves CSV + a figure.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent
JUDGE_OUT = ROOT / "results" / "judge_out.jsonl"
RESULTS = ROOT / "results"


def load_judge() -> pd.DataFrame:
    rows = []
    for line in JUDGE_OUT.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "error" in rec or rec.get("defensive_overcoding") is None:
            continue
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    if not JUDGE_OUT.exists():
        print(f"NOT FOUND: {JUDGE_OUT}")
        return
    df = load_judge()
    print(f"Loaded {len(df)} judge ratings")
    if df.empty:
        return

    g = df.groupby("submission")
    qual = pd.DataFrame({
        "n_judged": g.size(),
        "mean_d1_defensive": g["defensive_overcoding"].mean(),
        "mean_d2_scope_creep": g["issue_scope_creep"].mean(),
        "mean_d3_locality": g["solution_locality"].mean(),
        "pct_unreviewable": g["unreviewable"].mean() if "unreviewable" in df.columns else 0.0,
    }).reset_index()
    qual["composite_burden"] = (
        qual["mean_d1_defensive"]
        + qual["mean_d2_scope_creep"]
        + qual["mean_d3_locality"]
    ) / 3.0
    qual = qual.sort_values("composite_burden")
    print("\n=== Qualitative burden (LLM-judge) ===")
    print(qual.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    qual.to_csv(RESULTS / "burden_qualitative.csv", index=False)

    # Compare to pass rate and deterministic burden
    pr = pd.read_csv(RESULTS / "pass_rate.csv")
    bd = pd.read_csv(RESULTS / "burden_resolved.csv")
    merged = pr.merge(bd[["submission", "median_agent_changed"]], on="submission") \
               .merge(qual, on="submission", how="inner")

    print("\n=== Composite leaderboard ===")
    out = merged.sort_values("pass_rate", ascending=False).copy()
    out["rank_pass"] = out["pass_rate"].rank(ascending=False, method="min").astype(int)
    out["rank_burden_det"] = out["median_agent_changed"].rank(ascending=True, method="min").astype(int)
    out["rank_burden_qual"] = out["composite_burden"].rank(ascending=True, method="min").astype(int)
    cols = ["submission", "pass_rate", "median_agent_changed", "composite_burden",
            "rank_pass", "rank_burden_det", "rank_burden_qual"]
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Rank correlations
    print("\n=== Rank correlations (n=%d models) ===" % len(merged))
    for col, label in [
        ("median_agent_changed", "deterministic (median Δlines)"),
        ("composite_burden", "qualitative composite (D1+D2+D3)/3"),
        ("mean_d1_defensive", "qualitative D1 defensive over-coding"),
        ("mean_d2_scope_creep", "qualitative D2 issue-scope creep"),
        ("mean_d3_locality", "qualitative D3 solution locality"),
    ]:
        r_pass = merged["pass_rate"].rank(ascending=False)
        r_burden = merged[col].rank(ascending=True)
        tau, p_tau = kendalltau(r_pass, r_burden)
        rho, p_rho = spearmanr(r_pass, r_burden)
        print(f"  pass_rate vs {label:46s}  τ={tau:+.3f} (p={p_tau:.3f})  "
              f"ρ={rho:+.3f} (p={p_rho:.3f})")

    # Correlation between deterministic and qualitative burden
    det_qual_tau, _ = kendalltau(
        merged["median_agent_changed"].rank(ascending=True),
        merged["composite_burden"].rank(ascending=True),
    )
    print(f"\n  deterministic burden vs qualitative composite:   τ={det_qual_tau:+.3f}")

    # Per-instance D-score correlations with deterministic stats
    per_inst = pd.read_parquet(RESULTS / "per_instance.parquet")
    df_inst = df.merge(per_inst, on=["instance_id", "submission"], how="inner",
                       suffixes=("_judge", "_det"))
    print("\n=== Per-instance correlations between D-scores and deterministic axes ===")
    for d_col in ["defensive_overcoding", "issue_scope_creep", "solution_locality"]:
        for det_col, label in [
            ("agent_non_test_changed", "Δ non-test lines"),
            ("agent_n_non_test_files", "n non-test files"),
            ("agent_hunks", "hunks"),
            ("agent_n_test_files", "n test files touched"),
        ]:
            tau, p = kendalltau(df_inst[d_col], df_inst[det_col])
            print(f"  {d_col:22s} vs {label:25s}  τ={tau:+.3f} (p={p:.3g})")

    # Figure: pass-rate vs qualitative composite
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.scatter(merged["pass_rate"], merged["composite_burden"],
               s=120, c="#2b6cb0", edgecolor="white", linewidth=1.5, zorder=3)
    for _, row in merged.iterrows():
        ax.annotate(row["submission"],
                    (row["pass_rate"], row["composite_burden"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8)
    ax.set_xlabel("Pass rate on SWE-bench Verified")
    ax.set_ylabel("Qualitative review burden\n(mean D1+D2+D3)/3, 0-3 scale")
    ax.set_title("Pass rate vs. qualitative review burden (LLM-judge, resolved patches)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_pdf = RESULTS / "figures" / "passrate_vs_qualitative.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(f"\nwrote {out_pdf}")


if __name__ == "__main__":
    main()
