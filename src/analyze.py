"""Pilot analysis: deterministic patch metrics across 5 SWE-bench Verified submissions.

Pipeline:
  1. Load gold patches from data/processed/verified_gold.parquet (per instance).
  2. For each submission, walk logs/<instance_id>/{patch.diff,report.json}.
  3. Parse stats and report status into a long-form per-instance dataframe.
  4. Aggregate per model and compare pass-rate vs burden rankings.

Run: python -m src.analyze
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import metrics as M

ROOT = Path(__file__).resolve().parent.parent
SUBS_DIR = ROOT / "data" / "raw" / "submissions"
GOLD_PARQUET = ROOT / "data" / "processed" / "verified_gold.parquet"
RESULTS_DIR = ROOT / "results"

# Label map: submission_dir -> short human-readable label used for plots/tables.
SUBMISSION_LABELS = {
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022": "agentless-1.5 (sonnet-3.5)",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022": "OpenHands CodeAct 2.1 (sonnet-3.5)",
    "20241022_tools_claude-3-5-sonnet-updated": "Anthropic tools (sonnet-3.5)",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022": "AutoCodeRover v2.0 (sonnet-3.5)",
    "20250224_tools_claude-3-7-sonnet": "Anthropic tools (sonnet-3.7)",
    "20250503_patchpilot-v1.1-o4-mini": "PatchPilot v1.1 (o4-mini)",
    "20250214_agentless_lite_o3_mini": "Agentless lite (o3-mini)",
    "20240728_sweagent_gpt4o": "SWE-agent (gpt-4o)",
    "20241108_devlo": "Devlo",
    "20241125_marscode-agent-dev": "Marscode agent",
    "20241016_composio_swekit": "Composio SWEkit",
    "20250206_agentscope": "AgentScope",
}


def discover_submissions() -> list[tuple[str, str]]:
    """Return [(label, sub_dir), ...] for every submission folder present on disk."""
    out: list[tuple[str, str]] = []
    if not SUBS_DIR.exists():
        return out
    for d in sorted(SUBS_DIR.iterdir()):
        if not d.is_dir():
            continue
        label = SUBMISSION_LABELS.get(d.name, d.name)
        out.append((label, d.name))
    return out


SUBMISSIONS = discover_submissions()


def load_gold() -> dict[str, dict]:
    df = pd.read_parquet(GOLD_PARQUET)
    out = {}
    for _, row in df.iterrows():
        s = M.parse_diff(row["patch"] or "")
        out[row["instance_id"]] = {
            "gold_patch": row["patch"],
            "gold_stats": s,
            "repo": row["repo"],
        }
    return out


def load_submission_rows(sub_label: str, sub_dir: str, gold: dict) -> list[dict]:
    base = SUBS_DIR / sub_dir / "logs"
    rows: list[dict] = []
    if not base.exists():
        print(f"[warn] missing {base}")
        return rows
    for inst_dir in sorted(base.iterdir()):
        if not inst_dir.is_dir():
            continue
        iid = inst_dir.name
        patch_path = inst_dir / "patch.diff"
        report_path = inst_dir / "report.json"
        if not patch_path.exists() or not report_path.exists():
            continue
        try:
            report = json.loads(report_path.read_text())
        except Exception:
            continue
        rep = report.get(iid, {})
        resolved = bool(rep.get("resolved", False))
        applied = bool(rep.get("patch_successfully_applied", False))
        patch_text = patch_path.read_text(errors="replace")
        a = M.parse_diff(patch_text)
        g = gold.get(iid, {}).get("gold_stats")
        if g is None:
            continue
        rows.append({
            "submission": sub_label,
            "submission_dir": sub_dir,
            "instance_id": iid,
            "repo": gold[iid]["repo"],
            "resolved": resolved,
            "applied": applied,
            "agent_added": a.added,
            "agent_deleted": a.deleted,
            "agent_total_changed": a.total_changed,
            "agent_non_test_changed": a.non_test_changed,
            "agent_n_files": a.n_files,
            "agent_n_non_test_files": a.n_non_test_files,
            "agent_n_test_files": a.n_test_files,
            "agent_hunks": a.hunks,
            "agent_max_file_changed": a.max_file_changed,
            "gold_total_changed": g.total_changed,
            "gold_non_test_changed": g.non_test_changed,
            "gold_n_files": g.n_files,
            "gold_n_non_test_files": g.n_non_test_files,
            "gold_hunks": g.hunks,
        })
    return rows


def build_long_df(gold: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for label, sub_dir in SUBMISSIONS:
        sr = load_submission_rows(label, sub_dir, gold)
        print(f"  {label}: {len(sr)} instances")
        rows.extend(sr)
    df = pd.DataFrame(rows)
    # add ratio columns (add-one smoothing so 0-line gold doesn't div-by-zero)
    df["bloat_changed"] = (df["agent_non_test_changed"] + 1) / (df["gold_non_test_changed"] + 1)
    df["bloat_files"] = (df["agent_n_non_test_files"] + 1) / (df["gold_n_non_test_files"] + 1)
    df["log_bloat_changed"] = np.log(df["bloat_changed"])
    return df


def per_model_agg(df: pd.DataFrame, resolved_only: bool = True) -> pd.DataFrame:
    sub = df[df["resolved"]] if resolved_only else df
    g = sub.groupby("submission")
    out = pd.DataFrame({
        "n": g.size(),
        "median_agent_changed": g["agent_non_test_changed"].median(),
        "mean_agent_changed": g["agent_non_test_changed"].mean(),
        "median_agent_files": g["agent_n_non_test_files"].median(),
        "mean_agent_files": g["agent_n_non_test_files"].mean(),
        "median_bloat_changed": g["bloat_changed"].median(),
        "mean_log_bloat_changed": g["log_bloat_changed"].mean(),
        "median_bloat_files": g["bloat_files"].median(),
        "median_hunks": g["agent_hunks"].median(),
        "median_max_file_changed": g["agent_max_file_changed"].median(),
        "pct_multi_file": (g["agent_n_non_test_files"].apply(lambda s: (s > 1).mean())),
        "pct_touch_tests": (g["agent_n_test_files"].apply(lambda s: (s > 0).mean())),
    })
    return out.reset_index()


def pass_rate_table(df: pd.DataFrame, n_total: int = 500) -> pd.DataFrame:
    g = df.groupby("submission")
    out = pd.DataFrame({
        "n_attempted": g.size(),
        "n_applied": g["applied"].sum(),
        "n_resolved": g["resolved"].sum(),
    })
    out["pass_rate"] = out["n_resolved"] / n_total
    return out.reset_index()


def compare_rankings(passrate: pd.DataFrame, burden: pd.DataFrame, burden_col: str):
    df = passrate.merge(burden[["submission", burden_col]], on="submission")
    # Higher pass-rate = better. Higher burden_col = worse. So rank both descending.
    # We want correlation between "rank by pass rate desc" vs "rank by burden ascending"
    df["rank_pass"] = df["pass_rate"].rank(ascending=False, method="average")
    df["rank_burden"] = df[burden_col].rank(ascending=True, method="average")  # low burden = best
    tau, tau_p = kendalltau(df["rank_pass"], df["rank_burden"])
    rho, rho_p = spearmanr(df["rank_pass"], df["rank_burden"])
    return df, tau, tau_p, rho, rho_p


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading gold patches...")
    gold = load_gold()
    print(f"  loaded {len(gold)} gold patches")
    print("Loading submissions...")
    df = build_long_df(gold)
    df.to_parquet(RESULTS_DIR / "per_instance.parquet")
    print(f"\nTotal rows: {len(df)}")

    print("\n=== Pass-rate table ===")
    pr = pass_rate_table(df)
    print(pr.to_string(index=False))
    pr.to_csv(RESULTS_DIR / "pass_rate.csv", index=False)

    print("\n=== Burden table (RESOLVED-only) ===")
    bd = per_model_agg(df, resolved_only=True)
    print(bd.to_string(index=False))
    bd.to_csv(RESULTS_DIR / "burden_resolved.csv", index=False)

    print("\n=== Ranking comparison (passing patches only) ===")
    for col in ["median_agent_changed", "median_bloat_changed",
                "median_agent_files", "median_bloat_files",
                "pct_multi_file", "median_hunks", "median_max_file_changed"]:
        if col not in bd.columns:
            continue
        merged, tau, tau_p, rho, rho_p = compare_rankings(pr, bd, col)
        print(f"\n burden_col={col}")
        print(f"  Kendall tau = {tau:.3f} (p={tau_p:.3f})")
        print(f"  Spearman rho = {rho:.3f} (p={rho_p:.3f})")
        print(merged[["submission", "pass_rate", col, "rank_pass", "rank_burden"]]
              .sort_values("rank_pass").to_string(index=False))

    # also save a sample of per-instance rows so we can eyeball
    df.sample(min(30, len(df)), random_state=0).to_csv(RESULTS_DIR / "per_instance_sample.csv", index=False)


if __name__ == "__main__":
    main()
