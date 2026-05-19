"""Pilot figures: pass-rate vs review-burden divergence."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SHORT_LABEL = {
    "agentless-1.5 (sonnet-3.5)": "Agentless 1.5\n(Sonnet-3.5)",
    "AutoCodeRover v2.0 (sonnet-3.5)": "AutoCodeRover 2.0\n(Sonnet-3.5)",
    "OpenHands CodeAct 2.1 (sonnet-3.5)": "OpenHands 2.1\n(Sonnet-3.5)",
    "Anthropic tools (sonnet-3.5)": "Anthropic tools\n(Sonnet-3.5)",
    "Anthropic tools (sonnet-3.7)": "Anthropic tools\n(Sonnet-3.7)",
    "PatchPilot v1.1 (o4-mini)": "PatchPilot 1.1\n(o4-mini)",
    "Agentless lite (o3-mini)": "Agentless lite\n(o3-mini)",
    "SWE-agent (gpt-4o)": "SWE-agent\n(gpt-4o)",
    "Devlo": "Devlo",
    "Marscode agent": "Marscode",
    "Composio SWEkit": "Composio\nSWEkit",
    "AgentScope": "AgentScope",
}


def _label(name: str) -> str:
    """Fall back to the raw name if the SHORT_LABEL dict doesn't have an entry."""
    return SHORT_LABEL.get(name, name)


HIGH_BURDEN_SUBS = {
    "OpenHands CodeAct 2.1 (sonnet-3.5)",
    "Anthropic tools (sonnet-3.5)",
    "Anthropic tools (sonnet-3.7)",
}


def _short(sub: str) -> str:
    """Compact display label for paper figures."""
    m = {
        "agentless-1.5 (sonnet-3.5)": "Agentless-1.5",
        "AutoCodeRover v2.0 (sonnet-3.5)": "AutoCodeRover",
        "OpenHands CodeAct 2.1 (sonnet-3.5)": "OpenHands",
        "Anthropic tools (sonnet-3.5)": "Anth-tools 3.5",
        "Anthropic tools (sonnet-3.7)": "Anth-tools 3.7",
        "PatchPilot v1.1 (o4-mini)": "PatchPilot",
        "Agentless lite (o3-mini)": "Agentless-lite",
        "SWE-agent (gpt-4o)": "SWE-agent",
        "Devlo": "Devlo",
        "Marscode agent": "Marscode",
        "Composio SWEkit": "Composio",
        "AgentScope": "AgentScope",
    }
    return m.get(sub, sub)


def _scatter_with_clusters(ax, df, x_col, y_col, ylabel, title, log_y=False):
    """Render one scatter panel with cluster colors and non-overlapping labels.

    Tries adjustText for automatic label placement; falls back to manual
    offsets if it isn't installed.
    """
    df = df.copy()
    df["cluster"] = df["submission"].apply(
        lambda s: "high" if s in HIGH_BURDEN_SUBS else "low"
    )
    palette = {"high": "#c0392b", "low": "#1f78b4"}
    for c, sub_df in df.groupby("cluster"):
        ax.scatter(
            sub_df[x_col], sub_df[y_col],
            s=130, color=palette[c],
            edgecolor="white", linewidth=1.4, zorder=3,
            label=("High-burden cluster" if c == "high" else "Low-burden cluster"),
        )
    texts = [
        ax.text(r[x_col], r[y_col], _short(r["submission"]),
                fontsize=9, zorder=4)
        for _, r in df.iterrows()
    ]
    try:
        from adjustText import adjust_text
        adjust_text(
            texts, ax=ax,
            arrowprops=dict(arrowstyle="-", color="grey", lw=0.5, alpha=0.6),
            expand=(1.4, 1.6),
            force_text=(0.6, 0.8),
        )
    except ImportError:
        pass
    if log_y:
        ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Pass rate on SWE-bench Verified")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, zorder=0)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)


def fig_passrate_vs_burden():
    """Single panel: deterministic only (kept for backwards-compatibility)."""
    pr = pd.read_csv(RESULTS / "pass_rate.csv")
    bd = pd.read_csv(RESULTS / "burden_resolved.csv")
    df = pr.merge(bd, on="submission")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _scatter_with_clusters(
        ax, df, "pass_rate", "median_agent_changed",
        ylabel="Median non-test lines changed\n(passing patches only)",
        title="Pass rate vs. patch size (resolved instances)",
    )
    fig.tight_layout()
    out = FIG_DIR / "passrate_vs_changed.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_passrate_two_panel():
    """Combined 2-panel figure for paper: deterministic + qualitative."""
    pr = pd.read_csv(RESULTS / "pass_rate.csv")
    bd = pd.read_csv(RESULTS / "burden_resolved.csv")
    df_det = pr.merge(bd, on="submission")
    qual_path = RESULTS / "burden_qualitative.csv"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    _scatter_with_clusters(
        axes[0], df_det, "pass_rate", "median_agent_changed",
        ylabel="Median non-test lines changed",
        title="(a) Deterministic: lines changed",
    )
    if qual_path.exists():
        qual = pd.read_csv(qual_path)
        df_qual = pr.merge(qual, on="submission")
        _scatter_with_clusters(
            axes[1], df_qual, "pass_rate", "composite_burden",
            ylabel="Mean composite (D1+D2+D3)/3, 0--3 scale",
            title="(b) Qualitative: LLM-judge composite",
        )
    fig.tight_layout()
    out = FIG_DIR / "passrate_two_panel.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_per_instance_bloat_box():
    df = pd.read_parquet(RESULTS / "per_instance.parquet")
    df = df[df["resolved"]].copy()
    order = ["agentless-1.5 (sonnet-3.5)",
             "AutoCodeRover v2.0 (sonnet-3.5)",
             "OpenHands CodeAct 2.1 (sonnet-3.5)",
             "Anthropic tools (sonnet-3.5)",
             "Anthropic tools (sonnet-3.7)"]
    data = [np.log(df[df["submission"] == s]["bloat_changed"].values + 1e-9) for s in order]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black"))
    for patch in bp["boxes"]:
        patch.set_facecolor("#a3bffa")
    ax.set_yticklabels([_label(s).replace("\n", " ") for s in order])
    ax.axvline(0, color="red", linestyle="--", alpha=0.5, label="gold size")
    ax.set_xlabel("log( non-test bloat ratio )  =  log(agent / gold + 1-line smoothing)")
    ax.set_title("Per-instance bloat distribution (resolved patches)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    out = FIG_DIR / "per_instance_bloat_box.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print("wrote", out)


def fig_leaderboard_reorder():
    pr = pd.read_csv(RESULTS / "pass_rate.csv")
    bd = pd.read_csv(RESULTS / "burden_resolved.csv")
    df = pr.merge(bd, on="submission")
    df["rank_pass"] = df["pass_rate"].rank(ascending=False, method="first")
    df["rank_burden"] = df["median_agent_changed"].rank(ascending=True, method="first")
    df = df.sort_values("rank_pass")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for _, r in df.iterrows():
        ax.plot([0, 1], [-r["rank_pass"], -r["rank_burden"]], "o-",
                color="#2b6cb0", lw=2, ms=8)
        ax.annotate(_label(r["submission"]).replace("\n", " "), (0, -r["rank_pass"]),
                    xytext=(-12, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9)
        ax.annotate(_label(r["submission"]).replace("\n", " "), (1, -r["rank_burden"]),
                    xytext=(12, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pass-rate rank", "Parsimony rank\n(median non-test lines)"])
    ax.set_yticks([])
    ax.set_xlim(-0.8, 1.8)
    ax.set_title("SWE-bench Verified: rank by pass rate vs by patch parsimony")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    out = FIG_DIR / "leaderboard_reorder.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_passrate_vs_burden()
    fig_passrate_two_panel()
    fig_per_instance_bloat_box()
    fig_leaderboard_reorder()
