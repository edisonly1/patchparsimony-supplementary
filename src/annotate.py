"""Terminal annotator for the human calibration set.

Usage:
  python -m src.annotate                    # start where you left off
  python -m src.annotate --resample --n 50  # build a new sample (seed-controlled)
  python -m src.annotate --status           # print progress only

Flow per patch:
  - shows ISSUE (truncated), GOLD patch, AGENT patch
  - shows short rubric anchors at the bottom
  - reads three 0-3 scores (D1 defensive, D2 scope creep, D3 locality)
  - optional one-line justification per dimension (press Enter to skip)
  - 's' to mark unreviewable, 'b' to go back, 'q' to quit
  - results appended to results/human_annotations.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PER_INSTANCE = ROOT / "results" / "per_instance.parquet"
GOLD_PARQUET = ROOT / "data" / "processed" / "verified_gold.parquet"
SUBS_DIR = ROOT / "data" / "raw" / "submissions"
SAMPLE_PATH = ROOT / "results" / "calibration_sample.jsonl"
ANNOTATIONS_PATH = ROOT / "results" / "human_annotations.jsonl"

SUBMISSION_DIRS = {
    "agentless-1.5 (sonnet-3.5)": "20241202_agentless-1.5_claude-3.5-sonnet-20241022",
    "OpenHands CodeAct 2.1 (sonnet-3.5)": "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
    "Anthropic tools (sonnet-3.5)": "20241022_tools_claude-3-5-sonnet-updated",
    "AutoCodeRover v2.0 (sonnet-3.5)": "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022",
    "Anthropic tools (sonnet-3.7)": "20250224_tools_claude-3-7-sonnet",
    "PatchPilot v1.1 (o4-mini)": "20250503_patchpilot-v1.1-o4-mini",
    "Agentless lite (o3-mini)": "20250214_agentless_lite_o3_mini",
    "SWE-agent (gpt-4o)": "20240728_sweagent_gpt4o",
    "Devlo": "20241108_devlo",
    "Marscode agent": "20241125_marscode-agent-dev",
    "Composio SWEkit": "20241016_composio_swekit",
    "AgentScope": "20250206_agentscope",
}

RUBRIC_CHEATSHEET = """\
\033[1mRUBRIC (0-3 scale, prefer lower if uncertain)\033[0m
  D1 \033[1mDefensive over-coding\033[0m: extra error handling / guards beyond issue need
     0=none  1=minor (single small guard)  2=moderate (multiple or broad try/except)  3=severe (silent fallbacks, masks real errors)
  D2 \033[1mIssue-scope creep\033[0m: changes outside the symptom path described in the issue
     0=on-path  1=adjacent (renamed helper, comment)  2=touches sibling module / unrequested feature  3=modifies unrelated subsystem / public API / dependencies
     NOTE: new tests added in the gold-target test file are NOT scope creep (score 0 for that)
  D3 \033[1mSolution locality\033[0m: concentration of edits (not the same as file count)
     0=one function or contiguous block  1=2-3 related call-sites in same module
     2=multiple modules/functions, cross-module reasoning required  3=sprawling / one edit duplicated across many places
"""


def clear_screen():
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()


def truncate(text: str, n: int = 2500) -> str:
    if len(text) <= n:
        return text
    half = n // 2 - 50
    return text[:half] + f"\n\n[... {len(text) - n} chars truncated ...]\n\n" + text[-half:]


def build_sample(n: int = 50, seed: int = 0) -> list[dict]:
    """Stratified random sample across submissions, balanced if possible."""
    df = pd.read_parquet(PER_INSTANCE)
    df = df[df["resolved"]].copy()
    gold = pd.read_parquet(GOLD_PARQUET).set_index("instance_id")
    rng = random.Random(seed)

    subs = sorted(df["submission"].unique())
    per_sub = max(1, n // len(subs))
    extra = n - per_sub * len(subs)

    rows: list[dict] = []
    for sub in subs:
        sub_rows = df[df["submission"] == sub].to_dict(orient="records")
        rng.shuffle(sub_rows)
        take = per_sub + (1 if extra > 0 else 0)
        if extra > 0:
            extra -= 1
        rows.extend(sub_rows[:take])

    out: list[dict] = []
    for row in rows:
        iid = row["instance_id"]
        sub_dir = SUBMISSION_DIRS.get(row["submission"])
        if not sub_dir:
            continue
        patch_path = SUBS_DIR / sub_dir / "logs" / iid / "patch.diff"
        if not patch_path.exists() or iid not in gold.index:
            continue
        gold_row = gold.loc[iid]
        out.append({
            "instance_id": iid,
            "submission": row["submission"],
            "repo": row["repo"],
            "problem_statement": gold_row["problem_statement"],
            "gold_patch": gold_row["patch"],
            "agent_patch": patch_path.read_text(errors="replace"),
            "n_files": row["agent_n_files"],
            "non_test_changed": row["agent_non_test_changed"],
        })
    rng.shuffle(out)
    return out[:n]


def load_or_build_sample(resample: bool, n: int, seed: int) -> list[dict]:
    if not resample and SAMPLE_PATH.exists():
        return [json.loads(l) for l in SAMPLE_PATH.read_text().splitlines() if l.strip()]
    sample = build_sample(n=n, seed=seed)
    SAMPLE_PATH.write_text("\n".join(json.dumps(r) for r in sample) + "\n")
    print(f"Wrote new calibration sample ({len(sample)} patches) to {SAMPLE_PATH}",
          file=sys.stderr)
    return sample


def load_annotations() -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if not ANNOTATIONS_PATH.exists():
        return out
    for line in ANNOTATIONS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[(rec["instance_id"], rec["submission"])] = rec
    return out


def save_annotations(annotations: dict[tuple[str, str], dict]) -> None:
    """Rewrite the whole annotations file (allows back-edits)."""
    ANNOTATIONS_PATH.write_text(
        "\n".join(json.dumps(r) for r in annotations.values()) + ("\n" if annotations else "")
    )


def read_score(prompt: str) -> int | None:
    while True:
        s = input(prompt).strip().lower()
        if s in {"q", "quit"}:
            return None
        if s in {"0", "1", "2", "3"}:
            return int(s)
        print(f"  enter 0, 1, 2, or 3 (got {s!r})")


def annotate_one(job: dict, idx: int, total: int) -> dict | str:
    """Returns the annotation dict, or the string command ('back', 'quit', 'skip')."""
    clear_screen()
    print(f"\033[1m=== Patch {idx + 1} / {total}   "
          f"({job['submission']}  |  {job['instance_id']}  |  {job['repo']})\033[0m")
    print(f"  agent stats: {int(job['n_files'])} file(s), {int(job['non_test_changed'])} non-test lines changed")
    print()
    print("\033[1mISSUE\033[0m")
    print(truncate(job["problem_statement"], 2000))
    print()
    print("\033[1mGOLD PATCH\033[0m")
    print(truncate(job["gold_patch"], 1800))
    print()
    print("\033[1mAGENT PATCH\033[0m")
    print(truncate(job["agent_patch"], 2200))
    print()
    print(RUBRIC_CHEATSHEET)
    print("\033[36mCommands: s=skip(unreviewable)  b=back  q=quit  "
          "scores accept 0-3\033[0m")
    print()

    while True:
        cmd = input("Score now? (Enter = continue, s/b/q = command): ").strip().lower()
        if cmd in {"s", "skip"}:
            return "skip"
        if cmd in {"b", "back"}:
            return "back"
        if cmd in {"q", "quit"}:
            return "quit"
        if cmd == "":
            break
        print(f"  unrecognized: {cmd!r}")

    d1 = read_score("  D1 defensive over-coding (0-3, q=quit): ")
    if d1 is None: return "quit"
    j1 = input("     justification (1 line, blank to skip): ").strip()
    d2 = read_score("  D2 issue-scope creep    (0-3, q=quit): ")
    if d2 is None: return "quit"
    j2 = input("     justification (1 line, blank to skip): ").strip()
    d3 = read_score("  D3 solution locality    (0-3, q=quit): ")
    if d3 is None: return "quit"
    j3 = input("     justification (1 line, blank to skip): ").strip()

    return {
        "instance_id": job["instance_id"],
        "submission": job["submission"],
        "repo": job["repo"],
        "defensive_overcoding": d1,
        "issue_scope_creep": d2,
        "solution_locality": d3,
        "justification_d1": j1,
        "justification_d2": j2,
        "justification_d3": j3,
        "unreviewable": False,
        "annotator": "human",
    }


def status(sample: list[dict]) -> None:
    anns = load_annotations()
    done = sum(1 for j in sample if (j["instance_id"], j["submission"]) in anns)
    skipped = sum(1 for r in anns.values() if r.get("unreviewable"))
    print(f"Calibration sample: {len(sample)} patches")
    print(f"  annotated: {done}")
    print(f"  remaining: {len(sample) - done}")
    print(f"  unreviewable (skipped): {skipped}")
    if done > 0:
        # quick distribution check
        scores = {"d1": [], "d2": [], "d3": []}
        for r in anns.values():
            if r.get("unreviewable"):
                continue
            scores["d1"].append(r.get("defensive_overcoding"))
            scores["d2"].append(r.get("issue_scope_creep"))
            scores["d3"].append(r.get("solution_locality"))
        print()
        for k, vs in scores.items():
            from collections import Counter
            c = Counter(vs)
            print(f"  {k}: " + "  ".join(f"{v}:{c.get(v, 0)}" for v in (0, 1, 2, 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resample", action="store_true", help="Rebuild the sample (overwrites).")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--status", action="store_true", help="Print progress only.")
    args = ap.parse_args()

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample = load_or_build_sample(args.resample, args.n, args.seed)

    if args.status:
        status(sample)
        return

    annotations = load_annotations()
    todo_order: list[int] = []
    for i, job in enumerate(sample):
        if (job["instance_id"], job["submission"]) not in annotations:
            todo_order.append(i)
    if not todo_order:
        print("All patches annotated.")
        status(sample)
        return

    print(f"\nResuming: {len(annotations)} done, {len(todo_order)} remaining. "
          f"Press Enter to start, or q to quit. ", end="")
    sys.stdout.flush()
    if input().strip().lower() in {"q", "quit"}:
        return

    history: list[int] = []
    while todo_order:
        i = todo_order.pop(0)
        job = sample[i]
        try:
            result = annotate_one(job, len(annotations), len(sample))
        except (EOFError, KeyboardInterrupt):
            print("\nInterrupted — annotations so far are saved.")
            return
        if result == "quit":
            break
        if result == "back":
            if history:
                prev = history.pop()
                # re-queue current, then previous so we redo previous
                todo_order.insert(0, i)
                todo_order.insert(0, prev)
                key = (sample[prev]["instance_id"], sample[prev]["submission"])
                annotations.pop(key, None)
                save_annotations(annotations)
                continue
            else:
                print("(already at first patch)")
                todo_order.insert(0, i)
                continue
        if result == "skip":
            result = {
                "instance_id": job["instance_id"],
                "submission": job["submission"],
                "repo": job["repo"],
                "unreviewable": True,
                "annotator": "human",
            }
        annotations[(job["instance_id"], job["submission"])] = result
        save_annotations(annotations)
        history.append(i)
        print(f"\n  saved ({len(annotations)}/{len(sample)} done).")

    clear_screen()
    print("Annotation session done.\n")
    status(sample)


if __name__ == "__main__":
    main()
