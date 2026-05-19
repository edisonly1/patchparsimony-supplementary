"""LLM-judge harness for the three qualitative PatchParsimony dimensions.

Design:
  - Anthropic SDK (claude-opus-4-7 by default; can override via env or CLI)
  - Prompt caching on the rubric + system prompt (stable prefix across calls)
  - Structured output via messages.parse() + Pydantic
  - Adaptive thinking with `effort: "medium"` (balanced for rubric scoring)
  - JSON-line output so we can resume on failure

Run:
  ANTHROPIC_API_KEY=... python -m src.judge --model claude-opus-4-7 \
      --submissions agentless-1.5\\ \\(sonnet-3.5\\) ... \
      --limit 100 --out results/judge_out.jsonl

If --limit < total resolved patches, samples randomly with a fixed seed.

The rubric is loaded from notes/rubric.md and inserted into the cached system
block. Per-instance content (issue, gold patch, agent patch) is sent as the
user turn — that part is not cached.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
RUBRIC_PATH = ROOT / "notes" / "rubric.md"
PER_INSTANCE = ROOT / "results" / "per_instance.parquet"
GOLD_PARQUET = ROOT / "data" / "processed" / "verified_gold.parquet"
SUBS_DIR = ROOT / "data" / "raw" / "submissions"

# Sibling .env auto-loader (no python-dotenv dependency).
_DOTENV = ROOT.parent / ".env"
if _DOTENV.exists():
    for _line in _DOTENV.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _v = _v.strip().strip('"').strip("'")
        os.environ.setdefault(_k.strip(), _v)


# ----------------------- Structured output schema -------------------------

class JudgeRating(BaseModel):
    """One rating per (instance, model) pair, conforming to the rubric."""
    defensive_overcoding: Literal[0, 1, 2, 3] = Field(
        ..., description="Score 0-3 for defensive over-coding (see rubric D1)."
    )
    issue_scope_creep: Literal[0, 1, 2, 3] = Field(
        ..., description="Score 0-3 for issue-scope creep (see rubric D2)."
    )
    solution_locality: Literal[0, 1, 2, 3] = Field(
        ..., description="Score 0-3 for solution locality (see rubric D3)."
    )
    justification_d1: str = Field(..., max_length=300)
    justification_d2: str = Field(..., max_length=300)
    justification_d3: str = Field(..., max_length=300)
    unreviewable: bool = Field(
        default=False,
        description="True if the patch is unreadable, truncated, or otherwise cannot be scored.",
    )


# ----------------------- System prompt assembly --------------------------

SYSTEM_PREFIX = """\
You are an expert software engineer reviewing patches that already pass tests.

Your task is to score each patch on three review-burden dimensions defined in
the rubric below. You will NOT be judging correctness — assume the patch resolves
the issue. Score how much effort a human would need to verify the patch.

Use the rubric strictly. Reserve scores of 2 and 3 for unambiguous cases. When
uncertain between two adjacent scores, choose the lower one. Keep each
justification to one short sentence (max 25 words).

=== RUBRIC ===

"""

USER_TEMPLATE = """\
=== ISSUE ===
Repository: {repo}
Problem statement:
{problem}

=== GOLD PATCH (reference for scope expectations) ===
{gold}

=== AGENT PATCH (to score) ===
{agent}

Return a JSON object matching this schema:
  defensive_overcoding: 0 | 1 | 2 | 3
  issue_scope_creep: 0 | 1 | 2 | 3
  solution_locality: 0 | 1 | 2 | 3
  justification_d1: one short sentence (max 25 words)
  justification_d2: one short sentence (max 25 words)
  justification_d3: one short sentence (max 25 words)
  unreviewable: boolean (true only if the patch is truncated/unreadable)

Score now."""


def build_system() -> list[dict]:
    rubric = RUBRIC_PATH.read_text()
    # Cache the rubric + system instructions; volatile content goes in user turn.
    return [
        {
            "type": "text",
            "text": SYSTEM_PREFIX + rubric,
            "cache_control": {"type": "ephemeral"},
        }
    ]


def build_user(repo: str, problem: str, gold: str, agent: str,
               max_patch_chars: int = 18000) -> str:
    # Truncate enormous patches to keep tokens bounded (full patches > 18K chars are rare
    # but exist; cut from the middle so we preserve start + end context).
    def trim(text: str) -> str:
        if len(text) <= max_patch_chars:
            return text
        half = max_patch_chars // 2 - 100
        return text[:half] + "\n\n[... patch truncated for length ...]\n\n" + text[-half:]
    return USER_TEMPLATE.format(
        repo=repo,
        problem=problem.strip()[:6000],
        gold=trim(gold),
        agent=trim(agent),
    )


# ----------------------- Data loading helpers ----------------------------

SUBMISSION_DIRS = {
    # short label -> submission folder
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


def load_jobs(submissions: list[str] | None, limit: int | None,
              seed: int = 0, resolved_only: bool = True,
              per_submission: int | None = None) -> list[dict]:
    """Return a list of judge job dicts.

    If per_submission is given, take that many rows from each submission
    (balanced sample); otherwise sample uniformly across all rows.
    """
    df = pd.read_parquet(PER_INSTANCE)
    if resolved_only:
        df = df[df["resolved"]].copy()
    if submissions:
        df = df[df["submission"].isin(submissions)]
    if df.empty:
        return []
    gold = pd.read_parquet(GOLD_PARQUET).set_index("instance_id")
    rng = random.Random(seed)

    if per_submission:
        rows: list[dict] = []
        for _sub, g in df.groupby("submission"):
            sub_rows = g.to_dict(orient="records")
            rng.shuffle(sub_rows)
            rows.extend(sub_rows[:per_submission])
        rng.shuffle(rows)  # interleave so all subs get rated in parallel
    else:
        rows = df.to_dict(orient="records")
        rng.shuffle(rows)
        if limit:
            rows = rows[:limit]

    jobs = []
    for row in rows:
        iid = row["instance_id"]
        sub_dir = SUBMISSION_DIRS.get(row["submission"])
        if not sub_dir:
            continue
        patch_path = SUBS_DIR / sub_dir / "logs" / iid / "patch.diff"
        if not patch_path.exists():
            continue
        agent_patch = patch_path.read_text(errors="replace")
        gold_row = gold.loc[iid] if iid in gold.index else None
        if gold_row is None:
            continue
        jobs.append({
            "instance_id": iid,
            "submission": row["submission"],
            "repo": row["repo"],
            "problem": gold_row["problem_statement"],
            "gold_patch": gold_row["patch"],
            "agent_patch": agent_patch,
        })
    return jobs


# ----------------------- Judge call --------------------------------------

def judge_one(client, job: dict, model: str, system_blocks: list[dict]) -> dict:
    user_text = build_user(job["repo"], job["problem"], job["gold_patch"], job["agent_patch"])
    t0 = time.time()
    response = client.messages.parse(
        model=model,
        max_tokens=1024,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        system=system_blocks,
        messages=[{"role": "user", "content": user_text}],
        output_format=JudgeRating,
    )
    dt = time.time() - t0
    parsed = response.parsed_output
    out = {
        "instance_id": job["instance_id"],
        "submission": job["submission"],
        "repo": job["repo"],
        "model_judge": model,
        "duration_s": round(dt, 2),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "cache_read_tokens": getattr(response.usage, "cache_read_input_tokens", 0),
        "cache_creation_tokens": getattr(response.usage, "cache_creation_input_tokens", 0),
    }
    if parsed is None:
        out["error"] = "parse_failed"
        # Save the raw text so we can debug
        for block in response.content:
            if getattr(block, "type", None) == "text":
                out["raw_text"] = block.text[:2000]
                break
    else:
        out.update(parsed.model_dump())
    return out


# ----------------------- Main --------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"))
    ap.add_argument("--submissions", nargs="*", help="Subset of submission labels to judge.")
    ap.add_argument("--limit", type=int, default=20,
                    help="Max patches to judge (random sample, seed=0).")
    ap.add_argument("--per-submission", type=int, default=None,
                    help="Take N patches from each submission (balanced; overrides --limit).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/judge_out.jsonl")
    ap.add_argument("--resume", action="store_true",
                    help="Skip jobs whose (instance_id, submission) already in out file.")
    ap.add_argument("--all-patches", action="store_true",
                    help="Include non-resolved patches too (default: only resolved).")
    ap.add_argument("--workers", type=int, default=6,
                    help="Concurrent judge calls (default 6).")
    args = ap.parse_args()

    if "ANTHROPIC_API_KEY" not in os.environ:
        print("ERROR: ANTHROPIC_API_KEY not set in environment.", file=sys.stderr)
        sys.exit(2)
    import anthropic
    # Use a high retry count + longer base timeout — the SDK already does
    # exponential backoff on 429/5xx. We're rate-limit-bound on Sonnet at
    # standard tier, so default to 8 retries.
    client = anthropic.Anthropic(max_retries=8, timeout=120.0)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str]] = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                rec = json.loads(line)
                # Only count SUCCESSFUL records as done; errored ones get retried.
                if "error" not in rec and rec.get("defensive_overcoding") is not None:
                    done.add((rec["instance_id"], rec["submission"]))
            except Exception:
                pass
        print(f"Resuming with {len(done)} successful jobs already done; "
              f"errored records will be retried.", file=sys.stderr)

    jobs = load_jobs(args.submissions, args.limit, args.seed,
                     resolved_only=not args.all_patches,
                     per_submission=args.per_submission)
    jobs = [j for j in jobs if (j["instance_id"], j["submission"]) not in done]
    print(f"Judging {len(jobs)} jobs with model={args.model} (workers={args.workers})",
          file=sys.stderr)

    system_blocks = build_system()

    # Warm the prompt cache with a single call before fanning out concurrently —
    # otherwise N workers will all miss the cache on their first call.
    if jobs and args.workers > 1:
        print("Warming cache (1 sequential call)...", file=sys.stderr)
        first = jobs.pop(0)
        try:
            rec = judge_one(client, first, args.model, system_blocks)
        except Exception as e:
            rec = {"instance_id": first["instance_id"],
                   "submission": first["submission"],
                   "error": f"{type(e).__name__}: {e}"}
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    import concurrent.futures as cf
    import threading
    write_lock = threading.Lock()
    counter = {"n": 0}
    total = len(jobs)

    def worker(job):
        try:
            rec = judge_one(client, job, args.model, system_blocks)
        except Exception as e:
            rec = {
                "instance_id": job["instance_id"],
                "submission": job["submission"],
                "error": f"{type(e).__name__}: {e}",
            }
        with write_lock:
            counter["n"] += 1
            n = counter["n"]
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            cache_pct = 0.0
            in_tok = rec.get("input_tokens", 0) or 0
            cache_read = rec.get("cache_read_tokens", 0) or 0
            cache_create = rec.get("cache_creation_tokens", 0) or 0
            denom = in_tok + cache_read + cache_create
            if denom > 0:
                cache_pct = 100.0 * cache_read / denom
            print(f"[{n}/{total}] {job['submission'][:34]:34s} {job['instance_id']:30s}"
                  f"  in={in_tok} cache%={cache_pct:.0f}"
                  + (f"  ERR: {rec['error'][:60]}" if "error" in rec else ""),
                  file=sys.stderr)
        return rec

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(worker, jobs))

    print(f"\nWrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
