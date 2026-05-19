"""Download patch.diff and report.json for each instance in selected submissions.

S3 layout (public, unsigned access via HTTPS):
  s3://swe-bench-submissions/<split>/<submission>/logs/<instance_id>/{patch.diff,report.json,...}

We use the S3 REST list-objects API (XML) with HTTP GET and download files via
requests; no AWS credentials required.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

SPLIT = "verified"
BUCKET = "swe-bench-submissions"
S3_BASE = f"https://{BUCKET}.s3.amazonaws.com"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "submissions"
SUBMISSIONS = [
    # Pilot set (Phase 1)
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
    "20241022_tools_claude-3-5-sonnet-updated",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022",
    "20250224_tools_claude-3-7-sonnet",
    # Phase-2 expansion: diversify backbones + scaffolds
    "20250503_patchpilot-v1.1-o4-mini",
    "20250214_agentless_lite_o3_mini",
    "20240728_sweagent_gpt4o",
    "20241108_devlo",
    "20241125_marscode-agent-dev",
    "20241016_composio_swekit",
    "20250206_agentscope",
]
WANTED_BASENAMES = {"patch.diff", "report.json"}
MAX_WORKERS = 32


def list_keys(prefix: str) -> list[str]:
    keys: list[str] = []
    token = ""
    while True:
        params = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token
        r = requests.get(S3_BASE, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        for c in root.findall("s3:Contents", NS):
            k = c.findtext("s3:Key", default="", namespaces=NS)
            if k:
                keys.append(k)
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=NS) == "true"
        if not truncated:
            break
        token = root.findtext("s3:NextContinuationToken", default="", namespaces=NS)
        if not token:
            break
    return keys


def download_one(key: str, dest: Path) -> tuple[str, bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return (key, True, "cached")
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE}/{key}"
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return (key, True, "ok")
    except Exception as e:
        return (key, False, f"err: {e}")


def process_submission(sub: str) -> dict:
    print(f"[{sub}] listing...", flush=True)
    prefix = f"{SPLIT}/{sub}/logs/"
    keys = list_keys(prefix)
    wanted = [k for k in keys if k.rsplit("/", 1)[-1] in WANTED_BASENAMES]
    print(f"[{sub}] {len(keys)} total keys, {len(wanted)} wanted", flush=True)

    tasks: list[tuple[str, Path]] = []
    for k in wanted:
        rel = k[len(f"{SPLIT}/"):]  # strip leading split/
        dest = DATA_DIR / rel
        tasks.append((k, dest))

    n_ok = n_cached = n_err = 0
    errs: list[str] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_one, k, dest) for k, dest in tasks]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            key, ok, info = fut.result()
            if not ok:
                n_err += 1
                errs.append(f"{key}: {info}")
            elif info == "cached":
                n_cached += 1
            else:
                n_ok += 1
            if i % 200 == 0:
                print(f"[{sub}] {i}/{len(tasks)} downloaded", flush=True)
    dt = time.time() - t0
    print(f"[{sub}] done in {dt:.1f}s: ok={n_ok} cached={n_cached} err={n_err}", flush=True)
    if errs[:3]:
        for e in errs[:3]:
            print("  err:", e, file=sys.stderr)
    return {"submission": sub, "keys": len(keys), "wanted": len(wanted),
            "downloaded": n_ok, "cached": n_cached, "errors": n_err,
            "duration_s": dt}


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for sub in SUBMISSIONS:
        summary.append(process_submission(sub))
    out = DATA_DIR.parent / "download_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("\nSummary written to", out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
