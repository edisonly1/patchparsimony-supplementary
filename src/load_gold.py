"""Download and cache the SWE-bench Verified dataset (gold patches + issue text)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = ("https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/"
       "resolve/main/data/test-00000-of-00001.parquet")

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PARQUET = OUT_DIR / "swe_bench_verified.parquet"
PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed" / "verified_gold.parquet"


def ensure_download() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PARQUET.exists() and PARQUET.stat().st_size > 100_000:
        return PARQUET
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    PARQUET.write_bytes(r.content)
    return PARQUET


def load() -> pd.DataFrame:
    p = ensure_download()
    df = pd.read_parquet(p)
    return df


def main():
    df = load()
    print(f"loaded {len(df)} rows, columns: {list(df.columns)}")
    print("\nfirst row keys & types:")
    for col in df.columns:
        v = df.iloc[0][col]
        s = str(v)[:120].replace("\n", " ")
        print(f"  {col}: {type(v).__name__} -> {s}")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    keep = ["instance_id", "repo", "base_commit", "patch", "test_patch",
            "problem_statement", "hints_text", "version"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out.to_parquet(PROCESSED)
    print(f"\nWrote {PROCESSED} with {len(out)} rows, cols={keep}")


if __name__ == "__main__":
    main()
