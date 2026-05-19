# PatchParsimony — Supplementary Material

Supplementary artifacts accompanying *PatchParsimony: Measuring Human
Review Burden in Plausible Coding-Agent Patches*.

## Contents

```
.
├── README.md                                 (this file)
├── LICENSE                                   (MIT)
├── requirements.txt                          (Python deps)
├── rubric.md                                 the annotation rubric
├── src/                                      pipeline source
│   ├── probe_submissions.py                  list SWE-bench submissions in S3
│   ├── download.py                           pull patch.diff + report.json from S3
│   ├── load_gold.py                          load SWE-bench Verified gold patches
│   ├── metrics.py                            unified-diff parser + deterministic metrics
│   ├── analyze.py                            per-model deterministic aggregation
│   ├── judge.py                              LLM-as-judge harness (Anthropic SDK)
│   ├── analyze_judge.py                      per-model qualitative aggregation
│   ├── annotate.py                           CLI tool for human annotation
│   ├── calibrate.py                          human–judge agreement (kappa, etc.)
│   ├── bootstrap.py                          bootstrap CIs over per-instance ratings
│   └── figures.py                            paper figures
├── data/
│   ├── calibration_sample.jsonl              50 patches sampled for calibration
│   ├── human_annotations.jsonl               50 human ratings (D1, D2, D3, justifications)
│   └── judge_ratings.jsonl                   1,200 LLM-judge ratings (100 / submission × 12)
└── results/                                  pre-computed tables and figures
    ├── pass_rate.csv                         per-submission resolve rate
    ├── burden_resolved.csv                   per-submission deterministic burden
    ├── burden_qualitative.csv                per-submission qualitative composite
    ├── burden_qualitative_bootstrap.csv      bootstrap 95% CIs over composite
    ├── calibration_summary.csv               human–judge agreement table
    ├── calibration_pairs.csv                 every matched human/judge pair (n=50)
    ├── per_instance.parquet                  5,847 per-instance deterministic rows
    └── figures/                              all PDF + PNG figures in the paper
```

## Reproducing the paper from scratch

All steps assume a Python 3.10+ environment.

```bash
pip install -r requirements.txt
```

### 1. Deterministic pipeline

Download patches and gold labels (no API key required):

```bash
python src/probe_submissions.py
python src/download.py            # ~10 minutes, ~50 MB; writes data/raw/submissions/
python src/load_gold.py            # downloads SWE-bench Verified parquet from HuggingFace
python src/analyze.py              # writes results/pass_rate.csv, burden_resolved.csv, per_instance.parquet
python src/figures.py              # regenerates all figures
```

### 2. LLM-as-judge pipeline (requires Anthropic API key)

```bash
export ANTHROPIC_API_KEY=...
python -m src.judge --per-submission 100 --workers 3 --out results/judge_out.jsonl
python -m src.analyze_judge        # writes burden_qualitative.csv
python -m src.bootstrap            # writes burden_qualitative_bootstrap.csv
```

Approximate cost: USD ~10 with `claude-sonnet-4-6` at 1,200 calls and the
default rubric prefix. The rubric (~1,500 tokens) is prompt-cached, so
sustained cache hit rate is ~70%.

### 3. Calibration

The 50-patch calibration sample is included
(`data/calibration_sample.jsonl`). To reproduce or extend the human
annotations:

```bash
python -m src.annotate             # interactive CLI; resumes from data/human_annotations.jsonl
python -m src.calibrate            # writes results/calibration_summary.csv and calibration_pairs.csv
```

## Reusing the metric suite on a new submission

To score a new SWE-bench Verified submission against the deterministic
metrics, drop its `logs/<instance_id>/{patch.diff,report.json}` tree
into `data/raw/submissions/<submission_name>/`, then re-run
`src/analyze.py`. For qualitative scoring, append the submission's
folder name to the list in `src/judge.py` and re-run with `--resume`.

## Patch artifacts (not included)

The 5,847 underlying agent patches and their evaluation reports are
not redistributed here. They are publicly available from the
SWE-bench Verified submissions S3 bucket
`s3://swe-bench-submissions/verified/` via unsigned HTTPS access; the
download script (`src/download.py`) retrieves them automatically.

## Data file schemas

### `data/human_annotations.jsonl` and `data/judge_ratings.jsonl`

One JSON object per line:

```json
{
  "instance_id": "django__django-15863",
  "submission": "AutoCodeRover v2.0 (sonnet-3.5)",
  "repo": "django/django",
  "defensive_overcoding": 1,
  "issue_scope_creep": 0,
  "solution_locality": 0,
  "justification_d1": "...",
  "justification_d2": "...",
  "justification_d3": "...",
  "unreviewable": false
}
```

Judge records additionally include `model_judge`, `input_tokens`,
`output_tokens`, `cache_read_tokens`, `cache_creation_tokens`, and
`duration_s`.

### `results/per_instance.parquet`

5,847 rows. Columns include `submission`, `instance_id`, `repo`,
`resolved`, `applied`, `agent_added`, `agent_deleted`,
`agent_total_changed`, `agent_non_test_changed`, `agent_n_files`,
`agent_n_non_test_files`, `agent_n_test_files`, `agent_hunks`,
`agent_max_file_changed`, `gold_*`, `bloat_changed`, `bloat_files`,
`log_bloat_changed`.

## License

MIT (see `LICENSE`).
