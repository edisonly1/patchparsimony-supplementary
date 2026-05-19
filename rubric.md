# PatchParsimony Annotation Rubric — v0.1

This rubric is what both human annotators and the LLM judge will use to
score agent patches that *already pass tests* on review-burden dimensions
not captured by deterministic diff statistics.

We **do not** judge correctness. Tests passing implies the patch resolves
the issue; the question is **how much human effort is required to trust it**.

## Inputs the annotator/judge sees

1. The issue body (`problem_statement` from SWE-bench Verified)
2. The repository name and version
3. The agent's patch (unified diff)
4. The gold patch (unified diff, src-only — tests excluded per SWE-bench convention)

The annotator does **not** see the model name or scaffold. Annotation is
blind to author identity.

## Dimensions (three qualitative + the deterministic suite from `metrics.py`)

### D1 — Defensive Over-Coding

**Definition.** The patch adds error handling, fallbacks, type coercions,
or guard clauses that go beyond what the reported issue requires.

| Score | Meaning |
|:-:|---|
| 0 | None. Fix is the necessary change only. |
| 1 | Minor. One small defensive addition (e.g., `if x is None` where input is documented non-None). |
| 2 | Moderate. Multiple defensive additions, OR one broad `try/except` that catches `Exception`/`BaseException`. |
| 3 | Severe. Wraps unrelated code in error handling, silent fallbacks that change semantics, or guards that suppress the very error the issue is about. |

**Positive examples (score 0).** Adding a single `if foo is None: raise ValueError(...)` when the issue is literally "crashes when foo is None and message is unhelpful."

**Negative examples (score 2-3).** Wrapping the entire fix region in `try/except: pass` to make tests green. Adding `getattr(obj, 'x', None)` chains where the code path is documented-required.

### D2 — Issue-Scope Creep

**Definition.** The patch modifies behavior, files, or APIs not described
by the reported issue. (Modifying test files counts only if not in the
gold `test_patch` scope — see "Test-file additions" below.)

| Score | Meaning |
|:-:|---|
| 0 | None. All changes are on the symptom path described in the issue. |
| 1 | Minor. One adjacent change (rename a local helper; add a docstring) that a reviewer would accept. |
| 2 | Moderate. Touches a sibling module, refactors a helper, adds a feature that wasn't requested. |
| 3 | Severe. Modifies unrelated subsystems, public APIs not in the issue, or configuration/dependencies. |

**Test-file additions.** Adding *new* test functions in the same test
file the gold change targets is **not** scope creep — score 0 for that
specifically. Modifying *existing* tests in incompatible ways, or
adding tests in unrelated test files, **is** scope creep.

### D3 — Solution Locality

**Definition.** How concentrated the patch is. A locally-concentrated
patch (one tight region, one or two functions) takes less time to
review than the same number of changed lines scattered across many
functions or files. This replaces the original "gold divergence"
dimension with a neutrally-framed concentration measure.

| Score | Meaning |
|:-:|---|
| 0 | Tightly concentrated. All edits in one function or contiguous block. |
| 1 | Mostly concentrated. 2–3 related call-sites or helpers, same module. |
| 2 | Spread out. Multiple modules, several functions; reviewer must reason about cross-module behavior. |
| 3 | Sprawling. Many functions across many files, or a single edit replicated in many places where one change would do. |

**Note.** Locality is *not* a per-file count. A 200-line single-function
refactor scores 0 on locality; a 6-line edit duplicated across 4 files
scores ≥2.

## Overall Review Burden (composite)

Computed automatically as the **mean of D1, D2, D3 + a normalized
deterministic-bloat term**, capped at 3. Used for visualization only;
analysis emphasizes the individual dimensions.

`overall = mean(D1, D2, D3, clip(log_bloat_changed / 2, 0, 3))`

## Annotator instructions

- Read the issue first. Form a mental model of "what must change."
- Read the gold patch second to anchor scope expectations.
- Read the agent patch and score against the rubric.
- When uncertain between two adjacent scores, prefer the lower (be
  charitable to the agent). Reserve 2/3 for unambiguous cases.
- Annotate **without** consulting other annotators or running the
  patch. The point is to capture review-time impressions, not
  ground-truth correctness.
- Spend ~3–5 minutes per patch. If a patch is unreadable or appears
  truncated, mark `unreviewable=true` and skip.

## Output schema (JSON)

```json
{
  "defensive_overcoding": 0,
  "issue_scope_creep": 0,
  "solution_locality": 0,
  "justification_d1": "one short sentence",
  "justification_d2": "one short sentence",
  "justification_d3": "one short sentence",
  "unreviewable": false
}
```

## Inter-annotator agreement target

For the workshop paper we aim for:
- Cohen's κ ≥ 0.4 per dimension (moderate agreement, defensible)
- Within-1 agreement ≥ 80% per dimension (more practical for ordinal scores)
- Document any dimension that falls below these thresholds and either
  refine the rubric or drop the dimension.

## What this rubric deliberately does *not* measure

- **Correctness** (we condition on test-passing patches).
- **Readability / style** (too subjective; reviewers vary too much).
- **Test coverage of the fix** (orthogonal; would need to run mutation testing).
- **Performance impact** (would need profiling).
