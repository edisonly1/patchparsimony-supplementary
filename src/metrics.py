"""Deterministic metrics over unified diffs.

For each patch we extract:
  - added, deleted, total_changed
  - hunks
  - files (any), non_test_files, test_files
  - max_lines_in_a_file (concentration)

A test file is identified by path heuristics: contains '/tests/' or '/test/',
basename starts with 'test_' or ends with '_test.py'/'_tests.py'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

DIFF_HEADER_RE = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+?)$")
HUNK_RE = re.compile(r"^@@ ")
TEST_DIR_RE = re.compile(r"(^|/)(tests?|testing)(/|$)")


def is_test_path(path: str) -> bool:
    if not path:
        return True  # treat unknown as test-ish to be safe (rare)
    p = path.lower()
    base = p.rsplit("/", 1)[-1]
    if TEST_DIR_RE.search(p):
        return True
    if base.startswith("test_"):
        return True
    if base.endswith("_test.py") or base.endswith("_tests.py"):
        return True
    if base == "conftest.py":
        return True
    return False


@dataclass
class DiffStats:
    files: list[str]
    added: int
    deleted: int
    hunks: int
    per_file_added: dict[str, int]
    per_file_deleted: dict[str, int]

    @property
    def total_changed(self) -> int:
        return self.added + self.deleted

    @property
    def n_files(self) -> int:
        return len(self.files)

    @property
    def n_test_files(self) -> int:
        return sum(1 for f in self.files if is_test_path(f))

    @property
    def n_non_test_files(self) -> int:
        return self.n_files - self.n_test_files

    @property
    def non_test_added(self) -> int:
        return sum(v for f, v in self.per_file_added.items() if not is_test_path(f))

    @property
    def non_test_deleted(self) -> int:
        return sum(v for f, v in self.per_file_deleted.items() if not is_test_path(f))

    @property
    def non_test_changed(self) -> int:
        return self.non_test_added + self.non_test_deleted

    @property
    def max_file_changed(self) -> int:
        if not self.files:
            return 0
        return max(self.per_file_added.get(f, 0) + self.per_file_deleted.get(f, 0)
                   for f in self.files)

    def summary(self) -> dict:
        return {
            "files": list(self.files),
            "n_files": self.n_files,
            "n_test_files": self.n_test_files,
            "n_non_test_files": self.n_non_test_files,
            "added": self.added,
            "deleted": self.deleted,
            "total_changed": self.total_changed,
            "non_test_added": self.non_test_added,
            "non_test_deleted": self.non_test_deleted,
            "non_test_changed": self.non_test_changed,
            "hunks": self.hunks,
            "max_file_changed": self.max_file_changed,
            "per_file_added": dict(self.per_file_added),
            "per_file_deleted": dict(self.per_file_deleted),
        }


def parse_diff(diff_text: str) -> DiffStats:
    """Parse a unified diff and return per-file stats.

    Tolerant to:
      - missing 'diff --git' headers (uses '--- a/x' / '+++ b/x' fallback)
      - missing newlines
      - 'no newline' markers
    """
    files: list[str] = []
    per_file_added: dict[str, int] = {}
    per_file_deleted: dict[str, int] = {}
    added = deleted = hunks = 0
    cur: str | None = None
    pending_minus_path: str | None = None  # tracked from '--- a/...' line

    if not diff_text:
        return DiffStats([], 0, 0, 0, {}, {})

    lines = diff_text.splitlines()
    for line in lines:
        if line.startswith("diff --git "):
            m = DIFF_HEADER_RE.match(line)
            if m:
                # prefer b/ side (post-image path)
                cur = m.group("b")
                if cur == "/dev/null":
                    cur = m.group("a")
                if cur not in per_file_added:
                    per_file_added[cur] = 0
                    per_file_deleted[cur] = 0
                    files.append(cur)
                pending_minus_path = None
            continue
        if line.startswith("--- "):
            # capture for cases without 'diff --git' header
            p = line[4:].strip()
            if p.startswith("a/"):
                p = p[2:]
            pending_minus_path = None if p == "/dev/null" else p
            continue
        if line.startswith("+++ "):
            p = line[4:].strip()
            if p.startswith("b/"):
                p = p[2:]
            if p == "/dev/null":
                p = pending_minus_path or cur or "<unknown>"
            cur = p
            if cur not in per_file_added:
                per_file_added[cur] = 0
                per_file_deleted[cur] = 0
                files.append(cur)
            pending_minus_path = None
            continue
        if HUNK_RE.match(line):
            hunks += 1
            continue
        # only count +/- inside a file context; ignore patch-level metadata
        if cur is None:
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
            per_file_added[cur] = per_file_added.get(cur, 0) + 1
        elif line.startswith("-"):
            deleted += 1
            per_file_deleted[cur] = per_file_deleted.get(cur, 0) + 1
    return DiffStats(files, added, deleted, hunks, per_file_added, per_file_deleted)


if __name__ == "__main__":
    # Quick self-test on the first agentless patch we downloaded.
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "data" / "raw" / "submissions" / \
        "20241202_agentless-1.5_claude-3.5-sonnet-20241022" / "logs" / \
        "astropy__astropy-12907" / "patch.diff"
    text = p.read_text()
    s = parse_diff(text)
    print("PATCH:")
    print(text)
    print()
    print("STATS:", s.summary())
