"""Reconcile blog ownership before any training file is written."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_jobs.corpus_footer_scrub import is_event_promo  # noqa: E402

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
RAW = ROOT / "data/jasonlemkin_blog.jsonl"
RECOVERED = ROOT / "experiments/EXP-20261117-007-prompt-overlap-audit/RECOVERABLE_BLOGS.jsonl"
SPLIT = ROOT / "experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl"
RELABEL = ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    raw = list(read_jsonl(RAW))
    clean = list(read_jsonl(CLEAN))
    clean_urls = {row.get("url") for row in clean}
    dropped = [row for row in raw if row.get("url") not in clean_urls]
    promo = [row for row in dropped if is_event_promo(row.get("content") or "", row.get("title") or "")]
    blogs = [row for row in read_jsonl(LEDGER) if row.get("source") == "blog"]
    by_split = Counter(row.get("split") for row in blogs)
    admitted = [row for row in blogs if row.get("disposition") == "admitted"]
    recovered = list(read_jsonl(RECOVERED))
    recovered_split = Counter(row["historical_split"] for row in recovered)
    families = defaultdict(set)
    for row in blogs:
        if row.get("group_id"):
            families[row["group_id"]].add(row.get("split"))
    mixed = {key: sorted(value) for key, value in families.items() if len(value - {"unresolved"}) > 1}
    split_lines = Counter()
    split_roles = Counter()
    for row in read_jsonl(SPLIT):
        if row.get("source_file") == "jasonlemkin_blog.jsonl" or row.get("source_platform") == "blog":
            split_lines[row.get("split")] += 1
    relabel_blog_lines = set()
    relabel_splits = Counter()
    for row in read_jsonl(RELABEL):
        if row.get("source_file") == "jasonlemkin_blog.jsonl":
            relabel_blog_lines.add(row.get("source_line"))
            relabel_splits[row.get("split")] += 1
    roundups = [row["id"] for row in blogs if row["id"] in KNOWN or ("session" in (row.get("title") or "").lower() and ("top 10" in (row.get("title") or "").lower() or "most popular" in (row.get("title") or "").lower()))]
    summary = {
        "raw_blogs": len(raw),
        "cleaned_blogs": len(clean),
        "raw_not_in_cleaned": len(dropped),
        "dropped_event_promo": len(promo),
        "dropped_other": len(dropped) - len(promo),
        "ledger_blogs": len(blogs),
        "ledger_by_split": dict(by_split),
        "admitted_by_split": dict(Counter(row.get("split") for row in admitted)),
        "recoverable_rows": len(recovered),
        "recoverable_by_split": dict(recovered_split),
        "recoverable_split_sum": sum(recovered_split.values()),
        "mixed_split_families": len(mixed),
        "roundup_ids": roundups,
        "october008_blog_assignment_rows": dict(split_lines),
        "relabel_unique_blog_lines": len(relabel_blog_lines),
        "relabel_blog_rows": dict(relabel_splits),
    }
    EXP.joinpath("metrics").mkdir(exist_ok=True)
    (EXP / "metrics/lineage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
