"""Family counts, the 36 raw drops, and checkpoint-250 exposure."""
from __future__ import annotations

import hashlib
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
CKPT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    blogs = [row for row in read_jsonl(LEDGER) if row.get("source") == "blog"]
    families = defaultdict(set)
    for row in blogs:
        families[row.get("split")].add(row.get("group_id"))
    clean_urls = {row.get("url") for row in read_jsonl(CLEAN)}
    dropped = []
    for index, row in enumerate(read_jsonl(RAW), start=1):
        if row.get("url") in clean_urls:
            continue
        dropped.append({
            "raw_line": index,
            "title": row.get("title"),
            "url": row.get("url"),
            "event_promo": is_event_promo(row.get("content") or "", row.get("title") or ""),
        })
    visits = list(read_jsonl(EXP / "FROZEN_TRAINING_MANIFEST.jsonl"))
    aux = Counter((row["task"], row["stratum"]) for row in visits if row["task"] != "complete_article")
    trained = {row.get("source_document_id") for row in read_jsonl(CKPT) if row.get("source") == "blog"}
    hold = []
    for name in ("FROZEN_VALIDATION_SAMPLE.jsonl", "FROZEN_TEST_SAMPLE.jsonl"):
        for row in read_jsonl(EXP / name):
            hold.append({"file": name, "id": row["id"], "in_checkpoint_250": row["id"] in trained})
    digest = hashlib.sha256()
    split = ROOT / "experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl"
    with split.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    report = {
        "families_by_split": {key: len(value) for key, value in families.items()},
        "dropped_36": dropped,
        "auxiliary_task_stratum": {f"{task}|{stratum}": count for (task, stratum), count in aux.items()},
        "holdout_seen_by_checkpoint_250": [row for row in hold if row["in_checkpoint_250"]],
        "split_sha256": digest.hexdigest(),
    }
    (EXP / "metrics/lineage_extra.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "dropped_36"}, indent=2))
    print("dropped", len(dropped), "promo", sum(row["event_promo"] for row in dropped))
    for row in dropped:
        if not row["event_promo"]:
            print("OTHER", row["raw_line"], row["title"])


if __name__ == "__main__":
    main()
