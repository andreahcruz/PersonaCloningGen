"""Reconcile cleaned blogs with the EXP-007 ledger. Does not train."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
VISITS = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def roundup(row: dict) -> bool:
    if row.get("id") in KNOWN:
        return True
    title = (row.get("title") or "").lower()
    return "session" in title and ("top 10" in title or "most popular" in title)


def main() -> None:
    cleaned = list(rows(CLEAN))
    ledger = [row for row in rows(LEDGER) if row.get("source") == "blog"]
    by_id = {row["id"]: row for row in ledger}
    missing = [row for row in cleaned if f"blog:{row.get('source_line', row.get('line', ''))}" not in by_id and row.get("id") not in by_id]
    # Ledger ids are blog:{source_line} in the admitted file. Match on id when present.
    cleaned_ids = []
    unmatched = []
    for index, row in enumerate(cleaned, start=1):
        candidates = [row.get("id"), f"blog:{row.get('source_line')}", f"blog:{index}", f"blog:{index - 1}"]
        found = next((item for item in candidates if item in by_id), None)
        if found:
            cleaned_ids.append(found)
        else:
            unmatched.append(index)
    reasons = Counter()
    eligible = []
    excluded = []
    for row in ledger:
        why = list(row.get("reasons") or [])
        if roundup(row):
            why.append("session_roundup")
        if why:
            reasons[tuple(sorted(why))] += 1
            excluded.append({"id": row["id"], "split": row.get("split"), "reasons": why, "tokens": row.get("tokens"), "title": row.get("title")})
        else:
            eligible.append(row)
    seen = {row["source_document_id"] for row in rows(VISITS) if row.get("source") == "blog" and row.get("task") == "complete_article"}
    over = [row["id"] for row in eligible if (row.get("tokens") or 0) > 16384]
    payload = {
        "cleaned_records": len(cleaned),
        "ledger_blogs": len(ledger),
        "cleaned_matched_to_ledger": len(cleaned_ids),
        "cleaned_unmatched_indexes": unmatched[:20],
        "cleaned_unmatched": len(unmatched),
        "eligible_before_length": len(eligible),
        "eligible_over_16384_chat_tokens": over,
        "excluded": len(excluded),
        "exclusion_reasons": {str(key): value for key, value in reasons.most_common()},
        "eligible_by_split": dict(Counter(row.get("split") for row in eligible)),
        "checkpoint_250_complete_blog_ids": len(seen),
        "eligible_not_in_checkpoint_250_complete_visits": sum(row["id"] not in seen for row in eligible),
        "unique_families": len({row.get("group_id") for row in eligible}),
        "duplicate_eligible_ids": len(eligible) - len({row["id"] for row in eligible}),
    }
    EXP.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    EXP.joinpath("raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/audit_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (EXP / "raw/excluded_blogs.jsonl").open("w", encoding="utf-8") as handle:
        for row in excluded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({key: payload[key] for key in payload if key != "exclusion_reasons"}, indent=2))
    print("top reasons")
    for key, value in list(reasons.most_common(12)):
        print(value, key)


if __name__ == "__main__":
    main()
