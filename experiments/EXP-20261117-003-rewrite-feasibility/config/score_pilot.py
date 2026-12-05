"""Score the final rewrite for each of the 20 frozen passages."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OLD_PASSAGES = EXP.parents[0] / "EXP-20261117-002-contrastive-style" / "raw" / "passages.jsonl"
OLD_PAIRS = EXP.parents[0] / "EXP-20261117-002-contrastive-style" / "CONTRASTIVE_PAIR_CANDIDATES.jsonl"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_v2 import assess

MARKERS = {
    "However": r"\bHowever\b",
    "Additionally": r"\bAdditionally\b",
    "It is": r"(?:^|\n)\s*It is\b",
    "emdash": "—",
    "ellipsis": "…",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    passages = {row["pair_id"]: row for row in read_jsonl(OLD_PASSAGES)}
    old_pairs = {row["pair_id"]: row for row in read_jsonl(OLD_PAIRS)}
    strata = {row["pair_id"]: row["stratum"] for row in json.loads((EXP / "config/pilot_ids.json").read_text(encoding="utf-8"))["passages"]}
    latest = {}
    for row in read_jsonl(EXP / "raw/pilot_attempts.jsonl"):
        current = latest.get(row["pair_id"])
        if current is None or row["attempt"] > current["attempt"]:
            latest[row["pair_id"]] = row
    if len(latest) != 20:
        raise SystemExit(f"expected 20 rewrites, found {len(latest)}")
    rows = []
    for pair_id, rewrite in latest.items():
        source = passages[pair_id]
        result = assess(source["text"], rewrite["rewrite"])
        old = assess(source["text"], old_pairs[pair_id]["rewrite_text"])
        rows.append({
            "pair_id": pair_id,
            "medium": source["medium"],
            "partition": source["partition"],
            "stratum": strata[pair_id],
            "group_id": source["group_id"],
            "authentic_text": source["text"],
            "rewrite_text": rewrite["rewrite"],
            "attempt": rewrite["attempt"],
            "model": rewrite["model"],
            "seed": rewrite["seed"],
            "seconds": rewrite["seconds"],
            "new_label": result["label"],
            "hard": result["hard"],
            "warnings": result["warnings"],
            "word_ratio": result["word_ratio"],
            "shared_run": result["shared_run"],
            "old_rewrite_label": old["label"],
            "old_shared_run": old["shared_run"],
            "old_connectives": old["introduced_connectives"],
            "new_connectives": result["introduced_connectives"],
        })
    rows.sort(key=lambda row: row["pair_id"])
    (EXP / "REWRITE_PILOT_20.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    def marker_count(field: str, pattern: str) -> int:
        compiled = re.compile(pattern)
        return sum(bool(compiled.search(row[field])) for row in rows)
    summary = {
        "labels": dict(Counter(row["new_label"] for row in rows)),
        "by_medium": {medium: dict(Counter(row["new_label"] for row in rows if row["medium"] == medium)) for medium in ("blog", "linkedin", "x")},
        "hard": dict(Counter(reason for row in rows for reason in row["hard"])),
        "corrections": sum(row["attempt"] == 2 for row in rows),
        "however": {"authentic": marker_count("authentic_text", MARKERS["However"]), "new": marker_count("rewrite_text", MARKERS["However"])},
        "additionally": {"authentic": marker_count("authentic_text", MARKERS["Additionally"]), "new": marker_count("rewrite_text", MARKERS["Additionally"])},
        "it_is": {"authentic": marker_count("authentic_text", MARKERS["It is"]), "new": marker_count("rewrite_text", MARKERS["It is"])},
        "mean_shared_run": round(sum(row["shared_run"] for row in rows) / len(rows), 2),
        "old_mean_shared_run": round(sum(row["old_shared_run"] for row in rows) / len(rows), 2),
        "shared_run_over_10": sum(row["shared_run"] > 10 for row in rows),
        "old_shared_run_over_10": sum(row["old_shared_run"] > 10 for row in rows),
    }
    (EXP / "metrics/pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
