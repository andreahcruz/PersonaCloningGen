"""Choose a diverse train-only set for StyleVector pairs. No validation or test text."""
from __future__ import annotations

import json
import re
from pathlib import Path

from common import EXP, PRIOR

LEDGER = Path(__file__).resolve().parents[3] / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
PANEL = Path(__file__).resolve().parents[3] / "experiments/EXP-20261120-001-style-first-panel/FROZEN_PANEL.jsonl"
REVERSE = Path(__file__).resolve().parents[3] / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
ADOBE = re.compile(r"\b(echosign|adobe)\b", re.I)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text or "")


def main() -> None:
    included = {row["id"]: row for row in read_jsonl(PRIOR / "raw/included_train.jsonl")}
    seen = set()
    pool = {"dear_saastr": [], "conventional": []}
    adobe = 0
    for row in read_jsonl(PRIOR / "FROZEN_TRAINING_MANIFEST.jsonl"):
        if row.get("task") != "complete_article":
            continue
        meta = included.get(row["source_document_id"])
        if meta is None or row["group_id"] in seen:
            continue
        if row["split"] != "train" or meta["split"] != "train":
            continue
        body = row["output"]
        if len(words(body)) < 120:
            continue
        if ADOBE.search(meta["title"]) or ADOBE.search(" ".join(words(body)[:200])):
            if adobe >= 2:
                continue
            adobe += 1
        seen.add(row["group_id"])
        pool[meta["stratum"]].append({
            "id": meta["id"],
            "group_id": meta["group_id"],
            "stratum": meta["stratum"],
            "title": meta["title"],
            "body_sha256": row["body_sha256"],
            "authentic": body,
            "adobe_capped": bool(ADOBE.search(meta["title"]) or ADOBE.search(" ".join(words(body)[:200]))),
        })
    chosen = []
    for stratum, count in (("dear_saastr", 8), ("conventional", 16)):
        rows = sorted(pool[stratum], key=lambda item: item["id"])
        step = max(1, len(rows) // count)
        picked = rows[::step][:count]
        chosen.extend(picked)
    chosen.sort(key=lambda item: item["id"])
    if len(chosen) != 24:
        raise SystemExit(f"expected 24 sources, found {len(chosen)}")
    path = EXP / "FROZEN_ACTIVATION_SOURCES.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen), encoding="utf-8")
    freeze_topics({row["group_id"] for row in included.values()})
    print(json.dumps({"sources": len(chosen), "adobe": sum(row["adobe_capped"] for row in chosen), "strata": {k: sum(r["stratum"] == k for r in chosen) for k in pool}}))


def ids_of(path: Path, key: str = "id") -> set[str]:
    return {row[key] for row in read_jsonl(path) if row.get(key)}


def freeze_topics(train_groups: set[str]) -> None:
    excluded = set()
    excluded |= ids_of(PRIOR / "FROZEN_VALIDATION_SAMPLE.jsonl")
    excluded |= ids_of(PRIOR / "FROZEN_TEST_SAMPLE.jsonl")
    excluded |= ids_of(PANEL)
    excluded |= ids_of(REVERSE)
    buckets = {"dear_saastr": [], "conventional": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if not row.get("title") or row.get("group_id") in train_groups or row.get("id") in excluded:
            continue
        kind = "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional"
        buckets[kind].append(row)
    for kind in buckets:
        buckets[kind].sort(key=lambda row: row["id"])
    topics = []
    # Evenly spaced ids, not a contiguous block. Screening and confirmation do not share rows.
    plan = (("screening", 6), ("confirmation", 12))
    remaining = {kind: list(rows) for kind, rows in buckets.items()}
    for stage, count in plan:
        chosen = []
        for kind in ("dear_saastr", "conventional"):
            rows = remaining[kind]
            if len(rows) < count:
                raise SystemExit(f"not enough {kind} validation topics for {stage}")
            picked = []
            used = set()
            for index in range(count):
                cursor = min(len(rows) - 1, int(index * len(rows) / count))
                while cursor < len(rows) and rows[cursor]["id"] in used:
                    cursor += 1
                if cursor >= len(rows):
                    raise SystemExit(f"could not spread {kind} for {stage}")
                used.add(rows[cursor]["id"])
                picked.append(rows[cursor])
            chosen.extend(picked)
            remaining[kind] = [row for row in rows if row["id"] not in used]
        chosen.sort(key=lambda row: row["id"])
        base = 20261121 if stage == "screening" else 20261221
        for index, row in enumerate(chosen):
            topics.append({
                "stage": stage,
                "prompt_id": f"{stage}:{index:02d}",
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "stratum": "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional",
                "seed": base + index,
                "instruction": "Write a blog post in the style of Jason Lemkin about: " + row["title"],
            })
    (EXP / "FROZEN_EVALUATION_TOPICS.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in topics), encoding="utf-8"
    )
    if len(topics) != 36:
        raise SystemExit(f"expected 36 topics, found {len(topics)}")


if __name__ == "__main__":
    main()
