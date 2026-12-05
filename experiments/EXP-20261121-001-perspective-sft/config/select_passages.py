"""Pick train-only argumentative passages. The answer text is copied from the article."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from common import EXP, PRIOR

CUE = re.compile(
    r"\b(should|shouldn't|should not|don't|do not|never|unless|instead|rather|"
    r"the mistake|the real reason|only if|trade-?off|what works|doesn't work|does not work|"
    r"the key is|most founders|i'd rather|i would rather)\b",
    re.I,
)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text or "")


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+", re.sub(r"\s+", " ", text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def main() -> None:
    included = {row["id"]: row for row in (json.loads(line) for line in (PRIOR / "raw/included_train.jsonl").read_text(encoding="utf-8").splitlines())}
    seen = set()
    pool = {"dear_saastr": [], "conventional": []}
    for row in (json.loads(line) for line in (PRIOR / "FROZEN_TRAINING_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines()):
        if row.get("task") != "complete_article" or row.get("split") != "train":
            continue
        meta = included.get(row["source_document_id"])
        if meta is None or meta["split"] != "train" or row["group_id"] in seen:
            continue
        body = row["output"]
        hits = []
        pieces = sentences(body)
        for index, sentence in enumerate(pieces):
            count = len(words(sentence))
            if count < 25 or count > 80 or not CUE.search(sentence):
                continue
            if sentence.lower().startswith("dear saastr"):
                continue
            hits.append((index, sentence))
        if not hits:
            continue
        seen.add(row["group_id"])
        pool[meta["stratum"]].append({
            "id": meta["id"],
            "group_id": meta["group_id"],
            "stratum": meta["stratum"],
            "title": meta["title"],
            "body_sha256": row["body_sha256"],
            "body": body,
            "hits": hits,
        })
    chosen = []
    for stratum, count in (("dear_saastr", 40), ("conventional", 40)):
        rows = sorted(pool[stratum], key=lambda item: item["id"])
        step = max(1, len(rows) // count)
        chosen.extend(rows[::step][:count])
    records = []
    for article in chosen:
        for index, sentence in article["hits"][:2]:
            records.append({
                "candidate_id": f"{article['id']}#{index}",
                "source_id": article["id"],
                "group_id": article["group_id"],
                "stratum": article["stratum"],
                "title": article["title"],
                "body_sha256": article["body_sha256"],
                "passage": sentence,
                "passage_sha256": hashlib.sha256(sentence.encode()).hexdigest(),
            })
    out = EXP / "raw" / "candidates.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    print(json.dumps({
        "articles_with_cues": {key: len(value) for key, value in pool.items()},
        "articles_used": len(chosen),
        "candidates": len(records),
        "strata": {key: sum(row["stratum"] == key for row in records) for key in pool},
    }))


if __name__ == "__main__":
    main()
