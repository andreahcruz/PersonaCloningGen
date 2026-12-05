"""Freeze 24 development and 48 confirmation topics, plus their notes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / "config"))
from freeze import (  # noqa: E402
    CLEAN,
    LEDGER,
    TEST,
    grams,
    read_jsonl,
    words,
)

TRAIN = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"
OLD_VAL = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
PRIOR = ROOT / "experiments/EXP-20261119-001-adapter-retrieval-crossover"
CHROMA = ROOT / "host_finetune/output/chroma_lemkin_train_only"


def main() -> None:
    blocked = {row["id"] for row in read_jsonl(TEST)}
    blocked |= {row["id"] for row in read_jsonl(OLD_VAL)}
    for name in ("FROZEN_SCREENING_TOPICS.jsonl", "FROZEN_CONFIRMATION_TOPICS.jsonl"):
        blocked |= {row["id"] for row in read_jsonl(PRIOR / name)}
    train_groups = {row["group_id"] for row in read_jsonl(TRAIN)}
    train_groups |= {row["group_id"] for row in read_jsonl(EXP / "FROZEN_TRAINING_VISITS.jsonl")}
    ledger = [row for row in read_jsonl(LEDGER) if row.get("source") == "blog"]
    cleaned = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                cleaned[index] = json.loads(line)
    pool = []
    for row in ledger:
        if row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if row["id"] in blocked or row.get("group_id") in train_groups or not row.get("source_line"):
            continue
        article = cleaned[int(row["source_line"])]
        title = article.get("title") or ""
        pool.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "title": title,
            "source_line": int(row["source_line"]),
            "stratum": "dear_saastr" if title.lower().startswith("dear saastr") else "conventional",
            "body": article.get("content") or "",
        })
    used = set()

    def take(stratum: str, count: int, salt: str) -> list[dict]:
        rows = [row for row in pool if row["stratum"] == stratum and row["group_id"] not in used]
        rows.sort(key=lambda row: hashlib.sha256(f"{salt}|{row['id']}".encode()).hexdigest())
        chosen = []
        seen = set()
        for row in rows:
            key = tuple(words(row["title"])[:8])
            if key in seen:
                continue
            chosen.append(row)
            used.add(row["group_id"])
            seen.add(key)
            if len(chosen) == count:
                break
        return chosen

    dev = take("dear_saastr", 12, "dev-v1") + take("conventional", 12, "dev-v1")
    confirm = take("dear_saastr", 24, "confirm-v1") + take("conventional", 24, "confirm-v1")
    if len(dev) != 24 or len(confirm) != 48:
        raise SystemExit(f"short eval pool dev={len(dev)} confirm={len(confirm)}")
    topics = []
    for prefix, rows, seed0 in (("dev", dev, 13000), ("confirm", confirm, 14000)):
        for index, row in enumerate(rows):
            topics.append({
                "prompt_id": f"{prefix}_{index:02d}",
                "stage": prefix,
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "stratum": row["stratum"],
                "source_line": row["source_line"],
                "seed": seed0 + index,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.15,
                "max_new_tokens": 2008,
            })
    from host_finetune.canonical_embeddings import embed_texts
    from host_finetune.train_only_index import query_excerpts
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA))
    collection = client.get_collection("lemkin_train_only")
    by_id = {row["id"]: row for row in dev + confirm}
    notes = []
    vectors = embed_texts([row["title"] for row in topics], cpu=True)
    for topic, vector in zip(topics, vectors):
        body = by_id[topic["id"]]["body"]
        hits = query_excerpts(collection, vector, k=12, where={"medium": "blog"})
        kept = []
        for hit in hits:
            text = hit.get("text") or ""
            group = str(hit.get("group_id") or "")
            doc_id = str(hit.get("id") or "")
            if doc_id == topic["id"] or group == topic["group_id"]:
                continue
            if grams(text, 8) & grams(body, 8):
                continue
            kept.append({
                "source_id": doc_id,
                "group_id": group,
                "distance": hit.get("distance"),
                "words": len(words(text)),
                "text": text[:1200],
            })
            if len(kept) == 4:
                break
        notes.append({"prompt_id": topic["prompt_id"], "id": topic["id"], "hits": kept})
        print(topic["prompt_id"], len(kept), flush=True)
    (EXP / "FROZEN_EVALUATION_TOPICS.jsonl").write_text("".join(json.dumps({k: v for k, v in row.items()}) + "\n" for row in topics), encoding="utf-8")
    (EXP / "FROZEN_EVAL_NOTES.jsonl").write_text("".join(json.dumps(row) + "\n" for row in notes), encoding="utf-8")
    print("topics", len(topics), "notes", sum(len(row["hits"]) for row in notes))


if __name__ == "__main__":
    main()
