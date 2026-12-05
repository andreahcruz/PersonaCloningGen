"""Test whether a retrieved train-only excerpt is compatible with an authentic target.

A pair is kept only when the excerpt is a different family and does not introduce
a dollar amount the target does not already contain. This does not rebuild the index.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
CHROMA_DIR = ROOT / "host_finetune/output/chroma_lemkin_train_only"
COLLECTION = "lemkin_train_only"
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|[mbk]))?", re.I)
WORD = re.compile(r"[A-Za-z0-9']+")
STOP = {"the", "and", "that", "this", "with", "from", "your", "you", "for", "are", "was", "have"}


def amounts(text: str) -> set[str]:
    return {" ".join(match.group(0).casefold().split()) for match in AMOUNT.finditer(text or "")}


def content_grams(text: str) -> set[str]:
    words = [item for item in WORD.findall((text or "").casefold()) if item not in STOP]
    return {" ".join(words[index:index + 4]) for index in range(max(0, len(words) - 3))}


def main() -> None:
    import chromadb
    from chromadb.config import Settings

    from host_finetune.rebuild_chroma import _embed_batch
    from host_finetune.train_only_index import assert_collection_allowed, query_excerpts

    assert_collection_allowed(COLLECTION)
    posts = []
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "persona" and row.get("medium") in {"blog", "linkedin"}:
            posts.append(row)
    # All eligible joint blog and LinkedIn persona rows. X posts are too short for this evidence test.
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION)
    queries = []
    for row in posts:
        instruction = row["messages"][0]["content"]
        topic = instruction.split("about:", 1)[-1].strip() if "about:" in instruction else instruction[:180]
        queries.append(topic[:240])
    vectors = []
    for start in range(0, len(queries), 16):
        vectors.extend(_embed_batch(queries[start:start + 16], "http://localhost:11434", "nomic-embed-text", cpu=True))
        print(f"embedded {min(start + 16, len(queries))}/{len(queries)}", flush=True)
    kept_rows = []
    reasons = Counter()
    examples = []
    for row, vector in zip(posts, vectors):
        target = row.get("output") or ""
        target_amounts = amounts(target)
        target_grams = content_grams(target)
        compatible = None
        for hit in query_excerpts(collection, vector, 8):
            if str(hit.get("group_id") or "") == str(row.get("group_id") or ""):
                reasons["same_family"] += 1
                continue
            excerpt = hit.get("text") or ""
            extra = amounts(excerpt) - target_amounts
            if extra:
                reasons["excerpt_amount_not_in_target"] += 1
                continue
            overlap = content_grams(excerpt) & target_grams
            if len(overlap) < 1:
                reasons["no_shared_content_span"] += 1
                continue
            compatible = hit
            break
        if compatible is None:
            reasons["no_compatible_hit"] += 1
            continue
        excerpt = " ".join((compatible.get("text") or "").split())[:700]
        kept_rows.append({
            "id": f"dense-{row.get('source_document_id')}",
            "kind": "dense",
            "medium": row["medium"],
            "task": row.get("task"),
            "group_id": row.get("group_id"),
            "source_document_id": row.get("source_document_id"),
            "context_origin": "independent_dense_retrieval",
            "hit_id": compatible.get("id"),
            "hit_group_id": compatible.get("group_id"),
            "messages": [
                {"role": "system", "content": "Train-only retrieved note from a different post. Use it only where it agrees with the requested post. Provenance: lemkin_train_only, not target-derived."},
                {"role": "user", "content": row["messages"][0]["content"] + "\n\nRetrieved note:\n" + excerpt},
            ],
            "output": row.get("output"),
            "target_origin": "authentic",
        })
        if len(examples) < 5:
            examples.append({
                "source_document_id": row.get("source_document_id"),
                "medium": row["medium"],
                "hit_id": compatible.get("id"),
                "hit_group": compatible.get("group_id"),
                "distance": compatible.get("distance"),
            })
    report = {
        "queried": len(posts),
        "compatible_pairs": len(kept_rows),
        "reasons": dict(reasons),
        "examples": examples,
        "collection": COLLECTION,
        "collection_count": collection.count(),
        "rule": "different family, no excerpt dollar amount absent from the target, and one shared 4-word content span",
    }
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/dense_pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_rows), encoding="utf-8")
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/dense_feasibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
