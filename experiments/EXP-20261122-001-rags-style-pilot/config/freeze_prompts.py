"""Freeze BM25 and centroid-style prompts before generation."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PANEL = ROOT / "experiments/EXP-20261121-007-length-coherence/FROZEN_DIAGNOSTIC_PANEL.jsonl"
INDEX = EXP / "raw" / "style_index.json"
OUT = EXP / "FROZEN_PROMPTS.jsonl"
WORD = re.compile(r"[A-Za-z']+")


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def main() -> None:
    panel = [json.loads(line) for line in PANEL.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    docs = index["records"]
    doc_tokens = [tokens(row["opening"]) for row in docs]
    df = Counter()
    for row in doc_tokens:
        df.update(set(row))
    n = len(docs)
    avg = sum(len(row) for row in doc_tokens) / n
    idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}

    def bm25(query: str) -> int:
        q = tokens(query)
        best_score = -1.0
        best = 0
        for index_row, row in enumerate(doc_tokens):
            counts = Counter(row)
            score = 0.0
            for term in q:
                if term not in counts:
                    continue
                freq = counts[term]
                score += idf.get(term, 0.0) * (freq * 2.5) / (freq + 1.5 * (1 - 0.75 + 0.75 * len(row) / avg))
            if score > best_score:
                best_score = score
                best = index_row
        return best

    style_index = max(range(len(docs)), key=lambda item: docs[item]["centroid_cosine"])
    rows = []
    for row in panel:
        bm = bm25(row["title"])
        for arm, choice in (("bm25", bm), ("style_centroid", style_index)):
            doc = docs[choice]
            instruction = (
                "Example of this author's writing:\n"
                + doc["opening"]
                + "\n\nWrite a blog post in the style of Jason Lemkin about: "
                + row["title"]
            )
            rows.append({
                "arm": arm,
                "panel_index": row["panel_index"],
                "source_id": row["id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "seed": 260,
                "retrieved_id": doc["id"],
                "retrieved_title": doc["title"],
                "centroid_cosine": doc["centroid_cosine"],
                "instruction": instruction,
            })
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    style_ids = {row["retrieved_id"] for row in rows if row["arm"] == "style_centroid"}
    bm_ids = [row["retrieved_id"] for row in rows if row["arm"] == "bm25"]
    print("style_ids", style_ids)
    print("bm25_unique", len(set(bm_ids)), "of", len(bm_ids))
    print("overlap", len(set(bm_ids) & style_ids))


if __name__ == "__main__":
    main()
