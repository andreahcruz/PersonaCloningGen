"""Paragraph similarity against train blogs. Not an evaluator and not a score."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
GENERATIONS = ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl"
WORD = re.compile(r"[A-Za-z']+")
STOP = {
    "that", "this", "with", "from", "your", "you", "have", "they", "their", "what", "when",
    "will", "just", "about", "there", "been", "were", "them", "then", "than", "into", "because",
    "would", "could", "should", "which", "where", "also", "more", "most", "some", "only", "other",
    "after", "before", "over", "under", "does", "don't", "doesnt", "it's", "its", "and", "the",
}
DRAFTS = ["dear-revops", "dear-usage", "procurement", "second-product"]
PROBES = [
    "you are ready for an ae manager",
    "put off the vp of sales",
    "updated version of",
    "the short answer is no",
    "hiring 2-3 reps",
    "want more on scaling your sales team",
    "usage-based pricing can indeed work",
    "predictable revenue vs",
    "twilio charges by text",
    "base + usage",
    "i recently met with a great startup founder",
    "closed a $400k deal",
    "we don't do business differently",
    "almost no vc wants to fund two products",
    "i invested in an early leader in marketing automation",
    "current ceo stepped aside",
    "when to give up on your first startup",
    "saastr classic",
    "here's what i've learned over time",
    "there are only so many times you can",
]


def words(text: str) -> list[str]:
    return [match.group().lower() for match in WORD.finditer(text or "")]


def content_words(text: str) -> set[str]:
    return {word for word in words(text) if len(word) > 4 and word not in STOP}


def load_docs() -> list[dict]:
    wanted: dict[int, list[dict]] = defaultdict(list)
    for line in LEDGER.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("source") == "blog" and row.get("split") == "train" and isinstance(row.get("source_line"), int):
            wanted[row["source_line"]].append(row)
    docs = []
    with CLEAN.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            metas = wanted.get(number)
            if not metas:
                continue
            body = json.loads(line).get("content") or ""
            for meta in metas:
                docs.append(
                    {
                        "id": meta["id"],
                        "group_id": meta.get("group_id"),
                        "title": meta.get("title") or "",
                        "disposition": meta.get("disposition"),
                        "authorship": meta.get("authorship"),
                        "body": body,
                        "words": words(body),
                        "content": content_words(body),
                        "norm": re.sub(r"\s+", " ", body).lower(),
                    }
                )
    return docs


def longest_token_run(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    # Bounded window alignment around shared anchors, then extend.
    index: dict[str, list[int]] = defaultdict(list)
    for pos, word in enumerate(right):
        if len(index[word]) < 8:
            index[word].append(pos)
    best = 0
    for pos, word in enumerate(left):
        for source_pos in index.get(word, []):
            if pos and source_pos and left[pos - 1] == right[source_pos - 1]:
                continue
            length = 0
            while pos + length < len(left) and source_pos + length < len(right) and left[pos + length] == right[source_pos + length]:
                length += 1
            if length > best:
                best = length
    return best


def main() -> None:
    docs = [doc for doc in load_docs() if doc["disposition"] == "admitted"]
    inverted: dict[str, set[int]] = defaultdict(set)
    for index, doc in enumerate(docs):
        for word in doc["content"]:
            inverted[word].add(index)
    # Self-check: a 12-word slice of an admitted article must be found in that article.
    sample = docs[0]
    probe = sample["words"][40:52]
    owners = []
    key = probe
    for doc in docs:
        words_ = doc["words"]
        for pos in range(len(words_) - 11):
            if words_[pos : pos + 12] == key:
                owners.append(doc["id"])
                break
    generations = {
        json.loads(line)["id"]: json.loads(line)
        for line in GENERATIONS.open(encoding="utf-8")
        if line.strip()
    }
    phrase_hits = []
    for phrase in PROBES:
        hits = [
            {"id": doc["id"], "title": doc["title"], "authorship": doc["authorship"]}
            for doc in docs
            if phrase in doc["norm"]
        ]
        phrase_hits.append({"phrase": phrase, "admitted_train_docs": len(hits), "examples": hits[:5]})
    draft_reports = {}
    for draft_id in DRAFTS:
        answer = generations[draft_id]["answer"]
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", answer) if part.strip()]
        rows = []
        for number, paragraph in enumerate(paragraphs, start=1):
            content = content_words(paragraph)
            if len(content) < 8:
                continue
            scores: dict[int, int] = defaultdict(int)
            for word in content:
                for doc_index in inverted.get(word, ()):
                    scores[doc_index] += 1
            ranked = sorted(scores, key=scores.get, reverse=True)[:5]
            candidates = []
            paragraph_words = words(paragraph)
            for doc_index in ranked:
                doc = docs[doc_index]
                recall = scores[doc_index] / len(content)
                run = longest_token_run(paragraph_words, doc["words"])
                candidates.append(
                    {
                        "document_id": doc["id"],
                        "group_id": doc["group_id"],
                        "title": doc["title"],
                        "authorship": doc["authorship"],
                        "content_word_recall": round(recall, 3),
                        "shared_content_words": scores[doc_index],
                        "longest_exact_token_run": run,
                    }
                )
            rows.append({"paragraph": number, "words": len(paragraph_words), "text": paragraph, "candidates": candidates})
        draft_reports[draft_id] = rows
        print(draft_id, "paragraphs", len(rows), flush=True)
    out = {
        "self_check_12word_slice_found_in": owners,
        "self_check_source": sample["id"],
        "phrase_hits": phrase_hits,
        "drafts": draft_reports,
    }
    (EXP / "raw" / "passage_similarity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("self", sample["id"], owners[:5], "phrases", sum(item["admitted_train_docs"] > 0 for item in phrase_hits))


if __name__ == "__main__":
    main()
