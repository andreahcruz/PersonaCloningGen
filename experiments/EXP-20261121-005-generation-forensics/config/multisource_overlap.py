"""Train-only exact spans in X and LinkedIn, plus blog phrase and window checks."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
GENERATIONS = ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl"
WORD = re.compile(r"[A-Za-z']+")
DRAFTS = ["dear-revops", "dear-usage", "procurement", "second-product"]
FILES = {
    "blog": ROOT / "data/cleaned/jasonlemkin_blog.jsonl",
    "x": ROOT / "data/jasonlk_originals.jsonl",
    "linkedin": ROOT / "data/jasonlemkinlinkedin.jsonl",
}
TEXT_FIELD = {"blog": "content", "x": "text", "linkedin": "content"}
STOP = {
    "that", "this", "with", "from", "your", "have", "they", "their", "what", "when", "will",
    "just", "about", "there", "been", "were", "them", "then", "than", "into", "because",
    "would", "could", "should", "which", "where", "also", "more", "most", "some", "only",
}
PROBES = [
    "you are ready for an ae manager",
    "put off the vp of sales until",
    "the short answer is no, you should",
    "want more on scaling your sales team",
    "usage-based pricing can indeed work",
    "predictable revenue vs. variable",
    "twilio charges by text message",
    "i recently met with a great startup founder",
    "we closed a $400k deal",
    "we don't do business differently in saas",
    "almost no vc wants to fund two products",
    "early leader in marketing automation",
    "current ceo stepped aside",
    "when to give up on your first startup",
    "here's what i've learned over time",
    "there are only so many times you can",
    "an updated version of",
]


def tokenize(text: str) -> list[str]:
    return [match.group().lower() for match in WORD.finditer(text or "")]


def load(source: str) -> list[dict]:
    rows_at: dict[int, list[dict]] = defaultdict(list)
    for line in LEDGER.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == source and isinstance(row.get("source_line"), int):
            rows_at[row["source_line"]].append(row)
    docs = []
    with FILES[source].open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            metas = rows_at.get(number)
            if not metas:
                continue
            payload = json.loads(line)
            body = payload.get(TEXT_FIELD[source]) or ""
            for meta in metas:
                docs.append(
                    {
                        "id": meta["id"],
                        "group_id": meta.get("group_id"),
                        "title": meta.get("title") or payload.get("title") or "",
                        "disposition": meta.get("disposition"),
                        "authorship": meta.get("authorship"),
                        "source": source,
                        "words": tokenize(body),
                        "body": body,
                        "norm": re.sub(r"\s+", " ", body).lower(),
                    }
                )
    return docs


def gram(words: list[str]) -> str:
    return hashlib.sha1(" ".join(words).encode("utf-8")).hexdigest()


def exact(draft: list[str], docs: list[dict]) -> list[dict]:
    index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for doc_index, doc in enumerate(docs):
        words = doc["words"]
        for pos in range(len(words) - 7):
            index[gram(words[pos : pos + 8])].append((doc_index, pos))
    found = []
    for start in range(len(draft) - 7):
        for doc_index, source_start in index.get(gram(draft[start : start + 8]), []):
            source = docs[doc_index]["words"]
            if start and source_start and draft[start - 1] == source[source_start - 1]:
                continue
            length = 0
            while start + length < len(draft) and source_start + length < len(source) and draft[start + length] == source[source_start + length]:
                length += 1
            if length < 8:
                continue
            doc = docs[doc_index]
            found.append(
                {
                    "document_id": doc["id"],
                    "group_id": doc["group_id"],
                    "source": doc["source"],
                    "title": doc["title"],
                    "disposition": doc["disposition"],
                    "authorship": doc["authorship"],
                    "words": length,
                    "meets_12": length >= 12,
                    "meets_20": length >= 20,
                    "passage": " ".join(draft[start : start + length]),
                }
            )
    return found


def longest_run(left: list[str], right: list[str]) -> tuple[int, str]:
    positions: dict[str, list[int]] = defaultdict(list)
    for pos, word in enumerate(right):
        if len(positions[word]) < 6:
            positions[word].append(pos)
    best = (0, "")
    for pos, word in enumerate(left):
        for source_pos in positions.get(word, []):
            if pos and source_pos and left[pos - 1] == right[source_pos - 1]:
                continue
            length = 0
            while pos + length < len(left) and source_pos + length < len(right) and left[pos + length] == right[source_pos + length]:
                length += 1
            if length > best[0]:
                best = (length, " ".join(left[pos : pos + length]))
    return best


def main() -> None:
    blogs = load("blog")
    admitted = [doc for doc in blogs if doc["disposition"] == "admitted"]
    xs = load("x")
    linkedin = load("linkedin")
    generations = {
        json.loads(line)["id"]: json.loads(line)
        for line in GENERATIONS.open(encoding="utf-8")
        if line.strip()
    }
    document_frequency: dict[str, int] = defaultdict(int)
    for doc in admitted:
        for word in {w for w in doc["words"] if len(w) > 4 and w not in STOP}:
            document_frequency[word] += 1
    idf = {word: math.log((1 + len(admitted)) / (1 + count)) for word, count in document_frequency.items()}
    inverted: dict[str, list[int]] = defaultdict(list)
    for index, doc in enumerate(admitted):
        for word in {w for w in doc["words"] if w in idf and idf[w] >= math.log(8)}:
            inverted[word].append(index)

    phrases = []
    for phrase in PROBES:
        phrases.append(
            {
                "phrase": phrase,
                "admitted_blog": sum(phrase in doc["norm"] for doc in admitted),
                "other_train_blog": sum(phrase in doc["norm"] for doc in blogs if doc["disposition"] != "admitted"),
                "train_x": sum(phrase in doc["norm"] for doc in xs),
                "train_linkedin": sum(phrase in doc["norm"] for doc in linkedin),
            }
        )

    note_contexts = []
    for doc in admitted:
        spot = doc["norm"].find("an updated version of")
        if spot < 0:
            continue
        note_contexts.append({"id": doc["id"], "title": doc["title"], "context": doc["norm"][max(0, spot - 80) : spot + 120]})
        if len(note_contexts) == 6:
            break

    draft_out = {}
    for draft_id in DRAFTS:
        draft_words = tokenize(generations[draft_id]["answer"])
        windows = []
        for start in range(0, max(1, len(draft_words) - 39), 30):
            window = draft_words[start : start + 40]
            weights = {word: idf[word] for word in set(window) if word in idf and idf[word] >= math.log(8)}
            if not weights:
                continue
            scores: dict[int, float] = defaultdict(float)
            for word, weight in weights.items():
                for doc_index in inverted.get(word, []):
                    scores[doc_index] += weight
            if not scores:
                continue
            total = sum(weights.values())
            best_index = max(scores, key=scores.get)
            run_len, run_text = longest_run(window, admitted[best_index]["words"])
            if run_len < 6 and scores[best_index] / total < 0.45:
                continue
            doc = admitted[best_index]
            windows.append(
                {
                    "draft_word_start": start,
                    "idf_recall": round(scores[best_index] / total, 3),
                    "longest_exact_token_run": run_len,
                    "exact_run": run_text,
                    "document_id": doc["id"],
                    "group_id": doc["group_id"],
                    "title": doc["title"],
                    "authorship": doc["authorship"],
                    "window": " ".join(window),
                }
            )
        draft_out[draft_id] = {
            "exact_x": exact(draft_words, xs),
            "exact_linkedin": exact(draft_words, linkedin),
            "windows": windows,
        }
        print(
            draft_id,
            "x",
            len(draft_out[draft_id]["exact_x"]),
            "li",
            len(draft_out[draft_id]["exact_linkedin"]),
            "windows",
            len(windows),
            flush=True,
        )
    report = {
        "counts": {"admitted_blog": len(admitted), "train_x": len(xs), "train_linkedin": len(linkedin)},
        "validation_or_test_bodies_read": False,
        "phrases": phrases,
        "updated_version_contexts": note_contexts,
        "drafts": draft_out,
    }
    (EXP / "raw" / "multisource_overlap.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
