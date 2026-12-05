"""Exact and near-verbatim overlap between four saved drafts and train blogs.

Reads train ledger rows and only the cleaned lines those rows point at.
Does not read validation or test bodies, generate text, or score style.
"""
from __future__ import annotations

import difflib
import hashlib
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
DRAFTS = ["dear-revops", "dear-usage", "procurement", "second-product"]


def tokens(text: str) -> list[tuple[str, int, int]]:
    return [(match.group().lower(), match.start(), match.end()) for match in WORD.finditer(text or "")]


def gram_key(words: list[str]) -> str:
    return hashlib.sha1(" ".join(words).encode("utf-8")).hexdigest()


def load_train_blogs() -> list[dict]:
    wanted: dict[int, list[dict]] = defaultdict(list)
    for line in LEDGER.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("source") != "blog" or row.get("split") != "train":
            continue
        if not isinstance(row.get("source_line"), int):
            continue
        wanted[row["source_line"]].append(row)
    docs = []
    with CLEAN.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            meta_rows = wanted.get(number)
            if not meta_rows:
                continue
            body = json.loads(line).get("content") or ""
            for meta in meta_rows:
                word_rows = tokens(body)
                docs.append(
                    {
                        "id": meta["id"],
                        "group_id": meta.get("group_id"),
                        "title": meta.get("title") or "",
                        "disposition": meta.get("disposition"),
                        "authorship": meta.get("authorship"),
                        "source_line": number,
                        "words": [item[0] for item in word_rows],
                        "spans": [(item[1], item[2]) for item in word_rows],
                        "body": body,
                    }
                )
    return docs


def index_docs(docs: list[dict], size: int) -> dict[str, list[tuple[int, int]]]:
    index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for doc_index, doc in enumerate(docs):
        words = doc["words"]
        for pos in range(len(words) - size + 1):
            index[gram_key(words[pos : pos + size])].append((doc_index, pos))
    return index


def exact_spans(draft_words: list[str], docs: list[dict], index: dict[str, list[tuple[int, int]]]) -> list[dict]:
    found = []
    for start in range(len(draft_words) - 7):
        hits = index.get(gram_key(draft_words[start : start + 8]), [])
        for doc_index, source_start in hits:
            if start and source_start and draft_words[start - 1] == docs[doc_index]["words"][source_start - 1]:
                continue
            source_words = docs[doc_index]["words"]
            length = 0
            while (
                start + length < len(draft_words)
                and source_start + length < len(source_words)
                and draft_words[start + length] == source_words[source_start + length]
            ):
                length += 1
            if length < 8:
                continue
            doc = docs[doc_index]
            found.append(
                {
                    "document_id": doc["id"],
                    "group_id": doc["group_id"],
                    "title": doc["title"],
                    "disposition": doc["disposition"],
                    "authorship": doc["authorship"],
                    "source_line": doc["source_line"],
                    "draft_start": start,
                    "source_start": source_start,
                    "words": length,
                    "meets_8": True,
                    "meets_12": length >= 12,
                    "meets_20": length >= 20,
                    "draft_passage": " ".join(draft_words[start : start + length]),
                    "source_passage": " ".join(doc["words"][source_start : source_start + length]),
                }
            )
    found.sort(key=lambda item: (-item["words"], item["draft_start"], item["document_id"]))
    return found


def sentence_ranges(text: str, word_rows: list[tuple[str, int, int]]) -> list[tuple[int, int, str]]:
    ranges = []
    cursor = 0
    for piece in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not piece.strip():
            cursor += len(piece) + 1
            continue
        start_char = text.find(piece, cursor)
        if start_char < 0:
            continue
        end_char = start_char + len(piece)
        cursor = end_char
        indexes = [i for i, item in enumerate(word_rows) if item[2] > start_char and item[1] < end_char]
        if len(indexes) >= 12:
            ranges.append((indexes[0], indexes[-1] + 1, piece.strip()))
    return ranges


def near_spans(draft_words: list[str], word_rows, text: str, docs: list[dict], exact: list[dict]) -> list[dict]:
    covered = [False] * len(draft_words)
    for span in exact:
        if span["words"] >= 12:
            for offset in range(span["draft_start"], span["draft_start"] + span["words"]):
                covered[offset] = True
    four: dict[str, list[tuple[int, int]]] = index_docs(docs, 4)
    results = []
    for start, end, sentence in sentence_ranges(text, word_rows):
        if sum(covered[start:end]) / (end - start) >= 0.5:
            continue
        votes: dict[int, int] = defaultdict(int)
        for pos in range(start, end - 3):
            hits = four.get(gram_key(draft_words[pos : pos + 4]), [])
            if len(hits) > 4:
                continue
            for doc_index, _source_pos in hits:
                votes[doc_index] += 1
        if not votes:
            continue
        ranked = sorted(votes, key=votes.get, reverse=True)[:3]
        for doc_index in ranked:
            if votes[doc_index] < 3:
                continue
            source = docs[doc_index]["words"]
            # Align on the first shared rare 4-gram, then compare a window of the sentence length.
            anchor = None
            for pos in range(start, end - 3):
                for hit_doc, source_pos in four.get(gram_key(draft_words[pos : pos + 4]), []):
                    if hit_doc == doc_index:
                        anchor = (pos, source_pos)
                        break
                if anchor:
                    break
            if anchor is None:
                continue
            draft_offset, source_offset = anchor
            source_start = max(0, source_offset - (draft_offset - start))
            source_end = min(len(source), source_start + (end - start) + 8)
            draft_text = " ".join(draft_words[start:end])
            source_text = " ".join(source[source_start:source_end])
            ratio = difflib.SequenceMatcher(None, draft_text, source_text, autojunk=False).ratio()
            if ratio < 0.72:
                continue
            doc = docs[doc_index]
            results.append(
                {
                    "document_id": doc["id"],
                    "group_id": doc["group_id"],
                    "title": doc["title"],
                    "disposition": doc["disposition"],
                    "authorship": doc["authorship"],
                    "draft_start": start,
                    "draft_end": end,
                    "sequence_ratio": round(ratio, 3),
                    "distinctive_4gram_votes": votes[doc_index],
                    "draft_passage": sentence,
                    "source_passage": doc["body"][doc["spans"][source_start][0] : doc["spans"][source_end - 1][1]],
                }
            )
    return results


def main() -> None:
    docs = load_train_blogs()
    admitted = [doc for doc in docs if doc["disposition"] == "admitted"]
    other_train = [doc for doc in docs if doc["disposition"] != "admitted"]
    generations = {
        json.loads(line)["id"]: json.loads(line)
        for line in GENERATIONS.open(encoding="utf-8")
        if line.strip()
    }
    report = {
        "train_blog_rows_indexed": len(docs),
        "admitted": len(admitted),
        "other_train": len(other_train),
        "validation_or_test_bodies_read": False,
        "drafts": {},
    }
    admitted_index = index_docs(admitted, 8)
    other_index = index_docs(other_train, 8)
    for draft_id in DRAFTS:
        row = generations[draft_id]
        word_rows = tokens(row["answer"])
        words = [item[0] for item in word_rows]
        exact = exact_spans(words, admitted, admitted_index)
        exact_other = exact_spans(words, other_train, other_index)
        near = near_spans(words, word_rows, row["answer"], admitted, exact)
        report["drafts"][draft_id] = {
            "seed": row["seed"],
            "tokens_including_stop": row["generated_tokens_including_stop"],
            "word_count": len(words),
            "exact_admitted": exact,
            "exact_other_train": exact_other,
            "near_admitted": near,
            "exact_admitted_count": len(exact),
            "exact_20": sum(item["meets_20"] for item in exact),
            "exact_12": sum(item["meets_12"] for item in exact),
            "longest_exact": max((item["words"] for item in exact), default=0),
            "exact_documents": sorted({item["document_id"] for item in exact}),
        }
        print(
            draft_id,
            "words",
            len(words),
            "exact",
            len(exact),
            "ge12",
            report["drafts"][draft_id]["exact_12"],
            "ge20",
            report["drafts"][draft_id]["exact_20"],
            "longest",
            report["drafts"][draft_id]["longest_exact"],
            "docs",
            len(report["drafts"][draft_id]["exact_documents"]),
            "other",
            len(exact_other),
            "near",
            len(near),
            flush=True,
        )
    out = EXP / "raw" / "overlap_scan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
