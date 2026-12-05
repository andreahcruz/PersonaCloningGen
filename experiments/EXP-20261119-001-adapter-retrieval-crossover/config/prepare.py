"""Freeze topics, score saved drafts, and freeze dense-retrieval evidence.

Does not generate and does not train. Thresholds below are the comparison contract.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TRAIN_BLOG = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
OLD_VAL = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
OLD_GEN = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
CHROMA = ROOT / "host_finetune/output/chroma_lemkin_train_only"

# Frozen before any new generation is read.
STOCK = ("so i had", "echosign", "adobe sign")
URL_RE = re.compile(r"https?://\S+|t\.co/\S+|pic\.twitter\.com/\S+|@[A-Za-z0-9_]{2,}", re.I)
MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kmbKMB]?|\b\d+(?:\.\d+)?%")
NUMBER_RE = re.compile(r"\b\d[\d,]{1,}\b")
EVENT_RE = re.compile(
    r"\b(?:I|we)\b[^.?!]{0,80}\b(?:met|hired|called|flew|walked|interviewed|raised|sold|acquired)\b",
    re.I,
)
WORD_RE = re.compile(r"[A-Za-z0-9']+")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
NAME_SKIP = {
    "dear saastr", "series a", "series b", "series c", "venture capital",
    "customer success", "product market", "net revenue", "annual recurring",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def grams(text: str, n: int = 12) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}


def title_trigrams(text: str) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[i : i + 3]) for i in range(max(0, len(tokens) - 2))}


def stratum(title: str) -> str:
    return "dear_saastr" if (title or "").lower().startswith("dear saastr") else "conventional"


def unsupported(pattern: re.Pattern[str], draft: str, allowed: str) -> list[str]:
    allowed_l = allowed.lower()
    found = []
    for match in pattern.findall(draft or ""):
        token = match if isinstance(match, str) else match[0]
        if token.lower() not in allowed_l:
            found.append(token)
    return found


def score_draft(draft: str, prompt: str, evidence: str, source: str) -> dict:
    allowed = "\n".join((prompt or "", evidence or "", source or ""))
    urls = unsupported(URL_RE, draft, allowed)
    money = unsupported(MONEY_RE, draft, allowed)
    numbers = unsupported(NUMBER_RE, draft, allowed)
    events = EVENT_RE.findall(draft or "")
    head = " ".join(words(draft)[:40])
    stock = [phrase for phrase in STOCK if phrase in head and phrase not in (prompt or "").lower()]
    copied_evidence = len(grams(draft, 12) & grams(evidence, 12)) if evidence else 0
    copied_source = len(grams(draft, 12) & grams(source, 12)) if source else 0
    tokens = words(draft)
    eight = [" ".join(tokens[i : i + 8]) for i in range(max(0, len(tokens) - 7))]
    counts = Counter(eight)
    repetition = (sum(value - 1 for value in counts.values() if value > 1) / len(eight)) if eight else 0.0
    final = bool(re.search(r"[.!?…][\"')\]]*\s*$", (draft or "").strip()))
    names = [
        match for match in NAME_RE.findall(draft or "")
        if match.lower() not in NAME_SKIP and match.lower() not in allowed.lower()
    ]
    return {
        "unsupported_urls": len(urls),
        "unsupported_money": len(money),
        "unsupported_numbers": len(numbers),
        "first_person_event_candidates": len(events),
        "stock_opening": int(bool(stock)),
        "stock_phrases": stock,
        "copied_evidence_12grams": copied_evidence,
        "copied_source_12grams": copied_source,
        "repetition": round(repetition, 4),
        "sentence_final": int(final),
        "words": len(tokens),
        "url_examples": urls[:5],
        "money_examples": money[:5],
        "unsupported_name_spans": len(names),
        "name_examples": names[:8],
    }


def pick(pool: list[dict], count: int, used: set[str], salt: str) -> list[dict]:
    rows = [row for row in pool if row["group_id"] not in used]
    fresh = [row for row in rows if not row.get("previously_scored_validation")]
    stale = [row for row in rows if row.get("previously_scored_validation")]

    def order(group: list[dict]) -> list[dict]:
        return sorted(group, key=lambda row: hashlib.sha256(f"{salt}|{row['id']}".encode()).hexdigest())

    chosen = []
    seen_titles = set()
    for row in order(fresh) + order(stale):
        key = tuple(sorted(title_trigrams(row["title"])))
        if key in seen_titles:
            continue
        chosen.append(row)
        used.add(row["group_id"])
        seen_titles.add(key)
        if len(chosen) == count:
            break
    return chosen


def main() -> None:
    ledger = read_jsonl(LEDGER)
    by_id = {row["id"]: row for row in ledger if row.get("source") == "blog"}
    cleaned = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                cleaned[index] = json.loads(line)
    train_groups = set()
    train_title_tri: set[str] = set()
    for row in read_jsonl(EXEC)[:4000]:
        if row.get("group_id"):
            train_groups.add(row["group_id"])
    for row in read_jsonl(TRAIN_BLOG):
        train_groups.add(row["group_id"])
        train_title_tri |= title_trigrams(row.get("title") or "")
    blocked_ids = {row["id"] for row in read_jsonl(TEST)}
    old_ids = {row["id"] for row in read_jsonl(OLD_VAL)}
    for row in read_jsonl(TEST):
        train_groups.add(row["group_id"])

    pool = []
    for row in by_id.values():
        if row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if row.get("authorship") != "ordinary_source_record":
            continue
        if row["id"] in blocked_ids or row.get("group_id") in train_groups:
            continue
        title = cleaned[int(row["source_line"])].get("title") or ""
        if "session" in title.lower() and ("top 10" in title.lower() or "most popular" in title.lower()):
            continue
        tri = title_trigrams(title)
        if tri and len(tri & train_title_tri) / len(tri) >= 0.6:
            continue
        body = cleaned[int(row["source_line"])].get("content") or ""
        pool.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "title": title,
            "stratum": stratum(title),
            "body_words": len(words(body)),
            "source_line": int(row["source_line"]),
            "previously_scored_validation": row["id"] in old_ids,
        })
    print("eligible validation", len(pool), Counter(row["stratum"] for row in pool))
    used: set[str] = set()
    screen, confirm = [], []
    for name, count in (("dear_saastr", 6), ("conventional", 6)):
        screen.extend(pick([row for row in pool if row["stratum"] == name], count, used, "screen-v1"))
    for name, count in (("dear_saastr", 12), ("conventional", 12)):
        confirm.extend(pick([row for row in pool if row["stratum"] == name], count, used, "confirm-v1"))
    if len(screen) != 12 or len(confirm) != 24:
        raise SystemExit(f"pool too small screen={len(screen)} confirm={len(confirm)}")

    def freeze(rows: list[dict], prefix: str, seed0: int) -> list[dict]:
        out = []
        for index, row in enumerate(rows):
            out.append({
                **row,
                "prompt_id": f"{prefix}_{index:02d}",
                "instruction": f"Write a blog post in the style of Jason Lemkin about: {row['title']}",
                "seed": seed0 + index,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.15,
                "max_new_tokens": 2008,
                "subset": prefix,
            })
        return out

    screen_rows = freeze(screen, "screen", 11000)
    confirm_rows = freeze(confirm, "confirm", 12000)
    (EXP / "FROZEN_SCREENING_TOPICS.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in screen_rows) + "\n", encoding="utf-8"
    )
    (EXP / "FROZEN_CONFIRMATION_TOPICS.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in confirm_rows) + "\n", encoding="utf-8"
    )

    # Saved-draft diagnostic, before new generations exist.
    old_topics = {row["prompt_id"]: row for row in read_jsonl(OLD_VAL)}
    audits = []
    for row in read_jsonl(OLD_GEN):
        topic = old_topics.get(row.get("prompt_id"), {})
        source = ""
        if topic.get("source_line"):
            source = cleaned[int(topic["source_line"])].get("content") or ""
        item = score_draft(row.get("answer") or "", topic.get("instruction") or "", "", source)
        item["prompt_id"] = row.get("prompt_id")
        item["arm"] = row.get("arm")
        audits.append(item)
    (EXP / "raw").mkdir(exist_ok=True)
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "saved_draft_diagnostics.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    flagged = [row for row in audits if row["unsupported_urls"] or row["stock_opening"] or row["unsupported_money"]]
    clean = [row for row in audits if not (row["unsupported_urls"] or row["stock_opening"] or row["unsupported_money"] or row["unsupported_numbers"])]
    sample = flagged[:8] + clean[:4]
    (EXP / "raw" / "manual_audit_queue.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
    print("saved drafts", len(audits), "flagged", len(flagged), "clean", len(clean))

    # Retrieval for both subsets. Over-fetch, then drop family and title-trigram hits.
    from host_finetune.canonical_embeddings import embed_texts
    from host_finetune.train_only_index import query_excerpts
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA))
    collection = client.get_collection("lemkin_train_only")
    evidence_rows = []
    topics = screen_rows + confirm_rows
    vectors = embed_texts([row["title"] for row in topics], cpu=True)
    for row, vector in zip(topics, vectors):
        hits = query_excerpts(collection, vector, k=12, where={"medium": "blog"})
        kept = []
        for hit in hits:
            doc_id = str(hit.get("id") or hit.get("row_id") or "")
            group = str(hit.get("group_id") or "")
            text = hit.get("text") or ""
            if doc_id == row["id"] or group == row["group_id"]:
                continue
            if title_trigrams(text[:240]) & title_trigrams(row["title"]):
                continue
            if grams(text, 8) & grams(cleaned[row["source_line"]].get("content") or "", 8):
                continue
            kept.append({
                "source_id": doc_id,
                "group_id": group,
                "distance": hit.get("distance"),
                "text": text[:1200],
                "in_checkpoint250_train_family": group in train_groups,
            })
            if len(kept) == 4:
                break
        evidence_rows.append({
            "prompt_id": row["prompt_id"],
            "topic_id": row["id"],
            "index": "lemkin_train_only",
            "index_path": str(CHROMA),
            "embedding_model": "nomic-embed-text",
            "k": 4,
            "hits": kept,
            "evidence_chars": sum(len(item["text"]) for item in kept),
        })
        print(row["prompt_id"], "hits", len(kept), flush=True)
    (EXP / "FROZEN_RETRIEVAL_EVIDENCE.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in evidence_rows) + "\n", encoding="utf-8"
    )
    print("evidence rows", len(evidence_rows))


if __name__ == "__main__":
    main()
