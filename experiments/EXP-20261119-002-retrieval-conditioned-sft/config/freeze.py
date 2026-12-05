"""Select 960 train visits, retrieve notes, and audit the rejected mask.

Does not train. The groundability gate is FACT_VISIT_RATE.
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
TRAIN = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"
CHROMA = ROOT / "host_finetune/output/chroma_lemkin_train_only"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PRIOR = ROOT / "experiments/EXP-20261119-001-adapter-retrieval-crossover"
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"

WORD_RE = re.compile(r"[A-Za-z0-9']+")
MONEY_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kmbKMB]?|\b\d+(?:\.\d+)?%")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
FACT_VISIT_RATE = 0.25
TARGET_VISITS = 960
COMMON = (
    "Write a blog post in the style of Jason Lemkin about: {title}\n\n"
    "Use only facts you are sure of. Do not invent numbers, names, links, or personal events."
)


def words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def grams(text: str, n: int) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ledger = {}
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog":
            ledger[row["id"]] = row
    cleaned = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                cleaned[index] = json.loads(line)
    pool = []
    for row in read_jsonl(TRAIN):
        source = ledger.get(row["id"])
        if not source or not source.get("source_line"):
            continue
        article = cleaned[int(source["source_line"])]
        body = article.get("content") or ""
        pool.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "stratum": row["stratum"],
            "title": row["title"],
            "source_line": int(source["source_line"]),
            "body": body,
            "body_words": len(words(body)),
        })
    cells: dict[tuple[str, str], list[dict]] = {}
    for stratum in ("dear_saastr", "conventional"):
        rows = [row for row in pool if row["stratum"] == stratum]
        rows.sort(key=lambda row: (row["body_words"], row["id"]))
        n = len(rows)
        for index, row in enumerate(rows):
            band = "short" if index < n / 3 else "medium" if index < 2 * n / 3 else "long"
            row["length_band"] = band
            cells.setdefault((stratum, band), []).append(row)
    for key, rows in cells.items():
        rows.sort(key=lambda row: hashlib.sha256(f"visit-v1|{row['id']}".encode()).hexdigest())
        print("cell", key, len(rows), flush=True)
    order = []
    cursors = {key: 0 for key in cells}
    keys = [(s, b) for s in ("dear_saastr", "conventional") for b in ("short", "medium", "long")]
    while len(order) < TARGET_VISITS + 200:
        moved = False
        for key in keys:
            cursor = cursors[key]
            if cursor < len(cells[key]):
                order.append(cells[key][cursor])
                cursors[key] += 1
                moved = True
        if not moved:
            break
    print("candidate visits", len(order), flush=True)

    from host_finetune.canonical_embeddings import embed_texts
    from host_finetune.train_only_index import query_excerpts
    import chromadb
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    client = chromadb.PersistentClient(path=str(CHROMA))
    collection = client.get_collection("lemkin_train_only")
    notes = []
    visits = []
    masked_tokens = 0
    supervised_tokens = 0
    examples_with_mask = 0
    unfiltered_12 = 0
    fact_base = 0
    fact_hit = 0
    number_fractions = []
    title_overlaps = []
    for start in range(0, len(order), 16):
        chunk = order[start : start + 16]
        vectors = embed_texts([row["title"] for row in chunk], cpu=True)
        for row, vector in zip(chunk, vectors):
            hits = query_excerpts(collection, vector, k=12, where={"medium": "blog"})
            kept = []
            raw_12 = 0
            target_grams8 = grams(row["body"], 8)
            target_grams12 = grams(row["body"], 12)
            for hit in hits:
                text = hit.get("text") or ""
                group = str(hit.get("group_id") or "")
                doc_id = str(hit.get("id") or hit.get("row_id") or "")
                if doc_id == row["id"] or group == row["group_id"]:
                    continue
                hit_12 = grams(text, 12) & target_grams12
                raw_12 += len(hit_12)
                if grams(text, 8) & target_grams8:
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
            note_text = "\n\n".join(item["text"] for item in kept)
            shared12 = grams(note_text, 12) & target_grams12
            unfiltered_12 += raw_12
            instruction = COMMON.format(title=row["title"])
            arm_b = instruction + "\n\nNotes:\n" + note_text
            output = row["body"].strip()
            supervised = len(tokenizer(output, add_special_tokens=False)["input_ids"]) + 1
            sequence = len(tokenizer(arm_b + "\n" + output, add_special_tokens=False)["input_ids"]) + 8
            if sequence > 16384 or not kept:
                continue
            mask_here = 0
            if shared12:
                examples_with_mask += 1
                # A shared 12-word span is about 12 to 20 tokens. Count the tokens of each span.
                for span in shared12:
                    mask_here += len(tokenizer(span, add_special_tokens=False)["input_ids"])
            masked_tokens += mask_here
            supervised_tokens += supervised
            numbers = list(dict.fromkeys(MONEY_RE.findall(row["body"])))
            supported = [token for token in numbers if token.lower() in note_text.lower()]
            if numbers:
                fact_base += 1
                number_fractions.append(len(supported) / len(numbers))
                if supported:
                    fact_hit += 1
            title_tokens = [token for token in words(row["title"]) if len(token) > 3 and token not in {"dear", "saastr", "about", "with", "from", "that", "this"}]
            note_words = set(words(note_text))
            title_overlaps.append(sum(token in note_words for token in title_tokens) / len(title_tokens) if title_tokens else 0)
            visit = {
                "visit_index": len(visits),
                "id": row["id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "length_band": row["length_band"],
                "title": row["title"],
                "source_line": row["source_line"],
                "body_words": row["body_words"],
                "supervised_tokens": supervised,
                "masked_tokens_if_12gram_rule": mask_here,
                "shared_12grams_after_8gram_filter": len(shared12),
            }
            visits.append(visit)
            notes.append({
                "visit_index": visit["visit_index"],
                "id": row["id"],
                "group_id": row["group_id"],
                "index": "lemkin_train_only",
                "embedding_model": "nomic-embed-text",
                "hits": kept,
            })
            if len(visits) == TARGET_VISITS:
                break
        print("kept", len(visits), "scanned", min(start + 16, len(order)), flush=True)
        if len(visits) == TARGET_VISITS:
            break
    if len(visits) != TARGET_VISITS:
        raise SystemExit(f"could not fill {TARGET_VISITS} fitting visits, have {len(visits)}")
    rate = fact_hit / fact_base if fact_base else 0
    mean_fraction = sum(number_fractions) / len(number_fractions) if number_fractions else 0
    median_title = sorted(title_overlaps)[len(title_overlaps) // 2]
    audit = {
        "visits": len(visits),
        "supervised_tokens": supervised_tokens,
        "masked_tokens": masked_tokens,
        "masked_percent": round(100 * masked_tokens / supervised_tokens, 4) if supervised_tokens else None,
        "examples_with_any_shared_12gram": examples_with_mask,
        "raw_12gram_hits_before_filter": unfiltered_12,
        "fact_visits_with_numbers": fact_base,
        "fact_visits_with_any_supported_number": fact_hit,
        "fact_visit_rate": round(rate, 4),
        "mean_fraction_of_target_numbers_in_notes": round(mean_fraction, 4),
        "median_title_content_word_overlap": round(median_title, 4),
        "gate": FACT_VISIT_RATE,
        "train": rate >= FACT_VISIT_RATE,
        "strata": {f"{key[0]}|{key[1]}": value for key, value in Counter((row["stratum"], row["length_band"]) for row in visits).items()},
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "mask_and_groundability.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (EXP / "FROZEN_TRAINING_VISITS.jsonl").write_text("".join(json.dumps(row) + "\n" for row in visits), encoding="utf-8")
    (EXP / "FROZEN_RETRIEVAL_NOTES.jsonl").write_text("".join(json.dumps(row) + "\n" for row in notes), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if not audit["train"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
