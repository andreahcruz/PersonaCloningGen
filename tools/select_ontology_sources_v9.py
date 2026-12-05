"""Select a bounded experimental article set without inspecting gold answers.

This is source *admission for extraction*, not claim approval or publication.
The immutable Chroma v2 snapshot must be copied to a disposable working path.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import sqlite3
import subprocess
import sys

import chromadb
import requests

from host_finetune.split_groups import normalize_text

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "lemkin_train_only_v2_shadow"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIGEST = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
SEED = 42
MAX_EXTRA = 150
QUERY_QUOTA = 100
RANDOM_QUOTA = 50
_EXCLUDE_TITLE = re.compile(
    r"\b(?:guest post|guest author|interview|fireside chat|podcast|transcript|"
    r"a conversation with|q\s*&\s*a with|ask me anything)\b", re.I,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def title_group(title: str) -> str:
    return sha(normalize_text(title).encode())


def _write_new(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _index_groups(db: Path) -> dict[str, list[str]]:
    connection = sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True)
    try:
        rows = connection.execute("""
            SELECT e.embedding_id, g.string_value
            FROM embeddings e
            JOIN embedding_metadata g ON g.id=e.id AND g.key='group_id'
            JOIN embedding_metadata s ON s.id=e.id AND s.key='split' AND s.string_value='train'
            JOIN embedding_metadata m ON m.id=e.id AND m.key='medium' AND m.string_value='blog'
        """).fetchall()
    finally:
        connection.close()
    groups: dict[str, list[str]] = defaultdict(list)
    for row_id, group_id in rows:
        groups[group_id].append(row_id)
    return {key: sorted(values) for key, values in groups.items()}


def validate_article(record: dict, row_ids: list[str], chroma_get, *, gold_groups: set[str]) -> tuple[dict | None, str]:
    """Require exact indexed text inside the frozen cleaned blog body."""
    title, body, url = record.get("title"), record.get("content"), record.get("url")
    if not all(isinstance(value, str) and value.strip() for value in (title, body, url)):
        return None, "missing_title_body_or_url"
    group = title_group(title)
    if group in gold_groups:
        return None, "gold_family"
    if _EXCLUDE_TITLE.search(title) or record.get("medium", "blog") != "blog":
        return None, "guest_interview_or_non_blog"
    if not row_ids:
        return None, "not_in_chroma_v2_train_blog"
    # No index text can be substituted from another article, even if titles match.
    hits = chroma_get(ids=row_ids, include=["documents", "metadatas"])
    verified = []
    for row_id, passage, metadata in zip(hits["ids"], hits["documents"], hits["metadatas"]):
        if (metadata.get("split") != "train" or metadata.get("medium") != "blog"
                or metadata.get("group_id") != group or not passage
                or passage not in body):
            return None, f"index_text_or_metadata_mismatch:{row_id}"
        verified.append(row_id)
    if set(verified) != set(row_ids):
        return None, "missing_index_rows"
    source = {
        "source_id": "source:" + sha((url + "\n" + sha(body.encode())).encode()),
        "url": url, "title": title, "body": body,
        "body_sha256": sha(body.encode()), "date": record.get("date"),
        "split": "train", "group_id": group, "chroma_ids": sorted(verified),
        "author_status": "dataset_attributed_unverified",
        "source_caveat": "Dataset-attributed to Jason Lemkin; independent byline proof not recorded.",
    }
    return source, "admitted_for_candidate_extraction_only"


def select_sources(questions: list[dict], admitted: list[dict], corpus: list[dict],
                   groups: dict[str, list[str]], collection, embed, *, gold_groups: set[str],
                   seed: int = SEED, max_extra: int = MAX_EXTRA) -> tuple[list[dict], dict]:
    if len(questions) != 24 or len({item["id"] for item in questions}) != 24:
        raise ValueError("Expected Kevin's 24 distinct development questions")
    if len(admitted) != 24 or any(row.get("author_status") != "human_admitted" for row in admitted):
        raise ValueError("Expected 24 previously admitted articles")
    by_group: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for line, record in enumerate(corpus, start=1):
        if record.get("title"):
            by_group[title_group(record["title"])].append((line, record))
    existing = {row["group_id"] for row in admitted}
    ranked_groups: list[str] = []
    query_trace = []
    for question in questions:
        vector = embed(question["question"])
        if len(vector) != 768:
            raise ValueError("Query embedding is not the pinned 768-dimensional model")
        hits = collection.query(query_embeddings=[vector], n_results=50,
                                where={"medium": "blog"}, include=["metadatas", "distances"])
        for rank, (row_id, metadata, distance) in enumerate(zip(
                hits["ids"][0], hits["metadatas"][0], hits["distances"][0]), start=1):
            group = metadata.get("group_id")
            query_trace.append({"question_id": question["id"], "rank": rank,
                                "row_id": row_id, "group_id": group, "distance": distance})
            if group not in existing and group not in ranked_groups:
                ranked_groups.append(group)
    rng = random.Random(seed)
    remaining = sorted(set(groups) - existing - set(ranked_groups))
    rng.shuffle(remaining)
    selected, audit = [], []
    seen_url = {row["url"] for row in admitted}

    def admit(group: str, strategy: str) -> bool:
        records = by_group.get(group, [])
        if len(records) != 1:
            audit.append({"group_id": group, "strategy": strategy,
                          "status": "ambiguous_or_missing_cleaned_title", "cleaned_matches": len(records)})
            return False
        line, record = records[0]
        if record.get("url") in seen_url:
            audit.append({"group_id": group, "strategy": strategy, "status": "duplicate_url"})
            return False
        source, status = validate_article(record, groups.get(group, []), collection.get, gold_groups=gold_groups)
        audit.append({"group_id": group, "strategy": strategy, "status": status,
                      "cleaned_line": line, "url": record.get("url"),
                      "row_count": len(groups.get(group, []))})
        if source is None:
            return False
        source["source_line"] = line
        source["selection_strategy"] = strategy
        selected.append(source)
        seen_url.add(source["url"])
        return True

    query_limit = min(QUERY_QUOTA, max_extra)
    random_limit = min(RANDOM_QUOTA, max_extra - query_limit)
    for group in ranked_groups:
        if sum(row["selection_strategy"] == "development_query" for row in selected) >= query_limit:
            break
        admit(group, "development_query")
    for group in remaining:
        if sum(row["selection_strategy"] == "fixed_seed_diversity" for row in selected) >= random_limit:
            break
        admit(group, "fixed_seed_diversity")
    # A shortfall remains a shortfall. Never fill it with gold-guided sources.
    return selected, {"query_trace": query_trace, "admission_audit": audit,
                      "query_selected": sum(row["selection_strategy"] == "development_query" for row in selected),
                      "diversity_selected": sum(row["selection_strategy"] == "fixed_seed_diversity" for row in selected)}


def run(questions_path: Path, admitted_path: Path, corpus_path: Path, gold_path: Path,
        chroma_path: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a recorded source-selection experiment")
    questions = json.loads(questions_path.read_text())
    admitted = json.loads(admitted_path.read_text())
    corpus = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
    gold = [json.loads(line) for line in gold_path.read_text().splitlines() if line.strip()]
    if len(gold) != 30:
        raise ValueError("Expected the frozen 30-topic gold file")
    gold_groups = {title_group(row["topic"]) for row in gold}
    groups = _index_groups(chroma_path / "chroma.sqlite3")
    if sum(len(rows) for rows in groups.values()) > 21193:
        raise ValueError("Chroma v2 group count exceeds the frozen 21,193-passage index")
    collection = chromadb.PersistentClient(path=str(chroma_path)).get_collection(COLLECTION)
    if collection.count() != 21193:
        raise ValueError("Chroma v2 collection identity/count mismatch")
    tags = requests.get("http://127.0.0.1:11434/api/tags", timeout=10).json()["models"]
    embed_identity = next((row.get("digest") for row in tags
                           if str(row.get("name", "")).removesuffix(":latest") == EMBED_MODEL), None)
    if embed_identity != EMBED_DIGEST:
        raise ValueError("Pinned embedding model unavailable or digest mismatch")

    def embed(prompt: str) -> list[float]:
        response = requests.post("http://127.0.0.1:11434/api/embed",
                                 json={"model": EMBED_MODEL, "input": prompt}, timeout=120)
        response.raise_for_status()
        return response.json()["embeddings"][0]

    selected, trace = select_sources(questions, admitted, corpus, groups, collection, embed,
                                     gold_groups=gold_groups)
    out.mkdir(parents=True)
    inputs = {name: {"path": str(path), "sha256": sha(path.read_bytes())} for name, path in (
        ("development_questions", questions_path), ("admitted_24", admitted_path),
        ("frozen_cleaned_corpus", corpus_path), ("gold_exclusion_only", gold_path),
        ("chroma_v2_sqlite", chroma_path / "chroma.sqlite3"))}
    _write_new(out / "manifest.json", {
        "experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "command": sys.argv, "inputs": inputs, "chroma_collection": COLLECTION,
        "chroma_count": collection.count(), "embed_model": EMBED_MODEL, "embed_digest": embed_identity,
        "seed": SEED, "query_quota": QUERY_QUOTA, "diversity_quota": RANDOM_QUOTA,
        "gold_fields_used": ["topic for exclusion hash only"],
        "gold_fields_forbidden": ["expected_facts", "rubric_must_haves", "gold_reference"],
        "code_sha256": sha((ROOT / "tools/select_ontology_sources_v9.py").read_bytes()),
        "environment": {"python": sys.version, "platform": platform.platform()},
    })
    _write_new(out / "raw" / "query_trace.json", trace["query_trace"])
    _write_new(out / "raw" / "admission_audit.json", trace["admission_audit"])
    _write_new(out / "selected_sources.json", selected)
    _write_new(out / "summary.json", {
        "prior_admitted": len(admitted), "new_admitted_for_extraction": len(selected),
        "new_query_selected": trace["query_selected"], "new_fixed_seed_selected": trace["diversity_selected"],
        "authorship_unverified": len(selected), "claims_approved": 0,
        "batches_of_50": [len(selected[i:i + 50]) for i in range(0, len(selected), 50)],
        "status": "source selection only; extraction and claim validation pending",
    })
    return json.loads((out / "summary.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--admitted", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/cleaned/jasonlemkin_blog.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data/openai_ft/lemkin_gold_eval.jsonl")
    parser.add_argument("--chroma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.questions, args.admitted, args.corpus, args.gold, args.chroma, args.out), indent=2))
