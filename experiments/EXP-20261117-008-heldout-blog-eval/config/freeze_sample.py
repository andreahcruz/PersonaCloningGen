"""Verify the recovered blogs against both training manifests and freeze the eval sample.

Does not generate or train.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
RECOVERED = ROOT / "experiments/EXP-20261117-007-prompt-overlap-audit/RECOVERABLE_BLOGS.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TRAIN_250 = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TRAIN_006 = ROOT / "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.casefold())


def trigrams(text: str) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[index:index + 3]) for index in range(len(tokens) - 2)}


def jaccard(left: str, right: str) -> float:
    a, b = set(words(left)), set(words(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> None:
    recovered = list(read_jsonl(RECOVERED))
    line_of = {}
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog":
            line_of[row["id"]] = row["source_line"]
    cleaned = {}
    for index, row in enumerate(read_jsonl(CLEAN), start=1):
        cleaned[index] = row
    bodies = {}
    for row in recovered:
        source = cleaned[line_of[row["id"]]]
        body = source.get("content") or ""
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest != row["body_sha256"]:
            raise RuntimeError(f"hash changed for {row['id']}")
        bodies[row["id"]] = body

    trained_ids = set()
    trained_families = set()
    trained_hashes = set()
    trained_tasks = defaultdict(set)
    train_bodies = []
    train_body_ids = []
    for path in (TRAIN_250, TRAIN_006):
        for row in read_jsonl(path):
            source_id = row.get("source_document_id")
            trained_ids.add(source_id)
            if row.get("group_id"):
                trained_families.add(row["group_id"])
            if row.get("source_sha256"):
                trained_hashes.add(row["source_sha256"])
            if row.get("target_sha256"):
                trained_hashes.add(row["target_sha256"])
            trained_tasks[source_id].add(row.get("task"))
            if row.get("source") == "blog" and row.get("task") == "complete_article":
                train_bodies.append(row["output"])
                train_body_ids.append(f"{path.parent.name}:{source_id}")

    gold_topics = [row["topic"] for row in read_jsonl(GOLD)]
    hv = HashingVectorizer(n_features=2**18, alternate_sign=False, ngram_range=(3, 3), binary=True, norm="l2", dtype=np.float32)
    matrix = hv.transform(train_bodies)
    queries = hv.transform(bodies[row["id"]] for row in recovered)
    hashed = (queries @ matrix.T).tocsr()
    train_tri = {}

    def train_trigram(index: int) -> set[str]:
        if index not in train_tri:
            train_tri[index] = trigrams(train_bodies[index])
        return train_tri[index]

    eligible = []
    quarantined = []
    for query_index, row in enumerate(recovered):
        reasons = []
        if row["id"] in trained_ids:
            reasons.append("source_id_in_training:" + ",".join(sorted(trained_tasks[row["id"]])))
        if row["group_id"] in trained_families:
            reasons.append("family_in_training")
        if row["body_sha256"] in trained_hashes:
            reasons.append("hash_in_training")
        best = 0.0
        best_id = None
        for column, value in zip(hashed[query_index].indices, hashed[query_index].data):
            if value < 0.78:
                continue
            left, right = trigrams(bodies[row["id"]]), train_trigram(int(column))
            score = len(left & right) / math.sqrt(len(left) * len(right)) if left and right else 0.0
            if score > best:
                best = score
                best_id = train_body_ids[int(column)]
        if best >= 0.75:
            reasons.append(f"near_duplicate:{best_id}:{best:.3f}")
        gold_hits = [{"topic": topic, "jaccard": round(jaccard(row["title"] or "", topic), 3)} for topic in gold_topics if jaccard(row["title"] or "", topic) >= 0.5]
        if gold_hits:
            reasons.append("october_gold_topic")
        record = {
            "id": row["id"],
            "group_id": row["group_id"],
            "body_sha256": row["body_sha256"],
            "title": row["title"],
            "historical_split": row["historical_split"],
            "stratum": "dear_saastr" if (row["title"] or "").lower().startswith("dear saastr") else "conventional",
            "body_words": row["body_words"],
            "nearest_training_cosine": round(best, 3),
            "gold_topic_hits": gold_hits,
            "quarantine_reasons": reasons,
        }
        if reasons:
            quarantined.append(record)
        else:
            eligible.append(record)

    def take(stratum: str, count: int, used_families: set[str]) -> list[dict]:
        pool = [row for row in eligible if row["stratum"] == stratum and row["group_id"] not in used_families]
        pool.sort(key=lambda row: row["body_words"])
        buckets = [[] for _ in range(4)]
        if pool:
            for index, row in enumerate(pool):
                buckets[min(3, index * 4 // len(pool))].append(row)
        for bucket in buckets:
            bucket.sort(key=lambda row: hashlib.sha256(f"eval-sample-v1|{row['id']}".encode()).hexdigest())
        chosen = []
        while len(chosen) < count and any(buckets):
            for bucket in buckets:
                while bucket and bucket[0]["group_id"] in used_families:
                    bucket.pop(0)
                if bucket and len(chosen) < count:
                    row = bucket.pop(0)
                    chosen.append(row)
                    used_families.add(row["group_id"])
        return chosen

    used_families: set[str] = set()
    dear = take("dear_saastr", 40, used_families)
    conventional = take("conventional", 40, used_families)
    chosen_ids = {row["id"] for row in dear + conventional}
    sample = []
    for stratum_rows in (dear, conventional):
        for index, row in enumerate(stratum_rows):
            instruction = f"Write a blog post in the style of Jason Lemkin about: {row['title'].strip()}"
            sample.append({
                **{key: row[key] for key in ("id", "group_id", "body_sha256", "title", "historical_split", "stratum", "body_words")},
                "prompt_id": f"{row['stratum']}_{index + 1:02d}",
                "instruction": instruction,
                "seed": 8100 + len(sample) * 17,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.15,
                "max_new_tokens": 2008,
                "retrieval": False,
            })
    # Recompute seeds after both strata are ordered so the seed depends only on final order.
    for index, row in enumerate(sample):
        row["seed"] = 8100 + index * 17
        row["sample_index"] = index

    EXP.joinpath("raw").mkdir(exist_ok=True)
    EXP.joinpath("metrics").mkdir(exist_ok=True)
    with (EXP / "FROZEN_EVALUATION_SAMPLE.jsonl").open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "raw/quarantined_recovered.jsonl").open("w", encoding="utf-8") as handle:
        for row in quarantined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "raw/eligible_heldout.jsonl").open("w", encoding="utf-8") as handle:
        for row in eligible:
            row = dict(row)
            row["in_generation_sample"] = row["id"] in chosen_ids
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "recovered": len(recovered),
        "eligible": len(eligible),
        "quarantined": len(quarantined),
        "quarantine_reasons": dict(Counter(reason.split(":")[0] for row in quarantined for reason in row["quarantine_reasons"])),
        "eligible_by_stratum": dict(Counter(row["stratum"] for row in eligible)),
        "sample_dear": len(dear),
        "sample_conventional": len(conventional),
        "sample_families": len({row["group_id"] for row in sample}),
        "dear_shortfall": max(0, 40 - len(dear)),
        "conventional_shortfall": max(0, 40 - len(conventional)),
        "gold_flags_in_recovered": sum(bool(row["gold_topic_hits"]) for row in quarantined),
        "training_complete_bodies_screened": len(train_bodies),
        "max_nearest_training_cosine": max(row["nearest_training_cosine"] for row in eligible),
    }
    (EXP / "metrics/heldout_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
