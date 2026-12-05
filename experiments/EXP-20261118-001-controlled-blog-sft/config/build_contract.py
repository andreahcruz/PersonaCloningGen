"""Freeze the train-only blog contract. Does not train."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
from host_finetune.relabel_continuations import previous_quote, render_instruction  # noqa: E402
from pilot_contract import canonical  # noqa: E402
from repair import derive  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
RECOVERED = ROOT / "experiments/EXP-20261117-007-prompt-overlap-audit/RECOVERABLE_BLOGS.jsonl"
PATTERN = (
    "complete_article", "complete_article", "opening", "complete_article", "continuation",
    "complete_article", "opening", "complete_article", "complete_article", "continuation",
    "complete_article", "opening", "complete_article", "continuation", "complete_article", "opening",
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def trigrams(text: str) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[index:index + 3]) for index in range(len(tokens) - 2)}


def is_roundup(row: dict) -> bool:
    title = (row.get("title") or "").lower()
    return "session" in title and ("top 10" in title or "most popular" in title)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratum(title: str) -> str:
    return "dear_saastr" if (title or "").lower().startswith("dear saastr") else "conventional"


def sample_rows(pool: list[dict], count: int, used: set[str]) -> list[dict]:
    pool = [row for row in pool if row["group_id"] not in used]
    pool.sort(key=lambda row: row["body_words"])
    buckets = [[] for _ in range(4)]
    for index, row in enumerate(pool):
        buckets[min(3, index * 4 // len(pool))].append(row)
    for bucket in buckets:
        bucket.sort(key=lambda row: hashlib.sha256(f"controlled-blog-v1|{row['id']}".encode()).hexdigest())
    chosen = []
    while len(chosen) < count and any(buckets):
        for bucket in buckets:
            while bucket and bucket[0]["group_id"] in used:
                bucket.pop(0)
            if bucket and len(chosen) < count:
                row = bucket.pop(0)
                chosen.append(row)
                used.add(row["group_id"])
    return chosen


def main() -> None:
    blogs = [row for row in read_jsonl(LEDGER) if row.get("source") == "blog"]
    by_id = {row["id"]: row for row in blogs}
    line_of = {row["id"]: row["source_line"] for row in blogs}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    recovered_ids = {row["id"] for row in read_jsonl(RECOVERED)}
    bodies = {}
    for row in blogs:
        body = cleaned[line_of[row["id"]]].get("content") or ""
        if hashlib.sha256(body.encode()).hexdigest() != row["body_sha256"]:
            raise RuntimeError(f"hash mismatch {row['id']}")
        bodies[row["id"]] = body

    def eligible(row: dict) -> bool:
        return row.get("disposition") == "admitted" or row["id"] in recovered_ids

    records = []
    for row in blogs:
        if not eligible(row) or is_roundup(row) or row.get("split") not in {"train", "validation", "test"}:
            continue
        if row.get("authorship") != "ordinary_source_record" or not row.get("group_id"):
            continue
        records.append(row)
    by_split = defaultdict(list)
    for row in records:
        by_split[row["split"]].append(row)
    holdout_ids = [row["id"] for row in by_split["validation"] + by_split["test"]]
    train_ids = [row["id"] for row in by_split["train"]]
    hv = HashingVectorizer(n_features=2**18, alternate_sign=False, ngram_range=(3, 3), binary=True, norm="l2", dtype=np.float32)
    hold_matrix = hv.transform(bodies[item] for item in holdout_ids)
    train_matrix = hv.transform(bodies[item] for item in train_ids)
    cross = (train_matrix @ hold_matrix.T).tocsr()
    blocked = {}
    hold_tri = {}
    for index, source_id in enumerate(train_ids):
        best = 0.0
        match = None
        for column, value in zip(cross[index].indices, cross[index].data):
            if value < 0.78:
                continue
            if int(column) not in hold_tri:
                hold_tri[int(column)] = trigrams(bodies[holdout_ids[int(column)]])
            left = trigrams(bodies[source_id])
            right = hold_tri[int(column)]
            score = len(left & right) / math.sqrt(len(left) * len(right)) if left and right else 0
            if score > best:
                best = score
                match = holdout_ids[int(column)]
        if best >= 0.8:
            blocked[source_id] = {"holdout_id": match, "cosine": round(best, 3)}
    kept = [row for row in by_split["train"] if row["id"] not in blocked]
    within = (hv.transform(bodies[row["id"]] for row in kept) @ hv.transform(bodies[row["id"]] for row in kept).T).tocsr()
    drop_within = {}
    tri_cache = {}
    for left in range(len(kept)):
        for column, value in zip(within[left].indices, within[left].data):
            right = int(column)
            if right <= left or value < 0.78:
                continue
            for cursor in (left, right):
                if cursor not in tri_cache:
                    tri_cache[cursor] = trigrams(bodies[kept[cursor]["id"]])
            score = len(tri_cache[left] & tri_cache[right]) / math.sqrt(len(tri_cache[left]) * len(tri_cache[right]))
            if score < 0.8:
                continue
            loser = left if len(words(bodies[kept[left]["id"]])) <= len(words(bodies[kept[right]["id"]])) else right
            drop_within[kept[loser]["id"]] = {"kept": kept[right if loser == left else left]["id"], "cosine": round(score, 3)}
    train = [row for row in kept if row["id"] not in drop_within]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)
    tokenizer.model_max_length = 10**9
    spans = {row["id"]: {task: (start, end) for task, start, end in derive(bodies[row["id"]])} for row in train}
    opening_ids = [row["id"] for row in sorted(train, key=lambda item: hashlib.sha256(f"opening|{item['id']}".encode()).hexdigest()) if "opening" in spans[row["id"]]]
    continuation_ids = [row["id"] for row in sorted(train, key=lambda item: hashlib.sha256(f"continuation|{item['id']}".encode()).hexdigest()) if "continuation" in spans[row["id"]]]
    opening_ids = opening_ids[: int(len(train) * 0.5 + 0.5)]
    continuation_ids = continuation_ids[: int(len(train) * 0.375 + 0.5)]

    def make(row: dict, task: str) -> dict:
        body = bodies[row["id"]]
        if task == "complete_article":
            instruction, output = row["instruction"], body.strip()
        else:
            start, end = spans[row["id"]][task]
            output = body[start:end].strip()
            instruction = render_instruction("blog", row["topic"], "" if task == "opening" else previous_quote(body[:start].rstrip()), task == "opening")
        coded = canonical(tokenizer, {"instruction": instruction, "input": "", "output": output, "document_id": row["id"]})
        if len(coded["input_ids"]) > 16384:
            raise RuntimeError(f"{row['id']} exceeds 16384")
        return {
            "source_document_id": row["id"],
            "group_id": row["group_id"],
            "split": "train",
            "source": "blog",
            "task": task,
            "stratum": stratum(row.get("title") or ""),
            "origin": "recovered_title_overlap" if row["id"] in recovered_ids else "originally_admitted",
            "instruction": instruction,
            "input": "",
            "output": output,
            "body_sha256": row["body_sha256"],
            "sequence_tokens": len(coded["input_ids"]),
            "supervised_tokens": coded["supervised"],
        }

    queues = {
        "complete_article": [make(row, "complete_article") for row in sorted(train, key=lambda item: item["id"])],
        "opening": [make(by_id[item], "opening") for item in opening_ids],
        "continuation": [make(by_id[item], "continuation") for item in continuation_ids],
    }
    cursors = Counter()
    visits = []
    while any(cursors[task] < len(queues[task]) for task in queues):
        for task in PATTERN:
            if cursors[task] < len(queues[task]):
                visits.append(queues[task][cursors[task]])
                cursors[task] += 1
    for index, row in enumerate(visits):
        row["visit_index"] = index
        row["optimizer_step"] = index // 16
    steps = math.ceil(len(visits) / 16)
    warmup = math.ceil(steps * 0.03)
    eval_steps = [step for step in (50, 100, 150, 200) if step < steps] + [steps]
    (EXP / "raw").mkdir(exist_ok=True)
    manifest = EXP / "FROZEN_TRAINING_MANIFEST.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in visits:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    def take_split(split: str) -> list[dict]:
        chosen = []
        families = set()
        for name in ("dear_saastr", "conventional"):
            pool = [row for row in by_split[split] if stratum(row.get("title") or "") == name]
            if pool:
                chosen.extend(sample_rows([{
                    "id": row["id"], "group_id": row["group_id"], "body_words": len(words(bodies[row["id"]])),
                    "title": row.get("title"), "body_sha256": row["body_sha256"], "stratum": name, "split": split,
                } for row in pool], min(16, len(pool)), families))
        return chosen

    val_rows = take_split("validation")
    test_rows = take_split("test")
    if set(row["group_id"] for row in val_rows) & set(row["group_id"] for row in train):
        raise RuntimeError("validation family leaked into training")
    if set(row["group_id"] for row in test_rows) & set(row["group_id"] for row in train):
        raise RuntimeError("test family leaked into training")

    def write_sample(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for index, row in enumerate(rows):
                handle.write(json.dumps({
                    **row,
                    "prompt_id": f"{row['split']}_{row['stratum']}_{index + 1:02d}",
                    "instruction": f"Write a blog post in the style of Jason Lemkin about: {(row['title'] or '').strip()}",
                    "seed": 9100 + index * 17,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "repetition_penalty": 1.15,
                    "max_new_tokens": 2008,
                }, ensure_ascii=False) + "\n")

    write_sample(EXP / "FROZEN_VALIDATION_SAMPLE.jsonl", val_rows)
    write_sample(EXP / "FROZEN_TEST_SAMPLE.jsonl", test_rows)
    included = [{
        "id": row["id"], "group_id": row["group_id"], "split": "train", "title": row.get("title"),
        "body_sha256": row["body_sha256"], "origin": "recovered_title_overlap" if row["id"] in recovered_ids else "originally_admitted",
        "stratum": stratum(row.get("title") or ""),
    } for row in train]
    excluded = []
    for source_id, info in blocked.items():
        excluded.append({"id": source_id, "reason": "near_duplicate_of_holdout", **info})
    for source_id, info in drop_within.items():
        excluded.append({"id": source_id, "reason": "near_duplicate_within_train", **info})
    with (EXP / "raw/included_train.jsonl").open("w", encoding="utf-8") as handle:
        for row in included:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "raw/excluded_train_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in excluded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = Counter()
    stratum_tokens = Counter()
    for row in visits:
        tokens[row["task"]] += row["supervised_tokens"]
        if row["task"] == "complete_article":
            stratum_tokens[row["stratum"]] += row["supervised_tokens"]
    schedule = {
        "frozen_before_training": True,
        "train_documents": len(train),
        "train_families": len({row["group_id"] for row in train}),
        "added_by_title_overlap_rule": sum(row["id"] in recovered_ids for row in train),
        "visits_by_task": dict(Counter(row["task"] for row in visits)),
        "supervised_tokens_by_task": dict(tokens),
        "complete_tokens_by_stratum": dict(stratum_tokens),
        "visit_count": len(visits),
        "optimizer_steps": steps,
        "warmup_steps": warmup,
        "gradient_accumulation_steps": 16,
        "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine",
        "eval_steps": eval_steps,
        "save_steps": 25,
        "longest_sequence_tokens": max(row["sequence_tokens"] for row in visits),
        "manifest_sha256": sha256_file(manifest),
        "blocked_holdout_near_duplicates": len(blocked),
        "dropped_within_train": len(drop_within),
        "validation_prompts": len(val_rows),
        "test_prompts": len(test_rows),
        "validation_by_stratum": dict(Counter(row["stratum"] for row in val_rows)),
        "test_by_stratum": dict(Counter(row["stratum"] for row in test_rows)),
    }
    (EXP / "config/schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(schedule, indent=2))


if __name__ == "__main__":
    main()
