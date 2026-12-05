"""Freeze the mixed-format raw-text plan. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLASSES = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/train_social_classes.jsonl"
TOKENIZER = (
    Path.home()
    / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
BOS, END, EOT, LIMIT = 128000, 128001, 128009, 16384
FULL_SOCIAL = {"original_argument", "authentic_question", "personal_anecdote"}
POLICY = (
    "One visit to every blog in the blog-only run. Social visits are capped at that same "
    "count, so blogs are half of the optimizer steps and almost all of the tokens. "
    "Every style-eligible LinkedIn post is kept. The remaining social slots go first to "
    "every X anecdote and question, then the rest are split equally between X arguments "
    "and X short observations with seed 42. Promotions, job ads, events, link pointers, "
    "reposts, and third-party quotations stay out. No document is repeated. One epoch, "
    "trainer shuffle seed 42."
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence(tokenizer, body: str) -> list[int]:
    content = tokenizer(body, add_special_tokens=False)["input_ids"]
    return [BOS, *content, END]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    assert tokenizer.convert_tokens_to_ids("<|end_of_text|>") == END
    blogs = []
    for row in read_jsonl(PRIOR):
        ids = row["input_ids"]
        if ids[0] != BOS or ids[-1] != END or len(ids) > LIMIT:
            raise RuntimeError(f"prior blog sequence changed: {row['id']}")
        blogs.append({
            "id": row["id"],
            "group_id": row.get("group_id"),
            "source": "blog",
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
            "split": "train",
            "content_class": "complete_article",
            "authorship": row.get("authorship"),
            "body_sha256": row.get("body_sha256"),
            "tokens": len(ids),
            "supervised_tokens": len(ids) - 1,
            "input_ids": ids,
        })
    bodies = {}
    for row in read_jsonl(ADMITTED):
        if row.get("source") in {"linkedin", "x"} and row.get("split") == "train":
            bodies[row["id"]] = row
    classes = list(read_jsonl(CLASSES))
    rejected = Counter()
    linkedin, anecdotes, questions, arguments, shorts = [], [], [], [], []
    for row in classes:
        if row.get("split") != "train" or row.get("source") not in {"linkedin", "x"}:
            continue
        if not row.get("style_eligible"):
            rejected[row.get("content_class") or "unknown"] += 1
            continue
        if row["source"] == "linkedin" and row["content_class"] in FULL_SOCIAL:
            linkedin.append(row)
        elif row["content_class"] == "personal_anecdote":
            anecdotes.append(row)
        elif row["content_class"] == "authentic_question":
            questions.append(row)
        elif row["content_class"] == "original_argument":
            arguments.append(row)
        elif row["content_class"] == "short_observation":
            shorts.append(row)
        else:
            rejected[row["content_class"]] += 1
    x_budget = len(blogs) - len(linkedin)
    reserved = anecdotes + questions
    if len(reserved) > x_budget:
        raise RuntimeError("X anecdotes and questions exceed the social visit cap")
    remain = x_budget - len(reserved)
    n_argument = (remain + 1) // 2
    n_short = remain // 2
    rng = random.Random(42)
    rng.shuffle(arguments)
    rng.shuffle(shorts)
    chosen = reserved + arguments[:n_argument] + shorts[:n_short]
    social_rows = []
    missing = []
    for row in linkedin + chosen:
        source = bodies.get(row["id"])
        body = None if source is None else source.get("body")
        if not isinstance(body, str) or not body.strip():
            missing.append(row["id"])
            continue
        ids = sequence(tokenizer, body)
        if ids[-1] != END or EOT in (ids[0], ids[-1]) or len(ids) > LIMIT:
            missing.append(row["id"])
            continue
        social_rows.append({
            "id": row["id"],
            "group_id": row.get("group_id"),
            "source": row["source"],
            "source_file": source.get("source_file"),
            "source_line": source.get("source_line"),
            "split": "train",
            "content_class": row["content_class"],
            "authorship": row.get("authorship"),
            "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "tokens": len(ids),
            "supervised_tokens": len(ids) - 1,
            "input_ids": ids,
        })
    rows = blogs + social_rows
    by_source = Counter(row["source"] for row in rows)
    by_class = Counter((row["source"], row["content_class"]) for row in rows)
    tokens = Counter()
    for row in rows:
        tokens[row["source"]] += row["supervised_tokens"]
    total_tokens = sum(tokens.values())
    out = EXP / "config" / "train_sequences.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    plan = {
        "status": "PASS" if rows and not missing and max(row["tokens"] for row in rows) <= LIMIT else "FAIL",
        "policy": POLICY,
        "seed": 42,
        "epoch": 1,
        "documents": len(rows),
        "visits_by_source": dict(by_source),
        "supervised_tokens_by_source": dict(tokens),
        "token_proportion_by_source": {key: value / total_tokens for key, value in tokens.items()},
        "classes": {f"{source}:{name}": count for (source, name), count in sorted(by_class.items())},
        "rejected_style_ineligible": dict(rejected),
        "x_visit_budget": x_budget,
        "x_arguments_kept": n_argument,
        "short_observation_available": len(shorts),
        "short_observation_kept": n_short,
        "missing_bodies": missing,
        "max_tokens": max(row["tokens"] for row in rows),
        "tokens": sum(row["tokens"] for row in rows),
        "supervised_tokens": total_tokens,
        "optimizer_steps_expected": (len(rows) + 15) // 16,
        "blog_visit_share": by_source["blog"] / len(rows),
        "boundary": {"bos": BOS, "end_of_text": END, "not_used": EOT},
        "dataset_sha256": sha256_file(out),
        "prior_blog_sequences_sha256": sha256_file(PRIOR),
        "class_file_sha256": sha256_file(CLASSES),
        "admitted_sha256": sha256_file(ADMITTED),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "dataset.json").write_text(json.dumps({
        "status": plan["status"],
        "documents": plan["documents"],
        "tokens": plan["tokens"],
        "supervised_tokens": plan["supervised_tokens"],
        "over_limit": 0 if plan["max_tokens"] <= LIMIT else 1,
        "source": str(ADMITTED),
        "source_sha256": plan["admitted_sha256"],
    }, indent=2) + "\n", encoding="utf-8")
    (EXP / "config" / "training_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: plan[key] for key in (
        "status", "documents", "visits_by_source", "supervised_tokens_by_source",
        "token_proportion_by_source", "classes", "x_visit_budget",
        "x_arguments_kept", "short_observation_kept", "blog_visit_share",
        "optimizer_steps_expected", "max_tokens", "missing_bodies",
    )}, indent=2))


if __name__ == "__main__":
    main()
