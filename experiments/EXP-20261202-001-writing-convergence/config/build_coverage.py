"""Build one coverage-pass curriculum from the eligible admitted corpus.

Joint persona, guided, and style rows stay. Eligible X and LinkedIn posts
outside that sample are added as ordinary persona rows. Topic rows require a
taxonomy anchor. Dense rows drop near-copies. Realization rows are capped and
marked as target-derived.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from taxonomy import TAXONOMY

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
DENSE = EXP / "raw/dense_pairs.jsonl"
WORD = re.compile(r"[A-Za-z0-9']+")
URL = re.compile(r"https?://\S+|pic\.twitter\.com/\S+", re.I)
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)
PROMO = (
    "join us!!", "great lineup", "speakers & content", "sign up asap", "register now",
    "saastr annual", "saastr europa", "best in saas", "come to london",
)
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was", "but",
    "have", "has", "not", "its", "it's", "our", "their", "they", "them", "what", "when", "who",
    "how", "why", "all", "can", "will", "just", "about", "into", "than", "then", "also", "more",
    "most", "some", "any", "out", "one", "two", "per", "year", "years",
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def holdout(group_id: str) -> bool:
    if not group_id:
        return False
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 40 == 0


def words(text: str) -> list[str]:
    return WORD.findall(URL.sub(" ", text or ""))


def padded(text: str) -> str:
    return " " + " ".join((text or "").casefold().split()) + " "


def topic_label(text: str) -> str | None:
    folded = padded(text)
    if any(phrase in folded for phrase in PROMO):
        return None
    hits: list[tuple[int, str]] = []
    for item in TAXONOMY:
        if not item["use"]:
            continue
        for anchor in item["anchors"]:
            needle = " ".join(anchor.casefold().split())
            if f" {needle} " in folded:
                hits.append((len(needle), item["label"]))
    if not hits:
        return None
    hits.sort(reverse=True)
    best_len, best = hits[0]
    rivals = {label for length, label in hits if label != best and length >= best_len - 3}
    if rivals:
        return None
    return best


def content_words(text: str) -> list[str]:
    return [word for word in words(text.casefold()) if word not in STOP and len(word) > 2]


def near_copy(context: str, output: str) -> bool:
    left = content_words(context)
    right = " " + " ".join(content_words(output)) + " "
    for index in range(0, max(0, len(left) - 7)):
        gram = " " + " ".join(left[index:index + 8]) + " "
        if gram in right:
            return True
    return False


def context_text(messages: list[dict]) -> str:
    return "\n".join(message.get("content") or "" for message in messages if message.get("role") == "user")


def main() -> None:
    frozen = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
            frozen.add(str(row["group_id"]))
    eligible = {}
    dropped = Counter()
    for row in read_jsonl(ADMITTED):
        source = row.get("source")
        if row.get("split") != "train" or source not in {"x", "linkedin", "blog"}:
            continue
        if row.get("disposition") not in {None, "admitted"}:
            dropped["disposition"] += 1
            continue
        group = str(row.get("group_id") or "")
        if group in frozen:
            dropped[f"frozen:{source}"] += 1
            continue
        if holdout(group):
            dropped[f"holdout:{source}"] += 1
            continue
        floor = 80 if source == "blog" else 40 if source == "linkedin" else 12
        if len(words(row.get("body") or "")) < floor:
            dropped[f"short:{source}"] += 1
            continue
        eligible[row["id"]] = row

    kept = []
    seen = set()
    joint_social = set()
    for row in read_jsonl(JOINT):
        if row.get("kind") not in {"persona", "guided", "style"}:
            continue
        if row.get("medium") not in {"blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin"}:
            continue
        kept.append(row)
        seen.add(row.get("source_document_id"))
        if row.get("kind") == "persona" and row.get("medium") in {"x", "linkedin"}:
            joint_social.add(row.get("source_document_id"))

    added = Counter()
    labeled = Counter()
    unlabeled = Counter()
    for doc_id, row in eligible.items():
        if row["source"] not in {"x", "linkedin"}:
            continue
        label = topic_label(row.get("body") or "")
        if label is None:
            unlabeled[row["source"]] += 1
        else:
            labeled[label] += 1
        if doc_id in joint_social:
            continue
        instruction = row.get("instruction") or ""
        body = row.get("body") or ""
        if not instruction.startswith("Write an ") and not instruction.startswith("Write a "):
            dropped["instruction"] += 1
            continue
        kept.append({
            "id": f"persona-{doc_id}",
            "kind": "persona",
            "medium": row["source"],
            "task": "complete_short",
            "topic": None,
            "messages": [{"role": "user", "content": instruction}],
            "output": body,
            "source_document_id": doc_id,
            "group_id": row.get("group_id"),
            "origin": "admitted_train_outside_joint_sample",
        })
        added[row["source"]] += 1
        if label is None:
            continue
        prompt = instruction.split("about:", 1)[0] + "about: " + label
        kept.append({
            "id": f"topic-{doc_id}",
            "kind": "topic",
            "medium": row["source"],
            "task": "complete_short",
            "topic": label,
            "messages": [{"role": "user", "content": prompt}],
            "output": body,
            "source_document_id": doc_id,
            "group_id": row.get("group_id"),
            "origin": "anchor_label_on_admitted_post",
        })

    # Topic rows for posts already in the joint sample.
    for doc_id in list(joint_social):
        row = eligible.get(doc_id)
        if row is None:
            continue
        label = topic_label(row.get("body") or "")
        if label is None:
            continue
        instruction = row.get("instruction") or ""
        prompt = instruction.split("about:", 1)[0] + "about: " + label
        kept.append({
            "id": f"topic-{doc_id}",
            "kind": "topic",
            "medium": row["source"],
            "task": "complete_short",
            "topic": label,
            "messages": [{"role": "user", "content": prompt}],
            "output": row.get("body") or "",
            "source_document_id": doc_id,
            "group_id": row.get("group_id"),
            "origin": "anchor_label_on_joint_post",
        })

    dense_kept = 0
    dense_dropped = 0
    for row in read_jsonl(DENSE):
        if near_copy(context_text(row.get("messages") or []), row.get("output") or ""):
            dense_dropped += 1
            continue
        kept.append(row)
        dense_kept += 1

    realization = 0
    for row in list(kept):
        if realization >= 120:
            break
        if row.get("kind") != "persona" or row.get("medium") != "blog":
            continue
        amounts = []
        for match in AMOUNT.finditer(row.get("output") or ""):
            value = " ".join(match.group(0).split())
            if value not in amounts:
                amounts.append(value)
        if len(amounts) < 2:
            continue
        user = context_text(row.get("messages") or [])
        note = "Use these supplied figures. Do not invent different figures: " + "; ".join(amounts[:8])
        kept.append({
            "id": f"realization-{row.get('id')}",
            "kind": "realization",
            "medium": "blog",
            "task": row.get("task"),
            "topic": None,
            "messages": [{"role": "user", "content": user + "\n\n" + note}],
            "output": row.get("output"),
            "source_document_id": row.get("source_document_id"),
            "group_id": row.get("group_id"),
            "origin": "target_derived_figures_not_independent_retrieval",
        })
        realization += 1

    # Cap AI topic rows so the topic pool is not half one subject.
    # The underlying posts remain persona rows and are still visited.
    ai_rows = [row for row in kept if row.get("kind") == "topic" and row.get("topic") == "AI adoption"]
    other_topic = [row for row in kept if row.get("kind") == "topic" and row.get("topic") != "AI adoption"]
    other_tokens = sum(len(words(row.get("output") or "")) for row in other_topic) or 1
    ai_rows.sort(key=lambda row: len(words(row.get("output") or "")))
    allowed = []
    ai_tokens = 0
    for row in ai_rows:
        tokens = len(words(row.get("output") or ""))
        if (ai_tokens + tokens) / (other_tokens + ai_tokens + tokens) <= 0.25:
            allowed.append(row["id"])
            ai_tokens += tokens
    allowed_ids = set(allowed)
    before = len(kept)
    kept = [
        row for row in kept
        if not (row.get("kind") == "topic" and row.get("topic") == "AI adoption" and row["id"] not in allowed_ids)
    ]
    destination = EXP / "raw/coverage_curriculum.jsonl"
    with destination.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "rows": len(kept),
        "removed_ai_topic_rows": before - len(kept),
        "added_social_persona": dict(added),
        "topic_labels_before_cap": dict(labeled),
        "topic_labels_kept": dict(Counter(row.get("topic") for row in kept if row.get("kind") == "topic")),
        "unlabeled_social": dict(unlabeled),
        "dense_kept": dense_kept,
        "dense_near_copy_dropped": dense_dropped,
        "realization_rows": realization,
        "joint_rows_reused": sum(1 for row in kept if row.get("origin") is None),
        "kinds": dict(Counter(row.get("kind") for row in kept)),
        "media": dict(Counter(row.get("medium") for row in kept)),
        "dropped": dict(dropped),
        "eligible_documents": len(eligible),
        "lightrag_supervision": "not constructed; inference evaluation remains",
    }
    (EXP / "metrics/coverage_curriculum.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
