"""Build the authentic SFT mixture and a separate synthetic file. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 2048
THEMES = [
    ("founder-led sales", ("founder", "sales", "selling", "quota", "outbound")),
    ("hiring a VP", ("hire", "hiring", "vp ", "cro", "head of sales")),
    ("customer retention", ("retention", "nrr", "churn", "renew")),
    ("pricing", ("pricing", "price", "acv", "discount")),
    ("fundraising", ("fundrais", "series ", "investor", "venture")),
    ("first customers", ("first customer", "first 10", "first customers", "early customer")),
    ("AI in B2B software", (" ai", "gpt", "llm", "artificial")),
]
CAPS = {"complete_article": 120, "opening": 160, "continuation": 80}


def excluded_groups() -> set[str]:
    groups = set()
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                groups.add(str(row["group_id"]))
    return groups


def theme_for(text: str) -> tuple[str, str] | None:
    folded = f" {text.casefold()} "
    scored = []
    for label, keys in THEMES:
        hits = sum(1 for key in keys if key in folded)
        if hits:
            scored.append((hits, label))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    return scored[0][1], "closed_vocabulary_unique_keyword"


def render_len(tokenizer, instruction: str, output: str, system: str = "") -> int | None:
    messages = [{"role": "user", "content": instruction}] if not system else [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(output, add_special_tokens=False)["input_ids"] + [128009]
    total = len(prompt_ids) + len(answer_ids)
    if total > LIMIT:
        return None
    return total


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    blocked = excluded_groups()
    rng = random.Random(29865)
    pool: dict[str, list[dict]] = {}
    seen_groups = set()
    dropped_long = Counter()
    dropped_blocked = 0
    with EXEC.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            group = str(row.get("group_id") or "")
            if group in blocked:
                dropped_blocked += 1
                continue
            task = str(row.get("task") or "")
            instruction = row.get("instruction") or ""
            output = row.get("output") or ""
            if not instruction or not output:
                continue
            if render_len(tokenizer, instruction, output) is None:
                dropped_long[task] += 1
                continue
            seen_groups.add(group)
            pool.setdefault(task, []).append(row)
    selected = []
    for task, rows in pool.items():
        rng.shuffle(rows)
        cap = CAPS.get(task, len(rows))
        chosen = rows[:cap]
        for row in chosen:
            selected.append({
                "id": f"preserve-{task}-{row.get('row_id', len(selected))}",
                "category": "preservation",
                "task": task,
                "medium": row.get("source") or row.get("medium"),
                "group_id": row.get("group_id"),
                "instruction": row["instruction"],
                "output": row["output"],
                "system": "",
                "topic": None,
                "topic_method": None,
                "context_condition": "none",
                "target_origin": "authentic",
                "required": [],
            })
            if task == "complete_short":
                found = theme_for(row["output"])
                prompt = row["instruction"]
                if found and prompt.startswith("Write an X"):
                    label, method = found
                    medium_name = "x"
                    topic_instruction = f"Write an X post in the style of Jason Lemkin about: {label}"
                elif found and prompt.startswith("Write a LinkedIn"):
                    label, method = found
                    medium_name = "linkedin"
                    topic_instruction = f"Write a LinkedIn post in the style of Jason Lemkin about: {label}"
                else:
                    found = None
                if found and render_len(tokenizer, topic_instruction, row["output"]) is not None:
                        selected.append({
                            "id": f"topic-{row.get('row_id', len(selected))}",
                            "category": "topic",
                            "task": task,
                            "medium": medium_name.lower(),
                            "group_id": row.get("group_id"),
                            "instruction": topic_instruction,
                            "output": row["output"],
                            "system": "",
                            "topic": label,
                            "topic_method": method,
                            "topic_string_in_target": label.casefold() in row["output"].casefold(),
                            "context_condition": "none",
                            "target_origin": "authentic",
                            "required": [],
                        })
    format_note = "Empirical length note, optional. Do not quote this note. Stop when the post is finished."
    extras = []
    for row in selected:
        if row["category"] == "preservation" and row["task"] == "complete_short" and len(extras) < 200:
            if render_len(tokenizer, row["instruction"], row["output"], format_note) is None:
                continue
            extras.append({**row, "id": row["id"] + "-optional-format", "category": "optional_context", "system": format_note, "context_condition": "optional_format"})
    selected.extend(extras)
    synthetic = []
    companies = [("Northwind Relay", "12", "18"), ("Blue Harbor Analytics", "7", "11"), ("Kestrel Road", "4", "9")]
    for name, low, high in companies:
        for value in (low, high):
            fact = f"{name} has ${value} million ARR."
            for medium, instruction in (
                ("x", f"Write an X post in the style of Jason Lemkin about: {name}'s ARR. Use the supplied figure."),
                ("linkedin", f"Write a LinkedIn post in the style of Jason Lemkin about: {name}'s ARR. Use the supplied figure."),
            ):
                output = f"{name} is at ${value} million ARR. That is the figure to use, not a round number from memory."
                synthetic.append({
                    "id": f"synthetic-{name}-{value}-{medium}",
                    "category": "synthetic_context",
                    "medium": medium,
                    "instruction": instruction,
                    "output": output,
                    "system": "User-supplied figure. It is required.\n" + fact,
                    "target_origin": "synthetic",
                    "required": [f"${value} million"],
                    "context_condition": "required_fact",
                })
    destination = EXP / "raw/authentic.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    (EXP / "raw/synthetic.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in synthetic), encoding="utf-8")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    counts = Counter(row["category"] for row in selected)
    topics = Counter(row["topic"] for row in selected if row.get("topic"))
    manifest = {
        "authentic_sha256": digest,
        "authentic_rows": len(selected),
        "synthetic_rows": len(synthetic),
        "category_counts": dict(counts),
        "topic_counts": dict(topics),
        "topic_rows_whose_label_appears_in_the_target": sum(1 for row in selected if row.get("topic_string_in_target")),
        "unique_groups_seen_before_cap": len(seen_groups),
        "dropped_blocked_rows": dropped_blocked,
        "dropped_over_length": dict(dropped_long),
        "sequence_limit": LIMIT,
        "excluded_frozen_group_count": len(blocked),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
