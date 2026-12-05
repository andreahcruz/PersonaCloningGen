"""Build the joint curriculum. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
LIMIT = 4096
AMOUNT = re.compile(r"\$\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|m|b))?", re.I)
PERCENT = re.compile(r"\d+(?:\.\d+)?%")
THEMES = [
    ("founder-led sales", ("founder", "sales", "selling", "quota", "outbound")),
    ("hiring a VP", ("hire", "hiring", "vp ", "cro", "head of sales")),
    ("customer retention", ("retention", "nrr", "churn", "renew")),
    ("pricing", ("pricing", "price", "acv", "discount")),
    ("fundraising", ("fundrais", "series ", "investor", "venture")),
    ("AI in B2B software", (" ai", "gpt", "llm", "artificial")),
]
BANNED = ("vesper", "ashwick", "pellucid", "redcedar", "northwind", "brindle", "calden", "kestrel")
COMPANIES = [
    "Halden Meter", "Quill and Quota", "Sable Relay", "Orchard Ledger", "Nimbus Cartage",
    "Farrow Signal", "Kindling Analytics", "Marrow Street", "Plover Systems", "Yarrow Cloud",
    "Tinderbox Metrics", "Lowell Harbor", "Greer Circuit", "Anvil Post", "Cinder Route",
    "Hearthline", "Bramble Works", "Osprey Ledger", "Quarry Mail", "Lumen Yard",
    "Saltbox AI", "Wicket Road", "Dunlin Software", "Parlor Metrics",
]
CITIES = ["Boise", "Tulsa", "Reno", "Spokane", "Madison"]
SKELETONS = ["brief", "bullets", "dated"]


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


def theme_for(text: str) -> str | None:
    folded = f" {text.casefold()} "
    scored = []
    for label, keys in THEMES:
        hits = sum(1 for key in keys if key in folded)
        if hits:
            scored.append((hits, label))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def figures(text: str) -> list[str]:
    found = []
    for match in AMOUNT.findall(text) + PERCENT.findall(text):
        cleaned = " ".join(match.split())
        if cleaned not in found:
            found.append(cleaned)
        if len(found) == 3:
            break
    return found


def fits(tokenizer, messages: list[dict], output: str) -> int | None:
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    prompt_ids = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
    answer = tokenizer(output, add_special_tokens=False)["input_ids"]
    total = len(prompt_ids) + len(answer) + 1
    return total if total <= LIMIT else None


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    blocked = excluded_groups()
    rows = []
    dropped = Counter()
    with EXEC.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            source = json.loads(line)
            if source.get("split") != "train" or str(source.get("group_id") or "") in blocked:
                continue
            instruction = source.get("instruction") or ""
            output = source.get("output") or ""
            task = str(source.get("task") or "")
            if not instruction or not output:
                continue
            messages = [{"role": "user", "content": instruction}]
            if fits(tokenizer, messages, output) is None:
                dropped[task] += 1
                continue
            base = {
                "task": task, "group_id": source.get("group_id"), "output": output,
                "target_origin": "authentic", "context_origin": "none",
            }
            rows.append({**base, "id": f"persona-{source.get('row_id')}", "kind": "persona", "messages": messages, "required": []})
            label = theme_for(output) if task == "complete_short" else None
            if label and instruction.startswith(("Write an X", "Write a LinkedIn")):
                medium = "X" if instruction.startswith("Write an X") else "LinkedIn"
                article = "an" if medium == "X" else "a"
                topic_text = f"Write {article} {medium} post in the style of Jason Lemkin about: {label}"
                topic_messages = [{"role": "user", "content": topic_text}]
                if fits(tokenizer, topic_messages, output) is not None:
                    rows.append({**base, "id": f"topic-{source.get('row_id')}", "kind": "topic", "messages": topic_messages, "required": [], "topic": label, "topic_method": "closed_vocabulary_unique_keyword"})
            found = figures(output)
            if found and task in {"complete_article", "complete_short"}:
                fact_text = instruction + " Required figures, which the post must contain: " + "; ".join(found) + "."
                fact_messages = [
                    {"role": "system", "content": "Target-derived content realization. These figures were read from the training post. They are not independent retrieval."},
                    {"role": "user", "content": fact_text},
                ]
                if all(item.casefold() in output.casefold() for item in found) and fits(tokenizer, fact_messages, output) is not None:
                    rows.append({**base, "id": f"realize-{source.get('row_id')}", "kind": "realization", "messages": fact_messages, "required": found, "context_origin": "target_derived"})
    rng = random.Random(29867)
    synthetic = []
    for index, company in enumerate(COMPANIES):
        if any(word in company.casefold() for word in BANNED):
            raise SystemExit(company)
        low, high = 3 + index % 5, 12 + index % 9
        for value, tag in ((low, "low"), (high, "high")):
            for skeleton in SKELETONS:
                if skeleton == "brief":
                    target = f"{company} closed the period at ${value} million ARR with {20 + index} customers."
                elif skeleton == "bullets":
                    target = f"- Company: {company}\n- ARR: ${value} million\n- Customers: {20 + index}"
                else:
                    target = f"As of March {2020 + index % 6}, {company} reported ${value} million ARR."
                user = f"Write the capability answer, not a blog post. Use only this record: {company}; ARR ${value} million; customers {20 + index}; month March {2020 + index % 6}. Skeleton: {skeleton}."
                messages = [
                    {"role": "system", "content": "Capability exercise. This is not Jason Lemkin's writing."},
                    {"role": "user", "content": user},
                ]
                if fits(tokenizer, messages, target) is None:
                    continue
                synthetic.append({
                    "id": f"counter-{company}-{tag}-{skeleton}", "kind": "counterfactual", "task": "capability",
                    "messages": messages, "output": target, "required": [f"${value} million"],
                    "target_origin": "synthetic", "context_origin": "programmatic", "pair": f"{company}-{skeleton}",
                })
        other = COMPANIES[(index + 1) % len(COMPANIES)]
        user = f"Use only {company}. Ignore {other}. {company} has ${low} million ARR. {other} has ${high + 3} million ARR."
        target = f"The requested company is {company}, at ${low} million ARR."
        messages = [{"role": "system", "content": "Capability exercise. This is not Jason Lemkin's writing."}, {"role": "user", "content": user}]
        synthetic.append({
            "id": f"distractor-{company}", "kind": "distractor", "task": "capability", "messages": messages,
            "output": target, "required": [company, f"${low} million"], "forbidden_in_target": [f"${high + 3} million"],
            "target_origin": "synthetic", "context_origin": "programmatic",
        })
        user = f"Record: {company}. ARR ${low} million. Customer count: not provided. State the customer count."
        target = f"The customer count for {company} was not provided."
        messages = [{"role": "system", "content": "Capability exercise. This is not Jason Lemkin's writing."}, {"role": "user", "content": user}]
        synthetic.append({
            "id": f"missing-{company}", "kind": "missing", "task": "capability", "messages": messages,
            "output": target, "required": ["not provided"], "target_origin": "synthetic", "context_origin": "programmatic",
        })
        city = CITIES[index % len(CITIES)]
        user = f"Extract the office city. Record: {company}; office {city}; ARR ${low} million."
        target = city
        messages = [{"role": "system", "content": "Capability exercise. This is not Jason Lemkin's writing."}, {"role": "user", "content": user}]
        synthetic.append({
            "id": f"extract-{company}", "kind": "instruction", "task": "capability", "messages": messages,
            "output": target, "required": [city], "target_origin": "synthetic", "context_origin": "programmatic",
        })
    for row in synthetic:
        if row["kind"] == "counterfactual":
            continue
        if fits(tokenizer, row["messages"], row["output"]) is None:
            raise SystemExit(row["id"])
    selected = rows + synthetic
    for row in selected:
        if row["target_origin"] == "synthetic" and any(word in row["output"].casefold() for word in BANNED):
            raise SystemExit(row["id"])
        for item in row.get("required") or []:
            if item.casefold() not in row["output"].casefold():
                raise SystemExit(f"required fact missing from target {row['id']}")
    destination = EXP / "raw/joint.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    kinds = Counter(row["kind"] for row in selected)
    report = {"sha256": digest, "rows": len(selected), "kinds": dict(kinds), "dropped_over_4096": dict(dropped), "synthetic_rows": len(synthetic)}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/dataset_build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
