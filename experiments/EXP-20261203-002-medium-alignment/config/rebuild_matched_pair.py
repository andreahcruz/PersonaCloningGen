"""Rebuild the matched long-form pair so both arms share targets.

The aware arm's messages are render(optional_medium_payload(...)).
Rows that exceed 2,048 tokens in either arm are removed from both.
Does not rewrite the X specialist file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / "config"))
from render_context import optional_medium_payload, render, required_fact_payload
from transformers import AutoTokenizer

PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EOT = 128009
LIMIT = 2048
FREE_PATH = EXP / "raw/context_free.jsonl"
AWARE_PATH = EXP / "raw/context_aware.jsonl"


def user_request(row: dict) -> str:
    for message in row["messages"]:
        if message.get("role") == "user":
            return message["content"]
    raise ValueError(row.get("id"))


def pack_len(tokenizer, messages: list[dict], output: str) -> tuple[int, int]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    prompt_ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
    answer_ids = tokenizer(output, add_special_tokens=False)["input_ids"] + [EOT]
    return len(prompt_ids), len(prompt_ids) + len(answer_ids)


def main() -> None:
    free_rows = [json.loads(line) for line in FREE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    kept_free = []
    kept_aware = []
    dropped = []
    prompt_free = prompt_aware = supervised = 0
    for row in free_rows:
        request = user_request(row)
        free_messages = [{"role": "user", "content": request}]
        payload = optional_medium_payload(row["medium"], request)
        aware_messages = render(payload)
        if aware_messages != render(payload):
            raise SystemExit("renderer is not stable")
        output = row["output"]
        free_prompt, free_total = pack_len(tokenizer, free_messages, output)
        aware_prompt, aware_total = pack_len(tokenizer, aware_messages, output)
        if free_total > LIMIT or aware_total > LIMIT:
            dropped.append({"id": row["id"], "free_total": free_total, "aware_total": aware_total})
            continue
        base = {key: value for key, value in row.items() if key not in {"messages", "context_arm", "context_payload"}}
        kept_free.append({**base, "messages": free_messages, "context_arm": "free", "context_renderer": None})
        kept_aware.append({
            **base,
            "messages": aware_messages,
            "context_arm": "aware",
            "context_renderer": "generator-context.v1",
            "context_payload": payload,
        })
        prompt_free += free_prompt
        prompt_aware += aware_prompt
        supervised += free_total - free_prompt
    if [row["id"] for row in kept_free] != [row["id"] for row in kept_aware]:
        raise SystemExit("matched ids diverged")
    if [row["output"] for row in kept_free] != [row["output"] for row in kept_aware]:
        raise SystemExit("matched outputs diverged")
    FREE_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_free), encoding="utf-8")
    AWARE_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_aware), encoding="utf-8")
    schema_rows = []
    for line in (EXP / "GROUNDED_DEVELOPMENT_BENCHMARK.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        request = item["prompt"].split("\n\nUse this supplied figure", 1)[0].strip()
        payload = required_fact_payload(item["medium"], request, item["required_amounts"])
        if any(amount in request for amount in item["required_amounts"]):
            raise SystemExit(f"request still contains the required amount: {item['id']}")
        schema_rows.append({
            **item,
            "prompt": request,
            "rendered_messages": render(payload),
            "context_payload": payload,
            "context_renderer": "generator-context.v1",
            "fact_in_user_request": False,
            "training_use": "evaluation_only",
        })
    (EXP / "GROUNDED_SCHEMA_BENCHMARK.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in schema_rows), encoding="utf-8"
    )
    summary = {
        "kept": len(kept_free),
        "dropped_over_2048": len(dropped),
        "prompt_tokens_free": prompt_free,
        "prompt_tokens_aware": prompt_aware,
        "supervised_tokens_each_arm": supervised,
        "optimizer_steps_each_arm": (len(kept_free) + 3) // 4,
        "schema_benchmark": len(schema_rows),
        "renderer": "generator-context.v1",
    }
    (EXP / "metrics/matched_pair_plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
