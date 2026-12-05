"""Check the single-BOS contract on every benchmark prompt before generation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BOS,
    CAPS,
    EXP,
    FORBIDDEN_STOP,
    TOTAL_LIMIT,
    benchmark_requests,
    build_messages,
    northwind_requests,
)

FORBIDDEN_SYSTEM = ("Persona guidance", "Format instructions", "Graph propositions")


def check(item: dict, cache: dict) -> dict:
    slot = cache.get(item["key"]) if item["medium"] == "blog" else None
    messages, sections = build_messages(item, slot)
    from transformers import AutoTokenizer
    from common import BASE, REVISION

    tokenizer = check.tokenizer
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
        check.tokenizer = tokenizer
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    )
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    prompt_ids = [int(token) for token in ids[0].tolist()]
    bos_count = prompt_ids.count(BOS)
    prompt_tokens = len(prompt_ids)
    cap = CAPS[item["medium"]]
    budget = min(cap, TOTAL_LIMIT - prompt_tokens)
    system = sections["system"]
    user = messages[-1]["content"] if messages else ""
    problems = []
    if not prompt_ids or prompt_ids[0] != BOS or bos_count != 1:
        problems.append(f"bos count {bos_count}")
    if FORBIDDEN_STOP in prompt_ids:
        problems.append("128008 is inside the prompt")
    if user != item["prompt"]:
        problems.append("user turn does not match the manifest request")
    for marker in FORBIDDEN_SYSTEM:
        if marker in system:
            problems.append(f"system contains {marker}")
    if item["medium"] == "blog":
        if not system.endswith("Medium: blog."):
            problems.append("blog medium line missing")
        if "Style examples" not in system:
            problems.append("style section missing")
        if "Factual evidence" not in system:
            problems.append("evidence section missing")
    elif item["medium"] == "x":
        if system != "Medium: x. Do not exceed 280 characters.":
            problems.append("x system line is not the minimal contract")
    elif item["medium"] == "linkedin":
        if system != "Medium: linkedin. Do not exceed 3000 characters.":
            problems.append("linkedin system line is not the minimal contract")
    if "Style examples" in system and item["medium"] != "blog":
        problems.append("style leaked onto a social prompt")
    if "Factual evidence" in system and item["medium"] != "blog":
        problems.append("evidence leaked onto a social prompt")
    if budget < 32:
        problems.append(f"output budget {budget}")
    return {
        "key": item["key"],
        "medium": item["medium"],
        "panel": item["panel"],
        "bos_count": bos_count,
        "first_token": prompt_ids[0] if prompt_ids else None,
        "prompt_tokens": prompt_tokens,
        "cap": cap,
        "output_budget": budget,
        "sequence_limit_reduced_output": budget < cap,
        "evidence_truncated": bool((slot or {}).get("evidence_truncated")),
        "problems": problems,
    }


check.tokenizer = None


def main() -> None:
    cache = json.loads((EXP / "raw/context_cache.json").read_text(encoding="utf-8"))["prompts"]
    rows = [check(item, cache) for item in benchmark_requests() + northwind_requests()]
    failed = [row for row in rows if row["problems"]]
    reduced = [row["key"] for row in rows if row["sequence_limit_reduced_output"]]
    truncated = [row["key"] for row in rows if row["evidence_truncated"]]
    report = {
        "checked": len(rows),
        "failed": len(failed),
        "failures": failed,
        "sequence_limit_reduced_output": reduced,
        "evidence_word_budget_truncated": truncated,
        "prompt_tokens_max": max(row["prompt_tokens"] for row in rows),
        "bos_counts": sorted({row["bos_count"] for row in rows}),
    }
    path = EXP / "metrics/tokenization_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("checked", "failed", "prompt_tokens_max", "bos_counts")}), flush=True)
    if failed:
        raise SystemExit("tokenization verification failed")


if __name__ == "__main__":
    main()
