"""Recover the four stored excerpt-continuation failures. Does not generate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoTokenizer

from common import (
    BASE,
    CLOSEOUT,
    EOS_IDS,
    EXP,
    EXPECTED_ADAPTER,
    REVISION,
    SMOKE_IDS,
    boundary_report,
    continues_excerpt,
    dir_hash,
    read_jsonl,
)
from host_finetune.train_only_index import longest_shared_word_span
from host_finetune.voice_distance import load_reference_texts


def reconstruct(tokenizer, answer: str, last_token_id: int | None) -> dict:
    attempts = []
    for prefix in ("", " "):
        ids = tokenizer.encode(prefix + answer, add_special_tokens=False)
        if last_token_id is not None and (not ids or ids[-1] != last_token_id):
            ids = ids + [last_token_id]
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        attempts.append({
            "prefix": prefix,
            "tokens": len(ids),
            "round_trip": decoded == answer,
            "head": ids[:16],
            "tail": ids[-8:],
            "ids": ids if decoded == answer else None,
        })
    matched = next((item for item in attempts if item["round_trip"]), None)
    return {
        "stored_new_ids": False,
        "reconstruction": "round_trip_encode" if matched else "not_recovered",
        "matched_prefix": None if matched is None else matched["prefix"],
        "ids": None if matched is None else matched["ids"],
        "attempts": [{key: value for key, value in item.items() if key != "ids"} for item in attempts],
    }


def excerpt_source() -> dict:
    blogs = load_reference_texts(40)["blog"]
    excerpt = " ".join(blogs[0].split()[:120])
    from host_finetune.train_only_index import (
        DEFAULT_ASSIGNMENTS,
        DEFAULT_DATASET,
        DEFAULT_GOLD_DISPOSITIONS,
        assignment_rows,
        blocked_group_ids,
        load_jsonl,
    )
    from host_finetune.voice_distance import PLATFORM_TO_MEDIUM

    dataset = load_jsonl(DEFAULT_DATASET)
    assignments = assignment_rows(load_jsonl(DEFAULT_ASSIGNMENTS))
    blocked = blocked_group_ids(assignments, load_jsonl(DEFAULT_GOLD_DISPOSITIONS))
    identity = None
    for row, rec in zip(dataset, assignments):
        medium = PLATFORM_TO_MEDIUM.get(rec.get("source_platform"))
        if medium != "blog":
            continue
        if rec.get("split") != "train" or rec.get("sft_role") != "unchanged":
            continue
        if rec.get("group_id") in blocked:
            continue
        text = (row.get("output") or "").strip()
        if text:
            identity = {
                "group_id": rec.get("group_id"),
                "row_index": rec.get("row_index"),
                "split": rec.get("split"),
                "sft_role": rec.get("sft_role"),
                "source_platform": rec.get("source_platform"),
                "gold_blocked": False,
                "words": len(text.split()),
            }
            break
    return {"excerpt": excerpt, "source": identity, "reference_blog_count": len(blogs)}


def main() -> None:
    if dir_hash(Path(__file__).resolve().parents[3] / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter") != EXPECTED_ADAPTER:
        raise SystemExit("adapter hash mismatch")
    rows = [row for row in read_jsonl(CLOSEOUT / "raw/runs.jsonl") if row.get("phase") == "smoke"]
    by_key = {row["key"]: row for row in rows}
    source = excerpt_source()
    excerpt = source["excerpt"]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    tokenizer.model_max_length = 10**9
    cases = []
    for prompt_id in SMOKE_IDS:
        failed = by_key[f"{prompt_id}-D"]
        title_only = by_key[f"{prompt_id}-A"]
        instruction = failed["instruction"]
        plain = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
        )
        default_ids = tokenizer(plain, truncation=False)["input_ids"]
        no_special_ids = tokenizer(plain, truncation=False, add_special_tokens=False)["input_ids"]
        generated = reconstruct(tokenizer, failed["answer"], failed.get("last_token_id"))
        answer = failed["answer"]
        report = boundary_report(tokenizer, plain, default_ids)
        cases.append({
            "prompt_id": prompt_id,
            "title": failed["title"],
            "seed": failed["seed"],
            "kind": "D",
            "instruction": instruction,
            "rendered_chat_template": plain,
            "input_ids_default_special_tokens": default_ids,
            "input_ids_add_special_tokens_false": no_special_ids,
            "stored_prompt_tokens": failed["prompt_tokens"],
            "default_encoding_matches_stored_count": len(default_ids) == failed["prompt_tokens"],
            "no_special_encoding_matches_stored_count": len(no_special_ids) == failed["prompt_tokens"],
            "boundaries": report,
            "title_only_prompt_tokens": title_only["prompt_tokens"],
            "generated_tokens_stored": failed["generated_tokens"],
            "last_token_id": failed["last_token_id"],
            "stop_reason": failed["stop_reason"],
            "last_token_is_contract_eos": failed.get("last_token_id") in EOS_IDS,
            "answer": answer,
            "answer_head": " ".join(answer.split()[:40]),
            "answer_tail": " ".join(answer.split()[-20:]),
            "continues_excerpt": continues_excerpt(answer, excerpt),
            "longest_shared_word_span": longest_shared_word_span(answer, excerpt),
            "answer_contains_prompt": instruction in answer or plain in answer,
            "generated_token_recovery": {key: value for key, value in generated.items() if key != "ids"},
            "reconstructed_generated_ids": generated["ids"],
        })
    payload = {
        "adapter_directory_hash": EXPECTED_ADAPTER,
        "new_ids_were_popped_before_the_closeout_write": True,
        "excerpt_source": source,
        "excerpt_in_every_failed_instruction": all(excerpt in case["instruction"] for case in cases),
        "generation_closer_present": any("Now write the requested" in case["instruction"] for case in cases),
        "cases": cases,
    }
    out = EXP / "raw/forensic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "cases": len(cases),
        "stored_counts_match_default": [case["default_encoding_matches_stored_count"] for case in cases],
        "stored_counts_match_no_special": [case["no_special_encoding_matches_stored_count"] for case in cases],
        "continues": [case["continues_excerpt"] for case in cases],
        "shared_spans": [case["longest_shared_word_span"] for case in cases],
        "eos": [case["last_token_is_contract_eos"] for case in cases],
        "stop": [case["stop_reason"] for case in cases],
        "reconstruction": [case["generated_token_recovery"]["reconstruction"] for case in cases],
        "assistant_tail": cases[0]["boundaries"]["ends_with_assistant_header"],
        "system": cases[0]["boundaries"]["system_header_present"],
        "excerpt_group": (source["source"] or {}).get("group_id"),
        "closer": payload["generation_closer_present"],
    }, indent=2))


if __name__ == "__main__":
    main()
