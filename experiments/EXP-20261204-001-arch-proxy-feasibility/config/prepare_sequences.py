"""Build the shared tokenized workloads for the hardware benchmark.

Uses train rows only. Does not modify the source corpus.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
TOKENIZER = "unsloth/Llama-3.2-1B-Instruct"
SEED = 29804
BANDS = {
    "x": (80, 120),
    "linkedin": (180, 320),
    "blog": (900, 1400),
}
CONTEXT_WORDS = {"x": 180, "linkedin": 320, "blog": 520}
PER_MEDIUM = 16
CAP = 2048


def tokenize(tokenizer, messages: list[dict], generation_prompt: bool) -> list[int]:
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generation_prompt,
        return_dict=False,
    )
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(token) for token in out]


def load_rows() -> dict[str, list[dict]]:
    pools = {medium: [] for medium in BANDS}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            medium = row.get("source")
            if medium not in pools:
                continue
            tokens = int(row.get("tokens") or 0)
            low, high = BANDS[medium]
            if not (low <= tokens <= high):
                continue
            body = (row.get("body") or "").strip()
            instruction = (row.get("instruction") or "").strip()
            if not body or not instruction:
                continue
            pools[medium].append({
                "id": row.get("id"),
                "group_id": row.get("group_id"),
                "medium": medium,
                "tokens": tokens,
                "supervised_tokens": int(row.get("supervised_tokens") or 0),
                "instruction": instruction,
                "body": body,
                "title": row.get("title") or "",
            })
    return pools


def pack(tokenizer, row: dict, donor: dict | None) -> dict:
    word_budget = 0 if donor is None else CONTEXT_WORDS[row["medium"]]
    full_ids: list[int] = []
    prompt_ids: list[int] = []
    while True:
        messages = []
        if donor is not None and word_budget > 0:
            excerpt = " ".join(donor["body"].split()[:word_budget])
            messages.append({
                "role": "system",
                "content": (
                    f"Medium: {row['medium']}.\n\n"
                    "Factual evidence. Rewrite it. Do not copy eight consecutive source words.\n"
                    f"Source {donor['id']}.\n{excerpt}"
                ),
            })
        messages.append({"role": "user", "content": row["instruction"]})
        prompt_ids = tokenize(tokenizer, messages, True)
        messages.append({"role": "assistant", "content": row["body"]})
        full_ids = tokenize(tokenizer, messages, False)
        if len(full_ids) <= CAP or donor is None or word_budget <= 40:
            break
        word_budget = int(word_budget * 0.7)
    prefixed = full_ids[: len(prompt_ids)] == prompt_ids
    if not prefixed or len(full_ids) > CAP or len(full_ids) - len(prompt_ids) < 2:
        return {}
    return {
        "id": row["id"],
        "medium": row["medium"],
        "group_id": row["group_id"],
        "donor_id": None if donor is None else donor["id"],
        "input_ids": full_ids,
        "prompt_len": len(prompt_ids),
        "length": len(full_ids),
        "supervised": len(full_ids) - len(prompt_ids),
        "stored_tokens": row["tokens"],
        "prompt_is_prefix": prefixed,
    }


def summarize(rows: list[dict]) -> dict:
    by_medium = {}
    for medium in BANDS:
        lengths = sorted(row["length"] for row in rows if row["medium"] == medium)
        supervised = sorted(row["supervised"] for row in rows if row["medium"] == medium)
        if not lengths:
            continue
        mid = lengths[len(lengths) // 2]
        by_medium[medium] = {
            "n": len(lengths),
            "length_min": lengths[0],
            "length_p50": mid,
            "length_max": lengths[-1],
            "supervised_p50": supervised[len(supervised) // 2],
        }
    return {"n": len(rows), "by_medium": by_medium}


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    pools = load_rows()
    random.seed(SEED)
    bare = []
    context = []
    selected_ids = []
    for medium, pool in pools.items():
        if len(pool) < PER_MEDIUM:
            raise SystemExit(f"{medium} band has {len(pool)} rows; need {PER_MEDIUM}")
        chosen = random.sample(pool, PER_MEDIUM)
        for index, row in enumerate(chosen):
            donor = pool[(index + 7) % len(pool)]
            if donor["group_id"] == row["group_id"]:
                donor = pool[(index + 11) % len(pool)]
            bare_row = pack(tokenizer, row, None)
            context_row = pack(tokenizer, row, donor)
            if not bare_row or not context_row:
                continue
            bare.append(bare_row)
            context.append(context_row)
            selected_ids.append(row["id"])
    interleaved = {"bare": [], "context": []}
    for destination, rows in (("bare", bare), ("context", context)):
        by_medium = {medium: [row for row in rows if row["medium"] == medium] for medium in BANDS}
        for index in range(PER_MEDIUM):
            for medium in ("x", "linkedin", "blog"):
                if index < len(by_medium[medium]):
                    interleaved[destination].append(by_medium[medium][index])
    report = {
        "tokenizer": TOKENIZER,
        "seed": SEED,
        "cap": CAP,
        "bands": BANDS,
        "context_words": CONTEXT_WORDS,
        "pool_sizes": {medium: len(rows) for medium, rows in pools.items()},
        "bare": summarize(interleaved["bare"]),
        "context": summarize(interleaved["context"]),
        "selected_ids": selected_ids,
        "sequences": interleaved,
    }
    path = EXP / "raw/bench_sequences.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    printable = {key: report[key] for key in report if key != "sequences"}
    (EXP / "metrics/bench_sequences_summary.json").write_text(json.dumps(printable, indent=2), encoding="utf-8")
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
