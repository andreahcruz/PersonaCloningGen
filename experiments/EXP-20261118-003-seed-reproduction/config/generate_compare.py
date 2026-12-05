"""Generate the frozen suite for checkpoint 250 and the seed-43 final adapter.

Blog drafts for checkpoint 250 are copied when the prompt, seed, and budget match
the already scored EXP-20261118-001 validation generations.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))
from budget_pilot import WINDOW, complete  # noqa: E402

CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
PRIOR = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
OUT = EXP / "raw" / "generations.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    import gc

    import torch
    from unsloth import FastLanguageModel

    folder = Path(sys.argv[1])
    prompts = read_jsonl(EXP / "FROZEN_EVAL_PROMPTS.jsonl")
    if len(prompts) != 48:
        raise RuntimeError(f"expected 48 frozen prompts, found {len(prompts)}")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_250:
        raise RuntimeError("checkpoint 250 changed")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["arm"], row["prompt_id"]) for row in read_jsonl(OUT)}
    prior = {
        row["prompt_id"]: row
        for row in read_jsonl(PRIOR)
        if row.get("arm") == "checkpoint_250"
    }
    prompt_by_id = {row["prompt_id"]: row for row in prompts}
    with OUT.open("a", encoding="utf-8") as handle:
        for row in prompts:
            if row["medium"] != "blog" or ("checkpoint_250", row["prompt_id"]) in done:
                continue
            source = prior.get(row["prompt_id"])
            if source is None or source.get("seed") != row["seed"] or source.get("max_new_tokens", 2008) not in {None, 2008}:
                continue
            record = {
                "arm": "checkpoint_250",
                "prompt_id": row["prompt_id"],
                "medium": "blog",
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "seed": row["seed"],
                "instruction": row["instruction"],
                "adapter_sha256": EXPECTED_250,
                "reused_from": "EXP-20261118-001 validation_generations",
                "answer": source["answer"],
                "stop_reason": source.get("stop_reason"),
                "generated_tokens_including_stop": source.get("generated_tokens_including_stop"),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            done.add(("checkpoint_250", row["prompt_id"]))
            print("reused", row["prompt_id"], flush=True)
    arms = {
        "checkpoint_250": CHECKPOINT,
        "seed_43": folder,
    }
    for arm, path in arms.items():
        pending = [row for row in prompts if (arm, row["prompt_id"]) not in done]
        if arm == "checkpoint_250":
            pending = [row for row in pending if row["medium"] != "blog" or (arm, row["prompt_id"]) not in done]
        if not pending:
            continue
        digest = sha256_file(path / "adapter_model.safetensors")
        if arm == "checkpoint_250" and digest != EXPECTED_250:
            raise RuntimeError("checkpoint 250 changed")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path),
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for row in pending:
                generated = complete(model, tokenizer, row["instruction"], row["seed"], row["max_new_tokens"])
                record = {
                    "arm": arm,
                    "prompt_id": row["prompt_id"],
                    "medium": row["medium"],
                    "source_id": row["source_id"],
                    "group_id": row["group_id"],
                    "stratum": row["stratum"],
                    "title": row["title"],
                    "seed": row["seed"],
                    "instruction": row["instruction"],
                    "adapter_sha256": digest,
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, row["prompt_id"], generated.get("stop_reason"), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        done = {(row["arm"], row["prompt_id"]) for row in read_jsonl(OUT)}
    missing = [
        (arm, row["prompt_id"])
        for arm in arms
        for row in prompts
        if (arm, row["prompt_id"]) not in {(item["arm"], item["prompt_id"]) for item in read_jsonl(OUT)}
    ]
    if missing:
        raise RuntimeError(f"missing generations: {missing[:8]}")
    print("generations", len(read_jsonl(OUT)))


if __name__ == "__main__":
    main()
