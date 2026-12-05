"""Generate paired drafts for the frozen sample. One adapter at a time."""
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
ALL_BLOG = ROOT / "experiments/EXP-20261117-006-all-blog-sft/adapter/final"
EXPECTED = {
    "checkpoint_250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "all_blog": "eff78847eb2caa91bce42ce5fdb10681323ce17f3545410c5a945d521d34ef8c",
}
PATHS = {"checkpoint_250": CHECKPOINT, "all_blog": ALL_BLOG}
OUT = EXP / "PAIRED_GENERATIONS.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import gc

    import torch
    from unsloth import FastLanguageModel

    prompts = [json.loads(line) for line in (EXP / "FROZEN_EVALUATION_SAMPLE.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != 80 or len({row["group_id"] for row in prompts}) != 80:
        raise RuntimeError("frozen sample is not 80 family-disjoint prompts")
    done = set()
    if OUT.is_file():
        done = {(json.loads(line)["arm"], json.loads(line)["prompt_id"]) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}
    for arm, folder in PATHS.items():
        weight = folder / "adapter_model.safetensors"
        if sha256_file(weight) != EXPECTED[arm]:
            raise RuntimeError(f"{arm} hash changed")
        pending = [row for row in prompts if (arm, row["prompt_id"]) not in done]
        if not pending:
            continue
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(folder),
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
                    "source_id": row["id"],
                    "group_id": row["group_id"],
                    "stratum": row["stratum"],
                    "title": row["title"],
                    "seed": row["seed"],
                    "adapter_sha256": EXPECTED[arm],
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, row["prompt_id"], generated.get("stop_reason"), generated.get("generated_tokens_including_stop"), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
