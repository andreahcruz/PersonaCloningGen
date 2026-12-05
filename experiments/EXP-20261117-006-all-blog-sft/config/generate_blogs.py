"""Generate the frozen development blogs for three arms, one model at a time."""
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

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
OUT = EXP / "raw/blog_generations.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prompts() -> list[dict]:
    return [json.loads(line) for line in (EXP / "config/development_prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def done() -> set[tuple[str, str]]:
    if not OUT.is_file():
        return set()
    return {(json.loads(line)["arm"], json.loads(line)["id"]) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}


def main() -> None:
    import gc

    import torch
    from unsloth import FastLanguageModel

    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    report = json.loads((EXP / "metrics/training.json").read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError("training did not pass")
    final = EXP / "adapter/final/adapter_model.safetensors"
    if sha256_file(final) != report["final_adapter_sha256"]:
        raise RuntimeError("final adapter hash changed")
    prompts = load_prompts()
    arms = [
        ("instruct", str(PINNED)),
        ("checkpoint_250", str(CHECKPOINT)),
        ("all_blog", str(EXP / "adapter/final")),
    ]
    finished = done()
    for arm, path in arms:
        pending = [row for row in prompts if (arm, row["id"]) not in finished]
        if not pending:
            continue
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=path,
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for row in pending:
                generated = complete(model, tokenizer, row["instruction"], row["seed"], row["max_new_tokens"])
                record = {"arm": arm, "id": row["id"], "topic": row["topic"], "seed": row["seed"], **generated}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, row["id"], generated.get("stop_reason"), generated.get("generated_tokens_including_stop"), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
