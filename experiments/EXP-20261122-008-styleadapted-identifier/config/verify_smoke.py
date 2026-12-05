"""Apply the smoke adapter to the pinned instruct model and compare logits."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import torch
    from peft import PeftModel
    from unsloth import FastLanguageModel

    instruct, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED), max_seq_length=512, dtype=torch.bfloat16,
        load_in_4bit=True, use_exact_model_name=True, local_files_only=True,
    )
    transferred = PeftModel.from_pretrained(instruct, EXP / "adapter_smoke" / "final", local_files_only=True)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: pricing."}],
        add_generation_prompt=True, return_tensors="pt",
    ).to(transferred.device)
    transferred.enable_adapter_layers()
    with torch.no_grad():
        active = transferred(input_ids=ids).logits[0, -1].float()
    transferred.disable_adapter_layers()
    with torch.no_grad():
        inactive = transferred(input_ids=ids).logits[0, -1].float()
    report = {
        "logit_max_abs_diff": float((active - inactive).abs().max()),
        "checkpoint_250_unchanged": sha256_file(CHECKPOINT) == EXPECTED,
    }
    report["status"] = "PASS" if report["logit_max_abs_diff"] > 0 and report["checkpoint_250_unchanged"] else "FAIL"
    (EXP / "metrics" / "smoke_transfer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
