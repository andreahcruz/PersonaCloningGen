"""Validation loss and the eight-prompt screen for one saved adapter."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))
from budget_pilot import WINDOW, complete  # noqa: E402
from pilot_contract import canonical  # noqa: E402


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

    step = sys.argv[1]
    folder = EXP / "snapshots" / f"step-{step}"
    weight = folder / "adapter_model.safetensors"
    if not weight.is_file():
        raise RuntimeError(f"missing snapshot {folder}")
    digest = sha256_file(weight)
    loss_rows = [json.loads(line) for line in (EXP / "FROZEN_VAL_LOSS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = [json.loads(line) for line in (EXP / "FROZEN_SCREEN_SAMPLE.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = EXP / "raw" / "screen_generations.jsonl"
    done = set()
    if out.is_file():
        done = {(json.loads(line)["arm"], json.loads(line)["prompt_id"]) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    arm = f"step-{step}"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(folder),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    losses = []
    model.eval()
    for row in loss_rows:
        coded = canonical(tokenizer, {"instruction": row["instruction"], "input": "", "output": row["output"]})
        if len(coded["input_ids"]) > 4096:
            raise RuntimeError(f"{row['id']} validation example exceeds 4096 tokens")
        input_ids = torch.tensor([coded["input_ids"]], device=model.device)
        labels = torch.tensor([coded["labels"]], device=model.device)
        with torch.no_grad():
            output = model(input_ids=input_ids, labels=labels)
        losses.append(float(output.loss))
        print("loss", row["id"], round(losses[-1], 4), flush=True)
    mean_loss = sum(losses) / len(losses)
    (EXP / "metrics").mkdir(exist_ok=True)
    loss_path = EXP / "metrics" / "validation_loss.jsonl"
    with loss_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"step": int(step), "arm": arm, "adapter_sha256": digest, "validation_loss": mean_loss, "n": len(losses)}) + "\n")
    FastLanguageModel.for_inference(model)
    pending = [row for row in prompts if (arm, row["prompt_id"]) not in done]
    with out.open("a", encoding="utf-8") as handle:
        for row in pending:
            generated = complete(model, tokenizer, row["instruction"], row["seed"], row["max_new_tokens"])
            handle.write(json.dumps({
                "arm": arm,
                "prompt_id": row["prompt_id"],
                "source_id": row["id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "seed": row["seed"],
                "adapter_sha256": digest,
                **generated,
            }, ensure_ascii=False) + "\n")
            handle.flush()
            print(arm, row["prompt_id"], generated.get("stop_reason"), flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({"step": int(step), "validation_loss": mean_loss}), flush=True)


if __name__ == "__main__":
    main()
