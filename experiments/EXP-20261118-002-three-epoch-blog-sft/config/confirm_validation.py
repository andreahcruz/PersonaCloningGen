"""Confirm the screen winner on the 32-prompt validation suite.

Reuses checkpoint 250 and one-epoch step 215 generations. Generates only the
selected three-epoch checkpoint for prompts that are not already on the screen.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def choose() -> dict:
    screen = json.loads((EXP / "metrics/screen_scores.json").read_text(encoding="utf-8"))
    rows = [row for row in screen["arms"].values() if str(row["arm"]).startswith("step-") and row["n"] == 8]
    if not rows:
        raise RuntimeError("no complete screen checkpoint")
    best = min(row["combined"] for row in rows)
    near = [row for row in rows if row["combined"] <= best + 0.02]
    winner = min(near, key=lambda row: row["step"])
    return winner


def main() -> None:
    import gc

    import torch
    from budget_pilot import complete
    from unsloth import FastLanguageModel

    winner = choose()
    (EXP / "metrics/screen_choice.json").write_text(json.dumps(winner, indent=2) + "\n", encoding="utf-8")
    prompts = read_jsonl(PREV / "FROZEN_VALIDATION_SAMPLE.jsonl")
    out = EXP / "raw" / "confirmation_generations.jsonl"
    done = set()
    if out.is_file():
        done = {(json.loads(line)["arm"], json.loads(line)["prompt_id"]) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    else:
        with out.open("w", encoding="utf-8") as handle:
            for row in read_jsonl(PREV / "raw/validation_generations.jsonl"):
                if row["arm"] == "checkpoint_250":
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add((row["arm"], row["prompt_id"]))
                elif row["arm"] == "step-215":
                    row["arm"] = "one-epoch-215"
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add((row["arm"], row["prompt_id"]))
    arm = winner["arm"]
    screen_path = EXP / "raw" / "screen_generations.jsonl"
    if screen_path.is_file():
        with out.open("a", encoding="utf-8") as handle:
            for row in read_jsonl(screen_path):
                if row["arm"] == arm and (row["arm"], row["prompt_id"]) not in done:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add((row["arm"], row["prompt_id"]))
    folder = EXP / "snapshots" / arm
    weight = folder / "adapter_model.safetensors"
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    pending = [row for row in prompts if (arm, row["prompt_id"]) not in done]
    if pending:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(folder),
            max_seq_length=4096,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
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
    print(json.dumps({"chosen": winner["arm"], "pending_done": True}), flush=True)


if __name__ == "__main__":
    main()
