"""Generate one saved adapter step on one eval directory.

Usage: generate_panel.py <eval-dir> <step-name> <output-jsonl> <ids-json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, load_unsloth  # noqa: E402
from train_search import generate_chunk  # noqa: E402

CAP = 2048
SEED = 29805


def main() -> None:
    import torch
    from unsloth import FastLanguageModel
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    eval_dir = EXP / sys.argv[1]
    step_name = sys.argv[2]
    out_path = EXP / sys.argv[3]
    ids = json.loads((EXP / sys.argv[4]).read_text(encoding="utf-8"))
    caps = json.loads((EXP / "metrics/generation_config.json").read_text(encoding="utf-8"))
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, _load, _adapter = load_unsloth(REPOS["3b"], "bf16", CAP, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    FastLanguageModel.for_inference(model)
    done = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["config_id"], row["prompt_id"], row.get("step", step_name)))
    pad_id = int(tokenizer.pad_token_id)
    stops = [int(tokenizer.eos_token_id)]
    for config_id in ids:
        prompts = json.loads((eval_dir / f"{config_id}.json").read_text(encoding="utf-8"))
        pending = [row for row in prompts if (config_id, row["id"], step_name) not in done]
        if not pending:
            continue
        state = load_file(EXP / "raw/adapters" / config_id / step_name / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        by_medium = {}
        for row in pending:
            by_medium.setdefault(row["medium"], []).append(row)
        for medium, group in by_medium.items():
            batch_size = {"x": 8, "linkedin": 4, "blog": 2}[medium]
            for start in range(0, len(group), batch_size):
                chunk = group[start:start + batch_size]
                try:
                    records = generate_chunk(model, tokenizer, chunk, caps[medium], pad_id, stops)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    records = []
                    for row in chunk:
                        records.extend(generate_chunk(model, tokenizer, [row], caps[medium], pad_id, stops))
                with out_path.open("a", encoding="utf-8") as handle:
                    for record in records:
                        record["config_id"] = config_id
                        record["step"] = step_name
                        handle.write(json.dumps(record) + "\n")
        print(json.dumps({"generated": config_id, "step": step_name, "n": len(pending)}), flush=True)


if __name__ == "__main__":
    main()
