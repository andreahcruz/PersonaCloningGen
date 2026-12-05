"""Continue selected adapters from their round-1 weights.

The optimizer is new. Round-1 AdamW moments were not stored because 96
optimizer states do not fit on the free disk. The weights themselves continue.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, collate, load_unsloth  # noqa: E402

SEED = 29805
BATCH = 2
CAP = 2048


def main() -> None:
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    extra = int(sys.argv[1])
    start_name = sys.argv[2]
    dest_name = sys.argv[3]
    ids = json.loads((EXP / "raw/round2_ids.json").read_text(encoding="utf-8"))
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, _load, _adapter = load_unsloth(REPOS["3b"], "bf16", CAP, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.train()
    model.config.use_cache = False
    pad_id = int(tokenizer.pad_token_id)
    log_path = EXP / "metrics/continue_log.jsonl"
    done = set()
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("dest") == dest_name:
                    done.add(row["id"])
    for config_id in ids:
        if config_id in done:
            continue
        rows = json.loads((EXP / "raw/train" / f"{config_id}.json").read_text(encoding="utf-8"))
        state = load_file(EXP / "raw/adapters" / config_id / start_name / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=2e-5, weight_decay=0.01)
        losses = []
        supervised = 0
        started = time.perf_counter()
        cursor = 0
        for step in range(extra):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _micro in range(2):
                chunk = [rows[cursor % len(rows)]]
                cursor += 1
                batch = collate(chunk, pad_id, CAP)
                if batch is None:
                    continue
                outputs = model(
                    input_ids=batch["input_ids"].to(model.device),
                    attention_mask=batch["attention_mask"].to(model.device),
                    labels=batch["labels"].to(model.device),
                )
                (outputs.loss / 2).backward()
                step_loss += float(outputs.loss.detach().float().item()) / 2
                supervised += int(batch["supervised"])
                del outputs
            torch.nn.utils.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 0.3)
            optimizer.step()
            losses.append(step_loss)
        destination = EXP / "raw/adapters" / config_id / dest_name
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination)
        record = {
            "id": config_id,
            "from": start_name,
            "dest": dest_name,
            "extra_steps": extra,
            "supervised_tokens": supervised,
            "loss_first": None if not losses else round(losses[0], 4),
            "loss_last": None if not losses else round(losses[-1], 4),
            "seconds": round(time.perf_counter() - started, 2),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        del optimizer
        import gc
        from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
        reset_unsloth_gradient_checkpointing_buffers()
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
