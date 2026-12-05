"""Bounded DPO on controlled pairs. Starts from a saved coverage checkpoint.

Reference log-probabilities are computed first and reused. The SFT checkpoint
is not overwritten. Learning rate 5e-7 and beta 0.1 follow the historical
DPO recipe. Sequence length stays 2048.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 2048
EOT = 128009
BETA = 0.1
LR = 5e-7


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def pack(tokenizer, prompt: str, answer: str) -> dict | None:
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    prompt_ids = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [EOT]
    item = {"input_ids": prompt_ids + answer_ids, "prompt_len": len(prompt_ids), "supervised": len(answer_ids)}
    if len(item["input_ids"]) > LIMIT:
        return None
    return item


def logprob(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    target = ids[:, 1:]
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return token_lp[0, batch["prompt_len"] - 1:].sum()


def pairs(tokenizer) -> list[dict]:
    packed = []
    with (EXP / "raw/preference_pairs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            chosen = pack(tokenizer, row["prompt"], row["chosen"])
            rejected = pack(tokenizer, row["prompt"], row["rejected"])
            if chosen is None or rejected is None:
                continue
            packed.append({
                "id": row["id"], "corruption": row["corruption"], "medium": row["medium"],
                "chosen": chosen, "rejected": rejected,
            })
    return packed


def main() -> None:
    start = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "raw/coverage/step_3632"
    if not (start / "adapter_config.json").is_file():
        raise SystemExit(f"missing adapter: {start}")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    data = pairs(tokenizer)
    ref_path = EXP / "metrics/dpo_reference.jsonl"
    refs = {}
    if ref_path.is_file():
        for line in ref_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                refs[row["id"]] = row
    if len(refs) < len(data):
        base = load_base()
        model = PeftModel.from_pretrained(base, str(start))
        model.eval()
        with ref_path.open("w", encoding="utf-8") as handle:
            for index, row in enumerate(data, start=1):
                with torch.inference_mode():
                    record = {
                        "id": row["id"],
                        "chosen": float(logprob(model, row["chosen"])),
                        "rejected": float(logprob(model, row["rejected"])),
                    }
                refs[row["id"]] = record
                handle.write(json.dumps(record) + "\n")
                if index % 25 == 0:
                    print(json.dumps({"reference": index, "of": len(data)}), flush=True)
        model.unload()
        torch.cuda.empty_cache()
    base = load_base()
    model = PeftModel.from_pretrained(base, str(start), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    log_path = EXP / "metrics/dpo_s2048.jsonl"
    for index, row in enumerate(data, start=1):
        optimizer.zero_grad(set_to_none=True)
        ref = refs[row["id"]]
        with torch.inference_mode():
            chosen_value = float(logprob(model, row["chosen"]))
            rejected_value = float(logprob(model, row["rejected"]))
        margin_value = BETA * ((chosen_value - ref["chosen"]) - (rejected_value - ref["rejected"]))
        weight = float(torch.sigmoid(torch.tensor(-margin_value))) * BETA
        chosen_lp = logprob(model, row["chosen"])
        (-weight * chosen_lp).backward()
        del chosen_lp
        rejected_lp = logprob(model, row["rejected"])
        (weight * rejected_lp).backward()
        del rejected_lp
        grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        torch.cuda.empty_cache()
        loss_value = float(-torch.nn.functional.logsigmoid(torch.tensor(margin_value)))
        record = {
            "step": index, "loss": round(loss_value, 4), "margin": round(margin_value, 4),
            "corruption": row["corruption"], "grad_norm": round(float(grad), 4), "lr": LR,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if index % 25 == 0 or index == len(data):
            print(json.dumps(record), flush=True)
        if not math.isfinite(record["loss"]):
            raise SystemExit("stop: loss")
        if index in {100, 250, len(data)}:
            model.save_pretrained(EXP / "raw/dpo" / f"step_{index:04d}")
    print(json.dumps({"status": "complete", "pairs": len(data), "start": str(start)}), flush=True)


if __name__ == "__main__":
    main()
