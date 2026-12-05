"""Improved DPO on the audited preference file.

Beta 0.1 and learning rate 5e-7 match the historical recipe so this run
changes the preference curriculum and the pair order, not the optimizer
scale. The starting adapter is never overwritten.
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


def pack_text(tokenizer, prompt: str, answer: str) -> dict | None:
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


def load_pairs(tokenizer) -> tuple[list[dict], dict]:
    packed = []
    dropped = {}
    with (EXP / "raw/preference_pairs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            chosen = pack_text(tokenizer, row["prompt"], row["chosen"])
            rejected = pack_text(tokenizer, row["prompt"], row["rejected"])
            if chosen is None or rejected is None:
                dropped[row["corruption"]] = dropped.get(row["corruption"], 0) + 1
                continue
            packed.append({
                "id": row["id"], "corruption": row["corruption"], "medium": row["medium"],
                "kind": row.get("kind"), "chosen": chosen, "rejected": rejected,
                "chosen_supervised": chosen["supervised"], "rejected_supervised": rejected["supervised"],
            })
    return packed, dropped


def nvidia_used() -> float:
    import subprocess
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "count"
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    data, dropped = load_pairs(tokenizer)
    report = {
        "packed_pairs": len(data),
        "dropped": dropped,
        "chosen_tokens": sum(row["chosen_supervised"] for row in data),
        "rejected_tokens": sum(row["rejected_supervised"] for row in data),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/dpo_pack.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if command == "count":
        return
    start = Path(command)
    if not (start / "adapter_config.json").is_file():
        raise SystemExit(f"missing adapter: {start}")
    ref_path = EXP / "metrics/dpo_reference.jsonl"
    marker = EXP / "metrics/dpo_reference_start.txt"
    refs = {}
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == str(start) and ref_path.is_file():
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
                    record = {"id": row["id"], "chosen": float(logprob(model, row["chosen"])), "rejected": float(logprob(model, row["rejected"]))}
                refs[row["id"]] = record
                handle.write(json.dumps(record) + "\n")
                if index % 25 == 0:
                    print(json.dumps({"reference": index, "of": len(data)}), flush=True)
        marker.write_text(str(start), encoding="utf-8")
        model.unload()
        torch.cuda.empty_cache()
    log_path = EXP / "metrics/dpo.jsonl"
    resume = EXP / "raw/dpo/resume"
    done = 0
    if (resume / "resume_step.json").is_file():
        done = int(json.loads((resume / "resume_step.json").read_text(encoding="utf-8"))["step"])
    if log_path.is_file():
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) > done:
            log_path.write_text(("\n".join(lines[:done]) + ("\n" if done else "")), encoding="utf-8")
    weights = resume if done and (resume / "adapter_config.json").is_file() else start
    base = load_base()
    model = PeftModel.from_pretrained(base, str(weights), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    if weights == resume and (resume / "optimizer.pt").is_file():
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu"))
    saves = {max(1, int(round(len(data) * fraction))) for fraction in (0.25, 0.50, 0.75, 1.0)}
    saves.add(len(data))
    for index, row in enumerate(data, start=1):
        if index <= done:
            continue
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
            "corruption": row["corruption"], "medium": row["medium"],
            "grad_norm": round(float(grad), 4), "lr": LR, "beta": BETA,
            "dedicated_used_mib": nvidia_used(),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if index % 25 == 0 or index == len(data):
            print(json.dumps(record), flush=True)
        if not math.isfinite(record["loss"]):
            raise SystemExit("stop: loss")
        if index in saves or index % 50 == 0:
            if index in saves:
                model.save_pretrained(EXP / "raw/dpo" / f"step_{index:04d}")
            resume.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(resume)
            torch.save(optimizer.state_dict(), resume / "optimizer.pt")
            (resume / "resume_step.json").write_text(json.dumps({"step": index, "start": str(start)}), encoding="utf-8")
    print(json.dumps({"status": "complete", "pairs": len(data), "start": str(start)}), flush=True)


if __name__ == "__main__":
    main()
