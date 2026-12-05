"""Bounded checkpoint on/off comparison. Does not save weights."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask"
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, PINNED, chunked_logprob, enable_checkpoint, pack, use_cudnn_attention  # noqa: E402
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PASS2 = OLD / "raw/multitask/step_8000/adapter"
LIMIT = 5137


def grad_vector(model) -> torch.Tensor:
    parts = [parameter.grad.detach().float().reshape(-1) for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
    return torch.cat(parts).cpu()


def one_step(model, chosen, rejected, ref_c, ref_r) -> dict:
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        policy_c = float(chunked_logprob(model, chosen))
        policy_r = float(chunked_logprob(model, rejected))
    torch.cuda.synchronize()
    forward = time.perf_counter() - started
    margin = BETA * ((policy_c - ref_c) - (policy_r - ref_r))
    weight_c = -torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
    weight_r = torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
    backward_started = time.perf_counter()
    (weight_c * chunked_logprob(model, chosen)).backward()
    (weight_r * chunked_logprob(model, rejected)).backward()
    torch.cuda.synchronize()
    backward = time.perf_counter() - backward_started
    vector = grad_vector(model)
    model.zero_grad(set_to_none=True)
    return {"forward": round(forward, 3), "backward": round(backward, 3), "loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))), "grad": vector, "margin": margin}


def main() -> None:
    use_cudnn_attention()
    rows = [json.loads(line) for line in (OLD / "raw/pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    refs = json.loads((OLD / "metrics/references.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    picked = {}
    for row in rows:
        picked.setdefault(row["task_key"], row)
    wanted = ["x|complete_short", "blog|opening", "linkedin|complete_short", "blog|complete_article"]
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model = PeftModel.from_pretrained(model, PASS2, is_trainable=True)
    model.config.use_cache = False
    report = []
    for task in wanted:
        row = picked[task]
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        ref = refs[row["id"]]
        model.train()
        enable_checkpoint(model)
        with_checkpoint = one_step(model, chosen, rejected, ref["chosen_logprob"], ref["rejected_logprob"])
        causal = model.base_model.model
        causal.gradient_checkpointing_disable()
        without = one_step(model, chosen, rejected, ref["chosen_logprob"], ref["rejected_logprob"])
        denominator = float(with_checkpoint["grad"].pow(2).sum().sqrt())
        relative = float((without["grad"] - with_checkpoint["grad"]).pow(2).sum().sqrt() / max(denominator, 1e-12))
        report.append({
            "task": task,
            "tokens": chosen["tokens"] + rejected["tokens"],
            "checkpoint_forward": with_checkpoint["forward"],
            "checkpoint_backward": with_checkpoint["backward"],
            "plain_forward": without["forward"],
            "plain_backward": without["backward"],
            "loss_gap": abs(with_checkpoint["loss"] - without["loss"]),
            "relative_grad_l2": relative,
        })
        print(task, "relative", round(relative, 6), "backward", with_checkpoint["backward"], without["backward"], flush=True)
    destination = Path(__file__).resolve().parents[1] / "metrics/checkpoint_bench.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("bench_complete", flush=True)


if __name__ == "__main__":
    main()
