"""Bounded DPO from checkpoint 250, with cached frozen reference log probabilities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PRIOR = ROOT / "experiments/EXP-20261124-001-authentic-dpo"
WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED_WEIGHT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
MAX_LENGTH = 896
BETA = 0.1
STEPS = 24
LR = 5e-6


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def load(tokenizer, adapter, trainable: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    model.config.use_cache = False
    if trainable:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def pack(tokenizer, prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = MAX_LENGTH - len(prompt_ids)
    if room < 8:
        raise RuntimeError("prompt leaves no room for a completion")
    answer_ids = answer_ids[:room]
    ids = prompt_ids + answer_ids
    return {
        "input_ids": torch.tensor([ids]),
        "prompt_len": len(prompt_ids),
        "completion_tokens": len(answer_ids),
    }


def completion_logprob(model, batch) -> torch.Tensor:
    output = model(input_ids=batch["input_ids"].to(model.device))
    logits = output.logits[:, :-1, :]
    target = batch["input_ids"].to(model.device)[:, 1:]
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(target.shape[1], device=target.device)
    mask = positions >= (batch["prompt_len"] - 1)
    return (token_lp[0, mask]).sum()


def pairs() -> list[dict]:
    rows = [
        json.loads(line) for line in (PRIOR / "raw" / "pairs_base.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chosen = {
        json.loads(line)["id"]: json.loads(line)
        for line in (EXP / "raw" / "selected_extra.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    }
    for line in (EXP / "raw" / "rejected_extra.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source = chosen[row["id"]]
        text = (row.get("rejected") or "").strip()
        if len(text.split()) < 40:
            continue
        rows.append({
            "id": row["id"], "title": row["title"], "prompt": row["prompt"],
            "chosen": source["chosen"], "rejected": text,
            "chosen_words": source["chosen_words"], "rejected_words": len(text.split()),
        })
    return rows


def precompute(tokenizer, rows: list[dict]) -> list[dict]:
    model = load(tokenizer, CHECKPOINT, trainable=False)
    model.eval()
    cached = []
    with torch.inference_mode():
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
            )
            chosen = pack(tokenizer, prompt, row["chosen"])
            rejected = pack(tokenizer, prompt, row["rejected"])
            cached.append({
                "id": row["id"],
                "ref_chosen": float(completion_logprob(model, chosen)),
                "ref_rejected": float(completion_logprob(model, rejected)),
                "chosen_completion_tokens": chosen["completion_tokens"],
                "rejected_completion_tokens": rejected["completion_tokens"],
            })
            print("ref", row["id"], round(cached[-1]["ref_chosen"], 2), round(cached[-1]["ref_rejected"], 2), flush=True)
    del model
    torch.cuda.empty_cache()
    return cached


def train_dpo(tokenizer, rows: list[dict], refs: dict) -> dict:
    reference_dir = EXP / "raw" / "reference_adapter"
    if not reference_dir.exists():
        model = load(tokenizer, CHECKPOINT, trainable=False)
        model.save_pretrained(reference_dir)
        del model
        torch.cuda.empty_cache()
    model = load(tokenizer, reference_dir, trainable=True)
    model.eval()
    row0 = rows[0]
    prompt0 = tokenizer.apply_chat_template(
        [{"role": "user", "content": row0["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    with torch.inference_mode():
        chosen0 = completion_logprob(model, pack(tokenizer, prompt0, row0["chosen"]))
        rejected0 = completion_logprob(model, pack(tokenizer, prompt0, row0["rejected"]))
    checks = {
        "reference_identity": "cached log probabilities from frozen checkpoint 250; policy initializes from a saved copy of that adapter",
        "step0_chosen_abs": abs(float(chosen0) - refs[row0["id"]]["ref_chosen"]),
        "step0_rejected_abs": abs(float(rejected0) - refs[row0["id"]]["ref_rejected"]),
        "prompt_mask": "completion tokens only; prompt tokens are excluded from the sum",
    }
    model.train()
    before = file_hash(CHECKPOINT)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    watched_name, watched = next((name, p) for name, p in model.named_parameters() if p.requires_grad)
    start = watched.detach().float().cpu().clone()
    losses = []
    for step in range(STEPS):
        row = rows[step % len(rows)]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"])
        rejected = pack(tokenizer, prompt, row["rejected"])
        policy_chosen = completion_logprob(model, chosen)
        policy_rejected = completion_logprob(model, rejected)
        ref = refs[row["id"]]
        chosen_margin = policy_chosen - ref["ref_chosen"]
        rejected_margin = policy_rejected - ref["ref_rejected"]
        loss = -torch.nn.functional.logsigmoid(BETA * (chosen_margin - rejected_margin))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        if step == 0:
            checks["grad_norm"] = float(grad_norm)
            checks["policy_chosen_logprob"] = float(policy_chosen.detach())
            checks["policy_rejected_logprob"] = float(policy_rejected.detach())
            checks["ref_chosen_logprob"] = ref["ref_chosen"]
            checks["ref_rejected_logprob"] = ref["ref_rejected"]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step == 0:
            checks["first_step_weight_delta"] = float((watched.detach().float().cpu() - start).abs().sum())
        if step % 4 == 0 or step == STEPS - 1:
            print("dpo", step, round(losses[-1], 4), flush=True)
    out = EXP / "raw" / "dpo_adapter"
    model.save_pretrained(out)
    reloaded = load(tokenizer, out, trainable=False)
    reloaded_weight = dict(reloaded.named_parameters())[watched_name].detach().float().cpu()
    checks["reload_max_abs"] = float((watched.detach().float().cpu() - reloaded_weight).abs().max())
    del model, reloaded
    torch.cuda.empty_cache()
    checks["losses_last"] = losses[-1]
    checks["checkpoint250_unchanged"] = file_hash(CHECKPOINT) == before
    checks["adapter_sha256"] = file_hash(out)
    checks["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return checks


def train_sft(tokenizer, rows: list[dict]) -> dict:
    model = load(tokenizer, EXP / "raw" / "reference_adapter", trainable=True)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    losses = []
    for step in range(STEPS):
        row = rows[step % len(rows)]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        batch = pack(tokenizer, prompt, row["chosen"])
        labels = batch["input_ids"].clone()
        labels[:, : batch["prompt_len"]] = -100
        output = model(input_ids=batch["input_ids"].to(model.device), labels=labels.to(model.device))
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(output.loss.detach()))
        if step % 4 == 0 or step == STEPS - 1:
            print("sft", step, round(losses[-1], 4), flush=True)
    out = EXP / "raw" / "sft_adapter"
    model.save_pretrained(out)
    del model
    torch.cuda.empty_cache()
    return {"loss_last": losses[-1], "steps": STEPS, "sha256": file_hash(out)}


def main() -> None:
    if not (EXP / "SCALING_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    weight_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if weight_hash != EXPECTED_WEIGHT:
        raise SystemExit("checkpoint 250 weights do not match the recorded hash")
    rows = pairs()
    if len(rows) < 8:
        raise SystemExit(f"too few pairs: {len(rows)}")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ref_path = EXP / "metrics" / "reference_logprobs.json"
    if ref_path.exists():
        cached = json.loads(ref_path.read_text(encoding="utf-8"))
    else:
        cached = precompute(tokenizer, rows)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    refs = {row["id"]: row for row in cached}
    torch.cuda.reset_peak_memory_stats()
    dpo = train_dpo(tokenizer, rows, refs)
    report = {
        "beta": BETA, "steps": STEPS, "learning_rate": LR, "max_length": MAX_LENGTH,
        "pairs": len(rows), "dpo": dpo, "rejection_source": "base",
        "nested_with": "EXP-20261124-001 base-rejection pairs plus 20 added train articles",
        "steps_held_at": 24,
        "continued_sft": "EXP-20261124-001 sft adapter, same chosen articles and step count, not retrained",
        "weight_decay": 0.01,
        "optimizer": "AdamW defaults besides learning rate",
        "lora": "checkpoint 250 adapter, r=16, alpha=32, dropout=0, all linear projections",
    }
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if dpo["grad_norm"] == 0 or dpo["first_step_weight_delta"] == 0:
        raise SystemExit("DPO step did not change the adapter")
    if not dpo["checkpoint250_unchanged"]:
        raise SystemExit("checkpoint 250 changed")


if __name__ == "__main__":
    main()
