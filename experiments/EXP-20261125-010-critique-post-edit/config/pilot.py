"""One hybrid update and one ordinary-PPO control. The critic is a prompted Llama, not the released GRM."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
OUT = Path(r"D:\hf-models\cpe\EXP-20261125-010")
MAX_NEW = 48
SCORE_RE = re.compile(r"(?:SCORE:\s*)?(-?\d+(?:\.\d+)?)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(trainable: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT, is_trainable=trainable)
    model.config.use_cache = not trainable
    if trainable:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def titles() -> list[str]:
    skip = {"blog:1"}
    for path in (DEV, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    skip.add(row["id"])
    found = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == "blog" and row["id"] not in skip and row.get("title"):
            found.append(row["title"])
        if len(found) == 2:
            return found
    raise SystemExit("not enough train titles")


def chat(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, prompt: str) -> tuple[str, torch.Tensor, int]:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = int(encoded["input_ids"].shape[1])
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        full = output
        logits = model(input_ids=full).logits[:, :-1, :]
        target = full[:, 1:]
        token_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        text = tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True).strip()
        saved = token_lp[0, prompt_len - 1:].detach().cpu()
    if was_training:
        model.train()
    return text, saved, prompt_len


def clipped_ppo(new_lp, old_lp, advantage: float) -> torch.Tensor:
    ratio = torch.exp(new_lp - old_lp)
    unclipped = -advantage * ratio
    clipped = -advantage * torch.clamp(ratio, 0.8, 1.2)
    return torch.maximum(unclipped, clipped).mean()


def main() -> None:
    if sha256(WEIGHTS) != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    chosen = titles()
    model = load(True)
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    rollouts = []
    for title in chosen:
        instruction = f"Write two sentences in the style of Jason Lemkin about: {title}"
        prompt = chat(tokenizer, instruction)
        original, original_lp, _ = generate(model, tokenizer, prompt)
        critique_prompt = chat(tokenizer, f"Score the style match to Jason Lemkin from 0 to 5 and give one critique.\nTEXT: {original}\nReply as SCORE: <number> then CRITIQUE: <one sentence>")
        critique, _, _ = generate(model, tokenizer, critique_prompt)
        match = SCORE_RE.search(critique)
        score = float(match.group(1)) if match else 0.0
        revision_prompt = chat(tokenizer, f"{instruction}\n\nCritique: {critique}\nRevise the draft.")
        revision, revision_lp, _ = generate(model, tokenizer, revision_prompt)
        edit_prompt = chat(tokenizer, f"Score the style match to Jason Lemkin from 0 to 5.\nTEXT: {revision}\nReply with one number.")
        edit_critique, _, _ = generate(model, tokenizer, edit_prompt)
        edit_match = SCORE_RE.search(edit_critique)
        edit_score = float(edit_match.group(1)) if edit_match else 0.0
        rollouts.append({
            "title": title, "original": original, "critique": critique, "revision": revision,
            "score": score, "edit_score": edit_score, "edit_critique": edit_critique,
            "original_lp": original_lp, "revision_lp": revision_lp,
        })
        print(title[:40], score, edit_score, len(original.split()), flush=True)
    # One on-policy sample per prompt. The released split then sets the group mean to 0, so the advantage is the sample's own score.
    model.train()
    total = []
    for row in rollouts:
        advantage = row["score"]
        prompt = chat(tokenizer, f"Write two sentences in the style of Jason Lemkin about: {row['title']}")
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        answer = tokenizer(row["original"], add_special_tokens=False, return_tensors="pt").input_ids[0].to(model.device)
        ids = torch.cat([encoded["input_ids"][0], answer])[: encoded["input_ids"].shape[1] + MAX_NEW].unsqueeze(0)
        logits = model(input_ids=ids).logits[:, :-1, :]
        target = ids[:, 1:]
        new_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)[0, encoded["input_ids"].shape[1] - 1:]
        old = row["original_lp"][: new_lp.shape[0]].to(new_lp.device)
        total.append(clipped_ppo(new_lp, old, advantage))
        revision_prompt = chat(tokenizer, f"Write two sentences in the style of Jason Lemkin about: {row['title']}\n\nCritique: {row['critique']}\nRevise the draft.")
        encoded = tokenizer(revision_prompt, return_tensors="pt").to(model.device)
        answer = tokenizer(row["revision"], add_special_tokens=False, return_tensors="pt").input_ids[0].to(model.device)
        ids = torch.cat([encoded["input_ids"][0], answer])[: encoded["input_ids"].shape[1] + MAX_NEW].unsqueeze(0)
        logits = model(input_ids=ids).logits[:, :-1, :]
        target = ids[:, 1:]
        edit_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)[0, encoded["input_ids"].shape[1] - 1:]
        total.append((-row["edit_score"] * torch.exp(edit_lp)).mean())
    loss = torch.stack(total).mean()
    loss.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-5)
    optimizer.step()
    delta = float((watched.detach().float().cpu() - start).abs().sum())
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT / "hybrid_adapter")
    del model
    torch.cuda.empty_cache()
    control = load(True)
    control.train()
    control_start = next(parameter for parameter in control.parameters() if parameter.requires_grad).detach().float().cpu().clone()
    control_terms = []
    for row in rollouts:
        advantage = row["score"]
        prompt = chat(tokenizer, f"Write two sentences in the style of Jason Lemkin about: {row['title']}")
        encoded = tokenizer(prompt, return_tensors="pt").to(control.device)
        answer = tokenizer(row["original"], add_special_tokens=False, return_tensors="pt").input_ids[0].to(control.device)
        ids = torch.cat([encoded["input_ids"][0], answer]).unsqueeze(0)
        logits = control(input_ids=ids).logits[:, :-1, :]
        target = ids[:, 1:]
        new_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)[0, encoded["input_ids"].shape[1] - 1:]
        old = row["original_lp"][: new_lp.shape[0]].to(new_lp.device)
        control_terms.append(clipped_ppo(new_lp, old, advantage))
    control_loss = torch.stack(control_terms).mean()
    control_loss.backward()
    control_grad = float(torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0))
    torch.optim.AdamW((parameter for parameter in control.parameters() if parameter.requires_grad), lr=1e-5).step()
    control_watched = next(parameter for parameter in control.parameters() if parameter.requires_grad)
    control_delta = float((control_watched.detach().float().cpu() - control_start).abs().sum())
    control.save_pretrained(OUT / "ppo_control")
    del control
    torch.cuda.empty_cache()
    report = {
        "critic": "prompted Llama 3.1 checkpoint 250, not PersonalAILab/GRM-Qwen2.5-14B-Instruct",
        "grad_norm": grad,
        "weight_delta": delta,
        "checkpoint_unchanged": sha256(WEIGHTS) == EXPECTED,
        "hybrid_sha256": sha256(OUT / "hybrid_adapter" / "adapter_model.safetensors"),
        "parsed_scores": [row["score"] for row in rollouts],
        "edit_scores": [row["edit_score"] for row in rollouts],
        "advantage": "one on-policy sample per prompt, so the released GRPO split uses mean 0 and the sample's own score",
        "objective": "clipped PPO on the original tokens plus exp(log p) on the critique-conditioned revision tokens",
        "ordinary_ppo_grad_norm": control_grad,
        "ordinary_ppo_weight_delta": control_delta,
        "ordinary_ppo_sha256": sha256(OUT / "ppo_control" / "adapter_model.safetensors"),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "rollouts.json").write_text(json.dumps([{key: value for key, value in row.items() if not key.endswith("_lp")} for row in rollouts], indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if grad == 0 or delta == 0 or not report["checkpoint_unchanged"]:
        raise SystemExit("hybrid update did not change a separate adapter")


if __name__ == "__main__":
    main()
