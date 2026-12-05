"""One rollout from the saved hybrid adapter, then one more hybrid step."""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from pilot import CHECKPOINT, EXP, MAX_NEW, OUT, PINNED, SCORE_RE, chat, clipped_ppo, generate, sha256

WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TITLE = "Five AI Agent Vendors Asked Us to Try Their Product This Week. Just One Got Deployed. Here's the Difference."


def main() -> None:
    if sha256(WEIGHTS) != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, OUT / "hybrid_adapter", is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    instruction = f"Write two sentences in the style of Jason Lemkin about: {TITLE}"
    original, original_lp, _ = generate(model, tokenizer, chat(tokenizer, instruction))
    critique, _, _ = generate(model, tokenizer, chat(tokenizer, f"Score the style match to Jason Lemkin from 0 to 5 and give one critique.\nTEXT: {original}\nReply as SCORE: <number> then CRITIQUE: <one sentence>"))
    revision, _, _ = generate(model, tokenizer, chat(tokenizer, f"{instruction}\n\nCritique: {critique}\nRevise the draft."))
    edit_text, _, _ = generate(model, tokenizer, chat(tokenizer, f"Score the style match to Jason Lemkin from 0 to 5.\nTEXT: {revision}\nReply with one number."))
    score = float(SCORE_RE.search(critique).group(1)) if SCORE_RE.search(critique) else 0.0
    edit_score = float(SCORE_RE.search(edit_text).group(1)) if SCORE_RE.search(edit_text) else 0.0
    model.train()
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    encoded = tokenizer(chat(tokenizer, instruction), return_tensors="pt").to(model.device)
    answer = tokenizer(original, add_special_tokens=False, return_tensors="pt").input_ids[0].to(model.device)
    ids = torch.cat([encoded["input_ids"][0], answer]).unsqueeze(0)
    logits = model(input_ids=ids).logits[:, :-1, :]
    new_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)[0, encoded["input_ids"].shape[1] - 1:]
    revision_prompt = chat(tokenizer, f"{instruction}\n\nCritique: {critique}\nRevise the draft.")
    encoded_edit = tokenizer(revision_prompt, return_tensors="pt").to(model.device)
    edit_ids = tokenizer(revision, add_special_tokens=False, return_tensors="pt").input_ids[0].to(model.device)
    ids_edit = torch.cat([encoded_edit["input_ids"][0], edit_ids]).unsqueeze(0)
    edit_logits = model(input_ids=ids_edit).logits[:, :-1, :]
    edit_lp = torch.log_softmax(edit_logits.float(), dim=-1).gather(-1, ids_edit[:, 1:].unsqueeze(-1)).squeeze(-1)[0, encoded_edit["input_ids"].shape[1] - 1:]
    loss = clipped_ppo(new_lp, original_lp[: new_lp.shape[0]].to(new_lp.device), score) + (-edit_score * torch.exp(edit_lp)).mean()
    loss.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-5).step()
    delta = float((watched.detach().float().cpu() - start).abs().sum())
    model.save_pretrained(OUT / "hybrid_refresh")
    report = {
        "score": score,
        "edit_score": edit_score,
        "critique": critique,
        "grad_norm": grad,
        "weight_delta": delta,
        "sha256": sha256(OUT / "hybrid_refresh" / "adapter_model.safetensors"),
        "checkpoint_unchanged": sha256(WEIGHTS) == EXPECTED,
    }
    (EXP / "metrics" / "refresh.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if grad == 0 or delta == 0:
        raise SystemExit("refresh step did not move the adapter")


if __name__ == "__main__":
    main()
