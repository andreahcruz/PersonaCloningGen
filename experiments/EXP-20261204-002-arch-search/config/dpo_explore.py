"""Exploratory DPO from a saved SFT adapter.

The preference prompts are the existing context-free pairs. They are not
rewritten with retrieval, because those chosen answers were not written
against this experiment's evidence. The reference policy is the SFT adapter
that is loaded before any DPO step. The SFT checkpoint is not overwritten.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))
from bench_train import REPOS, load_unsloth  # noqa: E402

PAIRS = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl"
BETA = 0.1
LR = 5e-7
EOT = 128009
SEED = 29805
LIMIT = 2048


def pack(tokenizer, prompt: str, answer: str) -> dict | None:
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    prompt_ids = encoded["input_ids"]
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [EOT]
    item = {"input_ids": list(prompt_ids) + answer_ids, "prompt_len": len(prompt_ids)}
    if len(item["input_ids"]) > LIMIT:
        return None
    return item


def selected_pairs(tokenizer) -> list[dict]:
    rng = random.Random(SEED)
    buckets = {medium: [] for medium in ("blog", "linkedin", "x")}
    with PAIRS.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("medium") not in buckets:
                continue
            chosen = pack(tokenizer, row["prompt"], row["chosen"])
            rejected = pack(tokenizer, row["prompt"], row["rejected"])
            if chosen is None or rejected is None:
                continue
            buckets[row["medium"]].append({
                "id": row["id"],
                "medium": row["medium"],
                "corruption": row["corruption"],
                "chosen": chosen,
                "rejected": rejected,
            })
    picked = []
    for medium, count in (("blog", 11), ("linkedin", 11), ("x", 10)):
        rows = buckets[medium][:]
        rng.shuffle(rows)
        picked.extend(rows[:count])
    rng.shuffle(picked)
    return picked


def logprob(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    target = ids[:, 1:]
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return token_lp[0, batch["prompt_len"] - 1:].sum()


def main() -> None:
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    steps = int(sys.argv[1])
    source = sys.argv[2]
    ids = json.loads((EXP / "raw/dpo_ids.json").read_text(encoding="utf-8"))
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, _load, _adapter = load_unsloth(REPOS["3b"], "bf16", LIMIT, True, SEED)
    pairs = selected_pairs(tokenizer)
    (EXP / "raw/dpo_pairs.json").write_text(json.dumps([{"id": row["id"], "medium": row["medium"], "corruption": row["corruption"]} for row in pairs], indent=2), encoding="utf-8")
    model.config.use_cache = False
    log_path = EXP / "metrics/dpo_log.jsonl"
    done = set()
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    for config_id in ids:
        if config_id in done:
            continue
        state = load_file(EXP / "raw/adapters" / config_id / source / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        model.eval()
        refs = {}
        with torch.inference_mode():
            for row in pairs:
                refs[row["id"]] = {
                    "chosen": float(logprob(model, row["chosen"])),
                    "rejected": float(logprob(model, row["rejected"])),
                }
        model.train()
        optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=LR, weight_decay=0.0)
        started = time.perf_counter()
        last = None
        for step, row in enumerate(pairs[:steps], start=1):
            optimizer.zero_grad(set_to_none=True)
            ref = refs[row["id"]]
            with torch.inference_mode():
                chosen_value = float(logprob(model, row["chosen"]))
                rejected_value = float(logprob(model, row["rejected"]))
            margin = BETA * ((chosen_value - ref["chosen"]) - (rejected_value - ref["rejected"]))
            weight = float(torch.sigmoid(torch.tensor(-margin))) * BETA
            chosen_lp = logprob(model, row["chosen"])
            (-weight * chosen_lp).backward()
            del chosen_lp
            rejected_lp = logprob(model, row["rejected"])
            (weight * rejected_lp).backward()
            del rejected_lp
            torch.nn.utils.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 0.3)
            optimizer.step()
            last = {"step": step, "loss": round(float(-torch.nn.functional.logsigmoid(torch.tensor(margin))), 4), "margin": round(margin, 4), "medium": row["medium"]}
        destination = EXP / "raw/adapters" / config_id / "dpo_0032"
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination)
        record = {"id": config_id, "source": source, "steps": steps, "seconds": round(time.perf_counter() - started, 2), "last": last, "reference_pairs": len(refs)}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        del optimizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
