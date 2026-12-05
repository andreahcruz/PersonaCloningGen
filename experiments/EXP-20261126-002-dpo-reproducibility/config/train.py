"""Two seeded replays of EXP-20261124-001. The preference file and checkpoint 250 are read-only."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
CACHE = ROOT / "experiments/EXP-20261124-001-authentic-dpo/metrics/reference_logprobs.json"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
MAX_LENGTH = 896
BETA = 0.1
STEPS = 24
LR = 5e-6
SEEDS = (299, 301)
SAVE_STEPS = {6, 12, 18, 24}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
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
    return {"input_ids": torch.tensor([ids]), "prompt_len": len(prompt_ids), "completion_tokens": len(answer_ids)}


def completion_logprob(model, batch) -> torch.Tensor:
    output = model(input_ids=batch["input_ids"].to(model.device))
    logits = output.logits[:, :-1, :]
    target = batch["input_ids"].to(model.device)[:, 1:]
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(target.shape[1], device=target.device)
    mask = positions >= (batch["prompt_len"] - 1)
    return token_lp[0, mask].sum()


def pairs() -> list[dict]:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = [
        "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
        "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
    ]
    if [row["id"] for row in rows] != expected:
        raise SystemExit("preference order does not match the archived 12 triples")
    return rows


def chat(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )


def logprobs(model, tokenizer, rows: list[dict]) -> list[dict]:
    cached = []
    with torch.inference_mode():
        for row in rows:
            prompt = chat(tokenizer, row["prompt"])
            chosen = pack(tokenizer, prompt, row["chosen"])
            rejected = pack(tokenizer, prompt, row["rejected"])
            cached.append({
                "id": row["id"],
                "chosen_logprob": float(completion_logprob(model, chosen)),
                "rejected_logprob": float(completion_logprob(model, rejected)),
                "chosen_completion_tokens": chosen["completion_tokens"],
                "rejected_completion_tokens": rejected["completion_tokens"],
            })
    return cached


def lora_l1(model, start: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for name, parameter in model.named_parameters():
        if name in start:
            total += float((parameter.detach().float().cpu() - start[name]).abs().sum())
    return total


def save_point(model, optimizer, directory: Path, step: int, seed: int) -> dict:
    adapter = directory / "adapter"
    model.save_pretrained(adapter)
    optimizer_path = directory / "optimizer.pt"
    torch.save(optimizer.state_dict(), optimizer_path)
    rng_path = directory / "rng.pt"
    torch.save({
        "step": step, "seed": seed,
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }, rng_path)
    return {
        "step": step,
        "adapter_sha256": dir_hash(adapter),
        "optimizer_sha256": sha256_file(optimizer_path),
        "rng_sha256": sha256_file(rng_path),
    }


def train_one(tokenizer, rows: list[dict], refs: dict, seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = load(tokenizer, CHECKPOINT, trainable=True)
    model.eval()
    row0 = rows[0]
    prompt0 = chat(tokenizer, row0["prompt"])
    with torch.inference_mode():
        chosen0 = float(completion_logprob(model, pack(tokenizer, prompt0, row0["chosen"])))
        rejected0 = float(completion_logprob(model, pack(tokenizer, prompt0, row0["rejected"])))
    identity = {
        "seed": seed,
        "step0_chosen_abs": abs(chosen0 - refs[row0["id"]]["chosen_logprob"]),
        "step0_rejected_abs": abs(rejected0 - refs[row0["id"]]["rejected_logprob"]),
    }
    print("step0", seed, identity, flush=True)
    model.train()
    before = sha256_file(CHECKPOINT / "adapter_model.safetensors")
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    log_path = EXP / "metrics" / f"seed_{seed}_steps.jsonl"
    panel_path = EXP / "metrics" / f"seed_{seed}_panel.jsonl"
    model.eval()
    panel = logprobs(model, tokenizer, rows)
    with panel_path.open("a", encoding="utf-8") as handle:
        for item in panel:
            item.update({"seed": seed, "step": 0})
            handle.write(json.dumps(item) + "\n")
    model.train()
    checkpoints = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step_index in range(STEPS):
        step = step_index + 1
        row = rows[step_index % len(rows)]
        prompt = chat(tokenizer, row["prompt"])
        chosen = pack(tokenizer, prompt, row["chosen"])
        rejected = pack(tokenizer, prompt, row["rejected"])
        tick = time.perf_counter()
        policy_chosen = completion_logprob(model, chosen)
        policy_rejected = completion_logprob(model, rejected)
        ref = refs[row["id"]]
        chosen_margin = policy_chosen - ref["chosen_logprob"]
        rejected_margin = policy_rejected - ref["rejected_logprob"]
        reward_chosen = BETA * chosen_margin
        reward_rejected = BETA * rejected_margin
        margin = reward_chosen - reward_rejected
        loss = -torch.nn.functional.logsigmoid(margin)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        elapsed = time.perf_counter() - tick
        record = {
            "seed": seed,
            "step": step,
            "pair_id": row["id"],
            "loss": float(loss.detach()),
            "policy_chosen_logprob": float(policy_chosen.detach()),
            "policy_rejected_logprob": float(policy_rejected.detach()),
            "ref_chosen_logprob": ref["chosen_logprob"],
            "ref_rejected_logprob": ref["rejected_logprob"],
            "implicit_reward_chosen": float(reward_chosen.detach()),
            "implicit_reward_rejected": float(reward_rejected.detach()),
            "preference_margin": float(margin.detach()),
            "preference_accuracy": int(float(margin.detach()) > 0),
            "grad_norm": float(grad_norm),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "adapter_l1_from_init": lora_l1(model, start),
            "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "step_seconds": round(elapsed, 3),
            "completion_tokens": chosen["completion_tokens"] + rejected["completion_tokens"],
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("step", seed, step, round(record["loss"], 4), round(record["preference_margin"], 3), flush=True)
        if step in SAVE_STEPS or step == 0:
            model.eval()
            panel = logprobs(model, tokenizer, rows)
            for item in panel:
                item.update({"seed": seed, "step": step})
            with panel_path.open("a", encoding="utf-8") as handle:
                for item in panel:
                    handle.write(json.dumps(item) + "\n")
            model.train()
        if step in SAVE_STEPS:
            point = save_point(model, optimizer, EXP / "raw" / f"seed_{seed}" / f"step_{step:02d}", step, seed)
            checkpoints.append(point)
            model.train()
            print("saved", seed, point["step"], point["adapter_sha256"][:12], flush=True)
    identity.update({
        "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == before,
        "checkpoints": checkpoints,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    })
    (EXP / "metrics" / f"seed_{seed}_identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed before training")
    rows = pairs()
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    frozen = load(tokenizer, CHECKPOINT, trainable=False)
    frozen.eval()
    computed = logprobs(frozen, tokenizer, rows)
    archived = {row["id"]: row for row in json.loads(CACHE.read_text(encoding="utf-8"))}
    mismatches = []
    for row in computed:
        old = archived[row["id"]]
        if row["chosen_logprob"] != old["ref_chosen"] or row["rejected_logprob"] != old["ref_rejected"]:
            mismatches.append({
                "id": row["id"],
                "chosen_abs": abs(row["chosen_logprob"] - old["ref_chosen"]),
                "rejected_abs": abs(row["rejected_logprob"] - old["ref_rejected"]),
            })
    (EXP / "metrics" / "reference_check.json").write_text(json.dumps({
        "pairs_sha256": sha256_file(PAIRS),
        "pair_ids": [row["id"] for row in rows],
        "cache_mismatches": mismatches,
    }, indent=2) + "\n", encoding="utf-8")
    print("reference_mismatches", len(mismatches), flush=True)
    del frozen
    torch.cuda.empty_cache()
    refs = {row["id"]: row for row in computed}
    for seed in SEEDS:
        train_one(tokenizer, rows, refs, seed)
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed during training")
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
