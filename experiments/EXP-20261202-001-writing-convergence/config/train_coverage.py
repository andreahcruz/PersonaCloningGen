"""One unique coverage pass from joint step 120.

Does not write step 120, pass 2, or the 40-step continuation.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
STEP120 = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint/step_0120"
STEP120_HASH = "8a5b02ccbba5a537e8d8c7259361ae4db380835c82989fe0fffeced8f1141b64"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
PASS2_HASH = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
LIMIT = 2048
EOT = 128009
BASE_LR = 2e-5
MIN_LR = 2e-6
SEED = 29872


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def require_hashes() -> None:
    if dir_hash(STEP120) != STEP120_HASH:
        raise SystemExit("step 120 hash mismatch")
    if dir_hash(PASS2) != PASS2_HASH:
        raise SystemExit("pass 2 hash mismatch")


def pack(tokenizer) -> list[dict]:
    source = EXP / "raw/coverage_curriculum.jsonl"
    stamp = f"{source.stat().st_size}:{source.stat().st_mtime_ns}"
    cache = EXP / "metrics/coverage_packed.pkl"
    stamp_path = EXP / "metrics/coverage_packed.stamp"
    if cache.is_file() and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8") == stamp:
        return pickle.loads(cache.read_bytes())
    packed = []
    dropped = 0
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
            prompt_ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
            answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [EOT]
            item = {
                "id": row["id"],
                "kind": row["kind"],
                "medium": row.get("medium"),
                "topic": row.get("topic"),
                "group_id": row.get("group_id"),
                "input_ids": prompt_ids + answer_ids,
                "prompt_len": len(prompt_ids),
                "supervised": len(answer_ids),
            }
            if len(item["input_ids"]) <= LIMIT:
                packed.append(item)
            else:
                dropped += 1
            if (len(packed) + dropped) % 1000 == 0:
                print(json.dumps({"packed": len(packed), "over_limit": dropped}), flush=True)
    cache.write_bytes(pickle.dumps(packed))
    stamp_path.write_text(stamp, encoding="utf-8")
    (EXP / "metrics/coverage_pack.json").write_text(json.dumps({"packed": len(packed), "over_limit": dropped}, indent=2), encoding="utf-8")
    return packed


def coverage_order(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    pools = {
        "long": [row for row in rows if row["kind"] == "persona" and row["medium"] in {"blog", "dear_saastr", "qa", "opening", "continuation"}],
        "social": [row for row in rows if row["kind"] == "persona" and row["medium"] in {"x", "linkedin"}],
        "topic": [row for row in rows if row["kind"] == "topic"],
        "dense": [row for row in rows if row["kind"] == "dense"],
        "realization": [row for row in rows if row["kind"] == "realization"],
        "guided": [row for row in rows if row["kind"] == "guided"],
        "style": [row for row in rows if row["kind"] == "style"],
    }
    for pool in pools.values():
        rng.shuffle(pool)

    def take(prefer: list[str]) -> dict | None:
        for name in prefer:
            if pools[name]:
                return pools[name].pop()
        for pool in pools.values():
            if pool:
                return pool.pop()
        return None

    order = []
    preferences = (
        ["long"],
        ["social"],
        ["topic"],
        ["dense", "realization", "guided", "style"],
    )
    while any(pools.values()):
        for prefer in preferences:
            item = take(prefer)
            if item is not None:
                order.append(item)
    return order


def exposure(rows: list[dict], order: list[dict]) -> dict:
    tokens = Counter()
    for row in order:
        tokens[row["kind"]] += row["supervised"]
    total = sum(tokens.values()) or 1
    topic_tokens = sum(row["supervised"] for row in order if row["kind"] == "topic") or 1
    ai_tokens = sum(row["supervised"] for row in order if row["kind"] == "topic" and row.get("topic") == "AI adoption")
    long_tokens = sum(row["supervised"] for row in order if row["medium"] in {"blog", "dear_saastr", "qa", "opening", "continuation"})
    return {
        "packed_rows": len(rows),
        "examples": len(order),
        "unique_ids": len({row["id"] for row in order}),
        "unique_groups": len({row.get("group_id") for row in order if row.get("group_id")}),
        "steps": math.ceil(len(order) / 4),
        "kinds": dict(Counter(row["kind"] for row in order)),
        "media": dict(Counter(row["medium"] for row in order)),
        "topics": dict(Counter(row.get("topic") for row in order if row["kind"] == "topic")),
        "supervised_tokens": sum(tokens.values()),
        "tokens_by_kind": dict(tokens),
        "long_token_share": round(long_tokens / total, 4),
        "ai_topic_token_share": round(ai_tokens / topic_tokens, 4),
        "sequence_limit": LIMIT,
        "learning_rate": {"start": BASE_LR, "end": MIN_LR, "warmup_fraction": 0.03},
        "start_checkpoint": str(STEP120),
    }


def learning_rate(step: int, total: int) -> float:
    warmup = max(1, int(total * 0.03))
    if step <= warmup:
        return BASE_LR * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    return BASE_LR * scale


def nvidia_used() -> float:
    import subprocess
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def token_sum(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    target = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return loss[batch["prompt_len"] - 1:].sum()


def milestones(total: int) -> set[int]:
    found = {max(1, int(round(total * fraction))) for fraction in (0.10, 0.25, 0.50, 0.75, 1.0)}
    found.add(total)
    return found


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "plan"
    require_hashes()
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    rows = pack(tokenizer)
    order = coverage_order(rows)
    report = exposure(rows, order)
    (EXP / "metrics/coverage_plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if command == "plan":
        return
    if command != "train":
        raise SystemExit(command)
    log_path = EXP / "metrics/coverage_s2048.jsonl"
    resume = EXP / "raw/coverage/resume"
    resume_step = 0
    marker = resume / "resume_step.json"
    if marker.is_file():
        resume_step = int(json.loads(marker.read_text(encoding="utf-8"))["step"])
    done = 0
    if log_path.is_file():
        done = sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if done > resume_step:
        kept = []
        if log_path.is_file():
            kept = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()][:resume_step]
        log_path.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")
        done = resume_step
    total = report["steps"]
    if done >= total:
        print(json.dumps({"status": "already_complete", "steps": done}), flush=True)
        return
    start = STEP120
    if done and (resume / "adapter_config.json").is_file():
        start = resume
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(start), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=BASE_LR, weight_decay=0.01)
    optimizer_path = EXP / "raw/coverage/resume/optimizer.pt"
    if start == resume and optimizer_path.is_file():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    saves = milestones(total)
    for index in range(done, total):
        batches = order[index * 4:(index + 1) * 4]
        rate = learning_rate(index + 1, total)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        planned = sum(batch["supervised"] for batch in batches)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        running = 0.0
        for batch in batches:
            piece = token_sum(model, batch)
            (piece / planned).backward()
            running += float(piece.detach())
        grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        torch.cuda.empty_cache()
        used = nvidia_used()
        record = {
            "step": index + 1,
            "loss": round(running / planned, 4),
            "lr": rate,
            "grad_norm": round(float(grad), 4),
            "supervised_tokens": planned,
            "kinds": dict(Counter(batch["kind"] for batch in batches)),
            "seconds": round(time.perf_counter() - started, 3),
            "torch_peak_allocated_mib": round(allocated, 1),
            "torch_peak_reserved_mib": round(reserved, 1),
            "dedicated_used_mib": used,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if index % 25 == 0 or record["step"] in saves:
            print(json.dumps(record), flush=True)
        if not math.isfinite(record["loss"]):
            raise SystemExit("stop: loss")
        if used >= 16200 and reserved > 17000:
            raise SystemExit("stop: dedicated memory is full and the allocator spilled")
        step = record["step"]
        if step in saves or step % 250 == 0:
            if step in saves:
                model.save_pretrained(EXP / "raw/coverage" / f"step_{step:04d}")
            resume_dir = EXP / "raw/coverage/resume"
            model.save_pretrained(resume_dir)
            torch.save(optimizer.state_dict(), resume_dir / "optimizer.pt")
            (resume_dir / "resume_step.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    print(json.dumps({"status": "complete", "steps": total}), flush=True)


if __name__ == "__main__":
    main()
