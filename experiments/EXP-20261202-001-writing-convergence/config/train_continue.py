"""Continue a preserved copy of joint step 120. Does not write that checkpoint."""
from __future__ import annotations

import hashlib
import json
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
SEED = 29871


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def require_hashes() -> None:
    found = dir_hash(STEP120)
    if found != STEP120_HASH:
        raise SystemExit(f"step 120 hash mismatch: {found}")
    found = dir_hash(PASS2)
    if found != PASS2_HASH:
        raise SystemExit(f"pass 2 hash mismatch: {found}")


def pack(tokenizer) -> list[dict]:
    cache = EXP / "metrics/packed_curriculum.pkl"
    if cache.is_file():
        import pickle
        return pickle.loads(cache.read_bytes())
    import pickle
    packed = []
    for line in (EXP / "raw/curriculum.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
        prompt_ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
        answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [EOT]
        item = {
            "id": row["id"], "kind": row["kind"], "medium": row.get("medium"), "task": row.get("task"),
            "topic": row.get("topic"), "input_ids": prompt_ids + answer_ids, "prompt_len": len(prompt_ids),
            "supervised": len(answer_ids),
        }
        item["tokens"] = len(item["input_ids"])
        if item["tokens"] <= LIMIT:
            packed.append(item)
        if len(packed) % 500 == 0:
            print(f"packed {len(packed)}", flush=True)
    cache.write_bytes(pickle.dumps(packed))
    return packed


def schedule(rows: list[dict], steps: int) -> list[dict]:
    rng = random.Random(SEED)
    def pool(predicate):
        found = [row for row in rows if predicate(row)]
        if not found:
            raise SystemExit("empty pool")
        return found
    long = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"blog", "dear_saastr", "qa", "continuation"})
    opening = pool(lambda row: row["kind"] == "persona" and row["medium"] == "opening")
    social = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"x", "linkedin"})
    topic = pool(lambda row: row["kind"] == "topic")
    ai = [row for row in topic if row.get("topic") == "AI adoption"]
    other_topic = [row for row in topic if row.get("topic") != "AI adoption"]
    guided = pool(lambda row: row["kind"] == "guided")
    style = pool(lambda row: row["kind"] == "style")
    dense = [row for row in rows if row["kind"] == "dense"]
    order = []
    ai_tokens = 0
    topic_tokens = 0
    for _ in range(steps):
        order.append(rng.choice(long))
        order.append(rng.choice(opening if rng.random() < 0.25 else long))
        choice = rng.choice(other_topic or topic)
        if ai and rng.random() < 0.20:
            trial = rng.choice(ai)
            projected = topic_tokens + trial["supervised"]
            if projected and (ai_tokens + trial["supervised"]) / projected <= 0.22:
                choice = trial
        order.append(choice)
        topic_tokens += choice["supervised"]
        if choice.get("topic") == "AI adoption":
            ai_tokens += choice["supervised"]
        roll = rng.random()
        if dense and roll < 0.50:
            order.append(rng.choice(dense))
        elif roll < 0.75:
            order.append(rng.choice(guided))
        elif roll < 0.90:
            order.append(rng.choice(style))
        else:
            order.append(rng.choice(social))
    return order


def exposure(order: list[dict]) -> dict:
    tokens = Counter()
    for row in order:
        tokens[row["kind"]] += row["supervised"]
    total = sum(tokens.values()) or 1
    topic_rows = [row for row in order if row["kind"] == "topic"]
    ai_tokens = sum(row["supervised"] for row in topic_rows if row.get("topic") == "AI adoption")
    topic_tokens = sum(row["supervised"] for row in topic_rows) or 1
    long_tokens = sum(row["supervised"] for row in order if row["medium"] in {"blog", "dear_saastr", "qa", "continuation", "opening"})
    return {
        "examples": len(order),
        "unique_ids": len({row["id"] for row in order}),
        "kinds": dict(Counter(row["kind"] for row in order)),
        "tokens": dict(tokens),
        "long_token_share": round(long_tokens / total, 4),
        "ai_topic_token_share": round(ai_tokens / topic_tokens, 4),
        "dense_examples": sum(1 for row in order if row["kind"] == "dense"),
        "topic_examples": len(topic_rows),
    }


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


def main() -> None:
    command = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    require_hashes()
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    rows = pack(tokenizer)
    order = schedule(rows, steps)
    report = exposure(order)
    report["packed_rows"] = len(rows)
    report["steps"] = steps
    report["sequence_limit"] = LIMIT
    if report["long_token_share"] < 0.50:
        raise SystemExit(f"long-form token share is too low: {report}")
    if report["ai_topic_token_share"] > 0.25:
        raise SystemExit(f"AI topic share is too high: {report}")
    (EXP / "metrics/planned_exposure.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if command == "plan":
        return
    if command != "train":
        raise SystemExit(command)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(STEP120), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    log_path = EXP / "metrics/continuation_s2048.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for index in range(steps):
        batches = order[index * 4:(index + 1) * 4]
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
            "lr": 2e-5,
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
        print(json.dumps(record), flush=True)
        if not torch.isfinite(torch.tensor(record["loss"])):
            raise SystemExit("stop: loss")
        if used >= 16200 and reserved > 17000:
            raise SystemExit("stop: dedicated memory is full and the allocator spilled")
        if record["step"] in {40, 80, 120}:
            model.save_pretrained(EXP / f"raw/continuation/step_{record['step']:04d}")
    model.save_pretrained(EXP / f"raw/continuation/step_{steps:04d}")


if __name__ == "__main__":
    main()
