"""Matched interleaved coverage pass from joint step 120.

Reads the DEC-044 packed rows and the audited visit order. Writes only this
experiment. Does not call the finished coverage trainer and does not open its
resume slot.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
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
OLD = ROOT / "experiments/EXP-20261202-001-writing-convergence"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
STEP120 = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint/step_0120"
STEP120_HASH = "8a5b02ccbba5a537e8d8c7259361ae4db380835c82989fe0fffeced8f1141b64"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
PASS2_HASH = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
CURRICULUM = OLD / "raw/coverage_curriculum.jsonl"
CURRICULUM_HASH = "bf25b2f203d78be2e857fbfd78bbe625393b49c9cd11af9eeb9a6542420351bc"
PACKED = OLD / "metrics/coverage_packed.pkl"
ORDER_CSV = OLD / "audit/PROPOSED_INTERLEAVED_ORDER.csv"
EXPECTED_ROWS = 14525
EXPECTED_TOKENS = 3490389
LIMIT = 2048
BASE_LR = 2e-5
EPOCH2_LR = 5e-6
SEED = 29872


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def learning_rate(step: int, total: int, base: float, floor_ratio: float) -> float:
    warmup = max(1, int(total * 0.03))
    if step <= warmup:
        return base * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    scale = floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return base * scale


def require_frozen() -> None:
    if dir_hash(STEP120) != STEP120_HASH:
        raise SystemExit("step 120 hash mismatch")
    if dir_hash(PASS2) != PASS2_HASH:
        raise SystemExit("pass 2 hash mismatch")
    found = file_hash(CURRICULUM)
    if found != CURRICULUM_HASH:
        raise SystemExit(f"curriculum hash mismatch: {found}")


def load_order() -> list[dict]:
    packed = pickle.loads(PACKED.read_bytes())
    by_id = {row["id"]: row for row in packed}
    visits = []
    with ORDER_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["position"]))
    for row in rows:
        item = by_id.get(row["row_id"])
        if item is None:
            raise SystemExit(f"order id missing from packed rows: {row['row_id']}")
        if int(row["supervised_tokens"]) != int(item["supervised"]):
            raise SystemExit(f"token mismatch for {row['row_id']}")
        if len(item["input_ids"]) > LIMIT:
            raise SystemExit(f"over-limit row survived packing: {row['row_id']}")
        visits.append(item)
    ids = [row["id"] for row in visits]
    if len(visits) != EXPECTED_ROWS or len(set(ids)) != EXPECTED_ROWS:
        raise SystemExit(f"row count {len(visits)} unique {len(set(ids))}")
    if set(ids) != set(by_id):
        raise SystemExit("order membership differs from the packed curriculum")
    tokens = sum(row["supervised"] for row in visits)
    if tokens != EXPECTED_TOKENS:
        raise SystemExit(f"supervised tokens {tokens}")
    longest = 1
    run = 1
    for previous, current in zip(visits, visits[1:]):
        run = run + 1 if current.get("medium") == previous.get("medium") else 1
        longest = max(longest, run)
    if longest > 15:
        raise SystemExit(f"schedule is not interleaved: longest medium run {longest}")
    report = {
        "rows": len(visits),
        "unique_ids": len(set(ids)),
        "supervised_tokens": tokens,
        "prompt_tokens": sum(row["prompt_len"] for row in visits),
        "longest_same_medium_run": longest,
        "steps": math.ceil(len(visits) / 4),
        "curriculum_sha256": CURRICULUM_HASH,
        "order_csv": str(ORDER_CSV),
        "pass2_hash": PASS2_HASH,
        "step120_hash": STEP120_HASH,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/schedule_verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return visits


def token_sum(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    target = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return loss[batch["prompt_len"] - 1:].sum()


def nvidia_used() -> float:
    import subprocess
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def milestones(total: int) -> set[int]:
    found = {max(1, int(round(total * fraction))) for fraction in (0.10, 0.25, 0.50, 0.75, 1.0)}
    found.add(total)
    return found


def run(order: list[dict], phase: str, start: Path, base_lr: float, floor_ratio: float, load_optimizer: bool) -> None:
    log_path = EXP / "metrics" / f"{phase}.jsonl"
    resume = EXP / "raw" / phase / "resume"
    resume_step = 0
    marker = resume / "resume_step.json"
    if marker.is_file():
        resume_step = int(json.loads(marker.read_text(encoding="utf-8"))["step"])
    done = 0
    if log_path.is_file():
        done = sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if done > resume_step:
        kept = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()][:resume_step]
        log_path.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")
        done = resume_step
    total = math.ceil(len(order) / 4)
    if done >= total:
        print(json.dumps({"status": "already_complete", "phase": phase, "steps": done}), flush=True)
        return
    weights = resume if done and (resume / "adapter_config.json").is_file() else start
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(weights), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=base_lr, weight_decay=0.01)
    optimizer_path = resume / "optimizer.pt"
    if load_optimizer and weights == resume and optimizer_path.is_file():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    torch.manual_seed(SEED)
    saves = milestones(total)
    for index in range(done, total):
        batches = order[index * 4:(index + 1) * 4]
        rate = learning_rate(index + 1, total, base_lr, floor_ratio)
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
            "phase": phase,
            "step": index + 1,
            "loss": round(running / planned, 4),
            "lr": rate,
            "grad_norm": round(float(grad), 4),
            "supervised_tokens": planned,
            "kinds": dict(Counter(batch["kind"] for batch in batches)),
            "media": dict(Counter(batch.get("medium") for batch in batches)),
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
                model.save_pretrained(EXP / "raw" / phase / f"step_{step:04d}")
            resume.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(resume)
            torch.save(optimizer.state_dict(), resume / "optimizer.pt")
            (resume / "resume_step.json").write_text(
                json.dumps({"step": step, "phase": phase, "start": str(start)}),
                encoding="utf-8",
            )
    print(json.dumps({"status": "complete", "phase": phase, "steps": total}), flush=True)


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "verify"
    require_frozen()
    order = load_order()
    if command == "verify":
        return
    if command == "train":
        run(order, "interleaved", STEP120, BASE_LR, 0.1, True)
        return
    if command == "epoch2":
        start = EXP / "raw/interleaved/step_3632"
        if not (start / "adapter_config.json").is_file():
            raise SystemExit("epoch 2 requires the finished interleaved checkpoint")
        run(order, "epoch2", start, EPOCH2_LR, 0.2, True)
        return
    raise SystemExit(command)


if __name__ == "__main__":
    main()
