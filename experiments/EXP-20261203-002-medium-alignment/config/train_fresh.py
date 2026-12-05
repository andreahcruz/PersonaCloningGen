"""Fresh LoRA runs for the medium-alignment experiment.

Does not call train_coverage.py. Does not write pass 2 or step 735.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
DPO = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED = {
    PASS2: "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    DPO: "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EOT = 128009
LIMIT = 2048
FILES = {
    "x": EXP / "raw/x_specialist.jsonl",
    "context-free": EXP / "raw/context_free.jsonl",
    "context-aware": EXP / "raw/context_aware.jsonl",
}


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def nvidia_used() -> float:
    import subprocess
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def learning_rate(step: int, total: int) -> float:
    base = 2e-5
    floor_ratio = 0.1
    warmup = max(1, int(total * 0.03))
    if step <= warmup:
        return base * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    scale = floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return base * scale


def pack(tokenizer, path: Path) -> list[dict]:
    packed = []
    dropped = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
            prompt_ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
            answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [EOT]
            item = {
                "id": row["id"],
                "kind": row.get("kind"),
                "medium": row.get("medium"),
                "input_ids": prompt_ids + answer_ids,
                "prompt_len": len(prompt_ids),
                "supervised": len(answer_ids),
            }
            if len(item["input_ids"]) <= LIMIT:
                packed.append(item)
            else:
                dropped += 1
    return packed, dropped


def token_sum(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    target = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return loss[batch["prompt_len"] - 1:].sum()


def train(phase: str) -> None:
    for path, expected in EXPECTED.items():
        found = dir_hash(path)
        if found != expected:
            raise SystemExit(f"frozen hash mismatch for {path}")
    if nvidia_used() > 8000:
        raise SystemExit("GPU already has a large allocation; not starting a second training job")
    destination = EXP / "raw" / phase
    if destination.resolve().is_relative_to(PASS2.resolve()) or destination.resolve().is_relative_to(DPO.resolve()):
        raise SystemExit("refusing to write a frozen adapter")
    if phase == "context-aware":
        sample = json.loads(FILES[phase].read_text(encoding="utf-8").splitlines()[0])
        if sample.get("context_renderer") != "generator-context.v1":
            raise SystemExit("context-aware rows must be rendered by generator-context.v1")
        sys.path.insert(0, str(EXP / "config"))
        from render_context import render
        if sample["messages"] != render(sample["context_payload"]):
            raise SystemExit("context-aware messages do not match render(context_payload)")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    packed, dropped = pack(tokenizer, FILES[phase])
    if phase.startswith("context") and dropped:
        raise SystemExit("matched pair must not drop rows inside the trainer")
    total = math.ceil(len(packed) / 4)
    supervised = sum(row["supervised"] for row in packed)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / f"{phase}_pack.json").write_text(json.dumps({
        "phase": phase,
        "packed": len(packed),
        "dropped_over_2048": dropped,
        "steps": total,
        "supervised_tokens": supervised,
        "learning_rate": "2e-5 cosine to 2e-6",
        "optimizer": "AdamW weight_decay 0.01",
        "clip": 0.3,
        "loss": "supervised token sum divided by supervised tokens in the four-row group",
        "sequence_limit": LIMIT,
        "start": "fresh LoRA on pinned base",
    }, indent=2), encoding="utf-8")
    log_path = EXP / "metrics" / f"{phase}.jsonl"
    resume = destination / "resume"
    done = 0
    if log_path.is_file():
        done = sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if done >= total:
        print(json.dumps({"status": "already_complete", "phase": phase, "steps": done}), flush=True)
        return
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    if done and (resume / "adapter_config.json").is_file():
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, str(resume), is_trainable=True)
    else:
        torch.manual_seed(29877)
        model = get_peft_model(base, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS,
        ))
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    optimizer_path = resume / "optimizer.pt"
    if done and optimizer_path.is_file():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    saves = {max(1, int(round(total * fraction))) for fraction in (0.10, 0.25, 0.50, 0.75, 1.0)}
    saves.add(total)
    for index in range(done, total):
        batches = packed[index * 4:(index + 1) * 4]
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
            "phase": phase,
            "step": index + 1,
            "loss": round(running / planned, 4),
            "lr": rate,
            "grad_norm": round(float(grad), 4),
            "supervised_tokens": planned,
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
        if step in saves or step % 200 == 0:
            resume.mkdir(parents=True, exist_ok=True)
            if step in saves:
                model.save_pretrained(destination / f"step_{step:04d}")
            model.save_pretrained(resume)
            torch.save(optimizer.state_dict(), optimizer_path)
            (resume / "resume_step.json").write_text(json.dumps({"step": step, "phase": phase}), encoding="utf-8")
    print(json.dumps({"status": "complete", "phase": phase, "steps": total, "supervised_tokens": supervised}), flush=True)


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    if phase not in FILES:
        raise SystemExit("phase must be x, context-free, or context-aware")
    train(phase)


if __name__ == "__main__":
    main()
