"""SFT from a preserved pass-2 copy. Does not write to the operational adapter."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
COPY = EXP / "raw/pass2_copy"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def nvidia() -> dict:
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {
        "nvidia_used_mib": used,
        "shared_mib": max(0.0, used - total),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
    }


def ensure_copy() -> None:
    if dir_hash(SOURCE) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    if not COPY.exists():
        shutil.copytree(SOURCE, COPY)
    if dir_hash(COPY) != EXPECTED:
        raise SystemExit("pass 2 copy hash mismatch")


def load_model(tokenizer):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(COPY), is_trainable=True)
    model.config.use_cache = False
    model.train()
    causal = model.base_model.model
    causal.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def rows_for(tag: str) -> list[dict]:
    path = EXP / "raw/authentic.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if tag == "preservation":
        rows = [row for row in rows if row["category"] == "preservation"]
    if tag == "synthetic":
        extra = [json.loads(line) for line in (EXP / "raw/synthetic.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = rows + extra
    return rows


def pack(tokenizer, row: dict, limit: int) -> dict | None:
    messages = [{"role": "user", "content": row["instruction"]}] if not row.get("system") else [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["instruction"]},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [128009]
    if len(prompt_ids) + len(answer_ids) > limit:
        return None
    return {
        "input_ids": prompt_ids + answer_ids,
        "prompt_len": len(prompt_ids),
        "supervised": len(answer_ids),
        "category": row.get("category") or "preservation",
    }


def step_loss(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    logits = output.logits[:, :-1, :].float()
    target = ids[:, 1:]
    token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    start = batch["prompt_len"] - 1
    supervised = token_loss[start:]
    return supervised.mean()


def run_steps(model, tokenizer, packed: list[dict], steps: int, rate: float, accum: int, log_path: Path, save_tag: str = "") -> None:
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0.01)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for index in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        supervised = 0
        started = time.perf_counter()
        for offset in range(accum):
            batch = packed[(index * accum + offset) % len(packed)]
            loss = step_loss(model, batch) / accum
            loss.backward()
            losses.append(float(loss.detach()) * accum)
            supervised += batch["supervised"]
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        record = {
            "step": index + 1,
            "loss": round(sum(losses) / len(losses), 4),
            "grad_norm": round(float(grad), 4),
            "supervised_tokens": supervised,
            "seconds": round(time.perf_counter() - started, 3),
            "rate": rate,
            **nvidia(),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if record["shared_mib"] > 0 or not torch.isfinite(torch.tensor(record["loss"])):
            raise SystemExit("unstable step")
        if save_tag and record["step"] % 50 == 0:
            destination = EXP / f"raw/{save_tag}/step_{record['step']:04d}"
            model.save_pretrained(destination)
            tokenizer.save_pretrained(destination)


def prepare(tokenizer, tag: str, limit: int) -> list[dict]:
    packed = []
    for row in rows_for(tag):
        item = pack(tokenizer, row, limit)
        if item:
            packed.append(item)
    if len(packed) < 8:
        raise SystemExit(f"too few packed rows for {tag}")
    if tag == "preservation":
        return packed
    groups: dict[str, list[dict]] = {}
    for item in packed:
        groups.setdefault(item["category"], []).append(item)
    if tag == "authentic":
        groups["topic"] = groups.get("topic", []) * 2
    if tag == "synthetic":
        groups["synthetic_context"] = groups.get("synthetic_context", []) * 20
    keys = [key for key in ("preservation", "topic", "optional_context", "synthetic_context") if groups.get(key)]
    mixed = []
    index = 0
    while any(index < len(groups[key]) for key in keys):
        for key in keys:
            if index < len(groups[key]):
                mixed.append(groups[key][index])
        index += 1
    return mixed


def main() -> None:
    command = sys.argv[1]
    ensure_copy()
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    if command == "capacity":
        report = []
        for limit in (1024, 2048):
            model = load_model(tokenizer)
            packed = prepare(tokenizer, "authentic", limit)[:4]
            torch.cuda.reset_peak_memory_stats()
            try:
                run_steps(model, tokenizer, packed, 1, 2e-6, 1, EXP / f"metrics/capacity_{limit}.jsonl")
                status = "ok"
            except RuntimeError as exc:
                status = "failed"
                report.append({"limit": limit, "status": status, "error": str(exc)[:300]})
                del model
                torch.cuda.empty_cache()
                continue
            report.append({"limit": limit, "status": status, **nvidia(), "packed_example_tokens": packed[0]["supervised"]})
            del model
            torch.cuda.empty_cache()
        (EXP / "metrics/capacity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    if command == "screen":
        limit = int(sys.argv[2])
        packed = prepare(tokenizer, "authentic", limit)
        longest = max(packed, key=lambda item: len(item["input_ids"]))
        model = load_model(tokenizer)
        torch.cuda.reset_peak_memory_stats()
        run_steps(model, tokenizer, [longest], 1, 2e-6, 1, EXP / "metrics/capacity_longest.jsonl")
        (EXP / "metrics/capacity_longest.json").write_text(json.dumps({
            "tokens": len(longest["input_ids"]), "supervised": longest["supervised"], **nvidia(),
        }, indent=2), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
        order = packed[:64]
        for rate in (5e-7, 2e-6, 1e-5):
            model = load_model(tokenizer)
            run_steps(model, tokenizer, order, 16, rate, 4, EXP / f"metrics/screen_{rate}.jsonl")
            del model
            torch.cuda.empty_cache()
        return
    if command == "train":
        limit = int(sys.argv[2])
        rate = float(sys.argv[3])
        steps = int(sys.argv[4])
        tag = sys.argv[5]
        packed = prepare(tokenizer, tag, limit)
        model = load_model(tokenizer)
        log = EXP / f"metrics/train_{tag}.jsonl"
        run_steps(model, tokenizer, packed, steps, rate, 4, log, save_tag=tag)
        destination = EXP / f"raw/{tag}/step_{steps:04d}"
        model.save_pretrained(destination)
        tokenizer.save_pretrained(destination)
        print(json.dumps({"saved": str(destination), "steps": steps, "rows": len(packed)}), flush=True)
        return
    raise SystemExit("unknown command")


if __name__ == "__main__":
    main()
