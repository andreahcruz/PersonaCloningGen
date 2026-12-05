"""Fresh LoRA on the pinned base. Does not load or write pass 2."""
from __future__ import annotations

import json
import pickle
import sys
import threading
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
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 29867


def nvidia() -> tuple[float, float]:
    import subprocess
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return used, total


class Peak:
    def __init__(self) -> None:
        self.used = 0.0
        self.total = 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.is_set():
            used, total = nvidia()
            self.used = max(self.used, used)
            self.total = total
            self.stop.wait(0.25)

    def __enter__(self) -> "Peak":
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop.set()
        self.thread.join(timeout=2)


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def fresh(base):
    torch.manual_seed(SEED)
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS,
    ))
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def cached_rows(tokenizer) -> list[dict]:
    cache = EXP / "metrics/packed_4096.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    packed = []
    for line in (EXP / "raw/joint.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["kind"] == "realization" and not any("$" in item for item in row.get("required") or []):
            continue
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
        prompt_ids = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
        answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [128009]
        packed.append({
            "input_ids": prompt_ids + answer_ids, "prompt_len": len(prompt_ids),
            "supervised": len(answer_ids), "kind": row["kind"], "task": row.get("task"),
            "tokens": len(prompt_ids) + len(answer_ids),
        })
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(packed))
    return packed


def load_rows(kinds: set[str] | None, limit: int, tokenizer) -> list[dict]:
    packed = []
    for item in cached_rows(tokenizer):
        if kinds and item["kind"] not in kinds:
            continue
        if item["tokens"] > limit:
            continue
        packed.append(item)
    if len(packed) < 8:
        raise SystemExit("too few rows")
    groups: dict[str, list[dict]] = {}
    for item in packed:
        groups.setdefault(item["kind"], []).append(item)
    keys = [key for key in ("persona", "realization", "topic", "counterfactual", "distractor", "missing", "instruction") if groups.get(key)]
    mixed = []
    index = 0
    while any(index < len(groups[key]) for key in keys):
        for key in keys:
            if index < len(groups[key]):
                mixed.append(groups[key][index])
        index += 1
    return mixed


def step_loss(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    target = ids[:, 1:]
    token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return token_loss[batch["prompt_len"] - 1:].mean()


def run(model, packed, steps: int, rate: float, log_path: Path, save_tag: str = "") -> None:
    params = [param for param in model.parameters() if param.requires_grad]
    print(json.dumps({"trainable": sum(param.numel() for param in params), "rate": rate}), flush=True)
    optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0.01)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for index in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        supervised = 0
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with Peak() as peak:
            for offset in range(4):
                batch = packed[(index * 4 + offset) % len(packed)]
                loss = step_loss(model, batch) / 4
                loss.backward()
                losses.append(float(loss.detach()) * 4)
                supervised += batch["supervised"]
            grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
            optimizer.step()
        record = {
            "step": index + 1, "loss": round(sum(losses) / len(losses), 4), "grad_norm": round(float(grad), 4),
            "supervised_tokens": supervised, "seconds": round(time.perf_counter() - started, 3), "rate": rate,
            "nvidia_peak_mib": peak.used, "shared_peak_mib": round(max(0.0, peak.used - peak.total), 1),
            "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if record["shared_peak_mib"] > 500 or not torch.isfinite(torch.tensor(record["loss"])):
            raise SystemExit("unstable step")
        if save_tag and record["step"] in {20, 40, 80}:
            destination = EXP / f"raw/{save_tag}/step_{record['step']:04d}"
            model.save_pretrained(destination)
    if save_tag:
        model.save_pretrained(EXP / f"raw/{save_tag}/step_{steps:04d}")


def main() -> None:
    command = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    if command == "census":
        packed = cached_rows(tokenizer)
        report = {}
        for limit in (2048, 3072, 4096):
            kept = [item for item in packed if item["tokens"] <= limit]
            report[str(limit)] = {
                "rows": len(kept),
                "supervised_tokens": sum(item["supervised"] for item in kept),
                "by_kind": dict(Counter(item["kind"] for item in kept)),
                "tokens_by_kind": dict(Counter({item["kind"]: 0 for item in kept})),
                "by_task": dict(Counter(f"{item['kind']}|{item['task']}" for item in kept)),
            }
            totals = Counter()
            for item in kept:
                totals[item["kind"]] += item["supervised"]
            report[str(limit)]["tokens_by_kind"] = dict(totals)
        (EXP / "metrics/census.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    if command == "probe":
        limit = int(sys.argv[2])
        packed = load_rows(None, limit, tokenizer)
        for rate, label in ((1e-4, "1e-4"), (2e-5, "2e-5")):
            base = load_base()
            model = fresh(base)
            run(model, packed, 12, rate, EXP / f"metrics/probe_{label}.jsonl", save_tag="")
            del model, base
            torch.cuda.empty_cache()
        return
    if command == "capacity":
        report = []
        for limit in (2048, 3072, 4096):
            base = load_base()
            model = fresh(base)
            packed = load_rows(None, limit, tokenizer)
            longest = max(packed, key=lambda item: len(item["input_ids"]))
            try:
                run(model, [longest], 1, 2e-5, EXP / f"metrics/capacity_{limit}.jsonl")
                status = "ok"
            except (RuntimeError, SystemExit) as exc:
                status = "failed"
                report.append({"limit": limit, "status": status, "error": str(exc)[:240]})
                del model, base
                torch.cuda.empty_cache()
                continue
            last = json.loads((EXP / f"metrics/capacity_{limit}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            report.append({"limit": limit, "status": status, "tokens": len(longest["input_ids"]), **last})
            del model, base
            torch.cuda.empty_cache()
            if status != "ok":
                break
        (EXP / "metrics/capacity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    limit = int(sys.argv[2])
    rate = float(sys.argv[3])
    steps = int(sys.argv[4])
    tag = sys.argv[5]
    kinds = {"persona", "topic"} if tag == "persona" else None
    base = load_base()
    model = fresh(base)
    packed = load_rows(kinds, limit, tokenizer)
    run(model, packed, steps, rate, EXP / f"metrics/train_{tag}_{rate}.jsonl", save_tag=tag)


if __name__ == "__main__":
    main()
