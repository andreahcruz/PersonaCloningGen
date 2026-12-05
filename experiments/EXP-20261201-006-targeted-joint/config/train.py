"""Fresh LoRA on the pinned base. Does not load or write pass 2 weights."""
from __future__ import annotations

import hashlib
import json
import math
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
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EOT = 128009


def budget() -> dict:
    return json.loads((EXP / "config/budget.json").read_text(encoding="utf-8"))


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def require_pass2() -> None:
    found = dir_hash(PASS2)
    if found != EXPECTED:
        raise SystemExit(f"pass 2 hash mismatch: {found}")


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


def fresh(base, seed: int):
    torch.manual_seed(seed)
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS,
    ))
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def pack_file(tokenizer, path: Path) -> list[dict]:
    packed = []
    if not path.is_file():
        return packed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
        prompt_ids = list(prompt["input_ids"] if hasattr(prompt, "keys") else prompt)
        answer_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [EOT]
        item = {
            "id": row["id"], "kind": row["kind"], "medium": row.get("medium"), "task": row.get("task"),
            "input_ids": prompt_ids + answer_ids, "prompt_len": len(prompt_ids), "supervised": len(answer_ids),
        }
        item["tokens"] = len(item["input_ids"])
        if item["tokens"] <= budget()["sequence_limit"]:
            packed.append(item)
    return packed


def cached_train(tokenizer) -> list[dict]:
    cache = EXP / "metrics/packed_2048.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    packed = pack_file(tokenizer, EXP / "raw/joint.jsonl")
    cache.write_bytes(pickle.dumps(packed))
    return packed


def schedule(rows: list[dict], steps: int, seed: int) -> list[dict]:
    import random
    rng = random.Random(seed)
    def pool(predicate):
        found = [row for row in rows if predicate(row)]
        if not found:
            raise SystemExit("empty training pool")
        return found
    long = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"blog", "dear_saastr", "qa", "continuation"})
    opening = pool(lambda row: row["kind"] == "persona" and row["medium"] == "opening")
    short = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"x", "linkedin"})
    guided = pool(lambda row: row["kind"] == "guided")
    style = pool(lambda row: row["kind"] == "style")
    realize = pool(lambda row: row["kind"] == "realization")
    topic = [row for row in rows if row["kind"] == "topic"]
    counter = [row for row in rows if row["kind"] == "counterfactual"]
    capability = pool(lambda row: row["kind"] == "capability")
    order = []
    for step in range(steps):
        order.append(rng.choice(long))
        order.append(rng.choice(opening if rng.random() < 0.25 else long))
        roll = rng.random()
        order.append(rng.choice(realize if roll < 0.60 else guided if roll < 0.80 else style))
        phase = step % 8
        if phase == 7:
            order.append(rng.choice(capability))
        elif phase == 3 and counter:
            order.append(rng.choice(counter))
        elif phase % 2 == 0 and topic:
            order.append(rng.choice(topic))
        else:
            order.append(rng.choice(short))
    return order


def exposure(order: list[dict]) -> dict:
    kinds = Counter(row["kind"] for row in order)
    tokens = Counter()
    for row in order:
        tokens[row["kind"]] += row["supervised"]
    total = sum(tokens.values()) or 1
    return {
        "examples": len(order),
        "kinds": dict(kinds),
        "tokens": dict(tokens),
        "capability_example_share": round(kinds["capability"] / len(order), 4),
        "capability_token_share": round(tokens["capability"] / total, 4),
        "long_example_share": round(sum(1 for row in order if row["medium"] in {"blog", "dear_saastr", "qa", "continuation"}) / len(order), 4),
    }


def scheduled_lr(step_index: int, total: int, base: float) -> float:
    warm = max(1, int(round(total * 0.03)))
    if step_index < warm:
        return base * (step_index + 1) / warm
    progress = (step_index - warm) / max(1, total - warm)
    floor = 0.1 * base
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (base - floor) * cosine


def token_sum(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    target = ids[:, 1:]
    token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return token_loss[batch["prompt_len"] - 1:].sum()


def run_steps(model, order: list[dict], start: int, stop: int, base_rate: float, total: int, log_path: Path, save_tag: str) -> None:
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=base_rate, weight_decay=0.01)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    holdout = []
    hold_path = EXP / "metrics/packed_holdout.pkl"
    if hold_path.exists():
        holdout = pickle.loads(hold_path.read_bytes())[:4]
    for index in range(start, stop):
        batches = order[index * 4:(index + 1) * 4]
        if len(batches) < 4:
            raise SystemExit("schedule ended early")
        rate = scheduled_lr(index, total, base_rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        planned = sum(batch["supervised"] for batch in batches)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        running = 0.0
        with Peak() as peak:
            for batch in batches:
                piece = token_sum(model, batch)
                (piece / planned).backward()
                running += float(piece.detach())
            grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
            optimizer.step()
        loss = running / planned
        record = {
            "step": index + 1, "loss": round(loss, 4), "lr": rate, "grad_norm": round(float(grad), 4),
            "supervised_tokens": planned, "kinds": dict(Counter(batch["kind"] for batch in batches)),
            "seconds": round(time.perf_counter() - started, 3),
            "nvidia_peak_mib": peak.used, "shared_peak_mib": round(max(0.0, peak.used - peak.total), 1),
            "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        }
        if holdout and record["step"] % 60 == 0:
            model.eval()
            held = 0.0
            held_n = 0
            with torch.no_grad():
                for batch in holdout:
                    piece = token_sum(model, batch)
                    held += float(piece)
                    held_n += batch["supervised"]
            model.train()
            record["holdout_loss"] = round(held / max(1, held_n), 4)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if record["shared_peak_mib"] > 500 or not math.isfinite(loss):
            raise SystemExit("unstable step")
        if save_tag and record["step"] in set(budget()["checkpoints"]) | {budget()["main_steps"] + budget()["extension_steps"]}:
            model.save_pretrained(EXP / f"raw/{save_tag}/step_{record['step']:04d}")


def completed_steps(path: Path) -> int:
    if not path.is_file():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return 0
    return int(json.loads(lines[-1])["step"])


def resume_step(log_path: Path) -> int:
    done = completed_steps(log_path)
    saved = [0]
    for step in list(budget()["checkpoints"]) + [budget()["main_steps"] + budget()["extension_steps"]]:
        if step <= done and (EXP / f"raw/joint/step_{step:04d}/adapter_config.json").is_file():
            saved.append(step)
    start = max(saved)
    if start < done and log_path.is_file():
        kept = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and int(json.loads(line)["step"]) <= start:
                kept.append(line)
        log_path.write_text("".join(item + "\n" for item in kept), encoding="utf-8")
    return start


def main() -> None:
    require_pass2()
    command = sys.argv[1]
    rules = budget()
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    if command == "pack":
        packed = pack_file(tokenizer, EXP / "raw/joint.jsonl")
        (EXP / "metrics/packed_2048.pkl").write_bytes(pickle.dumps(packed))
        holdout = pack_file(tokenizer, EXP / "raw/holdout.jsonl")
        (EXP / "metrics/packed_holdout.pkl").write_bytes(pickle.dumps(holdout))
        order = schedule(packed, rules["main_steps"] + rules["extension_steps"], rules["seed"])
        report = exposure(order[:rules["main_steps"] * 4])
        report["packed_rows"] = len(packed)
        report["holdout_rows"] = len(holdout)
        if report["capability_example_share"] > 0.08 or report["capability_token_share"] > 0.02:
            raise SystemExit(f"capability exposure is too high: {report}")
        if report["long_example_share"] < 0.35:
            raise SystemExit(f"long-form exposure is too low: {report}")
        (EXP / "metrics/planned_exposure.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    if command == "probe":
        packed = cached_train(tokenizer)
        order = schedule(packed, rules["probe_steps"], rules["seed"])
        for rate in rules["probe_rates"]:
            label = f"{rate:.0e}".replace("+0", "").replace("+", "")
            base = load_base()
            model = fresh(base, rules["seed"])
            run_steps(model, order, 0, rules["probe_steps"], rate, rules["probe_steps"], EXP / f"metrics/probe_{label}.jsonl", "")
            destination = EXP / f"raw/probe_{label}"
            model.save_pretrained(destination)
            del model, base
            torch.cuda.empty_cache()
        return
    if command not in {"train", "extend"}:
        raise SystemExit(command)
    choice_path = EXP / "metrics/rate_choice.json"
    if not choice_path.is_file():
        raise SystemExit("rate choice is missing")
    choice = json.loads(choice_path.read_text(encoding="utf-8"))
    rate = float(choice["rate"])
    packed = cached_train(tokenizer)
    total_steps = rules["main_steps"] + (rules["extension_steps"] if command == "extend" else 0)
    order = schedule(packed, total_steps, rules["seed"])
    log_path = EXP / "metrics/train.jsonl"
    done = resume_step(log_path)
    if command == "extend" and done < rules["main_steps"]:
        raise SystemExit("main training is not finished")
    if done >= total_steps:
        print(json.dumps({"status": "already_complete", "steps": done}))
        return
    base = load_base()
    if done == 0:
        model = fresh(base, rules["seed"])
    else:
        checkpoint = EXP / f"raw/joint/step_{done:04d}"
        if not (checkpoint / "adapter_config.json").is_file():
            raise SystemExit(f"missing checkpoint for resume at step {done}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=True)
        model.config.use_cache = False
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    run_steps(model, order, done, total_steps, rate, rules["main_steps"], log_path, "joint")


if __name__ == "__main__":
    main()
