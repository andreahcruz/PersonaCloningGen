"""Training throughput ladder for Llama 3.2 1B and 3B.

One worker process measures one configuration so an out-of-memory error
does not discard earlier results. The parent runs the progressive ladder.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = EXP / "raw/bench_sequences.json"
RESULTS = EXP / "metrics/train_bench.jsonl"
REPOS = {
    "1b": "unsloth/Llama-3.2-1B-Instruct",
    "3b": "unsloth/Llama-3.2-3B-Instruct",
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 2e-5


def config_id(args: argparse.Namespace) -> str:
    return (
        f"{args.model}-{args.precision}-b{args.batch}-gc{int(args.grad_checkpoint)}"
        f"-bucket{int(args.bucket)}-accum{args.accum}-cap{args.seq_cap}-{args.workload}"
    )


def read_done() -> set[str]:
    if not RESULTS.is_file():
        return set()
    done = set()
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("config_id"):
            done.add(row["config_id"])
    return done


def append_result(row: dict) -> None:
    import msvcrt

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    lock_path = RESULTS.with_suffix(".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        lock.write(b" ")
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            with RESULTS.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def gpu_sample(stop: threading.Event, samples: list[tuple[float, float]]) -> None:
    while not stop.is_set():
        try:
            text = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            util, used = [float(part.strip()) for part in text.strip().split(",")]
            samples.append((util, used))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        stop.wait(0.35)


def collate(examples: list[dict], pad_id: int, seq_cap: int) -> dict | None:
    import torch

    clipped = []
    for example in examples:
        ids = example["input_ids"][:seq_cap]
        prompt_len = min(example["prompt_len"], len(ids) - 1)
        if len(ids) - prompt_len < 2:
            return None
        clipped.append((ids, prompt_len))
    width = max(len(ids) for ids, _prompt in clipped)
    input_ids = []
    labels = []
    mask = []
    supervised = 0
    real_tokens = 0
    for ids, prompt_len in clipped:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        mask.append([1] * len(ids) + [0] * pad)
        lab = [-100] * prompt_len + ids[prompt_len:] + [-100] * pad
        labels.append(lab)
        supervised += sum(1 for index, token in enumerate(lab) if index > 0 and token != -100)
        real_tokens += len(ids)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "supervised": supervised,
        "real_tokens": real_tokens,
        "padded_tokens": len(examples) * width,
        "width": width,
    }


def epoch_steps(rows: list[dict], batch: int, accum: int, bucket: bool) -> list[list[list[dict]]]:
    """One pass over the same examples. Each item is an optimizer step of microbatches."""
    group = batch * accum
    if bucket:
        bins = {"x": [], "linkedin": [], "blog": []}
        for row in rows:
            bins[row["medium"]].append(row)
        ordered = [row for name in ("x", "linkedin", "blog") for row in bins[name]]
        if any(len(bins[name]) % group != 0 for name in bins):
            raise SystemExit(f"bucket sizes {[len(bins[name]) for name in bins]} are not divisible by {group}")
    else:
        ordered = list(rows)
        if len(ordered) % group != 0:
            raise SystemExit(f"{len(ordered)} sequences are not divisible by batch*accum={group}")
    steps = []
    for start in range(0, len(ordered), group):
        chunk = ordered[start:start + group]
        micros = [chunk[offset:offset + batch] for offset in range(0, group, batch)]
        steps.append(micros)
    return steps


def load_unsloth(repo: str, precision: str, seq_cap: int, grad_checkpoint: bool, seed: int):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=repo,
        max_seq_length=seq_cap,
        dtype=torch.bfloat16,
        load_in_4bit=precision == "qlora",
        load_in_16bit=precision == "bf16",
        local_files_only=True,
        offload_embedding=False,
        use_exact_model_name=True,
        use_gradient_checkpointing="unsloth" if grad_checkpoint else False,
        device_map={"": 0},
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGETS,
        use_gradient_checkpointing="unsloth" if grad_checkpoint else False,
        random_state=seed,
        max_seq_length=seq_cap,
    )
    torch.cuda.synchronize()
    adapter_seconds = time.perf_counter() - started
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False
    model.train()
    return model, tokenizer, load_seconds, adapter_seconds


def measure(args: argparse.Namespace) -> dict:
    import torch

    payload = json.loads(SEQUENCES.read_text(encoding="utf-8"))
    rows = [row for row in payload["sequences"][args.workload] if row["length"] <= args.seq_cap]
    if len(rows) < args.batch:
        raise SystemExit(f"only {len(rows)} sequences for batch {args.batch}")
    model, tokenizer, load_seconds, adapter_seconds = load_unsloth(
        REPOS[args.model], args.precision, args.seq_cap, args.grad_checkpoint, args.seed,
    )
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    pad_id = int(tokenizer.pad_token_id)
    samples: list[tuple[float, float]] = []
    stop = threading.Event()
    thread = threading.Thread(target=gpu_sample, args=(stop, samples), daemon=True)
    records = []
    oom = False
    error = ""
    steps = epoch_steps(rows, args.batch, args.accum, args.bucket)
    try:
        thread.start()
        for step_index, micros in enumerate([steps[0]] * args.warmup + steps):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            supervised = 0
            real_tokens = 0
            padded = 0
            forward_seconds = 0.0
            backward_seconds = 0.0
            started = time.perf_counter()
            loss_value = 0.0
            for batch in micros:
                batch_tensors = collate(batch, pad_id, args.seq_cap)
                if batch_tensors is None:
                    raise RuntimeError("batch had no supervised tokens")
                ids = batch_tensors["input_ids"].to(model.device)
                mask = batch_tensors["attention_mask"].to(model.device)
                labels = batch_tensors["labels"].to(model.device)
                torch.cuda.synchronize()
                mark = time.perf_counter()
                outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
                loss = outputs.loss / args.accum
                torch.cuda.synchronize()
                forward_seconds += time.perf_counter() - mark
                mark = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize()
                backward_seconds += time.perf_counter() - mark
                loss_value += float(outputs.loss.detach())
                supervised += batch_tensors["supervised"]
                real_tokens += batch_tensors["real_tokens"]
                padded += batch_tensors["padded_tokens"]
                del outputs, loss, ids, mask, labels
            torch.nn.utils.clip_grad_norm_(params, 0.3)
            torch.cuda.synchronize()
            mark = time.perf_counter()
            optimizer.step()
            torch.cuda.synchronize()
            optimizer_seconds = time.perf_counter() - mark
            total_seconds = time.perf_counter() - started
            if step_index >= args.warmup:
                records.append({
                    "seconds": total_seconds,
                    "forward_seconds": forward_seconds,
                    "backward_seconds": backward_seconds,
                    "optimizer_seconds": optimizer_seconds,
                    "supervised": supervised,
                    "real_tokens": real_tokens,
                    "padded_tokens": padded,
                    "loss": loss_value / args.accum,
                    "allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
                    "reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
                })
    except RuntimeError as exc:
        message = str(exc).lower()
        oom = "out of memory" in message or "cuda" in message and "memory" in message
        error = str(exc)[:500]
        if not oom:
            raise
    finally:
        stop.set()
        thread.join(timeout=2)
    save_seconds = None
    if records and not oom and args.save_adapter:
        destination = EXP / "raw" / "smoke_adapters" / config_id(args)
        destination.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        model.save_pretrained(destination)
        save_seconds = time.perf_counter() - started
    finite = all(record["loss"] == record["loss"] and abs(record["loss"]) < 100 for record in records)
    def mean(key: str) -> float | None:
        if not records:
            return None
        return statistics.fmean(record[key] for record in records)
    step_seconds = mean("seconds")
    supervised_mean = mean("supervised")
    real_mean = mean("real_tokens")
    padded_mean = mean("padded_tokens")
    result = {
        "config_id": config_id(args),
        "model": args.model,
        "repo": REPOS[args.model],
        "precision": args.precision,
        "batch": args.batch,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "bucket": bool(args.bucket),
        "accum": args.accum,
        "seq_cap": args.seq_cap,
        "workload": args.workload,
        "lora": {"r": 8, "alpha": 16, "dropout": 0, "targets": TARGETS},
        "optimizer": "AdamW",
        "learning_rate": LR,
        "warmup_steps": args.warmup,
        "measured_steps": len(records),
        "oom": oom,
        "stable": bool(records) and finite and not oom,
        "error": error,
        "load_seconds": round(load_seconds, 3),
        "adapter_init_seconds": round(adapter_seconds, 3),
        "checkpoint_save_seconds": None if save_seconds is None else round(save_seconds, 3),
        "step_seconds": None if step_seconds is None else round(step_seconds, 4),
        "forward_seconds": None if mean("forward_seconds") is None else round(mean("forward_seconds"), 4),
        "backward_seconds": None if mean("backward_seconds") is None else round(mean("backward_seconds"), 4),
        "optimizer_seconds": None if mean("optimizer_seconds") is None else round(mean("optimizer_seconds"), 4),
        "supervised_tokens_per_step": supervised_mean,
        "real_tokens_per_step": real_mean,
        "padded_tokens_per_step": padded_mean,
        "supervised_tokens_per_s": None if not step_seconds else round(supervised_mean / step_seconds, 2),
        "real_tokens_per_s": None if not step_seconds else round(real_mean / step_seconds, 2),
        "padded_tokens_per_s": None if not step_seconds else round(padded_mean / step_seconds, 2),
        "examples_per_s": None if not step_seconds else round((args.batch * args.accum) / step_seconds, 3),
        "peak_allocated_mib": None if not records else round(max(record["allocated_mib"] for record in records), 1),
        "peak_reserved_mib": None if not records else round(max(record["reserved_mib"] for record in records), 1),
        "gpu_util_mean": None if not samples else round(statistics.fmean(util for util, _used in samples), 1),
        "gpu_util_max": None if not samples else round(max(util for util, _used in samples), 1),
        "nvidia_used_max_mib": None if not samples else round(max(used for _util, used in samples), 1),
        "losses": [round(record["loss"], 4) for record in records],
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "step_seconds_stdev": None if len(records) < 2 else round(statistics.pstdev(record["seconds"] for record in records), 4),
    }
    return result


def worker() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=("1b", "3b"), required=True)
    parser.add_argument("--precision", choices=("bf16", "qlora"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--grad-checkpoint", type=int, default=1)
    parser.add_argument("--bucket", type=int, default=0)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--seq-cap", type=int, default=2048)
    parser.add_argument("--workload", choices=("context", "bare"), default="context")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=29804)
    parser.add_argument("--save-adapter", type=int, default=0)
    args = parser.parse_args()
    try:
        result = measure(args)
    except Exception as exc:  # noqa: BLE001
        result = {
            "config_id": config_id(args),
            "model": args.model,
            "precision": args.precision,
            "batch": args.batch,
            "oom": "out of memory" in str(exc).lower(),
            "stable": False,
            "error": f"{type(exc).__name__}: {exc}"[:800],
            "workload": args.workload,
            "grad_checkpoint": bool(args.grad_checkpoint),
            "bucket": bool(args.bucket),
            "accum": args.accum,
        }
    append_result(result)
    print("RESULT " + json.dumps(result), flush=True)
    if not result.get("stable") and not result.get("oom"):
        raise SystemExit(1)


def run_worker(kwargs: dict) -> dict:
    identity = (
        f"{kwargs['model']}-{kwargs['precision']}-b{kwargs['batch']}-gc{kwargs['grad_checkpoint']}"
        f"-bucket{kwargs['bucket']}-accum{kwargs['accum']}-cap{kwargs['seq_cap']}-{kwargs['workload']}"
    )
    done = read_done()
    if identity in done:
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("config_id") == identity:
                print(json.dumps({"skipped": identity, "supervised_tokens_per_s": row.get("supervised_tokens_per_s")}), flush=True)
                return row
    command = [
        sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
        "--model", kwargs["model"],
        "--precision", kwargs["precision"],
        "--batch", str(kwargs["batch"]),
        "--grad-checkpoint", str(kwargs["grad_checkpoint"]),
        "--bucket", str(kwargs["bucket"]),
        "--accum", str(kwargs["accum"]),
        "--seq-cap", str(kwargs["seq_cap"]),
        "--workload", kwargs["workload"],
        "--warmup", str(kwargs.get("warmup", 1)),
        "--steps", str(kwargs.get("steps", 4)),
        "--save-adapter", str(kwargs.get("save_adapter", 0)),
    ]
    log_dir = EXP / "raw/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{identity}.log"
    print(json.dumps({"start": identity}), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        try:
            completed = subprocess.run(
                command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True, timeout=300,
            )
        except subprocess.TimeoutExpired:
            row = {
                "config_id": identity,
                "model": kwargs["model"],
                "precision": kwargs["precision"],
                "batch": kwargs["batch"],
                "grad_checkpoint": bool(kwargs["grad_checkpoint"]),
                "bucket": bool(kwargs["bucket"]),
                "accum": kwargs["accum"],
                "workload": kwargs["workload"],
                "oom": False,
                "stable": False,
                "error": "timeout after 300 seconds",
            }
            append_result(row)
            print(json.dumps({"done": identity, "stable": False, "error": row["error"]}), flush=True)
            return row
    text = log_path.read_text(encoding="utf-8", errors="replace")
    result_line = ""
    for line in text.splitlines():
        if line.startswith("RESULT "):
            result_line = line[len("RESULT "):]
    if result_line:
        row = json.loads(result_line)
        print(json.dumps({
            "done": identity,
            "stable": row.get("stable"),
            "oom": row.get("oom"),
            "supervised_tokens_per_s": row.get("supervised_tokens_per_s"),
            "real_tokens_per_s": row.get("real_tokens_per_s"),
            "allocated_mib": row.get("peak_allocated_mib"),
            "gpu_util_mean": row.get("gpu_util_mean"),
            "error": row.get("error") or "",
        }), flush=True)
        return row
    row = {
        "config_id": identity,
        "model": kwargs["model"],
        "precision": kwargs["precision"],
        "batch": kwargs["batch"],
        "grad_checkpoint": bool(kwargs["grad_checkpoint"]),
        "bucket": bool(kwargs["bucket"]),
        "accum": kwargs["accum"],
        "workload": kwargs["workload"],
        "oom": "out of memory" in text.lower(),
        "stable": False,
        "error": f"worker exit {completed.returncode} without a result; see {log_path.name}",
    }
    append_result(row)
    return row


def sweep(model: str, precision: str, bucket: int, workload: str) -> dict | None:
    """Increase batch until supervised throughput falls or the run is not stable."""
    best = None
    best_rate = -1.0
    for batch in (1, 2, 4, 8, 16):
        row = run_worker({
            "model": model,
            "precision": precision,
            "batch": batch,
            "grad_checkpoint": 1,
            "bucket": bucket,
            "accum": 1,
            "seq_cap": 2048,
            "workload": workload,
            "save_adapter": 1 if batch == 1 and bucket == 0 and workload == "context" else 0,
        })
        if not row.get("stable"):
            break
        rate = row.get("supervised_tokens_per_s") or 0
        if rate > best_rate:
            best = row
            best_rate = rate
        if best is not None and rate < best_rate * 0.98 and row is not best:
            break
    return best


def faster(rows: list[dict | None]) -> dict | None:
    viable = [row for row in rows if row and row.get("stable")]
    if not viable:
        return None
    return max(viable, key=lambda row: row.get("supervised_tokens_per_s") or 0)


def ladder(model: str, precision: str) -> dict | None:
    mixed = sweep(model, precision, 0, "context")
    buck = sweep(model, precision, 1, "context")
    best = faster([mixed, buck])
    if best is None:
        return None
    without_checkpoint = run_worker({**best_kwargs(best), "grad_checkpoint": 0, "save_adapter": 0})
    best = faster([best, without_checkpoint])
    if best["batch"] >= 2 and best["accum"] == 1:
        accumulated = run_worker({
            **best_kwargs(best),
            "batch": max(1, best["batch"] // 2),
            "accum": 2,
            "save_adapter": 0,
        })
        if (
            accumulated.get("stable")
            and (accumulated.get("supervised_tokens_per_s") or 0) > (best.get("supervised_tokens_per_s") or 0) * 1.05
        ):
            best = accumulated
    bare = sweep(model, precision, 1, "bare")
    return {"context": best, "bare": bare}


def best_kwargs(row: dict) -> dict:
    return {
        "model": row["model"],
        "precision": row["precision"],
        "batch": row["batch"],
        "grad_checkpoint": int(row["grad_checkpoint"]),
        "bucket": int(row["bucket"]),
        "accum": row["accum"],
        "seq_cap": row.get("seq_cap", 2048),
        "workload": row.get("workload", "context"),
    }


def orchestrate() -> None:
    if not SEQUENCES.is_file():
        raise SystemExit("missing bench sequences; run prepare_sequences.py")
    summary = {}
    for model in ("1b", "3b"):
        for precision in ("bf16", "qlora"):
            summary[f"{model}-{precision}"] = ladder(model, precision)
            print(json.dumps({"best": f"{model}-{precision}", "row": summary[f"{model}-{precision}"]}, default=str), flush=True)
    (EXP / "metrics/train_ladder_best.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        orchestrate()
