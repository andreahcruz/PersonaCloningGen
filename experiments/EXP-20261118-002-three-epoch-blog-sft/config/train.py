"""One fresh blog-only QLoRA on the pinned instruct model.

Checkpoint 250 is hashed and is not loaded. Assistant tokens are the only supervised tokens.
Set BLOG_PROBE=1 to run one optimizer step on the longest frozen article and stop.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUTF8"] = "1"
os.environ["UNSLOTH_DISABLE_AUTO_PADDING_FREE"] = "1"
os.environ["UNSLOTH_CE_LOSS_TARGET_GB"] = "1.5"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# The first launch measured 7.84 GiB free after the torch import, 167 MB under the
# 8 GiB line used in EXP-20261116-003. The stop that matters remains the 1 GiB floor.
RAM_START = 6 * 1024 ** 3
RAM_FLOOR = 1 * 1024 ** 3
# Dedicated free is torch.cuda.mem_get_info, not Windows shared GPU memory.
# 2 GiB is the preemptive point measured from the probe's 1.69 GiB long-step remainder.
# 1 GiB remains the floor that releases cache even when the reclaimable gap is smaller.
PREEMPT_FREE = 2 * 1024 ** 3
FLOOR_FREE = 1 * 1024 ** 3
SUBSTANTIAL_RECLAIMABLE = 1 * 1024 ** 3
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_status() -> tuple[int, int, int]:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPhys), int(status.ullAvailPageFile), int(status.ullTotalPageFile)


def available_ram() -> int:
    return memory_status()[0]


def archive_interrupted_log() -> None:
    return None


def append_step_log(entry: dict) -> None:
    path = EXP / "metrics" / "step_memory.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    sys.path.insert(0, str(ROOT))
    import unsloth  # noqa: F401
    from datasets import Dataset
    from pilot_contract import canonical
    from torch.utils.data import Sampler
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    import torch

    archive_interrupted_log()
    report = {
        "status": "FAIL",
        "optimizer_steps": 0,
        "logs": [],
        "stop_reason": None,
        "evaluations": [],
        "fresh_adapter": True,
        "memory_policy": {
            "preempt_dedicated_free_below_bytes": PREEMPT_FREE,
            "floor_dedicated_free_below_bytes": FLOOR_FREE,
            "substantial_reclaimable_bytes": SUBSTANTIAL_RECLAIMABLE,
            "dedicated_free_meaning": "torch.cuda.mem_get_info free bytes. This is dedicated memory available to CUDA, not Windows shared GPU memory.",
            "reclaimable_meaning": "torch.cuda.memory_reserved minus torch.cuda.memory_allocated at the optimizer-step boundary.",
            "expandable_segments": True,
        },
    }
    probe_run = os.environ.get("BLOG_PROBE") == "1"
    out = EXP / "metrics" / ("long_probe.json" if probe_run else "training.json")
    try:
        if sha256_file(CHECKPOINT) != EXPECTED:
            raise RuntimeError("checkpoint 250 changed before training")
        readiness = json.loads((EXP / "metrics" / "readiness.json").read_text(encoding="utf-8"))
        schedule = json.loads((EXP / "config" / "schedule.json").read_text(encoding="utf-8"))
        if not readiness["passed"] or not schedule["frozen_before_training"]:
            raise RuntimeError("dataset gate or schedule is not frozen for training")
        before = available_ram()
        report["ram_before_load"] = before
        if before < RAM_START:
            raise RuntimeError(f"available RAM {before} is below 6 GiB")
        free_b, total_b = torch.cuda.mem_get_info()
        report["gpu_free_before_load"] = int(free_b)
        if free_b < 8 * 1024 ** 3:
            raise RuntimeError(f"GPU free {free_b} is below 8 GiB")
        source_manifest = ROOT / schedule["source_manifest"]
        order = read_jsonl(EXP / "FROZEN_EPOCH_ORDER.jsonl")
        if sha256_file(source_manifest) != schedule["source_manifest_sha256"] or sha256_file(EXP / "FROZEN_EPOCH_ORDER.jsonl") != schedule["epoch_order_sha256"]:
            raise RuntimeError("train rows do not match the frozen census")
        if len(order) != schedule["ordered_visits"]:
            raise RuntimeError("epoch order length changed")
        rows = read_jsonl(source_manifest)
        if len(rows) != schedule["visit_count_per_epoch"]:
            raise RuntimeError("source visit count changed")
        probe = os.environ.get("BLOG_PROBE") == "1"
        if probe:
            rows = [max(rows, key=lambda row: row["sequence_tokens"])]
            report["probe_sequence_tokens"] = rows[0]["sequence_tokens"]
            report["probe_source"] = rows[0]["source_document_id"]
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(PINNED),
            max_seq_length=16384,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            local_files_only=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=TARGETS,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
        names = [name for name, _param in model.named_parameters() if "lora_A" in name]
        counts = {target: sum(1 for name in names if f".{target}.lora_" in name) for target in TARGETS}
        if any(counts[target] != 32 for target in TARGETS):
            raise RuntimeError(f"LoRA modules are incomplete: {counts}")
        report["lora_A_counts"] = counts
        report["ram_after_load"] = available_ram()
        if report["ram_after_load"] < RAM_START:
            raise RuntimeError(f"available RAM after load {report['ram_after_load']} is below 6 GiB")

        def pack(source: list[dict]) -> list[dict]:
            packed = []
            for row in source:
                coded = canonical(tokenizer, {"instruction": row["instruction"], "input": "", "output": row["output"]})
                if coded["supervised"] != row["supervised_tokens"] or len(coded["input_ids"]) != row["sequence_tokens"]:
                    raise RuntimeError(f"tokenizer contract changed for {row['source_document_id']}")
                packed.append({"input_ids": coded["input_ids"], "labels": coded["labels"]})
            return packed

        train_packed = pack(rows)
        supervised = sum(row["supervised_tokens"] for row in rows)
        sequence_tokens = sum(row["sequence_tokens"] for row in rows)
        del rows
        train_dataset = Dataset.from_list(train_packed)
        del train_packed
        gc.collect()
        expected_steps = 1 if probe else schedule["optimizer_steps"]
        train_until = int(os.environ.get("TRAIN_UNTIL") or expected_steps)
        if not probe and (len(order) + 15) // 16 != expected_steps:
            raise RuntimeError("schedule step count does not match the frozen file")
        report["train_until"] = train_until

        class MemoryGuard(TrainerCallback):
            def __init__(self, resume_global_step: int):
                self.supervised = 0
                self.low_readings = 0
                self.tight_readings = 0
                self.step_started = None
                self.window_max_length = 0
                self.microbatches = 0
                self.resume_global_step = resume_global_step
                self.saw_resumed_step = False

            def on_step_begin(self, args, state, control, **kwargs):
                self.step_started = time.time()
                self.window_max_length = 0
                self.microbatches = 0
                torch.cuda.reset_peak_memory_stats()

            def on_step_end(self, args, state, control, **kwargs):
                if not probe and train_until < expected_steps and state.global_step >= train_until:
                    report["stop_reason"] = "milestone"
                    control.should_training_stop = True
                    control.should_save = True

            def on_log(self, args, state, control, logs=None, **kwargs):
                training_log = logs is not None and "loss" in logs
                ram, page_free, page_total = memory_status()
                free, total = torch.cuda.mem_get_info()
                allocated = int(torch.cuda.memory_allocated())
                reserved = int(torch.cuda.memory_reserved())
                entry = {
                    "step": state.global_step,
                    "loss": None if logs is None else logs.get("loss"),
                    "learning_rate": None if logs is None else logs.get("learning_rate"),
                    "epoch": None if logs is None else logs.get("epoch"),
                    "available_ram_bytes": ram,
                    "committed_bytes": page_total - page_free,
                    "available_pagefile_bytes": page_free,
                    "total_pagefile_bytes": page_total,
                    "gpu_free_bytes": int(free),
                    "gpu_total_bytes": int(total),
                    "gpu_allocated": allocated,
                    "gpu_reserved": reserved,
                    "gpu_peak_allocated": int(torch.cuda.max_memory_allocated()),
                    "gpu_peak_reserved": int(torch.cuda.max_memory_reserved()),
                    "reclaimable_bytes": reserved - allocated,
                    "sequence_length": self.window_max_length,
                    "microbatches": self.microbatches,
                    "step_seconds": None if self.step_started is None or not training_log else round(time.time() - self.step_started, 3),
                    "cache_cleanup": False,
                    "cleanup_seconds": 0.0,
                    "reserved_recovered_bytes": 0,
                    "dedicated_free_recovered_bytes": 0,
                }
                reclaimable = reserved - allocated
                # WDDM backs unused CUDA reservations with host commit. Step 31 kept
                # dedicated free just above 2 GiB while host RAM fell under 1 GiB.
                release = training_log and (
                    free < FLOOR_FREE
                    or (free < PREEMPT_FREE and reclaimable >= SUBSTANTIAL_RECLAIMABLE)
                    or (ram < 4 * 1024 ** 3 and reclaimable >= SUBSTANTIAL_RECLAIMABLE)
                )
                if release:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    before_free = int(free)
                    before_reserved = reserved
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    free_after, _total_after = torch.cuda.mem_get_info()
                    reserved_after = int(torch.cuda.memory_reserved())
                    entry["cache_cleanup"] = True
                    entry["cleanup_seconds"] = round(time.perf_counter() - started, 3)
                    entry["gpu_free_after_cache_release"] = int(free_after)
                    entry["gpu_reserved_after_cache_release"] = reserved_after
                    entry["gpu_allocated_after_cache_release"] = int(torch.cuda.memory_allocated())
                    entry["reserved_recovered_bytes"] = before_reserved - reserved_after
                    entry["dedicated_free_recovered_bytes"] = int(free_after) - before_free
                    if int(free_after) < 256 * 1024 ** 2:
                        self.tight_readings += 1
                    else:
                        self.tight_readings = 0
                report["logs"].append(entry)
                append_step_log(entry)
                report["optimizer_steps"] = state.global_step
                out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                if training_log:
                    loss = entry["loss"]
                    if isinstance(loss, float) and (loss != loss or abs(loss) == float("inf")):
                        report["stop_reason"] = "nonfinite_loss"
                        control.should_training_stop = True
                        control.should_save = True
                    if not self.saw_resumed_step:
                        self.saw_resumed_step = True
                        if self.resume_global_step and entry["step"] <= self.resume_global_step:
                            report["stop_reason"] = "resume_did_not_advance"
                            control.should_training_stop = True
                            control.should_save = True
                    if self.tight_readings >= 3:
                        report["stop_reason"] = "dedicated_headroom"
                        control.should_training_stop = True
                        control.should_save = True
                if ram < RAM_FLOOR:
                    self.low_readings += 1
                else:
                    self.low_readings = 0
                if self.low_readings >= 3:
                    report["stop_reason"] = "ram_floor"
                    control.should_training_stop = True
                    control.should_save = True

            def on_evaluate(self, args, state, control, metrics=None, **kwargs):
                if metrics and "eval_loss" in metrics:
                    report["evaluations"].append({"step": state.global_step, "eval_loss": metrics["eval_loss"]})

        class AdapterSnapshot(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                step = int(state.global_step)
                if step not in set(schedule["generation_steps"]):
                    return
                source = Path(args.output_dir) / f"checkpoint-{step}"
                dest = EXP / "snapshots" / f"step-{step}"
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("adapter_model.safetensors", "adapter_config.json"):
                    if (source / name).is_file():
                        shutil.copyfile(source / name, dest / name)
                report.setdefault("adapter_snapshots", []).append(step)

        checkpoints = sorted(EXP.joinpath("adapter").glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        resume = str(checkpoints[-1]) if checkpoints else None
        resume_step = 0
        if resume is not None:
            resume_state = json.loads(Path(resume).joinpath("trainer_state.json").read_text(encoding="utf-8"))
            if int(resume_state["max_steps"]) != expected_steps:
                raise RuntimeError("checkpoint max_steps does not match the frozen schedule")
            required = ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"]
            missing = [name for name in required if not Path(resume).joinpath(name).is_file()]
            if missing:
                raise RuntimeError(f"checkpoint is missing {missing}")
            resume_step = int(resume_state["global_step"])
        report["resume_from"] = resume
        report["resume_global_step"] = resume_step
        report["resume_skips_batches"] = resume_step * 16
        guard = MemoryGuard(resume_step)

        class EpochSampler(Sampler):
            def __iter__(self):
                return (row["source_index"] for row in order)

            def __len__(self):
                return len(order)

        class TokenTrainer(SFTTrainer):
            def _get_train_sampler(self, *args, **kwargs):
                return EpochSampler()

            def training_step(self, model, inputs, *args, **kwargs):
                labels = inputs["labels"]
                guard.supervised += int((labels != -100).sum().item())
                ids = inputs.get("input_ids")
                if ids is not None:
                    guard.window_max_length = max(guard.window_max_length, int(ids.shape[-1]))
                    guard.microbatches += 1
                return super().training_step(model, inputs, *args, **kwargs)

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        args = SFTConfig(
            output_dir=str(EXP / ("raw/long_probe" if probe else "adapter")),
            num_train_epochs=1,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1 if probe else 16,
            learning_rate=1e-4,
            bf16=True,
            fp16=False,
            logging_steps=1,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=2,
            max_steps=expected_steps,
            warmup_steps=schedule["warmup_steps"],
            lr_scheduler_type="cosine",
            max_grad_norm=0.3,
            optim="adamw_8bit",
            seed=42,
            report_to="none",
            packing=False,
            padding_free=False,
            completion_only_loss=False,
            assistant_only_loss=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            dataloader_drop_last=False,
            dataloader_num_workers=0,
            gradient_checkpointing=True,
            remove_unused_columns=False,
            eval_strategy="no",
            max_length=16384,
        )
        trainer = TokenTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            callbacks=[guard, AdapterSnapshot()],
        )
        import importlib.util

        candidate = ROOT / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
        spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report["loss"] = "assistant-only token-mean cross-entropy via pretokenized response labels"
        report["ram_before_optimizer"] = available_ram()
        if report["ram_before_optimizer"] < RAM_START:
            raise RuntimeError(f"available RAM before optimizer {report['ram_before_optimizer']} is below 6 GiB")
        started = time.time()
        with module.native_cudnn_attention():
            result = trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
        report["train_result"] = {"global_step": result.global_step, "train_loss": result.training_loss}
        report["seconds"] = time.time() - started
        report["expected_optimizer_steps"] = expected_steps
        report["optimizer_steps"] = result.global_step
        report["documents"] = len(train_dataset)
        report["sequence_tokens"] = sequence_tokens
        report["supervised_tokens"] = supervised
        report["supervised_tokens_seen"] = guard.supervised
        report["checkpoint_250_unchanged"] = sha256_file(CHECKPOINT) == EXPECTED
        if report["stop_reason"] in {"ram_floor", "dedicated_headroom", "milestone"}:
            report["status"] = "STOPPED"
        elif probe and result.global_step == 1 and report["checkpoint_250_unchanged"]:
            report["status"] = "PASS"
        elif result.global_step != expected_steps or not report["checkpoint_250_unchanged"]:
            report["status"] = "FAIL"
            report["stop_reason"] = report["stop_reason"] or "step count or checkpoint identity"
        else:
            final = EXP / "adapter" / "final"
            trainer.model.save_pretrained(final)
            tokenizer.save_pretrained(final)
            report["final_checkpoint"] = str(final)
            report["final_adapter_sha256"] = sha256_file(final / "adapter_model.safetensors")
            final_snapshot = EXP / "snapshots" / f"step-{expected_steps}"
            final_snapshot.mkdir(parents=True, exist_ok=True)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copyfile(final / name, final_snapshot / name)
            report["status"] = "PASS"
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        report["status"] = "FAIL"
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
