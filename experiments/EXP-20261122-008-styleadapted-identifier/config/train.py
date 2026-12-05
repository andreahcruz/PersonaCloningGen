"""Style-identifier LoRA on the non-instruct base. Checkpoint 250 is not loaded.

Usage: train.py smoke|full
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
HUB = Path.home() / ".cache/huggingface/hub"
BASE = HUB / "models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
INSTRUCT_TOK = HUB / "models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
PINNED = HUB / "models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODE = sys.argv[1] if len(sys.argv) > 1 else ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_ram() -> int:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPhys)


def mount_base() -> Path:
    mount = EXP / "base_mount"
    mount.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        target = mount / name
        if target.exists():
            target.unlink()
        shutil.copyfile(BASE / name, target)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        target = mount / name
        if target.exists():
            target.unlink()
        shutil.copyfile(INSTRUCT_TOK / name, target)
    for name in (
        "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors",
    ):
        target = mount / name
        if not target.exists():
            os.link(BASE / name, target)
    return mount


def rows_for(mode: str) -> list[dict]:
    rows = [json.loads(line) for line in (EXP / "config/train_sequences.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if mode == "full":
        return rows
    ordered = sorted(rows, key=lambda row: row["tokens"])
    chosen = [ordered[-1], *ordered[:15]]
    return chosen


def point_at_instruct(source: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest)
    config = json.loads((dest / "adapter_config.json").read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = str(PINNED)
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    if MODE not in {"smoke", "full"}:
        raise SystemExit("usage: train.py smoke|full")
    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from transformers import BitsAndBytesConfig, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    out_dir = EXP / ("adapter_smoke" if MODE == "smoke" else "adapter")
    report = {"mode": MODE, "status": "FAIL", "logs": []}
    out = EXP / "metrics" / ("smoke.json" if MODE == "smoke" else "training.json")
    try:
        if sha256_file(CHECKPOINT) != EXPECTED:
            raise RuntimeError("checkpoint 250 changed")
        if available_ram() < 8 * 1024 ** 3:
            raise RuntimeError(f"available RAM {available_ram()} is below 8 GiB")
        free_b, _total = torch.cuda.mem_get_info()
        if free_b < 8 * 1024 ** 3:
            raise RuntimeError(f"GPU free {free_b} is below 8 GiB")
        rows = rows_for(MODE)
        report["documents"] = len(rows)
        report["max_tokens"] = max(row["tokens"] for row in rows)
        mount = mount_base()
        set_seed(42)
        torch.cuda.set_per_process_memory_fraction(0.93)
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(mount), max_seq_length=16384, dtype=torch.bfloat16,
            use_exact_model_name=True, local_files_only=True, quantization_config=quant,
        )
        model = FastLanguageModel.get_peft_model(
            model, r=16, target_modules=TARGETS, lora_alpha=32, lora_dropout=0.0,
            bias="none", use_gradient_checkpointing="unsloth", random_state=42,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        dataset = Dataset.from_list([{"input_ids": row["input_ids"], "labels": list(row["input_ids"])} for row in rows])
        expected = 1 if MODE == "smoke" else (len(rows) + 15) // 16

        class Guard(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                free, total = torch.cuda.mem_get_info()
                report["logs"].append({
                    "step": state.global_step,
                    "loss": None if logs is None else logs.get("loss"),
                    "available_ram_bytes": available_ram(),
                    "gpu_free_bytes": int(free),
                    "gpu_total_bytes": int(total),
                    "gpu_peak_allocated": int(torch.cuda.max_memory_allocated()),
                })
                if available_ram() < 768 * 1024 ** 2:
                    report["stop_reason"] = "ram_floor"
                    control.should_training_stop = True
                    control.should_save = True

        args = SFTConfig(
            output_dir=str(out_dir), num_train_epochs=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=16, learning_rate=1e-4, bf16=True, fp16=False,
            logging_steps=1, save_strategy="steps", save_steps=25, save_total_limit=2,
            max_steps=expected, warmup_ratio=0.0 if MODE == "smoke" else 0.03, lr_scheduler_type="cosine",
            max_grad_norm=0.3, optim="adamw_8bit", seed=42, report_to="none",
            packing=False, padding_free=False, completion_only_loss=False, assistant_only_loss=False,
            dataset_kwargs={"skip_prepare_dataset": True}, dataloader_num_workers=0,
            gradient_checkpointing=True, remove_unused_columns=False, eval_strategy="no", max_length=16384,
        )
        import importlib.util
        candidate = ROOT / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
        spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer, callbacks=[Guard()])
        checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        resume = str(checkpoints[-1]) if checkpoints and MODE == "full" else None
        started = time.time()
        with module.native_cudnn_attention():
            result = trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
        report["seconds"] = round(time.time() - started, 1)
        report["global_step"] = result.global_step
        report["train_loss"] = result.training_loss
        final = out_dir / "final"
        trainer.model.save_pretrained(final)
        tokenizer.save_pretrained(final)
        report["final_sha256"] = sha256_file(final / "adapter_model.safetensors")
        report["checkpoint_250_unchanged"] = sha256_file(CHECKPOINT) == EXPECTED
        report["status"] = "PASS" if result.global_step == expected and report["checkpoint_250_unchanged"] else "FAIL"
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        if MODE == "smoke" and report["status"] == "PASS":
            point_at_instruct(final, EXP / "transfer_smoke")
            instruct, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(EXP / "transfer_smoke"), max_seq_length=512, dtype=torch.bfloat16,
                load_in_4bit=True, local_files_only=True,
            )
            from unsloth import FastLanguageModel as _Same
            probe = tokenizer("Write a blog post in the style of Jason Lemkin about: pricing.", return_tensors="pt").to(instruct.device)
            with torch.inference_mode():
                enabled = instruct(**probe).logits[0, -1].float()
                instruct.disable_adapter()
                disabled = instruct(**probe).logits[0, -1].float()
            report["logit_max_abs_diff"] = float((enabled - disabled).abs().max())
            report["checkpoint_250_unchanged"] = sha256_file(CHECKPOINT) == EXPECTED
            if report["logit_max_abs_diff"] == 0 or not report["checkpoint_250_unchanged"]:
                report["status"] = "FAIL"
    except BaseException as exc:
        report["status"] = "FAIL"
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: report.get(key) for key in ("mode", "status", "global_step", "max_tokens", "seconds", "final_sha256", "logit_max_abs_diff", "checkpoint_250_unchanged")}), flush=True)


if __name__ == "__main__":
    main()
