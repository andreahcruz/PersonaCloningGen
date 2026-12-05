"""One causal pass over raw train blogs on the non-instruct Llama 3.1 8B base.

The adapter is new. Checkpoint 250 is not loaded or updated.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUTF8"] = "1"

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preflight_load import (  # noqa: E402
    CHECKPOINT,
    EXPECTED,
    TARGETS,
    available_ram,
    mount_base,
    sha256_file,
)

END_OF_TEXT = 128001
EOT = 128009
BOS = 128000
RAM_FLOOR = 256 * 1024 * 1024


def read_rows() -> list[dict]:
    dataset = json.loads((EXP / "metrics" / "dataset.json").read_text(encoding="utf-8"))
    if dataset["status"] != "PASS" or dataset["over_limit"]:
        raise RuntimeError("dataset preflight is not PASS")
    rows = []
    with (EXP / "config" / "train_sequences.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                ids = row["input_ids"]
                if ids[0] != BOS or ids[-1] != END_OF_TEXT or EOT in (ids[0], ids[-1]) or len(ids) > 16384:
                    raise RuntimeError(f"sequence contract failed for {row['id']}")
                rows.append({"input_ids": ids, "labels": list(ids), "tokens": len(ids)})
    if len(rows) != dataset["documents"] or sum(row["tokens"] for row in rows) != dataset["tokens"]:
        raise RuntimeError("sequence file does not match the dataset manifest")
    return rows


def main() -> None:
    os.environ["UNSLOTH_DISABLE_AUTO_PADDING_FREE"] = "1"
    os.environ["UNSLOTH_CE_LOSS_TARGET_GB"] = "1.5"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import BitsAndBytesConfig, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    report = {
        "status": "FAIL",
        "optimizer_steps": 0,
        "logs": [],
        "stop_reason": None,
    }
    out = EXP / "metrics" / "training.json"
    try:
        if sha256_file(CHECKPOINT) != EXPECTED:
            raise RuntimeError("checkpoint 250 changed before training")
        if available_ram() < 8 * 1024 ** 3:
            raise RuntimeError(f"available RAM {available_ram()} is below 8 GiB")
        rows = read_rows()
        load = json.loads((EXP / "metrics" / "preflight_load.json").read_text(encoding="utf-8"))
        if load["status"] != "PASS" or not load["checkpoint_250_unchanged"]:
            raise RuntimeError("load preflight did not pass")
        mount = mount_base()
        set_seed(42)
        torch.cuda.set_per_process_memory_fraction(0.93)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(mount),
            max_seq_length=16384,
            dtype=torch.bfloat16,
            use_exact_model_name=True,
            local_files_only=True,
            quantization_config=quant,
        )
        quant_type = getattr(getattr(model, "config", None), "quantization_config", None)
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
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        report["lora_A_counts"] = counts
        report["quantization"] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "model_quantization_config": None if quant_type is None else dict(quant_type.to_dict()) if hasattr(quant_type, "to_dict") else str(quant_type),
        }
        dataset = Dataset.from_list([{"input_ids": row["input_ids"], "labels": row["labels"]} for row in rows])
        expected_steps = (len(rows) + 15) // 16

        class MemoryGuard(TrainerCallback):
            def __init__(self):
                self.micro_tokens = 0
                self.last_logged = 0
                self.low_readings = 0

            def on_log(self, args, state, control, logs=None, **kwargs):
                ram = available_ram()
                free_b, total_b = torch.cuda.mem_get_info()
                record = {
                    "step": state.global_step,
                    "loss": None if logs is None else logs.get("loss"),
                    "learning_rate": None if logs is None else logs.get("learning_rate"),
                    "epoch": None if logs is None else logs.get("epoch"),
                    "tokens_since_previous_log": self.micro_tokens - self.last_logged,
                    "available_ram_bytes": ram,
                    "gpu_free_bytes": int(free_b),
                    "gpu_peak_allocated": int(torch.cuda.max_memory_allocated()),
                }
                self.last_logged = self.micro_tokens
                report["logs"].append(record)
                report["optimizer_steps"] = state.global_step
                out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                if ram < RAM_FLOOR:
                    self.low_readings += 1
                else:
                    self.low_readings = 0
                if self.low_readings >= 3:
                    report["stop_reason"] = "ram_floor"
                    control.should_training_stop = True
                    control.should_save = True

        guard = MemoryGuard()

        class TokenTrainer(SFTTrainer):
            def training_step(self, model, inputs, *args, **kwargs):
                mask = inputs.get("attention_mask")
                guard.micro_tokens += int(mask.sum().item()) if mask is not None else int(inputs["input_ids"].numel())
                return super().training_step(model, inputs, *args, **kwargs)

        args = SFTConfig(
            output_dir=str(EXP / "adapter"),
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=1e-4,
            bf16=True,
            fp16=False,
            logging_steps=1,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=2,
            warmup_ratio=0.03,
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
            train_dataset=dataset,
            processing_class=tokenizer,
            data_collator=None,
            callbacks=[guard],
        )
        if trainer.train_dataset is None or len(trainer.train_dataset) != len(rows):
            raise RuntimeError("trainer dropped training documents")
        import importlib.util

        candidate = Path(__file__).resolve().parents[3] / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
        spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report["attention"] = "torch.nn.attention.sdpa_kernel(SDPBackend.CUDNN_ATTENTION)"
        report["padding_free"] = False
        report["gradient_checkpointing"] = True
        report["ce_loss_target_gb"] = 1.5
        checkpoints = sorted(EXP.joinpath("adapter").glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        resume = str(checkpoints[-1]) if checkpoints else None
        report["resume_from"] = resume
        started = time.time()
        with module.native_cudnn_attention():
            result = trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
        report["train_result"] = {"global_step": result.global_step, "train_loss": result.training_loss}
        report["seconds"] = time.time() - started
        report["expected_optimizer_steps"] = expected_steps
        report["optimizer_steps"] = result.global_step
        report["documents"] = len(rows)
        report["sequence_tokens"] = sum(row["tokens"] for row in rows)
        report["supervised_tokens"] = report["sequence_tokens"] - len(rows)
        report["microbatch_tokens_seen"] = guard.micro_tokens
        if report["stop_reason"] == "ram_floor":
            report["status"] = "STOPPED"
        elif result.global_step != expected_steps:
            report["status"] = "FAIL"
            report["stop_reason"] = "optimizer step count does not cover every document"
        else:
            final = EXP / "adapter" / "final"
            trainer.model.save_pretrained(final)
            tokenizer.save_pretrained(final)
            report["final_checkpoint"] = str(final)
            report["final_adapter_sha256"] = sha256_file(final / "adapter_model.safetensors")
            report["status"] = "PASS"
        report["checkpoint_250_unchanged"] = sha256_file(CHECKPOINT) == EXPECTED
        if not report["checkpoint_250_unchanged"]:
            report["status"] = "FAIL"
        del trainer
        del model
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
