"""Continue checkpoint 250 on one frozen arm. Does not write into the checkpoint-250 directory."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import time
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
ARM = sys.argv[1]
if ARM not in {"a", "b"}:
    raise SystemExit("usage: train.py a|b")
SOURCE_ADAPTER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
PLAN = json.loads((EXP / "metrics/instruction_audit.json").read_text(encoding="utf-8"))
MAX_STEPS = int(PLAN["max_steps"])
SNAPSHOTS = set(int(step) for step in PLAN["snapshot_steps"])
RAM_START = 6 * 1024 ** 3
RAM_FLOOR = 1 * 1024 ** 3
OUT_DIR = EXP / "adapter" / f"arm_{ARM}"
VISITS = EXP / ("FROZEN_CONTROL_VISITS.jsonl" if ARM == "a" else "FROZEN_REVERSE_INSTRUCTION_VISITS.jsonl")
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
sys.path.insert(0, str(ROOT))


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
    return int(status.ullAvailPhys)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if sha256_file(SOURCE_ADAPTER / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 hash changed")
    if available_ram() < RAM_START:
        raise SystemExit(f"host RAM below 6 GiB ({available_ram()})")
    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from pilot_contract import canonical
    from torch.utils.data import SequentialSampler
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    free_b, _total = torch.cuda.mem_get_info()
    if free_b < 8 * 1024 ** 3:
        raise SystemExit(f"GPU free {free_b} below 8 GiB")
    rows = read_jsonl(VISITS)
    if len(rows) != PLAN["retained"]:
        raise SystemExit(f"expected {PLAN['retained']} visits, found {len(rows)}")
    other_name = "FROZEN_REVERSE_INSTRUCTION_VISITS.jsonl" if ARM == "a" else "FROZEN_CONTROL_VISITS.jsonl"
    other = read_jsonl(EXP / other_name)
    if [row["body_sha256"] for row in rows] != [row["body_sha256"] for row in other]:
        raise SystemExit("target hashes are not matched")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SOURCE_ADAPTER),
        max_seq_length=16384,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_training(model)
    packed = []
    supervised = 0
    prompt_tokens = 0
    for row in rows:
        coded = canonical(tokenizer, {"instruction": row["instruction"], "input": "", "output": row["output"]})
        if coded["supervised"] != row["supervised_tokens"]:
            raise SystemExit(f"supervised tokens changed for {row['id']}")
        supervised += coded["supervised"]
        prompt_tokens += len(coded["input_ids"]) - coded["supervised"]
        packed.append({"input_ids": coded["input_ids"], "labels": coded["labels"]})
    if supervised != PLAN["supervised_tokens"]:
        raise SystemExit("supervised token total does not match the frozen audit")
    dataset = Dataset.from_list(packed)
    del packed, rows, other
    gc.collect()

    class Guard(TrainerCallback):
        def __init__(self):
            self.low = 0

        def on_log(self, args, state, control, logs=None, **kwargs):
            import gc
            import torch
            ram = available_ram()
            if ram < 4 * 1024 ** 3:
                from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
                reset_unsloth_gradient_checkpointing_buffers()
                gc.collect()
                torch.cuda.empty_cache()
                ram = available_ram()
                print(f"released checkpoint buffers step {state.global_step} ram {ram}", flush=True)
            if ram < RAM_FLOOR:
                self.low += 1
                print(f"ram floor {ram} low_count {self.low} step {state.global_step}", flush=True)
            else:
                self.low = 0
            if self.low >= 3:
                control.should_training_stop = True
                control.should_save = True

        def on_step_end(self, args, state, control, **kwargs):
            if int(state.global_step) in SNAPSHOTS:
                control.should_save = True

    class Snapshot(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            step = int(state.global_step)
            if step not in SNAPSHOTS:
                return
            source = Path(args.output_dir) / f"checkpoint-{step}"
            dest = EXP / "snapshots" / f"arm_{ARM}" / f"step-{step}"
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, dest / name)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(OUT_DIR.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    resume = str(checkpoints[-1]) if checkpoints else None
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|finetune_right_pad_id|>"
    args = SFTConfig(
        output_dir=str(OUT_DIR),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-5,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=MAX_STEPS + 1,
        save_total_limit=4,
        max_steps=MAX_STEPS,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        optim="adamw_8bit",
        seed=250,
        data_seed=250,
        report_to="none",
        packing=False,
        padding_free=False,
        completion_only_loss=False,
        assistant_only_loss=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        eval_strategy="no",
        max_length=16384,
    )

    class TokenTrainer(SFTTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            return SequentialSampler(self.train_dataset)

    import importlib.util

    candidate = ROOT / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
    spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trainer = TokenTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[Guard(), Snapshot()],
    )
    started = time.time()
    with module.native_cudnn_attention():
        result = trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
    final = EXP / "snapshots" / f"arm_{ARM}" / f"step-{MAX_STEPS}"
    finished = result.global_step == MAX_STEPS
    if finished:
        final.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(final)
        tokenizer.save_pretrained(final)
    report = {
        "arm": ARM,
        "global_step": result.global_step,
        "train_loss": result.training_loss,
        "seconds": round(time.time() - started, 1),
        "supervised_tokens_canonical": supervised,
        "prompt_tokens_canonical": prompt_tokens,
        "checkpoint_250_unchanged": sha256_file(SOURCE_ADAPTER / "adapter_model.safetensors") == EXPECTED,
        "final_sha256": sha256_file(final / "adapter_model.safetensors") if finished else None,
        "learning_rate": 1e-5,
        "seed": 250,
        "max_steps": MAX_STEPS,
        "resumed_from": resume,
        "finished": finished,
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / f"training_arm_{ARM}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not finished or not report["checkpoint_250_unchanged"]:
        raise SystemExit("training did not finish cleanly")


if __name__ == "__main__":
    main()
