"""Train the Musk multitask SFT adapter (QLoRA), the Musk counterpart of Lemkin's checkpoint-250 step.

Starts from plain Llama 3.1 8B Instruct (4-bit, same base and revision as every Musk run). Loss is on Elon's text
only (the assistant turn), never on the instruction. Writes the adapter, train_log.json and run_manifest.json.

    python train_sft.py --data musk_sft_train.jsonl --eval musk_sft_eval.jsonl --out /content/drive/MyDrive/musk_sft_adapter
"""
import argparse
import hashlib
import json
import pathlib
import platform
import time

BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def to_prompt_completion(row):
    user, assistant = row["messages"]
    assert user["role"] == "user" and assistant["role"] == "assistant"
    return {"prompt": [user], "completion": [assistant]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests only")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=20, help="checkpoint to --out every N steps, so a stopped run resumes")
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import peft, transformers, trl
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    four_bit = cuda and not a.no_4bit

    def load(path):
        ds = load_dataset("json", data_files=path, split="train")
        assert set(ds["split"]) == {"train"}, f"{path}: only split=train rows may be used"
        return ds.map(to_prompt_completion, remove_columns=ds.column_names)

    train = load(a.data)
    evl = load(a.eval) if a.eval else None

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if four_bit:
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16),
              "device_map": "auto"}
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, **kw)
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
                    per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
                    gradient_accumulation_steps=a.grad_accum, lr_scheduler_type="cosine", warmup_ratio=0.05,
                    max_length=a.max_length, packing=False, completion_only_loss=True, logging_steps=5,
                    eval_strategy="steps" if evl is not None else "no", eval_steps=a.eval_steps,
                    save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
                    report_to="none", seed=a.seed, bf16=bf16, fp16=cuda and not bf16,
                    gradient_checkpointing=four_bit,
                    gradient_checkpointing_kwargs={"use_reentrant": False} if four_bit else None)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=evl, processing_class=tok, peft_config=lora)
    t0 = time.time()
    ckpts = sorted(pathlib.Path(a.out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if pathlib.Path(a.out).exists() else []
    if ckpts:
        print(f"RESUMING from {ckpts[-1].name} (same command continues a stopped run)")
    result = trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    final_eval = trainer.evaluate() if evl is not None else {}
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    out = pathlib.Path(a.out)
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": "sft", "base_model": a.model, "base_revision": a.revision,
        "start_adapter": None, "train_file": a.data, "train_sha256": sha256(a.data), "n_train": len(train),
        "eval_file": a.eval, "eval_sha256": sha256(a.eval) if a.eval else None, "n_eval": len(evl) if evl is not None else 0,
        "settings": {"lr": a.lr, "epochs": a.epochs, "max_steps": a.max_steps, "batch": a.batch, "grad_accum": a.grad_accum,
                     "max_length": a.max_length, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha, "lora_dropout": 0.05,
                     "scheduler": "cosine", "warmup_ratio": 0.05, "completion_only_loss": True, "four_bit": four_bit,
                     "bf16": bf16, "seed": a.seed},
        "train_loss": result.training_loss, "final_eval": final_eval, "seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"train_loss": result.training_loss, **final_eval}, indent=1))


if __name__ == "__main__":
    main()
