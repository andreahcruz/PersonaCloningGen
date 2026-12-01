"""Train a QLoRA DPO adapter for the Musk style pilot (Colab GPU).

Starts from plain Llama 3.1 8B Instruct (the same base and revision as generate_eval_outputs.py), never from
another adapter. Prompts are wrapped as chat messages so DPOTrainer applies the Llama 3.1 chat template, which
matches how generate_eval_outputs.py prompts the model at test time.

    python musk_dpo/scripts/train_dpo.py --out /content/drive/MyDrive/musk_dpo_adapter

Writes the adapter, the training log and run_manifest.json (data hash, git commit, settings, versions, GPU)
into --out.
"""
import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
import time

BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TRAIN_FILE = "musk_dpo/data/dpo_pilot_brief_paraphrase_lenbal.jsonl"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except Exception:
        return None, None


def to_chat(row):
    return {"prompt": [{"role": "user", "content": row["prompt"]}],
            "chosen": [{"role": "assistant", "content": row["chosen"]}],
            "rejected": [{"role": "assistant", "content": row["rejected"]}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=TRAIN_FILE)
    ap.add_argument("--out", required=True, help="adapter output folder")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests only")
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import peft, transformers, trl
    from trl import DPOConfig, DPOTrainer

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    four_bit = cuda and not a.no_4bit

    train = load_dataset("json", data_files=a.data, split="train")
    assert set(train["split"]) == {"train"}, "training file must only contain split=train rows"
    train = train.select_columns(["prompt", "chosen", "rejected"]).map(to_chat)

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = {}
    if four_bit:
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16),
              "device_map": "auto"}
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, **kw)
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})

    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    cfg = DPOConfig(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                    max_steps=a.max_steps, per_device_train_batch_size=a.batch,
                    gradient_accumulation_steps=a.grad_accum, lr_scheduler_type="cosine", warmup_ratio=0.1,
                    max_length=512, max_prompt_length=256, logging_steps=1, save_strategy="no", report_to="none",
                    seed=a.seed, bf16=bf16, fp16=cuda and not bf16, gradient_checkpointing=four_bit,
                    gradient_checkpointing_kwargs={"use_reentrant": False} if four_bit else None)

    # ref_model=None with a peft_config: the reference model is the base with the adapter disabled.
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=train, processing_class=tok,
                         peft_config=lora)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)

    out = pathlib.Path(a.out)
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    commit, dirty = git_state()
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit, "git_dirty": dirty,
        "base_model": a.model, "base_revision": a.revision, "start_adapter": None,
        "train_file": a.data, "train_sha256": sha256(a.data), "n_pairs": len(train),
        "settings": {"beta": a.beta, "lr": a.lr, "epochs": a.epochs, "max_steps": a.max_steps, "batch": a.batch,
                     "grad_accum": a.grad_accum, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
                     "lora_dropout": 0.05, "scheduler": "cosine", "warmup_ratio": 0.1, "max_length": 512,
                     "max_prompt_length": 256, "four_bit": four_bit, "bf16": bf16, "seed": a.seed},
        "train_loss": result.training_loss, "seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    last = [l for l in trainer.state.log_history if "rewards/accuracies" in l][-1:]
    print(json.dumps({"train_loss": result.training_loss, **(last[0] if last else {})}, indent=1))


if __name__ == "__main__":
    main()
