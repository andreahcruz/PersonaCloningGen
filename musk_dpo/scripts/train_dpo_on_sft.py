"""DPO on top of the Musk SFT adapter (the Lemkin recipe: SFT checkpoint first, then DPO).

The SFT adapter is loaded twice: "policy" (updated by DPO) and "reference" (frozen). So the DPO reference model is the
SFT model, not plain Llama. Same data and settings as the DPO-mixed run from plain Llama, so the two are comparable.

    python train_dpo_on_sft.py --sft /content/drive/MyDrive/musk_sft_adapter \
        --data dpo_full_brief_mixed.jsonl --out /content/drive/MyDrive/musk_sft_dpo_adapter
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


def to_chat(row):
    return {"prompt": [{"role": "user", "content": row["prompt"]}],
            "chosen": [{"role": "assistant", "content": row["chosen"]}],
            "rejected": [{"role": "assistant", "content": row["rejected"]}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="the SFT adapter folder (start point and DPO reference)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests only")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--save-steps", type=int, default=15, help="checkpoint to --out every N steps, so a stopped run resumes")
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import peft, transformers, trl
    from trl import DPOConfig, DPOTrainer

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    four_bit = cuda and not a.no_4bit
    sft = pathlib.Path(a.sft)
    assert (sft / "adapter_config.json").exists(), f"no SFT adapter in {sft}"

    train = load_dataset("json", data_files=a.data, split="train")
    assert set(train["split"]) == {"train"}, "training file must only contain split=train rows"
    train = train.select_columns(["prompt", "chosen", "rejected"]).map(to_chat)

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
    model = PeftModel.from_pretrained(model, str(sft), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(sft), adapter_name="reference")
    model.set_adapter("policy")

    cfg = DPOConfig(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    lr_scheduler_type="cosine", warmup_ratio=0.1, max_length=512, max_prompt_length=256, logging_steps=1,
                    save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
                    report_to="none", seed=a.seed, bf16=bf16, fp16=cuda and not bf16,
                    gradient_checkpointing=four_bit,
                    gradient_checkpointing_kwargs={"use_reentrant": False} if four_bit else None,
                    model_adapter_name="policy", ref_adapter_name="reference")
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=train, processing_class=tok)
    t0 = time.time()
    outp = pathlib.Path(a.out)
    ckpts = sorted(outp.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if outp.exists() else []
    if ckpts:
        print(f"RESUMING from {ckpts[-1].name} (same command continues a stopped run)")
    result = trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), selected_adapters=["policy"])
    # PEFT saves a non-default adapter in a subfolder; move it up so the folder loads like any other adapter
    sub = out / "policy"
    if sub.is_dir():
        for f in sub.iterdir():
            f.replace(out / f.name)
        sub.rmdir()
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    sft_manifest = sft / "run_manifest.json"
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": "dpo_on_sft", "base_model": a.model, "base_revision": a.revision,
        "start_adapter": str(sft), "reference": "the same SFT adapter, frozen (ref_adapter_name)",
        "start_adapter_train_sha256": json.loads(sft_manifest.read_text())["train_sha256"] if sft_manifest.exists() else None,
        "train_file": a.data, "train_sha256": sha256(a.data), "n_pairs": len(train),
        "settings": {"beta": a.beta, "lr": a.lr, "epochs": a.epochs, "max_steps": a.max_steps, "batch": a.batch,
                     "grad_accum": a.grad_accum, "scheduler": "cosine", "warmup_ratio": 0.1, "max_length": 512,
                     "max_prompt_length": 256, "four_bit": four_bit, "bf16": bf16, "seed": a.seed},
        "train_loss": result.training_loss, "seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    last = [l for l in trainer.state.log_history if "rewards/accuracies" in l][-1:]
    print(json.dumps({"train_loss": result.training_loss, **(last[0] if last else {})}, indent=1))


if __name__ == "__main__":
    main()
