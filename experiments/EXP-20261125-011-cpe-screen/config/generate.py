"""Four-title screen of the existing Critique-Post-Edit adapters. No training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
CPE = Path(r"D:\hf-models\cpe\EXP-20261125-010")
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
EXPECTED = {
    "checkpoint250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "hybrid": "670641bdf9cc4c89da08f04cf3e6f59b03ca8e6fbda7485286c38357e970dced",
    "ppo": "36d469830728b350fa4fbbabb1d1da0bfb042f4304880c52d90b7f971a868b12",
    "refresh": "3311072ccef36e8a9477f93f94a048cdc39301838a4d09b01711497ea10c4427",
}
PATHS = {
    "checkpoint250": CHECKPOINT,
    "hybrid": CPE / "hybrid_adapter",
    "ppo": CPE / "ppo_control",
    "refresh": CPE / "hybrid_refresh",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if not (EXP / "EVAL_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    for name, path in PATHS.items():
        found = sha256(path / "adapter_model.safetensors")
        if found != EXPECTED[name]:
            raise SystemExit(f"{name} hash {found}")
    topics = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "development" and row.get("condition") == "p0":
            topics.append(row)
    topics = topics[4:8]
    if [row["id"] for row in topics] != ["blog:1030", "blog:1037", "blog:1039", "blog:1047"]:
        raise SystemExit([row["id"] for row in topics])
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT, adapter_name="checkpoint250")
    for name in ("hybrid", "ppo", "refresh"):
        model.load_adapter(PATHS[name], adapter_name=name)
    model.eval()
    rows = []
    for name in ("checkpoint250", "hybrid", "ppo", "refresh"):
        model.set_adapter(name)
        for topic in topics:
            torch.manual_seed(int(topic["seed"]))
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(
                    **encoded, max_new_tokens=2008, do_sample=True, temperature=0.7, top_p=0.9,
                    repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            rows.append({
                "arm": name, "id": topic["id"], "title": topic["title"], "seed": topic["seed"],
                "output": text, "words": len(text.split()),
            })
            print(name, topic["id"], rows[-1]["words"], flush=True)
    if sha256(CHECKPOINT / "adapter_model.safetensors") != EXPECTED["checkpoint250"]:
        raise SystemExit("checkpoint 250 changed")
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "generations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
