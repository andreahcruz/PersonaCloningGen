"""Compare the paraphrase, the SFT reference, and the DPO policy on held-out transfers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)

PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
EXAMPLES = ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/style_examples.json"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTERS = {
    "sft": Path(r"D:\hf-models\astrapop\EXP-20261125-006\sft_adapter"),
    "dpo": Path(r"D:\hf-models\astrapop\EXP-20261125-006\dpo_adapter"),
}


def prompt_for(paraphrase: str, refs: list[str]) -> str:
    short = [" ".join(ref.split()[:40]) for ref in refs]
    return "".join(f"[REF]{ref}[/REF]" for ref in short) + f"[SRC]{paraphrase}[/SRC]"


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][112:]
    refs = [row["text"] for row in json.loads(EXAMPLES.read_text(encoding="utf-8"))["examples"]]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    generations = [{"arm": "paraphrase", "id": row["id"], "output": row["paraphrase"]} for row in rows]
    for name, path in ADAPTERS.items():
        model = AutoModelForCausalLM.from_pretrained(
            PINNED, local_files_only=True, device_map="cuda",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            ),
        )
        model = PeftModel.from_pretrained(model, path)
        model.eval()
        for row in rows:
            encoded = tokenizer(prompt_for(row["paraphrase"], refs), return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=False, max_new_tokens=64)
            text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            generations.append({"arm": name, "id": row["id"], "output": text})
            print(name, row["id"], len(text.split()), flush=True)
        del model
        torch.cuda.empty_cache()
    (EXP / "raw" / "generations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8",
    )
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    summary = {}
    for arm in ("paraphrase", "sft", "dpo"):
        subset = [row for row in generations if row["arm"] == arm]
        summary[arm] = {
            "style": round(sum(style_distance(row["output"], style) for row in subset) / len(subset), 3),
            "perspective": round(sum(style_distance(row["output"], perspective) for row in subset) / len(subset), 3),
            "words": round(sum(len(row["output"].split()) for row in subset) / len(subset), 1),
            "n": len(subset),
        }
        print(arm, summary[arm], flush=True)
    (EXP / "metrics" / "transfer_scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
