"""Four short title continuations for the ordinary and name-masked LoRAs."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
STORE = Path(r"D:\hf-models\literature\EXP-20261125-012")
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance  # noqa: E402

spec = importlib.util.spec_from_file_location("score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def main() -> None:
    topics = [json.loads(line) for line in TOPICS.read_text(encoding="utf-8").splitlines() if line.strip()]
    topics = [row for row in topics if row.get("stage") == "development" and row.get("condition") == "p0"][8:12]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    summary = {}
    for name, path in (("checkpoint250", CHECKPOINT), ("ordinary", STORE / "ordinary"), ("name_masked", STORE / "name_masked")):
        model = AutoModelForCausalLM.from_pretrained(
            PINNED, local_files_only=True, device_map="cuda",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        )
        model = PeftModel.from_pretrained(model, path)
        model.eval()
        outputs = []
        for topic in topics:
            torch.manual_seed(int(topic["seed"]))
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=128, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            outputs.append({"id": topic["id"], "title": topic["title"], "output": text})
            print(name, topic["id"], len(text.split()), flush=True)
        summary[name] = {
            "style": round(sum(style_distance(row["output"], style) for row in outputs) / len(outputs), 3),
            "perspective": round(sum(style_distance(row["output"], perspective) for row in outputs) / len(outputs), 3),
            "topic": round(sum(suite.topic_coverage(row["title"], row["output"]) or 0 for row in outputs) / len(outputs), 3),
            "name_mentions": sum(len(re.findall(r"\b(?:Jason|Lemkin|SaaStr)\b", row["output"])) for row in outputs),
            "words": round(sum(len(row["output"].split()) for row in outputs) / len(outputs), 1),
            "budget": "128 new tokens, not a full-article comparison",
        }
        del model
        torch.cuda.empty_cache()
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
