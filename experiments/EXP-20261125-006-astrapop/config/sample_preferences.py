"""Sample two rewrites from the SFT reference and rank them with the calibrated reward."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
EXAMPLES = ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/style_examples.json"
STYLE_VECTOR = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/metrics/style_vector.pt"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER = Path(r"D:\hf-models\astrapop\EXP-20261125-006\sft_adapter")
STYLE_ID = "AnnaWegmann/Style-Embedding"
STYLE_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"


def prompt_for(paraphrase: str, refs: list[str]) -> str:
    short = [" ".join(ref.split()[:40]) for ref in refs]
    return "".join(f"[REF]{ref}[/REF]" for ref in short) + f"[SRC]{paraphrase}[/SRC]"


def reward(toward: float, source_tokens: int, output_tokens: int) -> float:
    if output_tokens < 1:
        return -1000.0
    ratio = min(source_tokens, output_tokens) / max(source_tokens, output_tokens)
    return toward - (math.exp(1 - ratio) ** 0.5 - 1)


def main() -> None:
    calibration = json.loads((EXP / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    if not calibration["passed"] or calibration["formula"] != "T - (LP^0.5 - 1)":
        raise SystemExit("preference sampling requires the passing toward-only reward")
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][80:112]
    refs = [row["text"] for row in json.loads(EXAMPLES.read_text(encoding="utf-8"))["examples"]]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    samples = []
    for index, row in enumerate(rows):
        prompt = prompt_for(row["paraphrase"], refs)
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = []
        for seed in (298 + index, 299 + index):
            torch.manual_seed(seed)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=64,
                )
            text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            outputs.append(text)
        samples.append({"id": row["id"], "paraphrase": row["paraphrase"], "prompt": prompt, "outputs": outputs})
        print(index, [len(text.split()) for text in outputs], flush=True)
    del model
    torch.cuda.empty_cache()
    device = "cuda"
    target = torch.load(STYLE_VECTOR, map_location="cpu", weights_only=True)["style"].to(device)
    target = F.normalize(target, dim=0)
    style_tokenizer = AutoTokenizer.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True)
    style_model = AutoModel.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True).to(device).eval()
    kept = []
    for row in samples:
        scored = []
        for text in row["outputs"]:
            encoded = style_tokenizer(text if text.strip() else " ", truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = style_model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vector = F.normalize(((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).squeeze(0), dim=0)
            toward = float(torch.dot(vector, target))
            source_tokens = len(tokenizer(row["paraphrase"], add_special_tokens=False)["input_ids"])
            output_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"]) if text.strip() else 0
            scored.append((reward(toward, source_tokens, output_tokens), text))
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored[0][1] == scored[1][1]:
            continue
        kept.append({
            "id": row["id"], "prompt": row["prompt"], "chosen": scored[0][1], "rejected": scored[1][1],
            "chosen_reward": round(scored[0][0], 4), "rejected_reward": round(scored[1][0], 4),
        })
    out = EXP / "raw" / "preferences.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    print({"kept": len(kept), "sampled": len(samples)}, flush=True)


if __name__ == "__main__":
    main()
