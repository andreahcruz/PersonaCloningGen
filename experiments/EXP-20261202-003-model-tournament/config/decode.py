"""Limited decoding comparison. Does not train and does not truncate to 280 characters.

Selection uses the two screen X requests. Confirmation uses fresh confirmation
requests and is started only for a setting named on the command line.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
SETTINGS = {
    "baseline": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
    "temperature_0.5": {"temperature": 0.5, "top_p": 0.9, "repetition_penalty": 1.15},
    "repetition_1.25": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.25},
}
SELECT_KEYS = ["s-founder-x", "s-retention-x"]
CONFIRM_KEYS = ["c-leadership-x", "c-enterprise-x", "c-leadership-blog", "c-leadership-linkedin"]


def panel_rows() -> dict[str, dict]:
    rows = json.loads((EXP / "DEVELOPMENT_EVALUATION_PANEL.json").read_text(encoding="utf-8"))["requests"]
    return {row["key"]: row for row in rows}


def main() -> None:
    stage = sys.argv[1]
    names = sys.argv[2].split(",")
    setting_names = sys.argv[3].split(",")
    if stage not in {"select", "confirm"}:
        raise SystemExit("stage must be select or confirm")
    keys = SELECT_KEYS if stage == "select" else CONFIRM_KEYS
    panel = panel_rows()
    candidates = {row["name"]: row for row in json.loads((EXP / "config/candidates.json").read_text(encoding="utf-8"))}
    destination = EXP / "raw/decoding_generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["adapter"], row["setting"], row["key"]))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    eos = [token for token in ({128009, 128001, tokenizer.eos_token_id}) if token is not None]
    for name in names:
        model = PeftModel.from_pretrained(base, str(ROOT / candidates[name]["path"]))
        model.eval()
        for key in keys:
            item = panel[key]
            messages = [{"role": "user", "content": item["instruction"]}]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            prompt_len = int(ids.shape[1])
            ceiling = LIMIT - prompt_len
            for setting_name in setting_names:
                if (name, setting_name, key) in done:
                    continue
                setting = SETTINGS[setting_name]
                random.seed(int(item["seed"]))
                torch.manual_seed(int(item["seed"]))
                torch.cuda.manual_seed_all(int(item["seed"]))
                started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(
                        input_ids=ids.to(model.device), max_new_tokens=ceiling, do_sample=True,
                        temperature=setting["temperature"], top_p=setting["top_p"],
                        repetition_penalty=setting["repetition_penalty"], eos_token_id=eos,
                    )
                token_ids = [int(token) for token in output[0, prompt_len:].tolist()]
                hit = len(token_ids) >= ceiling
                reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos else "other"
                answer = tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)
                record = {
                    "adapter": name, "setting": setting_name, "stage": stage, "key": key,
                    "medium": item["medium"], "seed": item["seed"], "instruction": item["instruction"],
                    "topic_groups": item.get("topic_groups") or [],
                    "temperature": setting["temperature"], "top_p": setting["top_p"],
                    "repetition_penalty": setting["repetition_penalty"],
                    "prompt_tokens": prompt_len, "output_budget": ceiling, "tokens": len(token_ids),
                    "stop_reason": reason, "hit_ceiling": hit, "answer": answer,
                    "seconds": round(time.perf_counter() - started, 3),
                }
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(json.dumps({"adapter": name, "setting": setting_name, "key": key, "tokens": len(token_ids), "chars": len(answer), "stop": reason}), flush=True)
        base = model.unload()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
