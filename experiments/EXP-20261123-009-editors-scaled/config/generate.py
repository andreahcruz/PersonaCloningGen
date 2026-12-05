"""Full-length generations for the scaled EDITORS adapters. Resumable."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/EXP-20261123-002-editors-style-imitation"
sys.path.insert(0, str(PILOT / "config"))
from editors_math import InputDeflation

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
MAX_NEW = 2008
WINDOW = 8192
HOOKS = {"count": 0}


def suffix(name: str) -> str:
    marker = "layers."
    index = name.find(marker)
    return name[index:] if index >= 0 else name


def install(model, bases: dict) -> int:
    by_suffix = {suffix(name): tensor for name, tensor in bases.items()}
    installed = 0
    for name, module in model.named_modules():
        basis = by_suffix.get(suffix(name))
        if basis is None or not name.endswith(("q_proj", "k_proj", "v_proj")):
            continue

        def hook(mod, args, basis=basis):
            HOOKS["count"] += 1
            return InputDeflation(basis, 1.0)(mod, args)

        module.register_forward_pre_hook(hook)
        installed += 1
    if installed != 96:
        raise RuntimeError(f"expected 96 hooks, installed {installed}")
    return installed


def load_base():
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    return tokenizer, model


def generate(model, tokenizer, title: str, seed: int) -> dict:
    torch.manual_seed(seed)
    instruction = f"Write a blog post in the style of Jason Lemkin about: {title}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    before = HOOKS["count"]
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, prompt_tokens:].tolist()
    return {
        "answer": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": len(new_tokens),
        "hook_calls": HOOKS["count"] - before,
        "instruction": instruction,
    }


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "development" and row.get("condition") == "p0":
            rows.append(row)
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 development titles, found {len(rows)}")
    return rows


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["arm"], row["prompt_id"]))
    return found


def main() -> None:
    if not (EXP / "EVAL_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    learned = torch.load(EXP / "metrics" / "learned_bases.pt", map_location="cpu", weights_only=False)["bases"]
    random_bases = torch.load(EXP / "metrics" / "random_bases.pt", map_location="cpu", weights_only=False)["bases"]
    chosen = topics()
    out = EXP / "raw" / "generations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = done(out)
    arms = (
        ("B_deflation", None, learned),
        ("C_style", EXP / "raw" / "style_plain_adapter", None),
        ("D_editors", EXP / "raw" / "style_deflated_adapter", learned),
        ("R_random", EXP / "raw" / "style_random_adapter", random_bases),
    )
    for arm, adapter, bases in arms:
        pending = [topic for topic in chosen if (arm, topic["prompt_id"]) not in finished]
        if not pending:
            print(arm, "complete", flush=True)
            continue
        tokenizer, model = load_base()
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model.eval()
        if bases is not None:
            print(arm, "hooks", install(model, bases), flush=True)
        with out.open("a", encoding="utf-8") as handle:
            for topic in pending:
                row = generate(model, tokenizer, topic["title"], int(topic["seed"]))
                if bases is not None and row["hook_calls"] <= 0:
                    raise RuntimeError(f"{arm} generated without deflation hooks")
                record = {
                    "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
                    "title": topic["title"], "stratum": topic.get("stratum"), "seed": topic["seed"],
                    "prompt_form": "title_instruction_chat", **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, topic["prompt_id"], row["generated_tokens"], row["hook_calls"], flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
