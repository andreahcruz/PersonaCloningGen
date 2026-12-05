"""Pinned-base rejections for the two frozen subsets. Checkpoint 250 is not loaded."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
MAX_NEW = 768
LETTER = re.compile(r"[A-Za-z]")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_base():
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
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {
        "rejected": text,
        "rejected_words": len(text.split()),
        "generated_tokens": int(output.shape[1] - prompt_tokens),
        "instruction": instruction,
        "prompt_tokens": prompt_tokens,
        "seed": seed,
    }


def reason(chosen: str, rejected: str, title: str) -> str | None:
    text = (rejected or "").strip()
    words = len(text.split())
    coverage = suite.topic_coverage(title, text) if text else 0
    if words < 40 or not LETTER.search(text):
        return "short_or_empty"
    if coverage is not None and coverage < 0.15:
        return "off_topic"
    if text == chosen:
        return "duplicate_of_chosen"
    return None


def body_for(source_line: int) -> str:
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index == source_line:
                return " ".join((json.loads(line).get("content") or "").split())
    raise SystemExit(f"missing source line {source_line}")


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    frozen = json.loads((EXP / "metrics" / "frozen_selection.json").read_text(encoding="utf-8"))
    by_id = {}
    for path in (
        EXP / "raw" / "selected_a.jsonl",
        EXP / "raw" / "selected_b.jsonl",
        EXP / "raw" / "alternate_sources.jsonl",
    ):
        for row in read_jsonl(path):
            by_id[row["id"]] = row
    out = EXP / "raw" / "rejected_base.jsonl"
    done = {(row["dataset"], row["id"]) for row in read_jsonl(out)}
    tokenizer, model = load_base()
    swaps = []
    with out.open("a", encoding="utf-8") as handle:
        for label in ("a", "b"):
            selected = read_jsonl(EXP / "raw" / f"selected_{label}.jsonl")
            final_rows = []
            for slot, row in enumerate(selected):
                candidates = [row["id"], *frozen["alternates"][{"a": "A", "b": "B"}[label]][slot]]
                kept = None
                for candidate in candidates:
                    source = by_id[candidate]
                    if (label, candidate) not in done:
                        generated = generate(model, tokenizer, source["title"], 298 + slot)
                        record = {"dataset": label, "slot": slot, "id": candidate, "title": source["title"], **generated}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
                        done.add((label, candidate))
                        print(label, candidate, generated["generated_tokens"], generated["rejected_words"], flush=True)
                    else:
                        generated = next(item for item in read_jsonl(out) if item["dataset"] == label and item["id"] == candidate)
                    failure = reason(source["chosen"], generated["rejected"], source["title"])
                    if failure:
                        print("filtered", label, candidate, failure, flush=True)
                        continue
                    kept = (source, generated)
                    if candidate != row["id"]:
                        swaps.append({"dataset": label, "slot": slot, "replaced": row["id"], "used": candidate})
                    break
                if kept is None:
                    raise SystemExit(f"{label} slot {slot} exhausted its frozen alternates")
                source, generated = kept
                final_rows.append({
                    "id": source["id"],
                    "title": source["title"],
                    "prompt": generated["instruction"],
                    "chosen": source["chosen"],
                    "rejected": generated["rejected"],
                    "chosen_words": source["chosen_words"],
                    "rejected_words": generated["rejected_words"],
                    "word_ratio": round(generated["rejected_words"] / source["chosen_words"], 3),
                    "group_id": source["group_id"],
                    "body_sha256": source["body_sha256"],
                    "dear": source["dear"],
                    "slot": slot,
                    "seed": 298 + slot,
                    "rejection_source": "pinned_base",
                })
            path = EXP / "raw" / f"pairs_{label}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows), encoding="utf-8")
            print("pairs", label, [row["id"] for row in final_rows], flush=True)
    (EXP / "metrics" / "rejection_swaps.json").write_text(json.dumps(swaps, indent=2) + "\n", encoding="utf-8")
    print("rejections_complete", len(swaps), flush=True)


if __name__ == "__main__":
    main()
