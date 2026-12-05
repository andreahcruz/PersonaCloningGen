"""Title-only plans. Does not open article bodies or confirmation rows."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
OUT = EXP / "raw" / "plans.jsonl"
FORBIDDEN = ("EXP-20261121-008-final-heldout", "accepted_instructions", "FROZEN_CONTROL_VISITS", "lemkin_gold_eval")
STOP = {
    "about", "after", "again", "also", "and", "are", "because", "been", "before", "but",
    "can", "dear", "does", "from", "have", "into", "just", "more", "most", "much", "not",
    "only", "over", "saastr", "that", "the", "their", "them", "then", "there", "these",
    "this", "through", "what", "when", "with", "would", "write", "your",
}
TEMPLATE = (
    "Title: {title}\n\n"
    "Write a content plan for a blog post with this title. Use only the title. Do not change the subject.\n\n"
    "Include the central claim suggested by the title, three supporting points, the audience, and the writing task.\n"
    "Reply with the plan only. Do not write the blog post."
)


def content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[A-Za-z']+", text.lower()) if len(word) > 3 and word not in STOP}


def assess(title: str, plan: str) -> dict:
    words = plan.split()
    title_words = content_words(title)
    overlap = len(title_words & content_words(plan)) / len(title_words) if title_words else 0.0
    reasons = []
    if not 40 <= len(words) <= 220:
        reasons.append("length")
    if overlap < 0.5:
        reasons.append("topic_drift")
    lowered = plan.lower()
    if any(phrase in lowered for phrase in ("original text", "article body", "as the answer")):
        reasons.append("source_language")
    return {"words": len(words), "title_overlap": round(overlap, 3), "valid": not reasons, "reasons": reasons}


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") != "development" or row.get("condition") != "p0":
            continue
        rows.append({key: row[key] for key in ("prompt_id", "id", "group_id", "title", "stratum", "seed", "instruction")})
    if len(rows) != 24:
        raise SystemExit(f"expected 24 development titles, found {len(rows)}")
    return rows


def main() -> None:
    for name in FORBIDDEN:
        if name in str(TOPICS):
            raise SystemExit(name)
    selected = topics()
    sample = [selected[index]["prompt_id"] for index in (0, 8, 16)]
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "qualitative_sample.json").write_text(
        json.dumps({"rule": "development file order indexes 0, 8, 16", "prompt_ids": sample}, indent=2),
        encoding="utf-8",
    )
    done = {}
    if OUT.is_file():
        done = {json.loads(line)["prompt_id"]: json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}
    pending = [row for row in selected if row["prompt_id"] not in done]
    if pending:
        import torch
        from unsloth import FastLanguageModel

        snapshot = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(snapshot), max_seq_length=4096, dtype=None, load_in_4bit=True, local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        if getattr(model, "peft_config", None):
            raise RuntimeError("planner loaded an adapter")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("a", encoding="utf-8") as handle:
            for row in pending:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": TEMPLATE.format(title=row["title"])}],
                    tokenize=False, add_generation_prompt=True,
                )
                encoded = tokenizer(prompt, return_tensors="pt")
                with torch.inference_mode():
                    output = model.generate(
                        encoded["input_ids"].to(model.device),
                        attention_mask=encoded["attention_mask"].to(model.device),
                        max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                    )
                text = tokenizer.decode(output[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                record = {**row, "plan": text, **assess(row["title"], text)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(row["prompt_id"], record["valid"], record["reasons"], record["words"], flush=True)
        done = {json.loads(line)["prompt_id"]: json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}
    summary = {
        "n": len(done),
        "valid": sum(1 for row in done.values() if row["valid"]),
        "topic_drift": sum(1 for row in done.values() if "topic_drift" in row["reasons"]),
        "length": sum(1 for row in done.values() if "length" in row["reasons"]),
    }
    (EXP / "metrics" / "plan_validity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
