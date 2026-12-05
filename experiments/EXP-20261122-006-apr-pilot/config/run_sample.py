"""Bounded APR attribution sample on train articles. Does not train."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
VISITS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_CONTROL_VISITS.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
OUT = EXP / "raw" / "apr_sample.jsonl"
WORD_CAP = 800

from apr_prompt import APR_PROMPT  # noqa: E402


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def choose() -> list[dict]:
    blocked = {row["id"] for row in rows(TOPICS)}
    pool = [row for row in rows(VISITS) if row.get("split") == "train" and row["id"] not in blocked]
    pool.sort(key=lambda row: row["id"])
    if len(pool) < 8:
        raise SystemExit("fewer than 8 eligible train articles")
    step = len(pool) // 8
    return [pool[index * step] for index in range(8)]


def assess(article: str, paraphrase: str) -> dict:
    numbers = re.findall(r"\d+(?:\.\d+)?", paraphrase)
    missing = sorted({number for number in numbers if number not in article})
    first_person = bool(re.search(r"(^|\s)I(\s|'m|'ve|'ll)", paraphrase))
    return {
        "jason_lemkin_mentions": paraphrase.count("Jason Lemkin"),
        "missing_numbers": missing,
        "first_person": first_person,
        "passes": paraphrase.count("Jason Lemkin") > 0 and not missing and not first_person,
    }


def main() -> None:
    selected = choose()
    done = set()
    if OUT.is_file():
        done = {json.loads(line)["id"] for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}
    pending = [row for row in selected if row["id"] not in done]
    if pending:
        import torch
        from unsloth import FastLanguageModel

        snapshot = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(snapshot), max_seq_length=4096, dtype=None, load_in_4bit=True, local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        if getattr(model, "peft_config", None):
            raise RuntimeError("APR sample loaded an adapter")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("a", encoding="utf-8") as handle:
            for row in pending:
                words = row["output"].split()
                article = " ".join(words[:WORD_CAP])
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": APR_PROMPT.format(article=article)}],
                    tokenize=False, add_generation_prompt=True,
                )
                encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3800)
                with torch.inference_mode():
                    output = model.generate(
                        encoded["input_ids"].to(model.device),
                        attention_mask=encoded["attention_mask"].to(model.device),
                        max_new_tokens=384, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                    )
                text = tokenizer.decode(output[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                record = {
                    "id": row["id"], "title": row["title"], "article_words": len(words),
                    "shown_words": min(len(words), WORD_CAP), "paraphrase": text, **assess(article, text),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(row["id"], record["passes"], record["missing_numbers"], record["jason_lemkin_mentions"], flush=True)
    written = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {"n": len(written), "passed": sum(row["passes"] for row in written), "training": "not started"}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "apr_sample.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
