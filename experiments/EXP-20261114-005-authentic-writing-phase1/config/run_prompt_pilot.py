"""36-generation prompt comparison on frozen checkpoint 250.

Development topics only. Retrieval off. Does not edit generate.py, the
evaluator, or the adapter. Social topics are taken from the already audited
v1 labels and are not training data.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate import format_spec_to_prompt
from host_finetune.eval_gold_rag import format_score, requirement_coverage
from host_finetune.generation_diagnostics import stop_metadata
from host_finetune.relabel_continuations import sentence_final
from host_finetune.unified_eval import completion_gate, format_gate

OUT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
ADAPTER_SHA = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
BLOGS = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
LABELS = OUT / "SOCIAL_LABEL_PILOT.jsonl"
SPECS = ROOT / "formats/format_specs.yaml"
ITEMS = OUT / "raw/prompt_pilot_items.json"
GENERATIONS = OUT / "raw/prompt_pilot_generations.jsonl"
SUMMARY = OUT / "metrics/prompt_pilot_summary.json"

SEED = 42
PER_FORMAT = 4
MAX_SEQ = 4096
CEILING = {"blog": 2008, "linkedin": 551, "x": 91}
FORMAT_NAME = {"blog": "blog_draft", "linkedin": "linkedin_post", "x": "x_thread"}
TASK_NAME = {"blog": "blog post", "linkedin": "LinkedIn post", "x": "X post"}
X_UNSAFE = {"x-006", "x-017", "x-032", "x-045", "x-046", "x-055", "x-067", "x-072", "x-077"}
X_POINTER = {"x-004", "x-016", "x-018", "x-024", "x-035", "x-047", "x-068", "x-069", "x-076", "x-090"}
LI_WEAK = {"linkedin-003", "linkedin-012", "linkedin-066", "linkedin-085"}
LI_PROMO = {
    "linkedin-004", "linkedin-025", "linkedin-028", "linkedin-030", "linkedin-032",
    "linkedin-050", "linkedin-051", "linkedin-052", "linkedin-061", "linkedin-063",
    "linkedin-076", "linkedin-086", "linkedin-090",
}
IQR = {"blog": (325, 865), "linkedin": (69, 219), "x": (17, 34)}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def suitable(row: dict) -> bool:
    if row.get("abstain") or not row.get("topic"):
        return False
    pilot_id = row["pilot_id"]
    if pilot_id.startswith("x-"):
        return pilot_id not in X_UNSAFE and pilot_id not in X_POINTER
    return pilot_id not in LI_WEAK and pilot_id not in LI_PROMO


def select_items() -> list[dict]:
    gold_topics = {row.get("topic", "").strip() for row in read_jsonl(GOLD)}
    titles = {}
    with BLOGS.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                titles[line_no] = json.loads(line).get("title") or ""
    validation = []
    for row in read_jsonl(ADMITTED):
        if row.get("source") == "blog" and row.get("split") == "validation":
            title = titles.get(int(row["source_line"]), "").strip()
            if title and title not in gold_topics:
                validation.append({
                    "source_document_id": row["id"],
                    "group_id": row["group_id"],
                    "split": row["split"],
                    "topic": title,
                })
    rng = random.Random(SEED)
    rng.shuffle(validation)
    chosen = []
    for slot, row in enumerate(validation[:PER_FORMAT]):
        chosen.append({**row, "medium": "blog", "slot": slot, "topic_source": "admitted_validation_title"})
    labels = [row for row in read_jsonl(LABELS) if suitable(row)]
    for medium in ("linkedin", "x"):
        pool = [row for row in labels if row["format"] == medium]
        rng.shuffle(pool)
        for slot, row in enumerate(pool[:PER_FORMAT]):
            chosen.append({
                "medium": medium,
                "slot": slot,
                "topic": row["topic"].strip().rstrip("."),
                "topic_source": "v1_audit_training_suitable_label",
                "pilot_id": row["pilot_id"],
                "source_document_id": row["source_document_id"],
                "group_id": row["group_id"],
                "split": row["split"],
            })
    specs = yaml.safe_load(SPECS.read_text(encoding="utf-8"))
    items = []
    for row in chosen:
        medium = row["medium"]
        topic = row["topic"]
        name = TASK_NAME[medium]
        training = f"Write a {name} in the style of Jason Lemkin about: {topic}"
        contract = f"Write a complete {name} in the style of Jason Lemkin about: {topic}."
        guided = contract + "\n\n" + format_spec_to_prompt(specs[FORMAT_NAME[medium]])
        for arm, prompt in (("training", training), ("contract", contract), ("format_profile", guided)):
            items.append({
                **row,
                "arm": arm,
                "prompt": prompt,
                "max_new_tokens": CEILING[medium],
                "seed": SEED,
                "id": f"{arm}-{medium}-{row['slot']:02d}",
            })
    return items


def score(item: dict, answer: str, stopping: dict) -> dict:
    row = {
        "answer": answer,
        "medium": item["medium"],
        "topic": item["topic"],
        "prompt": item["prompt"],
        "early_eos": stopping["early_eos"],
        "stop_reason": stopping["stop_reason"],
    }
    words = len(answer.split())
    lo, hi = IQR[item["medium"]]
    thread_lines = sum(
        1 for line in answer.splitlines()
        if __import__("re").match(r"^(Post\s+\d+|[1-9]\d*/)\b", line.strip())
    )
    spec = yaml.safe_load(SPECS.read_text(encoding="utf-8"))[FORMAT_NAME[item["medium"]]]
    return {
        "words": words,
        "inside_authentic_iqr": lo <= words <= hi,
        "sentence_final": bool(answer.strip()) and sentence_final(answer),
        "thread_post_markers": thread_lines,
        "completion_gate": completion_gate(row),
        "format_gate": format_gate(row),
        "brief_alignment": requirement_coverage(row)["brief_alignment"],
        "format_spec_score": format_score(answer, FORMAT_NAME[item["medium"]], spec),
    }


def generate(items: list[dict]) -> None:
    done = {}
    if GENERATIONS.exists():
        for row in read_jsonl(GENERATIONS):
            done[row["id"]] = row
    pending = [item for item in items if item["id"] not in done]
    if not pending:
        print("generations already complete", flush=True)
        return
    digest = sha256_file(ADAPTER / "adapter_model.safetensors")
    if digest != ADAPTER_SHA:
        raise SystemExit(f"adapter hash mismatch: {digest}")
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ADAPTER),
        max_seq_length=MAX_SEQ,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    GENERATIONS.parent.mkdir(parents=True, exist_ok=True)
    with GENERATIONS.open("a", encoding="utf-8") as handle:
        for item in pending:
            set_seed(item["seed"])
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            prompt_tokens = int(encoded["input_ids"].shape[1])
            if prompt_tokens + item["max_new_tokens"] > MAX_SEQ:
                raise SystemExit(
                    f"{item['id']} needs {prompt_tokens}+{item['max_new_tokens']} tokens, above {MAX_SEQ}"
                )
            input_ids = encoded["input_ids"].to(model.device)
            attention = encoded.get("attention_mask")
            if attention is not None:
                attention = attention.to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    input_ids,
                    attention_mask=attention,
                    max_new_tokens=item["max_new_tokens"],
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_ids = output[0][input_ids.shape[1]:].tolist()
            answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            stopping = stop_metadata(generated_ids, model.generation_config.eos_token_id, item["max_new_tokens"])
            record = {
                "id": item["id"],
                "arm": item["arm"],
                "medium": item["medium"],
                "slot": item["slot"],
                "topic": item["topic"],
                "topic_source": item["topic_source"],
                "source_document_id": item["source_document_id"],
                "group_id": item["group_id"],
                "split": item["split"],
                "pilot_id": item.get("pilot_id"),
                "seed": item["seed"],
                "max_new_tokens": item["max_new_tokens"],
                "max_seq_length": MAX_SEQ,
                "prompt_tokens": prompt_tokens,
                "prompt": item["prompt"],
                "answer": answer,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "retrieval": False,
                "adapter_sha256": digest,
                **stopping,
                **score(item, answer, stopping),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                item["id"],
                stopping["stop_reason"],
                record["words"],
                "words",
                f"{record['latency_seconds']}s",
                flush=True,
            )


def summarize() -> None:
    rows = list(read_jsonl(GENERATIONS))
    groups = {}
    for row in rows:
        key = f"{row['arm']}|{row['medium']}"
        groups.setdefault(key, []).append(row)
    report = {"n": len(rows), "groups": {}}
    for key, group in sorted(groups.items()):
        words = sorted(row["words"] for row in group)
        report["groups"][key] = {
            "n": len(group),
            "median_words": words[len(words) // 2],
            "mean_words": round(sum(words) / len(words), 2),
            "min_words": words[0],
            "max_words": words[-1],
            "inside_authentic_iqr": sum(bool(row["inside_authentic_iqr"]) for row in group),
            "eos": sum(row["stop_reason"] == "eos" for row in group),
            "length_cap": sum(row["stop_reason"] == "length" for row in group),
            "early_eos": sum(bool(row["early_eos"]) for row in group),
            "sentence_final": sum(bool(row["sentence_final"]) for row in group),
            "format_gate_pass": sum(bool(row["format_gate"]["pass"]) for row in group),
            "mean_brief_alignment": round(sum(row["brief_alignment"] for row in group) / len(group), 4),
            "mean_format_spec_score": round(sum(row["format_spec_score"]["score"] for row in group) / len(group), 4),
            "thread_marker_outputs": sum(row["thread_post_markers"] >= 3 for row in group),
            "mean_generated_tokens": round(sum(row["generated_tokens_including_stop"] for row in group) / len(group), 2),
            "mean_latency_seconds": round(sum(row["latency_seconds"] for row in group) / len(group), 3),
        }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    items = select_items()
    if len(items) != 36:
        raise SystemExit(f"expected 36 items, selected {len(items)}")
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print("wrote", ITEMS, flush=True)
    generate(items)
    summarize()


if __name__ == "__main__":
    main()
