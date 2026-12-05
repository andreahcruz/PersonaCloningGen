"""Matched architecture screen on the DPO checkpoint. One subject, three mediums.

Arm A was already generated. This run adds guidance, a style example, one
train-only dense excerpt, one LightRAG proposition, and the compact stack.
Nothing is dropped to make the prompt fit. The output budget is whatever
remains under 4096 tokens.
"""
from __future__ import annotations

import json
import random
import time
import urllib.request
from pathlib import Path

import torch
from chromadb import PersistentClient
from chromadb.config import Settings
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import assess
from host_finetune.medium_guidance import assemble
from host_finetune.train_only_index import query_excerpts
from host_finetune.voice_distance import style_distance

EXP = Path(__file__).resolve().parents[1]
ADAPTER = EXP / "raw/dpo/step_0579"
STYLES = json.loads((ROOT / "experiments/EXP-20261201-007-writing-selection/raw/style_examples.json").read_text(encoding="utf-8"))
PROFILES = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
SUBJECT = "founder-led sales"
REQUESTS = [
    {"key": "blog-d", "medium": "blog", "seed": 2986921, "instruction": "Write a blog post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-x", "medium": "x", "seed": 2986931, "instruction": "Write an X post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-li", "medium": "linkedin", "seed": 2986932, "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: founder-led sales"},
]


def embed(text: str) -> list[float]:
    payload = json.dumps({"model": "nomic-embed-text", "input": [text], "options": {"num_gpu": 0}}).encode()
    request = urllib.request.Request("http://127.0.0.1:11434/api/embed", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode())
    return body["embeddings"][0]


def dense_excerpt() -> dict:
    client = PersistentClient(path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("lemkin_train_only")
    hits = query_excerpts(collection, embed(SUBJECT), 8)
    hit = max(hits, key=lambda item: len((item.get("text") or "").split()))
    words = (hit.get("text") or "").split()
    return {
        "id": hit.get("id"),
        "group_id": hit.get("group_id"),
        "distance": hit.get("distance"),
        "medium": hit.get("medium"),
        "text": " ".join(words[:90]),
        "origin": "lemkin_train_only",
    }


def lightrag_note() -> dict:
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            if "founder-led sales" not in line.casefold():
                continue
            row = json.loads(line)
            words = (row.get("text") or "").split()
            if len(words) < 40:
                continue
            return {
                "id": row.get("graph_document_id"),
                "text": " ".join(words[:90]),
                "origin": "lightrag_query_copy",
            }
    raise SystemExit("no lightrag note")


def main() -> None:
    dense = dense_excerpt()
    graph = lightrag_note()
    (EXP / "metrics/architecture_context.json").write_text(json.dumps({"dense": dense, "lightrag": graph}, indent=2), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    profiles = {
        "blog": PROFILES["train_blog_excluding_panel"]["style"],
        "x": PROFILES["train_x"]["style"],
        "linkedin": PROFILES["train_linkedin"]["style"],
    }
    destination = EXP / "raw/architecture_generations.jsonl"
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["arm"], row["key"]))
    arms = ["B", "C", "E", "F", "I"]
    for item in REQUESTS:
        guidance = assemble(item["medium"])
        style = STYLES[item["medium"]]["text"]
        blocks = {
            "B": [("guidance", guidance)],
            "C": [("guidance", guidance), ("style_example", "Style example from a different post. Do not copy it.\n\n" + style)],
            "E": [("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense["text"])],
            "F": [("lightrag", "Graph note from a different source. Use the point, not the wording.\n\n" + graph["text"])],
            "I": [
                ("guidance", guidance),
                ("style_example", "Style example from a different post. Do not copy it.\n\n" + style),
                ("dense", "Train-only retrieved note.\n\n" + dense["text"]),
                ("lightrag", "Graph note.\n\n" + graph["text"]),
            ],
        }
        for arm in arms:
            if (arm, item["key"]) in done:
                continue
            system = "\n\n".join(text for _name, text in blocks[arm])
            messages = [{"role": "system", "content": system}, {"role": "user", "content": item["instruction"]}]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            encoded = {"input_ids": ids.to(model.device)}
            prompt_len = int(encoded["input_ids"].shape[1])
            counts = {}
            for name, text in blocks[arm]:
                counts[name] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            ceiling = LIMIT - prompt_len
            if ceiling < 64:
                record = {"arm": arm, "key": item["key"], "omitted": [], "prompt_tokens": prompt_len, "reason": "prompt_exceeds_limit", "included": list(counts)}
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                continue
            random.seed(item["seed"])
            torch.manual_seed(item["seed"])
            torch.cuda.manual_seed_all(item["seed"])
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9,
                    repetition_penalty=1.15, eos_token_id=list(eos_ids),
                )
            new_tokens = output[0, prompt_len:]
            token_ids = [int(token) for token in new_tokens.tolist()]
            hit = len(token_ids) >= ceiling
            reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
            scored = assess(item["medium"], answer, stop_reason=reason, hit_ceiling=hit)
            distance = style_distance(answer, profiles[item["medium"]])
            record = {
                "adapter": "dpo579", "arm": arm, "key": item["key"], "medium": item["medium"],
                "seed": item["seed"], "included": counts, "omitted": [], "prompt_tokens": prompt_len,
                "output_budget": ceiling, "tokens": len(token_ids), "stop_reason": reason,
                "finished": scored["finished"], "words": scored["words"], "characters": scored["characters"],
                "reason": scored["reason"], "style": None if distance is None else round(distance, 3),
                "dense_id": dense["id"], "lightrag_id": graph["id"],
                "answer": answer, "seconds": round(time.perf_counter() - started, 3),
            }
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({key: record[key] for key in ("arm", "key", "finished", "words", "characters", "style", "reason", "prompt_tokens", "output_budget")}), flush=True)
    model.unload()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
