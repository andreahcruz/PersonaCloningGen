"""Architecture screen on one adapter.

PersonaRAG is the implemented query rewrite and vocabulary rerank. It is
applied to the train-only index. The shipped helper targets collection
lemkin_persona, which is not queried here, so reserved families are not
retrieved. PersonaRAG changes which excerpt is selected. It is not stacked
as a second copy of the dense block.
"""
from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import torch
from chromadb import PersistentClient
from chromadb.config import Settings
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import EVALUATOR_VERSION, assess
from host_finetune.medium_guidance import assemble
from host_finetune.train_only_index import ollama_embed_body, query_excerpts
from host_finetune.voice_distance import style_distance
from persona_pipeline.jobs.persona_rag import load_persona_profile, persona_alignment_score, rewrite_query

EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
STYLES = json.loads((ROOT / "experiments/EXP-20261201-007-writing-selection/raw/style_examples.json").read_text(encoding="utf-8"))
PROFILES = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
REQUESTS = [
    {"key": "blog-d", "medium": "blog", "seed": 2986921, "subject": "founder-led sales", "instruction": "Write a blog post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-x", "medium": "x", "seed": 2986931, "subject": "founder-led sales", "instruction": "Write an X post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-li", "medium": "linkedin", "seed": 2986932, "subject": "founder-led sales", "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "blog-r", "medium": "blog", "seed": 2986941, "subject": "customer retention", "instruction": "Write a blog post in the style of Jason Lemkin about: customer retention"},
    {"key": "x-r", "medium": "x", "seed": 2986942, "subject": "customer retention", "instruction": "Write an X post in the style of Jason Lemkin about: customer retention"},
    {"key": "li-r", "medium": "linkedin", "seed": 2986943, "subject": "customer retention", "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: customer retention"},
]


def load_profile() -> tuple[dict, str]:
    try:
        return load_persona_profile(), "persona_pipeline/data/persona_profile_lemkin.json"
    except FileNotFoundError:
        row = json.loads((ROOT / "data/persona_profile.json").read_text(encoding="utf-8"))
        mapped = {
            "core_topics": row["favorite_themes"]["top_content_words_and_bigrams"][:8],
            "style": {"characteristic_words": row["vocabulary_tendencies"]["top_50_content_words"]},
        }
        return mapped, "data/persona_profile.json; the shipped PersonaRAG path is absent and the fields were mapped onto core_topics and characteristic_words"


def frozen_groups() -> set[str]:
    found = set()
    with FROZEN.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                found.add(str(row["group_id"]))
    return found


def embed(text: str) -> list[float]:
    payload = ollama_embed_body([text], "nomic-embed-text", cpu=True)
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode())
    return body["embeddings"][0]


def usable(hits: list[dict], blocked: set[str]) -> dict | None:
    allowed = [hit for hit in hits if str(hit.get("group_id") or "") not in blocked and len((hit.get("text") or "").split()) >= 40]
    pool = allowed or [hit for hit in hits if str(hit.get("group_id") or "") not in blocked]
    if not pool:
        return None
    hit = max(pool, key=lambda item: len((item.get("text") or "").split()))
    words = (hit.get("text") or "").split()
    return {**hit, "text": " ".join(words[:90])}


def lightrag_note(subject: str) -> dict | None:
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            if subject.casefold() not in line.casefold():
                continue
            row = json.loads(line)
            words = (row.get("text") or "").split()
            if len(words) < 40:
                continue
            return {"id": row.get("graph_document_id"), "text": " ".join(words[:90]), "origin": "lightrag_query_copy"}
    return None


def main() -> None:
    name = sys.argv[1]
    adapter = Path(sys.argv[2])
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["A", "B", "C", "D", "E", "F", "I"]
    blocked = frozen_groups()
    client = PersistentClient(path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("lemkin_train_only")
    profile, profile_source = load_profile()
    context = {}
    for subject in ("founder-led sales", "customer retention"):
        plain_hits = query_excerpts(collection, embed(subject), 8)
        rewritten = rewrite_query(subject, profile)
        persona_hits = query_excerpts(collection, embed(rewritten), 8)
        words = profile.get("style", {}).get("characteristic_words", [])
        ranked = sorted(persona_hits, key=lambda hit: persona_alignment_score(hit.get("text") or "", words), reverse=True)
        context[subject] = {
            "dense": usable(plain_hits, blocked),
            "personarag": usable(ranked, blocked),
            "lightrag": lightrag_note(subject),
            "rewritten_query": rewritten,
        }
    (EXP / "metrics/architecture_context.json").write_text(
        json.dumps({"profile_source": profile_source, "subjects": context}, indent=2),
        encoding="utf-8",
    )
    destination = EXP / "raw/architecture_generations.jsonl"
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row.get("adapter"), row.get("arm"), row.get("key")))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    profiles = {"blog": PROFILES["train_blog_excluding_panel"]["style"], "x": PROFILES["train_x"]["style"], "linkedin": PROFILES["train_linkedin"]["style"]}
    for item in REQUESTS:
        subject = item["subject"]
        bundle = context[subject]
        guidance = assemble(item["medium"])
        style = STYLES[item["medium"]]["text"]
        dense = (bundle.get("dense") or {}).get("text")
        persona = (bundle.get("personarag") or {}).get("text")
        graph = (bundle.get("lightrag") or {}).get("text")
        blocks = {
            "A": [],
            "B": [("guidance", guidance)],
            "C": [("style_example", "Style example from a different post. Do not copy it.\n\n" + style)],
            "D": [("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense)] if dense else [],
            "E": [("lightrag", "Graph note from a different source. Use the point, not the wording.\n\n" + graph)] if graph else [],
            "F": [("personarag", "Train-only note selected by query rewrite and vocabulary reranking.\n\n" + persona)] if persona else [],
            "I": [],
        }
        full = []
        if guidance:
            full.append(("guidance", guidance))
        full.append(("style_example", "Style example from a different post. Do not copy it.\n\n" + style))
        if dense:
            full.append(("dense", "Train-only retrieved note.\n\n" + dense))
        if graph:
            full.append(("lightrag", "Graph note.\n\n" + graph))
        blocks["I"] = full
        for arm in arms:
            if (name, arm, item["key"]) in done:
                continue
            omitted = []
            if arm == "D" and not dense:
                omitted.append("dense")
            if arm == "E" and not graph:
                omitted.append("lightrag")
            if arm == "F" and not persona:
                omitted.append("personarag")
            if arm == "I" and not graph:
                omitted.append("lightrag")
            if arm == "I" and not dense:
                omitted.append("dense")
            pieces = blocks[arm]
            if not pieces and arm != "A":
                record = {"adapter": name, "arm": arm, "key": item["key"], "omitted": omitted, "reason": "component_unavailable"}
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                continue
            messages = []
            if pieces:
                messages.append({"role": "system", "content": "\n\n".join(text for _label, text in pieces)})
            messages.append({"role": "user", "content": item["instruction"]})
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            encoded = {"input_ids": ids.to(model.device)}
            prompt_len = int(encoded["input_ids"].shape[1])
            counts = {label: len(tokenizer(text, add_special_tokens=False)["input_ids"]) for label, text in pieces}
            ceiling = LIMIT - prompt_len
            if ceiling < 64:
                record = {"adapter": name, "arm": arm, "key": item["key"], "prompt_tokens": prompt_len, "reason": "prompt_exceeds_limit", "included": counts, "omitted": omitted}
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
                "adapter": name, "arm": arm, "key": item["key"], "medium": item["medium"], "seed": item["seed"],
                "subject": subject, "included": counts, "omitted": omitted, "prompt_tokens": prompt_len,
                "output_budget": ceiling, "tokens": len(token_ids), "stop_reason": reason, "hit_ceiling": hit,
                "finished": scored["finished"], "words": scored["words"], "characters": scored["characters"],
                "reason": scored["reason"], "style": None if distance is None else round(distance, 3),
                "answer": answer, "seconds": round(time.perf_counter() - started, 3),
                "evaluator": EVALUATOR_VERSION,
                "dense_id": (bundle.get("dense") or {}).get("id"),
                "personarag_id": (bundle.get("personarag") or {}).get("id"),
                "lightrag_id": (bundle.get("lightrag") or {}).get("id"),
            }
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({key: record[key] for key in ("arm", "key", "finished", "words", "characters", "style", "reason", "prompt_tokens", "omitted")}), flush=True)
    model.unload()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
