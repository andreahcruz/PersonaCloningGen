"""Architecture generations for named adapters and arms.

Arm A is not regenerated when the same direct-template settings already exist
in raw/generations.jsonl. The output ceiling is shared across arms for a
request so a longer prompt does not silently lose completion room.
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
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.medium_guidance import assemble
from host_finetune.train_only_index import ollama_embed_body, query_excerpts
from persona_pipeline.jobs.persona_rag import persona_alignment_score, rewrite_query

PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
STYLES = json.loads((ROOT / "experiments/EXP-20261201-007-writing-selection/raw/style_examples.json").read_text(encoding="utf-8"))
PROFILE = json.loads((EXP / "config/persona_profile_mapped.json").read_text(encoding="utf-8"))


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


def cached_arm_a(item: dict, name: str) -> dict | None:
    path = EXP / "raw/generations.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("name") == name and row.get("template") == "direct"
            and row.get("instruction") == item["instruction"] and int(row.get("seed")) == int(item["seed"])
            and float(row.get("temperature")) == 0.7 and float(row.get("top_p")) == 0.9
            and float(row.get("repetition_penalty")) == 1.15 and not row.get("ceiling")
        ):
            return row
    return None


def main() -> None:
    names = sys.argv[1].split(",")
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["B", "D", "I"]
    candidates = {row["name"]: row for row in json.loads((EXP / "config/candidates.json").read_text(encoding="utf-8"))}
    requests_path = EXP / "config/architecture_requests.json"
    if len(sys.argv) > 3:
        requests_path = Path(sys.argv[3])
        if not requests_path.is_absolute():
            requests_path = (Path.cwd() / requests_path).resolve()
    requests = json.loads(requests_path.read_text(encoding="utf-8"))
    if len(sys.argv) > 4:
        requests = [item for item in requests if item["medium"] == sys.argv[4]]
    blocked = frozen_groups()
    client = PersistentClient(path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("lemkin_train_only")
    context = {}
    queries = {}
    for item in requests:
        queries[item["subject"]] = item.get("retrieval_query") or item["subject"]
    for subject, item_query in queries.items():
        plain = query_excerpts(collection, embed(item_query), 8)
        rewritten = rewrite_query(item_query, PROFILE)
        persona_hits = query_excerpts(collection, embed(rewritten), 8)
        words = PROFILE.get("style", {}).get("characteristic_words", [])
        ranked = sorted(persona_hits, key=lambda hit: persona_alignment_score(hit.get("text") or "", words), reverse=True)
        context[subject] = {
            "dense": usable(plain, blocked),
            "personarag": usable(ranked, blocked),
            "lightrag": lightrag_note(item_query),
            "rewritten_query": rewritten,
            "retrieval_query": item_query,
            "same_dense_and_persona_text": (usable(plain, blocked) or {}).get("text") == (usable(ranked, blocked) or {}).get("text"),
        }
    context_path = EXP / "metrics/architecture_context.json"
    existing = {}
    if context_path.is_file():
        existing = json.loads(context_path.read_text(encoding="utf-8")).get("subjects") or {}
    compact = {
        key: {name: ({"id": value.get("id"), "origin": value.get("origin"), "words": len((value.get("text") or "").split())} if isinstance(value, dict) else value) for name, value in bundle.items()}
        for key, bundle in context.items()
    }
    existing.update(compact)
    context_path.write_text(json.dumps({
        "profile": "config/persona_profile_mapped.json",
        "requests": str(requests_path),
        "subjects": existing,
    }, indent=2), encoding="utf-8")
    destination = EXP / "raw/architecture_generations.jsonl"
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row.get("adapter"), row.get("arm"), row.get("key")))
    for name in names:
        for item in requests:
            if ("A" in arms) and (name, "A", item["key"]) not in done:
                cached = cached_arm_a(item, name)
                if cached is not None:
                    record = {
                        "adapter": name, "arm": "A", "key": item["key"], "medium": item["medium"], "seed": item["seed"],
                        "subject": item["subject"], "reused_from": "raw/generations.jsonl", "answer": cached["answer"],
                        "prompt_tokens": cached["prompt_tokens"], "output_budget": cached["output_budget"],
                        "tokens": cached["tokens"], "stop_reason": cached["stop_reason"], "hit_ceiling": cached["hit_ceiling"],
                        "included": {}, "omitted": [], "instruction": item["instruction"],
                    }
                    with destination.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done.add((name, "A", item["key"]))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    eos_ids = [token for token in (EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())) if token is not None]
    for name in names:
        adapter = ROOT / candidates[name]["path"]
        model = PeftModel.from_pretrained(base, str(adapter))
        model.eval()
        for item in requests:
            bundle = context[item["subject"]]
            guidance = assemble(item["medium"])
            style = STYLES[item["medium"]]["text"]
            dense = (bundle.get("dense") or {}).get("text")
            persona = (bundle.get("personarag") or {}).get("text")
            graph = (bundle.get("lightrag") or {}).get("text")
            blocks = {
                "A": [],
                "B": [("guidance", guidance)] if guidance else [],
                "C": [("style_example", "Style example from a different post. Do not copy it.\n\n" + style)],
                "D": [("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense)] if dense else [],
                "E": [("lightrag", "Graph note from a different source. Use the point, not the wording.\n\n" + graph)] if graph else [],
                "F": [("personarag", "Train-only note selected by query rewrite and vocabulary reranking. This is not the full PersonaRAG agent loop.\n\n" + persona)] if persona else [],
                "G": [],
                "H": [],
                "I": [],
            }
            profile_dense = []
            if guidance:
                profile_dense.append(("guidance", guidance))
            if dense:
                profile_dense.append(("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense))
            blocks["G"] = profile_dense
            both = []
            if dense:
                both.append(("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense))
            if graph:
                both.append(("lightrag", "Graph note from a different source. Use the point, not the wording.\n\n" + graph))
            blocks["H"] = both
            full = []
            if guidance:
                full.append(("guidance", guidance))
            full.append(("style_example", "Style example from a different post. Do not copy it.\n\n" + style))
            if dense:
                full.append(("dense", "Train-only retrieved note.\n\n" + dense))
            if graph:
                full.append(("lightrag", "Graph note.\n\n" + graph))
            blocks["I"] = full
            rendered = {}
            for arm in arms:
                if arm == "A":
                    continue
                if (name, arm, item["key"]) in done:
                    continue
                omitted = []
                for label, present in (("dense", dense), ("lightrag", graph), ("personarag", persona), ("guidance", guidance)):
                    if arm in {"D", "G", "H", "I"} and label == "dense" and not present:
                        omitted.append("dense")
                    if arm in {"E", "H", "I"} and label == "lightrag" and not present:
                        omitted.append("lightrag")
                    if arm == "F" and label == "personarag" and not present:
                        omitted.append("personarag")
                    if arm in {"B", "G", "I"} and label == "guidance" and not present:
                        omitted.append("guidance")
                pieces = blocks[arm]
                messages = []
                if pieces:
                    messages.append({"role": "system", "content": "\n\n".join(text for _label, text in pieces)})
                messages.append({"role": "user", "content": item["instruction"]})
                encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
                ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
                rendered[arm] = (ids, pieces, omitted)
            if not rendered:
                continue
            longest = max(int(ids.shape[1]) for ids, _pieces, _omitted in rendered.values())
            shared_ceiling = LIMIT - longest
            for arm, (ids, pieces, omitted) in rendered.items():
                prompt_len = int(ids.shape[1])
                counts = {label: len(tokenizer(text, add_special_tokens=False)["input_ids"]) for label, text in pieces}
                if shared_ceiling < 64 or prompt_len + shared_ceiling > LIMIT:
                    record = {"adapter": name, "arm": arm, "key": item["key"], "prompt_tokens": prompt_len, "reason": "prompt_exceeds_shared_budget", "included": counts, "omitted": omitted}
                else:
                    random.seed(int(item["seed"]))
                    torch.manual_seed(int(item["seed"]))
                    torch.cuda.manual_seed_all(int(item["seed"]))
                    started = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(
                            input_ids=ids.to(model.device), max_new_tokens=shared_ceiling, do_sample=True,
                            temperature=0.7, top_p=0.9, repetition_penalty=1.15, eos_token_id=eos_ids,
                        )
                    token_ids = [int(token) for token in output[0, prompt_len:].tolist()]
                    hit = len(token_ids) >= shared_ceiling
                    reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
                    answer = tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)
                    record = {
                        "adapter": name, "arm": arm, "key": item["key"], "medium": item["medium"], "seed": item["seed"],
                        "subject": item["subject"], "instruction": item["instruction"], "included": counts,
                        "omitted": sorted(set(omitted)), "prompt_tokens": prompt_len, "output_budget": shared_ceiling,
                        "shared_output_budget": shared_ceiling, "tokens": len(token_ids), "stop_reason": reason,
                        "hit_ceiling": hit, "answer": answer, "seconds": round(time.perf_counter() - started, 3),
                        "dense_id": (bundle.get("dense") or {}).get("id"),
                        "personarag_id": (bundle.get("personarag") or {}).get("id"),
                        "lightrag_id": (bundle.get("lightrag") or {}).get("id"),
                        "retrieved": {
                            "dense": (bundle.get("dense") or {}).get("text"),
                            "personarag": (bundle.get("personarag") or {}).get("text"),
                            "lightrag": (bundle.get("lightrag") or {}).get("text"),
                        },
                    }
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(json.dumps({"adapter": name, "arm": arm, "key": item["key"], "prompt_tokens": record.get("prompt_tokens"), "stop": record.get("stop_reason"), "omitted": record.get("omitted")}), flush=True)
        base = model.unload()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
