"""Verified-context diagnostic. Fixed weights, direct template, matched seeds. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
PASS2 = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"

REQUESTS = [
    {"name": "pass2", "adapter": "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter", "key": "s-founder-blog", "medium": "blog", "seed": 2987101, "subject": "founder", "instruction": "Write a blog post in the style of Jason Lemkin about: how long a founder should keep selling before hiring a VP of Sales"},
    {"name": "dpo735", "adapter": "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735", "key": "s-founder-x", "medium": "x", "seed": 2987102, "subject": "founder", "instruction": "Write an X post in the style of Jason Lemkin about: how long a founder should keep selling before hiring a VP of Sales"},
    {"name": "dpo735", "adapter": "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735", "key": "s-founder-linkedin", "medium": "linkedin", "seed": 2987103, "subject": "founder", "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: how long a founder should keep selling before hiring a VP of Sales"},
    {"name": "pass2", "adapter": "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter", "key": "s-retention-blog", "medium": "blog", "seed": 2987104, "subject": "retention", "instruction": "Write a blog post in the style of Jason Lemkin about: keeping customers after the first renewal"},
    {"name": "dpo735", "adapter": "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735", "key": "s-retention-x", "medium": "x", "seed": 2987105, "subject": "retention", "instruction": "Write an X post in the style of Jason Lemkin about: keeping customers after the first renewal"},
    {"name": "dpo735", "adapter": "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735", "key": "s-retention-linkedin", "medium": "linkedin", "seed": 2987106, "subject": "retention", "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: keeping customers after the first renewal"},
]

SLICES = {
    "founder": {
        "C": {"blog": {"id": "gd_2c957f14a38fcd59365f4dce", "start": "You really can and should try to hire your VP of Marketing", "words": 36, "role": "blog prose on a neighboring hiring question"}, "x": {"id": "gd_e74d8ab024a7867ced071a73", "start": "Customers / Features / Prospects", "words": 32, "role": "complete X post, scaling ladder, not the duration answer"}, "linkedin": {"id": "gd_2071687707b6854abd28f69a", "start": "A top piece of advice", "words": 40, "role": "LinkedIn note on later sales efficiency, not the duration answer"}},
        "D": {"id": "gd_13748852582b62cb8d40e795", "start": "any but the very, very best first VPs of Sales fail", "words": 24, "role": "one documented perspective, not an outline"},
        "E": {"id": "gd_35814a36a9b1f3b837986159", "start": "recruiting great reps and making them successful", "words": 40, "role": "evidence about the VP job, not the founder's timeline"},
        "F": {"id": "gd_0011ae744ca49f3de80ffa70", "start": "the majority of first VP Sales fail", "words": 22, "role": "graph proposition about hire failure, not the duration answer"},
    },
    "retention": {
        "C": {"blog": {"id": "gd_1533cc903c2153ac92a1a879", "start": "Having high net revenue", "words": 28, "role": "blog prose on retention, not a renewal plan"}, "x": {"id": "gd_1bf7fe347a0c9dc13f54563a", "start": "If you are approaching", "words": 28, "role": "complete X post on high churn"}, "linkedin": {"id": "gd_1527f012ea2c6c867f226869", "start": "A lot of CS teams", "words": 40, "role": "LinkedIn note on the post-sale gap"}},
        "D": {"id": "gd_1533cc903c2153ac92a1a879", "start": "High NRR can mask logo churn", "words": 22, "role": "one documented perspective, not a renewal plan"},
        "E": {"id": "gd_1533cc903c2153ac92a1a879", "start": "Losing a few", "words": 36, "role": "evidence that dollar retention can hide lost customers"},
    },
}
PREFIX = {
    "C": "Style example from a different post. Do not copy it.",
    "D": "Documented author perspective from a different post. Use the point. Do not copy the wording, and do not treat it as the whole answer.",
    "E": "Relevant passage from a different post. Use it as evidence, not as wording to copy.",
    "F": "One proposition from a train-owned graph note. Use the point, not the wording.",
}


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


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


def load_catalog() -> dict:
    rows = {}
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row.get("graph_document_id")] = row
    return rows


def take_slice(row: dict, spec: dict, blocked: set[str]) -> str:
    group = str(row.get("group_id") or "")
    if group in blocked or row.get("split") != "train":
        raise SystemExit(f"source not eligible: {row.get('graph_document_id')}")
    text = " ".join((row.get("text") or "").split())
    start = spec["start"]
    position = text.find(start)
    if position < 0:
        raise SystemExit(f"slice not found in {row.get('graph_document_id')}: {start}")
    return " ".join(text[position:].split()[: int(spec["words"])])


def spec_for(subject: str, medium: str, arm: str) -> dict | None:
    block = SLICES[subject].get(arm)
    if block is None:
        return None
    if arm == "C":
        return block[medium]
    return block


def main() -> None:
    blocked = frozen_groups()
    catalog = load_catalog()
    destination = EXP / "raw/verified_generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["name"], row["key"], row["arm"]))
    prepared = []
    for request in REQUESTS:
        arms = {}
        for arm in ("C", "D", "E", "F"):
            spec = spec_for(request["subject"], request["medium"], arm)
            if spec is None:
                continue
            source = catalog[spec["id"]]
            excerpt = take_slice(source, spec, blocked)
            arms[arm] = (spec, source, excerpt)
        if not arms:
            continue
        prepared.append((request, arms))
    pending = [(request, arms) for request, arms in prepared if any((request["name"], request["key"], arm) not in done for arm in arms)]
    print(json.dumps({"requests": len(pending), "new_arms": sum(1 for request, arms in pending for arm in arms if (request["name"], request["key"], arm) not in done)}), flush=True)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    )
    eos_ids = [token for token in (EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())) if token is not None]
    loaded = None
    model = None
    for request, arms in pending:
        if loaded != request["name"]:
            if model is not None:
                base = model.unload()
                torch.cuda.empty_cache()
            adapter = ROOT / request["adapter"]
            digest = dir_hash(adapter)
            if request["name"] == "pass2" and digest != PASS2:
                raise SystemExit("pass 2 hash changed")
            model = PeftModel.from_pretrained(base, str(adapter))
            model.eval()
            loaded = request["name"]
            print(json.dumps({"loaded": request["name"], "hash": digest}), flush=True)
        rendered = {}
        for arm, (spec, source, excerpt) in arms.items():
            if (request["name"], request["key"], arm) in done:
                continue
            system = PREFIX[arm] + "\n\n" + excerpt
            messages = [{"role": "system", "content": system}, {"role": "user", "content": request["instruction"]}]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            rendered[arm] = (ids, spec, source, excerpt)
        if not rendered:
            continue
        longest = max(int(ids.shape[1]) for ids, *_rest in rendered.values())
        shared = LIMIT - longest
        for arm, (ids, spec, source, excerpt) in rendered.items():
            prompt_len = int(ids.shape[1])
            if shared < 64 or prompt_len + shared > LIMIT:
                record = {"name": request["name"], "key": request["key"], "arm": arm, "reason": "prompt_exceeds_shared_budget", "prompt_tokens": prompt_len}
            else:
                random.seed(int(request["seed"]))
                torch.manual_seed(int(request["seed"]))
                torch.cuda.manual_seed_all(int(request["seed"]))
                started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(input_ids=ids.to(model.device), max_new_tokens=shared, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15, eos_token_id=eos_ids)
                token_ids = [int(token) for token in output[0, prompt_len:].tolist()]
                hit = len(token_ids) >= shared
                reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
                record = {
                    "name": request["name"], "arm": arm, "key": request["key"], "medium": request["medium"], "seed": request["seed"],
                    "subject": request["subject"], "instruction": request["instruction"], "template": "direct",
                    "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "prompt_tokens": prompt_len,
                    "output_budget": shared, "tokens": len(token_ids), "stop_reason": reason, "hit_ceiling": hit,
                    "answer": tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True),
                    "seconds": round(time.perf_counter() - started, 3), "source_id": spec["id"],
                    "source_medium": source.get("medium"), "source_group": source.get("group_id"), "source_role": spec["role"],
                    "excerpt": excerpt, "curated": True, "automatic_retrieval": False,
                }
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({"name": request["name"], "arm": arm, "key": request["key"], "prompt": record.get("prompt_tokens"), "stop": record.get("stop_reason"), "tokens": record.get("tokens")}), flush=True)


if __name__ == "__main__":
    main()
