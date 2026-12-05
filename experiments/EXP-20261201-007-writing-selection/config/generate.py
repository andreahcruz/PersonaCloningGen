"""Complete-blog and architecture drafts. Does not promote an adapter."""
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
sys.path.insert(0, str(ROOT))
from host_finetune.medium_guidance import assemble

EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
HASHES = {
    "pass2": "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    "joint-60": "c70d13d8ac5083dd37630da90dd511e647a63b28c0b4d0d037db244be9952433",
    "joint-120": "8a5b02ccbba5a537e8d8c7259361ae4db380835c82989fe0fffeced8f1141b64",
    "joint-180": "1cb22bccd5956c4fa87a15c0968025965b2b4b9fce5954ec0e0ce345005e6c02",
}
PATHS = {
    "pass2": PASS2,
    "joint-60": PRIOR / "raw/joint/step_0060",
    "joint-120": PRIOR / "raw/joint/step_0120",
    "joint-180": PRIOR / "raw/joint/step_0180",
}
LIMIT = 4096
EOS = {128009, 128001}


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def require_hashes() -> None:
    import hashlib
    text = (PRIOR / "raw/joint.jsonl").read_text(encoding="utf-8").replace("\r\n", "\n")
    dataset = hashlib.sha256(text.encode()).hexdigest()
    if dataset != "6cce97641c6808c1f6ebe7356e713ce607b59479d67adf369aea12e937cdc294":
        raise SystemExit(f"joint dataset hash mismatch: {dataset}")
    for name, path in PATHS.items():
        found = dir_hash(path)
        if found != HASHES[name]:
            raise SystemExit(f"{name} hash mismatch: {found}")


def check_titles() -> None:
    frozen = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
    titles = set()
    with frozen.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                titles.add(" ".join(json.loads(line)["title"].casefold().split()))
    panel = json.loads((EXP / "config/panel.json").read_text(encoding="utf-8"))
    hits = []
    for bucket in ("blogs", "architecture"):
        for item in panel[bucket]:
            topic = item["instruction"].split("about:", 1)[-1]
            topic = " ".join(topic.casefold().split())
            if topic in titles:
                hits.append(item["key"])
    if hits:
        raise SystemExit(f"prompt collides with a frozen title: {hits}")


def style_examples() -> dict:
    pools: dict[str, list[dict]] = {"blog": [], "x": [], "linkedin": []}
    for line in (PRIOR / "raw/joint.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        medium = row.get("medium")
        if row.get("kind") != "persona" or medium not in pools or len(pools[medium]) >= 40:
            continue
        text = " ".join((row.get("output") or "").split()[:70])
        if len(text.split()) < 12:
            continue
        pools[medium].append({"source_document_id": row.get("source_document_id"), "group_id": row.get("group_id"), "text": text})
    chosen = {}
    for medium, rows in pools.items():
        if not rows:
            raise SystemExit(f"no style example for {medium}")
        chosen[medium] = rows[7 % len(rows)]
        chosen[medium]["origin"] = "train persona row, medium matched, not embedding-ranked"
    return chosen


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def messages_for(item: dict, arm: str, styles: dict) -> tuple[list[dict], list[str], list[str]]:
    user = item["instruction"]
    included = ["instruction"]
    omitted = ["dense", "lightrag", "user_facts"]
    if arm == "A":
        omitted = ["guidance", *omitted, "style_example"]
        return [{"role": "user", "content": user}], included, omitted
    system = assemble(item["medium"])
    included.append("guidance")
    if arm == "C":
        example = styles[item["medium"]]
        system += "\n\nOptional style example from a different post. Do not copy its sentences or its subject.\n\nExample:\n" + example["text"]
        included.append("style_example")
    else:
        omitted = ["style_example", *omitted]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], included, omitted


def generate(model, tokenizer, messages: list[dict], seed: int, direct: bool) -> dict:
    if direct:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        encoded = {"input_ids": ids.to(model.device)}
    else:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = int(encoded["input_ids"].shape[1])
    ceiling = LIMIT - prompt_len
    if ceiling < 64:
        raise SystemExit(f"prompt uses {prompt_len} tokens")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, eos_token_id=[tokenizer.eos_token_id, 128009, 128001],
        )
    new_tokens = output[0, prompt_len:]
    token_ids = [int(token) for token in new_tokens.tolist()]
    hit = len(token_ids) >= ceiling
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    if hit:
        reason = "ceiling"
    elif token_ids and token_ids[-1] in eos_ids:
        reason = "eos"
    else:
        reason = "other"
    return {
        "answer": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "tokens": len(token_ids),
        "prompt_tokens": prompt_len,
        "ceiling": ceiling,
        "seconds": round(time.perf_counter() - started, 3),
        "hit_ceiling": hit,
        "stop_reason": reason,
        "prompt_prefix": encoded["input_ids"][0, :4].tolist(),
    }


def seen(path: Path) -> set[tuple]:
    found = set()
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            found.add((row.get("adapter"), row.get("key"), row.get("arm")))
    return found


def jobs(include_architecture: bool) -> list[dict]:
    panel = json.loads((EXP / "config/panel.json").read_text(encoding="utf-8"))
    planned = []
    adapter_order = ["pass2", "joint-120", "joint-60", "joint-180"]
    for adapter in adapter_order:
        for item in panel["blogs"]:
            if adapter in item["adapters"]:
                planned.append({**item, "medium": "blog", "arm": "A", "adapter": adapter})
        if include_architecture and adapter in {"pass2", "joint-120"}:
            for item in panel["architecture"]:
                for arm in item["arms"]:
                    planned.append({**item, "arm": arm, "adapter": adapter, "panel": "architecture"})
    return planned


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "blogs"
    require_hashes()
    check_titles()
    styles = style_examples()
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/style_examples.json").write_text(json.dumps(styles, indent=2), encoding="utf-8")
    destination = EXP / "raw/generations.jsonl"
    done = seen(destination)
    planned = jobs(command == "all")
    pending = [item for item in planned if (item["adapter"], item["key"], item["arm"]) not in done]
    print(json.dumps({"command": command, "pending": len(pending), "done": len(done)}), flush=True)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    if tokenizer.eos_token_id is not None:
        EOS.add(int(tokenizer.eos_token_id))
    base = load_base()
    current = None
    model = base
    for item in pending:
        if item["adapter"] != current:
            if current is not None:
                base = model.unload()
                torch.cuda.empty_cache()
            model = PeftModel.from_pretrained(base, str(PATHS[item["adapter"]]))
            model.eval()
            current = item["adapter"]
        messages, included, omitted = messages_for(item, item["arm"], styles)
        direct = item["adapter"] != "pass2"
        row = generate(model, tokenizer, messages, item["seed"], direct)
        record = {
            "adapter": item["adapter"], "key": item["key"], "arm": item["arm"], "medium": item["medium"],
            "panel": item["panel"], "direct": direct, "seed": item["seed"], "instruction": item["instruction"],
            "included": included, "omitted": omitted, **row,
        }
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({
            "adapter": item["adapter"], "key": item["key"], "arm": item["arm"],
            "tokens": row["tokens"], "stop": row["stop_reason"], "seconds": row["seconds"],
        }), flush=True)
    if current is not None:
        model.unload()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
