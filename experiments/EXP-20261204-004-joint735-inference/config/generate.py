"""Generate with the frozen Joint735 adapter.

Rounds resume from the jsonl already written. The adapter directory is
read and hashed. Nothing is written back into it.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ADAPTER,
    EOS_IDS,
    EXP,
    EXPECTED_DIR_HASH,
    PAD_ID,
    ROOT,
    SEED,
    TOTAL_LIMIT,
    append_jsonl,
    directory_hash,
    matrix,
    record_runtime,
)


def stop_ollama() -> None:
    for name in ("llama3.1:latest", "llama3.1", "nomic-embed-text:latest"):
        subprocess.run(["ollama", "stop", name], check=False, capture_output=True)


def load_model():
    found = directory_hash(ADAPTER)
    if found != EXPECTED_DIR_HASH:
        raise SystemExit(f"refusing to generate; adapter hash is {found}")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    tokenizer = AutoTokenizer.from_pretrained(
        "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        revision="f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
    )
    model = AutoModelForCausalLM.from_pretrained(
        "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        revision="f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    print(json.dumps({
        "loaded": EXPECTED_DIR_HASH[:16],
        "gpu_mib": round(torch.cuda.memory_allocated() / 1048576, 1),
    }), flush=True)
    return model, tokenizer


def generation_config() -> dict:
    path = EXP / "metrics/generation_config.json"
    if not path.is_file():
        raise SystemExit("missing metrics/generation_config.json; run prepare.py render")
    return json.loads(path.read_text(encoding="utf-8"))


def done_keys(path: Path) -> set[tuple]:
    found = set()
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("outcome") != "error":
            found.add((row.get("config_id"), row.get("prompt_id")))
    return found


def generate_one(model, tokenizer, messages: list[dict], cap: int, seed: int) -> dict:
    import torch
    from transformers import set_seed

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    prompt_tokens = int(encoded["input_ids"].shape[1])
    new_budget = min(cap, TOTAL_LIMIT - prompt_tokens)
    if new_budget < 32:
        return {
            "outcome": "error",
            "error": f"prompt uses {prompt_tokens} tokens and leaves under 32",
            "prompt_tokens": prompt_tokens,
            "new_tokens": 0,
            "text": "",
            "seconds": 0,
        }
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=new_budget,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=PAD_ID,
            eos_token_id=EOS_IDS,
        )
    elapsed = time.perf_counter() - started
    new_ids = output[0, prompt_tokens:].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    stop = new_ids[-1] if new_ids else None
    if not text:
        outcome = "empty"
    elif stop in set(EOS_IDS):
        outcome = "eos"
    else:
        outcome = "token_cap"
    return {
        "outcome": outcome,
        "text": text,
        "prompt_tokens": prompt_tokens,
        "new_tokens": len(new_ids),
        "max_new_tokens": new_budget,
        "stop_token_id": stop,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / elapsed, 3) if elapsed else None,
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "seed": seed,
    }


def jobs(stage: str) -> list[dict]:
    prompts = [json.loads(line) for line in (EXP / "raw/prompt_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if stage == "calibrate":
        selected = []
        for medium in ("x", "linkedin", "blog"):
            rows = [row for row in prompts if row["medium"] == medium and row["panel"] == "calibration"]
            if not rows:
                raise SystemExit(f"no calibration prompt for {medium}")
            selected.append(rows[0])
        configs = [{"id": "H00", "historical_user_only": True}]
        configs.extend(row for row in matrix() if row["id"] in {"C00", "C04", "C05", "C13"})
        work = []
        for config in configs:
            for prompt in selected:
                if config.get("historical_user_only") or prompt["medium"] in config["mediums"]:
                    work.append((config, prompt))
        return work
    panel = {"round1": "round1", "round2": "round2", "round3": "round3"}[stage]
    retained = None
    if stage in {"round2", "round3"}:
        path = EXP / "config" / f"retained_{stage}.json"
        if not path.is_file():
            raise SystemExit(f"missing {path.name}")
        retained = json.loads(path.read_text(encoding="utf-8"))
    work = []
    for config in matrix():
        for prompt in prompts:
            if prompt["panel"] != panel or prompt["medium"] not in config["mediums"]:
                continue
            if retained is not None and config["id"] not in retained.get(prompt["medium"], []):
                continue
            work.append((config, prompt))
    order = {"x": 0, "linkedin": 1, "blog": 2}
    work.sort(key=lambda item: (order[item[1]["medium"]], item[0]["id"]))
    return work


_RENDERED: dict[str, dict] = {}


def messages_for(config: dict, prompt: dict) -> list[dict]:
    if config.get("historical_user_only"):
        return [{"role": "user", "content": prompt["request"]}]
    cached = _RENDERED.get(config["id"])
    if cached is None:
        rendered = json.loads((EXP / "raw/rendered" / f"{config['id']}.json").read_text(encoding="utf-8"))
        cached = {row["id"]: row["messages"] for row in rendered}
        _RENDERED[config["id"]] = cached
    return cached[prompt["id"]]


def run_counterfactual() -> None:
    """Planted facts in the user instruction, plus the finalist context recipe.

    Dense evidence is cached before Ollama is stopped. Finalists that do not
    use retrieval do not receive that evidence.
    """
    from common import render_messages
    from counterfactual import ensure_context, prompts as cf_prompts

    context = ensure_context()
    config = generation_config()
    prompt_rows = cf_prompts()
    retained = json.loads((EXP / "config/retained_round3.json").read_text(encoding="utf-8"))
    configs = {row["id"]: row for row in matrix()}
    work = []
    for medium in ("x", "linkedin", "blog"):
        for config_id in retained.get(medium, []):
            config_row = configs[config_id]
            for prompt in prompt_rows:
                if prompt["medium"] == medium and medium in config_row["mediums"]:
                    work.append((config_row, prompt))
    stop_ollama()
    out = EXP / "raw/generations_counterfactual.jsonl"
    finished = done_keys(out)
    pending = [(config_row, prompt) for config_row, prompt in work if (config_row["id"], prompt["id"]) not in finished]
    print(json.dumps({"stage": "counterfactual", "pending": len(pending), "already": len(finished)}), flush=True)
    if not pending:
        return
    started = time.perf_counter()
    model, tokenizer = load_model()
    caps = config["max_new_tokens"]
    profile = context["profile_text"]
    for index, (config_row, prompt) in enumerate(pending, start=1):
        slot = context["prompts"][prompt["id"]]
        evidence = (slot.get("dense") or {}).get("hits") or []
        style = slot.get("style")
        try:
            messages, sections = render_messages(prompt, config_row, profile, evidence, [], style)
            record = generate_one(model, tokenizer, messages, caps[prompt["medium"]], SEED)
        except Exception as exc:
            record = {"outcome": "error", "error": str(exc)[:500], "text": "", "new_tokens": 0, "seconds": 0}
            sections = {}
        record.update({
            "config_id": config_row["id"],
            "prompt_id": prompt["id"],
            "medium": prompt["medium"],
            "panel": "counterfactual",
            "stage": "counterfactual",
            "checkpoint_hash": EXPECTED_DIR_HASH,
            "category": "fact",
            "request": prompt["request"],
            "sections": sections,
            "fact_id": prompt["fact_id"],
            "level": prompt["level"],
            "supplied": prompt["supplied"],
            "retrieval": config_row["retrieval"],
            "retrieval_unsupported": (slot.get("dense") or {}).get("unsupported") if config_row["retrieval"] == "dense" else None,
            "evidence_ids": [item.get("source_id") for item in evidence] if config_row["retrieval"] == "dense" else [],
        })
        append_jsonl(out, record)
        print(json.dumps({
            "n": index,
            "of": len(pending),
            "config": config_row["id"],
            "prompt": prompt["id"],
            "medium": prompt["medium"],
            "outcome": record["outcome"],
            "new_tokens": record.get("new_tokens"),
            "seconds": record.get("seconds"),
        }), flush=True)
    record_runtime("generate_counterfactual", time.perf_counter() - started, generations=len(pending))


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "round1"
    if stage == "counterfactual":
        run_counterfactual()
        return
    config = generation_config()
    if stage != "calibrate" and not config.get("locked"):
        raise SystemExit("generation_config.json is not locked; review calibration before this round")
    stop_ollama()
    pending = jobs(stage)
    out = EXP / "raw" / f"generations_{stage}.jsonl"
    finished = done_keys(out)
    pending = [(config_row, prompt) for config_row, prompt in pending if (config_row["id"], prompt["id"]) not in finished]
    print(json.dumps({"stage": stage, "pending": len(pending), "already": len(finished)}), flush=True)
    if not pending:
        return
    started = time.perf_counter()
    model, tokenizer = load_model()
    caps = config["max_new_tokens"]
    for index, (config_row, prompt) in enumerate(pending, start=1):
        try:
            record = generate_one(model, tokenizer, messages_for(config_row, prompt), caps[prompt["medium"]], SEED)
        except Exception as exc:
            record = {"outcome": "error", "error": str(exc)[:500], "text": "", "new_tokens": 0, "seconds": 0}
        record.update({
            "config_id": config_row["id"],
            "prompt_id": prompt["id"],
            "medium": prompt["medium"],
            "panel": prompt["panel"] if stage != "calibrate" else "calibration",
            "stage": stage,
            "checkpoint_hash": EXPECTED_DIR_HASH,
            "category": prompt.get("category"),
            "request": prompt["request"],
        })
        append_jsonl(out, record)
        print(json.dumps({
            "n": index,
            "of": len(pending),
            "config": config_row["id"],
            "prompt": prompt["id"],
            "medium": prompt["medium"],
            "outcome": record["outcome"],
            "new_tokens": record.get("new_tokens"),
            "seconds": record.get("seconds"),
            "prompt_tokens": record.get("prompt_tokens"),
            "peak_gpu_mib": record.get("peak_gpu_mib"),
        }), flush=True)
    record_runtime(f"generate_{stage}", time.perf_counter() - started, generations=len(pending))


if __name__ == "__main__":
    main()
