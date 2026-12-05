"""Copy finished title-prompt drafts and generate the three plan-conditioned arms."""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/PAIRED_GENERATIONS.jsonl"
PLANS = EXP / "raw" / "plans.jsonl"
OUT = EXP / "PAIRED_GENERATIONS.jsonl"
WINDOW = 8192
MAX_NEW = 2008
SOURCE = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
TITLE = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/snapshots/title/step-104"
CONTENT = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/snapshots/content/step-104"
HASHES = {
    "checkpoint_250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "title": "0ed10bb6692a03b10d7afc0a22786ad92467fbc3c5c542d5d3c36fb17fe5ac03",
    "content": "ab26f778dc3134166856b8937d75901ca1f2c0939af9feaf4801405212406978",
}
WRAPPER = (
    "Write a blog post in the style of Jason Lemkin that follows this plan and stays on its title.\n\n"
    "Title: {title}\n\nPlan:\n{plan}"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def instruction_for(plan: dict) -> str:
    return WRAPPER.format(title=plan["title"], plan=plan["plan"])


def copy_prior(plans: dict[str, dict]) -> None:
    have = {(row["arm"], row["prompt_id"]) for row in read_jsonl(OUT)}
    rename = {"checkpoint_250": "checkpoint_title", "title": "title_titleprompt", "content": "content_titleprompt"}
    copied = 0
    with OUT.open("a", encoding="utf-8") as handle:
        for row in read_jsonl(PRIOR):
            target = rename.get(row.get("arm"))
            if row.get("stage") != "development" or target is None or (target, row["prompt_id"]) in have:
                continue
            plan = plans.get(row["prompt_id"])
            source_key = {"checkpoint_title": "checkpoint_250", "title_titleprompt": "title", "content_titleprompt": "content"}[target]
            if plan is None or row.get("instruction") != plan["instruction"] or row.get("seed") != plan["seed"]:
                continue
            if row.get("adapter_sha256") != HASHES[source_key]:
                continue
            copied_row = dict(row)
            copied_row["arm"] = target
            copied_row["copied_from"] = "EXP-20261122-005"
            handle.write(json.dumps(copied_row, ensure_ascii=False) + "\n")
            have.add((target, row["prompt_id"]))
            copied += 1
    print("copied", copied, flush=True)


def complete(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} plus {MAX_NEW} exceeds {WINDOW}")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY, pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][prompt_tokens:].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {"answer": text, "prompt_tokens": prompt_tokens, **stop_metadata(new_tokens, model.generation_config.eos_token_id, MAX_NEW)}


def main() -> None:
    import torch
    from unsloth import FastLanguageModel

    for path, key in ((SOURCE, "checkpoint_250"), (TITLE, "title"), (CONTENT, "content")):
        if sha256_file(path / "adapter_model.safetensors") != HASHES[key]:
            raise SystemExit(f"hash changed for {key}")
    plans = {row["prompt_id"]: row for row in read_jsonl(PLANS)}
    if len(plans) != 24:
        raise SystemExit(f"expected 24 plans, found {len(plans)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not OUT.is_file():
        OUT.write_text("", encoding="utf-8")
    copy_prior(plans)
    done = {(row["arm"], row["prompt_id"]) for row in read_jsonl(OUT)}
    jobs = (
        ("checkpoint_plan", SOURCE),
        ("title_plan", TITLE),
        ("content_plan", CONTENT),
    )
    for arm, path in jobs:
        pending = [row for row in plans.values() if (arm, row["prompt_id"]) not in done]
        if not pending:
            print("skip", arm, flush=True)
            continue
        digest = sha256_file(path / "adapter_model.safetensors")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path), max_seq_length=WINDOW, dtype=None, load_in_4bit=True, local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for plan in pending:
                instruction = instruction_for(plan)
                started = time.perf_counter()
                generated = complete(model, tokenizer, instruction, plan["seed"])
                record = {
                    "arm": arm, "stage": "development", "prompt_id": plan["prompt_id"], "source_id": plan["id"],
                    "group_id": plan["group_id"], "stratum": plan["stratum"], "title": plan["title"], "seed": plan["seed"],
                    "instruction": instruction, "plan_words": plan["words"], "plan_valid": plan["valid"],
                    "adapter_sha256": digest, "seconds": round(time.perf_counter() - started, 2), **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, plan["prompt_id"], record["seconds"], record.get("stop_reason"), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
