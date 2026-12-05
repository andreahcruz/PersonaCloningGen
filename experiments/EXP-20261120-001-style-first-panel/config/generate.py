"""Generate the frozen checkpoint-250 style panel. Retrieval stays off."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    CHECKPOINT,
    EXPECTED_250,
    EXP,
    MAX_NEW_TOKENS,
    REPETITION_PENALTY,
    TEMPERATURE,
    TOP_P,
    WINDOW,
    read_jsonl,
    sha256_file,
)


def complete(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW_TOKENS > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} plus {MAX_NEW_TOKENS} exceeds {WINDOW}")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1] :].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, MAX_NEW_TOKENS)
    return {
        "answer": answer,
        "prompt_tokens": prompt_tokens,
        "seconds": round(time.perf_counter() - started, 3),
        "instruction": instruction,
        **stopping,
    }


def planned(stage: str) -> list[tuple[dict, str, str]]:
    topics = [row for row in read_jsonl(EXP / "FROZEN_TOPICS.jsonl") if row["stage"] == stage]
    rules = json.loads((EXP / "FROZEN_RULES.json").read_text(encoding="utf-8"))
    if stage == "dev":
        names = ["A", "B", "C", "D"] + (["E"] if rules["e_included"] else []) + ["F"]
    else:
        plan = json.loads((EXP / "metrics" / "confirm_plan.json").read_text(encoding="utf-8"))
        if not plan.get("run"):
            return []
        names = ["A", plan["condition"]]
    jobs = []
    for topic in topics:
        for name in names:
            if name == "F":
                jobs.append((topic, name, ""))
            else:
                jobs.append((topic, name, topic["conditions"][name]))
    return jobs


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_250:
        raise RuntimeError("checkpoint 250 changed before generation")
    jobs = planned(stage)
    out = EXP / "raw" / "generations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["stage"], row["prompt_id"], row["condition"]) for row in read_jsonl(out)}
    pending = [job for job in jobs if (stage, job[0]["prompt_id"], job[1]) not in done]
    if not pending:
        print("nothing pending", stage)
        return
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if not getattr(model, "peft_config", None):
        raise RuntimeError("checkpoint 250 adapter was not loaded")
    rules = json.loads((EXP / "FROZEN_RULES.json").read_text(encoding="utf-8"))
    answers = {
        (row["stage"], row["prompt_id"], row["condition"]): row["answer"]
        for row in read_jsonl(out)
        if row.get("answer")
    }
    with out.open("a", encoding="utf-8") as handle:
        for topic, name, instruction in pending:
            if name == "F":
                draft = answers.get((stage, topic["prompt_id"], "A"))
                if not draft:
                    raise RuntimeError(f"revision has no draft for {topic['prompt_id']}")
                instruction = rules["revision_template"].format(draft=draft)
            generated = complete(model, tokenizer, instruction, topic["seed"])
            record = {
                "stage": stage,
                "condition": name,
                "prompt_id": topic["prompt_id"],
                "source_id": topic["source_id"],
                "group_id": topic["group_id"],
                "stratum": topic["stratum"],
                "title": topic["title"],
                "seed": topic["seed"],
                "adapter_sha256": EXPECTED_250,
                "retrieval": False,
                "exemplar": topic.get("exemplar"),
                **generated,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            answers[(stage, topic["prompt_id"], name)] = generated["answer"]
            print(stage, name, topic["prompt_id"], generated.get("stop_reason"), generated.get("seconds"), flush=True)
    del model, tokenizer
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_250:
        raise RuntimeError("checkpoint 250 changed during generation")
    print("wrote", len(read_jsonl(out)))


if __name__ == "__main__":
    main()
