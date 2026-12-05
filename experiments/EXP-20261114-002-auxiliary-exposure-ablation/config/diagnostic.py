"""Separate topic-following diagnostic. Not an October score."""
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
sys.path.insert(0, str(REPO))
PROMPTS = R / "config/topic_diagnostic.json"
FROZEN = "9b7d334fe182083bc10e4ef3da49cd693eb930922f7616977e1bc4aede5be5f7"
TOKENIZER = REPO / "host_finetune/output/lemkin_lora_relabel"
ARMS = {
    "ablation": R / "adapter/checkpoint-250",
}
PRIOR_DIAGNOSTIC = REPO / "experiments/EXP-20261113-002-topic-free-social/metrics/diagnostic.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def generate(spec):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, set_seed
    from unsloth import FastLanguageModel
    from host_finetune.generation_diagnostics import stop_metadata
    decoding = spec["decoding"]
    dest = R / "raw/diagnostic_generations.jsonl"
    done = {(row["arm"], row["id"]) for row in load_jsonl(dest)}
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    eos_ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)
    for arm, adapter in ARMS.items():
        if all((arm, prompt["id"]) in done for prompt in spec["prompts"]):
            continue
        model, _loaded = FastLanguageModel.from_pretrained(model_name=str(adapter), max_seq_length=decoding["max_seq_length"], dtype=None, load_in_4bit=True)
        saved = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        live = get_peft_model_state_dict(model)
        mismatched = [key for key, value in saved.items() if key not in live or not torch.equal(live[key].detach().cpu().float(), value.float())]
        if mismatched:
            raise SystemExit(f"{arm} adapter did not load exactly")
        del saved, live
        FastLanguageModel.for_inference(model)
        for prompt in spec["prompts"]:
            if (arm, prompt["id"]) in done:
                continue
            set_seed(decoding["seed"])
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt["prompt"]}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, return_tensors="pt").to(model.device)
            prompt_len = int(encoded["input_ids"].shape[1])
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=prompt["max_new_tokens"], do_sample=decoding["do_sample"], temperature=decoding["temperature"], top_p=decoding["top_p"], repetition_penalty=decoding["repetition_penalty"], pad_token_id=tokenizer.eos_token_id)
            new_ids = output[0][prompt_len:].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            row = {
                "arm": arm, "id": prompt["id"], "stratum": prompt["stratum"], "medium": prompt["medium"], "topic": prompt["topic"],
                "prompt": prompt["prompt"], "answer": text, "word_count": len(text.split()),
                "requested_words": prompt["requested_words"], "requested_range_met": prompt["requested_words"][0] <= len(text.split()) <= prompt["requested_words"][1],
                **stop_metadata(new_ids, eos_ids, prompt["max_new_tokens"]),
            }
            with dest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"diagnostic {arm} {prompt['id']} words {row['word_count']} stop {row['stop_reason']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return load_jsonl(dest)


def score(rows):
    from host_finetune.eval_gold_rag import requirement_coverage
    from host_finetune.persona_evaluator import style_distance
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl as read_rows
    from host_finetune.unified_eval import build_reference_pack, completion_gate, format_gate
    pack = build_reference_pack(read_rows(DEFAULT_DATASET), read_rows(DEFAULT_ASSIGNMENTS), read_rows(DEFAULT_GOLD_DISPOSITIONS))
    scored = []
    for row in rows:
        item = dict(row)
        item["completion"] = completion_gate(item)
        item["format"] = format_gate(item)
        requirements = requirement_coverage({"answer": item["answer"], "topic": item["topic"], "goal": "", "audience": ""})
        item["brief_alignment"] = requirements["brief_alignment"]
        profile = ((pack.get("media") or {}).get(item["medium"]) or {}).get("style_profile") or {}
        perspective = ((pack.get("media") or {}).get(item["medium"]) or {}).get("perspective_profile") or {}
        item["style_distance"] = None if not profile else round(style_distance(item["answer"], profile), 4)
        item["perspective_distance"] = None if not perspective else round(style_distance(item["answer"], perspective), 4)
        scored.append(item)
    return scored


def main():
    if digest(PROMPTS) != FROZEN:
        raise SystemExit("diagnostic prompts changed after they were frozen")
    spec = json.loads(PROMPTS.read_text(encoding="utf-8"))
    prior = json.loads(PRIOR_DIAGNOSTIC.read_text(encoding="utf-8"))
    if prior.get("prompt_sha256") != FROZEN:
        raise SystemExit("stored diagnostic prompts do not match the frozen file")
    stored = [row for row in prior["rows"] if row.get("arm") == "multitask"]
    if len(stored) != 12:
        raise SystemExit("stored checkpoint 250 diagnostic rows are missing")
    rows = score(generate(spec)) + stored
    dump(R / "metrics/diagnostic.json", {"prompt_sha256": FROZEN, "n": len(rows), "rows": rows, "note": "Descriptive only. Not an October score and not a composite. Checkpoint 250 rows are the stored diagnostic generations."})
    print(json.dumps({"status": "diagnostic_scored", "n": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
