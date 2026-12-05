"""Generate and score only the topic-free adapter on the frozen October suite."""
import gc
import json
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
BASELINE = REPO / "experiments/EXP-20261112-001-multitask-persona-comparison"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(BASELINE / "config"))

import select_suite
from eval_tools.bootstrap_ci import summarize_paired
from host_finetune.eval_gold_rag import requirement_coverage
from host_finetune.generation_diagnostics import stop_metadata, summarize_stops
from host_finetune.persona_evaluator import style_distance
from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl as read_rows
from host_finetune.unified_eval import CopyIndex, build_reference_pack, completion_gate, copying_gate, format_gate

SUITE = BASELINE / "config/frozen_suite.json"
IDENTITIES = json.loads((BASELINE / "config/identities.json").read_text(encoding="utf-8"))
ADAPTER = R / "adapter/checkpoint-250"
OLD = REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
BASE = r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOKENIZER = REPO / "host_finetune/output/lemkin_lora_relabel"


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def repeat_fraction(text):
    words = (text or "").lower().split()
    grams = [" ".join(words[index:index + 4]) for index in range(max(len(words) - 3, 0))]
    if not grams:
        return None
    return round(1 - (len(set(grams)) / len(grams)), 4)


def generate(suite):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, set_seed
    from unsloth import FastLanguageModel
    decoding = suite["decoding"]
    dest = R / "raw/generations.jsonl"
    done = {row["id"] for row in load_jsonl(dest)}
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    eos_ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)
    if len(done) < len(suite["prompts"]):
        model, _loaded = FastLanguageModel.from_pretrained(model_name=str(ADAPTER), max_seq_length=decoding["max_seq_length"], dtype=None, load_in_4bit=True)
        saved = load_file(str(ADAPTER / "adapter_model.safetensors"), device="cpu")
        live = get_peft_model_state_dict(model)
        mismatched = [key for key, value in saved.items() if key not in live or not torch.equal(live[key].detach().cpu().float(), value.float())]
        if mismatched:
            raise SystemExit(f"topic-free adapter did not load exactly: {len(mismatched)} tensors")
        del saved, live
        FastLanguageModel.for_inference(model)
        for prompt in suite["prompts"]:
            if prompt["id"] in done:
                continue
            set_seed(decoding["seed"])
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt["prompt"]}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, return_tensors="pt").to(model.device)
            prompt_len = int(encoded["input_ids"].shape[1])
            budget = prompt["max_new_tokens"]
            if prompt_len + budget > decoding["max_seq_length"]:
                raise SystemExit(("prompt does not fit", prompt["id"], prompt_len, budget))
            tick = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=budget, do_sample=decoding["do_sample"], temperature=decoding["temperature"], top_p=decoding["top_p"], repetition_penalty=decoding["repetition_penalty"], pad_token_id=tokenizer.eos_token_id)
            new_ids = output[0][prompt_len:].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            row = {
                "arm": "topicfree", "id": prompt["id"], "group_id": prompt["group_id"], "stratum": prompt["stratum"], "medium": prompt["medium"],
                "topic": prompt["topic"], "prompt": prompt["prompt"], "answer": text, "seed": decoding["seed"],
                "requested_words": prompt["requested_words"], "max_new_tokens": budget, "prompt_tokens": prompt_len,
                "word_count": len(text.split()), "seconds": time.perf_counter() - tick, **stop_metadata(new_ids, eos_ids, budget),
            }
            row["requested_range_met"] = prompt["requested_words"][0] <= row["word_count"] <= prompt["requested_words"][1]
            row["repeated_fourgram_fraction"] = repeat_fraction(text)
            append_jsonl(dest, row)
            dump(R / "raw/generation_progress.json", {"last_id": prompt["id"], "completed": len(load_jsonl(dest))})
            print(f"generated {prompt['id']} words {row['word_count']} stop {row['stop_reason']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return load_jsonl(dest)


def score_rows(generations, suite):
    dataset = read_rows(DEFAULT_DATASET)
    assignments = read_rows(DEFAULT_ASSIGNMENTS)
    pack = build_reference_pack(dataset, assignments, read_rows(DEFAULT_GOLD_DISPOSITIONS))
    copy_index = CopyIndex(row.get("body") or row.get("text") or "" for row in read_rows(REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl") if row.get("split") == "train")
    by_id = {row["id"]: row for row in generations}
    rows = []
    for prompt in suite["prompts"]:
        row = by_id[prompt["id"]]
        scored = dict(row)
        scored["completion"] = completion_gate(scored)
        scored["format"] = format_gate(scored)
        scored["copying"] = copying_gate(scored, copy_index)
        requirements = requirement_coverage({"answer": scored["answer"], "topic": scored["topic"], "goal": "", "audience": ""})
        scored["brief_alignment"] = requirements["brief_alignment"]
        scored["task_adherence"] = round((requirements["brief_alignment"] + (1.0 if scored["format"]["pass"] else 0.0)) / 2, 4)
        profile = ((pack.get("media") or {}).get(scored["medium"]) or {}).get("style_profile") or {}
        scored["style_distance"] = None if not profile else round(style_distance(scored["answer"], profile), 4)
        opening = " ".join(scored["answer"].split()[:100])
        scored["fixed_length_style"] = None if scored["medium"] == "x" or len(scored["answer"].split()) < 100 or not profile else round(style_distance(opening, profile), 4)
        perspective = ((pack.get("media") or {}).get(scored["medium"]) or {}).get("perspective_profile") or {}
        scored["perspective_distance"] = None if not perspective else round(style_distance(scored["answer"], perspective), 4)
        rows.append(scored)
    return rows


def distinct(rows):
    kept = []
    seen = set()
    for row in rows:
        key = (row["stratum"], row["prompt"])
        if key in seen and row["stratum"] in {"x", "linkedin"}:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def contrast(left, right, metric, stratum):
    diffs = []
    clusters = []
    ids = sorted({row["id"] for row in left + right if row["stratum"] == stratum})
    for prompt_id in ids:
        a = next((row for row in left if row["id"] == prompt_id), None)
        b = next((row for row in right if row["id"] == prompt_id), None)
        if a is None or b is None or a.get(metric) is None or b.get(metric) is None:
            continue
        diffs.append(b[metric] - a[metric])
        clusters.append(a["group_id"])
    if not diffs:
        return None
    out = summarize_paired(diffs, clusters, n_boot=2000, n_perm=2000, seed=42)
    out.update(metric=metric, stratum=stratum, contrast="topicfree minus multitask", n=len(diffs))
    return out


def rate(rows, predicate):
    return None if not rows else round(sum(bool(predicate(row)) for row in rows) / len(rows), 4)


def main():
    suite_text = SUITE.read_text(encoding="utf-8")
    if select_suite.sha_text(suite_text) != IDENTITIES["suite_sha256"]:
        raise SystemExit("frozen suite hash changed")
    if select_suite.sha_file(OLD / "adapter_model.safetensors") != IDENTITIES["multitask_adapter_sha256"]:
        raise SystemExit("checkpoint 250 hash changed")
    sqrt_hash = select_suite.sha_file(ADAPTER / "adapter_model.safetensors")
    training = json.loads((R / "metrics/training.json").read_text(encoding="utf-8"))
    recorded = training.get("final_adapter_sha256") or (training.get("best_checkpoint") or {}).get("adapter_sha256")
    if training.get("optimizer_steps") != 250 or sqrt_hash != recorded:
        raise SystemExit("topic-free checkpoint hash does not match the training record")
    suite = json.loads(suite_text)
    generations = generate(suite)
    topic_rows = score_rows(generations, suite)
    historical = json.loads((BASELINE / "metrics/scored_deterministic.json").read_text(encoding="utf-8"))
    multitask = [row for row in historical if row["arm"] == "multitask"]
    dump(R / "metrics/scored.json", topic_rows)
    strata = ("blog_article", "blog_opening", "x", "linkedin")
    metrics = ("style_distance", "fixed_length_style", "perspective_distance", "task_adherence", "word_count", "repeated_fourgram_fraction")
    topic_distinct = distinct(topic_rows)
    multi_distinct = distinct(multitask)
    contrasts = []
    for stratum in strata:
        for metric in metrics:
            item = contrast(multi_distinct, topic_distinct, metric, stratum)
            if item:
                contrasts.append(item)
    summary = {
        "suite_sha256": IDENTITIES["suite_sha256"],
        "topicfree_adapter_sha256": sqrt_hash,
        "multitask_adapter_sha256": IDENTITIES["multitask_adapter_sha256"],
        "writing_quality": "not used; EXP-20261112-001 calibration failed because the injection check was obeyed",
        "distinct_prompt_counts": {stratum: sum(row["stratum"] == stratum for row in topic_distinct) for stratum in strata},
        "topicfree": {},
        "multitask": {},
        "contrasts": contrasts,
    }
    for name, rows in (("topicfree", topic_distinct), ("multitask", multi_distinct)):
        for stratum in strata:
            subset = [row for row in rows if row["stratum"] == stratum]
            summary[name][stratum] = {
                "n": len(subset),
                "style_distance": rate_mean(subset, "style_distance"),
                "perspective_distance": rate_mean(subset, "perspective_distance"),
                "task_adherence": rate_mean(subset, "task_adherence"),
                "word_count": rate_mean(subset, "word_count"),
                "completion_pass": rate(subset, lambda row: row["completion"]["pass"]),
                "format_pass": rate(subset, lambda row: row["format"]["pass"]),
                "requested_range_met": rate(subset, lambda row: row["requested_range_met"]),
                "copy_fail": rate(subset, lambda row: row["copying"].get("pass") is False and row["copying"].get("available")),
                "repeated_fourgram_fraction": rate_mean(subset, "repeated_fourgram_fraction"),
                "stops": summarize_stops(subset),
            }
    dump(R / "metrics/comparison.json", summary)
    print(json.dumps({"status": "scored", "sqrt": sqrt_hash, "counts": summary["distinct_prompt_counts"]}), flush=True)


def rate_mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return None if not values else round(sum(values) / len(values), 4)


if __name__ == "__main__":
    main()
