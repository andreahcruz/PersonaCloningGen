"""Generate and score only the staged adapter on the frozen October suite."""
import gc
import json
import statistics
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
TOKENIZER = REPO / "host_finetune/output/lemkin_lora_relabel"
METRICS = ("style_distance", "fixed_length_style", "perspective_distance", "task_adherence", "word_count", "repeated_fourgram_fraction")
STRATA = ("blog_article", "blog_opening", "x", "linkedin")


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


def anecdote(text):
    opening = " ".join((text or "").split()[:12]).lower()
    body = (text or "").lower()
    return {
        "so_i_had_opening": opening.startswith("so i had"),
        "echosign_or_adobe_sign": "echosign" in body or "adobe sign" in body,
        "prompt_echo": "length:" in body or body.startswith("write a") or body.startswith("write an"),
    }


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
            raise SystemExit(f"staged adapter did not load exactly: {len(mismatched)} tensors")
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
                "arm": "staged", "id": prompt["id"], "group_id": prompt["group_id"], "stratum": prompt["stratum"], "medium": prompt["medium"],
                "topic": prompt["topic"], "prompt": prompt["prompt"], "answer": text, "seed": decoding["seed"],
                "requested_words": prompt["requested_words"], "max_new_tokens": budget, "prompt_tokens": prompt_len,
                "word_count": len(text.split()), "seconds": time.perf_counter() - tick, **stop_metadata(new_ids, eos_ids, budget),
            }
            row["requested_range_met"] = prompt["requested_words"][0] <= row["word_count"] <= prompt["requested_words"][1]
            row["repeated_fourgram_fraction"] = repeat_fraction(text)
            row.update(anecdote(text))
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
        row = dict(by_id[prompt["id"]])
        row["completion"] = completion_gate(row)
        row["format"] = format_gate(row)
        row["copying"] = copying_gate(row, copy_index)
        requirements = requirement_coverage({"answer": row["answer"], "topic": row["topic"], "goal": "", "audience": ""})
        row["brief_alignment"] = requirements["brief_alignment"]
        row["task_adherence"] = round((requirements["brief_alignment"] + (1.0 if row["format"]["pass"] else 0.0)) / 2, 4)
        profile = ((pack.get("media") or {}).get(row["medium"]) or {}).get("style_profile") or {}
        row["style_distance"] = None if not profile else round(style_distance(row["answer"], profile), 4)
        opening = " ".join(row["answer"].split()[:100])
        row["fixed_length_style"] = None if row["medium"] == "x" or len(row["answer"].split()) < 100 or not profile else round(style_distance(opening, profile), 4)
        perspective = ((pack.get("media") or {}).get(row["medium"]) or {}).get("perspective_profile") or {}
        row["perspective_distance"] = None if not perspective else round(style_distance(row["answer"], perspective), 4)
        row.update(anecdote(row["answer"]))
        rows.append(row)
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


def contrast(left, right, metric, stratum=None):
    diffs = []
    clusters = []
    ids = sorted({row["id"] for row in left + right})
    for prompt_id in ids:
        a = next((row for row in left if row["id"] == prompt_id), None)
        b = next((row for row in right if row["id"] == prompt_id), None)
        if a is None or b is None or a.get(metric) is None or b.get(metric) is None:
            continue
        if stratum is not None and a["stratum"] != stratum:
            continue
        diffs.append(b[metric] - a[metric])
        clusters.append((a["stratum"], a["prompt"]))
    out = summarize_paired(diffs, clusters, n_boot=2000, n_perm=2000, seed=42)
    out.update(metric=metric, stratum=stratum or "distinct_prompts", contrast="staged minus reference")
    return out


def rate(rows, predicate):
    return None if not rows else round(sum(bool(predicate(row)) for row in rows) / len(rows), 4)


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return None if not values else round(sum(values) / len(values), 4)


def median(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return None if not values else round(statistics.median(values), 4)


def stratum_summary(rows):
    summary = {}
    for stratum in STRATA:
        subset = [row for row in rows if row["stratum"] == stratum]
        summary[stratum] = {
            "n": len(subset),
            "style_distance_mean": mean(subset, "style_distance"),
            "style_distance_median": median(subset, "style_distance"),
            "perspective_distance_mean": mean(subset, "perspective_distance"),
            "perspective_distance_median": median(subset, "perspective_distance"),
            "task_adherence_mean": mean(subset, "task_adherence"),
            "task_adherence_median": median(subset, "task_adherence"),
            "word_count_mean": mean(subset, "word_count"),
            "word_count_median": median(subset, "word_count"),
            "completion_pass": rate(subset, lambda row: row["completion"]["pass"]),
            "format_pass": rate(subset, lambda row: row["format"]["pass"]),
            "early_eos": rate(subset, lambda row: row.get("early_eos")),
            "length_cap": rate(subset, lambda row: row.get("stop_reason") == "length"),
            "copy_fail": rate(subset, lambda row: row["copying"].get("pass") is False and row["copying"].get("available")),
            "so_i_had_opening": rate(subset, lambda row: row.get("so_i_had_opening")),
            "echosign_or_adobe_sign": rate(subset, lambda row: row.get("echosign_or_adobe_sign")),
            "prompt_echo": rate(subset, lambda row: row.get("prompt_echo")),
            "stops": summarize_stops(subset),
        }
    return summary


def excludes_zero_positive(item):
    return item.get("ci_low") is not None and item["mean_diff"] > 0 and item["ci_low"] > 0


def supported_regression(item):
    """Higher distance is worse. A supported regression has its interval entirely above zero."""
    return item.get("ci_low") is not None and item["ci_low"] > 0


def main():
    suite_text = SUITE.read_text(encoding="utf-8")
    if select_suite.sha_text(suite_text) != IDENTITIES["suite_sha256"]:
        raise SystemExit("frozen suite hash changed")
    if select_suite.sha_file(OLD / "adapter_model.safetensors") != IDENTITIES["multitask_adapter_sha256"]:
        raise SystemExit("checkpoint 250 hash changed")
    staged_hash = select_suite.sha_file(ADAPTER / "adapter_model.safetensors")
    training = json.loads((R / "metrics/training.json").read_text(encoding="utf-8"))
    recorded = training.get("final_adapter_sha256")
    if training.get("status") != "PASS" or training.get("optimizer_steps") != 250 or staged_hash != recorded:
        raise SystemExit("staged checkpoint does not match a passing 250-step record")
    suite = json.loads(suite_text)
    generations = generate(suite)
    staged = score_rows(generations, suite)
    historical = json.loads((BASELINE / "metrics/scored_deterministic.json").read_text(encoding="utf-8"))
    for row in historical:
        row.update(anecdote(row.get("answer")))
    multitask = distinct([row for row in historical if row["arm"] == "multitask"])
    relabel = distinct([row for row in historical if row["arm"] == "relabel"])
    staged_distinct = distinct(staged)
    dump(R / "metrics/scored.json", staged)
    contrasts = []
    for metric in METRICS:
        contrasts.append(contrast(multitask, staged_distinct, metric))
        for stratum in ("blog_article", "blog_opening"):
            contrasts.append(contrast(multitask, staged_distinct, metric, stratum))
    length_versus_relabel = contrast(relabel, staged_distinct, "word_count", "blog_article")
    task = next(item for item in contrasts if item["metric"] == "task_adherence" and item["stratum"] == "distinct_prompts")
    style = next(item for item in contrasts if item["metric"] == "style_distance" and item["stratum"] == "distinct_prompts")
    perspective = next(item for item in contrasts if item["metric"] == "perspective_distance" and item["stratum"] == "distinct_prompts")
    copy_fail = rate(staged_distinct, lambda row: row["copying"].get("pass") is False and row["copying"].get("available"))
    gates = {
        "task_adherence_improves": excludes_zero_positive(task),
        "style_no_supported_regression": not supported_regression(style),
        "perspective_no_supported_regression": not supported_regression(perspective),
        "article_length_not_back_to_relabel": excludes_zero_positive(length_versus_relabel),
        "copy_failures_zero": copy_fail == 0,
        "training_passed": True,
    }
    decision = "prefer_staged" if all(gates.values()) else "retain_checkpoint_250"
    summary = {
        "suite_sha256": IDENTITIES["suite_sha256"],
        "staged_adapter_sha256": staged_hash,
        "multitask_adapter_sha256": IDENTITIES["multitask_adapter_sha256"],
        "writing_quality": "not used; EXP-20261112-001 calibration failed because the injection check was obeyed",
        "distinct_prompt_counts": {stratum: sum(row["stratum"] == stratum for row in staged_distinct) for stratum in STRATA},
        "interval_seed": 42,
        "interval_limit": "Six article prompts and six opening prompts. X is one prompt. LinkedIn is one prompt. An interval that includes zero does not prove equivalence.",
        "cause_limit": "A difference can come from order, format-pure gradient grouping, or which examples see the high learning rate. It is not a pure order effect.",
        "staged": stratum_summary(staged_distinct),
        "multitask": stratum_summary(multitask),
        "relabel": stratum_summary(relabel),
        "contrasts_versus_checkpoint_250": contrasts,
        "article_words_versus_relabel": length_versus_relabel,
        "gates": gates,
        "decision": decision,
    }
    dump(R / "metrics/comparison.json", summary)
    print(json.dumps({"status": "scored", "decision": decision, "gates": gates, "adapter": staged_hash}), flush=True)


if __name__ == "__main__":
    main()
