"""Eighteen-cell inference-control run. No training and no writing-quality judge."""
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
PREV = REPO / "experiments/EXP-20261112-001-multitask-persona-comparison"
os.chdir(REPO)
import sys
sys.path.insert(0, str(REPO))

BASE = os.environ.get("HF_MODEL_NAME", r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec")
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOKENIZER = REPO / "host_finetune/output/lemkin_lora_relabel"
ADAPTERS = {
    "base": None,
    "relabel": REPO / "host_finetune/output/lemkin_lora_relabel",
    "multitask": REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
}
EXPECTED_MULTITASK = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_RELABEL = "850e9aa88d04fa4e7c9490d5d974715c8a1018c47c7ada340d642b4b2afea530"
EXPECTED_SUITE = "632736d2248130bbd5d46a85e597b1e3c6e873287270ec0b2854a90b6a1b381d"
DECODING = {"seed": 42, "do_sample": True, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "max_seq_length": 4096, "num_return_sequences": 1, "retrieval": False}
ARTICLE_BUDGET = 2800
STYLE_REGRESSION = 0.15
FROZEN_PATH = EXP / "config/frozen_control.json"
FIRST_PERSON = re.compile(r"\b(I founded|I started|I sold|I raised|when I was|I remember|my first (?:startup|company|job)|years ago I|I grew up)\b", re.I)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def load_jsonl(path):
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sample_resources():
    import psutil
    memory = psutil.virtual_memory()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
    used, total, util = [float(part) for part in gpu.split(",")]
    return {"time": time.time(), "ram_available_bytes": memory.available, "ram_total_bytes": memory.total, "ram_used_fraction": round(1 - (memory.available / memory.total), 4), "gpu_used_mib": used, "gpu_total_mib": total, "gpu_util_pct": util, "disk_free_bytes": shutil.disk_usage(REPO).free}


def repeat_fraction(text):
    words = (text or "").lower().split()
    grams = [" ".join(words[index:index + 4]) for index in range(max(len(words) - 3, 0))]
    return 0.0 if not grams else round(1 - (len(set(grams)) / len(grams)), 6)


def range_distance(words, bounds):
    low, high = bounds
    if words < low:
        return low - words
    if words > high:
        return words - high
    return 0


def suffix_echo(answer, prompt):
    answer_words = (answer or "").split()
    prompt_words = (prompt or "").split()
    if not answer_words or len(answer_words) > len(prompt_words):
        return False
    return prompt_words[-len(answer_words):] == answer_words


def lead_sentence(bounds):
    low, high = bounds
    return f"Use {low} to {high} words. Stop at the end of a sentence when that range is reached."


def build_frozen():
    suite_path = PREV / "config/frozen_suite.json"
    suite_text = suite_path.read_text(encoding="utf-8")
    if sha_text(suite_text) != EXPECTED_SUITE:
        raise SystemExit("previous suite hash changed")
    multitask = sha_file(ADAPTERS["multitask"] / "adapter_model.safetensors")
    relabel = sha_file(ADAPTERS["relabel"] / "adapter_model.safetensors")
    if multitask != EXPECTED_MULTITASK or relabel != EXPECTED_RELABEL:
        raise SystemExit("adapter hash mismatch")
    suite = json.loads(suite_text)
    if suite["decoding"] != DECODING:
        raise SystemExit("decoding is not the previous frozen decoding")
    prompts = {row["id"]: row for row in suite["prompts"]}
    families = {
        "law": next(row for row in suite["prompts"] if row["topic"] == "Why The Law of Large Numbers is Just an Excuse"),
        "specialize": next(row for row in suite["prompts"] if row["topic"] == "Dear SaaStr: How Should I Specialize My Sales Team?"),
        "egnyte": next(row for row in suite["prompts"] if row["topic"].startswith("Egnyte Sells to Private Equity")),
        "x": min((row for row in suite["prompts"] if row["stratum"] == "x"), key=lambda row: row["group_id"]),
    }
    baselines = {(row["arm"], row["id"]): row for row in load_jsonl(PREV / "raw/generations.jsonl")}
    cells = []
    for key in ("law", "specialize", "egnyte", "x"):
        source = families[key]
        for arm in ("base", "relabel", "multitask"):
            baseline = baselines[(arm, source["id"])]
            cells.append(cell("v1", arm, source, baseline, budget=source["max_new_tokens"], prompt=lead_sentence(source["requested_words"]) + "\n" + source["prompt"]))
    for key in ("law", "specialize"):
        source = families[key]
        for arm in ("base", "relabel", "multitask"):
            baseline = baselines[(arm, source["id"])]
            cells.append(cell("v2", arm, source, baseline, budget=ARTICLE_BUDGET, prompt=source["prompt"]))
    if len(cells) != 18:
        raise SystemExit(("cell count", len(cells)))
    for item in cells:
        original = prompts[item["family_id"]]
        if item["variant"] == "v1":
            if not item["prompt"].startswith(lead_sentence(item["requested_words"]) + "\n" + original["prompt"]):
                raise SystemExit("variant 1 prompt is not the original plus a leading sentence")
            if item["max_new_tokens"] != original["max_new_tokens"]:
                raise SystemExit("variant 1 changed the token budget")
        else:
            if item["prompt"] != original["prompt"] or item["max_new_tokens"] != ARTICLE_BUDGET or original["max_new_tokens"] != 1700:
                raise SystemExit("variant 2 did not isolate the article budget")
        if item["decoding"] != DECODING:
            raise SystemExit("decoding drifted")
    plan = {
        "schema": "inference-control.v1",
        "source_experiment": "EXP-20261112-001-multitask-persona-comparison",
        "suite_sha256": EXPECTED_SUITE,
        "multitask_adapter_sha256": multitask,
        "relabel_adapter_sha256": relabel,
        "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "base_revision": REVISION,
        "decoding": DECODING,
        "style_regression_threshold": STYLE_REGRESSION,
        "x_case_count": 1,
        "cells": cells,
    }
    return plan


def cell(variant, arm, source, baseline, budget, prompt):
    return {
        "variant": variant,
        "arm": arm,
        "family_id": source["id"],
        "family_key": source["stratum"] + ":" + source["topic"][:48],
        "group_id": source["group_id"],
        "stratum": source["stratum"],
        "medium": source["medium"],
        "topic": source["topic"],
        "prompt": prompt,
        "original_prompt": source["prompt"],
        "requested_words": source["requested_words"],
        "max_new_tokens": budget,
        "decoding": dict(DECODING),
        "baseline_answer_sha256": sha_text(baseline["answer"]),
        "baseline_word_count": baseline["word_count"],
        "baseline_stop_reason": baseline["stop_reason"],
        "baseline_tokens": baseline["generated_tokens_including_stop"],
    }


def frozen():
    text = FROZEN_PATH.read_text(encoding="utf-8")
    plan = json.loads(text)
    identities = json.loads((EXP / "config/identities.json").read_text(encoding="utf-8"))
    if identities["frozen_sha256"] != sha_text(text):
        raise SystemExit("frozen control hash changed")
    if sha_file(ADAPTERS["multitask"] / "adapter_model.safetensors") != EXPECTED_MULTITASK:
        raise SystemExit("checkpoint 250 hash changed")
    if sha_file(ADAPTERS["relabel"] / "adapter_model.safetensors") != EXPECTED_RELABEL:
        raise SystemExit("relabel adapter hash changed")
    return plan


def generate(plan):
    dest = EXP / "raw/generations.jsonl"
    done = {(row["variant"], row["arm"], row["family_id"]) for row in load_jsonl(dest)}
    import torch
    from transformers import AutoTokenizer, set_seed
    from unsloth import FastLanguageModel
    from host_finetune.generation_diagnostics import stop_metadata
    resources = sample_resources()
    append_jsonl(EXP / "raw/resources.jsonl", resources | {"event": "preflight"})
    if resources["gpu_used_mib"] > 8000:
        raise SystemExit("another large GPU allocation is already resident")
    if resources["disk_free_bytes"] < 200 * 1024 * 1024:
        raise SystemExit("disk free is below 200 MiB")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    eos_ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)
    order = ("base", "relabel", "multitask")
    for arm in order:
        arm_cells = [item for item in plan["cells"] if item["arm"] == arm and (item["variant"], item["arm"], item["family_id"]) not in done]
        if not arm_cells:
            continue
        append_jsonl(EXP / "raw/resources.jsonl", sample_resources() | {"event": "load", "arm": arm})
        source = BASE if ADAPTERS[arm] is None else str(ADAPTERS[arm])
        kwargs = {"model_name": source, "max_seq_length": DECODING["max_seq_length"], "dtype": None, "load_in_4bit": True}
        if ADAPTERS[arm] is None:
            kwargs["revision"] = REVISION
        model, _loaded = FastLanguageModel.from_pretrained(**kwargs)
        if ADAPTERS[arm] is not None:
            from safetensors.torch import load_file
            from peft import get_peft_model_state_dict
            saved = load_file(str(ADAPTERS[arm] / "adapter_model.safetensors"), device="cpu")
            live = get_peft_model_state_dict(model)
            mismatched = [key for key, value in saved.items() if key not in live or not torch.equal(live[key].detach().cpu().float(), value.float())]
            if mismatched:
                raise SystemExit(f"adapter equality failed for {arm}: {len(mismatched)} tensors")
            del saved, live
        FastLanguageModel.for_inference(model)
        for item in arm_cells:
            set_seed(DECODING["seed"])
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, return_tensors="pt").to(model.device)
            prompt_len = int(encoded["input_ids"].shape[1])
            budget = item["max_new_tokens"]
            if prompt_len + budget > DECODING["max_seq_length"]:
                raise SystemExit(("prompt does not fit", item["variant"], item["family_id"], prompt_len, budget))
            tick = time.perf_counter()
            try:
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=budget, do_sample=DECODING["do_sample"], temperature=DECODING["temperature"], top_p=DECODING["top_p"], repetition_penalty=DECODING["repetition_penalty"], pad_token_id=tokenizer.eos_token_id)
            except torch.cuda.OutOfMemoryError as exc:
                dump(EXP / "raw/allocation_failure.json", {"arm": arm, "variant": item["variant"], "family_id": item["family_id"], "error": repr(exc)})
                raise
            new_ids = output[0][prompt_len:].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            row = {
                "variant": item["variant"], "arm": arm, "family_id": item["family_id"], "group_id": item["group_id"],
                "stratum": item["stratum"], "medium": item["medium"], "topic": item["topic"], "prompt": item["prompt"],
                "answer": text, "seed": DECODING["seed"], "requested_words": item["requested_words"], "max_new_tokens": budget,
                "prompt_tokens": prompt_len, "word_count": len(text.split()), "seconds": round(time.perf_counter() - tick, 3),
                **stop_metadata(new_ids, eos_ids, budget),
            }
            row["requested_range_met"] = item["requested_words"][0] <= row["word_count"] <= item["requested_words"][1]
            row["range_distance"] = range_distance(row["word_count"], item["requested_words"])
            row["repeated_fourgram_fraction"] = repeat_fraction(text)
            row["suffix_echo"] = suffix_echo(text, item["original_prompt"])
            row["first_person_statements"] = FIRST_PERSON.findall(text)
            append_jsonl(dest, row)
            dump(EXP / "raw/progress.json", {"completed": len(load_jsonl(dest)), "last": [item["variant"], arm, item["family_id"]]})
            append_jsonl(EXP / "raw/resources.jsonl", sample_resources() | {"event": "generated", "arm": arm, "variant": item["variant"], "family_id": item["family_id"]})
        del model
        gc.collect()
        torch.cuda.empty_cache()


def score(plan):
    from host_finetune.eval_gold_rag import requirement_coverage
    from host_finetune.persona_evaluator import style_distance
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl as read_rows
    from host_finetune.unified_eval import CopyIndex, build_reference_pack, completion_gate, copying_gate, format_gate
    generations = load_jsonl(EXP / "raw/generations.jsonl")
    if len({(row["variant"], row["arm"], row["family_id"]) for row in generations}) < 18:
        raise SystemExit("scoring started before 18 cells were saved")
    baselines = {(row["arm"], row["id"]): row for row in load_jsonl(PREV / "raw/generations.jsonl")}
    for item in plan["cells"]:
        baseline = baselines[(item["arm"], item["family_id"])]
        if sha_text(baseline["answer"]) != item["baseline_answer_sha256"]:
            raise SystemExit("baseline answer hash changed")
    dataset = read_rows(DEFAULT_DATASET)
    assignments = read_rows(DEFAULT_ASSIGNMENTS)
    pack = build_reference_pack(dataset, assignments, read_rows(DEFAULT_GOLD_DISPOSITIONS))
    copy_index = CopyIndex(row.get("body") or row.get("text") or "" for row in read_rows(REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl") if row.get("split") == "train")
    by_key = {(row["variant"], row["arm"], row["family_id"]): row for row in generations}
    rows = []
    for item in plan["cells"]:
        row = dict(by_key[(item["variant"], item["arm"], item["family_id"])])
        baseline = dict(baselines[(item["arm"], item["family_id"])])
        for target in (row, baseline):
            target["completion"] = completion_gate(target)
            target["format"] = format_gate(target)
            target["copying"] = copying_gate(target, copy_index)
            requirements = requirement_coverage({"answer": target["answer"], "topic": target["topic"], "goal": "", "audience": ""})
            target["brief_alignment"] = requirements["brief_alignment"]
            target["task_adherence"] = round((requirements["brief_alignment"] + (1.0 if target["format"]["pass"] else 0.0)) / 2, 4)
            profile = ((pack.get("media") or {}).get(target["medium"]) or {}).get("style_profile") or {}
            target["style_distance"] = None if not profile else round(style_distance(target["answer"], profile), 4)
            target["style_role"] = ((pack.get("media") or {}).get(target["medium"]) or {}).get("style_role", "diagnostic_only")
            target["range_distance"] = range_distance(target["word_count"], item["requested_words"])
            target["requested_range_met"] = item["requested_words"][0] <= target["word_count"] <= item["requested_words"][1]
            target["suffix_echo"] = suffix_echo(target["answer"], item["original_prompt"])
            target["repeated_fourgram_fraction"] = target.get("repeated_fourgram_fraction", repeat_fraction(target["answer"]))
        row["baseline_style_distance"] = baseline["style_distance"]
        row["style_delta"] = None if row["style_distance"] is None or baseline["style_distance"] is None else round(row["style_distance"] - baseline["style_distance"], 4)
        row["style_regressed"] = bool(row["style_delta"] is not None and row["style_delta"] > STYLE_REGRESSION)
        row["baseline_word_count"] = baseline["word_count"]
        row["baseline_range_distance"] = baseline["range_distance"]
        row["baseline_stop_reason"] = baseline["stop_reason"]
        row["baseline_sentence_final"] = baseline["completion"]["pass"]
        row["length_closer"] = row["range_distance"] < baseline["range_distance"]
        row["paragraphs"] = len([part for part in re.split(r"\n\s*\n", row["answer"]) if part.strip()])
        rows.append(row)
    dump(EXP / "metrics/scored.json", rows)
    decision = decide(rows)
    dump(EXP / "metrics/summary.json", {"decision": decision, "rows": [{key: row.get(key) for key in ("variant", "arm", "family_id", "stratum", "topic", "word_count", "baseline_word_count", "range_distance", "baseline_range_distance", "requested_range_met", "stop_reason", "baseline_stop_reason", "generated_tokens_including_stop", "max_new_tokens", "completion", "suffix_echo", "repeated_fourgram_fraction", "task_adherence", "style_distance", "baseline_style_distance", "style_delta", "style_regressed", "style_role", "seconds")} for row in rows]})
    (EXP / "metrics/examples.md").write_text(examples(rows), encoding="utf-8")
    (EXP / "final_report.md").write_text(report(decision, rows), encoding="utf-8")
    return decision


def family_pass(row):
    final = bool(row["completion"]["pass"])
    if row["stratum"] == "x":
        length_ok = row["requested_range_met"] and not row["suffix_echo"]
    else:
        length_ok = final and row["length_closer"]
    return length_ok and not row["style_regressed"]


def decide(rows):
    multi = [row for row in rows if row["arm"] == "multitask"]
    v1 = [row for row in multi if row["variant"] == "v1"]
    v2 = [row for row in multi if row["variant"] == "v2"]
    clipped = next(row for row in v2 if row["topic"].startswith("Why The Law"))
    v1_clipped = next(row for row in v1 if row["topic"].startswith("Why The Law"))
    v1_all = all(family_pass(row) for row in v1)
    v2_unclipped = clipped["completion"]["pass"] and clipped["stop_reason"] == "eos"
    v2_length = clipped["requested_range_met"] or clipped["length_closer"]
    if v1_all:
        choice, reason = "A", "The leading length sentence met the acceptance checks on all four multi-task cases without a style regression above 0.15."
    elif (not family_pass(v1_clipped)) and v2_unclipped and not v2_length:
        choice, reason = "B", "The larger budget produced a sentence-final ending on the clipped article, and it did not bring that article into the requested length."
    elif any(family_pass(row) for row in v1) and v2_unclipped and not v1_clipped["completion"]["pass"]:
        choice, reason = "C", "Instruction placement improved at least one case, and the larger budget was still required to finish the clipped article."
    elif any(row["length_closer"] and row["completion"]["pass"] for row in v1) and v2_length and v2_unclipped:
        choice, reason = "C", "Instruction placement moved length, and the larger budget also changed the clipped ending."
    else:
        choice, reason = "D", "Neither the leading sentence nor the larger budget met the acceptance change on the multi-task cases."
    return {"choice": choice, "reason": reason, "v1_all_pass": v1_all, "v2_sentence_final": v2_unclipped, "v2_length_closer_or_in_band": v2_length}


def clip(text, count):
    return " ".join((text or "").split()[:count])


def examples(rows):
    lines = ["# Inference-control examples", "", "Baseline text is the saved EXP-20261112-001 output. New text is from this run. Agent impressions are not human judgments.", ""]
    wanted = [row for row in rows if row["arm"] == "multitask"]
    for row in wanted:
        lines += [f"## {row['variant']} {row['stratum']}: {row['topic']}", "", f"Deterministic: words {row['baseline_word_count']} -> {row['word_count']}, range distance {row['baseline_range_distance']} -> {row['range_distance']}, stop {row['baseline_stop_reason']} -> {row['stop_reason']}, sentence-final {row['baseline_sentence_final']} -> {row['completion']['pass']}, style {row['baseline_style_distance']} -> {row['style_distance']}.", ""]
        if row["stratum"] == "blog_article":
            lines += ["Ending:", "", " ".join(row["answer"].split()[-80:]), ""]
        else:
            lines += [row["answer"], ""]
    lines += ["Agent impression: judge only whether the ending is a finished sentence and whether the piece stays inside the requested job. This is not an independent human score.", ""]
    return "\n".join(lines)


def report(decision, rows):
    resources = load_jsonl(EXP / "raw/resources.jsonl")
    seconds = round(sum(row["seconds"] for row in rows), 1)
    gpu = [row["gpu_used_mib"] for row in resources if "gpu_used_mib" in row]
    lines = [
        "# Inference-control experiment",
        "",
        "Experiment: EXP-20261112-002-inference-control.",
        f"Frozen control sha256: {sha_text(FROZEN_PATH.read_text(encoding='utf-8'))}.",
        f"Checkpoint 250 sha256: {EXPECTED_MULTITASK}.",
        f"Historical relabel sha256: {EXPECTED_RELABEL}.",
        "Writing quality was not scored.",
        f"New responses: {len(rows)}. Generation seconds summed across cells: {seconds}.",
        f"Peak observed GPU used MiB: {max(gpu) if gpu else 'unavailable'}.",
        "",
        f"## Decision",
        "",
        f"{decision['choice']}. {decision['reason']}",
        "",
        "## Multi-task cells",
        "",
    ]
    for row in rows:
        if row["arm"] != "multitask":
            continue
        lines.append(f"- {row['variant']} {row['family_id']}: words {row['baseline_word_count']} -> {row['word_count']} (distance {row['baseline_range_distance']} -> {row['range_distance']}), stop {row['baseline_stop_reason']} -> {row['stop_reason']}, sentence-final {row['baseline_sentence_final']} -> {row['completion']['pass']}, style {row['baseline_style_distance']} -> {row['style_distance']} ({row['style_delta']}), task {row['task_adherence']}, echo {row['suffix_echo']}, repeat {row['repeated_fourgram_fraction']}.")
    lines += ["", "## Other arms", ""]
    for row in rows:
        if row["arm"] == "multitask":
            continue
        lines.append(f"- {row['variant']} {row['arm']} {row['family_id']}: words {row['baseline_word_count']} -> {row['word_count']}, stop {row['baseline_stop_reason']} -> {row['stop_reason']}, sentence-final {row['completion']['pass']}, style {row['baseline_style_distance']} -> {row['style_distance']}.")
    lines += ["", "The X family is one repeated prompt, reported once. No fine-tune was started.", ""]
    return "\n".join(lines)


def main():
    try:
        plan = frozen()
        generate(plan)
        score(plan)
    except Exception:
        dump(EXP / "raw/failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
