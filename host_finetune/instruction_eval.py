"""Frozen paired evaluation for the matched v2 instruction arms.

Generation and judge settings are the recorded protocol. Numeric format floors
below are the operational definitions of that protocol and are fixed before
any experimental generation is read. Thresholds are not revised after scores
exist. Training loss is not a selector.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
from pathlib import Path

from host_finetune.instruction_judge import (
    DIMENSIONS,
    JUDGE_MODEL,
    apply_caps,
    build_messages,
    judge_identity,
    mean_score,
    parse_model_scores,
    repeated_4gram_fraction,
    request_body,
)
from host_finetune.voice_distance import reference_profile, style_distance

ROOT = Path("experiments/EXP-20261108-010-instruction-v2-train")
V2 = Path("experiments/EXP-20261108-007-instruction-pair-v2")
PROMPTS = V2 / "config/evaluation_prompts.jsonl"
PROMPT_SHA256 = "33f9f89a7be740a96a188ed35a4a4340e55da34ccc9d3bbe01d5b4c6c397215a"
BASE = Path(r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec")
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SEEDS = (42, 43, 44)
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 298
FORMAT_FLOORS = {
    "complete_blog": {"min_words": 40, "min_sentences": 3},
    "opening": {"min_words": 15, "min_sentences": 1},
    "continuation": {"min_words": 15, "min_sentences": 1},
}
PRIMARY = "complete_blog"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text or "")


def format_adherent(task: str, text: str) -> bool:
    """Task-specific prose check. Bullet-majority text fails. No thread rubric."""
    floors = FORMAT_FLOORS.get(task)
    if floors is None:
        return False
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    bullets = sum(1 for line in lines if re.match(r"^(?:[-*•]|\d+[.)])\s+\S", line))
    if lines and bullets / len(lines) >= 0.5:
        return False
    sentences = len(re.findall(r"[A-Za-z][^.!?]{8,}[.!?]", text or ""))
    return len(words(text)) >= floors["min_words"] and sentences >= floors["min_sentences"]


def cell_scores(text: str, judge_scores: dict | None, judge_valid: bool) -> tuple[dict | None, str]:
    """Empty generation is score 1. A failed judge stays missing."""
    if not (text or "").strip():
        return {name: 1 for name in DIMENSIONS}, "empty_generation"
    if not judge_valid or judge_scores is None:
        return None, "judge_missing"
    return judge_scores, "judged"


def paired_group_differences(rows: list[dict]) -> list[dict]:
    """Average seeds inside a source group, then subtract control from independent."""
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row.get("mean") is None:
            continue
        bucket = grouped.setdefault(row["group_id"], {"control": [], "independent": []})
        bucket[row["arm"]].append(row["mean"])
    diffs = []
    for group_id, arms in grouped.items():
        if not arms["control"] or not arms["independent"]:
            continue
        difference = statistics.fmean(arms["independent"]) - statistics.fmean(arms["control"])
        diffs.append({"group_id": group_id, "difference": difference})
    return diffs


def bootstrap_interval(differences: list[float], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict:
    if not differences:
        return {"n_groups": 0, "estimate": None, "low": None, "high": None, "draws": draws, "seed": seed}
    rng = random.Random(seed)
    size = len(differences)
    samples = []
    for _ in range(draws):
        draw = [differences[rng.randrange(size)] for _ in range(size)]
        samples.append(statistics.fmean(draw))
    samples.sort()

    def percentile(p: float) -> float:
        position = (len(samples) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(samples) - 1)
        weight = position - lower
        return samples[lower] * (1 - weight) + samples[upper] * weight

    return {
        "n_groups": size,
        "estimate": statistics.fmean(differences),
        "low": percentile(0.025),
        "high": percentile(0.975),
        "draws": draws,
        "seed": seed,
    }


def blind_key(group_id: str, seed: int, task: str) -> int:
    raw = hashlib.sha256(f"{group_id}|{seed}|{task}".encode("utf-8")).hexdigest()
    return int(raw[:8], 16)


def judge_request(task_text: str, candidate: str) -> dict:
    messages, _isolated, limits = build_messages(task_text, candidate)
    body = request_body(messages)
    # The task and candidate are the text under evaluation. Ordinary words
    # such as "control" stay there. Only the fixed judge setup is checked.
    setup = {"system": messages[0]["content"], "request": {key: value for key, value in body.items() if key != "messages"}}
    blob = json.dumps(setup).lower()
    if "control" in blob or "independent" in blob:
        raise RuntimeError("arm identity entered the judge request")
    return {"body": body, "limits": limits}


def _ollama(path: str, payload: dict | None = None) -> dict:
    import urllib.request
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request("http://127.0.0.1:11434" + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


def score_candidate(task_text: str, candidate: str) -> dict:
    prepared = judge_request(task_text, candidate)
    scores = None
    attempts = []
    for _ in range(2):
        judge_identity()
        response = _ollama("/api/chat", prepared["body"])
        content = ((response.get("message") or {}).get("content")) or ""
        scores = parse_model_scores(content)
        attempts.append(content)
        if scores is not None:
            break
    final = apply_caps(scores, prepared["limits"]["caps"])
    return {"model_scores": scores, "scores": final, "valid": final is not None, "attempts": attempts, "limits": prepared["limits"]}


def style_profile() -> dict:
    rows = load_jsonl(V2 / "raw/control.jsonl")
    owners = load_jsonl(V2 / "raw/control_splits.jsonl")[1:]
    texts = []
    for row, owner in zip(rows, owners):
        if owner.get("split") == "validation" and owner.get("sft_role") == "unchanged" and owner.get("source_platform") == "blog":
            text = (row.get("output") or "").strip()
            if text:
                texts.append(text)
    profile = reference_profile(texts)
    return {"n": len(texts), "profile": profile, "sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()}


def summarize(records: list[dict]) -> dict:
    by_task = {}
    for task in ("complete_blog", "opening", "continuation"):
        subset = [row for row in records if row["task"] == task]
        diffs = paired_group_differences(subset)
        missing = [row for row in subset if row.get("status") == "judge_missing"]
        empty = [row for row in subset if row.get("status") == "empty_generation"]
        by_task[task] = {
            "cells": len(subset),
            "groups": len({row["group_id"] for row in subset}),
            "empty_generations": len(empty),
            "judge_missing": len(missing),
            "ranking_blocked": bool(missing),
            "paired": bootstrap_interval([item["difference"] for item in diffs]),
            "format_rate": {
                arm: statistics.fmean(row["format_ok"] for row in subset if row["arm"] == arm) if any(row["arm"] == arm for row in subset) else None
                for arm in ("control", "independent")
            },
            "repetition_mean": {
                arm: statistics.fmean(row["repetition"] for row in subset if row["arm"] == arm and row.get("repetition") is not None) if any(row["arm"] == arm for row in subset) else None
                for arm in ("control", "independent")
            },
            "style_mean": {
                arm: statistics.fmean(row["style_distance"] for row in subset if row["arm"] == arm and row.get("style_distance") is not None) if any(row["arm"] == arm and row.get("style_distance") is not None for row in subset) else None
                for arm in ("control", "independent")
            },
            "writing_mean": {
                arm: statistics.fmean(row["mean"] for row in subset if row["arm"] == arm and row.get("mean") is not None) if any(row["arm"] == arm and row.get("mean") is not None for row in subset) else None
                for arm in ("control", "independent")
            },
        }
    primary = by_task[PRIMARY]
    improvement = (
        primary["paired"]["low"] is not None
        and primary["paired"]["low"] > 0
        and not primary["ranking_blocked"]
    )
    return {
        "primary_task": PRIMARY,
        "primary_improvement": improvement,
        "interpretation": (
            "Independent instructions score higher on complete-post writing, and the 95% group interval excludes zero."
            if improvement
            else "The primary interval does not support a clear independent-instruction improvement."
        ),
        "factual_support": "unavailable: no frozen source-evidence pack was registered for these prompts; not scored as zero",
        "bertscore": "unavailable until a local roberta-large identity is pinned; diagnostic only and not used",
        "by_task": by_task,
        "excluded_or_failed": [
            {"id": row["id"], "arm": row["arm"], "seed": row["seed"], "task": row["task"], "status": row["status"]}
            for row in records
            if row.get("status") != "judged"
        ],
    }


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_records(rows: list[dict]) -> list[dict]:
    """Keep the first appended judgment when a cell was scored more than once."""
    seen = set()
    chosen = []
    for row in rows:
        key = (row["arm"], row["id"], row["seed"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(row)
    return chosen


def _done_keys(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    keys = set()
    for row in load_jsonl(path):
        keys.add((row["arm"], row["id"], row["seed"]))
    return keys


def generate_arm(arm: str) -> None:
    dest = ROOT / "raw" / f"generations_{arm}.jsonl"
    done = _done_keys(dest)
    prompts = load_jsonl(PROMPTS)
    if sha256_file(PROMPTS) != PROMPT_SHA256:
        raise RuntimeError("evaluation prompts changed")
    if all((arm, prompt["id"], seed) in done for prompt in prompts for seed in SEEDS):
        return
    import torch
    from transformers import set_seed
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(BASE),
        revision=REVISION,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    adapter_dir = Path(f"host_finetune/output/instruction_v2_{arm}")
    model.load_adapter(str(adapter_dir), adapter_name=arm)
    model.set_adapter(arm)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    FastLanguageModel.for_inference(model)
    for prompt in prompts:
        for seed in SEEDS:
            key = (arm, prompt["id"], seed)
            if key in done:
                continue
            set_seed(seed)
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(rendered, return_tensors="pt").to(model.device)
            prompt_len = int(encoded["input_ids"].shape[1])
            budget = min(int(prompt["max_new_tokens"]), max(1, 2048 - prompt_len))
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=budget,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
            _append(dest, {
                "arm": arm,
                "id": prompt["id"],
                "group_id": prompt["group_id"],
                "task": prompt["task"],
                "seed": seed,
                "prompt": prompt["prompt"],
                "text": text,
                "max_new_tokens": budget,
                "prompt_tokens": prompt_len,
            })
    del model
    torch.cuda.empty_cache()


def judge_generations() -> list[dict]:
    profile = style_profile()
    (ROOT / "config/style_profile.json").write_text(
        json.dumps({"n": profile["n"], "sha256": profile["sha256"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    records = []
    out = ROOT / "raw/judged.jsonl"
    done = _done_keys(out)
    generations = []
    for arm in ("control", "independent"):
        generations.extend(load_jsonl(ROOT / "raw" / f"generations_{arm}.jsonl"))
    generations.sort(key=lambda row: blind_key(row["group_id"], row["seed"], row["task"]))
    for row in generations:
        key = (row["arm"], row["id"], row["seed"])
        if key in done:
            continue
        judged = score_candidate(row["prompt"], row["text"]) if row["text"].strip() else {"scores": None, "valid": False, "limits": {}}
        scores, status = cell_scores(row["text"], judged.get("scores"), judged.get("valid", False))
        record = {
            **{name: row[name] for name in ("arm", "id", "group_id", "task", "seed", "text")},
            "scores": scores,
            "mean": mean_score(scores),
            "status": status,
            "format_ok": format_adherent(row["task"], row["text"]),
            "repetition": repeated_4gram_fraction(row["text"]) if row["text"].strip() else None,
            "style_distance": style_distance(row["text"], profile["profile"]) if row["text"].strip() and profile["profile"] else None,
        }
        _append(out, record)
    return load_jsonl(out)


def main() -> None:
    if sha256_file(PROMPTS) != PROMPT_SHA256:
        raise RuntimeError("frozen prompts changed")
    (ROOT / "config").mkdir(parents=True, exist_ok=True)
    (ROOT / "config/format_floors.json").write_text(json.dumps(FORMAT_FLOORS, indent=2) + "\n", encoding="utf-8")
    for arm in ("control", "independent"):
        generate_arm(arm)
    records = first_records(judge_generations())
    summary = summarize(records)
    (ROOT / "metrics/paired_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"primary_improvement": summary["primary_improvement"], "interpretation": summary["interpretation"]}, indent=2))


if __name__ == "__main__":
    main()
