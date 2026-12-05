"""Read-only length, exposure, and stored-generation audit.

Does not train, score, or edit frozen datasets. Writes only this experiment.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))

from host_finetune.build_sft_from_cleaned_sources import FALLBACK_TOPIC  # noqa: E402
from host_finetune.llama_chat_format import training_text_from_row  # noqa: E402
from host_finetune.sft_chunk_utils import instruction_for  # noqa: E402
from repair import attribution, derive  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
PIN = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
CAPACITY = 16384
CLEAN = {
    "blog": ("data/cleaned/jasonlemkin_blog.jsonl", "content"),
    "linkedin": ("data/cleaned/jasonlemkinlinkedin.jsonl", "content"),
    "x": ("data/cleaned/jasonlk_originals.jsonl", "text"),
}
WORD_FLOOR = {"blog": 50, "linkedin": 50, "x": 12}
PERCENTILES = (25, 50, 75, 90, 95, 99)
GENERATION_FILES = [
    ("EXP-20261114-004-architecture-panel", ROOT / "experiments/EXP-20261114-004-architecture-panel/NEW_GENERATIONS.jsonl"),
    ("EXP-20261112-001-multitask-persona-comparison", ROOT / "experiments/EXP-20261112-001-multitask-persona-comparison/raw/generations.jsonl"),
    ("EXP-20261112-002-inference-control", ROOT / "experiments/EXP-20261112-002-inference-control/raw/generations.jsonl"),
    ("EXP-20261113-001-sqrt-length-loss", ROOT / "experiments/EXP-20261113-001-sqrt-length-loss/raw/generations.jsonl"),
    ("EXP-20261113-002-topic-free-social", ROOT / "experiments/EXP-20261113-002-topic-free-social/raw/generations.jsonl"),
    ("EXP-20261114-002-auxiliary-exposure-ablation", ROOT / "experiments/EXP-20261114-002-auxiliary-exposure-ablation/raw/generations.jsonl"),
    ("EXP-20261114-003-staged-schedule", ROOT / "experiments/EXP-20261114-003-staged-schedule/raw/generations.jsonl"),
]
ARM_004 = {
    "A": "base_structured_persona_prompt",
    "B": "checkpoint250_retrieval_off",
    "C": "checkpoint250_dense_retrieval",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def percentile(ordered: list[int], p: float) -> int | None:
    if not ordered:
        return None
    rank = math.ceil(p / 100 * len(ordered)) - 1
    return ordered[min(max(rank, 0), len(ordered) - 1)]


def summarize(values: list[int | float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "total": round(float(sum(ordered)), 3) if ordered else 0,
        "mean": round(statistics.fmean(ordered), 3) if ordered else None,
        "std_population": round(statistics.pstdev(ordered), 3) if len(ordered) > 1 else 0,
        "min": ordered[0] if ordered else None,
        "p25": percentile(ordered, 25),
        "p50": percentile(ordered, 50),
        "p75": percentile(ordered, 75),
        "p90": percentile(ordered, 90),
        "p95": percentile(ordered, 95),
        "p99": percentile(ordered, 99),
        "max": ordered[-1] if ordered else None,
    }


def words(text: str) -> int:
    return len(text.split())


def load_tokenizer():
    from transformers import AutoTokenizer

    digest = sha256_file(TOKENIZER / "tokenizer.json")
    if digest != PIN:
        raise SystemExit(f"tokenizer.json hash {digest} != pin {PIN}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer, digest


def batch_lengths(tokenizer, texts: list[str], batch: int = 64) -> list[int]:
    lengths = []
    for start in range(0, len(texts), batch):
        encoded = tokenizer(texts[start:start + batch], add_special_tokens=False, padding=False, truncation=False)
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def response_header(tokenizer) -> list[int]:
    from host_finetune.llama_chat_format import unsloth_response_markers

    return tokenizer.encode(unsloth_response_markers(tokenizer)[1], add_special_tokens=False)


def chat_stats(tokenizer, header: list[int], eot: int, instruction: str, output: str) -> dict:
    text = training_text_from_row(tokenizer, instruction, "", output)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    positions = [i + len(header) for i in range(len(ids) - len(header) + 1) if ids[i:i + len(header)] == header]
    start = positions[0] if len(positions) == 1 else None
    return {
        "chat_tokens": len(ids),
        "prompt_tokens": start,
        "supervised_tokens": None if start is None else len(ids) - start,
        "ends_with_eot": bool(ids) and ids[-1] == eot,
        "single_response_header": len(positions) == 1,
        "bos_count": ids.count(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None,
        "fits_16384": len(ids) <= CAPACITY,
        "ids": ids,
        "start": start,
    }


def flags_for(medium: str, row: dict, body: str) -> dict:
    category, rule, _evidence = attribution(medium, row)
    return {
        "authorship": category,
        "authorship_rule": rule,
        "is_reply": bool(row.get("is_reply")),
        "is_repost_or_quote": bool(row.get("is_repost_or_quote")) or bool(re.match(r"(?i)^RT\s+@", body)),
        "missing_title": medium == "blog" and not str(row.get("title") or "").strip(),
        "ellipsis_ending": bool(re.search(r"(?:\.\.\.|\u2026)\s*$", body)),
        "explicit_incomplete": bool(re.search(r"(?i)(?:see more|read more|show more)\s*$", body)),
        "control_token_literal": "<|" in body,
        "below_word_floor": words(body) < WORD_FLOOR[medium],
        "empty": not body.strip(),
        "thread_marker": medium == "x" and bool(re.search(r"(?i)(?:\bthread\b|^\s*\d+/)", body)),
        "has_url": bool(re.search(r"https?://|t\.co/", body)),
        "promo_event": bool(re.search(r"(?i)saastra?i|join us|register|tickets", body)),
    }


def main() -> None:
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    tokenizer, tokenizer_digest = load_tokenizer()
    header = response_header(tokenizer)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    print("tokenizer", tokenizer_digest, "eot", eot, flush=True)

    docs = {}
    anomalies = Counter()
    subset_values = defaultdict(lambda: defaultdict(list))
    hash_owners = defaultdict(set)
    source_hashes = {rel: sha256_file(ROOT / rel) for rel, _field in CLEAN.values()}

    for medium, (rel, field) in CLEAN.items():
        pending = []
        for line_no, row in iter_jsonl(ROOT / rel):
            body = str(row.get(field) or "")
            title = str(row.get("title") or "").strip()
            topic = title if medium == "blog" and title else FALLBACK_TOPIC[medium]
            instruction = instruction_for(medium, topic)
            flag = flags_for(medium, row, body)
            key = f"{medium}:{line_no}"
            record = {
                "id": key,
                "medium": medium,
                "source_file": Path(rel).name,
                "source_line": line_no,
                "body": body,
                "title": title,
                "instruction": instruction,
                "words": words(body),
                "chars": len(body),
                "body_sha256": sha256_text(body),
                "norm_sha256": sha256_text(" ".join(body.split()).casefold()),
                **flag,
            }
            pending.append(record)
            for name, value in flag.items():
                if value is True:
                    anomalies[f"{medium}:{name}"] += 1
            anomalies[f"{medium}:authorship:{flag['authorship']}"] += 1
        print(medium, "rows", len(pending), "tokenizing bodies", flush=True)
        body_lengths = batch_lengths(tokenizer, [item["body"] for item in pending], batch=32)
        chat_rows = []
        for item, body_tokens in zip(pending, body_lengths):
            item["body_tokens"] = body_tokens
            if item["below_word_floor"] or item["empty"]:
                continue
            chat_rows.append(item)
        print(medium, "eligible", len(chat_rows), "measuring chat", flush=True)
        for offset in range(0, len(chat_rows), 64):
            block = chat_rows[offset:offset + 64]
            rendered = [training_text_from_row(tokenizer, item["instruction"], "", item["body"]) for item in block]
            encoded = tokenizer(rendered, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            for item, ids in zip(block, encoded):
                positions = [i + len(header) for i in range(len(ids) - len(header) + 1) if ids[i:i + len(header)] == header]
                start = positions[0] if len(positions) == 1 else None
                item["chat_tokens"] = len(ids)
                item["prompt_tokens"] = start
                item["supervised_tokens"] = None if start is None else len(ids) - start
                item["ends_with_eot"] = bool(ids) and ids[-1] == eot
                item["single_response_header"] = len(positions) == 1
                item["fits_16384"] = len(ids) <= CAPACITY
                item["header_count"] = len(positions)
            if offset % 512 == 0:
                print(medium, offset, flush=True)
        for item in pending:
            docs[item["id"]] = item
            hash_owners[(medium, item["norm_sha256"])].add(item["id"])

    eligible = [item for item in docs.values() if not item["below_word_floor"] and not item["empty"]]
    print("eligible", len(eligible), flush=True)

    # Verify response-slice equality on the longest document and 24 spread rows.
    checks = sorted(eligible, key=lambda item: item["chat_tokens"]) 
    sample = checks[:: max(1, len(checks) // 24)][:24] + checks[-3:]
    decode_failures = []
    for item in sample:
        stats = chat_stats(tokenizer, header, eot, item["instruction"], item["body"])
        decoded = tokenizer.decode(stats["ids"][stats["start"]:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if decoded != item["body"].strip() or not stats["ends_with_eot"] or not stats["single_response_header"]:
            decode_failures.append({"id": item["id"], "decoded_match": decoded == item["body"].strip(), **{k: stats[k] for k in ("chat_tokens", "ends_with_eot", "single_response_header")}})
    print("decode sample failures", len(decode_failures), flush=True)

    admitted_path = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
    admitted = {}
    for _line, row in iter_jsonl(admitted_path):
        admitted[row["id"]] = {
            "split": row.get("split"),
            "group_id": row.get("group_id"),
            "authorship": row.get("authorship"),
            "stored_chat_tokens": row.get("tokens"),
            "stored_supervised_tokens": row.get("supervised_tokens"),
            "source": row.get("source"),
        }
    execution_path = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
    execution = [row for _line, row in iter_jsonl(execution_path)]
    print("execution rows", len(execution), "admitted", len(admitted), flush=True)

    for item in eligible:
        meta = admitted.get(item["id"])
        item["split"] = meta["split"] if meta else "not_admitted"
        item["admitted"] = meta is not None
        item["group_id"] = meta["group_id"] if meta else None

    populations = {
        "cleaned_eligible_source_documents": eligible,
        "admitted_all_splits": [item for item in eligible if item["admitted"]],
        "admitted_train": [item for item in eligible if item.get("split") == "train"],
        "admitted_validation": [item for item in eligible if item.get("split") == "validation"],
        "admitted_test": [item for item in eligible if item.get("split") == "test"],
    }
    # Unique normalized text: keep the lowest source line so repeated copies do not weight the distribution.
    unique_text = []
    for medium in CLEAN:
        seen = set()
        for item in sorted((doc for doc in eligible if doc["medium"] == medium), key=lambda doc: doc["source_line"]):
            if item["norm_sha256"] in seen:
                continue
            seen.add(item["norm_sha256"])
            unique_text.append(item)
    populations["cleaned_eligible_unique_normalized_text"] = unique_text

    distributions = []

    def add_distribution(population: str, medium: str, subset: str, metric: str, values: list[int]) -> None:
        summary = summarize(values)
        distributions.append({"population": population, "format": medium, "subset": subset, "metric": metric, **summary})

    metrics = ("chars", "words", "body_tokens", "chat_tokens", "supervised_tokens", "prompt_tokens")
    for population, rows in populations.items():
        for medium in ("blog", "linkedin", "x", "all"):
            chosen = rows if medium == "all" else [row for row in rows if row["medium"] == medium]
            for metric in metrics:
                values = [row[metric] for row in chosen if row.get(metric) is not None]
                add_distribution(population, medium, "all", metric, values)
        if population == "cleaned_eligible_source_documents":
            for medium in CLEAN:
                chosen = [row for row in rows if row["medium"] == medium]
                for flag_name in ("is_reply", "is_repost_or_quote", "missing_title", "ellipsis_ending", "thread_marker", "has_url", "promo_event"):
                    flagged = [row for row in chosen if row.get(flag_name)]
                    plain = [row for row in chosen if not row.get(flag_name)]
                    if flagged:
                        add_distribution(population, medium, flag_name, "body_tokens", [row["body_tokens"] for row in flagged])
                        add_distribution(population, medium, flag_name, "words", [row["words"] for row in flagged])
                    if plain and flag_name in ("is_reply", "is_repost_or_quote"):
                        add_distribution(population, medium, f"not_{flag_name}", "body_tokens", [row["body_tokens"] for row in plain])
                for category in sorted({row["authorship"] for row in chosen}):
                    group = [row for row in chosen if row["authorship"] == category]
                    add_distribution(population, medium, f"authorship:{category}", "body_tokens", [row["body_tokens"] for row in group])

    exceptions = []
    for item in eligible:
        problems = []
        if not item.get("fits_16384", False):
            problems.append("chat_tokens_exceed_16384")
        if not item.get("ends_with_eot", False):
            problems.append("missing_final_eot")
        if not item.get("single_response_header", False):
            problems.append("response_header_not_unique")
        if item.get("supervised_tokens") is None:
            problems.append("supervised_span_unparsed")
        elif item["body_tokens"] > item["supervised_tokens"]:
            problems.append("body_tokens_exceed_supervised_span")
        if problems:
            exceptions.append({
                "id": item["id"],
                "medium": item["medium"],
                "words": item["words"],
                "body_tokens": item["body_tokens"],
                "chat_tokens": item.get("chat_tokens"),
                "supervised_tokens": item.get("supervised_tokens"),
                "prompt_tokens": item.get("prompt_tokens"),
                "problems": problems,
                "title": item["title"][:180],
            })

    # Proposed complete-document instruction overhead on the longest 30 of each format and any near-capacity row.
    proposed_templates = {
        "blog": "Write a complete blog post about: {topic}\n\nUse the requested topic. Stop when the piece is finished.",
        "linkedin": "Write a complete LinkedIn post about: {topic}\n\nUse the requested topic. Stop when the post is finished.",
        "x": "Write a complete X post about: {topic}\n\nUse the requested topic. Stop when the post is finished.",
    }
    proposed_checks = []
    for medium in CLEAN:
        ranked = sorted((item for item in eligible if item["medium"] == medium), key=lambda item: item["chat_tokens"], reverse=True)[:30]
        for item in ranked:
            topic = item["title"] or FALLBACK_TOPIC[medium]
            instruction = proposed_templates[medium].format(topic=topic)
            stats = chat_stats(tokenizer, header, eot, instruction, item["body"])
            proposed_checks.append({
                "id": item["id"],
                "medium": medium,
                "current_chat_tokens": item["chat_tokens"],
                "proposed_chat_tokens": stats["chat_tokens"],
                "delta": stats["chat_tokens"] - item["chat_tokens"],
                "fits_16384": stats["fits_16384"],
            })

    # October relabel rows.
    october_path = ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl"
    october_groups = defaultdict(list)
    october_values = defaultdict(list)
    october_rows = 0
    pending_outputs = []
    pending_meta = []
    for _line, row in iter_jsonl(october_path):
        output = str(row.get("output") or "")
        source = row.get("source") or "unknown"
        role = row.get("sft_role") or "unknown"
        pending_outputs.append(output)
        pending_meta.append((source, role, row.get("source_file"), row.get("source_line"), words(output), len(output)))
        october_rows += 1
    print("october rows", october_rows, "tokenizing", flush=True)
    october_tokens = batch_lengths(tokenizer, pending_outputs, batch=64)
    for (source, role, source_file, source_line, word_count, char_count), token_count in zip(pending_meta, october_tokens):
        october_values[(source, role, "words")].append(word_count)
        october_values[(source, role, "chars")].append(char_count)
        october_values[(source, role, "body_tokens")].append(token_count)
        if source_file and source_line:
            october_groups[(source_file, int(source_line))].append((role, token_count, word_count))
    for (source, role, metric), values in sorted(october_values.items()):
        add_distribution("october_relabel_rows", source, role, metric, values)

    parent_ratios = []
    for (source_file, source_line), pieces in october_groups.items():
        medium = {"jasonlemkin_blog.jsonl": "blog", "jasonlemkinlinkedin.jsonl": "linkedin", "jasonlk_originals.jsonl": "x"}.get(source_file)
        parent = docs.get(f"{medium}:{source_line}") if medium else None
        if not parent or parent["below_word_floor"]:
            continue
        for role, token_count, word_count in pieces:
            if parent["body_tokens"]:
                parent_ratios.append({
                    "medium": medium,
                    "role": role,
                    "fragment_tokens": token_count,
                    "parent_body_tokens": parent["body_tokens"],
                    "ratio": round(token_count / parent["body_tokens"], 4),
                })
    for medium in CLEAN:
        for role in sorted({item["role"] for item in parent_ratios if item["medium"] == medium}):
            ratios = [int(round(item["ratio"] * 10000)) for item in parent_ratios if item["medium"] == medium and item["role"] == role]
            # Store ratio in basis points so the shared integer percentile helper applies, then scale in the report json.
            add_distribution("october_fragment_over_parent_body_basis_points", medium, role, "ratio_bp", ratios)

    # Checkpoint 250 execution exposure.
    by_source = defaultdict(list)
    task_supervised = Counter()
    task_rows = Counter()
    for row in execution:
        by_source[row["source_document_id"]].append(row)
        task_supervised[row["task"]] += int(row["supervised_tokens"])
        task_rows[row["task"]] += 1
    parent_of = {}
    fragment_compare = []
    for row in execution:
        parent = docs.get(row["source_document_id"])
        if parent is None:
            continue
        span = row.get("span") or [None, None]
        target_words = words(row.get("output") or "")
        fragment_compare.append({
            "task": row["task"],
            "source": row["source"],
            "target_words": target_words,
            "supervised_tokens": row["supervised_tokens"],
            "parent_words": parent["words"],
            "parent_body_tokens": parent["body_tokens"],
            "parent_chat_tokens": parent.get("chat_tokens"),
            "span_covers_parent": span[0] == 0 and span[1] == len(parent["body"]),
            "same_as_parent_text": (row.get("output") or "") == parent["body"],
        })
    for task in sorted({item["task"] for item in fragment_compare}):
        chosen = [item for item in fragment_compare if item["task"] == task]
        add_distribution("checkpoint250_execution_targets", chosen[0]["source"] if len({item["source"] for item in chosen}) == 1 else "mixed", task, "target_words", [item["target_words"] for item in chosen])
        add_distribution("checkpoint250_execution_targets", "mixed", task, "supervised_tokens", [item["supervised_tokens"] for item in chosen])
        add_distribution("checkpoint250_parent_complete_documents", "mixed", task, "parent_body_tokens", [item["parent_body_tokens"] for item in chosen])

    multiplicity = Counter()
    task_sets = []
    for source_id, rows in by_source.items():
        tasks = tuple(sorted(row["task"] for row in rows))
        task_sets.append(tasks)
        multiplicity[len(rows)] += 1
    task_set_counts = Counter(task_sets)

    # Natural boundary coverage on admitted train blogs: how many cannot derive an opening.
    derive_fail = []
    derive_ok = 0
    for item in eligible:
        if item["medium"] != "blog" or item.get("split") != "train" or not item["admitted"]:
            continue
        pairs = derive(item["body"])
        if not pairs:
            derive_fail.append(item["id"])
        else:
            derive_ok += 1

    # Generation budgets from stored outputs only.
    generation_rows = []
    for experiment, path in GENERATION_FILES:
        if not path.exists():
            continue
        for _line, row in iter_jsonl(path):
            answer = str(row.get("answer") or row.get("deployment_output") or "")
            stop = row.get("stop_reason") or (row.get("generation_attempt") or {}).get("stop_reason")
            generated = row.get("generated_tokens_including_stop")
            if generated is None and row.get("generation_attempt"):
                generated = None
            early = row.get("early_eos")
            if early is None and row.get("generation_attempt"):
                early = row["generation_attempt"].get("early_eos")
            medium = row.get("medium") or row.get("format")
            generation_rows.append({
                "experiment": experiment,
                "arm": row.get("arm"),
                "model": ARM_004.get(row.get("arm"), row.get("arm")) if experiment.endswith("004-architecture-panel") else row.get("arm"),
                "variant": row.get("variant"),
                "medium": medium,
                "max_new_tokens": row.get("max_new_tokens"),
                "prompt_tokens": row.get("prompt_tokens"),
                "stop_reason": stop,
                "generated_tokens_including_stop": generated,
                "early_eos": early,
                "words": row.get("word_count") if row.get("word_count") is not None else words(answer),
                "latency_seconds": row.get("latency_seconds") or row.get("seconds"),
                "retrieval": row.get("retrieval"),
                "last_token_id": row.get("last_token_id"),
            })
    generation_summary = []
    grouped = defaultdict(list)
    for row in generation_rows:
        if row["generated_tokens_including_stop"] is None:
            continue
        key = (row["experiment"], row["model"], row["variant"], row["medium"], row["max_new_tokens"], row["retrieval"])
        grouped[key].append(row)
    authentic = {medium: [item["body_tokens"] for item in eligible if item["medium"] == medium] for medium in CLEAN}
    authentic_words = {medium: sorted(item["words"] for item in eligible if item["medium"] == medium) for medium in CLEAN}
    for medium in authentic:
        authentic[medium] = sorted(authentic[medium])

    def share_at_or_below(ordered: list[int], limit: int) -> float | None:
        if not ordered:
            return None
        return round(sum(value <= limit for value in ordered) / len(ordered), 6)

    for key, rows in sorted(grouped.items(), key=lambda item: item[0]):
        experiment, model, variant, medium, budget, retrieval = key
        tokens = [int(row["generated_tokens_including_stop"]) for row in rows]
        content_tokens = []
        for row in rows:
            count = int(row["generated_tokens_including_stop"])
            if row["stop_reason"] == "eos" and row.get("last_token_id") in (128009, None):
                content_tokens.append(max(0, count - 1))
            else:
                content_tokens.append(count)
        word_values = [int(row["words"]) for row in rows]
        stops = Counter(row["stop_reason"] for row in rows)
        early = sum(bool(row["early_eos"]) for row in rows)
        sentence_end = 0
        # Sentence-final is not stored; approximate from nothing here. Leave null.
        reference = authentic.get(medium) or []
        reference_words = authentic_words.get(medium) or []
        generation_summary.append({
            "experiment": experiment,
            "model": model,
            "variant": variant,
            "medium": medium,
            "retrieval": retrieval,
            "max_new_tokens": budget,
            "n": len(rows),
            "generated_tokens_including_stop": summarize(tokens),
            "estimated_content_tokens": summarize(content_tokens),
            "words": summarize(word_values),
            "stop_counts": dict(stops),
            "natural_eot_rate": round(stops.get("eos", 0) / len(rows), 6),
            "token_cap_rate": round(stops.get("length", 0) / len(rows), 6),
            "stored_early_eos_rate": round(early / len(rows), 6),
            "mean_latency_seconds": round(statistics.fmean([row["latency_seconds"] for row in rows if row["latency_seconds"]]), 3) if any(row["latency_seconds"] for row in rows) else None,
            "authentic_body_token_p50": percentile(reference, 50),
            "share_of_authentic_body_tokens_within_budget": share_at_or_below(reference, int(budget) - 1) if budget and reference else None,
            "median_generated_over_authentic_p50": round(statistics.median(content_tokens) / percentile(reference, 50), 4) if reference and percentile(reference, 50) else None,
            "median_words_over_authentic_p50": round(statistics.median(word_values) / percentile(reference_words, 50), 4) if reference_words and percentile(reference_words, 50) else None,
        })

    ceilings = {}
    for medium, ordered in authentic.items():
        prompt_values = sorted(item["prompt_tokens"] for item in eligible if item["medium"] == medium and item.get("prompt_tokens"))
        word_ordered = authentic_words[medium]
        ceilings[medium] = {
            "n": len(ordered),
            "body_tokens": summarize(ordered),
            "words": summarize(word_ordered),
            "prompt_tokens": summarize(prompt_values),
        }
        for label, quantile in (("p50", 50), ("p75", 75), ("p90", 90), ("p95", 95), ("p99", 99), ("max", None)):
            body_limit = ordered[-1] if label == "max" else percentile(ordered, quantile)
            new_token_ceiling = body_limit + 1
            ceilings[medium][f"ceiling_body_plus_eot_{label}"] = {
                "body_tokens": body_limit,
                "max_new_tokens": new_token_ceiling,
                "authentic_documents_accommodated": share_at_or_below(ordered, body_limit),
                "required_context_at_p95_prompt": (percentile(prompt_values, 95) or 0) + new_token_ceiling,
            }

    exposure = {
        "execution_rows": len(execution),
        "distinct_source_documents": len(by_source),
        "rows_by_task": dict(task_rows),
        "supervised_tokens_by_task": dict(task_supervised),
        "supervised_tokens_total": sum(task_supervised.values()),
        "visits_per_source_document": dict(multiplicity),
        "task_combinations": {("+".join(key) if key else "none"): value for key, value in task_set_counts.items()},
        "complete_rows_matching_parent_text": sum(item["same_as_parent_text"] for item in fragment_compare if item["task"] in ("complete_article", "complete_short")),
        "opening_rows": sum(item["task"] == "opening" for item in fragment_compare),
        "continuation_rows": sum(item["task"] == "continuation" for item in fragment_compare),
        "opening_span_is_full_parent": sum(item["task"] == "opening" and item["span_covers_parent"] for item in fragment_compare),
        "continuation_span_is_full_parent": sum(item["task"] == "continuation" and item["span_covers_parent"] for item in fragment_compare),
        "admitted_train_blogs_with_boundary_pair": derive_ok,
        "admitted_train_blogs_without_boundary_pair": len(derive_fail),
        "duplicate_normalized_bodies": {
            medium: sum(1 for (kind, _digest), owners in hash_owners.items() if kind == medium and len(owners) > 1)
            for medium in CLEAN
        },
        "duplicate_extra_rows": {
            medium: sum(len(owners) - 1 for (kind, _digest), owners in hash_owners.items() if kind == medium and len(owners) > 1)
            for medium in CLEAN
        },
    }

    metadata_inventory = {}
    for medium, (rel, field) in CLEAN.items():
        key_counts = Counter()
        nonempty = Counter()
        n = 0
        for _line, row in iter_jsonl(ROOT / rel):
            n += 1
            for key, value in row.items():
                key_counts[key] += 1
                if value not in (None, "", [], {}):
                    nonempty[key] += 1
        metadata_inventory[medium] = {"rows": n, "keys": dict(key_counts), "nonempty": dict(nonempty)}

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokenizer": {
            "path": str(TOKENIZER),
            "tokenizer_json_sha256": tokenizer_digest,
            "repo": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
            "revision_recorded_in_pins": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
            "eot_id": eot,
            "capacity": CAPACITY,
            "percentile_method": "nearest rank, ceil(p/100*n)-1, same helper as EXP-20261108-011",
            "std": "population standard deviation",
            "word_count": "whitespace split, same floor as the cleaned-source builder",
            "body_tokens": "Llama 3.1 tokenizer, add_special_tokens=False, document text only",
            "chat_tokens": "apply_chat_template user+assistant, default Llama 3.1 system block, add_special_tokens=False on the rendered string",
        },
        "source_hashes": source_hashes,
        "admitted_documents_sha256": sha256_file(admitted_path),
        "execution_dataset_sha256": sha256_file(execution_path),
        "october_dataset_sha256": sha256_file(october_path),
        "counts": {
            "cleaned_rows": {medium: sum(item["medium"] == medium for item in docs.values()) for medium in CLEAN},
            "eligible_rows": {medium: sum(item["medium"] == medium for item in eligible) for medium in CLEAN},
            "admitted": {medium: sum(item["medium"] == medium and item["admitted"] for item in eligible) for medium in CLEAN},
            "admitted_by_split": {
                split: {medium: sum(item["medium"] == medium and item.get("split") == split for item in eligible) for medium in CLEAN}
                for split in ("train", "validation", "test")
            },
        },
        "anomalies": dict(anomalies),
        "context_exceptions": exceptions,
        "decode_sample_failures": decode_failures,
        "proposed_instruction_checks": {
            "n": len(proposed_checks),
            "failures": [item for item in proposed_checks if not item["fits_16384"]],
            "delta": summarize([item["delta"] for item in proposed_checks]),
            "examples": proposed_checks[:12],
        },
        "exposure": exposure,
        "ceilings": ceilings,
        "generation_summary": generation_summary,
        "metadata_inventory": metadata_inventory,
        "october_source_documents": len(october_groups),
        "october_rows": october_rows,
    }
    (OUT / "metrics" / "length_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = OUT / "CORPUS_LENGTH_DISTRIBUTIONS.csv"
    fieldnames = ["population", "format", "subset", "metric", "n", "total", "mean", "std_population", "min", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in distributions:
            writer.writerow({key: row.get(key) for key in fieldnames})
    (OUT / "metrics" / "generation_summary.json").write_text(json.dumps(generation_summary, indent=2), encoding="utf-8")
    print("wrote", csv_path, "distributions", len(distributions), "exceptions", len(exceptions), flush=True)


if __name__ == "__main__":
    main()
