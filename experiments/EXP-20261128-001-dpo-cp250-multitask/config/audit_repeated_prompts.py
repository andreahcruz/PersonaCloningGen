"""Audit repeated prompts and rejection independence. Does not print response text."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BLOG_PAIRS = ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/pairs.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 5137
SEED = 2984000


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def norm(text: str) -> str:
    return " ".join((text or "").split())


def digest(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()


def prefix(text: str, count: int = 12) -> str:
    words = norm(text).casefold().split()
    return " ".join(words[:count])


def grams(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = norm(text).casefold().split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def distribution(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    def at(fraction: float) -> int:
        return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]
    return {"n": len(ordered), "min": ordered[0], "p50": at(0.5), "p90": at(0.9), "max": ordered[-1]}


def near_duplicate_rows(texts: list[str]) -> int:
    """Rows that share an 8-gram Jaccard of at least 0.8 with an earlier row."""
    stored = []
    involved = set()
    for index, text in enumerate(texts):
        current = grams(text)
        for prior, previous in stored:
            union = current | previous
            if not union:
                continue
            if len(current & previous) / len(union) >= 0.8:
                involved.add(index)
                involved.add(prior)
                break
        stored.append((index, current))
    return len(involved)


def completion_tokens(tokenizer, prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = LIMIT - len(prompt_ids)
    kept = answer_ids[:room]
    truncated = len(answer_ids) > len(kept)
    return {
        "completion_tokens": len(kept),
        "raw_answer_tokens_plus_eos": len(answer_ids),
        "truncated": truncated,
        "ends_with_eot": bool(kept) and kept[-1] == tokenizer.eos_token_id and not truncated,
    }


def main() -> None:
    examples = list(read_jsonl(EXP / "raw/examples.jsonl"))
    if len(examples) != 4000:
        raise SystemExit(f"expected 4000 examples, found {len(examples)}")
    generated = {row["id"]: row for row in read_jsonl(EXP / "raw/rejected_generated.jsonl")}
    blog_stop = {}
    for row in read_jsonl(BLOG_PAIRS):
        blog_stop[(row["prompt"].strip(), row["chosen"].strip())] = row.get("rejection_stop_reason")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    chat_cache = {}

    def chat(prompt: str) -> str:
        if prompt not in chat_cache:
            chat_cache[prompt] = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
        return chat_cache[prompt]

    by_task = defaultdict(list)
    for row in examples:
        by_task[row["task_key"]].append(row)
    report = {
        "examples": 4000,
        "generation": {
            "decoding": "sampled",
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "seed_formula": "2984000 + training-slice position; retry adds 1000003",
            "seed_depends_on_prompt": False,
            "greedy": False,
            "note": "Each row receives its own seed from its position in the executed training slice. Identical prompts therefore do not share a seed. torch.manual_seed is set before each sample. This is not greedy decoding, and a later GPU run is not claimed to be bit-identical.",
        },
        "tasks": {},
    }
    for task, rows in sorted(by_task.items()):
        prompts = [row["prompt"] for row in rows]
        chosen = [row["chosen"] for row in rows]
        seeds = [SEED + int(row["position"]) for row in rows]
        prompt_to_seeds = defaultdict(set)
        for row, seed in zip(rows, seeds):
            prompt_to_seeds[digest(row["prompt"])].add(seed)
        rejected = []
        rejected_ready = []
        stops = Counter()
        chosen_tokens = []
        rejected_tokens = []
        chosen_trunc = 0
        rejected_trunc = 0
        chosen_eot = 0
        rejected_eot = 0
        for row in rows:
            rendered = chat(row["prompt"])
            chosen_pack = completion_tokens(tokenizer, rendered, row["chosen"])
            chosen_tokens.append(chosen_pack["completion_tokens"])
            chosen_trunc += int(chosen_pack["truncated"])
            chosen_eot += int(chosen_pack["ends_with_eot"])
            text = None
            if row["id"] in generated:
                source = generated[row["id"]]
                text = source.get("rejected") or ""
                stops[source.get("stop_reason") or "missing"] += 1
            elif row.get("reused_rejected"):
                text = row["reused_rejected"]
                stops[blog_stop.get((row["prompt"].strip(), row["chosen"].strip()), "reused_stop_missing")] += 1
            if text is None:
                stops["not_yet_generated"] += 1
                continue
            rejected.append(text)
            rejected_ready.append(row["id"])
            rejected_pack = completion_tokens(tokenizer, rendered, text)
            rejected_tokens.append(rejected_pack["completion_tokens"])
            rejected_trunc += int(rejected_pack["truncated"])
            rejected_eot += int(rejected_pack["ends_with_eot"])
        exact_chosen = Counter(digest(text) for text in chosen)
        exact_rejected = Counter(digest(text) for text in rejected)
        prefix_rejected = Counter(prefix(text) for text in rejected)
        shared_seed_prompts = sum(1 for values in prompt_to_seeds.values() if len(values) != len(rows) and False)
        del shared_seed_prompts
        prompts_with_shared_seed = sum(1 for values in prompt_to_seeds.values() if len(values) < sum(digest(row["prompt"]) == digest(prompt) for row, prompt in []))
        del prompts_with_shared_seed
        colliding_seed_prompts = 0
        for prompt_hash, used in prompt_to_seeds.items():
            members = sum(1 for row in rows if digest(row["prompt"]) == prompt_hash)
            if len(used) != members:
                colliding_seed_prompts += 1
        near = near_duplicate_rows(rejected) if rejected and len({digest(row["prompt"]) for row in rows}) == 1 else None
        exact_rejected_extra = sum(count - 1 for count in exact_rejected.values() if count > 1)
        prefix_extra = sum(count - 1 for count in prefix_rejected.values() if count > 1)
        report["tasks"][task] = {
            "rows": len(rows),
            "unique_prompts": len({digest(text) for text in prompts}),
            "unique_chosen": len(exact_chosen),
            "unique_prompt_chosen_pairs": len({digest(row["prompt"] + "\n" + row["chosen"]) for row in rows}),
            "rejected_available": len(rejected),
            "unique_rejected_available": len(exact_rejected),
            "exact_duplicate_rejected_rows": exact_rejected_extra,
            "exact_duplicate_rejected_rate": round(exact_rejected_extra / len(rejected), 4) if rejected else None,
            "shared_12_word_prefix_extra_rows": prefix_extra,
            "near_duplicate_jaccard_0_8_rows": near,
            "near_duplicate_rate": round(near / len(rejected), 4) if near is not None and rejected else None,
            "near_duplicate_scope": "pairwise 8-gram Jaccard within the one shared prompt" if near is not None else "not computed until the task has one measured prompt group and its rejections",
            "distinct_seeds": len(set(seeds)),
            "prompts_whose_rows_do_not_each_have_a_distinct_seed": colliding_seed_prompts,
            "chosen_completion_tokens": distribution(chosen_tokens),
            "rejected_completion_tokens": distribution(rejected_tokens),
            "chosen_truncated_at_5137": chosen_trunc,
            "chosen_ends_with_eot": chosen_eot,
            "rejected_truncated_at_5137": rejected_trunc,
            "rejected_ends_with_eot": rejected_eot,
            "stop_reasons": dict(stops),
            "token_cap_rate_among_known_stops": round(stops.get("token_cap", 0) / max(1, len(rows) - stops.get("not_yet_generated", 0)), 4) if len(rows) != stops.get("not_yet_generated", 0) else None,
        }
    missing = sum(item["rows"] - item["rejected_available"] for item in report["tasks"].values())
    report["rejected_rows_still_missing"] = missing
    report["status"] = "complete" if missing == 0 else "partial_rejections_still_generating"
    destination = EXP / "metrics/repeated_prompt_audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "missing": missing,
        "tasks": {key: {name: value[name] for name in (
            "rows", "unique_prompts", "unique_chosen", "rejected_available", "unique_rejected_available",
            "exact_duplicate_rejected_rate", "near_duplicate_rate", "token_cap_rate_among_known_stops",
            "chosen_truncated_at_5137", "chosen_ends_with_eot",
        )} for key, value in report["tasks"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
