"""Score the development blogs. The style reference includes corpus text this adapter trained on."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))

from score_budget import mean, repetition, topic_overlap  # noqa: E402
from sentence_trim import plausible_ending  # noqa: E402


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grams(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z']+", text.lower())
    return {" ".join(words[index:index + 8]) for index in range(max(0, len(words) - 7))}


def main() -> None:
    from eval_tools.voice_fixed import fixed_length_distance
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    rows = load(EXP / "raw/blog_generations.jsonl")
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 drafts, found {len(rows)}")
    pack = build_reference_pack(
        load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls()
    )
    profile = ((pack.get("media") or {}).get("blog") or {}).get("style_profile") or {}
    generated_grams = {row["arm"] + "|" + row["id"]: grams(row["answer"]) for row in rows}
    wanted = set().union(*generated_grams.values())
    copied = defaultdict(int)
    for line in (EXP / "FROZEN_TRAINING_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        body = json.loads(line)["output"]
        for gram in grams(body) & wanted:
            for key, values in generated_grams.items():
                if gram in values:
                    copied[key] += 1
    scored = []
    for row in rows:
        answer = row["answer"]

        def distance(text: str) -> float | None:
            return style_distance(text, profile)

        fixed, excerpt = fixed_length_distance(answer, 200, distance)
        key = row["arm"] + "|" + row["id"]
        item = {
            "arm": row["arm"],
            "id": row["id"],
            "stop_reason": row.get("stop_reason"),
            "tokens": row.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)),
            "plausible_ending": bool(plausible_ending(answer)),
            "full_style_distance": style_distance(answer, profile),
            "fixed_200_style_distance": fixed,
            "repetition": repetition(answer),
            "topic_overlap": topic_overlap(row["topic"], answer),
            "copied_8grams": copied[key],
            "first_person": len(re.findall(r"\b(I|I've|I'm|my)\b", answer)),
        }
        scored.append(item)
    summary = {}
    for arm in ("instruct", "checkpoint_250", "all_blog"):
        items = [item for item in scored if item["arm"] == arm]
        summary[arm] = {
            "n": len(items),
            "eos": sum(item["stop_reason"] == "eos" for item in items),
            "sentence_final": sum(item["sentence_final"] for item in items),
            "plausible_ending": sum(item["plausible_ending"] for item in items),
            "mean_words": mean(item["words"] for item in items),
            "mean_tokens": mean(item["tokens"] for item in items),
            "mean_full_style": mean(item["full_style_distance"] for item in items),
            "mean_fixed_200_style": mean(item["fixed_200_style_distance"] for item in items),
            "mean_repetition": mean(item["repetition"] for item in items),
            "mean_topic_overlap": mean(item["topic_overlap"] for item in items),
            "copied_8grams": sum(item["copied_8grams"] for item in items),
            "mean_first_person": mean(item["first_person"] for item in items),
        }
    (EXP / "metrics/blog_generation.json").write_text(json.dumps({"summary": summary, "rows": scored}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
