"""Score the paired held-out drafts. Does not generate."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TRAIN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
TRAIN_250 = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grams(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z']+", (text or "").lower())
    return {" ".join(words[index:index + 8]) for index in range(len(words) - 7)}


def repetition(text: str) -> float:
    words = (text or "").lower().split()
    if len(words) < 24:
        return 0.0
    spans = [" ".join(words[index:index + 8]) for index in range(len(words) - 7)]
    counts: dict[str, int] = {}
    for span in spans:
        counts[span] = counts.get(span, 0) + 1
    return sum(count - 1 for count in counts.values() if count > 1) / len(spans)


def citations(text: str) -> dict:
    return {
        "tco": len(re.findall(r"t\.co/", text or "", flags=re.I)),
        "pic_twitter": len(re.findall(r"pic\.twitter\.com", text or "", flags=re.I)),
        "jasonlk": len(re.findall(r"@jasonlk", text or "", flags=re.I)),
        "dated_signature": len(re.findall(r"(?im)^(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+20\d\d\s*$", text or "")),
        "classic_footer": len(re.findall(r"classic saastr", text or "", flags=re.I)),
    }


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main() -> None:
    sample = read_jsonl(EXP / "FROZEN_EVALUATION_SAMPLE.jsonl")
    drafts = read_jsonl(EXP / "PAIRED_GENERATIONS.jsonl")
    if len(drafts) != 160:
        raise RuntimeError(f"expected 160 drafts, found {len(drafts)}")
    eligible = read_jsonl(EXP / "raw/eligible_heldout.jsonl")
    line_of = {}
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog":
            line_of[row["id"]] = row["source_line"]
    cleaned = {}
    for index, row in enumerate(read_jsonl(CLEAN), start=1):
        cleaned[index] = row
    body_of = {row["id"]: (cleaned[line_of[row["id"]]].get("content") or "") for row in eligible}
    profiles = {}
    for stratum in ("dear_saastr", "conventional"):
        texts = [body_of[row["id"]] for row in eligible if row["stratum"] == stratum and not row["in_generation_sample"]]
        profiles[stratum] = {
            "style": reference_profile(texts, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
            "n": len(texts),
        }
    wanted = {}
    rows = []
    by_key = {}
    for draft in drafts:
        answer = draft["answer"]
        stratum = draft["stratum"]
        style_profile = profiles[stratum]["style"]
        perspective_profile = profiles[stratum]["perspective"]

        def distance(text: str, profile=style_profile) -> float | None:
            return style_distance(text, profile)

        fixed, _excerpt = fixed_length_distance(answer, 200, distance)
        source = body_of[draft["source_id"]]
        source_hits = grams(answer) & grams(source)
        flags = citations(answer)
        item = {
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "source_id": draft["source_id"],
            "stratum": stratum,
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style_profile),
            "fixed_200_style": fixed,
            "perspective": style_distance(answer, perspective_profile),
            "repetition": repetition(answer),
            "source_8grams": len(source_hits),
            "first_person": len(re.findall(r"\b(I|I've|I'm|my|we|our)\b", answer)),
            "citation_any": any(flags.values()),
            **flags,
        }
        rows.append(item)
        by_key[(item["arm"], item["prompt_id"])] = item
        for gram in grams(answer):
            wanted.setdefault(gram, set()).add((item["arm"], item["prompt_id"]))
    train_hits = defaultdict(int)
    for path in (TRAIN, TRAIN_250):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            output = json.loads(line).get("output") or ""
            for gram in grams(output) & set(wanted):
                for key in wanted[gram]:
                    train_hits[key] += 1
    for item in rows:
        item["training_8gram_visits"] = train_hits[(item["arm"], item["prompt_id"])]
    paired = []
    for prompt in sample:
        left = by_key[("checkpoint_250", prompt["prompt_id"])]
        right = by_key[("all_blog", prompt["prompt_id"])]
        def gap(name: str):
            if left[name] is None or right[name] is None:
                return None
            return right[name] - left[name]

        paired.append({
            "prompt_id": prompt["prompt_id"],
            "stratum": prompt["stratum"],
            "style": gap("full_style"),
            "fixed_200_style": gap("fixed_200_style"),
            "perspective": gap("perspective"),
            "words": gap("words"),
            "sentence_final": int(right["sentence_final"]) - int(left["sentence_final"]),
            "citation": int(right["citation_any"]) - int(left["citation_any"]),
            "source_8grams": gap("source_8grams"),
        })
    comparisons = {}
    for stratum in ("dear_saastr", "conventional", "pooled"):
        group = paired if stratum == "pooled" else [row for row in paired if row["stratum"] == stratum]
        comparisons[stratum] = {
            name: summarize_paired([row[name] for row in group if row[name] is not None], seed=298)
            for name in ("style", "fixed_200_style", "perspective", "words", "sentence_final", "citation", "source_8grams")
        }
    arms = {}
    for stratum in ("dear_saastr", "conventional"):
        arms[stratum] = {}
        for arm in ("checkpoint_250", "all_blog"):
            items = [row for row in rows if row["stratum"] == stratum and row["arm"] == arm]
            arms[stratum][arm] = {
                "n": len(items),
                "eos": sum(row["stop_reason"] == "eos" for row in items),
                "sentence_final": sum(row["sentence_final"] for row in items),
                "mean_words": mean(row["words"] for row in items),
                "mean_tokens": mean(row["tokens"] for row in items),
                "mean_full_style": mean(row["full_style"] for row in items),
                "mean_fixed_200_style": mean(row["fixed_200_style"] for row in items),
                "mean_perspective": mean(row["perspective"] for row in items),
                "mean_repetition": mean(row["repetition"] for row in items),
                "citation_drafts": sum(row["citation_any"] for row in items),
                "tco": sum(row["tco"] for row in items),
                "pic_twitter": sum(row["pic_twitter"] for row in items),
                "jasonlk": sum(row["jasonlk"] for row in items),
                "dated_signature": sum(row["dated_signature"] for row in items),
                "classic_footer": sum(row["classic_footer"] for row in items),
                "source_8gram_drafts": sum(row["source_8grams"] > 0 for row in items),
                "mean_source_8grams": mean(row["source_8grams"] for row in items),
                "training_8gram_drafts": sum(row["training_8gram_visits"] > 0 for row in items),
                "mean_first_person": mean(row["first_person"] for row in items),
            }
    source_flags = {stratum: citations("\n".join(body_of[row["id"]] for row in sample if row["stratum"] == stratum)) for stratum in ("dear_saastr", "conventional")}
    payload = {
        "reference_n": {stratum: profiles[stratum]["n"] for stratum in profiles},
        "arms": arms,
        "paired_all_blog_minus_checkpoint_250": comparisons,
        "authentic_reference_citation_counts": source_flags,
        "rows": rows,
    }
    (EXP / "metrics/paired_scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reference_n": payload["reference_n"], "arms": arms, "paired": comparisons}, indent=2))


if __name__ == "__main__":
    main()
