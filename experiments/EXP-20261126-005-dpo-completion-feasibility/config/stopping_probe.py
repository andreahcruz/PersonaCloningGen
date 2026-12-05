"""Stopping counts and a fragmentation probe on existing development drafts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance, style_features

GENS = [
    ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/generations.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/generations.jsonl",
]
ARMS = (
    "checkpoint_250", "original_dpo", "replay_step12", "replay_step24",
    "dataset_a_step24", "dataset_b_step24", "content_step12", "content_step24",
)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cap(row: dict):
    if row.get("hit_max_new_tokens") is not None:
        return bool(row["hit_max_new_tokens"])
    if row.get("generated_tokens") is None:
        return None
    return row["generated_tokens"] >= 2008


def cut_mid_sentence(text: str) -> str:
    words = text.split()
    if len(words) < 40:
        return text
    cut = words[: max(20, len(words) // 2)]
    if cut[-1][-1:] in ".!?":
        cut = cut[:-1]
    return " ".join(cut)


def main() -> None:
    by_key = {}
    for path in GENS:
        for row in rows(path):
            by_key.setdefault((row["arm"], row["prompt_id"]), row)
    stopping = {}
    for arm in ARMS:
        items = [row for (found, _), row in by_key.items() if found == arm]
        bucket = {"n": len(items), "empty": 0, "cap": 0, "eos_known": 0, "eos": 0, "sentence_final": 0, "substantive": 0, "noncap": 0, "noncap_final": 0}
        for row in items:
            answer = row.get("answer") or ""
            bucket["empty"] += not answer.strip()
            hit = cap(row)
            final = bool(answer.strip()) and sentence_final(answer)
            bucket["sentence_final"] += final
            if row.get("hit_eos") is not None:
                bucket["eos_known"] += 1
                bucket["eos"] += bool(row["hit_eos"])
            if hit:
                bucket["cap"] += 1
            elif hit is False:
                bucket["noncap"] += 1
                bucket["noncap_final"] += final
            words = len(answer.split())
            bucket["substantive"] += int(final and words >= 200 and hit is False)
        stopping[arm] = bucket
    blogs = load_reference_texts(40)["blog"]
    profile = reference_profile(blogs, STYLE_FEATURE_NAMES)
    reference_wps = profile["words_per_sentence"]
    drafts = [row for (arm, _), row in by_key.items() if arm == "checkpoint_250"]
    closer_cut = 0
    deltas = []
    for row in drafts:
        answer = row.get("answer") or ""
        if not answer.strip():
            continue
        full = style_distance(answer, profile)
        cut = style_distance(cut_mid_sentence(answer), profile)
        if full is None or cut is None:
            continue
        deltas.append(cut - full)
        closer_cut += cut < full
    payload = {
        "stopping": stopping,
        "eos_is_eot": True,
        "end_of_turn_separate_from_eos": False,
        "reference_words_per_sentence": reference_wps,
        "fragment_probe": {
            "n": len(deltas),
            "cut_closer": closer_cut,
            "mean_cut_minus_full": sum(deltas) / len(deltas) if deltas else None,
        },
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "stopping_and_style.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["fragment_probe"]), "wps", round(reference_wps["mean"], 2))
    for arm, bucket in stopping.items():
        print(arm, bucket)


if __name__ == "__main__":
    main()
