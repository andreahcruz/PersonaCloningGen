"""Existing October and local-coherence functions on the 48 matched drafts.

Does not edit those functions. Does not read the frozen test. Does not
combine the measures into one quality score.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261121-006-base-vs-checkpoint250/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261120-001-style-first-panel/config"))
from existing_metrics import profiles, load_suite  # noqa: E402
from panel import local_coherence  # noqa: E402
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import style_distance  # noqa: E402

SNAPSHOT = Path(
    r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
)
WORD = __import__("re").compile(r"\S+")


def words(text: str) -> list[str]:
    return WORD.findall(text or "")


def prefix_words(text: str, count: int) -> str | None:
    tokens = words(text)
    if len(tokens) < count:
        return None
    return " ".join(tokens[:count])


def measures(suite, built, text: str, stratum: str, title: str) -> dict:
    if not text:
        return {}
    fixed200, _ = fixed_length_distance(text, 200, lambda piece, stratum=stratum: style_distance(piece, built[stratum]["style"]))
    fixed400, _ = fixed_length_distance(text, 400, lambda piece, stratum=stratum: style_distance(piece, built[stratum]["style"]))
    return {
        "words": len(words(text)),
        "full_style": style_distance(text, built[stratum]["style"]),
        "fixed_200_style": fixed200,
        "fixed_400_style": fixed400,
        "perspective": style_distance(text, built[stratum]["perspective"]),
        "topic_coverage": suite.topic_coverage(title, text),
        "repetition": suite.repetition(text),
        "local_coherence": local_coherence(text),
        "sentence_final": bool(sentence_final(text)),
    }


def main() -> None:
    from transformers import AutoTokenizer

    suite = load_suite()
    built = profiles(suite)
    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    rows = [json.loads(line) for line in (EXP / "MATCHED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 48:
        raise SystemExit(f"expected 48 drafts, found {len(rows)}")
    scored = []
    for row in rows:
        text = row["answer"]
        stratum = row["stratum"]
        title = row["title"]
        spans = {
            "full": text,
            "first_200_words": prefix_words(text, 200),
            "first_400_words": prefix_words(text, 400),
            "first_500_tokens": tokenizer.decode(row["generated_token_ids"][:500], skip_special_tokens=True).strip(),
        }
        if row["generated_tokens_including_stop"] <= 500:
            spans["after_500_tokens"] = None
        else:
            spans["after_500_tokens"] = tokenizer.decode(row["generated_token_ids"][500:], skip_special_tokens=True).strip()
        record = {
            "arm": row["arm"],
            "panel_index": row["panel_index"],
            "source_id": row["source_id"],
            "stratum": stratum,
            "seed": row["seed"],
            "stop_reason": row["stop_reason"],
            "generated_tokens_including_stop": row["generated_tokens_including_stop"],
            "sentence_final_full": bool(sentence_final(text)),
        }
        for name, span in spans.items():
            record[name] = measures(suite, built, span, stratum, title) if span else None
        scored.append(record)
    paired = []
    by_key = {(row["arm"], row["panel_index"], row["seed"]): row for row in scored}
    names = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "repetition", "local_coherence")
    for span in ("full", "first_200_words", "first_400_words", "first_500_tokens"):
        for metric in names:
            diffs = []
            clusters = []
            for row in scored:
                if row["arm"] != "checkpoint_250":
                    continue
                other = by_key[("base", row["panel_index"], row["seed"])]
                left = (other.get(span) or {}).get(metric)
                right = (row.get(span) or {}).get(metric)
                if left is None or right is None:
                    continue
                if isinstance(left, bool) or isinstance(right, bool):
                    continue
                diffs.append(right - left)
                clusters.append(row["source_id"])
            paired.append(
                {
                    "span": span,
                    "metric": metric,
                    "contrast": "checkpoint_250 minus base",
                    **summarize_paired(diffs, clusters, seed=298),
                }
            )
    out = {
        "n": len(scored),
        "reference_counts": {key: built[key]["n"] for key in built},
        "rows": scored,
        "paired_checkpoint_minus_base": paired,
    }
    path = EXP / "metrics" / "panel_distances.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("scored", len(scored))
    for item in paired:
        if item["metric"] in {"full_style", "perspective", "local_coherence", "fixed_200_style"} and item["span"] in {"full", "first_200_words", "first_500_tokens"}:
            print(item["span"], item["metric"], item["n"], item["mean_diff"], item["ci_low"], item["ci_high"])


if __name__ == "__main__":
    main()
