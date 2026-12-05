"""Score Konen lambda 1.0 against the copied unsteered drafts.

Does not edit the October functions and does not read the frozen test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261121-006-base-vs-checkpoint250/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261120-001-style-first-panel/config"))
from existing_metrics import load_suite, profiles  # noqa: E402
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import style_distance  # noqa: E402
from panel import local_coherence  # noqa: E402

WORD = __import__("re").compile(r"\S+")


def main() -> None:
    suite = load_suite()
    built = profiles(suite)
    rows = [json.loads(line) for line in (EXP / "GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        text = row["answer"]
        stratum = row["stratum"]
        fixed200, _ = fixed_length_distance(text, 200, lambda piece, stratum=stratum: style_distance(piece, built[stratum]["style"]))
        fixed400, _ = fixed_length_distance(text, 400, lambda piece, stratum=stratum: style_distance(piece, built[stratum]["style"]))
        flags = suite.citation_flags(text)
        scored.append({
            "arm": row["arm"],
            "panel_index": row["panel_index"],
            "group_id": row["group_id"],
            "stratum": stratum,
            "stop_reason": row["stop_reason"],
            "tokens": row["generated_tokens_including_stop"],
            "words": len(WORD.findall(text or "")),
            "full_style": style_distance(text, built[stratum]["style"]),
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400,
            "perspective": style_distance(text, built[stratum]["perspective"]),
            "topic_coverage": suite.topic_coverage(row["title"], text),
            "lexical_overlap": local_coherence(text),
            "sentence_final": bool(sentence_final(text)),
            "citation": bool(flags["http_url"] or flags["tco"] or flags["pic_twitter"]),
        })
    by_key = {(row["arm"], row["panel_index"]): row for row in scored}
    paired = []
    names = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "tokens", "lexical_overlap")
    for arm, control in (("base_konen", "base_none"), ("checkpoint_250_konen", "checkpoint_250_none")):
        for metric in names:
            diffs, clusters = [], []
            for row in scored:
                if row["arm"] != arm:
                    continue
                other = by_key[(control, row["panel_index"])]
                if row[metric] is None or other[metric] is None:
                    continue
                diffs.append(row[metric] - other[metric])
                clusters.append(row["group_id"])
            paired.append({"arm": arm, "metric": metric, "contrast": f"{arm} minus {control}", **summarize_paired(diffs, clusters, seed=298)})
    out = {"n": len(scored), "rows": scored, "paired": paired}
    path = EXP / "metrics" / "pilot_scores.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("scored", len(scored))
    for item in paired:
        if item["metric"] in {"full_style", "perspective", "topic_coverage", "words"}:
            print(item["arm"], item["metric"], item["n"], item.get("mean_diff"), item.get("ci_low"), item.get("ci_high"))


if __name__ == "__main__":
    main()
