import json
from pathlib import Path

report = json.loads(Path(r"experiments/EXP-20261121-008-final-heldout/metrics/final_scores.json").read_text(encoding="utf-8"))
for stratum, arms in report["summary"].items():
    print("STRATUM", stratum)
    for arm, item in arms.items():
        print(
            arm,
            "n", item["n"],
            "eos", item["eos"],
            "length", item["length_stop"],
            "sentence_final", item["sentence_final"],
            "tokens", round(item["mean_tokens"], 1),
            "words", round(item["mean_words"], 1),
            "style", round(item["mean_full_style"], 3),
            "f200", None if item["mean_fixed_200_style"] is None else round(item["mean_fixed_200_style"], 3),
            "f200n", item["fixed_200_n"],
            "f400", None if item["mean_fixed_400_style"] is None else round(item["mean_fixed_400_style"], 3),
            "f400n", item["fixed_400_n"],
            "persp", round(item["mean_perspective"], 3),
            "topic", round(item["mean_topic_coverage"], 3),
            "rep", round(item["mean_repetition"], 4),
            "lex", round(item["mean_local_coherence"], 4),
            "cite", item["citation_drafts"],
            "tco", item["tco"],
            "pic", item["pic_twitter"],
            "http", item["http_url"],
        )
for stratum, metrics in report["paired"].items():
    print("PAIRED", stratum)
    for name, item in metrics.items():
        if item["mean_diff"] is None:
            print(name, "n", item["n"], "none", item.get("note"))
            continue
        print(
            name,
            "n", item["n"],
            "clusters", item["n_clusters"],
            "mean", round(item["mean_diff"], 3),
            "ci", round(item["ci_low"], 3) if item["ci_low"] is not None else None,
            round(item["ci_high"], 3) if item["ci_high"] is not None else None,
            "p", item["p_value"],
        )
