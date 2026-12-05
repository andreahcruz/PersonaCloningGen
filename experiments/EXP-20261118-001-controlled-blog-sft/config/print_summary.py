"""Print the numbers the result notes need."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
report = json.loads((EXP / "metrics/validation_scores.json").read_text(encoding="utf-8"))
arms = ["checkpoint_250", "step-50", "step-100", "step-150", "step-200", "step-215"]
for stratum in ("dear_saastr", "conventional"):
    print("STRATUM", stratum)
    for arm in arms:
        row = report["arms"][stratum][arm]
        print(
            arm,
            "style", round(row["mean_full_style"], 3),
            "fixed", None if row["mean_fixed_200_style"] is None else round(row["mean_fixed_200_style"], 3),
            "persp", round(row["mean_perspective"], 3),
            "topic", round(row["mean_topic_coverage"], 3),
            "eos", row["eos"],
            "sent", row["sentence_final"],
            "dear", row["dear_open"],
            "words", round(row["mean_words"], 1),
            "cite", row["citation_drafts"],
            "copy", row["source_copy_drafts"],
            "rep", round(row["mean_repetition"], 4),
            "fp", round(row["mean_first_person"], 1),
            "nums", round(row["mean_numbers_not_in_title"], 1),
            "paras", round(row["mean_paragraphs"], 1),
        )
losses = []
seen = set()
for line in (EXP / "metrics/step_memory.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("loss") is None or row["step"] in seen:
        continue
    seen.add(row["step"])
    losses.append((row["step"], row["loss"]))
print("logged_steps", len(losses), "mean", round(sum(loss for _step, loss in losses) / len(losses), 3))
for label, lo, hi in (("1-50", 1, 50), ("51-100", 51, 100), ("101-150", 101, 150), ("151-215", 151, 215)):
    group = [loss for step, loss in losses if lo <= step <= hi]
    print(label, len(group), round(sum(group) / len(group), 3))
