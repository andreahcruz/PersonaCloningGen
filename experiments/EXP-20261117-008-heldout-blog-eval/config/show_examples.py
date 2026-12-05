"""Print a pre-specified pair and the first citation and truncation contrasts."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "PAIRED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by = {(row["arm"], row["prompt_id"]): row for row in rows}
scores = json.loads((EXP / "metrics/paired_scores.json").read_text(encoding="utf-8"))
scored = {(row["arm"], row["prompt_id"]): row for row in scores["rows"]}

def show(prompt_id: str) -> None:
    print("=" * 20, prompt_id, by[("checkpoint_250", prompt_id)]["title"][:110])
    for arm in ("checkpoint_250", "all_blog"):
        row = by[(arm, prompt_id)]
        item = scored[(arm, prompt_id)]
        text = row["answer"]
        print(arm, row["stop_reason"], item["words"], "sent", item["sentence_final"], "cite", item["citation_any"], "src8", item["source_8grams"])
        print(text[:450].replace("\n", " "))
        print(" ... ")
        print(text[-280].replace("\n", " "))
        print()

show("dear_saastr_01")
show("conventional_01")
for prompt_id in sorted({row["prompt_id"] for row in rows if row["stratum"] == "conventional"}):
    a = by[("checkpoint_250", prompt_id)]
    b = by[("all_blog", prompt_id)]
    if a["stop_reason"] != "eos" and b["stop_reason"] == "eos":
        show(prompt_id)
        break
for prompt_id in sorted({row["prompt_id"] for row in rows}):
    if scored[("all_blog", prompt_id)]["tco"] or scored[("checkpoint_250", prompt_id)]["pic_twitter"]:
        show(prompt_id)
        break
