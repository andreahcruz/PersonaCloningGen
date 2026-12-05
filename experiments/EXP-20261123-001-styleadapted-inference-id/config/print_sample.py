import json
from pathlib import Path

rows = [json.loads(line) for line in Path("experiments/EXP-20261123-001-styleadapted-inference-id/GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
wanted = {"development:00", "development:08", "development:16"}
arms = ["title_prompt", "identifier_instruction", "prefix_continuation", "noprefix_identifier", "checkpoint_identifier"]
for prompt_id in ["development:00", "development:08", "development:16"]:
    print("\n====", prompt_id)
    for arm in arms:
        row = next(item for item in rows if item["arm"] == arm and item["prompt_id"] == prompt_id)
        words = row["answer"].split()
        print(arm, row.get("stop_reason"), "words", len(words))
        print(" ".join(words[:70]))
