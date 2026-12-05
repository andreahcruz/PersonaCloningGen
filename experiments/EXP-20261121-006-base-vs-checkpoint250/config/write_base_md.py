import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw" / "base_generations.jsonl").read_text(encoding="utf-8").splitlines()]
parts = [
    "# Base-model generations",
    "",
    "Base model only: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. No LoRA adapter. Same prompts, seeds, temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2,008-token cap as the saved checkpoint-250 production drafts. Retrieval, persona, and format specification were off. The chat template and Unsloth 4-bit generate path match `checkpoint250_pipeline.complete`.",
    "",
    "Checkpoint 250 was not regenerated.",
    "",
]
for number, row in enumerate(rows, start=1):
    topic = row["instruction"].split("about: ", 1)[1]
    parts.extend(
        [
            f"## {number}. {topic}",
            "",
            f"- Record id: `{row['id']}`",
            "- Model: base Llama 3.1 8B Instruct, no adapter",
            f"- Snapshot: `{row['base_model_snapshot']}`",
            f"- Seed: {row['seed']}",
            f"- Generated tokens, including the stop token: {row['generated_tokens_including_stop']}",
            f"- Stop reason: {row['stop_reason']}",
            "",
            row["answer"],
            "",
        ]
    )
out = EXP / "BASE_MODEL_GENERATIONS.md"
out.write_text("\n".join(parts), encoding="utf-8")
print(out, "chars", out.stat().st_size)
