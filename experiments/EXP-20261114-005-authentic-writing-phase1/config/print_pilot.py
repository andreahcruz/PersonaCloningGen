import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "raw" / "prompt_pilot_generations.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(rows), "adapters", {row["adapter_sha256"][:12] for row in rows})
for row in rows:
    print(
        f"{row['id']:28} {row['stop_reason']:6} tok={row['generated_tokens_including_stop']:4} "
        f"words={row['words']:4} iqr={int(row['inside_authentic_iqr'])} "
        f"final={int(row['sentence_final'])} early={int(row['early_eos'])} "
        f"brief={row['brief_alignment']:.2f} spec={row['format_spec_score']['score']:.2f} "
        f"thr={row['thread_post_markers']} prompt_tok={row['prompt_tokens']}"
    )
