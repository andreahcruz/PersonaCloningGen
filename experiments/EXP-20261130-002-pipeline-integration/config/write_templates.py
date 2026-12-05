"""Write the prompt-template record from stored renders. Does not generate."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
runs = [json.loads(line) for line in (EXP / "raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
examples = {}
hashes = []
for row in runs:
    if not row.get("rendered_prompt"):
        continue
    hashes.append({"key": row["key"], "prompt_sha256": row.get("prompt_sha256"), "placement": row.get("placement"), "prompt_tokens": row.get("prompt_tokens")})
    if row["key"] in {
        "compatibility:development:00:before",
        "compatibility:development:00:system",
        "compatibility:development:00:notes",
        "component:development:00:persona",
        "component:development:00:format",
        "component:development:00:dense",
        "component:development:00:lightrag",
        "combined:development:00",
    }:
        examples[row["key"]] = {
            "messages": row.get("messages"),
            "rendered_prompt": row.get("rendered_prompt"),
            "prompt_sha256": row.get("prompt_sha256"),
            "prompt_tokens": row.get("prompt_tokens"),
        }
payload = {
    "canonical_instruction": "Write a blog post in the style of Jason Lemkin about: {title}",
    "canonical_messages": [{"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: {title}"}],
    "deviations": {
        "before": "One user message. Context, a blank line, then the original instruction. The user turn ends on the instruction.",
        "system": "The context is a system message. The user message is only the original instruction. The Llama 3.1 template still inserts its date preamble and places the supplied system text after that preamble.",
        "notes": "One user message. Deterministic sentence notes from the same excerpt, a blank line, then the original instruction.",
    },
    "frozen_for_component_pilot": "system",
    "component_sections": ["persona summary", "format spec", "factual excerpts", "source-supported relationships"],
    "combined_headers": ["PERSONA", "FORMAT", "factual excerpt wrapper", "SOURCE-SUPPORTED RELATIONSHIPS when it fits"],
    "chat_template_notes": [
        "add_generation_prompt is true. The render ends with the assistant header and no assistant text.",
        "The closeout tokenizer call adds a second begin-of-text token. This pilot uses that same call.",
        "EOS ids stay 128001, 128008, and 128009. No minimum length."
    ],
    "examples": examples,
    "prompt_hashes": hashes,
    "full_renders": "experiments/EXP-20261130-002-pipeline-integration/raw/runs.jsonl",
}
(ROOT / "research_campaign/CONTEXT_PROMPT_TEMPLATES.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"examples": list(examples), "hashes": len(hashes)}, indent=2))
