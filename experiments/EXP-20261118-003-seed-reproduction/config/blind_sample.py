"""Blind reading of six prompts chosen by file position, not by score."""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
IDS = [
    "validation_dear_saastr_01",
    "validation_conventional_17",
    "linkedin_01",
    "linkedin_09",
    "x_01",
    "x_09",
]


def ask(prompt: str) -> str:
    body = json.dumps({
        "model": "qwen2.5:14b",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 280},
    }).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode())["response"]


def clip(text: str) -> str:
    text = text or ""
    return text if len(text) <= 1400 else text[:1400] + "\n[excerpt truncated]"


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "PAIRED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by = {row["prompt_id"]: row for row in rows}
    results = []
    for prompt_id in IDS:
        row = by[prompt_id]
        rng = random.Random(298 + row["seed"])
        order = [("A", "checkpoint_250", row["checkpoint_250"]), ("B", "seed_43", row["seed_43"])]
        rng.shuffle(order)
        hidden = {label: arm for label, arm, _text in order}
        text = "\n\n".join(f"Draft {label}:\n{clip(draft)}" for label, _arm, draft in order)
        prompt = (
            "Compare two anonymous drafts written for the same instruction. "
            "Do not guess which system wrote them. "
            "Say which draft is closer to a sharp, experienced B2B SaaS founder, or say tie. "
            "Mention only a concrete difference you can see in the excerpts. "
            "Reply with one JSON object: {\"closer\": \"A\"|\"B\"|\"tie\", \"reason\": \"...\"}.\n"
            f"Instruction: {row['instruction']}\nMedium: {row['medium']}\n\n{text}"
        )
        raw = ask(prompt)
        results.append({"prompt_id": prompt_id, "medium": row["medium"], "label_to_arm": hidden, "raw": raw})
        print(prompt_id, hidden, raw[:300].replace("\n", " "), flush=True)
    (EXP / "raw" / "blind_sample.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
        encoding="utf-8",
    )
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": "qwen2.5:14b", "keep_alive": 0}).encode(),
        headers={"Content-Type": "application/json"},
    ), timeout=30).read()


if __name__ == "__main__":
    main()
