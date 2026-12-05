"""Blind paired reading of eight pre-specified prompts. Diagnostic only."""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
IDS = [
    "dear_saastr_01", "dear_saastr_11", "dear_saastr_21", "dear_saastr_31",
    "conventional_01", "conventional_11", "conventional_21", "conventional_31",
]
RUBRIC = json.loads((EXP / "config/rubric.json").read_text(encoding="utf-8"))


def ask(prompt: str) -> str:
    body = json.dumps({
        "model": "qwen2.5:14b",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 400},
    }).encode()
    request = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode())["response"]


def main() -> None:
    drafts = [json.loads(line) for line in (EXP / "PAIRED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by = {(row["arm"], row["prompt_id"]): row for row in drafts}
    results = []
    for prompt_id in IDS:
        left = by[("checkpoint_250", prompt_id)]
        right = by[("all_blog", prompt_id)]
        rng = random.Random(298 + left["seed"])
        order = [("A", left), ("B", right)]
        rng.shuffle(order)
        hidden = {label: row["arm"] for label, row in order}
        text = "\n\n".join(f"Draft {label}:\n{row['answer']}" for label, row in order)
        prompt = (
            "You are comparing two anonymous blog drafts written from the same title. "
            "Do not guess the model. Score each draft from 1 to 5 on perspective, structure, topic, format, and reliability. "
            f"Rubric: {json.dumps(RUBRIC['axes'])}. "
            "Reliability must fall when a draft invents a tweet, t.co link, pic.twitter link, or a dated citation. "
            "Then choose an overall winner, A or B, or tie. Reply with one JSON object and no other text. "
            f"Title: {left['title']}\nStratum: {left['stratum']}\n\n{text}"
        )
        raw = ask(prompt)
        results.append({"prompt_id": prompt_id, "stratum": left["stratum"], "label_to_arm": hidden, "raw": raw})
        print(prompt_id, hidden, raw[:240].replace("\n", " "), flush=True)
    (EXP / "raw/blind_judge.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8")
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": "qwen2.5:14b", "keep_alive": 0}).encode(),
        headers={"Content-Type": "application/json"},
    ), timeout=30).read()


if __name__ == "__main__":
    main()
