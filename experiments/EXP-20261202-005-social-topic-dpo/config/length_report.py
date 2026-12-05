"""Character and token length audit for the topic preference pairs."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 2048
EOT = 128009


def platform_ok(medium: str, text: str) -> bool:
    words = len(text.split())
    if medium == "x":
        return words >= 8 and len(text) <= 280
    return words >= 40 and len(text) <= 3000


def pack_len(tokenizer, prompt: str, answer: str) -> int:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
    )
    prompt_ids = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return len(prompt_ids) + len(answer_ids) + 1


def summarize(rows: list[dict], scope: str) -> dict:
    if not rows:
        return {"scope": scope, "n": 0}
    char_diff = [abs(row["chosen_chars"] - row["rejected_chars"]) for row in rows]
    token_diff = [abs(row["chosen_tokens"] - row["rejected_tokens"]) for row in rows]
    ratios = [max(row["chosen_chars"], row["rejected_chars"]) / max(1, min(row["chosen_chars"], row["rejected_chars"])) for row in rows]
    shorter = sum(row["rejected_chars"] < row["chosen_chars"] for row in rows)
    longer = sum(row["rejected_chars"] > row["chosen_chars"] for row in rows)
    return {
        "scope": scope,
        "n": len(rows),
        "median_abs_char_diff": round(statistics.median(char_diff), 1),
        "median_abs_token_diff": round(statistics.median(token_diff), 1),
        "median_char_ratio": round(statistics.median(ratios), 3),
        "p25_char_ratio": round(statistics.quantiles(ratios, n=4)[0], 3) if len(ratios) >= 4 else "",
        "p75_char_ratio": round(statistics.quantiles(ratios, n=4)[2], 3) if len(ratios) >= 4 else "",
        "pct_rejected_shorter": round(100 * shorter / len(rows), 1),
        "pct_rejected_longer": round(100 * longer / len(rows), 1),
        "pct_rejected_equal": round(100 * (len(rows) - shorter - longer) / len(rows), 1),
        "chosen_platform_pct": round(100 * sum(row["chosen_platform"] for row in rows) / len(rows), 1),
        "rejected_platform_pct": round(100 * sum(row["rejected_platform"] for row in rows) / len(rows), 1),
        "packed": sum(row["packed"] for row in rows),
        "over_2048": sum(not row["packed"] for row in rows),
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    rows = []
    exclusions = []
    with (EXP / "SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pair = json.loads(line)
            chosen_tokens = len(tokenizer(pair["chosen"], add_special_tokens=False)["input_ids"])
            rejected_tokens = len(tokenizer(pair["rejected"], add_special_tokens=False)["input_ids"])
            chosen_pack = pack_len(tokenizer, pair["prompt"], pair["chosen"])
            rejected_pack = pack_len(tokenizer, pair["prompt"], pair["rejected"])
            packed = chosen_pack <= LIMIT and rejected_pack <= LIMIT
            record = {
                "id": pair["id"],
                "category": pair["category"],
                "medium": pair["medium"],
                "chosen_chars": pair["chosen_chars"],
                "rejected_chars": pair["rejected_chars"],
                "chosen_tokens": chosen_tokens,
                "rejected_tokens": rejected_tokens,
                "chosen_platform": platform_ok(pair["medium"], pair["chosen"]),
                "rejected_platform": platform_ok(pair["medium"], pair["rejected"]),
                "packed": packed,
            }
            rows.append(record)
            if not packed:
                exclusions.append({
                    "id": pair["id"],
                    "reason": "sequence_over_2048",
                    "chosen_pack": chosen_pack,
                    "rejected_pack": rejected_pack,
                })
    scopes = [
        summarize(rows, "all"),
        summarize([row for row in rows if row["category"] in {"A", "C", "D"}], "main_A_C_D"),
        summarize([row for row in rows if row["category"] == "B"], "B_title"),
        summarize([row for row in rows if row["category"] == "F"], "F_repetition"),
        summarize([row for row in rows if row["medium"] == "x"], "x"),
        summarize([row for row in rows if row["medium"] == "linkedin"], "linkedin"),
    ]
    destination = EXP / "PREFERENCE_LENGTH_MATCHING_REPORT.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scopes[0].keys()))
        writer.writeheader()
        writer.writerows(scopes)
    (EXP / "metrics/packing_exclusions.json").write_text(json.dumps(exclusions, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "excluded": exclusions, "scopes": scopes}, indent=2))


if __name__ == "__main__":
    main()
