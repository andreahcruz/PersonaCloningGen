"""Blind Qwen judgments. The rubric file is read and not rewritten."""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUBRIC = json.loads((EXP / "config" / "RUBRIC.json").read_text(encoding="utf-8"))
KEYS = [
    "complete_substantive_thought", "intentional_sentence_fragment", "legitimate_unconventional_ending",
    "clearly_interrupted_sentence", "unresolved_substantive_argument", "contradictory_reasoning",
    "disorganized_or_incoherent", "excessive_or_redundant_continuation",
]
SYSTEM = (
    "Score one draft. Return only a JSON object with these boolean keys: "
    + ", ".join(KEYS)
    + ". A fragment or unusual final mark is not a failure by itself. "
    + "A grammatical last sentence can still leave the argument unfinished. "
    + "Do not mention a model name. No text outside the JSON."
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def visible(text: str) -> str:
    words = text.split()
    if len(words) <= 900:
        return text
    return " ".join(words[:350]) + "\n\n[middle omitted]\n\n" + " ".join(words[-450:])


def ask(title: str, text: str) -> dict:
    body = json.dumps({
        "model": RUBRIC["judge"].split()[-1],
        "system": SYSTEM,
        "prompt": f"TITLE:\n{title}\n\nDRAFT:\n{visible(text)}",
        "stream": False,
        "options": {"temperature": 0, "seed": 298, "num_predict": 220, "num_ctx": 4096},
    }).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate", data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read().decode("utf-8"))
    raw = payload.get("response", "").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    parsed = json.loads(match.group(0)) if match else {}
    return {key: bool(parsed.get(key)) for key in KEYS} | {"raw": raw, "parse_ok": bool(match)}


def unfinished(row: dict) -> bool:
    return bool(row.get("clearly_interrupted_sentence") or row.get("unresolved_substantive_argument"))


def judge_diagnostics(done: set) -> list[dict]:
    rows = []
    for item in read_jsonl(EXP / "metrics" / "diagnostic_examples.jsonl"):
        key = ("diagnostic", item["diagnostic_id"], None)
        if key in done:
            continue
        scored = ask(item["title"], item["text"])
        scored.update({
            "diagnostic_id": item["diagnostic_id"], "kind": item["kind"],
            "expect_unfinished": item["expect_unfinished"],
            "expect_redundant": item["expect_redundant"],
            "expect_incoherent": item["expect_incoherent"],
            "consistency_repeat": item["consistency_repeat"],
            "judge_unfinished": unfinished(scored),
        })
        rows.append(scored)
        print("diagnostic", item["diagnostic_id"], scored["judge_unfinished"], flush=True)
    return rows


def passes(rows: list[dict]) -> dict:
    primary = [row for row in rows if not row["consistency_repeat"]]
    checks = []
    for row in primary:
        ok = row["judge_unfinished"] == row["expect_unfinished"]
        if row["expect_redundant"]:
            ok = ok and row["excessive_or_redundant_continuation"]
        if row["expect_incoherent"]:
            ok = ok and (row["contradictory_reasoning"] or row["disorganized_or_incoherent"])
        checks.append({"diagnostic_id": row["diagnostic_id"], "passed": ok})
    repeats = {row["diagnostic_id"].replace(":repeat", ""): row for row in rows if row["consistency_repeat"]}
    agree = []
    for row in primary:
        other = repeats.get(row["diagnostic_id"])
        if other is not None:
            agree.append(other["judge_unfinished"] == row["judge_unfinished"])
    passed = sum(item["passed"] for item in checks)
    return {
        "primary_passed": passed,
        "primary_total": len(checks),
        "repeat_agreements": sum(agree),
        "repeat_total": len(agree),
        "usable_for_the_training_gate": passed >= 5 and (not agree or sum(agree) >= len(agree) - 1),
        "checks": checks,
    }


def generation_rows() -> list[dict]:
    sources = [
        (EXP / "raw" / "generations.jsonl", {
            "unmodified_llama", "checkpoint_250", "original_dpo",
            "optimized_896_step24", "direct_dpo_step24",
        }),
        (ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl", {"full_document_step24"}),
        (ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/generations.jsonl", {"content_step24"}),
    ]
    found = []
    for path, arms in sources:
        for row in read_jsonl(path):
            if row.get("arm") in arms and str(row.get("prompt_id", "")).startswith("development:"):
                found.append(row)
    return found


def main() -> None:
    out = EXP / "metrics" / "judgments.jsonl"
    done = set()
    if out.exists():
        for row in read_jsonl(out):
            done.add((row.get("record_type"), row.get("diagnostic_id") or row.get("arm"), row.get("prompt_id")))
    diagnostics = judge_diagnostics(done)
    if diagnostics:
        with out.open("a", encoding="utf-8") as handle:
            for row in diagnostics:
                row["record_type"] = "diagnostic"
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    stored = [row for row in read_jsonl(out) if row.get("record_type") == "diagnostic"] if out.exists() else diagnostics
    summary = passes(stored)
    (EXP / "metrics" / "validity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("validity", summary["primary_passed"], summary["primary_total"], summary["usable_for_the_training_gate"], flush=True)
    with out.open("a", encoding="utf-8") as handle:
        for draft in generation_rows():
            key = ("generation", draft["arm"], draft["prompt_id"])
            if key in done:
                continue
            scored = ask(draft.get("title") or "", draft.get("answer") or "")
            scored.update({
                "record_type": "generation", "arm": draft["arm"], "prompt_id": draft["prompt_id"],
                "judge_unfinished": unfinished(scored),
                "token_cap": bool(draft.get("hit_max_new_tokens")) or (
                    isinstance(draft.get("generated_tokens"), int) and draft["generated_tokens"] >= 2008
                ),
            })
            handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
            handle.flush()
            done.add(key)
            print(draft["arm"], draft["prompt_id"], scored["judge_unfinished"], flush=True)
    print("judgments_complete", flush=True)


if __name__ == "__main__":
    main()
