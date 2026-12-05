"""One local rewrite of the frozen 20 passages, plus at most one correction."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OLD = EXP.parents[0] / "EXP-20261117-002-contrastive-style" / "raw" / "passages.jsonl"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_v2 import assess

MODEL = "qwen2.5:14b"
TEMPERATURE = 0.4
TOP_P = 0.9
PROMPT = (EXP / "config/prompt.txt").read_text(encoding="utf-8")
CORRECTION = """Revise the rewrite so it satisfies the problems listed below. Keep the source's names, notation, claims, and approximate length. Do not add facts. Return only the revised passage.

Problems:
{problems}

Source:
{source}

Rewrite:
{rewrite}
"""


def generate(model: str, prompt: str, seed: int, limit: int) -> tuple[str, float]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed, "num_predict": limit},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (body.get("response") or "").strip(), round(time.perf_counter() - started, 3)


def seed_for(pair_id: str, attempt: int, model: str) -> int:
    return int(hashlib.sha256(f"{model}:{pair_id}:{attempt}".encode("utf-8")).hexdigest()[:8], 16)


def needs_correction(result: dict) -> list[str]:
    problems = list(result["hard"])
    if any(item.startswith("connective") for item in result["warnings"]):
        problems.append("added_connective")
    if "long_shared_run" in result["warnings"] or "copied_wording" in result["hard"]:
        problems.append("copied_run")
    return problems


def main() -> None:
    wanted = json.loads((EXP / "config/pilot_ids.json").read_text(encoding="utf-8"))["passages"]
    passages = {
        json.loads(line)["pair_id"]: json.loads(line)
        for line in OLD.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    out = EXP / "raw/pilot_attempts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        done = {json.loads(line)["pair_id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("attempt") == 1}
    for item in wanted:
        pair_id = item["pair_id"]
        source = passages[pair_id]
        if pair_id not in done:
            limit = max(320, int(source["passage_words"] * 3.5))
            text, seconds = generate(MODEL, PROMPT.format(passage=source["text"]), seed_for(pair_id, 1, MODEL), limit)
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "pair_id": pair_id, "stratum": item["stratum"], "attempt": 1, "model": MODEL,
                    "temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed_for(pair_id, 1, MODEL),
                    "seconds": seconds, "rewrite": text,
                }, ensure_ascii=False) + "\n")
            print(pair_id, "attempt1", seconds, flush=True)
    attempts = {}
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            attempts.setdefault(row["pair_id"], {})[row["attempt"]] = row
    for item in wanted:
        pair_id = item["pair_id"]
        if 2 in attempts.get(pair_id, {}):
            continue
        source = passages[pair_id]["text"]
        first = attempts[pair_id][1]["rewrite"]
        problems = needs_correction(assess(source, first))
        if not problems:
            continue
        text, seconds = generate(
            MODEL,
            CORRECTION.format(problems=", ".join(problems), source=source, rewrite=first),
            seed_for(pair_id, 2, MODEL),
            max(320, int(passages[pair_id]["passage_words"] * 3.5)),
        )
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "pair_id": pair_id, "stratum": item["stratum"], "attempt": 2, "model": MODEL,
                "temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed_for(pair_id, 2, MODEL),
                "seconds": seconds, "rewrite": text, "problems": problems,
            }, ensure_ascii=False) + "\n")
        print(pair_id, "attempt2", ",".join(problems), seconds, flush=True)


if __name__ == "__main__":
    main()
