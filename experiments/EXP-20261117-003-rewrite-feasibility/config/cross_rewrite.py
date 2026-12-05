"""Four rewrites with a second local model. No correction and no new download."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rewrite_pilot import generate, seed_for
from verify_v2 import assess

IDS = ["blog-007", "blog-009", "linkedin-002", "x-019"]
MODEL = "llama3.2:latest"
OLD = EXP.parents[0] / "EXP-20261117-002-contrastive-style" / "raw" / "passages.jsonl"
PROMPT = (EXP / "config/prompt.txt").read_text(encoding="utf-8")


def main() -> None:
    passages = {
        json.loads(line)["pair_id"]: json.loads(line)
        for line in OLD.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = []
    for pair_id in IDS:
        source = passages[pair_id]
        text, seconds = generate(MODEL, PROMPT.format(passage=source["text"]), seed_for(pair_id, 1, MODEL), max(320, int(source["passage_words"] * 3.5)))
        result = assess(source["text"], text)
        rows.append({
            "pair_id": pair_id,
            "model": MODEL,
            "seconds": seconds,
            "label": result["label"],
            "hard": result["hard"],
            "warnings": result["warnings"],
            "shared_run": result["shared_run"],
            "introduced_connectives": result["introduced_connectives"],
            "rewrite": text,
        })
        print(pair_id, result["label"], result["introduced_connectives"], result["shared_run"], seconds, flush=True)
    (EXP / "raw/cross_rewriter.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
