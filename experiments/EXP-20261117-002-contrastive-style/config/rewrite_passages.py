"""One neutral rewrite per selected passage. Resumes from raw/rewrites.jsonl.

The rewriter is local Ollama qwen2.5:14b. It is not a Lemkin adapter and it
does not train either Llama generator.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
GATES = json.loads((EXP / "config/gates.json").read_text(encoding="utf-8"))
MODEL = GATES["rewriter"]["model"]
PROMPT = """Rewrite the passage in plain neutral prose.

Preserve the claims, comparisons, negations, causes, examples, named entities, numbers, dates, and approximate length. Preserve paragraph breaks. Do not summarize. Do not add facts, names, numbers, links, or opinions. Change the wording enough that the result does not imitate a particular writer's voice.

Return only the rewritten passage.

Passage:
{text}
"""


def post(path: str, payload: dict, timeout: int) -> dict:
    request = urllib.request.Request(
        "http://127.0.0.1:11434" + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    show = post("/api/show", {"model": MODEL}, 60)
    revision = show.get("modified_at") or show.get("details", {}).get("parameter_size")
    digest = (show.get("details") or {}).get("sha256") or show.get("digest") or ""
    passages = [json.loads(line) for line in (EXP / "raw/passages.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = EXP / "raw/rewrites.jsonl"
    done = set()
    if out.is_file():
        done = {json.loads(line)["pair_id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    for row in passages:
        if row["pair_id"] in done:
            continue
        prompt = PROMPT.format(text=row["text"])
        started = time.perf_counter()
        result = post("/api/generate", {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": GATES["rewriter"]["temperature"],
                "top_p": GATES["rewriter"]["top_p"],
                "seed": int.from_bytes(hashlib.sha256(f"{row['pair_id']}:1".encode()).digest()[:4], "big"),
                "num_predict": max(128, int(row["passage_words"] * 2.2)),
            },
        }, 300)
        rewrite = (result.get("response") or "").strip()
        record = {
            "pair_id": row["pair_id"],
            "group_id": row["group_id"],
            "medium": row["medium"],
            "partition": row["partition"],
            "authentic_sha256": row["passage_sha256"],
            "authentic_text": row["text"],
            "authentic_words": row["passage_words"],
            "rewrite_text": rewrite,
            "rewrite_words": len(rewrite.split()),
            "rewrite_sha256": hashlib.sha256(rewrite.encode("utf-8")).hexdigest(),
            "rewriter_model": MODEL,
            "rewriter_revision": revision,
            "rewriter_digest": digest,
            "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
            "temperature": GATES["rewriter"]["temperature"],
            "top_p": GATES["rewriter"]["top_p"],
            "seed": int.from_bytes(hashlib.sha256(f"{row['pair_id']}:1".encode()).digest()[:4], "big"),
            "seconds": round(time.perf_counter() - started, 3),
            "eval_count": result.get("eval_count"),
            "correction": False,
        }
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(row["pair_id"], record["rewrite_words"], record["seconds"], flush=True)


if __name__ == "__main__":
    main()
