"""Compact summary of the production smoke. Does not rescore with a new metric."""
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "raw" / "production_generations.jsonl"
rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
by_id = {row["id"]: row for row in rows}
print("session", json.dumps({k: by_id["_session"][k] for k in by_id["_session"] if k != "resources_before_load"}, default=str)[:1500])
print("before", by_id["_session"].get("resources_before_load"))
print("unloaded", by_id.get("_unloaded"))
first = by_id["dear-revops"]
repeat = by_id["dear-revops-repeat"]
print("repeat_ids", first.get("generated_token_ids") == repeat.get("generated_token_ids"))
print("repeat_answer", first.get("answer") == repeat.get("answer"))
for row in rows:
    if row["id"].startswith("_"):
        continue
    answer = row.get("answer") or ""
    instruction = row.get("instruction") or ""
    payload = row.get("retrieval_payload") or {}
    hits = payload.get("hits") or []
    print(json.dumps({
        "id": row["id"],
        "error": row.get("error"),
        "budget": row.get("budget"),
        "max_new_tokens": row.get("max_new_tokens"),
        "new_tokens": row.get("new_tokens") or row.get("generated_tokens") or len(row.get("generated_token_ids") or []),
        "stop_reason": row.get("stop_reason"),
        "eos": row.get("eos") or row.get("hit_eos"),
        "sentence_final": row.get("sentence_final"),
        "prompt_tokens": row.get("prompt_tokens"),
        "seconds": row.get("seconds"),
        "sha": (row.get("adapter_sha256") or "")[:12],
        "snapshot_ok": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec" in (row.get("base_model_snapshot") or ""),
        "prompt_head": instruction[:90],
        "has_persona": "Persona" in instruction or "persona" in instruction.lower()[:400],
        "has_format": "Format" in instruction or "format" in instruction.lower(),
        "has_excerpt": "excerpt" in instruction.lower() or "source" in instruction.lower(),
        "chars": len(answer),
        "tail": answer[-180:].replace("\n", " "),
        "hit_ids": [hit.get("id") or hit.get("doc_id") for hit in hits],
        "gpu": row.get("resources_after"),
        "status": row.get("validation_status"),
    }, ensure_ascii=False))
