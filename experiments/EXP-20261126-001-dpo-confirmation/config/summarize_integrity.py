"""Summarize completion, citations, caps, and recheck hashes. No article text."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys_path = ROOT
import sys
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired

CKPT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
DPO = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


gens = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
scored = [json.loads(line) for line in (EXP / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by = {(row["arm"], row["prompt_id"]): row for row in scored}
ids = [row["prompt_id"] for row in scored if row["arm"] == "dpo"]
caps = {}
for row in gens:
    caps.setdefault(row["arm"], {"n": 0, "cap": 0, "incomplete": 0, "latency": 0.0})
    caps[row["arm"]]["n"] += 1
    caps[row["arm"]]["cap"] += int(bool(row.get("hit_max_new_tokens")))
    caps[row["arm"]]["incomplete"] += int(bool(row.get("incomplete")))
    caps[row["arm"]]["latency"] += float(row.get("latency_seconds") or 0)
out = {"caps": caps, "checkpoint": sha256_file(CKPT), "dpo": dir_hash(DPO)}
for metric in ("sentence_final", "citation_artifact"):
    diffs = []
    for prompt_id in ids:
        a = by[("dpo", prompt_id)][metric]
        b = by[("checkpoint_250", prompt_id)][metric]
        if a is not None and b is not None:
            diffs.append(float(a) - float(b))
    out[metric] = summarize_paired(diffs, seed=298)
(EXP / "metrics" / "generation_manifest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
