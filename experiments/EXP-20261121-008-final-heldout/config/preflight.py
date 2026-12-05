"""Contract check for the frozen blog test. Does not print titles or bodies."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
VALIDATION = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
EXECUTION = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
OLD_GENERATIONS = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/test_generations.jsonl"
EXPECTED_SHA = "08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5"
EXPECTED_ADAPTER = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_SNAPSHOT = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PREFIX = "Write a blog post in the style of Jason Lemkin about: "
SCRIPTS = [
    ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/generate_suite.py",
    ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
    ROOT / "experiments/EXP-20261117-001-production-inference/config/budget_pilot.py",
    ROOT / "host_finetune/voice_distance.py",
    ROOT / "eval_tools/voice_fixed.py",
    ROOT / "eval_tools/bootstrap_ci.py",
    ROOT / "experiments/EXP-20261120-001-style-first-panel/config/panel.py",
    ROOT / "host_finetune/compare_adapters.py",
    ROOT / "host_finetune/checkpoint250_pipeline.py",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    problems = []
    digest = sha256_file(TEST)
    if digest != EXPECTED_SHA:
        problems.append(f"test hash {digest}")
    sample = rows(TEST)
    if len(sample) != 32:
        problems.append(f"rows {len(sample)}")
    counts = {name: sum(row.get("stratum") == name for row in sample) for name in ("dear_saastr", "conventional")}
    if counts != {"dear_saastr": 16, "conventional": 16}:
        problems.append(f"strata {counts}")
    if any(row.get("split") != "test" for row in sample):
        problems.append("a row is not split test")
    groups = [row.get("group_id") for row in sample]
    if len(set(groups)) != 32 or any(not item for item in groups):
        problems.append("group ids are not 32 unique values")
    prompts = [row.get("prompt_id") for row in sample]
    if len(set(prompts)) != 32:
        problems.append("prompt ids are not unique")
    seeds = [row.get("seed") for row in sample]
    if len(set(seeds)) != 32 or any(not isinstance(item, int) for item in seeds):
        problems.append("seeds are not 32 distinct integers")
    for row in sample:
        if row.get("temperature") != 0.7 or row.get("top_p") != 0.9 or row.get("repetition_penalty") != 1.15:
            problems.append(f"decoding mismatch on {row.get('prompt_id')}")
            break
        if row.get("max_new_tokens") != 2008:
            problems.append(f"budget mismatch on {row.get('prompt_id')}")
            break
        instruction = row.get("instruction") or ""
        title = (row.get("title") or "").strip()
        if not instruction.startswith(PREFIX) or instruction[len(PREFIX):] != title:
            problems.append(f"prompt contract mismatch on {row.get('prompt_id')}")
            break
    validation = rows(VALIDATION)
    executed = set()
    for row in rows(EXECUTION):
        for key in ("group_id", "family_id", "source_group_id"):
            if row.get(key):
                executed.add(row[key])
    overlap_train = len(set(groups) & executed)
    overlap_val = len(set(groups) & {row.get("group_id") for row in validation})
    if overlap_train or overlap_val:
        problems.append(f"overlap train {overlap_train} validation {overlap_val}")
    if OLD_GENERATIONS.is_file():
        problems.append("historical test_generations.jsonl already exists")
    from host_finetune.checkpoint250_pipeline import base_model_snapshot, verify_checkpoint
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P

    adapter = verify_checkpoint()
    snapshot = base_model_snapshot()
    if adapter != EXPECTED_ADAPTER:
        problems.append("adapter hash mismatch")
    if EXPECTED_SNAPSHOT not in snapshot.replace("\\", "/"):
        problems.append("snapshot id mismatch")
    if not Path(snapshot).exists():
        problems.append("snapshot path missing")
    if (TEMPERATURE, TOP_P, REPETITION_PENALTY) != (0.7, 0.9, 1.15):
        problems.append("shared decoding constants changed")
    record = {
        "test_sha256": digest,
        "rows": len(sample),
        "stratum_counts": counts,
        "unique_groups": len(set(groups)),
        "overlap_executed": overlap_train,
        "overlap_validation_sample": overlap_val,
        "historical_test_generations": OLD_GENERATIONS.is_file(),
        "adapter_sha256": adapter,
        "base_snapshot": snapshot,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY, "max_new_tokens": 2008},
        "script_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in SCRIPTS},
        "titles_printed": False,
        "bodies_read": False,
        "problems": problems,
    }
    out = EXP / "metrics" / "preflight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": not problems, "problems": problems, "rows": len(sample), "strata": counts}, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
