"""Score closeout generations. Does not generate."""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
ending_spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)

DIGIT_RE = re.compile(r"\d+")
historical = {}
for line in (ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2":
        historical[row["prompt_id"]] = row.get("answer") or ""
rows = [json.loads(line) for line in (EXP / "raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
blogs = load_reference_texts(40)["blog"]
style = reference_profile(blogs, STYLE_FEATURE_NAMES)
perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
scored = []
for row in rows:
    if row.get("phase") not in {"panel", "decode", "smoke", "prefix", "second_seed"} or "answer" not in row:
        continue
    answer = row.get("answer") or ""
    label = ending.classify(answer)
    title = row.get("title") or ""
    fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
    fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
    lower = answer.lower()
    old = historical.get(row.get("prompt_id"), "")
    scored.append({
        "phase": row["phase"], "key": row["key"], "prompt_id": row.get("prompt_id"),
        "config": row.get("config") or row.get("kind"), "ceiling": row.get("ceiling"),
        "words": len(answer.split()), "generated_tokens": row.get("generated_tokens"),
        "seconds": row.get("seconds"), "stop_reason": row.get("stop_reason"),
        "last_token_id": row.get("last_token_id"), "prompt_tokens": row.get("prompt_tokens"),
        "full_style": style_distance(answer, style), "fixed_200_style": fixed200,
        "fixed_400_style": fixed400, "perspective": style_distance(answer, perspective),
        "topic_coverage": suite.topic_coverage(title, answer) if title else None,
        "repetition": suite.repetition(answer),
        "sentence_final": bool(sentence_final(answer)),
        "ending_class": label,
        "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
        "citation_artifact": ("t.co/" in lower) or ("http://" in lower) or ("https://" in lower),
        "historical_2008_is_prefix": bool(old) and answer.startswith(old),
        "matches_historical_text": answer == old,
    })
(EXP / "metrics/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
print(json.dumps({"scored": len(scored)}, indent=2))
