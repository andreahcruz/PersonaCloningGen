"""Build the cross-context, matched-checkpoint, and fact-swap job list.

Reused generations are copied in from EXP-20261204-002. New generations are
left for generate_ablation.py. This script does not load the model.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"

RECIPES = [
    ("blog", "blog", "lightrag", "blog__none__p0s0f0", "blog__lightrag__p0s0f0"),
    ("blog", "blog", "dense", "blog__none__p0s0f0", "blog__dense__p0s0f0"),
    ("blog", "blog", "dense_style", "blog__none__p0s0f0", "blog__dense__p0s1f0"),
    ("blog", "joint", "lightrag", "joint__none__p0s0f0", "joint__lightrag__p0s0f0"),
    ("blog", "joint", "dense", "joint__none__p0s0f0", "joint__dense__p0s0f0"),
    ("blog", "joint", "dense_style", "joint__none__p0s0f0", "joint__dense__p0s1f0"),
    ("linkedin", "linkedin", "style", "linkedin__none__p0s0f0", "linkedin__none__p0s1f0"),
    ("linkedin", "linkedin", "format", "linkedin__none__p0s0f0", "linkedin__none__p0s0f1"),
    ("linkedin", "linkedin", "style_format", "linkedin__none__p0s0f0", "linkedin__none__p0s1f1"),
    ("linkedin", "joint", "style", "joint__none__p0s0f0", "joint__none__p0s1f0"),
    ("linkedin", "joint", "format", "joint__none__p0s0f0", "joint__none__p0s0f1"),
    ("linkedin", "joint", "style_format", "joint__none__p0s0f0", "joint__none__p0s1f1"),
    ("x", "x", "profile", "x__none__p0s0f0", "x__none__p1s0f0"),
    ("x", "x", "dense", "x__none__p0s0f0", "x__dense__p0s0f0"),
    ("x", "joint", "profile", "joint__none__p0s0f0", "joint__none__p1s0f0"),
    ("x", "joint", "dense", "joint__none__p0s0f0", "joint__dense__p0s0f0"),
]

MATCHED = [
    ("blog__none__p0s0f0", "blog"),
    ("blog__lightrag__p0s0f0", "blog"),
    ("blog__dense__p0s1f0", "blog"),
    ("joint__none__p0s0f0", "blog"),
    ("joint__none__p0s0f0", "linkedin"),
    ("joint__none__p0s0f0", "x"),
    ("linkedin__none__p0s0f1", "linkedin"),
]


def load_generations() -> dict[tuple, dict]:
    found = {}
    with (PREV / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            found[(row["config_id"], row["prompt_id"])] = row
    return found


def prompts_for(config_id: str, medium: str) -> list[dict]:
    rows = json.loads((PREV / "raw/eval_round1" / f"{config_id}.json").read_text(encoding="utf-8"))
    return [row for row in rows if row["medium"] == medium]


def main() -> None:
    existing = load_generations()
    jobs = []
    reused = []
    for medium, spec, recipe, free_id, ctx_id in RECIPES:
        for condition, adapter, prompt_config in (
            ("A", free_id, free_id),
            ("B", free_id, ctx_id),
            ("C", ctx_id, free_id),
            ("D", ctx_id, ctx_id),
        ):
            for prompt in prompts_for(prompt_config, medium):
                key = {
                    "study": "ablation",
                    "condition": condition,
                    "recipe": recipe,
                    "medium": medium,
                    "specialization": spec,
                    "adapter_id": adapter,
                    "prompt_config": prompt_config,
                    "prompt_id": prompt["id"],
                    "step": "step_0032",
                }
                source = existing.get((adapter, prompt["id"])) if adapter == prompt_config else None
                if source is not None:
                    reused.append({**key, "reused_from": "experiments/EXP-20261204-002-arch-search/raw/generations.jsonl", **{field: source[field] for field in ("request", "prompt_tokens", "new_tokens", "outcome", "seconds", "text")}})
                else:
                    jobs.append(key)
    for adapter, medium in MATCHED:
        for prompt in prompts_for(adapter, medium):
            key = {
                "study": "matched_steps",
                "condition": "own_context",
                "recipe": "own",
                "medium": medium,
                "specialization": adapter.split("__")[0],
                "adapter_id": adapter,
                "prompt_config": adapter,
                "prompt_id": prompt["id"],
                "step": "step_0128",
            }
            jobs.append(key)
            source = existing[(adapter, prompt["id"])]
            reused.append({
                **key, "step": "step_0032",
                "reused_from": "experiments/EXP-20261204-002-arch-search/raw/generations.jsonl",
                **{field: source[field] for field in ("request", "prompt_tokens", "new_tokens", "outcome", "seconds", "text")},
            })
    missing_adapters = sorted({
        job["adapter_id"] for job in jobs + reused
        if not (PREV / "raw/adapters" / job["adapter_id"] / job["step"] / "adapter_model.safetensors").is_file()
    })
    payload = {
        "new_jobs": len(jobs),
        "reused": len(reused),
        "missing_adapters": missing_adapters,
        "recipes": [list(item) for item in RECIPES],
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/job_plan.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (EXP / "raw/jobs_pending.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    (EXP / "raw/reused.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reused), encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
