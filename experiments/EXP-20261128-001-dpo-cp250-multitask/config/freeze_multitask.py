"""Freeze the 4000-row multitask set after the repeated-prompt audit."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEED = 2984000
FLOOR = {
    "blog|complete_article": 40,
    "blog|opening": 30,
    "blog|continuation": 40,
    "x|complete_short": 8,
    "linkedin|complete_short": 30,
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def usable(text: str, chosen: str, floor: int) -> str:
    words = (text or "").split()
    if len(words) < floor or not any(character.isalpha() for character in text or ""):
        return "unusable"
    if " ".join(words) == " ".join((chosen or "").split()):
        return "duplicated_chosen"
    return ""


def main() -> None:
    audit = json.loads((EXP / "metrics/repeated_prompt_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "complete" or audit.get("rejected_rows_still_missing") != 0:
        raise SystemExit("repeated-prompt audit is not complete")
    examples = list(read_jsonl(EXP / "raw/examples.jsonl"))
    generated = {row["id"]: row for row in read_jsonl(EXP / "raw/rejected_generated.jsonl")}
    if len(examples) != 4000:
        raise SystemExit(f"expected 4000 examples, found {len(examples)}")
    triples = []
    seen = {}
    origins = {"generated": 0, "reused_blog": 0}
    stops = {}
    exact_duplicate_rejections = 0
    for row in examples:
        if row["id"] in generated:
            source = generated[row["id"]]
            if source["attempts"][-1]["problem"] != "ok":
                raise SystemExit(f"{row['id']} failed the quality floor")
            text = source["rejected"]
            origin = "generated"
            stop = source.get("stop_reason")
        else:
            text = row.get("reused_rejected")
            origin = "reused_blog"
            stop = "unavailable_for_reused_row"
        problem = usable(text, row["chosen"], FLOOR[row["task_key"]])
        if problem:
            raise SystemExit(f"{row['id']} {problem}")
        key = " ".join(text.split())
        if key in seen:
            exact_duplicate_rejections += 1
        seen.setdefault(key, row["id"])
        origins[origin] += 1
        stops[stop] = stops.get(stop, 0) + 1
        triples.append({
            "id": row["id"], "group_id": row["group_id"], "source": row["source"], "task": row["task"],
            "task_key": row["task_key"], "prompt": row["prompt"], "chosen": row["chosen"], "rejected": text,
            "chosen_words": row["chosen_words"], "rejected_words": len(text.split()),
            "supervised_tokens_sft": row.get("supervised_tokens"), "max_new_tokens": row["max_new_tokens"],
            "rejection_origin": origin, "rejection_stop_reason": stop,
        })
    if len(triples) != 4000 or len({row["id"] for row in triples}) != 4000:
        raise SystemExit("freeze did not keep 4000 unique ids")
    digest = hashlib.sha256("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in triples).encode()).hexdigest()
    with (EXP / "raw/pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in triples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ids = [row["id"] for row in triples]
    pass1, pass2 = list(ids), list(ids)
    random.Random(SEED).shuffle(pass1)
    random.Random(SEED + 1).shuffle(pass2)
    (EXP / "metrics/pair_order.json").write_text(json.dumps({"pass_1": pass1, "pass_2": pass2}) + "\n", encoding="utf-8")
    by_task = {}
    for row in triples:
        by_task[row["task_key"]] = by_task.get(row["task_key"], 0) + 1
    manifest = {
        "pairs": 4000,
        "unique_ids": 4000,
        "unique_families": len({row["group_id"] for row in triples}),
        "sha256": digest,
        "rows_by_task": by_task,
        "reused_blog_rejections": origins["reused_blog"],
        "newly_generated_rejections": origins["generated"],
        "exact_duplicate_rejected_texts_retained": exact_duplicate_rejections,
        "stop_reasons": stops,
        "optimizer_steps_two_passes": 8000,
        "learning_rate": 5e-7,
        "x_unique_prompts": 1,
        "linkedin_unique_prompts": 1,
        "note": "Repeated X and LinkedIn prompts were retained. Unique rejected strings under those prompts are seeded samples, not independent prompt contexts.",
    }
    text = json.dumps(manifest, indent=2) + "\n"
    (EXP / "metrics/dataset_manifest.json").write_text(text, encoding="utf-8")
    (ROOT / "research_campaign/DPO_CP250_MULTITASK_MANIFEST.json").write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
