"""Match a title-to-article core with an equal auxiliary token budget.

Arm A auxiliary outputs are other authentic excerpts. Arm B auxiliary outputs are the
source-backed perspective passages. Core articles and step count are identical.
"""
from __future__ import annotations

import json
import math
import sys

ROOT_PARENT = __import__("pathlib").Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_PARENT / "experiments/EXP-20261111-010-multitask-training/config"))
sys.path.insert(0, str(ROOT_PARENT))
from pilot_contract import canonical  # noqa: E402

from common import CORE_ARTICLES, EXP, MAX_AUX_SHARE, PINNED, PRIOR, PROMPT  # noqa: E402


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def other_excerpt(body: str, answer: str, count: int) -> str | None:
    if answer not in body:
        return None
    start = body.find(answer)
    before = body[:start].split()
    after = body[start + len(answer):].split()
    pool = before if len(before) >= count else after
    if len(pool) < count:
        pool = before + after
    if len(pool) < max(20, count // 2):
        return None
    return " ".join(pool[:count])


def coded(tokenizer, instruction: str, output: str) -> dict:
    return canonical(tokenizer, {"instruction": instruction, "input": "", "output": output})


def fit_pair(tokenizer, title: str, excerpt: str, question: str, answer: str) -> tuple[str, str, dict, dict] | None:
    control_text = excerpt
    treat_text = answer
    control = coded(tokenizer, PROMPT.format(title=title), control_text)
    treat = coded(tokenizer, question, treat_text)
    for _ in range(16):
        if abs(control["supervised"] - treat["supervised"]) <= 2:
            return control_text, treat_text, control, treat
        if control["supervised"] > treat["supervised"]:
            control_text = " ".join(control_text.split()[:-1])
            if len(control_text.split()) < 20:
                return None
            control = coded(tokenizer, PROMPT.format(title=title), control_text)
        else:
            treat_text = " ".join(treat_text.split()[:-1])
            if len(treat_text.split()) < 20 or treat_text not in answer:
                return None
            treat = coded(tokenizer, question, treat_text)
    return None


def main() -> None:
    examples = read_jsonl(EXP / "SOURCE_BACKED_PERSPECTIVE_EXAMPLES.jsonl")
    audit = json.loads((EXP / "metrics" / "quality_audit.json").read_text(encoding="utf-8"))
    if not audit["adequate"]:
        raise SystemExit("quality gate failed; visits were not built")
    included = {row["id"]: row for row in read_jsonl(PRIOR / "raw/included_train.jsonl")}
    seen = set()
    pool = []
    for row in read_jsonl(PRIOR / "FROZEN_TRAINING_MANIFEST.jsonl"):
        if row.get("task") != "complete_article" or row.get("split") != "train":
            continue
        meta = included.get(row["source_document_id"])
        if meta is None or row["group_id"] in seen or meta["split"] != "train":
            continue
        seen.add(row["group_id"])
        pool.append({
            "id": meta["id"],
            "group_id": meta["group_id"],
            "stratum": meta["stratum"],
            "title": meta["title"],
            "output": row["output"],
            "body_sha256": row["body_sha256"],
        })
    pool.sort(key=lambda row: row["id"])
    step = max(1, len(pool) // CORE_ARTICLES)
    core_rows = pool[::step][:CORE_ARTICLES]
    if len(core_rows) != CORE_ARTICLES:
        raise SystemExit(f"expected {CORE_ARTICLES} core articles, found {len(core_rows)}")
    bodies = {row["id"]: row["output"] for row in pool}
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    core = []
    for row in core_rows:
        item = coded(tokenizer, PROMPT.format(title=row["title"]), row["output"])
        core.append({
            "role": "core",
            "pair_id": row["id"],
            "source_id": row["id"],
            "stratum": row["stratum"],
            "instruction": PROMPT.format(title=row["title"]),
            "output": row["output"],
            "supervised_tokens": item["supervised"],
            "body_sha256": item["body_sha256"],
        })
    auxiliary = []
    for example in examples:
        excerpt = other_excerpt(bodies[example["source_id"]], example["answer"], len(example["answer"].split()))
        if excerpt is None:
            continue
        fitted = fit_pair(tokenizer, example["title"], excerpt, example["question"], example["answer"])
        if fitted is None:
            continue
        control_text, treat_text, control, treat = fitted
        if treat_text not in bodies[example["source_id"]] or control_text not in bodies[example["source_id"]]:
            # Word joining can change whitespace. Require the tokens as a subsequence of the source words.
            source_words = bodies[example["source_id"]].split()
            if control_text.split() and " ".join(control_text.split()) not in " ".join(source_words):
                continue
        auxiliary.append({
            "pair_id": example["example_id"],
            "source_id": example["source_id"],
            "stratum": example["stratum"],
            "control_output": control_text,
            "treat_output": treat_text,
            "question": example["question"],
            "title": example["title"],
            "control_supervised": control["supervised"],
            "treat_supervised": treat["supervised"],
            "control_hash": control["body_sha256"],
            "treat_hash": treat["body_sha256"],
        })
    core_tokens = sum(row["supervised_tokens"] for row in core)
    aux_tokens = sum(row["treat_supervised"] for row in auxiliary)
    while auxiliary and aux_tokens / (core_tokens + aux_tokens) > MAX_AUX_SHARE:
        auxiliary.pop()
        aux_tokens = sum(row["treat_supervised"] for row in auxiliary)
    if len(auxiliary) < 40:
        raise SystemExit(f"only {len(auxiliary)} auxiliary pairs survived token matching")

    def assemble(arm: str) -> list[dict]:
        rows = [dict(row, arm=arm, id=f"{arm}:core:{row['pair_id']}") for row in core]
        gap = max(1, len(rows) // len(auxiliary))
        for index, item in enumerate(auxiliary):
            output = item["control_output"] if arm == "a" else item["treat_output"]
            instruction = PROMPT.format(title=item["title"]) if arm == "a" else item["question"]
            supervised = item["control_supervised"] if arm == "a" else item["treat_supervised"]
            digest = item["control_hash"] if arm == "a" else item["treat_hash"]
            rows.insert(min(len(rows), (index + 1) * gap), {
                "arm": arm,
                "role": "auxiliary",
                "id": f"{arm}:aux:{item['pair_id']}",
                "pair_id": item["pair_id"],
                "source_id": item["source_id"],
                "stratum": item["stratum"],
                "instruction": instruction,
                "output": output,
                "supervised_tokens": supervised,
                "body_sha256": digest,
            })
        return rows

    arm_a = assemble("a")
    arm_b = assemble("b")
    if [row["role"] for row in arm_a] != [row["role"] for row in arm_b]:
        raise SystemExit("arm schedules diverged")
    steps = math.ceil(len(arm_a) / 16)
    snapshots = sorted({max(1, steps // 3), max(1, (2 * steps) // 3), steps})
    plan = {
        "core_articles": len(core),
        "auxiliary_pairs": len(auxiliary),
        "visits": len(arm_a),
        "core_supervised_tokens": core_tokens,
        "auxiliary_supervised_tokens_arm_b": aux_tokens,
        "auxiliary_share_arm_b": round(aux_tokens / (core_tokens + aux_tokens), 4),
        "max_steps": steps,
        "snapshot_steps": snapshots,
        "max_aux_share": MAX_AUX_SHARE,
        "seed": 250,
        "human_approved": False,
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "training_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (EXP / "FROZEN_CONTROL_VISITS.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in arm_a), encoding="utf-8")
    (EXP / "FROZEN_TREATMENT_VISITS.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in arm_b), encoding="utf-8")
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
