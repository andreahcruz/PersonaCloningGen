"""Build matched title-only and reverse-instruction visits from the frozen 1,829 train blogs.

Does not train. Does not read validation or test article bodies into an instruction.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
PANEL = ROOT / "experiments/EXP-20261120-001-style-first-panel/FROZEN_PANEL.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CAPACITY = 16384
TITLE_PROMPT = "Write a blog post in the style of Jason Lemkin about: {title}"
CONTRAST = re.compile(r"\b(but|however|instead|rather)\b", re.I)
NUMBERED = re.compile(r"(?m)^\s*\d+\.\s+\S")
ADVICE = re.compile(r"\b(do this now|my advice|the answer is)\b", re.I)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def ngrams(tokens: list[str], n: int = 8) -> set[str]:
    return {" ".join(tokens[index:index + n]) for index in range(max(0, len(tokens) - n + 1))}


def audience(title: str) -> str:
    low = title.lower()
    if low.startswith("dear saastr"):
        return "SaaS founders"
    if "founder" in low:
        return "SaaS founders"
    if re.search(r"\b(vcs?|investors?)\b", low):
        return "investors"
    if "employee" in low:
        return "employees"
    return "unspecified"


def argument(title: str) -> str:
    bare = title.split(":", 1)[1].strip() if title.lower().startswith("dear saastr:") else title.strip()
    low = bare.lower()
    if "?" in title:
        return f"Answer this question for the audience: {bare}"
    if low.startswith("how to") or low.startswith("how "):
        return f"Explain how to carry out the task named in the title: {bare}"
    if re.search(r"\bwhy\b", low):
        return f"Explain the reason named by the title: {bare}"
    if re.search(r"\b(vs\.?|versus|worse|better|than)\b", low):
        return f"Explain the comparison stated in the title and its practical implication: {bare}"
    return f"Explain the claim stated in the title: {bare}"


def structure(title: str, body: str) -> tuple[str, str]:
    contrast = len(CONTRAST.findall(body))
    numbered = len(NUMBERED.findall(body))
    advice = len(ADVICE.findall(body))
    if "?" in title:
        label = "Introduce the question, give the answer, and close with the practical implication."
    elif numbered >= 2:
        label = "Move through the numbered points and end with advice."
    elif contrast and advice:
        label = "Introduce the problem, examine the contrast, and conclude with advice."
    elif contrast:
        label = "Introduce the situation, examine the contrast, and state the implication."
    else:
        label = "Introduce the situation and conclude with a recommendation."
    tradeoff = ""
    if contrast:
        tradeoff = "A contrast is present in the article. Include that tradeoff, and do not add a new one."
    return label, tradeoff


def instruction_for(title: str, body: str) -> str:
    label, tradeoff = structure(title, body)
    lines = [
        f"Topic: {title.strip()}",
        f"Audience: {audience(title)}",
        f"Central argument: {argument(title)}",
        f"Structure: {label}",
    ]
    if tradeoff:
        lines.append(f"Tradeoff: {tradeoff}")
    return "\n".join(lines)


def ids_from(path: Path, key: str = "id") -> set[str]:
    if not path.is_file():
        return set()
    return {row[key] for row in read_jsonl(path) if row.get(key)}


def main() -> None:
    included = read_jsonl(PRIOR / "raw/included_train.jsonl")
    by_id = {row["id"]: row for row in included}
    completes = [
        row for row in read_jsonl(PRIOR / "FROZEN_TRAINING_MANIFEST.jsonl")
        if row.get("task") == "complete_article"
    ]
    if len(included) != 1829 or len(completes) != 1829:
        raise SystemExit(f"expected 1829, included {len(included)} complete {len(completes)}")
    if [row["source_document_id"] for row in completes] != [row["id"] for row in included]:
        # Keep the manifest's executed order. Membership must still match.
        if {row["source_document_id"] for row in completes} != set(by_id):
            raise SystemExit("complete-article ids do not match included_train")

    blocked_groups = set()
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog" and row.get("split") in {"validation", "test"} and row.get("group_id"):
            blocked_groups.add(row["group_id"])

    import sys
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from pilot_contract import canonical

    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    dropped = []
    control = []
    treatment = []
    for visit in completes:
        meta = by_id[visit["source_document_id"]]
        title = meta["title"]
        body = visit["output"]
        reason = None
        if meta["split"] != "train" or visit["split"] != "train":
            reason = "not_train"
        elif meta["group_id"] in blocked_groups or visit["group_id"] in blocked_groups:
            reason = "val_or_test_family"
        elif meta["body_sha256"] != visit["body_sha256"] or sha256_text(body) != visit["body_sha256"]:
            reason = "target_hash_mismatch"
        elif len(words(body)) < 40 or not title.strip():
            reason = "too_short_or_untitled"
        else:
            built = instruction_for(title, body)
            title_only = TITLE_PROMPT.format(title=title)
            leak = (ngrams(words(built)) - ngrams(words(title))) & ngrams(words(body))
            if leak:
                reason = "instruction_8gram_outside_title"
            else:
                try:
                    left = canonical(tokenizer, {"instruction": title_only, "input": "", "output": body})
                    right = canonical(tokenizer, {"instruction": built, "input": "", "output": body})
                except AssertionError as exc:
                    reason = f"capacity:{exc}"
                    left = right = None
                if reason is None and left["supervised"] != right["supervised"]:
                    reason = "supervised_token_mismatch"
        if reason:
            dropped.append({"id": meta["id"], "reason": reason, "stratum": meta["stratum"]})
            continue
        shared = {
            "id": meta["id"],
            "group_id": meta["group_id"],
            "split": "train",
            "stratum": meta["stratum"],
            "origin": meta["origin"],
            "title": title,
            "output": body,
            "body_sha256": visit["body_sha256"],
            "order": len(control),
            "supervised_tokens": left["supervised"],
        }
        control.append({**shared, "arm": "A", "instruction": title_only, "prompt_tokens": len(left["input_ids"]) - left["supervised"]})
        treatment.append({**shared, "arm": "B", "instruction": built, "prompt_tokens": len(right["input_ids"]) - right["supervised"]})

    if [row["id"] for row in control] != [row["id"] for row in treatment]:
        raise SystemExit("arms diverged")
    if [row["body_sha256"] for row in control] != [row["body_sha256"] for row in treatment]:
        raise SystemExit("targets diverged")
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "raw").mkdir(exist_ok=True)
    n = len(control)
    steps = math.ceil(n / 16) if n else 0
    snaps = sorted({max(1, round(steps * fraction)) for fraction in (0.25, 0.5, 0.75, 1.0)}) if steps else []
    if steps and snaps[-1] != steps:
        snaps.append(steps)
    write_jsonl(EXP / "FROZEN_CONTROL_VISITS.jsonl", control)
    write_jsonl(EXP / "FROZEN_REVERSE_INSTRUCTION_VISITS.jsonl", treatment)
    strata = Counter(row["stratum"] for row in control)
    kinds = Counter()
    for row in treatment:
        text = row["instruction"]
        if "Answer this question" in text:
            kinds["question"] += 1
        elif "how to carry out" in text:
            kinds["how_to"] += 1
        elif "reason named" in text:
            kinds["why"] += 1
        elif "comparison stated" in text:
            kinds["comparison"] += 1
        else:
            kinds["claim"] += 1
        if "Tradeoff:" in text:
            kinds["tradeoff_line"] += 1
    duplicate_instructions = sum(count - 1 for count in Counter(row["instruction"] for row in treatment).values() if count > 1)
    sample = []
    for stratum in ("dear_saastr", "conventional"):
        pool = [row for row in treatment if row["stratum"] == stratum]
        if not pool:
            continue
        step = max(1, len(pool) // 15)
        sample.extend(pool[index] for index in range(0, len(pool), step)[:15])
    write_jsonl(EXP / "raw/instruction_sample.jsonl", [
        {"id": row["id"], "stratum": row["stratum"], "title": row["title"], "instruction": row["instruction"]}
        for row in sample
    ])
    audit = {
        "eligible": 1829,
        "retained": n,
        "retained_pct": round(100 * n / 1829, 2),
        "dropped": len(dropped),
        "drop_reasons": dict(Counter(row["reason"] for row in dropped)),
        "strata": dict(strata),
        "argument_kinds": dict(kinds),
        "duplicate_full_instructions": duplicate_instructions,
        "supervised_tokens": sum(row["supervised_tokens"] for row in control),
        "control_prompt_tokens": sum(row["prompt_tokens"] for row in control),
        "treatment_prompt_tokens": sum(row["prompt_tokens"] for row in treatment),
        "max_steps": steps,
        "snapshot_steps": snaps,
        "sample_ids": [row["id"] for row in sample],
        "human_approved": False,
        "inspection": "automated and locally inspected, not human-approved",
        "argument_source": "title syntax plus closed structure and contrast flags; no body quotation",
    }
    (EXP / "metrics/instruction_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (EXP / "metrics/dropped_visits.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in dropped), encoding="utf-8"
    )
    freeze_eval({row["group_id"] for row in included})
    print(json.dumps(audit, indent=2))


def freeze_eval(train_groups: set[str]) -> None:
    excluded = set()
    excluded |= ids_from(PRIOR / "FROZEN_VALIDATION_SAMPLE.jsonl")
    excluded |= ids_from(PRIOR / "FROZEN_TEST_SAMPLE.jsonl")
    excluded |= ids_from(PANEL)
    candidates = {"dear_saastr": [], "conventional": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if not row.get("title") or not row.get("group_id") or not row.get("id"):
            continue
        if row["group_id"] in train_groups or row["id"] in excluded:
            continue
        kind = "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional"
        candidates[kind].append(row)
    for kind in candidates:
        candidates[kind].sort(key=lambda row: row["id"])
    topics = []
    for stage, start in (("development", 0), ("confirmation", 12)):
        chosen = candidates["dear_saastr"][start:start + 12] + candidates["conventional"][start:start + 12]
        chosen.sort(key=lambda row: row["id"])
        for index, row in enumerate(chosen):
            topics.append({
                "stage": stage,
                "prompt_id": f"{stage}:{index:02d}",
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "stratum": "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional",
                "seed": (20261121 if stage == "development" else 20261221) + index,
                "condition": "p0",
                "instruction": TITLE_PROMPT.format(title=row["title"]),
            })
    write_jsonl(EXP / "FROZEN_EVALUATION_TOPICS.jsonl", topics)
    counts = Counter((row["stage"], row["stratum"]) for row in topics)
    (EXP / "metrics/eval_topic_counts.json").write_text(json.dumps({str(key): value for key, value in counts.items()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
