"""Calibrate completion-assessment.v2 on eligible training text and controlled corruptions.

Does not rewrite host_finetune/completion_assessment.py or the v1 calibration file.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import EVALUATOR_VERSION, assess


def load_v1():
    path = EXP / "config/completion_assessment_v1.py"
    spec = importlib.util.spec_from_file_location("completion_assessment_v1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V1 = load_v1()
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
CURRICULUM = ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl"
DANGLING = {"and", "or", "the", "a", "an", "to", "of", "for", "with", "but", "that", "which", "because", "if", "as", "at", "by", "from", "into", "than"}


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def last_word(text: str) -> str:
    words = (text or "").rstrip().split()
    return words[-1].casefold().strip(".,!?;:") if words else ""


def eligible_social(text: str, medium: str) -> bool:
    raw = (text or "").rstrip()
    words = raw.split()
    if medium == "x":
        if not (8 <= len(words) <= 80) or len(raw) > 280:
            return False
    elif len(words) < 40 or len(raw) > 3000:
        return False
    if last_word(raw) in DANGLING:
        return False
    if raw.endswith((",", ";", ":", "—", "–")):
        return False
    folded = raw.splitlines()[-1].casefold()
    if folded.startswith(("http", "pic.")) or "t.co/" in folded:
        return False
    return True


def corrupt(text: str, name: str, medium: str) -> str:
    words = (text or "").split()
    if name == "early_cut":
        head = words[: max(12, len(words) // 5)]
        return " ".join(head).rstrip(".!?") + " which"
    if name == "dangling":
        return " ".join(words[:80]) + " and"
    if name == "colon":
        return " ".join(words[:80]) + " The recording from that session is here:"
    if name == "embed_only":
        return "pic.twitter.com/6zZS9XyG6P"
    if name == "embed_after_sentence":
        keep = 90 if medium != "x" else 12
        body = " ".join(words[:keep]).rstrip(".!?")
        if medium == "x" and len(body) > 180:
            body = " ".join(body.split()[:8])
        return body + ".\npic.twitter.com/6zZS9XyG6P"
    if name == "overlong":
        return (text or "").rstrip() + (" more" * 120)
    raise KeyError(name)


def controlled() -> list[dict]:
    blog = " ".join(["The founder still has to know the product before a new executive can help."] * 12)
    cases = [
        ("blog", blog + "\n(note: an updated SaaStr Classic post)", "corpus", False, True),
        ("blog", blog + " and", "eos", False, False),
        ("blog", blog + ".", "ceiling", True, False),
        ("x", "Founders who still sell should not hire a VP of sales yet", "eos", False, True),
        ("x", "Sales is hard.", "eos", False, False),
        ("x", "Founders who still sell should not hire a VP of sales yet." + (" more" * 80), "eos", False, False),
        ("linkedin", blog, "eos", False, True),
        ("blog", blog + ".\npic.twitter.com/6zZS9XyG6P", "eos", False, True),
    ]
    found = []
    for medium, text, stop, ceiling, expect in cases:
        scored = assess(medium, text, stop_reason=stop, hit_ceiling=ceiling)
        found.append({"medium": medium, "stop": stop, "expected_finished": expect, "finished": scored["finished"], "reason": scored["reason"], "natural_eos": scored["natural_eos"]})
        if scored["finished"] != expect:
            raise SystemExit(f"controlled case failed: {found[-1]}")
    unfinished = assess("blog", blog + " and", stop_reason="eos")
    if not unfinished["natural_eos"] or unfinished["finished"]:
        raise SystemExit("natural EOS was not separated from completeness")
    return found


def main() -> None:
    if EVALUATOR_VERSION != "completion-assessment.v2":
        raise SystemExit("tournament evaluator is not v2")
    if V1.EVALUATOR_VERSION != "completion-assessment.v1":
        raise SystemExit("reconstructed evaluator is not v1")
    controls = controlled()
    blogs = []
    for row in rows(JOINT):
        if row.get("kind") == "persona" and row.get("medium") == "blog" and row.get("output"):
            blogs.append(row["output"])
    social = {"x": [], "linkedin": []}
    for row in rows(CURRICULUM):
        medium = row.get("medium")
        if row.get("kind") == "persona" and medium in social and row.get("output"):
            social[medium].append(row["output"])
    rng = random.Random(2987300)
    claimed = []
    closing = Counter()
    disagreement = Counter()
    for medium, texts in (("blog", blogs), ("x", social["x"]), ("linkedin", social["linkedin"])):
        chosen = texts
        if medium != "blog":
            chosen = [text for text in texts if eligible_social(text, medium)]
            rng.shuffle(chosen)
            chosen = chosen[:400 if medium == "x" else 200]
        for text in chosen:
            if medium == "blog" and len(text.split()) < 80:
                continue
            if medium == "blog" and not (text.rstrip().endswith((".", "!", "?", ")", '"', "”"))):
                continue
            v2 = assess(medium, text, stop_reason="corpus")
            v1 = V1.assess(medium, text, stop_reason="corpus")
            closing[f"{medium}:{v2['closing_class']}"] += 1
            if v1["finished"] != v2["finished"]:
                disagreement[f"{medium}:{v1['reason']}->{v2['reason']}"] += 1
            claimed.append((medium, v2["finished"], v2["reason"], v1["finished"]))
    false_negatives = [item for item in claimed if not item[1]]
    by_medium = Counter(item[0] for item in claimed)
    fn_medium = Counter(item[0] for item in false_negatives)
    fn_reason = Counter((item[0], item[2]) for item in false_negatives)
    corruptions = []
    pool = [item for item in claimed if item[1]]
    rng.shuffle(pool)
    representatives = []
    for medium in ("blog", "x", "linkedin"):
        representatives.extend([item for item in pool if item[0] == medium][:80])
    # Re-read is unnecessary: corruptions need the source text. Store texts alongside claimed.
    stored = []
    for medium, texts in (("blog", blogs), ("x", social["x"]), ("linkedin", social["linkedin"])):
        chosen = texts
        if medium != "blog":
            chosen = [text for text in texts if eligible_social(text, medium)]
            rng.shuffle(chosen)
            chosen = chosen[:400 if medium == "x" else 200]
        for text in chosen:
            if medium == "blog" and (len(text.split()) < 80 or not text.rstrip().endswith((".", "!", "?", ")", '"', "”"))):
                continue
            scored = assess(medium, text, stop_reason="corpus")
            if scored["finished"]:
                stored.append((medium, text))
    rng.shuffle(stored)
    picked = []
    for medium in ("blog", "x", "linkedin"):
        picked.extend([item for item in stored if item[0] == medium][:80])
    for medium, text in picked:
        names = ["early_cut", "dangling", "colon", "embed_only"]
        if medium in {"x", "linkedin"}:
            names.append("overlong")
        else:
            names.append("embed_after_sentence")
        for name in names:
            altered = corrupt(text, name, medium)
            scored = assess(medium, altered, stop_reason="eos")
            expect_finish = name == "embed_after_sentence"
            corruptions.append({"medium": medium, "corruption": name, "finished": scored["finished"], "reason": scored["reason"], "expected": expect_finish})
    false_positives = [row for row in corruptions if row["finished"] and not row["expected"]]
    missed_embed = [row for row in corruptions if row["corruption"] == "embed_after_sentence" and not row["finished"]]
    report = {
        "tournament_evaluator": EVALUATOR_VERSION,
        "v1_recovered": True,
        "v1_git_history": "host_finetune/completion_assessment.py is untracked, so v1 was reconstructed from the pre-overwrite source rather than a commit",
        "v2_difference": "After the length and platform checks, v2 accepts an X draft whose closing is short_unpunctuated or unpunctuated_prose when the syntax check is complete. v1 returns that closing class and does not call the draft finished.",
        "original_punctuation_rule": "The older writing-selection gate required terminal punctuation and at least 120 blog words. That rule is not v1 and is not the tournament evaluator.",
        "controlled_cases": controls,
        "authentic": {
            "blogs_seen": len(blogs),
            "x_persona_rows": len(social["x"]),
            "linkedin_persona_rows": len(social["linkedin"]),
            "claimed_by_medium": dict(by_medium),
            "false_negatives": len(false_negatives),
            "false_negative_rate": round(len(false_negatives) / max(1, len(claimed)), 4),
            "false_negatives_by_medium": dict(fn_medium),
            "false_negative_reasons": {f"{medium}:{reason}": count for (medium, reason), count in fn_reason.items()},
            "closing_class": dict(closing),
            "v1_v2_disagreements": dict(disagreement),
        },
        "corruptions": len(corruptions),
        "false_positives": len(false_positives),
        "false_positive_rate": round(len(false_positives) / max(1, len(corruptions)), 4),
        "false_positives_by_corruption": dict(Counter(row["corruption"] for row in false_positives)),
        "embed_after_sentence_missed": len(missed_embed),
        "platform_length": "over_platform_limit is a completion reason. Tournament scoring also records platform_ok separately from finished.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/v2_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("tournament_evaluator", "false_positives", "embed_after_sentence_missed")}))
    print(json.dumps(report["authentic"]["false_negative_rate"]))
    print(json.dumps(report["authentic"]["v1_v2_disagreements"]))


if __name__ == "__main__":
    main()
