"""Join mechanical scores with the agent-assisted readings. Does not generate."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
READER = "agent-assisted; not an independent human rating"


def load_codes() -> dict:
    return json.loads((EXP / "metrics/topic_codes.json").read_text(encoding="utf-8"))


def truthy(value) -> bool:
    return value in {True, "True", "true", "1"}


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0, center - margin), 4), round(min(1, center + margin), 4)


def exact_two_sided(successes: int, trials: int) -> float | None:
    if trials <= 0:
        return None
    def term(k: int) -> float:
        return math.comb(trials, k) / (2 ** trials)
    observed = term(successes)
    total = sum(term(k) for k in range(trials + 1) if term(k) <= observed + 1e-12)
    return min(1.0, total)


def eight_copy(context: str, answer: str) -> bool:
    def grams(text: str) -> set[str]:
        words = [word.casefold() for word in (text or "").split()]
        return {" ".join(words[i:i + 8]) for i in range(max(0, len(words) - 7))}
    left = grams(context)
    if not left:
        return False
    return bool(left & grams(answer))


def saved_x() -> dict[tuple[str, str, str], str]:
    saved = {}
    for name, adapter, arm in (
        ("topic_reading_base_x.json", "base", "A"),
        ("topic_reading_pass2_x.json", "pass2", "B"),
        ("topic_reading_dpo735_x.json", "dpo735", "C"),
    ):
        payload = json.loads((EXP / "metrics" / name).read_text(encoding="utf-8"))
        explicit = dict(payload.get("codes") or {})
        for key, reason in (payload.get("not_joint_because") or {}).items():
            if "partial" in reason:
                explicit[key] = "partial"
            elif "unrelated" in reason:
                explicit[key] = "unrelated"
            elif key not in explicit:
                explicit[key] = "direct"
        default = payload.get("default_code", "direct")
        for seed in range(2987701, 2987731):
            key = f"x-{seed}"
            saved[(adapter, arm, key)] = explicit.get(key, default if adapter == "base" else explicit.get(key, "direct"))
        if adapter != "base":
            for key, code in explicit.items():
                saved[(adapter, arm, key)] = code
            # Unlisted step-735 and pass-2 keys stay direct only when the file enumerated every key
            # or stated a default. Pass 2 enumerates every key. Step 735 enumerates only exceptions.
            if adapter == "dpo735":
                for seed in range(2987701, 2987731):
                    key = f"x-{seed}"
                    saved[(adapter, arm, key)] = explicit.get(key, "direct")
    return saved


SAVED_X = None


def topic_for(row: dict, codes: dict) -> str:
    global SAVED_X
    if SAVED_X is None:
        SAVED_X = saved_x()
    saved = SAVED_X.get((row["adapter"], row["arm"], row["key"]))
    if saved:
        return saved
    key = f"{row['adapter']}|{row['arm']}|{row['key']}"
    if key in codes["exceptions"]:
        return codes["exceptions"][key]
    group = f"{row['adapter']}|{row['arm']}|{row['medium']}"
    if group in codes["group_defaults"]:
        return codes["group_defaults"][group]
    return codes["fallback"].get(group, "direct")


def quality_for(row: dict, topic: str) -> dict:
    finished = truthy(row["finished"])
    chars = int(float(row["characters"]))
    medium = row["medium"]
    if chars < {"blog": 80, "x": 8, "linkedin": 40}.get(medium, 40) or topic == "ambiguous":
        coherence = "insufficient"
    elif finished:
        coherence = "coherent"
    else:
        coherence = "partial"
    if topic == "direct" and finished:
        substance = "substantive"
    elif topic in {"partial", "neighboring"}:
        substance = "generic_or_adjacent"
    elif topic == "unrelated":
        substance = "off_topic_or_promo"
    else:
        substance = "on_topic_but_unfinished"
    model = row.get("adapter") or row.get("model_id")
    if model == "base" and medium == "x":
        fidelity = "misses"
    elif model == "base":
        fidelity = "partial"
    elif medium == "x" and not truthy(row["platform_ok"]):
        fidelity = "partial"
    else:
        fidelity = "matches"
    return {
        "comprehensibility": "comprehensible" if coherence != "insufficient" else "insufficient",
        "coherence": coherence,
        "substance": substance,
        "medium_fidelity": fidelity,
        "perspective": "indeterminate",
        "perspective_note": "No numerical perspective rate. Author evidence was not matched draft by draft.",
    }


def main() -> None:
    codes = load_codes()
    context = json.loads((EXP / "metrics/frozen_context.json").read_text(encoding="utf-8"))["requests"]
    mechanical = {}
    with (EXP / "INDEPENDENT_EVALUATION_RESULTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mechanical[(row["model_id"], row["architecture_id"], row["request_id"])] = row
    generations = []
    with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                generations.append(json.loads(line))
    semantic_rows = []
    quality_rows = []
    mech_rows = []
    for gen in generations:
        mech = mechanical[(gen["adapter"], gen["arm"], gen["key"])]
        topic = topic_for(gen, codes)
        bundle = context.get(gen["key"]) or {}
        supplied = ""
        if gen["arm"] in {"D", "E", "G"}:
            supplied = ((bundle.get("dense") or {}).get("text")) or ""
        elif gen["arm"] in {"H", "J"}:
            supplied = ((bundle.get("lightrag") or {}).get("text")) or ""
        elif gen["arm"] == "I":
            supplied = ((bundle.get("personarag") or {}).get("text")) or ""
        copied = eight_copy(supplied, gen.get("answer") or "") if supplied else False
        finished = truthy(mech["finished"])
        platform = truthy(mech["platform_ok"])
        direct = topic == "direct"
        partial_ok = topic in {"direct", "partial"}
        joint = finished and platform and direct
        joint_partial = finished and platform and partial_ok
        evidence = codes["evidence"].get(f"{gen['adapter']}|{gen['arm']}|{gen['key']}", codes["evidence_default"])
        semantic_rows.append({
            "adapter": gen["adapter"],
            "architecture_id": gen["arm"],
            "medium": gen["medium"],
            "request_id": gen["key"],
            "topic_code": topic,
            "evidence": evidence,
            "reader": READER,
            "joint_success": joint,
            "joint_including_partial": joint_partial,
        })
        quality = quality_for(mech, topic)
        quality_rows.append({
            "adapter": gen["adapter"],
            "architecture_id": gen["arm"],
            "medium": gen["medium"],
            "request_id": gen["key"],
            **quality,
            "reader": READER,
        })
        style = mech["style_distance"]
        mech_rows.append({
            "adapter": gen["adapter"],
            **{k: mech[k] for k in mech},
            "topic_code": topic,
            "joint_success": joint,
            "joint_including_partial": joint_partial,
            "eight_word_copy": copied,
            "context_supplied": bool(supplied),
            "style_distance": style,
        })
    def write(name: str, rows: list[dict]) -> None:
        with (EXP / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    write("INDEPENDENT_SEMANTIC_ASSESSMENTS.csv", semantic_rows)
    write("INDEPENDENT_WRITING_QUALITY_ASSESSMENTS.csv", quality_rows)
    write("INDEPENDENT_MECHANICAL_RESULTS.csv", mech_rows)

    groups = defaultdict(list)
    for row in mech_rows:
        groups[(row["adapter"], row["architecture_id"], row["medium"])].append(row)

    def mean(rows, finished_only: bool) -> float | None:
        chosen = [float(row["style_distance"]) for row in rows if row["style_distance"] not in {"", "None"} and (truthy(row["finished"]) or not finished_only)]
        if finished_only:
            chosen = [float(row["style_distance"]) for row in rows if truthy(row["finished"]) and row["style_distance"] not in {"", "None"}]
        if not chosen:
            return None
        return round(sum(chosen) / len(chosen), 4)

    summary = []
    for key, rows in sorted(groups.items()):
        n = len(rows)
        finished = sum(1 for row in rows if truthy(row["finished"]))
        platform = sum(1 for row in rows if truthy(row["platform_ok"]))
        direct = sum(1 for row in rows if row["topic_code"] == "direct")
        joint = sum(1 for row in rows if truthy(row["joint_success"]))
        inclusive = sum(1 for row in rows if truthy(row["joint_including_partial"]))
        low, high = wilson(joint, n)
        summary.append({
            "adapter": key[0], "architecture_id": key[1], "medium": key[2], "n": n,
            "finished": finished, "platform_ok": platform, "direct": direct,
            "joint": joint, "joint_including_partial": inclusive,
            "style_all": mean(rows, False), "style_finished": mean(rows, True),
            "finished_only_n": finished,
            "joint_wilson_low": low, "joint_wilson_high": high,
            "seconds_mean": round(sum(float(row["seconds"]) for row in rows) / n, 2),
            "copied": sum(1 for row in rows if truthy(row["eight_word_copy"])),
        })
    write("metrics/arm_summary.csv", summary)

    index = {(row["adapter"], row["architecture_id"], row["request_id"]): row for row in mech_rows}
    comparisons = [
        (("base", "A"), ("pass2", "B"), {"blog": "primary", "x": "descriptive", "linkedin": "descriptive"}),
        (("dpo735", "C"), ("base", "A"), {"x": "primary", "linkedin": "primary", "blog": "descriptive"}),
        (("dpo735", "C"), ("pass2", "B"), {"x": "primary", "linkedin": "primary", "blog": "primary"}),
        (("pass2", "B"), ("pass2", "D"), "exploratory"),
        (("dpo735", "C"), ("dpo735", "E"), "exploratory"),
        (("base", "A"), ("base", "G"), "exploratory"),
        (("base", "G"), ("base", "I"), "exploratory"),
        (("base", "A"), ("base", "F"), "exploratory"),
        (("dpo735", "C"), ("dpo735", "L"), "exploratory"),
        (("pass2", "B"), ("pass2", "K"), "exploratory"),
    ]
    paired = []
    for left, right, family in comparisons:
        for medium in ("blog", "x", "linkedin"):
            keys = sorted({key for (adapter, arm, key), row in index.items() if row["medium"] == medium and (adapter, arm) in {left, right}})
            both = []
            for key in keys:
                a = index.get((*left, key))
                b = index.get((*right, key))
                if a and b:
                    both.append((a, b))
            if not both:
                continue
            label_family = family[medium] if isinstance(family, dict) else family
            for field, label in (("finished", "finished"), ("platform_ok", "platform_ok"), ("joint_success", "joint")):
                only_left = sum(1 for a, b in both if truthy(a[field]) and not truthy(b[field]))
                only_right = sum(1 for a, b in both if truthy(b[field]) and not truthy(a[field]))
                left_n = sum(1 for a, _b in both if truthy(a[field]))
                right_n = sum(1 for _a, b in both if truthy(b[field]))
                p_value = exact_two_sided(only_right, only_left + only_right)
                paired.append({
                    "left": f"{left[0]} {left[1]}",
                    "right": f"{right[0]} {right[1]}",
                    "medium": medium,
                    "metric": label,
                    "n": len(both),
                    "left_count": left_n,
                    "right_count": right_n,
                    "only_left": only_left,
                    "only_right": only_right,
                    "difference_pp": round(100 * (left_n - right_n) / len(both), 1),
                    "exact_two_sided_p": p_value,
                    "family": label_family,
                    "meets_bonferroni_0_0083": bool(label_family == "primary" and p_value is not None and p_value < 0.05 / 6),
                    "bootstrap_low": "",
                    "bootstrap_high": "",
                    "note": "difference_pp is left minus right, in percentage points. Exact p is the two-sided binomial test on discordant pairs.",
                })
            for finished_only, metric in ((False, "style_all"), (True, "style_finished")):
                pairs = []
                for a, b in both:
                    if finished_only and not (truthy(a["finished"]) and truthy(b["finished"])):
                        continue
                    if a["style_distance"] in {"", "None"} or b["style_distance"] in {"", "None"}:
                        continue
                    pairs.append((float(a["style_distance"]), float(b["style_distance"])))
                if len(pairs) < 2:
                    continue
                observed = sum(a - b for a, b in pairs) / len(pairs)
                import random
                rng = random.Random(298)
                samples = []
                for _ in range(2000):
                    draw = [pairs[rng.randrange(len(pairs))] for _ in pairs]
                    samples.append(sum(a - b for a, b in draw) / len(draw))
                samples.sort()
                paired.append({
                    "left": f"{left[0]} {left[1]}",
                    "right": f"{right[0]} {right[1]}",
                    "medium": medium,
                    "metric": metric,
                    "n": len(pairs),
                    "left_count": round(sum(a for a, _b in pairs) / len(pairs), 4),
                    "right_count": round(sum(b for _a, b in pairs) / len(pairs), 4),
                    "only_left": "",
                    "only_right": "",
                    "difference_pp": round(observed, 4),
                    "exact_two_sided_p": "",
                    "family": "descriptive",
                    "meets_bonferroni_0_0083": False,
                    "bootstrap_low": round(samples[50], 4),
                    "bootstrap_high": round(samples[1949], 4),
                    "note": "difference is left minus right; lower style distance is closer. Bootstrap is descriptive.",
                })
    write("PAIRED_STATISTICAL_COMPARISONS.csv", paired)
    (EXP / "metrics/closeout_summary.json").write_text(json.dumps({"arms": summary, "paired": paired}, indent=2), encoding="utf-8")
    print(json.dumps({"semantic": len(semantic_rows), "paired": len(paired)}))


if __name__ == "__main__":
    main()
