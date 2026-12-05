"""Put main-arm drafts on the EXP-004 voice profiles. No generation."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
IND = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
ARCH = ROOT / "experiments/EXP-20261204-004-joint735-inference"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ARCH / "config"))
from host_finetune.voice_distance import style_distance  # noqa: E402
from score import profiles as exp004_profiles  # noqa: E402

HIST = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
HIST_STYLE = {
    "blog": HIST["train_blog_excluding_panel"]["style"],
    "x": HIST["train_x"]["style"],
    "linkedin": HIST["train_linkedin"]["style"],
}


def mean(values):
    nums = [value for value in values if value is not None]
    return None if not nums else round(sum(nums) / len(nums), 4)


def main() -> None:
    style_new, stance_new = exp004_profiles()
    groups = defaultdict(list)
    with (IND / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("arm") not in {"A", "B", "C"}:
                continue
            medium = row["medium"]
            text = row.get("answer") or ""
            groups[(row["adapter"], row["arm"], medium)].append({
                "words": row.get("words"),
                "characters": row.get("characters"),
                "tokens": row.get("tokens"),
                "finished": row.get("finished"),
                "platform_ok": row.get("platform_ok"),
                "style_saved": row.get("style_distance"),
                "style_exp004": style_distance(text, style_new[medium]) if text else None,
                "perspective_exp004": style_distance(text, stance_new[medium]) if text else None,
                "style_historical_profile": style_distance(text, HIST_STYLE[medium]) if text else None,
            })
    # Latest finalists, round 3 only.
    for line in (ARCH / "raw/generations_round3.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["config_id"] not in {"C00", "C06", "C08", "C01", "C03"}:
            continue
        medium = row["medium"]
        text = row.get("text") or ""
        groups[("joint735-exp004", row["config_id"], medium)].append({
            "words": len(text.split()),
            "characters": len(text.strip()),
            "tokens": row.get("new_tokens"),
            "finished": None,
            "platform_ok": None,
            "style_exp004": style_distance(text, style_new[medium]) if text else None,
            "perspective_exp004": style_distance(text, stance_new[medium]) if text else None,
            "style_historical_profile": style_distance(text, HIST_STYLE[medium]) if text else None,
        })
    summary = []
    for key, rows in sorted(groups.items()):
        summary.append({
            "adapter": key[0],
            "arm_or_config": key[1],
            "medium": key[2],
            "n": len(rows),
            "words_mean": mean(row["words"] for row in rows),
            "characters_mean": mean(row["characters"] for row in rows),
            "tokens_mean": mean(row["tokens"] for row in rows),
            "style_saved_historical_profile": mean(row.get("style_saved") for row in rows),
            "style_recomputed_historical_profile": mean(row["style_historical_profile"] for row in rows),
            "style_exp004_profile": mean(row["style_exp004"] for row in rows),
            "perspective_exp004_profile": mean(row["perspective_exp004"] for row in rows),
        })
    (EXP / "metrics/standardized_voice.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
