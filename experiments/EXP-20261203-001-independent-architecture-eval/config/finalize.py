"""Close the books on whatever independent rows have been saved. Does not generate or train."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PY = ROOT / "host_finetune/.venv/Scripts/python.exe"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def load_rows() -> list[dict]:
    path = EXP / "INDEPENDENT_EVALUATION_RESULTS.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rate(rows: list[dict], field: str) -> str:
    if not rows:
        return ""
    hits = sum(1 for row in rows if row.get(field) in {"True", "true", "1"})
    return f"{hits}/{len(rows)}"


def main() -> None:
    subprocess.run([str(PY), "-B", str(EXP / "config/score_saved.py")], cwd=ROOT, check=True)
    subprocess.run([str(PY), "-B", str(EXP / "config/build_dashboard.py")], cwd=ROOT, check=True)
    rows = load_rows()
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["architecture_id"], row["medium"])].append(row)
    summary_path = EXP / "MODEL_ARCHITECTURE_INTERACTIONS.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["architecture_id", "medium", "n", "finished", "platform_ok", "topic_status"])
        writer.writeheader()
        for (arm, medium), group in sorted(grouped.items()):
            writer.writerow({
                "architecture_id": arm,
                "medium": medium,
                "n": len(group),
                "finished": rate(group, "finished"),
                "platform_ok": rate(group, "platform_ok"),
                "topic_status": "pending",
            })
    hashes = {
        "pass2": dir_hash(ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"),
        "dpo735": dir_hash(ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"),
    }
    (EXP / "metrics/adapter_hashes_after.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    lines = [
        "# Independent evaluation status",
        "",
        f"Saved drafts: {len(rows)}.",
        "",
        "Topic, coherence, and perspective codes are pending. Joint success is not computed until those codes exist. Completion and platform compliance below are mechanical scores from completion-assessment.v2.",
        "",
        "| Arm | Medium | Finished | Platform |",
        "| --- | --- | --- | --- |",
    ]
    for (arm, medium), group in sorted(grouped.items()):
        lines.append(f"| {arm} | {medium} | {rate(group, 'finished')} | {rate(group, 'platform_ok')} |")
    lines.extend([
        "",
        f"Pass 2 hash {hashes['pass2']}.",
        f"Step 735 hash {hashes['dpo735']}.",
        "",
        "The DEC-046 route is unchanged. No adapter was installed. No weights were trained.",
        "",
    ])
    (EXP / "MECHANICAL_STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "groups": len(grouped), "hashes_ok": hashes["pass2"].startswith("18ce6586") and hashes["dpo735"].startswith("f3495d98")}))


if __name__ == "__main__":
    main()
