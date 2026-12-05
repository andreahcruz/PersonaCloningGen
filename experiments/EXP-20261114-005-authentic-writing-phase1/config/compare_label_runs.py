"""Compare the v1 social labels with the v2 rerun. Does not change either file."""
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
V1 = OUT / "SOCIAL_LABEL_PILOT.jsonl"
V2 = OUT / "SOCIAL_LABEL_PILOT_RERUN.jsonl"
WATCH = {
    "x-004", "x-006", "x-008", "x-010", "x-014", "x-015", "x-016", "x-017", "x-018",
    "x-022", "x-024", "x-026", "x-027", "x-028", "x-029", "x-032", "x-035", "x-038",
    "x-045", "x-046", "x-047", "x-050", "x-055", "x-067", "x-068", "x-069", "x-072",
    "x-075", "x-076", "x-077", "x-080", "x-090", "x-091",
    "linkedin-003", "linkedin-004", "linkedin-012", "linkedin-017", "linkedin-025",
    "linkedin-028", "linkedin-030", "linkedin-032", "linkedin-050", "linkedin-051",
    "linkedin-052", "linkedin-061", "linkedin-063", "linkedin-066", "linkedin-076",
    "linkedin-085", "linkedin-086", "linkedin-087", "linkedin-090", "linkedin-099",
}


def load(path: Path) -> dict:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["pilot_id"]] = row
    return rows


def main() -> None:
    old = load(V1)
    new = load(V2)
    print("v1", len(old), "v2", len(new), "missing", sorted(set(old) - set(new))[:10])
    for medium in ("x", "linkedin"):
        group = [row for row in new.values() if row["pilot_id"].startswith(medium)]
        print(
            medium,
            "n", len(group),
            "abstain", sum(row["abstain"] for row in group),
            "angle", sum(bool(row.get("angle")) for row in group),
            "rules", dict(Counter(row.get("abstain_rule") or "model" for row in group if row["abstain"])),
            "angle_suppressed", sum(bool(row.get("angle_suppressed")) for row in group),
            "short_with_angle", sum(row["words"] < 40 and bool(row.get("angle")) for row in group),
        )
    for pilot_id in sorted(WATCH, key=lambda item: (item.split("-")[0], int(item.split("-")[1]))):
        before = old.get(pilot_id)
        after = new.get(pilot_id)
        if not before or not after:
            print(pilot_id, "MISSING")
            continue
        print(
            f"{pilot_id:16} words={after['words']:4} "
            f"v1={'ABS' if before['abstain'] else 'LAB'} "
            f"v2={'ABS' if after['abstain'] else 'LAB':3} "
            f"rule={after.get('abstain_rule') or '-':16} "
            f"angle={'-' if not after.get('angle') else 'yes':3} "
            f"sup={after.get('angle_suppressed') or '-'}"
        )
        if not after["abstain"]:
            print("   topic:", after.get("topic"))
            if after.get("angle"):
                print("   angle:", after.get("angle"))


if __name__ == "__main__":
    main()
