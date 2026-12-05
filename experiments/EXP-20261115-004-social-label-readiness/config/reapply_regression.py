"""Reapply the frozen mechanical gates to the regression packets. Does not call the model."""
import json
from pathlib import Path
import label_social_v4 as labeler

out = Path(__file__).resolve().parents[1]
packets = list(labeler.read_jsonl(out / "raw" / "regression_packets.jsonl"))
public = out / "REGRESSION_LABELS.jsonl"
with public.open("w", encoding="utf-8") as handle:
    for row in packets:
        content = {key: row[key] for key in (
            "classifier_version", "content_class", "style_eligible", "topic_eligible", "reject_reason", "class_reasons"
        )}
        label = labeler.apply_label(row["body"], content, row.get("raw_label"))
        record = {key: row[key] for key in row if key not in label and key not in {"body", "raw_label", "proposed_instruction", "topic", "abstain", "ambiguity", "risks", "abstain_rule", "angle", "topic_accept"}}
        record.update(label)
        record["proposed_instruction"] = labeler.instruction_for(row["source"], label)
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(row["pilot_id"], label.get("abstain_rule") or label.get("topic"))
