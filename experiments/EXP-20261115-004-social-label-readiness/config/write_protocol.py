"""Write the validation protocol before the fresh sample is labeled."""
import hashlib
import json
from pathlib import Path
import classify_content
import label_social_v4 as labeler

out = Path(__file__).resolve().parents[1]
protocol = {
    "written_before_fresh_labels": True,
    "seed": labeler.SEED,
    "per_cell": labeler.PER_CELL,
    "classifier_version": classify_content.VERSION,
    "classifier_sha256": hashlib.sha256(Path(classify_content.__file__).read_bytes()).hexdigest(),
    "prompt_version": labeler.PROMPT_VERSION,
    "prompt_sha256": labeler.prompt_sha(),
    "model": labeler.PRIMARY_MODEL,
    "temperature": 0,
    "excluded_sources": [
        "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT.jsonl",
        "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT_RERUN.jsonl",
        "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_VALIDATION.jsonl",
        "experiments/EXP-20261115-003-expanded-coverage-proposal/REGRESSION_LABELS.jsonl",
        "experiments/EXP-20261115-003-expanded-coverage-proposal/FRESH_V3_LABELS.jsonl",
        "experiments/EXP-20261115-004-social-label-readiness/raw/dev_spotcheck.jsonl",
    ],
    "sample": "Up to 4 admitted-train posts per platform per content class, after those exclusions.",
    "model_called_only_when": "topic_eligible is true",
    "pass_for_bulk_labeling": [
        "The auditor finds no accepted topic on a post that is an advertisement, job ad, event schedule, or link pointer.",
        "The auditor finds no stance reversal in an accepted topic.",
        "The auditor finds no accepted topic that is only a generic slogan or that states the post's conclusion.",
        "Incorrect abstentions are reported. They block bulk labeling only when accepted labels are also unsafe.",
    ],
    "frozen_after": "The prompt and classifier are not edited after FRESH_V4_LABELS.jsonl is written.",
}
(out / "config" / "validation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
print(protocol["prompt_sha256"])
print(protocol["classifier_sha256"])
