"""Export a small independent human review packet from saved v7 candidates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path


# These eight source IDs were outside the five-source v6 development calibration.
# Selection was frozen before seeing any human labels for these claim versions.
CLAIM_PREFIXES = (
    "16837d196b", "33dc836636", "3f5ea16158", "8c517ef3b3",
    "935e9bea99", "ac38238f1e", "b77f294400", "ddd46806ff",
)


def export(run: Path, out: Path):
    if out.exists():
        raise ValueError("Refusing to overwrite an independent review packet")
    sources = {row["source_id"]: row for row in json.loads((run / "sources.json").read_text())}
    results = {path.stem: json.loads(path.read_text()) for path in (run / "results").glob("*.json")}
    cases, sections = [], []
    for index, prefix in enumerate(CLAIM_PREFIXES, 1):
        matches = [row for key, row in results.items() if key.startswith(prefix)]
        if len(matches) != 1 or matches[0]["decision"] != "automatic_pass_candidate":
            raise ValueError(f"Frozen case missing or no longer a candidate: {prefix}")
        result = matches[0]
        source = sources[result["source_id"]]
        if source["source_id"].startswith("document:"):
            raise ValueError("Old development source cannot enter independent review")
        claim = result["claim"]
        start, end = result["programmatic"]["start"], result["programmatic"]["end"]
        if start is None or source["body"][start:end] != claim["quote"]:
            raise ValueError("Exact evidence binding failed")
        before, after = source["body"][max(0, start - 300):start], source["body"][end:end + 300]
        case_id = f"V7-{index:02d}"
        cases.append({"case_id": case_id, "claim_id": result["claim_id"],
                      "source_id": result["source_id"], "source_sha256": source["body_sha256"],
                      "claim": claim, "automatic_decision": result["decision"],
                      "human_label": None, "reviewer": None, "review_reference": None})
        sections.append(
            f"<section><h2>{case_id}: {html.escape(claim['text'])}</h2>"
            f"<p><a href='{html.escape(source['url'], quote=True)}'>{html.escape(source['title'])}</a></p>"
            f"<p class='context'>{html.escape(before)}<mark>{html.escape(claim['quote'])}</mark>{html.escape(after)}</p>"
            f"<p><b>Structured action:</b> {html.escape(claim['predicate'])} — {html.escape(claim['object'])}</p>"
            f"<p><b>Conditions:</b> {html.escape('; '.join(claim['conditions']) or 'none')} &nbsp;"
            f"<b>Time:</b> {html.escape(claim['time'] or 'none')}</p>"
            "<p><b>Decision:</b> Accept / Reject / Unsure. Does the highlighted source fully support the claim and its scope?</p></section>"
        )
    out.mkdir(parents=True)
    (out / "cases.json").write_text(json.dumps({"version": "ontology-v7-independent-review.v1",
        "created_at": datetime.now(timezone.utc).isoformat(), "source_experiment": run.name,
        "selection_rule": "Eight distinct newly admitted sources; no labels assigned by the exporter.",
        "cases": cases}, ensure_ascii=False, indent=2) + "\n")
    digest = hashlib.sha256((out / "cases.json").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps({"cases_sha256": digest, "case_count": len(cases),
        "human_labels_recorded": 0, "validator_version": "ontology-automation.v7"}, indent=2) + "\n")
    style = "body{font:16px system-ui;max-width:900px;margin:36px auto;line-height:1.5;color:#17202a}section{padding:18px;border:1px solid #cbd5e1;border-radius:10px;margin:20px 0}.context{white-space:pre-wrap;background:#f5f7fb;padding:15px}mark{background:#fff0a8}h2{font-size:20px}"
    (out / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Ontology claim calibration</title>"
        f"<style>{style}</style><h1>Eight-claim calibration sample</h1>"
        "<p>Check each claim against its highlighted source. Reply with V7-01 through V7-08: Accept, Reject, or Unsure. "
        "Accept only when the full meaning, speaker, conditions, numbers, and time match. These are machine candidates, not approved claims.</p>"
        + "".join(sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.out)
