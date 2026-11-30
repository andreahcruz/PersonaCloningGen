#!/usr/bin/env python3
"""Export a readable human source-admission worksheet from the frozen pilot catalog."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("experiments/EXP-20261124-002-ontology-automation/sources.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    rows = json.loads(args.sources.read_text(encoding="utf-8"))
    pending = [row for row in rows if row.get("author_status") != "human_admitted"]
    pending.sort(key=lambda row: row["development_question_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cards: list[str] = []
    for row in pending:
        body = row["body"]
        body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        preview = body[:700] + ("…" if len(body) > 700 else "")
        question = row["development_question_id"].replace("dev_candidate_", "")
        cards.append(
            "<article><h2>Source " + html.escape(question) + " — " + html.escape(row["topic_area"]) + "</h2>"
            "<h3>" + html.escape(row["title"]) + "</h3>"
            "<p><a target=\"_blank\" rel=\"noreferrer\" href=\"" + html.escape(row["url"], quote=True) + "\">Open original article</a></p>"
            "<p><b>Frozen-copy SHA-256:</b> <code>" + body_hash + "</code></p>"
            "<p><b>Dataset status:</b> source admission still pending. This is a candidate selected for one of Kevin’s development questions; that is not evidence that every sentence is Jason Lemkin’s.</p>"
            "<details><summary>Show frozen text preview</summary><pre>" + html.escape(preview) + "</pre>"
            "<p>Captured text length: " + str(len(body)) + " characters. The complete frozen body and provenance remain in the source catalog.</p></details>"
            "<p><b>Your decision:</b> Check the original page/byline and the frozen text. Reply with this source number as <code>approve</code>, <code>reject</code>, or <code>unsure</code>. Approving a source permits candidate extraction only; every claim still gets automated checks and its own review/status.</p></article>"
        )
    document = (
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Ontology source admission review</title>"
        "<style>body{max-width:980px;margin:32px auto;padding:0 18px;font:16px/1.55 system-ui;color:#172033;background:#f5f7fb}h1{line-height:1.15}article{background:white;border:1px solid #dbe2ee;border-radius:14px;padding:20px;margin:18px 0}h2{margin:0 0 6px;color:#23437a}h3{margin:8px 0}a{color:#1259bc}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f9;padding:14px;border-radius:8px}code{overflow-wrap:anywhere}.notice{background:#fff6d9;border:1px solid #ead78e;padding:14px;border-radius:10px}</style>"
        "<h1>Source admission review</h1><p class=\"notice\"><b>What you’re deciding:</b> may this frozen article be used to extract candidate claims because the source is appropriately attributable to Jason Lemkin? You are not being asked to validate every claim now. A source approval never turns an extracted claim into a human-approved fact.</p>"
        "<p>Five sources already admitted remain unchanged. This page contains only the 19 pending articles from Kevin’s 24-question development set. Please use each number in your reply; for example: <code>06 approve, 07 unsure, 08 reject…</code> It is okay to approve only some.</p>"
        + "".join(cards) + "</html>"
    )
    args.out.write_text(document, encoding="utf-8")
    print(json.dumps({"pending_sources": len(pending), "already_admitted": len(rows) - len(pending), "worksheet": str(args.out.resolve())}, indent=2))


if __name__ == "__main__":
    main()
