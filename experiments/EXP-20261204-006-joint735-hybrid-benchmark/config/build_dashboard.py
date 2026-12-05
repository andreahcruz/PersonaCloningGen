"""Write the standalone comparison page from metrics/comparison.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP  # noqa: E402

ARMS = ["Base 8B", "DPO Pass 2", "Joint735 standalone", "Joint735 Hybrid"]
MEDIUMS = ("blog", "linkedin", "x")


def cell(value) -> str:
    if value is None:
        return '<td class="missing">—</td>'
    return f"<td>{value}</td>"


def fraction(value, n) -> str:
    if value is None:
        return "—"
    return f"{value}/{n}"


def row_class(arm: str) -> str:
    if arm == "Joint735 Hybrid":
        return "contract"
    return "historical"


def bars(rows: list[dict], key: str, n_key: str = "n") -> str:
    parts = []
    for row in rows:
        value = row.get(key)
        n = row.get(n_key) or 1
        width = 0 if value is None else round(100 * value / n, 1)
        label = "—" if value is None else f"{value}/{n}"
        parts.append(
            f'<div class="meter"><span>{row["arm_name"]}</span>'
            f'<div class="track"><div class="bar {row_class(row["arm_name"])}" style="width:{width}%"></div></div>'
            f'<span>{label}</span></div>'
        )
    return "\n".join(parts)


def table_for(medium: str, rows: list[dict], profiles: dict, author: dict) -> str:
    head = """<table>
<tr><th>Arm</th><th>Contract</th><th>N</th><th>Unique requests</th><th>Semantic joint</th><th>Direct</th><th>Partial</th><th>Neighboring</th><th>Unrelated</th><th>Ambiguous</th><th>Finished</th><th>Platform</th><th>Style 2026-12-01</th><th>Style first-300</th><th>Perspective 2026-12-01</th><th>Perspective first-300</th><th>Words median</th><th>Chars median</th><th>Tokens median</th><th>Copy</th><th>Repetition</th><th>Retrieval s</th><th>Generation s</th></tr>
"""
    body = []
    for row in rows:
        contract = "production-contract.v1" if row["arm_name"] == "Joint735 Hybrid" else "historical no-context"
        body.append(
            f'<tr class="{row_class(row["arm_name"])}">'
            f'<td>{row["arm_name"]}</td><td>{contract}</td>'
            f'<td>{row["n"]}</td><td>{row["unique_requests"]}</td>'
            f'{cell(None if row["semantic_joint"] is None else fraction(row["semantic_joint"], row["n"]))}'
            f'{cell(fraction(row["topic_direct"], row["n"]) if row["topic_coded"] else None)}'
            f'{cell(row["topic_partial"] if row["topic_coded"] else None)}'
            f'{cell(row["topic_neighboring"] if row["topic_coded"] else None)}'
            f'{cell(row["topic_unrelated"] if row["topic_coded"] else None)}'
            f'{cell(row["topic_ambiguous"] if row["topic_coded"] else None)}'
            f'<td>{fraction(row["finished"], row["n"])}</td>'
            f'<td>{fraction(row["platform_ok"], row["n"])}</td>'
            f'<td>{row["style_distance_20261201_mean"]}</td>'
            f'<td>{row["style_distance_first300_mean"]}</td>'
            f'<td>{row["perspective_distance_20261201_mean"]}</td>'
            f'<td>{row["perspective_distance_first300_mean"]}</td>'
            f'<td>{row["words_median"]}</td><td>{row["characters_median"]}</td><td>{row["output_tokens_median"]}</td>'
            f'<td>{fraction(row["copy_fail"], row["n"])}</td>'
            f'<td>{fraction(row["repetition"], row["n"])}</td>'
            f'{cell(row["retrieval_seconds_mean"])}'
            f'<td>{row["generation_seconds_mean"]}</td></tr>'
        )
    author_line = ""
    if medium in author:
        author_line = (
            f'<p class="note">Author train {medium}: n={author[medium]["n"]}, '
            f'words p50={author[medium]["words"]["p50"]}, '
            f'characters p50={author[medium]["characters"]["p50"]}, '
            f'p90 characters={author[medium]["characters"]["p90"]}.</p>'
        )
    profile = profiles["dec2026"][medium]
    fresh = profiles["first300"][medium]
    return (
        f"<h2>{medium.title()}</h2>"
        f'<p class="note">Panel independent-20261203. '
        f'2026-12-01 profile {profile["id"]} n={profile["n"]} style hash {profile["style_hash"][:12]}. '
        f'First-300 profile {fresh["id"]} n={fresh["n"]} style hash {fresh["style_hash"][:12]}. '
        f'The two distances are not interchangeable. Gray rows share the historical generation contract. '
        f'The marked hybrid row uses production-contract.v1 on the same requests.</p>'
        f"{author_line}{head}{''.join(body)}</table>"
        f"<h3>Semantic joint, {medium}</h3>{bars(rows, 'semantic_joint')}"
    )


def main() -> None:
    payload = json.loads((EXP / "metrics/comparison.json").read_text(encoding="utf-8"))
    grouped = {medium: [] for medium in MEDIUMS}
    for row in payload["per_medium"]:
        if row["medium"] in grouped and row["arm_name"] in ARMS:
            grouped[row["medium"]].append(row)
    for medium in grouped:
        grouped[medium].sort(key=lambda row: ARMS.index(row["arm_name"]))
    sections = "\n".join(
        table_for(medium, grouped[medium], payload["profiles"], payload["author_lengths"])
        for medium in MEDIUMS
    )
    wording_rows = payload.get("unique_requests") or []
    wording = ["<h2>Social requests by unique wording</h2>",
               "<p class=\"note\">Thirty X rows use seven wordings. Thirty LinkedIn rows use eight. Each cell is a count for that wording, not a significance test. A dash means the topic reading was not joined.</p>",
               "<table><tr><th>Medium</th><th>Request</th><th>N</th><th>Base joint</th><th>Pass 2 joint</th><th>Standalone joint</th><th>Hybrid joint</th><th>Hybrid chars, median</th></tr>"]
    for row in wording_rows:
        wording.append(
            "<tr class=\"historical\">"
            f"<td>{row['medium']}</td><td>{row['request']}</td><td>{row['n_per_arm']}</td>"
            f"<td>{row.get('Base 8B semantic_joint')}</td>"
            f"<td>{row.get('DPO Pass 2 semantic_joint')}</td>"
            f"<td>{row.get('Joint735 standalone semantic_joint')}</td>"
            f"<td>{row.get('Joint735 Hybrid semantic_joint')}</td>"
            f"<td>{row.get('Joint735 Hybrid chars_median')}</td>"
            "</tr>"
        )
    wording.append("</table>")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Joint735 Hybrid historical comparison</title>
<style>
  body {{ font-family: "Segoe UI", sans-serif; margin: 24px; color: #1c1917; background: #fafaf9; }}
  h1 {{ font-size: 1.4rem; }}
  h2 {{ font-size: 1.05rem; margin-top: 1.6rem; }}
  p, li {{ max-width: 76rem; line-height: 1.45; }}
  table {{ border-collapse: collapse; margin: 8px 0 16px; font-size: 0.78rem; }}
  th, td {{ border: 1px solid #d6d3d1; padding: 4px 6px; text-align: right; vertical-align: top; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #e7e5e4; }}
  .note {{ color: #44403c; font-size: 0.85rem; }}
  .historical {{ background: #f5f5f4; }}
  .contract {{ background: #eff6ff; }}
  .unmatched {{ background: #fff7ed; }}
  .missing {{ color: #78716c; }}
  .track {{ background: #e7e5e4; width: 180px; height: 12px; display: inline-block; vertical-align: middle; }}
  .bar {{ height: 12px; }}
  .bar.historical {{ background: #44403c; }}
  .bar.contract {{ background: #1d4ed8; }}
  .meter {{ display: flex; gap: 8px; align-items: center; margin: 4px 0; font-size: 0.85rem; }}
  .meter span:first-child {{ width: 11rem; }}
</style>
</head>
<body>
<h1>Joint735 Hybrid on the independent 90</h1>
<p>{payload["caveat"]}</p>
<p class="note">Metrics: completion-assessment.v2, semantic_joint.v1, lexical_joint.v1 as a diagnostic, voice_distance.style_distance, and the established perspective features. No weighted composite and no significance marks. A dash is a missing measurement, not a zero. Blue rows are the new contract. Gray rows are the historical contract. Orange, when present, is an unmatched panel.</p>
<p class="note">Lexical topic overlap is inapplicable when a request has fewer than two eligible content words. It is not the decision metric.</p>
{sections}
{''.join(wording)}
<h2>Not in this matched comparison</h2>
<table>
<tr><th>Artifact</th><th>Status on this 90-prompt panel</th></tr>
<tr class="unmatched"><td>October Models E and F</td><td class="missing">Different panel. Not merged.</td></tr>
<tr class="unmatched"><td>Checkpoint 250</td><td class="missing">No matching 90-prompt artifact.</td></tr>
<tr class="unmatched"><td>DPO Pass 1</td><td class="missing">No matching 90-prompt artifact.</td></tr>
<tr class="unmatched"><td>Interleaved step 3632</td><td class="missing">No matching 90-prompt artifact.</td></tr>
<tr class="unmatched"><td>Northwind 18</td><td>Separate planted-fact table. Not part of the 90.</td></tr>
</table>
<h2>Grounding</h2>
<p class="note">Retrieval-off arms do not receive a grounding score of zero. Blog grounding is a reading of the saved evidence, reported beside this page in REPORT.md. Extra numbers are not automatic hallucinations.</p>
</body>
</html>
"""
    path = EXP / "ARCHITECTURE_COMPARISON.html"
    path.write_text(html, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
