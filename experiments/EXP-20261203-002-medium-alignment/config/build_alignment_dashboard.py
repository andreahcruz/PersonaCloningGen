"""Add the alignment views to the research dashboard without rewriting DEC-049 data."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DASH = ROOT / "research_dashboard"
INDEX = DASH / "index.html"

SOURCES = {
    "dpo_579": ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/preference_pairs.jsonl",
    "dpo_735": ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl",
    "dpo_114": ROOT / "experiments/EXP-20261202-005-social-topic-dpo/SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl",
}
PICKS = [
    ("original_qlora", "undifferentiated_style"),
    ("checkpoint_250", "complete_blog"),
    ("checkpoint_250", "context_free_x"),
    ("coverage_sft", "complete_blog"),
    ("coverage_sft", "context_free_x"),
    ("coverage_sft", "topic_conditioned_x"),
    ("coverage_sft", "medium_guidance"),
    ("coverage_sft", "dense_retrieval"),
    ("coverage_sft", "required_facts"),
    ("dpo_735", "topic_conditioned_x"),
    ("dpo_735", "required_facts"),
    ("dpo_114", "topic_conditioned_x"),
]


def clip(text: str, limit: int = 700) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def line_at(path: Path, number: int) -> dict:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index == number:
                return json.loads(line)
    return {}


def examples() -> list[dict]:
    rows = [json.loads(line) for line in (EXP / "metrics/representative_rows.jsonl").open(encoding="utf-8")]
    found = {(row["campaign"], row["category"]): row for row in rows}
    picked = []
    for key in PICKS:
        row = found[key]
        item = {
            "campaign": row["campaign"],
            "category": row["category"],
            "user": clip(row.get("user") or ""),
            "system": clip(row.get("system") or ""),
            "supervised": clip(row.get("output") or ""),
            "prompt_tokens": (row.get("tokens") or {}).get("prompt_tokens"),
            "supervised_tokens": (row.get("tokens") or {}).get("supervised_tokens"),
            "chosen": "",
            "rejected": "",
        }
        source = SOURCES.get(row["campaign"])
        if source and row.get("line"):
            raw = line_at(source, int(row["line"]))
            item["chosen"] = clip(raw.get("chosen") or "")
            item["rejected"] = clip(raw.get("rejected") or "")
            item["supervised"] = item["chosen"] or item["supervised"]
        picked.append(item)
    return picked


def alignment_rows() -> list[dict]:
    kept = []
    with (EXP / "TRAINING_INFERENCE_ALIGNMENT_MATRIX.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["campaign"] in {"coverage_sft", "dpo_735", "checkpoint_250"} and int(row["rows"] or 0) > 0:
                kept.append({
                    "campaign": row["campaign"],
                    "component": row["component"],
                    "status": row["status"],
                    "rows": int(row["rows"]),
                    "note": (row.get("note") or "")[:240],
                })
    return kept


def training_status() -> dict:
    path = EXP / "metrics/x.jsonl"
    last = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                last = json.loads(line)
    pack = json.loads((EXP / "metrics/x_pack.json").read_text(encoding="utf-8"))
    return {
        "phase": "x",
        "packed_rows": pack["packed"],
        "planned_steps": pack["steps"],
        "supervised_tokens": pack["supervised_tokens"],
        "logged_step": last.get("step"),
        "logged_loss": last.get("loss"),
        "seconds_per_step": last.get("seconds"),
        "context_pair": "both arms finished, 2541 rows, 636 steps, 1722572 supervised tokens",
        "linkedin_only": "prepared, not launched",
        "installed": False,
    }


def svg(rows: list[dict]) -> None:
    coverage = [row for row in rows if row["campaign"] == "coverage_sft"]
    colors = {"A": "#2f6f4e", "B": "#3d6f8f", "C": "#b07d2a", "D": "#8a8175", "E": "#8d3b32"}
    height = 36 * len(coverage) + 40
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" viewBox="0 0 880 {height}">',
        '<rect width="880" height="100%" fill="#f6f4ef"/>',
        '<text x="16" y="24" font-family="Segoe UI, sans-serif" font-size="16">Coverage training versus later inference</text>',
    ]
    for index, row in enumerate(coverage):
        y = 40 + index * 36
        parts.append(f'<rect x="280" y="{y}" width="70" height="24" fill="{colors.get(row["status"], "#333")}"/>')
        parts.append(f'<text x="16" y="{y + 16}" font-family="Segoe UI, sans-serif" font-size="13">{row["component"]}</text>')
        parts.append(f'<text x="304" y="{y + 16}" font-family="Segoe UI, sans-serif" font-size="13" fill="white">{row["status"]}</text>')
        parts.append(f'<text x="360" y="{y + 16}" font-family="Segoe UI, sans-serif" font-size="13">{row["rows"]} rows</text>')
    parts.append("</svg>")
    figure = DASH / "figures/alignment_coverage.svg"
    figure.write_text("".join(parts), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [row["component"] for row in coverage][::-1]
    statuses = [row["status"] for row in coverage][::-1]
    color_list = [colors.get(status, "#333333") for status in statuses]
    figure_png, axis = plt.subplots(figsize=(8, 0.38 * max(1, len(labels)) + 0.6))
    axis.barh(labels, [1] * len(labels), color=color_list)
    for index, status in enumerate(statuses):
        axis.text(0.5, index, status, color="white", ha="center", va="center")
    axis.set_xlim(0, 1)
    axis.set_xticks([])
    axis.set_title("Coverage training versus later inference")
    figure_png.tight_layout()
    figure_png.savefig(DASH / "figures/alignment_coverage.png", dpi=120)
    plt.close(figure_png)


def read_csv(name: str) -> list[dict]:
    path = EXP / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_data() -> dict:
    payload = {
        "examples": examples(),
        "alignment": alignment_rows(),
        "training": training_status(),
        "specialist": read_csv("SPECIALIST_COMPARISON_RESULTS.csv"),
        "matched": read_csv("MATCHED_CONTEXT_ALIGNMENT_RESULTS.csv"),
        "grounding": read_csv("GROUNDED_ARCHITECTURE_RESULTS.csv"),
        "fulltext_changes": list(csv.DictReader((EXP / "metrics/fulltext_classification_changes.csv").open(encoding="utf-8"))),
        "evidence_checker": json.loads((EXP / "metrics/evidence_checker.json").read_text(encoding="utf-8")),
        "isolation": "No new untouched independent set. 346 URLs are protected and were not opened. Development panel: 21 holdout prompts. Grounding benchmark: 16 counterfactual prompts.",
    }
    (DASH / "alignment_data.js").write_text("const ALIGNMENT = " + json.dumps(payload) + ";\n", encoding="utf-8")
    svg(payload["alignment"])
    return payload


FUNCTIONS = r"""
function trainingInputs() {
  const rows = (ALIGNMENT.examples || []).map(row => `<tr><td>${row.campaign}</td><td>${row.category}</td><td><pre>${escapeText(row.system)}</pre></td><td><pre>${escapeText(row.user)}</pre></td><td><pre>${escapeText(row.supervised)}</pre></td><td><pre>${escapeText(row.chosen)}</pre></td><td><pre>${escapeText(row.rejected)}</pre></td><td>${row.prompt_tokens || ""} / ${row.supervised_tokens || ""}</td></tr>`).join("");
  return `<div class="card"><p>Actual recovered rows, clipped for the page. The full recoveries are in EXP-20261203-002. This view is not a leaderboard and it does not include the protected reserve.</p>
  <table><tr><th>Campaign</th><th>Category</th><th>System</th><th>User</th><th>Supervised or chosen</th><th>Chosen</th><th>Rejected</th><th>Prompt / supervised tokens</th></tr>${rows}</table></div>`;
}
function tableFrom(rows, columns) {
  if (!rows || !rows.length) return "<p>No development generations scored yet.</p>";
  const head = columns.map(item => `<th>${item}</th>`).join("");
  const body = rows.map(row => `<tr>${columns.map(item => `<td>${escapeText(row[item])}</td>`).join("")}</tr>`).join("");
  return `<table><tr>${head}</tr>${body}</table>`;
}
function specializationView() {
  const train = ALIGNMENT.training || {};
  return `<div class="card"><p>Development panel only. This is not the DEC-049 independent leaderboard and no checkpoint is installed. X-only: ${train.packed_rows} rows, ${train.planned_steps} steps, ${train.supervised_tokens} supervised tokens, final logged loss ${train.logged_loss}. Context pair: ${train.context_pair}. LinkedIn-only: ${train.linkedin_only}.</p>
  ${tableFrom(ALIGNMENT.specialist, ["adapter","medium","n","finished","platform_ok","style_mean","characters_mean","evidence_class"])}
  <p>Matched blog comparison. Inference context is either none or the same renderer used in context-aware training. Required-fact hits are blank here because this pair did not train required facts.</p>
  ${tableFrom(ALIGNMENT.matched, ["model","inference_context","medium","n","finished","style_mean","required_fact_hits","status"])}
  <img src="figures/development_x_completion.svg" alt="Development X completion"/>
  <img src="figures/alignment_coverage.svg" alt="Coverage alignment grades"/></div>`;
}
function contextMatrix() {
  const rows = (ALIGNMENT.alignment || []).map(row => `<tr><td>${row.campaign}</td><td>${row.component}</td><td>${row.status}</td><td>${row.rows}</td><td>${escapeText(row.note)}</td></tr>`).join("");
  return `<div class="card"><p>A explicitly and consistently trained. B partially trained. C present but usually unnecessary. D absent. E represented differently at training and inference. Grades are for the recovered rows. They are not generation scores.</p>
  <table><tr><th>Campaign</th><th>Component</th><th>Status</th><th>Rows</th><th>Note</th></tr>${rows}</table></div>`;
}
function groundingView() {
  const checker = ALIGNMENT.evidence_checker || {};
  const changes = (ALIGNMENT.fulltext_changes || []).map(row => `<tr><td>${row.adapter} ${row.arm} ${row.request_id}</td><td>${row.field}</td><td>${row.original}</td><td>${row.supplemental}</td><td>${row.joint_success_original}</td><td>${row.joint_success_if_supplemental_topic_replaced_original}</td></tr>`).join("");
  return `<div class="card"><p>${escapeText(ALIGNMENT.isolation || "")}</p>
  <p>Evidence checker on the 16 registered development items: reference pass ${checker.reference_targets_pass}/${checker.benchmark_rows}. Swap caught ${checker.swapped_forbidden_caught}. Omission caught ${checker.omitted_required_caught}. Invented amount flagged ${checker.invented_amount_flagged}. Generations scored by that checker before model generation: ${checker.generations_scored}.</p>
  ${tableFrom(ALIGNMENT.grounding, ["generator","evidence","n","required_recall","forbidden_intrusions","status"])}
  <img src="figures/development_grounding.svg" alt="Development grounding recall"/>
  <p>Supplemental full-text blog codes. The original independent joint counts are not replaced.</p>
  <table><tr><th>Draft</th><th>Field</th><th>Original</th><th>Supplemental</th><th>Original joint</th><th>Joint if the supplemental topic replaced the original</th></tr>${changes}</table></div>`;
}
function escapeText(value) {
  return String(value || "").replace(/[&<>]/g, item => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[item]));
}
"""


def patch_index() -> None:
    text = INDEX.read_text(encoding="utf-8")
    if "alignment_data.js" not in text:
        text = text.replace("<script>\nconst DATA", '<script src="alignment_data.js"></script>\n<script>\nconst DATA', 1)
    old_views = '''const views = [
  ["A", "Overview"],
  ["B", "Models"],
  ["C", "Heatmaps"],
  ["D", "Common subset"],
  ["E", "Drafts"],
  ["F", "Conclusions"],
  ["G", "Limitations"],
  ["H", "Lineage"],
  ["I", "Route"]
];'''
    new_views = '''const views = [
  ["A", "Overview"],
  ["B", "Models"],
  ["C", "Heatmaps"],
  ["D", "Common subset"],
  ["E", "Drafts"],
  ["F", "Conclusions"],
  ["G", "Limitations"],
  ["H", "Lineage"],
  ["I", "Route"],
  ["J", "Training inputs"],
  ["K", "Specialization"],
  ["L", "Context alignment"],
  ["M", "Grounding"]
];'''
    if '["J", "Training inputs"]' not in text:
        if old_views not in text:
            raise SystemExit("view list was not found")
        text = text.replace(old_views, new_views, 1)
    start = text.find("function trainingInputs")
    show = text.find("function show(id, button)")
    if start != -1 and show != -1 and start < show:
        text = text[:start] + FUNCTIONS.strip() + "\n" + text[show:]
    elif "function trainingInputs" not in text:
        text = text.replace("function show(id, button) {", FUNCTIONS + "\nfunction show(id, button) {", 1)
    old_render = '''  if (id === "I") return route();
  return route();'''
    # The actual render ends with `return route();` after H.
    needle = '''  if (id === "H") return lineage();
  return route();'''
    replacement = '''  if (id === "H") return lineage();
  if (id === "J") return trainingInputs();
  if (id === "K") return specializationView();
  if (id === "L") return contextMatrix();
  if (id === "M") return groundingView();
  return route();'''
    if 'if (id === "J") return trainingInputs();' not in text:
        if needle not in text:
            raise SystemExit("render tail was not found")
        text = text.replace(needle, replacement, 1)
    header = "Local view of the independent closeout. The proposed route is not installed. No server is required."
    extra = "Local view of the independent closeout. Views A through I are that closeout. Views J through M are the separate DEC-050 audit and are not a second leaderboard."
    text = text.replace(header, extra, 1)
    INDEX.write_text(text, encoding="utf-8")


def main() -> None:
    payload = write_data()
    patch_index()
    print(json.dumps({"examples": len(payload["examples"]), "alignment": len(payload["alignment"]), "step": payload["training"]["logged_step"]}))


if __name__ == "__main__":
    main()
