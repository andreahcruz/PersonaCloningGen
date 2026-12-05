"""Build the offline research dashboard from registries and saved generations."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DASH = ROOT / "research_dashboard"
COLORS = {
    "base": "#4C78A8",
    "pass2": "#F58518",
    "dpo735": "#54A24B",
    "rejected": "#E45756",
    "historical": "#9D755D",
}


def load_json(path: Path, fallback):
    if not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def generations() -> list[dict]:
    path = EXP / "raw/generations.jsonl"
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                row["panel"] = "independent-20261203"
                row["evaluation_status"] = "independent"
                rows.append(row)
    return rows


def svg_lineage(models: list[dict], edges: list[list[str]]) -> str:
    names = {row["id"]: row["name"] for row in models}
    columns = [
        ["base-llama31-8b-instruct"],
        ["qlora-repaired", "qlora-relabel", "checkpoint-250", "joint-step120"],
        ["dpo-pass1-step4000", "coverage-step3632", "interleaved-step3632"],
        ["pass2", "dpo-step579", "second-epoch", "dpo-step735"],
        ["topic-dpo-step86"],
    ]
    pos = {}
    for column, ids in enumerate(columns):
        for row, model_id in enumerate(ids):
            pos[model_id] = (40 + column * 230, 40 + row * 90)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="460" viewBox="0 0 1200 460">',
        '<rect width="1200" height="460" fill="#ffffff"/>',
        '<text x="20" y="24" font-family="Segoe UI, sans-serif" font-size="14">Model lineage. The second epoch and DPO 579 are not parents of step 735.</text>',
    ]
    for parent, child in edges:
        if parent not in pos or child not in pos:
            continue
        x1, y1 = pos[parent]
        x2, y2 = pos[child]
        parts.append(f'<line x1="{x1+180}" y1="{y1+18}" x2="{x2}" y2="{y2+18}" stroke="#8a8f98" stroke-width="1.4"/>')
    for model_id, (x, y) in pos.items():
        color = COLORS["rejected"] if "rejected" in names.get(model_id, "").lower() or model_id == "topic-dpo-step86" else COLORS["historical"]
        if model_id == "pass2":
            color = COLORS["pass2"]
        if model_id == "dpo-step735":
            color = COLORS["dpo735"]
        if model_id == "base-llama31-8b-instruct":
            color = COLORS["base"]
        label = names.get(model_id, model_id)[:32]
        parts.append(f'<rect x="{x}" y="{y}" width="180" height="36" rx="4" fill="{color}"/>')
        parts.append(f'<text x="{x+8}" y="{y+23}" fill="#ffffff" font-family="Segoe UI, sans-serif" font-size="11">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    models = load_json(EXP / "CANONICAL_MODEL_REGISTRY.json", {"models": []})
    architectures = load_json(EXP / "CANONICAL_ARCHITECTURE_REGISTRY.json", {"architectures": []})
    experiments = load_json(EXP / "CANONICAL_EXPERIMENT_REGISTRY.json", {"experiments": []})
    lineage = load_json(EXP / "MODEL_LINEAGE_GRAPH.json", {"edges": []})
    development = load_json(
        ROOT / "experiments/EXP-20261202-005-social-topic-dpo/metrics/joint_summary.json", {}
    )
    rows = generations()
    semantic = {}
    semantic_path = EXP / "INDEPENDENT_SEMANTIC_ASSESSMENTS.csv"
    if semantic_path.is_file():
        import csv
        with semantic_path.open(encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                semantic[(item["adapter"], item["architecture_id"], item["request_id"])] = item
    for row in rows:
        item = semantic.get((row.get("adapter"), row.get("arm"), row.get("key")), {})
        row["topic_code"] = item.get("topic_code", "")
        row["joint_success"] = item.get("joint_success", "")
    summary = load_json(EXP / "metrics/closeout_summary.json", {"arms": [], "paired": []})
    reconciliation = load_json(EXP / "metrics/cell_reconciliation.json", {"by_arm": {}, "planned": 540})
    DASH.mkdir(parents=True, exist_ok=True)
    (DASH / "data").mkdir(exist_ok=True)
    (DASH / "figures").mkdir(exist_ok=True)
    for name in (
        "CANONICAL_MODEL_REGISTRY.json",
        "CANONICAL_ARCHITECTURE_REGISTRY.json",
        "CANONICAL_EXPERIMENT_REGISTRY.json",
        "MODEL_LINEAGE_GRAPH.json",
        "FROZEN_INDEPENDENT_EVALUATION_MANIFEST.json",
        "INDEPENDENT_SAMPLE_MANIFEST.json",
    ):
        source = EXP / name
        if source.is_file():
            shutil.copyfile(source, DASH / "data" / name)
    figure = svg_lineage(models["models"], lineage["edges"])
    (DASH / "figures" / "model_lineage.svg").write_text(figure, encoding="utf-8")
    (EXP / "figures").mkdir(exist_ok=True)
    (EXP / "figures" / "model_lineage.svg").write_text(figure, encoding="utf-8")
    payload = {
        "models": models["models"],
        "architectures": architectures["architectures"],
        "experiments": experiments["experiments"],
        "lineage": lineage,
        "development": development,
        "generations": rows,
        "colors": COLORS,
        "summary": summary,
        "cells": reconciliation.get("by_arm", {}),
        "planned": reconciliation.get("planned", 540),
    }
    template = (EXP / "config/dashboard_page.html").read_text(encoding="utf-8")
    html = template.replace("/*DATA*/", json.dumps(payload).replace("</", "<\\/"))
    (DASH / "index.html").write_text(html, encoding="utf-8")
    (DASH / "README.md").write_text(
        "\n".join([
            "# Research dashboard",
            "",
            "Open `research_dashboard/index.html` in a browser. No server and no account are required.",
            "",
            "Rebuild after new generations:",
            "",
            "`host_finetune\\.venv\\Scripts\\python.exe -B experiments\\EXP-20261203-001-independent-architecture-eval\\config\\build_dashboard.py`",
            "",
            "The page is local. Do not publish it. Independent drafts stay in the experiment directory.",
            "",
        ]),
        encoding="utf-8",
    )
    print(json.dumps({"dashboard": str(DASH / "index.html"), "generations": len(rows)}))


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>DATA 298B research dashboard</title>
<style>
body { margin: 0; font-family: Segoe UI, sans-serif; color: #1c1c1c; background: #f6f4ef; }
header { padding: 16px 24px; background: #1f2a24; color: white; }
nav button { margin: 4px; padding: 6px 10px; border: 0; background: #e7e1d5; cursor: pointer; }
nav button.active { background: #1f2a24; color: white; }
main { padding: 16px 24px 48px; }
.card { background: white; border: 1px solid #ddd; padding: 12px 16px; margin: 12px 0; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border-bottom: 1px solid #eee; text-align: left; padding: 4px 6px; vertical-align: top; }
.warn { background: #fff4e5; padding: 8px; }
.cols { display: flex; gap: 12px; }
.cols pre { flex: 1; white-space: pre-wrap; background: #fafafa; padding: 8px; max-height: 360px; overflow: auto; }
</style>
</head>
<body>
<header>
<h1>DATA 298B research comparison</h1>
<p>Local view of saved registries and generations. The proposed route is not installed.</p>
</header>
<nav id="nav"></nav>
<main id="main"></main>
<script>
const DATA = /*DATA*/;
const views = [
  ["A", "Overview"], ["B", "Lineage"], ["C", "Architectures"], ["D", "Timeline"],
  ["E", "Performance"], ["F", "Training"], ["G", "Drafts"], ["H", "Findings"], ["I", "Frozen route"]
];
const nav = document.getElementById("nav");
views.forEach(([id, label]) => {
  const button = document.createElement("button");
  button.textContent = id + " " + label;
  button.onclick = () => show(id, button);
  nav.appendChild(button);
});
function show(id, button) {
  [...nav.children].forEach(item => item.classList.remove("active"));
  button.classList.add("active");
  document.getElementById("main").innerHTML = render(id);
  if (id === "G") bindDrafts();
}
function render(id) {
  if (id === "A") return overview();
  if (id === "B") return lineage();
  if (id === "C") return architectures();
  if (id === "D") return timeline();
  if (id === "E") return performance();
  if (id === "F") return training();
  if (id === "G") return drafts();
  if (id === "H") return findings();
  return route();
}
function overview() {
  const gens = DATA.generations.length;
  return `<div class="card"><p>Experiments indexed: ${DATA.experiments.length}. Models in the lineage registry: ${DATA.models.length}. Independent generations saved: ${gens} of up to 540.</p>
  <p>Selected route: pass 2 for blogs, DPO step 735 for X and LinkedIn, no supplemental context. This dashboard does not install that route.</p>
  <p>Corpus figures that are not in a saved registry are left blank rather than estimated.</p></div>`;
}
function lineage() {
  const rows = DATA.models.map(model => `<tr><td>${model.name}</td><td>${model.parent || ""}</td><td>${model.method || ""}</td><td>${model.status || ""}</td><td>${model.reason || ""}</td></tr>`).join("");
  return `<div class="card"><img src="figures/model_lineage.svg" alt="Model lineage"/></div>
  <div class="card"><table><tr><th>Model</th><th>Parent</th><th>Method</th><th>Status</th><th>Reason</th></tr>${rows}</table></div>`;
}
function architectures() {
  const rows = DATA.architectures.map(row => `<tr><td>${row.id}</td><td>${row.name}</td><td>${row.generator}</td><td>${row.persona_profile||""}</td><td>${row.medium_guidance||""}</td><td>${row.style_examples||""}</td><td>${row.dense||""}</td><td>${row.lightrag||""}</td><td>${row.personarag||""}</td></tr>`).join("");
  return `<div class="card"><p>Enabled, disabled, and conditional components. A missing retrieval note is not counted as a failed draft.</p>
  <table><tr><th>Id</th><th>Name</th><th>Generator</th><th>Profile</th><th>Guidance</th><th>Style</th><th>Dense</th><th>LightRAG</th><th>PersonaRAG</th></tr>${rows}</table></div>`;
}
function timeline() {
  const rows = DATA.experiments.slice(-40).map(row => `<tr><td>${row.timestamp || ""}</td><td>${row.experiment_id}</td><td>${row.status || ""}</td><td>${row.hypothesis || ""}</td></tr>`).join("");
  return `<div class="card"><p>Latest 40 indexed experiments. The full list is in data/CANONICAL_EXPERIMENT_REGISTRY.json.</p>
  <table><tr><th>Time</th><th>Experiment</th><th>Status</th><th>Question</th></tr>${rows}</table></div>`;
}
function performance() {
  const groups = {};
  DATA.generations.forEach(row => {
    const key = row.arm + "|" + row.medium;
    groups[key] = groups[key] || {n:0, finished:0};
    groups[key].n += 1;
    groups[key].finished += row.finished ? 1 : 0;
  });
  const rows = Object.entries(groups).map(([key, value]) => `<tr><td>${key}</td><td>${value.finished}/${value.n}</td><td>independent-20261203</td></tr>`).join("");
  const dev = Object.entries(DATA.development).map(([key, value]) => `<tr><td>${key}</td><td>${value.joint}/${value.n} joint, ${value.finished}/${value.n} finished</td><td>development</td></tr>`).join("");
  return `<div class="warn">Independent rows and the December development confirmation are different panels. They are not averaged together.</div>
  <div class="card"><h2>Independent completion so far</h2><table><tr><th>Arm and medium</th><th>Finished</th><th>Panel</th></tr>${rows || "<tr><td colspan=3>No independent drafts saved yet.</td></tr>"}</table></div>
  <div class="card"><h2>Development topic update</h2><table><tr><th>Slice</th><th>Result</th><th>Panel</th></tr>${dev}</table></div>`;
}
function training() {
  const rows = DATA.models.filter(model => model.supervised_tokens || model.optimizer_steps || model.packed_rows).map(model => `<tr><td>${model.name}</td><td>${model.supervised_tokens || ""}</td><td>${model.optimizer_steps || model.example_visits || ""}</td><td>${model.learning_rate || ""}</td><td>${model.training_seconds || ""}</td></tr>`).join("");
  return `<div class="card"><p>Training exposure from the model registry. Training loss is not held-out writing quality.</p>
  <table><tr><th>Model</th><th>Supervised tokens</th><th>Steps or visits</th><th>Learning rate</th><th>Seconds</th></tr>${rows}</table></div>`;
}
function drafts() {
  return `<div class="card"><label>Request <select id="key"></select></label>
  <div id="drafts"></div></div>`;
}
function bindDrafts() {
  const select = document.getElementById("key");
  const keys = [...new Set(DATA.generations.map(row => row.key))];
  keys.forEach(key => {
    const option = document.createElement("option");
    option.value = key; option.textContent = key;
    select.appendChild(option);
  });
  const draw = () => {
    const matches = DATA.generations.filter(row => row.key === select.value);
    document.getElementById("drafts").innerHTML = matches.map(row => `<div class="card"><strong>${row.adapter} arm ${row.arm}</strong> finished=${row.finished} chars=${row.characters} stop=${row.stop_reason}<pre>${row.answer || ""}</pre></div>`).join("") || "<p>No saved drafts for this request yet.</p>";
  };
  select.onchange = draw;
  draw();
}
function findings() {
  return `<div class="card"><p>Independent findings stay pending until the registered generations and the topic reading are finished. Development evidence is in the performance view and is labeled development.</p>
  <p>The 114-pair update missed its acceptance lines. Step 735 remains the social adapter. That is a development result, not an independent result.</p></div>`;
}
function route() {
  return `<div class="card"><p>Historically installed writer: pass 2.</p>
  <p>Proposed medium-aware route, not installed: pass 2 for conventional blogs and provisional long-form tasks; DPO step 735 for X and LinkedIn; no supplemental context.</p>
  <p>Arms A through L are research comparisons. They are not installed.</p></div>`;
}
show("A", nav.children[0]);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
