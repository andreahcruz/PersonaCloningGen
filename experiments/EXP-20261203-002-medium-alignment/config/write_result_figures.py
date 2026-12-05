"""Development-result figures. Not the independent leaderboard."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parents[1]
DASH = EXP.parents[1] / "research_dashboard" / "figures"


def read_csv(name: str) -> list[dict]:
    with (EXP / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def x_figure() -> None:
    rows = [row for row in read_csv("SPECIALIST_COMPARISON_RESULTS.csv") if row["medium"] == "x"]
    order = ["base", "pass2", "dpo735", "x/step_1080", "x/step_2160"]
    rows = [row for row in rows if row["adapter"] in order]
    rows.sort(key=lambda row: order.index(row["adapter"]))
    labels = [row["adapter"].replace("/step_", "\n") for row in rows]
    finished = [int(row["finished"]) for row in rows]
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.bar(labels, finished, color="#1f2a24")
    axis.set_ylim(0, 8)
    axis.set_ylabel("Finished X drafts")
    axis.set_title("Development panel, 8 X prompts")
    figure.tight_layout()
    figure.savefig(DASH / "development_x_completion.png", dpi=120)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="220" viewBox="0 0 760 220">',
        '<rect width="760" height="220" fill="#f6f4ef"/>',
        '<text x="16" y="24" font-family="Segoe UI, sans-serif" font-size="16">Development X completion, 8 prompts</text>',
    ]
    for index, row in enumerate(rows):
        height = int(row["finished"]) / 8 * 140
        x = 40 + index * 140
        svg.append(f'<rect x="{x}" y="{180 - height}" width="80" height="{height}" fill="#1f2a24"/>')
        svg.append(f'<text x="{x}" y="200" font-family="Segoe UI, sans-serif" font-size="12">{row["adapter"]}</text>')
        svg.append(f'<text x="{x + 28}" y="{170 - height}" font-family="Segoe UI, sans-serif" font-size="12">{row["finished"]}/8</text>')
    svg.append("</svg>")
    (DASH / "development_x_completion.svg").write_text("".join(svg), encoding="utf-8")
    plt.close(figure)


def grounding_figure() -> None:
    rows = read_csv("GROUNDED_ARCHITECTURE_RESULTS.csv")
    figure, axis = plt.subplots(figsize=(8, 3.6))
    labels = []
    recalls = []
    for row in rows:
        hit, total = row["required_recall"].split("/")
        labels.append(row["generator"].replace("/step_0636", "") + "\n" + ("user" if row["evidence"].startswith("amount") else "schema"))
        recalls.append(int(hit) / int(total))
    axis.bar(labels, recalls, color="#8d3b32")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Required-amount recall")
    axis.set_title("Development grounding, 16 counterfactual prompts")
    figure.tight_layout()
    figure.savefig(DASH / "development_grounding.png", dpi=120)
    plt.close(figure)
    width = 80 + len(rows) * 70
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="240" viewBox="0 0 {width} 240">',
        f'<rect width="{width}" height="240" fill="#f6f4ef"/>',
        '<text x="16" y="24" font-family="Segoe UI, sans-serif" font-size="16">Development required-amount recall</text>',
    ]
    for index, row in enumerate(rows):
        hit, total = row["required_recall"].split("/")
        height = int(hit) / int(total) * 140
        x = 20 + index * 70
        svg.append(f'<rect x="{x}" y="{180 - height}" width="48" height="{max(height, 1)}" fill="#8d3b32"/>')
        svg.append(f'<text x="{x}" y="210" font-family="Segoe UI, sans-serif" font-size="10">{row["required_recall"]}</text>')
    svg.append("</svg>")
    (DASH / "development_grounding.svg").write_text("".join(svg), encoding="utf-8")


if __name__ == "__main__":
    x_figure()
    grounding_figure()
    print("figures")
