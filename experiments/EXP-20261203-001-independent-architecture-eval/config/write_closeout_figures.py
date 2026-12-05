"""SVG figures from the closeout summary. PNG copies when matplotlib is installed."""
from __future__ import annotations

import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OUTS = [EXP / "figures", ROOT / "research_dashboard" / "figures"]
COLORS = {"base": "#4C78A8", "pass2": "#F58518", "dpo735": "#54A24B", "missing": "#d0d0d0"}
NAMES = {"base": "Base", "pass2": "Pass 2", "dpo735": "Step 735"}


def svg_text(parts: list[str]) -> str:
    return "\n".join(parts)


def save(name: str, body: str) -> None:
    for folder in OUTS:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(body, encoding="utf-8")


def bar_chart(title: str, groups: list[tuple[str, list[tuple[str, float, str]]]], ymax: float, note: str) -> str:
    width = 920
    height = 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="28" font-family="Segoe UI, sans-serif" font-size="16">{title}</text>',
        f'<text x="24" y="48" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">{note}</text>',
    ]
    left, top, plot_h = 70, 80, 250
    slot = 250
    for index, (label, bars) in enumerate(groups):
        origin = left + index * slot
        parts.append(f'<text x="{origin}" y="{top + plot_h + 36}" font-family="Segoe UI, sans-serif" font-size="13">{label}</text>')
        for bar_index, (name, value, color) in enumerate(bars):
            bar_h = 0 if ymax == 0 else plot_h * min(value, ymax) / ymax
            x = origin + bar_index * 36
            y = top + plot_h - bar_h
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="28" height="{bar_h:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x}" y="{y - 4:.1f}" font-family="Segoe UI, sans-serif" font-size="10">{value:.2f}</text>')
    legend_x = 70
    for name, color in (("Base", COLORS["base"]), ("Pass 2", COLORS["pass2"]), ("Step 735", COLORS["dpo735"])):
        parts.append(f'<rect x="{legend_x}" y="390" width="14" height="14" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 18}" y="402" font-family="Segoe UI, sans-serif" font-size="12">{name}</text>')
        legend_x += 120
    parts.append("</svg>")
    return svg_text(parts)


def main() -> None:
    summary = json.loads((EXP / "metrics/closeout_summary.json").read_text(encoding="utf-8"))
    arms = {(row["adapter"], row["architecture_id"], row["medium"]): row for row in summary["arms"]}
    groups = []
    for medium, label in (("blog", "Blogs n=30"), ("x", "X n=30"), ("linkedin", "LinkedIn n=30")):
        bars = []
        for adapter, arm in (("base", "A"), ("pass2", "B"), ("dpo735", "C")):
            row = arms[(adapter, arm, medium)]
            bars.append((adapter, row["joint"] / row["n"], COLORS[adapter]))
        groups.append((label, bars))
    save(
        "independent_model_by_medium.svg",
        bar_chart(
            "Independent joint success by medium",
            groups,
            1,
            "Joint success = finished, platform-compliant, and direct. Panel independent-20261203. Higher is better.",
        ),
    )
    style_groups = []
    for medium, label in (("blog", "Blogs"), ("x", "X"), ("linkedin", "LinkedIn")):
        bars = []
        for adapter, arm in (("base", "A"), ("pass2", "B"), ("dpo735", "C")):
            row = arms[(adapter, arm, medium)]
            bars.append((adapter, row["style_all"] or 0, COLORS[adapter]))
        style_groups.append((label, bars))
    save(
        "independent_blog_style.svg",
        bar_chart(
            "Independent all-draft style distance",
            style_groups,
            2.2,
            "Lower is closer to the train profile. Base X is closer on style and still 0/30 finished inside 280 characters.",
        ),
    )
    codes = {}
    with (EXP / "INDEPENDENT_SEMANTIC_ASSESSMENTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["medium"] == "x" and row["architecture_id"] in {"B", "C"}:
                codes[(row["adapter"], row["request_id"])] = row["joint_success"] == "True"
    both = only_735 = only_pass = neither = 0
    for seed in range(2987701, 2987731):
        key = f"x-{seed}"
        left = codes[("dpo735", key)]
        right = codes[("pass2", key)]
        if left and right:
            both += 1
        elif left:
            only_735 += 1
        elif right:
            only_pass += 1
        else:
            neither += 1
    cells = [
        ("Both succeed", both, 220, 120),
        ("Only step 735", only_735, 460, 120),
        ("Only pass 2", only_pass, 220, 250),
        ("Neither", neither, 460, 250),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420">',
        '<rect width="760" height="420" fill="#ffffff"/>',
        '<text x="24" y="32" font-family="Segoe UI, sans-serif" font-size="16">Independent X joint success, step 735 versus pass 2</text>',
        '<text x="24" y="54" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">n=30 matched requests. Unadjusted two-sided exact McNemar uses the two discordant cells.</text>',
    ]
    for label, count, x, y in cells:
        parts.append(f'<rect x="{x}" y="{y}" width="180" height="80" fill="#f4f1ea" stroke="#1f2a24"/>')
        parts.append(f'<text x="{x+16}" y="{y+32}" font-family="Segoe UI, sans-serif" font-size="14">{label}</text>')
        parts.append(f'<text x="{x+16}" y="{y+58}" font-family="Segoe UI, sans-serif" font-size="22">{count}</text>')
    parts.append("</svg>")
    save("independent_x_contingency.svg", svg_text(parts))

    recon = json.loads((EXP / "metrics/cell_reconciliation.json").read_text(encoding="utf-8"))
    missing = {}
    valid = {}
    for key, count in recon["by_arm"].items():
        adapter, arm, medium, status = key.split("|")
        bucket = missing if status == "missing_retrieval" else valid
        bucket[(arm, medium)] = bucket.get((arm, medium), 0) + count
    arms_order = list("ABCDEFGHIJKL")
    mediums = ["blog", "x", "linkedin"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="460" viewBox="0 0 860 460">',
        '<rect width="860" height="460" fill="#ffffff"/>',
        '<text x="20" y="28" font-family="Segoe UI, sans-serif" font-size="16">Retrieval availability by registered arm</text>',
        '<text x="20" y="48" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">Gray means the cell was not planned for that generator. Amber is missing retrieval. Green is a saved draft.</text>',
    ]
    for row_index, arm in enumerate(arms_order):
        y = 70 + row_index * 28
        parts.append(f'<text x="20" y="{y+16}" font-family="Segoe UI, sans-serif" font-size="12">{arm}</text>')
        for col, medium in enumerate(mediums):
            x = 80 + col * 180
            got = valid.get((arm, medium), 0)
            lost = missing.get((arm, medium), 0)
            if got + lost == 0:
                color = "#eeeeee"
                label = "not planned"
            elif lost and not got:
                color = "#E45756"
                label = f"0 saved, {lost} missing"
            elif lost:
                color = "#F2C14E"
                label = f"{got} saved, {lost} missing"
            else:
                color = "#54A24B"
                label = f"{got} saved"
            parts.append(f'<rect x="{x}" y="{y}" width="160" height="22" fill="{color}"/>')
            parts.append(f'<text x="{x+6}" y="{y+15}" font-family="Segoe UI, sans-serif" font-size="11">{medium}: {label}</text>')
    parts.append("</svg>")
    save("retrieval_availability.svg", svg_text(parts))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="360" viewBox="0 0 820 360">',
        '<rect width="820" height="360" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="Segoe UI, sans-serif" font-size="16">Step 735 X: development confirmation versus independent panel</text>',
        '<text x="24" y="52" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">Different prompts and different denominators. Do not pool these panels.</text>',
    ]
    rows = [
        ("Development confirmation", [("Direct", 4, 10), ("Joint", 4, 10), ("Finished", 10, 10), ("In limit", 10, 10)]),
        ("Independent panel", [("Direct", 25, 30), ("Joint", 23, 30), ("Finished", 26, 30), ("In limit", 30, 30)]),
    ]
    for row_index, (label, metrics) in enumerate(rows):
        y = 90 + row_index * 120
        parts.append(f'<text x="24" y="{y}" font-family="Segoe UI, sans-serif" font-size="14">{label}</text>')
        for col, (name, num, den) in enumerate(metrics):
            x = 24 + col * 190
            parts.append(f'<rect x="{x}" y="{y+12}" width="160" height="64" fill="#54A24B"/>')
            parts.append(f'<text x="{x+10}" y="{y+36}" fill="#ffffff" font-family="Segoe UI, sans-serif" font-size="13">{name}</text>')
            parts.append(f'<text x="{x+10}" y="{y+58}" fill="#ffffff" font-family="Segoe UI, sans-serif" font-size="16">{num}/{den}</text>')
    parts.append("</svg>")
    save("development_vs_independent.svg", svg_text(parts))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="420" viewBox="0 0 980 420">',
        '<rect width="980" height="420" fill="#ffffff"/>',
        '<text x="20" y="28" font-family="Segoe UI, sans-serif" font-size="16">Dense retrieval versus each generator\'s own no-context arm</text>',
        '<text x="20" y="48" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">Joint success on the common eligible requests. Exploratory. A tie is not evidence that retrieval does nothing in general.</text>',
    ]
    comparisons = [
        ("Base blogs", "base", "A", "G", "blog"),
        ("Base X", "base", "A", "G", "x"),
        ("Base LinkedIn", "base", "A", "G", "linkedin"),
        ("Pass 2 blogs", "pass2", "B", "D", "blog"),
        ("Pass 2 X", "pass2", "B", "D", "x"),
        ("Pass 2 LinkedIn", "pass2", "B", "D", "linkedin"),
        ("Step 735 blogs", "dpo735", "C", "E", "blog"),
        ("Step 735 X", "dpo735", "C", "E", "x"),
        ("Step 735 LinkedIn", "dpo735", "C", "E", "linkedin"),
    ]
    paired = summary["paired"]
    for index, (label, adapter, plain, dense, medium) in enumerate(comparisons):
        match = next(
            row for row in paired
            if row["metric"] == "joint" and row["medium"] == medium and row["left"] == f"{adapter} {plain}" and row["right"] == f"{adapter} {dense}"
        )
        x = 30 + (index % 3) * 310
        y = 80 + (index // 3) * 100
        parts.append(f'<text x="{x}" y="{y}" font-family="Segoe UI, sans-serif" font-size="13">{label}, n={match["n"]}</text>')
        parts.append(f'<text x="{x}" y="{y+24}" font-family="Segoe UI, sans-serif" font-size="13">No context {match["left_count"]}/{match["n"]}</text>')
        parts.append(f'<text x="{x}" y="{y+44}" font-family="Segoe UI, sans-serif" font-size="13">Dense {match["right_count"]}/{match["n"]}</text>')
        parts.append(f'<text x="{x}" y="{y+64}" font-family="Segoe UI, sans-serif" font-size="12" fill="#444">discordant {match["only_left"]} / {match["only_right"]}, p={match["exact_two_sided_p"]}</text>')
    parts.append("</svg>")
    save("dense_interaction.svg", svg_text(parts))

    png = 0
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(json.dumps({"svg": 6, "png": 0, "reason": str(exc)}))
        return
    labels = ["Blogs", "X", "LinkedIn"]
    series = {"Base": [], "Pass 2": [], "Step 735": []}
    for medium in ("blog", "x", "linkedin"):
        for adapter, arm, name in (("base", "A", "Base"), ("pass2", "B", "Pass 2"), ("dpo735", "C", "Step 735")):
            row = arms[(adapter, arm, medium)]
            series[name].append(row["joint"] / row["n"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    import numpy as np
    xpos = np.arange(len(labels))
    width = 0.24
    for offset, (name, color) in enumerate((("Base", "#4C78A8"), ("Pass 2", "#F58518"), ("Step 735", "#54A24B"))):
        ax.bar(xpos + (offset - 1) * width, series[name], width, label=name, color=color)
    ax.set_xticks(xpos, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Joint success")
    ax.set_title("Independent joint success by medium (n=30)")
    ax.legend()
    fig.tight_layout()
    for folder in OUTS:
        fig.savefig(folder / "independent_model_by_medium.png", dpi=140)
        png += 1
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axis("off")
    ax.set_title("X joint contingency, n=30")
    ax.table(cellText=[[both, only_735], [only_pass, neither]], rowLabels=["Step 735 succeeds", "Step 735 does not"], colLabels=["Pass 2 succeeds", "Pass 2 does not"], loc="center")
    fig.tight_layout()
    for folder in OUTS:
        fig.savefig(folder / "independent_x_contingency.png", dpi=140)
        png += 1
    plt.close(fig)
    print(json.dumps({"svg": 6, "png": png}))


if __name__ == "__main__":
    main()
