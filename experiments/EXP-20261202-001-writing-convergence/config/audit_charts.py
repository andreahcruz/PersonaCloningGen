"""Draw the coverage-schedule charts from the saved audit summary. Does not train."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "audit"
SUMMARY = json.loads((OUT / "audit_summary.json").read_text(encoding="utf-8"))
MEDIA = ["blog", "dear_saastr", "qa", "opening", "continuation", "linkedin", "x"]
COLORS = {
    "blog": "#1f4e79",
    "dear_saastr": "#5b8c5a",
    "qa": "#7a6a9a",
    "opening": "#c47b2b",
    "continuation": "#8c4a3a",
    "linkedin": "#3d6b4f",
    "x": "#7eb6d6",
    "persona": "#7eb6d6",
    "topic": "#c47b2b",
    "dense": "#1f4e79",
    "realization": "#8c4a3a",
    "guided": "#5b8c5a",
    "style": "#7a6a9a",
}
KINDS = ["dense", "realization", "guided", "style", "topic", "persona"]


def stacked(rows: list[dict], value_key: str, title: str, x: int, y: int) -> str:
    parts = [f'<text x="{x}" y="{y - 12}" font-size="15" font-family="Segoe UI, sans-serif">{title}</text>']
    width = 90
    gap = 28
    height = 220
    for index, row in enumerate(rows):
        counts = row[value_key]
        total = sum(counts.values()) or 1
        cursor = y + height
        left = x + index * (width + gap)
        for name in MEDIA:
            share = counts.get(name, 0) / total
            bar = share * height
            cursor -= bar
            if bar > 0:
                parts.append(
                    f'<rect x="{left}" y="{cursor:.1f}" width="{width}" height="{bar:.1f}" fill="{COLORS[name]}"/>'
                )
        parts.append(
            f'<text x="{left + 8}" y="{y + height + 18}" font-size="12" font-family="Segoe UI, sans-serif">{row["steps"]}</text>'
        )
    return "\n".join(parts)


def legend(x: int, y: int) -> str:
    parts = []
    for index, name in enumerate(MEDIA):
        top = y + index * 18
        parts.append(f'<rect x="{x}" y="{top}" width="12" height="12" fill="{COLORS[name]}"/>')
        parts.append(f'<text x="{x + 18}" y="{top + 11}" font-size="12" font-family="Segoe UI, sans-serif">{name}</text>')
    return "\n".join(parts)


def lines(title: str, series: list[tuple[str, list[float], str]], x: int, y: int, width: int, height: int) -> str:
    parts = [f'<text x="{x}" y="{y - 12}" font-size="15" font-family="Segoe UI, sans-serif">{title}</text>']
    parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="#f7f5f1" stroke="#d9d3c7"/>')
    for label, values, color in series:
        lo, hi = min(values), max(values)
        if 0 <= lo and hi <= 1:
            lo, hi = 0, 1
        span = (hi - lo) or 1
        points = []
        for index, value in enumerate(values):
            px = x + (width - 8) * index / max(1, len(values) - 1) + 4
            py = y + height - 6 - (height - 12) * (value - lo) / span
            points.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
        parts.append(
            f'<text x="{x + 8}" y="{y + 16 + 14 * series.index((label, values, color))}" font-size="11" fill="{color}" font-family="Segoe UI, sans-serif">{label}</text>'
        )
    return "\n".join(parts)


def main() -> None:
    intervals = SUMMARY["intervals"]
    rolling = SUMMARY["rolling_100"]
    loss = [row["loss_mean"] for row in rolling]
    rate = [row["learning_rate_mean"] * 1e6 for row in rolling]
    long_share = [row["long_token_share"] for row in rolling]
    context = []
    for row in rolling:
        kinds = row["kind_rows"]
        total = sum(kinds.values()) or 1
        context.append(sum(kinds.get(name, 0) for name in ("topic", "dense", "realization", "guided", "style")) / total)
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="760" viewBox="0 0 1280 760">',
        '<rect width="1280" height="760" fill="#fffdf8"/>',
        '<text x="32" y="32" font-size="20" font-family="Segoe UI, sans-serif">Coverage training order, reconstructed from the executed schedule</text>',
        '<text x="32" y="54" font-size="13" font-family="Segoe UI, sans-serif">Holdout loss was not computed for this run. The loss line is training loss.</text>',
        stacked(intervals, "media_rows", "Example share by medium", 32, 90),
        stacked(intervals, "media_tokens", "Supervised-token share by medium", 430, 90),
        legend(1120, 90),
        lines("Training loss by 100-step window", [("training loss", loss, "#1f4e79")], 32, 400, 560, 180),
        lines("Learning rate, millionths", [("lr x 1e6", rate, "#c47b2b")], 640, 400, 560, 180),
        "</svg>",
    ]
    (OUT / "training_order_exposure.svg").write_text("\n".join(body), encoding="utf-8")
    context_body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="320" viewBox="0 0 1100 320">',
        '<rect width="1100" height="320" fill="#fffdf8"/>',
        '<text x="24" y="28" font-size="18" font-family="Segoe UI, sans-serif">Context-conditioning share and long-form token share</text>',
        lines("Share of examples that are not plain persona rows", [("context examples", context, "#1f4e79"), ("long-form tokens", long_share, "#c47b2b")], 24, 70, 1040, 210),
        "</svg>",
    ]
    (OUT / "context_conditioning_exposure.svg").write_text("\n".join(context_body), encoding="utf-8")
    print("charts", len(rolling), "windows")


if __name__ == "__main__":
    main()
