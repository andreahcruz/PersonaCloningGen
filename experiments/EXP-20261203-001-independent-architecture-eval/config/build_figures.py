"""Publication SVGs from recovered registry numbers. Does not invent missing series."""
from __future__ import annotations

from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "figures"
DASH = Path(__file__).resolve().parents[3] / "research_dashboard" / "figures"


def svg(name: str, body: str, width: int = 880, height: int = 420) -> None:
    text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="#ffffff"/>'
        '<g font-family="Segoe UI, sans-serif" font-size="13" fill="#1c1c1c">'
        + body
        + "</g></svg>"
    )
    for folder in (OUT, DASH):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")


def bars(title: str, items: list[tuple[str, float]], unit: str) -> str:
    maximum = max(value for _label, value in items) or 1
    parts = [f'<text x="20" y="28" font-size="16">{title}</text>']
    for index, (label, value) in enumerate(items):
        y = 56 + index * 36
        width = 420 * value / maximum
        parts.append(f'<text x="20" y="{y+16}">{label}</text>')
        parts.append(f'<rect x="280" y="{y}" width="{width:.1f}" height="20" fill="#4C78A8"/>')
        parts.append(f'<text x="{290+width:.1f}" y="{y+15}">{value:g} {unit}</text>')
    return "".join(parts)


def main() -> None:
    svg("training_rows.svg", bars(
        "Recovered training row counts",
        [
            ("Relabel dataset rows", 26545),
            ("Checkpoint 250 eligible rows", 4000),
            ("Joint packed rows", 5778),
            ("Coverage and interleaved packed rows", 14525),
            ("DPO step 735 packed pairs", 735),
            ("Rejected topic pairs", 114),
        ],
        "rows",
    ), height=320)
    svg("supervised_tokens.svg", bars(
        "Supervised tokens where the audit recorded them",
        [
            ("Coverage SFT", 3490389),
            ("Interleaved SFT", 3490389),
            ("Second epoch, same rows again", 3490389),
        ],
        "tokens",
    ), height=220)
    svg("schedule_comparison.svg", bars(
        "Longest same-medium run during the coverage pass versus the interleaved order",
        [("Coverage pool exhaustion", 128), ("Interleaved order", 9)],
        "steps",
    ), height=180)
    svg("development_screen_blog_style.svg", bars(
        "Development screen, blog style distance, lower is closer, n=2",
        [
            ("Coverage 3632", 0.726),
            ("Interleaved 3632", 0.602),
            ("Second epoch", 0.784),
            ("DPO step 735", 0.606),
        ],
        "",
    ), height=240)
    svg("compute_seconds.svg", bars(
        "Recorded training time",
        [
            ("Interleaved epoch", 7700),
            ("Second epoch", 7673),
            ("DPO step 735", 1857),
        ],
        "seconds",
    ), height=220)
    svg("final_route.svg", """
<text x="20" y="32" font-size="16">Proposed route. Not installed by this evaluation.</text>
<rect x="40" y="70" width="240" height="70" fill="#F58518"/>
<text x="56" y="100" fill="#ffffff">Pass 2</text>
<text x="56" y="120" fill="#ffffff">Blogs and provisional long form</text>
<rect x="340" y="70" width="240" height="70" fill="#54A24B"/>
<text x="356" y="100" fill="#ffffff">DPO step 735</text>
<text x="356" y="120" fill="#ffffff">X and LinkedIn</text>
<text x="40" y="190">No supplemental context in the proposed route.</text>
<text x="40" y="214">Comparison arms that add retrieval or a profile are not part of this route.</text>
""", height=250)
    print("figures written")


if __name__ == "__main__":
    main()
