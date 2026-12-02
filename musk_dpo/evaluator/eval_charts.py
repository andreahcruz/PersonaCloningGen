"""Charts for the Musk evaluator (matplotlib, PNG). Used by notebook 08 and by plot_eval.py on the laptop.

Design rules (dataviz skill): one axis per chart (no dual axes); fixed colour per model in a validated order (blue,
orange, aqua: colourblind-checked; orange and aqua are under 3:1 on white, so every bar carries a printed value and
there is a table view); the real tweets are a grey dashed reference, not a coloured series; recessive grid; text in
text colours, never in series colours.
"""
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]      # validated categorical order (light surface)
TEXT, TEXT2, GRID, SURFACE, REF = "#191919", "#666666", "#e6e6e6", "#ffffff", "#666666"
REF_NAME = "REFERENCE_real_tweets"
NICE = {"p_musk_style": "Sounds like Elon\n(style, topic hidden)", "p_musk_all": "Sounds like Elon\n(all words)",
        "sim_to_reference": "Content match\n(similarity to real tweet)", "entail_max": "Says the same thing\n(NLI)",
        "sim_to_brief": "Follows the brief\n(similarity)"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def _style_axis(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def colors_for(models):
    """Colour follows the model, in the order given (never re-ranked)."""
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}


def scorecard(summary, models, out):
    """Three small panels (one axis each): style, content, gates. Real tweets as a dashed reference where meaningful."""
    col = colors_for(models)
    ref = summary["models"].get(REF_NAME)
    panels = [("p_musk_style_mean_all", "Sounds like Elon (style)", True),
              ("sim_to_reference_mean_all", "Content match to the real tweet", False),
              ("gate_pass", "Passed the gates", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 1.3 + 0.6 * len(models)), sharey=True)
    for ax, (key, title, show_ref) in zip(axes, panels):
        vals = []
        for m in models:
            s = summary["models"][m]
            vals.append(s["eligible"] / s["n"] if key == "gate_pass" else s[key])
        y = list(range(len(models)))[::-1]
        ax.barh(y, vals, color=[col[m] for m in models], height=0.55, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015, yi, f"{v:.0%}" if key == "gate_pass" else f"{v:.2f}", va="center", color=TEXT, fontsize=9)
        ax.set_ylim(-0.6, len(models) - 0.1)
        if show_ref and ref:
            r = ref[key]
            ax.axvline(r, color=REF, linestyle=(0, (4, 3)), linewidth=1.5)
            ax.text(r - 0.01, len(models) - 0.35, f"real tweets {r:.2f}", color=TEXT2, fontsize=8, ha="right", va="center")
        ax.set_xlim(0, 1.12)
        ax.set_yticks(y, models)
        ax.set_title(title, loc="left")
        _style_axis(ax)
    fig.suptitle(f"Model scorecard ({summary['models'][models[0]]['n']} prompts)", x=0.01, ha="left", color=TEXT, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def style_distribution(per_output, models, out, metric="p_musk_style"):
    """How the 'sounds like Elon' scores are spread, per model (step histograms, 2px lines)."""
    col = colors_for(models)
    bins = [i / 20 for i in range(21)]
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in models + [REF_NAME]:
        v = [r[metric] for r in per_output if r["model"] == m]
        if not v:
            continue
        is_ref = m == REF_NAME
        ax.hist(v, bins=bins, histtype="step", linewidth=2, color=REF if is_ref else col[m],
                linestyle="--" if is_ref else "-", label=("real tweets" if is_ref else m) + f" (median {statistics.median(v):.2f})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(sounds like Elon), style view: 0 = not like him, 1 = like him")
    ax.set_ylabel("outputs")
    ax.set_title("Where the outputs land", loc="left", pad=28)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, labelcolor=TEXT, fontsize=9, handlelength=2.5)
    _style_axis(ax, grid_axis="y")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def paired_effects(summary, a, b, out, color=None):
    """B minus A per metric, mean and 95% bootstrap interval. Right of zero = B is higher."""
    comp = summary.get("paired") or {}
    rows = [(NICE[k].replace("\n", " "), comp[k]) for k in ("p_musk_style", "p_musk_all", "sim_to_reference", "entail_max", "sim_to_brief") if k in comp]
    fig, ax = plt.subplots(figsize=(9, 0.8 + 0.55 * len(rows)))
    c = color or SERIES[1]
    for i, (name, r) in enumerate(rows[::-1]):
        if r.get("mean_diff") is None:
            continue
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot([r["mean_diff"]], [i], "o", color=c, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        p = r.get("p_value")
        ax.text(max(r["ci_high"], r["mean_diff"]) + 0.01, i, f"{r['mean_diff']:+.3f}   (95% {r['ci_low']:+.3f} to {r['ci_high']:+.3f}, p {p:.3g})" if p is not None else f"{r['mean_diff']:+.3f}",
                va="center", fontsize=8.5, color=TEXT)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows[::-1]])
    lo = min(min(r["ci_low"] for _, r in rows if r.get("ci_low") is not None), 0)
    hi = max(max(r["ci_high"] for _, r in rows if r.get("ci_high") is not None), 0)
    ax.set_xlim(lo - 0.05, hi + (hi - lo) * 0.9 + 0.05)
    ax.set_xlabel(f"{b} minus {a} (right of 0 = {b} higher)")
    ax.set_title(f"Is {b} better than {a}?\nPaired difference on the same prompts, with 95% interval", loc="left")
    _style_axis(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def paired_scatter(per_output, a, b, out, metric="p_musk_style", color=None):
    """Each dot is one prompt: x = model A's score, y = model B's score. Above the line = B sounds more like Elon."""
    A = {r["id"]: r[metric] for r in per_output if r["model"] == a}
    B = {r["id"]: r[metric] for r in per_output if r["model"] == b}
    ids = sorted(set(A) & set(B))
    x, y = [A[i] for i in ids], [B[i] for i in ids]
    above = sum(yy > xx for xx, yy in zip(x, y))
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.scatter(x, y, s=40, color=color or SERIES[1], edgecolor=SURFACE, linewidth=1.5, alpha=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"{a}: P(sounds like Elon)")
    ax.set_ylabel(f"{b}: P(sounds like Elon)")
    ax.set_title(f"Prompt by prompt: {b} higher on {above} of {len(ids)}\n(above the dashed line = {b} sounds more like Elon)", loc="left", fontsize=10)
    _style_axis(ax, grid_axis="both")
    ax.spines["left"].set_visible(True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def examples_table(per_output, prompts, refs, a, b, n=8, seed=0):
    """Side by side for a few prompts: brief, real tweet, A, B, with their style scores. Returns a pandas DataFrame."""
    import random

    import pandas as pd
    A = {r["id"]: r for r in per_output if r["model"] == a}
    B = {r["id"]: r for r in per_output if r["model"] == b}
    ids = sorted(set(A) & set(B))
    random.Random(seed).shuffle(ids)
    rows = []
    for i in ids[:n]:
        rows.append({"brief": prompts[i]["prompt"].split(" Make it a single")[0], "real tweet (hidden from models)": refs[i],
                     f"{a}": A[i]["output"], f"{a} style": round(A[i]["p_musk_style"], 2),
                     f"{b}": B[i]["output"], f"{b} style": round(B[i]["p_musk_style"], 2)})
    return pd.DataFrame(rows)


def all_charts(results_dir, models, compare, prompts=None, refs=None):
    import pathlib
    d = pathlib.Path(results_dir)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    per = [json.loads(l) for l in open(d / "per_output.jsonl", encoding="utf-8")]
    charts = d / "charts"
    charts.mkdir(exist_ok=True)
    col = colors_for(models)
    scorecard(summary, models, charts / "1_scorecard.png")
    style_distribution(per, models, charts / "2_style_distribution.png")
    files = [charts / "1_scorecard.png", charts / "2_style_distribution.png"]
    if compare and summary.get("paired"):
        a, b = compare
        paired_effects(summary, a, b, charts / "3_paired_difference.png", color=col.get(b))
        paired_scatter(per, a, b, charts / "4_prompt_by_prompt.png", color=col.get(b))
        files += [charts / "3_paired_difference.png", charts / "4_prompt_by_prompt.png"]
        if prompts and refs:
            examples_table(per, prompts, refs, a, b).to_csv(charts / "5_examples.csv", index=False)
    return files
