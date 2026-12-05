import json
from pathlib import Path

data = json.loads(Path(__file__).resolve().parents[1].joinpath("metrics/comparison.json").read_text(encoding="utf-8"))
for name, block in data["comparisons"].items():
    print(name)
    for metric, cells in block.items():
        for medium, stats in cells.items():
            if medium not in {"pooled", "blog", "linkedin", "x"}:
                continue
            if metric not in {"style_distance", "perspective_distance", "task_adherence", "writing_quality", "completion", "format_pass", "copy_pass"}:
                continue
            print(
                f"  {metric:22} {medium:10} n={stats.get('n')} "
                f"diff={stats.get('mean_diff')} ci=[{stats.get('ci_low')}, {stats.get('ci_high')}]"
            )
print("fixed", json.dumps(data.get("fixed_length_pairs"), indent=2)[:800])
print("copy", data.get("copy_failures"))
