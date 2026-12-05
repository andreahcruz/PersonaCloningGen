import json
from pathlib import Path

p = json.loads(Path("experiments/EXP-20261203-001-independent-architecture-eval/metrics/closeout_summary.json").read_text(encoding="utf-8"))
print("ARMS")
for a in p["arms"]:
    print(a["adapter"], a["architecture_id"], a["medium"], a["n"], a["finished"], a["platform_ok"], a["direct"], a["joint"], a["joint_including_partial"], a["style_all"], a["style_finished"], a["seconds_mean"], a["copied"])
print("PRIMARY")
for x in p["paired"]:
    if x["family"] == "primary":
        print(x["left"], x["right"], x["medium"], x["metric"], x["n"], x["left_count"], x["right_count"], x["only_left"], x["only_right"], x["difference_pp"], x["exact_two_sided_p"], x["meets_bonferroni_0_0083"])
print("STYLE")
for x in p["paired"]:
    if str(x["metric"]).startswith("style") and x["left"] in {"base A", "pass2 B", "dpo735 C"} and x["right"] in {"base A", "pass2 B", "dpo735 C"}:
        print(x["left"], x["right"], x["medium"], x["metric"], x["n"], x["left_count"], x["right_count"], x["difference_pp"], x.get("bootstrap_low"), x.get("bootstrap_high"))
