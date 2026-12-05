import json
from pathlib import Path

summary = json.loads(Path("experiments/EXP-20261126-007-dpo-full-document/metrics/trajectory_summary.json").read_text(encoding="utf-8"))
rows = summary["short_versus_replay"]
print("step pair dLoss dMargin dGrad dL1 dChosenLP dRejectedLP acc")
for row in rows:
    print(
        f"{row['step']:02d} {row['pair_id']} "
        f"{row['loss_short']-row['loss_replay']:+.4f} "
        f"{row['margin_short']-row['margin_replay']:+.3f} "
        f"{row['grad_short']-row['grad_replay']:+.2f} "
        f"{row['l1_short']-row['l1_replay']:+.2f} "
        f"{row['chosen_logprob_gap']:+.3f} "
        f"{row['rejected_logprob_gap']:+.3f} "
        f"{row['acc_short']}/{row['acc_replay']} "
        f"L {row['loss_short']:.4f}/{row['loss_replay']:.4f} "
        f"M {row['margin_short']:.2f}/{row['margin_replay']:.2f}"
    )
last = rows[-1]
print("step24 l1 short", last["l1_short"], "replay", last["l1_replay"])
print("max abs dLoss", max(abs(row["loss_short"] - row["loss_replay"]) for row in rows))
print("max abs dMargin", max(abs(row["margin_short"] - row["margin_replay"]) for row in rows))
print("max abs dL1", max(abs(row["l1_short"] - row["l1_replay"]) for row in rows))
