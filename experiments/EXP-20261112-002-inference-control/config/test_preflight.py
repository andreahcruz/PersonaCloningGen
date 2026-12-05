"""CPU freeze of the 18-cell inference-control plan. Does not load a model."""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))
import run_control


def main():
    plan = run_control.build_frozen()
    text = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    run_control.FROZEN_PATH.write_text(text, encoding="utf-8")
    frozen_sha = run_control.sha_text(text)
    run_control.dump(EXP / "config/identities.json", {
        "frozen_sha256": frozen_sha,
        "suite_sha256": run_control.EXPECTED_SUITE,
        "multitask_adapter_sha256": run_control.EXPECTED_MULTITASK,
        "relabel_adapter_sha256": run_control.EXPECTED_RELABEL,
        "cell_count": len(plan["cells"]),
    })
    loaded = json.loads(run_control.FROZEN_PATH.read_text(encoding="utf-8"))
    variants = {}
    for cell in loaded["cells"]:
        variants.setdefault(cell["variant"], 0)
        variants[cell["variant"]] += 1
    assert variants == {"v1": 12, "v2": 6}
    assert len({cell["family_id"] for cell in loaded["cells"] if cell["stratum"] == "x"}) == 1
    print(json.dumps({"status": "PASS", "device": "cpu", "cells": 18, "frozen_sha256": frozen_sha, "model_loaded": False}))


if __name__ == "__main__":
    main()
