"""CPU checks for the frozen suite. No model and no generation."""
import json
from pathlib import Path
import select_suite

EXP = Path(__file__).resolve().parents[1]


def main():
    frozen = json.loads((EXP / "config/frozen_suite.json").read_text(encoding="utf-8"))
    identity = json.loads((EXP / "config/identities.json").read_text(encoding="utf-8"))
    prompts, counts, _blocked = select_suite.select()
    assert identity["multitask_adapter_sha256"] == select_suite.EXPECTED_MULTITASK
    assert identity["multitask_adapter_sha256"] == select_suite.sha_file(select_suite.MULTITASK_ADAPTER)
    assert identity["relabel_adapter_sha256"] == select_suite.sha_file(select_suite.RELABEL_ADAPTER)
    assert identity["suite_sha256"] == select_suite.sha_text((EXP / "config/frozen_suite.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in prompts] == [row["id"] for row in frozen["prompts"]]
    assert counts == {"x": 6, "linkedin": 6, "blog_article": 6, "blog_opening": 6}
    assert len({row["group_id"] for row in frozen["prompts"]}) == 24
    assert all(row["split"] == "test" for row in frozen["prompts"])
    assert frozen["decoding"]["num_return_sequences"] == 1 and frozen["decoding"]["retrieval"] is False
    assert all(row["body_sha256"] not in row["prompt"] for row in frozen["prompts"])
    assert all(len(row["prompt"]) < 900 for row in frozen["prompts"])
    print(json.dumps({"status": "PASS", "device": "cpu", "prompts": 24, "model_loaded": False}))


if __name__ == "__main__":
    main()
