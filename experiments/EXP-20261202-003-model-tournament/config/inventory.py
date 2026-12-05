"""Inventory adapter identities. Does not load weights onto the GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PASS2 = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def main() -> None:
    candidates = json.loads((EXP / "config/candidates.json").read_text(encoding="utf-8"))
    rows = []
    for candidate in candidates:
        path = ROOT / candidate["path"]
        if not (path / "adapter_config.json").is_file():
            raise SystemExit(f"missing adapter {path}")
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        digest = dir_hash(path)
        if candidate["name"] == "pass2" and digest != PASS2:
            raise SystemExit(f"pass 2 hash changed: {digest}")
        rows.append({
            "name": candidate["name"],
            "role": candidate["role"],
            "path": candidate["path"],
            "hash": digest,
            "base_model_name_or_path": config.get("base_model_name_or_path"),
            "revision_in_adapter_config": config.get("revision"),
            "r": config.get("r"),
            "lora_alpha": config.get("lora_alpha"),
            "target_modules": config.get("target_modules"),
            "peft_type": config.get("peft_type"),
        })
    report = {
        "pass2_hash_verified": PASS2,
        "pinned_base": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "pinned_revision": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        "inference": {
            "total_tokens": 4096,
            "template_common": "apply_chat_template tokenize=True add_generation_prompt=True",
            "template_pass2_historical_closeout": "apply_chat_template tokenize=False, then tokenizer() with default special tokens",
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "eos_ids": [128009, 128001, "tokenizer.eos_token_id"],
        },
        "screened_because_prior_trajectory_was_weaker": {
            "coverage_0908_and_1816": "Prior blog style means 0.634 and 0.773 were farther than coverage steps 363 and 2724.",
            "interleaved_0363_0908_1816_2724": "Prior blog style means were farther than interleaved step 3632.",
            "epoch2_0363_0908_2724_3632": "Prior blog style means were farther than epoch2 step 1816, which is screened.",
            "dpo_0184_and_0551": "Step 184 was farther on the old blog screen. Step 551 is between the mixed midpoint and the final, so the midpoint and the final are the two DPO points screened.",
        },
        "adapters": rows,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/checkpoint_inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pass2": PASS2, "adapters": len(rows)}))


if __name__ == "__main__":
    main()
