"""Recompute the four finalist identities. Does not load a model."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


checks = {
    "checkpoint_250_safetensors": sha256_file(ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"),
    "original_dpo_directory": dir_hash(ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"),
    "blog_pass1_directory": dir_hash(ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/full_blog/step_1577/adapter"),
    "multitask_pass2_directory": dir_hash(ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"),
    "multitask_pass3_directory": dir_hash(ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/raw/extend/step_12000/adapter"),
}
for name, value in checks.items():
    print(name, value)
