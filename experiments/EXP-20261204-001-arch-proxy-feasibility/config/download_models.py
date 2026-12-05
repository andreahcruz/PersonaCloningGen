"""Download the two Instruct checkpoints used by the feasibility study."""
from __future__ import annotations

import time
from huggingface_hub import snapshot_download

REPOS = (
    "unsloth/Llama-3.2-1B-Instruct",
    "unsloth/Llama-3.2-3B-Instruct",
)


def main() -> None:
    for repo in REPOS:
        started = time.perf_counter()
        path = snapshot_download(repo)
        print(f"READY {repo} {path} seconds={time.perf_counter() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
