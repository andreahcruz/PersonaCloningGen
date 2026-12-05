"""Copy the inference files for checkpoint 250 into a folder that can be uploaded.

The frozen experiment directory is read and not modified. optimizer.pt and
rng_state.pth are omitted because inference does not need them.
The destination is not committed. *.safetensors is already gitignored, and
this script refuses to write inside the frozen experiment directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.artifacts import ADAPTER_SHA256, INFERENCE_FILES, checkpoint_dir, sha256_file  # noqa: E402
from shared.generation import prepare_portable_adapter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--destination",
        type=Path,
        required=True,
        help="Directory to receive the portable adapter. Choose a path outside Git if you will upload it.",
    )
    args = parser.parse_args()
    source = checkpoint_dir()
    destination = args.destination.resolve()
    frozen = source.resolve()
    if destination == frozen or frozen in destination.parents:
        raise SystemExit("Refusing to write into the frozen checkpoint directory.")
    prepare_portable_adapter(destination)
    checksums = {
        name: sha256_file(destination / name)
        for name in INFERENCE_FILES
        if (destination / name).is_file()
    }
    if checksums["adapter_model.safetensors"] != ADAPTER_SHA256:
        raise SystemExit("Export hash does not match the retained adapter.")
    (destination / "SHA256SUMS.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"destination": str(destination), "adapter_sha256": ADAPTER_SHA256}, sort_keys=True))


if __name__ == "__main__":
    main()
