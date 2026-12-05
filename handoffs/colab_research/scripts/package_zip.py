"""Zip the handoff documentation and code.

Excludes local result runs, exported weights, and notebook checkpoints.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {"local_bundles", "__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin"}


def main() -> None:
    destination = ROOT / "colab_research_handoff.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in SKIP_PARTS for part in relative.parts):
                continue
            if path.suffix in SKIP_SUFFIXES or path.name == "colab_research_handoff.zip":
                continue
            if "results" in relative.parts and relative.parts[0] == "results" and "EXAMPLE-SYNTHETIC" not in relative.parts:
                if relative.name != ".gitkeep":
                    continue
            archive.write(path, Path("colab_research") / relative)
    print(destination)


if __name__ == "__main__":
    main()
