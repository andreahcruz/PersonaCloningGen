"""Run a method smoke check and write the shared result record."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.methods import smoke  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--mode", choices=("smoke",), default="smoke")
    args = parser.parse_args()
    record = smoke(args.method)
    print(json.dumps({"method_id": record["method_id"], "status": record["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
