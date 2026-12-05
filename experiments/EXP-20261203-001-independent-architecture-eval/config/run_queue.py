"""Run the remaining generation queue after the base priority-1 rows exist.

Does not start a second GPU process while base rows are still arriving.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PY = ROOT / "host_finetune/.venv/Scripts/python.exe"
LEDGER = EXP / "raw/generations.jsonl"
GENERATE = EXP / "config/generate.py"


def count(adapter: str, arms: set[str]) -> int:
    if not LEDGER.is_file():
        return 0
    found = set()
    with LEDGER.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("adapter") == adapter and row.get("arm") in arms:
                found.add((row.get("arm"), row.get("key")))
    return len(found)


def wait_for(adapter: str, arms: set[str], expected: int) -> None:
    last = -1
    quiet = 0
    while count(adapter, arms) < expected:
        current = count(adapter, arms)
        if current == last:
            quiet += 1
        else:
            quiet = 0
            last = current
        if quiet >= 30:
            raise SystemExit(f"stalled at {current}/{expected} for {adapter}")
        time.sleep(30)


def run(adapter: str, phase: str) -> None:
    command = [str(PY), "-B", str(GENERATE), adapter, phase]
    print("start", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    wait_for("base", {"A"}, 90)
    run("pass2", "p1")
    run("dpo735", "p1")
    run("base", "rest")
    run("pass2", "rest")
    run("dpo735", "rest")
    print("queue complete", flush=True)


if __name__ == "__main__":
    main()
