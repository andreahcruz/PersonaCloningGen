"""Run development generations one model at a time. Does not train."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / "host_finetune/.venv/Scripts/python.exe"
SCRIPT = Path(__file__).resolve().parent / "generate_development.py"
JOBS = [
    ("panel", "base"),
    ("panel", "pass2"),
    ("panel", "dpo735"),
    ("panel", "x/step_1080"),
    ("panel", "x/step_2160"),
    ("panel", "context-free/step_0318"),
    ("panel", "context-free/step_0636"),
    ("panel", "context-aware/step_0318"),
    ("panel", "context-aware/step_0636"),
    ("panel-context", "context-free/step_0318", "blog"),
    ("panel-context", "context-free/step_0636", "blog"),
    ("panel-context", "context-aware/step_0318", "blog"),
    ("panel-context", "context-aware/step_0636", "blog"),
    ("grounding", "base"),
    ("grounding", "pass2"),
    ("grounding", "dpo735"),
    ("grounding", "context-free/step_0636"),
    ("grounding", "context-aware/step_0636"),
    ("grounding-schema", "base"),
    ("grounding-schema", "pass2"),
    ("grounding-schema", "dpo735"),
    ("grounding-schema", "context-free/step_0636"),
    ("grounding-schema", "context-aware/step_0636"),
]


def main() -> None:
    for index, job in enumerate(JOBS, start=1):
        command = [str(PYTHON), "-B", str(SCRIPT), *job]
        print(json_start(index, job), flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(f"stopped at {job} with code {result.returncode}")
    print('{"status": "queue_complete"}', flush=True)


def json_start(index: int, job: tuple[str, ...]) -> str:
    return f'{{"queue": {index}, "job": {list(job)!r}}}'


if __name__ == "__main__":
    main()
