"""After generation processes exit, score the saved rows and rebuild the dashboard."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PY = ROOT / "host_finetune/.venv/Scripts/python.exe"


def busy() -> bool:
    completed = subprocess.run(
        [
            "powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | Select-Object -ExpandProperty CommandLine",
        ],
        capture_output=True, text=True, cwd=ROOT,
    )
    if completed.returncode != 0:
        print(completed.stderr, flush=True)
        return True
    text = completed.stdout or ""
    return "generate.py" in text or "run_queue.py" in text or "freeze_context.py" in text


def main() -> None:
    quiet = 0
    while True:
        if busy():
            quiet = 0
            print("generation still running", flush=True)
            time.sleep(60)
            continue
        quiet += 1
        print(f"idle check {quiet}", flush=True)
        if quiet >= 2:
            break
        time.sleep(60)
    subprocess.run([str(PY), "-B", str(EXP / "config/finalize.py")], cwd=ROOT, check=True)
    print("finalize complete", flush=True)


if __name__ == "__main__":
    main()
