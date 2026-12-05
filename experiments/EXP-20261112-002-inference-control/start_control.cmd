@echo off
cd /d C:\Users\okevi\SJSU\DATA298\298P
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261112-002-inference-control\config\run_control.py >> experiments\EXP-20261112-002-inference-control\raw\console.log 2>&1
