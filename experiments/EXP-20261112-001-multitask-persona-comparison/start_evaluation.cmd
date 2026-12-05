@echo off
cd /d C:\Users\okevi\SJSU\DATA298\298P
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261112-001-multitask-persona-comparison\config\run_evaluation.py 1>> experiments\EXP-20261112-001-multitask-persona-comparison\raw\console.log 2>&1
