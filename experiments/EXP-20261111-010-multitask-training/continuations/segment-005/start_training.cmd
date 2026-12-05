@echo off
cd /d C:\Users\okevi\SJSU\DATA298\298P
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261111-010-multitask-training\continuations\segment-005\config\supervise.py 1>> experiments\EXP-20261111-010-multitask-training\continuations\segment-005\raw\supervisor_console.log 2>&1
