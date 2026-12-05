@echo off
cd /d C:\Users\okevi\SJSU\DATA298\298P
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261111-010-multitask-training\continuations\segment-004\config\supervise.py 1>> experiments\EXP-20261111-010-multitask-training\continuations\segment-004\raw\supervisor_console.log 2>&1
