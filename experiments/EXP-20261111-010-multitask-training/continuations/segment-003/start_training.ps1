$ErrorActionPreference = 'Stop'
$root = 'C:\Users\okevi\SJSU\DATA298\298P'
$raw = Join-Path $root 'experiments\EXP-20261111-010-multitask-training\continuations\segment-003\raw'
New-Item -ItemType Directory -Force -Path $raw | Out-Null
$cmd = Join-Path $root 'experiments\EXP-20261111-010-multitask-training\continuations\segment-003\start_training.cmd'
schtasks /Create /F /TN DATA298B-EXP010-segment003 /SC ONCE /ST 23:59 /IT /TR $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
schtasks /Run /TN DATA298B-EXP010-segment003
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output 'Scheduled interactive task DATA298B-EXP010-segment003. It keeps running if this session ends. Monitor raw\launch_status.json and raw\progress_heartbeat.json. Stop by creating raw\STOP. The task does not repeat.'
