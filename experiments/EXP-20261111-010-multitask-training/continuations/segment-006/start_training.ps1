$ErrorActionPreference = 'Stop'
$root = 'C:\Users\okevi\SJSU\DATA298\298P'
$raw = Join-Path $root 'experiments\EXP-20261111-010-multitask-training\continuations\segment-006\raw'
New-Item -ItemType Directory -Force -Path $raw | Out-Null
$cmd = Join-Path $root 'experiments\EXP-20261111-010-multitask-training\continuations\segment-006\start_training.cmd'
schtasks /Create /F /TN DATA298B-EXP010-segment006 /SC ONCE /ST 23:59 /IT /TR $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
schtasks /Run /TN DATA298B-EXP010-segment006
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output 'Scheduled interactive task DATA298B-EXP010-segment006. It keeps running after this session ends and does not repeat.'
