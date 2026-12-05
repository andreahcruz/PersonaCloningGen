$ErrorActionPreference = 'Stop'
$root = 'C:\Users\okevi\SJSU\DATA298\298P'
$raw = Join-Path $root 'experiments\EXP-20261112-001-multitask-persona-comparison\raw'
New-Item -ItemType Directory -Force -Path $raw | Out-Null
$cmd = Join-Path $root 'experiments\EXP-20261112-001-multitask-persona-comparison\start_evaluation.cmd'
schtasks /Create /F /TN DATA298B-EXP012-persona /SC ONCE /ST 23:59 /IT /TR $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
schtasks /Run /TN DATA298B-EXP012-persona
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output 'Scheduled DATA298B-EXP012-persona. It does not repeat.'
