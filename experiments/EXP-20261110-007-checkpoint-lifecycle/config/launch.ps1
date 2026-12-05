param([ValidateSet('prepare','run')][string]$Mode = 'run')
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& "$PSScriptRoot/../../../host_finetune/.venv/Scripts/python.exe" -B "$PSScriptRoot/run.py" $Mode
exit $LASTEXITCODE
