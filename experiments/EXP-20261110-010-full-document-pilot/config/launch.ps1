$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& "$PSScriptRoot/../../../host_finetune/.venv/Scripts/python.exe" -B "$PSScriptRoot/supervise.py"
exit $LASTEXITCODE
