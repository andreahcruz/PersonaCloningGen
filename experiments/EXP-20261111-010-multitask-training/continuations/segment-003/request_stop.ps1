$stop = 'C:\Users\okevi\SJSU\DATA298\298P\experiments\EXP-20261111-010-multitask-training\continuations\segment-003\raw\STOP'
New-Item -ItemType Directory -Force -Path (Split-Path $stop) | Out-Null
Set-Content -Path $stop -Value (Get-Date).ToUniversalTime().ToString('o') -Encoding utf8
Write-Output "Stop requested. The trainer saves at the next optimizer boundary when the runtime floors still hold: $stop"
