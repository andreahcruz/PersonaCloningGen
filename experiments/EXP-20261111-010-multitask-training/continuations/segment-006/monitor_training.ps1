# Read-only monitor for the segment-006 continuation.
# It only reads flushed progress and heartbeat files. It does not launch, stop, or modify the worker.
param(
    [string]$Segment = (Split-Path -Parent $MyInvocation.MyCommand.Path)
)

$ErrorActionPreference = 'Continue'
$finished = @('COMPLETED', 'FAILED', 'STOPPED', 'BLOCKED')

function Read-JsonFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    try { return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { return $null }
}

function Format-Bytes([object]$Value) {
    if ($null -eq $Value) { return 'n/a' }
    $n = [double]$Value
    if ($n -ge 1GB) { return ('{0:N2} GiB' -f ($n / 1GB)) }
    if ($n -ge 1MB) { return ('{0:N0} MiB' -f ($n / 1MB)) }
    return ('{0:N0} B' -f $n)
}

function Show-Latest([string]$Label, $Value) {
    if ($null -eq $Value -or $Value -eq '') { $Value = 'n/a' }
    '{0,-28} {1}' -f $Label, $Value
}

Write-Output "Monitoring $Segment"
Write-Output 'This window only reads training files.'

while ($true) {
    $progress = Read-JsonFile (Join-Path $Segment 'metrics\progress.json')
    $launch = Read-JsonFile (Join-Path $Segment 'raw\launch_status.json')
    $heartbeat = Read-JsonFile (Join-Path $Segment 'raw\monitor_heartbeat.json')
    $training = Read-JsonFile (Join-Path $Segment 'metrics\training.json')
    $completion = Read-JsonFile (Join-Path $Segment 'metrics\completion.json')

    $step = if ($progress) { $progress.global_step } elseif ($training) { $training.optimizer_steps } else { $null }
    $target = if ($progress -and $progress.target_global_step) { $progress.target_global_step } else { 250 }
    $last = if ($progress) { $progress.last } else { $null }
    $loss = if ($progress -and $null -ne $progress.last_loss) { $progress.last_loss } elseif ($last) { $last.loss } else { $null }
    $lr = if ($progress -and $null -ne $progress.learning_rate) { $progress.learning_rate } elseif ($last) { $last.learning_rate } else { $null }
    $tokens = if ($last) { $last.supervised_tokens } else { $null }
    $rate = if ($last) { $last.tokens_per_second } else { $null }
    $evals = @()
    if ($progress -and $progress.evaluations) { $evals = @($progress.evaluations) }
    $latestEval = if ($evals.Count) { $evals[-1] } else { $null }
    $saved = if ($progress -and $progress.checkpoints) { (@($progress.checkpoints) -join ', ') } else { 'none yet' }
    $status = if ($launch) { $launch.status } else { 'waiting for launch' }
    $reason = $null
    if ($launch) { $reason = $launch.stop_reason }
    if (-not $reason -and $training) { $reason = $training.stop_reason }
    if (-not $reason -and $training) { $reason = $training.error }
    if (-not $reason -and $completion) { $reason = $completion.stop_reason }
    if (-not $reason) { $reason = 'none' }

    Write-Output ('----- {0:HH:mm:ss} -----' -f (Get-Date))
    Show-Latest 'Global step' $(if ($null -ne $step) { "$step / $target" } else { 'n/a' })
    Show-Latest 'Latest training loss' $loss
    Show-Latest 'Learning rate' $lr
    Show-Latest 'Supervised tokens' $tokens
    Show-Latest 'Tokens/sec' $(if ($null -ne $rate) { '{0:N1}' -f [double]$rate } else { $null })
    Show-Latest 'Latest validation loss' $(if ($latestEval) { '{0} @ step {1}' -f $latestEval.loss, $latestEval.step } else { $null })
    Show-Latest 'Saved checkpoints' $saved
    Show-Latest 'GPU utilization' $(if ($heartbeat) { '{0:N0}%' -f [double]$heartbeat.gpu_util_pct } else { $null })
    Show-Latest 'GPU used' $(if ($heartbeat) { '{0:N0} / {1:N0} MiB' -f [double]$heartbeat.gpu_used_mib, [double]$heartbeat.gpu_total_mib } else { $null })
    Show-Latest 'Available RAM' $(if ($heartbeat) { Format-Bytes $heartbeat.ram_available_bytes } else { $null })
    Show-Latest 'Commit' $(if ($heartbeat) { '{0:P1} ({1})' -f [double]$heartbeat.commit_fraction, (Format-Bytes $heartbeat.commit_used_bytes) } else { $null })
    Show-Latest 'Elapsed' $(if ($heartbeat -and $null -ne $heartbeat.elapsed_seconds) { '{0:N0} s' -f [double]$heartbeat.elapsed_seconds } else { $null })
    Show-Latest 'Worker status' $status
    Show-Latest 'Stop reason' $reason

    if ($finished -contains $status) {
        Write-Output "Monitor stopped because the worker status is $status."
        break
    }
    Start-Sleep -Seconds 5
}
