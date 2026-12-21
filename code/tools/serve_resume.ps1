# Watchdog launcher for the resident serve driver (Windows scheduled task).
#
# The actual watchful loop lives in ``train_queue.py supervise`` (``supervise_loop``):
# it repeats ``serve --once`` rounds, survives a crashing round, and breaks on
# terminal exit codes. This wrapper resolves the repo root, checks idempotency,
# and hands off to that Python loop.
#
# Log files are physically separate to avoid one handle blocking the other:
#   - ``state\serve.log``            written by the serve driver itself
#   - ``state\serve-supervisor.log`` written by the supervisor watchdog
#
# Idempotent: if a live serve pid recorded in ``state\serve.pid.json`` is still
# running, the script prints ``already running`` and exits 0. ``-DryRun`` prints
# the resolved command and exit-code convention and exits 0 without spawning.

param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ToolsDir = $PSScriptRoot
# Script lives in code/tools, so the repository root is two levels up.
$Root = Split-Path (Split-Path $ToolsDir -Parent) -Parent
$QueueScript = Join-Path $ToolsDir "train_queue.py"
$PidFile = Join-Path $Root "state\serve.pid.json"
$SupervisorLog = Join-Path $Root "state\serve-supervisor.log"
$StopFlag = Join-Path $Root "state\control\stop_all.flag"
$Python = "D:\Anything\python\python.exe"
$Whitelist = "A17,A18,A13,A19"

$argList = @(
    "code\tools\train_queue.py",
    "supervise",
    "--poll-seconds", "20",
    "--whitelist", $Whitelist
)

function Test-ServeRunning {
    if (-not (Test-Path $PidFile)) { return $false }
    try {
        $record = Get-Content $PidFile -Raw | ConvertFrom-Json
        if ($null -eq $record.pid) { return $false }
        $proc = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
        return ($null -ne $proc)
    } catch {
        return $false
    }
}

if ($DryRun) {
    Write-Host "Repo root      : $Root"
    Write-Host "Pid file       : $PidFile"
    Write-Host "Supervisor log : $SupervisorLog"
    Write-Host "Stop flag      : $StopFlag"
    Write-Host "Command        : $Python $($argList -join ' ')"
    Write-Host "Exit codes     : 0 continue; 3 drained; 4 stop-all; 5 disk-low; 6 start-failures; 1 transient"
    exit 0
}

Set-Location $Root

if (Test-ServeRunning) {
    Write-Host "already running"
    exit 0
}

$stateDir = Split-Path $SupervisorLog -Parent
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null

& $Python @argList
