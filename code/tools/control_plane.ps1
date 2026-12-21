# Idempotent launcher for the local control-plane API (127.0.0.1:8765).
#
# The service binds loopback only; it never trains anything by itself. This
# script only starts / reuses the control_api.py process and records its pid
# and log under state/control/.
#
# Exit codes:
#   0  service already listening (this project) or started successfully
#   1  launcher failure (interpreter missing, readiness timeout)
#   2  port held by a non-project process; that process is NOT killed

param(
    [string]$Repo = "",
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

# Resolve the repository root from the script location so no non-ASCII path
# literal has to survive the detached PowerShell code page.
if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = if ($env:AGENTOPS_PYTHON) { $env:AGENTOPS_PYTHON } else { "D:\Anything\python\python.exe" }
}

$Port = 8765
$ControlDir = Join-Path $Repo "state\control"
$PidFile = Join-Path $ControlDir "api.pid"
$LogFile = Join-Path $ControlDir "api.log"
$ErrFile = Join-Path $ControlDir "api.err.log"
$ApiScript = Join-Path $PSScriptRoot "control_api.py"

function Get-ListenerPid {
    $pidValue = $null
    try {
        $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop
        if ($conns) {
            $pidValue = @($conns)[0].OwningProcess
        }
    } catch {
        # Fallback: parse netstat -ano output when the cmdlet is unavailable.
        $lines = netstat -ano | Select-String (":$Port\s")
        foreach ($line in $lines) {
            $parts = @(($line -split '\s+') | Where-Object { $_ })
            if ($parts -contains "LISTENING") {
                $pidValue = [int]$parts[-1]
                break
            }
        }
    }
    if ($pidValue) { return [int]$pidValue }
    return $null
}

function Test-OwnService {
    param([int]$ProcessId)
    try {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction Stop
        return ($proc.CommandLine -match "control_api\.py")
    } catch {
        return $false
    }
}

New-Item -ItemType Directory -Force -Path $ControlDir | Out-Null

$listenerPid = Get-ListenerPid
if ($listenerPid) {
    if (Test-OwnService -ProcessId $listenerPid) {
        Write-Host "[control-plane] already listening on 127.0.0.1:$Port (pid $listenerPid)"
        "$listenerPid" | Out-File -FilePath $PidFile -Encoding ascii
        exit 0
    }
    Write-Host "[control-plane] port $Port is held by external pid $listenerPid; leaving it in place. Free the port or inspect state/control/api.log manually."
    exit 2
}

if (-not (Test-Path $Python)) {
    Write-Host "[control-plane] interpreter not found: $Python"
    exit 1
}

if (-not (Test-Path $ApiScript)) {
    Write-Host "[control-plane] control script not found: $ApiScript"
    exit 1
}

# Start python directly (no cmd wrapper): the repo root contains non-ASCII
# characters, and a `cmd /c` command line can mangle that path under the OEM
# code page. CreateProcess passes the argument list as Unicode.
$wrapper = Start-Process -FilePath $Python -ArgumentList $ApiScript `
    -WorkingDirectory $Repo -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $LogFile -RedirectStandardError $ErrFile

$deadline = (Get-Date).AddSeconds(20)
$ready = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 300
    if (Get-ListenerPid) { $ready = $true; break }
}

if (-not $ready) {
    Write-Host "[control-plane] timed out waiting for 127.0.0.1:$Port; see $LogFile and $ErrFile"
    exit 1
}

$actualPid = Get-ListenerPid
"$actualPid" | Out-File -FilePath $PidFile -Encoding ascii
Write-Host "[control-plane] control-api listening on 127.0.0.1:$Port (pid $actualPid, launcher pid $($wrapper.Id)); stdout: $LogFile; stderr: $ErrFile"
exit 0
