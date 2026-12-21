# Generic single architecture arm supervisor for the A1/A2/A3 ladder.
#
# Mirrors the B3 detached-supervisor contract: a keep-awake companion holds
# SYSTEM and DISPLAY requests, the wrapper and train child are raised to High
# priority. The thermal wrapper locks the SM clock to the arm-level MHz with
# nvidia-smi -lgc when --lock-mhz is non-zero, and releases it with -rgc in its
# finally path so the GPU is left unlocked after the arm ends. This script owns
# one arm only; dumps, metrics, bootstraps and gates are recorded by the
# follow-up evaluation step.
#
# Configuration arrives through the environment so the detached launcher can
# hand it over without embedding secrets in the command line:
#   COMP3057_RUNDIR    arm output directory
#   COMP3057_LABEL     ledger label for this arm
#   COMP3057_IDS       comma-separated extra Gutenberg ids (shared selection)
#   COMP3057_VARIANT   train.py variant (basic/attn/copy/both), defaults to both
#   COMP3057_EXTRA     additional train.py architecture switches (may be empty)

param(
    [string]$Repo = "",
    [string]$Python = "D:\Anything\python\python.exe"
)

# Fixed clock lock: every arm runs at 1900 MHz (operator decision, 2026-12-03 20:4x).
# The queue passes the arm-level value through COMP3057_LOCK_MHZ so the launch
# contract and the device side agree. 0 means "run unlocked" and is honoured.
$LockMhz = 1900
if (-not [string]::IsNullOrWhiteSpace($env:COMP3057_LOCK_MHZ)) {
    $parsedLock = 0
    if ([int]::TryParse($env:COMP3057_LOCK_MHZ, [ref]$parsedLock)) {
        $LockMhz = $parsedLock
    }
}

$ErrorActionPreference = "Stop"
# Resolve the repository root from the script location so no non-ASCII path
# literal has to survive the detached PowerShell code page.
if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
if (-not [string]::IsNullOrWhiteSpace($env:COMP3057_PYTHON)) {
    $Python = $env:COMP3057_PYTHON
}
Set-Location -LiteralPath $Repo

$RunDir = $env:COMP3057_RUNDIR
$Label = $env:COMP3057_LABEL
$Ids = $env:COMP3057_IDS
$Extra = $env:COMP3057_EXTRA
$Seed = $env:COMP3057_SEED
if ([string]::IsNullOrWhiteSpace($Seed)) {
    $Seed = "42"
}
$Variant = $env:COMP3057_VARIANT
if ([string]::IsNullOrWhiteSpace($Variant)) {
    $Variant = "both"
}

# RunDir and Label are always required. A corpus selection is optional: the v1
# arm carried one through COMP3057_IDS, the v2 arm carries --subset-file and
# friends through COMP3057_EXTRA instead and leaves Ids empty.
foreach ($required in @("RunDir", "Label")) {
    if ([string]::IsNullOrWhiteSpace((Get-Variable $required).Value)) {
        Write-Host "[FAIL] COMP3057_$($required) environment variable is required"
        exit 2
    }
}

$ckptDir = Join-Path $RunDir "checkpoints"
$resDir = Join-Path $RunDir "results"
$thermalDir = Join-Path $RunDir "thermal"
$kaDir = Join-Path $RunDir "keep_awake"
New-Item -ItemType Directory -Force -Path $ckptDir, $resDir, $thermalDir, $kaDir | Out-Null

# One-time relaunch archive: keep the previous attempt01 audit before the
# resumed arm overwrites it. Files are renamed, never deleted or overwritten.
if ($env:COMP3057_ARCHIVE_ATTEMPT01 -eq "1") {
    $oldRecord = Join-Path $thermalDir "thermal-attempt01.json"
    $oldFinished = Join-Path $thermalDir "finished.json"
    $archivedRecord = Join-Path $thermalDir "thermal-attempt01-lock1950.json"
    if ((Test-Path -LiteralPath $oldRecord) -and -not (Test-Path -LiteralPath $archivedRecord)) {
        Rename-Item -LiteralPath $oldRecord -NewName "thermal-attempt01-lock1950.json"
    }
    if (Test-Path -LiteralPath $oldFinished) {
        $stamp = Get-Date -Format "yyyyMMddTHHmmss"
        $rotatedFinished = Join-Path $thermalDir ("finished.prev-" + $stamp + ".json")
        if (-not (Test-Path -LiteralPath $rotatedFinished)) {
            Rename-Item -LiteralPath $oldFinished -NewName ("finished.prev-" + $stamp + ".json")
        }
    }
}

# Upper bound for waiting on the wrapper. The default is a loose 24 h so a
# normal long training run is never cut short; COMP3057_MAX_WAIT_S overrides it
# for tests and stuck-run recovery. After the deadline the supervisor stops
# waiting, tears the wrapper down and exits non-zero.
$maxWaitSec = 86400
if (-not [string]::IsNullOrWhiteSpace($env:COMP3057_MAX_WAIT_S)) {
    $maxWaitSec = [int]$env:COMP3057_MAX_WAIT_S
}
$cooldownIntervalSec = 60.0
if (-not [string]::IsNullOrWhiteSpace($env:COMP3057_COOLDOWN_INTERVAL_S)) {
    $cooldownIntervalSec = [double]$env:COMP3057_COOLDOWN_INTERVAL_S
}

function Set-HighPriority($proc, $label) {
    if ($null -eq $proc) { return }
    $proc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
}

$kaProc = $null
$wrapper = $null
$exitCode = 125
$exitSource = "unknown"
$timedOut = $false

try {
    # --- Keep-awake companion: SYSTEM | DISPLAY request ---------------------
    $kaLog = Join-Path $kaDir "keep_awake.log"
    $kaProc = Start-Process -FilePath $Python -PassThru -WindowStyle Hidden -ArgumentList @(
        "code\tools\keep_awake.py", "--log", $kaLog,
        "--requests-dir", $kaDir, "--interval", "60"
    )
    Start-Sleep -Seconds 2
    & "C:\Windows\System32\powercfg.exe" /requests |
        Out-File -LiteralPath (Join-Path $kaDir "powercfg-poststart.txt") -Encoding utf8

    $thermalOut = Join-Path $thermalDir "thermal-attempt01.json"
    $wrapperOut = Join-Path $RunDir "training.log"
    $wrapperErr = Join-Path $RunDir "wrapper.err.log"

    $wrapperArgs = @(
        "code\tools\gpu_thermal_log.py",
        "--out", $thermalOut,
        "--interval", "10",
        "--cooldown-temp-c", "70",
        "--cooldown-samples", "3",
        "--cooldown-interval", "$cooldownIntervalSec",
        "--cooldown-timeout", "3600",
        "--thermal-warn-c", "78",
        "--thermal-crit-c", "85",
        "--lock-mhz", "$LockMhz",
        "--thermal-crit-strikes", "3",
        "--thermal-crit-window", "6",
        "--thermal-crit-hits", "3",
        "--thermal-grace-s", "900",
        "--label", $Label,
        "--train-log", $wrapperOut,
        "--", $Python, "code\train.py",
        "--variant", $Variant,
        "--seed", $Seed,
        "--early-stop-metric", "all",
        "--output-dir", $ckptDir,
        "--results-dir", $resDir
    )
    # The v1 arm selected its corpus through a shared extra-id list. The v2 arm
    # passes --subset-file / --corpus-manifest / --vocab-file through $Extra, so
    # the extra-id flags are only emitted when a selection is actually present.
    if (-not [string]::IsNullOrWhiteSpace($Ids)) {
        $wrapperArgs += @(
            "--extra-train-ids", $Ids,
            "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache")
        )
    }
    if (-not [string]::IsNullOrWhiteSpace($Extra)) {
        $wrapperArgs += ($Extra -split " ")
    }

    $wrapper = Start-Process -FilePath $Python -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $wrapperOut -RedirectStandardError $wrapperErr `
        -ArgumentList $wrapperArgs

    # Pin the native handle while the process is alive. A Process object whose
    # handle was never opened can report a null ExitCode after exit, which used
    # to turn a real clean run into a recorded 125. Touching .Handle opens and
    # retains the handle so ExitCode can be read reliably once it terminates.
    $null = $wrapper.Handle

    $trainPid = $null
    $deadline = (Get-Date).AddSeconds($maxWaitSec)
    while (-not $wrapper.HasExited) {
        if ((Get-Date) -gt $deadline) {
            $timedOut = $true
            break
        }
        $remaining = ($deadline - (Get-Date)).TotalSeconds
        Start-Sleep -Seconds ([Math]::Min(10, [Math]::Max(1, $remaining)))
        if (-not $trainPid) {
            $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($wrapper.Id)" -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -like "python*" } | Select-Object -First 1
            if ($child) {
                $trainPid = $child.ProcessId
                Set-HighPriority (Get-Process -Id $trainPid -ErrorAction SilentlyContinue) "train.py"
                Set-HighPriority $wrapper "thermal wrapper"
            }
        }
    }

    if ($timedOut) {
        Write-Host "[FAIL] wrapper exceeded max wait ${maxWaitSec}s; tearing down"
        $exitCode = 124
        $exitSource = "timeout"
        if ($wrapper -and -not $wrapper.HasExited) {
            try {
                Get-CimInstance Win32_Process -Filter "ParentProcessId=$($wrapper.Id)" -ErrorAction SilentlyContinue |
                    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                Stop-Process -Id $wrapper.Id -Force -ErrorAction SilentlyContinue
            } catch {
                Write-Host "[CLEANUP] wrapper stop failed: $_"
            }
        }
    } else {
        # Blocking join: the loop already observed HasExited, so this returns
        # at once. The handle was pinned at launch, so ExitCode reports the real
        # child status instead of a null that Refresh() could not recover.
        $wrapper.WaitForExit(10000) | Out-Null
        $childCode = $null
        try {
            $childCode = $wrapper.ExitCode
        } catch {
            $childCode = $null
        }
        if ($null -ne $childCode) {
            $exitCode = [int]$childCode
            $exitSource = "child"
        } else {
            # Fallback b: the thermal wrapper's finished sentinel records the
            # child status even when the live handle could not be joined.
            $finishedPath = Join-Path $thermalDir "finished.json"
            $thermalCode = $null
            if (Test-Path -LiteralPath $finishedPath) {
                try {
                    $finished = Get-Content -LiteralPath $finishedPath -Raw |
                        ConvertFrom-Json
                    if ($null -ne $finished.exit_code) {
                        $thermalCode = [int]$finished.exit_code
                    }
                } catch {
                    $thermalCode = $null
                }
            }
            if ($null -ne $thermalCode) {
                $exitCode = $thermalCode
                $exitSource = "thermal_finished"
            } else {
                $exitCode = 125
                $exitSource = "unknown"
            }
        }
    }
} catch {
    Write-Host "[FAIL] supervisor error: $_"
    $exitCode = 125
    $exitSource = "unknown"
} finally {
    # The keep-awake companion holds SYSTEM and DISPLAY power requests and must
    # be stopped on every path: clean wrapper exit, wrapper hang, timeout or a
    # script exception. Under $ErrorActionPreference = "Stop" Stop-Process can
    # itself throw, so it is silenced and wrapped in a nested catch to avoid
    # leaking the request holder.
    if ($kaProc -and -not $kaProc.HasExited) {
        try {
            Get-CimInstance Win32_Process -Filter "ParentProcessId=$($kaProc.Id)" -ErrorAction SilentlyContinue |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Stop-Process -Id $kaProc.Id -Force -ErrorAction SilentlyContinue
            Write-Host "[CLEANUP] keep_awake stopped pid=$($kaProc.Id)"
        } catch {
            Write-Host "[CLEANUP] keep_awake stop failed: $_"
        }
    }
}

# The line keeps the grep-able "wrapper exit N" shape and appends the source
# the code came from: child (live handle), thermal_finished (sentinel read
# back), timeout (bounded wait) or unknown (neither source was available).
[System.IO.File]::WriteAllText(
    (Join-Path $RunDir "supervisor.exit.txt"),
    "wrapper exit $exitCode (source: $exitSource)`n",
    (New-Object System.Text.UTF8Encoding($false))
)

# Exit-time write-back: hand the finished terminal state to the queue so the
# entry does not stay stuck in ``running`` until the next manual reconcile.
# This runs on the wrapper's own exit path, after the child has terminated.
# Wrapped in a nested catch so a write-back failure never changes the child
# exit code or leaks a non-zero wrapper status.
try {
    & $Python code\tools\train_queue.py record-outcome --run-dir $RunDir | Out-Null
} catch {
    Write-Host "[CLEANUP] queue outcome write-back failed: $_"
}

exit $exitCode
