# Retry the 20-book data arm (sixth attempt, detached supervisor), then gate
# the conditional 40-book arm.
#
# This script relaunches itself through code/tools/b3_launch_detached.py on the
# first entry, so the scheduled task instance exits 0 immediately and the real
# work runs in a console-free detached child. The guard cannot recurse: the
# detached child inherits COMP3057_DETACHED=1 and skips the guard.

param(
    [string]$Repo = "D:\Desktop\作业\COMP3057\3057Project",
    [string]$Python = "D:\Anything\python\python.exe"
)

# --- Self-detach guard: break the console-process-tree coupling (R1) ---------
if ($env:COMP3057_DETACHED -ne "1") {
    New-Item -ItemType Directory -Force -Path "runs\tests\logs" | Out-Null
    $PsExe = "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    $launchLog = "runs\tests\logs\TRAIN-25-launch.2.txt"
    $pidFile = "runs\tests\logs\TRAIN-25.pid.2.json"
    $env:COMP3057_DETACHED = "1"
    & $Python code\tools\b3_launch_detached.py --log $launchLog --pidfile $pidFile -- `
        $PsExe -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath
    exit 0
}

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $Repo

$queueDir = "runs\2026-11-28-b3-queue"
$retryDir = "runs\2026-11-28-b3-20books-retry6"
$wideDir = "runs\2026-11-28-b3-40books"
$statusPath = Join-Path $queueDir "resume-status.json"
$baselineValLoss = 4.337187256223219  # comparison.json -> both.best_val_loss
$canonicalDumps = "runs\2026-11-28-both-intervals\token_losses"

New-Item -ItemType Directory -Force -Path $queueDir, "runs\tests\logs", $retryDir | Out-Null

$state = [ordered]@{
    queue = "B3 20-book retry and conditional 40-book arm"
    decision = "D-0022"
    started = (Get-Date).ToString("yyyy-MM-ddTHH:mm")
    stages = @()
    verdict = "running"
    finished_at = ""
}
function Save-Status {
    $state.finished_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm")
    $json = $script:state | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText((Join-Path $Repo $script:statusPath), $json, (New-Object System.Text.UTF8Encoding($false)))
}
function Add-Stage($name, $result, $exitCode, $detail) {
    $script:state.stages += [ordered]@{
        name = $name
        result = $result
        exit_code = $exitCode
        detail = $detail
        at = (Get-Date).ToString("yyyy-MM-ddTHH:mm")
    }
    Save-Status
}
function Invoke-Training($label, $runDir, $trainArgs) {
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $log = "runs\tests\logs\$label.txt"
    $metrics = Join-Path $runDir "results\both_metrics.json"
    if (Test-Path -LiteralPath $metrics) {
        Add-Content -LiteralPath $log -Value "[exit] 0"
        return 0
    }
    $cmdArgs = @(
        "code\tools\gpu_thermal_log.py",
        "--interval", "10",
        "--cooldown-below", "70",
        "--cooldown-interval", "60",
        "--cooldown-timeout", "3600",
        "--lock-mhz", "1950",
        "--label", $label,
        "--out", (Join-Path $runDir "thermal.json"),
        "--", $Python, "code\train.py"
    ) + $trainArgs
    & $Python @cmdArgs *> $log
    $code = $LASTEXITCODE
    Add-Content -LiteralPath $log -Value "[exit] $code"
    return $code
}
function Invoke-Dump($label, $runDir, $split) {
    & $Python code\tools\dump_token_losses.py --checkpoint (Join-Path $runDir "checkpoints\both.pt") `
        --output (Join-Path $runDir "token_losses\both_$split.npz") --split $split `
        --data-dir "data\books" *>> "runs\tests\logs\$label.txt"
    return $LASTEXITCODE
}

Save-Status

# Keep the host awake without touching the user's power plan: a thread-level
# execution-state request lasts for this process and dies with it.
Add-Type -Namespace Win -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1
[void][Win.Power]::SetThreadExecutionState([uint32]([uint64]$ES_CONTINUOUS + [uint64]$ES_SYSTEM_REQUIRED))
function Restore-Power {
    [void][Win.Power]::SetThreadExecutionState($ES_CONTINUOUS)
}

try {
    $idList = (& $Python -c "import json;d=json.load(open('data/candidates/selection.json',encoding='utf-8'));print(','.join(str(b['ebook_id']) for b in d['books']))").Trim()
    $ids20 = ($idList -split ',')[0..19] -join ','
    $ids40 = $idList

    # --- 20-book retry ------------------------------------------------------
    $code = Invoke-Training "TRAIN-25" $retryDir @(
        "--variant", "both", "--seed", "42", "--early-stop-metric", "all",
        "--extra-train-ids", $ids20,
        "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache"),
        "--output-dir", "runs\2026-11-28-b3-20books-retry6\checkpoints",
        "--results-dir", "runs\2026-11-28-b3-20books-retry6\results"
    )
    $reused20 = Test-Path -LiteralPath (Join-Path $retryDir "results\both_metrics.json")
    $result20 = if ($code -eq 0) { if ($reused20) { "reused" } else { "pass" } } else { "fail" }
    Add-Stage "20-book retry" $result20 $code "runs/2026-11-28-b3-20books-retry6"
    if ($code -ne 0) { $state.verdict = "stopped: 20-book retry failed"; Save-Status; Restore-Power; exit 1 }

    # --- evidence dumps and gate -------------------------------------------
    foreach ($split in @("test_id", "test_ood")) {
        $code = Invoke-Dump "EVAL-35" $retryDir $split
        if ($code -ne 0) { Add-Stage "20-book dump $split" "fail" $code "dump failed"; $state.verdict = "stopped: dump failed"; Save-Status; Restore-Power; exit 1 }
        & $Python code\tools\bootstrap_delta.py --baseline (Join-Path $canonicalDumps "both_$split.npz") `
            --candidate (Join-Path $retryDir "token_losses\both_$split.npz") `
            --output (Join-Path $retryDir "results\bootstrap_b3_20_vs_canonical_$split.json") `
            --label "b3 20 books vs canonical both ($split)" *>> "runs\tests\logs\EVAL-35.txt"
        if ($LASTEXITCODE -ne 0) { Add-Stage "20-book bootstrap $split" "fail" $LASTEXITCODE "bootstrap failed"; $state.verdict = "stopped: bootstrap failed"; Save-Status; Restore-Power; exit 1 }
    }
    Add-Stage "20-book dumps and bootstraps" "pass" 0 "EVAL-35"

    & $Python code\tools\b3_gate.py `
        --test-id (Join-Path $retryDir "results\bootstrap_b3_20_vs_canonical_test_id.json") `
        --test-ood (Join-Path $retryDir "results\bootstrap_b3_20_vs_canonical_test_ood.json") `
        --metrics (Join-Path $retryDir "results\both_metrics.json") `
        --baseline-val-loss $baselineValLoss `
        --output (Join-Path $retryDir "gate_20books.json") *>> "runs\tests\logs\EVAL-35.txt"
    $gateCode = $LASTEXITCODE
    $proceed = (& $Python -c "import json;print(json.load(open(r'runs/2026-11-28-b3-20books-retry6/gate_20books.json'))['proceed'])").Trim()
    Add-Stage "data-arm gate" $(if ($gateCode -eq 0) { "pass" } else { "fail" }) $gateCode "proceed=$proceed"

    if ($proceed -eq "True") {
        # --- 40-book arm ----------------------------------------------------
        $code = Invoke-Training "TRAIN-26" $wideDir @(
            "--variant", "both", "--seed", "42", "--early-stop-metric", "all",
            "--extra-train-ids", $ids40,
            "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache"),
            "--output-dir", "runs\2026-11-28-b3-40books\checkpoints",
            "--results-dir", "runs\2026-11-28-b3-40books\results"
        )
        $reused40 = Test-Path -LiteralPath (Join-Path $wideDir "results\both_metrics.json")
        $result40 = if ($code -eq 0) { if ($reused40) { "reused" } else { "pass" } } else { "fail" }
        Add-Stage "40-book arm" $result40 $code "runs/2026-11-28-b3-40books"
        if ($code -ne 0) { $state.verdict = "stopped: 40-book arm failed"; Save-Status; Restore-Power; exit 1 }

        $script:activeLabel = "EVAL-36"
        foreach ($split in @("test_id", "test_ood")) {
            $code = Invoke-Dump "EVAL-36" $wideDir $split
            if ($code -ne 0) { Add-Stage "40-book dump $split" "fail" $code "dump failed"; $state.verdict = "stopped: dump failed"; Save-Status; Restore-Power; exit 1 }
            & $Python code\tools\bootstrap_delta.py --baseline (Join-Path $canonicalDumps "both_$split.npz") `
                --candidate (Join-Path $wideDir "token_losses\both_$split.npz") `
                --output (Join-Path $wideDir "results\bootstrap_b3_40_vs_canonical_$split.json") `
                --label "b3 40 books vs canonical both ($split)" *>> "runs\tests\logs\EVAL-36.txt"
            if ($LASTEXITCODE -ne 0) { Add-Stage "40-book bootstrap $split" "fail" $LASTEXITCODE "bootstrap failed"; $state.verdict = "stopped: bootstrap failed"; Save-Status; Restore-Power; exit 1 }
        }
        Add-Stage "40-book dumps and bootstraps" "pass" 0 "EVAL-36"
    }

    $state.verdict = "all requested stages completed"
    Save-Status

    # No commit/push here: the finishing stage handles git once the ledger rows
    # are written. This script only records its own summary outside the repo.
    $note = @(
        "resume finished " + (Get-Date).ToString("yyyy-MM-ddTHH:mm"),
        "verdict: $($state.verdict)"
    ) -join [Environment]::NewLine
    [System.IO.File]::WriteAllText((Join-Path $env:TEMP "comp3057_b3_resume_final.txt"), $note, (New-Object System.Text.UTF8Encoding($false)))
    Restore-Power
    exit 0
} finally {
    Restore-Power
}
