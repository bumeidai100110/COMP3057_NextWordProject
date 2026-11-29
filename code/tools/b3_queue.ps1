# B3 training queue: seed replication, then the 20-book data arm, then a conditional 40-book arm.
#
# Serial by construction: one wrapper call at a time, each waiting for the GPU to
# fall strictly below 70 C, each locking 1950 MHz and releasing in finally. The
# 40-book arm only starts when the pre-declared gate (D-0021) passes.
#
# The queue starts at a fixed wall-clock time so the run can be prepared before
# it begins. Status is rewritten to runs/2026-11-28-b3-queue/status.json after
# every stage, and the results are committed and pushed at the end when every
# stage exited 0 and the gates pass.

param(
    [string]$StartAt = "2026-11-28T03:00",
    [string]$Repo = "D:\Desktop\作业\COMP3057\3057Project",
    [string]$Python = "D:\Anything\python\python.exe",
    [string]$Git = "D:\Desktop\作业\Git\cmd\git.exe"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $Repo

$queueDir = "runs\2026-11-28-b3-queue"
New-Item -ItemType Directory -Force -Path $queueDir, "runs\tests\logs" | Out-Null
$statusPath = Join-Path $queueDir "status.json"
$baselineValLoss = 4.337187256223219  # comparison.json -> both.best_val_loss

$state = [ordered]@{
    queue = "B3 seed replication and data arms"
    decision = "D-0021"
    start_at = $StartAt
    started = $false
    stages = @()
    verdict = "not started"
    finished_at = ""
}
function Save-Status {
    $state.finished_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm")
    $json = $script:state | ConvertTo-Json -Depth 6
    $path = Join-Path $Repo $script:statusPath
    [System.IO.File]::WriteAllText($path, $json, (New-Object System.Text.UTF8Encoding($false)))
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

$waitUntil = [datetime]::ParseExact($StartAt, "yyyy-MM-ddTHH:mm", $null)
while ((Get-Date) -lt $waitUntil) { Start-Sleep -Seconds 20 }
$state.started = $true
Save-Status

$idList = & $Python -c "import json;d=json.load(open('data/candidates/selection.json',encoding='utf-8'));print(','.join(str(b['ebook_id']) for b in d['books']))"
$ids20 = ($idList.Trim() -split ',')[0..19] -join ','
$ids40 = $idList.Trim()

function Invoke-Training($label, $runDir, $trainArgs) {
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $log = "runs\tests\logs\$label.txt"
    $thermal = Join-Path $runDir "thermal.json"
    $cmdArgs = @(
        "code\tools\gpu_thermal_log.py",
        "--interval", "10",
        "--cooldown-below", "70",
        "--cooldown-interval", "60",
        "--cooldown-timeout", "3600",
        "--lock-mhz", "1950",
        "--label", $label,
        "--out", $thermal,
        "--", $Python, "code\train.py"
    ) + $trainArgs
    & $Python @cmdArgs *> $log
    return $LASTEXITCODE
}

function Invoke-Dump($label, $runDir, $split, $suffix) {
    $log = "runs\tests\logs\$label.txt"
    New-Item -ItemType Directory -Force -Path (Join-Path $runDir "token_losses") | Out-Null
    & $Python code\tools\dump_token_losses.py --checkpoint (Join-Path $runDir "checkpoints\both.pt") `
        --output (Join-Path $runDir "token_losses\both_$suffix.npz") --split $split *>> $log
    return $LASTEXITCODE
}

# --- Stage 1: both, seed 43 -------------------------------------------------
$code = Invoke-Training "TRAIN-14" "runs\2026-11-28-both-seed43" @(
    "--variant", "both", "--seed", "43", "--early-stop-metric", "all",
    "--output-dir", "runs\2026-11-28-both-seed43\checkpoints",
    "--results-dir", "runs\2026-11-28-both-seed43\results"
)
Add-Stage "both seed 43" $(if ($code -eq 0) { "pass" } else { "fail" }) $code "runs/2026-11-28-both-seed43"
if ($code -ne 0) { $state.verdict = "stopped: seed 43 failed"; Save-Status; exit 1 }

# --- Stage 2: both, seed 44 -------------------------------------------------
$code = Invoke-Training "TRAIN-15" "runs\2026-11-28-both-seed44" @(
    "--variant", "both", "--seed", "44", "--early-stop-metric", "all",
    "--output-dir", "runs\2026-11-28-both-seed44\checkpoints",
    "--results-dir", "runs\2026-11-28-both-seed44\results"
)
Add-Stage "both seed 44" $(if ($code -eq 0) { "pass" } else { "fail" }) $code "runs/2026-11-28-both-seed44"
if ($code -ne 0) { $state.verdict = "stopped: seed 44 failed"; Save-Status; exit 1 }

# --- Stage 3: 20-book data arm, frozen vocabulary, original splits ----------
$code = Invoke-Training "TRAIN-16" "runs\2026-11-28-b3-20books" @(
    "--variant", "both", "--seed", "42", "--early-stop-metric", "all",
    "--extra-train-ids", $ids20,
    "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache"),
    "--output-dir", "runs\2026-11-28-b3-20books\checkpoints",
    "--results-dir", "runs\2026-11-28-b3-20books\results"
)
Add-Stage "20-book data arm" $(if ($code -eq 0) { "pass" } else { "fail" }) $code "runs/2026-11-28-b3-20books"
if ($code -ne 0) { $state.verdict = "stopped: 20-book arm failed"; Save-Status; exit 1 }

$code = Invoke-Dump "EVAL-26" "runs\2026-11-28-b3-20books" "test_id" "test_id"
if ($code -ne 0) { Add-Stage "20-book dump test_id" "fail" $code "dump failed"; $state.verdict = "stopped: 20-book dump failed"; Save-Status; exit 1 }
$code = Invoke-Dump "EVAL-26" "runs\2026-11-28-b3-20books" "test_ood" "test_ood"
if ($code -ne 0) { Add-Stage "20-book dump test_ood" "fail" $code "dump failed"; $state.verdict = "stopped: 20-book dump failed"; Save-Status; exit 1 }

$canonicalDumps = "runs\2026-11-28-both-intervals\token_losses"
foreach ($split in @("test_id", "test_ood")) {
    & $Python code\tools\bootstrap_delta.py `
        --baseline (Join-Path $canonicalDumps "both_$split.npz") `
        --candidate "runs\2026-11-28-b3-20books\token_losses\both_$split.npz" `
        --output "runs\2026-11-28-b3-20books\results\bootstrap_b3_20_vs_canonical_$split.json" `
        --label "b3 20 books vs canonical both ($split)" *>> "runs\tests\logs\EVAL-26.txt"
    if ($LASTEXITCODE -ne 0) { Add-Stage "20-book bootstrap $split" "fail" $LASTEXITCODE "bootstrap failed"; $state.verdict = "stopped: bootstrap failed"; Save-Status; exit 1 }
}
Add-Stage "20-book dumps and bootstraps" "pass" 0 "EVAL-26"

& $Python code\tools\b3_gate.py `
    --test-id "runs\2026-11-28-b3-20books\results\bootstrap_b3_20_vs_canonical_test_id.json" `
    --test-ood "runs\2026-11-28-b3-20books\results\bootstrap_b3_20_vs_canonical_test_ood.json" `
    --metrics "runs\2026-11-28-b3-20books\results\both_metrics.json" `
    --baseline-val-loss $baselineValLoss `
    --output "runs\2026-11-28-b3-20books\gate_20books.json" *>> "runs\tests\logs\EVAL-26.txt"
$gateCode = $LASTEXITCODE
$proceed = (& $Python -c "import json;print(json.load(open(r'runs/2026-11-28-b3-20books/gate_20books.json'))['proceed'])").Trim()
Add-Stage "data-arm gate" $(if ($gateCode -eq 0) { "pass" } else { "fail" }) $gateCode "proceed=$proceed"

if ($proceed -eq "True") {
    # --- Stage 4: 40-book arm, only when the gate passed --------------------
    $code = Invoke-Training "TRAIN-17" "runs\2026-11-28-b3-40books" @(
        "--variant", "both", "--seed", "42", "--early-stop-metric", "all",
        "--extra-train-ids", $ids40,
        "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache"),
        "--output-dir", "runs\2026-11-28-b3-40books\checkpoints",
        "--results-dir", "runs\2026-11-28-b3-40books\results"
    )
    Add-Stage "40-book data arm" $(if ($code -eq 0) { "pass" } else { "fail" }) $code "runs/2026-11-28-b3-40books"
    if ($code -ne 0) { $state.verdict = "stopped: 40-book arm failed"; Save-Status; exit 1 }

    $code = Invoke-Dump "EVAL-27" "runs\2026-11-28-b3-40books" "test_id" "test_id"
    if ($code -ne 0) { Add-Stage "40-book dump test_id" "fail" $code "dump failed"; $state.verdict = "stopped: 40-book dump failed"; Save-Status; exit 1 }
    $code = Invoke-Dump "EVAL-27" "runs\2026-11-28-b3-40books" "test_ood" "test_ood"
    if ($code -ne 0) { Add-Stage "40-book dump test_ood" "fail" $code "dump failed"; $state.verdict = "stopped: 40-book dump failed"; Save-Status; exit 1 }

    foreach ($split in @("test_id", "test_ood")) {
        & $Python code\tools\bootstrap_delta.py `
            --baseline (Join-Path $canonicalDumps "both_$split.npz") `
            --candidate "runs\2026-11-28-b3-40books\token_losses\both_$split.npz" `
            --output "runs\2026-11-28-b3-40books\results\bootstrap_b3_40_vs_canonical_$split.json" `
            --label "b3 40 books vs canonical both ($split)" *>> "runs\tests\logs\EVAL-27.txt"
        if ($LASTEXITCODE -ne 0) { Add-Stage "40-book bootstrap $split" "fail" $LASTEXITCODE "bootstrap failed"; $state.verdict = "stopped: bootstrap failed"; Save-Status; exit 1 }
    }
    Add-Stage "40-book dumps and bootstraps" "pass" 0 "EVAL-27"
}

$state.verdict = "all requested stages completed"
Save-Status

# --- Commit and push only when every stage exited 0 and the gates pass ------
# Nothing is written into the repository after the push: a final confirmation
# would leave the tree dirty and make G2 meaningless. The confirmation goes to
# a file outside the repository.
& $Python code\tools\agentops.py gate g1 *> "runs\tests\logs\QUEUE-GATES.txt"
if ($LASTEXITCODE -ne 0) { $state.verdict = "failed: G1 before commit"; Save-Status; exit 1 }
& $Git add -A
& $Git commit -m "Record seed replication and the B3 data arms (D-0021)" *>> "runs\tests\logs\QUEUE-GATES.txt"
if ($LASTEXITCODE -ne 0) { $state.verdict = "failed: commit"; Save-Status; exit 1 }
& $Python code\tools\agentops.py gate g2 *>> "runs\tests\logs\QUEUE-GATES.txt"
if ($LASTEXITCODE -ne 0) { $state.verdict = "failed: G2 before push"; Save-Status; exit 1 }
$headBefore = (& $Git log -1 --oneline).Trim()
& $Git push origin main *>> "runs\tests\logs\QUEUE-GATES.txt"
$pushCode = $LASTEXITCODE
$note = @(
    "queue finished " + (Get-Date).ToString("yyyy-MM-ddTHH:mm"),
    "push exit code: $pushCode",
    "head: $headBefore",
    "verdict: $($state.verdict)"
) -join [Environment]::NewLine
Set-Content -LiteralPath (Join-Path $env:TEMP "comp3057_b3_queue_final.txt") -Value $note -Encoding UTF8
if ($pushCode -ne 0) { exit 1 }
exit 0
