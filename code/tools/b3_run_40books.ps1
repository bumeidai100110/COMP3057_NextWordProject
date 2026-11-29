# B3 40-book data arm: detached supervisor with resume-on-death, dumps, paired
# bootstraps and the data-arm gate.
#
# Self-detaches through code/tools/b3_launch_detached.py on first entry, so the
# chain owns its own console and survives the launching shell. The detached
# child inherits COMP3057_DETACHED=1 and skips the guard.
#
# Discipline:
#   * GPU must be idle (0% / 0 MiB) before training starts; the thermal wrapper
#     additionally waits for a temperature strictly below 70 C.
#   * 1950 MHz lock is held by the thermal wrapper and released in its finally.
#   * Wrapper and train.py child are raised to High priority; before/after
#     PriorityClass values are recorded in the training log.
#   * A companion keep_awake.py holds ES_SYSTEM_REQUIRED | ES_CONTINUOUS (no
#     display request) for the whole training window.
#   * A restart after a death resumes from the newest complete epoch checkpoint;
#     it never restarts at epoch 0 while one exists.

param(
    [string]$Repo = "",
    [string]$Python = "D:\Anything\python\python.exe"
)

if (-not $Repo) {
    $Repo = if ($env:COMP3057_REPO) { $env:COMP3057_REPO } else { (Get-Location).Path }
}

# --- Self-detach guard: break the console-process-tree coupling -------------
if ($env:COMP3057_DETACHED -ne "1") {
    New-Item -ItemType Directory -Force -Path "runs\tests\logs" | Out-Null
    $PsExe = "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    $launchLog = "runs\tests\logs\TRAIN-27-launch.txt"
    $pidFile = "runs\tests\logs\TRAIN-27.pid.json"
    $env:COMP3057_DETACHED = "1"
    # Windows PowerShell 5.1 decodes a -File argument as ANSI, so a repository
    # path containing non-ASCII characters is mangled before the child starts.
    # The child is therefore started with an ASCII-only -Command that inherits
    # the working directory from this process and reads the script path from the
    # environment block, which travels as Unicode.
    $env:COMP3057_REPO = (Get-Location).Path
    $env:COMP3057_SCRIPT = Join-Path (Get-Location).Path "code\tools\b3_run_40books.ps1"
    & $Python code\tools\b3_launch_detached.py --log $launchLog --pidfile $pidFile -- `
        $PsExe -NoProfile -ExecutionPolicy Bypass -Command '& $env:COMP3057_SCRIPT'
    exit 0
}

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $Repo

# --- Paths and fixed comparison baselines ------------------------------------
$runDir = "runs\2026-11-29-b3-40books"
$ckptDir = Join-Path $runDir "checkpoints"
$resDir = Join-Path $runDir "results"
$tokDir = Join-Path $runDir "token_losses"
$kaDir = Join-Path $runDir "keep_awake"
$trainLog = "runs\tests\logs\TRAIN-27.txt"
$evalLog = "runs\tests\logs\EVAL-41.txt"
New-Item -ItemType Directory -Force -Path $ckptDir, $resDir, $tokDir, $kaDir, "runs\tests\logs" | Out-Null
Add-Content -LiteralPath $evalLog -Encoding utf8 -Value "=== T-0018 B3 40-books arm EVAL-41: dumps / paired bootstraps / gate ($(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss')) ==="

$smi = "C:\Windows\System32\nvidia-smi.exe"
$canonicalDumps = "runs\2026-11-28-both-intervals\token_losses"
$books20Dumps = "runs\2026-11-28-b3-20books-retry6\token_losses"
$baselineCanonicalVal = 4.337187256223219   # canonical both.best_val_loss
$baseline20Val = 4.153428559802993         # 20-book retry6 both.best_val_loss

$idList = (& $Python -c "import json;d=json.load(open('data/candidates/selection.json',encoding='utf-8'));print(','.join(str(b['ebook_id']) for b in d['books']))").Trim()

# Fixed hardware and backend record for the run (discipline C and the cuDNN
# resume caveat from the parent card). The Add-Train lines sit below the helper
# definitions so the functions exist before they are called.
$backendTag = if ($env:NWLM_RNN_BACKEND) { $env:NWLM_RNN_BACKEND } else { "cudnn (default, env unset)" }

function Add-Train($text) {
    $line = "[{0}] {1}" -f (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss"), $text
    Add-Content -LiteralPath $trainLog -Encoding utf8 -Value $line
}

function Get-GpuSample() {
    $row = & $smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.gr --format=csv,noheader,nounits
    $parts = ($row -split ",") | ForEach-Object { $_.Trim() }
    return [ordered]@{
        util_pct = [double]$parts[0]
        memory_mib = [double]$parts[1]
        temp_c = [double]$parts[2]
        clock_mhz = [double]$parts[3]
    }
}

function Get-LatestBatch($logPath) {
    # Cumulative training progress, not the raw per-epoch batch index: the batch
    # counter restarts at every epoch boundary, so a naive delta across that
    # boundary used to come out negative and trip the rate abort.
    if (-not (Test-Path -LiteralPath $logPath)) { return $null }
    $latest = Select-String -Path $logPath -Pattern 'epoch\s+(\d+)\s*\|\s*batch\s+(\d+)/(\d+)' -ErrorAction SilentlyContinue |
        Select-Object -Last 1
    if (-not $latest) { return $null }
    $match = [regex]::Match($latest.Line, 'epoch\s+(\d+)\s*\|\s*batch\s+(\d+)/(\d+)')
    if (-not $match.Success) { return $null }
    $epoch = [int]$match.Groups[1].Value
    $batch = [int]$match.Groups[2].Value
    $perEpoch = [int]$match.Groups[3].Value
    return (($epoch - 1) * $perEpoch) + $batch
}

# --- Wait for an idle GPU before anything is launched ------------------------
Add-Train "Hardware: RTX 4080 Laptop, VRAM 12,282 MiB (12 GB), default power cap 80 W (hardware max 175 W; -pl unsupported on vBIOS)"
Add-Train ("RNN backend: {0}" -f $backendTag)
Add-Train "Resume caveat: under cuDNN a resumed leg is not bit-identical to an uninterrupted counterfactual (the between-layer dropout mask cache rebuilds each process); resume guarantees continue-from-checkpoint only, not equivalence to a never-died run."
Add-Train "Pre-launch GPU check"
$idle = $false
for ($wait = 0; $wait -lt 3600; $wait += 60) {
    $sample = Get-GpuSample
    Add-Train ("idle check: util {0}% memory {1} MiB temp {2} C clock {3} MHz" -f `
        $sample.util_pct, $sample.memory_mib, $sample.temp_c, $sample.clock_mhz)
    if ($sample.util_pct -eq 0 -and $sample.memory_mib -eq 0) { $idle = $true; break }
    Start-Sleep -Seconds 60
}
if (-not $idle) {
    Add-Train "Abort: GPU not idle after cooldown window"
    exit 125
}

# --- Keep-awake companion (SYSTEM request, no display request) ---------------
$kaLog = Join-Path $kaDir "keep_awake.log"
$kaProc = Start-Process -FilePath $Python -PassThru -WindowStyle Hidden -ArgumentList @(
    "code\tools\keep_awake.py", "--log", $kaLog, "--requests-dir", $kaDir, "--interval", "60"
)
Add-Train "Keep-awake companion pid $($kaProc.Id) started"
Start-Sleep -Seconds 2
$kaCim = Get-CimInstance Win32_Process -Filter "ProcessId=$($kaProc.Id)" -ErrorAction SilentlyContinue
if ($kaCim) { Add-Train ("keep-awake command line: " + $kaCim.CommandLine) }
$startReq = Join-Path $kaDir "powercfg-start.txt"
if (Test-Path -LiteralPath $startReq) {
    $systemLine = Select-String -Path $startReq -Pattern "SYSTEM" | Select-Object -First 1
    if ($systemLine) { Add-Train ("powercfg SYSTEM holder (start): " + $systemLine.Line.Trim()) }
}
# Authoritative post-start dump, taken after the 2 s settle delay, so the
# registration has propagated and this file names the companion as holder.
$postReq = Join-Path $kaDir "powercfg-poststart.txt"
& "C:\Windows\System32\powercfg.exe" /requests | Out-File -LiteralPath $postReq -Encoding utf8
$postLine = Select-String -Path $postReq -Pattern "SYSTEM" | Select-Object -First 1
if ($postLine) { Add-Train ("powercfg SYSTEM holder (post-start): " + $postLine.Line.Trim()) }
$holderLine = Select-String -Path $postReq -Pattern "PROCESS" | Select-Object -First 1
if ($holderLine) { Add-Train ("powercfg SYSTEM process: " + $holderLine.Line.Trim()) }

function Set-HighPriority($proc, $label) {
    if ($null -eq $proc) { return }
    $before = $proc.PriorityClass
    $proc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
    Add-Train ("[Priority] pid {0} ({1}) {2} -> High" -f $proc.Id, $label, $before)
}

function Find-TrainChild($wrapperId) {
    $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$wrapperId" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "python*" } | Select-Object -First 1
    if ($null -eq $child) { return $null }
    return Get-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
}

# --- Training resume loop ----------------------------------------------------
$maxAttempts = 20
$attempt = 0
$trainExit = 1
$trainPid = $null

while ($attempt -lt $maxAttempts) {
    $attempt += 1
    $existing = Get-ChildItem -LiteralPath $ckptDir -Filter "epoch_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1

    $trainArgs = @(
        "--variant", "both", "--seed", "42", "--early-stop-metric", "all",
        "--extra-train-ids", $idList,
        "--extra-data-dir", (Join-Path $Repo "data\candidates\_cache"),
        "--output-dir", $ckptDir,
        "--results-dir", $resDir
    )

    if ($existing) {
        $epoch = [int]($existing.BaseName -replace "epoch_", "")
        Add-Train ("[Resume] from epoch_{0:d2} attempt {1}" -f $epoch, $attempt)
        $trainArgs += @("--resume", $existing.FullName)
    } else {
        Add-Train "[Train] fresh start attempt $attempt"
    }
    Add-Train ("[Backend] rnn_backend={0}" -f $backendTag)
    Add-Train ("[Command] python code/train.py " + ($trainArgs -join " "))

    $wrapperArgs = @(
        "code\tools\gpu_thermal_log.py",
        "--out", (Join-Path $runDir "thermal.json"),
        "--interval", "10",
        "--cooldown-below", "70",
        "--cooldown-interval", "60",
        "--cooldown-timeout", "3600",
        "--lock-mhz", "1950",
        "--label", "TRAIN-27",
        "--", $Python, "code\train.py"
    ) + $trainArgs

    $wrapperErr = Join-Path $runDir ("wrapper-attempt{0}.err.log" -f $attempt)
    $wrapperOut = Join-Path $runDir ("training-attempt{0}.log" -f $attempt)
    $wrapper = Start-Process -FilePath $Python -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $wrapperOut -RedirectStandardError $wrapperErr `
        -ArgumentList $wrapperArgs
    Add-Train "Wrapper pid $($wrapper.Id) launched (attempt $attempt)"

    $trainPid = $null
    $hotSince = $null
    $aborted = $false
    $childBorn = $null
    $snapA0 = $null; $snapA1 = $null; $rateA = $null
    $snapB0 = $null; $snapB1 = $null; $rateB = $null

    while (-not $wrapper.HasExited) {
        Start-Sleep -Seconds 10

        if (-not $trainPid) {
            $child = Find-TrainChild $wrapper.Id
            if ($child) {
                $trainPid = $child.Id
                $childBorn = Get-Date
                Set-HighPriority $child "train.py"
                Set-HighPriority $wrapper "thermal wrapper"
            }
        }

        # Batch-rate windows: A = first 5 minutes, B = 10-15 minutes after the
        # training child appears. A drop above 20% suggests S0 standby throttle.
        if ($trainPid -and $childBorn) {
            $elapsed = ((Get-Date) - $childBorn).TotalSeconds
            $batch = Get-LatestBatch $wrapperOut
            if ($null -ne $batch) {
                $now = Get-Date
                if ($null -eq $snapA0) {
                    $snapA0 = @{ t = $now; b = $batch }
                } elseif ($elapsed -ge 300 -and $null -eq $snapA1) {
                    $snapA1 = @{ t = $now; b = $batch }
                    $mins = ($snapA1.t - $snapA0.t).TotalMinutes
                    if ($mins -gt 0) { $rateA = [math]::Round(($snapA1.b - $snapA0.b) / $mins, 4) }
                    Add-Train ("[Rate] window A (first 5 min): {0} batches/min" -f $rateA)
                } elseif ($elapsed -ge 600 -and $null -eq $snapB0) {
                    $snapB0 = @{ t = $now; b = $batch }
                } elseif ($elapsed -ge 900 -and $null -eq $snapB1) {
                    $snapB1 = @{ t = $now; b = $batch }
                    $mins = ($snapB1.t - $snapB0.t).TotalMinutes
                    if ($mins -gt 0) { $rateB = [math]::Round(($snapB1.b - $snapB0.b) / $mins, 4) }
                    Add-Train ("[Rate] window B (10-15 min): {0} batches/min" -f $rateB)
                    if ($null -ne $rateA -and $null -ne $rateB -and $rateA -gt 0 -and $rateB -gt 0 -and $rateB -lt 0.8 * $rateA) {
                        $dropPct = [math]::Round(($rateA - $rateB) / $rateA * 100.0, 4)
                        Add-Train ("Abort: possible S0 standby throttle, rate drop {0}% (A={1}, B={2})" -f $dropPct, $rateA, $rateB)
                        $aborted = $true
                        if ($trainPid) { Stop-Process -Id $trainPid -Force -ErrorAction SilentlyContinue }
                        Stop-Process -Id $wrapper.Id -Force -ErrorAction SilentlyContinue
                        Start-Sleep -Seconds 3
                        & $smi -rgc | Out-Null
                        Add-Train "Clock lock released by the supervisor after the rate abort (-rgc)"
                        break
                    }
                }
            }
        }

        $sample = Get-GpuSample
        if ($sample.temp_c -ge 85.0) {
            if ($null -eq $hotSince) { $hotSince = Get-Date }
            $sustained = ((Get-Date) - $hotSince).TotalSeconds
            if ($sustained -ge 600.0) {
                Add-Train "Abort: temperature >= 85 C sustained for 10 minutes"
                $aborted = $true
                if ($trainPid) { Stop-Process -Id $trainPid -Force -ErrorAction SilentlyContinue }
                Stop-Process -Id $wrapper.Id -Force -ErrorAction SilentlyContinue
                Start-Sleep -Seconds 3
                & $smi -rgc | Out-Null
                Add-Train "Clock lock released by the supervisor after the thermal abort (-rgc)"
                break
            }
        } else {
            $hotSince = $null
        }
    }

    # Read the exit code defensively: a Process object that has already exited
    # can still report a null ExitCode until it is joined or refreshed. A null
    # left here used to read as "none", which failed the clean-exit test and
    # started a resume loop after a run that had in fact finished normally.
    try { $wrapper.WaitForExit(5000) | Out-Null } catch { }
    $wrapper.Refresh()
    $trainExit = $wrapper.ExitCode
    if ($null -eq $trainExit) {
        $trainExit = if (Test-Path -LiteralPath (Join-Path $ckptDir "both.pt")) { 0 } else { 125 }
    }
    Add-Train "Wrapper exited code $trainExit (attempt $attempt)"

    if ($aborted) { break }
    if ($trainExit -eq 0) { break }

    $newest = Get-ChildItem -LiteralPath $ckptDir -Filter "epoch_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if ($null -eq $newest) {
        Add-Train "Training failed with no complete epoch checkpoint; aborting resume loop"
        break
    }
    Add-Train "Death detected; will resume from $($newest.Name) on next attempt"
    # A checkpoint at the final configured epoch means the run finished; resuming
    # past it would only re-run the evaluation leg and cycle without end.
    $epochNo = [int]($newest.BaseName -replace "epoch_", "")
    if ($epochNo -ge 30) {
        Add-Train ("Newest checkpoint {0} is the final epoch; treating the run as complete" -f $newest.Name)
        break
    }
}

# --- Stop the keep-awake companion -------------------------------------------
if ($kaProc -and -not $kaProc.HasExited) {
    Stop-Process -Id $kaProc.Id -Force -ErrorAction SilentlyContinue
    Add-Train "Keep-awake companion stopped"
}

if ($trainExit -ne 0) {
    Add-Train "Training chain did not finish cleanly; exit $trainExit"
    exit $trainExit
}

# --- Per-target loss dumps ----------------------------------------------------
foreach ($split in @("test_id", "test_ood")) {
    & $Python code\tools\dump_token_losses.py `
        --checkpoint (Join-Path $ckptDir "both.pt") `
        --output (Join-Path $tokDir "both_$split.npz") `
        --split $split --data-dir "data\books" *>> $evalLog
    if ($LASTEXITCODE -ne 0) { Add-Content $evalLog "Dump $split failed"; exit $LASTEXITCODE }
}

# --- Paired bootstraps: 40 vs canonical, and 40 vs 20 books -------------------
foreach ($split in @("test_id", "test_ood")) {
    & $Python code\tools\bootstrap_delta.py `
        --baseline (Join-Path $canonicalDumps "both_$split.npz") `
        --candidate (Join-Path $tokDir "both_$split.npz") `
        --output (Join-Path $resDir "bootstrap_b3_40_vs_canonical_$split.json") `
        --label "b3 40 books vs canonical both ($split)" *>> $evalLog
    if ($LASTEXITCODE -ne 0) { Add-Content $evalLog "Bootstrap canonical $split failed"; exit $LASTEXITCODE }

    & $Python code\tools\bootstrap_delta.py `
        --baseline (Join-Path $books20Dumps "both_$split.npz") `
        --candidate (Join-Path $tokDir "both_$split.npz") `
        --output (Join-Path $resDir "bootstrap_b3_40_vs_20_$split.json") `
        --label "b3 40 books vs 20 books both ($split)" *>> $evalLog
    if ($LASTEXITCODE -ne 0) { Add-Content $evalLog "Bootstrap 20 $split failed"; exit $LASTEXITCODE }
}

# --- Gate against canonical and against the 20-book arm ---------------------
$gateCanon = Join-Path $resDir "gate_40books_vs_canonical.json"
& $Python code\tools\b3_gate.py `
    --test-id (Join-Path $resDir "bootstrap_b3_40_vs_canonical_test_id.json") `
    --test-ood (Join-Path $resDir "bootstrap_b3_40_vs_canonical_test_ood.json") `
    --metrics (Join-Path $resDir "both_metrics.json") `
    --baseline-val-loss $baselineCanonicalVal `
    --output $gateCanon *>> $evalLog
if ($LASTEXITCODE -ne 0) { Add-Content $evalLog "Gate vs canonical failed"; exit $LASTEXITCODE }

$gate20 = Join-Path $resDir "gate_40books_vs_20.json"
& $Python code\tools\b3_gate.py `
    --test-id (Join-Path $resDir "bootstrap_b3_40_vs_20_test_id.json") `
    --test-ood (Join-Path $resDir "bootstrap_b3_40_vs_20_test_ood.json") `
    --metrics (Join-Path $resDir "both_metrics.json") `
    --baseline-val-loss $baseline20Val `
    --output $gate20 *>> $evalLog
if ($LASTEXITCODE -ne 0) { Add-Content $evalLog "Gate vs 20 failed"; exit $LASTEXITCODE }

# --- Merge both verdicts into the single 40-book gate file --------------------
$canon = Get-Content -LiteralPath $gateCanon -Raw | ConvertFrom-Json
$twenty = Get-Content -LiteralPath $gate20 -Raw | ConvertFrom-Json
$merged = [ordered]@{
    rule = "D-0021 data-arm gate, 40-book arm"
    candidate = $runDir
    comparisons = [ordered]@{
        vs_canonical = $canon
        vs_20_books = $twenty
    }
    conditions = [ordered]@{
        test_id_ppl_improves_with_interval = [bool]($canon.conditions.test_id_ppl_improves_with_interval -and $twenty.conditions.test_id_ppl_improves_with_interval)
        test_ood_ppl_improves_with_interval = [bool]($canon.conditions.test_ood_ppl_improves_with_interval -and $twenty.conditions.test_ood_ppl_improves_with_interval)
        validation_improves_relative = [bool]($canon.conditions.validation_improves_relative -and $twenty.conditions.validation_improves_relative)
    }
}
# The top-level verdict is the AND of the three merged conditions. Copying the
# canonical comparison's own proceed flag here made a run that failed two of the
# three conditions against the 20-book arm still report proceed = true.
$merged.proceed = [bool]($merged.conditions.test_id_ppl_improves_with_interval -and $merged.conditions.test_ood_ppl_improves_with_interval -and $merged.conditions.validation_improves_relative)
$merged.verdict = if ($merged.proceed) { "proceed" } else { "stop at the 20-book arm" }
$gateOut = Join-Path $runDir "gate_40books.json"
[System.IO.File]::WriteAllText($gateOut, ($merged | ConvertTo-Json -Depth 8), (New-Object System.Text.UTF8Encoding($false)))
Add-Content $evalLog "Merged gate written: $gateOut"

# --- Data stats sanity: frozen vocabulary and unchanged splits ---------------
$statsPath = Join-Path $resDir "data_stats.json"
if (Test-Path -LiteralPath $statsPath) {
    $stats = Get-Content -LiteralPath $statsPath -Raw | ConvertFrom-Json
    Add-Content $evalLog ("data_stats vocab {0} | train {1} | val {2} | test_id {3} | test_ood {4}" -f `
        $stats.vocab_size, $stats.splits.train.tokens, $stats.splits.val.tokens, `
        $stats.splits.test_id.tokens, $stats.splits.test_ood.tokens)
}

Add-Train "40-book chain completed"
exit 0
