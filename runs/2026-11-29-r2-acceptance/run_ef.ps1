# R2 acceptance rerun driver (E = uninterrupted, F = killed after epoch 1 then resumed).
# Native CUDA RNN backend via NWLM_RNN_BACKEND=native; defaults otherwise unchanged.
# Diagnostic harness inside the owned acceptance tree; no real arm, no ledger write.

param(
    [ValidateSet("fresh", "stage1", "resume")]
    [string]$Stage,
    [string]$Run = "E"
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Code = Join-Path $Repo "code"
$Acc = $PSScriptRoot
$Books = Join-Path $Acc "books8"
$Python = "D:\Anything\python\python.exe"

$Out = Join-Path $Acc "$Run\checkpoints"
$Res = Join-Path $Acc "$Run\results"
$env:NWLM_RNN_BACKEND = "native"

$Common = @(
    "train.py",
    "--variant", "basic",
    "--epochs", "2",
    "--seed", "42",
    "--num-workers", "0",
    "--data-dir", $Books,
    "--output-dir", $Out,
    "--results-dir", $Res
)

if ($Stage -eq "resume") {
    $Ckpt = Join-Path $Out "epoch_01.pt"
    $Log = Join-Path $Acc "$Run\run-resume.log"
    $Err = Join-Path $Acc "$Run\run-resume.err.log"
    $CliArgs = $Common + @("--resume", $Ckpt)
} elseif ($Stage -eq "stage1") {
    $Log = Join-Path $Acc "$Run\stage1.log"
    $Err = Join-Path $Acc "$Run\stage1.err.log"
    $CliArgs = $Common
} else {
    $Log = Join-Path $Acc "$Run\run.log"
    $Err = Join-Path $Acc "$Run\run.err.log"
    $CliArgs = $Common
}

$Proc = Start-Process -FilePath $Python -WorkingDirectory $Code `
    -RedirectStandardOutput $Log -RedirectStandardError $Err `
    -ArgumentList $CliArgs -PassThru
Write-Output ("PID {0} | stage {1} | run {2}" -f $Proc.Id, $Stage, $Run)
Write-Output ("LOG {0}" -f $Log)
