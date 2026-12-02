<#
.SYNOPSIS
  End-to-end CVPR26 Task 1 (Linear Probing) validation pipeline for one FlexiCT
  model, over all 17 targets spanning AMOS, COVID-CT, and LUNA25.

.DESCRIPTION
  Chains the three stages and emits a Codabench-ready prediction.zip:
    1. Feature extraction   (run_task1_extract.py)   -- idempotent, skips
                                                         targets already complete
    2. Linear-probe + val   (run_task1_lp_eval.py)    -> <target>/results_noprune/
    3. Submission packaging  (make_task1_submission.py) -> prediction.csv + .zip

  Assumes the eval layout already exists at data/cvpr26_task1_eval (built by
  prepare_task1_data.py). Run from the repository root.

.EXAMPLE
  pwsh downstream/cvpr26_3dctfm/run_task1_pipeline.ps1
  pwsh downstream/cvpr26_3dctfm/run_task1_pipeline.ps1 -Model flexict3d
#>
[CmdletBinding()]
param(
  [ValidateSet("flexict-vlm", "flexict3d", "flexict2d")]
  [string]$Model = "flexict-vlm",
  [string]$Python = "C:/Users/yli2727/.conda/envs/flexict/python.exe",
  [string]$EvalRoot = "data/cvpr26_task1_eval",
  [int]$Epochs = 1000,
  [switch]$SkipExtract
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$embedsMap = @{
  "flexict-vlm" = "outputs/cvpr26_task1_flexictvlm"
  "flexict3d"   = "outputs/cvpr26_task1_flexict3d"
  "flexict2d"   = "outputs/cvpr26_task1_flexict2d"
}
$EmbedsRoot = $embedsMap[$Model]

Write-Host "=== Task 1 pipeline | model=$Model | embeds=$EmbedsRoot ===" -ForegroundColor Cyan

if (-not $SkipExtract) {
  Write-Host "`n[1/3] Feature extraction (all targets, idempotent)..." -ForegroundColor Cyan
  & $Python "$here/run_task1_extract.py" --model $Model --eval-root $EvalRoot --embeds-root $EmbedsRoot
  if ($LASTEXITCODE -ne 0) { throw "Extraction failed ($LASTEXITCODE)" }
} else {
  Write-Host "`n[1/3] Skipping extraction (-SkipExtract)." -ForegroundColor Yellow
}

Write-Host "`n[2/3] Linear-probe training + validation inference..." -ForegroundColor Cyan
& $Python "$here/run_task1_lp_eval.py" `
  --embeds-root $EmbedsRoot `
  --labels-root "$EvalRoot/labels" `
  --epochs $Epochs
if ($LASTEXITCODE -ne 0) { throw "LP eval failed ($LASTEXITCODE)" }

Write-Host "`n[3/3] Building Codabench submission (prediction.csv + prediction.zip)..." -ForegroundColor Cyan
& $Python "$here/make_task1_submission.py" --root $EmbedsRoot --zip
if ($LASTEXITCODE -ne 0) { throw "Submission build failed ($LASTEXITCODE)" }

Write-Host "`nDone. Submit: $EmbedsRoot/prediction.zip (inner file: prediction.csv)" -ForegroundColor Green
