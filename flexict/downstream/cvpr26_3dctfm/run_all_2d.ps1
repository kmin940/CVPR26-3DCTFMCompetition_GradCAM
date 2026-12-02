<#
.SYNOPSIS
  Run FlexiCT-2D feature extraction (extract_features_lp_2d.py) over all CVPR26
  Task-1 eval classes, resumable and with balanced parallel GPU lanes.

.DESCRIPTION
  - Uses ROI masks (--masks-dir) for any class that has a fg_masks/<class> dir;
    processes whole slices for classes without masks.
  - Skips classes whose output embedding count already equals the input case
    count (resume), unless -Force is given.
  - Splits remaining classes across N lanes (default 2) by greedy
    longest-processing-time balancing on case count, then runs the lanes
    concurrently so one lane's CPU resampling overlaps another's GPU inference.
  - Caps CPU threads per lane to avoid oversubscribing the 16 logical cores.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File downstream\cvpr26_3dctfm\run_all_2d.ps1
.EXAMPLE
  .\run_all_2d.ps1 -Lanes 2 -BatchSize 64 -Force
#>
[CmdletBinding()]
param(
    [int]    $Lanes      = 2,
    [int]    $BatchSize  = 64,
    [int]    $ImageSize  = 512,
    [int]    $NumSlices  = 0,
    [int]    $OutputDim  = 2048,
    [int]    $RoiCropMin = 128,
    [string] $TargetSpacing = "2,2,2",
    [string] $PythonExe  = "C:\Users\yli2727\.conda\envs\flexict\python.exe",
    [string] $Repo       = "D:\yl_li\FlexiCT",
    [string] $Checkpoint = "D:\yl_li\FlexiCT\2D_final_model.pth",
    [string] $ImagesRoot = "D:\yl_li\FlexiCT\data\cvpr26_task1_eval\images",
    [string] $MasksRoot  = "D:\yl_li\FlexiCT\data\cvpr26_task1_eval\fg_masks",
    [string] $OutputRoot = "D:\yl_li\FlexiCT\outputs\cvpr26_task1_flexict2d",
    [switch] $Force
)

$ErrorActionPreference = "Stop"
$script  = Join-Path $Repo "downstream\cvpr26_3dctfm\extract_features_lp_2d.py"
$logDir  = Join-Path $OutputRoot "_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Threads per lane: divide logical cores across lanes (>=1).
$cores      = [int]$env:NUMBER_OF_PROCESSORS
if ($cores -le 0) { $cores = 16 }
$threadsPerLane = [Math]::Max(1, [Math]::Floor($cores / [Math]::Max(1,$Lanes)))

# Build the work list: one entry per class, with case count and mask presence.
$work = @()
foreach ($dir in Get-ChildItem -Path $ImagesRoot -Directory | Sort-Object Name) {
    $cls       = $dir.Name
    $inCount   = @(Get-ChildItem -Path $dir.FullName -Filter *.nii.gz -File).Count
    if ($inCount -eq 0) { continue }
    $embDir    = Join-Path (Join-Path $OutputRoot $cls) "embeddings"
    $outCount  = if (Test-Path $embDir) { @(Get-ChildItem -Path $embDir -Filter *.h5 -File).Count } else { 0 }
    $maskDir   = Join-Path $MasksRoot $cls
    $hasMask   = Test-Path $maskDir

    if (-not $Force -and $outCount -ge $inCount) {
        Write-Host ("SKIP  {0,-24} done {1}/{2}{3}" -f $cls,$outCount,$inCount, $(if($hasMask){"  (masked)"}else{""}))
        continue
    }
    $work += [pscustomobject]@{ Class=$cls; Count=$inCount; Done=$outCount; HasMask=$hasMask; MaskDir=$maskDir }
}

if ($work.Count -eq 0) { Write-Host "Nothing to do. All classes complete."; return }

# Greedy LPT balancing: heaviest class to the currently-lightest lane.
$laneClasses = @{}; $laneLoad = @{}
for ($i=0; $i -lt $Lanes; $i++) { $laneClasses[$i] = @(); $laneLoad[$i] = 0 }
foreach ($w in ($work | Sort-Object Count -Descending)) {
    $target = 0; $min = [int]::MaxValue
    for ($i=0; $i -lt $Lanes; $i++) { if ($laneLoad[$i] -lt $min) { $min = $laneLoad[$i]; $target = $i } }
    $laneClasses[$target] += $w
    $laneLoad[$target] += $w.Count
}

Write-Host ""
Write-Host ("Repo={0}  Lanes={1}  BatchSize={2}  ThreadsPerLane={3}" -f $Repo,$Lanes,$BatchSize,$threadsPerLane)
for ($i=0; $i -lt $Lanes; $i++) {
    $names = ($laneClasses[$i] | ForEach-Object { $_.Class }) -join ", "
    Write-Host ("Lane {0}: {1} cases across {2} classes -> {3}" -f $i,$laneLoad[$i],$laneClasses[$i].Count,$names)
}
Write-Host ""

# Per-lane worker: process its classes sequentially.
$worker = {
    param($laneId, $items, $py, $script, $repo, $ckpt, $imagesRoot, $outRoot,
          $batch, $imgSize, $numSlices, $outDim, $roiMin, $spacing, $threads, $logDir)

    $env:OMP_NUM_THREADS = "$threads"
    $env:MKL_NUM_THREADS = "$threads"
    $env:OPENBLAS_NUM_THREADS = "$threads"
    $env:ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = "$threads"
    $env:PYTHONPATH = $repo

    foreach ($w in $items) {
        $cls    = $w.Class
        $inDir  = Join-Path $imagesRoot $cls
        $outDir = Join-Path $outRoot $cls
        $log    = Join-Path $logDir ("{0}.log" -f $cls)

        $cmd = @(
            $script,
            "--input-dir",  $inDir,
            "--output-dir", $outDir,
            "--checkpoint", $ckpt,
            "--target-spacing", $spacing,
            "--device", "cuda",
            "--output-dim", "$outDim",
            "--batch-size", "$batch",
            "--image-size", "$imgSize",
            "--num-slices", "$numSlices",
            "--roi-crop-min-size", "$roiMin",
            "--amp"
        )
        if ($w.HasMask) { $cmd += @("--masks-dir", $w.MaskDir) }

        "[lane $laneId] START $cls  ($($w.Count) cases, masks=$($w.HasMask))  $(Get-Date -Format o)"
        & $py @cmd *> $log
        if ($LASTEXITCODE -ne 0) {
            "[lane $laneId] FAILED $cls (exit $LASTEXITCODE) - see $log"
        } else {
            "[lane $laneId] DONE  $cls  $(Get-Date -Format o)"
        }
    }
}

$jobs = @()
for ($i=0; $i -lt $Lanes; $i++) {
    if ($laneClasses[$i].Count -eq 0) { continue }
    $jobs += Start-Job -Name "flexict2d_lane$i" -ScriptBlock $worker -ArgumentList `
        $i, $laneClasses[$i], $PythonExe, $script, $Repo, $Checkpoint, $ImagesRoot, $OutputRoot, `
        $BatchSize, $ImageSize, $NumSlices, $OutputDim, $RoiCropMin, $TargetSpacing, $threadsPerLane, $logDir
}

Write-Host "Started $($jobs.Count) lane job(s). Streaming progress (Ctrl-C detaches; jobs keep running)..."
Write-Host "Per-class logs: $logDir"
Write-Host ""

while ($jobs | Where-Object { $_.State -eq 'Running' }) {
    $jobs | Receive-Job
    Start-Sleep -Seconds 10
}
$jobs | Receive-Job
$jobs | Remove-Job
Write-Host "All lanes finished."
