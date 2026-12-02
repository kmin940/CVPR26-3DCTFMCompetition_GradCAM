<#
.SYNOPSIS
  Build, smoke-test, validate, and package the FlexiCT-3D-VLM Task 1 image.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File `
    downstream/cvpr26_3dctfm/build_task1_submission.ps1 -TeamSlug flexict
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [ValidatePattern("^[a-z0-9]+$")]
  [string]$TeamSlug,
  [string]$ArtifactDirectory = "outputs/docker_submission",
  [string]$SmokeInput = "assets/pancreas_083_0000.nii.gz",
  [switch]$SkipSmoke,
  [switch]$KeepTar
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$dockerfile = Join-Path $PSScriptRoot "Dockerfile.vlm_submission"
$checkpoint = Join-Path $root "3D_VLM_final_model.pth"
$image = "${TeamSlug}_alldata_lp:latest"
$imageName = "${TeamSlug}_alldata_lp"
$artifactRoot = Join-Path $root $ArtifactDirectory
$tarPath = Join-Path $artifactRoot "${imageName}.tar"
$archivePath = "${tarPath}.gz"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
  throw "Docker CLI was not found. Install/start Docker before packaging the submission."
}
if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
  throw "VLM checkpoint not found: $checkpoint"
}
if ((Get-Item -LiteralPath $checkpoint).Length -lt 1GB) {
  throw "VLM checkpoint is unexpectedly small: $checkpoint"
}

New-Item -ItemType Directory -Force $artifactRoot | Out-Null

Write-Host "[1/5] Building $image" -ForegroundColor Cyan
& docker build --file $dockerfile --tag $image $root
if ($LASTEXITCODE -ne 0) {
  throw "Docker build failed with exit code $LASTEXITCODE"
}

if (-not $SkipSmoke) {
  $smokeSource = (Resolve-Path (Join-Path $root $SmokeInput)).Path
  $caseId = [IO.Path]::GetFileName($smokeSource)
  if ($caseId.EndsWith(".nii.gz")) {
    $caseId = $caseId.Substring(0, $caseId.Length - 7)
  } else {
    $caseId = [IO.Path]::GetFileNameWithoutExtension($caseId)
  }

  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $smokeRoot = Join-Path $artifactRoot "smoke_$stamp"
  $smokeInputs = Join-Path $smokeRoot "inputs"
  $smokeOutputs = Join-Path $smokeRoot "outputs"
  New-Item -ItemType Directory -Force $smokeInputs, $smokeOutputs | Out-Null
  Copy-Item -LiteralPath $smokeSource -Destination $smokeInputs

  Write-Host "[2/5] Running the organizer's exact non-ROI command" -ForegroundColor Cyan
  $containerName = "${imageName}_smoke_$stamp"
  $timer = [Diagnostics.Stopwatch]::StartNew()
  & docker container run --gpus "device=0" -m 32G --name $containerName --rm `
    -v "${smokeInputs}:/workspace/inputs/" `
    -v "${smokeOutputs}:/workspace/outputs/" `
    $image /bin/bash -c "sh extract_feat_LP.sh"
  $runExit = $LASTEXITCODE
  $timer.Stop()
  if ($runExit -ne 0) {
    throw "Docker smoke test failed with exit code $runExit"
  }
  if ($timer.Elapsed.TotalSeconds -ge 40) {
    throw "Smoke inference took $($timer.Elapsed.TotalSeconds.ToString('F2'))s; challenge limit is 40s per case."
  }

  Write-Host "[3/5] Validating flat HDF5 output" -ForegroundColor Cyan
  & docker container run --rm --entrypoint python `
    -v "${smokeOutputs}:/workspace/outputs/:ro" `
    $image /workspace/FlexiCT/downstream/cvpr26_3dctfm/validate_task1_outputs.py `
    --output-dir /workspace/outputs `
    --expected-case-id $caseId `
    --expected-dim 2048
  if ($LASTEXITCODE -ne 0) {
    throw "HDF5 validation failed with exit code $LASTEXITCODE"
  }
  Write-Host "Smoke runtime: $($timer.Elapsed.TotalSeconds.ToString('F2'))s" -ForegroundColor Green
} else {
  Write-Host "[2/5] Smoke test skipped" -ForegroundColor Yellow
  Write-Host "[3/5] HDF5 validation skipped" -ForegroundColor Yellow
}

Write-Host "[4/5] Saving and compressing $image" -ForegroundColor Cyan
& docker image save --output $tarPath $image
if ($LASTEXITCODE -ne 0) {
  throw "docker image save failed with exit code $LASTEXITCODE"
}

$inputStream = [IO.File]::OpenRead($tarPath)
$outputStream = [IO.File]::Create($archivePath)
try {
  $gzip = [IO.Compression.GZipStream]::new(
    $outputStream,
    [IO.Compression.CompressionLevel]::Optimal,
    $false
  )
  try {
    $inputStream.CopyTo($gzip)
  } finally {
    $gzip.Dispose()
  }
} finally {
  $inputStream.Dispose()
  $outputStream.Dispose()
}

if (-not $KeepTar) {
  Remove-Item -LiteralPath $tarPath
}

$archive = Get-Item -LiteralPath $archivePath
if ($archive.Length -ge 15GB) {
  throw "Archive is $($archive.Length) bytes; challenge limit is 15 GB."
}

Write-Host "[5/5] Reload-checking the compressed archive" -ForegroundColor Cyan
& docker image load --input $archivePath
if ($LASTEXITCODE -ne 0) {
  throw "docker image load failed with exit code $LASTEXITCODE"
}

Write-Host "Submission archive: $archivePath" -ForegroundColor Green
Write-Host "Image tag: $image" -ForegroundColor Green
Write-Host "Archive bytes: $($archive.Length)" -ForegroundColor Green
