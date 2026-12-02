# Task 1 Submission Guide: FlexiCT 3D VLM

This guide targets **Task 1: Linear Probing, All Data Track** using
`3D_VLM_final_model.pth`.

The official Codabench page and challenge repository describe Task 1 as a
Docker-based feature extraction submission. The organizer runs
`extract_feat_LP.sh` with CT volumes mounted at `/workspace/inputs`, output
mounted at `/workspace/outputs`, and optional ROI masks passed through
`MASKS_DIR`. The Docker container is then used to generate frozen features for
linear probing.

The Docker path is the same path used to produce the checked local validation
results: LPS orientation, 2 mm isotropic resampling, `[-1000, 1000]` HU clipping,
per-volume z-score normalization, a `96x192x192` crop cap, FlexiCT-3D-VLM
`CLS + mean(patch)` projection, and ROI-aware patch pooling. Across the 17
checked validation targets, the saved results average 0.7704 balanced accuracy
and 0.8066 AUROC.

Sources:

- Codabench competition page:
  `https://www.codabench.org/competitions/12650/#/pages-tab`
- Official challenge repository:
  `https://github.com/kmin940/CVPR26-3DCTFMCompetition`
- Reference Docker command pattern:
  `external/CVPR26-3DCTFMCompetition/README.md`

## Eligibility Check

The technical archive is only one part of a valid entry. The current challenge
rules also require a methodology paper, allow only one foundation model per
submission, and prohibit submitting unmodified off-the-shelf weights with only
pre/post-processing changes. They also state that external pretrained models
and datasets had to be registered before 2026-04-15. In the method description,
identify FlexiCT-3D-VLM as the team's trained model and document its
anatomy-to-3D-to-report-aligned pretraining progression. Confirm that its model
and data registration is already on file with the organizers.

## 1. What To Submit

Submit a Docker image archive, not the local `.h5` embeddings.

For the All Data Track, use this naming pattern:

```text
<teamname>_alldata_lp.tar.gz
```

The image inside should be tagged:

```text
<teamname>_alldata_lp:latest
```

Replace `<teamname>` with the exact team slug you want the organizers to use.
Keep it lowercase, simple, and without spaces.

This repository now has a VLM-specific submission Dockerfile:

```text
downstream/cvpr26_3dctfm/Dockerfile.vlm_submission
```

It bakes in:

- `MODEL=flexict-vlm`
- `CHECKPOINT=/workspace/checkpoints/3D_VLM_final_model.pth`
- `TARGET_SPACING=2,2,2`
- `MAX_SHAPE=96,192,192`
- `OUTPUT_DIM=2048`
- `OUTPUT_LAYOUT=flat`

`OUTPUT_LAYOUT=flat` is intentional for organizer Docker wrappers: the container
writes `/workspace/outputs/<case_id>.h5`. Our local extraction scripts still
default to `$OUTPUT_DIR/embeddings/<case_id>.h5` for local LP evaluation.

The image has no forced entrypoint. Its working directory contains
`extract_feat_LP.sh`, and the script is POSIX-compatible because the organizer
invokes it through `sh`, not through its shebang.

## 2. Pre-Submission Checks

From the repository root:

```powershell
Test-Path 3D_VLM_final_model.pth
Test-Path downstream\cvpr26_3dctfm\Dockerfile.vlm_submission
Test-Path downstream\cvpr26_3dctfm\extract_feat_LP.sh
```

Confirm the VLM checkpoint is present and not a zero-byte file:

```powershell
Get-ChildItem 3D_VLM_final_model.pth | Select-Object Name,Length
```

The expected checkpoint size in this workspace is about 1.77 GB.

Docker is required to build and package the final submission. Docker is not
required for local feature extraction or local LP validation.

## 3. Build The Submission Image

The reproducible builder is the preferred path:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  downstream\cvpr26_3dctfm\build_task1_submission.ps1 `
  -TeamSlug flexict
```

It performs all of the following:

- builds `flexict_alldata_lp:latest`;
- stages one CT for an isolated non-ROI smoke test;
- runs the organizer's exact `/bin/bash -c "sh extract_feat_LP.sh"` command;
- rejects a runtime of 40 seconds or more;
- validates flat `(2048,)`, finite `float32` HDF5 output;
- saves and gzip-compresses the image;
- reload-checks the final `.tar.gz`.

The resulting archive is:

```text
outputs/docker_submission/flexict_alldata_lp.tar.gz
```

The `.dockerignore` allowlists only the model package, challenge wrapper,
license/readme, and VLM checkpoint, so unrelated local data and outputs cannot
leak into the image.

To build manually:

```powershell
$env:IMAGE = "flexict_alldata_lp"
docker build `
  -f downstream\cvpr26_3dctfm\Dockerfile.vlm_submission `
  -t ${env:IMAGE}:latest `
  .
```

## 4. Smoke Test The Docker Image

The builder uses `assets/pancreas_083_0000.nii.gz` as an isolated non-ROI input.
For a manual test, put only that CT in the mounted input directory:

```powershell
New-Item -ItemType Directory -Force outputs\submit_vlm_input | Out-Null
New-Item -ItemType Directory -Force outputs\submit_vlm_nonroi | Out-Null
Copy-Item assets\pancreas_083_0000.nii.gz outputs\submit_vlm_input\

docker container run --gpus '"device=0"' -m 32G --rm `
  --name ${env:IMAGE}_smoke `
  -v "${PWD}\outputs\submit_vlm_input:/workspace/inputs/" `
  -v "${PWD}\outputs\submit_vlm_nonroi:/workspace/outputs/" `
  ${env:IMAGE}:latest `
  /bin/bash -c "sh extract_feat_LP.sh"
```

Verify the output:

```powershell
C:\Users\yli2727\.conda\envs\flexict\python.exe `
  downstream\cvpr26_3dctfm\validate_task1_outputs.py `
  --output-dir outputs\submit_vlm_nonroi `
  --expected-case-id pancreas_083_0000
```

Expected:

```text
(2048,) float32 True
```

Then test the ROI mount pattern. The organizer pattern mounts masks under
`/workspace/inputs/fg_masks/...` and sets `MASKS_DIR`. Our extractor now ignores
the mask subtree when discovering CT images, so this layout is safe.

Example using a prepared one-case folder:

```powershell
New-Item -ItemType Directory -Force outputs\submit_vlm_roi | Out-Null

docker container run --gpus '"device=0"' -m 32G --rm `
  --name ${env:IMAGE}_roi_smoke `
  -e MASKS_DIR=/workspace/inputs/fg_masks/adrenal_hyperplasia `
  -v "${PWD}\path\to\one_case_input_root:/workspace/inputs/" `
  -v "${PWD}\outputs\submit_vlm_roi:/workspace/outputs/" `
  ${env:IMAGE}:latest `
  /bin/bash -c "sh extract_feat_LP.sh"
```

The input root should look like:

```text
one_case_input_root/
  <case_id>.nii.gz
  fg_masks/
    adrenal_hyperplasia/
      <case_id>.nii.gz
```

## 5. Save And Compress The Docker Image

The reproducible builder already performs this section. For a manual build,
continue with the commands below.

Save the image:

```powershell
docker save -o ${env:IMAGE}.tar ${env:IMAGE}:latest
```

Compress to `.tar.gz`.

PowerShell-only gzip:

```powershell
$src = "${env:IMAGE}.tar"
$dst = "${env:IMAGE}.tar.gz"
$in = [System.IO.File]::OpenRead($src)
$out = [System.IO.File]::Create($dst)
$gz = New-Object System.IO.Compression.GZipStream($out, [System.IO.Compression.CompressionMode]::Compress)
$in.CopyTo($gz)
$gz.Close()
$out.Close()
$in.Close()
```

If `gzip` is available, this is simpler:

```powershell
gzip ${env:IMAGE}.tar
```

Confirm the archive exists:

```powershell
Get-ChildItem ${env:IMAGE}.tar.gz | Select-Object Name,Length
```

The challenge page states a 15 GB limit for Docker submissions. This VLM image
contains only code, minimal Python dependencies, and the 1.77 GB VLM checkpoint.

## 6. Validate The Archive Can Be Loaded

Before uploading, test the exact archive:

```powershell
docker image rm ${env:IMAGE}:latest
docker load -i ${env:IMAGE}.tar.gz
docker image ls ${env:IMAGE}
```

Run the same non-ROI smoke command again after `docker load`.

## 7. Optional: Local Task 1 Validation Metrics

This validates the features locally. It is not the final Docker submission.

The VLM embeddings in this workspace are complete for all formatted targets:

```powershell
C:\Users\yli2727\.conda\envs\flexict\python.exe downstream\cvpr26_3dctfm\run_task1_extract.py `
  --model flexict-vlm
```

Then run LP training/inference for a pilot target:

```powershell
C:\Users\yli2727\.conda\envs\flexict\python.exe downstream\cvpr26_3dctfm\run_task1_lp_eval.py `
  --embeds-root outputs\cvpr26_task1_flexictvlm `
  --targets covid
```

Run all local targets:

```powershell
C:\Users\yli2727\.conda\envs\flexict\python.exe downstream\cvpr26_3dctfm\run_task1_lp_eval.py `
  --embeds-root outputs\cvpr26_task1_flexictvlm
```

Local results are written under:

```text
outputs/cvpr26_task1_flexictvlm/<target>/results_noprune/
```

Key files:

- `val_metrics.csv`
- `val_per_sample_predictions.csv`

## 8. Upload Or Send The Submission

Use the submission method currently enabled for your Codabench access.

For Docker submissions, the competition page asks for:

- a downloadable link to `<teamname>_alldata_lp.tar.gz`
- a short video showing a successful sanity check

If the Codabench UI provides a direct upload slot, upload the same
`<teamname>_alldata_lp.tar.gz` file there. If the page still requests email
submission, send the archive link and sanity-check video to the organizer
address listed on the competition page.

As of 2026-07-26, the public page still exposes a Codabench validation phase,
but its written schedule lists validation as 2026-02-15 to 2026-05-10 and
testing as 2026-05-10 to 2026-05-15. The page also says submission confirmation
emails were sent on 2026-05-15. Confirm late-submission access with the
organizers before transferring the multi-gigabyte archive.

## 9. Final Checklist

- Image tag is `<teamname>_alldata_lp:latest`.
- Archive name is `<teamname>_alldata_lp.tar.gz`.
- Image loads with `docker load -i`.
- Non-ROI smoke produces one flat `.h5` in `/workspace/outputs`.
- ROI smoke works with `MASKS_DIR=/workspace/inputs/fg_masks/<target>`.
- Each `.h5` contains dataset `y_hat`.
- `y_hat` is `float32`, finite, and shape `(2048,)`.
- Docker command works with `--gpus "device=0"` and `-m 32G`.
- End-to-end container runtime is below 40 seconds per case.
- The archive is below the 15 GB limit.
