# CVPR26 3D-CTFM Codabench Feature Extraction

This directory adapts the existing `flexi_ct` package to the Codabench Task 1
linear-probing feature format. It imports the model classes from the repository
package and does not fork the model code. Supported feature sources are
`flexict3d`, `flexict-vlm`, and `flexict2d`.

Output format:

```text
$OUTPUT_DIR/
  embeddings/
    <case_id>.h5
```

Each HDF5 file contains dataset `y_hat` as `float32`. The model-native feature
is `concat(cls_token, mean(patch_tokens))`. In this checkout, the FlexiCT
backbones emit 864-D tokens, so the native concat is 1728-D. The wrapper pads
to 2048-D by default to match the challenge plan; pass `--output-dim 0` for
native size.

For `flexict2d`, each CT is reoriented/resampled to LPS, clipped to
`[-1000, 1000]`, z-score normalized per volume, then processed as 512x512 axial
slices. Feature composition follows Curia's ROI strategy: non-ROI embeddings
average the CLS token across slices; ROI embeddings use masked slices,
center-crop around the mask, resize to 512, pool patch tokens under the resized
mask (CLS is not used), then average across slices. The model-native per-slice
feature is therefore 864-D in both modes (right-padded to `--output-dim`).

## Local Run

Install the project requirements plus `h5py`, then run from the repository root:

```bash
python -m pip install -r requirements.txt h5py
export FLEXICT_3D_CHECKPOINT=/path/to/ct_3d_teacher.pth

python downstream/cvpr26_3dctfm/extract_features_lp.py \
  --input-dir /path/to/nifti_cases \
  --output-dir /path/to/codabench_outputs \
  --target-spacing 2,2,2 \
  --max-shape 96,192,192 \
  --device cuda \
  --amp
```

Run the 2D backbone at 512 resolution:

```bash
python downstream/cvpr26_3dctfm/extract_features_lp_2d.py \
  --input-dir /path/to/nifti_cases \
  --output-dir /path/to/codabench_outputs_2d \
  --checkpoint /path/to/2D_final_model.pth \
  --target-spacing 2,2,2 \
  --image-size 512 \
  --batch-size 16 \
  --device cuda \
  --amp
```

For quick experiments, add `--num-slices 32` to uniformly subsample after ROI
slice filtering. Use `--num-slices 0` for all slices, matching the Curia Docker
pipeline.

Optional ROI masks can be supplied with matching case ids:

```bash
python downstream/cvpr26_3dctfm/extract_features_lp.py \
  --input-dir /path/to/nifti_cases \
  --masks-dir /path/to/roi_masks \
  --output-dir /path/to/codabench_outputs \
  --checkpoint /path/to/ct_3d_teacher.pth
```

`--target-spacing` is in SimpleITK XYZ order. `--max-shape` is in array ZYX
order before patch padding; use `--max-shape none` to disable the crop cap.
When a mask is present and a crop is needed, the crop is centered on the ROI.

## Codabench Entrypoint

The shell entrypoint reads these paths and options:

```bash
INPUT_DIR=/workspace/inputs
OUTPUT_DIR=/workspace/outputs
MODEL=flexict3d                       # flexict3d, flexict-vlm, or flexict2d
FLEXICT_3D_CHECKPOINT=/workspace/checkpoints/ct_3d_teacher.pth
MASKS_DIR=/workspace/masks          # optional
TARGET_SPACING=2,2,2                # optional
MAX_SHAPE=96,192,192                # optional
DEVICE=auto                         # optional
AMP=auto                            # optional: auto, 1, or 0
OUTPUT_DIM=2048                     # optional
OUTPUT_LAYOUT=embeddings            # optional: embeddings or flat
IMAGE_SIZE=512                      # flexict2d only
NUM_SLICES=0                        # flexict2d only, 0 = all
ROI_CROP_MIN_SIZE=128               # flexict2d only

bash downstream/cvpr26_3dctfm/extract_feat_LP.sh
```

## Docker

Build from the repository root:

```bash
docker build -f downstream/cvpr26_3dctfm/Dockerfile -t flexict-cvpr26-3dctfm .
```

For a Task 1 All Data Track submission using FlexiCT 3D VLM, use the
submission-specific Dockerfile and guide:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File `
  downstream\cvpr26_3dctfm\build_task1_submission.ps1 `
  -TeamSlug teamname
```

This builds `teamname_alldata_lp:latest`, runs the organizer's exact command on
one CT, validates the flat HDF5 output, and creates
`outputs/docker_submission/teamname_alldata_lp.tar.gz`. See
`downstream/cvpr26_3dctfm/TASK1_FLEXICT_VLM_SUBMISSION.md`.

Run without masks:

```bash
docker run --rm --gpus all \
  -v /path/to/nifti_cases:/workspace/inputs:ro \
  -v /path/to/outputs:/workspace/outputs \
  -v /path/to/ct_3d_teacher.pth:/workspace/checkpoints/ct_3d_teacher.pth:ro \
  -e FLEXICT_3D_CHECKPOINT=/workspace/checkpoints/ct_3d_teacher.pth \
  flexict-cvpr26-3dctfm
```

Run with ROI masks:

```bash
docker run --rm --gpus all \
  -v /path/to/nifti_cases:/workspace/inputs:ro \
  -v /path/to/roi_masks:/workspace/masks:ro \
  -v /path/to/outputs:/workspace/outputs \
  -v /path/to/ct_3d_teacher.pth:/workspace/checkpoints/ct_3d_teacher.pth:ro \
  -e FLEXICT_3D_CHECKPOINT=/workspace/checkpoints/ct_3d_teacher.pth \
  -e MASKS_DIR=/workspace/masks \
  flexict-cvpr26-3dctfm
```

## Smoke Check

After a run, verify one output file:

```bash
python -c "import h5py, numpy as np; f=h5py.File('/path/to/outputs/embeddings/pancreas_083.h5'); y=f['y_hat'][:]; print(y.shape, y.dtype, np.isfinite(y).all())"
```

Expected default shape is `(2048,)`.
