#!/bin/sh
set -eu

# The organizer invokes this file with `sh extract_feat_LP.sh`, so keep the
# entrypoint POSIX-compatible rather than relying on the shebang selecting Bash.
SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)

INPUT_DIR="${INPUT_DIR:-/workspace/inputs}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs}"
TARGET_SPACING="${TARGET_SPACING:-2,2,2}"
MAX_SHAPE="${MAX_SHAPE:-96,192,192}"
DEVICE="${DEVICE:-auto}"
BATCH_SIZE="${BATCH_SIZE:-}"
OUTPUT_DIM="${OUTPUT_DIM:-2048}"
MODEL="${MODEL:-flexict3d}"
OUTPUT_LAYOUT="${OUTPUT_LAYOUT:-embeddings}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
NUM_SLICES="${NUM_SLICES:-0}"
ROI_CROP_MIN_SIZE="${ROI_CROP_MIN_SIZE:-128}"
# GRAD-CAM: the linear probe to explain, and the layers (default block15)
PROBE="${PROBE:?set PROBE to the linear-probe checkpoint (.pth)}"
LAYERS="${LAYERS:-block15}"

case "${MODEL}" in
  flexict2d)
    SCRIPT="${SCRIPT_DIR}/extract_features_lp_2d.py"
    DEFAULT_BATCH_SIZE=16
    ;;
  flexict3d|flexict-vlm)
    SCRIPT="${SCRIPT_DIR}/gradcam_LP.py"  # GRAD-CAM
    DEFAULT_BATCH_SIZE=1
    ;;
  *)
    echo "Unknown MODEL=${MODEL}. Expected flexict3d, flexict-vlm, or flexict2d." >&2
    exit 2
    ;;
esac

BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}"

set -- \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --target-spacing "${TARGET_SPACING}" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}" \
  --output-dim "${OUTPUT_DIM}" \
  --output-layout "${OUTPUT_LAYOUT}" \
  --probe "${PROBE}" \
  --layers "${LAYERS}"

if [ "${MODEL}" = "flexict2d" ]; then
  set -- "$@" \
    --image-size "${IMAGE_SIZE}" \
    --num-slices "${NUM_SLICES}" \
    --roi-crop-min-size "${ROI_CROP_MIN_SIZE}"
else
  set -- "$@" \
    --max-shape "${MAX_SHAPE}" \
    --model "${MODEL}"
fi

if [ -n "${CHECKPOINT:-}" ]; then
  set -- "$@" --checkpoint "${CHECKPOINT}"
fi

if [ -n "${MASKS_DIR:-}" ]; then
  set -- "$@" --masks-dir "${MASKS_DIR}"
fi

case "${AMP:-auto}" in
  1|true|TRUE|yes|YES|on|ON)
    set -- "$@" --amp
    ;;
  0|false|FALSE|no|NO|off|OFF)
    set -- "$@" --no-amp
    ;;
esac

exec python "${SCRIPT}" "$@"
