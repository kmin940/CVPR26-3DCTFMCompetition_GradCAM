#!/bin/sh
# POSIX-compatible: the competition runner invokes this with `sh`, not bash.
set -e

# Default paths for Docker environment
INPUT_DIR="${INPUT_DIR:-/workspace/inputs}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs}"
MASKS_DIR="${MASKS_DIR:-}"
NUM_CLASSES="${NUM_CLASSES:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MODEL_PATH="${MODEL_PATH:-/opt/app/model}"
DISEASE="${DISEASE:-}"
RECIPE_OVERRIDE="${RECIPE_OVERRIDE:-}"
SLOT_OVERRIDE="${SLOT_OVERRIDE:-}"
BBOX_PADDING_OVERRIDE="${BBOX_PADDING_OVERRIDE:-}"
# GRAD-CAM: the linear probe to explain, and the layers (default s0.final)
PROBE="${PROBE:?set PROBE to the linear-probe checkpoint (.pth)}"
LAYERS="${LAYERS:-s0.final}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CMD="python3 \"$SCRIPT_DIR/gradcam_LP.py\" -i \"$INPUT_DIR\" -o \"$OUTPUT_DIR\" --model_path \"$MODEL_PATH\""
CMD="$CMD --probe \"$PROBE\" --layers \"$LAYERS\""  # GRAD-CAM

if [ -n "$MASKS_DIR" ]; then
    CMD="$CMD --masks_path \"$MASKS_DIR\""
fi
if [ -n "$NUM_CLASSES" ]; then
    CMD="$CMD --num_classes $NUM_CLASSES"
fi
if [ -n "$BATCH_SIZE" ]; then
    CMD="$CMD --batch_size $BATCH_SIZE"
fi
if [ -n "$DISEASE" ]; then
    CMD="$CMD --disease \"$DISEASE\""
fi
if [ -n "$RECIPE_OVERRIDE" ]; then
    CMD="$CMD --recipe_override \"$RECIPE_OVERRIDE\""
fi
if [ -n "$SLOT_OVERRIDE" ]; then
    CMD="$CMD --slot_override $SLOT_OVERRIDE"
fi
if [ -n "$BBOX_PADDING_OVERRIDE" ]; then
    CMD="$CMD --bbox_padding_override $BBOX_PADDING_OVERRIDE"
fi

echo "Running: $CMD"
eval $CMD
