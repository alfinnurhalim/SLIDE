#!/usr/bin/env bash
# Downstream detection on RTTS (Table 8): dehaze RTTS, then run YOLOv8-S/M/L on the
# original and dehazed images and summarize the difference.
#
#   bash experiments/rtts_yolov8/run_rtts_yolov8.sh CONFIG CHECKPOINT
#
# Environment overrides: RTTS_ROOT, DEHAZED_ROOT, RESULT_ROOT, SPLIT, IMG_SIZE, DEVICE,
# YOLO_MODELS, LIMIT, FORCE_DEHAZE=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/tmp/Ultralytics}"

CONFIG="${1:?Usage: bash experiments/rtts_yolov8/run_rtts_yolov8.sh CONFIG CHECKPOINT}"
CHECKPOINT="${2:?Usage: bash experiments/rtts_yolov8/run_rtts_yolov8.sh CONFIG CHECKPOINT}"

RTTS_ROOT="${RTTS_ROOT:-./data/RTTS}"
DEHAZED_ROOT="${DEHAZED_ROOT:-./output/rtts_dehazed}"
RESULT_ROOT="${RESULT_ROOT:-./output/rtts_yolov8}"
SPLIT="${SPLIT:-test}"
IMG_SIZE="${IMG_SIZE:-256}"
DEVICE="${DEVICE:-0}"
YOLO_MODELS="${YOLO_MODELS:-yolov8s.pt yolov8m.pt yolov8l.pt}"
LIMIT="${LIMIT:-}"

EXTRA_ARGS=()
[[ -n "$LIMIT" ]] && EXTRA_ARGS+=(--limit "$LIMIT")
FORCE_ARGS=()
[[ "${FORCE_DEHAZE:-0}" == "1" ]] && FORCE_ARGS+=(--force)

echo "=== Step 1: dehaze RTTS ($SPLIT) ==="
python experiments/rtts_yolov8/dehaze_rtts.py \
  --config "$CONFIG" --checkpoint "$CHECKPOINT" \
  --rtts-root "$RTTS_ROOT" --split "$SPLIT" --output-root "$DEHAZED_ROOT" \
  "${EXTRA_ARGS[@]}" "${FORCE_ARGS[@]}"

echo "=== Step 2: YOLOv8 on original vs dehazed ==="
for MODEL in $YOLO_MODELS; do
  NAME="$(basename "${MODEL%.pt}")"
  for VARIANT in original dehazed; do
    if [[ "$VARIANT" == "original" ]]; then IMAGES="$RTTS_ROOT/JPEGImages"; else IMAGES="$DEHAZED_ROOT/JPEGImages"; fi
    echo "--- $NAME / $VARIANT ---"
    python experiments/rtts_yolov8/eval_yolov8_rtts.py \
      --rtts-root "$RTTS_ROOT" --images-root "$IMAGES" --split "$SPLIT" \
      --model "$MODEL" --imgsz "$IMG_SIZE" --device "$DEVICE" \
      --output-dir "$RESULT_ROOT/$NAME/$VARIANT" "${EXTRA_ARGS[@]}"
  done
done

echo "=== Step 3: summary ==="
python experiments/rtts_yolov8/summarize_yolo_comparison.py \
  --results-root "$RESULT_ROOT" --output-dir "$RESULT_ROOT/summary" \
  --title "RTTS YOLOv8 Downstream Evaluation"

echo "Done. Results in $RESULT_ROOT"
