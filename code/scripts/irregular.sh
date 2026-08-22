#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
SCRIPT_DIR="${SCRIPT_PATH%/*}"
if [[ "$SCRIPT_DIR" == "$SCRIPT_PATH" ]]; then
  SCRIPT_DIR="."
fi
SCRIPT_DIR="$(cd "$SCRIPT_DIR" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-state360}"
ADJACENCY="${ADJACENCY:-state_adj}"
WINDOW="${WINDOW:-20}"
HORIZON="${HORIZON:-10}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
MISSING_RATE="${MISSING_RATE:-0.2}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
RESIDUAL_READOUT="${RESIDUAL_READOUT:-1}"
RATE_TAG="${MISSING_RATE#0.}"
if [[ ${#RATE_TAG} -eq 1 ]]; then
  RATE_TAG="${RATE_TAG}0"
fi

case "${RESIDUAL_READOUT,,}" in
  1|true|on|yes) READOUT_FLAG="--residual-readout" ;;
  0|false|off|no) READOUT_FLAG="--no-residual-readout" ;;
  *) echo "RESIDUAL_READOUT must be one of: 1, 0, true, false, on, off, yes, no" >&2; exit 2 ;;
esac
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/outputs/irregular/$DATASET/h$HORIZON/mr$RATE_TAG/seed$SEED}"

"$PYTHON_BIN" "$PROJECT_DIR/run_epidde.py" \
  --config "$PROJECT_DIR/configs/irregular.json" \
  --dataset "$DATASET" \
  --adj "$ADJACENCY" \
  --window "$WINDOW" \
  --horizon "$HORIZON" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --hidden-dim "$HIDDEN_DIM" \
  --missing-rate "$MISSING_RATE" \
  --seed "$SEED" \
  --device "$DEVICE" \
  "$READOUT_FLAG" \
  --output-dir "$OUTPUT_DIR"
