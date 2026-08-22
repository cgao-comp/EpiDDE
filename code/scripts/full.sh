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
MODE="${MODE:-all}"
DEVICE="${DEVICE:-cuda}"
RESIDUAL_READOUT="${RESIDUAL_READOUT:-1}"
WINDOW="${WINDOW:-20}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
TAU_MAX="${TAU_MAX:-3}"
CROSS_REGION_WEIGHT="${CROSS_REGION_WEIGHT:-1.0}"
REGION_EMB_DIM="${REGION_EMB_DIM:-32}"
DELAY_EMB_DIM="${DELAY_EMB_DIM:-32}"
PRIOR_WEIGHT="${PRIOR_WEIGHT:-0.5}"
PRIOR_SIGMA="${PRIOR_SIGMA:-1.0}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"
HUBER_DELTA="${HUBER_DELTA:-1.0}"
NUM_WORKERS="${NUM_WORKERS:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/outputs/paper_reproduction}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
SEED_LIST="${SEED_LIST:-42 52 62 72 82}"
MISSING_RATE_LIST="${MISSING_RATE_LIST:-0.1 0.2 0.3 0.4 0.5}"
HORIZON_LIST="${HORIZON_LIST:-5 10 15}"

case "${RESIDUAL_READOUT,,}" in
  1|true|on|yes) READOUT_FLAG="--residual-readout"; READOUT_JSON="true" ;;
  0|false|off|no) READOUT_FLAG="--no-residual-readout"; READOUT_JSON="false" ;;
  *) echo "RESIDUAL_READOUT must be one of: 1, 0, true, false, on, off, yes, no" >&2; exit 2 ;;
esac

DATASETS=(
  "region785|region_adj|US-Regions"
  "state360|state_adj|US-States"
  "australia-covid|australia_adj|AU-COVID"
  "japan_covid|japan_adj|JP-COVID"
)
HORIZONS=($HORIZON_LIST)
# Intentional shell splitting: these lists contain whitespace-separated numeric values.
SEEDS=($SEED_LIST)
MISSING_RATES=($MISSING_RATE_LIST)

planned=0
completed=0
skipped=0

run_experiment() {
  local experiment="$1"
  local dataset="$2"
  local adjacency="$3"
  local label="$4"
  local horizon="$5"
  local seed="$6"
  local missing_rate="${7:-0.0}"
  local config
  local output_dir
  local rate_tag

  if [[ "$experiment" == "regular" ]]; then
    config="$PROJECT_DIR/configs/regular.json"
    output_dir="$OUTPUT_ROOT/regular/$dataset/h$horizon/seed$seed"
  else
    config="$PROJECT_DIR/configs/irregular.json"
    rate_tag="${missing_rate#0.}"
    if [[ ${#rate_tag} -eq 1 ]]; then
      rate_tag="${rate_tag}0"
    fi
    output_dir="$OUTPUT_ROOT/irregular/mr$rate_tag/$dataset/h$horizon/seed$seed"
  fi

  planned=$((planned + 1))
  if [[ -f "$output_dir/metrics.json" && "$FORCE" != "1" ]]; then
    if [[ -f "$output_dir/config.json" ]] && grep -Eq "\"residual_readout\"[[:space:]]*:[[:space:]]*$READOUT_JSON" "$output_dir/config.json"; then
      skipped=$((skipped + 1))
      echo "[skip] type=$experiment dataset=$label horizon=$horizon seed=$seed missing_rate=$missing_rate"
      return
    fi
    echo "[conflict] existing result uses a different residual-readout mode: $output_dir" >&2
    echo "Set FORCE=1 to replace it or choose another OUTPUT_ROOT." >&2
    exit 2
  fi

  command=(
    "$PYTHON_BIN" "$PROJECT_DIR/run_epidde.py"
    --config "$config"
    --dataset "$dataset"
    --adj "$adjacency"
    --window "$WINDOW"
    --horizon "$horizon"
    --epochs "$EPOCHS"
    --patience "$PATIENCE"
    --batch-size "$BATCH_SIZE"
    --hidden-dim "$HIDDEN_DIM"
    --tau-max "$TAU_MAX"
    --cross-region-weight "$CROSS_REGION_WEIGHT"
    --region-emb-dim "$REGION_EMB_DIM"
    --delay-emb-dim "$DELAY_EMB_DIM"
    --prior-weight "$PRIOR_WEIGHT"
    --prior-sigma "$PRIOR_SIGMA"
    --lr "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --huber-delta "$HUBER_DELTA"
    --num-workers "$NUM_WORKERS"
    --seed "$seed"
    --device "$DEVICE"
    "$READOUT_FLAG"
    --output-dir "$output_dir"
  )
  if [[ "$experiment" == "irregular" ]]; then
    command+=(--missing-rate "$missing_rate")
  fi

  echo "[run] type=$experiment dataset=$label horizon=$horizon seed=$seed missing_rate=$missing_rate"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    "${command[@]}"
  fi
  completed=$((completed + 1))
}

case "$MODE" in
  all|regular|irregular) ;;
  *)
    echo "MODE must be one of: all, regular, irregular" >&2
    exit 2
    ;;
esac

if [[ "$MODE" == "all" || "$MODE" == "regular" ]]; then
  for specification in "${DATASETS[@]}"; do
    dataset="${specification%%|*}"
    remainder="${specification#*|}"
    adjacency="${remainder%%|*}"
    label="${remainder#*|}"
    for horizon in "${HORIZONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        run_experiment regular "$dataset" "$adjacency" "$label" "$horizon" "$seed"
      done
    done
  done
fi

if [[ "$MODE" == "all" || "$MODE" == "irregular" ]]; then
  for missing_rate in "${MISSING_RATES[@]}"; do
    for specification in "${DATASETS[@]}"; do
      dataset="${specification%%|*}"
      remainder="${specification#*|}"
      adjacency="${remainder%%|*}"
      label="${remainder#*|}"
      for horizon in "${HORIZONS[@]}"; do
        for seed in "${SEEDS[@]}"; do
          run_experiment irregular "$dataset" "$adjacency" "$label" "$horizon" "$seed" "$missing_rate"
        done
      done
    done
  done
fi

echo "planned=$planned completed=$completed skipped=$skipped output_root=$OUTPUT_ROOT"
