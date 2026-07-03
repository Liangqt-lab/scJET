#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${SCJET_CONFIG:-configs/pbmc68k.yaml}"
MODE="${1:---demo}"

cd "$ROOT_DIR"

if [[ "$MODE" != "--demo" && "$MODE" != "--full" ]]; then
  echo "usage: ./run_all.sh [--demo|--full]" >&2
  exit 2
fi

DEMO_FLAG=()
if [[ "$MODE" == "--demo" ]]; then
  DEMO_FLAG=(--demo)
fi

echo "[1/5] preprocess"
python3 preprocess.py --config "$CONFIG" "${DEMO_FLAG[@]}"

echo "[2/5] train"
python3 train.py --config "$CONFIG" --small "${DEMO_FLAG[@]}"

echo "[3/5] sample"
python3 sample.py \
  --checkpoint reproducible_outputs/checkpoints/scjet_demo_checkpoint.json \
  --output reproducible_outputs/samples/generated_samples.json \
  --mode unconditional \
  --num-samples 96

echo "[4/5] evaluate"
python3 evaluate.py \
  --real reproducible_outputs/data/preprocessed.json \
  --generated reproducible_outputs/samples/generated_samples.json \
  --output-dir reproducible_outputs/evaluation

echo "[5/5] generate figures"
bash make_all_figures.sh

echo "run_all complete"
