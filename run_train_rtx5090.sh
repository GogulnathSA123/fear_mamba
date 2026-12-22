#!/usr/bin/env bash
set -euo pipefail

# Single-command RTX 5090 (32 GB VRAM) training launcher for fear_mamba
# Usage:
#   bash run_train_rtx5090.sh
#   bash run_train_rtx5090.sh --data-dir /path/to/Roco_ChamberTask --max-steps 60000
#   bash run_train_rtx5090.sh --resume ./checkpoints/latest_resume.pt

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONPATH="${PARENT_DIR}:${PYTHONPATH:-}"

if [ "${INSTALL_DEPS:-0}" = "1" ]; then
  echo "[run_train_rtx5090] Installing requirements..."
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

echo "============================================================"
echo "[fear_mamba] Launching RTX 5090 Training (All 900 Episodes)"
echo "  Python: $PYTHON_BIN"
echo "  Config: $SCRIPT_DIR/config.yaml"
echo "  Extra args: $*"
echo "============================================================"

cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" -m fear_mamba.train_rtx5090 --config "$SCRIPT_DIR/config.yaml" "$@"
