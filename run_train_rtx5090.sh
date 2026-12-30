#!/usr/bin/env bash
set -euo pipefail

# Single-command RTX 5090 (32 GB VRAM) training launcher for fear_mamba
# - Tees full stdout/stderr training logs to checkpoints/logs/train_<timestamp>.log
# - Logs metrics to Weights & Biases (default project: ecm_2027world)
# - Pushes every checkpoint + final training log to Hugging Face Hub (default: Gogul99/ecm_2027world, private)
#
# Usage:
#   bash run_train_rtx5090.sh
#   bash run_train_rtx5090.sh --data-dir /path/to/Roco_ChamberTask --max-steps 60000
#   bash run_train_rtx5090.sh --resume ./checkpoints/latest_resume.pt
#   HF_REPO_ID=Gogul99/ecm_2027world WANDB_PROJECT=ecm_2027world bash run_train_rtx5090.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# Paths & logging
SAVE_DIR="${SAVE_DIR:-$SCRIPT_DIR/checkpoints_v2}"
LOG_DIR="${LOG_DIR:-$SAVE_DIR/logs}"
mkdir -p "$SAVE_DIR" "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.log"

# Weights & Biases defaults
export WANDB_PROJECT="${WANDB_PROJECT:-ecm_2027world}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-fear_mamba_v2_${TIMESTAMP}}"
if [ -n "${WANDB_ENTITY:-}" ]; then
  export WANDB_ENTITY
fi

# Hugging Face Hub checkpoint push defaults (every checkpoint pushed live + full log at exit)
export HF_REPO_ID="${HF_REPO_ID:-Gogul99/ecm_2027world}"
export HF_SUBDIR="${HF_SUBDIR:-checkpoints_v2}"
export HF_PRIVATE="${HF_PRIVATE:-0}"
export HF_PUSH="${HF_PUSH:-1}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export PYTHONPATH="${PARENT_DIR}:${PYTHONPATH:-}"

if [ "${INSTALL_DEPS:-0}" = "1" ]; then
  echo "[run_train_rtx5090] Installing requirements..." | tee -a "$LOG_FILE"
  "$PYTHON_BIN" -m pip install --upgrade pip 2>&1 | tee -a "$LOG_FILE"
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt" 2>&1 | tee -a "$LOG_FILE"
fi

# Upload the full console log + CSV metrics to Hugging Face when training exits (even on early stop/error)
upload_final_logs() {
  local exit_code=$?
  if [ "$HF_PUSH" != "0" ] && [ -n "$HF_REPO_ID" ]; then
    echo "[run_train_rtx5090] Uploading final training log to Hugging Face ($HF_REPO_ID)..." | tee -a "$LOG_FILE"
    "$PYTHON_BIN" - "$HF_REPO_ID" "$HF_PRIVATE" "$LOG_FILE" "$SAVE_DIR/train_metrics.csv" "$HF_SUBDIR" <<'PYEOF' || true
import os, sys
from pathlib import Path

repo_id, private_flag, log_file, csv_file, hf_subdir = sys.argv[1:6]
private = private_flag.lower() not in ("0", "false", "no")
try:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token) if token else HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    for local_str, remote_path in [
        (log_file, f"logs/{Path(log_file).name}"),
        (csv_file, f"{hf_subdir}/train_metrics.csv"),
    ]:
        p = Path(local_str)
        if p.exists():
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {remote_path}",
            )
            print(f"[HF Upload] Pushed {p.name} -> {repo_id}/{remote_path}", flush=True)
except Exception as exc:
    print(f"[HF Upload WARNING] Final log upload skipped: {exc}", flush=True)
PYEOF
  fi
  exit "$exit_code"
}
trap upload_final_logs EXIT

{
  echo "============================================================"
  echo "[fear_mamba] Launching RTX 5090 Training (All 900 Episodes)"
  echo "  Timestamp:    $TIMESTAMP"
  echo "  Host / GPU:   $(hostname) / $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo 'N/A')"
  echo "  Python:       $PYTHON_BIN"
  echo "  Config:       $SCRIPT_DIR/config.yaml"
  echo "  Save dir:     $SAVE_DIR"
  echo "  Log file:     $LOG_FILE"
  echo "  W&B:          project=$WANDB_PROJECT mode=$WANDB_MODE run=$WANDB_RUN_NAME entity=${WANDB_ENTITY:-<default>}"
  echo "  HF Repo:      $HF_REPO_ID (push=$HF_PUSH private=$HF_PRIVATE, every checkpoint)"
  echo "  Extra args:   $*"
  echo "============================================================"
} | tee -a "$LOG_FILE"

cd "$SCRIPT_DIR"

EXTRA_FLAGS=(
  --config "$SCRIPT_DIR/config.yaml"
  --save-dir "$SAVE_DIR"
  --wandb-project "$WANDB_PROJECT"
  --wandb-mode "$WANDB_MODE"
  --wandb-run-name "$WANDB_RUN_NAME"
  --hf-repo-id "$HF_REPO_ID"
  --hf-subdir "$HF_SUBDIR"
)
if [ -n "${WANDB_ENTITY:-}" ]; then
  EXTRA_FLAGS+=(--wandb-entity "$WANDB_ENTITY")
fi
if [ "$HF_PRIVATE" = "0" ] || [ "$HF_PRIVATE" = "false" ]; then
  EXTRA_FLAGS+=(--no-hf-private)
else
  EXTRA_FLAGS+=(--hf-private)
fi
if [ "$HF_PUSH" = "0" ] || [ "$HF_PUSH" = "false" ]; then
  EXTRA_FLAGS+=(--disable-hf-push)
fi

"$PYTHON_BIN" -u -m fear_mamba.train_rtx5090 "${EXTRA_FLAGS[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
