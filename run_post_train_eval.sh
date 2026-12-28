#!/usr/bin/env bash
set -euo pipefail

# Post-training headless Isaac Sim evaluation launcher for fear_mamba:
# 1. Starts headless robofinals Isaac Sim Docker container (IPC on 127.0.0.1:50000)
# 2. Runs FearMambaIsaacSimPolicy closed-loop eval, records H.264 MP4 video
# 3. Waits for official simulator-side chamber_service_metrics.json
# 4. Uploads MP4 video(s), metrics JSON, and eval log to Hugging Face Hub (Gogul99/ecm_2027world)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/zozo/miniconda3/envs/lerobot/bin/python}"
DOCKER_IMAGE="${DOCKER_IMAGE:-robofinals:ecm2027-chamber-service-1fd0e3ea9}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/eval_results}"
HF_REPO_ID="${HF_REPO_ID:-Gogul99/ecm_2027world}"
MAX_STEPS="${MAX_STEPS:-5000}"
EXECUTE_STEPS="${EXECUTE_STEPS:-8}"
NUM_FLOW_STEPS="${NUM_FLOW_STEPS:-10}"
SEED="${SEED:-42}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/eval_${TIMESTAMP}.log"

export PYTHONPATH="${PARENT_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

CONTAINER_NAME=""
cleanup() {
  if [ -n "$CONTAINER_NAME" ]; then
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

run_one_eval() {
  local ckpt_path="$1"
  local label="$2"
  local metrics_file="chamber_service_metrics_${label}_${TIMESTAMP}.json"
  local host_metrics="$OUT_DIR/$metrics_file"
  CONTAINER_NAME="fear_mamba_isaac_eval_${label}_${TIMESTAMP}"

  echo "============================================================" | tee -a "$LOG_FILE"
  echo "[post_train_eval] Evaluating checkpoint: $ckpt_path (label=$label)" | tee -a "$LOG_FILE"
  echo "  Docker image: $DOCKER_IMAGE" | tee -a "$LOG_FILE"
  echo "  Max steps:    $MAX_STEPS (execute_steps=$EXECUTE_STEPS, flow_steps=$NUM_FLOW_STEPS, seed=$SEED)" | tee -a "$LOG_FILE"
  echo "  Out dir:      $OUT_DIR" | tee -a "$LOG_FILE"
  echo "  HF Repo:      $HF_REPO_ID" | tee -a "$LOG_FILE"
  echo "============================================================" | tee -a "$LOG_FILE"

  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

  # Start official headless Isaac Sim IPC server (--headless --livestream 2 keeps headless=True + --no-window)
  docker run -d --rm \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --network host \
    -v /ocean/ecm2027_docker/ov_cache:/root/.cache/ov \
    -v /ocean/ecm2027_docker/nv_cache:/root/.nv \
    -v /ocean/ecm2027_docker/kit_cache:/root/.cache/Kit \
    -v "$OUT_DIR":/eval_out \
    "$DOCKER_IMAGE" \
    -c "bash /workspace/robofinals/scripts/run_eval_env.sh --headless --livestream 2 --eval_metrics_path=/eval_out/${metrics_file}" \
    >> "$LOG_FILE" 2>&1

  # Run FearMamba closed-loop policy client (connects to IPC 127.0.0.1:50000, records H.264 MP4, pushes video+summary to HF)
  set +e
  "$PYTHON_BIN" -u -m fear_mamba.run_headless_ipc_eval \
    --checkpoint "$ckpt_path" \
    --label "$label" \
    --max-steps "$MAX_STEPS" \
    --execute-steps "$EXECUTE_STEPS" \
    --num-flow-steps "$NUM_FLOW_STEPS" \
    --seed "$SEED" \
    --out-dir "$OUT_DIR" \
    --hf-repo-id "$HF_REPO_ID" 2>&1 | tee -a "$LOG_FILE"
  local eval_rc=$?
  set -e

  # Give Isaac Sim a moment to finish writing simulator-side metrics JSON after env.close()
  for _ in $(seq 1 30); do
    if [ -f "$host_metrics" ]; then
      break
    fi
    sleep 1
  done

  docker logs "$CONTAINER_NAME" 2>&1 | tail -n 40 >> "$LOG_FILE" || true
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  CONTAINER_NAME=""

  # Push simulator-side metrics JSON + eval log to HF
  "$PYTHON_BIN" - "$HF_REPO_ID" "$host_metrics" "$LOG_FILE" <<'PYEOF' || true
import os, sys
from pathlib import Path
from huggingface_hub import HfApi

repo_id, metrics_path, log_path = sys.argv[1:4]
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
api = HfApi(token=token) if token else HfApi()
for p_str, remote_dir in [(metrics_path, "eval"), (log_path, "eval")]:
    p = Path(p_str)
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"{remote_dir}/{p.name}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {remote_dir}/{p.name}",
        )
        print(f"[HF Upload] Pushed {p.name} -> {repo_id}/{remote_dir}/{p.name}", flush=True)
PYEOF

  if [ "$eval_rc" -ne 0 ]; then
    echo "[post_train_eval] ERROR: Evaluation for $label exited with code $eval_rc" | tee -a "$LOG_FILE"
    return "$eval_rc"
  fi
}

# Evaluate best_val.pt and final.pt (when present)
CKPT_DIR="$SCRIPT_DIR/checkpoints"
if [ "$#" -gt 0 ]; then
  for ckpt in "$@"; do
    run_one_eval "$ckpt" "$(basename "$ckpt" .pt)"
  done
else
  if [ -f "$CKPT_DIR/best_val.pt" ]; then
    run_one_eval "$CKPT_DIR/best_val.pt" "best_val"
  fi
  if [ -f "$CKPT_DIR/final.pt" ]; then
    run_one_eval "$CKPT_DIR/final.pt" "final_60k"
  elif [ -f "$CKPT_DIR/early_stop_final.pt" ]; then
    run_one_eval "$CKPT_DIR/early_stop_final.pt" "early_stop_final"
  fi
fi

echo "[post_train_eval] All headless evaluations completed and uploaded to https://huggingface.co/$HF_REPO_ID" | tee -a "$LOG_FILE"
