# `fear_mamba` — DINOv3 `ViT-H+/16` + Hybrid Mamba-2/Attention + `BAGEL` + $\pi_{0.5}$ Flow Expert

Self-contained training (RTX 5090, 32 GB VRAM, all 900 HDF5 episodes) and Isaac Sim gRPC evaluation pipeline for the ECM 2027 Chamber Service task — **no stage classifier**, **no spatial pooling**, and **zero custom CUDA kernel builds**.

## Architecture

| Component | Model / Implementation | Trainable? |
|---|---|---|
| **Vision Backbone (No Pooling)** | `facebook/dinov3-vith16plus-pretrain-lvd1689m` (~840M, `1280-d`, `3 x 196 = 588` unpooled tokens) | Frozen (`bfloat16`) |
| **High-Level Policy** | **Hybrid Mamba-2 (SSD) + Native PyTorch SDPA** (`6` pure-PyTorch Mamba-2 SSD layers `d_state=64` + `2` SDPA FlashAttention layers at indices 3 & 7, `d_model=1024`) | **Trained from scratch** (`bfloat16`) |
| **World Model** | `ByteDance-Seed/BAGEL-7B-MoT` (4-bit NF4 + LoRA `r=16`, conditioned on fixed Chamber Service task prompt) | **LoRA fine-tuned** |
| **Flow-Matching Action Expert** | Pretrained `lerobot/pi05_base` Gemma Action Expert (`18` layers, `chunk_size=16`, `action_dim=20`, `10`-step Euler ODE) | **Fine-tuned** (`bfloat16`) |

- **No custom CUDA extensions (`mamba-ssm` / `causal-conv1d` / `flash-attn`):** Pure-PyTorch chunked Tensor-Core Mamba-2 SSD + native PyTorch SDPA guarantees identical checkpoints across **RTX 5090 (Blackwell `sm_120`)** and **RTX 3060 (Ampere `sm_86`)**.
- **No ACT temporal ensembling & no sticky gripper handler:** Inference uses standard $\pi_0/\pi_{0.5}$ receding-horizon action-chunk execution (`execute_steps=8` out of `chunk_size=16`).

---

## Setup on RTX 5090 (32 GB)

```bash
git clone https://github.com/Srikaanth-300/fear_mamba.git
cd fear_mamba
pip install -r requirements.txt

# Authenticate with Hugging Face (required for DINOv3 ViT-H+/16 and lerobot/pi05_base)
huggingface-cli login

# Optional: Weights & Biases login
wandb login
```

---

## Training (All 900 Episodes)

```bash
bash run_train_rtx5090.sh --data-dir /path/to/Roco_ChamberTask
```

Resume from a crash/stop:
```bash
bash run_train_rtx5090.sh --data-dir /path/to/Roco_ChamberTask --resume ./checkpoints/latest_resume.pt
```

### Checkpointing, Logging, W&B & Hugging Face Hub Push
All inference checkpoints save **only trainable weights + EMA (`decay=0.999`) + normalization stats + config** (~1.1 GB each, never frozen DINOv3 or frozen 4-bit BAGEL base weights) using atomic writes:
- `checkpoints/best_val.pt` — lowest EMA validation flow-matching loss
- `checkpoints/latest_resume.pt` — overwritten every `2,500` steps with full optimizer/scheduler state for crash recovery
- `checkpoints/step_015000.pt`, `step_030000.pt`, `step_045000.pt`, `final.pt` — permanent milestone snapshots every `15,000` steps
- `checkpoints/train_metrics.csv` & `checkpoints/logs/train_<timestamp>.log` — CSV metrics + full stdout/stderr training log
- **W&B:** logs train/val losses, LR, VRAM, and step time to project `ecm_2027world` (override with `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_RUN_NAME`, `WANDB_MODE`).
- **Hugging Face Hub:** pushes **every checkpoint** (`best_val.pt`, `latest_resume.pt`, `step_*.pt`, `final.pt`/`early_stop_final.pt`, `norm_stats_900ep.pt`, `config.yaml`, `train_metrics.csv`, and the final `logs/train_<timestamp>.log`) automatically to private repo `Gogul99/ecm_2027world` (override with `HF_REPO_ID`, `HF_PRIVATE=0|1`, `HF_PUSH=0|1`).
- **Early stopping:** after `15,000` steps, stops cleanly (`early_stop_final.pt`) if EMA `val_loss` fails to improve by `>= 1e-4` for `4` consecutive evaluations (`10,000` steps).

---

## Isaac Sim gRPC Evaluation

```bash
python -m fear_mamba.run_grpc_eval \
  --endpoint 127.0.0.1:50000 \
  --checkpoint ./checkpoints/best_val.pt \
  --episodes 1 \
  --max-steps 10000 \
  --execute-steps 8 \
  --num-flow-steps 10 \
  --out-dir ./eval_grpc_logs
```

*(Loads **EMA weights** by default; pass `--no-ema` to evaluate raw weights.)*

---

## Smoke Test

```bash
python tests/test_smoke.py
```
