# ECM2027 Chamber Service Policy Submission — `fear_mamba` (step 42,500)

## Checkpoint
- **File:** `checkpoints/best_val.pt` (`step=42500`, `val_loss=0.0536`, EMA weights)
- **Source:** `Gogul99/ecm_2027world/checkpoints/best_val.pt`

## Hardware Requirements (for ECM2027 Evaluator)
- **Platform:** Linux `amd64` (x86_64)
- **CPU:** 8+ cores
- **RAM:** 16+ GB host memory
- **GPU:** 1× NVIDIA CUDA GPU (Ampere/Ada/Hopper, Compute Capability ≥ 8.0)
- **GPU VRAM:** ≥ 12 GB (peak inference usage: **8.0 GB VRAM** on RTX 3080 Ti with 4-bit BAGEL-7B + BF16)

## Build & Export Docker Image

```bash
# 1. Place checkpoints/best_val.pt inside submission/checkpoints/best_val.pt
mkdir -p submission/checkpoints
cp checkpoints/best_val.pt submission/checkpoints/best_val.pt

# 2. Build the Linux amd64 policy image (zero video/mp4/eval code included)
cd submission
docker build --platform linux/amd64 -t ecm27-fear-mamba:latest .

# 3. Export archive for delivery (or push to a container registry)
docker save -o ecm27-fear-mamba.tar ecm27-fear-mamba:latest
```

## Runtime Interface
- Entrypoint: `python -u /app/policy_entrypoint.py` (requires **no** CLI arguments)
- Connects to `ECM27_EVAL_ENDPOINT` (`host:port`) via `ecm27.policy.v1.Policy` gRPC
- Supports batched multi-environment evaluation (`N` environments) with per-environment reset on `terminated`/`truncated`
- Outputs validated 20-D legacy float32 actions
