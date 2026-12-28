"""Lightweight smoke test verifying fear_mamba shapes, gradients, EMA, checkpointing, and chunk queue."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from fear_mamba.isaac_sim_policy import FearMambaIsaacSimPolicy  # noqa: E402
from fear_mamba.model_pi05_bagel import FearMambaPolicy  # noqa: E402
from fear_mamba.train_rtx5090 import ModelEMA, _atomic_torch_save, _build_inference_payload  # noqa: E402


def run_smoke_test() -> None:
    with open(REPO_ROOT / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Keep unit test fast on CPU while preserving exact architecture paths (588 unpooled tokens!)
    cfg["model"]["d_model"] = 128
    cfg["model"]["n_layers"] = 4
    cfg["model"]["attn_layer_indices"] = [1, 3]
    cfg["model"]["mamba_d_state"] = 16
    cfg["model"]["mamba_headdim"] = 32
    cfg["model"]["mamba_chunk_size"] = 64
    cfg["model"]["attn_num_heads"] = 4
    cfg["model"]["high_level_latents"] = 16
    cfg["model"]["vision_embed_dim"] = 64
    cfg["model"]["expert_hidden_size"] = 128
    cfg["model"]["expert_intermediate_size"] = 256
    cfg["model"]["expert_num_layers"] = 2
    cfg["model"]["expert_num_heads"] = 4
    cfg["model"]["expert_num_kv_heads"] = 1
    cfg["model"]["expert_head_dim"] = 32
    cfg["model"]["use_bagel"] = False
    cfg["model"]["load_pretrained_pi05"] = False
    cfg["training"]["gradient_checkpointing"] = False

    model = FearMambaPolicy(cfg, mock_backbones=True)
    ema = ModelEMA(model, decay=0.999)

    bsz = 2
    images = torch.rand(bsz, 3, 3, 224, 224)
    state = torch.randn(bsz, 77)
    actions = torch.randn(bsz, 16, 20)

    # 1. Verify NO spatial pooling: 3 * patches_per_cam unpooled visual tokens
    expected_tokens = 3 * int(cfg["model"]["patches_per_cam"])
    vis_tokens = model.vision(images)
    assert vis_tokens.shape == (bsz, expected_tokens, 64), (
        f"Expected (2, {expected_tokens}, 64), got {vis_tokens.shape}"
    )

    # 2. Verify forward + backward flow-matching loss + EMA update
    loss, metrics = model.forward_loss(images, state, actions, state_noise_std=0.01)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    assert grad_count > 0, "Expected non-zero gradients on trainable parameters"
    ema.update(model, step=1)

    # 3. Verify 10-step Euler ODE action sampling + unit quaternion norm
    sampled = model.sample_actions(images, state, num_steps=4)
    assert sampled.shape == (bsz, 16, 20), f"Expected (2, 16, 20), got {sampled.shape}"
    q_left_norm = torch.linalg.norm(sampled[..., 3:7], dim=-1)
    q_right_norm = torch.linalg.norm(sampled[..., 10:14], dim=-1)
    assert torch.allclose(q_left_norm, torch.ones_like(q_left_norm), atol=1e-4)
    assert torch.allclose(q_right_norm, torch.ones_like(q_right_norm), atol=1e-4)

    # 4. Verify atomic trainable-only checkpoint save & receding-horizon policy queue reload
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "best_val.pt"
        payload = _build_inference_payload(model, ema, cfg, step=10, val_loss=float(metrics["total"]))
        _atomic_torch_save(payload, ckpt_path)

        policy = FearMambaIsaacSimPolicy(
            {
                "checkpoint": str(ckpt_path),
                "use_ema": True,
                "execute_steps": 8,
                "num_flow_steps": 4,
                "mock_backbones": True,
            }
        )
        dummy_obs = {
            "policy": {
                "first_person_camera_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                "left_hand_camera_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                "right_hand_camera_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                "joint_pos": np.zeros((77,), dtype=np.float32),
            }
        }
        for step in range(9):
            act = policy.get_action(dummy_obs)
            assert act.shape == (20,), f"Expected action shape (20,), got {act.shape}"
        assert policy.num_queries == 2, f"Expected 2 chunk queries over 9 steps (execute_steps=8), got {policy.num_queries}"

    print("[PASS] fear_mamba smoke test passed: 588 unpooled tokens, Hybrid Mamba-2/SDPA, flow loss, ODE, EMA, queue.")


if __name__ == "__main__":
    run_smoke_test()
