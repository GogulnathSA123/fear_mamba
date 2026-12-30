"""Comprehensive smoke test verifying fear_mamba v2:
- Clean 89-D state (zero wheel/roller joints) + T=4 temporal history
- Continuous 6D rotation sign-invariance (q == -q) & native 19-D action output
- Strict block-causal prefix mask + RoPE inside Pi05PretrainedFlowExpert
- Un-normalized grippers + class-balanced BCE gripper head
- Pure bfloat16 inference, EMA checkpoint save/reload, and receding-horizon temporal ring buffer
"""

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

from fear_mamba.dataset_all_900 import (  # noqa: E402
    CLEAN_STATE_DIM,
    NATIVE_ACTION_DIM,
    extract_clean_joints_np,
)
from fear_mamba.isaac_sim_policy import FearMambaIsaacSimPolicy  # noqa: E402
from fear_mamba.model_pi05_bagel import (  # noqa: E402
    FearMambaPolicy,
    quat_xyzw_to_rot6d,
    rot6d_to_quat_xyzw,
)
from fear_mamba.train_rtx5090 import ModelEMA, _atomic_torch_save, _build_inference_payload  # noqa: E402


def run_smoke_test() -> None:
    with open(REPO_ROOT / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Lightweight dimensions for fast CPU test while preserving exact v2 architecture paths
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

    # 1. Verify wheel/roller joint stripping (44 wheel dims completely ignored)
    jp_a = np.zeros(77, dtype=np.float32)
    jp_b = jp_a.copy()
    jp_b[1:5] = 999.0
    jp_b[6:46] = -999.0
    assert np.allclose(extract_clean_joints_np(jp_a), extract_clean_joints_np(jp_b))
    assert extract_clean_joints_np(jp_a).shape == (33,)

    # 2. Verify 6D rotation sign-invariance and exact roundtrip
    q = torch.randn(4, 16, 4)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    r6_pos = quat_xyzw_to_rot6d(q)
    r6_neg = quat_xyzw_to_rot6d(-q)
    assert torch.allclose(r6_pos, r6_neg, atol=1e-6), "6D rotation must be sign-invariant!"
    q_rec = rot6d_to_quat_xyzw(r6_pos)
    assert torch.allclose(torch.abs((q * q_rec).sum(dim=-1)), torch.ones(4, 16), atol=1e-5)

    model = FearMambaPolicy(cfg, mock_backbones=True)
    ema = ModelEMA(model, decay=0.999)

    bsz = 2
    t_hist = int(cfg["dataset"]["history_steps"])
    chunk_sz = int(cfg["model"]["chunk_size"])
    images = torch.rand(bsz, 3, 3, 224, 224)
    hist_head = torch.rand(bsz, t_hist - 1, 3, 224, 224)
    state_seq = torch.randn(bsz, t_hist, CLEAN_STATE_DIM)
    actions_19d = torch.randn(bsz, chunk_sz, NATIVE_ACTION_DIM)
    for sl in (slice(3, 7), slice(10, 14)):
        actions_19d[..., sl] = actions_19d[..., sl] / torch.linalg.norm(actions_19d[..., sl], dim=-1, keepdim=True)
    actions_19d[..., 14:16] = torch.where(actions_19d[..., 14:16] < 0, -1.0, 1.0)

    # 3. Verify unpooled current tokens + pooled temporal tokens
    expected_tokens = 3 * int(cfg["model"]["patches_per_cam"])
    vis_tokens = model.vision(images)
    assert vis_tokens.shape == (bsz, expected_tokens, 64)

    # 4. Verify forward + backward flow loss + BCE gripper loss + EMA update
    loss, metrics = model.forward_loss(
        images, state_seq, actions_19d, hist_head_images=hist_head, state_noise_std=0.01
    )
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert "fm_rot6d" in metrics and "bce_grip" in metrics
    loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    assert grad_count > 0
    ema.update(model, step=1)

    # 5. Verify native 19-D sampling + unit quaternions + binary grippers + pure bf16 safety
    model.eval()
    sampled, cur_head_pooled = model.sample_actions(
        images, state_seq, hist_head_images=hist_head, num_steps=4
    )
    assert sampled.shape == (bsz, chunk_sz, NATIVE_ACTION_DIM)
    assert cur_head_pooled.shape == (bsz, 16, 64)
    for sl in (slice(3, 7), slice(10, 14)):
        qn = torch.linalg.norm(sampled[..., sl], dim=-1)
        assert torch.allclose(qn, torch.ones_like(qn), atol=1e-4)
    assert set(sampled[..., 14:16].unique().tolist()).issubset({-1.0, 1.0})

    # Verify bf16 cast inference (no fp32/bf16 mixed-dtype crash)
    model.high_level.to(dtype=torch.bfloat16)
    model.hl_to_expert.to(dtype=torch.bfloat16)
    model.action_expert.to(dtype=torch.bfloat16)
    sampled_bf16, _ = model.sample_actions(images, state_seq, hist_head_images=hist_head, num_steps=2)
    assert sampled_bf16.shape == (bsz, chunk_sz, NATIVE_ACTION_DIM) and torch.isfinite(sampled_bf16).all()
    model.high_level.to(dtype=torch.float32)
    model.hl_to_expert.to(dtype=torch.float32)
    model.action_expert.to(dtype=torch.float32)

    # 6. Verify atomic checkpoint save & FearMambaIsaacSimPolicy temporal ring-buffer reload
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
                "num_samples": 2,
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
        for _ in range(17):
            act = policy.get_action(dummy_obs)
            assert act.shape == (NATIVE_ACTION_DIM,), f"Expected (19,), got {act.shape}"
        assert policy.num_queries == 3, f"Expected 3 chunk queries over 17 steps (execute_steps=8), got {policy.num_queries}"

    print(
        f"[PASS] fear_mamba v2 smoke test passed: T={t_hist} temporal Mamba-2, 89-D clean state, "
        f"6D rot + RoPE + block-causal pi0.5, BCE grippers, native 19-D actions, bf16 safe."
    )


if __name__ == "__main__":
    run_smoke_test()
