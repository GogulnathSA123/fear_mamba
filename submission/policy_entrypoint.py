"""ECM2027 Chamber Service gRPC policy container entrypoint (fear_mamba v2).

Upgrades in v2:
- Clean 89-D proprioceptive state (33 non-wheel joint_pos + 33 finite-diff joint_vel + 23 last_action_flow23d)
- T=4 chronological temporal memory with zero-cost cached DINOv2 head tokens per environment
- Native 19-D actions ([left_xyz, left_quat, right_xyz, right_quat, grippers, vx, vy, wz])
  activating Isaac Sim's built-in alpha=0.1 base smoothing (no max_reverse_vx clamp needed)
- Fast inference (~15-20 FPS on RTX 3080 Ti, ~3.5 GB VRAM with use_bagel=false, K=2 x 10 flow steps)
"""

from __future__ import annotations

from collections import deque
import os
from typing import Any, Deque, Dict, List, Optional, Tuple

import grpc
import numpy as np
import torch
import torchvision.transforms as T

from model_pi05_bagel import FearMambaPolicy
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient


FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}

NON_WHEEL_JOINT_INDICES: Tuple[int, ...] = (0, 5) + tuple(range(46, 77))
NATIVE_ACTION_DIM = 19


def _quat_xyzw_to_rot6d_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norm > 1e-8, q / np.maximum(norm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    return np.stack([r00, r10, r20, r01, r11, r21], axis=-1).astype(np.float32)


def _actions_19d_to_flow23d_np(a19: np.ndarray) -> np.ndarray:
    a19 = np.asarray(a19, dtype=np.float32)
    return np.concatenate(
        [
            a19[..., 0:3],
            _quat_xyzw_to_rot6d_np(a19[..., 3:7]),
            a19[..., 7:10],
            _quat_xyzw_to_rot6d_np(a19[..., 10:14]),
            np.clip(a19[..., 14:16], -1.0, 1.0),
            a19[..., 16:19],
        ],
        axis=-1,
    ).astype(np.float32)


def _default_init_action_19d() -> np.ndarray:
    a = np.zeros(NATIVE_ACTION_DIM, dtype=np.float32)
    a[6] = 1.0
    a[13] = 1.0
    a[14:16] = 1.0
    return a


def decode(observation: pb.Observation) -> Dict[str, np.ndarray]:
    return {
        name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
        for name, (dtype, shape) in FIELD_SHAPES.items()
    }


def sanitize_action_19d(action: np.ndarray) -> np.ndarray:
    """Enforce ECM2027 numerical validity bounds for native 19-D actions."""
    a = np.asarray(action, dtype=np.float32).copy()
    if a.shape != (NATIVE_ACTION_DIM,) or not np.isfinite(a).all():
        return _default_init_action_19d()

    a[0:3] = np.clip(a[0:3], -9.9, 9.9)
    a[7:10] = np.clip(a[7:10], -9.9, 9.9)
    for sl in (slice(3, 7), slice(10, 14)):
        q = a[sl]
        norm = float(np.linalg.norm(q))
        if norm < 1e-6:
            a[sl] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            a[sl] = q / norm
    a[14:16] = np.where(a[14:16] < 0.0, -1.0, 1.0)
    a[16:19] = np.clip(a[16:19], -9.5, 9.5)
    return a


class _EnvState:
    def __init__(self, max_hist_len: int = 40) -> None:
        self.action_queue: Deque[np.ndarray] = deque()
        self.step_idx: int = 0
        self.prev_jp_clean: Optional[np.ndarray] = None
        self.last_action_19d: np.ndarray = _default_init_action_19d()
        self.state_hist: Deque[Tuple[int, np.ndarray]] = deque(maxlen=max_hist_len)
        self.head_tok_hist: Deque[Tuple[int, torch.Tensor]] = deque(maxlen=max_hist_len)


class FearMambaSubmissionPolicy:
    """Batched multi-environment ECM2027 gRPC policy backed by fear_mamba v2 (native 19-D)."""

    def __init__(
        self,
        checkpoint_path: str,
        execute_steps: int = 8,
        num_flow_steps: int = 10,
        num_samples: int = 2,
        grip_thresh: float = 0.5,
        base_deadzone: float = 0.04,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["config"]
        self.cfg["model"]["load_pretrained_pi05"] = False

        local_dino = os.environ.get("FEAR_MAMBA_VISION_DIR", "/app/models/dinov2_giant")
        local_bagel = os.environ.get("FEAR_MAMBA_BAGEL_DIR", "/app/models/bagel_und")
        if os.path.isdir(local_dino):
            self.cfg["model"]["vision_model_id"] = local_dino
        if os.path.isdir(local_bagel):
            self.cfg["model"]["bagel_model_id"] = local_bagel

        mcfg = self.cfg["model"]
        dcfg = self.cfg["dataset"]
        self.chunk_size = int(mcfg["chunk_size"])
        self.history_steps = int(dcfg.get("history_steps", 4))
        self.history_stride = int(dcfg.get("history_stride", 8))
        self.execute_steps = int(execute_steps)
        self.num_flow_steps = int(num_flow_steps)
        self.num_samples = int(num_samples)
        self.grip_thresh = float(grip_thresh)
        self.base_deadzone = float(base_deadzone)

        self.image_size = int(dcfg["image_size"])
        self.resize = T.Resize((self.image_size, self.image_size), antialias=True)

        self.model = FearMambaPolicy(self.cfg, mock_backbones=False, inference_only=True)
        if "norm_stats" in ckpt:
            self.model.set_norm_stats(ckpt["norm_stats"])
        sd_key = "ema_state_dict" if "ema_state_dict" in ckpt else "trainable_state_dict"
        self.model.load_trainable_state_dict(ckpt[sd_key])

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        infer_dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.model.state_mean = self.model.state_mean.to(self.device)
        self.model.state_std = self.model.state_std.to(self.device)
        self.model.action_mean = self.model.action_mean.to(self.device)
        self.model.action_std = self.model.action_std.to(self.device)
        self.model.vision.to(self.device)
        self.model.high_level.to(device=self.device, dtype=infer_dtype)
        self.model.hl_to_expert.to(device=self.device, dtype=infer_dtype)
        self.model.action_expert.to(device=self.device, dtype=infer_dtype)
        if getattr(self.model.world_model, "enabled", False):
            wm = self.model.world_model
            wm.vis_to_bagel.to(device=self.device, dtype=infer_dtype)
            wm.out_proj.to(device=self.device, dtype=infer_dtype)
            wm.ctx_resampler.to(device=self.device, dtype=infer_dtype)
            wm.prompt_ids = wm.prompt_ids.to(self.device)
            wm.prompt_mask = wm.prompt_mask.to(self.device)
            if not bool(mcfg.get("bagel_load_in_4bit", True)) and wm.bagel is not None:
                wm.bagel.to(device=self.device, dtype=infer_dtype)
        self.model.eval()
        self._env_states: Dict[int, _EnvState] = {}

    def _get_env_state(self, env_index: int) -> _EnvState:
        if env_index not in self._env_states:
            max_hist = self.history_steps * self.history_stride + 8
            self._env_states[env_index] = _EnvState(max_hist_len=max_hist)
        return self._env_states[env_index]

    def reset(self, env_index: int) -> None:
        max_hist = self.history_steps * self.history_stride + 8
        self._env_states[env_index] = _EnvState(max_hist_len=max_hist)

    def _prepare_images(self, obs: Dict[str, np.ndarray]) -> torch.Tensor:
        cams = []
        for key in ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"):
            arr = obs[key]
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            cams.append(self.resize(t).clamp(0.0, 1.0))
        return torch.stack(cams, dim=0).unsqueeze(0).to(self.device)

    def _update_state_hist(self, es: _EnvState, obs: Dict[str, np.ndarray]) -> None:
        jp_77 = np.asarray(obs["joint_pos"], dtype=np.float32)
        jp_clean = jp_77[list(NON_WHEEL_JOINT_INDICES)]
        jp_prev = jp_clean if es.prev_jp_clean is None else es.prev_jp_clean
        es.prev_jp_clean = jp_clean
        jv_clean = jp_clean - jp_prev

        if es.step_idx > 0 and "actions" in obs:
            la = np.asarray(obs["actions"], dtype=np.float32)
            la19 = la[:19] if (la.shape[0] >= 19 and np.isfinite(la).all() and np.linalg.norm(la) > 1e-6) else es.last_action_19d
        else:
            la19 = es.last_action_19d

        st89 = np.concatenate([jp_clean, jv_clean, _actions_19d_to_flow23d_np(la19)], axis=-1).astype(np.float32)
        es.state_hist.append((es.step_idx, st89))

    @staticmethod
    def _lookup_closest(buf: Deque[Tuple[int, Any]], target_step: int) -> Any:
        best_item = buf[0][1]
        best_dist = abs(buf[0][0] - target_step)
        for s_idx, item in buf:
            d = abs(s_idx - target_step)
            if d <= best_dist:
                best_dist = d
                best_item = item
        return best_item

    @torch.no_grad()
    def _predict_chunk(self, es: _EnvState, obs: Dict[str, np.ndarray]) -> np.ndarray:
        images = self._prepare_images(obs)
        offsets = [-(self.history_steps - 1 - k) * self.history_stride for k in range(self.history_steps)]
        state_seq_np = np.stack([self._lookup_closest(es.state_hist, max(0, es.step_idx + off)) for off in offsets], axis=0)
        state_seq = torch.from_numpy(state_seq_np).unsqueeze(0).to(self.device)

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hist_tokens: Optional[torch.Tensor] = None
            if self.history_steps > 1:
                if len(es.head_tok_hist) == 0:
                    vis_all = self.model.vision(images)
                    cur_head_pooled = self.model.vision.pool_spatial_tokens(
                        vis_all[:, : self.model.vision.patches_per_cam, :]
                    )
                    es.head_tok_hist.append((es.step_idx, cur_head_pooled.detach()))
                past_offsets = offsets[:-1]
                hist_tokens = torch.stack(
                    [self._lookup_closest(es.head_tok_hist, max(0, es.step_idx + off)) for off in past_offsets],
                    dim=1,
                ).to(self.device)

            chunk, cur_head_pooled = self.model.sample_actions(
                images,
                state_seq,
                hist_head_tokens=hist_tokens,
                num_steps=self.num_flow_steps,
                num_samples=self.num_samples,
                grip_thresh=self.grip_thresh,
            )
        es.head_tok_hist.append((es.step_idx, cur_head_pooled.detach()))
        return chunk.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _act_single(self, env_index: int, obs: Dict[str, np.ndarray]) -> np.ndarray:
        es = self._get_env_state(env_index)
        self._update_state_hist(es, obs)

        if not es.action_queue:
            chunk_np = self._predict_chunk(es, obs)
            for i in range(min(self.execute_steps, chunk_np.shape[0])):
                es.action_queue.append(chunk_np[i])

        action = es.action_queue.popleft().copy()
        if self.base_deadzone > 0.0:
            action[16:19] = np.where(np.abs(action[16:19]) < self.base_deadzone, 0.0, action[16:19])
        action = sanitize_action_19d(action)
        es.last_action_19d = action.copy()
        es.step_idx += 1
        return action

    def act(self, observations: List[Dict[str, np.ndarray]]) -> np.ndarray:
        return np.stack([self._act_single(i, obs) for i, obs in enumerate(observations)], axis=0)


def main() -> None:
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    checkpoint_path = os.environ.get("FEAR_MAMBA_CHECKPOINT", "/app/checkpoints/best_val.pt")
    channel = grpc.insecure_channel(
        endpoint,
        options=[
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ],
    )
    grpc.channel_ready_future(channel).result(timeout=300 * 60)
    client = PolicyClient(channel)
    policy = FearMambaSubmissionPolicy(checkpoint_path=checkpoint_path)
    transition = client.get_observation(pb.Empty(), timeout=300 * 60)
    while True:
        for i, (terminated, truncated) in enumerate(zip(transition.terminated, transition.truncated)):
            if terminated or truncated:
                policy.reset(i)
        observations = [decode(obs) for obs in transition.observations]
        action_rows = policy.act(observations)
        request = pb.ActionBatch(actions=[pb.Action(values=row.tolist()) for row in action_rows])
        try:
            transition = client.step(request, timeout=300 * 60)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            transition = client.get_observation(pb.Empty(), timeout=300 * 60)


if __name__ == "__main__":
    main()
