"""ECM2027 Chamber Service gRPC policy container entrypoint (fear_mamba, step 42,500).

Connects to ECM27_EVAL_ENDPOINT with no extra CLI arguments, supports batched multi-env
evaluation with per-environment resets, and outputs validated 20-D legacy actions.
"""

from __future__ import annotations

from collections import deque
import os
from typing import Deque, Dict, List

import grpc
import numpy as np
import torch
import torch.nn.functional as F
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


def decode(observation: pb.Observation) -> Dict[str, np.ndarray]:
    return {
        name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
        for name, (dtype, shape) in FIELD_SHAPES.items()
    }


def sanitize_action(action: np.ndarray) -> np.ndarray:
    """Enforce ECM2027 numerical validity bounds before sending to simulator."""
    a = np.asarray(action, dtype=np.float32).copy()
    if a.shape != (20,) or not np.isfinite(a).all():
        a = np.zeros(20, dtype=np.float32)
        a[6] = 1.0
        a[13] = 1.0
        a[14:16] = 1.0
        return a

    # Arm positions within +/- 10 m
    a[0:3] = np.clip(a[0:3], -9.9, 9.9)
    a[7:10] = np.clip(a[7:10], -9.9, 9.9)

    # Unit quaternions with norm >= 1e-6
    for sl in (slice(3, 7), slice(10, 14)):
        q = a[sl]
        norm = float(np.linalg.norm(q))
        if norm < 1e-6:
            a[sl] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            a[sl] = q / norm

    # Legacy wheel values within +/- 30 (and decoded planar velocity within +/- 10)
    a[16:20] = np.clip(a[16:20], -29.0, 29.0)
    w1, w2, w3, w4 = a[16:20]
    vx = 0.25 * (w1 + w2 + w3 + w4)
    vy = 0.25 * (-w1 + w2 + w3 - w4)
    wz = 0.25 * (-w1 + w2 - w3 + w4)
    if max(abs(vx), abs(vy), abs(wz)) > 9.5:
        scale = 9.5 / max(abs(vx), abs(vy), abs(wz))
        a[16:20] *= scale
    return a


class _EnvState:
    def __init__(self) -> None:
        self.action_queue: Deque[np.ndarray] = deque()
        self.prev_base = np.zeros(4, dtype=np.float32)
        self.base_quiet_steps = 0
        self.base_parked = False


class FearMambaSubmissionPolicy:
    """Batched multi-environment ECM2027 gRPC policy backed by best_val.pt (step 42,500)."""

    def __init__(
        self,
        checkpoint_path: str,
        execute_steps: int = 6,
        num_flow_steps: int = 20,
        num_samples: int = 4,
        base_deadzone: float = 0.08,
        base_alpha: float = 0.25,
        base_park_deadzone: float = 0.22,
        base_unpark_thresh: float = 0.35,
        max_reverse_vx: float = 0.06,
        left_close_thresh: float = 0.65,
        right_close_thresh: float = 0.0,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["config"]
        # All 211 action_expert tensors are already stored inside best_val.pt ema_state_dict;
        # skip loading 14 GB base lerobot/pi05_base weights only to overwrite them.
        self.cfg["model"]["load_pretrained_pi05"] = False
        # Use bundled offline local backbone directories inside the Docker container when present
        local_dino = os.environ.get("FEAR_MAMBA_VISION_DIR", "/app/models/dinov2_giant")
        local_bagel = os.environ.get("FEAR_MAMBA_BAGEL_DIR", "/app/models/bagel_und")
        if os.path.isdir(local_dino):
            self.cfg["model"]["vision_model_id"] = local_dino
        if os.path.isdir(local_bagel):
            self.cfg["model"]["bagel_model_id"] = local_bagel
        mcfg = self.cfg["model"]

        self.state_dim = int(mcfg["state_dim"])
        self.action_dim = int(mcfg["action_dim"])
        self.chunk_size = int(mcfg["chunk_size"])
        self.execute_steps = int(execute_steps)
        self.num_flow_steps = int(num_flow_steps)
        self.num_samples = int(num_samples)
        self.base_deadzone = float(base_deadzone)
        self.base_alpha = float(base_alpha)
        self.base_park_deadzone = float(base_park_deadzone)
        self.base_unpark_thresh = float(base_unpark_thresh)
        self.max_reverse_vx = float(max_reverse_vx)
        self.left_close_thresh = float(left_close_thresh)
        self.right_close_thresh = float(right_close_thresh)

        self.image_size = int(self.cfg["dataset"]["image_size"])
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
            self._env_states[env_index] = _EnvState()
        return self._env_states[env_index]

    def reset(self, env_index: int) -> None:
        """Reset per-environment queue and base filter state when an episode ends."""
        self._env_states[env_index] = _EnvState()

    def _prepare_obs(self, obs: Dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        cams = []
        for key in ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"):
            arr = obs[key]
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            cams.append(self.resize(t).clamp(0.0, 1.0))
        images = torch.stack(cams, dim=0).unsqueeze(0).to(self.device)

        st = torch.from_numpy(obs["joint_pos"]).float().to(self.device)
        if st.shape[0] < self.state_dim:
            st = F.pad(st, (0, self.state_dim - st.shape[0]))
        elif st.shape[0] > self.state_dim:
            st = st[: self.state_dim]
        return images, st.unsqueeze(0)

    @torch.no_grad()
    def _predict_chunk(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        images, state = self._prepare_obs(obs)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if self.num_samples > 1:
                m = self.model
                state_norm = (state - m.state_mean) / torch.clamp(m.state_std, min=1e-5)
                ctx = m.encode_context(images, state_norm)
                k = self.num_samples
                ctx_k = ctx.expand(k, -1, -1).contiguous()
                st_k = state_norm.expand(k, -1).contiguous()
                act_norm_k = m.action_expert.sample_euler(ctx_k, st_k, num_steps=self.num_flow_steps)
                actions_k = act_norm_k.float() * m.action_std + m.action_mean

                for sl in (slice(3, 7), slice(10, 14)):
                    q = actions_k[..., sl]
                    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-6)
                    dots = (q * q[0:1]).sum(dim=-1, keepdim=True)
                    actions_k[..., sl] = torch.where(dots < 0, -q, q)

                chunk = actions_k.mean(dim=0, keepdim=True)
                grips_k = actions_k[..., 14:16]
                thresh = torch.tensor(
                    [self.left_close_thresh, self.right_close_thresh],
                    device=grips_k.device,
                    dtype=grips_k.dtype,
                ).view(1, 1, 2)
                close_votes = (grips_k < thresh).float().mean(dim=0, keepdim=True)
                chunk[..., 14:16] = torch.where(
                    close_votes >= 0.5,
                    torch.full_like(chunk[..., 14:16], -1.0),
                    torch.full_like(chunk[..., 14:16], 1.0),
                )
                for sl in (slice(3, 7), slice(10, 14)):
                    q = chunk[..., sl]
                    chunk[..., sl] = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-6)
            else:
                chunk = self.model.sample_actions(images, state, num_steps=self.num_flow_steps)
                thresh = torch.tensor(
                    [self.left_close_thresh, self.right_close_thresh],
                    device=chunk.device,
                    dtype=chunk.dtype,
                ).view(1, 1, 2)
                chunk[..., 14:16] = torch.where(
                    chunk[..., 14:16] < thresh,
                    torch.full_like(chunk[..., 14:16], -1.0),
                    torch.full_like(chunk[..., 14:16], 1.0),
                )
        return chunk.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _act_single(self, env_index: int, obs: Dict[str, np.ndarray]) -> np.ndarray:
        es = self._get_env_state(env_index)
        if not es.action_queue:
            chunk_np = self._predict_chunk(obs)
            n_exec = min(self.execute_steps, chunk_np.shape[0])
            for i in range(n_exec):
                es.action_queue.append(chunk_np[i])

        action = es.action_queue.popleft().copy()
        if self.base_deadzone > 0.0 and action.shape[0] >= 20:
            raw_base = action[16:20]
            max_abs = float(np.max(np.abs(raw_base)))
            if max_abs < 0.15:
                es.base_quiet_steps += 1
                if es.base_quiet_steps >= 12:
                    es.base_parked = True
            elif max_abs >= self.base_unpark_thresh:
                es.base_quiet_steps = 0
                es.base_parked = False

            dz = self.base_park_deadzone if es.base_parked else self.base_deadzone
            base_cmd = np.where(np.abs(raw_base) < dz, 0.0, raw_base)
            if self.max_reverse_vx >= 0.0:
                w1, w2, w3, w4 = base_cmd
                vx = 0.25 * (w1 + w2 + w3 + w4)
                vy = 0.25 * (-w1 + w2 + w3 - w4)
                wz = 0.25 * (-w1 + w2 - w3 + w4)
                if vx < -self.max_reverse_vx:
                    vx = -self.max_reverse_vx
                    base_cmd = np.array(
                        [vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz],
                        dtype=np.float32,
                    )
            es.prev_base = self.base_alpha * base_cmd + (1.0 - self.base_alpha) * es.prev_base
            es.prev_base = np.where(np.abs(es.prev_base) < dz * 0.5, 0.0, es.prev_base)
            action[16:20] = es.prev_base
        return sanitize_action(action)

    def act(self, observations: List[Dict[str, np.ndarray]]) -> np.ndarray:
        return np.stack(
            [self._act_single(i, obs) for i, obs in enumerate(observations)],
            axis=0,
        )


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
