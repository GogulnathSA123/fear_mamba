"""Isaac Sim BasePolicy adapter for fear_mamba (Receding-Horizon Action-Chunk Queue, NO temporal ensembling, NO sticky gripper)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

for _cand in (Path("/home/zozo/ecm2027_sim_track"), Path("/mnt/B01819AF18197596/ecm2027_sim_track")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    from policy.base import BasePolicy
except ImportError:
    class BasePolicy:  # type: ignore[no-redef]
        def __init__(self, usr_args: Dict[str, Any]):
            self.usr_args = usr_args
            self.model = None
            self.instruction = ""
            self.get_model(usr_args)

from .model_pi05_bagel import FearMambaPolicy


class FearMambaIsaacSimPolicy(BasePolicy):
    """Closed-loop Isaac Sim / gRPC policy using receding-horizon flow-matching action chunks."""

    def get_model(self, usr_args: Dict[str, Any]) -> Any:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = usr_args["checkpoint"]
        use_ema = bool(usr_args.get("use_ema", True))
        disable_bagel = bool(usr_args.get("disable_bagel", False))
        mock_backbones = bool(usr_args.get("mock_backbones", False))

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["config"]
        if disable_bagel:
            self.cfg["model"]["use_bagel"] = False

        mcfg = self.cfg["model"]
        self.state_dim = int(mcfg["state_dim"])
        self.action_dim = int(mcfg["action_dim"])
        self.chunk_size = int(mcfg["chunk_size"])
        self.execute_steps = int(usr_args.get("execute_steps") or mcfg.get("execute_steps", 6))
        self.num_flow_steps = int(usr_args.get("num_flow_steps") or mcfg.get("num_flow_steps", 20))
        self.num_samples = int(usr_args.get("num_samples", 1 if mock_backbones else 4))
        self.base_deadzone = float(usr_args.get("base_deadzone", 0.08))
        self.base_alpha = float(usr_args.get("base_alpha", 0.25))
        self.base_park_deadzone = float(usr_args.get("base_park_deadzone", 0.22))
        self.base_unpark_thresh = float(usr_args.get("base_unpark_thresh", 0.35))
        self.max_reverse_vx = float(usr_args.get("max_reverse_vx", 0.06))
        self.chunk_blend_alpha = float(usr_args.get("chunk_blend_alpha", 1.0))
        self.left_close_thresh = float(usr_args.get("left_close_thresh", 0.65))
        self.right_close_thresh = float(usr_args.get("right_close_thresh", 0.0))
        self.last_raw_grip = (1.0, 1.0)
        self.image_size = int(self.cfg["dataset"]["image_size"])
        self.resize = T.Resize((self.image_size, self.image_size), antialias=True)

        self.model = FearMambaPolicy(self.cfg, mock_backbones=mock_backbones, inference_only=True)
        if "norm_stats" in ckpt:
            self.model.set_norm_stats(ckpt["norm_stats"])

        sd_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "trainable_state_dict"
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
        print(
            f"[FearMambaIsaacSimPolicy] Loaded '{ckpt_path}' ({sd_key}, step={ckpt.get('global_step', '?')}, "
            f"execute_steps={self.execute_steps}/{self.chunk_size}, flow_steps={self.num_flow_steps}).",
            flush=True,
        )

        self.reset_model()
        return self.model

    def reset_model(self) -> None:
        self.action_queue: Deque[np.ndarray] = deque()
        self.prev_chunk_tail: Optional[np.ndarray] = None
        self.step_idx = 0
        self.num_queries = 0
        self.prev_base = np.zeros(4, dtype=np.float32)
        self.base_quiet_steps = 0
        self.base_parked = False

    def _extract_images(self, policy_obs: Dict[str, Any]) -> torch.Tensor:
        head_cam = left_wrist = right_wrist = None
        for k, v in policy_obs.items():
            if "first_person" in k and head_cam is None:
                head_cam = v
            elif "left_hand" in k and left_wrist is None:
                left_wrist = v
            elif "right_hand" in k and right_wrist is None:
                right_wrist = v

        tensors = []
        for cam in (head_cam, left_wrist, right_wrist):
            if cam is not None:
                t = cam if torch.is_tensor(cam) else torch.from_numpy(cam)
                if t.dim() == 4:
                    t = t.squeeze(0)
                if t.shape[-1] == 3:
                    t = t.permute(2, 0, 1)
                t = t.float()
                if t.max() > 1.0:
                    t = t / 255.0
                t = self.resize(t).clamp(0.0, 1.0)
            else:
                t = torch.zeros(3, self.image_size, self.image_size)
            tensors.append(t)
        return torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)  # [1, 3, 3, 224, 224]

    def _extract_state(self, policy_obs: Dict[str, Any]) -> torch.Tensor:
        raw = policy_obs.get("state", policy_obs.get("joint_pos", None))
        if raw is None:
            return torch.zeros(1, self.state_dim, device=self.device)
        st = raw if torch.is_tensor(raw) else torch.from_numpy(raw)
        if st.dim() == 2:
            st = st.squeeze(0)
        st = st.float().to(self.device)
        if st.shape[0] < self.state_dim:
            st = F.pad(st, (0, self.state_dim - st.shape[0]))
        elif st.shape[0] > self.state_dim:
            st = st[: self.state_dim]
        return st.unsqueeze(0)

    @torch.no_grad()
    def get_action(self, obs: Optional[Dict[str, Any]] = None) -> np.ndarray:
        if obs is None:
            return np.zeros(self.action_dim, dtype=np.float32)

        # Standard pi0 / pi0.5 receding-horizon chunk queue with optional multi-sample ensemble
        # (majority-close gripper voting + quaternion hemisphere alignment) & base smoothing
        if not self.action_queue:
            policy_obs = obs.get("policy", obs)
            images = self._extract_images(policy_obs)
            state = self._extract_state(policy_obs)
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
                    actions_k = act_norm_k.float() * m.action_std + m.action_mean  # [K, H, 20]

                    for sl in (slice(3, 7), slice(10, 14)):
                        q = actions_k[..., sl]
                        q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-6)
                        dots = (q * q[0:1]).sum(dim=-1, keepdim=True)
                        actions_k[..., sl] = torch.where(dots < 0, -q, q)

                    chunk = actions_k.mean(dim=0, keepdim=True)
                    # Majority-close voting for binary grippers [14:16] using per-gripper close thresholds
                    # (left gripper has mean=+0.977, std=0.212 in demos so -1.0 is -9.3 sigma; dipping below
                    # left_close_thresh indicates a close intent that would otherwise stay >0 and stay open).
                    grips_k = actions_k[..., 14:16]
                    raw_mean_grip = grips_k.mean(dim=0)  # [H, 2]
                    self.last_raw_grip = (
                        float(raw_mean_grip[0, 0].item()),
                        float(raw_mean_grip[0, 1].item()),
                    )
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
                    self.last_raw_grip = (
                        float(chunk[0, 0, 14].item()),
                        float(chunk[0, 0, 15].item()),
                    )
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
            chunk_np = chunk.squeeze(0).detach().cpu().numpy().astype(np.float32)
            # Smooth arm pose transitions across chunk boundaries (overlap blending on EEF pos+quat only)
            n_exec = min(self.execute_steps, chunk_np.shape[0])
            if (
                self.prev_chunk_tail is not None
                and self.chunk_blend_alpha < 1.0
                and self.prev_chunk_tail.shape[0] > 0
                and chunk_np.shape[1] >= 14
            ):
                n_ov = min(n_exec, self.prev_chunk_tail.shape[0])
                for i in range(n_ov):
                    # Ramp weight from chunk_blend_alpha -> 1.0 across overlap
                    w = self.chunk_blend_alpha + (1.0 - self.chunk_blend_alpha) * (i / max(n_ov, 1))
                    old_a = self.prev_chunk_tail[i]
                    new_a = chunk_np[i]
                    for p_sl in (slice(0, 3), slice(7, 10)):
                        new_a[p_sl] = w * new_a[p_sl] + (1.0 - w) * old_a[p_sl]
                    for q_sl in (slice(3, 7), slice(10, 14)):
                        q_old = old_a[q_sl]
                        q_new = new_a[q_sl]
                        if float(np.dot(q_old, q_new)) < 0.0:
                            q_old = -q_old
                        q_mix = w * q_new + (1.0 - w) * q_old
                        norm = float(np.linalg.norm(q_mix))
                        if norm > 1e-6:
                            new_a[q_sl] = q_mix / norm
            self.prev_chunk_tail = chunk_np[n_exec:].copy() if n_exec < chunk_np.shape[0] else None
            for i in range(n_exec):
                self.action_queue.append(chunk_np[i])
            self.num_queries += 1

        action = self.action_queue.popleft().copy()
        if self.base_deadzone > 0.0 and action.shape[0] >= 20:
            raw_base = action[16:20]
            max_abs = float(np.max(np.abs(raw_base)))
            if max_abs < 0.15:
                self.base_quiet_steps += 1
                if self.base_quiet_steps >= 12:
                    self.base_parked = True
            elif max_abs >= self.base_unpark_thresh:
                self.base_quiet_steps = 0
                self.base_parked = False

            dz = self.base_park_deadzone if self.base_parked else self.base_deadzone
            base_cmd = np.where(np.abs(raw_base) < dz, 0.0, raw_base)
            # Decode 4-wheel omni command into body [vx, vy, wz] and clamp runaway reverse (vx < 0)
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
            self.prev_base = self.base_alpha * base_cmd + (1.0 - self.base_alpha) * self.prev_base
            self.prev_base = np.where(
                np.abs(self.prev_base) < dz * 0.5, 0.0, self.prev_base
            )
            action[16:20] = self.prev_base
        self.step_idx += 1
        return action.astype(np.float32)

    def eval(
        self,
        task_env: Any,
        observation: Dict[str, Any],
        usr_args: Dict[str, Any],
        video_writer: Any = None,
    ) -> bool:
        """Closed-loop local Isaac Lab rollout implementing BasePolicy.eval."""
        time_out_limit = int(usr_args.get("time_out_limit", 10000))
        camera_keys = ["first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"]
        obs = observation
        success = False
        self.reset_model()

        for _ in range(time_out_limit):
            if video_writer is not None and hasattr(self, "add_video_frame"):
                self.add_video_frame(video_writer, obs, camera_keys)
            action = self.get_action(obs)
            act_tensor = torch.as_tensor(action, device=self.device, dtype=torch.float32).unsqueeze(0)
            obs, _, terminated, truncated, _ = task_env.step(act_tensor)
            done_term = bool(terminated.any().item()) if torch.is_tensor(terminated) else bool(terminated)
            done_trunc = bool(truncated.any().item()) if torch.is_tensor(truncated) else bool(truncated)
            if done_term:
                success = True
                break
            if done_trunc:
                break
        return success
