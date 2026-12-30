"""Isaac Sim BasePolicy adapter for fear_mamba v2 (Temporal Memory + Clean 89-D State + Native 19-D Actions)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T

ECM_TRACK_REPO = Path("/mnt/B01819AF18197596/ecm2027_sim_track")
if ECM_TRACK_REPO.exists() and str(ECM_TRACK_REPO) not in sys.path:
    sys.path.insert(0, str(ECM_TRACK_REPO))

try:
    from policy.base import BasePolicy
except ImportError:
    class BasePolicy:  # type: ignore[no-redef]
        def __init__(self, usr_args: Dict[str, Any]):
            self.usr_args = usr_args
            self.model = None
            self.instruction = ""
            self.get_model(usr_args)

from .dataset_all_900 import (
    NATIVE_ACTION_DIM,
    actions_raw_to_19d_np,
    build_clean_state_89d_np,
    default_init_action_19d_np,
    extract_clean_joints_np,
)
from .model_pi05_bagel import FearMambaPolicy


def sanitize_action_19d(action: np.ndarray) -> np.ndarray:
    """Enforce ECM2027 numerical validity bounds for native 19-D actions."""
    a = np.asarray(action, dtype=np.float32).copy()
    if a.shape != (NATIVE_ACTION_DIM,) or not np.isfinite(a).all():
        return default_init_action_19d_np()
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


class FearMambaIsaacSimPolicy(BasePolicy):
    """Closed-loop Isaac Sim policy with T=4 temporal memory, cached DINOv2 head tokens, and native 19-D actions."""

    def get_model(self, usr_args: Dict[str, Any]) -> Any:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_path = usr_args["checkpoint"]
        use_ema = bool(usr_args.get("use_ema", True))
        disable_bagel = bool(usr_args.get("disable_bagel", False))
        mock_backbones = bool(usr_args.get("mock_backbones", False))

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["config"]
        self.cfg["model"]["load_pretrained_pi05"] = False
        if disable_bagel:
            self.cfg["model"]["use_bagel"] = False

        mcfg = self.cfg["model"]
        dcfg = self.cfg["dataset"]
        self.state_dim = int(mcfg["state_dim"])
        self.action_dim = int(mcfg["action_dim"])  # 19
        self.chunk_size = int(mcfg["chunk_size"])  # 32
        self.history_steps = int(dcfg.get("history_steps", 4))
        self.history_stride = int(dcfg.get("history_stride", 8))
        self.execute_steps = int(usr_args.get("execute_steps") or mcfg.get("execute_steps", 8))
        self.num_flow_steps = int(usr_args.get("num_flow_steps") or mcfg.get("num_flow_steps", 10))
        self.num_samples = int(usr_args.get("num_samples", 2))
        self.grip_thresh = float(usr_args.get("grip_thresh", 0.5))
        self.base_deadzone = float(usr_args.get("base_deadzone", 0.04))
        self.image_size = int(dcfg["image_size"])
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
            f"[FearMambaIsaacSimPolicy v2] Loaded '{ckpt_path}' ({sd_key}, step={ckpt.get('global_step', '?')}, "
            f"T={self.history_steps}x{self.history_stride}, execute={self.execute_steps}/{self.chunk_size}, "
            f"K={self.num_samples}x{self.num_flow_steps} flow steps, native 19-D).",
            flush=True,
        )

        self.reset_model()
        return self.model

    def reset_model(self) -> None:
        self.action_queue: Deque[np.ndarray] = deque()
        self.step_idx = 0
        self.num_queries = 0
        self._prev_jp_clean: Optional[np.ndarray] = None
        self._last_action_19d: np.ndarray = default_init_action_19d_np()
        # Ring buffers indexed by simulation step for temporal history lookups
        max_hist_len = self.history_steps * self.history_stride + 8
        self._state_hist: Deque[Tuple[int, np.ndarray]] = deque(maxlen=max_hist_len)
        self._head_tok_hist: Deque[Tuple[int, torch.Tensor]] = deque(maxlen=max_hist_len)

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
        return torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)

    def _update_clean_state(self, policy_obs: Dict[str, Any]) -> np.ndarray:
        raw_jp = policy_obs.get("joint_pos", policy_obs.get("state", None))
        if raw_jp is None:
            jp_clean = np.zeros(33, dtype=np.float32)
        else:
            jp_np = raw_jp.detach().cpu().numpy() if torch.is_tensor(raw_jp) else np.asarray(raw_jp, dtype=np.float32)
            if jp_np.ndim == 2:
                jp_np = jp_np[0]
            jp_clean = extract_clean_joints_np(jp_np)

        jp_prev = jp_clean if self._prev_jp_clean is None else self._prev_jp_clean
        self._prev_jp_clean = jp_clean

        # Prefer simulator-reported last action if present and non-empty, else tracked last_action_19d
        if "actions" in policy_obs and self.step_idx > 0:
            raw_la = policy_obs["actions"]
            la_np = raw_la.detach().cpu().numpy() if torch.is_tensor(raw_la) else np.asarray(raw_la, dtype=np.float32)
            if la_np.ndim == 2:
                la_np = la_np[0]
            if np.isfinite(la_np).all() and np.linalg.norm(la_np) > 1e-6:
                la19 = actions_raw_to_19d_np(la_np)
            else:
                la19 = self._last_action_19d
        else:
            la19 = self._last_action_19d

        st89 = build_clean_state_89d_np(jp_clean, jp_prev, la19)
        self._state_hist.append((self.step_idx, st89))
        return st89

    def _lookup_closest(self, buf: Deque[Tuple[int, Any]], target_step: int) -> Any:
        best_item = buf[0][1]
        best_dist = abs(buf[0][0] - target_step)
        for s_idx, item in buf:
            d = abs(s_idx - target_step)
            if d <= best_dist:
                best_dist = d
                best_item = item
        return best_item

    def _gather_state_seq(self) -> torch.Tensor:
        offsets = [-(self.history_steps - 1 - k) * self.history_stride for k in range(self.history_steps)]
        seq = [self._lookup_closest(self._state_hist, max(0, self.step_idx + off)) for off in offsets]
        return torch.from_numpy(np.stack(seq, axis=0)).unsqueeze(0).to(self.device)  # [1, T, 89]

    def _gather_hist_head_tokens(self, cur_head_fallback: torch.Tensor) -> torch.Tensor:
        t_past = self.history_steps - 1
        if t_past <= 0:
            return torch.empty((1, 0, cur_head_fallback.shape[1], cur_head_fallback.shape[2]), device=self.device, dtype=cur_head_fallback.dtype)
        offsets = [-(self.history_steps - 1 - k) * self.history_stride for k in range(t_past)]
        toks: List[torch.Tensor] = []
        for off in offsets:
            if len(self._head_tok_hist) > 0:
                toks.append(self._lookup_closest(self._head_tok_hist, max(0, self.step_idx + off)))
            else:
                toks.append(cur_head_fallback)
        return torch.stack(toks, dim=1).to(self.device)  # [1, T-1, 16, D]

    @torch.no_grad()
    def get_action(self, obs: Optional[Dict[str, Any]] = None) -> np.ndarray:
        if obs is None:
            return default_init_action_19d_np()

        policy_obs = obs.get("policy", obs)
        # Update clean 89-D state history EVERY simulation step for accurate finite-diff velocity & temporal window
        self._update_clean_state(policy_obs)

        if not self.action_queue:
            images = self._extract_images(policy_obs)
            state_seq = self._gather_state_seq()
            use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # If no past head tokens cached yet (t=0), seed history from current frame's DINOv2 pooled feature
                if len(self._head_tok_hist) == 0 and self.history_steps > 1:
                    vis_all = self.model.vision(images)
                    cur_head_pooled = self.model.vision.pool_spatial_tokens(
                        vis_all[:, : self.model.vision.patches_per_cam, :]
                    )
                    self._head_tok_hist.append((self.step_idx, cur_head_pooled.detach()))
                    hist_tokens = self._gather_hist_head_tokens(cur_head_pooled)
                else:
                    hist_tokens = self._gather_hist_head_tokens(self._head_tok_hist[-1][1]) if self.history_steps > 1 else None

                chunk, cur_head_pooled = self.model.sample_actions(
                    images,
                    state_seq,
                    hist_head_tokens=hist_tokens,
                    num_steps=self.num_flow_steps,
                    num_samples=self.num_samples,
                    grip_thresh=self.grip_thresh,
                )
            self._head_tok_hist.append((self.step_idx, cur_head_pooled.detach()))
            chunk_np = chunk.squeeze(0).detach().cpu().numpy().astype(np.float32)
            for i in range(min(self.execute_steps, chunk_np.shape[0])):
                self.action_queue.append(chunk_np[i])
            self.num_queries += 1

        action = self.action_queue.popleft().copy()
        if self.base_deadzone > 0.0:
            action[16:19] = np.where(np.abs(action[16:19]) < self.base_deadzone, 0.0, action[16:19])
        action = sanitize_action_19d(action)
        self._last_action_19d = action.copy()
        self.step_idx += 1
        return action.astype(np.float32)

    def eval(
        self,
        task_env: Any,
        observation: Dict[str, Any],
        usr_args: Dict[str, Any],
        video_writer: Any = None,
    ) -> bool:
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
