"""Direct 900-episode HDF5 dataset for fear_mamba v2.

Upgrades over v1:
- Strips all 44 noisy wheel/passive-roller joints from 77-D joint_pos -> 33 clean non-wheel joints
- Builds clean 89-D proprioceptive state: [joint_pos_clean(33), joint_vel_clean(33), last_action_flow23d(23)]
- Converts legacy 20-D wheel actions -> native 19-D [left_xyz, left_quat, right_xyz, right_quat, grippers, vx, vy, wz]
- Converts quaternions <-> sign-invariant continuous 6D rotation (23-D internal flow space)
- Returns T=4 temporal history window (offsets [-24, -16, -8, 0]): current 3 cams + past 3 head cams + 4x89 state_seq
- Keeps wrist-safe augmentation (no RandomResizedCrop on wrist cameras)
- Computes transition-aware sampling weights (6x gripper toggles, 4x left-gripper close, 3x active base motion)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

# Exact non-wheel joint indices from robofinals/distributed/chamber_schema.py (77 - 44 = 33 clean joints):
# [0]=leg_joint1, [5]=leg_joint2, [46..76]=leg_joint3..5, head_joint1..2, left/right 7-DOF arms, left/right grippers.
# Excludes [1..4] (wheel1..4_joint) and [6..45] (40 passive roller joints).
NON_WHEEL_JOINT_INDICES: Tuple[int, ...] = (0, 5) + tuple(range(46, 77))
NUM_CLEAN_JOINTS: int = len(NON_WHEEL_JOINT_INDICES)  # 33
FLOW_ACTION_DIM: int = 23  # 3+6 (L) + 3+6 (R) + 2 (grip) + 3 (vx,vy,wz)
NATIVE_ACTION_DIM: int = 19  # 3+4 (L) + 3+4 (R) + 2 (grip) + 3 (vx,vy,wz)
CLEAN_STATE_DIM: int = NUM_CLEAN_JOINTS * 2 + FLOW_ACTION_DIM  # 33 + 33 + 23 = 89


def quat_xyzw_to_rot6d_np(q: np.ndarray) -> np.ndarray:
    """Sign-invariant unit quaternion (x,y,z,w) -> continuous 6D rotation [..., 6]."""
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


def actions_raw_to_19d_np(actions: np.ndarray) -> np.ndarray:
    """Convert 20-D legacy wheel actions (or already 19-D native actions) to native 19-D [..., 19]."""
    a = np.asarray(actions, dtype=np.float32)
    if a.shape[-1] == NATIVE_ACTION_DIM:
        out = a.copy()
    elif a.shape[-1] >= 20:
        w1, w2, w3, w4 = a[..., 16], a[..., 17], a[..., 18], a[..., 19]
        vx = 0.25 * (w1 + w2 + w3 + w4)
        vy = 0.25 * (-w1 + w2 + w3 - w4)
        wz = 0.25 * (-w1 + w2 - w3 + w4)
        out = np.concatenate([a[..., :16], np.stack([vx, vy, wz], axis=-1)], axis=-1).astype(np.float32)
    else:
        pad = NATIVE_ACTION_DIM - a.shape[-1]
        out = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad)]).astype(np.float32)
    return out


def actions_19d_to_flow23d_np(a19: np.ndarray) -> np.ndarray:
    """Convert native 19-D actions to sign-free 23-D continuous flow space [..., 23]."""
    a19 = np.asarray(a19, dtype=np.float32)
    l_xyz = a19[..., 0:3]
    l_r6 = quat_xyzw_to_rot6d_np(a19[..., 3:7])
    r_xyz = a19[..., 7:10]
    r_r6 = quat_xyzw_to_rot6d_np(a19[..., 10:14])
    grip = np.clip(a19[..., 14:16], -1.0, 1.0)
    base = a19[..., 16:19]
    return np.concatenate([l_xyz, l_r6, r_xyz, r_r6, grip, base], axis=-1).astype(np.float32)


def default_init_action_19d_np() -> np.ndarray:
    """Neutral initial last-action at t=0 (unit identity quats, open grippers, zero base)."""
    a = np.zeros(NATIVE_ACTION_DIM, dtype=np.float32)
    a[6] = 1.0
    a[13] = 1.0
    a[14:16] = 1.0
    return a


def extract_clean_joints_np(joint_pos_77: np.ndarray) -> np.ndarray:
    """Extract the 33 clean non-wheel joints from 77-D Galbot joint_pos."""
    jp = np.asarray(joint_pos_77, dtype=np.float32)
    if jp.shape[-1] == NUM_CLEAN_JOINTS:
        return jp.copy()
    if jp.shape[-1] < 77:
        pad = 77 - jp.shape[-1]
        jp = np.pad(jp, [(0, 0)] * (jp.ndim - 1) + [(0, pad)])
    return jp[..., NON_WHEEL_JOINT_INDICES].astype(np.float32)


def build_clean_state_89d_np(
    joint_pos_clean_cur: np.ndarray,
    joint_pos_clean_prev: np.ndarray,
    last_action_19d: np.ndarray,
) -> np.ndarray:
    """Build 89-D proprioceptive state [jp_clean(33), jv_fd(33), last_action_flow23d(23)]."""
    jv = (joint_pos_clean_cur - joint_pos_clean_prev).astype(np.float32)
    la23 = actions_19d_to_flow23d_np(last_action_19d)
    return np.concatenate([joint_pos_clean_cur, jv, la23], axis=-1).astype(np.float32)


def discover_all_hdf5_episodes(
    data_dir: str | Path,
    cameras: List[str],
    state_key: str = "obs/joint_pos",
    action_key: str = "actions",
    max_episodes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Recursively discover all valid HDF5 episodes under data_dir (all batches)."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    candidates = sorted(root.rglob("galbot_success.hdf5"))
    if not candidates:
        candidates = sorted(root.rglob("*.hdf5"))

    episodes: List[Dict[str, Any]] = []
    for h5_path in candidates:
        try:
            with h5py.File(h5_path, "r") as f:
                demo = f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f
                if "obs" not in demo or action_key not in demo:
                    continue
                obs = demo["obs"]
                if not all(c in obs for c in cameras):
                    continue
                if state_key.startswith("obs/"):
                    st_name = state_key.split("/", 1)[1]
                    if st_name not in obs:
                        continue
                elif state_key not in demo:
                    continue
                num_frames = int(demo[action_key].shape[0])
                if num_frames < 2:
                    continue
        except Exception:
            continue

        rel = h5_path.relative_to(root)
        ep_id = "__".join(rel.parts[:-1]) if len(rel.parts) > 1 else h5_path.stem
        episodes.append(
            {
                "episode_id": ep_id,
                "h5_path": str(h5_path),
                "num_frames": num_frames,
            }
        )
        if max_episodes is not None and max_episodes > 0 and len(episodes) >= max_episodes:
            break

    if not episodes:
        raise RuntimeError(f"No valid HDF5 episodes found under {root}")
    return episodes


def split_episodes(
    episodes: List[Dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic episode-level train/val split (zero frame leakage)."""
    shuffled = list(episodes)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0
    val_eps = shuffled[:n_val]
    train_eps = shuffled[n_val:] if n_val < len(shuffled) else shuffled
    return train_eps, val_eps


def compute_or_load_norm_stats(
    train_entries: List[Dict[str, Any]],
    cache_path: Optional[str | Path] = None,
    state_key: str = "obs/joint_pos",
    action_key: str = "actions",
    state_dim: int = CLEAN_STATE_DIM,
    action_dim: int = FLOW_ACTION_DIM,
    min_state_std: float = 0.02,
    min_action_std: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Compute exact v2 mean/std over 89-D clean state and 23-D continuous flow actions.

    Binary grippers (flow indices 18:20) are intentionally kept UN-NORMALIZED
    (mean=0.0, std=1.0) so open (+1) and closed (-1) never become -9.3 sigma outliers.
    """
    sig = hashlib.sha256(
        (
            "v2_clean89_flow23_gripunnorm\n"
            + "\n".join(sorted(e["h5_path"] for e in train_entries))
        ).encode("utf-8")
    ).hexdigest()[:16]

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            saved = torch.load(cp, map_location="cpu", weights_only=False)
            if (
                saved.get("signature") == sig
                and saved["state_mean"].numel() == state_dim
                and saved["action_mean"].numel() == action_dim
            ):
                return {
                    "state_mean": saved["state_mean"].float(),
                    "state_std": saved["state_std"].float(),
                    "action_mean": saved["action_mean"].float(),
                    "action_std": saved["action_std"].float(),
                }

    s_sum = np.zeros(state_dim, dtype=np.float64)
    s_sq = np.zeros(state_dim, dtype=np.float64)
    a_sum = np.zeros(action_dim, dtype=np.float64)
    a_sq = np.zeros(action_dim, dtype=np.float64)
    total_n = 0

    init_a19 = default_init_action_19d_np()[None, :]

    for ep in train_entries:
        with h5py.File(ep["h5_path"], "r") as f:
            demo = f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f
            jp_raw = np.asarray(demo[state_key], dtype=np.float32)
            ac_raw = np.asarray(demo[action_key], dtype=np.float32)
            n = min(jp_raw.shape[0], ac_raw.shape[0])
            jp_clean = extract_clean_joints_np(jp_raw[:n])
            jp_prev = np.concatenate([jp_clean[:1], jp_clean[:-1]], axis=0)
            a19 = actions_raw_to_19d_np(ac_raw[:n])
            la19 = np.concatenate([init_a19, a19[:-1]], axis=0)
            st89 = build_clean_state_89d_np(jp_clean, jp_prev, la19).astype(np.float64)
            ac23 = actions_19d_to_flow23d_np(a19).astype(np.float64)

            s_sum += st89.sum(axis=0)
            s_sq += (st89 ** 2).sum(axis=0)
            a_sum += ac23.sum(axis=0)
            a_sq += (ac23 ** 2).sum(axis=0)
            total_n += n

    total_n = max(1, total_n)
    s_mean = s_sum / total_n
    s_var = np.maximum(s_sq / total_n - s_mean ** 2, 1e-8)
    a_mean = a_sum / total_n
    a_var = np.maximum(a_sq / total_n - a_mean ** 2, 1e-8)

    s_std = np.maximum(np.sqrt(s_var), min_state_std)
    a_std = np.maximum(np.sqrt(a_var), min_action_std)

    # Keep binary grippers (flow indices 18:20) and last_action grippers (state indices 33+33+18:33+33+20) un-normalized
    a_mean[18:20] = 0.0
    a_std[18:20] = 1.0
    s_mean[66 + 18 : 66 + 20] = 0.0
    s_std[66 + 18 : 66 + 20] = 1.0

    stats = {
        "state_mean": torch.from_numpy(s_mean.astype(np.float32)),
        "state_std": torch.from_numpy(s_std.astype(np.float32)),
        "action_mean": torch.from_numpy(a_mean.astype(np.float32)),
        "action_std": torch.from_numpy(a_std.astype(np.float32)),
    }
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**stats, "signature": sig, "num_frames": total_n}, cp)
    return stats


def compute_or_load_sample_weights(
    train_entries: List[Dict[str, Any]],
    sample_stride: int = 1,
    action_key: str = "actions",
    cache_path: Optional[str | Path] = None,
    left_close_weight: float = 4.0,
    grip_toggle_weight: float = 6.0,
    grip_toggle_radius: int = 15,
    base_active_weight: float = 3.0,
    base_active_thresh: float = 0.05,
) -> torch.Tensor:
    """Compute per-sample transition-aware weights for WeightedRandomSampler.

    Up-weights rare critical frames:
    - Gripper open<->close transition windows (+/-15 steps): 6x
    - Left gripper closed frames (3.3% of dataset): 4x
    - Active mobile-base approach/navigation frames: 3x
    """
    sig = hashlib.sha256(
        (
            f"v2_weights_s{sample_stride}_{left_close_weight}_{grip_toggle_weight}_{grip_toggle_radius}_{base_active_weight}\n"
            + "\n".join(sorted(e["h5_path"] for e in train_entries))
        ).encode("utf-8")
    ).hexdigest()[:16]

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            saved = torch.load(cp, map_location="cpu", weights_only=False)
            if saved.get("signature") == sig and "weights" in saved:
                return saved["weights"].float()

    stride = max(1, int(sample_stride))
    chunks: List[np.ndarray] = []
    for ep in train_entries:
        with h5py.File(ep["h5_path"], "r") as f:
            demo = f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f
            ac_raw = np.asarray(demo[action_key], dtype=np.float32)
            a19 = actions_raw_to_19d_np(ac_raw)
            n = a19.shape[0]
            w = np.ones(n, dtype=np.float32)

            # Active base navigation
            base_mag = np.max(np.abs(a19[:, 16:19]), axis=-1)
            w = np.maximum(w, np.where(base_mag > base_active_thresh, base_active_weight, 1.0))

            # Left gripper closed (rare ~3.3%)
            w = np.maximum(w, np.where(a19[:, 14] < 0.0, left_close_weight, 1.0))

            # Gripper open<->close transitions on either hand (+/- radius frames)
            grip_bin = (a19[:, 14:16] < 0.0).astype(np.int8)
            toggles = np.where(np.any(grip_bin[1:] != grip_bin[:-1], axis=-1))[0] + 1
            for t_idx in toggles:
                lo = max(0, int(t_idx) - grip_toggle_radius)
                hi = min(n, int(t_idx) + grip_toggle_radius + 1)
                w[lo:hi] = np.maximum(w[lo:hi], grip_toggle_weight)

            chunks.append(w[::stride])

    weights = torch.from_numpy(np.concatenate(chunks, axis=0).astype(np.float32))
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"signature": sig, "weights": weights}, cp)
    return weights


class ECM2027AllEpisodesDataset(Dataset):
    """Random-access HDF5 dataset over all 900 episodes returning temporal multi-view windows + 89-D state + 19-D actions."""

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        cameras: List[str],
        state_key: str = "obs/joint_pos",
        action_key: str = "actions",
        chunk_size: int = 32,
        image_size: int = 224,
        sample_stride: int = 1,
        history_steps: int = 4,
        history_stride: int = 8,
        augment: bool = False,
        max_open_files: int = 64,
    ) -> None:
        self.entries = entries
        self.cameras = cameras
        self.state_key = state_key
        self.action_key = action_key
        self.chunk_size = int(chunk_size)
        self.image_size = int(image_size)
        self.history_steps = max(1, int(history_steps))
        self.history_stride = max(1, int(history_stride))
        self.augment = augment
        self.max_open_files = max_open_files
        self._init_a19 = default_init_action_19d_np()

        # Offsets ordered chronologically: e.g. [-24, -16, -8, 0]
        self.hist_offsets: Tuple[int, ...] = tuple(
            -(self.history_steps - 1 - k) * self.history_stride for k in range(self.history_steps)
        )

        self.resize = T.Resize((image_size, image_size), antialias=True)
        # Keep geometric RandomResizedCrop ONLY on head camera; ColorJitter-only on wrist cameras
        self.head_img_aug = (
            T.Compose(
                [
                    T.RandomResizedCrop(
                        image_size,
                        scale=(0.90, 1.0),
                        ratio=(0.95, 1.05),
                        antialias=True,
                    ),
                    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                ]
            )
            if augment
            else None
        )
        self.wrist_img_aug = (
            T.Compose(
                [
                    T.Resize((image_size, image_size), antialias=True),
                    T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.015),
                ]
            )
            if augment
            else None
        )

        self.samples: List[Tuple[int, int]] = []
        stride = max(1, int(sample_stride))
        for ep_idx, ep in enumerate(entries):
            t_len = int(ep["num_frames"])
            for t in range(0, t_len, stride):
                self.samples.append((ep_idx, t))

        self._handles: Dict[int, h5py.File] = {}
        self._handle_order: List[int] = []

    def _get_demo(self, ep_idx: int):
        if ep_idx in self._handles:
            self._handle_order.remove(ep_idx)
            self._handle_order.append(ep_idx)
        else:
            if len(self._handle_order) >= self.max_open_files:
                oldest = self._handle_order.pop(0)
                try:
                    self._handles[oldest].close()
                except Exception:
                    pass
                del self._handles[oldest]
            self._handles[ep_idx] = h5py.File(self.entries[ep_idx]["h5_path"], "r")
            self._handle_order.append(ep_idx)
        f = self._handles[ep_idx]
        return f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f

    def _load_cam_frame(self, obs_group: Any, cam: str, frame_idx: int, is_wrist: bool) -> torch.Tensor:
        raw = np.asarray(obs_group[cam][frame_idx], dtype=np.uint8)
        img = torch.from_numpy(raw).permute(2, 0, 1).float() / 255.0
        aug_fn = self.wrist_img_aug if is_wrist else self.head_img_aug
        if aug_fn is not None:
            img = aug_fn(img)
        else:
            img = self.resize(img)
        return img.clamp(0.0, 1.0)

    def _build_state_at(self, demo: Any, frame_idx: int) -> np.ndarray:
        jp_cur = extract_clean_joints_np(np.asarray(demo[self.state_key][frame_idx], dtype=np.float32))
        if frame_idx > 0:
            jp_prev = extract_clean_joints_np(np.asarray(demo[self.state_key][frame_idx - 1], dtype=np.float32))
            la19 = actions_raw_to_19d_np(np.asarray(demo[self.action_key][frame_idx - 1], dtype=np.float32))
        else:
            jp_prev = jp_cur
            la19 = self._init_a19
        return build_clean_state_89d_np(jp_cur, jp_prev, la19)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        demo = self._get_demo(ep_idx)
        obs = demo["obs"]
        t_len = int(self.entries[ep_idx]["num_frames"])

        # 1. Current frame t: all 3 cameras [3, 3, 224, 224]
        cur_imgs: List[torch.Tensor] = []
        for cam in self.cameras:
            is_wrist = ("hand" in cam) or ("wrist" in cam)
            cur_imgs.append(self._load_cam_frame(obs, cam, t, is_wrist=is_wrist))
        images = torch.stack(cur_imgs, dim=0)

        # 2. Temporal history window [t-24, t-16, t-8, t]
        hist_times = [max(0, t + off) for off in self.hist_offsets]
        head_cam = self.cameras[0]
        hist_head_list = [
            self._load_cam_frame(obs, head_cam, ht, is_wrist=False)
            for ht in hist_times[:-1]
        ]
        if hist_head_list:
            hist_head_images = torch.stack(hist_head_list, dim=0)  # [T-1, 3, 224, 224]
        else:
            hist_head_images = torch.empty((0, 3, self.image_size, self.image_size), dtype=torch.float32)

        state_seq_np = np.stack([self._build_state_at(demo, ht) for ht in hist_times], axis=0)  # [T, 89]
        state_seq = torch.from_numpy(state_seq_np)

        # 3. Native 19-D target action chunk [chunk_size, 19]
        end_t = min(t + self.chunk_size, t_len)
        act_raw = np.asarray(demo[self.action_key][t:end_t], dtype=np.float32)
        act_19 = actions_raw_to_19d_np(act_raw)
        if act_19.shape[0] < self.chunk_size:
            pad_n = self.chunk_size - act_19.shape[0]
            pad_tail = np.repeat(act_19[-1:], pad_n, axis=0)
            act_19 = np.concatenate([act_19, pad_tail], axis=0)
        actions_19d = torch.from_numpy(act_19)

        return {
            "images": images,
            "hist_head_images": hist_head_images,
            "state_seq": state_seq,
            "actions": actions_19d,
        }

    def __del__(self) -> None:
        for h in getattr(self, "_handles", {}).values():
            try:
                h.close()
            except Exception:
                pass
