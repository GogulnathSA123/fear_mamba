"""Direct 900-episode HDF5 dataset for fear_mamba (no stage classifier / no latent cache required)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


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
    state_dim: int = 77,
    action_dim: int = 20,
) -> Dict[str, torch.Tensor]:
    """Compute exact running mean/std over all training episodes (cached on disk)."""
    sig = hashlib.sha256(
        "\n".join(sorted(e["h5_path"] for e in train_entries)).encode("utf-8")
    ).hexdigest()[:16]

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            saved = torch.load(cp, map_location="cpu", weights_only=False)
            if saved.get("signature") == sig and saved["state_mean"].numel() == state_dim:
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

    for ep in train_entries:
        with h5py.File(ep["h5_path"], "r") as f:
            demo = f["data/demo_0"] if "data" in f and "demo_0" in f["data"] else f
            st = np.asarray(demo[state_key], dtype=np.float64)
            ac = np.asarray(demo[action_key], dtype=np.float64)
            if st.shape[-1] < state_dim:
                st = np.pad(st, ((0, 0), (0, state_dim - st.shape[-1])))
            elif st.shape[-1] > state_dim:
                st = st[:, :state_dim]
            if ac.shape[-1] < action_dim:
                ac = np.pad(ac, ((0, 0), (0, action_dim - ac.shape[-1])))
            elif ac.shape[-1] > action_dim:
                ac = ac[:, :action_dim]
            n = min(st.shape[0], ac.shape[0])
            s_sum += st[:n].sum(axis=0)
            s_sq += (st[:n] ** 2).sum(axis=0)
            a_sum += ac[:n].sum(axis=0)
            a_sq += (ac[:n] ** 2).sum(axis=0)
            total_n += n

    total_n = max(1, total_n)
    s_mean = s_sum / total_n
    s_var = np.maximum(s_sq / total_n - s_mean ** 2, 1e-8)
    a_mean = a_sum / total_n
    a_var = np.maximum(a_sq / total_n - a_mean ** 2, 1e-8)

    stats = {
        "state_mean": torch.from_numpy(s_mean.astype(np.float32)),
        "state_std": torch.clamp(torch.from_numpy(np.sqrt(s_var).astype(np.float32)), min=1e-4),
        "action_mean": torch.from_numpy(a_mean.astype(np.float32)),
        "action_std": torch.clamp(torch.from_numpy(np.sqrt(a_var).astype(np.float32)), min=1e-4),
    }
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**stats, "signature": sig, "num_frames": total_n}, cp)
    return stats


class ECM2027AllEpisodesDataset(Dataset):
    """Random-access HDF5 dataset over all 900 episodes returning (3x224x224 RGB in [0,1], state[77], actions[H,20])."""

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        cameras: List[str],
        state_key: str = "obs/joint_pos",
        action_key: str = "actions",
        state_dim: int = 77,
        action_dim: int = 20,
        chunk_size: int = 16,
        image_size: int = 224,
        sample_stride: int = 3,
        augment: bool = False,
        max_open_files: int = 64,
    ) -> None:
        self.entries = entries
        self.cameras = cameras
        self.state_key = state_key
        self.action_key = action_key
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.augment = augment
        self.max_open_files = max_open_files

        self.resize = T.Resize((image_size, image_size), antialias=True)
        # Keep geometric RandomResizedCrop ONLY on the head camera; preserve exact pixel-to-finger
        # alignment on wrist cameras (ColorJitter only) for millimeter handle-grasp precision.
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
        for ep_idx, ep in enumerate(entries):
            t_len = int(ep["num_frames"])
            for t in range(0, t_len, max(1, sample_stride)):
                self.samples.append((ep_idx, t))

        # Per-worker bounded LRU handle cache to avoid exhausting OS file descriptors across 900 HDF5 files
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

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        demo = self._get_demo(ep_idx)
        obs = demo["obs"]
        t_len = int(self.entries[ep_idx]["num_frames"])

        imgs: List[torch.Tensor] = []
        for cam in self.cameras:
            raw = np.asarray(obs[cam][t], dtype=np.uint8)
            img = torch.from_numpy(raw).permute(2, 0, 1).float() / 255.0
            is_wrist = ("hand" in cam) or ("wrist" in cam)
            aug_fn = self.wrist_img_aug if is_wrist else self.head_img_aug
            if aug_fn is not None:
                img = aug_fn(img)
            else:
                img = self.resize(img)
            imgs.append(img.clamp(0.0, 1.0))
        images = torch.stack(imgs, dim=0)  # [3, 3, 224, 224] in [0, 1]

        st_arr = np.asarray(demo[self.state_key][t], dtype=np.float32)
        if st_arr.shape[0] < self.state_dim:
            st_arr = np.pad(st_arr, (0, self.state_dim - st_arr.shape[0]))
        elif st_arr.shape[0] > self.state_dim:
            st_arr = st_arr[: self.state_dim]
        state = torch.from_numpy(st_arr)

        end_t = min(t + self.chunk_size, t_len)
        act_slice = np.asarray(demo[self.action_key][t:end_t], dtype=np.float32)
        if act_slice.shape[-1] < self.action_dim:
            act_slice = np.pad(act_slice, ((0, 0), (0, self.action_dim - act_slice.shape[-1])))
        elif act_slice.shape[-1] > self.action_dim:
            act_slice = act_slice[:, : self.action_dim]
        if act_slice.shape[0] < self.chunk_size:
            pad_n = self.chunk_size - act_slice.shape[0]
            pad_tail = np.repeat(act_slice[-1:], pad_n, axis=0)
            act_slice = np.concatenate([act_slice, pad_tail], axis=0)
        actions = torch.from_numpy(act_slice)

        return {
            "images": images,
            "state": state,
            "actions": actions,
        }

    def __del__(self) -> None:
        for h in getattr(self, "_handles", {}).values():
            try:
                h.close()
            except Exception:
                pass
