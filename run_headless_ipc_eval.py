#!/usr/bin/env python3
"""Headless Closed-Loop Isaac Sim Evaluation Client for fear_mamba (Official ECM 2027 IPC).

Connects to robofinals env_server over multiprocessing IPC (127.0.0.1:50000, authkey=lightwheel),
runs FearMambaIsaacSimPolicy (EMA weights, receding-horizon action chunks), records 3-camera
H.264 MP4 video with HUD overlay, saves summary JSON, and pushes outputs to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import multiprocessing
from multiprocessing.managers import BaseManager, BaseProxy
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from .isaac_sim_policy import FearMambaIsaacSimPolicy

EXPOSED_METHODS = ("attach", "reset", "step", "get_metadata", "close")


def _tensors_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tensors_to_cpu(v) for v in obj)
    return obj


class EnvManager(BaseManager):
    def register_for_client(self) -> None:
        self.register("EnvService", exposed=EXPOSED_METHODS)


class RemoteEnv:
    @classmethod
    def make(cls, address: Tuple[str, int], authkey: bytes = b"lightwheel") -> "RemoteEnv":
        multiprocessing.current_process().authkey = authkey
        manager = EnvManager(address=address, authkey=authkey)
        manager.connect()
        manager.register_for_client()
        return cls(manager.EnvService())

    def __init__(self, service: Any) -> None:
        self._svc = service

    def attach(self, env_cfg: Any) -> Any:
        return self._svc.attach(env_cfg)

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        res = self._svc.reset(seed)
        if isinstance(res, tuple) and len(res) == 2:
            return res
        return res, {}

    def step(self, action: Any) -> Tuple[Any, Any, Any]:
        res = self._svc.step(_tensors_to_cpu(action))
        observation, _reward, terminated, truncated, _info = res[:5]
        return observation, terminated, truncated

    def close(self) -> Any:
        service = self._svc
        if service is None:
            return None
        try:
            return service.close()
        finally:
            if isinstance(service, BaseProxy):
                service._close.cancel()
                conn = getattr(service._tls, "connection", None)
                if conn is not None:
                    conn.close()
                    del service._tls.connection
            self._svc = None


def _to_rgb_uint8(arr: Any) -> np.ndarray:
    if torch.is_tensor(arr):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if arr.max() <= 1.05:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def extract_cams_for_video(obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
    pol = obs.get("policy", obs)
    cams: Dict[str, np.ndarray] = {}
    for k, v in pol.items():
        kl = k.lower()
        if "first_person" in kl and "rgb" in kl and "first_person" not in cams:
            cams["first_person"] = _to_rgb_uint8(v)
        elif "left_hand" in kl and "rgb" in kl and "left_hand" not in cams:
            cams["left_hand"] = _to_rgb_uint8(v)
        elif "right_hand" in kl and "rgb" in kl and "right_hand" not in cams:
            cams["right_hand"] = _to_rgb_uint8(v)
    for k, v in pol.items():
        kl = k.lower()
        if "first_person" in kl and "first_person" not in cams and isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim >= 3:
            cams["first_person"] = _to_rgb_uint8(v)
        elif "left_hand" in kl and "left_hand" not in cams and isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim >= 3:
            cams["left_hand"] = _to_rgb_uint8(v)
        elif "right_hand" in kl and "right_hand" not in cams and isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim >= 3:
            cams["right_hand"] = _to_rgb_uint8(v)
    return cams


def render_eval_frame(
    cams: Dict[str, np.ndarray],
    step: int,
    queries: int,
    label: str,
    action: np.ndarray,
) -> np.ndarray:
    head = cv2.resize(cams.get("first_person", np.zeros((240, 320, 3), dtype=np.uint8)), (320, 240), interpolation=cv2.INTER_AREA)
    lw = cv2.resize(cams.get("left_hand", np.zeros((240, 320, 3), dtype=np.uint8)), (320, 240), interpolation=cv2.INTER_AREA)
    rw = cv2.resize(cams.get("right_hand", np.zeros((240, 320, 3), dtype=np.uint8)), (320, 240), interpolation=cv2.INTER_AREA)
    top = np.concatenate([head, lw, rw], axis=1)
    hud = np.zeros((56, top.shape[1], 3), dtype=np.uint8)
    g_str = f"L:{'OPEN' if action[14] > 0 else 'CLOSED'} R:{'OPEN' if action[15] > 0 else 'CLOSED'}"
    cv2.putText(
        hud,
        f"fear_mamba ({label}) | Step {step:05d} | Queries: {queries}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (80, 240, 130),
        2,
    )
    base_str = (
        f"vx={action[16]:.2f}, vy={action[17]:.2f}, wz={action[18]:.2f}"
        if len(action) == 19
        else ", ".join(f"{x:.2f}" for x in action[16:])
    )
    cv2.putText(
        hud,
        f"Grippers: [{g_str}] | Base: [{base_str}]",
        (10, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 210, 255),
        1,
    )
    return cv2.cvtColor(np.vstack([top, hud]), cv2.COLOR_RGB2BGR)


def encode_h264(raw_mp4: Path, h264_mp4: Path) -> Path:
    if raw_mp4.exists() and raw_mp4.stat().st_size > 0:
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_mp4),
                    "-c:v",
                    "libx264",
                    "-profile:v",
                    "high",
                    "-level",
                    "4.0",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "20",
                    "-movflags",
                    "+faststart",
                    str(h264_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raw_mp4.unlink(missing_ok=True)
            os.chmod(h264_mp4, 0o666)
            print(f"[headless_eval] Encoded H.264 MP4 -> {h264_mp4} ({h264_mp4.stat().st_size / (1024 ** 2):.2f} MB)", flush=True)
            return h264_mp4
        os.chmod(raw_mp4, 0o666)
        return raw_mp4
    return h264_mp4


def upload_to_hf(files: list[Tuple[Path, str]], repo_id: str) -> None:
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token) if token else HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        for local_path, remote_path in files:
            if not local_path.exists():
                print(f"[HF Upload WARNING] Missing file, skipping: {local_path}", flush=True)
                continue
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload eval artifact {remote_path}",
            )
            print(f"[HF Upload] Pushed {local_path.name} -> {repo_id}/{remote_path}", flush=True)
    except Exception as exc:
        print(f"[HF Upload WARNING] Eval upload failed: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Isaac Sim IPC Evaluation for fear_mamba")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50000)
    parser.add_argument("--authkey", type=str, default="lightwheel")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--execute-steps", type=int, default=8)
    parser.add_argument("--num-flow-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--out-dir", type=str, default="/home/zozo/fear_mamba/eval_results")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--hf-repo-id", type=str, default="Gogul99/ecm_2027world")
    parser.add_argument("--disable-hf-push", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    label = args.label or Path(args.checkpoint).stem

    print(f"[headless_eval] Loading FearMambaIsaacSimPolicy from '{args.checkpoint}'...", flush=True)
    policy = FearMambaIsaacSimPolicy(
        {
            "checkpoint": args.checkpoint,
            "use_ema": not args.no_ema,
            "execute_steps": args.execute_steps,
            "num_flow_steps": args.num_flow_steps,
        }
    )

    print(f"[headless_eval] Connecting to Isaac Sim IPC at {args.host}:{args.port}...", flush=True)
    env: Optional[RemoteEnv] = None
    for attempt in range(90):
        try:
            env = RemoteEnv.make((args.host, args.port), authkey=args.authkey.encode())
            break
        except Exception as exc:
            if attempt % 5 == 0:
                print(f"  waiting for Isaac Sim IPC server ({attempt}/90): {exc}", flush=True)
            time.sleep(2.0)
    if env is None:
        raise RuntimeError("Could not connect to Isaac Sim IPC server within 180s")

    env_cfg = SimpleNamespace(
        task="ChamberServiceTask",
        scene_backend="local",
        task_backend="local",
        robot="Galbot-Mobile",
        layout="/workspace/robofinals/robofinals/data/assets/Scene/scene04_1.usd",
        enable_full_local_scene=True,
        enable_cameras=True,
        physics_backend="physx",
        device="cpu",
        num_envs=1,
        rl=None,
        robot_scale=1.0,
        disable_fabric=False,
        first_person_view=False,
        usd_simplify=False,
        video=False,
        for_rl=False,
        variant="Visual",
        concatenate_terms=False,
        distributed=False,
        execute_mode="eval",
        seed=args.seed,
        sources=[],
        object_projects=[],
        replay_cfgs={"add_camera_to_observation": True},
        init_robot_base_pos=None,
        init_robot_base_ori=None,
    )

    raw_mp4 = out_dir / f"fear_mamba_{label}_{run_ts}_raw.mp4"
    h264_mp4 = out_dir / f"fear_mamba_{label}_{run_ts}.mp4"
    meta_path = out_dir / f"fear_mamba_{label}_{run_ts}.json"

    writer = None
    steps = 0
    terminated_flag = False
    truncated_flag = False
    t0 = time.perf_counter()

    try:
        print("[headless_eval] Attaching ChamberServiceTask...", flush=True)
        meta = env.attach(env_cfg)
        print(f"[headless_eval] Attached! Metadata: {meta}", flush=True)

        obs, _ = env.reset(seed=args.seed)
        policy.reset_model()
        t0 = time.perf_counter()

        for step in range(args.max_steps):
            action = policy.get_action(obs)
            cams = extract_cams_for_video(obs)
            frame_bgr = render_eval_frame(cams, step, policy.num_queries, label, action)
            if writer is None:
                h_out, w_out = frame_bgr.shape[:2]
                writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w_out, h_out))
            writer.write(frame_bgr)

            act_batch = torch.from_numpy(action).unsqueeze(0)
            obs, terminated, truncated = env.step(act_batch)
            steps = step + 1

            term_val = bool(terminated.any()) if hasattr(terminated, "any") else bool(terminated)
            trunc_val = bool(truncated.any()) if hasattr(truncated, "any") else bool(truncated)

            if steps == 1 or steps % 200 == 0:
                elapsed = max(1e-6, time.perf_counter() - t0)
                print(
                    f"[headless_eval][{label}] step={steps:05d}/{args.max_steps} | "
                    f"fps={steps / elapsed:.2f} | queries={policy.num_queries}",
                    flush=True,
                )
            if term_val or trunc_val:
                terminated_flag = term_val
                truncated_flag = trunc_val
                print(
                    f"[headless_eval][{label}] Episode finished at step {steps}: "
                    f"terminated={term_val}, truncated={trunc_val}",
                    flush=True,
                )
                break
    finally:
        elapsed = time.perf_counter() - t0
        if writer is not None:
            writer.release()
        final_video = encode_h264(raw_mp4, h264_mp4)
        summary = {
            "timestamp": run_ts,
            "checkpoint": args.checkpoint,
            "label": label,
            "use_ema": not args.no_ema,
            "execute_steps": args.execute_steps,
            "num_flow_steps": args.num_flow_steps,
            "seed": args.seed,
            "steps": steps,
            "chunk_queries": policy.num_queries,
            "elapsed_sec": round(elapsed, 2),
            "fps": round(steps / max(elapsed, 1e-6), 2),
            "terminated": terminated_flag,
            "truncated": truncated_flag,
            "video": str(final_video),
        }
        meta_path.write_text(json.dumps(summary, indent=2) + "\n")
        os.chmod(meta_path, 0o666)
        print(f"[headless_eval] Saved summary -> {meta_path}", flush=True)

        try:
            print("[headless_eval] Closing simulator cleanly so official metrics JSON is written...", flush=True)
            env.close()
        except Exception as exc:
            print(f"[headless_eval][WARN] env.close(): {exc}", flush=True)

        if not args.disable_hf_push and args.hf_repo_id:
            upload_to_hf(
                [
                    (final_video, f"eval/{final_video.name}"),
                    (meta_path, f"eval/{meta_path.name}"),
                ],
                repo_id=args.hf_repo_id,
            )


if __name__ == "__main__":
    main()
