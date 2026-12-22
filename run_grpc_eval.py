"""gRPC evaluation client connecting FearMambaIsaacSimPolicy to Isaac Sim env_server."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2
import grpc
import numpy as np

ECM_TRACK_REPO = Path("/mnt/B01819AF18197596/ecm2027_sim_track")
if ECM_TRACK_REPO.exists() and str(ECM_TRACK_REPO) not in sys.path:
    sys.path.insert(0, str(ECM_TRACK_REPO))

from robofinals.distributed import policy_v1_pb2 as pb  # noqa: E402
from robofinals.distributed.grpc_policy import PolicyClient  # noqa: E402

from .isaac_sim_policy import FearMambaIsaacSimPolicy  # noqa: E402


def pb_obs_to_dict(obs_pb: pb.Observation) -> dict:
    return {
        "policy": {
            "first_person_camera_rgb": np.frombuffer(obs_pb.first_person_camera_rgb, dtype=np.uint8)
            .reshape(480, 640, 3)
            .copy(),
            "left_hand_camera_rgb": np.frombuffer(obs_pb.left_hand_camera_rgb, dtype=np.uint8)
            .reshape(224, 224, 3)
            .copy(),
            "right_hand_camera_rgb": np.frombuffer(obs_pb.right_hand_camera_rgb, dtype=np.uint8)
            .reshape(224, 224, 3)
            .copy(),
            "joint_pos": np.frombuffer(obs_pb.joint_pos, dtype="<f4").copy(),
        }
    }


def render_3cam_hud(obs_dict: dict, step_idx: int, num_queries: int) -> np.ndarray:
    pol = obs_dict["policy"]
    head = cv2.resize(pol["first_person_camera_rgb"], (320, 240), interpolation=cv2.INTER_AREA)
    lw = cv2.resize(pol["left_hand_camera_rgb"], (320, 240), interpolation=cv2.INTER_AREA)
    rw = cv2.resize(pol["right_hand_camera_rgb"], (320, 240), interpolation=cv2.INTER_AREA)
    top = np.concatenate([head, lw, rw], axis=1)
    hud = np.zeros((44, top.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        hud,
        f"fear_mamba | Step {step_idx:05d} | Chunk Queries: {num_queries}",
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (80, 230, 120),
        2,
    )
    return cv2.cvtColor(np.vstack([top, hud]), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="gRPC client for FearMambaIsaacSimPolicy")
    parser.add_argument("--endpoint", type=str, default="127.0.0.1:50000")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--execute-steps", type=int, default=8)
    parser.add_argument("--num-flow-steps", type=int, default=10)
    parser.add_argument("--no-ema", action="store_true", help="Load raw trainable weights instead of EMA")
    parser.add_argument("--out-dir", type=str, default="./eval_grpc_logs")
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()

    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ckpt_stem = Path(args.checkpoint).stem

    policy = FearMambaIsaacSimPolicy(
        {
            "checkpoint": args.checkpoint,
            "use_ema": not args.no_ema,
            "execute_steps": args.execute_steps,
            "num_flow_steps": args.num_flow_steps,
        }
    )

    opts = [
        ("grpc.max_receive_message_length", 67108864),
        ("grpc.max_send_message_length", 67108864),
    ]
    channel = grpc.insecure_channel(args.endpoint, options=opts)
    print(f"[run_grpc_eval] connecting to {args.endpoint} ...", flush=True)
    grpc.channel_ready_future(channel).result(timeout=60)
    client = PolicyClient(channel)

    out_dir = Path(args.out_dir)
    if not args.no_record:
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        transition = client.get_observation(pb.Empty(), timeout=120)
        for ep in range(args.episodes):
            policy.reset_model()
            ep_suffix = "" if args.episodes == 1 else f"_ep{ep:02d}"
            base_name = f"{ckpt_stem}_{args.max_steps}steps{ep_suffix}"
            video_path = out_dir / f"{base_name}.mp4"
            meta_path = out_dir / f"{base_name}.json"

            writer = None
            t0 = time.perf_counter()
            steps = 0
            try:
                for _ in range(args.max_steps):
                    obs_dict = pb_obs_to_dict(transition.observations[0])
                    action = policy.get_action(obs_dict)
                    if not args.no_record:
                        frame = render_3cam_hud(obs_dict, steps, policy.num_queries)
                        if writer is None:
                            h_out, w_out = frame.shape[:2]
                            writer = cv2.VideoWriter(
                                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w_out, h_out)
                            )
                        writer.write(frame)

                    transition = client.step(
                        pb.ActionBatch(actions=[pb.Action(values=action.tolist())]),
                        timeout=120,
                    )
                    steps += 1
                    if steps % 100 == 0:
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[ep {ep} | step {steps}] fps={steps/max(elapsed, 1e-6):.2f} | "
                            f"queries={policy.num_queries}",
                            flush=True,
                        )
                    if transition.terminated[0] or transition.truncated[0]:
                        break
            finally:
                if writer is not None:
                    writer.release()

            elapsed = time.perf_counter() - t0
            if not args.no_record:
                with open(meta_path, "w") as f:
                    json.dump(
                        {
                            "timestamp": run_ts,
                            "checkpoint": args.checkpoint,
                            "use_ema": not args.no_ema,
                            "execute_steps": args.execute_steps,
                            "num_flow_steps": args.num_flow_steps,
                            "episode": ep,
                            "steps": steps,
                            "chunk_queries": policy.num_queries,
                            "fps": round(steps / max(elapsed, 1e-6), 2),
                            "video_file": str(video_path),
                        },
                        f,
                        indent=2,
                    )
                print(
                    f"[ep {ep} done] steps={steps} | fps={steps/max(elapsed, 1e-6):.2f}\n"
                    f"  video -> {video_path}\n"
                    f"  meta  -> {meta_path}",
                    flush=True,
                )
    finally:
        channel.close()


if __name__ == "__main__":
    main()
