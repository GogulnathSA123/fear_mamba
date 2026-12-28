"""RTX 5090 (32 GB VRAM) training pipeline for fear_mamba across all 900 HDF5 episodes.

Features:
- Trainable-only checkpoints (~1.1 GB, excludes frozen DINOv3 ViT-H+/16 & frozen 4-bit BAGEL base)
- EMA (decay=0.999) for smooth flow-matching closed-loop rollouts
- Atomic temp-file + os.replace saves:
    * latest_resume.pt (overwritten every 2,500 steps with optimizer/scheduler/RNG)
    * best_val.pt (lowest EMA validation flow-matching loss)
    * step_015000.pt, step_030000.pt, ... (permanent milestones every 15,000 steps)
- Loss-saturation early stopping (after min_steps=15,000, stops if EMA val_loss saturates)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import queue
import random
import signal
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

try:
    import wandb  # type: ignore[import-not-found]
except ImportError:
    wandb = None

try:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]
except ImportError:
    HfApi = None

from .dataset_all_900 import (
    ECM2027AllEpisodesDataset,
    compute_or_load_norm_stats,
    discover_all_hdf5_episodes,
    split_episodes,
)
from .model_pi05_bagel import FearMambaPolicy


class ModelEMA:
    """Exponential Moving Average over trainable parameters only (stored in fp32 on CPU/GPU)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        # Warm up decay early in training so EMA tracks quickly from random init
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(eff_decay).add_(p.detach().float(), alpha=1.0 - eff_decay)

    @contextmanager
    def applied_to(self, model: torch.nn.Module) -> Iterator[None]:
        backup: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            for name, p in model.named_parameters():
                if name in backup:
                    p.data.copy_(backup[name])

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().to(torch.bfloat16) for k, v in self.shadow.items()}

    def load_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=torch.float32))


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


class HFCheckpointUploader:
    """Asynchronous, non-fatal Hugging Face Hub uploader for checkpoints and training logs."""

    def __init__(self, repo_id: str, private: bool = True, enabled: bool = True) -> None:
        self.repo_id = repo_id
        self.private = private
        self.enabled = bool(enabled and repo_id)
        self._api: Any = None
        self._queue: "queue.Queue[Optional[Tuple[Path, str, str]]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

        if not self.enabled:
            return
        if HfApi is None:
            print("[HF Upload WARNING] huggingface_hub is not installed; disabling HF push.", flush=True)
            self.enabled = False
            return

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self._api = HfApi(token=token) if token else HfApi()
        try:
            self._api.create_repo(
                repo_id=self.repo_id,
                repo_type="model",
                private=self.private,
                exist_ok=True,
            )
            print(
                f"[HF Upload] Ready -> https://huggingface.co/{self.repo_id} (private={self.private})",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[HF Upload WARNING] create_repo({self.repo_id}) failed ({exc}); "
                "will still retry when uploading checkpoints.",
                flush=True,
            )

        self._thread = threading.Thread(target=self._worker, name="hf-uploader", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            local_path, path_in_repo, commit_message = item
            try:
                if not local_path.exists():
                    print(f"[HF Upload WARNING] File missing, skipping: {local_path}", flush=True)
                else:
                    self._api.upload_file(
                        path_or_fileobj=str(local_path),
                        path_in_repo=path_in_repo,
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=commit_message,
                    )
                    print(
                        f"[HF Upload] Pushed {local_path.name} -> {self.repo_id}/{path_in_repo}",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[HF Upload WARNING] Failed uploading {local_path} -> {self.repo_id}/{path_in_repo}: {exc}",
                    flush=True,
                )
            finally:
                self._queue.task_done()

    def enqueue(self, local_path: Path, path_in_repo: str, commit_message: str) -> None:
        if not self.enabled or self._thread is None:
            return
        self._queue.put((Path(local_path), path_in_repo, commit_message))

    def flush_and_close(self) -> None:
        if not self.enabled or self._thread is None:
            return
        print("[HF Upload] Waiting for pending uploads to finish...", flush=True)
        self._queue.put(None)
        self._thread.join()
        print("[HF Upload] All pending uploads finished.", flush=True)


def _make_lr_lambda(warmup_steps: int, total_steps: int, min_ratio: float = 0.05):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


def _build_optimizer(model: FearMambaPolicy, tcfg: Dict[str, Any]):
    base_lr = float(tcfg["learning_rate"])
    bagel_lr = float(tcfg.get("bagel_lora_lr", base_lr * 0.33))
    wd = float(tcfg["weight_decay"])

    bagel_params: List[torch.nn.Parameter] = []
    other_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("world_model."):
            bagel_params.append(p)
        else:
            other_params.append(p)

    groups = [{"params": other_params, "lr": base_lr, "weight_decay": wd}]
    if bagel_params:
        groups.append({"params": bagel_params, "lr": bagel_lr, "weight_decay": wd})

    if bool(tcfg.get("use_8bit_adamw", True)) and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            print("[train_rtx5090] Using bitsandbytes AdamW8bit.", flush=True)
            return bnb.optim.AdamW8bit(groups)
        except Exception as exc:
            print(f"[train_rtx5090] Falling back to torch.optim.AdamW ({exc}).", flush=True)

    return torch.optim.AdamW(groups)


@torch.no_grad()
def evaluate_validation(
    model: FearMambaPolicy,
    ema: ModelEMA,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    max_batches: int = 100,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {"total": 0.0, "fm_xyz": 0.0, "fm_quat": 0.0, "fm_grip": 0.0, "fm_base": 0.0}
    n_batches = 0
    with ema.applied_to(model):
        for batch in val_loader:
            if n_batches >= max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, metrics = model.forward_loss(images, state, actions, state_noise_std=0.0)
            for k in totals:
                totals[k] += metrics[k]
            n_batches += 1
    model.train()
    denom = max(1, n_batches)
    return {k: v / denom for k, v in totals.items()}


def _build_inference_payload(
    model: FearMambaPolicy,
    ema: ModelEMA,
    cfg: Dict[str, Any],
    step: int,
    val_loss: float,
) -> Dict[str, Any]:
    return {
        "global_step": step,
        "val_loss": val_loss,
        "config": cfg,
        "norm_stats": {
            "state_mean": model.state_mean.detach().cpu(),
            "state_std": model.state_std.detach().cpu(),
            "action_mean": model.action_mean.detach().cpu(),
            "action_std": model.action_std.detach().cpu(),
        },
        "trainable_state_dict": model.trainable_state_dict(),
        "ema_state_dict": ema.state_dict(),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fear_mamba on RTX 5090 across all 900 episodes")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config.yaml"))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to latest_resume.pt")
    parser.add_argument("--disable-bagel", action="store_true", help="Disable BAGEL world model (fast debug)")
    parser.add_argument("--mock-backbones", action="store_true", help="Use lightweight mock backbones for smoke tests")
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Hugging Face model repo ID to push checkpoints")
    parser.add_argument("--hf-private", dest="hf_private", action="store_true", default=None)
    parser.add_argument("--no-hf-private", dest="hf_private", action="store_false")
    parser.add_argument("--disable-hf-push", action="store_true", help="Disable pushing checkpoints to Hugging Face")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault("wandb", {})
    cfg.setdefault("huggingface", {})

    if args.data_dir:
        cfg["paths"]["data_dir"] = args.data_dir
    if args.save_dir:
        cfg["paths"]["save_dir"] = args.save_dir
    if args.disable_bagel:
        cfg["model"]["use_bagel"] = False
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum
    if args.wandb_mode is not None:
        cfg["wandb"]["mode"] = args.wandb_mode
    elif os.environ.get("WANDB_MODE"):
        cfg["wandb"]["mode"] = os.environ["WANDB_MODE"]
    if args.wandb_project is not None:
        cfg["wandb"]["project"] = args.wandb_project
    elif os.environ.get("WANDB_PROJECT"):
        cfg["wandb"]["project"] = os.environ["WANDB_PROJECT"]
    if args.wandb_entity is not None:
        cfg["wandb"]["entity"] = args.wandb_entity
    elif os.environ.get("WANDB_ENTITY"):
        cfg["wandb"]["entity"] = os.environ["WANDB_ENTITY"]

    if args.hf_repo_id is not None:
        cfg["huggingface"]["repo_id"] = args.hf_repo_id
    elif os.environ.get("HF_REPO_ID"):
        cfg["huggingface"]["repo_id"] = os.environ["HF_REPO_ID"]
    if args.hf_private is not None:
        cfg["huggingface"]["private"] = args.hf_private
    elif os.environ.get("HF_PRIVATE") is not None:
        cfg["huggingface"]["private"] = os.environ["HF_PRIVATE"].lower() not in ("0", "false", "no")
    if args.disable_hf_push or args.mock_backbones:
        cfg["huggingface"]["enabled"] = False
    elif os.environ.get("HF_PUSH") is not None:
        cfg["huggingface"]["enabled"] = os.environ["HF_PUSH"].lower() not in ("0", "false", "no")

    tcfg = cfg["training"]
    dcfg = cfg["dataset"]
    mcfg = cfg["model"]
    save_dir = Path(cfg["paths"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    _seed_everything(int(dcfg.get("split_seed", 42)))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # 1. Discover all 900 HDF5 episodes directly
    episodes = discover_all_hdf5_episodes(
        data_dir=cfg["paths"]["data_dir"],
        cameras=list(dcfg["cameras"]),
        state_key=dcfg["state_key"],
        action_key=dcfg["action_key"],
        max_episodes=args.max_episodes,
    )
    train_eps, val_eps = split_episodes(
        episodes,
        val_ratio=float(dcfg.get("val_ratio", 0.10)),
        seed=int(dcfg.get("split_seed", 42)),
    )
    print(f"[train_rtx5090] Discovered {len(episodes)} episodes -> train={len(train_eps)}, val={len(val_eps)}", flush=True)

    norm_stats = compute_or_load_norm_stats(
        train_entries=train_eps,
        cache_path=cfg["paths"].get("norm_stats_cache"),
        state_key=dcfg["state_key"],
        action_key=dcfg["action_key"],
        state_dim=int(mcfg["state_dim"]),
        action_dim=int(mcfg["action_dim"]),
    )

    train_ds = ECM2027AllEpisodesDataset(
        entries=train_eps,
        cameras=list(dcfg["cameras"]),
        state_key=dcfg["state_key"],
        action_key=dcfg["action_key"],
        state_dim=int(mcfg["state_dim"]),
        action_dim=int(mcfg["action_dim"]),
        chunk_size=int(mcfg["chunk_size"]),
        image_size=int(dcfg["image_size"]),
        sample_stride=int(dcfg.get("sample_stride", 3)),
        augment=bool(dcfg.get("augment", True)),
    )
    val_ds = ECM2027AllEpisodesDataset(
        entries=val_eps,
        cameras=list(dcfg["cameras"]),
        state_key=dcfg["state_key"],
        action_key=dcfg["action_key"],
        state_dim=int(mcfg["state_dim"]),
        action_dim=int(mcfg["action_dim"]),
        chunk_size=int(mcfg["chunk_size"]),
        image_size=int(dcfg["image_size"]),
        sample_stride=int(dcfg.get("sample_stride", 3)),
        augment=False,
    )

    batch_size = int(tcfg["batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    num_workers = int(tcfg.get("num_workers", 8))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=bool(tcfg.get("pin_memory", True)),
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(1, num_workers // 2) if num_workers > 0 else 0,
        pin_memory=bool(tcfg.get("pin_memory", True)),
        drop_last=False,
    )
    print(f"[train_rtx5090] train_samples={len(train_ds)}, val_samples={len(val_ds)}", flush=True)

    # 2. Build Model + EMA + Optimizer + Scheduler
    model = FearMambaPolicy(cfg, mock_backbones=args.mock_backbones).to(device)
    model.set_norm_stats(norm_stats)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[train_rtx5090] Parameters: trainable={n_trainable/1e6:.2f}M / total={n_total/1e6:.2f}M "
        f"(bf16={use_bf16})",
        flush=True,
    )

    ema = ModelEMA(model, decay=float(tcfg.get("ema_decay", 0.999)))
    optimizer = _build_optimizer(model, tcfg)
    max_steps = int(tcfg["max_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(
            warmup_steps=int(tcfg["warmup_steps"]),
            total_steps=max_steps,
            min_ratio=float(tcfg.get("min_lr_ratio", 0.05)),
        ),
    )

    global_step = 0
    best_val_loss = float("inf")
    no_improve_evals = 0

    if args.resume:
        ckpt_r = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt_r["trainable_state_dict"])
        ema.load_state_dict(ckpt_r["ema_state_dict"])
        optimizer.load_state_dict(ckpt_r["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt_r["scheduler_state_dict"])
        global_step = int(ckpt_r["global_step"])
        best_val_loss = float(ckpt_r.get("best_val_loss", float("inf")))
        no_improve_evals = int(ckpt_r.get("no_improve_evals", 0))
        print(
            f"[train_rtx5090] Resumed from {args.resume} at step={global_step}, best_val={best_val_loss:.6f}",
            flush=True,
        )

    if bool(tcfg.get("compile_modules", False)) and device.type == "cuda" and not args.mock_backbones:
        try:
            print("[train_rtx5090] Compiling vision backbone, high_level encoder, and action_expert layers in-place...", flush=True)
            model.vision.backbone.compile()
            model.high_level.compile()
            for layer in model.action_expert.layers:
                layer.compile()
        except Exception as exc:
            print(f"[train_rtx5090] Skipping torch.compile ({exc}).", flush=True)

    # 3. Logging (CSV + W&B + Hugging Face Hub checkpoint uploader)
    hf_cfg = cfg.get("huggingface", {})
    hf_uploader = HFCheckpointUploader(
        repo_id=str(hf_cfg.get("repo_id") or ""),
        private=bool(hf_cfg.get("private", True)),
        enabled=bool(hf_cfg.get("enabled", False)),
    )
    push_every_ckpt = bool(hf_cfg.get("push_every_checkpoint", True))
    hf_uploader.enqueue(Path(args.config), "config.yaml", "Upload training config.yaml")
    norm_cache = cfg["paths"].get("norm_stats_cache")
    if norm_cache and Path(norm_cache).exists():
        hf_uploader.enqueue(Path(norm_cache), f"checkpoints/{Path(norm_cache).name}", "Upload normalization stats")

    wb_mode = cfg.get("wandb", {}).get("mode", "online")
    wb_run = None
    if wandb is not None and wb_mode != "disabled":
        run_name = (
            args.wandb_run_name
            or os.environ.get("WANDB_RUN_NAME")
            or f"fear_mamba_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        wb_kwargs: Dict[str, Any] = {
            "project": cfg.get("wandb", {}).get("project", "ecm_2027world"),
            "name": run_name,
            "mode": wb_mode,
            "config": cfg,
        }
        wb_entity = cfg.get("wandb", {}).get("entity")
        if wb_entity:
            wb_kwargs["entity"] = wb_entity
        wb_run = wandb.init(**wb_kwargs)

    log_csv = save_dir / "train_metrics.csv"
    if not log_csv.exists():
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_loss", "lr", "vram_gb", "sec_per_step"])

    # Handle SIGTERM gracefully (e.g., orbit preemption / stop) so resume checkpoint & uploads flush cleanly
    sigterm_received = False

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        sigterm_received = True
        print(f"\n[Signal {signum}] Graceful shutdown requested; saving resume checkpoint after current step...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    # 4. Main Training Loop
    eval_every = int(tcfg.get("eval_every_steps", 2500))
    eval_max_batches = int(tcfg.get("eval_max_batches", 100))
    resume_every = int(tcfg.get("resume_save_every_steps", 2500))
    milestone_every = int(tcfg.get("milestone_every_steps", 15000))
    es_min_steps = int(tcfg.get("early_stop_min_steps", 15000))
    es_patience = int(tcfg.get("early_stop_patience", 4))
    es_min_delta = float(tcfg.get("early_stop_min_delta", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    state_noise_std = float(tcfg.get("state_noise_std", 0.015))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    data_iter = iter(train_loader)
    pbar = tqdm(total=max_steps, initial=global_step, desc="Training fear_mamba")
    stopped_early = False

    try:
        while global_step < max_steps:
            t0 = time.perf_counter()
            acc_metrics = {"total": 0.0, "fm_xyz": 0.0, "fm_quat": 0.0, "fm_grip": 0.0, "fm_base": 0.0}

            for _ in range(grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                images = batch["images"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, m = model.forward_loss(images, state, actions, state_noise_std=state_noise_std)
                    (loss / grad_accum).backward()

                for k in acc_metrics:
                    acc_metrics[k] += m[k] / grad_accum

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            ema.update(model, global_step)
            dt = time.perf_counter() - t0
            lr_now = scheduler.get_last_lr()[0]
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

            pbar.update(1)
            pbar.set_postfix(loss=f"{acc_metrics['total']:.4f}", lr=f"{lr_now:.2e}", vram=f"{vram_gb:.1f}G")

            if wb_run is not None and (global_step % 25 == 0 or global_step == 1):
                wb_run.log(
                    {
                        "train/loss": acc_metrics["total"],
                        "train/fm_xyz": acc_metrics["fm_xyz"],
                        "train/fm_quat": acc_metrics["fm_quat"],
                        "train/fm_grip": acc_metrics["fm_grip"],
                        "train/fm_base": acc_metrics["fm_base"],
                        "train/lr": lr_now,
                        "sys/vram_gb": vram_gb,
                        "sys/sec_per_step": dt,
                    },
                    step=global_step,
                )

            val_loss_logged: Optional[float] = None
            if global_step % eval_every == 0 or global_step == max_steps:
                val_m = evaluate_validation(
                    model, ema, val_loader, device, use_bf16=use_bf16, max_batches=eval_max_batches
                )
                val_loss = val_m["total"]
                val_loss_logged = val_loss
                print(
                    f"\n[Eval step={global_step}] val_loss={val_loss:.5f} | "
                    f"xyz={val_m['fm_xyz']:.5f} quat={val_m['fm_quat']:.5f} "
                    f"grip={val_m['fm_grip']:.5f} base={val_m['fm_base']:.5f}",
                    flush=True,
                )
                if wb_run is not None:
                    wb_run.log({f"val/{k}": v for k, v in val_m.items()}, step=global_step)

                with open(log_csv, "a", newline="") as f:
                    csv.writer(f).writerow([global_step, acc_metrics["total"], val_loss, lr_now, vram_gb, dt])
                if push_every_ckpt:
                    hf_uploader.enqueue(log_csv, "checkpoints/train_metrics.csv", f"Update train_metrics.csv at step {global_step}")

                if val_loss < best_val_loss - es_min_delta:
                    best_val_loss = val_loss
                    no_improve_evals = 0
                    best_path = save_dir / "best_val.pt"
                    best_payload = _build_inference_payload(model, ema, cfg, global_step, val_loss)
                    _atomic_torch_save(best_payload, best_path)
                    print(f"[Checkpoint] New best_val.pt saved (val_loss={best_val_loss:.5f}).", flush=True)
                    if push_every_ckpt:
                        hf_uploader.enqueue(
                            best_path,
                            "checkpoints/best_val.pt",
                            f"Update best_val.pt (step={global_step}, val_loss={best_val_loss:.5f})",
                        )
                elif global_step >= es_min_steps:
                    no_improve_evals += 1
                    print(
                        f"[EarlyStop] No val improvement ({no_improve_evals}/{es_patience}) "
                        f"best={best_val_loss:.5f} vs cur={val_loss:.5f}",
                        flush=True,
                    )
                    if no_improve_evals >= es_patience:
                        stopped_early = True

            # Permanent milestone snapshot every 15,000 steps
            if global_step % milestone_every == 0:
                ms_path = save_dir / f"step_{global_step:06d}.pt"
                ms_payload = _build_inference_payload(
                    model, ema, cfg, global_step, val_loss_logged if val_loss_logged is not None else best_val_loss
                )
                _atomic_torch_save(ms_payload, ms_path)
                print(f"[Checkpoint] Permanent milestone saved -> {ms_path}", flush=True)
                if push_every_ckpt:
                    hf_uploader.enqueue(
                        ms_path,
                        f"checkpoints/{ms_path.name}",
                        f"Add milestone checkpoint {ms_path.name}",
                    )

            # Overwritten atomic resume checkpoint every 2,500 steps (or on early stop / SIGTERM / final)
            if global_step % resume_every == 0 or stopped_early or sigterm_received or global_step == max_steps:
                resume_path = save_dir / "latest_resume.pt"
                resume_payload = _build_inference_payload(
                    model, ema, cfg, global_step, val_loss_logged if val_loss_logged is not None else best_val_loss
                )
                resume_payload.update(
                    {
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_val_loss": best_val_loss,
                        "no_improve_evals": no_improve_evals,
                    }
                )
                _atomic_torch_save(resume_payload, resume_path)
                if push_every_ckpt:
                    hf_uploader.enqueue(
                        resume_path,
                        "checkpoints/latest_resume.pt",
                        f"Update latest_resume.pt at step {global_step}",
                    )

            if stopped_early:
                es_path = save_dir / "early_stop_final.pt"
                _atomic_torch_save(
                    _build_inference_payload(model, ema, cfg, global_step, val_loss_logged or best_val_loss),
                    es_path,
                )
                print(f"[EarlyStop] Loss saturated at step {global_step}. Saved {es_path} and stopping.", flush=True)
                hf_uploader.enqueue(
                    es_path,
                    "checkpoints/early_stop_final.pt",
                    f"Add early_stop_final.pt at step {global_step}",
                )
                if wb_run is not None:
                    wb_run.log({"train/early_stopped_step": global_step}, step=global_step)
                break

            if sigterm_received:
                print(f"[Signal] Saved latest_resume.pt at step {global_step}; exiting cleanly.", flush=True)
                break

        if not stopped_early and not sigterm_received:
            final_path = save_dir / "final.pt"
            _atomic_torch_save(
                _build_inference_payload(model, ema, cfg, global_step, best_val_loss),
                final_path,
            )
            print(f"[DONE] Saved final checkpoint -> {final_path}", flush=True)
            hf_uploader.enqueue(
                final_path,
                "checkpoints/final.pt",
                f"Add final.pt at step {global_step} (best_val={best_val_loss:.5f})",
            )
    finally:
        pbar.close()
        hf_uploader.flush_and_close()
        if wb_run is not None:
            wb_run.finish()


if __name__ == "__main__":
    main()
