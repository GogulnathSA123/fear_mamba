"""fear_mamba v2 core architecture:
1. Pretrained Frozen DINOv2-Giant w/ Registers (NO spatial pooling on current frame -> 3x256=768 tokens;
   plus cached/pooled 4x4=16 temporal visual memory tokens per past head frame [t-24, t-16, t-8]).
2. Pure-PyTorch Temporal+Spatial Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention High-Level Policy
   scanning chronologically from [t-24, t-16, t-8] -> [t] across visual + clean 89-D proprioceptive state.
3. Optional Pretrained BAGEL-7B-MoT World Model (disabled in v2 for 3x faster training & 3.5 GB eval VRAM).
4. Fixed Pretrained lerobot/pi05_base Gemma Flow-Matching Action Expert:
   - Proper 1D RoPE (Rotary Position Embeddings) matching pretrained Gemma attention projections
   - Strict block-causal prefix attention mask (noisy actions NEVER corrupt context or state tokens)
   - Continuous sign-invariant 6D rotations (eliminates 100%-episode quaternion q <-> -q flips)
   - Native 19-D actions ([left_xyz, left_quat, right_xyz, right_quat, grippers, vx, vy, wz])
   - Un-normalized binary grippers in [-1, +1] + dedicated class-balanced BCE gripper classification head
   - Clamped/clipped state normalization (state_std >= 0.02, state_norm in [-5, 5])
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FLOW_ACTION_DIM = 23  # L_xyz(3), L_rot6d(6), R_xyz(3), R_rot6d(6), grip(2), base_vx_vy_wz(3)
NATIVE_ACTION_DIM = 19  # L_xyz(3), L_quat(4), R_xyz(3), R_quat(4), grip(2), base_vx_vy_wz(3)


# ==============================================================================
# Continuous 6D Rotation <-> Unit Quaternion (xyzw) Utilities
# ==============================================================================


def quat_xyzw_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion (x, y, z, w) -> sign-invariant continuous 6D rotation [..., 6]."""
    q = q.float()
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    x, y, z, w = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)


def rot6d_to_quat_xyzw(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation -> orthonormal 3x3 matrix (Gram-Schmidt) -> canonical unit quaternion (x,y,z,w)."""
    d6 = d6.float()
    c1 = d6[..., 0:3]
    c1 = c1 / torch.linalg.norm(c1, dim=-1, keepdim=True).clamp(min=1e-8)
    c2 = d6[..., 3:6]
    c2 = c2 - (c1 * c2).sum(dim=-1, keepdim=True) * c1
    c2 = c2 / torch.linalg.norm(c2, dim=-1, keepdim=True).clamp(min=1e-8)
    c3 = torch.cross(c1, c2, dim=-1)
    r = torch.stack([c1, c2, c3], dim=-1)  # [..., 3, 3]

    # Shepperd's method for numerically stable rotation matrix -> xyzw quaternion
    trace = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]

    s0 = torch.sqrt((trace + 1.0).clamp(min=1e-8)) * 2.0
    q0 = torch.stack(
        [
            (r[..., 2, 1] - r[..., 1, 2]) / s0,
            (r[..., 0, 2] - r[..., 2, 0]) / s0,
            (r[..., 1, 0] - r[..., 0, 1]) / s0,
            0.25 * s0,
        ],
        dim=-1,
    )
    s1 = torch.sqrt((1.0 + r[..., 0, 0] - r[..., 1, 1] - r[..., 2, 2]).clamp(min=1e-8)) * 2.0
    q1 = torch.stack(
        [
            0.25 * s1,
            (r[..., 0, 1] + r[..., 1, 0]) / s1,
            (r[..., 0, 2] + r[..., 2, 0]) / s1,
            (r[..., 2, 1] - r[..., 1, 2]) / s1,
        ],
        dim=-1,
    )
    s2 = torch.sqrt((1.0 + r[..., 1, 1] - r[..., 0, 0] - r[..., 2, 2]).clamp(min=1e-8)) * 2.0
    q2 = torch.stack(
        [
            (r[..., 0, 1] + r[..., 1, 0]) / s2,
            0.25 * s2,
            (r[..., 1, 2] + r[..., 2, 1]) / s2,
            (r[..., 0, 2] - r[..., 2, 0]) / s2,
        ],
        dim=-1,
    )
    s3 = torch.sqrt((1.0 + r[..., 2, 2] - r[..., 0, 0] - r[..., 1, 1]).clamp(min=1e-8)) * 2.0
    q3 = torch.stack(
        [
            (r[..., 0, 2] + r[..., 2, 0]) / s3,
            (r[..., 1, 2] + r[..., 2, 1]) / s3,
            0.25 * s3,
            (r[..., 1, 0] - r[..., 0, 1]) / s3,
        ],
        dim=-1,
    )

    c_t = trace > 0.0
    c_x = (~c_t) & (r[..., 0, 0] > r[..., 1, 1]) & (r[..., 0, 0] > r[..., 2, 2])
    c_y = (~c_t) & (~c_x) & (r[..., 1, 1] > r[..., 2, 2])
    q = torch.where(
        c_t.unsqueeze(-1),
        q0,
        torch.where(c_x.unsqueeze(-1), q1, torch.where(c_y.unsqueeze(-1), q2, q3)),
    )
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    sign = torch.where(q[..., 3:4] < 0.0, -torch.ones_like(q[..., 3:4]), torch.ones_like(q[..., 3:4]))
    return q * sign


def actions_19d_to_flow23d(a19: torch.Tensor) -> torch.Tensor:
    """Native 19-D actions -> 23-D continuous flow space (sign-free 6D rot + un-normalized grippers)."""
    l_xyz = a19[..., 0:3].float()
    l_r6 = quat_xyzw_to_rot6d(a19[..., 3:7])
    r_xyz = a19[..., 7:10].float()
    r_r6 = quat_xyzw_to_rot6d(a19[..., 10:14])
    grip = a19[..., 14:16].float().clamp(-1.0, 1.0)
    base = a19[..., 16:19].float()
    return torch.cat([l_xyz, l_r6, r_xyz, r_r6, grip, base], dim=-1)


def flow23d_to_actions_19d(
    a23: torch.Tensor,
    grip_close_probs: Optional[torch.Tensor] = None,
    grip_thresh: float = 0.5,
) -> torch.Tensor:
    """23-D continuous flow space -> native 19-D simulator actions."""
    a23 = a23.float()
    l_xyz = a23[..., 0:3]
    l_q = rot6d_to_quat_xyzw(a23[..., 3:9])
    r_xyz = a23[..., 9:12]
    r_q = rot6d_to_quat_xyzw(a23[..., 12:18])
    if grip_close_probs is not None:
        grip = torch.where(
            grip_close_probs.float() >= grip_thresh,
            torch.full_like(a23[..., 18:20], -1.0),
            torch.full_like(a23[..., 18:20], 1.0),
        )
    else:
        grip = torch.where(
            a23[..., 18:20] < 0.0,
            torch.full_like(a23[..., 18:20], -1.0),
            torch.full_like(a23[..., 18:20], 1.0),
        )
    base = a23[..., 20:23]
    return torch.cat([l_xyz, l_q, r_xyz, r_q, grip, base], dim=-1)


# ==============================================================================
# Normalization & Rotary Position Embedding (RoPE) Primitives
# ==============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class AdaptiveRMSNorm(nn.Module):
    """AdaRMSNorm used in pi0.5 Gemma Action Expert for continuous flow-timestep conditioning."""

    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.cond_proj = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale, shift = self.cond_proj(cond.to(self.cond_proj.weight.dtype)).float().chunk(2, dim=-1)
        out = normed * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return out.to(dtype=x.dtype)


def _compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute standard 1D RoPE cos/sin caches of shape [1, 1, seq_len, head_dim]."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [L, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [L, head_dim]
    cos = emb.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = emb.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to tensor x of shape [B, H, L, D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rotated * sin)


# ==============================================================================
# 1. Pretrained Vision Backbone (DINOv2-Giant w/ Registers, Unpooled + Temporal Pool)
# ==============================================================================


class DINOv3NoPoolBackbone(nn.Module):
    """Frozen pretrained DINOv2/v3 backbone returning unpooled patch tokens + pooled temporal head tokens."""

    def __init__(
        self,
        model_id: str = "facebook/dinov2-with-registers-giant",
        embed_dim: int = 1536,
        patches_per_cam: int = 256,
        hist_pool_grid: int = 4,
        freeze: bool = True,
        mock: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.embed_dim = embed_dim
        self.patches_per_cam = patches_per_cam
        self.hist_pool_grid = int(hist_pool_grid)
        self.freeze = freeze
        self.mock = mock

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        if mock:
            grid = max(1, int(round(math.sqrt(patches_per_cam))))
            mock_patch = max(1, 224 // grid)
            self.backbone = nn.Conv2d(3, embed_dim, kernel_size=mock_patch, stride=mock_patch)
            self.num_register_tokens = 0
        else:
            from transformers import AutoModel

            print(f"[DINOv3NoPoolBackbone] Loading '{model_id}' (NO spatial pooling)...", flush=True)
            self.backbone = AutoModel.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
            )
            self.embed_dim = int(getattr(self.backbone.config, "hidden_size", embed_dim))
            self.num_register_tokens = int(getattr(self.backbone.config, "num_register_tokens", 4))

        if freeze:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def encode_images_raw(self, flat_images: torch.Tensor) -> torch.Tensor:
        """Encode [N, 3, 224, 224] images in [0, 1] -> [N, patches_per_cam, embed_dim]."""
        x = (flat_images - self.mean.to(flat_images.dtype)) / self.std.to(flat_images.dtype)
        if self.mock:
            with torch.set_grad_enabled(not self.freeze):
                feat = self.backbone(x)
            return feat.flatten(2).transpose(1, 2)
        bb_dtype = next(self.backbone.parameters()).dtype
        with torch.set_grad_enabled(not self.freeze):
            out = self.backbone(pixel_values=x.to(dtype=bb_dtype))
        hidden = out.last_hidden_state
        skip = 1 + self.num_register_tokens
        if hidden.shape[1] >= skip + self.patches_per_cam:
            return hidden[:, skip : skip + self.patches_per_cam, :]
        return hidden[:, -self.patches_per_cam :, :]

    def pool_spatial_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Pool [..., patches_per_cam, D] -> [..., hist_pool_grid^2, D] for compact temporal memory."""
        orig_shape = patch_tokens.shape[:-2]
        n_patches, d = patch_tokens.shape[-2], patch_tokens.shape[-1]
        g_in = int(round(math.sqrt(n_patches)))
        x = patch_tokens.reshape(-1, g_in, g_in, d).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(x, (self.hist_pool_grid, self.hist_pool_grid))
        pooled = pooled.flatten(2).transpose(1, 2)  # [N, G^2, D]
        return pooled.reshape(*orig_shape, self.hist_pool_grid * self.hist_pool_grid, d)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Args: images [B, C_cams, 3, 224, 224] in [0, 1]. Returns [B, C_cams*patches_per_cam, D]."""
        bsz, n_cams, c, h, w = images.shape
        tokens = self.encode_images_raw(images.reshape(bsz * n_cams, c, h, w))
        return tokens.reshape(bsz, n_cams * tokens.shape[1], self.embed_dim)

    def encode_history_pooled(self, hist_head_images: torch.Tensor) -> torch.Tensor:
        """Args: hist_head_images [B, T_past, 3, 224, 224]. Returns [B, T_past, G^2, D]."""
        bsz, t_past, c, h, w = hist_head_images.shape
        if t_past == 0:
            return torch.empty(
                (bsz, 0, self.hist_pool_grid * self.hist_pool_grid, self.embed_dim),
                device=hist_head_images.device,
                dtype=next(self.backbone.parameters()).dtype if not self.mock else hist_head_images.dtype,
            )
        tokens = self.encode_images_raw(hist_head_images.reshape(bsz * t_past, c, h, w))
        return self.pool_spatial_tokens(tokens.reshape(bsz, t_past, self.patches_per_cam, self.embed_dim))


# ==============================================================================
# 2. Pure-PyTorch Temporal+Spatial Hybrid Mamba-2 (SSD) + Native SDPA Attention
# ==============================================================================


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable lower-triangular cumulative sum matrix for Mamba-2 SSD chunk decay."""
    t_len = x.size(-1)
    x_rep = x.unsqueeze(-1).expand(*x.shape, t_len)
    mask = torch.tril(torch.ones(t_len, t_len, device=x.device, dtype=torch.bool), diagonal=-1)
    x_masked = x_rep.masked_fill(~mask, 0.0)
    x_seg = torch.cumsum(x_masked, dim=-2)
    mask_diag = torch.tril(torch.ones(t_len, t_len, device=x.device, dtype=torch.bool), diagonal=0)
    return x_seg.masked_fill(~mask_diag, -float("inf"))


class PurePyTorchMamba2Block(nn.Module):
    """Pure-PyTorch Tensor-Core Mamba-2 SSD block (chunked matmul SSD + causal Conv1d)."""

    def __init__(
        self,
        d_model: int = 1024,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        chunk_size: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        self.headdim = headdim
        assert self.d_inner % headdim == 0, f"d_inner={self.d_inner} must divide by headdim={headdim}"
        self.nheads = self.d_inner // headdim
        self.chunk_size = chunk_size

        self.norm = RMSNorm(d_model)
        d_in_proj = 2 * self.d_inner + 2 * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        self.conv_dim = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=d_conv,
            groups=self.conv_dim,
            padding=d_conv - 1,
        )

        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.nheads + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.out_norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def _ssd_chunked(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, nheads, headdim = x.shape
        blk = self.chunk_size
        pad = (blk - (seq_len % blk)) % blk
        if pad > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
            dt = F.pad(dt, (0, 0, 0, pad))
            B = F.pad(B, (0, 0, 0, pad))
            C = F.pad(C, (0, 0, 0, pad))

        n_chunks = x.shape[1] // blk
        x_dt = (x.float() * dt.float().unsqueeze(-1)).view(bsz, n_chunks, blk, nheads, headdim)
        a_dt = (dt.float() * A.float().view(1, 1, nheads)).view(bsz, n_chunks, blk, nheads)
        B_c = B.float().view(bsz, n_chunks, blk, self.d_state)
        C_c = C.float().view(bsz, n_chunks, blk, self.d_state)

        a_perm = a_dt.permute(0, 3, 1, 2)
        a_cumsum = torch.cumsum(a_perm, dim=-1)

        L = torch.exp(_segsum(a_perm).clamp(max=0.0))
        CB = torch.einsum("bcln,bcsn->bcls", C_c, B_c)
        Y_diag = torch.einsum("bhcls,bcls,bcshp->bclhp", L, CB, x_dt)

        decay_to_end = torch.exp((a_cumsum[..., -1:] - a_cumsum).clamp(max=0.0))
        states = torch.einsum("bcln,bhcl,bclhp->bchpn", B_c, decay_to_end, x_dt)

        chunk_decay = torch.exp(a_cumsum[..., -1].clamp(max=0.0))
        prev_state = torch.zeros(bsz, nheads, headdim, self.d_state, device=x.device, dtype=torch.float32)
        init_states: List[torch.Tensor] = []
        for c_idx in range(n_chunks):
            init_states.append(prev_state)
            d_c = chunk_decay[:, :, c_idx].unsqueeze(-1).unsqueeze(-1)
            prev_state = prev_state * d_c + states[:, c_idx]
        chunk_init = torch.stack(init_states, dim=1)

        decay_from_start = torch.exp(a_cumsum.clamp(max=0.0))
        Y_off = torch.einsum("bcln,bchpn,bhcl->bclhp", C_c, chunk_init, decay_from_start)

        Y = (Y_diag + Y_off).reshape(bsz, n_chunks * blk, nheads, headdim)
        if pad > 0:
            Y = Y[:, :seq_len]
        return Y.to(dtype=x.dtype)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        residual = u
        h = self.norm(u)
        proj = self.in_proj(h)
        z, xBC, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)

        xBC_conv = self.conv1d(xBC.transpose(1, 2))[..., : u.shape[1]].transpose(1, 2)
        xBC_conv = F.silu(xBC_conv)
        x, B, C = torch.split(xBC_conv, [self.d_inner, self.d_state, self.d_state], dim=-1)

        x_heads = x.view(u.shape[0], u.shape[1], self.nheads, self.headdim)
        dt_pos = F.softplus((dt + self.dt_bias).float()).clamp(max=10.0)
        A = -torch.exp(self.A_log.float().clamp(-10.0, 5.0))

        y = self._ssd_chunked(x_heads, dt_pos, A, B, C)
        y = y + x_heads * self.D.view(1, 1, self.nheads, 1).to(y.dtype)
        y = y.reshape(u.shape[0], u.shape[1], self.d_inner)

        y = self.out_norm(y * F.silu(z))
        return residual + self.drop(self.out_proj(y))


class NativeSDPAAttentionBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention using native PyTorch SDPA (FlashAttention) + SwiGLU."""

    def __init__(
        self,
        d_model: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 2.667,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout

        hidden = int(d_model * mlp_ratio)
        hidden = ((hidden + 63) // 64) * 64
        self.norm2 = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, d)
        x = x + self.drop(self.o_proj(attn_out))

        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + self.drop(mlp)


class PerceiverResampler(nn.Module):
    """Cross-attention bottleneck mapping encoded temporal+spatial tokens -> num_latents tokens."""

    def __init__(self, d_model: int = 1024, num_latents: int = 64, num_heads: int = 16) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, _, d = tokens.shape
        lat = self.latents.expand(bsz, -1, -1)
        q = self.q_proj(self.norm_q(lat)).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        kv_in = self.norm_kv(tokens)
        k = self.k_proj(kv_in).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, -1, d)
        return self.out_norm(lat + self.o_proj(out))


class HybridMamba2AttentionEncoder(nn.Module):
    """8-layer Temporal+Spatial Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention encoder.

    Scans chronologically: [t-24 (16 head + 1 state), t-16 (17), t-8 (17), t (768 unpooled 3-cam + 1 state)]
    so Mamba-2's causal SSM carries true temporal motion & stage progression into frame t.
    """

    def __init__(
        self,
        vision_embed_dim: int = 1536,
        state_dim: int = 89,
        d_model: int = 1024,
        n_layers: int = 8,
        attn_layer_indices: Tuple[int, ...] = (3, 7),
        mamba_d_state: int = 64,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        mamba_headdim: int = 64,
        mamba_chunk_size: int = 64,
        attn_num_heads: int = 16,
        num_cameras: int = 3,
        patches_per_cam: int = 256,
        history_steps: int = 4,
        hist_pool_tokens: int = 16,
        num_latents: int = 64,
        dropout: float = 0.05,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.num_cameras = num_cameras
        self.patches_per_cam = patches_per_cam
        self.history_steps = max(1, int(history_steps))
        self.hist_pool_tokens = int(hist_pool_tokens)
        self.use_grad_checkpoint = use_grad_checkpoint

        self.cam_embed = nn.Parameter(torch.randn(1, num_cameras, 1, d_model) * 0.02)
        self.patch_pos_embed = nn.Parameter(torch.randn(1, 1, patches_per_cam, d_model) * 0.02)
        self.hist_patch_pos_embed = nn.Parameter(torch.randn(1, 1, hist_pool_tokens, d_model) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, self.history_steps, 1, d_model) * 0.02)

        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vision_embed_dim),
            nn.Linear(vision_embed_dim, d_model),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        attn_set = set(attn_layer_indices)
        layers: List[nn.Module] = []
        for idx in range(n_layers):
            if idx in attn_set:
                layers.append(
                    NativeSDPAAttentionBlock(
                        d_model=d_model,
                        num_heads=attn_num_heads,
                        dropout=dropout,
                    )
                )
            else:
                layers.append(
                    PurePyTorchMamba2Block(
                        d_model=d_model,
                        d_state=mamba_d_state,
                        d_conv=mamba_d_conv,
                        expand=mamba_expand,
                        headdim=mamba_headdim,
                        chunk_size=mamba_chunk_size,
                        dropout=dropout,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.final_norm = RMSNorm(d_model)
        self.resampler = PerceiverResampler(d_model=d_model, num_latents=num_latents, num_heads=attn_num_heads)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        state_seq_norm: torch.Tensor,
        hist_head_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            vis_tokens: [B, 3*patches_per_cam, D_vis] (current frame t)
            state_seq_norm: [B, T, state_dim] (chronological [t-24, t-16, t-8, t]) or [B, state_dim]
            hist_head_tokens: optional [B, T-1, hist_pool_tokens, D_vis] (past head-cam pooled tokens)
        Returns:
            [B, num_latents, d_model]
        """
        bsz = vis_tokens.shape[0]
        if state_seq_norm.ndim == 2:
            state_seq_norm = state_seq_norm.unsqueeze(1)
        t_len = state_seq_norm.shape[1]
        dtype = vis_tokens.dtype

        seq_parts: List[torch.Tensor] = []

        # Past timesteps k = 0 .. t_len-2 (chronological order)
        s_all = self.state_proj(state_seq_norm)  # [B, T, d_model]
        if t_len > 1:
            t_past = t_len - 1
            if hist_head_tokens is not None and hist_head_tokens.shape[1] == t_past:
                hv = self.vis_proj(hist_head_tokens)  # [B, T-1, G^2, d_model]
                hv = hv + self.hist_patch_pos_embed.to(dtype) + self.time_embed[:, :t_past].to(dtype)
                for k in range(t_past):
                    st_k = s_all[:, k : k + 1, :] + self.time_embed[:, k, :, :].to(dtype)
                    seq_parts.append(hv[:, k, :, :])
                    seq_parts.append(st_k)
            else:
                for k in range(t_past):
                    st_k = s_all[:, k : k + 1, :] + self.time_embed[:, k, :, :].to(dtype)
                    seq_parts.append(st_k)

        # Current timestep t (index = min(t_len - 1, history_steps - 1))
        cur_t_idx = min(t_len - 1, self.history_steps - 1)
        cur_time_emb = self.time_embed[:, cur_t_idx, :, :].to(dtype)

        v = self.vis_proj(vis_tokens)
        v = v.view(bsz, self.num_cameras, self.patches_per_cam, -1)
        v = v + self.cam_embed.to(dtype) + self.patch_pos_embed.to(dtype) + cur_time_emb.unsqueeze(1)
        v = v.reshape(bsz, self.num_cameras * self.patches_per_cam, -1)
        s_cur = s_all[:, -1:, :] + cur_time_emb

        seq_parts.append(v)
        seq_parts.append(s_cur)
        x = torch.cat(seq_parts, dim=1)  # [B, 51 + 768 + 1 = 820, d_model]

        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = self.final_norm(x)
        return self.resampler(x)


# ==============================================================================
# 3. Optional Pretrained BAGEL-7B-MoT World Model (disabled by default in v2)
# ==============================================================================


def _load_bagel_understanding_backbone(
    model_id: str,
    quant_cfg: Any,
    compute_dtype: torch.dtype,
) -> Tuple[nn.Module, int]:
    """Load BAGEL-7B-MoT's Qwen2+QK-Norm understanding backbone from ema.safetensors."""
    import json
    from pathlib import Path
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import (
        ALL_ATTENTION_FUNCTIONS,
        Qwen2Attention,
        Qwen2Model,
        Qwen2PreTrainedModel,
        Qwen2RMSNorm,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    model_path = Path(model_id)
    if model_path.is_dir() and (model_path / "config.json").exists():
        cfg_file = model_path / "config.json"
    else:
        cfg_file = Path(hf_hub_download(repo_id=model_id, filename="config.json"))

    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    if raw_cfg.get("model_type") != "bagel" and "llm_config" not in raw_cfg:
        base = AutoModel.from_pretrained(
            model_id,
            quantization_config=quant_cfg,
            torch_dtype=compute_dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        return base, int(getattr(base.config, "hidden_size", 3584))

    llm_dict = dict(raw_cfg.get("llm_config", {}))
    qk_norm = bool(llm_dict.pop("qk_norm", True))
    llm_dict.pop("layer_module", None)
    qwen_cfg = Qwen2Config(**llm_dict)
    qwen_cfg.qk_norm = qk_norm

    class BagelQwen2Attention(Qwen2Attention):
        def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
            super().__init__(config, layer_idx)
            self.use_qk_norm = bool(getattr(config, "qk_norm", True))
            if self.use_qk_norm:
                self.q_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
                self.k_norm = Qwen2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q = self.q_proj(hidden_states).view(hidden_shape)
            k = self.k_proj(hidden_states).view(hidden_shape)
            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            query_states = q.transpose(1, 2)
            key_states = k.transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

            attn_impl = getattr(self.config, "_attn_implementation", "eager")
            if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
                attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, eager_attention_forward)
            elif attn_impl != "eager" and attn_impl in ALL_ATTENTION_FUNCTIONS:
                attention_interface = ALL_ATTENTION_FUNCTIONS[attn_impl]
            else:
                attention_interface = eager_attention_forward
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), attn_weights

    class BagelQwen2Model(Qwen2Model):
        def __init__(self, config: Qwen2Config) -> None:
            super().__init__(config)
            for idx, layer in enumerate(self.layers):
                layer.self_attn = BagelQwen2Attention(config, idx)

    class _BagelLanguageModelContainer(nn.Module):
        def __init__(self, config: Qwen2Config) -> None:
            super().__init__()
            self.model = BagelQwen2Model(config)

        def get_input_embeddings(self) -> nn.Module:
            return self.model.embed_tokens

        def set_input_embeddings(self, value: nn.Module) -> None:
            self.model.embed_tokens = value

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.model(*args, **kwargs)

    class BagelUnderstandingBackbone(Qwen2PreTrainedModel):
        _no_split_modules = ["Qwen2DecoderLayer"]

        def __init__(self, config: Qwen2Config) -> None:
            super().__init__(config)
            self.language_model = _BagelLanguageModelContainer(config)
            self.post_init()

        def get_input_embeddings(self) -> nn.Module:
            return self.language_model.model.embed_tokens

        def set_input_embeddings(self, value: nn.Module) -> None:
            self.language_model.model.embed_tokens = value

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.language_model.model(*args, **kwargs)

    if model_path.is_dir():
        ema_file = model_path / "ema.safetensors"
        if not ema_file.exists():
            ema_file = model_path / "model.safetensors"
    else:
        ema_file = Path(hf_hub_download(repo_id=model_id, filename="ema.safetensors"))

    view_dir = ema_file.parent / "_bagel_und_hf_view"
    view_dir.mkdir(parents=True, exist_ok=True)
    link_target = view_dir / "model.safetensors"
    if link_target.is_symlink() or link_target.exists():
        if link_target.resolve() != ema_file.resolve():
            link_target.unlink()
            link_target.symlink_to(ema_file.resolve())
    else:
        link_target.symlink_to(ema_file.resolve())
    qwen_cfg.save_pretrained(view_dir)

    load_kwargs: Dict[str, Any] = {
        "config": qwen_cfg,
        "torch_dtype": compute_dtype,
        "low_cpu_mem_usage": True,
    }
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg
        load_kwargs["device_map"] = {"": torch.cuda.current_device()}

    base = BagelUnderstandingBackbone.from_pretrained(str(view_dir), **load_kwargs)
    return base, int(qwen_cfg.hidden_size)


class BagelWorldModelWrapper(nn.Module):
    """Optional BAGEL-7B-MoT wrapper (disabled in v2 for 3x faster training & lean 3.5 GB inference)."""

    def __init__(
        self,
        model_id: str = "ByteDance-Seed/BAGEL-7B-MoT",
        task_prompt: str = "",
        d_out: int = 1024,
        context_tokens: int = 32,
        load_in_4bit: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        enabled: bool = False,
        inference_only: bool = False,
    ) -> None:
        super().__init__()
        self.enabled = enabled
        self.model_id = model_id
        self.task_prompt = task_prompt
        self.context_tokens = context_tokens
        self.d_out = d_out
        self.bagel: Optional[nn.Module] = None
        self.tokenizer: Any = None
        self._bagel_hidden_dim = d_out

        if not enabled:
            self.proj = nn.Identity()
            return

        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoTokenizer, BitsAndBytesConfig

        print(f"[BagelWorldModelWrapper] Loading '{model_id}' (4bit={load_in_4bit}, LoRA r={lora_r})...", flush=True)
        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if (load_in_4bit and torch.cuda.is_available())
            else None
        )
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        base, self._bagel_hidden_dim = _load_bagel_understanding_backbone(
            model_id=model_id,
            quant_cfg=quant_cfg,
            compute_dtype=compute_dtype,
        )
        if quant_cfg is not None and not inference_only:
            base = prepare_model_for_kbit_training(
                base,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.bagel = get_peft_model(base, lora_cfg)

        enc = self.tokenizer(task_prompt, return_tensors="pt", add_special_tokens=True)
        self.register_buffer("prompt_ids", enc["input_ids"], persistent=False)
        self.register_buffer("prompt_mask", enc["attention_mask"], persistent=False)

        self.vis_to_bagel = nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=16, stride=16),
            nn.GELU(),
            nn.Conv2d(256, self._bagel_hidden_dim, kernel_size=2, stride=2),
        )
        self.out_proj = nn.Sequential(
            RMSNorm(self._bagel_hidden_dim),
            nn.Linear(self._bagel_hidden_dim, d_out),
        )
        self.ctx_resampler = PerceiverResampler(d_model=d_out, num_latents=context_tokens, num_heads=8)

    def _get_llm_backbone(self) -> nn.Module:
        assert self.bagel is not None
        m = self.bagel
        for attr in ("base_model", "model", "language_model"):
            if hasattr(m, attr):
                cand = getattr(m, attr)
                if isinstance(cand, nn.Module):
                    m = cand
        return m

    def forward(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.enabled or self.bagel is None:
            return None
        bsz, n_cams, c, h, w = images.shape
        device = images.device
        x = (images.reshape(bsz * n_cams, c, h, w) * 2.0) - 1.0
        v_feat = self.vis_to_bagel(x.to(self.vis_to_bagel[0].weight.dtype))
        v_tok = v_feat.flatten(2).transpose(1, 2).reshape(bsz, n_cams * 49, self._bagel_hidden_dim)

        llm = self._get_llm_backbone()
        embed_fn = llm.get_input_embeddings() if hasattr(llm, "get_input_embeddings") else None
        p_ids = self.prompt_ids.to(device).expand(bsz, -1)
        if embed_fn is not None:
            t_tok = embed_fn(p_ids)
            inputs_embeds = torch.cat([t_tok.to(v_tok.dtype), v_tok], dim=1)
        else:
            inputs_embeds = v_tok

        attn_mask = torch.ones(inputs_embeds.shape[:2], device=device, dtype=torch.long)
        out = llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, output_hidden_states=True, return_dict=True)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out.hidden_states[-1]
        proj = self.out_proj(hidden.to(self.out_proj[1].weight.dtype))
        return self.ctx_resampler(proj)


# ==============================================================================
# 4. Fixed Pretrained lerobot/pi05_base Flow-Matching Action Expert
#    - 1D RoPE (matches pretrained Gemma projections)
#    - Block-causal prefix attention mask (noisy actions never corrupt context)
#    - Dedicated binary gripper classification head (class-balanced BCE)
# ==============================================================================


def _sinusoidal_timestep_embed(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
    )
    args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class GemmaExpertBlock(nn.Module):
    """pi0/pi0.5 Gemma Action Expert block with RoPE, GQA 8:1, AdaRMSNorm, and block-causal mask."""

    def __init__(
        self,
        hidden_size: int = 1024,
        intermediate_size: int = 4096,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_repeat = num_heads // num_kv_heads

        self.input_layernorm = AdaptiveRMSNorm(hidden_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        self.post_attention_layernorm = AdaptiveRMSNorm(hidden_size, hidden_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        time_cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.input_layernorm(x, time_cond)
        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn)

        h2 = self.post_attention_layernorm(x, time_cond)
        mlp = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        return x + mlp


class Pi05PretrainedFlowExpert(nn.Module):
    """18-layer Gemma Flow-Matching Action Expert with RoPE, block-causal prefix mask, and BCE gripper head."""

    def __init__(
        self,
        pi05_model_id: str = "lerobot/pi05_base",
        load_pretrained: bool = True,
        hidden_size: int = 1024,
        intermediate_size: int = 4096,
        num_layers: int = 18,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        state_dim: int = 89,
        flow_action_dim: int = FLOW_ACTION_DIM,
        chunk_size: int = 32,
        history_steps: int = 4,
        num_flow_steps: int = 10,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.flow_action_dim = flow_action_dim
        self.chunk_size = chunk_size
        self.history_steps = max(1, int(history_steps))
        self.head_dim = head_dim
        self.num_flow_steps = num_flow_steps
        self.use_grad_checkpoint = use_grad_checkpoint

        self.state_in_proj = nn.Linear(state_dim, hidden_size)
        self.state_time_embed = nn.Parameter(torch.randn(1, self.history_steps, hidden_size) * 0.02)
        self.action_in_proj = nn.Linear(flow_action_dim, hidden_size)
        self.action_pos_embed = nn.Parameter(torch.randn(1, chunk_size, hidden_size) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.layers = nn.ModuleList(
            [
                GemmaExpertBlock(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = AdaptiveRMSNorm(hidden_size, hidden_size)
        self.action_out_proj = nn.Linear(hidden_size, flow_action_dim)
        # Dedicated binary close-probability logits head [B, chunk_size, 2] (1 = CLOSE, 0 = OPEN)
        self.gripper_logits_head = nn.Linear(hidden_size, 2)

        if load_pretrained:
            self._load_pretrained_pi05_weights(pi05_model_id)

    def _load_pretrained_pi05_weights(self, model_id: str) -> None:
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install `huggingface_hub` and `safetensors` to load lerobot/pi05_base.") from exc

        print(f"[Pi05PretrainedFlowExpert] Downloading pretrained expert weights from '{model_id}'...", flush=True)
        ckpt_file = hf_hub_download(repo_id=model_id, filename="model.safetensors")
        raw_sd = load_file(ckpt_file, device="cpu")

        own_sd = self.state_dict()
        loaded = 0
        for raw_k, raw_v in raw_sd.items():
            if "gemma_expert" not in raw_k:
                continue
            sub = raw_k.split("gemma_expert.", 1)[1]
            sub = sub.replace("model.layers.", "layers.")
            sub = sub.replace(".self_attn.", ".")
            sub = sub.replace(".mlp.", ".")
            if sub in own_sd and own_sd[sub].shape == raw_v.shape:
                own_sd[sub] = raw_v.to(dtype=own_sd[sub].dtype)
                loaded += 1

        self.load_state_dict(own_sd, strict=False)
        print(
            f"[Pi05PretrainedFlowExpert] Loaded {loaded} pretrained Gemma Action Expert tensors from '{model_id}'.",
            flush=True,
        )

    def _build_block_causal_mask(
        self,
        prefix_len: int,
        action_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Boolean mask [1, 1, L, L]: prefix attends ONLY to prefix; action tokens attend to prefix + action."""
        total = prefix_len + action_len
        mask = torch.ones((total, total), device=device, dtype=torch.bool)
        mask[:prefix_len, prefix_len:] = False
        return mask.unsqueeze(0).unsqueeze(0)

    def predict_velocity_and_grippers(
        self,
        context_tokens: torch.Tensor,
        state_seq_norm: torch.Tensor,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict flow velocity [B, chunk_size, 23] AND binary gripper close logits [B, chunk_size, 2]."""
        w_dtype = self.state_in_proj.weight.dtype
        time_emb = _sinusoidal_timestep_embed(tau, self.hidden_size).to(dtype=w_dtype)
        time_cond = self.time_mlp(time_emb)

        if state_seq_norm.ndim == 2:
            state_seq_norm = state_seq_norm.unsqueeze(1)
        t_st = state_seq_norm.shape[1]
        st_tok = self.state_in_proj(state_seq_norm.to(dtype=w_dtype))
        st_tok = st_tok + self.state_time_embed[:, :t_st, :].to(dtype=w_dtype)

        act_tok = self.action_in_proj(noisy_actions.to(dtype=w_dtype)) + self.action_pos_embed.to(dtype=w_dtype)

        ctx = context_tokens.to(dtype=w_dtype)
        prefix_len = ctx.shape[1] + st_tok.shape[1]
        seq = torch.cat([ctx, st_tok, act_tok], dim=1)

        rope_cos, rope_sin = _compute_rope_cos_sin(seq.shape[1], self.head_dim, seq.device, seq.dtype)
        attn_mask = self._build_block_causal_mask(prefix_len, self.chunk_size, seq.device)

        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                seq = checkpoint(layer, seq, time_cond, rope_cos, rope_sin, attn_mask, use_reentrant=False)
            else:
                seq = layer(seq, time_cond, rope_cos, rope_sin, attn_mask)

        act_hidden = self.final_norm(seq[:, -self.chunk_size :, :], time_cond)
        pred_v = self.action_out_proj(act_hidden)
        grip_logits = self.gripper_logits_head(act_hidden)
        return pred_v, grip_logits

    @torch.no_grad()
    def sample_euler(
        self,
        context_tokens: torch.Tensor,
        state_seq_norm: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Integrate Euler ODE from Gaussian noise A_0 -> clean normalized 23-D actions + gripper close probs."""
        steps = int(num_steps or self.num_flow_steps)
        bsz = state_seq_norm.shape[0]
        device = state_seq_norm.device
        dtype = context_tokens.dtype

        a_t = torch.randn(bsz, self.chunk_size, self.flow_action_dim, device=device, dtype=dtype)
        dt = 1.0 / float(steps)
        last_grip_logits: Optional[torch.Tensor] = None
        for i in range(steps):
            tau = torch.full((bsz,), float(i) * dt, device=device, dtype=torch.float32)
            v, grip_logits = self.predict_velocity_and_grippers(context_tokens, state_seq_norm, a_t, tau)
            a_t = a_t + dt * v
            last_grip_logits = grip_logits

        # One clean read of gripper close probabilities at tau=1.0 on the denoised chunk
        tau_one = torch.ones((bsz,), device=device, dtype=torch.float32)
        _, final_grip_logits = self.predict_velocity_and_grippers(context_tokens, state_seq_norm, a_t, tau_one)
        grip_close_probs = torch.sigmoid(final_grip_logits.float())
        _ = last_grip_logits
        return a_t, grip_close_probs


# ==============================================================================
# 5. Full FearMambaPolicy v2 Wrapper
# ==============================================================================


class FearMambaPolicy(nn.Module):
    """Complete fear_mamba v2 VLA policy (Temporal DINOv2-Giant + Mamba-2/SDPA + RoPE Block-Causal pi0.5)."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        mock_backbones: bool = False,
        inference_only: bool = False,
    ) -> None:
        super().__init__()
        mcfg = cfg["model"]
        tcfg = cfg.get("training", {})
        dcfg = cfg["dataset"]
        task_prompt = cfg.get("task", {}).get("prompt", "Service the semiconductor chamber.")

        self.state_dim = int(mcfg["state_dim"])  # 89
        self.action_dim = int(mcfg["action_dim"])  # 19 (native simulator action dim)
        self.flow_action_dim = int(mcfg.get("flow_action_dim", FLOW_ACTION_DIM))  # 23
        self.chunk_size = int(mcfg["chunk_size"])  # 32
        self.history_steps = int(dcfg.get("history_steps", 4))
        self.hist_pool_grid = int(mcfg.get("hist_pool_grid", 4))
        self.num_flow_steps = int(mcfg.get("num_flow_steps", 10))
        self.state_norm_clip = float(mcfg.get("state_norm_clip", 5.0))
        grad_ckpt = False if inference_only else bool(tcfg.get("gradient_checkpointing", False))

        self.register_buffer("state_mean", torch.zeros(self.state_dim))
        self.register_buffer("state_std", torch.ones(self.state_dim))
        self.register_buffer("action_mean", torch.zeros(self.flow_action_dim))
        self.register_buffer("action_std", torch.ones(self.flow_action_dim))

        # 1. Pretrained Frozen Vision Backbone
        self.vision = DINOv3NoPoolBackbone(
            model_id=mcfg["vision_model_id"],
            embed_dim=int(mcfg["vision_embed_dim"]),
            patches_per_cam=int(mcfg["patches_per_cam"]),
            hist_pool_grid=self.hist_pool_grid,
            freeze=bool(mcfg.get("freeze_vision", True)),
            mock=mock_backbones,
        )

        # 2. Temporal+Spatial Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention Encoder
        self.high_level = HybridMamba2AttentionEncoder(
            vision_embed_dim=self.vision.embed_dim,
            state_dim=self.state_dim,
            d_model=int(mcfg["d_model"]),
            n_layers=int(mcfg["n_layers"]),
            attn_layer_indices=tuple(mcfg["attn_layer_indices"]),
            mamba_d_state=int(mcfg["mamba_d_state"]),
            mamba_d_conv=int(mcfg["mamba_d_conv"]),
            mamba_expand=int(mcfg["mamba_expand"]),
            mamba_headdim=int(mcfg["mamba_headdim"]),
            mamba_chunk_size=int(mcfg["mamba_chunk_size"]),
            attn_num_heads=int(mcfg["attn_num_heads"]),
            num_cameras=len(dcfg["cameras"]),
            patches_per_cam=int(mcfg["patches_per_cam"]),
            history_steps=self.history_steps,
            hist_pool_tokens=self.hist_pool_grid * self.hist_pool_grid,
            num_latents=int(mcfg["high_level_latents"]),
            dropout=float(mcfg.get("dropout", 0.05)),
            use_grad_checkpoint=grad_ckpt,
        )

        # 3. Optional BAGEL-7B-MoT World Model (disabled in v2)
        use_bagel = bool(mcfg.get("use_bagel", False)) and (not mock_backbones)
        expert_dim = int(mcfg["expert_hidden_size"])
        self.world_model = BagelWorldModelWrapper(
            model_id=mcfg.get("bagel_model_id", "ByteDance-Seed/BAGEL-7B-MoT"),
            task_prompt=task_prompt,
            d_out=expert_dim,
            context_tokens=int(mcfg.get("bagel_context_tokens", 32)),
            load_in_4bit=bool(mcfg.get("bagel_load_in_4bit", True)),
            lora_r=int(mcfg.get("bagel_lora_r", 16)),
            lora_alpha=int(mcfg.get("bagel_lora_alpha", 32)),
            lora_dropout=float(mcfg.get("bagel_lora_dropout", 0.05)),
            enabled=use_bagel,
            inference_only=inference_only,
        )

        self.hl_to_expert = (
            nn.Linear(int(mcfg["d_model"]), expert_dim)
            if int(mcfg["d_model"]) != expert_dim
            else nn.Identity()
        )

        # 4. Fixed Pretrained lerobot/pi05_base Flow-Matching Action Expert
        self.action_expert = Pi05PretrainedFlowExpert(
            pi05_model_id=mcfg["pi05_model_id"],
            load_pretrained=bool(mcfg.get("load_pretrained_pi05", True)) and (not mock_backbones),
            hidden_size=expert_dim,
            intermediate_size=int(mcfg["expert_intermediate_size"]),
            num_layers=int(mcfg["expert_num_layers"]),
            num_heads=int(mcfg["expert_num_heads"]),
            num_kv_heads=int(mcfg["expert_num_kv_heads"]),
            head_dim=int(mcfg["expert_head_dim"]),
            state_dim=self.state_dim,
            flow_action_dim=self.flow_action_dim,
            chunk_size=self.chunk_size,
            history_steps=self.history_steps,
            num_flow_steps=self.num_flow_steps,
            use_grad_checkpoint=grad_ckpt,
        )

        self.eef_weight = float(tcfg.get("eef_weight", 3.0))
        self.rot_weight = float(tcfg.get("rot_weight", tcfg.get("quat_weight", 2.5)))
        self.grip_weight = float(tcfg.get("grip_weight", 3.0))
        self.grip_bce_weight = float(tcfg.get("grip_bce_weight", 1.5))
        self.base_weight = float(tcfg.get("base_weight", 2.5))
        grip_pos_w = tcfg.get("grip_bce_pos_weight", [12.0, 1.5])
        self.register_buffer("grip_bce_pos_weight", torch.tensor(grip_pos_w, dtype=torch.float32), persistent=False)

    def set_norm_stats(self, stats: Dict[str, torch.Tensor]) -> None:
        self.state_mean.copy_(stats["state_mean"].to(self.state_mean.device))
        self.state_std.copy_(stats["state_std"].to(self.state_std.device))
        self.action_mean.copy_(stats["action_mean"].to(self.action_mean.device))
        self.action_std.copy_(stats["action_std"].to(self.action_std.device))

    def normalize_state(self, state_seq: torch.Tensor) -> torch.Tensor:
        """Normalize clean 89-D state with floor clamp (0.02) and outlier clipping ([-5, 5])."""
        st_norm = (state_seq.float() - self.state_mean.float()) / torch.clamp(self.state_std.float(), min=0.02)
        return torch.clamp(st_norm, -self.state_norm_clip, self.state_norm_clip)

    def encode_context(
        self,
        images: torch.Tensor,
        state_seq_norm: torch.Tensor,
        hist_head_images: Optional[torch.Tensor] = None,
        hist_head_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode current 3 cams + temporal head memory + state sequence -> (context_tokens, cur_head_pooled)."""
        vis_tokens = self.vision(images)  # [B, 3*patches_per_cam, D_vis]
        # Extract pooled current head-cam tokens [B, 16, D_vis] for zero-cost inference history caching
        cur_head_patches = vis_tokens[:, : self.vision.patches_per_cam, :]
        cur_head_pooled = self.vision.pool_spatial_tokens(cur_head_patches)

        if hist_head_tokens is None and hist_head_images is not None and hist_head_images.shape[1] > 0:
            hist_head_tokens = self.vision.encode_history_pooled(hist_head_images)

        hl_dtype = self.high_level.cam_embed.dtype
        hl_in_hist = hist_head_tokens.to(dtype=hl_dtype) if hist_head_tokens is not None else None
        hl_tokens = self.hl_to_expert(
            self.high_level(
                vis_tokens.to(dtype=hl_dtype),
                state_seq_norm.to(dtype=hl_dtype),
                hist_head_tokens=hl_in_hist,
            )
        )
        wm_tokens = self.world_model(images)
        if wm_tokens is not None:
            ctx = torch.cat([hl_tokens, wm_tokens.to(hl_tokens.dtype)], dim=1)
        else:
            ctx = hl_tokens
        return ctx, cur_head_pooled

    def forward_loss(
        self,
        images: torch.Tensor,
        state_seq: torch.Tensor,
        actions_19d: torch.Tensor,
        hist_head_images: Optional[torch.Tensor] = None,
        state_noise_std: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Direct velocity Flow Matching loss in 23-D sign-free space + class-balanced BCE gripper loss."""
        state_norm = self.normalize_state(state_seq)
        if self.training and state_noise_std > 0.0:
            state_norm = state_norm + torch.randn_like(state_norm) * state_noise_std

        actions_23d = actions_19d_to_flow23d(actions_19d)  # [B, H, 23]
        act_std_c = torch.clamp(self.action_std.float(), min=1e-4)
        actions_norm = (actions_23d - self.action_mean.float()) / act_std_c

        bsz = actions_norm.shape[0]
        device = actions_norm.device
        beta_dist = torch.distributions.Beta(
            torch.tensor(1.5, device=device), torch.tensor(1.0, device=device)
        )
        tau = beta_dist.sample((bsz,)) * 0.999 + 0.001  # [B] in (0.001, 1.0)

        noise = torch.randn_like(actions_norm)
        tau_view = tau.view(bsz, 1, 1)
        noisy_actions = tau_view * actions_norm + (1.0 - tau_view) * noise
        target_v = actions_norm - noise

        ctx, _ = self.encode_context(images, state_norm, hist_head_images=hist_head_images)
        pred_v, grip_logits = self.action_expert.predict_velocity_and_grippers(
            ctx, state_norm, noisy_actions, tau
        )
        pred_v_f = pred_v.float()

        # Direct velocity MSE across ALL continuous components (zero vanishing (1-tau)^2!)
        loss_xyz = 0.5 * (
            F.mse_loss(pred_v_f[..., 0:3], target_v[..., 0:3])
            + F.mse_loss(pred_v_f[..., 9:12], target_v[..., 9:12])
        )
        loss_rot6d = 0.5 * (
            F.mse_loss(pred_v_f[..., 3:9], target_v[..., 3:9])
            + F.mse_loss(pred_v_f[..., 12:18], target_v[..., 12:18])
        )
        loss_grip_fm = F.mse_loss(pred_v_f[..., 18:20], target_v[..., 18:20])
        loss_base = F.mse_loss(pred_v_f[..., 20:23], target_v[..., 20:23])

        # Class-balanced binary gripper classification loss (1 = CLOSE (< 0), 0 = OPEN (>= 0))
        grip_target_close = (actions_19d[..., 14:16] < 0.0).float()
        loss_grip_bce = F.binary_cross_entropy_with_logits(
            grip_logits.float(),
            grip_target_close,
            pos_weight=self.grip_bce_pos_weight.to(device=device),
        )

        denom = self.eef_weight + self.rot_weight + self.grip_weight + self.base_weight + self.grip_bce_weight
        total = (
            self.eef_weight * loss_xyz
            + self.rot_weight * loss_rot6d
            + self.grip_weight * loss_grip_fm
            + self.base_weight * loss_base
            + self.grip_bce_weight * loss_grip_bce
        ) / denom

        return total, {
            "total": float(total.item()),
            "fm_xyz": float(loss_xyz.item()),
            "fm_rot6d": float(loss_rot6d.item()),
            "fm_grip": float(loss_grip_fm.item()),
            "bce_grip": float(loss_grip_bce.item()),
            "fm_base": float(loss_base.item()),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        images: torch.Tensor,
        state_seq: torch.Tensor,
        hist_head_images: Optional[torch.Tensor] = None,
        hist_head_tokens: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        num_samples: int = 1,
        grip_thresh: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample clean native 19-D [B, chunk_size, 19] action chunk + current pooled head token for history cache."""
        state_norm = self.normalize_state(state_seq)
        ctx, cur_head_pooled = self.encode_context(
            images,
            state_norm,
            hist_head_images=hist_head_images,
            hist_head_tokens=hist_head_tokens,
        )
        k = max(1, int(num_samples))
        if k > 1 and ctx.shape[0] == 1:
            ctx_k = ctx.expand(k, -1, -1).contiguous()
            st_k = state_norm.expand(k, -1, -1).contiguous() if state_norm.ndim == 3 else state_norm.expand(k, -1).contiguous()
            act_norm_k, grip_probs_k = self.action_expert.sample_euler(ctx_k, st_k, num_steps=num_steps)
            act_23_k = act_norm_k.float() * self.action_std.float() + self.action_mean.float()
            # Average in continuous 23-D space (6D rotation averages smoothly without quat sign-flip!)
            act_23 = act_23_k.mean(dim=0, keepdim=True)
            grip_probs = grip_probs_k.mean(dim=0, keepdim=True)
        else:
            act_norm, grip_probs = self.action_expert.sample_euler(ctx, state_norm, num_steps=num_steps)
            act_23 = act_norm.float() * self.action_std.float() + self.action_mean.float()

        actions_19d = flow23d_to_actions_19d(act_23, grip_close_probs=grip_probs, grip_thresh=grip_thresh)
        return actions_19d, cur_head_pooled

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
        full_sd = self.state_dict()
        return {k: v.detach().cpu() for k, v in full_sd.items() if k in trainable_names}

    def load_trainable_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            print(f"[FearMambaPolicy] Warning: {len(unexpected)} unexpected keys when loading checkpoint.", flush=True)
        _ = missing
