"""fear_mamba core architecture:
1. Pretrained DINOv3 ViT-H+/16 (840M, frozen, NO spatial pooling -> 588 x 1280 tokens)
2. Pure-PyTorch Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention High-Level Policy (trained from scratch)
3. Pretrained BAGEL-7B-MoT World Model (4-bit NF4 + LoRA)
4. Pretrained lerobot/pi05_base Gemma Flow-Matching Action Expert (10-step Euler ODE)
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
        # cond: [B, cond_dim]
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale, shift = self.cond_proj(cond.to(self.cond_proj.weight.dtype)).float().chunk(2, dim=-1)
        out = normed * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return out.to(dtype=x.dtype)


# ==============================================================================
# 1. Pretrained DINOv3 ViT-H+/16 (NO spatial pooling)
# ==============================================================================


class DINOv3NoPoolBackbone(nn.Module):
    """Frozen pretrained DINOv3 ViT-H+/16 returning ALL unpooled patch tokens [B, 3*196, 1280]."""

    def __init__(
        self,
        model_id: str = "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        embed_dim: int = 1280,
        patches_per_cam: int = 196,
        freeze: bool = True,
        mock: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.embed_dim = embed_dim
        self.patches_per_cam = patches_per_cam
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

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Args: images [B, C_cams, 3, 224, 224] in [0, 1]. Returns [B, C_cams*196, 1280]."""
        bsz, n_cams, c, h, w = images.shape
        x = images.reshape(bsz * n_cams, c, h, w)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        if self.mock:
            with torch.set_grad_enabled(not self.freeze):
                feat = self.backbone(x)  # [B*C, D, 14, 14]
            tokens = feat.flatten(2).transpose(1, 2)  # [B*C, 196, D]
        else:
            bb_dtype = next(self.backbone.parameters()).dtype
            with torch.set_grad_enabled(not self.freeze):
                out = self.backbone(pixel_values=x.to(dtype=bb_dtype))
            hidden = out.last_hidden_state  # [B*C, 1 + num_reg + 196, D]
            skip = 1 + self.num_register_tokens
            if hidden.shape[1] >= skip + self.patches_per_cam:
                tokens = hidden[:, skip : skip + self.patches_per_cam, :]
            else:
                tokens = hidden[:, -self.patches_per_cam :, :]

        return tokens.reshape(bsz, n_cams * tokens.shape[1], self.embed_dim)


# ==============================================================================
# 2. Pure-PyTorch Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention
#    Zero custom CUDA C++ extensions (works natively on RTX 5090 sm_120 & RTX 3060)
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
        # Project to [z (d_inner), x (d_inner), B (d_state), C (d_state), dt (nheads)]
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

        # Mamba-2 scalar-per-head log-decay A, skip connection D, and dt bias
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
        """Exact Mamba-2 Structured State Space Duality (SSD) in chunked Tensor-Core matmuls.

        Shapes:
            x:  [B, L, H, P]
            dt: [B, L, H]
            A:  [H] (negative)
            B:  [B, L, N]
            C:  [B, L, N]
        """
        bsz, seq_len, nheads, headdim = x.shape
        blk = self.chunk_size
        pad = (blk - (seq_len % blk)) % blk
        if pad > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
            dt = F.pad(dt, (0, 0, 0, pad))
            B = F.pad(B, (0, 0, 0, pad))
            C = F.pad(C, (0, 0, 0, pad))

        n_chunks = x.shape[1] // blk
        # Compute in float32 for numerical stability of exp(segsum), cast back at output
        x_dt = (x.float() * dt.float().unsqueeze(-1)).view(bsz, n_chunks, blk, nheads, headdim)
        a_dt = (dt.float() * A.float().view(1, 1, nheads)).view(bsz, n_chunks, blk, nheads)
        B_c = B.float().view(bsz, n_chunks, blk, self.d_state)
        C_c = C.float().view(bsz, n_chunks, blk, self.d_state)

        # Permute a_dt to [B, H, C_chunks, blk]
        a_perm = a_dt.permute(0, 3, 1, 2)
        a_cumsum = torch.cumsum(a_perm, dim=-1)

        # 1. Intra-chunk (diagonal blocks): Y_diag = (L * (C B^T)) @ (dt * X)
        L = torch.exp(_segsum(a_perm).clamp(max=0.0))  # [B, H, C_chunks, blk, blk]
        CB = torch.einsum("bcln,bcsn->bcls", C_c, B_c)  # [B, C_chunks, blk, blk]
        Y_diag = torch.einsum("bhcls,bcls,bcshp->bclhp", L, CB, x_dt)

        # 2. Compute intra-chunk final states
        decay_to_end = torch.exp((a_cumsum[..., -1:] - a_cumsum).clamp(max=0.0))  # [B, H, C_chunks, blk]
        states = torch.einsum("bcln,bhcl,bclhp->bchpn", B_c, decay_to_end, x_dt)  # [B, C_chunks, H, P, N]

        # 3. Inter-chunk recurrence across chunks (typically only ~10 chunks for 589 tokens!)
        chunk_decay = torch.exp(a_cumsum[..., -1].clamp(max=0.0))  # [B, H, C_chunks]
        prev_state = torch.zeros(bsz, nheads, headdim, self.d_state, device=x.device, dtype=torch.float32)
        init_states: List[torch.Tensor] = []
        for c_idx in range(n_chunks):
            init_states.append(prev_state)
            d_c = chunk_decay[:, :, c_idx].unsqueeze(-1).unsqueeze(-1)
            prev_state = prev_state * d_c + states[:, c_idx]
        chunk_init = torch.stack(init_states, dim=1)  # [B, C_chunks, H, P, N]

        # 4. State-to-output off-diagonal contribution
        decay_from_start = torch.exp(a_cumsum.clamp(max=0.0))  # [B, H, C_chunks, blk]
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

        # Causal depthwise Conv1d + SiLU
        xBC_conv = self.conv1d(xBC.transpose(1, 2))[..., : u.shape[1]].transpose(1, 2)
        xBC_conv = F.silu(xBC_conv)
        x, B, C = torch.split(xBC_conv, [self.d_inner, self.d_state, self.d_state], dim=-1)

        x_heads = x.view(u.shape[0], u.shape[1], self.nheads, self.headdim)
        dt_pos = F.softplus(dt + self.dt_bias)
        A = -torch.exp(self.A_log)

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
    """Cross-attention bottleneck mapping 589 encoded tokens -> num_latents tokens for Action Expert."""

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
    """8-layer Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention encoder trained from scratch."""

    def __init__(
        self,
        vision_embed_dim: int = 1280,
        state_dim: int = 77,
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
        patches_per_cam: int = 196,
        num_latents: int = 64,
        dropout: float = 0.05,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.num_cameras = num_cameras
        self.patches_per_cam = patches_per_cam
        self.use_grad_checkpoint = use_grad_checkpoint

        self.cam_embed = nn.Parameter(torch.randn(1, num_cameras, 1, d_model) * 0.02)
        self.patch_pos_embed = nn.Parameter(torch.randn(1, 1, patches_per_cam, d_model) * 0.02)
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

    def forward(self, vis_tokens: torch.Tensor, state_norm: torch.Tensor) -> torch.Tensor:
        """Args: vis_tokens [B, 588, 1280], state_norm [B, 77]. Returns [B, num_latents, d_model]."""
        bsz = vis_tokens.shape[0]
        v = self.vis_proj(vis_tokens)
        v = v.view(bsz, self.num_cameras, self.patches_per_cam, -1)
        v = v + self.cam_embed.to(v.dtype) + self.patch_pos_embed.to(v.dtype)
        v = v.reshape(bsz, self.num_cameras * self.patches_per_cam, -1)

        s = self.state_proj(state_norm).unsqueeze(1)
        x = torch.cat([v, s], dim=1)  # [B, 589, d_model]

        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = self.final_norm(x)
        return self.resampler(x)


# ==============================================================================
# 3. Pretrained BAGEL-7B-MoT World Model (4-bit NF4 + LoRA)
# ==============================================================================


def _load_bagel_understanding_backbone(
    model_id: str,
    quant_cfg: Any,
    compute_dtype: torch.dtype,
) -> Tuple[nn.Module, int]:
    """Load BAGEL-7B-MoT's Qwen2+QK-Norm understanding backbone from ema.safetensors (supports 4-bit NF4)."""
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

    # Fallback to standard AutoModel if a custom non-BAGEL model_id is configured
    if raw_cfg.get("model_type") != "bagel" and "llm_config" not in raw_cfg:
        base = AutoModel.from_pretrained(
            model_id,
            quantization_config=quant_cfg,
            dtype=compute_dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        hidden_dim = int(getattr(base.config, "hidden_size", 3584))
        return base, hidden_dim

    llm_dict = dict(raw_cfg.get("llm_config", {}))
    qk_norm = bool(llm_dict.pop("qk_norm", True))
    llm_dict.pop("layer_module", None)
    qwen_cfg = Qwen2Config(**llm_dict)
    qwen_cfg.qk_norm = qk_norm

    class BagelQwen2Attention(Qwen2Attention):
        """BAGEL's Qwen2 self-attention with per-head RMSNorm (q_norm / k_norm)."""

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
                attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                    attn_impl, eager_attention_forward
                )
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

    # Create a lightweight symlinked directory view so HF from_pretrained streams ONLY
    # language_model.model.* into 4-bit NF4 without requiring ae.safetensors from the index.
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
    """Wraps ByteDance-Seed/BAGEL-7B-MoT in 4-bit NF4 + LoRA to provide world-model context tokens."""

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
        enabled: bool = True,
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

        # Attach LoRA to language/world-model attention projections
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.bagel = get_peft_model(base, lora_cfg)

        # Pre-tokenize fixed ChamberServiceTask prompt once
        enc = self.tokenizer(task_prompt, return_tensors="pt", add_special_tokens=True)
        self.register_buffer("prompt_ids", enc["input_ids"], persistent=False)
        self.register_buffer("prompt_mask", enc["attention_mask"], persistent=False)

        # Visual-to-BAGEL bridge & output resampler -> [B, context_tokens, d_out]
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
        """Args: images [B, 3, 3, 224, 224] in [0, 1]. Returns [B, context_tokens, d_out] or None."""
        if not self.enabled or self.bagel is None:
            return None

        bsz, n_cams, c, h, w = images.shape
        device = images.device
        # Normalize to [-1, 1] for BAGEL visual bridge
        x = (images.reshape(bsz * n_cams, c, h, w) * 2.0) - 1.0
        v_feat = self.vis_to_bagel(x.to(self.vis_to_bagel[0].weight.dtype))  # [B*3, H_bagel, 7, 7]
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
# 4. Pretrained lerobot/pi05_base Flow-Matching Action Expert (10-Step Euler ODE)
# ==============================================================================


def _sinusoidal_timestep_embed(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous flow time tau in [0, 1]."""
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
    """Exact pi0/pi0.5 Gemma Action Expert transformer block (GQA 8:1, head_dim=256, SwiGLU, AdaRMS)."""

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

    def forward(self, x: torch.Tensor, time_cond: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.input_layernorm(x, time_cond)
        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn)

        h2 = self.post_attention_layernorm(x, time_cond)
        mlp = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        return x + mlp


class Pi05PretrainedFlowExpert(nn.Module):
    """18-layer Gemma Flow-Matching Action Expert initialized from lerobot/pi05_base pretrained weights."""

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
        state_dim: int = 77,
        action_dim: int = 20,
        chunk_size: int = 16,
        num_flow_steps: int = 10,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.num_flow_steps = num_flow_steps
        self.use_grad_checkpoint = use_grad_checkpoint

        self.state_in_proj = nn.Linear(state_dim, hidden_size)
        self.action_in_proj = nn.Linear(action_dim, hidden_size)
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
        self.action_out_proj = nn.Linear(hidden_size, action_dim)

        if load_pretrained:
            self._load_pretrained_pi05_weights(pi05_model_id)

    def _load_pretrained_pi05_weights(self, model_id: str) -> None:
        """Load pretrained gemma_expert.* weights directly from lerobot/pi05_base safetensors on HF Hub."""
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
            # Map lerobot/pi05_base key layout:
            # model.paligemma_with_expert.gemma_expert.model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
            # model.paligemma_with_expert.gemma_expert.model.layers.{i}.mlp.{gate,up,down}_proj.weight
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

    def predict_velocity(
        self,
        context_tokens: torch.Tensor,
        state_norm: torch.Tensor,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        """Predict conditional flow velocity v_theta(A_tau, o_t, tau) of shape [B, chunk_size, action_dim]."""
        w_dtype = self.state_in_proj.weight.dtype
        time_emb = _sinusoidal_timestep_embed(tau, self.hidden_size).to(dtype=w_dtype)
        time_cond = self.time_mlp(time_emb)

        st_tok = self.state_in_proj(state_norm.to(dtype=w_dtype)).unsqueeze(1)
        act_tok = self.action_in_proj(noisy_actions.to(dtype=w_dtype)) + self.action_pos_embed.to(dtype=w_dtype)

        seq = torch.cat([context_tokens.to(dtype=w_dtype), st_tok, act_tok], dim=1)
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                seq = checkpoint(layer, seq, time_cond, use_reentrant=False)
            else:
                seq = layer(seq, time_cond)

        act_out = self.final_norm(seq[:, -self.chunk_size :, :], time_cond)
        return self.action_out_proj(act_out)

    @torch.no_grad()
    def sample_euler(
        self,
        context_tokens: torch.Tensor,
        state_norm: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Integrate ODE from Gaussian noise A_0 ~ N(0, I) to clean normalized actions A_1 in K Euler steps."""
        steps = int(num_steps or self.num_flow_steps)
        bsz = state_norm.shape[0]
        device = state_norm.device
        dtype = context_tokens.dtype

        a_t = torch.randn(bsz, self.chunk_size, self.action_dim, device=device, dtype=dtype)
        dt = 1.0 / float(steps)
        for i in range(steps):
            tau = torch.full((bsz,), float(i) * dt, device=device, dtype=torch.float32)
            v = self.predict_velocity(context_tokens, state_norm, a_t, tau)
            a_t = a_t + dt * v
        return a_t


# ==============================================================================
# 5. Full FearMambaPolicy Wrapper (Trainable-Only Checkpointing + Loss)
# ==============================================================================


class FearMambaPolicy(nn.Module):
    """Complete fear_mamba VLA policy combining DINOv3 + Hybrid Mamba-2/Attn + BAGEL + pi0.5 Flow Expert."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        mock_backbones: bool = False,
        inference_only: bool = False,
    ) -> None:
        super().__init__()
        mcfg = cfg["model"]
        tcfg = cfg.get("training", {})
        task_prompt = cfg.get("task", {}).get("prompt", "Service the semiconductor chamber.")

        self.state_dim = int(mcfg["state_dim"])
        self.action_dim = int(mcfg["action_dim"])
        self.chunk_size = int(mcfg["chunk_size"])
        self.num_flow_steps = int(mcfg.get("num_flow_steps", 10))
        grad_ckpt = False if inference_only else bool(tcfg.get("gradient_checkpointing", True))

        self.register_buffer("state_mean", torch.zeros(self.state_dim))
        self.register_buffer("state_std", torch.ones(self.state_dim))
        self.register_buffer("action_mean", torch.zeros(self.action_dim))
        self.register_buffer("action_std", torch.ones(self.action_dim))

        # 1. Pretrained Frozen DINOv3 ViT-H+/16 (NO spatial pooling)
        self.vision = DINOv3NoPoolBackbone(
            model_id=mcfg["vision_model_id"],
            embed_dim=int(mcfg["vision_embed_dim"]),
            patches_per_cam=int(mcfg["patches_per_cam"]),
            freeze=bool(mcfg.get("freeze_vision", True)),
            mock=mock_backbones,
        )

        # 2. Hybrid Mamba-2 (SSD) + Native SDPA FlashAttention High-Level Policy (Trained From Scratch)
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
            num_cameras=len(cfg["dataset"]["cameras"]),
            patches_per_cam=int(mcfg["patches_per_cam"]),
            num_latents=int(mcfg["high_level_latents"]),
            dropout=float(mcfg.get("dropout", 0.05)),
            use_grad_checkpoint=grad_ckpt,
        )

        # 3. Pretrained BAGEL-7B-MoT World Model (4-bit NF4 + LoRA)
        use_bagel = bool(mcfg.get("use_bagel", True)) and (not mock_backbones)
        expert_dim = int(mcfg["expert_hidden_size"])
        self.world_model = BagelWorldModelWrapper(
            model_id=mcfg["bagel_model_id"],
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

        # 4. Pretrained lerobot/pi05_base Gemma Flow-Matching Action Expert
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
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
            num_flow_steps=self.num_flow_steps,
            use_grad_checkpoint=grad_ckpt,
        )

        self.eef_weight = float(tcfg.get("eef_weight", 2.5))
        self.quat_weight = float(tcfg.get("quat_weight", 2.5))
        self.grip_weight = float(tcfg.get("grip_weight", 2.0))
        self.base_weight = float(tcfg.get("base_weight", 1.0))

    def set_norm_stats(self, stats: Dict[str, torch.Tensor]) -> None:
        self.state_mean.copy_(stats["state_mean"].to(self.state_mean.device))
        self.state_std.copy_(stats["state_std"].to(self.state_std.device))
        self.action_mean.copy_(stats["action_mean"].to(self.action_mean.device))
        self.action_std.copy_(stats["action_std"].to(self.action_std.device))

    def encode_context(self, images: torch.Tensor, state_norm: torch.Tensor) -> torch.Tensor:
        vis_tokens = self.vision(images)  # [B, 3*patches_per_cam, D_vis] (no pooling!)
        hl_dtype = self.high_level.cam_embed.dtype
        hl_tokens = self.hl_to_expert(
            self.high_level(vis_tokens.to(dtype=hl_dtype), state_norm.to(dtype=hl_dtype))
        )
        wm_tokens = self.world_model(images)
        if wm_tokens is not None:
            return torch.cat([hl_tokens, wm_tokens.to(hl_tokens.dtype)], dim=1)
        return hl_tokens

    def forward_loss(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        state_noise_std: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Conditional Flow Matching loss with pi0.5 Beta time schedule + sign-invariant quaternion loss."""
        state_norm = (state - self.state_mean) / torch.clamp(self.state_std, min=1e-5)
        if self.training and state_noise_std > 0.0:
            state_norm = state_norm + torch.randn_like(state_norm) * state_noise_std

        act_std_c = torch.clamp(self.action_std, min=1e-5)
        actions_norm = (actions - self.action_mean) / act_std_c

        bsz = actions.shape[0]
        device = actions.device
        # pi0 / pi0.5 Beta(1.5, 1.0) flow-time sampling emphasizing low-noise precision
        beta_dist = torch.distributions.Beta(
            torch.tensor(1.5, device=device), torch.tensor(1.0, device=device)
        )
        tau = beta_dist.sample((bsz,)) * 0.999 + 0.001  # [B] in (0.001, 1.0)

        noise = torch.randn_like(actions_norm)
        tau_view = tau.view(bsz, 1, 1).to(actions_norm.dtype)
        noisy_actions = tau_view * actions_norm + (1.0 - tau_view) * noise
        target_v = actions_norm - noise

        ctx = self.encode_context(images, state_norm)
        pred_v = self.action_expert.predict_velocity(ctx, state_norm, noisy_actions, tau)

        # Component-wise Flow Matching MSE
        loss_xyz = 0.5 * (
            F.mse_loss(pred_v[..., 0:3], target_v[..., 0:3])
            + F.mse_loss(pred_v[..., 7:10], target_v[..., 7:10])
        )
        loss_grip = F.mse_loss(pred_v[..., 14:16], target_v[..., 14:16])
        loss_base = F.mse_loss(pred_v[..., 16:20], target_v[..., 16:20])

        # Sign-invariant quaternion loss in reconstructed clean action space (handles q == -q)
        pred_a1_norm = noisy_actions + (1.0 - tau_view) * pred_v
        pred_raw = pred_a1_norm * act_std_c + self.action_mean
        tgt_raw = actions
        ql = torch.minimum(
            (pred_raw[..., 3:7] - tgt_raw[..., 3:7]).pow(2).mean(dim=-1),
            (pred_raw[..., 3:7] + tgt_raw[..., 3:7]).pow(2).mean(dim=-1),
        ).mean()
        qr = torch.minimum(
            (pred_raw[..., 10:14] - tgt_raw[..., 10:14]).pow(2).mean(dim=-1),
            (pred_raw[..., 10:14] + tgt_raw[..., 10:14]).pow(2).mean(dim=-1),
        ).mean()
        loss_quat = 0.5 * (ql + qr)

        denom = self.eef_weight + self.quat_weight + self.grip_weight + self.base_weight
        total = (
            self.eef_weight * loss_xyz
            + self.quat_weight * loss_quat
            + self.grip_weight * loss_grip
            + self.base_weight * loss_base
        ) / denom

        return total, {
            "total": float(total.item()),
            "fm_xyz": float(loss_xyz.item()),
            "fm_quat": float(loss_quat.item()),
            "fm_grip": float(loss_grip.item()),
            "fm_base": float(loss_base.item()),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample clean [B, chunk_size, 20] actions via 10-step Euler ODE and unit-normalize arm quaternions."""
        state_norm = (state - self.state_mean) / torch.clamp(self.state_std, min=1e-5)
        ctx = self.encode_context(images, state_norm)
        act_norm = self.action_expert.sample_euler(ctx, state_norm, num_steps=num_steps)
        actions = act_norm.float() * self.action_std + self.action_mean

        # Ensure unit quaternions for left arm [3:7] and right arm [10:14] (Isaac Sim gRPC validity check)
        for sl in (slice(3, 7), slice(10, 14)):
            q = actions[..., sl]
            q_norm = torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-6)
            actions[..., sl] = q / q_norm
        return actions

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract ONLY trainable parameters (excludes frozen DINOv3 & frozen 4-bit BAGEL base weights)."""
        trainable_names = {name for name, p in self.named_parameters() if p.requires_grad}
        full_sd = self.state_dict()
        return {k: v.detach().cpu() for k, v in full_sd.items() if k in trainable_names}

    def load_trainable_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            print(f"[FearMambaPolicy] Warning: {len(unexpected)} unexpected keys when loading checkpoint.", flush=True)
        # Missing keys are expected (frozen DINOv3 + frozen 4-bit BAGEL base weights)
        _ = missing
