#!/usr/bin/env python3
"""
Standalone inference script for Zeta-Chroma (pixel-space DiT).

Architecture: NextDiT / ZImage-style single-stream transformer with pixel-space
SimpleMLPAdaLN decoder.  Text encoder: Qwen3ForCausalLM from Z-Image-Turbo.

Usage:
    uv run python inference.py --prompt "a cat sitting on a windowsill"
    uv run python inference.py --prompt "a landscape" --width 1024 --height 1024 --steps 30
    uv run python inference.py --prompt "a portrait" --negative_prompt "blurry" --cfg_scale 3.0
"""

from __future__ import annotations

import argparse
import math
from functools import lru_cache
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0):
    """Standard sinusoidal timestep embedding (cos first, then sin)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding.to(t.dtype) if torch.is_floating_point(t) else embedding


# ──────────────────────────────────────────────────────────────────────────────
# RoPE  (from Flux / Lumina — rotation-matrix style)
# ──────────────────────────────────────────────────────────────────────────────

def rope(pos: torch.Tensor, dim: int, theta: float) -> torch.Tensor:
    """Compute rotation matrices for RoPE.

    pos : (B, N)       – position ids
    Returns : (B, N, dim//2, 2, 2)
    """
    assert dim % 2 == 0
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(torch.float64), omega)
    cos_out = torch.cos(out)
    sin_out = torch.sin(out)
    # Stack as 2x2 rotation matrices: [[cos, -sin], [sin, cos]]
    rot = torch.stack([cos_out, -sin_out, sin_out, cos_out], dim=-1)
    rot = rot.reshape(*out.shape, 2, 2)
    return rot.float()


class EmbedND(nn.Module):
    """N-dimensional RoPE embedder (concatenates per-axis rotations)."""

    def __init__(self, dim: int, theta: float, axes_dim: List[int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, N, n_axes) → (B, 1, N, dim//2, 2, 2)"""
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )
        return emb.unsqueeze(1)


def apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """Apply RoPE rotation to queries and keys.

    xq, xk : (B, H, N, head_dim)
    freqs_cis : (B, 1, N, head_dim//2, 2, 2)
    """
    xq_r = _apply_rope_single(xq, freqs_cis)
    xk_r = _apply_rope_single(xk, freqs_cis)
    return xq_r, xk_r


def _apply_rope_single(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to a single tensor (q or k).

    x : (B, N, H, D)       — queries or keys before head transpose
    freqs_cis : (B, N, 1, D//2, 2, 2) — rotation matrices
    """
    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)  # (B, N, H, D//2, 1, 2)
    # freqs_cis: (B, N, 1, D//2, 2, 2) — broadcasts over H
    x_out = freqs_cis[..., 0] * x_[..., 0]            # (B, N, H, D//2, 2)
    x_out = x_out + freqs_cis[..., 1] * x_[..., 1]
    return x_out.reshape(*x.shape).type_as(x)


# ──────────────────────────────────────────────────────────────────────────────
# Timestep Embedder
# ──────────────────────────────────────────────────────────────────────────────

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256,
                 output_size: int | None = None):
        super().__init__()
        if output_size is None:
            output_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, output_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        t_freq = timestep_embedding(t, self.frequency_embedding_size).to(dtype)
        return self.mlp(t_freq)


# ──────────────────────────────────────────────────────────────────────────────
# Attention
# ──────────────────────────────────────────────────────────────────────────────

class JointAttention(nn.Module):
    """Multi-head self-attention with separate Q/K/V projections and QK-norm."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int | None = None,
                 qk_norm: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        # Lumina/ZImage uses combined QKV
        self.qkv = nn.Linear(dim, (n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=False)
        self.out = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
            self.k_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None,
                freqs_cis: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x)
        xq, xk, xv = torch.split(qkv, [
            self.n_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
        ], dim=-1)

        xq = xq.view(B, N, self.n_heads, self.head_dim)
        xk = xk.view(B, N, self.n_kv_heads, self.head_dim)
        xv = xv.view(B, N, self.n_kv_heads, self.head_dim)

        xq = self.q_norm(xq)
        xk = self.k_norm(xk)

        # Apply RoPE BEFORE transposing to (B, H, N, D)
        # freqs_cis: (B, N, 1, D//2, 2, 2) — broadcasts over H dim
        xq, xk = apply_rope(xq, xk, freqs_cis)

        # (B, N, H, D) → (B, H, N, D)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # GQA repeat
        if self.n_rep > 1:
            xk = xk.unsqueeze(2).repeat(1, 1, self.n_rep, 1, 1).flatten(1, 2)
            xv = xv.unsqueeze(2).repeat(1, 1, self.n_rep, 1, 1).flatten(1, 2)

        # SDPA
        out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, N, -1)
        return self.out(out)


# ──────────────────────────────────────────────────────────────────────────────
# Feed-forward (SwiGLU)
# ──────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 256,
                 ffn_dim_multiplier: float | None = None):
        super().__init__()
        # Standard LLaMA SwiGLU FFN sizing: 2/3 reduction then optional multiplier
        hd = int(2 * hidden_dim / 3)
        if ffn_dim_multiplier is not None:
            hd = int(ffn_dim_multiplier * hd)
        hd = multiple_of * ((hd + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hd, bias=False)
        self.w2 = nn.Linear(hd, dim, bias=False)
        self.w3 = nn.Linear(dim, hd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ──────────────────────────────────────────────────────────────────────────────
# Transformer Block (single-stream, AdaLN or plain)
# ──────────────────────────────────────────────────────────────────────────────

class JointTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, dim: int, n_heads: int,
                 n_kv_heads: int | None, multiple_of: int, ffn_dim_multiplier: float,
                 norm_eps: float, qk_norm: bool, modulation: bool = True,
                 z_image_modulation: bool = False):
        super().__init__()
        self.dim = dim
        self.modulation = modulation

        self.attention = JointAttention(dim, n_heads, n_kv_heads, qk_norm)
        self.feed_forward = FeedForward(dim, dim, multiple_of, ffn_dim_multiplier)

        self.attention_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.attention_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

        if modulation:
            if z_image_modulation:
                self.adaLN_modulation = nn.Sequential(
                    nn.Linear(min(dim, 256), 4 * dim, bias=True),
                )
            else:
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(min(dim, 1024), 4 * dim, bias=True),
                )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None,
                freqs_cis: torch.Tensor,
                adaln_input: torch.Tensor | None = None) -> torch.Tensor:
        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)

            x = x + gate_msa.unsqueeze(1).tanh() * self.attention_norm2(
                self.attention(
                    self.attention_norm1(x) * (1 + scale_msa.unsqueeze(1)),
                    mask,
                    freqs_cis,
                )
            )
            x = x + gate_mlp.unsqueeze(1).tanh() * self.ffn_norm2(
                self.feed_forward(
                    self.ffn_norm1(x) * (1 + scale_mlp.unsqueeze(1)),
                )
            )
        else:
            x = x + self.attention_norm2(
                self.attention(self.attention_norm1(x), mask, freqs_cis)
            )
            x = x + self.ffn_norm2(
                self.feed_forward(self.ffn_norm1(x))
            )
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Pixel-Space Decoder: NerfEmbedder + PixelResBlock + DCTFinalLayer
# ──────────────────────────────────────────────────────────────────────────────

class NerfEmbedder(nn.Module):
    """DCT-like positional encoding for pixel patches."""

    def __init__(self, in_channels: int, hidden_size_input: int, max_freqs: int = 8):
        super().__init__()
        self.max_freqs = max_freqs
        self.embedder = nn.Sequential(
            nn.Linear(in_channels + max_freqs ** 2, hidden_size_input)
        )

    @lru_cache(maxsize=4)
    def fetch_pos(self, patch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos_x = torch.linspace(0, 1, patch_size, device=device, dtype=dtype)
        pos_y = torch.linspace(0, 1, patch_size, device=device, dtype=dtype)
        pos_y, pos_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
        pos_x = pos_x.reshape(-1, 1, 1)
        pos_y = pos_y.reshape(-1, 1, 1)

        freqs = torch.linspace(0, self.max_freqs - 1, self.max_freqs, dtype=dtype, device=device)
        freqs_x = freqs[None, :, None]
        freqs_y = freqs[None, None, :]
        coeffs = (1 + freqs_x * freqs_y) ** -1
        dct_x = torch.cos(pos_x * freqs_x * torch.pi)
        dct_y = torch.cos(pos_y * freqs_y * torch.pi)
        dct = (dct_x * dct_y * coeffs).view(1, -1, self.max_freqs ** 2)
        return dct

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        B, P2, C = inputs.shape
        patch_size = int(P2 ** 0.5)
        dct = self.fetch_pos(patch_size, inputs.device, inputs.dtype).repeat(B, 1, 1)
        inputs = torch.cat((inputs, dct), dim=-1)
        return self.embedder(inputs)


class PixelResBlock(nn.Module):
    """Residual block with AdaLN modulation."""

    def __init__(self, channels: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = self.in_ln(x) * (1 + scale) + shift
        h = self.mlp(h)
        return x + gate * h


class DCTFinalLayer(nn.Module):
    def __init__(self, model_channels: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class SimpleMLPAdaLN(nn.Module):
    """Small MLP decoder head for the pixel-space variant."""

    def __init__(self, in_channels: int, model_channels: int, out_channels: int,
                 z_channels: int, num_res_blocks: int, max_freqs: int = 8):
        super().__init__()
        self.cond_embed = nn.Linear(z_channels, model_channels)
        self.input_embedder = NerfEmbedder(in_channels, model_channels, max_freqs)
        self.res_blocks = nn.ModuleList([
            PixelResBlock(model_channels) for _ in range(num_res_blocks)
        ])
        self.final_layer = DCTFinalLayer(model_channels, out_channels)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # x: [B*N, 1, P²*C],  c: [B*N, dim]
        x = self.input_embedder(x)
        y = self.cond_embed(c).unsqueeze(1)
        for block in self.res_blocks:
            x = block(x, y)
        return self.final_layer(x)


# ──────────────────────────────────────────────────────────────────────────────
# FinalLayer (backbone — only used by NextDiT, not pixel-space variant
# but we define it for structural completeness; it gets deleted in PixelSpace init)
# ──────────────────────────────────────────────────────────────────────────────

class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int,
                 z_image_modulation: bool = False):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        min_mod = 256 if z_image_modulation else 1024
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, min_mod), hidden_size, bias=True),
        )

    def forward(self, x, c):
        scale = self.adaLN_modulation(c)
        x = self.norm_final(x) * (1 + scale.unsqueeze(1))
        return self.linear(x)


# ──────────────────────────────────────────────────────────────────────────────
# NextDiT — the full backbone
# ──────────────────────────────────────────────────────────────────────────────

def pad_to_patch_size(x: torch.Tensor, patch_size: Tuple[int, int]) -> torch.Tensor:
    """Pad image tensor so H,W are divisible by patch_size."""
    _, _, h, w = x.shape
    ph, pw = patch_size
    pad_h = (ph - h % ph) % ph
    pad_w = (pw - w % pw) % pw
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0)
    return x


def pad_zimage(feats: torch.Tensor, pad_token: torch.Tensor,
               pad_tokens_multiple: int) -> Tuple[torch.Tensor, int]:
    pad_extra = (-feats.shape[1]) % pad_tokens_multiple
    if pad_extra > 0:
        feats = torch.cat([
            feats,
            pad_token.to(device=feats.device, dtype=feats.dtype).unsqueeze(0).repeat(
                feats.shape[0], pad_extra, 1
            ),
        ], dim=1)
    return feats, pad_extra


class NextDiTPixelSpace(nn.Module):
    """Pixel-space NextDiT with SimpleMLPAdaLN decoder."""

    def __init__(
        self,
        patch_size: int = 32,
        in_channels: int = 3,
        dim: int = 3840,
        n_layers: int = 30,
        n_refiner_layers: int = 2,
        n_heads: int = 30,
        n_kv_heads: int | None = None,
        multiple_of: int = 256,
        ffn_dim_multiplier: float = 4.0,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        cap_feat_dim: int = 2560,
        axes_dims: List[int] = (32, 48, 48),
        axes_lens: List[int] = (1536, 512, 512),
        rope_theta: float = 256.0,
        time_scale: float = 1000.0,
        pad_tokens_multiple: int | None = 128,
        # Decoder params
        decoder_hidden_size: int = 3840,
        decoder_num_res_blocks: int = 4,
        decoder_max_freqs: int = 8,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.dim = dim
        self.n_heads = n_heads
        self.time_scale = time_scale
        self.pad_tokens_multiple = pad_tokens_multiple

        # Input embedder: flatten patch → dim
        self.x_embedder = nn.Linear(patch_size * patch_size * in_channels, dim, bias=True)

        # Noise & context refiners
        self.noise_refiner = nn.ModuleList([
            JointTransformerBlock(i, dim, n_heads, n_kv_heads, multiple_of,
                                 ffn_dim_multiplier, norm_eps, qk_norm,
                                 modulation=True, z_image_modulation=True)
            for i in range(n_refiner_layers)
        ])
        self.context_refiner = nn.ModuleList([
            JointTransformerBlock(i, dim, n_heads, n_kv_heads, multiple_of,
                                 ffn_dim_multiplier, norm_eps, qk_norm,
                                 modulation=False)
            for i in range(n_refiner_layers)
        ])

        # Timestep embedder
        self.t_embedder = TimestepEmbedder(
            hidden_size=min(dim, 1024),  # = 1024
            frequency_embedding_size=256,
            output_size=256,  # z_image_modulation=True
        )

        # Caption embedder: RMSNorm → Linear
        self.cap_embedder = nn.Sequential(
            nn.RMSNorm(cap_feat_dim, eps=norm_eps, elementwise_affine=True),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        # Main transformer layers
        self.layers = nn.ModuleList([
            JointTransformerBlock(i, dim, n_heads, n_kv_heads, multiple_of,
                                 ffn_dim_multiplier, norm_eps, qk_norm,
                                 modulation=True, z_image_modulation=True)
            for i in range(n_layers)
        ])

        # Padding tokens
        if pad_tokens_multiple is not None:
            self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
            self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        # RoPE embedder
        assert dim // n_heads == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        self.rope_embedder = EmbedND(dim=dim // n_heads, theta=rope_theta, axes_dim=list(axes_dims))

        # Pixel-space decoder (replaces final_layer)
        dec_in_ch = patch_size ** 2 * in_channels  # 32*32*3 = 3072
        self.dec_net = SimpleMLPAdaLN(
            in_channels=dec_in_ch,
            model_channels=decoder_hidden_size,
            out_channels=dec_in_ch,
            z_channels=dim,
            num_res_blocks=decoder_num_res_blocks,
            max_freqs=decoder_max_freqs,
        )

        # x0 prediction marker
        self.register_buffer("__x0__", torch.tensor([]))

    # ── Embedding helpers ──────────────────────────────────────────────────

    def embed_cap(self, cap_feats: torch.Tensor, offset: float = 0,
                  bsz: int = 1, device=None, dtype=None):
        """Embed caption features and generate their RoPE position ids."""
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats_len = cap_feats.shape[1]
        if self.pad_tokens_multiple is not None:
            cap_feats, _ = pad_zimage(cap_feats, self.cap_pad_token, self.pad_tokens_multiple)

        cap_pos_ids = torch.zeros(bsz, cap_feats.shape[1], 3, dtype=torch.float32, device=device)
        cap_pos_ids[:, :, 0] = torch.arange(cap_feats.shape[1], dtype=torch.float32, device=device) + 1.0 + offset
        freqs_cis = self.rope_embedder(cap_pos_ids).movedim(1, 2)
        return cap_feats, freqs_cis, cap_feats_len

    def pos_ids_x(self, start_t: float, H_tokens: int, W_tokens: int,
                  batch_size: int, device):
        """Generate 3D position ids for image patches."""
        x_pos_ids = torch.zeros((batch_size, H_tokens * W_tokens, 3),
                                dtype=torch.float32, device=device)
        x_pos_ids[:, :, 0] = start_t
        x_pos_ids[:, :, 1] = (
            torch.arange(H_tokens, dtype=torch.float32, device=device)
            .view(-1, 1).repeat(1, W_tokens).flatten()
        )
        x_pos_ids[:, :, 2] = (
            torch.arange(W_tokens, dtype=torch.float32, device=device)
            .view(1, -1).repeat(H_tokens, 1).flatten()
        )
        return x_pos_ids

    def unpatchify(self, x: torch.Tensor, img_size: List[Tuple[int, int]],
                   cap_size: List[int]) -> torch.Tensor:
        """Reconstruct images from patch tokens."""
        pH = pW = self.patch_size
        imgs = []
        for i in range(x.size(0)):
            H, W = img_size[i]
            begin = cap_size[i]
            end = begin + (H // pH) * (W // pW)
            imgs.append(
                x[i][begin:end]
                .view(H // pH, W // pW, pH, pW, self.out_channels)
                .permute(4, 0, 2, 1, 3)
                .flatten(3, 4)
                .flatten(1, 2)
            )
        return torch.stack(imgs, dim=0)

    # ── Forward ────────────────────────────────────────────────────────────

    def _forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                 context: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Core forward pass.  Returns negated x0 prediction."""
        t = 1.0 - timesteps  # flip convention: 1→noise, 0→clean

        bs, c, h, w = x.shape
        x = pad_to_patch_size(x, (self.patch_size, self.patch_size))
        B, C, H, W = x.shape

        # Timestep embedding → adaln_input
        t_emb = self.t_embedder(t * self.time_scale, dtype=x.dtype)
        adaln_input = t_emb

        # ── Capture raw pixel patches (before embedding) for decoder ──
        pH = pW = self.patch_size
        pixel_patches = (
            x.view(B, C, H // pH, pH, W // pW, pW)
             .permute(0, 2, 4, 3, 5, 1)
             .flatten(3)
             .flatten(1, 2)
        )
        N = pixel_patches.shape[1]
        pixel_values = pixel_patches.reshape(B * N, 1, pH * pW * C)

        # ── Embed caption ──
        cap_feats = context
        bsz = B
        device = x.device

        cap_feats_emb, cap_freqs_cis, cap_feats_len = self.embed_cap(
            cap_feats, offset=0, bsz=bsz, device=device, dtype=x.dtype
        )

        # ── Embed image patches ──
        x_tokens = self.x_embedder(
            x.view(B, C, H // pH, pH, W // pW, pW)
             .permute(0, 2, 4, 3, 5, 1)
             .flatten(3).flatten(1, 2)
        )
        cap_feats_len_total = cap_feats_emb.shape[1]
        x_pos_ids = self.pos_ids_x(cap_feats_len_total + 1, H // pH, W // pW, bsz, device)
        if self.pad_tokens_multiple is not None:
            x_tokens, x_pad_extra = pad_zimage(x_tokens, self.x_pad_token, self.pad_tokens_multiple)
            x_pos_ids = F.pad(x_pos_ids, (0, 0, 0, x_pad_extra))

        x_freqs_cis = self.rope_embedder(x_pos_ids).movedim(1, 2)

        # ── Refine context (no modulation) ──
        for layer in self.context_refiner:
            cap_feats_emb = layer(cap_feats_emb, None, cap_freqs_cis)

        # ── Refine noise (with modulation) ──
        for layer in self.noise_refiner:
            x_tokens = layer(x_tokens, None, x_freqs_cis, adaln_input)

        # ── Concatenate and run main transformer ──
        padded_full_embed = torch.cat([cap_feats_emb, x_tokens], dim=1)
        full_freqs_cis = torch.cat([cap_freqs_cis, x_freqs_cis], dim=1)

        img_len = x_tokens.shape[1]
        l_effective_cap_len = [padded_full_embed.shape[1] - img_len] * bsz
        cap_size = l_effective_cap_len

        img = padded_full_embed
        for layer in self.layers:
            img = layer(img, None, full_freqs_cis.to(img.device), adaln_input)

        # ── Pixel-space decoder ──
        img_hidden = img[:, cap_size[0]:cap_size[0] + N, :]
        decoder_cond = img_hidden.reshape(B * N, self.dim)

        output = self.dec_net(pixel_values, decoder_cond)
        output = output.reshape(B, N, -1)

        # Reconstruct for unpatchify
        cap_placeholder = torch.zeros(B, cap_size[0], output.shape[-1],
                                      device=output.device, dtype=output.dtype)
        img_size = [(H, W)] * bsz
        img_out = self.unpatchify(
            torch.cat([cap_placeholder, output], dim=1), img_size, cap_size
        )[:, :, :h, :w]

        return -img_out

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                context: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Full forward: returns velocity = (x - x0) / sigma for Euler sampling."""
        x0_pred = self._forward(x, timesteps, context, num_tokens)
        # _forward() returns +x0 (clean image prediction).
        # Velocity = (x_t - x0) / sigma for flow-matching Euler.
        return (x - x0_pred) / timesteps.view(-1, 1, 1, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint key remapping
# ──────────────────────────────────────────────────────────────────────────────

def remap_checkpoint_keys(state_dict: dict) -> dict:
    """
    The checkpoint uses separate to_q/to_k/to_v/to_out.0 keys (lodestone training format)
    while our model uses combined qkv/out keys (Lumina/ComfyUI format).

    Remap:
        *.attention.to_q.weight  ─┐
        *.attention.to_k.weight  ─┼→  *.attention.qkv.weight
        *.attention.to_v.weight  ─┘
        *.attention.to_out.0.weight → *.attention.out.weight
        *.attention.norm_q.weight → *.attention.q_norm.weight
        *.attention.norm_k.weight → *.attention.k_norm.weight
    """
    new_sd = {}
    # Collect Q/K/V weights for merging
    qkv_parts: dict[str, dict[str, torch.Tensor]] = {}

    for key, val in state_dict.items():
        # Skip the x0 marker buffer
        if key == "__x0__":
            new_sd[key] = val
            continue

        # Attention Q/K/V → combined qkv
        if ".attention.to_q." in key:
            prefix = key.split(".attention.to_q.")[0]
            suffix = key.split(".attention.to_q.")[1]
            bucket = qkv_parts.setdefault(f"{prefix}.attention.{suffix}", {})
            bucket["q"] = val
            continue
        if ".attention.to_k." in key:
            prefix = key.split(".attention.to_k.")[0]
            suffix = key.split(".attention.to_k.")[1]
            bucket = qkv_parts.setdefault(f"{prefix}.attention.{suffix}", {})
            bucket["k"] = val
            continue
        if ".attention.to_v." in key:
            prefix = key.split(".attention.to_v.")[0]
            suffix = key.split(".attention.to_v.")[1]
            bucket = qkv_parts.setdefault(f"{prefix}.attention.{suffix}", {})
            bucket["v"] = val
            continue

        # attention.to_out.0 → attention.out
        if ".attention.to_out.0." in key:
            new_key = key.replace(".attention.to_out.0.", ".attention.out.")
            new_sd[new_key] = val
            continue

        # attention.norm_q → attention.q_norm
        if ".attention.norm_q." in key:
            new_key = key.replace(".attention.norm_q.", ".attention.q_norm.")
            new_sd[new_key] = val
            continue
        if ".attention.norm_k." in key:
            new_key = key.replace(".attention.norm_k.", ".attention.k_norm.")
            new_sd[new_key] = val
            continue

        # cap_embedder.0 is RMSNorm(cap_feat_dim) — keep as-is
        # adaLN_modulation.0 for z_image=True blocks is ModuleList[0] (single Linear)
        # but our code uses nn.ModuleList too, so key is the same

        # Everything else passes through unchanged
        new_sd[key] = val

    # Merge Q/K/V into combined qkv
    for combined_key, parts in qkv_parts.items():
        assert "q" in parts and "k" in parts and "v" in parts, \
            f"Incomplete QKV for {combined_key}: got {list(parts.keys())}"
        prefix = combined_key.rsplit(".", 1)[0]  # e.g., "layers.0.attention"
        suffix = combined_key.rsplit(".", 1)[1]  # e.g., "weight"
        new_key = f"{prefix}.qkv.{suffix}"
        new_sd[new_key] = torch.cat([parts["q"], parts["k"], parts["v"]], dim=0)

    return new_sd


# ──────────────────────────────────────────────────────────────────────────────
# Text encoding with Qwen3
# ──────────────────────────────────────────────────────────────────────────────

def encode_prompt(prompt: str, tokenizer, text_encoder, device: torch.device,
                  dtype: torch.dtype, max_length: int = 512) -> torch.Tensor:
    """Encode a text prompt using Qwen3 (chat format, hidden_states[-2])."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    inputs = tokenizer(
        text, return_tensors="pt", padding="max_length",
        max_length=max_length, truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = text_encoder(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            output_hidden_states=True,
        )
    # Use second-to-last hidden state
    hidden = outputs.hidden_states[-2].to(dtype)

    # Mask out padding tokens
    mask = inputs.attention_mask.unsqueeze(-1).to(dtype)
    hidden = hidden * mask

    # Trim to actual token length (remove trailing padding)
    actual_len = inputs.attention_mask.sum(dim=1).max().item()
    hidden = hidden[:, :actual_len, :]
    return hidden


# ──────────────────────────────────────────────────────────────────────────────
# Sampling (Euler flow matching)
# ──────────────────────────────────────────────────────────────────────────────

def get_schedule(num_steps: int, image_seq_len: int,
                 base_shift: float = 0.5, max_shift: float = 1.15,
                 shift: bool = True) -> torch.Tensor:
    """Resolution-aware sigma schedule from the ZImage training code.

    Shifts the linear schedule so higher-res images spend more time
    at high noise levels, compensating for the harder denoising task.
    """
    timesteps = torch.linspace(1, 0, num_steps + 1)
    if shift:
        # Linear interpolation of mu based on image sequence length
        # mu increases with resolution → more time at high sigmas
        mu = base_shift + (image_seq_len / 4096) * (max_shift - base_shift)
        timesteps = math.exp(mu) / (math.exp(mu) + (1.0 / timesteps.clamp(min=1e-9) - 1.0) ** 1.0)
        timesteps[0] = 1.0  # ensure first is exactly 1
        timesteps[-1] = 0.0  # ensure last is exactly 0
    return timesteps


@torch.no_grad()
def sample_euler(model: NextDiTPixelSpace, context: torch.Tensor,
                 num_tokens: int, height: int, width: int,
                 num_steps: int = 50, cfg_scale: float = 7.0,
                 device: torch.device = torch.device("cuda"),
                 dtype: torch.dtype = torch.bfloat16,
                 seed: int = 42,
                 shift_schedule: bool = True,
                 uncond_context: torch.Tensor | None = None) -> torch.Tensor:
    """Euler flow-matching sampler for x0-prediction model."""
    generator = torch.Generator(device=device).manual_seed(seed)

    # Start from pure noise  (sigma=1 in flow matching)
    x = torch.randn(1, 3, height, width, device=device, dtype=dtype, generator=generator)

    # Timestep schedule — optionally shifted for resolution
    patch_size = model.patch_size
    image_seq_len = (height // patch_size) * (width // patch_size)
    sigmas = get_schedule(num_steps, image_seq_len, shift=shift_schedule).to(device)

    if cfg_scale > 1.0:
        # Use encoded negative prompt, or fall back to zeros
        if uncond_context is None:
            uncond_context = torch.zeros_like(context)

    for i in tqdm(range(num_steps), desc="Sampling"):
        t_curr = sigmas[i]
        t_next = sigmas[i + 1]
        t_batch = torch.full((1,), t_curr, device=device, dtype=dtype)

        if cfg_scale > 1.0:
            # CFG: run model on both conditional and unconditional
            x_double = torch.cat([x, x], dim=0)
            t_double = torch.cat([t_batch, t_batch], dim=0)
            ctx_double = torch.cat([context, uncond_context], dim=0)
            velocity = model(x_double, t_double, ctx_double, num_tokens)
            v_cond, v_uncond = velocity.chunk(2, dim=0)
            velocity = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            velocity = model(x, t_batch, context, num_tokens)

        # Euler step: x_next = x + (t_next - t_curr) * velocity
        # Since sigmas go from 1→0, dt is negative, which means we denoise
        dt = t_next - t_curr
        x = x + dt * velocity

    return x


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Zeta-Chroma inference")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt")
    parser.add_argument("--negative_prompt", type=str, default="",
                        help="Negative prompt for CFG (only used when cfg_scale > 1.0)")
    parser.add_argument("--output", type=str, default="output.png", help="Output image path")
    parser.add_argument("--width", type=int, default=1024, help="Image width (must be divisible by 32)")
    parser.add_argument("--height", type=int, default=1024, help="Image height (must be divisible by 32)")
    parser.add_argument("--steps", type=int, default=30, help="Number of sampling steps")
    parser.add_argument("--cfg_scale", type=float, default=0.0,
                        help="CFG scale (0.0 = no guidance, 3.0 = moderate with negative prompt)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model_repo", type=str, default="lodestones/Zeta-Chroma",
                        help="HF repo for Zeta-Chroma checkpoint")
    parser.add_argument("--model_file", type=str,
                        default="zeta-chroma-base-x0-pixel-dino-distance.safetensors",
                        help="Checkpoint filename")
    parser.add_argument("--text_encoder_repo", type=str, default="Tongyi-MAI/Z-Image-Turbo",
                        help="HF repo for Z-Image-Turbo (text encoder)")
    parser.add_argument("--max_tokens", type=int, default=512, help="Max text tokens")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    # ── 1. Load text encoder ──
    print("Loading text encoder from", args.text_encoder_repo, "...")
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(
        args.text_encoder_repo, subfolder="tokenizer", trust_remote_code=True
    )
    text_encoder = AutoModelForCausalLM.from_pretrained(
        args.text_encoder_repo, subfolder="text_encoder",
        dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    # ── 2. Encode prompt ──
    print("Encoding prompt...")
    context = encode_prompt(args.prompt, tokenizer, text_encoder, device, dtype,
                            max_length=args.max_tokens)
    num_tokens = context.shape[1]
    print(f"  Encoded {num_tokens} tokens, shape: {context.shape}")

    # Encode negative prompt for CFG (if provided)
    uncond_context = None
    if args.negative_prompt and args.cfg_scale > 1.0:
        print("Encoding negative prompt...")
        uncond_context = encode_prompt(args.negative_prompt, tokenizer, text_encoder,
                                       device, dtype, max_length=args.max_tokens)
        # Pad/trim to match positive context length
        if uncond_context.shape[1] < context.shape[1]:
            uncond_context = F.pad(uncond_context, (0, 0, 0, context.shape[1] - uncond_context.shape[1]))
        elif uncond_context.shape[1] > context.shape[1]:
            uncond_context = uncond_context[:, :context.shape[1], :]

    # Free text encoder memory
    del text_encoder
    torch.cuda.empty_cache()

    # ── 3. Build and load Zeta-Chroma model ──
    print("Building Zeta-Chroma model...")
    model = NextDiTPixelSpace(
        patch_size=32,
        in_channels=3,
        dim=3840,
        n_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=None,
        multiple_of=256,
        ffn_dim_multiplier=4.0,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=2560,
        axes_dims=[32, 48, 48],
        axes_lens=[1536, 512, 512],
        rope_theta=256.0,
        time_scale=1000.0,
        pad_tokens_multiple=128,
        decoder_hidden_size=3840,
        decoder_num_res_blocks=4,
        decoder_max_freqs=8,
    )

    print(f"Loading checkpoint from {args.model_repo}/{args.model_file} ...")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    ckpt_path = hf_hub_download(repo_id=args.model_repo, filename=args.model_file)
    raw_state_dict = load_file(ckpt_path)

    print("Remapping checkpoint keys...")
    state_dict = remap_checkpoint_keys(raw_state_dict)
    del raw_state_dict

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys ({len(missing)}):")
        for k in missing[:20]:
            print(f"    {k}")
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}):")
        for k in unexpected[:20]:
            print(f"    {k}")
        if len(unexpected) > 20:
            print(f"    ... and {len(unexpected) - 20} more")

    model = model.to(device=device, dtype=dtype).eval()
    print(f"  Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    # ── 4. Sample ──
    print(f"Sampling {args.width}x{args.height} image with {args.steps} steps, "
          f"CFG={args.cfg_scale}, seed={args.seed}...")
    result = sample_euler(
        model, context, num_tokens,
        height=args.height, width=args.width,
        num_steps=args.steps, cfg_scale=args.cfg_scale,
        device=device, dtype=dtype, seed=args.seed,
        uncond_context=uncond_context,
    )

    # ── 5. Save image ──
    # result is (1, 3, H, W) in [-1, 1] range (pixel-space, direct output)
    img = result[0].float().clamp(-1, 1) * 0.5 + 0.5  # → [0, 1]
    img = (img * 255).byte().cpu().permute(1, 2, 0).numpy()
    Image.fromarray(img).save(args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
