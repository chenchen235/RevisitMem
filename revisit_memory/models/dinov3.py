"""Torch-only DINOv3 ViT-L/16 encoder compatible with official SAT-493M weights.

Outputs intermediate features from blocks 6, 12, 18, and 24 at 1/16 input resolution
with RoPE positional encoding. Official code/weights are subject to the DINOv3 License.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIM, DEPTH, HEADS, REGISTERS = 1024, 24, 16, 4
LAYERS = (5, 11, 17, 23)
ROPE_BASE, ROPE_RESCALE = 100.0, 2.0


class MaskedBiasLinear(nn.Linear):
    def __init__(self):
        super().__init__(DIM, 3 * DIM)
        self.register_buffer("bias_mask", torch.ones(3 * DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


def _rotate(t: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    prefix = t.shape[-2] - sin.shape[-2]
    body = t[:, :, prefix:].to(sin.dtype)
    a, b = body.chunk(2, dim=-1)
    body = body * cos + torch.cat((-b, a), dim=-1) * sin
    return torch.cat((t[:, :, :prefix], body.to(t.dtype)), dim=2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = MaskedBiasLinear()
        self.proj = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(_rotate(q, sin, cos), _rotate(k, sin, cos), v)
        return self.proj(out.transpose(1, 2).reshape(b, n, DIM))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((DIM,), 1e-5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, 4 * DIM)
        self.fc2 = nn.Linear(4 * DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-5)
        self.attn = Attention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(DIM, eps=1e-5)
        self.mlp = Mlp()
        self.ls2 = LayerScale()

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), sin, cos))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, DIM, 16, stride=16)


class Rope(nn.Module):
    def __init__(self):
        super().__init__()
        quarter = DIM // HEADS // 4
        self.register_buffer(
            "periods",
            ROPE_BASE ** (2 * torch.arange(quarter, dtype=torch.float32) / (2 * quarter)),
        )

    def forward(self, h: int, w: int, rescale: bool) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.periods.device
        ys = torch.arange(0.5, h, device=device, dtype=torch.float32) / h
        xs = torch.arange(0.5, w, device=device, dtype=torch.float32) / w
        coords = 2 * torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).flatten(0, 1) - 1
        if rescale:
            limit = math.log(ROPE_RESCALE)
            coords = coords * torch.empty(1, device=device).uniform_(-limit, limit).exp()
        angles = (2 * math.pi * coords[:, :, None] / self.periods[None, None, :]).flatten(1, 2).tile(2)
        return angles.sin(), angles.cos()


class _DINOv3ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.storage_tokens = nn.Parameter(torch.zeros(1, REGISTERS, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DIM), requires_grad=False)
        self.patch_embed = PatchEmbed()
        self.rope_embed = Rope()
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM, eps=1e-5)
        self.local_cls_norm = nn.LayerNorm(DIM, eps=1e-5).requires_grad_(False)


class DINOv3SatelliteEncoder(nn.Module):
    """Satellite-pretrained DINOv3 ViT-L/16 encoder returning four 1/16-scale feature maps."""

    width = DIM
    patch = 16
    mean = (0.430, 0.411, 0.296)
    std = (0.213, 0.156, 0.143)

    def __init__(self, weights_path: str | Path | None = None):
        super().__init__()
        self.vit = _DINOv3ViT()
        if weights_path is not None:
            state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            self.vit.load_state_dict(state, strict=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        v = self.vit
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        t = v.patch_embed.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat((v.cls_token.expand(len(t), -1, -1), v.storage_tokens.expand(len(t), -1, -1), t), dim=1)
        out: list[torch.Tensor] = []
        sin = cos = None
        for i, block in enumerate(v.blocks):
            if i == 0 or self.training:
                sin, cos = v.rope_embed(h, w, self.training)
            t = block(t, sin, cos)
            if i in LAYERS:
                out.append(v.norm(t)[:, 1 + REGISTERS :].transpose(1, 2).reshape(len(t), DIM, h, w))
        return out
