"""Torch-only DOFA ViT-B/16 multimodal encoder for RGB satellite imagery."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .dofa_vendor.wave_dynamic_layer import Dynamic_MLP_OFA
from .extractors import IMAGENET_MEAN, IMAGENET_STD

RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)
DOFA_PRETRAIN_ONLY_KEYS = frozenset({
    "mask_token", "norm.weight", "norm.bias", "projector.weight", "projector.bias",
})


class _Attention(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int = 768, hidden_dim: int = 3072):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class DOFAEncoder(nn.Module):
    """DOFA ViT-B/16 returning intermediate blocks 4, 6, 8, and 12 at 1/16 resolution."""

    width = 768
    patch = 16
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    def __init__(
        self,
        weights_path: str | Path | None = None,
        wavelength_um: tuple[float, ...] = RGB_WAVELENGTHS_UM,
        out_indices: tuple[int, ...] = (3, 5, 7, 11),
    ):
        super().__init__()
        self.wavelength_um = wavelength_um
        self.out_indices = out_indices
        self.patch_embed = Dynamic_MLP_OFA(wv_planes=128, inter_dim=128, kernel_size=16, embed_dim=768)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList(_Block(768, 12) for _ in range(12))
        if weights_path is not None:
            raw = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            state = raw.get("model", raw) if isinstance(raw, dict) else raw
            filtered = {k: v for k, v in state.items() if k not in DOFA_PRETRAIN_ONLY_KEYS}
            self.load_state_dict(filtered, strict=True)

    def _interp_pos(self, h: int, w: int) -> torch.Tensor:
        grid = self.pos_embed[:, 1:]
        side = math.isqrt(grid.shape[1])
        if (h, w) == (side, side):
            return grid
        grid = grid.reshape(1, side, side, -1).permute(0, 3, 1, 2).float()
        return F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        wvs = torch.as_tensor(self.wavelength_um, device=x.device, dtype=torch.float32)
        t, _ = self.patch_embed(x.float(), wvs)
        t = t + self._interp_pos(h, w)
        t = torch.cat(((self.cls_token + self.pos_embed[:, :1]).expand(len(t), -1, -1), t), dim=1)
        out: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            t = blk(t)
            if idx in self.out_indices:
                out.append(t[:, 1:].transpose(1, 2).reshape(len(t), self.width, h, w))
        return out
