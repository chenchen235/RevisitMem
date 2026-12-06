"""The few helpers of einops and timm that the vendored networks use, without those packages.

rearrange / Rearrange cover exactly the patterns that occur in the vendored files (BIT, ScratchFormer);
an unknown pattern raises. Each pattern is written out as the reshape and permutation that einops
performs (checked against einops 0.8.2 on random arrays). DropPath, to_2tuple and trunc_normal_ are
those of timm.models.layers.
"""
import torch
from torch import nn


def _key(pattern):
    return " ".join(pattern.replace("(", " ( ").replace(")", " ) ").split())


def _bchw_to_bnc(t):
    return t.flatten(2).permute(0, 2, 1)


def _bnc_to_bchw(t, h):
    b, n, c = t.shape
    return t.permute(0, 2, 1).reshape(b, c, h, n // h)


def _split_heads(t, h):
    b, n, hd = t.shape
    return t.reshape(b, n, h, hd // h).permute(0, 2, 1, 3)


def _merge_heads(t):
    b, h, n, d = t.shape
    return t.permute(0, 2, 1, 3).reshape(b, n, h * d)


def _to_grid(t, w1, w2):
    b, d, height, width = t.shape
    return t.reshape(b, d, w1, height // w1, w2, width // w2).permute(0, 3, 5, 2, 4, 1)


def _from_grid(t):
    b, x, y, w1, w2, d = t.shape
    return t.permute(0, 5, 3, 1, 4, 2).reshape(b, d, w1 * x, w2 * y)


def _windows_out(t, w1, w2):
    b, h, n, d = t.shape
    return t.reshape(b, h, w1, w2, d).permute(0, 2, 3, 1, 4).reshape(b, w1, w2, h * d)


PATTERNS = {
    _key("b c h w -> b (h w) c"): lambda t: _bchw_to_bnc(t),
    _key("b (h w) c -> b c h w"): lambda t, h: _bnc_to_bchw(t, h),
    _key("b n (h d) -> b h n d"): lambda t, h: _split_heads(t, h),
    _key("b h n d -> b n (h d)"): lambda t: _merge_heads(t),
    _key("c i j -> (i j) c"): lambda t: t.permute(1, 2, 0).reshape(-1, t.shape[0]),
    _key("i ... -> i 1 ..."): lambda t: t[:, None],
    _key("j ... -> 1 j ..."): lambda t: t[None],
    _key("b x y w1 w2 d -> (b x y) (w1 w2) d"): lambda t: t.reshape(t.shape[0] * t.shape[1] * t.shape[2], t.shape[3] * t.shape[4], t.shape[5]),
    _key("i j h -> h i j"): lambda t: t.permute(2, 0, 1),
    _key("b h (w1 w2) d -> b w1 w2 (h d)"): lambda t, w1, w2: _windows_out(t, w1, w2),
    _key("(b x y) ... -> b x y ..."): lambda t, x, y: t.reshape(-1, x, y, *t.shape[1:]),
    _key("b d (w1 x) (w2 y) -> b x y w1 w2 d"): lambda t, w1, w2: _to_grid(t, w1, w2),
    _key("b x y w1 w2 d -> b d (w1 x) (w2 y)"): lambda t: _from_grid(t),
}


def rearrange(tensor, pattern, **axes):
    return PATTERNS[_key(pattern)](tensor, **axes)


class Rearrange(nn.Module):
    def __init__(self, pattern, **axes):
        super().__init__()
        self.pattern, self.axes = pattern, axes
        assert _key(pattern) in PATTERNS, pattern

    def forward(self, x):
        return rearrange(x, self.pattern, **self.axes)


def to_2tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x, x)


trunc_normal_ = nn.init.trunc_normal_


class DropPath(nn.Module):
    """Stochastic depth per sample, as timm.models.layers.DropPath."""

    def __init__(self, drop_prob=0., scale_by_keep=True):
        super().__init__()
        self.drop_prob, self.scale_by_keep = drop_prob, scale_by_keep

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        if keep > 0. and self.scale_by_keep:
            mask.div_(keep)
        return x * mask
