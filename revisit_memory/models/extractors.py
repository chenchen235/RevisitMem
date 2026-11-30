"""Building extractors: ResNet-18 U-Net and remote sensing foundation-model decoders."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResNet18UNet(nn.Module):
    """ImageNet-initialized ResNet-18 encoder with a four-stage U-Net decoder."""

    def __init__(self, pretrained_path: str | Path | None = None):
        super().__init__()
        self.encoder = resnet18(weights=None)
        if pretrained_path is not None:
            state = torch.load(Path(pretrained_path), map_location="cpu", weights_only=True)
            if "state_dict" in state:
                state = state["state_dict"]
            state = {k.removeprefix("module."): v for k, v in state.items()}
            self.encoder.load_state_dict(state, strict=False)
        self.decode4 = ConvBlock(512 + 256, 256)
        self.decode3 = ConvBlock(256 + 128, 128)
        self.decode2 = ConvBlock(128 + 64, 64)
        self.decode1 = ConvBlock(64 + 64, 64)
        self.decode0 = ConvBlock(64, 32)
        self.classifier = nn.Conv2d(32, 1, kernel_size=1)

    @staticmethod
    def _upcat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x, skip), dim=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e0 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
        e1 = self.encoder.layer1(self.encoder.maxpool(e0))
        e2 = self.encoder.layer2(e1)
        e3 = self.encoder.layer3(e2)
        e4 = self.encoder.layer4(e3)
        return e0, e1, e2, e3, e4

    def decode_features(self, x: torch.Tensor) -> torch.Tensor:
        e0, e1, e2, e3, e4 = self.encode(x)
        d = self.decode4(self._upcat(e4, e3))
        d = self.decode3(self._upcat(d, e2))
        d = self.decode2(self._upcat(d, e1))
        d = self.decode1(self._upcat(d, e0))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.decode0(d)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        e0, e1, e2, e3, e4 = self.encode(x)
        d = self.decode4(self._upcat(e4, e3))
        d = self.decode3(self._upcat(d, e2))
        d = self.decode2(self._upcat(d, e1))
        d = self.decode1(self._upcat(d, e0))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = self.decode0(d)
        logits = self.classifier(d)
        return (logits, e4) if return_features else logits


def _gn_conv(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class _UpStage(nn.Module):
    def __init__(self, cin: int, cout: int, skip: int = 0):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.block = nn.Sequential(_gn_conv(cout + skip, cout), _gn_conv(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        return self.block(x if skip is None else torch.cat((x, skip), dim=1))


class FoundationDecoderBase(nn.Module):
    """Four-stage decoder fusing four ViT intermediate blocks at 1/16 resolution."""

    def __init__(self, encoder: nn.Module, window: int = 768, stride: int = 576):
        super().__init__()
        self.encoder = encoder
        self.window = window
        self.stride = stride
        self.stem1 = _gn_conv(3, 16)
        self.stem2 = _gn_conv(16, 24, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv2d(4 * encoder.width, 256, 1, bias=False),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.decode4 = _UpStage(256, 128)
        self.decode3 = _UpStage(128, 96)
        self.decode2 = _UpStage(96, 64, skip=24)
        self.decode1 = _UpStage(64, 48, skip=16)
        self.decode0 = nn.Sequential(_gn_conv(48, 32), _gn_conv(32, 32))

    def _window_forward(self, image: torch.Tensor) -> torch.Tensor:
        s1 = self.stem1(image)
        s2 = self.stem2(s1)
        d = self.fuse(torch.cat(self.encoder(image), dim=1))
        d = self.decode3(self.decode4(d))
        d = self.decode1(self.decode2(d, s2), s1)
        return self.decode0(d)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2:]
        if h <= self.window and w <= self.window:
            return self._window_forward(image)
        # Blended overlapping-window inference for large upsampled satellite scenes
        edge = self.window - self.stride
        ramp_y = torch.minimum(
            torch.arange(self.window, device=image.device, dtype=torch.float32) + 1,
            self.window - torch.arange(self.window, device=image.device, dtype=torch.float32),
        ).div(edge).clamp_(max=1.0)
        weight = ramp_y[:, None] * ramp_y[None, :]
        total = torch.zeros((32, h, w), device=image.device)
        norm = torch.zeros((h, w), device=image.device)
        ys = list(range(0, h - self.window, self.stride)) + [h - self.window]
        xs = list(range(0, w - self.window, self.stride)) + [w - self.window]
        for y in ys:
            for x in xs:
                out = self._window_forward(image[..., y : y + self.window, x : x + self.window])[0].float()
                total[:, y : y + self.window, x : x + self.window] += out * weight
                norm[y : y + self.window, x : x + self.window] += weight
        return (total / norm)[None]


class RoofOutlineExtractor(nn.Module):
    """Unified building roof + outline segmentation front-end (ResNet-18, DOFA, or DINOv3)."""

    def __init__(self, base: nn.Module, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.base = base
        self.roof = nn.Conv2d(32, 1, kernel_size=1)
        self.outline_head = nn.Sequential(
            nn.Conv2d(36, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, rgb_0_255: torch.Tensor, outline: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = (rgb_0_255.float() / 255.0 - self.mean) / self.std
        feats = self.base.decode_features(x) if isinstance(self.base, ResNet18UNet) else self.base(x)
        roof_logits = self.roof(feats)
        if not outline:
            return roof_logits, None
        prob = roof_logits.sigmoid()
        gx = prob[..., :, 1:] - prob[..., :, :-1]
        gy = prob[..., 1:, :] - prob[..., :-1, :]
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        grad = torch.sqrt(gx.square() + gy.square() + 1e-8)
        head_in = torch.cat((feats, roof_logits, prob, gx, gy), dim=1) if False else torch.cat(
            (feats, roof_logits, prob, grad, prob * (1.0 - prob)), dim=1
        )
        edge_logits = self.outline_head(head_in)
        return roof_logits, edge_logits
