#!/usr/bin/env python3
"""Train the short-term change scorer (PairChangeNet or vendored bi-temporal baselines).

Implements the SpaceNet 7 training recipe from Section IV-B:
  - 14 geographic training regions, 4 held-out tuning regions
  - Pairs: current frame x_t vs. registered past frames x_{t-j} (j in {1, 2, 3})
  - 512 x 512 crops with random horizontal/vertical flips
  - Loss: BCEWithLogitsLoss + soft Dice loss on newly appeared building pixels
  - AdamW with linear learning-rate decay and tuning-split AP early stopping

Examples:
  # Fast self-contained smoke test (no dataset required)
  python scripts/train_pair_scorer.py --model pair_net --synthetic-smoke

  # Train PairChangeNet on a local SpaceNet 7 pair-cache directory
  python scripts/train_pair_scorer.py --model pair_net --pairs-dir /path/to/sn7_pairs --epochs 30 --out checkpoints/pair_net.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory.models import DETECTOR_NAMES, PairChangeNet, build_detector


def pixel_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(y[order])
    prec = tp / np.arange(1, len(s) + 1, dtype=np.float64)
    return float(prec[y[order]].sum() / n_pos)


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Combined binary cross-entropy and soft Dice loss for sparse new-building onset."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    dice = 1.0 - (2.0 * inter + eps) / denom
    return bce + dice.mean()


class SyntheticPairDataset(Dataset):
    """Zero-download synthetic bi-temporal pairs for pipeline smoke verification."""

    def __init__(self, n_samples: int = 8, size: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.items = []
        for _ in range(n_samples):
            base = rng.uniform(40, 140, size=(3, size, size)).astype(np.float32)
            past = np.clip(base + rng.normal(0, 5, base.shape), 0, 255).astype(np.float32)
            now = np.clip(base + rng.normal(0, 5, base.shape), 0, 255).astype(np.float32)
            mask = np.zeros((1, size, size), dtype=np.float32)
            # Draw 2 newly appeared bright roof rectangles in `now`
            for _ in range(2):
                y = int(rng.integers(12, size - 28))
                x = int(rng.integers(12, size - 28))
                h = int(rng.integers(10, 20))
                w = int(rng.integers(10, 20))
                now[:, y : y + h, x : x + w] = rng.uniform(185, 235)
                mask[0, y : y + h, x : x + w] = 1.0
            self.items.append((now, past, mask))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        now, past, mask = self.items[idx]
        return torch.from_numpy(now), torch.from_numpy(past), torch.from_numpy(mask)


class NPZPairDataset(Dataset):
    """Reads pre-exported `.npz` bi-temporal pairs containing `now`, `past`, `target`."""

    def __init__(self, directory: Path, crop: int = 512, augment: bool = True):
        self.files = sorted(directory.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz pair files found in {directory}")
        self.crop = crop
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        z = np.load(self.files[idx])
        now = z["now"].astype(np.float32)       # (3, H, W) in [0, 255]
        past = z["past"].astype(np.float32)     # (3, H, W) in [0, 255]
        target = z["target"].astype(np.float32) # (H, W) in {0, 1}
        _, h, w = now.shape
        if self.crop and h > self.crop and w > self.crop:
            y0 = np.random.randint(0, h - self.crop + 1)
            x0 = np.random.randint(0, w - self.crop + 1)
            now = now[:, y0 : y0 + self.crop, x0 : x0 + self.crop]
            past = past[:, y0 : y0 + self.crop, x0 : x0 + self.crop]
            target = target[y0 : y0 + self.crop, x0 : x0 + self.crop]
        if self.augment:
            if np.random.rand() < 0.5:
                now, past, target = now[:, :, ::-1].copy(), past[:, :, ::-1].copy(), target[:, ::-1].copy()
            if np.random.rand() < 0.5:
                now, past, target = now[:, ::-1, :].copy(), past[:, ::-1, :].copy(), target[::-1, :].copy()
        return torch.from_numpy(now), torch.from_numpy(past), torch.from_numpy(target[None])


def build_model(name: str, pretrained_resnet18: Path | None) -> nn.Module:
    if name == "pair_net":
        return PairChangeNet(pretrained_resnet18=pretrained_resnet18)
    return build_detector(name)


@torch.no_grad()
def evaluate_ap(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    scores, labels = [], []
    for now, past, target in loader:
        now, past = now.to(device), past.to(device)
        logits = model(now, past)
        if logits.ndim == 4 and logits.shape[1] == 2:
            probs = torch.softmax(logits, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(logits[:, 0])
        scores.append(probs.cpu().numpy().ravel())
        labels.append(target.numpy().ravel())
    return pixel_average_precision(np.concatenate(scores), np.concatenate(labels) > 0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Revisit Memory PairChangeNet or bi-temporal baselines.")
    ap.add_argument("--model", choices=("pair_net", *DETECTOR_NAMES), default="pair_net")
    ap.add_argument("--pairs-dir", type=Path, default=None, help="Directory with train/ and tuning/ .npz pair caches.")
    ap.add_argument("--pretrained-resnet18", type=Path, default=None, help="Optional ResNet-18 ImageNet checkpoint.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="Output checkpoint path (.pt).")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run a fast 2-epoch synthetic CPU/GPU smoke test.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic_smoke:
        train_ds = SyntheticPairDataset(n_samples=4, size=128, seed=args.seed)
        val_ds = SyntheticPairDataset(n_samples=2, size=128, seed=args.seed + 100)
        epochs = min(args.epochs, 2)
        batch_size = 2
    else:
        if args.pairs_dir is None:
            ap.error("Provide --pairs-dir (with train/ and tuning/ subdirs) or use --synthetic-smoke.")
        train_ds = NPZPairDataset(args.pairs_dir / "train", crop=args.crop, augment=True)
        val_ds = NPZPairDataset(args.pairs_dir / "tuning", crop=0, augment=False)
        epochs = args.epochs
        batch_size = args.batch_size

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = build_model(args.model, args.pretrained_resnet18).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.05, total_iters=max(epochs, 1))

    best_ap = -1.0
    stale = 0
    print(f"Training `{args.model}` on {device} | train={len(train_ds)} val={len(val_ds)} epochs={epochs}")
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for now, past, target in train_loader:
            now, past, target = now.to(device), past.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(now, past)
            if logits.ndim == 4 and logits.shape[1] == 2:
                logits = logits[:, 1:2] - logits[:, 0:1]
            loss = bce_dice_loss(logits, target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        val_ap = evaluate_ap(model, val_loader, device)
        dt = time.perf_counter() - t0
        print(f"  epoch {ep:02d}/{epochs:02d} | loss={np.mean(losses):.4f} | tuning_AP={val_ap:.4f} | {dt:.2f}s")
        if val_ap > best_ap:
            best_ap = val_ap
            stale = 0
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": args.model, "state_dict": model.state_dict(), "tuning_ap": best_ap}, args.out)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after {args.patience} epochs without tuning AP improvement.")
                break
    print(f"Done. Best tuning AP = {best_ap:.4f}")


if __name__ == "__main__":
    main()
