"""
data.py - CIFAR-10 data pipeline (Q1a).

Normalization : per-channel mean/std computed on the 50k training images.
Train augment : RandomCrop(32, pad=4) -> HorizontalFlip -> AutoAugment(CIFAR10)
                -> ToTensor -> Normalize -> RandomErasing (Cutout-like).
Test          : ToTensor -> Normalize (no augmentation).
Calibration   : fixed subset of TRAIN images with the TEST transform, used later
                to calibrate activation-quantization ranges (never the test set).

Run directly for a sanity check:
    python data.py --compute_stats --save_grid
"""
import argparse
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from utils import seed_worker

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")


def build_transforms(train: bool, autoaugment: bool = True,
                     random_erasing: float = 0.25) -> T.Compose:
    """Return the train or test transform pipeline."""
    normalize = T.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    if not train:
        return T.Compose([T.ToTensor(), normalize])

    ops = [T.RandomCrop(32, padding=4),   # translation invariance (zero padding)
           T.RandomHorizontalFlip()]      # left-right symmetry of CIFAR objects
    if autoaugment:
        ops.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))  # learned colour/geometry policy
    ops += [T.ToTensor(), normalize]
    if random_erasing > 0:
        # Applied after Normalize, so value=0 means "fill with the mean pixel".
        ops.append(T.RandomErasing(p=random_erasing, scale=(0.02, 0.15), value=0))
    return T.Compose(ops)


def get_loaders(data_dir: str = "./data", batch_size: int = 128,
                num_workers: int = 8, seed: int = 42,
                autoaugment: bool = True, random_erasing: float = 0.25):
    """Return (train_loader, test_loader) for CIFAR-10."""
    train_set = torchvision.datasets.CIFAR10(
        data_dir, train=True, download=True,
        transform=build_transforms(True, autoaugment, random_erasing))
    test_set = torchvision.datasets.CIFAR10(
        data_dir, train=False, download=True,
        transform=build_transforms(False))

    g = torch.Generator()
    g.manual_seed(seed)  # makes the shuffling order reproducible
    common = dict(num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0, worker_init_fn=seed_worker)

    # drop_last avoids a tiny final batch, which gives noisy BatchNorm statistics.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              drop_last=True, generator=g, **common)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, **common)
    return train_loader, test_loader


def get_calibration_loader(data_dir: str = "./data", num_samples: int = 1024,
                           batch_size: int = 256, seed: int = 42) -> DataLoader:
    """Fixed random subset of TRAINING images (test transform, no augmentation)
    used to calibrate activation-quantization ranges in the compression step."""
    ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True,
                                      transform=build_transforms(False))
    idx = np.random.RandomState(seed).choice(len(ds), num_samples, replace=False)
    return DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size,
                      shuffle=False, num_workers=4)


def compute_mean_std(data_dir: str = "./data"):
    """Per-channel mean/std over all 50k training pixels (justifies CIFAR10_MEAN/STD)."""
    ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True)
    x = ds.data.astype(np.float64) / 255.0          # (50000, 32, 32, 3)
    return x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CIFAR-10 pipeline sanity check")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--compute_stats", action="store_true")
    p.add_argument("--save_grid", action="store_true")
    args = p.parse_args()

    if args.compute_stats:
        m, s = compute_mean_std(args.data_dir)
        print(f"computed mean: {np.round(m, 4)}  std: {np.round(s, 4)}")

    train_loader, test_loader = get_loaders(args.data_dir, num_workers=4)
    print("train images :", len(train_loader.dataset), "| batches/epoch:", len(train_loader))
    print("test images  :", len(test_loader.dataset))
    print("train transform:\n", train_loader.dataset.transform)
    print("test transform:\n", test_loader.dataset.transform)

    xb, yb = next(iter(train_loader))
    print("train batch  :", tuple(xb.shape), xb.dtype, "| labels:", tuple(yb.shape))

    xt, _ = next(iter(test_loader))
    print("test batch per-channel mean:", xt.mean(dim=(0, 2, 3)).numpy().round(3))
    print("test batch per-channel std :", xt.std(dim=(0, 2, 3)).numpy().round(3))

    calib = get_calibration_loader(args.data_dir)
    print("calibration images:", len(calib.dataset))

    if args.save_grid:
        mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
        os.makedirs("results/plots", exist_ok=True)
        out = "results/plots/augmentation_samples.png"
        torchvision.utils.save_image((xb[:32] * std + mean).clamp(0, 1), out, nrow=8)
        print("saved", out)