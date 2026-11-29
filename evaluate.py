"""
evaluate.py - Evaluate a checkpoint on the CIFAR-10 test set (Q1c).

Reports top-1 accuracy, per-class accuracy, the most frequent confusions,
and saves a confusion-matrix figure (used for the failure-mode discussion).
`evaluate()` is reused by train.py and by the compression code.

    python evaluate.py --ckpt checkpoints/mobilenetv2_cifar10_fp32.pth
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from torch.utils.data import DataLoader

from data import CIFAR10_CLASSES, build_transforms
from models.mobilenetv2 import MobileNetV2
from utils import AverageMeter


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    """Return (avg loss, top-1 accuracy %). Loss is 0 if no criterion is given."""
    model.eval()
    loss_m = AverageMeter()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        if criterion is not None:
            loss_m.update(criterion(out, y).item(), x.size(0))
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_m.avg, 100.0 * correct / total


@torch.no_grad()
def predict_all(model, loader, device):
    """Return (predictions, labels) for the whole loader as CPU tensors."""
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x.to(device, non_blocking=True)).argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds), torch.cat(labels)


def get_test_loader(data_dir="./data", batch_size=512, num_workers=4):
    ds = torchvision.datasets.CIFAR10(data_dir, train=False, download=True,
                                      transform=build_transforms(train=False))
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


def load_model(ckpt_path, device):
    """Rebuild MobileNetV2 from the config stored in the checkpoint and load weights."""
    ck = torch.load(ckpt_path, map_location=device)
    model = MobileNetV2(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def plot_confusion(cm, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CIFAR10_CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate a MobileNet-v2 checkpoint on CIFAR-10")
    p.add_argument("--ckpt", default="checkpoints/mobilenetv2_cifar10_fp32.pth")
    p.add_argument("--data_dir", default="./data")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.ckpt, device)
    preds, labels = predict_all(model, get_test_loader(args.data_dir), device)

    cm = torch.bincount(labels * 10 + preds, minlength=100).view(10, 10)
    top1 = 100.0 * cm.diag().sum().item() / cm.sum().item()
    per_class = (100.0 * cm.diag() / cm.sum(1)).tolist()
    off = cm.clone().fill_diagonal_(0)
    worst = torch.topk(off.flatten(), 5)
    confusions = [(CIFAR10_CLASSES[i // 10], CIFAR10_CLASSES[i % 10], int(v))
                  for v, i in zip(worst.values.tolist(), worst.indices.tolist())]

    print(f"Test top-1 accuracy: {top1:.2f}%")
    for c, a in zip(CIFAR10_CLASSES, per_class):
        print(f"  {c:<10s} {a:6.2f}%")
    print("Top-5 confusions (true -> predicted, count):")
    for t, pr, v in confusions:
        print(f"  {t:>10s} -> {pr:<10s} {v}")

    os.makedirs("results/plots", exist_ok=True)
    plot_confusion(cm.numpy(), "results/plots/confusion_matrix.png")
    with open("results/baseline_eval.json", "w") as f:
        json.dump({"top1": top1, "per_class": dict(zip(CIFAR10_CLASSES, per_class)),
                   "top_confusions": confusions}, f, indent=2)
    print("saved results/plots/confusion_matrix.png and results/baseline_eval.json")
