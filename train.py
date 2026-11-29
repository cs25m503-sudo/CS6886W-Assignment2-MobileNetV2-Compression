"""
train.py - Train the FP32 MobileNet-v2 baseline on CIFAR-10 (Q1b, Q1c).

Full run (defaults = reported configuration):
    python train.py
Resume after an interruption (same other arguments):
    python train.py --resume checkpoints/mobilenetv2_cifar10_fp32_last.pth
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import wandb

from data import get_loaders
from evaluate import evaluate
from models.mobilenetv2 import MobileNetV2
from scripts.plot_curves import plot_history
from utils import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNet-v2 on CIFAR-10")
    # data
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--no_autoaugment", action="store_true")
    p.add_argument("--random_erasing", type=float, default=0.25)
    p.add_argument("--num_workers", type=int, default=12)
    # model
    p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--bn_momentum", type=float, default=0.1)
    # optimisation
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--amp", type=int, default=1, help="1 = bf16 mixed precision")
    # bookkeeping
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="checkpoints/mobilenetv2_cifar10_fp32.pth")
    p.add_argument("--resume", default="")
    p.add_argument("--run_name", default="baseline_fp32")
    p.add_argument("--wandb_project", default="cs6886w-a2-mobilenetv2")
    p.add_argument("--no_wandb", action="store_true")
    return p.parse_args()


def make_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup to the peak LR, then cosine decay to 0 (stepped every iteration)."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and device.type == "cuda"

    train_loader, test_loader = get_loaders(
        args.data_dir, args.batch_size, args.num_workers, args.seed,
        autoaugment=not args.no_autoaugment, random_erasing=args.random_erasing)

    model_cfg = dict(num_classes=10, width_mult=args.width_mult,
                     dropout=args.dropout, bn_momentum=args.bn_momentum)
    model = MobileNetV2(**model_cfg).to(device, memory_format=torch.channels_last)
    print(f"MobileNetV2: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Weight decay only on conv/linear weights; not on BN gamma/beta or biases.
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.SGD([{"params": decay, "weight_decay": args.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=args.lr, momentum=args.momentum, nesterov=True)
    steps_per_epoch = len(train_loader)
    scheduler = make_scheduler(optimizer, args.warmup_epochs * steps_per_epoch,
                               args.epochs * steps_per_epoch)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    last_path = args.out.replace(".pth", "_last.pth")
    hist_path = f"results/{args.run_name}_history.json"
    curve_path = f"results/plots/{args.run_name}_curves.png"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    start_epoch, wandb_id = 1, None
    history = {k: [] for k in ["epoch", "lr", "train_loss", "train_acc",
                               "test_loss", "test_acc", "epoch_time"]}
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch, history, wandb_id = ck["epoch"] + 1, ck["history"], ck.get("wandb_id")
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    use_wandb = not args.no_wandb
    if use_wandb:
        run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args),
                         id=wandb_id, resume="allow", job_type="train")
        wandb_id = run.id

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            # accumulate on GPU to avoid a CPU sync every iteration
            loss_sum += loss.detach() * x.size(0)
            correct += (out.argmax(1) == y).sum()
            seen += x.size(0)
        epoch_time = time.time() - t0
        train_loss, train_acc = loss_sum.item() / seen, 100.0 * correct.item() / seen
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)
        lr = optimizer.param_groups[0]["lr"]

        for k, v in zip(history.keys(), [epoch, lr, train_loss, train_acc,
                                         test_loss, test_acc, epoch_time]):
            history[k].append(v)
        print(f"epoch {epoch:3d}/{args.epochs} | lr {lr:.4f} | train loss {train_loss:.4f} "
              f"acc {train_acc:5.2f} | test loss {test_loss:.4f} acc {test_acc:5.2f} | {epoch_time:.1f}s",
              flush=True)
        if use_wandb:
            wandb.log({"epoch": epoch, "lr": lr, "train/loss": train_loss, "train/acc": train_acc,
                       "test/loss": test_loss, "test/acc": test_acc, "epoch_time_s": epoch_time},
                      step=epoch)
        # Resumable checkpoint, overwritten every epoch.
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch,
                    "history": history, "wandb_id": wandb_id, "args": vars(args)}, last_path)

    # Final model = last epoch (no checkpoint selection on the test set).
    final_acc = history["test_acc"][-1]
    torch.save({"model": model.state_dict(), "config": model_cfg, "test_acc": final_acc,
                "epochs": args.epochs, "seed": args.seed}, args.out)
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, curve_path)
    print(f"Final test top-1: {final_acc:.2f}% | saved {args.out}, {hist_path}, {curve_path}")
    if use_wandb:
        wandb.summary["final_test_acc"] = final_acc
        wandb.save(curve_path)
        wandb.finish()


if __name__ == "__main__":
    main()
