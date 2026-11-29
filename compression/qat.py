"""
compression/qat.py - Quantization-aware fine-tuning (optional, Q2a).

Fine-tunes the fake-quant model for a few epochs: weights, biases and all
quantization step sizes (weights per channel, activations per tensor) are
learned jointly; round() uses the straight-through estimator and step sizes
receive LSQ gradients. BatchNorm is already folded, so the trained weights
are exactly what gets packed.
"""
import math

import torch
import torch.nn as nn

from evaluate import evaluate


def qat_finetune(qmodel, train_loader, test_loader, device, epochs, lr=0.005,
                 weight_decay=5e-5, label_smoothing=0.1, log_fn=None):
    scales = [p for n, p in qmodel.named_parameters() if n.endswith("scale")]
    weights = [p for n, p in qmodel.named_parameters() if not n.endswith("scale") and p.ndim > 1]
    others = [p for n, p in qmodel.named_parameters() if not n.endswith("scale") and p.ndim <= 1]
    opt = torch.optim.SGD([{"params": weights, "weight_decay": weight_decay},
                           {"params": others + scales, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    total = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: 0.5 * (1 + math.cos(math.pi * step / total)))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    acc = None
    for epoch in range(1, epochs + 1):
        qmodel.train()
        loss_sum, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = criterion(qmodel(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * x.size(0)
            seen += x.size(0)
        _, acc = evaluate(qmodel, test_loader, device)
        print(f"  QAT epoch {epoch}/{epochs} | train loss {loss_sum / seen:.4f} | "
              f"fake-quant test acc {acc:.2f}%", flush=True)
        if log_fn:
            log_fn({"qat/epoch": epoch, "qat/train_loss": loss_sum / seen, "qat/test_acc": acc})
    qmodel.eval()
    return acc
