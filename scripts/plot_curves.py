"""
scripts/plot_curves.py - Plot loss/accuracy curves from a training-history JSON (Q1c).

    python scripts/plot_curves.py --history results/baseline_fp32_history.json
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(h, out_path):
    ep = h["epoch"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, h["train_loss"], label="train")
    a1.plot(ep, h["test_loss"], label="test")
    a1.set_xlabel("epoch"); a1.set_ylabel("loss (CE, label smoothing 0.1)")
    a1.set_title("Loss"); a1.grid(alpha=0.3); a1.legend()
    a2.plot(ep, h["train_acc"], label="train (augmented)")
    a2.plot(ep, h["test_acc"], label="test")
    a2.set_xlabel("epoch"); a2.set_ylabel("top-1 accuracy (%)")
    a2.set_title(f"Accuracy (final test {h['test_acc'][-1]:.2f}%)")
    a2.grid(alpha=0.3); a2.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--history", default="results/baseline_fp32_history.json")
    p.add_argument("--out", default="results/plots/baseline_fp32_curves.png")
    args = p.parse_args()
    with open(args.history) as f:
        plot_history(json.load(f), args.out)
    print("saved", args.out)
