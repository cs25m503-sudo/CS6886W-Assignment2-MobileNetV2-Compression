"""
scripts/summarize_results.py - Aggregate the compression sweep (Q3, Q4).

Reads every results/compression/<run>.json written by test.py and produces:
  results/summary_table.csv          all runs, all metrics
  results/summary_table.md           compact markdown table for the report
  results/best_results.json          best compression ratios + final model size
  results/plots/pareto_acc_vs_size.png   accuracy vs in-memory model size

    python scripts/summarize_results.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (PTQ, QAT)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(pattern="results/compression/*.json"):
    df = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(pattern))])
    df["method"] = df["qat_epochs"].map(lambda e: "QAT" if e > 0 else "PTQ")
    return df.sort_values(["qat_epochs", "weight_quant_bits", "activation_quant_bits", "dw_bits"],
                          ascending=[True, False, False, True]).reset_index(drop=True)


def pareto(df):
    """Runs not dominated by another run (smaller-or-equal size AND higher-or-equal accuracy)."""
    keep = []
    for i, r in df.iterrows():
        dominated = ((df.model_size_mb <= r.model_size_mb) & (df.quantized_acc >= r.quantized_acc)
                     & ((df.model_size_mb < r.model_size_mb) | (df.quantized_acc > r.quantized_acc))).any()
        if not dominated:
            keep.append(i)
    return df.loc[keep].sort_values("model_size_mb")


# Selective direct labels (run -> text offset in points, alignment), placed by hand
# so they do not collide; every other run is identified by the legend + table.
LABELS = {
    "W2A8_fl8_dw2_qat10": (2, -26, "left"),
    "W2A8_fl8_dw8_qat10": (8, -12, "left"),
    "W3A8_fl8_dw3_qat10": (-8, 8, "right"),
    "W4A8_fl8_dw4_qat10": (0, 12, "center"),
    "W6A8_fl8_dw6_qat0": (0, 12, "center"),
}


def plot_pareto(df, fp32_acc, fp32_mb, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ymin = 89
    for method, color, marker in [("PTQ", BLUE, "o"), ("QAT", ORANGE, "s")]:
        d = df[(df.method == method) & (df.quantized_acc >= ymin)]
        ax.scatter(d.model_size_mb, d.quantized_acc, s=64, color=color, marker=marker,
                   edgecolor="white", linewidth=2, zorder=3, label=f"{method} runs")
    ax.scatter([fp32_mb], [fp32_acc], s=80, color=INK2, marker="D", edgecolor="white",
               linewidth=2, zorder=3, label="FP32 baseline")
    front = pareto(df)
    ax.plot(front.model_size_mb, front.quantized_acc, color=INK2, lw=1.2, ls="--", zorder=2,
            label="Pareto front")
    for _, r in df[df.run_name.isin(LABELS)].iterrows():
        dx, dy, ha = LABELS[r.run_name]
        tag = f"W{r.weight_quant_bits}A{r.activation_quant_bits}" + \
              (f" dw{r.dw_bits}" if r.dw_bits != r.weight_quant_bits else "") + \
              (" QAT" if r.qat_epochs else " PTQ")
        ax.annotate(f"{tag}: {r.compression_ratio:.1f}x, {r.quantized_acc:.2f}%",
                    (r.model_size_mb, r.quantized_acc), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=7.5, color=INK)
    ax.annotate(f"FP32: {fp32_acc:.2f}%", (fp32_mb, fp32_acc), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=7.5, color=INK)
    n_off = int((df.quantized_acc < ymin).sum())
    if n_off:
        ax.text(0.99, 0.02, f"{n_off} PTQ runs below {ymin}% not shown "
                f"(W3 PTQ ~80%, W2 PTQ 10%)",
                transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ticks = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.66]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(ymin, 96.6)
    ax.set_xlabel("in-memory model size (MB, log scale)", color=INK)
    ax.set_ylabel("test top-1 accuracy (%)", color=INK)
    ax.set_title("Accuracy vs in-memory model size, MobileNet-v2 / CIFAR-10", color=INK, fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.06))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    df = load_runs()
    fp32_acc, fp32_mb = df.fp32_acc.iloc[0], df.fp32_model_mb.iloc[0]
    os.makedirs("results/plots", exist_ok=True)
    df.to_csv("results/summary_table.csv", index=False)

    cols = {"run_name": "run", "method": "method", "weight_quant_bits": "W bits",
            "activation_quant_bits": "A bits", "dw_bits": "DW bits", "qat_epochs": "QAT ep",
            "ptq_acc": "PTQ acc %", "quantized_acc": "final acc %", "model_size_mb": "size MB",
            "compression_ratio": "model CR", "weight_compression_ratio": "weight CR",
            "activation_compression_ratio": "act CR", "overhead_kb": "overhead KB"}
    md = df[list(cols)].rename(columns=cols).round(2)
    with open("results/summary_table.md", "w") as f:
        f.write(md.to_markdown(index=False))

    def best_by(frame, *cols):
        """Highest value of cols (lexicographic); ties broken by highest accuracy,
        so a collapsed run never wins just because it has the same size."""
        return frame.sort_values(list(cols) + ["quantized_acc"], ascending=False).iloc[0]

    best_model = best_by(df, "compression_ratio")
    best_w = best_by(df, "weight_compression_ratio")
    best_a = best_by(df, "activation_compression_ratio")
    # single run that maximises model CR and activation CR together
    best_all = best_by(df, "compression_ratio", "activation_compression_ratio")
    within = {}
    for tol in [0.5, 1.0, 2.0]:
        r = best_by(df[df.acc_drop <= tol], "compression_ratio")
        within[f"best_cr_within_{tol}pct_drop"] = {
            "run": r.run_name, "compression_ratio": r.compression_ratio,
            "quantized_acc": r.quantized_acc, "model_size_mb": r.model_size_mb}
    best = {
        "fp32_acc": fp32_acc, "fp32_model_mb": fp32_mb,
        "best_model_compression": {k: best_model[k] for k in [
            "run_name", "compression_ratio", "model_size_mb", "quantized_acc",
            "weight_compression_ratio", "activation_compression_ratio", "overhead_kb",
            "packed_vram_mb", "vram_compression_ratio"]},
        "best_weight_compression": {k: best_w[k] for k in [
            "run_name", "weight_compression_ratio", "weight_payload_mb", "weight_scales_kb",
            "quantized_acc"]},
        "best_activation_compression": {k: best_a[k] for k in [
            "run_name", "activation_compression_ratio", "activation_fp32_kb",
            "activation_quant_kb", "quantized_acc"]},
        "max_compression_all": {k: best_all[k] for k in [
            "run_name", "compression_ratio", "weight_compression_ratio",
            "activation_compression_ratio", "model_size_mb", "quantized_acc"]},
        **within,
    }
    best = json.loads(pd.Series(best).to_json())          # numpy -> plain JSON types
    with open("results/best_results.json", "w") as f:
        json.dump(best, f, indent=2)

    plot_pareto(df, fp32_acc, fp32_mb, "results/plots/pareto_acc_vs_size.png")

    print(md.to_string(index=False))
    print(f"\nFP32 baseline: {fp32_acc:.2f}% | {fp32_mb:.3f} MB")
    b = best["best_model_compression"]
    print(f"Best model CR      : {b['compression_ratio']:.2f}x  ({b['run_name']}, "
          f"{b['model_size_mb']:.3f} MB, {b['quantized_acc']:.2f}%)")
    b = best["best_weight_compression"]
    print(f"Best weight CR     : {b['weight_compression_ratio']:.2f}x  ({b['run_name']})")
    b = best["best_activation_compression"]
    print(f"Best activation CR : {b['activation_compression_ratio']:.2f}x  ({b['run_name']}, "
          f"{b['quantized_acc']:.2f}%)")
    b = best["max_compression_all"]
    print(f"Max W+A compression: model {b['compression_ratio']:.2f}x, weights "
          f"{b['weight_compression_ratio']:.2f}x, acts {b['activation_compression_ratio']:.2f}x "
          f"({b['run_name']}, {b['model_size_mb']:.3f} MB, {b['quantized_acc']:.2f}%)")
    for k, v in within.items():
        print(f"{k:28s}: {v['compression_ratio']:.2f}x  ({v['run']}, {v['quantized_acc']:.2f}%, "
              f"{v['model_size_mb']:.3f} MB)")
    print("Pareto front:", ", ".join(pareto(df).run_name))
    print("saved results/summary_table.{csv,md}, results/best_results.json, "
          "results/plots/pareto_acc_vs_size.png")


if __name__ == "__main__":
    main()
