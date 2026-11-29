# CS6886W Assignment 2 — MobileNet-v2 on CIFAR-10 + Model Compression

Train MobileNet-v2 on CIFAR-10, then compress it with a **from-scratch quantization
pipeline** (BatchNorm folding, per-channel weight quantization, activation
quantization, optional quantization-aware fine-tuning, and real bit-packed storage).
No compression APIs or library functions (`torch.ao`, `torch.quantization`,
`torch.nn.utils.prune`, …) are used — all compression code is in [`compression/`](compression/).

All sizes are **in-memory sizes** (bytes of the tensors resident when the model is
loaded), not file sizes. 1 MB = 2^20 bytes.

## Headline results

| | Value |
|---|---|
| FP32 baseline accuracy (no compression) | **95.48 %** top-1, 8.663 MB in memory |
| Best model compression ratio | **13.02×** → 0.665 MB, 92.91 % (W2, A8, QAT 10 ep) |
| Best weight compression ratio | **14.00×** (8.402 MB → 0.535 MB codes + 66.7 KB scales) |
| Best activation compression ratio | **7.98×** (4-bit activations; 94.78 % with W4A4 QAT) |
| Lossless setting | W8A8: 95.48 % at 3.88× ; W6A8: 95.51 % at 5.07× |
| Best ratio within 0.5 % drop | W3A8 QAT: 9.35×, 0.926 MB, 95.02 % |
| Best ratio within 2 % drop | W2A8 (depthwise 8-bit) QAT: 12.18×, 0.711 MB, 94.02 % |
| Storage overhead (all runs) | 133.7 KB = scales 66.7 KB + folded biases 66.7 KB + act scales 212 B + metadata 159 B |

Full table of all 28 sweep runs: [`results/summary_table.md`](results/summary_table.md).

## Repository layout

```
├── data.py                   # CIFAR-10 transforms, loaders, calibration subset (Q1a)
├── models/mobilenetv2.py     # MobileNet-v2 adapted to 32x32 inputs (Q1b)
├── train.py                  # FP32 baseline training, wandb logging, resumable (Q1b/c)
├── evaluate.py               # test accuracy, per-class accuracy, confusion matrix (Q1c)
├── test.py                   # compression entry point: quantize, calibrate, QAT, pack, measure (Q2-Q4)
├── compression/
│   ├── quant_ops.py          # quantizer math, STE/LSQ, MSE clipping search, bit packing
│   ├── modules.py            # fake-quant layers + bit-packed deployment layers
│   ├── quantize.py           # BN folding, per-layer bit policy, calibration, packing
│   ├── qat.py                # quantization-aware fine-tuning
│   └── size_utils.py         # in-memory size, overheads, VRAM, activation measurement
├── scripts/
│   ├── run_sweep.sh          # 28-run compression sweep (Q3)
│   ├── summarize_results.py  # summary tables, best ratios, Pareto plot (Q4)
│   └── plot_curves.py        # training curves
├── utils.py                  # seeding, meters
├── checkpoints/mobilenetv2_cifar10_fp32.pth   # trained FP32 baseline (95.48 %)
└── results/                  # logs, per-run JSON/CSV, tables, figures
```

## Environment

| Component | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| GPU | NVIDIA GeForce RTX 4090 Laptop GPU (16 GB), driver 580.178.04 |
| Python | 3.12.3 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 (CUDA 12.8, cuDNN 9.19.0) |
| wandb | 0.31.2 |
| numpy / pandas / matplotlib / tabulate | 2.5.4 / 3.1.1 / 3.11.2 / 0.10.0 |

All exact versions are pinned in [`requirements.txt`](requirements.txt).

### Setup

```bash
git clone https://github.com/cs25m503-sudo/CS6886W-Assignment2-MobileNetV2-Compression.git
cd CS6886W-Assignment2-MobileNetV2-Compression
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # includes the PyTorch cu128 wheel index
wandb login                              # or add --no_wandb to train.py / test.py
```

Timings below were measured with the laptop in `performance` power mode
(`powerprofilesctl set performance`); `power-saver` mode is ~10× slower.

## Seed configuration

* Seed **42** everywhere (`--seed`, default 42).
* `utils.set_seed()` seeds Python `random`, NumPy, PyTorch CPU and all CUDA devices,
  and sets `PYTHONHASHSEED`.
* DataLoader shuffling uses a seeded `torch.Generator`; every worker is seeded via
  `seed_worker` so augmentations are reproducible.
* The 1,024-image calibration subset is drawn from the **training set** with
  `np.random.RandomState(42)`.
* `test.py` (compression) runs with deterministic cuDNN kernels → compression
  results are bit-reproducible (re-running gives identical accuracy).
* `train.py` keeps cuDNN autotuning for speed; a re-run reproduces the baseline
  up to small GPU non-determinism (≈ ±0.1 %). The trained checkpoint is included,
  so all compression results can be reproduced exactly without retraining.

## Reproducing every result

### 1. Data pipeline check (Q1a)

```bash
python data.py --compute_stats --save_grid
```
Downloads CIFAR-10 to `./data`, prints the computed mean/std
(`[0.4914 0.4822 0.4465]` / `[0.247 0.2435 0.2616]`) and saves
`results/plots/augmentation_samples.png`.

### 2. Train the FP32 baseline (Q1b/c) — ~26 min

```bash
python train.py --epochs 200 --seed 42
# resume after an interruption:
python train.py --epochs 200 --seed 42 --resume checkpoints/mobilenetv2_cifar10_fp32_last.pth
```
Outputs `checkpoints/mobilenetv2_cifar10_fp32.pth`, `results/baseline_fp32_history.json`,
`results/plots/baseline_fp32_curves.png`. (Skip this step to use the included checkpoint.)

Training configuration: SGD (momentum 0.9, Nesterov), LR 0.1 with 5-epoch linear
warm-up + cosine decay to 0, weight decay 5e-4 (not on BN/bias), label smoothing 0.1,
batch 128, 200 epochs, bf16 mixed precision. Augmentation: RandomCrop(32, pad 4),
horizontal flip, AutoAugment (CIFAR-10 policy), RandomErasing(p=0.25).
Model: width multiplier 1.0, dropout 0.2, BN momentum 0.1 / eps 1e-5, stem and
stage-2 strides changed 2→1 for 32×32 inputs (2,236,682 parameters).

### 3. Evaluate the baseline (Q1c)

```bash
python evaluate.py --ckpt checkpoints/mobilenetv2_cifar10_fp32.pth
```
Prints 95.48 % top-1, per-class accuracy and top confusions; saves
`results/plots/confusion_matrix.png`.

### 4. Compress (Q2) — single configuration

```bash
python test.py --weight_quant_bits 8 --activation_quant_bits 8                 # PTQ, ~1 min
python test.py --weight_quant_bits 2 --activation_quant_bits 8 --qat_epochs 10 # best model CR
```

| Flag | Meaning (default) |
|---|---|
| `--weight_quant_bits` | weight bit-width, 2–8 (8) |
| `--activation_quant_bits` | activation bit-width, 2–8 (8) |
| `--first_last_bits` | bits for stem conv + classifier weights and inputs (8) |
| `--dw_bits` | weight bits for depthwise convs; 0 = same as weights (0) |
| `--qat_epochs` | quantization-aware fine-tuning epochs; 0 = post-training only (0) |
| `--qat_lr` | QAT learning rate (0.005) |
| `--calib_samples` | training images used to calibrate activation ranges (1024) |
| `--wandb_group`, `--run_name`, `--no_wandb`, `--save_packed` | logging / output options |

Each run prints accuracy, model / weight / activation compression ratios, the
overhead breakdown and measured VRAM, and writes `results/compression/<run>.json`
plus a per-layer table `results/compression/<run>_layers.csv`.

### 5. Compression sweep (Q3) — 28 runs, ~1 h

```bash
bash scripts/run_sweep.sh all     # or: ptq (18 runs) / qat (10 runs)
```
* `ptq_grid`: weights {8,6,5,4,3,2} × activations {8,6,4}, post-training only.
* `qat_grid`: weights {4,3,2} × activations {8,4}, 10 QAT epochs; for W3/W2 also
  with depthwise convs kept at 8 bits.

Parallel-coordinates chart: in the wandb project, filter runs by
Group ∈ {`ptq_grid`, `qat_grid`} → *Add panel → Parallel coordinates* with columns
`activation_quant_bits, weight_quant_bits, dw_bits, qat_epochs, compression_ratio,
model_size_mb, quantized_acc` → `results/plots/wandb_parallel_coordinates.png`.

### 6. Summary tables and best ratios (Q4)

```bash
python scripts/summarize_results.py
```
Writes `results/summary_table.{md,csv}`, `results/best_results.json` and
`results/plots/pareto_acc_vs_size.png`.

## Compression method (summary)

1. **BatchNorm folding** — `w' = w·γ/√(σ²+ε)`, `b' = β − μ·γ/√(σ²+ε)`; BN layers are removed (accuracy unchanged).
2. **Weights** — symmetric, per-output-channel uniform quantization (range ±(2^(b−1)−1);
   2-bit = ternary). Step sizes are initialised by a per-channel MSE clipping search.
3. **Activations** — per-tensor uniform quantization of the input of every conv/linear
   layer (53 tensors). Unsigned for post-ReLU6 inputs, signed for block outputs (detected
   during calibration); range set by MSE search on 1,024 training images.
4. **QAT (optional)** — fine-tunes weights, biases and all step sizes jointly
   (straight-through estimator for rounding, LSQ gradients for step sizes).
5. **Bit-packing** — deployment layers store only b-bit codes packed into `uint8`
   (⌈N·b/8⌉ bytes), FP32 per-channel scales, FP32 bias, FP32 activation scale and a
   3-byte metadata vector; weights are unpacked layer-by-layer at inference. The packed
   model matches the fake-quant model within ±0.03 % (identical for W8A8); all reported
   accuracies are those of the packed model.
6. **Exceptions** — stem conv and classifier kept at 8 bits (0.6 % of weights; input
   image is natively 8-bit); optional 8-bit depthwise convs; biases stay FP32; ReLU6,
   residual adds, pooling and dropout have no parameters.

### Size accounting

* **Model size** = all resident tensors (FP32: weights + BN params/buffers;
  packed: codes + scales + biases + activation scales + metadata).
* **Weight compression ratio** = FP32 conv/linear weight bytes ÷ (packed codes + weight scales).
* **Activation compression ratio** — one test image (batch 1) is run through the model;
  a forward pre-hook on each compressed layer records the activation tensor it reads.
  FP32 = numel × 4 B; quantized = ⌈numel × a_bits / 8⌉ + 5 B (scale + sign flag);
  ratio = Σ FP32 ÷ Σ quantized.
* **VRAM (cross-check)** = `torch.cuda.memory_allocated()` increase when the model is moved to the GPU.
