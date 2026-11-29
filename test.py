"""
test.py - Compress the trained MobileNet-v2 and evaluate it (Q2, Q3, Q4).

    python test.py --weight_quant_bits 8 --activation_quant_bits 8
    python test.py --weight_quant_bits 4 --activation_quant_bits 4 --qat_epochs 10

Pipeline:
  1. load FP32 checkpoint, evaluate                     (baseline accuracy)
  2. fold BatchNorm into convs                          (accuracy unchanged)
  3. replace Conv2d/Linear with fake-quant layers       (per-layer bit policy)
  4. calibrate activation ranges on 1024 train images   (PTQ)
  5. optional QAT fine-tuning with learnable step sizes
  6. convert to bit-packed layers, evaluate the packed model (reported accuracy)
  7. in-memory size accounting + activation measurement, log to wandb
"""
import argparse
import csv
import json
import os

import torch
import wandb

from compression.qat import qat_finetune
from compression.quantize import (calibrate, fill_act_signedness, fold_batchnorm,
                                  quantize_model, to_packed)
from compression.size_utils import (MB, activation_footprint, fp32_breakdown,
                                    measure_cuda_bytes, packed_breakdown)
from data import get_calibration_loader, get_loaders
from evaluate import evaluate, get_test_loader, load_model
from utils import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Quantize MobileNet-v2 (own implementation)")
    p.add_argument("--ckpt", default="checkpoints/mobilenetv2_cifar10_fp32.pth")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--weight_quant_bits", type=int, default=8)
    p.add_argument("--activation_quant_bits", type=int, default=8)
    p.add_argument("--first_last_bits", type=int, default=8,
                   help="bits for stem conv + classifier (weights and input activations)")
    p.add_argument("--dw_bits", type=int, default=0,
                   help="weight bits for depthwise convs (0 = same as --weight_quant_bits)")
    p.add_argument("--calib_samples", type=int, default=1024)
    p.add_argument("--qat_epochs", type=int, default=0, help="0 = post-training quantization only")
    p.add_argument("--qat_lr", type=float, default=0.005)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb_project", default="cs6886w-a2-mobilenetv2")
    p.add_argument("--run_name", default="")
    p.add_argument("--wandb_group", default="", help="e.g. ptq_grid / qat_grid")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--save_packed", action="store_true", help="save packed state_dict")
    return p.parse_args()


def main():
    args = parse_args()
    # Deterministic cuDNN kernels: calibration and accuracy are bit-reproducible.
    set_seed(args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wb, ab = args.weight_quant_bits, args.activation_quant_bits
    name = args.run_name or (f"W{wb}A{ab}_fl{args.first_last_bits}"
                             f"_dw{args.dw_bits or wb}_qat{args.qat_epochs}")
    run = None
    if not args.no_wandb:
        run = wandb.init(project=args.wandb_project, name=name, config=vars(args),
                         job_type="compress", group=args.wandb_group or None)

    test_loader = get_test_loader(args.data_dir)
    calib_loader = get_calibration_loader(args.data_dir, args.calib_samples, seed=args.seed)

    # 1-2. baseline and BN folding
    fp32_model, _ = load_model(args.ckpt, device)
    _, fp32_acc = evaluate(fp32_model, test_loader, device)
    folded = fold_batchnorm(fp32_model)
    _, folded_acc = evaluate(folded, test_loader, device)

    # 3-4. quantize + calibrate (post-training quantization)
    qmodel, layer_cfg = quantize_model(folded, wb, ab, args.first_last_bits, args.dw_bits or None)
    calibrate(qmodel, calib_loader, device)
    _, ptq_acc = evaluate(qmodel, test_loader, device)
    print(f"[{name}] FP32 {fp32_acc:.2f}% | BN-folded {folded_acc:.2f}% | PTQ {ptq_acc:.2f}%")

    # 5. optional QAT
    qat_acc = None
    if args.qat_epochs > 0:
        train_loader, _ = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.seed)
        qat_acc = qat_finetune(qmodel, train_loader, test_loader, device, args.qat_epochs,
                               lr=args.qat_lr, log_fn=(run.log if run else None))

    # 6. packed deployment model
    packed = to_packed(qmodel)
    _, packed_acc = evaluate(packed, test_loader, device)

    # 7. size accounting
    fp = fp32_breakdown(fp32_model)
    pk = packed_breakdown(packed)
    fp_vram, pk_vram = measure_cuda_bytes(fp32_model), measure_cuda_bytes(packed)
    sample, _ = next(iter(test_loader))
    act = activation_footprint(packed, sample, device)
    weight_cr = fp["weights"] / (pk["weight_payload"] + pk["weight_scales"])
    model_cr = fp["total"] / pk["total"]

    res = {
        "run_name": name, "weight_quant_bits": wb, "activation_quant_bits": ab,
        "first_last_bits": args.first_last_bits, "dw_bits": args.dw_bits or wb,
        "qat_epochs": args.qat_epochs,
        "fp32_acc": fp32_acc, "bn_folded_acc": folded_acc, "ptq_acc": ptq_acc,
        "qat_acc": qat_acc, "quantized_acc": packed_acc,
        "acc_drop": fp32_acc - packed_acc,
        "fp32_model_mb": fp["total"] / MB, "model_size_mb": pk["total"] / MB,
        "compression_ratio": model_cr, "weight_compression_ratio": weight_cr,
        "activation_compression_ratio": act["ratio"],
        "activation_fp32_kb": act["fp32_bytes"] / 1024, "activation_quant_kb": act["quant_bytes"] / 1024,
        "activation_peak_ratio": act["peak_ratio"],
        "fp32_vram_mb": fp_vram / MB, "packed_vram_mb": pk_vram / MB,
        "vram_compression_ratio": fp_vram / pk_vram,
        "fp32_weights_mb": fp["weights"] / MB, "fp32_bn_kb": fp["bn"] / 1024,
        "fp32_bias_kb": fp["bias"] / 1024,
        "weight_payload_mb": pk["weight_payload"] / MB,
        "weight_scales_kb": pk["weight_scales"] / 1024, "bias_kb": pk["bias"] / 1024,
        "act_scales_bytes": pk["act_scales"], "qmeta_bytes": pk["qmeta"],
        "overhead_kb": pk["overhead"] / 1024,
        "overhead_pct": 100 * pk["overhead"] / pk["total"],
    }

    print(f"\n===== {name} =====")
    print(f"accuracy  : FP32 {fp32_acc:.2f}% -> packed {packed_acc:.2f}% "
          f"(PTQ {ptq_acc:.2f}%{'' if qat_acc is None else f', QAT {qat_acc:.2f}%'})")
    print(f"model     : {res['fp32_model_mb']:.3f} MB -> {res['model_size_mb']:.3f} MB "
          f"| compression ratio {model_cr:.2f}x")
    print(f"weights   : {res['fp32_weights_mb']:.3f} MB -> payload {res['weight_payload_mb']:.3f} MB "
          f"+ scales {res['weight_scales_kb']:.1f} KB | ratio {weight_cr:.2f}x")
    print(f"overheads : scales {res['weight_scales_kb']:.1f} KB, bias {res['bias_kb']:.1f} KB, "
          f"act scales {pk['act_scales']} B, qmeta {pk['qmeta']} B "
          f"= {res['overhead_kb']:.1f} KB ({res['overhead_pct']:.1f}% of model)")
    print(f"activations (1 image, {act['num_tensors']} tensors): {res['activation_fp32_kb']:.1f} KB -> "
          f"{res['activation_quant_kb']:.1f} KB | ratio {act['ratio']:.2f}x")
    print(f"VRAM (measured): {res['fp32_vram_mb']:.3f} MB -> {res['packed_vram_mb']:.3f} MB "
          f"| ratio {res['vram_compression_ratio']:.2f}x")

    os.makedirs("results/compression", exist_ok=True)
    with open(f"results/compression/{name}.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"results/compression/{name}_layers.csv", "w", newline="") as f:
        rows = fill_act_signedness(layer_cfg, qmodel)
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.save_packed:
        torch.save(packed.state_dict(), f"checkpoints/{name}_packed.pth")

    if run:
        run.summary.update(res)
        run.log({k: v for k, v in res.items() if isinstance(v, (int, float))})
        run.finish()


if __name__ == "__main__":
    main()
