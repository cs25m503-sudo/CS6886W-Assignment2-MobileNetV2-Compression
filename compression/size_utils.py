"""
compression/size_utils.py - In-memory size accounting (Q2c, Q4).

All sizes are IN-MEMORY sizes, i.e. the bytes of the tensors that are resident
when the model is loaded (numel * element_size of every parameter/buffer),
not file sizes. MB = 2^20 bytes.

  model_bytes          : total resident bytes of a model (params + buffers)
  fp32_breakdown       : baseline split into conv/linear weights, BN, biases
  packed_breakdown     : compressed split into weight payload and overheads
  measure_cuda_bytes   : cross-check - actual VRAM allocated when the model is
                         moved to the GPU (torch.cuda.memory_allocated delta)
  activation_footprint : activation memory for one image, FP32 vs quantized
"""
import copy
import math

import torch
import torch.nn as nn

from .modules import PackedConv2d, PackedLinear, QuantConv2d, QuantLinear

MB = 1024 ** 2


def tensor_bytes(t):
    return t.numel() * t.element_size()


def model_bytes(model):
    return sum(tensor_bytes(t) for t in model.state_dict().values())


def fp32_breakdown(model):
    d = {"weights": 0, "bn": 0, "bias": 0}
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            d["weights"] += tensor_bytes(m.weight)
            if m.bias is not None:
                d["bias"] += tensor_bytes(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            d["bn"] += sum(tensor_bytes(t) for t in m.state_dict().values())
    d["total"] = model_bytes(model)
    return d


def packed_breakdown(packed):
    d = {"weight_payload": 0, "weight_scales": 0, "bias": 0, "act_scales": 0, "qmeta": 0}
    for m in packed.modules():
        if isinstance(m, (PackedConv2d, PackedLinear)):
            d["weight_payload"] += tensor_bytes(m.w_packed)
            d["weight_scales"] += tensor_bytes(m.w_scale)
            d["bias"] += tensor_bytes(m.bias)
            d["act_scales"] += tensor_bytes(m.a_scale)
            d["qmeta"] += tensor_bytes(m.qmeta)
    d["overhead"] = d["weight_scales"] + d["bias"] + d["act_scales"] + d["qmeta"]
    d["total"] = model_bytes(packed)
    return d


def measure_cuda_bytes(model):
    """VRAM actually allocated by moving a CPU copy of `model` to the GPU.
    Includes the CUDA caching allocator's 512-byte block rounding."""
    if not torch.cuda.is_available():
        return float("nan")
    m = copy.deepcopy(model).cpu()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    m = m.cuda()
    torch.cuda.synchronize()
    used = torch.cuda.memory_allocated() - before
    del m
    torch.cuda.empty_cache()
    return used


@torch.no_grad()
def activation_footprint(model, sample, device):
    """How activations are measured:
    one CIFAR-10 test image (batch size 1) is run through the model, and a
    forward pre-hook on every compressed layer records the size of the
    activation tensor that the layer reads (its input feature map).
      FP32 bytes      = numel * 4
      quantized bytes = ceil(numel * a_bits / 8) + 4 B scale + 1 B sign flag
    Reported: total over all layers and the largest single activation tensor.
    """
    rows = []

    def hook(mod, inp):
        n = inp[0].numel()
        a_bits = mod.act_q.bits if hasattr(mod, "act_q") else mod.a_bits
        q = 4 * n if a_bits >= 32 else math.ceil(n * a_bits / 8) + 5
        rows.append((n, 4 * n, q))

    hooks = [m.register_forward_pre_hook(hook) for m in model.modules()
             if isinstance(m, (QuantConv2d, QuantLinear, PackedConv2d, PackedLinear))]
    model.eval()(sample[:1].to(device))
    for h in hooks:
        h.remove()
    fp = sum(r[1] for r in rows)
    q = sum(r[2] for r in rows)
    peak_fp = max(r[1] for r in rows)
    peak_q = max(r[2] for r in rows)
    return {"num_tensors": len(rows), "fp32_bytes": fp, "quant_bytes": q,
            "ratio": fp / q, "peak_fp32_bytes": peak_fp, "peak_quant_bytes": peak_q,
            "peak_ratio": peak_fp / peak_q}
