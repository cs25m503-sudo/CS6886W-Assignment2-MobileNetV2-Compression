"""
compression/quantize.py - Model-level compression pipeline (Q2a, Q2b).

  fold_batchnorm  : merge every Conv2d -> BatchNorm2d pair into one conv (+bias)
  quantize_model  : replace Conv2d / Linear with fake-quant layers using a
                    per-layer bit-width policy (exceptions: first/last, depthwise)
  calibrate       : set activation ranges from training images (MSE search)
  to_packed       : convert to bit-packed deployment layers
  layer_table     : per-layer description for the report
"""
import copy

import torch
import torch.nn as nn

from .modules import PackedConv2d, PackedLinear, QuantConv2d, QuantLinear, ActQuantizer


def _set_module(model, name, new):
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name) if parent_name else model, child, new)


@torch.no_grad()
def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Return a copy of `model` with BN folded into the preceding conv:
        w' = w * gamma / sqrt(var + eps)
        b' = beta + (b - mean) * gamma / sqrt(var + eps)
    BN layers become nn.Identity, so their 4 vectors (gamma, beta, mean, var)
    are no longer stored; only a bias vector remains per conv."""
    model = copy.deepcopy(model).eval()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        children = list(seq.named_children())
        for (n1, conv), (n2, bn) in zip(children, children[1:]):
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                                  conv.stride, conv.padding, conv.dilation, conv.groups,
                                  bias=True, device=conv.weight.device)
                fused.weight.copy_(conv.weight * k.view(-1, 1, 1, 1))
                b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                fused.bias.copy_(bn.bias + (b - bn.running_mean) * k)
                setattr(seq, n1, fused)
                setattr(seq, n2, nn.Identity())
    return model


def layer_kind(name, m, first_name, last_name):
    if name == first_name:
        return "stem conv 3x3"
    if name == last_name:
        return "classifier (linear)"
    if isinstance(m, nn.Conv2d) and m.groups > 1:
        return "depthwise 3x3"
    if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1):
        return "pointwise 1x1"
    return type(m).__name__


def quantize_model(model, w_bits, a_bits, first_last_bits=8, dw_bits=None):
    """Replace every Conv2d / Linear with a fake-quant layer.

    Bit-width policy:
      * first conv (stem) and final classifier : weights AND input activations at
        `first_last_bits` (input image is natively 8-bit; both layers are tiny but
        very sensitive)
      * depthwise convs : weights at `dw_bits` (defaults to w_bits)
      * all other convs : weights at w_bits, input activations at a_bits
    Returns (quantized model, list of per-layer configs).
    """
    model = copy.deepcopy(model)
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first_name, last_name = targets[0][0], targets[-1][0]
    cfg = []
    for name, m in targets:
        kind = layer_kind(name, m, first_name, last_name)
        if name in (first_name, last_name):
            wb, ab = first_last_bits, first_last_bits
        elif kind == "depthwise 3x3":
            wb, ab = (dw_bits or w_bits), a_bits
        else:
            wb, ab = w_bits, a_bits
        new = QuantConv2d(m, wb, ab) if isinstance(m, nn.Conv2d) else QuantLinear(m, wb, ab)
        _set_module(model, name, new)
        cfg.append({"name": name, "kind": kind, "shape": list(m.weight.shape),
                    "params": m.weight.numel(), "w_bits": wb, "a_bits": ab})
    return model, cfg


def set_act_mode(model, mode):
    for m in model.modules():
        if isinstance(m, ActQuantizer):
            m.mode = mode


@torch.no_grad()
def calibrate(model, loader, device):
    """Collect activation samples on calibration images (training subset, no
    augmentation), then choose each activation range by MSE search."""
    model.eval()
    set_act_mode(model, "calib")
    for x, _ in loader:
        model(x.to(device))
    for m in model.modules():
        if isinstance(m, ActQuantizer) and m.mode == "calib":
            if m.bits >= 32:
                m.mode = "off"
            else:
                m.finish_calibration()


@torch.no_grad()
def to_packed(qmodel):
    """Deployment copy: every fake-quant layer -> bit-packed layer."""
    model = copy.deepcopy(qmodel).eval()
    for name, m in list(model.named_modules()):
        if isinstance(m, QuantConv2d):
            _set_module(model, name, PackedConv2d(m))
        elif isinstance(m, QuantLinear):
            _set_module(model, name, PackedLinear(m))
    return model


def fill_act_signedness(cfg, qmodel):
    """Add the calibrated activation signedness to the layer table."""
    mods = dict(qmodel.named_modules())
    for row in cfg:
        row["a_signed"] = bool(mods[row["name"]].act_q.signed)
    return cfg
