"""
compression/modules.py - Quantized layers.

Two representations of every compressed layer:

1. Simulation ("fake-quant") layers - QuantConv2d / QuantLinear
   Keep FP32 latent weights; quantize weights and input activations on the fly.
   Used for calibration, QAT fine-tuning and accuracy measurement.

2. Deployment ("packed") layers - PackedConv2d / PackedLinear
   Hold ONLY the compressed tensors in memory:
     w_packed : b-bit weight codes bit-packed into uint8          (payload)
     w_scale  : FP32 step size per output channel                 (overhead)
     bias     : FP32 bias (BatchNorm folded into it)              (overhead)
     a_scale  : FP32 step size of the input activation            (overhead)
     qmeta    : uint8 [w_bits, a_bits, a_signed]                  (overhead)
   Weights are unpacked/dequantized transiently inside forward(), layer by
   layer, so the resident model size is the packed size. Outputs are
   bit-identical to the fake-quant layers.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant_ops import (fake_quant, mse_scale_per_channel, mse_scale_per_tensor,
                        pack_bits, qrange, quantize_int, unpack_bits)

FP = 32  # bit-width meaning "leave in floating point"


class ActQuantizer(nn.Module):
    """Per-tensor activation quantizer with a learnable step size.

    mode 'off'   : pass-through
    mode 'calib' : collect random samples of the input to set the range
    mode 'quant' : fake-quantize (unsigned if the calibrated input is >= 0,
                   e.g. after ReLU6; signed otherwise, e.g. block outputs)
    """

    def __init__(self, bits: int, samples_per_batch: int = 65536):
        super().__init__()
        self.bits = bits
        self.samples_per_batch = samples_per_batch
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("signed", torch.tensor(False))
        self.mode = "off"
        self._samples, self._min = [], float("inf")

    def step_size(self):
        return self.scale.abs().clamp_min(1e-8)

    def forward(self, x):
        if self.mode == "off" or self.bits >= FP:
            return x
        if self.mode == "calib":
            flat = x.detach().reshape(-1)
            idx = torch.randint(0, flat.numel(), (min(flat.numel(), self.samples_per_batch),),
                                device=flat.device)
            self._samples.append(flat[idx].float())
            self._min = min(self._min, flat.min().item())
            return x
        qmin, qmax = qrange(self.bits, bool(self.signed))
        g = 1.0 / math.sqrt(x[0].numel() * qmax)            # LSQ gradient scale
        return fake_quant(x.float(), self.step_size(), qmin, qmax, g)

    @torch.no_grad()
    def finish_calibration(self):
        self.signed.fill_(self._min < -1e-6)
        qmin, qmax = qrange(self.bits, bool(self.signed))
        self.scale.copy_(mse_scale_per_tensor(torch.cat(self._samples), qmin, qmax))
        self._samples, self._min = [], float("inf")
        self.mode = "quant"


class _QuantWeightMixin:
    """Per-output-channel symmetric weight quantization with LSQ step sizes,
    initialised by an MSE clipping search."""

    def _init_quant(self, w_bits, a_bits):
        self.w_bits = w_bits
        self.act_q = ActQuantizer(a_bits)
        if w_bits < FP:
            qmin, qmax = qrange(w_bits, signed=True, restricted=True)
            self.w_scale = nn.Parameter(mse_scale_per_channel(self.weight, qmin, qmax))

    def w_step(self):
        return self.w_scale.abs().clamp_min(1e-8)

    def quantized_weight(self):
        if self.w_bits >= FP:
            return self.weight
        qmin, qmax = qrange(self.w_bits, signed=True, restricted=True)
        shape = (-1,) + (1,) * (self.weight.dim() - 1)
        g = 1.0 / math.sqrt(self.weight[0].numel() * qmax)
        return fake_quant(self.weight, self.w_step().view(shape), qmin, qmax, g)


class QuantConv2d(nn.Conv2d, _QuantWeightMixin):
    """Conv2d with fake-quantized weights and input activations."""

    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int):
        super().__init__(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                         conv.padding, conv.dilation, conv.groups, bias=True,
                         device=conv.weight.device)
        with torch.no_grad():
            self.weight.copy_(conv.weight)
            self.bias.copy_(conv.bias if conv.bias is not None else torch.zeros_like(self.bias))
        self._init_quant(w_bits, a_bits)

    def forward(self, x):
        return self._conv_forward(self.act_q(x), self.quantized_weight(), self.bias)


class QuantLinear(nn.Linear, _QuantWeightMixin):
    """Linear with fake-quantized weights and input activations."""

    def __init__(self, fc: nn.Linear, w_bits: int, a_bits: int):
        super().__init__(fc.in_features, fc.out_features, bias=True, device=fc.weight.device)
        with torch.no_grad():
            self.weight.copy_(fc.weight)
            self.bias.copy_(fc.bias if fc.bias is not None else torch.zeros_like(self.bias))
        self._init_quant(w_bits, a_bits)

    def forward(self, x):
        return F.linear(self.act_q(x), self.quantized_weight(), self.bias)


class _PackedBase(nn.Module):
    """Holds only compressed tensors; dequantizes weights on the fly."""

    def _pack_from(self, q):
        w = q.weight.detach()
        self.weight_shape = tuple(w.shape)
        self.w_bits, self.a_bits = q.w_bits, q.act_q.bits
        a_signed = bool(q.act_q.signed)
        if self.w_bits < FP:
            qmin, qmax = qrange(self.w_bits, signed=True, restricted=True)
            s = q.w_step().detach().float()
            codes = quantize_int(w, s.view((-1,) + (1,) * (w.dim() - 1)), qmin, qmax)
            self.register_buffer("w_packed", pack_bits((codes + qmax).to(torch.int32), self.w_bits))
            self.register_buffer("w_scale", s.clone())
        else:  # layer left in FP32
            self.register_buffer("w_packed", w.float().clone())
            self.register_buffer("w_scale", torch.empty(0, device=w.device))
        self.register_buffer("bias", q.bias.detach().float().clone())
        a_s = q.act_q.step_size().detach().float().clone() if self.a_bits < FP else torch.empty(0)
        self.register_buffer("a_scale", a_s.to(w.device))
        self.register_buffer("qmeta", torch.tensor([min(self.w_bits, 255), min(self.a_bits, 255),
                                                    int(a_signed)], dtype=torch.uint8, device=w.device))

    def dequant_weight(self):
        if self.w_bits >= FP:
            return self.w_packed
        _, qmax = qrange(self.w_bits, signed=True, restricted=True)
        numel = math.prod(self.weight_shape)
        codes = unpack_bits(self.w_packed, self.w_bits, numel).float() - qmax
        return (codes.view(self.weight_shape[0], -1) * self.w_scale.view(-1, 1)).view(self.weight_shape)

    def quant_act(self, x):
        if self.a_bits >= FP:
            return x
        qmin, qmax = qrange(self.a_bits, bool(self.qmeta[2]))
        return torch.clamp(torch.round(x.float() / self.a_scale), qmin, qmax) * self.a_scale


class PackedConv2d(_PackedBase):
    def __init__(self, q: QuantConv2d):
        super().__init__()
        self.stride, self.padding = q.stride, q.padding
        self.dilation, self.groups = q.dilation, q.groups
        self._pack_from(q)

    def forward(self, x):
        return F.conv2d(self.quant_act(x), self.dequant_weight(), self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


class PackedLinear(_PackedBase):
    def __init__(self, q: QuantLinear):
        super().__init__()
        self._pack_from(q)

    def forward(self, x):
        return F.linear(self.quant_act(x), self.dequant_weight(), self.bias)
