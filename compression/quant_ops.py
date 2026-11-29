"""
compression/quant_ops.py - Low-level quantization primitives, written from scratch.

No torch.ao / torch.quantization / pruning APIs are used anywhere in this
project; everything below is plain tensor arithmetic.

  qrange                 integer range [qmin, qmax] for a bit-width / signedness
  fake_quant             quantize -> dequantize; STE + LSQ gradients when training
  quantize_int           float -> integer codes (used when packing)
  mse_scale_per_channel  per-output-channel clipping search (weights)
  mse_scale_per_tensor   per-tensor clipping search (activations)
  pack_bits/unpack_bits  store b-bit integer codes densely inside uint8 memory
"""
import torch


def qrange(bits: int, signed: bool, restricted: bool = False):
    """Integer range for `bits`.
    signed + restricted -> [-(2^(b-1)-1), 2^(b-1)-1]  (symmetric, used for weights;
                           e.g. 2-bit weights become ternary {-1, 0, 1})
    signed              -> [-2^(b-1), 2^(b-1)-1]       (signed activations)
    unsigned            -> [0, 2^b - 1]                (post-ReLU6 activations)
    """
    if signed:
        qmax = 2 ** (bits - 1) - 1
        qmin = -qmax if restricted else -(2 ** (bits - 1))
    else:
        qmin, qmax = 0, 2 ** bits - 1
    return qmin, qmax


def round_ste(x):
    """round() in the forward pass, identity gradient in the backward pass
    (straight-through estimator)."""
    return (x.round() - x).detach() + x


def grad_scale(s, g):
    """Value of s in the forward pass, gradient multiplied by g in the backward
    pass (LSQ step-size gradient scaling, Esser et al. 2020)."""
    return (s - s * g).detach() + s * g


def fake_quant(x, scale, qmin, qmax, grad_factor=1.0):
    """Uniform quantize-dequantize:  s * clamp(round(x / s), qmin, qmax).

    Training (autograd on): STE through round, learnable step size `scale`.
    Inference (no_grad):    exact integer grid, bit-identical to the packed model.
    """
    if torch.is_grad_enabled() and (x.requires_grad or scale.requires_grad):
        s = grad_scale(scale, grad_factor)
        return round_ste(torch.clamp(x / s, qmin, qmax)) * s
    return torch.clamp(torch.round(x / scale), qmin, qmax) * scale


def quantize_int(x, scale, qmin, qmax):
    """Float tensor -> integer codes (as float), same grid as fake_quant."""
    return torch.clamp(torch.round(x / scale), qmin, qmax)


@torch.no_grad()
def mse_scale_per_channel(w, qmin, qmax, n_grid=100, min_ratio=0.2):
    """For every output channel, pick the clipping value alpha = r * max|w_c|
    (r in [min_ratio, 1]) that minimises ||w_c - Q(w_c)||^2. Returns step sizes
    s_c = alpha_c / qmax, shape (out_channels,)."""
    wf = w.detach().reshape(w.shape[0], -1).float()
    wmax = wf.abs().amax(1).clamp_min(1e-8)
    best_err = torch.full_like(wmax, float("inf"))
    best_s = wmax / qmax
    for r in torch.linspace(min_ratio, 1.0, n_grid).tolist():
        s = wmax * r / qmax
        err = ((quantize_int(wf, s[:, None], qmin, qmax) * s[:, None] - wf) ** 2).sum(1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    return best_s


@torch.no_grad()
def mse_scale_per_tensor(samples, qmin, qmax, n_grid=100, min_ratio=0.05):
    """Per-tensor version for activations: search alpha = r * max|x| minimising
    the quantization MSE over calibration samples. Returns a scalar step size."""
    x = samples.float()
    amax = x.abs().max().clamp_min(1e-8)
    best_err, best_s = float("inf"), amax / qmax
    for r in torch.linspace(min_ratio, 1.0, n_grid).tolist():
        s = amax * r / qmax
        err = ((quantize_int(x, s, qmin, qmax) * s - x) ** 2).mean().item()
        if err < best_err:
            best_err, best_s = err, s
    return best_s


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack non-negative integer codes (< 2^bits) into a dense uint8 bitstream,
    LSB first. N codes of b bits occupy ceil(N * b / 8) bytes of memory."""
    flat = codes.reshape(-1).to(torch.int32)
    if bits == 8:
        return flat.to(torch.uint8)
    dev = flat.device
    shifts = torch.arange(bits, device=dev, dtype=torch.int32)
    stream = ((flat[:, None] >> shifts) & 1).reshape(-1)              # N * bits bits
    pad = (-stream.numel()) % 8
    if pad:
        stream = torch.cat([stream, stream.new_zeros(pad)])
    byte_w = 1 << torch.arange(8, device=dev, dtype=torch.int32)
    return (stream.view(-1, 8) * byte_w).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Inverse of pack_bits: returns `numel` integer codes (int32)."""
    if bits == 8:
        return packed[:numel].to(torch.int32)
    dev = packed.device
    stream = ((packed.to(torch.int32)[:, None] >> torch.arange(8, device=dev, dtype=torch.int32)) & 1)
    stream = stream.reshape(-1)[: numel * bits].view(numel, bits)
    return (stream << torch.arange(bits, device=dev, dtype=torch.int32)).sum(1)
