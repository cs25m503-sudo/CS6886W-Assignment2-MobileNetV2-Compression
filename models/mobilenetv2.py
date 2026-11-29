"""
models/mobilenetv2.py - MobileNet-v2 adapted for CIFAR-10 (32x32 inputs) (Q1b).

Follows the torchvision reference (Sandler et al., 2018) with two CIFAR changes
so small images are not down-sampled too early:
  1. stem conv stride 2 -> 1
  2. second bottleneck stage (c=24) stride 2 -> 1
Resolution: 32 (stem) -> 32 -> 32 -> 16 -> 8 -> 8 -> 4 -> 4 -> global avg pool.
Total down-sampling is 8x (ImageNet version: 32x).

Only plain nn.Conv2d / nn.BatchNorm2d / nn.ReLU6 / nn.Linear modules are used,
so the compression code can locate and wrap every layer generically.

Sanity check:  python -m models.mobilenetv2
"""
import torch
import torch.nn as nn


def _make_divisible(v, divisor=8, min_value=None):
    """Round a channel count to a multiple of `divisor` (torchvision rule),
    never going more than 10% below the requested value."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    """Conv2d (no bias, BN follows) -> BatchNorm2d -> ReLU6."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1, bn_momentum=0.1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch, momentum=bn_momentum),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """Bottleneck block: 1x1 expand -> 3x3 depthwise -> 1x1 linear projection.
    Uses a residual connection when stride == 1 and in_ch == out_ch."""

    def __init__(self, in_ch, out_ch, stride, expand_ratio, bn_momentum=0.1):
        super().__init__()
        hidden = int(round(in_ch * expand_ratio))
        self.use_res_connect = stride == 1 and in_ch == out_ch
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_ch, hidden, kernel_size=1, bn_momentum=bn_momentum))   # expand
        layers += [
            ConvBNReLU(hidden, hidden, stride=stride, groups=hidden, bn_momentum=bn_momentum),  # depthwise
            nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False),                                     # project (linear)
            nn.BatchNorm2d(out_ch, momentum=bn_momentum),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


# t = expansion factor, c = output channels, n = repeats, s = stride of first block
CIFAR_INVERTED_RESIDUAL_SETTING = [
    [1, 16, 1, 1],
    [6, 24, 2, 1],   # ImageNet uses stride 2 here
    [6, 32, 3, 2],
    [6, 64, 4, 2],
    [6, 96, 3, 1],
    [6, 160, 3, 2],
    [6, 320, 1, 1],
]


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=10, width_mult=1.0, dropout=0.2,
                 bn_momentum=0.1, round_nearest=8):
        super().__init__()
        input_ch = _make_divisible(32 * width_mult, round_nearest)
        self.last_channel = _make_divisible(1280 * max(1.0, width_mult), round_nearest)

        features = [ConvBNReLU(3, input_ch, stride=1, bn_momentum=bn_momentum)]  # ImageNet: stride 2
        for t, c, n, s in CIFAR_INVERTED_RESIDUAL_SETTING:
            out_ch = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                features.append(InvertedResidual(input_ch, out_ch, s if i == 0 else 1, t, bn_momentum))
                input_ch = out_ch
        features.append(ConvBNReLU(input_ch, self.last_channel, kernel_size=1, bn_momentum=bn_momentum))
        self.features = nn.Sequential(*features)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.last_channel, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


if __name__ == "__main__":
    m = MobileNetV2()
    n_params = sum(p.numel() for p in m.parameters())
    n_buffers = sum(b.numel() for n, b in m.named_buffers() if "num_batches_tracked" not in n)
    convs = [x for x in m.modules() if isinstance(x, nn.Conv2d)]
    dw = [c for c in convs if c.groups > 1]
    print(f"parameters      : {n_params:,}")
    print(f"BN buffers      : {n_buffers:,} (running mean/var)")
    print(f"FP32 param size : {n_params * 4 / 1024**2:.2f} MiB")
    print(f"conv layers     : {len(convs)} ({len(dw)} depthwise, {len(convs) - len(dw)} standard/pointwise)")
    print(f"linear layers   : {sum(isinstance(x, nn.Linear) for x in m.modules())}")
    print(f"output shape    : {tuple(m(torch.randn(2, 3, 32, 32)).shape)}")
