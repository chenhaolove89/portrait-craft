"""An original small residual U-Net and its masked training objective."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.SiLU(),
    )


class SkinUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.enc1 = block(4, width)
        self.enc2 = block(width, 2 * width)
        self.bridge = block(2 * width, 4 * width)
        self.dec2 = block(6 * width, 2 * width)
        self.dec1 = block(3 * width, width)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residual(self, base, mask):
        a = self.enc1(torch.cat((base - 0.5, mask), 1))
        b = self.enc2(F.avg_pool2d(a, 2))
        c = self.bridge(F.avg_pool2d(b, 2))
        d = self.dec2(torch.cat((F.interpolate(c, size=b.shape[-2:]), b), 1))
        e = self.dec1(torch.cat((F.interpolate(d, size=a.shape[-2:]), a), 1))
        return self.head(e).float().tanh() * 0.20

    def forward(self, base, mask, alpha=1.0):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between zero and one")
        return (base + alpha * mask * self.residual(base, mask)).clamp(0, 1)


def weighted(value, weight):
    # Normalize each face separately so a large oval cannot dominate a batch.
    sums = (value * weight).sum((1, 2, 3))
    weights = weight.sum((1, 2, 3)) * value.shape[1]
    return (sums / weights.clamp_min(1e-8)).mean()


def masked_ssim(pred, target, mask):
    # Seven-pixel local moments, sampled every four pixels. Both the moments
    # and their final average only see skin, including at a feature boundary.
    def pool(x):
        return F.avg_pool2d(x, 7, stride=4)

    support = pool(mask)
    denom = support.clamp_min(1e-8)
    mean_p, mean_t = pool(mask * pred) / denom, pool(mask * target) / denom
    var_p = (pool(mask * pred.square()) / denom - mean_p.square()).clamp_min(0)
    var_t = (pool(mask * target.square()) / denom - mean_t.square()).clamp_min(0)
    cov = pool(mask * pred * target) / denom - mean_p * mean_t
    contrast = (2 * cov + 0.03**2) / (var_p + var_t + 0.03**2)
    luminance = (2 * mean_p * mean_t + 0.01**2) / (mean_p.square() + mean_t.square() + 0.01**2)
    return 1 - weighted(1 - (luminance * contrast).clamp(-1, 1), support)


def objective(pred, target, mask):
    pred, target, mask = pred.float(), target.float(), mask.float()
    delta = pred - target
    l1 = weighted(delta.abs(), mask)
    ssim = masked_ssim(pred, target, mask)
    gx = weighted(delta.diff(dim=3).abs(), torch.minimum(mask[..., 1:], mask[..., :-1]))
    gy = weighted(delta.diff(dim=2).abs(), torch.minimum(mask[:, :, 1:], mask[:, :, :-1]))
    grad = (gx + gy) / 2
    return {"loss": l1 + 0.20 * (1 - ssim) + 0.25 * grad, "l1": l1, "ssim": ssim, "gradient": grad}


class SkinDualHeadUNetV2(nn.Module):
    """Dual-head blemish probability + residual UNet matching bundled `pc_skin_unet_v2.onnx`."""

    def __init__(self, width=20):
        super().__init__()
        self.enc1 = block(4, width)
        self.enc2 = block(width, width * 2)
        self.enc3 = block(width * 2, width * 4)
        self.bridge = block(width * 4, width * 4)
        self.dec3 = block(width * 8, width * 2)
        self.dec2 = block(width * 4, width)
        self.dec1 = block(width * 2, width)
        self.blemish_head = nn.Conv2d(width, 1, 1)
        self.residual_head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, input_4ch):
        mask = input_4ch[:, 3:4]
        e1 = self.enc1(input_4ch)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bridge(F.avg_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        prob = torch.sigmoid(self.blemish_head(d1)) * mask
        res = torch.tanh(self.residual_head(d1)) * 0.22 * mask
        return prob, res
