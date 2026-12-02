"""Siamese UNet (FC-EF-diff 结构) for binary change detection.

两期影像共享同一个编码器，各层特征取绝对差后送入解码器。
只依赖 torch，不需要 mmcv / mmsegmentation，方便在云主机上一次装通。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SiameseUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        b = base
        self.e1 = ConvBlock(3, b)
        self.e2 = ConvBlock(b, b * 2)
        self.e3 = ConvBlock(b * 2, b * 4)
        self.e4 = ConvBlock(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)

        self.d3 = ConvBlock(b * 8 + b * 4, b * 4)
        self.d2 = ConvBlock(b * 4 + b * 2, b * 2)
        self.d1 = ConvBlock(b * 2 + b, b)
        self.head = nn.Conv2d(b, 1, 1)

    def encode(self, x):
        f1 = self.e1(x)
        f2 = self.e2(self.pool(f1))
        f3 = self.e3(self.pool(f2))
        f4 = self.e4(self.pool(f3))
        return [f1, f2, f3, f4]

    def forward(self, a, b):
        fa, fb = self.encode(a), self.encode(b)
        d = [torch.abs(x - y) for x, y in zip(fa, fb)]

        x = self.d3(torch.cat([F.interpolate(d[3], scale_factor=2, mode="bilinear", align_corners=False), d[2]], dim=1))
        x = self.d2(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), d[1]], dim=1))
        x = self.d1(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), d[0]], dim=1))
        return self.head(x).squeeze(1)  # (N, H, W) logits


def bce_dice_loss(logits, target, bce_weight=0.5):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    smooth = 1.0
    inter = (prob * target).sum(dim=(1, 2))
    union = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = 1 - ((2 * inter + smooth) / (union + smooth)).mean()
    return bce_weight * bce + (1 - bce_weight) * dice
