"""
Enhancement subnetwork (paper Fig. 4, eq. 2-4).
U-Net backbone with two output heads:
  - Dynamic filter K  (eq. 2): GAP -> FC -> (1, s, s) kernel
  - Exposure map E    (eq. 3): U-Net decoder -> sigmoid -> bilinear upsample
Output: Y' = (Y * K) o E    (eq. 4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two consecutive Conv2d + ReLU (paper: convolution blocks in Fig. 4)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class EnhancementNet(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = kernel_size
        k = kernel_size * kernel_size

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc1 = ConvBlock(1, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(128, 256)

        # ── Dynamic Filter Head (eq. 2) ───────────────────────────────────────
        self.gap       = nn.AdaptiveAvgPool2d(1)
        self.filter_fc = nn.Linear(256, k)

        # ── Exposure Map Decoder (eq. 3) ──────────────────────────────────────
        self.up3  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)   # 128 up + 128 skip

        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)    # 64 up + 64 skip

        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)     # 32 up + 32 skip

        self.exp_conv = nn.Conv2d(32, 1, 1)  # 1x1 conv before sigmoid

    def forward(self, y):
        # ── Encoder ──────────────────────────────────────────────────────────
        c1 = self.enc1(y);   p1 = self.pool1(c1)
        c2 = self.enc2(p1);  p2 = self.pool2(c2)
        c3 = self.enc3(p2);  p3 = self.pool3(c3)
        c4 = self.bottleneck(p3)

        # ── Dynamic Filter (eq. 2) ────────────────────────────────────────────
        b  = c4.shape[0]
        kf = self.gap(c4).view(b, 256)
        kf = self.filter_fc(kf).view(b, 1, self.kernel_size, self.kernel_size)

        # ── Exposure Map Decoder (eq. 3) ──────────────────────────────────────
        d3 = self.dec3(torch.cat([self.up3(c4), c3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), c2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), c1], dim=1))
        E  = torch.sigmoid(self.exp_conv(d1))
        E  = F.interpolate(E, size=y.shape[-2:], mode="bilinear", align_corners=False)

        # ── Apply filter then exposure map (eq. 4): Y' = (Y * K) o E ─────────
        pad = self.kernel_size // 2
        y_filtered = torch.cat(
            [F.conv2d(y[i:i+1], kf[i].unsqueeze(0), padding=pad) for i in range(b)],
            dim=0
        )
        return y_filtered * E
