from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_luminance(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError(f"Expected [B,3,H,W], got {tuple(rgb.shape)}")
    return (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).clamp(0.0, 1.0)


def luminance_histogram(rgb: torch.Tensor, bins: int = 256) -> torch.Tensor:
    y = rgb_to_luminance(rgb).detach()
    hists = []
    for sample in y:
        hist = torch.histc(sample.float(), bins=bins, min=0.0, max=1.0)
        hists.append(hist / hist.sum().clamp_min(1.0))
    return torch.stack(hists, 0).to(device=rgb.device, dtype=rgb.dtype)


def canny_like(rgb: torch.Tensor, threshold: float = 0.18) -> torch.Tensor:
    y = rgb_to_luminance(rgb).unsqueeze(1)
    sx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=rgb.device, dtype=rgb.dtype).view(1, 1, 3, 3)
    sy = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=rgb.device, dtype=rgb.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(y, sx, padding=1)
    gy = F.conv2d(y, sy, padding=1)
    mag = torch.sqrt(gx.square() + gy.square() + 1e-8)
    mag = mag / mag.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return (mag > threshold).to(rgb.dtype)


def enhance_depth(depth: torch.Tensor, invalid_value: float = 0.0) -> torch.Tensor:
    if depth.dim() != 4 or depth.size(1) != 1:
        raise ValueError(f"Expected [B,1,H,W], got {tuple(depth.shape)}")
    x = depth.float()
    valid = torch.isfinite(x) & (x > invalid_value)
    x = torch.where(valid, x, torch.zeros_like(x))
    v = valid.to(x.dtype)
    kernel = torch.ones(1, 1, 5, 5, device=x.device, dtype=x.dtype)
    for _ in range(2):
        summed = F.conv2d(x * v, kernel, padding=2)
        counts = F.conv2d(v, kernel, padding=2).clamp_min(1.0)
        x = torch.where(v > 0, x, summed / counts)
        v = torch.ones_like(v)
    return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 64, levels: int = 4):
        super().__init__()
        channels = [base_channels * (2 ** i) for i in range(levels)]
        self.blocks = nn.ModuleList()
        last = in_channels
        for ch in channels:
            self.blocks.append(ConvBlock(last, ch))
            last = ch
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            feats.append(x)
            if i != len(self.blocks) - 1:
                x = self.pool(x)
        return feats


class UNetDecoder(nn.Module):
    def __init__(self, out_channels: int, base_channels: int = 64, levels: int = 4):
        super().__init__()
        channels = [base_channels * (2 ** i) for i in range(levels)]
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in reversed(range(levels - 1)):
            self.ups.append(nn.ConvTranspose2d(channels[i + 1], channels[i], kernel_size=2, stride=2))
            self.blocks.append(ConvBlock(channels[i] * 2, channels[i]))
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        x = feats[-1]
        for idx, (up, block) in enumerate(zip(self.ups, self.blocks)):
            x = up(x)
            skip = feats[-2 - idx]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([skip, x], dim=1))
        return self.head(x)


class FeatureAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)

    def forward(self, query_feature: torch.Tensor, memory_feature: torch.Tensor):
        if memory_feature.shape[-2:] != query_feature.shape[-2:]:
            memory_feature = F.interpolate(memory_feature, size=query_feature.shape[-2:], mode="bilinear", align_corners=False)
        q = self.q(query_feature)
        k = self.k(memory_feature)
        v = self.v(memory_feature)
        score = (q * k).sum(dim=1, keepdim=True) / math.sqrt(q.size(1))
        score = F.softmax(score.flatten(2), dim=-1).view_as(score)
        return query_feature + v * score, score


class RetinexDecomposer(nn.Module):
    def __init__(self, base_channels: int = 32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.light_head = nn.Conv2d(base_channels, 3, 3, padding=1)
        self.structure_head = nn.Conv2d(base_channels + 3, 1, 3, padding=1)

    def forward(self, rgb: torch.Tensor):
        feat = self.shared(rgb)
        light = torch.sigmoid(self.light_head(feat)).clamp_min(1e-4)
        reflectance = (rgb / light).clamp(0.0, 1.0)
        structure = torch.sigmoid(self.structure_head(torch.cat([feat, reflectance], dim=1)))
        return light, structure
