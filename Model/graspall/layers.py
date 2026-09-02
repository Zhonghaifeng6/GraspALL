from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional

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
    """Normalized multi-head cross-attention with optional memory-query mode."""

    def __init__(
        self,
        channels: int,
        memory_channels: int | None = None,
        num_heads: int = 8,
        query_from_memory: bool = False,
    ):
        super().__init__()
        memory_channels = int(memory_channels or channels)
        heads = min(int(num_heads), int(channels))
        while channels % heads:
            heads -= 1
        self.channels = int(channels)
        self.num_heads = max(1, heads)
        self.query_from_memory = bool(query_from_memory)
        self.query_norm = nn.GroupNorm(1, channels)
        self.memory_norm = nn.GroupNorm(1, memory_channels)
        q_channels = memory_channels if self.query_from_memory else channels
        kv_channels = channels if self.query_from_memory else memory_channels
        self.q = nn.Conv2d(q_channels, channels, 1, bias=False)
        self.k = nn.Conv2d(kv_channels, channels, 1, bias=False)
        self.v = nn.Conv2d(kv_channels, channels, 1, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid(),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, query_feature: torch.Tensor, memory_feature: torch.Tensor):
        if memory_feature.shape[-2:] != query_feature.shape[-2:]:
            memory_feature = F.interpolate(memory_feature, size=query_feature.shape[-2:], mode="bilinear", align_corners=False)
        b, _, h, w = query_feature.shape
        head_dim = self.channels // self.num_heads
        if self.query_from_memory:
            q_source = self.memory_norm(memory_feature)
            kv_source = self.query_norm(query_feature)
        else:
            q_source = self.query_norm(query_feature)
            kv_source = self.memory_norm(memory_feature)
        q = self.q(q_source).reshape(b, self.num_heads, head_dim, h * w).transpose(-2, -1)
        k = self.k(kv_source).reshape(b, self.num_heads, head_dim, h * w)
        v = self.v(kv_source).reshape(b, self.num_heads, head_dim, h * w).transpose(-2, -1)
        score = torch.matmul(q, k) / math.sqrt(head_dim)
        score = F.softmax(score, dim=-1)
        attended = torch.matmul(score, v).transpose(-2, -1).reshape(b, self.channels, h, w)
        attended = self.proj(attended)
        gate = self.gate(torch.cat([query_feature, attended], dim=1))
        scale = self.residual_scale.clamp(0.0, 1.0)
        return query_feature + scale * gate * attended, score.mean(dim=1)


class PointwiseAttention(nn.Module):
    """Legacy pointwise gate used in the older GraspALL Stage-3 ablation."""

    def __init__(self, channels: int):
        super().__init__()
        self.q_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, query_feature: torch.Tensor, memory_feature: torch.Tensor):
        if memory_feature.shape[-2:] != query_feature.shape[-2:]:
            memory_feature = F.interpolate(memory_feature, size=query_feature.shape[-2:], mode="bilinear", align_corners=False)
        q = self.q_proj(query_feature)
        k = self.k_proj(memory_feature)
        v = self.v_proj(memory_feature)
        logits = (q * k).sum(dim=1, keepdim=True) / math.sqrt(max(1, q.size(1)))
        score = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        scale = self.residual_scale.clamp(0.0, 1.0)
        return query_feature + scale * (v * score), score


class RetinexDecomposer(nn.Module):
    """U-Retinex-Net compatible reflectance/illumination decomposer."""

    def __init__(self, pretrained_path: Optional[Path | str] = None):
        super().__init__()
        self.decom = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 4, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self._last: dict[str, torch.Tensor] = {}
        if pretrained_path is None:
            candidate = Path(__file__).resolve().parents[2] / "pretrained" / "uretinex_init_low.pth"
            pretrained_path = candidate if candidate.exists() else None
        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)

    def _normalize_state_dict(self, state_dict: dict) -> dict[str, torch.Tensor]:
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if "model_R" in state_dict and isinstance(state_dict["model_R"], dict):
            state_dict = state_dict["model_R"]
        normalized: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            new_key = key
            for prefix in ("module.", "model_R.", "decom.", "net.", "model."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
            normalized[new_key] = value
        return normalized

    def load_pretrained(self, pretrained_path: Path | str, strict: bool = True) -> None:
        pretrained_path = Path(pretrained_path)
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        state_dict = self._normalize_state_dict(checkpoint)
        msg = self.decom.load_state_dict(state_dict, strict=strict)
        logging.info(
            "Loaded U-Retinex pretrained=%s missing=%d unexpected=%d",
            pretrained_path,
            len(msg.missing_keys),
            len(msg.unexpected_keys),
        )

    def forward(self, rgb: torch.Tensor):
        if rgb.dim() != 4 or rgb.size(1) != 3:
            raise ValueError(f"Expected [B,3,H,W], got {tuple(rgb.shape)}")
        latent = self.decom(rgb)
        reflectance = latent[:, :3].clamp(0.0, 1.0)
        illumination = latent[:, 3:4].clamp(1e-3, 1.0)
        self._last = {"rgb": rgb, "reflectance": reflectance, "illumination": illumination}
        return reflectance, illumination

    def regularization_loss(self) -> torch.Tensor:
        if not self._last:
            return next(self.parameters()).new_zeros(())
        rgb = self._last["rgb"]
        illumination = self._last["illumination"]
        reflectance = self._last["reflectance"]
        reconstructed = reflectance * illumination
        reconstruction = F.l1_loss(reconstructed, rgb)
        dx_i = illumination[..., :, 1:] - illumination[..., :, :-1]
        dy_i = illumination[..., 1:, :] - illumination[..., :-1, :]
        gray = rgb.mean(dim=1, keepdim=True)
        dx_g = gray[..., :, 1:] - gray[..., :, :-1]
        dy_g = gray[..., 1:, :] - gray[..., :-1, :]
        smooth = (dx_i.abs() * torch.exp(-10.0 * dx_g.abs())).mean()
        smooth = smooth + (dy_i.abs() * torch.exp(-10.0 * dy_g.abs())).mean()
        return reconstruction + 0.1 * smooth
