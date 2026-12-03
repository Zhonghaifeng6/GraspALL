from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    FeatureAttention,
    RetinexDecomposer,
    UNetDecoder,
    UNetEncoder,
    canny_like,
    enhance_depth,
    luminance_histogram,
    rgb_to_luminance,
)


class ParametricLuminanceCurve(nn.Module):
    """Learnable luminance curve bank described in GraspALL Sec. 3.1."""

    def __init__(self, num_curves: int = 12, num_nodes: int = 256, temperature: float = 0.07):
        super().__init__()
        self.num_curves = int(num_curves)
        self.num_nodes = int(num_nodes)
        self.temperature = float(temperature)

        x = torch.linspace(0.0, 1.0, self.num_nodes)
        centers = torch.linspace(0.04, 0.96, self.num_curves)
        curves = []
        for center in centers:
            curves.append(torch.exp(-0.5 * ((x - center) / 0.10) ** 2).add(1e-4).log())
        self.curve_params = nn.Parameter(torch.stack(curves, dim=0))

    def curves(self) -> torch.Tensor:
        return F.softmax(self.curve_params, dim=-1)

    def forward(self, hist: torch.Tensor) -> Dict[str, torch.Tensor]:
        if hist.dim() != 2 or hist.size(1) != self.num_nodes:
            raise ValueError(f"Expected histogram [B,{self.num_nodes}], got {tuple(hist.shape)}")
        hist = hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-6)
        curves = self.curves()
        distance = torch.cdist(hist.float(), curves.float(), p=1).to(hist.dtype)
        logits = -distance / max(self.temperature, 1e-6)
        weights = F.softmax(logits, dim=1)
        return {
            "curves": curves,
            "distance": distance,
            "curve_logits": logits,
            "curve_weights": weights,
            "curve_ids": weights.argmax(dim=1),
            "matched_curve": weights @ curves.to(hist.dtype),
        }


class ResponseLibrary(nn.Module):
    """EMA feature library used for both LRL and SRL."""

    def __init__(self, num_slots: int = 12, alpha: float = 0.05):
        super().__init__()
        self.num_slots = int(num_slots)
        self.alpha = float(alpha)
        self.register_buffer("prototypes", torch.empty(self.num_slots, 0))
        self.register_buffer("slot_counts", torch.zeros(self.num_slots))

    @property
    def initialized(self) -> bool:
        return self.prototypes.dim() == 4 and self.prototypes.numel() > 0

    def ensure_initialized(self, features: torch.Tensor) -> None:
        if features.dim() != 4:
            raise ValueError(f"Expected feature maps [B,C,H,W], got {tuple(features.shape)}")
        if self.initialized:
            if self.prototypes.shape[1:] == features.shape[1:]:
                return
            if self.prototypes.shape[1] == features.shape[1]:
                self.prototypes = F.interpolate(
                    self.prototypes.to(device=features.device, dtype=features.dtype),
                    size=features.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                self.slot_counts = self.slot_counts.to(device=features.device, dtype=features.dtype)
                return
        self.prototypes = torch.zeros(self.num_slots, *features.shape[1:], device=features.device, dtype=features.dtype)
        self.slot_counts = torch.zeros(self.num_slots, device=features.device, dtype=features.dtype)

    def retrieve(self, weights_or_ids: torch.Tensor) -> torch.Tensor:
        if not self.initialized:
            raise RuntimeError("ResponseLibrary must be initialized before retrieval.")
        if weights_or_ids.dim() == 1:
            return self.prototypes[weights_or_ids.to(self.prototypes.device).long()]
        weights = weights_or_ids.to(device=self.prototypes.device, dtype=self.prototypes.dtype)
        view_shape = (weights.size(0), weights.size(1)) + (1,) * (self.prototypes.dim() - 1)
        return (weights.view(view_shape) * self.prototypes.unsqueeze(0)).sum(dim=1)

    @torch.no_grad()
    def update_ema(self, features: torch.Tensor, weights_or_ids: torch.Tensor) -> None:
        self.ensure_initialized(features)
        features = features.detach().to(device=self.prototypes.device, dtype=self.prototypes.dtype)
        if weights_or_ids.dim() == 1:
            weights = F.one_hot(weights_or_ids.to(self.prototypes.device).long(), self.num_slots).to(self.prototypes.dtype)
        else:
            weights = weights_or_ids.detach().to(device=self.prototypes.device, dtype=self.prototypes.dtype)

        denom = weights.sum(dim=0).clamp_min(1e-6)
        for slot in range(self.num_slots):
            if denom[slot] <= 1e-6:
                continue
            slot_mean = (features * weights[:, slot].view(-1, 1, 1, 1)).sum(dim=0) / denom[slot]
            self.prototypes[slot].mul_(1.0 - self.alpha).add_(slot_mean, alpha=self.alpha)
            self.slot_counts[slot] += denom[slot]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "prototypes": self.prototypes.detach().cpu(),
                "slot_counts": self.slot_counts.detach().cpu(),
                "alpha": self.alpha,
                "num_slots": self.num_slots,
            },
            path,
        )

    def load(self, path: Path, map_location: str | torch.device = "cpu") -> None:
        state = torch.load(path, map_location=map_location)
        self.prototypes = state["prototypes"].to(map_location)
        self.slot_counts = state.get("slot_counts", torch.zeros(self.num_slots)).to(map_location)
        self.alpha = float(state.get("alpha", self.alpha))


class LuminanceFeatureModel(nn.Module):
    """Stage A: PLC learning and luminance response library construction."""

    def __init__(
        self,
        num_curves: int = 12,
        curve_nodes: int = 256,
        temperature: float = 0.07,
        base_channels: int = 64,
        encoder_levels: int = 4,
        library_alpha: float = 0.05,
    ):
        super().__init__()
        self.plc = ParametricLuminanceCurve(num_curves, curve_nodes, temperature)
        self.encoder = UNetEncoder(3, base_channels, encoder_levels)
        self.decoder = UNetDecoder(3, base_channels, encoder_levels)
        self.luminance_library = ResponseLibrary(num_curves, library_alpha)

    def forward(self, rgb_sequence: torch.Tensor) -> Dict[str, torch.Tensor]:
        if rgb_sequence.dim() != 5:
            raise ValueError(f"Expected [B,T,3,H,W], got {tuple(rgb_sequence.shape)}")
        b, t, c, h, w = rgb_sequence.shape
        flat = rgb_sequence.reshape(b * t, c, h, w)

        means = rgb_to_luminance(flat).view(b, t, -1).mean(dim=-1)
        ref_idx = means.argmax(dim=1)
        reference = rgb_sequence[torch.arange(b, device=rgb_sequence.device), ref_idx]
        reference = reference[:, None].expand(-1, t, -1, -1, -1).reshape(b * t, c, h, w)

        plc = self.plc(luminance_histogram(flat, self.plc.num_nodes))
        feats = self.encoder(flat)
        encoded = feats[-1]
        reconstruction = torch.sigmoid(self.decoder(feats))

        self.luminance_library.ensure_initialized(encoded)
        retrieved = self.luminance_library.retrieve(plc["curve_weights"])

        return {
            "reconstruction": reconstruction,
            "reference": reference,
            "features": encoded,
            "retrieved_luminance": retrieved,
            "curve_weights": plc["curve_weights"],
            "curve_ids": plc["curve_ids"],
            "loss_recon": F.l1_loss(reconstruction, reference),
            "loss_sc": F.l1_loss(encoded, retrieved),
        }

    def save_artifacts(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"curve_params": self.plc.curve_params.detach().cpu()}, directory / "plc.pt")
        self.luminance_library.save(directory / "luminance_library.pt")
        torch.save(self.state_dict(), directory / "stage1_model.pt")


class StructuralFeatureModel(nn.Module):
    """Stage B: illumination-guided structural response library construction."""

    def __init__(
        self,
        plc: ParametricLuminanceCurve,
        luminance_library: ResponseLibrary,
        base_channels: int = 64,
        encoder_levels: int = 4,
        library_alpha: float = 0.05,
    ):
        super().__init__()
        self.plc = plc
        self.luminance_library = luminance_library
        for module in (self.plc, self.luminance_library):
            for param in module.parameters():
                param.requires_grad = False

        self.depth_encoder = UNetEncoder(1, base_channels, encoder_levels)
        last_channels = base_channels * (2 ** (encoder_levels - 1))
        self.structural_attention = FeatureAttention(last_channels)
        self.structural_decoder = UNetDecoder(1, base_channels, encoder_levels)
        self.structural_library = ResponseLibrary(plc.num_curves, library_alpha)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, canny_reference: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            plc = self.plc(luminance_histogram(rgb, self.plc.num_nodes))
            luminance_memory = self.luminance_library.retrieve(plc["curve_weights"])

        depth_feats = self.depth_encoder(enhance_depth(depth))
        depth_feature = depth_feats[-1]
        structural_feature, score = self.structural_attention(depth_feature, luminance_memory)
        structural_logits = self.structural_decoder([*depth_feats[:-1], structural_feature])

        self.structural_library.ensure_initialized(structural_feature)
        retrieved = self.structural_library.retrieve(plc["curve_weights"])

        reference = canny_reference if canny_reference is not None else rgb
        target = canny_like(reference)
        if target.shape[-2:] != structural_logits.shape[-2:]:
            target = F.interpolate(target, size=structural_logits.shape[-2:], mode="nearest")

        return {
            "structural_logits": structural_logits,
            "structural_target": target,
            "structural_feature": structural_feature,
            "retrieved_structural": retrieved,
            "curve_weights": plc["curve_weights"],
            "curve_ids": plc["curve_ids"],
            "attention_score": score,
            "loss_bce": F.binary_cross_entropy_with_logits(structural_logits, target),
            "loss_sc": F.l1_loss(structural_feature, retrieved.detach()),
        }

    def save_artifacts(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.structural_library.save(directory / "structural_library.pt")
        torch.save(self.state_dict(), directory / "stage2_model.pt")


class GraspALLModel(nn.Module):
    """Stage C: semantic mask prediction and depth-optimal grasp point search."""

    def __init__(
        self,
        plc: ParametricLuminanceCurve,
        luminance_library: ResponseLibrary,
        structural_library: ResponseLibrary,
        num_classes: int,
        base_channels: int = 64,
        encoder_levels: int = 4,
    ):
        super().__init__()
        self.plc = plc
        self.luminance_library = luminance_library
        self.structural_library = structural_library
        for module in (self.plc, self.luminance_library, self.structural_library):
            for param in module.parameters():
                param.requires_grad = False

        self.retinex = RetinexDecomposer()
        self.light_encoder = UNetEncoder(3, base_channels, encoder_levels)
        self.structure_encoder = UNetEncoder(1, base_channels, encoder_levels)
        last_channels = base_channels * (2 ** (encoder_levels - 1))
        self.light_attention = FeatureAttention(last_channels)
        self.structure_attention = FeatureAttention(last_channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(last_channels * 2, last_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU(inplace=True),
        )
        self.decoder = UNetDecoder(num_classes, base_channels, encoder_levels)

    def forward(self, rgb: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            plc = self.plc(luminance_histogram(rgb, self.plc.num_nodes))
            luminance_memory = self.luminance_library.retrieve(plc["curve_weights"])
            structural_memory = self.structural_library.retrieve(plc["curve_weights"])

        illumination, structure = self.retinex(rgb)
        light_feats = self.light_encoder(illumination)
        structure_feats = self.structure_encoder(structure)
        light_feature, light_score = self.light_attention(light_feats[-1], luminance_memory)
        structure_feature, structure_score = self.structure_attention(structure_feats[-1], structural_memory)
        fused = self.fusion(torch.cat([light_feature, structure_feature], dim=1))
        logits = self.decoder([*light_feats[:-1], fused])

        out = {
            "logits": logits,
            "prediction": logits.argmax(dim=1),
            "illumination": illumination,
            "structure": structure,
            "curve_weights": plc["curve_weights"],
            "curve_ids": plc["curve_ids"],
            "attention_light": light_score,
            "attention_structure": structure_score,
        }
        if mask is not None:
            if mask.dim() == 4 and mask.size(1) == 1:
                mask = mask.squeeze(1)
            if mask.shape[-2:] != logits.shape[-2:]:
                mask = F.interpolate(mask[:, None].float(), size=logits.shape[-2:], mode="nearest").squeeze(1).long()
            out["loss_ce"] = F.cross_entropy(logits, mask.long())
        return out

    def save_artifacts(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "stage3_model.pt")


def load_stage1(directory: Path, **model_kwargs) -> LuminanceFeatureModel:
    model = LuminanceFeatureModel(**model_kwargs)
    state_path = directory / "stage1_model.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu")
        model.load_state_dict(_compatible_state(model, state), strict=False)
    if (directory / "plc.pt").exists():
        plc_state = torch.load(directory / "plc.pt", map_location="cpu")
        model.plc.curve_params.data.copy_(plc_state["curve_params"])
    if (directory / "luminance_library.pt").exists():
        model.luminance_library.load(directory / "luminance_library.pt", map_location="cpu")
    return model


def load_stage2(directory: Path, stage1: LuminanceFeatureModel, **model_kwargs) -> StructuralFeatureModel:
    model = StructuralFeatureModel(stage1.plc, stage1.luminance_library, **model_kwargs)
    state_path = directory / "stage2_model.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu")
        model.load_state_dict(_compatible_state(model, state), strict=False)
    if (directory / "structural_library.pt").exists():
        model.structural_library.load(directory / "structural_library.pt", map_location="cpu")
    return model


def _compatible_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    current = model.state_dict()
    compatible = {}
    for key, value in state.items():
        if key in current and current[key].shape == value.shape:
            compatible[key] = value
    return compatible


def build_stage3(stage1_dir: Path, stage2_dir: Path, num_classes: int, **model_kwargs) -> GraspALLModel:
    common = {
        "num_curves": model_kwargs.pop("num_curves", 12),
        "curve_nodes": model_kwargs.pop("curve_nodes", 256),
        "temperature": model_kwargs.pop("temperature", 0.07),
        "base_channels": model_kwargs.get("base_channels", 64),
        "encoder_levels": model_kwargs.get("encoder_levels", 4),
        "library_alpha": model_kwargs.pop("library_alpha", 0.05),
    }
    stage1 = load_stage1(stage1_dir, **common)
    stage2 = load_stage2(stage2_dir, stage1, base_channels=common["base_channels"], encoder_levels=common["encoder_levels"])
    return GraspALLModel(stage1.plc, stage1.luminance_library, stage2.structural_library, num_classes, **model_kwargs)
