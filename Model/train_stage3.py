#!/usr/bin/env python3
"""Train SegMiF with a MiT-native PLC/LRL/SRL residual adapter.

This is the effect-prioritized GraspALL variant:
  * SegMiF remains the strong no-GT-leakage RGB-D fusion baseline.
  * PLC routing is reused from the repaired Stage-1 checkpoint.
  * LRL/SRL response libraries are rebuilt in the same MiT-B3 feature space
    consumed by the SegFormer decoder.
  * Residual memory blocks are zero-initialized, so the model starts as the
    fair SegMiF baseline and learns PLC/LRL/SRL only when useful.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

from graspall.model_fusion import Fusion_Network3_ac, Network3  # noqa: E402
from graspall.config import GraspALLConfig  # noqa: E402
from graspall.data import GraspALLFrameDataset, build_class_mapping, discover_groups, split_groups, _load_depth, _load_mask, _load_rgb  # noqa: E402
from graspall.layers import RetinexDecomposer, enhance_depth, luminance_histogram  # noqa: E402
from graspall.metrics import SegmentationMetricMeter, dice_loss  # noqa: E402
from graspall.model import ParametricLuminanceCurve  # noqa: E402
from graspall.training import append_metrics, save_stage3_visualization, setup_run  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-output-dir", required=True, help="Stage-1/2 run root containing stage1/best/plc.pt.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pretrained", default=str(ROOT / "pretrained" / "mit_b3.pth"))
    parser.add_argument("--backbone", default="mit_b3")
    parser.add_argument("--data-roots", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--sequence-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--max-groups-per-scene", type=int, default=882)
    parser.add_argument("--train-groups-per-scene", type=int, default=542)
    parser.add_argument("--eval-groups-per-scene", type=int, default=340)
    parser.add_argument("--test-groups-per-scene", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--library-max-samples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--fusion-lr", type=float, default=5e-5)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr-multiplier", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--fusion-only-epochs", type=int, default=4)
    parser.add_argument("--adapter-start-epoch", type=int, default=13)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--fusion-residual-scale", type=float, default=0.4)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--retinex-reg-weight", type=float, default=0.02)
    parser.add_argument("--adapter-tv-weight", type=float, default=0.0)
    parser.add_argument("--adapter-max-tokens", type=int, default=576)
    parser.add_argument("--plc-trainable", action="store_true")
    parser.add_argument("--plc-balance-weight", type=float, default=0.0)
    parser.add_argument("--sequence-balanced-routing", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--vis-every", type=int, default=5)
    parser.add_argument("--max-nonfinite-batches", type=int, default=5)
    parser.add_argument("--amp", action="store_true", help="Enable AMP. Default is off for stability on new variants.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def device_from(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def normalize_mit_input(image: torch.Tensor) -> torch.Tensor:
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (image - mean) / std


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return torch.cat([y, cr, cb], dim=1)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    y, cr, cb = ycbcr[:, 0:1], ycbcr[:, 1:2] - 0.5, ycbcr[:, 2:3] - 0.5
    r = y + 1.403 * cr
    g = y - 0.714 * cr - 0.344 * cb
    b = y + 1.773 * cb
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def load_mit_pretrained(model: Network3, path: Path) -> None:
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = dict(state)
    state.pop("head.weight", None)
    state.pop("head.bias", None)
    message = model.denoise_net.encoder.load_state_dict(state, strict=False)
    logging.info(
        "Loaded MiT pretrained=%s missing=%d unexpected=%d",
        path,
        len(message.missing_keys),
        len(message.unexpected_keys),
    )


def load_plc(source_output_dir: Path, device: torch.device) -> ParametricLuminanceCurve:
    plc = ParametricLuminanceCurve(num_curves=12, num_nodes=256, temperature=0.07)
    path = source_output_dir / "stage1" / "best" / "plc.pt"
    state = torch.load(path, map_location="cpu")
    plc.load_state_dict(state, strict=False)
    plc.to(device)
    plc.eval()
    for parameter in plc.parameters():
        parameter.requires_grad_(False)
    logging.info("Loaded repaired PLC from %s", path)
    return plc


class MultiScaleResponseLibrary(nn.Module):
    def __init__(self, num_slots: int, channels: list[int], alpha: float = 0.05):
        super().__init__()
        self.num_slots = int(num_slots)
        self.alpha = float(alpha)
        self.register_buffer("slot_counts", torch.zeros(self.num_slots))
        self.prototypes = nn.ParameterList([nn.Parameter(torch.empty(self.num_slots, ch, 0, 0), requires_grad=False) for ch in channels])

    def ensure_initialized(self, features: list[torch.Tensor]) -> None:
        for index, feature in enumerate(features):
            proto = self.prototypes[index]
            if proto.dim() == 4 and proto.numel() > 0:
                if proto.shape[1:] == feature.shape[1:]:
                    continue
                if proto.shape[1] == feature.shape[1]:
                    resized = F.interpolate(
                        proto.data.to(device=feature.device, dtype=feature.dtype),
                        size=feature.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    self.prototypes[index].data = resized
                    continue
            self.prototypes[index].data = torch.zeros(
                self.num_slots,
                *feature.shape[1:],
                device=feature.device,
                dtype=feature.dtype,
            )
        self.slot_counts.data = self.slot_counts.to(device=features[0].device, dtype=features[0].dtype)

    @torch.no_grad()
    def update_ema(self, features: list[torch.Tensor], weights: torch.Tensor) -> None:
        self.ensure_initialized(features)
        weights = weights.detach().to(device=features[0].device, dtype=features[0].dtype)
        denom = weights.sum(dim=0).clamp_min(1e-6)
        for scale_index, feature in enumerate(features):
            feature = feature.detach()
            proto = self.prototypes[scale_index].data
            for slot in range(self.num_slots):
                if denom[slot] <= 1e-6:
                    continue
                slot_mean = (feature * weights[:, slot].view(-1, 1, 1, 1)).sum(dim=0) / denom[slot]
                proto[slot].mul_(1.0 - self.alpha).add_(slot_mean, alpha=self.alpha)
        self.slot_counts.add_(denom)

    def retrieve(self, weights: torch.Tensor) -> list[torch.Tensor]:
        if self.prototypes[0].numel() == 0:
            raise RuntimeError("MultiScaleResponseLibrary must be calibrated before retrieval.")
        weights = weights.to(device=self.prototypes[0].device, dtype=self.prototypes[0].dtype)
        outputs: list[torch.Tensor] = []
        for proto in self.prototypes:
            view_shape = (weights.size(0), weights.size(1)) + (1,) * (proto.dim() - 1)
            outputs.append((weights.view(view_shape) * proto.unsqueeze(0)).sum(dim=1))
        return outputs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "prototypes": [proto.detach().cpu() for proto in self.prototypes],
                "slot_counts": self.slot_counts.detach().cpu(),
                "alpha": self.alpha,
                "num_slots": self.num_slots,
            },
            path,
        )


class ResidualMemoryBlock(nn.Module):
    """Cross-attention residual block with a harmless zero-initialized output."""

    def __init__(self, channels: int, num_heads: int = 8, max_tokens: int = 576):
        super().__init__()
        heads = min(int(num_heads), int(channels))
        while channels % heads:
            heads -= 1
        self.channels = int(channels)
        self.num_heads = max(1, heads)
        self.max_tokens = int(max_tokens)
        self.query_norm = nn.GroupNorm(1, channels)
        self.memory_norm = nn.GroupNorm(1, channels * 2)
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.k = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.v = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.out = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        nn.init.zeros_(self.out.weight)

    def forward(self, feature: torch.Tensor, light_memory: torch.Tensor, structural_memory: torch.Tensor) -> torch.Tensor:
        if light_memory.shape[-2:] != feature.shape[-2:]:
            light_memory = F.interpolate(light_memory, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        if structural_memory.shape[-2:] != feature.shape[-2:]:
            structural_memory = F.interpolate(structural_memory, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        memory = torch.cat([light_memory, structural_memory], dim=1)
        b, _, h, w = feature.shape
        attn_feature = feature
        attn_memory = memory
        if h * w > self.max_tokens:
            ratio = math.sqrt(float(self.max_tokens) / float(h * w))
            attn_h = max(1, int(round(h * ratio)))
            attn_w = max(1, int(round(w * ratio)))
            while attn_h * attn_w > self.max_tokens:
                if attn_h >= attn_w and attn_h > 1:
                    attn_h -= 1
                elif attn_w > 1:
                    attn_w -= 1
                else:
                    break
            attn_feature = F.adaptive_avg_pool2d(feature, (attn_h, attn_w))
            attn_memory = F.adaptive_avg_pool2d(memory, (attn_h, attn_w))
        _, _, ah, aw = attn_feature.shape
        head_dim = self.channels // self.num_heads
        memory_norm = self.memory_norm(attn_memory)
        q = self.q(self.query_norm(attn_feature)).reshape(b, self.num_heads, head_dim, ah * aw).transpose(-2, -1)
        k = self.k(memory_norm).reshape(b, self.num_heads, head_dim, ah * aw)
        v = self.v(memory_norm).reshape(b, self.num_heads, head_dim, ah * aw).transpose(-2, -1)
        score = torch.matmul(q, k) / math.sqrt(head_dim)
        score = F.softmax(score, dim=-1)
        attended = torch.matmul(score, v).transpose(-2, -1).reshape(b, self.channels, ah, aw)
        residual = self.out(attended)
        if residual.shape[-2:] != feature.shape[-2:]:
            residual = F.interpolate(residual, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        gate = self.gate(torch.cat([feature, residual], dim=1))
        return feature + self.residual_scale.clamp(0.0, 1.0) * gate * residual


class SegMiFNativeResidualModel(nn.Module):
    def __init__(
        self,
        backbone: str,
        num_classes: int,
        plc: ParametricLuminanceCurve,
        light_library: MultiScaleResponseLibrary,
        structural_library: MultiScaleResponseLibrary,
        adapter_max_tokens: int = 576,
        trainable_plc: bool = False,
        balance_loss_weight: float = 0.0,
    ):
        super().__init__()
        self.seg_model = Network3(backbone, num_classes, 256, pretrained=False)
        self.fusion_model = Fusion_Network3_ac()
        self.structure_model = Network3(backbone, num_classes, 256, pretrained=False)
        self.retinex = RetinexDecomposer()
        self.plc = plc
        self.trainable_plc = bool(trainable_plc)
        self.balance_loss_weight = float(balance_loss_weight)
        self.light_library = light_library
        self.structural_library = structural_library
        for module in (self.plc, self.light_library, self.structural_library):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        if self.trainable_plc:
            for parameter in self.plc.parameters():
                parameter.requires_grad_(True)
            self.plc.train()
        channels = list(self.seg_model.denoise_net.encoder.embed_dims)
        self.memory_blocks = nn.ModuleList([ResidualMemoryBlock(channels=value, max_tokens=adapter_max_tokens) for value in channels])

    def load_pretrained(self, path: Path) -> None:
        load_mit_pretrained(self.seg_model, path)
        load_mit_pretrained(self.structure_model, path)

    def set_phase_trainable(self, phase: str) -> None:
        set_trainable(self, False)
        if phase == "rgb_warmup":
            set_trainable(self.seg_model, True)
        elif phase == "fusion_only":
            set_trainable(self.fusion_model, True)
        else:
            set_trainable(self.seg_model, True)
            set_trainable(self.fusion_model, True)
            set_trainable(self.structure_model, True)
            set_trainable(self.retinex, True)
            set_trainable(self.memory_blocks, True)
        if self.trainable_plc and phase != "rgb_warmup":
            set_trainable(self.plc, True)
        else:
            set_trainable(self.plc, False)
        for module in (self.light_library, self.structural_library):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.plc.eval()
        self.light_library.eval()
        self.structural_library.eval()
        return self

    def encoder_param_groups(self) -> list[list[nn.Parameter]]:
        seg_groups = self.seg_model.denoise_net.get_param_groups()
        struct_groups = self.structure_model.denoise_net.get_param_groups()
        encoder_decay = list(seg_groups[0]) + list(struct_groups[0])
        encoder_no_decay = list(seg_groups[1]) + list(struct_groups[1])
        decoder = list(seg_groups[2])
        adapter = list(self.fusion_model.parameters())
        adapter += list(self.retinex.parameters())
        adapter += list(self.memory_blocks.parameters())
        return [encoder_decay, encoder_no_decay, decoder, adapter]

    def raw_logits(self, rgb: torch.Tensor) -> torch.Tensor:
        feats = self.seg_model.denoise_net.encoder(normalize_mit_input(rgb))
        return self.seg_model.denoise_net.decoder(feats)

    @torch.no_grad()
    def foreground_hint(self, rgb: torch.Tensor) -> torch.Tensor:
        logits = self.raw_logits(rgb)
        if logits.shape[-2:] != rgb.shape[-2:]:
            logits = F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return (1.0 - F.softmax(logits, dim=1)[:, :1]).clamp(0.0, 1.0)

    def fused_rgb(self, rgb: torch.Tensor, depth: torch.Tensor, residual_scale: float) -> torch.Tensor:
        ycbcr = rgb_to_ycbcr(rgb)
        hint = self.foreground_hint(rgb).repeat(1, 3, 1, 1)
        with torch.no_grad():
            feat0, feat1 = self.seg_model.denoise_net.encoder.forward_fusion(hint)
        luma_residual = torch.tanh(self.fusion_model(depth[:, 0:1], ycbcr, feat0, feat1))
        fused_y = (ycbcr[:, 0:1] + residual_scale * luma_residual).clamp(0.0, 1.0)
        return ycbcr_to_rgb(torch.cat([fused_y, ycbcr[:, 1:2], ycbcr[:, 2:3]], dim=1))

    def route(self, rgb: torch.Tensor, use_no_grad: bool = True) -> torch.Tensor:
        if use_no_grad or not self.trainable_plc:
            with torch.no_grad():
                plc_out = self.plc(luminance_histogram(rgb, self.plc.num_nodes))
        else:
            plc_out = self.plc(luminance_histogram(rgb, self.plc.num_nodes))
        return plc_out["curve_weights"]

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        use_fusion: bool,
        use_adapter: bool,
        fusion_residual_scale: float,
        route_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        image = self.fused_rgb(rgb, depth, fusion_residual_scale) if use_fusion else rgb
        features = list(self.seg_model.denoise_net.encoder(normalize_mit_input(image)))
        if not use_adapter:
            logits = self.seg_model.denoise_net.decoder(features)
            zero = logits.new_zeros(())
            return {
                "logits": logits,
                "prediction": logits.argmax(dim=1),
                "fused_rgb": image,
                "illumination": image.mean(dim=1, keepdim=True),
                "reflectance": image,
                "loss_retinex": zero,
                "loss_adapter_tv": zero,
                "loss_plc_balance": zero,
            }

        reflectance, illumination = self.retinex(rgb)
        structure_rgb = enhance_depth(depth).repeat(1, 3, 1, 1)
        structural_features = list(self.structure_model.denoise_net.encoder(normalize_mit_input(structure_rgb)))
        weights = route_weights if route_weights is not None else self.route(rgb, use_no_grad=not self.trainable_plc)
        light_memory = self.light_library.retrieve(weights)
        structural_memory = self.structural_library.retrieve(weights)
        if use_adapter:
            features = [
                block(feature, light_mem, struct_mem + struct_feat)
                for block, feature, light_mem, struct_mem, struct_feat in zip(
                    self.memory_blocks,
                    features,
                    light_memory,
                    structural_memory,
                    structural_features,
                )
            ]
        logits = self.seg_model.denoise_net.decoder(features)
        return {
            "logits": logits,
            "prediction": logits.argmax(dim=1),
            "fused_rgb": image,
            "illumination": illumination,
            "reflectance": reflectance,
            "loss_retinex": self.retinex.regularization_loss(),
            "loss_adapter_tv": adapter_tv_loss(features),
            "loss_plc_balance": plc_balance_loss(weights, self.plc.num_curves),
        }

    def save_artifacts(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.state_dict(),
                "seg_model": self.seg_model.state_dict(),
                "fusion_model": self.fusion_model.state_dict(),
                "structure_model": self.structure_model.state_dict(),
                "retinex": self.retinex.state_dict(),
                "memory_blocks": self.memory_blocks.state_dict(),
                "plc": self.plc.state_dict(),
                "light_library": [proto.detach().cpu() for proto in self.light_library.prototypes],
                "structural_library": [proto.detach().cpu() for proto in self.structural_library.prototypes],
            },
            directory / "model.pt",
        )


def set_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def adapter_tv_loss(features: list[torch.Tensor]) -> torch.Tensor:
    if not features:
        return torch.zeros(())
    loss = features[0].new_zeros(())
    for feature in features:
        loss = loss + (feature[..., :, 1:] - feature[..., :, :-1]).abs().mean()
        loss = loss + (feature[..., 1:, :] - feature[..., :-1, :]).abs().mean()
    return loss / (2 * len(features))


def plc_balance_loss(weights: torch.Tensor, num_slots: int) -> torch.Tensor:
    if weights.dim() != 2:
        return weights.new_zeros(())
    usage = weights.mean(dim=0)
    target = torch.full_like(usage, 1.0 / float(num_slots))
    return F.kl_div(usage.clamp_min(1e-8).log(), target, reduction="sum")


def build_groups(args: argparse.Namespace):
    groups = discover_groups(tuple(Path(item) for item in args.data_roots), 12)
    splitter = lambda name: split_groups(
        groups,
        name,
        args.max_groups_per_scene,
        args.train_groups_per_scene,
        args.eval_groups_per_scene,
        args.test_groups_per_scene,
    )
    return splitter("train"), splitter("eval"), splitter("full_test")


class GraspALLSequenceStage3Dataset(torch.utils.data.Dataset):
    def __init__(self, groups, image_size: int, class_names, class_aliases):
        self.groups = list(groups)
        self.image_size = int(image_size)
        self.class_to_index = build_class_mapping(class_names, class_aliases)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int):
        group = self.groups[index]
        rgb = torch.stack([_load_rgb(frame.rgb_path, self.image_size) for frame in group.frames], dim=0)
        depth = torch.stack([_load_depth(frame.depth_path, self.image_size) for frame in group.frames], dim=0)
        mask = torch.stack(
            [
                _load_mask(frame.label_path, frame.json_path, self.image_size, self.class_to_index)
                for frame in group.frames
            ],
            dim=0,
        )
        return {
            "rgb_sequence": rgb,
            "depth_sequence": depth,
            "mask_sequence": mask,
            "scene": group.scene,
            "group_id": torch.tensor(group.group_id, dtype=torch.long),
        }


def make_loader(groups, args: argparse.Namespace, split: str, shuffle: bool, batch_size: int) -> DataLoader:
    dataset = GraspALLFrameDataset(groups, args.image_size, GraspALLConfig.class_names, GraspALLConfig().class_aliases)
    limit = 0
    if split == "train":
        limit = args.max_train_samples
    elif split == "eval":
        limit = args.max_eval_samples
    elif split == "full_test":
        limit = args.max_test_samples
    if limit and limit > 0:
        dataset.frames = dataset.frames[: min(limit, len(dataset.frames))]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=shuffle,
    )


def make_sequence_loader(groups, args: argparse.Namespace, split: str, shuffle: bool, batch_size: int) -> DataLoader:
    dataset = GraspALLSequenceStage3Dataset(groups, args.image_size, GraspALLConfig.class_names, GraspALLConfig().class_aliases)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=shuffle,
    )


@torch.no_grad()
def calibrate_libraries(
    model: SegMiFNativeResidualModel,
    train_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    max_samples: int,
) -> None:
    model.eval()
    seen = 0
    for batch in tqdm(train_loader, desc="calibrate MiT-native LRL/SRL"):
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        if max_samples and seen >= max_samples:
            break
        if max_samples:
            keep = min(rgb.size(0), max_samples - seen)
            rgb = rgb[:keep]
            depth = depth[:keep]
        reflectance, _ = model.retinex(rgb)
        light_feats = list(model.seg_model.denoise_net.encoder(normalize_mit_input(reflectance)))
        depth_rgb = enhance_depth(depth).repeat(1, 3, 1, 1)
        struct_feats = list(model.structure_model.denoise_net.encoder(normalize_mit_input(depth_rgb)))
        weights = model.route(rgb)
        model.light_library.update_ema(light_feats, weights)
        model.structural_library.update_ema(struct_feats, weights)
        seen += rgb.size(0)
    model.light_library.save(output_dir / "stage1_mit_native" / "luminance_library.pt")
    model.structural_library.save(output_dir / "stage2_mit_native" / "structural_library.pt")
    logging.info(
        "Calibrated MiT-native libraries frames=%d slot_counts=%s",
        seen,
        [round(float(value), 2) for value in model.light_library.slot_counts.detach().cpu().tolist()],
    )


@torch.no_grad()
def evaluate(
    model: SegMiFNativeResidualModel,
    loader: DataLoader,
    cfg: GraspALLConfig,
    device: torch.device,
    use_fusion: bool,
    use_adapter: bool,
    fusion_residual_scale: float,
) -> dict[str, float]:
    model.eval()
    meter = SegmentationMetricMeter(cfg.num_classes)
    scene_meters: dict[str, SegmentationMetricMeter] = {}
    for batch in tqdm(loader, desc="eval", leave=False):
        rgb = batch["rgb"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        out = model(rgb, depth, use_fusion=use_fusion, use_adapter=use_adapter, fusion_residual_scale=fusion_residual_scale)
        logits = F.interpolate(out["logits"], size=mask.shape[-2:], mode="bilinear", align_corners=False)
        meter.update(logits, mask)
        for index, scene in enumerate(batch["scene"]):
            scene_meters.setdefault(scene, SegmentationMetricMeter(cfg.num_classes)).update(
                logits[index : index + 1],
                mask[index : index + 1],
            )
    metrics = meter.compute(cfg.class_names)
    for scene, scene_meter in scene_meters.items():
        metrics[f"{scene.lower()}_miou"] = scene_meter.compute(cfg.class_names)["foreground_miou"]
    return metrics


def phase_for_epoch(epoch: int, args: argparse.Namespace) -> tuple[str, bool, bool]:
    if epoch <= args.warmup_epochs:
        return "rgb_warmup", False, False
    if epoch <= args.warmup_epochs + args.fusion_only_epochs:
        return "fusion_only", True, False
    return "segmif_plc_residual", True, epoch >= args.adapter_start_epoch


def lr_factor_for_epoch(epoch: int, args: argparse.Namespace) -> float:
    if epoch <= args.warmup_epochs:
        return epoch / max(1, args.warmup_epochs)
    progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def save_topk(
    model: SegMiFNativeResidualModel,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    directory: Path,
    entries: list[dict],
    epoch: int,
    score: float,
    metrics: dict,
    args: argparse.Namespace,
    k: int,
) -> list[dict]:
    if len(entries) >= k and score <= min(item["score"] for item in entries):
        return entries
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"epoch_{epoch:04d}_foreground_miou_{score:.6f}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "score": score,
            "metrics": metrics,
            "args": vars(args),
        },
        path,
    )
    entries.append({"epoch": epoch, "score": float(score), "path": str(path), "metrics": metrics})
    entries.sort(key=lambda item: item["score"], reverse=True)
    while len(entries) > k:
        Path(entries.pop()["path"]).unlink(missing_ok=True)
    (directory.parent / "top3.json").write_text(json.dumps({"checkpoints": entries}, indent=2), encoding="utf-8")
    return entries


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    cfg = GraspALLConfig()
    cfg.output_dir = output_dir
    cfg.data_roots = tuple(Path(item) for item in args.data_roots)
    cfg.image_size = args.image_size
    cfg.seed = args.seed
    setup_run(output_dir, cfg)
    logging.info("SegMiF MiT-native residual args: %s", vars(args))

    device = device_from(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_groups, eval_groups, full_test_groups = build_groups(args)
    train_loader = make_loader(train_groups, args, "train", True, args.batch_size)
    sequence_train_loader = make_sequence_loader(train_groups, args, "train", True, args.sequence_batch_size) if args.sequence_balanced_routing else None
    eval_loader = make_loader(eval_groups, args, "eval", False, args.eval_batch_size)
    full_test_loader = make_loader(full_test_groups, args, "full_test", False, args.eval_batch_size)
    logging.info("Groups train=%d eval=%d full_test=%d", len(train_groups), len(eval_groups), len(full_test_groups))
    logging.info("Frames train=%d eval=%d full_test=%d", len(train_loader.dataset), len(eval_loader.dataset), len(full_test_loader.dataset))

    plc = load_plc(Path(args.source_output_dir), device)
    probe = Network3(args.backbone, cfg.num_classes, 256, pretrained=False)
    channels = list(probe.denoise_net.encoder.embed_dims)
    del probe
    light_library = MultiScaleResponseLibrary(plc.num_curves, channels, alpha=0.05).to(device)
    structural_library = MultiScaleResponseLibrary(plc.num_curves, channels, alpha=0.05).to(device)
    model = SegMiFNativeResidualModel(
        args.backbone,
        cfg.num_classes,
        plc,
        light_library,
        structural_library,
        adapter_max_tokens=args.adapter_max_tokens,
        trainable_plc=args.plc_trainable,
        balance_loss_weight=args.plc_balance_weight,
    ).to(device)
    model.load_pretrained(Path(args.pretrained))
    calibrate_libraries(model, train_loader, device, output_dir, args.library_max_samples)

    groups = model.encoder_param_groups()
    optimizer = torch.optim.AdamW(
        [
            {"params": groups[0], "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": groups[1], "lr": args.lr, "weight_decay": 0.0},
            {"params": groups[2], "lr": args.lr * args.head_lr_multiplier, "weight_decay": args.weight_decay},
            {"params": groups[3], "lr": args.adapter_lr, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.999),
    )
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    stage_dir = output_dir / "stage3"
    entries: list[dict] = []
    best = -float("inf")
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        phase, use_fusion, use_adapter = phase_for_epoch(epoch, args)
        factor = lr_factor_for_epoch(epoch, args)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * factor
        model.set_phase_trainable(phase)
        model.train()
        if phase == "fusion_only":
            model.seg_model.eval()
            model.structure_model.eval()
            model.retinex.eval()

        totals = {"loss": 0.0, "loss_ce": 0.0, "loss_dice": 0.0, "loss_retinex": 0.0, "loss_adapter_tv": 0.0, "loss_plc_balance": 0.0}
        steps = 0
        skipped = 0
        last = None
        loader = sequence_train_loader if args.sequence_balanced_routing else train_loader
        for batch in tqdm(loader, desc=f"stage3 {phase} {epoch}/{args.epochs}"):
            optimizer.zero_grad(set_to_none=True)
            if args.sequence_balanced_routing:
                rgb_seq = batch["rgb_sequence"].to(device, non_blocking=True)
                depth_seq = batch["depth_sequence"].to(device, non_blocking=True)
                mask_seq = batch["mask_sequence"].to(device, non_blocking=True)
                b, t, c, h, w = rgb_seq.shape
                flat_hist = luminance_histogram(rgb_seq.reshape(b * t, c, h, w), model.plc.num_nodes).view(b, t, -1)
                route_out = model.plc.forward_sequence(flat_hist)
                weights = route_out["curve_weights"].view(b, t, -1)
                balance_term = route_out["loss_balance"]
                total_loss = rgb_seq.new_zeros(())
                last = None
                for step in range(t):
                    rgb = rgb_seq[:, step]
                    depth = depth_seq[:, step]
                    mask = mask_seq[:, step]
                    with autocast(enabled=args.amp and device.type == "cuda"):
                        out = model(
                            rgb,
                            depth,
                            use_fusion=use_fusion,
                            use_adapter=use_adapter,
                            fusion_residual_scale=args.fusion_residual_scale,
                            route_weights=weights[:, step],
                        )
                        logits = F.interpolate(out["logits"], size=mask.shape[-2:], mode="bilinear", align_corners=False)
                        loss_ce = F.cross_entropy(logits, mask.long())
                        loss_dice = dice_loss(logits, mask)
                        loss = loss_ce + args.dice_weight * loss_dice
                        if use_adapter:
                            loss = loss + args.retinex_reg_weight * out["loss_retinex"]
                            loss = loss + args.adapter_tv_weight * out["loss_adapter_tv"]
                    total_loss = total_loss + loss
                    totals["loss_ce"] += float(loss_ce.detach().cpu())
                    totals["loss_dice"] += float(loss_dice.detach().cpu())
                    totals["loss_retinex"] += float(out["loss_retinex"].detach().cpu())
                    totals["loss_adapter_tv"] += float(out["loss_adapter_tv"].detach().cpu())
                    last = (rgb.detach(), mask.detach(), {"prediction": logits.argmax(1).detach(), "illumination": out["illumination"].detach()})
                total_loss = total_loss / max(1, t)
                if model.trainable_plc and args.plc_balance_weight > 0:
                    total_loss = total_loss + args.plc_balance_weight * balance_term
                if not torch.isfinite(total_loss):
                    skipped += 1
                    logging.warning("Skip non-finite sequence batch epoch=%d loss=%s", epoch, float(total_loss.detach().cpu()))
                    if skipped >= args.max_nonfinite_batches:
                        raise FloatingPointError(f"Too many non-finite batches at epoch {epoch}")
                    continue
                trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
                if args.amp and device.type == "cuda":
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip, error_if_nonfinite=True)
                if args.amp and device.type == "cuda":
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                totals["loss"] += float(total_loss.detach().cpu())
                totals["loss_plc_balance"] += float(balance_term.detach().cpu())
                steps += 1
            else:
                rgb = batch["rgb"].to(device, non_blocking=True)
                depth = batch["depth"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                with autocast(enabled=args.amp and device.type == "cuda"):
                    out = model(rgb, depth, use_fusion=use_fusion, use_adapter=use_adapter, fusion_residual_scale=args.fusion_residual_scale)
                    logits = F.interpolate(out["logits"], size=mask.shape[-2:], mode="bilinear", align_corners=False)
                    loss_ce = F.cross_entropy(logits, mask.long())
                    loss_dice = dice_loss(logits, mask)
                    loss = loss_ce + args.dice_weight * loss_dice
                    if use_adapter:
                        loss = loss + args.retinex_reg_weight * out["loss_retinex"]
                        loss = loss + args.adapter_tv_weight * out["loss_adapter_tv"]
                    if model.trainable_plc and args.plc_balance_weight > 0:
                        loss = loss + args.plc_balance_weight * out["loss_plc_balance"]
                if not torch.isfinite(loss):
                    skipped += 1
                    logging.warning("Skip non-finite batch epoch=%d loss=%s", epoch, float(loss.detach().cpu()))
                    optimizer.zero_grad(set_to_none=True)
                    if skipped >= args.max_nonfinite_batches:
                        raise FloatingPointError(f"Too many non-finite batches at epoch {epoch}")
                    continue
                trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
                if args.amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip, error_if_nonfinite=True)
                if args.amp and device.type == "cuda":
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                totals["loss"] += float(loss.detach().cpu())
                totals["loss_ce"] += float(loss_ce.detach().cpu())
                totals["loss_dice"] += float(loss_dice.detach().cpu())
                totals["loss_retinex"] += float(out["loss_retinex"].detach().cpu())
                totals["loss_adapter_tv"] += float(out["loss_adapter_tv"].detach().cpu())
                totals["loss_plc_balance"] += float(out["loss_plc_balance"].detach().cpu())
                steps += 1
                last = (rgb.detach(), mask.detach(), {"prediction": logits.argmax(1).detach(), "illumination": out["illumination"].detach()})

        metrics = evaluate(
            model,
            eval_loader,
            cfg,
            device,
            use_fusion=use_fusion,
            use_adapter=use_adapter,
            fusion_residual_scale=args.fusion_residual_scale,
        )
        row = {
            "stage": "stage3_segmif_mitnative_residual",
            "epoch": epoch,
            "phase": phase,
            "lr": optimizer.param_groups[0]["lr"],
            "skipped_nonfinite_batches": skipped,
            **{key: value / max(1, steps) for key, value in totals.items()},
            **metrics,
        }
        append_metrics(output_dir, row)
        logging.info("epoch %d metrics %s", epoch, row)

        score = metrics["foreground_miou"]
        if use_fusion:
            entries = save_topk(model, optimizer, scaler, stage_dir / "top3", entries, epoch, score, row, args, args.top_k)
        if last is not None and epoch % args.vis_every == 0:
            save_stage3_visualization(output_dir, epoch, *last)
        if epoch % args.save_every == 0:
            model.save_artifacts(stage_dir / "epochs" / f"epoch_{epoch:04d}")
        if score > best + args.min_delta:
            best = score
            bad_epochs = 0
        else:
            bad_epochs += 1
        if use_adapter and bad_epochs >= args.patience:
            logging.info("Early stop at epoch %d best=%.6f", epoch, best)
            break

    model.save_artifacts(stage_dir / "final")
    if entries:
        best_checkpoint = Path(entries[0]["path"])
        best_dir = stage_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_checkpoint, best_dir / "model.pt")
        full_rows = []
        for rank, entry in enumerate(entries, start=1):
            checkpoint = torch.load(entry["path"], map_location=device)
            model.load_state_dict(checkpoint["model"], strict=False)
            metrics = evaluate(
                model,
                full_test_loader,
                cfg,
                device,
                use_fusion=True,
                use_adapter=True,
                fusion_residual_scale=args.fusion_residual_scale,
            )
            row = {"rank": rank, "epoch": entry["epoch"], "checkpoint": entry["path"], **metrics}
            append_metrics(output_dir, {"stage": f"stage3_segmif_mitnative_residual_full_test_top{rank}", "epoch": entry["epoch"], **metrics})
            full_rows.append(row)
            logging.info("full-test top-%d metrics %s", rank, row)
        (stage_dir / "full_test_top3.json").write_text(json.dumps({"checkpoints": full_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
