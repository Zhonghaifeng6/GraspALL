from typing import Dict, Optional, Tuple, Union
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_one import FeatureMapCodebook, ResponseLibrary, UNetDecoder, UNetEncoder, compute_histogram_luminance, rgb_to_luminance
from utils.depth_enhance import enhance_depth_tsd


def compute_canny_edges(img: torch.Tensor, low_thresh=100, high_thresh=200) -> torch.Tensor:
    """
    Dependency-light Canny-like structural target.

    OpenCV is intentionally not required for open-source reproducibility in the
    provided environment. This Sobel magnitude threshold approximates Canny maps
    and keeps the output shape [B,1,H,W] in {0,1}.
    """
    y = rgb_to_luminance(img).unsqueeze(1)
    sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(y, sobel_x, padding=1)
    gy = F.conv2d(y, sobel_y, padding=1)
    mag = torch.sqrt(gx.square() + gy.square() + 1e-8)
    threshold = max(float(low_thresh) / 255.0, 1e-4)
    return (mag > threshold).to(img.dtype)


class IlluminationGuidedStructuralAttention(nn.Module):
    """
    Runnable implementation of Eq. 5-style luminance-guided depth attention.

    Q comes from the retrieved luminance response M_L, while K/V come from the
    enhanced depth feature. The original notation does not fully specify tensor
    shapes, so this uses per-location compatibility:
        score = softmax(sum(Q*K)/sqrt(C)).
    ASSUMPTION: a residual F_de term stabilizes optimization.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.q_proj = nn.Conv2d(feature_dim, feature_dim, 1)
        self.k_proj = nn.Conv2d(feature_dim, feature_dim, 1)
        self.v_proj = nn.Conv2d(feature_dim, feature_dim, 1)

    def forward(self, luminance_feature: torch.Tensor, depth_feature: torch.Tensor):
        if luminance_feature.shape[-2:] != depth_feature.shape[-2:]:
            luminance_feature = F.interpolate(
                luminance_feature, size=depth_feature.shape[-2:], mode="bilinear", align_corners=False
            )
        q = self.q_proj(luminance_feature)
        k = self.k_proj(depth_feature)
        v = self.v_proj(depth_feature)
        logits = (q * k).sum(dim=1, keepdim=True) / math.sqrt(q.size(1))
        score = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        return v * score + depth_feature, score


class StructuralFeatureModel(nn.Module):
    """GraspALL B module: Structural Feature Modeling."""

    def __init__(
        self,
        num_slots: int = 12,
        feature_dim: int = 64,
        encoder_levels: int = 4,
        library_alpha: float = 0.05,
        device: Union[str, torch.device] = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.depth_encoder = UNetEncoder(1, feature_dim, encoder_levels)
        last_ch = feature_dim * (2 ** (encoder_levels - 1))
        self.attention = IlluminationGuidedStructuralAttention(last_ch)
        self.structural_decoder = UNetDecoder(1, feature_dim, encoder_levels)
        self.structural_response_library = ResponseLibrary(num_slots=num_slots, alpha=library_alpha)

    def forward(
        self,
        depth: torch.Tensor,
        luminance_feature: torch.Tensor,
        curve_weights: torch.Tensor,
        rgb_reference_for_canny: Optional[torch.Tensor] = None,
    ) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]]:
        enhanced_depth = enhance_depth_tsd(depth)
        depth_feats = self.depth_encoder(enhanced_depth)
        f_de = depth_feats[-1]
        if luminance_feature.shape[1] != f_de.shape[1]:
            raise ValueError(
                f"luminance_feature channel {luminance_feature.shape[1]} must match depth feature {f_de.shape[1]}"
            )
        f_s_en, score = self.attention(luminance_feature, f_de)
        structural_map_logits = self.structural_decoder([*depth_feats[:-1], f_s_en])

        self.structural_response_library._ensure_initialized(f_s_en)
        retrieved = self.structural_response_library.retrieve(curve_weights)

        losses = {}
        if rgb_reference_for_canny is not None:
            canny = compute_canny_edges(rgb_reference_for_canny).to(structural_map_logits.dtype)
            if canny.shape[-2:] != structural_map_logits.shape[-2:]:
                canny = F.interpolate(canny, size=structural_map_logits.shape[-2:], mode="nearest")
            losses["structural_bce"] = F.binary_cross_entropy_with_logits(structural_map_logits, canny)

        if self.training:
            self.structural_response_library.update_ema(f_s_en, curve_weights)

        return {
            "structural_feature": f_s_en,
            "retrieved_structural_feature": retrieved,
            "structural_map_logits": structural_map_logits,
            "enhanced_depth": enhanced_depth,
            "attention_score": score,
            "losses": losses,
        }


class Stage2Model(nn.Module):
    """Backward-compatible Stage-2 wrapper around StructuralFeatureModel."""

    def __init__(
        self,
        pretrained_stage1: dict,
        codebook_slots=12,
        encoder_base_ch=32,
        encoder_levels=4,
        ema_momentum=0.99,
        device="cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.curve_bank = pretrained_stage1["curve_bank"]
        self.brightness_codebook = pretrained_stage1["brightness_codebook"]
        for p in self.curve_bank.parameters():
            p.requires_grad = False
        self.model = StructuralFeatureModel(
            num_slots=codebook_slots,
            feature_dim=encoder_base_ch,
            encoder_levels=encoder_levels,
            library_alpha=1.0 - float(ema_momentum),
            device=device,
        )
        self.depth_encoder = self.model.depth_encoder
        self.encoder = self.model.depth_encoder
        self.decoder = self.model.structural_decoder
        self.structure_codebook = FeatureMapCodebook(
            num_slots=codebook_slots,
            feat_shape=self.model.structural_response_library.feature_shape or (
                encoder_base_ch * (2 ** (encoder_levels - 1)),
                384 // (2 ** (encoder_levels - 1)),
                384 // (2 ** (encoder_levels - 1)),
            ),
            momentum=ema_momentum,
        )
        self.model.structural_response_library = self.structure_codebook

    def _plc_match(self, imgs: torch.Tensor):
        hist = compute_histogram_luminance(imgs, self.curve_bank.num_nodes)
        return self.curve_bank(hist)

    def match_curve_idx(self, Y: torch.Tensor) -> torch.LongTensor:
        if Y.dim() == 3:
            bins = self.curve_bank.num_nodes
            hist = []
            for sample in Y.detach():
                h = torch.histc(sample.float(), bins=bins, min=0.0, max=1.0)
                hist.append(h / h.sum().clamp_min(1.0))
            plc = self.curve_bank(torch.stack(hist, 0).to(Y.device, Y.dtype))
            return plc["hard_curve_id"]
        raise ValueError(f"Expected luminance [B,H,W], got {tuple(Y.shape)}")

    def forward(self, imgs: torch.Tensor, depth: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        plc = self._plc_match(imgs)
        luminance_feature = self.brightness_codebook.retrieve(plc["curve_weights"])
        out = self.model(
            depth=depth,
            luminance_feature=luminance_feature,
            curve_weights=plc["curve_weights"],
            rgb_reference_for_canny=imgs,
        )
        aux = {
            "curve_idx": plc["hard_curve_id"],
            "curve_weights": plc["curve_weights"],
            "bright_feat": luminance_feature,
            "last_feat_map": out["structural_feature"],
            "fused_feat_map": out["structural_feature"],
            "retrieved_structural_feature": out["retrieved_structural_feature"],
            "enhanced_depth": out["enhanced_depth"],
        }
        return out["structural_map_logits"], aux

    @torch.no_grad()
    def write_codebook_from_aux(self, curve_idx: torch.LongTensor, feat_map: torch.Tensor):
        self.structure_codebook.ema_update(curve_idx, feat_map)

    def save_state(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        self.structure_codebook.save_state(os.path.join(save_dir, "structure_codebook.pt"))
        torch.save(self.depth_encoder.state_dict(), os.path.join(save_dir, "encoder_weights.pt"))
        print(f"[Stage2] saved SRL into {save_dir}")

    def load_state(self, load_dir: str, map_location="cpu"):
        codebook_path = os.path.join(load_dir, "structure_codebook.pt")
        encoder_path = os.path.join(load_dir, "encoder_weights.pt")
        if os.path.exists(codebook_path):
            self.structure_codebook.load_state(codebook_path, map_location=map_location)
        if os.path.exists(encoder_path):
            self.depth_encoder.load_state_dict(torch.load(encoder_path, map_location=map_location), strict=False)
        print(f"[Stage2] loaded from {load_dir}")


def training_step_stage2(model: Stage2Model, batch, optimizer, criterion_edge=None):
    model.train()
    low = batch.get("low", batch.get("dark")).to(model.device)
    depth = batch["depth"].to(model.device)
    reference = batch.get("normal", batch.get("image", low)).to(model.device)

    pred, aux = model(low, depth)
    target = compute_canny_edges(reference).to(pred.dtype)
    loss = F.binary_cross_entropy_with_logits(pred, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    model.write_codebook_from_aux(aux["curve_idx"], aux["fused_feat_map"])

    return {"loss": float(loss.detach().cpu()), "edges": target.detach().cpu()}
