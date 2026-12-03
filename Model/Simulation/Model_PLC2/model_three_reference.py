from typing import Dict, List, Optional, Tuple, Union
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_one import FeatureMapCodebook, ResponseLibrary, UNetDecoder, UNetEncoder, compute_histogram_luminance
from utils.grasp_point import generate_grasp_point, generate_grasp_points_iterative


class RetinexDecomposer(nn.Module):
    """
    Lightweight trainable Retinex-like decomposer.

    ASSUMPTION: This is a lightweight replacement for the Retinex network cited
    in the paper. It predicts an illumination-related RGB map I_L and a
    structural single-channel map I_S while keeping the path differentiable.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(3, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.illum_head = nn.Conv2d(base_ch, 3, 3, padding=1)
        self.struct_head = nn.Conv2d(base_ch + 3, 1, 3, padding=1)

    def forward(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(rgb)
        i_l = torch.sigmoid(self.illum_head(feat)).clamp_min(1e-4)
        residual = rgb / i_l
        i_s = torch.sigmoid(self.struct_head(torch.cat([feat, residual], dim=1)))
        return i_l, i_s


class ResponseAttention(nn.Module):
    """
    Response-library attention.

    Q is projected from the current feature, K/V from the retrieved memory.
    ASSUMPTION: residual addition improves stability for small training sets.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Conv2d(dim, dim, 1)
        self.k_proj = nn.Conv2d(dim, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)

    def forward(self, query_feature: torch.Tensor, memory_feature: torch.Tensor):
        if memory_feature.shape[-2:] != query_feature.shape[-2:]:
            memory_feature = F.interpolate(memory_feature, size=query_feature.shape[-2:], mode="bilinear", align_corners=False)
        q = self.q_proj(query_feature)
        k = self.k_proj(memory_feature)
        v = self.v_proj(memory_feature)
        logits = (q * k).sum(dim=1, keepdim=True) / math.sqrt(q.size(1))
        score = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        return query_feature + v * score, score


class SemanticGraspModel(nn.Module):
    """GraspALL C module: semantic mask and category-specific grasp prediction."""

    def __init__(
        self,
        plc: nn.Module,
        luminance_response_library: ResponseLibrary,
        structural_response_library: ResponseLibrary,
        num_classes: int,
        feature_dim: int = 64,
        encoder_levels: int = 4,
        class_names: Optional[List[str]] = None,
        device: Union[str, torch.device] = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.plc = plc
        self.luminance_response_library = luminance_response_library
        self.structural_response_library = structural_response_library
        self.num_classes = int(num_classes)
        self.class_names = class_names or [str(i) for i in range(num_classes)]

        self.retinex = RetinexDecomposer(base_ch=32)
        self.luminance_encoder = UNetEncoder(3, feature_dim, encoder_levels)
        self.structure_encoder = UNetEncoder(1, feature_dim, encoder_levels)
        last_ch = feature_dim * (2 ** (encoder_levels - 1))
        self.luminance_attention = ResponseAttention(last_ch)
        self.structure_attention = ResponseAttention(last_ch)
        self.fusion = nn.Sequential(
            nn.Conv2d(last_ch * 2, last_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(last_ch),
            nn.ReLU(inplace=True),
        )
        self.decoder = UNetDecoder(num_classes, feature_dim, encoder_levels)

    def _match_plc(self, rgb: torch.Tensor):
        hist = compute_histogram_luminance(rgb, self.plc.num_nodes)
        return self.plc(hist)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, gt_mask: Optional[torch.Tensor] = None) -> Dict:
        plc_out = self._match_plc(rgb)
        weights = plc_out["curve_weights"]
        m_l = self.luminance_response_library.retrieve(weights)
        m_s = self.structural_response_library.retrieve(weights)

        i_l, i_s = self.retinex(rgb)
        feats_l = self.luminance_encoder(i_l)
        feats_s = self.structure_encoder(i_s)
        f_l = feats_l[-1]
        f_s = feats_s[-1]
        f_l_en, score_l = self.luminance_attention(f_l, m_l)
        f_s_en, score_s = self.structure_attention(f_s, m_s)
        fused = self.fusion(torch.cat([f_s_en, f_l_en], dim=1))
        mask_logits = self.decoder([*feats_l[:-1], fused])
        mask_pred = mask_logits.argmax(dim=1)

        losses = {}
        if gt_mask is not None:
            if gt_mask.dim() == 4 and gt_mask.size(1) == 1:
                gt_mask = gt_mask.squeeze(1)
            if gt_mask.shape[-2:] != mask_logits.shape[-2:]:
                gt_mask = F.interpolate(gt_mask.unsqueeze(1).float(), size=mask_logits.shape[-2:], mode="nearest").squeeze(1).long()
            losses["seg_ce"] = F.cross_entropy(mask_logits, gt_mask.long())

        return {
            "mask_logits": mask_logits,
            "mask_pred": mask_pred,
            "curve_weights": weights,
            "curve_ids": plc_out["hard_curve_id"],
            "retrieved_luminance_feature": m_l,
            "retrieved_structural_feature": m_s,
            "I_L": i_l,
            "I_S": i_s,
            "attention_scores": {"luminance": score_l, "structure": score_s},
            "losses": losses,
        }

    @torch.no_grad()
    def inference(self, rgb: torch.Tensor, depth: torch.Tensor, top_k: int = 100):
        out = self.forward(rgb, depth)
        results = []
        for i in range(rgb.size(0)):
            results.append(
                generate_grasp_point(
                    out["mask_pred"][i].detach().cpu(),
                    depth[i].detach().cpu(),
                    self.class_names,
                    top_k=top_k,
                )
            )
        out["grasp_results"] = results
        return out


class Stage3Model(nn.Module):
    """Backward-compatible Stage-3 wrapper around SemanticGraspModel."""

    def __init__(
        self,
        pretrained_stage1: dict,
        pretrained_stage2: dict,
        encoder_base_ch=64,
        encoder_levels=4,
        num_classes=5,
        class_names: Optional[List[str]] = None,
        device="cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.curve_bank = pretrained_stage1["curve_bank"]
        self.brightness_codebook = pretrained_stage1["brightness_codebook"]
        self.structure_codebook = pretrained_stage2["structure_codebook"]
        for p in self.curve_bank.parameters():
            p.requires_grad = False
        self.model = SemanticGraspModel(
            plc=self.curve_bank,
            luminance_response_library=self.brightness_codebook,
            structural_response_library=self.structure_codebook,
            num_classes=num_classes,
            feature_dim=encoder_base_ch,
            encoder_levels=encoder_levels,
            class_names=class_names,
            device=device,
        )
        self.retinex = self.model.retinex

    def match_curve_idx(self, Y: torch.Tensor) -> torch.LongTensor:
        bins = self.curve_bank.num_nodes
        hist = []
        for sample in Y.detach():
            h = torch.histc(sample.float(), bins=bins, min=0.0, max=1.0)
            hist.append(h / h.sum().clamp_min(1.0))
        return self.curve_bank(torch.stack(hist, 0).to(Y.device, Y.dtype))["hard_curve_id"]

    def forward(self, low_img: torch.Tensor, depth: Optional[torch.Tensor] = None):
        if depth is None:
            depth = torch.zeros(low_img.size(0), 1, low_img.size(2), low_img.size(3), device=low_img.device, dtype=low_img.dtype)
        out = self.model(low_img, depth)
        return out["mask_logits"], out["I_L"], out["I_S"]

    @torch.no_grad()
    def inference(self, rgb: torch.Tensor, depth: torch.Tensor, top_k: int = 100):
        return self.model.inference(rgb, depth, top_k=top_k)

    def save_state(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_dir, "stage3_model_weights.pt"))
        print(f"[Stage3] saved model weights to {save_dir}")

    def load_state(self, load_dir: str, map_location="cpu"):
        path = os.path.join(load_dir, "stage3_model_weights.pt")
        if os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location=map_location), strict=False)
            print(f"[Stage3] loaded weights from {path}")
        else:
            print(f"[Stage3] no weights found in {path}")


def training_step_stage3(model: Stage3Model, batch, optimizer, criterion_seg=None):
    model.train()
    low = batch.get("low", batch.get("dark")).to(model.device)
    depth = batch["depth"].to(model.device)
    gt = batch.get("gt", batch.get("mask")).to(model.device)
    if gt.dim() == 4 and gt.size(1) == 1:
        gt = gt.squeeze(1)

    out = model.model(low, depth, gt_mask=gt.long())
    loss = out["losses"]["seg_ce"]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return {"loss": float(loss.detach().cpu())}
