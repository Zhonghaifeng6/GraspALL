from typing import Dict, Optional, Tuple, Union
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_luminance(rgb: torch.Tensor) -> torch.Tensor:
    """RGB [B,3,H,W] in [0,1] -> luminance [B,H,W] using Rec.601."""
    if rgb.dim() != 4 or rgb.size(1) != 3:
        raise ValueError(f"Expected RGB tensor [B,3,H,W], got {tuple(rgb.shape)}")
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    return (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)


def compute_histogram_luminance(rgb: torch.Tensor, num_bins: int = 256) -> torch.Tensor:
    """
    Compute normalized luminance histograms.

    Args:
        rgb: [B,3,H,W], values expected in [0,1].
        num_bins: number of histogram bins R.

    Returns:
        hist: [B,R], each row sums to 1.

    The histogram is used as the luminance pattern matched by the learnable PLC.
    It is not a substitute for the PLC parameters.
    """
    y = rgb_to_luminance(rgb).detach()
    hists = []
    for sample in y:
        hist = torch.histc(sample.float(), bins=num_bins, min=0.0, max=1.0)
        hist = hist / hist.sum().clamp_min(1.0)
        hists.append(hist)
    return torch.stack(hists, dim=0).to(device=rgb.device, dtype=rgb.dtype)


class ParametricLuminanceCurve(nn.Module):
    """
    Learnable Parametric Luminance Curve (PLC).

    N curves are represented by learnable logits over R luminance bins. During
    training, a differentiable soft assignment is used:
        w_n = softmax(-distance(H, C_n) / temperature).

    ASSUMPTION: temperature defaults to 0.07, matching the requested practical
    range while keeping assignments reasonably sharp.
    """

    def __init__(self, num_curves: int = 12, num_nodes: int = 256, temperature: float = 0.07):
        super().__init__()
        self.num_curves = int(num_curves)
        self.num_nodes = int(num_nodes)
        self.resolution = self.num_nodes
        self.temperature = float(temperature)

        x = torch.linspace(0.0, 1.0, self.num_nodes)
        centers = torch.linspace(0.04, 0.96, self.num_curves)
        sigma = 0.10
        init = []
        for c in centers:
            curve = torch.exp(-0.5 * ((x - c) / sigma) ** 2) + 1e-4
            init.append(curve.log())
        self.curve_params = nn.Parameter(torch.stack(init, dim=0))
        self.register_buffer("num_observed", torch.zeros((), dtype=torch.long))

    @property
    def raw_curves(self) -> nn.Parameter:
        """Backward-compatible alias used by earlier checkpoints/scripts."""
        return self.curve_params

    def curves(self) -> torch.Tensor:
        """Return normalized learnable curve distributions [N,R]."""
        return F.softmax(self.curve_params, dim=-1)

    @torch.no_grad()
    def _set_curve_from_distribution(self, curve_idx: int, curve: torch.Tensor):
        curve = curve.to(device=self.curve_params.device, dtype=self.curve_params.dtype)
        curve = curve.clamp_min(1e-8)
        curve = curve / curve.sum().clamp_min(1e-8)
        self.curve_params.data[curve_idx].copy_(curve.log())

    @torch.no_grad()
    def match_and_update(self, hist: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Online PLC update used only by Stage-1 training.

        For the first N observed images, image k updates PLC curve k directly:
            C_k <- (C_k + hist) / 2.
        After all N curves have been initialized this way, each new histogram is
        matched to the nearest PLC curve by L1 distance and then updates that
        matched curve with the same running average rule.
        """
        if hist.dim() != 2 or hist.size(1) != self.num_nodes:
            raise ValueError(f"Expected hist [B,{self.num_nodes}], got {tuple(hist.shape)}")
        hist = hist.to(device=self.curve_params.device, dtype=self.curve_params.dtype)
        hist = hist / hist.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        curve_ids = []
        matched_before = []
        distance_rows = []

        for sample_hist in hist:
            curves_before = self.curves()
            if int(self.num_observed.item()) < self.num_curves:
                curve_idx = int(self.num_observed.item())
            else:
                dist = torch.cdist(sample_hist.unsqueeze(0).float(), curves_before.float(), p=1).squeeze(0)
                curve_idx = int(dist.argmin().item())

            dist_before = torch.cdist(sample_hist.unsqueeze(0).float(), curves_before.float(), p=1).squeeze(0)
            old_curve = curves_before[curve_idx]
            new_curve = (old_curve + sample_hist) * 0.5
            self._set_curve_from_distribution(curve_idx, new_curve)

            curve_ids.append(curve_idx)
            matched_before.append(old_curve.detach())
            distance_rows.append(dist_before.detach())
            self.num_observed.add_(1)

        curve_idx_tensor = torch.tensor(curve_ids, device=hist.device, dtype=torch.long)
        distance = torch.stack(distance_rows, dim=0).to(hist.dtype)
        curves_after = self.curves()
        curve_logits = -distance / max(self.temperature, 1e-6)
        curve_weights = F.softmax(curve_logits, dim=-1)

        return {
            "curve_logits": curve_logits,
            "curve_weights": curve_weights,
            "hard_curve_id": curve_idx_tensor,
            "matched_curve": torch.stack(matched_before, dim=0).to(hist.dtype),
            "curves": curves_after,
            "distance": distance,
        }

    def forward(self, hist: Optional[torch.Tensor] = None) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        curves = self.curves()
        if hist is None:
            return curves

        if hist.dim() != 2 or hist.size(1) != self.num_nodes:
            raise ValueError(f"Expected hist [B,{self.num_nodes}], got {tuple(hist.shape)}")
        hist = hist / hist.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # [B,N], L1 distance is robust for sparse luminance histograms.
        distance = torch.cdist(hist.float(), curves.float(), p=1).to(hist.dtype)
        curve_logits = -distance / max(self.temperature, 1e-6)
        curve_weights = F.softmax(curve_logits, dim=-1)
        hard_curve_id = curve_weights.argmax(dim=-1)
        matched_curve = curve_weights @ curves.to(hist.dtype)

        return {
            "curve_logits": curve_logits,
            "curve_weights": curve_weights,
            "hard_curve_id": hard_curve_id,
            "matched_curve": matched_curve,
            "curves": curves,
            "distance": distance,
        }

    def load_state_dict(self, state_dict, strict: bool = True):
        if "raw_curves" in state_dict and "curve_params" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["curve_params"] = state_dict.pop("raw_curves")
        return super().load_state_dict(state_dict, strict=strict)


class BrightnessCurveBank(ParametricLuminanceCurve):
    """Compatibility name for earlier GraspALL code."""

    def __init__(
        self,
        num_curves: int = 12,
        resolution: int = 256,
        max_scale: float = 2.0,
        curve_scale_init: float = 0.5,
        temperature: float = 0.07,
    ):
        super().__init__(num_curves=num_curves, num_nodes=resolution, temperature=temperature)
        self.max_scale = float(max_scale)
        self.curve_scale_init = float(curve_scale_init)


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
    def __init__(self, in_channels: int = 3, base_ch: int = 32, levels: int = 4):
        super().__init__()
        self.levels = int(levels)
        chs = [base_ch * (2 ** i) for i in range(self.levels)]
        self.stages = nn.ModuleList()
        last = in_channels
        for c in chs:
            self.stages.append(ConvBlock(last, c))
            last = c
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        features = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            if i != self.levels - 1:
                x = self.pool(x)
        return features


class UNetDecoder(nn.Module):
    def __init__(self, out_channels: int = 3, base_ch: int = 32, levels: int = 4):
        super().__init__()
        chs = [base_ch * (2 ** i) for i in range(levels)]
        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in reversed(range(levels - 1)):
            self.upconvs.append(nn.ConvTranspose2d(chs[i + 1], chs[i], kernel_size=2, stride=2))
            self.dec_blocks.append(ConvBlock(chs[i + 1], chs[i]))
        self.final_conv = nn.Conv2d(chs[0], out_channels, kernel_size=1)

    def forward(self, features) -> torch.Tensor:
        x = features[-1]
        for idx, (up, dec) in enumerate(zip(self.upconvs, self.dec_blocks)):
            x = up(x)
            enc_feat = features[-2 - idx]
            if x.shape[-2:] != enc_feat.shape[-2:]:
                x = F.interpolate(x, size=enc_feat.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([enc_feat, x], dim=1))
        return self.final_conv(x)


class UNetFull(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_ch: int = 32, levels: int = 4):
        super().__init__()
        self.encoder = UNetEncoder(in_channels, base_ch, levels)
        self.decoder = UNetDecoder(out_channels, base_ch, levels)

    def forward(self, x: torch.Tensor):
        feats = self.encoder(x)
        return self.decoder(feats), feats


class ResponseLibrary(nn.Module):
    """
    EMA response library used by LRL/SRL.

    Stores full feature maps [N,C,h,w] by default. The storage is lazily
    initialized from the first feature tensor if feature_shape is not provided.
    """

    def __init__(
        self,
        num_slots: int = 12,
        feature_shape: Optional[Tuple[int, int, int]] = None,
        alpha: float = 0.05,
    ):
        super().__init__()
        self.num_slots = int(num_slots)
        self.alpha = float(alpha)
        if feature_shape is None:
            self.feature_shape = None
            self.register_buffer("prototypes", torch.empty(self.num_slots, 0))
        else:
            self.feature_shape = tuple(int(v) for v in feature_shape)
            self.register_buffer("prototypes", torch.zeros(self.num_slots, *self.feature_shape))
        self.register_buffer("slot_counts", torch.zeros(self.num_slots))

    @property
    def initialized(self) -> bool:
        return self.prototypes.dim() == 4 and self.prototypes.numel() > 0

    def _ensure_initialized(self, features: torch.Tensor):
        if features.dim() != 4:
            raise ValueError(f"ResponseLibrary expects feature maps [B,C,h,w], got {tuple(features.shape)}")
        if self.initialized:
            if tuple(self.prototypes.shape[1:]) == tuple(features.shape[1:]):
                return
            if self.prototypes.shape[1] == features.shape[1]:
                self.prototypes = F.interpolate(
                    self.prototypes.to(device=features.device, dtype=features.dtype),
                    size=features.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                self.feature_shape = tuple(features.shape[1:])
                self.slot_counts = self.slot_counts.to(device=features.device, dtype=features.dtype)
                return
            self.prototypes = torch.empty(self.num_slots, 0, device=features.device, dtype=features.dtype)
        shape = tuple(features.shape[1:])
        self.feature_shape = shape
        self.prototypes = torch.zeros(
            self.num_slots, *shape, device=features.device, dtype=features.dtype
        )
        self.slot_counts = torch.zeros(self.num_slots, device=features.device, dtype=features.dtype)

    def retrieve(self, weights_or_ids: torch.Tensor) -> torch.Tensor:
        if not self.initialized:
            raise RuntimeError("ResponseLibrary must be initialized before retrieve().")
        if weights_or_ids.dim() == 1:
            return self.prototypes[weights_or_ids.to(self.prototypes.device).long()]
        weights = weights_or_ids.to(device=self.prototypes.device, dtype=self.prototypes.dtype)
        view_shape = (weights.size(0), self.num_slots) + (1,) * (self.prototypes.dim() - 1)
        return (weights.view(view_shape) * self.prototypes.unsqueeze(0)).sum(dim=1)

    @torch.no_grad()
    def update_ema(self, features: torch.Tensor, weights_or_ids: torch.Tensor):
        self._ensure_initialized(features)
        features = features.detach().to(device=self.prototypes.device, dtype=self.prototypes.dtype)

        if weights_or_ids.dim() == 1:
            weights = F.one_hot(
                weights_or_ids.to(self.prototypes.device).long(),
                num_classes=self.num_slots,
            ).to(self.prototypes.dtype)
        else:
            weights = weights_or_ids.detach().to(device=self.prototypes.device, dtype=self.prototypes.dtype)

        denom = weights.sum(dim=0).clamp_min(1e-6)
        for slot in range(self.num_slots):
            if denom[slot] <= 1e-6:
                continue
            slot_mean = (features * weights[:, slot].view(-1, 1, 1, 1)).sum(dim=0) / denom[slot]
            self.prototypes[slot].mul_(1.0 - self.alpha).add_(slot_mean, alpha=self.alpha)
            self.slot_counts[slot] += denom[slot]

    def save_state(self, path: str):
        torch.save(
            {
                "prototypes": self.prototypes.detach().cpu(),
                "slot_counts": self.slot_counts.detach().cpu(),
                "alpha": self.alpha,
            },
            path,
        )

    def load_state(self, path: str, map_location="cpu"):
        state = torch.load(path, map_location=map_location)
        prototypes = state["prototypes"]
        device = self.prototypes.device if isinstance(self.prototypes, torch.Tensor) else torch.device(map_location)
        self.prototypes = prototypes.to(device)
        self.feature_shape = tuple(self.prototypes.shape[1:]) if self.prototypes.dim() == 4 else None
        counts = state.get("slot_counts", torch.zeros(self.num_slots))
        self.slot_counts = counts.to(device=self.prototypes.device, dtype=self.prototypes.dtype)
        self.alpha = float(state.get("alpha", self.alpha))


class FeatureMapCodebook(ResponseLibrary):
    """Backward-compatible wrapper around ResponseLibrary."""

    def __init__(self, num_slots: int = 12, feat_shape: Tuple[int, int, int] = (512, 48, 48), momentum: float = 0.99):
        super().__init__(num_slots=num_slots, feature_shape=feat_shape, alpha=1.0 - float(momentum))
        self.momentum = float(momentum)

    def read(self, slot_idx: torch.LongTensor) -> torch.Tensor:
        return self.retrieve(slot_idx)

    @torch.no_grad()
    def ema_update(self, slot_idx: torch.LongTensor, feat_map: torch.Tensor):
        self.update_ema(feat_map, slot_idx)

    def codebook_loss(self, feat_map: torch.Tensor, slot_idx: torch.LongTensor) -> torch.Tensor:
        proto = self.read(slot_idx)
        if proto.shape[-2:] != feat_map.shape[-2:]:
            proto = F.interpolate(proto, size=feat_map.shape[-2:], mode="bilinear", align_corners=False)
        return F.mse_loss(feat_map, proto.to(feat_map.dtype))


class LuminanceFeatureModel(nn.Module):
    """GraspALL A module: Luminance Feature Modeling."""

    def __init__(
        self,
        num_curves: int = 12,
        num_nodes: int = 256,
        temperature: float = 0.07,
        feature_dim: int = 64,
        encoder_levels: int = 4,
        library_alpha: float = 0.05,
        device: Union[str, torch.device] = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.plc = ParametricLuminanceCurve(num_curves, num_nodes, temperature)
        self.encoder = UNetEncoder(3, feature_dim, encoder_levels)
        self.decoder = UNetDecoder(3, feature_dim, encoder_levels)
        self.luminance_response_library = ResponseLibrary(num_curves, alpha=library_alpha)

    def forward(self, rgb_seq: torch.Tensor) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Args:
            rgb_seq: [B,T,3,H,W], a sequence of same-scene illumination variants.

        Returns a dict containing F_en [B*T,C,h,w], soft PLC weights [B*T,N],
        hard curve ids [B*T], reconstruction [B*T,3,H,W], and losses.
        """
        if rgb_seq.dim() != 5:
            raise ValueError(f"LuminanceFeatureModel expects [B,T,3,H,W], got {tuple(rgb_seq.shape)}")
        b, t, c, h, w = rgb_seq.shape
        flat = rgb_seq.reshape(b * t, c, h, w)

        means = rgb_to_luminance(rgb_seq.reshape(b * t, c, h, w)).view(b, t, -1).mean(dim=-1)
        ref_idx = means.argmax(dim=1)
        i_max = rgb_seq[torch.arange(b, device=rgb_seq.device), ref_idx]  # [B,3,H,W]
        target = i_max[:, None].expand(-1, t, -1, -1, -1).reshape(b * t, c, h, w)

        hist = compute_histogram_luminance(flat, self.plc.num_nodes)
        plc_out = self.plc(hist)
        feats = self.encoder(flat)
        f_en = feats[-1]
        reconstructed = torch.sigmoid(self.decoder(feats))

        self.luminance_response_library._ensure_initialized(f_en)
        retrieved = self.luminance_response_library.retrieve(plc_out["curve_weights"])
        luminance_recon = F.l1_loss(reconstructed, target)
        spectral_consistency = F.l1_loss(f_en, retrieved.detach())

        if self.training:
            self.luminance_response_library.update_ema(f_en, plc_out["curve_weights"])

        return {
            "features": f_en,
            "curve_weights": plc_out["curve_weights"],
            "curve_ids": plc_out["hard_curve_id"],
            "matched_curve": plc_out["matched_curve"],
            "retrieved_luminance_feature": retrieved,
            "reconstructed": reconstructed,
            "reference": target,
            "losses": {
                "luminance_recon": luminance_recon,
                "spectral_consistency": spectral_consistency,
            },
        }


class Stage1Model(LuminanceFeatureModel):
    """
    Backward-compatible Stage-1 entry.

    For 5D input it behaves as LuminanceFeatureModel. For 4D input it returns
    the legacy tuple: reconstructed image and an aux dict.
    """

    def __init__(
        self,
        num_curves=12,
        curve_resolution=256,
        curve_max_scale=2.0,
        codebook_slots=12,
        encoder_base_ch=32,
        encoder_levels=4,
        ema_momentum=0.99,
        temperature=0.07,
        device="cpu",
    ):
        super().__init__(
            num_curves=num_curves,
            num_nodes=curve_resolution,
            temperature=temperature,
            feature_dim=encoder_base_ch,
            encoder_levels=encoder_levels,
            library_alpha=1.0 - float(ema_momentum),
            device=device,
        )
        self.curve_bank = self.plc
        last_ch = encoder_base_ch * (2 ** (encoder_levels - 1))
        self.codebook = FeatureMapCodebook(
            num_slots=codebook_slots,
            feat_shape=(last_ch, 384 // (2 ** (encoder_levels - 1)), 384 // (2 ** (encoder_levels - 1))),
            momentum=ema_momentum,
        )
        self.luminance_response_library = self.codebook

    def forward(self, low_imgs: torch.Tensor):
        if low_imgs.dim() == 5:
            return super().forward(low_imgs)
        if low_imgs.dim() != 4:
            raise ValueError(f"Stage1Model expects [B,3,H,W] or [B,T,3,H,W], got {tuple(low_imgs.shape)}")

        hist = compute_histogram_luminance(low_imgs, self.plc.num_nodes)
        if self.training:
            plc_out = self.plc.match_and_update(hist)
        else:
            plc_out = self.plc(hist)
        feats = self.encoder(low_imgs)
        last_feat = feats[-1]
        reconstructed = torch.sigmoid(self.decoder(feats))

        self.codebook._ensure_initialized(last_feat)

        retrieved = self.codebook.retrieve(plc_out["curve_weights"])
        if self.training:
            self.codebook.update_ema(last_feat, plc_out["curve_weights"])

        aux = {
            "curve_idx": plc_out["hard_curve_id"],
            "curve_weights": plc_out["curve_weights"],
            "matched_curve": plc_out["matched_curve"],
            "last_feat_map": last_feat,
            "retrieved_luminance_feature": retrieved,
        }
        return reconstructed, aux

    @torch.no_grad()
    def write_codebook_from_aux(self, curve_idx: torch.LongTensor, feat_map: torch.Tensor):
        self.codebook.ema_update(curve_idx, feat_map)

    def save_state(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(
            {
                "curve_params": self.plc.curve_params.detach().cpu(),
                "raw_curves": self.plc.curve_params.detach().cpu(),
                "num_observed": self.plc.num_observed.detach().cpu(),
            },
            os.path.join(save_dir, "brightness_curves.pt"),
        )
        self.codebook.save_state(os.path.join(save_dir, "brightness_codebook.pt"))
        torch.save(self.encoder.state_dict(), os.path.join(save_dir, "encoder_weights.pt"))
        print(f"[Stage1] saved PLC and LRL into {save_dir}")

    def load_state(self, load_dir: str, map_location="cpu"):
        curve_path = os.path.join(load_dir, "brightness_curves.pt")
        codebook_path = os.path.join(load_dir, "brightness_codebook.pt")
        encoder_path = os.path.join(load_dir, "encoder_weights.pt")
        if os.path.exists(curve_path):
            state = torch.load(curve_path, map_location=map_location)
            curves = state.get("curve_params", state.get("raw_curves"))
            if curves is not None:
                self.plc.curve_params.data.copy_(curves.to(self.plc.curve_params.device))
            if "num_observed" in state:
                self.plc.num_observed.copy_(state["num_observed"].to(self.plc.num_observed.device))
        if os.path.exists(codebook_path):
            self.codebook.load_state(codebook_path, map_location=map_location)
        if os.path.exists(encoder_path):
            self.encoder.load_state_dict(torch.load(encoder_path, map_location=map_location), strict=False)
        print(f"[Stage1] loaded from {load_dir}")


def training_step_stage1(model: Stage1Model, batch, optimizer, criterion_l1):
    model.train()
    low = batch.get("low", batch.get("dark")).to(model.device)
    normal = batch.get("normal", batch.get("image"))
    if normal is not None:
        normal = normal.to(model.device)

    reconstructed, aux = model(low)
    target = normal if normal is not None else low
    loss_recon = criterion_l1(reconstructed, target)
    loss_sc = F.l1_loss(aux["last_feat_map"], aux["retrieved_luminance_feature"].detach())
    loss = loss_recon + 0.1 * loss_sc

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    model.write_codebook_from_aux(aux["curve_idx"], aux["last_feat_map"])

    return {"loss": float(loss.detach().cpu()), "enhanced": reconstructed.detach().cpu()}
