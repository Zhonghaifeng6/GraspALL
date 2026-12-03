from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if target.dim() == 4 and target.size(1) == 1:
        target = target.squeeze(1)
    probs = F.softmax(logits, dim=1)
    target_one_hot = F.one_hot(target.long(), num_classes=logits.size(1)).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * target_one_hot).sum(dims)
    cardinality = probs.sum(dims) + target_one_hot.sum(dims)
    return 1.0 - ((2.0 * intersection + eps) / (cardinality + eps)).mean()


@torch.no_grad()
def mean_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 0) -> float:
    pred = logits.argmax(dim=1)
    if target.dim() == 4 and target.size(1) == 1:
        target = target.squeeze(1)
    ious = []
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_mask = pred == cls
        target_mask = target == cls
        union = torch.logical_or(pred_mask, target_mask).sum()
        if union == 0:
            continue
        intersection = torch.logical_and(pred_mask, target_mask).sum()
        ious.append((intersection.float() / union.float()).item())
    return float(sum(ious) / max(1, len(ious)))


def _clean_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


class SegmentationMetricMeter:
    """Dataset-level segmentation metrics from one accumulated confusion matrix."""

    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.confusion = torch.zeros(self.num_classes, self.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(dim=1)
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)
        pred = pred.detach().cpu().long().reshape(-1)
        target = target.detach().cpu().long().reshape(-1)
        valid = (target >= 0) & (target < self.num_classes)
        target = target[valid]
        pred = pred[valid]
        encoded = target * self.num_classes + pred.clamp(0, self.num_classes - 1)
        hist = torch.bincount(encoded, minlength=self.num_classes ** 2)
        self.confusion += hist.reshape(self.num_classes, self.num_classes).to(self.confusion.dtype)

    def compute(self, class_names) -> dict[str, float]:
        names = [_clean_name(str(name)) for name in class_names]
        tp = torch.diag(self.confusion)
        target_count = self.confusion.sum(dim=1)
        pred_count = self.confusion.sum(dim=0)
        union = target_count + pred_count - tp
        total = self.confusion.sum().clamp_min(1.0)

        class_pa = _safe_divide(tp, target_count)
        class_iou = _safe_divide(tp, union)
        foreground = torch.arange(self.num_classes) != 0

        metrics: dict[str, float] = {
            "pixel_accuracy": float(tp.sum() / total),
            "foreground_pixel_accuracy": _mean_or_zero(_safe_divide(tp[foreground].sum(), target_count[foreground].sum())),
            "mean_pixel_accuracy_no_background": _nanmean(class_pa[foreground]),
            "overall_miou": _nanmean(class_iou),
            "foreground_miou": _nanmean(class_iou[foreground]),
        }
        # Backward-compatible alias for existing logs and best-checkpoint selection.
        metrics["miou"] = metrics["foreground_miou"]

        for idx, name in enumerate(names):
            metrics[f"pa_{name}"] = _nan_to_zero(class_pa[idx])
            metrics[f"iou_{name}"] = _nan_to_zero(class_iou[idx])
        return metrics


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    out = numerator.to(torch.float64) / denominator.to(torch.float64).clamp_min(1.0)
    out = torch.where(denominator > 0, out, torch.full_like(out, float("nan")))
    return out


def _nanmean(values: torch.Tensor) -> float:
    valid = torch.isfinite(values)
    if not bool(valid.any()):
        return 0.0
    return float(values[valid].mean())


def _nan_to_zero(value: torch.Tensor) -> float:
    if not bool(torch.isfinite(value)):
        return 0.0
    return float(value)


def _mean_or_zero(value: torch.Tensor) -> float:
    if not bool(torch.isfinite(value)):
        return 0.0
    return float(value)
