from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence

import torch


def _depth_2d(depth: torch.Tensor) -> torch.Tensor:
    if depth.dim() == 3:
        depth = depth.squeeze(0)
    if depth.dim() != 2:
        raise ValueError(f"Expected [H,W] or [1,H,W], got {tuple(depth.shape)}")
    return depth


def _component_masks(binary: torch.Tensor) -> List[torch.Tensor]:
    h, w = binary.shape
    seen = torch.zeros_like(binary, dtype=torch.bool)
    components = []
    for y0 in range(h):
        for x0 in range(w):
            if not bool(binary[y0, x0]) or bool(seen[y0, x0]):
                continue
            queue = deque([(y0, x0)])
            coords = []
            seen[y0, x0] = True
            while queue:
                y, x = queue.popleft()
                coords.append((y, x))
                for ny in (y - 1, y, y + 1):
                    for nx in (x - 1, x, x + 1):
                        if ny == y and nx == x:
                            continue
                        if 0 <= ny < h and 0 <= nx < w and bool(binary[ny, nx]) and not bool(seen[ny, nx]):
                            seen[ny, nx] = True
                            queue.append((ny, nx))
            mask = torch.zeros_like(binary, dtype=torch.bool)
            ys = torch.tensor([p[0] for p in coords], device=binary.device)
            xs = torch.tensor([p[1] for p in coords], device=binary.device)
            mask[ys, xs] = True
            components.append(mask)
    return components


def _region_grasp(region: torch.Tensor, depth: torch.Tensor, class_id: int, class_names: Optional[Sequence[str]], top_k: int) -> Dict:
    ys, xs = torch.where(region)
    x_min, x_max = xs.min().float(), xs.max().float()
    y_min, y_max = ys.min().float(), ys.max().float()
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0

    values = depth[ys, xs]
    finite = torch.isfinite(values)
    if finite.any():
        ys, xs, values = ys[finite], xs[finite], values[finite]
    k = min(max(1, int(top_k)), ys.numel())
    _, order = torch.topk(values, k=k, largest=False)
    cand_y, cand_x = ys[order].float(), xs[order].float()
    distance = (cand_x - center_x).square() + (cand_y - center_y).square()
    best = distance.argmin()
    x, y = int(cand_x[best].item()), int(cand_y[best].item())
    class_name = class_names[class_id] if class_names and class_id < len(class_names) else str(class_id)
    return {
        "class_id": int(class_id),
        "class_name": class_name,
        "point_xy": (x, y),
        "depth": float(depth[y, x].item()),
        "area": int(region.sum().item()),
        "center_xy": (float(center_x.item()), float(center_y.item())),
    }


def depth_optimal_grasp(
    mask: torch.Tensor,
    depth: torch.Tensor,
    class_names: Optional[Sequence[str]] = None,
    top_k: int = 100,
    max_objects: int = 1,
    min_area: int = 1,
) -> List[Dict]:
    """Implements the mask-area and depth-optimal search strategy from Fig. 4."""
    if mask.dim() != 2:
        raise ValueError(f"Expected mask [H,W], got {tuple(mask.shape)}")
    depth = _depth_2d(depth).to(mask.device)
    regions = []
    for cls in torch.unique(mask):
        class_id = int(cls.item())
        if class_id == 0:
            continue
        for component in _component_masks(mask == class_id):
            area = int(component.sum().item())
            if area < int(min_area):
                continue
            regions.append((area, class_id, component))
    regions.sort(key=lambda item: item[0], reverse=True)
    return [_region_grasp(region, depth, class_id, class_names, top_k) for _, class_id, region in regions[:max_objects]]
