from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import GraspALLConfig
from .grasp import depth_optimal_grasp
from .model import GraspALLModel, load_stage1, load_stage2


def _select_device(name: Optional[str]) -> torch.device:
    if name is None:
        name = "cuda"
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def _load_config(checkpoint_dir: Path) -> GraspALLConfig:
    cfg = GraspALLConfig()
    cfg.output_dir = checkpoint_dir
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.exists():
        return cfg

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.data_roots = tuple(Path(item) for item in raw_cfg.get("data_roots", cfg.data_roots))
    cfg.image_size = int(raw_cfg.get("image_size", cfg.image_size))
    cfg.num_classes = int(raw_cfg.get("num_classes", cfg.num_classes))
    cfg.class_names = tuple(raw_cfg.get("class_names", cfg.class_names))
    cfg.num_curves = int(raw_cfg.get("num_curves", cfg.num_curves))
    cfg.curve_nodes = int(raw_cfg.get("curve_nodes", cfg.curve_nodes))
    cfg.plc_temperature = float(raw_cfg.get("plc_temperature", cfg.plc_temperature))
    cfg.base_channels = int(raw_cfg.get("base_channels", cfg.base_channels))
    cfg.encoder_levels = int(raw_cfg.get("encoder_levels", cfg.encoder_levels))
    cfg.library_alpha = float(raw_cfg.get("library_alpha", cfg.library_alpha))
    cfg.illumination_count = int(raw_cfg.get("illumination_count", cfg.illumination_count))
    cfg.max_groups_per_scene = int(raw_cfg.get("max_groups_per_scene", cfg.max_groups_per_scene))
    cfg.train_groups_per_scene = int(raw_cfg.get("train_groups_per_scene", cfg.train_groups_per_scene))
    cfg.eval_groups_per_scene = int(raw_cfg.get("eval_groups_per_scene", cfg.eval_groups_per_scene))
    cfg.test_groups_per_scene = int(raw_cfg.get("test_groups_per_scene", cfg.test_groups_per_scene))
    cfg.device = str(raw_cfg.get("device", cfg.device))
    if "class_aliases" in raw_cfg:
        cfg.class_aliases = dict(raw_cfg["class_aliases"])
    return cfg


def _best_or_plain(stage_dir: Path) -> Path:
    best = stage_dir / "best"
    return best if best.exists() else stage_dir


def _image_to_tensor(rgb: Any, image_size: int) -> torch.Tensor:
    arr = np.asarray(rgb)
    if arr.ndim != 3:
        raise ValueError(f"Expected RGB image [H,W,C], got {arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.shape[2] != 3:
        raise ValueError(f"Expected 3 RGB channels, got {arr.shape[2]}")

    arr = arr.astype(np.float32, copy=False)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)


def _depth_to_tensors(depth: Any, image_size: int) -> Tuple[torch.Tensor, np.ndarray]:
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected depth image [H,W], got {arr.shape}")

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
    valid = torch.isfinite(resized) & (resized > 0)
    if valid.any():
        fill = resized[valid].max() + 1.0
        resized = torch.where(valid, resized, fill)
    return resized, arr


def _scale_point_to_original(point_xy: Tuple[int, int], model_size: int, original_shape: Tuple[int, int]) -> Tuple[int, int]:
    height, width = original_shape
    x, y = point_xy
    x_orig = int(round((float(x) + 0.5) * width / model_size - 0.5))
    y_orig = int(round((float(y) + 0.5) * height / model_size - 0.5))
    x_orig = int(np.clip(x_orig, 0, width - 1))
    y_orig = int(np.clip(y_orig, 0, height - 1))
    return x_orig, y_orig


def _sample_depth(depth: np.ndarray, point_xy: Tuple[int, int], radius: int = 4) -> float:
    x, y = point_xy
    value = float(depth[y, x])
    if np.isfinite(value) and value > 0:
        return value

    y0, y1 = max(0, y - radius), min(depth.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(depth.shape[1], x + radius + 1)
    window = depth[y0:y1, x0:x1]
    valid = window[np.isfinite(window) & (window > 0)]
    if valid.size:
        return float(valid.mean())

    all_valid = depth[np.isfinite(depth) & (depth > 0)]
    if all_valid.size:
        return float(all_valid.mean())
    raise ValueError("Depth image has no valid positive depth values.")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for idx in range(10000):
        candidate = path.with_name(f"{stem}_{idx}{suffix}")
        if not candidate.exists():
            return candidate
    return path


def _visualization_paths(path: Optional[str | Path]) -> Tuple[Optional[Path], Optional[Path]]:
    if path is None:
        return None, None
    path = Path(path)
    if str(path).endswith("/") or path.suffix == "":
        path.mkdir(parents=True, exist_ok=True)
        return _unique_path(path / "plc2_rgb_grasp.png"), _unique_path(path / "plc2_mask.png")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        return _unique_path(path.with_name(f"{path.stem}_rgb_grasp{path.suffix}")), _unique_path(path.with_name(f"{path.stem}_mask{path.suffix}"))


def _rgb_uint8(rgb: Any) -> Optional[np.ndarray]:
    rgb_arr = np.asarray(rgb)
    if rgb_arr.ndim != 3:
        return None
    if rgb_arr.shape[2] > 3:
        rgb_arr = rgb_arr[:, :, :3]
    if rgb_arr.dtype == np.uint8:
        return rgb_arr

    max_value = float(np.nanmax(rgb_arr)) if rgb_arr.size else 1.0
    if max_value <= 1.0:
        return np.clip(rgb_arr * 255.0, 0, 255).astype(np.uint8)
    return np.clip(rgb_arr, 0, 255).astype(np.uint8)


def _resize_mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask.astype(np.int64, copy=False)
    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(mask_t, size=shape, mode="nearest").squeeze().numpy().astype(np.int64)


def _save_rgb_grasp_visualization(rgb: Any, point_xy: Tuple[int, int], class_name: str, path: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    rgb_arr = _rgb_uint8(rgb)
    if rgb_arr is None:
        return

    image = Image.fromarray(rgb_arr.copy())
    draw = ImageDraw.Draw(image)
    x, y = point_xy
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=(255, 255, 0), width=3)
    draw.line((x - 16, y, x + 16, y), fill=(255, 255, 0), width=2)
    draw.line((x, y - 16, x, y + 16), fill=(255, 255, 0), width=2)
    draw.text((12, 12), f"Class: {class_name}", fill=(255, 255, 0))
    image.save(path)


def _save_mask_visualization(mask: np.ndarray, class_names: Tuple[str, ...], shape: Tuple[int, int], path: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    mask = _resize_mask(mask, shape)
    palette = np.array(
        [
            [0, 0, 0],
            [230, 25, 75],
            [60, 180, 75],
            [255, 225, 25],
            [0, 130, 200],
            [245, 130, 48],
            [145, 30, 180],
            [70, 240, 240],
            [240, 50, 230],
        ],
        dtype=np.uint8,
    )
    colored = palette[np.clip(mask, 0, len(palette) - 1)]
    image = Image.fromarray(colored)
    draw = ImageDraw.Draw(image)
    present = [int(v) for v in np.unique(mask) if int(v) > 0]
    y = 8
    for class_id in present[:8]:
        name = class_names[class_id] if class_id < len(class_names) else str(class_id)
        color = tuple(int(v) for v in palette[class_id % len(palette)])
        draw.rectangle((8, y, 20, y + 12), fill=color)
        draw.text((26, y - 1), name, fill=(255, 255, 255))
        y += 16
    image.save(path)


class GraspALLOnlineInferencer:
    """Online GraspALL Stage-3 inference for Isaac camera RGB-D frames."""

    def __init__(
        self,
        checkpoint_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        top_k: int = 100,
        min_mask_area: int = 3000,
        mask_confidence_threshold: float = 0.0,
    ) -> None:
        if checkpoint_dir is None:
            checkpoint_dir = Path(__file__).resolve().parents[1] / "checkpoints_100epoch"
        self.checkpoint_dir = Path(checkpoint_dir)
        self.cfg = _load_config(self.checkpoint_dir)
        self.device = _select_device(device or self.cfg.device)
        self.top_k = int(top_k)
        self.min_mask_area = int(min_mask_area)
        self.mask_confidence_threshold = float(mask_confidence_threshold)
        self.model = self._load_model()

    def _load_model(self) -> GraspALLModel:
        stage1 = load_stage1(
            _best_or_plain(self.cfg.stage1_dir),
            num_curves=self.cfg.num_curves,
            curve_nodes=self.cfg.curve_nodes,
            temperature=self.cfg.plc_temperature,
            base_channels=self.cfg.base_channels,
            encoder_levels=self.cfg.encoder_levels,
            library_alpha=self.cfg.library_alpha,
        ).to(self.device)
        stage2 = load_stage2(
            _best_or_plain(self.cfg.stage2_dir),
            stage1,
            base_channels=self.cfg.base_channels,
            encoder_levels=self.cfg.encoder_levels,
        ).to(self.device)
        model = GraspALLModel(
            stage1.plc,
            stage1.luminance_library,
            stage2.structural_library,
            num_classes=self.cfg.num_classes,
            base_channels=self.cfg.base_channels,
            encoder_levels=self.cfg.encoder_levels,
        ).to(self.device)

        stage3_path = _best_or_plain(self.cfg.stage3_dir) / "stage3_model.pt"
        if not stage3_path.exists():
            raise FileNotFoundError(f"Stage-3 checkpoint not found: {stage3_path}")
        model.load_state_dict(torch.load(stage3_path, map_location=self.device))
        model.eval()
        return model

    @torch.inference_mode()
    def predict(
        self,
        rgb: Any,
        depth: Any,
        save_visualization_path: Optional[str | Path] = None,
        save_rgb_grasp_path: Optional[str | Path] = None,
        save_mask_path: Optional[str | Path] = None,
        save_rgb_grasp: bool = True,
        save_mask: bool = True,
        top_k: Optional[int] = None,
        min_mask_area: Optional[int] = None,
        mask_confidence_threshold: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        rgb_shape = np.asarray(rgb).shape[:2]
        rgb_tensor = _image_to_tensor(rgb, self.cfg.image_size).to(self.device)
        depth_tensor, depth_original = _depth_to_tensors(depth, self.cfg.image_size)

        out = self.model(rgb_tensor)
        confidence_threshold = (
            self.mask_confidence_threshold
            if mask_confidence_threshold is None
            else float(mask_confidence_threshold)
        )
        logits = out["logits"][0].detach()
        confidence, mask = torch.softmax(logits, dim=0).max(dim=0)
        mask = mask.cpu()
        confidence = confidence.cpu()
        if confidence_threshold > 0.0:
            mask = torch.where(confidence >= confidence_threshold, mask, torch.zeros_like(mask))
        grasps = depth_optimal_grasp(
            mask,
            depth_tensor,
            self.cfg.class_names,
            top_k=self.top_k if top_k is None else int(top_k),
            max_objects=1,
            min_area=self.min_mask_area if min_mask_area is None else int(min_mask_area),
        )
        if not grasps:
            return None

        grasp = dict(grasps[0])
        model_xy = tuple(int(v) for v in grasp["point_xy"])
        rgb_xy = _scale_point_to_original(model_xy, self.cfg.image_size, rgb_shape)
        depth_xy = _scale_point_to_original(model_xy, self.cfg.image_size, depth_original.shape)
        depth_value = _sample_depth(depth_original, depth_xy)
        model_x, model_y = model_xy
        mask_confidence = float(confidence[model_y, model_x].item())
        class_id = int(grasp["class_id"])
        class_name = self.cfg.class_names[class_id] if class_id < len(self.cfg.class_names) else str(class_id)

        rgb_grasp_path, mask_path = _visualization_paths(save_visualization_path)
        if save_rgb_grasp_path is not None:
            rgb_grasp_path = _unique_path(Path(save_rgb_grasp_path))
            rgb_grasp_path.parent.mkdir(parents=True, exist_ok=True)
        if save_mask_path is not None:
            mask_path = _unique_path(Path(save_mask_path))
            mask_path.parent.mkdir(parents=True, exist_ok=True)

        if save_rgb_grasp and rgb_grasp_path is not None:
            _save_rgb_grasp_visualization(rgb, rgb_xy, class_name, rgb_grasp_path)
        if save_mask and mask_path is not None:
            _save_mask_visualization(mask.numpy(), self.cfg.class_names, rgb_shape, mask_path)

        return {
            **grasp,
            "class_name": class_name,
            "point_xy_model": model_xy,
            "point_xy": rgb_xy,
            "depth_point_xy": depth_xy,
            "depth": depth_value,
            "mask_area": int(grasp["area"]),
            "mask_confidence": mask_confidence,
            "mask_confidence_threshold": confidence_threshold,
            "device": str(self.device),
            "rgb_grasp_visualization": str(rgb_grasp_path) if save_rgb_grasp and rgb_grasp_path is not None else None,
            "mask_visualization": str(mask_path) if save_mask and mask_path is not None else None,
        }
