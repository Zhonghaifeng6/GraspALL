from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from PIL import Image
except ImportError as exc:
    raise ImportError("Pillow is required for GraspALL datasets. Install it with `pip install pillow`.") from exc


@dataclass(frozen=True)
class FrameRecord:
    scene: str
    group_id: int
    illumination_id: int
    rgb_path: Path
    depth_path: Optional[Path]
    label_path: Optional[Path]
    json_path: Optional[Path]


@dataclass(frozen=True)
class GroupRecord:
    scene: str
    group_id: int
    frames: Tuple[FrameRecord, ...]


def _parse_rgb_name(path: Path) -> Optional[Tuple[int, int]]:
    parts = path.stem.split("_")
    if len(parts) != 3 or parts[0] != "rgb":
        return None
    try:
        illumination_id = int(parts[1])
        group_id = int(parts[2])
    except ValueError:
        return None
    return illumination_id, group_id


def discover_groups(data_roots: Sequence[Path], illumination_count: int = 12) -> List[GroupRecord]:
    """Discover grouped RGB-D-label samples from Bed/Sofa style scene folders."""
    required_illumination_ids = set(range(1, illumination_count + 1))
    groups: List[GroupRecord] = []
    for root in data_roots:
        root = Path(root)
        rgb_dir = root / "RGB"
        if not rgb_dir.exists():
            continue
        by_group: Dict[int, List[FrameRecord]] = {}
        for rgb_path in sorted(rgb_dir.glob("rgb_*_*.png")):
            parsed = _parse_rgb_name(rgb_path)
            if parsed is None:
                continue
            illum_id, group_id = parsed
            suffix = f"{illum_id}_{group_id}.png"
            json_suffix = f"{illum_id}_{group_id}.json"
            label_path = (
                _existing(root / "LabelID" / f"label_{suffix}")
                or _existing(root / "Label" / f"label_{suffix}")
                or _existing(root / "Mask" / f"label_{suffix}")
            )
            frame = FrameRecord(
                scene=root.name,
                group_id=group_id,
                illumination_id=illum_id,
                rgb_path=rgb_path,
                depth_path=_existing(root / "Depth" / f"depth_{suffix}"),
                label_path=label_path,
                json_path=_existing(root / "Json" / f"json_{json_suffix}"),
            )
            by_group.setdefault(group_id, []).append(frame)

        for group_id, frames in sorted(by_group.items()):
            complete_by_illumination = {
                frame.illumination_id: frame
                for frame in frames
                if (
                    frame.illumination_id in required_illumination_ids
                    and frame.depth_path is not None
                    and frame.label_path is not None
                    and frame.json_path is not None
                )
            }
            if set(complete_by_illumination) == required_illumination_ids:
                ordered = tuple(complete_by_illumination[idx] for idx in range(1, illumination_count + 1))
                groups.append(GroupRecord(root.name, group_id, ordered))
    return groups


def split_groups(
    groups: Sequence[GroupRecord],
    split: str,
    max_groups_per_scene: int = 882,
    train_groups_per_scene: int = 542,
    eval_groups_per_scene: int = 17,
    test_groups_per_scene: int = 323,
) -> List[GroupRecord]:
    """Split by group ID per scene so all 12 illuminations stay in the same split."""
    split = split.lower()
    selected: List[GroupRecord] = []
    scenes = sorted({group.scene for group in groups})
    for scene in scenes:
        scene_groups = [group for group in groups if group.scene == scene]
        scene_groups = sorted(scene_groups, key=lambda item: item.group_id)[:max_groups_per_scene]
        eval_start = train_groups_per_scene
        test_start = train_groups_per_scene + eval_groups_per_scene
        test_end = test_start + test_groups_per_scene
        if split == "train":
            selected.extend(scene_groups[:train_groups_per_scene])
        elif split in {"eval", "val", "validation"}:
            selected.extend(scene_groups[eval_start:test_start])
        elif split == "test":
            selected.extend(scene_groups[test_start:test_end])
        elif split in {"test_all", "full_test"}:
            selected.extend(scene_groups[train_groups_per_scene:max_groups_per_scene])
        elif split == "all":
            selected.extend(scene_groups[:max_groups_per_scene])
        else:
            raise ValueError(f"Unknown split: {split}")
    return selected


def _existing(path: Path) -> Optional[Path]:
    return path if path.exists() else None


def _load_rgb(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _load_depth(path: Optional[Path], size: int) -> torch.Tensor:
    if path is None:
        return torch.zeros(1, size, size, dtype=torch.float32)
    image = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None])


def _load_mask(path: Optional[Path], json_path: Optional[Path], size: int, class_to_index: Dict[str, int]) -> torch.Tensor:
    if path is None:
        return torch.zeros(size, size, dtype=torch.long)
    image = Image.open(path)
    if image.mode in {"L", "I", "I;16"}:
        label = image.resize((size, size), Image.NEAREST)
        return torch.from_numpy(np.asarray(label, dtype=np.int64))

    image = image.convert("RGBA").resize((size, size), Image.NEAREST)
    arr = np.asarray(image, dtype=np.uint8)
    mask = np.zeros(arr.shape[:2], dtype=np.int64)
    color_to_class = _load_color_mapping(json_path)
    for rgba, class_name in color_to_class.items():
        class_id = class_to_index.get(class_name.lower(), 0)
        color = np.array(rgba, dtype=np.uint8)
        matches = np.all(arr == color.reshape(1, 1, 4), axis=-1)
        mask[matches] = class_id
    return torch.from_numpy(mask)


def _load_color_mapping(json_path: Optional[Path]) -> Dict[Tuple[int, int, int, int], str]:
    if json_path is None or not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    mapping = {}
    for key, value in raw.items():
        try:
            rgba = tuple(int(v) for v in ast.literal_eval(key))
        except (ValueError, SyntaxError):
            continue
        if len(rgba) != 4:
            continue
        mapping[rgba] = str(value.get("class", "background")).strip().lower()
    return mapping


def build_class_mapping(class_names: Sequence[str], aliases: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    aliases = aliases or {}
    mapping = {name.lower(): idx for idx, name in enumerate(class_names)}
    for src, dst in aliases.items():
        mapping[src.lower()] = mapping.get(dst.lower(), 0)
    return mapping


class IlluminationSequenceDataset(Dataset):
    """Returns one 12-illumination group per item for Stage-1 training."""

    def __init__(self, groups: Sequence[GroupRecord], image_size: int):
        self.groups = list(groups)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        group = self.groups[index]
        rgb = torch.stack([_load_rgb(frame.rgb_path, self.image_size) for frame in group.frames], dim=0)
        return {
            "rgb_sequence": rgb,
            "scene": group.scene,
            "group_id": torch.tensor(group.group_id, dtype=torch.long),
        }


class GraspALLFrameDataset(Dataset):
    """Returns individual illumination frames for Stage-2 and Stage-3 training."""

    def __init__(
        self,
        groups: Sequence[GroupRecord],
        image_size: int,
        class_names: Sequence[str],
        class_aliases: Optional[Dict[str, str]] = None,
    ):
        self.groups = list(groups)
        self.frames = [frame for group in self.groups for frame in group.frames]
        self.image_size = int(image_size)
        self.class_to_index = build_class_mapping(class_names, class_aliases)
        self.reference_by_group = {
            (group.scene, group.group_id): min(group.frames, key=lambda frame: frame.illumination_id)
            for group in self.groups
        }

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        frame = self.frames[index]
        reference = self.reference_by_group[(frame.scene, frame.group_id)]
        return {
            "rgb": _load_rgb(frame.rgb_path, self.image_size),
            "depth": _load_depth(frame.depth_path, self.image_size),
            "mask": _load_mask(frame.label_path, frame.json_path, self.image_size, self.class_to_index),
            "canny_rgb": _load_rgb(reference.rgb_path, self.image_size),
            "scene": frame.scene,
            "group_id": torch.tensor(frame.group_id, dtype=torch.long),
            "illumination_id": torch.tensor(frame.illumination_id, dtype=torch.long),
        }
